# XenoInfLinear: v3 decode on the GPU (torch port)

`XenoInfLinear` keeps a BF16 weight matrix packed with the XENO v3 row codec
(`core/bf16/xeno_bf16_v3.c`) and never materialises the dense matrix. The C
decoder is AVX2 (CPU only). `xeno_py/xeno_py/xeno_inf_gpu.py` is a bit-exact
torch port of the 256-column block decoder so the decode itself can run on a
CUDA device.

## Split of work

| Step | Where |
|------|-------|
| Block structure (offsets + modes) | Host: one vectorised numpy step per block index, all rows in parallel |
| Bit unpacking, palette gathers, escape lanes, bf16 assembly | Device: batched torch ops over every block of the chunk |
| Matmul | Device |

Only one chunk of packed bytes plus its decoded block window lives on the
device at a time (`row_chunk` rows, 1024 by default). `row_offsets` are absolute
from the start of `w_cmp`, so the chunk is sliced with the row range and the
offsets rebased on it.

## Modes

All nine 256-block modes are implemented and verified: `0x00` (one exponent +
sign/mantissa), `0x01` (4-entry palette, 2-bit), `0x02` (16-entry palette,
4-bit + escapes), `0x03` (raw), `0x04` (3-entry palette, 2-bit + escapes),
`0x05` (sparse mask + values), `0x06` (1-byte base + 4-bit + escapes), `0x07`
(7-entry palette, 3-bit + escapes), `0x08` (4-entry **full bf16** palette, 2-bit,
73 B per block). Escape bytes are assigned in ascending lane
order, exactly as the C decoder consumes them; `exp` wraps modulo 256 for
`0x06`.

## Mode 0x08: 2-bit palette of full values

`[mode:1][pal:4 x bf16][idx:64]` = 73 bytes per 256 weights (2.28 bits/weight,
14.3 % of bf16). The planner picks it when a block has 2 to 4 distinct full bf16
values (constant blocks keep `0x00`, which is its dedicated format). It is
bit-exact for any such block, and it is the mode ternary `{-1, 0, +1}` weights
land in.

Measured on this machine (one 1024x1024 linear, min of 5, dense bf16 vs packed):

| weights | ratio | batch 1 | batch 16 | batch 128 |
|---------|-------|---------|----------|-----------|
| ternary, 0 % zeros | 14.26 % | **1.73x** | **6.52x** | **12.59x** |
| ternary, 33 % zeros | 14.26 % | **1.59x** | **6.50x** | **11.30x** |
| ternary, 50 % zeros | 14.26 % | **1.49x** | **5.28x** | **13.24x** |

This is the first case where the codec is faster than dense at **batch 1**: the
decode cost scales with the compressed bytes, and a ternary block is 73 B
instead of 512 B, so even the single-token path pays less than the dense matmul.
It matters for BitNet-style ternary models, not for bf16 ones.

## Verification

`tests/test_xeno_inf_gpu.py` crafts one tensor per block mode (asserting the
planner really picks that mode), decodes with `decode_rows(..., "cpu")` and
compares **bit-for-bit** with `XenoInfLinear.rehydrate()` (the C decoder):

- 9/9 modes bit-exact;
- a sub-range (`rows 7..107`) bit-exact, checking the host parse when starting
  mid-matrix;
- `_forward_chunked(..., device_decode=True)` (5 chunks) matches the fused
  native path within the same 1e-2 bf16 tolerance as `F.linear` (the matmul
  accumulates in a different order; the decoded weights themselves are
  bit-exact);
- `cols % 256 != 0` raises `NotImplementedError` (tail path is C-only);
- moving the module (dtype/device) keeps `w_cmp` on the host as uint8.

`21 passed` together with the existing `tests/test_xeno_inf.py`.

On the T4 the same check ran on hardware: `decode exact: True (device torch ==
C, bit for bit)` for a real 1024x1024 model tensor.

## Limits

- GPU decode requires `in_features % 256 == 0`. Otherwise `_forward_chunked`
  falls back to the C decoder on the host (pinned staging + device matmul), as
  before. The sub-block/tail path is not ported.
- The block parse is a host numpy scan; it is cheap but not on the device.
- **Measured on a T4: the torch device decode is much slower than the C AVX2
  host decode** -- 581.8 ms cold (~8.5 ms per 1024x1024 linear steady state)
  against 1.3 ms for the C decode of the same matrix. The per-block gather and
  unpack are launch/bandwidth bound, and batch 1 gives the matmul nothing to
  amortise the decode over. So `_forward_chunked` keeps the C host decode as the
  default; device decode is opt-in (`device_decode=True`). A fused CUDA kernel
  (not a torch op graph) would be needed to make the device decode win.

## Token/s: baseline vs XenoInfLinear

`scripts/bench_tok_s.py` runs a Qwen-shaped decoder (12L, h1024, 16/4 KV heads,
ffn 2816, vocab 32000, bf16, batch 1, KV cache) twice with the same weights:
once with `nn.Linear`, once with every block linear swapped for
`XenoInfLinear` (lm_head stays dense). It prints tok/s, ms/token and the weight
bytes. This is a synthetic stack, not Qwen4 itself: llama.cpp runs the real
model and our layers cannot be injected into it. Attention is identical in both
runs, so the delta is the linear layers.

The packed stream stays in host RAM even when the module is moved to CUDA
(`XenoInfLinear._apply`), so `.cuda()` no longer copies it to the device.

Local CPU measurements (this machine, not a GPU):

| config | baseline | xeno | bytes of block linears |
|--------|----------|------|------------------------|
| 2L h512 ffn1024 vocab4096 | 63.9 tok/s | 68.4 tok/s (1.07x) | 13.1 → 6.4 MB (49 %) |
| 2L h128 ffn256 vocab1024 | 168.9 tok/s | 112.4 tok/s (0.67x) | 51 % |

The byte ratios of these two early rows are understated: they were printed with
the dense lm_head in the denominator (see the correction below). The tok/s
ratios are also noisy on this machine; only the table further down, measured
with `macro` on the model's real shapes, is a stable read.

T4 measurement (12L h1024, 16 decode steps, fifth run):

| variant | tok/s | ms/token |
|---------|-------|----------|
| baseline (bf16 nn.Linear) | **81.71** | 12.24 |
| XenoInfLinear, device decode | **1.40** | 716.28 |

with `270.5 -> 191.9 MB` of the replaced block linears (**70.9 %**, 29.1 % saved;
the earlier `336.1 -> 191.9 MB (57.1 %)` counted the untouched dense lm_head in
the denominator -- corrected in `bench_tok_s.py`, which now uses the packed
modules' own dense size).

T4 measurement (sixth run, HEAD `97c9438`):

| variant | tok/s | ms/token |
|---------|-------|----------|
| baseline | **90.21** | 11.09 |
| XenoInfLinear, host decode (default) | **7.40** (0.08x) | 135.18 |
| XenoInfLinear, device decode | **1.59** (0.02x) | 628.76 |

Batch 1 is decode-bound: 84 linears x ~0.8 ms of decode is already ~67 ms/token.
The decode cost is per weight element while the matmul is per weight element *and*
token, so the codec amortises with batch. Local CPU micro-benchmark of one
1024x1024 linear (min of 5): batch 1 -> 0.50x, batch 16 -> **4.12x**, batch 128 ->
**20.09x**. On a GPU the dense matmul is far faster, so the crossover moves to a
larger batch, but the direction is the same: the codec pays off in prefill or
large-batch work, not in single-token decode.

The ratio depends on shape and hardware. Expect the codec to lose on speed at batch
1: it trades throughput for host RAM, and it is the only variant that can hold a
model that does not fit.

## CPU batch sweep on the real model shapes

`macro` in `bench_tok_s.py` (CPU only) rehydrates every block linear to a dense
`nn.Linear` twin and times the whole 84-linear stack at several batch sizes, so the
crossover is measured on the model's real shape mix (qkv, o, gate/up/down) instead of
a single square layer. 12L h1024 ffn2816, min of 3, this machine (Haswell, AVX2/FMA):

| batch | dense (ms) | xeno (ms) | ratio |
|-------|-----------|-----------|-------|
| 1     | 59.75     | 84.68     | **0.71x** |
| 8     | 459.06    | 179.02    | **2.56x** |
| 32    | 2202.61   | 244.01    | **9.03x** |
| 128   | 9498.86   | 1167.09   | **8.14x** |

The whole decoder at batch 1 (6 decode steps): baseline 10.88 tok/s vs xeno
8.43 tok/s (**0.77x**), with 29.1 % of the block-linear bytes saved. The crossover is
between batch 1 and 8 on CPU: one token cannot amortise the decode, eight can. At
batch 128 the xeno time grows again (memory pressure / thread contention) while the
dense matmul keeps growing, so the ratio is not monotone.

With all block-linear weights rounded to `{-1, 0, +1}` (`bench_tok_s.py --ternary`,
the mode 0x08 case), the same decoder runs at baseline 7.25 tok/s vs xeno
9.63 tok/s (**1.33x**, measured 1.33-1.51x across runs) while saving 85.1 % of
those bytes: on CPU, ternary weights are the first case where the packed layer
beats dense at batch 1.

Timings on this machine vary with load; the ratios are the stable part.

## Real models

`scripts/real_model_check.py` loads an actual HF causal LM from the cache, packs
every `nn.Linear` (except `lm_head`) with `XenoInfLinear`, and reports the weight
bytes, the logit delta on the *same* forward pass and warm prefill/decode times.
CPU, this machine:

| model | linears | weights | logits max abs dy | argmax | prefill | decode/tok |
|-------|---------|---------|----------------|--------|---------|------------|
| Qwen2.5-0.5B-Instruct | 168 | 715.7 → 518.7 MB (27.5 % saved) | 0.34 (scale 19.4) | equal | **1.36x** | 0.74x |
| Bitnet-Llama-105M | 42 | 113.2 → 81.4 MB (28.1 % saved) | 0.031 (scale 13.8) | equal | **1.12x** | 0.25x |
| microsoft/bitnet-b1.58-2B-4T (linears only) | 210 | 4168.1 → 586.7 MB (85.9 % saved) | per-layer 1.95e-3 (scale 276) | n/a | n/a | n/a |

- The weights are bit-exact (`rehydrate()` == the dense weight); the logit delta
  is bf16 accumulation order, growing smoothly with depth (per-layer relative
  error 1e-5..1e-3, layer 0 exact). It is not a decode error.
- Prefill (batch = prompt length) is faster than dense on both models; single-token
  decode stays slower on bf16 models, as the batch-1 table above predicts.
- **microsoft/bitnet-b1.58-2B-4T is the literal ternary case**: the official checkpoint stores the linears as U8 int2 (`{-1,0,1}`, 4 per byte, per-tensor
  `weight_scale`). Unpacked with the transformers convention, **97.5 % of blocks
  hit mode `0x08`** (2.5 % `0x05` sparse) and the packed size is 14.1 % of the
  dense bf16, i.e. 85.9 % saved. The per-layer linear output differs from dense
  bf16 by 1.95e-3 on a 276-scale output (~7e-6 relative). Only the linears were
  packed (not a full-model forward), so no logits/argmax row is reported.
- **Bitnet-Llama-105M is not stored as literal ternary values**: it has ~570
  distinct values per row (scaled ternary, not `{-1,0,+1}`), so no block hits mode
  `0x08`; the planner picks `0x07` for 99.8 % of blocks.

## One command: pack -> reload -> generate

`scripts/pack_and_run.py` does the whole path on a real model: it writes every
tensor into one `.xnt` shard (bf16 through the lossless codec, raw when the codec
would be bigger), builds a fresh model from the same config, streams the `.xnt`
back into it, checks the weights are bit-exact, and generates the same tokens
greedily with both models.

Measured on `Qwen2.5-0.5B-Instruct` (CPU, this machine):

| step | result |
|---|---|
| pack | 1260.3 -> 839.4 MB (**66.6 %**) in 56.9 s |
| reload | 291 tensors, **0 mismatched, 0 missing**, 227.6 s |
| generate | dense 5.08 s vs from `.xnt` 4.89 s, **same tokens** |

The reload is the slow part (~3.7 MB/s): the `v7e` range decoder is the bottleneck,
not the I/O. The generation must reuse the checkpoint's `generation_config`
(penalties, eos), otherwise the two models diverge even with identical weights.

