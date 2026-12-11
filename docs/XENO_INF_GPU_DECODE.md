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

All eight 256-block modes are implemented and verified: `0x00` (one exponent +
sign/mantissa), `0x01` (4-entry palette, 2-bit), `0x02` (16-entry palette,
4-bit + escapes), `0x03` (raw), `0x04` (3-entry palette, 2-bit + escapes),
`0x05` (sparse mask + values), `0x06` (1-byte base + 4-bit + escapes), `0x07`
(7-entry palette, 3-bit + escapes). Escape bytes are assigned in ascending lane
order, exactly as the C decoder consumes them; `exp` wraps modulo 256 for
`0x06`.

## Verification (this machine, CPU, no GPU)

`tests/test_xeno_inf_gpu.py` crafts one tensor per block mode (asserting the
planner really picks that mode), decodes with `decode_rows(..., "cpu")` and
compares **bit-for-bit** with `XenoInfLinear.rehydrate()` (the C decoder):

- 8/8 modes bit-exact;
- a sub-range (`rows 7..107`) bit-exact, checking the host parse when starting
  mid-matrix;
- `_forward_chunked` (5 chunks) matches the fused native path within the same
  1e-2 bf16 tolerance as `F.linear` (the matmul accumulates in a different
  order; the decoded weights themselves are bit-exact);
- `cols % 256 != 0` raises `NotImplementedError` (tail path is C-only).

`17 passed` together with the existing `tests/test_xeno_inf.py`.

## Limits

- GPU decode requires `in_features % 256 == 0`. Otherwise `_forward_chunked`
  falls back to the C decoder on the host (pinned staging + device matmul), as
  before. The sub-block/tail path is not ported.
- The block parse is a host numpy scan; it is cheap but not on the device.
- **Not verified here**: actual CUDA execution (no GPU on this machine). The T4
  notebook section 7 decodes the same matrix on the T4, asserts
  `torch.equal` against the C decode, and reports both decode times. Until that
  run, GPU speed is unmeasured; only correctness on CPU is proven.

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

The ratio depends on shape and hardware (the decode cost is proportional to the
weight elements, the matmul is not), so the T4 number from the notebook is the
one that counts. Expect the codec to lose on speed at large sizes: it trades
throughput for host RAM, and it is the only variant that can hold a model that
does not fit.
