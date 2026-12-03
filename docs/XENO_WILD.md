# XENO WILD — prototypes

Seven "wild" movements from the research program. Five are reimplemented and
verified in `usecases/part3/xeno_wild.c` (build below); two are documented only,
because they are large prototypes or need the 8-core reference machine.

Status: **5 implemented here, 2 external**.

> **TL;DR** · A–E are implemented and verified on this machine (Rowhammer bound,
> Squiggle, Swarm-Sync, Attention pruning, LUT-ALU). F (Unified-4K) and G
> (self-speculative) are external prototypes with their honest caveats.

Build and run:

```
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp xeno_wild.c -o xeno_wild -lm
./xeno_wild
```

## A. Rowhammer / SEU exponent bound (implemented)

`Top7-3bit` stores an exponent code in 3 bits indexing a 7-entry table, so the
reconstructed exponent can never leave that table, whatever a bit flip does.

Measured here on 1M BF16 weights, 1000 random bit flips:

```
raw BF16 : NaN/Inf=0  |w|>1=73  max|w|=1.64e+37
Top7-3bit: NaN/Inf=0  |w|>1=0   max|w|=0.0623  (structural bound 0.0623)
```

Honest scope: the bound is on the **exponent**. A flip in the sign/mantissa
plane can still flip the sign or change the mantissa, and a flipped code that
lands on the escape value is detectable (the exception table catches it) but is
not "trapped" unless the decoder checks it. This is a bounded-magnitude
property, not full integrity.

## B. Squiggle / deepfake phase guard (implemented)

AR(4) predictor on a float32 signal, monotone `phi` + ZigZag + tANS-11 on four
byte planes, then a Z-score on the residual to flag anomalies.

Measured here on 512 KiB, 6 injected spikes:

```
Ratio=12.57%  Enc=50.3 MiB/s  Dec=122.4 MiB/s  Anomalies=6/6 (FP=0)  memcmp=OK
```

Honest scope: the signal is a pure two-tone harmonic, so the residual is near
the float noise floor and the Z-score is enormous. On real Nanopore squiggles
or real audio the ratio and the detection margin would both be far smaller.
The 6/6 with 0 FP is expected on a synthetic signal, not evidence for real data.

## C. Swarm-Sync BF16 delta (implemented)

`phi16` on each BF16 word, difference, ZigZag, two tANS-11 planes. This is the
Neural-Git delta applied to a robot/drone swarm link.

Measured here on 16 MiB, delta ~ N(0, 5e-5):

```
Ratio=17.85% (5.60x)  Enc=57.5 MiB/s  memcmp=OK
```

Honest scope: the delta is synthetic Gaussian, not a real SGD step. The ratio
depends entirely on the delta magnitude; a larger learning rate moves it toward
the full-weight ratio.

## D. Attention pruning (implemented)

Per page (64 tokens) and per dimension, store one byte: the max 8-bit exponent.
That gives a Hölder upper bound `sum_d |Q_d| * 2^(e_d+1)` on any score in the
page, at 128 B/page (0.78 % of the K page).

Measured here on T=4096, D=128, 4 needle pages:

```
Pruned=60/64 pages (93.8%)  FalsePruned=0  metadata=128 B/page (0.78%)
```

Honest scope: the first version of the exact bound pruned **0/64** pages; the
93.8 % comes from a tighter threshold (`global_max - 0.5`, a softmax-mass
argument) and from the per-dimension exponent metadata. It is a practical
bound, not a bit-exact lossless skip guarantee for arbitrary inputs. The
"0 false pruned" is measured against the chosen threshold.

**Real checkpoint (Qwen3.5-4B-Base, real 4096-token KV cache):** 0 % of pages pruned in every
layer, even with the oracle threshold; the bound is 52–74 logits loose. Same on the official
**Qwen3-0.6B** (SHA-256-verified BF16, all 28 layers): 0 % pruned, bound 42–85 logits loose. See
[`usecases/real_ckpt/README.md`](../usecases/real_ckpt/README.md).

## E. LUT-ALU SiLU (implemented)

SiLU evaluated directly from 4-bit codes: two `vpshufb` lookups give the low and
high byte of the BF16 result, unpacked to float32. No `expf` in the hot loop.

Measured here on 16M elements:

```
libm expf = 243.95 ms
vpshufb   = 3.85 ms  (4.35 Gelems/s, 63.32x)
max_bf16_err = 3.83e-03 (4-bit input grid)
```

Honest scope: this is an **approximation**. The input is quantized to 16 levels
and the LUT returns the BF16 of SiLU at those levels; the 3.8e-3 error is the
BF16 rounding of the table, on top of the input quantization. The speedup is
real for the approximation, not for exact SiLU.

## F. Unified-4K tile router (external, not reimplemented)

A 4096-weight tile router choosing between Top7-3bit, v7-4bit and v6-tANS.
Not reimplemented here: it needs the three codecs plus a cost model.

External results (8-core machine) from the two runs:

| Distribution | Entropy router (v6) | Bandwidth-aware router |
|---|---:|---:|
| Dense N(0,0.02) | 66.88 % @ 3.29 GB/s | 73.18 % @ 18.95 GB/s |
| Adam v >= 0 | 66.66 % @ 2.98 GB/s | 78.25 % @ 13.73 GB/s |
| ReLU 50 % zero | 43.23 % @ 3.22 GB/s | 43.23 % @ 2.97 GB/s |
| Mixed | 58.94 % @ 2.76 GB/s | 64.90 % @ 7.30 GB/s |

Read it as a **ratio/speed trade-off**, not a free win: the bandwidth-aware
router is faster but 6 to 12 points larger than the entropy router on dense
and Adam tensors. All rows are `memcmp=OK`.

**Real checkpoint (Qwen3.5-4B-Base, 193 bit-exact BF16 tensors plus the real KV cache):** every tile
goes to v6-tANS. Weights reach 67.01 % without and 71.85 % with the per-tile tANS tables, against
75.1 % for v7, and all 213 tensors pass memcmp. On the official **Qwen3-0.6B** (all 311 tensors
native BF16): 67.25 % / 72.09 % on weights, 74.72 % on the K cache vs 75.4 % for v7, all 258 tensors
memcmp OK. See
[`usecases/real_ckpt/README.md`](../usecases/real_ckpt/README.md).

## G. Self-Speculative TriStream (external, not reimplemented)

Draft with T0 or T0+T1, verify K+1 tokens in one exact v7 GEMV pass. Not
reimplemented here: it is a full mini Transformer.

External results (8-core machine, 6-layer SwiGLU, 40 tokens, random weights):

| Mode | Tokens vs raw | Latency |
|---|---|---:|
| Raw BF16 | reference | 8.91 ms/tok |
| v7 exact | 100 % identical | 7.03 ms/tok (1.27x) |
| Draft T0 verify | 100 % identical | 18.38 ms/tok (0.48x) |
| Draft T0+T1 verify | 100 % identical | 18.26 ms/tok (0.49x) |

Honest scope: on CPU with random weights, speculative decoding is **slower**
(0.48-0.49x). Only the v7 exact path wins (1.27x). The idea needs a trained
model (higher acceptance) and a compute-rich device where verifying K tokens
costs one pass.

## H. WebGPU Top7 GEMV shader (logic verified, not GPU-executed)

`web/xeno_top7_gemv.wgsl` is a two-pass compute shader: `gemv_top7_3bit`
(64 threads per row, unaligned 24-bit code reads, Top7 LUT decode, workgroup
reduction) and `patch_exceptions_csr` (CSR-ordered exception delta, no atomics).

No WebGPU device exists in this environment, so the shader was **not run on a
GPU**. Its bit logic is mirrored in C by `usecases/part3/xeno_top7_gemv_check.c`:

```
[Top7 GEMV WGSL logic M=64 K=256] exceptions=362/16384 (2.21%) | max|dy|=1.192e-07
```

Honest scope: the algorithm is exact (same weights, same delta pass); the
1.19e-7 is float32 accumulation order against a double reference, not a shader
bug. The external Python simulation on 16x64 reported max|dy| = 1.1e-16 with
double accumulation and 28/1024 (2.73 %) exceptions. Real GPU timings remain
unmeasured.

## I. Second wild batch (`xeno_wild2`)

Seven prototypes from the second batch, implemented and verified here:

| # | Prototype | Measured here |
|---|---|---|
| 2 | Self-Healing BitStream (0 FEC) | **10/10 healed, 0 FP**, max err 2.98e-7 |
| 3 | Helix-3D protein | **14.12 %** (3456/24480 B), loops **3/3**, memcmp OK |
| 4 | Spectral-MRI | 24 KiB headers (0.15 %), backdoor **32/32**, 0 FP |
| 6 | PDE-Shockwave | **68.72 %**, shocks **4/4**, memcmp OK |
| 8 | BCI-Epilepsy-Guard | **12.03 %**, seizures **5/5**, memcmp OK |
| 9 | Split-Inference | authorized cos **1.0**, server without key **0.022** |
| 10 | JIT (Windows) | `VirtualAlloc`+`VirtualProtect`, live call **6×7=42** |

Honest notes:

- #10: the tANS-11 round-trip loses the two trailing NOP padding bytes for a
  10-byte stream (they decode as 0); the 8 executable bytes are exact and the
  code runs. A known short-stream edge case of the tANS-11 tail.
- #9 stores the permutation and sign mask server-side and the 7-byte LUT
  client-side; the unauthorized cosine is 0.022 on this synthetic matrix.
- #4 flags tiles from header statistics (exception count, mean magnitude, LUT
  shift) and is measured against injected poison, not real backdoors.

Not reimplemented here (documented external): #1 Coprime-Cipher & Stego (needs a
tANS with a parameterizable spread delta), #5 TimeTravel-Debugger (100-step
reversible replay), #7 ZeroCopy-MoE. Their Linux numbers were 31.71 % cipher
entropy with a wrong-key match of 21.37 %, 13.88 % replay at 445.9 MiB/s with
NaN pinpointed at step 73, and 1.94x for Top-2 routing with a 2/2 match.

