# XENO-Q6 / XENO-Q8 (`usecases/xeno_q6q8`)

Portable C library for the XENO-Q6 and XENO-Q8 weight formats, extracted from
the CUDA kernels in the `XENOGPU last.ipynb` notebook. Header-only
(`xeno_q6q8.h`), with `demo.c` as a self-check and fidelity probe. Pure C, no OS
dependency: the same file builds on Linux and Windows.

## Format

| Format | bits/weight | layout | decode |
|---|---|---|---|
| Q6 | 6 | per 4 weights: 1 byte `sm2` (2 bits each = sign, mant1) + 1 `uint16` exponent codes (4 bits each) | `e = LUT[code]`, `m_rec = (mant1<<6)\|32` |
| Q8 | 8 | 1 byte per weight `[code:4 \| sign:1 \| mant3:3]` | `e = LUT[code]`, `m_rec = (mant3<<4)\|8` |

The reconstructed float is `(sign<<31) | (e<<23) | (m_rec<<16)`. `code == 15`
(escape) or `e == 0` gives `0.0f`. The exponent LUT is the 15 most frequent
exponents of one tensor (`xq_build_lut`). The decode is exact and deterministic;
the format is **lossy** (midpoint mantissa, rare exponents dropped).

## API

```c
#include "xeno_q6q8.h"
xq_lut L;
xq_build_lut(&L, bf16, n);              // n BF16 words
xq6_pack(bf16, n, &L, sm2, exp);        // n % 4 == 0; sm2: n/4 bytes, exp: n/4 u16
float w = xq6_decode(sm2[g], exp[g], j, &L);
xq8_pack(bf16, n, &L, bytes);           // bytes: n
float w = xq8_decode(bytes[i], &L);
```

## Build and run

```
gcc -O2 demo.c -lm -o demo
./demo                 # synthetic BF16 weights with a realistic exponent spread
./demo weights.bf16    # raw little-endian uint16 BF16 tensor
```

## Real output here (Windows, MinGW gcc)

Synthetic 1M weights:

```
n=1048576  top-15 exponents: 127 128 126 129 125 130 124 123 131 122 132 121 133 120 134
Q6  bytes=786432 (6.00 b/w)  cos=0.995473  max|err|=3.2000e+01
Q8  bytes=1048576 (8.00 b/w)  cos=0.999722  max|err|=8.0000e+00
```

On the real `model.layers.0.mlp.down_proj.weight` (896×4864) of Qwen2.5-0.5B,
the C library matches the Python reference bit for bit:

```
n=4358144  top-15 exponents: 121 120 119 118 122 117 116 115 114 113 123 112 111 110 109
Q6  bytes=3268608 (6.00 b/w)  cos=0.990750  max|err|=3.0469e-01
Q8  bytes=4358144 (8.00 b/w)  cos=0.995779  max|err|=3.0469e-01
```

Python on the same tensor: `Q6 cos=0.990750`, `Q8 cos=0.995779` (identical).

## In-register GEMV (`ingemv.c`)

A lossless in-register GEMV: the weights are decoded inside the FMA loop and
never materialized. The stream is one interleaved buffer (per 8 weights: 4
bytes of 4-bit exponent codes + 8 bytes of `M = sign|mant7`); escaped exponents
are fixed in an exact second pass so the hot loop is branch-free. The decode is
exact (`u32 = sign<<31 | exp<<23 | mant7<<16` is the BF16 value).

Build and run:

```
gcc -O3 -mavx2 -mfma -ffp-contract=off ingemv.c -lm -o ingemv
./ingemv weights.bf16 [scale]   # scale repeats the tensor to test larger sizes
```

Measured on this 4-core machine (real `down_proj` of Qwen2.5-0.5B, best of 31):

| size | raw BF16 dot | compressed decode+MAC | ratio |
|---|---|---|---|
| 8.3 MiB (in cache) | 0.98 ms (4.4 Gweight/s) | 1.41 ms (3.1 Gweight/s) | 0.70× |
| 66 MiB (out of cache) | 12.2 ms (2.8 Gweight/s) | 16.9 ms (2.1 Gweight/s) | 0.72× |
| 533 MiB | ~130 ms (~2.1 Gweight/s) | ~200 ms (~1.4 Gweight/s) | ~0.7× |

The dot product matches a double reference to ~1e-4 relative (the difference is
float32 accumulation order), and the decoded weights are bit-exact vs BF16
(verified: 0 mismatches over 4.36M weights).

**Honest result:** on this CPU the compressed decode is *slower* than raw BF16
(0.6-0.8×), because the decode is ALU-bound (~10 ops per 8 weights vs 3 for a
raw BF16 convert + FMA) and the memory saved (25%) is smaller than the extra
compute. It wins only when memory bandwidth is the bottleneck (large tensors on
HBM, the GPU case in the paper), not on a CPU with fast caches.

### End-to-end: tANS decode (1 vs 2 cores) vs in-register

The other lossless layout is entropy-coded: the same two planes (4-bit exponent
codes + `M = sign|mant7`) through the 11-bit 5-way tANS engine, split into
independent chunks so the chunks decode in parallel across cores (the state
chain is sequential per stream). Measured on 492M weights (939 MiB BF16, the
whole 0.5B), chunk 512 KiB, `memcmp == 0` on both planes at 1 and 2 threads:

| path | time | vs raw | size |
|---|---|---|---|
| raw BF16 dot | 267 ms | 1.00× | 939 MiB |
| tANS 1 thread + dot | 1810 ms | 0.15× | 659 MB (10.71 b/w, 66.9%) |
| tANS 2 threads + dot | 1416 ms | 0.19× | 659 MB |
| in-register decode + dot | 433 ms | 0.64× | 739 MB (12.01 b/w, 75.1%) |

tANS compresses better (66.9% vs 75.1%) but its sequential state chain decodes
at ~720 MiB/s on one core (884 ms for the model on two cores, 1.45× the single
core), while the in-register AVX2 kernel consumes the same weights at ~2.1
GiB/s. **The fastest lossless path on this CPU is the in-register kernel, not
decompress-then-compute**: the tANS path is 3.3× slower end to end even using
both cores.

One more layout was measured: the full 8-bit exponent plane with no Top-15 LUT
and no escape branch (16 b/w, no compression at all). It is exact (the dot
matches raw BF16) but 0.63-0.72× raw, i.e. strictly dominated by the 12 b/w
in-register kernel: the LUT + escape scheme costs nothing measurable and saves
25%. The trade-off curve on this CPU is therefore 1.0× at 100% (raw), 0.64-0.77×
at 75% (in-register), 0.15-0.19× at 67% (tANS): no point beats raw BF16.

### Bucket-factored integer GEMV (tried, rejected)

The last plausible >1× path on CPU: group the products by the joint exponent
key `(E, F)` (weight exponent, activation exponent), MAC each bucket with
`vpmaddwd` into an int64 accumulator, then apply `2^(E+F-254)` per bucket.
Measured on the same `down_proj` (best of 9, three runs):

| stage | time |
|---|---|
| counting sort + scatter (per call) | 47-75 ms |
| integer MAC (`vpmaddwd`, per bucket) | 3-5 ms |
| raw BF16 dot | 1.0-4.2 ms |

The MAC alone is roughly on par with raw BF16 (0.6-1.0× depending on machine
load), but the per-call permutation dominates by 10-20×, so the total is
0.05-0.09×. The keys depend on the activation exponents, which change every
call, so the sort cannot be hoisted out of the call. The result is also not
exact: truncating `x` to an 8-bit mantissa gives ~2e-3 relative error; making it
exact needs several limbs of `x` and costs proportionally more MACs. Bucket
factoring only pays when both operands are quantized to a fixed format (the
W4A8 inference case), not for an fp32 activation on a CPU.

## Honest limits


- The format is lossy: Q8 keeps 3 mantissa bits, Q6 keeps 1, both at the bucket
  midpoint. Per-tensor cosine on Qwen2.5-0.5B is ~0.99 (Q6) / ~0.995 (Q8).
- The LUT is per tensor; weights whose exponent is outside the Top-15 become
  `0`. On real weights this is ~0.05%, but it is not free.
- Applying Q8/Q6 to every linear layer of the 0.5B destroys it (perplexity
  ~700 / ~1300 vs 32 for BF16); the notebook deploys Q8 in a hybrid, not
  everywhere.
- This measures the weight-format fidelity, not the CUDA kernel speed (no GPU
  here).
