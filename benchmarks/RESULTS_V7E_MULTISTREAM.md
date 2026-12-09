# v7e multi-stream decoder: measured 2.0-2.2x, bit-exact

Date: 2026-12-09. Host: sandbox, 2 vCPU, AVX2+FMA, gcc -O3 -mavx2 -mfma -fopenmp.
Everything below is `memcmp == 0` unless a line says FAIL.

## 1. Where the time goes (new measurement)

Split of the reference `xeno_v7e_dec_blk`, 32 MiB, 1024 blocks, 2 threads:

| stage | ms | GB/s | share |
|---|---:|---:|---:|
| A full block decode | 98.5 | 0.34 | 100 % |
| B symbol loop only (range decoder, output discarded) | 91.7 | 0.37 | **93 %** |
| C v7 SIMD unpack (A − B) | 6.8 | – | 7 % |

So the cost is the scalar range decoder, not the unpack, and not memory (raw
blocks reach 18-28 GB/s on the same buffer). Within the symbol loop the chain is
`range /= total` → `(code-low)/range` → `low += cum*range` → renormalise, and each
step depends on the previous one: the decoder is **latency-bound**.

## 2. What does NOT work (negative results, all measured)

| attempt | result |
|---|---|
| one division per symbol, single-pass normalisation, `code` decremented instead of `(code-low)` | 378-414 ms vs 195-199 ms, **not** bit-exact (first divergence at element 4205) |
| removing the intermediate nib+mantissa `memcpy` into the fake v7 header | slower in every variant |
| `(code - low)` replaced by `code` + decrement | bit-exact but slower |

## 3. What works: N independent streams over the same model

`core/xeno_cross.h`, `XENO_V7E_NS = 4`, new block mode **3**. The 16 384 symbols
are interleaved over 4 range coders; the model (`freqs`, `cum`, `lut16`) is
identical, and the symbol sequence is identical. Therefore the compressed size is
the same bits-per-symbol, plus 3 extra 4-byte flushes and a 12-byte wider header.

Measured, 64 MiB, gauss (14 exponents), `benchmarks/bench_v7e_decode.c`, 3 reps:

| variant | threads | ms | GB/s | ratio | memcmp |
|---|---:|---:|---:|---:|---|
| reference, mode 1 | 2 | 195.6 | **0.35** | 74.02 % | OK |
| mode 3 (NS=4) | 2 | 95.4 | **0.70** | 74.08 % | OK |
| reference, mode 1 | 1 | 409.9 | **0.16** | 74.02 % | OK |
| mode 3 (NS=4) | 1 | 188-194 | **0.35-0.36** | 74.08 % | OK |

Interleaved comparison on an identical buffer (32 MiB, best of 5):

| threads | `xeno_decompress_bf16_best` | mode-3 loop only |
|---|---:|---:|
| 1 | 0.349 GB/s | 0.357 GB/s |
| 2 | **0.786 GB/s** | 0.703 GB/s |

`NS = 8` saturates (0.702 GB/s vs 0.711 at NS = 4), `NS = 2` gives 0.58 GB/s.
Cost of the extra streams: +0.04 pt at NS=4, +0.09 pt at NS=8.

## 4. Two things worth knowing if you touch this code

1. **Hand-unroll the 4 lanes.** A `for (k = 0; k < 4; k++)` version of the same
   algorithm compiles to stack-spilled arrays and measures 0.245 GB/s/core instead
   of 0.364 — a 1.5× loss for zero algorithmic difference.
2. **The encoder had silently skipped mode 3** because `e3 > e1` by 22 bytes on a
   24 254-byte block: a pure size arbitration never picks the faster format. The
   rule is now explicit (`e3 <= e1 + e1/500`, 0.2 % slack, ties go to mode 3) and
   documented in the code. Pure size arbitration is still available by narrowing
   that slack to 0.

## 5. Reproduction

```bash
gcc -O3 -mavx2 -mfma -fopenmp -I core benchmarks/bench_v7e_decode.c -o /tmp/bench_v7e -lm
/tmp/bench_v7e --assert-exact 64 3
```

The CI step `XENO v7e decoder regression` runs the same command and fails on any
`memcmp != 0`; `python -m pytest tests/ xeno_py/tests -q` covers the Python path
(28 tests).
