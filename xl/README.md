# XL ports (xeno-lang)

`xeno_kernels.xl` is written in **XL** (https://github.com/bahira/xeno-lang), the
statically shaped language that compiles to C99. It ports the computational core of the
paper experiments:

| XL kernel | Source paper | Python reference |
|---|---|---|
| `denoise` (exact Tweedie denoiser, ln Z, S, N_eff) | XENO-SCHRÖDINGER-FLOW | `scripts/xeno_schrodinger_flow.py` |
| `ub_ball` (isometric `UB_ball,L2`) | XPv4 / both papers | same |
| `mppi_control` (isometric advantage embedding) | XENO-MPPI | `scripts/xeno_mppi_pendulum.py` |
| `kv_attention_pruned` (exact chunk pruning + softmax accumulation) | XENO-2765 LoopKV | `benchmarks/kv_attention_prune.c` |
| `bf16_round` / `bf16_unround` (round-to-nearest-even) | XENO codec | `core/xeno_core.h` |
| `evict_scores` (SPEAR `4.5S+A+R` eviction) | XENO-2765 LoopKV v2 | `core/bf16/xeno_loopkv_v2.c` |
| `spike_peel` (page centroid, full/peeled radius, spike) | XENO-2765 LoopKV v2 | same |
| `select_topk` (causal top-k, ties to smallest index) | XENO-2765 LoopKV v2 | same |

## What is NOT in XL, and why
XL has static shapes, no SVD, no dynamic rank, and no Python/torch model loading.
The harness around the kernels therefore stays in Python/C: data generation, the
brute-force oracle, the pendulum integration, the Plato alignment (SVD), and timing.
Only the hot numerical kernels are XL.

## Build and verify parity
```
python xeno-lang/xlc.py xl/xeno_kernels.xl -o build/xl/xeno_kernels.c --manifest build/xl/xeno_kernels.json
gcc -std=c11 -O3 -mavx2 -mfma -ffast-math -fopenmp-simd \
    -I xeno-lang/runtime -I build/xl xl/parity_driver.c -lm -o build/xl/xl_driver.exe
./build/xl/xl_driver.exe
```

Measured on this machine (2026-12-11, MinGW gcc, AVX2 Haswell), XL vs FP64 brute force:
```
denoise:   D* err 1.024e-07 | lnZ err 1.842e-07 | S err 1.236e-07 | Neff XL 4.2903 ref 4.2903
mppi:      u* XL -0.106233 ref -0.106233 | err 5.008e-09
kv_attn:   out err 2.541e-08 | lnZ err 1.016e-05 | chunks opened 100.0% (generic data)
kv_attn peaked: chunks opened 6.2% (chunk 0 on the query, rest far)
bf16:      0 mismatches / 128 (vs an independent value-based RNE reference)
evict:     max err 3.544e-07
peel:      mu err 1.066e-06 | r_full err 4.808e-07 | r_peeled err 2.084e-08 | spike index identical
topk:      0 mismatches / 8 (vs qsort: score desc, index asc, then temporal order)
ub_ball:   err 1.372e-05 (f32 sqrt rounding, relative ~1e-7)
```
Nine XL kernels, each checked against an independently written reference (FP64 brute
force, a value-based bf16 rounding, or the spec formula).

Note: `xlc.py` rejects a UTF-8 BOM at the start of a source file (`unexpected character
'\ufeff'`); write `.xl` files as BOM-less UTF-8.
The KV pruning opens 100% of chunks on generic Gaussian data (the bound is loose there)
and 6.2% on peaked data -- the same workload dependence measured in Python and C.
`print(x)` / `newline()` were added to xeno-lang (`xlc.py`) so XL can output without a C driver.
