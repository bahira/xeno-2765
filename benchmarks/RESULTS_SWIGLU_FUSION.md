# SwiGLU fusion results (issue #17) - 2026-12-08

Fused the SPEAR `.fast` SiLU approximation (`bench_silu_kernel.c`, the
`1.016356*relu(x) - 0.15849` slot) into the SwiGLU pattern `SiLU(x) * y`
(the FFN activation used in `usecases/part3/external/unified4k_selfspec.c:509`:
`G[b][i] = silu_f(G[b][i]) * U[b][i]`).

New bench: `benchmarks/bench_swiglu_fusion.c`
Build: `gcc -O3 -mavx2 -mfma bench_swiglu_fusion.c -o bench_swiglu_fusion.exe -lm`

Variants, N = 16,777,216 elements, x ~ N(0, 1.5) (activation-like),
y ~ N(0, 1) (up-projection-like), fixed seed 12345, best-of-9 timings:

| variant | what it does | ns/el |
|---|---|---:|
| exact | `silu_exact(x) * y` (libm expf) | 66-94 |
| unfused | `.fast` SiLU into tmp, then a 2nd multiply pass | 3.0-3.6 |
| fused | one AVX2 pass: `(1.016356*max(x,0) - 0.15849) * y` | 1.7-2.3 |

## Deterministic evidence (primary)

- **bitwise fused == unfused: YES** (identical arithmetic, one pass vs two).
- **max abs err vs exact SwiGLU: 7.513e-01** on the fixed-seed sample.
- **analytic bound holds**: err(i) = |dSiLU(x_i)| * |y_i|, so
  max err <= max|dSiLU| * max|y| = 1.585e-1 * 5.309 = 8.414e-1 >= 7.513e-1. OK.
- The error is *not* a new error: fusion does not change the approximation,
  it only multiplies the standalone SiLU error (1.585e-1) by |y|. On this
  sample max|y| = 5.309, hence ~7.5e-1. Relative error is unbounded near
  exact-SwiGLU zeros, as with any activation approximation.

## Timings (bands, 4 runs, machine-state dependent)

- fused vs unfused: **1.6x - 2.0x** (runs: 1.79, 1.82, 1.61, 2.00)
- fused vs exact: **40x - 47x** (runs: 47.4, 39.7, 41.3, 43.7)

The gain is memory traffic, not compute: unfused touches x, tmp(write),
tmp(read), y, out = 5 passes; fused touches x, y, out = 3 passes. At 64 MB
per array (4 MB L3) the kernels are bandwidth-bound, so ~1.6-2.0x is the
expected band and matches.

## Honest notes

- The fused kernel inherits the `.fast` slot's approximation error; it is
  **not** exact SwiGLU. Absolute error on realistic |y| scales linearly with
  |y| (bound above). If a tighter approximation is needed, the repo already
  has `spear_silu_pw8/pw16` (`benchmarks/xeno_spear_act.c`); the same one-pass
  fusion applies to them unchanged.
- This is the affine `.fast` slot, not the `vpshufb` LUT of `xeno_wild.c` (E);
  the fusion mechanics are identical for either. The external 8-core run
  reported 0.36x for the LUT-ALU fused into a full SwiGLU *model* (token
  mismatch, negative result, `docs/XENO_SYSTEM.md`); that number is a
  whole-model measurement on different hardware, not comparable to this
  kernel-level band.
- Not checked: end-to-end model effect (top-1 agreement) of the fused kernel
  inside a real FFN; only kernel-level speed and error are measured here.
- Not done: adding the bench to `bench_all.ps1` (out of scope, one line if
  wanted later).
