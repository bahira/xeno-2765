# XL ports (xeno-lang)

`xeno_kernels.xl` is written in **XL** (https://github.com/bahira/xeno-lang), the
statically shaped language that compiles to C99. It ports the computational core of the
paper experiments:

| XL kernel | Source paper | Python reference |
|---|---|---|
| `denoise` (exact Tweedie denoiser, ln Z, S, N_eff) | XENO-SCHRÖDINGER-FLOW | `scripts/xeno_schrodinger_flow.py` |
| `ub_ball` (isometric `UB_ball,L2`) | XPv4 / both papers | same |
| `mppi_control` (isometric advantage embedding) | XENO-MPPI | `scripts/xeno_mppi_pendulum.py` |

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
denoise: D* err 1.024e-07 | lnZ err 1.842e-07 | S err 1.236e-07 | Neff XL 4.2903 ref 4.2903
mppi:    u* XL -0.106233 ref -0.106233 | err 5.008e-09
ub_ball: XL -116.942841 ref -116.942827 | err 1.372e-05
```
The `ub_ball` absolute error of 1.4e-5 on a value of -116.9 is f32 `sqrt` rounding
(relative error ~1e-7), not an algorithmic difference.
