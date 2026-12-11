# T4 run of XENO_XL_SPEAR_AUTO_GPU_T4.ipynb (2026-12-11)

Environment: Tesla T4, CUDA 13.0, Python 3.13.18, gcc 13.3, 2 logical cores.
The notebook was run end to end on Colab; this file records its actual outputs and the
honest reading of them.

## What passed
- XL compiler suite: **59 tests OK**; generics **15 OK**; `print`/`newline` end to end OK.
- Nine XENO-2765 kernels in XL (`parity_driver`): identical errors to the local run
  (denoise 1.0e-7, MPPI 5.0e-9, KV 2.5e-8, **bf16 0/128**, **topk 0/8**, peel spike 15 vs 15).
- Paper experiments: exact denoiser with N_eff 10511 -> 1.49 (errors ~1e-15), MPPI pendulum
  16.7 ms/step, closed loop 2.350 -> -1.665 rad.
- XL -> CUDA codegen emitted `xeno_kernels.cu`.
- Dense bf16 `F.linear` [1x4096]@[4096x4096]: CPU 3.109 ms vs **GPU 0.137 ms (22.7x)**.

## What was negative (kept, not hidden)
1. **SPEAR primitives: XL ~= C on Colab.** With the XL flags: exp 1.10x, softmax 0.99x,
   pareto 1.03x (local machine: 8-17x). At -O2: 0.43-0.55x. The local advantage came from
   the C reference not being vectorized there; gcc 13.3 vectorizes it too. The XL claim is
   therefore "same source, vectorized" -- not a universal speedup.
2. **KV pruning on the GPU: 0.26x generic, 0.44x peaked** (0.8% of keys opened, exact:
   out err 0 and 1.5e-8). A single dense torch op beats many small kernel launches; exact
   pruning pays only when the dense attention is memory-bound (a real KV cache), not on a
   65536x64 matmul.
3. **Plato cell failed** with an HF `OSError`: the script forced `local_files_only=True`.
   Fixed: `XENO_LOCAL_ONLY=0` now allows the download (default stays offline).
