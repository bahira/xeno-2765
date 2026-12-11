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

## Second run (complete notebook, 14 cells): 13/14 PASS
Same environment. Reproduced numbers: parity driver identical (denoise 1.0e-7, MPPI 5.0e-9,
KV 2.5e-8, bf16 0/128, topk 0/8, peel spike 15 vs 15); Plato now passes (download allowed);
dense bf16 `F.linear`: CPU 3.278 ms vs GPU 0.137 ms (**24.0x**).
- SPEAR on T4: XL flags exp 0.95x, softmax 1.09x, pareto 1.04x; at -O2 0.45-0.59x.
- GPU-ready KV pruning: generic 0.30x (100% open), peaked **0.62x** (0.8% open, out err 1.5e-8).
  Still slower than one dense torch op on a T4 -- the honest limit of exact pruning here.
- **The one FAIL**: the custom CUDA kernel cell could not compile because Colab has no
  `ninja` (`RuntimeError: Ninja is required to load C++ extensions`). The kernel code
  itself was never exercised. Fixed in the notebook: the cell now `pip install -q ninja`
  before `load_inline`. **Not verified yet** -- it needs a re-run of that cell on T4.
