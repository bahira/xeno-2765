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
- The one FAIL was the custom CUDA cell: no `ninja` in Colab. The notebook now installs it.

## Third run (with `ninja` installed): 14/14 PASS, but the custom kernel was WRONG
The custom CUDA kernel compiled (95 s) and ran, yet its output did not match the dense
reference: **out err 3.46 (generic), 1.91e-2 (peaked)**, and 100% chunks open in both.
Root cause found by inspection and confirmed with a CPU emulation of the kernel indexing:
`base = idx[c] * page` is already a KEY row, but the code indexed
`K[base + t * 64 + k]`, i.e. row `idx[c] + t` instead of `idx[c] * page + t` -- wrong rows,
and out of bounds for large chunk indices. Fixed to `K[(row0 + t) * 64 + k]` (same for V);
a CPU emulation gives err 0 with the fix and 3.15 before it.
Second issue: the notebook's "peaked" keys were `K.clone()` with 512 near keys, so the
chunk bound could not prune (100% open). Now `randn + 8` with 512 keys near q, like the
script. The cell now also reports FAIL when out err >= 1e-3 instead of always PASS.
**Not yet verified on GPU** -- needs one more T4 run of the kernel cell.

## Fourth run (kernel fixed): 14/14 PASS, the kernel is now CORRECT on the GPU
- custom CUDA kernel (compiled in 86.5 s): generic **out err 7.15e-07** (100% open,
  3.618 ms vs dense 0.711 ms, 0.20x); peaked **out err 4.84e-08** (0.8% open, 1.038 ms vs
  dense 0.711 ms, 0.68x). The indexing fix is confirmed on hardware.
- Honest reading: exact, but still not faster than one dense torch op at 65536x64. With
  0.8% open the kernel only does ~8 chunks; the Python bound bookkeeping and the fp32
  atomic contention dominate. Exact pruning pays when dense attention is memory-bound
  (a real KV cache), not on this shape.
