# Qwen4 speed + eval run on T4 (2026-12-11)

Notebook: `papers/notebooks/XENO_T4_QWEN4_SPEED_EVAL.ipynb` (repo HEAD `0bf1722` on Colab).
Environment: Tesla T4 (14.56 GiB reported by torch, 15 360 MiB), sm_75, torch 2.14.1+cu130,
RAM 13.6 GB, llama.cpp build 13112.

## Measured
| metric | value |
|---|---|
| model | Qwen4-35B-A3B `UD-IQ2_XXS` GGUF (12 GB + 11 GB shards) |
| winning profile | ALL-VRAM-32K-F16-MTP2 (vs MTP1: 54.26 tok/s) |
| warm decode (probe) | **60.09 tok/s**, prefill 208.2 tok/s |
| generation (128 max tokens, 3 runs) | TTFT 2.53 s cold / **0.11-0.12 s warm**, **50.3-50.7 tok/s**, 124 tokens |
| VRAM used | 12 601 MiB / 15 360 MiB |
| accuracy (20 deterministic items) | **90 % (18/20)** |
| `.xnt` container on the GGUF | 268 MB -> 268 MB = **100 %** (raw, as expected: not BF16) |

## Accuracy failures (both genuine model errors, 2-bit quant)
- "Reverse 'xeno'" -> `onezx` (expected `onex`).
- "How many vowels in 'subquadratic'?" -> `3` (correct is 5: u, u, a, a, i).

## What failed in the run
- Section 6 (XN27 compression) stopped at the `xeno` CLI build:
  `undefined reference to unified4k_route` -- the gcc line was missing
  `usecases/part3/external/unified4k_selfspec.c -DUNIFIED4K_LIB`.
  Fixed in the notebook; the full command was verified locally (MinGW gcc 15.2: builds OK).
- Sections 7-9 did not run (the assert stopped the notebook). Re-run needed.

## Reading
- The 35B MoE really runs on a T4 at ~50 tok/s with 32K context in 2-bit, with ~12.6 GB VRAM.
- The 90 % accuracy is on small checkable items; two failures are real quantization errors.
- Not claimed: any quality parity with a bigger quant, or speed on other GPUs.
