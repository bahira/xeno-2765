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

## Second run (HEAD `ef91074`): fixes confirmed, one new limit
| metric | value |
|---|---|
| winning profile | ALL-VRAM-32K-F16-MTP2 (MTP1: 56.48 tok/s) |
| warm decode (probe) | **58.35 tok/s**, prefill 193.2 tok/s |
| generation | TTFT 2.12 s cold / **0.11 s warm**, **54.8-55.6 tok/s**, 124 tokens |
| VRAM | 12 601 MiB / 15 360 MiB |
| accuracy | **90 % (18/20)**, same two failures (reproducible) |
| `.xnt` on the GGUF | 100 % (raw) |
| XenoInfLinear | in_proj_z.weight 1024x1024: **72.22 %** ratio, max err **0.0**, 3.2 ms |
| XN27 on the full GGUF | **killed (SIGKILL = OOM)**: 11.88 GB file on 12.7 GB RAM |

- The CLI holds the whole file in RAM, so the notebook now compresses a 256 MB
  slice of the GGUF instead of the whole file (honest: it is a slice ratio).
- The GPU codec cell ran (exit 0) but its output was not captured; the script now
  exits nonzero when a check fails and the cell uses `check=True`, so a silent
  failure can no longer pass.
- Not verified: the 256 MB XN27 slice and the codec check on T4 (next run).

## Reading
- The 35B MoE really runs on a T4 at ~55 tok/s with 32K context in 2-bit, ~12.6 GB VRAM.
- The 90 % accuracy is on small checkable items; the two failures are real
  quantization errors and they reproduce across runs.
- Not claimed: quality parity with a bigger quant, or speed on other GPUs.
