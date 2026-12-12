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

## Third run (HEAD `b3c136a`): all sections pass
| metric | value |
|---|---|
| winning profile | ALL-VRAM-32K-F16-MTP2 |
| warm decode (probe) | **60.92 tok/s** |
| generation | TTFT 1.92 s cold / **0.09 s warm**, **52.9-53.1 tok/s** |
| accuracy | **90 % (18/20)**, same two failures, third time |
| XN27 on a 256 MB GGUF slice | 253.3 MB = **94.37 %**, 6.6 s (40 MB/s), **roundtrip bit-exact** |
| XenoInfLinear | 72.22 % ratio, max err 0.0, 4.0 ms |
| GPU codec (torch on T4) | exit 0 = every check passed (torch==C, roundtrip, GPU roundtrip) |

- IQ2_XXS data is already 2-bit, so XENO only shaves ~5.6 % off it -- expected, the
  codec compresses BF16, not 2-bit codebooks.
- The codec cell now prints the script output (it was only showing the
  CompletedProcess repr); the exit code already proved all checks passed.
- Speed varies run to run (50.7 / 55.6 / 53.1 tok/s) on a shared T4; the profile choice
  is stable.

## Fourth run: GPU codec confirmed, EXL3 left off
- GPU codec (torch on the T4, `device: cuda`): `ALL CHECKS PASS` -- torch decode == C
  decode, roundtrip, and the GPU roundtrip are all exact on hardware.
- The EXL3 probe was not run: the user disabled it (`RUN_EXL3 = False`, "too long" --
  the exllamav3 build plus a 10-15 GB download). It was then removed from the
  notebook to keep it light; only a short note remains, unverified on T4.
- Best decode this run: 56.15 tok/s, accuracy 90 % (same two failures).

## Fifth run (HEAD `c58ed9d`): full v3 GPU decode + tok/s benchmark
| metric | value |
|---|---|
| winning profile | ALL-VRAM-32K-F16-MTP2 (warm probe 57.40 tok/s; MTP1 52.27) |
| generation | TTFT 2.53 s cold / **0.12 s warm**, **51.0-51.2 tok/s** |
| accuracy | **90 % (18/20)**, same two failures (`onex`->`onezx`, 5 vowels -> 3) |
| XN27 on a 256 MB GGUF slice | 253.3 MB = **94.37 %**, 5.8 s, roundtrip bit-exact |
| XenoInfLinear | in_proj_z 1024x1024: 72.22 %, max err **0.0**, 5.2 ms |
| v3 decode (1024x1024), host C AVX2 | **1.3 ms** |
| v3 decode (1024x1024), torch on the T4 | **581.8 ms cold** (~8.5 ms/linear steady state) |
| device decode == C | **True** (bit for bit) |
| GPU forward (device decode + matmul) | 121.6 ms, max err 0.0 |
| GPU v7 codec | `ALL CHECKS PASS`; compress 325.41 ms, decompress 16.96 ms |
| tok/s benchmark (12L h1024, 16 decode steps) | block linears **336.1 -> 191.9 MB (57.1 %)**, baseline **81.71 tok/s**, xeno device-decode **1.40 tok/s = 0.02x** |

> Correction: the 336.1 MB denominator counted the untouched dense lm_head. The
> replaced linears are 270.5 MB, so the packed layer is 70.9 % of them (29.1 %
> saved), not 57.1 %. `bench_tok_s.py` now uses the packed modules' own dense size.

- The torch v3 decode is **correct but much slower** than the C AVX2 host decode on a T4
  (the per-block gather/unpack is launch- and bandwidth-bound, and batch 1 gives the
  matmul nothing to amortise the decode over). `_forward_chunked` therefore keeps the C
  host decode as the default; the device decode is opt-in (`device_decode=True`,
  `XenoInfLinear.device_decode`). The next run also measures the host-decode variant in
  the tok/s table.
- The decoder loop benchmark is a synthetic Qwen-shaped stack, not Qwen4: llama.cpp runs
  the real model and our layers cannot be injected into it.
- The codec's value is RAM (29.1 % of the block linears saved, 70.9 % ratio),
  not tok/s at batch 1.

## Sixth run (HEAD `97c9438`): host-decode variant measured
| metric | value |
|---|---|
| winning profile | ALL-VRAM-32K-F16-MTP2 (warm probe 62.00 tok/s; MTP1 55.89) |
| generation | TTFT 1.93 s cold / **0.09-0.11 s warm**, **55.2-56.7 tok/s** |
| accuracy | **90 % (18/20)**, same two failures |
| v3 decode (1024x1024) | host C **0.8 ms** | torch on T4 **388.4 ms** |
| device decode == C | **True** |
| GPU forward | 72.6 ms, max|dy| 4.88e-04 (bf16 matmul now, so not 0) |
| GPU v7 codec | `ALL CHECKS PASS` |
| tok/s (12L h1024, 16 steps) | baseline **90.21**, xeno host-decode **7.40 (0.08x)**, device-decode **1.59 (0.02x)** |

- So even the host-decode path is ~12x slower per token: 84 linears x ~0.8 ms of decode
  is already ~67 ms/token, before copies and conversions. The decode cost is per weight
  element, the matmul per weight element AND token, so batch 1 cannot amortise it.

## Seventh run (HEAD `c84092b`): sweep crashed (SIGSEGV)
- `bench_tok_s.py` exited with signal 11 (`"tok_s": {"exit": -11, "lines": []}`): the
  per-module pinned staging cache times 84 layers times the sweep's 4096-row chunks
  reserved gigabytes of pinned memory. A second hazard was a real race: the async
  pinned-to-device copy could still read the stage while the next chunk overwrote it.
- Fixed: one shared staging buffer per shape (module-level cache, pinned only below
  64 MB) and a CUDA event that the next decode waits on before reusing it.
- Everything else in that run was fine: Qwen4 53.84-53.87 tok/s, accuracy 90 %, codec
  `ALL CHECKS PASS`, v3 device decode bit-exact (461.5 ms vs 0.8 ms host).
- Not verified: the fixed sweep on T4 (next run).

## Eighth run (HEAD `4877b14`): still SIGSEGV, the real cause
- Same signal 11, empty stdout (block-buffered) and stderr. The pinned fix was not
  the cause.
- Root cause: `bench_tok_s.py` calls `XenoInfLinear.from_linear(dense)` on a layer
  that is already on CUDA in the micro-benchmark. The C packer dereferences the
  weight as host memory, so a CUDA weight segfaults.
- Fixed: `from_bf16` / `from_linear` copy the weight to the CPU first (always
  correct, whatever the caller passes); test added for strided inputs.
- The notebook cell now runs the bench with `-u -X faulthandler` and prints stderr
  even on a crash, so the next failure names its exact line.
- Two overheads were then removed: pinned staging is now cached per module instead of
  being allocated (cudaHostAlloc) on every forward call, and `bench_tok_s.py` now also
  runs a linear micro-benchmark across batch sizes to show where the codec wins.

Local CPU micro-benchmark (one 1024x1024 linear, min of 5): batch 1 -> 0.50x,
batch 16 -> 4.12x, batch 128 -> 20.09x. On a GPU the dense matmul is far faster, so
expect smaller ratios there, but the direction is the same: the codec pays off when a
decoded weight serves many tokens (prefill / large batch), not during single-token decode.

## Reading
- The 35B MoE really runs on a T4 at ~55 tok/s with 32K context in 2-bit, ~12.6 GB VRAM.
- The 90 % accuracy is on small checkable items; the two failures are real
  quantization errors and they reproduce across runs.
- Not claimed: quality parity with a bigger quant, or speed on other GPUs.
