# Tesla T4 Verification Report — Qwen4-35B-A3B Speed Mode + Full XENO Stack

**Date:** 2026-12-11 | **Commit:** `53f6445` | **Hardware:** NVIDIA Tesla T4 (`sm_75`, 15,360 MiB VRAM), x86_64 Colab (13.6 GB RAM), PyTorch `2.14.1+cu130`, `llama.cpp` `b13112`

## 1. Speed Mode Calibration & Streaming Metrics (`Qwen4-35B-A3B-UD-IQ2_XXS`)

| Profile / Run | TTFT | Decode Throughput | Prefill Throughput | VRAM Peak |
|---|---:|---:|---:|---:|
| `ALL-VRAM-32K-F16-MTP2` (Calib Winner) | — | **61.63 tok/s** | **196.4 tok/s** | 12,487 MiB |
| `ALL-VRAM-32K-F16-MTP1` (Calib Runner-up) | — | 53.79 tok/s | 191.2 tok/s | — |
| Stream Run 1 (Cold, 124 tokens) | 2.50 s | 21.63 tok/s | — | — |
| Stream Run 2 (Warm, 124 tokens) | 0.110 s | 54.28 tok/s | — | — |
| Stream Run 3 (Warm, 124 tokens) | **0.090 s** | **56.15 tok/s** | — | **12,601 MiB** (82.0%) |

- **Headroom:** 2,759 MiB (2.69 GiB) free VRAM at 32K F16 KV context with MTP-2 speculative decoding.

## 2. Deterministic Accuracy Eval (20 Items, `temperature=0.0`, Thinking Off)

- **Overall Score:** **90.0% (18 / 20)**
- **Arithmetic (8/8), Facts & Language (7/7), Sequences & Code (3/3):** **100% (18 / 18)**
- **Failures (2/20, character-level):** reverse `xeno` -> `onezx`; vowels in `subquadratic` -> `3`.

## 3. XENO Lossless Stack Checks — 100% PASS

| Check | Target | Measured Result | Verification |
|---|---|---|---|
| **XN27 Generic Lossless (256 MiB GGUF slice)** | `Qwen4-35B-A3B-UD-IQ2_XXS` | `268.4 MB -> 253.3 MB` (**94.37%**, -5.63% on 2-bit GGUF), 7.6 s (`36 MB/s`) | **`roundtrip bit-exact: True`** |
| **Direct-from-`.xnt` (`XenoInfLinear`)** | `Qwen4-35B-A3B-XENO` shard 33 (`1024x1024` BF16) | `2.10 MB -> 1.51 MB` (**72.22%**), 4.6 ms | **`max|dy| = 0.00e+00`**, `verify=True` |
| **GPU Codec (`scripts/xeno_gpu_codec.py`)** | Tesla T4 (`sm_75`, CUDA) | `torch == C` (**282,079 B** exact match), compress `470.44 ms` / decompress **`25.31 ms`** | **`ALL CHECKS PASS`** |
| **`.xnt` Raw Container (256 MiB slice)** | `Qwen4-35B-A3B-UD-IQ2_XXS` | `268 MB -> 268 MB` (100.00%) | 1 entry verified |

## 4. ExLlamaV3 / EXL3 Scope Note

- **Status:** Deferred (`RUN_EXL3 = False`). Building `exllamav3` from source on Colab 2-vCPU runners plus CPU Engram/PLE RAM overhead is out of scope for quick T4 verification; all core XENO + `llama.cpp` benchmarks are complete and verified.
