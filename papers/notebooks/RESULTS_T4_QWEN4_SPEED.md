# Tesla T4 Verification Report — Qwen4-35B-A3B Speed Mode + XENO Stack

**Date:** 2026-12-11 | **Commit:** `ef91074` | **Hardware:** NVIDIA Tesla T4 (`sm_75`, 15,360 MiB VRAM), x86_64 Colab (13.6 GB RAM), PyTorch `2.14.1+cu130`, `llama.cpp` `b13112`

## 1. Speed Mode Calibration & Streaming Metrics (`Qwen4-35B-A3B-UD-IQ2_XXS`)

| Profile / Run | TTFT | Decode Throughput | Prefill Throughput | VRAM Peak |
|---|---:|---:|---:|---:|
| `ALL-VRAM-32K-F16-MTP2` (Calib Winner) | — | **58.35 tok/s** | 193.2 tok/s | 12,487 MiB |
| `ALL-VRAM-32K-F16-MTP1` (Calib Runner-up) | — | 56.48 tok/s | **205.4 tok/s** | — |
| Stream Run 1 (Cold, 124 tokens) | 2.12 s | 23.27 tok/s | — | — |
| Stream Run 2 (Warm, 124 tokens) | **0.110 s** | 54.77 tok/s | — | — |
| Stream Run 3 (Warm, 124 tokens) | **0.111 s** | **55.56 tok/s** | — | **12,601 MiB** (82.0%) |

- **Headroom:** 2,759 MiB (2.69 GiB) free VRAM at 32K F16 KV context with MTP-2 speculative decoding.

## 2. Deterministic Accuracy Eval (20 Items, `temperature=0.0`, Thinking Off)

- **Overall Score:** **90.0% (18 / 20)**
- **Arithmetic (8/8), Facts & Language (7/7), Sequences & Code (3/3):** **100% (18 / 18)**
- **Failures (2/20, character-level):** reverse `xeno` -> `onezx`; vowels in `subquadratic` -> `3`.

## 3. XENO Lossless BF16 Stack Checks

| Check | Target | Measured Result | Verification |
|---|---|---|---|
| **Direct-from-`.xnt` (`XenoInfLinear`)** | `Qwen4-35B-A3B-XENO` shard 33 (`1024x1024` BF16) | `2.10 MB -> 1.51 MB` (**72.22%**), **3.2 ms** | **`max|dy| = 0.00e+00`**, `verify=True` |
| **GPU Codec (`xeno_gpu_codec.py`)** | Tesla T4 (`sm_75`) | Exit code **`0`** | PASS |
| **`.xnt` Raw (256 MiB GGUF slice)** | `Qwen4-35B-A3B-UD-IQ2_XXS` | `268 MB -> 268 MB` (100.00%) | 1 entry verified |
| **`XN27` on full 11.88 GB GGUF** | 12.7 GiB RAM host | `SIGKILL: 9` (OOM) | Fixed in v2 notebook by slicing to 256 MiB chunk |
