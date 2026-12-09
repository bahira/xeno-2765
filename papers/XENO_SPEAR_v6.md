# Roofline & Bit-Exactness in Edge Neural Systems: XENO-2765 + SuperSpear (v3–v6)

**Date:** December 9, 2026 · **Target ISA:** x86_64 AVX2 + FMA · **Contract:** `memcmp == 0` (lossless bit-exact) + numerical parity audit

## 1. Executive Summary

Combining **XENO-2765** (adaptive 6-mode lossless block compression + in-register/L1 SIMD unpacking) with **SuperSpear** (Pareto-optimal algebraic/minimax kernels without `libm` transcendental calls) addresses both sides of the CPU/Edge Roofline model: memory bandwidth pressure and arithmetic/transcendental latency.

Across all integrated v3–v6 modules (`core/bf16/xeno_bf16_v3.{h,c}`, `xenocc/codegen/`, `usecases/part3/`, `benchmarks/spear/`, `tests/`, `bindings/python/xenocodec/`), **100% of bit-exact codecs passed `memcmp == 0`** under both **GCC 13.3** and **Clang 18.1** with `-Wall -Wextra -Werror` (**14/14 CTest suites PASS**):

| Suite / Benchmark | Ratio (`memcmp == 0`) | 8-Thread Lab Reference | 2-Core AVX2 CI VM Verification | Numerical / Integrity Audit |
| :--- | :---: | :---: | :---: | :--- |
| **Combo #1: LLM Edge FFN** (`4096→11264→4096`, 264 MiB BF16) | **76.66%** (`202.38 MiB`) | **1.66×** (`46.05 → 27.81 ms`, 8T) | `0.94×` (`34.17 → 36.48 ms`, 2T) | `max_abs_err = 6.32e-6`, `memcmp == 0` |
| **Combo #2 v3: Fintech / HFT** (`262k` contracts × 32 B) | **9.29%** (`2.97 B/quote`) | **5.56×** (`23.96 → 4.31 ns`) | **6.08×** (`48.94 → 8.05 ns`) | `max_rel_err = 3.41e-11`, `memcmp == 0` |
| **Combo #3: Symbolic Physics** (`1M` FP32 damped oscillator) | **48.31%** *(vs 90.24% Δ-ULP)* | **1.87× smaller** | **1.87× smaller** | `memcmp == 0` |
| **v4 #1: Fused AVX2 AdamW + XENO v3 Repack** | **77.15–77.24%** | **1.40×** (`3072×1024`) | **1.41×** (`512×512 --ci`) | `max_abs_err = 3.73e-9`, `memcmp == 0` |
| **v4 #2: Bit-Exact XENO-BF16 KV-Cache Attn** (`SEQ=8192, 128 MiB`) | **78.71%** (`-27.25 MiB/layer`) | `0.53×` (capacity trade-off) | `0.75×` (capacity trade-off) | `max_abs_err = 1.68e-8` (0 PPL loss) |
| **v4 #3: HFT Zero-Buffer Fused Decode→SPEAR PMT** (`524k`) | **9.29%** (`2.97 B/quote`) | p50 **1.25×**, p95 **1.53×**, p99 **1.34×** | p50 **1.30×**, p95 **1.22×**, p99 **1.15×** | `max_rel_err = 3.41e-11` |
| **v4 #4: `.xeno` 64B Container + `mmap` + Adversarial Fuzzing** | **78.71%** (`407.07 KiB`) | `5054/5054 PASS` | `5054/5054 PASS` (POSIX + Win32) | CRC32 + `54/54` edge + `5000/5000` fuzz |
| **v5.1: Runtime CPUID Multi-ISA Dispatch** | — | **4.50×** (AVX2+FMA vs scalar) | Verified AVX2+FMA dispatch | Cross-ISA parity `< 1e-4` PASS |
| **v5.2: Progressive 3-Tier Inference** (`8b / 12b / 16b exact`) | 50% / 75% / 100% | T1 `0.9115`, T2 `0.9996`, T3 exact | T1 `9.85 GB/s`, T2 `0.99957`, T3 exact | Tier 3 `cos=1.0000000`, `memcmp == 0` |
| **v5.3: SPEAR AVX2 RMSNorm & Softmax** (`zero libm`) | — | RMSNorm **1.94×**, Softmax **7.29×** | RMSNorm **2.78×**, Softmax **7.02×** | `err = 1.19e-6` / `1.16e-8` |
| **v5.4: `xenocodec` CLI (`xeno pack / info / verify`)** | **77.15%** (`1.00→0.77 MiB`) | CRC32 + `memcmp == 0` | Pure PyTorch (zero NumPy), PASS | CRC32 + `memcmp == 0` |
| **v6.1: Neural-Git Delta + Symbolic Surface ULP** | **21.54%** / **25.00%** | `memcmp == 0` | Surface **2.99×** smaller vs Δ-ULP | `memcmp == 0` |
| **v6.2: Cache Auto-Tune Sweep + MCP→XENO-CC Bridge** | — | `M_tile` sweep + live `-Werror` | Peak **29.16 GB/s** (`M=64`), MCP PASS | `max_abs_err = 1.06e-3` (`≤ 8 YMM`) |
| **PyTorch Mini-LLaMA Training** (`2L, d=512, d_ff=1536`) | **72.09–72.10%** | `0.64×` vs OpenBLAS (10 steps, 8T) | `0.41×` vs OpenBLAS (5 steps, 2T) | `max_loss_diff = 5.70e-5`, `memcmp == 0` |

## 2. Honesty & Roofline Boundary Notes

* **Thread & DRAM Roofline:** On the 264 MiB LLM FFN block, the **1.66×** end-to-end speedup appears once memory bandwidth saturates across 8 threads; on a 2-core VM (`OMP_NUM_THREADS=2`), compute dominates and XENO+SPEAR runs at `0.94×` while preserving identical **76.66%** compression and `memcmp == 0`.
* **Compute-bound L3-resident training:** When Mini-LLaMA (`4.5 MiB`) fits in L3 cache, OpenBLAS assembly micro-kernels outpace C99 `6×16` unpack+GEMM (`0.41×` on 2 cores, `0.64×` on 8 cores). Speedups materialize when weights exceed L3 or when `libm` transcendentals dominate (HFT `6.08×`, Softmax `7.02×`, RMSNorm `2.78×`, Fused AdamW+repack `1.41×`).
* **Lossless KV-cache capacity vs bandwidth:** XENO-BF16 compresses KV-cache to **78.71%** (**−27.25 MiB/layer** at `seq=8192`, `max_abs_err = 1.68e-8`, zero perplexity degradation), trading unpack compute for memory footprint reduction.

## 3. Reproducing Everything

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DXENO_WARNINGS_AS_ERRORS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure --verbose
```

For full v3 charts and structured JSON results, see [`papers/benchmarks/v3_2026-12-09/`](benchmarks/v3_2026-12-09/).
