<div align="center">

# ⚡ XENO × SuperSpear (`v0.9.1`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25120890.svg)](https://doi.org/10.5281/zenodo.25120890)

**Bit-exact lossless compression, 1M-token exact retrieval & pure-C SIMD training/inference (`memcmp == 0`).**
Zero accuracy loss. Zero hidden asterisks. Full negative controls published.

*Real Qwen2.5-0.5B BF16: **66.40%** storage · **72.54%** live RAM (`290/290` exact) · **1M XPv4 `0.129 ms` (`1,085×`)** · **152K Vocab `4.59×`** · **SSA KV `7.54×`** · **Pure-C Trainer `2,304 tok/s`** · **T4 CUDA GEMV `2.85×` (`222 GB/s` VRAM, `320 GB/s` equiv.)***

`v0.9.1` `C99` `AVX2 / AVX-512` `CUDA sm_75+` `x86_64 asm (+ Arm64 scalar)` `Zero-Aware tANS-11` `XPv4 1M` `100M-Bitbucket` `GIGA-1B` `36Q Kronecker` `Vocab Horizon` `PyTorch CPU` `llama.cpp` `21/21 CTest CI ✓` `7/7 CI jobs ✓`

</div>

---

> **At a glance (`v0.9.1`)** · **7/7 CI jobs GREEN** (`ubuntu-gcc`, `ubuntu-clang`, `windows-mingw64` `-Werror`, `PyTorch/xeno_py`, `CLI/OSFS/NASM`, `GitHub Pages`) · **21/21 CTest suites + ASAN/UBSAN PASS** · **290/290 real Qwen2.5-0.5B BF16 tensors verified `memcmp == 0`** · **6 standalone CUDA kernels** in `core/cuda/` · **100% reproducible via [`bench_repro.sh`](bench_repro.sh)**.

## Scope: what XENO is (and is not)

XENO is a **lossless BF16 codec plus compressed-domain compute toolkit**: it
stores and reads BF16 tensors bit-exactly, and exposes the compressed data to
inference, retrieval and exact-arithmetic kernels.
