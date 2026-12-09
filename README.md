<div align="center">

# ⚡ XENO × SuperSpear (`v0.9.0`)

**Bit-exact lossless compression & SIMD inference for BF16 LLMs, KV-caches, telemetry & verifiable math.**
`memcmp == 0` everywhere. Zero accuracy loss. No asterisks.

*Real Qwen2.5-0.5B BF16: **66.40%** storage · **72.54%** live RAM (`290/290` exact) · SSA KV **7.54×** · DeepSeek mHC **7.15×** · T4 CUDA **320+ GB/s** · screen video **3.60%***

`v0.9.0` `C99` `AVX2 / AVX-512` `CUDA sm_75+` `x86_64 asm` `Zero-Aware tANS-11` `XPv4 1M` `PyTorch CPU` `llama.cpp` `20/20 CTest CI ✓` `Linux ✓` `Windows ✓`

</div>

---

> **At a glance (`v0.9.0+`)** · **20/20 CTest suites PASS** (GCC 13, Clang 18, Windows MinGW64 `-Werror`, PyTorch CPU, ASAN+UBSAN clean) · **290/290 real Qwen2.5-0.5B BF16 tensors verified `memcmp == 0`** · **Native `libxeno_xpv4` 1M-token exact engine** (`490–1,085×` speedup, `0/102,400` bound violations) · **6 standalone CUDA kernels** in `core/cuda/` · **100% reproducible**.

## Direct Use Cases — Ready Today

| Use Case | What XENO Gives You | Verified Number | Entry Point |
|---|---|---|---|
| **1. Shrink BF16 LLMs on Disk / HF Hub (Lossless)** | Drop-in replacement for `gzip`/`zstd`/`lzma` on BF16 checkpoints — **near Shannon limit** (`65.55%`), **186–340× faster encode than `lzma -9`**, CRC32-verified | **`66.40%`** on real `Qwen2.5-0.5B` (`942 → 626 MiB`, `-317 MiB`, `290/290` exact) · **`66.32%`** on full `Qwen4-35B-A3B` (`113.65 → 75.38 GB`, 33/33 shards) | `xenocodec.pack_bf16_storage()` / `qwen4_xnt.py` (zero-disk `mmap` loader) |
| **2. Cut Live BF16 Weight RAM in `llama.cpp` & PyTorch** | Row-aligned random-access BF16 weights (`Mode 0x07` Top7-3Bit + `0x06` NF12 + `SubBlk64`) with **fused in-register GEMV** & `vmovntdq` RFO bypass | **`72.54%`** RAM on real `Qwen2.5-0.5B` (`-259 MiB`, `5.29–6.13 GB/s` 2T) · **`96.9%` prefill parity** (`pp512 = 96.9` vs `100.0 t/s` in `llama.cpp`) | [`integrations/llama.cpp/`](integrations/llama.cpp/README.md) · `xenocodec.XenoV3Linear` |
| **3. Sub-Millisecond Exact 1M-Token Retrieval (`libxeno_xpv4` / Codex v8.0)** | Native 3-tier L3/L2/L0 dual-bound (`UB_box ∩ UB_ball`, `0/102,400` viol) engine + 1-pass Thermodynamic Oracle + zero-rebuild **Dinkelbach ROCS/Sharpe**, **Veronese 10D ray**, **FGT 63D**, **OMP**, **Meet-in-the-Middle QUBO**, **Hestenes SVD / Adjoint Plato's Key** & **Loop-CG** | **1M tokens `0.285 ms` (`490.7×` INT8) / `0.129 ms` (`1,085×` INT4)** (`1/65,536` ck, `cos=0.99998`) · **1M ROCS `0.654 ms`** · **1M Sharpe `1.527 ms`** · **24Q QUBO `0.128%` ck** · **SVD `rec=3.8e-14`** | [`core/xpv4/xeno_xpv4.h`](core/xpv4/xeno_xpv4.h) · [`CODEX_V8_XPV4_VERIFICATION.md`](docs/research/CODEX_V8_XPV4_VERIFICATION.md) |
| **4. Sparse Paged KV-Cache & LoopLM (`LoopKV v2`)** | Lossless paged KV decode (`xeno_v3_unpack_pages_bf16`), inter-loop XOR-delta (`21.87%`), SPEAR causal eviction (`4.5S+A+R`, **`+2.77 pts` vs H2O** on real Qwen KV), **`1-Spike Peel`** isometric $L_2$ pruning + 1-pass **`N_eff`** flat-attention guard | **SSA Top-4% `7.54×` faster** than dense @ `71.90%` RAM (beats NF12 in size & speed) · **Huginn 32-loop KV `36.86%`** (`2.71×` smaller) | [`core/bf16/xeno_loopkv_v2.c`](core/bf16/xeno_loopkv_v2.c) · `bench_loopmax_xeno.c` |
| **5. Zero-`libm` Algebraic Neural & Finance Kernels** | Drop-in AVX2/AVX-512 kernels with zero `libm` calls: **DeepSeek mHC `4×4` Sinkhorn**, Dual-Slot Pareto `exp(x)` (0 OOD blow-up), `RMSNorm`, `Softmax`, `SwiGLU`, fused `AdamW+repack`, FP64 `Exp2` HFT pricing | **mHC Sinkhorn `7.15×`** (`err = 7.45e-7`) · **Softmax `7.5–9.2×`** · **RMSNorm `2.78×`** · **HFT quotes `9.29%` & `6.08×`** (`rel_err = 3.4e-11`) | `xenocodec.spear_mhc_sinkhorn()` · `spear_exp_pareto_prec()` |
| **6. Bit-Identical AI (`xeno_exact`) & Standalone CUDA (`core/cuda/`)** | Pure-integer `1T == NT` BF16 GEMV, Kulisch/Welford (`err=0.0`), **Freivalds $\mathbb{F}_{2^{61}-1}$ (`100/100` cheats)**; 6 standalone `sm_75+` CUDA kernels (incl. 15-bit `__dp4a` XPv4 & `Top7-3Bit` v2.1) | **T4 CUDA `320–334 GB/s` eff.** (`2.5–3.6×` vs raw) · **Screen video `3.60%`** (`4.5×` smaller than FFV1 @ 45 fps) | [`core/exact/xeno_exact.h`](core/exact/xeno_exact.h) · [`core/cuda/`](core/cuda/README.md) |

## Why XENO

Generic compressors see bytes. **XENO sees the physics of your data**: float exponent
distributions, temporal autocorrelation, sensor dynamics, planar image structure. It
routes each stream to the transform that matches its statistics — then vectorizes the
decode path (Mode `0x07` Top7-3Bit 4-op AVX2, Mode `0x06` NF12 shift-nibble, fused
in-register GEMV, non-temporal `vmovntdq` stores, runtime AVX-512 dispatch, zero-aware
5-lane GPR tANS, and hand-written assembly where gcc leaves 1.25–1.61× on the table).

The contract is simple: **every single lossless result below is verified bit-exact (`memcmp == 0`)**,
and every honest boundary or falsified idea is documented openly in
[`docs/research/PAPERS_MATH_JEWELS_AUDIT.md`](docs/research/PAPERS_MATH_JEWELS_AUDIT.md).

## Numbers (this machine unless marked paper)

| Domain | XENO | Reference | Verified |
|---|---|---|---|
| 🧠 Real `Qwen2.5-0.5B` BF16 — **Storage Tier** (`v0.9` tANS-11) | **`66.40%`** (`942.29 → 625.65 MiB`, `-316.64 MiB`) | `lzma -9`: `70.34%` (186–340× slower encode) · Shannon limit `65.55%` | **290/290 `memcmp == 0` + CRC32** ✅ |
| ⚡ Real `Qwen2.5-0.5B` BF16 — **Live RAM Tier** (`v0.9` Mode `0x07`) | **`72.54%`** (`942.29 → 683.57 MiB`, `-258.73 MiB`, `5.29–6.13 GB/s` 2T) | NF12-12b: `75.1–75.6%` · row-aligned random access + fused GEMV | **290/290 `memcmp == 0`** ✅ |
| 🔒 Screen capture video | **3.60%** of raw @ 45 fps encode | FFV1 16.2% · utvideo 26.6% → **4.5× smaller than FFV1** | bit-exact ✅ |
| 🎥 Camera footage | 35.9%, decode >100 fps | x264rgb 3.0% (wins on pans — we say so) | bit-exact ✅ |
| 📡 Progressive inference | 1 file → 3 tiers: 4-bit **3.71×** · 8-bit 1.92× (cos 0.9997) · 12-bit exact | no second draft model, 0 B extra RAM | exact @ T2 ✅ |
| 🦴 glTF skeletal animation f32 | **40.15%** (paper) · **24.19%** synthetic, **61.45%** real CesiumMan | gzip -9: 91.9% paper · 91.71% / 57.46% here | bit-exact ✅ |
| 🏔️ Heightmaps int32 | **12.08%** (paper) · **22.21%** on 512² terrain | gzip -9: 42.8% paper · 41.36% here (1.86–3.5× smaller) | bit-exact ✅ |
| 🛰️ Multi-sensor blackbox | **~25%** | IMU f32 + encoders + RGB + JSON, auto-routed | bit-exact ✅ |
| 🐝 16 model variants (SWARM) | 512 → **100.8 MiB** (5.08×) | hot-swap in 0 ms @ 26.9 GB/s | bit-exact ✅ |
| 🧬 Checkpoint deltas (Neural-Git) | step 50→51: **13.9%** (7.19×) · LoopKV XOR-Δ **21.87%** | 10 model versions in the space of 1–3 | bit-exact ✅ |
| ⚙️ ELF + 48 MiB `.rodata` (XENO-CC) | **−25%** size here · paper 4.9× vs `gcc -O3` | 1.63× vs `gcc -O3` here, 0.33× of hand AVX2 (paper 1.62×) | outputs match ✅ |

Main validation rigs: Ubuntu 24.04 Xeon AVX2+FMA (CI/2T) & i7-7660U (2C/4T) Windows 11 MinGW64;
reference lab rig: 8-core Linux Haswell AVX2 + Tesla T4 (`sm_75`). Honest caveat: lossless
`batch=1` GEMV speedups require high-core-count DRAM saturation (8T+) or GPU HBM; on 2 CPU cores,
ratios, exactness, batched prefill parity (`96.9%`), and transcendental/sparse-KV speedups (`6–11×`) hold in full.

## Public-corpus shootout (reproducible)

Same machine, public files: `xeno b <file>` for XENO vs miniz -9 (deflate),
`npx gltfpack -cc` for Meshopt, `npx @gltf-transform/cli draco` for Draco.

| Input | Raw | XENO (lossless) | deflate -9 | Draco | Meshopt |
|---|---:|---:|---:|---:|---:|
| tinyshakespeare.txt | 1,115,394 | **332,615** (29.8%) | 434,189 (38.9%) | – | – |
| python310.dll | 4,445,648 | 4,155,087 (93.5%) | **1,983,603** (44.6%) | – | – |
| Duck.glb | 120,484 | 115,972 (96.3%) | 100,261 (83.2%) | **35,176** | 44,384 |
| DamagedHelmet.glb | 3,773,916 | 3,764,548 (99.7%) | 3,376,579 (89.5%) | **3,293,532** | 3,350,192 |

Read it honestly: on text XENO is **1.31× smaller than deflate**; on dense x86 binaries
and already-compressed glTF containers it loses badly (int32-AR mode is a poor pick
there) though it stays bit-exact. Draco/Meshopt rows are **lossy** (quantized geometry)
while XENO and deflate are lossless byte-stream codecs, so the .glb rows are context,
not a fair fight. Oodle is proprietary with no public CLI, so it is not benchmarked here.

## XENO-SPEAR Unified Suite (`v0.9.0`, CMake + CTest + PyTorch + CUDA)

Unified C99/AVX2/AVX-512/FMA/OpenMP build (`CMakeLists.txt`, `pyproject.toml`, `.github/workflows/ci-xeno-spear.yml`) combining **XENO-BF16 v0.9** (8 adaptive bit-exact modes including **Mode `0x07` Top7-3Bit 4-op AVX2** + **Mode `0x06` NF12 shift-nibble** + **64-elem tail sub-blocks** + **fused in-register `batch=1` GEMV** + **`vmovntdq` NT unpack** + **zero-aware tANS-11 5-lane GPR storage**), **SuperSpear** zero-`libm` algebraic kernels (`SiLU`, `GELU`, `RoPE`, `RMSNorm`, `Softmax`, **Dual-Slot Pareto `exp(x)`**, **DeepSeek mHC `4×4` Sinkhorn-Knopp**, FP64 `Exp2` PMT), **`LoopKV v2`**, **`libxeno_exact`**, **`libxeno_xpv4` (Codex v8.0)**, and standalone **`core/cuda/`**. Verified **20/20 CTest suites PASS** under **GCC 13**, **Clang 18**, **Windows MinGW64** (`-Wall -Wextra -Werror`) & **ASAN/UBSAN**:

| Module / Suite | Artifact | Ratio (`memcmp == 0`) | Measured Result (`v0.9.0+`) |
|---|---|---|---|
| **Wave 1: Core BF16 v0.9 + AVX-512** | `core/bf16/xeno_bf16_v3.{h,c}` | **36.8–72.5%** (`71.72%` Gauss, **`72.54%`** real Qwen2.5) | Mode `0x07` Top7-3Bit 4-op AVX2 + zero-stall fused `batch=1` GEMV (`4864×896`: `1.739 ms`, `5.01 GB/s`, `err=6.56e-7`), `vmovntdq` auto-NT, runtime AVX-512 dispatch |
| **Wave 2A: Zero-Aware tANS-11 Storage** | `core/bf16/xeno_tans11_storage.c` | **`66.40%`** real Qwen2.5 (`65.93%` Gauss) | 11-bit zero-gap 5-lane 100% GPR (`bpos+Σnb ≤ 62 < 64`), `XNS1` + CRC32 tamper detection, `290/290` real tensors bit-exact |
| **Wave 2B/C: Pareto `exp` & `LoopKV v2`** | `core/bf16/xeno_loopkv_v2.c`, `tests/test_v9_jewels.c` | — | Pareto `exp` `0/10,001` viol (`prec_err=2.63e-4`, OOD-safe `-1e9`), Cumulant-2 **`43.4×`** > Jensen; `4.5S+A+R` eviction + **`1-Spike Peel` `10.36×`** radius cut + 1-pass `N_eff` guard |
| **Wave 3A: Verifiable Exact Numerics** | `core/exact/xeno_exact.{h,c}`, `tests/test_xeno_exact.c` | bit-exact (`ε = 0`) | Kulisch `[+1e18,π,-1e18]` `err=0.0`, Welford-Bucket `err=0.0` (vs `-9.8e8` FP32), `1T == 4T` BF16 GEMV, 9-bit→INT8 split (`0` diff), **Freivalds $\mathbb{F}_{2^{61}-1}$ `100/100`** cheats caught (Matvec/Conv1D/Dist2) |
| **Wave 3B: Standalone CUDA Kernels** | [`core/cuda/`](core/cuda/README.md) (`6` `.cu` files + `Makefile`) | **66–75%** VRAM | `xeno_xpv4_dp4a.cu` (15-bit `__dp4a` XPv4 + lock-free `atomicMax`), `xeno_top7_3bit_v2.cu` (**`320–334 GB/s`** eff. T4), `xeno_dp4a_exact.cu`, `xeno_qwen_top15.cu`, `xeno_holder_kv.cu` (**`16.5–19.2×`**), `xeno_wave3d.cu` (**`55.7–60.8×`**) |
| **XPv4 Codex v8.0 1M Exact Engine** | [`core/xpv4/xeno_xpv4.{h,c}`](core/xpv4/xeno_xpv4.h) (`libxeno_xpv4_codex`), [`tests/test_xpv4_codex_v8.c`](tests/test_xpv4_codex_v8.c) | **`3.3–5.7×`** RAM (`154 / 90 MiB` @ 1M) | `0/102,400` bound viol, **`0.285 ms` (`490.7×` INT8) / `0.129 ms` (`1,085×` INT4)** @ 1M (`1/65,536` ck, `cos=0.99998`), 1M ROCS `0.65 ms`, 1M Sharpe `1.53 ms`, 24Q QUBO `0.128%` ck, Hestenes SVD `3.8e-14`, Adjoint Plato's Key `0` rebuild, Loop-CG `2.21×` lower RMSE |
| **XPv4 CPU / `mmap` / Vocab Horizon (`bench_repro.sh`)** | [`core/xeno_xpv4.h`](core/xeno_xpv4.h), [`core/xeno_vocab_horizon.h`](core/xeno_vocab_horizon.h), [`xeno_py/`](xeno_py/xeno_py/xpv4.py) | **`314×`** `mmap` RAM header cut | **`bench_repro.sh`**: XPv4 CPU **`240×`** (`0` misses), XPv4 `mmap` **`314×`** (`0` misses), Qwen2.5 `152K` Vocab Horizon **`4.59×`** argmax / `23.28×` peak (`0` misses) |
| XENO-CC ↔ SuperSpear Codegen + MCP | `xenocc/codegen/{xenocc_spear_codegen,mcp_xenocc_bridge}.py` | — | 4/4 epilogues PASS (`≤ 8 YMM`, `1.55e-7`–`4.73e-4`) + live MCP `-Werror` audit |
| Combo #1–#3 & HFT Tail | `usecases/part3/{llm_edge,fintech_hft,symbolic_physics}/` | **9.29%** HFT · **48.31%** physics · **21.54%** delta | FFN **1.66×** (8T), HFT **5.56–6.08×** (`rel_err=3.41e-11`), Surface **2.99×** vs Δ-ULP |
| `.xeno` `mmap` Fuzz + PyTorch `xenocodec 0.9.0` | `tests/test_xeno_mmap_fuzz.c`, `bindings/python/xenocodec/` | **66.4–72.5%** | **5054/5054** fuzzing (POSIX+Win32), `pack_bf16_storage`, `spear_mhc_sinkhorn` (**`7.15×`**), `spear_exp_pareto_{fast,prec}`, `xeno` CLI PASS |

Build & run all **20** CTest suites + 1-command CPU repro harness:
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DXENO_WARNINGS_AS_ERRORS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
bash bench_repro.sh --rebuild   # XPv4 CPU + mmap + 152K Vocab Horizon + xeno_py
```
Full audits & master plans: [`docs/research/CODEX_V8_XPV4_VERIFICATION.md`](docs/research/CODEX_V8_XPV4_VERIFICATION.md), [`docs/research/PAPERS_MATH_JEWELS_AUDIT.md`](docs/research/PAPERS_MATH_JEWELS_AUDIT.md), [`docs/CPU_OPTIMAL_MASTER_PLAN.md`](docs/CPU_OPTIMAL_MASTER_PLAN.md), and [`docs/sponsor_landing.html`](docs/sponsor_landing.html).

### 2026 Frontier Architectures & Empirical Synergies (`benchmarks/frontier/`)

Head-to-head empirical benchmarks ([`benchmarks/frontier/bench_frontier_2026.c`](benchmarks/frontier/bench_frontier_2026.c), [`bench_loopmax_xeno.c`](benchmarks/frontier/bench_loopmax_xeno.c), CTest `frontier_2026_synergies` & `frontier_loopmax_xeno`, GCC 13 + Clang 18 + MinGW64 `-Werror`) — **all top synergies shipped in `v0.7–v0.9`**, full analysis in [`docs/research/FRONTIER_ARCHITECTURES_2026.md`](docs/research/FRONTIER_ARCHITECTURES_2026.md):

| Frontier Paper / Architecture | Experiment (`benchmarks/frontier/`) | Measured Result (`v0.9.0` shipped) | Status |
|---|---|---|---|
| **NyoomFloat12 (NF12, NeurIPS 2026)** vs **XENO-BF16 v0.9** | 5 weight distributions (`memcmp == 0`) | **XENO v0.9 (Mode `0x07` + `0x06`):** Beats NF12 in ratio on **all 5 regimes** (`71.72%` Gauss, **`72.08% @ 5.59 GB/s`** Outliers beating NF12 `75.60% @ 4.97 GB/s` in both size & speed, `65.85%` peak, **`56.84% / 36.82%`** on pruned/sparse vs NF12 `175% / 169%` blow-up) | **SHIPPED (`v0.9`)** ✅ |
| **DeepSeek mHC** (`arXiv:2512.24880`, Jan 2026) | 16,384 × `4×4` Birkhoff Sinkhorn-Knopp (20 iters) | `spear_mhc_sinkhorn_4x4_avx2` + PyTorch `spear_mhc_sinkhorn`: **`7.15×` speedup** (`11.79 → 1.65 ms`), `max_abs_err = 7.45e-7` | **SHIPPED (`v0.7–v0.9`)** ✅ |
| **LoopLM / Ouro / Loopy / FlashLoop** (`2510.25741`) | `R=1..8` recurrent loops + inter-loop KV XOR-delta | W4 drift compounds `13.25% → 19.98%` vs XENO **`0.000`**; `xeno_v3_pack/unpack_xor_delta_bf16`: **`21.87%`** (**3.29× smaller**, `memcmp == 0`) | **SHIPPED (`v0.7–v0.9`)** ✅ |
| **LoopMax** (`arXiv:2612.11533`, NUS Dec 2026) | `bench_loopmax_xeno.c`: `M=16/32/48` GEMM + Huginn `R=32` Tiered KV + Progressive Draft | `xeno_v3_linear_fwd` hits **6.83–11.91×** tok/s gain (**3.25–3.96×** Ouro round speedup); Huginn `32×` KV crushed to **`36.86%`** (**2.71× smaller**, 32/32 `memcmp == 0`); Tier-2 12b draft `cos=0.99965` (`96.9%` top-1) | **VERIFIED (CTest #19)** ✅ |
| **SubQ / SSA** (May–Dec 2026) & **DeepSeek DSA** | Top-4% sparse paged attention over 16,384 tokens | `xeno_v3_unpack_pages_bf16` (Mode `0x07` + AVX2): **`7.54×` speedup** vs dense BF16 (`0.079 ms` vs `0.596 ms`) @ **`71.90%`** RAM — **beats NF12-AVX2 (`7.03×` @ `75.12%`) in both speed & size** (`err = 2.24e-8`) | **SHIPPED (`v0.9`)** ✅ |
| **Plato's Key** (Stanford Hazy, Nov 2026) | `2048D → 256-PC` + `.xeno` + AVX2 `sR(z-μ)` | **`11.15×` wire reduction** (`2048 → 183.67 KiB`, XENO `71.75%`), `memcmp == 0`, `8.45 µs/key` | Multi-agent `.xeno` transport |

**Real LLM Weights Validation (`Qwen/Qwen2.5-0.5B`, 494M real BF16 params, `memcmp == 0`):** via [`benchmarks/frontier/bench_real_safetensors.py`](benchmarks/frontier/bench_real_safetensors.py) and wired [`integrations/llama.cpp/`](integrations/llama.cpp/README.md) (`llama.cpp` `756aea7`, 2 CPU threads `AVX2+FMA`):
- **v0.9 Storage Tier (`xeno_v3_pack_bf16_storage`, 290/290 PASS):** `942.29 MiB → 625.65 MiB` (**`66.40%`**, **`-316.64 MiB`**, within `0.85 pt` of Shannon entropy, `memcmp == 0` + CRC32).
- **v0.9 Compute/RAM Tier (`Mode 0x07` + `0x06` + `SubBlk64`, row-aligned, 290/290 PASS):** `942.29 MiB → 683.57 MiB` (**`72.54%`**, **`-258.73 MiB`**, **`5.29 GB/s`** aggregate, `embed_tokens` **`6.13 GB/s`**, `down_proj` **`71.91%`**, `layernorm` **`67.40%`**).
- **Wired `llama.cpp` (`ggml-cpu`, 169/169 BF16 matrices PASS, `65,741` `mul_mat` calls):** **`pp512 = 96.86 ± 6.65 t/s`** vs stock `99.97 ± 3.02 t/s` (**`96.9%` prefill parity** at lossless compressed RAM; `v0.9` upgrades the same hook automatically to Mode `0x07` + fused in-register `dot_row_v3_fused_f32`).

## Part III frontier modules (`usecases/part3`)

Twenty-five standalone demos sharing `usecases/part3/xeno_common.h` (its own tANS-11 engine,
separate from `core/xeno_core.h`). Build any of them with:
`gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp <module>.c -o <module> -lm`

All ratios below were re-verified `memcmp=OK` on this machine; throughput numbers are
from the same 2C/4T i7 rig as the rest of this README, so they are lower than on an
8-core machine, while the ratios are machine-independent.

| Module | Data | Ratio | Throughput here |
|---|---|---|---|
| `xeno_top7_3bit` | 8 MiB BF16 | **71.98 %** | dec 4.60 GB/s |
| `xeno_rope_kv` | 2 MiB RoPE KV BF16 | **56.28 %** | enc 82.4 / dec 215.3 MiB/s |
| `xeno_neuro_bci` | 256×2048 float32 | **50.49 %** (1.98×) | enc 65.2 / dec 93.5 MiB/s |
| `xeno_sdr_audio` | 2 MiB complex I/Q | **42.06 %** | enc 46.3 / dec 127.7 MiB/s |
| `xeno_firewall` | 1 M float32 + 5 spoofs | **39.31 %**, 5/5 threats | enc 53.0 / dec 113.3 MiB/s |
| `xeno_medical_4d` | 256 KiB uint16 volume | **37.96 %** | O(1) random tile |
| `xeno_layer_entanglement` | 2 MiB correlated BF16 | **30.18 %** | — |
| `xeno_fintech_hft` | 65 536 L3 ticks | **12.08 %** (8.28×) | enc 80.8 / dec 377.2 MiB/s |
| `xeno_sdc_radar` | 128 MiB BF16, 3 bit-flips | 3/3 detected | 12.99 GB/s |
| `xeno_gpu_cuda_simt` | 32-lane warp, CUDA + CPU ref | 72.46 % | exact ref OK |
| `xeno_vfs_lazy` | userfaultfd / ProjFS | platform probe | Linux-only path |
| `xeno_silicon_hls` | synthesizable tANS step | testbench OK | `II=1` model |
| `xeno_gltf_anim` | glTF animation f32 | real CesiumMan **61.45 %** vs gzip 57.46 %; synthetic 448×3600 **24.19 %** vs gzip 91.71 % | per-channel AR(4), roundtrip OK |
| `xeno_heightmap` | 512² int32 terrain | **22.21 %** vs gzip 41.36 % | 2D MED + tANS-11 |
| `xeno_3dgs` | 1M splats BF16 (32 MiB) | **75.11 %** vs gzip 79.46 % | v7, enc 0.20 / dec 1.13 GB/s |
| `xeno_ar_bounds` | RoPE KV + Firewall residual | i.i.d. bound **65.91 %** vs AR(2) 56.28 %; median residual AR(2) 1.093e-2 → AR(4) 2.546e-4 | checks the "AR beats the i.i.d. bound" claims (paper: 64.12 %, 5.12e-4) |
| `xeno_bcj` | x86 E8/E9 rel32 → abs32 | bijective, roundtrip OK | pre-filter for LZ, not a compressor |
| `xeno_tristream` | 64 MiB BF16, 3 tiers | T0 cos 0.932 · T1 **0.999651** · T2 exact | 4/8/12-bit planes, fused GEMV |
| `xeno_zram` | 8 MiB mixed AI+OS pages | **54.52 %** vs zlib -1 61.82 % | routes pages to v7 / Mode 5 / Mode 4 |
| `xeno_av_check` | WAV f32/s16 + 720p RGB24 | audio f32 **58.49 %** vs lzma 85.02 %; s16 **35.54 %**; video **15.48 %** vs lzma 15.89 % | checks the audio/video synthesis sheet |
| `xeno_ab_modes` | Mode 1 order, MED vs AR(5) | text H_k **68.2 → 6.0 %** (k=0→4); **AR(5) 22.26 %** vs MED 26.91 % | A/B of the sheet's variants |
| `xeno_wild` | 5 wild prototypes | Rowhammer bound **0.0623**; Squiggle **12.57 %**; Swarm-Sync **17.85 % (5.60×)**; Attention **60/64** pages; LUT-ALU **63×** | see `docs/XENO_WILD.md` |
| `xeno_wild2` | 7 wild prototypes | Self-Heal **10/10**; Helix **14.12 %**; MRI **32/32**; PDE **68.72 %**; BCI **12.03 %**; Split cos **0.022**; JIT **live** | see `docs/XENO_WILD.md` |
| `xeno_top7_gemv_check` | WGSL Top7 GEMV logic | max\|dy\| **1.19e-7** (float), 2.21 % exceptions | mirrors `web/xeno_top7_gemv.wgsl` |
| `xeno_system` | trained draft + RoPE-KV prune T=32768 | T0 **68.8 %** / T1 **100 %** agreement; KV **73.39 %**, **508/512** pages pruned | see `docs/XENO_SYSTEM.md` |

`xeno_wild` implements five of the seven "wild" movements (Rowhammer exponent
bound, Squiggle/phase guard, Swarm-Sync delta, Attention pruning, LUT-ALU SiLU).
`docs/XENO_WILD.md` documents those five with their honest scope, and the two
external prototypes (Unified-4K router, self-speculative) with the measured
numbers and caveats: the bandwidth-aware router trades 6–12 ratio points for
speed, and self-speculative is 0.48–0.49× on CPU. The other external prototypes
are stored under `usecases/part3/external/` and indexed in its README.

`xeno_tristream` splits each BF16 weight into three 4-bit planes of a 12-bit code
(sign+exp bits, exp bit+mantissa, mantissa low) and runs a fused GEMV per tier.
On this 2C/4T rig only T0 beats raw in the best runs (memory-bound); at 64 MiB the
decode is compute-bound, so T1/T2 are slower than raw BF16 despite reading 50/75 %
of the bytes. The quality figures (T1 cos = 0.999651 vs the paper's 0.999654, T2
bit-exact) reproduce; the throughput gains of the paper do not on 2 cores.

`xeno_zram` composes existing engines over 32 KiB pages: BF16 weights and ReLU
activations through XENO-SIMD v7 (75.1 % each), float32 signals through Mode 5
(65.0 %), JSON logs through Mode 4 (2.9 %), for 54.52 % total against zlib -1 at
61.82 %. A dual-plane (v6-style) path for the ReLU/sign plane would go lower; v7
stores the sign+mantissa plane raw by design.

`xeno_gltf_anim` needs a real asset: download e.g. `CesiumMan.glb` from the Khronos
glTF-Sample-Models repo, then `python extract_gltf_anim.py CesiumMan.glb CesiumMan.anim.f32`
and run `xeno_gltf_anim CesiumMan.anim.f32 CesiumMan.anim.idx`.

`xeno_bcj` is a bijective x86 filter (roundtrip `memcmp=OK` on `bin/xeno.exe`, `core/xeno_core.dll`,
`osfs/win/xenofs.dll`). It is a pre-filter, so its gain shows only on the following LZ stage and is
corpus-dependent: on these small Windows PE files zlib -9 moves by −0.25 % to +0.15 % and lzma by
+0.05 % to +0.78 % (i.e. mostly neutral, sometimes worse); on a 1.24 MiB Linux `gcc-12` ELF it was
lzma 31.29 % → BCJ+lzma 30.74 %. Use it on large ELF/machine-code streams, not blindly.

## XENO-HYPERION / OMEGA / WAVE / TRINITY (`usecases/hyperion`)

Windows port (the Linux path is kept behind `#ifdef`) of the compressed-domain
systems experiments. Every line below is `memcmp == 0` or an exact count.
Build lines and full notes: [`usecases/hyperion/README.md`](usecases/hyperion/README.md).

| Program | What it does | Result here |
|---|---|---|
| `hyperion synth` | 1-step RoPE predictor + 5-way tANS tile codec | 2.00 GiB → 94.05 MiB (**4.59%**, ×21.78), bit-exact, 11/11 anchors |
| `hyperion virt 28` | plain `float*` over the compressed arena (VEH + LRU) | **28.00 GiB logical in 1316.7 MiB RSS** (×21.8), 2000 random reads, 0 errors |
| `hyperion weights` | Top7-3Bit on real Qwen2.5-0.5B BF16 | **74.1–75.1%**, bit-exact; AVX2 in-register GEMV 6.44 GB/s, max err 2e-9 |
| `omega` | JIT + stego/Rowhammer healing + ZeroCopy-MoE + time-travel debugger | 4/4 stages, Top-2 EXACT, NaN at Step#67[42424], replay bit-exact |
| `wave` | 2D wave PDE solved on compressed tiles | 512² × 100 steps **bit-exact** vs naive; 12.00 GiB logical in 17.5 MiB RSS |
| `trinity` | DNA storage/exec/heal, 4.29B-row OLAP, cloak | DNA exec 973, 40/40 mutations healed; 16.00 GiB → 1147.65 MiB (7.00%); 7.9993 b/B |

Honest limits: the 4.59% ratio is a property of the smooth synthetic signal — on
real weights the same RoPE predictor expands them (267%), and Top7-3Bit is the
path that holds at ~75%. Throughput is lower here (4 cores) than on the 8-core
reference; ratios and exactness are machine-independent.

## XENO non-LLM suite (`usecases/nonllm`)

Twenty non-LLM experiments (CFD, SIGINT, HFT, OLAP, MRI, submarine DAS, GNSS,
LiDAR, TRNG audit, microVM migration, seismology, audio, nanopore, smart grid,
weather, game physics, hyperspectral, turbine, calcium imaging, real ELF OTA)
sharing one tANS engine and the `phi32` transform. Same source builds on Linux
and Windows (`#ifdef` shims for aligned alloc and `mmap`). Every result is
`memcmp == 0` or an exact count, and every compression ratio matches the
reference run:

| Batch | Use cases | Highlights |
|---|---|---|
| `batch1.c` | #01–#05 | wavefield 77.17% + CFL radar; SDR RFI notch 126.9 dB, 6/6 LPI pulses; HFT 2.14 b/tick; SQL pushdown COUNT=302380 exact; MRI T0 cos 0.999571 |
| `batch2.c` | #06–#10 | DAS fiber 14.36% + 40/40 FEC-free heal; GNSS 50/50 SEU heal; LiDAR 15 edges; TRNG MDL 98.473% pinpoints bpos=5; microVM 16 MiB → 5.14 MiB |
| `batch3.c` | #11–#15 | seismo trigger lag 1 sample; audio SNR 162.7 dB + 15/15 glitches; nanopore 3.98%; PMU arc-fault 0.0 ms; weather 7.80% |
| `batch4.c` | #16–#20 | game replay 6.62%; hyperspectral 3/3 hits; turbine spall 10/10 at −54 dB; calcium 12/12 spikes; ELF OTA 63.27% round-trip |

Build lines, the full output and the port notes are in
[`usecases/nonllm/README.md`](usecases/nonllm/README.md).

## XENO systems miracles (`usecases/xeno_miracles`)

Three compressed-domain programs, Windows port of the Linux originals:

| Program | What it does | Result here |
|---|---|---|
| `cfd_shock` | 2D non-linear compressible Euler on compressed tiles | Part A **bit-exact** vs the naive FP32 solver; 8.00 GiB logical blast in 791 ms, 18.7 MiB peak |
| `xenodb` + `xenodb_demo.py` | columnar store queried from Python via ctypes | 12.00 GiB / 3.22B rows → 860.73 MiB (7.00%); COUNT=3,221,225,472, 151 hits, 211 anomalies, 50/50 round-trip |
| `singularity` | authenticated W^X JIT, noisy-pipe healing, 40 GiB virtual pointer | exec `0x477198`; 109/109 healed; 40.00 GiB logical → 868.92 MiB, 1000 faults, 0 errors, peak 898.6 MiB (×45.6) |

Honest limits: the "40 GiB" is a virtual/logical size (the compressed arena is
868.92 MiB, real peak RSS 898.6 MiB); the ×45.6 is logical bytes over peak RAM,
not a physical-memory trick. Details: [`usecases/xeno_miracles/README.md`](usecases/xeno_miracles/README.md).

## XENO ultra-wild (`usecases/xeno_wild`)

Twenty kernel/hardware/crypto experiments sharing one tANS engine: fault-driven
JIT, a `rdtscp` cache covert channel, 1 GiB `float*` over a 1 MiB ring,
AVX2 2-bit DNA, Lorenz chaos, 15-qubit Grover, LIGO chirp, sonar, tokamak,
blind NLMS, ROP guard, and a grand singularity. All twenty pass with
`memcmp == 0` or exact counts; the cache channel decodes 255/256 bits here and
the ELF target is the running `wild4.exe` (`68.83%`) instead of a Linux binary.

Full output and port notes: [`usecases/xeno_wild/README.md`](usecases/xeno_wild/README.md).

## XENO-20-APOTHEOSIS (`usecases/xeno_apotheosis`)

Twenty miracles in one binary (`top20.c`): phi bijections, rANS reciprocal,
zero-gap tANS, segmented CRC, fractal-L1, coprime cipher, fixed-point mixer,
unified-4K router, in-register GEMV, KV Hölder pruning, compressed PDE, OLAP
metadata, DNA healing, 20-qubit sparse state, HFT ticks, voice shield, W^X JIT,
noisy IPC, and a 16 GiB virtual pointer. Every check result matches the
reference run; only #03 throughput, #09's last digits (libm `sinf`), #20's scan
time and the peak RAM depend on the machine.

Build, output and port notes: [`usecases/xeno_apotheosis/README.md`](usecases/xeno_apotheosis/README.md).

## XENO bucket-factoring (`usecases/xeno_bucket`)

Twenty experiments on one identity: a BF16 value is
`(-1)^S * (128 + M)/128 * 2^(E-127)`, and `(-1)^S * (128 + M)` is an exact 9-bit
integer, so grouping by exponent turns a dot product into a sum of exact
`int64_t` bucket terms. That makes FP32 addition associative (`1T == 8T`,
`memcmp == 0`), kills catastrophic cancellation (`+1e18, 3.141593, -1e18`
gives `3.141593`, where `f32` gives `-4.08e13` and `f64` gives `0.000`), and
lets a server compute a matmul blind to both `W` and `x` exponents (49 int64 =
392 B returned, `|y - gt| = 0.00e+00`).

The same engine also drives 10,000-model warp sweeps, exponent-space
meta-learning (7 gradients on a frozen tensor, MSE `1.81 → 9.84e-30`),
Black-Scholes arbitrage radar, a 3D SDF brick skip, Merkle audits, boids,
Maxwell FDTD, DICOM CT, and a fault-unpacked `memfd` JIT.

Build lines and all twenty outputs: [`usecases/xeno_bucket/README.md`](usecases/xeno_bucket/README.md).

## XENO PLUS-ULTRA (`usecases/xeno_plusultra`)

Twenty more on the same engine, pushing to pure-integer execution: AVX2
`vpmaddwd` BF16 GEMV with **zero float instructions** (`B_avx == B_sc`,
`|y - gt| = 0.00e+00`), a **Freivalds proof in `GF(2^61-1)`** that catches a
1-bit server cheat with probability `1 - 2^-61`, tropical max-plus pruning
(99.2%), integer kurtosis (`err = 2.66e-15`), a reversible 5/3 wavelet in
`phi32`, Shamir 2-of-3 over `GF(256)`, AVX2 JSON lexing at 12.1 GB/s, Radon
sinograms, surface codes, SH-L2 probes, and the absolute apex (fault-unpacked
`vpmaddwd` kernel on dual-blind data, Freivalds-verified).

Build lines and all twenty outputs: [`usecases/xeno_plusultra/README.md`](usecases/xeno_plusultra/README.md).

## XENO Batch E/F (`usecases/xeno_batch`)

Twenty-five more experiments ported from a Linux run. Batch E is five exact
numerics: Kulisch-bucket cancellation immunity, 1T == 8T bucket determinism, a
Kalman covariance that f32 collapses to `0.0`, a damped-pole splice trap, and an
AVX2 `vpmaddwd` + Freivalds + NaN-safe self-heal (`#82, #90, #95, #96, #100`).
Batch F is twenty new ones (`#101-#120`): bucket softmax, the Top7-3Bit AVX2
unpacker with non-temporal stores, a Bessel `J0` Z-annihilator, W^X JIT, the
VEH virtual arena, the 5-lane GPR tANS, a Q24 integer FFT, Hölder k-means,
MED steganography, AR(4) healing, Kulisch CG residual, an ARC-2099 ransomware
tripwire, a Shamir+coprime vault, a LeGall 5/3 ECG detector, dual-blind cosine,
a grid SSO tripwire, self-exe BCJ+tANS, Gray-Scott tile skipping, a multiple
root polynomial, and the HYPER-APEX (VEH arena + tANS + AVX2 + Freivalds).

On Windows the Linux path stays behind `#ifdef`: `SIGSEGV`/`mmap` become a VEH
handler + `VirtualAlloc`, `memfd` becomes `VirtualAlloc`, `/proc/self/exe`
becomes `GetModuleFileNameA`, and the JIT shellcode follows the x64 ABI (`ECX`
instead of `EDI`). No sanitizer is available in this MinGW, so the ASAN+UBSAN
audit remains Linux-only.

Build, the real Windows output and the honest limits (why `#108` prunes 84% and
`#102` reports `max|dy| = 0`): [`usecases/xeno_batch/README.md`](usecases/xeno_batch/README.md).

## XENO-Q6 / XENO-Q8 (`usecases/xeno_q6q8`)

Header-only C library for the XENO-Q6 (6 bits/weight) and XENO-Q8 (8
bits/weight) formats from the GPU notebook: a Top-15 exponent LUT per tensor,
sign, and a 1- or 3-bit midpoint mantissa. Q6 packs four weights into one `sm2`
byte plus one `uint16` of exponent codes; Q8 is one byte per weight
`[code:4 | sign:1 | mant3:3]`. The decode is exact and deterministic, the format
is lossy. `demo.c` self-checks and reports cosine/max error; on the real
`down_proj` of Qwen2.5-0.5B it matches the Python reference bit for bit
(Q6 `cos=0.990750`, Q8 `cos=0.995779`).

Build, output and limits: [`usecases/xeno_q6q8/README.md`](usecases/xeno_q6q8/README.md).

## XENO-CC (`xenocc/`)

A source-to-source pass: it profiles a static BF16 tensor at build time, packs it
with XENO-SIMD v7, embeds the blob with `.incbin`, and lowers the consumer loop to
`xeno_v7_gemv_blk` (decode fused into FMA, no weight materialization).

```powershell
gcc -O2 gen_tensor.c -o gen_tensor.exe -lm; .\gen_tensor.exe 12288 2048 demo\W.bf16
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp xeno_pack.c -o xeno_pack.exe -lm
cd demo; python ..\xenocc.py xeno.c.in W.bf16 12288 2048 W xeno.c
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp xeno.c W_blob.c -o xeno.exe -lm
```

Measured here on the 48 MiB tensor (12288×2048):

| Variant | ELF on disk | Latency | vs `gcc -O3` |
|---|---:|---:|---:|
| `NAIVE_O3` | 50 387 820 B (48.05 MiB) | 17.51 ms | 1.00× |
| `HAND_AVX2_RAW` | 50 387 820 B | 3.49 ms | 5.02× |
| **`XENO-CC`** | **37 865 248 B (36.11 MiB, 75.14 %)** | **10.73 ms** | **1.63×** |

The size result reproduces exactly (−24.86 % ELF, the paper's −25 %). The speedup
does not: the paper reports 4.90× vs `gcc -O3` and 1.62× vs hand AVX2 on 8 cores,
while here XENO-CC is 1.63× vs `gcc -O3` but 0.33× of hand AVX2. On 2 cores the
saved bandwidth no longer pays for the vpshufb decode; the checksums agree across
the three variants.

## Related repositories

The monorepo stays the source of truth and the receipts. These public homes are
where the reusable pieces are being extracted:

| Repository | What |
|---|---|
| [xenocodec](https://github.com/bahira/xenocodec) | Python package for the BF16 codec — `pip install xenocodec` ([PyPI](https://pypi.org/project/xenocodec/)) |
| [xeno-papers](https://github.com/bahira/xeno-papers) | Codex v2.0 monograph, v3.0 GPU addendum, T4 re-run journal and notebook |
| [xeno-osfs](https://github.com/bahira/xeno-osfs) | XENO-OS: transparent compressed VFS + lazy page store |
| [xeno-exact-numerics](https://github.com/bahira/xeno-exact-numerics) | Associative BF16 buckets, dual-blind matmul, Freivalds proofs |
| [xenocc](https://github.com/bahira/xenocc) | Build-time tensor packing with the decode fused into the GEMV |

## Documentation

| Doc | Read it for |
|---|---|
| [`docs/XENO_WILD.md`](docs/XENO_WILD.md) | the seven "wild" prototypes: five verified here, two external, each with its honest scope |
| [`docs/XENO_SYSTEM.md`](docs/XENO_SYSTEM.md) | CLI SHA256 round-trips, trained draft acceptance, RoPE-KV + pruning at T=32768, the Windows lazy page store, and what needs a GPU or Linux |
| [`docs/XENO_OS_llm_asm.md`](docs/XENO_OS_llm_asm.md) | the llm.asm loader math (×1.33 disk/page-cache, honestly) |
| [`integrations/llm.asm/`](integrations/llm.asm/README.md) | llm.asm 00-engine patch: XNF2 unwrap (NASM), BF16 GGUF loader, CLI inspect/vram-plan |
| [`docs/XENO_OS_lazy.md`](docs/XENO_OS_lazy.md) | Linux lazy VFS: models larger than RAM, bounded residency, EIO/SIGBUS on corruption |
| [`docs/XENO_CERTIFIED.md`](docs/XENO_CERTIFIED.md) | certified mantissa-plane decoding (25.9% of planes on Digits, per-weight exceptions 12.3%, 0 mismatches), real Qwen lm_head envelope sampling, and libm-free unitary RoPE rotation (C + NASM) |
| [`usecases/part3/external/README.md`](usecases/part3/external/README.md) | external reference sources from the Linux run, the per-feature split in `features/`, and what reproduces on this machine |
| [`usecases/hyperion/README.md`](usecases/hyperion/README.md) | compressed-domain systems experiments (Hyperion/Omega/Wave/Trinity): synthetic container, 28 GiB virtual pointer, real Qwen weights, and the Windows/Linux port notes |
| [`usecases/nonllm/README.md`](usecases/nonllm/README.md) | 15 non-LLM experiments (CFD, SIGINT, HFT, OLAP, MRI, audio, nanopore, ELF OTA…) on one tANS engine, Linux + Windows |
| [`usecases/xeno_miracles/README.md`](usecases/xeno_miracles/README.md) | CFD-Shock (non-linear Euler), XenoDB (columnar store + ctypes), Singularity (quine guard, noisy pipe, 40 GiB virtual pointer), Linux + Windows |
| [`usecases/xeno_wild/README.md`](usecases/xeno_wild/README.md) | 20 kernel/hardware/crypto experiments (fault-driven JIT, cache channel, virtual pointers, blind inference), Linux + Windows |
| [`usecases/xeno_apotheosis/README.md`](usecases/xeno_apotheosis/README.md) | 20 miracles in one binary (tANS, phi bijections, W^X JIT, noisy IPC, 16 GiB virtual pointer), Linux + Windows |
| [`usecases/xeno_bucket/README.md`](usecases/xeno_bucket/README.md) | bucket-factoring: associative integer FP, Kulisch accumulation, dual-blind matmul, exponent meta-learning, 20 use cases, Linux + Windows |
| [`usecases/xeno_plusultra/README.md`](usecases/xeno_plusultra/README.md) | plus-ultra on the same engine: `vpmaddwd`-only BF16, Freivalds `GF(2^61-1)` proof, tropical semiring, JIT apex, Linux + Windows |

## Layout

```
CMakeLists.txt   Unified C99/AVX2/FMA/OpenMP build + XENO-CC codegen + 16 CTest suites
pyproject.toml   scikit-build-core packaging for xenocodec v3/v4 + `xeno` CLI

core/            Core compression & compute engines
  xeno_core.h      Modes 0–5, 8-lane tANS (BMI2, tail-safe #31), XN27 router, SIMD v7
  xeno_cross.h     DLL build: adaptive asm decoder (L3 vs non-temporal DRAM)
  bf16/            XENO-SPEAR v3–v7 unified library (xeno_bf16_v3.{h,c}, xeno_container.h, xeno_platform.h)
                   7-mode adaptive BF16 codec (incl. Mode 0x06 NF12-AVX2), 6x16 L1-tiled GEMM, CPUID dispatch,
                   SPEAR RMSNorm/Softmax/mHC Sinkhorn, fused AdamW+repack, paged KV & XOR-delta, 64B .xeno mmap + CRC32

xenocc/          XENO-CC compiler & SuperSpear AVX2 epilogue bridge
  codegen/         Deterministic epilogue emitter (xenocc_spear_codegen.py) + live MCP auditor (mcp_xenocc_bridge.py)
  ledger/          Pareto kernel ledger (spear_ledger.json) + contract/parity tests

bindings/        Language & protocol bindings
  python/xenocodec/  PyTorch autograd (torch_v3.py), pure-PyTorch CLI (cli.py), Mini-LLaMA bench
  npm/ & mcp/        Node.js bindings & stdio MCP server
xeno_py/         Legacy PyPI package (`import xeno_py`, v7/vectordb) — preserved intact

usecases/        Reproducible domain suites (all memcmp == 0)
  part3/           25 frontier demos + v3 Combos (llm_edge/, fintech_hft/, symbolic_physics/)
  hyperion/ …      Hyperion / Omega / Wave / Trinity / nonllm / …
benchmarks/      All benchmark sources
  spear/           v4–v6 breakthroughs (fused AdamW, KV-cache, HFT tail, progressive tiers, norms, Neural-Git, autotune)
  frontier/        2026 frontier architecture benchmarks (NF12, DeepSeek mHC, LoopLM, SubQ/SSA, Plato's Key)
tests/           C & shell verification suites (incl. test_xeno_mmap_fuzz 5054-case, test_isa_dispatch, test_v4_frontier_api, OSFS)

cli/ & bin/      Standalone C CLIs (`xeno`, `xeno_cli`) + vendored miniz
osfs/            XENO-OS v2/v3 transparent VFS (Linux LD_PRELOAD + Windows IAT hook + asm)
video/ & web/    Lossless screen-video codec (4.5x vs FFV1) & WASM/WebGPU shaders
real-kv-validation/  Real Qwen KV experiments (XPv4, SPEAR eviction, k_i8/v_i8 planes)
docs/            Design notes, goal ledger (`goal/PLAN.md`), and research (`research/FRONTIER_ARCHITECTURES_2026.md`)
papers/          Papers (.md / .pdf), v3–v6 reports & HD benchmark charts (`benchmarks/v3_2026-12-09/`)
scripts/         Helper utilities (teaser/banner/PDF/trace scripts)
data/            Captured video/corpus streams (`data/corpus/*` 7-file suite) + FFV1 refs
.github/         CI workflows (`ci.yml` + `ci-xeno-spear.yml` Ubuntu GCC/Clang + Windows MinGW64 + PyTorch)

root             GitHub Pages (`index.html`, `monographie.html`, `fanfare.html`),
                 HF packager (`qwen4_xnt.py`, `qwen4-xeno-readme.md`), `TOP10.md`, `SPEAR-FAST-SLOTS.md`, `LICENSE`
```

## 60-second tour

```powershell
# Any file. Auto-routed. Bit-exact. No flags to learn.
bin\xeno.exe c model.bin          # → model.bin.xn27  (ratio · mode · throughput)
bin\xeno.exe d model.bin.xn27     # restored, bit for bit
bin\xeno.exe b model.bin          # XENO vs deflate (miniz -9), honest numbers
bin\xeno.exe p weights.u16        # pack BF16 v7 (75%), u to unpack — bit-exact
```

```python
# AI weights from Python — compress once, GEMV on compressed data
import ctypes, numpy as np
lib = ctypes.CDLL("core/xeno_core.dll")
w = (np.random.randn(1<<22).astype(np.float32)).view(np.uint16)     # 8 MiB BF16
n = w.size; off = (ctypes.c_size_t * (n//16384))()
out = np.empty(n*2 + 4096*(n//16384), np.uint8)
csz = lib.xeno_compress_bf16(w.ctypes, n, out.ctypes, off)
r = np.empty(n, np.uint16)
lib.xeno_decompress_bf16(out.ctypes, off, n, r.ctypes)
assert (r == w).all()        # bit-exact, 75% the size
```

```bash
# Linux trick: the OS itself reads .xeno files (see osfs/)
gcc -O3 -march=native -mavx2 -fopenmp -shared -fPIC osfs/libxenofs.c -o libxenofs.so -ldl
LD_PRELOAD=./libxenofs.so sha256sum giant_model.bf16   # original deleted. still works.
```

```powershell
# Windows trick: same idea via a CreateFileW IAT hook + injected launcher (see osfs/win)
gcc -O2 -mavx2 -mbmi2 -mfma -shared -Icore -o xenofs.dll osfs\win\xenofs_win.c -lpsapi
gcc -O2 -o xenofs.exe osfs\win\xenofs_launcher.c
.\xenofs.exe C:\Python310\python.exe -c "print(open('model.bin','rb').read()[:8])"  # only model.bin.xn27 on disk
# XNF2 (v7) is lazy: the container is mapped and ReadFile decodes only the requested
# blocks into a mapped temp file (private commit stays flat; model larger than RAM)
.\xenofs.exe C:\Python310\python.exe -c "print(open('model.bf16','rb').read()[:8])"  # only model.bf16.xeno on disk
```

Build everything with one line:
`gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp <src.c> cli/miniz/miniz.c cli/miniz/miniz_tdef.c cli/miniz/miniz_tinfl.c -o <out> -lm`
(CI runs the same with `-O2` + explicit `-mavx2 -mbmi2 -mfma` on Ubuntu and Windows/MinGW — see `.github/workflows/ci.yml`.)

## The engines

| Engine | Trick | Sweet spot |
|---|---|---|
| **XENO-2765-C** | entropy auto-router, 6 specialized modes | mixed/unknown binary streams |
| **XENO-CPU v6** | weight-planes + 8-lane tANS | max density (66.2%, Shannon-bounded) |
| **XENO-SIMD v7** | `vpshufb` top-15 exponents + sparse exceptions | speed (100+ GB/s decode, GEMV in-register) |
| **XENO-TRISTREAM** | 1 file, 3 progressive tiers 4/8/12-bit | streaming inference, instant preview → exact |
| **XENO-OS** | `LD_PRELOAD` + `memfd_create` VFS | zero-code-change integration, any Linux binary |

## Roadmap

Open work is tracked in the [v0.5 — hardware & robustness](https://github.com/bahira/xeno-2765/milestone/4) milestone.

- [x] **XENO-OS v2** — `statx`/`openat(dirfd)` hooks, generic chunked container `XN2G`,
      packer overflow fix (ASAN-clean), 14/14 bit-exact test suite (`tests/osfs_test.sh`)
- [x] **Pure-assembly v7 decoder** (`osfs/asm/`) — bit-exact vs C, NASM port for bare-metal
- [x] **XENO-CC prototype** (`xenocc/`) — `.rodata` profiler, v7 packer, loop lowering (75.14 % ELF here)
- [x] **BCJ x86_64 filter** (`usecases/part3/xeno_bcj.c`) and **Windows VFS port** (`CreateFileW` IAT hook)
- [x] **Windows lazy page store** (`osfs/win/xeno_lazy.c`) — decode a 32 KiB page only when read
- [ ] **Windows ProjFS VFS** ([#10](https://github.com/bahira/xeno-2765/issues/10)) — needs admin + `projectedfslib.h`
- [ ] **GPU WGSL / Triton kernels** ([#11](https://github.com/bahira/xeno-2765/issues/11)) and **Unified-4K router** ([#12](https://github.com/bahira/xeno-2765/issues/12))
- [x] **llm.asm integration** — XNF2 + native BF16 GGUF in the 00-engine loader and `llm-asm` CLI,
      pure NASM, byte-exact vs upstream F32 path — [`integrations/llm.asm/`](integrations/llm.asm/README.md)
      (×1.33 disk/page-cache; honest math in `docs/XENO_OS_llm_asm.md`)
- [ ] `xeno_py` — pip wheel: `.npy` / `.safetensors` + 3-line VectorDB
- [ ] **Self-speculative with a trained model** ([#13](https://github.com/bahira/xeno-2765/issues/13)) · **real `.safetensors`** ([#14](https://github.com/bahira/xeno-2765/issues/14))
- [x] **Linux lazy VFS** (XENO-OS v3, [#18](https://github.com/bahira/xeno-2765/issues/18)) — read/mmap/stdio decode on demand with a bounded
      residency budget; 4.4 GiB models bit-exact on 3.5 GiB RAM (`PROT_NONE`+`SIGSEGV`, no root) — [`docs/XENO_OS_lazy.md`](docs/XENO_OS_lazy.md)
- [ ] **RoPE-KV rotation predictor** ([#16](https://github.com/bahira/xeno-2765/issues/16))
- [ ] Public 3DGS / ScanNet / Mixamo corpus shoot-out vs Draco / Meshopt / Oodle

---

## Support

- **Ko-fi**: [https://ko-fi.com/bahira](https://ko-fi.com/bahira) — if you find XENO useful, consider buying me a coffee.
- **HuggingFace model**: [https://huggingface.co/ichibanm/Qwen4-35B-A3B-XENO](https://huggingface.co/ichibanm/Qwen4-35B-A3B-XENO) — XENO-compressed Qwen4-35B-A3B (66.2–67.1% band, lossless BF16).

---

<div align="center">
<i>Built empirically: every number in this README comes from a runnable script in this repo.<br/>
Paper-grade write-ups available on request. — R. Abdel-Aal, 2026</i>
</div>

