# XENO × SuperSpear — 2026 Frontier Architectures Analysis & Empirical Synergy Report

**Date:** December 9, 2026 · **Verification Hardware:** Linux x86\_64 AVX2 + FMA + BMI2 (GCC 13.3 & Clang 18.1, `-Wall -Wextra -Werror`)  
**Runnable Proof:** [`benchmarks/frontier/bench_frontier_2026.c`](../../benchmarks/frontier/bench_frontier_2026.c) (CTest target `frontier_2026_synergies`)  
**Contract:** Every claimed compression ratio is verified `memcmp == 0`; lossy vs lossless boundaries are stated explicitly.

---

## 1. Executive Synergy Matrix

| Frontier Architecture / Paper (2025–2026) | Core Mechanism | Direct Synergy with XENO / SPEAR | Regime | Measured Proof (`bench_frontier_2026.c`) | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NyoomFloat12 (NF12)** *(Liberman, Dao, Fu — NeurIPS 2026, Oct 2026)* & **DFloat11** *(NeurIPS 2025)* | Fixed 12-bit lossless BF16 via per-matrix power-of-2 exp shift + 13-op branchless SIMD decode + verbatim escape buffer | **CRITICAL:** Add NF12 fixed-12b as **Mode `0x06`** inside `core/bf16/` → fixes XENO v3's scalar unpack bottleneck while beating NF12's **175% blow-up on sparse/pruned zeros** | Lossless (`memcmp == 0`) | Dense Gauss: `75.11%` @ **5.34–6.56 GB/s** (6× faster than XENO v3); Hybrid beats BOTH pure NF12 & pure XENO v3 across all 5 regimes | **BUILD IMMEDIATELY (v0.7 #1)** |
| **DeepSeek mHC** *(arXiv:2512.24880, Jan 2026)* | Manifold-Constrained Hyper-Connections: projects `n×n` residual mixing matrices onto the Birkhoff polytope via 20 Sinkhorn-Knopp iters | **HIGH:** Sinkhorn-Knopp is `exp` + alternating row/col normalization — **SuperSpear AVX2 zero-`libm`** (`spear_exp2` + `rcp_ps` NR) accelerates CPU/edge mHC massively | Numerical parity (`< 1e-6`) | 16,384 × `4×4` × 20 iters: **6.22× speedup** (`11.98 → 1.93 ms`), `max_abs_err = 7.45e-7` vs `libm` | **BUILD IMMEDIATELY (v0.7 #2)** |
| **LoopLM / Recurrent Depth** *(Ouro 1.4B/2.6B ByteDance `2510.25741`, Huginn-3.5B, RLT Sep 2026 + FlashLoop, Loopy, WaveFront, LoopSpec)* | Iterates shared weight stack `R = 4..8` times in latent space (`2.6B` rivals `8–12B` dense); `Loopy` shows W4 quantization compounds across loops | **HIGH:** (1) Lossless XENO-BF16 eliminates `Loopy` compounding drift; (2) `FlashLoop` inter-loop KV XOR-delta crushes sparse loop updates; (3) `R×` amplification of SuperSpear sandwich RMSNorm/Softmax/SwiGLU | Lossless (`memcmp == 0`) | W4 drift `13.25% (R=4) → 19.98% (R=8)` vs XENO **`0.000`**; Inter-loop KV XOR-delta: `75.77% → 21.87%` (**3.47× smaller**, `memcmp == 0`) | **BUILD NEXT (v0.7 #3)** |
| **SubQ / Subquadratic Sparse Attention (SSA)** *(May–Dec 2026, Snap 1.3)* & **DeepSeek DSA** | Content-dependent sparse page routing (`O(N)` scaling to 12M context) attending only to top-`k` relevant KV pages | **HIGH (with NF12-AVX2):** Eliminates dense KV scan overhead (`0.75×`); random-access paged `.xeno` + NF12-AVX2 delivers both `-25%` lossless RAM & huge wall-clock speedup | Lossless on attended pages | Top-4% of 16,384 tokens: NF12-AVX2 paged KV hits **10.18× speedup** vs dense BF16 (`0.096 ms` vs `0.973 ms`) @ `75.12%` RAM (`err = 2.24e-8`) | **UNLOCKED BY MODE `0x06`** |
| **Plato's Key** *(Stanford Hazy Research — Cheng, Liu, Yau, Ré, Nov 25, 2026)* & **Universal Neuralese** *(Dec 2026)* | Closed-form Procrustes orthogonal rotation + 1 scalar scale (`z_B = μ_B + sR(z_A - μ_A)`) transfers factual keys across 12 LLMs; 256 PCs retain 74% transfer | **MEDIUM (Protocol/Edge):** Multi-agent latent key transport over `.xeno` containers (256-PC projection + XENO-BF16 lossless transport + AVX2 rotation). *Not* a full-space lossless compressor | Lossy projection + lossless wire (`memcmp == 0` on 256-PC) | Full 2048D → 256-PC + `.xeno`: **10.44× wire reduction** (`2048 → 196 KiB`), AVX2 transform `8.3–25 µs/key` | **EXPLORE (Multi-agent `.xeno` transport)** |
| **Google TurboQuant / PolarQuant** *(ICLR 2026, arXiv:2504.19874)* | Random orthogonal/FWHT rotation + fixed Lloyd-Max codebook + 1-bit QJL inner-product residual correction (3.5 b/val KV-cache) | **COMPLEMENTARY (Tiered KV):** Hot/sink KV pages lossless in XENO-BF16 (`memcmp == 0`) + cold long-context pages rotated via AVX2 FWHT + TurboQuant 3.5-bit | Hybrid lossless/lossy | Architectural synergy with XENO v5.2 progressive tiers | **WATCH / OPTIONAL TIER** |
| **Sparse-BitNet / 1.58-bit** *(arXiv:2609.16338, Sep 2026)* | Ternary weights `{-1, 0, +1}` with natural 2:4 sparsity | **ALREADY COVERED:** XENO-BF16 v3 Mode `0x05` (Sparse Zero-Bitmap) + Mode `0x01` (2-bit palette) already crush 50–70% zero distributions | Lossless (`memcmp == 0`) | 2:4 pruned `56.84%`, sparse 70% `36.82%` (vs NF12 `175%` / `169%`) | **COVERED BY v3** |

---

## 2. Deep Technical Findings & Measured Proofs

### 2.1 NyoomFloat12 (NF12, NeurIPS 2026) vs XENO-BF16 v3 — The Biggest Direct Discovery

**What NF12 does:** Liberman, Fang, Zhang, Dao & Fu (Together AI / Princeton / UCSD, Oct 2026) observe that after a per-matrix power-of-two exponent shift (exact, zero mantissa rounding), over 99.7% of trained BF16 LLM weights share the upper 4 exponent bits (`0111`). Dropping those 4 bits yields a fixed-length **12-bit (75.0%)** format decoded in 13–16 branchless SIMD/SIMT register instructions (3.2× faster than variable-length Huffman DFloat11), using an escape index into a verbatim BF16 buffer for rare outlier groups.

**What our empirical head-to-head (`EXP 1`) proved:**

| Distribution (`512×1024` = 1 MiB BF16) | XENO-BF16 v3 | NF12-12b (AVX2) | **Hybrid (XENO v3 + NF12 Mode `0x06`)** | XENO v3 Decode | NF12-AVX2 Decode | `memcmp == 0` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. LLM Gaussian `N(0, 0.02)` | 77.15% | **75.11%** | **75.11%** | 0.79 GB/s | **5.34 GB/s** | PASS |
| 2. LLM Outliers (`99% N + 1% ×10`) | 77.37% | **75.60%** | **75.60%** | 0.85 GB/s | **6.56 GB/s** | PASS |
| 3. Tight Trained Peak | **65.85%** | 75.01% | **65.85%** | 1.01 GB/s | 4.06 GB/s | PASS |
| 4. Pruned 2:4 (`50%` exact zeros) | **56.84%** | 175.00% *(blow-up!)* | **56.84%** | **4.99 GB/s** | 3.91 GB/s | PASS |
| 5. Sparse Deltas (`70%` exact zeros) | **36.82%** | 169.14% *(blow-up!)* | **36.82%** | 2.33 GB/s | 2.11 GB/s | PASS |

**Key Engineering Insight:**
1. On **dense Gaussian/Outlier weights**, NF12-style fixed-12b beats XENO v3 both in ratio (`75.11%` vs `77.15%`, eliminating the 16B/block palette header) and in decode throughput (**5.3–6.6 GB/s** vs `0.8 GB/s` scalar unpack — **~6.5× faster**!).
2. **NF12's fatal blind spot:** BF16 `0.0` has exponent `0`, which lies outside `[112..126]`. Whenever a model is pruned (2:4) or contains sparse activation/LoRA deltas, virtually every 8-weight group triggers an NF12 escape, inflating NF12 to **169–175%**!
3. **Actionable Synergy (`XENO-BF16 v4`):** Adding NF12-style fixed-12b shift-nibble as **Mode `0x06`** inside XENO-BF16 gives a **strictly Pareto-dominant lossless codec**: NF12 ratio & AVX2 speed on dense LLM tensors, and XENO v3's `36.8–65.8%` compression on trained, pruned, and sparse tensors.

---

### 2.2 DeepSeek mHC (arXiv:2512.24880) — SPEAR AVX2 Sinkhorn-Knopp Birkhoff Projection

DeepSeek's **Manifold-Constrained Hyper-Connections (mHC)** stabilizes multi-stream residual networks (`n = 4` parallel residual streams) by projecting each layer's `4×4` mixing matrix `H_res` onto the **Birkhoff polytope** (doubly stochastic matrices) using **20 Sinkhorn-Knopp iterations** (`exp` followed by alternating row/column normalizations). DeepSeek wrote custom TileLang GPU kernels to keep overhead to 6.7%.

In **`EXP 2`**, we implemented a **SoA-batched AVX2 SPEAR Sinkhorn-Knopp kernel** processing 8 `4×4` matrices in lockstep across 16 YMM registers using `spear_exp2_minimax5` + `_mm256_rcp_ps` + 1 Newton-Raphson step (zero `libm`):
- **16,384 × `4×4` × 20 iters (GCC 13):** `11.980 ms` (`libm expf + /`) → **`1.927 ms` (6.22× speedup)**; Clang 18 (`4096 × 4×4`): **6.63× speedup**.
- **Numerical parity vs `libm`:** `max_abs_err = 7.451e-07`, identical Birkhoff convergence (`6.902e-03` vs `6.902e-03`).

---

### 2.3 LoopLM / Recurrent Depth (Ouro, Huginn, RLT, FlashLoop, Loopy, WaveFront, LoopSpec)

Looped Language Models (**Ouro-1.4B/2.6B** by ByteDance, `arXiv:2510.25741`, 7.7T tokens, matching 4B–12B dense models) reuse a single shared transformer stack `R = 4` times per token. Over 158 follow-up papers in 2026 (including **FlashLoop**, **Loopy**, **WaveFront**, **LoopSpec**, **MELT**, **HLA**, **LLA**) reveal three extraordinary synergies with XENO × SuperSpear:

1. **Zero Compounding Quantization Error (`Loopy`, Oct 2026):** `Loopy` demonstrated that low-bit quantization error in a shared recurrent core compounds across loops. In **`EXP 3A`**, simulating `R = 1..8` recurrent residual loops (`256×256` shared block with SPEAR RMSNorm):
   - **W4 lossy quantization** relative L2 drift grows from **13.25% (`R=4`) → 19.98% (`R=8`)**.
   - **XENO-BF16 v3 (`memcmp == 0`)** achieves **`0.000e+00` drift** at `R=8` while cutting shared core memory by `~24%`.
2. **Inter-Loop KV-Cache XOR-Delta Compression (`FlashLoop`, Sep 2026):** `FlashLoop` showed that cross-loop updates concentrate sparsely on a small subset of tokens/entries. In **`EXP 3B`** (15% sparse refinement between loop `t-1` and `t`):
   - Independent XENO-BF16 compression: `75.77%`
   - **XOR-Delta (`KV[t] ^ KV[t-1]`) + XENO-BF16 v3:** **`21.87%` (3.47× smaller, `memcmp == 0` PASS!)**
3. **Multiplier on SuperSpear Algebraic Kernels:** Ouro uses **sandwich RMSNorm** + SwiGLU + RoPE + Softmax on *every* loop (`4×` per token). SuperSpear's zero-`libm` RMSNorm (**2.78×**), Softmax (**7.02×**), and SwiGLU scale linearly with recurrent depth `R`.

---

### 2.4 SubQ / Subquadratic Sparse Attention (SSA, May–Dec 2026) & DeepSeek DSA

SubQ (Subquadratic, May–Dec 2026; Snap 1.3 released Dec 7, 2026) and DeepSeek Sparse Attention (DSA) demonstrate that 1M–12M token contexts rely on **content-dependent sparse retrieval of top-`k` KV pages** rather than dense `O(N²)` scans.

In **`EXP 4`** (top-4% pages over `16,384` tokens, `head_dim = 128`, `memcmp == 0` exact attention on selected pages):
- **Dense Raw BF16 Attention (`100%` scan):** `0.973 ms`
- **SSA Top-4% over XENO-BF16 v3 (current scalar `decode_row_v3_to_bf16`):** `3.331 ms` (`0.29×` — *honestly exposes XENO v3's scalar byte-loop unpack bottleneck!*)
- **SSA Top-4% over NF12-AVX2 fixed-12b paged store (`75.12%` RAM, lossless):** **`0.096 ms` (10.18× speedup over dense BF16, 34.7× faster than scalar unpack!)** with `max_abs_err = 2.235e-08`.

**Takeaway:** Vectorizing `decode_row_v3_to_bf16` + adding NF12 Mode `0x06` directly turns XENO's paged `.xeno` KV store from a capacity-only trade-off (`0.75×` on dense scan) into a **10×+ sparse-attention engine with `-25%` lossless memory**.

---

### 2.5 Plato's Key (Stanford Hazy Research, Nov 25, 2026) & Universal Neuralese

Cheng, Liu, Yau & Ré (*Plato's Key*, Nov 25, 2026) proved that a closed-form Procrustes orthogonal rotation `R = UV^T` and a single global scale `s` transfer factual hidden states across 12 base LLMs (`1.5B–27B`) with 41% median transfer (73% of self-swap ceiling), 99% chain retention (`A → B → C`), 18% dark memory recovery, and **74% transfer retention using only 256 principal components** (out of 1,536–5,120 dims).

**Honest scope:** Plato's Key is a *functional* cross-model latent transfer map, not a lossless byte compressor of full hidden states. Its real synergy with XENO-SPEAR is **multi-agent "Neuralese" transport**:
- **`EXP 5`:** Projecting `512 × 2048D` BF16 keys → `256-PC` + lossless `.xeno` container shrinks wire traffic from `2048 KiB → 196.26 KiB` (**10.44× total reduction**, `76.66%` bit-exact `memcmp == 0` on the 256-PC stream), with AVX2 `s*R*(z - μ_A) + μ_B` taking `8.3–25 µs/key`.

---

## 3. Real Repo Corpus Validation (`data/corpus/*`, `cli/xeno`)

Re-verified bit-exact (`memcmp == 0`) against `miniz -9` (deflate) on all 7 real files in `data/corpus/`:

| File (`data/corpus/`) | Raw Bytes | XENO Lossless | Mode Auto-Routed | `miniz -9` | Gain vs `miniz -9` | XENO Decode |
| :--- | ---: | ---: | :--- | ---: | :---: | ---: |
| `image.rgb` | 12,288 | **4,860 (39.55%)** | Mode 3 (`image-RGB`) | 9,993 (81.32%) | **2.06× smaller** | 124.1 MiB/s |
| `telemetry.bin` | 8,000 | **1,104 (13.80%)** | Mode 2 (`int32-AR`) | 2,169 (27.11%) | **1.96× smaller** | **488.4 MiB/s** |
| `trajectory.f32` | 12,000 | **6,220 (51.83%)** | Mode 5 (`float32-AR`) | 10,931 (91.09%) | **1.76× smaller** | **232.0 MiB/s** |
| `logs.json` | 11,090 | **89 (0.80%)** | Mode 4 (`bwt-lzp`) | 110 (0.99%) | **1.24× smaller** | 295.7 MiB/s |
| `dna.txt` | 8,000 | **2,123 (26.54%)** | Mode 1 (`smallalpha`) | 2,574 (32.17%) | **1.21× smaller** | 19.0 MiB/s |
| `argparse.py` | 9,717 | **3,074 (31.64%)** | Mode 4 (`bwt-lzp`) | 3,098 (31.88%) | **1.01×** | 24.4 MiB/s |
| `stdlib_text.txt` | 11,667 | 3,417 (29.29%) | Mode 4 (`bwt-lzp`) | **3,404 (29.18%)** | 1.00× (tie) | 24.0 MiB/s |

---

## 4. `v0.7` Implementation & Measured Results (Shipped & Verified)

All three roadmap items above have been implemented in `core/bf16/xeno_bf16_v3.{h,c}`, exposed in Python (`bindings/python/xenocodec/torch_v3.py`), and verified bit-exact (`memcmp == 0`, 16/16 CTest PASS under GCC 13 & Clang 18 `-Wall -Wextra -Werror` + PyTorch CPU):

1. **Issue #32 — XENO-BF16 v4 Mode `0x06` (NF12 Fixed-12b Shift-Nibble) + Vectorized AVX2 `decode_row_v3_to_bf16`:**
   - **LLM Gaussian `N(0,0.02)` (`512×1024`):** `77.15% @ 0.79 GB/s` → **`75.69% @ 9.55 GB/s`** (**12.1× faster**, **1.91× faster than standalone NF12** `5.00 GB/s`, `memcmp == 0`).
   - **LLM Outliers (`1% ×10`):** `77.37% @ 0.85 GB/s` → **`75.74% @ 13.12 GB/s`** (**15.4× faster**, **2.20× faster than standalone NF12** `5.95 GB/s`, `memcmp == 0`).
   - **Tight Trained / Pruned 2:4 / Sparse 70%:** retains full adaptive dominance (**65.85% / 56.84% / 36.82%**, `2.53–5.29 GB/s`) where standalone NF12 blows up to `169–175%`.
   - **5054/5054 fuzzing** (`test_xeno_mmap_fuzz`) + `test_v4_frontier_api` PASS (`memcmp == 0`).
2. **Issue #33 — Promoted `spear_mhc_sinkhorn_4x4_avx2` (C99 + PyTorch `spear_mhc_sinkhorn`):**
   - `16,384 × 4×4` (20 iters, GCC 13): `11.741 ms → 1.894 ms` (**6.20× speedup**, `max_abs_err = 7.451e-07`, identical Birkhoff convergence to `libm`).
   - Odd-tail batch (`4109 = 4096 + 13`): **6.65× speedup**, `max_abs_err = 7.451e-07`.
   - PyTorch CPU (`(16,4,4)`, `(7,4,4)`, `(2,3,4,4)`): `max_err ≤ 5.96e-07`, doubly stochastic `< 1e-4`.
3. **Issue #34 — `XENO-LoopKV` Promoted Paged Random-Access & Inter-Loop XOR-Delta APIs:**
   - `xeno_v3_unpack_pages_bf16`: SubQ/SSA top-4% sparse paged KV over `16,384` tokens jumped from `3.331 ms (0.29×)` scalar to **`0.102 ms` (5.91× speedup vs dense BF16 `0.604 ms`, 32.7× faster than v3 scalar)** @ **75.26%** lossless RAM (`err = 2.235e-08`).
   - `xeno_v3_pack_xor_delta_bf16` / `xeno_v3_unpack_xor_delta_bf16`: FlashLoop inter-loop KV shrinks `75.24% → 21.87%` (**3.44× smaller**, `memcmp == 0`).

---

## 5. Real Trained LLM Weights Validation (`Qwen/Qwen2.5-0.5B` BF16)

Reproducible script: [`benchmarks/frontier/bench_real_safetensors.py`](../../benchmarks/frontier/bench_real_safetensors.py) (`OMP_NUM_THREADS=2`, Linux x86\_64 `AVX2+FMA`, GCC 13 `libxeno_spear_v3.so`, **290/290 tensors `memcmp == 0` PASS** across all **494,032,768** real BF16 parameters):

| Layer Family (`Qwen/Qwen2.5-0.5B`) | Tensors | Raw MiB | XENO v4 (`--flat256`) | Ratio (`--flat256`) | Ratio (row-aligned) | AVX2 Decode |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `embed_tokens` | 1 | 259.66 | 195.85 | **75.43%** | 78.93% | 4.31–5.03 GB/s |
| `down_proj` (`cols = 4864`, aligned) | 24 | 199.50 | 150.98 | **75.68%** | **75.68%** | 5.67–6.29 GB/s |
| `gate_proj` (`cols = 896`) | 24 | 199.50 | 150.92 | **75.65%** | 79.12% | 6.42–6.52 GB/s |
| `up_proj` (`cols = 896`) | 24 | 199.50 | 150.94 | **75.66%** | 79.14% | 6.75–7.05 GB/s |
| `q_proj` (`cols = 896`) | 48 | 36.79 | 27.85 | **75.70%** | 79.16% | **9.65–9.95 GB/s** |
| `o_proj` (`cols = 896`) | 24 | 36.75 | 27.82 | **75.69%** | 79.16% | 6.67–7.90 GB/s |
| `k_proj` / `v_proj` (`cols = 896`) | 96 | 10.52 | 7.96 | **75.74%** | 79.20% | **9.65–10.03 GB/s** |
| `layernorm` | 49 | 0.08 | 0.06 | **70.69%** | **70.69%** | *(small)* |
| **Total (Full Model, 290/290 PASS)** | **290** | **942.29** | **712.38** | **75.60%** | **78.35%** | **5.77–6.06 GB/s** |

*Honest note:* In row-aligned GEMM mode, layers with `cols = 896` (`896 = 3×256 + 128`) leave a 128-element raw tail per row (`79.1%`), whereas 256-aligned layers (`down_proj`, `4864`) and `--flat256` storage packing hit **75.60%** across the entire model (`-229.91 MiB` saved, full model decoded in `171 ms` on 2 CPU threads, `memcmp == 0`).

---

## 6. LoopMax (`arXiv:2612.11533`, NUS Dec 7, 2026) × XENO-SPEAR Empirical Validation

Reproducible CTest #17: [`benchmarks/frontier/bench_loopmax_xeno.c`](../../benchmarks/frontier/bench_loopmax_xeno.c) (`frontier_loopmax_xeno`, GCC 13 & Clang 18 `-Wall -Wextra -Werror`, `memcmp == 0`).

LoopMax accelerates Looped Transformers (`Ouro-1.4B/2.6B`, `Huginn-3.5B`) by **9.90×** (`τ = 16.3` tokens/verify) via shared-backbone `B = 16` parallel drafting + speculative verification across recurrent depths (`d=1/R=4` on Ouro, `d=8/R=32` on Huginn). Three direct CPU/memory synergies validated empirically:

1. **Batched Verification Amortization (`EXP A`, `2048×2048` XENO-BF16 v4 @ `75.70%`, `memcmp == 0`):**
   - `xeno_v3_linear_fwd` (`6×16` L1-tiled AVX2 GEMM) scales from `1.463 ms/tok` at `M = 1` (AR) to **`0.214 ms/tok` (`6.83×`)** at `M = 16`, **`0.139 ms/tok` (`10.56×`)** at `M = 32` (`12.11×` on Clang 18), and **`0.123 ms/tok` (`11.91×`)** at `M = 48`.
   - End-to-end Ouro (`d=1, R=4, τ=15`) linear cost drops from `87.77 ms → 27.01 ms` (**3.25× CPU speedup** on GCC 13, **3.96×** on Clang 18; `max_abs_err ≤ 7.15e-7`, preserving LoopMax's exact target distribution).
2. **Huginn-3.5B (`R = 32` loops) Tiered Multi-Loop KV-Cache (`EXP B`):**
   - LoopMax reads only **9 Hot loops** (`r = 1..8` shallow verifier + `r = 32` final draft context) on every draft step, leaving **23 Cold loops** (`r = 9..31`) idle until amortized full verification.
   - Storing the 9 Hot loops in Mode `0x06` (`75.22%`) + the 23 Cold loops via [`xeno_v3_pack_xor_delta_bf16`](../../core/bf16/xeno_bf16_v3.h) (`21.86%`, full cold sweep `0.89 ms`) shrinks the `32×` KV footprint to **`36.86%` (2.71× smaller than raw BF16)** with **32/32 loops `memcmp == 0` PASS** (`0.00%` drop in acceptance length `τ`, synthetic 15% deep-loop sparse refinement model).
3. **Progressive 1-File LoopMax Drafting (`EXP C`):**
   - One lossless weight buffer serves **Tier 2 (12-bit, 75% weight bytes)** for shallow drafting (`cos_sim = 0.999653`, **96.9%** top-1 agreement) and **Tier 3 (16-bit exact, `memcmp == 0`)** for final target verification with **0 bytes** of extra draft model RAM.



