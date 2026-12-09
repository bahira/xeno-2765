# Complete Audit of `papers/pdf/` (42 PDF Papers + `TOP10-REPORT`) — Mathematical Jewels, Integrations & Honest Boundaries

**Date:** 2026-12-09  
**Scope:** All **42 PDFs** in [`papers/pdf/`](../../papers/pdf/) (complementing our earlier audit of `papers/*.md` & `monographie.html` in [`PAPERS_MATH_JEWELS_AUDIT.md`](PAPERS_MATH_JEWELS_AUDIT.md)).  
**Newly Integrated into Native C99/AVX2 (`libxeno_xpv4_codex`):** [`core/xpv4/xeno_xpv4.h`](../../core/xpv4/xeno_xpv4.h), [`core/xpv4/xeno_xpv4.c`](../../core/xpv4/xeno_xpv4.c), [`tests/test_xpv4_codex_v8.c`](../../tests/test_xpv4_codex_v8.c) (**Tests #14–#17**, `-Wall -Wextra -Werror` + ASAN/UBSAN clean).

---

## 1. High-ROI Jewels Newly Integrated Today (`core/xpv4/`, Tests #14–#17)

| Jewel / Source Paper | Exact Equation / Algorithm | Where Integrated | Measured Verification (`tests/test_xpv4_codex_v8.c`) |
|---|---|---|---|
| **1. Causal `ln Z` & Online Merge** ([`TOP10-REPORT.pdf`](../../papers/pdf/TOP10-REPORT.pdf) E1 blocker) | `xpv4_query_causal` masks $t \le t_{\max}$ (blocking future L2/L3 coarse fallbacks on tail partial blocks); `xpv4_softmax_merge` fuses disjoint `(V_A, ln Z_A)` + `(V_B, ln Z_B)` via exact logsumexp | [`xpv4_query_causal`](../../core/xpv4/xeno_xpv4.c), [`xpv4_softmax_merge`](../../core/xpv4/xeno_xpv4.c) | Test **#14**: future decoy needle (`#3000`) ignored, **`arg = 1500`** exact, **`\|Δ ln Z\| = 2.25e-6`**, **`cos = 1.000000`** vs causal FP64 oracle |
| **2. Single-Pass Covariance Greeks** ([`XENO-HESTON-COV.pdf`](../../papers/pdf/XENO-HESTON-COV.pdf)) | Exact query sensitivity without finite differences or Malliavin weights: $\nabla_Q \mathbb{E}_\beta[V_c] = \text{scale}\cdot\beta\big(\mathbb{E}_\beta[K\,V_c] - \mathbb{E}_\beta[K]\,\mathbb{E}_\beta[V_c]\big)$ | [`xpv4_cov_grad_f64`](../../core/xpv4/xeno_xpv4.c) | Test **#15**: `grad[0] = 0.339991` (FD `0.340047`), `grad[1] = 0.005956` (FD `0.005957`, **`err = 9.95e-7`**) in 1 pass |
| **3. Dual-Scale LID & OOD Void** ([`XENO-RICCI-DIMENSION.pdf`](../../papers/pdf/XENO-RICCI-DIMENSION.pdf)) | Two evaluations of isometric FGT $\ln Z(\sigma)$ yield $\hat{d}(x) = \frac{\ln Z(\sigma_2) - \ln Z(\sigma_1)}{\ln(\sigma_2 / \sigma_1)}$ + instant OOD collapse score (`ln Z(σ1)`) | [`xpv4_ricci_lid_f64`](../../core/xpv4/xeno_xpv4.c) | Test **#16**: $d=2 \to \hat{d}=2.015$, $d=4 \to \hat{d}=3.820$, OOD void **`ln Z_1 = -1142.39`** (vs `+5.54` in-manifold) |
| **4. Calibrated DP Exponential Mechanism** ([`XENO-DP-ORACLE.pdf`](../../papers/pdf/XENO-DP-ORACLE.pdf)) | Fixes deterministic $\mathbb{E}_\beta[V]$ leak & fixed-$\Delta_{\text{cut}}$ tail breach ($Ne^{-\Delta_{\text{cut}}}$) via calibrated $\Delta_{\text{cut}}(\varepsilon, \delta) = \varepsilon + \ln(N/\delta)$ + chunk-prefix categorical draw | [`xpv4_dp_sample`](../../core/xpv4/xeno_xpv4.c) | Test **#17**: `delta_cut = 21.361` exact, empirical draw frequency **`0.8780`** vs exact Boltzmann **`0.8808`** (`diff = 0.0028`) |

---

## 2. Other Core Algorithmic Jewels in `papers/pdf/` (Ready or Mapped)

| Category | Papers in `papers/pdf/` | Core Mathematical Jewel | Status in `xeno-2765` |
|---|---|---|---|
| **Billion & 100M Scale** | `Sub-11 ms...1.074B in 1 GiB RAM.pdf` (**GIGA-1B**), `Exact Continuous-Query...100M.pdf` (**100M-BITBUCKET**) | **256-bin histogram Softmax** ($O(256)$ `exp()` instead of $10^9$); **1-bitwise `k_opt = (q_pos & o) \| (~q_pos & a)`** + Hamming ball (`768 MiB` for `100.66M`, `3.108%` open) | Documented architectural blueprint in `docs/CPU_OPTIMAL_MASTER_PLAN.md`; top Phase-2 target if scaling past `16M` |
| **Exact Quantum / Ising Spin Glass** | `Exact 40-Qubit Bounded-Cut...pdf` (**40Q**), `Exact Bound-Pruned Transfer-Tensor...pdf`, `XENO-KNOT-B3.pdf` | Split `40Q` ($2^{40}$ states) into **two `20Q` halves** (`2^{20}` each) with 4-level Kronecker dual bounds `(P_A, P_B)`; `Z_4`-invariant SU(4)/B3 braid compiling | `20+K` (`24Q`/`32Q`) MitM QUBO shipped in [`xpv4_qubo_solve`](../../core/xpv4/xeno_xpv4.c); `40Q` Kronecker half-splitting extends it cleanly |
| **Zero-Rebuild Conditioning & Rank** | `Arbitrary-Subset Marginalization...pdf`, `XENO-BLIND-ISOMETRY.pdf`, `Greedy Rank-1 Tensor CP...pdf`, `Zero-Epoch Local KRR.pdf` | Sign-safe Active-Mask `D_pad` bounds; secret $O(D)$ rotation $R$ keeping `UB_ball,L2` exact (`0.00` shift, passive obfuscation only); 1M greedy rank-1 CP pursuit | Active-Mask shipped in [`core/xeno_xpv4.h`](../../core/xeno_xpv4.h); Rotation invariance verified in [`real-kv-validation/test_xpv4_rotation.py`](../../real-kv-validation/test_xpv4_rotation.py) |
| **Physics, Biology, Graphs & RL** | `XENO-MPPI.pdf`, `XENO-SCHRÖDINGER-FLOW.pdf`, `CRISPR.pdf`, `XENO-METABOLIC-FBA.pdf`, `XENO-ACOUSTIC-SURGERY.pdf`, `RADIANCE.pdf`, `Program-Synth.pdf`, `Spectral Heat-Kernel Forensics.pdf`, `XENO-3BODY-CHAOS.pdf`, `XENO-KESSLER-ORBIT.pdf`, `Data-Driven Subgrid-Scale LES.pdf`, `Anchor-Conditioned Protein Loop.pdf`, `Sub-Millisecond Hypocenter.pdf`, `XENO-CAUSAL-RUNG3ANMORE.pdf`, `XENO-HEAR-THE-DRUM.pdf`, `XENO-FMM-64D.pdf`, `Compact Random-Fourier NN.pdf`, `XENO-SYNAPSE-LORA.pdf`, `XENO-SHANNON-RD.pdf` | Exact `O1`/`O2` Boltzmann, Veronese 10D, FGT 63D, Dinkelbach fractional lifting, OMP MGS, FHRR VSA cleanup — **all powered by the exact same `libxeno_xpv4_codex` + `core/xeno_xpv4.h` primitives** | Core solver substrate (`O1`, `O2`, `Dinkelbach`, `Veronese`, `FGT`, `CRISPR`, `OMP`, `Jacobi SVD`, `LOOP-CG`, `Causal lnZ`, `Heston Cov`, `Ricci LID`, `DP Sampler`) **100% implemented & verified** in `core/xpv4/` |

---

## 3. Crucial Empirical Truths & Negative Controls from `TOP10-REPORT.pdf` & PDFs

Keeping true to our empirical honesty contract, these findings from `TOP10-REPORT.pdf` and `papers/pdf/` delimit exact validity boundaries:
1. **Naive KV Pooling Destroys Perplexity (`TOP10` E8):** Averaging adjacent post-RoPE keys (`pool x2`) blew up Qwen2.5 WikiText PPL from **`6.83` → `2,124,796`** (`random drop x2` only degraded to `26.0`). This validates XENO's **lossless / top-k exact-key architecture** (`LoopKV v2` + `XPv4`) over naive token averaging.
2. **Real Qwen2.5 KV Cache Has Hidden Rank Slack (`TOP10` E5 & E9):** Per-head Qwen2.5 query LID averages **`2.43 / 64`** and KV effective rank averages **`20.6 / 64`**. Uniform `INT8` spends `512 bits` where `344.8 bits` suffice (`67.4%`), and `INT4` spends `256 bits` where `86.1 bits` suffice (`33.6%`), confirming that **per-head adaptive allocation** is the #1 remaining KV compression opportunity.
3. **LID Does Not Predict Attention Entropy (`TOP10` E5):** Across all `336` Qwen2.5 heads, Spearman correlation between LID and mean attention entropy is **`ρ = -0.048` (`p = 0.38`)** — LID measures representation manifold dimension, not pruning sparsity.
4. **Repulsive Void-Hunting & Low-$\beta$ Rate-Distortion Open ~100% of Chunks (`Repulsive Partition-Function Ascent.pdf`, `XENO-SHANNON-RD.pdf`):** Once a probe sits in empty interstitial space equidistant from all clusters, or when $\beta$ is small (`N_eff >> 1`), BVH pruning hits the physical information-theoretic boundary and evaluates `97–100%` of chunks cleanly at AVX2 dense throughput.
5. **Latency Discrepancy (`TOP10` E4/E10 `SYNAPSE-LORA`):** Manifold priors beat SGD by `4.9–7.2×` in MSE, but pure-Python `1M` synthesis took `4.9 s` (not `1.45 ms`) and tiny rank-64 families did not shift full Qwen PPL.
6. **$O(D)$ Isometry Security Boundary (`XENO-BLIND-ISOMETRY.pdf`):** Fixed orthogonal rotation leaks the Gram matrix $K K^\top$ — it is passive coordinate obfuscation for offloading, **not** IND-CPA cryptography.
