# XENO documentation

Every number in these notes comes from a module under `usecases/`, `osfs/` or
`recipes/`; when a figure is external, it is labelled as such and never mixed with a
local measurement.

| Doc | Contents |
|---|---|
| [research/PAPERS_PDF_42_JEWELS_AUDIT.md](research/PAPERS_PDF_42_JEWELS_AUDIT.md) | Exhaustive audit of all **42 PDFs** in `papers/pdf/` + `TOP10-REPORT.pdf`: newly integrated Part V jewels (**Causal `ln Z` merge**, **Heston Cov Grad**, **Ricci LID**, **DP Sampler**) + negative controls |
| [research/CODEX_V8_XPV4_VERIFICATION.md](research/CODEX_V8_XPV4_VERIFICATION.md) | Mathematical audit, live `1M`-token / `24Q` verification (`ASAN+UBSAN` clean) & native integration of XENO-PHOTON Master Codex v8.0 (`core/xpv4/` + `core/cuda/xeno_xpv4_dp4a.cu`) |
| [research/PAPERS_MATH_JEWELS_AUDIT.md](research/PAPERS_MATH_JEWELS_AUDIT.md) | Exhaustive audit of all XENO-2765 papers & `monographie.html` (10 mathematical jewels, empirical truth table, debunked traps, and `v0.9` integration blueprint) |
| [research/FRONTIER_ARCHITECTURES_2026.md](research/FRONTIER_ARCHITECTURES_2026.md) | Frontier 2026 architecture analysis (NF12 Mode `0x06`, DeepSeek mHC Sinkhorn, LoopKV/LoopMax, real `Qwen2.5-0.5B` benchmarks) |
| [CPU_OPTIMAL_MASTER_PLAN.md](CPU_OPTIMAL_MASTER_PLAN.md) | Unified CPU-optimal architecture & 36-paper synthesis (`XENO` × `XPv4` × `GROUNDED/OMEGA` × `SPEAR`) |
| [COMPATIBILITY.md](COMPATIBILITY.md) | What is demonstrated vs not: models, CPU (x86/Arm64 scalar), GPU (`sm_75`/`sm_121`), formats (`.xnt`, safetensors, GGUF, EXL3) |
| [PLAN_REMAINING_WORK_2026-12-11.md](PLAN_REMAINING_WORK_2026-12-11.md) | Prioritized plan for the remaining work, with execution status |
| [IMPROVEMENT_PLAN_2026-12-11.md](IMPROVEMENT_PLAN_2026-12-11.md) | Complete improvement plan (P0–P5), each item with effort, acceptance test and T4-validity |
| [README_AUDIT_2026-12-11.md](README_AUDIT_2026-12-11.md) | Audit of the README and GitHub page: accurate claims, gaps, version inconsistencies |
| [../benchmarks/RESULTS_TRAIN_C.md](../benchmarks/RESULTS_TRAIN_C.md) | Pure-C LLaMA trainer & inference (`gradcheck` 920 elems `cos=0.999998`, `2,304 tok/s` train / `223 tok/s` inference) |
| [sponsor_landing.html](sponsor_landing.html) | GitHub Sponsors console & grant briefs (`Bpifrance/i-Lab`, `Emergent Ventures`, `NLnet/OIS`) |
| [XENO_PAPERS_GAP_ANALYSIS.md](XENO_PAPERS_GAP_ANALYSIS.md) | Papers vs implementation gap analysis (`Codex v2/v3` + T4 rerun) |
| [XENO_CERTIFIED.md](XENO_CERTIFIED.md) | Certified BF16 mantissa-plane decoding, envelope sampling audit on Qwen2.5, and libm-free unitary rational RoPE |
| [XENO_WILD.md](XENO_WILD.md) | Rowhammer exponent bound, Squiggle, Swarm-Sync, Attention pruning and LUT-ALU (implemented); Unified-4K router and self-speculative (external) |
| [XENO_SYSTEM.md](XENO_SYSTEM.md) | CLI SHA256 round-trips, trained draft acceptance, RoPE-KV + pruning at T=32768, the Windows lazy page store, and what is blocked |
| [XENO_OS_llm_asm.md](XENO_OS_llm_asm.md) | the llm.asm loader integration math |
| [../papers/XENO_PAPER_CODEX_v2.md](../papers/XENO_PAPER_CODEX_v2.md) | the consolidated XENO monograph (Codex v2.0, 80+ verified experiments) |
| [../papers/XENO_PAPER_CODEX_v3.md](../papers/XENO_PAPER_CODEX_v3.md) | the GPU addendum (Codex v3.0, Tesla T4, LLM scaling, Qwen real-corpus runs) |
| [../papers/XENO_T4_RERUN_2026-12-04.md](../papers/XENO_T4_RERUN_2026-12-04.md) | T4 re-run of the v3.0 experiments: verbatim outputs, what reproduces and what varies (archived notebook included) |
| [../usecases/hyperion/README.md](../usecases/hyperion/README.md) | compressed-domain systems experiments (Hyperion/Omega/Wave/Trinity), Windows + Linux build |
| [../usecases/nonllm/README.md](../usecases/nonllm/README.md) | 20 non-LLM experiments on one tANS engine, Windows + Linux build |
| [../usecases/xeno_miracles/README.md](../usecases/xeno_miracles/README.md) | CFD-Shock, XenoDB, Singularity, Windows + Linux build |
| [../usecases/xeno_wild/README.md](../usecases/xeno_wild/README.md) | 20 kernel/hardware/crypto experiments, Windows + Linux build |
| [../usecases/xeno_apotheosis/README.md](../usecases/xeno_apotheosis/README.md) | 20 miracles in one binary, Windows + Linux build |
| [../usecases/xeno_bucket/README.md](../usecases/xeno_bucket/README.md) | bucket-factoring experiments, Windows + Linux build |
| [../usecases/xeno_plusultra/README.md](../usecases/xeno_plusultra/README.md) | plus-ultra experiments on the same engine, Windows + Linux build |
| [../usecases/xeno_batch/README.md](../usecases/xeno_batch/README.md) | Batch E/F/G: 45 experiments (bucket math, tANS-GPR, VEH arena, W^X, FFT, ECG, Gray-Scott, JIT assembler); E/F Windows + Linux, G Linux-only |
| [../usecases/xeno_suite/README.md](../usecases/xeno_suite/README.md) | integer-bucket GEMV library (rebuilt on Windows), XenoDB pushdown and Unified-4K lazy pager (Linux run, archived) |
| [../usecases/xeno_frontiers/README.md](../usecases/xeno_frontiers/README.md) | 3D Euler CFD, SDR RFI canceller, compressed SDF raymarch, Qwen-shaped Transformer; rebuilt and re-run on Windows |
| [../usecases/xeno_q6q8/README.md](../usecases/xeno_q6q8/README.md) | XENO-Q6 / XENO-Q8 weight format library (header-only C), Windows + Linux build |
| [../recipes/README.md](../recipes/README.md) | Hardware recipes index |
| [../recipes/dgx-spark/README.md](../recipes/dgx-spark/README.md) | DGX Spark (GB10, Arm64) recipe: `.xnt` audit, vLLM serving + benchmark, charts; portable scalar decode path |
| [../recipes/quantization/README.md](../recipes/quantization/README.md) | Quantization recipe: sizes, what fits in 16 GB to 141 GB, GGUF/AWQ/NF4 pipelines, `plan.py` |

**Status legend**

- **implemented** — code in the repo, built and run on the 2C/4T i7 rig.
- **external** — measured on the 8-core reference machine, not reproducible here.
- **blocked** — needs a GPU, Linux, admin rights or real model data; tracked in the
  [v0.5 milestone](https://github.com/bahira/xeno-2765/milestone/4).
