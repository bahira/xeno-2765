# Papers vs implementation: gap analysis and public-repo plan

Analysis of `papers/XENO_PAPER_CODEX_v2.md`, `XENO_PAPER_CODEX_v3.md` and
`XENO_T4_RERUN_2026-12-04.md` against what exists in this repository.

Status legend:

- **A** verified on this machine (Windows, CPU, MinGW) during this audit.
- **B** implemented, verified elsewhere (GPU / Linux / 8-core) or in CI.
- **C** external reference source only: stored, not built or verified here.
- **D** paper only, not implemented anywhere in the repo.
- **E** implemented but with a documented negative result or honest limit.

## 1. Verification done for this audit

The 10 split prototypes under `usecases/part3/external/features/` were built and
run here (except #8, POSIX-only). Ratios match the Linux run; throughput differs
as expected.

| # | Prototype | Ran here | Matches the paper |
|---|---|---|---|
| 01 | Repo-Forge AVX2 encoder | 6.00x (scalar 2.80 -> 16.78 GB/s) | ratio/memcmp yes, speedup larger here |
| 02 | DDP-GradSync | 75.05%, **0.74x on 10GbE** | yes, including the loss |
| 03 | Adversarial Voice Shield | 20/20, SNR 46.4 -> 169.0 dB | exact |
| 04 | Fractal-L1 tANS | 55.96% -> **31.34%** | exact |
| 05 | Bidirectional tANS | 54.4% -> 93.8% recovery | exact |
| 06 | Piggyback telemetry | 60.53%, 151.1 dB, 100% | exact |
| 07 | KV semantic eviction | FIFO 0/10 vs ExpNorm 10/10 | exact |
| 08 | Lazy-Safetensors | **not built** (mmap/sigaction) | - |
| 09 | 3DGS 1M splats | 28.00 -> 20.44 MB (73.00%) | exact |
| 10 | Subbotin 8-way SIMD | 38.09%, 8-way decode 1.49x | ratio exact, speed machine-specific |

## 2. Codex v2.0 concepts

### Chapter I - information theory

| Concept | Status | Where | Public repo? |
|---|---|---|---|
| Subbotin carryless range coder | A | `core` | inside `xeno` |
| ARC-2099 logistic mixing | B | `nonllm/batch2`, `apotheosis`, T4 re-run | inside `xeno` (entropy module) |
| 11-bit zero-gap x5 tANS | A/B | `part3` (`tans11`), T4 re-run 47.64% | inside `xeno` |
| Vectorized rANS | D | prototype only, **not roundtrip-validated** | no, until validated |
| Fractal-L1 4-table | A (feature #4) | external features | fold into `xeno` |
| BiDir-CRC16 | A (feature #5) | external features | fold into `xeno` |
| Coprime-Cipher + Shamir | partial: Shamir A (`plus_ultra4`), Coprime C | `external/coprime_cipher_stego.c` | maybe `xeno-entropy` |
| phi32 / phi16 bijections | A | `core` | inside `xeno` |
| LeGall 5/3 wavelet | A | `plus_ultra` | inside `xeno` |
| AR(2k) / 1-step RoPE | A | `rope_rot.c`, `xeno_system` | inside `xeno` |
| 8-way Subbotin SIMD | A/E (feature #10): decode wins, **encode slower** | external features | negative result, document only |

### Chapter II - algebra, wavelets, compressed physics

| Concept | Status | Where | Public repo? |
|---|---|---|---|
| MED predictor | A | `core` mode 3 | inside `xeno` |
| NaN-safe self-healing | A | `xeno_wild2`, batches | inside `xeno` |
| Compressed-space PDE (wave, Euler) | A | `xeno_miracles`, `hyperion/wave` | inside `xeno-experiments` |

### Chapter III - bucket factoring

| Concept | Status | Where | Public repo? |
|---|---|---|---|
| Associative int64 buckets (1T==8T) | A | `xeno_suite/test_bucket`, `bucket`, `plus_ultra` | **`xeno-exact-numerics`** (repo exists, code not extracted) |
| Dual-blind matmul | A | same | same |
| Freivalds GF(2^61-1) | A | same | same |
| Kulisch anti-cancellation | A | same | same |
| `vpmaddwd` integer GEMV | A | same | same |

### Chapter IV - AI tensors

| Concept | Status | Where | Public repo? |
|---|---|---|---|
| Shannon bounds | A | `papers`, `xenocodec` bench | inside `xeno-papers` |
| Top7-3Bit / v7-4Bit | A | `part3/xeno_top7_3bit` | inside `xeno` |
| Unified-4K router | **C** | `external/unified4k_selfspec.c`, reimpl; **CLI not wired (issue #12)** | **yes: `xeno-unified4k`** |
| TriStream | A | `part3/xeno_tristream` | inside `xeno` |
| ZeroCopy-MoE | C (a version in `omega`) | `external/zerocopy_moe.c` | maybe `xeno-moe` |
| Hölder pruning | A | `xeno_system`, `hyperion`, GPU (B) | **yes: `xeno-kv`** |

### Chapter V - systems

| Concept | Status | Where | Public repo? |
|---|---|---|---|
| SIGSEGV + MADV arena | A | `hyperion virt`, `wild4`, `apotheosis` | inside `xeno-osfs` / `xeno` |
| DNA storage | A | `trinity` | maybe `xeno-dna` |
| W^X JIT | A | `wild1`, `apotheosis` | inside `xeno` |
| Cloak / stego | A | `trinity`, `omega` | inside `xeno` |
| Spectral-MRI | A | `xeno_wild2` | inside `xeno-experiments` |
| TimeTravel debugger | A (`omega` stage 4) + C | `omega`, `external/timetravel_debugger.c` | inside `xeno` |
| 20-qubit simulator | A | `apotheosis` | low priority |
| HFT | A | `part3/xeno_fintech_hft` | inside `xeno-experiments` |

### Chapter VII - roadmap items

| Item | Status | Public repo? |
|---|---|---|
| `libxeno_bucket.a` (pure-integer kernel) | partial (`xeno_suite`) | `xeno-exact-numerics` |
| Real corpus validation (Qwen, Llama, real KV) | **D** | needs `xeno-bench` or `xeno-papers` artifacts |
| GPU HBM3 / WebGPU port | **D** | `xeno-gpu` |
| Linux kernel `xeno_zcomp` | **D** | `xeno-zcomp` (blocked, needs Linux kernel work) |
| DuckDB / Arrow / llama.cpp connectors | **D** | `xeno-connectors` |

## 3. Codex v3.0 (GPU) concepts

Everything in this chapter ran on a T4 and exists only in the notebook, not as
source in the repo.

| Concept | Status | Public repo? |
|---|---|---|
| CUDA Top7-3Bit unpack+GEMV | B (notebook), no source | `xeno-gpu` |
| Hölder KV fused CUDA | B (notebook) | `xeno-gpu` |
| Split 9-bit -> int8 `dp4a` | B (notebook) | `xeno-gpu` |
| WMMA roofline / hybrid unpack+cuBLAS | B (notebook) | `xeno-gpu` |
| Q6/Q8 CUDA GEMV | B (notebook); CPU format A (`xeno_q6q8`) | `xeno-gpu` + `xeno-q6q8` |
| Turbo CUDAGraph engine | B (notebook) | `xeno-gpu` |
| INT8 Tensor Core | B (notebook) | `xeno-gpu` |
| `GGML_TYPE_XENO_Q6/Q8` in llama.cpp | **D** | `xeno-llamacpp` |
| Qwen4-35B-A3B audit | B (notebook, GPU + 111 GB shards) | not reproducible publicly |
| Real Qwen2.5-0.5B corpus | B | `xeno-bench` |
| PPL / loss end-to-end test (cell 24) | **A** (measured: 8b PPL 31.387 -> 32.231, 1.027x, top-1 0.891; 8bsh 1.019x, top-1 0.951) | `benchmarks/bench_int8_ppl.py` |

## 4. T4 re-run: what is still open

- **Eager XENO Top15-4Bit inference: 17.9 tok/s vs 27.44 in v3.0 (-35%), cause
  not isolated.** `Exact=68/68` and `-24.7%` VRAM reproduce, so correctness is
  not the issue. This is an open research question worth its own issue.
- The notebook does not replay the whole campaign: no FP16 CUDAGraph baseline,
  no B=256, no INT8 engine, no Qwen4-35B, no llama.cpp benchmark.
- `max|dy|` values depend on random inputs (order of magnitude only).
- `qwen_sim` (frontiers) still fails its own `max|logit_dy| > 1e-5` threshold in
  both runs despite 16/16 token match; FMA non-associativity, not a bug per se.

## 5. Missing originals (from `external/README.md`)

| Artifact | Status |
|---|---|
| A1/A4 trained SwiGLU + LUT-ALU | original unavailable; reimplementation only |
| BW-aware Unified-4K | original unavailable; reimplementation only |
| A3 long-context 32K | full source unavailable |
| Original CLI `/tmp/xeno.c` | superseded by `cli/xeno_cli.c` |

## 6. Recommended public repository map

### P0 - now

1. **`xeno`** - core engine + CLI + docs + tests + the asm decoder.
2. **`xeno-video`** - the screen-video codec (verified here: 150 frames, 0 diffs).

### P1 - high research value, actionable soon

3. **`xeno-gpu`** - all CUDA/Triton/WGSL kernels from v3.0 plus the WebGPU
   shaders. Blocked on a GPU for verification, but the notebook is the only
   place the kernels exist today; publishing them as source would make the v3
   claims reviewable.
4. **`xeno-unified4k`** - the router (external today, CLI wiring is issue #12).
   It is the algorithm behind the best mixed-tensor ratios (61.82-64.90%).
5. **`xeno-kv`** - Hölder pruning, RoPE-KV compression, KV semantic eviction,
   lazy-safetensors. All the KV-cache pieces in one library.

### P2 - research prototypes

6. **`xeno-selfspec`** - self-speculative decoding (external; 0.48-0.49x on CPU,
   needs a trained model).
7. **`xeno-moe`** - ZeroCopy-MoE routing (external source).
8. **`xeno-llamacpp`** - `GGML_TYPE_XENO_Q6/Q8` integration (not started).
9. **`xeno-db`** - `libxenodb` + pushdown (implemented; Linux-only tests).
10. **`xeno-prototypes`** - the 10 feature-split prototypes, each already
    documented and runnable (9 of 10 verified here). Could also be merged into
    `xeno-experiments`.

### P3 - niche or blocked

11. **`xeno-dna`** - DNA storage/exec/heal (`trinity`).
12. **`xeno-quantum`** - sparse state-vector simulator (`apotheosis`).
13. **`xeno-zcomp`** - Linux kernel zram compressor (paper only, needs kernel work).
14. **`xeno-bench`** - real-corpus benchmarks (Qwen, safetensors, glTF, screen
    video) and the PPL test that was never run.

### Do not split

- Small entropy primitives (range coder, tANS, ARC-2099, Fractal-L1,
  BiDir-CRC16): they belong in `xeno` as modules, not as repos.
- One-shot demos (quantum, HFT, DNA): keep them in `xeno-experiments`.

## 7. What is honestly not proven

- Unified-4K, self-speculative, ZeroCopy-MoE, Coprime-Cipher, TimeTravel and
  Lazy-Safetensors are **external sources**: not built here, no correctness
  claim from this repo. Any public repo must repeat that caveat.
- Everything GPU is a notebook result. Without GPU source in a repo, the v3
  numbers cannot be reviewed or reproduced.
- The 17.9 tok/s gap is unexplained. Do not publish a "speedup" claim for eager
  inference until it is.
