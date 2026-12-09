# NLnet — Open Internet Stack (Restack / CodeSupply) · Technical & Milestone Brief

> [!IMPORTANT]
> **Romain — read this first.** NLnet applies a strict generative-AI policy to proposals.
> This document is a **fact sheet and skeleton only**. Write the submitted text yourself, in your
> own voice, from scratch. Use the numbers and the structure; do not paste the prose.
> Re-check the current policy wording, form fields and call (Restack vs CodeSupply) on
> `https://nlnet.nl/apply/` before submitting.

| Item | Value |
|---|---|
| Fund | NLnet Open Internet Stack (OIS) — calls **Restack** (`nlnet.nl/restack/`) / **CodeSupply** (`nlnet.nl/codesupply/`) |
| Deadline | **Jan 3, 2027, 12:00 CET** (cycle: 3rd of every odd month) |
| Ask | **€45,000** (stay inside €40k–€50k; first grants are €5k–€50k) |
| Applicant | Romain Abdel-Aal, Paris, France — natural person (or SASU if already registered) |
| Licence | Existing code is **MIT** (`LICENSE`, © 2026 Romain Abdel-Aal). All funded output stays OSI-approved (MIT, or Apache-2.0 for patent grant) |
| Repo | `https://github.com/bahira/xeno-2765` (+ pinned `XPv4` / `xeno_py`, `Vocabulary Horizon`) |
| Reviewer verification | One command reproduces all 4 full-scale 1M/2M/152K suites in `~9 min (534.5s)` on 2C/4T (`< 60 s` / `55.7s` for `XPv4 CPU` alone) with `0 misses`: `powershell -ExecutionPolicy Bypass -File bench_repro.ps1` (Windows) / `bash bench_repro.sh` (Linux/macOS) |
| Ready assets | `docs/sponsor_landing.html` (sponsor/landing page), `.github/FUNDING.yml` (GitHub Sponsors) |

**Which call?** Restack fits better if the story is "a new, reusable, sovereign building block of the
local AI/search stack". CodeSupply fits better if the story is "hardening, packaging and
supply-chain readiness of an existing library". Recommendation: **Restack**, with packaging and
reproducible builds as explicit milestones (they also matter for CodeSupply reviewers).

---

## 1. Problem statement (points to cover in your own words)

- Running language models and semantic search today mostly assumes **GPUs plus a cloud provider**.
  That puts personal/organisational data in third-party clouds and ties European users to a
  small set of non-EU vendors and a constrained hardware supply chain.
- Commodity x86 CPUs (laptops, old servers, SecNumCloud CPU nodes) are everywhere, but the usual
  CPU tooling is either **approximate** (ANN indexes such as HNSW that silently miss results, lossy
  quantisation) or **RAM-hungry** (whole index/vocabulary held in memory).
- Two concrete bottlenecks on CPUs:
  1. **Retrieval**: exact nearest-neighbour search is slow; approximate search loses recall without telling you; indexes need a lot of RAM.
  2. **LM-head / vocabulary projection**: for 150k-token vocabularies (Qwen2.5 class), the final `V × D` matrix–vector product dominates per-token cost on small models.
- Goal: a **small, dependency-free C99/AVX2 library** that gives *exact* (certified, zero-miss)
  answers faster than brute force, on a dual-core laptop, without a GPU and without a network.

## 2. Technical architecture

```mermaid
flowchart LR
  A["Application / Python (xeno_py)"] --> B["C ABI: xeno_xpv4.dll / .so"]
  B --> C["XPv4 exact search: Top-K IP / L2, softmax, Dinkelbach, active masks"]
  B --> D["Vocabulary Horizon: certified INT8 LM-head (argmax, top-k, Gumbel-max sampling)"]
  C --> E["Out-of-core Super-Pages: mmap / MapViewOfFile, RAM header only"]
  D --> F["AVX2 INT8 GEMV + outward-rounded bounds"]
```

| Component | File(s) | What it does |
|---|---|---|
| **XPv4** | `core/xeno_xpv4.h` | Hierarchical exact search. Per-page bounds (ball/box) prune pages that provably cannot enter the Top-K; survivors are scored exactly. Result = identical to brute force. |
| **Out-of-core XPv4** | `core/xeno_xpv4_mmap.h` | Index on disk, mapped with `mmap` / `MapViewOfFile`; only a small header lives in RAM; untouched Super-Pages are never paged in. |
| **Vocabulary Horizon** | `core/xeno_vocab_horizon.h` | Same certified-bound idea applied to the LM-head: exact argmax / Top-16 / Top-50 and an exact top-down Gumbel-max sampler, with **adaptive fallback to dense** when data is not clusterable. |
| **Native ABI + Python** | `core/xeno_xpv4_dll.c`, `xeno_py/xeno_py/xpv4.py`, `vectordb.py` | C DLL, ctypes binding, `VectorDB` class (backward-compatible). |

Safety properties already enforced: compiled with `-Werror` (0 warnings), `-ffp-contract=off`,
bounds **rounded outward** so floating-point error can never cause a wrong prune.

## 3. Verified prior results (this is work already done — NLnet funds the *next* work)

All on one Intel i7-7660U (2 cores / 4 threads, AVX2+FMA3+BMI2), GCC 15.2 MinGW, no GPU.
Independently re-run by a separate verifier (board #48). **Reviewers can check this themselves:**
`bench_repro.ps1` / `bench_repro.sh` at the repo root builds and runs all 4 full-scale 1M/2M/152K suites in `~9 min (534.5s)` on 2C/4T (`< 60 s` / `55.7s` for `XPv4 CPU` alone) and must end with `0 misses`. Put this command in the proposal. Data sets are **synthetic clustered**
plus **flat negative controls**; say so explicitly.

| Benchmark | Baseline | XENO | Speed-up | Exactness |
|---|---|---|---|---|
| LM-head, Qwen2.5-0.5B shape `V=151,936 × D=896` — certified argmax | dense 56.94 ms/tok | 4.44 ms/tok | **12.83×** | 0 misses |
| same — Top-50 / sampling `T=0.7` | 56.94 ms/tok | 13.38 / 11.38 ms/tok | 4.26× / 5.01× | 0 misses (0/4 oracle) |
| LM-head `V=32,768 × D=896` — argmax / Top-50 | 7.65 ms/tok | 0.65 / 0.45 ms/tok | **11.77× / 17.00×** | 0 misses |
| Flat (non-clusterable) controls 32K / 152K | — | fallback engaged 10/10, 8/8 | ~1× (by design) | 0 misses |
| Out-of-core 2M vectors (549.8 MiB on disk) | — | **1.75 MiB RAM header (314× less)**, Top-8 L2 warm 10.46 ms | — | bit-exact vs in-RAM, 99.95% pages untouched |
| Out-of-core 1M vectors (274.9 MiB) | — | 0.88 MiB RAM, open 1.14 ms, Top-8 IP warm 4.16 ms | — | 11/11 parity tests |
| `xeno_py` 256K vectors, D=64, k=8 | 200.26 ms/q | 6.18 ms/q | **32.38×** | 0 misses |
| `xeno_py` 256K, compressed store vs decompress+BLAS | 1764.08 ms/q | 5.65 ms/q | **311.99×** | 0 misses |

Also existing: XENO-2765 lossless BF16 weight codec (**74.1–75.1%** of size on real Qwen2.5-0.5B,
bit-exact, AVX2 GEMV on compressed weights) and ~50 research write-ups in `papers/`.

**Honest caveats to state up front** (reviewers trust this): speed-ups depend on data being
clusterable (flat data → fallback to dense, no gain, still exact); 2-core laptop only so far;
real-embedding (e.g. sentence-transformer, real LM-head weights) runs are milestone M1.

## 4. Milestones (€45,000 total)

Rate basis to state in the form: **€60/h ≈ 750 h** over ~10 months (adjust to your real rate;
NLnet asks for an explanation of the budget). Every milestone has a public, checkable deliverable.

| # | Milestone | Deliverables (auditable) | € |
|---|---|---|---|
| **M1** | **Real-world validation** | Benchmarks on real data: real Qwen2.5 / Llama-class LM-head weights; real embedding corpora (e.g. BEIR / MS MARCO subsets, SIFT/GIST/Deep1B samples). Published scripts + raw logs; documented cases where pruning does **not** help. | **8,000** |
| **M2** | **Portable, hardened core** | Linux (`mmap`) + Windows parity, scalar fallback for non-AVX2 CPUs, ARM NEON port of hot kernels, multi-thread Top-K. Fuzzing (libFuzzer/AFL++) of file parsers, ASan/UBSan CI, documented file format spec for the on-disk index. | **12,000** |
| **M3** | **Stable C ABI + bindings + packaging** | Versioned C API (`xeno.h`), `pkg-config`/CMake, Python wheels (manylinux/Windows) on PyPI, reproducible builds, SBOM, signed releases. | **9,000** |
| **M4** | **Integration into the open local-AI stack** | Upstream-quality PR / plugin: (a) certified LM-head sampler for llama.cpp/ggml, (b) exact-search backend for one open-source RAG/search tool (e.g. a SQLite extension or an existing OSS vector store). Merge not guaranteed — deliverable is a public PR + maintained fork/plugin. | **10,000** |
| **M5** | **Documentation, paper & security review** | User + API docs, one open-access paper (arXiv, CC-BY) on certified pruning bounds, preparation for NLnet's free security/accessibility audit (NGI review partners), fixes from that audit. | **6,000** |
| | **Total** | | **45,000** |

## 5. Answers-to-form cheat sheet (bullet facts; write prose yourself)

- **Abstract**: zero-GPU, offline, exact local AI inference + retrieval library in C99/AVX2; certified pruning = same answers as brute force, 12.8× (LM-head) to 32× (search) faster on a 2-core laptop, 314× less RAM for on-disk indexes.
- **Relevant experience**: author of the XENO codebase (C99, AVX2, x86 asm, entropy coding); ~50 technical write-ups; Co-founder of Levier IA (Paris, AI training) — practical exposure to SMEs who cannot send data to US clouds.
- **Comparison with existing efforts**: FAISS/HNSW/ScaNN (approximate or flat-exact without certified pruning, high RAM); llama.cpp (dense LM-head); vector DBs keep graphs in RAM. Differentiator: *exactness guarantee + out-of-core + no dependencies*.
- **Technical challenges**: bound tightness on real (less clustered) embeddings; floating-point soundness of bounds; page-fault behaviour on cold disk; ARM port.
- **Ecosystem / users**: privacy-sensitive EU orgs, edge devices, offline laptops, OSS RAG tools, llama.cpp users; engagement via upstream PRs, PyPI, conference talk (FOSDEM).
- **Other funding**: mention planned Bpifrance i-Lab application (different scope: company creation / industrialisation) — no double funding of the same milestones.

## 6. FOSS & openness plan

- All funded code: MIT (current) — consider dual MIT/Apache-2.0 for patent clarity.
- Docs CC-BY-4.0; paper open-access; benchmarks + raw logs public.
- **Do not** put funded milestone code under a commercial-only licence. A later commercial offer (support, enterprise builds) must sit *on top of* the open core.

## 7. Pre-submission checklist

- [ ] Text written by you, in your own words (GenAI policy).
- [ ] Repo public at `https://github.com/bahira/xeno-2765`; `bench_repro.ps1` / `bench_repro.sh` re-run the day you submit (exit 0, `0 misses`).
- [ ] `docs/sponsor_landing.html` published and `.github/FUNDING.yml` active (shows sustainability beyond the grant).
- [ ] Budget in € with hourly rate and hours per milestone.
- [ ] Submitted before **Jan 3, 2027 12:00 CET** (aim for Dec 30).
