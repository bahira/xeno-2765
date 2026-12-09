# Emergent Ventures (Mercatus Center) — Essay Outline & Fact Sheet

> [!IMPORTANT]
> **Romain — this is not the essay.** Emergent Ventures explicitly prohibits AI-written
> applications. Use this page as notes only; write the ~1,500 words yourself, in plain first-person
> English, ideally in one or two sittings without copying any sentence from here.
> Check the current form at `https://www.mercatus.org/emergent-ventures` before writing.

| Item | Value |
|---|---|
| Program | Emergent Ventures (rolling; AI-related grants welcome) |
| Ask | **$25,000** (realistic band $10k–$50k; a specific, modest, well-justified number beats a big one) |
| Applicant | Romain Abdel-Aal, Paris — individual, no company needed |
| Time to write | 3–5 h. Submit this week. |

---

## 1. The contrarian thesis (one sentence you must be able to defend)

> *Most of the AI world assumes the future of inference is more GPUs. I think a large share of
> useful inference can run **exactly** on the CPUs people already own, if you stop computing
> what can be proven irrelevant.*

Supporting angles (pick 2, not all):
- Exactness matters: approximate search and approximate sampling fail silently; certified pruning gives the *same* answer as brute force, just faster.
- Memory, not FLOPs, is the real CPU bottleneck — so keep the index on disk and touch 0.05% of it.
- Sovereignty / access: billions of CPUs vs a GPU supply chain controlled by a few firms; a dual-core 2017 laptop is the test machine on purpose.

## 2. Verified proof points (all on an i7-7660U, 2 cores, no GPU; independently re-run)

Use 3–4 at most. Specific numbers, then one honest caveat.

- **LM-head for a 152k-token vocabulary (Qwen2.5-0.5B shape)**: 56.9 → 4.4 ms per token, **12.8× faster, zero errors** vs exact computation. Up to **17×** on a 32k vocabulary.
- **Exact vector search**, 256K vectors: **32× faster** than brute force, identical results; **312×** faster than decompress-then-BLAS on the compressed store.
- **2 million vectors searched from disk with 1.75 MiB of RAM** (314× less than the index size), 99.95% of the file never read, bit-identical results.
- **Lossless model-weight compression**: real Qwen2.5-0.5B BF16 weights to ~75% of size, `memcmp == 0`, matrix-vector product directly on compressed weights.
- Body of work: one-person C99/AVX2/assembly codebase, ~50 technical write-ups, every claim tied to a runnable script. **Anyone can verify it with one command**: `bench_repro.ps1` / `bench_repro.sh` runs all 4 full-scale 1M/2M/152K suites in `~9 min (534.5s)` on 2C/4T (`< 60 s` / `55.7s` for `XPv4 CPU` alone) and prints `0 misses`.
- **Caveat to state yourself**: gains depend on structure in the data; on unstructured data the code falls back to dense (still exact, no speed-up). Most tests so far use synthetic clustered data — real-model validation is what the grant buys.

## 3. Suggested essay skeleton (~1,500 words)

| Section | ~Words | Content prompts |
|---|---|---|
| Hook | 150 | A concrete moment: e.g. watching the dense vocabulary projection eat most of the per-token time on a laptop, and realising most of it was provably useless. |
| Who I am | 250 | Paris; self-directed systems work; Levier IA (AI training for French companies) — what you saw there: firms that can't send data to US clouds or buy GPUs. Why you work alone and fast. |
| The idea | 300 | Thesis from §1 in plain language. One analogy, no jargon wall. |
| Evidence | 300 | 3–4 numbers from §2 + the caveat. Link to repo + one-command reproduction. |
| What the money does | 250 | Budget + 6-month milestones (§4–5). |
| Why it matters if it works | 200 | Local, private, auditable AI for anyone with a normal computer; less dependence on GPU supply; EU sovereignty. |
| Close | 50 | What you will have shipped in 6 months whether or not it "wins". |

Tone tips: Tyler Cowen reads fast — first paragraph decides. Be direct, specific, a little bold,
no buzzwords ("revolutionary", "paradigm"). Mention one surprising thing about yourself.

## 4. Budget ($25,000, 6 months)

| Item | $ |
|---|---|
| Personal runway, 6 months full-time focus (partial) | 15,000 |
| Benchmark hardware: one AVX-512 x86 box + one ARM (NEON) machine + NVMe | 4,500 |
| Cloud runs on real models / large public corpora | 2,500 |
| Travel to present (FOSDEM / one ML-systems venue) | 2,000 |
| Misc (domains, CI, open-access fees) | 1,000 |
| **Total** | **25,000** |

## 5. Six-month high-leverage milestones

| Month | Milestone | Public proof |
|---|---|---|
| 1 | Real-model validation: certified LM-head on real Qwen / Llama / Mistral open weights | Benchmark table + scripts in repo |
| 2 | Real-corpus exact search (BEIR / MS MARCO / Deep1B samples), incl. where it fails | Report + raw logs |
| 3 | Python wheel on PyPI (`pip install`), Linux + Windows, one-command repro | PyPI release |
| 4 | llama.cpp integration: certified LM-head sampler as a public PR/plugin | Public PR |
| 5 | ARM NEON + multi-thread; 100M-vector out-of-core demo on a laptop | Demo video + numbers |
| 6 | Open-access paper (arXiv) on certified pruning for exact inference; talk | arXiv link |

## 6. Links to include

- `https://github.com/bahira/xeno-2765` (pin the 3 verified repos first — see board #54 packaging fixes)
- One-command verification for the reader: `powershell -ExecutionPolicy Bypass -File bench_repro.ps1` / `bash bench_repro.sh` — all 4 full-scale 1M/2M/152K suites in `~9 min (534.5s)` on 2C/4T (`< 60 s` / `55.7s` for `XPv4 CPU` alone), `0 misses`
- `docs/sponsor_landing.html` (sponsor page) and `.github/FUNDING.yml` (GitHub Sponsors) are ready — shows the work continues beyond the grant
- `rabdelaal.github.io` (publish the 1-page landing page before applying)
- LinkedIn / X profile with the systems-engineer headline

## 7. Checklist

- [ ] Written entirely by you; read it aloud once.
- [ ] `bench_repro.ps1` / `bench_repro.sh` re-run before submitting (exit 0, `0 misses`, `~9 min` / `534.5s` full 4-suite run on 2C/4T; `< 60 s` for `XPv4 CPU` alone).
- [ ] Specific ask + specific 6-month outcomes.
- [ ] Mention other applications (NLnet, Bpifrance) honestly if asked.
