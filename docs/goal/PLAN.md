# GOAL plan: chain the papers until something verifiable comes out

## Objective (restated)
Mine `papers/` for techniques that can actually be implemented and measured on this
machine (AVX2 Haswell CPU, no GPU, 4-16 GB RAM), implement them, verify them against a
brute-force oracle, and document honestly what holds and what does not. Never stop at
"nothing works": record the negative, move to the next paper.

## Milestones
| # | Milestone | Done criterion | Type |
|---|-----------|----------------|------|
| M1 | Inventory `papers/` and rank testable ideas | shortlist written here with the exact algorithm each paper specifies | quick win |
| M2 | XENO-SCHRÖDINGER-FLOW: exact empirical Tweedie denoiser + ln Z + S + N_eff with isometric pruning on a synthetic toroidal manifold | pruned result matches FP64 brute force to <1e-6; chunk-open rate measured; N_eff collapse curve reproduced | core |
| M3 | XENO-MPPI: isometric advantage embedding + certified BVH pruning on a damped pendulum | pruned control matches brute-force weighted mean; closed-loop stabilization measured; open-rate measured | core |
| M4 | Re-evaluate the earlier 0% Plato variants fairly (centered retrieval DB) | table of plain/l2/centered/whitened with a consistent metric | quick win |
| M5 | Write `docs/goal/RESULTS.md` + commit | every number comes from a run recorded in the doc | final |

## Paper inventory (M1)
- `papers/XENO-MPPI.md` -> testable: isometric advantage embedding (append sqrt(2a(dJ+c)) coordinate, query [x,0]) makes the kernel a plain Euclidean squared distance; exact BVH pruning with UB_ball,L2. Fully CPU-testable in numpy.
- `papers/XENO-SCHRÖDINGER-FLOW.md` -> testable: exact empirical denoiser D*, ln Z, Shannon entropy S, N_eff = e^S, with the same isometric bound. Fully CPU-testable in numpy against brute force.
- `papers/XPv4.md` -> Plato's Key variants (already partly tested; M4 finishes the fair comparison).
- `papers/XENO_SPEAR_v6.md` -> kernel benchmarks; the C kernels already exist in `core/`, re-running them here duplicates prior work -> note, don't redo.
- `papers/XENO_UNIFIED_THEORY_CODEX.md`, `XENO_PAPER_CODEX_v2/v3.md`, `XENOTRUEPAPER.md` -> theory/consolidation, not new experiments.

## Rule for this run
Every experiment computes the pruned answer AND the brute-force answer, and the doc
reports the max error. A speed/pruning claim is only written down if it comes with the
measured open rate of that exact run.
