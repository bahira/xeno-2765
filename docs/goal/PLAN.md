# GOAL plan and ledger

Objective: commit/push all good work, resume SPEAR x XENO, finish the HF
upload, publish the monograph.

## Milestones

| # | milestone | done criterion | status |
|---|---|---|---|
| M1 | commit + push good work | clean commits on origin/main | DONE (1d7c678, 9df9dca) |
| M2 | SPEAR x XENO kernels | measured SiLU / Paeth / KV-evict numbers in RESULTS_SPEAR_KERNELS.md | DONE (668c3d5, 1d7c678) |
| M3 | publish monograph | monographie.html served and linked from index.html | DONE (0b8f5a6) |
| M4 | finish HF upload | 33/33 shards on the Hub | IN PROGRESS (20/33; PID 20132 running) |
| M5 | track on GitHub | issues updated | DONE (#16, #25, #29 comments; #30 created) |

## Verification

- Paeth: bijection 200000/200000, residual mean 0.451 max 0.984, speed ~25-62x (load-dependent).
- SiLU LLM: prefill 3.68x / gen 1.70x (fast), top-1 0.612; pw16 top-1 0.971.
- KV evict: spear 46.26% vs H2O 44.57% (8x), 59.67% vs 56.91% (4x).
- userfaultfd: ALL PASS bit-exact, 0 mismatches seq+rand (WSL Alpine).
- llama.cpp: pp512 21.50 t/s, tg128 7.81 t/s (Qwen2.5-0.5B Q4_K_M, 2 threads).

## Residual risk

- HF upload: only 20/33 shards; the last 13 depend on the external process. No
  test of the assembled model until it finishes.
- Timing ratios (Paeth, SiLU) move 1.3-2x with machine load; only deterministic
  quantities are quoted as facts.
- #25: XENO int8 kernel not yet wired into llama.cpp; only the baseline t/s is measured.
