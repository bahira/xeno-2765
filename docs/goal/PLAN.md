# GOAL plan and ledger

Objective: resume - advance every issue and milestone that can be done without
a GPU or admin rights, with measured evidence, and close what is provably done.

## Milestones

| # | milestone | done criterion | status |
|---|---|---|---|
| M1 | close #18 (userfaultfd) | Linux run bit-exact, evidence posted | DONE (issue closed) |
| M2 | #16 rotation-form predictor | measured predictor + bit-exact skip guarantee | DONE (rotation 5.8x more exact zeros than AR(2) on repeated tokens; 99.2% pruning not reproduced - needs a bound-based criterion) |
| M3 | #27 block-context int8 | measured ratio on k_i8 AND v_i8 | DONE (k dim 38.6% vs 69.8% on structured layer; v flat always wins) |
| M4 | #31 tANS tail | demonstrated + tested fix | DONE (261/300 sizes lose data; wrappers 0/300, +0.79%) - not applied to core/xeno_core.h (parallel session) |
| M5 | #29 HF upload | 33/33 shards on the Hub | BLOCKED (external upload, 20/33, network-bound, PID 20132 running) |
| M6 | #25 XENO kernel in llama.cpp | XENO int8 kernel wired + t/s | PARTIAL (baseline t/s measured 21.50/7.81; wiring needs llama.cpp internals) |
| M7 | #11 / #10 | - | BLOCKED (no GPU / no admin) |
| M8 | #13 self-speculative | trained Transformer + end-to-end speedup | BLOCKED (CPU prototype 0.48x; needs GPU) |

## Swarming

Not usable here: subagent sessions end with "incomplete request body". Work is
done directly and documented under docs/goal/.

## Verification

- #18: ALL PASS bit-exact, 0 mismatches (WSL Alpine).
- #16: AR(2) 56.28% reproduced; rotation 55.23%; zeros 5.54% vs 0.96% on repeated tokens; pages skipped 0/2048 everywhere.
- #27: all roundtrips OK (after padding to 8); k dim 38.59% vs flat 69.76% on layer 0; v flat wins on all layers.
- #31: shipped 261/300 fail, wrappers 0/300.
- #25: llama.cpp pp512 21.50 t/s, tg128 7.81 t/s (Qwen2.5-0.5B Q4_K_M).

## Residual risk

- HF upload still 20/33; assembled model untested until it completes.
- Timing ratios move 1.3-2x with load; only deterministic numbers are stated as facts.
- #31 fix is tested but not applied (core/xeno_core.h held by a parallel session).
- The 99.2% pruning claim of #16 remains unreproduced.
