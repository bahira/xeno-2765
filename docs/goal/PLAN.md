# GOAL plan and ledger

Objective: resume - advance every issue and milestone that can be done without
a GPU or admin rights, with measured evidence, and close what is provably done.

## Milestones

| # | milestone | done criterion | status |
|---|---|---|---|
| M1 | close #18 (userfaultfd) | Linux run bit-exact, evidence posted | DONE (comment 7524384120, issue closed) |
| M2 | #16 rotation-form predictor | rotation predictor measured + lossless skip guarantee | DONE (55.23% vs 56.28%, bit-exact; 99.2% pruning not reproduced) |
| M3 | #27 block-context int8 | measured ratio on real int8 KV planes | DONE (dim 38.6% vs 69.8% on structured layer; loses on uniform layers) |
| M4 | #29 HF upload | 33/33 shards on the Hub | BLOCKED (external upload, 20/33, PID 20132 running) |
| M5 | #25 XENO kernel in llama.cpp | XENO int8 kernel wired + t/s | PARTIAL (baseline t/s done; wiring needs internals) |
| M6 | #11 / #10 | - | BLOCKED (no GPU / no admin) |
| M7 | #13 self-speculative | trained Transformer + end-to-end speedup | BLOCKED (CPU prototype 0.48x; needs GPU) |

## Swarming

Not usable here: subagent sessions end with "incomplete request body". Work is
done directly and documented under docs/goal/.

## Verification

- #18: ALL PASS bit-exact, 0 mismatches (WSL Alpine).
- #16: AR(2) 56.28% reproduced; rotation 55.23%, both memcmp OK.
- #27: shipped tANS10, per-context tables; all roundtrips OK after padding to 8.
- #25: llama.cpp pp512 21.50 t/s, tg128 7.81 t/s (Qwen2.5-0.5B Q4_K_M).

## Residual risk

- HF upload still 20/33; assembled model untested until it completes.
- Timing ratios move 1.3-2x with load; only deterministic numbers are stated as facts.
- Cross-finding: xeno_tans10_comp drops the tail (N%8) - a latent bug for callers that do not pad.
