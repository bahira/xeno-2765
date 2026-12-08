# GOAL plan and ledger

Objective: resume - advance every issue and milestone that can be done without
a GPU or admin rights, with measured evidence, and close what is provably done.

## Milestones

| # | milestone | done criterion | status |
|---|---|---|---|
| M1 | close #18 (userfaultfd) | Linux run bit-exact, evidence posted | DONE (comment 7524384120) |
| M2 | #16 rotation-form predictor | rotation predictor measured on real KV + lossless skip guarantee | IN PROGRESS |
| M3 | #27 block-context int8 | measured ratio on k_i8/v_i8 with block context | IN PROGRESS |
| M4 | #29 HF upload | 33/33 shards on the Hub | BLOCKED (external upload, 20/33) |
| M5 | #25 XENO kernel in llama.cpp | XENO int8 kernel wired + t/s | BLOCKED (needs llama.cpp internals; baseline t/s done) |
| M6 | #11 / #10 | - | BLOCKED (no GPU / no admin) |
| M7 | #13 self-speculative | trained Transformer + end-to-end speedup | BLOCKED (CPU prototype 0.48x; needs GPU) |

## Swarming

Not usable in this environment: the two subagent sessions (#25, #18) both ended
with "incomplete request body". Work is done directly and documented here.

## Verification

(updated per milestone as it completes)

## Residual risk

(updated per milestone)
