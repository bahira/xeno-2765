# GOAL results: chaining the papers (2026-12-11)

Every number below comes from a run on this machine (Haswell AVX2 CPU, no GPU, NumPy 2.2.6).
Reproduce with the listed commands. Nothing here is copied from a paper's table.

## M2 -- XENO-SCHRÖDINGER-FLOW (exact empirical denoiser + N_eff)
`scripts/xeno_schrodinger_flow.py` -- NumPy port, N = 2^16 points, 4096 chunks of 16,
16-mode toroidal manifold, isometric `UB_ball,L2` bound, e^-28 cutoff, FP64 brute-force oracle.

D = 16:
| sigma | N_eff | brute N_eff | chunks opened | max D* err | lnZ err | S err |
|---|---|---|---|---|---|---|
| 0.250 | 10511.19 | 10511.19 | 100.00% | 5.0e-16 | 0 | 1.8e-15 |
| 0.120 | 610.47 | 610.47 | 37.67% | 6.7e-16 | 0 | 1.8e-15 |
| 0.060 | 6.54 | 6.54 | 21.44% | 2.7e-15 | 0 | 8.0e-15 |
| 0.035 | 2.50 | 2.50 | 17.55% | 3.3e-16 | 0 | 3.2e-14 |
| 0.025 | 1.49 | 1.49 | 15.82% | 6.9e-18 | 0 | 2.2e-15 |

D = 64:
| sigma | N_eff | brute N_eff | chunks opened | max D* err |
|---|---|---|---|---|
| 0.250 | 4365.45 | 4365.45 | 90.09% | 6.0e-15 |
| 0.120 | 3.13 | 3.13 | 47.41% | 1.1e-14 |
| 0.060 | 1.00 | 1.00 | 37.94% | 2.2e-16 |
| 0.025 | 1.00 | 1.00 | 37.65% | 8.7e-19 |

Verified: pruning is exact (errors at machine precision, lnZ bit-identical), and the
N_eff monotone collapse (10511 -> 1.49) reproduces the paper's qualitative curve.
Not reproduced: the paper's 0.061-1.68% open rates. In this NumPy port chunks open at
16-100%. Reasons, honestly: N is 16x smaller, chunks are 16 points with loose centroid
radii from a median split (not a full KD-quickselect), and the query is an off-manifold
Gaussian, not a point on the denoising trajectory. The algorithm is correct; the pruning
efficiency is a property of the tree tightness and the query, not of the bound.

## M3 -- XENO-MPPI (isometric advantage embedding + certified pruning)
`scripts/xeno_mppi_pendulum.py` -- N = 2^16 RK4 rollouts (H=10, dt=0.02), damped pendulum,
beta = 180, alpha = 0.05, e^-28 cutoff, 4096 chunks.

| state (theta, omega) | u pruned | u brute | abs err | chunks opened |
|---|---|---|---|---|
| (2.35, -1.80) | 0.59408 | 0.59408 | 5.7e-15 | 3.17% |
| (1.00, 0.50) | 0.13715 | 0.13715 | 9.2e-16 | 4.98% |
| (0.20, -0.30) | 0.07232 | 0.07232 | 8.9e-16 | 4.88% |
| (3.00, 1.00) | -1.18950 | -1.18950 | 8.9e-16 | 3.25% |

Closed loop from the paper's initial state (2.35, -1.8), 50 steps of 0.02 s:
theta 2.350 -> -1.665 rad, min abs(theta) = 0.0173 (it crosses zero), ~52 ms/step in Python.
Verified: the isometric embedding reproduces the brute-force Boltzmann mean to 1e-15 and
the certified bound only opens 3-5% of chunks. Not verified: "stabilized" -- with this
cost the swing crosses zero but does not settle; and 52 ms/step is ~100x the paper's
0.598 ms (C/OpenMP vs Python).

## M4 -- Fair re-eval of the Plato vocab variants
`scripts/plato_fair_variants.py` -- distilgpt2 + opt-125m (GPT-2 tokenizer, 50257 shared
tokens, d=768), 256 held-out queries, retrieval base always the RAW B embedding matrix.

| variant | dot top-1 | cosine top-1 |
|---|---|---|
| plain | 2.73% | **97.66%** |
| centered | 0.00% | 91.80% |
| l2-norm | 2.73% | 97.66% |
| whitened (Fisher) | 0.00% | 78.12% |
| PCA-256 | 0.00% | 0.00% |

Verified: no variant beats plain Procrustes on either metric. The earlier "0%" for
centered/whitened was a metric mismatch (dot product against an uncentered base); under a
consistent cosine metric they are 91.8% / 78.1%, i.e. worse than plain but not zero.
PCA-256 stays at 0% under both metrics: the rank-256 round trip destroys retrieval.
Caveat: dot-product retrieval is near zero for every variant because raw embedding norms
vary wildly; cosine is the meaningful metric for embeddings.

## What this chain establishes
- Two exact algorithms from the papers (Schrödinger-Flow, MPPI) were reimplemented and
  independently verified against brute force at machine precision, with measured pruning.
- The isometric bound's pruning efficiency is workload- and tree-dependent, and was not
  reproduced at the paper's scale in Python -- documented, not hidden.
- The Plato alignment variants do not beat plain Procrustes; the earlier zeros were a
  metric artifact.

## Reproduce
```
python scripts/xeno_schrodinger_flow.py
python scripts/xeno_mppi_pendulum.py
HF_HUB_OFFLINE=1 python scripts/plato_fair_variants.py
```
