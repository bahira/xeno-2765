# Exact softmax via Dinkelbach + dual bounds — measured results (issue #21)

Prototype: `benchmarks/xeno_softmax_dinkelbach.c` (standalone C, same style as the
dual-bounds prototype `benchmarks/xeno_dual_bounds.c` from commit `d528df7`).
Built with `gcc -O3` on this 2-core Windows machine (i7-7660U, no GPU).

Question (TOP10 aspect 1, item 8): **can `Z = sum_t exp(beta*<Q,K_t>)` be computed
without materializing the distribution?** Acceptance (NEXT_STEPS_PLAN B2): exactness
proof or measured bound + timing band.

## Method

Keys are chunked (CHUNK=256). Each chunk carries an AABB (`mn`/`mx`) and a
centroid + radius ball, built once in fp64. Two certified score upper bounds per
chunk (dual bound = min of two valid UBs, computed in fp64):

- `box_ub  = sum_i max(Q_i*mx_i, Q_i*mn_i)`  (vertex max of a linear fn over the AABB)
- `ball_ub = <Q,cen> + ||Q||*rad`             (Cauchy–Schwarz)

A chunk with `UB < threshold` cannot hold a score above the threshold.

1. **m\* = max_t <Q,K_t>** via a bounded chunked search: the running best is seeded
   from a strided sample of keys, then a chunk is opened iff `UB >= best - margin`.
   Exact by the bound argument (fp64 scores).
2. **Dinkelbach-style parametric iteration** on the normalization constant. Let
   `Zs = Z * exp(-beta*m*)` (the m*-shifted partition sum) and `gamma` an estimate of
   `ln Zs`. Window threshold: `score_cut = m* + (gamma - Delta)/beta`. Accumulate `Zs`
   over chunks with `UB >= score_cut - margin`, and per term only when
   `beta*(s - m*) >= -Delta - SLACK`. Every term NOT accumulated has `s < score_cut`,
   so it contributes `< exp(gamma - Delta)` to `Zs`. Hence the **certified sandwich**
   (exact mode, fp64 scores on both paths):

   ```
   ln Zs  in  [ ln Zs_k ,  ln( Zs_k + N_dropped * exp(gamma - Delta) ) ]
   ```

   Update: `gamma <- max(gamma, ln Zs_k)` (monotone; `gamma <= ln Zs_true` always).
   It converges to the self-consistent window — the fixed point of the parametric
   linearization — in 1–2 iterations. This is the Dinkelbach step: each iteration is
   a bounded search + a windowed accumulation, never a full materialization.
3. **Reference**: naive fp64 softmax, full materialization (every score cached, then
   max-shift, exp, sum). Both paths use fp64 scores, so the measured error is purely
   truncation and the certified bound is the only error source.

Evidence protocol: deterministic quantities are primary (sandwich containment,
measured error vs certified width, m\* exactness, chunk/vector counts). Timings are
quoted as bands — they swing 1.3–2x with machine state (the HF upload may be live).

## Results, N = 100 000, D = 64, Delta = 28

| dataset | beta | chunks opened / 391 | vectors eval / 100k | iters | measured err | certified width | speed vs naive |
|---|---:|---:|---:|---:|---:|---:|---:|
| isotropic | 1 | 782 (all, x2 win passes) | 200 000 | 1 | 0.0 | 0.0 | 1.91x slower |
| clustered-0.15 | 100 | 513 | 131 328 | 2 | 3.4e-08 | 6.9e-08 | 1.11x slower |
| clustered-tight | 100 | 169 | 43 264 | 2 | 2.0e-09 | 4.0e-09 | **0.41x (2.4x faster)** |

Exactness checks (all datasets): certified sandwich contains the fp64 reference —
PASS; measured |err| <= certified width — PASS; m\* bit-identical to the fp64
reference argmax score — PASS. (Asserted in the binary; a FAIL aborts.)

`ln Z` reference vs sandwich, clustered-tight: `[101.992074104, 101.992074108]`
vs reference `101.992074104` — width 4.0e-09 nats.

## Results, N = 1 000 000 (the issue's headline scale)

| dataset | beta | chunks opened / 3907 | vectors eval / 1M | iters | measured err | certified width | speed vs naive |
|---|---:|---:|---:|---:|---:|---:|---:|
| isotropic | 1 | 7814 (all, x2 win passes) | 2 000 000 | 1 | 0.0 | 0.0 | 1.53x slower |
| clustered-0.15 | 100 | 2972 | 760 832 | 2 | 3.4e-07 | 6.9e-07 | 2.55x slower |
| clustered-tight | 100 | **264 (6.8%)** | **67 584 (6.8%)** | 2 | 3.7e-09 | 7.3e-09 | **0.11x (9.1x faster)** |

Exactness checks: all PASS (sandwich contains reference, measured <= certified,
m\* bit-identical). `ln Z` reference vs sandwich, clustered-tight:
`[103.695750685, 103.695750692]` vs reference `103.695750685` — width 7.3e-09 nats.

The tight-cluster pruning **improves with scale**: 2.4x faster at 100k → **9.1x
faster at 1M**, opening only 6.8% of chunks. This is exactly the issue's premise
("XPv4 page bounds already open 1 chunk out of 524,288 on needles"): the more
chunks there are, the more a tight bound skips. Loose-bound data degrades with
scale instead (clustered-0.15: 1.11x at 100k → 2.55x at 1M, as the window is forced
to open a growing fraction of a much larger chunk set).

## Findings

1. **Exactness is the solid result.** The certified sandwich contains the fp64
   reference on every dataset, and the measured error never exceeds the certified
   width. The bound is `N_dropped * exp(gamma - Delta)` nats on `ln Zs`; for
   Delta=28 and N_dropped ~ 1e5 that is ~7e-8 nats, i.e. exact softmax to ~7
   significant digits without materializing the distribution. This closes the
   issue's "error bound in exact mode".

2. **The Dinkelbach iteration is real but cheap.** It converges in 1–2 steps. With a
   large Delta (28) and clustered data the gamma=0 window is already nearly
   self-consistent (Zs ~ 1, only the max term matters), so the refinement barely
   moves the threshold. The iteration is not the bottleneck; it is a 1–2 step fixed
   point, exactly as the fractional-programming analogy predicts.

3. **Speed is bound-tightness-limited, and that is the honest negative.**
   - *Isotropic*: score spread (~1.2 nats at beta=1) is far below Delta=28, so the
     thermal window covers everything — no pruning is possible. 1.5–1.9x slower
     (bound overhead + two window passes). Pure negative.
   - *clustered-0.15*: the float ball UB (`<Q,cen> + rad`, rad ~ 0.6–1.4) is loose at
     D=64 — needle dilution. The window opens 55–76% of chunks, so accumulation is
     only mildly pruned and the search + bound overhead dominate. 1.1x slower at
     100k, 2.55x at 1M (loose-bound pruning degrades as the chunk set grows).
   - *clustered-tight* (perturbation 0.05 → rad ~ 0.3): the ball UB tightens, and the
     method wins by a margin that **grows with scale**: **0.41x naive (2.4x faster)
     at 100k, 0.11x (9.1x faster) at 1M**, opening only 6.8% of chunks at 1M with the
     certified bound still holding (width 7.3e-09 nats).

   The lever is the bound, not the iteration. Float AABB/ball dual bounds are too
   loose at D=64 to prune hard on diffuse data. The production kernel
   (`core/xeno_xpv4.h`) uses quantized int8 bounds and opens 1 chunk in 524 288 on
   needles — that is where the retrieval speedup (and, by the same bounds, the
   softmax speedup) actually lives.

4. **What would close the speed gap on diffuse data:** quantized bounds (int8, as in
   the production kernel), or data with tighter intrinsic structure (real KV with
   clustered keys). The exactness machinery is bound-agnostic — it certifies whatever
   UB you feed it.

## Reproduce

```
gcc -O3 -o benchmarks/xeno_softmax_dinkelbach.exe benchmarks/xeno_softmax_dinkelbach.c -lm
benchmarks/xeno_softmax_dinkelbach.exe 100000          # N=100k, all three datasets
benchmarks/xeno_softmax_dinkelbach.exe 1000000         # N=1M headline
benchmarks/xeno_softmax_dinkelbach.exe 100000 debug    # UB distribution probe
```

Deterministic outputs (sandwich, error, m\*, chunk/vector counts) are reproducible
bit-for-bit (srand(42)). Timings are bands only.

## Caveats

- Timings swing with machine state; the HF upload (if live) skews them. Ratios are
  more stable than absolute ms but still a band, not a point.
- Both paths use fp64 scores. A production fp32/AVX2 kernel would be ~2x faster on
  both sides and would add a `beta * eps_fp32` score-error term on top of the
  truncation bound (not measured here).
- The certified bound covers truncation only. It is valid for any UB you supply;
  tightness of the bound (hence pruning) depends on the data and the UB quality.