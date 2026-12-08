# SPEAR × XENO — measured results

Every number below comes from a run in this repository (or from the local
superspear ledger, cited as such). Nothing is extrapolated. Machine:
i7-7660U, 2C/4T, no VNNI, 15.9 GB RAM.

## 1. SiLU / SwiGLU activations (SPEAR closed forms in the hot path)

Kernels in `benchmarks/xeno_spear_act.c` (AVX2+FMA DLL), evaluated bare-op and
downstream in Qwen2.5-0.5B-Instruct fp32 by `benchmarks/bench_spear_pw_llm.py`
(full log: `benchmarks/RESULTS_SPEAR_ACT_RUN.log`).

| variant | closed form | bare-op ns/el | prefill × | gen × | top-1 | max rel logit err |
|---|---|---|---|---|---|---|
| exact F.silu | `x/(1+exp(-x))` | 10.99 | 1.00 | 1.00 | 1.000 | 0 |
| `silu_fast` | `1.016356·relu(x) − 0.15849` | **1.03** (10.7×) | **3.68×** | 1.70× | 0.612 | 4.05e-01 |
| `silu_pw8` | 9-knot hat basis on [−4,4] + linear tail | 3.44 | 3.19× | 1.69× | 0.913 | 1.62e-01 |
| `silu_pw16` | 17-knot hat basis on [−4,4] + linear tail | 10.67 | 2.78× | 1.09× | 0.971 | 5.30e-02 |

Baseline: prefill 23.817 s, generation 0.99 tok/s. The speedup is real; the
precision ordering is monotone in the number of knots, so the choice is a
speed/accuracy dial rather than a single winner. `silu_fast` is the fastest and
the least accurate; `silu_pw16` is nearly exact but barely faster than libm.

## 2. Paeth 3-shear integer RoPE rotation (0-FPU, bit-reversible)

`benchmarks/xeno_paeth_rope.c` — rotation decomposed into three unit-determinant
shears in Q16.16 (`a = round(2^16·tan(θ/2))`, `b = round(2^16·sin θ)`,
`s(k,w) = (k·w + 32768) >> 16`), with the angle folded into [−90°, 90°] by
negating the input (`R(θ+180°)·v = −R(θ)·v`).

| property | result |
|---|---|
| bijection on ℤ² | **200000 / 200000** pairs roundtrip exact (`memcmp == 0`), 0 failures |
| residual vs exact float rotation (|v|=1000 circle, N=100000) | mean 0.451, std 0.211, max 0.984 — sub-unit, i.e. the Q16.16 rounding floor |
| speed vs float rotation (precomputed cos/sin, N=1e6) | **~25–62×** across runs (32.3× on the recorded run); the ratio moves with machine load, the integer path is 0-FPU and O(1) shears |

The speed ratio is timing-dependent on this 2-core machine and is quoted as a
range, not a point. The deterministic claims are the bijection and the sub-unit
residual.

## 3. superspear ledger verdicts (local registry, 90 kernels)

Read from `C:\Users\Yuri\Documents\superspear\ledger\`, not re-run here:

- `rope_rot`: the `.fast` slot is `(x·cos θ − y·sin θ)` — identical to the
  precise formula, so **no gain** from SPEAR on this path (the Paeth integer
  kernel above is the actual win for RoPE).
- `fast_exp_alu`: measured **0.92×** — slower than libm on this harness; not
  adopted.
- `temperature_softmax`: fast `0.556217·(da/(t+|da|)) + 0.499371`, formula cost
  **8 vs 30**.
- `erf_prob`: fast `1.641225·(x/(1.276786+|x|))`, metric 0.

## 4. SPEAR KV-eviction policy on real Qwen KV

`real-kv-validation/bench_spear_kv_evict.py` (log: `RESULTS_SPEAR_KV_EVICT.log`),
on real Qwen2.5-0.5B GQA KV tensors (layers 0/12/23), prefix 1024, future-window
scoring with strictly causal, zero-leakage features. Retained attention mass:

| keep budget | spear (4.5·S+A+R) | H2O | StreamingLLM | random | oracle |
|---|---|---|---|---|---|
| 128 (12.5%, 8×) | **46.26%** | 44.57% | 37.83% | 8.87% | 57.02% |
| 256 (25.0%, 4×) | **59.67%** | 56.91% | 47.02% | 19.42% | 72.38% |

Mean over the 3 layers: spear beats H2O by +1.69 pts (8×) and +2.77 pts (4×),
and StreamingLLM by ~8–13 pts. The gain over H2O is real but modest; the oracle
gap (10–13 pts) shows headroom remains.

## 5. Honest limits

- No SPEAR closed form helps int8 GEMV (memory-bound, exact integer dot) or
  tANS decode (table lookups): those remain as they are.
- The Paeth rotation is exact as a bijection but only approximates the real
  rotation to the Q16.16 rounding floor (~1 unit at |v|≈10³); it is not a
  drop-in for exact-angle trigonometry.
- On 2 cores the LLM speedups shrink versus more cores; only the ratios and the
  bit-exactness claims transfer cleanly.
- Timings on this machine vary 1.3–2× with load; only medians within one window
  and deterministic quantities (bijection, residual, top-1) are reliable.
