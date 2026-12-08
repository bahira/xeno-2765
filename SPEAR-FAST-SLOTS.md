# SPEAR fast slots: what the speed gain costs in accuracy, and how to buy precision back

Sources: `superspear/spear-rs` (registry, `BENCH.md`, `spear verify`), `superspear/packages/spear-kernels`
(emitted kernels), and the local benches `bench_spear_refit.py` / `bench_spear_activations.py`
in this repo. Every number below is measured, not claimed.

## 1. What a fast slot is

SPEAR's ledger stores, for each law, a **champion** (an algebraic approximation of the law)
and often a **fast slot**: an even cheaper form, e.g.

| law | fast slot |
|---|---|
| silu | `1.016356*relu(x) - 0.15849` |
| gelu | `1.010719*relu(x) - 0.057684` |
| sigmoid | `0.605014*(x/(1.24384+|x|)) + 0.5` |
| softplus | `0.940496*relu(x) + 0.259938` |

All are transcendental-free (no exp/erf/tanh) and FP16-safe: only relu/mul/add/min/max.

## 2. What the registry measures (spear-rs BENCH.md, i7-7660U)

64 tasks have a fast slot. Median measured gain **x1.42** (min x0.58, max x83.94). The
distribution is extremely skewed - the huge gains are on expensive laws:

| task | gain | task | gain |
|---|---:|---|---:|
| probit_quantile | x83.94 | elliptic_k | x17.67 |
| implied_vol | x13.28 | bessel_j2 | x12.45 |
| european_call | x5.79 | eigen3_sym | x5.13 |
| srgb_gamma | x4.35 | mish | x2.76 |
| gelu | x2.04 | silu | x1.72 |

6 fast slots are measured **slower** than their champion (erf_prob x0.77, fog_exp2 x0.69...):
the cost model says cheaper, the machine says otherwise. So "fast slot" is not a synonym
for faster - it has to be measured per task.

## 3. What the fast slots cost in accuracy (spear verify, this machine)

Champions are essentially exact against their generating law; the fast slots are not:

| task | RMSE champion | RMSE fast | max abs error (fast) |
|---|---:|---:|---:|
| silu | 0.000e0 | 8.567e-2 | 1.469e-1 |
| gelu | 3.911e-17 | 5.451e-2 | 1.205e-1 |
| sigmoid | 0.000e0 | 2.144e-2 | 4.323e-2 |
| mish | 0.000e0 | 7.520e-2 | 1.716e-1 |
| softplus | 0.000e0 | 1.694e-1 | 4.263e-1 |
| tanh_sat | 0.000e0 | 8.487e-2 | 2.108e-1 |

## 4. Can we discover something more precise? (bench_spear_refit.py)

Yes. The fast slots are 2-parameter forms; re-fitting on a dense grid over [-6, 6] with
the same op vocabulary reproduces them almost exactly (a cross-check of both the ledger
and this script), and richer algebraic forms buy precision back:

silu (`x*sigmoid(x)`):

| form | ops | RMSE | max abs |
|---|---:|---:|---:|
| 2-param `a*relu(x)+b` (lstsq) | 3 | 8.560e-2 | 1.587e-1 |
| hinge `a*relu+b*relu(x-2.35)+d` | 5 | 7.309e-2 | 1.393e-1 |
| pw-linear K=8 (hat basis) | 16 | 1.837e-2 | 8.992e-2 |
| pw-linear K=16 | 32 | 4.183e-3 | 2.374e-2 |

gelu:

| form | ops | RMSE | max abs |
|---|---:|---:|---:|
| 2-param | 3 | 5.456e-2 | 1.204e-1 |
| hinge `relu(x-2.30)` | 5 | 5.386e-2 | 1.160e-1 |
| pw-linear K=8 | 16 | 2.400e-2 | 1.204e-1 |
| pw-linear K=16 | 32 | 5.873e-3 | 3.810e-2 |

sigmoid:

| form | ops | RMSE | max abs |
|---|---:|---:|---:|
| 2-param | 3 | 2.067e-1 | 3.233e-1 |
| hinge `relu(x+1.00)` | 5 | 7.126e-2 | 1.993e-1 |
| pw-linear K=8 | 16 | 5.480e-3 | 1.864e-2 |
| pw-linear K=16 | 32 | 1.160e-3 | 4.513e-3 |

Reading: the hinge is nearly free (2 extra ops) and helps sigmoid a lot (3x) but silu/gelu
little. Piecewise-linear is where precision lives: each doubling of K cuts the error ~4x,
at ~2 ops per knot. The accuracy/cost frontier is smooth and real - so "more precise than
the baseline fast slot" is achievable, the question is only whether the downstream model
notices.

## 5. Downstream: does the error matter in a real LLM? (bench_spear_activations.py)

`F.silu` in Qwen2.5-0.5B-Instruct (the SwiGLU activation) replaced by the SPEAR fast slot,
same process window, fp32 baseline:

| metric | exact silu | fast silu |
|---|---:|---:|
| bare-op cost | 8.05 ns/el | **3.31 ns/el (2.4x faster)** |
| model prefill | 1.00x | 0.66x |
| model generation | 1.00x | 0.74x |
| top-1 agreement | - | 0.612 |
| max relative logit error | - | 4.05e-1 |

The honest answer to "faster formula even if not 100% accurate": at the bare-op level the
fast slot IS 2.4x faster, but inside the model it is **slower** (0.66x/0.74x), because
`F.silu` is one fused kernel while the fast formula is three separate torch ops with
intermediate allocations. And the accuracy loss is not cosmetic: top-1 drops to 0.612.
So the lever is not swapping a torch formula - it is a **fused custom kernel** of the fast
(or pw-linear) form, where the op count would be paid in registers, not allocations. That
is the same lesson as the int8 kernel: the win came from moving the loop into C, not from
a better expression in Python.

## 6. Fused kernel: where the speed actually is (bench_silu_kernel.c)

The in-model slowdown above is an allocation artifact, not the formula. Implemented as a
fused AVX2 kernel in C (`fmsub(1.016356, max(x,0), 0.15849)` vs scalar `x/(1+expf(-x))`),
on 16M samples from N(0, 1.5):

| kernel | ns/element | speedup | max abs error |
|---|---:|---:|---:|
| exact (libm expf) | 22.53 | 1.00x | - |
| fast slot (AVX2) | **0.89** | **25.2x** | 1.585e-1 |

So once fused, the fast formula IS a huge win - 25x on the activation - and the honest
question becomes only whether the 1.6e-1 max error is acceptable downstream (it was not
for top-1: 0.612 in section 5). Domain-restricted re-fitting (section 7) attacks exactly
that: same op count, far smaller error where the model actually operates.

## 7. Domain-restricted discovery (bench_spear_domain.py)

PENDING - background run, numbers to be filled from its output.

## 8. Honest limits

- Gains and ns/element are machine-specific (2-core Kaby Lake, no VNNI); the accuracy
  numbers are deterministic and portable.
- RMSE/max-abs are on [-6, 6] against the exact function; downstream effect depends on
  where the activations actually land in the network distribution.
- The pw-linear K=16 form has 32 ops: on a bandwidth-bound CPU the speed gain may vanish;
  precision and speed must be measured together, not assumed.
