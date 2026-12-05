# SPEAR verification (numerical gates)

Scripts in this folder check the claims of the GROUNDED-SPEAR paper against
independent references. Run with Python 3 + numpy.

- `verify_spear.py` - E8 4-design, E8 nearest-point vs brute force, Cardano 3x3
  (float32 C formula vs LAPACK double), the Gabor-Lie Lipschitz bound,
  Wasserstein-1, the Fisher AM/GM gain, the KdV residual and the pendulum.
- `e8_xeno.py` - E8 quantization of BF16 weights followed by XENO compression,
  compared with a cubic lattice at the same step (rate-distortion).

## Results measured here (2-core Windows)

| Claim | Result |
|---|---|
| `sum_{r in E8 roots} r r^T = 60 I` | exact, max deviation 0.0 |
| E8 fast projection = brute-force nearest | 200/200 vectors, 0 mismatch |
| Cardano 3x3 error | **1.456e-05** in the published float32 C code (the paper's 1.696e-13 needs double) |
| Lipschitz bound `sqrt(2g/e)+w` | 0 violations, measured/bound <= 0.922 |
| `W1 = sum |CDF_p - CDF_q|` | exact identity (diff 0.0 on the same counts) |
| Fisher gain `AM/GM` | converges to 5.05 as the lattice gets fine (kappa = 100) |
| KdV soliton PDE residual | `3.5e-16` (identically zero analytically) |
| E8 vs cubic quantization | 0.66 dB distortion gain (theory: 0.65 dB), +0.05 to +0.26 bits/weight at matched distortion |

## Pendulum: the global-stability claim does not hold for the shipped gains

The paper proves `V_dot = -6.4 theta_dot^2 <= 0` by substituting
`u = -(3.0 sin(theta) + 1.6 theta_dot)`, but the implemented controller uses
`kp = 1.7222`, `kd = 8.0402`. With those, `V_dot = theta_dot(5.11 sin(theta) -
32.16 theta_dot)`, which is **not** <= 0 everywhere, so LaSalle's hypothesis is
not satisfied for the shipped controller.

RK4 on a 20 x 13 grid of initial states (theta in (0, 2pi), theta_dot in
[-3, 3]), convergence = `|theta_err| < 0.05` and `|theta_dot| < 0.1`:

| T | shipped gains | proof gains (3.0, 1.6) |
|---:|---:|---:|
| 8 s | 116/260 | - |
| 20 s | 126/260 | - |
| 40 s | 140/260 | 0/260 |

At 40 s with the shipped gains, 58 states are still far off and some have
`|theta_dot|` up to 8 starting from 3: the controller adds energy in part of the
state space. Asymptotic stability allows slow convergence, so 0/260 at 40 s for
the proof gains does not disprove it, but the shipped-gains trajectories that
move away are not consistent with global stabilization.
