"""Can we discover a MORE precise fast formula than SPEAR's fast slot?

SPEAR's fast slots are 2-parameter linear-relu forms (a*relu(x)+b) optimised on
its probe grid. Here the same transcendental-free family is re-optimised on a
dense grid, then extended with cheap algebraic terms (a hinge, a saturating
clamp, a continuous piecewise-linear hat basis) to measure the accuracy/cost
frontier for the LLM activations:

  silu  = x*sigmoid(x)        gelu  = x*Phi(x)        sigmoid = 1/(1+e^-x)

Reported per form: op count (relu/mul/add/min/max, no exp/erf/tanh), RMSE and
max |error| on [-6, 6] against the exact torch function. No speed claim here -
the speed of the real forward is measured separately in
bench_spear_activations.py.

Usage: python bench_spear_refit.py
"""
import numpy as np
import torch
import torch.nn.functional as F

X = np.linspace(-6, 6, 400001)
TARGETS = {
    "silu": F.silu(torch.from_numpy(X)).numpy(),
    "gelu": F.gelu(torch.from_numpy(X)).numpy(),
    "sigmoid": torch.sigmoid(torch.from_numpy(X)).numpy(),
}


def report(name, y, pred, ops):
    e = pred - y
    print(f"  {name:<34s} ops {ops:2d}  RMSE {np.sqrt((e * e).mean()):.3e}  max {np.abs(e).max():.3e}")


for task, y in TARGETS.items():
    print(f"\n{task}:")
    r = np.maximum(X, 0)
    # 1. SPEAR's 2-parameter form, least squares on the dense grid
    A = np.stack([r, np.ones_like(X)], 1)
    ab, *_ = np.linalg.lstsq(A, y, rcond=None)
    report("2-param a*relu(x)+b (lstsq)", y, A @ ab, 3)
    # 2. hinge: a*relu(x) + b*relu(x-c) + d, grid over c, lstsq the rest
    best = None
    for c in np.arange(-1.0, 5.01, 0.05):
        A = np.stack([r, np.maximum(X - c, 0), np.ones_like(X)], 1)
        abd, *_ = np.linalg.lstsq(A, y, rcond=None)
        m = np.abs(A @ abd - y).max()
        if best is None or m < best[0]:
            best = (m, c, abd)
    m, c, abd = best
    A = np.stack([r, np.maximum(X - c, 0), np.ones_like(X)], 1)
    report(f"hinge a*relu+b*relu(x-{c:.2f})+d", y, A @ abd, 5)
    # 3. saturating: a*relu(x) + b*min(relu(x), c) + d
    best = None
    for c in np.arange(0.1, 4.01, 0.05):
        A = np.stack([r, np.minimum(r, c), np.ones_like(X)], 1)
        abd, *_ = np.linalg.lstsq(A, y, rcond=None)
        m = np.abs(A @ abd - y).max()
        if best is None or m < best[0]:
            best = (m, c, abd)
    m, c, abd = best
    A = np.stack([r, np.minimum(r, c), np.ones_like(X)], 1)
    report(f"sat a*relu+b*min(relu,{c:.2f})+d", y, A @ abd, 5)
    # 4. continuous piecewise linear, K hat functions (clamp arithmetic, no table)
    for K in (4, 8, 16):
        knots = np.linspace(-6, 6, K + 1)
        B = np.maximum(0, 1 - np.abs((X[:, None] - knots[None, :]) / (knots[1] - knots[0])))
        coef, *_ = np.linalg.lstsq(B, y, rcond=None)
        report(f"pw-linear K={K} (hat, clamp form)", y, B @ coef, 2 * K)
