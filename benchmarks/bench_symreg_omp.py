"""Does residual pursuit (OMP) rescue the symreg identifiability failure?

The genome is the exact one from xpv4-symreg/xp_symreg.c (4 families x 64^3
parameter grid, 1M formulas evaluated on the same 64-point z grid, mean-centred
and normalised to norm 8). The observation is the same planted law + Gaussian
noise, with the same splitmix64 RNG, so the ranks match the C bench.

xp_symreg's honest read: at 25% noise the true law is rank 13, never the argmax.
Single-shot correlation is a one-atom pursuit. This script runs greedy residual
pursuit (orthogonal matching pursuit, k steps): pick the best atom, subtract its
projection, re-search the residual. If the true law enters the support at k=2-3,
the combination "residual pursuit + exact XPv4 argmax" fixes identifiability.

Usage: python bench_symreg_omp.py [trials]
"""
import sys

import numpy as np

N = 1 << 20
HIDDEN = 123456
M64 = (1 << 64) - 1


def splitmix64(state):
    state = (state + 0x9E3779B97F4A7C15) & M64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return state, z ^ (z >> 31)


def rand_normal_seq(state, n):
    out = []
    for _ in range(n):
        state, a = splitmix64(state)
        u1 = (a >> 40) * (1.0 / 16777216.0)
        state, b = splitmix64(state)
        u2 = (b >> 40) * (1.0 / 16777216.0)
        if u1 < 1e-7:
            u1 = 1e-7
        out.append(np.float32(np.sqrt(-2.0 * np.log(u1)) * np.cos(6.283185307 * u2)))
    return state, np.array(out, dtype=np.float32)


z = (0.10 + 0.06 * np.arange(64)).astype(np.float32)


def params(t):
    fam = (t >> 18) & 3
    rem = t & 0x3FFFF
    i1, i2, i3 = (rem >> 12) & 63, (rem >> 6) & 63, rem & 63
    return fam, 0.05 + 0.06 * np.float32(i1), 0.40 + 0.14 * np.float32(i2), -1.50 + 0.05 * np.float32(i3)


def eval_formula(fam, p1, p2, p3, x):
    if fam == 0:
        y = np.exp(-p1 * x) * np.cos(p2 * x + p3)
    elif fam == 1:
        y = 1.0 / ((x - p2) ** 2 + p1 * p1 + 0.05) + p3 * x
    elif fam == 2:
        y = np.power(np.abs(x), p1) / (np.exp(p2 * x) - 0.9 + 1e-3) + p3
    else:
        y = np.sin(p1 * x * x + p3) / (1.0 + p2 * x)
    y = y - y.mean()
    n2 = (y * y).sum()
    return (y * (8.0 / np.sqrt(n2 if n2 > 1e-12 else 1e-12))).astype(np.float32)


def build_genome():
    K = np.empty((N, 64), dtype=np.float32)
    x = z[None, None, :]
    for fam in range(4):
        for i1 in range(64):
            p1 = np.float32(0.05 + 0.06 * i1)
            p2 = (0.40 + 0.14 * np.arange(64, dtype=np.float32))[:, None, None]
            p3 = (-1.50 + 0.05 * np.arange(64, dtype=np.float32))[None, :, None]
            if fam == 0:
                y = np.exp(-p1 * x) * np.cos(p2 * x + p3)
            elif fam == 1:
                y = 1.0 / ((x - p2) ** 2 + p1 * p1 + 0.05) + p3 * x
            elif fam == 2:
                y = np.power(x, p1) / (np.exp(p2 * x) - 0.9 + 1e-3) + p3
            else:
                y = np.sin(p1 * x * x + p3) / (1.0 + p2 * x)
            y = y.reshape(4096, 64)
            y = y - y.mean(axis=1, keepdims=True)
            n2 = (y * y).sum(axis=1, keepdims=True)
            K[(fam << 18) + (i1 << 12):(fam << 18) + ((i1 + 1) << 12)] = \
                (y * (8.0 / np.sqrt(np.maximum(n2, 1e-12)))).astype(np.float32)
    return K


def normalize(v):
    v = v - v.mean()
    return (v * (8.0 / np.sqrt((v * v).sum()))).astype(np.float32)


K = build_genome()
truth = params(HIDDEN)
y_clean = eval_formula(*truth, z)
print(f"genome {N} formulas built; planted law id {HIDDEN} family {truth[0]}")


def run_trial(seed, noise, kmax=4):
    state, ns = rand_normal_seq(seed, 64)
    Q = normalize(y_clean + noise * ns)
    s_true_step = []
    support = []
    ranks = []
    R = Q.copy()
    pair_rank = None
    for k in range(kmax):
        scores = K @ R
        order = np.argsort(-scores)
        pick = order[0]
        support.append(pick)
        # rank of the true law at this step (1 = argmax), skipping already-picked atoms
        st = scores[HIDDEN]
        ranks.append(int((scores > st).sum()) + 1)
        if k == 0:
            # joint 2-atom fit: rank of the true law by R^2 of the pair (pick,t)
            u = K @ K[pick]
            v = K @ Q
            w = float(Q @ K[pick])
            det = 64.0 * 64.0 - u * u
            with np.errstate(divide="ignore", invalid="ignore"):
                r2 = (64.0 * w * w - 2.0 * u * w * v + 64.0 * v * v) / det
            r2[det <= 1e-6] = -np.inf
            pair_rank = int((r2 > r2[HIDDEN]).sum()) + 1
        # OMP: re-fit all picked atoms by least squares on Q, then residual
        A = K[support].T
        coef, *_ = np.linalg.lstsq(A, Q, rcond=None)
        R = (Q - A @ coef).astype(np.float32)
        if np.linalg.norm(R) < 1e-9:
            break
        R *= 8.0 / np.linalg.norm(R)
    return ranks, HIDDEN in support, pair_rank


trials = int(sys.argv[1]) if len(sys.argv) > 1 else 10
for noise in (0.10, 0.25):
    rows = [run_trial(0x987654321 + s, noise) for s in range(trials)]
    r1 = [r[0][0] for r in rows]
    r2 = [r[0][1] for r in rows]
    r3 = [r[0][2] for r in rows]
    pr = [r[2] for r in rows]
    hit = sum(r[1] for r in rows)
    print(f"noise {noise:.2f}: rank step1 {r1}  step2 {r2}  step3 {r3}")
    print(f"           joint 2-atom R^2 rank of true law: {pr}")
    print(f"           support contains true law: {hit}/{trials} at k=4  "
          f"(single-shot argmax correct: {sum(x == 1 for x in r1)}/{trials})")
