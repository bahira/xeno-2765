"""Chunk-size / work tradeoff of the exact XPv4 bound on REAL Qwen2.5-0.5B keys.

For each chunk size c, a query opens the chunks whose exact upper bound reaches
the top-k threshold. Work is counted in dot-product equivalents:
  scoring  : opened_chunks * c      (one dot per key actually examined)
  bounding : n_chunks               (a bound costs about one dot over D dims)
speedup = N / work, versus N for brute force. Also reports top-k recall
(13 should always be 0 missed: the bound is exact).
"""
import sys
import numpy as np

LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12
NQ = int(sys.argv[2]) if len(sys.argv) > 2 else 64
D = 64
d = np.load(f"kv_layer{LAYER}.npz")
q, k = d["q"].astype(np.float64), d["k"].astype(np.float64)
S, Hq, _ = q.shape
Hkv = k.shape[1]
GROUP = Hq // Hkv


def stats(X, size):
    n = (X.shape[0] + size - 1) // size
    L = np.empty((n, D)); U = np.empty((n, D)); mu = np.empty((n, D)); rad = np.empty(n)
    for b in range(n):
        seg = X[b * size:(b + 1) * size]
        L[b] = seg.min(0); U[b] = seg.max(0); mu[b] = seg.mean(0)
        rad[b] = np.sqrt(((seg - mu[b]) ** 2).sum(1).max()) * (1 + 1e-6)
    return L, U, mu, rad


qs = np.linspace(256, S - 1, NQ).astype(int)
CHUNKS = [1, 2, 4, 8, 16, 32, 64]
for kk in (1, 32):
    print(f"\nreal keys, top-{kk} (layer {LAYER}, {NQ} queries, 2 KV heads)")
    print("  chunk  opened%   work%   speedup   missed")
    for c in CHUNKS:
        opened, work, missed = [], [], 0
        for h in range(Hkv):
            K = k[:, h, :]
            for i in qs:
                Q = q[i, h * GROUP, :]
                Kp = K[:i + 1]
                s = Kp @ Q
                kth = np.partition(s, -kk)[-kk]
                truth = set(np.where(s >= kth - 1e-9)[0] // c)
                L, U, mu, rad = stats(Kp, c)
                pos = Q >= 0
                box = np.where(pos, Q * U, Q * L).sum(1)
                ball = mu @ Q + np.linalg.norm(Q) * rad
                ub = np.minimum(box, ball)
                op = set(np.where(ub >= kth - 1e-9)[0])
                opened.append(len(op) / len(ub))
                work.append((len(op) * c + len(ub)) / len(Kp))
                missed += len(truth - op)
        print(f"  {c:5d}  {100*np.mean(opened):6.2f}   {100*np.mean(work):6.2f}   "
              f"{1/np.mean(work):6.2f}x   {missed}")
