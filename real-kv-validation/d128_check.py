"""Same exact-bound test at D=128: concatenate the two KV heads and the two
matching query heads (score = q0.k0 + q7.k1 is the real sum of both head
scores). D=128 is the width the D128 repositories use.
"""
import sys
import numpy as np

LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12
NQ = int(sys.argv[2]) if len(sys.argv) > 2 else 48
d = np.load(f"kv_layer{LAYER}.npz")
q, k = d["q"].astype(np.float64), d["k"].astype(np.float64)
S, Hq, _ = q.shape
Hkv = k.shape[1]
GROUP = Hq // Hkv
D = 128
K = np.concatenate([k[:, h, :] for h in range(Hkv)], axis=1)  # [S,128]
qs = np.linspace(256, S - 1, NQ).astype(int)


def stats(X, size):
    n = (X.shape[0] + size - 1) // size
    Dd = X.shape[1]
    L = np.empty((n, Dd)); U = np.empty((n, Dd)); mu = np.empty((n, Dd)); rad = np.empty(n)
    for b in range(n):
        seg = X[b * size:(b + 1) * size]
        L[b] = seg.min(0); U[b] = seg.max(0); mu[b] = seg.mean(0)
        rad[b] = np.sqrt(((seg - mu[b]) ** 2).sum(1).max()) * (1 + 1e-6)
    return L, U, mu, rad


for kk in (1, 32):
    for C in (4, 16):
        opened, work, missed = [], [], 0
        for i in qs:
            Q = np.concatenate([q[i, h * GROUP, :] for h in range(Hkv)])
            Kp = K[:i + 1]
            s = Kp @ Q
            kth = np.partition(s, -kk)[-kk]
            truth = set(np.where(s >= kth - 1e-9)[0] // C)
            L, U, mu, rad = stats(Kp, C)
            pos = Q >= 0
            box = np.where(pos, Q * U, Q * L).sum(1)
            ball = mu @ Q + np.linalg.norm(Q) * rad
            ub = np.minimum(box, ball)
            op = set(np.where(ub >= kth - 1e-9)[0])
            opened.append(len(op) / len(ub))
            work.append((len(op) * C + len(ub)) / len(Kp))
            missed += len(truth - op)
        print(f"D=128 top-{kk} chunk {C:2d}: opened {100*np.mean(opened):6.2f}% "
              f"work {100*np.mean(work):6.2f}% {1/np.mean(work):5.2f}x missed {missed}")
