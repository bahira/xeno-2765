"""Does a clustered order make the exact XPv4 bound prune on REAL keys?

Diagnostic on the full 2048-key cache (non-causal, same keys for every query):
compare token order, SimHash-20+Gray order, and k-means order, for chunk=16.
Work in dot-equivalents: opened_chunks*16 + n_chunks.
"""
import sys
import numpy as np

LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12
NQ = int(sys.argv[2]) if len(sys.argv) > 2 else 48
D, C = 64, 16
rng = np.random.default_rng(7)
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


def kmeans(X, k, iters=20):
    cent = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        a = ((X[:, None, :] - cent[None, :, :]) ** 2).sum(2).argmin(1)
        for j in range(k):
            m = a == j
            if m.any():
                cent[j] = X[m].mean(0)
    order = np.argsort(a, kind="stable")
    return order


def measure(X, Q, kk):
    s = X @ Q
    kth = np.partition(s, -kk)[-kk]
    truth = set(np.where(s >= kth - 1e-9)[0] // C)
    L, U, mu, rad = stats(X, C)
    pos = Q >= 0
    box = np.where(pos, Q * U, Q * L).sum(1)
    ball = mu @ Q + np.linalg.norm(Q) * rad
    ub = np.minimum(box, ball)
    op = set(np.where(ub >= kth - 1e-9)[0])
    return len(op) / len(ub), (len(op) * C + len(ub)) / len(X), len(truth - op)


qs = np.linspace(256, S - 1, NQ).astype(int)
for h in range(Hkv):
    K = k[:, h, :]
    Hm = rng.standard_normal((20, D)); Hm /= np.linalg.norm(Hm, axis=1, keepdims=True)
    code = ((K @ Hm.T) > 0).astype(np.uint32) @ (1 << np.arange(20, dtype=np.uint32))
    gray = code ^ (code >> 1)
    orders = {
        "token": np.arange(S),
        "simhash": np.argsort(gray, kind="stable"),
        "kmeans": kmeans(K, S // C),
    }
    for kk in (1, 32):
        print(f"head {h} top-{kk}:")
        for name, o in orders.items():
            X = K[o]
            res = [measure(X, q[i, h * GROUP, :], kk) for i in qs]
            op = np.mean([r[0] for r in res]); wk = np.mean([r[1] for r in res])
            ms = sum(r[2] for r in res)
            print(f"  {name:7s}: opened {100*op:6.2f}%  work {100*wk:6.2f}%  "
                  f"{1/wk:5.2f}x  missed {ms}")
