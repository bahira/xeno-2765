"""Validate the XENO-PHOTON / XPv4 geometry on REAL Qwen2.5-0.5B attention.

Reads kv_layer<L>.npz (q: [S,Hq,D], k: [S,Hkv,D], post-RoPE, from extract_kv.py).

Experiments, per KV head, on real keys in causal prefixes:
  A. dual bound min(AABB, Ball) vs AABB alone vs Ball alone:
     chunk-open rate needed to guarantee top-k recall, and the number of
     top-k keys missed (must be 0 - the bound is exact).
  B. TriStream T0 (25% of dims by energy): argmax agreement, softmax cosine,
     dlogZ on the real query-key distribution.
  C. XENO-SORT lifting (SimHash-20 + Gray + radix): average page radius before
     and after reordering the real keys.

usage: python validate_real.py [layer] [n_queries] [k]
All output is plain ASCII.
"""
import sys
import numpy as np

LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12
NQ = int(sys.argv[2]) if len(sys.argv) > 2 else 64
TOPK = int(sys.argv[3]) if len(sys.argv) > 3 else 32
PAGE, CHUNK = 256, 16
rng = np.random.default_rng(1234)

d = np.load(f"kv_layer{LAYER}.npz")
q, k = d["q"].astype(np.float64), d["k"].astype(np.float64)
S, Hq, D = q.shape
Hkv = k.shape[1]
GROUP = Hq // Hkv


def blocks(X):
    """L,U,mu,radius for blocks of `size` rows of X (last block may be short)."""
    n = X.shape[0]
    L = np.full((n, D), np.inf)
    U = np.full((n, D), -np.inf)
    mu = np.zeros((n, D))
    rad = np.zeros(n)
    for b in range(n):
        row = X[b]
        L[b], U[b], mu[b] = row, row, row
        rad[b] = 0.0
    return L, U, mu, rad


def block_stats(X, size):
    n = (X.shape[0] + size - 1) // size
    L = np.empty((n, D)); U = np.empty((n, D)); mu = np.empty((n, D)); rad = np.empty(n)
    for b in range(n):
        seg = X[b * size:(b + 1) * size]
        L[b] = seg.min(0); U[b] = seg.max(0); mu[b] = seg.mean(0)
        rad[b] = np.sqrt(((seg - mu[b]) ** 2).sum(1).max()) * (1 + 1e-6)
    return L, U, mu, rad


def ubounds(Q, L, U, mu, rad):
    pos = Q >= 0
    box = np.where(pos, Q * U, Q * L).sum(1)
    ball = mu @ Q + np.linalg.norm(Q) * rad
    return box, ball, np.minimum(box, ball)


# ---------------------------------------------------------------- anisotropy
print(f"layer {LAYER}: S={S} Hq={Hq} Hkv={Hkv} D={D} group={GROUP}")
for h in range(Hkv):
    K = k[:, h, :]
    Kn = K / (np.linalg.norm(K, axis=1, keepdims=True) + 1e-12)
    off = (Kn @ Kn.T)[np.triu_indices(S, 1)]
    print(f"  head {h}: key norm mean {np.linalg.norm(K,axis=1).mean():.3f} "
          f"| mean pairwise cos {off.mean():.4f} | max abs dim {np.abs(K).max():.3f}")

# ------------------------------------------------------- A. pruning + recall
print("\nA. exact top-k guarantee on real causal prefixes (k=%d)" % TOPK)
qs = np.linspace(PAGE, S - 1, NQ).astype(int)
for h in range(Hkv):
    hq = h * GROUP
    K = k[:, h, :]
    acc = {"box": [], "ball": [], "dual": []}
    miss = {"box": 0, "ball": 0, "dual": 0}
    for i in qs:
        Q = q[i, hq, :]
        Kp = K[:i + 1]
        s = Kp @ Q
        kth = np.partition(s, -TOPK)[-TOPK]
        truth = set(np.where(s >= kth - 1e-9)[0] // CHUNK)
        L, U, mu, rad = block_stats(Kp, CHUNK)
        box, ball, dual = ubounds(Q, L, U, mu, rad)
        nch = len(box)
        for name, ub in (("box", box), ("ball", ball), ("dual", dual)):
            opened = set(np.where(ub >= kth - 1e-9)[0])
            acc[name].append(len(opened) / nch)
            miss[name] += len(truth - opened)
    for name in ("box", "ball", "dual"):
        print(f"  head {h} {name:4s}: chunks opened {100*np.mean(acc[name]):6.2f}% "
              f"| top-k keys missed: {miss[name]}")

# ------------------------------------------------------------- B. TriStream T0
print("\nB. TriStream T0 (25% of dims by energy) on real Q/K")
KEEP = D // 4
for h in range(Hkv):
    hq = h * GROUP
    K = k[:, h, :]
    ecap, agree, coss, dlz = [], 0, [], []
    for i in qs:
        Q = q[i, hq, :]
        Kp = K[:i + 1]
        s = Kp @ Q
        energy = (Q ** 2) * (Kp ** 2).sum(0)
        t0 = np.argsort(-energy)[:KEEP]
        ecap.append(energy[t0].sum() / energy.sum())
        s0 = Kp[:, t0] @ Q[t0]
        agree += int(np.argmax(s0) == np.argmax(s))
        w = np.exp(s - s.max()); w0 = np.exp(s0 - s0.max())
        coss.append(w @ w0 / (np.linalg.norm(w) * np.linalg.norm(w0)))
        dlz.append(abs(np.log(w0.sum()) - np.log(w.sum())))
    print(f"  head {h}: energy captured {100*np.mean(ecap):6.2f}% "
          f"| argmax agree {agree}/{len(qs)} | cos softmax {np.mean(coss):.4f} "
          f"| dlogZ {np.mean(dlz):.4f}")

# ------------------------------------------- A'. mean-centred index (sink removed)
# Real keys share one dominant direction (the attention sink). q.k = q.m + q.(k-m)
# and q.m is constant, so we can index the residual k-m with the same exact bound
# and add the constant back. This changes nothing to the guarantee.
print("\nA'. exact top-k guarantee after removing the mean key direction")
for h in range(Hkv):
    hq = h * GROUP
    K = k[:, h, :]
    acc, miss = [], 0
    for i in qs:
        Q = q[i, hq, :]
        Kp = K[:i + 1]
        m = Kp.mean(0)
        C = Kp - m
        s = Kp @ Q
        kth = np.partition(s, -TOPK)[-TOPK]
        truth = set(np.where(s >= kth - 1e-9)[0] // CHUNK)
        L, U, mu, rad = block_stats(C, CHUNK)
        _, _, dual = ubounds(Q, L, U, mu, rad)
        ub = dual + m @ Q
        opened = set(np.where(ub >= kth - 1e-9)[0])
        acc.append(len(opened) / len(ub))
        miss += len(truth - opened)
    print(f"  head {h} dual+center: chunks opened {100*np.mean(acc):6.2f}% "
          f"| top-k keys missed: {miss}")

# ------------------------------------------------------------- C. XENO-SORT
print("\nC. XENO-SORT lifting: average page radius on real keys")
HB = 20
for h in range(Hkv):
    K = k[:, h, :]
    Hm = rng.standard_normal((HB, D)); Hm /= np.linalg.norm(Hm, axis=1, keepdims=True)
    code = ((K @ Hm.T) > 0).astype(np.uint32) @ (1 << np.arange(HB, dtype=np.uint32))
    gray = code ^ (code >> 1)
    order = np.argsort(gray, kind="stable")
    r0 = block_stats(K, PAGE)[3].mean()
    r1 = block_stats(K[order], PAGE)[3].mean()
    print(f"  head {h}: page radius {r0:.3f} -> {r1:.3f} ({100*(r1-r0)/r0:+.2f}%)")
