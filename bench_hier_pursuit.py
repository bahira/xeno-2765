"""Hierarchical residual pursuit: bounded matching pursuit over an XPv4-style
page/chunk hierarchy (roadmap jewel #1).

Dictionary: N unit atoms in D=64, grouped in chunks of 16 (the XPv4 layout).
Signal: a sparse sum of 3 atoms with decreasing coefficients.
At each pursuit step the residual is matched against every chunk's dual bound
(<r, center> + ||r|| * radius) and only the chunks whose bound beats the best
exact score are opened - exactly the page -> chunk -> atom descent of XPv4.

Reports, per step: chunks opened / total, pruned-OMP support vs full OMP
support (must be idENTICAL: pruning is exact), and the wall time of both.

Usage: python bench_hier_pursuit.py
"""
import time

import numpy as np

N, D, C = 1 << 20, 64, 16
rng = np.random.default_rng(0)

A = rng.normal(size=(N, D)).astype(np.float32)
A /= np.linalg.norm(A, axis=1, keepdims=True)          # unit atoms

truth = rng.choice(N, 3, replace=False)
coefs = np.array([1.0, 0.8, 0.6], dtype=np.float32)
y = coefs @ A[truth]                                  # 3-term signal

P = N // C
center = A.reshape(P, C, D).mean(1)                    # chunk centers
radius = np.linalg.norm(A.reshape(P, C, D) - center[:, None, :], axis=2).max(1)


def full_omp(kmax=3):
    R, support = y.copy(), []
    for _ in range(kmax):
        s = A @ R
        support.append(int(np.argmax(s)))
        M = A[support].T
        c, *_ = np.linalg.lstsq(M, y, rcond=None)
        R = y - M @ c
    return support


def bounded_omp(kmax=3):
    R, support, opened = y.copy(), [], []
    for _ in range(kmax):
        rn = np.linalg.norm(R)
        ub = center @ R + rn * radius                # dual bound per chunk
        order = np.argsort(-ub)
        best_s, best_t, k = -np.inf, -1, 0
        while k < P:
            block = order[k:k + 1024]
            if ub[block[0]] < best_s:
                break
            idx = (block[:, None] * C + np.arange(C)).ravel()
            s = (A[idx] @ R).reshape(len(block), C)
            j = np.unravel_index(int(np.argmax(s)), s.shape)
            if s[j] > best_s:
                best_s, best_t = float(s[j]), int(idx[j[0] * C + j[1]])
            k += len(block)
        opened.append(k)
        support.append(best_t)
        M = A[support].T
        c, *_ = np.linalg.lstsq(M, y, rcond=None)
        R = y - M @ c
    return support, opened


def run(A_in, label):
    global center, radius, P, A, y
    A = A_in
    y = coefs @ A[truth]                              # 3-term signal in this dictionary
    P = N // C
    center = A.reshape(P, C, D).mean(1)
    radius = np.linalg.norm(A.reshape(P, C, D) - center[:, None, :], axis=2).max(1)
    t0 = time.perf_counter(); fs = full_omp(); tf = time.perf_counter() - t0
    t0 = time.perf_counter(); bs, opened = bounded_omp(); tb = time.perf_counter() - t0
    print(f"\n[{label}] chunk radius max {radius.max():.3f}")
    print(f"  truth            : {sorted(truth.tolist())}")
    print(f"  full OMP support : {sorted(fs)}  ({tf*1e3:.1f} ms)")
    print(f"  bounded OMP      : {sorted(bs)}  ({tb*1e3:.1f} ms)  chunks opened {opened} / {P}")
    print(f"  identical support: {sorted(fs) == sorted(bs)}   truth recovered: {sorted(bs) == sorted(truth.tolist())}")


run(A, "random atoms")

# clustered atoms (like real embeddings / KV): 4096 centers + small noise
NC = 4096
cen = rng.normal(size=(NC, D)).astype(np.float32)
Ac = (cen[rng.integers(NC, size=N)] + 0.02 * rng.normal(size=(N, D))).astype(np.float32)
Ac /= np.linalg.norm(Ac, axis=1, keepdims=True)
A = Ac
run(A, "clustered atoms (4096 centers, sigma 0.02)")
