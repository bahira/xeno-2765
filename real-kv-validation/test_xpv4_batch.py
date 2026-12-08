"""Does XPv4 batch query amortize per-query cost?

xpv4_batch_decode walks the page hierarchy once and checks all B queries per
page, so page traversal is shared. This measures the per-query time of a batch
of B identical needle queries vs the single-query time, at 1M keys (fits RAM).
If batch per-query < single, batching is a throughput win on top of the x200.

Usage: python test_xpv4_batch.py [log2N]
"""
import ctypes
import os
import sys
import time

import numpy as np

DLL = r"C:\Users\Yuri\Documents\xeno-repos\xeno-photon\code\libxpv4.dll"
for dep in (r"C:\ProgramData\mingw64\mingw64\bin",):
    if os.path.isdir(dep):
        os.add_dll_directory(dep)
lib = ctypes.CDLL(DLL)
F, FP = ctypes.c_float, ctypes.POINTER(ctypes.c_float)
lib.xpv4_init.restype = ctypes.c_void_p
lib.xpv4_init.argtypes = [FP, FP, ctypes.c_int, ctypes.c_int]
lib.xpv4_query.argtypes = [ctypes.c_void_p, FP, F, FP, FP,
                          ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
lib.xpv4_query_batch.argtypes = [ctypes.c_void_p, ctypes.c_int, FP, F, FP, FP,
                                 ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
lib.xpv4_destroy.argtypes = [ctypes.c_void_p]


def fptr(a):
    return a.ctypes.data_as(FP)


N, D = 1 << int(sys.argv[1] if len(sys.argv) > 1 else 20), 64
rng = np.random.default_rng(0)
NC = 4096
centers = rng.normal(size=(NC, D)).astype(np.float32)
K = (centers[rng.integers(NC, size=N)] + 0.02 * rng.normal(size=(N, D))).astype(np.float32)
K[77] = rng.normal(size=D).astype(np.float32) * 3.0
Q = (K[77] + 0.01 * rng.normal(size=D)).astype(np.float32)
V = np.zeros_like(K)

hp = lib.xpv4_init(fptr(K), fptr(V), N, 0)
assert hp, "init failed"

out = np.empty(D, dtype=np.float32)
mx, arg, ck = ctypes.c_float(), ctypes.c_int(), ctypes.c_int()
best_single = 1e9
for _ in range(30):
    t0 = time.perf_counter()
    lib.xpv4_query(hp, fptr(Q), F(5.0), fptr(out), ctypes.byref(mx), ctypes.byref(arg), ctypes.byref(ck))
    best_single = min(best_single, time.perf_counter() - t0)

for B in (4, 8, 16):
    Qs = np.tile(Q, (B, 1)).astype(np.float32)
    outB = np.empty((B, D), dtype=np.float32)
    mxB = np.empty(B, dtype=np.float32)
    argB = np.empty(B, dtype=np.int32)
    ckB = np.empty(B, dtype=np.int32)
    best_batch = 1e9
    for _ in range(30):
        t0 = time.perf_counter()
        lib.xpv4_query_batch(hp, B, fptr(Qs), F(5.0), fptr(outB), fptr(mxB),
                             argB.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                             ckB.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
        best_batch = min(best_batch, time.perf_counter() - t0)
    per_q = best_batch / B
    print(f"B={B:2d}  batch total {best_batch*1e3:7.3f} ms  per-query {per_q*1e3:7.3f} ms  "
          f"vs single {best_single*1e3:7.3f} ms  -> {best_single/per_q:5.2f}x per-query amortization")

# Does the brute-force baseline also amortize? This decides whether batching
# changes the speedup RATIO or only absolute throughput: new_ratio = 3/A * old,
# where A is the brute amortization factor measured below.
best_bf = 1e9
for _ in range(30):
    t0 = time.perf_counter(); s = K @ Q; best_bf = min(best_bf, time.perf_counter() - t0)
bf_single = best_bf
for Bb in (8, 16):
    Qs2 = np.tile(Q, (Bb, 1)).astype(np.float32)
    best_bf = 1e9
    for _ in range(30):
        t0 = time.perf_counter(); S = K @ Qs2.T; best_bf = min(best_bf, time.perf_counter() - t0)
    print(f"brute B={Bb:2d} per-query {best_bf/Bb*1e3:7.3f} ms vs single {bf_single*1e3:7.3f} ms "
          f"-> {bf_single/(best_bf/Bb):5.2f}x amortization")

lib.xpv4_destroy(hp)
