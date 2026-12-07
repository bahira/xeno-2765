"""Robustness of the XPv4 retrieval x200 to the key manifold.

The 209.5x number is measured on a clustered manifold (4096 clusters, sigma=0.02),
which is what XPv4's chunk/page pruning is tuned for. This brackets the result by
also running a UNIFORM manifold (keys ~ N(0,1), no clusters) - the worst case for
pruning, since chunk bounds are loose and more chunks must be opened.

Usage: python test_xpv4_manifold.py [log2N]
Reports, for each manifold: chunks opened, query time, brute-FP32 time, speedup,
and whether the argmax is exact vs FP64.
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
lib.xpv4_destroy.argtypes = [ctypes.c_void_p]


def fptr(a):
    return a.ctypes.data_as(FP)


def run(K, V, Q, label):
    N, D = K.shape
    t0 = time.perf_counter()
    hp = lib.xpv4_init(fptr(K), fptr(V), N, 0)
    t_init = time.perf_counter() - t0
    assert hp, "init failed"
    out = np.empty(D, dtype=np.float32)
    mx, arg, ck = ctypes.c_float(), ctypes.c_int(), ctypes.c_int()
    best_q = 1e9
    for _ in range(20):
        t0 = time.perf_counter()
        lib.xpv4_query(hp, fptr(Q), F(5.0), fptr(out), ctypes.byref(mx), ctypes.byref(arg), ctypes.byref(ck))
        best_q = min(best_q, time.perf_counter() - t0)
    best_b = 1e9
    for _ in range(20):
        t0 = time.perf_counter()
        s = K @ Q
        best_b = min(best_b, time.perf_counter() - t0)
    lib.xpv4_destroy(hp)
    exact = int(np.argmax(K.astype(np.float64) @ Q.astype(np.float64)))
    print(f"{label:10s} build {t_init*1e3:7.1f} ms | query {best_q*1e3:7.3f} ms | brute {best_b*1e3:7.3f} ms "
          f"| speedup {best_b/best_q:7.1f}x | chunks {ck.value}/{N//16} | argmax {'exact' if arg.value==exact else 'MISS'}")
    return best_b / best_q


N, D = 1 << int(sys.argv[1] if len(sys.argv) > 1 else 20), 64
rng = np.random.default_rng(0)
V = np.zeros((N, D), dtype=np.float32)

# clustered manifold (the paper's layout, reproduces the 78x @ 1M baseline)
NC = 4096
centers = rng.normal(size=(NC, D)).astype(np.float32)
Kc = (centers[rng.integers(NC, size=N)] + 0.02 * rng.normal(size=(N, D))).astype(np.float32)
Kc[77] = rng.normal(size=D).astype(np.float32) * 3.0
Qc = (Kc[77] + 0.01 * rng.normal(size=D)).astype(np.float32)
run(Kc, V, Qc, "clustered")

# uniform manifold (worst case for pruning: no cluster structure)
Ku = rng.normal(size=(N, D)).astype(np.float32)
Ku[77] = rng.normal(size=D).astype(np.float32) * 3.0
Qu = (Ku[77] + 0.01 * rng.normal(size=D)).astype(np.float32)
run(Ku, V, Qu, "uniform")
