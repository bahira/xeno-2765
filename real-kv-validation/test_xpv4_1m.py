"""XPv4 exact retrieval at 1M keys: pruning speedup vs a brute-force FP32 scan.

Clustered key manifold (4096 clusters x 256 keys, sigma=0.02) with one planted
needle, mirroring the paper's clustered 1M-token benchmark, then the real
libxpv4.dll query vs numpy brute force on the same keys. Reports argmax match,
chunks opened and wall time.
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

rng = np.random.default_rng(0)
N, D, NC = 1 << int(sys.argv[1] if len(sys.argv) > 1 else 20), 64, 4096
centers = rng.normal(size=(NC, D)).astype(np.float32)
K = (centers[rng.integers(NC, size=N)] + 0.02 * rng.normal(size=(N, D))).astype(np.float32)
needle = 77
K[needle] = rng.normal(size=D).astype(np.float32) * 3.0
Q = (K[needle] + 0.01 * rng.normal(size=D)).astype(np.float32)
V = np.zeros_like(K)

def fptr(a):
    return a.ctypes.data_as(FP)

t0 = time.perf_counter()
hp = lib.xpv4_init(fptr(K), fptr(V), N, 0)
t_init = time.perf_counter() - t0
assert hp, "init failed"

out = np.empty(D, dtype=np.float32)
mx, arg, ck = ctypes.c_float(), ctypes.c_int(), ctypes.c_int()
best_q, best_b = 1e9, 1e9
for _ in range(20):
    t0 = time.perf_counter()
    lib.xpv4_query(hp, fptr(Q), F(5.0), fptr(out), ctypes.byref(mx), ctypes.byref(arg), ctypes.byref(ck))
    best_q = min(best_q, time.perf_counter() - t0)
for _ in range(20):
    t0 = time.perf_counter()
    s = K @ Q
    best_b = min(best_b, time.perf_counter() - t0)
lib.xpv4_destroy(hp)

exact = int(np.argmax(K.astype(np.float64) @ Q.astype(np.float64)))
print(f"index build      : {t_init*1e3:8.1f} ms")
print(f"xpv4 query       : {best_q*1e3:8.3f} ms   argmax={arg.value} chunks={ck.value}/{N//16}")
print(f"brute FP32 scan  : {best_b*1e3:8.3f} ms   argmax={int(np.argmax(s))}")
print(f"fp64 exact argmax: {exact}  match={arg.value == exact}")
print(f"speedup          : {best_b/best_q:8.1f}x")
