"""Run the ACTUAL XPv4 C engine (libxpv4.dll) on real Qwen2.5-0.5B keys.

T=2048 real keys per KV head (D=64, the engine's native width), real query.
Checks the engine's argmax against a float64 brute force and prints the number
of chunks it opened. This is the compiled engine from xeno-photon/code, not a
reimplementation.
"""
import ctypes
import os
import sys
import numpy as np

DLL = r"C:\Users\Yuri\Documents\xeno-repos\xeno-photon\code\libxpv4.dll"
LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12
d = np.load(f"kv_layer{LAYER}.npz")
q, k = d["q"].astype(np.float32), d["k"].astype(np.float32)
S, Hq, D = q.shape
Hkv = k.shape[1]
GROUP = Hq // Hkv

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
lib.xpv4_dim.restype = ctypes.c_int
assert lib.xpv4_dim() == 64

def fptr(a):
    return a.ctypes.data_as(FP)

for h in range(Hkv):
    K = np.ascontiguousarray(k[:, h, :])
    T = K.shape[0]
    T = T - (T % 256)  # engine requires a multiple of 256
    K = np.ascontiguousarray(K[:T])
    V = K.copy()
    hp = lib.xpv4_init(fptr(K), fptr(V), T, 0)
    assert hp, "init failed"
    exact = K.astype(np.float64)
    matches, nq, tot_ck = 0, 32, 0
    for i in np.linspace(T // 8, T - 1, nq).astype(int):
        Q = np.ascontiguousarray(q[i, h * GROUP, :])
        out = np.empty(64, dtype=np.float32)
        mx, arg, ck = ctypes.c_float(), ctypes.c_int(), ctypes.c_int()
        lib.xpv4_query(hp, fptr(Q), F(5.0), fptr(out), ctypes.byref(mx),
                       ctypes.byref(arg), ctypes.byref(ck))
        barg = int(np.argmax(exact[:T] @ Q.astype(np.float64)))
        matches += int(arg.value == barg)
        tot_ck += ck.value
    lib.xpv4_destroy(hp)
    print(f"  head {h}: {matches}/{nq} argmax matches vs float64 brute force, "
          f"mean chunks opened {tot_ck/nq:.1f}/{T // 16}")
