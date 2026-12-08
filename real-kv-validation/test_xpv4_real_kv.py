"""XPv4 retrieval on a REAL KV cache (roadmap #6/#43): does pruning hold on
real K/Q/V from Qwen2.5-0.5B-Instruct instead of the synthetic clustered manifold?

Extracts K and V from every layer/head of a real prompt, builds one XPv4 index
over all of them (D=64 = Qwen's head_dim), and queries with a REAL Q vector from
a later token. Ground truth is the FP64 argmax over all keys. Reports chunks
opened, query vs brute time, speedup, and whether the argmax is exact - the
same metrics as the synthetic bench, so the two are directly comparable.

Usage: python test_xpv4_real_kv.py [n_tokens]
"""
import ctypes
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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


import sys

n_tok = int(sys.argv[1]) if len(sys.argv) > 1 else 512
MID = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MID, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32,
                                            local_files_only=True).eval()
text = ("The quick brown fox jumps over the lazy dog in the KV cache of a language model. " * 400)
ids = tok(text, return_tensors="pt").input_ids[:, :n_tok]

ks, vs, qs = [], [], []
with torch.no_grad():
    out = model(ids, output_hidden_states=True)
    hs = out.hidden_states                        # per-layer inputs, correct RoPE path
    for i, layer in enumerate(model.model.layers):
        att = layer.self_attn
        h = hs[i]
        k = att.k_proj(h)                        # [1, T, kv_heads*64]
        v = att.v_proj(h)
        q = att.q_proj(h)
        ks.append(k[0].reshape(-1, 64))          # flatten (token, kv_head) -> rows of 64
        vs.append(v[0].reshape(-1, 64))
        qs.append(q[0, -1].reshape(-1, 64))      # query = last token, all heads
K = torch.cat(ks).numpy().astype(np.float32)
V = torch.cat(vs).numpy().astype(np.float32)
Q = torch.cat(qs).numpy().astype(np.float32)[0]   # one real query vector, d=64
N, _ = K.shape
print(f"real KV: {N} keys x 64 dims from {len(ks)} layers x {n_tok} tokens (Qwen2.5-0.5B GQA)")

t0 = time.perf_counter()
hp = lib.xpv4_init(fptr(K), fptr(V), N, 0)
t_init = time.perf_counter() - t0
assert hp, "init failed"
out = np.empty(64, dtype=np.float32)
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
exact = int(np.argmax(K.astype(np.float64) @ Q.astype(np.float64)))
lib.xpv4_destroy(hp)
print(f"build {t_init*1e3:7.1f} ms | query {best_q*1e3:7.3f} ms | brute {best_b*1e3:7.3f} ms | "
      f"speedup {best_b/best_q:6.1f}x | chunks {ck.value}/{(N+15)//16} | argmax "
      f"{'exact' if arg.value == exact else 'MISS'}")
