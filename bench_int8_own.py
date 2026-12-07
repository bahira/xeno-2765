"""End-to-end A/B with OUR int8 GEMV kernel wired into Qwen2.5-0.5B-Instruct,
instead of ONEDNN's dynamic quantization.

Each nn.Linear is replaced by a module that quantizes weights per output row
(once) and activations to 7 bits (per call), then calls the AVX2 kernel in
xeno_int8_gemv.dll. Same process, same prompt, fp32 baseline.
"""
import ctypes

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(1)   # the kernel already uses AVX2; avoid thread oversubscription
MID = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT = "Explain in two sentences why lossless compression helps deploy large language models."
XMAX = 64

import os
import sys
lib = ctypes.CDLL(os.path.abspath("xeno_int8_gemv.dll"))
lib.xeno_int8_linear.argtypes = [
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_int8), ctypes.c_float, ctypes.c_int32,
    ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
lib.xeno_int8_linear_m.argtypes = [
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
lib.xeno_int8_linear_m8.argtypes = lib.xeno_int8_linear_m.argtypes
USE8 = len(sys.argv) > 1 and sys.argv[1] == "8"

u8p = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
f32p = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
i8p = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))


class Int8Linear(nn.Module):
    def __init__(self, lin):
        super().__init__()
        w = lin.weight.detach().float()
        mx = w.abs().amax(1, keepdim=True)
        sc = (mx / 127.0).clamp(min=1e-30)
        q = torch.round(w / sc).clamp(-127, 127)
        self.register_buffer("wq", (q.to(torch.int16) + 128).to(torch.uint8).contiguous())
        self.register_buffer("wsc", sc.squeeze(1).contiguous())
        self.bias = lin.bias.detach() if lin.bias is not None else None
        self.rows, self.cols = w.shape

    def forward(self, x):
        shp = x.shape
        xf = x.reshape(-1, shp[-1]).float().contiguous().numpy()
        M = xf.shape[0]
        out = np.empty((M, self.rows), dtype=np.float32)
        fn = lib.xeno_int8_linear_m8 if USE8 else lib.xeno_int8_linear_m
        fn(u8p(self.wq.numpy()), f32p(self.wsc.numpy()), f32p(xf),
           M, self.cols, self.rows, f32p(out))
        y = torch.from_numpy(out).reshape(*shp[:-1], self.rows)
        if self.bias is not None:
            y = y + self.bias
        return y.to(x.dtype)


def quantize(m):
    for name, child in m.named_children():
        if isinstance(child, nn.Linear) and child.in_features % 32 == 0:
            setattr(m, name, Int8Linear(child))
        else:
            quantize(child)


tok = AutoTokenizer.from_pretrained(MID, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32, local_files_only=True).eval()
ids = tok(PROMPT, return_tensors="pt").input_ids


def measure(m, n=32, reps=2):
    best_pf, best_gen = 1e9, 1e9
    with torch.no_grad():
        m(ids)
        for _ in range(reps):
            t0 = __import__("time").perf_counter(); m(ids); best_pf = min(best_pf, __import__("time").perf_counter() - t0)
        for _ in range(reps):
            t0 = __import__("time").perf_counter()
            out = m.generate(ids, max_new_tokens=n, do_sample=False)
            best_gen = min(best_gen, __import__("time").perf_counter() - t0)
    return best_pf, n / best_gen, out


with torch.no_grad():
    logits_f = model(ids).logits
pf0, ts0, out0 = measure(model)
print(f"fp32        : prefill {pf0 * 1e3:7.1f} ms   gen {ts0:6.2f} tok/s", flush=True)

quantize(model)
with torch.no_grad():
    logits_q = model(ids).logits
pf1, ts1, out1 = measure(model)
print(f"our int8    : prefill {pf1 * 1e3:7.1f} ms   gen {ts1:6.2f} tok/s", flush=True)
print(f"speed       : prefill {pf0 / pf1:5.2f}x   generation {ts1 / ts0:5.2f}x", flush=True)
d = (logits_q - logits_f).float()
print(f"quality     : max|dlogit| {d.abs().max():.3e}  rel {d.abs().max() / logits_f.abs().max():.3e}  "
      f"top-1 agree {(logits_q.argmax(-1) == logits_f.argmax(-1)).float().mean():.3f}", flush=True)
print("fp32 text:", tok.decode(out0[0, ids.shape[1]:], skip_special_tokens=True)[:120], flush=True)
print("int8 text:", tok.decode(out1[0, ids.shape[1]:], skip_special_tokens=True)[:120], flush=True)
