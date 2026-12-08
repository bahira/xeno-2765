"""End-to-end A/B of OUR int8 GEMV kernels inside Qwen2.5-0.5B-Instruct.

All configurations run in one process (model reloaded per mode) so the load
window is shared and the comparison is fair; each measurement is the median of
`reps` full runs because machine load swings single runs 2-3x.

modes: 7 = 7-bit x, 4-row blocked      7b = 7-bit x, 8-row blocked
       8 = 8-bit x (sign trick), 4-row 8r = 8-bit x + residual weight plane
Suffix h = keep lm_head in fp32 (hybrid): e.g. 8bh = 8b blocks, fp32 lm_head.
"""
import ctypes
import os
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(1)
MID = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT = (
    "Explain in two sentences why lossless compression helps deploy large language models. "
    "Then describe, in a short paragraph, how a block codec splits a 16-bit float into an "
    "exponent code and a sign-mantissa plane, why the exponent plane carries most of the "
    "redundancy, and how a table-driven asymmetric numeral system turns symbol frequencies "
    "into bits without arithmetic coding. Finish with one sentence on the difference between "
    "a lossless codec and 8-bit weight quantization, mentioning bandwidth, memory footprint, "
    "and numerical error."
)
MODE = "7"

lib = ctypes.CDLL(os.path.abspath("xeno_int8_gemv.dll"))
P8, PF, PS8 = ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int8)
lib.xeno_int8_linear_m.argtypes = [P8, PF, PF, ctypes.c_int, ctypes.c_int, ctypes.c_int, PF]
lib.xeno_int8_linear_m8row.argtypes = lib.xeno_int8_linear_m.argtypes
lib.xeno_int8_linear_m8.argtypes = lib.xeno_int8_linear_m.argtypes
lib.xeno_int8_linear_m8b.argtypes = lib.xeno_int8_linear_m.argtypes
lib.xeno_int8_linear_m8r.argtypes = [P8, PF, P8, PF, PF, ctypes.c_int, ctypes.c_int, ctypes.c_int, PF]

u8p = lambda a: a.ctypes.data_as(P8)
f32p = lambda a: a.ctypes.data_as(PF)


class Int8Linear(nn.Module):
    def __init__(self, lin):
        super().__init__()
        w = lin.weight.detach().float()
        mx = w.abs().amax(1, keepdim=True)
        sc = (mx / 127.0).clamp(min=1e-30)
        q = torch.round(w / sc).clamp(-127, 127)
        self.register_buffer("wq", (q.to(torch.int16) + 128).to(torch.uint8).contiguous())
        self.register_buffer("wsc", sc.squeeze(1).contiguous())
        if MODE == "8r":
            res = w - q * sc
            rmx = res.abs().amax(1, keepdim=True)
            rsc = (rmx / 127.0).clamp(min=1e-30)
            rq = torch.round(res / rsc).clamp(-127, 127)
            self.register_buffer("wqr", (rq.to(torch.int16) + 128).to(torch.uint8).contiguous())
            self.register_buffer("wrsc", rsc.squeeze(1).contiguous())
        self.bias = lin.bias.detach() if lin.bias is not None else None
        self.rows, self.cols = w.shape

    def forward(self, x):
        shp = x.shape
        xf = x.reshape(-1, shp[-1]).float().contiguous().numpy()
        M = xf.shape[0]
        out = np.empty((M, self.rows), dtype=np.float32)
        if MODE == "8r":
            lib.xeno_int8_linear_m8r(u8p(self.wq.numpy()), f32p(self.wsc.numpy()),
                                     u8p(self.wqr.numpy()), f32p(self.wrsc.numpy()),
                                     f32p(xf), M, self.cols, self.rows, f32p(out))
        elif MODE == "8b":
            lib.xeno_int8_linear_m8b(u8p(self.wq.numpy()), f32p(self.wsc.numpy()), f32p(xf),
                                     M, self.cols, self.rows, f32p(out))
        elif MODE == "8":
            lib.xeno_int8_linear_m8(u8p(self.wq.numpy()), f32p(self.wsc.numpy()), f32p(xf),
                                    M, self.cols, self.rows, f32p(out))
        elif MODE == "7b":
            lib.xeno_int8_linear_m8row(u8p(self.wq.numpy()), f32p(self.wsc.numpy()), f32p(xf),
                                       M, self.cols, self.rows, f32p(out))
        else:
            lib.xeno_int8_linear_m(u8p(self.wq.numpy()), f32p(self.wsc.numpy()), f32p(xf),
                                   M, self.cols, self.rows, f32p(out))
        y = torch.from_numpy(out).reshape(*shp[:-1], self.rows)
        if self.bias is not None:
            y = y + self.bias
        return y.to(x.dtype)


def quantize(m, top=True):
    for name, child in m.named_children():
        if top and HYBRID and name == "lm_head":
            continue
        if isinstance(child, nn.Linear) and child.in_features % 32 == 0:
            setattr(m, name, Int8Linear(child))
        else:
            quantize(child, False)


tok = AutoTokenizer.from_pretrained(MID, local_files_only=True)
ids = tok(PROMPT, return_tensors="pt").input_ids


def measure(m, n=32, reps=3):
    pfs, gs, outs = [], [], None
    with torch.no_grad():
        m(ids)
        for _ in range(reps):
            t0 = time.perf_counter(); m(ids); pfs.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            outs = m.generate(ids, max_new_tokens=n, do_sample=False)
            gs.append(n / (time.perf_counter() - t0))
    return statistics.median(pfs), statistics.median(gs), outs


for mode in (sys.argv[1:] or ["7", "7b", "8", "8r"]):
    HYBRID = mode.endswith("h")
    MODE = mode.rstrip("h")
    model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32, local_files_only=True).eval()
    with torch.no_grad():
        logits_f = model(ids).logits
    pf0, ts0, _ = measure(model)
    quantize(model)
    with torch.no_grad():
        logits_q = model(ids).logits
    pf1, ts1, out1 = measure(model)
    d = logits_q - logits_f
    print(f"{mode:3s}: prefill {pf0 / pf1:5.2f}x  gen {ts1 / ts0:5.2f}x | top-1 "
          f"{(logits_q.argmax(-1) == logits_f.argmax(-1)).float().mean():.3f}  "
          f"rel {d.abs().max() / logits_f.abs().max():.3e}", flush=True)
    del model
