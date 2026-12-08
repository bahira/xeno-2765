"""End-to-end perplexity test (gap-analysis item: "PPL / loss test, cell 24,
never executed").

Computes the perplexity of Qwen2.5-0.5B-Instruct on real English prose (taken
from the repository's own paper sources, not synthetic text) in fp32, then
re-runs it after replacing every Linear with our measured int8 GEMV kernel.
Reports PPL_fp, PPL_int8, the ratio, and top-1 agreement - the honest end-to-end
quality number the Codex lacked.

Usage: python bench_int8_ppl.py [mode ...]   (modes: 8b, 8bh, 8, 7b, 7, 8r)
"""
import ctypes
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as Fn
from transformers import AutoModelForCausalLM, AutoTokenizer

MID = "Qwen/Qwen2.5-0.5B-Instruct"
N_TOK = 512  # scored tokens; enough for a stable PPL, small enough for CPU

lib = ctypes.CDLL(os.path.abspath("xeno_int8_gemv.dll"))
P8, PF = ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float)
lib.xeno_int8_linear_m.argtypes = [P8, PF, PF, ctypes.c_int, ctypes.c_int, ctypes.c_int, PF]
lib.xeno_int8_linear_m8row.argtypes = lib.xeno_int8_linear_m.argtypes
lib.xeno_int8_linear_m8.argtypes = lib.xeno_int8_linear_m.argtypes
lib.xeno_int8_linear_m8b.argtypes = lib.xeno_int8_linear_m.argtypes
lib.xeno_int8_linear_m8r.argtypes = [P8, PF, P8, PF, PF, ctypes.c_int, ctypes.c_int, ctypes.c_int, PF]
u8p = lambda a: a.ctypes.data_as(P8)
f32p = lambda a: a.ctypes.data_as(PF)

MODE = "8b"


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
            rsc = (res.abs().amax(1, keepdim=True) / 127.0).clamp(min=1e-30)
            rq = torch.round(res / rsc).clamp(-127, 127)
            self.register_buffer("wqr", (rq.to(torch.int16) + 128).to(torch.uint8).contiguous())
            self.register_buffer("wrsc", rsc.squeeze(1).contiguous())
        self.bias = lin.bias.detach() if lin.bias is not None else None
        self.rows, self.cols = w.shape

    def forward(self, x):
        shp = x.shape
        xf = x.reshape(-1, shp[-1]).float().contiguous().numpy()
        M = xf.shape[0]
        out = torch.empty((M, self.rows), dtype=torch.float32)
        o = out.numpy()
        if MODE == "8r":
            lib.xeno_int8_linear_m8r(u8p(self.wq.numpy()), f32p(self.wsc.numpy()),
                                     u8p(self.wqr.numpy()), f32p(self.wrsc.numpy()),
                                     f32p(xf), M, self.cols, self.rows, f32p(o))
        elif MODE == "8b":
            lib.xeno_int8_linear_m8b(u8p(self.wq.numpy()), f32p(self.wsc.numpy()), f32p(xf),
                                     M, self.cols, self.rows, f32p(o))
        elif MODE == "8":
            lib.xeno_int8_linear_m8(u8p(self.wq.numpy()), f32p(self.wsc.numpy()), f32p(xf),
                                    M, self.cols, self.rows, f32p(o))
        elif MODE == "7b":
            lib.xeno_int8_linear_m8row(u8p(self.wq.numpy()), f32p(self.wsc.numpy()), f32p(xf),
                                       M, self.cols, self.rows, f32p(o))
        else:
            lib.xeno_int8_linear_m(u8p(self.wq.numpy()), f32p(self.wsc.numpy()), f32p(xf),
                                   M, self.cols, self.rows, f32p(o))
        y = out.reshape(*shp[:-1], self.rows)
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


# real English prose from the repo's own papers, not a repeated prompt
text = ""
for f in ("papers/XPv4.md", "papers/XENOTRUEPAPER.md", "papers/XENO-MPPI.md"):
    if os.path.exists(f):
        text += open(f, encoding="utf-8", errors="ignore").read() + "\n"
tok = AutoTokenizer.from_pretrained(MID, local_files_only=True)
ids = tok(text, return_tensors="pt").input_ids[:, :N_TOK]
print(f"corpus: {ids.shape[1]} tokens of real paper prose", flush=True)


def ppl_and_logits(m):
    with torch.no_grad():
        lg = m(ids).logits
    nll = Fn.cross_entropy(lg[0, :-1].float(), ids[0, 1:])
    return float(torch.exp(nll)), lg


for mode in (sys.argv[1:] or ["8b", "8bh"]):
    HYBRID = mode.endswith("h")
    MODE = mode.rstrip("h")
    model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32,
                                                local_files_only=True).eval()
    ppl_fp, lg_fp = ppl_and_logits(model)
    quantize(model)
    ppl_q, lg_q = ppl_and_logits(model)
    top1 = (lg_q.argmax(-1) == lg_fp.argmax(-1)).float().mean().item()
    print(f"{mode:3s}: PPL fp32 {ppl_fp:7.3f} -> int8 {ppl_q:7.3f}  "
          f"ratio {ppl_q / ppl_fp:5.3f}x  top-1 {top1:.3f}", flush=True)
    del model
