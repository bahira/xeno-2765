"""Low-end CPU operator-replacement benchmark on Qwen2.5-0.5B-Instruct.

Replaces real operations inside Qwen2.5-0.5B-Instruct one by one and combined:
  A. baseline          : exact PyTorch fp32
  B. +av2_rmsnorm      : replace all 49 Qwen2RMSNorm with fused AVX2 rsqrt+NR1
  C. +avx2_swiglu_pw8  : replace all 24 Qwen2MLP silu(gate)*up with fused AVX2 pw8
  D. +xeno_int8_8b     : replace nn.Linear with XENO fused C int8 8-row GEMV (xeno_int8_gemv.dll)
  E. combo_pw8         : XENO int8 8b + AVX2 RMSNorm + AVX2 SwiGLU pw8
  F. combo_fast        : XENO int8 8b + AVX2 RMSNorm + AVX2 SwiGLU fast (superspear 2-param)

Usage: python benchmarks/bench_qwen05b_lowend.py
"""
import ctypes
import os
import time
import types

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(4)
MID = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT = "Explain in two sentences why lossless compression helps deploy large language models."
HERE = os.path.dirname(os.path.abspath(__file__))

# --- Load fused AVX2 operator DLL (RMSNorm + SwiGLU) ---
act_lib = ctypes.CDLL(os.path.join(HERE, "xeno_spear_act.dll"))
act_lib.spear_swiglu_fast.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
act_lib.spear_swiglu_pw8.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
act_lib.spear_rmsnorm_avx2.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float
]

# --- Load XENO int8 GEMV DLL ---
gemv_dll = os.path.join(HERE, "xeno_int8_gemv.dll")
if not os.path.exists(gemv_dll):
    gemv_dll = os.path.join(HERE, "..", "xeno_int8_gemv.dll")
gemv_lib = ctypes.CDLL(os.path.abspath(gemv_dll))
P8 = ctypes.POINTER(ctypes.c_uint8)
PF = ctypes.POINTER(ctypes.c_float)
gemv_lib.xeno_int8_linear_m8b.argtypes = [P8, PF, PF, ctypes.c_int, ctypes.c_int, ctypes.c_int, PF]


class Int8Linear8b(nn.Module):
    def __init__(self, lin: nn.Linear):
        super().__init__()
        w = lin.weight.detach().float()
        mx = w.abs().amax(1, keepdim=True)
        sc = (mx / 127.0).clamp(min=1e-30)
        q = torch.round(w / sc).clamp(-127, 127)
        self.register_buffer("wq", (q.to(torch.int16) + 128).to(torch.uint8).contiguous())
        self.register_buffer("wsc", sc.squeeze(1).contiguous())
        self.bias = lin.bias.detach() if lin.bias is not None else None
        self.rows, self.cols = w.shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        xf = x.reshape(-1, shp[-1]).float().contiguous().numpy()
        M = xf.shape[0]
        out = np.empty((M, self.rows), dtype=np.float32)
        gemv_lib.xeno_int8_linear_m8b(
            self.wq.numpy().ctypes.data_as(P8),
            self.wsc.numpy().ctypes.data_as(PF),
            xf.ctypes.data_as(PF),
            M, self.cols, self.rows,
            out.ctypes.data_as(PF),
        )
        t = torch.from_numpy(out).reshape(*shp[:-1], self.rows)
        if self.bias is not None:
            t = t + self.bias
        return t


def patch_rmsnorm(model: nn.Module) -> int:
    count = 0
    for mod in model.modules():
        if mod.__class__.__name__ == "Qwen2RMSNorm":
            w_contig = mod.weight.detach().float().contiguous()
            eps = float(mod.variance_epsilon)

            def _fwd(self, hidden_states, _w=w_contig, _eps=eps):
                xc = hidden_states.float().contiguous()
                y = torch.empty_like(xc)
                d = xc.shape[-1]
                rows = xc.numel() // d
                act_lib.spear_rmsnorm_avx2(xc.data_ptr(), _w.data_ptr(), y.data_ptr(), rows, d, _eps)
                return y.to(hidden_states.dtype)

            mod.forward = types.MethodType(_fwd, mod)
            count += 1
    return count


def patch_swiglu(model: nn.Module, mode: str) -> int:
    cfn = act_lib.spear_swiglu_pw8 if mode == "pw8" else act_lib.spear_swiglu_fast
    count = 0
    for mod in model.modules():
        if mod.__class__.__name__ == "Qwen2MLP":
            def _fwd(self, x, _cfn=cfn):
                g = self.gate_proj(x).contiguous()
                u = self.up_proj(x).contiguous()
                out = torch.empty_like(g)
                _cfn(g.data_ptr(), u.data_ptr(), out.data_ptr(), g.numel())
                return self.down_proj(out)

            mod.forward = types.MethodType(_fwd, mod)
            count += 1
    return count


def patch_int8_linear(model: nn.Module, keep_lm_head_fp32: bool = False) -> int:
    count = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                if keep_lm_head_fp32 and child_name == "lm_head":
                    continue
                setattr(module, child_name, Int8Linear8b(child))
                count += 1
    return count


def measure(model, ids, n_gen=16):
    with torch.no_grad():
        model(ids)  # warmup
        t0 = time.perf_counter()
        logits = model(ids).logits
        pf = time.perf_counter() - t0
        t0 = time.perf_counter()
        out = model.generate(ids, max_new_tokens=n_gen, do_sample=False)
        gen_s = time.perf_counter() - t0
    return pf, n_gen / gen_s, logits, out


def main():
    tok = AutoTokenizer.from_pretrained(MID, local_files_only=True)
    ids = tok(PROMPT, return_tensors="pt").input_ids

    def load_fresh():
        return AutoModelForCausalLM.from_pretrained(
            MID, dtype=torch.float32, local_files_only=True
        ).eval()

    print(f"Model: {MID} | prompt_tokens={ids.shape[1]} | gen=16 tok | threads=4", flush=True)

    # A. Baseline
    m = load_fresh()
    pf0, ts0, logits0, out0 = measure(m, ids)
    print(f"A. baseline fp32        | prefill {pf0*1e3:7.1f} ms (1.00x) | gen {ts0:5.2f} tok/s (1.00x) | top-1 1.000 | relErr 0.000e+00", flush=True)
    print("   text:", tok.decode(out0[0, ids.shape[1]:], skip_special_tokens=True).replace("\n", " ")[:110], flush=True)
    del m

    configs = [
        ("B. +avx2_rmsnorm",     dict(rms=True,  swiglu=None,   int8=False)),
        ("C. +avx2_swiglu_pw8",  dict(rms=False, swiglu="pw8",  int8=False)),
        ("D. +xeno_int8_8b",     dict(rms=False, swiglu=None,   int8=True)),
        ("E. combo_pw8",         dict(rms=True,  swiglu="pw8",  int8=True)),
        ("F. combo_fast",        dict(rms=True,  swiglu="fast", int8=True)),
    ]

    for label, cfg in configs:
        m = load_fresh()
        if cfg["int8"]:
            patch_int8_linear(m, keep_lm_head_fp32=False)
        if cfg["rms"]:
            patch_rmsnorm(m)
        if cfg["swiglu"]:
            patch_swiglu(m, cfg["swiglu"])
        pf, ts, logits, out = measure(m, ids)
        d = logits - logits0
        top1 = (logits.argmax(-1) == logits0.argmax(-1)).float().mean().item()
        rel = d.abs().max().item() / logits0.abs().max().item()
        print(
            f"{label:<23s} | prefill {pf*1e3:7.1f} ms ({pf0/pf:4.2f}x) | "
            f"gen {ts:5.2f} tok/s ({ts/ts0:4.2f}x) | top-1 {top1:.3f} | relErr {rel:.3e}",
            flush=True,
        )
        print("   text:", tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).replace("\n", " ")[:110], flush=True)
        del m


if __name__ == "__main__":
    main()
