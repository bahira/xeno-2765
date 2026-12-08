"""Domain-restricted formula discovery: if a use only needs a small range of an
operator, optimise on that range instead of the full domain.

Collects the REAL input distribution of SiLU inside Qwen2.5-0.5B-Instruct (hooks
on every nn.SiLU during a real forward), reports its quantiles, then re-fits the
SPEAR-style fast forms on [-1,1], [-2,2], [-3,3], [-6,6] and on the central
99.9% of the real distribution, reporting RMSE and max error on each domain.

Usage: python bench_spear_domain.py
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MID = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MID, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32,
                                            local_files_only=True).eval()
text = ("The quick brown fox jumps over the lazy dog in the KV cache of a language model. " * 200)
ids = tok(text, return_tensors="pt").input_ids[:, :512]

collected = []
hooks = [m.register_forward_hook(lambda mod, i, o: collected.append(i[0].detach().flatten()))
         for m in model.modules() if isinstance(m, nn.SiLU)]
with torch.no_grad():
    model(ids)
for h in hooks:
    h.remove()
real = torch.cat(collected).numpy()
print(f"real SiLU inputs: {real.size} values, |x| p50 {np.median(np.abs(real)):.2f}, "
      f"p99 {np.percentile(np.abs(real), 99):.2f}, p99.9 {np.percentile(np.abs(real), 99.9):.2f}, "
      f"max {np.abs(real).max():.2f}")

fns = {"silu": F.silu, "gelu": F.gelu}


def fit_2p(y, X):
    A = np.stack([np.maximum(X, 0), np.ones_like(X)], 1)
    ab, *_ = np.linalg.lstsq(A, y, rcond=None)
    return A @ ab


def fit_hinge(y, X):
    r = np.maximum(X, 0)
    best = None
    for c in np.arange(-1.0, 5.01, 0.05):
        A = np.stack([r, np.maximum(X - c, 0), np.ones_like(X)], 1)
        abd, *_ = np.linalg.lstsq(A, y, rcond=None)
        m = np.abs(A @ abd - y).max()
        if best is None or m < best[0]:
            best = (m, A @ abd)
    return best[1]


def fit_pw(y, X, K=8):
    knots = np.linspace(X.min(), X.max(), K + 1)
    B = np.maximum(0, 1 - np.abs((X[:, None] - knots[None, :]) / (knots[1] - knots[0])))
    coef, *_ = np.linalg.lstsq(B, y, rcond=None)
    return B @ coef


lo999, hi999 = np.percentile(real, [0.05, 99.95])
for name, fn in fns.items():
    print(f"\n{name}:")
    for lo, hi in [(-1, 1), (-2, 2), (-3, 3), (-6, 6), (lo999, hi999)]:
        X = np.linspace(lo, hi, 200001).astype(np.float32)
        y = fn(torch.from_numpy(X)).numpy()
        e2 = fit_2p(y, X) - y
        eh = fit_hinge(y, X) - y
        ep = fit_pw(y, X) - y
        print(f"  [{lo:+.2f},{hi:+.2f}]  2p RMSE {np.sqrt((e2*e2).mean()):.3e} max {np.abs(e2).max():.3e} | "
              f"hinge max {np.abs(eh).max():.3e} | pw8 RMSE {np.sqrt((ep*ep).mean()):.3e} max {np.abs(ep).max():.3e}")
in_dom = np.abs(real) <= hi999
print(f"\n{100*in_dom.mean():.2f}% of real activations lie in the fitted range [{lo999:.2f},{hi999:.2f}]")
