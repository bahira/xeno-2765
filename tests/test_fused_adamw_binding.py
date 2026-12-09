"""Binding Python du fused AdamW + repack XENO-BF16 v3 : parite torch et vitesse.

Note: sous Python + torch, le DLL MinGW (libgomp) et le runtime OpenMP de torch
(libiomp) se marchent dessus - toujours lancer avec OMP_NUM_THREADS=1 pour ce
chemin, sinon le noyau est 10-50x plus lent (mesure: 5.9 s/step a 2 threads vs
120 ms a 1 thread, parite identique).

usage: OMP_NUM_THREADS=1 python tests/test_fused_adamw_binding.py
"""
import sys
import time
from pathlib import Path


import pytest  # noqa: E402
pytest.importorskip("numpy")
pytest.importorskip("torch")
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xeno_spear_torch import fused_adamw_repack  # noqa: E402

torch.manual_seed(0)
rows, cols = 3072, 1024
n = rows * cols
w = (torch.randn(rows, cols) * 0.02).contiguous()
g = (torch.randn(rows, cols) * 0.001).contiguous()
m = torch.zeros_like(w)
v = torch.zeros_like(w)
w_ref, m_ref, v_ref = w.clone(), m.clone(), v.clone()

lr, b1, b2, eps, wd = 3e-4, 0.9, 0.999, 1e-8, 0.01
steps = 5

t0 = time.perf_counter()
for s in range(1, steps + 1):
    m_ref.mul_(b1).add_(g, alpha=1 - b1)
    v_ref.mul_(b2).addcmul_(g, g, value=1 - b2)
    bc1, bc2 = 1 - b1 ** s, 1 - b2 ** s
    w_ref.mul_(1 - lr * wd).addcdiv_(m_ref, (v_ref / bc2).sqrt().add_(eps), value=-lr / bc1)
    _ = w_ref.to(torch.bfloat16)
t_torch = (time.perf_counter() - t0) / steps

t0 = time.perf_counter()
cmp_bytes = 0
for s in range(1, steps + 1):
    cmp_bytes, dst, off = fused_adamw_repack(w, m, v, g, lr, b1, b2, eps, wd, s)
t_fused = (time.perf_counter() - t0) / steps

err = (w - w_ref).abs().max().item()
raw = n * 2
print(f"parite poids      : max_abs_err = {err:.3e}  {'PASS' if err < 1e-6 else 'FAIL'}")
print(f"taille compressee : {cmp_bytes} B / {raw} B = {100 * cmp_bytes / raw:.2f}%")
print(f"torch AdamW+cast  : {1e3 * t_torch:.3f} ms/step")
print(f"XENO fused C      : {1e3 * t_fused:.3f} ms/step ({t_torch / t_fused:.2f}x)")
assert err < 1e-6 and cmp_bytes < raw
