#!/usr/bin/env python3
"""Profil par kernel : XENO vs torch (B=512, OMP=2)."""
import sys, time, ctypes, torch
sys.path.insert(0, ".")
import xeno_spear_torch as xt
from xeno_spear_torch import XenoLinear, _XenoLinearFn, _XenoLinearFn2, spear_swiglu

torch.set_num_threads(1)
B = 512

def timed(fn, n=30, warm=5):
    for _ in range(warm): fn()
    best = 1e9
    for _ in range(n):
        t0 = time.perf_counter(); fn(); dt = time.perf_counter() - t0
        best = min(best, dt)
    return best * 1e3

def profile_shape(rows, cols, label):
    torch.manual_seed(0)
    lin_g = XenoLinear(cols, rows)
    lin_u = XenoLinear(cols, rows)
    x = torch.randn(B, cols)
    dy = torch.randn(B, rows)

    lin_g._ensure_decoded(); lin_u._ensure_decoded()
    # xeno fwd (single)
    f = timed(lambda: _XenoLinearFn.apply(x, lin_g.weight, lin_g._w_cmp, lin_g._row_offsets, lin_g._w_f32))
    # xeno fwd2 (fused gate+up)
    f2 = timed(lambda: _XenoLinearFn2.apply(
        x, lin_g.weight, lin_g._w_cmp, lin_g._row_offsets,
        lin_u.weight, lin_u._w_cmp, lin_u._row_offsets,
        lin_g._w_f32, lin_u._w_f32))
    # xeno bwd (dx+dw)
    def bwd():
        y = _XenoLinearFn.apply(x, lin_g.weight, lin_g._w_cmp, lin_g._row_offsets, lin_g._w_f32)
        y.sum().backward()
    b = timed(bwd)
    # xeno bwd2 (fused pair)
    def bwd2():
        ya, yb = _XenoLinearFn2.apply(
            x, lin_g.weight, lin_g._w_cmp, lin_g._row_offsets,
            lin_u.weight, lin_u._w_cmp, lin_u._row_offsets,
            lin_g._w_f32, lin_u._w_f32)
        (ya.sum() + yb.sum()).backward()
    b2 = timed(bwd2)

    # torch
    wt = torch.randn(rows, cols)
    xt_ = x.detach().requires_grad_(True)
    tf = timed(lambda: torch.nn.functional.linear(x, wt))
    def tb():
        xx = x.detach().requires_grad_(True)
        y = torch.nn.functional.linear(xx, wt)
        y.sum().backward()
    tbwd = timed(tb)

    print(f"{label}: xeno fwd={f:.2f}ms fwd2(2x)={f2:.2f}ms bwd={b:.2f}ms bwd2(2x)={b2:.2f}ms"
          f" || torch fwd={tf:.2f} fwd+bwd={tbwd:.2f}")

profile_shape(1536, 512, "Linear 512->1536 @ B=512")
profile_shape(512, 1536, "Linear 1536->512 @ B=512")

# SwiGLU
n = 786432
g = torch.randn(512, 1536); u = torch.randn(512, 1536)
sf = timed(lambda: spear_swiglu(g, u))
def sb():
    gg = g.detach().requires_grad_(True); uu = u.detach().requires_grad_(True)
    spear_swiglu(gg, uu).sum().backward()
sbk = timed(sb)
def tfn():
    gg = g.detach().requires_grad_(True); uu = u.detach().requires_grad_(True)
    (torch.nn.functional.silu(gg) * uu).sum().backward()
tfk = timed(tfn)
print(f"SwiGLU n={n}: spear_fwd={sf:.3f} spear_bwd={sbk:.3f} | torch_fwd+bwd={tfk:.3f}")
