import ctypes
import os
import platform
import subprocess
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn

_LIB_CACHE = None


def load_xeno_spear_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    here = Path(__file__).resolve().parent
    src = here / "xeno_spear_core.c"
    is_win = platform.system() == "Windows"
    ext = ".dll" if is_win else ".so"
    lib_path = here / f"libxeno_spear{ext}"

    need_build = (not lib_path.exists()) or (
        src.exists() and src.stat().st_mtime > lib_path.stat().st_mtime
    )
    if need_build:
        if not src.exists():
            raise FileNotFoundError(f"Source C introuvable : {src}")
        cmd = [
            "gcc", "-O3", "-march=native", "-fopenmp", "-shared",
            "-std=c99", "-Wall", "-Wextra",
        ]
        if not is_win:
            cmd.append("-fPIC")
        cmd += [str(src), "-lm", "-o", str(lib_path)]
        print(f"[XENO-SPEAR] Compilation : {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(lib_path))
    c_void_p = ctypes.c_void_p
    c_size_t = ctypes.c_size_t
    c_int = ctypes.c_int

    lib.xeno_pack_bf16.argtypes = [c_void_p, c_size_t, c_size_t, c_void_p, c_void_p, c_void_p]
    lib.xeno_pack_bf16.restype = c_size_t

    lib.xeno_unpack_bf16.argtypes = [c_void_p, c_void_p, c_size_t, c_size_t, c_void_p]
    lib.xeno_unpack_bf16.restype = None

    lib.xeno_unpack_f32.argtypes = [c_void_p, c_void_p, c_size_t, c_size_t, c_void_p]
    lib.xeno_unpack_f32.restype = None

    lib.xeno_linear_fwd.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_size_t, c_size_t, c_size_t,
                                    c_void_p]
    lib.xeno_linear_fwd.restype = None

    lib.xeno_linear_bwd_dx.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_size_t, c_size_t, c_size_t, c_int,
                                       c_void_p]
    lib.xeno_linear_bwd_dx.restype = None

    lib.xeno_linear_bwd_dw.argtypes = [c_void_p, c_void_p, c_void_p, c_size_t, c_size_t, c_size_t]
    lib.xeno_linear_bwd_dw.restype = None

    lib.xeno_linear_fwd2.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p,
                                     c_void_p, c_void_p, c_void_p,
                                     c_size_t, c_size_t, c_size_t,
                                     c_void_p, c_void_p]
    lib.xeno_linear_fwd2.restype = None

    lib.xeno_linear_bwd2.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p,
                                     c_void_p, c_void_p, c_void_p,
                                     c_void_p, c_void_p, c_void_p,
                                     c_size_t, c_size_t, c_size_t,
                                     c_void_p, c_void_p]
    lib.xeno_linear_bwd2.restype = None

    lib.spear_swiglu_fwd.argtypes = [c_void_p, c_void_p, c_void_p, c_size_t]
    lib.spear_swiglu_fwd.restype = None

    lib.spear_swiglu_bwd.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_size_t]
    lib.spear_swiglu_bwd.restype = None

    _LIB_CACHE = lib
    return lib


class _XenoLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, w_cmp: torch.Tensor, row_offsets: torch.Tensor,
                w_f32: torch.Tensor):
        lib = load_xeno_spear_lib()
        orig_shape = x.shape[:-1]
        in_features = x.shape[-1]
        out_features = weight.shape[0]

        x_2d = x.detach().contiguous().view(-1, in_features)
        if x_2d.dtype != torch.float32:
            x_2d = x_2d.float()
        batch = x_2d.shape[0]
        y_2d = torch.empty((batch, out_features), dtype=torch.float32)

        lib.xeno_linear_fwd(
            w_cmp.data_ptr(), row_offsets.data_ptr(),
            x_2d.data_ptr(), y_2d.data_ptr(),
            batch, out_features, in_features,
            w_f32.data_ptr(),
        )

        ctx.save_for_backward(x_2d, w_cmp, row_offsets, w_f32)
        ctx.dims = (out_features, in_features, orig_shape)
        return y_2d.view(*orig_shape, out_features)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        lib = load_xeno_spear_lib()
        x_2d, w_cmp, row_offsets, w_f32 = ctx.saved_tensors
        out_features, in_features, orig_shape = ctx.dims

        dy_2d = grad_output.detach().contiguous().view(-1, out_features)
        if dy_2d.dtype != torch.float32:
            dy_2d = dy_2d.float()
        batch = dy_2d.shape[0]

        dx_2d = torch.empty((batch, in_features), dtype=torch.float32)
        dw = torch.empty((out_features, in_features), dtype=torch.float32)

        lib.xeno_linear_bwd_dx(
            w_cmp.data_ptr(), row_offsets.data_ptr(),
            dy_2d.data_ptr(), dx_2d.data_ptr(),
            batch, out_features, in_features, 0,
            w_f32.data_ptr(),
        )
        lib.xeno_linear_bwd_dw(
            dy_2d.data_ptr(), x_2d.data_ptr(), dw.data_ptr(),
            batch, out_features, in_features,
        )
        return dx_2d.view(*orig_shape, in_features), dw, None, None, None


class _XenoLinearFn2(torch.autograd.Function):
    """Forward fusionne de deux linears de meme forme (gate+up) :
    x est charge une seule fois, un seul hop autograd pour les deux."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, wA: torch.Tensor, cmpA: torch.Tensor, offA: torch.Tensor,
                wB: torch.Tensor, cmpB: torch.Tensor, offB: torch.Tensor,
                w_f32A: torch.Tensor, w_f32B: torch.Tensor):
        lib = load_xeno_spear_lib()
        orig_shape = x.shape[:-1]
        in_features = x.shape[-1]
        out_features = wA.shape[0]

        x_2d = x.detach().contiguous().view(-1, in_features)
        if x_2d.dtype != torch.float32:
            x_2d = x_2d.float()
        batch = x_2d.shape[0]
        yA = torch.empty((batch, out_features), dtype=torch.float32)
        yB = torch.empty((batch, out_features), dtype=torch.float32)

        lib.xeno_linear_fwd2(
            cmpA.data_ptr(), offA.data_ptr(),
            cmpB.data_ptr(), offB.data_ptr(),
            x_2d.data_ptr(), yA.data_ptr(), yB.data_ptr(),
            batch, out_features, in_features,
            w_f32A.data_ptr(), w_f32B.data_ptr(),
        )

        ctx.save_for_backward(x_2d, cmpA, offA, cmpB, offB, w_f32A, w_f32B)
        ctx.dims = (out_features, in_features, orig_shape)
        return yA.view(*orig_shape, out_features), yB.view(*orig_shape, out_features)

    @staticmethod
    def backward(ctx, grad_A: torch.Tensor, grad_B: torch.Tensor):
        lib = load_xeno_spear_lib()
        x_2d, cmpA, offA, cmpB, offB, w_f32A, w_f32B = ctx.saved_tensors
        out_features, in_features, orig_shape = ctx.dims

        if grad_A is None:
            grad_A = torch.zeros_like(x_2d[:, :out_features])
        if grad_B is None:
            grad_B = torch.zeros_like(x_2d[:, :out_features])
        dyA = grad_A.detach().contiguous().view(-1, out_features)
        dyB = grad_B.detach().contiguous().view(-1, out_features)
        if dyA.dtype != torch.float32:
            dyA = dyA.float()
        if dyB.dtype != torch.float32:
            dyB = dyB.float()
        batch = dyA.shape[0]

        dx = torch.empty((batch, in_features), dtype=torch.float32)
        dwA = torch.empty((out_features, in_features), dtype=torch.float32)
        dwB = torch.empty((out_features, in_features), dtype=torch.float32)

        lib.xeno_linear_bwd2(
            cmpA.data_ptr(), offA.data_ptr(),
            cmpB.data_ptr(), offB.data_ptr(),
            dyA.data_ptr(), dyB.data_ptr(), x_2d.data_ptr(),
            dx.data_ptr(), dwA.data_ptr(), dwB.data_ptr(),
            batch, out_features, in_features,
            w_f32A.data_ptr(), w_f32B.data_ptr(),
        )
        return (dx.view(*orig_shape, in_features), dwA, None, None,
                dwB, None, None, None, None)


class _SpearSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g: torch.Tensor, u: torch.Tensor):
        lib = load_xeno_spear_lib()
        gc = g.detach().contiguous()
        uc = u.detach().contiguous()
        if gc.dtype != torch.float32:
            gc = gc.float()
        if uc.dtype != torch.float32:
            uc = uc.float()
        h = torch.empty_like(gc)
        lib.spear_swiglu_fwd(gc.data_ptr(), uc.data_ptr(), h.data_ptr(), gc.numel())
        ctx.save_for_backward(gc, uc)
        return h

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        lib = load_xeno_spear_lib()
        gc, uc = ctx.saved_tensors
        dh = grad_output.detach().contiguous()
        if dh.dtype != torch.float32:
            dh = dh.float()
        dg = torch.empty_like(gc)
        du = torch.empty_like(uc)
        lib.spear_swiglu_bwd(
            gc.data_ptr(), uc.data_ptr(), dh.data_ptr(),
            dg.data_ptr(), du.data_ptr(), gc.numel(),
        )
        return dg, du


def spear_swiglu(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return _SpearSwiGLUFn.apply(g, u)


class XenoLinear(nn.Module):
    """Couche Linear drop-in avec poids master FP32 (AdamW) + flux compressé XENO-BF16 v2."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.float32))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

        # Capacité pire cas : 1B header + 512B par bloc de 256 + tail brut
        n_full_blk = in_features // 256
        rem = in_features % 256
        max_row_bytes = n_full_blk * 513 + rem * 2 + 32
        self.register_buffer("_w_cmp", torch.empty(out_features * max_row_bytes, dtype=torch.uint8), persistent=False)
        self.register_buffer("_row_offsets", torch.empty(out_features + 1, dtype=torch.int64), persistent=False)
        self.register_buffer("_row_sizes", torch.empty(out_features, dtype=torch.int64), persistent=False)
        self.compressed_bytes: int = 0
        self.raw_bf16_bytes: int = out_features * in_features * 2
        self._w_f32 = None          # cache de poids decodes (fp32)
        self._dec_valid = False
        self.repack()

    @torch.no_grad()
    def repack(self) -> int:
        lib = load_xeno_spear_lib()
        w_bf16 = self.weight.detach().to(torch.bfloat16).contiguous()
        self.compressed_bytes = int(
            lib.xeno_pack_bf16(
                w_bf16.data_ptr(), self.out_features, self.in_features,
                self._w_cmp.data_ptr(), self._row_offsets.data_ptr(), self._row_sizes.data_ptr(),
            )
        )
        self._dec_valid = False
        return self.compressed_bytes

    def _ensure_decoded(self) -> None:
        """Decode cmp -> f32 une fois par version de poids (bit-identique a l'in-kernel)."""
        if self._dec_valid:
            return
        lib = load_xeno_spear_lib()
        if self._w_f32 is None:
            self._w_f32 = torch.empty(self.out_features, self.in_features, dtype=torch.float32)
        lib.xeno_unpack_f32(
            self._w_cmp.data_ptr(), self._row_offsets.data_ptr(),
            self.out_features, self.in_features, self._w_f32.data_ptr(),
        )
        self._dec_valid = True

    @torch.no_grad()
    def verify_bit_exact(self) -> bool:
        lib = load_xeno_spear_lib()
        w_bf16 = self.weight.detach().to(torch.bfloat16).contiguous()
        w_dec = torch.empty_like(w_bf16)
        lib.xeno_unpack_bf16(
            self._w_cmp.data_ptr(), self._row_offsets.data_ptr(),
            self.out_features, self.in_features, w_dec.data_ptr(),
        )
        return bool(torch.equal(w_bf16.view(torch.int16), w_dec.view(torch.int16)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._ensure_decoded()
        return _XenoLinearFn.apply(x, self.weight, self._w_cmp, self._row_offsets, self._w_f32)


class XenoSpearSwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = XenoLinear(d_model, d_ff)
        self.w_up = XenoLinear(d_model, d_ff)
        self.w_down = XenoLinear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.w_gate._ensure_decoded()
        self.w_up._ensure_decoded()
        g, u = _XenoLinearFn2.apply(
            x,
            self.w_gate.weight, self.w_gate._w_cmp, self.w_gate._row_offsets,
            self.w_up.weight, self.w_up._w_cmp, self.w_up._row_offsets,
            self.w_gate._w_f32, self.w_up._w_f32,
        )
        h = spear_swiglu(g, u)
        return self.w_down(h)


def repack_all_xeno(module: nn.Module) -> Tuple[int, int]:
    """Re-packe toutes les couches XenoLinear après optimizer.step() et renvoie (cmp_bytes, raw_bytes)."""
    cmp_tot, raw_tot = 0, 0
    for m in module.modules():
        if isinstance(m, XenoLinear):
            cmp_tot += m.repack()
            raw_tot += m.raw_bf16_bytes
    return cmp_tot, raw_tot


def verify_all_xeno_bit_exact(module: nn.Module) -> bool:
    return all(m.verify_bit_exact() for m in module.modules() if isinstance(m, XenoLinear))
