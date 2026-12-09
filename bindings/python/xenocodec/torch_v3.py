import ctypes
import os
import platform
import subprocess
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn

_LIB_V3 = None


def load_xeno_v3_lib() -> ctypes.CDLL:
    global _LIB_V3
    if _LIB_V3 is not None:
        return _LIB_V3

    here = Path(__file__).resolve().parent
    is_win = platform.system() == "Windows"
    ext = ".dll" if is_win else ".so"
    # CMake on Windows/MinGW may emit either libxeno_spear_v3.dll or xeno_spear_v3.dll
    candidates = [here / f"libxeno_spear_v3{ext}", here / f"xeno_spear_v3{ext}"]
    lib_path = next((p for p in candidates if p.exists()), candidates[0])

    # Fallback JIT compilation for standalone execution outside CMake
    src_candidates = [
        here.parents[2] / "core" / "bf16" / "xeno_bf16_v3.c",
        here / "xeno_spear_core_v3.c",
    ]
    src = next((p for p in src_candidates if p.exists()), None)

    no_jit = os.environ.get("XENO_NO_JIT_BUILD", "0") == "1"
    extra_srcs = []
    if src is not None:
        for name in ("xeno_tans11_storage.c", "xeno_loopkv_v2.c"):
            cand = src.parent / name
            if cand.exists():
                extra_srcs.append(cand)
    all_srcs = ([src] + extra_srcs) if src is not None else []
    newest_mtime = max((p.stat().st_mtime for p in all_srcs), default=0.0)
    need_build = (not lib_path.exists()) or (
        not no_jit and bool(all_srcs) and newest_mtime > lib_path.stat().st_mtime
    )
    if need_build:
        if no_jit or src is None:
            raise FileNotFoundError(
                f"Prebuilt shared library not found at {lib_path} (XENO_NO_JIT_BUILD={no_jit})"
            )
        cmd = ["gcc", "-O3", "-mavx2", "-mfma", "-fopenmp", "-shared", "-std=c99", "-Wall", "-Wextra"]
        if not is_win:
            cmd.append("-fPIC")
        cmd += ["-I", str(src.parent)] + [str(p) for p in all_srcs] + ["-lm", "-o", str(lib_path)]
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(lib_path))
    vp, sz, ci, cf = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_float

    lib.xeno_v3_pack_bf16.argtypes = [vp, sz, sz, vp, vp, vp]
    lib.xeno_v3_pack_bf16.restype = sz
    lib.xeno_v3_unpack_bf16.argtypes = [vp, vp, sz, sz, vp]
    lib.xeno_v3_unpack_bf16.restype = None
    lib.xeno_v3_unpack_bf16_nt.argtypes = [vp, vp, sz, sz, vp]
    lib.xeno_v3_unpack_bf16_nt.restype = None
    lib.xeno_v3_linear_fwd.argtypes = [vp, vp, vp, vp, sz, sz, sz]
    lib.xeno_v3_linear_fwd.restype = None
    lib.xeno_v3_linear_bwd_dx.argtypes = [vp, vp, vp, vp, sz, sz, sz, ci]
    lib.xeno_v3_linear_bwd_dx.restype = None
    lib.xeno_v3_linear_bwd_dw.argtypes = [vp, vp, vp, sz, sz, sz]
    lib.xeno_v3_linear_bwd_dw.restype = None
    lib.spear_swiglu_fwd.argtypes = [vp, vp, vp, sz]
    lib.spear_swiglu_fwd.restype = None
    lib.spear_swiglu_bwd.argtypes = [vp, vp, vp, vp, vp, sz]
    lib.spear_swiglu_bwd.restype = None
    lib.spear_rmsnorm_avx2.argtypes = [vp, vp, vp, sz, sz, cf]
    lib.spear_rmsnorm_avx2.restype = None
    lib.spear_softmax_avx2.argtypes = [vp, vp, sz, sz]
    lib.spear_softmax_avx2.restype = None
    lib.xeno_v3_adamw_repack_fused.argtypes = [vp, vp, vp, vp, vp, vp, sz, sz, cf, cf, cf, cf, cf, cf, cf]
    lib.xeno_v3_adamw_repack_fused.restype = sz
    lib.xeno_detect_isa.argtypes = []
    lib.xeno_detect_isa.restype = ci
    lib.xeno_isa_name.argtypes = [ci]
    lib.xeno_isa_name.restype = ctypes.c_char_p
    lib.xeno_v3_crc32.argtypes = [vp, sz]
    lib.xeno_v3_crc32.restype = ctypes.c_uint32
    lib.spear_mhc_sinkhorn_4x4_avx2.argtypes = [vp, vp, sz, ci]
    lib.spear_mhc_sinkhorn_4x4_avx2.restype = None
    lib.xeno_v3_unpack_pages_bf16.argtypes = [vp, vp, vp, sz, sz, vp]
    lib.xeno_v3_unpack_pages_bf16.restype = None
    lib.xeno_v3_pack_xor_delta_bf16.argtypes = [vp, vp, sz, sz, vp, vp, vp]
    lib.xeno_v3_pack_xor_delta_bf16.restype = sz
    lib.xeno_v3_unpack_xor_delta_bf16.argtypes = [vp, vp, vp, sz, sz, vp]
    lib.xeno_v3_unpack_xor_delta_bf16.restype = None
    lib.xeno_v3_storage_bound.argtypes = [sz]
    lib.xeno_v3_storage_bound.restype = sz
    lib.xeno_v3_pack_bf16_storage.argtypes = [vp, sz, vp, sz]
    lib.xeno_v3_pack_bf16_storage.restype = sz
    lib.xeno_v3_unpack_bf16_storage.argtypes = [vp, sz, vp, sz]
    lib.xeno_v3_unpack_bf16_storage.restype = ci
    lib.spear_exp_pareto_fast_f32.argtypes = [vp, vp, sz]
    lib.spear_exp_pareto_fast_f32.restype = None
    lib.spear_exp_pareto_prec_f32.argtypes = [vp, vp, sz]
    lib.spear_exp_pareto_prec_f32.restype = None

    _LIB_V3 = lib
    return lib


class _XenoV3LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, w_cmp: torch.Tensor, row_offsets: torch.Tensor):
        lib = load_xeno_v3_lib()
        orig_shape = x.shape[:-1]
        in_features = x.shape[-1]
        out_features = weight.shape[0]
        x_2d = x.detach().contiguous().view(-1, in_features)
        if x_2d.dtype != torch.float32:
            x_2d = x_2d.float()
        batch = x_2d.shape[0]
        y_2d = torch.empty((batch, out_features), dtype=torch.float32)

        lib.xeno_v3_linear_fwd(
            w_cmp.data_ptr(), row_offsets.data_ptr(),
            x_2d.data_ptr(), y_2d.data_ptr(),
            batch, out_features, in_features,
        )
        ctx.save_for_backward(x_2d, w_cmp, row_offsets)
        ctx.dims = (out_features, in_features, orig_shape)
        return y_2d.view(*orig_shape, out_features)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        lib = load_xeno_v3_lib()
        x_2d, w_cmp, row_offsets = ctx.saved_tensors
        out_features, in_features, orig_shape = ctx.dims
        dy_2d = grad_output.detach().contiguous().view(-1, out_features)
        if dy_2d.dtype != torch.float32:
            dy_2d = dy_2d.float()
        batch = dy_2d.shape[0]

        dx_2d = torch.empty((batch, in_features), dtype=torch.float32)
        dw = torch.empty((out_features, in_features), dtype=torch.float32)
        lib.xeno_v3_linear_bwd_dx(
            w_cmp.data_ptr(), row_offsets.data_ptr(),
            dy_2d.data_ptr(), dx_2d.data_ptr(),
            batch, out_features, in_features, 0,
        )
        lib.xeno_v3_linear_bwd_dw(
            dy_2d.data_ptr(), x_2d.data_ptr(), dw.data_ptr(),
            batch, out_features, in_features,
        )
        return dx_2d.view(*orig_shape, in_features), dw, None, None


class _SpearV3SwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g: torch.Tensor, u: torch.Tensor):
        lib = load_xeno_v3_lib()
        gc = g.detach().contiguous().float()
        uc = u.detach().contiguous().float()
        h = torch.empty_like(gc)
        lib.spear_swiglu_fwd(gc.data_ptr(), uc.data_ptr(), h.data_ptr(), gc.numel())
        ctx.save_for_backward(gc, uc)
        return h

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        lib = load_xeno_v3_lib()
        gc, uc = ctx.saved_tensors
        dh = grad_output.detach().contiguous().float()
        dg = torch.empty_like(gc)
        du = torch.empty_like(uc)
        lib.spear_swiglu_bwd(gc.data_ptr(), uc.data_ptr(), dh.data_ptr(), dg.data_ptr(), du.data_ptr(), gc.numel())
        return dg, du


def spear_v3_swiglu(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return _SpearV3SwiGLUFn.apply(g, u)


class XenoV3Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.float32))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

        n_full_blk = in_features // 256
        rem = in_features % 256
        max_row_bytes = n_full_blk * 513 + rem * 2 + 32
        self.register_buffer("_w_cmp", torch.empty(out_features * max_row_bytes, dtype=torch.uint8), persistent=False)
        self.register_buffer("_row_offsets", torch.empty(out_features + 1, dtype=torch.int64), persistent=False)
        self.register_buffer("_row_sizes", torch.empty(out_features, dtype=torch.int64), persistent=False)
        self.compressed_bytes: int = 0
        self.raw_bf16_bytes: int = out_features * in_features * 2
        self.repack()

    @torch.no_grad()
    def repack(self) -> int:
        lib = load_xeno_v3_lib()
        w_bf16 = self.weight.detach().to(torch.bfloat16).contiguous()
        self.compressed_bytes = int(
            lib.xeno_v3_pack_bf16(
                w_bf16.data_ptr(), self.out_features, self.in_features,
                self._w_cmp.data_ptr(), self._row_offsets.data_ptr(), self._row_sizes.data_ptr(),
            )
        )
        return self.compressed_bytes

    @torch.no_grad()
    def verify_bit_exact(self) -> bool:
        lib = load_xeno_v3_lib()
        w_bf16 = self.weight.detach().to(torch.bfloat16).contiguous()
        w_dec = torch.empty_like(w_bf16)
        lib.xeno_v3_unpack_bf16(
            self._w_cmp.data_ptr(), self._row_offsets.data_ptr(),
            self.out_features, self.in_features, w_dec.data_ptr(),
        )
        return bool(torch.equal(w_bf16.view(torch.int16), w_dec.view(torch.int16)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _XenoV3LinearFn.apply(x, self.weight, self._w_cmp, self._row_offsets)


class XenoV3SpearSwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = XenoV3Linear(d_model, d_ff)
        self.w_up = XenoV3Linear(d_model, d_ff)
        self.w_down = XenoV3Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(spear_v3_swiglu(self.w_gate(x), self.w_up(x)))


def repack_all_xeno_v3(module: nn.Module) -> Tuple[int, int]:
    cmp_tot, raw_tot = 0, 0
    for m in module.modules():
        if isinstance(m, XenoV3Linear):
            cmp_tot += m.repack()
            raw_tot += m.raw_bf16_bytes
    return cmp_tot, raw_tot


def verify_all_xeno_v3_bit_exact(module: nn.Module) -> bool:
    return all(m.verify_bit_exact() for m in module.modules() if isinstance(m, XenoV3Linear))


def detect_isa() -> str:
    lib = load_xeno_v3_lib()
    isa_id = int(lib.xeno_detect_isa())
    name = lib.xeno_isa_name(isa_id)
    return name.decode("utf-8") if isinstance(name, (bytes, bytearray)) else str(name)


def spear_rmsnorm(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    lib = load_xeno_v3_lib()
    orig_shape = x.shape
    dim = orig_shape[-1]
    x_2d = x.detach().to(torch.float32).contiguous().view(-1, dim)
    g_1d = gamma.detach().to(torch.float32).contiguous().view(dim)
    y_2d = torch.empty_like(x_2d)
    lib.spear_rmsnorm_avx2(x_2d.data_ptr(), g_1d.data_ptr(), y_2d.data_ptr(), x_2d.shape[0], dim, float(eps))
    return y_2d.view(orig_shape)


def spear_softmax(x: torch.Tensor) -> torch.Tensor:
    lib = load_xeno_v3_lib()
    orig_shape = x.shape
    dim = orig_shape[-1]
    x_2d = x.detach().to(torch.float32).contiguous().view(-1, dim)
    y_2d = torch.empty_like(x_2d)
    lib.spear_softmax_avx2(x_2d.data_ptr(), y_2d.data_ptr(), x_2d.shape[0], dim)
    return y_2d.view(orig_shape)


def spear_mhc_sinkhorn(h: torch.Tensor, iters: int = 20) -> torch.Tensor:
    """DeepSeek mHC Birkhoff-polytope projection on (*, 4, 4) float32 tensors via SPEAR AVX2."""
    if h.ndim < 2 or h.shape[-2:] != (4, 4):
        raise ValueError(f"spear_mhc_sinkhorn expects shape (*, 4, 4), got {tuple(h.shape)}")
    lib = load_xeno_v3_lib()
    orig_shape = h.shape
    h_3d = h.detach().to(torch.float32).contiguous().view(-1, 4, 4)
    out_3d = torch.empty_like(h_3d)
    lib.spear_mhc_sinkhorn_4x4_avx2(h_3d.data_ptr(), out_3d.data_ptr(), h_3d.shape[0], int(iters))
    return out_3d.view(orig_shape)


def pack_bf16_storage(tensor: torch.Tensor) -> bytes:
    """Pack a bfloat16 tensor into bit-exact XNS1 zero-aware tANS-11 storage (~66.3%)."""
    lib = load_xeno_v3_lib()
    t = tensor.detach().to(torch.bfloat16).contiguous().view(-1)
    n = int(t.numel())
    cap = int(lib.xeno_v3_storage_bound(n))
    buf = torch.empty(cap, dtype=torch.uint8)
    clen = int(lib.xeno_v3_pack_bf16_storage(t.data_ptr(), n, buf.data_ptr(), cap))
    if clen == 0:
        raise RuntimeError("xeno_v3_pack_bf16_storage failed")
    return bytes(buf[:clen].tolist())


def unpack_bf16_storage(data: bytes, shape: Tuple[int, ...]) -> torch.Tensor:
    """Unpack an XNS1 zero-aware tANS-11 storage payload with CRC32 verification."""
    lib = load_xeno_v3_lib()
    n = 1
    for d in shape:
        n *= int(d)
    src = torch.frombuffer(bytearray(data), dtype=torch.uint8)
    out = torch.empty(n, dtype=torch.bfloat16)
    rc = int(lib.xeno_v3_unpack_bf16_storage(src.data_ptr(), len(data), out.data_ptr(), n))
    if rc != 0:
        raise ValueError(f"xeno_v3_unpack_bf16_storage failed with error code {rc}")
    return out.view(*shape)


def spear_exp_pareto_fast(x: torch.Tensor) -> torch.Tensor:
    """Asymmetric-Pareto upper envelope exp(x) >= e^x on [-28, 0] (6 ALU, OOD-safe)."""
    lib = load_xeno_v3_lib()
    xf = x.detach().to(torch.float32).contiguous()
    yf = torch.empty_like(xf)
    lib.spear_exp_pareto_fast_f32(xf.data_ptr(), yf.data_ptr(), xf.numel())
    return yf


def spear_exp_pareto_prec(x: torch.Tensor) -> torch.Tensor:
    """Rational Pareto exp(x) = (1 + t + t^2/2 + t^3/6)^(-8) (9 ALU, monotone -> 0)."""
    lib = load_xeno_v3_lib()
    xf = x.detach().to(torch.float32).contiguous()
    yf = torch.empty_like(xf)
    lib.spear_exp_pareto_prec_f32(xf.data_ptr(), yf.data_ptr(), xf.numel())
    return yf


