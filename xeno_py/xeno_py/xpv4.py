"""ctypes bindings to the native XPv4 exact pruned vector engine (core/xeno_xpv4.h).

Provides zero-copy NumPy float32 interop for:
  - Exact Top-K / O1 retrieval (gamma=0 IP, gamma=1 isometric L2/RBF)
  - Exact Two-Pass Thermal Window O2 Softmax (E_beta[V], ln Z, S, N_eff)
  - Parametric Dinkelbach Fractional Lifting
  - Zero-rebuild Active-Mask Sub-Query Marginalization
"""
import ctypes
import os
import shutil
import sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
_LIBNAME = "xeno_xpv4.dll" if sys.platform == "win32" else "libxeno_xpv4.so"
_DLL_DIR_HANDLES = []
_LIB_CACHE = None


class XPv4Stats(ctypes.Structure):
    _fields_ = [
        ("pages_total", ctypes.c_uint64),
        ("pages_opened", ctypes.c_uint64),
        ("chunks_total", ctypes.c_uint64),
        ("chunks_opened", ctypes.c_uint64),
        ("vecs_evaluated", ctypes.c_uint64),
    ]

    def to_dict(self, n=None):
        d = {
            "pages_total": int(self.pages_total),
            "pages_opened": int(self.pages_opened),
            "chunks_total": int(self.chunks_total),
            "chunks_opened": int(self.chunks_opened),
            "vecs_evaluated": int(self.vecs_evaluated),
        }
        if n and n > 0:
            d["prune_ratio"] = max(0.0, 1.0 - float(self.vecs_evaluated) / float(n))
        return d


class XPv4SoftmaxResult(ctypes.Structure):
    _fields_ = [
        ("m_star", ctypes.c_float),
        ("best_idx", ctypes.c_uint32),
        ("ln_z", ctypes.c_double),
        ("entropy", ctypes.c_double),
        ("n_eff", ctypes.c_double),
        ("surviving_vecs", ctypes.c_uint64),
    ]


class XPv4DinkelbachResult(ctypes.Structure):
    _fields_ = [
        ("best_idx", ctypes.c_uint32),
        ("best_ratio", ctypes.c_double),
        ("iterations", ctypes.c_int),
    ]


def _candidates():
    for d in (
        os.path.join(_HERE, "_build"),
        _HERE,
        os.path.join(_REPO, "core"),
    ):
        p = os.path.join(d, _LIBNAME)
        if os.path.exists(p):
            yield p


def _ensure_win_dll_dirs(lib_path):
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    dirs = [os.path.dirname(os.path.abspath(lib_path))]
    gcc_path = shutil.which("gcc")
    if gcc_path:
        dirs.append(os.path.dirname(os.path.abspath(gcc_path)))
    for d in dirs:
        if os.path.isdir(d):
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(d))
            except OSError:
                pass


def load_xpv4_lib():
    """Load and configure the native xeno_xpv4 shared library (cached)."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    lib_path = next(iter(_candidates()), None)
    if lib_path is None:
        raise FileNotFoundError(
            f"{_LIBNAME} not found in package or repo core/ directory. "
            "Compile with: gcc -O3 -march=native -ffp-contract=off -fopenmp "
            "-Wall -Wextra -Werror -std=c99 -shared -Icore core/xeno_xpv4_dll.c "
            "-o core/xeno_xpv4.dll -lm"
        )

    _ensure_win_dll_dirs(lib_path)
    try:
        lib = ctypes.CDLL(lib_path)
    except OSError:
        if sys.platform == "win32":
            lib = ctypes.CDLL(lib_path, winmode=0)
        else:
            raise

    c_void_p = ctypes.c_void_p
    c_int = ctypes.c_int
    c_uint32 = ctypes.c_uint32
    c_float = ctypes.c_float
    c_double = ctypes.c_double

    lib.xpv4_create.argtypes = [c_void_p, c_uint32, c_uint32]
    lib.xpv4_create.restype = c_void_p

    lib.xpv4_free.argtypes = [c_void_p]
    lib.xpv4_free.restype = None

    lib.xpv4_topk.argtypes = [
        c_void_p,
        c_void_p,
        c_int,
        c_int,
        c_float,
        c_void_p,
        c_void_p,
        ctypes.POINTER(XPv4Stats),
    ]
    lib.xpv4_topk.restype = c_int

    lib.xpv4_softmax_o2.argtypes = [
        c_void_p,
        c_void_p,
        c_void_p,
        c_uint32,
        c_double,
        c_double,
        c_int,
        c_float,
        c_void_p,
        ctypes.POINTER(XPv4SoftmaxResult),
        ctypes.POINTER(XPv4Stats),
    ]
    lib.xpv4_softmax_o2.restype = c_int

    lib.xpv4_dinkelbach.argtypes = [
        c_void_p,
        c_void_p,
        c_void_p,
        c_double,
        c_int,
        ctypes.POINTER(XPv4DinkelbachResult),
        ctypes.POINTER(XPv4Stats),
    ]
    lib.xpv4_dinkelbach.restype = c_int

    lib.xpv4_masked_topk.argtypes = [
        c_void_p,
        c_void_p,
        c_void_p,
        c_int,
        c_int,
        c_float,
        c_void_p,
        c_void_p,
        ctypes.POINTER(XPv4Stats),
    ]
    lib.xpv4_masked_topk.restype = c_int

    _LIB_CACHE = lib
    return lib


def _as_f32_1d(arr, expected_d, name):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if a.ndim != 1 or a.shape[0] != expected_d:
        a = a.reshape(-1)
        if a.shape[0] != expected_d:
            raise ValueError(f"{name} length {a.shape[0]} != index dim {expected_d}")
    return a


def _pack_active_mask(active_mask, d):
    n_words = (d + 63) // 64
    if isinstance(active_mask, (int, np.integer)):
        mask_int = int(active_mask)
        words = np.zeros(n_words, dtype=np.uint64)
        for w in range(n_words):
            words[w] = np.uint64((mask_int >> (64 * w)) & 0xFFFFFFFFFFFFFFFF)
        return words

    arr = np.asarray(active_mask)
    if arr.dtype == np.uint64 and arr.ndim == 1 and arr.shape[0] == n_words:
        return np.ascontiguousarray(arr, dtype=np.uint64)

    bool_mask = arr.reshape(-1)
    if bool_mask.shape[0] != d:
        raise ValueError(
            f"active_mask must be a bool mask of length {d}, uint64 bitmask of length {n_words}, or int"
        )
    bool_mask = bool_mask.astype(bool, copy=False)
    words = np.zeros(n_words, dtype=np.uint64)
    active_dims = np.flatnonzero(bool_mask)
    for idx in active_dims:
        i = int(idx)
        words[i >> 6] |= np.uint64(1 << (i & 63))
    return words


class XPv4Index:
    """Native AVX2/OpenMP XPv4 exact pruned retrieval index.

    Supports context-manager (`with XPv4Index(keys) as idx:`) and automatic
    `__del__` cleanup of the native C index handle.
    """

    def __init__(self, keys):
        self._ptr = None
        self._lib = load_xpv4_lib()

        k_arr = np.ascontiguousarray(keys, dtype=np.float32)
        if k_arr.ndim != 2:
            raise ValueError(f"keys must be 2D (N, D), got shape {k_arr.shape}")
        n, d = k_arr.shape
        if n <= 0 or d <= 0 or d > 512:
            raise ValueError(f"Invalid keys shape ({n}, {d}); require N > 0 and 1 <= D <= 512")

        ptr = self._lib.xpv4_create(k_arr.ctypes.data, int(n), int(d))
        if not ptr:
            raise RuntimeError("xpv4_create failed (invalid dimensions or allocation error)")

        self._ptr = ctypes.c_void_p(ptr)
        self.n = int(n)
        self.d = int(d)

    @property
    def closed(self):
        return self._ptr is None

    def close(self):
        if self._ptr is not None:
            ptr = self._ptr
            self._ptr = None
            self._lib.xpv4_free(ptr)

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _check_open(self):
        if self._ptr is None:
            raise RuntimeError("XPv4Index has been closed")

    def topk(self, query, k=10, gamma=0, score_scale=1.0, return_stats=False):
        """Exact Top-K retrieval (0-miss certified).

        Args:
            query: 1D float32 array-like of length D.
            k: number of top results to return.
            gamma: 0 for inner product <Q, K_t>, 1 for isometric L2 (<Q, K_t> - 0.5*||K_t||^2).
            score_scale: multiplicative scale (>0); pass 0.0 or None for 1/sqrt(D).
            return_stats: if True, returns (indices, scores, stats_dict).
        """
        self._check_open()
        q = _as_f32_1d(query, self.d, "query")
        k_eff = min(int(k), self.n)
        if k_eff <= 0:
            raise ValueError(f"k must be > 0, got {k}")
        scale = 0.0 if score_scale is None else float(score_scale)

        out_idx = np.empty(k_eff, dtype=np.uint32)
        out_scr = np.empty(k_eff, dtype=np.float32)
        st = XPv4Stats()

        got = self._lib.xpv4_topk(
            self._ptr,
            q.ctypes.data,
            k_eff,
            int(gamma),
            scale,
            out_idx.ctypes.data,
            out_scr.ctypes.data,
            ctypes.byref(st),
        )
        if got < 0:
            raise RuntimeError(f"xpv4_topk failed with code {got}")

        out_idx = out_idx[:got]
        out_scr = out_scr[:got]
        if return_stats:
            return out_idx, out_scr, st.to_dict(self.n)
        return out_idx, out_scr

    def softmax_o2(
        self,
        query,
        values=None,
        beta=1.0,
        delta_cut=28.0,
        gamma=0,
        score_scale=1.0,
        return_stats=False,
    ):
        """Exact Two-Pass Thermal Window O2 Softmax (E_beta[V], ln Z, S, N_eff).

        Args:
            query: 1D float32 array-like of length D.
            values: optional 2D float32 array-like of shape (N, Dv). If None, aliases indexed keys.
            beta: inverse temperature (> 0).
            delta_cut: thermal cutoff in nats (<= 0 defaults to 28.0).
            gamma: 0 for IP, 1 for isometric L2.
            score_scale: multiplicative scale (>0); pass 0.0 or None for 1/sqrt(D).
            return_stats: if True, include "stats" dict in returned dict.
        """
        self._check_open()
        q = _as_f32_1d(query, self.d, "query")
        if float(beta) <= 0.0:
            raise ValueError(f"beta must be > 0, got {beta}")
        scale = 0.0 if score_scale is None else float(score_scale)

        if values is not None:
            v_arr = np.ascontiguousarray(values, dtype=np.float32)
            if v_arr.ndim != 2 or v_arr.shape[0] != self.n:
                raise ValueError(f"values must have shape ({self.n}, Dv), got {v_arr.shape}")
            dv = int(v_arr.shape[1])
            v_ptr = v_arr.ctypes.data
        else:
            v_arr = None
            dv = self.d
            v_ptr = None

        ev_out = np.empty(dv, dtype=np.float32)
        res = XPv4SoftmaxResult()
        st = XPv4Stats()

        rc = self._lib.xpv4_softmax_o2(
            self._ptr,
            q.ctypes.data,
            v_ptr,
            dv,
            float(beta),
            float(delta_cut),
            int(gamma),
            scale,
            ev_out.ctypes.data,
            ctypes.byref(res),
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(f"xpv4_softmax_o2 failed with code {rc}")

        out = {
            "ev": ev_out,
            "m_star": float(res.m_star),
            "best_idx": int(res.best_idx),
            "ln_z": float(res.ln_z),
            "entropy": float(res.entropy),
            "n_eff": float(res.n_eff),
            "surviving_vecs": int(res.surviving_vecs),
        }
        if return_stats:
            out["stats"] = st.to_dict(self.n)
        return out

    def dinkelbach(self, q_a, q_b, c_offset=1.0, max_iters=16, return_stats=False):
        """Exact Parametric Dinkelbach Fractional Lifting:
        max_t <q_a, K_t> / (<q_b, K_t> + c_offset).
        """
        self._check_open()
        qa = _as_f32_1d(q_a, self.d, "q_a")
        qb = _as_f32_1d(q_b, self.d, "q_b")
        res = XPv4DinkelbachResult()
        st = XPv4Stats()

        rc = self._lib.xpv4_dinkelbach(
            self._ptr,
            qa.ctypes.data,
            qb.ctypes.data,
            float(c_offset),
            int(max_iters),
            ctypes.byref(res),
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(f"xpv4_dinkelbach failed with code {rc}")

        out = {
            "best_idx": int(res.best_idx),
            "best_ratio": float(res.best_ratio),
            "iterations": int(res.iterations),
        }
        if return_stats:
            out["stats"] = st.to_dict(self.n)
        return out

    def masked_topk(
        self,
        query,
        active_mask,
        k=10,
        gamma=0,
        score_scale=1.0,
        return_stats=False,
    ):
        """Zero-rebuild Active-Mask Sub-Query Marginalization Top-K.

        Args:
            query: 1D float32 array-like of length D.
            active_mask: bool mask of length D, uint64 bitmask of length ceil(D/64), or int bitmask.
            k: number of top results to return.
            gamma: 0 for masked IP, 1 for masked L2 (-0.5 * sum_{d in A} (Q[d] - K_t[d])^2).
            score_scale: multiplicative scale (>0); pass 0.0 or None for 1/sqrt(D).
            return_stats: if True, returns (indices, scores, stats_dict).
        """
        self._check_open()
        q = _as_f32_1d(query, self.d, "query")
        mask_words = _pack_active_mask(active_mask, self.d)
        k_eff = min(int(k), self.n)
        if k_eff <= 0:
            raise ValueError(f"k must be > 0, got {k}")
        scale = 0.0 if score_scale is None else float(score_scale)

        out_idx = np.empty(k_eff, dtype=np.uint32)
        out_scr = np.empty(k_eff, dtype=np.float32)
        st = XPv4Stats()

        got = self._lib.xpv4_masked_topk(
            self._ptr,
            q.ctypes.data,
            mask_words.ctypes.data,
            k_eff,
            int(gamma),
            scale,
            out_idx.ctypes.data,
            out_scr.ctypes.data,
            ctypes.byref(st),
        )
        if got < 0:
            raise RuntimeError(f"xpv4_masked_topk failed with code {got}")

        out_idx = out_idx[:got]
        out_scr = out_scr[:got]
        if return_stats:
            return out_idx, out_scr, st.to_dict(self.n)
        return out_idx, out_scr
