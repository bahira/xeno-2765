import ctypes
import os
import numpy as np

# Library path: the Linux run used /tmp/xeno_suite/libxeno_bucket.so; override
# with XENO_BUCKET_LIB (e.g. a .dll on Windows) or drop the library next to this file.
_LIB_PATH = os.environ.get(
    "XENO_BUCKET_LIB",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "libxeno_bucket.so"),
)
_lib = ctypes.CDLL(_LIB_PATH)

_lib.xeno_bucket_kulisch_dot_f32.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
_lib.xeno_bucket_kulisch_dot_f32.restype = ctypes.c_double

_lib.xeno_bucket_matrix_pack.argtypes = [ctypes.POINTER(ctypes.c_uint16), ctypes.c_int, ctypes.c_int]
_lib.xeno_bucket_matrix_pack.restype = ctypes.c_void_p

_lib.xeno_bucket_matrix_unpack.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16)]
_lib.xeno_bucket_matrix_unpack.restype = None

_lib.xeno_bucket_matrix_free.argtypes = [ctypes.c_void_p]
_lib.xeno_bucket_matrix_free.restype = None

_lib.xeno_bucket_gemv_vpmaddwd_avx2.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int
]
_lib.xeno_bucket_gemv_vpmaddwd_avx2.restype = None

_lib.xeno_bucket_freivalds_verify.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16),
    ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64
]
_lib.xeno_bucket_freivalds_verify.restype = ctypes.c_int

def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u = arr.astype(np.float32).view(np.uint32)
    rb = 0x7FFF + ((u >> 16) & 1)
    return ((u + rb) >> 16).astype(np.uint16)

def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)

class XenoBucketLinear:
    def __init__(self, W_bf16_u16: np.ndarray):
        assert W_bf16_u16.dtype == np.uint16 and W_bf16_u16.ndim == 2
        self.rows, self.cols = W_bf16_u16.shape
        W_c = np.ascontiguousarray(W_bf16_u16)
        self._ptr = _lib.xeno_bucket_matrix_pack(W_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), self.rows, self.cols)

    def unpack(self) -> np.ndarray:
        out = np.empty((self.rows, self.cols), dtype=np.uint16)
        _lib.xeno_bucket_matrix_unpack(self._ptr, out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)))
        return out

    def matvec_int_avx2(self, x_bf16_u16: np.ndarray, n_threads: int = 8):
        x_c = np.ascontiguousarray(x_bf16_u16, dtype=np.uint16)
        y = np.empty(self.rows, dtype=np.float64)
        y_int = np.empty(self.rows, dtype=np.int64)
        _lib.xeno_bucket_gemv_vpmaddwd_avx2(
            self._ptr, x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            y_int.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            n_threads
        )
        return y, y_int

    def freivalds_verify(self, x_bf16_u16: np.ndarray, y_int: np.ndarray, seed: int = 0x1337) -> bool:
        x_c = np.ascontiguousarray(x_bf16_u16, dtype=np.uint16)
        yi_c = np.ascontiguousarray(y_int, dtype=np.int64)
        return bool(_lib.xeno_bucket_freivalds_verify(
            self._ptr, x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            yi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), ctypes.c_uint64(seed)
        ))

    def __del__(self):
        if getattr(self, "_ptr", None):
            _lib.xeno_bucket_matrix_free(self._ptr)
            self._ptr = None

if __name__ == "__main__":
    rng = np.random.default_rng(7)
    W_f32 = rng.normal(0.0, 0.02, size=(128, 4096)).astype(np.float32)
    # Add heavy outliers like Transformer down_proj / RMSNorm
    W_f32[:, ::251] *= 15.0
    x_f32 = rng.normal(0.0, 0.5, size=(4096,)).astype(np.float32)

    W_bf16 = f32_to_bf16_u16(W_f32)
    x_bf16 = f32_to_bf16_u16(x_f32)
    layer = XenoBucketLinear(W_bf16)

    assert np.array_equal(W_bf16, layer.unpack()), "Unpack mismatch!"
    y1, yi1 = layer.matvec_int_avx2(x_bf16, n_threads=1)
    y8, yi8 = layer.matvec_int_avx2(x_bf16, n_threads=8)
    assert np.array_equal(y1, y8) and np.array_equal(yi1, yi8), "Non-deterministic!"
    assert layer.freivalds_verify(x_bf16, yi8) is True

    y_ref = bf16_u16_to_f32(W_bf16).astype(np.float64) @ bf16_u16_to_f32(x_bf16).astype(np.float64)
    max_dy = np.max(np.abs(y8 - y_ref))
    print(f"[Python ctypes libxeno_bucket.so] Unpack=EXACT | 1T==8T=EXACT | Freivalds=OK | max|dy|={max_dy:.2e}")
