"""ctypes bindings to the XENO v7 BF16 codec (core/xeno_core.h).

Loads the prebuilt xeno_core.dll / libxeno_core.so shipped with the package,
falling back to the repo core/ directory, then to a local gcc build cache.
"""
import ctypes, os, subprocess, sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))  # package source inside the xeno repo
_BUILD = os.path.join(_HERE, "_build")
CORE_SRC = os.path.join(_REPO, "core", "xeno_lib.c")

def _candidates():
    for d in (_BUILD, _HERE, os.path.join(_REPO, "core")):
        for name in ("xeno_core.dll", "libxeno_core.so"):
            p = os.path.join(d, name)
            if os.path.exists(p):
                yield p

def _build(out):
    os.makedirs(_BUILD, exist_ok=True)
    cc = os.environ.get("CC", "gcc")
    tmp_c = os.path.join(_BUILD, "xeno_lib_build.c")
    if os.path.exists(CORE_SRC):
        with open(CORE_SRC, "rb") as f: src = f.read()
    else:  # installed wheel without sources: cannot rebuild
        raise FileNotFoundError("xeno_core binary not found and no C source bundled")
    with open(tmp_c, "wb") as f: f.write(src)
    subprocess.check_call([cc, "-O2", "-shared", "-fPIC", tmp_c, "-o", out, "-lm"])
    return out

def load():
    """Return the loaded xeno_core shared library."""
    p = next(iter(_candidates()), None)
    if p is None:
        name = "xeno_core.dll" if sys.platform == "win32" else "libxeno_core.so"
        p = _build(os.path.join(_BUILD, name))
    lib = ctypes.CDLL(p)
    lib.xeno_compress_bf16.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
    lib.xeno_compress_bf16.restype = ctypes.c_size_t
    lib.xeno_decompress_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.xeno_decompress_bf16.restype = None
    return lib

lib = load()
BLK = 16384

def compress_bf16(w):
    """Compress a uint16 BF16 array (n multiple of 16384, padded by callers). -> (bytes, offsets)"""
    import numpy as np
    w = np.ascontiguousarray(w, dtype=np.uint16)
    n = w.size
    if n % BLK: w = np.pad(w, (0, BLK - n % BLK)); n = w.size
    nblk = n // BLK
    off = np.zeros(nblk, dtype=np.uint64 if ctypes.sizeof(ctypes.c_size_t) == 8 else np.uint32)
    out = np.empty(nblk * (24 + BLK // 2 + BLK * 4) + 64, dtype=np.uint8)
    csz = int(lib.xeno_compress_bf16(w.ctypes.data, n, out.ctypes.data, off.ctypes.data))
    return out[:csz].copy(), off[: nblk].astype(np.uint64).tobytes()

def decompress_bf16(payload, off_bytes, n):
    """Inverse of compress_bf16. n = original element count."""
    import numpy as np
    nblk = len(off_bytes) // 8
    off = np.frombuffer(off_bytes, dtype=np.uint64)
    out = np.empty(nblk * BLK, dtype=np.uint16)
    lib.xeno_decompress_bf16(payload.ctypes.data, off.ctypes.data, nblk * BLK, out.ctypes.data)
    return out[:n]
