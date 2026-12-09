"""XENO-VectorDB: cosine top-k over BF16 vectors stored compressed (~75% RAM).

Supports two search engines:
  - engine="numpy" (default, 100% backward compatible): decompresses stored BF16
    vectors to float32 and runs NumPy/BLAS matvec.
  - engine="xpv4": builds and caches a native AVX2/OpenMP XPv4Index (core/xeno_xpv4.h)
    for exact 0-miss dual-bound pruned search without brute-force float32 decompression
    on every query.
"""
import numpy as np
from .tensors import save, load
from .bf16 import f32_to_bf16
from .xpv4 import XPv4Index
from io import BytesIO

class VectorDB:
    def __init__(self, dim, engine="numpy"):
        if dim % 16: raise ValueError("dim must be a multiple of 16")
        if engine not in ("numpy", "xpv4"):
            raise ValueError(f"Unsupported engine {engine!r}; expected 'numpy' or 'xpv4'")
        self.dim = dim
        self.engine = engine
        self.names = []
        self._rows = np.zeros((0, dim), np.float32)
        self._xpv4_index = None
        self._xpv4_dirty = True
        self._xpv4_path = None

    def _invalidate_xpv4(self):
        if self._xpv4_index is not None:
            self._xpv4_index.close()
            self._xpv4_index = None
        self._xpv4_dirty = True
        self._xpv4_path = None

    def add(self, name, vec):
        v = np.asarray(vec, np.float32).reshape(-1)
        if v.size != self.dim: raise ValueError("dim mismatch")
        n = np.linalg.norm(v)
        self.names.append(name)
        self._rows = np.vstack([self._rows, (v / n if n else v)[None, :]])
        self._invalidate_xpv4()

    def add_batch(self, names, vecs):
        """Bulk-add normalized vectors efficiently."""
        arr = np.asarray(vecs, np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f"vecs must have shape (N, {self.dim}), got {arr.shape}")
        if len(names) != arr.shape[0]:
            raise ValueError("names length must match number of vectors")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 0.0, norms, 1.0)
        normed = np.ascontiguousarray(arr / norms, dtype=np.float32)
        self.names.extend(names)
        if self._rows.shape[0] == 0:
            self._rows = normed
        else:
            self._rows = np.ascontiguousarray(np.vstack([self._rows, normed]), dtype=np.float32)
        self._invalidate_xpv4()

    def commit(self, path):
        """Freeze current rows into one compressed blob; search reads from it."""
        save(path, self._rows.astype(np.float32))
        self.path = path
        self._invalidate_xpv4()

    def build_index(self, path=None):
        """Build (or rebuild) the native XPv4 index for fast exact pruned search."""
        p = path or getattr(self, "path", None)
        if p is not None:
            rows = np.asarray(load(p), dtype=np.float32).reshape(-1, self.dim)
        else:
            rows = self._rows
        if rows.shape[0] == 0:
            raise ValueError("Cannot build XPv4 index on an empty VectorDB")
        self._invalidate_xpv4()
        self._xpv4_index = XPv4Index(rows)
        self._xpv4_dirty = False
        self._xpv4_path = p
        return self._xpv4_index

    def close(self):
        """Release any native XPv4 index resources."""
        self._invalidate_xpv4()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def search(self, q, k=5, path=None, gamma=0, return_stats=False):
        p = path or getattr(self, "path", None)
        q = np.asarray(q, np.float32).reshape(-1)
        q = q / (np.linalg.norm(q) or 1.0)

        if self.engine == "xpv4":
            if self._xpv4_index is None or self._xpv4_dirty or p != self._xpv4_path:
                self.build_index(path=p)
            if return_stats:
                idx, scores, stats = self._xpv4_index.topk(
                    q, k=k, gamma=gamma, score_scale=1.0, return_stats=True
                )
            else:
                idx, scores = self._xpv4_index.topk(
                    q, k=k, gamma=gamma, score_scale=1.0, return_stats=False
                )
            offset = 0.5 if gamma == 1 else 0.0
            hits = [(self.names[int(i)], float(s) + offset) for i, s in zip(idx, scores)]
            return (hits, stats) if return_stats else hits

        rows = load(p) if p else self._rows.reshape(-1)   # flat float32
        rows = np.asarray(rows).reshape(-1, self.dim)      # decompress ~GB/s, then BLAS
        sims = rows @ q
        idx = np.argsort(-sims)[:k]
        hits = [(self.names[i], float(sims[i])) for i in idx]
        return (hits, None) if return_stats else hits
