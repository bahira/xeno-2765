"""Zero-copy bridge between the XENO v7 codec and NumPy / PyTorch buffers.

The C entry points (``core/xeno_cross.h``) take raw pointers. Going through
``np.frombuffer`` + a temporary NumPy array for every tensor means extra
full-size copies of the weights, which used to dominate the load time of a
``.xnt`` shard (Python-side ~0.2 GB/s instead of multi-GB/s).

Everything here works on ``memoryview`` slices of the ``mmap`` and on the
destination buffer's own storage, so a decompression is a single pass:

    mmap slice -> ctypes pointer -> xeno_decompress_bf16_best -> uint16 buffer

Decoded output is written *in place* into a freshly allocated destination
buffer (``torch.empty`` / ``numpy.empty``), never into a temporary that would
then have to be copied again.

Threading
---------
``xeno_decompress_bf16_best`` and ``xeno_compress_bf16_best`` already contain
``#pragma omp parallel for`` over the 16 384-element blocks: when the shared
library was built with OpenMP (the bundled ``libxeno_core.so`` and the gcc
fallback in :mod:`xeno_py.v7`), a single call already uses every core. In that
case a Python thread pool only oversubscribes the CPU, so
:func:`decompressor` keeps it off and only falls back to a
:class:`concurrent.futures.ThreadPoolExecutor` when the library has no OpenMP
runtime at all (``ctypes`` releases the GIL around the call).

Both strategies are available explicitly via ``force_threads=True`` so the
choice can be measured instead of assumed.
"""
import ctypes
import os

__all__ = [
    "BLK",
    "nblocks",
    "padded_n",
    "has_openmp",
    "max_threads",
    "set_num_threads",
    "decompressor",
    "decompress_to_uint16",
    "decompress_to_numpy",
]

BLK = 16384  # XENO_V7_BLK: the codec only handles whole blocks

from .v7 import _addr, lib  # noqa: E402  (same ctypes handle as xeno_py.lib)


def nblocks(n):
    """Whole blocks the codec will process for ``n`` elements."""
    return int(n) // BLK


def padded_n(n):
    """Element count a compressed payload covers (always whole blocks)."""
    n = int(n)
    return ((n + BLK - 1) // BLK) * BLK


def has_openmp():
    """True when the loaded codec parallelises *inside* the decode loop."""
    try:
        lib.omp_get_max_threads()
        return True
    except AttributeError:
        return False


def max_threads():
    """Threads the codec uses (1 when it was built without OpenMP)."""
    return int(lib.omp_get_max_threads()) if has_openmp() else 1


def set_num_threads(n):
    """Ask the codec's OpenMP runtime for ``n`` threads (no-op without OpenMP)."""
    if not has_openmp():
        return
    lib.omp_set_num_threads.argtypes = [ctypes.c_int]
    lib.omp_set_num_threads.restype = None
    lib.omp_set_num_threads(int(n))


def decompress_to_uint16(payload, offsets, n, out=None, *, fn=None):
    """Decode ``n`` BF16 elements from mmap slices into a uint16 buffer.

    ``payload`` / ``offsets`` are usually ``memoryview`` slices of the ``.xnt``
    mmap (zero copy). ``n`` must be a whole number of blocks; pass
    :func:`padded_n` for the padded block count and slice the result.
    ``out`` is a writable uint16 buffer (NumPy array or ``torch.uint16``
    tensor) of at least ``n`` elements; a new one is allocated when omitted.
    Returns ``out``.
    """
    import numpy as np

    n = int(n)
    if n % BLK:
        raise ValueError(f"{n} elements is not a whole number of {BLK}-element blocks")
    if out is None:
        out = np.empty(n, dtype=np.uint16)
    if n:
        (fn or lib.xeno_decompress_bf16_best)(_addr(payload), _addr(offsets), n, _addr(out))
    return out


def decompress_to_numpy(payload, offsets, n):
    """Decode ``n`` BF16 elements -> ``np.uint16`` view of length exactly ``n``.

    The returned array shares memory with a buffer rounded up to whole blocks
    (at most ``BLK - 1`` spare elements), so feeding it to
    ``torch.from_numpy(...)`` still yields a zero-copy tensor.
    """
    import numpy as np

    n = int(n)
    buf = decompress_to_uint16(payload, offsets, padded_n(n))
    return buf[:n] if n % BLK else buf


def decompressor(workers=0, *, force_threads=False):
    """Pick the parallel decode strategy for this machine.

    Returns ``(kind, runner)``: ``kind`` is ``"openmp"``, ``"threads"`` or
    ``"serial"``, and ``runner(jobs)`` runs an iterable of zero-argument
    callables and blocks until all of them are finished.

    ``workers`` <= 0 lets the codec's OpenMP runtime own the cores when it is
    available; otherwise one Python thread per CPU is used.
    """
    import concurrent.futures as cf

    if has_openmp() and not force_threads:
        return "openmp", lambda jobs: [job() for job in jobs]

    workers = int(workers) if workers and workers > 0 else (os.cpu_count() or 1)
    if workers <= 1:
        return "serial", lambda jobs: [job() for job in jobs]

    pool = cf.ThreadPoolExecutor(max_workers=workers)

    def run(jobs):
        return [f.result() for f in [pool.submit(job) for job in jobs]]

    run.pool = pool
    return "threads", run
