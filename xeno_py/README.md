# xeno_py

PyPI distribution: **`xenocodec`** (`pip install xenocodec`, then `import xeno_py`).

Python bindings for the XENO BF16 codec (`core/xeno_cross.h`), plus a small
compressed tensor container and a vector index.

```python
import numpy as np, xeno_py
w = np.random.randn(16384 * 4).astype(np.float32)   # any float32 tensor
xeno_py.save("w.xn16", w)                            # BF16 + XENO, bit-exact
back = xeno_py.load("w.xn16")                        # float32 (BF16 projection)
```

What it is, honestly:

- `compress_bf16` / `decompress_bf16` are **lossless on the BF16 payload**: the
  roundtrip is `memcmp == 0` on uint16 BF16 values.
- `save` / `load` convert float32 to BF16 first (round-to-nearest-even), so a
  float32 tensor comes back as its BF16 projection, not bit-identical float32.
  That projection is the only loss, and it is the same bijection the C core uses.
- Each 16384-weight block picks the smallest of three encodings: **v7** (fixed
  4-bit exponent codes), **v7e** (the 16-symbol code stream range-coded with a
  per-block model) or **raw**. Incompressible input can no longer expand.
- Measured here (2 MiB, best of 3), gaussian weights: **66.17%** vs zlib -9
  79.46% / lzma 71.76%, close to the 65.38% BF16 Shannon bound (Codex v2.0,
  section 4.1). v7 alone is 75.13%. Uniform random BF16: 100.05% (v7 alone:
  216.21%). `proof.png` bytes: 100.05% (v7: 186.09%).
- Trade-off, measured: the single-stream entropy-coded block decodes at
  ~0.35 GB/s here (2 threads) versus ~3.8 GB/s for v7, because v7e uses a scalar
  range coder. **Mode 3** (`XENO_V7E_NS = 4` independent range coders over the same
  model, `core/xeno_cross.h`) decodes at **~0.70 GB/s (2 threads), i.e. 2.0–2.2×
  faster**, for **+0.06 pt of ratio** (74.08 % vs 74.02 %): the symbols and
  frequencies are identical, only 3 extra 4-byte flushes plus a wider header are
  paid. Old mode-1 files stay readable — it is a new mode, not a new format.
  `compress_bf16_v7` / `decompress_bf16_v7` keep the fixed format when size
  matters less than speed.
- `VectorDB` keeps normalized vectors compressed on disk and materializes them
  for the search pass. The GEMV-on-compressed path is not wired here yet.

The package loads a prebuilt `xeno_core.dll` shipped inside `xeno_py/` on
Windows. On Linux/macOS the wheel **ships `libxeno_core.so`, built at wheel-build
time** from the bundled header-only `xeno_cross.h` (see `xeno_py/setup.py`), so an
installed wheel needs no compiler and no PyTorch. If the library is missing, the
import falls back to compiling the header with gcc on first use (AVX2 + OpenMP on
x86_64; a portable scalar path on Arm64 such as DGX Spark, slower but bit-identical),
caching the `.so` next to the package or in the system temp dir; in the
repo it also falls back to `core/`.

PyTorch is optional: `pip install xenocodec` gives the codec, `VectorDB` and the
xpv4 index; `XenoInfLinear` / `replace_linear_with_xeno` need
`pip install xenocodec[torch]` and raise an explicit `ImportError` otherwise
(previously `import xeno_py` itself failed without torch).

Tests: `python -m pytest tests/ xeno_py/tests -q` (the repo-level
`conftest.py` puts `xeno_py/` on `sys.path` so both suites run in one session).

Install from the repo: `pip install ./xeno_py` (needs numpy for the tensor API).

Benchmark (bit-exactness is asserted, ratio is compared to zlib -9 and lzma):

```powershell
python xeno_py/benchmarks/bench.py
```

## Streaming load (`qwen4_xnt.py`, v0.4.1)

`iter_xnt_tensors` / `load_xnt_into_model` decode a `.xnt` shard **in place**
into `torch.bfloat16` tensors straight from `memoryview` slices of the mmap
(one pass, no NumPy staging copy), verify tensors by hashing a `memoryview`
(no second copy), and let the codec's own OpenMP loop own every core.
New helpers: `native.decompress_to_uint16`, `native.decompressor()`,
`decompress_bf16_into()`. Measured numbers and reproduction commands:
`benchmarks/RESULTS_XNT_STREAM_LOAD.md`.

## Poids compressés en RAM (`XenoInfLinear`)

```python
from xeno_py import XenoInfLinear, replace_linear_with_xeno
replace_linear_with_xeno(model, min_features=512)   # nn.Linear -> Mode 0x07 packé
```

`memcmp == 0` sur les poids (71,71 % de la RAM dense) ; le forward reste
**équivalent** à `F.linear` (≤ 1–3 ULP, pas bit-identique) et **plus lent** sur
CPU que oneDNN : `0,24–0,58×`. Chiffres : `benchmarks/RESULTS_XENO_INF_LINEAR.md`.
Depuis un shard `.xnt`, sans jamais matérialiser les poids denses :
`from qwen4_xnt import attach_xnt_shard`.
