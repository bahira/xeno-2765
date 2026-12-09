# `.xnt` streaming load — legacy vs zero-copy (`v0.9.1.2`)

- Date: 2026-12-09
- Code: `qwen4_xnt.py` (`iter_xnt_tensors`, `load_xnt_into_model`, `XntShardWriter`),
  `xeno_py/xeno_py/native.py`, `xeno_py/xeno_py/v7.py::decompress_bf16_into`
- Bench: `benchmarks/bench_xnt_load.py` (contains the legacy loader verbatim as baseline)
- Data: `benchmarks/make_qwen4_synthetic.py` — Qwen4-shaped synthetic shards
  (hidden 4096, 64 experts), **227.5 MB of BF16 weights** per shard, stored at **66.18 %**.
  No network / no 70 GB download needed; the reproduction command is below.
- Machine: 2 vCPU container, `libxeno_core.so` built from `core/xeno_cross.h`
  with `gcc -O3 -mavx2` and **no OpenMP runtime** (`omp_get_max_threads()` absent),
  page cache hot.

## Result

| loader | s / shard | GB/s (raw BF16) | GB/s (file) | × |
|---|---|---|---|---|
| `legacy` | 1.91 | 0.119 | 0.079 | 1.00× |
| `fast` (in-place, `memoryview` digest) | 1.72 | 0.133 | 0.088 | **1.11×** |
| `fast` + 2 Python threads | 0.86 | 0.263 | 0.174 | **2.21×** |

SHA-256 of **every** tensor verified inside each timed run: **0 mismatch**
(a mismatch raises and prevents the number from being printed).

Component timings on the same shard:

| step | GB/s (raw) |
|---|---|
| in-place XENO decode only (`native.decompress_to_uint16`) | 0.152 |
| SHA-256 of every tensor from a `memoryview` | 1.21 |
| allocation + Python/JSON overhead (per shard) | ≈ 0.2 s |

The `v7e` range decoder is the bottleneck (scalar per-symbol loop, ~150 MB/s per
core here); the copies removed by this change were ~0.2 s out of 1.9 s. The
2.2× therefore comes from **thread-level parallelism**, and the loader now picks
it automatically depending on how the codec was built.

## What changed (and why each copy was removable)

1. `xp.decompress_bf16(...).reshape(shape).copy()` → decode **in place** into
   `torch.empty(shape, dtype=torch.bfloat16).view(torch.uint16)` through the C
   pointer (`native.decompress_to_uint16`). Removes a full-size copy.
2. `bytes(mv[a:b])` / `bytearray(mv[a:b])` → `memoryview` slices passed straight
   to the codec (zero-copy, works on a read-only `mmap`).
3. `ctypes.string_at(ptr, nbytes)` in the digest → `hashlib.sha256(memoryview(
   tensor.view(torch.uint8).numpy()))`: verification no longer allocates a
   second copy of every tensor.
4. `pack_shard` accumulated every compressed blob in a list and joined at the
   end (2× shard resident) → `XntShardWriter` streams entries to a side file and
   only prepends the header at the end: peak memory is one tensor.
5. `load_xnt_into_model(model, device="cpu")` decodes into the model's own
   parameters (`into=`): no staging tensor at all.

## Threading note (measured, not assumed)

`xeno_decompress_bf16_best` already has `#pragma omp parallel for` over the
16 384-element blocks. A Python thread pool on top of it oversubscribes the CPU
when the codec is OpenMP-built, so it is **only** used when the library has no
OpenMP runtime (the case measured above, where `ctypes` releases the GIL and 2
threads give 1.95–2.0× on 2 cores). With an OpenMP build, `native.decompressor()`
returns `"openmp"` and a single call already uses all cores.
`--force-threads` in the bench compares both.

## Reproduce

```bash
python benchmarks/make_qwen4_synthetic.py --out /tmp/qwen4-big --hidden 4096 --experts 64
python - <<'PY'
import qwen4_xnt as q; from pathlib import Path
q.WORK = Path("/tmp/qwen4-big")
import shutil
for i in (1, 2):
    shutil.move(str(q.WORK / f"model-{i-1:05d}-of-00002.safetensors"), str(q.WORK / q.shard_name(i)))
    q.pack_shard(i)
PY
python benchmarks/bench_xnt_load.py --dir /tmp/qwen4-big --repeats 3 --force-threads
python -m pytest tests/test_qwen4_xnt_stream.py -q
```

## Correctness

`tests/test_qwen4_xnt_stream.py` (8 tests, green): bit-exact round-trip on
both dtypes, non-block-multiple tail (`n % 16384 != 0`), raw escape for tiny
tensors, `verify=True` detecting a single flipped payload byte, in-place decode
into `nn.Parameter`s, streaming writer offsets/lengths, `tensor_digest`
equivalence with the old `bytes` digest, and the OpenMP-vs-thread-pool selector.
`xeno_py/tests/test_xeno_py.py` still passes 9/9 (codec untouched).
