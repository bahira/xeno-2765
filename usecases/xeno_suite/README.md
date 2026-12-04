# XENO suite (`usecases/xeno_suite`)

Three small C/AVX2 libraries from a Linux run, archived as sent:

| File | Role | Runs here (Windows)? |
|---|---|---|
| `xeno_bucket.h/.c`, `test_bucket.c`, `xeno_bucket.py` | exact integer-bucket BF16 GEMV (AVX2 `vpmaddwd`), Kulisch dot, Dual-Blind matmul, Freivalds F61 | **yes**, ported with a 32-byte alloc shim |
| `xenodb.h/.c`, `test_db.c` | columnar on-disk OLAP with min/max pushdown | no (`mmap`, `open`) |
| `xenofs.h/.c`, `test_fs.c` | Unified-4K tile codec + lazy virtual `float*` view (SIGSEGV + `madvise`) | no (`mmap`, `mprotect`, `sigaction`, pthreads) |
| `run_real_corpus.py` | sklearn/pandas/real-ELF pass | no (`/tmp` `.so` paths, real ELF path) |
| `xeno_bucket_gpu.cu`, `xeno_bucket_triton.py` | GPU blueprints | no (placeholders, no GPU) |

The Linux-only files are kept as pasted, with the UBSAN misaligned-load fix the
run applied (`memcpy` out of the exception index bytes). The bucket files got
one portability change: `aligned_alloc`/`free` become `_aligned_malloc`/
`_aligned_free` on Windows (see `xenoa_alloc`/`xenoa_free` in `xeno_bucket.h`),
because this MinGW CRT has no `aligned_alloc` and `free` on an `_aligned_malloc`
pointer corrupts the Windows heap.

## Build

Linux (as run):

```
gcc -O3 -march=native -ffp-contract=off -fopenmp -fPIC -c xeno_bucket.c -o xeno_bucket.o
ar rcs libxeno_bucket.a xeno_bucket.o
gcc -shared -fopenmp xeno_bucket.o -lm -o libxeno_bucket.so
gcc -O3 -march=native -ffp-contract=off -fopenmp -I. test_bucket.c libxeno_bucket.a -lm -o test_bucket
gcc -O3 -march=native -ffp-contract=off -fopenmp -I. test_db.c xenodb.c -lm -o test_db
gcc -O3 -march=native -ffp-contract=off -I. test_fs.c xenofs.c -lpthread -lm -o test_fs
```

Windows (bucket pillar only, MinGW-w64):

```
gcc -O3 -mavx2 -mfma -ffp-contract=off -fopenmp -Wall -Wextra -I. test_bucket.c xeno_bucket.c -lm -o test_bucket.exe
```

## Real output here (Windows, MinGW, 2-core i7-7660U)

Rebuilt and run on this machine; it matches the Linux output line for line:

```
[libxeno_bucket C Suite]
  Pack/Unpack memcmp==0 : EXACT
  1T==8T vpmaddwd exact : EXACT | max|dy|=0.00e+00
  Dual-Blind Matmul     : max|dy|=0.00e+00
  Freivalds GF(2^61-1)  : Honest=1 | 1-Bit Tamper=0
  Kulisch Anti-Cancel   : 2.7182817 (err=0.00e+00)
```

The Linux run reported the same five lines for the static (`.a`) and the
ASAN+UBSAN builds, and `[Python ctypes libxeno_bucket.so] Unpack=EXACT |
1T==8T=EXACT | Freivalds=OK | max|dy|=0.00e+00` on a 128x4096 matrix with x15
outliers. No sanitizer is available in this MinGW, so the sanitizer audit is
Linux-only.

## Reported output from the Linux run (not reproduced here)

`test_db` (16.77M rows, 32.0 MiB BF16, synthetic column with 5% anomaly tiles):

```
[libxenodb.so Disk OLAP] 32.0 MiB -> 22.17 MiB (69.29%) | Roundtrip memcmp==0: EXACT
  Query WHERE x>=64.0: Raw=25.53 ms vs XenoDB=4.29 ms (x5.95!) | Pruned=3891/4096 tiles | COUNT=84115 (EXACT)
```

`test_fs` (32 MiB mixed-pathology checkpoint, lazy 64 MiB view capped at 16 tiles):

```
[Unified-4K Mixed-Pathology Transformer Checkpoint (32.0 MiB BF16 -> 22.21 MiB, 69.40%)]
  Routing: Top7-3Bit=2050 tiles | v7-4Bit=1432 tiles | v6-tANS=614 tiles
[libxenofs.so Lazy Virtual 64 MiB View (256 KiB Cap, uffd=0)] 1000 Derefs -> Faults=1000 | Errors=0
```

`run_real_corpus.py` (sklearn breast-cancer column, 4M rows; per-layer routing;
real ELF):

```
[Real sklearn BreastCancer 4M Rows -> .xenodb] 8.00 MB -> 5.54 MB (69.29%)
  Pandas WHERE>=1500: 10.48 ms vs XenoDB: 6.58 ms (x1.59!) | COUNT=98418==98418 | sum_err=0.00e+00
  RMSNorm (1.0 + 1% outliers>12)   ->  68.95% | Top7=512 v7=  0 v6_tANS=  0
  QKV_Proj N(0, 0.02)              ->  72.11% | Top7=512 v7=  0 v6_tANS=  0
  Down_Proj (Student-t df=2.5)     ->  75.37% | Top7=  1 v7=511 v6_tANS=  0
  ReLU_Sparse (55% zeros)          ->  50.88% | Top7=  0 v7=  0 v6_tANS=512
  AdamW_v (wide positive exp)      ->  88.35% | Top7=  0 v7=  0 v6_tANS=512
[Real Disk ELF libpython3.11.so (7.37 MiB) -> Unified-4K] 63.28% | Top7=19 v7=3 v6=922
```

## Honest limits

- `xeno_bucket` is exact for its representation, but the model assumes 7
  exponents cover nearly every value; exceptions are patched by a linear scan
  of the row's exception list per exception column. That is fine for the test
  data, not a general guarantee.
- `1T == 8T` is deterministic by construction: each row accumulates its own
  integer buckets and OpenMP only distributes rows. It proves thread
  independence, not a speedup.
- "Dual-Blind" is an algebraic demonstration inside one process: the blinded
  copies are built client-side, so no real trust boundary is crossed. The
  Freivalds check costs O(rows*cols) on the verifier side, so it is a
  correctness proof, not a cheaper one.
- `max|dy| = 0` against a float64 dot is a good sign on these magnitudes, not
  a general proof that the scaled bucket sum always rounds identically.
- `xenodb` compression and speedup depend on the synthetic column (5% anomaly
  tiles). The honest comparison is the raw C scan (x5.95), not pandas (x1.59):
  pandas pays DataFrame overhead. The `COUNT` equality against the raw scan is
  the real check, and the `memcmp == 0` round trip is real.
- `xenofs`: `userfaultfd` is `ENOSYS` in this gVisor container, so the path that
  ran is the SIGSEGV handler + `madvise(MADV_DONTNEED)` LRU ring, not
  userfaultfd. The handler decodes under a mutex; a fault taken inside the
  handler would deadlock, and that is untested. The 256 KiB cap is real
  (16 tiles x 16 KiB).
- The ELF figure (63.28%) is a size measurement only: no round-trip `memcmp`
  was run on the ELF, so it is not a verified lossless claim for that file.
- The v6-tANS mode stores 512 B of histogram per 4 KiB tile (12.5% overhead),
  which is why the sparse and AdamW layers only reach 50.88% and 88.35%. A
  shared fractal table would help, as the run itself notes.
- `xeno_bucket_gpu.cu` and `xeno_bucket_triton.py` are skeletons: the reduction
  is a placeholder and the Triton body is `pass`. Nothing GPU was executed.
