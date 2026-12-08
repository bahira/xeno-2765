# RESULTS — Unified-4K tile router wired into the CLI (issue #12)

Date: 2026-12-08 · Rig: i7-7660U 2C/4T, no GPU, Windows, MinGW-w64 gcc 15.2.0.

## What was done

1. **Refactor** `usecases/part3/external/unified4k_selfspec.c`:
   - Router logic extracted from `run_unified_4k_test()` into a library function
     `unified4k_route(const uint16_t *W, size_t n_weights, Unified4kResult *out)`
     (new header `usecases/part3/external/unified4k_router.h`). It encodes each
     4096-weight tile with the cheapest of Top7-3bit / v7-4bit / v6-tANS, decodes,
     and verifies bit-exactness; it returns stats instead of printing.
   - `run_unified_4k_test()` is now a thin printf wrapper (output format unchanged);
     `main()` unchanged. Both are compiled out with `-DUNIFIED4K_LIB` so the CLI can
     link the file without a second `main`.
   - Windows portability fixes required to *run* (the file was compile-only before):
     - `aligned_alloc` shim now uses `_aligned_malloc(s, 32)` — the decode path uses
       `_mm256_stream_si256`, which faults on <32-byte-aligned destinations (plain
       `malloc` is not enough on Windows). Matching `aligned_free` in all frees.
     - `<omp.h>` / `omp_get_wtime()` guarded by `#ifdef _OPENMP` with a `clock()`
       fallback, so the file links without `-fopenmp` (the Windows CI build flag).
2. **CLI wiring** `cli/xeno.c`: new command `xeno r <u16le>` — reads a BF16 weight
   file, calls `unified4k_route()`, prints ratio / per-mode tile counts / memcmp /
   throughput. Exit code 0 iff bit-exact (2 on mismatch, 1 on bad input). No output
   file is written (route + verify + report only; no container format was asked for).
3. **CI** `.github/workflows/ci.yml`: both CLI builds (linux + windows) now compile
   `unified4k_selfspec.c -DUNIFIED4K_LIB`; the linux roundtrip step runs
   `./xeno r t_modes.bf16` (generator `benchmarks/gen_u4k_modes.py`, forces all
   three modes) and `./xeno r t.bf16`.
4. **Test generators** (deterministic, committed):
   - `benchmarks/gen_u4k_test.py` — paper distributions (dense N(0,0.02), Adam v,
     ReLU 50% zeros), 96 tiles.
   - `benchmarks/gen_u4k_modes.py` — crafted tiles that force each router mode:
     7 distinct exponents → Top7, 14 → v7, 256 → v6 (uniform sign+mantissa via LCG).

## Evidence (deterministic primary, timings secondary)

All runs on the final binaries. `memcmp=OK` = decode is bit-exact.

### `xeno r` on crafted 3-mode file (196,608 weights, 48 tiles)

```
xeno r u4k_modes.bf16
-> 196608 poids BF16 -> Unified-4K 81.82% (Top7=16 v7=16 v6=16) | memcmp=OK
```

All three encode+decode paths exercised end-to-end, including the AVX2
non-temporal-store decode paths (which needed the alignment fix). Identical on the
OpenMP build and the no-OpenMP (serial) build.

### `xeno r` on paper distributions (393,216 weights, 96 tiles)

```
xeno r u4k_test.bf16
-> 393216 poids BF16 -> Unified-4K 58.90% (Top7=0 v7=0 v6=96) | memcmp=OK
```

### `xeno r` on the CI smoke file (655,360 weights, 160 tiles, 14 exponents)

```
xeno r t.bf16
-> 655360 poids BF16 -> Unified-4K 68.96% (Top7=0 v7=0 v6=160) | memcmp=OK
```

### Standalone regression (original `main()`, 8M weights × 3 distributions)

Built with the documented flags (`-O3 -march=native -mavx2 -mbmi2 -mfma
-ffp-contract=off -fopenmp`), three independent builds/runs gave identical output:

```
[XENO-Unified-4K | Dense N(0,0.02)   ] Ratio=66.88% | Tiles(Top7=0, v7=0, v6=2048) | memcmp=OK (0)
[XENO-Unified-4K | Adam v (>=0)      ] Ratio=66.66% | Tiles(Top7=0, v7=0, v6=2048) | memcmp=OK (0)
[XENO-Unified-4K | ReLU (50% zero)   ] Ratio=43.23% | Tiles(Top7=0, v7=0, v6=2048) | memcmp=OK (0)
```

ReLU matches the paper's 43.23 % exactly. Dense/Adam differ from the paper's
73.18 % / 78.25 % — see finding below; the codec itself is bit-exact everywhere.

### Error paths

- odd-byte file → `xeno: r attend un fichier de poids BF16 (octets pairs)`, rc 1.
- non-multiple of 4096 weights → `xeno: r : le fichier doit contenir un multiple de 4096 poids BF16`, rc 1.

### Regressions

- `xeno t README.md` → OK bit-exact (2.27x). `xeno p`/`xeno u` roundtrip on the CI
  t.bf16 fixture → `fc /b` no difference. Existing commands unaffected.

### Timings (secondary, noisy on 2C/4T)

OpenMP build: enc 0.03–0.07 GB/s, dec 0.39–0.79 GB/s (varies run to run; the 48-tile
file decodes faster than the clock resolution and prints `dec 0.00 GB/s` by design).
No-OpenMP build: serial, same deterministic results. These are *not* the paper's
18.95/13.73/2.97 GB/s numbers (8-core Linux, different data).

## Finding: the entropy router picks v6 on everything realistic

The router's cost model (`est_v6 = (H_e+H_s)*512+128` vs `cost_top7 = 5648+4*exc7`,
`cost_v7 = 6168+4*exc15`) makes v6-tANS win on every realistic distribution tested
here — v6's entropy coding beats the SIMD formats' ~5.6–6.2 KiB fixed tile overhead
unless exponents are few *and* sign/mantissa entropy is maximal (the crafted 7/14-
exponent case). Confirmed with the BW-aware reimplementation
(`reimpl/unified4k_bw_aware.c`): its entropy-best column is all-v6 too
(66.99/66.87/43.45/46.50 %), while its BW-aware column reproduces the paper's
dense/Adam rows (73.13 % vs 73.18 %, 78.39 % vs 78.25 %). So the paper's
"73.18 % Dense / 78.25 % Adam v" are BW-aware-model numbers, not what this
entropy router selects. Not a bug: the extracted code is verbatim; the decision
rule is data-dependent.

## Honest scope

- Synthetic data only; no real `.safetensors` in the repo (same limitation as
  `docs/XENO_SYSTEM.md` §D). Real-weight ratios unmeasured.
- `xeno r` verifies in memory; it does not write a container, so there is no
  on-disk Unified-4K format yet (the per-tile payloads are not serialized).
- Timings are machine-dependent and not comparable to the Linux 8-core run.
- The CLI builds without `-ffp-contract=off` (repo CI flags); FMA contraction could
  shift entropy estimates near routing boundaries on some compilers. Bit-exactness
  is unaffected (verified by memcmp on this rig).
- The external file's pre-existing unused-function warnings (TriStream/transformer
  helpers, never called by `main()`) remain; they predate this change.

## Repro

```
# CLI (linux CI flags + router):
gcc -O2 -mavx2 -mbmi2 -mfma -fopenmp cli/xeno.c cli/xeno_bf16.c \
    cli/miniz/miniz.c cli/miniz/miniz_tdef.c cli/miniz/miniz_tinfl.c \
    usecases/part3/external/unified4k_selfspec.c -DUNIFIED4K_LIB -o bin/xeno -lm
python3 benchmarks/gen_u4k_modes.py u4k_modes.bf16 && ./bin/xeno r u4k_modes.bf16
python3 benchmarks/gen_u4k_test.py  u4k_test.bf16  && ./bin/xeno r u4k_test.bf16

# Standalone reference (original main()):
gcc -O3 -march=native -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp \
    usecases/part3/external/unified4k_selfspec.c -o u4k_standalone -lm && ./u4k_standalone
```
