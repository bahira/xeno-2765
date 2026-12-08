# RESULTS_MMAP — mmap the XPv4 index to pass the 8M RAM ceiling (issue #23)

`benchmarks/bench_xpv4_mmap.c` serializes the shipped XPv4 index (engine
`xp_v4_portable.c`, int8 Tier-0, verbatim) to a flat file, then mmaps it
(`CreateFileMappingA` / `MapViewOfFile`, read-only) and runs the real query path
(`xpv4_decode`) straight off the mapping. The index is never fully loaded into RAM.

## Method

- **File format (v1):** 64-byte header (magic `XPV4MMP1`, version, T, M2, P,
  use_int4=0) + 13 planes, each at a 64-byte-aligned offset: `pages, C_L_q, C_U_q,
  C_scale, k_l2_i8, v_l2_i8, k_l2_sc, v_l2_sc, C_radius, k_sc, v_sc, k_i8, v_i8`.
  The view base is 64 KB-aligned, so plane pointers stay 64-byte aligned like
  `aligned_alloc64`. int8 Tier-0 only (what the 209.5x headline bench uses).
- **Query path:** unchanged engine code; an `XPv4` view struct points at the
  mapping. The view is never passed to `free_xpv4`.
- **Dataset:** clustered manifold mirroring `test_xpv4_1m.py` (4096 Gaussian
  centers, K = center + 0.02·noise, planted salient needle #77, Q = needle +
  0.01·noise, V = 0), same layout as the 8M/209.5x headline.
- **Checks:** (1) mmap query ≡ RAM-built query (argmax, out_max, chunks, output
  vector — bitwise); (2) argmax exact vs fp64 brute-force oracle over the
  original FP32 keys; (3) timing bands (min/med/max, 10 warmup + 20 reps);
  (4) working-set RAM via `GetProcessMemoryInfo` at each phase.
- **Determinism:** argmax/max/chunks are deterministic; the 8M index file is
  reproducible across runs (sha256 `56165D983C637387A878AAAD083EC08E48AE9100A9C483495AE5DB75C645FE92`).
  Timings are machine-state-dependent — quoted as bands, per the evidence protocol.

## Results

| N | index file | RAM-index query band (ms) | mmap-index query band (ms) | index RSS: RAM → mmap | argmax | chunks |
|---:|---:|---:|---:|---:|---:|---:|
| 8.39M | 1.23 GB (146.8 B/key) | 0.818 / 0.876 / 1.626 | 0.796 / 0.864 / 1.577 | 1274 MiB → **~10 MiB** | 77 exact | 1 / 524,288 |
| 16.78M | 2.46 GB (146.8 B/key) | 1.591 / 2.350 / 5.233 | 1.424 / 1.506 / 3.431 | 2348 MiB → **~20 MiB** | 77 exact | 1 / 1,048,576 |

- 8M: K/V in RAM (matches the existing test profile), index mmap'd. mmap median
  0.864 ms vs RAM 0.876 ms — **no measurable overhead** (a second run gave mmap
  0.810 ms vs RAM 0.877 ms). mmap ≡ RAM bitwise (max|ΔOut| = 0).
- 16M: K/V also file-backed (`--kv-mmap`; K+V in RAM alone = 8 GB > free memory).
  The RAM-index band is wide because the 2.46 GB RAM index competes with the 8 GB
  K/V mappings and gets evicted; the mmap working set (~20 MiB) stays resident, so
  the mmap median (1.506 ms) is *below* the RAM median (2.350 ms).
- Both: argmax = needle #77, **exact vs fp64 oracle**; chunks opened = 1
  (0.0015% at 1M → 0.00019% at 8M, consistent with the sublinear trend in
  RESULTS.md); RAM vs mmap output bitwise identical.
- The 8M query band (0.8–0.9 ms median) matches the 1.039–1.177 ms in RESULTS.md.

## The ceiling, honestly

- **Query phase: no index-size ceiling.** Resident set = Super-Page array
  (1.25 B/key: 10 MiB at 8M, 20 MiB at 16M) + the opened chunk (~0.1 MB). The
  engine never touches the FP32 K/V during a query. 16M keys query fine off a
  20 MiB working set.
- **Build phase: still RAM-bound.** `build_xpv4` reads all of K and V and writes
  the whole index: ~657 B/key peak (K 256 + V 256 + index 146.8). 8M → 5.27 GB
  peak working set (fits); 16M → 9.57 GB peak (fits this 15.9 GB machine, but
  **not** a machine with only ~5 GB free). A streaming/chunked build would push
  the build ceiling down; not implemented here.
- **The original 8M failure is fixed.** The old profile (K + V + full index in
  RAM, plus Python/numpy overhead) exceeded ~5 GB free. With the index mmap'd,
  the query-phase index footprint is ~10 MiB instead of 1.23 GB — the index no
  longer contributes to the ceiling at 8M, and 16M queries work too.

## Caveats

1. The 16M RAM-index band is confounded by memory pressure from the K/V mappings.
   In production (index only, no K/V resident) a 2.46 GB RAM index might fit and
   beat mmap; the mmap win at 16M is "tight working set under pressure", not pure
   mmap overhead. At 8M (no pressure) mmap ≈ RAM.
2. Cold start: the first query faults in the Super-Page array (10 MiB at 8M,
   20 MiB at 16M) — a few ms; the 10-rep warmup absorbs it. Steady-state bands
   above exclude faults.
3. The fp64 oracle needs the original FP32 keys (in RAM at 8M, mmap'd at 16M).
   Production queries don't need K at all — only the index.
4. int8 Tier-0 only. int4 (`use_int4=1`) format support is a ~5-line extension
   (swap `k_i8/v_i8` for `k_i4/v_i4`), untested here.
5. File format v1 is a raw little-endian x86-64 memory image; not portable
   across endianness or struct-layout changes.
6. Timings are bands, not points — machine-state-dependent (background load,
   BLAS state), same caveat as the 1M/8M numbers in RESULTS.md.

## Repro

```
gcc -O3 -mavx2 -mfma -mbmi2 -fopenmp benchmarks/bench_xpv4_mmap.c \
    -I core -I C:/Users/Yuri/Documents/xeno-repos/xeno-photon/code \
    -o benchmarks/bench_xpv4_mmap.exe -lm -lpsapi "-Wl,--stack,16777216"

.\benchmarks\bench_xpv4_mmap.exe 23            # 8M,  K/V in RAM,  index mmap'd
.\benchmarks\bench_xpv4_mmap.exe 24 --kv-mmap  # 16M, K/V file-backed, index mmap'd
# add --keep to retain the index file (default: deleted after the run)
```

Exit code 0 iff RAM≡mmap bitwise AND argmax exact vs oracle.
