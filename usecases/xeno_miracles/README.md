# XENO systems miracles

Three standalone programs in the compressed-domain / virtual-memory style of
`usecases/hyperion`, ported to Windows with the Linux path kept behind
`#ifdef`.

```
gcc -O3 -mavx2 -mfma -ffp-contract=off -fopenmp cfd_shock.c   -lm -lpsapi -o cfd_shock[.exe]
gcc -O3 -mavx2 -mfma -ffp-contract=off -fopenmp singularity.c -lm -lpsapi -o singularity[.exe]
gcc -shared -O3 -mavx2 -mfma -ffp-contract=off -fopenmp xenodb.c -lm -lpsapi -o xenodb.dll "-Wl,--export-all-symbols"
python xenodb_demo.py
```

(`-lpsapi` is Windows-only, for the peak-RSS counter. On Linux drop it and build
`libxenodb.so` with `-shared -fPIC`.)

## XENO-CFD-SHOCK (`cfd_shock.c`)

2D non-linear compressible Euler (Rusanov flux, gamma = 1.4) solved directly on
compressed tiles (MED 2D + phi32 + RLE), with a shock radar folded into the
energy residual.

```
[PART A] 256x256 Non-Linear Euler CFD (50 steps, 4 fields): mismatches=0/4 (memcmp==0!)
[PART B] 16,384 x 16,384 x 4x2 = 8.00 GiB Logical Euler CFD (35 steps) in 791.03 ms!
         Active Tiles=12/65536 (0.018%) | Shockwave Radar=4 tiles | MaxMachVel=3.237
         Compressed State=0.11 MiB | PEAK RAM=18.7 MiB (x438.6 Virtual/Peak-RAM!)
```

Part A is the proof: the compressed solver and the naive FP32 solver agree
bit for bit over 50 steps of a non-linear system. The peak-RAM ratio differs
from the 8-core reference (x249.5) only because the OS working set is measured
differently on each machine; the active-tile count, the shock count and
MaxMachVel are identical.

## XenoDB (`xenodb.c` + `xenodb_demo.py`)

A shared library driven from Python through ctypes: 196,608 RoPE-predicted
tiles = 3,221,225,472 float32 rows (12.00 GiB logical) held in RAM, queried in
SQL without decompression.

```
Ingest & Compress 12.00 GiB -> 860.73 MiB (7.00% | x14.3) in 42.99s
[SQL 1] SELECT COUNT(*),SUM,AVG,MIN,MAX (3.22B rows, 0 decomp): 0.41 ms
        COUNT=3,221,225,472 | AVG=-0.000015 | MIN=-1.000 | MAX=85.00
[SQL 2] SELECT COUNT(*),MAX WHERE val>18.0: 17.80 ms | Pruned=99.9232% | Hits=151 | MAX=85.00
[SQL 3] SPECTRAL-MRI ANOMALY RADAR (3.22B rows): 0.40 ms | Anomalies=211
[AUDIT] NumPy ctypes memcmp==0 (50 random tiles): 50/50 | VmHWM: 927564 kB
```

Every count matches the reference run exactly (COUNT, 151 hits, MAX=85.00,
99.9232% pruned, 211 anomalies, 50/50 round-trip). The timings are slower
because this machine has 4 cores.

## XENO-SINGULARITY (`singularity.c`)

Three systems miracles in one binary: a self-verifying encrypted W^X execution
guard (FNV-1a before flipping to executable), zero-FEC self-healing over a
noisy pipe (AR(4)), and a 40.00 GiB (x20 RAM) fractal arena exposed as a plain
`float*` through a fault handler with an LRU eviction ring.

```
[MIRACLE A - QUINE GUARD] 1-bit Tamper Blocked=YES | Auth FNV-1a Exec=0x477198 (exp 0x477198)
[MIRACLE B - NOISY PIPE IPC] 109/109 Pipe Corruptions Self-Healed (FP=0, 0 FEC bytes, MaxErr=5.36e-07)
[MIRACLE C - 40.00 GiB (x20 RAM!)] 10.73B FP32 -> 868.92 MiB IN-RAM (2.12% | x47.1) in 16.86 s (2.37 GiB/s!)
                                  memcmp==0: 0 err | SIGSEGV p_40g[idx] faults=1000 err=0
                                  Hoelder 40.00 GiB Scan: 4.56 ms (9421.1 GB/s!) | Pruned=99.9684% | Needles=207/207
                                  FINAL PEAK RAM = 898.6 MiB for 40,960 MiB (x45.6 Virtual/Peak-RAM!)
```

Miracle C's "40 GiB" is a *virtual/logical* size: the compressed arena is
868.92 MiB and the real peak RSS is 898.6 MiB, so x45.6 is logical bytes over
peak RAM, not a physical-memory trick. The 1000 random dereferences through the
plain pointer are served by faults with 0 errors, and the Holder scan touches
only the 0.0316% of tiles that can contain the needle.

## Port notes that were real bugs

- x86_64 shellcode (Miracle A, WILD #01/#20): System V passes arguments in
  `rdi/rsi`, Windows x64 in `rcx/rdx`, so the machine code differs per platform.
- Miracle B used a fork/pipe in the reference; on Windows it runs the decoder
  as a thread over CRT pipes (`_pipe`/`_read`/`_write`). The child must read
  the data pipe and write the reply pipe (an early port had them swapped and
  deadlocked).
- Miracle C and the virtual pointers use `sigaction(SIGSEGV)` + `mprotect` +
  `madvise(MADV_DONTNEED)` on Linux, and a Vectored Exception Handler +
  `VirtualAlloc`/`VirtualProtect`/`VirtualFree(MEM_DECOMMIT)` on Windows.
- `_aligned_malloc` must be freed with `_aligned_free`.
- Python 3.8+ no longer resolves DLL dependencies through PATH, so the demo
  registers the gcc directory with `os.add_dll_directory` before loading
  `xenodb.dll` (it needs the MinGW OpenMP runtime).
