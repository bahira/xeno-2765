# XENO-20-APOTHEOSIS

Twenty compression / systems / signal experiments in one binary (`top20.c`),
each one bit-verified: `memcmp == 0`, an exact count, or an exact error bound.
The Linux path is kept behind `#ifdef`; the file builds on both platforms.

```
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp top20.c -lm -lpsapi -o top20.exe
```

(`-lpsapi` is Windows-only, for the peak-RSS counter.)

## Results on Windows (MinGW gcc 15.2, 4 cores)

```
[#01] phi16 Exhaustive (65536) + phi32 Edge Cases (UB-safe)     : err=0 -> EXACT
[#02] rANS 128-bit Reciprocal Exactness (Fs=1..4096, x<2^28)  : err=0 -> EXACT
[#03] Zero-Gap 5-Way tANS (32 MiB, _bzhi_u64 x5)               : 47.40% | Enc=0.22 GiB/s Dec=0.96 GiB/s | memcmp==0
[#04] BiDir-CRC16 Segmented tANS (Corrupt @ 45%)                : 3750/4000 B recovered (93.8%, only 1/16 seg lost)
[#05] Fractal-L1 4-Tables (4x8KiB L1) vs Global tANS           : Global=64.58% -> Fractal=57.81% | memcmp==0
[#06] Coprime-Cipher (d=1397 vs d=1399)                         : H=7.9160 b/B | d=1397:memcmp==0 | d=1399 match=11.1%
[#07] ARC-2099 Online Logit Mixer (0 Weights Stored)            : Ratio=96.12% | w_enc==w_dec -> BIT-EXACT
[#08] Unified-4K Mixed Router (Dense/Adam/ReLU)                : Ratio=61.82% (T7=128 v7=0 v6=64)
[#09] AVX2 In-Register Top7-3Bit GEMV (zero BF16 RAM)          : max|dy|=3.141e-09 -> EXACT
[#10] RoPE KV-Cache Hoelder Pruning (32K ctx, D=64)            : Pruned=98.44% (8/512 kept) | Recall=8/8
[#11] 2D Compressed-Space PDE Exactness (25 steps)             : memcmp==0 (EXACT)
[#12] 16384x16384x3 (3.00 GiB Grid) Compressed Footprint       : 3.00 MiB index + 58.7 KiB wave!
[#13] OLAP 100M Rows Metadata Engine (SUM + WHERE val>20)      : 0.01 ms | Pruned=99.90% | Hits=6/6
[#14] XENO-DNA (24576 nt ACGT, 0 homopolymers) + 25 Mutations   : Healed=25/25 (homo=0)
[#15] 20-Qubit (2^20 = 1M states) Compressed Hadamard Circuit  : 1.5 KiB RAM vs 8 MiB | Norm=1.000000
[#16] HFT L3 Order-Book (1M Ticks -> 7.50% / x13.3)            : memcmp==0
[#17] Adversarial Voice Shield (20/20 Attacks Cleaned)         : SNR 34.7 dB -> 163.0 dB
[#18] Polymorphic W^X FNV-1a Authenticated JIT                 : 0x477198 (exp 0x477198)
[#19] Noisy IPC Zero-FEC Self-Healing                         : 54/54 healed
[#20] 16.00 GiB (4.29B FP32) Virtual Pointer + Hoelder Scan    : 80.50 MiB RAM | SIGSEGV err=0 | Scan=0.93 ms (18544.7 GB/s) 116/116
  20/20 MIRACLES COMPLETE IN 5.30 s | PEAK OS RAM VmHWM = 104.9 MiB | EXIT RC = 0
```

Every check result (err=0, 3750 B, 57.81 %, 11.1 %, 96.12 %, 61.82 %, 98.44 %,
6/6, 25/25, 7.50 %, 163 dB, 0x477198, 54/54, 116/116) is identical to the
reference run. What differs is only what depends on the machine: #03's
throughput (4 cores here instead of 8), #09's last digits (a different `sinf`
from msvcrt vs glibc, 3.141e-09 vs 3.153e-09, still far under 1e-5), #20's scan
time, and the peak RAM (104.9 MiB vs 133.0 MiB).

## Port notes that were real bugs

- #18 shellcode: System V takes the argument in `rdi`, Windows x64 in `rcx`
  (`imul rax, rdi` vs `imul rax, rcx`).
- #18 JIT: `memfd_create` + `mmap(PROT_EXEC)` on Linux,
  `VirtualAlloc(RW)` + `VirtualProtect(PAGE_EXECUTE_READ)` on Windows.
- #19 IPC: `fork()` + `pipe()` on Linux; on Windows the decoder runs as a
  thread over CRT pipes (`_pipe`/`_read`/`_write`), reading the data pipe and
  writing the reply pipe.
- #20 virtual pointer: `SIGSEGV` + `mprotect`/`madvise(MADV_DONTNEED)` on
  Linux, Vectored Exception Handler + `VirtualAlloc`/`VirtualProtect`/
  `VirtualFree(MEM_DECOMMIT)` on Windows.
- #05 leaked one buffer (`tans5_enc(..., malloc(N*2), ...)` whose result was
  immediately overwritten); the dead call is removed.
