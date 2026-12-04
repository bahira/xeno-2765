# XENO Ultra-Wild

Twenty kernel-level / hardware / cryptographic experiments that lean on real
machine behavior: fault-driven execution, cache timing, virtual pointers, AVX2,
SHA-256, and blind inference. Same source builds on Linux and Windows
(`usecases/xeno_wild/`).

```
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off wild1.c -lm -o wild1
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off wild2.c -lm -o wild2
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off wild3.c -lm -o wild3
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off wild4.c -lm -o wild4
```

(no `-fopenmp`: this suite does not use it.)

## Results reproduced on Windows (MinGW gcc 15.2, 4 cores)

```
[BATCH 1  #01 -> #05]
[WILD #01 SIGSEGV JIT-On-Fault] Jumped into PROT_NONE -> Faults=1 -> tANS(18 B) -> got=5362749 (exp=5362749) -> EXACT
[WILD #02 Schrodinger Tensor] 16 KiB Blob (14.48 KiB) -> KeyA ECG=EXACT | KeyB 512B=EXACT | WrongKey match=0/512 B
[WILD #03 CPU rdtscp Cache Covert Channel] L1 Hit=40.0 cyc vs CLFLUSH Miss=292.4 cyc | Decoded=255/256 bits (99.6%)
[WILD #04 1.00 GiB float* LRU-Ring (1 MiB Cap)] 500 Random Derefs -> Faults=498 | Errors=0 | 114.7 us/deref
[WILD #05 AVX2 64M-Base DNA 2-Bit] 64 MiB -> 16 MiB | Complement+Scan=4.87 ms (13.8 Gbases/s!) | 16-mer Hits=10/10 | Exact=EXACT

[BATCH 2  #06 -> #10]
[WILD #06 Lorenz Chaos Shadowing] 96 KiB -> 5.67 KiB (5.91% | x16.92) | 1-ULP Horizon=Step#3880 (t=19.40s) | memcmp==0: EXACT
[WILD #07 15-Qubit Grover Statevector] P(|21845>)=1.0000 | Hoelder Readout scanned 1/256 tiles (99.6% pruned) -> Measured=|21845>
[WILD #08 LIGO Black-Hole Chirp] 256 KiB -> 34.69 KiB (13.55%) | GW Peak=46502 (tc=46500) | SNR Contrast=x3909 | memcmp==0: EXACT
[WILD #09 Sonar Phased-Array TriStream] Target=23 deg | Raw FP32=23 deg vs T0 (25% BW)=23 deg -> EXACT MATCH
[WILD #10 Tokamak Plasma MHD] 256 KiB -> 84.56 KiB (33.03% | x3.03) | Disruption Precursor Lag=20 us (FP=0) | memcmp==0: EXACT

[BATCH 3  #11 -> #15]
[WILD #11 Drone IMU S^3] 256 KiB -> 19.76 KiB (7.72% | x12.96) | EMP Heal=100/100 | max||q|-1|=8.94e-08 | memcmp==0: EXACT
[WILD #12 MD Verlet Protein] 256 KiB -> 8.67 KiB (3.39% | x29.52) | Clashes=3/3 (FP=0) | memcmp==0: EXACT
[WILD #13 Watermarked AVX2 GEMV] 2.0 MiB -> 1.44 MiB | max|dy|=1.15e-07 | 256b Sig In-Flight=100% EXACT
[WILD #14 Deepfake Phase Microscope] 20 Vocoder Frame Splices -> Detected=20/20 (FP=0)
[WILD #15 CPU RIP Trace + ROP Guard] 2.00 MiB -> 83.05 KiB (4.06% | x24.66) | ROP Hijacks=5/5 (FP=0) | memcmp==0: EXACT

[BATCH 4  #16 -> #20]
[WILD #16 Real ELF Fractal-L1 (wild4.exe)] 0.10 MiB -> 0.07 MiB (68.83%) | L1 Dec=275.3 MiB/s | SHA-256=MATCH
[WILD #17 Mandelbrot 1024x1024] 4.00 MiB -> 1.72 MiB (42.96% | x2.33) | memcmp==0: EXACT
[WILD #18 Cryptographic Blind Bucket-Dot] Server sends 28 B (0 exponents leaked!) | |y_blind - y_gt| = 0.00e+00 -> BIT-EXACT MATH!
[WILD #19 Blind NLMS AR(4) Lockstep] 128 KiB -> 63.81 KiB (49.85%) | MSE: 0.1165 -> 4.40e-11 | w_enc==w_dec & memcmp==0: EXACT
[WILD #20 GRAND SINGULARITY] SIGSEGV+W^X+Coprime-tANS(22B)+vmovntdq(1MiB)+SHA256=OK | XOR=0x66cc0b9fecd648e5 (exp=0x66cc0b9fecd648e5) | Traps=1
```

Compression ratios and exact counts are identical to the reference run. What
moves with the machine: the cache-channel bit accuracy (99.6% here, 100% on the
reference), the DNA scan speed, and the ELF target, which is the running
`wild4.exe` on Windows (68.83%) and `/usr/bin/python3` on Linux (72.42%), so the
SHA-256 round-trip is checked on whichever binary is present.

## Port notes that were real bugs

- x86_64 shellcode (#01, #20): System V passes arguments in `rdi/rsi`, Windows
  x64 in `rcx/rdx`, so the machine code differs per platform.
- The virtual-pointer experiments (#04, #20) use `sigaction(SIGSEGV)` +
  `mprotect`/`madvise` on Linux, and a Vectored Exception Handler +
  `VirtualAlloc`/`VirtualProtect`/`VirtualFree(MEM_DECOMMIT)` on Windows.
- `_aligned_malloc` must be freed with `_aligned_free`.
- `#16` and `#20` open the running executable on Windows instead of
  `/usr/bin/python3`, which does not exist there.
