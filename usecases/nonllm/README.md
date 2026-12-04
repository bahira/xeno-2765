# XENO non-LLM miracle suite

Twenty compression + signal-detection experiments that have nothing to do with
LLMs, each one a `memcmp == 0` round-trip or an exact count. They share the same
11-bit 5-way tANS engine and `phi32` ordered-int transform as the rest of the
repo (`xeno_common.h`).

Same source builds on Linux and Windows (platform shims behind `#ifdef`:
`posix_memalign`/`_aligned_malloc`, `mmap`/`VirtualAlloc`, and the process image
as the UC #20 target).

```
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp batch1.c -lm -o batch1
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp batch2.c -lm -o batch2
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp batch3.c -lm -o batch3
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp batch4.c -lm -o batch4
```

## Results reproduced on Windows (MinGW gcc 15.2, 4 cores)

```
[BATCH 1  UC #01 -> #05]
[UC #01 CFD Wavefield] 5.00 MiB -> 3950.97 KiB (77.17% | x1.30) | CFL Blowup Radar (80 B hdr): Step#64 (true=49) | memcmp==0: EXACT
[UC #02 SIGINT SDR I/Q] RFI Notch: 126.9 dB | Weak LPI Pulses (-74 dB): 6/6 (FP=0) | Ratio=21.53% (x4.64) | memcmp==0: EXACT
[UC #03 HFT L3 Orderbook] 1M ticks -> 260.8 KiB (26.71% | 2.14 b/tick) | TWAP AR(2) Q=13.1x (bg=0.17x) | memcmp==0: EXACT
[UC #04 OLAP SQL Pushdown] 32.0 MiB -> 22.1 MiB | Raw Scan=27.09 ms vs Pushdown=17.17 ms (x1.58) | COUNT=302380 (EXACT)
[UC #05 MRI k-Space TriStream] T0 (25%): cos=0.999571 | T2 (100%): memcmp==0 -> EXACT

[BATCH 2  UC #06 -> #10]
[UC #06 Submarine DAS Fiber] 512 KiB -> 73.51 KiB (14.36% | x6.97) | 0-FEC Heal=40/40 (FP=0, maxErr=5.36e-07) | memcmp==0: EXACT
[UC #07 Astro GNSS Doppler] 256 KiB -> 20.44 KiB (7.98% | x12.53) | SEU Rad Heal=50/50 (maxErr=4.88e-04) | memcmp==0: EXACT
[UC #08 3D LiDAR SLAM] 256 KiB -> 82.10 KiB (32.07% | x3.12) | MED Obstacle Edges=15 | memcmp==0: EXACT
[UC #09 TRNG/Side-Channel ARC-2099] 64 KiB MDL=98.473% (<100% = Leak!) | Pinpointed Leaking Bit: bpos=5 (w=0.92 vs avg=0.19)
[UC #10 MicroVM Migration vmovntdq] 16.0 MiB -> 5.14 MiB (32.13% | x3.11) | memcmp==0: EXACT

[BATCH 3  UC #11 -> #15]
[UC #11 Seismo P-Wave] 256 KiB -> 33.69 KiB (13.16% | x7.60) | Trigger=42001 (true=42000, lag=1, FP=0) | memcmp==0: EXACT
[UC #12 Studio Audio 96k] 256 KiB -> 34.23 KiB (13.37% | x7.48) | SNR=162.7 dB | Glitches=15/15 | ISRC & memcmp==0: EXACT
[UC #13 Nanopore DNA] 256 KiB -> 10.19 KiB (3.98% | x25.13) | m6A Epigenetic=4/4 (FP=0) | memcmp==0: EXACT
[UC #14 SmartGrid PMU] 195 KiB -> 25.10 KiB (12.85% | x7.78) | Arc-Fault Lag=0.0 ms (FP=0) | memcmp==0: EXACT
[UC #15 Weather Advection 3D] 256 KiB -> 19.96 KiB (7.80% | x12.83) | memcmp==0: EXACT

[BATCH 4  UC #16 -> #20]
[UC #16 Game Physics Replay] 512 KiB -> 33.92 KiB (6.62% | x15.10) | memcmp==0: EXACT
[UC #17 Hyperspectral 224B] 448 KiB -> 220.29 KiB (49.17% | x2.03) | Thermal Hits=3/3 (FP=0) | memcmp==0: EXACT
[UC #18 Turbine Bearing] 256 KiB -> 38.60 KiB (15.08% | x6.63) | Spall Impacts (-54 dB)=10/10 (FP=0) | memcmp==0: EXACT
[UC #19 Calcium 2-Photon] 256 KiB -> 7.50 KiB (2.93% | x34.16) | Spikes=12/12 (FP=0) | memcmp==0: EXACT
[UC #20 Real ELF OTA (batch4.exe)] 99.0 KiB -> 62.6 KiB (63.27% | Key=1397) | WrongKey(1399)=5.9% match | memcmp==0: EXACT
```

Every compression ratio, count and detection result is identical to the
8-core reference run. Only the timings move: UC #04's pushdown is x1.58 here
instead of x4.21 because the machine has 4 cores and the ground-truth scan is
sequential. UC #20 targets the running executable on Windows (and
`/usr/bin/gcc` on Linux), so its size and wrong-key match differ from the AI
Studio run while the round-trip stays exact. UC #08 compresses to 82.10 KiB
instead of 82.12 because `sinf` differs by one ULP between msvcrt and glibc;
the round-trip and the 15 detected edges are identical.

## Port notes that were real bugs

- `near` is a macro in `windef.h`; the UC #18 variable had to be renamed.
- `aligned_alloc` is not portable on MinGW: `_aligned_malloc` /
  `_aligned_free` (mismatched free corrupts the Windows heap).
- `mmap` in UC #04 becomes `VirtualAlloc` / `VirtualFree`.
- UC #02's decoder originally read the original signal for the first 4
  samples; it now runs blind (predictor = 0 before t=4), as the other use cases
  already did, so `memcmp == 0` is a real round-trip.

All twenty use cases are in this tree (`batch1`–`batch4`).
