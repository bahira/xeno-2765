# XENO Batch E/F/G (`usecases/xeno_batch`)

Windows port of 25 experiments from a Linux run (`Batch E`: #82, #90, #95, #96,
#100; `Batch F`: #101-#120). The Linux path is kept behind `#ifndef _WIN32` in
the same source files; only the OS primitives and the x64 calling convention
differ. `xeno_batch_common.h` holds the platform shims.

Build (Windows, MinGW-w64 gcc):

```
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp batch_e.c -lm -o batch_e.exe
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp batch_f.c -lm -o batch_f.exe
```

Linux is the same command without `.exe` (and `-lpsapi` is not needed).

## Port notes (Windows)

- `SIGSEGV` + `mmap`/`mprotect`/`madvise` (#105, #120) become a vectored
  exception handler + `VirtualAlloc(MEM_RESERVE)`/`VirtualProtect`/
  `VirtualFree(MEM_DECOMMIT)`, matching `hyperion` and `wild1`.
- `memfd_create` + `mmap` W^X (#104) becomes `VirtualAlloc` + `VirtualProtect`;
  `explicit_bzero` becomes `SecureZeroMemory`.
- `/proc/self/exe` (#117) becomes `GetModuleFileNameA` + `fopen`.
- The JIT shellcode in #104 follows the ABI: first `int` argument is `ECX` on
  Windows x64, `EDI` on System V. The bytes differ; the FNV-1a check is computed
  from the platform's own plaintext.
- `aligned_alloc` is `amalloc` (`_aligned_malloc`), and every aligned pointer is
  freed with `afree` (`_aligned_free`); plain `free` on such a pointer corrupts
  the Windows heap.
- `g_faults` is `volatile` (a non-volatile counter was folded to 0 by `-O3`, so
  the fault count read 0 instead of ~197).
- No sanitizer on Windows: this MinGW has no `-lubsan`/ASAN runtime. The
  ASAN+UBSAN audit of the original run is Linux-only.

## Real output here (Windows, 4-core machine)

`batch_e.exe`:

```
=== XENO BATCH E NATIVE C + AVX2 + __int128 SILICON AUDIT ===
[#82 Kulisch-Lanczos] f32=2.718282 f64=2.718282 XENO=5.859874487 err=8.692e-08
[#90 Bucket-Verlet] 1T==8T memcmp==0: PASS (1T=1865.3 us)
[#95 Bucket-Kalman] naive_f32=0.000000e+00 (COLLAPSED) | exact_bucket=9.999999975e-07
[#96 Damped-Pole Splice] clean_max=3.25e-15 | splice_span=[260..291] peak=0.1031
[#100 OMEGA-GENESIS AVX2] 64K_MACs=8.70 us avx==sc:1 Freivalds:1 CheatCaught:1 NaNHeal:1 max_err=1.19e-07
```

`batch_f.exe`:

```
=== XENO BATCH F (#101-#120): 20 NATIVE C + AVX2 + BMI2 + OS EXPERIMENTS ===
[#101 Bucket-Softmax] 1T==8T memcmp:1 tot_q16=4465398
[#102 Top7-3Bit+NT AVX2] 4MiB_out=4.02 GB/s max|dy|=0.00e+00
[#103 Bessel-J0 Z-Annihilator] memcmp==0:1 tight_residuals=998/1022
[#104 W^X Coprime+FNV] FNV_ok:1 jit(100)=742
[#105 SIGSEGV Virtual Graph] 200_sparse_derefs faults=197 err=0
[#106 tANS-11 GPR x5] ratio=21.73% Enc=55.8 MiB/s Dec=0.49 GiB/s memcmp==0:1
[#107 Bucket-Integer FFT-1024] max_err_vs_f64=1.791e-04
[#108 Holder K-Means] pruned=84.14% exact=4096/4096
[#109 MED Stego Mesh] wm_match:1 geo_memcmp==0:1
[#110 Dual-Threat AR(4)+NaN-Safe] healed=20/20 max_err=2.98e-07
[#111 Bucket-CG Norm] f32_dot=0.0100 (LOST 0.02!) vs Kulisch_dot=0.020000
[#112 ARC-2099 Ransomware Tripwire] struct=2.849 b/B vs encrypted=8.188 b/B
[#113 Shamir+Coprime LoRA Vault] rec_key=1397 memcmp==0:1
[#114 LeGall 5/3 ECG Z/2^32Z] spikes=17/8 memcmp==0:1
[#115 AVX2 Dual-Blind Cosine] cos=0.501228 err=0.00e+00
[#116 Z-Pole Grid SSO Tripwire] false_trips=0 trip_at_t=203 (onset=200)
[#117 self-exe BCJ+tANS] read=65536 csz=53476 (81.60%) memcmp==0:1
[#118 Gray-Scott MED Skip] skipped=87.50% memcmp==0:1
[#119 Multiple-Root (x-1)^7] f32_horner=1.192e-07 | Kulisch_Bucket=8.882e-16 | gt=1.000e-21
[#120 HYPER-APEX] faults=1 tANS_memcmp==0:1 AVX2_dot==GT:1 Freivalds_F61:1
```

Numbers that depend on the machine or the binary (bandwidths, `#117` ratio
because the executable content differs, `1T` time) are not comparable to the
Linux run; the exactness checks are.

## Honest limits of these experiments

- `#102` `max|dy| = 0` is expected: the reference is the same LUT the unpacker
  indexes, so this checks the unpack algebra, not a real model error.
- `#108` prunes 84% only because the vectors are block-structured (8 clusters in
  32D). On isotropic Gaussian vectors the same bound prunes ~1% (`Hölder` stays
  correct, just loose).
- `#114` detects 17 edges for 8 injected spikes: a zero-crossing doubles the
  wavelet detail, so the count over-reports while the reconstruction is exact
  (`memcmp == 0`). Threshold on physical amplitude, not raw detail.
- `#119` compares the float32 Horner result to an exact sum of rounded `double`
  terms: `8.88e-16` is the exactness of that sum, not of the polynomial
  (each term was already rounded by `pow`).
- `#107` `1.79e-04` absolute error is the Q24 twiddle quantization, not float
  rounding.

## Batch G (#121-#140) - Linux-only, pasted run

`batch_g.c` + `gpr_kern.c` are archived from the user's Linux run. Unlike
Batch E/F they are **not ported**: they need `fork()`, `memfd_create()`, pipes,
`/proc/self/status`, a `SIGSEGV` handler and GNU nested functions. This Windows
machine (MinGW only, no WSL distribution installed) cannot build or run them,
so the outputs below were not reproduced here.

Build (Linux):

```
gcc -c gpr_kern.c -o gpr_kern.o -O3 -mbmi2 -mgeneral-regs-only
gcc batch_g.c gpr_kern.o -o batch_g -O3 -march=native -ffp-contract=off -fopenmp -lm
# audit build: add -fsanitize=address,undefined and run with
# ASAN_OPTIONS=allow_user_segv_handler=1
```

Reported output (user's Linux run; ASAN+UBSAN build first, then plain `-O3`):

```
=== XENO BATCH G (#121-#140): THE 20 SILICON MIRACLES ===
[#121 Raw AVX2 JIT Assembler] bytes=94 FNV:1 dot==GT:1 dt=32.96 us
[#122 1.00 GiB Virtual Arena] 500_rand_derefs faults=500 err=0 VmHWM=200.90 MiB (ratio=5.1x)
[#123 -mgeneral-regs-only Kernel] csz=10.08% Dec=0.23 GiB/s memcmp==0:1 Q16_score=512807
[#124 fork+memfd+NaN_Pipe+F61] child_dot=-1595117 Freivalds_ok:1
[#125 IllCond Matrix Residual] f32=0.00e+00 (ZEROED!) vs Kulisch=1.000000e-04
[#126 AVX2 RoPE 1-Step] AR2_exact=72.64% -> RoPE1_exact=100.00% (0.18 GB/s)
[#127 Zero-Loss BF16 Attention] pruned=63/64 (98.4%) peak_score=15.697
[#128 DNA+CRC16] nt=180 homopolymers=0 CRC=0xDF82 match:1
[#129 Subbotin Range Coder] trap_iters=2 b/sym=1.2402 memcmp==0:1
[#130 rANS 128-bit Reciprocal] Fs_1..4096_errors=0
[#131 Dual Backdoor Shield] ExpAtk_MRI=1 | StealthMantissa_Freivalds=1
[#132 XENO-CLOAK] entropy=7.9993 b/B (from sparse) memcmp==0:1
[#133 Unified-4K Router] routes=[1,2,1,1] (1=SIMD,2=tANS)
[#134 Det Monte Carlo VaR] 1T==8T memcmp==0:1 price=8.0028
[#135 ZeroCopy-MoE 2/8] Top2={2,5} exact=1 speedup=21.63x
[#136 Nonlinear Burgers MED Skip] skipped=89.58% memcmp==0:1
[#137 TimeTravel Bisect Debugger] NaN_Pinpoint=Step#67[1337]
[#138 AVX2 NDJSON Structural Indexer] tokens=118388 rate=3.20 GB/s
[#139 18-Qubit Grover Holder] target=174762 found=174762 norm=1.000000
[#140 XENO-SINGULARITY v3.0] tANS_csz=2785B faults=1 FNV_JIT:1 dot==GT:1 Freivalds_F61:0 Child_VmHWM=271.41MiB
```

Release `-O3` highlights from the same run:

```
[#121] dt=21.44 us
[#122] VmHWM=4.96 MiB (ratio=206.3x)
[#123] Dec=0.19 GiB/s
[#126] RoPE1_exact=100.00% (0.29 GB/s)
[#135] speedup=4.46x
[#138] rate=7.07 GB/s
[#140] Freivalds_F61:0 Child_VmHWM=16.11 MiB
```

`#140` was then re-run after changing the two Freivalds seed derivations from
`* 1e6` to `* 1024.0` (see the header of `batch_g.c`); the archived source is
that final variant and `Freivalds_F61` becomes `1` in both builds
(`Child_VmHWM` 272.14 MiB ASAN, 12.91 MiB `-O3`).

## Honest limits of Batch G

- `#122` the large-to-one ratio is real demand paging (16-page LRU +
  `MADV_DONTNEED`), but the ASAN row (200.90 MiB, 5.1x) is shadow-memory
  overhead. The honest figure is the release one: 4.96 MiB for 500 random
  dereferences over 1 GiB.
- `#123` the objdump proof (0 XMM/YMM lines, 6 `bzhi`) is a real constraint
  check; it also reproduces with this machine's MinGW gcc (`-mgeneral-regs-only`).
  The 10.08% ratio is on a skewed synthetic input (7/8 of bytes are
  `121`) and 0.19-0.23 GiB/s is slow by design for a GPR-only decoder.
- `#126` `RoPE1_exact = 100%` is by construction: the predictor consumes the
  exact `(X, Y)` pair that generated `X`. `AR(2)` sees `X` alone, so it must be
  approximate. This shows the rotation is one-step exact, not a compression
  result; 0.29 GB/s.
- `#127` "Zero-Loss" is not demonstrated: only the prune count and a peak score
  are printed. There is no comparison of a pruned attention output against
  exact attention, and the Hölder threshold `2.5` is arbitrary.
- `#131` the "Spectral-MRI" branch is a direct exponent-field comparison, not a
  spectral method. Only the Freivalds branch is a real detector.
- `#135` the speedup mixes 2/8 sparsity with AVX2 against a scalar dense loop;
  4.46x is not a clean 4x. The sparse dot is never compared to the dense one,
  only the routing is checked.
- `#136` `memcmp == 0` is real but the two grids are updated from each other;
  the 89.58% skip count is the real measurement.
- `#139` 10 Grover iterations against ~402 optimal: the success amplitude is
  tiny and `found` comes from max-exponent tile selection. It is a demo, not a
  quantum advantage.
- `#140` `faults = 1`: a single page (2048 `int16`) of the 1 GiB arena is
  touched. The arena is mapped and the handler works, but it is not exercised
  at scale. The seed fix makes the challenge stable under the 1-ULP healing
  difference; it does not strengthen the proof, and seeds derived from a healed
  float remain fragile by design.
