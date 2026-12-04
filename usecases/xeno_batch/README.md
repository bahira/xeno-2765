# XENO Batch E/F (`usecases/xeno_batch`)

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
