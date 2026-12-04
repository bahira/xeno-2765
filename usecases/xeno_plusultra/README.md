# XENO PLUS-ULTRA

Four more batches (20 experiments) extending the bucket-factoring idea: exact
integer arithmetic in `int64_t` buckets, AVX2 `vpmaddwd` with zero float
instructions, a Freivalds proof mod `2^61-1`, and a set of system / signal /
JIT use cases. They share the engine in
[`../xeno_bucket/xeno_bucket_common.h`](../xeno_bucket/xeno_bucket_common.h).

Same source builds on Linux and Windows.

```
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off plus_ultra1.c -lm -o plus_ultra1
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off plus_ultra2.c -lm -o plus_ultra2
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off plus_ultra3.c -lm -o plus_ultra3
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off plus_ultra4.c -lm -lbcrypt -o plus_ultra4   # -lbcrypt: Windows only
```

## Results on Windows (MinGW gcc 15.2, 4 cores)

```
[D1]
[PLUS-ULTRA #01 AVX2 vpmaddwd BF16 (0 Floats!)] 64K MACs in 9.1 us | B_avx==B_sc memcmp==0? EXACT | |y-gt|=0.00e+00
[PLUS-ULTRA #02 Freivalds GF(2^61-1) Proof] Honest=VERIFIED | 1-Bit Server Cheat Caught=100% CAUGHT (Pr_miss <= 2^-61)
[PLUS-ULTRA #03 Tropical Max-Plus Semiring] Scanned 1/128 tiles (99.2% pruned) | MaxIdx=12345 (gt=12345) -> EXACT
[PLUS-ULTRA #04 Integer Bucket Moments L1/L2/L4] Kurtosis=2.74281 (gt=2.74281) | err=2.66e-15 -> EXACT
[PLUS-ULTRA #05 Reversible 5/3 Wavelet in phi32] Half-Res LOD + avg|detail|=212.2 ULPs | memcmp==0: EXACT

[D2]
[PLUS-ULTRA #06 Solid 4-Binary Archive] 3162.0 KiB -> 2375.2 KiB (75.12%) | SHA-256=MATCH
[PLUS-ULTRA #07 Shamir GF(256) 2-of-3 tANS-Key] All 3 pairs {1,2},{1,3},{2,3}=RECONSTRUCTED | Coprime Key=1397 -> EXACT
[PLUS-ULTRA #08 UTXO Ledger tANS + Double-Spend] 512 KiB IDs -> 3.09 KiB (2.42%) | Double-Spends=5/5 (FP=0) | memcmp==0: EXACT
[PLUS-ULTRA #09 AVX2 JSON Structural Lexer] 4.00 MiB scanned in 0.35 ms (12.1 GB/s!) | Tokens=803160/803160 | tANS=56.92% | memcmp==0: EXACT
[PLUS-ULTRA #10 Shared-Memory Ring IPC] 2.00 MiB -> 1.54 MiB (76.82%) in 35.70 ms | SHA-256=MATCH

[D3]
[PLUS-ULTRA #11 Radon Sinogram AR(2)] 360 KiB -> 30.75 KiB (8.54% | x11.71) | Metal Streaks=2/2 (FP=0) | memcmp==0: EXACT
[PLUS-ULTRA #12 Quantum Surface Code d=15] 128 KiB -> 7.70 KiB (6.02% | x16.61) | Defects=4159/4159 | memcmp==0: EXACT
[PLUS-ULTRA #13 Supersonic Doppler CPA] True CPA=16000 vs AR(2) Zero-Doppler Lock=16005 (err=5 samples = 0.5 ms)!
[PLUS-ULTRA #14 SIR Epidemic Graph] 512 KiB -> 233.49 KiB (45.60% | x2.19) | Mutations=3/3 (FP=0) | memcmp==0: EXACT
[PLUS-ULTRA #15 SH-L2 Photonic Light Probes] 576 KiB | T0 (25% BW) Instant GI cos=0.999742 -> EXACT

[D4]
[PLUS-ULTRA #16 CSPRNG vs Self-Binary] CSPRNG=100.88% (Incompressible!) | Self-Binary=104.7 KiB->69.89% (SHA256=MATCH)
[PLUS-ULTRA #17 Bucket Cross-Correlation] 8K BF16 Signal | Peak Lag=5321 (true=5321, peak=140.82) -> EXACT
[PLUS-ULTRA #18 Bare-Metal Zero-Malloc tANS] 0 heap allocs | 32 KiB -> 17.39 KiB (54.34%) | memcmp==0: EXACT
[PLUS-ULTRA #19 Recursive 2-Stage memfd JIT] StageB unpacked+tail-jumped StageC -> got=0xcafeef61 (exp=0xcafeef61) -> EXACT
[PLUS-ULTRA #20 ABSOLUTE APEX] SIGSEGV+W^X+Coprime-tANS(55B)+AVX2_vpmaddwd+DualBlind+FreivaldsGF(2^61-1) | Traps=1 | Proof=VERIFIED | max|dy|=0.00e+00
```

Every exact value, count and proof result is identical to the reference run.
Machine-dependent figures move: scan/encode timings (4 cores), the archive and
self-binary ratios (they compress the running `plus_ultra*.exe` instead of Linux
system binaries), and the apex kernel size (55 B here).

## Port notes that were real bugs

- x86_64 JIT kernels: System V takes arguments in `rdi/rsi/rdx`, Windows x64 in
  `rcx/rdx/r8` (and `r8d` for the `int` chunk count). Stage B (#19) and the AVX2
  `vpmaddwd` kernel (#20) are assembled per platform.
- Two ModRM mistakes in the Windows AVX2 kernel were caught by disassembling
  the emitted bytes: `vpmaddwd`'s memory operand was encoded as `[rcx]`
  (`ModRM 0x11`) instead of `[rdx]` (`0x0A`).
- `aligned_alloc` is not portable on MinGW: `_aligned_malloc` / `_aligned_free`
  (a buffer freed with plain `free()` corrupted the heap in #10).
- #10's `fork()` has no Windows equivalent: the consumer runs as a thread that
  shares the ring, so the dual-process property is Linux-only.
- #16 reads the Windows CSPRNG (`BCryptGenRandom`) and the running executable
  (`GetModuleFileNameA`) instead of `/dev/urandom` and `/proc/self/exe`.
- #20 `memfd_create` + `SIGSEGV` become `VirtualAlloc` + a Vectored Exception
  Handler.
