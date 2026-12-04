# XENO-HYPERION / XENO-OMEGA on this machine

Windows port of the AI Studio experiments (the original code used Linux
`mmap`/`SIGSEGV`/`memfd`/`/tmp`). The same source keeps both platforms: the
Linux path stays behind `#ifdef`, so these files still build on Linux.

## Build (identical command on Linux and Windows, minus `.exe`)

```
# hyperion: tile codec + Top7-3Bit GEMV + virtual pointer
gcc -O3 -mavx2 -mfma -mbmi2 -fopenmp hyperion.c -lm -o hyperion[.exe]
gcc -O3 -mavx2 -mfma -mbmi2 -fopenmp -DHYPERION_AVX2 hyperion.c -lm -o hyperion_avx2[.exe]

# omega: 4 chained primitives
gcc -O3 -mavx2 -mfma -fopenmp omega.c -lm -o omega[.exe]

# wave: 2D PDE on compressed tiles; trinity: DNA + OLAP + cloak
gcc -O3 -mavx2 -mfma -fopenmp wave.c -lm -lpsapi -o wave[.exe]
gcc -O3 -mavx2 -mfma -fopenmp trinity.c -lm -lpsapi -o trinity[.exe]
```

(`-lpsapi` is only needed on Windows, for the peak-RSS counter; drop it on Linux.)

`-DHYPERION_AVX2` switches the RoPE predictor to AVX2 (`__m256d`). Encoder and
decoder must be built the same way; the scalar build is the default.

Machine here: Windows, 4 cores, 15.9 GB RAM, gcc 15.2.0.

## Run

```
hyperion.exe synth 32768          # 2 GiB synthetic RoPE tensor
hyperion.exe virt 4              # 4 GiB logical pointer over the compressed arena
python dump_qwen.py              # dump Qwen2.5-0.5B tensors to .bf16
hyperion.exe weights embed_tokens_151936x896.bf16 151936 896 gemv
omega.exe
```

## Reproduced results

Synthetic RoPE tensor, 2.00 GiB (32768 tiles of 256x64), scalar and AVX2 builds
both give the identical container:

```
[1] 2.00 GiB synthetic RoPE -> 94.05 MiB (4.59% | x21.78)
[2] bit-exact roundtrip (1000 random tiles): mismatches=0
[3] Holder scan over 2.00 GiB: pruned 99.9664% | needles 11/11
```

Same as the AI Studio run (94.05 MiB, 4.59%, x21.78, 99.9664%, 11/11). Pipeline:
1-step complex-rotation RoPE predictor -> `phi32` residual -> 2-bit codes
(0 / -1 / +1 / other) -> zero-gap 5-way tANS (TLOG=11, `_bzhi_u64`) -> ZigZag
varint exceptions. On this 4-core machine the AVX2 build decodes ~1.3x faster
than the scalar one; the ratio does not change.

Virtual pointer, 4 GiB logical through a plain `float*`:

```
[1] 4.00 GiB compressed to 188.11 MiB (4.59%)
[2] 2000 random derefs: faults=1996 err=0 avg=907.4 us (LRU 16 MiB)
[3] peak RSS 188.1 MiB for 4096 MiB logical (x21.8)
```

Scaled to 28 GiB logical (AVX2 build, `hyperion_avx2.exe virt 28`):

```
[1] 28.00 GiB compressed to 1316.75 MiB (4.59%) in 46.20 s
[2] 2000 random derefs over 28.00 GiB: faults=2000 err=0 avg=246.6 us (LRU 16 MiB)
[3] peak RSS 1316.7 MiB for 28672 MiB logical (x21.8)
```

Same container size as the AI Studio 28 GiB run (1316.75 MiB, 4.59%, x21.77).

On Windows this is `VirtualAlloc(PAGE_NOACCESS)` + a vectored exception handler
+ LRU `MEM_DECOMMIT`; on Linux `mmap PROT_NONE` + `SIGSEGV` + `madvise`.

## XENO-OMEGA (omega.c)

```
[STAGE 1] polymorphic W^X JIT: got=0x85fbd1bb25c1 -> EXACT | wrong-key RET=0
[STAGE 2] stego 256 B (SNR=156.8 dB) + 100 Rowhammer flips -> healed=100/100 (FP=0) | payload=INTACT
[STAGE 3] ZeroCopy-MoE (256 MiB -> 185.5 MiB): full=25.73 ms vs MoE=11.77 ms (x2.19) | Top2=EXACT (5,2) | max|dy|=1.78e-15
[STAGE 4] TimeTravel (50.0 MiB trace -> 5.61 MiB, 11.22% / x8.91): NaN=Step#67[idx=42424] | replay EXACT
ALL 4 STAGES PASSED
```

Port notes that were real bugs to fix:

- Stage 1 machine code: System V passes `a,b` in `rdi/rsi`, Windows x64 in
  `rcx/rdx`, so the shellcode differs per platform.
- Stage 1 memory: `memfd_create` + `mmap PROT_EXEC` on Linux,
  `VirtualAlloc(RW)` + `VirtualProtect(PAGE_EXECUTE_READ)` on Windows.
- Anything from `_aligned_malloc` must be freed with `_aligned_free`
  (`free()` corrupts the Windows heap).

## XENO-WAVE-12G (wave.c)

2D acoustic wave PDE solved on compressed tiles (MED predictor + phi32 + RLE),
with a 1-pixel halo exchanged between neighbours, so the full grid is never
materialized.

```
[PART A] 512x512 (100 PDE steps): XENO vs uncompressed -> 100% BIT-EXACT (memcmp==0)
[PART B] 32,768 x 32,768 x 3 = 12.00 GiB logical (1.07B cells x 45 steps) in 140.47 ms
         active=48/262144 (0.0183%) | compressed state=0.43 MiB | maxAmp=0.9035 | energy=2405.76
         peak RSS = 17.5 MiB for 12,288 MiB logical (x703.6)
```

`energy` differs by one ULP from the AI Studio run (2405.75) because `expf`
comes from a different libm; Part A still proves the solver is bit-exact
against the naive FP32 solver in the same binary.

## XENO-TRINITY (trinity.c)

```
[MONDE 1 - XENO-DNA-HEAL] 98376 nt DNA (0 homopol=OK, GC=49.9%) -> DNA-to-exec=973 (exp 973) | 40/40 mutations healed (FP=0, maxErr=2.38e-07)
[MONDE 2 - XENO-OLAP-16G] 4,294,967,296 rows (16.00 GiB) -> 1147.65 MiB IN-RAM (7.00%, x14.3) in 23.74 s | memcmp errs=0
                          SQL WHERE val>15 in 21.69 ms: pruned=99.9374% | COUNT=164/164 | MAX=45.40 (GT=45.40)
[MONDE 3 - XENO-CLOAK] raw entropy=4.0000 b/B -> cloaked RAM=7.9993 b/B | checksum=EXACT + wiped
ALL WORLDS PASSED in 24.05 s | peak RSS = 1170.2 MiB (RC=0)
```

The SQL timing is slower than AI Studio (4.81 ms) simply because this machine
has 4 cores instead of 8; the counts and pruning percentage are identical.
The DNA payload executes real x86_64 machine code, with per-platform argument
registers as in omega.

## Real Qwen2.5-0.5B weights (BF16)

| tensor | shape | BF16 | Top7-3Bit | ratio | GEMV max err |
|---|---|---|---|---|---|
| q_proj | 896 x 896 | 1.53 MiB | 1.15 MiB | 75.09% | 2.0e-09 |
| up_proj | 4864 x 896 | 8.31 MiB | 6.16 MiB | 74.13% | 8.7e-10 |
| embed_tokens (tied lm_head) | 151936 x 896 | 259.66 MiB | 193.85 MiB | 74.66% | 2.1e-09 |

All bit-exact after decode (lossless BF16: sign+mantissa byte kept, exponent via
7 hot codes + exact exceptions). Full-matrix AVX2 in-register GEMV on
embed_tokens: 42.3 ms, 6.44 GB/s on raw BF16 equivalent, no BF16 weight ever
materialized.

The RoPE-1step tile codec on the same real weights gives **267%** (x0.37): it
expands them. That predictor only fits smooth rotation orbits; real weight
matrices are not smooth along rows, so nearly every element becomes an
exception. The 4.59% figure is a property of the synthetic signal, not of the
codec.

For scale: the whole checkpoint compressed with the repo codec is 988 MB ->
751 MB (76%), the same ballpark as Top7-3Bit (74-75%) - both lossless.

## Files

- `hyperion.c` - tile codec, Top7-3Bit, AVX2 GEMV, VEH virtual pointer.
- `omega.c` - the four chained primitives.
- `wave.c` - compressed-space 2D wave PDE.
- `trinity.c` - DNA storage/healing, 4.29B-row OLAP, cloak.
- `dump_qwen.py` - extracts BF16 tensors from the safetensors checkpoint.
- `inspect_qwen.py` - prints the checkpoint header.

## Limits

- The GEMV is in-register but the exception patch is scalar per tile.
- The virtual-pointer demo is single-threaded (the LRU is not thread-safe).
- Stage 1 executes a tiny hand-written kernel; it is not a general JIT.
