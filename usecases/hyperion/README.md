# XENO-HYPERION on this machine

Windows port of the AI Studio experiments (the original code used Linux
`mmap`/`SIGSEGV`/`memfd`/`/tmp`). Same algorithms, real measurements.

Build and run (MinGW gcc):

```
gcc -O3 -mavx2 -mfma -mbmi2 -fopenmp hyperion.c -lm -o hyperion.exe
hyperion.exe synth 32768          # 2 GiB synthetic RoPE tensor
hyperion.exe virt 4              # 4 GiB logical pointer over the compressed arena
python dump_qwen.py              # dump Qwen2.5-0.5B tensors to .bf16
hyperion.exe weights embed_tokens_151936x896.bf16 151936 896 gemv
```

Machine here: Windows, 4 physical cores, 15.9 GB RAM, gcc 15.2.0.

## What was reproduced

Synthetic RoPE tensor, 2.00 GiB (32768 tiles of 256x64):

```
[1] 2.00 GiB synthetic RoPE -> 94.05 MiB (4.59% | x21.78) in 9.49 s
[2] bit-exact roundtrip (1000 random tiles): mismatches=0
[3] Holder scan over 2.00 GiB in 8.06 ms: pruned 99.9664% | needles 11/11
```

Identical to the AI Studio run (94.05 MiB, 4.59%, x21.78, 99.9664%, 11/11).
The pipeline is: 1-step complex-rotation RoPE predictor -> `phi32` residual ->
2-bit codes (0 / -1 / +1 / other) -> zero-gap 5-way tANS (TLOG=11, `_bzhi_u64`)
-> ZigZag varint exceptions.

Virtual pointer, 4 GiB logical through a plain `float*`:

```
[1] 4.00 GiB compressed to 188.11 MiB (4.59%) in 69.56 s
[2] 2000 random derefs over 4.00 GiB: faults=1996 err=0 avg=907.4 us (LRU 16 MiB)
[3] peak RSS 188.1 MiB for 4096 MiB logical (x21.8)
```

On Windows this is `VirtualAlloc(PAGE_NOACCESS)` + a vectored exception handler
+ LRU `MEM_DECOMMIT` (Linux used `mmap PROT_NONE` + `SIGSEGV` + `madvise`).

## Real Qwen2.5-0.5B weights (BF16)

| tensor | shape | BF16 | Top7-3Bit | ratio | GEMV max err |
|---|---|---|---|---|---|
| q_proj | 896 x 896 | 1.53 MiB | 1.15 MiB | 75.09% | 2.0e-09 |
| up_proj | 4864 x 896 | 8.31 MiB | 6.16 MiB | 74.13% | 8.7e-10 |
| embed_tokens (tied lm_head) | 151936 x 896 | 259.66 MiB | 193.85 MiB | 74.66% | 2.1e-09 |

All bit-exact after decode (lossless BF16: sign+mantissa byte kept, exponent
via 7 hot codes + exact exceptions). Full-matrix AVX2 in-register GEMV on
embed_tokens: 42.3 ms, 6.44 GB/s on raw BF16 equivalent, no BF16 weight ever
materialized in RAM.

The RoPE-1step tile codec on the same real weights gives **267%** (x0.37),
i.e. it expands them. That predictor only fits smooth rotation orbits; real
weight matrices are not smooth along rows, so nearly every element becomes an
exception. The 4.59% figure is a property of the synthetic signal, not of the
codec.

For scale: the whole checkpoint already compressed with the repo codec is
988 MB -> 751 MB (76%), the same ballpark as Top7-3Bit (74-75%) on the same
data - both lossless, with different decode costs.

## Files

- `hyperion.c` - the port (tile codec, Top7-3Bit, AVX2 GEMV, VEH virtual pointer).
- `dump_qwen.py` - extracts BF16 tensors from the safetensors checkpoint.
- `inspect_qwen.py` - prints the checkpoint header.

## Limits

- The GEMV is in-register but the exception patch is scalar per tile.
- The virtual-pointer demo is single-threaded (the LRU is not thread-safe).
- `memfd_create` self-exec JIT from the original run has no Windows port here
  (it would be `VirtualAlloc(PAGE_EXECUTE_READ)`); not reproduced.
