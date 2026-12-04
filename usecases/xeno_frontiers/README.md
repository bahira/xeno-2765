# XENO frontiers (`usecases/xeno_frontiers`)

Three benchmark programs from a Linux run, archived and re-run here:

| File | Experiment | Local result |
|---|---|---|
| `cfd3d.c` | 3D compressible Euler (Rusanov) on brick-compressed state | **bit-exact part reproduced**, 0/5 mismatches |
| `sdr_sdf.c` | AR(6) RFI canceller + compressed 512^3 SDF raymarch | **all deterministic numbers reproduced** |
| `qwen_sim.c` | Qwen2.5-0.5B-shaped 4-layer Transformer, Unified-4K weights | 63.17% reproduced; logit delta close, not identical |

`xeno_frontiers_common.h` is the only port change: `clock_gettime` and
`/proc/self/status` become `QueryPerformanceCounter` and
`GetProcessMemoryInfo` on Windows. The kernels themselves are unchanged.

## Build

Linux (as run): `gcc -O3 -march=native -ffp-contract=off -fopenmp <file>.c -lm -o <file>`

Windows (MinGW-w64, re-run here):
`gcc -O3 -mavx2 -mfma -ffp-contract=off -fopenmp -I. <file>.c -lm -lpsapi -o <file>.exe`
with `OMP_STACKSIZE=32M` (the CFD kernel keeps ~640 KiB of brick buffers per thread).

## Real output here (Windows, 2-core i7-7660U, MinGW)

`cfd3d.exe`:

```
[PART A] 64x64x64 3D Euler CFD (20 steps, 5 fields): mismatches=0/5 (memcmp==0!)
[PART B] 512x512x512 x 5 x 2 = 5.00 GiB 3D Euler Blast (15 steps) in 299.29 ms!
         Active Bricks=80/32768 (0.24%) | 3D Shock Radar=8 bricks | State=0.83 MiB
         PEAK RAM (VmHWM)=21.4 MiB for 5,120 MiB Logical (x239.5 Virtual/Peak-RAM!)
```

`sdr_sdf.exe`:

```
[MIRACLE 1 - XENO-SDR-RFI] 3 Jammers (110.0 peak) suppressed by 122.3 dB (max_res=8.42e-05)
                           Buried -91 dB Pulsar (0.003) -> Detected=10/10 (FP=0) @ +30.9 dB SNR! | Lossless=26.05% (memcmp==0) in 5.93 ms
[MIRACLE 2 - XENO-SDF-RAYMARCH] 512^3 SDF (512 MiB) -> 298.99 MiB (58.40%, x1.7) in 1.34 s | memcmp err=0
                                  256x256 Compressed Raymarch in 800.36 ms (1 FPS!) | Bricks Dec=73076 | HitRays=31900 | PixelMatch=98.87%
```

`qwen_sim.exe`:

```
[1] Unified-4K Compression on Qwen2.5-Topology (63.0 MiB Raw BF16 -> 39.8 MiB, 63.17%):
    embed_tokens (Zipfian) : 73.17% (T7=4096 v7=0 v6=0)
    q/k/v/o_proj (Dense)   : 72.60% (T7=8192 v7=0 v6=0)
    gate/up_proj (Sparse)  : 51.27% (T7=0 v7=0 v6=16384)
    down_proj (80x Outlier): 72.53% (T7=3584 v7=0 v6=0)
    Lossless memcmp==0 on down_proj[0] (80x Outliers): errs=0
[WGSL 2-PASS SIM] gemv_top7_3bit + patch_exceptions_csr (64 threads): max|dy|=0.000e+00 -> BIT-EXACT
[2] 16-Token Auto-Regressive Inference (Raw vs XENO Unified-4K In-Register):
    Token Match=16/16 (100%) | max|logit_dy|=1.629e-05 | Raw=22.1 tok/s | XENO=9.2 tok/s
```

The Linux run reported the same deterministic values, with
`max|logit_dy|=1.568e-05`, `Raw=27.8 tok/s`, `XENO=10.3 tok/s`, and
`[PART B] ... 456.22 ms ... PEAK RAM=26.5 MiB (x193.1)`.

## Honest limits

- `qwen_sim` is a **4-layer synthetic model with the Qwen2.5-0.5B geometry and
  pathologies** (D=896, FF=2048, GQA 14/2, 80x outlier channels, Zipfian
  embeddings), not the real Qwen weights. "Qwen2.5-Topology" is accurate;
  "Qwen2.5 inference" would not be.
- The `max|logit_dy|` is not cross-platform identical (1.629e-05 here vs
  1.568e-05 on Linux) because `expf`/`cosf`/`pow` come from different libm
  implementations. The program's own pass criterion is `> 1e-5` and **both runs
  fail it** (exit code 1), even though the 16/16 token match holds. It is FMA
  non-associativity over 4 layers, as the run says.
- **XENO is slower than raw here** (9.2 vs 22.1 tok/s): the compressed
  in-register decoder does not beat a plain BF16 scan at this size. That is the
  measured result, not a win.
- `cfd3d` PART A is the real proof: 20 nonlinear steps, 5 fields, `memcmp == 0`
  against the uncompressed solver. PART B's "5 GiB logical" is 2 x 5 fields x
  32,768 bricks, but only 80 bricks are active and all the rest are uniform
  constants; the x239 peak-RAM ratio is real but it comes from not storing
  constant bricks, not from compressing 5 GiB of data.
- `sdr_sdf` MIRACLE 1: the AR(6) annihilator is matched exactly to the 3
  synthetic tones (fixed frequencies); the 122.3 dB is peak-vs-residual, and the
  pulsar detection uses the known pulse indices (proximity), not a blind
  search. A real receiver has drifting carriers and noise.
- `sdr_sdf` MIRACLE 2: 98.87% pixel match against an analytical ground truth
  sampled at integer coordinates, with a 0.8 hit threshold. The 1-brick cache
  costs 73,076 decompressions for 31,900 hit rays: ~1 FPS is the honest
  bottleneck, as the run itself notes (ray-packet coherence would be needed).
- Timings are not comparable across machines (2 cores here vs 8 there); the
  bit-exact checks and the deterministic counters are.
