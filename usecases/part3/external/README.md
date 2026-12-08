# External reference sources

These files are **reference sources for prototypes that are not built or verified
in this repository**. They come from the Linux 8-core run and are kept so they can
be reworked on Linux, GPU or other machines.

They are **not executed here**, not covered by CI, and carry no correctness claim
from this repo. The verified versions of the other prototypes live in
`usecases/part3/xeno_wild.c`, `xeno_wild2.c` and `xeno_system.c`.

Exception (issue #12): the Unified-4K router in `unified4k_selfspec.c` is now a
library entry point (`unified4k_route()`, header `unified4k_router.h`) wired into
`cli/xeno.c` as `xeno r`; it is built by CI and executed here. See
`benchmarks/RESULTS_ROUTER_CLI.md`. The rest of the file (the TriStream/transformer
part) is still reference-only.

## Stored

| File | Prototype | Notes |
|---|---|---|
| `unified4k_selfspec.c` | F Unified-4K router + G self-speculative | Unified-4K complete; the transformer keeps the raw path, the T0/T1 draft helpers are not included. **Router now built into the CLI** (`xeno r`, issue #12); transformer part still reference-only |
| `coprime_cipher_stego.c` | #1 Coprime-Cipher & Stego | needs a tANS with a parameterizable spread delta |
| `timetravel_debugger.c` | #5 TimeTravel-Debugger | 100-step reversible replay, long runtime |
| `zerocopy_moe.c` | #7 ZeroCopy-MoE | 8-expert v7 routing, long runtime |

The four sources pass a **compile-only check** (`gcc -c`) with MinGW on the
2C/4T Windows rig; they are not executed there — except the Unified-4K router of
`unified4k_selfspec.c`, which is built into `cli/xeno.c` (`-DUNIFIED4K_LIB`) and
executed by CI and locally (issue #12, `benchmarks/RESULTS_ROUTER_CLI.md`).

## Batch of 10 (Linux run, AVX2 / POSIX / Python ctypes)

Kept as-is from the Linux 8-core run. `xeno.h` is the AVX2 v7 encoder/decoder
header the first and third files include as `/tmp/xeno.h`.

| File | Prototypes | Reported on that machine |
|---|---|---|
| `xeno.h` | AVX2 v7 encode/decode single-header | used by #1, #2, #8 |
| `xeno_next_1234.c` | #1 Repo-Forge, #2 DDP-GradSync, #3 Adversarial-Voice-Shield, #4 Fractal-L1-tANS, ctypes entrypoint | #1 scalar 6.18 → AVX2 10.48 GB/s (1.69x); #2 75.05 %, 0.74x on simulated 10GbE (slower); #3 20/20 scrubbed, SNR 46.4 → 169.0 dB; #4 55.96 % → 31.34 % |
| `xeno_next_56710.c` | #5 Bidirectional-tANS, #6 Piggyback-Telemetry, #7 KV-Semantic-Eviction, #10 Subbotin-8Way-SIMD | #5 recovery 54.4 % → 93.8 %; #6 60.53 %, SNR 151.1 dB, telemetry exact; #7 FIFO 0/10 vs ExpNorm 10/10; #10 decode 1.28x |
| `xeno_next_89.c` | #8 Lazy-Safetensors, #9 3DGS-1M-Splat packer | #8 200/2048 pages touched, 69.2 us/fault; #9 28.00 → 20.44 MB (73.00 %), 7.75 GB/s |
| `xeno_3dgs_webgpu.html` | WGSL Top7-3Bit 3DGS unpacker demo | shader compiled in a browser check, never run here |

Checks done in this repo, with the sources left unmodified:

- `xeno_next_56710.c` passes `gcc -c` with MinGW.
- `xeno_next_1234.c` passes `gcc -c` only in a TEMP copy where the `/tmp/xeno.h`
  include is repointed and a MinGW `aligned_alloc` shim is added.
- `xeno_next_89.c` does **not** compile on Windows: `sys/mman.h`, `mmap`,
  `sigaction` are POSIX-only. It is meant for Linux.
- The HTML artifact needs a WebGPU browser; it is not run here.

Honest scope: #2 is a loss on 10GbE (0.74x) and only wins on thin links or sparse
gradients; #3's SNR gain is on a synthetic two-tone signal; #7's recall depends on
the injected high-norm anchors; #8's per-fault latency includes OS signal cost.

### Split per feature

The same 10 prototypes are also split one-per-file under `features/`, each with
its own `main`, minimal dependencies and a header documenting purpose, algorithm,
reported result, honest scope, portability, build command and rework directions.
See `features/README.md`. The original grouped files above are kept unchanged.

## Reimplementations (written in this repo, not the originals)

The original sources for these two were never made available as text. What is
stored is a **reconstruction from the documented behaviour**, clearly not the
external code and not expected to reproduce the paper numbers:

| File | Reconstructs | Caveat |
|---|---|---|
| `reimpl/a1_a4_swiglu_lut.c` | A1/A4 trained SwiGLU + LUT-ALU SiLU + T0/T1 draft split | 2 layers instead of 6; SGD on a toy task |
| `reimpl/unified4k_bw_aware.c` | BW-aware Unified-4K tile router | cost model only (no codec); decode-cost weights are estimates |

Both run here (`gcc -O2 -ffp-contract=off ... -lm`). On this rig the A1/A4
reimplementation gives `train_acc=100 %`, T0 `58.3 %`, T1 `100 %`; the BW-aware
router reproduces the documented dense/Adam rows closely (73.13 % vs 73.18 %,
78.39 % vs 78.25 %) but diverges on ReLU and Mixed, because the per-mode
decode-cost weights are a guess.

## Still to be stored

| Artifact | Status |
|---|---|
| A1/A4 trained SwiGLU + LUT-ALU (`xeno_a1_a4.c`) | **original source unavailable**; a reimplementation is in `reimpl/` |
| BW-aware Unified-4K (`bench_unified_bw_aware`) | **original source unavailable**; a reimplementation is in `reimpl/` |
| A3 long-context 32K (`xeno_a3_longctx.c`) | **full source not available** (only its output and a patch were shared) |
| Original CLI (`/tmp/xeno.c`) | superseded by `cli/xeno_cli.c` in this repo |

If you have the missing originals, drop them here and update this table.

## Reported on the Linux run

Cipher entropy 7.9876 b/B with the wrong key matching 21.37 %, replay 13.88 % at
445.9 MiB/s with NaN pinpointed at step 73, 1.94x for Top-2 MoE routing with a
2/2 expert match, and the BW-aware router at 73.18 % / 18.95 GB/s on dense.

## Build

```
gcc -O3 -march=native -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp <file>.c -o <file> -lm
```
