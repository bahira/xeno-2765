# External reference sources

These files are **reference sources for prototypes that are not built or verified
in this repository**. They come from the Linux 8-core run and are kept so they can
be reworked on Linux, GPU or other machines.

They are **not executed here**, not covered by CI, and carry no correctness claim
from this repo. The verified versions of the other prototypes live in
`usecases/part3/xeno_wild.c`, `xeno_wild2.c` and `xeno_system.c`.

## Stored

| File | Prototype | Notes |
|---|---|---|
| `unified4k_selfspec.c` | F Unified-4K router + G self-speculative | Unified-4K complete; the transformer keeps the raw path, the T0/T1 draft helpers are not included |
| `coprime_cipher_stego.c` | #1 Coprime-Cipher & Stego | needs a tANS with a parameterizable spread delta |
| `timetravel_debugger.c` | #5 TimeTravel-Debugger | 100-step reversible replay, long runtime |
| `zerocopy_moe.c` | #7 ZeroCopy-MoE | 8-expert v7 routing, long runtime |

The four sources pass a **compile-only check** (`gcc -c`) with MinGW on the
2C/4T Windows rig; they are not executed there.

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
