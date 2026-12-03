# External reference sources

These files are **reference sources for prototypes that are not built or verified
in this repository**. They come from the Linux 8-core run and are kept so they can
be reworked on Linux, GPU or other machines.

They are **not compiled here**, not covered by CI, and carry no correctness claim
from this repo. The verified versions of the other prototypes live in
`usecases/part3/xeno_wild.c`, `xeno_wild2.c` and `xeno_system.c`.

That said, all three sources pass a **compile-only check** (`gcc -c`) with MinGW
on the 2C/4T Windows rig; they are simply not executed there.

| File | Prototype | Why external here |
|---|---|---|
| `coprime_cipher_stego.c` | #1 Coprime-Cipher & Stego | needs a tANS with a parameterizable spread delta |
| `timetravel_debugger.c` | #5 TimeTravel-Debugger | 100-step reversible replay, long runtime |
| `zerocopy_moe.c` | #7 ZeroCopy-MoE | 8-expert v7 routing, long runtime |

Reported on the Linux run (not reproduced here): cipher entropy 7.9876 b/B with
the wrong key matching 21.37 %, replay 13.88 % at 445.9 MiB/s with the NaN
pinpointed at step 73, and 1.94x for Top-2 routing with a 2/2 expert match.

Build on Linux with the usual flags:

```
gcc -O3 -march=native -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp <file>.c -o <file> -lm
```
