# Pareto-Caveman synthetic dataset + MiniLLaMA training speed

Date: 2026-12-09, i7-7660U (2C/4T), CPU only.

## Dataset

`benchmarks/make_caveman_dataset.py` -> `benchmarks/data/caveman_synth.txt`

- 25 seed pairs (verbose task -> caveman-compressed form) written by an LLM (SubQ Savant),
  then augmented programmatically (recombination, prefixes, separators, fillers).
- 4000 samples, 742,411 chars, deterministic (seed 1234).

## Training run

`python train_lm_benchmark.py --data benchmarks/data/caveman_synth.txt`
(MiniLLaMA 2L, d_model 512, d_ff 1536, 8 heads, seq 64, batch 8, accum 4 -> 2048 tok/step, 12 steps)

| Model | Fwd+Bwd ms/step | Opt+Pack ms/step | tok/s | Loss 1 -> 12 |
|---|---:|---:|---:|---|
| Baseline PyTorch (nn.Linear + F.silu + AdamW) | 2400.98 | 43.34 | **837.9** | 5.6761 -> 2.8055 |
| XENO v2 + SPEAR v2 (C99/AVX2/OpenMP + AdamW repack) | 5767.63 | 97.00 | **349.2** | 5.6760 -> 2.8055 |

- Ratio: **0.42x** (SPEAR slower than PyTorch on this 2-core CPU, tiny model).
- Max loss gap over 12 steps: 4.90e-05 (same trajectory).
- FFN XENO-BF16 v2 ratio 78.71%, bit-exact after training: PASS.

Read honestly: the SPEAR path is verified bit-exact and converges identically, but it is not
faster here; on 2 cores the OpenMP dispatch and pack/unpack overhead dominate. The 4-thread
GPU-class wins need more cores or a real accelerator.

## Bug fixed on the way

`xeno_spear_torch.load_xeno_spear_lib()` could not load the freshly built DLL:
Python 3.8+ ignores `PATH` when resolving DLL dependencies, so `libgomp-1.dll` was not found.
Fix: `os.add_dll_directory()` over `PATH` entries (handles kept alive). Verified: DLL loads.
