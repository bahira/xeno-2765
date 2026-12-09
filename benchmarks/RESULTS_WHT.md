# Hadamard / EXL3 inspiration: measured verdict

Source of inspiration: [catonooka/nefon](https://github.com/catonooka/nefon) and the
`Qwen4-35B-A3B-Heretic-*-EXL3-4.0bpw` cards on Hugging Face. EXL3 quantizes to 4 bpw with a
`mul1` codebook and a WHT-128 Hadamard rotation; the question here was whether any of that
transfers to our **lossless** BF16 codec.

Bench: `benchmarks/bench_wht_codec.py` (real Qwen2.5-0.5B-Instruct BF16 tensors, `bin/xeno.exe p`).

| tensor | KiB | plain | WHT128* | mono | mono+delta | mono+Haar3 | alloc |
|---|---:|---:|---:|---:|---:|---:|---:|
| embed_tokens | 265888 | 66.35% | 66.27% | 75.24% | 100.05% | 100.05% | 66.35% |
| L0 q_proj | 1568 | 67.72% | 67.51% | 79.37% | 100.05% | 100.05% | 67.72% |
| L0 v_proj | 224 | 66.74% | 66.35% | 76.56% | 100.06% | 100.06% | 66.74% |
| L12 down_proj | 8512 | 66.81% | 66.51% | 75.93% | 100.05% | 100.05% | 66.81% |
| L12 gate_proj | 8512 | 66.78% | 66.54% | 76.16% | 100.05% | 100.05% | 66.78% |
| L12 up_proj | 8512 | 66.58% | 66.29% | 75.44% | 100.05% | 100.05% | 66.58% |
| **total** | 293216 | **66.39%** | **66.29%** | 75.32% | 100.05% | 100.05% | 66.39% |

`WHT128*` is a lossy upper bound: float32 WHT-128 per block, rounded back to BF16
(max abs error 2.4e-4..3.7e-3). It is not admissible in a bit-exact `.xnt`, and even as an
upper bound it gains **0.10 point** (0.15% relative). `mono`, `mono+delta`, `mono+Haar3` are
exact integer bijections on the 16-bit pattern (roundtrip asserted bit-for-bit before any size
was trusted): the monotone float-flip map already loses 9 points, and any differencing makes the
stream incompressible (100.05%).

Why: our codec's gains come from the sign/exponent/mantissa plane structure. Hadamard helps a
4-bit codebook quantizer (it spreads outliers before a lossy grid); entropy coding of exact
16-bit patterns already exploits that structure, and differencing destroys the planes.

## bpw allocator

On the real pack (`qwen4-work/model-00031-of-00033.safetensors.xnt`, 174 tensors):

- raw 3805.8 MiB -> stored 2536.5 MiB = **66.65% (10.66 bpw)**
- tensors stored larger than raw: **0** -> optimal per-tensor allocation already reached (gain 0)
- 50/174 tensors fall back to `raw` but they are only 0.01% of the raw bytes (tiny tensors)
- per-tensor ratio spread: min 66.28%, median 67.74%, max 100.00%

EXL3's mixed 4/6/6/4 bpw allocation is a rate-quality trade-off for a lossy quantizer. In a
lossless packer with one mode plus raw fallback, greedy is already optimal; a real allocator
would only pay off with several lossless modes per tensor, which we do not have.

## Context numbers (not reproduced here)

The EXL3 4.0bpw pack is 30.0 GB (20.9 GB model + 10.56 GB n-gram table) at 4.08 bpw, lossy.
Our lossless pack is ~2.5x larger in bpw terms, but bit-exact. The 10.56 GB n-gram table is a
natural target for the XENO codec. PHOTON (8x prefill adapter) and DFly2 (speculative draft head)
are GPU-only ideas relevant to #13, not measurable on this machine.
