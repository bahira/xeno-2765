# Pure-C trainer + inference (no Python, no torch)

`benchmarks/train_c_lm.c`: char-level MiniLLaMA-style transformer (RMSNorm, causal
multi-head attention, SwiGLU FFN) with a manual backward and the XENO fused
AdamW + BF16 repack (`xeno_bf16_v3.c`) in the optimizer step.

Build: `gcc -O2 -march=native -fopenmp -std=c99 -I core/bf16 benchmarks/train_c_lm.c core/bf16/xeno_bf16_v3.c -lm -o bin/train_c_lm.exe`

## Correctness: finite-difference gradient check

`bin/train_c_lm.exe --gradcheck` (tiny model V=16 D=8 H=2 L=1 T=6 B=2, every element):

```
GRADCHECK: 920 elements, worst cosine 0.999998 (emb), worst element rel err 4.461e-03 -> PASS
```

## Measured on i7-7660U (2C/4T)

Training on `benchmarks/data/caveman_synth.txt` (B=8, T=64, D=64, H=4, L=2, Df=256, lr 3e-3):

| Run | fwd | bwd | optimizer | tok/s |
|---|---:|---:|---:|---:|
| 300 steps, fused XENO AdamW+repack | 25.45 s | 76.69 s | 1.97 s | **1475** |
| 100 steps, plain AdamW | 8.54 s | 25.41 s | 0.18 s | **1500** |

- Loss goes from ~5.6 to ~2.4 over 300 steps (batch noise included).
- Optimizer per step: plain 1.8 ms, fused 6.6 ms. NOT apples-to-apples: the fused
  kernel also packs the weights to XENO-BF16 (the pack is the cost). The 1.63x in
  `bench_fused_adamw_repack.c` compares AdamW+pack vs AdamW+pack, which is the fair pair.
- Backward is ~3x the forward (naive scalar loops, no BLAS).

Inference (`--generate`, greedy, full recompute, 150 tokens): 84.4 tok/s.

Longer run (1000 steps, then greedy generation in the same process):

```
TIMING fwd 53.54 s | bwd 162.78 s | opt 5.89 s | total 222.20 s | 2304.2 tok/s (B=8 T=64)
--- generated ---
task: t the t the t the t the t the t t the t the t the t the t the se t t t ...
--- inference: 200 tokens in 0.896 s = 223.2 tok/s (full recompute) ---
```

Honest reading: the pipeline trains and generates end to end, but the generated
text is degenerate ("t the t the ...") - a 2-layer char-level model with 1000 steps
is undertrained, and the loss plateau (~2.3) reflects it. The backward is proven
correct by the gradient check; text quality is NOT claimed.

