# Vendoring llama.cpp (for real tokens/s, issue #25)

`vendor/llama.cpp/` is a clone and is gitignored; recreate it with the steps
below. No build output is committed.

```sh
git clone https://github.com/ggml-org/llama.cpp vendor/llama.cpp
cd vendor/llama.cpp
cmake -B build -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j 2 --target llama-bench llama-cli llama-quantize llama-perplexity
```

Binaries land in `vendor/llama.cpp/build/bin/`.

## Measured (build 1579b02, i7-7660U, 2 threads, CPU)

Qwen2.5-0.5B-Instruct Q4_K_M (`bitcompute/models/qwen2.5-0.5b-instruct-q4_k_m.gguf`):

```
llama-bench -m <gguf> -p 512 -n 128 -t 2
pp512  21.50 ± 4.53 t/s
tg128   7.81 ± 1.49 t/s
```

These are real tokens/s on a GGUF, not a prefill ratio.

## Measured with XENO-BF16 v4 wired into `ggml-cpu` (build `756aea7`, 2 threads, Linux x86_64 AVX2+FMA)

Reproducible patch & hook in [`integrations/llama.cpp/`](../integrations/llama.cpp/README.md) (`xeno_ggml_hook.c` + `xeno_bf16_ggml.patch`), running `Qwen2.5-0.5B-Instruct` `BF16` GGUF (`169` 2D BF16 weight tensors = `942.16 MiB` raw, `65,741` real `mul_mat` calls):

| Path (`llama-bench -p 512 -n 128 -t 2 -r 3`) | BF16 Weight RAM | `memcmp == 0` | `pp512` (t/s) | `tg128` (t/s) |
| :--- | :--- | :---: | ---: | ---: |
| Stock `llama.cpp` BF16 (`XENO_GGML_BF16=0`) | `942.16 MiB` (`100.00%`) | baseline | `99.97 ± 3.02` | `12.86 ± 0.37` |
| **Wired `llama.cpp` + XENO-BF16 v4 (`XENO_GGML_BF16=1`)** | **`713.66 MiB` (`75.75%`, `-228.50 MiB`)** | **`169/169 PASS`** | **`96.86 ± 6.65` (`0.97×`)** | **`5.27 ± 0.59` (`0.41×`)** |

Honest readout: prefill (`pp512`) achieves **96.9% of stock hand-tuned `llamafile_sgemm` throughput** while cutting BF16 weight memory by **24.25% losslessly**; single-token `tg128` on 2 cores is compute-bound at `0.41×` due to two-step row decode + dot (not yet fused in-register).

