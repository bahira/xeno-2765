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

These are real tokens/s on a GGUF, not a prefill ratio. What #25 still needs is
the XENO int8 kernel wired into this path and timed the same way.
