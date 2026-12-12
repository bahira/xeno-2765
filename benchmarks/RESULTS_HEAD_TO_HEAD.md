# Head-to-head: XENO vs generic compressors on real BF16 weights

Date: 2026-12-12. Machine: this CPU (Intel Haswell, AVX2/FMA), shared host.
Script: `scripts/bench_head_to_head.py --model Qwen/Qwen2.5-0.5B-Instruct --local-only`.
Payload: every BF16 tensor of the model (290 tensors, biases included),
`988.1 MB` raw, fed byte-for-byte to each compressor.

| method | bytes | ratio | encode (s) |
|--------|------:|------:|-----------:|
| **XENO** (`xenocodec.pack_bf16_storage`) | **656,122,908** | **66.40 %** | **72.1** |
| lzma -9 | 700,022,184 | 70.85 % | 1492.2 |
| zstd -19 | 763,142,135 | 77.24 % | 938.9 |
| zlib -9 | 783,855,203 | 79.33 % | 313.1 |

- XENO is both the smallest **and** the fastest encoder here: 9.5x smaller time
  than lzma -9 (20.7x faster), 13.0x faster than zstd -19, 4.3x faster than
  zlib -9. It is close to the 65.55 % BF16 Shannon bound.
- zstd/lzma/zlib see bytes; XENO sees BF16 exponent/mantissa structure, which is
  the whole point. This is the storage tier, not the live-RAM tier.
- **Honest note on the README's "186-340x faster encode than lzma -9":** that
  figure is for a different codec path/payload and is not reproduced by this
  per-tensor benchmark, which measures 20.7x. Report the number you measured.
- Not included: GGUF/Q4, AWQ/GPTQ, EXL3. They are lossy quantizers with their
  own toolchains; comparing them to a lossless codec byte-to-byte is a category
  error (the honest comparison is accuracy vs size).
- Decode speed is not measured here; the storage decoder is documented in
  `benchmarks/RESULTS_XNT_STREAM_LOAD.md`.
