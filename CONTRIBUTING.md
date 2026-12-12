# Contributing to XENO

Thanks for looking. XENO is a research-heavy C/Python repo, so the bar is
simple: **every number you add must be reproducible, and every claim must say
what it does not cover.**

## Ground rules

- Lossless means lossless: a codec change must keep `memcmp == 0` on the
  round-trip. A change that only "looks close" is a bug.
- Never invent a number. If a benchmark is noisy (shared CPU, thermal
  throttling), report the ratio and say the absolute time is noisy.
- Negative results are welcome and should be documented, not hidden. Several
  results files in `benchmarks/` exist because an idea did *not* work.
- One change, one reason. Keep the diff small and explain the trade-off.

## Build and test

```bash
# C library + CTest suites
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure

# Python tests (needs torch)
python -m pytest tests -q
```

On Windows, the C kernels are built with MinGW64 and the runtime DLL directory
must be added (`os.add_dll_directory`), see `docs/BUILD.md`.

## Adding a benchmark

1. Put the script in `benchmarks/` or `scripts/` and make it runnable without
   network access when possible.
2. Write the raw output to a `RESULTS_*.md` next to it: machine, command,
   numbers, and the honest limits.
3. Reference it from the README only if the number is stable and verified.

## Pull requests

- Describe what you measured and on which machine.
- Attach the command that reproduces it.
- If you touch the codec, say which modes are affected and include a bit-exact
  test.

## Reporting bugs

Open an issue with the template. Include the OS, CPU (AVX2? AVX-512?), the
command, and the exact error output.

## License

Contributions are accepted under the MIT license (see `LICENSE`).
