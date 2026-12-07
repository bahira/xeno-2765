# XENO web / 3D rendering

Three render paths for XENO v7 BF16 (XV7), all decoding progressively
T0 (exponents only) / T1 (skip exceptions) / T2 (bit-exact).

| File | What |
|---|---|
| `xeno_points.html` + `xeno_points.js` | Three.js point-cloud viewer (OrbitControls, tier buttons, per-tier bench). Uses the CDN import map, needs network. |
| `xeno_points_2d.html` | Dependency-free Canvas2D viewer, works offline (only `xeno_decode.js`). |
| `XenoLoader.js` | Three.js `Loader` for XV7, progressive tiers, positions as vec3. |
| `xeno_decode.js` | JS v7 decoder (mirror of `xeno_v7_dec_blk`), tiers T0/T1/T2. |
| `bench_xeno.mjs` | Node bench: XENO tiers vs raw BF16→F32 (time, disk, quality). |
| `render_check.mjs` | Headless render proof: decode + project + ASCII raster, no browser. |
| `gen_points.mjs` | Builds `points.bf16` (torus knot, 131072 points) and packs `points.xv7`. |
| `xeno.wgsl`, `xeno_top7_gemv.wgsl` | WebGPU compute decoders (logic only, not executed here: no WebGPU device). |

## Run

```powershell
node web/gen_points.mjs          # fixture + container
node web/bench_xeno.mjs          # with / without XENO
node web/render_check.mjs        # render path, headless
node web/serve.mjs              # then open http://localhost:8124/xeno_points.html
```

## Measured here (Node 24, this machine)

Point cloud, 393216 BF16 weights (131072 points x vec3). Node numbers are CPU
time (not wall time, the machine was loaded); browser numbers are wall time from
the page bench, same conditions:

```
path                    disk    decode     MiB/s quality
raw BF16 -> F32      768 KiB  ~2.2 ms      ~690 exact
XENO T0              577 KiB  ~3.3 ms      ~460 cos 1.00000 maxErr 1.15e-4
XENO T1              577 KiB  ~3.3 ms      ~460 exact
XENO T2              577 KiB  ~3.1 ms      ~480 exact
XENO T2 +reuse buf   577 KiB  ~2.2 ms      ~690 exact
```

Honest read: with a reused output buffer, XENO T2 decode is now at parity with a
bulk BF16→F32 conversion on this machine (both ~2.2 ms), while the container is
75.1% of BF16 and 37.6% of F32 on disk. In the browser (wall time, no CPU-time
API) the tiers run at ~0.7x the raw path. The win is size and I/O at equal decode
cost, not a decode-speed win over a trivial conversion.

## Why is XENO slower to decode?

- Raw BF16→F32 is one shift per element over typed arrays (`u32[i] = u16[i] << 16`),
  nearly memcpy speed.
- XENO decodes entropy-coded blocks: LUT lookup, nibble extraction, mantissa
  assembly, then an exception pass for T1/T2. That is real work per weight.
- The JS decoder is scalar; the C decoder uses AVX2/BMI2, which is why the CLI
  is much faster than this JS path.
- Each `decodeXV7` without an `out` buffer allocates a new 1.5 MiB Float32Array,
  so repeated decodes also pay GC. Pass a buffer to reuse it.

What was fixed/optimized here:

- T0 used to run a useless per-element `Math.fround` loop, making it *slower*
  than T1/T2. Removed.
- Decode writes F32 bits straight into a `Uint32Array` view (no float conversion
  per element), processes one 16-byte nibble group as 32 weights with a
  branch-free fast path, expands the exponent LUT once per block, and accepts a
  reusable output buffer. Result: ~1.9x faster than the first JS version with
  reuse (measured A/B), now at parity with the raw conversion in Node.
- A mantissa lookup table was tried and was *slower* (0.80x) than shifts here,
  so it was dropped.
- Benchmarks only became comparable after warming every tier first (JIT) and
  switching Node timing to CPU time; wall-clock runs under load varied 10x.

## Limits

- The Three.js viewer needs the CDN (no local `three` install).
- WebGPU shaders are not executed here (no device); only the JS/CPU path is run.
- Canvas2D and Three.js both draw points, not real Gaussians: `xeno_3dgs` covers
  splat compression on the C side, but there is no splat rasterizer yet.

## Compression Lab (WebAssembly)

Run `python3 -m http.server 8124 --bind 0.0.0.0 --directory web` and open
`/`. The lab decodes the included XV7 point cloud locally with `xeno_wasm.wasm`,
a scalar, bounds-checked C port of the v7 block layout in `xeno_wasm.c`.
It compares every output float bit pattern with `points.bf16`; T0 omits
exceptions, while T1 and T2 apply them. The canvas samples one point in four;
the metrics and comparisons cover all points. The reference fixture is downloaded
for verification, so this demo does not measure compressed-only network transfer.

To rebuild using a Clang/LLD toolchain with WebAssembly support:

```sh
clang --target=wasm32 -O3 -nostdlib -Wl,--no-entry \
  -Wl,--export=decode_xv7 -Wl,--export=dot_xv7 -Wl,--export=__heap_base -Wl,--export-memory \
  -Wl,--initial-memory=262144 -Wl,--max-memory=268435456 \
  -o web/xeno_wasm.wasm web/xeno_wasm.c
```

The lab also computes a deterministic dot product directly from the compressed
blocks using `dot_xv7`: values are reconstructed individually, with exception
corrections, without allocating a decoded tensor in this operation. Its result
is compared with a separate loop over the decoded T2 array. This demonstrates
a scalar fused operation, not a full GEMV implementation or a model inference.
