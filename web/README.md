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
time (not wall time, the machine was loaded at 93%); browser numbers are wall
time from the page bench, same conditions:

```
path                    disk    decode     MiB/s quality
raw BF16 -> F32      768 KiB  ~1.9 ms      ~800 exact
XENO T0              577 KiB  ~4.7 ms      ~320 cos 1.00000 maxErr 1.15e-4
XENO T1              577 KiB  ~4.4 ms      ~340 exact
XENO T2              577 KiB  ~5.3 ms      ~280 exact
```

Honest read: XENO decode is ~0.4x the speed of a bulk BF16→F32 conversion, but
the container is 75.1% of BF16 and 37.6% of F32 on disk. The win is size (and
I/O), not decode speed.

## Why is XENO slower to decode?

- Raw BF16→F32 is one shift per element over typed arrays (`u32[i] = u16[i] << 16`),
  nearly memcpy speed.
- XENO decodes entropy-coded blocks: LUT lookup, nibble extraction, mantissa
  assembly, then an exception pass for T1/T2. That is real work per weight.
- The JS decoder is scalar; the C decoder uses AVX2/BMI2, which is why the CLI
  is much faster than this JS path.
- Each `decodeXV7` allocates a new 1.5 MiB Float32Array, so repeated decodes also
  pay GC.
- Fixed here: T0 used to run a useless per-element `Math.fround` loop, making it
  *slower* than T1/T2. It is removed.
- Benchmarks only became comparable after warming every tier first (JIT) and
  switching Node timing to CPU time; wall-clock runs under load varied 10x.

## Limits

- The Three.js viewer needs the CDN (no local `three` install).
- WebGPU shaders are not executed here (no device); only the JS/CPU path is run.
- Canvas2D and Three.js both draw points, not real Gaussians: `xeno_3dgs` covers
  splat compression on the C side, but there is no splat rasterizer yet.
