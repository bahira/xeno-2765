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

Point cloud, 393216 BF16 weights (131072 points x vec3):

```
path                    disk    decode     MiB/s quality
raw BF16 -> F32      768 KiB   1.06 ms      1419 exact
XENO T0              577 KiB   2.98 ms       503 cos 1.00000 maxErr 1.15e-4
XENO T1              577 KiB   2.89 ms       519 exact
XENO T2              577 KiB   2.92 ms       513 exact
```

Honest read: on an in-memory fixture XENO decode is ~0.35x the speed of a bulk
BF16→F32 conversion, but the container is 75.1% of BF16 and 37.6% of F32 on disk.
The win is size (and I/O), not decode speed; T0 gives a usable preview from the
same bytes without the exception pass.

## Limits

- The Three.js viewer needs the CDN (no local `three` install).
- WebGPU shaders are not executed here (no device); only the JS/CPU path is run.
- Canvas2D and Three.js both draw points, not real Gaussians: `xeno_3dgs` covers
  splat compression on the C side, but there is no splat rasterizer yet.
