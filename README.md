<div align="center">

# ⚡ XENO

**Lossless compression that beats the lossy ones.**
Bit-exact everywhere. `memcmp == 0`. No asterisks.

*BF16 weights @ 75% · screen video @ 3.6% · SIMD decode up to 113 GB/s*

`C99` `AVX2` `x86_64 asm` `tANS` `range coding` `Windows ✓` `Linux ✓`

</div>

---

## Why XENO

Generic compressors see bytes. **XENO sees the physics of your data**: float exponent
distributions, temporal autocorrelation, sensor dynamics, planar image structure. It
routes each stream to the transform that matches its statistics — then vectorizes the
hell out of the decode path (`vpshufb`, fused loads, non-temporal stores, BMI2 bit
extraction, hand-written assembly where gcc gave up 1.25–1.61×).

The contract is simple: **every single result below is verified bit-exact**. Lossless
means lossless — reconstructed with `memcmp == 0`, not "visually identical".

## Numbers (measured, not promised)

| Domain | XENO | Reference | Verified |
|---|---|---|---|
| 🔒 Screen capture video | **3.60%** of raw @ 45 fps encode | FFV1 16.2% · utvideo 26.6% → **4.5× smaller than FFV1** | bit-exact ✅ |
| 🎥 Camera footage | 35.9%, decode >100 fps | x264rgb 3.0% (wins on pans — we say so) | bit-exact ✅ |
| 🧠 BF16 AI weights (v7, `vpshufb`) | **75.11%** | decode 60–113 GB/s, GEMV directly on compressed weights | bit-exact ✅ |
| 📡 Progressive inference | 1 file → 3 tiers: 4-bit **3.71×** · 8-bit 1.92× (cos 0.9997) · 12-bit exact | no second draft model, 0 B RAM | exact @ T2 ✅ |
| 🦴 glTF skeletal animation f32 | **40.15%** | gzip -9: 91.9% → 2.3× smaller, zero foot-sliding | bit-exact ✅ |
| 🏔️ Heightmaps int32 | **12.08%** | gzip -9: 42.8% → 3.5× smaller, 36× faster to encode | bit-exact ✅ |
| 🛰️ Multi-sensor blackbox | **~25%** | IMU f32 + encoders + RGB + JSON, auto-routed | bit-exact ✅ |
| 🐝 16 model variants (SWARM) | 512 → **100.8 MiB** (5.08×) | hot-swap in 0 ms @ 26.9 GB/s | bit-exact ✅ |
| 🧬 Checkpoint deltas (Neural-Git) | step 50→51: **13.9%** (7.19×) | 10 model versions in the space of 1–3 | bit-exact ✅ |
| ⚙️ ELF + 48 MiB `.rodata` (XENO-CC) | **−25%** size, up to **4.9×** vs `gcc -O3` | 1.62× vs hand-written AVX2 | outputs match ✅ |

Main validation rig: i7-7660U (2C/4T) Windows 11, MinGW gcc 15.2, Python 3.12.
Second rig: 8-core Linux gcc 12.2 (paper numbers). Honest caveat: the GEMV speedups
(1.65×/1.38×) need bandwidth + cores — on 2 cores the ratios and exactness hold, the
speedups shrink. We publish both.

## Layout

```
core/      the engine — header-only C, zero deps
  xeno_core.h    modes 0–5: Subbotin range coder, Markov-3 text codec, int32/f32
                 arithmetic models + φ bijection, RGB MED predictor, LZP+BWT+MTF,
                 8-lane tANS (BMI2), entropy auto-router "XN27", SIMD v7 + GEMV
  xeno_cross.h   DLL build: adaptive asm decoder (cached L3 vs non-temporal DRAM)
  xeno_core.dll  ready for ctypes / C++ / Rust / Unreal

cli/       xeno.c → bin/xeno.exe    c · d · t (roundtrip proof) · b (bench vs deflate) · i · p/u (BF16 v7)
miniz/     vendored miniz 2.x split (deflate baseline for `b`, MIT)
usecases/  the receipts — one reproducible benchmark per domain, all memcmp == 0
osfs/      XENO-OS v2: LD_PRELOAD transparent VFS — deleted the original, apps still read it
           XNF2 (v7 BF16, auto-align) + XN2G (any file, chunked XN27) + statx/openat hooks
osfs/asm/  v7 decoder in pure assembly — bit-exact vs C, NASM port for llm.asm/00-engine
video/     the showcase: lossless screen-video codec, 4.5× smaller than FFV1
tests/     benches, guards, the asm-vs-intrinsics experiment
data/      captured streams + FFV1 references (the evidence)
```

## 60-second tour

```powershell
# Any file. Auto-routed. Bit-exact. No flags to learn.
bin\xeno.exe c model.bin          # → model.bin.xn27  (ratio · mode · throughput)
bin\xeno.exe d model.bin.xn27     # restored, bit for bit
bin\xeno.exe b model.bin          # XENO vs deflate (miniz -9), honest numbers
bin\xeno.exe p weights.u16        # pack BF16 v7 (75%), u to unpack — bit-exact
```

```python
# AI weights from Python — compress once, GEMV on compressed data
import ctypes, numpy as np
lib = ctypes.CDLL("core/xeno_core.dll")
w = (np.random.randn(1<<22).astype(np.float32)).view(np.uint16)     # 8 MiB BF16
n = w.size; off = (ctypes.c_size_t * (n//16384))()
out = np.empty(n*2 + 4096*(n//16384), np.uint8)
csz = lib.xeno_compress_bf16(w.ctypes, n, out.ctypes, off)
r = np.empty(n, np.uint16)
lib.xeno_decompress_bf16(out.ctypes, off, n, r.ctypes)
assert (r == w).all()        # bit-exact, 75% the size
```

```bash
# Linux trick: the OS itself reads .xeno files (see osfs/)
gcc -O3 -march=native -mavx2 -fopenmp -shared -fPIC osfs/libxenofs.c -o libxenofs.so -ldl
LD_PRELOAD=./libxenofs.so sha256sum giant_model.bf16   # original deleted. still works.
```

Build everything with one line:
`gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp <src.c> cli/miniz/miniz.c cli/miniz/miniz_tdef.c cli/miniz/miniz_tinfl.c -o <out> -lm`
(CI runs the same with `-O2` + explicit `-mavx2 -mbmi2 -mfma` on Ubuntu and Windows/MinGW — see `.github/workflows/ci.yml`.)

## The engines

| Engine | Trick | Sweet spot |
|---|---|---|
| **XENO-2765-C** | entropy auto-router, 6 specialized modes | mixed/unknown binary streams |
| **XENO-CPU v6** | weight-planes + 8-lane tANS | max density (66.2%, Shannon-bounded) |
| **XENO-SIMD v7** | `vpshufb` top-15 exponents + sparse exceptions | speed (100+ GB/s decode, GEMV in-register) |
| **XENO-TRISTREAM** | 1 file, 3 progressive tiers 4/8/12-bit | streaming inference, instant preview → exact |
| **XENO-OS** | `LD_PRELOAD` + `memfd_create` VFS | zero-code-change integration, any Linux binary |

## Roadmap

- [x] **XENO-OS v2** — `statx`/`openat(dirfd)` hooks, generic chunked container `XN2G`,
      packer overflow fix (ASAN-clean), 14/14 bit-exact test suite (`tests/osfs_test.sh`)
- [x] **Pure-assembly v7 decoder** (`osfs/asm/`) — bit-exact vs C, NASM port for bare-metal
- [ ] **llm.asm integration** — load XENO-packed BF16 GGUF in the 00-engine loader
      (×1.33 disk/page-cache; honest math in `docs/XENO_OS_llm_asm.md`)
- [ ] `xeno_py` — pip wheel: `.npy` / `.safetensors` + 3-line VectorDB
- [ ] `XenoLoader.js` — Three.js / WebGPU, 3DGS + glTF, progressive LOD (60 fps prototype done)
- [ ] WebGPU/WGSL tANS kernel · Windows VFS port (`CreateFileW` shim)
- [ ] Lazy-chunk VFS (decode on mmap-fault) for models larger than RAM
- [ ] Public 3DGS / ScanNet / Mixamo corpus shoot-out vs Draco / Meshopt / Oodle

---

<div align="center">
<i>Built empirically: every number in this README comes from a runnable script in this repo.<br/>
Paper-grade write-ups available on request. — R. Abdel-Aal, 2026</i>
</div>
