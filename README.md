# XENO-2765

Famille de codecs **sans perte** (bit-exact, `memcmp == 0` partout) pour données numériques : vidéo RGB, tenseurs IA BF16/FP32, télémétrie capteurs, actifs 3D. Noyau C + AVX2 (dont asm x86_64 écrit à la main), auto-routeur entropique, outils de validation et benchmarks honnêtes face à x264rgb / FFV1 / utvideo / gzip / lzma.

Auteurs : Romain Abdel-Aal, Assistant IA — Décembre 2026.

## Résultats clés (mesurés, vérifiés bit-exact)

| Domaine | Résultat | Référence |
|---|---|---|
| Vidéo screen capture (lossless) | **3,60 %** du brut, enc ~45 fps | vs FFV1 16,20 % / utvideo 26,56 % — **4,5× plus petit que FFV1** |
| Vidéo caméra (demo) | 35,89 %, déc >100 fps | vs x264rgb 3,03 % (x264 devant sur pans caméra) |
| Poids IA BF16 (XENO-SIMD v7, `vpshufb`) | 75,11 %, déc 60–113 GB/s | Shannon-bound v6 : 66,22 % à 5,9 GB/s |
| GEMV sur poids compressés | 63,4 GB/s (88,5 % du brut AVX2) | zéro matérialisation RAM |
| Streaming progressif TRISTREAM | T0 4-bit **3,71×**, T1 8-bit 1,92× (cos 0,9997), T2 exact | 1 seul fichier, 3 LODs |
| Animations glTF f32 | 40,15 % | vs gzip -9 91,92 % |
| Heightmaps int32 | 12,08 % | vs gzip -9 42,82 % |
| Blackbox multi-capteurs | ~25 % | télémétrie int32/f32/RGB/JSON |
| Exécutable ELF + .rodata BF16 (XENO-CC) | −25 % taille, jusqu'à 4,9× vs `gcc -O3` | 1,62× vs AVX2 écrit main |

Machine de validation principale : i7-7660U 2C/4T, Windows 11, MinGW gcc 15.2.0, Python 3.12. Environnement secondaire : x86_64 8 cœurs Linux gcc 12.2 (chiffres papiers).

## Contenu du dépôt

```
xeno_workspace/           Noyau réutilisable + use-cases
  xeno_core.h             Header-only : Modes 0-5 (range coder, tANS 8-lanes,
                          BWT/LZP, AR(2)/φ float32, auto-routeur "XN27") + Mode 6b v7 + GEMV
  xeno_cross.h            Windows+Linux, décodeur asm x86_64 adaptatif
                          (vmovdqu cache L3 / vmovntdq+prefetcht0 DRAM), API DLL
  xeno_lib.c              Démo/test xeno_cross.h
  xeno_core.dll           DLL prête pour ctypes (xeno_compress_bf16 / xeno_decompress_bf16)
  usecase_*.c|py          Transformer/VectorDB, PROGRESSIVE, SWARM-16, Blackbox/PDE, Neural-Git
  libxenofs.c             XENO-OS : couche VFS LD_PRELOAD + memfd_create (Linux)
  xenofs_pack.c           Empaqueteur format XNFS

player.py                 Codecs vidéo lossless (I/P/skip adaptatif) + lecteur live
xeno_video.c / .dll       FFT, SubGreen+MED+tANS, décodage vidéo
verify_demo.py            Vérification bit-exact .xv vs source
bench_codec.py / bench_rivals.py / bench_v7.c   Benchmarks internes + rivaux
shot_window.py            Preuve capture Win32 multi-grab
*.xv / *_ll.mkv           Streams et références FFV1
xeno_vid.bat              Lanceur double-clic
```

## Démarrage rapide (Windows)

```powershell
# 1. Vidéo lossless : enregistrer puis relire (bit-exact)
python player.py record screen 10     # 10 s capture écran -> screen.xv
python player.py play screen.xv       # lecture, 100+ fps

# 2. Vérifier l'exactitude bit-exact
python verify_demo.py screen.xv source

# 3. Noyau C depuis Python (DLL déjà compilée, ou recompiler :)
cd xeno_workspace
gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp -shared xeno_lib.c -o xeno_core.dll -lm
```

```python
# ctypes : compresser un tenseur BF16 (numpy uint16)
import ctypes, numpy as np
lib = ctypes.CDLL("xeno_workspace/xeno_core.dll")
w = np.random.randn(1<<22).astype(np.float32).view(np.uint16)   # 8 MiB BF16
n = w.size; nblk = n // 16384
off = (ctypes.c_size_t * nblk)()
out = np.empty(n*2 + 4096*nblk, np.uint8)
csz = lib.xeno_compress_bf16(w.ctypes, n, out.ctypes, off)
r  = np.empty(n, np.uint16)
lib.xeno_decompress_bf16(out.ctypes, off, n, r.ctypes)
assert (r == w).all()          # bit-exact
print(f"{csz/1048576:.2f} MiB pour {n*2/1048576:.2f} MiB")
```

Linux : mêmes commandes gcc sans `.dll`, et `libxenofs.so` donne un VFS transparent
(`LD_PRELOAD=./libxenofs.so sha256sum modele.bf16` lit le `.bf16` depuis le seul `.bf16.xeno`).

## Limites honnêtes

- Sur machine 2 cœurs, les speedups GEMV du papier (1,65×/1,38×, mesurés sur 8 cœurs) ne se reproduisent pas : la bande passante RAM annule l'avantage cache. Ratios et exactitude, eux, se reproduisent au Mo près.
- Le décodage vidéo XENO bat FFV1/utvideo sur screen capture ; x264rgb garde l'avance en ratio sur vidéo caméra en mouvement.
- `xeno_core.dll` : buffers de décompression à aligner 32 o (blocs de 32 768 o — respecté par l'API fournie).
- Fichiers `.rgb` bruts (52–79 Mo) régénérables via `make_*` ; le clone est lourd par choix de simplicité.

## Feuille de route

1. CLI `xeno` (pack / unpack / bench / auto) — la logique existe dans `xeno_core.h`, il reste le main.
2. Package Python `xeno_py` (wheel + ctypes) pour `.npy` / `.safetensors` et VectorDB en 3 lignes.
3. `XenoLoader.js` Three.js / WebGPU pour 3DGS + glTF compressés (prototype WebGL2 validé à 60 fps).
4. Portage Windows du VFS (shim `CreateFileW`) et kernel WebGPU WGSL du décodeur tANS.
