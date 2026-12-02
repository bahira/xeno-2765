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
core/                     Noyau réutilisable (C header-only, Windows+Linux)
  xeno_core.h             Modes 0-5 : range coder Subbotin, SmallAlpha Markov-3,
                          int32-AR, image RGB (SubGreen+MED), BWT/LZP/MTF, float32-AR φ,
                          tANS 8-lanes BMI2, auto-routeur entropique "XN27" + Mode 6b v7 (vpshufb) + GEMV
  xeno_cross.h            Variante DLL : décodeur asm x86_64 adaptatif
                          (vmovdqu cache L3 / vmovntdq+prefetcht0 DRAM), API C exportée
  xeno_core.dll           Prête pour ctypes : xeno_compress_bf16 / xeno_decompress_bf16
  xeno_lib.c              Démo/test du noyau v7

cli/xeno.c                CLI xeno : c (compresser) / d (décompresser) / t (test bit-exact) / i (infos)
bin/xeno.exe              Binaire Windows prêt à l'emploi

usecases/                 Preuves empiriques par domaine (tous memcmp == 0)
  usecase_transformer_vectordb.c   Inférence LLM + recherche vectorielle sur poids compressés
  usecase_progressive.c            Streaming 1 fichier -> 3 paliers (4/8/12 bits)
  usecase_swarm.c                  16 experts en 5x moins de RAM, hot-swap 0 ms
  usecase_blackbox_pde.c           Télémétrie multi-capteurs + simulations PDE float32
  usecase_training_git_triton.py   Checkpoints AdamW delta-φ + kernel GPU Triton

osfs/                     XENO-OS (Linux) : VFS transparent LD_PRELOAD + memfd_create
video/                    Application démo : codec vidéo lossless (screen capture)
                          player.py, xeno_video.c/.dll, verify_*, bench_*, shot_window.py
tests/                    Bancs, guards, expérience asm vs intrinsics, binaires de test
data/                     Streams .xv vérifiés, références FFV1, corpus
```

## Démarrage rapide (Windows)

```powershell
# 1. CLI généraliste : n'importe quel fichier, auto-detection du meilleur mode
bin\xeno.exe c fichier.ext        # -> fichier.ext.xn27 (+ ratio, mode, debit)
bin\xeno.exe d fichier.ext.xn27   # restauration bit-exact
bin\xeno.exe t fichier.ext        # test aller-retour sans ecrire

# Recompiler : gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp cli/xeno.c -o bin/xeno -lm

# 2. Video lossless (dans video/)
python video/player.py --record sortie.xv   # capture ecran -> flux .xv
python video/player.py --play sortie.xv     # lecture 100+ fps
python video/verify_demo.py flux.xv source  # verification bit-exact

# 3. Poids IA BF16 depuis Python (DLL deja compilee)
```

```python
# ctypes : compresser un tenseur BF16 (numpy uint16)
import ctypes, numpy as np
lib = ctypes.CDLL("core/xeno_core.dll")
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

1. Package Python `xeno_py` (wheel + ctypes) pour `.npy` / `.safetensors` et VectorDB en 3 lignes.
2. `XenoLoader.js` Three.js / WebGPU pour 3DGS + glTF compressés (prototype WebGL2 validé à 60 fps).
3. Portage Windows du VFS (shim `CreateFileW`) et kernel WebGPU WGSL du décodeur tANS.
4. Publication GitHub Pages de la démo WebGL2.
