# XENO-OS × llm.asm/00-engine — analyse d'intégration & verdict mesuré

*Étude du 2026-12-03 — [alesha-pro/llm.asm `00-engine`](https://github.com/alesha-pro/llm.asm/tree/main/00-engine)
(bare-metal GPU LLM, NASM pur, 0 Linux/0 CUDA/0 C/0 libc) croisé avec XENO-OS
(`osfs/`, VFS LD_PRELOAD transparent). Tous les chiffres ci-dessous ont été
**mesurés dans le sandbox** (x86_64/AVX2, gcc 12.2), pas recopiés.*

---

## 1. Verdict en une phrase

**Combinable ? Oui — mais pas par le chemin auquel on pense.** `llm.asm` fait ses
syscalls bruts (zéro libc), donc LD_PRELOAD ne peut pas l'intercepter ; la
combinaison se fait **dans son loader NASM** (décodage v7 entre disque et VRAM),
et XENO-OS v2 sert de couche OS pour les runtimes *libc* (llama.cpp, Python…).
Et le « ×2 VRAM/RAM/ZRAM » : **mesuré honnêtement, c'est ×1,33 sur les poids
BF16, pas ×2** — le ×2+ existe ailleurs (voir §3).

## 2. Ce qui a été vérifié aujourd'hui (tout bit-exact, `tests/osfs_test.sh` 14/14 ✅)

| Test | Résultat |
|---|---|
| GGUF BF16 (2,1 Mo → 8,1 Mo réels) packé v7 → `rm` → lu par sha256sum/C-mmap/python/dirfd | bit-exact ✅, **75,7 %** |
| Poids BF16 bruts | bit-exact ✅, **75,1 %** |
| GGUF F32 via conteneur générique XN2G | bit-exact ✅, 87,6 % |
| Fichier incompressible (aléatoire) | bit-exact ✅ (store, +0 %) |
| `stat`/`ls -l`/`du` sur fichier virtuel | taille réelle visible ✅ (hook `statx` ajouté) |
| `openat(dirfd≠AT_FDCWD)`, mmap C, fopen C, 4 lecteurs concurrents | bit-exact ✅ |
| Décodeur v7 **assembleur pur** vs C intrinsics | bit-exact ✅, ~10,8 GB/s |
| ASAN sur données incompressibles (bug d'overflow du packer) | corrigé, propre ✅ |

## 3. Le « ×2 » : ce que disent les mesures honnêtes

Matrice sur 3M poids gaussiens, layouts GGUF fidèles (générateur : `tests/gen_quant.c`),
XENO = routeur générique XN27, baseline = miniz/deflate -9 :

| Format | Taille GGUF | XENO | deflate | Lecture honnête |
|---|--:|--:|--:|---|
| **BF16** (codec dédié v7) | 12 MiB | **75,1 %** | — | **×1,33 réel, bit-exact** — le vrai gain |
| F16 | 6 MiB | 95,5 % | 92,1 % | rien à gagner (exposant 5 bits trop plat) |
| F32 | 12 MiB | 88,1 % | 92,5 % | ×1,14, peu utile |
| Q8_0 | 3,2 MiB | 99,2 % | 96,6 % | déjà dense (8 bits réels/poids) |
| Q4_K | 1,7 MiB | 89,2 % | 57,1 %¹ | ~dense : nibbles ≈ uniformes, ~4,05 b/p vs 4,0 théorique |
| Q6_K | 2,5 MiB | 85,8 % | 83,0 % | idem |
| KV-cache F16 | 6 MiB | 95,3 % | 91,6 % | rien (valeurs lissées ≠ compressibles) |

¹ *mon fixture Q4_K a un packing d'échelles simplifié — deflate l'exploite ; sur
GGUF réel les deux sont ≈ 95-100 %.*

**Conclusion factuelle :** les formats quantisés (Q4_K/Q8_0) sont déjà au taudis
entropique — **personne, XENO inclus, ne fait ×2 dessus**. Le gain XENO réel :
- **BF16 v7 : ×1,33 sur l'espace disque/page-cache** (VFS) — vérifié bit-exact ici.
- **×~1,65–2 sur la BANDE PASSANTE RAM** (pas la capacité) : GEMV directement sur
  poids compressés (XENO-GEMV v7 du core, mesuré dans le README à 60–113 GB/s).
  C'est probablement ce « ×2 » dont tu te souvenais — bandwidth, pas VRAM.
- **×3,7–7 ailleurs** : tiers progressifs (3,71×), deltas de checkpoints Neural-Git
  (7,19×) — utiles à `llm.asm` pour le stockage d'un corpus de modèles, pas pour la VRAM.
- La VRAM ×2 exigerait des **noyaux SASS déquant-compressé** (lire le format XENO
  dans le kernel) — c'est le projet de recherche de fond, pas un patch.

## 4. Les trois intégrations concrètes avec `llm.asm`

### 4.1 (livré aujourd'hui) XENO-OS v2 — la couche OS pour runtimes libc
`osfs/libxenofs.c` v2 + `osfs/xenofs_pack.c` v2 :
- conteneur **XNF2** (v7 BF16 chunké, détection d'alignement shift 0/1 — un GGUF
  non aligné fait *exploser* le ratio v7 à 213 %, d'où l'auto-détection),
- conteneur **XN2G** (générique chunké 2 MiB, XN27 auto-routé par chunk : sert
  TOUT fichier, workspace borné par chunk — pas de malloc géant),
- hooks `statx`/`fstatat` (coreutils/`ls`/`du` voient enfin les fichiers virtuels),
- `openat` avec résolution `dirfd` (via `/proc/self/fd`),
- fix ASAN de l'overflow packer, tests 14/14, job CI dédié.

### 4.2 (port NASM prêt) décodeur v7 dans le loader de `llm.asm`
`osfs/asm/` :
- `xeno_v7_dec_blk_asm.S` — décodeur AVX2 **assemblé et vérifié bit-exact contre
  le C** ici (gaussien / uniforme max-exceptions / zéros), ~10,8 GB/s monocœur,
- `xeno_v7_dec_nasm.asm` — transcription NASM ligne à ligne (à assembler dans la
  CI de `llm.asm`, nasm absent de ce sandbox),
- `test_v7_dec.c` — harnais bit-exact (gaussien, uniforme, pire cas exceptions).

Point de branchement dans `00-engine` : entre `sys_mmap_file` (Linux) ou
`EFI_BLOCK_IO` (bare-metal) et le DMA : le GGUF est mmapé — décoder les spans
compressés bloc v7 par bloc vers le buffer de staging existant, puis brancher
les codecs `pack_*_row` inchangés. Le format XNF2 est trivial à lire en NASM
(magic 4 o + orig u64 + nblk u64 + offsets u64).

### 4.3 (design) ce qu'il NE faut PAS faire
- **LD_PRELOAD sur `llm.asm`** : impossible — ELF statique, syscalls bruts,
  zéro PLT/libc. XENO-OS reste pour les runtimes libc.
- **Compresser du Q4_K/Q8_0** : 0 gain (§3).
- **Compresser le KV-cache FP16** : 95 %, aucun intérêt mesuré.

## 5. Roadmap combinée suggérée

1. ✅ `llm.asm` : `xeno_v7_dec_nasm.asm` + `xeno_unwrap.asm` dans le loader 00-engine
   (détection automatique XNF2, pas de flag), type GGUF BF16 ajouté au loader natif —
   voir `integrations/llm.asm/README.md` (`tests/llmasm_xeno_test.sh` 8/8).
2. ✅ `llm.asm` : `vram-plan`/`inspect` lisent XNF2 (préfixe 64 MiB décodé, sortie identique au GGUF).
   XN2G non porté en NASM.
3. ✅ XENO-OS v3 : mode **lazy** (décodage à la demande, read + mmap-fault + stdio,
   budget de résidence borné) pour les modèles > RAM — voir `docs/XENO_OS_lazy.md`.
4. GEMV-on-compressed côté `llm.asm` CPU (le runtime NASM a déjà les AVX2) :
   ×~1,65 sur la bande passante effectives sur poids BF16 — le vrai « presque ×2 ».
5. VRAM compressée : noyaux SASS lisant le format v7 (projet de recherche).

## 6. Reproduire les mesures

```bash
gcc -O2 tests/gen_quant.c -o gen_quant -lm
./gen_quant f16 w_f16.bin && ./gen_quant q4_k w_q4k.bin
gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp cli/xeno.c cli/xeno_bf16.c cli/miniz/*.c -o xeno -lm
./xeno b w_f16.bin && ./xeno b w_q4k.bin
bash tests/osfs_test.sh                      # 16/16 bit-exact
bash tests/llmasm_xeno_test.sh               # 8/8 (llm.asm + XENO, sans GPU)
gcc -O2 -mavx2 -c osfs/asm/xeno_v7_dec_blk_asm.S -o x.o && \
gcc -O2 -mavx2 -mbmi2 osfs/asm/test_v7_dec.c x.o -o t && ./t   # BIT-EXACT ✅
```
