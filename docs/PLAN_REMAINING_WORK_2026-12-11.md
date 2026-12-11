# Plan complet pour traiter ce qui reste (2026-12-11)

Ce plan couvre les cinq points du bilan précédent et les écarts techniques
vérifiés dans le code. Chaque ligne a un statut explicite :

- **NON-OBJECTIF** : on documente le refus, on n'implémente pas.
- **DOC** : correction de documentation uniquement.
- **CODE** : vrai travail d'ingénierie, avec critère d'acceptation.

Les efforts (`S/M/L/XL`) sont des estimations, pas des mesures.

## État d'exécution (même jour)

| Élément | État | Preuve / raison |
|---|---|---|
| P0.1 version unifiée | **FAIT** | tag le plus récent `v0.9.1` → `pyproject.toml` et `xenocodec.__init__` passés de `0.9.0` à `0.9.1` ; README/carte HF/index alignés |
| P0.2 « 7/7 Workflows » | **FAIT** | reformulé en « 7/7 CI jobs » |
| P0.3 badge plateforme | **FAIT** | `x86_64 asm (+ Arm64 scalar)` |
| P0.4 matrice de compatibilité | **FAIT** | `docs/COMPATIBILITY.md` |
| P0.5 section périmètre | **FAIT** | `README.md` + `index.html` |
| P1.1 CMake arch-aware | **FAIT** | `XENO_FORCE_SCALAR` + détection `aarch64` ; sur Arm64/scalaire, CMake s'arrête explicitement et renvoie vers `xeno_py` au lieu d'échouer sur les intrinsics AVX2 ; configuré avec succès en x86 et en mode scalaire |
| P1.2 garder les intrinsics AVX2 | **NON FAIT** | 687 `_mm256_*` sans aucune garde `__AVX2__` dans `core/bf16/xeno_bf16_v3.c` ; pas de toolchain aarch64 ici, changement massif non testable |
| P1.3 noyaux NEON | **NON FAIT** | pas de matériel Arm64 ni de cross-compilateur disponible |
| P1.5 bench GB10 | **NON FAIT** | pas de DGX Spark |
| P2 CUDA `sm_121` | **NON FAIT** | pas de GPU/CUDA ici |
| P3.1 packer générique | **FAIT** | `use_index()` + `--work/--index/--repo` ; test `tests/test_qwen4_xnt_generic.py` |
| P3.2 alias `export` | **FAIT** | `export` ajouté comme alias de `unpack` (export safetensors) |
| P3.3 test GLM | **NON FAIT** | pas de checkpoint GLM ni réseau |
| P3.4 matrice de support | **FAIT** | GLM marqué « not demonstrated » dans `docs/COMPATIBILITY.md` |

---

## 0. Décisions à prendre avant tout code

| # | Question | Options | Recommandation |
|---|---|---|---|
| D1 | Abliteration | (a) NON-OBJECTIF (b) outil séparé | **(a)** : XENO est un codec, pas un éditeur de modèle. Le documenter. |
| D2 | EXL3 `mul1` | (a) NON-OBJECTIF (b) exporter vers EXL3 | **(a)** : EXL3 est lossy, XENO est lossless. On garde l'étude WHT comme inspiration. |
| D3 | GLM-5.x | (a) NON-OBJECTIF (b) packer générique testé sur GLM | **(b)** seulement via un packer générique (phase P3), pas une intégration dédiée. |
| D4 | Version canonique | `0.9.0`, `0.9.1`, `0.9.1.2`, `0.9.2` | À trancher par l'auteur. Tant que ce n'est pas fait, le plan P0 ne peut pas terminer. |

---

## P0 — Cohérence documentaire (DOC, ~S)

| Tâche | Fichiers | Critère d'acceptation |
|---|---|---|
| P0.1 Une seule version | `pyproject.toml`, `bindings/python/xenocodec/__init__.py`, `README.md`, `qwen4-xeno-readme.md`, `index.html` | `grep -R "0\.9\."` ne renvoie qu'une seule version dans les fichiers de publication (hors historique). |
| P0.2 Corriger « 7/7 Workflows » | `README.md`, `index.html`, `qwen4-xeno-readme.md` | Formulation exacte : « 7/7 CI jobs (`ci.yml` + `ci-xeno-spear.yml`), 2 workflows manuels en plus ». |
| P0.3 Badge plateforme | `README.md` ligne de badges | `x86_64 asm` → `x86_64 AVX2/AVX-512 (+ Arm64 scalar)`. |
| P0.4 Matrice de compatibilité dédiée | nouveau `docs/COMPATIBILITY.md` | Modèles, CPU, GPU, formats, ce qui est démontré / non démontré. |
| P0.5 Section périmètre | déjà faite `README.md` + `index.html` | Gardée, et complétée par P0.4. |

**Dépendance :** D4.

---

## P1 — Build et tests Arm64 (CODE, ~L à XL)

État vérifié aujourd'hui :

- `core/xeno_cross.h` et `xeno_py/xeno_py/v7.py` ont bien un fallback scalaire
  quand `__AVX2__` est absent. C'est ce chemin qui fonctionne sur DGX Spark.
- `CMakeLists.txt:35` force `-mavx2 -mfma` → la suite CMake/CTest ne compile pas
  sur `aarch64`.
- `core/bf16/xeno_bf16_v3.c` contient de nombreux `_mm256_*` hors garde
  `#ifdef __AVX2__` → ce fichier n'est pas portable en l'état.
- `xeno_py/tests/test_portable_parity.py` couvre déjà la parité scalaire/AVX2.

| Tâche | Fichiers | Critère d'acceptation |
|---|---|---|
| P1.1 CMake conscient de l'architecture | `CMakeLists.txt` | Sur `aarch64`, aucune option `-mavx2/-mfma` ; option `-DXENO_FORCE_SCALAR=ON` dans les deux cas. |
| P1.2 Garder les intrinsics AVX2 dans `core/bf16` | `core/bf16/xeno_bf16_v3.c` | Compile sur Arm64 avec le chemin scalaire existant (`xeno_bf16_gemv_scalar`), ou un sous-ensemble documenté de tests est explicitement désactivé. |
| P1.3 Noyaux NEON | `xeno_py/xeno_py/xeno_cross.h` ou nouveau `xeno_py/xeno_py/xeno_neon.h` | Decode/encode v7 et GEMV Top7 en NEON, derrière `__ARM_NEON`. |
| P1.4 Étendre la parité | `xeno_py/tests/test_portable_parity.py` | Trois builds (AVX2, scalaire, NEON) produisent les mêmes octets et se décodent mutuellement. |
| P1.5 Mesurer sur GB10 | nouveau `benchmarks/RESULTS_ARM64.md` | GB/s encode/decode et GEMV sur DGX Spark, comparés au scalaire. |

**Risque principal :** P1.2 est le plus gros morceau ; il peut être découpé en
« compiler d'abord le sous-ensemble xeno_py », puis « porter le reste fichier
par fichier ».

---

## P2 — Validation CUDA `sm_121` (CODE, ~M, matériel requis)

| Tâche | Fichiers | Critère d'acceptation |
|---|---|---|
| P2.1 Build `ARCH=sm_121` | `core/cuda/Makefile` | Les 6 `.cu` compilent avec CUDA de DGX OS. |
| P2.2 Exactitude | `core/cuda/*.cu` + références CPU | Chaque noyau retrouve la référence (ex. `memcmp == 0` ou erreur documentée). |
| P2.3 Publier les résultats | `core/cuda/README.md`, `recipes/dgx-spark/README.md` | Tableau `sm_75` (T4) vs `sm_121` (Spark), ou raison explicite d'échec. |

**Si pas de Spark disponible :** garder la mention « non validé sur `sm_121` »
et ne rien promettre.

---

## P3 — Interopérabilité modèles et formats (CODE, ~M)

| Tâche | Fichiers | Critère d'acceptation |
|---|---|---|
| P3.1 Packer générique | `qwen4_xnt.py` | `SRC_REPO`, `TOTAL_SHARDS`, `WORK` et le nom de shard ne sont plus codés en dur : lus depuis `model.safetensors.index.json` (`--src`, `--index`). |
| P3.2 CLI d'export | `qwen4_xnt.py` | `unpack` existant exposé comme `export --format safetensors` (compatibilité ascendante conservée). |
| P3.3 Test GLM | checkpoint GLM public + `transformers` | Pack/unpack d'un shard GLM avec `0 mismatches`, et `load_xnt_into_model` fonctionne si l'architecture est dans `transformers`. |
| P3.4 Matrice de support | `docs/COMPATIBILITY.md` | GLM listé comme « testé » ou « non supporté », jamais implicite. |

**Limite honnête :** `.xnt` restera illisible par ExLlamaV3 sans un plugin
upstream `exllamav3`. Le plan fournit l'export safetensors, pas un fork d'EXL3.

---

## P4 — Performance et extensions (CODE, ~L, optionnel)

| Tâche | Intérêt | Critère |
|---|---|---|
| P4.1 NEON GEMV/decoder tuné | vitesse sur Spark | ≥ 2× le scalaire, parité bit-exacte. |
| P4.2 Multi-thread Top-K | déjà partiellement fait | mesure reproductible. |

---

## Explicitement non planifié

- **Abliteration** → non-objectif. Si le besoin est réel, c'est un projet séparé.
- **Production EXL3 `mul1`** → non-objectif ; XENO est lossless.
- **Consommation directe de `.xnt` par ExLlamaV3** → dépend d'un plugin upstream ;
  on fournit seulement l'export safetensors.
- **Faire tenir un modèle de 600 GiB dans 256 GiB grâce à 72,5 %** → impossible :
  72,5 % est un gain de ~1,4×, pas de 4×.

---

## Ordre recommandé

1. **P0** (rapide, évite les malentendus).
2. **P1.1 → P1.2** (débloque un vrai build Arm64).
3. **P2** si un DGX Spark est disponible.
4. **P3** (utile pour GLM et les moteurs GPU standards).
5. **P1.3/P1.5 et P4** (performance, après la correction).

## Vérifications exécutées le 2026-12-11

| Vérification | Résultat |
|---|---|
| Build CMake x86 (MinGW64 GCC 15.2, Release) | **OK**, tous les targets |
| `ctest` sur les 21 suites | **21/21 passed** (144,69 s) |
| `pytest tests xeno_py/tests` | **29 passed** |
| `pytest tests/test_qwen4_xnt_generic.py tests/test_qwen4_xnt_stream.py` | **9 passed** |
| `python tests/test_qwen4_xnt_loader.py` | **PASS** |
| Configure CMake x86 et `-DXENO_FORCE_SCALAR=ON` | **OK** (le mode scalaire ne construit rien : suite x86-only) |
| Liens locaux `README.md` / `docs/README.md` | **tous valides** |

Ce qui n'a pas pu être exécuté ici : portage complet `core/bf16` sur Arm64,
noyaux NEON, benchmark GB10, CUDA `sm_121`, test d'un checkpoint GLM.

## Risques résiduels

- Aucun de ces points n'a été exécuté ici : pas de Spark, pas de CUDA, pas de
  checkpoint GLM.
- P1.2 peut révéler d'autres dépendances x86 cachées (assembleur, `-mbmi2`,
  OpenMP) une fois le premier fichier porté.
- Le numéro de version reste ambigu tant que D4 n'est pas tranché.
