# Plan d'amélioration complet (2026-12-11)

Suite de [`PLAN_REMAINING_WORK_2026-12-11.md`](PLAN_REMAINING_WORK_2026-12-11.md),
élargi à tout ce qui peut être amélioré dans le dépôt, avec pour chaque item :
le pourquoi, l'effort (`S/M/L/XL`), la preuve d'acceptation, et si une **Tesla T4
Colab** peut le valider.

## 0. Point de départ vérifié

| Fait | Preuve |
|---|---|
| Build x86 + `ctest` | **21/21** passés (144,69 s) |
| Tests Python | **29** passés (`tests`, `xeno_py/tests`) |
| Tests `.xnt` | **9** passés + loader `PASS` |
| Artefact HF | 33/33 shards, index identique à la source, configs identiques |
| Arm64 | codec scalaire seulement ; suite CMake x86-only |
| CUDA | 6 noyaux standalone, validés sur T4 (`sm_75`), pas en CI |

## 1. Ce qu'une T4 peut (et ne peut pas) valider

| Peut valider sur T4 | Ne peut pas valider |
|---|---|
| Noyaux CUDA `core/cuda` (`sm_75`), comparaison à une référence CPU | `sm_121` (DGX Spark) |
| Décodage `.xnt` shard par shard, bit-exactitude, débit | chargement complet BF16 (~114 GB) |
| Quantization par shard (pic mémoire = 1 tenseur) | portage Arm64 / NEON |
| Tests Python du loader | inférence full-model |
| GGUF / llama.cpp avec offload MoE | mesures DGX Spark |
| Build x86_64 Linux du codec (AVX2 + OpenMP) | |

## 2. Convention : chaque lot livré avec son notebook T4

À chaque livraison, fournir un notebook `papers/notebooks/XENO_T4_Validate_<date>.ipynb` :

1. il vérifie le GPU (`sm_75`, VRAM) ;
2. il exécute les contrôles du lot ;
3. sa dernière cellule imprime un bloc **`PASTE THIS BLOCK BACK`** compact, à coller dans la conversation.

Le premier est `papers/notebooks/XENO_T4_Validate_2026-12-11.ipynb`.

---

## P0 — Fiabilité et cohérence de la release

| ID | Action | Pourquoi | Effort | Preuve d'acceptation | T4 |
|---|---|---|---|---|---|
| P0.1 | Commiter les docs en attente (`recipes/`, `qwen4-xeno-readme.md`, liens README) | arbre de travail propre, pas de dérive | S | `git status` propre, liens valides | non |
| P0.2 | Vérifier **les 33 shards** un par un (`verify=True`) | seul le shard 33 a été vérifié | M | 33/33, `0 mismatch`, log conservé | **oui** |
| P0.3 | Re-mesurer le loader multi-flux de bout en bout | le `0.152 GB/s` documenté décrit l'ancien format | M | `bench_xnt_load.py` sur le format actuel | **oui** |
| P0.4 | Ajouter les tests `.xnt` au workflow CI | ils ne sont pas couverts | S | job vert sur PR | non |
| P0.5 | Publier la wheel `0.9.1` | `0.9.0` est le dernier wheel publié | S | `pip install xenocodec==0.9.1` | non |
| P0.6 | Un seul chiffre de version partout (code, docs, HF) | incohérences passées `0.9.0/0.9.1/0.9.2` | S | `grep -r "0.9."` cohérent | non |

## P1 — Portabilité Arm64

| ID | Action | Pourquoi | Effort | Preuve d'acceptation | T4 |
|---|---|---|---|---|---|
| P1.1 | Garder chaque intrinsics AVX2 de `core/bf16` derrière `#ifdef __AVX2__` | **687** `_mm256_*` non gardés bloquent Arm64 | XL | build aarch64 sans erreur | non |
| P1.2 | Fallback scalaire complet pour `core/bf16` | parité avec `xeno_py` | L | tests de parité bit-exacte | non |
| P1.3 | CI cross-compile `aarch64-linux-gnu-gcc` + `qemu-aarch64` | aujourd'hui aucun test Arm64 | M | `ctest` vert sous qemu | non |
| P1.4 | Noyaux NEON (`v7` decode/encode) | le scalaire est correct mais lent | XL | parité + speedup mesuré | non |
| P1.5 | Benchmark complet sur DGX Spark | débit GB10 non mesuré | M | résultats dans `recipes/dgx-spark/results/` | non |

## P2 — GPU / CUDA

| ID | Action | Pourquoi | Effort | Preuve d'acceptation | T4 |
|---|---|---|---|---|---|
| P2.1 | Workflow CUDA manuel (T4 ou runner self-hosted) | les noyaux ne sont testés nulle part en CI | M | job CUDA vert | **oui** |
| P2.2 | Référence CPU pour chaque noyau + tolérance documentée | `max|dy|` est imprimé mais pas comparé | M | test automatique PASS/FAIL | **oui** |
| P2.3 | Cause racine de la régression Top15 eager (`27,44 → 17,9 tok/s`) | régression ouverte | L | profil + correctif ou limite documentée | **oui** |
| P2.4 | Valider `sm_121` sur DGX Spark | non validé | M | kernels compilés et exécutés | non |
| P2.5 | Benchmark GGUF/llama.cpp reproductible (T4) | chiffres de chat dépendants d'un run manuel | S | script + log horodaté | **oui** |

## P3 — Modèles et outillage

| ID | Action | Pourquoi | Effort | Preuve d'acceptation | T4 |
|---|---|---|---|---|---|
| P3.1 | Quantization **par shard** intégrée (`qwen4_xnt.py quantize`) | permet de produire un modèle 8/4-bit avec 1 tenseur en RAM | M | test sur shard réel, qualité mesurée | **oui** |
| P3.2 | Test sur un checkpoint GLM | support non démontré | M | pack/unpack bit-exact | non |
| P3.3 | Tests CLI `--work/--index/--repo` | la logique générique n'est testée qu'en Python | S | 3 tests CLI | non |
| P3.4 | Décision EXL3 `mul1` / ExLlamaV3 `.xnt` | non-objectif actuel | M | doc de décision | non |
| P3.5 | Documenter l'abliteration comme non-objectif | XENO est lossless | S | une ligne dans la matrice de compatibilité | non |

## P4 — Performance du décodeur

| ID | Action | Pourquoi | Effort | Preuve d'acceptation | T4 |
|---|---|---|---|---|---|
| P4.1 | Recouvrir I/O et décodage (prefetch shard suivant) | le débit est limité par le décodage séquentiel | M | gain mesuré vs 0,263 GB/s | **oui** |
| P4.2 | Paralléliser plusieurs shards | le loader traite un shard à la fois | M | scaling 1/2/4 threads | **oui** |
| P4.3 | Détection OpenMP dans le loader | threads Python en double sinon | S | pas de sursouscription | **oui** |
| P4.4 | Bench GPU `.xnt` (décodage en VRAM) | aucune mesure GPU du loader | M | chiffre dans `benchmarks/` | **oui** |

## P5 — Documentation et publication

| ID | Action | Pourquoi | Effort | Preuve d'acceptation | T4 |
|---|---|---|---|---|---|
| P5.1 | Synchroniser la carte HF | `v0.9.2`, `CI GREEN`, lien cassé | S | **fait** le 2026-12-11 | non |
| P5.2 | Publier `recipes/` et ce plan | index à jour | S | liens valides | non |
| P5.3 | One-pager « what works where » | éviter les sur-promesses | S | `docs/COMPATIBILITY.md` complété | non |
| P5.4 | Mettre `index.html` à jour avec les recettes | page GitHub Pages | S | page cohérente | non |

---

## 3. Ordre recommandé

1. **P0** complet (un jour).
2. **P2.1 + P2.2** : la T4 disponible permet enfin de tester CUDA en continu.
3. **P1.1 → P1.3** : le vrai chantier de portabilité (cross-compile d'abord, pour tester à chaque étape).
4. **P3.1** : la quantization par shard, utile et testable sur T4.
5. **P4** : optimisations mesurées, pas supposées.
6. P1.4/P1.5/P2.3/P2.4 quand le matériel (Spark, T4) est disponible.

## 4. Risques résiduels

- **P1.1** est un changement massif non testable sans toolchain aarch64 : faire la CI cross-compile **avant** de toucher au code.
- Une quantization par shard est **lossy** : elle doit rester opt-in et clairement séparée de la garantie lossless de XENO.
- Les chiffres T4 varient d'un run à l'autre (cf. `papers/notebooks/RESULTS_T4_QWEN4.md`) : toujours horodater et coller les sorties brutes.
