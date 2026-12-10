# Registre d'intégration XPv4 (`bahira/xpv4-*`)

**Établi le 2026-12-10.** 46 dépôts `xpv4-*`. Ce registre dit, pour chacun : est-il **exécutable
en CPU localement**, quel **résultat a réellement été mesuré**, et est-il **couvert par un notebook
GPU T4**.

## Méthode (honnête)
- Clonés via `git`, compilés avec **MinGW gcc 15.2** (Windows, Haswell 8 cœurs, **AVX2/FMA, PAS AVX-512**),
  flags `-O3 -mavx2 -mfma -fopenmp -ffp-contract=off`, `OMP_NUM_THREADS=2`.
- `make` absent → compilation manuelle. MinGW n'a pas `posix_memalign`/`aligned_alloc` → **shim d'en-tête**
  injecté (`-include`), **sources des repos non modifiées**.
- Les repos de **base** utilisent AVX2 → exécutables ici. Les variantes **`-d128`** utilisent le cœur
  `xp512_d128.c` en **AVX-512 VNNI** (`_mm512_dpwssd_epi32`) → **non exécutables** sur ce CPU.
- Résultats exécutés par 3 subagents parallèles + un run direct.
- **Les speedups sont plus bas que les READMEs** (ceux-ci : 8 cœurs ; ici 2 threads) : la colonne fiable
  est l'**exactitude** (recall, match brute-force, BER…), pas le facteur de vitesse.

## Notebook GPU T4 existant
[`papers/notebooks/XENO_XPv4_GPU_T4.ipynb`](../papers/notebooks/XENO_XPv4_GPU_T4.ipynb) porte le **cœur XPv4
sur GPU** et l'instancie sur 4 domaines (recherche exacte, routage pages KV, MoE, LM-head réel Qwen2.5) +
contrôle clusterisé, avec oracle brute-force. Il couvre le **cœur**, **pas chaque repo individuellement**.

## Tableau

Légende CPU : ✅ exécuté · 🚫 nécessite AVX-512 (impossible ici) · 🖥️ nécessite GPU.

### Repos de base (AVX2) — exécutés en CPU
| Repo | CPU | Résultat mesuré (exactitude) | Vitesse | Notes |
|---|---|---|---|---|
| `xpv4-coulomb` | ✅ | potentiel exact | **0,2×** (négatif assumé) | SOG 14-Gauss + BVH, plus lent que `sqrt` direct (README l'admet) |
| `xpv4-crispr` | ✅ | **Recall exact vérifié** (0,79 % chunks) | 6,7× | sort 0 seulement si comptes == brute-force |
| `xpv4-exact-vecdb` | ✅ | **Recall 100 %** (K=1/10/50), index 3,29× plus petit | 0,7× / 0,6× | exécuté directement |
| `xpv4-fgt-63d` | ✅ | logKDE == GT exact | 7,7× | `DistToMode` ne décroît pas (README l'admet) |
| `xpv4-grain-audio` | ✅ | cos exact 0,726 vs 0,084 ; attaque préservée | 241× temps réel | CHECK OK |
| `xpv4-ising-20q` | ✅ | **8/8 exact** (0,107 % chunks) | 652× | sort non nul au moindre écart |
| `xpv4-kv-router` | ✅ | CHECK OK (cos needle 0,9999) | payload 3816×/255× | pire requête 0,999439 |
| `xpv4-lattice-sieve` | ✅ | **recall 8/8** (79,34 % chunks) | 7,6× | BVH build 19,3 s |
| `xpv4-omp` | ✅ | argmax exact, BF-match 8/8 | 3,2× | **Support = 1/8** atomes retrouvés (limite connue) |
| `xpv4-plato-telepathy` | ✅ | Scale 1,85 (vrai 1,85), AlignCos 0,99999, **cos final C 0,997** | — | sort 0 seulement si cos final > 0,99 |
| `xpv4-policy-brain` | ✅ | contrôle adapté ; XP == brute-force INT8 | 114 Hz | écart FP32 = quantification INT8 (README) |
| `xpv4-qubo-verify` | ✅ | 24/30/32Q MATCH ; **36Q & 40Q PROUVÉ OPTIMAL** | ~7,5 min (40Q) | 40Q opt-in |
| `xpv4-reasoner-6hop` | ✅ | 6/6 arêtes, cos 0,99998 (β=3,5 ET 5,5) | 187→45 ms | la « panne β=3,5 » ne se reproduit pas |
| `xpv4-rocs` | ✅ | **Exact 8/8**, Tanimoto 0,99985 (0,024 % ck) | **83,1×** | 1 itération Dinkelbach |
| `xpv4-shannon-map` | ✅ | **exact 100/100** (0 dB et 1,5 dB) | 13,9× / 10,3× | 100 trames/SNR |
| `xpv4-sharpe` | ✅ | **Exact 8/8** (9,18 % ck) | **46,3×** | 3 itérations Dinkelbach |
| `xpv4-sonar-3d` | ✅ | pic exact err 0,00 m | **0,1×** (négatif) | Bayes err 0,40 m |
| `xpv4-splat-ray` | ✅ | **PSNR 36,94 dB** | 0,9× | 16 rayons |
| `xpv4-symreg` | ✅ | **match brute-force EXACT**, Pearson 0,966 | **0,0×** (négatif) | la vérité cachée est retrouvée |
| `xpv4-xenosort` | ✅ (smoke) | tri exact (cos 0,99998) | 0,2× | **full 1M timeout >110 s** ; 0,2× après tri |
| `xpv4-hopfield-thermo` | ✅ | `Qnext_cos(XP,GT)=1.0` ; thermo F/⟨E⟩/S == GT | 0,7× (5 pas) | beta=1 5,4× ; beta=4 2,0× |
| `xpv4-avx512` | 🚫 | non exécuté | — | `_mm512_*` (AVX-512) sur Haswell impossible |

**Bilan base : 21/22 exécutés**, exactitude reproduite partout ; 1 bloqué (AVX-512). Vitesses allant de **0,0× (négatif honnête) à 652×**, selon le domaine et la charge.

### Variantes `-d128` (AVX-512 VNNI) et CUDA
| Repo | CPU | Raison | Couverture GPU |
|---|---|---|---|
| `xpv4-crispr-d128` | 🚫 | AVX-512 | prototype cœur (4 domaines, pas ce repo) |
| `xpv4-exact-vec-d128` | 🚫 | AVX-512 | ✅ section « exact Top-K » |
| `xpv4-fgt-d128` | 🚫 | AVX-512 | prototype cœur |
| `xpv4-grain-audio-d128` | 🚫 | AVX-512 | prototype cœur |
| `xpv4-hopfield-d128` | 🚫 | AVX-512 | prototype cœur |
| `xpv4-kvrouter-d128` | 🚫 | AVX-512 | ✅ section « KV page routing » |
| `xpv4-lattice-d128` | 🚫 | AVX-512 | prototype cœur |
| `xpv4-lattice-sieve-d128` | 🚫 | AVX-512 | prototype cœur |
| `xpv4-moe-d128` | 🚫 | AVX-512 | ✅ section « MoE routing » |
| `xpv4-omp-d128` | 🚫 | AVX-512 | prototype cœur |
| `xpv4-plato-d128` | 🚫 | AVX-512 | prototype cœur |
| `xpv4-policy-d128` | 🚫 | AVX-512 | prototype cœur |
| `xpv4-quantum-d128` | 🚫 | AVX-512 | prototype cœur |
| `xpv4-reasoner-d128` | 🚫 | AVX-512 | prototype cœur |
| `xpv4-rocs-d128` | 🚫 | AVX-512 | prototype cœur |
| `xpv4-shannon-d128` | 🚫 | AVX-512 | prototype cœur |
| `xpv4-sharpe-d128` | 🚫 | AVX-512 | prototype cœur |
| `xpv4-sonar-d128` | 🚫 | AVX-512 | prototype cœur |
| `xpv4-splatray-d128` | 🚫 | AVX-512 | prototype cœur |
| `xpv4-symreg-d128` | 🚫 | AVX-512 | prototype cœur |
| `xpv4-tristream-d128` | 🚫 | AVX-512 | prototype cœur |
| `xpv4-xenosort-d128` | 🚫 | AVX-512 | prototype cœur |
| `xpv4-d128` | 🚫 | AVX-512 | ✅ section « LM-head réel » (même nature GQA/attn) |
| `xpv4-cuda-d128` | 🖥️ | CUDA | à valider sur T4 (jamais compilé en amont) |

## Ce qui est intégré vs pas encore
- ✅ **22 repos de base** : exécutés et documentés ici (21 ok, 1 bloqué AVX-512).
- ✅ **Cœur XPv4 GPU** : porté et instancié sur 4 domaines + contrôle dans `XENO_XPv4_GPU_T4.ipynb`.
- 🚫 **23 variantes `-d128`** : non exécutables sur cette machine (AVX-512). Un port GPU dédié par repo reste à faire (le cœur GPU existe, pas chaque driver).
- 🖥️ **`xpv4-cuda-d128`** : à compiler/valider sur T4.

## Limites
- Toutes les mesures CPU viennent d'une machine Haswell **2 threads** avec **shim MinGW** → vitesses non comparables aux READMEs (8 cœurs, build POSIX natif).
- `xpv4-xenosort` full 1M non abouti (timeout).
- Les variantes `-d128` et CUDA n'ont **pas** été exécutées.

## Étapes suivantes (état au 2026-12-10)
- ✅ **Cœur XPv4 GPU** : dans `XENO_XPv4_GPU_T4.ipynb` (recherche exacte, routage KV, MoE, LM-head réel, contrôle clusterisé, **voie int8** fidèle au cœur `xp512_d128`).
- ⏳ **Ports GPU par domaine des 23 `-d128`** : non faits individuellement (le cœur est prêt, chaque driver reste à écrire et à valider sur T4).
- ⏳ **`xpv4-cuda-d128`** : à compiler et valider sur T4 (jamais compilé en amont).
- Priorité suggérée pour ce projet : `kvrouter-d128`, `d128`, `moe-d128`, `plato-d128`, `exact-vec-d128`.

## Résultat T4 mesuré (2026-12-10, `XENO_XPv4_GPU_T4.ipynb`)
Trois runs sur Tesla T4, **tout exact** (`exact=True`) mais **élagage quasi nul** sur ces jeux :
- `exact-vec` `1M×64` : `65 536/65 536` pages (100 %), XPv4 `96,7 ms` vs brute-force `1,6 ms` (**0,02×**)
- `kv-router` : `4 096/4 096` (100 %) · `moe-routing` : `256/256` pages
- `lm-head` réel Qwen2.5 : `9 472/9 496` (99,7 %), `27,7 ms` vs `2,24 ms` (**0,08×**)
- voie int8 (après fix) : exacte, `int8-clustered` élague `14,5 %` puis `98 %` (variable)
- **cœur fidèle** (box+boule+eps+radius de `xp_d128_gqa.c`) : borne **valide** mais `ub_max ≈ 4×` le vrai max → **0/16384 (0,0 %)** élagué en isotrope **et** clusterisé.

**Lecture honnête :** la borne XPv4, même fidèle, est **lâche en D=128** sur des données génériques ; le prototype Python est plus lent que cuBLAS malgré l'exactitude. Le vrai XPv4 en C élague à `0,02-0,1 %` sur ses benchmarks spécifiques (attention piquée, hiérarchie complète, INT4). **Conclusion contrôlée : XPv4 n'apporte pas de gain générique en D=128 ; son domaine est la donnée très piquée/structurée.** Pour un vrai gain attention sur modèles réels, voir l'élagage KV (Hölder) de `XENO_KV_Holder_T4.ipynb`.
