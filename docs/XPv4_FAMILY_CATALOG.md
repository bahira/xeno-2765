# Catalogue de la famille XPv4 (`bahira/xpv4-*`)

**Relevé le 2026-12-10** via `gh repo list bahira` : **46 dépôts** préfixés `xpv4`, organisés
en paires **`xpv4-<domaine>`** (version d'origine) et **`xpv4-<domaine>-d128`** (port à `D = 128`,
la taille de tête de Llama-3 / Qwen / DeepSeek).

## Statut honnête
- Ce sont des **démos de validation** : chacune mesure l'élagage de la hiérarchie de pages XPv4
  sur un problème de domaine, **vérifié contre un oracle brute-force** (et non contre une vérité
  externe).
- Les mesures publiées dans ces repos viennent d'un **`i7-7660U` (2 cœurs, WSL Ubuntu, gcc 13.3)**,
  **pas** d'une Tesla T4 ni d'un DGX Spark.
- Plusieurs repos documentent des **résultats négatifs contrôlés** (voir ci-dessous) : c'est un
  bon signe d'intégrité, pas une faiblesse.
- Structure type d'un repo : `xp512_d128.h` + `xp512_d128.c` (cœur XPv4 D=128), `<domaine>.c`,
  `Makefile`, `run.sh`, `README.md`, `LICENSE` (MIT).

## Groupes fonctionnels

### Attention / KV-cache / MoE (le plus proche de notre travail)
| Repo | Ce qu'il valide |
|---|---|
| `xpv4-d128` | Attention GQA à D=128 sur 1M de clés vs softmax FP32 brute-force |
| `xpv4-kvrouter-d128` | Routage Top-K de pages sur un KV-cache de 2^20 clés (D=128), borne de page + oracle |
| `xpv4-kv-router` | KV-cache long contexte en RAM CPU, le GPU ne reçoit que les chunks chauds + un résumé de 268 octets |
| `xpv4-moe-d128` | Routage Top-M de tokens par expert sur 2^20 tokens (D=128) |
| `xpv4-tristream-d128` | Flux T0 pondéré par l'énergie, hiérarchie XPv4 sur le sous-espace T0 |

### Recherche exacte / vecteurs
| Repo | Ce qu'il valide |
|---|---|
| `xpv4-exact-vec-d128` | Top-K exact sur 2^20 vecteurs (D=128), 100 % recall vs oracle |
| `xpv4-exact-vecdb` | Recherche exacte « zero-build » AABB/ball, 100 % recall, index 3,3× plus petit |

### Transfert croisé / Plato's Key
| Repo | Ce qu'il valide |
|---|---|
| `xpv4-plato-d128` | Transfert latent inter-modèles à D=128, zéro reconstruction d'index |
| `xpv4-plato-telepathy` | Plato's Key = rotation orthogonale fermée `R` + échelle `s` ajustées sur paires d'ancrage ; `<Q_B, sRK_A> = <sR^T Q_B, K_A>` → l'index donneur de 1M clés est interrogé **inchangé** |

### Scientifique / géométrique
| Repo | Ce qu'il valide |
|---|---|
| `xpv4-lattice-d128`, `xpv4-lattice-sieve(-d128)` | Plus proche vecteur / crible de paires sur points 2^20 en R^128 |
| `xpv4-fgt(-d128)`, `xpv4-fgt-63d` | Fast Gauss Transform exact / KDE gaussienne 127-d |
| `xpv4-sonar(-d128)`, `xpv4-sonar-3d` | Localisation SRP / SRP-PHAT sur 1M voxels |
| `xpv4-splatray-d128`, `xpv4-splat-ray` | Rendu de splats 3D (Veronese-Plücker) |
| `xpv4-coulomb` | Potentiel Coulomb 1M particules (SOG 14-Gaussiennes + BVH Morton) — **négatif** : précis mais plus lent que `sqrt` direct |
| `xpv4-grain-audio(-d128)` | Récupération granulaire audio, index de grains exact |
| `xpv4-crispr(-d128)` | Recherche hors-cible CRISPR-Cas9 exacte sur 1M loci |

### Mathématiques / optimisation
| Repo | Ce qu'il valide |
|---|---|
| `xpv4-omp(-d128)` | Orthogonal Matching Pursuit sur 2^20 atomes — **négatif** : argmax exact mais OMP ne récupère que 1/8 des atomes plantés |
| `xpv4-symreg(-d128)` | Recherche de loi symbolique sur un génome de 1M équations |
| `xpv4-sharpe(-d128)` | Maximisation du ratio de Sharpe sur 1M portefeuilles (Dinkelbach) |
| `xpv4-rocs(-d128)` | Maximisation du Tanimoto continu sur 1M conformères (Dinkelbach) |

### Quantique / spin / information
| Repo | Ce qu'il valide |
|---|---|
| `xpv4-quantum-d128` | Recherche de l'état fondamental + thermodynamique de Gibbs sur 2^20 vecteurs de signes Pauli-Z |
| `xpv4-hopfield-d128`, `xpv4-hopfield-thermo` | Oracle thermodynamique sur 2^20 motifs — **négatif** : chemin exact L0 vérifié, mais le coarse-graining n'est **pas** exact à grand `beta` |
| `xpv4-ising-20q` | État fondamental Ising/QUBO frustré 20 spins exact |
| `xpv4-shannon-d128`, `xpv4-shannon-map` | Décodage soft-MAP exact de codes linéaires binaires |
| `xpv4-qubo-verify` | Vérification indépendante en balayage complet de l'état fondamental QUBO 32 qubits |

### Contrôle / raisonnement
| Repo | Ce qu'il valide |
|---|---|
| `xpv4-policy-d128`, `xpv4-policy-brain` | Contrôleur « sans poids » sur expériences (2^20), patch live d'un chunk |
| `xpv4-reasoner-d128`, `xpv4-reasoner-6hop` | Raisonnement associatif à 6 sauts sur 1M mémoires — **négatif** : l'échec annoncé à `beta=3.5` ne se reproduit pas |

### Systèmes / tri / ISA
| Repo | Ce qu'il valide |
|---|---|
| `xpv4-avx512` | Noyaux AVX-512 VNNI pour les bornes XPv4, à côté de la référence AVX2 et de l'oracle scalaire |
| `xpv4-cuda-d128` | Port CUDA des noyaux XPv4 D=128 — **non compilé** (écrit sans GPU/nvcc), jamais exécuté |
| `xpv4-xenosort(-d128)` | Tri SimHash + Gray + radix des clés vs hiérarchie AABB/ball — **nuancé** : gain réel à signal moyen, aucun gain à signal fort |

## Ce que j'en retiens
1. La famille XPv4 est une **campagne de validation multi-domaines** d'un même cœur de page-hiérarchie,
   pas 46 algorithmes différents. Le cœur réutilisable est `xp512_d128.{h,c}`.
2. Les cas **directement réutilisables pour notre travail GGUF/KV** : `xpv4-kvrouter-d128`,
   `xpv4-d128`, `xpv4-moe-d128`, `xpv4-plato-telepathy`, `xpv4-exact-vecdb`.
3. Le point faible commun : tout est vérifié contre un **oracle brute-force** maison, sur **2 cœurs
   i7** ; aucun n'est validé sur GPU T4. `xpv4-cuda-d128` est explicitement **non compilé**.

## Note
Ce catalogue a été établi à partir des descriptions GitHub et de l'inspection des fichiers des
repos clés (`xpv4-d128`, `xpv4-kvrouter-d128`, `xpv4-plato-telepathy`) via `gh`/`gh api`. Je n'ai
pas cloné ni exécuté les 46 dépôts.
