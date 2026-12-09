# XENO-2765 × GROUNDED/OMEGA × SPEAR — Plan Directeur CPU-Optimal (Intel Core i7-7660U, 2C/4T, AVX2/BMI2, Sans GPU)

> **Auteur de la synthèse** : Swarm `XENO-2765` (synthèse unifiée des **3 piliers** : le dépôt `XENO-2765`, le corpus de **36 papiers + 1 modèle compressé** sur [`bahira.github.io/bahira/`](https://bahira.github.io/bahira/), et le hub [`rabdelaal.github.io`](https://rabdelaal.github.io/) — programme **GROUNDED / OMEGA** P1–P4, artefacts V11/V12, **SuperSPEAR / SpearVM / SPEAR Unified** et **VÆKTOR 3.11.0**).
> **Cible matérielle** : Intel Core **i7-7660U** (Kaby Lake, 2 cœurs physiques / 4 threads, AVX2 + FMA3 + BMI2, **sans AVX-512**, **sans AVX-VNNI**, 16 Go RAM, Windows, **0 GPU dédié**).
> **Contrat fondamental** : **Exactitude vérifiée** (`memcmp == 0` sur les flux compressés, 0 faux négatifs sur l'élagage XPv4, certificats entiers exacts GROUNDED/OMEGA vérifiés en précision arbitraire, comparaison systématique contre oracle FP64 force brute, et discipline stricte `-ffp-contract=off`).

---

## 1. Vision Exécutive & Enveloppe Matérielle (Kaby Lake 2C/4T)

### 1.1 Vision Directrice
L'écosystème unifié **XENO // XPv4 // GROUNDED-OMEGA // SPEAR** de Romain Abdel-Aal repose sur un principe fondateur : **remplacer l'itération aveugle et l'approximation incontrôlée par des structures algébriques, géométriques et probabilistes exactes** — codage BF16 par séparation d'exposants (`XENO`), arithmétique entière factorisée par seaux, élagage dual-tree certifié (`XPv4`), certificats entiers d'arrêt précoce et d'échantillonnage catégoriel exact par enveloppes (`GROUNDED / OMEGA` P1–P4), et noyaux mathématiques polynomiaux AVX2/FMA vérifiés (`SpearVM` / `SuperSPEAR` / `VÆKTOR`).

Sur une machine portable **CPU-only 2C/4T sans GPU**, l'erreur classique consiste à tenter de porter tels quels des noyaux conçus pour la bande passante HBM3 d'un GPU (CUDA Tensor Cores, GEMV dense BF16 fusionné en cache L3 chaud). Ce plan directeur adopte l'approche inverse, fondée sur la physique réelle du silicium Kaby Lake :
1. **Exploiter à 100 % les avantages natifs du CPU** : branch-and-bound exact à haute sélectivité (`XPv4`), tables L1-résidentes en registres GPR purs (`v6 tANS` + `_bzhi_u64`), index compacts 100M–1B en RAM (`XENO-100M-BITBUCKET`, `XENO-GIGA-1B`), échantillonnage exact par enveloppes sur grands vocabulaires et arrêt précoce MoE certifié (`Vocabulary Horizon` / `OMEGA`), GEMV INT8 bloqué 8-lignes (`vpmaddubsw + vpmaddwd`) avec égalisation SmoothQuant, et polynômes transcendants AVX2+FMA (`SpearVM`).
2. **Respecter les frontières physiques documentées** dans `XENOTRUEPAPER.pdf` (§6.2), `real-kv-validation/RESULTS.md`, et les prépublications `GROUNDED / OMEGA` : ne jamais déployer un déballage BF16 fusionné dans le régime L3-chaud où il est plus lent que le BF16 brut, ne jamais forcer le parallélisme SIMD sur un *carryless range coder*, ne jamais exécuter les certificats Python P1/P4 sur des tenseurs résidents en RAM (réservés aux frontières I/O / mmap / MCP), et ne pas s'appuyer sur les enveloppes temporelles V12 sur des GRU récurrents sujets à la dérive d'état.

### 1.2 Profil Matériel Détaillé — Intel Core i7-7660U (Kaby Lake-U)

| Caractéristique | Spécification i7-7660U | Impact Direct sur XENO-2765 |
| :--- | :--- | :--- |
| **Cœurs / Threads** | 2 cœurs physiques / 4 threads (HT) | Parallélisme optimal avec OpenMP `num_threads(2)` ou `4` + `schedule(dynamic, 16)` sur les Super-Pages ; éviter la sur-synchronisation fine. |
| **Cache L1d / L1i** | 32 KiB L1d + 32 KiB L1i par cœur | **Idéal** pour la table LUT `v6 tANS` (8 KiB, 100 % L1d) et les chunks XPv4 de 16 vecteurs (`16 × 64 × 1B = 1 KiB` en int8, `4 KiB` en FP32). |
| **Cache L2** | 256 KiB par cœur | Absorbe aisément les métadonnées AABB/Ball des Super-Pages actives et les tampons de travail de 4K poids (`Unified-4K`). |
| **Cache L3 (LLC)** | 4 MiB partagé (eDRAM 64 MiB sur Iris Plus 640 côté iGPU, non adressable directement en SIMD CPU) | **Frontière critique** : tout tenseur < 4 MiB est *L3-resident* (BF16 brut plus rapide que v7) ; tout tenseur > 8–16 MiB devient *DRAM-bound* (compression v7/v7e/Top7-3Bit utile pour le stockage/streaming). |
| **Bande passante DRAM** | Dual-channel LPDDR3/DDR4 (~25–34 GB/s théorique, ~18–24 GB/s soutenu) | Les écritures non-temporelles (`vmovntdq`) économisent 1.72× de trafic RFO (*Read-For-Ownership*) lors du décodage de gros checkpoints (> 16 MiB). |
| **Jeux d'instructions** | **AVX2**, **FMA3**, **BMI1/BMI2** (`_bzhi_u64`, `_tzcnt_u64`), **F16C** | Accélération native 256-bit (`vpshufb`, `vpmullw`, `vpmaddubsw`, `vpmaddwd`, `vfmadd231ps`) et extraction de bits sans branchement en 1 cycle (`_bzhi_u64`). |
| **Absences notables** | **Pas d'AVX-512**, **Pas d'AVX-VNNI** (`vpdpbusd`), **Pas de GPU CUDA** | INT8 GEMV doit passer par le chemin 2-instructions AVX2 (`vpmaddubsw` + `vpmaddwd` avec accumulateur 8-lignes) ; garde `#ifdef __AVXVNNI__` conservée pour portabilité future. |
| **RAM Système** | 16 Go | Permet d'héberger confortablement des index XPv4 1M×64D (~50–718 MiB), `100M-BITBUCKET` (768 MiB), `GIGA-1B` (1.00 GiB), et des shards Qwen/Llama en streaming/mmap. |

---

## 2. Architecture Globale & Cartographie Dépôt ↔ Corpus Bahira (36 Papiers)

### 2.1 Vue d'Ensemble Architecturale

```mermaid
flowchart TD
    subgraph PILLAR1["Pilier 1 : Codec & Arithmétique Exacte (XENO)"]
        C_CORE["core/xeno_core.h\nModes 0-5, Mode 6b v7, tANS10"]
        C_CROSS["core/xeno_cross.h + xeno_core.dll\nv7 / v7e / raw + ASM vmovntdq"]
        C_INT8["benchmarks/xeno_int8_gemv.c\n8-row AVX2 INT8 + SmoothQuant"]
        C_BUCKET["usecases/xeno_bucket\nBucket-Factored int64, Kulisch, Freivalds"]
    end

    subgraph PILLAR2["Pilier 2 : Moteur Géométrique Exact (XPv4)"]
        X_H["core/xeno_xpv4.h\nDual AABB ∩ L2 Ball, O1/O2, Dinkelbach, Active-Mask"]
        X_BENCH["benchmarks/bench_xpv4_cpu.c\nOracle FP64 + Benchmarks i7-7660U"]
        X_DB["benchmarks/xeno_dual_bounds.c\nPrototype historique AABB ∩ L2"]
        X_SCALE["Extensions 100M-1B (Phase 2)\nGIGA-1B (1 GiB) & 100M-BITBUCKET (768 MiB)"]
    end

    subgraph INTERFACES["Couches Système, Bindings & Distribution"]
        CLI["cli/xeno.c + bin/xeno.exe\nCLI XN27 / BF16"]
        PY["xeno_py/ (PyPI xenocodec 0.4.0)\nctypes + VectorDB + safetensors"]
        OSFS["osfs/win/ (xeno_lazy.c)\nLazy 32 KiB Paging / mmap"]
        HF["qwen4_xnt.py\nQwen4-35B-A3B-XENO (67.11%, SHA-256)"]
    end

    C_CORE --> C_CROSS
    C_CROSS --> CLI
    C_CROSS --> PY
    C_CROSS --> OSFS
    C_CROSS --> HF
    C_INT8 --> PY
    X_DB -. "Refondu & unifié dans" .-> X_H
    X_H --> X_BENCH
    X_H -. "Binding Phase 2" .-> PY
    X_H -. "Out-of-core Phase 2" .-> OSFS
    X_H --> X_SCALE
```

### 2.2 Liaison des 36 Papiers de `bahira.github.io/bahira/` aux Modules du Dépôt

```mermaid
flowchart LR
    subgraph FLAGSHIP["7 Papiers Flagship (Roadmap 2026-2027)"]
        F1["#1 XENO (ICML/TMLR)\nBF16 Bucket, v6 GPR-tANS, Top7-3Bit, phi32"]
        F2["#2 XPv4 (VLDB)\nDual AABB ∩ Ball, L2, Dinkelbach"]
        F3["#3 Schrödinger-Flow (NeurIPS)\nScore Tweedie exact + N_eff(sigma)"]
        F4["#4 XENO-MPPI (L4DC/CoRL)\nContrôle RK4 1-6 kHz, Advantage Embedding"]
        F5["#5 Acoustic Surgery (TUFFC/ICASSP)\nNulling 1M x via L_B^2 + Dinkelbach"]
        F6["#6 Heston-Cov (ICAIF)\nPricing exotique + Greeks Cov single-pass"]
        F7["#7 DP-Oracle (TPDP)\nExponential Mechanism + cutoff adaptatif"]
    end

    subgraph STUDIES["29 Études de Cas Scientifiques & Systèmes"]
        S1["Espaces Implicites & 100M-1B (5)\n320Q, 128Q, 40Q, GIGA-1B, 100M-BITBUCKET"]
        S2["Active-Mask & Inverses (4)\nMarginalisation, Exoplanètes, Séismes, Protéines"]
        S3["Zero-Backprop ML & Symbolique (6)\nKernel-MoE/Rung-3, Local-KRR, LoRA, RKS-OMP, AST, CP"]
        S4["Géométrie, Info & Sécurité (4)\nLID/Ricci, Anti-Hopfield, Rate-Distortion, O(D) Isometry"]
        S5["Physique, Bio, Rendu & AML (10)\n3-Body, Kessler, LES, Kuramoto, Drum, B3, FBA, CRISPR, Caustics, NetLSD"]
    end

    F1 --> M1["core/xeno_core.h\ncore/xeno_cross.h\nusecases/xeno_bucket"]
    F2 --> M2["core/xeno_xpv4.h\nbenchmarks/bench_xpv4_cpu.c"]
    F3 & F4 & F5 & F6 & F7 --> M2
    S1 & S2 & S3 & S4 & S5 --> M2
```

#### Synthèse de Couverture des 36 Papiers + Ressources
- **Pilier Compression & Arithmétique Exacte** : `XENOTRUEPAPER.pdf` (Priorité 1), `Qwen4-35B-A3B-XENO` (HF, 67.11 % sur shard 33, bit-exact SHA-256), `xenocodec` v0.4.0 (PyPI), repos `xeno`, `xeno-2765`, `xeno-exact-numerics`, `xeno-kernel`, `xeno-osfs`, `xeno-dna`.
- **Pilier XPv4 & Opérateurs $O_1/O_2$/Dinkelbach/Active-Mask** : Les **6 autres papiers flagship** (`XPv4`, `XENO-SCHRÖDINGER-FLOW`, `XENO-MPPI`, `XENO-ACOUSTIC-SURGERY`, `XENO-HESTON-COV`, `XENO-DP-ORACLE`) ainsi que les **29 études de cas** partagent tous le même socle algorithmique (`core/xeno_xpv4.h`) : hiérarchie KD-Quickselect en Super-Pages (256) / Chunks (16), bornes admissibles `UB_box ∩ UB_ball` et `UB_ball,L2`, fenêtre thermique certifiée $m_{\text{best}} - \Delta_{\text{cut}}$, et réductions exactes en un seul passage ($\arg\max$, $\mathbb{E}_\beta[V]$, $\ln Z$, entropie $S$, $N_{\text{eff}} = e^S$, $\hat{d}(x) = \Delta\ln Z/\Delta\ln\sigma$, $\Delta = \beta\text{Cov}_\beta(K_S, V)$).
- **Note d'audit documentaire** : Sur le site live `bahira.github.io/bahira/`, `papers/XPv4.pdf` sert actuellement le même fichier PDF (601 Ko, en français) que `papers/XPv4-EXACT-FACTORIZED-EVALUATION.pdf`, tandis que la spécification anglaise consolidée VLDB 2027 est décrite dans `papers/submission-roadmap.pdf` et `papers/XPv4.md` du dépôt.

---

## 3. Matrice de Décision : Gagnants CPU-Optimaux vs Frontières Physiques à Éviter

### 3.1 Gagnants CPU-Optimaux (Prioritaires sur i7-7660U 2C/4T)

| Technologie / Algorithme | Papier(s) Source | Propriété Clé & Gain Mesuré | Pourquoi c'est Optimal sur i7-7660U (Sans GPU) |
| :--- | :--- | :--- | :--- |
| **XPv4 Dual AABB $\cap$ Isometric L2 Ball** (`O1` Top-K) | `XPv4`, `Schrödinger-Flow`, `Kessler`, `LES`, `Program-Synth` | 0 faux négatifs ; 93 %–99.9 % des chunks élagués sur variétés structurées (0.18–4 ms sur 8C, ~0.5–12 ms sur 2C). | Chunks de 16 vecteurs résidents en **L1d (1–4 KiB)** ; bornes vectorisées AVX2 ; le coût passe de $O(N)$ à $O(N_{\text{actif}})$ sans aucune dépendance GPU. |
| **XPv4 Two-Pass Thermal Softmax (`O2`)** | `Schrödinger-Flow`, `RICCI-DIMENSION`, `HESTON-COV`, `SHANNON-RD`, `CAUSAL-RUNG3` | Calcule en 1 passe exacte $\mathbb{E}_\beta[V]$, $\ln Z$, $S$, $N_{\text{eff}}=e^S$, LID $\hat{d}(x)$ et Greeks $\beta\text{Cov}_\beta$ à $10^{-8}$–$10^{-15}$ près. | Remplace des heures de MCMC ou des scans FP64 $O(N)$ par quelques millisecondes CPU, vérifiables contre oracle FP64. |
| **Parametric Dinkelbach Lifting** | `XPv4`, `ACOUSTIC-SURGERY`, `METABOLIC-FBA`, `KNOT-B3` | Maximise $\frac{\langle Q_A, K_t\rangle}{\text{Cost}(K_t)}$ ou $\frac{\langle Q_A, K_t\rangle}{|p_B|^2+c}$ en 3–5 itérations linéaires, **zéro reconstruction d'index**. | Réutilise exactement le même moteur `O1` AVX2 ; suppression d'intensité $10^6\times$ en 1.64 ms (8C). |
| **Sign-Safe Active-Mask AABB-L2** | `Arbitrary-Subset`, `Exoplanet`, `Seismic`, `Protein Loop` | Conditionnement exact sur un sous-ensemble dynamique $S \subseteq \{1..D\}$ sans biais de *zero-padding* ni rebuild. | Bitmask + `D_pad` aligné 32 octets ; idéal pour capteurs asynchrones et spectres tronqués sur CPU. |
| **v6 GPR-Only 11-bit 5-Lane tANS** | `XENOTRUEPAPER.pdf` (§4.1) | Ratio **65.98 %–66.22 %** (borne Shannon 65.38 %), table **8 KiB L1**, 0 registre FPU/SIMD, 5.9–6.9 GiB/s (8C). | `_bzhi_u64` (BMI2) est natif 1 cycle sur Kaby Lake ; $7 + 5\times 11 = 62 \le 64$ bits dans 1 seul `uint64_t` sans branchement. |
| **v7 / v7e BF16 Streaming + `vmovntdq` + `mmap`** | `XENOTRUEPAPER.pdf` (§4.2–4.3), `Qwen4-35B-A3B-XENO` | Ratio **66.2 %–75.1 %** bit-exact (`memcmp == 0`), réduction RFO **1.72×** sur DRAM froide (>16 MiB). | Réduit de 25 %–34 % le stockage SSD/RAM des checkpoints et permet le chargement paresseux (*lazy paging*) au-delà de 16 Go. |
| **GIGA-1B (1 GiB) & 100M-BITBUCKET (768 MiB)** | `Sub-11 ms...1.074B`, `Exact Continuous-Query 100M` | 1.074 milliard de vecteurs RQ en **1.00 GiB RAM** (histogramme 256-bins `exp()`) ; 100.66M bipolaires en **768 MiB** (`UB_bitmask ∩ UB_hamming`). | Exploite `_tzcnt_u64` (BMI1) et des LUT 8-octets en cache L1 ; rend l'échelle 100M–1B praticable sur un portable 16 Go. |
| **INT8 8-Row Blocked AVX2 GEMV + SmoothQuant** | `benchmarks/xeno_int8_gemv.c`, `real-kv-validation/RESULTS.md` | **Seul chemin GEMV > 1× sur Kaby Lake 2C/4T** : 1.02× prefill / **2.10× génération** (8b), 1.019× PPL, 0.951 top-1 (`8bsh`). | Contourne l'absence d'AVX-VNNI via `vpmaddubsw + vpmaddwd` bloqué sur 8 lignes (maximise la réutilisation des registres YMM sans spill). |
| **Bucket-Factored Exact Integer Algebra** | `XENOTRUEPAPER.pdf` (§3), `xeno-exact-numerics` | Associativité stricte `1T == 8T`, immunité Kulisch (0.0 err), Freivalds exact mod $2^{61}-1$. | Réservé aux **audits de reproductibilité, preuves cryptographiques/Freivalds et oracles** (non au chemin d'inférence rapide, car 0.04× vs BF16 brut). |

### 3.2 Frontières Physiques Documentées & Chemins à Éviter sur CPU 2C/4T

| Chemin / Algorithme | Limite Physique Mesurée | Raison & Recommandation sur i7-7660U |
| :--- | :--- | :--- |
| **GEMV Dense BF16 Fusionné (v7 / Top7-3Bit) en L3 Chaud** | **0.35×–0.71×** vs BF16 brut sur 2C/4T (plafond roofline DRAM = $4/3\times$ moins ~8–10 cycles ALU de déballage). | **À éviter** pour l'inférence dense sur CPU 2C. Utiliser v7/v7e pour le **stockage/streaming** + déballage batch `vmovntdq`, ou passer à `xeno_int8_gemv` pour l'inférence. |
| **SIMD Carryless Range Coder (Encode)** | Ralentit de **134.2 → 90.6 MiB/s** sur 8 voies AVX2. | Les boucles `while` de renormalisation dépendantes des données brisent le *lockstep* SIMD. **Toujours préférer `v6 GPR-tANS`** sur CPU. |
| **RoPE AR(2) sur Clés de Tokens Non Corrélées** | Amplifie l'écart-type des résidus de **1.73×** (0.693 → 1.197). | Ne l'appliquer **que** sur des trajectoires lisses ou des canaux basse fréquence/sink (avec prédicteur de rotation $SO(2)$ à 1 pas). |
| **Élagage Inner-Product sur KV Réels Anisotropes / Bruit Fort / DP Petit $\epsilon$** | Ouvre 96 %–100 % des chunks (ex. `0.3×` vs BLAS à 196k clés KV ; `100 %` en DP $\epsilon \le 2$ ; `100 %` dans les vides anti-Hopfield). | Sur données bruitées ou anisotropes, privilégier **`UB_ball,L2` isométrique** (qui élague fortement) ou basculer dynamiquement vers un scan SIMD linéaire si le taux d'ouverture dépasse ~25 %. |
| **Noyaux CUDA / Tensor Core / WebGPU (Codex v3.0)** | Présents uniquement dans le notebook Colab T4 (`XENOCLEAN_T4_2026-12-04.ipynb`) ; aucun GPU local. | **Hors scope local** (cf. Phase 3 optionnelle sur Colab T4/A100). |
| **OSFS Linux (`LD_PRELOAD`) & Windows ProjFS** | Linux-only (`sys/mman.h`/`sigaction`) ; ProjFS bloqué (pas de `projectedfslib.h` dans MinGW, sans droits admin). | Sur Windows local, utiliser exclusivement **`osfs/win/xeno_lazy.c`** (lazy page store 32 KiB en espace utilisateur) + `MapViewOfFile` (Win32 mmap). |

---

## 4. Feuille de Route par Phases (Implémentation & Benchmarks)

### Phase 1 — Livrables Locaux Immédiats (**SHIPPED & VERIFIED**)
Objectif : doter `XENO-2765` d'un moteur XPv4 C99/AVX2/BMI2 autonome, corriger les défauts CPU critiques identifiés en audit, et établir une ligne de base mesurée et vérifiée sur l'i7-7660U.

1. **[SHIPPED & VERIFIED] Moteur XPv4 CPU-Optimal (`core/xeno_xpv4.h` + `benchmarks/bench_xpv4_cpu.c` → `bin/bench_xpv4_cpu.exe`)** *(`@xpv4-builder`)* :
   - Index dual `AABB ∩ Isometric L2 Ball` (`XenoXPv4Index`), chunks L1 de 16 vecteurs, `D_pad` aligné 32 octets, bornes arrondies vers l'extérieur (`-ffp-contract=off`).
   - Opérateurs complets : `xeno_xpv4_topk` ($O_1$, 0-miss), `xeno_xpv4_softmax_o2` ($O_2$ : $\mathbb{E}_\beta[V]$, $\ln Z$, $S$, $N_{\text{eff}}$), `xeno_xpv4_dinkelbach` (fractionnel 3–5 itérations), `xeno_xpv4_masked_topk` (Active-Mask sans rebuild).
   - Parallélisme OpenMP calibré 2C/4T (`schedule(dynamic, 16)`) et validation complète contre oracle FP64 (64k, 256k, 1M × 64D).
2. **[SHIPPED & VERIFIED] Durcissement Cœur & Toolchain (`core/xeno_core.h`, `benchmarks/xeno_int8_gemv.c` + `xeno_int8_gemv.dll`)** *(`@core-optimizer`)* :
   - Garde sécurisée `K <= 16` dans `xeno_enc_m1` (élimine le crash sur données 256 symboles en appel direct).
   - Unification de la macro `DOT_U8S8` (`#ifdef __AVXVNNI__` + fallback AVX2 `maddubs+madd`) dans `gemv_blocked4` et `gemv_blocked8`, recompilation `xeno_int8_gemv.dll`.
   - Exécution complète de `benchmarks/bench_all.ps1` (10/10 benchmarks) sur l'i7-7660U.
3. **[SHIPPED & VERIFIED] Vérification Indépendante** :
   - Recompilation propre (`-Werror`), audit `git diff`/`git status`, exécution live de `bin/bench_xpv4_cpu.exe`, tests Mode 1 256-symboles, et validation des chiffres réels dans les Sections 5.1–5.3 ci-dessous.

### Phase 2 — Mise à l'Échelle CPU-Only, Bindings Python & Vocabulary Horizon (**Cœur SHIPPED & VERIFIED** ; Extensions 100M–1B à suivre)
Objectif : connecter les moteurs C99 natifs à `xeno_py`, lever le plafond RAM des 8M vecteurs via `MapViewOfFile`, intégrer l'échantillonnage certifié `Vocabulary Horizon` en INT8 AVX2, puis intégrer les index ultra-compacts 100M–1B.

1. **[SHIPPED & VERIFIED] XPv4 Out-of-Core via Win32 `mmap` (`core/xeno_xpv4_mmap.h` + `benchmarks/bench_xpv4_mmap.c` → `bin/bench_xpv4_mmap.exe`)** :
   - Séparation des en-têtes Super-Pages (`AABB + centroid + R_B`, résidents en RAM : **0.88 MiB** pour 1M, **1.75 MiB** pour 2M — réduction RAM **314×**) et des payloads de chunks mappés sur disque (`MapViewOfFile`). **99.95 % des Super-Pages restent non touchées** (`2/4096` à 1M, `4/8192` à 2M), parité bit-exacte 11/11 PASS (`max|dEV|=0.00e+00`).
2. **[SHIPPED & VERIFIED] Exposition Native DLL + `xeno_py` (`core/xeno_xpv4_dll.c`, `core/xeno_xpv4.dll`, `xeno_py/xeno_py/{xpv4,__init__,vectordb}.py`, `tests/test_xeno_py_xpv4.py`)** :
   - Bindings `ctypes` natifs dans `xeno_py.VectorDB(engine="xpv4")` avec rétrocompatibilité totale : **32.38×** en mémoire et **311.99×** sur index committé à 256K (`0` misses, 100 % PASS).
3. **[SHIPPED & VERIFIED] Vocabulary Horizon AVX2 INT8 Certified LM-Head (`core/xeno_vocab_horizon.h` + `benchmarks/bench_vocab_horizon.c` → `bin/bench_vocab_horizon.exe`)** :
   - Élagage certifié par enveloppes + échantillonneur Gumbel-Max top-down exact + repli adaptatif sur distribution plate : **11.77×–17.00×** à 32K et **4.26×–12.83×** à 152K (forme Qwen2.5-0.5B `151,936×896`), **0 misses** partout.
4. *[Prochaine étape]* **Intégration `XENO-GIGA-1B` & `XENO-100M-BITBUCKET` + Auto-détection BF16** (`core/xeno_giga1b.h`, `core/xeno_bitbucket100m.h`, `xeno_compress_auto`) :
   - Index RQ 1 GiB (65,536 centroïdes + codebook résiduel 256 + masque 256-bit `_tzcnt_u64` + Softmax par histogramme 256-bins) et index bipolaire 768 MiB (`UB_bitmask ∩ UB_hamming`).
5. *[Prochaine étape]* **Validation Réelle sur Têtes LLM (`real-kv-validation/`)** :
   - Remplacer la dépendance externe vers `libxpv4.dll` par `core/xeno_xpv4.dll` compilé localement et exécuter `EXTERNAL_MODEL_PROTOCOL.md` / `.safetensors` réels (Qwen2.5 / Llama-3).

### Phase 3 — Workflow Hybride Optionnel Cloud GPU (Colab T4 / A100)
Objectif : uniquement si l'on souhaite valider ou publier les volets explicitement GPU-dépendants du corpus sans bloquer le développement local CPU.

1. **Extraction des Noyaux CUDA du Notebook Codex v3.0** (`papers/notebooks/XENOCLEAN_T4_2026-12-04.ipynb`) :
   - Extraire Top7-3Bit CUDA unpack+GEMV, Hölder KV fused CUDA, et split 9-bit `dp4a` dans `xeno-gpu/` avec tests de parité bit-exacte contre nos oracles CPU.
2. **Packaging Progressif Qwen4-35B-A3B (`qwen4_xnt.py`)** :
   - Exécuter le packing/déballage BF16 bit-exact (SHA-256) sur CPU local ou VM cloud, et déléguer uniquement l'inférence dense FP16/BF16 de modèles > 7B aux instances GPU externes.

---

## 5. Live i7-7660U Benchmark Results

> *Résultats confirmés en direct sur cette machine (**Intel Core i7-7660U**, 2C/4T, AVX2/FMA3/BMI2, Windows, sans GPU) après compilation et exécution de `bin/bench_xpv4_cpu.exe`, des correctifs `core/xeno_core.h` / `benchmarks/xeno_int8_gemv.c` (`xeno_int8_gemv.dll`), et de la suite complète `benchmarks/bench_all.ps1` (10/10 PASS).*

### 5.1 Toolchain Locale Vérifiée
- **Compilateur C/C++** : `gcc.exe` **15.2.0** (`x86_64-posix-seh-rev0`, MinGW-Builds)
- **Drapeaux ISA natifs (`gcc -march=native`)** : `__AVX__`, `__AVX2__`, `__BMI__`, `__BMI2__`, `__F16C__`, `__FMA__`, `__POPCNT__`, `__SSE4_1__`, `__SSE4_2__` *(sans AVX-VNNI, sans AVX-512)*
- **Python / NumPy / BLAS** : Python **3.10.4**, NumPy **2.2.6** (`scipy-openblas` / OpenBLAS 0.3.29, `Haswell`)
- **Stack ML/Sci** : `torch 2.9.1+cpu`, `onnxruntime 1.23.2`, `scipy 1.15.3`, `numba 0.63.1` (`cython` non installé)
- **Commande de compilation XPv4 (0 warning sous `-Werror`)** :
  ```bash
  gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 -Icore benchmarks/bench_xpv4_cpu.c -o bin/bench_xpv4_cpu.exe -lm
  ```

### 5.2 Moteur XPv4 (`bin/bench_xpv4_cpu.exe`) — Exactitude & Latences Live (i7-7660U)

**Suite de Vérification d'Exactitude (19/19 assertions PASS, 0 misses)** :
- `[1A]` Admissibilité des bornes (`N=65,537`, 4,097 chunks) : `viol_IP = 0`, `viol_L2 = 0` → **PASS**
- `[1B]` Top-1/8/16 (`gamma=0` IP & `gamma=1` L2) : **0 misses** (`99.59–99.90%` élagué IP ; `61.83–69.22%` L2) → **PASS**
- `[1C]` Dimension non alignée `D=48` (`d_pad=64`, `N=8,195`, `gamma=1`) : **0 misses** → **PASS**
- `[1D]` `O2` Softmax vs oracle FP64 (`beta=24` & `beta=160`, `dcut=28`, `gamma=0,1`) : `max|dEV| <= 6.11e-7`, `|dlnZ| <= 4.36e-7`, `|dS| <= 1.61e-7`, `rel|dNeff| <= 1.29e-7` (tous $\ll 10^{-5}$) → **PASS**
- `[1E]` Dinkelbach fractionnel vs oracle FP64 : index exact `#35220`, `err = 1.67e-16`, `2 iters` → **PASS**
- `[1F]` Active-Mask (`32/64` & `8/64` dims, `gamma=0,1`) : **0 misses**, `98.78–99.61%` élagué → **PASS**

**Benchmarks Multi-Échelles (64D, 4 threads OpenMP, exécution dédiée ; entre parenthèses : pic turbo court mesuré lors de la build `#15`)** :

| Échelle & Distribution | Opérateur | Exactitude | Élagage (%) | Latence XPv4 (ms) | Baseline Brute (ms) | Speedup Live |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Clustered-64K** (`17.2 MiB`, L3-pages `0.05 MiB`) | Top-8 (IP) | **EXACT** | 99.61 % | `3.29` | `17.29` (SIMD) | **5.25×** |
| | Top-8 (L2) | **EXACT** | 99.61 % | `3.27` *(pic `1.03`)* | `6.84` (SIMD) | **2.09×** *(2.49×)* |
| | `O2` Softmax | `err=2.6e-7` | 75.06 % | `7.47` | `59.74` (FP64) | **7.99×** |
| | Dinkelbach (2 iters) | **EXACT** | 99.61 % | `12.18` *(pic `3.28`)* | `43.59` (FP64) | **3.58×** *(4.44×)* |
| | Active-Mask 32D (L2) | **EXACT** | 99.61 % | `1.71` *(pic `1.00`)* | `4.19` (SIMD) | **2.45×** *(2.91×)* |
| **Clustered-256K** (`68.7 MiB`, L3-pages `0.22 MiB`) | Top-8 (IP) | **EXACT** | 99.90 % | `16.20` *(pic `1.20`)* | `41.63` (SIMD) | **2.57×** *(5.89×)* |
| | Top-8 (L2) | **EXACT** | 99.90 % | `21.52` *(pic `1.01`)* | `27.25` (SIMD) | **1.27×** *(6.33×)* |
| | `O2` Softmax | `err=2.5e-6` | 76.18 % | `28.74` | `171.50` (FP64) | **5.97×** |
| | Dinkelbach (2 iters) | **EXACT** | 99.90 % | `47.21` *(pic `1.87`)* | `148.84` (FP64) | **3.15×** *(19.67×)* |
| | Active-Mask 32D (L2) | **EXACT** | 99.90 % | `17.01` *(pic `1.45`)* | `43.35` (SIMD) | **2.55×** *(8.37×)* |
| **Clustered-1M** (`274.9 MiB`, L3-pages `0.88 MiB`) | Top-8 (IP) | **EXACT** | 99.90 % | `32.72` *(pic `7.76`)* | `136.11` (SIMD) | **4.16×** *(13.24×)* |
| | Top-8 (L2) | **EXACT** | 99.90 % | `45.97` *(pic `5.49`)* | `134.28` (SIMD) | **2.92×** *(14.55×)* |
| | `O2` Softmax | `err=3.0e-8` | 76.09 % | `217.71` *(pic `56.78`)* | `631.66` (FP64) | **2.90×** *(4.32×)* |
| | Dinkelbach (2 iters) | **EXACT** | 99.90 % | `42.77` *(pic `26.70`)* | `384.76` (FP64) | **9.00×** *(7.42×)* |
| | Active-Mask 32D (L2) | **EXACT** | 99.90 % | `17.10` *(pic `4.99`)* | `187.56` (SIMD) | **10.97×** *(12.33×)* |
| **Isotropic-1M** *(limite négative : 0 % élagage)* | Top-8 (L2) / `O2` / Dink. | **EXACT** (`3.4e-7`) | 0.00 %–7.78 % | `59.89` / `471.52` / `222.88` | `129.87` / `833.95` / `462.15` | **1.56×–2.17×** *(sans régression)* |

> *Note thermique U-series (15 W TDP)* : l'i7-7660U présente un fort écart entre rafales turbo courtes (`1–8 ms`, jusqu'à **14.55×** à 1M) et régime soutenu après plusieurs secondes de charge OpenMP continue (`17–46 ms`, **2.9–11.0×**). Dans tous les cas, l'exactitude reste **0-miss** et les métadonnées Super-Pages 1M tiennent dans **0.88 MiB** (< 25 % du cache L3).

### 5.3 Suite Core, Correctifs & INT8 GEMV (`benchmarks/bench_all.ps1`)

| Composant / Benchmark | Statut | Mesure Live Confirmée (i7-7660U) |
| :--- | :--- | :--- |
| **`core/xeno_core.h` Mode 1 (`K <= 16` + guards)** | **PASS** | `K=1,5,16` roundtrip `memcmp==0` ; `K=17/256` retourne `0` sans toucher `out` ; `xeno_dec_m1` protégé contre `K=0/17/255` et `clen` tronqué ; auto-router 256-sym `memcmp==0`. |
| **`xeno_int8_gemv.dll` (`4864×896` Qwen2.5-0.5B, M=1)** | **PASS** | OpenBLAS FP32 `1.739 ms` vs **8b 8-row (`m8b`) `0.800 ms` (2.17×, `cos=0.999946`)** ; **7b 8-row `0.891 ms` (1.95×)** ; bit-exact `4-row == 8-row` ; compilation VNNI (`-mavxvnni`) 0 warning. |
| **`benchmarks/bench_all.ps1` (10/10 benchmarks)** | **10/10 PASS** | Codec race (`lzma-9` 70.34%, `zstd-19` 76.82%) ; SPEAR refit (`K=16` RMSE `1.16e-3`) ; **Fused AVX2 SiLU `0.95 ns/el` (90.75×)** ; Hierarchical OMP (support identique) ; Index compression 1M (`90.29%`, `30.7 MB/s`) ; **XPv4 1M retrieval `1.288 ms` (19.3×, 1/65536 chunks, argmax exact)** ; Manifold robustness (`1.9–2.1×`) ; Rotation privacy (`plain==rotated` exact) ; Batch amortization (`B=8/16`: `0.301 ms/q`, **5.09×**) ; Symreg pursuit (`6/10` exact à bas bruit). |

### 5.4 Phase 2 Live Verified i7-7660U Results (Indépendamment Vérifiés **100 % GREEN**, `-Werror` RC=0)

Tous les livrables Phase 2 ont été recompilés à neuf avec `-O3 -march=native -ffp-contract=off -Wall -Wextra -Werror` (0 warning, `core/xeno_xpv4.h` intact, 0 fichier temporaire résiduel) et exécutés en direct sur l'i7-7660U (`GCC 15.2.0 MinGW`, `Python 3.10.4`) par `@phase2-verifier` :

| Livrable Phase 2 | Fichiers & Tests | Configuration / Échelle | Mesure Live Confirmée (i7-7660U) | Exactitude / Gain |
| :--- | :--- | :--- | :--- | :--- |
| **1. Vocabulary Horizon AVX2 INT8 Certified LM-Head** | `core/xeno_vocab_horizon.h`<br>`benchmarks/bench_vocab_horizon.c`<br>`bin/bench_vocab_horizon.exe` | **Clustered-32K** (`V=32,768 × D=896`, L3-Pages `0.33 MiB`) | Dense `7.650 ms/tok` vs Argmax **`0.650 ms` (11.77×)**, Top-16 **`0.550 ms` (13.91×)**, Top-50 **`0.450 ms` (17.00×)** (`98.44%` skipped), Sample `T=0.7` **`0.800 ms` (9.56×)** (`99.34%` skipped) | **0 misses** (`[1A]`–`[1D]` PASS, Gumbel `0/32` misses) |
| | | **Clustered-152K** (Qwen2.5-0.5B `V=151,936 × D=896`, L3-Pages `1.54 MiB`) | Dense `56.938 ms/tok` vs Argmax **`4.438 ms` (12.83×)**, Top-16 **`7.312 ms` (7.79×)**, Top-50 **`13.375 ms` (4.26×)** (`80.94%` skipped), Sample `T=0.7` **`11.375 ms` (5.01×)** (`74.91%` skipped) | **0 misses** (`0/4` oracle misses ; Flat-32K/152K repli adaptatif `10/10`, `8/8`, **0 misses**) |
| **2. Out-of-Core Super-Page Paged XPv4 (`MapViewOfFile` / `mmap`)** | `core/xeno_xpv4_mmap.h`<br>`benchmarks/bench_xpv4_mmap.c`<br>`bin/bench_xpv4_mmap.exe` | **Mmap-Clustered-1M** (`274.9 MiB` disque) | En-tête RAM **`0.88 MiB` (314× réduction RAM)**, open `1.14 ms`, Top-8 IP warm **`4.155 ms`** (cold `31.748 ms`), Top-8 L2 warm **`3.265 ms`** (cold `29.411 ms`), **`99.95%` Super-Pages non touchées (`2/4096`)** | **11/11 parité bit-exacte PASS** (`max\|dEV\|=0.00e+00`, 0 misses) |
| | | **Mmap-Clustered-2M** (`549.8 MiB` disque) | En-tête RAM **`1.75 MiB` (< 2 MiB, 314×)**, Top-8 L2 warm **`10.455 ms`** (cold `72.733 ms`), Top-8 IP warm `72.288 ms`, **`99.95%` Super-Pages non touchées (`4/8192`)** | **EXACT** (`0` misses) |
| **3. Native C DLL + Python `xeno_py.VectorDB(engine="xpv4")`** | `core/xeno_xpv4_dll.c`, `core/xeno_xpv4.dll`, `xeno_py/xeno_py/{xpv4,__init__,vectordb}.py`, `tests/test_xeno_py_xpv4.py` | **Clustered-64K** (`D=64, k=8`) | In-memory **`4.23 ms/q`** vs `32.54 ms/q` (**7.68×**, `99.61%` pruned) ; Committed **`62.19 ms/q`** vs `523.46 ms/q` (**8.42×**) | **100 % PASS (`[1]`–`[6]`, 0 misses, Dinkelbach `err=0.00e+00`)** |
| | | **Clustered-256K** (`D=64, k=8`) | In-memory **`6.18 ms/q`** vs `200.26 ms/q` (**32.38×**, `99.61%` pruned) ; Committed **`5.65 ms/q`** vs `1764.08 ms/q` (**311.99×** vs décompression + BLAS) | **EXACT** (`0` misses, rétrocompatibilité `VectorDB` vérifiée) |

---

## 6. Intégration `rabdelaal.github.io` & Synergies CPU-Optimales (GROUNDED / OMEGA × XENO-2765 × SPEAR)

Le hub éditorial [`rabdelaal.github.io`](https://rabdelaal.github.io/) (associé aux comptes GitHub `bahira` — 155 dépôts — et `rabdelaal` — 13 dépôts) complète le corpus `bahira.github.io/bahira/` (dont il héberge un miroir exact `/papers/xeno-corpus.html`) par un troisième pilier majeur : le programme **GROUNDED / OMEGA** de certificats entiers exacts, ainsi que la pile **SPEAR / SpearVM** et **VÆKTOR 3.11.0**.

### 6.1 Inventaire Complémentaire (`rabdelaal.github.io` — Hors Miroir XENO)

- **4 Prépublications 2026 — Programme GROUNDED / OMEGA (v0.1/v1.0, non *peer-reviewed*)** :
  - **P1 — *Proof Elasticity*** ([PDF](https://rabdelaal.github.io/papers/proof-elasticity.pdf), 10p · Code : [`bahira/proof-elasticity`](https://github.com/bahira/proof-elasticity), Apache-2.0) : Marges entières exactes $L_{aj}(S) \ge \tau_{aj}$ sur boîte entière $x \in \prod_i [l_i, u_i]$, résistance à $t$ effacements (Thm 2), NP-complétude de la certification minimale (Prop 1), acquisition adaptative & réparation paresseuse (*Lazy Repair*, Alg 1 : **10.31–23.42×** moins de lectures sur flux).
  - **P2 — *Certified Stochastic Inference in Bounded Neural Ensembles*** ([PDF](https://rabdelaal.github.io/papers/certified-stochastic-inference.pdf), 5p · Code : [`bahira/omega-inference`](https://github.com/bahira/omega-inference), Apache-2.0) : Certificat de masse résiduelle $s_a + \nu_a - s_j - \nu_j > 2Rr$ (Thm 1, loi softmax exacte *pathwise* sous bruit Gumbel partagé), probabilité de certification analytique $P(S)$ (Thm 2), certificats entiers exacts Top-$k$, Top-$p$ rationnel $F(S) \ge 0$ et Inverse-CDF ; **1.54–3.46×** (pic **4.20×**) en C mono-cœur natif, 0 désaccord sur 652k vérifications.
  - **P3 — *Vocabulary Horizon: Envelope-Based Exact Categorical Sampling*** ([PDF](https://rabdelaal.github.io/papers/vocabulary-horizon.pdf), 6p · Code : `bahira/omega-inference` `benchmarks/learned_head.{c,py}`) : Échantillonnage par rejet exact à enveloppes entières réutilisables $0 \le L_i \le w_i(x) \le U_i$ + *squeeze-accept* (0 produit scalaire si $J < L_I$) + repli dense exact après $m$ propositions ; jusqu'à **196×** amorti sur 128k synthétique et **1.51–1.53×** vs C dense / **1.32–1.68×** vs NumPy/PyTorch BLAS sur têtes apprises réelles (72–80 % de produits scalaires évités).
  - **P4 — *Learning to Prove: Certificate-Aware Neural Training*** ([PDF](https://rabdelaal.github.io/papers/learning-to-prove.pdf), 5p · scripts internes V8) : Certificats entiers IBP sur réseaux ReLU entraînés avec perte hybride CE + marge IBP + effacement de préfixe ; divise les lectures sur Digits de `58.60 → 22.42` et porte la survie à 8 effacements de `8.06 % → 36.04 %`.
- **4 Rapports d'Ingénierie & Artefacts Reproductibles (SHA-256)** :
  - **E1 — *VÆKTOR 3.11.0*** ([PDF](https://rabdelaal.github.io/papers/vaektor-3.11.0-report.pdf), 2p, FR) : $SE(3)$ Exp/Log Float64 C99/WASM/JS, 16,384 poses vérifiées (dérive max $2.57\times 10^{-15}$ Exp, $3.94\times 10^{-13}$ Log, branche $\theta=\pi$ déterministe, 78–207 ns).
  - **E2 — *SuperSPEAR Case Study*** ([PDF](https://rabdelaal.github.io/papers/superspear-case-study.pdf), 2p) : Régression symbolique évolutionnaire avec export parité-audité JS/Rust/WASM/MISRA-C/MCP (42/90 résolutions exactes).
  - **E3 — *OMEGA V11 Artifact*** ([ZIP](https://rabdelaal.github.io/papers/artifacts/omega-v11-artifact.zip), 44 fichiers SHA-256 : `vocab.c`, `vocab_audit.c`, `proof_wasm.c`/`proof.wasm`, checkpoints V10).
  - **E4 — *OMEGA V12 Artifact*** ([ZIP](https://rabdelaal.github.io/papers/artifacts/omega-v12-artifact.zip), 32 fichiers SHA-256 : raffinement conjoint expert+vocab `joint.{py,c}`, enveloppes temporelles Hölder `temporal.py`, distillation *envelope-aware* `learn.py`).
- **Systèmes Publiés** : [`SuperSPEAR`](https://github.com/bahira/superspear) (MIT, npm `spear-kernels`), [`SpearVM`](https://github.com/bahira/SpearVM) (MIT, PyPI `spur-math` — GELU/erf/tanh AVX2/FMA, GEMM tuilé, FFN fusionné, JIT x64), [`SPEAR Unified`](https://github.com/bahira/spear-unified) (harness Discover→Validate→Benchmark + registre SHA-256), [`Browser Bot MCP`](https://github.com/bahira/browser-bot-mcp).
- **Archive Préliminaire en Quarantaine (NE PAS CITER / NE PAS CONSTRUIRE DESSUS)** : Les 9 brouillons HTML 2025–2026 (`[1]`–`[9]` : `ssr-architecture`, `ssr-omega`, `vtrn`, `is-vtrn`, `sdrc`, `sys-fused`, `gepard`, `cognitive-resonance`, `spear`) ainsi que 6 fichiers `.md` placés en quarantaine (`docs/full-md-quarantine.md`) sont explicitement marqués non audités ; toute intégration s'appuie exclusivement sur les bases auditées **XENO/XPv4**, **GROUNDED/OMEGA** (`P1`–`P4`, `V11`/`V12`), **SPEAR/SpearVM** et **VÆKTOR**.

### 6.2 Cinq Axes de Synergie CPU-Optimaux sur i7-7660U (Sans GPU)

| Axe de Synergie | Modules & Papiers Connectés | Pourquoi c'est Gagnant sur i7-7660U (2C/4T) | Action Concrète d'Intégration |
| :--- | :--- | :--- | :--- |
| **1. Échantillonnage Exact de Tête LM (`Vocabulary Horizon` × `xeno_int8_gemv` / `XPv4`)** | P3 + V11/V12 (`vocab.c`, `learned_head.c`) × `benchmarks/xeno_int8_gemv.c` & `core/xeno_xpv4.h` | En décodage batch-1 CPU, la projection LM-head (`D×V`, ex. Qwen2.5 `896×151,936` = 136M poids) est 100 % *DRAM-bound*. Le rejet par enveloppes + cache de scores évite **70–80 %+** des produits scalaires en n'évaluant que les lignes proposées en INT8 AVX2 (`vpmaddubsw+vpmaddwd`). | Exécuter `EXTERNAL_MODEL_PROTOCOL.md` sur **Qwen2.5-0.5B** (`real-kv-validation/`) : construire des enveloppes $[L_i, U_i]$ bornées par boule XPv4 sur les lignes INT8 de la LM-head + sélecteur adaptatif (enveloppe vs rejet uniforme vs repli dense). |
| **2. MoE Certifié à Arrêt Précoce (`Certified Stochastic Inference` × Shards `v7e`)** | P2 + V12 (`joint.c`) × `qwen4_xnt.py` & `ZeroCopy-MoE` | Le streaming d'experts MoE depuis la RAM ou le SSD sur 2C/4T est limité par la bande passante. L'arrêt sur masse résiduelle ($2Rr$) et les certificats Top-$k$/Top-$p$ évitent de charger/décompresser les experts de queue dès que la marge est certifiée. | Porter `expert_argmax` et `support_cert` (`omega-inference`) en C99/AVX2 sur des têtes d'experts quantifiées et mesurer les octets RAM/SSD économisés en sautant des blocs `v7e` (66.6 %). |
| **3. Unification Attention/Softmax Exacte (`XPv4` × Certificats Entiers `OMEGA`)** | `core/xeno_xpv4.h` (`UB_aabb ∩ UB_ball,L2`, `O2`, Dinkelbach) × `omega-inference` (`cdf_cert`, `support_cert`) | XPv4 et OMEGA partagent le même socle : bornes entières/boîtes-boules arrondies vers l'extérieur et discipline `-ffp-contract=off`, 100 % natifs sur Kaby Lake. | Fusionner `core/xeno_xpv4.h` avec le vérificateur rationnel Top-$p$ (`F(S)`) et Inverse-CDF d'OMEGA pour obtenir un **échantillonneur d'attention/RAG certifié exact 100 % CPU**, audité en précision arbitraire. |
| **4. Noyaux Transcendants AVX2 (`SpearVM` / `SuperSPEAR` × `benchmarks/` SPEAR)** | `bahira/SpearVM` & `superspear` × `benchmarks/bench_all.ps1` (SiLU AVX2 90.75×) | Les polynômes AVX2+FMA de `SpearVM` (GELU/erf/tanh, err ~2e-5) et les exports C99/MISRA-C de `SuperSPEAR` tournent nativement sur AVX2+FMA3. | Croiser les benchmarks `SpearVM` GELU/SiLU avec les noyaux SPEAR de `XENO-2765` sur i7-7660U et imposer le registre SHA-256 + garde ULP/erreur max de `spear-unified`. |
| **5. Réparation Paresseuse Hors-Cœur (`Proof Elasticity` × `osfs/win/xeno_lazy.c` / MCP)** | P1 (`bahira/proof-elasticity`, Alg 1) × `osfs/win/xeno_lazy.c` / `MapViewOfFile` | P1 gagne **10–23×** dès que la lecture de features traverse une frontière I/O coûteuse (disque, pages `mmap`, appels d'outils MCP). | Appliquer l'Algorithme 1 (invalidation paresseuse + réparation de marge entière) en C99 sur les pages `xeno_lazy.c` / `MapViewOfFile` ou caches d'outils MCP — jamais sur des tenseurs résidents L1/L2. |

**Frontières Négatives Documentées à Respecter (À NE PAS Déployer)** :
- **Ne pas** exécuter les certificats Python P1/P4 sur l'inférence dense résidente en RAM (~1,900× plus lent que BLAS) ; réserver le vérificateur C99 aux chemins I/O / hors-cœur / MCP.
- **Ne pas** utiliser les enveloppes temporelles V12 sur des états cachés récurrents/autorégressifs (dérive de boîte forçant $\ge 98\,\%$ de reconstructions sur GRU réels).
- **Ne pas** pénaliser directement $\mathbb{E}[N]$ à l'entraînement MoE (dégrade la PPL `15.30 → 22.57` vs entropie équilibrée `15.98`) ni activer le décodage spéculatif mono-token sur experts (`4.70 + 5.43 > 7.99`).
- **Ne pas** imposer d'enveloppe non-uniforme en régime dispersé (où le rejet uniforme bat l'enveloppe : `0.178 µs` vs `0.488 µs`) — conserver le sélecteur adaptatif.

### 6.3 Commandes de Vérification CPU Locales Prêtes à Exécuter (0 GPU, GCC 15.2 / Python 3.10)

```powershell
# 1. bahira/omega-inference : suite de tests entiers exacts + benchmark C learned_head
python -m unittest discover -s tests -v
gcc -O3 -march=native -ffp-contract=off benchmarks/learned_head.c -o learned_head.exe -lm
.\learned_head.exe

# 2. Artefacts OMEGA V11 / V12 (omega-v11-artifact.zip / omega-v12-artifact.zip)
gcc -O3 -march=native -ffp-contract=off vocab.c -o vocab.exe -lm
gcc -O3 -march=native -ffp-contract=off vocab_audit.c -o vocab_audit.exe -lm
python audit.py

# 3. bahira/proof-elasticity : 43 740 vérifications en précision arbitraire (instantané sur CPU)
python omega_v6/audit.py

# 4. bahira/SpearVM : compilation et benchmark des polynômes AVX2+FMA (GELU/erf/tanh)
make && make test
```

---

## Références & Sources Primaires
- Page des publications XENO/XPv4 (36 papiers + 1 modèle) : [`https://bahira.github.io/bahira/`](https://bahira.github.io/bahira/)
- Hub & Programme GROUNDED / OMEGA / SPEAR / VÆKTOR : [`https://rabdelaal.github.io/`](https://rabdelaal.github.io/)
- Prépublications GROUNDED / OMEGA : [P1 Proof Elasticity](https://rabdelaal.github.io/papers/proof-elasticity.pdf) · [P2 Certified Stochastic Inference](https://rabdelaal.github.io/papers/certified-stochastic-inference.pdf) · [P3 Vocabulary Horizon](https://rabdelaal.github.io/papers/vocabulary-horizon.pdf) · [P4 Learning to Prove](https://rabdelaal.github.io/papers/learning-to-prove.pdf)
- Artefacts & Rapports : [VÆKTOR 3.11.0](https://rabdelaal.github.io/papers/vaektor-3.11.0-report.pdf) · [SuperSPEAR Case Study](https://rabdelaal.github.io/papers/superspear-case-study.pdf) · [OMEGA V11 ZIP](https://rabdelaal.github.io/papers/artifacts/omega-v11-artifact.zip) · [OMEGA V12 ZIP](https://rabdelaal.github.io/papers/artifacts/omega-v12-artifact.zip)
- Roadmap de soumission 2026–2027 : [`https://bahira.github.io/bahira/papers/submission-roadmap.pdf`](https://bahira.github.io/bahira/papers/submission-roadmap.pdf)
- Papier Flagship #1 (XENO) : [`https://bahira.github.io/bahira/papers/XENOTRUEPAPER.pdf`](https://bahira.github.io/bahira/papers/XENOTRUEPAPER.pdf)
- Papier Flagship #2 (XPv4 / Factorized Evaluation) : [`https://bahira.github.io/bahira/papers/XPv4.pdf`](https://bahira.github.io/bahira/papers/XPv4.pdf)
- Papier Flagship #3 (Schrödinger-Flow) : [`https://bahira.github.io/bahira/papers/XENO-SCHR%C3%96DINGER-FLOW.pdf`](https://bahira.github.io/bahira/papers/XENO-SCHR%C3%96DINGER-FLOW.pdf)
- Papier Flagship #4 (XENO-MPPI) : [`https://bahira.github.io/bahira/papers/XENO-MPPI.pdf`](https://bahira.github.io/bahira/papers/XENO-MPPI.pdf)
- Papier Flagship #5 (Acoustic Surgery) : [`https://bahira.github.io/bahira/papers/XENO-ACOUSTIC-SURGERY.pdf`](https://bahira.github.io/bahira/papers/XENO-ACOUSTIC-SURGERY.pdf)
- Papier Flagship #6 (Heston-Cov) : [`https://bahira.github.io/bahira/papers/XENO-HESTON-COV.pdf`](https://bahira.github.io/bahira/papers/XENO-HESTON-COV.pdf)
- Papier Flagship #7 (DP-Oracle) : [`https://bahira.github.io/bahira/papers/XENO-DP-ORACLE.pdf`](https://bahira.github.io/bahira/papers/XENO-DP-ORACLE.pdf)
- Paquet PyPI (`xenocodec` v0.4.0) : [`https://pypi.org/project/xenocodec/`](https://pypi.org/project/xenocodec/)
- Modèle compressé BF16 (Apache-2.0) : [`https://huggingface.co/ichibanm/Qwen4-35B-A3B-XENO`](https://huggingface.co/ichibanm/Qwen4-35B-A3B-XENO)
- Dépôts GitHub (`bahira`) : [`https://github.com/bahira`](https://github.com/bahira)
