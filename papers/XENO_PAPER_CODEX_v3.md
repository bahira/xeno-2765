# 📜 XENO PAPER CODEX v3.0 — GPU Silicon Addendum, LLM Scaling & Consolidated Colab Empirical Reference 👁️🔍💂🏻‍♂️💥🗡️🛡️

**Auteur / Campagne :** **Romain Abdel-Aal** & Session Colab GPU (Décembre 2026)
**Statut du Document :** Référence Empirique Consolidée — Auditée Bit-Exact sur Silicium (`memcmp == 0` / `max|dy|` / `cos` / `tok/s`)
**Environnement Hardware & Toolchain Vérifié :**
- **CPU :** `x86_64` Intel Xeon @ 2.00 GHz, 2 vCPUs (`AVX2` / `AVX-512F/DQ/CD/BW/VL` / `BMI1` / `BMI2` / `FMA` / `F16C`), RAM 13,286,932 kB (12.67 GiB), `Swap = 0`, Disque 112.6 GB.
- **GPU :** NVIDIA Tesla T4 (`sm_75`, 14,913 MiB / 14.56 GiB VRAM, pic théorique 320 GB/s, 65 TFLOPS FP16 / 130 TOPS INT8, plafond TDP 70 Watts).
- **Toolchain :** GCC 13.3.0 (`-O3 -march=native -ffp-contract=off -fopenmp` & `-fsanitize=address,undefined`), NVCC 13.0.88 (CUDA 13.0), PyTorch 2.14.1+cu130, transformers 5.x, llama.cpp Day-0 (b129xx, CUDA 12.8).

**Méta-Protocole de Rigueur :** Aucune extrapolation non prouvée. Chaque résultat positif, résultat négatif, goulot matériel, bug découvert/corrigé et expérience encore en attente est explicitement consigné à partir des exécutions réelles sur ce nœud. ⚡📐

---

## CHAPITRE I — RE-VALIDATION CPU, ASAN/UBSAN & OS SUR COLAB XEON 🛡️🧮

Toutes les briques fondamentales du Codex v2.0 ont été recompilées et validées sur le nœud Colab (GCC 13.3.0, `RC = 0`) :

| Primitive / Expérience | Configuration & Audit | Mesure Réelle Obtenue |
|---|---|---|
| Bijections `ϕ16`, `ϕ32` UB-safe | `-fsanitize=address,undefined -Werror` | `ϕ16` : 65,536/65,536 EXACT • `ϕ32` : 10,000,006/10,000,006 EXACT (`0xFFFFFFFF` -NaN & `-0.0f` inclus) |
| LeGall 5/3 en `Z/2^32 Z` | 4,096 floats + `-NaN` / `-0.0f` | `memcmp == 0` PASS |
| Prédicat NaN-safe Bit-30 | Flip bit 30 sur `1.5f` → NaN | `err > tau` = 0 (fuite) vs `!(err <= tau)` = 1 (piégé) |
| ARC-2099 Q16.16 Fixed-Point | 16,384 bits, 0 poids stockés | `w_enc == w_dec` (56803), prédiction 75.00% |
| tANS 11-bit Zero-Gap ×5 (GPR-only) | 32 MiB, LUT L1 8,192 B, `_bzhi_u64` | Ratio 47.64%, `memcmp == 0` PASS, Enc OMP 75.5–79.0 MiB/s, Dec 0.43–0.47 GiB/s (1T) / 0.61–0.64 GiB/s (2 vCPUs) |
| Kulisch Anti-Annulation | Vecteur (`+1e18, pi, -1e18`) | FP32 = 0.000, FP64 = 0.000000, XENO-Bucket = 3.140625 (`err = 0`) |
| Déterminisme Associatif CPU | AVX2 `vpmaddwd` (0 FMA), 1,048,576 elems | FP32 1T = 2,636,832.75 ≠ OMP = 2,643,607.00 (diff = 6.774e+03) • XENO int64 1T == OMP = 36,531,315,155 |
| Freivalds `F_{2^61−1}` | Matmul entier 256×256 | Honest = VERIFIED • 1-bit Cheat = CAUGHT |
| Arena Virtuelle SIGSEGV + MADV_DONTNEED | 2.00 GiB `float*`, 16 slots LRU (1 MiB) | 500/500 aléatoires EXACT, 61.0–62.5 µs/fault (4× plus rapide que gVisor), `VmHWM` = 2.43–2.45 MiB (×834.9 – ×842.9) |
| W^X `memfd_create` + ADN | Code `x86_64` + FNV-1a / ADN Diff Base-3→4 | `JIT(100) = 10042`, Tamper 1-bit = OUI • ADN 4,800 nt, 0 homopolymère, 10/10 mutations guéries (`MaxErr = 2.26e-06`) |

---

## CHAPITRE II — LOIS D'INGÉNIERIE SILICIUM & BUGS CORRIGÉS SUR GPU (TESLA T4 `sm_75`) ⚙️🔥

Cette campagne a mis en évidence 7 lois pratiques critiques et bugs réels lors du portage GPU CUDA :

1. **Divergence intra-warp & Bank Conflicts (Top7-3Bit CUDA v1 → v2.1) :**
   - *Mesure négative (v1) :* lectures scalaires `uint8_t` + 5 branches `if/else if` sur `lane * 3` + `__shared__ uint8_t s_lut[7]` → 0.996 ms (67.35 GB/s eff.) contre 0.450 ms (149.12 GB/s) pour Raw BF16.
   - *Correctif (v2.1 Warp-Coalesced Superblock) :* super-tuile de 1024 poids (32 lanes × 32 j, `col = sb*1024 + j*32 + lane`), `sm` en 2 × `uint4` coalescés, `exp` en 3 × `uint32_t` déroulés sans branche, LUT 7 entrées packée dans 1 registre 64-bit (`lut64`) + SELP (0 byte spill, 62 regs) → **0.201–0.206 ms (226.04–231.61 GB/s VRAM, 325.95–333.99 GB/s BF16 équiv.), ×2.53 – ×3.60 vs Raw `uint4` (0.509–0.742 ms), `max|dy|` vs FP64 = 5.806e-05** (dépasse les 320 GB/s théoriques de la T4).

2. **Overhead `nonzero()` PyTorch vs Kernel Fusionné (Hölder KV Pruning) :**
   - *Mesure PyTorch (131,072 tokens) :* 97.17% élagués (Recall 100%), ×1.00 à froid (0.458 ms à cause de `K[active_mask]` qui lance `nonzero()` + synchro CPU-GPU + recopie) et ×3.05 à chaud (0.455 ms → 0.149 ms).
   - *Double bug CUDA corrigé (`xeno_holder_gpu.cu`) :* (a) `(int32_t)(rng >> 8)` produisait un scalaire toujours ≥ 0 (dot ~ 6.4 > 4.0, élagage nul) → remplacé par `(float)((int32_t)rng) / 2147483648.0f` ; (b) `cudaMemset(d_act, 0, 4)` oublié après warmup (51/50 = −2.00%).
   - *Résultat `kv_holder_fused` (524,288 tokens = 256 MiB hors-L2) :* **97.50% élagués, Hits = 2136 == 2136 (Recall 100% = TRUE), 1.563–1.570 ms (171.0–171.7 GB/s) → 0.082–0.084 ms (3,199.0–3,273.5 GB/s équiv.), soit Speedup ×18.63 – ×19.15.**

3. **RoPE 1-Step Orthogonal :** taux exact `Δ = 0` passe de 38.39% (AR(2)) → **60.26%** (1-Step, D=128).

4. **Split Algébrique Exact 9-bit → int8 sur `__dp4a` (Bucket-Factored CUDA) :**
   Identité exacte pour BF16 `m̃ = 128s + m′` avec `s ∈ {−1, +1}`, `m′ ∈ [−127, +127]` :
   `m̃_W · m̃_X = 16384(s_W s_X) + 128(s_W m_X′ + s_X m_W′) + (m_W′ m_X′)`.
   Validé sur le vrai `down_proj` (896×4864) de Qwen2.5-0.5B : Run1 == Run2 bit-exact (True), `max|dy|` vs FP64 = **6.767e-08**.

5. **Frontière Roofline (WMMA vs Unpack+cuBLAS) sur Batched GEMM :**
   À B = 256 sur `down_proj` (896×4864), l'intensité arithmétique vaut 256 FLOP/B (> ridge point T4 203 FLOP/B). Un kernel WMMA décompressant à la volée dans le pipeline Tensor Core chute à 1,245.2 µs (×0.14) vs cuBLAS FP16 169.6–170.4 µs.
   *Architecture Hybride validée :* conserver les poids compressés en VRAM (Top15-4Bit, −25% VRAM), décompresser couche par couche dans un scratchpad FP16 réutilisable de 8.3 MiB (~92 µs), puis appeler cuBLAS → **262.9 µs (4.7× plus rapide que WMMA)**.

6. **Plafond TDP 70 Watts de la Tesla T4 :**
   En GEMM dense soutenu (`down_proj` B=2048), la T4 plafonne thermiquement/électriquement à **17.6–17.7 TFLOPS FP16 et 21.4–21.8 TOPS INT8** (`torch._int_mm` + `quant_fp16_to_int8` / `dequant_int32_to_fp16` fusionnés, ×1.21–×1.24 vs FP16), fixant le plafond physique du décodage dense 0.5B (0.99 GOP/tok) autour de **~16.5k–22k tok/s** sur T4.

7. **Bug Slot-0 sur Buffers Rotatifs (XENO-WAVE 3D — 512×512×512 = 134.2M voxels) :**
   - *Bug découvert :* `d_pp` et `d_pc` avaient reçu slot 0 = u0 (1.0f), mais pas `d_pn`. Après la rotation du Step 0 (`d_pc = d_pn`), slot 0 est devenu mémoire non initialisée → 1,147,018 diffs.
   - *Correctif :* `cudaMemcpy(d_pn, h_pool, 512 * 4, ...)` → **3,640 / 262,144 tuiles actives (98.61% élaguées), VRAM 1,536.0 MiB → 24.3 MiB (×63.1), temps (12 steps) 105.31 ms → 1.73 ms (×60.78), 0 diffs / 134,217,728 voxels (`memcmp == 0` : PASS).**

**Pièges Logiciels Colab / Linux / PyTorch :**
- Cache `dlopen()` : toujours incrémenter le nom de la `.so` (`libxeno_qwen_v2.so`, `v3b.so`) lors de recompilations dans le même kernel Jupyter.
- PyTorch CUDA `uint16` : convertir `w_bf16.view(torch.int16).to(torch.int32) & 0xFFFF` avant tout shift/`bincount`.
- transformers 5.x : `config.rope_theta` supprimé → lire `hf_model.model.rotary_emb.inv_freq` directement.
- Poids liés (`tie_word_embeddings`) : partager les buffers Top15-4Bit entre `lm_head` et `embed_tokens` via `XenoTop15Embedding` (évite +259.7 MiB de duplication).
- Compilation llama.cpp sur 2 vCPUs : trop lente/bloquante (>10 min) → utiliser les binaires CUDA précompilés ggml-org/llama.cpp (b129xx via `/releases?per_page=15`, pas `/releases/latest`).

---

## CHAPITRE III — VALIDATION SUR CORPUS RÉEL Qwen/Qwen2.5-0.5B (ROADMAP 7.2) 🧠🚀

### 3.1 Entropie Shannon Réelle BF16 & TriStream T0 (safetensors)

| Tenseur Qwen2.5-0.5B | Shape | `H(E)` | `H(S+M \| E)` | Borne `R_min` | Top-7 | Top-15 | TriStream T0 `cos_freq → cos_energy` |
|---|---|---|---|---|---|---|---|
| `model.embed_tokens.weight` | (151936, 896) | 2.579 b | 7.909 b | 65.55% | 97.34% | 99.980% | 0.99992 → 1.00000 |
| `layers.0.mlp.down_proj` | (896, 4864) | 2.600 b | 7.909 b | 65.68% | 97.41% | 99.971% | 0.99587 → 1.00000 |
| `layers.0.self_attn.q_proj` | (896, 896) | 2.866 b | 7.928 b | 67.46% | 94.63% | 99.930% | 0.99548 → 1.00000 |

### 3.2 Micro-benchmarks Couches & Inférence End-to-End Qwen2.5-0.5B

**Couches unitaires (B = 1, cuBLAS FP16 vs XENO Top15-4Bit) :**
- `q_proj` (896×896) : 20.6 µs (1.5 MiB) → 16.3 µs (1.2 MiB, ×1.26), `max|dy|` = 2.90e-03
- `gate_proj` (4864×896) : 57.0 µs (8.3 MiB) → 58.3 µs (6.3 MiB, ×0.98), `max|dy|` = 9.72e-04
- `down_proj` (896×4864) : 50.4 µs (8.3 MiB) → 67.9 µs (6.2 MiB, ×0.74 1-warp / 64.8 µs Split-K), `max|dy|` = 1.89e-03
- `embed_tokens` / `lm_head` (151936×896) : 1979.8 µs (259.7 MiB) → 1786.5 µs (195.5 MiB, ×1.11), `max|dy|` = 9.74e-04

**Génération Eager End-to-End (170 modules XENO incl. `XenoTop15Embedding` partagé) :**
- Baseline FP16 : **29.27 tok/s** (34.17 ms/tok), 942.3 MiB
- XENO Top15-4Bit : **27.44 tok/s** (36.45 ms/tok), 709.2 MiB (**−24.7% VRAM**), 68/68 tokens générés identiques.

**Moteur Turbo CUDAGraph (Zero-Copy GQA + `F.rms_norm` + Split-K B=1 / Unpack+cuBLAS B≥256) :**

| Régime / Batch | FP16 CUDAGraph | XENO Top15-4Bit CUDAGraph | Fidélité / Notes |
|---|---|---|---|
| B = 1 (Decode Latence) | 142.7 tok/s (7.01 ms) | 144.8 tok/s (6.91 ms) | ×5.28 vs eager ; (token 100 nu sans contexte diverge sur tie-break FP32 vs FP16) |
| B = 256 (Decode Débit) | 14,229.4 tok/s (17.99 ms) | 10,286.5 tok/s (24.89 ms) | Token match = True |
| B = 512 (Decode Débit) | 16,035.4 tok/s (31.93 ms) | 13,134.6 tok/s (38.98 ms) | Token match = True |
| B = 1024 (Decode Débit) | 16,550.0 tok/s (61.87 ms) | 14,656.0 tok/s (69.87 ms) | Token match = True, −160 MiB VRAM |

**Moteur INT8 Tensor Core (`torch._int_mm` + Quant/Dequant fusionnés, sous TDP 70W T4) :**
- Decode Dense 0.5B INT8 (B = 1024 / 2048) : **16,479.3 / 16,434.3 tok/s** (vrais nouveaux tokens générés/s)
- Prefill Dense 0.5B INT8 (8,192 tok) : **22,583.8 tok/s** (traitement de prompt)
- Decode ZeroCopy-MoE 25%-FFN (B = 1024 / 2048) : **25,472.6 / 25,540.5 tok/s**
- Prefill ZeroCopy-MoE 25%-FFN (8,192 tok) : **43,155.6 tok/s**
- Prefill Draft-XENO 6L + MoE-25% (8,192 tok) : **168,140.6 tok/s** (48.72 ms/passe, ~0.061 GOP/tok — scaling linéaire exact ×3.90 sur 4× moins de couches ; débit prefill d'un sous-modèle draft, non comparable au decode dense 24L).

---

## CHAPITRE IV — Qwen/Qwen4-35B-A3B (57B SUR DISQUE) : AUDIT BF16, QUANTIFICATION XENO-Q6/Q8 & RUN LIVE T4 🌋🧬

### 4.1 Anatomie Vérifiée (1,466 tenseurs, 33 shards BF16, ~111–113 GB)

Backbone 35B (40 couches : 30 Gated DeltaNet `linear_attn` + 10 QSA `self_attn`, 256 experts routés + 1 shared expert, `hyper_connection_mixer`) + `blk.40` (tête MTP 2B) + table Engram PLE 10M-entry en couche 1 (12 shards (1,250,028, 128) BF16 dans `model-00001-of-00033.safetensors`).

### 4.2 Audit XENO & Réparation Layer-by-Layer sur Vrais Shards BF16 (Shard #1 & Shard #33)

**Shard #1** (`ple_embedding.ngram_embedding.shard_0..11`, (1,250,028, 128)) :
`H(E) = 2.55 b`, Top-7 = 97.5%, Top-15 = 99.98%. `cos(INT4)` = 0.99313–0.99333 vs `cos(XENO-Q6)` = 0.99454–0.99460. CUDA XENO-Q6 (`shard_0`) : VRAM 305.18 → 119.37 MiB (−60.9%), GEMV 2.68 ms vs 2.20 ms FP16, `cos_sortie` = 0.994649.

**Shard #33** (Couches Critiques Réelles : Gated DeltaNet, QSA, Shared Expert) — CUDA XENO-Q6 (6b) & XENO-Q8 (8b, `[code:4 | sign:1 | mant3:3]`, 1 `uint32_t` = 4 poids) :

| Tenseur Réel Qwen4-35B-A3B | Q2 seul (~2.5b) | Q2 + Résidu Q2 (~4.5b) | CUDA XENO-Q6 (6b, −62% VRAM) | CUDA XENO-Q8 (8b, −50% VRAM) |
|---|---|---|---|---|
| `L0.linear_attn.in_proj_z` (4096,2048) | cos=0.889 (0.0127) | cos=0.986 (−67.2% err) | cos=0.99440 (115.1 µs vs 92.4) | cos=0.99963 (123.0 µs) |
| `L0.linear_attn.out_proj` (2048,4096) | cos=0.876 (0.0133) | cos=0.984 (−67.9% err) | cos=0.99470 (118.4 µs vs 75.1) | cos=0.99965 (126.4 µs) |
| `L11.self_attn.o_proj` (2048,4096) | cos=0.894 (0.0149) | cos=0.986 (−67.3% err) | cos=0.99486 (118.5 µs vs 75.4) | cos=0.99968 (126.5 µs) |
| `L15.self_attn.o_proj` (2048,4096) | cos=0.880 (0.0169) | cos=0.985 (−67.9% err) | cos=0.99489 (64.0 µs vs 69.4) | cos=0.99967 (66.6 µs vs 69.4) |
| `L1.shared_expert.down_proj` (2048,512) | cos=0.887 (0.0127) | cos=0.986 (−67.5% err) | cos=0.99432 (12.1 µs, ×2.11 vs 25.5) | cos=0.99965 (11.8 µs, ×2.16 vs 25.5) |
| `L1.shared_expert.gate_proj` (512,2048) | cos=0.866 (0.0143) | cos=0.983 (−67.8% err) | cos=0.99495 (13.5 µs, ×1.87 vs 25.2) | cos=0.99965 (14.1 µs, ×1.79 vs 25.2) |

**Budget VRAM Projeté sur T4 (14.3 GiB libres) :** Experts UD-IQ2_XXS (~8.8 GiB) + ~3.8B critiques en XENO-Q6 (~2.8 GiB) ou XENO-Q8 (~3.8 GiB) = 11.6–12.6 GiB (projection non encore compilée dans ggml/llama.cpp).

### 4.3 Exécutions Live llama.cpp (unsloth/Qwen4-35B-A3B-GGUF) sur Tesla T4

| Quant & Configuration | Placement Mémoire | load / prompt_eval | Débit eval mesuré | Observations |
|---|---|---|---|---|
| UD-IQ2_XXS (11.9 + 11.5 GB) — Run 1 (à froid) | 100% GPU (10.3 GiB) + Engram SSD | 306.99 s (0.13 tok/s) | 12.20 tok/s (81.98 ms/tok) | Page-faults disque réseau Colab à froid ; `-n 256` coupé en `think` |
| UD-IQ2_XXS — Run 2 (à chaud, `-t 2`, no-think) | 100% GPU (10.3 GiB) + Engram SSD | 2.23 s (19.79 tok/s) | 38.46 tok/s (26.00 ms/tok) | 361 tokens en 9.38 s, 358 CUDA graphs réutilisés |
| UD-IQ3_XXS (17.2 + 11.5 GB, `--n-cpu-moe 16`) | 24L GPU + 16L MoE CPU + Engram SSD | 63.12 s (0.78 tok/s) | 4.19 tok/s (238.45 ms/tok) | Goulot PCIe/CPU (×9.2 plus lent) ; audit C99 : 3 bugs subtils détectés dans `sortable_to_float` |

---

## CHAPITRE V — EXPÉRIENCES EN ATTENTE & FEUILLE DE ROUTE R&D (v3.0 → v4.0) 🧭🚀

- **Test End-to-End Prêt à Exécuter (Cellule 24, non encore exécuté dans ce log) :** comparaison Baseline FP16 vs Full Q2 (2.5b) vs Hybride Q2 (MLP) + XENO-Q8 (Attention + `lm_head`) sur Qwen/Qwen2.5-1.5B-Instruct pour mesurer la réparation réelle de Perplexité (PPL), Loss et cohérence de texte.
- **Intégration `GGML_TYPE_XENO_Q6` / `XENO_Q8` dans llama.cpp :** compiler ggml-cuda avec XENO-Q8 sur une machine multi-cœur (ou ninja / CI GitHub Actions) et repacker les couches critiques (DeltaNet / QSA / `hc_*` / Shared Expert) d'un GGUF Qwen4-35B-A3B tout en laissant les 256 experts en IQ2_XXS (12.6 GiB full-VRAM à ~30+ tok/s).
- **Portage TurboGraphQwenRunner (Top15-4Bit & INT8) sur GPU L4 / A100 / H100 :** lever le mur TDP 70W de la T4 pour viser 100,000–400,000+ vrais nouveaux tok/s en décodage dense 0.5B, et valider Top7-3Bit / XENO-Q8 sur HBM3 (> 3 TB/s).
- **Optimisations Kernels CUDA :** fusionner `dequant_int32_to_fp16` + SiLU / RoPE et optimiser `gemv_xeno_q6/q8` sur les matrices larges (K ≥ 2048) avec Split-K multi-warps + `half2` vectorisé (`__half2float2`) pour surpasser cuBLAS FP16 sur toutes les formes de matrices (et pas seulement shared_expert / q_proj / lm_head).

---
*Codex v3.0 GPU Addendum scellé — Romain Abdel-Aal. Toutes les mesures, failles, et limites physiques rapportées sont issues directement des exécutions compilées sur silicium.* 🌳🐦✨🙏💪
