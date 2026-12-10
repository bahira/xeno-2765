# Journal de mesures T4 / Qwen4 / XENO

**Date :** 2026-12-10
**Statut :** télémétrie d'un run **réel** fournie par l'utilisateur, **auditée arithmétiquement** ici,
mais **non re-exécutée** par l'agent (pas de GPU local : `torch 2.9.1+cpu`, pas de `nvcc`).
Tous les chiffres ci-dessous viennent soit du run reçu, soit d'un recalcul à la main (indiqué).

Convention :
- **(M)** = mesuré dans le run reçu
- **(A)** = recalculé/audité par l'agent à partir de (M)
- **(D)** = documenté dans le dépôt, non re-mesuré
- **(?) ** = non vérifiable par l'agent

---

## 1. Provenance et périmètre du run

Run complet d'un notebook sur **Colab GPU Tesla T4** (`sm_75`, 15 360 MiB), structure :
**25 cellules dont 14 cellules code**, séquence d'exécution `[1..14]`, **0 erreur** runtime. (M)

La structure (25 cellules / 14 code) correspond à [`XENO_Qwen4_T4_Fusion.ipynb`](XENO_Qwen4_T4_Fusion.ipynb)
(Partie A = suite CUDA lossless XENO sur Qwen2.5-0.5B ; Partie B = Qwen4-35B-A3B via llama.cpp/GGUF).
Le fichier source du run (`input_file_5.txt`, 389 450 octets,
SHA-256 `8984d6ca906e58d216a456c10b8b67cfc6a384711069976cdf1ca62c351a2d80`) **n'est pas disponible** ici → identité exacte du notebook **(?)**.

---

## 2. Chiffres bruts du run

| Mesure | Valeur (M) |
|---|---|
| Top7-3Bit BW équivalent BF16 | 319,69 GB/s |
| Top7-3Bit BW physique (VRAM) | 221,69 GB/s |
| Raw BF16 `uint4` | 97,36 GB/s |
| Hölder KV BW équivalent | 3 239,5 GB/s |
| Hölder KV BW brute force | 171,2 GB/s |
| CUDAGraph Qwen2.5-0.5B lossless B=1024 | 15 690,8 tok/s |
| Eager FP16 (base du ratio 449,6×) | 34,9 tok/s |
| Base du ratio 105,0× | 149,4 tok/s |
| Pic VRAM (décodage 8K F16KV, GGUF) | 13 281 MiB / 15 360 MiB |
| Alloc PyTorch | 477 MiB |
| Débit GGUF (llama.cpp) | 43,77 tok/s |
| Backup GGUF Drive | 22,8 GiB |
| Crible 1M premiers (C bit-packed) | 31,00 ms |
| Crible Python extrapolé (1M) | ~13,0 s |

---

## 3. Audit : ce qui tient, ce qui est recadré

### 3.1 Solide (arithmétique + physique cohérentes)

| Affirmation | Calcul (A) | Verdict |
|---|---|---|
| Top7-3Bit **3,28×** vs raw `uint4` | 319,69 / 97,36 = 3,284 | **TRUE** |
| Hölder KV **18,92×** vs brute force | 3239,5 / 171,2 = 18,92 | **TRUE** (dans la bande du dépôt 16,48–19,15×, (D)) |
| CUDAGraph B=1024 ~15,3 tok/s/séquence | 15 690,8 / 1024 = 15,32 | **TRUE**, sous le plafond TDP T4 (~16,5k–22k tok/s, (D)) |
| BF16(3.1415927) = **3,140625** | `0x40490FDB` → troncature `0x4049` = 1,5703125×2 | **TRUE** (recalculé) |
| 0 mismatch / 0 erreur | run reçu | **TRUE** (M) |

### 3.2 Recadré (cadrage optimiste à corriger avant publication)

| Affirmation reçue | Réalité (A) | Pourquoi |
|---|---|---|
| « **99,90 %** du pic GDDR6 T4 » | **69,3 %** | `319,69` = débit *équivalent BF16 décompressé*, pas le trafic DRAM. Le trafic physique est `221,69` → 221,69/320 = 69,3 %. Le chiffre honnête = **3,28×**. |
| « **10,12×** au-dessus du plafond DRAM » | facteur de compression | `3239,5/320` = 10,12 est un multiple d'un débit *équivalent*. Le débit BF physique `171,2` → **53,5 %** du pic. Le chiffre utile = **18,92×**. |
| « **449,6×** vs eager FP16 » | mélange batch + graphe | `15 690,8/34,9`. À B=1024 on fait ~15,3 tok/s/séquence (vs 34,9 eager B=1) : l'essentiel du 449× est l'**agrégation par batch**, pas une accélération par séquence. |
| « **419×** crible » | extrapolé | `13 000/31 = 419`. Le 13,0 s Python pour 1M est **extrapolé** (le run réel du crible Python était à N=200k, (D)). |
| « 12,5× faster Python sieve » (prose) | contexte ambigu | 12,5× ≠ 419× : deux comparaisons différentes (odd-slice vs naïf, vs C vs Python). À préciser avant de citer. |

### 3.3 Non vérifiable par l'agent

- SHA-256 et taille de `input_file_5.txt` **(?)** : fichier non disponible.
- Baselines `34,9` et `149,4` tok/s (quelle config ? B=1 ? B=1024 ?) **(?)** : pas les sorties brutes sous les yeux.
- Le « XENO-Bucket = 3,140625 bit-exact » **(?)** dépend de l'entrée du démo bucket (BF16 arrondi ou FP32 exact).

---

## 4. Notebooks livrés et leurs limites

| Notebook | Rôle | Vérifié | Non vérifié / risque |
|---|---|---|---|
| [`XENO_T4_Colab_READY.ipynb`](XENO_T4_Colab_READY.ipynb) | Suite CUDA lossless XENO (Top7-3Bit, Top15-4Bit, Hölder KV, wave3d) sur T4 | structure, syntaxe, noyaux verbatim de `core/cuda/` | pas re-exécuté localement |
| [`XENO_Qwen4_T4_Fusion.ipynb`](XENO_Qwen4_T4_Fusion.ipynb) | XENO CUDA (Partie A) + Qwen4-35B GGUF chat (Partie B) | structure, 25 cellules / 14 code = run reçu | dépend du run utilisateur ; pas re-exécuté |
| [`XENO_Qwen4_Weights_T4.ipynb`](XENO_Qwen4_Weights_T4.ipynb) | Récupère `ichibanm/Qwen4-35B-A3B-XENO` sur HF, vérifie bit-exact, quantification par shard, puis chat GGUF | structure, APIs, contenu HF | pas re-exécuté |
| [`XENO_DGX_Spark.ipynb`](XENO_DGX_Spark.ipynb) | DGX Spark (128 Go unifiés, arm64, sm_121) : inspect, verify, chargement complet optionnel, vLLM | structure, arm64-safe, pas de `XenoInfLinear` (AVX2-only) | chargement complet (cellule 6) = best-effort, peut OOM |

---

## 5. Quantification par shard (réponse)

**Oui, on peut quantifier par shard.** Chaque `.xnt` contient des tenseurs BF16 que l'on peut
streamer un par un (`iter_xnt_tensors`), quantifier (ex. int8 : `scale = max|w|/127`,
`q = round(w/scale)`), et mesurer. **Pic mémoire = 1 tenseur à la fois** → faisable sur une
machine à faible RAM. Démo implémentée : cellule `5b` de `XENO_Qwen4_Weights_T4.ipynb`.

Limite honnête : la quantification est **LOSSY** (contrairement à XENO). Elle réduit la taille,
pas la VRAM d'inférence. Pour *inférer* sur T4, c'est le load/unload de llama.cpp (Partie B) qui marche.

---

## 6. Load/unload sur T4

- **Ce qui marche aujourd'hui** : llama.cpp/GGUF (Partie B) — offload MoE (`-ncmoe`), KV quantisé,
  `mmap`, cache-reuse, auto-heal. Run reçu : 43,77 tok/s, 13 281/15 360 MiB VRAM. (M)
- **Ce qui n'existe pas** : load/unload XENO natif. Les shards ne sont pas ordonnés par couche ;
  un chargement couche par couche depuis le disque coûterait ~114 Go d'I/O par token. Non viable tel quel.
- **Piste** : réorganiser les shards par couche en amont pour rendre un offload par couche viable. Non fait.

---

## 7. Risque résiduel

- Aucun de ces notebooks n'a été exécuté sur un GPU réel par l'agent → la validité vient des runs
  utilisateur (T4) et de la CI Linux du dépôt, pas d'un test agent.
- Le notebook DGX Spark cible arm64 : `XenoInfLinear` y est **impossible** (lib `xeno_spear_v3` AVX2-only),
  volontairement exclu.
- `input_file_5.txt` non fourni → je ne peux garantir que le run reçu correspond exactement au fichier
  `XENO_Qwen4_T4_Fusion.ipynb` poussé (seule la structure 25/14 concorde).

---

## 8. Reproduction

```bash
# T4 (Colab) : ouvrir le notebook, Runtime -> GPU T4 -> Run all.
# DGX Spark : Jupyter sur DGX OS, puis :
#   pip install -r recipes/dgx-spark/requirements.txt
#   ./run.sh check && ./run.sh inspect ~/qwen4-xeno

# Audit des chiffres (arithmétique pure, sans GPU) :
python - <<'PY'
print(319.69/320, 221.69/320, 319.69/97.36)   # Top7
print(3239.5/320, 171.2/320, 3239.5/171.2)     # Holder
print(15690.8/34.9, 15690.8/149.4, 15690.8/1024)
print(13000/31.0)
import struct
u = struct.unpack('<I', struct.pack('<f', 3.1415927))[0]
print(struct.unpack('<f', struct.pack('<I', (u >> 16) << 16))[0])  # 3.140625
PY
```

---

## Annexe A — télémétrie brute reçue (verbatim)

```text
Notebook bytes: 389450 | SHA-256: 8984d6ca906e58d216a456c10b8b67cfc6a384711069976cdf1ca62c351a2d80
Total cells: 25 | Code cells: 14 | Execution sequence: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
Runtime errors across all 14 executed cells: 0 -> []
Exact BF16(3.1415927f) check: 3.140625 (matches XENO-Bucket=3.140625 bit-exact!)
Top7-3Bit Eff. BW: 319.69/320.0 GB/s = 99.90% of T4 GDDR6 peak! (3.28x vs Raw)
Holder KV Wall Mult: 10.12x above T4 DRAM ceiling (18.92x vs BF)
CUDAGraph Qwen2.5-0.5B Lossless B=1024 vs Eager FP16: 449.6x throughput (105.0x batch scaling)
Sieve 1M primes (31.00 ms) vs extrapolated Qwen4 Python (~13.0s): ~419x speedup
```

Autres valeurs citées dans la prose reçue : « 99.9% GDDR6 ceiling », « 477 MiB PyTorch allocation »,
« 13,281 MiB VRAM peak during the 8K F16KV decode run », « 10G-DIO run gracefully skipped »,
« verified 43.77 tok/s », « 22.8 GiB GGUF Drive backup », « 15,690.8 tok/s CUDAGraph »,
« 12.5x faster Python sieve ».
