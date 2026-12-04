# 🔁 XENO Codex v3.0 — Ré-exécution T4 (4 décembre 2026)

**Source :** notebook `XENOCLEAN.ipynb`, exécuté par Romain Abdel-Aal sur Colab GPU T4.
**Archive brute :** [`notebooks/XENOCLEAN_T4_2026-12-04.ipynb`](notebooks/XENOCLEAN_T4_2026-12-04.ipynb) (copié tel quel, sorties incluses).
**Statut :** ré-exécution de contrôle du Codex v3.0. Aucun chiffre du v3.0 n'est modifié ; ce document compare honnêtement ce qui se reproduit et ce qui varie.

**Hardware mesuré (cellule 1 du notebook) :**
`x86_64`, Intel Xeon @ 2.00 GHz, 2 vCPU, 13,286,932 kB RAM, `Swap = 0` · GPU NVIDIA Tesla T4 (`sm_75`, 14.56 GiB, BF16 HW) · PyTorch 2.14.1+cu130 · GCC 13.3.0 · NVCC 13.0.88.

---

## 1. Sorties mesurées (verbatim)

**Cellule 2 — audit ASan/UBSan + tANS-11 :**
```
[ASan/UBSan] phi16(65536), phi32(5M + -NaN), LeGall 5/3 (memcmp==0), NaN-Safe, ARC-2099 Q16.16 (w=56803)
tANS 11-bit Zero-Gap x5 (L1 LUT=8192 B, GPR-Only):
  Ratio     : 47.64% | memcmp == 0 : PASS
  Decode 1T : 0.52 GiB/s
  Decode OMP: 0.71 GiB/s (2 threads)
```

**Cellule 3 — bucket-factored + CUDA `__dp4a` :**
```
1. Kulisch 1e18: FP32=0.0 | FP64=0.0 | XENO-Bucket=3.140625 (EXACT)
2. AVX2 vpmaddwd Associatif: 1T==OMP (-177209344 == -177209344)
3. Freivalds F_{2^61-1}: Honest=VERIFIED | 1-bit Cheat=CAUGHT
4. CUDA __dp4a Lossless (Qwen2.5 down_proj 896x4864): Run1==Run2 (True) | max|dy| vs FP64=8.181e-08
```

**Cellule 4 — Top7-3Bit GPU + inférence Qwen2.5-0.5B :**
```
GPU CUDA Lossless Top7-3Bit (4096x8192 BF16, 0.20% CSR outliers):
   Raw BF16 (uint4)       : 0.685 ms | VRAM = 97.92 GB/s
   Top7-3Bit (Coalesced)  : 0.209 ms | VRAM = 222.17 GB/s | Eff. BF16 BW = 320.38 GB/s
[Eager Lossless Qwen2.5-0.5B] FP16=24.7 tok/s (942.3 MiB) | XENO Top15-4Bit=17.9 tok/s (709.2 MiB, -24.7%) | Exact=68/68
[CUDAGraph Lossless Top15-4Bit | B=   1] :     148.1 tok/s ( 6.75 ms/step)
[CUDAGraph Lossless Top15-4Bit | B= 512] :   13566.4 tok/s (37.74 ms/step)
[CUDAGraph Lossless Top15-4Bit | B=1024] :   15356.0 tok/s (66.68 ms/step)
```

**Cellule 5 — Hölder KV pruning + XENO-WAVE 3D :**
```
CUDA Hölder Fused (524,288 tokens = 256 MiB hors-L2):
   Élagués = 97.50% | Hits BF=2136 vs Hölder=2136 (Recall 100% = TRUE)
   Bruteforce = 1.582 ms (169.7 GB/s) | Hölder Fused = 0.096 ms (2796.0 GB/s equiv.) -> Speedup ×16.48
XENO-WAVE 3D (512x512x512 = 134.2M voxels, 12 steps):
   Tuiles actives : 3640 / 262144 (98.61% élaguées) | VRAM : 1536.0 -> 24.3 MiB (×63.1)
   Temps          : Raw = 115.77 ms | XENO = 2.08 ms (Speedup ×55.67) | Diffs = 0 (memcmp == 0 : PASS)
```

**Cellule 6 — arène SIGSEGV + W^X/ADN :**
```
SIGSEGV Arena (2.00 GiB float*): 500/500 EXACT | 80.7 µs/fault | VmHWM=2.44 MiB (×838.9)
W^X memfd_create: JIT(100)=10042 | ADN 4800 nt, homo=0, healed=10/10 (0 FEC), MaxErr=2.26e-06
```

---

## 2. Codex v3.0 vs cette ré-exécution

Les **portes de correction** se reproduisent toutes. Les **débits** varient, comme attendu sur une T4 partagée.

| Mesure | Codex v3.0 | Ré-exécution T4 | Lecture |
|---|---|---|---|
| tANS-11 ratio / `memcmp` | 47.64% / PASS | 47.64% / PASS | identique |
| tANS-11 décodage 1T / OMP | 0.43–0.47 / 0.61–0.64 GiB/s | 0.52 / 0.71 GiB/s | plus rapide ici (2 vCPU, charge) |
| ARC-2099 Q16.16 | `w_enc == w_dec` (56803) | `w == 56803` | identique |
| Kulisch anti-annulation | Bucket = 3.140625 | Bucket = 3.140625 | identique |
| `__dp4a` down_proj, Run1==Run2 | True | True | identique |
| `__dp4a` `max|dy|` vs FP64 | 6.767e-08 | 8.181e-08 | entrée `x` aléatoire différente |
| Top7-3Bit GPU | 0.201–0.206 ms · 226–231.6 GB/s VRAM · 326–334 GB/s eff. | 0.209 ms · 222.2 GB/s · 320.4 GB/s eff. | ~2–4% plus lent |
| Eager Qwen FP16 | 29.27 tok/s | 24.7 tok/s | plus lent ici |
| Eager Qwen XENO Top15-4Bit | 27.44 tok/s · 709.2 MiB · 68/68 | **17.9 tok/s** · 709.2 MiB · 68/68 | **écart notable, voir §3** |
| CUDAGraph XENO B=1 / 512 / 1024 | 144.8 / 13,134.6 / 14,656.0 tok/s | 148.1 / 13,566.4 / 15,356.0 tok/s | légèrement plus rapide |
| Hölder KV pruning | 97.50% · Recall 100% · ×18.63–19.15 | 97.50% · Recall 100% · ×16.48 | plus lent ici |
| Holder brut / fused | 1.563–1.570 ms (171 GB/s) / 0.082–0.084 ms | 1.582 ms (169.7 GB/s) / 0.096 ms | plus lent ici |
| XENO-WAVE 3D | 98.61% élagué · 24.3 MiB · ×60.78 · 0 diffs | 98.61% · 24.3 MiB · ×55.67 · 0 diffs | même élagage, un peu plus lent |
| SIGSEGV arena | 61.0–62.5 µs/fault · VmHWM 2.43–2.45 MiB | 80.7 µs/fault · 2.44 MiB | plus lent ici |
| W^X / ADN | JIT=10042 · 4800 nt · 10/10 · 2.26e-06 | identique | identique |

---

## 3. Écarts à ne pas masquer

- **Eager XENO Top15-4Bit : 17.9 tok/s ici contre 27.44 dans le v3.0 (−35%).** Les deux runs gardent `Exact=68/68` et `−24.7%` de VRAM, donc la correction n'est pas en cause. Le notebook ne permet pas d'isoler la cause (charge de la T4, version PyTorch, ordonnancement du graphe eager). Je ne prétends pas l'expliquer ; c'est une mesure de plus, plus basse.
- Le notebook **ne rejoue pas** toute la campagne v3 : pas de baseline FP16 CUDAGraph, pas de `B=256`, pas de moteur INT8, pas de Qwen4-35B-A3B, pas de benchmark llama.cpp. Ce document ne couvre que ce qui a été exécuté.
- `max|dy|` du `__dp4a` et les mesures AVX2 dépendent des données tirées au hasard : comparables en ordre de grandeur, pas bit à bit.
- Curiosités de code du notebook (sans effet sur les résultats) : la cellule 6 lance deux fois `gcc` sur `xeno_sec.c` (la première, avec `check=False`, échoue en silence car la source est dupliquée) ; la cellule 4 contient un `if False else None` mort.

---

## 4. Conclusion

Ce qui doit être exact l'est : `memcmp == 0`, tokens 68/68, Recall 100%, 0 diff sur 134.2M voxels, JIT `10042`, ADN guéri 10/10. Les débits fluctuent de quelques pourcents à la baisse sur cette T4, avec un point bas net et inexpliqué sur l'inférence eager XENO (17.9 tok/s). Aucune affirmation du v3.0 n'est changée ; ce journal ajoute une exécution réelle de contrôle.
