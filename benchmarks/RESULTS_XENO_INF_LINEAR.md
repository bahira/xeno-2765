# `XenoInfLinear`: poids compressés en RAM vs `F.linear` bf16 (CPU, honest)

- Date: 2026-12-09
- Code: `xeno_py/xeno_py/xeno_inf.py` (`XenoInfLinear`, `replace_linear_with_xeno`),
  kernel `xeno_v3_linear_fwd` de `core/bf16/xeno_bf16_v3.c` (Mode 0x07, AVX2)
- Bench: `benchmarks/bench_xeno_inf_linear.py` (reproductible, sans réseau)
- Machine: 2 vCPU, `libxeno_spear_v3.so` build CMake **avec OpenMP**, `torch 2.15`, 2 threads
- Poids: gaussiens bf16 (σ = 0,02), les mêmes statistiques que les poids réels

## Résultats (batch = 1, le cas « décodage »)

| forme | RAM dense | RAM packée | % | `F.linear` bf16 | `XenoInfLinear` | rapport |
|---|---|---|---|---|---|---|
| attn q/o 4096×4096 | 33,6 MB | 24,1 MB | 71,71 % | 2,402 ms (13,97 GF/s) | 4,768 ms (7,04 GF/s) | **0,50×** |
| attn k/v 512×4096 | 4,2 MB | 3,0 MB | 71,71 % | 0,131 ms (32,1 GF/s) | 0,546 ms (7,68 GF/s) | **0,24×** |
| dense MLP 16384×4096 | 134,2 MB | 96,2 MB | 71,71 % | 9,275 ms (14,5 GF/s) | 18,86 ms (7,12 GF/s) | **0,49×** |
| experts 32768×4096 | 268,4 MB | 192,5 MB | 71,71 % | 18,50 ms (14,5 GF/s) | 36,78 ms (7,30 GF/s) | **0,50×** |

Batch 4 (prefill / vérification spéculative) : 0,51–0,58× — même conclusion, le
kernel plafonne à ~13,5 GF/s contre ~23–26 GF/s pour PyTorch.

**Exactitude des poids : `memcmp == 0`** sur les 4 formes (pack → unpack →
comparaison uint16), vérifié à chaque exécution (`verify=True` par défaut).

**Exactitude des logits : équivalente, pas bit-identique** — et c'est en partie
parce que **PyTorch lui-même n'est pas reproductible au bit près entre process** :
oneDNN choisit son noyau et son blocage d'après l'**alignement** des tenseurs,
donc `F.linear(bf16)` peut atterrir à 1 ULP de son propre résultat selon l'endroit
où l'allocateur a placé les données (mesuré : stable *dans* un process, 1 ULP
d'écart *entre* process). Comparer au bit près était donc un contrat impossible ;
les tests comparent à ≤ 4 ULP et ≤ 1e-2 en absolu, les poids restant `memcmp == 0`.

Au-delà de cet effet de reproductibilité, `xeno_v3_linear_fwd` accumule en fp32
dans un ordre différent de oneDNN : 0,000–0,061 % des valeurs diffèrent de
≤ 1 ULP en général (≤ 3 ULP avec 4 096 colonnes). À comparer au gain de RAM :
c'est le seul compromis, et il est mesuré, pas supposé.

## Verdict honnête

`Mode 0x07` **n'accélère pas** le CPU ici : il divise la RAM par ~1,4 et ralentit
les couches linéaires d'un facteur ~2. Le 2e noyau du conteneur est partagé, donc
le débit absolu est faible, mais le *rapport* (0,24–0,58×) est stable sur les
4 formes et les 2 tailles de batch.

Cas d'usage défendables, et seulement ceux-là :
1. **mémoire contrainte** (modèle qui ne tient pas en RAM sans compression) ;
2. **bande passante mémoire saturée** par plusieurs process (le kernel lit 28 %
   d'octets en moins) ;
3. **pas de BLAS / oneDNN** disponible (le kernel est autonome, AVX2).

Ce qu'il ne faut **pas** en attendre : un gain de tokens/s sur GPU (où `.xnt`
n'apporte rien une fois chargé), ni un gain sur CPU face à PyTorch/oneDNN.

## Correctifs trouvés au passage

- Le `XenoInfLinear` de `benchmarks/validate_issue13_selfspec_qwen.py` n'est
  **pas** un `nn.Module` : `setattr(parent, name, packed)` lève
  `TypeError: cannot assign ... as child module`. La version du package
  (`xeno_py.xeno_inf.XenoInfLinear`) en est un (buffers `w_cmp`, `row_offsets`,
  `row_sizes`, `bias` f32), donc elle se substitue en place et apparaît dans le
  `state_dict`.
- La formulation « bit-exact » vaut pour les **poids**, pas pour la sortie du
  forward : la doc de `replace_linear_with_xeno` le dit maintenant explicitement.

## Reproduire

```bash
cmake -S . -B build -DXENO_BUILD_BENCHMARKS=OFF -DCMAKE_BUILD_TYPE=Release && cmake --build build --target xeno_spear_v3 -j
python benchmarks/bench_xeno_inf_linear.py --threads 2 --batch 1 4 --reps 10
python -m pytest tests/test_xeno_inf.py -q
```
