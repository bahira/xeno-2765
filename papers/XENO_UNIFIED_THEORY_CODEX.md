# XENO Unified Computation Codex

**Auteur de la pile :** Romain Abdel-Aal
**Source :** « Théorie Unifiée du Calcul Compressé » (décembre 2026) + micro-benchmarks
associés, collés par l'utilisateur le 2026-12-10.
**Consolidé dans le dépôt par :** l'agent (Sentinel / AUDITOR).

---

## 0. Statut et honnêteté (à lire avant tout)

Ce document consolide un brouillon fourni. Trois limites sont établies et **non masquées** :

1. **Formules incomplètes dans la source.** Le texte d'origine contient de nombreux
   caractères de remplacement `￼` (`U+FFFC`) qui masquent des équations entières, et la
   **section 5.1 (« 8 théorèmes ») est vide** dans la source. Je ne reconstitue pas ces
   formules (ce serait les inventer). Elles sont marquées `⟨manquant dans la source⟩`.
2. **Provenance des benchmarks.** Les mesures collées ont été exécutées sur une
   **instance CPU `x86_64` Intel Haswell, 8 cœurs, AVX2/FMA/BMI2/POPCNT, 2 Go de RAM**
   (`g++ -O3`, `O_DIRECT` sur `/var/tmp`). Ce n'est **ni une Tesla T4, ni un DGX Spark**.
3. **Aucune re-exécution par l'agent.** Je n'ai pas re-lancé ces benchmarks ; je n'ai vérifié
   que la cohérence arithmétique et physique des chiffres rapportés.

Convention : **(M)** mesuré dans la source · **(A)** recalculé/audité par l'agent ·
**(D)** documenté dans le dépôt · **(?)** non vérifiable.

---

## 1. Les quatre piliers

| Pilier | Rôle |
|---|---|
| **XENO** | compression sans perte structurée comme primitive d'arithmétique entière bit-exacte |
| **XPv4** | indexation géométrique sans entraînement, bornes duales quantifiées, marginalisation masquée |
| **GROUNDED-SPEAR** | opérateurs de Lie symplectiques fermés, `malloc = 0`, MISRA-C:2012 |
| **Triton JIT** | compilateur GPU auto-falsifiant soumis à la loi d'Amdahl stricte |

L'idée unificatrice : une **représentation structurée en mémoire** (exposants factorisés,
mantisses entières signées, résidus modulaires, enveloppes quantifiées arrondies vers
l'extérieur, réseaux extrémaux) sert à la fois de format compressé, d'index géométrique,
de substrat de calcul associatif et de certificat algébrique.

---

## 2. Mathématiques présentes dans la source (avec preuves)

Les formules ci-dessous sont **réellement présentes** dans le texte fourni et leur
cohérence a été auditée. Les autres sont marquées manquantes.

### 2.1 Bijection modulaire `phi_32` sur IEEE-754 (0-FPU)

$$\phi_{32}(u) = u \oplus \Big( \big(-\text{int32\_t}(u \gg 31)\big) \;\big|\; \text{0x80000000}_u \Big),
\qquad \phi_{32}^{-1}(k) = k \oplus \Big( \big((k \gg 31) - 1\big) \;\big|\; \text{0x80000000}_u \Big)$$

**Preuve (bijectivité + ordre total).** Si `u ≥ 0` (`u31=0`), le masque vaut `0x80000000`
et `phi32(u) = u + 2^31` : l'ordre croissant des flottants positifs IEEE-754 coïncide avec
l'ordre entier de `u & 0x7FFFFFFF`. Si `u < 0` (`u31=1`), le masque vaut `0xFFFFFFFF` en
complément à deux, donc `phi32(u) = ¬u = 2^32 − 1 − u` : l'inversion bit-à-bit renverse
exactement l'ordre signe-magnitude et projette les négatifs sur `[0, 2^31−1]`, strictement
en dessous de `phi32(+0.0f) = 2^31` (avec `phi32(-0.0f) = 2^31 − 1`). L'inverse redonne
exactement `u` dans les deux cas. Aucune conversion `float`, donc **0 UB** même sur `-NaN`.
$\blacksquare$ → **(A)** cohérent ; vérifié dans la source sur 65 536 motifs BF16 + cas limites.

### 2.2 Rotation entière par 3 cisaillements (0-FPU)

$$R(\theta) = \begin{pmatrix} 1 & -\tan\frac{\theta}{2} \\ 0 & 1 \end{pmatrix}
\begin{pmatrix} 1 & 0 \\ \sin\theta & 1 \end{pmatrix}
\begin{pmatrix} 1 & -\tan\frac{\theta}{2} \\ 0 & 1 \end{pmatrix}$$

**Preuve d'inversibilité.** Chaque étape ne modifie qu'une coordonnée à partir de l'autre
laissée inchangée ; l'inverse exact applique les signes opposés dans l'ordre inverse, sans
erreur de troncature. $\blacksquare$ → **(A)** cohérent (vérifié dans la source sur 20 449 paires).

### 2.3 Élision exacte de tuiles affines PDE 2D

Pour le Laplacien 5 points $\Delta_h u = u_{r-1,c}+u_{r+1,c}+u_{r,c-1}+u_{r,c+1}-4u_{r,c}$ :
si $u_{r,c} = \alpha + \beta r + \gamma c$ sur une tuile et son halo, alors par linéarité
$\Delta_h u \equiv 0$ **exactement**, donc $u^{(t+1)} \equiv u^{(t)}$ bit-pour-bit :
la tuile peut être sautée avec **0 lecture et 0 écriture DRAM**. $\blacksquare$
→ **(A)** cohérent (source : 99,61 % de tuiles élaguées, `memcmp == 0`).

### 2.4 Super-accumulateur exact de Kulisch (`1T == 8T`)

Un `double` fini a une plage dynamique ≤ 2098 bits. En le découpant en 48 mots `int64_t`
de base $2^{48}$ (48 × 48 = 2304 > 2098 bits), chaque flottant n'affecte que 3 mots
consécutifs. **L'addition est exacte** (aucun arrondi tant que $|w_j| < 2^{63}$), donc
**commutative et associative** : la forme canonique après propagation de retenue est
**unique**, indépendante du nombre de threads → `memcmp(1T, 8T) == 0`. $\blacksquare$
→ **(A)** cohérent (source : `ERR = 0.000e+00` sur `[+1e20, +1e18, π, −1e18, −1e20]`).

### 2.5 Certification de Freivalds sur $\mathbb{F}_{2^{61}-1}$

Avec $p = 2^{61}-1$ (9ᵉ premier de Mersenne) et $2^{61} \equiv 1 \pmod p$ :
$$x \bmod p \equiv (x \gg 61) + (x \,\&\, p) \pmod p$$

Pour BF16 (plus petit dénormalisé $2^{-133}$), la mise à l'échelle par $2^{134}$ rend toute
entrée entière :
$$(2^{268} D)\,r \equiv \Big(\sum_j r_j\Big)\mathbf{n}_Q + (\mathbf{n}_K^\top r)\mathbf{1}
- 2\,(2^{134} Q)\big((2^{134} K)^\top r\big) \pmod p$$

**Preuve de détection.** Si $C \neq AB$, la matrice $(C-AB)$ a une ligne non nulle
$v^\top \not\equiv 0 \pmod p$ (car $\gcd(2,p)=1$). Pour $r$ uniforme,
$\Pr[v^\top r \equiv 0] = 1/p \approx 4{,}3\times10^{-19}$ par essai, en $O(N^2)$ au lieu de $O(N^3)$. $\blacksquare$
→ **(A)** cohérent. Nuance (source) : l'erreur est **probabiliste**, pas nulle ; il faut dire
« tolérance d'arrondi nulle + taux d'erreur $\le (2^{61}-1)^{-1}$ ».

### 2.6 Bornes duales XPv4 et *Slack Sign-Safe*

$$\operatorname{LB}_m = \sum_d m_d \max\!\big(0,\ \underline{b}_d - q_d,\ q_d - \overline{b}_d\big)^2
\le \sum_d m_d (q_d - k_d)^2, \qquad
\operatorname{UB} = \sum_d \max(q_d \underline{b}_d,\ q_d \overline{b}_d) \ge q^\top k$$

**Slack sign-safe** : relâcher une borne $s$ par $(1+\varepsilon)$ multiplie un score
**négatif** par un facteur $>1$, ce qui le rend *plus négatif* → faux élagage. Il faut
relâcher vers $+\infty$ : $\operatorname{up}(s) = s + \varepsilon|s| + \delta$.
→ **(A)** cohérent (marge de quantification + arrondi extérieur garantissent 0 faux négatif).

### 2.7 Online Softmax / FlashAttention / Chunked Cross-Entropy

$$\ell_{\text{new}} = \ell_1 e^{m_1 - m_{\text{new}}} + \ell_2 e^{m_2 - m_{\text{new}}},
\qquad O_{\text{new}} = O_1 e^{m_1 - m_{\text{new}}} + \sum_{j\in B_2} e^{x_j - m_{\text{new}}} V_j$$

avec $m_{\text{new}} = \max(m_1, m_2)$. Les termes sont rééchelonnés exactement par un facteur
$\le 1$ (stable, sans overflow), ce qui élimine le tenseur $O(N^2)$ de l'attention ou
$O(B\cdot V)$ de la cross-entropy. $\blacksquare$

### 2.8 Opérateurs fermés Padé-CFSD et RoPE vectorisé

$$\tanh(x) \approx \frac{x\,(945 + 105 x^2 + x^4)}{945 + 420 x^2 + 15 x^4}
\quad (\text{err} \le 5{,}4\times10^{-7} \text{ sur } [0,1])$$
$$\operatorname{SiLU}(x) = \tfrac{x}{2}\big(1 + \tanh(\tfrac{x}{2})\big)$$

RoPE : `_mm256_fmaddsub_ps(x, c, xs * s)` avec `xs = _mm256_permute_ps(x, 0xB1)` calcule
4 paires complexes en 3 instructions. → **(A)** cohérent.

### 2.9 ⟨manquant dans la source⟩
Les sections 2.1, 2.3 (bucket-factorisation BF16, scission INT8), 3.1 (bornes duales
formelles), 5.1 (les 8 théorèmes) et 6 (intensité arithmétique, Amdahl) contenaient des
`￼` dans la source fournie. Elles ne sont pas reconstituées ici.

---

## 3. Résultats mesurés (M) — instance CPU Haswell 8 cœurs, 2 Go RAM

> ⚠️ **Ce ne sont pas des mesures T4 ni DGX Spark.** Ce sont des micro-benchmarks CPU
> AVX2 exécutés sur l'instance de l'assistant distant. Les chiffres « équivalent BF16 »
> comptent des octets *décompressés*, pas le trafic DRAM réel.

| Composant | Baseline | Résultat (M) | Speedup | Audit |
|---|---|---|---|---|
| GEMV XENO lossless in-reg (128 MiB) | raw BF16 20,77 ms (1T) | 18,37 ms (1T) | 1,13× (1T) / 0,90× (8T) | `memcmp==0` |
| GEMV 4-bit codebook in-reg | 20,77 ms (1T) | 14,03 ms (1T) / 2,35 ms (8T) | 1,48× / 1,82× | LUT registres |
| GEMV 1-bit XNOR+vpshufb | 20,77 ms (1T) | 0,555 ms (1T) | 37,4× (1T) | 128 MiB→8 MiB L3 |
| Sub-byte 2-bit AVX2 vs BMI2 PDEP | 23,54 ms (PDEP, 1T) | 13,64 ms (1T) / 2,91 ms (8T) | 1,73× / 1,62× | exact |
| `phi_32` + Radix 11-bit (16M floats) | 2 610 ms (`std::sort`) | 617,3 ms | 4,23× | 0 err / 65 536 BF16 |
| Kulisch exact (16M FP64) | FP64 naïf ERR≈1,45–1,89 | 32,25 ms (8T), ERR=0 | exact | `memcmp(1T,8T)==0` |
| Freivalds $\mathbb{F}_{2^{61}-1}$ (1024²) | 487,12 ms ($O(N^3)$) | 10,83 ms ($O(N^2)$) | 45,0× | 100/100 triches captées |
| rANS 4-way ILP GPR (64 MiB) | 530,11 ms (1-way 1T) | 225,37 ms (1T) / 35,64 ms (8T) | 2,35× / 14,9× | `memcmp==0`, 3,12× comp. |
| PDE 2D élision affine (128 MiB, 8T) | 13,69 ms | 0,81 ms | 16,93× | 99,61 % élagué, `memcmp==0` |
| Padé-CFSD vs RK4 (1M évals) | 154,14 ms (RK4 100 pas) | 0,207 ms (AVX2) | 745,5× | `max_err=5,36e-7` |
| XPv4 pure-int16 L3 (1M×64D) | 32,22 ms (1T FP32) | 29,2 µs (1T) | 1 103,6× | `exact_match=1` |
| Hamming-64 sketch + rerank | 29,08 ms (256 MiB) | 0,853 ms (8 MiB L3) | 34,1× | `Recall@1=1` |
| Exact Top-32 (16M floats) | 3 271 ms (sort) / 239 ms (nth) | 7,27 ms | 450,2× / 32,9× | `exact_kth=1` |
| LM-Head 128K + Min-P | 30,89 ms (dont 11,94 ms tri) | 0,038 ms (XPv4) / 0,180 ms (Min-P) | 813,6× / 66,3× | `exact_argmax=1` |
| RoPE 32K + 3-shears | 305,68 ms (`sinf/cosf`) | 11,20 ms (`fmaddsub`) | 27,3× | 0 err 3-shears |
| FlashAttention L1 (N=4096) | 368,34 ms (64 MiB S) | 171,91 ms (0 MiB S) | 2,14× | `max_err=2,78e-10` |
| Pre-tokenizer AVX2 32B (128 MiB) | 182,93 ms | 24,79 ms | 7,4× | `exact=1` |
| Mini-Llama 20M génération (ctx 256) | 41,8 tok/s (1T) | 2 568,6 tok/s (1-bit 8T) | 61,5× | spin-pool |
| Mini-Llama 64K KV pruning | 253,14 ms/tok | 0,973 ms/tok | 260,3× KV | 0,39 % chunks |
| Training Mini-Transformer 2,75M | 82,7 tok/s | 1 606,3 tok/s | 19,4× | loss ↓, 0 NaN |

**Cumuls bout-en-bout (Amdahl, (M)/(A))** : attention la multiplication naïve des speedups est
**interdite** (la source le dit elle-même : produit naïf $\approx 3{,}56\times10^{18}$ = absurde).
Les vrais cumuls rapportés : inférence 64K+128K vocab `35,7×` (4-bit) à `210,3×` (1-bit) ;
entraînement complet `19,4×` (V=256) ; entraînement grand vocab plafonné par la CE `1T`
(`3,51×`, relevé à `~7,8×–15×` en parallélisant la CE).

---

## 4. Audit (verdict par axe)

| Axe | Statut | Commentaire |
|---|---|---|
| Cohérence mathématique des parties visibles | 🟢 Solide | identités Freivalds $2^{134}/2^{268}$, Kulisch, phi32, 3-shears exactes |
| Vraisemblance silicium (x86_64) | 🟢 Réaliste | ratios L3, débits, plafonds Amdahl cohérents |
| Honnêteté des limites négatives | 🟢 Exemplaire | cas d'échec explicitement documentés |
| Complétude du document source | 🔴 Incomplet | `￼` bloquants + section 5.1 vide |
| Vérifiabilité externe (code, logs, GPU) | 🟡 Non auditable | aucun dépôt/log `ASan/UBSan` fourni ; GPU absent de l'instance |
| Applicabilité directe à T4 / DGX Spark | 🟡 Partielle | mesures CPU Haswell, pas GPU |

---

## 5. Où ça vit déjà dans le dépôt

| Thème du papier | Implémentation réelle dans le repo |
|---|---|
| XENO BF16 lossless | `xeno_py/`, `core/xeno_cross.h` |
| XPv4 bornes duales / L3 | `core/xpv4/`, `papers/XPv4.md`, `real-kv-validation/` |
| Top7-3Bit / Top15-4Bit GPU | `core/cuda/`, `papers/notebooks/XENOCLEAN_T4_2026-12-04.ipynb` |
| Kulisch / Freivalds / phi32 | `usecases/xeno_bucket/`, `usecases/e8_xeno.py` |
| Hölder KV / wave3d | `core/cuda/xeno_holder_kv.cu`, `xeno_wave3d.cu` |
| Qwen4-35B-A3B-XENO | `qwen4_xnt.py`, `papers/notebooks/XENO_Qwen4_Weights_T4.ipynb`, `XENO_DGX_Spark.ipynb` |

---

## 6. Ce qui n'est pas prouvé ici

- Les 8 théorèmes de la section 5.1 (absents de la source).
- Les benchmarks GPU (Triton, MLA, VRAM T4/H100) : non exécutés faute de GPU.
- Les `memcmp == 0` / `ASan RC = 0` du papier : déclaratifs, faute de code/logs annexés.
- Les mesures CPU Haswell (M) : non re-exécutées par l'agent.
