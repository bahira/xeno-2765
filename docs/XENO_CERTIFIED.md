# Plans certifiés & rotation sans libm

Deux expériences issues de l'analyse des papiers *Proof Elasticity* / *Learning to
Prove* (certificats de décision sur observations partielles) et *Global bounds for
unitary phase-derivative approximation* (approximant rationnel unitaire de exp).

Tout est reproductible :

```bash
python usecases/cert_tiers.py      # plans BF16 certifiés (dont exceptions par poids)
python usecases/qwen_real.py       # lm_head réel de Qwen2.5-0.5B : enveloppe + plans
python usecases/rope_rational.py   # erreur de phase par degré (double + Q31)
gcc -O2 -mavx2 usecases/rope_rot.c -o rope_rot -lm && ./rope_rot   # coût C
nasm -f win64 usecases/rope_rot.asm -o rope_rot.obj               # port NASM
gcc -O2 -mavx2 usecases/rope_rot_nasm.c rope_rot.obj -o rope_rot_nasm -lm && ./rope_rot_nasm
```

## 1. Décodage par plans certifié (`usecases/cert_tiers.py`)

Chaque classe a des poids BF16 découpés en 7 plans de mantisse. Le plan k garde les
k bits hauts ; l'erreur exacte des bits jetés est `eps = (2^(7-k)-1) * 2^(e-127-7)`
(l'exposant est dans le plan haut, donc connu sans décoder la mantisse). Un candidat
`a` est certifié si, pour tout concurrent `j` :

```
L_aj - E_aj > 0   (j < a, strict : le plus petit indice ne peut pas égaler)
L_aj - E_aj >= 0  (j > a, un tie garde a par priorité au plus petit indice)
E_aj = sum_i (eps_a,i + eps_j,i) |x_i|
```

La borne `eps` a été vérifiée exacte contre le modèle BF16 de référence (ratio max
1,0 sur 10 000 poids aléatoires, sous-normaux et 65504 inclus). Toute décision
certifiée doit être l'argmax dense ; 0 désaccord observé.

Résultats, plans de mantisse décodés (0 désaccord, Digits : 629 tests) :

| Jeu | pair | all | uniform | smart (négatif) | exc |
|---|---|---|---|---|---|
| Digits (K=10, d=64) | 18,13 / 70 (25,9 %) | 24,27 (34,7 %) | 32,88 (47,0 %) | 65,31 (93,3 %) | **8,60 (12,3 %)** |
| Synthétique sparse | 16,88 / 56 (30,1 %) | 22,09 | 32,48 | 51,66 | **3,90 (7,0 %)** |
| Synthétique diffuse | 23,06 / 56 (41,2 %) | 27,61 | 34,72 | 52,39 | **13,80 (24,6 %)** |

`exc` décode des **exceptions par poids** au lieu de plans entiers : le format v7 a
déjà une liste d'exceptions par bloc, donc relever un seul poids coûte
`(7 - tier)` bits au lieu de `d` bits pour un plan. Sur la pire paire en échec, on
décode le poids qui retire le plus d'erreur. Gain : ×2 à ×4 de moins que `pair`,
toujours 0 désaccord. Coût honnête : les exceptions sont éparpillées (78 poids sur
640 pour Digits, 505 sur 2048 pour le synthétique diffuse), donc c'est un argument
pour un vrai décodeur par exceptions, pas pour une lecture séquentielle de plans.

Taux certifié à tier uniforme k (Digits) : 15,7 % à k=2, **71,7 % à k=3 (≈ T1 de
`xeno_tristream`)**, 90,1 % à k=4, 96,2 % à k=5, 100 % à k=7. Le plan bas n'est
utile que pour ~28 % des décisions.

Honnête : `pair` (ne relever que la paire candidate / meilleur concurrent) est
quasi optimale parmi les stratégies testées ; un lookahead 1 étape (`pairgreedy`)
ne gagne que 0,1 plane. L'heuristique « relever la classe dont le prochain plan
réduit le plus l'erreur » est un échec (93 % des plans) : elle ignore l'effet sur
la marge elle-même. Le critère de tie-break `≥ 1` du papier vaut pour des marges
entières et échouait à tort sur 1,7 % des exemples en flottant.

## 2. Rotation unitaire sans libm (`usecases/rope_rational.py`, `rope_rot.c`)

`P(iθ)/P(-iθ)` avec `P(z) = 1 + z/2 + Σ c_k z^k` est unitaire par construction :

```
cos + i sin = ((E² - V²) + 2i E V) / (E² + V²),  V = θ O(t),  t = θ²,
E(t) = 1 - c2 t + c4 t² - ...,  O(t) = 1/2 - c3 t + c5 t² - ...
```

Aucun sin/cos, aucune table : des polynômes, des multiplications et une division.
Les `c_k` sont ajustés en minimax (Lawson) sur [0, π] ; le papier borne l'objectif
de dérivée de phase pour cette famille.

| m | erreur de phase | Q31 (int64) | table BF16 |
|---|---|---|---|
| 3 | 7,4e-4 | 7,4e-4 | 1,95e-3 |
| 4 | 6,6e-6 | 6,6e-6 | 1,95e-3 |
| 5 | 3,9e-8 | 3,9e-8 | 1,95e-3 |
| 6 | 1,6e-10 | 2,6e-9 | 1,95e-3 |

En C sur cette machine (MinGW, single core) : m=4 ≈ 56–59 ns, m=6 ≈ 59–62 ns,
contre ≈ 34 ns pour `libm sin+cos` ; le modulo 2π coûte ~8–10 ns. Donc plus lent
que glibc sur x86, mais sans table (0 octet) et 300× plus précis qu'une table BF16
à m=4. L'intérêt réel est pour `llm.asm` (NASM pur, zéro libc), où la comparaison
est contre une table ou un polynôme sin/cos, pas contre glibc.

### Port NASM (`usecases/rope_rot.asm`)

La rotation a été portée en NASM (ABI Windows x64) : `mul` en `imul` + `shrd`
(produit 128 bits exact), `u` en division 128 bits, puis `cvtsi2sd`/`divsd`. Vérifié
contre la référence C avec un harnais (`rope_rot_nasm.c`) :

```
nasm -f win64 usecases/rope_rot.asm -o rope_rot.obj
gcc -O2 -mavx2 usecases/rope_rot_nasm.c rope_rot.obj -o rope_rot_nasm -lm
./rope_rot_nasm
```

Résultat : bit-identique au C (diff max 0,00e+00), erreur 3,03e-9 vs libm,
≈ 107 ns/rotation contre ≈ 100 ns pour la version C et ≈ 35 ns pour `libm sin+cos`.
Donc le NASM ne bat ni le C ni libm : le coût est la division 128 bits (`idiv`),
pas la génération de code. Sa valeur reste l'absence de libc et de table ; pour
l'intégrer à `llm.asm` il faut transposer l'ABI (Linux : rdi, rsi, rdx, rcx, r8, r9).

## 3. Modèle réel : Qwen2.5-0.5B (`usecases/qwen_real.py`)

Vrais hidden states (32 tokens, dernière position, `|h| = 368,9`, entropie du
lm_head 7,42 nats), `lm_head` lié à l'embedding (151936 × 896), blocs de 128.

**Sampling par enveloppe.** L'acceptation exacte par tentative vaut
`Z / (B·Zenv)` avec `Z = Σ_i e^{logit_i - M}` et `Zenv = Σ_b e^{U_b - M}` ; elle se
calcule sans boucler. Coût en tentatives par échantillon :

| Enveloppe `U_b` | tentatives/échantillon | fraction d'un passage complet |
|---|---|---|
| Cauchy-Schwarz `‖h‖·max‖w_i‖` | 4,1e119 | 2,7e114 |
| centrée `h·c_b + ‖h‖·max‖w_i - c_b‖` | 4,2e114 | 2,8e109 |
| max exact du bloc | **29,1** | 1,9e-4 |

Le sampler de rejet est correct : avec le max exact par bloc, 200 000 tirages
passent un χ² à 46,5 pour 50 degrés de liberté (seuil ≈ 80), et les 29,1 tentatives
analytiques égalent les 29,11 mesurées. Mais les bornes bon marché (norme, même
centrée) sont **inutilisables** sur 896 dimensions : l'acceptation est
astronomiquement faible. Conclusion honnête : le sampling par enveloppe ne paie
que si le format compressé stocke une borne serrée par bloc (par ex. un sketch de
rang faible), pas une simple norme.

**Plans certifiés sur une vraie couche** (64 lignes du lm_head les plus probables,
vrai `h`, K=64, d=896) : `pair` décode 243/448 plans (54,2 %), `exc` 205/448
(45,8 %), argmax certifié = dense dans les deux cas. C'est bien moins bon que sur
Digits parce que les logits réels sont serrés : les 64 premiers tokens se
disputent la décision.



- Le sampling par enveloppe ne marche qu'avec une borne serrée par bloc ; les
  bornes bon marché sont intractables (section 3). Un vrai format compressé
  devrait stocker cette borne.
- Le NASM est vérifié en ABI Windows x64 ; l'ABI Linux de `llm.asm` reste à
  transposer, et rien n'a été mesuré dans le moteur lui-même.
- Une seule position / un seul prompt pour le modèle réel ; les chiffres de plans
  certifiés ne sont pas des garanties sur tout un vocabulaire.
