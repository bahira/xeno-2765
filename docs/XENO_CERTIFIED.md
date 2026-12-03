# Plans certifiés & rotation sans libm

Deux expériences issues de l'analyse des papiers *Proof Elasticity* / *Learning to
Prove* (certificats de décision sur observations partielles) et *Global bounds for
unitary phase-derivative approximation* (approximant rationnel unitaire de exp).

Tout est reproductible :

```bash
python usecases/cert_tiers.py      # plans BF16 certifiés
python usecases/rope_rational.py   # erreur de phase par degré (double + Q31)
gcc -O2 -mavx2 usecases/rope_rot.c -o rope_rot -lm && ./rope_rot   # coût C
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

| Jeu | pair | all | uniform | smart (négatif) |
|---|---|---|---|---|
| Digits (K=10, d=64) | **18,13 / 70 (25,9 %)** | 24,27 (34,7 %) | 32,88 (47,0 %) | 65,31 (93,3 %) |
| Synthétique sparse | **16,88 / 56 (30,1 %)** | 22,09 | 32,48 | 51,66 |
| Synthétique diffuse | **23,06 / 56 (41,2 %)** | 27,61 | 34,72 | 52,39 |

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

## Limites

- Le sampling par enveloppe sur un lm_head compressé (paper *Vocabulary Horizon*)
  n'a pas été expérimenté : il demande de vrais hidden states, pas des proxies.
- La rotation n'a pas encore été portée en NASM dans `llm.asm`.
- Les expériences de tête utilisent Digits (petit, une seule répartition) ; les
  chiffres ne sont pas des garanties sur un vrai vocabulaire.
