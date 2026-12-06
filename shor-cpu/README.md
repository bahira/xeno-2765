# shor-cpu : Shor's algorithm at 3000 logical qubits, executed exactly on a CPU

Private research code. Not for distribution.

Ce dépôt construit, depuis les premiers principes, un moteur CPU qui exécute
**Shor au niveau logique avec 3000 qubits logiques** (module de 999 bits) :
comptage de ressources exact, distribution de mesure exacte au noyau de
Dirichlet près, échantillonnage, fractions continues et récupération des
facteurs. La seule chose que le CPU ne peut pas faire est d'énumérer un ordre
multiplicatif géant, et c'est expliqué précisément plus bas (section « le mur »).

Tout est en C99 + `__int128` (GCC/MinGW), arithmétique multi-précision maison
(32/64-bit limbs, Montgomery), aucune dépendance.

## 1. Premiers principes

Shor (order finding) = estimation de phase quantique de la permutation
`U|y⟩ = |a·y mod N⟩` sur le registre de travail, avec un registre de phase de
`m = 2n` qubits (`n = bitlen(N)`). Après exponentiation modulaire :

```
|ψ⟩ = (1/√M) Σ_{x=0}^{M-1} |x⟩ |a^x mod N⟩,   M = 2^m
```

La clé : cette fonction n'est pas quelconque. `x -> a^x mod N` est un
homomorphisme de groupe de noyau `r = ord_N(a)`. Pour chaque `y` de l'orbite,
les `x` tels que `a^x = y` forment **un coset** `x0 + j·r`. La matrice de
densité réduite du registre de phase est donc un mélange de `r` distributions
uniformes sur des progressions arithmétiques.

La QFT inverse d'une progression arithmétique est une **série géométrique
fermée** :

```
S_J(φ) = Σ_{j<J} e^{2πi j φ} = e^{πi(J-1)φ} sin(πJφ)/sin(πφ),   φ = frac(k r / M)
```

d'où la probabilité exacte de mesurer `k` :

```
P(k) = (1/M²) [ (r-c)·|S_J|² + c·|S_{J+1}|² ],   J = ⌊M/r⌋,  c = M mod r
```

C'est cette formule, calculée en arithmétique entière exacte (phases mod `2^m`
avec des entiers de 2000 bits) puis évaluée en long double, que l'engin utilise
pour **n'importe quelle taille de registre**, sans jamais matérialiser `2^m`
amplitudes.

## 2. Les trois couches

| couche | fichier | nature |
|---|---|---|
| vérité terrain | `shor.c: sv_shor_dist` | vecteur d'état complet `2^(3n)` amplitudes, FFT radix-2, seulement pour `n ≤ 7` |
| moteur logique exact | `shor.c: qft_prob / qft_sample` | formule fermée ci-dessus, big-int, pour tout `n` |
| post-traitement | `shor.c: cf_convergents / shor_try_split` | fractions continues sur `k/M`, `gcd` avec Montgomery |

La preuve de la couche 2 est une **égalité numérique** avec la couche 1
(section 4), pas une affirmation.

## 3. Convention de qubits

`3n + 3` qubits logiques : registre de phase `2n`, registre de travail `n`,
3 ancillas. Pour `Q = 3000` : `n = 999`, module de 999 bits. C'est la
convention standard (Beauregard) ; les chiffres de ressources sont donnés plus
bas pour contexte.

## 4. Ce qui est vérifié (exécutable ici)

`verify.exe` compare, pour 8 paires `(N,a)`, la distribution exacte du moteur
à la distribution du vecteur d'état complet, et factorise `N` avec le pipeline
complet :

```
N=15 a= 7 r= 4 M=  256: max|P_sv-P_oracle| = 0.000e+00 | factor OK  : 3 x 5 = 15
N=21 a= 2 r= 6 M= 1024: max|P_sv-P_oracle| = 2.400e-13 | factor OK  : 7 x 3 = 21
N=21 a= 5 r= 6 M= 1024: max|P_sv-P_oracle| = 2.400e-13 | factor retry: 0 x 0 = 0
N=33 a= 5 r=10 M= 4096: max|P_sv-P_oracle| = 4.485e-11 | factor OK  : 11 x 3 = 33
N=35 a= 3 r=12 M= 4096: max|P_sv-P_oracle| = 2.556e-14 | factor OK  : 7 x 5 = 35
N=39 a= 7 r=12 M= 4096: max|P_sv-P_oracle| = 2.556e-14 | factor OK  : 3 x 13 = 39
N=55 a=13 r=20 M= 4096: max|P_sv-P_oracle| = 2.244e-11 | factor OK  : 11 x 5 = 55
N=77 a= 5 r=30 M=16384: max|P_sv-P_oracle| = 1.495e-11 | factor OK  : 11 x 7 = 77
ALL CHECKS PASSED
```

- « retry » = `a^(r/2) ≡ ±1`, cas connu où Shor doit changer de base.
- Le résidu `~1e-11` est l'arrondi FFT double de la vérité terrain ; la formule
  elle-même a été contrôlée à `1.5e-60` en arithmétique exacte (mpmath).
- `bn` est vérifié contre Python sur 280 cas aléatoires (`check_bn.py`).
- L'échantillonneur exact (`qft_sample`) est vérifié de bout en bout : pour
  `N = 21, 33, 77, 55`, l'échantillonnage → fractions continues → `gcd`
  factorise `N` (`t_sample.c`, « SAMPLER OK »).

## 5. Le run 3000 qubits

Sortie complète dans `results3000.txt` (machine : 2 cœurs, Windows, MinGW gcc) :

```
=== SHOR ON CPU: 3000 LOGICAL QUBITS (n=999) ===
modulus N (999 bits) = p*q
[engine] period r = a^x mod N orbit = 30030 (enumerated in 0.053 s, 30030 mulmods)
[engine] M = 2^1998, J = floor(M/r), c = M mod r = 21904
[engine] 9 sample(s), exact sampling + continued fractions + gcd in 60.098 s
FACTORS FOUND: bccf3040a2fb...  x 9594bd46c770...
  product == N: YES
  factors == {p,q}: YES
```

- Le moteur ne reçoit que `(N, a)` : l'ordre est trouvé par l'énumération de
  l'orbite, la mesure par la distribution exacte, les facteurs par fractions
  continues + `gcd`.
- Instance construite avec `p, q ≡ 1 (mod 30030)` et `a` d'ordre 30030 (le
  test-case a donc un ordre énumérable ; c'est la seule chose choisie).
- Ressources : 3000 qubits logiques, ~2.0e9 Toffolis, ~1.4e10 T, estimation
  surface code (d=27) ~1.3e7 qubits physiques.

## 6. Le mur, honnêtement

Une simulation exacte doit connaître `r`. Le moteur l'obtient en énumérant
l'orbite `x -> a·x mod N` (c'est la copie classique de l'exponentiation
modulaire quantique). Cela marche tant que `r` est petit. Pour un semi-premier
générique de 999 bits, `r ~ 2^500` : aucun ordinateur classique ne peut
énumérer cela, et c'est exactement pourquoi Shor sur machine quantique a un
intérêt. L'engin est exact sur *toute* instance dont l'ordre est énumérable ; il
n'affirme rien au-delà.

## 7. Build & run

```
gcc -O2 bn.c shor.c verify.c      -o verify.exe      -lm && ./verify.exe
gcc -O2 bn.c shor.c t_sample.c    -o t_sample.exe    -lm && ./t_sample.exe
gcc -O2 bn.c shor.c engine3000.c  -o engine3000.exe  -lm && ./engine3000.exe
gcc -O2 bn.c selftest.c           -o selftest.exe    && ./selftest.exe > cases.txt && python check_bn.py cases.txt
```

`build.ps1` fait tout d'un coup (MinGW gcc sous Windows).
