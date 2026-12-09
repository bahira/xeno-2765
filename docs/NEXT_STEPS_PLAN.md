# Next steps — état vérifié (2026-12-09)

Ce fichier remplace le plan du 2026-12-08. Toutes les lignes ci-dessous ont été
vérifiées contre `origin/main` (`4806862`), l'API GitHub (issues + milestones) et
des mesures locales refaites aujourd'hui. Règle inchangée : GPU-free d'abord,
chaque affirmation mesurée, bandes plutôt que points, commit + push par résultat.

## 0. Instantané vérifié

Issues **ouvertes : 2**, toutes deux bloquées par du matériel ou des droits que le
sandbox n'a pas :

| issue | blocage |
|---|---|
| #10 Windows ProjFS VFS | droits admin + `projectedfslib.h` |
| #11 shader WGSL Top7 GEMV | GPU réel (pas d'émulateur représentatif) |

Les milestones M1/M2/M3 ne portent plus d'issue ouverte : #20, #21, #22, #23, #24,
#25, #27 ont été traités et fermés (voir le tableau « résultats mesurés » du
`README.md`, qui cite les commits). Il n'y a **aucune PR ouverte**.

## 1. Ce qui a changé depuis le plan précédent (tous ces points sont clos)

| point du plan 08/12 | état réel |
|---|---|
| Phase A : fermer #20/#22/#24 avec leurs mesures | **fait**, fermées |
| B1 #23 mmap XPv4 8M | **fait**, fermée |
| B2 #21 Dinkelbach + bornes duales | **fait**, fermée (parité mesurée dans `tests/test_xeno_py_xpv4.py`) |
| B4 #25 tokens/s llama.cpp | **fait**, fermée |
| Publier le modèle HF (#29) | **fait**, fermée |
| CI : roundtrip dans tous les jobs (#8) | **fait** — `pytest tests/` (19) + `xeno_py/tests` (9) tournent en CI depuis `4806862` |

## 2. Corrections apportées le 2026-12-09 (PR #38)

1. **13 tests n'étaient lancés par aucun job CI** (`test_qwen4_xnt_stream.py`,
   `test_xeno_inf.py`). Un step `pytest tests/` + `pytest xeno_py/tests` les exécute ;
   le job PyTorch n'installait même pas `pytest` (corrigé).
2. **`pytest tests/` ne collectait rien** depuis la racine : `tests/make_corpus.py`
   est un script (chemin `C:\Python310` codé en dur) → `python_files = ["test_*.py"]` ;
   et `import xeno_py` résolvait le dossier *externe* du repo comme namespace
   package → `conftest.py` place `xeno_py/` en tête de `sys.path`.
   Résultat mesuré : `28 passed in 2.91s` (avant : 1 erreur de collecte, puis 6
   échecs).
3. **Le wheel Linux ne contenait aucune bibliothèque** (seulement
   `xeno_core.dll`) : `import xeno_py` compilait le codec avec gcc à l'exécution
   et échouait sans compilateur. `xeno_py/setup.py` compile `xeno_cross.h` en
   `libxeno_core.so` au build ; vérifié en venv propre sans gcc ni torch :
   round-trip bit-exact, ratio 80.22 %.
4. **PyTorch n'est plus obligatoire** pour `import xeno_py` (il l'est resté pour
   `XenoInfLinear`/`replace_linear_with_xeno`, avec une `ImportError` explicite et
   l'extra `xenocodec[torch]`).

## 3. Ce qui reste, par ordre de valeur

### 3.1. Décodeur `v7e` — le seul vrai goulot (priorité haute, non résolu)

Mesures faites (`benchmarks/bench_v7e_decode.c`, 64 MiB, 2 threads, `memcmp == 0`) :

| donnée | ratio | mode | décodage GB/s |
|---|---|---|---|
| gaussienne (14 exposants) | 74.02 % | v7e | **0.32–0.35** |
| asymétrique (3 exposants) | 60.13 % | v7e | 0.33 |
| bruit (échappement raw) | 100.02 % | raw | **18–28** |
| gaussienne, 1 thread | 74.02 % | v7e | **0.16–0.17** |

Le rapport 0.33 GB/s vs 27 GB/s **sur le même buffer** dit où est le coût : le
range-decoder scalaire, pas la bande passante mémoire. Trois réécritures ont été
essayées (une division par symbole, normalisation en une passe, 2 symboles par
itération, suppression de la copie intermédiaire nib+mantisse) : **toutes plus
lentes** (378–414 ms contre 195–199 ms) et **non bit-exactes**. Conclusion
honnête : la suppression de la copie n'est pas un levier, et le gain suivant
demande une autre attaque (décodage interleaved 2 flux indépendants, ou table
`(code, range) -> symbole` précalculée par bloc). À reprendre avec un profileur
(`perf stat` : IPC et dépendances de branche), pas à l'aveugle.

Le décodeur est maintenant sous surveillance de régression en CI
(`--assert-exact`) : aucun gain de vitesse ne peut être mergé si l'exactitude
casse.

### 3.2. `docs/NEXT_STEPS_PLAN.md` (fait ici)

### 3.3. Wheel macOS / arm64

Le hook `setup.py` compile en `-mavx2 -mbmi2 -mfma` : sur Apple Silicon ou un
runner ARM il échouera proprement (avertissement + fallback gcc à l'import), mais
il n'y a pas de build `universal2` testé. Un job CI `macos-latest` serait le
prochain pas si un wheel macOS est visé.

### 3.4. `xeno_py/xeno_py/_build/` reste ignoré par git

`_build/libxeno_core.so` est un cache de compilation local (`.gitignore`), pas un
artefact de distribution : le wheel le reconstruit lui-même. Rien à faire.

### 3.5. Bloqué matériellement

- #10 (ProjFS) : nécessite admin + le SDK Windows.
- #11 (WGSL) : nécessite un GPU réel pour une mesure qui ait un sens.

Ces deux issues resteront ouvertes tant que l'environnement ne change pas ; les
fermer sans mesure serait contraire à la règle « mesuré, pas supposé ».

## 4. Commandes de reproductibilité

```bash
# suite Python complète (28 tests)
python -m pytest tests/ xeno_py/tests -q

# banc du décodeur (bit-exactitude + GB/s)
gcc -O3 -mavx2 -mfma -fopenmp -I core benchmarks/bench_v7e_decode.c -o /tmp/bench_v7e -lm
/tmp/bench_v7e --assert-exact

# wheel autonome
cd xeno_py && python -m build --wheel --no-isolation
python -m venv /tmp/v && /tmp/v/bin/pip install dist/*.whl numpy && /tmp/v/bin/python -c "import xeno_py"
```
