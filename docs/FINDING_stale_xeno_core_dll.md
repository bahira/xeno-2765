# Finding : la DLL `xeno_core.dll` précompilée du dépôt est périmée (Windows)

**Date :** 2026-12-10 · **Statut :** confirmé par mesure

## Symptôme
Décoder un shard publié (`ichibanm/Qwen4-35B-A3B-XENO`) échoue la vérification SHA-256
sur **tous** les tenseurs (`xeno_host.critic_verify` → `ValueError: SHA-256 mismatch`),
alors que le fichier téléchargé est **intact** :

- taille locale = taille HF (`2 544 705 728` octets) ;
- `sha256` local = blob LFS HF (`43afaf0a4222211d…`) → **pas de corruption**.

Le tenseur décodé contient des valeurs astronomiques (`2e37`, `3e35`…) = du bruit.

## Cause racine
`xeno_py/xeno_py/xeno_core.dll` (précompilée, `351 942 B`, datée **2026-12-05**) est chargée
par `v7.py` (`_candidates()` la trouve avant toute compilation). Le shard ayant été publié le
**2026-12-10**, le format produit par le codec courant a divergé de cette DLL.

## Preuve
Recompilation depuis le `xeno_cross.h` actuel, puis décodage du même shard :

```
gcc -O3 -mavx2 -mbmi2 -mfma -shared -fPIC -I xeno_py/xeno_py api.c -o libxeno_fresh.dll -lm
n 160003584 | hash match: True | prem uint16: [16017, 15959, 15676, ...]   (vrais BF16 ~0.3)
FRESH CODEC: 3/3 tenseurs vérifiés
```

Avec la DLL périmée : `0/3` (bruit). Avec le codec recompilé : `3/3` (bit-exact).

## Portée
- **Windows uniquement** : sur Linux/Colab il n'y a pas de `libxeno_core.so` précompilé, donc
  `v7.py` compile depuis la source et le décodage est correct. Les notebooks T4 / DGX Spark
  ne sont **pas** affectés.
- Tout usage local Windows (chargement `.xnt`, `xeno_host`, tests) sur des shards récents est
  affecté tant que la DLL n'est pas régénérée.

## Correctif
Supprimer (ou régénérer) la DLL périmée pour forcer la compilation depuis la source :

```
rm xeno_py/xeno_py/xeno_core.dll xeno_py/build/lib/xeno_py/xeno_core.dll core/xeno_core.dll
# puis import xeno_py : _build() recompile depuis xeno_cross.h
```

Ou garder la DLL mais la recompiler à partir du header courant (voir la commande ci-dessus).
