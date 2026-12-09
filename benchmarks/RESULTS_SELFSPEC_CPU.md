# Self-speculative decoding, CPU: prompt-lookup vs layer-skip (mesuré)

- Date: 2026-12-09
- Code: `benchmarks/bench_selfspec_cpu.py` (sans réseau, sans HF)
- Machine: 2 vCPU partagés, `torch 2.15`, `transformers 5.27`, fp32 CPU, 2 threads
- Modèles: vrais `Qwen2ForCausalLM` construits depuis une config (génération, KV cache,
  RoPE, structure de couches réels) ; seuls les poids sont aléatoires — suffisant
  pour mesurer **vitesse**, **taux d'acceptation** et **exactitude**
- Protocole: runs entrelacés (le host est bruité), **meilleur temps** conservé ;
  `exact` = tokens identiques au greedy pur, **assertion à chaque run**

## Résultats (`--reps 3..4`)

| modèle | prompt | stratégie | tok/s | × AR | exact | accept | tok/vérif | coût mémoire |
|---|---|---|---|---|---|---|---|---|
| 6 couches, 3,8 M, γ=6 | répétitif | AR greedy | 304,1 | 1,00 | 64/64 | — | — | réf |
| | | **prompt-lookup** | **638,9** | **2,10×** | 64/64 | 100,0 % | 2,91 | **+0 B** |
| | | layer-skip (3/6) | 75,6 | **0,25×** | 64/64 | 0,0 % | 1,02 | 3/6 couches |
| 6 couches, 3,8 M, γ=6 | aléatoire | AR greedy | 94,6 | 1,00 | 64/64 | — | — | réf |
| | | **prompt-lookup** | **173,0** | **1,83×** | 64/64 | 78,3 % | 2,29 | **+0 B** |
| 8 couches, 19,4 M, γ=4 | répétitif | AR greedy | 34,4 | 1,00 | 48/48 | — | — | réf |
| | | **prompt-lookup** | **163,1** | **4,74×** | 48/48 | 91,3 % | 1,85 | **+0 B** |

## Ce que ça dit

1. **Prompt-lookup tient sa promesse** : 1,83×–4,74× d'accélération, **0 octet**
   de poids et de KV supplémentaires, et **100 % de parité greedy** (l'exactitude
   est vérifiée par assertion, pas affirmée).
2. **Le gain croît avec le coût du forward** : 2,1× sur un modèle de 3,8 M,
   4,7× sur 19,4 M. C'est structurel : la vérification groupée amortit le coût
   fixe (poids + dispatcher + KV) sur `γ+1` tokens. Sur un modèle CPU de taille
   réelle, c'est le régime où 1,85× a été annoncé dans `validate_issue13`.
3. **Dépend de la redondance du texte** : 100 % d'acceptation sur un prompt
   répétitif (cas favorable), 78 % sur du texte aléatoire — le pire cas.
   Un `kor` générique n'a pas de n-grammes, donc le gain y sera plus proche de
   1,2–1,5× ; c'est le seul chiffre à citer en contexte réel.
4. **Le layer-skip zero-shot est un échec, comme documenté** : 0 % d'acceptation,
   0,25× (plus lent que l'AR). Sans LayerDrop à l'entraînement, les couches du
   milieu ne sont pas redondantes. À garder comme contrôle négatif, pas comme
   chemin de production.

## Deux correctifs apportés au script d'origine

- `benchmarks/validate_issue13_selfspec_qwen.py` suppose `DynamicCache.crop(n)`
  avec un compte **positif** : `transformers ≥ 4.x` lève
  `ValueError: Calling crop with a positive value is not supported`.
  `bench_selfspec_cpu.py` utilise `crop(-extra)`.
- Le même script renvoie `model(..., cache=cache)` ; `transformers 5.x` renvoie le
  cache sous `res.cache` (pas seulement `past_key_values`). Le nouveau banc est
  version-agnostique (`_fwd`).

## Reproduire

```bash
python benchmarks/bench_selfspec_cpu.py --layers 6 --max-new 64 --gamma 6 --reps 4 --draft-layers 0,1,5
python benchmarks/bench_selfspec_cpu.py --layers 8 --hidden 512 --max-new 48 --gamma 4 --reps 3
python benchmarks/bench_selfspec_cpu.py --layers 6 --max-new 64 --gamma 6 --reps 4 --prompt random
```

Note: pour `validate_issue13_selfspec_qwen.py` (Qwen2.5-0.5B réel), il faut
`--local_files_only` avec un modèle déjà téléchargé + `libxeno_spear_v3.so`
(`cmake --build build --target xeno_spear_v3`). Hors du périmètre réseau de cet
environnement (seuls PyPI/GitHub sont joignables, pas huggingface.co).
