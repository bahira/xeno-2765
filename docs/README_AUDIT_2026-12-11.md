# Audit README + page GitHub — 2026-12-11

Objectif : un agent qui lit le README ou `index.html` a conclu que XENO est
« seulement un codec BF16 + inference », sans support GLM, sans chemin Arm64,
et que `.xnt` ne peut pas redevenir du safetensors. Cet audit sépare ce qui est
**vrai** de ce qui était **mal documenté**, puis liste les corrections.

Méthode : lecture du code et des docs du dépôt, `grep` sur les fonctionnalités
contestées, vérification de l'existence de tous les liens Markdown du README.
Aucun chiffre nouveau n'a été inventé ; rien n'a été benchmarké à nouveau.

---

## 1. Ce que l'agent a dit correctement (rien à corriger)

| Affirmation de l'agent | Vérification | Verdict |
|---|---|---|
| Pas d'abliteration | aucune occurrence d'abliteration dans le code ; seuls les catalogues d'API mentionnent un service externe du même nom | **VRAI** |
| Ne produit pas d'EXL3 `mul1` | EXL3 n'apparaît que comme inspiration dans `benchmarks/RESULTS_WHT.md` et `bench_wht_codec.py` | **VRAI** |
| Pas de support GLM-5.3 démontré | aucune intégration GLM dans `integrations/` ; GLM n'apparaît que dans des listes de modèles d'API | **VRAI** |
| ExLlamaV3 ne lit pas `.xnt` directement | `.xnt` est le conteneur maison `XNT1` | **VRAI** |
| Les chemins optimisés sont x86 AVX2/AVX-512 | `core/xeno_cross.h`, `core/bf16/xeno_bf16_v3.c` | **VRAI pour les noyaux optimisés** |
| ~72,5 % de la RAM BF16 | `72.54 %` est bien le chiffre RAM live (le stockage disque est `66.40 %`) | **VRAI** |
| Un checkpoint énorme ne tient pas grâce au ratio | 72,5 % reste un gain de ~1,4×, pas un gain de 4× | **VRAI** |

## 2. Ce qui était absent ou périmé dans le README

1. **Le chemin Arm64 / DGX Spark n'était pas visible.** Il n'apparaissait qu'à la
   ligne « Layout ». Or `core/xeno_cross.h` et `xeno_py/xeno_py/v7.py` ont un
   fallback scalaire sélectionné automatiquement sur Arm64, et
   `recipes/dgx-spark/README.md` documente la recette. L'agent en a conclu, à
   tort, que rien ne tourne sur le Spark.
2. **`.xnt` → safetensors n'était pas documenté dans le README.** La commande
   `python qwen4_xnt.py unpack --shards 1-33` existe (`unpack_shard`, `parse_shards`),
   et elle est décrite dans `qwen4-xeno-readme.md` §7 et la recette DGX Spark.
   L'agent a donc dit qu'il faudrait « décoder tout en safetensors » sans savoir
   que c'est déjà fourni.
3. **Aucune section « périmètre / non-objectifs ».** Rien ne disait explicitement
   que XENO n'est ni un quantizer, ni un outil d'abliteration, ni un producteur
   EXL3, ni une intégration GLM. Un lecteur externe doit pouvoir le lire en 30 s.
4. **Portée des modèles absente.** Les checkpoints démontrés de bout en bout sont
   `Qwen2.5-0.5B` et `Qwen4-35B-A3B`. La distinction avec les tests de shape
   `llama.cpp` / `llm.asm` (Qwen2.5/Qwen3/Llama GGUF) n'était pas faite.
5. **Portée GPU absente.** Les 6 noyaux CUDA visent `sm_75+` (T4 validée) ;
   `sm_121` (DGX Spark) n'est pas couvert par les runs publiés.

## 3. Incohérences constatées (non corrigées : elles demandent une décision)

| Élément | Valeurs trouvées |
|---|---|
| Version du projet | README : `v0.9.1` et `v0.9.1.2` ; `pyproject.toml` : `0.9.0` ; `bindings/python/xenocodec/__init__.py` : `0.9.0` ; `qwen4-xeno-readme.md` : `v0.9.2` |
| Version CMake | `project(xeno_spear_v3 VERSION 3.0.0)` (schéma différent) |
| « 7/7 Workflows » | il y a 4 fichiers de workflow ; `ci.yml` (3 jobs) + `ci-xeno-spear.yml` (4 jobs) = 7 jobs CI. `publish-pypi.yml` et `gemini_bridge.yml` sont manuels. La formulation « 7/7 Workflows » est donc imprécise : ce sont 7 **jobs** sur 2 workflows. |
| Badge `x86_64 asm` | vrai pour les noyaux optimisés, mais laisse penser qu'Arm64 n'est pas supporté |

**Décision du 2026-12-11 :** le dernier tag git est `v0.9.1`, donc c'est la
version canonique. `pyproject.toml` et `xenocodec.__init__` sont passés de
`0.9.0` à `0.9.1`, et le README / la carte HF / `index.html` ont été alignés.
Les mentions restantes de `0.9.0` désignent le dernier wheel publié, pas une
version du code.

## 4. Corrections appliquées

### `README.md`
- Nouvelle section **« Scope: what XENO is (and is not) »** avant les cas d'usage :
  lossless vs quantizer, pas d'abliteration, pas d'EXL3 `mul1`, modèles démontrés,
  `.xnt` non standard, portabilité CPU/GPU, et ce que signifie le gain mémoire.
- Section **Streaming `.xnt`** : ajout de la commande `unpack` vers safetensors.
- Paragraphe **validation rigs** : ajout du chemin scalaire Arm64 (DGX Spark /
  Grace), de l'absence de NEON et de la non-validation `sm_121`.

### `index.html` (page GitHub)
- Nouvelle section **« Scope & compatibility »** avec 5 entrées : lossless,
  modèles, `.xnt`, portabilité CPU, portabilité GPU.

## 5. Risques résiduels / non vérifié

- Je n'ai pas relancé les builds ni les benchmarks ; les chiffres cités sont ceux
  du dépôt.
- La vitesse du chemin scalaire sur GB10 n'est pas mesurée dans le dépôt.
- Les noyaux CUDA n'ont pas été testés sur `sm_121` ; la recette DGX Spark repose
  sur vLLM pour le serving, pas sur ces noyaux.
- La version correcte du projet reste ambiguë (voir §3).
