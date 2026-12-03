# XENO × llm.asm — conteneurs BF16 sans perte dans le moteur NASM

Greffe XENO sur [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) `00-engine`
(établie et testée contre `cb3d23cc96f0e5e1274bc9c92691125b34b912f4`), dans le style du
projet : NASM pur, zéro libc, syscalls bruts, binaires statiques.

## Ce que fait la greffe

| Pièce | Rôle |
|---|---|
| `xeno_unwrap.asm` | `xeno_unwrap(base, taille, limite)` : un conteneur **XNF2** (v7 BF16) devient les octets d'origine dans un mapping anonyme. Tout autre fichier (GGUF, `.asmbin`) passe tel quel. L'en-tête, la table d'offsets, l'en-tête de chaque bloc et les index d'exception sont **tous** validés, parce que le décodeur bloc n'en vérifie aucun. `limite>0` ne décode que le préfixe. |
| `../../osfs/asm/xeno_v7_dec_nasm.asm` | décodeur bloc v7 AVX2 `vpshufb`, bit-exact vs C |
| `llm.asm-xeno.patch` | `gguf_loader.asm` : **type GGUF BF16 (30)**, matrices (codec `pack_bf16_row`, même format runtime Q8-interleavé que F16/F32) et normes (BF16→F32 exact) · `gpu_model.asm` : `xeno_unwrap` juste après le `mmap` du modèle · CLI `llm-asm` : `inspect` / `vram-plan` / `run` acceptent un XNF2, en ne décodant que les 64 premiers MiB (en-tête et répertoire) · pilote de test CPU : mode `u` (dump de l'image déballée) |
| `apply.sh` | applique le patch et copie les sources NASM et les tests dans un checkout llm.asm |
| `build_nasm.sh` | compile NASM 2.16.03 sans autotools (Makefile et `config.h` instanciés à la main) |

```bash
xenofs_pack model-bf16.gguf model-bf16.gguf.xnf2 -v7     # ~75,8 % de la taille
integrations/llm.asm/apply.sh ~/llm.asm && make -C ~/llm.asm/00-engine
llm-asm inspect   model-bf16.gguf.xnf2                    # sortie identique au GGUF
llm-asm vram-plan model-bf16.gguf.xnf2 --context 8192     # idem
asm-llm-gpu model-bf16.gguf.xnf2 ...                      # loader : décodage puis staging natif
```

## Vérifié (`tests/llmasm_xeno_test.sh`, 8/8, sans GPU)

- **Décodeur v7 NASM** : bit-exact vs C intrinsics, ~6,7–6,9 GB/s par cœur. C'est la première vérification réelle du port NASM.
- **`xeno_unwrap`**, 80 contrôles :
  - 6 géométries × 10 limites : bloc exact, bloc partiel, `shift=1`, 1 mot après un bloc, exceptions v7 ;
  - 18 corruptions ciblées rejetées ;
  - fuzz de 600 à 800 mutations : **0 crash**.
- **Loader** : sur qwen3 (normes q/k, tied) et llama (untied, réordonnancement q/k), en `direct 0/1` :
  - l'image GPU native d'un **GGUF BF16** est identique octet par octet à celle du même modèle en **F32** (le chemin F32 upstream sert d'oracle) ;
  - l'image d'un **XNF2** est identique à celle du BF16 ;
  - la taille planifiée est identique ;
  - le mode `u` restitue le GGUF original.

  Le test détecte bien 3 mutations volontaires du code.
- **CLI** : `inspect` et `vram-plan` (y compris multi-cartes) donnent la même sortie sur GGUF et XNF2. `run` transmet le conteneur. Un conteneur corrompu, ou un en-tête de plus de 64 MiB, produit une erreur propre (exit 1).
- **Non-régression upstream** :
  - `make test-gguf-cpu` : 14 comparaisons octet par octet + 3 entrées malformées ;
  - `make test` CLI : 17 tests, dont 2 skips qui dépendent de l'environnement ;
  - moteur `asm-llm-gpu` complet lié statiquement, sans INTERP.
- **1 GiB de BF16** : déballage en ~0,5 s (~2 GB/s, mono-thread), bit-exact.

## Limites honnêtes

- **Pas de test sur GPU** : ce sandbox n'a pas de RTX 3090. Côté GPU, rien ne change, puisque les octets remis au staging sont identiques. L'inférence BF16 passe par le format runtime Q8 existant (requantification, comme pour F16/F32 upstream). C'est la VRAM qui est concernée, pas la qualité du conteneur, qui reste sans perte.
- **RAM au chargement** : le modèle déballé occupe un mapping anonyme. Il n'y a pas de streaming bloc par bloc vers le staging : ce serait l'étape suivante, en réutilisant le mode `limite`.
- **Formats** : seul XNF2 est pris en charge. XN2G (générique, modes entropiques en C) n'est pas porté en NASM. Pour Q4_K/Q8_0, le gain XENO est faible (cf. `docs/XENO_OS_llm_asm.md` §3).
- **UEFI / bare-metal** : la même routine est utilisable (aucune dépendance OS hors `mmap`/`munmap`, à remplacer par l'allocateur EFI), mais ce n'est pas branché.
- **Port multi-arch et qwen35-moe** : non patchés (même point d'insertion après `sys_mmap_file`).
