# Gemini Bridge — GitHub Actions ↔ Google Sheets

Pont de supervision entre le repo `bahira/xeno-2765` et un Google Sheet de
« Mission Control ». Chaque run d'une tâche GitHub Actions renvoie son statut
et son log à un script **Apps Script**, qui écrit la ligne correspondante dans
le Sheet (`Result_Log` / `Bridge_Outputs`) et dépose le log en pièce jointe sur
Drive.

```
workflow_dispatch (job_id, task, args)
        │
        ▼
 GitHub Actions  ── POST JSON ──►  Apps Script doPost  ──►  Google Sheet + Drive
 (gemini_bridge.yml)               (WEBHOOK_SECRET)         (Result_Log)
```

## Tâches disponibles

| `task` | Ce qu'il fait | Coût |
|---|---|---|
| `ping` | N'écrit qu'un message de test : valide la boucle de callback sans lancer de vrai job. | ~30 s |
| `hf_audit` | Vérifie que les 33 shards `.xnt` sont publiés sur le repo HF. | ~1 min |
| `hf_verify_shard` | Télécharge 1 shard `.xnt`, le décompresse, compare (`0 mismatches` attendu). `args` = numéro de shard (défaut 33). | ~2 min |
| `hf_pack_shard` | Recomprime et republie 1 shard sur le repo HF (nécessite le secret `HF_TOKEN`). `args` = shard ou plage. | ~3 min |
| `xeno_ci` | Installe `./xeno_py`, lance `pytest xeno_py/tests` + le script de parité scalaire/AVX2. | ~2 min |

Lancer :

```bash
gh workflow run "Gemini Bridge" -R bahira/xeno-2765 --ref main \
  -f job_id=JOB-011 -f task=ping
```

## Secrets GitHub requis

| Secret | Rôle |
|---|---|
| `GEMINI_BRIDGE_URL` | URL `/exec` du déploiement Apps Script. |
| `GEMINI_BRIDGE_SECRET` | Doit être identique à la propriété de script `WEBHOOK_SECRET`. |
| `HF_TOKEN` | Uniquement pour `hf_pack_shard` (écriture sur le repo HF). |

## Contrat Apps Script (côté Google)

Le `doPost` reçoit un JSON `{secret, job_id, status, run_url, log, file_name,
file_mime, file_b64}`. Pour que le runner sache que l'écriture a réussi, **chaque
chemin de sortie doit retourner un `ContentService` JSON contenant `"ok": true`** :

```javascript
return ContentService
  .createTextOutput(JSON.stringify({ ok: true, job_id: body.job_id, status: finalStatus }))
  .setMimeType(ContentService.MimeType.JSON);
```

Le workflow vérifie cette réponse : s'il ne reçoit pas `{ok:true}`, il affiche un
**warning** (le job reste vert, car l'écriture dans le Sheet a souvent bien eu
lieu avant un `return` manquant). S'il n'arrive pas à joindre l'URL après 3
tentatives, il affiche une **error** et le job passe au rouge.

## Dépannage : « Page Not Found »

Si la réponse du callback est une page HTML `Page Not Found` de Google Drive au
lieu d'un JSON, c'est que le `doPost` **ne retourne rien sur le chemin succès**
(il écrit dans le Sheet puis sort sans `return`). Apps Script renvoie alors une
redirection 404. Les données sont quand même écrites — c'est cosmétique, mais le
warning le signale.

Correctif : ajouter un `return ContentService...JSON` à la fin du chemin succès
et un `catch (err)` qui retourne aussi du JSON. **Après modification, il faut
créer une NOUVELLE VERSION du déploiement** (Déployer → Gérer les déploiements →
crayon → Version : Nouvelle version), sinon l'URL `/exec` continue de servir
l'ancien code.

Test de la boucle sans risque : `task=ping` avec un `job_id` existant.