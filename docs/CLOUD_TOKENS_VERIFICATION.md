# Cloud / Infrastructure Token Verification

**Date:** 2026-12-08 · **Source:** `C:\Users\Yuri\Desktop\tokens\` · **Method:** live API calls per token.
Tokens masked (prefix + last 4). Verified = real HTTP call, not assumption.

## Summary

| Service | File | Status | Account / User |
|---|---|---|---|
| HuggingFace | `huggingfaceapi.txt` | ✅ VALID | `ichibanm` (fine-grained token "tete") |
| GitHub | `githubtoken.txt` | ✅ VALID | `bahira` (classic PAT, full scopes) |
| Vercel | `verceltokens.txt` | ✅ VALID | `ichibanmaster999-5725` |
| Cloudflare (4× `cfut_`) | `cloudflaretruworkerapi.txt` | ✅ ALL VALID | Romainabdelaal@gmail.com account |
| Cloudflare (4× `cfat_`) | `cloudflareworkerapi.txt` | ⚠️ WORKS, but NOT user-level tokens | 4 different accounts (see below) |
| ngrok | `ngrokapi.txt` | ⚠️ NOT AN API KEY | agent authtoken only |
| NVIDIA | `nvidiaapitoken.txt` | ✅ VALID | partial model access |

---

## HuggingFace — `hf_DCsH…QvFn` ✅

- **Test:** `GET /api/whoami-v2` → 200.
- **User:** `ichibanm` ("ichiban masta"), free account (`isPro: false`), prepaid billing.
- **Token type:** fine-grained access token, display name **"tete"**, created 2026-06-18.
- **Capabilities (from token metadata):**
  - `repo.content.read`, `repo.access.read`, `repo.write` → read/write repos, gated repos allowed.
  - `inference.serverless.write`, `inference.endpoints.infer.write`, `inference.endpoints.write` → run serverless inference, manage endpoints.
  - `user.webhooks.read/write`, `collection.read`.
- **Limits:** fine-grained scope only (no full-account rights). Free-tier inference rate limits apply (no Pro).

## GitHub — `ghp_Ww2i…Ku1` ✅

- **Test:** `GET /user` → 200; `GET /rate_limit` → scopes header.
- **User:** `bahira` (id 650745). **Note:** different identity from typical gh CLI session — verify before assuming it's "your" main account.
- **Capabilities (classic PAT, very broad):** `repo`, `delete_repo`, `admin:org`, `admin:enterprise`, `admin:public_key`, `admin:repo_hook`, `admin:org_hook`, `admin:gpg_key`, `admin:ssh_signing_key`, `workflow`, `gist`, `notifications`, `project`, `codespace`, `copilot`, `write:packages`, `delete:packages`, `write:discussion`, `write:network_configurations`, `audit_log`, `user`.
  → Full repo control, org admin, Actions workflows, package publish, GPG/SSH key admin.
- **Limits:** 5,000 req/h core REST, 30/min search, 5,000/h GraphQL. Classic token = no expiry unless revoked; treat as super-secret.

## Vercel — `vck_0nCH…5YP` ✅

- **Test:** `GET /v2/user` → 200.
- **User:** `ichibanmaster999-5725` (ichiban.master999@gmail.com), default team `team_3TZuB3XWQic1BJijLhA6lcde`, plan `northstar`, **`limited: true`**.
- **Capabilities:** full REST API for that team — projects, deployments, env vars, domains, logs (subject to plan).
- **Limits:** `limited: true` → free/limited plan: deployment bandwidth/build-minute caps apply. No Pro features.

## Cloudflare — `cloudflaretruworkerapi.txt` (4× `cfut_…`) ✅ ALL VALID

- **Test:** `GET /user/tokens/verify` → all 4 return `status: active`.
- **Account:** all resolve to **Romainabdelaal@gmail.com's Account** (`0b60394f1238fde3c6452c8c3e120f2a`).
- **Capabilities (probed):** Workers scripts list/read ✅ (account currently has 0 scripts), zones list ✅ (0 zones). KV namespaces → **401, no permission**.
- **Limits:** Workers + zones read scope only; no KV, no user-level endpoints. 4 interchangeable tokens — use one, keep rest as backup.

## Cloudflare — `cloudflareworkerapi.txt` (4× `cfat_…`) ⚠️ WORKS, DIFFERENT NATURE

- **Test:** `GET /user/tokens/verify` → all 4 return **401 "Invalid API Token"** (they are NOT user-level tokens). But `GET /accounts` → **200 for all 4** → they are **account-scoped API tokens**, each bound to a different account:

| Token | Account |
|---|---|
| `cfat_Tacq…4230` | Ichiban.master999@gmail.com (`c8ac0e05…a2f6`) |
| `cfat_zA7v…6845` | Pwalan@gmail.com |
| `cfat_hzfP…7f9d` | Pakinamromel6@gmail.com |
| `cfat_3CGr…876d` | Romainabdelaal@gmail.com |

- **Capabilities (probed on Ichiban account):** Workers scripts list ✅ (3 scripts exist: `bai-tg-relay`, `hello-world`, `soul-tg`), KV namespaces ✅ 200, D1 databases ✅ 200.
- **Limits:** account-level only — no `/user`, no `tokens/verify`. Each token = one account; don't mix them up. Workers/KV/D1 deploy rights likely (list confirmed; write not tested to avoid mutating).

## ngrok — `2E3E…FyD5` ⚠️ NOT AN API KEY

- **Test:** `GET https://api.ngrok.com/accounts` → 404; `/tunnels` → 400 with explicit error:
  > `ERR_NGROK_206: The authentication you specified is actually an authtoken. Check your records for an API key.`
- **Verdict:** this is an **agent authtoken** (for `ngrok http` / agent config), **not** a REST API key. It is recognized by ngrok (so likely valid for tunneling), but **cannot** be used against `api.ngrok.com`.
- **Action if API needed:** create an API key at https://dashboard.ngrok.com/api-keys.
- **Limits:** agent authtokens are tied to the agent's account; free plan = 1 online tunnel, random URLs unless reserved domain added.

## NVIDIA — `nvapi-TTmx…sQW` ✅ (partial model access)

- **Test:** `GET https://integrate.api.nvidia.com/v1/models` → 200, full model catalog listed.
- **Inference test (`/v1/chat/completions`):**
  - ✅ `minimaxai/minimax-m3.1-flash` → completion returned.
  - ✅ `mistralai/mistral-large-4-1t-a52b` → completion returned.
  - ❌ `google/gemma-3-4b-it`, `bigcode/starcoder2-15b` → 404 "Function not found for account" → **account does not have access to every listed model**.
- **Capabilities:** OpenAI-compatible chat completions against NVIDIA NIM catalog; streaming, tool calling on supported models.
- **Limits:** free-tier (build.nvidia.com) rate limits; model access is per-account allowlist — probe before relying on a specific model.

---

## Caveats / not verified

- Cloudflare `cfat_` **write** operations (deploy script, KV put) not tested — avoided mutating production.
- GitHub token identity (`bahira`) differs from usual gh CLI user — confirm it's the intended account before scripting against it.
- ngrok authtoken validity for actual tunnel launch not tested (would start a real tunnel).
- NVIDIA per-model access list only spot-checked (2 pass / 2 fail).
