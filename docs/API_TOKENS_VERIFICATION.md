# AI/LLM API Token Verification Report

**Date:** 2026-12-08
**Source:** `C:\Users\Yuri\Desktop\tokens\`
**Scope:** 26 services · 51 tokens
**Method:** Live API calls (models list + minimal authenticated probes). Each `/models` endpoint was also probed **without** a token to confirm whether it is auth-protected — a 200 on a public endpoint does **not** prove a token works, so ambiguous services were re-tested with calibrated valid/invalid tokens.

---

## Summary

| Status | Services | Tokens |
|---|---|---|
| ✅ **Valid** (authenticated, usable) | 17 | 39 |
| ⚠️ **Valid, no credits** (auth OK, balance $0 / HTTP 402) | 4 | 4 |
| ❌ **Invalid / rejected** | 2 | 2 |
| ❓ **Unconfirmed** (could not verify from this environment) | 3 | 6 |

**Legend:** ✅ works · ⚠️ key authenticates but has no balance · ❌ rejected · ❓ inconclusive

---

## Results at a glance

| # | Service | File(s) | Tokens | Status | Evidence |
|---|---------|---------|:------:|:------:|----------|
| 1 | OpenAI | openaitokens.txt | 1 | ✅ Valid | `/v1/models` 200 (auth-required) |
| 2 | Groq | groqnewtokens.txt, groqapitokens.txt | 5 | ✅ Valid | all 5 → 200 (auth-required) |
| 3 | Mistral | mistralapikeys.txt, mistralapikay.txt | 4 | ✅ Valid | all 4 → 200 (auth-required) |
| 4 | Cerebras | cerebrasapi.txt | 4 | ✅ Valid | all 4 → 200 (auth-required) |
| 5 | SiliconFlow | siliconflow.txt | 1 | ✅ Valid | `.com` 200; `.cn` 401 (wrong region) |
| 6 | GMI Cloud | gmicloudapi.txt | 1 | ✅ Valid | `api.gmi-serving.com` 200 (JWT) |
| 7 | Qwen Cloud | qwencloudapitoken s.txt | 4 | ✅ Valid | all 4 → 200 on **intl** endpoint |
| 8 | Bai (b.ai) | baiapikey.txt | 4 | ✅ Valid | all 4 → 200 (auth-required) |
| 9 | Abliteration | abliterationtokens.txt | 1 | ✅ Valid | `api.abliteration.ai` 200 |
| 10 | ZCode (Z.ai) | zcodeqpi.txt | 1 | ✅ Valid | `api.z.ai` 200 (auth-required) |
| 11 | TypeSafe | typesafe.txt | 2 | ✅ Valid | `/v1/models` 200 (403 w/o token) |
| 12 | IAMHC (HCNSec) | iamhctokens.txt | 2 | ✅ Valid | chat → 200 (DeepSeek-V4.1-Flash) |
| 13 | OpenRouter | openrouterapi.txt | 2 | ✅ Valid | `/api/v1/key` 200, free tier |
| 14 | AssemblyAI | assemblyaitokens.txt | 4 | ✅ Valid | 400=auth-OK (invalid key→401) |
| 15 | Jina | jinaiapikeys.txt | 1 | ✅ Valid | embeddings → 200 |
| 16 | AIHubMix | aihubmixapi.txt | 1 | ✅ Valid | invalid→401, real→400/403 (auth OK) |
| 17 | AIML API | aimlapikeys.txt | 1 | ✅ Valid | `/v1/key` 200 (active, chat scope) |
| 18 | DeepSeek | deepseekapi.txt | 1 | ⚠️ No credits | balance $0.00, `is_available:false` |
| 19 | Venice | venice.txt | 1 | ⚠️ No credits | 402 (full-string key; bare→401) |
| 20 | Wafer | waferapikeys.txt | 1 | ⚠️ No credits | chat → 402 |
| 21 | Tinker | tinkertokens.txt | 1 | ⚠️ No credits | 402 (fine-tuning API) |
| 22 | Orca Router | orcaroutertokens.txt | 1 | ❌ Invalid | 401 (token rejected) |
| 23 | SambaNova | sambonovapikeys.txt | 1 | ❌ Invalid | 401 "Incorrect API key provided" |
| 24 | Naraya | narayaapi.txt | 1 | ❓ Unconfirmed | 403 (invalid/restricted or WAF) |
| 25 | ZenMux | zenmuxtokens.txt | 4 | ❓ Unconfirmed | 403 for valid **and** invalid tokens |
| 26 | Account1 | account1.txt | 1 | ❓ Unconfirmed | `pt-` prefix unidentified |

---

## Per-service detail

### 1. OpenAI ✅
- **Token:** `sk-proj-...` (project key). `/v1/models` → **200** (endpoint is auth-protected; 401 without token).
- **Rate limits:** not exposed on `/models`; tier-based on account. No `x-ratelimit-*` headers returned.
- **Models (sample):** `gpt-5-mini`, `gpt-5-nano`, `gpt-5.4`, `gpt-realtime-2.1-mini`, `tts-1`, `omni-moderation`, `gpt-live-transcribe`.
- **Special:** Full GPT family, TTS, realtime audio, vision, moderation.

### 2. Groq ✅ (5/5 tokens)
- **Tokens:** 1 from `groqnewtokens.txt` + 4 from `groqapitokens.txt`. All → **200** (auth-protected).
- **Rate limits:** not exposed on `/models`. Groq free tier is RPM/TPM/DPD-limited per model (see console).
- **Models (sample):** `llama-3.x`, `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `whisper-large-v3`, `qwen/qwen3.8-27b`, `meta-llama/llama-prompt-guard-*`, `allam-2-7b`, `canopylabs/orpheus-*` (TTS).
- **Special:** Ultra-low-latency inference; audio (Whisper STT, Orpheus TTS); JSON mode, tools, structured outputs.

### 3. Mistral ✅ (4/4 tokens)
- **Tokens:** 3 from `mistralapikeys.txt` + 1 from `mistralapikay.txt`. All → **200** (auth-protected).
- **Rate limits:** not exposed on `/models`; tier-based.
- **Models (sample):** `codestral-2508` / `codestral-latest`, plus Mistral large/small families.
- **Special:** Codestral for code, FIM (fill-in-middle), function calling, 256K context.

### 4. Cerebras ✅ (4/4 tokens)
- **Tokens:** 4 × `csk-...`. All → **200** (auth-protected; 403 without token).
- **Rate limits:** not exposed on `/models`.
- **Models:** `qwen-3.8-27b`, `gpt-oss-120b`.
- **Special:** Wafer-scale ultra-fast inference.

### 5. SiliconFlow ✅
- **Token:** `sk-xdwh...`. **Works on `api.siliconflow.com` (200); `api.siliconflow.cn` returns 401** — use the `.com` (international) endpoint.
- **Rate limits:** not exposed on `/models`.
- **Models (sample):** `deepseek-ai/DeepSeek-V4.1-Flash`, `Qwen/Qwen3.8-27B`, `zai-org/GLM-5.3`, `moonshotai/Kimi-K3.1-Pro`, `MiniMaxAI/MiniMax-M3.1-Flash`, `OpenMOSS-Team/MOSS-Image`.
- **Special:** Open-source model hosting, image generation, embeddings.

### 6. GMI Cloud ✅
- **Token:** JWT (`eyJhbGci...`, scope `ie_model`). Endpoint is **`https://api.gmi-serving.com/v1`** (not `api.gmicloud.ai`). → **200** (auth-protected).
- **Rate limits:** not exposed on `/models`.
- **Models (sample):** `deepseek-ai/deepseek-v4.1-flash-1017`, `google/gemini-3.8-flash`, `zai-org/GLM-5.3-Flash` (200+ models, per-user discounts).
- **Special:** Serverless GPU inference, one endpoint for 200+ models.

### 7. Qwen Cloud ✅ (4/4 tokens)
- **Tokens:** 4 × `sk-ws-H.XDIMD*` (workspace-scoped). **Work on `dashscope-intl.aliyuncs.com` (200); the China endpoint `dashscope.aliyuncs.com` returns 401** — use the **intl** endpoint.
- **Rate limits:** not exposed on `/models`.
- **Models (sample):** `qwen4-max`, `qwen4-35b-a3b`, `glm-5.4`, `kimi-k3.1-pro`, `qwen-audio-3.1-realtime-*`, `qwen3.8-omni-flash`, `decision-model`.
- **Special:** Qwen family, multimodal/omni, realtime audio, live translation.

### 8. Bai / b.ai ✅ (4/4 accounts)
- **Tokens:** `sk-...` for accounts **ichiban, pwalan, romain, pakinam**. Service is **b.ai** → `https://api.b.ai/v1`. All → **200** (auth-protected).
- **Rate limits:** not exposed on `/models`.
- **Models (sample):** `minimax-m4`, `glm-5.2`, `gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6.1-terra` (OpenAI/Anthropic/Responses endpoint types).
- **Special:** Multi-model gateway (BANK OF AI), crypto-native payments, agent-to-agent payments.

### 9. Abliteration ✅
- **Token:** `ak_pOQ0...`. **Works on `api.abliteration.ai` (200); `api.abliteration.cc` returns 401** — use `.ai`.
- **Rate limits:** not exposed on `/models`.
- **Models:** `abliterated-model`, `abliterated-model-large` (262K context, bf16).
- **Special:** Uncensored/abliterated models; tools, JSON mode, structured outputs, web search, reasoning.

### 10. ZCode (Z.ai) ✅
- **Token:** `ab78bb02...Spxl6kVkDsRXB2PI` (hex.secret). Endpoint `https://api.z.ai/api/paas/v4`. → **200** (auth-protected).
- **Rate limits:** not exposed on `/models`.
- **Models:** `glm-4.5` → `glm-5.4` (incl. `glm-5.3-flash`, `glm-5.3-flashx`, `glm-5.3-flashx-legal`).
- **Special:** Z.ai GLM coding models; powers the ZCode agentic IDE.

### 11. TypeSafe ✅ (2 tokens)
- **Tokens:** 2 × `apikey_...`. `/v1/models` → **200** with token, **403** without (auth-protected).
- **Rate limits:** not exposed on `/models`.
- **Models:** `jev-latest`, `jev-preview`.
- **Special:** **System One** models — return *typed decisions* (choice/score/confidence), not text. Endpoint `POST /v1/systemone`. ~100× faster than LLMs for routing/ranking.

### 12. IAMHC (HCNSec) ✅ (2 tokens)
- **Tokens:** 2 × `sk-...`. Service is **HCNSec** (formerly IAMHC) → base `https://api.hcnsec.cn` (Anthropic-compatible; do **not** append `/v1` to base). `/v1/models` → 200 with token, 401 without. Chat `POST /v1/messages` with `DeepSeek-V4.1-Flash` → **200**.
- **Rate limits:** not exposed; free-tier service (~$2,000 trial credit per the proxy guide).
- **Models (sample):** `auto`, `DeepSeek-V4.1-Flash`, `glm-5.3`, `glm-5.3-flash`, `kimi-k3`, `kimi-k3.1-pro`, `MiniMax-M3.1-Flash`, `Qwen3-Embedding-8B`, `Qwen3.6-35B-A3B`.
- **Special:** Free/cheap multi-model proxy; OpenAI + Anthropic + Gemini protocols. Note: stale model names (e.g. `glm-4.7`) return 503 — use current IDs from `/v1/models`.

### 13. OpenRouter ✅ (2 tokens)
- **Tokens:** 2 × `sk-or-v1-...`. `/api/v1/key` → **200** for both (distinct user/workspace IDs).
- **Rate limits:** **Both are free-tier.** `free_model_daily_requests`: limit **50/day**, 0 used. No spend limit set (`limit: null`).
- **Models:** 200+ (full catalog at `openrouter.ai/models`).
- **Special:** Unified gateway, free-model daily quota, BYOK support.

### 14. AssemblyAI ✅ (4/4 tokens)
- **Tokens:** 4 × 32-hex. Auth = raw key in `authorization` header (no Bearer). `GET /v2/transcript/{id}` → **400** for all (calibrated: invalid key → **401**, so 400 = auth passed, bad-request on the dummy UUID).
- **Rate limits:** not exposed; concurrency-based on account.
- **Models:** speech-to-text / audio intelligence (no public `/models` list; transcription, dictation, LLM gateway).
- **Special:** STT, speaker diarization, PII redaction, auto-LLM gateway.

### 15. Jina ✅
- **Token:** `jina_110f...`. `POST /v1/embeddings` with `jina-embeddings-v3` → **200**. (Note: model IDs are bare, e.g. `jina-embeddings-v3`, **not** `jina-ai/...`.)
- **Rate limits:** not exposed on `/models`.
- **Models (sample):** `jina-embeddings-v2/v3/v4/v5-*`, `jina-ai/jina-ocr-v1`, `jina-ai/jina-vlm`.
- **Special:** Embeddings, OCR, reranking, vision.

### 16. AIHubMix ✅
- **Token:** `sk-Bgu8...`. `/v1/models` is **public** (200 without token), so validity was calibrated: invalid key → **401**, real key → **400/403** (auth passed; 400/403 = model/permission, not auth).
- **Rate limits:** not exposed on `/models`.
- **Models (sample):** `auto`, `glm-5.4`, `gpt-6.2-astra`, `gpt-6.2-sol`, `qwen4-35b-a3b`, `deepseek-v4.1-flash-1017`, `minimax-m4`, `kimi-k3.1-pro`, `claude-fable-5-2`, `*-free` models.
- **Special:** 500+ model aggregator; has free-tier models (`*-free`).

### 17. AIML API ✅
- **Token:** `9516a6c4...` (32-hex). `/v1/key` → **200**: `disabled:false`, scopes include `model:chat`, `model:image`, `model:audio`, `model:video`, `model:embeddings`, `model:responses`, `model:speech`, `model:ocr`; no expiry. (Chat completions returned 403 — a model/credit/account issue, **not** auth; the key itself is valid.)
- **Rate limits:** `limit: null` (no hard limit reported).
- **Models (sample):** `aimlapi/qwen4-35b-a3b-uncensored`, `minimax/minimax-m4`, `openai/gpt-6.2-astra-healthcare`, `alibaba/happy-wan` (video), `stepfun/step-5`.
- **Special:** Multi-modal (chat/image/audio/video/embeddings), uncensored variants.

### 18. DeepSeek ⚠️ No credits
- **Token:** `sk-108aa...`. `/user/balance` → **200** but `is_available:false`, `total_balance: $0.00`. **Key authenticates but cannot run inference until topped up.**
- **Rate limits:** n/a (no balance).
- **Models:** `deepseek-chat`, `deepseek-reasoner` (standard DeepSeek API).
- **Special:** DeepSeek V3/R1 family; cheap reasoning.

### 19. Venice ⚠️ No credits
- **Token:** the **full string** `VENICE_INFERENCE_KEY_kth9UxXuDgBhEAOnCWOTpMxJ-qpb9w_c71Ycf0M_3K` authenticates → **402** (Payment Required = no credits). Calibrated: the bare `kth9...` portion → **401**, random tokens → **401**. So the key includes the `VENICE_INFERENCE_KEY_` prefix.
- **Rate limits:** n/a (no credits).
- **Models (sample):** `gemini-4-carbon/argon/neon/hydrogen`, `z-ai-glm-5-3*`, `venice-uncensored-1-2`, `qwen-*`, `grok-4-3/4-5`.
- **Special:** Privacy-focused, uncensored models, Diem/crypto pricing, E2EE, TEE attestation.

### 20. Wafer ⚠️ No credits
- **Token:** `wfr_e77d...`. `pass.wafer.ai/v1/models` is public (200); chat → **402** (auth OK, no credits).
- **Rate limits:** n/a (no credits).
- **Models (sample):** `GLM-5.3` (1M context, serverless).
- **Special:** Self-hosted models on Wafer fleet, ZDR (zero data retention), reasoning-effort controls.

### 21. Tinker ⚠️ No credits
- **Token:** `tml-9ezh...` (Thinking Machines Lab). OpenAI-compatible endpoint `https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1` → **402** on both `/models` and chat (auth OK, no credits/billing).
- **Rate limits:** n/a.
- **Models:** fine-tuned open-weight models (e.g. `thinkingmachines/Inkling:peft:*`).
- **Special:** **Fine-tuning/training API** (LoRA, RL rollouts), not general inference.

### 22. Orca Router ❌ Invalid
- **Token:** `sk-orca-IGQC...`. `/v1/models` → **401** with token (endpoint itself is public: 200 without token, so the token is being validated and rejected). **Token invalid/expired.**
- **Models (public catalog):** 200+ incl. `orca/orcacyber-zero-1.5` (cybersecurity), abliterated models.
- **Special:** Privacy/security gateway, cyber + abliterated models.

### 23. SambaNova ❌ Invalid
- **Token:** `9594572b-...`. Chat → **401** with explicit `"Incorrect API key provided: 959457*****6dfc"`. **Token invalid.**
- **Models (public catalog):** `GLM-5.3`, `MiniMax-M3.1-Flash`, `gemma-4-31B-it`, `gpt-oss-120b`.
- **Special:** Fast inference (SambaNova SN40L).

### 24. Naraya ❓ Unconfirmed
- **Token:** `sk-nry-qbdn...`. Service is **NaraRouter** → `https://router.bynara.id/v1` (note: `router.naraya.ai` does not resolve). `/v1/models` and chat → **403** with token; site root → 200. Could not calibrate (no known-good token), so 403 may mean invalid/expired/restricted **or** a WAF/region block. **Validity unconfirmed.**
- **Models:** multi-vendor router (DeepSeek, Qwen, GLM, Mistral, MiniMax, Claude); free tier ~5M tokens/day.
- **Special:** Affordable multi-model gateway.

### 25. ZenMux ❓ Unconfirmed (4 tokens)
- **Tokens:** 4 × `sk-ai-v1-...`. `/v1/models` is public (200). Chat → **403 for all four tokens AND for a deliberately invalid token** — a blanket 403 (likely WAF/region block or endpoint requirement), so validity **cannot be determined** from this environment. No `/key` endpoint exists.
- **Models (public catalog):** `openai/gpt-6.2-astra`, `z-ai/glm-5.4`, `deepseek/deepseek-v4.1-flash`, `google/gemini-4-*`, `anthropic/claude-fable-5.2`, `alibaba/happywan*` (video), etc.
- **Special:** OpenRouter-style multi-model aggregator.

### 26. Account1 ❓ Unconfirmed
- **Token:** `pt-qZYvgbhyrW2qBTg8HnwAnM6P_019e6568-...` (account `pwalan`). The `pt-` prefix **does not match any known LLM provider tested**: Perplexity → 401, Parallel → 401 (`Invalid API key (C.1)`), b.ai → 401. **Provider unidentified** — possibly a platform/personal token rather than an LLM inference key. **Manual verification needed.**

---

## Notes & caveats

- **Rate limits:** none of the `/models` endpoints returned `x-ratelimit-*` headers, so per-token rate limits could not be read directly. Only OpenRouter exposes quota via `/api/v1/key` (50 free-model requests/day). For exact limits, check each provider's console or make a test completion call.
- **Public vs protected `/models`:** Venice, AIHubMix, AIML, ZenMux, Jina, SambaNova, Wafer, OrcaRouter and Naraya serve `/models` **without** auth. Their tokens were therefore verified with calibrated authenticated probes (valid/invalid token comparison), not by the models call alone.
- **Region matters:** SiliconFlow and Qwen keys work on **international** endpoints (`.com` / `dashscope-intl`) but are rejected on China endpoints (`.cn` / `dashscope`).
- **No-credit keys** (DeepSeek, Venice, Wafer, Tinker) authenticate but return HTTP 402 / zero balance — top up before use.
- **Stale model names** on IAMHC/HCNSec return 503; always pull current IDs from `/v1/models`.
- Tokens were tested with read-only / minimal (`max_tokens:1`) calls; no significant spend incurred.

*Generated by automated token verification — 2026-12-08.*