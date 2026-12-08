# Other Service Tokens — Verification Report

**Date:** 2026-12-08
**Source:** `C:\Users\Yuri\Desktop\tokens\`
**Method:** Live API calls against each service endpoint.

---

## Summary

| Service    | File             | Status        | Verdict                          |
|------------|------------------|---------------|----------------------------------|
| PyPI       | `PYPITOKEN.txt`  | ✅ **VALID**  | Can upload packages              |
| AgentMail  | `agentmail.txt`  | ✅ **VALID**  | Full send/receive email access   |
| OpenCode   | `opencodekeys.txt` | ❌ **EXPIRED** | All 4 keys dead, need new ones |

---

## 1. PyPI — `PYPITOKEN.txt`

**Status: ✅ VALID**

### Verification
- Test: `POST https://upload.pypi.org/legacy/` with the token.
- Result: **HTTP 400** (validation error on digest format) — token **passed auth**.
- Control: same request with a fake token → **HTTP 403** "Invalid or non-existent authentication information".
- Conclusion: 400 = token accepted, 403 = token rejected. Our token is accepted.

### Token internals (base64-decoded)
- Domain: `pypi.org`
- Account/user ID: `edc7b5b7-6bd9-4694-9cb7-be3832f43639`
- Scope payload: `*[3,"8365ab6b-0576-4278-8155-c0b234b3dca6"]`
  - Contains a project UUID → **appears to be a project-scoped token** (scoped to one project, not user-wide). Exact scope semantics not fully confirmed.

### Capabilities
- Upload / publish packages to PyPI (via `upload.pypi.org/legacy/`).
- Cannot manage account settings, tokens, or project settings via this token (those need a session/login).

### Limits / caveats
- Scope appears project-bound; uploads to projects outside the scope will be rejected.
- No read API — PyPI API tokens are upload-only.

---

## 2. AgentMail — `agentmail.txt`

**Status: ✅ VALID**

### Verification
- Test: `GET https://api.agentmail.to/v0/inboxes` → **HTTP 200**.
- Also confirmed: `/v0/inboxes/{id}/messages` (200), `/v0/threads` (200), `/v0/domains` (200).

### Account state
- **1 inbox:** `thesentinelceo@agentmail.to` (display name "CEO")
  - ⚠️ Status field = **`inactive`** (may affect sending/receiving; worth checking in Console).
- **272 messages**, **82 threads** in that inbox.
- **0 custom domains** (uses default `@agentmail.to`).
- Organization ID: `f87a84a9-00bc-4bb7-a86d-944f459e2153`.

### Capabilities
- Create inboxes (`POST /v0/inboxes`).
- Send email (`POST /v0/inboxes/{id}/messages/send`).
- List/read received messages & threads.
- Webhooks + WebSockets for real-time inbound email.
- Attachments, HTML bodies, cc/bcc, reply-to.

### Limits
- **Free plan: 3 inboxes, 100 emails/day**, no credit card.
- Rate limit: HTTP **429** with `Retry-After` header → use exponential backoff.
- Idempotency: pass `client_id` on inbox create to safely retry.

---

## 3. OpenCode — `opencodekeys.txt` (4 keys)

**Status: ❌ ALL 4 EXPIRED**

### Verification
- Endpoint: `https://opencode.ai/zen/v1/models` (also mirrors at `/inference/v1/models`).
- All 4 keys returned **HTTP 401**:
  ```json
  {"error":{"type":"authentication_error","code":"api_key_expired",
   "message":"This API key has expired. Create a new API key in OpenCode Console..."}}
  ```

### Keys tested
| # | Prefix           | Result   |
|---|------------------|----------|
| 1 | `sk-2hwOwu78z...` | expired |
| 2 | `sk-Id6nxemGn...` | expired |
| 3 | `sk-VYKCLqSOA...` | expired |
| 4 | `sk-TfBz5aUgm...` | expired |

### Action needed
- Create fresh keys at **https://opencode.ai/console/account#api-keys**.
- Note: current Console keys use the `oc_sk_` prefix (these legacy `sk-` keys are the old format). Expired keys cannot be renewed — must create new.
- New keys are workspace-scoped and have permission levels (All / Restricted / Read only). For model calling, need **Models › Request**.

---

## Bottom line

- **PyPI token: usable** for package uploads (likely single-project scope).
- **AgentMail token: usable** for email send/receive (check the `inactive` inbox status).
- **OpenCode keys: all dead** — regenerate before any OpenCode API work.
