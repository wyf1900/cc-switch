# Using SAP AI Core in coding agents with CC Switch

> Applies to CC Switch 4.0.57 and later. Compiled from the repository's code and docs; all sample data is de-identified.

CC Switch can route four coding-agent surfaces to **SAP AI Core**, which hosts Claude, GPT, and Gemini behind a single enterprise gateway:

| CC Switch surface | SAP model family | Native upstream endpoint |
| --- | --- | --- |
| **Claude Code** | Claude | Bedrock `.../deployments/{id}/invoke` (+ `/invoke-with-response-stream`) |
| **Claude Desktop** | Claude | same (shares the Claude adapter) |
| **Codex** | GPT | Responses `.../deployments/{id}/responses` |
| **Antigravity** (and Gemini CLI) | Gemini | Vertex `.../deployments/{id}/models/{model}:generateContent` |

## Why local routing is needed

SAP AI Core does **not** expose the vendors' native APIs directly. It authenticates with an XSUAA service key over OAuth2 **client-credentials** (a `clientid`/`clientsecret` pair exchanged for a short-lived bearer token), serves each model through a per-model **deployment**, and requires an `AI-Resource-Group` header on every request. A coding agent pointed straight at it would fail: it can't mint an XSUAA token, doesn't know the deployment URLs, and can't add the resource-group header.

CC Switch keeps each agent pointed at its **local route**, still speaking its own native protocol. When the active provider is SAP AI Core, the route:

1. Exchanges the service key for a bearer token (cached and auto-refreshed).
2. Discovers the deployments via `GET /v2/lm/deployments` and picks the one for the request's model (or the single running deployment) — **you never paste a deployment ID**.
3. Rewrites the request to that deployment's native endpoint for the model family (table above).
4. Injects `Authorization: Bearer` and `AI-Resource-Group`.
5. Applies minimal per-family SAP compatibility shaping:
   - **Claude**: shapes the body for SAP's Bedrock-Anthropic schema (adds `anthropic_version`; drops `model`, `stream`, `context_management`; strips `cache_control.scope`; translates `thinking` to SAP's `adaptive` + `output_config.effort`; normalizes `tool_use.input`; lifts allow-listed `anthropic-beta` header features into the body).
   - **Codex (Responses)**: strips re-submitted `reasoning.encrypted_content` (avoids SAP Azure 404 on turn 2+); bidirectionally bridges `type: "custom"` tools (such as `apply_patch`) and multi-turn `custom_tool_call`/`output` items through `function` tools while filtering unsupported hosted tool types; synthesizes missing SSE `event:` headers and unwraps streaming/non-streaming responses back to native `custom_tool_call` events.
   - **Antigravity / Gemini**: strips `functionResponse.id` (rejected by AI Core); rewrites `thinkingBudget: 0` → `-1` (dynamic); coerces proto3 string-encoded integer JSON Schema constraints (e.g. `"minLength": "1"`) under `tools` and `generationConfig` back to JSON numbers.

Responses stay in each agent's native shape (Anthropic-native SSE for Claude, OpenAI Responses SSE with synthesized `event:` headers & unwrapped custom tool calls for Codex, Gemini-native SSE for Antigravity).

## Prerequisites

- CC Switch installed; the target coding agent installed and run at least once.
- An SAP BTP subaccount with an **SAP AI Core** instance and a **service key** for it. The service key JSON contains `clientid`, `clientsecret`, `url` (the XSUAA token server), and `serviceurls.AI_API_URL`.
- At least one **running deployment** of the relevant model family in AI Core. You do **not** need its deployment ID — CC Switch discovers it from the service key.

## Adding a provider (same flow on every surface)

1. Open CC Switch and switch to the target tab (**Claude Code**, **Claude Desktop**, **Codex**, or **Antigravity**).
2. Click the plus button and pick the **SAP AI Core** preset.
3. In the **Service Key JSON** box, paste the whole service-key JSON — CC Switch auto-fills **Client ID**, **Client Secret**, **OAuth Token URL**, and **AI API URL**. (Or type them: `clientid`, `clientsecret`, `url`, `serviceurls.AI_API_URL`.)
4. Set **Resource Group** (usually `default`).
5. Click **Test connection / fetch models** to verify the key and list the deployed models.
6. Save, then switch the agent to this provider.

The service key is stored only inside CC Switch (in the provider's internal metadata — `meta.sapAiCore`) and is **never written into the agent's own config files**. CC Switch writes only the local route address + a placeholder credential there.

### How the deployment is chosen

CC Switch calls `GET /v2/lm/deployments` (cached briefly) and picks a **running** deployment:

- One deployment of that family → always used.
- Several → the one whose model name matches the model the agent sends (order/separator-insensitive, so `claude-sonnet-4` matches SAP's `anthropic--claude-4-sonnet`).
- No match → the request fails with an error listing the available model names.

## Per-surface notes

- **Claude Desktop** uses its proxy (local-route) mode; the default provider maps the Sonnet/Opus/Haiku tiers to Claude model names. With a single Claude deployment they all resolve to it.
- **Antigravity / Gemini CLI**: the model is taken from the request URL path; the same preset serves both.
- **Codex** forwards native Responses to SAP's `/responses` — no Responses↔Chat conversion.

## Verify

Run a prompt in the agent. In the CC Switch proxy log you should see the request target rewritten to `.../v2/inference/deployments/<id>/...`, an `AI-Resource-Group` header, and a `200`. A `401` means the token exchange failed (check client id/secret and token URL); a `400`/`404` usually means the AI API URL or resource group is wrong, or the family has no matching deployment.

## Limits

- **Minimal SAP-only shaping:** Each model family still routes directly to its native deployment endpoint and preserves native features and prompt caching. If your tenant's deployment exhibits a new quirk, open an issue with a sample — per-family shaping is isolated and easy to extend.
- **Editing an existing provider** re-opens the same service-key panel; to rotate the key, update the fields (or re-paste the JSON) and save.
