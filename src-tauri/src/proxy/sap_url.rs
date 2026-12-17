//! SAP AI Core request shaping: config extraction, deployment resolution,
//! upstream URL building, and the Bedrock-Anthropic body quirk.
//!
//! SAP AI Core exposes each model as a **deployment** under
//! `{AI_API_URL}/v2/inference/deployments/{id}`. For Anthropic Claude the body
//! follows the AWS Bedrock Anthropic schema: `anthropic_version:
//! "bedrock-2023-05-31"` lives in the body and the `model` field is dropped (the
//! deployment selects the model). Streaming uses the
//! `/invoke-with-response-stream` endpoint; non-streaming uses `/invoke`.
//!
//! Everything SAP-specific about building the request is centralized here so the
//! forwarder branch stays small and a future switch to a native `/v1/messages`
//! passthrough is a localized change.

use crate::provider::Provider;
use crate::proxy::error::ProxyError;
use crate::proxy::providers::sap_oauth_auth::SapCredentials;
use serde_json::{json, Value};

const BEDROCK_ANTHROPIC_VERSION: &str = "bedrock-2023-05-31";
pub const DEFAULT_RESOURCE_GROUP: &str = "default";

/// A single model → deployment binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SapDeployment {
    pub model: String,
    pub deployment_id: String,
}

/// Everything the proxy needs to route one request to SAP AI Core, read from
/// `provider.settings_config["sapAiCore"]`.
#[derive(Debug, Clone)]
pub struct SapConfig {
    pub credentials: SapCredentials,
    /// Service key `serviceurls.AI_API_URL`, e.g.
    /// `https://api.ai.prod.eu-central-1.aws.ml.hana.ondemand.com`.
    pub api_base_url: String,
    pub resource_group: String,
    pub deployments: Vec<SapDeployment>,
}

fn str_field<'a>(obj: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|key| {
        obj.get(*key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    })
}

impl SapConfig {
    /// Read the SAP config from a provider, accepting both our canonical
    /// camelCase keys and the raw service-key field names users may paste
    /// (`clientid`, `clientsecret`, `url`).
    ///
    /// The config is stored in `meta.sapAiCore` (the Claude Code form's env
    /// sync would otherwise strip an unknown top-level key from
    /// `settings_config`); a legacy `settings_config["sapAiCore"]` location is
    /// still accepted as a fallback.
    pub fn from_provider(provider: &Provider) -> Result<Self, ProxyError> {
        let root = provider
            .meta
            .as_ref()
            .and_then(|meta| meta.sap_ai_core.as_ref())
            .or_else(|| provider.settings_config.get("sapAiCore"))
            .or_else(|| provider.settings_config.get("sap_ai_core"))
            .ok_or_else(|| {
                ProxyError::ConfigError("SAP AI Core 配置缺失 (sapAiCore)".to_string())
            })?;

        let client_id = str_field(root, &["clientId", "clientid", "client_id"])
            .ok_or_else(|| ProxyError::ConfigError("SAP AI Core 缺少 clientId".to_string()))?;
        let client_secret = str_field(root, &["clientSecret", "clientsecret", "client_secret"])
            .ok_or_else(|| ProxyError::ConfigError("SAP AI Core 缺少 clientSecret".to_string()))?;
        let token_url = str_field(root, &["tokenUrl", "url", "token_url"])
            .ok_or_else(|| ProxyError::ConfigError("SAP AI Core 缺少 url (XSUAA)".to_string()))?;
        let api_base_url = str_field(
            root,
            &["apiBaseUrl", "aiApiUrl", "AI_API_URL", "api_base_url"],
        )
        .ok_or_else(|| {
            ProxyError::ConfigError("SAP AI Core 缺少 apiBaseUrl (AI_API_URL)".to_string())
        })?;

        let resource_group = str_field(root, &["resourceGroup", "resource_group"])
            .unwrap_or(DEFAULT_RESOURCE_GROUP)
            .to_string();

        let deployments = root
            .get("deployments")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| {
                        let model = str_field(item, &["model", "modelName", "model_name"])?;
                        let deployment_id =
                            str_field(item, &["deploymentId", "deployment_id", "id"])?;
                        Some(SapDeployment {
                            model: model.to_string(),
                            deployment_id: deployment_id.to_string(),
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        Ok(Self {
            credentials: SapCredentials {
                client_id: client_id.to_string(),
                client_secret: client_secret.to_string(),
                token_url: token_url.to_string(),
            },
            api_base_url: api_base_url.trim_end_matches('/').to_string(),
            resource_group,
            deployments,
        })
    }

    /// Resolve the deployment id for a request `model`. Exact (case-insensitive)
    /// match first; if the model is unknown and only one deployment is
    /// configured, fall back to it (so a single-model setup "just works");
    /// otherwise `None`.
    pub fn resolve_deployment_id(&self, model: Option<&str>) -> Option<&str> {
        if let Some(model) = model.map(str::trim).filter(|m| !m.is_empty()) {
            if let Some(found) = self
                .deployments
                .iter()
                .find(|d| d.model.eq_ignore_ascii_case(model))
            {
                return Some(&found.deployment_id);
            }
        }
        if self.deployments.len() == 1 {
            return Some(&self.deployments[0].deployment_id);
        }
        None
    }
}

/// Build the deployment path (not the full URL — the adapter's `build_url`
/// joins it to the API base). `/invoke-with-response-stream` for streaming,
/// `/invoke` otherwise.
pub fn deployment_invoke_path(deployment_id: &str, is_stream: bool) -> String {
    let verb = if is_stream {
        "invoke-with-response-stream"
    } else {
        "invoke"
    };
    format!("/v2/inference/deployments/{deployment_id}/{verb}")
}

/// Build the OpenAI Responses deployment path. SAP AI Core exposes the native
/// Responses API at `.../deployments/{id}/responses` (streaming is selected by
/// the body `stream` flag, not the path), so Codex's native Responses traffic
/// forwards without format conversion.
pub fn deployment_responses_path(deployment_id: &str) -> String {
    format!("/v2/inference/deployments/{deployment_id}/responses")
}

/// Build the Gemini (Vertex) deployment path:
/// `.../deployments/{id}/models/{model}:{method}` where `method` is
/// `generateContent` / `streamGenerateContent` / `countTokens` / etc. SAP serves
/// the native Gemini schema, so Antigravity's generateContent traffic forwards
/// without conversion.
pub fn deployment_generate_content_path(deployment_id: &str, model: &str, method: &str) -> String {
    format!("/v2/inference/deployments/{deployment_id}/models/{model}:{method}")
}

/// Split a model name into a set of lowercase alphanumeric tokens for
/// order-insensitive matching: drops a leading `anthropic--` vendor prefix and
/// any `[...]` suffix, then splits on non-alphanumerics. So
/// `claude-opus-4.8[1m]` and `anthropic--claude-4.8-opus` both yield
/// {4, 8, claude, opus}.
fn model_tokens(model: &str) -> std::collections::BTreeSet<String> {
    let lower = model.trim().to_ascii_lowercase();
    let lower = lower.split('[').next().unwrap_or(&lower);
    let lower = lower.strip_prefix("anthropic--").unwrap_or(lower);
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .collect()
}

/// Choose a deployment id from a discovered list for the requested `model`.
///
/// Only `RUNNING` deployments are considered. Resolution order:
/// 1. exact token-set match (order-insensitive),
/// 2. token-set subset either way (`claude-sonnet` ⊂ `claude-3.5-sonnet`),
/// 3. a single running deployment (ignore the model — the common one-model case),
/// otherwise `None` (caller surfaces the available models).
pub fn pick_deployment<'a>(
    deployments: &'a [crate::proxy::providers::sap_oauth_auth::SapDeploymentInfo],
    model: Option<&str>,
) -> Option<&'a str> {
    let running: Vec<_> = deployments.iter().filter(|d| d.is_running()).collect();

    let want = model.map(model_tokens).filter(|t| !t.is_empty());
    if let Some(want) = want {
        if let Some(found) = running
            .iter()
            .find(|d| d.model_name.as_deref().map(model_tokens) == Some(want.clone()))
        {
            return Some(found.id.as_str());
        }
        if let Some(found) = running.iter().find(|d| {
            d.model_name
                .as_deref()
                .map(model_tokens)
                .is_some_and(|name| {
                    !name.is_empty() && (name.is_subset(&want) || want.is_subset(&name))
                })
        }) {
            return Some(found.id.as_str());
        }
    }

    if running.len() == 1 {
        return Some(running[0].id.as_str());
    }
    None
}

/// Default `max_tokens` when the client omits it (SAP/Bedrock requires it).
const MAX_TOKENS_DEFAULT: u64 = 4096;

/// `Anthropic-Beta` header features Bedrock accepts in the body, and how they
/// map. Mirrors aicore-proxy's allowlist: Claude Code sends betas in the header
/// but Bedrock reads them from the body `anthropic_beta`, and rejects unknown
/// ones — so we filter + remap. (Source: aicore-proxy anthropic_beta.go.)
fn map_anthropic_beta(feature: &str) -> Option<&'static str> {
    match feature.trim().to_ascii_lowercase().as_str() {
        "fine-grained-tool-streaming-2025-05-14" => Some("fine-grained-tool-streaming-2025-05-14"),
        "tool-search-tool-2025-10-19" => Some("tool-search-tool-2025-10-19"),
        "tool-examples-2025-10-29" => Some("tool-examples-2025-10-29"),
        "advanced-tool-use-2025-11-20" => Some("tool-search-tool-2025-10-19"),
        "context-1m-2025-08-07" => Some("context-1m-2025-08-07"),
        _ => None,
    }
}

/// `budget_tokens` → SAP adaptive-thinking effort. <8000 low; 8000..=24000
/// medium; >24000 high; absent/0 → medium. (Source: aicore-proxy.)
fn effort_from_budget(budget: u64) -> &'static str {
    match budget {
        0 => "medium",
        b if b < 8000 => "low",
        b if b <= 24000 => "medium",
        _ => "high",
    }
}

/// Shape an Anthropic (`/v1/messages`) body into what SAP AI Core's Bedrock
/// Anthropic deployment accepts. All of these are fixes aicore-proxy
/// (the reference SAP↔Anthropic bridge) found necessary to avoid 400s:
///
/// - inject `anthropic_version`, drop `model` (the deployment selects it);
/// - drop `stream` (the endpoint, not the body, selects streaming) and
///   `context_management` (Bedrock rejects it);
/// - strip `cache_control.scope` (Claude Code 2.1.88+ adds it; Bedrock rejects);
/// - translate `thinking:{type:enabled,budget_tokens}` → `{type:adaptive}` +
///   `output_config.effort` (SAP rejects the native enabled form);
/// - coerce every `tool_use.input` to an object (replayed empty tool calls);
/// - default `max_tokens`;
/// - lift allow-listed `anthropic-beta` header features into the body.
pub fn apply_bedrock_body(body: &mut Value, anthropic_beta: Option<&str>) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };

    obj.remove("model");
    obj.remove("stream");
    obj.remove("context_management");
    obj.insert(
        "anthropic_version".to_string(),
        json!(BEDROCK_ANTHROPIC_VERSION),
    );

    if obj.get("max_tokens").and_then(Value::as_u64).unwrap_or(0) == 0 {
        obj.insert("max_tokens".to_string(), json!(MAX_TOKENS_DEFAULT));
    }

    translate_thinking_to_adaptive(obj);

    if let Some(system) = obj.get_mut("system") {
        strip_cache_control_scope(system);
    }
    if let Some(tools) = obj.get_mut("tools") {
        strip_cache_control_scope(tools);
    }
    if let Some(messages) = obj.get_mut("messages").and_then(Value::as_array_mut) {
        for message in messages.iter_mut() {
            if let Some(content) = message.get_mut("content") {
                strip_cache_control_scope(content);
                normalize_tool_use_input(content);
            }
        }
    }

    if let Some(header) = anthropic_beta {
        let features: Vec<Value> = header
            .split(',')
            .filter_map(map_anthropic_beta)
            .map(|f| json!(f))
            .collect();
        if features.is_empty() {
            obj.remove("anthropic_beta");
        } else {
            obj.insert("anthropic_beta".to_string(), Value::Array(features));
        }
    }
}

/// SAP rejects `thinking:{type:enabled,budget_tokens}`; it wants
/// `thinking:{type:adaptive}` + `output_config:{effort}` with no budget_tokens.
fn translate_thinking_to_adaptive(obj: &mut serde_json::Map<String, Value>) {
    let Some(thinking) = obj.get("thinking").cloned() else {
        return;
    };
    let thinking_type = thinking.get("type").and_then(Value::as_str).unwrap_or("");

    if thinking_type == "disabled" {
        obj.remove("thinking");
        obj.remove("output_config");
        return;
    }

    let has_effort = obj
        .get("output_config")
        .and_then(|c| c.get("effort"))
        .and_then(Value::as_str)
        .is_some_and(|e| !e.is_empty());
    if !has_effort {
        let budget = thinking
            .get("budget_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        obj.insert(
            "output_config".to_string(),
            json!({ "effort": effort_from_budget(budget) }),
        );
    }
    obj.insert("thinking".to_string(), json!({ "type": "adaptive" }));
}

/// Remove `cache_control.scope` from every content block in a `system`/message
/// content value. String contents are left unchanged.
fn strip_cache_control_scope(content: &mut Value) {
    let Some(blocks) = content.as_array_mut() else {
        return;
    };
    for block in blocks.iter_mut() {
        if let Some(cc) = block
            .get_mut("cache_control")
            .and_then(Value::as_object_mut)
        {
            cc.remove("scope");
        }
    }
}

/// Coerce every `tool_use.input` in a message content array to a JSON object
/// (empty / stringified forms from replayed history otherwise 400).
fn normalize_tool_use_input(content: &mut Value) {
    let Some(blocks) = content.as_array_mut() else {
        return;
    };
    for block in blocks.iter_mut() {
        if block.get("type").and_then(Value::as_str) != Some("tool_use") {
            continue;
        }
        let Some(obj) = block.as_object_mut() else {
            continue;
        };
        let normalized = match obj.get("input") {
            Some(Value::Object(_)) => continue,
            Some(Value::String(s)) if !s.trim().is_empty() => serde_json::from_str::<Value>(s)
                .ok()
                .filter(Value::is_object)
                .unwrap_or_else(|| json!({})),
            Some(Value::String(_)) | Some(Value::Null) | None => json!({}),
            Some(other) => other.clone(),
        };
        obj.insert("input".to_string(), normalized);
    }
}

/// JSON Schema integer constraint keys that proto3-JSON clients (notably
/// Antigravity CLI) may encode as strings (e.g. `{"minLength": "1"}`).
const GEMINI_SCHEMA_INT_KEYS: &[&str] = &[
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "minProperties",
    "maxProperties",
];

/// Top-level Gemini request subtrees that may carry Schema objects. Scoping
/// coercion to these prevents mutating user data under `contents`.
const GEMINI_SCHEMA_BEARING_KEYS: &[&str] = &["tools", "generationConfig", "generation_config"];

/// Shape a Gemini (`generateContent` / `streamGenerateContent`) request body
/// for SAP AI Core's Vertex AI deployment:
///
/// - strip `id` from `contents[*].parts[*].functionResponse` (AI Core rejects it);
/// - rewrite `thinkingConfig.thinkingBudget: 0` → `-1` (dynamic; Cline defaults
///   to 0 which AI Core rejects);
/// - coerce proto3 string-encoded int64 JSON Schema constraints (`minLength`,
///   `maxLength`, `minItems`, `maxItems`, `minProperties`, `maxProperties`)
///   inside `tools` and `generationConfig` back to JSON integers (Antigravity
///   CLI sends stringified int64 values).
pub fn apply_gemini_body(body: &mut Value) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };

    if let Some(contents) = obj.get_mut("contents").and_then(Value::as_array_mut) {
        for content in contents.iter_mut() {
            let Some(parts) = content.get_mut("parts").and_then(Value::as_array_mut) else {
                continue;
            };
            for part in parts.iter_mut() {
                for key in ["functionResponse", "function_response"] {
                    if let Some(fr) = part.get_mut(key).and_then(Value::as_object_mut) {
                        fr.remove("id");
                    }
                }
            }
        }
    }

    for cfg_key in ["generationConfig", "generation_config"] {
        let Some(cfg) = obj.get_mut(cfg_key).and_then(Value::as_object_mut) else {
            continue;
        };
        for tc_key in ["thinkingConfig", "thinking_config"] {
            let Some(tc) = cfg.get_mut(tc_key).and_then(Value::as_object_mut) else {
                continue;
            };
            for budget_key in ["thinkingBudget", "thinking_budget"] {
                if tc.get(budget_key).and_then(Value::as_i64) == Some(0) {
                    tc.insert(budget_key.to_string(), json!(-1));
                }
            }
        }
    }

    for key in GEMINI_SCHEMA_BEARING_KEYS {
        if let Some(subtree) = obj.get_mut(*key) {
            coerce_gemini_schema_int_strings(subtree);
        }
    }
}

fn coerce_gemini_schema_int_strings(value: &mut Value) {
    match value {
        Value::Object(map) => {
            for (k, v) in map.iter_mut() {
                if GEMINI_SCHEMA_INT_KEYS.contains(&k.as_str()) {
                    if let Some(s) = v.as_str() {
                        if let Ok(n) = s.trim().parse::<i64>() {
                            *v = json!(n);
                            continue;
                        }
                    }
                }
                coerce_gemini_schema_int_strings(v);
            }
        }
        Value::Array(items) => {
            for item in items.iter_mut() {
                coerce_gemini_schema_int_strings(item);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::Provider;
    use crate::proxy::providers::sap_oauth_auth::SapDeploymentInfo;
    use serde_json::json;

    fn provider_with(sap: Value) -> Provider {
        Provider::with_id("p".into(), "P".into(), json!({ "sapAiCore": sap }), None)
    }

    #[test]
    fn reads_canonical_and_raw_service_key_fields() {
        let p = provider_with(json!({
            "clientid": "cid",
            "clientsecret": "secret",
            "url": "https://uaa.example",
            "AI_API_URL": "https://api.ai.example/",
            "deployments": [{ "model": "claude-sonnet-4", "deploymentId": "d1" }]
        }));
        let cfg = SapConfig::from_provider(&p).unwrap();
        assert_eq!(cfg.credentials.client_id, "cid");
        assert_eq!(cfg.credentials.client_secret, "secret");
        assert_eq!(cfg.credentials.token_url, "https://uaa.example");
        assert_eq!(cfg.api_base_url, "https://api.ai.example");
        assert_eq!(cfg.resource_group, DEFAULT_RESOURCE_GROUP);
        assert_eq!(cfg.deployments.len(), 1);
    }

    #[test]
    fn reads_from_meta_first_then_settings_config() {
        // meta.sapAiCore is the canonical location and wins over settings_config.
        let mut p = provider_with(json!({
            "clientId": "settings-cid",
            "clientSecret": "s",
            "tokenUrl": "https://u",
            "apiBaseUrl": "https://a",
            "deployments": [{ "model": "m", "deploymentId": "settings-dep" }]
        }));
        p.meta = Some(crate::provider::ProviderMeta {
            sap_ai_core: Some(json!({
                "clientId": "meta-cid",
                "clientSecret": "s",
                "tokenUrl": "https://u",
                "apiBaseUrl": "https://a",
                "deployments": [{ "model": "m", "deploymentId": "meta-dep" }]
            })),
            ..Default::default()
        });
        let cfg = SapConfig::from_provider(&p).unwrap();
        assert_eq!(cfg.credentials.client_id, "meta-cid");
        assert_eq!(cfg.deployments[0].deployment_id, "meta-dep");
    }

    #[test]
    fn missing_config_errors_but_empty_deployments_is_allowed() {
        let no_root = Provider::with_id("p".into(), "P".into(), json!({}), None);
        assert!(SapConfig::from_provider(&no_root).is_err());

        // Deployments are now auto-discovered from the AI Core API, so an empty
        // (or absent) list is valid config.
        let no_dep = provider_with(json!({
            "clientId": "c", "clientSecret": "s",
            "tokenUrl": "https://u", "apiBaseUrl": "https://a"
        }));
        let cfg = SapConfig::from_provider(&no_dep).unwrap();
        assert!(cfg.deployments.is_empty());
    }

    #[test]
    fn resolves_deployment_by_model_then_single_fallback() {
        let cfg = SapConfig {
            credentials: SapCredentials {
                client_id: "c".into(),
                client_secret: "s".into(),
                token_url: "u".into(),
            },
            api_base_url: "https://a".into(),
            resource_group: "default".into(),
            deployments: vec![
                SapDeployment {
                    model: "claude-sonnet-4".into(),
                    deployment_id: "d-sonnet".into(),
                },
                SapDeployment {
                    model: "claude-opus-4".into(),
                    deployment_id: "d-opus".into(),
                },
            ],
        };
        assert_eq!(
            cfg.resolve_deployment_id(Some("CLAUDE-SONNET-4")),
            Some("d-sonnet")
        );
        assert_eq!(
            cfg.resolve_deployment_id(Some("claude-opus-4")),
            Some("d-opus")
        );
        // Unknown model with multiple deployments: no guess.
        assert_eq!(cfg.resolve_deployment_id(Some("gpt-4o")), None);

        let single = SapConfig {
            deployments: vec![SapDeployment {
                model: "claude-sonnet-4".into(),
                deployment_id: "only".into(),
            }],
            ..cfg
        };
        assert_eq!(single.resolve_deployment_id(Some("anything")), Some("only"));
        assert_eq!(single.resolve_deployment_id(None), Some("only"));
    }

    #[test]
    fn invoke_path_switches_on_stream() {
        assert_eq!(
            deployment_invoke_path("d1", false),
            "/v2/inference/deployments/d1/invoke"
        );
        assert_eq!(
            deployment_invoke_path("d1", true),
            "/v2/inference/deployments/d1/invoke-with-response-stream"
        );
    }

    #[test]
    fn bedrock_body_injects_version_and_drops_model_stream_context() {
        let mut body = json!({
            "model": "claude-sonnet-4",
            "max_tokens": 1024,
            "messages": [{ "role": "user", "content": "hi" }],
            "stream": true,
            "context_management": { "edits": [] }
        });
        apply_bedrock_body(&mut body, None);
        assert_eq!(body.get("model"), None);
        assert_eq!(body.get("stream"), None);
        assert_eq!(body.get("context_management"), None);
        assert_eq!(
            body.get("anthropic_version").and_then(Value::as_str),
            Some("bedrock-2023-05-31")
        );
        assert_eq!(body.get("max_tokens").and_then(Value::as_u64), Some(1024));
    }

    #[test]
    fn bedrock_body_defaults_max_tokens_when_missing() {
        let mut body = json!({ "messages": [{ "role": "user", "content": "hi" }] });
        apply_bedrock_body(&mut body, None);
        assert_eq!(body.get("max_tokens").and_then(Value::as_u64), Some(4096));
    }

    #[test]
    fn bedrock_body_translates_thinking_to_adaptive() {
        let mut body = json!({
            "max_tokens": 1,
            "messages": [],
            "thinking": { "type": "enabled", "budget_tokens": 10000 }
        });
        apply_bedrock_body(&mut body, None);
        assert_eq!(
            body.pointer("/thinking/type").and_then(Value::as_str),
            Some("adaptive")
        );
        assert_eq!(body.pointer("/thinking/budget_tokens"), None);
        // 8000..=24000 → medium
        assert_eq!(
            body.pointer("/output_config/effort")
                .and_then(Value::as_str),
            Some("medium")
        );

        // disabled → thinking + output_config removed
        let mut disabled = json!({
            "max_tokens": 1, "messages": [],
            "thinking": { "type": "disabled" },
            "output_config": { "effort": "high" }
        });
        apply_bedrock_body(&mut disabled, None);
        assert_eq!(disabled.get("thinking"), None);
        assert_eq!(disabled.get("output_config"), None);
    }

    #[test]
    fn bedrock_body_strips_cache_control_scope() {
        let mut body = json!({
            "max_tokens": 1,
            "system": [{ "type": "text", "text": "x",
                "cache_control": { "type": "ephemeral", "scope": "all" } }],
            "messages": [{ "role": "user", "content": [
                { "type": "text", "text": "hi",
                  "cache_control": { "type": "ephemeral", "scope": "all" } }
            ]}]
        });
        apply_bedrock_body(&mut body, None);
        assert_eq!(body.pointer("/system/0/cache_control/scope"), None);
        assert_eq!(
            body.pointer("/system/0/cache_control/type")
                .and_then(Value::as_str),
            Some("ephemeral")
        );
        assert_eq!(
            body.pointer("/messages/0/content/0/cache_control/scope"),
            None
        );
    }

    #[test]
    fn bedrock_body_strips_cache_control_scope_on_tools() {
        let mut body = json!({
            "max_tokens": 1,
            "tools": [{ "name": "t", "input_schema": {},
                "cache_control": { "type": "ephemeral", "ttl": "1h", "scope": "global" } }],
            "messages": []
        });
        apply_bedrock_body(&mut body, None);
        assert_eq!(body.pointer("/tools/0/cache_control/scope"), None);
        assert_eq!(
            body.pointer("/tools/0/cache_control/ttl")
                .and_then(Value::as_str),
            Some("1h")
        );
    }

    #[test]
    fn gemini_body_strips_function_response_id_fixes_thinking_budget_and_coerces_schema_ints() {
        let mut body = json!({
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        { "functionResponse": { "id": "call_1", "name": "read", "response": { "minLength": "99" } } }
                    ]
                }
            ],
            "tools": [{
                "functionDeclarations": [{
                    "name": "read",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "path": { "type": "STRING", "minLength": "1", "maxLength": "256" },
                            "items": { "type": "ARRAY", "minItems": "0", "maxItems": "10" }
                        }
                    }
                }]
            }],
            "generationConfig": {
                "thinkingConfig": { "thinkingBudget": 0 },
                "responseSchema": { "type": "OBJECT", "minProperties": "1", "maxProperties": "5" }
            }
        });

        apply_gemini_body(&mut body);

        assert_eq!(
            body.pointer("/contents/0/parts/0/functionResponse/id"),
            None
        );
        // Untouched inside `contents`!
        assert_eq!(
            body.pointer("/contents/0/parts/0/functionResponse/response/minLength"),
            Some(&json!("99"))
        );
        // Coerced inside `tools` and `generationConfig`.
        assert_eq!(
            body.pointer("/tools/0/functionDeclarations/0/parameters/properties/path/minLength"),
            Some(&json!(1))
        );
        assert_eq!(
            body.pointer("/tools/0/functionDeclarations/0/parameters/properties/path/maxLength"),
            Some(&json!(256))
        );
        assert_eq!(
            body.pointer("/tools/0/functionDeclarations/0/parameters/properties/items/minItems"),
            Some(&json!(0))
        );
        assert_eq!(
            body.pointer("/tools/0/functionDeclarations/0/parameters/properties/items/maxItems"),
            Some(&json!(10))
        );
        assert_eq!(
            body.pointer("/generationConfig/responseSchema/minProperties"),
            Some(&json!(1))
        );
        assert_eq!(
            body.pointer("/generationConfig/responseSchema/maxProperties"),
            Some(&json!(5))
        );
        // thinkingBudget 0 → -1.
        assert_eq!(
            body.pointer("/generationConfig/thinkingConfig/thinkingBudget"),
            Some(&json!(-1))
        );
    }

    #[test]
    fn bedrock_body_normalizes_tool_use_input() {
        let mut body = json!({
            "max_tokens": 1,
            "messages": [{ "role": "assistant", "content": [
                { "type": "tool_use", "id": "t1", "name": "f", "input": "" },
                { "type": "tool_use", "id": "t2", "name": "g", "input": "{\"a\":1}" },
                { "type": "tool_use", "id": "t3", "name": "h", "input": null }
            ]}]
        });
        apply_bedrock_body(&mut body, None);
        assert_eq!(
            body.pointer("/messages/0/content/0/input"),
            Some(&json!({}))
        );
        assert_eq!(
            body.pointer("/messages/0/content/1/input"),
            Some(&json!({ "a": 1 }))
        );
        assert_eq!(
            body.pointer("/messages/0/content/2/input"),
            Some(&json!({}))
        );
    }

    #[test]
    fn bedrock_body_lifts_allowlisted_beta_header_into_body() {
        let mut body = json!({ "max_tokens": 1, "messages": [] });
        apply_bedrock_body(
            &mut body,
            Some("context-1m-2025-08-07, advanced-tool-use-2025-11-20, made-up-beta"),
        );
        let betas = body
            .get("anthropic_beta")
            .and_then(Value::as_array)
            .unwrap();
        let betas: Vec<&str> = betas.iter().filter_map(Value::as_str).collect();
        // Unknown beta dropped; advanced-tool-use remapped to tool-search-tool.
        assert_eq!(
            betas,
            vec!["context-1m-2025-08-07", "tool-search-tool-2025-10-19"]
        );
    }

    fn dep(id: &str, model: Option<&str>, status: &str) -> SapDeploymentInfo {
        SapDeploymentInfo {
            id: id.into(),
            model_name: model.map(str::to_string),
            status: status.into(),
        }
    }

    #[test]
    fn pick_deployment_matches_normalized_model() {
        let deps = vec![
            dep("d-sonnet", Some("anthropic--claude-3.5-sonnet"), "RUNNING"),
            dep("d-haiku", Some("anthropic--claude-3-haiku"), "RUNNING"),
        ];
        // Vendor prefix + separators normalized away.
        assert_eq!(
            pick_deployment(&deps, Some("claude-3.5-sonnet")),
            Some("d-sonnet")
        );
        // Containment: "claude-sonnet" ⊂ "claude35sonnet"? No — but 1M suffix stripped.
        assert_eq!(
            pick_deployment(&deps, Some("claude-3-haiku[1m]")),
            Some("d-haiku")
        );
    }

    #[test]
    fn pick_deployment_single_running_fallback_and_skips_stopped() {
        let one = vec![dep("only", Some("anthropic--claude-3.5-sonnet"), "RUNNING")];
        assert_eq!(pick_deployment(&one, Some("gpt-4o")), Some("only"));
        assert_eq!(pick_deployment(&one, None), Some("only"));

        // A stopped deployment is never chosen; no running one → None.
        let stopped = vec![dep("d", Some("anthropic--claude-3.5-sonnet"), "STOPPED")];
        assert_eq!(pick_deployment(&stopped, Some("claude-3.5-sonnet")), None);
    }

    #[test]
    fn pick_deployment_ambiguous_without_match_is_none() {
        let deps = vec![
            dep("d-sonnet", Some("anthropic--claude-3.5-sonnet"), "RUNNING"),
            dep("d-opus", Some("anthropic--claude-3-opus"), "RUNNING"),
        ];
        assert_eq!(pick_deployment(&deps, Some("gemini-2.5-pro")), None);
    }
}
