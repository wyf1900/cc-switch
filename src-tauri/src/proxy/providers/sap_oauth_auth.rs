//! SAP AI Core OAuth (client-credentials) token manager.
//!
//! SAP AI Core authenticates with an XSUAA service key: a `clientid` /
//! `clientsecret` pair plus the UAA token URL. Unlike the Copilot / Codex / xAI
//! managed upstreams there is **no** interactive or device-code login — the
//! service key stored in the provider config is itself the credential. This
//! manager exchanges that key for a short-lived bearer token via the OAuth2
//! `client_credentials` grant and caches it in memory until shortly before it
//! expires.
//!
//! The cache key is `(client_id, token_url)` so two providers that share a
//! service key reuse one token, and rotating either field transparently mints a
//! fresh one.

use std::collections::HashMap;
use std::sync::Arc;

use serde::Deserialize;
use tokio::sync::{Mutex, RwLock};

/// Refresh the token this many milliseconds before its stated expiry so an
/// in-flight request never races the expiry boundary.
const TOKEN_REFRESH_BUFFER_MS: i64 = 60_000;
/// Fallback lifetime when the token endpoint omits `expires_in`.
const DEFAULT_TOKEN_LIFETIME_SECS: i64 = 3_600;
/// How long a fetched deployment list stays fresh before it is re-queried.
const DEPLOYMENTS_TTL_MS: i64 = 300_000;

/// Service-key credentials needed to mint a token. Extracted from the provider
/// config by the forwarder; this module never reads provider config directly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SapCredentials {
    pub client_id: String,
    pub client_secret: String,
    /// XSUAA base URL (service key `url`), e.g.
    /// `https://<tenant>.authentication.<region>.hana.ondemand.com`.
    /// The `/oauth/token` path is appended if not already present.
    pub token_url: String,
}

impl SapCredentials {
    fn cache_key(&self) -> String {
        format!(
            "{}|{}",
            self.client_id,
            self.token_url.trim_end_matches('/')
        )
    }

    /// Full token endpoint, tolerating a `url` that already carries the
    /// `/oauth/token` suffix.
    fn token_endpoint(&self) -> String {
        let base = self.token_url.trim().trim_end_matches('/');
        if base.ends_with("/oauth/token") {
            base.to_string()
        } else {
            format!("{base}/oauth/token")
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SapOAuthError {
    #[error("SAP AI Core 认证配置缺失: {0}")]
    MissingConfig(String),
    #[error("SAP AI Core 获取 token 失败: {0}")]
    TokenFetchFailed(String),
}

impl From<reqwest::Error> for SapOAuthError {
    fn from(err: reqwest::Error) -> Self {
        SapOAuthError::TokenFetchFailed(err.to_string())
    }
}

#[derive(Debug, Clone, Deserialize)]
struct SapTokenResponse {
    access_token: String,
    #[serde(default)]
    expires_in: Option<i64>,
}

#[derive(Debug, Clone)]
struct CachedToken {
    token: String,
    expires_at_ms: i64,
}

impl CachedToken {
    fn is_expiring_soon(&self) -> bool {
        self.expires_at_ms - chrono::Utc::now().timestamp_millis() < TOKEN_REFRESH_BUFFER_MS
    }
}

/// One deployment as reported by `GET /v2/lm/deployments`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SapDeploymentInfo {
    pub id: String,
    /// The backing model name, e.g. `anthropic--claude-3.5-sonnet`. `None` for
    /// deployments that do not expose one (e.g. orchestration).
    pub model_name: Option<String>,
    /// Deployment status; only `RUNNING` deployments can serve traffic.
    pub status: String,
}

impl SapDeploymentInfo {
    pub fn is_running(&self) -> bool {
        self.status.eq_ignore_ascii_case("RUNNING")
    }
}

#[derive(Debug, Clone)]
struct CachedDeployments {
    list: Vec<SapDeploymentInfo>,
    expires_at_ms: i64,
}

impl CachedDeployments {
    fn is_fresh(&self) -> bool {
        self.expires_at_ms - chrono::Utc::now().timestamp_millis() > 0
    }
}

/// In-memory, process-wide SAP AI Core token cache. Registered as Tauri managed
/// state so the forwarder can reach it, but holds no AppHandle and needs none.
#[derive(Default)]
pub struct SapOAuthManager {
    client: reqwest::Client,
    tokens: RwLock<HashMap<String, CachedToken>>,
    /// Per-cache-key lock so concurrent requests for the same credential mint
    /// one token instead of a thundering herd.
    refresh_locks: RwLock<HashMap<String, Arc<Mutex<()>>>>,
    /// Cached deployment lists, keyed by credential + resource group.
    deployments: RwLock<HashMap<String, CachedDeployments>>,
}

impl SapOAuthManager {
    pub fn new() -> Self {
        Self::default()
    }

    /// Return a valid bearer token for `creds`, minting (and caching) a new one
    /// if none is cached or the cached one is about to expire.
    pub async fn get_valid_token(&self, creds: &SapCredentials) -> Result<String, SapOAuthError> {
        if creds.client_id.trim().is_empty()
            || creds.client_secret.trim().is_empty()
            || creds.token_url.trim().is_empty()
        {
            return Err(SapOAuthError::MissingConfig(
                "clientid / clientsecret / url 不能为空".to_string(),
            ));
        }

        let key = creds.cache_key();

        // Fast path: a cached token that is not expiring soon.
        if let Some(cached) = self.tokens.read().await.get(&key) {
            if !cached.is_expiring_soon() {
                return Ok(cached.token.clone());
            }
        }

        // Serialize refreshes for this credential.
        let lock = self.refresh_lock(&key).await;
        let _guard = lock.lock().await;

        // Re-check after acquiring the lock: another task may have refreshed.
        if let Some(cached) = self.tokens.read().await.get(&key) {
            if !cached.is_expiring_soon() {
                return Ok(cached.token.clone());
            }
        }

        let fetched = self.fetch_token(creds).await?;
        let token = fetched.token.clone();
        self.tokens.write().await.insert(key, fetched);
        Ok(token)
    }

    async fn refresh_lock(&self, key: &str) -> Arc<Mutex<()>> {
        if let Some(lock) = self.refresh_locks.read().await.get(key) {
            return lock.clone();
        }
        let mut locks = self.refresh_locks.write().await;
        locks
            .entry(key.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    }

    async fn fetch_token(&self, creds: &SapCredentials) -> Result<CachedToken, SapOAuthError> {
        let endpoint = creds.token_endpoint();
        let response = self
            .client
            .post(&endpoint)
            .basic_auth(&creds.client_id, Some(&creds.client_secret))
            .form(&[("grant_type", "client_credentials")])
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(SapOAuthError::TokenFetchFailed(format!(
                "HTTP {status}: {}",
                body.chars().take(500).collect::<String>()
            )));
        }

        let tokens: SapTokenResponse = response.json().await?;
        if tokens.access_token.trim().is_empty() {
            return Err(SapOAuthError::TokenFetchFailed(
                "成功响应缺少 access_token".to_string(),
            ));
        }

        Ok(CachedToken {
            token: tokens.access_token,
            expires_at_ms: compute_expires_at_ms(tokens.expires_in),
        })
    }

    /// List the deployments in `resource_group`, caching the result for a few
    /// minutes. Used to resolve a model to a deployment id without the user
    /// having to paste one. `api_base_url` is the service key's AI_API_URL.
    pub async fn list_deployments(
        &self,
        creds: &SapCredentials,
        api_base_url: &str,
        resource_group: &str,
    ) -> Result<Vec<SapDeploymentInfo>, SapOAuthError> {
        let key = format!("{}|{}", creds.cache_key(), resource_group);

        if let Some(cached) = self.deployments.read().await.get(&key) {
            if cached.is_fresh() {
                return Ok(cached.list.clone());
            }
        }

        let token = self.get_valid_token(creds).await?;
        let url = format!("{}/v2/lm/deployments", api_base_url.trim_end_matches('/'));
        let response = self
            .client
            .get(&url)
            .bearer_auth(&token)
            .header("AI-Resource-Group", resource_group)
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(SapOAuthError::TokenFetchFailed(format!(
                "拉取 deployments 失败 HTTP {status}: {}",
                body.chars().take(500).collect::<String>()
            )));
        }

        let payload: serde_json::Value = response.json().await?;
        let list = parse_deployments(&payload);

        self.deployments.write().await.insert(
            key,
            CachedDeployments {
                list: list.clone(),
                expires_at_ms: chrono::Utc::now().timestamp_millis() + DEPLOYMENTS_TTL_MS,
            },
        );
        Ok(list)
    }
}

/// Parse the `resources` array of a `/v2/lm/deployments` response into
/// `SapDeploymentInfo`, reading the model name defensively from the several
/// shapes SAP uses across scenarios.
fn parse_deployments(payload: &serde_json::Value) -> Vec<SapDeploymentInfo> {
    let resources = payload
        .get("resources")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    resources
        .iter()
        .filter_map(|res| {
            let id = res.get("id").and_then(|v| v.as_str())?.to_string();
            let status = res
                .get("status")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let model_name = extract_model_name(res);
            Some(SapDeploymentInfo {
                id,
                model_name,
                status,
            })
        })
        .collect()
}

fn extract_model_name(res: &serde_json::Value) -> Option<String> {
    // Foundation-models scenario: details.resources.backend_details.model.name
    let candidates = [
        res.pointer("/details/resources/backend_details/model/name"),
        res.pointer("/details/resources/backendDetails/model/name"),
        res.pointer("/details/resources/backend_details/model/model_name"),
        res.pointer("/configuration/parameters/modelName"),
    ];
    candidates
        .into_iter()
        .flatten()
        .find_map(|v| v.as_str())
        .map(str::to_string)
}

fn compute_expires_at_ms(expires_in: Option<i64>) -> i64 {
    let lifetime = expires_in
        .filter(|secs| *secs > 0)
        .unwrap_or(DEFAULT_TOKEN_LIFETIME_SECS);
    chrono::Utc::now().timestamp_millis() + lifetime * 1_000
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_endpoint_appends_oauth_token_once() {
        let creds = SapCredentials {
            client_id: "cid".into(),
            client_secret: "secret".into(),
            token_url: "https://t.authentication.eu10.hana.ondemand.com".into(),
        };
        assert_eq!(
            creds.token_endpoint(),
            "https://t.authentication.eu10.hana.ondemand.com/oauth/token"
        );

        let with_suffix = SapCredentials {
            token_url: "https://t.authentication.eu10.hana.ondemand.com/oauth/token/".into(),
            ..creds.clone()
        };
        assert_eq!(
            with_suffix.token_endpoint(),
            "https://t.authentication.eu10.hana.ondemand.com/oauth/token"
        );
    }

    #[test]
    fn cache_key_separates_client_and_url_but_ignores_trailing_slash() {
        let a = SapCredentials {
            client_id: "cid".into(),
            client_secret: "s".into(),
            token_url: "https://uaa.example/".into(),
        };
        let b = SapCredentials {
            token_url: "https://uaa.example".into(),
            ..a.clone()
        };
        assert_eq!(a.cache_key(), b.cache_key());

        let other = SapCredentials {
            client_id: "other".into(),
            ..a.clone()
        };
        assert_ne!(a.cache_key(), other.cache_key());
    }

    #[test]
    fn expires_at_uses_default_when_missing_or_nonpositive() {
        let now = chrono::Utc::now().timestamp_millis();
        let default_at = compute_expires_at_ms(None);
        assert!(default_at >= now + (DEFAULT_TOKEN_LIFETIME_SECS - 1) * 1_000);

        let zero_at = compute_expires_at_ms(Some(0));
        assert!(zero_at >= now + (DEFAULT_TOKEN_LIFETIME_SECS - 1) * 1_000);

        let explicit = compute_expires_at_ms(Some(120));
        assert!(explicit <= now + 120 * 1_000 + 1_000);
    }

    #[test]
    fn cached_token_expiry_respects_refresh_buffer() {
        let fresh = CachedToken {
            token: "t".into(),
            expires_at_ms: chrono::Utc::now().timestamp_millis() + 10 * 60 * 1_000,
        };
        assert!(!fresh.is_expiring_soon());

        let stale = CachedToken {
            token: "t".into(),
            expires_at_ms: chrono::Utc::now().timestamp_millis() + TOKEN_REFRESH_BUFFER_MS / 2,
        };
        assert!(stale.is_expiring_soon());
    }

    #[tokio::test]
    async fn empty_credentials_are_rejected_without_network() {
        let manager = SapOAuthManager::new();
        let creds = SapCredentials {
            client_id: "".into(),
            client_secret: "".into(),
            token_url: "".into(),
        };
        let err = manager.get_valid_token(&creds).await.unwrap_err();
        assert!(matches!(err, SapOAuthError::MissingConfig(_)));
    }
}
