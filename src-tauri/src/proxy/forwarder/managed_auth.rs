//! Live tokens for managed-account providers (GitHub Copilot, Codex OAuth, xAI OAuth).

use super::*;

impl RequestForwarder {
    /// Live token for the GitHub Copilot account bound in `provider.meta`
    /// (the first signed-in account when none is bound).
    pub(super) async fn copilot_access_token(
        &self,
        provider: &Provider,
    ) -> Result<String, ProxyError> {
        let Some(auth) = self.copilot_auth() else {
            log::error!("[Copilot] AppHandle 不可用");
            return Err(ProxyError::AuthError(
                "GitHub Copilot 认证不可用（无 AppHandle）".to_string(),
            ));
        };
        let copilot_auth = auth.read().await;

        // 从 provider.meta 获取关联的 GitHub 账号 ID（多账号支持）
        let account_id = provider
            .meta
            .as_ref()
            .and_then(|m| m.managed_account_id_for("github_copilot"));

        // 根据账号 ID 获取对应 token（向后兼容：无账号 ID 时使用第一个账号）
        let token_result = match &account_id {
            Some(id) => {
                log::debug!("[Copilot] 使用指定账号 {id} 获取 token");
                copilot_auth.get_valid_token_for_account(id).await
            }
            None => {
                log::debug!("[Copilot] 使用默认账号获取 token");
                copilot_auth.get_valid_token().await
            }
        };

        match token_result {
            Ok(token) => {
                log::debug!(
                    "[Copilot] 成功获取 Copilot token (account={})",
                    account_id.as_deref().unwrap_or("default")
                );
                Ok(token)
            }
            Err(e) => {
                log::error!(
                    "[Copilot] 获取 Copilot token 失败 (account={}): {e}",
                    account_id.as_deref().unwrap_or("default")
                );
                Err(ProxyError::AuthError(format!(
                    "GitHub Copilot 认证失败: {e}"
                )))
            }
        }
    }

    /// Live access token for the ChatGPT account bound in `provider.meta`
    /// (the default account when none is bound), plus the upstream workspace
    /// ID that goes into `chatgpt-account-id`.
    pub(super) async fn codex_oauth_access_token(
        &self,
        provider: &Provider,
    ) -> Result<(String, Option<String>), ProxyError> {
        let Some(app_handle) = &self.app_handle else {
            log::error!("[CodexOAuth] AppHandle 不可用");
            return Err(ProxyError::AuthError(
                "Codex OAuth 认证不可用（无 AppHandle）".to_string(),
            ));
        };
        let codex_state = app_handle.state::<CodexOAuthState>();
        let codex_auth = &codex_state.0;

        // 从 provider.meta 获取关联的 ChatGPT 账号 ID
        let account_id = provider
            .meta
            .as_ref()
            .and_then(|m| m.managed_account_id_for("codex_oauth"));

        let resolved_account_id = match account_id {
            Some(id) => Some(id),
            None => codex_auth.default_account_id().await,
        };

        let token_result = match &resolved_account_id {
            Some(id) => {
                log::debug!("[CodexOAuth] 使用指定账号 {id} 获取 token");
                codex_auth.get_valid_token_for_account(id).await
            }
            None => {
                return Err(ProxyError::AuthError(
                    "Codex OAuth 认证失败: 无可用的 ChatGPT 账号".to_string(),
                ));
            }
        };

        match token_result {
            Ok(token) => {
                // 本地账号 ID 只用于绑定；请求头必须使用上游 workspace ID。
                let codex_oauth_account_id = match resolved_account_id.as_deref() {
                    Some(id) => Some(
                        codex_auth
                            .chatgpt_account_id_for_account(id)
                            .await
                            .map_err(|e| {
                                ProxyError::AuthError(format!("Codex OAuth 账号解析失败: {e}"))
                            })?,
                    ),
                    None => None,
                };
                log::debug!(
                    "[CodexOAuth] 成功获取 access_token (account={})",
                    codex_oauth_account_id.as_deref().unwrap_or("default")
                );
                Ok((token, codex_oauth_account_id))
            }
            Err(e) => {
                log::error!("[CodexOAuth] 获取 access_token 失败: {e}");
                Err(ProxyError::AuthError(format!("Codex OAuth 认证失败: {e}")))
            }
        }
    }

    /// Live access token for the xAI account bound in `provider.meta` (the
    /// default account when none is bound). Invalid refresh credentials are
    /// persisted as requiring re-authentication by the manager.
    pub(super) async fn xai_oauth_access_token(
        &self,
        provider: &Provider,
    ) -> Result<String, ProxyError> {
        let Some(app_handle) = &self.app_handle else {
            return Err(ProxyError::AuthError(
                "xAI OAuth 认证不可用（无 AppHandle）".to_string(),
            ));
        };
        let xai_state = app_handle.state::<XaiOAuthState>();
        let xai_auth: tokio::sync::RwLockReadGuard<'_, XaiOAuthManager> = xai_state.0.read().await;
        let account_id = provider
            .meta
            .as_ref()
            .and_then(|meta| meta.managed_account_id_for("xai_oauth"));
        let token_result = match &account_id {
            Some(id) => xai_auth.get_valid_token_for_account(id).await,
            None => xai_auth.get_valid_token().await,
        };
        match token_result {
            Ok(token) => {
                log::debug!(
                    "[XaiOAuth] 成功获取 access_token (account={})",
                    account_id.as_deref().unwrap_or("default")
                );
                Ok(token)
            }
            Err(error) => {
                log::error!("[XaiOAuth] 获取 access_token 失败: {error}");
                Err(ProxyError::AuthError(format!(
                    "xAI OAuth 认证失败: {error}"
                )))
            }
        }
    }

    /// Resolve everything a SAP AI Core request needs: a live bearer token (from
    /// the service-key client-credentials flow), the resource group for the
    /// `AI-Resource-Group` header, and the deployment id for `model`. The
    /// deployment is taken from an explicit model→deployment map when the config
    /// has one, otherwise discovered from the AI Core deployments API so the user
    /// never has to paste a deployment id. Unlike the other managed upstreams the
    /// credential is the service key in the provider config, not a bound account.
    pub(super) async fn resolve_sap_request(
        &self,
        provider: &Provider,
        model: Option<&str>,
    ) -> Result<SapRequestResolution, ProxyError> {
        let Some(app_handle) = &self.app_handle else {
            return Err(ProxyError::AuthError(
                "SAP AI Core 认证不可用（无 AppHandle）".to_string(),
            ));
        };
        let config = crate::proxy::sap_url::SapConfig::from_provider(provider)?;
        let sap_state = app_handle.state::<crate::commands::SapOAuthState>();
        let manager = &sap_state.0;

        let token = manager
            .get_valid_token(&config.credentials)
            .await
            .map_err(|error| {
                log::error!("[SapAiCore] 获取 access_token 失败: {error}");
                ProxyError::AuthError(format!("SAP AI Core 认证失败: {error}"))
            })?;

        // 1) Explicit model→deployment map, if the user configured one.
        let mut deployment_id = config.resolve_deployment_id(model).map(str::to_string);

        // 2) Otherwise discover deployments from the AI Core API and match.
        if deployment_id.is_none() {
            let deployments = manager
                .list_deployments(
                    &config.credentials,
                    &config.api_base_url,
                    &config.resource_group,
                )
                .await
                .map_err(|error| {
                    log::error!("[SapAiCore] 拉取 deployments 失败: {error}");
                    ProxyError::AuthError(format!("SAP AI Core 获取 deployments 失败: {error}"))
                })?;
            deployment_id =
                crate::proxy::sap_url::pick_deployment(&deployments, model).map(str::to_string);

            if deployment_id.is_none() {
                let available = deployments
                    .iter()
                    .filter(|d| d.is_running())
                    .filter_map(|d| d.model_name.clone())
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(ProxyError::ConfigError(format!(
                    "SAP AI Core 未找到 model `{}` 对应的 deployment；可用模型: [{}]",
                    model.unwrap_or("<none>"),
                    available
                )));
            }
        }

        Ok(SapRequestResolution {
            token,
            resource_group: config.resource_group,
            deployment_id: deployment_id.expect("deployment_id resolved above"),
        })
    }
}

/// Everything resolved for a single SAP AI Core request.
pub(crate) struct SapRequestResolution {
    pub token: String,
    pub resource_group: String,
    pub deployment_id: String,
}
