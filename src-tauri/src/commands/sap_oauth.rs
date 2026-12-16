//! SAP AI Core OAuth state and model discovery command.
//!
//! SAP AI Core needs no interactive login, so unlike the Codex / xAI command
//! modules this only registers the in-memory token manager as Tauri state. The
//! service key lives in the provider config; the forwarder reads it per request
//! and hands it to the manager.

use crate::proxy::providers::sap_oauth_auth::{SapCredentials, SapOAuthManager};
use crate::services::model_fetch::FetchedModel;
use std::collections::BTreeSet;
use std::sync::Arc;
use tauri::State;

pub struct SapOAuthState(pub Arc<SapOAuthManager>);

impl Default for SapOAuthState {
    fn default() -> Self {
        Self(Arc::new(SapOAuthManager::new()))
    }
}

/// Discover the models deployed in a SAP AI Core resource group, using the
/// service key straight from the add-provider form. Doubles as a "test the
/// service key" action: a wrong key surfaces here as an error rather than at
/// first use. Returns the distinct model names of the running deployments.
#[tauri::command(rename_all = "camelCase")]
pub async fn fetch_sap_ai_core_models(
    client_id: String,
    client_secret: String,
    token_url: String,
    api_base_url: String,
    resource_group: Option<String>,
    state: State<'_, SapOAuthState>,
) -> Result<Vec<FetchedModel>, String> {
    let creds = SapCredentials {
        client_id,
        client_secret,
        token_url,
    };
    let resource_group = resource_group
        .map(|rg| rg.trim().to_string())
        .filter(|rg| !rg.is_empty())
        .unwrap_or_else(|| "default".to_string());

    let deployments = state
        .0
        .list_deployments(&creds, &api_base_url, &resource_group)
        .await
        .map_err(|error| error.to_string())?;

    let models = deployments
        .into_iter()
        .filter(|d| d.is_running())
        .filter_map(|d| d.model_name)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(|id| FetchedModel { id, owned_by: None })
        .collect();
    Ok(models)
}
