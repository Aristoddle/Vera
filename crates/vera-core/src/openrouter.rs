//! Opt-in OpenRouter provider-routing preferences (Aristoddle fork).
//!
//! OpenRouter accepts a `provider` object on embedding and rerank requests
//! (`{"sort": "price"}`, `{"ignore": ["Nebius"]}`, `{"order": [...]}` …).
//! Vera sends it only when the operator configures one, and only to an
//! `openrouter.ai` host, so routing keys never leak to Azure, OpenAI, LM
//! Studio or local servers.
//!
//! Policy (operator decision 2026-12-13): cost optimized routing; no zdr
//! requirement. Nothing is injected by default: with no configuration the
//! request body is byte-identical to upstream Vera and OpenRouter applies its
//! own price-weighted routing. This module never adds `zdr` or
//! `data_collection` keys.

use anyhow::{Context, Result, bail};
use serde_json::Value;

/// Global OpenRouter provider preferences (JSON object), applied to both
/// embedding and rerank requests. Keys here win over the per-endpoint value.
pub const OPENROUTER_PROVIDER_ENV: &str = "VERA_OPENROUTER_PROVIDER_JSON";

/// Per-endpoint provider preferences for the embedding endpoint. Persisted in
/// `config.json` by `vera setup --api` and re-exported on startup.
pub const EMBEDDING_PROVIDER_ENV: &str = "EMBEDDING_MODEL_PROVIDER_JSON";

/// Per-endpoint provider preferences for the reranker endpoint.
pub const RERANKER_PROVIDER_ENV: &str = "RERANKER_MODEL_PROVIDER_JSON";

/// Return `true` when `base_url` targets `openrouter.ai` (exact host or a
/// subdomain). Rejects spoofed paths and lookalike suffixes.
pub fn is_openrouter_base_url(base_url: &str) -> bool {
    let trimmed = base_url.trim();
    if trimmed.is_empty() {
        return false;
    }
    let parsed = reqwest::Url::parse(trimmed).ok().or_else(|| {
        if trimmed.contains("://") {
            None
        } else {
            reqwest::Url::parse(&format!("https://{trimmed}")).ok()
        }
    });
    let Some(host) = parsed.as_ref().and_then(|url| url.host_str()) else {
        return false;
    };
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    host == "openrouter.ai" || host.ends_with(".openrouter.ai")
}

/// Parse an optional provider JSON string. A set-but-invalid or non-object
/// value is an error rather than being silently ignored.
pub fn parse_provider_json(raw: Option<&str>, source_name: &str) -> Result<Option<Value>> {
    let Some(raw) = raw.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    let value: Value =
        serde_json::from_str(raw).with_context(|| format!("{source_name} is not valid JSON"))?;
    if !value.is_object() {
        bail!("{source_name} must be a JSON object such as {{\"sort\":\"price\"}}");
    }
    Ok(Some(value))
}

/// Shallow-merge two optional JSON objects; `overlay` keys win.
pub fn merge_provider_objects(base: Option<Value>, overlay: Option<Value>) -> Option<Value> {
    match (base, overlay) {
        (None, None) => None,
        (Some(v), None) | (None, Some(v)) => Some(v),
        (Some(Value::Object(mut base)), Some(Value::Object(overlay))) => {
            base.extend(overlay);
            Some(Value::Object(base))
        }
        (_, Some(overlay)) => Some(overlay),
    }
}

/// Read `<endpoint>_PROVIDER_JSON` and `VERA_OPENROUTER_PROVIDER_JSON` and
/// merge them (global wins). Both are validated whenever set.
pub fn provider_from_env(endpoint_env_var: &str) -> Result<Option<Value>> {
    let endpoint = parse_provider_json(
        std::env::var(endpoint_env_var).ok().as_deref(),
        endpoint_env_var,
    )?;
    let global = parse_provider_json(
        std::env::var(OPENROUTER_PROVIDER_ENV).ok().as_deref(),
        OPENROUTER_PROVIDER_ENV,
    )?;
    Ok(merge_provider_objects(endpoint, global))
}

/// The `provider` object to send for `base_url`: the configured value for an
/// OpenRouter host, otherwise `None`. Never adds keys of its own.
pub fn provider_for_endpoint(base_url: &str, configured: Option<Value>) -> Option<Value> {
    if is_openrouter_base_url(base_url) {
        configured
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn openrouter_host_detection_rejects_spoofs() {
        assert!(is_openrouter_base_url("https://openrouter.ai/api/v1"));
        assert!(is_openrouter_base_url("https://eu.openrouter.ai/api/v1"));
        assert!(is_openrouter_base_url("openrouter.ai/api/v1"));
        assert!(!is_openrouter_base_url(
            "https://evil.example/openrouter.ai"
        ));
        assert!(!is_openrouter_base_url("https://openrouter.ai.evil.com/v1"));
        assert!(!is_openrouter_base_url("https://api.openai.com/v1"));
        assert!(!is_openrouter_base_url(""));
    }

    #[test]
    fn no_configuration_sends_no_provider_object() {
        // Default: cost optimized routing; no zdr requirement. Nothing is
        // injected, so OpenRouter's price-weighted default applies.
        assert_eq!(
            provider_for_endpoint("https://openrouter.ai/api/v1", None),
            None
        );
    }

    #[test]
    fn configured_provider_passes_through_unmodified() {
        let cfg = json!({"sort": "price"});
        let out = provider_for_endpoint("https://openrouter.ai/api/v1", Some(cfg.clone()));
        assert_eq!(out, Some(cfg));
        let out = out.unwrap();
        assert!(out.get("zdr").is_none());
        assert!(out.get("data_collection").is_none());
    }

    #[test]
    fn non_openrouter_hosts_never_get_provider_fields() {
        let cfg = json!({"sort": "price"});
        assert_eq!(
            provider_for_endpoint("https://myco.openai.azure.com/openai/v1", Some(cfg)),
            None
        );
    }

    #[test]
    fn parse_rejects_invalid_or_non_object_json() {
        assert!(parse_provider_json(Some("{"), "X").is_err());
        assert!(parse_provider_json(Some("[1]"), "X").is_err());
        assert_eq!(parse_provider_json(Some("  "), "X").unwrap(), None);
        assert_eq!(parse_provider_json(None, "X").unwrap(), None);
        assert_eq!(
            parse_provider_json(Some(r#"{"ignore":["Nebius"]}"#), "X").unwrap(),
            Some(json!({"ignore": ["Nebius"]}))
        );
    }

    #[test]
    fn merge_overlay_wins() {
        let merged = merge_provider_objects(
            Some(json!({"sort": "throughput", "ignore": ["A"]})),
            Some(json!({"sort": "price"})),
        );
        assert_eq!(merged, Some(json!({"sort": "price", "ignore": ["A"]})));
    }
}
