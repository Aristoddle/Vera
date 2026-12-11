//! OpenRouter Zero Data Retention (ZDR) enforcement and provider-routing helpers.
//!
//! Any embedding or rerank request sent to an `openrouter.ai` host automatically
//! carries `provider: {"zdr": true, "data_collection": "deny"}` merged with any
//! explicit `VERA_OPENROUTER_PROVIDER_JSON` / per-endpoint `provider` object.
//! Non-OpenRouter hosts never receive OpenRouter `provider` fields.

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value};

/// Environment variable carrying OpenRouter provider preferences (a JSON
/// object), merged into OpenRouter embedding and rerank requests as `provider`.
pub const OPENROUTER_PROVIDER_ENV: &str = "VERA_OPENROUTER_PROVIDER_JSON";

/// Explicit escape hatch allowing `zdr: false` or relaxed `data_collection`
/// when talking to `openrouter.ai`. Unset/false fails closed.
pub const OPENROUTER_ALLOW_NON_ZDR_ENV: &str = "VERA_OPENROUTER_ALLOW_NON_ZDR";

/// Environment variable carrying persisted embedding endpoint `provider` JSON.
pub const EMBEDDING_PROVIDER_ENV: &str = "EMBEDDING_MODEL_PROVIDER_JSON";

/// Environment variable carrying persisted reranker endpoint `provider` JSON.
pub const RERANKER_PROVIDER_ENV: &str = "RERANKER_MODEL_PROVIDER_JSON";

/// Return `true` when `base_url` targets `openrouter.ai` (exact host or subdomain).
///
/// Rejects spoofed paths (`https://evil.example/openrouter.ai`) and lookalike
/// suffixes (`https://openrouter.ai.evil.com`).
pub fn is_openrouter_base_url(base_url: &str) -> bool {
    let trimmed = base_url.trim();
    if trimmed.is_empty() {
        return false;
    }
    let parsed = reqwest::Url::parse(trimmed).or_else(|_| {
        if trimmed.contains("://") {
            Err(())
        } else {
            reqwest::Url::parse(&format!("https://{trimmed}")).map_err(|_| ())
        }
    });
    let Ok(url) = parsed else {
        return false;
    };
    let Some(host) = url.host_str() else {
        return false;
    };
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    host == "openrouter.ai" || host.ends_with(".openrouter.ai")
}

/// Default OpenRouter provider preferences enforcing Zero Data Retention.
pub fn default_zdr_provider() -> Value {
    serde_json::json!({
        "zdr": true,
        "data_collection": "deny",
    })
}

/// Parse `VERA_OPENROUTER_ALLOW_NON_ZDR` from the process environment.
pub fn allow_non_zdr_from_env() -> bool {
    std::env::var(OPENROUTER_ALLOW_NON_ZDR_ENV)
        .ok()
        .is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

/// Parse an optional provider JSON string from `source_name`.
///
/// A set-but-invalid or non-object value fails loudly rather than being
/// silently ignored.
pub fn parse_provider_json(raw: Option<String>, source_name: &str) -> Result<Option<Value>> {
    let Some(raw) = raw.filter(|v| !v.trim().is_empty()) else {
        return Ok(None);
    };
    let value: Value = serde_json::from_str(&raw)
        .with_context(|| format!("{source_name} is not valid JSON"))?;
    if !value.is_object() {
        bail!(
            "{source_name} must be a JSON object such as {{\"ignore\":[\"Nebius\"]}}"
        );
    }
    Ok(Some(value))
}

/// Merge two optional JSON object values (`overlay` keys win over `base`).
pub fn merge_provider_objects(base: Option<Value>, overlay: Option<Value>) -> Result<Option<Value>> {
    match (base, overlay) {
        (None, None) => Ok(None),
        (Some(v), None) | (None, Some(v)) => {
            if !v.is_object() {
                bail!("provider config must be a JSON object");
            }
            Ok(Some(v))
        }
        (Some(base), Some(overlay)) => {
            let Some(mut merged) = base.as_object().cloned() else {
                bail!("base provider config must be a JSON object");
            };
            let Some(overlay_map) = overlay.as_object() else {
                bail!("overlay provider config must be a JSON object");
            };
            for (k, v) in overlay_map {
                merged.insert(k.clone(), v.clone());
            }
            Ok(Some(Value::Object(merged)))
        }
    }
}

/// Read and merge `<endpoint>_PROVIDER_JSON` and `VERA_OPENROUTER_PROVIDER_JSON`.
///
/// `VERA_OPENROUTER_PROVIDER_JSON` (global) overrides `<endpoint>_PROVIDER_JSON`
/// on key collisions. Validates both variables whenever set so malformed JSON
/// fails at startup even before a request is sent.
pub fn provider_from_env(endpoint_env_var: &str) -> Result<Option<Value>> {
    let endpoint = parse_provider_json(std::env::var(endpoint_env_var).ok(), endpoint_env_var)?;
    let global = parse_provider_json(
        std::env::var(OPENROUTER_PROVIDER_ENV).ok(),
        OPENROUTER_PROVIDER_ENV,
    )?;
    merge_provider_objects(endpoint, global)
}

/// Resolve the effective `provider` JSON object for an endpoint URL.
///
/// - For non-OpenRouter URLs: always returns `Ok(None)` so OpenRouter-specific
///   routing keys never leak to Azure, LM Studio, OpenAI, or local servers.
/// - For `openrouter.ai` URLs: injects `{"zdr": true, "data_collection": "deny"}`
///   merged with `configured_provider` (if supplied), failing closed if `zdr`
///   is set to anything other than `true` or `data_collection` is relaxed from
///   `"deny"` unless `allow_non_zdr` is true.
pub fn resolve_openrouter_provider(
    base_url: &str,
    configured_provider: Option<&Value>,
    allow_non_zdr: bool,
) -> Result<Option<Value>> {
    if !is_openrouter_base_url(base_url) {
        return Ok(None);
    }

    let mut merged: Map<String, Value> = match default_zdr_provider() {
        Value::Object(map) => map,
        _ => unreachable!(),
    };

    if let Some(cfg) = configured_provider {
        let Some(obj) = cfg.as_object() else {
            bail!("OpenRouter provider config must be a JSON object");
        };
        for (k, v) in obj {
            merged.insert(k.clone(), v.clone());
        }
    }

    if !allow_non_zdr {
        if merged.get("zdr") != Some(&Value::Bool(true)) {
            bail!(
                "OpenRouter ZDR cannot be disabled (provider.zdr must be true); remove zdr override or set {OPENROUTER_ALLOW_NON_ZDR_ENV}=1 to override"
            );
        }
        if merged.get("data_collection").and_then(Value::as_str) != Some("deny") {
            bail!(
                "OpenRouter data_collection cannot be relaxed from \"deny\" while ZDR is enforced; remove override or set {OPENROUTER_ALLOW_NON_ZDR_ENV}=1 to override"
            );
        }
    }

    Ok(Some(Value::Object(merged)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openrouter_host_detection_matches_only_openrouter_hosts() {
        assert!(is_openrouter_base_url("https://openrouter.ai/api/v1"));
        assert!(is_openrouter_base_url("https://openrouter.ai/api/v1/"));
        assert!(is_openrouter_base_url("https://API.OpenRouter.AI/v1"));
        assert!(is_openrouter_base_url("http://openrouter.ai:8080/api/v1"));
        assert!(is_openrouter_base_url("openrouter.ai/api/v1"));

        assert!(!is_openrouter_base_url("https://api.openai.com/v1"));
        assert!(!is_openrouter_base_url(
            "https://my-resource.openai.azure.com/openai/v1"
        ));
        assert!(!is_openrouter_base_url("http://127.0.0.1:1235/v1"));
        assert!(!is_openrouter_base_url("http://100.64.0.1:1235/v1"));
        assert!(!is_openrouter_base_url("https://evil.example/openrouter.ai/v1"));
        assert!(!is_openrouter_base_url("https://openrouter.ai.evil.com/api/v1"));
        assert!(!is_openrouter_base_url(""));
    }

    #[test]
    fn openrouter_auto_enforces_zdr_and_merges_preferences() {
        let bare = resolve_openrouter_provider("https://openrouter.ai/api/v1", None, false)
            .unwrap()
            .unwrap();
        assert_eq!(bare, serde_json::json!({"zdr": true, "data_collection": "deny"}));

        let overlay = serde_json::json!({"ignore": ["Nebius"], "allow_fallbacks": false});
        let merged =
            resolve_openrouter_provider("https://openrouter.ai/api/v1", Some(&overlay), false)
                .unwrap()
                .unwrap();
        assert_eq!(merged["zdr"], serde_json::json!(true));
        assert_eq!(merged["data_collection"], serde_json::json!("deny"));
        assert_eq!(merged["ignore"], serde_json::json!(["Nebius"]));
        assert_eq!(merged["allow_fallbacks"], serde_json::json!(false));
    }

    #[test]
    fn openrouter_fails_closed_when_zdr_or_data_collection_is_relaxed() {
        let zdr_false = serde_json::json!({"zdr": false});
        assert!(
            resolve_openrouter_provider("https://openrouter.ai/api/v1", Some(&zdr_false), false)
                .is_err()
        );
        let allowed =
            resolve_openrouter_provider("https://openrouter.ai/api/v1", Some(&zdr_false), true)
                .unwrap()
                .unwrap();
        assert_eq!(allowed["zdr"], serde_json::json!(false));

        let allow_collect = serde_json::json!({"data_collection": "allow"});
        assert!(
            resolve_openrouter_provider(
                "https://openrouter.ai/api/v1",
                Some(&allow_collect),
                false
            )
            .is_err()
        );
        let allowed_dc = resolve_openrouter_provider(
            "https://openrouter.ai/api/v1",
            Some(&allow_collect),
            true,
        )
        .unwrap()
        .unwrap();
        assert_eq!(allowed_dc["data_collection"], serde_json::json!("allow"));
    }

    #[test]
    fn non_openrouter_never_receives_openrouter_provider() {
        let overlay = serde_json::json!({"zdr": true, "ignore": ["Nebius"]});
        for url in [
            "https://api.openai.com/v1",
            "https://my-foundry.cognitiveservices.azure.com/openai/v1",
            "http://127.0.0.1:1235/v1",
            "http://100.64.0.1:1235/v1",
        ] {
            assert_eq!(
                resolve_openrouter_provider(url, Some(&overlay), false).unwrap(),
                None,
                "must not leak provider onto {url}"
            );
        }
    }
}
