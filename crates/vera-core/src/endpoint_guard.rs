//! Refuse model endpoints that must never receive this fork's traffic.
//!
//! Aristoddle fork (TP-2006). The previous embedding endpoint was an Azure
//! Foundry resource owned by a former employer and now under legal hold.
//! Pointing vera back at any `*.azure.com` host, by config, env override or
//! alias, must fail before a single request is built. The guard runs inside
//! every constructor that creates an HTTP client for an embedding, reranker
//! or completion endpoint, so no call path can reach the network around it.
//!
//! There is deliberately no bypass variable: an escape hatch would make a
//! legal-hold refusal a default that a stale shell export could undo.

use anyhow::{Result, bail};

/// Host suffixes that are refused for every model endpoint.
const REFUSED_HOST_SUFFIXES: &[&str] = &["azure.com"];

/// Substrings refused anywhere in the URL, whatever the host parses to.
const REFUSED_URL_FRAGMENTS: &[&str] = &["sl-ds-sandbox"];

/// Return an error if `base_url` points at a refused endpoint.
///
/// `kind` names the caller ("embedding", "reranker", "completion") for the
/// error text. The check is on the parsed host, so `https://x.azure.com.evil`
/// is not refused and `https://X.OpenAI.Azure.COM/v1` is.
pub fn check_model_endpoint(kind: &str, base_url: &str) -> Result<()> {
    let lowered = base_url.trim().to_ascii_lowercase();
    for fragment in REFUSED_URL_FRAGMENTS {
        if lowered.contains(fragment) {
            bail!(
                "refusing {kind} endpoint {base_url:?}: it names a legal-hold resource \
                 ({fragment}); point vera at a local endpoint instead (TP-2006)"
            );
        }
    }
    let host = match reqwest::Url::parse(&lowered) {
        Ok(url) => url
            .host_str()
            .unwrap_or_default()
            .trim_end_matches('.')
            .to_string(),
        // An unparseable URL fails later with its own error; still refuse it
        // if the raw text carries a refused host.
        Err(_) => lowered.clone(),
    };
    for suffix in REFUSED_HOST_SUFFIXES {
        let dotted = format!(".{suffix}");
        if host == *suffix
            || host.ends_with(&dotted)
            || (host == lowered && lowered.contains(&dotted))
        {
            bail!(
                "refusing {kind} endpoint {base_url:?}: *.{suffix} hosts are blocked in the \
                 Aristoddle fork (TP-2006 legal hold); use a local endpoint instead"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::check_model_endpoint;

    #[test]
    fn refuses_the_legal_hold_endpoint() {
        let url = "https://sl-ds-sandbox-ai-foundr-resource.openai.azure.com/openai/v1";
        let err = check_model_endpoint("embedding", url)
            .unwrap_err()
            .to_string();
        assert!(err.contains("legal-hold"), "{err}");
    }

    #[test]
    fn refuses_any_azure_com_host_case_insensitively() {
        for url in [
            "https://other-resource.openai.azure.com/openai/v1",
            "https://X.Cognitiveservices.AZURE.COM/v1",
            "https://azure.com/v1",
            "https://foo.services.ai.azure.com./models",
        ] {
            assert!(
                check_model_endpoint("reranker", url).is_err(),
                "{url} must be refused"
            );
        }
    }

    #[test]
    fn allows_local_and_lookalike_hosts() {
        for url in [
            "http://127.0.0.1:1235/v1",
            "http://localhost:7997",
            "https://api.openai.com/v1",
            "https://notazure.com.example/v1",
            "https://azure.com.example.net/v1",
        ] {
            assert!(
                check_model_endpoint("embedding", url).is_ok(),
                "{url} must be allowed"
            );
        }
    }

    #[test]
    fn provider_constructor_refuses_azure() {
        let cfg = crate::embedding::EmbeddingProviderConfig::new(
            "https://sl-ds-sandbox-ai-foundr-resource.openai.azure.com/openai/v1".into(),
            "text-embedding-3-large".into(),
            "k".into(),
        );
        assert!(crate::embedding::OpenAiProvider::new(cfg).is_err());
    }

    #[test]
    fn reranker_constructor_refuses_azure() {
        let cfg = crate::retrieval::RerankerConfig::new(
            "https://x.openai.azure.com/v1".into(),
            "bge-reranker-v2-m3".into(),
            "k".into(),
        );
        assert!(crate::retrieval::ApiReranker::new(cfg).is_err());
    }
}
