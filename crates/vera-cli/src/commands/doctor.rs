//! `vera doctor` — inspect the current Vera setup for common failures.

use serde::Serialize;

use crate::state;
use crate::update_check::{self, VersionCheckSource};

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
enum CheckStatus {
    Ok,
    Skip,
    Warn,
    Fail,
}

#[derive(Debug, Clone, Serialize)]
struct DoctorCheck {
    name: &'static str,
    status: CheckStatus,
    detail: String,
}

#[derive(Debug, Clone, Serialize)]
struct DoctorReport {
    version: String,
    overall_ok: bool,
    checks: Vec<DoctorCheck>,
}

/// Flags for `vera doctor`.
#[derive(Debug, Clone, Default)]
pub struct DoctorOptions {
    /// Deeper read-only probe of local backend init (`--probe`).
    pub probe: bool,
    /// Run one search against the current index (`--probe-query`).
    pub probe_query: Option<String>,
    /// Skip the current-index check, for checking a setup before the first
    /// `vera index` (`--skip-index`).
    pub skip_index: bool,
}

pub fn run(json_output: bool, options: DoctorOptions) -> anyhow::Result<()> {
    let probe = options.probe;
    let mut checks = Vec::new();
    let version = update_check::current_version().to_string();

    let version_status = update_check::binary_version_status(true);
    checks.push(version_check(&version_status));

    let config_path = state::config_path()?;
    // #211: an unreadable or unparsable `config.json` is exactly what doctor
    // exists to diagnose, so a load failure becomes a failing check instead
    // of aborting before any check ran.
    checks.extend(saved_config_checks(
        state::load_saved_config(),
        &config_path,
    ));

    let backend = vera_core::config::resolve_backend(None);
    let local_mode = backend.is_local();
    checks.push(DoctorCheck {
        name: "effective-mode",
        status: CheckStatus::Ok,
        detail: if local_mode {
            "local".to_string()
        } else {
            "api".to_string()
        },
    });
    checks.push(DoctorCheck {
        name: "effective-backend",
        status: CheckStatus::Ok,
        detail: backend.to_string(),
    });

    match backend {
        vera_core::config::InferenceBackend::OnnxJina(ep) => {
            // #211: an unparsable embedding-model environment variable or
            // stored preset reported itself through an early return; the run
            // must surface it as a check result and keep diagnosing.
            let embedding_model =
                match vera_core::local_models::LocalEmbeddingModelConfig::from_env() {
                    Ok(model) => {
                        checks.push(DoctorCheck {
                            name: "local-embedding-model",
                            status: CheckStatus::Ok,
                            detail: model.display_name(),
                        });
                        Some(model)
                    }
                    Err(err) => {
                        checks.push(embedding_model_parse_failure_check(err));
                        None
                    }
                };
            let runtime_path = vera_core::local_models::ort_library_path_for_ep(ep)?;
            let runtime_check = vera_core::local_models::ensure_ort_runtime(Some(&runtime_path));
            let runtime_detail = match &runtime_check {
                Ok(()) => runtime_path.display().to_string(),
                Err(err) => format!("{} ({})", runtime_path.display(), one_line_error(err)),
            };
            checks.push(DoctorCheck {
                name: "onnx-runtime",
                status: if runtime_check.is_ok() {
                    CheckStatus::Ok
                } else {
                    CheckStatus::Fail
                },
                detail: runtime_detail,
            });

            match &embedding_model {
                Some(embedding_model) => {
                    let model_assets = vera_core::local_models::inspect_local_model_files_for_ep(
                        ep,
                        embedding_model,
                    )?;
                    let repair_hint = format!("run `vera repair --onnx-jina-{ep}`");
                    checks.push(local_model_assets_check(&model_assets, &repair_hint));
                    if probe {
                        checks.extend(probe_local_backend(ep, &runtime_path, &model_assets)?);
                    }
                }
                None => {
                    // Without a parsed model config the asset paths themselves
                    // are unknown, so only the model-independent diagnosis
                    // continues.
                    checks.push(skipped_check(
                        "local-models",
                        "skipped because the embedding model configuration could not be parsed",
                    ));
                    if probe {
                        checks.push(skipped_check(
                            "probe",
                            "skipped because the embedding model configuration could not be parsed",
                        ));
                    }
                }
            }
        }
        vera_core::config::InferenceBackend::PotionCode => {
            checks.push(DoctorCheck {
                name: "local-embedding-model",
                status: CheckStatus::Ok,
                detail: vera_core::local_models::potion_code_model_name(),
            });
            let model_assets = vera_core::local_models::inspect_potion_code_model_files()?;
            checks.push(local_model_assets_check(
                &model_assets,
                "run `vera repair --potion-code`",
            ));
            if probe {
                checks.extend(probe_potion_backend(&model_assets));
            }
        }
        vera_core::config::InferenceBackend::Api => {
            checks.push(check_env_group(
                "embedding-api",
                &[
                    "EMBEDDING_MODEL_BASE_URL",
                    "EMBEDDING_MODEL_ID",
                    "EMBEDDING_MODEL_API_KEY",
                ],
            ));
            checks.push(check_env_group(
                "reranker-api",
                &[
                    "RERANKER_MODEL_BASE_URL",
                    "RERANKER_MODEL_ID",
                    "RERANKER_MODEL_API_KEY",
                ],
            ));
            if probe {
                checks.push(skipped_check(
                    "probe",
                    "probe is only available for local backends",
                ));
            }
        }
    }

    let cwd = std::env::current_dir()?;
    let index_dir = vera_core::indexing::index_dir(&cwd);
    let index_check = if options.skip_index {
        skipped_check("current-index", "skipped by --skip-index")
    } else {
        current_index_check(&index_dir, now_unix_ms())
    };
    let index_ok = matches!(index_check.status, CheckStatus::Ok);
    checks.push(index_check);

    if let Some(query) = options.probe_query.as_deref() {
        checks.push(if index_ok {
            probe_query_check(&index_dir, query, backend)
        } else {
            skipped_check(
                "probe-query",
                "skipped because the current index is missing, uncertified, or unchecked",
            )
        });
    }

    let verdict = check_verdict(&checks);
    let report = DoctorReport {
        version,
        overall_ok: verdict.is_ok(),
        checks,
    };

    if json_output {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("Vera doctor v{}", report.version);
        println!();
        for check in &report.checks {
            let icon = match check.status {
                CheckStatus::Ok => "ok",
                CheckStatus::Skip => "skip",
                CheckStatus::Warn => "warn",
                CheckStatus::Fail => "fail",
            };
            println!("  {:<5} {:<14} {}", icon, check.name, check.detail);
        }
    }

    verdict
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as u64)
        .unwrap_or(0)
}

/// The current directory's index must exist and be certified.
///
/// A missing `.vera`, an unreadable metadata database, or metadata without
/// `index_refreshed_at_unix_ms` (a build that never reached certification)
/// all fail: a repo without a usable index cannot serve searches, and a
/// doctor that reported it healthy is how a missing index went unnoticed.
/// Use `--skip-index` to check a setup before the first `vera index`.
fn current_index_check(index_dir: &std::path::Path, now_ms: u64) -> DoctorCheck {
    let name = "current-index";
    if !index_dir.exists() {
        return DoctorCheck {
            name,
            status: CheckStatus::Fail,
            detail: format!(
                "no index at {}; run `vera index .` (or pass --skip-index before the first index)",
                index_dir.display()
            ),
        };
    }
    match vera_core::indexing::read_index_certification(index_dir) {
        Ok(Some(certification)) => {
            let age_secs = now_ms.saturating_sub(certification.refreshed_at_unix_ms) / 1000;
            let head = certification
                .source_head
                .as_deref()
                .map_or_else(|| "none".to_string(), |sha| sha.chars().take(12).collect());
            DoctorCheck {
                name,
                status: CheckStatus::Ok,
                detail: format!(
                    "{} (certified {} ago, source_head {head})",
                    index_dir.display(),
                    format_age(age_secs)
                ),
            }
        }
        Ok(None) => DoctorCheck {
            name,
            status: CheckStatus::Fail,
            detail: format!(
                "{} is uncertified (no index_refreshed_at_unix_ms; the build never finished); run `vera index .`",
                index_dir.display()
            ),
        },
        Err(err) => DoctorCheck {
            name,
            status: CheckStatus::Fail,
            detail: format!("{} ({})", index_dir.display(), one_line_error(&err)),
        },
    }
}

fn format_age(secs: u64) -> String {
    match secs {
        s if s < 120 => format!("{s}s"),
        s if s < 2 * 3600 => format!("{}m", s / 60),
        s if s < 2 * 86_400 => format!("{}h", s / 3600),
        s => format!("{}d", s / 86_400),
    }
}

/// `--probe-query`: run one real search against the current index with the
/// effective backend and report the retrieval mode it ended in.
fn probe_query_check(
    index_dir: &std::path::Path,
    query: &str,
    backend: vera_core::config::InferenceBackend,
) -> DoctorCheck {
    let outcome =
        (|| -> anyhow::Result<(usize, vera_core::retrieval::search_service::SearchTimings)> {
            let mut config = state::load_runtime_config()?;
            config.adjust_for_backend(backend);
            let rt = tokio::runtime::Runtime::new()?;
            let context = rt.block_on(vera_core::retrieval::search_service::SearchContext::new(
                &config, backend,
            ));
            let (results, timings) = rt.block_on(context.search(
                index_dir,
                query,
                None,
                &config,
                &vera_core::types::SearchFilters::default(),
                config.retrieval.default_limit,
            ))?;
            Ok((results.len(), timings))
        })();
    probe_query_outcome_check(outcome)
}

/// Pure mapping of a probe search outcome to a check, so the verdict rules
/// are testable without an index or a provider.
fn probe_query_outcome_check(
    outcome: anyhow::Result<(usize, vera_core::retrieval::search_service::SearchTimings)>,
) -> DoctorCheck {
    let name = "probe-query";
    let (count, timings) = match outcome {
        Ok(outcome) => outcome,
        Err(err) => {
            return DoctorCheck {
                name,
                status: CheckStatus::Fail,
                detail: format!("search failed: {}", one_line_error(&err)),
            };
        }
    };
    let Some(mode) = timings.retrieval_mode else {
        return DoctorCheck {
            name,
            status: CheckStatus::Fail,
            detail: format!("{count} results, but no retrieval mode was recorded"),
        };
    };
    let reason = timings
        .fallback_reason
        .as_deref()
        .map(|reason| format!(": {reason}"))
        .unwrap_or_default();
    let detail = format!("{count} results, retrieval_mode={mode}{reason}");
    let status = if mode.is_degraded() {
        CheckStatus::Fail
    } else if count == 0 {
        CheckStatus::Warn
    } else {
        CheckStatus::Ok
    };
    DoctorCheck {
        name,
        status,
        detail,
    }
}

/// The single source of the `overall_ok` field and the process exit code, so the
/// two cannot disagree.
///
/// Only `fail` checks count. Warnings and skips are excluded deliberately:
/// `version-check` warns whenever GitHub cannot be reached, and `config-file`
/// and `saved-backend` warn on a working install that has no stored config.
/// Exiting non-zero on those would make `vera doctor` report failure on a
/// healthy machine. A missing or uncertified `current-index` is a `fail`, not
/// a warning: run `vera doctor --skip-index` to check a setup before the first
/// `vera index .`.
fn check_verdict(checks: &[DoctorCheck]) -> anyhow::Result<()> {
    let failed = failed_check_names(checks);
    if failed.is_empty() {
        return Ok(());
    }
    anyhow::bail!(
        "vera doctor found {} failing check{}: {}",
        failed.len(),
        if failed.len() == 1 { "" } else { "s" },
        failed.join(", ")
    )
}

fn failed_check_names(checks: &[DoctorCheck]) -> Vec<&'static str> {
    checks
        .iter()
        .filter(|check| matches!(check.status, CheckStatus::Fail))
        .map(|check| check.name)
        .collect()
}

/// The config-file and saved-backend checks a healthy load produces, or the
/// single failing check that names the file and parse error when the stored
/// config cannot be loaded (#211). Pure over its inputs so tests can exercise
/// both arms without touching `VERA_HOME`.
fn saved_config_checks(
    loaded: anyhow::Result<state::StoredConfig>,
    config_path: &std::path::Path,
) -> Vec<DoctorCheck> {
    match loaded {
        Ok(config) => vec![config_file_check(config_path), saved_backend_check(&config)],
        Err(err) => vec![DoctorCheck {
            name: "config-file",
            status: CheckStatus::Fail,
            detail: format!("{} ({})", config_path.display(), one_line_error(&err)),
        }],
    }
}

fn config_file_check(config_path: &std::path::Path) -> DoctorCheck {
    DoctorCheck {
        name: "config-file",
        status: if config_path.exists() {
            CheckStatus::Ok
        } else {
            CheckStatus::Warn
        },
        detail: config_path.display().to_string(),
    }
}

/// A failing model check whose detail is from_env's own error, which already
/// names the offending variable, e.g.
/// `invalid VERA_LOCAL_EMBEDDING_DIM: notanumber: invalid digit found in
/// string` (#211).
fn embedding_model_parse_failure_check(err: anyhow::Error) -> DoctorCheck {
    DoctorCheck {
        name: "local-embedding-model",
        status: CheckStatus::Fail,
        detail: one_line_error(&err),
    }
}

fn check_env_group(name: &'static str, keys: &[&'static str]) -> DoctorCheck {
    // Non-UTF-8 values fail at request time just like unset ones.
    let values = keys
        .iter()
        .map(|key| std::env::var_os(key).and_then(|value| value.into_string().ok()))
        .collect::<Vec<_>>();
    check_env_values(name, keys.len(), &values)
}

/// A value counts as present only when it is usable: unset, non-UTF-8, and
/// empty/whitespace-only values (a common shellrc leftover after revoking a
/// key) all fail the same way at request time (#147).
fn check_env_values(name: &'static str, total: usize, values: &[Option<String>]) -> DoctorCheck {
    let present = values
        .iter()
        .flatten()
        .filter(|value| !value.trim().is_empty())
        .count();

    let status = match present {
        0 => CheckStatus::Warn,
        n if n == total => CheckStatus::Ok,
        _ => CheckStatus::Fail,
    };

    DoctorCheck {
        name,
        status,
        detail: format!("{present}/{total} variables present"),
    }
}

fn saved_backend_check(config: &state::StoredConfig) -> DoctorCheck {
    match config.backend {
        Some(backend) => DoctorCheck {
            name: "saved-backend",
            status: CheckStatus::Ok,
            detail: backend.to_string(),
        },
        None => match config.local_mode {
            Some(true) => DoctorCheck {
                name: "saved-backend",
                status: CheckStatus::Warn,
                detail: "legacy local mode config (defaults to onnx-jina-cpu)".to_string(),
            },
            Some(false) => DoctorCheck {
                name: "saved-backend",
                status: CheckStatus::Warn,
                detail: "legacy api mode config".to_string(),
            },
            None => DoctorCheck {
                name: "saved-backend",
                status: CheckStatus::Warn,
                detail: "not configured".to_string(),
            },
        },
    }
}

fn local_model_assets_check(
    model_assets: &[vera_core::local_models::LocalModelAssetStatus],
    repair_hint: &str,
) -> DoctorCheck {
    let valid = model_assets.iter().filter(|asset| asset.is_valid()).count();
    let missing = model_assets
        .iter()
        .filter(|asset| asset.is_missing())
        .map(|asset| asset.name)
        .collect::<Vec<_>>();
    let invalid = model_assets
        .iter()
        .filter(|asset| asset.is_invalid())
        .map(|asset| {
            asset.detail.as_deref().map_or_else(
                || asset.name.to_string(),
                |detail| format!("{} ({detail})", asset.name),
            )
        })
        .collect::<Vec<_>>();
    let status = if invalid.is_empty() && missing.is_empty() {
        CheckStatus::Ok
    } else if invalid.is_empty() {
        CheckStatus::Warn
    } else {
        CheckStatus::Fail
    };
    let detail = if !invalid.is_empty() {
        format!(
            "{valid}/{} local assets valid; invalid: {}; {repair_hint}",
            model_assets.len(),
            invalid.join(", ")
        )
    } else if !missing.is_empty() {
        format!(
            "{valid}/{} local assets valid; missing: {}; {repair_hint}",
            model_assets.len(),
            missing.join(", ")
        )
    } else {
        format!("{valid}/{} local assets valid", model_assets.len())
    };
    DoctorCheck {
        name: "local-models",
        status,
        detail,
    }
}

fn probe_potion_backend(
    model_assets: &[vera_core::local_models::LocalModelAssetStatus],
) -> Vec<DoctorCheck> {
    let missing = missing_assets(
        model_assets,
        &["potion-tokenizer", "potion-model", "potion-config"],
    );
    if !missing.is_empty() {
        return vec![skipped_check(
            "probe-potion-code",
            format!("skipped because assets are missing: {}", missing.join(", ")),
        )];
    }

    vec![result_check(
        "probe-potion-code",
        "potion-code returned a finite embedding".to_string(),
        vera_core::embedding::Model2VecProvider::probe_inference(),
    )]
}

fn probe_local_backend(
    ep: vera_core::config::OnnxExecutionProvider,
    runtime_path: &std::path::Path,
    model_assets: &[vera_core::local_models::LocalModelAssetStatus],
) -> anyhow::Result<Vec<DoctorCheck>> {
    let mut checks = Vec::new();

    let ort_stage = result_check(
        "probe-ort-library",
        runtime_path.display().to_string(),
        vera_core::local_models::ensure_ort_runtime(Some(runtime_path)),
    );
    let ort_ok = matches!(ort_stage.status, CheckStatus::Ok);
    checks.push(ort_stage);

    let provider_stage = if ort_ok {
        result_check(
            "probe-provider-registration",
            format!("registered {}", ep),
            vera_core::embedding::local_provider::LocalEmbeddingProvider::probe_provider_registration(
                ep,
            ),
        )
    } else {
        skipped_check(
            "probe-provider-registration",
            "skipped because ONNX Runtime could not be initialized",
        )
    };
    let provider_ok = matches!(provider_stage.status, CheckStatus::Ok);
    checks.push(provider_stage);

    let dependencies_stage = if ep == vera_core::config::OnnxExecutionProvider::Cpu {
        skipped_check(
            "probe-dependencies",
            "skipped for the CPU backend because provider-specific shared-library checks are not needed",
        )
    } else if ort_ok {
        dependency_probe_check(ep, runtime_path)
    } else {
        skipped_check(
            "probe-dependencies",
            "skipped because ONNX Runtime could not be initialized",
        )
    };
    let dependencies_ok = !matches!(dependencies_stage.status, CheckStatus::Fail);
    checks.push(dependencies_stage);

    let embedding_session_stage = if ort_ok && provider_ok && dependencies_ok {
        let missing = missing_assets(model_assets, &["embedding-onnx", "embedding-onnx-data"]);
        if missing.is_empty() {
            result_check(
                "probe-embedding-session",
                "embedding session created".to_string(),
                wrap_onnx_session_probe(
                    vera_core::embedding::local_provider::LocalEmbeddingProvider::probe_session(ep),
                ),
            )
        } else {
            skipped_check(
                "probe-embedding-session",
                format!("skipped because assets are missing: {}", missing.join(", ")),
            )
        }
    } else {
        skipped_check(
            "probe-embedding-session",
            "skipped because provider registration or dependencies failed",
        )
    };
    checks.push(embedding_session_stage);

    let reranker_session_stage = if ort_ok && provider_ok && dependencies_ok {
        let missing = missing_assets(model_assets, &["reranker-onnx"]);
        if missing.is_empty() {
            result_check(
                "probe-reranker-session",
                "reranker session created".to_string(),
                wrap_onnx_session_probe(
                    vera_core::retrieval::local_reranker::LocalReranker::probe_session(ep),
                ),
            )
        } else {
            skipped_check(
                "probe-reranker-session",
                format!("skipped because assets are missing: {}", missing.join(", ")),
            )
        }
    } else {
        skipped_check(
            "probe-reranker-session",
            "skipped because provider registration or dependencies failed",
        )
    };
    checks.push(reranker_session_stage);

    let tiny_inference_stage = if ort_ok && provider_ok && dependencies_ok {
        let missing = missing_assets(
            model_assets,
            &[
                "embedding-onnx",
                "embedding-onnx-data",
                "embedding-tokenizer",
                "reranker-onnx",
                "reranker-tokenizer",
            ],
        );
        if missing.is_empty() {
            let result =
                vera_core::embedding::local_provider::LocalEmbeddingProvider::probe_inference(ep)
                    .map_err(|err| anyhow::anyhow!("embedding probe failed: {err}"))
                    .and_then(|_| {
                        vera_core::retrieval::local_reranker::LocalReranker::probe_inference(ep)
                            .map_err(|err| anyhow::anyhow!("reranker probe failed: {err}"))
                    });
            result_check(
                "probe-tiny-inference",
                "embedding and reranker returned finite outputs".to_string(),
                result,
            )
        } else {
            skipped_check(
                "probe-tiny-inference",
                format!("skipped because assets are missing: {}", missing.join(", ")),
            )
        }
    } else {
        skipped_check(
            "probe-tiny-inference",
            "skipped because provider registration or dependencies failed",
        )
    };
    let tiny_inference_ok = matches!(tiny_inference_stage.status, CheckStatus::Ok);
    checks.push(tiny_inference_stage);

    if ep != vera_core::config::OnnxExecutionProvider::Cpu {
        checks.push(if tiny_inference_ok {
            DoctorCheck {
                name: "probe-provider-confirmation",
                status: CheckStatus::Ok,
                detail: "session init and tiny inference succeeded; active GPU execution still cannot be confirmed via the ONNX Runtime Rust API, so use trace logs if you need explicit provider confirmation".to_string(),
            }
        } else {
            skipped_check(
                "probe-provider-confirmation",
                "skipped because the tiny inference probe did not succeed",
            )
        });
    }

    // No prebuilt reranker ONNX export runs on the CoreML GPU (the quantized
    // export has ops the CoreML EP cannot execute, the fp16 export has an
    // unsupported input dtype), so the reranker is explicitly pinned to CPU
    // via `reranker_execution_provider`: CoreML can accept a fused subgraph
    // and then fail at inference. The probes above cannot detect this, so
    // surface it deterministically here.
    if ep == vera_core::config::OnnxExecutionProvider::CoreMl {
        checks.push(DoctorCheck {
            name: "probe-reranker-coreml-cpu",
            status: CheckStatus::Warn,
            detail: "the reranker runs on CPU under CoreML (no CoreML-compatible reranker ONNX export exists); only the embedding model is GPU-accelerated. Reranking will be slower than embedding. If reranking latency is unacceptable, disable it with `vera config set retrieval.reranking_enabled false`".to_string(),
        });
    }

    Ok(checks)
}

fn missing_assets(
    model_assets: &[vera_core::local_models::LocalModelAssetStatus],
    required: &[&str],
) -> Vec<&'static str> {
    required
        .iter()
        .filter_map(|required_name| {
            model_assets
                .iter()
                .find(|asset| asset.name == *required_name)
                .filter(|asset| !asset.is_valid())
                .map(|asset| asset.name)
        })
        .collect()
}

fn result_check(
    name: &'static str,
    success_detail: String,
    result: anyhow::Result<()>,
) -> DoctorCheck {
    match result {
        Ok(()) => DoctorCheck {
            name,
            status: CheckStatus::Ok,
            detail: success_detail,
        },
        Err(err) => DoctorCheck {
            name,
            status: CheckStatus::Fail,
            detail: one_line_error(&err),
        },
    }
}

fn skipped_check(name: &'static str, detail: impl Into<String>) -> DoctorCheck {
    DoctorCheck {
        name,
        status: CheckStatus::Skip,
        detail: detail.into(),
    }
}

fn dependency_probe_check(
    ep: vera_core::config::OnnxExecutionProvider,
    runtime_path: &std::path::Path,
) -> DoctorCheck {
    if !runtime_path.exists() {
        return skipped_check(
            "probe-dependencies",
            format!("skipped because {} is missing", runtime_path.display()),
        );
    }

    match vera_core::local_models::inspect_provider_dependencies(ep, runtime_path) {
        Ok(Some(status)) => {
            if status.missing_details.is_empty() {
                DoctorCheck {
                    name: "probe-dependencies",
                    status: CheckStatus::Ok,
                    detail: "found no unresolved ONNX Runtime dependencies".to_string(),
                }
            } else {
                DoctorCheck {
                    name: "probe-dependencies",
                    status: CheckStatus::Fail,
                    detail: format!(
                        "missing shared libraries: {}",
                        status.missing_details.join("; ")
                    ),
                }
            }
        }
        Ok(None) => skipped_check(
            "probe-dependencies",
            "dependency inspection is currently available on Linux with `ldd` and macOS with `otool`",
        ),
        Err(err) => DoctorCheck {
            name: "probe-dependencies",
            status: CheckStatus::Warn,
            detail: one_line_error(&err),
        },
    }
}

fn wrap_onnx_session_probe(result: anyhow::Result<()>) -> anyhow::Result<()> {
    result.map_err(|err| anyhow::anyhow!(vera_core::local_models::wrap_ort_error(err)))
}

fn version_check(status: &update_check::BinaryVersionStatus) -> DoctorCheck {
    let detail = match status.latest_version.as_deref() {
        Some(latest) if status.update_available() => match status.source {
            VersionCheckSource::Live => format!(
                "v{latest} available (current: v{}; update: `{}`)",
                status.current_version,
                status.update_command()
            ),
            VersionCheckSource::Cache => format!(
                "v{latest} available (cached; current: v{}; update: `{}`)",
                status.current_version,
                status.update_command()
            ),
            VersionCheckSource::Unavailable => unreachable!(),
        },
        Some(latest) => match status.source {
            VersionCheckSource::Live => format!("up to date (latest: v{latest})"),
            VersionCheckSource::Cache => format!("up to date (cached latest: v{latest})"),
            VersionCheckSource::Unavailable => unreachable!(),
        },
        None => "could not check GitHub releases".to_string(),
    };

    DoctorCheck {
        name: "version-check",
        status: if status.update_available() || status.latest_version.is_none() {
            CheckStatus::Warn
        } else {
            CheckStatus::Ok
        },
        detail,
    }
}

fn one_line_error(err: &anyhow::Error) -> String {
    err.to_string()
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("; ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn check(name: &'static str, status: CheckStatus) -> DoctorCheck {
        DoctorCheck {
            name,
            status,
            detail: String::new(),
        }
    }

    /// The four statuses a real run mixes, with two failures among them.
    fn mixed_checks() -> Vec<DoctorCheck> {
        vec![
            check("version-check", CheckStatus::Warn),
            check("config-file", CheckStatus::Ok),
            check("probe-dependencies", CheckStatus::Skip),
            check("onnx-runtime", CheckStatus::Fail),
            check("local-models", CheckStatus::Fail),
        ]
    }

    #[test]
    fn failing_checks_produce_an_error_naming_every_one_of_them() {
        let checks = mixed_checks();
        assert_eq!(
            failed_check_names(&checks),
            vec!["onnx-runtime", "local-models"],
            "fixture must carry exactly the two failures the assertions below expect"
        );

        let err = match check_verdict(&checks) {
            Ok(()) => panic!(
                "vera doctor reported success while these checks failed: {:?}",
                failed_check_names(&checks)
            ),
            Err(err) => err.to_string(),
        };
        assert_eq!(
            err, "vera doctor found 2 failing checks: onnx-runtime, local-models",
            "the error main turns into exit 1 must name both failures"
        );
    }

    #[test]
    fn a_single_failure_is_named_in_the_singular() {
        let checks = vec![
            check("version-check", CheckStatus::Warn),
            check("onnx-runtime", CheckStatus::Fail),
        ];
        let err = match check_verdict(&checks) {
            Ok(()) => panic!("vera doctor reported success while onnx-runtime failed"),
            Err(err) => err.to_string(),
        };
        assert_eq!(err, "vera doctor found 1 failing check: onnx-runtime");
    }

    #[test]
    fn warnings_and_skips_alone_keep_the_exit_code_at_zero() {
        let mut checks = mixed_checks();
        checks.retain(|check| !matches!(check.status, CheckStatus::Fail));

        // Presence first: without a warn and a skip in the fixture this test
        // would pass against an implementation that failed on either.
        assert!(
            checks
                .iter()
                .any(|check| matches!(check.status, CheckStatus::Warn)),
            "fixture must contain a warn check"
        );
        assert!(
            checks
                .iter()
                .any(|check| matches!(check.status, CheckStatus::Skip)),
            "fixture must contain a skip check"
        );
        assert!(failed_check_names(&checks).is_empty());

        assert!(
            check_verdict(&checks).is_ok(),
            "a warning must not fail the run: version-check, config-file, \
             saved-backend and current-index all warn on a healthy machine"
        );
    }

    /// #147 regression: empty and whitespace-only API env values are shellrc
    /// leftovers that no consumer accepts, so they must score as absent.
    #[test]
    fn blank_env_values_score_as_absent() {
        let values = vec![
            Some("https://api.example.com".to_string()),
            Some("  \t ".to_string()),
            Some(String::new()),
        ];
        let check = check_env_values("embedding-api", 3, &values);
        assert!(matches!(check.status, CheckStatus::Fail));
        assert_eq!(check.detail, "1/3 variables present");
    }

    #[test]
    fn complete_env_group_scores_ok_and_missing_group_warns() {
        let complete = vec![Some("a".to_string()), Some("b".to_string())];
        assert!(matches!(
            check_env_values("embedding-api", 2, &complete).status,
            CheckStatus::Ok
        ));

        let absent = vec![None, None];
        let check = check_env_values("reranker-api", 2, &absent);
        assert!(matches!(check.status, CheckStatus::Warn));
        assert_eq!(check.detail, "0/2 variables present");
    }

    /// #211: a truncated config.json must come out as a failing check that
    /// names the file and the parse error, not as an aborted `vera doctor`
    /// with zero checks printed.
    #[test]
    fn a_broken_saved_config_is_a_failing_check_naming_file_and_error() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.json");
        let parse_error = serde_json::from_str::<state::StoredConfig>("{\n")
            .expect_err("the fixture must be unparseable JSON");
        let load_error: anyhow::Error = anyhow::Error::new(parse_error).context(format!(
            "failed to parse persistent state: {}",
            config_path.display()
        ));

        let checks = saved_config_checks(Err(load_error), &config_path);

        assert_eq!(failed_check_names(&checks), vec!["config-file"]);
        let [only] = &checks[..] else {
            panic!("expected exactly one check, got {checks:?}")
        };
        assert!(
            only.detail.contains(&config_path.display().to_string()),
            "the failing line must name the file: {}",
            only.detail
        );
        assert!(
            only.detail.contains("failed to parse persistent state"),
            "the parse error must survive in the detail: {}",
            only.detail
        );
        let err = check_verdict(&checks).expect_err("a broken config must fail the verdict");
        assert!(
            err.to_string().contains("config-file"),
            "exit-code error must name the failure: {err}"
        );
    }

    /// The healthy arm must keep emitting exactly the two checks doctor
    /// printed before #211, so an intact setup is byte-identical.
    #[test]
    fn a_loaded_saved_config_preserves_the_existing_check_pair() {
        let dir = tempfile::tempdir().unwrap();
        let present = dir.path().join("present.json");
        fs::write(&present, "{}").unwrap();

        let checks = saved_config_checks(Ok(state::StoredConfig::default()), &present);
        assert_eq!(checks.len(), 2, "{checks:?}");
        assert_eq!(checks[0].name, "config-file");
        assert_eq!(checks[0].detail, present.display().to_string());
        assert!(matches!(checks[0].status, CheckStatus::Ok));
        assert_eq!(checks[1].name, "saved-backend");

        let missing = dir.path().join("missing.json");
        let absent = saved_config_checks(Ok(state::StoredConfig::default()), &missing);
        assert!(matches!(absent[0].status, CheckStatus::Warn));
    }

    /// Verified on steambox 2026-12-09: doctor exited 0 with overall_ok=true
    /// in a repo with no index. A missing index must fail the verdict.
    #[test]
    fn a_missing_index_fails_the_verdict() {
        let dir = tempfile::tempdir().unwrap();
        let check = current_index_check(&dir.path().join(".vera"), 0);
        assert_eq!(check.name, "current-index");
        assert!(matches!(check.status, CheckStatus::Fail), "{check:?}");
        assert!(check.detail.contains("no index at"), "{}", check.detail);
        let err = check_verdict(std::slice::from_ref(&check))
            .expect_err("a missing index must make doctor exit 1");
        assert!(err.to_string().contains("current-index"));
    }

    /// Metadata without `index_refreshed_at_unix_ms` is a build that never
    /// reached certification; it must not read as a healthy index.
    #[test]
    fn an_uncertified_index_fails_the_verdict() {
        let dir = tempfile::tempdir().unwrap();
        let index_dir = dir.path().join(".vera");
        fs::create_dir_all(&index_dir).unwrap();
        let store =
            vera_core::storage::metadata::MetadataStore::open(&index_dir.join("metadata.db"))
                .unwrap();
        store.set_index_meta("model_name", "m").unwrap();
        drop(store);

        let check = current_index_check(&index_dir, 0);
        assert!(matches!(check.status, CheckStatus::Fail), "{check:?}");
        assert!(check.detail.contains("uncertified"), "{}", check.detail);
        assert!(check_verdict(std::slice::from_ref(&check)).is_err());
    }

    /// An index directory without a metadata database is as unusable as a
    /// missing one.
    #[test]
    fn an_index_without_metadata_fails_the_verdict() {
        let dir = tempfile::tempdir().unwrap();
        let index_dir = dir.path().join(".vera");
        fs::create_dir_all(&index_dir).unwrap();
        let check = current_index_check(&index_dir, 0);
        assert!(matches!(check.status, CheckStatus::Fail), "{check:?}");
    }

    #[test]
    fn a_certified_index_passes_and_reports_age_and_source_head() {
        let dir = tempfile::tempdir().unwrap();
        let index_dir = dir.path().join(".vera");
        fs::create_dir_all(&index_dir).unwrap();
        let store =
            vera_core::storage::metadata::MetadataStore::open(&index_dir.join("metadata.db"))
                .unwrap();
        store
            .set_index_meta("index_refreshed_at_unix_ms", "1000000")
            .unwrap();
        store
            .set_index_meta(
                vera_core::indexing::freshness::SOURCE_HEAD_KEY,
                "0123456789abcdef0123456789abcdef01234567",
            )
            .unwrap();
        drop(store);

        let check = current_index_check(&index_dir, 1_000_000 + 3 * 3600 * 1000);
        assert!(matches!(check.status, CheckStatus::Ok), "{check:?}");
        assert!(
            check.detail.contains("certified 3h ago"),
            "{}",
            check.detail
        );
        assert!(
            check.detail.contains("source_head 0123456789ab"),
            "{}",
            check.detail
        );
        assert!(check_verdict(std::slice::from_ref(&check)).is_ok());
    }

    #[test]
    fn probe_query_fails_on_a_retrieval_fallback_or_error() {
        use vera_core::retrieval::RetrievalMode;
        use vera_core::retrieval::search_service::SearchTimings;

        let degraded = probe_query_outcome_check(Ok((
            3,
            SearchTimings {
                retrieval_mode: Some(RetrievalMode::Bm25Only),
                fallback_reason: Some("model_mismatch: a vs b".to_string()),
                ..Default::default()
            },
        )));
        assert!(matches!(degraded.status, CheckStatus::Fail), "{degraded:?}");
        assert_eq!(
            degraded.detail,
            "3 results, retrieval_mode=bm25_only: model_mismatch: a vs b"
        );

        let errored = probe_query_outcome_check(Err(anyhow::anyhow!("tantivy: no index")));
        assert!(matches!(errored.status, CheckStatus::Fail));
        assert!(errored.detail.contains("tantivy: no index"));

        let healthy = probe_query_outcome_check(Ok((
            5,
            SearchTimings {
                retrieval_mode: Some(RetrievalMode::HybridReranked),
                ..Default::default()
            },
        )));
        assert!(matches!(healthy.status, CheckStatus::Ok), "{healthy:?}");

        let empty = probe_query_outcome_check(Ok((
            0,
            SearchTimings {
                retrieval_mode: Some(RetrievalMode::Hybrid),
                ..Default::default()
            },
        )));
        assert!(matches!(empty.status, CheckStatus::Warn), "{empty:?}");
    }

    /// Reduced from the #211 repro: `VERA_LOCAL_EMBEDDING_DIM=notanumber`
    /// reaches from_env as an error whose text names the variable, and the
    /// mapping must turn that into a failing model check instead of exit.
    #[test]
    fn an_unparsable_embedding_model_variable_is_reported_as_a_failed_check() {
        let bad_dim = "notanumber".parse::<usize>().unwrap_err();
        let load_error = anyhow::anyhow!("invalid VERA_LOCAL_EMBEDDING_DIM: notanumber: {bad_dim}");

        let failure = embedding_model_parse_failure_check(load_error);

        assert_eq!(failure.name, "local-embedding-model");
        assert!(matches!(failure.status, CheckStatus::Fail));
        for expected in ["VERA_LOCAL_EMBEDDING_DIM", "notanumber", "invalid digit"] {
            assert!(
                failure.detail.contains(expected),
                "detail must name {expected}: {}",
                failure.detail
            );
        }
        assert!(check_verdict(std::slice::from_ref(&failure)).is_err());
    }
}
