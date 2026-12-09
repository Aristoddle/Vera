//! Index freshness metadata and stale-index detection.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use rayon::prelude::*;
use tracing::warn;

use crate::config::IndexingConfig;
use crate::discovery;
use crate::storage::metadata::MetadataStore;

use super::index_dir;
use super::update::{detect_language_for_path, hash_for_indexing_source};

pub(crate) const INDEXING_CONFIG_KEY: &str = "indexing_config";
const INDEX_REFRESHED_AT_KEY: &str = "index_refreshed_at_unix_ms";
/// Git HEAD of the indexed tree, stamped at certification. Absent when the
/// repository is not a git work tree (or git is unavailable), so a reader
/// can tell "no commit to compare" apart from an old commit.
pub const SOURCE_HEAD_KEY: &str = "source_head";

/// Summary of drift between the working tree and the current index.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct IndexFreshness {
    pub files_added: usize,
    pub files_modified: usize,
    pub files_deleted: usize,
}

impl IndexFreshness {
    pub fn is_stale(&self) -> bool {
        self.total_changes() > 0
    }

    pub fn total_changes(&self) -> usize {
        self.files_added + self.files_modified + self.files_deleted
    }

    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        if self.files_added > 0 {
            parts.push(format!("{} added", self.files_added));
        }
        if self.files_modified > 0 {
            parts.push(format!("{} modified", self.files_modified));
        }
        if self.files_deleted > 0 {
            parts.push(format!("{} deleted", self.files_deleted));
        }
        parts.join(", ")
    }

    /// The stale-index warning shown to users, or `None` when the index covers
    /// the tree. Single-sourced here because the CLI prints it on stderr and
    /// the MCP server attaches it to tool results, and the two must agree.
    pub fn stale_warning(&self) -> Option<String> {
        if !self.is_stale() {
            return None;
        }
        Some(format!(
            "warning: index may be stale: {}. Search and grep only cover indexed files. Run `vera update .` or `vera watch .`.",
            self.summary()
        ))
    }
}

/// The certification stamp of a published index.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct IndexCertification {
    /// When the index was last certified current (`vera index`/`vera update`).
    pub refreshed_at_unix_ms: u64,
    /// Git HEAD at certification; `None` outside git or for indexes written
    /// before the stamp existed.
    pub source_head: Option<String>,
}

/// Read the certification stamp of the index in `index_dir`.
///
/// `Ok(None)` means the metadata exists but was never certified (an
/// interrupted or pre-certification build). A missing or unreadable
/// metadata database is an error.
pub fn read_index_certification(index_dir: &Path) -> Result<Option<IndexCertification>> {
    let metadata_path = index_dir.join("metadata.db");
    let store = MetadataStore::open_existing(&metadata_path)
        .with_context(|| format!("failed to open {}", metadata_path.display()))?;
    let Some(refreshed) = store
        .get_index_meta(INDEX_REFRESHED_AT_KEY)
        .context("failed to read index refresh timestamp")?
    else {
        return Ok(None);
    };
    let refreshed_at_unix_ms = refreshed
        .trim()
        .parse::<u64>()
        .with_context(|| format!("invalid {INDEX_REFRESHED_AT_KEY}: {refreshed}"))?;
    let source_head = store
        .get_index_meta(SOURCE_HEAD_KEY)
        .context("failed to read source head")?;
    Ok(Some(IndexCertification {
        refreshed_at_unix_ms,
        source_head,
    }))
}

/// Resolve the git commit the indexed tree is checked out at.
///
/// Returns `None` outside a git work tree, when `git` is missing, or when the
/// repository has no commit yet. Callers resolve this before discovery, so a
/// commit that lands while a long build runs leaves the stamp at the older
/// commit and the index reads as behind HEAD, never ahead of what it covers.
pub(crate) fn resolve_source_head(repo_root: &Path) -> Option<String> {
    let output = std::process::Command::new("git")
        .args(["rev-parse", "--verify", "--quiet", "HEAD^{commit}"])
        .current_dir(repo_root)
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let sha = String::from_utf8(output.stdout).ok()?.trim().to_string();
    let is_object_id =
        matches!(sha.len(), 40 | 64) && sha.bytes().all(|byte| byte.is_ascii_hexdigit());
    is_object_id.then_some(sha)
}

/// Write the certification metadata: indexing config, refresh time, and the
/// source commit. A `source_head` of `None` removes any previous stamp, so an
/// index re-certified outside git never carries a stale commit.
pub(crate) fn record_index_snapshot(
    metadata_store: &MetadataStore,
    indexing_config: &IndexingConfig,
    source_head: Option<&str>,
) -> Result<()> {
    match source_head {
        Some(sha) => metadata_store
            .set_index_meta(SOURCE_HEAD_KEY, sha)
            .context("failed to store source head")?,
        None => metadata_store
            .delete_index_meta(SOURCE_HEAD_KEY)
            .context("failed to clear source head")?,
    }
    metadata_store
        .set_index_meta(
            INDEXING_CONFIG_KEY,
            &serde_json::to_string(indexing_config).context("failed to encode indexing config")?,
        )
        .context("failed to store indexing config metadata")?;
    metadata_store
        .set_index_meta(
            INDEX_REFRESHED_AT_KEY,
            &current_time_millis()
                .context("failed to compute index refresh timestamp")?
                .to_string(),
        )
        .context("failed to store index refresh timestamp")?;
    Ok(())
}

/// Compare the current repo contents against the index metadata.
///
/// New and deleted files are detected via discovery vs tracked files. Modified
/// files are verified with the stored content hashes for every tracked file.
pub fn detect_staleness(
    repo_path: &Path,
    fallback_config: &IndexingConfig,
) -> Result<IndexFreshness> {
    let repo_root = repo_path
        .canonicalize()
        .with_context(|| format!("failed to resolve repo path: {}", repo_path.display()))?;
    let metadata_path = index_dir(&repo_root).join("metadata.db");
    let metadata_store =
        MetadataStore::open(&metadata_path).context("failed to open metadata store")?;

    let indexing_config = load_indexing_config(&metadata_store, fallback_config);
    let discovery = discovery::discover_files(&repo_root, &indexing_config)
        .context("failed to discover files for freshness scan")?;

    let current_files: HashMap<String, PathBuf> = discovery
        .files
        .into_iter()
        .map(|file| (file.relative_path, file.absolute_path))
        .collect();
    let tracked_files: HashSet<String> = metadata_store
        .tracked_files()
        .context("failed to read tracked files")?
        .into_iter()
        .collect();

    let files_added = current_files
        .keys()
        .filter(|path| !tracked_files.contains(path.as_str()))
        .count();
    let files_deleted = tracked_files
        .iter()
        .filter(|path| !current_files.contains_key(path.as_str()))
        .count();

    let files_modified = count_modified_files(
        &current_files,
        &tracked_files,
        &metadata_store,
        &discovery.root_dir,
        &repo_root,
        indexing_config.max_file_size_bytes,
    )?;

    Ok(IndexFreshness {
        files_added,
        files_modified,
        files_deleted,
    })
}

fn count_modified_files(
    current_files: &HashMap<String, PathBuf>,
    tracked_files: &HashSet<String>,
    metadata_store: &MetadataStore,
    root_dir: &cap_std::fs::Dir,
    repo_root: &Path,
    max_file_size_bytes: u64,
) -> Result<usize> {
    let tracked_current: Vec<(&String, &PathBuf)> = current_files
        .iter()
        .filter(|(path, _)| tracked_files.contains(path.as_str()))
        .collect();

    // Reading and hashing is I/O and CPU bound, so it runs under rayon. The
    // metadata lookup that follows stays sequential: `MetadataStore` wraps a
    // single SQLite connection and is not `Sync`, so it cannot be called from
    // several rayon threads at once.
    //
    // `None` means the file could not be read. It is counted as modified
    // rather than skipped, so an unreadable tracked file cannot make a stale
    // index look current (#74).
    let hashed: Vec<(&String, Option<String>)> = tracked_current
        .par_iter()
        .map(|(rel_path, _absolute_path)| {
            let content =
                match crate::discovery::read_source_lossy_at(root_dir, Path::new(rel_path)) {
                    Ok(content) => content,
                    Err(err) => {
                        warn!(
                            file = %rel_path,
                            error = %err,
                            "failed to read file during freshness scan"
                        );
                        return (*rel_path, None);
                    }
                };
            let language = detect_language_for_path(rel_path);
            let current_hash = hash_for_indexing_source(
                &content,
                rel_path,
                language,
                repo_root,
                max_file_size_bytes,
            );
            (*rel_path, Some(current_hash))
        })
        .collect();

    let mut files_modified = 0usize;
    for (rel_path, current_hash) in hashed {
        let Some(current_hash) = current_hash else {
            files_modified += 1;
            continue;
        };
        let stored_hash = metadata_store
            .get_file_hash(rel_path)
            .with_context(|| format!("failed to read stored hash for {rel_path}"))?;
        if stored_hash.as_deref() != Some(current_hash.as_str()) {
            files_modified += 1;
        }
    }

    Ok(files_modified)
}

fn load_indexing_config(
    metadata_store: &MetadataStore,
    fallback_config: &IndexingConfig,
) -> IndexingConfig {
    match metadata_store.get_index_meta(INDEXING_CONFIG_KEY) {
        Ok(Some(encoded)) => match serde_json::from_str(&encoded) {
            Ok(config) => config,
            Err(err) => {
                warn!(error = %err, "failed to decode saved indexing config");
                fallback_config.clone()
            }
        },
        Ok(None) => fallback_config.clone(),
        Err(err) => {
            warn!(error = %err, "failed to read saved indexing config");
            fallback_config.clone()
        }
    }
}

fn current_time_millis() -> Result<u64> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock is before the Unix epoch")?
        .as_millis() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::IndexingConfig;
    use crate::indexing::content_hash;
    use tempfile::tempdir;

    fn write_file(root: &Path, relative: &str, content: &str) {
        let path = root.join(relative);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, content).unwrap();
    }

    #[test]
    fn stale_warning_names_every_kind_of_drift() {
        let freshness = IndexFreshness {
            files_added: 1,
            files_modified: 2,
            files_deleted: 3,
        };
        assert_eq!(
            freshness.stale_warning().unwrap(),
            "warning: index may be stale: 1 added, 2 modified, 3 deleted. \
             Search and grep only cover indexed files. \
             Run `vera update .` or `vera watch .`."
        );
    }

    #[test]
    fn fresh_index_has_no_stale_warning() {
        assert_eq!(IndexFreshness::default().stale_warning(), None);
    }

    #[test]
    fn detects_added_modified_and_deleted_files() {
        let dir = tempdir().unwrap();
        write_file(dir.path(), "src/lib.rs", "pub fn current() {}\n");
        write_file(dir.path(), "src/new.rs", "pub fn added() {}\n");

        let index_dir = dir.path().join(".vera");
        std::fs::create_dir_all(&index_dir).unwrap();
        let metadata = MetadataStore::open(&index_dir.join("metadata.db")).unwrap();
        metadata
            .set_file_hash("src/lib.rs", &content_hash("pub fn previous() {}\n"))
            .unwrap();
        metadata
            .set_file_hash("src/deleted.rs", &content_hash("pub fn deleted() {}\n"))
            .unwrap();

        let freshness = detect_staleness(dir.path(), &IndexingConfig::default()).unwrap();
        assert_eq!(
            freshness,
            IndexFreshness {
                files_added: 1,
                files_modified: 1,
                files_deleted: 1,
            }
        );
    }

    #[test]
    fn freshness_scan_checks_tracked_files_even_when_snapshot_is_newer() {
        let dir = tempdir().unwrap();
        write_file(dir.path(), "src/lib.rs", "pub fn current() {}\n");

        let index_dir = dir.path().join(".vera");
        std::fs::create_dir_all(&index_dir).unwrap();
        let metadata = MetadataStore::open(&index_dir.join("metadata.db")).unwrap();
        metadata
            .set_file_hash("src/lib.rs", &content_hash("pub fn previous() {}\n"))
            .unwrap();
        metadata
            .set_index_meta(INDEX_REFRESHED_AT_KEY, &u64::MAX.to_string())
            .unwrap();

        let freshness = detect_staleness(dir.path(), &IndexingConfig::default()).unwrap();
        assert_eq!(freshness.files_modified, 1);
    }

    #[test]
    fn freshness_scan_marks_tracked_read_failures_as_modified() {
        let dir = tempdir().unwrap();
        let read_failure_path = dir.path().join("src/unreadable.rs");
        // Model a tracked file being replaced by a directory after discovery.
        std::fs::create_dir_all(&read_failure_path).unwrap();

        let index_dir = dir.path().join(".vera");
        std::fs::create_dir_all(&index_dir).unwrap();
        let metadata = MetadataStore::open(&index_dir.join("metadata.db")).unwrap();
        metadata
            .set_file_hash("src/unreadable.rs", &content_hash("fn indexed() {}\n"))
            .unwrap();

        let current_files = HashMap::from([("src/unreadable.rs".to_string(), read_failure_path)]);
        let tracked_files = HashSet::from(["src/unreadable.rs".to_string()]);
        let files_modified = count_modified_files(
            &current_files,
            &tracked_files,
            &metadata,
            &crate::discovery::open_root_dir(dir.path()).unwrap(),
            dir.path(),
            IndexingConfig::default().max_file_size_bytes,
        )
        .unwrap();

        assert_eq!(files_modified, 1);
    }

    #[test]
    fn freshness_scan_uses_saved_indexing_config() {
        let dir = tempdir().unwrap();
        write_file(dir.path(), "generated/out.rs", "pub fn generated() {}\n");

        let index_dir = dir.path().join(".vera");
        std::fs::create_dir_all(&index_dir).unwrap();
        let metadata = MetadataStore::open(&index_dir.join("metadata.db")).unwrap();

        let saved_config = IndexingConfig {
            extra_excludes: vec!["generated/**".to_string()],
            ..Default::default()
        };
        record_index_snapshot(&metadata, &saved_config, None).unwrap();

        let freshness = detect_staleness(dir.path(), &IndexingConfig::default()).unwrap();
        assert_eq!(freshness.files_added, 0);
    }

    /// Run git with user and system config ignored. Returns false when git is
    /// missing or fails, so tests can skip on runners without git.
    fn git(dir: &Path, args: &[&str]) -> bool {
        std::process::Command::new("git")
            .args(args)
            .current_dir(dir)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|status| status.success())
            .unwrap_or(false)
    }

    #[test]
    fn source_head_is_none_outside_git() {
        let dir = tempdir().unwrap();
        // The temp dir may sit inside a work tree on a developer machine;
        // only assert where it really is outside every repository.
        if git(dir.path(), &["rev-parse", "--is-inside-work-tree"]) {
            return;
        }
        assert_eq!(resolve_source_head(dir.path()), None);
    }

    #[test]
    fn source_head_is_none_before_the_first_commit() {
        let dir = tempdir().unwrap();
        if !git(dir.path(), &["init", "-q"]) {
            return;
        }
        assert_eq!(resolve_source_head(dir.path()), None);
    }

    #[test]
    fn snapshot_stamps_and_clears_source_head() {
        let dir = tempdir().unwrap();
        write_file(dir.path(), "src/lib.rs", "pub fn current() {}\n");
        let committed = git(dir.path(), &["init", "-q"])
            && git(dir.path(), &["add", "."])
            && git(
                dir.path(),
                &[
                    "-c",
                    "user.name=vera",
                    "-c",
                    "user.email=vera@example.invalid",
                    "commit",
                    "-q",
                    "-m",
                    "init",
                ],
            );
        if !committed {
            return;
        }
        let expected = String::from_utf8(
            std::process::Command::new("git")
                .args(["rev-parse", "HEAD"])
                .current_dir(dir.path())
                .output()
                .unwrap()
                .stdout,
        )
        .unwrap()
        .trim()
        .to_string();

        let head = resolve_source_head(dir.path());
        assert_eq!(head.as_deref(), Some(expected.as_str()));

        let index_dir = dir.path().join(".vera");
        std::fs::create_dir_all(&index_dir).unwrap();
        let metadata = MetadataStore::open(&index_dir.join("metadata.db")).unwrap();
        record_index_snapshot(&metadata, &IndexingConfig::default(), head.as_deref()).unwrap();
        assert_eq!(
            metadata.get_index_meta(SOURCE_HEAD_KEY).unwrap().as_deref(),
            Some(expected.as_str())
        );
        assert!(
            metadata
                .get_index_meta(INDEX_REFRESHED_AT_KEY)
                .unwrap()
                .is_some()
        );

        // Re-certifying outside git must not leave the old commit behind.
        record_index_snapshot(&metadata, &IndexingConfig::default(), None).unwrap();
        assert_eq!(metadata.get_index_meta(SOURCE_HEAD_KEY).unwrap(), None);
    }
}
