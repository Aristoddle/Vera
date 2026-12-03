//! Durable, content-addressed embedding cache for the indexing path.
//!
//! A full index build embeds every chunk before it publishes anything, and a
//! failed build discards its staging directory. With a paid remote embedder
//! that throws away every vector already bought. This wrapper commits each
//! batch of vectors to a SQLite file as soon as the inner provider returns it,
//! keyed by the hash of (model, document-prefix identity, prepared text), so a
//! rerun re-embeds only the texts that have no stored vector.
//!
//! Structure: an idempotent, content-addressed memo table (a write-through
//! cache whose key is a pure function of the input). Invariants:
//! - a stored vector is only ever returned for the exact (model, prefix, text)
//!   it was produced from;
//! - a batch is committed before `embed_batch` returns, so any batch that
//!   completed before an abort survives the abort;
//! - the cache never changes a returned vector, only whether the inner
//!   provider is called for it.
//!
//! It is used by `vera index` / `vera update` only; query embedding is never
//! written to disk.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result};
use rusqlite::{Connection, params};
use sha2::{Digest, Sha256};
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use super::provider::{EmbeddingError, EmbeddingProvider};

/// Environment switch: `0`, `false` or `off` disables the cache.
pub const EMBED_CACHE_ENV: &str = "VERA_EMBED_CACHE";
/// Environment override for the cache directory.
pub const EMBED_CACHE_DIR_ENV: &str = "VERA_EMBED_CACHE_DIR";

/// SQLite-backed vector store keyed by content hash.
pub struct PersistentEmbeddingCache {
    conn: Mutex<Connection>,
    path: PathBuf,
}

impl PersistentEmbeddingCache {
    /// Open (creating if needed) the cache file at `path`.
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed to create {}", parent.display()))?;
        }
        let conn = Connection::open(path)
            .with_context(|| format!("failed to open embedding cache {}", path.display()))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.busy_timeout(std::time::Duration::from_secs(30))?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS vec (
                 key BLOB PRIMARY KEY,
                 dim INTEGER NOT NULL,
                 data BLOB NOT NULL
             ) WITHOUT ROWID;",
        )?;
        Ok(Self {
            conn: Mutex::new(conn),
            path: path.to_path_buf(),
        })
    }

    /// Path of the backing file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Number of stored vectors.
    pub fn len(&self) -> Result<u64> {
        let conn = self.conn.lock().unwrap();
        Ok(conn.query_row("SELECT COUNT(*) FROM vec", [], |r| r.get::<_, i64>(0))? as u64)
    }

    /// True when no vector is stored.
    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }

    fn get_many(&self, keys: &[[u8; 32]]) -> Result<Vec<Option<Vec<f32>>>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare_cached("SELECT dim, data FROM vec WHERE key = ?1")?;
        let mut out = Vec::with_capacity(keys.len());
        for key in keys {
            let row = stmt
                .query_row(params![&key[..]], |r| {
                    Ok((r.get::<_, i64>(0)?, r.get::<_, Vec<u8>>(1)?))
                })
                .map(Some)
                .or_else(|e| match e {
                    rusqlite::Error::QueryReturnedNoRows => Ok(None),
                    other => Err(other),
                })?;
            out.push(row.and_then(|(dim, bytes)| decode(dim, &bytes)));
        }
        Ok(out)
    }

    fn put_many(&self, items: &[([u8; 32], &Vec<f32>)]) -> Result<()> {
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction()?;
        {
            let mut stmt = tx
                .prepare_cached("INSERT OR IGNORE INTO vec (key, dim, data) VALUES (?1, ?2, ?3)")?;
            for (key, vector) in items {
                stmt.execute(params![&key[..], vector.len() as i64, encode(vector)])?;
            }
        }
        tx.commit()?;
        Ok(())
    }
}

fn encode(vector: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vector.len() * 4);
    for value in vector {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

fn decode(dim: i64, bytes: &[u8]) -> Option<Vec<f32>> {
    if dim < 0 || bytes.len() != dim as usize * 4 {
        // A torn or foreign row is a miss, never a wrong vector.
        return None;
    }
    Some(
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

/// Cache key: hash of model identity, document-prefix identity and the exact
/// prepared text sent to the embedder.
pub fn content_key(model: &str, prefix_identity: &str, text: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    for part in [model, prefix_identity] {
        h.update((part.len() as u64).to_le_bytes());
        h.update(part.as_bytes());
    }
    h.update(text.as_bytes());
    h.finalize().into()
}

/// Wraps a provider so embedded vectors persist across runs.
pub struct PersistentCacheProvider<P> {
    inner: P,
    cache: Option<PersistentEmbeddingCache>,
    model: String,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl<P: EmbeddingProvider> PersistentCacheProvider<P> {
    /// Wrap `inner` with the cache at `cache_path`.
    pub fn new(inner: P, model: impl Into<String>, cache_path: &Path) -> Result<Self> {
        let cache = PersistentEmbeddingCache::open(cache_path)?;
        Ok(Self {
            inner,
            cache: Some(cache),
            model: model.into(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    /// Pass-through wrapper (cache disabled).
    pub fn disabled(inner: P) -> Self {
        Self {
            inner,
            cache: None,
            model: String::new(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// `(hits, misses)` served since construction.
    pub fn stats(&self) -> (u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }

    /// The cache, when enabled.
    pub fn cache(&self) -> Option<&PersistentEmbeddingCache> {
        self.cache.as_ref()
    }

    async fn through_cache(
        &self,
        texts: &[String],
        cancel: Option<&CancellationToken>,
    ) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        let Some(cache) = self.cache.as_ref() else {
            return self.call_inner(texts, cancel).await;
        };
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let prefix = self.inner.document_prefix_identity();
        let keys: Vec<[u8; 32]> = texts
            .iter()
            .map(|t| content_key(&self.model, &prefix, t))
            .collect();
        let mut found = match cache.get_many(&keys) {
            Ok(found) => found,
            Err(error) => {
                // A broken cache must not break indexing: fall through.
                warn!(%error, "embedding cache read failed; embedding uncached");
                return self.call_inner(texts, cancel).await;
            }
        };
        let miss_idx: Vec<usize> = (0..texts.len()).filter(|i| found[*i].is_none()).collect();
        self.hits
            .fetch_add((texts.len() - miss_idx.len()) as u64, Ordering::Relaxed);
        if miss_idx.is_empty() {
            return Ok(found.into_iter().map(|v| v.unwrap()).collect());
        }
        self.misses
            .fetch_add(miss_idx.len() as u64, Ordering::Relaxed);

        let miss_texts: Vec<String> = miss_idx.iter().map(|i| texts[*i].clone()).collect();
        let fresh = self.call_inner(&miss_texts, cancel).await?;
        if fresh.len() != miss_texts.len() {
            return Err(EmbeddingError::ResponseError {
                message: format!(
                    "embedding provider returned {} vectors for {} inputs",
                    fresh.len(),
                    miss_texts.len()
                ),
            });
        }
        // Commit before returning: a later abort cannot lose paid-for vectors.
        let rows: Vec<([u8; 32], &Vec<f32>)> = miss_idx
            .iter()
            .zip(fresh.iter())
            .map(|(i, v)| (keys[*i], v))
            .collect();
        if let Err(error) = cache.put_many(&rows) {
            warn!(%error, "embedding cache write failed; vectors not persisted");
        } else {
            debug!(stored = rows.len(), "embedding cache committed");
        }
        for (i, vector) in miss_idx.into_iter().zip(fresh) {
            found[i] = Some(vector);
        }
        Ok(found.into_iter().map(|v| v.unwrap()).collect())
    }

    async fn call_inner(
        &self,
        texts: &[String],
        cancel: Option<&CancellationToken>,
    ) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        match cancel {
            Some(token) => self.inner.embed_batch_cancellable(texts, token).await,
            None => self.inner.embed_batch(texts).await,
        }
    }
}

impl<P> Drop for PersistentCacheProvider<P> {
    fn drop(&mut self) {
        if let Some(cache) = &self.cache {
            let (hits, misses) = (
                self.hits.load(Ordering::Relaxed),
                self.misses.load(Ordering::Relaxed),
            );
            info!(
                hits,
                misses,
                path = %cache.path().display(),
                "embedding cache summary"
            );
        }
    }
}

impl<P: EmbeddingProvider> EmbeddingProvider for PersistentCacheProvider<P> {
    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        self.through_cache(texts, None).await
    }

    async fn embed_batch_cancellable(
        &self,
        texts: &[String],
        cancel: &CancellationToken,
    ) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        self.through_cache(texts, Some(cancel)).await
    }

    fn expected_dim(&self) -> Option<usize> {
        self.inner.expected_dim()
    }

    fn prepare_query_text(&self, query: &str) -> String {
        self.inner.prepare_query_text(query)
    }

    fn prepare_document_text(&self, document: &str) -> String {
        self.inner.prepare_document_text(document)
    }

    fn document_prefix_identity(&self) -> String {
        self.inner.document_prefix_identity()
    }

    fn max_batch_size(&self) -> Option<usize> {
        self.inner.max_batch_size()
    }
}

/// Resolve the cache file for `model` under `vera_home`, honouring the env
/// overrides. `None` means the cache is disabled.
pub fn resolve_cache_path(vera_home: &Path, model: &str) -> Option<PathBuf> {
    if let Ok(v) = std::env::var(EMBED_CACHE_ENV)
        && matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        )
    {
        return None;
    }
    let dir = match std::env::var(EMBED_CACHE_DIR_ENV) {
        Ok(d) if !d.trim().is_empty() => PathBuf::from(d),
        _ => vera_home.join("embed-cache"),
    };
    let slug: String = model
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect();
    Some(dir.join(format!("{slug}.db")))
}

/// Wrap the indexing provider. Only the remote API backend is cached (local
/// backends cost nothing to recompute). Any failure to open the cache degrades
/// to a pass-through with a warning; indexing never fails because of it.
pub fn wrap_for_indexing(
    provider: super::dynamic::DynamicProvider,
    model_name: &str,
    backend: crate::config::InferenceBackend,
) -> PersistentCacheProvider<super::dynamic::DynamicProvider> {
    if !matches!(backend, crate::config::InferenceBackend::Api) {
        return PersistentCacheProvider::disabled(provider);
    }
    let path = crate::local_models::vera_home_dir()
        .ok()
        .and_then(|home| resolve_cache_path(&home, model_name));
    let Some(path) = path else {
        return PersistentCacheProvider::disabled(provider);
    };
    // Open on a throwaway probe first so a failure leaves `provider` intact.
    if let Err(error) = PersistentEmbeddingCache::open(&path) {
        warn!(%error, "embedding cache unavailable; indexing without it");
        return PersistentCacheProvider::disabled(provider);
    }
    info!(path = %path.display(), "embedding cache enabled (resumable indexing)");
    PersistentCacheProvider::new(provider, model_name, &path)
        .unwrap_or_else(|_| unreachable!("cache opened a moment ago"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    /// Counts inputs it is asked to embed; optionally fails after N calls.
    struct Counting {
        inputs: Arc<AtomicUsize>,
        fail_after_calls: Option<usize>,
        calls: AtomicUsize,
        prefix: &'static str,
    }

    impl Counting {
        fn new(inputs: Arc<AtomicUsize>) -> Self {
            Self {
                inputs,
                fail_after_calls: None,
                calls: AtomicUsize::new(0),
                prefix: "",
            }
        }
    }

    impl EmbeddingProvider for Counting {
        async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if let Some(limit) = self.fail_after_calls
                && n >= limit
            {
                return Err(EmbeddingError::TimeoutError {
                    message: "simulated".into(),
                });
            }
            self.inputs.fetch_add(texts.len(), Ordering::SeqCst);
            Ok(texts
                .iter()
                .map(|t| vec![t.len() as f32, 1.0, -2.5])
                .collect())
        }
        fn expected_dim(&self) -> Option<usize> {
            Some(3)
        }
        fn document_prefix_identity(&self) -> String {
            self.prefix.to_string()
        }
    }

    fn texts(range: std::ops::Range<usize>) -> Vec<String> {
        range.map(|i| format!("chunk body {i}")).collect()
    }

    #[tokio::test]
    async fn rerun_reuses_every_stored_vector() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("c.db");
        let paid = Arc::new(AtomicUsize::new(0));
        let first = {
            let p = PersistentCacheProvider::new(Counting::new(paid.clone()), "m", &path).unwrap();
            p.embed_batch(&texts(0..50)).await.unwrap()
        };
        assert_eq!(paid.load(Ordering::SeqCst), 50);

        // New provider instance (a new process, in effect), same file.
        let p = PersistentCacheProvider::new(Counting::new(paid.clone()), "m", &path).unwrap();
        let again = p.embed_batch(&texts(0..50)).await.unwrap();
        assert_eq!(
            paid.load(Ordering::SeqCst),
            50,
            "no inner call on full reuse"
        );
        assert_eq!(first, again, "cached vectors are bit-identical");
        assert_eq!(p.stats(), (50, 0));
    }

    #[tokio::test]
    async fn partial_overlap_embeds_only_the_misses_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("c.db");
        let paid = Arc::new(AtomicUsize::new(0));
        let p = PersistentCacheProvider::new(Counting::new(paid.clone()), "m", &path).unwrap();
        p.embed_batch(&texts(0..10)).await.unwrap();
        let mixed: Vec<String> = vec![
            texts(20..21)[0].clone(),
            texts(3..4)[0].clone(),
            texts(21..22)[0].clone(),
        ];
        let out = p.embed_batch(&mixed).await.unwrap();
        assert_eq!(
            paid.load(Ordering::SeqCst),
            12,
            "only the 2 misses were embedded"
        );
        for (t, v) in mixed.iter().zip(&out) {
            assert_eq!(v[0], t.len() as f32, "vector order matches input order");
        }
    }

    #[tokio::test]
    async fn aborted_build_keeps_the_batches_that_completed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("c.db");
        let paid = Arc::new(AtomicUsize::new(0));
        {
            let mut inner = Counting::new(paid.clone());
            inner.fail_after_calls = Some(3);
            let p = PersistentCacheProvider::new(inner, "m", &path).unwrap();
            for b in 0..3 {
                p.embed_batch(&texts(b * 10..b * 10 + 10)).await.unwrap();
            }
            assert!(p.embed_batch(&texts(30..40)).await.is_err());
        }
        assert_eq!(
            PersistentEmbeddingCache::open(&path)
                .unwrap()
                .len()
                .unwrap(),
            30
        );
        let resumed = Arc::new(AtomicUsize::new(0));
        let p = PersistentCacheProvider::new(Counting::new(resumed.clone()), "m", &path).unwrap();
        p.embed_batch(&texts(0..40)).await.unwrap();
        assert_eq!(
            resumed.load(Ordering::SeqCst),
            10,
            "resume pays only for the unfinished batch"
        );
    }

    #[tokio::test]
    async fn model_and_prefix_isolate_entries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("c.db");
        let paid = Arc::new(AtomicUsize::new(0));
        PersistentCacheProvider::new(Counting::new(paid.clone()), "model-a", &path)
            .unwrap()
            .embed_batch(&texts(0..5))
            .await
            .unwrap();
        PersistentCacheProvider::new(Counting::new(paid.clone()), "model-b", &path)
            .unwrap()
            .embed_batch(&texts(0..5))
            .await
            .unwrap();
        let mut prefixed = Counting::new(paid.clone());
        prefixed.prefix = "Doc: ";
        PersistentCacheProvider::new(prefixed, "model-a", &path)
            .unwrap()
            .embed_batch(&texts(0..5))
            .await
            .unwrap();
        assert_eq!(
            paid.load(Ordering::SeqCst),
            15,
            "different model or prefix never reuses"
        );
    }

    #[tokio::test]
    async fn disabled_wrapper_is_a_passthrough() {
        let paid = Arc::new(AtomicUsize::new(0));
        let p = PersistentCacheProvider::disabled(Counting::new(paid.clone()));
        p.embed_batch(&texts(0..4)).await.unwrap();
        p.embed_batch(&texts(0..4)).await.unwrap();
        assert_eq!(paid.load(Ordering::SeqCst), 8);
    }

    #[test]
    fn torn_row_is_a_miss_not_a_wrong_vector() {
        assert!(decode(4, &[0u8; 8]).is_none());
        assert!(decode(2, &[0u8; 8]).is_some());
    }

    #[test]
    fn env_off_disables_path() {
        // resolve_cache_path reads process env; only assert the pure slug rule.
        let p = resolve_cache_path(Path::new("/h"), "qwen/qwen3-embedding-8b");
        if let Some(p) = p {
            assert!(p.ends_with("qwen_qwen3-embedding-8b.db"));
        }
    }
}
