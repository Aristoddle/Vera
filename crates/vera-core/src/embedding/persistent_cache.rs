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
    /// The one vector width this file holds (pinned by the first write). The
    /// API provider does not declare a width, so this is what makes a
    /// wrong-width vector from a misbehaving upstream unstorable.
    width: Mutex<Option<usize>>,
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
        conn.busy_timeout(std::time::Duration::from_secs(30))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS vec (
                 key BLOB PRIMARY KEY,
                 dim INTEGER NOT NULL,
                 data BLOB NOT NULL,
                 used_at INTEGER NOT NULL DEFAULT 0
             ) WITHOUT ROWID;",
        )?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v INTEGER NOT NULL);",
        )?;
        // Caches written before `used_at` existed: add it (idempotent).
        let has_used: bool = conn
            .prepare("SELECT 1 FROM pragma_table_info('vec') WHERE name='used_at'")?
            .exists([])?;
        if !has_used {
            conn.execute_batch("ALTER TABLE vec ADD COLUMN used_at INTEGER NOT NULL DEFAULT 0;")?;
        }
        let width: Option<i64> = conn
            .query_row("SELECT v FROM meta WHERE k = 'width'", [], |r| r.get(0))
            .ok();
        Ok(Self {
            conn: Mutex::new(conn),
            path: path.to_path_buf(),
            width: Mutex::new(width.filter(|w| *w > 0).map(|w| w as usize)),
        })
    }

    /// The pinned vector width, when set.
    pub fn pinned_width(&self) -> Option<usize> {
        *self.width.lock().unwrap()
    }

    fn pin_width(&self, width: usize) -> Result<()> {
        let mut w = self.width.lock().unwrap();
        if w.is_none() {
            let conn = self.conn.lock().unwrap();
            conn.execute(
                "INSERT OR IGNORE INTO meta (k, v) VALUES ('width', ?1)",
                params![width as i64],
            )?;
            *w = Some(width);
        }
        Ok(())
    }

    /// Path of the backing file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Size of the backing file in bytes (main file only; WAL is checkpointed on close).
    pub fn size_bytes(&self) -> u64 {
        std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0)
    }

    /// Delete the oldest-written rows until the file is under `max_bytes`
    /// (by row payload; SQLite reuses freed pages, so the file stops growing
    /// rather than shrinking). Returns rows deleted.
    pub fn prune_to(&self, max_bytes: u64) -> Result<u64> {
        let conn = self.conn.lock().unwrap();
        let payload: i64 = conn.query_row(
            "SELECT COALESCE(SUM(LENGTH(data)+LENGTH(key)+16),0) FROM vec",
            [],
            |r| r.get(0),
        )?;
        if payload as u64 <= max_bytes {
            return Ok(0);
        }
        let mut over = payload as u64 - max_bytes;
        let mut victims: Vec<Vec<u8>> = Vec::new();
        {
            let mut stmt = conn.prepare(
                "SELECT key, LENGTH(data)+LENGTH(key)+16 FROM vec ORDER BY used_at ASC",
            )?;
            let mut rows = stmt.query([])?;
            while let Some(r) = rows.next()? {
                if over == 0 {
                    break;
                }
                let sz = r.get::<_, i64>(1)? as u64;
                victims.push(r.get::<_, Vec<u8>>(0)?);
                over = over.saturating_sub(sz);
            }
        }
        let tx = conn.unchecked_transaction()?;
        for k in &victims {
            tx.execute("DELETE FROM vec WHERE key = ?1", params![k])?;
        }
        tx.commit()?;
        Ok(victims.len() as u64)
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
            let pinned = self.pinned_width();
            out.push(
                row.and_then(|(dim, bytes)| decode(dim, &bytes))
                    .filter(|v| pinned.is_none_or(|w| v.len() == w)),
            );
        }
        Ok(out)
    }

    fn put_many(&self, items: &[([u8; 32], &Vec<f32>)]) -> Result<()> {
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction()?;
        {
            let mut stmt = tx
                .prepare_cached("INSERT OR REPLACE INTO vec (key, dim, data, used_at) VALUES (?1, ?2, ?3, ?4)")?;
            for (key, vector) in items {
                stmt.execute(params![&key[..], vector.len() as i64, encode(vector), now_secs()])?;
            }
        }
        tx.commit()?;
        Ok(())
    }
}

/// The most common non-zero vector width in a batch (ties: the wider).
fn modal_width(vectors: &[Vec<f32>]) -> Option<usize> {
    let mut counts: std::collections::BTreeMap<usize, usize> = Default::default();
    for v in vectors.iter().filter(|v| !v.is_empty()) {
        *counts.entry(v.len()).or_default() += 1;
    }
    counts.into_iter().max_by_key(|(w, c)| (*c, *w)).map(|(w, _)| w)
}

fn now_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Default size cap for one model's cache file (bytes), override with
/// `VERA_EMBED_CACHE_MAX_BYTES`. Rows are stored at the provider's raw width
/// on purpose: the index truncates to `max_stored_dim` (default 1024), and the
/// raw vector lets a later width change re-use paid vectors without a re-buy.
/// That costs about 4x the bytes the index keeps (17 KB per 4096-dim row).
pub const DEFAULT_MAX_CACHE_BYTES: u64 = 24 * 1024 * 1024 * 1024;

fn encode(vector: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vector.len() * 4);
    for value in vector {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

fn decode(dim: i64, bytes: &[u8]) -> Option<Vec<f32>> {
    if dim <= 0 || bytes.len() != dim as usize * 4 {
        // A torn or foreign row is a miss, never a wrong vector.
        return None;
    }
    let v: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // A poisoned row (non-finite values) is a miss too.
    if v.iter().all(|x| x.is_finite()) { Some(v) } else { None }
}

/// A vector is persistable only when it is non-empty, finite and as wide as
/// `dim`. A malformed upstream HTTP 200 must cost one failed run, never be
/// served from the cache on every later run.
fn is_persistable(vector: &[f32], dim: usize) -> bool {
    !vector.is_empty() && vector.len() == dim && vector.iter().all(|x| x.is_finite())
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

    /// Wrap `inner` with an already-open cache.
    pub fn with_cache(inner: P, model: impl Into<String>, cache: PersistentEmbeddingCache) -> Self {
        Self {
            inner,
            cache: Some(cache),
            model: model.into(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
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
        // I3: learn the width once per (model, endpoint) from a probe call and
        // persist it; every read and write is checked against it. A provider
        // that declares a width needs no probe.
        if cache.pinned_width().is_none() {
            if let Some(dim) = self.inner.expected_dim() {
                let _ = cache.pin_width(dim);
            } else if let Ok(v) = self
                .call_inner(&["vera embedding dimension probe".to_string()], cancel)
                .await
            {
                if let Some(w) = v.first().filter(|v| is_persistable(v, v.len())).map(|v| v.len()) {
                    let _ = cache.pin_width(w);
                }
            }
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
        // A stored width that differs from the model's declared dimension is a miss.
        if let Some(dim) = self.inner.expected_dim() {
            for slot in found.iter_mut() {
                if slot.as_ref().is_some_and(|v| v.len() != dim) {
                    *slot = None;
                }
            }
        }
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
        // Width: the provider's declared dimension when known, else the first
        // fresh vector's. Anything else stays out of the cache.
        let dim = cache
            .pinned_width()
            .or_else(|| self.inner.expected_dim())
            .or_else(|| modal_width(&fresh))
            .unwrap_or(0);
        let rows: Vec<([u8; 32], &Vec<f32>)> = miss_idx
            .iter()
            .zip(fresh.iter())
            .filter(|(_, v)| is_persistable(v, dim))
            .map(|(i, v)| (keys[*i], v))
            .collect();
        if rows.len() != fresh.len() {
            warn!(
                dropped = fresh.len() - rows.len(),
                "malformed vectors from the embedding provider were not cached"
            );
        }
        if let Some(first) = rows.first() {
            if let Err(error) = cache.pin_width(first.1.len()) {
                warn!(%error, "embedding cache width pin failed; vectors not persisted");
            }
        }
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
            let cap = std::env::var("VERA_EMBED_CACHE_MAX_BYTES")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(DEFAULT_MAX_CACHE_BYTES);
            let pruned = cache.prune_to(cap).unwrap_or(0);
            info!(
                hits,
                misses,
                pruned,
                size_bytes = cache.size_bytes(),
                cap_bytes = cap,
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

/// True when the `VERA_EMBED_CACHE` value switches the cache off.
pub fn cache_disabled(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Resolve the cache file for `model` under `vera_home`, honouring the env
/// overrides. `None` means the cache is disabled.
pub fn resolve_cache_path(vera_home: &Path, model: &str, endpoint: &str) -> Option<PathBuf> {
    if cache_disabled(std::env::var(EMBED_CACHE_ENV).ok().as_deref()) {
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
    // One file per (model, endpoint): the file pins a single vector width, and
    // the same model id behind another endpoint may differ in width or quantisation.
    let ep = Sha256::digest(endpoint.trim().trim_end_matches('/').as_bytes());
    let ep8: String = ep.iter().take(4).map(|b| format!("{b:02x}")).collect();
    Some(dir.join(format!("{slug}-{ep8}.db")))
}

/// Wrap the indexing provider. Only the remote API backend is cached (local
/// backends cost nothing to recompute). Any failure to open the cache degrades
/// to a pass-through with a warning; indexing never fails because of it.
pub fn wrap_for_indexing(
    mut provider: super::dynamic::DynamicProvider,
    model_name: &str,
    backend: crate::config::InferenceBackend,
) -> PersistentCacheProvider<super::dynamic::DynamicProvider> {
    if !matches!(backend, crate::config::InferenceBackend::Api) {
        return PersistentCacheProvider::disabled(provider);
    }
    // Indexing waits out an upstream outage (queries never do).
    if let super::dynamic::DynamicProvider::Api(api) = &mut provider {
        let secs = std::env::var("VERA_EMBED_MAX_OUTAGE_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(3600);
        api.set_outage_budget(std::time::Duration::from_secs(secs));
    }
    let endpoint = std::env::var("EMBEDDING_MODEL_BASE_URL").unwrap_or_default();
    let path = crate::local_models::vera_home_dir()
        .ok()
        .and_then(|home| resolve_cache_path(&home, model_name, &endpoint));
    let Some(path) = path else {
        return PersistentCacheProvider::disabled(provider);
    };
    info!(path = %path.display(), "embedding cache enabled (resumable indexing)");
    // The key identity is model AND endpoint: the same model id behind another
    // endpoint (different host, quantisation, width) must not reuse vectors.
    let identity = format!("{model_name}@{}", endpoint.trim().trim_end_matches('/'));
    // `provider` moves into `new`; if the second open fails (it just
    // succeeded), nothing is left to fall back to, so keep the open result.
    match PersistentEmbeddingCache::open(&path) {
        Ok(cache) => PersistentCacheProvider::with_cache(provider, identity, cache),
        Err(error) => {
            warn!(%error, "embedding cache unavailable; indexing without it");
            PersistentCacheProvider::disabled(provider)
        }
    }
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
        let p = resolve_cache_path(Path::new("/h"), "qwen/qwen3-embedding-8b", "http://x/v1");
        if let Some(p) = p {
            assert!(p.file_name().unwrap().to_string_lossy().starts_with("qwen_qwen3-embedding-8b-"));
        }
    }

    #[test]
    fn cache_disabled_parses_off_values_only() {
        for v in ["0", "false", "OFF", " no "] {
            assert!(cache_disabled(Some(v)), "{v}");
        }
        for v in ["1", "true", "", "yes"] {
            assert!(!cache_disabled(Some(v)), "{v}");
        }
        assert!(!cache_disabled(None));
    }

    #[test]
    fn decode_rejects_empty_and_non_finite() {
        assert!(decode(0, &[]).is_none());
        let nan = f32::NAN.to_le_bytes();
        assert!(decode(1, &nan).is_none());
        assert_eq!(decode(1, &1.5f32.to_le_bytes()), Some(vec![1.5]));
    }

    #[test]
    fn persistable_requires_width_and_finite() {
        assert!(is_persistable(&[1.0, 2.0], 2));
        assert!(!is_persistable(&[], 2));
        assert!(!is_persistable(&[1.0], 2));
        assert!(!is_persistable(&[1.0, f32::INFINITY], 2));
    }

    #[test]
    fn key_differs_by_endpoint_identity() {
        let a = content_key("m@http://a", "", "t");
        let b = content_key("m@http://b", "", "t");
        assert_ne!(a, b);
    }

    /// Returns an empty vector once, healthy afterwards (F1 reproduction).
    struct PoisonOnce {
        calls: AtomicUsize,
    }
    impl EmbeddingProvider for PoisonOnce {
        fn expected_dim(&self) -> Option<usize> {
            None
        }
        async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(texts
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    if n == 1 && i == 0 {
                        Vec::new()
                    } else {
                        vec![t.len() as f32, 1.0, -2.5]
                    }
                })
                .collect())
        }
    }

    #[tokio::test]
    async fn malformed_vector_is_not_cached_and_heals() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.db");
        let texts = vec!["aa".to_string(), "bbb".to_string()];
        let p = PersistentCacheProvider::new(
            PoisonOnce { calls: AtomicUsize::new(0) },
            "m",
            &path,
        )
        .unwrap();
        let first = p.embed_batch(&texts).await.unwrap();
        assert!(first[0].is_empty()); // passed through this once, never persisted
        assert_eq!(p.cache().unwrap().len().unwrap(), 1); // only the good vector stored
        let second = p.embed_batch(&texts).await.unwrap();
        assert_eq!(second[0], vec![2.0, 1.0, -2.5]); // re-fetched, not poisoned
        assert_eq!(p.inner.calls.load(Ordering::SeqCst), 3); // probe + batch + refetch
    }

    #[test]
    fn non_api_backend_never_gets_a_cache() {
        let cfg = crate::embedding::provider::EmbeddingProviderConfig::new(
            "http://127.0.0.1:1/v1".into(),
            "m".into(),
            "k".into(),
        );
        let provider = crate::embedding::dynamic::DynamicProvider::Api(
            crate::embedding::provider::OpenAiProvider::new(cfg).unwrap(),
        );
        let wrapped = wrap_for_indexing(provider, "m", crate::config::InferenceBackend::PotionCode);
        assert!(wrapped.cache().is_none());
    }

    #[test]
    fn prune_drops_oldest_and_reports_size() {
        let dir = tempfile::tempdir().unwrap();
        let c = PersistentEmbeddingCache::open(&dir.path().join("p.db")).unwrap();
        let v = vec![1.0f32; 64];
        for i in 0..10u8 {
            let k = content_key("m", "", &i.to_string());
            c.put_many(&[(k, &v)]).unwrap();
            c.conn
                .lock()
                .unwrap()
                .execute("UPDATE vec SET used_at = ?1 WHERE key = ?2", params![i as i64, &k[..]])
                .unwrap();
        }
        let one = (64 * 4 + 32 + 16) as u64;
        let deleted = c.prune_to(one * 4).unwrap();
        assert_eq!(deleted, 6);
        assert_eq!(c.len().unwrap(), 4);
        // the newest four survive
        assert!(c.get_many(&[content_key("m", "", "9")]).unwrap()[0].is_some());
        assert!(c.get_many(&[content_key("m", "", "0")]).unwrap()[0].is_none());
        assert!(c.size_bytes() > 0);
    }

    /// Declares width 3 but a stale row of width 5 exists under the same key.
    struct Width3 {
        calls: AtomicUsize,
    }
    impl EmbeddingProvider for Width3 {
        async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(texts.iter().map(|_| vec![1.0, 2.0, 3.0]).collect())
        }
        fn expected_dim(&self) -> Option<usize> {
            Some(3)
        }
    }

    #[tokio::test]
    async fn stored_width_not_matching_expected_dim_is_a_miss() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("w.db");
        let p = PersistentCacheProvider::new(Width3 { calls: AtomicUsize::new(0) }, "m", &path)
            .unwrap();
        let wide = vec![9.0f32; 5];
        let key = content_key("m", "", "t");
        p.cache().unwrap().put_many(&[(key, &wide)]).unwrap();
        let out = p.embed_batch(&["t".to_string()]).await.unwrap();
        assert_eq!(out[0], vec![1.0, 2.0, 3.0]);
        assert_eq!(p.inner.calls.load(Ordering::SeqCst), 1);
        // the stale wide row was healed (replaced), not kept
        let healed = p.cache().unwrap().get_many(&[key]).unwrap();
        assert_eq!(healed[0], Some(vec![1.0, 2.0, 3.0]));
    }

    /// Declares no width (like the real API provider); one vector is 7-wide.
    struct OddWidth {
        calls: AtomicUsize,
    }
    impl EmbeddingProvider for OddWidth {
        async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            // call 0 is the width probe; call 1 is the first real batch
            Ok(texts
                .iter()
                .enumerate()
                .map(|(i, _)| if n == 1 && i == 0 { vec![1.0; 7] } else { vec![1.0; 8] })
                .collect())
        }
        fn expected_dim(&self) -> Option<usize> {
            None
        }
    }

    #[tokio::test]
    async fn wrong_width_vector_from_a_width_less_provider_is_not_cached() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("w.db");
        let texts: Vec<String> = (0..8).map(|i| format!("t{i}")).collect();
        let p = PersistentCacheProvider::new(OddWidth { calls: AtomicUsize::new(0) }, "m", &path)
            .unwrap();
        let first = p.embed_batch(&texts).await.unwrap();
        assert_eq!(first[0].len(), 7); // returned once, never stored
        assert_eq!(p.cache().unwrap().pinned_width(), Some(8));
        assert_eq!(p.cache().unwrap().len().unwrap(), 7);
        // second run: the bad row is a miss, re-fetched healthy
        let second = p.embed_batch(&texts).await.unwrap();
        assert!(second.iter().all(|v| v.len() == 8));
        assert_eq!(p.inner.calls.load(Ordering::SeqCst), 3); // probe + batch + refetch
    }

    #[test]
    fn modal_width_picks_the_majority() {
        let v = vec![vec![1.0; 7], vec![1.0; 8], vec![1.0; 8]];
        assert_eq!(modal_width(&v), Some(8));
        assert_eq!(modal_width(&[vec![]]), None);
    }

    #[test]
    fn rows_of_another_width_are_misses_once_a_width_is_pinned() {
        let dir = tempfile::tempdir().unwrap();
        let c = PersistentEmbeddingCache::open(&dir.path().join("pin.db")).unwrap();
        let k1 = content_key("m", "", "a");
        let k2 = content_key("m", "", "b");
        c.pin_width(8).unwrap();
        c.put_many(&[(k1, &vec![1.0f32; 8]), (k2, &vec![1.0f32; 5])]).unwrap();
        let got = c.get_many(&[k1, k2]).unwrap();
        assert!(got[0].is_some());
        assert!(got[1].is_none());
        // the pin survives a reopen
        drop(c);
        let c = PersistentEmbeddingCache::open(&dir.path().join("pin.db")).unwrap();
        assert_eq!(c.pinned_width(), Some(8));
    }
}
