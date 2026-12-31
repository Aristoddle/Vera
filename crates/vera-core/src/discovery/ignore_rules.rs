//! Ignore-file decisions for a single path, without walking the tree.
//!
//! `discover_files` leaves these decisions to `ignore::WalkBuilder`, which has
//! no public way to classify one path. This follows the same order: rules are
//! read from the path's directory upwards, the nearest match of each kind wins,
//! kinds rank `.veraignore`, `.ignore`, `.gitignore`, `info/exclude`, global,
//! and nothing below an ignored directory can be re-included.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use ignore::Match;
use ignore::gitignore::{Gitignore, GitignoreBuilder};
use tracing::warn;

use super::IgnoreStrategy;

/// Rules are cached for the life of the value, so build a new one to pick up
/// edits to ignore files.
pub(super) struct IgnoreRules {
    root: PathBuf,
    use_veraignore: bool,
    use_gitignore: bool,
    global: Option<Gitignore>,
    dir_rules: Mutex<HashMap<PathBuf, Arc<DirRules>>>,
    ignored_dirs: Mutex<HashMap<PathBuf, bool>>,
}

struct DirRules {
    veraignore: Option<Gitignore>,
    dot_ignore: Option<Gitignore>,
    gitignore: Option<Gitignore>,
    git_exclude: Option<Gitignore>,
}

impl IgnoreRules {
    pub(super) fn new(canonical_root: &Path, strategy: &IgnoreStrategy) -> Self {
        let global = strategy.use_gitignore.then(|| {
            let (matcher, err) = Gitignore::global();
            if let Some(err) = err {
                warn!(error = %err, "global gitignore parse warning");
            }
            matcher
        });
        Self {
            root: canonical_root.to_path_buf(),
            use_veraignore: strategy.use_veraignore,
            use_gitignore: strategy.use_gitignore,
            global,
            dir_rules: Mutex::default(),
            ignored_dirs: Mutex::default(),
        }
    }

    /// True if discovery would skip `relative` because of an ignore file.
    pub(super) fn is_ignored(&self, relative: &Path) -> bool {
        if relative.as_os_str().is_empty() {
            return false;
        }
        if relative
            .parent()
            .is_some_and(|parent| self.is_dir_ignored(parent))
        {
            return true;
        }
        let path = self.root.join(relative);
        // The walker does not follow links, so a linked directory is not a directory.
        let is_dir = std::fs::symlink_metadata(&path).is_ok_and(|meta| meta.is_dir());
        self.matches(&path, is_dir)
    }

    fn is_dir_ignored(&self, relative: &Path) -> bool {
        let Some(parent) = relative.parent() else {
            return false;
        };
        if let Some(known) = lock(&self.ignored_dirs).get(relative) {
            return *known;
        }
        let ignored = self.is_dir_ignored(parent) || self.matches(&self.root.join(relative), true);
        lock(&self.ignored_dirs).insert(relative.to_path_buf(), ignored);
        ignored
    }

    fn matches(&self, path: &Path, is_dir: bool) -> bool {
        let (mut vera, mut dot, mut git, mut exclude) = (None, None, None, None);
        // Discovery sets `require_git(false)`, so git rules cross repository roots.
        for dir in path.ancestors().skip(1) {
            let rules = self.rules_for(dir);
            vera = vera.or_else(|| verdict(rules.veraignore.as_ref(), path, is_dir));
            dot = dot.or_else(|| verdict(rules.dot_ignore.as_ref(), path, is_dir));
            git = git.or_else(|| verdict(rules.gitignore.as_ref(), path, is_dir));
            exclude = exclude.or_else(|| verdict(rules.git_exclude.as_ref(), path, is_dir));
        }
        vera.or(dot)
            .or(git)
            .or(exclude)
            .or_else(|| verdict(self.global.as_ref(), path, is_dir))
            .unwrap_or(false)
    }

    fn rules_for(&self, dir: &Path) -> Arc<DirRules> {
        if let Some(rules) = lock(&self.dir_rules).get(dir) {
            return Arc::clone(rules);
        }
        // The walker matches names it listed, so `.GITIGNORE` is not a policy
        // file even where the filesystem ignores case. Above the root it probes.
        let listed = dir.starts_with(&self.root);
        let has = |name: &str| dir.join(name).exists() && (!listed || lists_name(dir, name));
        let load =
            |name: &str, enabled: bool| (enabled && has(name)).then(|| load(dir, name)).flatten();
        let rules = Arc::new(DirRules {
            veraignore: load(".veraignore", self.use_veraignore),
            dot_ignore: load(".ignore", true),
            gitignore: load(".gitignore", self.use_gitignore),
            git_exclude: (self.use_gitignore && has(".git"))
                .then(|| load_git_exclude(dir))
                .flatten(),
        });
        lock(&self.dir_rules).insert(dir.to_path_buf(), Arc::clone(&rules));
        rules
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `Some(true)` for an ignore match, `Some(false)` for a re-include.
fn verdict(matcher: Option<&Gitignore>, path: &Path, is_dir: bool) -> Option<bool> {
    match matcher?.matched(path, is_dir) {
        Match::Ignore(_) => Some(true),
        Match::Whitelist(_) => Some(false),
        Match::None => None,
    }
}

fn lists_name(dir: &Path, name: &str) -> bool {
    std::fs::read_dir(dir).is_ok_and(|entries| entries.flatten().any(|e| e.file_name() == name))
}

fn load(dir: &Path, filename: &str) -> Option<Gitignore> {
    let file = dir.join(filename);
    if !file.is_file() {
        return None;
    }
    let (matcher, err) = Gitignore::new(&file);
    if let Some(err) = err {
        warn!(file = %file.display(), error = %err, "ignore file parse warning");
    }
    Some(matcher)
}

fn load_git_exclude(repo_root: &Path) -> Option<Gitignore> {
    let exclude = git_common_dir(repo_root)?.join("info/exclude");
    if !exclude.is_file() {
        return None;
    }
    let mut builder = GitignoreBuilder::new(repo_root);
    if let Some(err) = builder.add(&exclude) {
        warn!(file = %exclude.display(), error = %err, "git exclude parse warning");
    }
    builder.build().ok()
}

/// Mirrors the walker's private `resolve_git_commondir`, including that a
/// `.git` file without a `commondir` (a submodule) has no exclude file.
fn git_common_dir(repo_root: &Path) -> Option<PathBuf> {
    let dot_git = repo_root.join(".git");
    if !std::fs::symlink_metadata(&dot_git).ok()?.is_file() {
        return Some(dot_git);
    }
    let git_dir = PathBuf::from(first_line(&dot_git)?.strip_prefix("gitdir: ")?);
    let common = first_line(&git_dir.join("commondir"))?;
    Some(if common.starts_with('.') {
        git_dir.join(common)
    } else {
        PathBuf::from(common)
    })
}

fn first_line(file: &Path) -> Option<String> {
    let reader = BufReader::new(File::open(file).ok()?);
    reader.lines().next()?.ok()
}
