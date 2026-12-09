//! End-to-end: `vera index` must clean up its staging directory when a
//! supervisor sends SIGTERM (or SIGINT) mid-build.
//!
//! The vera-route indexer watchdog and systemd stop a job with SIGTERM before
//! SIGKILL. Before SIGTERM was handled, the default action killed the process
//! without unwinding, the staging guard's `Drop` never ran, and an orphaned
//! `.vera.build` was left next to the repo (the steambox incident shape).
#![cfg(unix)]

use std::io::Read;
use std::net::TcpListener;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// An "embedding API" that accepts connections, reads the request, and never
/// answers, so the build parks mid-embedding with `.vera.build` staged.
fn spawn_hanging_embedding_server() -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let requests = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&requests);
    let held = Arc::new(Mutex::new(Vec::new()));
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut buf = [0u8; 4096];
            let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
            if matches!(stream.read(&mut buf), Ok(n) if n > 0) {
                seen.fetch_add(1, Ordering::SeqCst);
            }
            held.lock().unwrap().push(stream);
        }
    });
    (url, requests)
}

fn wait_until(timeout: Duration, mut done: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if done() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    done()
}

fn spawn_index(repo: &Path, home: &Path, base_url: &str) -> Child {
    let mut command = Command::new(env!("CARGO_BIN_EXE_vera"));
    command
        .arg("index")
        .arg(repo)
        .arg("--no-progress")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .env("VERA_HOME", home)
        .env("VERA_NO_UPDATE_CHECK", "1")
        .env("EMBEDDING_MODEL_BASE_URL", base_url)
        .env("EMBEDDING_MODEL_ID", "signal-test-model")
        .env("EMBEDDING_MODEL_API_KEY", "signal-test-key")
        .env("RUST_LOG", "off");
    for key in [
        "VERA_BACKEND",
        "VERA_LOCAL",
        "VERA_EMBEDDING_MODEL_ALIASES",
        "RERANKER_MODEL_BASE_URL",
        "RERANKER_MODEL_ID",
        "RERANKER_MODEL_API_KEY",
    ] {
        command.env_remove(key);
    }
    command.spawn().expect("failed to spawn vera index")
}

fn wait_with_deadline(child: &mut Child, timeout: Duration) -> Option<std::process::ExitStatus> {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if let Some(status) = child.try_wait().unwrap() {
            return Some(status);
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    None
}

fn assert_signal_cleans_staging(signal: &str) {
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("repo");
    let home = tmp.path().join("home");
    std::fs::create_dir_all(repo.join("src")).unwrap();
    std::fs::create_dir_all(&home).unwrap();
    for index in 0..4 {
        std::fs::write(
            repo.join("src").join(format!("item_{index}.rs")),
            format!("pub fn item_{index}() -> usize {{ {index} }}\n"),
        )
        .unwrap();
    }
    let build_dir = repo.join(".vera.build");
    let live_dir = repo.join(".vera");

    let (base_url, requests) = spawn_hanging_embedding_server();
    let mut child = spawn_index(&repo, &home, &base_url);

    let parked = wait_until(Duration::from_secs(60), || {
        build_dir.exists() && requests.load(Ordering::SeqCst) > 0
    });
    if !parked {
        let _ = child.kill();
        let output = child.wait_with_output().unwrap();
        panic!(
            "vera index never parked mid-embedding with {} staged; stderr:\n{}",
            build_dir.display(),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let status = Command::new("kill")
        .args([signal, &child.id().to_string()])
        .status()
        .unwrap();
    assert!(status.success(), "kill {signal} failed");

    let Some(exit) = wait_with_deadline(&mut child, Duration::from_secs(30)) else {
        let _ = child.kill();
        let _ = child.wait();
        panic!("vera index did not stop within 30s of {signal}");
    };
    let mut stderr = String::new();
    if let Some(mut pipe) = child.stderr.take() {
        let _ = pipe.read_to_string(&mut stderr);
    }

    assert!(
        !exit.success(),
        "a cancelled index must not report success (stderr: {stderr})"
    );
    // Exited through the cancellation path, not killed by the signal.
    assert!(
        exit.code().is_some(),
        "vera index was killed by {signal} instead of handling it: {exit:?} (stderr: {stderr})"
    );
    assert!(
        !build_dir.exists(),
        "{signal} left {} behind (stderr: {stderr})",
        build_dir.display()
    );
    assert!(
        !live_dir.exists(),
        "a cancelled first build must not publish {}",
        live_dir.display()
    );
}

#[test]
fn sigterm_mid_build_removes_the_staging_directory() {
    assert_signal_cleans_staging("-TERM");
}

#[test]
fn sigint_mid_build_removes_the_staging_directory() {
    assert_signal_cleans_staging("-INT");
}
