//! FI-90: `cortex repair --generator ai:MODEL --json` reports what its model
//! calls cost in `model_usage`, against a local OpenAI-compatible stub. A
//! count the reply did not carry is `null`, never 0, and so is a total over
//! calls when one of them lacks it.
#![cfg(feature = "ai")]

mod common;
#[path = "../../axon-core/tests/script_spawn/mod.rs"]
mod script_spawn;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

fn axon_bin() -> PathBuf {
    script_spawn::workspace_bin(
        "AXON_BIN",
        &[
            "build",
            "-p",
            "axon-core",
            "--no-default-features",
            "--bin",
            "axon",
        ],
        "axon",
    )
}

/// The fix for `broken.ax`'s `double`, as CERE answers it: usage with the
/// reasoning count and the `cere` block.
const CERE_FIX: &str = r#"{"id":"c1","object":"chat.completion","model":"Inkling-2-Mini","choices":[{"index":0,"message":{"role":"assistant","content":"    n * 2","reasoning_content":"double multiplies"},"finish_reason":"stop"}],"usage":{"prompt_tokens":812,"completion_tokens":40,"total_tokens":852,"completion_tokens_details":{"reasoning_tokens":31},"cere":{"device_ms":412,"queue_ms":3}}}"#;
/// A reply cut at the cap by a server that reports no reasoning count and no
/// `cere` block.
const PLAIN_CUT: &str = r#"{"id":"c2","object":"chat.completion","model":"Inkling-2-Mini","choices":[{"index":0,"message":{"role":"assistant","content":null},"finish_reason":"length"}],"usage":{"prompt_tokens":812,"completion_tokens":1024,"total_tokens":1836}}"#;
/// A CERE reply cut at the cap: the whole cap spent reasoning.
const CERE_CUT: &str = r#"{"id":"c3","object":"chat.completion","model":"Inkling-2-Mini","choices":[{"index":0,"message":{"role":"assistant","content":null,"reasoning_content":"Let me think"},"finish_reason":"length"}],"usage":{"prompt_tokens":812,"completion_tokens":1024,"total_tokens":1836,"completion_tokens_details":{"reasoning_tokens":1024},"cere":{"device_ms":9100,"queue_ms":0}}}"#;

/// A loopback server answering request `i` with `replies[i]` (the last one
/// once they run out) until dropped.
struct Stub {
    base: String,
    requests: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Stub {
    fn serve(reply: &'static str) -> Stub {
        Stub::serve_seq(vec![reply])
    }

    fn serve_seq(replies: Vec<&'static str>) -> Stub {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let (n, halt) = (requests.clone(), stop.clone());
        let thread = std::thread::spawn(move || {
            while !halt.load(Ordering::Relaxed) {
                let mut conn = match listener.accept() {
                    Ok((c, _)) => c,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                        continue;
                    }
                    Err(e) => panic!("accept: {e}"),
                };
                conn.set_nonblocking(false).unwrap();
                conn.set_read_timeout(Some(std::time::Duration::from_secs(20)))
                    .unwrap();
                let mut got = Vec::new();
                let mut buf = [0u8; 8192];
                let complete = loop {
                    let k = conn.read(&mut buf).unwrap_or(0);
                    if k == 0 {
                        break false;
                    }
                    got.extend_from_slice(&buf[..k]);
                    let Some(end) = got.windows(4).position(|w| w == b"\r\n\r\n") else {
                        continue;
                    };
                    let head = String::from_utf8_lossy(&got[..end]).to_ascii_lowercase();
                    let len: usize = head
                        .lines()
                        .find_map(|l| l.strip_prefix("content-length:"))
                        .and_then(|v| v.trim().parse().ok())
                        .unwrap_or(0);
                    if got.len() >= end + 4 + len {
                        break true;
                    }
                };
                if complete {
                    let i = n.fetch_add(1, Ordering::SeqCst);
                    let reply = replies[i.min(replies.len() - 1)];
                    let _ = write!(
                        conn,
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{reply}",
                        reply.len()
                    );
                }
            }
        });
        Stub {
            base,
            requests,
            stop,
            thread: Some(thread),
        }
    }
}

impl Drop for Stub {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn workspace(name: &str) -> PathBuf {
    let ws = std::env::temp_dir().join(format!("cortex_usage_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ws);
    std::fs::create_dir_all(&ws).unwrap();
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/broken.ax");
    std::fs::copy(src, ws.join("broken.ax")).unwrap();
    ws
}

/// `cortex repair ... --json` on `broken.ax` with `generator`, the OpenAI
/// codec pointed at `base`; the exit code and the parsed record.
fn repair(name: &str, generator: &str, base: &str, extra: &[&str]) -> (i32, serde_json::Value) {
    repair_with(name, generator, base, extra, &[])
}

/// [`repair`] with the extra environment `env`.
fn repair_with(
    name: &str,
    generator: &str,
    base: &str,
    extra: &[&str],
    env: &[(&str, &str)],
) -> (i32, serde_json::Value) {
    let ws = workspace(name);
    let mut cmd = common::cortex();
    for k in [
        "AXON_AI_MOCK",
        "AXON_DOTENV",
        "AXON_DOTENV_WALK",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_BASE_URL",
        "AXON_CORTEX_AI_MAX_TOKENS",
        "AXON_CORTEX_AI_REASONING_EFFORT",
        "AXON_CORTEX_AI_TIMEOUT_MS",
        "AXON_CORTEX_AI_SALVAGE",
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ] {
        cmd.env_remove(k);
    }
    let out = cmd
        .current_dir(&ws)
        .env("AXON_AI_PROVIDER", "openai")
        .env("AXON_AI_BASE_URL", base)
        .env("AXON_AI_API_KEY", "test-key")
        .args(["repair", "--workspace"])
        .arg(&ws)
        .args(["--file", "broken.ax", "--symbol", "double"])
        .args(["--check", "hidden_completion", "--axon"])
        .arg(axon_bin())
        .args([
            "--write-prefix",
            "broken.ax",
            "--generator",
            generator,
            "--json",
        ])
        .args(extra)
        .envs(env.iter().copied())
        .output()
        .expect("run cortex");
    let _ = std::fs::remove_dir_all(&ws);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let record = serde_json::from_str(stdout.trim()).unwrap_or_else(|e| {
        panic!(
            "not one JSON record ({e}):\n{stdout}\n{}",
            String::from_utf8_lossy(&out.stderr)
        )
    });
    (out.status.code().unwrap_or(-1), record)
}

/// A repaired run: one call, every count CERE reported, and totals equal to
/// it.
#[test]
fn an_ai_repair_reports_each_model_call_and_the_totals() {
    let stub = Stub::serve(CERE_FIX);
    let (code, v) = repair("fix", "ai:Inkling-2-Mini", &stub.base, &[]);
    assert_eq!(code, 0, "{v}");
    assert_eq!(v["schema"], "cortex-repair/1");
    assert_eq!(stub.requests.load(Ordering::SeqCst), 1);
    let usage = &v["model_usage"];
    let calls = usage["calls"].as_array().expect("model_usage.calls");
    assert_eq!(calls.len(), 1, "{usage}");
    let c = &calls[0];
    assert_eq!(c["prompt_tokens"], 812);
    assert_eq!(c["completion_tokens"], 40);
    assert_eq!(c["reasoning_tokens"], 31);
    assert_eq!(c["finish_reason"], "stop");
    assert_eq!(c["device_ms"], 412);
    assert_eq!(c["queue_ms"], 3);
    assert_eq!(c["salvage"], false);
    assert!(c["latency_ms"].is_u64(), "{c}");
    for k in [
        "prompt_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "latency_ms",
        "device_ms",
        "queue_ms",
    ] {
        assert_eq!(usage["totals"][k], c[k], "{k}");
    }
}

/// A reply cut at the cap is still a call with its usage; what the server
/// did not report is `null` in the call and in the totals, never 0.
#[test]
fn a_cut_reply_records_its_usage_and_unreported_counts_stay_null() {
    let stub = Stub::serve(PLAIN_CUT);
    let (code, v) = repair(
        "cut",
        "ai:Inkling-2-Mini",
        &stub.base,
        &["--max-proposals", "1"],
    );
    assert_ne!(code, 0, "{v}");
    assert_eq!(stub.requests.load(Ordering::SeqCst), 1);
    let usage = &v["model_usage"];
    let c = &usage["calls"][0];
    assert_eq!(usage["calls"].as_array().map(Vec::len), Some(1), "{usage}");
    assert_eq!(c["finish_reason"], "length");
    assert_eq!(c["completion_tokens"], 1024);
    for k in ["reasoning_tokens", "device_ms", "queue_ms"] {
        assert!(c[k].is_null(), "{k}: {c}");
        assert!(usage["totals"][k].is_null(), "{k}: {usage}");
    }
    assert_eq!(usage["totals"]["completion_tokens"], 1024);
}

/// A reply cut at the cap and its salvage follow-up are two calls, the
/// second marked `salvage`, and the totals sum both.
#[test]
fn a_salvaged_cut_reply_records_both_calls_and_sums_them() {
    let stub = Stub::serve_seq(vec![CERE_CUT, CERE_FIX]);
    let (code, v) = repair_with(
        "salvage",
        "ai:Inkling-2-Mini",
        &stub.base,
        &["--max-proposals", "1"],
        &[("AXON_CORTEX_AI_SALVAGE", "1")],
    );
    assert_eq!(code, 0, "{v}");
    assert_eq!(stub.requests.load(Ordering::SeqCst), 2);
    let usage = &v["model_usage"];
    let calls = usage["calls"].as_array().expect("model_usage.calls");
    assert_eq!(calls.len(), 2, "{usage}");
    let (cut, follow) = (&calls[0], &calls[1]);
    assert_eq!(cut["salvage"], false);
    assert_eq!(cut["finish_reason"], "length");
    assert_eq!(cut["completion_tokens"], 1024);
    assert_eq!(cut["reasoning_tokens"], 1024);
    assert_eq!(cut["device_ms"], 9100);
    assert_eq!(follow["salvage"], true);
    assert_eq!(follow["finish_reason"], "stop");
    assert_eq!(follow["completion_tokens"], 40);
    let totals = &usage["totals"];
    assert_eq!(totals["prompt_tokens"], 812 + 812);
    assert_eq!(totals["completion_tokens"], 1024 + 40);
    assert_eq!(totals["reasoning_tokens"], 1024 + 31);
    assert_eq!(totals["device_ms"], 9100 + 412);
    assert_eq!(totals["queue_ms"], 3);
    assert_eq!(
        totals["latency_ms"].as_u64(),
        Some(cut["latency_ms"].as_u64().unwrap() + follow["latency_ms"].as_u64().unwrap())
    );
}

/// `literal:` sends no model request: no `model_usage` block at all.
#[test]
fn a_literal_repair_has_no_model_usage_block() {
    let stub = Stub::serve(CERE_FIX);
    let (code, v) = repair("literal", "literal:\n    n * 2\n", &stub.base, &[]);
    assert_eq!(code, 0, "{v}");
    assert!(v.get("model_usage").is_none(), "{v}");
    assert_eq!(stub.requests.load(Ordering::SeqCst), 0);
}
