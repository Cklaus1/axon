#![cfg(feature = "ai")]
//! `AXON_CORTEX_AI_SALVAGE` end to end: `cortex repair --generator ai:MODEL`
//! against a local stub of an OpenAI-compatible server. A reply cut at the
//! cap gets one follow-up only with the variable at `1`; its body goes through
//! the same validation, grant and hidden check as any proposal, and the
//! `cortex-repair/1` record says it was salvaged. No model is called.

mod common;
#[path = "../../axon-core/tests/script_spawn/mod.rs"]
mod script_spawn;

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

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

/// A reasoning model that spent the cap thinking: no answer text.
const CUT_NULL: &str = r#"{"id":"c1","object":"chat.completion","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":null,"reasoning_content":"SECRET-REASONING double means"},"finish_reason":"length"}],"usage":{"prompt_tokens":800,"completion_tokens":1024,"total_tokens":1824}}"#;
/// Cut partway through the answer.
const CUT_PARTIAL: &str = r#"{"id":"c2","object":"chat.completion","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"    n *","reasoning_content":"SECRET-REASONING"},"finish_reason":"length"}],"usage":{"prompt_tokens":800,"completion_tokens":1024,"total_tokens":1824}}"#;
/// A finished reply holding the right body.
const FIXED: &str = r#"{"id":"c3","object":"chat.completion","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"    n * 2","reasoning_content":"double"},"finish_reason":"stop"}],"usage":{"prompt_tokens":900,"completion_tokens":10,"total_tokens":910}}"#;

/// A loopback server answering request `i` with `replies[i]` (a 500 past the
/// script). `finish` stops it and returns every request body it received.
struct Stub {
    url: String,
    stop: Arc<AtomicBool>,
    handle: std::thread::JoinHandle<Vec<String>>,
}

impl Stub {
    fn start(replies: Vec<&'static str>) -> Stub {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        let handle = std::thread::spawn(move || {
            let mut bodies = Vec::new();
            let until = Instant::now() + Duration::from_secs(300);
            while !stopped.load(Ordering::SeqCst) && Instant::now() < until {
                let mut conn = match listener.accept() {
                    Ok((c, _)) => c,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(e) => panic!("accept: {e}"),
                };
                conn.set_nonblocking(false).unwrap();
                conn.set_read_timeout(Some(Duration::from_secs(20)))
                    .unwrap();
                let mut got = Vec::new();
                let mut buf = [0u8; 8192];
                let head_end = loop {
                    let n = conn.read(&mut buf).unwrap();
                    assert!(n > 0, "connection closed before the request head");
                    got.extend_from_slice(&buf[..n]);
                    if let Some(i) = got.windows(4).position(|w| w == b"\r\n\r\n") {
                        break i + 4;
                    }
                };
                let head = String::from_utf8_lossy(&got[..head_end]).to_ascii_lowercase();
                let len: usize = head
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:"))
                    .map(|v| v.trim().parse().unwrap())
                    .unwrap();
                while got.len() < head_end + len {
                    let n = conn.read(&mut buf).unwrap();
                    assert!(n > 0, "connection closed before the request body");
                    got.extend_from_slice(&buf[..n]);
                }
                let (status, reply) = match replies.get(bodies.len()) {
                    Some(r) => ("200 OK", *r),
                    None => (
                        "500 Internal Server Error",
                        r#"{"error":"past the script"}"#,
                    ),
                };
                bodies.push(String::from_utf8(got[head_end..head_end + len].to_vec()).unwrap());
                let _ = write!(
                    conn,
                    "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{reply}",
                    reply.len()
                );
            }
            bodies
        });
        Stub { url, stop, handle }
    }

    fn finish(self) -> Vec<serde_json::Value> {
        self.stop.store(true, Ordering::SeqCst);
        self.handle
            .join()
            .unwrap()
            .iter()
            .map(|b| serde_json::from_str(b).unwrap())
            .collect()
    }
}

fn workspace(name: &str) -> PathBuf {
    let ws = std::env::temp_dir().join(format!("cortex_salvage_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ws);
    std::fs::create_dir_all(&ws).unwrap();
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/broken.ax");
    std::fs::copy(src, ws.join("broken.ax")).unwrap();
    ws
}

struct Run {
    code: i32,
    stdout: String,
    stderr: String,
}

/// `cortex repair --generator ai:m --json` on `broken.ax`, its model calls
/// sent to `url`, with `salvage` as `AXON_CORTEX_AI_SALVAGE` (`None`: unset).
fn repair(ws: &Path, url: &str, salvage: Option<&str>) -> Run {
    let mut c = common::cortex();
    for k in [
        "AXON_AI_MOCK",
        "AXON_AI_REPLAY",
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
        c.env_remove(k);
    }
    c.env("AXON_AI_PROVIDER", "openai")
        .env("AXON_AI_API_KEY", "test-key")
        .env("AXON_AI_BASE_URL", url)
        .env("AXON_CORTEX_AI_MAX_TOKENS", "1024");
    if let Some(v) = salvage {
        c.env("AXON_CORTEX_AI_SALVAGE", v);
    }
    let out = c
        .current_dir(ws)
        .args(["repair", "--workspace"])
        .arg(ws)
        .args(["--file", "broken.ax", "--symbol", "double"])
        .args(["--check", "hidden_completion", "--axon"])
        .arg(axon_bin())
        .args([
            "--write-prefix",
            "broken.ax",
            "--generator",
            "ai:m",
            "--json",
        ])
        .args(["--max-proposals", "1"])
        .output()
        .expect("run cortex");
    Run {
        code: out.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn record(run: &Run) -> serde_json::Value {
    serde_json::from_str(run.stdout.trim())
        .unwrap_or_else(|e| panic!("not JSON ({e}): {}\n{}", run.stdout, run.stderr))
}

fn proposed_by(v: &serde_json::Value) -> Vec<String> {
    v["episode"]["events"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["kind"] == "proposed")
        .map(|e| e["generator_id"].as_str().unwrap().to_string())
        .collect()
}

/// The roles and contents of one request's messages.
fn messages(body: &serde_json::Value) -> Vec<(String, String)> {
    body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| {
            (
                m["role"].as_str().unwrap().to_string(),
                m["content"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

const TRUNCATED: &str = "generator reply truncated at max_tokens 1024 (finish_reason length)";

/// Salvage unset or `0`: one request, and the attempt is `Truncated` as
/// before the variable existed.
#[test]
fn without_salvage_a_cut_reply_is_one_request_and_truncated() {
    for (name, salvage) in [("unset", None), ("zero", Some("0"))] {
        let ws = workspace(&format!("off_{name}"));
        let stub = Stub::start(vec![CUT_PARTIAL, FIXED]);
        let run = repair(&ws, &stub.url, salvage);
        let bodies = stub.finish();
        assert_eq!(bodies.len(), 1, "{name}: {}", run.stderr);
        assert_eq!(run.code, 24, "{name}: {}{}", run.stdout, run.stderr);
        let v = record(&run);
        assert_eq!(v["outcome"], "needs_input");
        assert_eq!(
            v["detail"],
            format!("{TRUNCATED} (generator `ai:m`)"),
            "{name}"
        );
        assert!(proposed_by(&v).is_empty(), "{name}: {v}");
        assert_eq!(v["budget"]["proposals_used"], 1);
        let _ = std::fs::remove_dir_all(&ws);
    }
}

/// Salvage on, the follow-up answers: two requests, the second carrying
/// the prompt, the cut answer text (not the reasoning) and the request for
/// the body; the body is proposed as `ai:m+salvage`, applied, and accepted
/// by the hidden check. One proposal spent.
#[test]
fn a_salvaged_body_is_proposed_checked_and_recorded() {
    let ws = workspace("on_ok");
    let stub = Stub::start(vec![CUT_PARTIAL, FIXED]);
    let run = repair(&ws, &stub.url, Some("1"));
    let bodies = stub.finish();
    assert_eq!(run.code, 0, "{}{}", run.stdout, run.stderr);
    let v = record(&run);
    assert_eq!(v["outcome"], "verified_done");
    assert_eq!(proposed_by(&v), vec!["ai:m+salvage".to_string()]);
    assert!(
        v["episode"]["events"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["kind"] == "patch_applied"),
        "{v}"
    );
    assert_eq!(v["budget"]["proposals_used"], 1);
    let after = std::fs::read_to_string(ws.join("broken.ax")).unwrap();
    assert!(
        after.contains("n * 2") && !after.contains("n + 2"),
        "{after}"
    );

    assert_eq!(bodies.len(), 2);
    let first = messages(&bodies[0]);
    let second = messages(&bodies[1]);
    assert_eq!(first.len(), 1);
    assert_eq!(second.len(), 3);
    assert_eq!(second[0], first[0], "the follow-up repeats the prompt");
    assert_eq!(second[1], ("assistant".to_string(), "    n *".to_string()));
    assert_eq!(second[2].0, "user");
    assert!(
        second[2]
            .1
            .contains("only the REPLACEMENT BODY of `double`"),
        "{}",
        second[2].1
    );
    for b in &bodies {
        assert!(!b.to_string().contains("SECRET-REASONING"), "{b}");
        // Same model and settings on both requests.
        assert_eq!(b["model"], "m");
        assert_eq!(b["max_tokens"], 1024);
    }
    let _ = std::fs::remove_dir_all(&ws);
}

/// Salvage on, the follow-up cut again: two requests, and the attempt stays
/// `Truncated`, its detail naming the follow-up.
#[test]
fn a_follow_up_cut_again_stays_truncated() {
    let ws = workspace("on_cut");
    let stub = Stub::start(vec![CUT_NULL, CUT_NULL]);
    let run = repair(&ws, &stub.url, Some("1"));
    let bodies = stub.finish();
    assert_eq!(bodies.len(), 2, "{}", run.stderr);
    assert_eq!(run.code, 24, "{}{}", run.stdout, run.stderr);
    let v = record(&run);
    assert_eq!(v["outcome"], "needs_input");
    assert_eq!(
        v["detail"],
        format!(
            "{TRUNCATED}; salvage follow-up reply truncated at max_tokens 1024 \
             (finish_reason length) (generator `ai:m`)"
        )
    );
    assert!(proposed_by(&v).is_empty(), "{v}");
    assert_eq!(v["budget"]["proposals_used"], 1);
    // No answer text arrived, so no assistant turn: prompt, then request.
    let second = messages(&bodies[1]);
    assert_eq!(second.len(), 2);
    assert_eq!(second[1].0, "user");
    assert!(!bodies[1].to_string().contains("SECRET-REASONING"));
    let _ = std::fs::remove_dir_all(&ws);
}

/// Salvage on, a reply not cut at the cap: one request, attributed `ai:m`.
#[test]
fn an_uncut_reply_never_triggers_a_follow_up() {
    let ws = workspace("on_uncut");
    let stub = Stub::start(vec![FIXED, FIXED]);
    let run = repair(&ws, &stub.url, Some("1"));
    let bodies = stub.finish();
    assert_eq!(bodies.len(), 1, "{}", run.stderr);
    assert_eq!(run.code, 0, "{}{}", run.stdout, run.stderr);
    assert_eq!(proposed_by(&record(&run)), vec!["ai:m".to_string()]);
    let _ = std::fs::remove_dir_all(&ws);
}

/// A value other than `0` or `1` is a usage error (exit 2), before any
/// request, as for the other `AXON_CORTEX_AI_*` variables.
#[test]
fn an_invalid_salvage_value_exits_2() {
    for v in ["2", "yes", ""] {
        let ws = workspace("bad");
        let stub = Stub::start(vec![FIXED]);
        let run = repair(&ws, &stub.url, Some(v));
        let bodies = stub.finish();
        assert_eq!(run.code, 2, "`{v}`: {}{}", run.stdout, run.stderr);
        assert!(
            run.stderr
                .contains(&format!("AXON_CORTEX_AI_SALVAGE=`{v}` is not 0 or 1")),
            "{}",
            run.stderr
        );
        assert!(bodies.is_empty());
        let _ = std::fs::remove_dir_all(&ws);
    }
}
