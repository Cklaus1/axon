//! `tools/direct_openai.py`, the direct native arm's program for an
//! OpenAI-compatible endpoint, against a stub HTTP server on 127.0.0.1: what
//! it sends, what it prints, and how it exits.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::thread::JoinHandle;

use serde_json::{json, Value};

const PROMPT: &str = "Repair the defect in the Axon file below so that its tests pass.\n\n\
                      fn shift(x: i64) -> i64 {\n    x - 1\n}\n";
const ANSWER: &str = "fn shift(x: i64) -> i64 {\n    x + 1\n}\n";

fn script() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tools/direct_openai.py")
}

/// One request as the stub saw it: the head (request line and headers) and
/// the body as JSON.
struct Seen {
    head: String,
    body: Value,
}

/// A server that answers one request with `reply` and returns what it saw.
fn stub(reply: Value) -> (String, JoinHandle<Seen>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}/", listener.local_addr().unwrap());
    let thread = std::thread::spawn(move || {
        let (mut c, _) = listener.accept().unwrap();
        c.set_read_timeout(Some(std::time::Duration::from_secs(10)))
            .unwrap();
        let mut got = Vec::new();
        let mut buf = [0u8; 4096];
        let split = loop {
            let n = c.read(&mut buf).unwrap();
            assert!(n > 0, "the client closed before the head ended");
            got.extend_from_slice(&buf[..n]);
            if let Some(at) = got.windows(4).position(|w| w == b"\r\n\r\n") {
                break at;
            }
        };
        let head = String::from_utf8(got[..split].to_vec()).unwrap();
        let length: usize = head
            .lines()
            .find_map(|l| {
                let (name, value) = l.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse().unwrap())
            })
            .expect("a content-length header");
        let mut body = got[split + 4..].to_vec();
        while body.len() < length {
            let n = c.read(&mut buf).unwrap();
            assert!(n > 0, "the client closed before the body ended");
            body.extend_from_slice(&buf[..n]);
        }
        let text = reply.to_string();
        write!(
            c,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n{text}",
            text.len()
        )
        .unwrap();
        Seen {
            head,
            body: serde_json::from_slice(&body).unwrap(),
        }
    });
    (base, thread)
}

/// Runs the script as the harness does: by its path, no arguments, the
/// prompt on stdin, in an environment holding only `env` and `PATH`.
fn run(base: &str, env: &[(&str, &str)]) -> Output {
    let mut child = Command::new(script())
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("AXON_AI_BASE_URL", base)
        .env("AXON_AI_API_KEY", "sk-stub")
        .env("FORGE_DIRECT_MODEL", "stub-model")
        .envs(env.iter().copied())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("{}: {e}", script().display()));
    child
        .stdin
        .take()
        .unwrap()
        .write_all(PROMPT.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

fn completion(content: Value, finish_reason: &str) -> Value {
    json!({
        "id": "chatcmpl-stub",
        "object": "chat.completion",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": finish_reason
        }],
        "usage": {"prompt_tokens": 40, "completion_tokens": 12, "total_tokens": 52}
    })
}

#[test]
fn one_chat_completion_call_and_the_reply_is_the_answer() {
    let (base, server) = stub(completion(json!(ANSWER), "stop"));
    let out = run(&base, &[]);
    let seen = server.join().unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), ANSWER);

    let request_line = seen.head.lines().next().unwrap();
    assert_eq!(request_line, "POST /v1/chat/completions HTTP/1.1");
    let lower = seen.head.to_ascii_lowercase();
    assert!(
        lower.contains("\r\nauthorization: bearer sk-stub"),
        "{lower}"
    );
    assert!(
        lower.contains("\r\ncontent-type: application/json"),
        "{lower}"
    );
    assert_eq!(
        seen.body,
        json!({
            "model": "stub-model",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": PROMPT}]
        })
    );

    // The cap and the effort the `cortex` arms are given; a fenced reply is
    // unwrapped as `cortex` unwraps its own.
    let fenced = format!("```axon\n{ANSWER}```");
    let (base, server) = stub(completion(json!(fenced), "stop"));
    let out = run(
        &base,
        &[
            ("AXON_CORTEX_AI_MAX_TOKENS", "4096"),
            ("AXON_CORTEX_AI_REASONING_EFFORT", "low"),
        ],
    );
    let seen = server.join().unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(String::from_utf8(out.stdout).unwrap(), ANSWER);
    assert_eq!(seen.body["max_tokens"], 4096);
    assert_eq!(seen.body["reasoning_effort"], "low");
}

#[test]
fn a_reply_cut_at_the_cap_is_never_an_answer() {
    let (base, server) = stub(completion(json!("fn shift(x: i64) -> i64 {\n"), "length"));
    let out = run(&base, &[("AXON_CORTEX_AI_MAX_TOKENS", "64")]);
    let seen = server.join().unwrap();
    assert_eq!(seen.body["max_tokens"], 64);
    assert_eq!(out.status.code(), Some(3));
    assert!(out.stdout.is_empty());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("reply truncated at max_tokens 64 (finish_reason length)"),
        "{stderr}"
    );
    assert!(!stderr.contains("sk-stub"), "{stderr}");

    // A reasoning model that spent the cap thinking: null content, cut.
    let (base, server) = stub(completion(Value::Null, "length"));
    let out = run(&base, &[]);
    server.join().unwrap();
    assert_eq!(out.status.code(), Some(3));
    assert!(out.stdout.is_empty());
}

#[test]
fn an_empty_reply_or_an_incomplete_environment_exits_non_zero() {
    for content in [json!(""), json!("  \n"), Value::Null, json!("```axon\n```")] {
        let (base, server) = stub(completion(content.clone(), "stop"));
        let out = run(&base, &[]);
        server.join().unwrap();
        assert_eq!(out.status.code(), Some(1), "{content}");
        assert!(out.stdout.is_empty(), "{content}");
    }
    // Nothing is sent without a model or with a malformed cap.
    for (name, value) in [
        ("FORGE_DIRECT_MODEL", ""),
        ("AXON_CORTEX_AI_MAX_TOKENS", "0"),
        ("AXON_CORTEX_AI_MAX_TOKENS", "lots"),
    ] {
        let out = run("http://127.0.0.1:9/", &[(name, value)]);
        assert_eq!(out.status.code(), Some(2), "{name}={value}");
        assert!(out.stdout.is_empty());
    }
}
