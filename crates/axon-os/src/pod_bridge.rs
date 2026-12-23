//! Wave D — Opt-In Localhost-Only, Bearer-Token-Authenticated Browser Pod Bridge.
//!
//! Allows the in-browser `axon_pod.html` Tier-0 Web Worker sandbox to transparently
//! escalate heavy Linux / Firecracker KVM / `silicon.verify` jobs to a local `axond`
//! daemon over loopback HTTP/1.1 (`POST /rpc`), while enforcing:
//! - Strict loopback-only binding (`127.0.0.1` / `[::1]`; non-loopback fails closed).
//! - 256-bit CSPRNG bearer token checked in constant time (`401 Unauthorized` on mismatch).
//! - Strict `Origin` allow-list (`null` for `file://`, `http://127.0.0.1`, `http://localhost`, `http://[::1]`).
//! - Least-privilege browser session (`WorldFork | SiliconGpu0 | ShadowObserve`; NO `PromoteActivate` / GPU 1).

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::axond::{dispatch_shared, now_epoch_ms, AxondState, RpcRequest};
use crate::promote::Right;

pub const POD_BRIDGE_SCHEMA: &str = "axon.os.pod_bridge/1";
const MAX_HTTP_HEADER_BYTES: usize = 16 * 1024;
const MAX_HTTP_BODY_BYTES: usize = 4 * 1024 * 1024;
const MAX_BRIDGE_CONNS: usize = 32;

/// Validate that `addr` parses as a loopback `SocketAddr` (`127.0.0.1` or `[::1]`).
/// Non-loopback bind addresses are rejected fail-closed so the browser bridge is never
/// accidentally exposed on LAN/WAN interfaces.
pub fn validate_loopback_addr(addr: &str) -> Result<SocketAddr, String> {
    let sa: SocketAddr = addr
        .trim()
        .parse()
        .map_err(|e| format!("PodBridgeInvalidAddr: `{addr}`: {e}"))?;
    if !sa.ip().is_loopback() {
        return Err(format!(
            "PodBridgeNonLoopbackDenied: `{sa}` is not a loopback address (use 127.0.0.1:<port> or [::1]:<port>)"
        ));
    }
    Ok(sa)
}

/// Generate a 256-bit cryptographically random lowercase hex token from `/dev/urandom`.
pub fn generate_bridge_token() -> Result<String, String> {
    let mut raw = [0u8; 32];
    let mut f = File::open("/dev/urandom")
        .map_err(|e| format!("PodBridgeEntropyUnavailable: open /dev/urandom: {e}"))?;
    f.read_exact(&mut raw)
        .map_err(|e| format!("PodBridgeEntropyUnavailable: read /dev/urandom: {e}"))?;
    let mut hex = String::with_capacity(64);
    for b in raw {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

/// Constant-time byte slice equality check for bearer tokens.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Allow only `null` (`file://` local HTML) or strict loopback HTTP origins.
pub fn is_allowed_origin(origin: &str) -> bool {
    let o = origin.trim();
    if o == "null" {
        return true;
    }
    for prefix in ["http://127.0.0.1", "http://localhost", "http://[::1]"] {
        if let Some(rest) = o.strip_prefix(prefix) {
            if rest.is_empty() {
                return true;
            }
            if let Some(port) = rest.strip_prefix(':') {
                if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) {
                    return true;
                }
            }
        }
    }
    false
}

struct ActiveConnGuard(Arc<AtomicUsize>);
impl Drop for ActiveConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

pub struct PodBridgeHandle {
    local_addr: SocketAddr,
    token: String,
    shutdown: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl PodBridgeHandle {
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn token(&self) -> &str {
        &self.token
    }

    pub fn rpc_url(&self) -> String {
        format!("http://{}/rpc", self.local_addr)
    }

    pub fn shutdown(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for PodBridgeHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

pub struct PodBridgeServer;

impl PodBridgeServer {
    /// Start an opt-in loopback-only HTTP/1.1 JSON-RPC bridge wired to `state`.
    pub fn start(
        addr: &str,
        explicit_token: Option<String>,
        state: Arc<Mutex<AxondState>>,
        shutdown: Arc<AtomicBool>,
    ) -> Result<PodBridgeHandle, String> {
        let sa = validate_loopback_addr(addr)?;
        let token = match explicit_token {
            Some(t) => {
                if t.len() < 32 {
                    return Err("PodBridgeWeakToken: explicit bridge token must be >= 32 bytes".into());
                }
                t
            }
            None => generate_bridge_token()?,
        };

        let bridge_sid = {
            let mut st = state
                .lock()
                .map_err(|_| "PodBridgeStatePoisoned".to_string())?;
            let rights: BTreeSet<Right> = [
                Right::WorldFork,
                Right::SiliconGpu0,
                Right::ShadowObserve,
            ]
            .into_iter()
            .collect();
            let sess = st
                .sessions
                .mint_root("pod_bridge", "browser_pod", rights, 1_000_000);
            sess.session_id
        };

        let listener = TcpListener::bind(sa)
            .map_err(|e| format!("PodBridgeBindFailed `{sa}`: {e}"))?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| format!("PodBridgeLocalAddr: {e}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("PodBridgeNonblocking: {e}"))?;

        let token_arc = Arc::new(token.clone());
        let shutdown_bg = Arc::clone(&shutdown);
        let active_conns = Arc::new(AtomicUsize::new(0));

        let join = std::thread::spawn(move || {
            while !shutdown_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _peer)) => {
                        if active_conns.load(Ordering::Acquire) >= MAX_BRIDGE_CONNS {
                            let mut s = stream;
                            let _ = write_http_response(
                                &mut s,
                                "503 Service Unavailable",
                                None,
                                r#"{"ok":false,"error":"PodBridgeBusy"}"#,
                            );
                            continue;
                        }
                        active_conns.fetch_add(1, Ordering::AcqRel);
                        let guard = ActiveConnGuard(Arc::clone(&active_conns));
                        let st_c = Arc::clone(&state);
                        let tok_c = Arc::clone(&token_arc);
                        let sid_c = bridge_sid.clone();
                        std::thread::spawn(move || {
                            let _guard = guard;
                            handle_http_conn(stream, &st_c, &sid_c, &tok_c);
                        });
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(15));
                    }
                    Err(_) => {
                        std::thread::sleep(Duration::from_millis(25));
                    }
                }
            }
        });

        Ok(PodBridgeHandle {
            local_addr,
            token,
            shutdown,
            join: Some(join),
        })
    }
}

fn write_http_response(
    stream: &mut TcpStream,
    status: &str,
    cors_origin: Option<&str>,
    body: &str,
) -> std::io::Result<()> {
    let mut hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\n",
        body.len()
    );
    if let Some(orig) = cors_origin {
        hdr.push_str(&format!(
            "Access-Control-Allow-Origin: {orig}\r\nAccess-Control-Allow-Headers: Authorization, Content-Type\r\nAccess-Control-Allow-Methods: POST, GET, OPTIONS\r\nVary: Origin\r\n"
        ));
    }
    hdr.push_str("\r\n");
    stream.write_all(hdr.as_bytes())?;
    if !body.is_empty() {
        stream.write_all(body.as_bytes())?;
    }
    stream.flush()
}

fn handle_http_conn(
    mut stream: TcpStream,
    state: &Arc<Mutex<AxondState>>,
    bridge_sid: &str,
    expected_token: &str,
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

    // Read HTTP request header block up to `\r\n\r\n`.
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];
    let header_end = loop {
        match stream.read(&mut chunk) {
            Ok(0) => return,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos + 4;
                }
                if buf.len() > MAX_HTTP_HEADER_BYTES {
                    let _ = write_http_response(
                        &mut stream,
                        "431 Request Header Fields Too Large",
                        None,
                        r#"{"ok":false,"error":"HeaderTooLarge"}"#,
                    );
                    return;
                }
            }
            Err(_) => return,
        }
    };

    let header_text = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = header_text.lines();
    let req_line = lines.next().unwrap_or("");
    let mut req_parts = req_line.split_whitespace();
    let method = req_parts.next().unwrap_or("");
    let path = req_parts.next().unwrap_or("");

    let mut content_length: usize = 0;
    let mut bad_content_length = false;
    let mut auth_header: Option<String> = None;
    let mut origin_header: Option<String> = None;

    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let val = v.trim();
            if k.eq_ignore_ascii_case("content-length") {
                match val.parse::<usize>() {
                    Ok(n) => content_length = n,
                    Err(_) => bad_content_length = true,
                }
            } else if k.eq_ignore_ascii_case("authorization") {
                auth_header = Some(val.to_string());
            } else if k.eq_ignore_ascii_case("origin") {
                origin_header = Some(val.to_string());
            }
        }
    }

    if bad_content_length {
        let _ = write_http_response(
            &mut stream,
            "400 Bad Request",
            None,
            r#"{"ok":false,"error":"PodBridgeInvalidContentLength"}"#,
        );
        return;
    }

    // Validate Origin header if present (blocks cross-origin websites from talking to localhost).
    let cors_origin = match origin_header.as_deref() {
        Some(orig) => {
            if !is_allowed_origin(orig) {
                let _ = write_http_response(
                    &mut stream,
                    "403 Forbidden",
                    None,
                    r#"{"ok":false,"error":"PodBridgeOriginDenied"}"#,
                );
                return;
            }
            Some(orig)
        }
        None => None,
    };

    if method == "OPTIONS" && path == "/rpc" {
        let _ = write_http_response(&mut stream, "204 No Content", cors_origin, "");
        return;
    }

    if method == "GET" && path == "/health" {
        let body = format!(r#"{{"ok":true,"schema":"{POD_BRIDGE_SCHEMA}"}}"#);
        let _ = write_http_response(&mut stream, "200 OK", cors_origin, &body);
        return;
    }

    if method != "POST" || path != "/rpc" {
        let _ = write_http_response(
            &mut stream,
            "404 Not Found",
            cors_origin,
            r#"{"ok":false,"error":"NotFound"}"#,
        );
        return;
    }

    // Require constant-time Bearer token match.
    let provided_token = auth_header
        .as_deref()
        .and_then(|h| h.strip_prefix("Bearer "))
        .unwrap_or("");
    if !constant_time_eq(provided_token.as_bytes(), expected_token.as_bytes()) {
        let _ = write_http_response(
            &mut stream,
            "401 Unauthorized",
            cors_origin,
            r#"{"ok":false,"error":"PodBridgeUnauthorized"}"#,
        );
        return;
    }

    if content_length > MAX_HTTP_BODY_BYTES {
        let _ = write_http_response(
            &mut stream,
            "413 Payload Too Large",
            cors_origin,
            r#"{"ok":false,"error":"PodBridgePayloadTooLarge"}"#,
        );
        return;
    }

    let mut body = buf[header_end..].to_vec();
    if body.len() > content_length {
        body.truncate(content_length);
    }
    while body.len() < content_length {
        let need = (content_length - body.len()).min(chunk.len());
        match stream.read(&mut chunk[..need]) {
            Ok(0) => break,
            Ok(n) => body.extend_from_slice(&chunk[..n]),
            Err(_) => return,
        }
    }

    let rpc_req: RpcRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            let err_json = serde_json::json!({
                "ok": false,
                "error": format!("PodBridgeInvalidJson: {e}")
            })
            .to_string();
            let _ = write_http_response(&mut stream, "400 Bad Request", cors_origin, &err_json);
            return;
        }
    };

    let resp = dispatch_shared(state, bridge_sid, &rpc_req, now_epoch_ms());
    let resp_json = serde_json::to_string(&resp)
        .unwrap_or_else(|e| format!(r#"{{"ok":false,"error":"encode error: {e}"}}"#));
    let _ = write_http_response(&mut stream, "200 OK", cors_origin, &resp_json);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::axond::AXOND_RPC_SCHEMA;

    fn http_roundtrip(addr: SocketAddr, req_raw: &str) -> (u16, String) {
        let mut s = TcpStream::connect(addr).expect("connect bridge");
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(req_raw.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        let status_line = out.lines().next().unwrap_or("");
        let code: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|c| c.parse().ok())
            .unwrap_or(0);
        let body = out
            .split_once("\r\n\r\n")
            .map(|(_, b)| b.to_string())
            .unwrap_or_default();
        (code, body)
    }

    #[test]
    fn test_wave_d_pod_bridge_auth_loopback_and_rpc() {
        // 1. Non-loopback bind addresses must fail closed.
        assert!(validate_loopback_addr("0.0.0.0:9999").is_err());
        assert!(validate_loopback_addr("192.168.1.42:9999").is_err());
        assert!(validate_loopback_addr("127.0.0.1:0").is_ok());
        assert!(validate_loopback_addr("[::1]:0").is_ok());

        // 2. Origin checks reject cross-origin/spoofed domains.
        assert!(is_allowed_origin("null"));
        assert!(is_allowed_origin("http://127.0.0.1:8080"));
        assert!(is_allowed_origin("http://localhost:3000"));
        assert!(is_allowed_origin("http://[::1]:8080"));
        assert!(!is_allowed_origin("https://evil.example"));
        assert!(!is_allowed_origin("http://localhost.evil.com"));
        assert!(!is_allowed_origin("http://127.0.0.1.evil.com"));

        // 3. Spin up a live PodBridgeServer bound to 127.0.0.1:0.
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_d_bridge_{pid}"));
        let _ = std::fs::remove_dir_all(&tmp);
        let state = Arc::new(Mutex::new(
            AxondState::new_for_root(&tmp, None).expect("state"),
        ));
        let shutdown = Arc::new(AtomicBool::new(false));
        let mut handle = PodBridgeServer::start("127.0.0.1:0", None, Arc::clone(&state), shutdown)
            .expect("start bridge");
        let addr = handle.local_addr();
        let tok = handle.token().to_string();
        assert_eq!(tok.len(), 64);

        let rpc_status = serde_json::json!({
            "schema": AXOND_RPC_SCHEMA,
            "id": 1,
            "method": "session.status",
            "params": {}
        })
        .to_string();

        // 4. Unauthenticated request -> 401
        let (code_noauth, _) = http_roundtrip(
            addr,
            &format!(
                "POST /rpc HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
                rpc_status.len(),
                rpc_status
            ),
        );
        assert_eq!(code_noauth, 401);

        // 5. Wrong bearer token -> 401
        let bad_tok = "0".repeat(64);
        let (code_bad, _) = http_roundtrip(
            addr,
            &format!(
                "POST /rpc HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {bad_tok}\r\nContent-Length: {}\r\n\r\n{}",
                rpc_status.len(),
                rpc_status
            ),
        );
        assert_eq!(code_bad, 401);

        // 6. Disallowed external Origin -> 403
        let (code_origin, _) = http_roundtrip(
            addr,
            &format!(
                "POST /rpc HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example\r\nAuthorization: Bearer {tok}\r\nContent-Length: {}\r\n\r\n{}",
                rpc_status.len(),
                rpc_status
            ),
        );
        assert_eq!(code_origin, 403);

        // 7. Authorized request with file:// (`Origin: null`) -> 200 OK session.status
        let (code_ok, body_ok) = http_roundtrip(
            addr,
            &format!(
                "POST /rpc HTTP/1.1\r\nHost: localhost\r\nOrigin: null\r\nAuthorization: Bearer {tok}\r\nContent-Length: {}\r\n\r\n{}",
                rpc_status.len(),
                rpc_status
            ),
        );
        assert_eq!(code_ok, 200, "body={body_ok}");
        let v: serde_json::Value = serde_json::from_str(&body_ok).unwrap();
        assert_eq!(v["ok"], serde_json::Value::Bool(true));

        // 8. Authorized `world.ephemeral_run` (Landlock) over Pod Bridge -> 200 OK
        let rpc_run = serde_json::json!({
            "schema": AXOND_RPC_SCHEMA,
            "id": 2,
            "method": "world.ephemeral_run",
            "params": {
                "program": "/bin/echo",
                "args": ["POD_BRIDGE_LIVE_OK"],
                "isolation": "landlock"
            }
        })
        .to_string();
        let (code_run, body_run) = http_roundtrip(
            addr,
            &format!(
                "POST /rpc HTTP/1.1\r\nHost: localhost\r\nOrigin: http://127.0.0.1:8000\r\nAuthorization: Bearer {tok}\r\nContent-Length: {}\r\n\r\n{}",
                rpc_run.len(),
                rpc_run
            ),
        );
        assert_eq!(code_run, 200, "body={body_run}");
        let vr: serde_json::Value = serde_json::from_str(&body_run).unwrap();
        assert_eq!(vr["ok"], serde_json::Value::Bool(true));
        assert_eq!(vr["result"]["stdout"].as_str().unwrap_or("").trim(), "POD_BRIDGE_LIVE_OK");

        handle.shutdown();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
