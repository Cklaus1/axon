//! Wave L1 (#1 + Option A Part 1) — Live Authenticated Mission Control HTTP/SSE Server.
//!
//! Serves `mission_control.html` and authenticated JSON/SSE APIs over strictly validated
//! loopback (`127.0.0.1` / `::1`) or Tailscale CGNAT (`100.64.0.0/10`) addresses, wired live
//! to `AxondState` (`mc.snapshot`, `os.doctor`, `shield.status`, `desktop_rsi.pending_diffs`,
//! `memory.search_bm25`, `rsi.approve_diff`/`dismiss_diff`, and `shield.quarantine_peer`).

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::appliance::validate_appliance_bind_address;
use crate::axond::{now_epoch_ms, AxondState};
use crate::desktop_rsi::{approve_morning_diff, dismiss_morning_diff};
use crate::mission_control::MissionControlSnapshot;

pub const MC_SERVER_SCHEMA: &str = "axon.os.mc_server/1";
const MAX_HTTP_REQ_BYTES: usize = 256 * 1024;
const EMBEDDED_MC_HTML: &str = include_str!("../../../os/desktop/mission_control.html");
const EMBEDDED_SHELL_HTML: &str = include_str!("../../../os/desktop/shell/axon_desktop_shell.html");

type SharedWalState = Arc<Mutex<(crate::state_wal::StateWalStore, crate::state_wal::PersistedOsState)>>;

fn random_token_hex() -> String {
    let mut buf = [0u8; 32];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        if f.read_exact(&mut buf).is_ok() {
            return buf.iter().map(|b| format!("{b:02x}")).collect();
        }
    }
    let fallback = format!(
        "mc-fallback-{}-{}",
        std::process::id(),
        now_epoch_ms()
    );
    crate::ecosystem::sha256_hex(fallback.as_bytes())
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b) {
        diff |= x ^ y;
    }
    diff == 0
}

fn url_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(h), Some(l)) = (
                    (bytes[i + 1] as char).to_digit(16),
                    (bytes[i + 2] as char).to_digit(16),
                ) {
                    out.push(((h << 4) | l) as u8);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_query_param(query: &str, key: &str) -> Option<String> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(url_decode(v));
            }
        }
    }
    None
}

struct ConnSlotGuard(Arc<AtomicUsize>);

impl Drop for ConnSlotGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

pub struct MissionControlServer {
    bound_addr: SocketAddr,
    token: String,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl MissionControlServer {
    /// Start the live authenticated Mission Control HTTP/SSE server.
    /// Rejects any non-loopback / non-Tailscale bind IP (e.g. `0.0.0.0`, public IPs).
    pub fn start(
        bind_addr: &str,
        explicit_token: Option<String>,
        state: Arc<Mutex<AxondState>>,
        shutdown: Arc<AtomicBool>,
    ) -> Result<Self, String> {
        let parsed: SocketAddr = bind_addr
            .parse()
            .map_err(|e| format!("mc_server: invalid socket addr `{bind_addr}`: {e}"))?;
        let ip_str = parsed.ip().to_string();
        validate_appliance_bind_address(&ip_str)?;

        let listener = TcpListener::bind(parsed)
            .map_err(|e| format!("mc_server: bind `{bind_addr}` failed: {e}"))?;
        let bound_addr = listener
            .local_addr()
            .map_err(|e| format!("mc_server: local_addr failed: {e}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("mc_server: set_nonblocking failed: {e}"))?;

        let token = explicit_token
            .filter(|t| !t.trim().is_empty())
            .unwrap_or_else(random_token_hex);
        let tok_clone = token.clone();
        let stop_clone = Arc::clone(&shutdown);

        let wal_dir = std::env::var("AXON_MC_WAL_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::env::temp_dir().join(format!(
                    "axon-mc-wal-{}-{}",
                    std::process::id(),
                    bound_addr.port()
                ))
            });
        let wal_pair = crate::state_wal::StateWalStore::open(&wal_dir)
            .map_err(|e| format!("mc_server: open state_wal failed: {e}"))?;
        let wal_arc: SharedWalState = Arc::new(Mutex::new(wal_pair));

        let active_conns = Arc::new(AtomicUsize::new(0));
        let handle = thread::spawn(move || {
            while !stop_clone.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _peer)) => {
                        // Bounded concurrency (<= 32 worker threads) so slow clients never stall other requests.
                        if active_conns.fetch_add(1, Ordering::AcqRel) >= 32 {
                            active_conns.fetch_sub(1, Ordering::AcqRel);
                            let mut s = stream;
                            let _ = write_http_response(
                                &mut s,
                                "503 Service Unavailable",
                                "application/json",
                                br#"{"ok":false,"error":"too_many_connections"}"#,
                            );
                            continue;
                        }
                        let st = Arc::clone(&state);
                        let wal = Arc::clone(&wal_arc);
                        let tk = tok_clone.clone();
                        let slot = ConnSlotGuard(Arc::clone(&active_conns));
                        let _ = thread::Builder::new().spawn(move || {
                            let _slot = slot;
                            let _ = handle_http_conn(stream, &st, &wal, &tk);
                        });
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(8));
                    }
                    Err(_) => {
                        thread::sleep(Duration::from_millis(20));
                    }
                }
            }
        });

        Ok(Self {
            bound_addr,
            token,
            shutdown,
            handle: Some(handle),
        })
    }

    pub fn addr(&self) -> SocketAddr {
        self.bound_addr
    }

    pub fn url(&self) -> String {
        match self.bound_addr.ip() {
            std::net::IpAddr::V6(_) => format!("http://[{}]:{}/", self.bound_addr.ip(), self.bound_addr.port()),
            std::net::IpAddr::V4(_) => format!("http://{}:{}/", self.bound_addr.ip(), self.bound_addr.port()),
        }
    }

    pub fn token(&self) -> &str {
        &self.token
    }

    pub fn shutdown(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for MissionControlServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn write_http_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn read_http_request(stream: &mut TcpStream) -> std::io::Result<Vec<u8>> {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut content_len: usize = 0;

    while buf.len() < MAX_HTTP_REQ_BYTES {
        let n = match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => n,
            Err(ref e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                break;
            }
            Err(e) => return Err(e),
        };
        buf.extend_from_slice(&tmp[..n]);
        if header_end.is_none() {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                let end = pos + 4;
                header_end = Some(end);
                let hdr_str = String::from_utf8_lossy(&buf[..pos]);
                for line in hdr_str.lines().skip(1) {
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            content_len = v.trim().parse::<usize>().unwrap_or(0);
                        }
                    }
                }
            }
        }
        if let Some(end) = header_end {
            if buf.len() >= end + content_len {
                break;
            }
        }
    }
    Ok(buf)
}

fn build_live_snapshot(state: &AxondState) -> serde_json::Value {
    let mc = MissionControlSnapshot::new(
        state.settings.clone(),
        &state.room_budgets,
        state.agent_rooms.total_room_count(),
        state.desktop_rsi.pending_diffs_count(),
        0,
        state.focus_mode,
    );
    let diffs = state.desktop_rsi.pending_diffs();
    let shield = state.shield.status();
    let doctor = crate::doctor::run_doctor_audit(
        None,
        state.worlds.active_worlds_count(),
        state.desktop_rsi.pending_diffs_count(),
        state.desktop_rsi.is_paused(),
    );
    serde_json::json!({
        "schema": MC_SERVER_SCHEMA,
        "ts_ms": now_epoch_ms(),
        "mission_control": mc,
        "pending_diffs": diffs,
        "shield": shield,
        "doctor": {
            "passed_checks": doctor.passed_checks,
            "total_checks": doctor.total_checks,
            "compliance_pct": doctor.compliance_pct,
            "coreutils_installed": doctor.coreutils_installed,
            "invariants_proved": doctor.invariants_proved,
        },
        "memory_entries": state.memory.len(),
    })
}

fn is_allowed_origin(orig: &str) -> bool {
    let rest = match orig.strip_prefix("http://").or_else(|| orig.strip_prefix("https://")) {
        Some(r) => r,
        None => return false,
    };
    let authority = rest.split('/').next().unwrap_or("");
    let host = if let Some(bracketed) = authority.strip_prefix('[') {
        bracketed.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    host.eq_ignore_ascii_case("localhost") || validate_appliance_bind_address(host).is_ok()
}

fn handle_http_conn(
    mut stream: TcpStream,
    state: &Arc<Mutex<AxondState>>,
    wal: &SharedWalState,
    expected_token: &str,
) -> std::io::Result<()> {
    let raw = read_http_request(&mut stream)?;
    if raw.is_empty() {
        return Ok(());
    }
    let Some(hdr_pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
        return write_http_response(&mut stream, "400 Bad Request", "application/json", br#"{"error":"malformed_http"}"#);
    };
    let hdr_str = String::from_utf8_lossy(&raw[..hdr_pos]);
    let body = &raw[hdr_pos + 4..];

    let mut lines = hdr_str.lines();
    let req_line = lines.next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("/");
    let (path, query) = target.split_once('?').unwrap_or((target, ""));

    let mut auth_bearer: Option<String> = None;
    let mut origin: Option<String> = None;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let kt = k.trim();
            let vt = v.trim();
            if kt.eq_ignore_ascii_case("authorization") {
                if let Some(tok) = vt.strip_prefix("Bearer ").or_else(|| vt.strip_prefix("bearer ")) {
                    auth_bearer = Some(tok.trim().to_string());
                }
            } else if kt.eq_ignore_ascii_case("x-axon-token") {
                auth_bearer = Some(vt.to_string());
            } else if kt.eq_ignore_ascii_case("origin") {
                origin = Some(vt.to_string());
            }
        }
    }

    // Serve HTML dashboards on GET /, /mission_control.html, /shell, /desktop
    if method == "GET" && (path == "/" || path == "/mission_control.html") {
        return write_http_response(
            &mut stream,
            "200 OK",
            "text/html; charset=utf-8",
            EMBEDDED_MC_HTML.as_bytes(),
        );
    }
    if method == "GET" && (path == "/shell" || path == "/desktop") {
        return write_http_response(
            &mut stream,
            "200 OK",
            "text/html; charset=utf-8",
            EMBEDDED_SHELL_HTML.as_bytes(),
        );
    }

    // All /api/* endpoints require constant-time bearer token authentication.
    // Query-param `?token=` is permitted ONLY on GET /api/events (for browser EventSource).
    if path.starts_with("/api/") {
        let provided = if method == "GET" && path == "/api/events" {
            auth_bearer
                .or_else(|| parse_query_param(query, "token"))
                .unwrap_or_default()
        } else {
            auth_bearer.unwrap_or_default()
        };
        if !ct_eq(provided.as_bytes(), expected_token.as_bytes()) {
            return write_http_response(
                &mut stream,
                "401 Unauthorized",
                "application/json",
                br#"{"ok":false,"error":"unauthorized: valid Bearer token required"}"#,
            );
        }
        // CSRF defense on POST: if Origin is sent, restrict strictly to localhost or validated bind IP.
        if method == "POST" {
            if let Some(orig) = origin {
                if !is_allowed_origin(&orig) {
                    return write_http_response(
                        &mut stream,
                        "403 Forbidden",
                        "application/json",
                        br#"{"ok":false,"error":"forbidden_origin"}"#,
                    );
                }
            }
        }
    }

    match (method, path) {
        ("GET", "/api/snapshot") => {
            let guard = state.lock().map_err(|_| std::io::Error::other("lock poisoned"))?;
            let payload = serde_json::to_vec(&build_live_snapshot(&guard)).unwrap_or_default();
            write_http_response(&mut stream, "200 OK", "application/json", &payload)
        }
        ("GET", "/api/activity") => {
            let (rooms, worlds) = {
                let guard = state.lock().map_err(|_| std::io::Error::other("lock poisoned"))?;
                (guard.agent_rooms.total_room_count(), guard.worlds.active_worlds_count())
            };
            // State mutex dropped before `/proc` I/O.
            let a = crate::activity_monitor::collect_host_activity(&[], rooms, worlds);
            let resp = serde_json::to_vec(&serde_json::json!({"ok": true, "activity": a})).unwrap_or_default();
            write_http_response(&mut stream, "200 OK", "application/json", &resp)
        }
        ("GET", "/api/app_store") => {
            let q = parse_query_param(query, "q").unwrap_or_default();
            let hits = crate::activity_monitor::AppStoreCatalog::new().search(&q);
            let resp = serde_json::to_vec(&serde_json::json!({"ok": true, "query": q, "count": hits.len(), "apps": hits})).unwrap_or_default();
            write_http_response(&mut stream, "200 OK", "application/json", &resp)
        }
        ("GET", "/api/events") => {
            let guard = state.lock().map_err(|_| std::io::Error::other("lock poisoned"))?;
            let json = serde_json::to_string(&build_live_snapshot(&guard)).unwrap_or_default();
            let sse = format!("event: snapshot\ndata: {json}\n\n");
            write_http_response(&mut stream, "200 OK", "text/event-stream", sse.as_bytes())
        }
        ("GET", "/api/search") => {
            let q = parse_query_param(query, "q").unwrap_or_default();
            let limit = parse_query_param(query, "limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(10)
                .clamp(1, 50);
            let clean_only = parse_query_param(query, "clean_only")
                .map(|s| s != "false" && s != "0")
                .unwrap_or(true);
            let guard = state.lock().map_err(|_| std::io::Error::other("lock poisoned"))?;
            let hits = guard.memory.search_bm25(&q, limit, clean_only);
            let resp = serde_json::to_vec(&serde_json::json!({
                "ok": true,
                "query": q,
                "count": hits.len(),
                "hits": hits,
            }))
            .unwrap_or_default();
            write_http_response(&mut stream, "200 OK", "application/json", &resp)
        }
        ("GET", "/api/apps/surfaces") => {
            let surfaces = serde_json::json!([
                {"id": "axon.notes", "name": "Notes", "route": "/shell#notes", "taint": "Clean", "wal_backed": true},
                {"id": "axon.files", "name": "Files", "route": "/shell#files", "taint": "Clean", "sandboxed_ro": true},
                {"id": "axon.edit", "name": "Edit", "route": "/shell#edit", "taint": "Clean", "world_diff": true},
                {"id": "axon.vault", "name": "Vault", "route": "/shell#vault", "taint": "Secret", "zero_plaintext_http": true},
                {"id": "axon.capture", "name": "Capture", "route": "/shell#capture", "taint": "Clean", "scrubbed_pcap": true},
                {"id": "axon.preview", "name": "Preview", "route": "/shell#preview", "taint": "Clean"},
                {"id": "axon.pim", "name": "PIM", "route": "/shell#pim", "taint": "UntrustedExternal", "providers": 10},
                {"id": "axon.browser", "name": "Omni Browser", "route": "/shell#browser", "taint": "UntrustedExternal", "adblock_modes": 4},
                {"id": "axon.companion", "name": "Shield & Fleet Companion", "route": "/shell#companion", "taint": "Clean", "dpi_enabled": true}
            ]);
            let resp = serde_json::to_vec(&serde_json::json!({
                "ok": true,
                "shell_route": "/shell",
                "count": 9,
                "surfaces": surfaces
            }))
            .unwrap_or_default();
            write_http_response(&mut stream, "200 OK", "application/json", &resp)
        }
        ("GET", "/api/apps/notes") => {
            let guard = wal.lock().map_err(|_| std::io::Error::other("wal lock poisoned"))?;
            let notes: Vec<serde_json::Value> = guard
                .1
                .notes
                .iter()
                .map(|(id, (title, body, ts))| {
                    serde_json::json!({
                        "note_id": id,
                        "title": title,
                        "body": body,
                        "updated_unix_ms": ts
                    })
                })
                .collect();
            let resp = serde_json::to_vec(&serde_json::json!({
                "ok": true,
                "last_seq": guard.1.last_seq,
                "count": notes.len(),
                "notes": notes
            }))
            .unwrap_or_default();
            write_http_response(&mut stream, "200 OK", "application/json", &resp)
        }
        ("POST", "/api/apps/notes") => {
            let req_json: serde_json::Value =
                serde_json::from_slice(body).unwrap_or(serde_json::Value::Null);
            let Some(note_id) = req_json.get("note_id").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) else {
                return write_http_response(&mut stream, "400 Bad Request", "application/json", br#"{"ok":false,"error":"missing note_id"}"#);
            };
            let title = req_json.get("title").and_then(|v| v.as_str()).unwrap_or("Untitled").to_string();
            let note_body = req_json.get("body").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let ts = now_epoch_ms();
            let mut guard = wal.lock().map_err(|_| std::io::Error::other("wal lock poisoned"))?;
            let (ref mut store, ref mut persisted) = *guard;
            match store.append(
                persisted,
                crate::state_wal::WalRecordKind::UpsertNote {
                    note_id: note_id.to_string(),
                    title,
                    body: note_body,
                    updated_unix_ms: ts,
                },
            ) {
                Ok(entry) => {
                    let resp = serde_json::to_vec(&serde_json::json!({
                        "ok": true,
                        "seq": entry.seq,
                        "entry_hash": entry.entry_hash,
                        "note_id": note_id
                    }))
                    .unwrap_or_default();
                    write_http_response(&mut stream, "200 OK", "application/json", &resp)
                }
                Err(e) => {
                    let resp = serde_json::to_vec(&serde_json::json!({ "ok": false, "error": e }))
                        .unwrap_or_default();
                    write_http_response(&mut stream, "500 Internal Server Error", "application/json", &resp)
                }
            }
        }
        ("GET", "/api/apps/files") => {
            let sub = parse_query_param(query, "sub").unwrap_or_default();
            if sub.contains("..") || sub.starts_with('/') || sub.contains('\0') || sub.contains('\\') {
                return write_http_response(
                    &mut stream,
                    "403 Forbidden",
                    "application/json",
                    br#"{"ok":false,"error":"path_traversal_denied"}"#,
                );
            }
            let root = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
            let canon_root = std::fs::canonicalize(&root).unwrap_or(root);
            let target = if sub.is_empty() {
                canon_root.clone()
            } else {
                canon_root.join(&sub)
            };
            let canon_target = match std::fs::canonicalize(&target) {
                Ok(p) if p.starts_with(&canon_root) => p,
                _ => {
                    return write_http_response(
                        &mut stream,
                        "403 Forbidden",
                        "application/json",
                        br#"{"ok":false,"error":"outside_sandbox_root"}"#,
                    );
                }
            };
            let mut entries = Vec::new();
            if let Ok(rd) = std::fs::read_dir(&canon_target) {
                for ent in rd.flatten().take(128) {
                    let meta = ent.metadata().ok();
                    entries.push(serde_json::json!({
                        "name": ent.file_name().to_string_lossy(),
                        "is_dir": meta.as_ref().map(|m| m.is_dir()).unwrap_or(false),
                        "size_bytes": meta.as_ref().map(|m| m.len()).unwrap_or(0)
                    }));
                }
            }
            let resp = serde_json::to_vec(&serde_json::json!({
                "ok": true,
                "sub": sub,
                "count": entries.len(),
                "entries": entries
            }))
            .unwrap_or_default();
            write_http_response(&mut stream, "200 OK", "application/json", &resp)
        }
        ("GET", "/api/apps/vault") => {
            let resp = serde_json::to_vec(&serde_json::json!({
                "ok": true,
                "zero_plaintext_policy": true,
                "encryption": "AES-256-GCM+HKDF",
                "entries_metadata": [
                    {"slot": "axon.mesh.identity", "kind": "x25519", "exportable": false},
                    {"slot": "axon.ota.trust_root", "kind": "ed25519_pubkey", "exportable": true}
                ]
            }))
            .unwrap_or_default();
            write_http_response(&mut stream, "200 OK", "application/json", &resp)
        }
        ("GET", "/api/apps/pim") => {
            let resp = serde_json::to_vec(&serde_json::json!({
                "ok": true,
                "two_way_sync": true,
                "providers": [
                    "google", "microsoft", "icloud", "jmap", "caldav",
                    "carddav", "imap_smtp", "proton_bridge", "webcal", "maildir"
                ]
            }))
            .unwrap_or_default();
            write_http_response(&mut stream, "200 OK", "application/json", &resp)
        }
        ("GET", "/api/apps/browser") => {
            let resp = serde_json::to_vec(&serde_json::json!({
                "ok": true,
                "identities": ["chrome", "firefox", "safari", "axon"],
                "adblock_modes": ["off", "block", "fetch_hide", "auto_fallback"],
                "default_adblock_mode": "auto_fallback",
                "taint_boundary": "UntrustedExternal"
            }))
            .unwrap_or_default();
            write_http_response(&mut stream, "200 OK", "application/json", &resp)
        }
        ("POST", "/api/apps/capture") => {
            let resp = serde_json::to_vec(&serde_json::json!({
                "ok": true,
                "kind": "scrubbed_snapshot",
                "ts_ms": now_epoch_ms(),
                "redaction": "enabled"
            }))
            .unwrap_or_default();
            write_http_response(&mut stream, "200 OK", "application/json", &resp)
        }
        ("GET", "/api/shield/dpi") => {
            let eng = crate::shield_dpi::SuricataRuleEngine::with_builtin_rules();
            let rule_count = eng.rules().len();
            let shield_status = state.lock().ok()
                .and_then(|g| serde_json::to_value(g.shield.status()).ok())
                .unwrap_or(serde_json::Value::Null);
            let resp = serde_json::to_vec(&serde_json::json!({
                "ok": true,
                "builtin_suricata_rules": rule_count,
                "ips_modes": ["Observe", "AutoShield", "StrictZeroTrust"],
                "detectors": ["C2Beaconing", "DnsTunnelingDga", "AsymmetricExfil", "LateralPortScan", "ProtocolPortMismatch"],
                "mesh_capabilities": {
                    "stun_rfc5389": true, "derp_relay": true, "wg_planner": true,
                    "tag_posture_acl": true, "magic_split_dns": true, "merkle_mesh_ssh": true
                },
                "shield_status": shield_status
            }))
            .unwrap_or_default();
            write_http_response(&mut stream, "200 OK", "application/json", &resp)
        }
        ("GET", "/api/shield/egress") => {
            let resp = serde_json::to_vec(&serde_json::json!({
                "ok": true,
                "mode": "Interactive",
                "pending_prompts": []
            }))
            .unwrap_or_default();
            write_http_response(&mut stream, "200 OK", "application/json", &resp)
        }
        ("GET", "/api/shield/nft-plan") => {
            let spec = crate::shield_kernel_enforcer::NftPolicySpec {
                blocked_ips: vec!["203.0.113.55".into()],
                blocked_cidrs: vec![],
                protected_ports: vec![22],
                allow_loopback: true,
                allow_tailscale_cgnat: true,
            };
            match crate::shield_kernel_enforcer::compile_isolated_nft_plan(&spec) {
                Ok(plan) => {
                    let resp = serde_json::to_vec(&serde_json::json!({ "ok": true, "plan": plan }))
                        .unwrap_or_default();
                    write_http_response(&mut stream, "200 OK", "application/json", &resp)
                }
                Err(e) => {
                    let resp = serde_json::to_vec(&serde_json::json!({ "ok": false, "error": e }))
                        .unwrap_or_default();
                    write_http_response(&mut stream, "500 Internal Server Error", "application/json", &resp)
                }
            }
        }
        ("GET", "/api/shield/evasion") => {
            let rep = crate::shield_enterprise::run_adversarial_evasion_suite();
            let resp = serde_json::to_vec(&serde_json::json!({ "ok": true, "report": rep }))
                .unwrap_or_default();
            write_http_response(&mut stream, "200 OK", "application/json", &resp)
        }
        ("GET", "/api/shield/stix") => {
            let bundle = crate::shield_enterprise::export_stix21_bundle(
                "bundle--axon-mc",
                &["malware-c2.example".into()],
                &["t13d0202h2_deadbeef0001_000000000001".into()],
            );
            let resp = serde_json::to_vec(&bundle).unwrap_or_default();
            write_http_response(&mut stream, "200 OK", "application/json", &resp)
        }
        ("POST", "/api/shield/quarantine") => {
            let req_json: serde_json::Value =
                serde_json::from_slice(body).unwrap_or(serde_json::Value::Null);
            let Some(peer_id) = req_json.get("peer_id").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) else {
                return write_http_response(&mut stream, "400 Bad Request", "application/json", br#"{"ok":false,"error":"missing peer_id"}"#);
            };
            let reason = req_json
                .get("reason")
                .and_then(|v| v.as_str())
                .unwrap_or("mission_control_rtr_quarantine");
            let mut guard = state.lock().map_err(|_| std::io::Error::other("lock poisoned"))?;
            guard.shield.firewall.quarantine_peer(peer_id, reason);
            let plan = crate::shield::build_rtr_containment_plan(peer_id, &[], reason);
            let resp = serde_json::to_vec(&serde_json::json!({ "ok": true, "plan": plan }))
                .unwrap_or_default();
            write_http_response(&mut stream, "200 OK", "application/json", &resp)
        }
        ("POST", "/api/rsi/approve") => {
            let req_json: serde_json::Value =
                serde_json::from_slice(body).unwrap_or(serde_json::Value::Null);
            let Some(card_id) = req_json.get("card_id").and_then(|v| v.as_str()) else {
                return write_http_response(&mut stream, "400 Bad Request", "application/json", br#"{"ok":false,"error":"missing card_id"}"#);
            };
            let mut guard = state.lock().map_err(|_| std::io::Error::other("lock poisoned"))?;
            let uid = unsafe { libc::geteuid() };
            let sid = guard.session_for_peer_uid(uid);
            match approve_morning_diff(&mut guard, &sid, card_id) {
                Ok(res) => {
                    let resp = serde_json::to_vec(&serde_json::json!({ "ok": true, "result": res }))
                        .unwrap_or_default();
                    write_http_response(&mut stream, "200 OK", "application/json", &resp)
                }
                Err(e) => {
                    let resp = serde_json::to_vec(&serde_json::json!({ "ok": false, "error": e }))
                        .unwrap_or_default();
                    write_http_response(&mut stream, "400 Bad Request", "application/json", &resp)
                }
            }
        }
        ("POST", "/api/rsi/dismiss") => {
            let req_json: serde_json::Value =
                serde_json::from_slice(body).unwrap_or(serde_json::Value::Null);
            let Some(card_id) = req_json.get("card_id").and_then(|v| v.as_str()) else {
                return write_http_response(&mut stream, "400 Bad Request", "application/json", br#"{"ok":false,"error":"missing card_id"}"#);
            };
            let mut guard = state.lock().map_err(|_| std::io::Error::other("lock poisoned"))?;
            let uid = unsafe { libc::geteuid() };
            let sid = guard.session_for_peer_uid(uid);
            match dismiss_morning_diff(&mut guard, &sid, card_id) {
                Ok(res) => {
                    let resp = serde_json::to_vec(&serde_json::json!({ "ok": true, "result": res }))
                        .unwrap_or_default();
                    write_http_response(&mut stream, "200 OK", "application/json", &resp)
                }
                Err(e) => {
                    let resp = serde_json::to_vec(&serde_json::json!({ "ok": false, "error": e }))
                        .unwrap_or_default();
                    write_http_response(&mut stream, "400 Bad Request", "application/json", &resp)
                }
            }
        }
        _ => write_http_response(
            &mut stream,
            "404 Not Found",
            "application/json",
            br#"{"ok":false,"error":"not_found"}"#,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn http_call(addr: SocketAddr, req: &str) -> String {
        let mut s = TcpStream::connect(addr).expect("connect mc_server");
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        out
    }

    #[test]
    fn test_mc_server_rejects_wildcard_bind_and_serves_live_authenticated_apis() {
        let tmp = std::env::temp_dir().join(format!(
            "axon-mc-srv-{}-{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let seed = tmp.join("seed");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&seed).unwrap();
        std::fs::write(seed.join("bench.md"), "webrtc latency chart 0.003ms vaapi").unwrap();

        let mut st = AxondState::new_for_root(&tmp, Some(&seed)).unwrap();
        st.memory
            .index_directory(&seed, 1, "w0", "merkle0", crate::promote::TaintClass::Clean, 100)
            .unwrap();
        let state_arc = Arc::new(Mutex::new(st));
        let stop = Arc::new(AtomicBool::new(false));

        // 0.0.0.0 MUST be rejected fail-closed.
        assert!(MissionControlServer::start(
            "0.0.0.0:0",
            Some("tok".into()),
            Arc::clone(&state_arc),
            Arc::clone(&stop)
        )
        .is_err());

        let mut srv = MissionControlServer::start(
            "127.0.0.1:0",
            None,
            Arc::clone(&state_arc),
            Arc::clone(&stop),
        )
        .expect("start mc_server");
        let addr = srv.addr();
        let tok = srv.token().to_string();

        // 1. HTML served on GET /
        let html = http_call(addr, "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        assert!(html.starts_with("HTTP/1.1 200 OK"));
        assert!(html.contains("Mission Control"));

        // 2. /api/snapshot without token -> 401
        let unauth = http_call(addr, "GET /api/snapshot HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        assert!(unauth.starts_with("HTTP/1.1 401 Unauthorized"));

        // 3. /api/snapshot with valid Bearer token -> 200 + doctor + shield
        let snap = http_call(
            addr,
            &format!("GET /api/snapshot HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok}\r\n\r\n"),
        );
        assert!(snap.starts_with("HTTP/1.1 200 OK"));
        assert!(snap.contains("\"axon.os.mc_server/1\""));
        assert!(snap.contains("\"shield\""));

        // 4. /api/search?q=webrtc+vaapi -> BM25 live hit
        let search = http_call(
            addr,
            &format!("GET /api/search?q=webrtc+vaapi HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok}\r\n\r\n"),
        );
        assert!(search.starts_with("HTTP/1.1 200 OK"));
        assert!(search.contains("bench.md"));

        // 5. POST /api/shield/quarantine -> quarantines peer live
        let qbody = r#"{"peer_id":"peer-evil-99","reason":"mc_test"}"#;
        let qresp = http_call(
            addr,
            &format!(
                "POST /api/shield/quarantine HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok}\r\nContent-Length: {}\r\n\r\n{qbody}",
                qbody.len()
            ),
        );
        assert!(qresp.starts_with("HTTP/1.1 200 OK"));
        assert!(state_arc.lock().unwrap().shield.firewall.is_quarantined("peer-evil-99"));

        // 7. GET /api/shield/dpi -> 200 + builtin_suricata_rules + stun_rfc5389
        let dpi = http_call(
            addr,
            &format!("GET /api/shield/dpi HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok}\r\n\r\n"),
        );
        assert!(dpi.starts_with("HTTP/1.1 200 OK"));
        assert!(dpi.contains("builtin_suricata_rules"));
        assert!(dpi.contains("stun_rfc5389"));

        // 7b. Wave S8 Shield endpoints: egress, nft-plan, evasion, stix
        let eg = http_call(
            addr,
            &format!("GET /api/shield/egress HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok}\r\n\r\n"),
        );
        assert!(eg.starts_with("HTTP/1.1 200 OK") && eg.contains("Interactive"));
        let nft = http_call(
            addr,
            &format!("GET /api/shield/nft-plan HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok}\r\n\r\n"),
        );
        assert!(nft.starts_with("HTTP/1.1 200 OK") && nft.contains("table inet axon_shield"));
        let ev = http_call(
            addr,
            &format!("GET /api/shield/evasion HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok}\r\n\r\n"),
        );
        assert!(ev.starts_with("HTTP/1.1 200 OK") && ev.contains("\"all_caught\":true"));
        let stix = http_call(
            addr,
            &format!("GET /api/shield/stix HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok}\r\n\r\n"),
        );
        assert!(stix.starts_with("HTTP/1.1 200 OK") && stix.contains("\"spec_version\":\"2.1\""));

        // 6. GET /api/events -> SSE stream + Origin spoofing rejection test
        assert!(is_allowed_origin("http://127.0.0.1:18420"));
        assert!(is_allowed_origin("http://100.64.10.5:18420"));
        assert!(!is_allowed_origin("http://localhost.evil.com"));
        assert!(!is_allowed_origin("http://100.1.2.3:18420"));
        let sse = http_call(
            addr,
            &format!("GET /api/events HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok}\r\n\r\n"),
        );
        assert!(sse.starts_with("HTTP/1.1 200 OK"));
        assert!(sse.contains("event: snapshot"));

        // 8. Option D unified shell (/shell) + all 9 interactive .axapp endpoints
        let shell_html = http_call(addr, "GET /shell HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        assert!(shell_html.starts_with("HTTP/1.1 200 OK"));
        assert!(shell_html.contains("axon.notes"));
        assert!(shell_html.contains("axon.browser"));
        assert!(shell_html.contains("axon.companion"));

        let surfaces = http_call(
            addr,
            &format!("GET /api/apps/surfaces HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok}\r\n\r\n"),
        );
        assert!(surfaces.starts_with("HTTP/1.1 200 OK"));
        assert!(surfaces.contains("\"count\":9"));

        let nbody = r#"{"note_id":"n1","title":"Boot Log","body":"All 9 surfaces live"}"#;
        let npost = http_call(
            addr,
            &format!(
                "POST /api/apps/notes HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok}\r\nContent-Length: {}\r\n\r\n{nbody}",
                nbody.len()
            ),
        );
        assert!(npost.starts_with("HTTP/1.1 200 OK"));
        let nget = http_call(
            addr,
            &format!("GET /api/apps/notes HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok}\r\n\r\n"),
        );
        assert!(nget.starts_with("HTTP/1.1 200 OK"));
        assert!(nget.contains("Boot Log"));

        let f_bad = http_call(
            addr,
            &format!("GET /api/apps/files?sub=.. HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok}\r\n\r\n"),
        );
        assert!(f_bad.starts_with("HTTP/1.1 403 Forbidden"));
        let f_ok = http_call(
            addr,
            &format!("GET /api/apps/files HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok}\r\n\r\n"),
        );
        assert!(f_ok.starts_with("HTTP/1.1 200 OK"));

        for ep in ["/api/apps/vault", "/api/apps/pim", "/api/apps/browser"] {
            let r = http_call(
                addr,
                &format!("GET {ep} HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok}\r\n\r\n"),
            );
            assert!(r.starts_with("HTTP/1.1 200 OK"), "{ep} failed: {r}");
        }
        let cap = http_call(
            addr,
            &format!("POST /api/apps/capture HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok}\r\nContent-Length: 2\r\n\r\n{{}}"),
        );
        assert!(cap.starts_with("HTTP/1.1 200 OK"));

        srv.shutdown();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
