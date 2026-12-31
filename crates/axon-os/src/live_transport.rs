//! Wave M2 (Option A Part 2 — #1 Real Live Transports & Real-Time FS/Event Watcher):
//!
//! 1. **Signed Ed25519 Peer-to-Peer Tailscale HTTP Federation (`FleetHttpTransport`)**:
//!    Strictly loopback/Tailscale-CGNAT bound, authenticates every peer envelope with
//!    `ring::signature::Ed25519KeyPair`, rejects tampered signatures, enforces nonce
//!    anti-replay and ±30s clock-skew bounds.
//! 2. **Live `AF_UNIX` `0600` Secrets/Keyring Socket Bridge (`SecretsSocketBridge`)**:
//!    Authenticates local clients via `SO_PEERCRED` (`uid == current_euid`), dispatches
//!    length-prefixed `org.freedesktop.secrets` JSON calls to a confined `FreedesktopSecretsAdapter`.
//! 3. **Real-Time FS Change Watcher (`LiveFsWatcher`)**:
//!    Incrementally detects newly created/modified files, feeds clean text into
//!    `SemanticMemoryFabric` (skipping `.env`/secrets) and feeds canary/FIM events into `ShieldEngine`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use ring::rand::{SecureRandom, SystemRandom};
use ring::signature::{Ed25519KeyPair, KeyPair, UnparsedPublicKey, ED25519};
use serde::{Deserialize, Serialize};

use crate::appliance::validate_appliance_bind_address;
use crate::axond::{bind_secure_socket, get_peer_credentials, now_epoch_ms, read_frame, write_frame};
use crate::ecosystem::sha256_hex;
use crate::keyring_store::FreedesktopSecretsAdapter;
use crate::memory_fabric::{is_excluded_memory_path, SemanticMemoryFabric};
use crate::promote::TaintClass;
use crate::shield::{ShieldAlert, ShieldEngine};

pub const FLEET_P2P_SCHEMA: &str = "axon.os.fleet_p2p/1";
const MAX_CLOCK_SKEW_MS: u64 = 30_000;
const MAX_HTTP_BYTES: usize = 256 * 1024;

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hex_decode(s: &str) -> Result<Vec<u8>, String> {
    if s.len() % 2 != 0 {
        return Err("odd hex length".into());
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let b = s.as_bytes();
    for i in (0..b.len()).step_by(2) {
        let hi = (b[i] as char).to_digit(16).ok_or("bad hex")?;
        let lo = (b[i + 1] as char).to_digit(16).ok_or("bad hex")?;
        out.push(((hi << 4) | lo) as u8);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 1. Signed Ed25519 Peer-to-Peer Tailscale HTTP Federation Transport
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedFleetEnvelope {
    pub schema: String,
    pub peer_id: String,
    pub nonce_hex: String,
    pub ts_ms: u64,
    pub payload: serde_json::Value,
    pub signature_hex: String,
}

fn canonical_envelope_bytes(
    schema: &str,
    peer_id: &str,
    nonce_hex: &str,
    ts_ms: u64,
    payload: &serde_json::Value,
) -> Vec<u8> {
    let payload_str = serde_json::to_string(payload).unwrap_or_default();
    let mut out = Vec::new();
    for field in [schema, peer_id, nonce_hex, &ts_ms.to_string(), &payload_str] {
        out.extend_from_slice(&(field.len() as u64).to_le_bytes());
        out.extend_from_slice(field.as_bytes());
    }
    out
}

pub fn generate_fleet_keypair() -> Result<(Vec<u8>, Vec<u8>), String> {
    let pkcs8 = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).map_err(|e| e.to_string())?;
    let kp = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).map_err(|e| e.to_string())?;
    Ok((pkcs8.as_ref().to_vec(), kp.public_key().as_ref().to_vec()))
}

pub fn sign_fleet_envelope(
    peer_id: &str,
    pkcs8: &[u8],
    payload: serde_json::Value,
) -> Result<SignedFleetEnvelope, String> {
    let kp = Ed25519KeyPair::from_pkcs8(pkcs8).map_err(|e| e.to_string())?;
    let mut nonce = [0u8; 16];
    SystemRandom::new()
        .fill(&mut nonce)
        .map_err(|e| e.to_string())?;
    let nonce_hex = hex_encode(&nonce);
    let ts_ms = now_epoch_ms();
    let msg = canonical_envelope_bytes(FLEET_P2P_SCHEMA, peer_id, &nonce_hex, ts_ms, &payload);
    let sig = kp.sign(&msg);
    Ok(SignedFleetEnvelope {
        schema: FLEET_P2P_SCHEMA.into(),
        peer_id: peer_id.to_string(),
        nonce_hex,
        ts_ms,
        payload,
        signature_hex: hex_encode(sig.as_ref()),
    })
}

pub fn verify_fleet_envelope(
    env: &SignedFleetEnvelope,
    trusted_pubkeys: &BTreeMap<String, Vec<u8>>,
    seen_nonces: &mut HashMap<String, u64>,
    now_ms: u64,
) -> Result<(), String> {
    // Evict expired nonces outside the +-MAX_CLOCK_SKEW_MS replay window to bound memory.
    seen_nonces.retain(|_, &mut ts| now_ms.abs_diff(ts) <= MAX_CLOCK_SKEW_MS);
    if env.schema != FLEET_P2P_SCHEMA {
        return Err("FleetP2pDenied: schema mismatch".into());
    }
    let pubkey = trusted_pubkeys
        .get(&env.peer_id)
        .ok_or_else(|| format!("FleetP2pDenied: untrusted peer `{}`", env.peer_id))?;
    if now_ms.abs_diff(env.ts_ms) > MAX_CLOCK_SKEW_MS {
        return Err("FleetP2pDenied: timestamp outside +-30s skew window".into());
    }
    if env.nonce_hex.len() < 16 || seen_nonces.contains_key(&env.nonce_hex) {
        return Err("FleetP2pDenied: invalid or replayed nonce".into());
    }
    let sig_bytes = hex_decode(&env.signature_hex)?;
    let msg = canonical_envelope_bytes(
        &env.schema,
        &env.peer_id,
        &env.nonce_hex,
        env.ts_ms,
        &env.payload,
    );
    UnparsedPublicKey::new(&ED25519, pubkey)
        .verify(&msg, &sig_bytes)
        .map_err(|_| "FleetP2pDenied: Ed25519 signature verification failed".to_string())?;
    seen_nonces.insert(env.nonce_hex.clone(), env.ts_ms);
    Ok(())
}

pub struct FleetHttpTransport {
    bound_addr: SocketAddr,
    received: Arc<Mutex<Vec<SignedFleetEnvelope>>>,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl FleetHttpTransport {
    pub fn start(
        bind_addr: &str,
        trusted_pubkeys: BTreeMap<String, Vec<u8>>,
        shutdown: Arc<AtomicBool>,
    ) -> Result<Self, String> {
        let parsed: SocketAddr = bind_addr
            .parse()
            .map_err(|e| format!("fleet_p2p: bad addr `{bind_addr}`: {e}"))?;
        validate_appliance_bind_address(&parsed.ip().to_string())?;

        let listener = TcpListener::bind(parsed)
            .map_err(|e| format!("fleet_p2p: bind `{bind_addr}` failed: {e}"))?;
        let bound_addr = listener.local_addr().map_err(|e| e.to_string())?;
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;

        let received = Arc::new(Mutex::new(Vec::new()));
        let rec_clone = Arc::clone(&received);
        let stop_clone = Arc::clone(&shutdown);
        let seen = Arc::new(Mutex::new(HashMap::<String, u64>::new()));

        let handle = thread::spawn(move || {
            while !stop_clone.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                        let mut buf = Vec::with_capacity(4096);
                        let mut tmp = [0u8; 4096];
                        let mut hdr_end: Option<usize> = None;
                        let mut clen = 0usize;
                        let mut too_large = false;
                        while buf.len() < MAX_HTTP_BYTES {
                            let Ok(n) = stream.read(&mut tmp) else { break };
                            if n == 0 {
                                break;
                            }
                            buf.extend_from_slice(&tmp[..n]);
                            if hdr_end.is_none() {
                                if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                    hdr_end = Some(p + 4);
                                    for line in String::from_utf8_lossy(&buf[..p]).lines().skip(1) {
                                        if let Some((k, v)) = line.split_once(':') {
                                            if k.trim().eq_ignore_ascii_case("content-length") {
                                                clen = v.trim().parse().unwrap_or(0);
                                            }
                                        }
                                    }
                                    if p + 4 + clen > MAX_HTTP_BYTES {
                                        too_large = true;
                                        break;
                                    }
                                }
                            }
                            if let Some(end) = hdr_end {
                                if buf.len() >= end + clen {
                                    break;
                                }
                            }
                        }
                        let (status, body) = if too_large {
                            ("413 Payload Too Large", r#"{"ok":false,"error":"payload_too_large"}"#.into())
                        } else if let Some(end) = hdr_end {
                            let body_end = if clen > 0 { (end + clen).min(buf.len()) } else { buf.len() };
                            match serde_json::from_slice::<SignedFleetEnvelope>(&buf[end..body_end]) {
                                Ok(env) => {
                                    let mut seen_guard = seen.lock().unwrap();
                                    match verify_fleet_envelope(
                                        &env,
                                        &trusted_pubkeys,
                                        &mut seen_guard,
                                        now_epoch_ms(),
                                    ) {
                                        Ok(()) => {
                                            let peer = env.peer_id.clone();
                                            let mut rec = rec_clone.lock().unwrap();
                                            if rec.len() >= 1024 {
                                                rec.remove(0);
                                            }
                                            rec.push(env);
                                            (
                                                "200 OK",
                                                serde_json::json!({"ok": true, "accepted_from": peer})
                                                    .to_string(),
                                            )
                                        }
                                        Err(e) => (
                                            "403 Forbidden",
                                            serde_json::json!({"ok": false, "error": e}).to_string(),
                                        ),
                                    }
                                }
                                Err(e) => (
                                    "400 Bad Request",
                                    serde_json::json!({"ok": false, "error": e.to_string()})
                                        .to_string(),
                                ),
                            }
                        } else {
                            ("400 Bad Request", r#"{"ok":false,"error":"bad_http"}"#.into())
                        };
                        let resp = format!(
                            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.flush();
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(8));
                    }
                    Err(_) => thread::sleep(Duration::from_millis(20)),
                }
            }
        });

        Ok(Self {
            bound_addr,
            received,
            shutdown,
            handle: Some(handle),
        })
    }

    pub fn addr(&self) -> SocketAddr {
        self.bound_addr
    }

    pub fn received_count(&self) -> usize {
        self.received.lock().unwrap().len()
    }

    pub fn shutdown(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for FleetHttpTransport {
    fn drop(&mut self) {
        self.shutdown();
    }
}

pub fn send_signed_fleet_envelope(
    target_addr: SocketAddr,
    env: &SignedFleetEnvelope,
) -> Result<(u16, serde_json::Value), String> {
    validate_appliance_bind_address(&target_addr.ip().to_string())?;
    let body = serde_json::to_vec(env).map_err(|e| e.to_string())?;
    let mut s = TcpStream::connect(target_addr).map_err(|e| e.to_string())?;
    let _ = s.set_read_timeout(Some(Duration::from_secs(3)));
    let _ = s.set_write_timeout(Some(Duration::from_secs(3)));
    let req = format!(
        "POST /fleet/rpc HTTP/1.1\r\nHost: {target_addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    s.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    s.write_all(&body).map_err(|e| e.to_string())?;
    s.flush().map_err(|e| e.to_string())?;
    let mut raw = String::new();
    s.read_to_string(&mut raw).map_err(|e| e.to_string())?;
    let code = raw
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(500);
    let json_body = raw
        .split("\r\n\r\n")
        .nth(1)
        .and_then(|b| serde_json::from_str::<serde_json::Value>(b).ok())
        .unwrap_or(serde_json::Value::Null);
    Ok((code, json_body))
}

// ---------------------------------------------------------------------------
// 2. Live AF_UNIX 0600 Secrets / org.freedesktop.secrets Socket Bridge
// ---------------------------------------------------------------------------

pub struct SecretsSocketBridge {
    sock_path: PathBuf,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl SecretsSocketBridge {
    pub fn start(
        sock_path: impl Into<PathBuf>,
        keyring_base_dir: impl Into<PathBuf>,
        shutdown: Arc<AtomicBool>,
    ) -> Result<Self, String> {
        let sock_path = sock_path.into();
        let listener = bind_secure_socket(&sock_path).map_err(|e| e.to_string())?;
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;
        let owner_uid = unsafe { libc::geteuid() };
        let adapter = Arc::new(Mutex::new(FreedesktopSecretsAdapter::new_in(keyring_base_dir)));
        let stop_clone = Arc::clone(&shutdown);

        let handle = thread::spawn(move || {
            while !stop_clone.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                        let peer_ok = get_peer_credentials(&stream)
                            .map(|c| c.uid == owner_uid)
                            .unwrap_or(false);
                        if !peer_ok {
                            continue;
                        }
                        while let Ok(Some(frame)) = read_frame(&mut stream) {
                            let resp = match serde_json::from_slice::<serde_json::Value>(&frame) {
                                Ok(req) => {
                                    let method = req["method"].as_str().unwrap_or("");
                                    let params = req.get("params").cloned().unwrap_or(serde_json::json!({}));
                                    let mut guard = adapter.lock().unwrap();
                                    match guard.call(method, params) {
                                        Ok(res) => serde_json::json!({"ok": true, "result": res}),
                                        Err(e) => serde_json::json!({"ok": false, "error": e}),
                                    }
                                }
                                Err(e) => serde_json::json!({"ok": false, "error": e.to_string()}),
                            };
                            let bytes = serde_json::to_vec(&resp).unwrap_or_default();
                            if write_frame(&mut stream, &bytes).is_err() {
                                break;
                            }
                        }
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(8));
                    }
                    Err(_) => thread::sleep(Duration::from_millis(20)),
                }
            }
        });

        Ok(Self {
            sock_path,
            shutdown,
            handle: Some(handle),
        })
    }

    pub fn call_socket(
        sock_path: &Path,
        method: &str,
        params: serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let mut s = UnixStream::connect(sock_path).map_err(|e| e.to_string())?;
        let req = serde_json::to_vec(&serde_json::json!({ "method": method, "params": params }))
            .map_err(|e| e.to_string())?;
        write_frame(&mut s, &req).map_err(|e| e.to_string())?;
        let raw = read_frame(&mut s)
            .map_err(|e| e.to_string())?
            .ok_or("secrets socket closed")?;
        serde_json::from_slice(&raw).map_err(|e| e.to_string())
    }

    pub fn shutdown(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let _ = fs::remove_file(&self.sock_path);
    }
}

impl Drop for SecretsSocketBridge {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// ---------------------------------------------------------------------------
// 3. Real-Time Workspace FS Watcher (Feeds BM25 Memory + Thin FIM/Honeyfiles)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FsWatchPollReceipt {
    pub changed_files: usize,
    pub indexed_files: usize,
    pub skipped_privacy: usize,
    pub shield_alerts: Vec<ShieldAlert>,
}

#[derive(Default)]
pub struct LiveFsWatcher {
    known_digests: BTreeMap<String, String>,
}

impl LiveFsWatcher {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn poll_changes(
        &mut self,
        root: &Path,
        memory: &mut SemanticMemoryFabric,
        shield: &mut ShieldEngine,
        gen_id: u64,
    ) -> Result<FsWatchPollReceipt, String> {
        if !root.is_dir() {
            return Err(format!("fs_watcher: `{}` is not a directory", root.display()));
        }
        let mut changed_files = 0usize;
        let mut skipped_privacy = 0usize;
        let mut shield_alerts = Vec::new();
        let ts = now_epoch_ms();

        let mut seen_now = HashSet::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let Ok(rd) = fs::read_dir(&dir) else { continue };
            for entry in rd.flatten() {
                let p = entry.path();
                let name = entry.file_name().to_string_lossy().to_string();
                if name == ".git" || name == "target" || name == "node_modules" {
                    continue;
                }
                let Ok(ft) = entry.file_type() else { continue };
                if ft.is_dir() {
                    stack.push(p);
                } else if ft.is_file() {
                    let full_str = p.to_string_lossy().into_owned();
                    seen_now.insert(full_str.clone());
                    let rel = p
                        .strip_prefix(root)
                        .unwrap_or(&p)
                        .to_string_lossy()
                        .into_owned();
                    let Ok(bytes) = fs::read(&p) else { continue };
                    let digest = sha256_hex(&bytes);
                    let changed = self
                        .known_digests
                        .get(&full_str)
                        .map(|prev| prev != &digest)
                        .unwrap_or(true);
                    if changed {
                        self.known_digests.insert(full_str.clone(), digest);
                        changed_files += 1;
                        let alerts = shield.fim.on_file_event(&full_str, &bytes, ts, None);
                        for a in alerts {
                            shield.record_alert(ts, a.clone());
                            shield_alerts.push(a);
                        }
                        if is_excluded_memory_path(&rel) || is_excluded_memory_path(&full_str) {
                            skipped_privacy += 1;
                        }
                    }
                }
            }
        }
        // Prune deleted paths so `known_digests` stays bounded.
        self.known_digests.retain(|k, _| seen_now.contains(k));

        let indexed_files = if changed_files > 0 {
            let rec = memory.index_directory(root, gen_id, "live_watch", "live", TaintClass::Clean, ts)?;
            rec.indexed_files
        } else {
            0
        };

        Ok(FsWatchPollReceipt {
            changed_files,
            indexed_files,
            skipped_privacy,
            shield_alerts,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fleet_p2p_ed25519_live_roundtrip_tamper_and_replay_rejection() {
        let (pkcs8, pubk) = generate_fleet_keypair().unwrap();
        let mut trusted = BTreeMap::new();
        trusted.insert("gpumaster".to_string(), pubk);

        let stop = Arc::new(AtomicBool::new(false));
        // 0.0.0.0 bind MUST fail closed
        assert!(FleetHttpTransport::start("0.0.0.0:0", trusted.clone(), Arc::clone(&stop)).is_err());

        let mut srv = FleetHttpTransport::start("127.0.0.1:0", trusted, Arc::clone(&stop)).unwrap();
        let addr = srv.addr();

        // 1. Valid signed envelope -> 200 OK
        let env = sign_fleet_envelope("gpumaster", &pkcs8, serde_json::json!({"cmd": "sync_siem"})).unwrap();
        let (code, body) = send_signed_fleet_envelope(addr, &env).unwrap();
        assert_eq!(code, 200);
        assert_eq!(body["ok"], true);
        assert_eq!(srv.received_count(), 1);

        // 2. Replaying the exact same nonce -> 403 Forbidden
        let (code_replay, _) = send_signed_fleet_envelope(addr, &env).unwrap();
        assert_eq!(code_replay, 403);

        // 3. Tampered payload -> 403 Forbidden
        let mut tampered = sign_fleet_envelope("gpumaster", &pkcs8, serde_json::json!({"cmd": "clean"})).unwrap();
        tampered.payload = serde_json::json!({"cmd": "evil"});
        let (code_tamper, _) = send_signed_fleet_envelope(addr, &tampered).unwrap();
        assert_eq!(code_tamper, 403);

        srv.shutdown();
    }

    #[test]
    fn test_secrets_af_unix_socket_bridge_0600_roundtrip() {
        let dir = std::env::temp_dir().join(format!(
            "axon-sec-bridge-{}-{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("secrets.sock");
        let stop = Arc::new(AtomicBool::new(false));
        let mut bridge = SecretsSocketBridge::start(&sock, dir.join("vaults"), stop).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&sock).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let r1 = SecretsSocketBridge::call_socket(&sock, "OpenSession", serde_json::json!({})).unwrap();
        assert_eq!(r1["ok"], true);
        let r2 = SecretsSocketBridge::call_socket(
            &sock,
            "Unlock",
            serde_json::json!({"vault_name": "desktop.vault.json", "passphrase": "pw123"}),
        )
        .unwrap();
        assert_eq!(r2["ok"], true);
        let r3 = SecretsSocketBridge::call_socket(
            &sock,
            "CreateItem",
            serde_json::json!({"collection": "login", "label": "gh", "attrs": {"host": "github.com"}, "secret": "tok_xyz"}),
        )
        .unwrap();
        let id = r3["result"]["id"].as_str().unwrap().to_string();
        let r4 = SecretsSocketBridge::call_socket(
            &sock,
            "GetSecret",
            serde_json::json!({"collection": "login", "id": id}),
        )
        .unwrap();
        assert_eq!(r4["result"]["secret"], "tok_xyz");

        bridge.shutdown();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_live_fs_watcher_updates_bm25_skips_env_and_triggers_honeyfile() {
        let dir = std::env::temp_dir().join(format!(
            "axon-fswatch-{}-{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let canary = dir.join("credentials.canary");
        fs::write(dir.join("notes.md"), "tailscale mesh ed25519 federation").unwrap();
        fs::write(dir.join(".env"), "SECRET_KEY=never_index_me").unwrap();
        fs::write(&canary, "dummy").unwrap();

        let mut watcher = LiveFsWatcher::new();
        let mut memory = SemanticMemoryFabric::new();
        let mut shield = ShieldEngine::new();
        shield.fim.register_honeyfile(&canary.to_string_lossy());

        let r1 = watcher.poll_changes(&dir, &mut memory, &mut shield, 1).unwrap();
        assert_eq!(r1.changed_files, 3);
        assert_eq!(r1.skipped_privacy, 1);
        assert!(r1.shield_alerts.iter().any(|a| a.rule_id == "DECEPTION-HONEYFILE-01"));
        let hits = memory.search_bm25("ed25519 federation", 5, true);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].path, "notes.md");
        assert!(memory.search_bm25("never_index_me", 5, false).is_empty());

        // Second poll with zero changes does zero work
        let r2 = watcher.poll_changes(&dir, &mut memory, &mut shield, 1).unwrap();
        assert_eq!(r2.changed_files, 0);

        let _ = fs::remove_dir_all(&dir);
    }
}
