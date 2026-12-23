//! Live loopback mesh coordination + encrypted UDP userspace tunnel.
//! All sockets bind strictly to 127.0.0.1:0. No host network mutation.

use crate::mesh_net::MeshAclPolicy;
use ring::aead::{self, Aad, LessSafeKey, Nonce, UnboundKey};
use ring::agreement::{agree_ephemeral, EphemeralPrivateKey, UnparsedPublicKey, X25519};
use ring::rand::SystemRandom;
use ring::hkdf::{self, HKDF_SHA256};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshPeerRegistration {
    pub peer_name: String,
    pub mesh_ip: String,
    pub x25519_pubkey_hex: String,
    pub udp_endpoint: String,
    pub tags: Vec<String>,
    pub posture_healthy: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshNetworkMap {
    pub revision: u64,
    pub peers: Vec<MeshPeerRegistration>,
    pub derp_hint: String,
    pub acl_test_count: usize,
}

#[derive(Default)]
struct ServerState {
    peers: Vec<MeshPeerRegistration>,
    revision: u64,
    acl_test_count: usize,
    policy: Option<MeshAclPolicy>,
}

pub struct MeshCoordServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    _state: Arc<Mutex<ServerState>>,
}

impl MeshCoordServer {
    pub fn start(auth_token: &str) -> Result<Self, String> {
        let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;
        let addr = listener.local_addr().map_err(|e| e.to_string())?;
        let stop = Arc::new(AtomicBool::new(false));
        let state = Arc::new(Mutex::new(ServerState::default()));
        let token = auth_token.to_string();
        let stop_c = stop.clone();
        let state_c = state.clone();
        let handle = thread::spawn(move || {
            while !stop_c.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = handle_conn(stream, &token, &state_c);
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });
        Ok(Self { addr, stop, handle: Some(handle), _state: state })
    }
    pub fn addr(&self) -> SocketAddr { self.addr }
    pub fn local_addr(&self) -> SocketAddr { self.addr }
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() { let _ = h.join(); }
    }
}
impl Drop for MeshCoordServer {
    fn drop(&mut self) { self.stop(); }
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() { return false; }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) { diff |= x ^ y; }
    diff == 0
}

fn respond(stream: &mut TcpStream, status: u16, reason: &str, body: &str) {
    let resp = format!("HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
    let _ = stream.write_all(resp.as_bytes());
}

fn handle_conn(mut stream: TcpStream, token: &str, state: &Arc<Mutex<ServerState>>) -> std::io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(5))).ok();
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut chunk)?;
        if n == 0 { return Ok(()); }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") { break p + 4; }
        if buf.len() > 65536 { return Ok(()); }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head.lines();
    let req_line = lines.next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let mut content_length = 0usize;
    let mut auth_ok = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let k = k.trim().to_ascii_lowercase();
            let v = v.trim();
            if k == "content-length" {
                content_length = v.parse::<usize>().unwrap_or(0).min(1024 * 1024);
            }
            if k == "authorization" {
                if let Some(t) = v.strip_prefix("Bearer ") {
                    auth_ok = ct_eq(t.as_bytes(), token.as_bytes());
                }
            }
        }
    }
    while buf.len() < header_end + content_length {
        let n = stream.read(&mut chunk)?;
        if n == 0 { break; }
        buf.extend_from_slice(&chunk[..n]);
    }
    let body = &buf[header_end..header_end + content_length.min(buf.len().saturating_sub(header_end))];
    if !auth_ok {
        respond(&mut stream, 401, "Unauthorized", r#"{"ok":false,"error":"unauthorized"}"#);
        return Ok(());
    }
    match (method.as_str(), path.as_str()) {
        ("GET", "/v1/mesh/health") => {
            let s = state.lock().map_err(|_| std::io::Error::new(std::io::ErrorKind::Other, "lock"))?;
            respond(&mut stream, 200, "OK", &format!(r#"{{"ok":true,"peers":{},"revision":{}}}"#, s.peers.len(), s.revision));
        }
        ("POST", "/v1/mesh/register") => {
            let reg: MeshPeerRegistration = match serde_json::from_slice(body) {
                Ok(r) => r,
                Err(_) => { respond(&mut stream, 400, "Bad Request", r#"{"ok":false}"#); return Ok(()); }
            };
            let mut s = state.lock().map_err(|_| std::io::Error::new(std::io::ErrorKind::Other, "lock"))?;
            if let Some(p) = s.peers.iter_mut().find(|p| p.peer_name == reg.peer_name) { *p = reg; } else { s.peers.push(reg); }
            s.revision += 1;
            respond(&mut stream, 200, "OK", &format!(r#"{{"ok":true,"revision":{}}}"#, s.revision));
        }
        ("GET", "/v1/mesh/map") => {
            let s = state.lock().map_err(|_| std::io::Error::new(std::io::ErrorKind::Other, "lock"))?;
            let map = MeshNetworkMap { revision: s.revision, peers: s.peers.clone(), derp_hint: "127.0.0.1".to_string(), acl_test_count: s.acl_test_count };
            respond(&mut stream, 200, "OK", &serde_json::to_string(&map).unwrap_or_else(|_| "{}".into()));
        }
        ("POST", "/v1/mesh/acl") => {
            let policy: MeshAclPolicy = match serde_json::from_slice(body) {
                Ok(p) => p,
                Err(_) => { respond(&mut stream, 400, "Bad Request", r#"{"ok":false}"#); return Ok(()); }
            };
            match policy.run_acl_tests() {
                Ok(n) => {
                    let mut s = state.lock().map_err(|_| std::io::Error::new(std::io::ErrorKind::Other, "lock"))?;
                    s.acl_test_count = n;
                    s.policy = Some(policy);
                    respond(&mut stream, 200, "OK", &format!(r#"{{"ok":true,"tests_passed":{n}}}"#));
                }
                Err(_) => respond(&mut stream, 400, "Bad Request", r#"{"ok":false,"error":"acl tests failed"}"#),
            }
        }
        _ => respond(&mut stream, 404, "Not Found", r#"{"ok":false}"#),
    }
    Ok(())
}

pub fn coord_http_request(addr: SocketAddr, method: &str, path: &str, token: Option<&str>, body: Option<&[u8]>) -> Result<(u16, Vec<u8>), String> {
    let mut stream = TcpStream::connect(addr).map_err(|e| e.to_string())?;
    stream.set_read_timeout(Some(Duration::from_secs(5))).map_err(|e| e.to_string())?;
    let body = body.unwrap_or(&[]);
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Length: {}\r\n", body.len());
    if let Some(t) = token { req.push_str(&format!("Authorization: Bearer {t}\r\n")); }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    if !body.is_empty() { stream.write_all(body).map_err(|e| e.to_string())?; }
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&raw);
    let status: u16 = text.split_whitespace().nth(1).and_then(|s| s.parse().ok()).ok_or("bad response")?;
    let body_start = raw.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4).unwrap_or(0);
    Ok((status, raw[body_start..].to_vec()))
}

// ---------------- Tunnel ----------------

fn hex_encode(b: &[u8]) -> String { b.iter().map(|x| format!("{x:02x}")).collect() }
fn hex_decode(s: &str) -> Result<Vec<u8>, String> {
    if s.len() % 2 != 0 { return Err("odd hex".into()); }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(|e| e.to_string())).collect()
}

pub struct UserspaceMeshTunnel {
    socket: UdpSocket,
    private_key: Option<EphemeralPrivateKey>,
    pubkey: Vec<u8>,
    sender_idx: u32,
    send_key: Option<LessSafeKey>,
    recv_key: Option<LessSafeKey>,
    peer_addr: Option<SocketAddr>,
    next_send_counter: u64,
    highest_recv_counter: u64,
    seen_recv: bool,
    last_sent: Option<Vec<u8>>,
}

impl UserspaceMeshTunnel {
    pub fn new() -> Result<Self, String> {
        let socket = UdpSocket::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
        socket.set_read_timeout(Some(Duration::from_secs(5))).map_err(|e| e.to_string())?;
        let private_key = EphemeralPrivateKey::generate(&X25519, &SystemRandom::new()).map_err(|e| e.to_string())?;
        let pubkey = private_key.compute_public_key().map_err(|e| e.to_string())?.as_ref().to_vec();
        let sender_idx = u32::from_be_bytes(pubkey[..4].try_into().map_err(|_| "pubkey".to_string())?);
        Ok(Self {
            socket,
            private_key: Some(private_key),
            pubkey,
            sender_idx,
            send_key: None,
            recv_key: None,
            peer_addr: None,
            next_send_counter: 1,
            highest_recv_counter: 0,
            seen_recv: false,
            last_sent: None,
        })
    }
    pub fn local_addr(&self) -> SocketAddr { self.socket.local_addr().unwrap_or_else(|_| SocketAddr::from(([127, 0, 0, 1], 0))) }
    pub fn pubkey_hex(&self) -> String { hex_encode(&self.pubkey) }
    pub fn establish_session(&mut self, peer_pubkey_hex: &str, peer_addr: SocketAddr) -> Result<(), String> {
        let peer_bytes = hex_decode(peer_pubkey_hex)?;
        if peer_bytes.len() != 32 { return Err("bad peer pubkey length".into()); }
        if peer_bytes == self.pubkey { return Err("refusing self-session with identical pubkey".into()); }
        let priv_key = self.private_key.take().ok_or("session already established")?;
        let shared = agree_ephemeral(priv_key, &UnparsedPublicKey::new(&X25519, &peer_bytes), |k| k.to_vec()).map_err(|e| e.to_string())?;
        // Derive two distinct directional ChaCha20-Poly1305 keys ordered by pubkey
        // so bidirectional traffic NEVER reuses a (key, nonce) pair.
        let (low_pk, high_pk, local_is_low) = if self.pubkey < peer_bytes {
            (self.pubkey.as_slice(), peer_bytes.as_slice(), true)
        } else {
            (peer_bytes.as_slice(), self.pubkey.as_slice(), false)
        };
        let mut salt_in = Vec::with_capacity(64);
        salt_in.extend_from_slice(low_pk);
        salt_in.extend_from_slice(high_pk);
        let salt = hkdf::Salt::new(HKDF_SHA256, &salt_in);
        let hk = salt.extract(&shared);
        let mut k_low_to_high = [0u8; 32];
        let mut k_high_to_low = [0u8; 32];
        hk.expand(&[b"axon-mesh-v1-low-to-high"], &aead::CHACHA20_POLY1305)
            .map_err(|e| e.to_string())?
            .fill(&mut k_low_to_high)
            .map_err(|e| e.to_string())?;
        hk.expand(&[b"axon-mesh-v1-high-to-low"], &aead::CHACHA20_POLY1305)
            .map_err(|e| e.to_string())?
            .fill(&mut k_high_to_low)
            .map_err(|e| e.to_string())?;
        let (send_raw, recv_raw) = if local_is_low {
            (k_low_to_high, k_high_to_low)
        } else {
            (k_high_to_low, k_low_to_high)
        };
        let send_unbound = UnboundKey::new(&aead::CHACHA20_POLY1305, &send_raw).map_err(|e| e.to_string())?;
        let recv_unbound = UnboundKey::new(&aead::CHACHA20_POLY1305, &recv_raw).map_err(|e| e.to_string())?;
        self.send_key = Some(LessSafeKey::new(send_unbound));
        self.recv_key = Some(LessSafeKey::new(recv_unbound));
        self.peer_addr = Some(peer_addr);
        Ok(())
    }
    pub fn send_encrypted(&mut self, plaintext: &[u8]) -> Result<usize, String> {
        let key = self.send_key.as_ref().ok_or("no session")?;
        let peer = self.peer_addr.ok_or("no peer")?;
        let counter = self.next_send_counter;
        self.next_send_counter = self.next_send_counter.checked_add(1).ok_or("nonce counter exhausted")?;
        let mut nonce_bytes = [0u8; 12];
        nonce_bytes[..4].copy_from_slice(&self.sender_idx.to_be_bytes());
        nonce_bytes[4..].copy_from_slice(&counter.to_be_bytes());
        let nonce = Nonce::assume_unique_for_key(nonce_bytes);
        let mut aad = Vec::with_capacity(12);
        aad.extend_from_slice(&self.sender_idx.to_be_bytes());
        aad.extend_from_slice(&counter.to_be_bytes());
        let mut buf = plaintext.to_vec();
        key.seal_in_place_append_tag(nonce, Aad::from(&aad), &mut buf).map_err(|e| e.to_string())?;
        let mut packet = Vec::with_capacity(12 + buf.len());
        packet.extend_from_slice(&self.sender_idx.to_be_bytes());
        packet.extend_from_slice(&counter.to_be_bytes());
        packet.extend_from_slice(&buf);
        self.last_sent = Some(packet.clone());
        self.socket.send_to(&packet, peer).map_err(|e| e.to_string())
    }
    pub fn recv_decrypted(&mut self) -> Result<(Vec<u8>, SocketAddr), String> {
        let key = self.recv_key.as_ref().ok_or("no session")?;
        let mut buf = [0u8; 65535];
        let (n, addr) = self.socket.recv_from(&mut buf).map_err(|e| e.to_string())?;
        if n < 12 + 16 { return Err("packet too short".into()); }
        let sender_idx = u32::from_be_bytes(buf[..4].try_into().map_err(|_| "idx".to_string())?);
        let counter = u64::from_be_bytes(buf[4..12].try_into().map_err(|_| "counter".to_string())?);
        if self.seen_recv && counter <= self.highest_recv_counter { return Err("replay rejected".into()); }
        let mut nonce_bytes = [0u8; 12];
        nonce_bytes[..4].copy_from_slice(&sender_idx.to_be_bytes());
        nonce_bytes[4..].copy_from_slice(&counter.to_be_bytes());
        let nonce = Nonce::assume_unique_for_key(nonce_bytes);
        let mut aad = Vec::with_capacity(12);
        aad.extend_from_slice(&sender_idx.to_be_bytes());
        aad.extend_from_slice(&counter.to_be_bytes());
        let mut data = buf[12..n].to_vec();
        let pt = key.open_in_place(nonce, Aad::from(&aad), &mut data).map_err(|e| e.to_string())?;
        self.highest_recv_counter = counter;
        self.seen_recv = true;
        Ok((pt.to_vec(), addr))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh_net::{AclRule, AclTestCase};
    use std::collections::HashMap;

    fn good_policy() -> MeshAclPolicy {
        MeshAclPolicy {
            groups: HashMap::new(), tag_owners: HashMap::new(),
            rules: vec![AclRule { action: "accept".into(), src: vec!["tag:dev:*".into()], dst: vec!["tag:prod:443".into()], proto: Some("tcp".into()), require_posture_healthy: true }],
            tests: vec![AclTestCase { src: "tag:dev:ci".into(), dst: "tag:prod".into(), port: 443, proto: "tcp".into(), posture_healthy: true, expect_allow: true }],
        }
    }
    fn bad_policy() -> MeshAclPolicy {
        let mut p = good_policy();
        p.tests[0].posture_healthy = false;
        p
    }
    fn reg(name: &str, ip: &str, pk: &str, ep: &str) -> MeshPeerRegistration {
        MeshPeerRegistration { peer_name: name.into(), mesh_ip: ip.into(), x25519_pubkey_hex: pk.into(), udp_endpoint: ep.into(), tags: vec!["tag:dev".into()], posture_healthy: true }
    }

    #[test]
    fn test_live_coord_server_register_map_and_acl_gate() {
        let srv = MeshCoordServer::start("test-token-123").unwrap();
        let addr = srv.addr();
        let (s, _) = coord_http_request(addr, "GET", "/v1/mesh/health", None, None).unwrap();
        assert_eq!(s, 401);
        let (s, b) = coord_http_request(addr, "GET", "/v1/mesh/health", Some("test-token-123"), None).unwrap();
        assert_eq!(s, 200);
        assert!(String::from_utf8_lossy(&b).contains("\"ok\":true"));
        for (name, ip) in [("gpumaster", "10.0.0.1"), ("megapc", "10.0.0.2")] {
            let body = serde_json::to_vec(&reg(name, ip, "abcd", "127.0.0.1:0")).unwrap();
            let (s, _) = coord_http_request(addr, "POST", "/v1/mesh/register", Some("test-token-123"), Some(&body)).unwrap();
            assert_eq!(s, 200);
        }
        let (s, b) = coord_http_request(addr, "GET", "/v1/mesh/map", Some("test-token-123"), None).unwrap();
        assert_eq!(s, 200);
        let map: MeshNetworkMap = serde_json::from_slice(&b).unwrap();
        assert_eq!(map.peers.len(), 2);
        assert!(map.peers.iter().any(|p| p.peer_name == "gpumaster"));
        assert!(map.peers.iter().any(|p| p.peer_name == "megapc"));
        let body = serde_json::to_vec(&good_policy()).unwrap();
        let (s, b) = coord_http_request(addr, "POST", "/v1/mesh/acl", Some("test-token-123"), Some(&body)).unwrap();
        assert_eq!(s, 200);
        assert!(String::from_utf8_lossy(&b).contains("tests_passed"));
        let body = serde_json::to_vec(&bad_policy()).unwrap();
        let (s, _) = coord_http_request(addr, "POST", "/v1/mesh/acl", Some("test-token-123"), Some(&body)).unwrap();
        assert_eq!(s, 400);
    }

    #[test]
    fn test_live_x25519_chacha20_udp_mesh_tunnel_and_anti_replay() {
        let srv = MeshCoordServer::start("mesh-token").unwrap();
        let mut a = UserspaceMeshTunnel::new().unwrap();
        let mut b = UserspaceMeshTunnel::new().unwrap();
        let a_addr = a.local_addr(); let b_addr = b.local_addr();
        for (name, ip, pk, ep) in [("gpumaster", "10.0.0.1", a.pubkey_hex(), a_addr.to_string()), ("megapc", "10.0.0.2", b.pubkey_hex(), b_addr.to_string())] {
            let body = serde_json::to_vec(&reg(name, ip, &pk, &ep)).unwrap();
            let (s, _) = coord_http_request(srv.addr(), "POST", "/v1/mesh/register", Some("mesh-token"), Some(&body)).unwrap();
            assert_eq!(s, 200);
        }
        let (_, body) = coord_http_request(srv.addr(), "GET", "/v1/mesh/map", Some("mesh-token"), None).unwrap();
        let map: MeshNetworkMap = serde_json::from_slice(&body).unwrap();
        assert_eq!(map.peers.len(), 2);
        let a_peer = map.peers.iter().find(|p| p.peer_name == "gpumaster").unwrap();
        let b_peer = map.peers.iter().find(|p| p.peer_name == "megapc").unwrap();
        let a_ep: SocketAddr = a_peer.udp_endpoint.parse().unwrap();
        let b_ep: SocketAddr = b_peer.udp_endpoint.parse().unwrap();
        a.establish_session(&b_peer.x25519_pubkey_hex, b_ep).unwrap();
        b.establish_session(&a_peer.x25519_pubkey_hex, a_ep).unwrap();
        a.send_encrypted(b"hello megapc").unwrap();
        let (pt, _) = b.recv_decrypted().unwrap();
        assert_eq!(pt, b"hello megapc");
        b.send_encrypted(b"hello gpumaster").unwrap();
        let (pt, _) = a.recv_decrypted().unwrap();
        assert_eq!(pt, b"hello gpumaster");
        // Tampered ciphertext fails.
        let raw = UdpSocket::bind("127.0.0.1:0").unwrap();
        let mut tampered = a.last_sent.clone().unwrap();
        let last = tampered.len() - 1;
        tampered[last] ^= 0xff;
        raw.send_to(&tampered, b_addr).unwrap();
        assert!(b.recv_decrypted().is_err());
        // Replay of already-seen datagram rejected.
        let replay = a.last_sent.clone().unwrap();
        raw.send_to(&replay, b_addr).unwrap();
        assert!(b.recv_decrypted().is_err());
    }
}
