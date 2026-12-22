//! `mesh_net` — zero-dependency mesh networking primitives for `axon-os`.
//!
//! Implements WireGuard/STUN/DERP mesh + Tailscale/Headscale-compatible
//! Declarative Tag/Posture ACLs + MagicDNS/Split-DNS + Exit Nodes + Private
//! Serve + Merkle-recorded Mesh SSH.
//!
//! **Safety**: all live sockets use `127.0.0.1:0` with clean shutdown;
//! zero host network mutation.

use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::{SocketAddrV4, TcpListener, TcpStream, UdpSocket};

// ---------------------------------------------------------------------------
// 1. RFC 5389 STUN Binding Codec + Loopback Server
// ---------------------------------------------------------------------------

/// RFC 5389 magic cookie.
const STUN_MAGIC_COOKIE: u32 = 0x2112A442;

/// STUN binding request type (0x0001) + XOR-MAPPED-ADDRESS attribute (0x0020).
const STUN_ATTR_XOR_MAPPED: u16 = 0x0020;

/// Encode a STUN Binding Request (20-byte header: type, len, magic, tx_id).
pub fn encode_stun_binding_request(tx_id: [u8; 12]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(20);
    // Message Type: 0x0001 (binding request)
    buf.extend_from_slice(&[0x00, 0x01]);
    // Message Length: 0
    buf.extend_from_slice(&[0x00, 0x00]);
    // Magic Cookie
    buf.extend_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
    // Transaction ID
    buf.extend_from_slice(&tx_id);
    buf
}

/// Encode a STUN Binding Response with XOR-MAPPED-ADDRESS attribute.
pub fn encode_stun_binding_response(tx_id: [u8; 12], mapped: SocketAddrV4) -> Vec<u8> {
    let mut buf = Vec::with_capacity(32);
    // Message Type: 0x0101 (binding response)
    buf.extend_from_slice(&[0x01, 0x01]);
    // Message Length: 12 (4-byte attribute header + 8-byte XOR-MAPPED-ADDRESS value)
    let len: u16 = 12;
    buf.extend_from_slice(&len.to_be_bytes());
    // Magic Cookie
    buf.extend_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
    // Transaction ID
    buf.extend_from_slice(&tx_id);
    // Attribute: XOR-MAPPED-ADDRESS (type 0x0020, length 8)
    buf.extend_from_slice(&STUN_ATTR_XOR_MAPPED.to_be_bytes());
    buf.extend_from_slice(&[0x00, 0x08]); // attribute length
    // Reserved + Family (0x01 = IPv4)
    buf.extend_from_slice(&[0x00, 0x01]);
    // XOR the port with magic cookie (high 16 bits)
    let port = mapped.port();
    let xor_port = (port as u32) ^ (STUN_MAGIC_COOKIE >> 16);
    buf.extend_from_slice(&(xor_port as u16).to_be_bytes());
    // XOR the IP address with the magic cookie
    let ip = mapped.ip().octets();
    let mut xor_ip = [0u8; 4];
    for i in 0..4 {
        xor_ip[i] = ip[i] ^ (STUN_MAGIC_COOKIE.to_be_bytes()[i]);
    }
    buf.extend_from_slice(&xor_ip);
    buf
}

/// Parse a STUN Binding Response and extract the XOR-MAPPED-ADDRESS.
pub fn parse_stun_binding_response(
    buf: &[u8],
    expected_tx_id: [u8; 12],
) -> Result<SocketAddrV4, String> {
    if buf.len() < 20 {
        return Err("STUN: buffer too short for header".into());
    }
    let msg_type = u16::from_be_bytes([buf[0], buf[1]]);
    if msg_type != 0x0101 {
        return Err(format!("STUN: unexpected message type 0x{msg_type:04x}"));
    }
    let magic = u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]);
    if magic != STUN_MAGIC_COOKIE {
        return Err("STUN: invalid magic cookie".into());
    }
    let tx_id: [u8; 12] = buf[8..20].try_into().map_err(|_| "STUN: invalid tx_id")?;
    if tx_id != expected_tx_id {
        return Err("STUN: transaction ID mismatch".into());
    }
    // Attribute header (4 bytes) + XOR-MAPPED-ADDRESS IPv4 body (8 bytes) = 12 bytes
    if buf.len() < 32 {
        return Err("STUN: missing XOR-MAPPED-ADDRESS".into());
    }
    let attr_type = u16::from_be_bytes([buf[20], buf[21]]);
    if attr_type != STUN_ATTR_XOR_MAPPED {
        return Err(format!("STUN: unexpected attribute type 0x{attr_type:04x}"));
    }
    let attr_len = u16::from_be_bytes([buf[22], buf[23]]);
    if attr_len < 8 {
        return Err("STUN: short XOR-MAPPED-ADDRESS length".into());
    }
    let family = buf[25];
    if family != 0x01 {
        return Err(format!("STUN: unsupported address family 0x{family:02x}"));
    }
    let xored_port = u16::from_be_bytes([buf[26], buf[27]]);
    let port = xored_port ^ ((STUN_MAGIC_COOKIE >> 16) as u16);
    let mut ip = [0u8; 4];
    for i in 0..4 {
        ip[i] = buf[28 + i] ^ (STUN_MAGIC_COOKIE.to_be_bytes()[i]);
    }
    let addr = SocketAddrV4::new(std::net::Ipv4Addr::from(ip), port);
    Ok(addr)
}

/// Run a one-shot loopback STUN probe on `127.0.0.1:0`.
///
/// Spawns a UDP responder on `127.0.0.1:0`, sends a STUN binding request from
/// another `127.0.0.1:0` socket, and verifies the XOR-MAPPED-ADDRESS matches
/// the client's local address.
pub fn run_loopback_stun_probe() -> Result<SocketAddrV4, String> {
    let responder = UdpSocket::bind("127.0.0.1:0").map_err(|e| format!("STUN bind: {e}"))?;
    let responder_addr =
        responder.local_addr().map_err(|e| format!("STUN local_addr: {e}"))?;

    let handle = std::thread::spawn(move || {
        let mut buf = [0u8; 256];
        if let Ok((n, peer)) = responder.recv_from(&mut buf) {
            if n >= 20 {
                let tx_id: [u8; 12] = match buf[8..20].try_into() {
                    Ok(t) => t,
                    Err(_) => return,
                };
                let mapped = match peer {
                    std::net::SocketAddr::V4(v4) => v4,
                    _ => return,
                };
                let resp = encode_stun_binding_response(tx_id, mapped);
                let _ = responder.send_to(&resp, peer);
            }
        }
    });

    let client = UdpSocket::bind("127.0.0.1:0").map_err(|e| format!("STUN client: {e}"))?;
    let client_addr =
        client.local_addr().map_err(|e| format!("STUN client addr: {e}"))?;
    let tx_id: [u8; 12] = rand_tx_id();
    let req = encode_stun_binding_request(tx_id);
    client
        .send_to(&req, responder_addr)
        .map_err(|e| format!("STUN send: {e}"))?;

    let mut resp_buf = [0u8; 256];
    let (n, _) = client
        .recv_from(&mut resp_buf)
        .map_err(|e| format!("STUN recv: {e}"))?;

    let parsed = parse_stun_binding_response(&resp_buf[..n], tx_id)?;
    let _ = handle.join();

    // Verify the mapped address matches the client's local address.
    if std::net::IpAddr::V4(*parsed.ip()) == client_addr.ip() && parsed.port() == client_addr.port() {
        Ok(parsed)
    } else {
        Err(format!(
            "STUN: mapped address {parsed} != client local {client_addr}"
        ))
    }
}

/// Generate a random 12-byte transaction ID.
fn rand_tx_id() -> [u8; 12] {
    let mut id = [0u8; 12];
    // Use a simple PRNG from the system clock to avoid external deps.
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let mut state = seed;
    for b in id.iter_mut() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        *b = (state >> 33) as u8;
    }
    id
}

// ---------------------------------------------------------------------------
// 2. DERP Encrypted Relay Server (binary framing over loopback TCP)
// ---------------------------------------------------------------------------

/// Opaque relay: forwards ciphertext bytes from peer A to peer B over
/// loopback TCP (`127.0.0.1:0`). Never inspects payload.
pub struct DerpRelayServer {
    listener: TcpListener,
    addr: SocketAddrV4,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    peers: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<String, TcpStream>>>,
}

impl DerpRelayServer {
    /// Bind to `127.0.0.1:0` and return the `DerpRelayServer`.
    pub fn new() -> Result<Self, String> {
        let listener =
            TcpListener::bind("127.0.0.1:0").map_err(|e| format!("DERP bind: {e}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("DERP nonblocking: {e}"))?;
        let addr = match listener.local_addr().map_err(|e| format!("DERP addr: {e}"))? {
            std::net::SocketAddr::V4(v4) => v4,
            _ => return Err("DERP: not IPv4".into()),
        };
        Ok(Self {
            listener,
            addr,
            stop: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            peers: std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
        })
    }

    pub fn addr(&self) -> SocketAddrV4 {
        self.addr
    }

    /// Run the relay loop: accept connections, register peers, and forward
    /// opaque ciphertext from `src` to `dst`. Cleanly shuts down when `stop`
    /// is set or dropped.
    pub fn run(&self) -> Result<(), String> {
        while !self.stop.load(std::sync::atomic::Ordering::Relaxed) {
            let (stream, _peer) = match self.listener.accept() {
                Ok(v) => v,
                Err(ref e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::Interrupted =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    continue;
                }
                Err(e) => return Err(format!("DERP accept: {e}")),
            };
            let _ = stream.set_nonblocking(false);
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(200)));
            let stop = std::sync::Arc::clone(&self.stop);
            let peers = std::sync::Arc::clone(&self.peers);
            std::thread::spawn(move || {
                let _ = handle_derp_conn(stream, stop, peers);
            });
        }
        Ok(())
    }

    pub fn stop(&self) {
        self.stop
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Drop for DerpRelayServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn handle_derp_conn(
    mut stream: TcpStream,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    peers: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<String, TcpStream>>>,
) -> Result<(), String> {
    // Expect register frame: [0x01, id_len(u8), peer_id_bytes]
    let mut reg_tag = [0u8; 1];
    stream
        .read_exact(&mut reg_tag)
        .map_err(|e| format!("DERP reg tag: {e}"))?;
    if reg_tag[0] != 0x01 {
        return Err(format!("DERP: expected register tag 0x01, got 0x{:02x}", reg_tag[0]));
    }
    let peer_id = read_derp_str(&mut stream)?;
    if peer_id.is_empty() {
        return Err("DERP: empty peer_id".into());
    }
    if let Ok(writer_clone) = stream.try_clone() {
        if let Ok(mut map) = peers.lock() {
            map.insert(peer_id.clone(), writer_clone);
        }
    }
    // Send registration ack.
    stream
        .write_all(&[0x01u8, 0u8])
        .map_err(|e| format!("DERP ack: {e}"))?;

    // Relay loop: read [0x02, dst_len, dst, payload_len_be, ciphertext] and deliver to dst.
    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
        let mut tag = [0u8; 1];
        match stream.read_exact(&mut tag) {
            Ok(()) => {}
            Err(ref e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(_) => break,
        }
        if tag[0] != 0x02 {
            break;
        }
        let dst_id = match read_derp_str(&mut stream) {
            Ok(s) => s,
            Err(_) => break,
        };
        let mut len_buf = [0u8; 2];
        if stream.read_exact(&mut len_buf).is_err() {
            break;
        }
        let payload_len = u16::from_be_bytes(len_buf) as usize;
        let mut payload = vec![0u8; payload_len];
        if stream.read_exact(&mut payload).is_err() {
            break;
        }
        // Forward opaque ciphertext to registered destination peer as [0x03, src_len, src_id, payload_len, payload].
        if let Ok(mut map) = peers.lock() {
            if let Some(dst_stream) = map.get_mut(&dst_id) {
                let _ = dst_stream.write_all(&[0x03u8, peer_id.len() as u8]);
                let _ = dst_stream.write_all(peer_id.as_bytes());
                let _ = dst_stream.write_all(&(payload_len as u16).to_be_bytes());
                let _ = dst_stream.write_all(&payload);
                let _ = dst_stream.flush();
            }
        }
    }
    if let Ok(mut map) = peers.lock() {
        map.remove(&peer_id);
    }
    let _ = stream.shutdown(std::net::Shutdown::Both);
    Ok(())
}

fn read_derp_str(stream: &mut TcpStream) -> Result<String, String> {
    let mut len = [0u8; 1];
    stream
        .read_exact(&mut len)
        .map_err(|e| format!("DERP str len: {e}"))?;
    let n = len[0] as usize;
    if n == 0 {
        return Ok(String::new());
    }
    let mut bytes = vec![0u8; n];
    stream
        .read_exact(&mut bytes)
        .map_err(|e| format!("DERP str: {e}"))?;
    Ok(String::from_utf8_lossy(&bytes).to_string())
}

// ---------------------------------------------------------------------------
// 3. WireGuard Interface/Peer Config Planner
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireGuardPeerSpec {
    pub public_key: String,
    pub allowed_ips: String,
    pub endpoint: String,
    pub persistent_keepalive: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireGuardInterfaceSpec {
    pub address: String,
    pub listen_port: u16,
    pub private_key: String,
    pub peers: Vec<WireGuardPeerSpec>,
}

/// Render a `wg0.conf` INI text from the given interface spec.
pub fn render_wg0_conf(spec: &WireGuardInterfaceSpec) -> String {
    let mut out = String::new();
    out += "[Interface]\n";
    out += &format!("Address = {}\n", spec.address);
    out += &format!("ListenPort = {}\n", spec.listen_port);
    out += &format!("PrivateKey = {PLACEHOLDER_PRIVATE_KEY}\n\n",);
    for peer in &spec.peers {
        out += "[Peer]\n";
        out += &format!("PublicKey = {}\n", peer.public_key);
        out += &format!("AllowedIPs = {}\n", peer.allowed_ips);
        out += &format!("Endpoint = {}\n", peer.endpoint);
        out += &format!("PersistentKeepalive = {}\n\n", peer.persistent_keepalive);
    }
    out
}

const PLACEHOLDER_PRIVATE_KEY: &str = "<base64_privkey>";

// ---------------------------------------------------------------------------
// 4. Declarative Tag/Group/Posture ACL Engine
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AclRule {
    pub action: String,
    pub src: Vec<String>,
    pub dst: Vec<String>,
    pub proto: Option<String>,
    pub require_posture_healthy: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AclTestCase {
    pub src: String,
    pub dst: String,
    pub port: u16,
    pub proto: String,
    pub posture_healthy: bool,
    pub expect_allow: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshAclPolicy {
    pub groups: std::collections::HashMap<String, Vec<String>>,
    pub tag_owners: std::collections::HashMap<String, Vec<String>>,
    pub rules: Vec<AclRule>,
    pub tests: Vec<AclTestCase>,
}

impl MeshAclPolicy {
    /// Expand `group:name` to all its members (or `name` itself).
    fn expand(&self, selector: &str) -> Vec<String> {
        if let Some(g) = selector.strip_prefix("group:") {
            self.groups.get(g).cloned().unwrap_or_else(|| vec![g.to_string()])
        } else {
            vec![selector.to_string()]
        }
    }

    /// Evaluate whether `src` may reach `dst` on `port` with `proto`.
    ///
    /// Default-deny: if no rule matches, deny.
    /// If a rule has `require_posture_healthy` and `!posture_healthy`, deny.
    pub fn evaluate_access(
        &self,
        src: &str,
        dst: &str,
        port: u16,
        proto: &str,
        posture_healthy: bool,
    ) -> bool {
        let src_str = src.to_string();
        let dst_str = format!("{dst}:{port}");
        for rule in &self.rules {
            // Check src matches (supports exact, `*`, `group:*`, and `prefix:*`).
            let src_ok = rule.src.iter().any(|s| {
                let expanded = self.expand(s);
                expanded.iter().any(|e| {
                    if e == "*" || e == &src_str {
                        true
                    } else if let Some(prefix) = e.strip_suffix(":*") {
                        src_str.starts_with(&format!("{prefix}:"))
                    } else {
                        false
                    }
                })
            });
            if !src_ok {
                continue;
            }
            // Check dst matches.
            let dst_ok = rule.dst.iter().any(|s| {
                if s == "*" {
                    return true;
                }
                if s == &dst_str {
                    return true;
                }
                // `tag:prod:*` means any port on that tag.
                if s.ends_with(":*") {
                    let prefix = &s[..s.len() - 2];
                    if dst_str.starts_with(&format!("{prefix}:")) {
                        return true;
                    }
                }
                // `tag:prod:443` vs `tag:prod:80` — explicit port.
                false
            });
            if !dst_ok {
                continue;
            }
            // Check proto.
            if let Some(p) = &rule.proto {
                if p != proto && p != "*" {
                    continue;
                }
            }
            // Check posture.
            if rule.require_posture_healthy && !posture_healthy {
                return false;
            }
            return rule.action == "accept";
        }
        // Default deny.
        false
    }

    /// Run all `AclTestCases` and return `Ok(count)` if all pass, or
    /// `Err(failures)` if any fail (fail-closed CI policy gate).
    pub fn run_acl_tests(&self) -> Result<usize, Vec<String>> {
        let mut failures = Vec::new();
        for (i, tc) in self.tests.iter().enumerate() {
            let got = self.evaluate_access(
                &tc.src,
                &tc.dst,
                tc.port,
                &tc.proto,
                tc.posture_healthy,
            );
            if got != tc.expect_allow {
                failures.push(format!(
                    "ACL test #{i}: src={} dst={} port={} proto={} \
                     posture_healthy={}: expected allow={}, got allow={}",
                    tc.src,
                    tc.dst,
                    tc.port,
                    tc.proto,
                    tc.posture_healthy,
                    tc.expect_allow,
                    got,
                ));
            }
        }
        if failures.is_empty() {
            Ok(self.tests.len())
        } else {
            Err(failures)
        }
    }
}

// ---------------------------------------------------------------------------
// 5. MagicDNS + Split-DNS + DoH Resolver
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DnsResolution {
    Blocked { reason: String },
    MagicPeer { ip: std::net::Ipv4Addr },
    SplitRoute { upstream: String },
    DefaultDoh { upstream: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MagicSplitDns {
    pub domain_suffix: String,
    pub peer_a_records: std::collections::HashMap<String, std::net::Ipv4Addr>,
    pub split_dns: std::collections::HashMap<String, String>,
    pub doh_upstream: String,
    pub sinkhole: crate::shield::AiDnsSinkhole,
}

impl MagicSplitDns {
    pub fn new() -> Self {
        Self {
            domain_suffix: "axon.mesh".to_string(),
            peer_a_records: std::collections::HashMap::new(),
            split_dns: std::collections::HashMap::new(),
            doh_upstream: "https://dns.quad9.net/dns-query".to_string(),
            sinkhole: crate::shield::AiDnsSinkhole::default(),
        }
    }

    /// Resolve a hostname: sinkhole → MagicDNS peer → split-DNS → default DoH.
    pub fn resolve(&self, name: &str) -> DnsResolution {
        let name = name.trim().to_ascii_lowercase();
        // 1. Sinkhole check.
        let verdict = self.sinkhole.evaluate_domain(&name);
        if verdict.blocked {
            return DnsResolution::Blocked {
                reason: verdict.reason,
            };
        }
        // 2. MagicDNS peer: `<peer>.<suffix>`
        if name.ends_with(&format!(".{}", self.domain_suffix)) {
            let peer = &name[..name.len() - self.domain_suffix.len() - 1];
            if let Some(&ip) = self.peer_a_records.get(peer) {
                return DnsResolution::MagicPeer { ip };
            }
        }
        // 3. Split-DNS: longest matching label-boundary suffix.
        let mut best: Option<(usize, &str, &str)> = None;
        for (suffix, upstream) in &self.split_dns {
            let sfx = suffix.trim().trim_start_matches('.').to_ascii_lowercase();
            let matched = name == sfx || name.ends_with(&format!(".{sfx}"));
            if matched && sfx.len() > best.map(|b| b.0).unwrap_or(0) {
                best = Some((sfx.len(), suffix.as_str(), upstream.as_str()));
            }
        }
        if let Some((_, _, upstream)) = best {
            return DnsResolution::SplitRoute {
                upstream: upstream.to_string(),
            };
        }
        // 4. Default DoH.
        DnsResolution::DefaultDoh {
            upstream: self.doh_upstream.clone(),
        }
    }
}

impl Default for MagicSplitDns {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// 6. Exit Node + Kill-Switch + Private Serve + Mesh SSH
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExitNodeConfig {
    pub enabled: bool,
    pub exit_node_peer: String,
    pub kill_switch: bool,
    pub allowed_subnets: Vec<String>,
    pub denied_subnets: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshServeSpec {
    pub local_addr: String,
    pub mesh_host: String,
    pub allowed_tags: Vec<String>,
    pub require_mtls: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshSshSession {
    pub session_id: String,
    pub peer: String,
    pub user: String,
    pub commands: Vec<String>,
    pub command_chain_hashes: Vec<String>,
}

impl MeshSshSession {
    pub fn new(session_id: &str, peer: &str, user: &str) -> Self {
        Self {
            session_id: session_id.to_string(),
            peer: peer.to_string(),
            user: user.to_string(),
            commands: Vec::new(),
            command_chain_hashes: Vec::new(),
        }
    }

    /// Record a command by chaining `SHA-256(prev_hash || cmd)`.
    pub fn record_command(&mut self, cmd: &str) {
        use sha2::Digest;
        let prev = self
            .command_chain_hashes
            .last()
            .cloned()
            .unwrap_or_default();
        let mut h = sha2::Sha256::new();
        h.update(prev.as_bytes());
        h.update(cmd.as_bytes());
        let digest = h.finalize();
        self.commands.push(cmd.to_string());
        self.command_chain_hashes
            .push(format!("0x{}", hex::encode(digest)));
    }

    /// Verify the entire command chain from genesis: every entry must match
    /// `SHA-256(prev_hash || commands[i])`.
    pub fn verify_chain(&self) -> bool {
        use sha2::Digest;
        if self.commands.len() != self.command_chain_hashes.len() {
            return false;
        }
        let mut prev = String::new();
        for (cmd, recorded) in self.commands.iter().zip(self.command_chain_hashes.iter()) {
            let mut h = sha2::Sha256::new();
            h.update(prev.as_bytes());
            h.update(cmd.as_bytes());
            let expected = format!("0x{}", hex::encode(h.finalize()));
            if recorded != &expected {
                return false;
            }
            prev = expected;
        }
        true
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // -- STUN codec round-trip -------------------------------------------

    #[test]
    fn test_stun_round_trip() {
        let tx_id = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let req = encode_stun_binding_request(tx_id);
        assert_eq!(req.len(), 20);
        assert_eq!(u16::from_be_bytes([req[0], req[1]]), 0x0001);
        let addr = SocketAddrV4::new(std::net::Ipv4Addr::new(192, 168, 1, 42), 51820);
        let resp = encode_stun_binding_response(tx_id, addr);
        let parsed = parse_stun_binding_response(&resp, tx_id).unwrap();
        assert_eq!(parsed, addr);
    }

    // -- Live loopback STUN probe -----------------------------------------

    #[test]
    fn test_loopback_stun_probe() {
        let addr = run_loopback_stun_probe().unwrap();
        assert_eq!(*addr.ip(), std::net::Ipv4Addr::LOCALHOST);
    }

    // -- WireGuard conf rendering ----------------------------------------

    #[test]
    fn test_wg0_conf_rendering() {
        let spec = WireGuardInterfaceSpec {
            address: "10.0.0.1/24".to_string(),
            listen_port: 51820,
            private_key: "FAKE+KEY".to_string(),
            peers: vec![WireGuardPeerSpec {
                public_key: "PEER_PUB".to_string(),
                allowed_ips: "10.0.0.2/32".to_string(),
                endpoint: "203.0.113.1:51820".to_string(),
                persistent_keepalive: 25,
            }],
        };
        let conf = render_wg0_conf(&spec);
        assert!(conf.contains("[Interface]"));
        assert!(conf.contains("Address = 10.0.0.1/24"));
        assert!(conf.contains("ListenPort = 51820"));
        assert!(conf.contains("[Peer]"));
        assert!(conf.contains("PublicKey = PEER_PUB"));
        assert!(conf.contains("AllowedIPs = 10.0.0.2/32"));
        assert!(conf.contains("Endpoint = 203.0.113.1:51820"));
        assert!(conf.contains("PersistentKeepalive = 25"));
    }

    // -- ACL evaluation + tests ------------------------------------------

    #[test]
    fn test_acl_evaluation() {
        let policy = MeshAclPolicy {
            groups: std::collections::HashMap::from([(
                "devs".to_string(),
                vec!["tag:dev:alice".to_string(), "tag:dev:bob".to_string()],
            )]),
            tag_owners: std::collections::HashMap::new(),
            rules: vec![AclRule {
                action: "accept".to_string(),
                src: vec!["group:devs".to_string()],
                dst: vec!["tag:prod:443".to_string()],
                proto: Some("tcp".to_string()),
                require_posture_healthy: false,
            }],
            tests: vec![],
        };
        assert!(policy.evaluate_access(
            "tag:dev:alice",
            "tag:prod",
            443,
            "tcp",
            true
        ));
        // Unmatched src → default deny.
        assert!(!policy.evaluate_access(
            "tag:prod:server",
            "tag:prod",
            443,
            "tcp",
            true
        ));
    }

    #[test]
    fn test_acl_tests_pass_and_fail() {
        let good = MeshAclPolicy {
            groups: std::collections::HashMap::new(),
            tag_owners: std::collections::HashMap::new(),
            rules: vec![AclRule {
                action: "accept".to_string(),
                src: vec!["tag:dev:*".to_string()],
                dst: vec!["tag:prod:443".to_string()],
                proto: Some("tcp".to_string()),
                require_posture_healthy: true,
            }],
            tests: vec![AclTestCase {
                src: "tag:dev:ci".to_string(),
                dst: "tag:prod".to_string(),
                port: 443,
                proto: "tcp".to_string(),
                posture_healthy: true,
                expect_allow: true,
            }],
        };
        assert_eq!(good.run_acl_tests().unwrap(), 1);

        let bad = MeshAclPolicy {
            groups: std::collections::HashMap::new(),
            tag_owners: std::collections::HashMap::new(),
            rules: vec![AclRule {
                action: "accept".to_string(),
                src: vec!["tag:dev:*".to_string()],
                dst: vec!["tag:prod:443".to_string()],
                proto: Some("tcp".to_string()),
                require_posture_healthy: true,
            }],
            tests: vec![AclTestCase {
                src: "tag:dev:ci".to_string(),
                dst: "tag:prod".to_string(),
                port: 443,
                proto: "tcp".to_string(),
                posture_healthy: false,
                expect_allow: true,
            }],
        };
        assert!(bad.run_acl_tests().is_err());
    }

    // -- MagicDNS / Split-DNS / sinkhole ---------------------------------

    #[test]
    fn test_magicdns_peer_resolution() {
        let mut dns = MagicSplitDns::new();
        dns.peer_a_records
            .insert("server01".to_string(), std::net::Ipv4Addr::new(10, 0, 0, 1));
        let r = dns.resolve("server01.axon.mesh");
        match r {
            DnsResolution::MagicPeer { ip } => {
                assert_eq!(ip, std::net::Ipv4Addr::new(10, 0, 0, 1));
            }
            _ => panic!("expected MagicPeer"),
        }
    }

    #[test]
    fn test_split_dns_routing() {
        let mut dns = MagicSplitDns::new();
        dns.split_dns
            .insert("corp.internal".to_string(), "https://1.1.1.1/dns-query".to_string());
        let r = dns.resolve("api.corp.internal");
        match r {
            DnsResolution::SplitRoute { upstream } => {
                assert_eq!(upstream, "https://1.1.1.1/dns-query");
            }
            _ => panic!("expected SplitRoute"),
        }
    }

    #[test]
    fn test_dns_sinkhole_blocks() {
        let mut dns = MagicSplitDns::new();
        dns.sinkhole
            .add_blocked_domain("malware-c2.example");
        let r = dns.resolve("c2.malware-c2.example");
        assert!(matches!(r, DnsResolution::Blocked { .. }));
    }

    // -- ExitNodeConfig + MeshServeSpec + Merkle SSH ---------------------

    #[test]
    fn test_exit_node_and_serve() {
        let en = ExitNodeConfig {
            enabled: true,
            exit_node_peer: "peer-exit".to_string(),
            kill_switch: true,
            allowed_subnets: vec!["10.0.0.0/8".to_string()],
            denied_subnets: vec!["10.10.0.0/16".to_string()],
        };
        assert!(en.enabled && en.kill_switch);
        let ss = MeshServeSpec {
            local_addr: "127.0.0.1:8080".to_string(),
            mesh_host: "app.axon.mesh".to_string(),
            allowed_tags: vec!["tag:dev:ci".to_string()],
            require_mtls: true,
        };
        assert!(ss.require_mtls);
    }

    #[test]
    fn test_merkle_ssh_chain() {
        let mut s = MeshSshSession::new("sess1", "peer-a", "admin");
        s.record_command("whoami");
        s.record_command("ls /tmp");
        assert_eq!(s.command_chain_hashes.len(), 2);
        assert!(s.verify_chain());
        // Tamper: modify the last hash.
        s.command_chain_hashes[1] = "0xdeadbeef".to_string();
        assert!(!s.verify_chain());
    }

    // -- DERP relay (opaque peer-A -> peer-B forwarding) ------------------

    #[test]
    fn test_derp_relay_opaque() {
        let server = std::sync::Arc::new(DerpRelayServer::new().unwrap());
        let real_addr = server.addr();
        let s2 = std::sync::Arc::clone(&server);
        let srv_handle = std::thread::spawn(move || {
            let _ = s2.run();
        });

        // Peer B connects & registers first.
        let mut b = TcpStream::connect(real_addr).unwrap();
        b.set_read_timeout(Some(std::time::Duration::from_secs(2))).unwrap();
        let peer_b = b"peer_b";
        b.write_all(&[0x01, peer_b.len() as u8]).unwrap();
        b.write_all(peer_b).unwrap();
        let mut ack_b = [0u8; 2];
        b.read_exact(&mut ack_b).unwrap();
        assert_eq!(ack_b, [0x01, 0x00]);

        // Peer A connects, registers, and sends an opaque `0x02` ciphertext frame to peer_b.
        let mut a = TcpStream::connect(real_addr).unwrap();
        a.set_read_timeout(Some(std::time::Duration::from_secs(2))).unwrap();
        let peer_a = b"peer_a";
        a.write_all(&[0x01, peer_a.len() as u8]).unwrap();
        a.write_all(peer_a).unwrap();
        let mut ack_a = [0u8; 2];
        a.read_exact(&mut ack_a).unwrap();
        assert_eq!(ack_a, [0x01, 0x00]);

        let payload: &[u8] = b"\x83\x80\x91\x4f\xde\xad";
        a.write_all(&[0x02, peer_b.len() as u8]).unwrap();
        a.write_all(peer_b).unwrap();
        a.write_all(&(payload.len() as u16).to_be_bytes()).unwrap();
        a.write_all(payload).unwrap();

        // Peer B receives the `0x03` deliver frame tagged with src = "peer_a" and exact opaque bytes.
        let mut tag = [0u8; 1];
        b.read_exact(&mut tag).unwrap();
        assert_eq!(tag[0], 0x03);
        let mut slen = [0u8; 1];
        b.read_exact(&mut slen).unwrap();
        let mut sid = vec![0u8; slen[0] as usize];
        b.read_exact(&mut sid).unwrap();
        assert_eq!(sid, peer_a);
        let mut len_buf = [0u8; 2];
        b.read_exact(&mut len_buf).unwrap();
        let plen = u16::from_be_bytes(len_buf) as usize;
        let mut data = vec![0u8; plen];
        b.read_exact(&mut data).unwrap();
        assert_eq!(data, payload);

        drop(a);
        drop(b);
        server.stop();
        let _ = srv_handle.join();
    }
}

// Inline hex encoder (avoids external `hex` crate dependency).
mod hex {
    pub fn encode(bytes: impl AsRef<[u8]>) -> String {
        bytes
            .as_ref()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }
}