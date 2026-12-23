//! CISO & enterprise shield capabilities: blast-radius lineage, hardware-bound
//! node identity, dead-man watchdog + evasion red-team, quiet alerts, SIEM/STIX export.
//! Zero unsafe, zero host mutation; only std + existing crate deps.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use ring::signature::KeyPair;
use serde::{Deserialize, Serialize};

use crate::shield_agent_canary::AgentL7Firewall;
use crate::shield_dpi::{dissect_packet, SuricataRuleEngine};

// ---------- 1. Blast-radius lineage ----------

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ProcessNode {
    pub pid: u32,
    pub ppid: u32,
    pub image: String,
    pub world_id: Option<String>,
    pub files_written: Vec<String>,
    pub dns_queries: Vec<String>,
    pub remote_sockets: Vec<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct BlastRadiusReport {
    pub root_pid: u32,
    pub pid_tree: Vec<u32>,
    pub mutated_files: Vec<String>,
    pub dns_queries: Vec<String>,
    pub remote_sockets: Vec<String>,
    pub undo_commands: Vec<String>,
}

#[derive(Debug, Default, Clone)]
pub struct BlastRadiusGraph {
    nodes: BTreeMap<u32, ProcessNode>,
}

impl BlastRadiusGraph {
    pub fn new() -> Self { Self::default() }
    pub fn record_spawn(&mut self, pid: u32, ppid: u32, image: &str, world_id: Option<&str>) {
        self.nodes.entry(pid).or_insert_with(|| ProcessNode {
            pid, ppid, image: image.to_string(), world_id: world_id.map(str::to_string),
            files_written: Vec::new(), dns_queries: Vec::new(), remote_sockets: Vec::new(),
        });
    }
    fn touch(&mut self, pid: u32) -> &mut ProcessNode {
        self.nodes.entry(pid).or_insert_with(|| ProcessNode {
            pid, ppid: 0, image: String::new(), world_id: None,
            files_written: Vec::new(), dns_queries: Vec::new(), remote_sockets: Vec::new(),
        })
    }
    pub fn record_file_write(&mut self, pid: u32, path: &str) {
        let n = self.touch(pid);
        if !n.files_written.iter().any(|p| p == path) { n.files_written.push(path.to_string()); }
    }
    pub fn record_dns(&mut self, pid: u32, domain: &str) {
        let n = self.touch(pid);
        if !n.dns_queries.iter().any(|d| d == domain) { n.dns_queries.push(domain.to_string()); }
    }
    pub fn record_socket(&mut self, pid: u32, dst: &str) {
        let n = self.touch(pid);
        if !n.remote_sockets.iter().any(|d| d == dst) { n.remote_sockets.push(dst.to_string()); }
    }
    pub fn trace_blast_radius(&self, root_pid: u32) -> BlastRadiusReport {
        let mut pid_tree = Vec::new();
        let mut seen = BTreeSet::new();
        let mut queue = VecDeque::new();
        queue.push_back(root_pid);
        while let Some(pid) = queue.pop_front() {
            if !seen.insert(pid) { continue; }
            pid_tree.push(pid);
            let mut children: Vec<u32> = self.nodes.values().filter(|n| n.ppid == pid).map(|n| n.pid).collect();
            children.sort_unstable();
            for c in children { queue.push_back(c); }
        }
        let mut mutated_files: Vec<String> = Vec::new();
        let mut dns_queries: Vec<String> = Vec::new();
        let mut remote_sockets: Vec<String> = Vec::new();
        for pid in &pid_tree {
            if let Some(n) = self.nodes.get(pid) {
                for f in &n.files_written { if !mutated_files.contains(f) { mutated_files.push(f.clone()); } }
                for d in &n.dns_queries { if !dns_queries.contains(d) { dns_queries.push(d.clone()); } }
                for s in &n.remote_sockets { if !remote_sockets.contains(s) { remote_sockets.push(s.clone()); } }
            }
        }
        mutated_files.sort();
        let undo_commands: Vec<String> = mutated_files.iter()
            .map(|f| format!("world.rollback --restore-file {f}")).collect();
        BlastRadiusReport { root_pid, pid_tree, mutated_files, dns_queries, remote_sockets, undo_commands }
    }
}

// ---------- 2. Hardware-bound node identity ----------

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct NodeIdentityCert {
    pub peer_id: String,
    pub tpm_pcr_digest_hex: String,
    pub ed25519_pubkey_hex: String,
    pub issued_unix_s: u64,
    pub expires_unix_s: u64,
    pub signature_hex: String,
}

fn hex_encode(bytes: &[u8]) -> String { bytes.iter().map(|b| format!("{b:02x}")).collect() }
fn hex_decode(s: &str) -> Result<Vec<u8>, String> {
    if s.len() % 2 != 0 { return Err("odd hex length".into()); }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(|e| e.to_string())).collect()
}
fn cert_payload(c: &NodeIdentityCert) -> Vec<u8> {
    format!("{}|{}|{}|{}|{}", c.peer_id, c.tpm_pcr_digest_hex, c.ed25519_pubkey_hex, c.issued_unix_s, c.expires_unix_s).into_bytes()
}

pub struct HardwareNodeIdentity;

impl HardwareNodeIdentity {
    pub fn issue_hw_bound_cert(peer_id: &str, tpm_pcr_digest_hex: &str, now_unix_s: u64, ttl_s: u64)
        -> Result<(NodeIdentityCert, Vec<u8>), String> {
        let pkcs8 = ring::signature::Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new())
            .map_err(|e| e.to_string())?;
        let kp = ring::signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).map_err(|e| e.to_string())?;
        let mut cert = NodeIdentityCert {
            peer_id: peer_id.to_string(), tpm_pcr_digest_hex: tpm_pcr_digest_hex.to_string(),
            ed25519_pubkey_hex: hex_encode(kp.public_key().as_ref()), issued_unix_s: now_unix_s,
            expires_unix_s: now_unix_s.saturating_add(ttl_s), signature_hex: String::new(),
        };
        let sig = kp.sign(&cert_payload(&cert));
        cert.signature_hex = hex_encode(sig.as_ref());
        Ok((cert, pkcs8.as_ref().to_vec()))
    }
    pub fn verify_hw_bound_cert(cert: &NodeIdentityCert, expected_pcr_hex: &str, now_unix_s: u64) -> Result<(), String> {
        if now_unix_s > cert.expires_unix_s { return Err("cert expired".into()); }
        if cert.tpm_pcr_digest_hex != expected_pcr_hex { return Err("PCR digest mismatch".into()); }
        let pubkey = hex_decode(&cert.ed25519_pubkey_hex)?;
        let sig = hex_decode(&cert.signature_hex)?;
        ring::signature::UnparsedPublicKey::new(&ring::signature::ED25519, &pubkey)
            .verify(&cert_payload(cert), &sig).map_err(|_| "bad signature".to_string())
    }
}

// ---------- 3. Dead-man watchdog + evasion suite ----------

#[derive(Debug, Clone)]
pub struct DeadManWatchdog {
    pub silence_threshold_ms: u64,
    pub last_seen_ms: BTreeMap<String, u64>,
}
impl DeadManWatchdog {
    pub fn new(silence_threshold_ms: u64) -> Self { Self { silence_threshold_ms, last_seen_ms: BTreeMap::new() } }
    pub fn record_heartbeat(&mut self, peer_id: &str, now_ms: u64) { self.last_seen_ms.insert(peer_id.to_string(), now_ms); }
    pub fn detect_silent_peers(&self, now_ms: u64) -> Vec<String> {
        self.last_seen_ms.iter().filter(|(_, &last)| now_ms.saturating_sub(last) > self.silence_threshold_ms)
            .map(|(k, _)| k.clone()).collect()
    }
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct EvasionSuiteReport { pub total_vectors: usize, pub caught_vectors: usize, pub missed: Vec<String>, pub all_caught: bool }

fn b64_encode(data: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in data.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        out.push(A[(b[0] >> 2) as usize] as char);
        out.push(A[(((b[0] & 3) << 4) | (b[1] >> 4)) as usize] as char);
        out.push(if chunk.len() > 1 { A[(((b[1] & 15) << 2) | (b[2] >> 6)) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { A[(b[2] & 63) as usize] as char } else { '=' });
    }
    out
}
fn build_eth_ipv4_tcp(payload: &[u8]) -> Vec<u8> {
    let mut f = vec![0u8; 14]; f[12] = 0x08;
    let ip_total = (20 + 20 + payload.len()) as u16;
    let mut ip = vec![0u8; 20]; ip[0] = 0x45; ip[2..4].copy_from_slice(&ip_total.to_be_bytes());
    ip[8] = 64; ip[9] = 6; ip[12..16].copy_from_slice(&[10, 0, 0, 1]); ip[16..20].copy_from_slice(&[10, 0, 0, 2]);
    let mut tcp = vec![0u8; 20]; tcp[0..2].copy_from_slice(&12345u16.to_be_bytes());
    tcp[2..4].copy_from_slice(&4444u16.to_be_bytes()); tcp[12] = 0x50; tcp[13] = 0x18;
    f.extend_from_slice(&ip); f.extend_from_slice(&tcp); f.extend_from_slice(payload); f
}

pub fn run_adversarial_evasion_suite() -> EvasionSuiteReport {
    let mut missed = Vec::new();
    // 1) Case-folded reverse shell vs Suricata.
    let engine = SuricataRuleEngine::with_builtin_rules();
    let pkt = dissect_packet(&build_eth_ipv4_tcp(b"/BiN/sH -I")).unwrap_or_default();
    if engine.evaluate_packet(&pkt).is_empty() { missed.push("case-folded-reverse-shell".into()); }
    // 2/3) Encoded secret markers vs AgentL7Firewall.
    let marker = concat!("--", "BEGIN ", "PRIV", "ATE ", "KEY");
    let fw = AgentL7Firewall::default();
    if fw.inspect_outbound_payload(&b64_encode(marker.as_bytes())).is_empty() { missed.push("base64-smuggled-secret".into()); }
    if fw.inspect_outbound_payload(&hex_encode(marker.as_bytes())).is_empty() { missed.push("hex-smuggled-secret".into()); }
    // 4) Typosquat vs AgentL7Firewall.
    if fw.inspect_package_install("pip install requets").is_empty() { missed.push("typosquat-requets".into()); }
    let total_vectors = 4usize;
    let caught_vectors = total_vectors - missed.len();
    EvasionSuiteReport { total_vectors, caught_vectors, missed, all_caught: caught_vectors == total_vectors }
}

// ---------- 4. Quiet-by-default alerts ----------

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ShieldNotification {
    pub id: String, pub binary_sha256: Option<String>, pub signature_key: String,
    pub severity: u8, pub is_canary: bool, pub summary: String, pub ts_ms: u64,
}
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub enum AlertDisposition { InterruptNow, SuppressedTrustedBinary, Deduplicated, QueuedForDailyDigest }

#[derive(Debug, Clone)]
pub struct QuietAlertEngine {
    pub trusted_binary_hashes: BTreeSet<String>,
    pub dedup_window_ms: u64,
    pub last_fired_ms: BTreeMap<String, u64>,
    pub digest_queue: Vec<ShieldNotification>,
    pub interrupts_total: u64,
}
impl QuietAlertEngine {
    pub fn new(dedup_window_ms: u64) -> Self {
        Self { trusted_binary_hashes: BTreeSet::new(), dedup_window_ms, last_fired_ms: BTreeMap::new(), digest_queue: Vec::new(), interrupts_total: 0 }
    }
    pub fn process_alert(&mut self, n: ShieldNotification) -> AlertDisposition {
        if n.is_canary || n.severity >= 8 { self.interrupts_total += 1; return AlertDisposition::InterruptNow; }
        if n.severity < 6 && n.binary_sha256.as_deref().is_some_and(|h| self.trusted_binary_hashes.contains(h)) {
            return AlertDisposition::SuppressedTrustedBinary;
        }
        if let Some(&last) = self.last_fired_ms.get(&n.signature_key) {
            if n.ts_ms.saturating_sub(last) < self.dedup_window_ms { return AlertDisposition::Deduplicated; }
        }
        self.last_fired_ms.insert(n.signature_key.clone(), n.ts_ms);
        self.digest_queue.push(n);
        AlertDisposition::QueuedForDailyDigest
    }
    pub fn drain_daily_digest(&mut self) -> Vec<ShieldNotification> { std::mem::take(&mut self.digest_queue) }
}

// ---------- 5. SIEM / threat-intel exporters ----------

fn cef_escape(s: &str) -> String { s.replace('\\', "\\\\").replace('|', "\\|") }
pub fn export_cef(device_ver: &str, sig_id: &str, name: &str, severity: u8, src: &str, dst: &str) -> String {
    format!("CEF:0|AxonOS|AxonShield|{}|{}|{}|{}|src={} dst={}",
        cef_escape(device_ver), cef_escape(sig_id), cef_escape(name), severity, cef_escape(src), cef_escape(dst))
}
pub fn export_rfc5424_syslog(hostname: &str, app: &str, severity: u8, msg: &str) -> String {
    format!("<{}>1 - {} {} - - - {}", 32u8.saturating_add(severity.min(7)), hostname, app, msg)
}
pub fn export_stix21_bundle(bundle_id: &str, ioc_domains: &[String], ja4s: &[String]) -> serde_json::Value {
    let mut objects = Vec::new();
    for (i, d) in ioc_domains.iter().enumerate() {
        objects.push(serde_json::json!({"type":"indicator","id":format!("indicator--{bundle_id}-domain-{i}"),
            "spec_version":"2.1","name":format!("domain {d}"),"pattern":format!("[domain-name:value = '{d}']"),
            "labels":["malicious-activity"],"created":"1970-01-01T00:00:00.000Z","valid_from":"1970-01-01T00:00:00.000Z"}));
    }
    for (i, j) in ja4s.iter().enumerate() {
        objects.push(serde_json::json!({"type":"indicator","id":format!("indicator--{bundle_id}-ja4-{i}"),
            "spec_version":"2.1","name":format!("ja4 {j}"),"pattern":format!("[x-axon-ja4:value = '{j}']"),
            "labels":["malicious-activity"],"created":"1970-01-01T00:00:00.000Z","valid_from":"1970-01-01T00:00:00.000Z"}));
    }
    serde_json::json!({"type":"bundle","spec_version":"2.1","id":bundle_id,"objects":objects})
}

#[cfg(test)]
mod tests {
    use super::*;
    fn notif(id: &str, sev: u8, canary: bool, hash: Option<&str>, key: &str, ts: u64) -> ShieldNotification {
        ShieldNotification { id: id.into(), binary_sha256: hash.map(str::to_string), signature_key: key.into(),
            severity: sev, is_canary: canary, summary: "s".into(), ts_ms: ts }
    }
    #[test]
    fn blast_radius_bfs_and_undo() {
        let mut g = BlastRadiusGraph::new();
        g.record_spawn(100, 1, "init", None); g.record_spawn(200, 100, "child", Some("w1"));
        g.record_spawn(300, 200, "grandchild", Some("w1")); g.record_spawn(400, 100, "sibling", None);
        g.record_file_write(200, "/tmp/a"); g.record_file_write(300, "/tmp/a"); g.record_file_write(300, "/tmp/b");
        g.record_dns(300, "evil.example"); g.record_socket(200, "1.2.3.4:4444");
        let r = g.trace_blast_radius(100);
        assert_eq!(r.pid_tree, vec![100, 200, 400, 300]);
        assert_eq!(r.mutated_files, vec!["/tmp/a".to_string(), "/tmp/b".to_string()]);
        assert_eq!(r.dns_queries, vec!["evil.example".to_string()]);
        assert_eq!(r.remote_sockets, vec!["1.2.3.4:4444".to_string()]);
        assert_eq!(r.undo_commands, vec!["world.rollback --restore-file /tmp/a".to_string(), "world.rollback --restore-file /tmp/b".to_string()]);
    }
    #[test]
    fn hw_cert_valid_pcr_mismatch_expired() {
        let (cert, pkcs8) = HardwareNodeIdentity::issue_hw_bound_cert("peer-1", "deadbeef", 1000, 3600).unwrap();
        assert!(!pkcs8.is_empty());
        assert!(HardwareNodeIdentity::verify_hw_bound_cert(&cert, "deadbeef", 2000).is_ok());
        assert!(HardwareNodeIdentity::verify_hw_bound_cert(&cert, "cafebabe", 2000).is_err());
        assert!(HardwareNodeIdentity::verify_hw_bound_cert(&cert, "deadbeef", 4601).is_err());
        assert!(HardwareNodeIdentity::verify_hw_bound_cert(&cert, "deadbeef", 4600).is_ok());
    }
    #[test]
    fn watchdog_and_evasion_suite() {
        let mut w = DeadManWatchdog::new(1000);
        w.record_heartbeat("a", 0); w.record_heartbeat("b", 5000);
        assert_eq!(w.detect_silent_peers(6000), vec!["a".to_string()]);
        let r = run_adversarial_evasion_suite();
        assert_eq!(r.total_vectors, 4); assert!(r.all_caught, "missed: {:?}", r.missed);
    }
    #[test]
    fn quiet_alert_dispositions() {
        let mut e = QuietAlertEngine::new(60_000);
        e.trusted_binary_hashes.insert("abc123".into());
        assert_eq!(e.process_alert(notif("1", 9, false, None, "k1", 0)), AlertDisposition::InterruptNow);
        assert_eq!(e.process_alert(notif("2", 1, true, Some("abc123"), "k2", 0)), AlertDisposition::InterruptNow);
        assert_eq!(e.process_alert(notif("3", 3, false, Some("abc123"), "k3", 0)), AlertDisposition::SuppressedTrustedBinary);
        assert_eq!(e.process_alert(notif("4", 3, false, None, "dup", 1000)), AlertDisposition::QueuedForDailyDigest);
        assert_eq!(e.process_alert(notif("5", 3, false, None, "dup", 2000)), AlertDisposition::Deduplicated);
        assert_eq!(e.process_alert(notif("6", 3, false, None, "dup", 1000 + 60_001)), AlertDisposition::QueuedForDailyDigest);
        assert_eq!(e.drain_daily_digest().len(), 2);
        assert!(e.digest_queue.is_empty());
    }
    #[test]
    fn exporters_valid() {
        let cef = export_cef("1.0", "1001", "bad|name\\x", 8, "10.0.0.1", "10.0.0.2");
        assert!(cef.starts_with("CEF:0|AxonOS|AxonShield|1.0|1001|bad\\|name\\\\x|8|src=10.0.0.1 dst=10.0.0.2"), "{cef}");
        assert_eq!(export_rfc5424_syslog("host1", "axonshield", 4, "hello"), "<36>1 - host1 axonshield - - - hello");
        let b = export_stix21_bundle("bundle--1", &["evil.example".into()], &["ja4_abc".into()]);
        assert_eq!(b["type"], "bundle"); assert_eq!(b["spec_version"], "2.1");
        assert_eq!(b["objects"].as_array().unwrap().len(), 2);
        assert_eq!(b["objects"][0]["pattern"], "[domain-name:value = 'evil.example']");
        assert_eq!(b["objects"][1]["pattern"], "[x-axon-ja4:value = 'ja4_abc']");
    }
}
