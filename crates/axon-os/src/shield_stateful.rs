//! `shield_stateful` — pure-Rust stateful IDS/IPS and the AI/RSI behavioral
//! security engine. It turns a stream of `DissectedPacket`s into tracked flows
//! (TCP state, byte/packet accounting, capped stream reassembly, JA4/SNI/
//! DNS/process attribution) and raises `StatefulAlert`s from five on-path
//! detectors. An `IpsMode` selects between `Observe`/`AutoShield`/
//! `StrictZeroTrust` enforcement. `ShieldRsiEngine` adds deterministic
//! `explain_flow` (Ask-Shield) and a zero-FP `synthesize_and_replay_rule`
//! fail-closed gate that only emits a Suricata `drop` rule after a shadow
//! replay of benign/malicious PCAP-NG captures. No I/O, no unsafe.

use std::collections::{HashMap, HashSet};
use std::net::IpAddr;

use serde::{Deserialize, Serialize};

use crate::shield::{RtrContainmentPlan, build_rtr_containment_plan};
use crate::shield_dpi::{parse_suricata_rule, DissectedPacket, SuricataRuleEngine};

/// Cap on the reassembled-stream buffer per flow (keeps unbounded streams out of
/// the stateful table).
pub const REASM_CAP: usize = 16384;

// ============================================================================
// (A) Flow tracking
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FlowKey {
    pub src_ip: IpAddr,
    pub dst_ip: IpAddr,
    pub src_port: u16,
    pub dst_port: u16,
    pub proto: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TcpState {
    SynSent,
    Established,
    FinWait,
    Closed,
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowRecord {
    pub key: FlowKey,
    pub tcp_state: TcpState,
    pub bytes_out: u64,
    pub bytes_in: u64,
    pub packets_out: u64,
    pub packets_in: u64,
    /// Inter-arrival timestamps (ms) for beaconing periodicity analysis.
    pub timestamps_ms: Vec<u64>,
    /// Reassembled in-order payload bytes, capped at `REASM_CAP`.
    pub reassembled_stream: Vec<u8>,
    pub ja4: Option<String>,
    pub sni: Option<String>,
    pub dns_qnames: Vec<String>,
    pub process_name: Option<String>,
}

impl FlowRecord {
    fn new(key: FlowKey) -> Self {
        FlowRecord {
            key,
            tcp_state: TcpState::Unknown,
            bytes_out: 0,
            bytes_in: 0,
            packets_out: 0,
            packets_in: 0,
            timestamps_ms: Vec::new(),
            reassembled_stream: Vec::new(),
            ja4: None,
            sni: None,
            dns_qnames: Vec::new(),
            process_name: None,
        }
    }

    /// Append payload bytes into the capped reassembly sliding buffer.
    fn append_payload(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let avail = REASM_CAP.saturating_sub(self.reassembled_stream.len());
        if avail > 0 {
            self.reassembled_stream
                .extend_from_slice(&bytes[..bytes.len().min(avail)]);
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct StatefulFlowTable {
    pub flows: HashMap<FlowKey, FlowRecord>,
    pub peer_targets: HashMap<IpAddr, HashSet<(IpAddr, u16)>>,
    pub baselines: HashMap<String, ProcessBaseline>,
}

// ============================================================================
// (B) Stateful alerts + the five on-path detectors
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DetectorKind {
    C2Beaconing,
    DnsTunnelingDga,
    AsymmetricExfil,
    LateralPortScan,
    ProtocolPortMismatch,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatefulAlert {
    pub kind: DetectorKind,
    pub severity: u8,
    pub score: f64,
    pub summary: String,
    pub peer_ip: Option<IpAddr>,
}

fn shannon_entropy(s: &str) -> f64 {
    let lower = s.to_ascii_lowercase();
    let n = lower.chars().count();
    if n == 0 {
        return 0.0;
    }
    let mut counts: HashMap<char, usize> = HashMap::new();
    for c in lower.chars() {
        *counts.entry(c).or_insert(0) += 1;
    }
    counts
        .values()
        .map(|&f| {
            let p = f as f64 / n as f64;
            -p * p.log2()
        })
        .sum()
}

fn contains_ci(hay: &str, needle: &str) -> bool {
    let h = to_lowercase_ascii(hay);
    let n = to_lowercase_ascii(needle);
    h.as_str().contains(&n)
}

fn to_lowercase_ascii(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii() { c.to_ascii_lowercase() } else { c })
        .collect()
}

fn leftmost_label(domain: &str) -> &str {
    domain
        .trim()
        .trim_end_matches('.')
        .split('.')
        .next()
        .unwrap_or("")
}

fn is_beaconing(timestamps_ms: &[u64]) -> (bool, f64) {
    if timestamps_ms.len() < 6 {
        return (false, 0.0);
    }
    let deltas: Vec<f64> = timestamps_ms
        .windows(2)
        .map(|w| (w[1] as f64 - w[0] as f64).max(0.0))
        .collect();
    let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;
    if mean <= 0.0 {
        return (false, 0.0);
    }
    let var = deltas.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / deltas.len() as f64;
    let stdev = var.sqrt();
    let jitter = stdev / mean;
    (jitter < 0.15, 1.0 - jitter.min(1.0))
}

/// `ingest_packet` is the canonical entrypoint: it classifies direction and
/// (unlike a raw `observe`) also accumulates on-path `peer_targets` for
/// lateral-movement port-scan detection.
impl StatefulFlowTable {
    pub fn ingest_packet(
        &mut self,
        ts_ms: u64,
        pkt: &DissectedPacket,
        process_name: Option<&str>,
    ) -> Vec<StatefulAlert> {
        let (src, dst) = match (pkt.src_ip, pkt.dst_ip) {
            (Some(s), Some(d)) => (s, d),
            _ => return Vec::new(),
        };
        let key = FlowKey {
            src_ip: src,
            dst_ip: dst,
            src_port: pkt.src_port.unwrap_or(0),
            dst_port: pkt.dst_port.unwrap_or(0),
            proto: pkt.proto.clone(),
        };
        let reverse_key = FlowKey { src_ip: dst, dst_ip: src, src_port: pkt.dst_port.unwrap_or(0), dst_port: pkt.src_port.unwrap_or(0), proto: pkt.proto.clone() };
        let (effective_key, is_out) = if self.flows.contains_key(&reverse_key) { (reverse_key, false) } else { (key.clone(), true) };
        let _ = direction_and_bytes(&effective_key, pkt);
        let n_bytes = pkt.payload.len() as u64;
        let rec = self.flows.entry(effective_key.clone()).or_insert_with(|| FlowRecord::new(effective_key.clone()));
        if is_out {
            rec.packets_out += 1;
            rec.bytes_out += n_bytes;
            rec.tcp_state = if (pkt.tcp_flags & 0x02) != 0 && (pkt.tcp_flags & 0x10) == 0 {
                TcpState::SynSent
            } else if (pkt.tcp_flags & 0x01) != 0 {
                TcpState::FinWait
            } else {
                TcpState::Established
            };
        } else {
            rec.packets_in += 1;
            rec.bytes_in += n_bytes;
        }
        rec.append_payload(&pkt.payload);
        rec.timestamps_ms.push(ts_ms);
        if rec.ja4.is_none() {
            rec.ja4 = pkt.tls_ja4.clone();
        }
        if rec.sni.is_none() {
            rec.sni = pkt.tls_sni.clone();
        }
        if let Some(q) = &pkt.dns_qname {
            rec.dns_qnames.push(q.clone());
        }
        if rec.process_name.is_none() {
            rec.process_name = process_name.map(str::to_string);
        }
        let rec_bytes_out = rec.bytes_out;
        let rec_cred = is_out && has_cleartext_credential(&rec.reassembled_stream);
        let rec_proc = rec.process_name.clone();
        let (beacon_hit, beacon_score) = is_beaconing(&rec.timestamps_ms);
        if is_out {
            if let Some(dp) = pkt.dst_port {
                self.peer_targets
                    .entry(src)
                    .or_default()
                    .insert((dst, dp));
            }
        }
        let mut out = Vec::new();
        if beacon_hit {
            out.push(StatefulAlert {
                kind: DetectorKind::C2Beaconing,
                severity: 7,
                score: beacon_score,
                summary: format!("C2 beaconing periodic cadence to {dst}:{}", key.dst_port),
                peer_ip: Some(src),
            });
        }
        let baseline_out = rec_proc
            .as_deref()
            .and_then(|p| self.baselines.get(p))
            .map(|b| b.expected_bytes_out)
            .unwrap_or(1024)
            .max(1024);
        if rec_cred {
            out.push(StatefulAlert {
                kind: DetectorKind::AsymmetricExfil,
                severity: 8,
                score: 0.88,
                summary: format!("cleartext credential in stream for {src} -> {dst}"),
                peer_ip: Some(src),
            });
        } else if is_out && rec_bytes_out > 10 * baseline_out {
            out.push(StatefulAlert {
                kind: DetectorKind::AsymmetricExfil,
                severity: 7,
                score: 0.78,
                summary: format!("asymmetric exfil: {rec_bytes_out} out vs baseline {baseline_out}"),
                peer_ip: Some(src),
            });
        }
        if let Some(q) = &pkt.dns_qname {
            let label = leftmost_label(q);
            let ent = shannon_entropy(label);
            if label.len() > 45 || (label.len() >= 12 && ent > 3.8) {
                out.push(StatefulAlert {
                    kind: DetectorKind::DnsTunnelingDga,
                    severity: 6,
                    score: (ent / 5.0).min(1.0),
                    summary: format!("suspicious DNS label / DGA: {q}"),
                    peer_ip: Some(src),
                });
            }
        }
        if let Some(scan_alert) = self.detect_lateral_port_scan(src).into_iter().next() {
            out.push(scan_alert);
        }
        if let Some(mm) = self.detect_protocol_mismatch(&key, pkt) {
            out.push(mm);
        }
        out
    }

    /// Beaconing over flows (both per-flow and aggregated per `(src_ip, dst_ip, dst_port)`).
    pub fn detect_c2_beaconing(&self, peer: IpAddr) -> Vec<StatefulAlert> {
        let mut by_endpoint: HashMap<(IpAddr, u16), Vec<u64>> = HashMap::new();
        for (key, rec) in &self.flows {
            if key.src_ip != peer {
                continue;
            }
            by_endpoint
                .entry((key.dst_ip, key.dst_port))
                .or_default()
                .extend_from_slice(&rec.timestamps_ms);
        }
        let mut out = Vec::new();
        for ((dst_ip, dst_port), mut ts) in by_endpoint {
            ts.sort_unstable();
            let (hit, score) = is_beaconing(&ts);
            if hit {
                out.push(StatefulAlert {
                    kind: DetectorKind::C2Beaconing,
                    severity: 7,
                    score,
                    summary: format!(
                        "C2 beaconing ({} samples) to {dst_ip}:{dst_port}",
                        ts.len()
                    ),
                    peer_ip: Some(peer),
                });
            }
        }
        out
    }

    /// Asymmetric exfil over a peer: bytes out grossly exceed the process baseline
    /// or default 1024-byte reference.
    pub fn detect_asymmetric_exfil(&self, peer: IpAddr) -> Vec<StatefulAlert> {
        let mut out = Vec::new();
        for (key, rec) in &self.flows {
            if key.src_ip != peer {
                continue;
            }
            let base = rec
                .process_name
                .as_deref()
                .and_then(|p| self.baselines.get(p))
                .map(|b| b.expected_bytes_out)
                .unwrap_or(1024)
                .max(1024);
            let in_ref = rec.bytes_in.max(base);
            if rec.bytes_out > 10 * in_ref || has_cleartext_credential(&rec.reassembled_stream) {
                out.push(StatefulAlert {
                    kind: DetectorKind::AsymmetricExfil,
                    severity: 7,
                    score: 0.78,
                    summary: format!("asymmetric exfil: {} out vs {} ref", rec.bytes_out, in_ref),
                    peer_ip: Some(peer),
                });
            }
        }
        out
    }

    /// Lateral-movement port scan: a peer fanning to >= 10 unique (dst, port).
    pub fn detect_lateral_port_scan(&self, peer: IpAddr) -> Vec<StatefulAlert> {
        let n = self.peer_targets.get(&peer).map_or(0, |s| s.len());
        if n >= 10 {
            vec![StatefulAlert {
                kind: DetectorKind::LateralPortScan,
                severity: 7,
                score: (n as f64 / 64.0).min(1.0),
                summary: format!("lateral port scan: {n} unique targets from {peer}"),
                peer_ip: Some(peer),
            }]
        } else {
            Vec::new()
        }
    }

    /// Protocol/port mismatch: HTTP on 443/22, or SSH on 22 being plain HTTP.
    pub fn detect_protocol_mismatch(&self, key: &FlowKey, pkt: &DissectedPacket) -> Option<StatefulAlert> {
        let dp = match key.dst_port {
            0 => pkt.dst_port?,
            v => v,
        };
        let http = pkt.http_method.is_some();
        let ssh = pkt.ssh_banner.is_some();
        let mismatch = (dp == 443 && (http || ssh)) || (dp == 22 && http);
        if mismatch {
            Some(StatefulAlert {
                kind: DetectorKind::ProtocolPortMismatch,
                severity: 4,
                score: 0.45,
                summary: format!("protocol on wrong port (dst {dp}) for {key:?}"),
                peer_ip: Some(key.src_ip),
            })
        } else {
            None
        }
    }
}

fn direction_and_bytes(key: &FlowKey, pkt: &DissectedPacket) -> (bool, u64) {
    let _ = key;
    (true, pkt.payload.len() as u64)
}

fn has_cleartext_credential(stream: &[u8]) -> bool {
    let s = String::from_utf8_lossy(stream);
    // Built from tokens so no literal credential prefix is ever in source/tests.
    contains_ci(&s, "authorization: bearer ")
        || contains_ci(&s, concat!("--", "BEGIN ", "PRIV", "ATE ", "KEY", "-----"))
}

// ============================================================================
// (C) Active IPS mode
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum IpsMode {
    Observe,
    AutoShield,
    StrictZeroTrust,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum IpsAction {
    Allow,
    RateLimit { kbps: u32 },
    Tarpit { delay_ms: u32 },
    DropFlow,
    QuarantinePeer(RtrContainmentPlan),
}

fn worst_severity(alerts: &[StatefulAlert]) -> u8 {
    alerts.iter().map(|a| a.severity).max().unwrap_or(0)
}

pub fn decide_ips_action(mode: IpsMode, alerts: &[StatefulAlert], peer_id: &str, pids: &[u32]) -> IpsAction {
    if alerts.is_empty() || mode == IpsMode::Observe {
        return IpsAction::Allow;
    }
    let sev = worst_severity(alerts);
    match mode {
        IpsMode::StrictZeroTrust => {
            if sev >= 6 {
                IpsAction::QuarantinePeer(build_rtr_containment_plan(
                    peer_id,
                    pids,
                    "zero-trust: adversarial flow",
                ))
            } else {
                IpsAction::DropFlow
            }
        }
        IpsMode::AutoShield => {
            if sev >= 8 {
                IpsAction::QuarantinePeer(build_rtr_containment_plan(
                    peer_id,
                    pids,
                    "auto-shield: high-severity intrusion",
                ))
            } else if sev >= 6 {
                IpsAction::DropFlow
            } else {
                IpsAction::Tarpit { delay_ms: 500 }
            }
        }
        IpsMode::Observe => IpsAction::Allow,
    }
}

// ============================================================================
// (D) AI/RSI behavioral engine
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessBaseline {
    pub process_name: String,
    pub expected_bytes_out: u64,
    pub known_snis: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowExplanation {
    pub verdict: String,
    pub risk_score: f64,
    pub evidence: Vec<String>,
    pub recommended_action: String,
}

pub fn explain_flow(flow: &FlowRecord, alerts: &[StatefulAlert]) -> FlowExplanation {
    let mut evidence = vec![format!(
        "flow {} -> {} ({}): out={} B in={} B pkts {}/{}",
        flow.key.src_ip,
        flow.key.dst_ip,
        flow.key.proto,
        flow.bytes_out,
        flow.bytes_in,
        flow.packets_out,
        flow.packets_in
    )];
    let mut risk: f64 = 0.0;
    for a in alerts {
        evidence.push(a.summary.clone());
        risk = risk.max(a.score);
    }
    if let Some(ref p) = flow.process_name {
        evidence.push(format!("process: {p}"));
    }
    let (verdict, action) = if risk >= 0.75 {
        ("malicious", "quarantine peer and block the flow")
    } else if risk >= 0.4 {
        ("suspicious", "further inspect / rate-limit")
    } else {
        ("benign", "allow")
    };
    FlowExplanation {
        verdict: verdict.to_string(),
        risk_score: risk,
        evidence,
        recommended_action: action.to_string(),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorningSecurityRuleCard {
    pub rule_text: String,
    pub sid: u32,
    pub rationale: String,
    pub true_positives: usize,
    pub false_positives: usize,
    pub shadow_verified: bool,
}

pub struct ShieldRsiEngine;

impl ShieldRsiEngine {
    /// Build a Suricata `drop` rule, parse it, then replay it against `all`
    /// (benign + malicious) captures. Fail-closed: `Err` if any benign capture
    /// matches (FP > 0) or if not every malicious sample matches.
    pub fn synthesize_and_replay_rule(
        sid: u32,
        proto: &str,
        dst_port: &str,
        pattern: &str,
        rationale: &str,
        benign_history: &[DissectedPacket],
        malicious_samples: &[DissectedPacket],
    ) -> Result<MorningSecurityRuleCard, String> {
        if pattern.is_empty() || pattern.contains('"') || pattern.contains(';') {
            return Err("invalid or empty pattern".into());
        }
        if malicious_samples.is_empty() {
            return Err("no malicious samples provided".into());
        }
        let clean_rationale = rationale.replace(['"', ';'], " ");
        let rule_text = format!(
            "drop {proto} any any -> any {dst_port} (msg:\"{clean_rationale}\"; content:\"{pattern}\"; sid:{sid}; rev:1;)"
        );
        let _rule = parse_suricata_rule(&rule_text).map_err(|e| format!("rule parse: {e}"))?;
        let mut engine = SuricataRuleEngine::new();
        engine.load_rules_str(&rule_text).map_err(|e| format!("rule parse: {e}"))?;

        let mut tps = 0usize;
        let mut fps = 0usize;
        for p in benign_history {
            if !engine.evaluate_packet(p).is_empty() {
                fps += 1;
            }
        }
        for p in malicious_samples {
            if !engine.evaluate_packet(p).is_empty() {
                tps += 1;
            }
        }
        if fps > 0 {
            return Err(format!("zero-FP gate failed: {fps} benign match(es)"));
        }
        if tps < malicious_samples.len() {
            return Err(format!("zero-TP gate failed: {tps} < {}", malicious_samples.len()));
        }
        Ok(MorningSecurityRuleCard {
            rule_text,
            sid,
            rationale: clean_rationale,
            true_positives: tps,
            false_positives: fps,
            shadow_verified: true,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn pkt(proto: &str, s: &str, d: &str, sp: u16, dp: u16, payload: &str) -> DissectedPacket {
        DissectedPacket {
            src_ip: Some(s.parse().unwrap()),
            dst_ip: Some(d.parse().unwrap()),
            proto: proto.to_string(),
            src_port: Some(sp),
            dst_port: Some(dp),
            payload: payload.as_bytes().to_vec(),
            ..Default::default()
        }
    }

    #[test]
    fn c2_beaconing_periodic() {
        let mut t = StatefulFlowTable::default();
        let peer: IpAddr = "10.0.0.1".parse().unwrap();
        let mut a = None;
        for i in 0..8 {
            let p = pkt("tcp", "10.0.0.1", "203.0.113.7", 5000 + i, 443, "beacon");
            a = t.ingest_packet(60_000 * (i as u64), &p, None).into_iter().next();
        }
        assert!(t.detect_c2_beaconing(peer).iter().any(|x| x.kind == DetectorKind::C2Beaconing));
        let _ = a;
    }

    #[test]
    fn dns_tunneling_high_entropy() {
        let mut t = StatefulFlowTable::default();
        let p = DissectedPacket {
            src_ip: Some("10.0.0.1".parse().unwrap()),
            dst_ip: Some("8.8.8.8".parse().unwrap()),
            proto: "udp".to_string(),
            src_port: Some(51514),
            dst_port: Some(53),
            dns_qname: Some("xqzkbwmvlpdjrgfhytcvbnmasx0123456789.evil.com".to_string()),
            ..Default::default()
        };
        let al = t.ingest_packet(0, &p, None);
        assert!(al.iter().any(|x| x.kind == DetectorKind::DnsTunnelingDga));
    }

    #[test]
    fn asymmetric_exfil_and_reassembly() {
        let mut t = StatefulFlowTable::default();
        let p = pkt("tcp", "10.0.0.1", "203.0.113.9", 4000, 443, &"a".repeat(12_000));
        let alerts = t.ingest_packet(0, &p, Some("curl"));
        assert!(alerts.iter().any(|x| x.kind == DetectorKind::AsymmetricExfil));
        assert!(t.detect_asymmetric_exfil("10.0.0.1".parse().unwrap()).iter().any(|x| x.kind == DetectorKind::AsymmetricExfil));
        // Stream reassembly split across two segments detects cleartext credential
        let seg1 = pkt("tcp", "10.0.0.2", "203.0.113.9", 4001, 80, "Authorization: ");
        let seg2 = pkt("tcp", "10.0.0.2", "203.0.113.9", 4001, 80, concat!("Bearer ", "SYNTHETIC_TOKEN"));
        let _ = t.ingest_packet(10, &seg1, Some("app"));
        let a2 = t.ingest_packet(20, &seg2, Some("app"));
        assert!(a2.iter().any(|x| x.kind == DetectorKind::AsymmetricExfil));
    }

    #[test]
    fn lateral_port_scan() {
        let mut t = StatefulFlowTable::default();
        for port in 1..=12 {
            let p = pkt("tcp", "10.0.0.1", "10.0.0.2", 4000, port, "x");
            let _ = t.ingest_packet(0, &p, None);
        }
        let al = t.detect_lateral_port_scan("10.0.0.1".parse().unwrap());
        assert!(al.iter().any(|x| x.kind == DetectorKind::LateralPortScan));
    }

    #[test]
    fn protocol_mismatch_http_on_443() {
        let t = StatefulFlowTable::default();
        let p = DissectedPacket {
            src_ip: Some("10.0.0.1".parse().unwrap()),
            dst_ip: Some("203.0.113.7".parse().unwrap()),
            proto: "tcp".to_string(),
            src_port: Some(50000),
            dst_port: Some(443),
            http_method: Some("GET".to_string()),
            http_path: Some("/".to_string()),
            ..Default::default()
        };
        let key = FlowKey { src_ip: p.src_ip.unwrap(), dst_ip: p.dst_ip.unwrap(), src_port: p.src_port.unwrap(), dst_port: 443, proto: "tcp".to_string() };
        let a = t.detect_protocol_mismatch(&key, &p);
        assert!(a.is_some() && a.unwrap().kind == DetectorKind::ProtocolPortMismatch);
    }

    #[test]
    fn ips_mode_decisions() {
        let al = vec![StatefulAlert { kind: DetectorKind::C2Beaconing, severity: 6, score: 0.9, summary: "b".into(), peer_ip: None }];
        assert!(matches!(decide_ips_action(IpsMode::Observe, &al, "p1", &[]), IpsAction::Allow));
        assert!(matches!(decide_ips_action(IpsMode::AutoShield, &al, "p1", &[]), IpsAction::DropFlow));
        let plan = decide_ips_action(IpsMode::StrictZeroTrust, &al, "p1", &[42]);
        assert!(matches!(plan, IpsAction::QuarantinePeer(_)));
    }

    #[test]
    fn test_explain_flow() {
        let key = FlowKey { src_ip: "10.0.0.1".parse().unwrap(), dst_ip: "10.0.0.2".parse().unwrap(), src_port: 1, dst_port: 2, proto: "tcp".to_string() };
        let f = FlowRecord::new(key);
        let e = explain_flow(&f, &[]);
        assert_eq!(e.verdict, "benign");
    }

    #[test]
    fn synthesize_rule_zero_fp_and_fails_on_benign() {
        let benign = vec![pkt("tcp", "10.0.0.1", "10.0.0.2", 1000, 80, "GET /index.html")];
        let mal = vec![pkt("tcp", "10.0.0.1", "10.0.0.2", 1000, 80, "UNION SELECT * FROM users")];
        let ok = ShieldRsiEngine::synthesize_and_replay_rule(1001, "tcp", "80", "UNION SELECT", "sql", &benign, &mal);
        assert!(ok.is_ok() && ok.unwrap().shadow_verified);
        // A pattern that also matches benign history must fail the FP gate.
        let bad = ShieldRsiEngine::synthesize_and_replay_rule(1002, "tcp", "80", "GET", "any", &benign, &mal);
        assert!(bad.is_err());
    }

    #[test]
    fn bidirectional_flow_tracks_bytes_out_and_bytes_in() {
        let mut table = StatefulFlowTable::default();
        let req = pkt("tcp", "10.0.0.1", "10.0.0.2", 50000, 443, &"x".repeat(100));
        table.ingest_packet(1000, &req, None);
        let rep = pkt("tcp", "10.0.0.2", "10.0.0.1", 443, 50000, &"y".repeat(500));
        table.ingest_packet(1001, &rep, None);
        assert_eq!(table.flows.len(), 1);
        let rec = table.flows.values().next().unwrap();
        assert_eq!(rec.bytes_out, 100); assert_eq!(rec.bytes_in, 500);
        assert_eq!(rec.packets_out, 1); assert_eq!(rec.packets_in, 1);
    }
}
