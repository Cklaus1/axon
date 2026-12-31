//! Wave L2 (#2 + Option A Part 2) — Live `Axon Shield` UDP DNS Sinkhole Server &
//! Read-Only Linux `/proc` Fileless/Process Telemetry Sensor.
//!
//! Strictly non-destructive: binds only validated loopback/Tailscale addresses (`0.0.0.0`
//! hard-rejected) and reads `/proc` strictly read-only without signaling or mutating processes.

use std::fs;
use std::net::{SocketAddr, UdpSocket};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::appliance::validate_appliance_bind_address;
use crate::axond::now_epoch_ms;
use crate::shield::{evaluate_fileless_exec, Severity, ShieldAlert, ShieldEngine};

pub const SHIELD_LIVE_SCHEMA: &str = "axon.os.shield_live/1";

/// Parse the QNAME from an RFC 1035 DNS query packet (bounds-checked, rejects pointers/truncation).
pub fn parse_dns_query_name(pkt: &[u8]) -> Result<(String, usize), String> {
    if pkt.len() < 13 {
        return Err("dns: packet shorter than 12-byte header + root label".into());
    }
    let qdcount = u16::from_be_bytes([pkt[4], pkt[5]]);
    if qdcount == 0 {
        return Err("dns: QDCOUNT == 0".into());
    }
    let mut pos = 12usize;
    let mut labels: Vec<String> = Vec::new();
    let mut total_chars = 0usize;

    loop {
        if pos >= pkt.len() {
            return Err("dns: truncated QNAME".into());
        }
        let len = pkt[pos] as usize;
        pos += 1;
        if len == 0 {
            break;
        }
        if (len & 0xC0) != 0 {
            return Err("dns: unexpected compression pointer in question".into());
        }
        if len > 63 || pos + len > pkt.len() {
            return Err("dns: malformed or out-of-bounds label".into());
        }
        total_chars += len + 1;
        if total_chars > 255 {
            return Err("dns: QNAME exceeds 255 octets".into());
        }
        let label = String::from_utf8_lossy(&pkt[pos..pos + len]).to_ascii_lowercase();
        labels.push(label);
        pos += len;
    }
    if pos + 4 > pkt.len() {
        return Err("dns: truncated QTYPE/QCLASS".into());
    }
    Ok((labels.join("."), pos + 4))
}

/// Build an RFC 1035 DNS response packet echoing Transaction ID and Question with `rcode`
/// (`0` = NOERROR, `3` = NXDOMAIN).
pub fn build_dns_response(query: &[u8], question_end: usize, rcode: u8) -> Result<Vec<u8>, String> {
    if query.len() < 12 || question_end > query.len() || question_end < 13 {
        return Err("dns: invalid query bounds for response".into());
    }
    let mut resp = Vec::with_capacity(question_end);
    resp.extend_from_slice(&query[..question_end]);
    // Header flags: QR=1 (0x80), preserve RD (bit 0 of byte 2), RA=1 (0x80), RCODE in low 4 bits
    let rd = query[2] & 0x01;
    resp[2] = 0x80 | rd;
    resp[3] = 0x80 | (rcode & 0x0F);
    // QDCOUNT = 1, ANCOUNT = 0, NSCOUNT = 0, ARCOUNT = 0
    resp[4] = 0;
    resp[5] = 1;
    resp[6] = 0;
    resp[7] = 0;
    resp[8] = 0;
    resp[9] = 0;
    resp[10] = 0;
    resp[11] = 0;
    Ok(resp)
}

/// Build a minimal RFC 1035 standard A-record query packet (useful for tests & probes).
pub fn build_dns_query(txid: u16, domain: &str) -> Vec<u8> {
    let mut pkt = Vec::with_capacity(32 + domain.len());
    pkt.extend_from_slice(&txid.to_be_bytes());
    pkt.extend_from_slice(&[0x01, 0x00]); // RD=1
    pkt.extend_from_slice(&[0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
    for label in domain.trim_end_matches('.').split('.') {
        if label.is_empty() {
            continue;
        }
        let b = label.as_bytes();
        pkt.push(b.len().min(63) as u8);
        pkt.extend_from_slice(&b[..b.len().min(63)]);
    }
    pkt.push(0); // root terminator
    pkt.extend_from_slice(&[0x00, 0x01, 0x00, 0x01]); // QTYPE=A, QCLASS=IN
    pkt
}

pub struct LiveDnsSinkholeServer {
    bound_addr: SocketAddr,
    queries_total: Arc<AtomicU64>,
    blocked_total: Arc<AtomicU64>,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl LiveDnsSinkholeServer {
    /// Start the live non-root UDP DNS sinkhole server.
    /// Rejects `0.0.0.0` or public IPs fail-closed (loopback / Tailscale CGNAT only).
    pub fn start(
        bind_addr: &str,
        engine: Arc<Mutex<ShieldEngine>>,
        shutdown: Arc<AtomicBool>,
    ) -> Result<Self, String> {
        let parsed: SocketAddr = bind_addr
            .parse()
            .map_err(|e| format!("shield_dns: invalid bind addr `{bind_addr}`: {e}"))?;
        validate_appliance_bind_address(&parsed.ip().to_string())?;

        let sock = UdpSocket::bind(parsed)
            .map_err(|e| format!("shield_dns: bind `{bind_addr}` failed: {e}"))?;
        let bound_addr = sock
            .local_addr()
            .map_err(|e| format!("shield_dns: local_addr failed: {e}"))?;
        sock.set_read_timeout(Some(Duration::from_millis(25)))
            .map_err(|e| format!("shield_dns: set_read_timeout failed: {e}"))?;

        let queries_total = Arc::new(AtomicU64::new(0));
        let blocked_total = Arc::new(AtomicU64::new(0));
        let q_clone = Arc::clone(&queries_total);
        let b_clone = Arc::clone(&blocked_total);
        let stop_clone = Arc::clone(&shutdown);

        let handle = thread::spawn(move || {
            let mut buf = [0u8; 1500];
            while !stop_clone.load(Ordering::Relaxed) {
                match sock.recv_from(&mut buf) {
                    Ok((n, src)) => {
                        let pkt = &buf[..n];
                        let Ok((domain, q_end)) = parse_dns_query_name(pkt) else {
                            continue;
                        };
                        q_clone.fetch_add(1, Ordering::Relaxed);
                        let (blocked, reason, severity) = {
                            if let Ok(mut eng) = engine.lock() {
                                let v = eng.dns.evaluate_domain(&domain);
                                if v.blocked {
                                    eng.record_alert(
                                        now_epoch_ms(),
                                        ShieldAlert {
                                            plugin: "live_udp_dns_sinkhole".into(),
                                            rule_id: format!("DNS-LIVE-{}", v.reason.to_uppercase()),
                                            severity: v.severity,
                                            mitre_tactic: Some("TA0011:CommandAndControl".into()),
                                            summary: format!(
                                                "Sinkholed live UDP DNS query `{}` from {} ({})",
                                                v.domain,
                                                src.ip(),
                                                v.reason
                                            ),
                                            peer_id: Some(src.ip().to_string()),
                                            recommended_action: "sinkhole_nxdomain".into(),
                                        },
                                    );
                                    eng.threat_graph.add_edge(
                                        &format!("peer:{}", src.ip()),
                                        "dns_blocked",
                                        &v.domain,
                                    );
                                }
                                (v.blocked, v.reason, v.severity)
                            } else {
                                (false, String::new(), Severity::Info)
                            }
                        };
                        let _ = (reason, severity);
                        let rcode = if blocked {
                            b_clone.fetch_add(1, Ordering::Relaxed);
                            3 // NXDOMAIN
                        } else {
                            0 // NOERROR
                        };
                        if let Ok(resp) = build_dns_response(pkt, q_end, rcode) {
                            let _ = sock.send_to(&resp, src);
                        }
                    }
                    Err(ref e)
                        if e.kind() == std::io::ErrorKind::WouldBlock
                            || e.kind() == std::io::ErrorKind::TimedOut => {}
                    Err(_) => {
                        thread::sleep(Duration::from_millis(10));
                    }
                }
            }
        });

        Ok(Self {
            bound_addr,
            queries_total,
            blocked_total,
            shutdown,
            handle: Some(handle),
        })
    }

    pub fn addr(&self) -> SocketAddr {
        self.bound_addr
    }

    pub fn queries_total(&self) -> u64 {
        self.queries_total.load(Ordering::Relaxed)
    }

    pub fn blocked_total(&self) -> u64 {
        self.blocked_total.load(Ordering::Relaxed)
    }

    pub fn shutdown(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for LiveDnsSinkholeServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcTelemetryReport {
    pub schema: String,
    pub proc_root: String,
    pub scanned_pids: usize,
    pub alerts_triggered: usize,
    pub alerts: Vec<ShieldAlert>,
    pub threat_graph_edges: usize,
    pub threat_graph_merkle: String,
}

/// Strictly read-only scan of `<proc_root>/<pid>/{exe,cmdline,environ}` feeding
/// fileless-exec & secret-exfil telemetry into `ShieldEngine`.
pub fn scan_proc_telemetry(
    proc_root: &Path,
    engine: &mut ShieldEngine,
    max_pids: usize,
) -> ProcTelemetryReport {
    let mut scanned = 0usize;
    let mut alerts = Vec::new();
    let ts = now_epoch_ms();

    if let Ok(rd) = fs::read_dir(proc_root) {
        let mut pids: Vec<(u32, std::path::PathBuf)> = rd
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                let pid = name.parse::<u32>().ok()?;
                Some((pid, e.path()))
            })
            .collect();
        pids.sort_by_key(|(pid, _)| *pid);

        for (pid, pdir) in pids.into_iter().take(max_pids.max(1)) {
            scanned += 1;
            let exe = fs::read_link(pdir.join("exe"))
                .map(|p| p.to_string_lossy().into_owned())
                .or_else(|_| fs::read_to_string(pdir.join("exe_path")).map(|s| s.trim().to_string()))
                .unwrap_or_default();

            let mut env_pairs: Vec<(String, String)> = Vec::new();
            if let Ok(env_raw) = fs::read(pdir.join("environ")) {
                for chunk in env_raw.split(|&b| b == 0) {
                    if let Ok(s) = std::str::from_utf8(chunk) {
                        if let Some((k, v)) = s.split_once('=') {
                            if k == "LD_PRELOAD" {
                                env_pairs.push((k.to_string(), v.to_string()));
                            }
                        }
                    }
                }
            }

            if !exe.is_empty() || !env_pairs.is_empty() {
                if let Err(reason) = evaluate_fileless_exec(&exe, &env_pairs) {
                    let alert = ShieldAlert {
                        plugin: "proc_live_sensor".into(),
                        rule_id: "PROC-FILELESS-01".into(),
                        severity: Severity::Critical,
                        mitre_tactic: Some("TA0005:DefenseEvasion".into()),
                        summary: format!("PID {pid}: {reason}"),
                        peer_id: None,
                        recommended_action: "inspect_and_contain_pid_tree".into(),
                    };
                    engine
                        .threat_graph
                        .add_edge(&format!("pid:{pid}"), "exec_anomaly", &exe);
                    engine.record_alert(ts, alert.clone());
                    alerts.push(alert);
                }
            }
        }
    }

    ProcTelemetryReport {
        schema: SHIELD_LIVE_SCHEMA.into(),
        proc_root: proc_root.display().to_string(),
        scanned_pids: scanned,
        alerts_triggered: alerts.len(),
        alerts,
        threat_graph_edges: engine.threat_graph.edge_count(),
        threat_graph_merkle: engine.threat_graph.merkle_root(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_live_udp_dns_sinkhole_blocks_dga_and_allows_clean() {
        let engine = Arc::new(Mutex::new(ShieldEngine::new()));
        let stop = Arc::new(AtomicBool::new(false));

        // 0.0.0.0 MUST be rejected fail-closed.
        assert!(LiveDnsSinkholeServer::start(
            "0.0.0.0:0",
            Arc::clone(&engine),
            Arc::clone(&stop)
        )
        .is_err());

        let mut srv = LiveDnsSinkholeServer::start(
            "127.0.0.1:0",
            Arc::clone(&engine),
            Arc::clone(&stop),
        )
        .expect("start live dns sinkhole");
        let addr = srv.addr();

        let client = UdpSocket::bind("127.0.0.1:0").unwrap();
        client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();

        // 1. Send DGA query -> expect NXDOMAIN (RCODE == 3)
        let q_dga = build_dns_query(0xBEEF, "qx8z9m2k7v4p1n6w3j.net");
        client.send_to(&q_dga, addr).unwrap();
        let mut resp = [0u8; 512];
        let (n, _) = client.recv_from(&mut resp).unwrap();
        assert!(n >= 12);
        assert_eq!([resp[0], resp[1]], [0xBE, 0xEF]);
        assert_eq!(resp[3] & 0x0F, 3, "DGA domain must return NXDOMAIN (rcode=3)");

        // 2. Send clean query -> expect NOERROR (RCODE == 0)
        let q_ok = build_dns_query(0xCAFE, "docs.rust-lang.org");
        client.send_to(&q_ok, addr).unwrap();
        let (n2, _) = client.recv_from(&mut resp).unwrap();
        assert!(n2 >= 12);
        assert_eq!([resp[0], resp[1]], [0xCA, 0xFE]);
        assert_eq!(resp[3] & 0x0F, 0, "clean domain must return NOERROR (rcode=0)");

        assert_eq!(srv.queries_total(), 2);
        assert_eq!(srv.blocked_total(), 1);
        assert_eq!(engine.lock().unwrap().siem.verify_chain().unwrap(), 1);

        srv.shutdown();
    }

    #[test]
    fn test_proc_telemetry_sensor_detects_fileless_and_ld_preload() {
        let tmp = std::env::temp_dir().join(format!(
            "axon-proc-mock-{}-{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("101")).unwrap();
        fs::write(tmp.join("101/exe_path"), "memfd:dropper\n").unwrap();
        fs::create_dir_all(tmp.join("102")).unwrap();
        fs::write(tmp.join("102/exe_path"), "/usr/local/bin/axon-ls\n").unwrap();
        fs::write(tmp.join("102/environ"), b"PATH=/usr/bin\0LD_PRELOAD=/tmp/evil.so\0").unwrap();
        fs::create_dir_all(tmp.join("103")).unwrap();
        fs::write(tmp.join("103/exe_path"), "/usr/local/bin/axon-cat\n").unwrap();

        let mut engine = ShieldEngine::new();
        let rep = scan_proc_telemetry(&tmp, &mut engine, 64);
        assert_eq!(rep.scanned_pids, 3);
        assert_eq!(rep.alerts_triggered, 2);
        assert_eq!(rep.threat_graph_edges, 2);
        assert_eq!(engine.siem.verify_chain().unwrap(), 2);

        let _ = fs::remove_dir_all(&tmp);
    }
}
