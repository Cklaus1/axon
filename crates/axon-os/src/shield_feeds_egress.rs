//! Verified threat-intel feed importer + interactive per-app egress firewall.
//! Pure offline: no host network mutation, no unsafe.

use crate::shield::AiDnsSinkhole;
use crate::shield_dpi::{parse_suricata_rule, SuricataRuleEngine};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub enum FeedKind {
    SuricataEtOpen,
    DnsHostsBlocklist,
    AbuseChJa4Csv,
    UrlhausDomains,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct FeedReceipt {
    pub name: String,
    pub kind: FeedKind,
    pub sha256_hex: String,
    pub items_loaded: usize,
    pub skipped_lines: usize,
}

pub struct ThreatIntelCatalog {
    pub suricata: SuricataRuleEngine,
    pub sinkhole: AiDnsSinkhole,
    pub malicious_ja4s: BTreeMap<String, String>,
    pub receipts: Vec<FeedReceipt>,
}

impl Default for ThreatIntelCatalog {
    fn default() -> Self {
        Self {
            suricata: SuricataRuleEngine::new(),
            sinkhole: AiDnsSinkhole::default(),
            malicious_ja4s: BTreeMap::new(),
            receipts: Vec::new(),
        }
    }
}

impl ThreatIntelCatalog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn verify_sha256_hex(bytes: &[u8], expected_hex: &str) -> Result<String, String> {
        let mut h = Sha256::new();
        h.update(bytes);
        let actual = format!("{:x}", h.finalize());
        if actual.eq_ignore_ascii_case(expected_hex.trim()) {
            Ok(actual)
        } else {
            Err(format!("sha256 mismatch: expected {expected_hex}, got {actual}"))
        }
    }

    pub fn load_feed_verified(
        &mut self,
        name: &str,
        kind: FeedKind,
        content: &str,
        expected_sha256_hex: Option<&str>,
    ) -> Result<FeedReceipt, String> {
        let mut h = Sha256::new();
        h.update(content.as_bytes());
        let actual = format!("{:x}", h.finalize());
        if let Some(exp) = expected_sha256_hex {
            Self::verify_sha256_hex(content.as_bytes(), exp)?;
        }
        let mut loaded = 0usize;
        let mut skipped = 0usize;
        match kind {
            FeedKind::SuricataEtOpen => {
                for line in content.lines() {
                    let t = line.trim();
                    if t.is_empty() || t.starts_with('#') {
                        skipped += 1;
                        continue;
                    }
                    match parse_suricata_rule(t) {
                        Ok(_) => match self.suricata.load_rules_str(t) {
                            Ok(_) => loaded += 1,
                            Err(_) => skipped += 1,
                        },
                        Err(_) => skipped += 1,
                    }
                }
            }
            FeedKind::DnsHostsBlocklist => {
                for line in content.lines() {
                    let t = line.trim();
                    if t.is_empty() || t.starts_with('#') || t.starts_with('!') {
                        skipped += 1;
                        continue;
                    }
                    let parts: Vec<&str> = t.split_whitespace().collect();
                    let domain = if parts.len() >= 2
                        && (parts[0] == "0.0.0.0" || parts[0] == "127.0.0.1" || parts[0] == "::1")
                    {
                        parts[1]
                    } else if parts.len() == 1 {
                        parts[0]
                    } else {
                        skipped += 1;
                        continue;
                    };
                    let d = domain.trim_end_matches('.').to_lowercase();
                    if d.is_empty() || d == "localhost" || d == "127.0.0.1" || d == "0.0.0.0" {
                        skipped += 1;
                        continue;
                    }
                    self.sinkhole.add_blocked_domain(&d);
                    loaded += 1;
                }
            }
            FeedKind::AbuseChJa4Csv => {
                for line in content.lines() {
                    let t = line.trim();
                    if t.is_empty() || t.starts_with('#') {
                        skipped += 1;
                        continue;
                    }
                    let lower = t.to_lowercase();
                    if lower.starts_with("ja4") || lower.starts_with("fingerprint") {
                        skipped += 1;
                        continue;
                    }
                    let mut it = t.splitn(2, ',');
                    let ja4 = it.next().unwrap_or("").trim();
                    let family = it.next().unwrap_or("").trim();
                    if ja4.is_empty() || family.is_empty() {
                        skipped += 1;
                        continue;
                    }
                    self.malicious_ja4s.insert(ja4.to_string(), family.to_string());
                    loaded += 1;
                }
            }
            FeedKind::UrlhausDomains => {
                for line in content.lines() {
                    let t = line.trim();
                    if t.is_empty() || t.starts_with('#') {
                        skipped += 1;
                        continue;
                    }
                    let host = extract_host(t);
                    match host {
                        Some(h) if !h.is_empty() && h != "localhost" => {
                            self.sinkhole.add_blocked_domain(&h);
                            loaded += 1;
                        }
                        _ => skipped += 1,
                    }
                }
            }
        }
        let receipt = FeedReceipt {
            name: name.to_string(),
            kind,
            sha256_hex: actual,
            items_loaded: loaded,
            skipped_lines: skipped,
        };
        self.receipts.push(receipt.clone());
        Ok(receipt)
    }

    pub fn is_ja4_malicious(&self, ja4: &str) -> Option<&str> {
        self.malicious_ja4s.get(ja4).map(String::as_str)
    }

    pub fn summary(&self) -> serde_json::Value {
        serde_json::json!({
            "suricata_rules": self.suricata.rules().len(),
            "malicious_ja4s": self.malicious_ja4s.len(),
            "receipts": self.receipts.len(),
            "feeds": self.receipts.iter().map(|r| serde_json::json!({
                "name": r.name, "sha256_hex": r.sha256_hex,
                "items_loaded": r.items_loaded, "skipped_lines": r.skipped_lines,
            })).collect::<Vec<_>>(),
        })
    }
}

fn extract_host(s: &str) -> Option<String> {
    let rest = if let Some(r) = s.strip_prefix("https://") {
        r
    } else if let Some(r) = s.strip_prefix("http://") {
        r
    } else {
        s
    };
    let host = rest.split('/').next()?.split(':').next()?.trim().to_lowercase();
    if host.is_empty() {
        None
    } else {
        Some(host)
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum EgressMode {
    Interactive,
    StrictBlock,
    Observe,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum EgressDecision {
    AllowOnce,
    AllowBinary,
    AllowBinaryDomain,
    Deny,
    QuarantineWorld,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct EgressRequest {
    pub binary_path: String,
    pub binary_sha256: String,
    pub pid: u32,
    pub world_id: Option<String>,
    pub dst_host: String,
    pub dst_port: u16,
    pub proto: String,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct EgressPrompt {
    pub prompt_id: String,
    pub request: EgressRequest,
    pub created_seq: u64,
    pub status: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub enum EgressVerdict {
    Allowed { rule: String },
    Denied { reason: String },
    PendingApproval { prompt_id: String },
    Quarantined { world_id: String },
}

pub struct EgressFirewall {
    pub mode: EgressMode,
    pub allowed_binaries: BTreeSet<String>,
    pub allowed_pairs: BTreeSet<(String, String)>,
    pub denied_binaries: BTreeSet<String>,
    pub pending_prompts: BTreeMap<String, EgressPrompt>,
    pub next_seq: u64,
}

impl EgressFirewall {
    pub fn new(mode: EgressMode) -> Self {
        Self {
            mode,
            allowed_binaries: BTreeSet::new(),
            allowed_pairs: BTreeSet::new(),
            denied_binaries: BTreeSet::new(),
            pending_prompts: BTreeMap::new(),
            next_seq: 1,
        }
    }

    pub fn evaluate_outbound(&mut self, req: EgressRequest) -> EgressVerdict {
        if self.denied_binaries.contains(&req.binary_sha256) {
            return EgressVerdict::Denied {
                reason: "denied_binary".to_string(),
            };
        }
        if self.allowed_binaries.contains(&req.binary_sha256) {
            return EgressVerdict::Allowed {
                rule: "allowed_binary".to_string(),
            };
        }
        if self
            .allowed_pairs
            .contains(&(req.binary_sha256.clone(), req.dst_host.to_lowercase()))
        {
            return EgressVerdict::Allowed {
                rule: "allowed_binary_domain".to_string(),
            };
        }
        match self.mode {
            EgressMode::Observe => EgressVerdict::Allowed {
                rule: "observe".to_string(),
            },
            EgressMode::StrictBlock => EgressVerdict::Denied {
                reason: "strict_default_deny".to_string(),
            },
            EgressMode::Interactive => {
                let seq = self.next_seq;
                self.next_seq += 1;
                let prompt_id = format!("prompt-{seq}");
                self.pending_prompts.insert(
                    prompt_id.clone(),
                    EgressPrompt {
                        prompt_id: prompt_id.clone(),
                        request: req,
                        created_seq: seq,
                        status: "pending".to_string(),
                    },
                );
                EgressVerdict::PendingApproval { prompt_id }
            }
        }
    }

    pub fn resolve_prompt(
        &mut self,
        prompt_id: &str,
        decision: EgressDecision,
    ) -> Result<EgressVerdict, String> {
        let prompt = self
            .pending_prompts
            .remove(prompt_id)
            .ok_or_else(|| format!("unknown prompt: {prompt_id}"))?;
        let req = prompt.request;
        match decision {
            EgressDecision::AllowOnce => Ok(EgressVerdict::Allowed {
                rule: "allow_once".to_string(),
            }),
            EgressDecision::AllowBinary => {
                self.allowed_binaries.insert(req.binary_sha256.clone());
                Ok(EgressVerdict::Allowed {
                    rule: "allowed_binary".to_string(),
                })
            }
            EgressDecision::AllowBinaryDomain => {
                self.allowed_pairs.insert((
                    req.binary_sha256.clone(),
                    req.dst_host.to_lowercase(),
                ));
                Ok(EgressVerdict::Allowed {
                    rule: "allowed_binary_domain".to_string(),
                })
            }
            EgressDecision::Deny => {
                self.denied_binaries.insert(req.binary_sha256.clone());
                Ok(EgressVerdict::Denied {
                    reason: "user_denied".to_string(),
                })
            }
            EgressDecision::QuarantineWorld => {
                self.denied_binaries.insert(req.binary_sha256.clone());
                Ok(EgressVerdict::Quarantined {
                    world_id: req.world_id.clone().unwrap_or_default(),
                })
            }
        }
    }

    pub fn pending_prompts(&self) -> Vec<EgressPrompt> {
        self.pending_prompts.values().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn sha(s: &str) -> String {
        let mut h = Sha256::new();
        h.update(s.as_bytes());
        format!("{:x}", h.finalize())
    }

    fn req(host: &str, sha: &str) -> EgressRequest {
        EgressRequest {
            binary_path: "/usr/bin/node".to_string(),
            binary_sha256: sha.to_string(),
            pid: 42,
            world_id: Some("world-1".to_string()),
            dst_host: host.to_string(),
            dst_port: 443,
            proto: "tcp".to_string(),
        }
    }

    #[test]
    fn test_verified_threat_intel_feeds_and_tamper_rejection() {
        let mut cat = ThreatIntelCatalog::new();
        let rules = "# ET Open\n\nalert tcp any any -> any any (msg:\"Test rule\"; content:\"evil\"; sid:9000001; rev:1; classtype:trojan-activity;)\nbad line\n";
        let r = cat
            .load_feed_verified("et-open", FeedKind::SuricataEtOpen, rules, Some(&sha(rules)))
            .unwrap();
        assert_eq!(r.items_loaded, 1);
        assert!(r.skipped_lines >= 1);
        assert_eq!(cat.suricata.rules().len(), 1);

        let hosts = "# Hagezi\n0.0.0.0 tracker.bad\n127.0.0.1 ads.bad\nplain.bad\n0.0.0.0 localhost\n";
        cat.load_feed_verified("hagezi", FeedKind::DnsHostsBlocklist, hosts, Some(&sha(hosts)))
            .unwrap();
        assert!(cat.sinkhole.evaluate_domain("tracker.bad").blocked);
        assert!(cat.sinkhole.evaluate_domain("ads.bad").blocked);
        assert!(cat.sinkhole.evaluate_domain("plain.bad").blocked);

        let csv = "# Abuse.ch\nja4,family\nt13i99999,Emotet\n";
        cat.load_feed_verified("abusech", FeedKind::AbuseChJa4Csv, csv, Some(&sha(csv)))
            .unwrap();
        assert_eq!(cat.is_ja4_malicious("t13i99999"), Some("Emotet"));

        let urls = "https://evil.example/path\nhttp://bad2.example:8080/x\nplain-urlhaus.example\n";
        cat.load_feed_verified("urlhaus", FeedKind::UrlhausDomains, urls, Some(&sha(urls)))
            .unwrap();
        assert!(cat.sinkhole.evaluate_domain("evil.example").blocked);
        assert!(cat.sinkhole.evaluate_domain("bad2.example").blocked);
        assert!(cat.sinkhole.evaluate_domain("plain-urlhaus.example").blocked);

        assert!(cat
            .load_feed_verified("tampered", FeedKind::UrlhausDomains, urls, Some("00"))
            .is_err());
        assert!(ThreatIntelCatalog::verify_sha256_hex(b"abc", "00").is_err());
        assert!(cat.summary()["receipts"].as_u64().unwrap() >= 4);
    }

    #[test]
    fn test_opensnitch_interactive_egress_lifecycle() {
        let mut fw = EgressFirewall::new(EgressMode::Interactive);
        let v = fw.evaluate_outbound(req("185.1.2.3", "node-sha"));
        let pid = match v {
            EgressVerdict::PendingApproval { prompt_id } => prompt_id,
            other => panic!("expected PendingApproval, got {other:?}"),
        };
        assert_eq!(fw.pending_prompts().len(), 1);
        let v = fw.resolve_prompt(&pid, EgressDecision::AllowBinaryDomain).unwrap();
        assert!(matches!(v, EgressVerdict::Allowed { .. }));
        assert!(matches!(
            fw.evaluate_outbound(req("185.1.2.3", "node-sha")),
            EgressVerdict::Allowed { .. }
        ));
        // Different host still prompts.
        let v2 = fw.evaluate_outbound(req("other.example", "node-sha"));
        let pid2 = match v2 {
            EgressVerdict::PendingApproval { prompt_id } => prompt_id,
            other => panic!("expected PendingApproval, got {other:?}"),
        };
        fw.resolve_prompt(&pid2, EgressDecision::Deny).unwrap();
        assert!(matches!(
            fw.evaluate_outbound(req("other.example", "node-sha")),
            EgressVerdict::Denied { .. }
        ));
        // Denied binary checked first even for previously allowed host.
        assert!(matches!(
            fw.evaluate_outbound(req("185.1.2.3", "node-sha")),
            EgressVerdict::Denied { .. }
        ));

        let mut strict = EgressFirewall::new(EgressMode::StrictBlock);
        assert!(matches!(
            strict.evaluate_outbound(req("x.example", "unknown")),
            EgressVerdict::Denied { reason } if reason == "strict_default_deny"
        ));
        let mut obs = EgressFirewall::new(EgressMode::Observe);
        assert!(matches!(
            obs.evaluate_outbound(req("x.example", "unknown")),
            EgressVerdict::Allowed { rule } if rule == "observe"
        ));
    }
}
