//! Cross-OS endpoint telemetry ingest for the AI Shield: unifies Windows ETW,
//! macOS Endpoint Security, Android `VpnService`, and AxonOS-local events into
//! a single evaluation + containment pipeline.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::shield::{AiDnsSinkhole, RtrContainmentPlan, build_rtr_containment_plan};

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndpointOs {
    WindowsEtw,
    MacosEndpointSecurity,
    AndroidVpnService,
    LinuxAxonOs,
}

impl EndpointOs {
    pub fn as_str(&self) -> &'static str {
        match self {
            EndpointOs::WindowsEtw => "windows_etw",
            EndpointOs::MacosEndpointSecurity => "macos_endpoint_security",
            EndpointOs::AndroidVpnService => "android_vpn_service",
            EndpointOs::LinuxAxonOs => "linux_axon_os",
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CrossOsEventKind {
    ProcessCreate {
        image: String,
        cmdline: String,
        parent_image: String,
    },
    DnsQuery {
        domain: String,
    },
    TlsSni {
        sni: String,
        dst_port: u16,
    },
    SensitiveFileRead {
        path: String,
    },
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct CrossOsTelemetryEvent {
    pub schema: String,
    pub peer_id: String,
    pub os: EndpointOs,
    pub pid: u32,
    pub ts_ms: u64,
    pub kind: CrossOsEventKind,
}

impl CrossOsTelemetryEvent {
    pub fn new(
        peer_id: impl Into<String>,
        os: EndpointOs,
        pid: u32,
        ts_ms: u64,
        kind: CrossOsEventKind,
    ) -> Self {
        Self {
            schema: "axon.shield.endpoint_event/1".to_string(),
            peer_id: peer_id.into(),
            os,
            pid,
            ts_ms,
            kind,
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct CrossOsVerdict {
    pub allowed: bool,
    pub severity: u8,
    pub reason: String,
    pub containment: Option<RtrContainmentPlan>,
}

impl CrossOsVerdict {
    fn allow(reason: &str) -> Self {
        Self {
            allowed: true,
            severity: 0,
            reason: reason.to_string(),
            containment: None,
        }
    }

    fn block(peer_id: &str, pid: u32, severity: u8, reason: &str) -> Self {
        Self {
            allowed: false,
            severity,
            reason: reason.to_string(),
            containment: Some(build_rtr_containment_plan(
                peer_id,
                &[pid],
                reason,
            )),
        }
    }
}

#[derive(Serialize, Deserialize, Debug)]
pub struct CrossOsIngestHub {
    pub sinkhole: AiDnsSinkhole,
    pub events_by_os: BTreeMap<String, u64>,
    pub blocked_total: u64,
}

impl Default for CrossOsIngestHub {
    fn default() -> Self {
        Self {
            sinkhole: AiDnsSinkhole::default(),
            events_by_os: BTreeMap::new(),
            blocked_total: 0,
        }
    }
}

impl CrossOsIngestHub {
    pub fn new() -> Self {
        Self::default()
    }

    fn block(&mut self, peer_id: &str, pid: u32, severity: u8, reason: &str) -> CrossOsVerdict {
        self.blocked_total += 1;
        CrossOsVerdict::block(peer_id, pid, severity, reason)
    }

    pub fn evaluate_event(&mut self, ev: &CrossOsTelemetryEvent) -> CrossOsVerdict {
        *self.events_by_os.entry(ev.os.as_str().to_string()).or_default() += 1;

        match &ev.kind {
            CrossOsEventKind::DnsQuery { domain } => {
                let v = self.sinkhole.evaluate_domain(domain);
                if v.blocked {
                    self.block(&ev.peer_id, ev.pid, 8, "dns_sinkhole_blocked")
                } else {
                    CrossOsVerdict::allow("dns_query_allowed")
                }
            }
            CrossOsEventKind::TlsSni { sni, dst_port } => {
                if *dst_port == 443 {
                    let v = self.sinkhole.evaluate_domain(sni);
                    if v.blocked {
                        return self
                            .block(&ev.peer_id, ev.pid, 8, "tls_sni_sinkhole_blocked");
                    }
                }
                CrossOsVerdict::allow("tls_sni_allowed")
            }
            CrossOsEventKind::ProcessCreate {
                image,
                cmdline,
                ..
            } => {
                let lower = format!("{image} {cmdline}").to_lowercase();
                let lolbin = ["powershell -enc", "mshta http", "certutil -urlcache", "osascript -e", "launchctl load /tmp"];
                for needle in lolbin {
                    if lower.contains(needle) {
                        return self.block(&ev.peer_id, ev.pid, 9, "lolbin_blocked");
                    }
                }
                if lower.contains("/bin/sh -i") {
                    return self.block(&ev.peer_id, ev.pid, 9, "interactive_shell_blocked");
                }
                CrossOsVerdict::allow("process_create_allowed")
            }
            CrossOsEventKind::SensitiveFileRead { path } => {
                let lower = path.to_lowercase();
                let sensitive = [".ssh/id_", "login data", "cookies", "lsass", "keychain"];
                for needle in sensitive {
                    if lower.contains(needle) {
                        return self.block(&ev.peer_id, ev.pid, 9, "sensitive_file_read_blocked");
                    }
                }
                CrossOsVerdict::allow("sensitive_file_read_allowed")
            }
        }
    }

    pub fn summary(&self) -> Value {
        let by_os: serde_json::Map<String, Value> = self
            .events_by_os
            .iter()
            .map(|(k, v)| (k.clone(), json!(v)))
            .collect();
        json!({
            "events_by_os": by_os,
            "blocked_total": self.blocked_total,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_windows_etw_macos_es_and_android_vpn_evaluation() {
        let mut hub = CrossOsIngestHub::new();

        let win_lolbin = CrossOsTelemetryEvent::new(
            "peer-win",
            EndpointOs::WindowsEtw,
            101,
            1,
            CrossOsEventKind::ProcessCreate {
                image: "powershell.exe".into(),
                cmdline: "powershell -enc SQBFAFgA".into(),
                parent_image: "".into(),
            },
        );
        assert!(!hub.evaluate_event(&win_lolbin).allowed);

        let mac_keychain = CrossOsTelemetryEvent::new(
            "peer-mac",
            EndpointOs::MacosEndpointSecurity,
            202,
            1,
            CrossOsEventKind::SensitiveFileRead {
                path: "/Users/x/Library/Keychains/login.keychain-db".into(),
            },
        );
        assert!(!hub.evaluate_event(&mac_keychain).allowed);

        let android_dns = CrossOsTelemetryEvent::new(
            "peer-android",
            EndpointOs::AndroidVpnService,
            303,
            1,
            CrossOsEventKind::DnsQuery {
                domain: "pegasus-c2.invalid".into(),
            },
        );
        assert!(!hub.evaluate_event(&android_dns).allowed);

        let benign = CrossOsTelemetryEvent::new(
            "peer-ok",
            EndpointOs::LinuxAxonOs,
            404,
            1,
            CrossOsEventKind::DnsQuery {
                domain: "docs.rust-lang.org".into(),
            },
        );
        assert!(hub.evaluate_event(&benign).allowed);
    }

    #[test]
    fn test_android_vpn_scaffold_files_present() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")));
        let base = root.join("os/android/axon-shield-vpn");

        let manifest = base.join("AndroidManifest.xml");
        assert!(manifest.exists(), "missing AndroidManifest.xml");
        let manifest_text = std::fs::read_to_string(&manifest).unwrap();
        assert!(manifest_text.contains("BIND_VPN_SERVICE"));
        assert!(manifest_text.contains("AxonShieldVpnService"));

        let src = base.join("src/main/kotlin/org/axon/shield/AxonShieldVpnService.kt");
        assert!(src.exists(), "missing AxonShieldVpnService.kt");
        assert!(std::fs::read_to_string(&src).unwrap().contains("AxonShieldVpnService"));

        let gradle = base.join("build.gradle.kts");
        assert!(gradle.exists(), "missing build.gradle.kts");
    }
}
