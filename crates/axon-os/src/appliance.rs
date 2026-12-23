//! Wave P4 — Portable Tailscale Cloud/Edge Desktop Appliance (Option D).
//!
//! Generates a zero-root, content-addressed portable Axon OS appliance bundle connecting:
//! - `axond` control plane,
//! - OmniSurface RustDesk-style instant fleet switcher,
//! - Firecracker KVM warm pool (when `/dev/kvm` is present),
//! - 685 KiB Browser-Tab Axon Pod (`axon_pod.html`),
//! - Mission Control dashboard (`mission_control.html`),
//! strictly bound to loopback (`127.0.0.1`/`::1`) or Tailscale CGNAT (`100.64.0.0/10`),
//! never `0.0.0.0` or public interfaces.

use std::collections::BTreeMap;
use std::fs;
use std::net::{IpAddr, Ipv4Addr};
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const EDGE_APPLIANCE_SCHEMA: &str = "axon.os.edge_appliance/1";
pub const APPLIANCE_MANIFEST_SCHEMA: &str = "axon.os.edge_appliance_bundle/1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetPlatform {
    Linux,
    Wsl2,
    Macos,
    Windows,
    AndroidFold7,
}

impl TargetPlatform {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "linux" => Ok(Self::Linux),
            "wsl" | "wsl2" => Ok(Self::Wsl2),
            "mac" | "macos" | "darwin" => Ok(Self::Macos),
            "win" | "windows" => Ok(Self::Windows),
            "android" | "fold7" | "android_fold7" | "zfold7" => Ok(Self::AndroidFold7),
            other => Err(format!(
                "ApplianceDenied: unsupported platform `{other}` (expected linux|wsl2|macos|windows|android_fold7)"
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Linux => "linux",
            Self::Wsl2 => "wsl2",
            Self::Macos => "macos",
            Self::Windows => "windows",
            Self::AndroidFold7 => "android_fold7",
        }
    }

    pub fn supports_local_kvm(self) -> bool {
        matches!(self, Self::Linux | Self::Wsl2)
    }

    pub fn recommended_launcher(self) -> &'static str {
        match self {
            Self::Linux => "bash ./start-axon-appliance.sh --profile linux",
            Self::Wsl2 => "bash ./start-axon-appliance.sh --profile wsl2 --bridge-loopback",
            Self::Macos => "sh ./start-axon-appliance.sh --profile macos --remote-kvm tailscale",
            Self::Windows => "powershell -File .\\start-axon-appliance.ps1 -TailscaleOnly",
            Self::AndroidFold7 => "open ./axon_pod.html?mode=fold7_deck&tailscale=1",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApplianceComponent {
    pub name: String,
    pub enabled: bool,
    pub transport: String,
    pub notes: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EdgeAppliancePlan {
    pub schema: String,
    pub platform: TargetPlatform,
    pub bind_address: String,
    pub tailscale_only: bool,
    pub zero_root_required: bool,
    pub kvm_available: bool,
    pub deploy_budget_s: u32,
    pub launcher_cmd: String,
    pub components: Vec<ApplianceComponent>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortableBundleManifest {
    pub schema: String,
    pub platform: TargetPlatform,
    pub bind_address: String,
    pub files: BTreeMap<String, String>,
    pub bundle_merkle_sha256: String,
}

fn sha256_hex(data: &[u8]) -> String {
    Sha256::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Strictly permit only loopback (`127.0.0.0/8`, `::1`) or Tailscale CGNAT (`100.64.0.0/10`).
/// Hard-rejects `0.0.0.0`, `::`, RFC1918 LAN wildcards, and public IPs.
pub fn validate_appliance_bind_address(addr: &str) -> Result<String, String> {
    let trimmed = addr.trim();
    let ip: IpAddr = trimmed
        .parse()
        .map_err(|_| format!("ApplianceDenied: invalid IP bind address `{trimmed}`"))?;
    match ip {
        IpAddr::V4(v4) => {
            if v4 == Ipv4Addr::UNSPECIFIED {
                return Err("ApplianceDenied: wildcard bind 0.0.0.0 is forbidden".into());
            }
            let octets = v4.octets();
            let is_loopback = octets[0] == 127;
            // Tailscale CGNAT range: 100.64.0.0/10 (100.64.0.0 - 100.127.255.255)
            let is_tailscale_cgnat = octets[0] == 100 && (64..=127).contains(&octets[1]);
            if is_loopback || is_tailscale_cgnat {
                Ok(v4.to_string())
            } else {
                Err(format!(
                    "ApplianceDenied: bind address `{v4}` is outside loopback (127.0.0.0/8) and Tailscale CGNAT (100.64.0.0/10)"
                ))
            }
        }
        IpAddr::V6(v6) => {
            if v6.is_loopback() {
                Ok(v6.to_string())
            } else {
                Err(format!(
                    "ApplianceDenied: IPv6 bind address `{v6}` is forbidden (only ::1 allowed)"
                ))
            }
        }
    }
}

pub fn build_appliance_plan(
    platform: TargetPlatform,
    bind_address: &str,
    kvm_available: bool,
) -> Result<EdgeAppliancePlan, String> {
    let validated_bind = validate_appliance_bind_address(bind_address)?;
    let local_kvm = kvm_available && platform.supports_local_kvm();
    let components = vec![
        ApplianceComponent {
            name: "axond".into(),
            enabled: true,
            transport: "af_unix+tailscale_bridge".into(),
            notes: "Control plane with World undo, Vault, and RSI scheduling".into(),
        },
        ApplianceComponent {
            name: "omnisurface_switcher".into(),
            enabled: true,
            transport: "tailscale_webrtc_60fps".into(),
            notes: "RustDesk-style instant fleet switching + semantic-first tile fallback".into(),
        },
        ApplianceComponent {
            name: "firecracker_warm_pool".into(),
            enabled: local_kvm,
            transport: if local_kvm { "local_kvm_16ms" } else { "remote_tailscale_kvm" }.into(),
            notes: if local_kvm {
                "Local hardware KVM warm microVM pool".into()
            } else {
                "Dispatches untrusted tasks to remote Tailscale Linux peer warm KVM pool".into()
            },
        },
        ApplianceComponent {
            name: "axon_pod_wasm".into(),
            enabled: true,
            transport: "browser_web_worker_685kib".into(),
            notes: "Zero-install in-browser Axon VM + Pod Bridge".into(),
        },
        ApplianceComponent {
            name: "mission_control_ui".into(),
            enabled: true,
            transport: format!("http://{validated_bind}:18420/mission_control.html"),
            notes: "Graphical Settings, World File Provenance & Agent Budget Dashboard".into(),
        },
    ];
    Ok(EdgeAppliancePlan {
        schema: EDGE_APPLIANCE_SCHEMA.into(),
        platform,
        bind_address: validated_bind,
        tailscale_only: true,
        zero_root_required: true,
        kvm_available: local_kvm,
        deploy_budget_s: 30,
        launcher_cmd: platform.recommended_launcher().into(),
        components,
    })
}

fn compute_bundle_merkle(files: &BTreeMap<String, String>) -> String {
    let mut h = Sha256::new();
    h.update(APPLIANCE_MANIFEST_SCHEMA.as_bytes());
    for (name, digest) in files {
        h.update(format!("|{name}:{digest}").as_bytes());
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

pub fn stage_portable_bundle(
    out_dir: &Path,
    plan: &EdgeAppliancePlan,
) -> Result<PortableBundleManifest, String> {
    validate_appliance_bind_address(&plan.bind_address)?;
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir bundle dir: {e}"))?;

    let mut files = BTreeMap::new();

    let plan_bytes = serde_json::to_vec_pretty(plan).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("appliance_plan.json"), &plan_bytes)
        .map_err(|e| format!("write appliance_plan.json: {e}"))?;
    files.insert("appliance_plan.json".into(), sha256_hex(&plan_bytes));

    let env_cfg = format!(
        "AXON_APPLIANCE_PLATFORM={}\nAXON_APPLIANCE_BIND={}\nAXON_TAILSCALE_ONLY=1\nAXON_ZERO_ROOT=1\nAXON_KVM_LOCAL={}\n",
        plan.platform.label(),
        plan.bind_address,
        if plan.kvm_available { 1 } else { 0 }
    );
    fs::write(out_dir.join("appliance.env"), env_cfg.as_bytes())
        .map_err(|e| format!("write appliance.env: {e}"))?;
    files.insert("appliance.env".into(), sha256_hex(env_cfg.as_bytes()));

    let launcher = format!(
        "#!/usr/bin/env bash\nset -euo pipefail\necho \"[axon-appliance] platform={} bind={} tailscale_only=true\"\n",
        plan.platform.label(),
        plan.bind_address
    );
    fs::write(out_dir.join("start-axon-appliance.sh"), launcher.as_bytes())
        .map_err(|e| format!("write start-axon-appliance.sh: {e}"))?;
    files.insert(
        "start-axon-appliance.sh".into(),
        sha256_hex(launcher.as_bytes()),
    );

    let merkle = compute_bundle_merkle(&files);
    let manifest = PortableBundleManifest {
        schema: APPLIANCE_MANIFEST_SCHEMA.into(),
        platform: plan.platform,
        bind_address: plan.bind_address.clone(),
        files,
        bundle_merkle_sha256: merkle,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
    let tmp = out_dir.join("manifest.json.tmp");
    fs::write(&tmp, &manifest_bytes).map_err(|e| format!("write manifest tmp: {e}"))?;
    fs::rename(&tmp, out_dir.join("manifest.json"))
        .map_err(|e| format!("rename manifest.json: {e}"))?;

    Ok(manifest)
}

pub fn verify_portable_bundle(bundle_dir: &Path) -> Result<PortableBundleManifest, String> {
    let raw = fs::read(bundle_dir.join("manifest.json"))
        .map_err(|e| format!("read manifest.json: {e}"))?;
    let manifest: PortableBundleManifest =
        serde_json::from_slice(&raw).map_err(|e| format!("parse manifest.json: {e}"))?;
    if manifest.schema != APPLIANCE_MANIFEST_SCHEMA {
        return Err("ApplianceVerifyDenied: schema mismatch".into());
    }
    validate_appliance_bind_address(&manifest.bind_address)?;
    for (rel, expected_sha) in &manifest.files {
        if rel.contains("..") || rel.starts_with('/') || rel.contains('\\') {
            return Err(format!("ApplianceVerifyDenied: unsafe path `{rel}`"));
        }
        let data = fs::read(bundle_dir.join(rel))
            .map_err(|e| format!("ApplianceVerifyDenied: missing `{rel}`: {e}"))?;
        if sha256_hex(&data) != *expected_sha {
            return Err(format!(
                "ApplianceVerifyDenied: SHA-256 mismatch for `{rel}`"
            ));
        }
    }
    if compute_bundle_merkle(&manifest.files) != manifest.bundle_merkle_sha256 {
        return Err("ApplianceVerifyDenied: bundle Merkle root mismatch".into());
    }
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_five_platforms_plan() {
        for raw in ["linux", "wsl2", "macos", "windows", "android_fold7"] {
            let p = TargetPlatform::parse(raw).unwrap();
            let plan = build_appliance_plan(p, "100.64.10.5", true).unwrap();
            assert_eq!(plan.schema, EDGE_APPLIANCE_SCHEMA);
            assert!(plan.zero_root_required);
            assert!(plan.tailscale_only);
            assert_eq!(plan.components.len(), 5);
            assert_eq!(plan.kvm_available, p.supports_local_kvm());
        }
    }

    #[test]
    fn test_bind_address_rejects_wildcard_and_public_ips() {
        assert!(validate_appliance_bind_address("0.0.0.0").is_err());
        assert!(validate_appliance_bind_address("::").is_err());
        assert!(validate_appliance_bind_address("8.8.8.8").is_err());
        assert!(validate_appliance_bind_address("192.168.1.50").is_err());
        assert!(validate_appliance_bind_address("100.63.255.255").is_err());
        assert!(validate_appliance_bind_address("100.128.0.1").is_err());
    }

    #[test]
    fn test_bind_address_accepts_loopback_and_tailscale_cgnat() {
        assert_eq!(validate_appliance_bind_address("127.0.0.1").unwrap(), "127.0.0.1");
        assert_eq!(validate_appliance_bind_address("::1").unwrap(), "::1");
        assert_eq!(validate_appliance_bind_address("100.64.0.1").unwrap(), "100.64.0.1");
        assert_eq!(validate_appliance_bind_address("100.100.42.7").unwrap(), "100.100.42.7");
        assert_eq!(validate_appliance_bind_address("100.127.255.254").unwrap(), "100.127.255.254");
    }

    #[test]
    fn test_stage_and_verify_portable_bundle_detects_tamper() {
        let dir = std::env::temp_dir().join(format!(
            "axon-appliance-test-{}-{}",
            std::process::id(),
            crate::axond::now_epoch_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        let plan = build_appliance_plan(TargetPlatform::Wsl2, "100.88.1.12", true).unwrap();
        let man = stage_portable_bundle(&dir, &plan).unwrap();
        let verified = verify_portable_bundle(&dir).unwrap();
        assert_eq!(man, verified);

        // Tampering with staged file must fail closed.
        fs::write(dir.join("appliance.env"), b"TAMPERED=1\n").unwrap();
        assert!(verify_portable_bundle(&dir).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
