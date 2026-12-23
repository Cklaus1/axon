//! Wave F5 (`OS-SENSOR` & `OS-ATTEST`) — Hardware-LED Multimodal Sensor Attenuation Gate
//! and Keyed Provenance Manifest Signing.
//!
//! - `OS-SENSOR-1 & 2`: Enforces hardware-indicator gating (`hw_led_active == true`) and
//!   selective attenuation (`granted >= requested`, never allowing Raw when only Attenuated
//!   is granted) plus fail-closed redaction of privacy-zone windows (`1password`, `bitwarden`, etc.).
//! - `OS-ATTEST-2`: Produces and verifies HMAC-SHA256 provenance manifests binding
//!   `(artifact_sha256, compiler_id, verified_contracts)` to catch binary tampering.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const PROVENANCE_SCHEMA: &str = "axon.os.provenance/1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SensorAccessLevel {
    None = 0,
    Attenuated = 1,
    Raw = 2,
}

impl SensorAccessLevel {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "none" => Some(Self::None),
            "attenuated" => Some(Self::Attenuated),
            "raw" => Some(Self::Raw),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreenWindow {
    pub app_id: String,
    pub title: String,
    pub semantic_text: String,
    pub redacted: bool,
}

#[derive(Default)]
pub struct SensorBus {
    hw_led_active: bool,
    grants: HashMap<String, SensorAccessLevel>,
}

impl SensorBus {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_hw_led(&mut self, active: bool) {
        self.hw_led_active = active;
    }

    pub fn hw_led_active(&self) -> bool {
        self.hw_led_active
    }

    pub fn grant(&mut self, sensor: &str, level: SensorAccessLevel) {
        self.grants.insert(sensor.to_string(), level);
    }

    /// Enforce `OS-SENSOR-1 & 2` (matches `spec/os/invariants.ax::sensor_attenuation_admit`).
    pub fn admit(&self, sensor: &str, requested: SensorAccessLevel) -> Result<bool, String> {
        if requested == SensorAccessLevel::None {
            return Ok(true);
        }
        if !self.hw_led_active {
            return Err("SensorDenied: hardware indicator LED is inactive".into());
        }
        let granted = self
            .grants
            .get(sensor)
            .copied()
            .unwrap_or(SensorAccessLevel::None);
        if granted >= requested {
            Ok(true)
        } else {
            Err(format!(
                "SensorDenied: sensor `{sensor}` granted {:?}, requested {:?}",
                granted, requested
            ))
        }
    }

    /// Attenuate semantic screen tree by redacting privacy-zone windows fail-closed.
    pub fn attenuate_screen_windows(windows: &[ScreenWindow]) -> Vec<ScreenWindow> {
        windows
            .iter()
            .map(|w| {
                if crate::desktop_rsi::is_excluded_privacy_app(&w.app_id)
                    || crate::desktop_rsi::is_excluded_privacy_app(&w.title)
                {
                    ScreenWindow {
                        app_id: w.app_id.clone(),
                        title: "[REDACTED_PRIVACY_ZONE]".into(),
                        semantic_text: "[REDACTED]".into(),
                        redacted: true,
                    }
                } else {
                    ScreenWindow {
                        app_id: w.app_id.clone(),
                        title: w.title.clone(),
                        semantic_text: crate::shell::scrub_secrets(&w.semantic_text),
                        redacted: false,
                    }
                }
            })
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenanceManifest {
    pub schema: String,
    pub artifact_path: String,
    pub artifact_sha256: String,
    pub artifact_bytes: u64,
    pub compiler_id: String,
    pub verified_contracts: usize,
    pub hmac_sha256: String,
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let d = Sha256::digest(data);
    let mut out = [0u8; 32];
    out.copy_from_slice(&d);
    out
}

fn hex_of(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Standard RFC 2104 HMAC-SHA256 with zero extra crate dependencies.
fn hmac_sha256_hex(key: &[u8], msg: &[u8]) -> String {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let kh = sha256_bytes(key);
        k_block[..32].copy_from_slice(&kh);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    hex_of(&outer.finalize())
}

fn canonical_signing_payload(
    artifact_sha256: &str,
    artifact_bytes: u64,
    compiler_id: &str,
    verified_contracts: usize,
) -> String {
    format!("{PROVENANCE_SCHEMA}|{artifact_sha256}|{artifact_bytes}|{compiler_id}|{verified_contracts}")
}

/// Produce a signed `ProvenanceManifest` for a built binary, model, or adapter (`OS-ATTEST-2`).
pub fn sign_artifact_provenance(
    artifact_path: &Path,
    compiler_id: &str,
    verified_contracts: usize,
    key_bytes: &[u8],
) -> Result<ProvenanceManifest, String> {
    let bytes = fs::read(artifact_path)
        .map_err(|e| format!("attest read `{}`: {e}", artifact_path.display()))?;
    let artifact_sha256 = hex_of(&sha256_bytes(&bytes));
    let artifact_bytes = bytes.len() as u64;
    let payload = canonical_signing_payload(
        &artifact_sha256,
        artifact_bytes,
        compiler_id,
        verified_contracts,
    );
    let hmac_sha256 = hmac_sha256_hex(key_bytes, payload.as_bytes());
    Ok(ProvenanceManifest {
        schema: PROVENANCE_SCHEMA.into(),
        artifact_path: artifact_path.to_string_lossy().into_owned(),
        artifact_sha256,
        artifact_bytes,
        compiler_id: compiler_id.to_string(),
        verified_contracts,
        hmac_sha256,
    })
}

/// Verify a `ProvenanceManifest` signature (constant-time byte comparison).
pub fn verify_artifact_provenance(manifest: &ProvenanceManifest, key_bytes: &[u8]) -> bool {
    if manifest.schema != PROVENANCE_SCHEMA {
        return false;
    }
    let payload = canonical_signing_payload(
        &manifest.artifact_sha256,
        manifest.artifact_bytes,
        &manifest.compiler_id,
        manifest.verified_contracts,
    );
    let expected = hmac_sha256_hex(key_bytes, payload.as_bytes());
    let a = expected.as_bytes();
    let b = manifest.hmac_sha256.as_bytes();
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..a.len() {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wave_f5_sensor_attenuation_and_attest_manifest() {
        let mut bus = SensorBus::new();
        bus.grant("mic", SensorAccessLevel::Attenuated);
        // LED off -> DENIED even with grant
        assert!(bus.admit("mic", SensorAccessLevel::Attenuated).is_err());

        // LED on -> Attenuated allowed, Raw DENIED
        bus.set_hw_led(true);
        assert_eq!(bus.admit("mic", SensorAccessLevel::Attenuated).unwrap(), true);
        assert!(bus.admit("mic", SensorAccessLevel::Raw).is_err());

        // Screen window privacy redaction
        let wins = vec![
            ScreenWindow {
                app_id: "1password".into(),
                title: "Vault".into(),
                semantic_text: "master-pw".into(),
                redacted: false,
            },
            ScreenWindow {
                app_id: "kitty".into(),
                title: "axon-sh".into(),
                semantic_text: "cargo test".into(),
                redacted: false,
            },
        ];
        let att = SensorBus::attenuate_screen_windows(&wins);
        assert!(att[0].redacted && !att[0].semantic_text.contains("master-pw"));
        assert!(!att[1].redacted && att[1].semantic_text == "cargo test");

        // Signed provenance manifest + tamper rejection
        let tmp = std::env::temp_dir().join(format!("axon_attest_f5_{}.bin", std::process::id()));
        fs::write(&tmp, b"ELF64_VERIFIED_BYTES").unwrap();
        let key = b"axon-os-test-attest-key-32-bytes";
        let mut man = sign_artifact_provenance(&tmp, "axon-metal-v1", 7, key).unwrap();
        assert!(verify_artifact_provenance(&man, key));
        assert!(!verify_artifact_provenance(&man, b"wrong-key"));
        man.verified_contracts = 99;
        assert!(!verify_artifact_provenance(&man, key));
        let _ = fs::remove_file(&tmp);
    }
}
