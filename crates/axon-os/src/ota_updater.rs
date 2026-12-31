//! Real `ring`-based Ed25519-signed OTA release manifests and an atomic
//! Slot-A / Slot-B staging updater with automatic rollback on boot failure.

use std::fs;
use std::path::{Path, PathBuf};

use ring::signature::{Ed25519KeyPair, KeyPair, UnparsedPublicKey, ED25519};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

fn canonical_json(v: &impl Serialize) -> Result<Vec<u8>, String> {
    serde_json::to_vec(v).map_err(|e| format!("ser: {e}"))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{:02x}", b)).collect()
}

fn hex_to_bytes(hex: &str) -> Result<Vec<u8>, String> {
    if hex.len() % 2 != 0 {
        return Err("hex length".into());
    }
    (0..hex.len() / 2)
        .map(|i| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).map_err(|e| format!("hex: {e}")))
        .collect()
}

/// The on-wire OTA release manifest.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct OtaManifest {
    pub schema: String,
    pub version: String,
    pub channel: String,
    pub artifact_name: String,
    pub artifact_sha256: String,
    pub artifact_size_bytes: u64,
    pub min_rollback_seq: u64,
}

/// A signed manifest: canonical JSON bytes + Ed25519 signature.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct SignedOtaManifest {
    pub manifest: OtaManifest,
    pub signature_hex: String,
    pub signer_pubkey_hex: String,
}

/// Persisted slot state for atomic A/B update + rollback.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct OtaSlotState {
    pub active_slot: String,
    pub staged_slot: Option<String>,
    pub active_version: String,
    pub staged_version: Option<String>,
    pub rollback_seq: u64,
    pub boot_attempts_remaining: u8,
}

impl Default for OtaSlotState {
    fn default() -> Self {
        Self {
            active_slot: "A".to_string(),
            staged_slot: None,
            active_version: "0.0.0".to_string(),
            staged_version: None,
            rollback_seq: 0,
            boot_attempts_remaining: 3,
        }
    }
}

fn opposite_slot(slot: &str) -> &str {
    if slot == "A" { "B" } else { "A" }
}

pub fn generate_ed25519_keypair_pkcs8() -> Result<(Vec<u8>, String), String> {
    let doc = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new())
        .map_err(|e| format!("keygen: {e:?}"))?;
    let kp = Ed25519KeyPair::from_pkcs8(doc.as_ref())
        .map_err(|e| format!("parse generated pkcs8: {e:?}"))?;
    Ok((doc.as_ref().to_vec(), hex(kp.public_key().as_ref())))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{:02x}", x)).collect()
}

pub fn sign_manifest(manifest: &OtaManifest, pkcs8: &[u8]) -> Result<SignedOtaManifest, String> {
    let kp = Ed25519KeyPair::from_pkcs8(pkcs8).map_err(|e| format!("load key: {e:?}"))?;
    let msg = canonical_json(manifest)?;
    let sig = kp.sign(&msg);
    Ok(SignedOtaManifest {
        manifest: manifest.clone(),
        signature_hex: hex(sig.as_ref()),
        signer_pubkey_hex: hex(kp.public_key().as_ref()),
    })
}

pub fn verify_signed_manifest(signed: &SignedOtaManifest, trusted_pubkey_hex: &str) -> Result<(), String> {
    if signed.signer_pubkey_hex != trusted_pubkey_hex {
        return Err("signer pubkey does not match trusted pubkey".to_string());
    }
    let sig = hex_to_bytes(&signed.signature_hex)?;
    let pk = hex_to_bytes(trusted_pubkey_hex)?;
    let msg = canonical_json(&signed.manifest)?;
    UnparsedPublicKey::new(&ED25519, &pk)
        .verify(&msg, &sig)
        .map_err(|e| format!("signature verify: {e:?}"))
}

pub fn stage_verified_ota(
    signed: &SignedOtaManifest,
    trusted_pubkey_hex: &str,
    artifact_bytes: &[u8],
    ota_dir: &Path,
    slot_state: &mut OtaSlotState,
) -> Result<PathBuf, String> {
    verify_signed_manifest(signed, trusted_pubkey_hex)?;

    let m = &signed.manifest;
    let digest = sha256_hex(artifact_bytes);
    if digest != m.artifact_sha256 {
        return Err("artifact sha256 mismatch".to_string());
    }
    if (artifact_bytes.len() as u64) != m.artifact_size_bytes {
        return Err("artifact size mismatch".to_string());
    }
    if m.min_rollback_seq < slot_state.rollback_seq {
        return Err("OTA downgrade rejected: min_rollback_seq < current rollback_seq".to_string());
    }

    let target_slot = opposite_slot(&slot_state.active_slot);
    fs::create_dir_all(ota_dir).map_err(|e| format!("mkdir ota: {e}"))?;
    let staged_path = ota_dir.join(format!("{}.{}", m.artifact_name, target_slot.to_lowercase()));
    let tmp = staged_path.with_extension("tmp");
    fs::write(&tmp, artifact_bytes).map_err(|e| format!("write artifact: {e}"))?;
    fs::rename(&tmp, &staged_path).map_err(|e| format!("rename artifact: {e}"))?;

    slot_state.staged_slot = Some(target_slot.to_string());
    slot_state.staged_version = Some(m.version.clone());
    slot_state.boot_attempts_remaining = 3;
    slot_state.rollback_seq = slot_state.rollback_seq.max(m.min_rollback_seq);
    persist_slot_state(ota_dir, slot_state)?;
    Ok(staged_path)
}

pub fn persist_slot_state(ota_dir: &Path, state: &OtaSlotState) -> Result<(), String> {
    let p = ota_dir.join("slot_state.json");
    let bytes = serde_json::to_vec(state).map_err(|e| format!("ser: {e}"))?;
    fs::write(&p, bytes).map_err(|e| format!("write slot_state: {e}"))
}

/// Confirm a successful boot or roll back after `boot_attempts_remaining`
/// reaches zero. Returns the active slot after the transition.
pub fn confirm_boot_or_rollback(slot_state: &mut OtaSlotState, health_ok: bool) -> String {
    if health_ok {
        if let Some(staged) = slot_state.staged_slot.clone() {
            slot_state.active_slot = staged.clone();
            if let Some(v) = slot_state.staged_version.clone() {
                slot_state.active_version = v;
            }
            slot_state.staged_slot = None;
            slot_state.staged_version = None;
            slot_state.boot_attempts_remaining = 3;
        }
        return slot_state.active_slot.clone();
    }
    slot_state.boot_attempts_remaining = slot_state.boot_attempts_remaining.saturating_sub(1);
    if slot_state.boot_attempts_remaining == 0 {
        // Automatic rollback: abort staged slot and keep previous verified active_slot.
        slot_state.staged_slot = None;
        slot_state.staged_version = None;
        slot_state.boot_attempts_remaining = 3;
    }
    slot_state.active_slot.clone()
}

/// Minimal HTTP/1.1 GET client strictly for loopback / local OTA artifact servers.
pub fn fetch_ota_http(host_port: &str, path: &str) -> Result<Vec<u8>, String> {
    use std::io::{Read, Write};
    let mut stream = std::net::TcpStream::connect(host_port)
        .map_err(|e| format!("ota connect {host_port}: {e}"))?;
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
    let req = format!("GET {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).map_err(|e| format!("ota write: {e}"))?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).map_err(|e| format!("ota read: {e}"))?;
    let sep = raw.windows(4).position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "ota http: missing header terminator".to_string())?;
    let head = String::from_utf8_lossy(&raw[..sep]);
    if !head.starts_with("HTTP/1.1 200") && !head.starts_with("HTTP/1.0 200") {
        return Err(format!("ota http non-200: {}", head.lines().next().unwrap_or("")));
    }
    Ok(raw[sep + 4..].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_manifest() -> OtaManifest {
        let body = b"real-ota-artifact-bytes-0123456789";
        OtaManifest {
            schema: "axon.os.ota_manifest/1".to_string(),
            version: "1.2.0".to_string(),
            channel: "stable".to_string(),
            artifact_name: "fw.bin".to_string(),
            artifact_sha256: sha256_hex(body),
            artifact_size_bytes: body.len() as u64,
            min_rollback_seq: 5,
        }
    }

    #[test]
    fn sign_verify_and_stage_slot_b_rollback_then_promote() {
        let (pkcs8, pubkey_hex) = generate_ed25519_keypair_pkcs8().unwrap();
        let m = test_manifest();
        let signed = sign_manifest(&m, &pkcs8).unwrap();
        verify_signed_manifest(&signed, &pubkey_hex).unwrap();

        let ota = std::env::temp_dir().join(format!("axon_ota_test_{}", std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).unwrap().as_millis()));
        let body = b"real-ota-artifact-bytes-0123456789".to_vec();
        let mut st = OtaSlotState::default();
        let path = stage_verified_ota(&signed, &pubkey_hex, &body, &ota, &mut st).unwrap();
        assert!(path.exists());
        assert_eq!(st.staged_slot.as_deref(), Some("B"));
        assert_eq!(st.boot_attempts_remaining, 3);

        // 3 failed boots -> auto rollback to Slot A
        for _ in 0..3 {
            assert_eq!(confirm_boot_or_rollback(&mut st, false), "A");
        }
        assert_eq!(st.active_slot, "A");
        assert!(st.staged_slot.is_none());

        // re-stage and confirm good boot -> promote to Slot B
        let path2 = stage_verified_ota(&signed, &pubkey_hex, &body, &ota, &mut st).unwrap();
        assert!(path2.exists());
        let promoted = confirm_boot_or_rollback(&mut st, true);
        assert_eq!(promoted, "B");
        let _ = fs::remove_dir_all(&ota);
    }

    #[test]
    fn live_loopback_http_ota_fetch_verify_and_stage() {
        use std::io::{Read, Write};
        let (pkcs8, pubkey_hex) = generate_ed25519_keypair_pkcs8().unwrap();
        let body = b"real-ota-artifact-bytes-0123456789".to_vec();
        let m = test_manifest();
        let signed = sign_manifest(&m, &pkcs8).unwrap();
        let manifest_json = serde_json::to_vec(&signed).unwrap();

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let body_srv = body.clone();
        let srv = std::thread::spawn(move || {
            for _ in 0..2 {
                if let Ok((mut s, _)) = listener.accept() {
                    let mut buf = [0u8; 512];
                    let n = s.read(&mut buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let payload = if req.contains("GET /manifest.json") {
                        &manifest_json
                    } else {
                        &body_srv
                    };
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        payload.len()
                    );
                    let _ = s.write_all(hdr.as_bytes());
                    let _ = s.write_all(payload);
                }
            }
        });

        let fetched_manifest: SignedOtaManifest =
            serde_json::from_slice(&fetch_ota_http(&addr.to_string(), "/manifest.json").unwrap()).unwrap();
        let fetched_body = fetch_ota_http(&addr.to_string(), "/fw.bin").unwrap();
        let _ = srv.join();

        let ota = std::env::temp_dir().join(format!("axon_ota_http_{}", std::process::id()));
        let mut st = OtaSlotState::default();
        let staged = stage_verified_ota(&fetched_manifest, &pubkey_hex, &fetched_body, &ota, &mut st).unwrap();
        assert!(staged.exists());
        assert_eq!(st.staged_slot.as_deref(), Some("B"));
        let _ = fs::remove_dir_all(&ota);
    }

    #[test]
    fn tampered_signature_and_downgrade_fail_closed() {
        let (pkcs8, pubkey_hex) = generate_ed25519_keypair_pkcs8().unwrap();
        let m = test_manifest();
        let mut signed = sign_manifest(&m, &pkcs8).unwrap();
        let tampered = signed.signature_hex.clone();
        let mut b = hex_to_bytes(&tampered).unwrap();
        b[0] ^= 0x01;
        signed.signature_hex = hex(&b);
        assert!(verify_signed_manifest(&signed, &pubkey_hex).is_err());

        // anti-rollback downgrade
        let ota = std::env::temp_dir().join(format!("axon_ota_down_{}", std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).unwrap().as_millis()));
        let mut m2 = m.clone();
        m2.min_rollback_seq = 1;
        let signed2 = sign_manifest(&m2, &pkcs8).unwrap();
        let mut st = OtaSlotState::default();
        st.rollback_seq = 50;
        let body = b"real-ota-artifact-bytes-0123456789".to_vec();
        assert!(stage_verified_ota(&signed2, &pubkey_hex, &body, &ota, &mut st).is_err());

        // tampered artifact byte
        let tampered_body = b"real-ota-artifact-bytes-012345678X".to_vec();
        assert!(stage_verified_ota(&signed, &pubkey_hex, &tampered_body, &ota, &mut st).is_err());
        let _ = fs::remove_dir_all(&ota);
    }
}