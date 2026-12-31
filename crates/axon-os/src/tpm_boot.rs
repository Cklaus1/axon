//! Wave G1 (OS-ATTEST-1): Hardware TPM 2.0 PCR boot-measurement binding.
//! Strictly read-only host probing; software PCR bank for emulation / OS PCRs.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

pub const TPM_BOOT_QUOTE_SCHEMA: &str = "axon.os.tpm_boot_quote/1";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TpmHardwareStatus {
    pub hardware_tpm_present: bool,
    pub tpm_version: String,
    pub tpmrm_device: Option<String>,
    pub pcr_source: String,
    pub pcrs: BTreeMap<u8, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BootMeasurementInput {
    pub slot: String,
    pub generation: u64,
    pub kernel_sha256: String,
    pub rootfs_sha256: String,
    pub invariants_sha256: String,
    pub policy_tag: String,
}

impl BootMeasurementInput {
    /// Construct boot measurement inputs directly from an `AbBootState` snapshot.
    pub fn from_ab_state(
        ab: &crate::ab_boot::AbBootState,
        invariants_sha256: impl Into<String>,
        policy_tag: impl Into<String>,
    ) -> Self {
        let meta = match ab.active_slot {
            crate::ab_boot::BootSlot::A => &ab.slot_a,
            crate::ab_boot::BootSlot::B => &ab.slot_b,
        };
        Self {
            slot: ab.active_slot.label().to_uppercase(),
            generation: meta.generation,
            kernel_sha256: meta.kernel_sha256.clone(),
            rootfs_sha256: meta.rootfs_sha256.clone(),
            invariants_sha256: invariants_sha256.into(),
            policy_tag: policy_tag.into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TpmBootQuote {
    pub schema: String,
    pub hardware_tpm_present: bool,
    pub tpm_version: String,
    pub tpmrm_device: Option<String>,
    pub pcr_source: String,
    pub pcrs: BTreeMap<u8, String>,
    pub slot: String,
    pub generation: u64,
    pub kernel_sha256: String,
    pub rootfs_sha256: String,
    pub invariants_sha256: String,
    pub policy_tag: String,
    pub boot_binding_digest: String,
    pub nonce_hex: String,
    pub quote_hmac_sha256: String,
}

fn hex_lower(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn sha256_hex(data: &[u8]) -> String {
    hex_lower(&Sha256::digest(data))
}
fn normalize_pcr_hex(s: &str) -> Option<String> {
    let t = s.trim().to_lowercase();
    if t.len() == 64 && t.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(t)
    } else {
        None
    }
}

pub fn probe_tpm_sysfs(sysfs_tpm_dir: &Path, dev_tpmrm: &Path, indices: &[u8]) -> TpmHardwareStatus {
    let version = std::fs::read_to_string(sysfs_tpm_dir.join("tpm_version_major"))
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .map(|v| if v == 2 { "2.0".to_string() } else { format!("{v}.0") });
    let mut pcrs = BTreeMap::new();
    for &idx in indices {
        if let Ok(content) = std::fs::read_to_string(sysfs_tpm_dir.join("pcr-sha256").join(idx.to_string())) {
            if let Some(norm) = normalize_pcr_hex(&content) {
                pcrs.insert(idx, norm);
            }
        }
    }
    let present = version.is_some() && !pcrs.is_empty();
    TpmHardwareStatus {
        hardware_tpm_present: present,
        tpm_version: version.unwrap_or_else(|| "unknown".into()),
        tpmrm_device: if present && dev_tpmrm.exists() { Some(dev_tpmrm.display().to_string()) } else { None },
        pcr_source: if present { "hardware_sysfs".into() } else { "software_emulated".into() },
        pcrs,
    }
}

pub fn probe_host_tpm() -> TpmHardwareStatus {
    probe_tpm_sysfs(Path::new("/sys/class/tpm/tpm0"), Path::new("/dev/tpmrm0"), &[0, 1, 7, 8, 9, 15])
}

#[derive(Debug, Clone, Default)]
pub struct SoftwarePcrBank {
    pcrs: BTreeMap<u8, [u8; 32]>,
}
impl SoftwarePcrBank {
    pub fn new() -> Self { Self::default() }
    pub fn extend(&mut self, pcr_index: u8, measurement_bytes: &[u8]) {
        let old = *self.pcrs.get(&pcr_index).unwrap_or(&[0u8; 32]);
        let digest = Sha256::digest(measurement_bytes);
        let mut hasher = Sha256::new();
        hasher.update(old);
        hasher.update(digest);
        let new: [u8; 32] = hasher.finalize().into();
        self.pcrs.insert(pcr_index, new);
    }
    pub fn get_hex(&self, idx: u8) -> String {
        self.pcrs.get(&idx).map(|v| hex_lower(v)).unwrap_or_else(|| hex_lower(&[0u8; 32]))
    }
    pub fn to_hex_map(&self, indices: &[u8]) -> BTreeMap<u8, String> {
        indices.iter().map(|&i| (i, self.get_hex(i))).collect()
    }
}

fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        k[..32].copy_from_slice(&Sha256::digest(key));
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let ipad: Vec<u8> = k.iter().map(|b| b ^ 0x36).collect();
    let opad: Vec<u8> = k.iter().map(|b| b ^ 0x5c).collect();
    let mut inner = Sha256::new();
    inner.update(&ipad);
    inner.update(msg);
    let inner_hash = inner.finalize();
    let mut outer = Sha256::new();
    outer.update(&opad);
    outer.update(inner_hash);
    outer.finalize().into()
}

fn push_len_field(out: &mut String, val: &str) {
    out.push_str(&format!("{}:{}\n", val.len(), val));
}

fn canonical_binding(
    schema: &str,
    hw: bool,
    version: &str,
    device: &Option<String>,
    source: &str,
    pcrs: &BTreeMap<u8, String>,
    slot: &str,
    generation: u64,
    kernel: &str,
    rootfs: &str,
    invariants: &str,
    policy: &str,
    nonce: &str,
) -> String {
    let mut s = String::new();
    push_len_field(&mut s, schema);
    push_len_field(&mut s, if hw { "1" } else { "0" });
    push_len_field(&mut s, version);
    push_len_field(&mut s, device.as_deref().unwrap_or(""));
    push_len_field(&mut s, source);
    push_len_field(&mut s, slot);
    push_len_field(&mut s, &generation.to_string());
    push_len_field(&mut s, kernel);
    push_len_field(&mut s, rootfs);
    push_len_field(&mut s, invariants);
    push_len_field(&mut s, policy);
    push_len_field(&mut s, nonce);
    for (k, v) in pcrs {
        push_len_field(&mut s, &format!("{k}={v}"));
    }
    sha256_hex(s.as_bytes())
}

pub fn create_boot_quote(input: &BootMeasurementInput, nonce_hex: &str, signing_key: &[u8], hw_status: Option<&TpmHardwareStatus>) -> TpmBootQuote {
    let mut bank = SoftwarePcrBank::new();
    // OS PCRs: 8=slot, 9=kernel+rootfs, 15=invariants+policy
    bank.extend(8, format!("slot={}", input.slot).as_bytes());
    bank.extend(9, format!("kernel={}\nrootfs={}", input.kernel_sha256, input.rootfs_sha256).as_bytes());
    bank.extend(15, format!("invariants={}\npolicy={}\ngeneration={}", input.invariants_sha256, input.policy_tag, input.generation).as_bytes());
    let (hw_present, version, device, source, pcrs) = match hw_status {
        Some(hw) if hw.hardware_tpm_present => {
            let mut m = hw.pcrs.clone();
            // Overlay OS PCRs 8/9/15, preserve firmware 0/1/7
            for idx in [8u8, 9, 15] { m.insert(idx, bank.get_hex(idx)); }
            (true, hw.tpm_version.clone(), hw.tpmrm_device.clone(), "hardware_sysfs".to_string(), m)
        }
        _ => (false, "software".to_string(), None, "software_emulated".to_string(), bank.to_hex_map(&[0, 1, 7, 8, 9, 15])),
    };
    let digest = canonical_binding(TPM_BOOT_QUOTE_SCHEMA, hw_present, &version, &device, &source, &pcrs, &input.slot, input.generation, &input.kernel_sha256, &input.rootfs_sha256, &input.invariants_sha256, &input.policy_tag, nonce_hex);
    let hmac = hex_lower(&hmac_sha256(signing_key, digest.as_bytes()));
    TpmBootQuote {
        schema: TPM_BOOT_QUOTE_SCHEMA.into(), hardware_tpm_present: hw_present, tpm_version: version,
        tpmrm_device: device, pcr_source: source, pcrs, slot: input.slot.clone(), generation: input.generation,
        kernel_sha256: input.kernel_sha256.clone(), rootfs_sha256: input.rootfs_sha256.clone(),
        invariants_sha256: input.invariants_sha256.clone(), policy_tag: input.policy_tag.clone(),
        boot_binding_digest: digest, nonce_hex: nonce_hex.to_string(), quote_hmac_sha256: hmac,
    }
}

pub fn verify_boot_quote(quote: &TpmBootQuote, expected_nonce_hex: &str, signing_key: &[u8]) -> Result<(), String> {
    if quote.schema != TPM_BOOT_QUOTE_SCHEMA { return Err("schema mismatch".into()); }
    if quote.nonce_hex != expected_nonce_hex { return Err("nonce mismatch".into()); }
    let recomputed = canonical_binding(&quote.schema, quote.hardware_tpm_present, &quote.tpm_version, &quote.tpmrm_device, &quote.pcr_source, &quote.pcrs, &quote.slot, quote.generation, &quote.kernel_sha256, &quote.rootfs_sha256, &quote.invariants_sha256, &quote.policy_tag, &quote.nonce_hex);
    if recomputed != quote.boot_binding_digest { return Err("boot_binding_digest mismatch".into()); }
    let expected = hex_lower(&hmac_sha256(signing_key, quote.boot_binding_digest.as_bytes()));
    // Constant-time compare
    let (a, b) = (expected.as_bytes(), quote.quote_hmac_sha256.as_bytes());
    if a.len() != b.len() { return Err("quote_hmac_sha256 mismatch".into()); }
    let mut diff = 0u8;
    for i in 0..a.len() { diff |= a[i] ^ b[i]; }
    if diff != 0 { return Err("quote_hmac_sha256 mismatch".into()); }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    fn sample_input() -> BootMeasurementInput {
        BootMeasurementInput { slot: "A".into(), generation: 42, kernel_sha256: "aa".repeat(32), rootfs_sha256: "bb".repeat(32), invariants_sha256: "cc".repeat(32), policy_tag: "prod".into() }
    }
    #[test]
    fn test_probe_synthetic_sysfs_tpm2() {
        let dir = std::env::temp_dir().join(format!("tpm_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("pcr-sha256")).unwrap();
        fs::write(dir.join("tpm_version_major"), "2\n").unwrap();
        fs::write(dir.join("pcr-sha256/0"), format!("{}\n", "AB".repeat(32))).unwrap();
        fs::write(dir.join("pcr-sha256/7"), "cd".repeat(32)).unwrap();
        let st = probe_tpm_sysfs(&dir, &dir.join("nonexistent"), &[0, 7, 9]);
        assert!(st.hardware_tpm_present);
        assert_eq!(st.tpm_version, "2.0");
        assert_eq!(st.pcr_source, "hardware_sysfs");
        assert_eq!(st.pcrs.get(&0).unwrap(), &"ab".repeat(32));
        assert_eq!(st.pcrs.get(&7).unwrap(), &"cd".repeat(32));
        assert!(!st.pcrs.contains_key(&9));
        let _ = fs::remove_dir_all(&dir);
    }
    #[test]
    fn test_probe_missing_sysfs_falls_back() {
        let st = probe_tpm_sysfs(Path::new("/nonexistent/tpm0"), Path::new("/dev/tpmrm0"), &[0, 1, 7]);
        assert!(!st.hardware_tpm_present);
        assert_eq!(st.pcr_source, "software_emulated");
        assert!(st.pcrs.is_empty());
    }
    #[test]
    fn test_probe_host_tpm_readonly() {
        let st = probe_host_tpm(); // must not panic / write
        assert!(st.pcr_source == "hardware_sysfs" || st.pcr_source == "software_emulated");
        for v in st.pcrs.values() { assert_eq!(v.len(), 64); }
    }
    #[test]
    fn test_software_pcr_extend_deterministic() {
        let mut a = SoftwarePcrBank::new();
        let mut b = SoftwarePcrBank::new();
        a.extend(9, b"kernel"); b.extend(9, b"kernel");
        assert_eq!(a.get_hex(9), b.get_hex(9));
        assert_ne!(a.get_hex(9), hex_lower(&[0u8; 32]));
        let before = a.get_hex(9);
        a.extend(9, b"rootfs");
        assert_ne!(a.get_hex(9), before);
        assert_eq!(a.get_hex(0), hex_lower(&[0u8; 32]));
    }
    #[test]
    fn test_boot_quote_bind_and_verify_roundtrip() {
        let q = create_boot_quote(&sample_input(), "deadbeef", b"key1", None);
        assert_eq!(q.schema, TPM_BOOT_QUOTE_SCHEMA);
        assert_eq!(q.pcr_source, "software_emulated");
        assert!(verify_boot_quote(&q, "deadbeef", b"key1").is_ok());
        // Hardware overlay preserves firmware PCRs
        let hw = TpmHardwareStatus { hardware_tpm_present: true, tpm_version: "2.0".into(), tpmrm_device: Some("/dev/tpmrm0".into()), pcr_source: "hardware_sysfs".into(), pcrs: [(0, "11".repeat(32)), (1, "22".repeat(32)), (7, "33".repeat(32))].into_iter().collect() };
        let q2 = create_boot_quote(&sample_input(), "00", b"k", Some(&hw));
        assert_eq!(q2.pcrs.get(&0).unwrap(), &"11".repeat(32));
        assert_eq!(q2.pcrs.get(&7).unwrap(), &"33".repeat(32));
        assert!(verify_boot_quote(&q2, "00", b"k").is_ok());
    }
    #[test]
    fn test_boot_quote_rejects_pcr_kernel_nonce_and_key_tamper() {
        let mut q = create_boot_quote(&sample_input(), "nonce1", b"key1", None);
        assert!(verify_boot_quote(&q, "nonce1", b"wrong").is_err());
        assert!(verify_boot_quote(&q, "other", b"key1").is_err());
        q.kernel_sha256 = "ff".repeat(32);
        assert!(verify_boot_quote(&q, "nonce1", b"key1").is_err());
        let mut q2 = create_boot_quote(&sample_input(), "nonce1", b"key1", None);
        q2.pcrs.insert(9, "00".repeat(32));
        assert!(verify_boot_quote(&q2, "nonce1", b"key1").is_err());
        let mut q3 = create_boot_quote(&sample_input(), "nonce1", b"key1", None);
        q3.schema = "bad".into();
        assert!(verify_boot_quote(&q3, "nonce1", b"key1").is_err());
    }

    #[test]
    fn test_hmac_key_exceeding_64_bytes_and_ab_state_binding() {
        let long_key = vec![0x5au8; 100];
        let ab = crate::ab_boot::AbBootState {
            active_slot: crate::ab_boot::BootSlot::B,
            pending_slot: None,
            slot_a: crate::ab_boot::SlotMetadata {
                slot: crate::ab_boot::BootSlot::A,
                generation: 1,
                rootfs_sha256: "11".repeat(32),
                kernel_sha256: "22".repeat(32),
                healthy: true,
                tries_remaining: 0,
            },
            slot_b: crate::ab_boot::SlotMetadata {
                slot: crate::ab_boot::BootSlot::B,
                generation: 7,
                rootfs_sha256: "33".repeat(32),
                kernel_sha256: "44".repeat(32),
                healthy: true,
                tries_remaining: 0,
            },
            rollback_count: 0,
        };
        let input = BootMeasurementInput::from_ab_state(&ab, "55".repeat(32), "axon-os-uefi");
        assert_eq!(input.slot, "B");
        assert_eq!(input.generation, 7);
        let q = create_boot_quote(&input, "cafebabe", &long_key, None);
        assert!(verify_boot_quote(&q, "cafebabe", &long_key).is_ok());
        assert!(verify_boot_quote(&q, "cafebabe", b"short_wrong_key").is_err());
    }
}
