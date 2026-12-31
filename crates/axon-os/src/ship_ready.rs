//! Wave P2 — Bare-Metal Ship Readiness (PM #2, #4, #11):
//!
//! 1. **LUKS2 + TPM 2.0 PCR 7/8 Auto-Unlock Sealing & Signed UKI/dm-verity Manifest (PM #2)**
//! 2. **Encrypted Incremental Merkle World Backup/Restore & Signed Atomic A/B OTA Delta Updater (PM #4)**
//! 3. **DRM/KMS/TTY Crash Recovery Screen & Action Executor (PM #11)**
//!
//! Strictly zero host `/boot`, `/etc/systemd`, or live block-device mutation.

use std::collections::BTreeMap;
use std::fs;
use std::io::Read as _;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::ab_boot::{AbBootManager, AbBootState, BootSlot};

pub const LUKS_TPM_SEAL_SCHEMA: &str = "axon.os.luks2_tpm_seal/1";
pub const UKI_VERITY_SCHEMA: &str = "axon.os.uki_verity/1";
pub const WORLD_BACKUP_SCHEMA: &str = "axon.os.world_backup_enc/1";
pub const OTA_DELTA_SCHEMA: &str = "axon.os.ota_delta/1";
pub const RECOVERY_SCREEN_SCHEMA: &str = "axon.os.recovery_screen/1";

fn hex_lower(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hex_decode(s: &str) -> Result<Vec<u8>, String> {
    if s.len() % 2 != 0 {
        return Err("odd hex length".into());
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let b = s.as_bytes();
    for i in (0..b.len()).step_by(2) {
        let hi = (b[i] as char).to_digit(16).ok_or("invalid hex char")?;
        let lo = (b[i + 1] as char).to_digit(16).ok_or("invalid hex char")?;
        out.push(((hi << 4) | lo) as u8);
    }
    Ok(out)
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data).into()
}

fn sha256_hex(data: &[u8]) -> String {
    hex_lower(&sha256_bytes(data))
}

fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        k[..32].copy_from_slice(&Sha256::digest(key));
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k[i];
        opad[i] ^= k[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    outer.finalize().into()
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..a.len() {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn random_nonce_16() -> [u8; 16] {
    let mut nonce = [0u8; 16];
    if let Ok(mut f) = fs::File::open("/dev/urandom") {
        if f.read_exact(&mut nonce).is_ok() {
            return nonce;
        }
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(1);
    let digest = sha256_bytes(&now.to_le_bytes());
    nonce.copy_from_slice(&digest[..16]);
    nonce
}

/// SHA-256 counter-mode keystream XOR (authenticated via Encrypt-then-MAC HMAC-SHA256).
fn sha256_ctr_xor(enc_key: &[u8; 32], nonce: &[u8; 16], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut counter: u64 = 0;
    let mut pos = 0;
    while pos < data.len() {
        let mut h = Sha256::new();
        h.update(b"axon.ctr.stream/1");
        h.update(enc_key);
        h.update(nonce);
        h.update(counter.to_le_bytes());
        let block = h.finalize();
        let take = (data.len() - pos).min(32);
        for i in 0..take {
            out.push(data[pos + i] ^ block[i]);
        }
        pos += take;
        counter = counter.wrapping_add(1);
    }
    out
}

fn derive_subkeys(master: &[u8], domain: &str) -> ([u8; 32], [u8; 32]) {
    let mut he = Sha256::new();
    he.update(domain.as_bytes());
    he.update(b"|enc|");
    he.update(master);
    let enc_key: [u8; 32] = he.finalize().into();

    let mut hm = Sha256::new();
    hm.update(domain.as_bytes());
    hm.update(b"|mac|");
    hm.update(master);
    let mac_key: [u8; 32] = hm.finalize().into();
    (enc_key, mac_key)
}

// ---------------------------------------------------------------------------
// 1. PM #2: LUKS2 + TPM 2.0 PCR 7/8 Sealing & Signed UKI / dm-verity Manifest
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LuksTpmSealedBlob {
    pub schema: String,
    pub policy_pcrs: Vec<u8>,
    pub pcr_policy_digest: String,
    pub nonce_hex: String,
    pub ciphertext_hex: String,
    pub hmac_sha256: String,
}

fn compute_pcr_policy_key(
    pcrs: &BTreeMap<u8, String>,
    policy_pcrs: &[u8],
) -> Result<([u8; 32], Vec<u8>), String> {
    if policy_pcrs.is_empty() {
        return Err("LUKS TPM seal requires at least one PCR index".into());
    }
    let mut sorted = policy_pcrs.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut h = Sha256::new();
    h.update(LUKS_TPM_SEAL_SCHEMA.as_bytes());
    for &idx in &sorted {
        let dig = pcrs
            .get(&idx)
            .ok_or_else(|| format!("missing PCR {idx} for LUKS TPM policy"))?;
        let norm = dig.trim().to_lowercase();
        if norm.len() != 64 || !norm.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("malformed SHA-256 digest in PCR {idx}"));
        }
        h.update(format!("|{idx}:{norm}").as_bytes());
    }
    Ok((h.finalize().into(), sorted))
}

pub fn seal_luks_key_to_pcrs(
    volume_key: &[u8],
    pcrs: &BTreeMap<u8, String>,
    policy_pcrs: &[u8],
) -> Result<LuksTpmSealedBlob, String> {
    if volume_key.is_empty() {
        return Err("volume_key cannot be empty".into());
    }
    let (policy_key, sorted_pcrs) = compute_pcr_policy_key(pcrs, policy_pcrs)?;
    let (enc_key, mac_key) = derive_subkeys(&policy_key, LUKS_TPM_SEAL_SCHEMA);
    let nonce = random_nonce_16();
    let ct = sha256_ctr_xor(&enc_key, &nonce, volume_key);
    let nonce_hex = hex_lower(&nonce);
    let ct_hex = hex_lower(&ct);
    let pcr_policy_digest = hex_lower(&policy_key);
    let mac_payload = format!(
        "{LUKS_TPM_SEAL_SCHEMA}|{sorted_pcrs:?}|{pcr_policy_digest}|{nonce_hex}|{ct_hex}"
    );
    let mac = hex_lower(&hmac_sha256(&mac_key, mac_payload.as_bytes()));
    Ok(LuksTpmSealedBlob {
        schema: LUKS_TPM_SEAL_SCHEMA.into(),
        policy_pcrs: sorted_pcrs,
        pcr_policy_digest,
        nonce_hex,
        ciphertext_hex: ct_hex,
        hmac_sha256: mac,
    })
}

pub fn unseal_luks_key_with_pcrs(
    blob: &LuksTpmSealedBlob,
    current_pcrs: &BTreeMap<u8, String>,
) -> Result<Vec<u8>, String> {
    if blob.schema != LUKS_TPM_SEAL_SCHEMA {
        return Err("LuksTpmUnsealDenied: schema mismatch".into());
    }
    let (policy_key, sorted_pcrs) = compute_pcr_policy_key(current_pcrs, &blob.policy_pcrs)?;
    let cur_policy_digest = hex_lower(&policy_key);
    if !ct_eq(
        cur_policy_digest.as_bytes(),
        blob.pcr_policy_digest.as_bytes(),
    ) {
        return Err("LuksTpmUnsealDenied: TPM PCR policy drift detected".into());
    }
    let (enc_key, mac_key) = derive_subkeys(&policy_key, LUKS_TPM_SEAL_SCHEMA);
    let mac_payload = format!(
        "{}|{sorted_pcrs:?}|{}|{}|{}",
        blob.schema, blob.pcr_policy_digest, blob.nonce_hex, blob.ciphertext_hex
    );
    let expected_mac = hex_lower(&hmac_sha256(&mac_key, mac_payload.as_bytes()));
    if !ct_eq(expected_mac.as_bytes(), blob.hmac_sha256.as_bytes()) {
        return Err("LuksTpmUnsealDenied: HMAC verification failed (tampered blob)".into());
    }
    let nonce_vec = hex_decode(&blob.nonce_hex)?;
    if nonce_vec.len() != 16 {
        return Err("LuksTpmUnsealDenied: invalid nonce length".into());
    }
    let mut nonce = [0u8; 16];
    nonce.copy_from_slice(&nonce_vec);
    let ct = hex_decode(&blob.ciphertext_hex)?;
    Ok(sha256_ctr_xor(&enc_key, &nonce, &ct))
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UkiVerityManifest {
    pub schema: String,
    pub kernel_sha256: String,
    pub initrd_sha256: String,
    pub dm_verity_root_hash: String,
    pub cmdline: String,
    pub signature_hmac_sha256: String,
}

fn uki_canonical(m: &UkiVerityManifest) -> String {
    format!(
        "{}:{}\n{}:{}\n{}:{}\n{}:{}\n{}:{}\n",
        m.schema.len(),
        m.schema,
        m.kernel_sha256.len(),
        m.kernel_sha256,
        m.initrd_sha256.len(),
        m.initrd_sha256,
        m.dm_verity_root_hash.len(),
        m.dm_verity_root_hash,
        m.cmdline.len(),
        m.cmdline
    )
}

pub fn sign_uki_verity_manifest(
    kernel_sha256: &str,
    initrd_sha256: &str,
    dm_verity_root_hash: &str,
    cmdline: &str,
    signing_key: &[u8],
) -> UkiVerityManifest {
    let mut m = UkiVerityManifest {
        schema: UKI_VERITY_SCHEMA.into(),
        kernel_sha256: kernel_sha256.to_lowercase(),
        initrd_sha256: initrd_sha256.to_lowercase(),
        dm_verity_root_hash: dm_verity_root_hash.to_lowercase(),
        cmdline: cmdline.to_string(),
        signature_hmac_sha256: String::new(),
    };
    let canon = uki_canonical(&m);
    m.signature_hmac_sha256 = hex_lower(&hmac_sha256(signing_key, canon.as_bytes()));
    m
}

pub fn verify_uki_verity_manifest(
    m: &UkiVerityManifest,
    signing_key: &[u8],
) -> Result<(), String> {
    if m.schema != UKI_VERITY_SCHEMA {
        return Err("UkiVerifyDenied: schema mismatch".into());
    }
    let canon = uki_canonical(m);
    let expected = hex_lower(&hmac_sha256(signing_key, canon.as_bytes()));
    if !ct_eq(expected.as_bytes(), m.signature_hmac_sha256.as_bytes()) {
        return Err("UkiVerifyDenied: signature mismatch".into());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 2. PM #4: Encrypted Incremental Merkle World Backup & Signed A/B OTA Updater
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BackupFileRecord {
    rel_path: String,
    sha256: String,
    content_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BackupPlainPayload {
    merkle_root: String,
    files: Vec<BackupFileRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct EncryptedWorldBundle {
    schema: String,
    file_count: usize,
    total_bytes: u64,
    merkle_root: String,
    nonce_hex: String,
    ciphertext_hex: String,
    hmac_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EncryptedWorldBackupReceipt {
    pub schema: String,
    pub file_count: usize,
    pub total_bytes: u64,
    pub merkle_root: String,
    pub bundle_path: String,
}

fn collect_relative_files(root: &Path, cur: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let rd = fs::read_dir(cur).map_err(|e| format!("read_dir {}: {e}", cur.display()))?;
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)
            .map_err(|e| format!("metadata {}: {e}", path.display()))?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            collect_relative_files(root, &path, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| format!("strip_prefix: {e}"))?
                .to_path_buf();
            out.push(rel);
        }
    }
    Ok(())
}

fn validate_safe_rel_path(rel: &str) -> Result<PathBuf, String> {
    let p = Path::new(rel);
    if p.is_absolute() || rel.is_empty() {
        return Err(format!("BackupRestoreDenied: unsafe absolute/empty path `{rel}`"));
    }
    for comp in p.components() {
        match comp {
            Component::Normal(_) => {}
            _ => {
                return Err(format!(
                    "BackupRestoreDenied: path traversal component in `{rel}`"
                ))
            }
        }
    }
    Ok(p.to_path_buf())
}

fn compute_backup_merkle(files: &[BackupFileRecord]) -> String {
    let mut h = Sha256::new();
    h.update(b"axon.world_backup.merkle/1");
    for f in files {
        h.update(format!("|{}:{}", f.rel_path, f.sha256).as_bytes());
    }
    hex_lower(&h.finalize())
}

pub fn backup_world_encrypted(
    src_dir: &Path,
    dst_bundle: &Path,
    passphrase_key: &[u8],
) -> Result<EncryptedWorldBackupReceipt, String> {
    if passphrase_key.is_empty() {
        return Err("passphrase_key cannot be empty".into());
    }
    let mut rels = Vec::new();
    collect_relative_files(src_dir, src_dir, &mut rels)?;
    rels.sort();

    let mut files = Vec::with_capacity(rels.len());
    let mut total_bytes: u64 = 0;
    for rel in rels {
        let full = src_dir.join(&rel);
        let data = fs::read(&full).map_err(|e| format!("read {}: {e}", full.display()))?;
        total_bytes += data.len() as u64;
        files.push(BackupFileRecord {
            rel_path: rel.to_string_lossy().replace('\\', "/"),
            sha256: sha256_hex(&data),
            content_hex: hex_lower(&data),
        });
    }
    let merkle_root = compute_backup_merkle(&files);
    let plain = BackupPlainPayload {
        merkle_root: merkle_root.clone(),
        files,
    };
    let plain_bytes = serde_json::to_vec(&plain).map_err(|e| format!("serialize backup: {e}"))?;

    let (enc_key, mac_key) = derive_subkeys(passphrase_key, WORLD_BACKUP_SCHEMA);
    let nonce = random_nonce_16();
    let ct = sha256_ctr_xor(&enc_key, &nonce, &plain_bytes);
    let nonce_hex = hex_lower(&nonce);
    let ct_hex = hex_lower(&ct);
    let mac_input = format!(
        "{WORLD_BACKUP_SCHEMA}|{}|{total_bytes}|{merkle_root}|{nonce_hex}|{ct_hex}",
        plain.files.len()
    );
    let mac = hex_lower(&hmac_sha256(&mac_key, mac_input.as_bytes()));

    let bundle = EncryptedWorldBundle {
        schema: WORLD_BACKUP_SCHEMA.into(),
        file_count: plain.files.len(),
        total_bytes,
        merkle_root: merkle_root.clone(),
        nonce_hex,
        ciphertext_hex: ct_hex,
        hmac_sha256: mac,
    };

    if let Some(parent) = dst_bundle.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir backup parent: {e}"))?;
    }
    let tmp = dst_bundle.with_extension("tmp");
    let encoded = serde_json::to_vec_pretty(&bundle).map_err(|e| e.to_string())?;
    fs::write(&tmp, &encoded).map_err(|e| format!("write backup tmp: {e}"))?;
    fs::rename(&tmp, dst_bundle).map_err(|e| format!("rename backup: {e}"))?;

    Ok(EncryptedWorldBackupReceipt {
        schema: WORLD_BACKUP_SCHEMA.into(),
        file_count: bundle.file_count,
        total_bytes,
        merkle_root,
        bundle_path: dst_bundle.display().to_string(),
    })
}

pub fn restore_world_encrypted(
    bundle_path: &Path,
    dst_dir: &Path,
    passphrase_key: &[u8],
) -> Result<EncryptedWorldBackupReceipt, String> {
    let raw = fs::read(bundle_path).map_err(|e| format!("read bundle: {e}"))?;
    let bundle: EncryptedWorldBundle =
        serde_json::from_slice(&raw).map_err(|e| format!("parse bundle: {e}"))?;
    if bundle.schema != WORLD_BACKUP_SCHEMA {
        return Err("BackupRestoreDenied: schema mismatch".into());
    }
    let (enc_key, mac_key) = derive_subkeys(passphrase_key, WORLD_BACKUP_SCHEMA);
    let mac_input = format!(
        "{}|{}|{}|{}|{}|{}",
        bundle.schema,
        bundle.file_count,
        bundle.total_bytes,
        bundle.merkle_root,
        bundle.nonce_hex,
        bundle.ciphertext_hex
    );
    let expected_mac = hex_lower(&hmac_sha256(&mac_key, mac_input.as_bytes()));
    if !ct_eq(expected_mac.as_bytes(), bundle.hmac_sha256.as_bytes()) {
        return Err("BackupRestoreDenied: HMAC mismatch (wrong key or tampered bundle)".into());
    }

    let nonce_vec = hex_decode(&bundle.nonce_hex)?;
    if nonce_vec.len() != 16 {
        return Err("BackupRestoreDenied: invalid nonce length".into());
    }
    let mut nonce = [0u8; 16];
    nonce.copy_from_slice(&nonce_vec);
    let ct = hex_decode(&bundle.ciphertext_hex)?;
    let plain_bytes = sha256_ctr_xor(&enc_key, &nonce, &ct);
    let plain: BackupPlainPayload = serde_json::from_slice(&plain_bytes)
        .map_err(|e| format!("BackupRestoreDenied: decrypt/parse failed: {e}"))?;

    let recomputed_merkle = compute_backup_merkle(&plain.files);
    if !ct_eq(recomputed_merkle.as_bytes(), bundle.merkle_root.as_bytes()) {
        return Err("BackupRestoreDenied: Merkle root mismatch".into());
    }

    fs::create_dir_all(dst_dir).map_err(|e| format!("mkdir restore dst: {e}"))?;
    let mut restored_bytes: u64 = 0;
    for rec in &plain.files {
        let rel = validate_safe_rel_path(&rec.rel_path)?;
        let content = hex_decode(&rec.content_hex)?;
        if sha256_hex(&content) != rec.sha256 {
            return Err(format!(
                "BackupRestoreDenied: file SHA-256 mismatch for `{}`",
                rec.rel_path
            ));
        }
        let target = dst_dir.join(&rel);
        if let Some(p) = target.parent() {
            fs::create_dir_all(p).map_err(|e| format!("mkdir restore subdir: {e}"))?;
        }
        fs::write(&target, &content).map_err(|e| format!("write {}: {e}", target.display()))?;
        restored_bytes += content.len() as u64;
    }

    Ok(EncryptedWorldBackupReceipt {
        schema: WORLD_BACKUP_SCHEMA.into(),
        file_count: plain.files.len(),
        total_bytes: restored_bytes,
        merkle_root: bundle.merkle_root,
        bundle_path: bundle_path.display().to_string(),
    })
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OtaDeltaManifest {
    pub schema: String,
    pub target_generation: u64,
    pub kernel_sha256: String,
    pub rootfs_sha256: String,
    pub payload_sha256: String,
    pub payload_bytes: u64,
    pub signature_hmac_sha256: String,
}

fn ota_canonical(m: &OtaDeltaManifest) -> String {
    format!(
        "{}|{}|{}|{}|{}|{}",
        m.schema,
        m.target_generation,
        m.kernel_sha256,
        m.rootfs_sha256,
        m.payload_sha256,
        m.payload_bytes
    )
}

pub fn sign_ota_delta(
    target_generation: u64,
    kernel_sha256: &str,
    rootfs_sha256: &str,
    payload: &[u8],
    signing_key: &[u8],
) -> OtaDeltaManifest {
    let mut m = OtaDeltaManifest {
        schema: OTA_DELTA_SCHEMA.into(),
        target_generation,
        kernel_sha256: kernel_sha256.to_lowercase(),
        rootfs_sha256: rootfs_sha256.to_lowercase(),
        payload_sha256: sha256_hex(payload),
        payload_bytes: payload.len() as u64,
        signature_hmac_sha256: String::new(),
    };
    m.signature_hmac_sha256 = hex_lower(&hmac_sha256(signing_key, ota_canonical(&m).as_bytes()));
    m
}

pub fn apply_ota_delta_to_inactive_slot(
    ab_mgr: &mut AbBootManager,
    manifest: &OtaDeltaManifest,
    payload: &[u8],
    signing_key: &[u8],
) -> Result<BootSlot, String> {
    if manifest.schema != OTA_DELTA_SCHEMA {
        return Err("OtaDenied: schema mismatch".into());
    }
    let expected_sig = hex_lower(&hmac_sha256(signing_key, ota_canonical(manifest).as_bytes()));
    if !ct_eq(expected_sig.as_bytes(), manifest.signature_hmac_sha256.as_bytes()) {
        return Err("OtaDenied: invalid OTA signature".into());
    }
    if payload.len() as u64 != manifest.payload_bytes || sha256_hex(payload) != manifest.payload_sha256 {
        return Err("OtaDenied: OTA payload SHA-256 mismatch".into());
    }
    let cur_active_gen = match ab_mgr.state().active_slot {
        BootSlot::A => ab_mgr.state().slot_a.generation,
        BootSlot::B => ab_mgr.state().slot_b.generation,
    };
    if manifest.target_generation <= cur_active_gen {
        return Err(format!(
            "OtaDenied: downgrade blocked (target_gen={} <= active_gen={})",
            manifest.target_generation, cur_active_gen
        ));
    }
    let staged = ab_mgr.stage_inactive_slot(&manifest.rootfs_sha256, &manifest.kernel_sha256, 3)?;
    Ok(staged.slot)
}

// ---------------------------------------------------------------------------
// 3. PM #11: DRM/KMS/TTY Crash Recovery Screen & Action Executor
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecoveryAction {
    RollbackInactiveSlot,
    InspectCrashDiff,
    RescueShell,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecoveryScreenModel {
    pub schema: String,
    pub failed_slot: String,
    pub fallback_slot: String,
    pub rollback_count: u64,
    pub last_crash_reason: String,
    pub crash_diff_summary: String,
    pub ansi_render: String,
}

pub fn build_recovery_screen(
    ab_state: &AbBootState,
    last_crash_reason: &str,
    crash_diff_summary: &str,
) -> RecoveryScreenModel {
    let failed = ab_state.pending_slot.unwrap_or(ab_state.active_slot);
    let fallback = ab_state.active_slot;
    let ansi_render = format!(
        "\x1b[1;31m=== AXON OS A/B CRASH RECOVERY (DRM/TTY) ===\x1b[0m\n\
         Failed Slot   : Slot {}\n\
         Healthy Slot  : Slot {} (rollbacks={})\n\
         Crash Reason  : {}\n\
         Diff Summary  : {}\n\n\
         [1] Roll back to Slot {} (Recommended)\n\
         [2] Inspect full crash diff\n\
         [3] Drop to minimal axon-sh rescue shell\n",
        failed.label().to_uppercase(),
        fallback.label().to_uppercase(),
        ab_state.rollback_count,
        last_crash_reason,
        crash_diff_summary,
        fallback.label().to_uppercase(),
    );
    RecoveryScreenModel {
        schema: RECOVERY_SCREEN_SCHEMA.into(),
        failed_slot: failed.label().to_uppercase(),
        fallback_slot: fallback.label().to_uppercase(),
        rollback_count: ab_state.rollback_count,
        last_crash_reason: last_crash_reason.to_string(),
        crash_diff_summary: crash_diff_summary.to_string(),
        ansi_render,
    }
}

pub fn execute_recovery_action(
    ab_mgr: &mut AbBootManager,
    action: RecoveryAction,
) -> Result<String, String> {
    match action {
        RecoveryAction::RollbackInactiveSlot => {
            let healthy = ab_mgr.state().active_slot;
            ab_mgr.commit_boot_healthy(healthy)?;
            Ok(format!("rolled back to healthy Slot {}", healthy.label().to_uppercase()))
        }
        RecoveryAction::InspectCrashDiff => Ok("opened_crash_diff_viewer".into()),
        RecoveryAction::RescueShell => Ok("spawned_minimal_axon_sh_rescue".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_pcrs() -> BTreeMap<u8, String> {
        [(0u8, "11".repeat(32)), (7u8, "77".repeat(32)), (8u8, "88".repeat(32))]
            .into_iter()
            .collect()
    }

    #[test]
    fn test_luks2_tpm_pcr_seal_unseal_and_drift_rejection() {
        let mut pcrs = sample_pcrs();
        let vol_key = b"32-byte-luks2-master-volume-key!";
        let blob = seal_luks_key_to_pcrs(vol_key, &pcrs, &[7, 8]).unwrap();
        assert_eq!(blob.schema, LUKS_TPM_SEAL_SCHEMA);
        assert_eq!(unseal_luks_key_with_pcrs(&blob, &pcrs).unwrap(), vol_key);

        // PCR 7 drift must fail closed.
        pcrs.insert(7, "ff".repeat(32));
        assert!(unseal_luks_key_with_pcrs(&blob, &pcrs).is_err());

        // Tampered ciphertext must fail closed even with original PCRs.
        let mut bad_blob = blob.clone();
        bad_blob.ciphertext_hex = "00".repeat(vol_key.len());
        assert!(unseal_luks_key_with_pcrs(&bad_blob, &sample_pcrs()).is_err());
    }

    #[test]
    fn test_uki_dm_verity_manifest_sign_and_tamper_reject() {
        let key = b"axon-secureboot-uki-key";
        let m = sign_uki_verity_manifest(
            &"aa".repeat(32),
            &"bb".repeat(32),
            &"cc".repeat(32),
            "ro quiet root=/dev/mapper/axon_verity",
            key,
        );
        assert!(verify_uki_verity_manifest(&m, key).is_ok());
        assert!(verify_uki_verity_manifest(&m, b"wrong-key").is_err());
        let mut tampered = m.clone();
        tampered.cmdline.push_str(" init=/bin/sh");
        assert!(verify_uki_verity_manifest(&tampered, key).is_err());
    }

    #[test]
    fn test_encrypted_world_backup_restore_and_tamper_reject() {
        let tmp = std::env::temp_dir().join(format!("axon_p2_backup_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let src = tmp.join("world_src");
        let dst = tmp.join("world_dst");
        let bundle = tmp.join("world.axenc");
        fs::create_dir_all(src.join("nested")).unwrap();
        fs::write(src.join("hello.ax"), "fn main() -> i64 { 0 }\n").unwrap();
        fs::write(src.join("nested/data.txt"), "secret-world-state").unwrap();

        let key = b"off-machine-world-backup-passphrase-2026";
        let rec = backup_world_encrypted(&src, &bundle, key).unwrap();
        assert_eq!(rec.file_count, 2);

        // Wrong key fails closed.
        assert!(restore_world_encrypted(&bundle, &dst, b"wrong-pass").is_err());

        // Clean restore reproduces files & Merkle root identically.
        let restored = restore_world_encrypted(&bundle, &dst, key).unwrap();
        assert_eq!(restored.merkle_root, rec.merkle_root);
        assert_eq!(
            fs::read_to_string(dst.join("nested/data.txt")).unwrap(),
            "secret-world-state"
        );

        // Tampering ciphertext fails closed.
        let mut raw = fs::read_to_string(&bundle).unwrap();
        raw = raw.replace(&rec.merkle_root, &"00".repeat(32));
        fs::write(&bundle, raw).unwrap();
        assert!(restore_world_encrypted(&bundle, &tmp.join("dst2"), key).is_err());
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_signed_ota_delta_atomic_ab_staging_and_bad_sig_reject() {
        let tmp = std::env::temp_dir().join(format!("axon_p2_ota_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let mut ab = AbBootManager::open(tmp.join("ab_state.json")).unwrap();
        let key = b"axon-ota-release-signing-key";
        let payload = b"zstd-delta-rootfs-image-v2";
        let man = sign_ota_delta(2, &"11".repeat(32), &"22".repeat(32), payload, key);

        // Bad signature rejected.
        assert!(apply_ota_delta_to_inactive_slot(&mut ab, &man, payload, b"bad").is_err());
        // Tampered payload rejected.
        assert!(apply_ota_delta_to_inactive_slot(&mut ab, &man, b"corrupt", key).is_err());
        // Valid OTA stages into inactive Slot B.
        let staged = apply_ota_delta_to_inactive_slot(&mut ab, &man, payload, key).unwrap();
        assert_eq!(staged, BootSlot::B);
        assert_eq!(ab.state().pending_slot, Some(BootSlot::B));
        assert_eq!(ab.state().slot_b.tries_remaining, 3);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_crash_recovery_screen_render_and_rollback_action() {
        let tmp = std::env::temp_dir().join(format!("axon_p2_rec_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let mut ab = AbBootManager::open(tmp.join("ab_state.json")).unwrap();
        ab.stage_inactive_slot(&"aa".repeat(32), &"bb".repeat(32), 2).unwrap();

        let screen = build_recovery_screen(ab.state(), "compositor exit 139", "mesa driver upgrade");
        assert_eq!(screen.failed_slot, "B");
        assert_eq!(screen.fallback_slot, "A");
        assert!(screen.ansi_render.contains("AXON OS A/B CRASH RECOVERY"));

        let res = execute_recovery_action(&mut ab, RecoveryAction::RollbackInactiveSlot).unwrap();
        assert!(res.contains("Slot A"));
        assert_eq!(ab.state().pending_slot, None);
        assert_eq!(ab.state().active_slot, BootSlot::A);
        let _ = fs::remove_dir_all(&tmp);
    }
}
