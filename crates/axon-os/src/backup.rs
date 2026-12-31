//! Wave U3 (Option B Pt 1): Content-Addressed Chunked AES-256-GCM Encrypted
//! Incremental Backup & Bare-Metal Restore (`axonctl backup`).
//!
//! Layout inside `repo_dir`:
//! - `repo.json` (`0o600`): schema, PBKDF2 iteration count (`100_000`), random 16-byte salt.
//! - `chunks/<sha256_hex>.enc` (`0o600`): deduplicated 64 KiB chunks encrypted with
//!   AES-256-GCM (`12-byte random nonce || ciphertext+tag`, `Aad = chunk_hash.as_bytes()`).
//! - `snapshots/<snap_id>.enc` (`0o600`): encrypted `BackupSnapshot` JSON manifest with
//!   Merkle root over `(rel_path, chunk_hashes)` (`Aad = snap_id.as_bytes()`).

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::num::NonZeroU32;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_256_GCM};
use ring::pbkdf2;
use ring::rand::{SecureRandom, SystemRandom};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::axond::now_epoch_ms;
use crate::ecosystem::{ct_eq, sha256_hex};

pub const BACKUP_REPO_SCHEMA: &str = "axon.os.backup_repo/1";
pub const BACKUP_SNAPSHOT_SCHEMA: &str = "axon.os.backup_snapshot/1";
pub const CHUNK_SIZE: usize = 65_536; // 64 KiB
const PBKDF2_ITERS: u32 = 100_000;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackupRepoConfig {
    pub schema: String,
    pub kdf_iters: u32,
    pub salt_hex: String,
    pub created_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackupSnapshot {
    pub schema: String,
    pub snap_id: String,
    pub label: String,
    pub created_ms: u64,
    pub files: BTreeMap<String, Vec<String>>,
    pub merkle_root: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackupSnapshotStats {
    pub snap_id: String,
    pub label: String,
    pub files_count: usize,
    pub chunks_written: usize,
    pub chunks_reused: usize,
    pub total_bytes: u64,
    pub merkle_root: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackupSnapshotSummary {
    pub snap_id: String,
    pub label: String,
    pub created_ms: u64,
    pub files_count: usize,
    pub merkle_root: String,
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hex_decode(s: &str) -> Result<Vec<u8>, String> {
    if s.len() % 2 != 0 {
        return Err("invalid hex length".into());
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let b = s.as_bytes();
    for i in (0..b.len()).step_by(2) {
        let hi = (b[i] as char)
            .to_digit(16)
            .ok_or_else(|| "invalid hex char".to_string())?;
        let lo = (b[i + 1] as char)
            .to_digit(16)
            .ok_or_else(|| "invalid hex char".to_string())?;
        out.push(((hi << 4) | lo) as u8);
    }
    Ok(out)
}

fn is_safe_rel_path(rel: &str) -> bool {
    !rel.is_empty()
        && !rel.starts_with('/')
        && !rel.starts_with('\\')
        && !rel.contains('\\')
        && rel
            .split('/')
            .all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

fn is_safe_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 80
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        && !id.contains("..")
}

fn write_atomic_0600(dest: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let fname = dest
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".into());
    let tmp = dest
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(format!(".{fname}.{}.{seq}.tmp", std::process::id()));
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)
        .map_err(|e| format!("open tmp {}: {e}", tmp.display()))?;
    f.write_all(bytes)
        .map_err(|e| format!("write tmp {}: {e}", tmp.display()))?;
    f.sync_all()
        .map_err(|e| format!("fsync tmp {}: {e}", tmp.display()))?;
    drop(f);
    fs::rename(&tmp, dest).map_err(|e| format!("rename {}: {e}", dest.display()))?;
    Ok(())
}

fn derive_key(passphrase: &str, cfg: &BackupRepoConfig) -> Result<LessSafeKey, String> {
    if passphrase.is_empty() {
        return Err("BackupDenied: passphrase cannot be empty".into());
    }
    let salt = hex_decode(&cfg.salt_hex)?;
    let iters = NonZeroU32::new(cfg.kdf_iters.max(10_000))
        .ok_or_else(|| "invalid kdf_iters".to_string())?;
    let mut raw_key = [0u8; 32];
    pbkdf2::derive(
        pbkdf2::PBKDF2_HMAC_SHA256,
        iters,
        &salt,
        passphrase.as_bytes(),
        &mut raw_key,
    );
    let unbound = UnboundKey::new(&AES_256_GCM, &raw_key)
        .map_err(|_| "BackupDenied: key init failed".to_string())?;
    Ok(LessSafeKey::new(unbound))
}

fn seal_aes_gcm(key: &LessSafeKey, aad_bytes: &[u8], plaintext: &[u8]) -> Result<Vec<u8>, String> {
    let rng = SystemRandom::new();
    let mut nonce_bytes = [0u8; 12];
    rng.fill(&mut nonce_bytes)
        .map_err(|_| "BackupDenied: RNG failed".to_string())?;
    let nonce = Nonce::assume_unique_for_key(nonce_bytes);
    let mut in_out = plaintext.to_vec();
    key.seal_in_place_append_tag(nonce, Aad::from(aad_bytes), &mut in_out)
        .map_err(|_| "BackupDenied: AES-GCM seal failed".to_string())?;
    let mut out = Vec::with_capacity(12 + in_out.len());
    out.extend_from_slice(&nonce_bytes);
    out.extend_from_slice(&in_out);
    Ok(out)
}

fn open_aes_gcm(key: &LessSafeKey, aad_bytes: &[u8], blob: &[u8]) -> Result<Vec<u8>, String> {
    if blob.len() < 12 + 16 {
        return Err("BackupVerifyDenied: truncated ciphertext".into());
    }
    let mut nonce_bytes = [0u8; 12];
    nonce_bytes.copy_from_slice(&blob[..12]);
    let nonce = Nonce::assume_unique_for_key(nonce_bytes);
    let mut buf = blob[12..].to_vec();
    let pt = key
        .open_in_place(nonce, Aad::from(aad_bytes), &mut buf)
        .map_err(|_| "BackupVerifyDenied: AES-GCM authentication failed (wrong passphrase or tamper)".to_string())?;
    Ok(pt.to_vec())
}

fn compute_snapshot_merkle(files: &BTreeMap<String, Vec<String>>) -> String {
    let mut h = Sha256::new();
    h.update(BACKUP_SNAPSHOT_SCHEMA.as_bytes());
    for (rel, chunks) in files {
        h.update(&(rel.len() as u64).to_le_bytes());
        h.update(rel.as_bytes());
        h.update(&(chunks.len() as u64).to_le_bytes());
        for c in chunks {
            h.update(c.as_bytes());
        }
    }
    hex_encode(&h.finalize())
}

fn load_repo_config(repo_dir: &Path) -> Result<BackupRepoConfig, String> {
    let raw = fs::read(repo_dir.join("repo.json"))
        .map_err(|e| format!("read repo.json: {e}"))?;
    let cfg: BackupRepoConfig =
        serde_json::from_slice(&raw).map_err(|e| format!("parse repo.json: {e}"))?;
    if cfg.schema != BACKUP_REPO_SCHEMA {
        return Err("BackupDenied: repo schema mismatch".into());
    }
    Ok(cfg)
}

pub fn init_backup_repo(repo_dir: &Path, passphrase: &str) -> Result<BackupRepoConfig, String> {
    if passphrase.is_empty() {
        return Err("BackupDenied: passphrase cannot be empty".into());
    }
    fs::create_dir_all(repo_dir.join("chunks")).map_err(|e| e.to_string())?;
    fs::create_dir_all(repo_dir.join("snapshots")).map_err(|e| e.to_string())?;
    let rng = SystemRandom::new();
    let mut salt = [0u8; 16];
    rng.fill(&mut salt).map_err(|_| "RNG failed".to_string())?;
    let cfg = BackupRepoConfig {
        schema: BACKUP_REPO_SCHEMA.into(),
        kdf_iters: PBKDF2_ITERS,
        salt_hex: hex_encode(&salt),
        created_ms: now_epoch_ms(),
    };
    let encoded = serde_json::to_vec_pretty(&cfg).map_err(|e| e.to_string())?;
    write_atomic_0600(&repo_dir.join("repo.json"), &encoded)?;
    Ok(cfg)
}

fn collect_source_files(root: &Path, dir: &Path, out: &mut Vec<String>) -> Result<(), String> {
    let rd = fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    for entry_res in rd {
        let entry = entry_res.map_err(|e| format!("read_dir entry: {e}"))?;
        let p = entry.path();
        let ft = entry.file_type().map_err(|e| e.to_string())?;
        if ft.is_symlink() {
            return Err(format!("BackupDenied: symlink `{}` rejected", p.display()));
        }
        if ft.is_dir() {
            collect_source_files(root, &p, out)?;
        } else if ft.is_file() {
            let rel = p
                .strip_prefix(root)
                .map_err(|e| e.to_string())?
                .to_string_lossy()
                .replace('\\', "/");
            if !is_safe_rel_path(&rel) {
                return Err(format!("BackupDenied: unsafe relative path `{rel}`"));
            }
            out.push(rel);
        }
    }
    Ok(())
}

pub fn create_backup_snapshot(
    repo_dir: &Path,
    source_dir: &Path,
    label: &str,
    passphrase: &str,
) -> Result<BackupSnapshotStats, String> {
    let cfg = load_repo_config(repo_dir)?;
    let key = derive_key(passphrase, &cfg)?;
    let mut rels = Vec::new();
    collect_source_files(source_dir, source_dir, &mut rels)?;
    rels.sort();

    let mut files = BTreeMap::new();
    let mut chunks_written = 0usize;
    let mut chunks_reused = 0usize;
    let mut total_bytes = 0u64;

    for rel in rels {
        let data = fs::read(source_dir.join(&rel)).map_err(|e| format!("read {rel}: {e}"))?;
        total_bytes += data.len() as u64;
        let mut chunk_ids = Vec::new();
        if data.is_empty() {
            let cid = sha256_hex(b"");
            let cp = repo_dir.join("chunks").join(format!("{cid}.enc"));
            if cp.is_file() {
                chunks_reused += 1;
            } else {
                let sealed = seal_aes_gcm(&key, cid.as_bytes(), b"")?;
                write_atomic_0600(&cp, &sealed)?;
                chunks_written += 1;
            }
            chunk_ids.push(cid);
        } else {
            for slice in data.chunks(CHUNK_SIZE) {
                let cid = sha256_hex(slice);
                let cp = repo_dir.join("chunks").join(format!("{cid}.enc"));
                if cp.is_file() {
                    chunks_reused += 1;
                } else {
                    let sealed = seal_aes_gcm(&key, cid.as_bytes(), slice)?;
                    write_atomic_0600(&cp, &sealed)?;
                    chunks_written += 1;
                }
                chunk_ids.push(cid);
            }
        }
        files.insert(rel, chunk_ids);
    }

    let merkle_root = compute_snapshot_merkle(&files);
    let ts = now_epoch_ms();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let snap_id = format!("snap-{ts}-{seq}");
    let snap = BackupSnapshot {
        schema: BACKUP_SNAPSHOT_SCHEMA.into(),
        snap_id: snap_id.clone(),
        label: label.to_string(),
        created_ms: ts,
        files,
        merkle_root: merkle_root.clone(),
    };
    let snap_bytes = serde_json::to_vec(&snap).map_err(|e| e.to_string())?;
    let sealed_snap = seal_aes_gcm(&key, snap_id.as_bytes(), &snap_bytes)?;
    write_atomic_0600(
        &repo_dir.join("snapshots").join(format!("{snap_id}.enc")),
        &sealed_snap,
    )?;

    Ok(BackupSnapshotStats {
        snap_id,
        label: label.to_string(),
        files_count: snap.files.len(),
        chunks_written,
        chunks_reused,
        total_bytes,
        merkle_root,
    })
}

fn load_snapshot(
    repo_dir: &Path,
    snap_id: &str,
    key: &LessSafeKey,
) -> Result<BackupSnapshot, String> {
    if !is_safe_id(snap_id) {
        return Err(format!("BackupDenied: unsafe snap_id `{snap_id}`"));
    }
    let blob = fs::read(repo_dir.join("snapshots").join(format!("{snap_id}.enc")))
        .map_err(|e| format!("read snapshot `{snap_id}`: {e}"))?;
    let pt = open_aes_gcm(key, snap_id.as_bytes(), &blob)?;
    let snap: BackupSnapshot =
        serde_json::from_slice(&pt).map_err(|e| format!("parse snapshot: {e}"))?;
    if snap.schema != BACKUP_SNAPSHOT_SCHEMA {
        return Err("BackupVerifyDenied: snapshot schema mismatch".into());
    }
    let expected_merkle = compute_snapshot_merkle(&snap.files);
    if !ct_eq(expected_merkle.as_bytes(), snap.merkle_root.as_bytes()) {
        return Err("BackupVerifyDenied: snapshot Merkle root mismatch".into());
    }
    Ok(snap)
}

pub fn list_backup_snapshots(
    repo_dir: &Path,
    passphrase: &str,
) -> Result<Vec<BackupSnapshotSummary>, String> {
    let cfg = load_repo_config(repo_dir)?;
    let key = derive_key(passphrase, &cfg)?;
    let rd = fs::read_dir(repo_dir.join("snapshots"))
        .map_err(|e| format!("read snapshots dir: {e}"))?;
    let mut out = Vec::new();
    for entry_res in rd {
        let entry = entry_res.map_err(|e| e.to_string())?;
        let fname = entry.file_name().to_string_lossy().into_owned();
        let Some(snap_id) = fname.strip_suffix(".enc") else {
            continue;
        };
        let snap = load_snapshot(repo_dir, snap_id, &key)?;
        out.push(BackupSnapshotSummary {
            snap_id: snap.snap_id,
            label: snap.label,
            created_ms: snap.created_ms,
            files_count: snap.files.len(),
            merkle_root: snap.merkle_root,
        });
    }
    out.sort_by_key(|s| s.created_ms);
    Ok(out)
}

pub fn verify_backup_snapshot(
    repo_dir: &Path,
    snap_id: &str,
    passphrase: &str,
) -> Result<bool, String> {
    let cfg = load_repo_config(repo_dir)?;
    let key = derive_key(passphrase, &cfg)?;
    let snap = load_snapshot(repo_dir, snap_id, &key)?;
    for (rel, chunks) in &snap.files {
        if !is_safe_rel_path(rel) {
            return Err(format!("BackupVerifyDenied: unsafe path `{rel}` in snapshot"));
        }
        for cid in chunks {
            if !is_safe_id(cid) {
                return Err(format!("BackupVerifyDenied: unsafe chunk id `{cid}`"));
            }
            let blob = fs::read(repo_dir.join("chunks").join(format!("{cid}.enc")))
                .map_err(|e| format!("missing chunk `{cid}`: {e}"))?;
            let pt = open_aes_gcm(&key, cid.as_bytes(), &blob)?;
            let got_hash = sha256_hex(&pt);
            if !ct_eq(got_hash.as_bytes(), cid.as_bytes()) {
                return Err(format!("BackupVerifyDenied: chunk `{cid}` digest mismatch"));
            }
        }
    }
    Ok(true)
}

pub fn restore_backup_snapshot(
    repo_dir: &Path,
    snap_id: &str,
    target_dir: &Path,
    passphrase: &str,
) -> Result<usize, String> {
    let cfg = load_repo_config(repo_dir)?;
    let key = derive_key(passphrase, &cfg)?;
    let snap = load_snapshot(repo_dir, snap_id, &key)?;
    fs::create_dir_all(target_dir).map_err(|e| e.to_string())?;
    let mut restored = 0usize;
    for (rel, chunks) in &snap.files {
        if !is_safe_rel_path(rel) {
            return Err(format!("BackupRestoreDenied: unsafe path `{rel}`"));
        }
        let mut full = Vec::new();
        for cid in chunks {
            if !is_safe_id(cid) {
                return Err(format!("BackupRestoreDenied: unsafe chunk id `{cid}`"));
            }
            let blob = fs::read(repo_dir.join("chunks").join(format!("{cid}.enc")))
                .map_err(|e| format!("missing chunk `{cid}`: {e}"))?;
            let pt = open_aes_gcm(&key, cid.as_bytes(), &blob)?;
            let got_hash = sha256_hex(&pt);
            if !ct_eq(got_hash.as_bytes(), cid.as_bytes()) {
                return Err(format!("BackupRestoreDenied: chunk `{cid}` digest mismatch"));
            }
            full.extend_from_slice(&pt);
        }
        let dest = target_dir.join(rel);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::write(&dest, &full).map_err(|e| format!("write {}: {e}", dest.display()))?;
        restored += 1;
    }
    Ok(restored)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_encrypted_chunked_backup_dedup_verify_tamper_and_restore() {
        let base = std::env::temp_dir().join(format!("axon-backup-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let repo = base.join("repo");
        let src = base.join("src");
        let dst = base.join("restored");
        fs::create_dir_all(src.join("sub")).unwrap();
        let big = vec![b'A'; CHUNK_SIZE + 512];
        fs::write(src.join("big.bin"), &big).unwrap();
        fs::write(src.join("sub/notes.md"), b"# Axon OS Encrypted Backup\n").unwrap();

        let pw = "axon-backup-passphrase-2026";
        init_backup_repo(&repo, pw).unwrap();

        // Snapshot 1 writes fresh chunks
        let s1 = create_backup_snapshot(&repo, &src, "day1", pw).unwrap();
        assert_eq!(s1.files_count, 2);
        assert_eq!(s1.chunks_written, 3);
        assert_eq!(s1.chunks_reused, 0);

        // Snapshot 2 with one extra file reuses all 3 prior chunks!
        fs::write(src.join("added.txt"), b"delta file").unwrap();
        let s2 = create_backup_snapshot(&repo, &src, "day2", pw).unwrap();
        assert_eq!(s2.files_count, 3);
        assert_eq!(s2.chunks_reused, 3);
        assert_eq!(s2.chunks_written, 1);

        // List & verify
        let snaps = list_backup_snapshots(&repo, pw).unwrap();
        assert_eq!(snaps.len(), 2);
        assert!(verify_backup_snapshot(&repo, &s2.snap_id, pw).unwrap());

        // Wrong passphrase fails closed
        assert!(verify_backup_snapshot(&repo, &s2.snap_id, "wrong-pw").is_err());

        // Restore byte-identical into dst
        let n = restore_backup_snapshot(&repo, &s2.snap_id, &dst, pw).unwrap();
        assert_eq!(n, 3);
        assert_eq!(fs::read(dst.join("big.bin")).unwrap(), big);
        assert_eq!(
            fs::read(dst.join("sub/notes.md")).unwrap(),
            b"# Axon OS Encrypted Backup\n"
        );
        assert_eq!(fs::read(dst.join("added.txt")).unwrap(), b"delta file");

        // 1-byte chunk tamper detected fail-closed
        let first_chunk = fs::read_dir(repo.join("chunks"))
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let mut raw = fs::read(&first_chunk).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        fs::write(&first_chunk, &raw).unwrap();
        assert!(verify_backup_snapshot(&repo, &s2.snap_id, pw).is_err());

        let _ = fs::remove_dir_all(&base);
    }
}
