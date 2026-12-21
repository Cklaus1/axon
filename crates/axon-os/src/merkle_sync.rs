//! Wave M4: Encrypted Merkle Delta Sync + Session Checkpoint/Restore.
use crate::ecosystem::{ct_eq, hmac_sha256_hex, sha256_hex};
use crate::shell::scrub_secrets;
use ring::{aead, rand::{SecureRandom, SystemRandom}};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::io::Write;

pub const SCHEMA: &str = "axon.os.merkle_sync/1";
pub const CHECKPOINT_SCHEMA: &str = "axon.os.session_checkpoint/1";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EncryptedSyncDelta {
    pub schema: String,
    pub nonce: Vec<u8>,
    pub ciphertext: Vec<u8>,
    pub base_hashes: BTreeMap<String, String>,
    pub target_merkle_root: String,
    pub changed_files: Vec<String>,
    pub peer: String,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SyncApplyReceipt { pub applied_files: Vec<String>, pub conflicts: Vec<String>, pub target_merkle_root: String }
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WindowState { pub app_id: String, pub workspace: String, pub geometry: String }
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TerminalState { pub cwd: String, pub command: String, pub env_scrubbed: String }
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SessionCheckpoint {
    pub schema: String, pub checkpoint_id: String, pub world_gen: u64,
    pub windows: Vec<WindowState>, pub terminals: Vec<TerminalState>,
    pub active_rooms: Vec<String>, pub merkle_sha256: String, pub hmac_sha256: String,
}

fn rel(p: &Path, base: &Path) -> String { p.strip_prefix(base).unwrap().to_string_lossy().replace('\\', "/") }
fn walk(dir: &Path, base: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    for e in fs::read_dir(dir).map_err(|e| e.to_string())? {
        let e = e.map_err(|e| e.to_string())?;
        let ft = e.file_type().map_err(|e| e.to_string())?;
        if ft.is_symlink() { return Err(format!("symlink rejected: {}", e.path().display())); }
        let name = e.file_name().to_string_lossy().into_owned();
        if ft.is_dir() { if name == ".git" || name == "target" { continue; } walk(&e.path(), base, out)?; }
        else if ft.is_file() { out.push(e.path()); }
    }
    Ok(())
}
fn merkle_root(hashes: &BTreeMap<String, String>) -> String {
    let mut s = String::new();
    for (k, v) in hashes { s.push_str(&format!("{k}\0{v}\n")); }
    sha256_hex(s.as_bytes())
}
fn encrypt(key: &[u8;32], plain: &[u8]) -> Result<(Vec<u8>, Vec<u8>), String> {
    let mut nonce = [0u8;12];
    SystemRandom::new().fill(&mut nonce).map_err(|_| "rng".to_string())?;
    let k = aead::LessSafeKey::new(aead::UnboundKey::new(&aead::AES_256_GCM, key).map_err(|e| e.to_string())?);
    let mut out = plain.to_vec();
    k.seal_in_place_append_tag(aead::Nonce::try_assume_unique_for_key(&nonce).map_err(|e| e.to_string())?, aead::Aad::from(SCHEMA.as_bytes()), &mut out).map_err(|e| e.to_string())?;
    Ok((nonce.to_vec(), out))
}
fn decrypt(key: &[u8;32], nonce: &[u8], ct: &[u8]) -> Result<Vec<u8>, String> {
    if nonce.len() != 12 { return Err("bad nonce".into()); }
    let k = aead::LessSafeKey::new(aead::UnboundKey::new(&aead::AES_256_GCM, key).map_err(|e| e.to_string())?);
    let mut buf = ct.to_vec();
    let pt = k.open_in_place(aead::Nonce::try_assume_unique_for_key(nonce).map_err(|_| "bad nonce".to_string())?, aead::Aad::from(SCHEMA.as_bytes()), &mut buf).map_err(|_| "decrypt failed (wrong key or tampered)".to_string())?;
    Ok(pt.to_vec())
}
fn safe_join(dst: &Path, rel: &str) -> Result<PathBuf, String> {
    let mut out = dst.to_path_buf();
    for c in Path::new(rel).components() {
        match c { Component::Normal(s) => out.push(s), _ => return Err(format!("path traversal rejected: {rel}")) }
    }
    Ok(out)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DeltaFileEntry {
    rel: String,
    sha256: String,
    bytes: Vec<u8>,
}

pub fn compute_encrypted_delta(src_dir: &Path, remote_known_hashes: &BTreeMap<String, String>, key_32: &[u8; 32]) -> Result<EncryptedSyncDelta, String> {
    let mut files = Vec::new(); walk(src_dir, src_dir, &mut files)?;
    files.sort();
    let mut entries: Vec<DeltaFileEntry> = Vec::new();
    let mut base = BTreeMap::new();
    let mut changed = Vec::new();
    let mut all_hashes = BTreeMap::new();
    for f in &files {
        let r = rel(f, src_dir); let data = fs::read(f).map_err(|e| e.to_string())?;
        let h = sha256_hex(&data); all_hashes.insert(r.clone(), h.clone());
        if remote_known_hashes.get(&r).map(|x| x != &h).unwrap_or(true) {
            base.insert(r.clone(), remote_known_hashes.get(&r).cloned().unwrap_or_default());
            changed.push(r.clone());
            entries.push(DeltaFileEntry { rel: r, sha256: h, bytes: data });
        }
    }
    let payload_bytes = if entries.is_empty() {
        Vec::new()
    } else {
        serde_json::to_vec(&entries).map_err(|e| e.to_string())?
    };
    let (nonce, ciphertext) = encrypt(key_32, &payload_bytes)?;
    Ok(EncryptedSyncDelta { schema: SCHEMA.into(), nonce, ciphertext, base_hashes: base, target_merkle_root: merkle_root(&all_hashes), changed_files: changed, peer: "local".into() })
}

pub fn apply_encrypted_delta(dst_dir: &Path, delta: &EncryptedSyncDelta, key_32: &[u8; 32]) -> Result<SyncApplyReceipt, String> {
    if delta.schema != SCHEMA { return Err("bad schema".into()); }
    if delta.peer.is_empty() || delta.peer.contains('/') || delta.peer.contains('\\') || delta.peer.contains("..") {
        return Err("invalid peer name".into());
    }
    let plain = decrypt(key_32, &delta.nonce, &delta.ciphertext)?;
    let entries: Vec<DeltaFileEntry> = if plain.is_empty() {
        Vec::new()
    } else {
        serde_json::from_slice(&plain).map_err(|_| "bad payload".to_string())?
    };
    let mut applied = Vec::new(); let mut conflicts = Vec::new();
    for entry in entries {
        if sha256_hex(&entry.bytes) != entry.sha256 {
            return Err(format!("delta entry hash mismatch for `{}`", entry.rel));
        }
        let dst = safe_join(dst_dir, &entry.rel)?;
        if let Some(parent) = dst.parent() { fs::create_dir_all(parent).map_err(|e| e.to_string())?; }
        let base = delta.base_hashes.get(&entry.rel).cloned().unwrap_or_default();
        let local_conflict = dst.exists() && !base.is_empty() && sha256_hex(&fs::read(&dst).map_err(|e| e.to_string())?) != base;
        if local_conflict {
            let mut branch = dst.clone().into_os_string(); branch.push(format!(".conflict.{}", delta.peer));
            fs::write(&branch, &entry.bytes).map_err(|e| e.to_string())?;
            conflicts.push(entry.rel);
        } else {
            fs::write(&dst, &entry.bytes).map_err(|e| e.to_string())?;
            applied.push(entry.rel);
        }
    }
    Ok(SyncApplyReceipt { applied_files: applied, conflicts, target_merkle_root: delta.target_merkle_root.clone() })
}

fn checkpoint_body(c: &SessionCheckpoint) -> String {
    serde_json::to_string(&serde_json::json!({"schema":c.schema,"checkpoint_id":c.checkpoint_id,"world_gen":c.world_gen,"windows":c.windows,"terminals":c.terminals,"active_rooms":c.active_rooms})).unwrap()
}
pub fn build_checkpoint(id: &str, world_gen: u64, windows: Vec<WindowState>, terminals: Vec<TerminalState>, rooms: Vec<String>, signing_key: &[u8]) -> SessionCheckpoint {
    let mut scrubbed = terminals;
    for t in &mut scrubbed { t.command = scrub_secrets(&t.command); t.env_scrubbed = scrub_secrets(&t.env_scrubbed); }
    let mut c = SessionCheckpoint { schema: CHECKPOINT_SCHEMA.into(), checkpoint_id: id.into(), world_gen, windows, terminals: scrubbed, active_rooms: rooms, merkle_sha256: String::new(), hmac_sha256: String::new() };
    c.merkle_sha256 = sha256_hex(checkpoint_body(&c).as_bytes());
    c.hmac_sha256 = hmac_sha256_hex(signing_key, checkpoint_body(&c).as_bytes());
    c
}
pub fn save_checkpoint(path: &Path, checkpoint: &SessionCheckpoint, signing_key: &[u8]) -> Result<(), String> {
    // Re-sign to ensure integrity; caller-supplied hmac must match recomputed
    let expect = hmac_sha256_hex(signing_key, checkpoint_body(checkpoint).as_bytes());
    if !ct_eq(expect.as_bytes(), checkpoint.hmac_sha256.as_bytes()) { return Err("checkpoint hmac mismatch on save".into()); }
    static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp.{}.{seq}", std::process::id()));
    let encoded = serde_json::to_string(checkpoint).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)
            .map_err(|e| e.to_string())?;
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600)).map_err(|e| e.to_string())?;
        f.write_all(encoded.as_bytes()).map_err(|e| e.to_string())?;
        f.sync_all().map_err(|e| e.to_string())?;
    }
    #[cfg(not(unix))]
    {
        let mut f = fs::File::create(&tmp).map_err(|e| e.to_string())?;
        f.write_all(encoded.as_bytes()).map_err(|e| e.to_string())?;
        f.sync_all().map_err(|e| e.to_string())?;
    }
    fs::rename(&tmp, path).map_err(|e| e.to_string())
}
pub fn load_and_verify_checkpoint(path: &Path, signing_key: &[u8]) -> Result<SessionCheckpoint, String> {
    let data = fs::read(path).map_err(|e| e.to_string())?;
    let c: SessionCheckpoint = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
    if c.schema != CHECKPOINT_SCHEMA { return Err("bad schema".into()); }
    // Secret leak check: scrubbed fields must be idempotent under scrub_secrets
    for t in &c.terminals { if scrub_secrets(&t.command) != t.command || scrub_secrets(&t.env_scrubbed) != t.env_scrubbed { return Err("secret leak in checkpoint".into()); } }
    let expect = hmac_sha256_hex(signing_key, checkpoint_body(&c).as_bytes());
    if !ct_eq(expect.as_bytes(), c.hmac_sha256.as_bytes()) { return Err("checkpoint tampered (hmac mismatch)".into()); }
    if sha256_hex(checkpoint_body(&c).as_bytes()) != c.merkle_sha256 { return Err("checkpoint merkle mismatch".into()); }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*; use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    fn tmp() -> PathBuf { let d = std::env::temp_dir().join(format!("m4-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst))); fs::create_dir_all(&d).unwrap(); d }
    fn key() -> [u8;32] { [7u8;32] }
    #[test] fn unchanged_zero_transfer() {
        let src = tmp(); fs::write(src.join("a.txt"), b"hello").unwrap();
        let mut known = BTreeMap::new(); known.insert("a.txt".into(), sha256_hex(b"hello"));
        let d = compute_encrypted_delta(&src, &known, &key()).unwrap();
        assert!(d.changed_files.is_empty() && d.ciphertext.len() < 20);
    }
    #[test] fn roundtrip_and_tamper() {
        let src = tmp(); fs::write(src.join("a.txt"), b"v1").unwrap();
        let d = compute_encrypted_delta(&src, &BTreeMap::new(), &key()).unwrap();
        let dst = tmp(); let r = apply_encrypted_delta(&dst, &d, &key()).unwrap(); assert_eq!(r.applied_files, vec!["a.txt"]);
        assert!(apply_encrypted_delta(&dst, &d, &[9u8;32]).is_err());
        let mut bad = d.clone(); bad.ciphertext[0] ^= 1; assert!(apply_encrypted_delta(&dst, &bad, &key()).is_err());
    }
    #[test] fn conflict_preserves_both() {
        let src = tmp(); fs::write(src.join("a.txt"), b"remote").unwrap();
        let mut known = BTreeMap::new(); known.insert("a.txt".into(), sha256_hex(b"base"));
        let d = compute_encrypted_delta(&src, &known, &key()).unwrap();
        let dst = tmp(); fs::write(dst.join("a.txt"), b"local-edit").unwrap();
        let r = apply_encrypted_delta(&dst, &d, &key()).unwrap();
        assert_eq!(r.conflicts, vec!["a.txt"]); assert_eq!(fs::read(dst.join("a.txt")).unwrap(), b"local-edit");
        assert_eq!(fs::read(dst.join("a.txt.conflict.local")).unwrap(), b"remote");
    }
    #[test] fn checkpoint_save_verify_0600_scrub() {
        let dir = tmp(); let p = dir.join("cp.json");
        let c = build_checkpoint("c1", 1, vec![], vec![TerminalState{cwd:"/".into(), command:"curl -H 'Bearer abcdefghijklmnop' https://x".into(), env_scrubbed:"token=secret".into()}], vec!["room1".into()], b"signkey");
        assert!(!c.terminals[0].command.contains("abcdefghijklmnop"));
        save_checkpoint(&p, &c, b"signkey").unwrap();
        #[cfg(unix)] { use std::os::unix::fs::PermissionsExt; assert_eq!(fs::metadata(&p).unwrap().permissions().mode() & 0o777, 0o600); }
        assert_eq!(load_and_verify_checkpoint(&p, b"signkey").unwrap(), c);
        assert!(load_and_verify_checkpoint(&p, b"wrong").is_err());
    }
    #[test] fn checkpoint_tamper_fails() {
        let dir = tmp(); let p = dir.join("cp.json");
        let c = build_checkpoint("c1", 1, vec![], vec![], vec![], b"k");
        save_checkpoint(&p, &c, b"k").unwrap();
        let mut v: serde_json::Value = serde_json::from_slice(&fs::read(&p).unwrap()).unwrap(); v["world_gen"] = 99.into();
        fs::write(&p, serde_json::to_vec(&v).unwrap()).unwrap();
        assert!(load_and_verify_checkpoint(&p, b"k").is_err());
    }
    #[test] fn symlink_and_traversal_rejected() {
        let src = tmp(); fs::write(src.join("a"), b"x").unwrap();
        #[cfg(unix)] { std::os::unix::fs::symlink(src.join("a"), src.join("link")).unwrap(); assert!(compute_encrypted_delta(&src, &BTreeMap::new(), &key()).is_err()); }
        assert!(safe_join(&src, "../escape").is_err());
        assert!(safe_join(&src, "/etc/passwd").is_err());
        // Crafted encrypted delta containing a `../` path MUST be rejected on apply.
        let evil_entries = vec![DeltaFileEntry { rel: "../escape.txt".into(), sha256: sha256_hex(b"bad"), bytes: b"bad".to_vec() }];
        let (nonce, ciphertext) = encrypt(&key(), &serde_json::to_vec(&evil_entries).unwrap()).unwrap();
        let evil_delta = EncryptedSyncDelta {
            schema: SCHEMA.into(),
            nonce,
            ciphertext,
            base_hashes: BTreeMap::new(),
            target_merkle_root: String::new(),
            changed_files: vec!["../escape.txt".into()],
            peer: "evil".into(),
        };
        let dst = tmp();
        assert!(apply_encrypted_delta(&dst, &evil_delta, &key()).is_err());
    }
}
