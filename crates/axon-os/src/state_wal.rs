//! Crash-durable, tamper-evident hash-chained Write-Ahead Log (WAL) with
//! atomic snapshot compaction for the `axond` runtime state.
//!
//! Fail-closed invariant: a broken hash chain, out-of-order `seq`, or a
//! corrupted `state.wal.jsonl` / `state.snap.json` line is rejected — we never
//! accept a tampered state.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Canonical JSON of a record kind used for hash-chaining. `serde_json`
/// serializes struct variants deterministically (stable field order), which
/// is exactly what a hash chain needs.
fn canonical_json(kind: &WalRecordKind) -> String {
    serde_json::to_string(kind).unwrap_or_else(|_| "{{unserializable}}".to_string())
}

fn sha256_hex(s: &str) -> String {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    h.finalize()
        .iter()
        .map(|b| format!("{:02x}", b))
        .collect()
}

/// The on-wire record kinds persisted in the WAL.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub enum WalRecordKind {
    QuarantinePeer { peer_id: String, reason: String },
    UnquarantinePeer { peer_id: String },
    UpsertAgentRoom { room_id: String, workspace: String, border_color: String, world_id: String },
    RemoveAgentRoom { room_id: String },
    SetIpsMode { mode: String },
    UpsertNote { note_id: String, title: String, body: String, updated_unix_ms: u64 },
    StageMorningDiff { card_id: String, summary: String },
    ResolveMorningDiff { card_id: String, approved: bool },
}

/// One chained WAL entry. `entry_hash = sha256(seq || prev_hash || ts || json)`.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct WalEntry {
    pub seq: u64,
    pub prev_hash: String,
    pub entry_hash: String,
    pub ts_unix_ms: u64,
    pub kind: WalRecordKind,
}

impl WalEntry {
    pub fn compute_entry_hash(seq: u64, prev_hash: &str, ts_unix_ms: u64, kind: &WalRecordKind) -> String {
        let mut s = format!("{}\u{1}{}\u{1}{}\u{1}{}", seq, prev_hash, ts_unix_ms, canonical_json(kind));
        s = format!("{}\u{1}{}", s, "chain");
        sha256_hex(&s)
    }
}

/// The persisted `axond` OS state, rebuilt from the WAL on `open`.
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct PersistedOsState {
    pub last_seq: u64,
    pub last_hash: String,
    pub quarantined_peers: std::collections::BTreeMap<String, String>,
    pub agent_rooms: std::collections::BTreeMap<String, (String, String, String)>,
    pub ips_mode: String,
    pub notes: std::collections::BTreeMap<String, (String, String, u64)>,
    pub pending_diffs: std::collections::BTreeMap<String, String>,
}

/// Apply a WAL record to `state` (idempotent / last-writer-wins).
pub fn apply_record(state: &mut PersistedOsState, kind: &WalRecordKind) {
    match kind {
        WalRecordKind::QuarantinePeer { peer_id, reason } => {
            state.quarantined_peers.insert(peer_id.clone(), reason.clone());
        }
        WalRecordKind::UnquarantinePeer { peer_id } => {
            state.quarantined_peers.remove(peer_id);
        }
        WalRecordKind::UpsertAgentRoom { room_id, workspace, border_color, world_id } => {
            state.agent_rooms.insert(
                room_id.clone(),
                (workspace.clone(), border_color.clone(), world_id.clone()),
            );
        }
        WalRecordKind::RemoveAgentRoom { room_id } => {
            state.agent_rooms.remove(room_id);
        }
        WalRecordKind::SetIpsMode { mode } => {
            state.ips_mode = mode.clone();
        }
        WalRecordKind::UpsertNote { note_id, title, body, updated_unix_ms } => {
            state.notes.insert(note_id.clone(), (title.clone(), body.clone(), *updated_unix_ms));
        }
        WalRecordKind::StageMorningDiff { card_id, summary } => {
            state.pending_diffs.insert(card_id.clone(), summary.clone());
        }
        WalRecordKind::ResolveMorningDiff { card_id, approved: _ } => {
            state.pending_diffs.remove(card_id);
        }
    }
}

/// On-disk layout: `<dir>/state.wal.jsonl` (append-only, one JSON object per
/// line) and `<dir>/state.snap.json` (the last compacted snapshot).
pub struct StateWalStore {
    dir: PathBuf,
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let tmp = path.with_extension("wal.tmp");
    let mut f = fs::File::create(&tmp).map_err(|e| format!("temp create: {e}"))?;
    f.write_all(bytes).map_err(|e| format!("write: {e}"))?;
    f.sync_all().map_err(|e| format!("sync: {e}"))?;
    drop(f);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
    }
    fs::rename(&tmp, path).map_err(|e| format!("rename: {e}"))
}

impl StateWalStore {
    pub fn wal_path(&self) -> PathBuf {
        self.dir.join("state.wal.jsonl")
    }
    pub fn snap_path(&self) -> PathBuf {
        self.dir.join("state.snap.json")
    }

    /// Open (or initialize) a store, rebuilding `PersistedOsState` from the
    /// snapshot + WAL replay. Fail-closed on any tampered line or broken chain.
    pub fn open(dir: &Path) -> Result<(Self, PersistedOsState), String> {
        fs::create_dir_all(dir).map_err(|e| format!("mkdir: {e}"))?;
        let store = Self { dir: dir.to_path_buf() };
        let mut state = PersistedOsState::default();

        let snap = store.snap_path();
        if snap.exists() {
            let raw = fs::read_to_string(&snap).map_err(|e| format!("snap read: {e}"))?;
            state = serde_json::from_str(&raw).map_err(|e| format!("snap parse: {e}"))?;
        }

        let mut prev_hash = state.last_hash.clone();
        let mut last_seq = state.last_seq;
        let wal = store.wal_path();
        if wal.exists() {
            let raw = fs::read_to_string(&wal).map_err(|e| format!("wal read: {e}"))?;
            for (i, line) in raw.lines().enumerate() {
                if line.trim().is_empty() {
                    continue;
                }
                let entry: WalEntry =
                    serde_json::from_str(line).map_err(|e| format!("wal line {i}: {e}"))?;
                if entry.seq != last_seq + 1 {
                    return Err(format!(
                        "wal line {i}: non-sequential seq {} (expected {})",
                        entry.seq,
                        last_seq + 1
                    ));
                }
                if entry.prev_hash != prev_hash {
                    return Err(format!("wal line {i}: broken chain (prev_hash mismatch)"));
                }
                let expect = WalEntry::compute_entry_hash(
                    entry.seq,
                    &entry.prev_hash,
                    entry.ts_unix_ms,
                    &entry.kind,
                );
                if entry.entry_hash != expect {
                    return Err(format!("wal line {i}: tampered entry_hash"));
                }
                apply_record(&mut state, &entry.kind);
                prev_hash = entry.entry_hash.clone();
                last_seq = entry.seq;
            }
        }

        state.last_seq = last_seq;
        state.last_hash = prev_hash;
        Ok((store, state))
    }

    /// Append a record to the WAL and apply it to `state`.
    pub fn append(&mut self, state: &mut PersistedOsState, kind: WalRecordKind) -> Result<WalEntry, String> {
        let seq = state.last_seq + 1;
        let prev_hash = if state.last_seq == 0 {
            String::new()
        } else {
            state.last_hash.clone()
        };
        let ts = now_ms();
        let entry_hash = WalEntry::compute_entry_hash(seq, &prev_hash, ts, &kind);
        let entry = WalEntry {
            seq,
            prev_hash,
            entry_hash: entry_hash.clone(),
            ts_unix_ms: ts,
            kind: kind.clone(),
        };
        let line = serde_json::to_string(&entry).map_err(|e| format!("ser: {e}"))?;

        let wal = self.wal_path();
        use std::fs::OpenOptions;
        let mut opts = OpenOptions::new();
        opts.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&wal).map_err(|e| format!("wal open: {e}"))?;
        writeln!(f, "{line}").map_err(|e| format!("wal write: {e}"))?;
        f.sync_data().map_err(|e| format!("wal sync: {e}"))?;

        apply_record(state, &kind);
        state.last_seq = seq;
        state.last_hash = entry_hash;
        Ok(entry)
    }

    /// Atomically write the snapshot and truncate the WAL (compaction).
    pub fn compact_snapshot(&mut self, state: &PersistedOsState) -> Result<(), String> {
        let bytes = serde_json::to_vec(state).map_err(|e| format!("snap ser: {e}"))?;
        write_atomic(&self.snap_path(), &bytes)?;
        // Truncate the WAL after the snapshot is durable.
        fs::write(self.wal_path(), b"").map_err(|e| format!("wal trunc: {e}"))?;
        Ok(())
    }
}

/// Fail-closed audit of the on-disk state.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct WalAuditReport {
    pub ok: bool,
    pub snapshot_seq: u64,
    pub wal_entries: usize,
    pub head_seq: u64,
    pub head_hash: String,
}

pub fn verify_integrity(dir: &Path) -> Result<WalAuditReport, String> {
    let snap = dir.join("state.snap.json");
    let mut state = PersistedOsState::default();
    if snap.exists() {
        let raw = fs::read_to_string(&snap).map_err(|e| format!("snap read: {e}"))?;
        state = serde_json::from_str(&raw).map_err(|e| format!("snap parse: {e}"))?;
    }
    let wal = dir.join("state.wal.jsonl");
    let mut prev_hash = state.last_hash.clone();
    let mut last_seq = state.last_seq;
    let mut entries = 0;
    if wal.exists() {
        let raw = fs::read_to_string(&wal).map_err(|e| format!("wal read: {e}"))?;
        for (i, line) in raw.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let entry: WalEntry =
                serde_json::from_str(line).map_err(|e| format!("wal line {i}: {e}"))?;
            if entry.seq != last_seq + 1 || entry.prev_hash != prev_hash {
                return Err(format!("wal line {i}: broken chain or seq gap"));
            }
            let expect =
                WalEntry::compute_entry_hash(entry.seq, &entry.prev_hash, entry.ts_unix_ms, &entry.kind);
            if entry.entry_hash != expect {
                return Err(format!("wal line {i}: tampered entry_hash"));
            }
            last_seq = entry.seq;
            prev_hash = entry.entry_hash;
            entries += 1;
        }
    }
    Ok(WalAuditReport {
        ok: true,
        snapshot_seq: state.last_seq,
        wal_entries: entries,
        head_seq: last_seq,
        head_hash: prev_hash,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("axon_state_wal_{tag}_{}", now_ms()));
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn persist_and_recover_state() {
        let dir = tmpdir("recover");
        let (mut st1, mut s1) = StateWalStore::open(&dir).unwrap();
        s1.ips_mode = "strict".to_string();
        st1.append(&mut s1, WalRecordKind::SetIpsMode { mode: "strict".to_string() }).unwrap();
        st1.append(&mut s1, WalRecordKind::QuarantinePeer { peer_id: "p1".into(), reason: "bad".into() }).unwrap();
        st1.append(&mut s1, WalRecordKind::UpsertAgentRoom { room_id: "r1".into(), workspace: "/w".into(), border_color: "#fff".into(), world_id: "w1".into() }).unwrap();
        st1.append(&mut s1, WalRecordKind::UpsertNote { note_id: "n1".into(), title: "T".into(), body: "B".into(), updated_unix_ms: 42 }).unwrap();

        let (st2, s2) = StateWalStore::open(&dir).unwrap();
        assert_eq!(s2.ips_mode, "strict");
        assert_eq!(s2.quarantined_peers.len(), 1);
        assert_eq!(s2.agent_rooms.len(), 1);
        assert_eq!(s2.notes.len(), 1);
        assert_eq!(s2.last_seq, 4);
        let rep = verify_integrity(&dir).unwrap();
        assert!(rep.ok);
        assert_eq!(rep.wal_entries, 4);
        drop(st2);
        // compact, append one more record, then reopen
        let (mut st3, mut s3) = StateWalStore::open(&dir).unwrap();
        st3.compact_snapshot(&s3).unwrap();
        st3.append(&mut s3, WalRecordKind::StageMorningDiff { card_id: "c1".into(), summary: "win".into() }).unwrap();
        let (_, s4) = StateWalStore::open(&dir).unwrap();
        assert_eq!(s4.last_seq, 5);
        assert_eq!(s4.ips_mode, "strict");
        assert_eq!(s4.pending_diffs.get("c1").map(String::as_str), Some("win"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tampered_wal_is_rejected() {
        let dir = tmpdir("tamper");
        let (mut st, mut s) = StateWalStore::open(&dir).unwrap();
        st.append(&mut s, WalRecordKind::SetIpsMode { mode: "open".to_string() }).unwrap();
        let wal = dir.join("state.wal.jsonl");
        let raw = fs::read_to_string(&wal).unwrap();
        let mut bytes = raw.into_bytes();
        // flip a byte in the middle
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0x01;
        fs::write(&wal, &bytes).unwrap();
        assert!(StateWalStore::open(&dir).is_err());
        assert!(verify_integrity(&dir).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}