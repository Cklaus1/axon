//! Phase 1 (`axond` v0.1) — Immutable-Generation CoW World Manager & Crash-Safe WAL
//! (`docs/AXON_OS_AI_RSI_SPEC.md` §3.2, `OS-I3`, `OS-I7`).
//!
//! Key Council-hardened guarantees:
//! - **Immutable base generations (`generations/gen_<N>`):** Publishing a new generation
//!   creates `gen_<N+1>` via atomic temp-dir + rename and NEVER mutates `gen_<N>` under
//!   live sibling worlds.
//! - **No writable hardlinks (banned permanently):** Every world fork performs independent
//!   copy-on-write isolation with a strictly per-world `.axon_target` build directory.
//! - **Eval→Mutate→Commit TOCTOU & CAS defense:** `seal` captures a deterministic SHA-256
//!   Merkle root; `publish_generation_cas` re-verifies the Merkle root and performs a
//!   Compare-And-Swap on `expected_base_gen`.
//! - **Barrier rollback & destroy:** Drains and revokes all registered task/broker handles
//!   bound to the world before resetting or deleting its directory.
//! - **Crash-safe WAL (`world_wal.jsonl`):** Replays `current_gen` and monotonic
//!   `budget_high_water` across daemon restarts (never resetting unexpired budgets) and
//!   reconciles/cleans orphaned active `worlds/*` directories.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const TARGET_DIR_NAME: &str = ".axon_target";
const WAL_FILE_NAME: &str = "world_wal.jsonl";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldDiff {
    pub added: Vec<String>,
    pub modified: Vec<String>,
    pub deleted: Vec<String>,
}

impl WorldDiff {
    pub fn all_touched_paths(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.added.len() + self.modified.len() + self.deleted.len());
        out.extend(self.added.iter().cloned());
        out.extend(self.modified.iter().cloned());
        out.extend(self.deleted.iter().cloned());
        out.sort();
        out.dedup();
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SealedSnapshot {
    pub snapshot_id: String,
    pub world_id: String,
    pub base_gen: u64,
    pub merkle_sha256: String,
    pub diff: WorldDiff,
    pub tag: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldHandle {
    pub world_id: String,
    pub base_gen: u64,
    pub work_dir: PathBuf,
    pub target_dir: PathBuf,
    pub session_id: String,
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WalEntry {
    WorldForked {
        world_id: String,
        base_gen: u64,
        session_id: String,
        label: String,
    },
    WorldSealed {
        snapshot_id: String,
        world_id: String,
        base_gen: u64,
        merkle_sha256: String,
        tag: String,
    },
    WorldRolledBack {
        world_id: String,
        revoked_handles: usize,
    },
    WorldDestroyed {
        world_id: String,
        revoked_handles: usize,
        reason: String,
    },
    GenerationPublished {
        new_gen: u64,
        parent_gen: u64,
        snapshot_id: String,
        merkle_sha256: String,
    },
    BudgetHighWater {
        session_id: String,
        total_spent: u64,
    },
}

pub struct WorldManager {
    root_dir: PathBuf,
    wal_path: PathBuf,
    current_gen: u64,
    next_seq: u64,
    active_worlds: HashMap<String, WorldHandle>,
    world_handles: HashMap<String, Vec<String>>,
    snapshots: HashMap<String, SealedSnapshot>,
    budget_high_water: HashMap<String, u64>,
    reconciled_orphans: Vec<String>,
}

impl WorldManager {
    /// Open or initialize a `WorldManager` rooted at `root_dir`.
    /// On reopen after a crash, replays `world_wal.jsonl`, preserves `current_gen` and
    /// monotonic `budget_high_water`, and reconciles/deletes orphaned `worlds/*` dirs.
    pub fn open(root_dir: impl Into<PathBuf>, initial_seed_dir: Option<&Path>) -> io::Result<Self> {
        let root_dir = root_dir.into();
        let gens_dir = root_dir.join("generations");
        let worlds_dir = root_dir.join("worlds");
        fs::create_dir_all(&gens_dir)?;
        fs::create_dir_all(&worlds_dir)?;

        let wal_path = root_dir.join(WAL_FILE_NAME);
        let mut current_gen = 0u64;
        let mut next_seq = 1u64;
        let mut budget_high_water: HashMap<String, u64> = HashMap::new();
        let mut wal_live_worlds: HashSet<String> = HashSet::new();

        if wal_path.is_file() {
            let file = fs::File::open(&wal_path)?;
            for line in BufReader::new(file).lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let entry: WalEntry = serde_json::from_str(&line).map_err(|e| {
                    io::Error::new(io::ErrorKind::InvalidData, format!("corrupt world WAL: {e}"))
                })?;
                next_seq = next_seq.saturating_add(1);
                match entry {
                    WalEntry::WorldForked { world_id, .. } => {
                        wal_live_worlds.insert(world_id);
                    }
                    WalEntry::WorldDestroyed { world_id, .. } => {
                        wal_live_worlds.remove(&world_id);
                    }
                    WalEntry::GenerationPublished { new_gen, .. } => {
                        if new_gen > current_gen {
                            current_gen = new_gen;
                        }
                    }
                    WalEntry::BudgetHighWater { session_id, total_spent } => {
                        let slot = budget_high_water.entry(session_id).or_insert(0);
                        if total_spent > *slot {
                            *slot = total_spent;
                        }
                    }
                    WalEntry::WorldSealed { .. } | WalEntry::WorldRolledBack { .. } => {}
                }
            }
        }

        // Remove any incomplete temporary generation staging directories from prior crash.
        for ent in fs::read_dir(&gens_dir)? {
            let ent = ent?;
            if let Some(name) = ent.file_name().to_str() {
                if name.starts_with(".tmp_gen_") {
                    let _ = fs::remove_dir_all(ent.path());
                }
            }
        }

        // Materialize immutable `generations/gen_0` if absent.
        let gen0_dir = gens_dir.join("gen_0");
        if !gen0_dir.exists() {
            let tmp_gen0 = gens_dir.join(format!(".tmp_gen_0_{}", std::process::id()));
            let _ = fs::remove_dir_all(&tmp_gen0);
            fs::create_dir_all(&tmp_gen0)?;
            if let Some(seed) = initial_seed_dir {
                copy_tree_independent(seed, &tmp_gen0)?;
            }
            fs::rename(&tmp_gen0, &gen0_dir)?;
        }

        let mut mgr = Self {
            root_dir,
            wal_path,
            current_gen,
            next_seq,
            active_worlds: HashMap::new(),
            world_handles: HashMap::new(),
            snapshots: HashMap::new(),
            budget_high_water,
            reconciled_orphans: Vec::new(),
        };

        // Reconcile orphaned world directories left behind by a prior daemon crash.
        let mut orphan_ids: BTreeMap<String, PathBuf> = BTreeMap::new();
        for wid in wal_live_worlds {
            orphan_ids.insert(wid.clone(), worlds_dir.join(&wid));
        }
        for ent in fs::read_dir(&worlds_dir)? {
            let ent = ent?;
            if let Some(name) = ent.file_name().to_str() {
                orphan_ids.entry(name.to_string()).or_insert_with(|| ent.path());
            }
        }
        for (wid, path) in orphan_ids {
            if path.exists() {
                fs::remove_dir_all(&path)?;
            }
            mgr.append_wal(&WalEntry::WorldDestroyed {
                world_id: wid.clone(),
                revoked_handles: 0,
                reason: "crash_orphan_reconciled".into(),
            })?;
            mgr.reconciled_orphans.push(wid);
        }

        Ok(mgr)
    }

    pub fn current_gen(&self) -> u64 {
        self.current_gen
    }

    pub fn gen_dir(&self, gen: u64) -> PathBuf {
        self.root_dir.join("generations").join(format!("gen_{gen}"))
    }

    pub fn reconciled_orphans(&self) -> &[String] {
        &self.reconciled_orphans
    }

    pub fn get_snapshot(&self, snapshot_id: &str) -> Option<&SealedSnapshot> {
        self.snapshots.get(snapshot_id)
    }

    pub fn get_world(&self, world_id: &str) -> Option<&WorldHandle> {
        self.active_worlds.get(world_id)
    }

    /// Fork a speculative world from immutable `base_gen` via independent byte copy
    /// (zero writable hardlinks) with a dedicated per-world `.axon_target` build cache.
    pub fn fork(
        &mut self,
        base_gen: u64,
        label: &str,
        session_id: &str,
    ) -> Result<WorldHandle, String> {
        let base_dir = self.gen_dir(base_gen);
        if !base_dir.is_dir() {
            return Err(format!("base generation gen_{base_gen} does not exist"));
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        let safe_label: String = label
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .take(32)
            .collect();
        let world_id = format!("w_{seq}_{safe_label}");
        let work_dir = self.root_dir.join("worlds").join(&world_id);
        let target_dir = work_dir.join(TARGET_DIR_NAME);

        copy_tree_independent(&base_dir, &work_dir).map_err(|e| format!("fork copy failed: {e}"))?;
        fs::create_dir_all(&target_dir).map_err(|e| format!("create target_dir failed: {e}"))?;

        let handle = WorldHandle {
            world_id: world_id.clone(),
            base_gen,
            work_dir,
            target_dir,
            session_id: session_id.to_string(),
            label: label.to_string(),
        };
        self.append_wal(&WalEntry::WorldForked {
            world_id: world_id.clone(),
            base_gen,
            session_id: session_id.to_string(),
            label: label.to_string(),
        })
        .map_err(|e| format!("WAL append failed: {e}"))?;
        self.active_worlds.insert(world_id.clone(), handle.clone());
        self.world_handles.insert(world_id, Vec::new());
        Ok(handle)
    }

    /// Register a task or broker handle attached to `world_id` so barrier `rollback`/`destroy`
    /// revokes it before mutating or removing the world directory.
    pub fn register_world_handle(&mut self, world_id: &str, handle_id: &str) -> Result<(), String> {
        let list = self
            .world_handles
            .get_mut(world_id)
            .ok_or_else(|| format!("unknown active world `{world_id}`"))?;
        list.push(handle_id.to_string());
        Ok(())
    }

    pub fn active_world_handles(&self, world_id: &str) -> usize {
        self.world_handles.get(world_id).map(|v| v.len()).unwrap_or(0)
    }

    /// Seal a world into an immutable content-addressed `SealedSnapshot` with Merkle SHA-256
    /// and structured diff against its immutable `base_gen`.
    pub fn seal(&mut self, world_id: &str, tag: &str) -> Result<SealedSnapshot, String> {
        let world = self
            .active_worlds
            .get(world_id)
            .cloned()
            .ok_or_else(|| format!("cannot seal unknown or destroyed world `{world_id}`"))?;
        let base_dir = self.gen_dir(world.base_gen);
        let base_map = scan_tree_hashes(&base_dir).map_err(|e| format!("scan base failed: {e}"))?;
        let work_map =
            scan_tree_hashes(&world.work_dir).map_err(|e| format!("scan world failed: {e}"))?;

        let merkle_sha256 = merkle_of_hash_map(&work_map);
        let diff = diff_hash_maps(&base_map, &work_map);

        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        let snapshot_id = format!("snap_{seq}_{}", &merkle_sha256[..12]);
        let snap = SealedSnapshot {
            snapshot_id: snapshot_id.clone(),
            world_id: world.world_id.clone(),
            base_gen: world.base_gen,
            merkle_sha256: merkle_sha256.clone(),
            diff,
            tag: tag.to_string(),
        };

        self.append_wal(&WalEntry::WorldSealed {
            snapshot_id: snapshot_id.clone(),
            world_id: world.world_id,
            base_gen: world.base_gen,
            merkle_sha256,
            tag: tag.to_string(),
        })
        .map_err(|e| format!("WAL append failed: {e}"))?;
        self.snapshots.insert(snapshot_id, snap.clone());
        Ok(snap)
    }

    /// Barrier rollback: revokes all active handles bound to `world_id` and resets `work_dir`
    /// cleanly from its immutable `base_gen`.
    pub fn rollback(&mut self, world_id: &str) -> Result<usize, String> {
        let world = self
            .active_worlds
            .get(world_id)
            .cloned()
            .ok_or_else(|| format!("cannot rollback unknown world `{world_id}`"))?;
        let revoked = self.world_handles.get_mut(world_id).map(|v| {
            let n = v.len();
            v.clear();
            n
        }).unwrap_or(0);

        if world.work_dir.exists() {
            fs::remove_dir_all(&world.work_dir).map_err(|e| format!("rollback clean failed: {e}"))?;
        }
        let base_dir = self.gen_dir(world.base_gen);
        copy_tree_independent(&base_dir, &world.work_dir)
            .map_err(|e| format!("rollback restore failed: {e}"))?;
        fs::create_dir_all(&world.target_dir)
            .map_err(|e| format!("rollback target_dir failed: {e}"))?;

        self.append_wal(&WalEntry::WorldRolledBack {
            world_id: world_id.to_string(),
            revoked_handles: revoked,
        })
        .map_err(|e| format!("WAL append failed: {e}"))?;
        Ok(revoked)
    }

    /// Barrier destroy: revokes all active handles, deletes `worlds/<world_id>`, and logs WAL.
    pub fn destroy(&mut self, world_id: &str) -> Result<usize, String> {
        let world = self
            .active_worlds
            .remove(world_id)
            .ok_or_else(|| format!("cannot destroy unknown world `{world_id}`"))?;
        let revoked = self.world_handles.remove(world_id).map(|v| v.len()).unwrap_or(0);
        if world.work_dir.exists() {
            fs::remove_dir_all(&world.work_dir).map_err(|e| format!("destroy remove failed: {e}"))?;
        }
        self.append_wal(&WalEntry::WorldDestroyed {
            world_id: world_id.to_string(),
            revoked_handles: revoked,
            reason: "explicit_destroy".into(),
        })
        .map_err(|e| format!("WAL append failed: {e}"))?;
        Ok(revoked)
    }

    /// Single atomic Compare-And-Swap publication of a sealed snapshot into a brand-new
    /// immutable generation `gen_{current+1}` (leaving `gen_{expected_base_gen}` and all live
    /// sibling worlds untouched!). Re-verifies the Merkle root to defeat eval→mutate→commit TOCTOU.
    pub fn publish_generation_cas(
        &mut self,
        expected_base_gen: u64,
        snapshot_id: &str,
    ) -> Result<u64, String> {
        let snap = self
            .snapshots
            .get(snapshot_id)
            .cloned()
            .ok_or_else(|| format!("unknown snapshot `{snapshot_id}`"))?;
        if self.current_gen != expected_base_gen || snap.base_gen != expected_base_gen {
            return Err(format!(
                "StaleBase: current_gen={}, expected_base_gen={}, snapshot.base_gen={}",
                self.current_gen, expected_base_gen, snap.base_gen
            ));
        }
        let world = self
            .active_worlds
            .get(&snap.world_id)
            .cloned()
            .ok_or_else(|| format!("snapshot world `{}` is no longer active", snap.world_id))?;

        // Re-verify live Merkle digest before copying -> defeats post-seal TOCTOU tampering!
        let live_map =
            scan_tree_hashes(&world.work_dir).map_err(|e| format!("re-scan world failed: {e}"))?;
        let live_merkle = merkle_of_hash_map(&live_map);
        if live_merkle != snap.merkle_sha256 {
            return Err(format!(
                "ToctouMismatch: world `{}` mutated after seal (sealed={}, live={})",
                snap.world_id, snap.merkle_sha256, live_merkle
            ));
        }

        let next_gen = self.current_gen.checked_add(1).ok_or_else(|| "gen overflow".to_string())?;
        let gens_dir = self.root_dir.join("generations");
        let tmp_next = gens_dir.join(format!(".tmp_gen_{next_gen}_{}", std::process::id()));
        let final_next = self.gen_dir(next_gen);
        let _ = fs::remove_dir_all(&tmp_next);
        copy_tree_independent(&world.work_dir, &tmp_next)
            .map_err(|e| format!("publish copy failed: {e}"))?;
        // Verify copied staging tree matches sealed Merkle digest before atomic rename.
        let staged_map =
            scan_tree_hashes(&tmp_next).map_err(|e| format!("staged scan failed: {e}"))?;
        if merkle_of_hash_map(&staged_map) != snap.merkle_sha256 {
            let _ = fs::remove_dir_all(&tmp_next);
            return Err("ToctouMismatch: concurrent modification detected during staging copy".into());
        }
        fs::rename(&tmp_next, &final_next).map_err(|e| format!("publish rename failed: {e}"))?;

        self.append_wal(&WalEntry::GenerationPublished {
            new_gen: next_gen,
            parent_gen: expected_base_gen,
            snapshot_id: snapshot_id.to_string(),
            merkle_sha256: snap.merkle_sha256,
        })
        .map_err(|e| format!("WAL append failed: {e}"))?;
        self.current_gen = next_gen;
        Ok(next_gen)
    }

    /// Record monotonic budget consumption in the Layer-0 WAL so daemon restart never resets budgets.
    pub fn record_budget_spent(&mut self, session_id: &str, delta: u64) -> io::Result<u64> {
        let total = self
            .budget_high_water
            .get(session_id)
            .copied()
            .unwrap_or(0)
            .saturating_add(delta);
        self.append_wal(&WalEntry::BudgetHighWater {
            session_id: session_id.to_string(),
            total_spent: total,
        })?;
        self.budget_high_water.insert(session_id.to_string(), total);
        Ok(total)
    }

    pub fn budget_spent(&self, session_id: &str) -> u64 {
        self.budget_high_water.get(session_id).copied().unwrap_or(0)
    }

    fn append_wal(&self, entry: &WalEntry) -> io::Result<()> {
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.wal_path)?;
        let line = serde_json::to_string(entry)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        writeln!(f, "{line}")?;
        f.sync_data()?;
        Ok(())
    }
}

/// Copy a single file using FICLONE reflink CoW on Linux, falling back to byte copy.
///
/// On Linux with a reflink-capable filesystem (Btrfs, XFS, APFS via fuse), this issues
/// `FICLONE` ioctl which creates a copy-on-write clone at zero extra disk cost.
/// If the filesystem doesn't support reflinks, falls back to `fs::copy`.
/// NEVER creates hardlinks — enforces `OS-I3` (independent byte isolation).
///
/// Returns `Ok(true)` if a reflink clone was created, `Ok(false)` if byte-copied.
pub fn copy_file_reflink_or_copy(src: &Path, dst: &Path) -> io::Result<bool> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;

        // Open source read-only
        let src_file = File::open(src)?;
        let src_fd = src_file.as_raw_fd();

        // Create destination read-write
        let dst_file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(dst)?;
        let dst_fd = dst_file.as_raw_fd();

        // Linux FICLONE ioctl number: _IOW(0x94, 0x09, int) = 0x4004_9409
        const FICLONE: libc::c_ulong = 0x4004_9409;

        let rc: libc::c_long = unsafe { libc::syscall(libc::SYS_ioctl, dst_fd, FICLONE, src_fd) };

        if rc == 0 {
            // Reflink clone succeeded: copy permissions from source
            let src_meta = fs::metadata(src)?;
            fs::set_permissions(dst, src_meta.permissions())?;
            // Close both files cleanly (drop handles)
            drop(dst_file);
            drop(src_file);
            return Ok(true);
        }

        // FICLONE failed (e.g. not a reflink-capable fs): close dst, remove partial, fall back
        drop(dst_file);
        drop(src_file);
        let _ = fs::remove_file(dst); // Clean up empty/partial file from failed FICLONE

        // Fall back to independent byte copy
        fs::copy(src, dst)?;
        return Ok(false);
    }

    // Non-Linux: always fall back to byte copy
    #[cfg(not(target_os = "linux"))]
    {
        fs::copy(src, dst)?;
        Ok(false)
    }
}

/// Independent byte-copy tree replication (NEVER uses hardlinks — enforces `OS-I3`).
/// Uses FICLONE reflink CoW on Linux where available for zero-copy file duplication.
fn copy_tree_independent(src: &Path, dst: &Path) -> io::Result<()> {
    fs::create_dir_all(dst)?;
    if !src.exists() {
        return Ok(());
    }
    for ent in fs::read_dir(src)? {
        let ent = ent?;
        let name = ent.file_name();
        if name.to_str() == Some(TARGET_DIR_NAME) {
            continue;
        }
        let src_path = ent.path();
        let dst_path = dst.join(&name);
        let meta = fs::symlink_metadata(&src_path)?;
        if meta.file_type().is_symlink() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("symlinks are forbidden inside CoW worlds: {}", src_path.display()),
            ));
        }
        if meta.is_dir() {
            copy_tree_independent(&src_path, &dst_path)?;
        } else if meta.is_file() {
            copy_file_reflink_or_copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn scan_tree_hashes(root: &Path) -> io::Result<BTreeMap<String, String>> {
    let mut out = BTreeMap::new();
    fn walk(base: &Path, cur: &Path, out: &mut BTreeMap<String, String>) -> io::Result<()> {
        if !cur.exists() {
            return Ok(());
        }
        for ent in fs::read_dir(cur)? {
            let ent = ent?;
            let name = ent.file_name();
            if name.to_str() == Some(TARGET_DIR_NAME) {
                continue;
            }
            let p = ent.path();
            let meta = fs::symlink_metadata(&p)?;
            if meta.file_type().is_symlink() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("symlinks are forbidden inside CoW worlds: {}", p.display()),
                ));
            }
            if meta.is_dir() {
                walk(base, &p, out)?;
            } else if meta.is_file() {
                let rel = p
                    .strip_prefix(base)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .replace('\\', "/");
                let bytes = fs::read(&p)?;
                out.insert(rel, sha256_hex(&bytes));
            }
        }
        Ok(())
    }
    walk(root, root, &mut out)?;
    Ok(out)
}

fn merkle_of_hash_map(map: &BTreeMap<String, String>) -> String {
    let mut h = Sha256::new();
    for (rel, digest) in map {
        h.update((rel.len() as u64).to_le_bytes());
        h.update(rel.as_bytes());
        h.update(b":");
        h.update(digest.as_bytes());
        h.update(b"\n");
    }
    let d = h.finalize();
    let mut out = String::with_capacity(d.len() * 2);
    for b in d {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn diff_hash_maps(
    base: &BTreeMap<String, String>,
    work: &BTreeMap<String, String>,
) -> WorldDiff {
    let mut added = Vec::new();
    let mut modified = Vec::new();
    let mut deleted = Vec::new();
    for (k, v) in work {
        match base.get(k) {
            None => added.push(k.clone()),
            Some(bv) if bv != v => modified.push(k.clone()),
            Some(_) => {}
        }
    }
    for k in base.keys() {
        if !work.contains_key(k) {
            deleted.push(k.clone());
        }
    }
    WorldDiff { added, modified, deleted }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wave_os1_immutable_gen_cow_cas_toctou_and_wal_recovery() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_os1_{pid}"));
        let seed = tmp.join("seed");
        let root = tmp.join("axond_root");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(seed.join("src")).unwrap();
        fs::write(seed.join("src/main.ax"), "fn main() -> i64 { 1 }\n").unwrap();

        let mut mgr = WorldManager::open(&root, Some(&seed)).expect("open manager");
        assert_eq!(mgr.current_gen(), 0);

        // 1. Fork two sibling worlds A and B from gen_0; verify genuine CoW isolation
        let wa = mgr.fork(0, "cand_a", "sess_1").expect("fork A");
        let wb = mgr.fork(0, "cand_b", "sess_2").expect("fork B");
        assert!(wa.target_dir.is_dir() && wb.target_dir.is_dir());
        assert_ne!(wa.target_dir, wb.target_dir);

        fs::write(wa.work_dir.join("src/main.ax"), "fn main() -> i64 { 42 }\n").unwrap();
        fs::write(wa.work_dir.join("src/new.ax"), "// added\n").unwrap();
        // gen_0 and sibling B must remain completely unmodified (no hardlink leak!)
        assert_eq!(
            fs::read_to_string(mgr.gen_dir(0).join("src/main.ax")).unwrap(),
            "fn main() -> i64 { 1 }\n"
        );
        assert_eq!(
            fs::read_to_string(wb.work_dir.join("src/main.ax")).unwrap(),
            "fn main() -> i64 { 1 }\n"
        );

        // 2. Seal A -> tamper after seal -> CAS publish MUST fail closed (ToctouMismatch)
        let snap_a1 = mgr.seal(&wa.world_id, "v1").expect("seal A");
        assert_eq!(snap_a1.diff.added, vec!["src/new.ax"]);
        assert_eq!(snap_a1.diff.modified, vec!["src/main.ax"]);
        fs::write(wa.work_dir.join("src/main.ax"), "fn main() -> i64 { 999 }\n").unwrap();
        let err_toctou = mgr.publish_generation_cas(0, &snap_a1.snapshot_id).unwrap_err();
        assert!(err_toctou.starts_with("ToctouMismatch"), "got: {err_toctou}");

        // 3. Re-seal A and publish gen_1 via CAS -> gen_0 stays intact; sibling B gets StaleBase
        let snap_a2 = mgr.seal(&wa.world_id, "v2").expect("re-seal A");
        let gen1 = mgr.publish_generation_cas(0, &snap_a2.snapshot_id).expect("publish gen_1");
        assert_eq!(gen1, 1);
        assert_eq!(mgr.current_gen(), 1);
        assert_eq!(
            fs::read_to_string(mgr.gen_dir(0).join("src/main.ax")).unwrap(),
            "fn main() -> i64 { 1 }\n",
            "gen_0 must remain immutable under live sibling B"
        );
        assert_eq!(
            fs::read_to_string(mgr.gen_dir(1).join("src/main.ax")).unwrap(),
            "fn main() -> i64 { 999 }\n"
        );

        fs::write(wb.work_dir.join("src/main.ax"), "fn main() -> i64 { 7 }\n").unwrap();
        let snap_b = mgr.seal(&wb.world_id, "b1").expect("seal B");
        let err_stale = mgr.publish_generation_cas(0, &snap_b.snapshot_id).unwrap_err();
        assert!(err_stale.starts_with("StaleBase"), "got: {err_stale}");

        // 4. Barrier rollback revokes registered handles and restores gen_0
        mgr.register_world_handle(&wb.world_id, "task_b_1").unwrap();
        mgr.register_world_handle(&wb.world_id, "broker_b_2").unwrap();
        assert_eq!(mgr.active_world_handles(&wb.world_id), 2);
        let revoked = mgr.rollback(&wb.world_id).expect("rollback B");
        assert_eq!(revoked, 2);
        assert_eq!(mgr.active_world_handles(&wb.world_id), 0);
        assert_eq!(
            fs::read_to_string(wb.work_dir.join("src/main.ax")).unwrap(),
            "fn main() -> i64 { 1 }\n"
        );

        // 5. Record budget spending + fork orphan world C -> simulate crash & reopen WAL
        assert_eq!(mgr.record_budget_spent("sess_1", 42).unwrap(), 42);
        let wc = mgr.fork(1, "orphan_c", "sess_3").expect("fork C");
        let wc_dir = wc.work_dir.clone();
        assert!(wc_dir.is_dir());
        drop(mgr);

        let mgr2 = WorldManager::open(&root, None).expect("reopen after crash");
        assert_eq!(mgr2.current_gen(), 1, "WAL must preserve current_gen");
        assert_eq!(mgr2.budget_spent("sess_1"), 42, "WAL must NOT reset unexpired budget");
        assert!(!wc_dir.exists(), "orphan world dir must be reconciled and deleted on startup");
        assert!(mgr2.reconciled_orphans().contains(&wc.world_id));

        let _ = fs::remove_dir_all(&tmp);
    }
}
