//! Incremental compilation cache for the Axon compiler (`axon build`).
//!
//! Cache files (`.axc`) live in `~/.cache/axon/` by default.  Each entry is
//! keyed by a SHA-256 digest over (source and imported-module bytes, target,
//! opt level, artifact kind, compiler identity) and stores the hosted
//! program's relocatable OBJECT after the opt-level IR pipeline and the
//! backend, so a hit only links (AX-34). The compiler identity
//! ([`compiler_digest`]) is a digest of the running compiler EXECUTABLE, so
//! any rebuilt compiler — committed or not — misses every older entry.
//!
//! Format of a `.axc` file (format version 2):
//! ```text
//! [0..8]       magic bytes  b"AXONCACH"
//! [8..12]      format version (u32 LE) = 2
//! [12..16]     compiler identity length  (u32 LE)
//! [16..N]      compiler identity (UTF-8, no NUL)
//! [N]          flags: bit 0 = the object links the AI runtime; others 0
//! [N+1..N+9]   object length (u64 LE)
//! [N+9..N+41]  SHA-256 of the object
//! [N+41..]     the relocatable object
//! ```
//!
//! Version 1 stored pre-optimisation LLVM bitcode with no format field; its
//! bytes 8..12 hold the identity length, never 2, so a v1 entry reads as
//! unusable and is rebuilt. An object is linked as-is, with nothing to reject
//! a damaged one before the linker (or the program) does, so the checksum is
//! what makes a truncated or bit-flipped entry a rebuild instead of a binary.

use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

// ── Magic / header ────────────────────────────────────────────────────────────

const MAGIC: &[u8; 8] = b"AXONCACH";

/// Bump whenever the entry layout or the meaning of its payload changes.
const FORMAT_VERSION: u32 = 2;

/// `flags` bit 0: the object links `libaxon_rt_ai.a`.
const FLAG_AI_RUNTIME: u8 = 1;

// ── Public API ────────────────────────────────────────────────────────────────

/// Compute the cache key (hex SHA-256) for the given source bytes and compiler
/// version string.  The key is stable across runs as long as the inputs are.
pub fn cache_key(source: &[u8], compiler_version: &str) -> String {
    let mut h = Sha256::new();
    h.update(source);
    h.update(compiler_version.as_bytes());
    format!("{:x}", h.finalize())
}

/// Hex SHA-256 of the running compiler EXECUTABLE: the compiler-identity half
/// of the cache key.
///
/// The version string alone cannot tell two builds apart (its git SHA does not
/// move for uncommitted edits), and the executable's path + size + mtime can
/// collide for builds that differ only in a constant (same size) when the
/// mtime is normalised (reproducible builds, copies that preserve it). The
/// bytes of the executable are the build, so they are what gets hashed.
///
/// Hashing a dev-build compiler (~200 MB) costs ~0.2 s, more than a cache hit
/// saves on a small program, so the digest is memoised in `memo_dir` under a
/// fingerprint of the executable's inode metadata. On Unix that includes the
/// device, inode and the CHANGE time (ctime), which no `touch`, mtime
/// normalisation or copy can set back: replacing the executable's bytes in
/// place moves ctime, and replacing the file moves the inode. Elsewhere the
/// executable is hashed on every call.
///
/// Returns `None` if the executable cannot be located or read; the caller must
/// then not use the cache at all, since no key could tell this compiler apart.
pub fn compiler_digest(memo_dir: &Path) -> Option<String> {
    let exe = std::env::current_exe().ok()?;
    let md = std::fs::metadata(&exe).ok()?;
    let memo = exe_fingerprint(&exe, &md).map(|fp| memo_dir.join(format!("compiler-{fp}.id")));
    if let Some(memo) = &memo {
        if let Ok(d) = std::fs::read_to_string(memo) {
            if d.len() == 64 && d.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Some(d);
            }
        }
    }
    let mut h = Sha256::new();
    std::io::copy(&mut std::fs::File::open(&exe).ok()?, &mut h).ok()?;
    let digest = format!("{:x}", h.finalize());
    if let Some(memo) = &memo {
        // A memo that cannot be written only costs the next run a re-hash.
        let _ = std::fs::create_dir_all(memo_dir).and_then(|()| std::fs::write(memo, &digest));
    }
    Some(digest)
}

/// Fingerprint of the executable file itself (path + inode metadata), the
/// memo key for [`compiler_digest`]. `None` where ctime/inode are unavailable.
#[cfg(unix)]
fn exe_fingerprint(exe: &Path, md: &std::fs::Metadata) -> Option<String> {
    use std::os::unix::fs::MetadataExt;
    let mut h = Sha256::new();
    h.update(exe.as_os_str().as_encoded_bytes());
    for v in [
        md.dev(),
        md.ino(),
        md.size(),
        md.mtime() as u64,
        md.mtime_nsec() as u64,
        md.ctime() as u64,
        md.ctime_nsec() as u64,
    ] {
        h.update(v.to_le_bytes());
    }
    Some(format!("{:x}", h.finalize()))
}

#[cfg(not(unix))]
fn exe_fingerprint(_exe: &Path, _md: &std::fs::Metadata) -> Option<String> {
    None
}

/// Return the default cache directory: `~/.cache/axon/`.
///
/// Falls back to `/tmp/axon-cache/` when `$HOME` is not set.
pub fn default_cache_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join(".cache")
        .join("axon")
}

/// Return the full path for a cache entry with `key` inside `dir`.
pub fn cache_path(key: &str, dir: &Path) -> PathBuf {
    dir.join(format!("{key}.axc"))
}

/// Outcome of reading a cache entry.
#[derive(Debug, PartialEq, Eq)]
pub enum CacheLookup {
    /// A valid entry: the stored object and whether it links the AI runtime.
    Hit {
        object: Vec<u8>,
        links_ai_runtime: bool,
    },
    /// No entry at this path.
    Miss,
    /// An entry exists but must not be used (old format, damaged, or another
    /// compiler's); the reason says which. The caller rebuilds and overwrites.
    Unusable(String),
}

/// Write a hosted program `object` to a `.axc` file at `path`.
///
/// Creates parent directories as needed. The entry is written to a temporary
/// file in the same directory (`<key>.<pid>.tmp.axc`, so `axon cache clean`
/// removes one a crash left behind) and renamed into place, so a concurrent
/// reader sees the old entry or the new one, never a partial write.
pub fn write_axc(
    path: &Path,
    object: &[u8],
    links_ai_runtime: bool,
    compiler_version: &str,
) -> std::io::Result<()> {
    use std::io::Write as _;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("{}.tmp.axc", std::process::id()));
    let write = || -> std::io::Result<()> {
        let ver = compiler_version.as_bytes();
        let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        f.write_all(MAGIC)?;
        f.write_all(&FORMAT_VERSION.to_le_bytes())?;
        f.write_all(&(ver.len() as u32).to_le_bytes())?;
        f.write_all(ver)?;
        f.write_all(&[if links_ai_runtime { FLAG_AI_RUNTIME } else { 0 }])?;
        f.write_all(&(object.len() as u64).to_le_bytes())?;
        f.write_all(&Sha256::digest(object))?;
        f.write_all(object)?;
        f.into_inner().map_err(|e| e.into_error())?;
        std::fs::rename(&tmp, path)
    };
    write().inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

/// Read a cache entry, validating the magic bytes, format version, compiler
/// identity, flags, object length and object checksum.
pub fn read_axc(path: &Path, compiler_version: &str) -> CacheLookup {
    let mut data = match std::fs::read(path) {
        Ok(d) => d,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return CacheLookup::Miss,
        Err(e) => return CacheLookup::Unusable(format!("cannot read it: {e}")),
    };
    match parse_axc(&data, compiler_version) {
        Ok((object_start, links_ai_runtime)) => {
            data.drain(..object_start);
            CacheLookup::Hit {
                object: data,
                links_ai_runtime,
            }
        }
        Err(why) => CacheLookup::Unusable(why),
    }
}

/// Validate an entry; on success return where the object starts and the
/// AI-runtime flag.
fn parse_axc(data: &[u8], compiler_version: &str) -> Result<(usize, bool), String> {
    let truncated = || "truncated entry".to_string();
    let u32_at = |at: usize| -> Option<u32> {
        Some(u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?))
    };
    if data.get(..8) != Some(MAGIC.as_slice()) {
        return Err("not an axon cache entry (bad magic)".to_string());
    }
    let format = u32_at(8).ok_or_else(truncated)?;
    if format != FORMAT_VERSION {
        return Err(format!(
            "cache format {format}, this compiler reads format {FORMAT_VERSION}"
        ));
    }
    let ver_len = u32_at(12).ok_or_else(truncated)? as usize;
    let ver_end = 16usize.checked_add(ver_len).ok_or_else(truncated)?;
    let stored_ver = data.get(16..ver_end).ok_or_else(truncated)?;
    if stored_ver != compiler_version.as_bytes() {
        return Err("written by a different compiler".to_string());
    }
    let flags = *data.get(ver_end).ok_or_else(truncated)?;
    if flags & !FLAG_AI_RUNTIME != 0 {
        return Err(format!("unknown flags {flags:#04x}"));
    }
    let len_at = ver_end + 1;
    let obj_len = u64::from_le_bytes(
        data.get(len_at..len_at + 8)
            .ok_or_else(truncated)?
            .try_into()
            .map_err(|_| truncated())?,
    );
    let sum = data.get(len_at + 8..len_at + 40).ok_or_else(truncated)?;
    let object_start = len_at + 40;
    let object = &data[object_start..];
    if object.len() as u64 != obj_len {
        return Err(format!(
            "object is {} bytes, header says {obj_len}",
            object.len()
        ));
    }
    if Sha256::digest(object).as_slice() != sum {
        return Err("object checksum mismatch".to_string());
    }
    Ok((object_start, flags & FLAG_AI_RUNTIME != 0))
}

/// Remove `.axc` files from `dir`.
///
/// If `older_than_secs` is `Some(n)`, only files whose last-access time is
/// older than `n` seconds are removed.  If it is `None`, all entries are
/// removed.
///
/// Returns `(removed, errors)` counts.
pub fn clean_cache(dir: &Path, older_than_secs: Option<u64>) -> (usize, usize) {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return (0, 0),
    };

    let mut removed = 0usize;
    let mut errors = 0usize;

    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("axc") {
            continue;
        }

        if let Some(max_age_secs) = older_than_secs {
            if let Ok(meta) = entry.metadata() {
                // Use modification time as a proxy (access time is unreliable
                // on many Linux filesystems with `relatime`).
                if let Ok(modified) = meta.modified() {
                    if let Ok(age) = modified.elapsed() {
                        if age.as_secs() < max_age_secs {
                            continue; // recently modified — keep
                        }
                    }
                }
            }
        }

        if std::fs::remove_file(&path).is_ok() {
            removed += 1;
        } else {
            errors += 1;
        }
    }

    (removed, errors)
}

/// Default on-disk budget for the incremental cache (#309): 50 MB keeps
/// `~/.cache/axon` compact without evicting a typical project's working set.
pub const DEFAULT_CACHE_BUDGET_BYTES: u64 = 50 * 1024 * 1024;

/// LRU-style disk budget (#309): delete the OLDEST `.axc` entries in `dir`
/// (by modification time, ties broken by file name for determinism) until
/// the total size of the remaining `.axc` files is `<= max_bytes`.
///
/// Only `*.axc` files are ever touched. Returns
/// `(entries_removed, bytes_freed)`. A missing/unreadable directory is a
/// no-op `(0, 0)`; a file that fails to delete is skipped (its bytes still
/// count against the budget, so the next-oldest entry is evicted instead).
pub fn evict_to_budget(dir: &Path, max_bytes: u64) -> (usize, u64) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return (0, 0);
    };
    let mut files: Vec<(std::time::SystemTime, PathBuf, u64)> = Vec::new();
    let mut total: u64 = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("axc") {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        if !meta.is_file() {
            continue;
        }
        let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
        total = total.saturating_add(meta.len());
        files.push((mtime, path, meta.len()));
    }
    if total <= max_bytes {
        return (0, 0);
    }
    files.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut removed = 0usize;
    let mut freed = 0u64;
    for (_, path, len) in files {
        if total <= max_bytes {
            break;
        }
        if std::fs::remove_file(&path).is_ok() {
            total -= len;
            freed += len;
            removed += 1;
        }
    }
    (removed, freed)
}

// ── In-memory query memoization (task #219) ──────────────────────────────────

/// A stage of the per-function / per-module compilation query pipeline.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QueryStage {
    Ast,
    TypeCheck,
    Ir,
}

impl QueryStage {
    pub const ALL: [QueryStage; 3] = [QueryStage::Ast, QueryStage::TypeCheck, QueryStage::Ir];

    fn index(self) -> usize {
        match self {
            QueryStage::Ast => 0,
            QueryStage::TypeCheck => 1,
            QueryStage::Ir => 2,
        }
    }
}

/// Hit / miss / invalidation counters for one [`QueryStage`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StageStats {
    pub hits: u64,
    pub misses: u64,
    /// Misses caused by an item whose content changed since it was cached.
    pub invalidations: u64,
}

#[derive(Default)]
struct StageCounters {
    hits: std::sync::atomic::AtomicU64,
    misses: std::sync::atomic::AtomicU64,
    invalidations: std::sync::atomic::AtomicU64,
}

/// Content-hash keyed memo table for incremental function/module queries.
///
/// Each entry is addressed by `(stage, item)` — `item` is a stable identity
/// such as a module path or a qualified function name — and remembers the
/// content key ([`cache_key`] over the item's source, the stage-relevant
/// options and the compiler version) it was computed from. A lookup with the
/// same content key is a hit; a different key (the item was edited, or the
/// options/compiler changed) drops the stale value and recomputes it.
/// Stages are independent: an IR result never answers an AST query.
///
/// The table is `Sync` (interior mutex + atomic counters), so it can be shared
/// across the parallel per-module front end. The lock is NOT held while a
/// value is computed, so concurrent misses on one item may both compute; the
/// last one stored wins, which is harmless for pure queries.
#[allow(dead_code)]
pub struct QueryCache<V> {
    entries: std::sync::Mutex<std::collections::HashMap<(QueryStage, String), (String, V)>>,
    counters: [StageCounters; 3],
    compiler_version: String,
}

#[allow(dead_code)]
impl<V: Clone> QueryCache<V> {
    /// An empty cache whose keys also bind `compiler_version`, so values from
    /// a different compiler identity can never be returned.
    pub fn new(compiler_version: &str) -> Self {
        QueryCache {
            entries: std::sync::Mutex::new(std::collections::HashMap::new()),
            counters: Default::default(),
            compiler_version: compiler_version.to_string(),
        }
    }

    /// The content key for `source` under `options` at `stage`. Reuses
    /// [`cache_key`]; the stage, the options and the compiler version go into
    /// the version half, length-prefixed so no two inputs share a key.
    pub fn content_key(&self, stage: QueryStage, source: &[u8], options: &str) -> String {
        let salt = format!(
            "query:{:?}:{}:{}:{}:{}",
            stage,
            options.len(),
            options,
            source.len(),
            self.compiler_version
        );
        cache_key(source, &salt)
    }

    fn lock(
        &self,
    ) -> std::sync::MutexGuard<'_, std::collections::HashMap<(QueryStage, String), (String, V)>>
    {
        // A panic inside a caller's closure never happens under the lock, so a
        // poisoned map is still consistent.
        self.entries.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Return the memoised value for `item` at `stage` if it was computed from
    /// identical `source` + `options`; otherwise run `compute`, store and
    /// return its result. Counts a hit or a miss (and an invalidation when a
    /// stale entry for `item` is replaced).
    pub fn get_or_compute<F>(
        &self,
        stage: QueryStage,
        item: &str,
        source: &[u8],
        options: &str,
        compute: F,
    ) -> V
    where
        F: FnOnce() -> V,
    {
        match self.try_get_or_compute(stage, item, source, options, || {
            Ok::<V, std::convert::Infallible>(compute())
        }) {
            Ok(v) => v,
            Err(never) => match never {},
        }
    }

    /// Fallible [`get_or_compute`](Self::get_or_compute): an `Err` is counted
    /// as a miss, returned, and NOT cached (a stale entry is still dropped).
    pub fn try_get_or_compute<E, F>(
        &self,
        stage: QueryStage,
        item: &str,
        source: &[u8],
        options: &str,
        compute: F,
    ) -> Result<V, E>
    where
        F: FnOnce() -> Result<V, E>,
    {
        use std::sync::atomic::Ordering::Relaxed;
        let key = self.content_key(stage, source, options);
        let c = &self.counters[stage.index()];
        {
            let mut map = self.lock();
            let slot = (stage, item.to_string());
            match map.get(&slot) {
                Some((k, v)) if *k == key => {
                    c.hits.fetch_add(1, Relaxed);
                    return Ok(v.clone());
                }
                Some(_) => {
                    map.remove(&slot);
                    c.invalidations.fetch_add(1, Relaxed);
                }
                None => {}
            }
        }
        c.misses.fetch_add(1, Relaxed);
        let v = compute()?;
        self.lock()
            .insert((stage, item.to_string()), (key, v.clone()));
        Ok(v)
    }

    /// The cached value, without computing or touching the counters, if it
    /// matches the current content.
    pub fn peek(&self, stage: QueryStage, item: &str, source: &[u8], options: &str) -> Option<V> {
        let key = self.content_key(stage, source, options);
        self.lock()
            .get(&(stage, item.to_string()))
            .filter(|(k, _)| *k == key)
            .map(|(_, v)| v.clone())
    }

    /// Drop every stage's entry for `item`; returns how many were removed.
    pub fn invalidate_item(&self, item: &str) -> usize {
        let mut map = self.lock();
        let before = map.len();
        map.retain(|(_, it), _| it != item);
        before - map.len()
    }

    /// Drop every entry of `stage`; returns how many were removed.
    pub fn invalidate_stage(&self, stage: QueryStage) -> usize {
        let mut map = self.lock();
        let before = map.len();
        map.retain(|(s, _), _| *s != stage);
        before - map.len()
    }

    /// Drop all entries (counters are kept; see [`reset_stats`](Self::reset_stats)).
    pub fn clear(&self) {
        self.lock().clear();
    }

    pub fn len(&self) -> usize {
        self.lock().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Counters for one stage.
    pub fn stats(&self, stage: QueryStage) -> StageStats {
        use std::sync::atomic::Ordering::Relaxed;
        let c = &self.counters[stage.index()];
        StageStats {
            hits: c.hits.load(Relaxed),
            misses: c.misses.load(Relaxed),
            invalidations: c.invalidations.load(Relaxed),
        }
    }

    /// Counters summed over all stages.
    pub fn total_stats(&self) -> StageStats {
        QueryStage::ALL
            .iter()
            .map(|s| self.stats(*s))
            .fold(StageStats::default(), |a, b| StageStats {
                hits: a.hits + b.hits,
                misses: a.misses + b.misses,
                invalidations: a.invalidations + b.invalidations,
            })
    }

    pub fn reset_stats(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        for c in &self.counters {
            c.hits.store(0, Relaxed);
            c.misses.store(0, Relaxed);
            c.invalidations.store(0, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: &str = "0.1.0+0123456789abcdef";

    /// Each test gets its own directory: tests run in parallel threads of one
    /// process, and the round-trip test counts `.tmp.` files beside its entry,
    /// so a sibling's in-flight `write_axc` in a shared directory would fail it.
    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("axon_cache_unit_{}_{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(format!("{name}.axc"))
    }

    #[test]
    fn evict_to_budget_drops_oldest_entries_first_and_only_axc() {
        let dir =
            std::env::temp_dir().join(format!("axon_cache_unit_{}_evict", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let now = std::time::SystemTime::now();
        // 4 entries of 100 bytes, strictly increasing age: a(oldest)..d(newest).
        for (i, name) in ["a", "b", "c", "d"].iter().enumerate() {
            let p = dir.join(format!("{name}.axc"));
            std::fs::write(&p, vec![0u8; 100]).unwrap();
            let age = std::time::Duration::from_secs(1000 - i as u64 * 100);
            let f = std::fs::File::options().write(true).open(&p).unwrap();
            f.set_modified(now - age).unwrap();
        }
        let other = dir.join("keep.txt");
        std::fs::write(&other, vec![0u8; 500]).unwrap();

        // Under budget: nothing happens.
        assert_eq!(evict_to_budget(&dir, 400), (0, 0));
        // 250-byte budget: must drop a and b (oldest), keep c and d.
        assert_eq!(evict_to_budget(&dir, 250), (2, 200));
        assert!(!dir.join("a.axc").exists() && !dir.join("b.axc").exists());
        assert!(dir.join("c.axc").exists() && dir.join("d.axc").exists());
        // Non-.axc files are never touched.
        assert!(other.exists());
        // Zero budget empties the cache; missing dir is a no-op.
        assert_eq!(evict_to_budget(&dir, 0), (2, 200));
        assert_eq!(evict_to_budget(&dir.join("nope"), 0), (0, 0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_entry_round_trips_its_object_and_runtime_flag() {
        let p = scratch("roundtrip");
        for ai in [false, true] {
            write_axc(&p, b"\x7fELF object bytes", ai, ID).unwrap();
            assert_eq!(
                read_axc(&p, ID),
                CacheLookup::Hit {
                    object: b"\x7fELF object bytes".to_vec(),
                    links_ai_runtime: ai,
                }
            );
        }
        // The temp file was renamed into place, not left beside it.
        let leftovers = std::fs::read_dir(p.parent().unwrap())
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .count();
        assert_eq!(leftovers, 0);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn an_absent_entry_is_a_miss() {
        assert_eq!(read_axc(&scratch("absent"), ID), CacheLookup::Miss);
    }

    /// Every way an entry can be damaged or stale must read as unusable,
    /// never as a hit carrying the wrong bytes.
    #[test]
    fn damaged_old_or_foreign_entries_are_unusable() {
        let p = scratch("damaged");
        write_axc(&p, &[7u8; 4096], false, ID).unwrap();
        let good = std::fs::read(&p).unwrap();
        let unusable = |bytes: &[u8], id: &str| -> String {
            std::fs::write(&p, bytes).unwrap();
            match read_axc(&p, id) {
                CacheLookup::Unusable(why) => why,
                other => panic!("expected unusable, got {other:?}"),
            }
        };

        // Truncated anywhere: in the header, and in the object.
        for cut in [4, 10, 20, good.len() / 2, good.len() - 1] {
            unusable(&good[..cut], ID);
        }
        // One flipped bit in the object.
        let mut flipped = good.clone();
        *flipped.last_mut().unwrap() ^= 1;
        assert!(unusable(&flipped, ID).contains("checksum"));
        // Another compiler's entry.
        assert!(unusable(&good, "0.1.0+other").contains("different compiler"));
        // A format-1 entry: magic, identity length, identity, LLVM bitcode.
        let mut v1 = MAGIC.to_vec();
        v1.extend_from_slice(&(ID.len() as u32).to_le_bytes());
        v1.extend_from_slice(ID.as_bytes());
        v1.extend_from_slice(b"BC\xc0\xde bitcode");
        assert!(unusable(&v1, ID).contains("cache format"));
        // Not a cache entry at all.
        unusable(b"garbage that is long enough to have a header", ID);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn query_cache_hits_on_identical_content() {
        let qc: QueryCache<u32> = QueryCache::new(ID);
        let mut calls = 0;
        for _ in 0..3 {
            let v = qc.get_or_compute(QueryStage::Ast, "m::f", b"fn f() {}", "", || {
                calls += 1;
                7
            });
            assert_eq!(v, 7);
        }
        assert_eq!(calls, 1);
        let s = qc.stats(QueryStage::Ast);
        assert_eq!((s.hits, s.misses, s.invalidations), (2, 1, 0));
        assert_eq!(qc.peek(QueryStage::Ast, "m::f", b"fn f() {}", ""), Some(7));
    }

    #[test]
    fn query_cache_misses_and_invalidates_after_edit() {
        let qc: QueryCache<String> = QueryCache::new(ID);
        let a = qc.get_or_compute(QueryStage::TypeCheck, "m::f", b"v1", "", || "one".into());
        let b = qc.get_or_compute(QueryStage::TypeCheck, "m::f", b"v2", "", || "two".into());
        assert_eq!((a.as_str(), b.as_str()), ("one", "two"));
        // Stale entry replaced, not kept alongside.
        assert_eq!(qc.len(), 1);
        assert_eq!(qc.peek(QueryStage::TypeCheck, "m::f", b"v1", ""), None);
        let s = qc.stats(QueryStage::TypeCheck);
        assert_eq!((s.hits, s.misses, s.invalidations), (0, 2, 1));
        // Reverting the edit is a miss again (only the latest content is kept).
        qc.get_or_compute(QueryStage::TypeCheck, "m::f", b"v1", "", || "one".into());
        assert_eq!(qc.stats(QueryStage::TypeCheck).misses, 3);
    }

    #[test]
    fn query_cache_options_and_version_are_part_of_the_key() {
        let qc: QueryCache<u8> = QueryCache::new(ID);
        qc.get_or_compute(QueryStage::Ir, "m", b"src", "-O0", || 0);
        assert_eq!(qc.get_or_compute(QueryStage::Ir, "m", b"src", "-O2", || 2), 2);
        assert_ne!(
            qc.content_key(QueryStage::Ir, b"src", "-O2"),
            QueryCache::<u8>::new("other-version").content_key(QueryStage::Ir, b"src", "-O2")
        );
        // Length prefixing: moving bytes between source and options changes the key.
        assert_ne!(
            qc.content_key(QueryStage::Ir, b"ab", "c"),
            qc.content_key(QueryStage::Ir, b"a", "bc")
        );
    }

    #[test]
    fn query_cache_stages_are_separate() {
        let qc: QueryCache<&'static str> = QueryCache::new(ID);
        for st in QueryStage::ALL {
            let name = match st {
                QueryStage::Ast => "ast",
                QueryStage::TypeCheck => "tc",
                QueryStage::Ir => "ir",
            };
            assert_eq!(qc.get_or_compute(st, "m::f", b"same", "", || name), name);
        }
        assert_eq!(qc.len(), 3);
        assert_eq!(qc.get_or_compute(QueryStage::Ir, "m::f", b"same", "", || "x"), "ir");
        assert_eq!(qc.stats(QueryStage::Ast), StageStats { hits: 0, misses: 1, invalidations: 0 });
        assert_eq!(qc.stats(QueryStage::Ir), StageStats { hits: 1, misses: 1, invalidations: 0 });
        assert_eq!(qc.total_stats(), StageStats { hits: 1, misses: 3, invalidations: 0 });

        assert_eq!(qc.invalidate_stage(QueryStage::Ast), 1);
        assert_eq!(qc.invalidate_item("m::f"), 2);
        assert!(qc.is_empty());
        qc.reset_stats();
        assert_eq!(qc.total_stats(), StageStats::default());
    }

    #[test]
    fn query_cache_errors_are_counted_but_not_cached() {
        let qc: QueryCache<u32> = QueryCache::new(ID);
        let r: Result<u32, &str> =
            qc.try_get_or_compute(QueryStage::TypeCheck, "f", b"bad", "", || Err("type error"));
        assert_eq!(r, Err("type error"));
        assert!(qc.is_empty());
        let r: Result<u32, &str> =
            qc.try_get_or_compute(QueryStage::TypeCheck, "f", b"bad", "", || Ok(1));
        assert_eq!(r, Ok(1));
        assert_eq!(qc.stats(QueryStage::TypeCheck).misses, 2);
        assert_eq!(qc.stats(QueryStage::TypeCheck).hits, 0);
    }

    #[test]
    fn query_cache_is_shareable_across_threads() {
        let qc: std::sync::Arc<QueryCache<usize>> = std::sync::Arc::new(QueryCache::new(ID));
        let hs: Vec<_> = (0..4)
            .map(|i| {
                let qc = qc.clone();
                std::thread::spawn(move || {
                    let item = format!("m{i}");
                    for _ in 0..10 {
                        assert_eq!(qc.get_or_compute(QueryStage::Ast, &item, b"s", "", || i), i);
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
        assert_eq!(qc.stats(QueryStage::Ast), StageStats { hits: 36, misses: 4, invalidations: 0 });
    }
}
