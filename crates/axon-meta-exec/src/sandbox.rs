use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use globset::{Glob, GlobSet};
use sha2::{Digest, Sha256};
use walkdir::WalkDir;

use crate::error::{MetaError, MetaResult};
use crate::policy::{compile_glob_set, normalize_glob_pattern, MetaExecutionPolicy};

/// Deterministic fuel units allocated per millisecond of `max_cpu_ms`.
pub const FUEL_PER_MS: u64 = 1_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsAccessMode {
    Read,
    Write,
}

/// Deterministic SplitMix64 PRNG for reproducible compile-time execution.
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Capability-controlled, resource-metered, transactional execution sandbox.
pub struct Sandbox {
    workspace_root: PathBuf,
    policy: MetaExecutionPolicy,
    read_globs: GlobSet,
    write_globs: GlobSet,
    rng: DeterministicRng,
    virtual_time_ms: u64,
    start_instant: Instant,
    fuel_used: u64,
    max_fuel: u64,
    memory_used_bytes: u64,
    memory_peak_bytes: u64,
    max_memory_bytes: u64,
    /// Original disk files read during this execution: normalized relative path -> SHA-256 hex.
    files_read: BTreeMap<String, String>,
    /// Transactional staged writes: normalized relative path -> raw bytes.
    staged_writes: BTreeMap<String, Vec<u8>>,
    /// Staged optimization experiment tickets (ticket_id -> canonical JSON line).
    staged_tickets: BTreeMap<String, String>,
    /// Whether `.axon/meta/superopt.lock.json` or `superopt.lock.json` was observed.
    observed_lockfile: Option<(String, String)>,
}

impl Sandbox {
    pub fn new(workspace_root: &Path, policy: MetaExecutionPolicy) -> MetaResult<Self> {
        policy.validate()?;
        let canonical_root = fs::canonicalize(workspace_root).map_err(|e| {
            MetaError::Io(format!(
                "failed to canonicalize workspace root '{}': {e}",
                workspace_root.display()
            ))
        })?;
        let read_globs = compile_glob_set(&policy.capabilities.filesystem_read)?;
        let write_globs = compile_glob_set(&policy.capabilities.filesystem_write)?;
        let max_fuel = policy.max_cpu_ms.saturating_mul(FUEL_PER_MS);
        let max_memory_bytes = policy.max_memory_mb.saturating_mul(1024 * 1024);

        Ok(Self {
            workspace_root: canonical_root,
            rng: DeterministicRng::new(policy.prng_seed),
            policy,
            read_globs,
            write_globs,
            virtual_time_ms: 0,
            start_instant: Instant::now(),
            fuel_used: 0,
            max_fuel,
            memory_used_bytes: 0,
            memory_peak_bytes: 0,
            max_memory_bytes,
            files_read: BTreeMap::new(),
            staged_writes: BTreeMap::new(),
            staged_tickets: BTreeMap::new(),
            observed_lockfile: None,
        })
    }

    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    pub fn policy(&self) -> &MetaExecutionPolicy {
        &self.policy
    }

    pub fn fuel_used(&self) -> u64 {
        self.fuel_used
    }

    pub fn max_fuel(&self) -> u64 {
        self.max_fuel
    }

    pub fn memory_used_bytes(&self) -> u64 {
        self.memory_used_bytes
    }

    pub fn memory_peak_bytes(&self) -> u64 {
        self.memory_peak_bytes
    }

    pub fn virtual_time_ms(&self) -> u64 {
        self.virtual_time_ms
    }

    pub fn files_read(&self) -> &BTreeMap<String, String> {
        &self.files_read
    }

    pub fn staged_writes(&self) -> &BTreeMap<String, Vec<u8>> {
        &self.staged_writes
    }

    pub fn observed_lockfile(&self) -> Option<&(String, String)> {
        self.observed_lockfile.as_ref()
    }

    /// SHA-256 digests of staged writes (sorted by relative path).
    pub fn files_written_hashes(&self) -> BTreeMap<String, String> {
        self.staged_writes
            .iter()
            .map(|(k, v)| (k.clone(), sha256_hex(v)))
            .collect()
    }

    /// Consume deterministic CPU fuel and check wall-clock CPU budget.
    pub fn consume_fuel(&mut self, units: u64) -> MetaResult<()> {
        self.fuel_used = self.fuel_used.saturating_add(units);
        if self.fuel_used > self.max_fuel {
            return Err(MetaError::BudgetCpu(format!(
                "fuel limit exceeded ({} > {} units; max_cpu_ms={})",
                self.fuel_used, self.max_fuel, self.policy.max_cpu_ms
            )));
        }
        // Check wall clock periodically to avoid syscall overhead on every single step
        if self.fuel_used.is_multiple_of(256) || units >= 256 {
            let elapsed_ms = self.start_instant.elapsed().as_millis() as u64;
            if elapsed_ms > self.policy.max_cpu_ms {
                return Err(MetaError::BudgetCpu(format!(
                    "wall-clock CPU time exceeded ({elapsed_ms}ms > {}ms)",
                    self.policy.max_cpu_ms
                )));
            }
        }
        Ok(())
    }

    /// Account for an explicit allocation against `max_memory_mb`.
    pub fn allocate_memory(&mut self, bytes: u64) -> MetaResult<()> {
        let next = self.memory_used_bytes.saturating_add(bytes);
        if next > self.max_memory_bytes {
            return Err(MetaError::BudgetMemory(format!(
                "memory allocation of {bytes} bytes would reach {next} bytes (limit {} bytes / {} MB)",
                self.max_memory_bytes, self.policy.max_memory_mb
            )));
        }
        self.memory_used_bytes = next;
        if self.memory_used_bytes > self.memory_peak_bytes {
            self.memory_peak_bytes = self.memory_used_bytes;
        }
        Ok(())
    }

    pub fn free_memory(&mut self, bytes: u64) {
        self.memory_used_bytes = self.memory_used_bytes.saturating_sub(bytes);
    }

    /// Monotonic virtual clock when `deterministic == true`, wall clock otherwise.
    pub fn clock_ms(&mut self) -> MetaResult<u64> {
        self.consume_fuel(1)?;
        if self.policy.deterministic {
            self.virtual_time_ms = self.virtual_time_ms.saturating_add(1);
            Ok(self.virtual_time_ms)
        } else {
            let ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            Ok(ms)
        }
    }

    /// Deterministic seeded PRNG when `deterministic == true`.
    pub fn rand_u64(&mut self) -> MetaResult<u64> {
        self.consume_fuel(1)?;
        if self.policy.deterministic {
            Ok(self.rng.next_u64())
        } else {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0);
            self.rng.state ^= nanos;
            Ok(self.rng.next_u64())
        }
    }

    pub fn check_network(&mut self, target: &str) -> MetaResult<()> {
        self.consume_fuel(5)?;
        if !self.policy.capabilities.network {
            return Err(MetaError::CapNetwork(format!(
                "network access to '{target}' denied (capabilities.network = false)"
            )));
        }
        Ok(())
    }

    pub fn check_process_spawn(&mut self, command: &str) -> MetaResult<()> {
        self.consume_fuel(5)?;
        if !self.policy.capabilities.process_spawn {
            return Err(MetaError::CapSpawn(format!(
                "process spawn '{command}' denied (capabilities.process_spawn = false)"
            )));
        }
        Ok(())
    }

    pub fn read_env(&mut self, key: &str) -> MetaResult<Option<String>> {
        self.consume_fuel(2)?;
        if !self.policy.capabilities.environment_read {
            return Err(MetaError::CapEnv(format!(
                "environment read for '{key}' denied (capabilities.environment_read = false)"
            )));
        }
        Ok(std::env::var(key).ok())
    }

    pub fn read_secret(&mut self, name: &str) -> MetaResult<String> {
        self.consume_fuel(2)?;
        if !self.policy.capabilities.secrets {
            return Err(MetaError::CapSecrets(format!(
                "secret access for '{name}' denied (capabilities.secrets = false)"
            )));
        }
        Err(MetaError::CapSecrets(format!(
            "secret '{name}' not provisioned in sandbox vault"
        )))
    }

    /// Strictly validate and normalize a path against workspace root, `..` traversal,
    /// symlink escapes, and the read/write glob allowlist.
    /// Returns `(normalized_relative_path, full_workspace_path)`.
    pub fn validate_fs_path(
        &self,
        raw_path: &str,
        mode: FsAccessMode,
    ) -> MetaResult<(String, PathBuf)> {
        let deny = |msg: String| match mode {
            FsAccessMode::Read => MetaError::CapFsRead(msg),
            FsAccessMode::Write => MetaError::CapFsWrite(msg),
        };

        let trimmed = raw_path.trim();
        if trimmed.is_empty() || trimmed.contains('\0') {
            return Err(deny(format!("invalid empty or NUL path: '{raw_path}'")));
        }

        // Explicitly reject any '..' path segment before OS resolution.
        let slash_norm = trimmed.replace('\\', "/");
        if slash_norm.split('/').any(|seg| seg == "..") {
            return Err(deny(format!(
                "path traversal '..' blocked for '{raw_path}'"
            )));
        }

        let input_path = Path::new(&slash_norm);
        let rel_path: PathBuf = if input_path.is_absolute() {
            // Absolute paths must already sit cleanly inside canonical workspace_root
            match input_path.strip_prefix(&self.workspace_root) {
                Ok(stripped) => stripped.to_path_buf(),
                Err(_) => {
                    return Err(deny(format!(
                        "absolute path '{raw_path}' escapes workspace root '{}'",
                        self.workspace_root.display()
                    )));
                }
            }
        } else {
            let mut clean = PathBuf::new();
            for comp in input_path.components() {
                match comp {
                    Component::CurDir => {}
                    Component::Normal(seg) => clean.push(seg),
                    Component::ParentDir => {
                        return Err(deny(format!(
                            "parent directory traversal '..' blocked for '{raw_path}'"
                        )));
                    }
                    Component::RootDir | Component::Prefix(_) => {
                        return Err(deny(format!(
                            "unexpected root/prefix component in '{raw_path}'"
                        )));
                    }
                }
            }
            clean
        };

        let rel_str = path_to_normalized_string(&rel_path);
        if rel_str.is_empty() {
            return Err(deny("path resolves to workspace root".to_string()));
        }

        let globset = match mode {
            FsAccessMode::Read => &self.read_globs,
            FsAccessMode::Write => &self.write_globs,
        };

        if !globset.is_match(&rel_str) {
            return Err(deny(format!(
                "path '{rel_str}' does not match allowed {:?} globs",
                mode
            )));
        }

        // Walk every component from workspace_root and detect symlink escapes!
        let resolved = self.resolve_and_verify_no_escape(&rel_path, mode, globset)?;
        let final_full = self.workspace_root.join(&rel_path);
        let _ = resolved;

        Ok((rel_str, final_full))
    }

    fn resolve_and_verify_no_escape(
        &self,
        rel_path: &Path,
        mode: FsAccessMode,
        globset: &GlobSet,
    ) -> MetaResult<PathBuf> {
        let deny = |msg: String| match mode {
            FsAccessMode::Read => MetaError::CapFsRead(msg),
            FsAccessMode::Write => MetaError::CapFsWrite(msg),
        };

        let mut current = self.workspace_root.clone();
        let components: Vec<_> = rel_path.components().collect();

        for (idx, comp) in components.iter().enumerate() {
            let seg = match comp {
                Component::Normal(s) => s,
                _ => {
                    return Err(deny(format!(
                        "illegal path component in '{}'",
                        rel_path.display()
                    )));
                }
            };
            current.push(seg);

            if let Ok(meta) = fs::symlink_metadata(&current) {
                if meta.file_type().is_symlink() {
                    // Symlink encountered! Resolve target and verify it stays inside workspace
                    // AND (for final component or target path) matches the allowed globset.
                    let resolved_target = self.resolve_symlink_safely(&current, mode)?;
                    let target_rel = resolved_target
                        .strip_prefix(&self.workspace_root)
                        .map_err(|_| {
                            deny(format!(
                                "symlink escape blocked: '{}' resolves to '{}' outside workspace root",
                                rel_path.display(),
                                resolved_target.display()
                            ))
                        })?;

                    // Build the effective final path if we follow this symlink
                    let mut effective_rel = target_rel.to_path_buf();
                    for rest in &components[(idx + 1)..] {
                        if let Component::Normal(rseg) = rest {
                            effective_rel.push(rseg);
                        }
                    }
                    let effective_str = path_to_normalized_string(&effective_rel);
                    if effective_str.is_empty() || !globset.is_match(&effective_str) {
                        return Err(deny(format!(
                            "symlink target '{}' (resolved to '{}') is outside allowed {:?} globs",
                            rel_path.display(),
                            effective_str,
                            mode
                        )));
                    }
                    current = resolved_target;
                }
            } else {
                // Component does not exist on disk yet.
                // On Read, if a remaining path doesn't exist, we still checked all existing
                // ancestors for symlink escape. On Write, nonexistent subdirs will be created
                // cleanly inside the verified workspace ancestor.
                break;
            }
        }

        // If the full target exists on disk, also verify via OS `fs::canonicalize`.
        let full_candidate = self.workspace_root.join(rel_path);
        if full_candidate.exists() {
            let canonical = fs::canonicalize(&full_candidate).map_err(|e| {
                deny(format!(
                    "failed to canonicalize '{}': {e}",
                    rel_path.display()
                ))
            })?;
            let canon_rel = canonical.strip_prefix(&self.workspace_root).map_err(|_| {
                deny(format!(
                    "canonical path '{}' escapes workspace root",
                    canonical.display()
                ))
            })?;
            let canon_str = path_to_normalized_string(canon_rel);
            if !globset.is_match(&canon_str) {
                return Err(deny(format!(
                    "canonical path '{canon_str}' does not match allowed {:?} globs",
                    mode
                )));
            }
            return Ok(canonical);
        }

        Ok(full_candidate)
    }

    /// Resolve a symlink chain (even if dangling) without escaping workspace root.
    fn resolve_symlink_safely(&self, link_path: &Path, mode: FsAccessMode) -> MetaResult<PathBuf> {
        let deny = |msg: String| match mode {
            FsAccessMode::Read => MetaError::CapFsRead(msg),
            FsAccessMode::Write => MetaError::CapFsWrite(msg),
        };

        // Try OS canonicalize first (works for non-dangling symlinks).
        if let Ok(canon) = fs::canonicalize(link_path) {
            if !canon.starts_with(&self.workspace_root) {
                return Err(deny(format!(
                    "symlink '{}' escapes workspace root to '{}'",
                    link_path.display(),
                    canon.display()
                )));
            }
            return Ok(canon);
        }

        // Dangling symlink: resolve iteratively using read_link.
        let mut cur = link_path.to_path_buf();
        for _ in 0..32 {
            let target = fs::read_link(&cur).map_err(|e| {
                deny(format!("failed to read symlink '{}': {e}", cur.display()))
            })?;
            let next = if target.is_absolute() {
                target
            } else {
                cur.parent()
                    .unwrap_or(&self.workspace_root)
                    .join(target)
            };
            let normalized = lexically_normalize(&next);
            if !normalized.starts_with(&self.workspace_root) {
                return Err(deny(format!(
                    "dangling symlink '{}' escapes workspace root to '{}'",
                    link_path.display(),
                    normalized.display()
                )));
            }
            match fs::symlink_metadata(&normalized) {
                Ok(m) if m.file_type().is_symlink() => {
                    cur = normalized;
                }
                _ => return Ok(normalized),
            }
        }
        Err(deny(format!(
            "symlink loop detected at '{}'",
            link_path.display()
        )))
    }

    /// Read a file from the workspace (checking `filesystem_read` capability, traversal, symlinks).
    pub fn read_file_bytes(&mut self, raw_path: &str) -> MetaResult<Vec<u8>> {
        self.consume_fuel(10)?;
        let (rel_str, full_path) = self.validate_fs_path(raw_path, FsAccessMode::Read)?;

        // Read-your-own-writes inside the current transaction if already staged.
        if let Some(staged) = self.staged_writes.get(&rel_str) {
            return Ok(staged.clone());
        }

        let bytes = fs::read(&full_path).map_err(|e| {
            MetaError::Io(format!("failed to read '{}': {e}", rel_str))
        })?;
        self.allocate_memory(bytes.len() as u64)?;
        let digest = sha256_hex(&bytes);
        self.files_read.entry(rel_str).or_insert(digest);
        Ok(bytes)
    }

    pub fn read_file_string(&mut self, raw_path: &str) -> MetaResult<String> {
        let bytes = self.read_file_bytes(raw_path)?;
        String::from_utf8(bytes)
            .map_err(|e| MetaError::Io(format!("non-UTF-8 file '{raw_path}': {e}")))
    }

    /// Stage a transactional file write (committed atomically ONLY on execution success).
    pub fn stage_write(&mut self, raw_path: &str, bytes: Vec<u8>) -> MetaResult<String> {
        self.consume_fuel(10)?;
        let (rel_str, _) = self.validate_fs_path(raw_path, FsAccessMode::Write)?;
        self.allocate_memory(bytes.len() as u64)?;
        self.staged_writes.insert(rel_str.clone(), bytes);
        Ok(rel_str)
    }

    /// List workspace files matching a user glob in deterministic sorted order,
    /// enforcing `filesystem_read` and rejecting symlink escapes.
    pub fn list_matching_files(&mut self, pattern: &str) -> MetaResult<Vec<String>> {
        self.consume_fuel(20)?;
        let norm_pat = normalize_glob_pattern(pattern)?;
        let user_glob = Glob::new(&norm_pat)
            .map_err(|e| MetaError::CapFsRead(format!("invalid glob '{pattern}': {e}")))?
            .compile_matcher();

        let mut matches = BTreeSet::new();

        for entry in WalkDir::new(&self.workspace_root)
            .follow_links(false)
            .sort_by_file_name()
        {
            self.consume_fuel(1)?;
            let entry = match entry {
                Ok(e) => e,
                Err(_) => continue,
            };
            let path = entry.path();
            if path == self.workspace_root {
                continue;
            }
            let rel = match path.strip_prefix(&self.workspace_root) {
                Ok(r) => r,
                Err(_) => continue,
            };
            let rel_str = path_to_normalized_string(rel);
            // Skip internal `.axon` directory unless explicitly matched
            if rel_str.starts_with(".axon/") && !norm_pat.starts_with(".axon") {
                continue;
            }
            if !user_glob.is_match(&rel_str) {
                continue;
            }
            if entry.file_type().is_dir() {
                continue;
            }
            // Enforce full capability + symlink escape check on EVERY matched file!
            self.validate_fs_path(&rel_str, FsAccessMode::Read)?;
            matches.insert(rel_str);
        }

        // Also include matching files already staged in this transaction (if readable).
        for staged_rel in self.staged_writes.keys() {
            if user_glob.is_match(staged_rel) && self.read_globs.is_match(staged_rel) {
                matches.insert(staged_rel.clone());
            }
        }

        Ok(matches.into_iter().collect())
    }

    /// Internal runtime hook: stage a deterministic optimization experiment ticket
    /// to `.axon/meta/experiments.jsonl` without breaking `deterministic: true`.
    pub fn stage_experiment_ticket(&mut self, ticket_id: String, json_line: String) {
        self.staged_tickets.insert(ticket_id, json_line);
    }

    /// Internal runtime hook: load `superopt.lock.json` if present (workspace root or `.axon/meta/`).
    pub fn read_superopt_lockfile(&mut self) -> MetaResult<Option<(String, String)>> {
        let candidates = ["superopt.lock.json", ".axon/meta/superopt.lock.json"];
        for rel in candidates {
            let full = self.workspace_root.join(rel);
            if full.exists() && full.is_file() {
                let canon = fs::canonicalize(&full)?;
                if !canon.starts_with(&self.workspace_root) {
                    return Err(MetaError::CapFsRead(format!(
                        "lockfile '{rel}' escapes workspace root"
                    )));
                }
                let bytes = fs::read(&canon)?;
                let digest = sha256_hex(&bytes);
                let text = String::from_utf8(bytes)
                    .map_err(|e| MetaError::Io(format!("invalid UTF-8 in '{rel}': {e}")))?;
                self.files_read.entry(rel.to_string()).or_insert(digest.clone());
                self.observed_lockfile = Some((rel.to_string(), digest));
                return Ok(Some((rel.to_string(), text)));
            }
        }
        Ok(None)
    }

    /// Commit all staged writes and experiment tickets atomically to disk.
    pub fn commit(&mut self) -> MetaResult<BTreeMap<String, String>> {
        let mut written_hashes = BTreeMap::new();

        for (rel_str, bytes) in &self.staged_writes {
            let (_, dest_path) = self.validate_fs_path(rel_str, FsAccessMode::Write)?;
            if let Some(parent) = dest_path.parent() {
                fs::create_dir_all(parent)?;
            }
            atomic_write(&dest_path, bytes)?;
            written_hashes.insert(rel_str.clone(), sha256_hex(bytes));
        }

        if !self.staged_tickets.is_empty() {
            let exp_rel = ".axon/meta/experiments.jsonl";
            let exp_path = self.workspace_root.join(exp_rel);
            if let Some(parent) = exp_path.parent() {
                fs::create_dir_all(parent)?;
            }

            // Merge & deduplicate by `ticket_id` deterministically so repeated runs are idempotent.
            let mut by_id: BTreeMap<String, String> = BTreeMap::new();
            if exp_path.exists() {
                let existing = fs::read_to_string(&exp_path)?;
                for line in existing.lines() {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
                        if let Some(id) = val.get("ticket_id").and_then(|v| v.as_str()) {
                            by_id.insert(id.to_string(), trimmed.to_string());
                        }
                    }
                }
            }
            for (id, line) in &self.staged_tickets {
                by_id.insert(id.clone(), line.clone());
            }
            let mut output = String::new();
            for line in by_id.values() {
                output.push_str(line);
                output.push('\n');
            }
            atomic_write(&exp_path, output.as_bytes())?;
            written_hashes.insert(exp_rel.to_string(), sha256_hex(output.as_bytes()));
        }

        Ok(written_hashes)
    }

    /// Roll back all staged writes and tickets without modifying disk.
    pub fn rollback(&mut self) {
        self.staged_writes.clear();
        self.staged_tickets.clear();
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

fn path_to_normalized_string(path: &Path) -> String {
    let mut parts = Vec::new();
    for comp in path.components() {
        if let Component::Normal(seg) = comp {
            parts.push(seg.to_string_lossy().into_owned());
        }
    }
    parts.join("/")
}

fn lexically_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(seg) => out.push(seg),
        }
    }
    out
}

fn atomic_write(dest: &Path, bytes: &[u8]) -> MetaResult<()> {
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    let file_name = dest
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".to_string());
    let pid = std::process::id();
    let hash_prefix = &sha256_hex(bytes)[..12];
    let tmp_path = parent.join(format!(".{file_name}.axon_tmp_{pid}_{hash_prefix}"));
    fs::write(&tmp_path, bytes)?;
    fs::rename(&tmp_path, dest)?;
    Ok(())
}
