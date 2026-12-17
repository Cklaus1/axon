//! Stage 2 — Content-Addressed Immutable Layer Store (`PkgLayerStore`) & Sandboxed Ubuntu Compat World.
//!
//! Replaces `apt`/`snapd`/`docker` on the Axon OS base with:
//! - Deterministic SHA-256 Merkle-verified immutable directory layers (`layers/<sha256>/`)
//! - Atomic profile generation activation (`profiles/<name>.current.json`) with instant 1-step rollback
//! - Fail-closed tamper detection (`verify_layer`) before activation or mount
//! - `run_in_compat_world`: executes standard Linux/Ubuntu binaries (`sh`, `python3`, `git`, compiled ELFs)
//!   inside a Landlock-confined `axond` world with read-only runtime/layer roots and `PR_SET_NO_NEW_PRIVS`.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::task::{run_sandboxed_task_with_limits, TaskExit, TaskLimits, TaskSpec};
use crate::world::{copy_file_reflink_or_copy, WorldManager};

static STAGE_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerManifest {
    pub name: String,
    pub version: String,
    pub merkle_sha256: String,
    pub file_count: usize,
    pub total_bytes: u64,
    pub files: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileGeneration {
    pub profile: String,
    pub generation: u64,
    pub layers: Vec<String>,
}

pub struct PkgLayerStore {
    root_dir: PathBuf,
    layers_dir: PathBuf,
    profiles_dir: PathBuf,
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

fn validate_safe_name(label: &str, value: &str) -> Result<(), String> {
    if value.is_empty()
        || value.len() > 128
        || !value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
        || value.contains("..")
    {
        return Err(format!("invalid {label} `{value}`"));
    }
    Ok(())
}

fn validate_digest(digest: &str) -> Result<(), String> {
    if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("invalid sha256 layer digest `{digest}`"));
    }
    Ok(())
}

fn compute_merkle_root(files: &BTreeMap<String, String>) -> String {
    let mut h = Sha256::new();
    for (rel, digest) in files {
        h.update(rel.as_bytes());
        h.update([0u8]);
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

fn scan_dir_hashes(root: &Path) -> Result<(BTreeMap<String, String>, u64), String> {
    let mut files = BTreeMap::new();
    let mut total_bytes = 0u64;

    fn walk(
        base: &Path,
        cur: &Path,
        files: &mut BTreeMap<String, String>,
        total_bytes: &mut u64,
    ) -> Result<(), String> {
        let entries = fs::read_dir(cur).map_err(|e| format!("read_dir {}: {e}", cur.display()))?;
        for ent in entries {
            let ent = ent.map_err(|e| format!("dir entry error: {e}"))?;
            let path = ent.path();
            let meta = fs::symlink_metadata(&path)
                .map_err(|e| format!("metadata {}: {e}", path.display()))?;
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "symlinks are forbidden in immutable content-addressed layers: {}",
                    path.display()
                ));
            }
            if meta.is_dir() {
                walk(base, &path, files, total_bytes)?;
            } else if meta.is_file() {
                let rel = path
                    .strip_prefix(base)
                    .map_err(|e| e.to_string())?
                    .to_string_lossy()
                    .replace('\\', "/");
                let data = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
                *total_bytes = total_bytes.saturating_add(data.len() as u64);
                files.insert(rel, sha256_hex(&data));
            }
        }
        Ok(())
    }

    if !root.is_dir() {
        return Err(format!("source directory `{}` does not exist", root.display()));
    }
    walk(root, root, &mut files, &mut total_bytes)?;
    Ok((files, total_bytes))
}

fn copy_tree_readonly(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("mkdir {}: {e}", dst.display()))?;
    for ent in fs::read_dir(src).map_err(|e| format!("read_dir {}: {e}", src.display()))? {
        let ent = ent.map_err(|e| e.to_string())?;
        let src_path = ent.path();
        let dst_path = dst.join(ent.file_name());
        let meta = fs::symlink_metadata(&src_path).map_err(|e| e.to_string())?;
        if meta.file_type().is_symlink() {
            return Err(format!("symlink forbidden: {}", src_path.display()));
        }
        if meta.is_dir() {
            copy_tree_readonly(&src_path, &dst_path)?;
        } else if meta.is_file() {
            copy_file_reflink_or_copy(&src_path, &dst_path)
                .map_err(|e| format!("copy {} -> {}: {e}", src_path.display(), dst_path.display()))?;
            let ro_mode = meta.permissions().mode() & !0o222;
            fs::set_permissions(&dst_path, fs::Permissions::from_mode(ro_mode))
                .map_err(|e| format!("chmod ro {}: {e}", dst_path.display()))?;
        }
    }
    Ok(())
}

fn atomic_write_json<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = path.with_extension(format!("tmp_{}_{}", std::process::id(), seq));
    let bytes = serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?;
    fs::write(&tmp_path, bytes).map_err(|e| format!("write {}: {e}", tmp_path.display()))?;
    fs::rename(&tmp_path, path)
        .map_err(|e| format!("rename {} -> {}: {e}", tmp_path.display(), path.display()))?;
    Ok(())
}

impl PkgLayerStore {
    pub fn open(root: impl Into<PathBuf>) -> io::Result<Self> {
        let root_dir = root.into();
        let layers_dir = root_dir.join("layers");
        let profiles_dir = root_dir.join("profiles");
        fs::create_dir_all(&layers_dir)?;
        fs::create_dir_all(&profiles_dir)?;
        Ok(Self {
            root_dir,
            layers_dir,
            profiles_dir,
        })
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    pub fn layer_dir(&self, merkle_sha256: &str) -> PathBuf {
        self.layers_dir.join(merkle_sha256)
    }

    fn manifest_path(&self, merkle_sha256: &str) -> PathBuf {
        self.layers_dir.join(format!("{merkle_sha256}.manifest.json"))
    }

    /// Ingest a directory into an immutable, content-addressed, read-only layer.
    pub fn ingest_dir(
        &mut self,
        name: &str,
        version: &str,
        src_dir: &Path,
    ) -> Result<LayerManifest, String> {
        validate_safe_name("layer name", name)?;
        validate_safe_name("layer version", version)?;
        let (files, total_bytes) = scan_dir_hashes(src_dir)?;
        let merkle_sha256 = compute_merkle_root(&files);
        let manifest = LayerManifest {
            name: name.to_string(),
            version: version.to_string(),
            merkle_sha256: merkle_sha256.clone(),
            file_count: files.len(),
            total_bytes,
            files,
        };

        let final_dir = self.layer_dir(&merkle_sha256);
        let manifest_path = self.manifest_path(&merkle_sha256);
        if !final_dir.exists() {
            let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
            let stage_dir = self
                .layers_dir
                .join(format!(".stage_{}_{}", std::process::id(), seq));
            if let Err(e) = copy_tree_readonly(src_dir, &stage_dir) {
                let _ = fs::remove_dir_all(&stage_dir);
                return Err(e);
            }
            if let Err(e) = fs::rename(&stage_dir, &final_dir) {
                let _ = fs::remove_dir_all(&stage_dir);
                if !final_dir.exists() {
                    return Err(format!("publish layer `{merkle_sha256}` failed: {e}"));
                }
            }
        }
        atomic_write_json(&manifest_path, &manifest)?;
        Ok(manifest)
    }

    /// Re-hash every file in `layers/<merkle_sha256>` and verify exact integrity against its manifest.
    pub fn verify_layer(&self, merkle_sha256: &str) -> Result<bool, String> {
        validate_digest(merkle_sha256)?;
        let dir = self.layer_dir(merkle_sha256);
        let manifest_path = self.manifest_path(merkle_sha256);
        if !dir.is_dir() || !manifest_path.is_file() {
            return Ok(false);
        }
        let manifest_bytes =
            fs::read(&manifest_path).map_err(|e| format!("read manifest: {e}"))?;
        let manifest: LayerManifest =
            serde_json::from_slice(&manifest_bytes).map_err(|e| format!("parse manifest: {e}"))?;
        if manifest.merkle_sha256 != merkle_sha256 {
            return Ok(false);
        }
        let (actual_files, _) = scan_dir_hashes(&dir)?;
        let actual_root = compute_merkle_root(&actual_files);
        Ok(actual_root == merkle_sha256 && actual_files == manifest.files)
    }

    fn profile_current_path(&self, profile: &str) -> PathBuf {
        self.profiles_dir.join(format!("{profile}.current.json"))
    }

    fn profile_gen_path(&self, profile: &str, gen: u64) -> PathBuf {
        self.profiles_dir.join(format!("{profile}.gen_{gen}.json"))
    }

    pub fn current_profile(&self, profile: &str) -> Option<ProfileGeneration> {
        validate_safe_name("profile", profile).ok()?;
        let bytes = fs::read(self.profile_current_path(profile)).ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    /// Atomically activate a new immutable generation of `profile` after verifying every layer.
    pub fn activate_profile(
        &mut self,
        profile: &str,
        layer_digests: &[String],
    ) -> Result<ProfileGeneration, String> {
        validate_safe_name("profile", profile)?;
        if layer_digests.is_empty() {
            return Err("activate_profile requires at least one layer digest".into());
        }
        for d in layer_digests {
            if !self.verify_layer(d)? {
                return Err(format!("LayerIntegrityFailed: layer `{d}` failed SHA-256 verification"));
            }
        }
        let next_gen = self
            .current_profile(profile)
            .map(|p| p.generation.saturating_add(1))
            .unwrap_or(1);
        let gen_rec = ProfileGeneration {
            profile: profile.to_string(),
            generation: next_gen,
            layers: layer_digests.to_vec(),
        };
        atomic_write_json(&self.profile_gen_path(profile, next_gen), &gen_rec)?;
        atomic_write_json(&self.profile_current_path(profile), &gen_rec)?;
        Ok(gen_rec)
    }

    /// Atomically roll `profile` back to its previous verified generation (`current - 1`).
    pub fn rollback_profile(&mut self, profile: &str) -> Result<ProfileGeneration, String> {
        validate_safe_name("profile", profile)?;
        let cur = self
            .current_profile(profile)
            .ok_or_else(|| format!("profile `{profile}` has no active generation"))?;
        if cur.generation <= 1 {
            return Err(format!("profile `{profile}` is already at generation 1"));
        }
        let prev_gen = cur.generation - 1;
        let bytes = fs::read(self.profile_gen_path(profile, prev_gen))
            .map_err(|e| format!("missing generation {prev_gen} for `{profile}`: {e}"))?;
        let prev: ProfileGeneration =
            serde_json::from_slice(&bytes).map_err(|e| format!("parse prev gen: {e}"))?;
        for d in &prev.layers {
            if !self.verify_layer(d)? {
                return Err(format!(
                    "RollbackLayerIntegrityFailed: layer `{d}` failed verification"
                ));
            }
        }
        atomic_write_json(&self.profile_current_path(profile), &prev)?;
        Ok(prev)
    }
}

// ============================================================================
// Sandboxed Ubuntu Compat World Runner (`--compat ubuntu`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompatWorldConfig {
    pub compat_profile: String,
    pub ro_runtime_roots: Vec<PathBuf>,
    pub enable_landlock: bool,
    pub rlimit_as_bytes: Option<u64>,
    pub timeout_ms: u64,
}

impl CompatWorldConfig {
    pub fn ubuntu_24_04_default() -> Self {
        Self {
            compat_profile: "ubuntu-24.04".into(),
            ro_runtime_roots: Vec::new(),
            enable_landlock: true,
            rlimit_as_bytes: None,
            timeout_ms: 10_000,
        }
    }
}

/// Execute a standard Linux/Ubuntu binary inside a sandboxed `axond` world with verified
/// read-only compat layers, `PR_SET_NO_NEW_PRIVS`, clean env, and Linux Landlock confinement.
pub fn run_in_compat_world(
    worlds: &mut WorldManager,
    world_id: &str,
    store: Option<&PkgLayerStore>,
    cfg: &CompatWorldConfig,
    program: &str,
    args: &[String],
) -> Result<TaskExit, String> {
    let mut ro_roots = cfg.ro_runtime_roots.clone();
    if let Some(pkg_store) = store {
        if let Some(active) = pkg_store.current_profile(&cfg.compat_profile) {
            for digest in &active.layers {
                if !pkg_store.verify_layer(digest)? {
                    return Err(format!(
                        "CompatLayerIntegrityFailed: layer `{digest}` tampered or missing"
                    ));
                }
                ro_roots.push(pkg_store.layer_dir(digest));
            }
        }
    }

    let spec = TaskSpec {
        world_id: world_id.to_string(),
        program: program.to_string(),
        args: args.to_vec(),
        timeout_ms: cfg.timeout_ms,
        max_output_bytes: 65536,
    };
    let limits = TaskLimits {
        rlimit_as_bytes: cfg.rlimit_as_bytes,
        rlimit_nproc: None,
        enable_landlock: cfg.enable_landlock,
        landlock_read_only_roots: ro_roots,
        cgroup_root: None,
        cgroup_memory_max_bytes: None,
        enable_seccomp: true,
    };
    run_sandboxed_task_with_limits(worlds, &spec, &limits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::task::landlock_abi_version;

    #[test]
    fn test_stage2_pkg_layer_store_and_ubuntu_compat_world() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_stage2_{pid}"));
        let _ = fs::remove_dir_all(&tmp);

        let src1 = tmp.join("src_layer1");
        let src2 = tmp.join("src_layer2");
        fs::create_dir_all(src1.join("etc")).unwrap();
        fs::create_dir_all(src2.join("share")).unwrap();
        fs::write(src1.join("etc/os-release"), "NAME=\"Ubuntu Compat\"\n").unwrap();
        fs::write(src2.join("share/compat.txt"), "ubuntu_layer_ok\n").unwrap();

        let mut store = PkgLayerStore::open(tmp.join("store")).expect("open pkg store");
        let m1 = store
            .ingest_dir("ubuntu-base", "24.04.1", &src1)
            .expect("ingest layer 1");
        let m2 = store
            .ingest_dir("ubuntu-tools", "24.04.1", &src2)
            .expect("ingest layer 2");
        assert_eq!(m1.file_count, 1);
        assert_eq!(m2.file_count, 1);
        assert!(store.verify_layer(&m1.merkle_sha256).unwrap());
        assert!(store.verify_layer(&m2.merkle_sha256).unwrap());

        // Atomic profile activation (gen 1 -> gen 2) and instant rollback back to gen 1
        let g1 = store
            .activate_profile("ubuntu-24.04", &[m1.merkle_sha256.clone()])
            .expect("activate gen 1");
        assert_eq!(g1.generation, 1);
        let g2 = store
            .activate_profile(
                "ubuntu-24.04",
                &[m1.merkle_sha256.clone(), m2.merkle_sha256.clone()],
            )
            .expect("activate gen 2");
        assert_eq!(g2.generation, 2);
        let rb = store.rollback_profile("ubuntu-24.04").expect("rollback to gen 1");
        assert_eq!(rb.generation, 1);
        assert_eq!(rb.layers, vec![m1.merkle_sha256.clone()]);

        // Re-activate gen 2 so compat world mounts layer 2 read-only, then verify compat execution
        let _g3 = store
            .activate_profile("ubuntu-24.04", &[m2.merkle_sha256.clone()])
            .expect("activate gen 3");

        let mut worlds = WorldManager::open(tmp.join("worlds"), None).expect("open worlds");
        let w = worlds.fork(0, "ubuntu_compat_test", "sess_s2").expect("fork");
        let layer2_file = store.layer_dir(&m2.merkle_sha256).join("share/compat.txt");
        let layer2_write_probe = store.layer_dir(&m2.merkle_sha256).join("pwned.txt");

        let cfg = CompatWorldConfig::ubuntu_24_04_default();
        let exit = run_in_compat_world(
            &mut worlds,
            &w.world_id,
            Some(&store),
            &cfg,
            "/bin/sh",
            &[
                "-c".into(),
                format!(
                    "grep NoNewPrivs /proc/self/status && cat '{}' && python3 -c \"print(2+2)\" && git --version",
                    layer2_file.display()
                ),
            ],
        )
        .expect("compat world run");
        assert_eq!(exit.exit_code, Some(0), "stderr: {}", exit.stderr);
        assert!(exit.stdout.contains("NoNewPrivs:\t1"));
        assert!(exit.stdout.contains("ubuntu_layer_ok"));
        assert!(exit.stdout.contains("4\n"));
        assert!(exit.stdout.contains("git version"));

        // Writing into read-only compat layer MUST be blocked by Linux Landlock
        if landlock_abi_version().is_some() {
            let blocked = run_in_compat_world(
                &mut worlds,
                &w.world_id,
                Some(&store),
                &cfg,
                "/bin/sh",
                &[
                    "-c".into(),
                    format!("echo tamper > '{}'", layer2_write_probe.display()),
                ],
            )
            .expect("compat write probe");
            assert_ne!(
                blocked.exit_code,
                Some(0),
                "Landlock MUST block writes into read-only compat layer"
            );
            assert!(!layer2_write_probe.exists());
        }

        // Tamper detection: corrupting a byte in layer 1 MUST fail verify_layer & activate_profile
        let l1_file = store.layer_dir(&m1.merkle_sha256).join("etc/os-release");
        fs::set_permissions(&l1_file, fs::Permissions::from_mode(0o644)).unwrap();
        fs::write(&l1_file, "TAMPERED").unwrap();
        assert!(!store.verify_layer(&m1.merkle_sha256).unwrap());
        let act_err = store
            .activate_profile("ubuntu-24.04", &[m1.merkle_sha256.clone()])
            .unwrap_err();
        assert!(act_err.starts_with("LayerIntegrityFailed"), "got: {act_err}");

        let _ = fs::remove_dir_all(&tmp);
    }
}
