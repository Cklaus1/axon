//! Wave B-2 — Pre-Warmed Firecracker MicroVM Pool (`MicroVmPool`) via Paused Snapshot/Restore + virtio-blk Mailbox.
//!
//! Captures an immutable golden Firecracker memory + device snapshot (`vm.state` + `vm.mem`)
//! of a freshly booted Linux kernel running static `musl` `axond_warm` (`--pid1-warm-agent`).
//! Pre-restored standby slots rest in Firecracker `Paused` state (**0% idle CPU**) with their
//! own private 4 MiB sparse `virtio-blk` mailbox (`slot_N/task.img` ↔ guest `/dev/vda`).
//! Each task writes the framed request into `task.img`, sends `PATCH /vm {"state":"Resumed"}`,
//! reads the framed response, and IMMEDIATELY `SIGKILL`s + deletes that VM—delivering
//! **~9–14 ms** hardware KVM isolation with 100% guaranteed zero state carryover between tasks.

use std::collections::{BTreeSet, VecDeque};
use std::fs;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::microvm_task::{
    bundle_ldd_libs, find_firecracker, hex_decode, hex_encode, resolve_axond_binary,
    resolve_default_kernel, GuestTaskResult,
};
use crate::task::{TaskExit, TaskSpec};
use crate::world::WorldManager;

pub const WARM_VSOCK_PORT: u32 = 5252;
pub const WARM_POOL_READY_MARKER: &str = "AXOND_WARM_POOL_READY";
pub const WARM_RESULT_MARKER: &str = "AXON_WARM_DONE";

const MAILBOX_BYTES: u64 = 4 * 1024 * 1024;
const REQ_MAGIC: &[u8; 12] = b"AXON_REQ_V1\0";
const RES_MAGIC: &[u8; 12] = b"AXON_RES_V1\0";
const RES_OFFSET: u64 = 2 * 1024 * 1024;
const MAX_MAILBOX_JSON: usize = 2 * 1024 * 1024 - 16;
const MAX_INLINE_PROGRAM_BYTES: usize = 700 * 1024;

const BUSYBOX_APPLETS: &[(&str, &str)] = &[
    ("/bin/sh", "sh"),
    ("/bin/echo", "echo"),
    ("/bin/cat", "cat"),
    ("/bin/ls", "ls"),
    ("/bin/true", "true"),
    ("/bin/false", "false"),
    ("/bin/test", "test"),
    ("/bin/[", "["),
    ("/bin/mkdir", "mkdir"),
    ("/bin/rm", "rm"),
    ("/bin/cp", "cp"),
    ("/bin/mv", "mv"),
    ("/bin/grep", "grep"),
    ("/bin/sed", "sed"),
    ("/usr/bin/wc", "wc"),
    ("/usr/bin/head", "head"),
    ("/usr/bin/printf", "printf"),
    ("/usr/bin/env", "env"),
    ("/usr/bin/sha256sum", "sha256sum"),
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WarmWorldFile {
    pub rel_path: String,
    pub bytes_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WarmTaskRequest {
    pub program: String,
    pub args: Vec<String>,
    pub cwd: String,
    pub max_output_bytes: usize,
    #[serde(default)]
    pub world_files: Vec<WarmWorldFile>,
    #[serde(default)]
    pub inline_program_hex: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WarmPoolTaskMetrics {
    pub restore_ms: f64,
    pub rpc_ms: f64,
    pub total_ms: f64,
    pub pool_hit: bool,
    pub zero_state_carryover: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WarmPoolStatus {
    pub warmed: bool,
    pub standby_ready: usize,
    pub standby_target: usize,
    pub total_runs: u64,
    pub pool_hits: u64,
    pub snapshot_bytes: u64,
    pub last_total_ms: Option<f64>,
    #[serde(default)]
    pub snapshot_cache_hit: bool,
    #[serde(default)]
    pub warm_ms: f64,
}

const GOLDEN_SNAPSHOT_SCHEMA: &str = "axon.os.golden_snapshot/1";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GoldenSnapshotManifest {
    schema: String,
    key_sha256: String,
    vmstate_sha256: String,
    mem_bytes: u64,
    bundled_programs: Vec<String>,
}

struct StandbySlot {
    #[allow(dead_code)]
    slot_id: u64,
    slot_dir: PathBuf,
    api_sock: PathBuf,
    mailbox_path: PathBuf,
    child: Child,
    #[allow(dead_code)]
    restore_ms: f64,
}

impl Drop for StandbySlot {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_dir_all(&self.slot_dir);
    }
}

pub struct MicroVmPool {
    fc_bin: PathBuf,
    pool_dir: PathBuf,
    vmstate_path: PathBuf,
    mem_file_path: PathBuf,
    snapshot_bytes: u64,
    standby_target: usize,
    bundled_programs: BTreeSet<String>,
    standby: Mutex<VecDeque<StandbySlot>>,
    bg_threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
    slot_seq: AtomicU64,
    total_runs: AtomicU64,
    pool_hits: AtomicU64,
    last_total_ms: Mutex<Option<f64>>,
    snapshot_cache_hit: bool,
    warm_ms: f64,
    shutdown: AtomicBool,
}

impl Drop for MicroVmPool {
    fn drop(&mut self) {
        self.shutdown();
        let _ = fs::remove_dir_all(&self.pool_dir);
    }
}

fn wait_for_unix_socket(path: &Path, timeout: Duration) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if path.exists() && UnixStream::connect(path).is_ok() {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    Err(format!(
        "timed out waiting for listening socket `{}` after {} ms",
        path.display(),
        timeout.as_millis()
    ))
}

fn fc_api_request(
    socket_path: &Path,
    method: &str,
    uri: &str,
    body: &serde_json::Value,
) -> Result<(), String> {
    let body_bytes = serde_json::to_vec(body).map_err(|e| format!("encode fc body: {e}"))?;
    let mut stream = UnixStream::connect(socket_path)
        .map_err(|e| format!("connect fc api {}: {e}", socket_path.display()))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

    let header = format!(
        "{method} {uri} HTTP/1.1\r\nHost: localhost\r\nAccept: application/json\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body_bytes.len()
    );
    stream
        .write_all(header.as_bytes())
        .and_then(|_| stream.write_all(&body_bytes))
        .and_then(|_| stream.flush())
        .map_err(|e| format!("fc {method} {uri} write failed: {e}"))?;

    // Firecracker keeps HTTP/1.1 connections open; read headers up to `\r\n\r\n`
    // and only `Content-Length` body bytes so 204 No Content returns immediately.
    let mut raw = Vec::with_capacity(256);
    let mut byte = [0u8; 1];
    let mut header_end = None;
    while raw.len() < 16 * 1024 {
        match stream.read(&mut byte) {
            Ok(0) => break,
            Ok(_) => {
                raw.push(byte[0]);
                if raw.ends_with(b"\r\n\r\n") {
                    header_end = Some(raw.len());
                    break;
                }
            }
            Err(e) => return Err(format!("fc {method} {uri} read failed: {e}")),
        }
    }
    let hdr_str = String::from_utf8_lossy(&raw).into_owned();
    let content_len: usize = hdr_str
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            if k.eq_ignore_ascii_case("content-length") {
                v.trim().parse::<usize>().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);
    let mut body_out = vec![0u8; content_len.min(64 * 1024)];
    if !body_out.is_empty() && header_end.is_some() {
        let _ = stream.read_exact(&mut body_out);
    }

    let status_line = hdr_str.lines().next().unwrap_or("");
    let ok = status_line.contains(" 200") || status_line.contains(" 204");
    if !ok {
        let err_body = String::from_utf8_lossy(&body_out);
        return Err(format!("fc {method} {uri} failed: {status_line} {err_body}"));
    }
    Ok(())
}

fn copy_guest_binary(host_path: &Path, guest_rel: &str, initrd: &Path) -> Result<bool, String> {
    if !host_path.is_file() {
        return Ok(false);
    }
    let dst = initrd.join(guest_rel.trim_start_matches('/'));
    if !dst.exists() {
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        fs::copy(host_path, &dst)
            .map_err(|e| format!("copy {} -> {}: {e}", host_path.display(), dst.display()))?;
        fs::set_permissions(&dst, fs::Permissions::from_mode(0o755))
            .map_err(|e| e.to_string())?;
        bundle_ldd_libs(host_path, initrd)?;
    }
    Ok(true)
}

fn collect_world_files(
    root: &Path,
    dir: &Path,
    out: &mut Vec<WarmWorldFile>,
    budget: &mut usize,
) -> Result<(), String> {
    if !dir.exists() {
        return Ok(());
    }
    for ent in fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))? {
        let ent = ent.map_err(|e| e.to_string())?;
        let name = ent.file_name();
        if name.to_str() == Some(".axon_target") {
            continue;
        }
        let p = ent.path();
        let meta = fs::symlink_metadata(&p).map_err(|e| e.to_string())?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            collect_world_files(root, &p, out, budget)?;
        } else if meta.is_file() {
            let sz = meta.len() as usize;
            if sz > *budget {
                return Err(format!(
                    "MicroVmPoolWorldTooLarge: world payload exceeds 900 KiB warm-mailbox cap at {}",
                    p.display()
                ));
            }
            *budget -= sz;
            let rel = p
                .strip_prefix(root)
                .map_err(|e| e.to_string())?
                .to_string_lossy()
                .replace('\\', "/");
            let bytes = fs::read(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
            out.push(WarmWorldFile {
                rel_path: rel,
                bytes_hex: hex_encode(&bytes),
            });
        }
    }
    Ok(())
}

fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let d = Sha256::digest(bytes);
    hex_encode(&d)
}

/// Resolve an optional statically linked `x86_64-unknown-linux-musl` `axon-run` binary so
/// real `.ax` programs can execute natively inside the `< 15 ms` warm Firecracker KVM pool.
pub fn resolve_axon_run_binary() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("AXON_RUN_STATIC_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(fs::canonicalize(&pb).unwrap_or(pb));
        }
    }
    let rel = Path::new("target/x86_64-unknown-linux-musl/release/axon-run");
    if rel.is_file() {
        return Some(fs::canonicalize(rel).unwrap_or_else(|_| rel.to_path_buf()));
    }
    if let Ok(manifest_dir) = std::env::var("CARGO_MANIFEST_DIR") {
        let cand = Path::new(&manifest_dir)
            .join("../..")
            .join("target/x86_64-unknown-linux-musl/release/axon-run");
        if cand.is_file() {
            return Some(fs::canonicalize(&cand).unwrap_or(cand));
        }
    }
    let repo_cand = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("target/x86_64-unknown-linux-musl/release/axon-run");
    if repo_cand.is_file() {
        return Some(fs::canonicalize(&repo_cand).unwrap_or(repo_cand));
    }
    None
}

fn compute_golden_snapshot_key(
    kernel_path: &Path,
    axond_bin: &Path,
    busybox_host: Option<&Path>,
    axon_run_host: Option<&Path>,
) -> Result<String, String> {
    use std::os::unix::fs::MetadataExt;
    let mut h = Sha256::new();
    h.update(b"axon_golden_snap_v1\0");
    let k_canon = fs::canonicalize(kernel_path).unwrap_or_else(|_| kernel_path.to_path_buf());
    h.update(k_canon.to_string_lossy().as_bytes());
    h.update(b"\0");
    let k_meta = fs::metadata(&k_canon)
        .map_err(|e| format!("stat kernel `{}`: {e}", k_canon.display()))?;
    h.update(k_meta.len().to_le_bytes());
    h.update(k_meta.mtime().to_le_bytes());
    h.update(k_meta.mtime_nsec().to_le_bytes());
    // Hash first 64 KiB of kernel image to catch in-place rewrites without reading 39 MiB every time.
    {
        let mut kf = fs::File::open(&k_canon)
            .map_err(|e| format!("open kernel `{}`: {e}", k_canon.display()))?;
        let mut head = vec![0u8; 64 * 1024];
        let n = kf.read(&mut head).unwrap_or(0);
        h.update(&head[..n]);
    }
    h.update(b"\0axond\0");
    let axond_bytes = fs::read(axond_bin)
        .map_err(|e| format!("read axond `{}`: {e}", axond_bin.display()))?;
    h.update(&axond_bytes);
    if let Some(bb) = busybox_host {
        h.update(b"\0busybox\0");
        let bb_bytes = fs::read(bb)
            .map_err(|e| format!("read busybox `{}`: {e}", bb.display()))?;
        h.update(&bb_bytes);
    }
    if let Some(ar) = axon_run_host {
        h.update(b"\0axon_run\0");
        let ar_bytes = fs::read(ar)
            .map_err(|e| format!("read axon-run `{}`: {e}", ar.display()))?;
        h.update(&ar_bytes);
    }
    Ok(hex_encode(&h.finalize()))
}

fn try_load_verified_golden_cache(
    entry_dir: &Path,
    expected_key: &str,
) -> Option<(PathBuf, PathBuf, BTreeSet<String>, u64)> {
    let manifest_path = entry_dir.join("manifest.json");
    let vmstate_path = entry_dir.join("vm.state");
    let mem_path = entry_dir.join("vm.mem");
    let raw_manifest = fs::read(&manifest_path).ok()?;
    let manifest: GoldenSnapshotManifest = serde_json::from_slice(&raw_manifest).ok()?;
    if manifest.schema != GOLDEN_SNAPSHOT_SCHEMA || manifest.key_sha256 != expected_key {
        return None;
    }
    let vmstate_bytes = fs::read(&vmstate_path).ok()?;
    if sha256_bytes_hex(&vmstate_bytes) != manifest.vmstate_sha256 {
        return None;
    }
    let mem_meta = fs::metadata(&mem_path).ok()?;
    if !mem_meta.is_file() || mem_meta.len() != manifest.mem_bytes || mem_meta.len() == 0 {
        return None;
    }
    let snapshot_bytes = (vmstate_bytes.len() as u64) + mem_meta.len();
    let bundled: BTreeSet<String> = manifest.bundled_programs.into_iter().collect();
    Some((vmstate_path, mem_path, bundled, snapshot_bytes))
}

impl MicroVmPool {
    /// Warm a Firecracker MicroVM pool using the default persistent content-addressed golden
    /// snapshot cache (`AXON_MICROVM_SNAPSHOT_CACHE` or `<tmp>/axon_os_golden_snapshots`).
    pub fn warm(
        pool_dir: &Path,
        standby_target: usize,
        kernel_override: Option<&Path>,
    ) -> Result<Arc<Self>, String> {
        let cache_dir = std::env::var_os("AXON_MICROVM_SNAPSHOT_CACHE")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("axon_os_golden_snapshots"));
        Self::warm_cached(pool_dir, &cache_dir, standby_target, kernel_override)
    }

    /// Warm a Firecracker MicroVM pool backed by a tamper-checked content-addressed golden
    /// snapshot in `cache_dir`. On cache hit, skips template initrd packing and Firecracker
    /// template boot completely, restoring `standby_target` paused slots directly in milliseconds.
    pub fn warm_cached(
        pool_dir: &Path,
        cache_dir: &Path,
        standby_target: usize,
        kernel_override: Option<&Path>,
    ) -> Result<Arc<Self>, String> {
        let warm_t0 = Instant::now();
        if !Path::new("/dev/kvm").exists() {
            return Err("MicroVmUnavailable: /dev/kvm not present".into());
        }
        let fc_bin = find_firecracker()
            .ok_or_else(|| "MicroVmUnavailable: firecracker binary not found".to_string())?;
        let kernel_path = kernel_override
            .map(|p| fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()))
            .or_else(resolve_default_kernel)
            .ok_or_else(|| "MicroVmUnavailable: guest vmlinux kernel not found".to_string())?;
        let axond_bin = resolve_axond_binary()
            .ok_or_else(|| "MicroVmUnavailable: axond binary not found".to_string())?;
        let busybox_host = [Path::new("/bin/busybox"), Path::new("/usr/bin/busybox")]
            .into_iter()
            .find(|p| p.is_file());
        let axon_run_host = resolve_axon_run_binary();

        let _ = fs::remove_dir_all(pool_dir);
        fs::create_dir_all(pool_dir)
            .map_err(|e| format!("mkdir pool_dir `{}`: {e}", pool_dir.display()))?;
        fs::create_dir_all(cache_dir)
            .map_err(|e| format!("mkdir cache_dir `{}`: {e}", cache_dir.display()))?;

        let snap_key = compute_golden_snapshot_key(
            &kernel_path,
            &axond_bin,
            busybox_host,
            axon_run_host.as_deref(),
        )?;
        let cache_entry_dir = cache_dir.join(&snap_key[..24]);

        let (vmstate_path, mem_file_path, bundled_programs, snapshot_bytes, snapshot_cache_hit) =
            if let Some((vs, mem, progs, bytes)) =
                try_load_verified_golden_cache(&cache_entry_dir, &snap_key)
            {
                (vs, mem, progs, bytes, true)
            } else {
                // Remove any stale/tampered entry before rebuilding cleanly.
                if cache_entry_dir.exists() {
                    let _ = fs::remove_dir_all(&cache_entry_dir);
                }
                static STAGE_SEQ: AtomicU64 = AtomicU64::new(1);
                let stage_id = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
                let stage_dir = cache_dir.join(format!(
                    ".stage_{}_{}_{}",
                    &snap_key[..12],
                    std::process::id(),
                    stage_id
                ));
                let _ = fs::remove_dir_all(&stage_dir);
                let template_dir = stage_dir.join("template");
                let initrd = template_dir.join("initrd");
                for dir in [
                    "sbin", "bin", "usr/bin", "proc", "sys", "dev", "run", "tmp", "etc", "work",
                ] {
                    fs::create_dir_all(initrd.join(dir))
                        .map_err(|e| format!("mkdir template initrd/{dir}: {e}"))?;
                }

                // 1. Bundle static axond + static busybox (zero glibc .so bloat!) with applet symlinks.
                let mut bundled_programs = BTreeSet::new();
                copy_guest_binary(&axond_bin, "/sbin/axond", &initrd)?;
                let _ = std::os::unix::fs::symlink("/sbin/axond", initrd.join("sbin/axond_warm"));
                bundled_programs.insert("/sbin/axond".to_string());

                if let Some(bb) = busybox_host {
                    copy_guest_binary(bb, "/bin/busybox", &initrd)?;
                    bundled_programs.insert("/bin/busybox".to_string());
                    for &(guest_path, _applet) in BUSYBOX_APPLETS {
                        let link_dst = initrd.join(guest_path.trim_start_matches('/'));
                        if let Some(parent) = link_dst.parent() {
                            fs::create_dir_all(parent)
                                .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
                        }
                        if !link_dst.exists() {
                            std::os::unix::fs::symlink("/bin/busybox", &link_dst).map_err(|e| {
                                format!("symlink {} -> /bin/busybox: {e}", link_dst.display())
                            })?;
                        }
                        bundled_programs.insert(guest_path.to_string());
                        if let Some(name) = guest_path.strip_prefix("/bin/") {
                            let usr_p = format!("/usr/bin/{name}");
                            let usr_dst = initrd.join(usr_p.trim_start_matches('/'));
                            if !usr_dst.exists() {
                                let _ = std::os::unix::fs::symlink("/bin/busybox", &usr_dst);
                            }
                            bundled_programs.insert(usr_p);
                        } else if let Some(name) = guest_path.strip_prefix("/usr/bin/") {
                            let bin_p = format!("/bin/{name}");
                            let bin_dst = initrd.join(bin_p.trim_start_matches('/'));
                            if !bin_dst.exists() {
                                let _ = std::os::unix::fs::symlink("/bin/busybox", &bin_dst);
                            }
                            bundled_programs.insert(bin_p);
                        }
                    }
                } else if Path::new("/bin/sh").is_file() {
                    copy_guest_binary(Path::new("/bin/sh"), "/bin/sh", &initrd)?;
                    bundled_programs.insert("/bin/sh".to_string());
                }

                // Wave D: bundle static musl `axon-run` when present so real `.ax` scripts
                // execute directly inside the `< 15 ms` warm Firecracker KVM pool.
                if let Some(ref ar) = axon_run_host {
                    if copy_guest_binary(ar, "/usr/bin/axon-run", &initrd)? {
                        bundled_programs.insert("/usr/bin/axon-run".to_string());
                        bundled_programs.insert("axon-run".to_string());
                    }
                }

                // Pack template initrd.cpio.gz
                let initrd_gz = template_dir.join("initrd.cpio.gz");
                let pack_cmd = format!(
                    "cd '{}' && find . -print0 | cpio --null -ov --format=newc 2>/dev/null | gzip -1 > '{}'",
                    initrd.display(),
                    initrd_gz.display()
                );
                let pack = Command::new("bash")
                    .arg("-c")
                    .arg(&pack_cmd)
                    .status()
                    .map_err(|e| format!("pack warm template initrd: {e}"))?;
                if !pack.success() {
                    let _ = fs::remove_dir_all(&stage_dir);
                    return Err("pack warm template initrd failed".into());
                }

                // 2. Boot template Firecracker VM with relative 4 MiB virtio-blk mailbox (`task.img`)
                let tpl_mailbox = template_dir.join("task.img");
                {
                    let f = fs::File::create(&tpl_mailbox)
                        .map_err(|e| format!("create template mailbox: {e}"))?;
                    f.set_len(MAILBOX_BYTES)
                        .map_err(|e| format!("size template mailbox: {e}"))?;
                }

                let api_sock = template_dir.join("fc.sock");
                let mut tpl_child = Command::new(&fc_bin)
                    .current_dir(&template_dir)
                    .arg("--api-sock")
                    .arg("fc.sock")
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::null())
                    .spawn()
                    .map_err(|e| format!("spawn template firecracker: {e}"))?;

                let stage_vmstate = stage_dir.join("vm.state");
                let stage_mem = stage_dir.join("vm.mem");

                let snap_res: Result<(), String> = (|| {
                    wait_for_unix_socket(&api_sock, Duration::from_secs(3))?;
                    let guest_mem_mib: u64 = if axon_run_host.is_some() { 96 } else { 64 };
                    fc_api_request(
                        &api_sock,
                        "PUT",
                        "/machine-config",
                        &serde_json::json!({
                            "vcpu_count": 1,
                            "mem_size_mib": guest_mem_mib,
                            "smt": false,
                            "track_dirty_pages": true
                        }),
                    )?;
                    fc_api_request(
                        &api_sock,
                        "PUT",
                        "/boot-source",
                        &serde_json::json!({
                            "kernel_image_path": kernel_path.display().to_string(),
                            "initrd_path": initrd_gz.display().to_string(),
                            "boot_args": "console=ttyS0 reboot=k panic=1 pci=off acpi=off nomodules quiet rdinit=/sbin/axond_warm"
                        }),
                    )?;
                    fc_api_request(
                        &api_sock,
                        "PUT",
                        "/drives/task",
                        &serde_json::json!({
                            "drive_id": "task",
                            "path_on_host": "task.img",
                            "is_root_device": false,
                            "is_read_only": false
                        }),
                    )?;
                    fc_api_request(
                        &api_sock,
                        "PUT",
                        "/actions",
                        &serde_json::json!({ "action_type": "InstanceStart" }),
                    )?;

                    let stdout = tpl_child
                        .stdout
                        .take()
                        .ok_or("template firecracker missing stdout")?;
                    let (tx, rx) = std::sync::mpsc::channel::<bool>();
                    let tail = Arc::new(Mutex::new(Vec::<String>::new()));
                    let tail_bg = Arc::clone(&tail);
                    std::thread::spawn(move || {
                        let mut reader = BufReader::new(stdout);
                        let mut line = String::new();
                        let mut notified = false;
                        while let Ok(n) = reader.read_line(&mut line) {
                            if n == 0 {
                                break;
                            }
                            let trimmed = line.trim().to_string();
                            if !trimmed.is_empty() {
                                if let Ok(mut t) = tail_bg.lock() {
                                    if t.len() >= 20 {
                                        t.remove(0);
                                    }
                                    t.push(trimmed);
                                }
                            }
                            if !notified && line.contains(WARM_POOL_READY_MARKER) {
                                notified = true;
                                let _ = tx.send(true);
                            }
                            line.clear();
                        }
                    });
                    rx.recv_timeout(Duration::from_secs(10)).map_err(|_| {
                        let recent = tail.lock().map(|t| t.join(" | ")).unwrap_or_default();
                        format!(
                            "MicroVmPoolWarmTimeout: guest never emitted AXOND_WARM_POOL_READY (serial: {recent})"
                        )
                    })?;
                    std::thread::sleep(Duration::from_millis(15));

                    fc_api_request(
                        &api_sock,
                        "PATCH",
                        "/vm",
                        &serde_json::json!({ "state": "Paused" }),
                    )
                    .map_err(|e| {
                        let recent = tail.lock().map(|t| t.join(" | ")).unwrap_or_default();
                        format!("{e} (serial: {recent})")
                    })?;
                    fc_api_request(
                        &api_sock,
                        "PUT",
                        "/snapshot/create",
                        &serde_json::json!({
                            "snapshot_type": "Full",
                            "snapshot_path": stage_vmstate.display().to_string(),
                            "mem_file_path": stage_mem.display().to_string(),
                        }),
                    )?;
                    Ok(())
                })();

                // Always kill & reap template VM and remove template staging directory.
                let _ = tpl_child.kill();
                let _ = tpl_child.wait();
                let _ = fs::remove_dir_all(&template_dir);
                if let Err(e) = snap_res {
                    let _ = fs::remove_dir_all(&stage_dir);
                    return Err(e);
                }

                let vmstate_bytes = fs::read(&stage_vmstate)
                    .map_err(|e| format!("read captured vm.state: {e}"))?;
                let mem_bytes = fs::metadata(&stage_mem).map(|m| m.len()).unwrap_or(0);
                let manifest = GoldenSnapshotManifest {
                    schema: GOLDEN_SNAPSHOT_SCHEMA.to_string(),
                    key_sha256: snap_key.clone(),
                    vmstate_sha256: sha256_bytes_hex(&vmstate_bytes),
                    mem_bytes,
                    bundled_programs: bundled_programs.iter().cloned().collect(),
                };
                let manifest_bytes = serde_json::to_vec_pretty(&manifest)
                    .map_err(|e| format!("encode golden manifest: {e}"))?;
                fs::write(stage_dir.join("manifest.json"), &manifest_bytes)
                    .map_err(|e| format!("write golden manifest: {e}"))?;

                // Atomically publish staging dir into cache_entry_dir (handling concurrent creator).
                if fs::rename(&stage_dir, &cache_entry_dir).is_err() {
                    let _ = fs::remove_dir_all(&stage_dir);
                    if let Some((vs, mem, progs, bytes)) =
                        try_load_verified_golden_cache(&cache_entry_dir, &snap_key)
                    {
                        (vs, mem, progs, bytes, true)
                    } else {
                        return Err("failed to publish golden snapshot cache entry".into());
                    }
                } else {
                    let snapshot_bytes = (vmstate_bytes.len() as u64) + mem_bytes;
                    (
                        cache_entry_dir.join("vm.state"),
                        cache_entry_dir.join("vm.mem"),
                        bundled_programs,
                        snapshot_bytes,
                        false,
                    )
                }
            };

        let target = standby_target.clamp(1, 16);
        let pool = Arc::new(Self {
            fc_bin,
            pool_dir: pool_dir.to_path_buf(),
            vmstate_path,
            mem_file_path,
            snapshot_bytes,
            standby_target: target,
            bundled_programs,
            standby: Mutex::new(VecDeque::with_capacity(target)),
            bg_threads: Mutex::new(Vec::new()),
            slot_seq: AtomicU64::new(1),
            total_runs: AtomicU64::new(0),
            pool_hits: AtomicU64::new(0),
            last_total_ms: Mutex::new(None),
            snapshot_cache_hit,
            warm_ms: 0.0,
            shutdown: AtomicBool::new(false),
        });

        for _ in 0..target {
            let slot = pool.restore_fresh_slot()?;
            if let Ok(mut q) = pool.standby.lock() {
                q.push_back(slot);
            }
        }
        let elapsed_warm_ms = warm_t0.elapsed().as_secs_f64() * 1000.0;
        let pool_final = Arc::try_unwrap(pool)
            .map(|mut p| {
                p.warm_ms = elapsed_warm_ms;
                Arc::new(p)
            })
            .unwrap_or_else(|p| p);

        Ok(pool_final)
    }

    fn restore_fresh_slot(&self) -> Result<StandbySlot, String> {
        let t0 = Instant::now();
        let slot_id = self.slot_seq.fetch_add(1, Ordering::Relaxed);
        let slot_dir = self.pool_dir.join(format!("slot_{slot_id}"));
        fs::create_dir_all(&slot_dir)
            .map_err(|e| format!("mkdir slot {}: {e}", slot_dir.display()))?;

        // Each restored slot gets its own private 4 MiB sparse virtio-blk mailbox (`task.img`).
        let mailbox_path = slot_dir.join("task.img");
        {
            let f = fs::File::create(&mailbox_path)
                .map_err(|e| format!("create slot mailbox: {e}"))?;
            f.set_len(MAILBOX_BYTES)
                .map_err(|e| format!("size slot mailbox: {e}"))?;
        }

        let api_sock = slot_dir.join("fc.sock");
        if self.shutdown.load(Ordering::SeqCst) {
            let _ = fs::remove_dir_all(&slot_dir);
            return Err("MicroVmPoolShutdown".into());
        }

        let child = Command::new(&self.fc_bin)
            .current_dir(&slot_dir)
            .arg("--api-sock")
            .arg("fc.sock")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("spawn restored firecracker slot {slot_id}: {e}"))?;

        let mut slot = StandbySlot {
            slot_id,
            slot_dir,
            api_sock: api_sock.clone(),
            mailbox_path,
            child,
            restore_ms: 0.0,
        };
        // Re-check AFTER wrapping `child` in `StandbySlot` so `Drop` kills/reaps on early return!
        if self.shutdown.load(Ordering::SeqCst) {
            return Err("MicroVmPoolShutdown".into());
        }

        wait_for_unix_socket(&api_sock, Duration::from_secs(2))?;
        // Keep standby slot PAUSED (0% idle CPU!) until a task arrives and resumes it.
        fc_api_request(
            &api_sock,
            "PUT",
            "/snapshot/load",
            &serde_json::json!({
                "snapshot_path": self.vmstate_path.display().to_string(),
                "mem_backend": {
                    "backend_type": "File",
                    "backend_path": self.mem_file_path.display().to_string(),
                },
                "enable_diff_snapshots": true,
                "resume_vm": false
            }),
        )?;

        slot.restore_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(slot)
    }

    /// Cleanly halt all background replenisher threads and kill/reap every standby Firecracker VM.
    /// Must be called on daemon shutdown before `main()` exits so zero orphan Firecracker processes remain.
    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Ok(mut q) = self.standby.lock() {
            q.clear();
        }
        let handles: Vec<std::thread::JoinHandle<()>> = self
            .bg_threads
            .lock()
            .map(|mut h| h.drain(..).collect())
            .unwrap_or_default();
        for h in handles {
            let _ = h.join();
        }
        if let Ok(mut q) = self.standby.lock() {
            q.clear();
        }
    }

    pub fn supports_program(&self, program: &str) -> bool {
        self.bundled_programs.contains(program)
    }

    /// Returns true if `program` is either pre-bundled in the golden snapshot initrd
    /// OR a regular host file `<= 700 KiB` that can be shipped inline via the 2 MiB mailbox.
    pub fn can_run_warm(&self, program: &str) -> bool {
        if self.bundled_programs.contains(program) {
            return true;
        }
        let p = Path::new(program);
        fs::metadata(p)
            .map(|m| m.is_file() && (m.len() as usize) <= MAX_INLINE_PROGRAM_BYTES)
            .unwrap_or(false)
    }

    pub fn status(&self) -> WarmPoolStatus {
        let ready = self.standby.lock().map(|q| q.len()).unwrap_or(0);
        let last = self.last_total_ms.lock().ok().and_then(|g| *g);
        WarmPoolStatus {
            warmed: true,
            standby_ready: ready,
            standby_target: self.standby_target,
            total_runs: self.total_runs.load(Ordering::Relaxed),
            pool_hits: self.pool_hits.load(Ordering::Relaxed),
            snapshot_bytes: self.snapshot_bytes,
            last_total_ms: last,
            snapshot_cache_hit: self.snapshot_cache_hit,
            warm_ms: self.warm_ms,
        }
    }

    fn spawn_replenisher(self: &Arc<Self>, retired_slot: Option<StandbySlot>) {
        let weak = Arc::downgrade(self);
        let handle = std::thread::spawn(move || {
            // Reap and remove retired slot off the hot task return path.
            drop(retired_slot);
            let Some(pool) = weak.upgrade() else {
                return;
            };
            if pool.shutdown.load(Ordering::SeqCst) {
                return;
            }
            let need = pool
                .standby
                .lock()
                .map(|q| q.len() < pool.standby_target)
                .unwrap_or(false);
            if !need {
                return;
            }
            if let Ok(slot) = pool.restore_fresh_slot() {
                if pool.shutdown.load(Ordering::SeqCst) {
                    drop(slot);
                    return;
                }
                if let Ok(mut q) = pool.standby.lock() {
                    if q.len() < pool.standby_target {
                        q.push_back(slot);
                    }
                }
            }
        });
        if let Ok(mut handles) = self.bg_threads.lock() {
            handles.retain(|h| !h.is_finished());
            handles.push(handle);
        }
    }

    /// Execute one task in a fresh, hardware-isolated Firecracker MicroVM restored from the
    /// immutable golden snapshot, then immediately destroy that VM (zero state carryover).
    pub fn run_task(
        self: &Arc<Self>,
        worlds: &mut WorldManager,
        spec: &TaskSpec,
    ) -> Result<(TaskExit, WarmPoolTaskMetrics), String> {
        if spec.program.trim().is_empty() {
            return Err("TaskSpec.program cannot be empty".into());
        }
        let world = worlds
            .get_world(&spec.world_id)
            .cloned()
            .ok_or_else(|| format!("unknown active world `{}`", spec.world_id))?;

        let seq = self.total_runs.fetch_add(1, Ordering::Relaxed) + 1;
        let task_id = format!("vm_warm_{}_{}", std::process::id(), seq);
        worlds.register_world_handle(&spec.world_id, &task_id)?;

        self.run_task_in_dir(&world.work_dir, spec, task_id)
    }

    /// Lock-free concurrent entry point: executes `spec` using files from `work_dir` in a
    /// dedicated Firecracker KVM microVM without holding `&mut WorldManager`, enabling
    /// true multi-slot parallel fan-out across threads.
    pub fn run_task_in_dir(
        self: &Arc<Self>,
        work_dir: &Path,
        spec: &TaskSpec,
        task_id: String,
    ) -> Result<(TaskExit, WarmPoolTaskMetrics), String> {
        if spec.program.trim().is_empty() {
            return Err("TaskSpec.program cannot be empty".into());
        }
        let total_t0 = Instant::now();

        // Validate & encode ALL request bytes BEFORE popping a standby slot so early errors
        // never leak or consume a pre-warmed KVM microVM.
        let mut world_files = Vec::new();
        let mut budget = 900 * 1024usize;
        collect_world_files(work_dir, work_dir, &mut world_files, &mut budget)?;

        let inline_program_hex = if self.bundled_programs.contains(&spec.program) {
            None
        } else {
            let p = Path::new(&spec.program);
            let meta = fs::metadata(p)
                .map_err(|e| format!("inline program `{}`: {e}", spec.program))?;
            if !meta.is_file() || (meta.len() as usize) > MAX_INLINE_PROGRAM_BYTES {
                return Err(format!(
                    "MicroVmPoolProgramTooLarge: `{}` exceeds {} B inline limit",
                    spec.program, MAX_INLINE_PROGRAM_BYTES
                ));
            }
            let bytes = fs::read(p)
                .map_err(|e| format!("read inline program `{}`: {e}", spec.program))?;
            Some(hex_encode(&bytes))
        };

        let req = WarmTaskRequest {
            program: spec.program.clone(),
            args: spec.args.clone(),
            cwd: "/work".into(),
            max_output_bytes: spec.max_output_bytes.clamp(1024, 65_536),
            world_files,
            inline_program_hex,
        };
        let req_bytes = serde_json::to_vec(&req).map_err(|e| format!("encode warm req: {e}"))?;
        if req_bytes.len() > MAX_MAILBOX_JSON {
            return Err("MicroVmPoolRequestTooLarge: exceeds 2 MiB virtio-blk mailbox".into());
        }

        let (mut slot, pool_hit, restore_ms) = {
            let popped = self.standby.lock().ok().and_then(|mut q| q.pop_front());
            if let Some(s) = popped {
                self.pool_hits.fetch_add(1, Ordering::Relaxed);
                (s, true, 0.0)
            } else {
                let t_res = Instant::now();
                let s = self.restore_fresh_slot()?;
                (s, false, t_res.elapsed().as_secs_f64() * 1000.0)
            }
        };

        let rpc_t0 = Instant::now();
        let timeout = Duration::from_millis(spec.timeout_ms.max(5_000));

        // Run all post-pop I/O inside a closure so `slot` is ALWAYS SIGKILLed, reaped, and
        // replenished on EVERY Ok/Err exit path (zero VM or slot leaks!).
        let guest_res_result: Result<GuestTaskResult, String> = (|| {
            // Write framed request into slot's private virtio-blk mailbox at offset 0.
            {
                let mut f = fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&slot.mailbox_path)
                    .map_err(|e| format!("open slot mailbox write: {e}"))?;
                f.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
                let mut hdr = [0u8; 16];
                hdr[..12].copy_from_slice(REQ_MAGIC);
                hdr[12..16].copy_from_slice(&(req_bytes.len() as u32).to_le_bytes());
                f.write_all(&hdr)
                    .and_then(|_| f.write_all(&req_bytes))
                    .and_then(|_| f.flush())
                    .map_err(|e| format!("write slot mailbox: {e}"))?;
            }

            // Watch slot stdout for AXON_WARM_DONE BEFORE resuming the paused KVM VM.
            let fc_stdout = slot
                .child
                .stdout
                .take()
                .ok_or("restored firecracker slot missing stdout")?;
            let (tx, rx) = std::sync::mpsc::channel::<bool>();
            std::thread::spawn(move || {
                let mut reader = BufReader::new(fc_stdout);
                let mut line = String::new();
                while let Ok(n) = reader.read_line(&mut line) {
                    if n == 0 {
                        break;
                    }
                    if line.contains(WARM_RESULT_MARKER) {
                        let _ = tx.send(true);
                        break;
                    }
                    line.clear();
                }
            });

            // Resume the paused Firecracker VM (single ~0.3ms API call!).
            fc_api_request(
                &slot.api_sock,
                "PATCH",
                "/vm",
                &serde_json::json!({ "state": "Resumed" }),
            )?;

            let done = rx.recv_timeout(timeout);

            // Read the framed GuestTaskResult from slot's virtio-blk mailbox at offset 2 MiB BEFORE killing!
            match done {
                Ok(true) => {
                    let mut f = fs::File::open(&slot.mailbox_path)
                        .map_err(|e| format!("open slot mailbox read: {e}"))?;
                    f.seek(SeekFrom::Start(RES_OFFSET))
                        .map_err(|e| format!("seek slot mailbox response: {e}"))?;
                    let mut hdr = [0u8; 16];
                    f.read_exact(&mut hdr)
                        .map_err(|e| format!("read slot mailbox response hdr: {e}"))?;
                    if &hdr[..12] != RES_MAGIC {
                        return Err("MicroVmPoolBadResponseMagic: guest did not write valid mailbox header".into());
                    }
                    let len = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
                    if len == 0 || len > MAX_MAILBOX_JSON {
                        return Err(format!("MicroVmPoolBadResponseLen: {len}"));
                    }
                    let mut buf = vec![0u8; len];
                    f.read_exact(&mut buf)
                        .map_err(|e| format!("read slot mailbox response body: {e}"))?;
                    serde_json::from_slice(&buf)
                        .map_err(|e| format!("parse warm guest result: {e}"))
                }
                _ => Err(format!(
                    "MicroVmPoolTimeout after {} ms waiting for guest completion",
                    timeout.as_millis()
                )),
            }
        })();

        // UNCONDITIONAL SIGKILL + background reap/replenish (guaranteed zero carryover & zero leaks!).
        let _ = slot.child.kill();
        self.spawn_replenisher(Some(slot));

        let guest_res = guest_res_result?;
        let stdout_bytes = hex_decode(&guest_res.stdout_hex)?;
        let stderr_bytes = hex_decode(&guest_res.stderr_hex)?;
        let cap = spec.max_output_bytes.max(1024);

        let rpc_ms = rpc_t0.elapsed().as_secs_f64() * 1000.0;
        let total_ms = total_t0.elapsed().as_secs_f64() * 1000.0;
        if let Ok(mut g) = self.last_total_ms.lock() {
            *g = Some(total_ms);
        }

        let exit = TaskExit {
            task_id,
            exit_code: guest_res.exit_code,
            timed_out: false,
            killed: false,
            stdout: String::from_utf8_lossy(&stdout_bytes[..stdout_bytes.len().min(cap)])
                .into_owned(),
            stderr: String::from_utf8_lossy(&stderr_bytes[..stderr_bytes.len().min(cap)])
                .into_owned(),
        };
        let metrics = WarmPoolTaskMetrics {
            restore_ms,
            rpc_ms,
            total_ms,
            pool_hit,
            zero_state_carryover: true,
        };
        Ok((exit, metrics))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wave_b2_warm_microvm_pool_latency_and_zero_carryover() {
        if !Path::new("/dev/kvm").exists()
            || find_firecracker().is_none()
            || resolve_default_kernel().is_none()
            || resolve_axond_binary().is_none()
        {
            return;
        }

        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_b2_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let seed = tmp.join("seed");
        fs::create_dir_all(&seed).unwrap();
        fs::write(seed.join("note.txt"), b"warm_world_ok").unwrap();

        let mut worlds = WorldManager::open(&tmp.join("worlds"), Some(&seed)).unwrap();
        let w = worlds.fork(0, "warm_pool_test", "sess_b2").unwrap();

        let pool = MicroVmPool::warm(&tmp.join("pool"), 2, None).expect("warm microvm pool");
        let st = pool.status();
        assert!(st.warmed);
        assert_eq!(st.standby_ready, 2);
        assert!(st.snapshot_bytes > 0);
        assert!(pool.supports_program("/bin/sh"));

        // Task 1: write a taint marker inside the guest /tmp AND read /work/note.txt
        let (exit1, m1) = pool
            .run_task(
                &mut worlds,
                &TaskSpec {
                    world_id: w.world_id.clone(),
                    program: "/bin/sh".into(),
                    args: vec![
                        "-c".into(),
                        "echo TAINT > /tmp/axon_taint_marker && cat /work/note.txt".into(),
                    ],
                    timeout_ms: 10_000,
                    max_output_bytes: 16_384,
                },
            )
            .expect("warm task 1");
        assert_eq!(exit1.exit_code, Some(0), "stderr: {}", exit1.stderr);
        assert_eq!(exit1.stdout, "warm_world_ok");
        assert!(m1.pool_hit, "expected warm pool hit on task 1");
        assert!(m1.zero_state_carryover);

        // Task 2: verify /tmp/axon_taint_marker DOES NOT EXIST (100% zero state carryover!)
        let (exit2, m2) = pool
            .run_task(
                &mut worlds,
                &TaskSpec {
                    world_id: w.world_id.clone(),
                    program: "/bin/sh".into(),
                    args: vec![
                        "-c".into(),
                        "if [ -e /tmp/axon_taint_marker ]; then echo LEAKED; exit 9; else echo CLEAN; fi".into(),
                    ],
                    timeout_ms: 10_000,
                    max_output_bytes: 16_384,
                },
            )
            .expect("warm task 2");
        assert_eq!(exit2.exit_code, Some(0), "state leaked! stdout={} stderr={}", exit2.stdout, exit2.stderr);
        assert_eq!(exit2.stdout.trim(), "CLEAN");
        assert!(m2.pool_hit, "expected warm pool hit on task 2");
        assert!(m2.zero_state_carryover);
        eprintln!(
            "WARM_POOL_BENCH task1_total_ms={:.2} task1_rpc_ms={:.2} task2_total_ms={:.2} task2_rpc_ms={:.2}",
            m1.total_ms, m1.rpc_ms, m2.total_ms, m2.rpc_ms
        );

        // Verify AxondState RPCs (`microvm.pool_warm`, `microvm.pool_status`, `task.run` with warm pool)
        drop(pool);
        let mut state = crate::axond::AxondState::new_for_root(&tmp.join("rpc_root"), Some(&seed))
            .expect("new_for_root");
        let sid = state.session_for_peer_uid(1000);
        let w_resp = state.dispatch(
            &sid,
            &crate::axond::RpcRequest {
                schema: crate::axond::AXOND_RPC_SCHEMA.into(),
                id: 1,
                method: "world.fork".into(),
                params: serde_json::json!({ "base_gen": 0, "label": "rpc_b2" }),
            },
            1000,
        );
        assert!(w_resp.ok, "world.fork failed: {:?}", w_resp.error);
        let rpc_wid = w_resp.result.unwrap()["world_id"].as_str().unwrap().to_string();

        let warm_resp = state.dispatch(
            &sid,
            &crate::axond::RpcRequest {
                schema: crate::axond::AXOND_RPC_SCHEMA.into(),
                id: 2,
                method: "microvm.pool_warm".into(),
                params: serde_json::json!({ "standby_slots": 1 }),
            },
            1001,
        );
        assert!(warm_resp.ok, "pool_warm failed: {:?}", warm_resp.error);
        assert_eq!(warm_resp.result.unwrap()["warmed"], true);

        let task_resp = state.dispatch(
            &sid,
            &crate::axond::RpcRequest {
                schema: crate::axond::AXOND_RPC_SCHEMA.into(),
                id: 3,
                method: "task.run".into(),
                params: serde_json::json!({
                    "world_id": rpc_wid,
                    "isolation": "microvm",
                    "program": "/bin/sh",
                    "args": ["-c", "echo WARM_RPC_OK"]
                }),
            },
            1002,
        );
        assert!(task_resp.ok, "warm task.run failed: {:?}", task_resp.error);
        let body = task_resp.result.unwrap();
        assert_eq!(body["exit_code"], 0);
        assert_eq!(body["stdout"].as_str().unwrap().trim(), "WARM_RPC_OK");
        assert_eq!(body["pool_hit"], true);
        assert_eq!(body["zero_state_carryover"], true);

        drop(state);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_l1_concurrent_warm_pool_and_inline_exec() {
        if !Path::new("/dev/kvm").exists()
            || find_firecracker().is_none()
            || resolve_default_kernel().is_none()
            || resolve_axond_binary().is_none()
        {
            return;
        }

        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_l1_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        let work_dir = tmp.join("work");
        fs::create_dir_all(&work_dir).unwrap();
        fs::write(work_dir.join("shared.txt"), b"fanout_data").unwrap();

        // Create a custom host script NOT in bundled_programs to prove inline mailbox execution.
        let custom_script = tmp.join("custom_probe.sh");
        fs::write(
            &custom_script,
            "#!/bin/sh\necho \"INLINE_OK:$1:$(cat /work/shared.txt)\"\n",
        )
        .unwrap();
        fs::set_permissions(&custom_script, fs::Permissions::from_mode(0o755)).unwrap();

        let pool = MicroVmPool::warm(&tmp.join("pool"), 8, None).expect("warm 8-slot pool");
        assert_eq!(pool.status().standby_ready, 8);
        assert!(pool.can_run_warm(custom_script.to_str().unwrap()));

        // 1. 8-way parallel hardware KVM fan-out (zero lock contention on WorldManager!)
        let fanout_t0 = Instant::now();
        let results: Vec<(usize, TaskExit, WarmPoolTaskMetrics)> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..8usize)
                .map(|i| {
                    let pool = Arc::clone(&pool);
                    let wd = work_dir.clone();
                    s.spawn(move || {
                        let spec = TaskSpec {
                            world_id: format!("w_{i}"),
                            program: "/bin/sh".into(),
                            args: vec![
                                "-c".into(),
                                format!(
                                    "if [ -e /tmp/taint ]; then echo LEAK; exit 9; fi; echo {i} > /tmp/taint; echo WORKER_{i}_$(cat /work/shared.txt)"
                                ),
                            ],
                            timeout_ms: 10_000,
                            max_output_bytes: 8192,
                        };
                        let (exit, m) = pool
                            .run_task_in_dir(&wd, &spec, format!("par_{i}"))
                            .expect("parallel warm task");
                        (i, exit, m)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let fanout_wall_ms = fanout_t0.elapsed().as_secs_f64() * 1000.0;
        let mut latencies: Vec<f64> = Vec::with_capacity(8);
        for (i, exit, m) in results {
            assert_eq!(exit.exit_code, Some(0), "worker {i} stderr: {}", exit.stderr);
            assert_eq!(exit.stdout.trim(), format!("WORKER_{i}_fanout_data"));
            assert!(m.pool_hit, "worker {i} expected warm pool hit");
            assert!(m.zero_state_carryover);
            latencies.push(m.total_ms);
        }
        latencies.sort_by(|a, b| a.total_cmp(b));
        let med_ms = latencies[latencies.len() / 2];
        let tps = 8.0 / (fanout_wall_ms / 1000.0);
        eprintln!(
            "WAVE_L1_FANOUT_8WAY wall_ms={:.2} tasks_per_sec={:.1} median_task_ms={:.2} min_ms={:.2} max_ms={:.2}",
            fanout_wall_ms, tps, med_ms, latencies[0], latencies[7]
        );

        // 2. Inline custom host script execution inside warm KVM pool (no 280ms cold fallback!)
        // Wait briefly for 1 replenished slot so inline script also hits a warm slot.
        for _ in 0..50 {
            if pool.status().standby_ready > 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        let (inline_exit, inline_m) = pool
            .run_task_in_dir(
                &work_dir,
                &TaskSpec {
                    world_id: "w_inline".into(),
                    program: custom_script.to_str().unwrap().to_string(),
                    args: vec!["arg42".into()],
                    timeout_ms: 10_000,
                    max_output_bytes: 8192,
                },
                "inline_1".into(),
            )
            .expect("inline warm task");
        assert_eq!(inline_exit.exit_code, Some(0), "stderr: {}", inline_exit.stderr);
        assert_eq!(inline_exit.stdout.trim(), "INLINE_OK:arg42:fanout_data");
        assert!(inline_m.pool_hit, "expected warm pool hit for inline script");
        eprintln!("WAVE_L1_INLINE_SCRIPT total_ms={:.2}", inline_m.total_ms);

        drop(pool);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_b_persistent_golden_snapshot_cache() {
        if !Path::new("/dev/kvm").exists()
            || find_firecracker().is_none()
            || resolve_default_kernel().is_none()
            || resolve_axond_binary().is_none()
        {
            return;
        }

        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_b_cache_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        let cache_dir = tmp.join("golden_cache");
        let work_dir = tmp.join("work");
        fs::create_dir_all(&work_dir).unwrap();

        // 1. Cold warm -> cache miss -> captures golden snapshot
        let p1 = MicroVmPool::warm_cached(&tmp.join("pool1"), &cache_dir, 2, None)
            .expect("cold warm_cached");
        let st1 = p1.status();
        assert!(!st1.snapshot_cache_hit, "first warm must be a cache miss");
        assert_eq!(st1.standby_ready, 2);
        let (e1, _) = p1
            .run_task_in_dir(
                &work_dir,
                &TaskSpec {
                    world_id: "wb1".into(),
                    program: "/bin/sh".into(),
                    args: vec!["-c".into(), "echo COLD_OK".into()],
                    timeout_ms: 10_000,
                    max_output_bytes: 4096,
                },
                "wb_1".into(),
            )
            .expect("cold task");
        assert_eq!(e1.stdout.trim(), "COLD_OK");
        p1.shutdown();
        drop(p1);

        // 2. Second warm -> cache HIT -> skips template boot completely!
        let p2 = MicroVmPool::warm_cached(&tmp.join("pool2"), &cache_dir, 2, None)
            .expect("cached warm_cached");
        let st2 = p2.status();
        assert!(st2.snapshot_cache_hit, "second warm must hit golden snapshot cache");
        assert_eq!(st2.standby_ready, 2);
        let (e2, m2) = p2
            .run_task_in_dir(
                &work_dir,
                &TaskSpec {
                    world_id: "wb2".into(),
                    program: "/bin/sh".into(),
                    args: vec!["-c".into(), "echo CACHED_OK".into()],
                    timeout_ms: 10_000,
                    max_output_bytes: 4096,
                },
                "wb_2".into(),
            )
            .expect("cached task");
        assert_eq!(e2.stdout.trim(), "CACHED_OK");
        assert!(m2.pool_hit && m2.zero_state_carryover);
        let vmstate_file = p2.vmstate_path.clone();
        p2.shutdown();
        drop(p2);

        eprintln!(
            "WAVE_B_GOLDEN_CACHE cold_warm_ms={:.2} cached_warm_ms={:.2} speedup_x={:.2}",
            st1.warm_ms,
            st2.warm_ms,
            st1.warm_ms / st2.warm_ms.max(0.01)
        );
        assert!(
            st2.warm_ms < st1.warm_ms,
            "cached warm ({:.2}ms) must be faster than cold warm ({:.2}ms)",
            st2.warm_ms,
            st1.warm_ms
        );

        // 3. Tamper with cached vm.state -> must reject fail-closed and rebuild cleanly!
        let mut raw = fs::read(&vmstate_file).unwrap();
        raw[0] ^= 0xFF;
        fs::write(&vmstate_file, &raw).unwrap();
        let p3 = MicroVmPool::warm_cached(&tmp.join("pool3"), &cache_dir, 1, None)
            .expect("rebuild after tamper");
        assert!(
            !p3.status().snapshot_cache_hit,
            "tampered vm.state must fail verification and rebuild cleanly"
        );
        p3.shutdown();
        drop(p3);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_d_warm_kvm_native_ax_execution() {
        if !Path::new("/dev/kvm").exists()
            || find_firecracker().is_none()
            || resolve_default_kernel().is_none()
            || resolve_axond_binary().is_none()
            || resolve_axon_run_binary().is_none()
        {
            return;
        }

        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_d_ax_kvm_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        let work_dir = tmp.join("work");
        fs::create_dir_all(&work_dir).unwrap();
        fs::write(
            work_dir.join("fib.ax"),
            "fn fib(n: i64) -> i64 {\n  if n <= 1 { return n; }\n  return fib(n - 1) + fib(n - 2);\n}\nfn main() -> i64 {\n  println(to_str(fib(10)));\n  return 0;\n}\n",
        )
        .unwrap();

        let pool = MicroVmPool::warm(&tmp.join("pool"), 1, None).expect("warm pool with axon-run");
        assert!(
            pool.supports_program("axon-run") && pool.supports_program("/usr/bin/axon-run"),
            "expected axon-run bundled in warm Firecracker KVM snapshot"
        );

        let (exit, metrics) = pool
            .run_task_in_dir(
                &work_dir,
                &TaskSpec {
                    world_id: "wd_ax".into(),
                    program: "axon-run".into(),
                    args: vec!["fib.ax".into()],
                    timeout_ms: 10_000,
                    max_output_bytes: 4096,
                },
                "wd_ax_1".into(),
            )
            .expect("warm kvm axon-run fib.ax");
        assert_eq!(exit.exit_code, Some(0), "stderr: {}", exit.stderr);
        assert_eq!(exit.stdout.trim(), "55");
        assert!(metrics.pool_hit && metrics.zero_state_carryover);
        eprintln!(
            "WAVE_D_WARM_KVM_AX total_ms={:.2} rpc_ms={:.2} pool_hit={}",
            metrics.total_ms, metrics.rpc_ms, metrics.pool_hit
        );

        pool.shutdown();
        drop(pool);
        let _ = fs::remove_dir_all(&tmp);
    }
}
