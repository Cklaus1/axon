//! Phase 1B (`axond` v0.2) — Sandboxed `task.*` Worker Lifecycle
//! (`docs/AXON_OS_AI_RSI_SPEC.md` §3.1, `OS-I2`, `OS-I3`, `OS-I8`).
//!
//! Spawns worker processes strictly inside a `WorldManager` world directory with:
//! - Clean environment (`env_clear()` + explicit safe allowlist; strips
//!   `CUDA_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`, `LD_PRELOAD`, `AXON_APPROVAL_KEY`)
//! - Strictly per-world `CARGO_TARGET_DIR = world.target_dir`
//! - Isolated process group (`setpgid(0, 0)`) so timeouts kill the entire process tree (`killpg`)
//! - Linux kernel `PR_SET_NO_NEW_PRIVS` enforced in `pre_exec` (fail-closed)
//! - Bounded non-blocking pipe draining to prevent 64 KiB pipe-buffer deadlocks

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::world::WorldManager;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskSpec {
    pub world_id: String,
    pub program: String,
    pub args: Vec<String>,
    pub timeout_ms: u64,
    pub max_output_bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskExit {
    pub task_id: String,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub killed: bool,
    pub stdout: String,
    pub stderr: String,
}

/// Stage 1B confinement limits applied to a sandboxed task worker.
///
/// All fields are optional / default-off so that callers that don't need
/// confinement can simply pass `&TaskLimits::default()`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TaskLimits {
    /// RLIMIT_AS (virtual address space) ceiling in bytes. `None` = unlimited.
    pub rlimit_as_bytes: Option<u64>,
    /// RLIMIT_NPROC (max processes for the effective UID) ceiling. `None` = unlimited.
    pub rlimit_nproc: Option<u64>,
    /// If true, apply Landlock ABI v1 filesystem access control.
    pub enable_landlock: bool,
    /// Directories that should be read-only under Landlock.
    pub landlock_read_only_roots: Vec<std::path::PathBuf>,
    /// Root of the cgroups v2 hierarchy (e.g. `/sys/fs/cgroup`). `None` = skip cgroup limits.
    pub cgroup_root: Option<std::path::PathBuf>,
    /// Memory max in bytes for the cgroup. Requires `cgroup_root` to be set.
    pub cgroup_memory_max_bytes: Option<u64>,
    /// If true on Linux x86_64, install a strict `seccomp-bpf` syscall denylist in `pre_exec`.
    #[serde(default)]
    pub enable_seccomp: bool,
}

static TASK_SEQ: AtomicU64 = AtomicU64::new(1);

fn read_capped<R: Read + Send + 'static>(
    mut reader: R,
    cap: usize,
) -> std::thread::JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        let mut out = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if out.len() < cap {
                        let take = (cap - out.len()).min(n);
                        out.extend_from_slice(&buf[..take]);
                    }
                    // Continue draining remaining bytes so the child never blocks on a full pipe.
                }
                Err(_) => break,
            }
        }
        out
    })
}

// ============================================================================
// Linux Landlock ABI v1 & cgroups v2 helpers (Stage 1B)
// ============================================================================

#[cfg(target_os = "linux")]
const SYS_LANDLOCK_CREATE_RULESET: libc::c_long = 444;
#[cfg(target_os = "linux")]
const SYS_LANDLOCK_ADD_RULE: libc::c_long = 445;
#[cfg(target_os = "linux")]
const SYS_LANDLOCK_RESTRICT_SELF: libc::c_long = 446;
#[cfg(target_os = "linux")]
const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1;
#[cfg(target_os = "linux")]
const LANDLOCK_RULE_PATH_BENEATH: u32 = 1;
#[cfg(target_os = "linux")]
const LANDLOCK_ACCESS_FS_ALL_V1: u64 = 0x1FFF;
#[cfg(target_os = "linux")]
const LANDLOCK_ACCESS_FS_RO_EXEC: u64 = 0x000D; // EXECUTE | READ_FILE | READ_DIR

#[cfg(target_os = "linux")]
#[repr(C)]
struct LandlockRulesetAttr {
    handled_access_fs: u64,
}

#[cfg(target_os = "linux")]
#[repr(C, packed)]
struct LandlockPathBeneathAttr {
    allowed_access: u64,
    parent_fd: i32,
}

/// Query the Linux kernel's Landlock ABI version (`Some(ver >= 1)` if active, `None` otherwise).
pub fn landlock_abi_version() -> Option<i32> {
    #[cfg(target_os = "linux")]
    {
        let rc = unsafe {
            libc::syscall(
                SYS_LANDLOCK_CREATE_RULESET,
                std::ptr::null::<LandlockRulesetAttr>(),
                0usize,
                LANDLOCK_CREATE_RULESET_VERSION,
            )
        };
        if rc >= 1 {
            Some(rc as i32)
        } else {
            None
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[cfg(target_os = "linux")]
fn landlock_add_path_rule(ruleset_fd: i32, path: &Path, allowed_access: u64) {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    if !path.exists() {
        return;
    }
    let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) else {
        return;
    };
    let fd = unsafe { libc::open(cpath.as_ptr(), libc::O_PATH | libc::O_CLOEXEC) };
    if fd < 0 {
        return;
    }
    let attr = LandlockPathBeneathAttr {
        allowed_access,
        parent_fd: fd,
    };
    let _ = unsafe {
        libc::syscall(
            SYS_LANDLOCK_ADD_RULE,
            ruleset_fd,
            LANDLOCK_RULE_PATH_BENEATH,
            &attr as *const LandlockPathBeneathAttr,
            0u32,
        )
    };
    unsafe {
        libc::close(fd);
    }
}

#[cfg(target_os = "linux")]
fn build_landlock_ruleset(rw_dirs: &[&Path], ro_dirs: &[&Path]) -> std::io::Result<Option<i32>> {
    if landlock_abi_version().is_none() {
        return Ok(None);
    }
    let attr = LandlockRulesetAttr {
        handled_access_fs: LANDLOCK_ACCESS_FS_ALL_V1,
    };
    let ruleset_fd = unsafe {
        libc::syscall(
            SYS_LANDLOCK_CREATE_RULESET,
            &attr as *const LandlockRulesetAttr,
            std::mem::size_of::<LandlockRulesetAttr>(),
            0u32,
        )
    };
    if ruleset_fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let fd = ruleset_fd as i32;
    for dir in ro_dirs {
        landlock_add_path_rule(fd, dir, LANDLOCK_ACCESS_FS_RO_EXEC);
    }
    // Standard POSIX tools (e.g., git) open `/dev/null` O_RDWR; allow read+write on `/dev/null` only.
    landlock_add_path_rule(fd, Path::new("/dev/null"), 0x0006); // READ_FILE | WRITE_FILE
    for dir in rw_dirs {
        landlock_add_path_rule(fd, dir, LANDLOCK_ACCESS_FS_ALL_V1);
    }
    Ok(Some(fd))
}

/// Best-effort cgroups v2 memory limit attachment (returns `true` if applied, `false` when unprivileged).
pub fn try_apply_cgroup_v2_limits(
    cgroup_root: &Path,
    task_id: &str,
    pid: u32,
    mem_max_bytes: u64,
) -> bool {
    let cg_dir = cgroup_root.join(task_id);
    if std::fs::create_dir_all(&cg_dir).is_err() {
        return false;
    }
    if std::fs::write(cg_dir.join("memory.max"), format!("{mem_max_bytes}\n")).is_err() {
        let _ = std::fs::remove_dir(&cg_dir);
        return false;
    }
    if std::fs::write(cg_dir.join("cgroup.procs"), format!("{pid}\n")).is_err() {
        let _ = std::fs::remove_dir(&cg_dir);
        return false;
    }
    true
}

// ============================================================================
// Linux x86_64 seccomp-bpf syscall denylist (Wave L-4, zero-alloc const BPF)
// ============================================================================

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[repr(C)]
#[derive(Copy, Clone)]
struct SockFilter {
    code: u16,
    jt: u8,
    jf: u8,
    k: u32,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[repr(C)]
struct SockFprog {
    len: u16,
    filter: *const SockFilter,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const SECCOMP_BLOCKED_X86_64: [u32; 19] = [
    101, // ptrace
    155, // pivot_root
    161, // chroot
    165, // mount
    166, // umount2
    167, // swapon
    168, // swapoff
    169, // reboot
    175, // init_module
    176, // delete_module
    246, // kexec_load
    272, // unshare
    298, // perf_event_open
    308, // setns
    313, // finit_module
    320, // kexec_file_load
    321, // bpf
    323, // userfaultfd
    425, // io_uring_setup
];

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const fn build_x86_64_seccomp_filter() -> [SockFilter; 4 + 19 + 2] {
    const BPF_LD_W_ABS: u16 = 0x20;
    const BPF_JMP_JEQ_K: u16 = 0x15;
    const BPF_RET_K: u16 = 0x06;
    const AUDIT_ARCH_X86_64: u32 = 0xC000_003E;
    const SECCOMP_RET_KILL_PROCESS: u32 = 0x8000_0000;
    const SECCOMP_RET_ERRNO_EPERM: u32 = 0x0005_0001; // SECCOMP_RET_ERRNO | EPERM (1)
    const SECCOMP_RET_ALLOW: u32 = 0x7FFF_0000;

    let n = SECCOMP_BLOCKED_X86_64.len();
    let mut f = [SockFilter {
        code: BPF_RET_K,
        jt: 0,
        jf: 0,
        k: SECCOMP_RET_ALLOW,
    }; 4 + 19 + 2];

    // [0..=2]: Enforce AUDIT_ARCH_X86_64 to prevent 32-bit/x32 syscall number confusion.
    f[0] = SockFilter { code: BPF_LD_W_ABS, jt: 0, jf: 0, k: 4 };
    f[1] = SockFilter { code: BPF_JMP_JEQ_K, jt: 1, jf: 0, k: AUDIT_ARCH_X86_64 };
    f[2] = SockFilter { code: BPF_RET_K, jt: 0, jf: 0, k: SECCOMP_RET_KILL_PROCESS };
    // [3]: Load seccomp_data.nr (offset 0).
    f[3] = SockFilter { code: BPF_LD_W_ABS, jt: 0, jf: 0, k: 0 };

    // [4..4+n]: Jump to [5+n] (EPERM) if syscall matches any blocked number.
    let mut i = 0;
    while i < n {
        f[4 + i] = SockFilter {
            code: BPF_JMP_JEQ_K,
            jt: (n - i) as u8,
            jf: 0,
            k: SECCOMP_BLOCKED_X86_64[i],
        };
        i += 1;
    }
    // [4+n]: Default ALLOW
    f[4 + n] = SockFilter { code: BPF_RET_K, jt: 0, jf: 0, k: SECCOMP_RET_ALLOW };
    // [5+n]: Blocked -> EPERM
    f[5 + n] = SockFilter { code: BPF_RET_K, jt: 0, jf: 0, k: SECCOMP_RET_ERRNO_EPERM };
    f
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
static X86_64_SECCOMP_FILTER: [SockFilter; 4 + 19 + 2] = build_x86_64_seccomp_filter();

/// Spawn and run a sandboxed worker inside `spec.world_id` with default limits.
pub fn run_sandboxed_task(worlds: &mut WorldManager, spec: &TaskSpec) -> Result<TaskExit, String> {
    run_sandboxed_task_with_limits(worlds, spec, &TaskLimits::default())
}

/// Spawn and run a sandboxed worker inside `spec.world_id` with `PR_SET_NO_NEW_PRIVS`,
/// isolated process-group `killpg` timeout enforcement, stripped environment, per-world
/// `CARGO_TARGET_DIR`, optional Linux Landlock FS confinement, `RLIMIT_AS`/`RLIMIT_NPROC`,
/// and best-effort cgroups v2 memory caps.
pub fn run_sandboxed_task_with_limits(
    worlds: &mut WorldManager,
    spec: &TaskSpec,
    limits: &TaskLimits,
) -> Result<TaskExit, String> {
    if spec.program.trim().is_empty() {
        return Err("TaskSpec.program cannot be empty".into());
    }
    let world = worlds
        .get_world(&spec.world_id)
        .cloned()
        .ok_or_else(|| format!("unknown active world `{}`", spec.world_id))?;

    let seq = TASK_SEQ.fetch_add(1, Ordering::Relaxed);
    let task_id = format!("task_{}_{}", std::process::id(), seq);
    worlds.register_world_handle(&spec.world_id, &task_id)?;

    run_sandboxed_task_in_dir(
        &world.work_dir,
        &world.target_dir,
        &world.world_id,
        task_id,
        spec,
        limits,
    )
}

/// Lock-free sandboxed worker execution inside `(work_dir, target_dir)` without borrowing
/// `WorldManager`, enabling true multi-client concurrent execution inside `axond`.
pub fn run_sandboxed_task_in_dir(
    work_dir: &Path,
    target_dir: &Path,
    world_id: &str,
    task_id: String,
    spec: &TaskSpec,
    limits: &TaskLimits,
) -> Result<TaskExit, String> {
    if spec.program.trim().is_empty() {
        return Err("TaskSpec.program cannot be empty".into());
    }

    // Build Landlock ruleset FD in parent BEFORE spawn so `pre_exec` remains strictly async-signal-safe.
    #[cfg(target_os = "linux")]
    let landlock_fd: i32 = if limits.enable_landlock {
        let mut ro_owned: Vec<PathBuf> = vec![
            PathBuf::from("/usr"),
            PathBuf::from("/lib"),
            PathBuf::from("/lib64"),
            PathBuf::from("/bin"),
            PathBuf::from("/etc"),
            PathBuf::from("/proc"),
            PathBuf::from("/dev"),
        ];
        ro_owned.extend(limits.landlock_read_only_roots.iter().cloned());
        let ro_refs: Vec<&Path> = ro_owned.iter().map(|p| p.as_path()).collect();
        let rw_refs: Vec<&Path> = vec![work_dir, target_dir];
        match build_landlock_ruleset(&rw_refs, &ro_refs) {
            Ok(Some(fd)) => fd,
            Ok(None) => -1,
            Err(e) => return Err(format!("failed to create Landlock ruleset: {e}")),
        }
    } else {
        -1
    };

    let rlimit_as = limits.rlimit_as_bytes;
    let rlimit_nproc = limits.rlimit_nproc;
    let enable_seccomp = limits.enable_seccomp;

    let mut cmd = Command::new(&spec.program);
    cmd.args(&spec.args)
        .current_dir(work_dir)
        .env_clear()
        .env("PATH", "/usr/local/bin:/usr/bin:/bin")
        .env("CARGO_TARGET_DIR", target_dir)
        .env("AXON_WORLD_ID", world_id)
        .env("AXON_TASK_ID", &task_id)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: `pre_exec` only calls async-signal-safe syscalls (`setpgid`, `prctl`, `setrlimit`, `syscall`, `close`).
        unsafe {
            cmd.pre_exec(move || {
                if libc::setpgid(0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                #[cfg(target_os = "linux")]
                {
                    if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    if let Some(bytes) = rlimit_as {
                        let rl = libc::rlimit {
                            rlim_cur: bytes as libc::rlim_t,
                            rlim_max: bytes as libc::rlim_t,
                        };
                        if libc::setrlimit(libc::RLIMIT_AS, &rl) != 0 {
                            return Err(std::io::Error::last_os_error());
                        }
                    }
                    if let Some(procs) = rlimit_nproc {
                        let rl = libc::rlimit {
                            rlim_cur: procs as libc::rlim_t,
                            rlim_max: procs as libc::rlim_t,
                        };
                        if libc::setrlimit(libc::RLIMIT_NPROC, &rl) != 0 {
                            return Err(std::io::Error::last_os_error());
                        }
                    }
                    if landlock_fd >= 0 {
                        let rc = libc::syscall(SYS_LANDLOCK_RESTRICT_SELF, landlock_fd, 0u32);
                        let saved_err = std::io::Error::last_os_error();
                        libc::close(landlock_fd);
                        if rc != 0 {
                            return Err(saved_err);
                        }
                    }
                    #[cfg(target_arch = "x86_64")]
                    if enable_seccomp {
                        let prog = SockFprog {
                            len: X86_64_SECCOMP_FILTER.len() as u16,
                            filter: X86_64_SECCOMP_FILTER.as_ptr(),
                        };
                        if libc::prctl(
                            libc::PR_SET_SECCOMP,
                            libc::SECCOMP_MODE_FILTER,
                            &prog as *const SockFprog,
                            0,
                            0,
                        ) != 0
                        {
                            return Err(std::io::Error::last_os_error());
                        }
                    }
                }
                Ok(())
            });
        }
    }

    let spawn_res = cmd.spawn();
    #[cfg(target_os = "linux")]
    if landlock_fd >= 0 {
        unsafe {
            libc::close(landlock_fd);
        }
    }
    let mut child = spawn_res
        .map_err(|e| format!("failed to spawn sandboxed task `{}`: {e}", spec.program))?;
    let pid = child.id();

    let mut applied_cgroup_dir: Option<PathBuf> = None;
    if let (Some(cg_root), Some(mem_max)) = (&limits.cgroup_root, limits.cgroup_memory_max_bytes) {
        if try_apply_cgroup_v2_limits(cg_root, &task_id, pid, mem_max) {
            applied_cgroup_dir = Some(cg_root.join(&task_id));
        }
    }
    let cap = spec.max_output_bytes.max(1024);

    let out_handle = child.stdout.take().map(|r| read_capped(r, cap));
    let err_handle = child.stderr.take().map(|r| read_capped(r, cap));

    let start = Instant::now();
    let deadline = start + Duration::from_millis(spec.timeout_ms.max(10));
    let mut exit_code = None;
    let mut timed_out = false;
    let mut killed = false;

    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                exit_code = status.code();
                #[cfg(unix)]
                unsafe {
                    let _ = libc::kill(-(pid as libc::pid_t), libc::SIGKILL);
                }
                break;
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    killed = true;
                    #[cfg(unix)]
                    unsafe {
                        // Kill the entire isolated process group so spawned children cannot outlive timeout.
                        let _ = libc::kill(-(pid as libc::pid_t), libc::SIGKILL);
                    }
                    let _ = child.kill();
                    let _ = child.wait();
                    break;
                }
                let sleep_dur = if start.elapsed() < Duration::from_millis(50) {
                    Duration::from_micros(200)
                } else {
                    Duration::from_millis(2)
                };
                std::thread::sleep(sleep_dur);
            }
            Err(e) => {
                #[cfg(unix)]
                unsafe {
                    let _ = libc::kill(-(pid as libc::pid_t), libc::SIGKILL);
                }
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("try_wait failed on `{task_id}`: {e}"));
            }
        }
    }

    let stdout_bytes = out_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr_bytes = err_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    if let Some(cg_dir) = applied_cgroup_dir {
        let _ = std::fs::remove_dir(&cg_dir);
    }

    Ok(TaskExit {
        task_id,
        exit_code,
        timed_out,
        killed,
        stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
        stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::promote::{ArtifactAcl, ArtifactStore, TaintClass};
    use std::fs;

    #[test]
    fn test_wave_os4_task_sandbox_spawn_timeout_killpg_and_acl_hardening() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_os4_{pid}"));
        let seed = tmp.join("seed");
        let root = tmp.join("root");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&seed).unwrap();
        fs::write(seed.join("hello.txt"), "ok\n").unwrap();

        let mut worlds = WorldManager::open(&root, Some(&seed)).expect("open worlds");
        let w = worlds.fork(0, "task_test", "sess_t1").expect("fork");

        // 1. Clean sandboxed task: verify PR_SET_NO_NEW_PRIVS, cwd, per-world CARGO_TARGET_DIR, stripped env
        let exit = run_sandboxed_task(
            &mut worlds,
            &TaskSpec {
                world_id: w.world_id.clone(),
                program: "/bin/sh".into(),
                args: vec![
                    "-c".into(),
                    "grep NoNewPrivs /proc/self/status && pwd && env".into(),
                ],
                timeout_ms: 5000,
                max_output_bytes: 16384,
            },
        )
        .expect("sandboxed sh");
        assert_eq!(exit.exit_code, Some(0), "stderr: {}", exit.stderr);
        assert!(!exit.timed_out && !exit.killed);
        assert!(
            exit.stdout.contains("NoNewPrivs:\t1"),
            "PR_SET_NO_NEW_PRIVS must be 1 in kernel status:\n{}",
            exit.stdout
        );
        assert!(exit.stdout.contains("CARGO_TARGET_DIR="));
        assert!(!exit.stdout.contains("AXON_APPROVAL_KEY="));
        assert!(!exit.stdout.contains("CUDA_VISIBLE_DEVICES="));

        // 2. Timeout killpg kills sleeping child cleanly within budget
        let t0 = Instant::now();
        let exit_to = run_sandboxed_task(
            &mut worlds,
            &TaskSpec {
                world_id: w.world_id.clone(),
                program: "/bin/sleep".into(),
                args: vec!["10".into()],
                timeout_ms: 80,
                max_output_bytes: 1024,
            },
        )
        .expect("timeout sleep");
        assert!(exit_to.timed_out && exit_to.killed);
        assert!(t0.elapsed() < Duration::from_secs(2), "timeout killpg took too long");

        // 3. Multi-tenant ArtifactStore identical-bytes ACL isolation (Wave OS-2 hardening)
        let mut store = ArtifactStore::new();
        let d_a = store.put(
            b"shared_payload_bytes".to_vec(),
            ArtifactAcl {
                tenant: "tenant_a".into(),
                taint: TaintClass::Clean,
                attested_for_harvest: true,
            },
        );
        let d_b = store.put(
            b"shared_payload_bytes".to_vec(),
            ArtifactAcl {
                tenant: "tenant_b".into(),
                taint: TaintClass::UntrustedExternal,
                attested_for_harvest: false,
            },
        );
        assert_eq!(d_a, d_b);
        assert_eq!(store.harvest_clean_digests("tenant_a"), vec![d_a.clone()]);
        assert!(store.harvest_clean_digests("tenant_b").is_empty());
        assert!(store.get(&d_a, "tenant_a").is_ok());
        assert!(store.get(&d_a, "tenant_c").unwrap_err().starts_with("AccessDenied"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_stage1b_reflink_landlock_and_rlimit_confinement() {
        use std::os::unix::fs::MetadataExt;

        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_stage1b_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        let seed = tmp.join("seed");
        let root = tmp.join("root");
        fs::create_dir_all(&seed).unwrap();
        let src_file = seed.join("payload.bin");
        fs::write(&src_file, b"axon-os-stage1b-reflink-payload").unwrap();

        // 1. Verify copy_file_reflink_or_copy produces an independent file (never a hardlink)
        let dst_file = tmp.join("payload_copy.bin");
        let _reflinked = crate::world::copy_file_reflink_or_copy(&src_file, &dst_file)
            .expect("copy_file_reflink_or_copy");
        assert_eq!(fs::read(&src_file).unwrap(), fs::read(&dst_file).unwrap());
        let src_meta = fs::metadata(&src_file).unwrap();
        let dst_meta = fs::metadata(&dst_file).unwrap();
        assert_eq!(dst_meta.nlink(), 1, "must never create hardlinks");
        assert_ne!(src_meta.ino(), dst_meta.ino(), "must have distinct inode");

        // 2. Verify Landlock FS confinement + RLIMIT_AS in real Linux kernel
        let mut worlds = WorldManager::open(&root, Some(&seed)).expect("open worlds");
        let w = worlds.fork(0, "landlock_test", "sess_ll").expect("fork");
        let outside_probe = tmp.join("outside_forbidden.txt");

        let limits = TaskLimits {
            rlimit_as_bytes: Some(512 * 1024 * 1024),
            rlimit_nproc: None,
            enable_landlock: true,
            landlock_read_only_roots: vec![],
            cgroup_root: None,
            cgroup_memory_max_bytes: None,
            enable_seccomp: false,
        };

        // Writing inside world.work_dir MUST succeed under Landlock + RLIMIT_AS
        let inside_exit = run_sandboxed_task_with_limits(
            &mut worlds,
            &TaskSpec {
                world_id: w.world_id.clone(),
                program: "/bin/sh".into(),
                args: vec!["-c".into(), "echo inside_ok > inside.txt && cat inside.txt".into()],
                timeout_ms: 5000,
                max_output_bytes: 4096,
            },
            &limits,
        )
        .expect("inside write under landlock");
        assert_eq!(inside_exit.exit_code, Some(0), "stderr: {}", inside_exit.stderr);
        assert!(inside_exit.stdout.contains("inside_ok"));

        // Writing outside world.work_dir MUST be blocked by Linux Landlock when active
        if landlock_abi_version().is_some() {
            let outside_exit = run_sandboxed_task_with_limits(
                &mut worlds,
                &TaskSpec {
                    world_id: w.world_id.clone(),
                    program: "/bin/sh".into(),
                    args: vec![
                        "-c".into(),
                        format!("echo escaped > '{}'", outside_probe.display()),
                    ],
                    timeout_ms: 5000,
                    max_output_bytes: 4096,
                },
                &limits,
            )
            .expect("outside probe run");
            assert_ne!(
                outside_exit.exit_code,
                Some(0),
                "Landlock MUST block writes outside world.work_dir! stdout={} stderr={}",
                outside_exit.stdout,
                outside_exit.stderr
            );
            assert!(!outside_probe.exists(), "outside file must not have been created");
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_l4_seccomp_bpf_containment() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_l4_seccomp_{pid}"));
        let seed = tmp.join("seed");
        let root = tmp.join("root");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&seed).unwrap();

        let mut worlds = WorldManager::open(&root, Some(&seed)).expect("open worlds");
        let w = worlds.fork(0, "seccomp_test", "sess_sc").expect("fork");
        let limits = TaskLimits {
            enable_landlock: true,
            enable_seccomp: true,
            ..Default::default()
        };

        // 1. Verify kernel reports Seccomp: 2 (SECCOMP_MODE_FILTER) inside confined child
        let st_exit = run_sandboxed_task_with_limits(
            &mut worlds,
            &TaskSpec {
                world_id: w.world_id.clone(),
                program: "/bin/sh".into(),
                args: vec!["-c".into(), "grep '^Seccomp:' /proc/self/status".into()],
                timeout_ms: 5000,
                max_output_bytes: 4096,
            },
            &limits,
        )
        .expect("seccomp status probe");
        assert_eq!(st_exit.exit_code, Some(0), "stderr: {}", st_exit.stderr);
        assert!(
            st_exit.stdout.contains("Seccomp:\t2"),
            "expected Seccomp:\\t2, got: {:?}",
            st_exit.stdout
        );

        // 2. Verify blocked syscall SYS_unshare (272) returns -1 with errno == EPERM (1)
        //    while normal python3 execution succeeds cleanly.
        let py_probe = "import ctypes; libc = ctypes.CDLL(None, use_errno=True); rc = libc.syscall(272, 0); err = ctypes.get_errno(); print(f'rc={rc} err={err}')";
        let py_exit = run_sandboxed_task_with_limits(
            &mut worlds,
            &TaskSpec {
                world_id: w.world_id.clone(),
                program: "/usr/bin/python3".into(),
                args: vec!["-c".into(), py_probe.into()],
                timeout_ms: 5000,
                max_output_bytes: 4096,
            },
            &limits,
        )
        .expect("seccomp unshare probe");
        assert_eq!(py_exit.exit_code, Some(0), "stderr: {}", py_exit.stderr);
        assert_eq!(
            py_exit.stdout.trim(),
            "rc=-1 err=1",
            "SYS_unshare must be blocked with EPERM (1) by seccomp-bpf, got: {}",
            py_exit.stdout
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
