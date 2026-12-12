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

/// Spawn and run a sandboxed worker inside `spec.world_id` with `PR_SET_NO_NEW_PRIVS`,
/// isolated process-group `killpg` timeout enforcement, stripped environment, and
/// per-world `CARGO_TARGET_DIR`.
pub fn run_sandboxed_task(worlds: &mut WorldManager, spec: &TaskSpec) -> Result<TaskExit, String> {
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

    let mut cmd = Command::new(&spec.program);
    cmd.args(&spec.args)
        .current_dir(&world.work_dir)
        .env_clear()
        .env("PATH", "/usr/local/bin:/usr/bin:/bin")
        .env("CARGO_TARGET_DIR", &world.target_dir)
        .env("AXON_WORLD_ID", &world.world_id)
        .env("AXON_TASK_ID", &task_id)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: `pre_exec` only calls async-signal-safe syscalls (`setpgid`, `prctl`).
        unsafe {
            cmd.pre_exec(|| {
                if libc::setpgid(0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                #[cfg(target_os = "linux")]
                {
                    if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                }
                Ok(())
            });
        }
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn sandboxed task `{}`: {e}", spec.program))?;
    let pid = child.id();
    let cap = spec.max_output_bytes.max(1024);

    let out_handle = child.stdout.take().map(|r| read_capped(r, cap));
    let err_handle = child.stderr.take().map(|r| read_capped(r, cap));

    let deadline = Instant::now() + Duration::from_millis(spec.timeout_ms.max(10));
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
                std::thread::sleep(Duration::from_millis(5));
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
}
