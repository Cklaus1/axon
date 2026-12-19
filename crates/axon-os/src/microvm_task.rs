//! Wave T-1 — Hardware-Isolated Firecracker KVM MicroVM Task Executor (`isolation: "microvm"`).
//!
//! Spawns a fresh Firecracker KVM microVM running `axond --pid1-exec` as real Linux PID 1
//! inside an ephemeral initramfs containing the world's `work_dir` at `/work` (zero network,
//! zero shared host kernel attack surface, strict timeout + VMM kill, clean `reboot=k` exit).

use std::fs;
use std::io::Read;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::task::{TaskExit, TaskSpec};
use crate::world::WorldManager;

pub const VM_TASK_RESULT_MARKER: &str = "AXON_VM_TASK_RESULT ";
pub const VM_TASK_CHUNK_MARKER: &str = "AXON_VM_TASK_CHUNK ";

static MICROVM_SEQ: AtomicU64 = AtomicU64::new(1);

fn default_guest_max_output() -> usize {
    65_536
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuestTaskPayload {
    pub program: String,
    pub args: Vec<String>,
    pub cwd: String,
    #[serde(default = "default_guest_max_output")]
    pub max_output_bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuestTaskChunk {
    pub stream: String,
    pub seq: usize,
    pub hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuestTaskResult {
    pub exit_code: Option<i32>,
    pub stdout_hex: String,
    pub stderr_hex: String,
}

/// Zero-dependency lowercase hex encoder.
pub fn hex_encode(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0f) as usize] as char);
    }
    out
}

/// Zero-dependency hex decoder.
pub fn hex_decode(hex: &str) -> Result<Vec<u8>, String> {
    let raw = hex.trim().as_bytes();
    if raw.len() % 2 != 0 {
        return Err("hex_decode: odd input length".into());
    }
    let val = |c: u8| -> Result<u8, String> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err(format!("hex_decode: invalid hex byte 0x{c:02x}")),
        }
    };
    let mut out = Vec::with_capacity(raw.len() / 2);
    for pair in raw.chunks_exact(2) {
        out.push((val(pair[0])? << 4) | val(pair[1])?);
    }
    Ok(out)
}

pub fn find_firecracker() -> Option<PathBuf> {
    for cand in ["/usr/local/bin/firecracker", "/usr/bin/firecracker"] {
        let p = Path::new(cand);
        if p.is_file() {
            return Some(p.to_path_buf());
        }
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let p = dir.join("firecracker");
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

pub fn resolve_default_kernel() -> Option<PathBuf> {
    if let Ok(env_k) = std::env::var("AXON_MICROVM_KERNEL") {
        let p = PathBuf::from(env_k);
        if p.is_file() {
            return Some(p);
        }
    }
    let manifest_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(Path::to_path_buf);
    let mut candidates = vec![
        PathBuf::from("dist/guest-linux/vmlinux-axon-microvm"),
        PathBuf::from("dist/guest-linux/vmlinux"),
    ];
    if let Some(root) = manifest_root {
        candidates.push(root.join("dist/guest-linux/vmlinux-axon-microvm"));
        candidates.push(root.join("dist/guest-linux/vmlinux"));
    }
    candidates
        .into_iter()
        .find(|p| p.is_file())
        .map(|p| fs::canonicalize(&p).unwrap_or(p))
}

pub fn resolve_axond_binary() -> Option<PathBuf> {
    if let Ok(env_bin) = std::env::var("AXOND_BIN") {
        let p = PathBuf::from(env_bin);
        if p.is_file() {
            return Some(p);
        }
    }
    let manifest_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(Path::to_path_buf);
    // Prefer the tiny 100% static musl guest binary BEFORE current_exe(), so a dynamically
    // linked glibc host `axond` (e.g. built with `--features metal`) boots the 1.7 MiB static
    // musl binary inside Firecracker KVM guests without bundling glibc/LLVM shared libs.
    let mut musl_candidates = vec![PathBuf::from("target/x86_64-unknown-linux-musl/release/axond")];
    if let Some(ref root) = manifest_root {
        musl_candidates.push(root.join("target/x86_64-unknown-linux-musl/release/axond"));
    }
    if let Some(p) = musl_candidates.into_iter().find(|p| p.is_file()) {
        return Some(fs::canonicalize(&p).unwrap_or(p));
    }
    if let Ok(cur) = std::env::current_exe() {
        if cur.file_name().and_then(|n| n.to_str()) == Some("axond") && cur.is_file() {
            return Some(cur);
        }
    }
    let mut candidates = vec![
        PathBuf::from("target/release/axond"),
        PathBuf::from("target/debug/axond"),
    ];
    if let Some(root) = manifest_root {
        candidates.push(root.join("target/release/axond"));
        candidates.push(root.join("target/debug/axond"));
    }
    candidates
        .into_iter()
        .find(|p| p.is_file())
        .map(|p| fs::canonicalize(&p).unwrap_or(p))
}

pub(crate) fn bundle_ldd_libs(binary: &Path, initrd_root: &Path) -> Result<(), String> {
    let output = Command::new("ldd")
        .arg(binary)
        .output()
        .map_err(|e| format!("ldd {} failed: {e}", binary.display()))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    // Static musl binaries have no dynamic library dependencies.
    if !output.status.success()
        || stdout.contains("not a dynamic executable")
        || stdout.contains("statically linked")
        || stderr.contains("not a dynamic executable")
        || stderr.contains("statically linked")
    {
        return Ok(());
    }
    for line in stdout.lines() {
        let trimmed = line.trim();
        let lib_path = if let Some((_, rhs)) = trimmed.split_once("=>") {
            rhs.split_whitespace().next().filter(|s| s.starts_with('/'))
        } else {
            trimmed
                .split_whitespace()
                .next()
                .filter(|s| s.starts_with('/'))
        };
        let Some(lib_str) = lib_path else {
            continue;
        };
        let src = Path::new(lib_str);
        if !src.is_file() {
            continue;
        }
        let rel = lib_str.trim_start_matches('/');
        let dst = initrd_root.join(rel);
        if dst.exists() {
            continue;
        }
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        fs::copy(src, &dst)
            .map_err(|e| format!("copy lib {} -> {}: {e}", src.display(), dst.display()))?;
    }
    Ok(())
}

fn copy_world_files_into_initrd(src: &Path, dst: &Path, max_bytes: &mut usize) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("mkdir {}: {e}", dst.display()))?;
    if !src.exists() {
        return Ok(());
    }
    for ent in fs::read_dir(src).map_err(|e| format!("read_dir {}: {e}", src.display()))? {
        let ent = ent.map_err(|e| e.to_string())?;
        let name = ent.file_name();
        if name.to_str() == Some(".axon_target") {
            continue;
        }
        let sp = ent.path();
        let dp = dst.join(&name);
        let meta = fs::symlink_metadata(&sp).map_err(|e| e.to_string())?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            copy_world_files_into_initrd(&sp, &dp, max_bytes)?;
        } else if meta.is_file() {
            let sz = meta.len() as usize;
            if sz > *max_bytes {
                return Err(format!(
                    "MicroVmWorldTooLarge: world payload exceeds initrd cap at {}",
                    sp.display()
                ));
            }
            *max_bytes -= sz;
            fs::copy(&sp, &dp).map_err(|e| format!("copy world file: {e}"))?;
        }
    }
    Ok(())
}

fn drain_reader<R: Read + Send + 'static>(mut reader: R) -> std::thread::JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        let mut out = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if out.len() < 256 * 1024 {
                        let take = (256 * 1024 - out.len()).min(n);
                        out.extend_from_slice(&buf[..take]);
                    }
                }
                Err(_) => break,
            }
        }
        out
    })
}

/// Execute `spec` inside an ephemeral hardware-virtualized Firecracker KVM microVM running
/// `axond --pid1-exec` as real Linux PID 1. Zero shared host kernel, zero network, clean teardown.
pub fn run_microvm_task(
    worlds: &mut WorldManager,
    spec: &TaskSpec,
    kernel_override: Option<&Path>,
) -> Result<TaskExit, String> {
    if spec.program.trim().is_empty() {
        return Err("TaskSpec.program cannot be empty".into());
    }
    let world = worlds
        .get_world(&spec.world_id)
        .cloned()
        .ok_or_else(|| format!("unknown active world `{}`", spec.world_id))?;

    if !Path::new("/dev/kvm").exists() {
        return Err("MicroVmUnavailable: /dev/kvm not present".into());
    }
    let fc_bin = find_firecracker()
        .ok_or_else(|| "MicroVmUnavailable: firecracker binary not found".to_string())?;
    let kernel_path = kernel_override
        .map(Path::to_path_buf)
        .or_else(resolve_default_kernel)
        .ok_or_else(|| "MicroVmUnavailable: guest vmlinux kernel not found".to_string())?;
    let axond_bin = resolve_axond_binary()
        .ok_or_else(|| "MicroVmUnavailable: axond binary not found".to_string())?;

    let seq = MICROVM_SEQ.fetch_add(1, Ordering::Relaxed);
    let task_id = format!("vm_task_{}_{}", std::process::id(), seq);
    worlds.register_world_handle(&spec.world_id, &task_id)?;

    let tmp = std::env::temp_dir().join(format!("axon_microvm_task_{}_{}", std::process::id(), seq));
    let _ = fs::remove_dir_all(&tmp);
    let initrd = tmp.join("initrd");

    let run_result: Result<TaskExit, String> = (|| {
        for dir in ["sbin", "bin", "proc", "sys", "dev", "run", "tmp", "etc", "work"] {
            fs::create_dir_all(initrd.join(dir)).map_err(|e| format!("mkdir initrd/{dir}: {e}"))?;
        }

        // 1. Copy axond + its shared libraries
        let guest_axond = initrd.join("sbin/axond");
        fs::copy(&axond_bin, &guest_axond)
            .map_err(|e| format!("copy axond: {e}"))?;
        fs::set_permissions(&guest_axond, fs::Permissions::from_mode(0o755))
            .map_err(|e| e.to_string())?;
        bundle_ldd_libs(&axond_bin, &initrd)?;

        // 2. Copy requested program + its shared libraries into the initrd
        let host_prog = Path::new(&spec.program);
        if host_prog.is_absolute() && host_prog.is_file() {
            let rel = spec.program.trim_start_matches('/');
            let guest_prog = initrd.join(rel);
            if let Some(parent) = guest_prog.parent() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            if !guest_prog.exists() {
                fs::copy(host_prog, &guest_prog)
                    .map_err(|e| format!("copy program `{}`: {e}", spec.program))?;
                fs::set_permissions(&guest_prog, fs::Permissions::from_mode(0o755))
                    .map_err(|e| e.to_string())?;
                bundle_ldd_libs(host_prog, &initrd)?;
            }
        }

        // 3. Copy world work_dir files into /work (capped at 16 MiB for fast initrd boot)
        let mut budget = 16 * 1024 * 1024usize;
        copy_world_files_into_initrd(&world.work_dir, &initrd.join("work"), &mut budget)?;

        // 4. Write /etc/axon_task.json
        let payload = GuestTaskPayload {
            program: spec.program.clone(),
            args: spec.args.clone(),
            cwd: "/work".into(),
            max_output_bytes: spec.max_output_bytes.clamp(1024, 65_536),
        };
        let payload_bytes = serde_json::to_vec(&payload).map_err(|e| e.to_string())?;
        fs::write(initrd.join("etc/axon_task.json"), payload_bytes)
            .map_err(|e| format!("write axon_task.json: {e}"))?;

        // 5. Pack initrd.cpio.gz safely (paths passed via positional args, no shell interpolation)
        let initrd_gz = tmp.join("initrd.cpio.gz");
        let pack_status = Command::new("/bin/sh")
            .args([
                "-c",
                "cd \"$1\" && find . -print0 | cpio --null -o --format=newc --quiet | gzip -1 > \"$2\"",
                "--",
            ])
            .arg(&initrd)
            .arg(&initrd_gz)
            .status()
            .map_err(|e| format!("pack initrd failed: {e}"))?;
        if !pack_status.success() {
            return Err("pack initrd.cpio.gz failed".into());
        }

        // 6. Write Firecracker config JSON (zero drives, zero network, 2 vCPU / 256 MiB)
        let fc_cfg_path = tmp.join("fc_config.json");
        let fc_cfg = serde_json::json!({
            "boot-source": {
                "kernel_image_path": kernel_path.to_string_lossy(),
                "initrd_path": initrd_gz.to_string_lossy(),
                "boot_args": "console=ttyS0 reboot=k panic=1 pci=off nomodules quiet printk.devkmsg=on rdinit=/sbin/axond -- --pid1-exec"
            },
            "drives": [],
            "machine-config": {
                "vcpu_count": 2,
                "mem_size_mib": 256
            }
        });
        fs::write(
            &fc_cfg_path,
            serde_json::to_vec_pretty(&fc_cfg).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("write fc_config.json: {e}"))?;

        // 7. Spawn Firecracker KVM microVM with strict timeout + non-blocking drain threads
        let mut child = Command::new(&fc_bin)
            .args(["--no-api", "--config-file"])
            .arg(&fc_cfg_path)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawn firecracker failed: {e}"))?;

        let out_h = child.stdout.take().map(drain_reader);
        let err_h = child.stderr.take().map(drain_reader);

        let start = Instant::now();
        let deadline = start + Duration::from_millis(spec.timeout_ms.max(2000));
        let mut timed_out = false;
        let mut killed = false;

        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        timed_out = true;
                        killed = true;
                        let _ = child.kill();
                        let _ = child.wait();
                        break;
                    }
                    let step = if start.elapsed() < Duration::from_millis(100) {
                        Duration::from_millis(2)
                    } else {
                        Duration::from_millis(10)
                    };
                    std::thread::sleep(step);
                }
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("firecracker wait error: {e}"));
                }
            }
        }

        let serial_bytes = out_h.and_then(|h| h.join().ok()).unwrap_or_default();
        let fc_err_bytes = err_h.and_then(|h| h.join().ok()).unwrap_or_default();
        let serial_text = String::from_utf8_lossy(&serial_bytes);

        if timed_out {
            return Ok(TaskExit {
                task_id,
                exit_code: None,
                timed_out: true,
                killed,
                stdout: String::new(),
                stderr: format!(
                    "MicroVmTimeout after {}ms: {}",
                    spec.timeout_ms,
                    String::from_utf8_lossy(&fc_err_bytes)
                ),
            });
        }

        // Parse multi-chunk AXON_VM_TASK_CHUNK records + final AXON_VM_TASK_RESULT marker
        let mut out_chunks: Vec<(usize, Vec<u8>)> = Vec::new();
        let mut err_chunks: Vec<(usize, Vec<u8>)> = Vec::new();
        let mut parsed: Option<GuestTaskResult> = None;

        for line in serial_text.lines() {
            if let Some(idx) = line.find(VM_TASK_CHUNK_MARKER) {
                let json_part = line[idx + VM_TASK_CHUNK_MARKER.len()..].trim();
                if let Ok(chunk) = serde_json::from_str::<GuestTaskChunk>(json_part) {
                    if let Ok(bytes) = hex_decode(&chunk.hex) {
                        if chunk.stream == "out" {
                            out_chunks.push((chunk.seq, bytes));
                        } else if chunk.stream == "err" {
                            err_chunks.push((chunk.seq, bytes));
                        }
                    }
                }
            } else if parsed.is_none() {
                if let Some(idx) = line.find(VM_TASK_RESULT_MARKER) {
                    let json_part = line[idx + VM_TASK_RESULT_MARKER.len()..].trim();
                    if let Ok(res) = serde_json::from_str::<GuestTaskResult>(json_part) {
                        parsed = Some(res);
                    }
                }
            }
        }

        let Some(res) = parsed else {
            return Err(format!(
                "MicroVmMissingResult: guest exited without `{VM_TASK_RESULT_MARKER}` marker (serial tail: {})",
                serial_text.lines().rev().take(12).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join(" | ")
            ));
        };

        out_chunks.sort_by_key(|(seq, _)| *seq);
        err_chunks.sort_by_key(|(seq, _)| *seq);

        let cap = spec.max_output_bytes.max(1024);
        let mut stdout_raw = Vec::new();
        for (_, b) in out_chunks {
            stdout_raw.extend_from_slice(&b);
        }
        if !res.stdout_hex.is_empty() {
            stdout_raw.extend_from_slice(&hex_decode(&res.stdout_hex)?);
        }
        let mut stderr_raw = Vec::new();
        for (_, b) in err_chunks {
            stderr_raw.extend_from_slice(&b);
        }
        if !res.stderr_hex.is_empty() {
            stderr_raw.extend_from_slice(&hex_decode(&res.stderr_hex)?);
        }
        stdout_raw.truncate(cap);
        stderr_raw.truncate(cap);

        Ok(TaskExit {
            task_id,
            exit_code: res.exit_code,
            timed_out: false,
            killed: false,
            stdout: String::from_utf8_lossy(&stdout_raw).into_owned(),
            stderr: String::from_utf8_lossy(&stderr_raw).into_owned(),
        })
    })();

    let _ = fs::remove_dir_all(&tmp);
    run_result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wave_t1_microvm_task_hardware_kvm_execution() {
        // 1. Hex roundtrip sanity
        let sample = b"hello\nworld\x00\xff";
        let enc = hex_encode(sample);
        assert_eq!(hex_decode(&enc).unwrap(), sample);
        assert!(hex_decode("abc").is_err());
        assert!(hex_decode("zz").is_err());

        // 2. Real hardware Firecracker KVM execution of a forked world command
        if !Path::new("/dev/kvm").exists()
            || find_firecracker().is_none()
            || resolve_default_kernel().is_none()
            || resolve_axond_binary().is_none()
        {
            return;
        }

        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_t1_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        let seed = tmp.join("seed");
        let root = tmp.join("root");
        fs::create_dir_all(&seed).unwrap();
        fs::write(seed.join("hello.txt"), "hello_from_world\n").unwrap();

        let mut worlds = WorldManager::open(&root, Some(&seed)).expect("open worlds");
        let w = worlds.fork(0, "kvm_task_test", "sess_t1").expect("fork");

        let exit = run_microvm_task(
            &mut worlds,
            &TaskSpec {
                world_id: w.world_id.clone(),
                program: "/bin/sh".into(),
                args: vec![
                    "-c".into(),
                    "read line < hello.txt && echo KVM_OK:$line".into(),
                ],
                timeout_ms: 10_000,
                max_output_bytes: 4096,
            },
            None,
        )
        .expect("run_microvm_task inside Firecracker KVM");

        assert_eq!(exit.exit_code, Some(0), "stderr: {}", exit.stderr);
        assert!(!exit.timed_out && !exit.killed);
        assert!(
            exit.stdout.contains("KVM_OK:hello_from_world"),
            "unexpected guest stdout: {:?}",
            exit.stdout
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_h1_microvm_multichunk_and_hardening() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("axon_os_wave_h1_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // 1. Live Firecracker KVM multi-chunk output (> 2,000 bytes, well beyond old 320B cap)
        if Path::new("/dev/kvm").exists()
            && find_firecracker().is_some()
            && resolve_default_kernel().is_some()
            && resolve_axond_binary().is_some()
        {
            let mut worlds = WorldManager::open(tmp.join("vm_root"), None).expect("open worlds");
            let w = worlds.fork(0, "multichunk", "sess_h1").expect("fork");
            let exit = run_microvm_task(
                &mut worlds,
                &TaskSpec {
                    world_id: w.world_id.clone(),
                    program: "/bin/sh".into(),
                    args: vec![
                        "-c".into(),
                        "i=0; while [ $i -lt 80 ]; do echo LINE_$i:0123456789abcdef0123456789; i=$((i+1)); done".into(),
                    ],
                    timeout_ms: 10_000,
                    max_output_bytes: 16_384,
                },
                None,
            )
            .expect("multichunk microvm task");
            assert_eq!(exit.exit_code, Some(0), "stderr: {}", exit.stderr);
            assert!(
                exit.stdout.len() >= 2000,
                "expected >= 2000 bytes of reassembled stdout, got {}",
                exit.stdout.len()
            );
            assert!(exit.stdout.contains("LINE_0:0123456789abcdef0123456789"));
            assert!(exit.stdout.contains("LINE_79:0123456789abcdef0123456789"));
        }

        // 2. Strict JSON isolation type check + intermediate symlink guard on pod_wasm
        let mut state = crate::axond::AxondState::new_for_root(&tmp.join("rpc_root"), None)
            .expect("new_for_root");
        let sid = state.session_for_peer_uid(1000);
        let fork = state.dispatch(
            &sid,
            &crate::axond::RpcRequest {
                schema: crate::axond::AXOND_RPC_SCHEMA.into(),
                id: 1,
                method: "world.fork".into(),
                params: serde_json::json!({ "base_gen": 0, "label": "h1_sec" }),
            },
            1000,
        );
        assert!(fork.ok);
        let wid = fork.result.unwrap()["world_id"].as_str().unwrap().to_string();

        // Non-string isolation value MUST fail closed
        let bad_iso = state.dispatch(
            &sid,
            &crate::axond::RpcRequest {
                schema: crate::axond::AXOND_RPC_SCHEMA.into(),
                id: 2,
                method: "task.run".into(),
                params: serde_json::json!({
                    "world_id": wid,
                    "isolation": 123,
                    "program": "/bin/true"
                }),
            },
            1001,
        );
        assert!(!bad_iso.ok, "non-string isolation must fail closed");

        // Intermediate symlink directory inside world.work_dir pointing outside MUST fail closed
        let outside_dir = tmp.join("outside_secret");
        fs::create_dir_all(&outside_dir).unwrap();
        fs::write(outside_dir.join("evil.wat"), "(module (func (export \"_start\")))").unwrap();
        let wdir = state.worlds.get_world(&wid).unwrap().work_dir.clone();
        std::os::unix::fs::symlink(&outside_dir, wdir.join("link_dir")).unwrap();

        let sym_escape = state.dispatch(
            &sid,
            &crate::axond::RpcRequest {
                schema: crate::axond::AXOND_RPC_SCHEMA.into(),
                id: 3,
                method: "task.run".into(),
                params: serde_json::json!({
                    "world_id": wid,
                    "isolation": "pod_wasm",
                    "program": "link_dir/evil.wat"
                }),
            },
            1002,
        );
        assert!(
            !sym_escape.ok,
            "intermediate symlink escape in pod_wasm must fail closed"
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
