//! `axond` v0.2 — Authenticated AF_UNIX Length-Prefixed JSON-RPC Daemon binary.
//!
//! Supports:
//!   --root <DIR>              Root directory for world state
//!   --seed <DIR>              Seed directory for initial world generation
//!   --socket <PATH>           AF_UNIX socket path to listen on (`0600`)
//!   --max-connections <N>     Optional connection cap (useful for smoke tests)
//!   --self-check              Print JSON health/capabilities receipt and exit 0

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::Serialize;

static SHUTDOWN: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_shutdown_signal(_sig: libc::c_int) {
    SHUTDOWN.store(true, Ordering::Relaxed);
}

#[derive(Serialize)]
struct SelfCheckReceipt {
    status: &'static str,
    version: &'static str,
    schema: &'static str,
    metal_enabled: bool,
    capabilities: Vec<&'static str>,
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();

    // Option D: self-installing daemon (`axond install <subcommand> ...`)
    if args.get(1).map(|s| s.as_str()) == Some("install") {
        return match axon_os::installer::run_installer_cli(&args[2..]) {
            Ok(out) => {
                println!("{out}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("axond install: {e}");
                ExitCode::FAILURE
            }
        };
    }

    let mut root: Option<PathBuf> = None;
    let mut seed: Option<PathBuf> = None;
    let mut socket_path: Option<PathBuf> = None;
    let mut max_connections: Option<usize> = None;
    let mut self_check = false;
    let mut pid1_mode = false;
    let mut pid1_simulate = false;
    let mut pid1_smoke = false;
    let mut pid1_exec = false;
    let mut task_file: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--root" => {
                i += 1;
                if i < args.len() {
                    root = Some(PathBuf::from(&args[i]));
                }
            }
            "--seed" => {
                i += 1;
                if i < args.len() {
                    seed = Some(PathBuf::from(&args[i]));
                }
            }
            "--socket" => {
                i += 1;
                if i < args.len() {
                    socket_path = Some(PathBuf::from(&args[i]));
                }
            }
            "--max-connections" => {
                i += 1;
                if i < args.len() {
                    max_connections = args[i].parse::<usize>().ok();
                }
            }
            "--self-check" => {
                self_check = true;
            }
            "--pid1" => {
                pid1_mode = true;
            }
            "--pid1-simulate" => {
                pid1_mode = true;
                pid1_simulate = true;
            }
            "--pid1-smoke" => {
                pid1_mode = true;
                pid1_smoke = true;
            }
            "--smoke" => {
                pid1_smoke = true;
            }
            "--pid1-exec" => {
                pid1_mode = true;
                pid1_exec = true;
            }
            "--task-file" => {
                i += 1;
                if i < args.len() {
                    task_file = Some(PathBuf::from(&args[i]));
                }
            }
            _ => {}
        }
        i += 1;
    }

    if self_check {
        let receipt = SelfCheckReceipt {
            status: "ok",
            version: env!("CARGO_PKG_VERSION"),
            schema: axon_os::axond::AXOND_RPC_SCHEMA,
            metal_enabled: cfg!(feature = "metal"),
            capabilities: vec![
                "world.fork",
                "world.seal",
                "world.rollback",
                "world.destroy",
                "task.run",
                "route.decide",
                "route.record_outcome",
                "route.calibration",
                "model.kv_pin",
                "model.kv_lookup",
                "model.shadow_attach",
                "model.shadow_sample",
                "silicon.check_slice",
                "silicon.verify",
                "silicon.repair",
                "pod.run_wasm",
                "promote.evaluate",
                "promote.activate",
                "ledger.put_artifact",
                "ledger.get_artifact",
                "ledger.harvest_clean",
                "session.status",
            ],
        };
        println!("{}", serde_json::to_string_pretty(&receipt).unwrap());
        return ExitCode::SUCCESS;
    }

    if pid1_mode {
        use std::io::Write as _;

        let is_real_pid1 = std::process::id() == 1;
        let emit_pid1 = |text: &str| {
            let _ = writeln!(std::io::stdout(), "{text}");
            let _ = std::io::stdout().flush();
            if is_real_pid1 {
                if let Ok(mut kmsg) = std::fs::OpenOptions::new().write(true).open("/dev/kmsg") {
                    for line in text.lines() {
                        let msg = format!("<3>{line}\n");
                        let _ = kmsg.write_all(msg.as_bytes());
                    }
                }
            }
        };

        let sim = pid1_simulate || ((pid1_smoke || pid1_exec) && !is_real_pid1);
        let receipt = match axon_os::ab_boot::boot_pid1_plan(
            sim,
            None,
            axon_os::ab_boot::BootSlot::A,
        ) {
            Ok(r) => r,
            Err(e) => {
                emit_pid1(&format!("axond: pid1 plan error: {e}"));
                if is_real_pid1 {
                    let _ = axon_os::ab_boot::poweroff_if_pid1();
                }
                return ExitCode::FAILURE;
            }
        };

        if pid1_exec {
            let payload_path = task_file.unwrap_or_else(|| PathBuf::from("/etc/axon_task.json"));
            let exec_res = (|| -> Result<axon_os::microvm_task::GuestTaskResult, String> {
                let raw = std::fs::read(&payload_path)
                    .map_err(|e| format!("read {}: {e}", payload_path.display()))?;
                let payload: axon_os::microvm_task::GuestTaskPayload =
                    serde_json::from_slice(&raw).map_err(|e| format!("parse task json: {e}"))?;
                let mut cmd = std::process::Command::new(&payload.program);
                cmd.args(&payload.args)
                    .current_dir(&payload.cwd)
                    .env_clear()
                    .env("PATH", "/usr/local/bin:/usr/bin:/bin")
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::piped());
                #[cfg(target_os = "linux")]
                {
                    use std::os::unix::process::CommandExt;
                    unsafe {
                        cmd.pre_exec(|| {
                            if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                                return Err(std::io::Error::last_os_error());
                            }
                            Ok(())
                        });
                    }
                }
                let out = cmd
                    .output()
                    .map_err(|e| format!("exec `{}` failed: {e}", payload.program))?;
                let cap = payload.max_output_bytes.clamp(1024, 65_536);
                let out_slice = &out.stdout[..out.stdout.len().min(cap)];
                let err_slice = &out.stderr[..out.stderr.len().min(cap)];
                for (seq, chunk) in out_slice.chunks(300).enumerate() {
                    let rec = axon_os::microvm_task::GuestTaskChunk {
                        stream: "out".into(),
                        seq,
                        hex: axon_os::microvm_task::hex_encode(chunk),
                    };
                    let cline = format!(
                        "{}{}",
                        axon_os::microvm_task::VM_TASK_CHUNK_MARKER,
                        serde_json::to_string(&rec).unwrap_or_default()
                    );
                    emit_pid1(&cline);
                }
                for (seq, chunk) in err_slice.chunks(300).enumerate() {
                    let rec = axon_os::microvm_task::GuestTaskChunk {
                        stream: "err".into(),
                        seq,
                        hex: axon_os::microvm_task::hex_encode(chunk),
                    };
                    let cline = format!(
                        "{}{}",
                        axon_os::microvm_task::VM_TASK_CHUNK_MARKER,
                        serde_json::to_string(&rec).unwrap_or_default()
                    );
                    emit_pid1(&cline);
                }
                Ok(axon_os::microvm_task::GuestTaskResult {
                    exit_code: out.status.code(),
                    stdout_hex: String::new(),
                    stderr_hex: String::new(),
                })
            })();
            let result_obj = match exec_res {
                Ok(r) => r,
                Err(e) => axon_os::microvm_task::GuestTaskResult {
                    exit_code: Some(127),
                    stdout_hex: String::new(),
                    stderr_hex: axon_os::microvm_task::hex_encode(
                        &e.as_bytes()[..e.len().min(320)],
                    ),
                },
            };
            let line = format!(
                "{}{}",
                axon_os::microvm_task::VM_TASK_RESULT_MARKER,
                serde_json::to_string(&result_obj).unwrap_or_default()
            );
            emit_pid1(&line);
            if is_real_pid1 {
                let _ = axon_os::ab_boot::poweroff_if_pid1();
            }
            return if result_obj.exit_code == Some(0) {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            };
        }
        let ab_state = if is_real_pid1 {
            PathBuf::from("/run/axon_boot_state.json")
        } else {
            root.as_ref()
                .map(|r| r.join("boot_state.json"))
                .unwrap_or_else(|| std::env::temp_dir().join(format!("axon_boot_state_{}.json", std::process::id())))
        };
        if let Ok(mut ab_mgr) = axon_os::ab_boot::AbBootManager::open(&ab_state) {
            let _ = ab_mgr.commit_boot_healthy(axon_os::ab_boot::BootSlot::A);
        }
        if is_real_pid1 {
            emit_pid1(&format!(
                "{} pid={} simulated={} slot={:?} mounts={} services={}",
                receipt.ready_marker,
                receipt.pid,
                receipt.simulated,
                receipt.active_slot,
                receipt.mounts_planned.len(),
                receipt.services_planned.len()
            ));
        } else {
            let receipt_json = serde_json::to_string_pretty(&receipt).unwrap_or_default();
            emit_pid1(&receipt_json);
        }

        if pid1_smoke {
            use std::os::unix::net::UnixStream;
            use std::sync::Arc;

            let proc_pid = std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|s| {
                    s.lines()
                        .find(|l| l.starts_with("Pid:"))
                        .map(|l| l.trim().to_string())
                })
                .unwrap_or_else(|| format!("Pid:\t{}", std::process::id()));

            let smoke_base = if is_real_pid1 {
                PathBuf::from("/run/axond_vm_smoke")
            } else {
                std::env::temp_dir().join(format!("axond_vm_smoke_{}", std::process::id()))
            };
            let _ = std::fs::remove_dir_all(&smoke_base);
            let smoke_root = smoke_base.join("worlds");
            let smoke_sock = smoke_base.join("axond.sock");

            let listener = match axon_os::axond::bind_secure_socket(&smoke_sock) {
                Ok(l) => l,
                Err(e) => {
                    emit_pid1(&format!("axond: pid1-smoke bind failed: {e}"));
                    if is_real_pid1 {
                        let _ = axon_os::ab_boot::poweroff_if_pid1();
                    }
                    return ExitCode::FAILURE;
                }
            };
            let mut state = match axon_os::axond::AxondState::new_for_root(&smoke_root, None) {
                Ok(s) => s,
                Err(e) => {
                    emit_pid1(&format!("axond: pid1-smoke state init failed: {e}"));
                    if is_real_pid1 {
                        let _ = axon_os::ab_boot::poweroff_if_pid1();
                    }
                    return ExitCode::FAILURE;
                }
            };

            let stop = Arc::new(AtomicBool::new(false));
            let stop_srv = Arc::clone(&stop);
            let srv = std::thread::spawn(move || {
                axon_os::axond::run_server_loop(&listener, &mut state, &stop_srv, Some(1))
            });

            let rpc_res: Result<(String, String), String> = (|| {
                let mut stream = UnixStream::connect(&smoke_sock).map_err(|e| e.to_string())?;
                let mk = |id: u64, method: &str, params: serde_json::Value| axon_os::axond::RpcRequest {
                    schema: axon_os::axond::AXOND_RPC_SCHEMA.to_string(),
                    id,
                    method: method.to_string(),
                    params,
                };
                let r1 = axon_os::axond::rpc_call(&mut stream, &mk(1, "session.status", serde_json::json!({})))
                    .map_err(|e| e.to_string())?;
                if !r1.ok {
                    return Err(format!("session.status failed: {:?}", r1.error));
                }
                let r2 = axon_os::axond::rpc_call(
                    &mut stream,
                    &mk(2, "world.fork", serde_json::json!({ "base_gen": 0, "label": "vm_smoke" })),
                )
                .map_err(|e| e.to_string())?;
                if !r2.ok {
                    return Err(format!("world.fork failed: {:?}", r2.error));
                }
                let world_id = r2
                    .result
                    .as_ref()
                    .and_then(|v| v.get("world_id"))
                    .and_then(|v| v.as_str())
                    .ok_or("missing world_id")?
                    .to_string();
                let r3 = axon_os::axond::rpc_call(
                    &mut stream,
                    &mk(3, "world.seal", serde_json::json!({ "world_id": world_id, "tag": "v1" })),
                )
                .map_err(|e| e.to_string())?;
                if !r3.ok {
                    return Err(format!("world.seal failed: {:?}", r3.error));
                }
                let merkle = r3
                    .result
                    .as_ref()
                    .and_then(|v| v.get("merkle_sha256"))
                    .and_then(|v| v.as_str())
                    .ok_or("missing merkle_sha256")?
                    .to_string();
                Ok((world_id, merkle))
            })();

            stop.store(true, Ordering::Relaxed);
            let _ = srv.join();
            let _ = std::fs::remove_dir_all(&smoke_base);
            if !is_real_pid1 {
                let _ = std::fs::remove_file(&ab_state);
            }

            let exit_code = match rpc_res {
                Ok((world_id, merkle)) => {
                    emit_pid1(&format!(
                        "AXOND_VM_SMOKE_PASS proc=\"{proc_pid}\" world={world_id} merkle={merkle}"
                    ));
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    emit_pid1(&format!("AXOND_VM_SMOKE_FAIL: {e}"));
                    ExitCode::FAILURE
                }
            };
            if is_real_pid1 {
                let _ = axon_os::ab_boot::poweroff_if_pid1();
            }
            return exit_code;
        }

        return ExitCode::SUCCESS;
    }

    let sock = match socket_path {
        Some(p) => p,
        None => {
            eprintln!("axond: --socket <PATH> required for daemon mode");
            return ExitCode::FAILURE;
        }
    };

    let root_dir = root.unwrap_or_else(|| PathBuf::from("./axond_state"));

    // Install async-signal-safe SIGTERM & SIGINT shutdown handlers.
    unsafe {
        libc::signal(libc::SIGTERM, handle_shutdown_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGINT, handle_shutdown_signal as *const () as libc::sighandler_t);
    }

    let mut state = match axon_os::axond::AxondState::new_for_root(&root_dir, seed.as_deref()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("axond: failed to open root `{}`: {e}", root_dir.display());
            return ExitCode::FAILURE;
        }
    };

    let listener = match axon_os::axond::bind_secure_socket(&sock) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("axond: failed to bind `{}`: {e}", sock.display());
            return ExitCode::FAILURE;
        }
    };

    eprintln!("axond: listening on {} (mode 0600)", sock.display());
    let res = axon_os::axond::run_server_loop(&listener, &mut state, &SHUTDOWN, max_connections);
    let _ = std::fs::remove_file(&sock);

    match res {
        Ok(n) => {
            eprintln!("axond: shutdown cleanly after {n} connection(s)");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("axond: server error: {e}");
            ExitCode::FAILURE
        }
    }
}
