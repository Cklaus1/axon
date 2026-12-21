//! `axond` v0.2 — Authenticated AF_UNIX Length-Prefixed JSON-RPC Daemon binary.
//!
//! Supports:
//!   --root <DIR>              Root directory for world state
//!   --seed <DIR>              Seed directory for initial world generation
//!   --socket <PATH>           AF_UNIX socket path to listen on (`0600`)
//!   --max-connections <N>     Optional connection cap (useful for smoke tests)
//!   --warm-pool <N>           Pre-warm N paused Firecracker KVM slots on startup
//!   --pod-bridge <127.0.0.1:P> Opt-in localhost-only bearer-token HTTP bridge for Axon Pod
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
    let mut pid1_warm_agent = false;
    let mut task_file: Option<PathBuf> = None;
    let mut warm_pool_slots: Option<usize> = None;
    let mut pod_bridge_addr: Option<String> = None;
    let mut mc_bind_addr: Option<String> = None;
    let mut living_rsi_enabled = false;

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
            "--pid1-warm-agent" => {
                pid1_mode = true;
                pid1_warm_agent = true;
            }
            "--task-file" => {
                i += 1;
                if i < args.len() {
                    task_file = Some(PathBuf::from(&args[i]));
                }
            }
            "--warm-pool" => {
                i += 1;
                if i < args.len() {
                    warm_pool_slots = args[i].parse::<usize>().ok();
                }
            }
            "--pod-bridge" => {
                i += 1;
                if i < args.len() {
                    pod_bridge_addr = Some(args[i].clone());
                }
            }
            "--mc-bind" => {
                i += 1;
                if i < args.len() {
                    mc_bind_addr = Some(args[i].clone());
                }
            }
            "--living-rsi" => {
                living_rsi_enabled = true;
            }
            _ => {}
        }
        i += 1;
    }

    if !pid1_warm_agent
        && args
            .first()
            .map(|a| a.ends_with("axond_warm"))
            .unwrap_or(false)
    {
        pid1_mode = true;
        pid1_warm_agent = true;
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
                "world.ephemeral_run",
                "rsi.run_candidate",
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
                "microvm.pool_warm",
                "microvm.pool_status",
                "microvm.pool_drain",
                "promote.evaluate",
                "promote.activate",
                "ledger.put_artifact",
                "ledger.get_artifact",
                "ledger.harvest_clean",
                "session.status",
                "hw.probe",
                "hw.plan",
                "desktop.room_create",
                "desktop.room_list",
                "desktop.room_destroy",
                "desktop.context",
                "desktop.panic_kill",
                "desktop.hud",
                "desktop.plumbing",
                "pkg.install",
                "pkg.list",
                "pkg.rollback",
                "rsi.inbox_push",
                "rsi.inbox_list",
                "rsi.idle_tick",
                "rsi.pending_diffs",
                "rsi.approve_diff",
                "rsi.dismiss_diff",
                "rsi.pause",
                "rsi.resume",
                "rsi.self_heal",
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

        let sim = pid1_simulate || ((pid1_smoke || pid1_exec || pid1_warm_agent) && !is_real_pid1);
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

        if pid1_warm_agent {
            #[cfg(target_os = "linux")]
            {
                use std::io::{Read as _, Seek as _, SeekFrom};
                use std::os::unix::io::AsRawFd as _;

                const REQ_MAGIC: &[u8; 12] = b"AXON_REQ_V1\0";
                const RES_MAGIC: &[u8; 12] = b"AXON_RES_V1\0";
                const RES_OFFSET: u64 = 2 * 1024 * 1024;
                const MAX_MAILBOX_JSON: usize = 2 * 1024 * 1024 - 16;

                let run_warm = || -> Result<(), String> {
                    use std::os::unix::fs::PermissionsExt as _;

                    // Open /dev/vda ONCE before snapshot capture so resumed wakeups avoid
                    // repeated openat/close syscalls in the poll loop.
                    let mut vda = std::fs::OpenOptions::new()
                        .read(true)
                        .write(true)
                        .open("/dev/vda")
                        .map_err(|e| format!("open /dev/vda failed: {e}"))?;
                    let vda_fd = vda.as_raw_fd();

                    // Allow virtual address space reservations (e.g., 1 GiB thread stacks in
                    // `axon-run` or 4 GiB WASM guard regions) inside the small ephemeral microVM;
                    // physical RAM remains strictly bounded by Firecracker's `mem_size_mib`.
                    let _ = std::fs::write("/proc/sys/vm/overcommit_memory", b"1");

                    // Wave L-5: Best-effort in-guest warm-up right before golden Firecracker snapshot
                    // capture so the guest kernel's fork/exec slabs and /bin/busybox ELF page cache
                    // pages are already hot & resident inside the frozen snapshot.
                    let _ = std::process::Command::new("/bin/busybox")
                        .arg("echo").arg("warm")
                        .stdout(std::process::Stdio::null())
                        .stderr(std::process::Stdio::null())
                        .status();
                    let _ = std::process::Command::new("/bin/busybox")
                        .arg("ls").arg("/")
                        .stdout(std::process::Stdio::null())
                        .stderr(std::process::Stdio::null())
                        .status();
                    // Wave E: pre-warm bundled `/usr/bin/axon-run` ELF pages into guest page cache
                    // before golden Firecracker snapshot capture so warm `.ax` tasks avoid cold faults.
                    if std::path::Path::new("/usr/bin/axon-run").is_file() {
                        let warm_ax = "/tmp/_axon_warm.ax";
                        if std::fs::write(warm_ax, b"fn main() -> i64 { return 0; }\n").is_ok() {
                            let _ = std::process::Command::new("/usr/bin/axon-run")
                                .arg(warm_ax)
                                .stdout(std::process::Stdio::null())
                                .stderr(std::process::Stdio::null())
                                .status();
                            let _ = std::fs::remove_file(warm_ax);
                        }
                    }

                    // Signal host that PID 1 + /dev/vda are ready so the golden snapshot can be captured.
                    emit_pid1(&format!(
                        "{} pid={}",
                        axon_os::microvm_pool::WARM_POOL_READY_MARKER,
                        std::process::id()
                    ));

                    // Poll /dev/vda offset 0 with POSIX_FADV_DONTNEED so Linux page cache
                    // never serves stale pre-snapshot zeroes after snapshot restore.
                    // Because Firecracker holds standby VMs Paused (0% CPU) until task dispatch,
                    // a 50us poll interval gives near-instant wakeup on resume.
                    let req_json_bytes: Vec<u8> = loop {
                        unsafe {
                            let _ = libc::posix_fadvise(vda_fd, 0, 0, libc::POSIX_FADV_DONTNEED);
                        }
                        if vda.seek(SeekFrom::Start(0)).is_ok() {
                            let mut hdr = [0u8; 16];
                            if vda.read_exact(&mut hdr).is_ok() && &hdr[..12] == REQ_MAGIC {
                                let len = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]])
                                    as usize;
                                if len > 0 && len <= MAX_MAILBOX_JSON {
                                    let mut payload = vec![0u8; len];
                                    if vda.read_exact(&mut payload).is_ok() {
                                        break payload;
                                    }
                                }
                            }
                        }
                        std::thread::sleep(std::time::Duration::from_micros(50));
                    };

                    let res_obj = match serde_json::from_slice::<axon_os::microvm_pool::WarmTaskRequest>(
                        &req_json_bytes,
                    ) {
                        Ok(req) => {
                            let work_root = PathBuf::from("/work");
                            let _ = std::fs::create_dir_all(&work_root);
                            let mut mat_err = None;
                            for wf in &req.world_files {
                                match axon_os::pod::PodVfs::normalize_path(&wf.rel_path) {
                                    Ok(rel) => match axon_os::microvm_task::hex_decode(&wf.bytes_hex) {
                                        Ok(bytes) => {
                                            let dst = work_root.join(rel);
                                            if let Some(p) = dst.parent() {
                                                let _ = std::fs::create_dir_all(p);
                                            }
                                            if let Err(e) = std::fs::write(&dst, &bytes) {
                                                mat_err = Some(format!("write {}: {e}", dst.display()));
                                                break;
                                            }
                                        }
                                        Err(e) => {
                                            mat_err = Some(e);
                                            break;
                                        }
                                    },
                                    Err(e) => {
                                        mat_err = Some(e);
                                        break;
                                    }
                                }
                            }
                            let mut exec_program = req.program.clone();
                            if mat_err.is_none() {
                                if let Some(ref prog_hex) = req.inline_program_hex {
                                    match axon_os::microvm_task::hex_decode(prog_hex) {
                                        Ok(prog_bytes) => {
                                            let inline_path = PathBuf::from("/tmp/axon_inline_prog");
                                            if let Err(e) = std::fs::write(&inline_path, &prog_bytes)
                                                .and_then(|_| {
                                                    std::fs::set_permissions(
                                                        &inline_path,
                                                        std::fs::Permissions::from_mode(0o755),
                                                    )
                                                })
                                            {
                                                mat_err = Some(format!("write inline program: {e}"));
                                            } else {
                                                exec_program = "/tmp/axon_inline_prog".into();
                                            }
                                        }
                                        Err(e) => {
                                            mat_err = Some(format!("decode inline program: {e}"));
                                        }
                                    }
                                }
                            }
                            if let Some(e) = mat_err {
                                axon_os::microvm_task::GuestTaskResult {
                                    exit_code: Some(126),
                                    stdout_hex: String::new(),
                                    stderr_hex: axon_os::microvm_task::hex_encode(e.as_bytes()),
                                }
                            } else {
                                let mut cmd = std::process::Command::new(&exec_program);
                                cmd.args(&req.args)
                                    .current_dir(&req.cwd)
                                    .env_clear()
                                    .env("PATH", "/usr/local/bin:/usr/bin:/bin")
                                    .stdin(std::process::Stdio::null())
                                    .stdout(std::process::Stdio::piped())
                                    .stderr(std::process::Stdio::piped());
                                {
                                    use std::os::unix::process::CommandExt;
                                    unsafe {
                                        cmd.pre_exec(|| {
                                            if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0
                                            {
                                                return Err(std::io::Error::last_os_error());
                                            }
                                            Ok(())
                                        });
                                    }
                                }
                                match cmd.output() {
                                    Ok(out) => {
                                        let cap = req.max_output_bytes.clamp(1024, 65_536);
                                        let o = &out.stdout[..out.stdout.len().min(cap)];
                                        let e = &out.stderr[..out.stderr.len().min(cap)];
                                        axon_os::microvm_task::GuestTaskResult {
                                            exit_code: out.status.code(),
                                            stdout_hex: axon_os::microvm_task::hex_encode(o),
                                            stderr_hex: axon_os::microvm_task::hex_encode(e),
                                        }
                                    }
                                    Err(e) => axon_os::microvm_task::GuestTaskResult {
                                        exit_code: Some(127),
                                        stdout_hex: String::new(),
                                        stderr_hex: axon_os::microvm_task::hex_encode(
                                            format!("exec `{}` failed: {e}", exec_program).as_bytes(),
                                        ),
                                    },
                                }
                            }
                        }
                        Err(e) => axon_os::microvm_task::GuestTaskResult {
                            exit_code: Some(125),
                            stdout_hex: String::new(),
                            stderr_hex: axon_os::microvm_task::hex_encode(
                                format!("invalid warm task json: {e}").as_bytes(),
                            ),
                        },
                    };

                    let res_bytes = serde_json::to_vec(&res_obj).unwrap_or_default();
                    vda.seek(SeekFrom::Start(RES_OFFSET))
                        .map_err(|e| format!("seek /dev/vda: {e}"))?;
                    let mut hdr = [0u8; 16];
                    hdr[..12].copy_from_slice(RES_MAGIC);
                    hdr[12..16].copy_from_slice(&(res_bytes.len() as u32).to_le_bytes());
                    vda.write_all(&hdr)
                        .and_then(|_| vda.write_all(&res_bytes))
                        .and_then(|_| vda.sync_data())
                        .map_err(|e| format!("write /dev/vda response: {e}"))?;

                    emit_pid1(axon_os::microvm_pool::WARM_RESULT_MARKER);
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    Ok(())
                };

                if let Err(e) = run_warm() {
                    emit_pid1(&format!("axond: warm-agent error: {e}"));
                }
            }
            if is_real_pid1 {
                let _ = axon_os::ab_boot::poweroff_if_pid1();
            }
            return ExitCode::SUCCESS;
        }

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

    if let Some(slots) = warm_pool_slots.filter(|&n| n > 0) {
        let pool_dir = std::env::temp_dir().join(format!(
            "axon_os_daemon_pool_{}_{}",
            std::process::id(),
            slots
        ));
        match axon_os::microvm_pool::MicroVmPool::warm(&pool_dir, slots, None) {
            Ok(pool) => {
                let st = pool.status();
                eprintln!(
                    "axond: pre-warmed MicroVmPool ({}/{} paused KVM slots, snapshot={} B)",
                    st.standby_ready, st.standby_target, st.snapshot_bytes
                );
                state.microvm_pool = Some(pool);
            }
            Err(e) => {
                eprintln!("axond: warning: --warm-pool {slots} skipped ({e})");
            }
        }
    }

    let listener = match axon_os::axond::bind_secure_socket(&sock) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("axond: failed to bind `{}`: {e}", sock.display());
            return ExitCode::FAILURE;
        }
    };

    eprintln!("axond: listening on {} (mode 0600, multi-client concurrent)", sock.display());
    let state_arc = std::sync::Arc::new(std::sync::Mutex::new(state));
    let shutdown_arc = std::sync::Arc::new(AtomicBool::new(false));
    let mut pod_bridge_handle = if let Some(ref addr) = pod_bridge_addr {
        let explicit_tok = std::env::var("AXON_POD_BRIDGE_TOKEN").ok().filter(|t| !t.is_empty());
        match axon_os::pod_bridge::PodBridgeServer::start(
            addr,
            explicit_tok,
            std::sync::Arc::clone(&state_arc),
            std::sync::Arc::clone(&shutdown_arc),
        ) {
            Ok(h) => {
                use std::io::Write as _;
                use std::os::unix::fs::OpenOptionsExt as _;
                let tok_path = root_dir.join("pod_bridge.token");
                let _ = std::fs::remove_file(&tok_path);
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(&tok_path)
                {
                    let _ = f.write_all(h.token().as_bytes());
                }
                eprintln!(
                    "axond: pod-bridge listening on {} (token saved mode 0600 at {})",
                    h.rpc_url(),
                    tok_path.display()
                );
                Some(h)
            }
            Err(e) => {
                eprintln!("axond: pod-bridge failed: {e}");
                let _ = std::fs::remove_file(&sock);
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };
    let mut mc_server_handle = if let Some(ref addr) = mc_bind_addr {
        let explicit_tok = std::env::var("AXON_MC_TOKEN").ok().filter(|t| !t.is_empty());
        match axon_os::mc_server::MissionControlServer::start(
            addr,
            explicit_tok,
            std::sync::Arc::clone(&state_arc),
            std::sync::Arc::clone(&shutdown_arc),
        ) {
            Ok(h) => {
                use std::io::Write as _;
                use std::os::unix::fs::OpenOptionsExt as _;
                let tok_path = root_dir.join("mc_server.token");
                let _ = std::fs::remove_file(&tok_path);
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(&tok_path)
                {
                    let _ = f.write_all(h.token().as_bytes());
                }
                eprintln!(
                    "axond: mission-control listening on {} (token saved mode 0600 at {})",
                    h.url(),
                    tok_path.display()
                );
                Some(h)
            }
            Err(e) => {
                eprintln!("axond: mission-control failed: {e}");
                let _ = std::fs::remove_file(&sock);
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };
    let mut overnight_worker_handle = if living_rsi_enabled {
        let cfg = axon_os::overnight_rsi::OvernightWorkerConfig::default();
        match axon_os::overnight_rsi::OvernightRsiWorker::start(
            std::sync::Arc::clone(&state_arc),
            cfg,
            std::sync::Arc::clone(&shutdown_arc),
        ) {
            Ok(w) => {
                eprintln!("axond: living-rsi shadow overnight worker active (device=gpu0, shadow_only=true)");
                Some(w)
            }
            Err(e) => {
                eprintln!("axond: living-rsi failed: {e}");
                let _ = std::fs::remove_file(&sock);
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };
    let stop_watcher = std::sync::Arc::clone(&shutdown_arc);
    let watcher = std::thread::spawn(move || {
        while !stop_watcher.load(Ordering::Relaxed) {
            if SHUTDOWN.load(Ordering::Relaxed) {
                stop_watcher.store(true, Ordering::Relaxed);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    });
    let res = axon_os::axond::run_server_loop_concurrent(
        &listener,
        std::sync::Arc::clone(&state_arc),
        &shutdown_arc,
        max_connections,
    );
    shutdown_arc.store(true, Ordering::Relaxed);
    if let Some(ref mut h) = pod_bridge_handle {
        h.shutdown();
    }
    if let Some(ref mut h) = mc_server_handle {
        h.shutdown();
    }
    if let Some(ref mut w) = overnight_worker_handle {
        w.shutdown();
    }
    let _ = watcher.join();
    if let Ok(guard) = state_arc.lock() {
        if let Some(ref pool) = guard.microvm_pool {
            pool.shutdown();
        }
    }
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
