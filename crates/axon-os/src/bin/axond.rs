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
        let ab_state = root.as_ref().map(|r| r.join("boot_state.json")).unwrap_or_else(|| PathBuf::from("boot_state.json"));
        let mut ab_mgr = axon_os::ab_boot::AbBootManager::open(&ab_state)
            .map_err(|e| eprintln!("axond: pid1 ab_boot open: {e}"))
            .ok();
        let receipt = match axon_os::ab_boot::boot_pid1_plan(
            pid1_simulate,
            ab_mgr.as_mut(),
            axon_os::ab_boot::BootSlot::A,
        ) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("axond: pid1 plan error: {e}");
                return ExitCode::FAILURE;
            }
        };
        println!("{}", serde_json::to_string_pretty(&receipt).unwrap());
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
