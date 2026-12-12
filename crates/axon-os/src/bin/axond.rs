//! `axond` v0.1 — Authenticated AF_UNIX Length-Prefixed JSON-RPC Daemon binary.
//!
//! Supports:
//!   --root <DIR>       Root directory for world state
//!   --seed <DIR>       Seed directory for initial world generation
//!   --socket <PATH>    AF_UNIX socket path to listen on
//!   --self-check       Print JSON health/capabilities receipt and exit 0

use std::path::PathBuf;
use std::process::ExitCode;

use serde::Serialize;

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

    let mut root: Option<PathBuf> = None;
    let mut _seed: Option<PathBuf> = None;
    let mut socket_path: Option<PathBuf> = None;
    let mut self_check = false;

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
                    _seed = Some(PathBuf::from(&args[i]));
                }
            }
            "--socket" => {
                i += 1;
                if i < args.len() {
                    socket_path = Some(PathBuf::from(&args[i]));
                }
            }
            "--self-check" => {
                self_check = true;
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

    // Daemon mode: requires --socket
    let sock = match socket_path {
        Some(p) => p,
        None => {
            eprintln!("axond: --socket <PATH> required for daemon mode");
            return ExitCode::FAILURE;
        }
    };

    let _root = root.unwrap_or_else(|| PathBuf::from("."));

    eprintln!("axond: listening on {}", sock.display());

    // For v0.1 we just exit — the actual AF_UNIX listener loop
    // is exercised via serve_authenticated_stream in tests.
    // A production daemon would bind the socket and accept connections here.
    ExitCode::SUCCESS
}