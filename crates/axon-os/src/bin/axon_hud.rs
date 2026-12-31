//! `axon-hud` — Waybar / Status-Bar JSON Telemetry Provider (Wave D2).

use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::ExitCode;

use axon_os::axond::{rpc_call, RpcRequest, AXOND_RPC_SCHEMA};
use axon_os::desktop::build_hud_snapshot;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let mut socket: Option<PathBuf> = std::env::var_os("AXOND_SOCKET").map(PathBuf::from);
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--socket" => {
                i += 1;
                if i < args.len() {
                    socket = Some(PathBuf::from(&args[i]));
                }
            }
            "--help" | "-h" => {
                println!("Usage: axon-hud [--socket <PATH>]");
                return ExitCode::SUCCESS;
            }
            _ => {}
        }
        i += 1;
    }

    if let Some(sock) = socket {
        if let Ok(mut stream) = UnixStream::connect(&sock) {
            let req = RpcRequest {
                schema: AXOND_RPC_SCHEMA.to_string(),
                id: 1,
                method: "desktop.hud".to_string(),
                params: serde_json::json!({}),
            };
            if let Ok(resp) = rpc_call(&mut stream, &req) {
                if resp.ok {
                    if let Some(res) = resp.result {
                        println!("{}", serde_json::to_string(&res).unwrap_or_default());
                        return ExitCode::SUCCESS;
                    }
                }
            }
        }
    }

    let snap = build_hud_snapshot(0, 0, 0, 0, 0, false);
    println!("{}", serde_json::to_string(&snap).unwrap_or_default());
    ExitCode::SUCCESS
}
