//! `axon-app` — Ubuntu / Flatpak / AppImage Compat GUI App Launcher CLI (Wave D4).

use std::path::PathBuf;
use std::process::ExitCode;

use axon_os::desktop_apps::{build_compat_app_plan, run_compat_app, CompatAppSpec};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 || args[1] != "run" {
        println!(
            "Usage: axon-app run [--dry-run] [--wayland <DISP>] [--xdg-runtime <DIR>] <PROGRAM> [ARGS...]"
        );
        return ExitCode::SUCCESS;
    }

    let mut dry_run = false;
    let mut wayland_display = None;
    let mut xdg_runtime_dir = None;
    let mut idx = 2usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--dry-run" => {
                dry_run = true;
                idx += 1;
            }
            "--wayland" if idx + 1 < args.len() => {
                wayland_display = Some(args[idx + 1].clone());
                idx += 2;
            }
            "--xdg-runtime" if idx + 1 < args.len() => {
                xdg_runtime_dir = Some(PathBuf::from(&args[idx + 1]));
                idx += 2;
            }
            _ => break,
        }
    }
    if idx >= args.len() {
        eprintln!("axon-app run: missing <PROGRAM>");
        return ExitCode::FAILURE;
    }

    let spec = CompatAppSpec {
        program: args[idx].clone(),
        args: args[idx + 1..].to_vec(),
        wayland_display,
        xdg_runtime_dir,
        gpu_render_node: None,
    };

    if dry_run {
        return match build_compat_app_plan(&spec) {
            Ok(plan) => {
                println!("{}", serde_json::to_string_pretty(&plan).unwrap_or_default());
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("axon-app: {e}");
                ExitCode::FAILURE
            }
        };
    }

    match run_compat_app(&spec) {
        Ok(exit) => {
            print!("{}", exit.stdout);
            eprint!("{}", exit.stderr);
            if exit.exit_code == Some(0) {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(exit.exit_code.unwrap_or(1).clamp(1, 255) as u8)
            }
        }
        Err(e) => {
            eprintln!("axon-app: {e}");
            ExitCode::FAILURE
        }
    }
}
