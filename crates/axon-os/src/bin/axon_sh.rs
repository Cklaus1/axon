//! `axon-sh` — POSIX-Compatible + World-Undo + AI-Assist Shell binary (Wave D1).

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use axon_os::shell::ShellState;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/"));
    let mut sh = ShellState::new(cwd);
    let mut one_shot: Option<String> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "-c" => {
                i += 1;
                if i < args.len() {
                    one_shot = Some(args[i].clone());
                }
            }
            "--socket" => {
                i += 1;
                if i < args.len() {
                    sh.socket_path = Some(PathBuf::from(&args[i]));
                }
            }
            "--dpo-log" => {
                i += 1;
                if i < args.len() {
                    sh.dpo_log_path = Some(PathBuf::from(&args[i]));
                }
            }
            "--json" => {
                sh.json_mode = true;
            }
            "--help" | "-h" => {
                println!(
                    "Usage: axon-sh [--socket <PATH>] [--dpo-log <PATH>] [--json] [-c <CMD>]\n\
                     Built-ins: @try [--commit] <cmd> | @kvm <cmd> | ? <prompt> | undo | world | hw | hud | pkg | rsi"
                );
                return ExitCode::SUCCESS;
            }
            _ => {}
        }
        i += 1;
    }

    if let Some(cmd) = one_shot {
        let out = sh.eval_line(&cmd);
        emit(&out, sh.json_mode);
        return if out.exit_code == 0 {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(out.exit_code.clamp(1, 255) as u8)
        };
    }

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed == "exit" || trimmed == "quit" {
            break;
        }
        let out = sh.eval_line(trimmed);
        emit(&out, sh.json_mode);
        let _ = stdout.flush();
    }
    ExitCode::SUCCESS
}

fn emit(out: &axon_os::shell::ShellOutput, json_mode: bool) {
    if json_mode {
        println!("{}", serde_json::to_string(out).unwrap_or_default());
    } else {
        if !out.stdout.is_empty() {
            print!("{}", out.stdout);
        }
        if !out.stderr.is_empty() {
            eprint!("{}", out.stderr);
        }
    }
}
