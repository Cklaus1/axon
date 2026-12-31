//! `axon-launcher` — Sub-25 ms Wayland Command Palette CLI (Wave D2).

use std::path::PathBuf;
use std::process::ExitCode;

use axon_os::desktop::LauncherIndex;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let mut query = String::new();
    let mut limit = 12usize;
    let mut desktop_dirs: Vec<PathBuf> = vec![
        PathBuf::from("/usr/share/applications"),
        PathBuf::from("os/desktop"),
    ];
    let mut json_mode = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--query" | "-q" => {
                i += 1;
                if i < args.len() {
                    query = args[i].clone();
                }
            }
            "--desktop-dir" => {
                i += 1;
                if i < args.len() {
                    desktop_dirs.push(PathBuf::from(&args[i]));
                }
            }
            "--limit" => {
                i += 1;
                if i < args.len() {
                    limit = args[i].parse().unwrap_or(12);
                }
            }
            "--json" => json_mode = true,
            "--help" | "-h" => {
                println!("Usage: axon-launcher [--query <TEXT>] [--desktop-dir <DIR>] [--limit <N>] [--json]");
                return ExitCode::SUCCESS;
            }
            other if query.is_empty() && !other.starts_with('-') => {
                query = other.to_string();
            }
            _ => {}
        }
        i += 1;
    }

    let mut idx = LauncherIndex::new();
    for d in &desktop_dirs {
        idx.index_desktop_dir(d);
    }
    let res = idx.query(&query, limit);
    if json_mode {
        println!("{}", serde_json::to_string_pretty(&res).unwrap_or_default());
    } else {
        for h in &res.hits {
            println!("[{}] {} -> {}", h.kind, h.title, h.exec);
        }
    }
    ExitCode::SUCCESS
}
