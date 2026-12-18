//! `axon-browser` — Taint-Isolated AI Browser Sidecar CLI (Wave D3).

use std::path::PathBuf;
use std::process::ExitCode;

use axon_os::browser::{
    allocate_loopback_port, dump_dom_tainted, BrowserAction, BrowserLaunchSpec, BrowserPolicyGate,
    BrowserSession, OsApprovalGrant,
};
use axon_os::promote::TaintClass;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let Some(cmd) = args.get(1).map(|s| s.as_str()) else {
        println!(
            "Usage: axon-browser <launch|extract|summarize|dom-tree|act> [args...]\n\
             Commands:\n\
               launch [--profile-dir <DIR>] [--url <URL>] [--headless]\n\
               extract <URL> [--profile-dir <DIR>]\n\
               summarize <URL> [--profile-dir <DIR>]\n\
               dom-tree <URL> [--profile-dir <DIR>]\n\
               act <click|submit|shell_exec> <TARGET> [--approve-json <JSON>]"
        );
        return ExitCode::SUCCESS;
    };

    let default_prof = std::env::temp_dir().join(format!("axon_browser_prof_{}", std::process::id()));

    match cmd {
        "extract" | "summarize" | "dom-tree" => {
            let Some(url) = args.get(2) else {
                eprintln!("axon-browser {cmd}: missing <URL>");
                return ExitCode::FAILURE;
            };
            let prof = args
                .windows(2)
                .find(|w| w[0] == "--profile-dir")
                .map(|w| PathBuf::from(&w[1]))
                .unwrap_or(default_prof);
            match dump_dom_tainted(&prof, url) {
                Ok(ext) => {
                    println!("{}", serde_json::to_string_pretty(&ext).unwrap_or_default());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("axon-browser {cmd}: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        "launch" => {
            let prof = args
                .windows(2)
                .find(|w| w[0] == "--profile-dir")
                .map(|w| PathBuf::from(&w[1]))
                .unwrap_or(default_prof);
            let url = args
                .windows(2)
                .find(|w| w[0] == "--url")
                .map(|w| w[1].clone())
                .unwrap_or_else(|| "about:blank".into());
            let headless = args.iter().any(|a| a == "--headless");
            let port = match allocate_loopback_port() {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("axon-browser launch: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let spec = BrowserLaunchSpec {
                profile_dir: prof,
                cdp_port: port,
                headless,
                kvm_tab: args.iter().any(|a| a == "--kvm-tab"),
                url,
            };
            let probe_only = args.iter().any(|a| a == "--probe-only");
            match BrowserSession::launch(&spec) {
                Ok(mut sess) => {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "cdp_port": sess.cdp_port,
                            "profile_dir": sess.profile_dir,
                            "version": sess.cdp_version_json,
                        }))
                        .unwrap_or_default()
                    );
                    if !probe_only {
                        let _ = sess.wait();
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("axon-browser launch: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        "act" => {
            let (Some(kind), Some(target)) = (args.get(2), args.get(3)) else {
                eprintln!("usage: axon-browser act <click|submit|shell_exec> <TARGET> [--approve-json <JSON>]");
                return ExitCode::FAILURE;
            };
            let secret = match std::env::var("AXON_BROWSER_GRANT_SECRET") {
                Ok(s) if s.len() >= 16 => s,
                _ => {
                    eprintln!("axon-browser act denied: AXON_BROWSER_GRANT_SECRET must be set (>= 16 bytes)");
                    return ExitCode::FAILURE;
                }
            };
            let gate = BrowserPolicyGate::new(secret.as_bytes());
            let grant: Option<OsApprovalGrant> = args
                .windows(2)
                .find(|w| w[0] == "--approve-json")
                .and_then(|w| serde_json::from_str(&w[1]).ok());
            let action = BrowserAction::WriteAction {
                kind: kind.clone(),
                target: target.clone(),
            };
            match gate.authorize(TaintClass::UntrustedExternal, &action, grant.as_ref()) {
                Ok(()) => {
                    println!(
                        "{}",
                        serde_json::json!({ "authorized": true, "kind": kind, "target": target })
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("axon-browser act denied: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        other => {
            eprintln!("axon-browser: unknown subcommand `{other}`");
            ExitCode::FAILURE
        }
    }
}
