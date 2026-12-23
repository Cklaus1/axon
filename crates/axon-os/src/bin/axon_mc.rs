//! Zero-friction CLI launcher & health probe for live Mission Control (`axon-mc`).
//! Reads `0600` `mc_server.token` from disk (never accepts raw secrets on CLI argv) and
//! refuses non-loopback / non-Tailscale URLs fail-closed.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

fn parse_args() -> (Option<String>, Option<String>, bool) {
    let mut token_file = None;
    let mut url = None;
    let mut self_test = false;
    let mut a = std::env::args().skip(1);
    while let Some(x) = a.next() {
        match x.as_str() {
            "--token-file" => token_file = a.next(),
            "--url" => url = a.next(),
            "--self-test" => self_test = true,
            _ => {}
        }
    }
    (token_file, url, self_test)
}

fn http_get(addr: SocketAddr, path: &str, token: &str) -> Result<serde_json::Value, String> {
    let mut s = TcpStream::connect(addr).map_err(|e| e.to_string())?;
    let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(5)));
    let _ = s.set_write_timeout(Some(std::time::Duration::from_secs(5)));
    write!(
        s,
        "GET {path} HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"
    )
    .map_err(|e| e.to_string())?;
    let mut raw = String::new();
    s.read_to_string(&mut raw).map_err(|e| e.to_string())?;
    if !raw.starts_with("HTTP/1.1 200") {
        return Err(format!("non-200 response: {}", raw.lines().next().unwrap_or("")));
    }
    let body = raw.split("\r\n\r\n").nth(1).ok_or("no body")?;
    serde_json::from_str(body).map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    let (token_file, url, self_test) = parse_args();
    if self_test {
        let tmp = std::env::temp_dir().join(format!(
            "axon-mc-selftest-{}-{}",
            std::process::id(),
            axon_os::axond::now_epoch_ms()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let Ok(st) = axon_os::axond::AxondState::new_for_root(&tmp, None) else {
            eprintln!("self-test: failed to init AxondState");
            return ExitCode::FAILURE;
        };
        let state = Arc::new(Mutex::new(st));
        let stop = Arc::new(AtomicBool::new(false));
        let res = match axon_os::mc_server::MissionControlServer::start(
            "127.0.0.1:0",
            None,
            state,
            stop,
        ) {
            Ok(mut srv) => {
                let addr = srv.addr();
                let tok = srv.token().to_string();
                let snap = http_get(addr, "/api/snapshot", &tok);
                let act = http_get(addr, "/api/activity", &tok);
                let store = http_get(addr, "/api/app_store?q=shield", &tok);
                srv.shutdown();
                snap.is_ok() && act.is_ok() && store.is_ok()
            }
            Err(e) => {
                eprintln!("self-test start failed: {e}");
                false
            }
        };
        let _ = std::fs::remove_dir_all(&tmp);
        if res {
            println!("AXON_MC_SELF_TEST_PASS");
            return ExitCode::SUCCESS;
        }
        return ExitCode::FAILURE;
    }

    let Some(tf) = token_file else {
        eprintln!("usage: axon-mc --token-file <path> --url http://127.0.0.1:<port> | axon-mc --self-test");
        return ExitCode::FAILURE;
    };
    let Some(url) = url else {
        eprintln!("missing --url");
        return ExitCode::FAILURE;
    };
    let raw_addr = url
        .trim_start_matches("http://")
        .trim_end_matches('/');
    let Ok(parsed) = raw_addr.parse::<SocketAddr>() else {
        eprintln!("axon-mc: invalid host:port `{raw_addr}`");
        return ExitCode::FAILURE;
    };
    if let Err(e) = axon_os::appliance::validate_appliance_bind_address(&parsed.ip().to_string()) {
        eprintln!("axon-mc: refusing unsafe URL `{url}`: {e}");
        return ExitCode::FAILURE;
    }
    let token = match std::fs::read_to_string(&tf) {
        Ok(t) => t.trim().to_string(),
        Err(e) => {
            eprintln!("read token file: {e}");
            return ExitCode::FAILURE;
        }
    };
    let snap = http_get(parsed, "/api/snapshot", &token);
    let act = http_get(parsed, "/api/activity", &token);
    let ok = snap.is_ok() && act.is_ok();
    let receipt = serde_json::json!({
        "ok": ok,
        "url": url,
        "snapshot_ok": snap.is_ok(),
        "activity_ok": act.is_ok(),
        "snapshot": snap.unwrap_or(serde_json::Value::Null),
        "activity": act.unwrap_or(serde_json::Value::Null),
    });
    println!("{}", serde_json::to_string_pretty(&receipt).unwrap_or_default());
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
