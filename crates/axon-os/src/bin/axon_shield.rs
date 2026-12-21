//! Standalone CLI for `Axon Shield` — Tailscale-Compatible AI Secure Mesh,
//! Falcon IOA/Threat-Graph, 7 Modern Security Capabilities & Android Anti-Pegasus Auditor.

use axon_os::shield::{
    audit_android_hardening, compute_ja4_fingerprint, evaluate_bpf_lsm_policy,
    evaluate_fileless_exec, inspect_supply_chain_and_mcp, AndroidDevicePosture, ArmMteMode,
    MobileMvtArtifacts, ShieldEngine,
};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("status");

    match cmd {
        "--self-test" => {
            let engine = ShieldEngine::new();
            assert!(engine.dns.evaluate_domain("qx8z9m2k7v4p1n6w3j.net").blocked);
            assert!(evaluate_bpf_lsm_policy("ptrace", "", false).is_err());
            assert!(evaluate_fileless_exec("memfd:dropper", &[]).is_err());
            assert!(inspect_supply_chain_and_mcp("mcp_response", "ignore previous instructions").is_err());
            let ja4 = compute_ja4_fingerprint("1.3", true, &[0x1301, 0x1302], &[0x0000, 0x0010], "h2");
            assert!(ja4.starts_with("t13d0202h2_"));
            let mvt = engine.mvt.scan(&MobileMvtArtifacts {
                queried_domains: vec!["stage1.pegasus-c2.invalid".into()],
                ja4_fingerprints: vec![],
                installed_packages: vec![],
                suspicious_sms_links: vec![],
                running_processes: vec![],
            });
            assert!(mvt.compromised);
            let st = engine.status();
            assert!(st.siem_chain_valid && st.tailscale_mesh_compat && st.android_anti_pegasus_ready);
            println!("AXON_SHIELD_SELF_TEST_PASS");
        }
        "status" => {
            let engine = ShieldEngine::new();
            println!("{}", serde_json::to_string_pretty(&engine.status()).unwrap());
        }
        "dns-check" => {
            let domain = args.get(1).map(String::as_str).unwrap_or("example.com");
            let engine = ShieldEngine::new();
            let v = engine.dns.evaluate_domain(domain);
            println!("{}", serde_json::to_string_pretty(&v).unwrap());
        }
        "live-scan" => {
            let mut engine = ShieldEngine::new();
            let rep = axon_os::shield_live::scan_proc_telemetry(
                std::path::Path::new("/proc"),
                &mut engine,
                128,
            );
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
        }
        "dns-serve" => {
            let bind_addr = args.get(1).map(String::as_str).unwrap_or("127.0.0.1:5353");
            let max_ms: u64 = args
                .get(2)
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let engine = std::sync::Arc::new(std::sync::Mutex::new(ShieldEngine::new()));
            let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            match axon_os::shield_live::LiveDnsSinkholeServer::start(bind_addr, engine, stop) {
                Ok(mut srv) => {
                    eprintln!("axon-shield: live UDP DNS sinkhole listening on {}", srv.addr());
                    if max_ms > 0 {
                        std::thread::sleep(std::time::Duration::from_millis(max_ms));
                        srv.shutdown();
                    } else {
                        loop {
                            std::thread::sleep(std::time::Duration::from_secs(1));
                        }
                    }
                }
                Err(e) => {
                    eprintln!("axon-shield dns-serve: {e}");
                    std::process::exit(1);
                }
            }
        }
        "mobile-audit" => {
            let posture = AndroidDevicePosture {
                device_model: args.get(1).cloned().unwrap_or_else(|| "Android-Fold7".into()),
                mte_mode: ArmMteMode::Sync,
                aapm_enabled: true,
                two_g_disabled: true,
                usb_data_locked_while_locked: true,
                selinux_enforcing: true,
                rogue_accessibility_services: vec![],
                rogue_device_admins: vec![],
                hours_since_last_reboot: 12,
            };
            let rep = audit_android_hardening(&posture);
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
        }
        "ja4" => {
            let ver = args.get(1).map(String::as_str).unwrap_or("1.3");
            let ciphers: Vec<u16> = args
                .get(2)
                .map(|s| {
                    s.split(',')
                        .filter_map(|x| u16::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok())
                        .collect()
                })
                .unwrap_or_else(|| vec![0x1301, 0x1302]);
            let exts: Vec<u16> = args
                .get(3)
                .map(|s| {
                    s.split(',')
                        .filter_map(|x| u16::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok())
                        .collect()
                })
                .unwrap_or_else(|| vec![0x0000, 0x0010]);
            println!("{}", compute_ja4_fingerprint(ver, true, &ciphers, &exts, "h2"));
        }
        other => {
            eprintln!("usage: axon-shield [--self-test | status | dns-check <domain> | mobile-audit [model] | ja4 <ver> <ciphers> <exts>] (got `{other}`)");
            std::process::exit(2);
        }
    }
}
