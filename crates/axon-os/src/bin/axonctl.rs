//! `axonctl` — Thin CLI client for `axond` over authenticated `AF_UNIX` JSON-RPC (`axon.os.rpc/1`).

use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::ExitCode;

use axon_os::axond::{rpc_call, RpcRequest, AXOND_RPC_SCHEMA};

fn usage() {
    eprintln!(
        "Usage: axonctl [--socket <PATH>] <command> [args...]\n\
         Commands:\n\
           status\n\
           world fork <base_gen> <label>\n\
           world seal <world_id> <tag>\n\
           world rollback <world_id>\n\
           world destroy <world_id>\n\
           task run [--isolation <landlock|pod_wasm|microvm>] [--fuel <N>] <world_id> <program> [args...]\n\
           pool warm [standby_slots]\n\
           pool status\n\
           pool drain\n\
           rsi run <label> <verify_program> [args...]\n\
           rsi optimize <file.ax> [iters]\n\
           rsi pause|resume|pending|inbox|idle-tick\n\
           rsi approve|dismiss <diff_id>\n\
           route decide <model_id> <model_rev> <task_class> <epoch> <conf>\n\
           route calibration <model_id> <model_rev> <task_class> <epoch>\n\
           silicon verify <path_or_inline_src>\n\
           silicon repair <path_or_inline_src> [max_steps]\n\
           compile [--print-i64] <file.ax>\n\
           check <file.ax>\n\
           gpu-lower [--target all|x86_64|gfx1151|sm_120] <file.ax>\n\
           doctor [--standalone]\n\
           app scaffold|pack|verify|audit\n\
           session plan|stage <out_dir> [apps_root]\n\
           dogfood [--apps-dir <dir>] [--runtime-dir <dir>]\n\
           backup init|snapshot|list|verify|restore ...\n\
           verify-bpf <path.bpf.o>\n\
         shield inspect-pcap <path.pcapng> [filter] | shield suricata-check [--builtin|<file>] | \
         shield acl-test <policy.json> | shield magic-dns <host> | shield stun-probe\n\
           focus get|set <deep_work|co_pilot|autopilot>\n\
           vault admit <handle> <host> [--taint untrusted] [--approved]\n\
           provenance <path>\n\
           therm check\n\
           cu read|wc|grep|stat|ls|hash <args...>\n\
           mem index <dir> [gen_id] | mem query <query> [--clean-only]\n\
           sched status\n\
           export <out_dir>\n\
           oci import <oci_dir> <dst_dir>\n\
           attest <artifact_path>\n\
           attest tpm [--standalone] [--quote] [--nonce <hex>]\n\
           hw probe\n\
           hw plan [--standalone]\n\
           desktop room create <name> [workspace_id] [isolation]\n\
           desktop room list\n\
           desktop room destroy <room_id>\n\
           desktop panic-kill\n\
           desktop hud\n\
           desktop context\n\
           desktop plumbing\n\
           pkg install <name> [--backend pkg_store|flatpak|compat] [--source <dir>]\n\
           pkg list\n\
           pkg rollback
           mc status
           mc files <dir> [max_entries]
           mc budget <room> <usd_cap> <token_cap> [wall_s_cap]"
    );
}

fn load_source(arg: &str) -> Result<String, String> {
    let p = std::path::Path::new(arg);
    if p.is_file() {
        std::fs::read_to_string(p).map_err(|e| format!("failed to read `{arg}`: {e}"))
    } else {
        Ok(arg.to_string())
    }
}

fn parse_request(cmd: &[String]) -> Result<(String, serde_json::Value), String> {
    if cmd.is_empty() {
        return Err("missing command".into());
    }
    match cmd[0].as_str() {
        "status" => Ok(("session.status".into(), serde_json::json!({}))),
        "mc" => {
            if cmd.len() < 2 { return Err("mc requires: status|files|budget".into()); }
            match cmd[1].as_str() {
                "status" => Ok(("mc.snapshot".into(), serde_json::json!({}))),
                "files" => { if cmd.len() < 3 { return Err("usage: mc files <dir> [max_entries]".into()); } Ok(("mc.files_list".into(), serde_json::json!({ "dir": cmd[2], "max_entries": cmd.get(3).and_then(|v| v.parse().ok()).unwrap_or(100) }))) }
                "budget" => { if cmd.len() < 5 { return Err("usage: mc budget <room> <usd_cap> <token_cap> [wall_s_cap]".into()); } Ok(("mc.budget_set".into(), serde_json::json!({ "room": cmd[2], "usd_cap": cmd[3].parse::<f64>().map_err(|_| "invalid usd_cap")?, "token_cap": cmd[4].parse::<u64>().map_err(|_| "invalid token_cap")?, "wall_s_cap": cmd.get(5).and_then(|v| v.parse().ok()).unwrap_or(0) }))) }
                other => Err(format!("unknown mc subcommand `{other}`")),
            }
        }
        "world" => {
            if cmd.len() < 2 {
                return Err("world requires subcommand: fork|seal|rollback|destroy".into());
            }
            match cmd[1].as_str() {
                "fork" => {
                    if cmd.len() < 4 {
                        return Err("usage: world fork <base_gen> <label>".into());
                    }
                    let base_gen: u64 = cmd[2].parse().map_err(|_| "invalid base_gen")?;
                    Ok((
                        "world.fork".into(),
                        serde_json::json!({ "base_gen": base_gen, "label": cmd[3] }),
                    ))
                }
                "seal" => {
                    if cmd.len() < 4 {
                        return Err("usage: world seal <world_id> <tag>".into());
                    }
                    Ok((
                        "world.seal".into(),
                        serde_json::json!({ "world_id": cmd[2], "tag": cmd[3] }),
                    ))
                }
                "rollback" => {
                    if cmd.len() < 3 {
                        return Err("usage: world rollback <world_id>".into());
                    }
                    Ok((
                        "world.rollback".into(),
                        serde_json::json!({ "world_id": cmd[2] }),
                    ))
                }
                "destroy" => {
                    if cmd.len() < 3 {
                        return Err("usage: world destroy <world_id>".into());
                    }
                    Ok((
                        "world.destroy".into(),
                        serde_json::json!({ "world_id": cmd[2] }),
                    ))
                }
                other => Err(format!("unknown world subcommand `{other}`")),
            }
        }
        "task" => {
            if cmd.len() < 4 || cmd[1] != "run" {
                return Err(
                    "usage: task run [--isolation <landlock|pod_wasm|microvm>] [--fuel <N>] <world_id> <program> [args...]"
                        .into(),
                );
            }
            let mut idx = 2usize;
            let mut isolation: Option<String> = None;
            let mut fuel: Option<u64> = None;
            while idx < cmd.len() {
                if cmd[idx] == "--isolation" {
                    if idx + 1 >= cmd.len() {
                        return Err("task run: --isolation requires a value (landlock|pod_wasm|microvm)".into());
                    }
                    isolation = Some(cmd[idx + 1].clone());
                    idx += 2;
                } else if cmd[idx] == "--fuel" {
                    if idx + 1 >= cmd.len() {
                        return Err("task run: --fuel requires an integer value".into());
                    }
                    fuel = Some(cmd[idx + 1].parse::<u64>().map_err(|_| "invalid --fuel")?);
                    idx += 2;
                } else {
                    break;
                }
            }
            if idx + 2 > cmd.len() {
                return Err(
                    "usage: task run [--isolation <landlock|pod_wasm|microvm>] [--fuel <N>] <world_id> <program> [args...]"
                        .into(),
                );
            }
            let world_id = &cmd[idx];
            let program = &cmd[idx + 1];
            let args: Vec<&str> = cmd[idx + 2..].iter().map(|s| s.as_str()).collect();
            let mut obj = serde_json::json!({
                "world_id": world_id,
                "program": program,
                "args": args,
            });
            if let Some(iso) = isolation {
                obj["isolation"] = serde_json::Value::String(iso);
            }
            if let Some(f) = fuel {
                obj["fuel_limit"] = serde_json::Value::Number(f.into());
            }
            Ok(("task.run".into(), obj))
        }
        "pool" => {
            if cmd.len() < 2 {
                return Err("pool requires subcommand: warm|status".into());
            }
            match cmd[1].as_str() {
                "warm" => {
                    let slots: u64 = if let Some(s) = cmd.get(2) {
                        s.parse().map_err(|_| "invalid standby_slots")?
                    } else {
                        2
                    };
                    Ok((
                        "microvm.pool_warm".into(),
                        serde_json::json!({ "standby_slots": slots }),
                    ))
                }
                "status" => Ok(("microvm.pool_status".into(), serde_json::json!({}))),
                "drain" => Ok(("microvm.pool_drain".into(), serde_json::json!({}))),
                other => Err(format!("unknown pool subcommand `{other}`")),
            }
        }
        "rsi" => {
            if cmd.len() < 2 {
                return Err("rsi requires: run|pause|resume|pending|inbox|idle-tick|approve|dismiss".into());
            }
            match cmd[1].as_str() {
                "run" => {
                    if cmd.len() < 4 {
                        return Err("usage: rsi run <label> <verify_program> [args...]".into());
                    }
                    let label = &cmd[2];
                    let program = &cmd[3];
                    let args: Vec<&str> = cmd[4..].iter().map(|s| s.as_str()).collect();
                    Ok((
                        "rsi.run_candidate".into(),
                        serde_json::json!({
                            "label": label,
                            "verify_program": program,
                            "verify_args": args,
                        }),
                    ))
                }
                "optimize" => {
                    if cmd.len() < 3 {
                        return Err("usage: rsi optimize <file.ax> [iters]".into());
                    }
                    let abs = std::fs::canonicalize(&cmd[2])
                        .unwrap_or_else(|_| PathBuf::from(&cmd[2]));
                    let iters: u64 = if let Some(s) = cmd.get(3) {
                        s.parse().map_err(|_| "invalid iters")?
                    } else {
                        100
                    };
                    let label = abs
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("abba_opt")
                        .to_string();
                    Ok((
                        "rsi.optimize_axon".into(),
                        serde_json::json!({
                            "path": abs.to_string_lossy(),
                            "label": label,
                            "iters": iters,
                        }),
                    ))
                }
                "pause" => Ok(("rsi.pause".into(), serde_json::json!({}))),
                "resume" => Ok(("rsi.resume".into(), serde_json::json!({}))),
                "pending" => Ok(("rsi.pending_diffs".into(), serde_json::json!({}))),
                "inbox" => Ok(("rsi.inbox_list".into(), serde_json::json!({}))),
                "idle-tick" => Ok((
                    "rsi.idle_tick".into(),
                    serde_json::json!({ "screen_locked": true, "power_safe": true }),
                )),
                "approve" => {
                    if cmd.len() < 3 {
                        return Err("usage: rsi approve <diff_id>".into());
                    }
                    Ok(("rsi.approve_diff".into(), serde_json::json!({ "diff_id": cmd[2] })))
                }
                "dismiss" => {
                    if cmd.len() < 3 {
                        return Err("usage: rsi dismiss <diff_id>".into());
                    }
                    Ok(("rsi.dismiss_diff".into(), serde_json::json!({ "diff_id": cmd[2] })))
                }
                other => Err(format!("unknown rsi subcommand `{other}`")),
            }
        }
        "route" => {
            if cmd.len() < 2 {
                return Err("route requires subcommand: decide|calibration".into());
            }
            match cmd[1].as_str() {
                "decide" => {
                    if cmd.len() < 7 {
                        return Err(
                            "usage: route decide <model_id> <model_rev> <task_class> <epoch> <conf>"
                                .into(),
                        );
                    }
                    let epoch: u64 = cmd[5].parse().map_err(|_| "invalid epoch")?;
                    let conf: f64 = cmd[6].parse().map_err(|_| "invalid conf")?;
                    Ok((
                        "route.decide".into(),
                        serde_json::json!({
                            "model_id": cmd[2],
                            "model_rev": cmd[3],
                            "task_class": cmd[4],
                            "policy_epoch": epoch,
                            "daemon_confidence": conf,
                        }),
                    ))
                }
                "calibration" => {
                    if cmd.len() < 6 {
                        return Err(
                            "usage: route calibration <model_id> <model_rev> <task_class> <epoch>"
                                .into(),
                        );
                    }
                    let epoch: u64 = cmd[5].parse().map_err(|_| "invalid epoch")?;
                    Ok((
                        "route.calibration".into(),
                        serde_json::json!({
                            "model_id": cmd[2],
                            "model_rev": cmd[3],
                            "task_class": cmd[4],
                            "policy_epoch": epoch,
                        }),
                    ))
                }
                other => Err(format!("unknown route subcommand `{other}`")),
            }
        }
        "silicon" => {
            if cmd.len() < 3 {
                return Err("usage: silicon verify|repair <path_or_inline_src> [max_steps]".into());
            }
            match cmd[1].as_str() {
                "verify" => {
                    let source = load_source(&cmd[2])?;
                    Ok(("silicon.verify".into(), serde_json::json!({ "source": source })))
                }
                "repair" => {
                    let source = load_source(&cmd[2])?;
                    let max_steps: u64 = cmd
                        .get(3)
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(4);
                    Ok((
                        "silicon.repair".into(),
                        serde_json::json!({ "source": source, "max_steps": max_steps }),
                    ))
                }
                other => Err(format!("unknown silicon subcommand `{other}`")),
            }
        }
        "hw" => {
            if cmd.len() < 2 {
                return Err("hw requires subcommand: probe|plan".into());
            }
            match cmd[1].as_str() {
                "probe" => Ok(("hw.probe".into(), serde_json::json!({}))),
                "plan" => {
                    let standalone = cmd.get(2).map(|s| s.as_str()) == Some("--standalone")
                        || cmd.contains(&"--standalone".to_string());
                    let mut obj = serde_json::json!({});
                    if standalone {
                        obj["standalone"] = serde_json::Value::Bool(true);
                    }
                    Ok(("hw.plan".into(), obj))
                }
                other => Err(format!("unknown hw subcommand `{other}`")),
            }
        }
        "desktop" => {
            if cmd.len() < 2 {
                return Err("desktop requires subcommand: room|panic-kill|hud|context".into());
            }
            match cmd[1].as_str() {
                "panic-kill" => Ok(("desktop.panic_kill".into(), serde_json::json!({}))),
                "hud" => Ok(("desktop.hud".into(), serde_json::json!({}))),
                "context" => Ok(("desktop.context".into(), serde_json::json!({}))),
                "plumbing" => Ok(("desktop.plumbing".into(), serde_json::json!({}))),
                "room" => {
                    if cmd.len() < 3 {
                        return Err("desktop room requires: create|list|destroy".into());
                    }
                    match cmd[2].as_str() {
                        "create" => {
                            if cmd.len() < 4 {
                                return Err("usage: desktop room create <name> [workspace_id] [isolation]".into());
                            }
                            let ws: u64 = cmd.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
                            let iso = cmd.get(5).map(|s| s.as_str()).unwrap_or("landlock");
                            Ok((
                                "desktop.room_create".into(),
                                serde_json::json!({ "name": cmd[3], "workspace_id": ws, "isolation": iso }),
                            ))
                        }
                        "list" => Ok(("desktop.room_list".into(), serde_json::json!({}))),
                        "destroy" => {
                            if cmd.len() < 4 {
                                return Err("usage: desktop room destroy <room_id>".into());
                            }
                            Ok((
                                "desktop.room_destroy".into(),
                                serde_json::json!({ "room_id": cmd[3] }),
                            ))
                        }
                        other => Err(format!("unknown desktop room subcommand `{other}`")),
                    }
                }
                other => Err(format!("unknown desktop subcommand `{other}`")),
            }
        }
        "pkg" => {
            if cmd.len() < 2 {
                return Err("pkg requires subcommand: install|list|rollback".into());
            }
            match cmd[1].as_str() {
                "list" => Ok(("pkg.list".into(), serde_json::json!({}))),
                "rollback" => Ok(("pkg.rollback".into(), serde_json::json!({}))),
                "install" => {
                    if cmd.len() < 3 {
                        return Err("usage: pkg install <name> [--backend pkg_store|flatpak|compat] [--source <dir>]".into());
                    }
                    let mut obj = serde_json::json!({ "name": cmd[2] });
                    let mut i = 3usize;
                    while i < cmd.len() {
                        if cmd[i] == "--backend" && i + 1 < cmd.len() {
                            obj["backend"] = serde_json::Value::String(cmd[i + 1].clone());
                            i += 2;
                        } else if cmd[i] == "--source" && i + 1 < cmd.len() {
                            obj["source_dir"] = serde_json::Value::String(cmd[i + 1].clone());
                            i += 2;
                        } else {
                            i += 1;
                        }
                    }
                    Ok(("pkg.install".into(), obj))
                }
                other => Err(format!("unknown pkg subcommand `{other}`")),
            }
        }
        "compile" => {
            let mut print_i64 = false;
            let mut file_arg: Option<String> = None;
            for arg in &cmd[1..] {
                if arg == "--print-i64" {
                    print_i64 = true;
                } else if file_arg.is_none() {
                    file_arg = Some(arg.clone());
                } else {
                    return Err(format!("unexpected argument `{arg}` for compile"));
                }
            }
            let path = file_arg.ok_or("usage: compile [--print-i64] <file.ax>")?;
            let abs = std::fs::canonicalize(&path).unwrap_or_else(|_| PathBuf::from(&path));
            Ok((
                "axon.compile_native".into(),
                serde_json::json!({
                    "path": abs.to_string_lossy(),
                    "print_i64": print_i64,
                }),
            ))
        }
        "check" => {
            if cmd.len() < 2 {
                return Err("usage: check <file.ax>".into());
            }
            let abs = std::fs::canonicalize(&cmd[1]).unwrap_or_else(|_| PathBuf::from(&cmd[1]));
            Ok((
                "axon.check".into(),
                serde_json::json!({ "path": abs.to_string_lossy() }),
            ))
        }
        "gpu-lower" => {
            let mut target = "all".to_string();
            let mut file_arg: Option<String> = None;
            let mut idx = 1usize;
            while idx < cmd.len() {
                if cmd[idx] == "--target" {
                    if idx + 1 >= cmd.len() {
                        return Err("gpu-lower: --target requires all|x86_64|gfx1151|sm_120".into());
                    }
                    target = cmd[idx + 1].clone();
                    idx += 2;
                } else if file_arg.is_none() {
                    file_arg = Some(cmd[idx].clone());
                    idx += 1;
                } else {
                    return Err(format!("unexpected argument `{}` for gpu-lower", cmd[idx]));
                }
            }
            let path = file_arg.ok_or("usage: gpu-lower [--target all|x86_64|gfx1151|sm_120] <file.ax>")?;
            let abs = std::fs::canonicalize(&path).unwrap_or_else(|_| PathBuf::from(&path));
            Ok((
                "axon.gpu_lower".into(),
                serde_json::json!({
                    "path": abs.to_string_lossy(),
                    "target": target,
                }),
            ))
        }
        "doctor" => Ok(("os.doctor".into(), serde_json::json!({}))),
        "focus" => {
            if cmd.len() < 2 {
                return Err("usage: focus get|set <deep_work|co_pilot|autopilot>".into());
            }
            match cmd[1].as_str() {
                "get" => Ok(("human.focus_get".into(), serde_json::json!({}))),
                "set" => {
                    if cmd.len() < 3 {
                        return Err("usage: focus set <deep_work|co_pilot|autopilot>".into());
                    }
                    Ok((
                        "human.focus_set".into(),
                        serde_json::json!({ "focus_mode": cmd[2] }),
                    ))
                }
                other => Err(format!("unknown focus subcommand `{other}`")),
            }
        }
        "vault" => {
            if cmd.len() < 4 || cmd[1] != "admit" {
                return Err("usage: vault admit <handle> <host> [--taint untrusted] [--approved]".into());
            }
            let handle = &cmd[2];
            let host = &cmd[3];
            let mut taint = "clean";
            let mut approved = false;
            let mut idx = 4usize;
            while idx < cmd.len() {
                if cmd[idx] == "--taint" && idx + 1 < cmd.len() {
                    taint = cmd[idx + 1].as_str();
                    idx += 2;
                } else if cmd[idx] == "--approved" {
                    approved = true;
                    idx += 1;
                } else {
                    return Err(format!("unexpected arg `{}` for vault admit", cmd[idx]));
                }
            }
            Ok((
                "vault.admit".into(),
                serde_json::json!({
                    "handle": handle,
                    "target_host": host,
                    "taint": taint,
                    "human_approved": approved,
                }),
            ))
        }
        "provenance" => {
            if cmd.len() < 2 {
                return Err("usage: provenance <path>".into());
            }
            Ok((
                "human.provenance_query".into(),
                serde_json::json!({ "path": cmd[1] }),
            ))
        }
        "therm" => {
            if cmd.len() < 2 || cmd[1] != "check" {
                return Err("usage: therm check".into());
            }
            Ok(("therm.gate_check".into(), serde_json::json!({})))
        }
        "cu" => {
            if cmd.len() < 3 {
                return Err("usage: cu read|wc|grep|stat|ls|hash|find|diff|mutate <args...>".into());
            }
            match cmd[1].as_str() {
                "read" => {
                    let mut max_bytes: u64 = 65536;
                    let mut path: Option<String> = None;
                    let mut idx = 2usize;
                    while idx < cmd.len() {
                        if cmd[idx] == "--max-bytes" && idx + 1 < cmd.len() {
                            max_bytes = cmd[idx + 1].parse().map_err(|_| "invalid max-bytes")?;
                            idx += 2;
                        } else if path.is_none() {
                            path = Some(cmd[idx].clone());
                            idx += 1;
                        } else {
                            return Err(format!("unexpected arg `{}` for cu read", cmd[idx]));
                        }
                    }
                    let p = path.ok_or("usage: cu read <path> [--max-bytes N]")?;
                    Ok(("cu.read_slice".into(), serde_json::json!({ "path": p, "max_bytes": max_bytes })))
                }
                "wc" => Ok(("cu.wc".into(), serde_json::json!({ "path": cmd[2] }))),
                "grep" => {
                    if cmd.len() < 4 {
                        return Err("usage: cu grep <pattern> <path>".into());
                    }
                    Ok(("cu.grep".into(), serde_json::json!({ "pattern": cmd[2], "path": cmd[3] })))
                }
                "stat" => Ok(("cu.stat".into(), serde_json::json!({ "path": cmd[2] }))),
                "ls" => Ok(("cu.ls".into(), serde_json::json!({ "dir": cmd[2] }))),
                 "hash" => Ok(("cu.hash".into(), serde_json::json!({ "path": cmd[2] }))),
                "find" => Ok(("cu.find".into(), serde_json::json!({ "root": cmd[2] }))),
                "diff" => { if cmd.len() < 4 { return Err("usage: cu diff <a> <b>".into()); } Ok(("cu.diff".into(), serde_json::json!({ "path_a": cmd[2], "path_b": cmd[3] }))) }
                "mutate" => {
                    if cmd.len() < 4 { return Err("usage: cu mutate <op> <src> [dst] [--dry-run]".into()); }
                    let dry = cmd.iter().any(|a| a == "--dry-run");
                    let dst = cmd.iter().skip(4).find(|a| *a != "--dry-run").cloned();
                    Ok(("cu.mutate".into(), serde_json::json!({ "op": cmd[2], "src": cmd[3], "dst": dst, "dry_run": dry })))
                }
                other => Err(format!("unknown cu subcommand `{other}`")),
            }
        }
        "mem" => {
            if cmd.len() < 3 {
                return Err("usage: mem index <dir> [gen_id] | mem query <query> [--clean-only]".into());
            }
            match cmd[1].as_str() {
                "index" => {
                    let gen_id: u64 = cmd.get(3).and_then(|s| s.parse().ok()).unwrap_or(0);
                    Ok(("mem.index_dir".into(), serde_json::json!({ "dir": cmd[2], "gen_id": gen_id })))
                }
                "query" => {
                    let clean_only = cmd.iter().any(|a| a == "--clean-only");
                    Ok(("mem.query".into(), serde_json::json!({ "query": cmd[2], "clean_only": clean_only })))
                }
                other => Err(format!("unknown mem subcommand `{other}`")),
            }
        }
        "sched" => {
            if cmd.len() < 2 || cmd[1] != "status" {
                return Err("usage: sched status".into());
            }
            Ok(("sched.status".into(), serde_json::json!({})))
        }
        "export" => {
            if cmd.len() < 2 {
                return Err("usage: export <out_dir>".into());
            }
            Ok(("interop.export".into(), serde_json::json!({ "out_dir": cmd[1] })))
        }
        "oci" => {
            if cmd.len() < 4 || cmd[1] != "import" {
                return Err("usage: oci import <oci_dir> <dst_dir>".into());
            }
            Ok((
                "interop.import_oci".into(),
                serde_json::json!({ "oci_dir": cmd[2], "dst_dir": cmd[3] }),
            ))
        }
        "attest" => {
            if cmd.len() < 2 {
                return Err("usage: attest <artifact_path> | attest tpm [--quote] [--nonce <hex>]".into());
            }
            if cmd[1] == "tpm" {
                let mut quote = false;
                let mut nonce = "00".to_string();
                let mut i = 2;
                while i < cmd.len() {
                    match cmd[i].as_str() {
                        "--quote" => quote = true,
                        "--nonce" => { i += 1; if i >= cmd.len() { return Err("attest tpm: --nonce needs value".into()); } nonce = cmd[i].clone(); }
                        other => return Err(format!("attest tpm: unknown flag {other}")),
                    }
                    i += 1;
                }
                if quote {
                    return Ok(("attest.tpm_quote".into(), serde_json::json!({ "nonce_hex": nonce })));
                }
                return Ok(("attest.tpm_status".into(), serde_json::json!({})));
            }
            Ok(("attest.sign".into(), serde_json::json!({ "path": cmd[1] })))
        }
        "ship" => {
            if cmd.len() < 2 {
                return Err("usage: ship backup <src_dir> <bundle> | ship restore <bundle> <dst_dir> | ship recovery | ship luks".into());
            }
            match cmd[1].as_str() {
                "backup" => {
                    if cmd.len() < 4 { return Err("usage: ship backup <src_dir> <bundle>".into()); }
                    Ok(("ship.backup_world".into(), serde_json::json!({ "src_dir": cmd[2], "bundle_path": cmd[3] })))
                }
                "restore" => {
                    if cmd.len() < 4 { return Err("usage: ship restore <bundle> <dst_dir>".into()); }
                    Ok(("ship.restore_world".into(), serde_json::json!({ "bundle_path": cmd[2], "dst_dir": cmd[3] })))
                }
                "recovery" => Ok(("ship.recovery_screen".into(), serde_json::json!({}))),
                "luks" => Ok(("ship.luks_seal_status".into(), serde_json::json!({}))),
                other => Err(format!("unknown ship subcommand `{other}`")),
            }
        }
        "ecosystem" => {
            if cmd.len() < 2 {
                return Err("usage: ecosystem keyring | ecosystem voice | ecosystem intent <name> | ecosystem registry".into());
            }
            match cmd[1].as_str() {
                "keyring" => Ok(("keyring.status".into(), serde_json::json!({}))),
                "voice" => Ok(("voice.status".into(), serde_json::json!({}))),
                "intent" => {
                    let name = cmd.get(2).ok_or("usage: ecosystem intent <name>")?;
                    Ok(("intent.invoke".into(), serde_json::json!({ "name": name })))
                }
                "registry" => Ok(("registry.status".into(), serde_json::json!({}))),
                other => Err(format!("unknown ecosystem subcommand `{other}`")),
            }
        }
        "appliance" => {
            if cmd.len() < 2 || cmd[1] != "plan" {
                return Err("usage: appliance plan [linux|wsl2|macos|windows|android_fold7] [bind_ip]".into());
            }
            let platform = cmd.get(2).cloned().unwrap_or_else(|| "linux".into());
            let bind_address = cmd.get(3).cloned().unwrap_or_else(|| "127.0.0.1".into());
            Ok(("appliance.plan".into(), serde_json::json!({ "platform": platform, "bind_address": bind_address })))
        }
        "shield" => {
            if cmd.len() < 2 {
                return Err("usage: shield status | shield dns <domain> | shield quarantine <peer_id> [reason] | shield mobile-audit [model]".into());
            }
            match cmd[1].as_str() {
                "status" => Ok(("shield.status".into(), serde_json::json!({}))),
                "dns" => {
                    let domain = cmd.get(2).ok_or("usage: shield dns <domain>")?;
                    Ok(("shield.scan_event".into(), serde_json::json!({ "kind": "dns", "domain": domain })))
                }
                "quarantine" => {
                    let peer = cmd.get(2).ok_or("usage: shield quarantine <peer_id> [reason]")?;
                    let reason = cmd.get(3).cloned().unwrap_or_else(|| "operator_rtr_quarantine".into());
                    Ok(("shield.quarantine_peer".into(), serde_json::json!({ "peer_id": peer, "reason": reason })))
                }
                "mobile-audit" => {
                    let model = cmd.get(2).cloned().unwrap_or_else(|| "Android-Fold7".into());
                    Ok(("shield.mobile_audit".into(), serde_json::json!({ "device_model": model })))
                }
                other => Err(format!("unknown shield subcommand `{other}`")),
            }
        }
        other => Err(format!("unknown command `{other}`")),
    }
}

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut socket_path: Option<PathBuf> = std::env::var_os("AXOND_SOCKET").map(PathBuf::from);
    let mut cmd: Vec<String> = Vec::new();

    let mut i = 0;
    while i < raw.len() {
        if raw[i] == "--socket" && cmd.is_empty() {
            i += 1;
            if i < raw.len() {
                socket_path = Some(PathBuf::from(&raw[i]));
            }
        } else if (raw[i] == "-h" || raw[i] == "--help") && cmd.is_empty() {
            usage();
            return ExitCode::SUCCESS;
        } else {
            cmd.push(raw[i].clone());
        }
        i += 1;
    }

    // Wave G1: Allow `axonctl attest tpm --standalone [--quote] [--nonce <hex>]` without axond.
    if cmd.len() >= 2
        && cmd[0] == "attest"
        && cmd[1] == "tpm"
        && cmd.iter().any(|a| a == "--standalone")
    {
        let mut quote = false;
        let mut nonce = "00".to_string();
        let mut i = 2;
        while i < cmd.len() {
            match cmd[i].as_str() {
                "--standalone" => {}
                "--quote" => quote = true,
                "--nonce" => {
                    i += 1;
                    if i >= cmd.len() {
                        eprintln!("axonctl: attest tpm: --nonce needs value");
                        return ExitCode::FAILURE;
                    }
                    nonce = cmd[i].clone();
                }
                other => {
                    eprintln!("axonctl: attest tpm: unknown flag {other}");
                    return ExitCode::FAILURE;
                }
            }
            i += 1;
        }
        let hw = axon_os::tpm_boot::probe_host_tpm();
        if quote {
            let input = axon_os::tpm_boot::BootMeasurementInput {
                slot: "A".into(),
                generation: 1,
                kernel_sha256: "00".repeat(32),
                rootfs_sha256: "00".repeat(32),
                invariants_sha256: "00".repeat(32),
                policy_tag: "axon-os-standalone".into(),
            };
            let key = std::env::var("AXON_ATTEST_KEY")
                .unwrap_or_else(|_| "axon-os-local-dev-attest-key".into());
            let q = axon_os::tpm_boot::create_boot_quote(&input, &nonce, key.as_bytes(), Some(&hw));
            println!("{}", serde_json::to_string_pretty(&q).unwrap());
        } else {
            println!("{}", serde_json::to_string_pretty(&hw).unwrap());
        }
        return ExitCode::SUCCESS;
    }

    // Wave E5 (Option D): Allow `axonctl doctor --standalone` without a running axond socket.
    if cmd.first().map(|s| s.as_str()) == Some("doctor")
        && cmd.iter().any(|a| a == "--standalone")
    {
        let report = axon_os::doctor::run_doctor_audit(None, 0, 0, false);
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
        return ExitCode::SUCCESS;
    }

    // Wave A1-1: standalone `axonctl app <scaffold|pack|verify|audit>` (no axond socket).
    if cmd.first().map(|s| s.as_str()) == Some("app") {
        use axon_os::app_sdk::{audit_apps_workspace, pack_signed_app, scaffold_app, verify_signed_app};
        use std::path::Path;
        let fail = |m: String| {
            eprintln!("axonctl: app: {m}");
            ExitCode::FAILURE
        };
        let Some(sub) = cmd.get(1).map(|s| s.as_str()) else {
            return fail("usage: axonctl app <scaffold|pack|verify|audit> ...".into());
        };
        let rest = &cmd[2..];
        let parse_key_and_pos = |args: &[String]| -> Result<(Vec<String>, Vec<u8>), String> {
            let mut pos = Vec::new();
            let mut explicit_key: Option<String> = None;
            let mut i = 0;
            while i < args.len() {
                if args[i] == "--key" {
                    i += 1;
                    if i >= args.len() {
                        return Err("--key requires a value".into());
                    }
                    explicit_key = Some(args[i].clone());
                } else {
                    pos.push(args[i].clone());
                }
                i += 1;
            }
            let key_str = match explicit_key {
                Some(k) => k,
                None => std::env::var("AXON_APP_SIGNING_KEY").unwrap_or_default(),
            };
            if key_str.is_empty() {
                return Err("signing key is empty (pass --key or set AXON_APP_SIGNING_KEY)".into());
            }
            Ok((pos, key_str.into_bytes()))
        };
        return match sub {
            "scaffold" => {
                if rest.len() < 2 {
                    return fail("usage: axonctl app scaffold <dir> <id> [wasm_ui|wayland_native|cli_ax]".into());
                }
                let kind = rest.get(2).map(|s| s.as_str()).unwrap_or("wasm_ui");
                match scaffold_app(Path::new(&rest[0]), &rest[1], kind) {
                    Ok(m) => {
                        println!("{}", serde_json::to_string_pretty(&m).unwrap());
                        ExitCode::SUCCESS
                    }
                    Err(e) => fail(e),
                }
            }
            "pack" => match parse_key_and_pos(rest) {
                Ok((pos, key)) => {
                    if pos.len() < 2 {
                        return fail("usage: axonctl app pack <app_dir> <out.axapp> [--key <key>]".into());
                    }
                    match pack_signed_app(Path::new(&pos[0]), Path::new(&pos[1]), &key) {
                        Ok(b) => {
                            println!("{}", serde_json::to_string_pretty(&b).unwrap());
                            ExitCode::SUCCESS
                        }
                        Err(e) => fail(e),
                    }
                }
                Err(e) => fail(e),
            },
            "verify" => match parse_key_and_pos(rest) {
                Ok((pos, key)) => {
                    if pos.is_empty() {
                        return fail("usage: axonctl app verify <bundle.axapp> [--key <key>]".into());
                    }
                    match verify_signed_app(Path::new(&pos[0]), &key) {
                        Ok(b) => {
                            println!("{}", serde_json::to_string_pretty(&b).unwrap());
                            ExitCode::SUCCESS
                        }
                        Err(e) => fail(e),
                    }
                }
                Err(e) => fail(e),
            },
            "audit" => {
                if rest.is_empty() {
                    return fail("usage: axonctl app audit <apps_root>".into());
                }
                match audit_apps_workspace(Path::new(&rest[0])) {
                    Ok(apps) => {
                        println!("{}", serde_json::to_string_pretty(&apps).unwrap());
                        ExitCode::SUCCESS
                    }
                    Err(e) => fail(e),
                }
            }
            other => fail(format!("unknown app subcommand `{other}` (expected scaffold|pack|verify|audit)")),
        };
    }

    // Wave U2: standalone `axonctl session plan|stage` and `axonctl dogfood` (no axond socket).
    if cmd.first().map(|s| s.as_str()) == Some("session") {
        use axon_os::session_supervisor::{stage_user_session_bundle, SessionSupervisorPlan};
        use std::path::Path;
        let sub = cmd.get(1).map(|s| s.as_str()).unwrap_or("plan");
        match sub {
            "plan" => {
                let rt = cmd.get(2).map(Path::new).unwrap_or_else(|| Path::new("/tmp/axon-os-session"));
                let plan = SessionSupervisorPlan::default_for_dir(rt);
                println!("{}", serde_json::to_string_pretty(&plan).unwrap());
                return ExitCode::SUCCESS;
            }
            "stage" => {
                let Some(out) = cmd.get(2) else {
                    eprintln!("axonctl: session: usage: axonctl session stage <out_dir> [apps_root]");
                    return ExitCode::FAILURE;
                };
                let out_p = Path::new(out);
                let plan = SessionSupervisorPlan::default_for_dir(out_p);
                let apps_p = cmd.get(3).map(Path::new);
                match stage_user_session_bundle(&plan, out_p, apps_p) {
                    Ok(files) => {
                        println!("{}", serde_json::to_string_pretty(&serde_json::json!({"ok": true, "staged": files})).unwrap());
                        return ExitCode::SUCCESS;
                    }
                    Err(e) => {
                        eprintln!("axonctl: session: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            other => {
                eprintln!("axonctl: session: unknown subcommand `{other}` (expected plan|stage)");
                return ExitCode::FAILURE;
            }
        }
    }

    if cmd.first().map(|s| s.as_str()) == Some("dogfood") {
        use axon_os::session_supervisor::run_dogfood_checklist;
        use std::path::PathBuf;
        let mut apps_dir = PathBuf::from("apps");
        let mut runtime_dir = std::env::temp_dir().join(format!("axon-dogfood-{}", std::process::id()));
        let mut idx = 1;
        while idx < cmd.len() {
            if cmd[idx] == "--apps-dir" && idx + 1 < cmd.len() {
                apps_dir = PathBuf::from(&cmd[idx + 1]);
                idx += 2;
            } else if cmd[idx] == "--runtime-dir" && idx + 1 < cmd.len() {
                runtime_dir = PathBuf::from(&cmd[idx + 1]);
                idx += 2;
            } else {
                idx += 1;
            }
        }
        match run_dogfood_checklist(&runtime_dir, &apps_dir) {
            Ok(rep) => {
                println!("{}", serde_json::to_string_pretty(&rep).unwrap());
                return if rep.all_passed { ExitCode::SUCCESS } else { ExitCode::FAILURE };
            }
            Err(e) => {
                eprintln!("axonctl: dogfood: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    // Wave U3: standalone `axonctl backup init|snapshot|list|verify|restore` (no axond socket).
    if cmd.first().map(|s| s.as_str()) == Some("backup") {
        use axon_os::backup::{
            create_backup_snapshot, init_backup_repo, list_backup_snapshots,
            restore_backup_snapshot, verify_backup_snapshot,
        };
        use std::path::Path;
        let fail = |m: String| {
            eprintln!("axonctl: backup: {m}");
            ExitCode::FAILURE
        };
        let Some(sub) = cmd.get(1).map(|s| s.as_str()) else {
            return fail("usage: axonctl backup <init|snapshot|list|verify|restore> ...".into());
        };
        let rest = &cmd[2..];
        let mut pos: Vec<String> = Vec::new();
        let mut explicit_pw: Option<String> = None;
        let mut i = 0;
        while i < rest.len() {
            if rest[i] == "--passphrase" {
                i += 1;
                if i >= rest.len() {
                    return fail("--passphrase requires a value".into());
                }
                explicit_pw = Some(rest[i].clone());
            } else {
                pos.push(rest[i].clone());
            }
            i += 1;
        }
        let pw = explicit_pw
            .unwrap_or_else(|| std::env::var("AXON_BACKUP_PASSPHRASE").unwrap_or_default());
        if pw.is_empty() {
            return fail("passphrase is empty (pass --passphrase or set AXON_BACKUP_PASSPHRASE)".into());
        }
        return match sub {
            "init" => {
                if pos.is_empty() {
                    return fail("usage: axonctl backup init <repo_dir> [--passphrase <pw>]".into());
                }
                match init_backup_repo(Path::new(&pos[0]), &pw) {
                    Ok(c) => { println!("{}", serde_json::to_string_pretty(&c).unwrap()); ExitCode::SUCCESS }
                    Err(e) => fail(e),
                }
            }
            "snapshot" => {
                if pos.len() < 2 {
                    return fail("usage: axonctl backup snapshot <repo_dir> <source_dir> [label] [--passphrase <pw>]".into());
                }
                let label = pos.get(2).map(|s| s.as_str()).unwrap_or("manual");
                match create_backup_snapshot(Path::new(&pos[0]), Path::new(&pos[1]), label, &pw) {
                    Ok(s) => { println!("{}", serde_json::to_string_pretty(&s).unwrap()); ExitCode::SUCCESS }
                    Err(e) => fail(e),
                }
            }
            "list" => {
                if pos.is_empty() {
                    return fail("usage: axonctl backup list <repo_dir> [--passphrase <pw>]".into());
                }
                match list_backup_snapshots(Path::new(&pos[0]), &pw) {
                    Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); ExitCode::SUCCESS }
                    Err(e) => fail(e),
                }
            }
            "verify" => {
                if pos.len() < 2 {
                    return fail("usage: axonctl backup verify <repo_dir> <snap_id> [--passphrase <pw>]".into());
                }
                match verify_backup_snapshot(Path::new(&pos[0]), &pos[1], &pw) {
                    Ok(ok) => { println!("{}", serde_json::json!({"ok": ok, "snap_id": pos[1]})); ExitCode::SUCCESS }
                    Err(e) => fail(e),
                }
            }
            "restore" => {
                if pos.len() < 3 {
                    return fail("usage: axonctl backup restore <repo_dir> <snap_id> <target_dir> [--passphrase <pw>]".into());
                }
                match restore_backup_snapshot(Path::new(&pos[0]), &pos[1], Path::new(&pos[2]), &pw) {
                    Ok(n) => { println!("{}", serde_json::json!({"ok": true, "restored_files": n})); ExitCode::SUCCESS }
                    Err(e) => fail(e),
                }
            }
            other => fail(format!("unknown backup subcommand `{other}`")),
        };
    }

    // Wave U4: standalone `axonctl verify-bpf <path.bpf.o>` (read-only ELF64 CO-RE check).
    if cmd.first().map(|s| s.as_str()) == Some("verify-bpf") {
        use axon_os::ebpf_loader::inspect_ebpf_object;
        use std::path::Path;
        let Some(p) = cmd.get(1) else {
            eprintln!("axonctl: verify-bpf: usage: axonctl verify-bpf <path.bpf.o>");
            return ExitCode::FAILURE;
        };
        match inspect_ebpf_object(Path::new(p)) {
            Ok(rep) => {
                println!("{}", serde_json::to_string_pretty(&rep).unwrap());
                return if rep.required_hooks_present && rep.btf_core_ready {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                };
            }
            Err(e) => {
                eprintln!("axonctl: verify-bpf: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    // Wave N4: standalone offline `shield` security-harness subcommands (no daemon needed).
    if cmd.first().map(|s| s.as_str()) == Some("shield")
        && matches!(cmd.get(1).map(|s| s.as_str()),
            Some("inspect-pcap") | Some("suricata-check") | Some("acl-test") | Some("magic-dns") | Some("stun-probe"))
    {
        use std::path::Path;
        use std::net::Ipv4Addr;
        match cmd.get(1).map(|s| s.as_str()) {
            Some("inspect-pcap") => {
                let Some(pcap_path) = cmd.get(2) else {
                    eprintln!("usage: axonctl shield inspect-pcap <path.pcapng> [display_filter]");
                    return ExitCode::FAILURE;
                };
                let filter = cmd.get(3).map(|s| s.as_str());
                match std::fs::read(Path::new(pcap_path)) {
                    Ok(bytes) => match axon_os::shield_dpi::read_pcapng(&bytes) {
                        Ok(packets) => {
                            use axon_os::shield_dpi::{dissect_packet, matches_display_filter, SuricataRuleEngine};
                            let eng = SuricataRuleEngine::with_builtin_rules();
                            let (mut total, mut matched, mut suricata) = (0u64, 0u64, 0u64);
                            for (_ts, frame) in &packets {
                                let Ok(pkt) = dissect_packet(frame) else { continue };
                                let in_filter = match filter {
                                    Some(f) => matches_display_filter(&pkt, f).unwrap_or(false),
                                    None => true,
                                };
                                if !in_filter { continue; }
                                total += 1; matched += 1;
                                if !eng.evaluate_packet(&pkt).is_empty() { suricata += 1; }
                            }
                            let out = serde_json::json!({ "ok": true, "total_packets": total, "matched_packets": matched, "suricata_hits": suricata });
                            println!("{}", serde_json::to_string_pretty(&out).unwrap());
                            return ExitCode::SUCCESS;
                        }
                        Err(e) => { eprintln!("read_pcapng: {e}"); return ExitCode::FAILURE; }
                    },
                    Err(e) => { eprintln!("cannot read {pcap_path}: {e}"); return ExitCode::FAILURE; }
                }
            }
            Some("suricata-check") => {
                let rules_path = cmd.get(2).filter(|s| s.as_str() != "--builtin");
                let mut eng = axon_os::shield_dpi::SuricataRuleEngine::with_builtin_rules();
                if let Some(rp) = rules_path {
                    match std::fs::read_to_string(Path::new(rp)) {
                        Ok(text) => if let Err(e) = eng.load_rules_str(&text) { eprintln!("load_rules: {e}"); return ExitCode::FAILURE; },
                        Err(e) => { eprintln!("cannot read rules file: {e}"); return ExitCode::FAILURE; }
                    }
                }
                let sids: Vec<u32> = eng.rules().iter().map(|r| r.sid).collect();
                let out = serde_json::json!({ "ok": true, "rule_count": sids.len(), "sids": sids });
                println!("{}", serde_json::to_string_pretty(&out).unwrap());
                return ExitCode::SUCCESS;
            }
            Some("acl-test") => {
                let Some(policy_path) = cmd.get(2) else {
                    eprintln!("usage: axonctl shield acl-test <policy.json>");
                    return ExitCode::FAILURE;
                };
                let raw = match std::fs::read_to_string(Path::new(policy_path)) {
                    Ok(s) => s, Err(e) => { eprintln!("cannot read {policy_path}: {e}"); return ExitCode::FAILURE; }
                };
                match serde_json::from_str::<axon_os::mesh_net::MeshAclPolicy>(&raw) {
                    Ok(policy) => match policy.run_acl_tests() {
                        Ok(n) => { let out = serde_json::json!({ "ok": true, "tests_passed": n }); println!("{}", serde_json::to_string_pretty(&out).unwrap()); return ExitCode::SUCCESS; }
                        Err(fails) => { let out = serde_json::json!({ "ok": false, "failures": fails }); println!("{}", serde_json::to_string_pretty(&out).unwrap()); return ExitCode::FAILURE; }
                    },
                    Err(e) => { eprintln!("invalid policy json: {e}"); return ExitCode::FAILURE; }
                }
            }
            Some("magic-dns") => {
                let Some(host) = cmd.get(2) else {
                    eprintln!("usage: axonctl shield magic-dns <hostname>");
                    return ExitCode::FAILURE;
                };
                let mut dns = axon_os::mesh_net::MagicSplitDns::new();
                dns.peer_a_records.insert("gpumaster".into(), Ipv4Addr::new(100, 64, 0, 1));
                dns.peer_a_records.insert("megapc".into(),    Ipv4Addr::new(100, 64, 0, 2));
                dns.peer_a_records.insert("evo".into(),       Ipv4Addr::new(100, 64, 0, 3));
                let res = dns.resolve(host);
                let res_json = serde_json::to_value(&res).unwrap_or(serde_json::Value::Null);
                let out = serde_json::json!({ "ok": true, "query": host, "resolution": res_json });
                println!("{}", serde_json::to_string_pretty(&out).unwrap());
                return ExitCode::SUCCESS;
            }
            Some("stun-probe") => {
                match axon_os::mesh_net::run_loopback_stun_probe() {
                    Ok(addr) => { let out = serde_json::json!({ "ok": true, "mapped_addr": addr.to_string() }); println!("{}", serde_json::to_string_pretty(&out).unwrap()); return ExitCode::SUCCESS; }
                    Err(e) => { eprintln!("stun probe: {e}"); return ExitCode::FAILURE; }
                }
            }
            _ => unreachable!()
        }
    }

    let Some(sock) = socket_path else {
        eprintln!("axonctl: --socket <PATH> or AXOND_SOCKET env required");
        usage();
        return ExitCode::FAILURE;
    };

    let (method, params) = match parse_request(&cmd) {
        Ok(pair) => pair,
        Err(e) => {
            eprintln!("axonctl: {e}");
            usage();
            return ExitCode::FAILURE;
        }
    };

    let mut stream = match UnixStream::connect(&sock) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("axonctl: failed to connect to `{}`: {e}", sock.display());
            return ExitCode::FAILURE;
        }
    };

    let req = RpcRequest {
        schema: AXOND_RPC_SCHEMA.to_string(),
        id: 1,
        method,
        params,
    };

    match rpc_call(&mut stream, &req) {
        Ok(resp) => {
            if resp.ok {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&resp.result.unwrap_or(serde_json::Value::Null))
                        .unwrap()
                );
                ExitCode::SUCCESS
            } else {
                eprintln!(
                    "axonctl: rpc error: {}",
                    resp.error.unwrap_or_else(|| "unknown error".into())
                );
                ExitCode::FAILURE
            }
        }
        Err(e) => {
            eprintln!("axonctl: transport error: {e}");
            ExitCode::FAILURE
        }
    }
}
