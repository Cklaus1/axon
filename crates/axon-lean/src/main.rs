//! `axon-lean` CLI: Lean 4 -> native via the Axon meta compiler.
//!
//! Subcommands:
//!   translate  T2: Lean .lean -> Rust .rs (decidable subset)
//!   lower      T1: LeanDeclsWire JSON -> PolyModule IR JSON
//!   emit-ll    T1: LeanDeclsWire JSON -> LLVM IR .ll
//!   compile    T2 end-to-end: .lean -> .rs -> native .so via axon-polyglot

use std::path::PathBuf;

use std::io::Write;
use std::time::Instant;

use axon_lean::{lower_lean_decls_json, replay_lean4_export_in_kernel, translate_lean_to_rust};

/// Append-only telemetry log for axon-lean operations (JSONL).
const TELEMETRY_PATH: &str = "/tmp/axon_lean_telemetry.jsonl";

fn telemetry(event: serde_json::Value) {
    if let Ok(line) = serde_json::to_string(&event) {
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(TELEMETRY_PATH)
        {
            let _ = writeln!(f, "{line}");
        }
    }
}

fn now_iso() -> String {
    // Cheap UTC timestamp without extra deps.
    let d = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|x| x.as_secs())
        .unwrap_or(0);
    format!("epoch_{d}")
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: axon-lean <translate|lower|emit-ll|compile|replay-kernel|telemetry> ...");
        std::process::exit(2);
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];

    match cmd {
        "translate" => {
            // translate <in.lean> <out.rs> [module]
            if rest.len() < 2 {
                eprintln!("usage: axon-lean translate <in.lean> <out.rs> [module]");
                std::process::exit(2);
            }
            let src = std::fs::read_to_string(&rest[0]).expect("read lean file");
            let module = rest.get(2).cloned().unwrap_or_else(|| {
                PathBuf::from(&rest[0])
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "lean_mod".into())
            });
            let t0 = Instant::now();
            match translate_lean_to_rust(&src, &module) {
                Ok(rust) => {
                    std::fs::write(&rest[1], rust).expect("write rust file");
                    telemetry(serde_json::json!({
                        "ts": now_iso(), "op": "translate", "status": "ok",
                        "wall_ms": t0.elapsed().as_secs_f64() * 1000.0,
                        "src": rest[0], "out": rest[1],
                    }));
                    println!("OK translated {} -> {}", rest[0], rest[1]);
                }
                Err(e) => {
                    telemetry(serde_json::json!({
                        "ts": now_iso(), "op": "translate", "status": "err",
                        "wall_ms": t0.elapsed().as_secs_f64() * 1000.0,
                        "src": rest[0], "error": e.to_string(),
                    }));
                    eprintln!("T2 translation failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        "lower" => {
            // lower <decls.json> <out_ir.json>
            if rest.len() < 2 {
                eprintln!("usage: axon-lean lower <decls.json> <out_ir.json>");
                std::process::exit(2);
            }
            let t0 = Instant::now();
            let json = std::fs::read_to_string(&rest[0]).expect("read wire json");
            let (module, report) = lower_lean_decls_json(&json).expect("lower");
            std::fs::write(&rest[1], module.to_json_pretty().expect("to_json")).expect("write ir");
            telemetry(serde_json::json!({
                "ts": now_iso(), "op": "lower", "status": "ok",
                "wall_ms": t0.elapsed().as_secs_f64() * 1000.0,
                "decls": report.lowered.len(),
                "rejected_unsound": report.rejected_unsound.len(),
                "skipped": report.skipped.len(),
            }));
            println!(
                "OK lowered {} decls, rejected {} unsound, skipped {}",
                report.lowered.len(),
                report.rejected_unsound.len(),
                report.skipped.len()
            );
            for r in &report.rejected_unsound {
                eprintln!("SOUNDNESS GATE rejected: {r}");
            }
        }
        "emit-ll" => {
            // emit-ll <decls.json> <out.ll>
            if rest.len() < 2 {
                eprintln!("usage: axon-lean emit-ll <decls.json> <out.ll>");
                std::process::exit(2);
            }
            let json = std::fs::read_to_string(&rest[0]).expect("read wire json");
            let (module, _report) = lower_lean_decls_json(&json).expect("lower");
            let ll = axon_polyglot::emit_llvm_ir(&module).expect("emit llvm");
            std::fs::write(&rest[1], ll).expect("write ll");
            println!("OK emitted LLVM IR -> {}", rest[1]);
        }
        "compile" => {
            // compile <in.lean> <out.so> — T2 end-to-end via axon-polyglot rust frontend
            if rest.len() < 2 {
                eprintln!("usage: axon-lean compile <in.lean> <out.so>");
                std::process::exit(2);
            }
            let src = std::fs::read_to_string(&rest[0]).expect("read lean file");
            let module = PathBuf::from(&rest[0])
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "lean_mod".into());
            // Graceful error exit, NOT a panic: one exotic theorem in the
            // input would otherwise crash the whole compile with a backtrace.
            let rust = match translate_lean_to_rust(&src, &module) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("T2 translate failed: {e}");
                    std::process::exit(1);
                }
            };
            // Build a throwaway cargo workspace so the existing Rust frontend
            // (manifest-based) can compile the translated source.
            let work = std::env::temp_dir().join(format!("axon_lean_compile_{}", std::process::id()));
            let pkg = work.join("pkg");
            std::fs::create_dir_all(pkg.join("src")).expect("mkdir work");
            let rs_path = pkg.join("src").join(format!("{module}.rs"));
            // The Rust frontend links through an executable bin target; emit a
            // `main.rs` that re-exports the translated module so the existing
            // pipeline (cargo metadata -> bin target -> LTO -> .so) is reused.
            std::fs::write(&rs_path, rust).expect("write rs");
            std::fs::write(
                pkg.join("src").join("main.rs"),
                format!("#[path = \"{module}.rs\"]\nmod {module};\n\nfn main() {{\n    // T2 artifact is a library; main exists only to satisfy the bin-target linker.\n    let _ = {module}::main_marker();\n}}\n"),
            )
            .expect("write main.rs");
            std::fs::write(
                pkg.join("Cargo.toml"),
                format!("[package]\nname = \"{module}_t2\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
            )
            .expect("write manifest");
            let opts = axon_polyglot::FullProgramOptions {
                cache_dir: work.join("cache"),
                ..Default::default()
            };
            let t0 = Instant::now();
            let so_path = std::path::Path::new(&rest[1]);
            // Fast path: rustc cdylib directly (no cargo metadata pass).
            let status = std::process::Command::new("rustc")
                .args(["--edition", "2021", "-C", "opt-level=3", "-C", "lto", "--crate-type", "cdylib", "-o"])
                .arg(so_path)
                .arg(&rs_path)
                .status()
                .expect("run rustc cdylib");
            let wall = t0.elapsed().as_secs_f64() * 1000.0;
            telemetry(serde_json::json!({
                "ts": now_iso(), "op": "compile",
                "status": if status.success() { "ok" } else { "err" },
                "wall_ms": wall, "src": rest[0], "out": rest[1],
            }));
            if !status.success() {
                eprintln!("rustc cdylib failed");
                std::process::exit(1);
            }
            // Optional receipt via the full meta-compiler pipeline (off by default:
            // `--receipt` re-runs the cargo/LTO path for provenance artifacts).
            if rest.get(2).map(|s| s.as_str()) == Some("--receipt") {
                let exe_out = work.join(format!("{module}_t2_bin"));
                let receipt =
                    axon_polyglot::compile_rust_workspace(&pkg, Some(&exe_out), &opts)
                        .expect("compile rust workspace");
                println!("receipt: {}", receipt.output_path.display());
            }
            println!("OK compiled Lean -> native: {} (shared lib: {})", rest[1], so_path.display());
        }
        "replay-kernel" => {
            // replay-kernel <lean4export.txt> [step_budget]
            if rest.is_empty() {
                eprintln!("usage: axon-lean replay-kernel <lean4export.txt> [step_budget]");
                std::process::exit(2);
            }
            let text = std::fs::read_to_string(&rest[0]).expect("read lean4export file");
            let budget: u64 = rest.get(1).and_then(|s| s.parse().ok()).unwrap_or(1_000_000);
            let rep = replay_lean4_export_in_kernel(&text, budget);
            telemetry(serde_json::json!({
                "ts": now_iso(), "op": "replay-kernel",
                "status": if rep.wrong_acc == 0 { "ok" } else { "rejected" },
                "wall_ms": rep.wall_ms, "proved_decls": rep.proved_decls,
                "rejected_axioms": rep.rejected_axioms, "failed_decls": rep.failed_decls,
            }));
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
            if rep.wrong_acc > 0 {
                std::process::exit(1);
            }
        }
        "telemetry" => {
            // telemetry [path] — aggregate /tmp/axon_lean_telemetry.jsonl
            let path = rest.first().cloned().unwrap_or_else(|| TELEMETRY_PATH.to_string());
            let content = std::fs::read_to_string(&path).unwrap_or_default();
            let mut ops: std::collections::BTreeMap<String, (u64, f64)> = Default::default();
            for line in content.lines() {
                if let Ok(ev) = serde_json::from_str::<serde_json::Value>(line) {
                    let op = ev.get("op").and_then(|v| v.as_str()).unwrap_or("?").to_string();
                    let wall = ev.get("wall_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let e = ops.entry(op).or_insert((0, 0.0));
                    e.0 += 1;
                    e.1 += wall;
                }
            }
            if ops.is_empty() {
                println!("no telemetry yet at {path}");
            } else {
                println!("axon-lean telemetry ({path}):");
                for (op, (n, total)) in ops {
                    println!("  {op}: {n} ops, total {:.1} ms, avg {:.1} ms", total, total / n as f64);
                }
            }
        }
        other => {
            eprintln!("unknown subcommand: {other}");
            std::process::exit(2);
        }
    }
}
