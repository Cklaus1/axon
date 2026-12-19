//! `axon-proof` CLI — Frontier Math Verification, Falsification, Extraction, Benchmarking & RSI Cycle.

use axon_proof_db::{build_core_mathdb, import_lean4_export, MathDb, DEFAULT_AMDB_PATH};
use axon_proof_engine::{
    falsify_conjecture, parse_pred, run_frontier_math_bench, run_frontier_rsi_cycle, Conjecture,
    FalsifyBudget, ProofSession, VarDomain,
};
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!(
            "usage: axon-proof <init-db|import-lean4export|falsify|prove|bench|rsi-cycle> [args]"
        );
        std::process::exit(2);
    }

    match args[0].as_str() {
        "init-db" => {
            let out = args
                .get(1)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(DEFAULT_AMDB_PATH));
            let mut db = build_core_mathdb();
            let nbytes = db.save_to_file(&out).expect("save amdb");
            let coh = db.instances.verify_coherence();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "path": out.display().to_string(),
                    "bytes": nbytes,
                    "decls": db.env.decls.len(),
                    "merkle_root": db.merkle_root,
                    "p_i8_coherent": coh.coherent,
                    "instances": coh.instances_checked,
                }))
                .unwrap()
            );
        }
        "import-lean4export" => {
            if args.len() < 2 {
                eprintln!("usage: axon-proof import-lean4export <export.txt> [amdb_path]");
                std::process::exit(2);
            }
            let text = std::fs::read_to_string(&args[1]).expect("read lean4export");
            let db_path = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(DEFAULT_AMDB_PATH));
            let mut db = MathDb::load_from_file(&db_path).unwrap_or_else(|_| build_core_mathdb());
            let rep = import_lean4_export(&mut db.env, &text, 50_000);
            let _ = db.save_to_file(&db_path);
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
        }
        "falsify" => {
            if args.len() < 2 {
                eprintln!("usage: axon-proof falsify \"<predicate>\"");
                std::process::exit(2);
            }
            let pred = parse_pred(&args[1]).expect("parse predicate");
            let mut vs = Vec::new();
            pred.vars(&mut vs);
            let conj = Conjecture {
                name: "cli_falsify".into(),
                domain: "cli".into(),
                vars: vs.into_iter().map(|v| (v, VarDomain::Real)).collect(),
                hypotheses: vec![],
                goal: pred,
                description: args[1].clone(),
            };
            let out = falsify_conjecture(&conj, &FalsifyBudget::default());
            println!("{}", serde_json::to_string_pretty(&out).unwrap());
        }
        "prove" => {
            if args.len() < 2 {
                eprintln!("usage: axon-proof prove \"<predicate>\"");
                std::process::exit(2);
            }
            let pred = parse_pred(&args[1]).expect("parse predicate");
            let mut vs = Vec::new();
            pred.vars(&mut vs);
            let conj = Conjecture {
                name: "cli_prove".into(),
                domain: "cli".into(),
                vars: vs.into_iter().map(|v| (v, VarDomain::Real)).collect(),
                hypotheses: vec![],
                goal: pred,
                description: args[1].clone(),
            };
            let mut sess = ProofSession::new(build_core_mathdb());
            let rep = sess.prove_conjecture(&conj, &FalsifyBudget::default());
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
        }
        "bench" => {
            let db_path = args
                .get(1)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(DEFAULT_AMDB_PATH));
            let rep = run_frontier_math_bench(&db_path);
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
        }
        "rsi-cycle" => {
            let db_path = args
                .get(1)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(DEFAULT_AMDB_PATH));
            let seed: u64 = args
                .get(2)
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(|| {
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(1)
                });
            let arxiv_dir = PathBuf::from("/var/lib/axon-forge/lean_theorems");
            let mut db = MathDb::load_from_file(&db_path).unwrap_or_else(|_| build_core_mathdb());
            let receipt = run_frontier_rsi_cycle(&mut db, seed, Some(&arxiv_dir));
            let _ = db.save_to_file(&db_path);
            println!("{}", serde_json::to_string_pretty(&receipt).unwrap());
        }
        other => {
            eprintln!("unknown subcommand '{other}'");
            std::process::exit(2);
        }
    }
}
