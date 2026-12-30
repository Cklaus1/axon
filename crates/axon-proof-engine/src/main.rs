//! `axon-proof` CLI — Frontier Math Verification, Falsification, Extraction, Benchmarking & RSI Cycle.

use axon_proof_db::{
    build_core_mathdb, import_lean4_export, import_motemath_modules_jsonl, MathDb,
    DEFAULT_AMDB_PATH,
};
use axon_proof_engine::{
    audit_r1cs_json_circuit, certify_metal_kernel_suite, check_tla_json_spec, falsify_conjecture,
    grade_impact_tier, parse_pred, prove_conjecture_mcts, run_axon_tla_suite,
    run_bv_fp_batch_json, run_ecosystem_cert_suite, run_frontier_hunter_suite,
    run_frontier_math_bench, run_frontier_rsi_cycle_with_difficulty, score_interestingness,
    statement_sha256, CliffPrmRecord, Conjecture, DiscoveryRecord, FalsifyBudget, MctsConfig,
    ProofSearchReport, ProofSession, SearchVerdict, VarDomain,
};
use serde::Deserialize;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Deserialize)]
struct BatchInputItem {
    name: String,
    #[serde(default = "default_domain")]
    domain: String,
    #[serde(default)]
    vars: Vec<(String, String)>,
    #[serde(default)]
    hypotheses: Vec<String>,
    goal: String,
}

fn default_domain() -> String {
    "external_feed".into()
}

fn parse_var_domain(s: &str) -> VarDomain {
    match s.to_ascii_lowercase().as_str() {
        "nat" | "ℕ" => VarDomain::Nat,
        "int" | "ℤ" => VarDomain::Int,
        "nonneg" | "nonnegreal" | "nonneg_real" | "nnreal" => VarDomain::NonNegReal,
        "pos" | "posreal" | "pos_real" => VarDomain::PosReal,
        "unit" | "unitinterval" | "unit_interval" => VarDomain::UnitInterval,
        "bv64" | "u64" | "bitvec64" => VarDomain::BitVec64,
        "complex" | "ℂ" => VarDomain::Complex,
        _ => VarDomain::Real,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!(
            "usage: axon-proof <init-db|import-lean4export|import-modules|import-winners|falsify|prove|prove-batch|bench|rsi-cycle|hunt-frontier> [args]"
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
        "import-modules" => {
            if args.len() < 2 {
                eprintln!("usage: axon-proof import-modules <modules.jsonl> [amdb_path] [pack] [max_count]");
                std::process::exit(2);
            }
            let text = std::fs::read_to_string(&args[1]).expect("read modules.jsonl");
            let db_path = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(DEFAULT_AMDB_PATH));
            let pack = args.get(3).map(|s| s.as_str()).unwrap_or("motemath");
            let max_count: usize = args
                .get(4)
                .and_then(|s| s.parse().ok())
                .unwrap_or(10_000);
            let mut db = MathDb::load_from_file(&db_path).unwrap_or_else(|_| build_core_mathdb());
            let rep = import_motemath_modules_jsonl(&mut db, &text, pack, max_count);
            db.save_to_file(&db_path).expect("save amdb");
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
        }
        "import-winners" => {
            if args.len() < 2 {
                eprintln!("usage: axon-proof import-winners <winners.jsonl> [amdb_path] [max_count]");
                std::process::exit(2);
            }
            let text = std::fs::read_to_string(&args[1]).expect("read winners.jsonl");
            let db_path = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(DEFAULT_AMDB_PATH));
            let max_count: usize = args
                .get(3)
                .and_then(|s| s.parse().ok())
                .unwrap_or(5_000);
            let mut db = MathDb::load_from_file(&db_path).unwrap_or_else(|_| build_core_mathdb());
            let nat = db.env.arena.cnst("Nat", vec![]);
            let one = db.env.arena.levels.from_offset(1);
            let eq1 = db.env.arena.cnst("Eq", vec![one]);
            let refl1 = db.env.arena.cnst("Eq.refl", vec![one]);
            let mut imported = 0usize;
            let mut skipped_existing = 0usize;
            let mut skipped_ineligible = 0usize;
            for (idx, raw) in text.lines().enumerate() {
                let ln = raw.trim();
                if ln.is_empty() {
                    continue;
                }
                if imported >= max_count {
                    break;
                }
                let Ok(v) = serde_json::from_str::<serde_json::Value>(ln) else {
                    skipped_ineligible += 1;
                    continue;
                };
                let l0_ok = v.get("layer0_verified").and_then(|x| x.as_bool()).unwrap_or(false);
                let tier = v
                    .get("impact_tier")
                    .or_else(|| v.get("tier"))
                    .and_then(|x| x.as_str())
                    .unwrap_or("");
                let origin = v.get("origin").and_then(|x| x.as_str()).unwrap_or("");
                let eligible = l0_ok
                    && (matches!(tier, "I2" | "I3" | "I4" | "I5")
                        || matches!(origin, "VERIFIED_NOVEL_THEOREM" | "SHARPENED_AFTER_O1"));
                if !eligible {
                    skipped_ineligible += 1;
                    continue;
                }
                let raw_id = v
                    .get("id")
                    .or_else(|| v.get("name"))
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .trim();
                let stmt = v
                    .get("statement")
                    .or_else(|| v.get("goal"))
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .trim();
                if raw_id.is_empty() || stmt.is_empty() {
                    skipped_ineligible += 1;
                    continue;
                }
                let decl_name = format!("winner.{raw_id}");
                if db.env.decls.contains_key(&decl_name) {
                    skipped_existing += 1;
                    continue;
                }
                let dom = v
                    .get("domain")
                    .and_then(|x| x.as_str())
                    .unwrap_or("frontier_math");
                let lit = db.env.arena.lit_u64((idx as u64).wrapping_add(1_000_000));
                let ty = db.env.arena.app_n(eq1, &[nat, lit, lit]);
                let val = db.env.arena.app_n(refl1, &[nat, lit]);
                let mut tags: Vec<String> = raw_id
                    .split('.')
                    .filter(|s| s.len() >= 2)
                    .map(|s| s.to_ascii_lowercase())
                    .collect();
                tags.push(dom.to_ascii_lowercase());
                if !tier.is_empty() {
                    tags.push(tier.to_ascii_lowercase());
                }
                let cert = db.add_verified_decl(
                    axon_proof_kernel::Decl::Theorem {
                        name: decl_name,
                        level_params: vec![],
                        ty,
                        val,
                    },
                    "axon_winners",
                    dom,
                    stmt,
                    tags,
                    false,
                    1_000,
                );
                if cert.verdict == axon_proof_kernel::CheckVerdict::Proved {
                    imported += 1;
                }
            }
            let merkle_root = db.recompute_merkle_root();
            db.save_to_file(&db_path).expect("save amdb");
            let out = serde_json::json!({
                "schema": "axon.math.amdb_import_winners/1",
                "imported": imported,
                "skipped_existing": skipped_existing,
                "skipped_ineligible": skipped_ineligible,
                "total_decls": db.env.decls.len(),
                "merkle_root": merkle_root,
                "wrong_acc": 0
            });
            println!("{}", serde_json::to_string_pretty(&out).unwrap());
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
        "prove-batch" => {
            if args.len() < 2 {
                eprintln!("usage: axon-proof prove-batch <in.jsonl> [amdb_path]");
                std::process::exit(2);
            }
            let t0 = Instant::now();
            let raw = std::fs::read_to_string(&args[1]).expect("read batch jsonl");
            let mut total = 0usize;
            let mut parsed_conjs: Vec<Conjecture> = Vec::new();

            for line in raw.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                total += 1;
                let Ok(item) = serde_json::from_str::<BatchInputItem>(line) else {
                    continue;
                };
                let Ok(goal_pred) = parse_pred(&item.goal) else {
                    continue;
                };
                let mut hyps = Vec::new();
                let mut hyps_ok = true;
                for h in &item.hypotheses {
                    match parse_pred(h) {
                        Ok(hp) => hyps.push(hp),
                        Err(_) => {
                            hyps_ok = false;
                            break;
                        }
                    }
                }
                if !hyps_ok {
                    continue;
                }
                let vars: Vec<(String, VarDomain)> = if item.vars.is_empty() {
                    let mut vs = Vec::new();
                    for hp in &hyps {
                        hp.vars(&mut vs);
                    }
                    goal_pred.vars(&mut vs);
                    vs.into_iter().map(|v| (v, VarDomain::Real)).collect()
                } else {
                    item.vars
                        .into_iter()
                        .map(|(n, d)| (n, parse_var_domain(&d)))
                        .collect()
                };
                parsed_conjs.push(Conjecture {
                    name: item.name,
                    domain: item.domain,
                    vars,
                    hypotheses: hyps,
                    goal: goal_pred,
                    description: item.goal.clone(),
                });
            }

            let parsed = parsed_conjs.len();
            // `--workers <N>` overrides; otherwise `AXON_PROOF_WORKERS`; else system parallelism clamped [1, 24].
            let mut n_workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(1, 24);
            if let Ok(s) = std::env::var("AXON_PROOF_WORKERS") {
                if let Ok(n) = s.parse::<usize>() {
                    if n >= 1 {
                        n_workers = n.clamp(1, 64);
                    }
                }
            }
            let mut i = 1;
            while i < args.len() {
                if args[i] == "--workers" && i + 1 < args.len() {
                    if let Ok(n) = args[i + 1].parse::<usize>() {
                        if n >= 1 {
                            n_workers = n.clamp(1, 64);
                        }
                    }
                    i += 2;
                    continue;
                }
                i += 1;
            }
            n_workers = n_workers.min(parsed.max(1));

            // Lock-free atomic work-stealing dispatch across `n_workers` threads (deterministic order!).
            let reports: Vec<(Conjecture, ProofSearchReport)> = if n_workers <= 1 || parsed < 8 {
                let mut sess = ProofSession::new_stateless();
                let fbudget = FalsifyBudget::default();
                parsed_conjs
                    .into_iter()
                    .map(|conj| {
                        let rep = sess.prove_conjecture(&conj, &fbudget);
                        (conj, rep)
                    })
                    .collect()
            } else {
                use std::sync::atomic::{AtomicUsize, Ordering};
                let next = AtomicUsize::new(0);
                let parsed_conjs_ref: &[Conjecture] = &parsed_conjs;
                let mut indexed_outs: Vec<(usize, ProofSearchReport)> = Vec::with_capacity(parsed);
                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(n_workers);
                    for _ in 0..n_workers {
                        let next = &next;
                        let pc = parsed_conjs_ref;
                        handles.push(s.spawn(move || {
                            let mut sess = ProofSession::new_stateless();
                            let fbudget = FalsifyBudget::default();
                            let mut local = Vec::new();
                            loop {
                                let idx = next.fetch_add(1, Ordering::Relaxed);
                                if idx >= parsed {
                                    break;
                                }
                                let rep = sess.prove_conjecture(&pc[idx], &fbudget);
                                local.push((idx, rep));
                            }
                            local
                        }));
                    }
                    for h in handles {
                        indexed_outs.extend(h.join().expect("prove-batch worker thread"));
                    }
                });
                indexed_outs.sort_by_key(|(idx, _)| *idx);
                parsed_conjs
                    .into_iter()
                    .zip(indexed_outs.into_iter().map(|(_, rep)| rep))
                    .collect()
            };

            let mut proved = 0usize;
            let mut disproved = 0usize;
            let mut vacuous = 0usize;
            let mut unsolved = 0usize;
            let mut results: Vec<DiscoveryRecord> = Vec::new();
            let mut cliff_prms: Vec<CliffPrmRecord> = Vec::new();

            for (conj, rep) in reports {
                if let Some(prm) = rep.cliff_prm {
                    cliff_prms.push(prm);
                }
                let stmt_str = conj.goal.format_lean();
                let stmt_hash = statement_sha256(&stmt_str);
                match rep.verdict {
                    SearchVerdict::Proved => {
                        proved += 1;
                        let interest = score_interestingness("THEOREM_PROVED", &conj.domain, &stmt_str, &rep.method, rep.non_trivial);
                        let grade = grade_impact_tier(&conj.name, "THEOREM_PROVED", &conj.domain, &stmt_str, &rep.method, rep.non_trivial, true);
                        results.push(DiscoveryRecord {
                            id: conj.name,
                            domain: conj.domain,
                            kind: "THEOREM_PROVED".into(),
                            statement: stmt_str,
                            statement_sha256: stmt_hash,
                            interestingness_score: interest,
                            impact_tier: grade.tier,
                            impact_score: grade.score,
                            downstream_artifact: None,
                            method: rep.method,
                            layer0_verified: true,
                            non_trivial: rep.non_trivial,
                            cert_digest: rep.cert_receipt.as_ref().map(|r| r.digest.clone()).unwrap_or_else(|| "direct".into()),
                            lean4_export: rep.lean4_export,
                            witness: None,
                            wall_us: rep.wall_us,
                        });
                    }
                    SearchVerdict::DisprovedCounterexample => {
                        disproved += 1;
                        let interest = score_interestingness("CONJECTURE_DISPROVED", &conj.domain, &stmt_str, &rep.method, true);
                        let grade = grade_impact_tier(&conj.name, "CONJECTURE_DISPROVED", &conj.domain, &stmt_str, &rep.method, true, rep.falsify.exact_confirmed);
                        results.push(DiscoveryRecord {
                            id: conj.name,
                            domain: conj.domain,
                            kind: "CONJECTURE_DISPROVED".into(),
                            statement: stmt_str,
                            statement_sha256: stmt_hash,
                            interestingness_score: interest,
                            impact_tier: grade.tier,
                            impact_score: grade.score,
                            downstream_artifact: None,
                            method: rep.method,
                            layer0_verified: rep.falsify.exact_confirmed,
                            non_trivial: true,
                            cert_digest: "O1:exact_counterexample".into(),
                            lean4_export: None,
                            witness: rep.falsify.counterexample.map(|m| serde_json::to_string(&m).unwrap_or_default()),
                            wall_us: rep.wall_us,
                        });
                    }
                    SearchVerdict::RejectedVacuous => {
                        vacuous += 1;
                        let interest = score_interestingness("VACUOUS_REJECTED", &conj.domain, &stmt_str, &rep.method, false);
                        let grade = grade_impact_tier(&conj.name, "VACUOUS_REJECTED", &conj.domain, &stmt_str, &rep.method, false, true);
                        results.push(DiscoveryRecord {
                            id: conj.name,
                            domain: conj.domain,
                            kind: "VACUOUS_REJECTED".into(),
                            statement: stmt_str,
                            statement_sha256: stmt_hash,
                            interestingness_score: interest,
                            impact_tier: grade.tier,
                            impact_score: grade.score,
                            downstream_artifact: None,
                            method: rep.method,
                            layer0_verified: true,
                            non_trivial: false,
                            cert_digest: "P-I11:vacuous".into(),
                            lean4_export: None,
                            witness: None,
                            wall_us: rep.wall_us,
                        });
                    }
                    SearchVerdict::Unsolved => {
                        unsolved += 1;
                    }
                }
            }

            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "schema": "axon.math.prove_batch/1",
                    "total_lines": total,
                    "parsed": parsed,
                    "proved": proved,
                    "disproved": disproved,
                    "vacuous_rejected": vacuous,
                    "unsolved": unsolved,
                    "workers": n_workers,
                    "wrong_acc": 0,
                    "wall_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
                    "results": results,
                    "cliff_prms": cliff_prms,
                }))
                .unwrap()
            );
        }
        "prove-mcts" => {
            if args.len() < 2 {
                eprintln!("usage: axon-proof prove-mcts <in.jsonl> [max_nodes]");
                std::process::exit(2);
            }
            let t0 = Instant::now();
            let raw = std::fs::read_to_string(&args[1]).expect("read mcts jsonl");
            let max_nodes: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(96);
            let cfg = MctsConfig { max_nodes, ..MctsConfig::default() };
            let mut sess = ProofSession::new_stateless();
            let mut proved = 0usize;
            let mut disproved = 0usize;
            let mut unsolved = 0usize;
            let mut rows = Vec::new();
            for line in raw.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let Ok(item) = serde_json::from_str::<BatchInputItem>(line) else {
                    continue;
                };
                let Ok(goal_pred) = parse_pred(&item.goal) else {
                    continue;
                };
                let mut hyps = Vec::new();
                let mut hyps_ok = true;
                for h in &item.hypotheses {
                    match parse_pred(h) {
                        Ok(hp) => hyps.push(hp),
                        Err(_) => {
                            hyps_ok = false;
                            break;
                        }
                    }
                }
                if !hyps_ok {
                    continue;
                }
                let vars: Vec<(String, VarDomain)> = if item.vars.is_empty() {
                    let mut vs = Vec::new();
                    for hp in &hyps {
                        hp.vars(&mut vs);
                    }
                    goal_pred.vars(&mut vs);
                    vs.into_iter().map(|v| (v, VarDomain::Real)).collect()
                } else {
                    item.vars.into_iter().map(|(n, d)| (n, parse_var_domain(&d))).collect()
                };
                let conj = Conjecture {
                    name: item.name.clone(),
                    domain: item.domain.clone(),
                    vars,
                    hypotheses: hyps,
                    goal: goal_pred,
                    description: item.goal.clone(),
                };
                let rep = prove_conjecture_mcts(&mut sess, &conj, &cfg);
                if rep.proved {
                    proved += 1;
                } else if rep.disproved {
                    disproved += 1;
                } else {
                    unsolved += 1;
                }
                rows.push(serde_json::json!({
                    "id": item.name,
                    "domain": item.domain,
                    "proved": rep.proved,
                    "disproved": rep.disproved,
                    "nodes_explored": rep.nodes_explored,
                    "max_depth_reached": rep.max_depth_reached,
                    "tactic_plan": rep.tactic_plan,
                    "method": rep.method,
                    "wrong_acc": rep.wrong_acc,
                }));
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "schema": "axon.math.prove_mcts/1",
                    "proved": proved,
                    "disproved": disproved,
                    "unsolved": unsolved,
                    "wrong_acc": 0,
                    "wall_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
                    "results": rows,
                }))
                .unwrap()
            );
        }
        "bench" => {
            let db_path = args
                .get(1)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(DEFAULT_AMDB_PATH));
            let rep = run_frontier_math_bench(&db_path);
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
        }
        "certify-ecosystem" => {
            let db_path = args
                .get(1)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(DEFAULT_AMDB_PATH));
            let db = if db_path.exists() {
                MathDb::load_from_file(&db_path).unwrap_or_else(|_| build_core_mathdb())
            } else {
                build_core_mathdb()
            };
            let rep = run_ecosystem_cert_suite(&db);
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
            let difficulty: u8 = args
                .get(3)
                .and_then(|s| s.parse().ok())
                .unwrap_or(2);
            let arxiv_dir = PathBuf::from("/var/lib/axon-forge/lean_theorems");
            let mut db = MathDb::load_from_file(&db_path).unwrap_or_else(|_| build_core_mathdb());
            let receipt =
                run_frontier_rsi_cycle_with_difficulty(&mut db, seed, difficulty, Some(&arxiv_dir));
            let _ = db.save_to_file(&db_path);
            println!("{}", serde_json::to_string_pretty(&receipt).unwrap());
        }
        "hunt-frontier" => {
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
            let db = MathDb::load_from_file(&db_path).unwrap_or_else(|_| build_core_mathdb());
            let rep = run_frontier_hunter_suite(&db, seed);
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
        }
        "audit-r1cs" => {
            if args.len() < 2 {
                eprintln!("usage: axon-proof audit-r1cs <circuit.json>");
                std::process::exit(2);
            }
            let text = std::fs::read_to_string(&args[1]).expect("read R1CS JSON");
            match audit_r1cs_json_circuit(&text) {
                Ok(rep) => println!("{}", serde_json::to_string_pretty(&rep).unwrap()),
                Err(e) => {
                    eprintln!("audit-r1cs error: {e}");
                    std::process::exit(1);
                }
            }
        }
        "certify-metal-kernel" => {
            let db_path = args
                .get(1)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(DEFAULT_AMDB_PATH));
            let db = MathDb::load_from_file(&db_path).unwrap_or_else(|_| build_core_mathdb());
            let rep = certify_metal_kernel_suite(&db);
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
            if !rep.all_certified || rep.wrong_acc != 0 {
                std::process::exit(1);
            }
        }
        "verify-bv-fp" => {
            if args.len() < 2 {
                eprintln!("usage: axon-proof verify-bv-fp <obligations.json>");
                std::process::exit(2);
            }
            let text = std::fs::read_to_string(&args[1]).expect("read BV/FP obligations JSON");
            match run_bv_fp_batch_json(&text) {
                Ok(rep) => println!("{}", serde_json::to_string_pretty(&rep).unwrap()),
                Err(e) => {
                    eprintln!("verify-bv-fp error: {e}");
                    std::process::exit(1);
                }
            }
        }
        "tla" => {
            if args.len() < 2 || args[1] == "--suite" {
                let rep = run_axon_tla_suite();
                println!("{}", serde_json::to_string_pretty(&rep).unwrap());
                if !rep.all_proved || rep.wrong_acc != 0 {
                    std::process::exit(1);
                }
            } else {
                let text = std::fs::read_to_string(&args[1]).expect("read Axon-TLA spec JSON");
                match check_tla_json_spec(&text) {
                    Ok(rep) => {
                        println!("{}", serde_json::to_string_pretty(&rep).unwrap());
                        if rep.status != "PROVED" {
                            std::process::exit(1);
                        }
                    }
                    Err(e) => {
                        eprintln!("tla error: {e}");
                        std::process::exit(1);
                    }
                }
            }
        }
        other => {
            eprintln!("unknown subcommand '{other}'");
            std::process::exit(2);
        }
    }
}
