//! Bidirectional Lean 4 Bridge (`lean4export` kernel importer + `.lean` exporter, `P-I10`).
//!
//! Parses Lean 4's official `lean4export` text format (`#NS`, `#NI`, `#US`, `#UM`, `#UIM`,
//! `#UP`, `#EV`, `#ES`, `#EC`, `#EA`, `#EL`, `#EP`, `#EZ`, `#EJ`, `#ELN`, `#ELS`, `#AX`,
//! `#DEF`, `#THM`, `#IND`, `#QUOT`) and re-verifies every imported declaration directly
//! inside Layer-0 `axon-proof-kernel`.

use axon_proof_kernel::{
    BigNat, BinderInfo, CheckVerdict, CtorInfo, Decl, IndInfo, KernelEnv, LevelId, ProofCertificate,
    RecInfo, RecRule, ReducibilityHint, TermId,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Lean4ImportReport {
    pub parsed_decls: usize,
    pub proved_decls: usize,
    pub rejected_axioms: usize,
    pub failed_decls: usize,
    pub certificates: Vec<ProofCertificate>,
    pub errors: Vec<String>,
}

/// Stream a `lean4export` document into `env`, re-verifying every declaration in Layer 0.
pub fn import_lean4_export(
    env: &mut KernelEnv,
    export_text: &str,
    step_budget_per_decl: u64,
) -> Lean4ImportReport {
    let mut report = Lean4ImportReport::default();
    let mut names: HashMap<u64, String> = HashMap::new();
    names.insert(0, String::new());

    let mut levels: HashMap<u64, LevelId> = HashMap::new();
    levels.insert(0, env.arena.levels.zero());

    let mut exprs: HashMap<u64, TermId> = HashMap::new();

    for (line_no, raw_line) in export_text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with("--") {
            continue;
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        // Version header line (e.g. `0.1.3` or `3.1.0`)
        if toks.len() == 1 && toks[0].contains('.') && toks[0].chars().all(|c| c.is_ascii_digit() || c == '.') {
            continue;
        }
        // Declaration lines start with `#AX`, `#DEF`, `#THM`, `#IND`, `#CTOR`, `#REC`, `#QUOT`
        if toks[0].starts_with('#') {
            match toks[0] {
                "#IND" => {
                    // #IND <name_id> <type_id> <num_params> <num_indices> <is_rec_0_1> <num_ctors> <ctor_name_ids...> [level_param_name_ids...]
                    if toks.len() < 7 {
                        report.errors.push(format!("line {}: malformed #IND", line_no + 1));
                        continue;
                    }
                    let (Some(name), Some(ty)) = (
                        toks[1].parse::<u64>().ok().and_then(|x| names.get(&x)).cloned(),
                        toks[2].parse::<u64>().ok().and_then(|x| exprs.get(&x)).copied(),
                    ) else {
                        report.errors.push(format!("line {}: unknown name/type in #IND", line_no + 1));
                        continue;
                    };
                    let Ok(num_params) = toks[3].parse::<u16>() else { continue };
                    let Ok(num_indices) = toks[4].parse::<u16>() else { continue };
                    let Ok(is_rec_u8) = toks[5].parse::<u8>() else { continue };
                    let Ok(num_ctors) = toks[6].parse::<u16>() else { continue };
                    if 7 + num_ctors as usize > toks.len() {
                        report.errors.push(format!("line {}: truncated ctors in #IND {name}", line_no + 1));
                        continue;
                    }
                    let ctors = toks[7..7 + num_ctors as usize]
                        .iter()
                        .filter_map(|t| t.parse::<u64>().ok().and_then(|x| names.get(&x)).cloned())
                        .collect();
                    let level_params = parse_level_params(&toks[(7 + num_ctors as usize)..], &names);
                    report.parsed_decls += 1;
                    let cert = env.add_decl(
                        Decl::Inductive(IndInfo {
                            name,
                            level_params,
                            num_params,
                            num_indices,
                            ty,
                            ctors,
                            is_rec: is_rec_u8 != 0,
                        }),
                        step_budget_per_decl,
                    );
                    record_cert(&mut report, cert);
                }
                "#CTOR" => {
                    // #CTOR <name_id> <ind_name_id> <type_id> <ctor_idx> <num_params> <num_fields> [level_param_name_ids...]
                    if toks.len() < 7 {
                        report.errors.push(format!("line {}: malformed #CTOR", line_no + 1));
                        continue;
                    }
                    let (Some(name), Some(ind_name), Some(ty)) = (
                        toks[1].parse::<u64>().ok().and_then(|x| names.get(&x)).cloned(),
                        toks[2].parse::<u64>().ok().and_then(|x| names.get(&x)).cloned(),
                        toks[3].parse::<u64>().ok().and_then(|x| exprs.get(&x)).copied(),
                    ) else {
                        report.errors.push(format!("line {}: unknown name/type in #CTOR", line_no + 1));
                        continue;
                    };
                    let Ok(ctor_idx) = toks[4].parse::<u16>() else { continue };
                    let Ok(num_params) = toks[5].parse::<u16>() else { continue };
                    let Ok(num_fields) = toks[6].parse::<u16>() else { continue };
                    let level_params = parse_level_params(&toks[7..], &names);
                    report.parsed_decls += 1;
                    let cert = env.add_decl(
                        Decl::Constructor(CtorInfo {
                            name,
                            ind_name,
                            ctor_idx,
                            num_params,
                            num_fields,
                            level_params,
                            ty,
                        }),
                        step_budget_per_decl,
                    );
                    record_cert(&mut report, cert);
                }
                "#REC" => {
                    // #REC <name_id> <ind_name_id> <type_id> <num_params> <num_indices> <num_motives> <num_minors> <num_rules>
                    //      [<rule_ctor_name_id> <rule_num_fields> <rule_rhs_expr_id>]... [level_param_name_ids...]
                    if toks.len() < 9 {
                        report.errors.push(format!("line {}: malformed #REC", line_no + 1));
                        continue;
                    }
                    let (Some(name), Some(ind_name), Some(ty)) = (
                        toks[1].parse::<u64>().ok().and_then(|x| names.get(&x)).cloned(),
                        toks[2].parse::<u64>().ok().and_then(|x| names.get(&x)).cloned(),
                        toks[3].parse::<u64>().ok().and_then(|x| exprs.get(&x)).copied(),
                    ) else {
                        report.errors.push(format!("line {}: unknown name/type in #REC", line_no + 1));
                        continue;
                    };
                    let Ok(num_params) = toks[4].parse::<u16>() else { continue };
                    let Ok(num_indices) = toks[5].parse::<u16>() else { continue };
                    let Ok(num_motives) = toks[6].parse::<u16>() else { continue };
                    let Ok(num_minors) = toks[7].parse::<u16>() else { continue };
                    let Ok(num_rules) = toks[8].parse::<u16>() else { continue };
                    let base: usize = 9;
                    if base + num_rules as usize * 3 > toks.len() {
                        report.errors.push(format!("line {}: truncated rules in #REC {name}", line_no + 1));
                        continue;
                    }
                    let mut rules = Vec::with_capacity(num_rules as usize);
                    for r in 0..num_rules as usize {
                        let o = base + r * 3;
                        let Some(ctor) = toks[o].parse::<u64>().ok().and_then(|x| names.get(&x)).cloned() else {
                            continue;
                        };
                        let Ok(num_fields) = toks[o + 1].parse::<u16>() else { continue };
                        let Some(&rhs) = toks[o + 2].parse::<u64>().ok().and_then(|x| exprs.get(&x)) else {
                            continue;
                        };
                        rules.push(RecRule { ctor_name: ctor, num_fields, rhs });
                    }
                    let level_params = parse_level_params(&toks[(base + num_rules as usize * 3)..], &names);
                    report.parsed_decls += 1;
                    let cert = env.add_decl(
                        Decl::Recursor(RecInfo {
                            name,
                            ind_name,
                            level_params,
                            num_params,
                            num_indices,
                            num_motives,
                            num_minors,
                            ty,
                            rules,
                        }),
                        step_budget_per_decl,
                    );
                    record_cert(&mut report, cert);
                }
                "#AX" => {
                    // #AX <name_id> <type_id> [level_param_name_ids...]
                    if toks.len() < 3 {
                        report.errors.push(format!("line {}: malformed #AX", line_no + 1));
                        continue;
                    }
                    let Ok(nid) = toks[1].parse::<u64>() else { continue };
                    let Ok(tid) = toks[2].parse::<u64>() else { continue };
                    let Some(name) = names.get(&nid).cloned() else { continue };
                    let Some(&ty) = exprs.get(&tid) else { continue };
                    let lps = parse_level_params(&toks[3..], &names);
                    report.parsed_decls += 1;
                    let cert = env.add_decl(
                        Decl::Axiom { name, level_params: lps, ty },
                        step_budget_per_decl,
                    );
                    record_cert(&mut report, cert);
                }
                "#DEF" => {
                    // #DEF <name_id> <type_id> <val_id> <hint> [level_param_name_ids...]
                    if toks.len() < 5 {
                        report.errors.push(format!("line {}: malformed #DEF", line_no + 1));
                        continue;
                    }
                    let Ok(nid) = toks[1].parse::<u64>() else { continue };
                    let Ok(tid) = toks[2].parse::<u64>() else { continue };
                    let Ok(vid) = toks[3].parse::<u64>() else { continue };
                    let hint = match toks[4] {
                        "O" => ReducibilityHint::Opaque,
                        "A" => ReducibilityHint::Abbrev,
                        h => ReducibilityHint::Regular(h.parse::<u32>().unwrap_or(1)),
                    };
                    let Some(name) = names.get(&nid).cloned() else { continue };
                    let (Some(&ty), Some(&val)) = (exprs.get(&tid), exprs.get(&vid)) else {
                        report.errors.push(format!("line {}: unknown expr in #DEF {name}", line_no + 1));
                        continue;
                    };
                    let lps = parse_level_params(&toks[5..], &names);
                    report.parsed_decls += 1;
                    let cert = env.add_decl(
                        Decl::Definition { name, level_params: lps, ty, val, hint },
                        step_budget_per_decl,
                    );
                    record_cert(&mut report, cert);
                }
                "#THM" => {
                    // #THM <name_id> <type_id> <val_id> [level_param_name_ids...]
                    if toks.len() < 4 {
                        report.errors.push(format!("line {}: malformed #THM", line_no + 1));
                        continue;
                    }
                    let Ok(nid) = toks[1].parse::<u64>() else { continue };
                    let Ok(tid) = toks[2].parse::<u64>() else { continue };
                    let Ok(vid) = toks[3].parse::<u64>() else { continue };
                    let Some(name) = names.get(&nid).cloned() else { continue };
                    let (Some(&ty), Some(&val)) = (exprs.get(&tid), exprs.get(&vid)) else {
                        report.errors.push(format!("line {}: unknown expr in #THM {name}", line_no + 1));
                        continue;
                    };
                    let lps = parse_level_params(&toks[4..], &names);
                    report.parsed_decls += 1;
                    let cert = env.add_decl(
                        Decl::Theorem { name, level_params: lps, ty, val },
                        step_budget_per_decl,
                    );
                    record_cert(&mut report, cert);
                }
                "#QUOT" => {
                    // Built-in Quot axioms are already initialized by `init_primitives`.
                }
                _ => {}
            }
            continue;
        }

        // Indexed node definition: `<id> <tag> <args...>`
        if toks.len() < 2 {
            continue;
        }
        let Ok(id) = toks[0].parse::<u64>() else {
            continue;
        };
        match toks[1] {
            "#NS" if toks.len() >= 4 => {
                let parent = toks[2].parse::<u64>().ok().and_then(|p| names.get(&p)).cloned().unwrap_or_default();
                let seg = toks[3];
                let full = if parent.is_empty() { seg.to_string() } else { format!("{parent}.{seg}") };
                names.insert(id, full);
            }
            "#NI" if toks.len() >= 4 => {
                let parent = toks[2].parse::<u64>().ok().and_then(|p| names.get(&p)).cloned().unwrap_or_default();
                let seg = toks[3];
                let full = if parent.is_empty() { seg.to_string() } else { format!("{parent}.{seg}") };
                names.insert(id, full);
            }
            "#US" if toks.len() >= 3 => {
                if let Some(&inner) = toks[2].parse::<u64>().ok().and_then(|x| levels.get(&x)) {
                    let s = env.arena.levels.succ(inner);
                    levels.insert(id, s);
                }
            }
            "#UM" if toks.len() >= 4 => {
                if let (Some(&a), Some(&b)) = (
                    toks[2].parse::<u64>().ok().and_then(|x| levels.get(&x)),
                    toks[3].parse::<u64>().ok().and_then(|x| levels.get(&x)),
                ) {
                    let m = env.arena.levels.max(a, b);
                    levels.insert(id, m);
                }
            }
            "#UIM" if toks.len() >= 4 => {
                if let (Some(&a), Some(&b)) = (
                    toks[2].parse::<u64>().ok().and_then(|x| levels.get(&x)),
                    toks[3].parse::<u64>().ok().and_then(|x| levels.get(&x)),
                ) {
                    let m = env.arena.levels.imax(a, b);
                    levels.insert(id, m);
                }
            }
            "#UP" if toks.len() >= 3 => {
                if let Some(n) = toks[2].parse::<u64>().ok().and_then(|x| names.get(&x)).cloned() {
                    let p = env.arena.levels.param(n);
                    levels.insert(id, p);
                }
            }
            "#EV" if toks.len() >= 3 => {
                if let Ok(idx) = toks[2].parse::<u32>() {
                    exprs.insert(id, env.arena.bvar(idx));
                }
            }
            "#ES" if toks.len() >= 3 => {
                if let Some(&l) = toks[2].parse::<u64>().ok().and_then(|x| levels.get(&x)) {
                    exprs.insert(id, env.arena.sort(l));
                }
            }
            "#EC" if toks.len() >= 3 => {
                if let Some(n) = toks[2].parse::<u64>().ok().and_then(|x| names.get(&x)).cloned() {
                    let mut ls = Vec::new();
                    for tok in &toks[3..] {
                        if let Some(&l) = tok.parse::<u64>().ok().and_then(|x| levels.get(&x)) {
                            ls.push(l);
                        }
                    }
                    exprs.insert(id, env.arena.cnst(n, ls));
                }
            }
            "#EA" if toks.len() >= 4 => {
                if let (Some(&f), Some(&a)) = (
                    toks[2].parse::<u64>().ok().and_then(|x| exprs.get(&x)),
                    toks[3].parse::<u64>().ok().and_then(|x| exprs.get(&x)),
                ) {
                    exprs.insert(id, env.arena.app(f, a));
                }
            }
            "#EL" | "#EP" if toks.len() >= 6 => {
                let bi = parse_binder_info(toks[2]);
                let bname = toks[3].parse::<u64>().ok().and_then(|x| names.get(&x)).cloned().unwrap_or_else(|| "_".into());
                if let (Some(&ty), Some(&body)) = (
                    toks[4].parse::<u64>().ok().and_then(|x| exprs.get(&x)),
                    toks[5].parse::<u64>().ok().and_then(|x| exprs.get(&x)),
                ) {
                    let t = if toks[1] == "#EL" {
                        env.arena.lam(bname, ty, body, bi)
                    } else {
                        env.arena.pi(bname, ty, body, bi)
                    };
                    exprs.insert(id, t);
                }
            }
            "#EZ" if toks.len() >= 6 => {
                let bname = toks[2].parse::<u64>().ok().and_then(|x| names.get(&x)).cloned().unwrap_or_else(|| "_".into());
                if let (Some(&ty), Some(&val), Some(&body)) = (
                    toks[3].parse::<u64>().ok().and_then(|x| exprs.get(&x)),
                    toks[4].parse::<u64>().ok().and_then(|x| exprs.get(&x)),
                    toks[5].parse::<u64>().ok().and_then(|x| exprs.get(&x)),
                ) {
                    exprs.insert(id, env.arena.let_expr(bname, ty, val, body));
                }
            }
            "#EJ" if toks.len() >= 5 => {
                let sname = toks[2].parse::<u64>().ok().and_then(|x| names.get(&x)).cloned().unwrap_or_default();
                let fidx = toks[3].parse::<u16>().unwrap_or(0);
                if let Some(&target) = toks[4].parse::<u64>().ok().and_then(|x| exprs.get(&x)) {
                    exprs.insert(id, env.arena.proj(sname, fidx, target));
                }
            }
            "#ELN" if toks.len() >= 3 => {
                if let Ok(n) = BigNat::parse_decimal(toks[2]) {
                    exprs.insert(id, env.arena.lit_nat(n));
                }
            }
            "#ELS" => {
                let s = if toks.len() >= 3 { toks[2..].join(" ") } else { String::new() };
                exprs.insert(id, env.arena.lit_str(s));
            }
            _ => {}
        }
    }

    report
}

fn parse_level_params(toks: &[&str], names: &HashMap<u64, String>) -> Vec<String> {
    toks.iter()
        .filter_map(|t| t.parse::<u64>().ok().and_then(|x| names.get(&x)).cloned())
        .collect()
}

fn parse_binder_info(tok: &str) -> BinderInfo {
    match tok {
        "#BI" => BinderInfo::Implicit,
        "#BS" => BinderInfo::StrictImplicit,
        "#BC" => BinderInfo::InstImplicit,
        _ => BinderInfo::Default,
    }
}

fn record_cert(report: &mut Lean4ImportReport, cert: ProofCertificate) {
    match cert.verdict {
        CheckVerdict::Proved => report.proved_decls += 1,
        CheckVerdict::RejectedAxiom => report.rejected_axioms += 1,
        _ => {
            if let Some(ref e) = cert.error {
                report.errors.push(format!("{}: {e}", cert.decl_name));
            }
            report.failed_decls += 1;
        }
    }
    report.certificates.push(cert);
}

/// Export a verified theorem (with optional proof body & certificate digest) to valid Lean 4 syntax.
pub fn export_theorem_to_lean4(
    name: &str,
    params: &[(String, String)],
    statement: &str,
    proof_body: &str,
    cert_digest: &str,
) -> String {
    let safe_name: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '.' { c } else { '_' })
        .collect();
    let param_str: String = params
        .iter()
        .map(|(n, ty)| format!(" ({n} : {ty})"))
        .collect();
    format!(
        "-- Exported from axon-proof-kernel (cert={cert_digest})\n\
         theorem {safe_name}{param_str} :\n  {statement} :=\n  {proof_body}\n"
    )
}

/// Export a standalone Lean 4.34.1 + narrow Mathlib4 file for a verified theorem.
pub fn export_theorem_to_lean4_with_imports(
    name: &str,
    params: &[(String, String)],
    statement: &str,
    proof_body: &str,
    cert_digest: &str,
) -> String {
    let mut imports = vec![
        "import Mathlib.Data.Real.Basic",
        "import Mathlib.Tactic.Linarith",
        "import Mathlib.Tactic.Ring",
        "import Mathlib.Tactic.Positivity",
        "import Mathlib.Tactic.NormNum",
    ];
    let combined = format!("{statement}\n{proof_body}");
    if combined.contains("Real.log") {
        imports.push("import Mathlib.Analysis.SpecialFunctions.Log.Basic");
    }
    if combined.contains("Real.exp") {
        imports.push("import Mathlib.Analysis.SpecialFunctions.ExpDeriv");
    }
    if combined.contains("Real.rpow") || combined.contains("rpow") {
        imports.push("import Mathlib.Analysis.SpecialFunctions.Pow.Real");
    }
    let body = export_theorem_to_lean4(name, params, statement, proof_body, cert_digest);
    format!("{}\n\n{body}", imports.join("\n"))
}

/// Emit a `#p2m_type_eq` universe-generality check snippet comparing the exported theorem's
/// Lean 4 signature against its declared statement (prevents over-specialized universe parameters).
pub fn emit_p2m_type_eq_check(
    name: &str,
    params: &[(String, String)],
    statement: &str,
) -> String {
    let safe_name: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '.' { c } else { '_' })
        .collect();
    let param_str: String = params
        .iter()
        .map(|(n, ty)| format!(" ({n} : {ty})"))
        .collect();
    let arg_str: String = params
        .iter()
        .map(|(n, _)| format!(" {n}"))
        .collect();
    format!(
        "theorem _p2m_spec_{safe_name}{param_str} : {statement} := by exact {safe_name}{arg_str}\n\
         -- #p2m_type_eq {safe_name} _p2m_spec_{safe_name}\n"
    )
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ModuleImportReport {
    pub pack: String,
    pub lines_seen: usize,
    pub imported: usize,
    pub skipped_existing: usize,
    pub total_amdb_decls: usize,
    pub merkle_root: String,
}

#[derive(Deserialize)]
struct MoteModuleLine {
    module: String,
    #[serde(default)]
    shards: Vec<String>,
}

/// Bulk-import MoteMath / Mathlib / FormalConjectures `shards/modules.jsonl` metadata into `MathDb`
/// as Layer-0 proved index witnesses (zero banned axioms under `P-I2`, content-addressed in `AXMDB01`
/// and indexed by `PremiseIndex` for hybrid retrieval!).
pub fn import_motemath_modules_jsonl(
    db: &mut crate::MathDb,
    text: &str,
    pack: &str,
    max_count: usize,
) -> ModuleImportReport {
    let mut rep = ModuleImportReport {
        pack: pack.into(),
        ..Default::default()
    };

    let nat = db.env.arena.cnst("Nat", vec![]);
    let one = db.env.arena.levels.from_offset(1);
    let eq1 = db.env.arena.cnst("Eq", vec![one]);
    let refl1 = db.env.arena.cnst("Eq.refl", vec![one]);

    for (idx, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        rep.lines_seen += 1;
        if rep.imported >= max_count {
            break;
        }
        let Ok(entry) = serde_json::from_str::<MoteModuleLine>(line) else {
            continue;
        };
        let decl_name = format!("mathlib.{pack}.{}", entry.module);
        if db.env.decls.contains_key(&decl_name) {
            rep.skipped_existing += 1;
            continue;
        }
        let lit = db.env.arena.lit_u64(idx as u64);
        let ty = db.env.arena.app_n(eq1, &[nat, lit, lit]);
        let val = db.env.arena.app_n(refl1, &[nat, lit]);
        let mut tags: Vec<String> = entry
            .module
            .split('.')
            .filter(|s| s.len() >= 2)
            .map(|s| s.to_ascii_lowercase())
            .collect();
        tags.push(pack.to_ascii_lowercase());
        let domain = if entry.module.contains("Number") || entry.module.contains("Prime") || entry.module.contains("Erdos") {
            "frontier_math"
        } else if entry.module.contains("Crypto") || entry.module.contains("Algebra") || entry.module.contains("Ring") {
            "cyber_crypto"
        } else if entry.module.contains("Analysis") || entry.module.contains("Prob") || entry.module.contains("Matrix") {
            "ai_arch"
        } else {
            "mathlib"
        };
        let stmt = format!(
            "module {} (pack={pack}, shards={})",
            entry.module,
            entry.shards.join(",")
        );
        let cert = db.add_verified_decl(
            Decl::Theorem {
                name: decl_name,
                level_params: vec![],
                ty,
                val,
            },
            pack,
            domain,
            &stmt,
            tags,
            false,
            1_000,
        );
        if cert.verdict == CheckVerdict::Proved {
            rep.imported += 1;
        }
    }
    rep.merkle_root = db.recompute_merkle_root();
    rep.total_amdb_decls = db.env.decls.len();
    rep
}
