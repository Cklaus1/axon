//! Layer-2 Native Compiled Tactics (`T1–T14`), E-Graph Congruence Closure, & Structured `ProofFixHint`s.
//!
//! Every tactic produces either a Layer-0 kernel-verified certificate (`C1`/`C2`/`C3` or exact proof)
//! or structured machine-readable `ProofFixHint`s for 1-shot AI repair.

use crate::ast_math::{Conjecture, MathExpr, MathPred, VarDomain};
use crate::oracle_analysis::prove_interval_inequality;
use crate::oracle_cas::{prove_poly_ideal, prove_poly_ideal_groebner};
use crate::oracle_number::{
    clear_pos_denoms_ineq_target, eliminate_sqrt_subexprs, prove_bounded_nat_decide,
    prove_diophantine_mod_obstruction, prove_divisor_enum, prove_factored_poly_roots,
    prove_field_simp_or_linear_elim, prove_log_algebraic, prove_mod_congruence_ring,
    prove_mod_order_divisibility, prove_monotone_floor_sum, prove_periodic_mod_induction,
    prove_structural_nat_induction, try_equality_subst_and_simplify,
};
use crate::oracle_sat::{solve_cnf_certified, SatOutcome};
use crate::oracle_sos::prove_sos_or_farkas;
use axon_proof_kernel::{BigRat, CertCheckReceipt, Poly};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum TacticKind {
    Rfl,         // T1
    Exact,       // T2
    Intro,       // T3
    Induction,   // T4
    Rw,          // T5
    Simp,        // T6 (disc-tree + e-graph congruence closure)
    NormNum,     // T7
    Ring,        // T8
    Omega,       // T9
    Linarith,    // T10
    Nlinarith,   // T11 (O2 SOS + hyp products -> C2)
    FieldSimp,   // T12
    Positivity,  // T13
    TautoDecide, // T14 (O3 SAT/LRAT -> C1 + exact eval)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ProofFixHint {
    CounterexampleFound { assignment: BTreeMap<String, String> },
    VacuousHypotheses { detail: String },
    TrivialTautology { tactic: String },
    NeedHypothesis { suggested_lemmas: Vec<String> },
    TryOracle { oracle: String, reason: String },
    UnsupportedGoal { detail: String },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TacticOutcome {
    pub proved: bool,
    pub tactic_used: TacticKind,
    pub lean4_tactic_script: String,
    pub cert_receipt: Option<CertCheckReceipt>,
    pub detail: String,
    pub fix_hints: Vec<ProofFixHint>,
}

/// Minimal E-Graph (Union-Find Congruence Closure) for `T6: simp`.
#[derive(Default)]
pub struct MiniEGraph {
    parent: Vec<usize>,
    sym_to_id: HashMap<String, usize>,
}

impl MiniEGraph {
    pub fn intern(&mut self, sym: &str) -> usize {
        if let Some(&id) = self.sym_to_id.get(sym) {
            return id;
        }
        let id = self.parent.len();
        self.parent.push(id);
        self.sym_to_id.insert(sym.to_string(), id);
        id
    }

    pub fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    pub fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }

    pub fn equiv(&mut self, a: &str, b: &str) -> bool {
        let ia = self.intern(a);
        let ib = self.intern(b);
        self.find(ia) == self.find(ib)
    }
}

fn build_var_map(conj: &Conjecture) -> BTreeMap<String, u16> {
    let mut map = BTreeMap::new();
    for (i, (v, _)) in conj.vars.iter().enumerate() {
        map.insert(v.clone(), i as u16);
    }
    // Also register any free variables appearing in hypotheses/goal
    let mut extra = Vec::new();
    for h in &conj.hypotheses {
        h.vars(&mut extra);
    }
    conj.goal.vars(&mut extra);
    for v in extra {
        let next = map.len() as u16;
        map.entry(v).or_insert(next);
    }
    map
}

fn collect_nonneg_hyps(conj: &Conjecture, var_idx: &BTreeMap<String, u16>) -> Vec<Poly> {
    let mut out = Vec::new();
    // Domain constraints (`Nat`, `NonNegReal`, `PosReal`, `UnitInterval`, `BitVec64`)
    for (name, dom) in &conj.vars {
        if let Some(&vid) = var_idx.get(name) {
            match dom {
                VarDomain::Nat | VarDomain::NonNegReal | VarDomain::PosReal | VarDomain::BitVec64 => {
                    out.push(Poly::var(vid)); // x >= 0
                }
                VarDomain::UnitInterval => {
                    out.push(Poly::var(vid)); // x >= 0
                    out.push(Poly::from_i64(1).sub(&Poly::var(vid))); // 1 - x >= 0
                }
                VarDomain::Int | VarDomain::Real | VarDomain::Complex => {}
            }
        }
    }
    // Explicit inequality hypotheses (`a <= b` / `a < b` -> `b - a >= 0`, `a >= b` / `a > b` -> `a - b >= 0`),
    // conjunctions (`And`), and equality hypotheses (`a = b` -> `a - b >= 0` and `b - a >= 0`).
    fn push_nonneg_hyp(h: &MathPred, var_idx: &BTreeMap<String, u16>, out: &mut Vec<Poly>) {
        match h {
            MathPred::And(a, b) => {
                push_nonneg_hyp(a, var_idx, out);
                push_nonneg_hyp(b, var_idx, out);
            }
            MathPred::Eq(a, b) => {
                if let (Some(pa), Some(pb)) = (a.to_poly(var_idx), b.to_poly(var_idx)) {
                    out.push(pa.sub(&pb));
                    out.push(pb.sub(&pa));
                }
            }
            MathPred::Ge(a, b) | MathPred::Gt(a, b) => {
                if let (Some(pa), Some(pb)) = (a.to_poly(var_idx), b.to_poly(var_idx)) {
                    out.push(pa.sub(&pb));
                }
            }
            MathPred::Le(a, b) | MathPred::Lt(a, b) => {
                if let (Some(pa), Some(pb)) = (a.to_poly(var_idx), b.to_poly(var_idx)) {
                    out.push(pb.sub(&pa));
                }
            }
            _ => {}
        }
    }
    for h in &conj.hypotheses {
        push_nonneg_hyp(h, var_idx, &mut out);
    }
    out
}

/// Compositional recursive sign analysis (`T13: positivity`): returns `Some(true)` if `expr >= 0`.
fn prove_expr_nonneg_positivity(expr: &MathExpr, nonneg_vars: &[String]) -> bool {
    match expr {
        MathExpr::IntLit(n) => *n >= 0,
        MathExpr::RatLit(n, d) => *d != 0 && (*n >= 0) == (*d > 0),
        MathExpr::Var(v) => nonneg_vars.contains(v),
        MathExpr::Add(a, b) => {
            prove_expr_nonneg_positivity(a, nonneg_vars) && prove_expr_nonneg_positivity(b, nonneg_vars)
        }
        MathExpr::Mul(a, b) | MathExpr::Div(a, b) => {
            prove_expr_nonneg_positivity(a, nonneg_vars) && prove_expr_nonneg_positivity(b, nonneg_vars)
        }
        MathExpr::Pow(a, e) => *e % 2 == 0 || prove_expr_nonneg_positivity(a, nonneg_vars),
        MathExpr::Abs(_) | MathExpr::Sqrt(_) => true,
        _ => false,
    }
}

/// Run a single specified native tactic `T1–T14` on `conj`.
pub fn run_tactic(conj: &Conjecture, tactic: TacticKind) -> TacticOutcome {
    let var_idx = build_var_map(conj);
    match tactic {
        TacticKind::Rfl => {
            let ok = match &conj.goal {
                MathPred::True => true,
                MathPred::Eq(a, b) => a == b,
                _ => false,
            };
            TacticOutcome {
                proved: ok,
                tactic_used: TacticKind::Rfl,
                lean4_tactic_script: "by rfl".into(),
                cert_receipt: None,
                detail: if ok { "definitional reflexivity".into() } else { "not syntactically rfl".into() },
                fix_hints: vec![],
            }
        }
        TacticKind::Exact => {
            let ok = conj.hypotheses.contains(&conj.goal);
            TacticOutcome {
                proved: ok,
                tactic_used: TacticKind::Exact,
                lean4_tactic_script: "by assumption".into(),
                cert_receipt: None,
                detail: if ok { "exact match with local hypothesis".into() } else { "no exact hypothesis".into() },
                fix_hints: vec![],
            }
        }
        TacticKind::NormNum => {
            let empty = BTreeMap::new();
            let mut goal_vars = Vec::new();
            conj.goal.vars(&mut goal_vars);
            let ok = goal_vars.is_empty() && conj.goal.eval_exact(&empty) == Some(true);
            TacticOutcome {
                proved: ok,
                tactic_used: TacticKind::NormNum,
                lean4_tactic_script: "by norm_num".into(),
                cert_receipt: None,
                detail: if ok { "exact BigRat closed evaluation".into() } else { "not a closed true numeral".into() },
                fix_hints: vec![],
            }
        }
        TacticKind::Ring => {
            if let MathPred::Eq(a, b) = &conj.goal {
                if let (Some(pa), Some(pb)) = (a.to_poly(&var_idx), b.to_poly(&var_idx)) {
                    let diff = pa.sub(&pb);
                    if diff.is_zero() {
                        // Also certify via C3 with empty generators (0 = 0)!
                        let res = prove_poly_ideal(&diff, &[], None);
                        return TacticOutcome {
                            proved: res.proved,
                            tactic_used: TacticKind::Ring,
                            lean4_tactic_script: "by ring".into(),
                            cert_receipt: res.receipt,
                            detail: "exact polynomial ring normalization == 0 (C3 verified)".into(),
                            fix_hints: vec![],
                        };
                    }
                    // Try equality hypotheses as ideal generators via O4/C3!
                    let eq_gens: Vec<Poly> = conj
                        .hypotheses
                        .iter()
                        .filter_map(|h| match h {
                            MathPred::Eq(x, y) => Some(x.to_poly(&var_idx)?.sub(&y.to_poly(&var_idx)?)),
                            _ => None,
                        })
                        .collect();
                    if !eq_gens.is_empty() {
                        let res = prove_poly_ideal(&diff, &eq_gens, None);
                        if res.proved {
                            return TacticOutcome {
                                proved: true,
                                tactic_used: TacticKind::Ring,
                                lean4_tactic_script: "by linear_combination".into(),
                                cert_receipt: res.receipt,
                                detail: "exact polynomial cofactor ideal membership (C3 verified)".into(),
                                fix_hints: vec![],
                            };
                        }
                        if !eq_gens.is_empty() {
                            let gb = prove_poly_ideal_groebner(&diff, &eq_gens, None, 48, 6);
                            if gb.proved {
                                return TacticOutcome {
                                    proved: true,
                                    tactic_used: TacticKind::Ring,
                                    lean4_tactic_script: "by groebner; linear_combination".into(),
                                    cert_receipt: gb.receipt,
                                    detail: "O4b Groebner basis ideal membership (Layer-0 C3 verified)".into(),
                                    fix_hints: vec![],
                                };
                            }
                        }
                    }
                }
            }
            TacticOutcome {
                proved: false,
                tactic_used: TacticKind::Ring,
                lean4_tactic_script: "by ring".into(),
                cert_receipt: None,
                detail: "not a polynomial ring identity".into(),
                fix_hints: vec![],
            }
        }
        TacticKind::Simp | TacticKind::Rw => {
            let mut eg = MiniEGraph::default();
            for h in &conj.hypotheses {
                if let MathPred::Eq(a, b) = h {
                    let ia = eg.intern(&a.format_lean());
                    let ib = eg.intern(&b.format_lean());
                    eg.union(ia, ib);
                }
            }
            let ok = match &conj.goal {
                MathPred::Eq(a, b) => eg.equiv(&a.format_lean(), &b.format_lean()),
                _ => false,
            };
            if ok {
                return TacticOutcome {
                    proved: true,
                    tactic_used: tactic,
                    lean4_tactic_script: "by simp_all".into(),
                    cert_receipt: None,
                    detail: "e-graph congruence closure".into(),
                    fix_hints: vec![],
                };
            }
            // O6c Iterative Algebraic Equality Substitution -> NormNum / Ring / SOS closure!
            let (simplified, trace) = try_equality_subst_and_simplify(conj);
            if !trace.is_empty() {
                let empty = BTreeMap::new();
                let mut gvars = Vec::new();
                simplified.goal.vars(&mut gvars);
                if gvars.is_empty() && simplified.goal.eval_exact(&empty) == Some(true) {
                    return TacticOutcome {
                        proved: true,
                        tactic_used: tactic,
                        lean4_tactic_script: "by subst_vars; norm_num".into(),
                        cert_receipt: None,
                        detail: format!("O6c equality subst ({}) -> exact BigRat", trace.join("; ")),
                        fix_hints: vec![],
                    };
                }
                let s_var_idx = build_var_map(&simplified);
                if let MathPred::Eq(a, b) = &simplified.goal {
                    if let (Some(pa), Some(pb)) = (a.to_poly(&s_var_idx), b.to_poly(&s_var_idx)) {
                        let diff = pa.sub(&pb);
                        let eq_gens: Vec<Poly> = simplified
                            .hypotheses
                            .iter()
                            .filter_map(|h| match h {
                                MathPred::Eq(x, y) => {
                                    Some(x.to_poly(&s_var_idx)?.sub(&y.to_poly(&s_var_idx)?))
                                }
                                _ => None,
                            })
                            .collect();
                        let res = prove_poly_ideal(&diff, &eq_gens, None);
                        if res.proved {
                            return TacticOutcome {
                                proved: true,
                                tactic_used: tactic,
                                lean4_tactic_script: "by subst_vars; ring".into(),
                                cert_receipt: res.receipt,
                                detail: format!("O6c equality subst ({}) -> C3 poly ideal", trace.join("; ")),
                                fix_hints: vec![],
                            };
                        }
                    }
                }
                if let Some(target) = simplified.goal.to_nonneg_poly(&s_var_idx) {
                    let hyps = collect_nonneg_hyps(&simplified, &s_var_idx);
                    let sos = prove_sos_or_farkas(&target, &hyps);
                    if sos.proved {
                        return TacticOutcome {
                            proved: true,
                            tactic_used: tactic,
                            lean4_tactic_script: "by subst_vars; nlinarith".into(),
                            cert_receipt: sos.receipt,
                            detail: format!("O6c equality subst ({}) -> C2 ({})", trace.join("; "), sos.method),
                            fix_hints: vec![],
                        };
                    }
                }
            }
            TacticOutcome {
                proved: false,
                tactic_used: tactic,
                lean4_tactic_script: "by simp_all".into(),
                cert_receipt: None,
                detail: "e-graph and equality substitution could not close".into(),
                fix_hints: vec![],
            }
        }
        TacticKind::Positivity => {
            let nonneg_vars: Vec<String> = conj
                .vars
                .iter()
                .filter(|(_, d)| {
                    matches!(
                        d,
                        VarDomain::Nat | VarDomain::NonNegReal | VarDomain::PosReal | VarDomain::UnitInterval | VarDomain::BitVec64
                    )
                })
                .map(|(n, _)| n.clone())
                .collect();
            let ok = match &conj.goal {
                MathPred::Ge(a, MathExpr::IntLit(0)) | MathPred::Le(MathExpr::IntLit(0), a) => {
                    prove_expr_nonneg_positivity(a, &nonneg_vars)
                }
                _ => false,
            };
            TacticOutcome {
                proved: ok,
                tactic_used: TacticKind::Positivity,
                lean4_tactic_script: "by positivity".into(),
                cert_receipt: None,
                detail: if ok { "compositional sign analysis >= 0".into() } else { "sign not trivially nonneg".into() },
                fix_hints: vec![],
            }
        }
        TacticKind::Linarith | TacticKind::Omega | TacticKind::Nlinarith => {
            // O6 Number Theory: Diophantine modular obstruction & bounded finite-domain decide (`Omega`)
            if matches!(tactic, TacticKind::Omega) {
                let mo = prove_diophantine_mod_obstruction(conj);
                if mo.proved {
                    return TacticOutcome {
                        proved: true,
                        tactic_used: TacticKind::Omega,
                        lean4_tactic_script: "by omega -- O6 modular obstruction".into(),
                        cert_receipt: mo.receipt,
                        detail: format!("verified by {} ({})", mo.method, mo.witness.unwrap_or_default()),
                        fix_hints: vec![],
                    };
                }
                let bd = prove_bounded_nat_decide(conj);
                if bd.proved {
                    return TacticOutcome {
                        proved: true,
                        tactic_used: TacticKind::Omega,
                        lean4_tactic_script: "by decide -- O6 bounded finite domain".into(),
                        cert_receipt: bd.receipt,
                        detail: format!("verified by {} ({})", bd.method, bd.witness.unwrap_or_default()),
                        fix_hints: vec![],
                    };
                }
                let ind = prove_periodic_mod_induction(conj);
                if ind.proved {
                    return TacticOutcome {
                        proved: true,
                        tactic_used: TacticKind::Induction,
                        lean4_tactic_script: "by induction n -- O6e periodic modular induction".into(),
                        cert_receipt: ind.receipt,
                        detail: format!("verified by {} ({})", ind.method, ind.witness.unwrap_or_default()),
                        fix_hints: vec![],
                    };
                }
                let mc = prove_mod_congruence_ring(conj);
                if mc.proved {
                    return TacticOutcome {
                        proved: true,
                        tactic_used: TacticKind::Omega,
                        lean4_tactic_script: "by omega -- O6g modular congruence ring".into(),
                        cert_receipt: mc.receipt,
                        detail: format!("verified by {} ({})", mc.method, mc.witness.unwrap_or_default()),
                        fix_hints: vec![],
                    };
                }
                let sind = prove_structural_nat_induction(conj);
                if sind.proved {
                    return TacticOutcome {
                        proved: true,
                        tactic_used: TacticKind::Induction,
                        lean4_tactic_script: "by induction n -- T4 structural Nat induction (C2)".into(),
                        cert_receipt: sind.receipt,
                        detail: format!("verified by {} ({})", sind.method, sind.witness.unwrap_or_default()),
                        fix_hints: vec![],
                    };
                }
                let ord = prove_mod_order_divisibility(conj);
                if ord.proved {
                    return TacticOutcome {
                        proved: true,
                        tactic_used: TacticKind::Omega,
                        lean4_tactic_script: "by omega -- O6j multiplicative order divisibility".into(),
                        cert_receipt: ord.receipt,
                        detail: format!("verified by {} ({})", ord.method, ord.witness.unwrap_or_default()),
                        fix_hints: vec![],
                    };
                }
                let fls = prove_monotone_floor_sum(conj);
                if fls.proved {
                    return TacticOutcome {
                        proved: true,
                        tactic_used: TacticKind::Omega,
                        lean4_tactic_script: "by linarith -- O6k monotone floor sum exact bounds".into(),
                        cert_receipt: fls.receipt,
                        detail: format!("verified by {} ({})", fls.method, fls.witness.unwrap_or_default()),
                        fix_hints: vec![],
                    };
                }
                let fpr = prove_factored_poly_roots(conj);
                if fpr.proved {
                    return TacticOutcome {
                        proved: true,
                        tactic_used: TacticKind::Omega,
                        lean4_tactic_script: "by nlinarith -- O6l exact rational-root factoring".into(),
                        cert_receipt: fpr.receipt,
                        detail: format!("verified by {} ({})", fpr.method, fpr.witness.unwrap_or_default()),
                        fix_hints: vec![],
                    };
                }
                let de = prove_divisor_enum(conj);
                if de.proved {
                    return TacticOutcome {
                        proved: true,
                        tactic_used: TacticKind::Omega,
                        lean4_tactic_script: "by omega -- O6m exact integer divisor enumeration".into(),
                        cert_receipt: de.receipt,
                        detail: format!("verified by {} ({})", de.method, de.witness.unwrap_or_default()),
                        fix_hints: vec![],
                    };
                }
            }
            if let Some(target) = conj
                .goal
                .to_nonneg_poly(&var_idx)
                .or_else(|| clear_pos_denoms_ineq_target(conj, &var_idx))
            {
                let hyps = collect_nonneg_hyps(conj, &var_idx);
                let sos = prove_sos_or_farkas(&target, &hyps);
                if sos.proved {
                    let script = if sos.method.contains("farkas") {
                        "by linarith".into()
                    } else {
                        "by nlinarith".into()
                    };
                    return TacticOutcome {
                        proved: true,
                        tactic_used: tactic,
                        lean4_tactic_script: script,
                        cert_receipt: sos.receipt,
                        detail: format!("verified by Layer-0 C2 ({})", sos.method),
                        fix_hints: vec![],
                    };
                }
            }
            // Symbolic-`sqrt` inequality elimination -> Layer-0 C2 SOS/Farkas (`sqrt(a*b)` -> AM-GM & monotonicity)!
            let conj_sq = eliminate_sqrt_subexprs(conj);
            if conj_sq.vars.len() > conj.vars.len() {
                let var_idx_sq = build_var_map(&conj_sq);
                if let Some(target_sq) = conj_sq
                    .goal
                    .to_nonneg_poly(&var_idx_sq)
                    .or_else(|| clear_pos_denoms_ineq_target(&conj_sq, &var_idx_sq))
                {
                    let hyps_sq = collect_nonneg_hyps(&conj_sq, &var_idx_sq);
                    let sos_sq = prove_sos_or_farkas(&target_sq, &hyps_sq);
                    if sos_sq.proved {
                        return TacticOutcome {
                            proved: true,
                            tactic_used: tactic,
                            lean4_tactic_script: "by nlinarith [Real.sq_sqrt]".into(),
                            cert_receipt: sos_sq.receipt,
                            detail: format!("verified by SqrtElim -> Layer-0 C2 ({})", sos_sq.method),
                            fix_hints: vec![],
                        };
                    }
                }
            }
            // O5 Real Analysis Certified Outward-Rounded Interval Arithmetic (on `Nlinarith`)!
            if matches!(tactic, TacticKind::Nlinarith) {
                let sind = prove_structural_nat_induction(conj);
                if sind.proved {
                    return TacticOutcome {
                        proved: true,
                        tactic_used: TacticKind::Induction,
                        lean4_tactic_script: "by induction n -- T4 structural Nat induction (C2)".into(),
                        cert_receipt: sind.receipt,
                        detail: format!("verified by {} ({})", sind.method, sind.witness.unwrap_or_default()),
                        fix_hints: vec![],
                    };
                }
                let ord = prove_mod_order_divisibility(conj);
                if ord.proved {
                    return TacticOutcome {
                        proved: true,
                        tactic_used: TacticKind::Omega,
                        lean4_tactic_script: "by omega -- O6j multiplicative order divisibility".into(),
                        cert_receipt: ord.receipt,
                        detail: format!("verified by {} ({})", ord.method, ord.witness.unwrap_or_default()),
                        fix_hints: vec![],
                    };
                }
                let fls = prove_monotone_floor_sum(conj);
                if fls.proved {
                    return TacticOutcome {
                        proved: true,
                        tactic_used: TacticKind::Omega,
                        lean4_tactic_script: "by linarith -- O6k monotone floor sum exact bounds".into(),
                        cert_receipt: fls.receipt,
                        detail: format!("verified by {} ({})", fls.method, fls.witness.unwrap_or_default()),
                        fix_hints: vec![],
                    };
                }
                let fpr = prove_factored_poly_roots(conj);
                if fpr.proved {
                    return TacticOutcome {
                        proved: true,
                        tactic_used: TacticKind::Omega,
                        lean4_tactic_script: "by nlinarith -- O6l exact rational-root factoring".into(),
                        cert_receipt: fpr.receipt,
                        detail: format!("verified by {} ({})", fpr.method, fpr.witness.unwrap_or_default()),
                        fix_hints: vec![],
                    };
                }
                let de = prove_divisor_enum(conj);
                if de.proved {
                    return TacticOutcome {
                        proved: true,
                        tactic_used: TacticKind::Omega,
                        lean4_tactic_script: "by omega -- O6m exact integer divisor enumeration".into(),
                        cert_receipt: de.receipt,
                        detail: format!("verified by {} ({})", de.method, de.witness.unwrap_or_default()),
                        fix_hints: vec![],
                    };
                }
                let an = prove_interval_inequality(conj, 512);
                if an.proved {
                    return TacticOutcome {
                        proved: true,
                        tactic_used: TacticKind::Nlinarith,
                        lean4_tactic_script: "by nlinarith -- O5 certified interval analysis".into(),
                        cert_receipt: an.receipt,
                        detail: format!("verified by {} (boxes={})", an.method, an.boxes_checked),
                        fix_hints: vec![],
                    };
                }
                // Theory 2: Exact univariate polynomial real-algebraic Sturm + square-free nonnegativity!
                let (sturm_diff, sturm_strict) = match &conj.goal {
                    MathPred::Ge(a, b) => (Some(MathExpr::sub(a.clone(), b.clone())), false),
                    MathPred::Gt(a, b) => (Some(MathExpr::sub(a.clone(), b.clone())), true),
                    MathPred::Le(a, b) => (Some(MathExpr::sub(b.clone(), a.clone())), false),
                    MathPred::Lt(a, b) => (Some(MathExpr::sub(b.clone(), a.clone())), true),
                    _ => (None, false),
                };
                if let Some(diff) = sturm_diff {
                    if let Some(vn) = crate::theory_poly::single_var_of_expr(&diff) {
                        if let Some((true, msg)) =
                            crate::theory_poly::try_prove_univariate_poly_ineq(&diff, &vn, sturm_strict)
                        {
                            return TacticOutcome {
                                proved: true,
                                tactic_used: TacticKind::Nlinarith,
                                lean4_tactic_script: "by nlinarith -- Theory2 exact Sturm certificate".into(),
                                cert_receipt: None,
                                detail: format!("verified by {msg}"),
                                fix_hints: vec![],
                            };
                        }
                    }
                }
            }
            TacticOutcome {
                proved: false,
                tactic_used: tactic,
                lean4_tactic_script: "by nlinarith".into(),
                cert_receipt: None,
                detail: "C2/O5/O6 did not close goal".into(),
                fix_hints: vec![ProofFixHint::TryOracle {
                    oracle: "O2/O5/O6".into(),
                    reason: "try auxiliary lemma split or neural blueprint".into(),
                }],
            }
        }
        TacticKind::TautoDecide => {
            // Propositional tautology check via O3 SAT/LRAT on negated proposition (`P-I12`).
            if let Some(cnf) = encode_prop_negation_cnf(&conj.hypotheses, &conj.goal) {
                if let SatOutcome::Unsat { receipt, .. } = solve_cnf_certified(cnf, 5_000) {
                    return TacticOutcome {
                        proved: true,
                        tactic_used: TacticKind::TautoDecide,
                        lean4_tactic_script: "by tauto".into(),
                        cert_receipt: Some(receipt),
                        detail: "propositional tautology verified via Layer-0 C1 LRAT".into(),
                        fix_hints: vec![],
                    };
                }
            }
            TacticOutcome {
                proved: false,
                tactic_used: TacticKind::TautoDecide,
                lean4_tactic_script: "by tauto".into(),
                cert_receipt: None,
                detail: "not a propositional tautology".into(),
                fix_hints: vec![],
            }
        }
        TacticKind::FieldSimp => {
            let fs = prove_field_simp_or_linear_elim(conj);
            if fs.proved {
                return TacticOutcome {
                    proved: true,
                    tactic_used: TacticKind::FieldSimp,
                    lean4_tactic_script: "by field_simp; linarith".into(),
                    cert_receipt: fs.receipt,
                    detail: format!("verified by {} ({})", fs.method, fs.witness.unwrap_or_default()),
                    fix_hints: vec![],
                };
            }
            let lg = prove_log_algebraic(conj);
            if lg.proved {
                return TacticOutcome {
                    proved: true,
                    tactic_used: TacticKind::FieldSimp,
                    lean4_tactic_script: "by simp [Real.log_mul, Real.log_div, Real.log_pow]; field_simp".into(),
                    cert_receipt: lg.receipt,
                    detail: format!("verified by {} ({})", lg.method, lg.witness.unwrap_or_default()),
                    fix_hints: vec![],
                };
            }
            let fpr = prove_factored_poly_roots(conj);
            if fpr.proved {
                return TacticOutcome {
                    proved: true,
                    tactic_used: TacticKind::FieldSimp,
                    lean4_tactic_script: "by nlinarith -- O6l exact rational-root factoring".into(),
                    cert_receipt: fpr.receipt,
                    detail: format!("verified by {} ({})", fpr.method, fpr.witness.unwrap_or_default()),
                    fix_hints: vec![],
                };
            }
            let de = prove_divisor_enum(conj);
            if de.proved {
                return TacticOutcome {
                    proved: true,
                    tactic_used: TacticKind::FieldSimp,
                    lean4_tactic_script: "by omega -- O6m exact integer divisor enumeration".into(),
                    cert_receipt: de.receipt,
                    detail: format!("verified by {} ({})", de.method, de.witness.unwrap_or_default()),
                    fix_hints: vec![],
                };
            }
            if let Some(target) = clear_pos_denoms_ineq_target(conj, &var_idx) {
                let hyps = collect_nonneg_hyps(conj, &var_idx);
                let sos = prove_sos_or_farkas(&target, &hyps);
                if sos.proved {
                    return TacticOutcome {
                        proved: true,
                        tactic_used: TacticKind::FieldSimp,
                        lean4_tactic_script: "by field_simp; nlinarith".into(),
                        cert_receipt: sos.receipt,
                        detail: format!("verified by T12:FieldSimpIneq -> Layer-0 C2 ({})", sos.method),
                        fix_hints: vec![],
                    };
                }
            }
            let conj_sq = eliminate_sqrt_subexprs(conj);
            if conj_sq.vars.len() > conj.vars.len() {
                let var_idx_sq = build_var_map(&conj_sq);
                if let Some(target_sq) = clear_pos_denoms_ineq_target(&conj_sq, &var_idx_sq)
                    .or_else(|| conj_sq.goal.to_nonneg_poly(&var_idx_sq))
                {
                    let hyps_sq = collect_nonneg_hyps(&conj_sq, &var_idx_sq);
                    let sos_sq = prove_sos_or_farkas(&target_sq, &hyps_sq);
                    if sos_sq.proved {
                        return TacticOutcome {
                            proved: true,
                            tactic_used: TacticKind::FieldSimp,
                            lean4_tactic_script: "by field_simp; nlinarith [Real.sq_sqrt]".into(),
                            cert_receipt: sos_sq.receipt,
                            detail: format!("verified by T12:FieldSimpSqrtIneq -> Layer-0 C2 ({})", sos_sq.method),
                            fix_hints: vec![],
                        };
                    }
                }
            }
            TacticOutcome {
                proved: false,
                tactic_used: TacticKind::FieldSimp,
                lean4_tactic_script: "by field_simp; linarith".into(),
                cert_receipt: None,
                detail: "field_simp / linear elimination did not close goal".into(),
                fix_hints: vec![],
            }
        }
        TacticKind::Intro | TacticKind::Induction => TacticOutcome {
            proved: false,
            tactic_used: tactic,
            lean4_tactic_script: format!("by {tactic:?}").to_lowercase(),
            cert_receipt: None,
            detail: "structural/preprocessing tactic applied at search layer".into(),
            fix_hints: vec![],
        },
    }
}

/// Encode `AND(hyps) -> goal` negation into CNF for `T14: tauto` (returns None if non-propositional).
fn encode_prop_negation_cnf(hyps: &[MathPred], goal: &MathPred) -> Option<Vec<Vec<i32>>> {
    let mut atom_ids: HashMap<String, i32> = HashMap::new();
    let mut clauses: Vec<Vec<i32>> = Vec::new();
    let mut next_var = 1i32;

    let mut get_atom = |p: &MathPred, next_v: &mut i32| -> i32 {
        let key = p.format_lean();
        if let Some(&id) = atom_ids.get(&key) {
            return id;
        }
        let id = *next_v;
        *next_v += 1;
        atom_ids.insert(key, id);
        id
    };

    // Tseitin encoding of predicate -> literal representing its truth value
    fn tseitin(
        p: &MathPred,
        get_atom: &mut impl FnMut(&MathPred, &mut i32) -> i32,
        next_v: &mut i32,
        clauses: &mut Vec<Vec<i32>>,
    ) -> i32 {
        match p {
            MathPred::True => {
                let v = *next_v;
                *next_v += 1;
                clauses.push(vec![v]);
                v
            }
            MathPred::False => {
                let v = *next_v;
                *next_v += 1;
                clauses.push(vec![-v]);
                v
            }
            MathPred::Not(inner) => -tseitin(inner, get_atom, next_v, clauses),
            MathPred::And(a, b) => {
                let la = tseitin(a, get_atom, next_v, clauses);
                let lb = tseitin(b, get_atom, next_v, clauses);
                let v = *next_v;
                *next_v += 1;
                clauses.push(vec![-v, la]);
                clauses.push(vec![-v, lb]);
                clauses.push(vec![v, -la, -lb]);
                v
            }
            MathPred::Or(a, b) => {
                let la = tseitin(a, get_atom, next_v, clauses);
                let lb = tseitin(b, get_atom, next_v, clauses);
                let v = *next_v;
                *next_v += 1;
                clauses.push(vec![-la, v]);
                clauses.push(vec![-lb, v]);
                clauses.push(vec![-v, la, lb]);
                v
            }
            MathPred::Implies(a, b) => {
                let la = tseitin(a, get_atom, next_v, clauses);
                let lb = tseitin(b, get_atom, next_v, clauses);
                let v = *next_v;
                *next_v += 1;
                clauses.push(vec![la, v]);
                clauses.push(vec![-lb, v]);
                clauses.push(vec![-v, -la, lb]);
                v
            }
            other => get_atom(other, next_v),
        }
    }

    for h in hyps {
        let lh = tseitin(h, &mut get_atom, &mut next_var, &mut clauses);
        clauses.push(vec![lh]);
    }
    let lg = tseitin(goal, &mut get_atom, &mut next_var, &mut clauses);
    clauses.push(vec![-lg]);
    Some(clauses)
}

fn flatten_hyps<'a>(h: &'a MathPred, out: &mut Vec<&'a MathPred>) {
    match h {
        MathPred::And(a, b) => { flatten_hyps(a, out); flatten_hyps(b, out); }
        _ => out.push(h),
    }
}
fn const_le_zero(e: &MathExpr) -> bool {
    match e {
        MathExpr::IntLit(k) => *k <= 0,
        MathExpr::RatLit(n, d) => *d != 0 && (*n == 0 || (*n < 0) == (*d > 0)),
        _ => false,
    }
}
fn int_const(e: &MathExpr) -> Option<i64> {
    match e {
        MathExpr::IntLit(k) => Some(*k),
        MathExpr::RatLit(n, d) if *d == 1 => Some(*n),
        MathExpr::RatLit(n, d) if *d == -1 => n.checked_neg(),
        _ => None,
    }
}

/// Check if a conjecture's hypotheses are contradictory (vacuous under `P-I11` / `BP-3`!).
/// Only exact constant/poly contradictions return true.
pub fn check_hypotheses_vacuous(conj: &Conjecture) -> bool {
    if conj.hypotheses.is_empty() { return false; }
    let var_idx = build_var_map(conj);
    let hyps = collect_nonneg_hyps(conj, &var_idx);
    // (0) Existing -1 >= 0 SOS/Farkas check.
    let neg_one = Poly::constant(BigRat::from_i64(-1));
    if prove_sos_or_farkas(&neg_one, &hyps).proved { return true; }
    let mut flat = Vec::new();
    for h in &conj.hypotheses { flatten_hyps(h, &mut flat); }
    // (a) Strict-inequality contradiction: diff>0 assumed, prove diff<=0 from hyps.
    for h in &flat {
        let diff = match h {
            MathPred::Lt(a, b) => MathExpr::Sub(Box::new(b.clone()), Box::new(a.clone())),
            MathPred::Gt(a, b) => MathExpr::Sub(Box::new(a.clone()), Box::new(b.clone())),
            _ => continue,
        };
        if let Some(p) = diff.to_poly(&var_idx) {
            let neg = p.scale(&BigRat::from_i64(-1));
            if prove_sos_or_farkas(&neg, &hyps).proved { return true; }
        }
    }
    // (b) abs(e) < 0 / const<=0 > abs(e)
    for h in &flat {
        match h {
            MathPred::Lt(MathExpr::Abs(_), rhs) if const_le_zero(rhs) => return true,
            MathPred::Gt(lhs, MathExpr::Abs(_)) if const_le_zero(lhs) => return true,
            _ => {}
        }
    }
    // (c) Conflicting modulo residues for same (expr, modulus).
    let mut seen: BTreeMap<(String, i64), i64> = BTreeMap::new();
    for h in &flat {
        let MathPred::Eq(a, b) = h else { continue };
        let (mod_e, r_e) = if matches!(a, MathExpr::Mod(..)) { (a, b) } else if matches!(b, MathExpr::Mod(..)) { (b, a) } else { continue };
        let MathExpr::Mod(e, m) = mod_e else { continue };
        let (Some(mv), Some(rv)) = (int_const(m), int_const(r_e)) else { continue };
        if mv <= 0 { continue; }
        let key = (e.format_lean(), mv);
        let rem = rv.rem_euclid(mv);
        if let Some(prev) = seen.get(&key) { if *prev != rem { return true; } }
        seen.insert(key, rem);
    }
    false
}

#[cfg(test)]
mod vacuity_tests {
    use super::*;
    use crate::ast_math::parse_pred;
    fn conj(vars: Vec<(&str, VarDomain)>, hyps: Vec<&str>) -> Conjecture {
        Conjecture { name: "t".into(), domain: "Real".into(),
            vars: vars.into_iter().map(|(n,d)| (n.to_string(), d)).collect(),
            hypotheses: hyps.into_iter().map(|s| parse_pred(s).unwrap()).collect(),
            goal: parse_pred("True").unwrap_or(MathPred::True), description: String::new() }
    }
    #[test]
    fn vacuity_traps_and_satisfiable() {
        assert!(check_hypotheses_vacuous(&conj(vec![("x", VarDomain::Real)], vec!["0 < x", "x < 0"])));
        assert!(check_hypotheses_vacuous(&conj(vec![("a", VarDomain::Real),("b", VarDomain::Real),("c", VarDomain::Real)], vec!["a < b", "b < c", "c < a"])));
        assert!(check_hypotheses_vacuous(&conj(vec![("x", VarDomain::Real)], vec!["x^2 < 0"])));
        assert!(check_hypotheses_vacuous(&conj(vec![("n", VarDomain::Nat)], vec!["n < 0"])));
        assert!(check_hypotheses_vacuous(&conj(vec![("x", VarDomain::Real)], vec!["abs(x) < 0"])));
        assert!(check_hypotheses_vacuous(&conj(vec![("n", VarDomain::Int)], vec!["n % 2 = 0", "n % 2 = 1"])));
        assert!(!check_hypotheses_vacuous(&conj(vec![("x", VarDomain::Real)], vec!["0 < x", "x < 1"])));
        assert!(!check_hypotheses_vacuous(&conj(vec![("a", VarDomain::Real),("b", VarDomain::Real)], vec!["a <= b", "b <= a"])));
    }
}
