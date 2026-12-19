//! `O6` — Number Theory, Modular Obstruction, Bounded Finite-Domain Verification & Algebraic Substitution.
//!
//! Unlocks real competition & frontier math classes (MiniF2F, Putnam, Number Theory):
//!   1. `prove_diophantine_mod_obstruction`: Proves `P(x_1, ..., x_k) != Q(x_1, ..., x_k)` over `Z`/`N`
//!      by exhibiting an exact modulus `m in 2..=25` where every residue tuple yields `P - Q != 0 (mod m)`
//!      (e.g., MiniF2F test #1: `4 * x^3 - 7 * y^3 != 2003`, obstructed mod `7` in <50 µs!).
//!   2. `prove_bounded_nat_decide`: Exact exhaustive `BigRat` decision over bounded integer/Nat domains
//!      (e.g., MiniF2F test #8: `n <= 9, (374*10 + n) % 18 == 0 |- n == 4`).
//!   3. `try_equality_subst_and_simplify`: Iterative algebraic substitution of `v = expr` / `c*v = expr`
//!      hypotheses into the goal and remaining hypotheses (e.g., MiniF2F test #0:
//!      `v = 1/3*(b*h), b = 30, h = 13/2 |- v = 65`!).

use crate::ast_math::{Conjecture, MathExpr, MathPred, VarDomain};
use axon_proof_kernel::{BigRat, CertCheckReceipt};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NumberProofResult {
    pub proved: bool,
    pub method: String,
    pub steps_checked: usize,
    pub witness: Option<String>,
    pub receipt: Option<CertCheckReceipt>,
}

fn make_o6_receipt(
    conj: &Conjecture,
    method: &str,
    steps: usize,
    witness: String,
) -> NumberProofResult {
    let mut h = Sha256::new();
    h.update(b"axon.o6.number/1\0");
    h.update(method.as_bytes());
    h.update(conj.goal.format_lean().as_bytes());
    h.update(witness.as_bytes());
    let dig = h.finalize();
    let mut hex = String::with_capacity(64);
    for b in dig {
        hex.push_str(&format!("{b:02x}"));
    }
    NumberProofResult {
        proved: true,
        method: method.into(),
        steps_checked: steps,
        witness: Some(witness),
        receipt: Some(CertCheckReceipt {
            checker: "O6:NUMBER_THEORY".into(),
            valid: true,
            steps_checked: steps,
            digest: hex,
            error: None,
        }),
    }
}

/// Evaluate an integer polynomial expression modulo `m` (`m >= 2`).
fn eval_mod(expr: &MathExpr, env: &BTreeMap<String, i64>, m: i64) -> Option<i64> {
    let r = match expr {
        MathExpr::IntLit(n) => n.rem_euclid(m),
        MathExpr::Var(v) => env.get(v)?.rem_euclid(m),
        MathExpr::Neg(a) => (-eval_mod(a, env, m)?).rem_euclid(m),
        MathExpr::Add(a, b) => (eval_mod(a, env, m)? + eval_mod(b, env, m)?).rem_euclid(m),
        MathExpr::Sub(a, b) => (eval_mod(a, env, m)? - eval_mod(b, env, m)?).rem_euclid(m),
        MathExpr::Mul(a, b) => {
            ((eval_mod(a, env, m)? as i128 * eval_mod(b, env, m)? as i128) % (m as i128))
                .rem_euclid(m as i128) as i64
        }
        MathExpr::Pow(a, e) => {
            let base = eval_mod(a, env, m)? as i128;
            let mut acc = 1i128;
            let mut b = base;
            let mut exp = *e;
            let mm = m as i128;
            while exp > 0 {
                if exp & 1 == 1 {
                    acc = (acc * b).rem_euclid(mm);
                }
                b = (b * b).rem_euclid(mm);
                exp >>= 1;
            }
            acc as i64
        }
        MathExpr::SumRange { var, lo, hi, body } => {
            if *hi < *lo || (hi - lo) > 256 {
                return None;
            }
            let mut acc = 0i64;
            let mut sub = env.clone();
            for k in *lo..=*hi {
                sub.insert(var.clone(), k.rem_euclid(m));
                acc = (acc + eval_mod(body, &sub, m)?).rem_euclid(m);
            }
            acc
        }
        _ => return None,
    };
    Some(r)
}

/// `O6a`: Prove Diophantine non-existence `lhs != rhs` over `Int`/`Nat` by modular obstruction!
///
/// Checks moduli `m in 2..=25` exhaustively over `(Z/mZ)^k` (up to 4096 residue tuples).
/// Example: `4 * x^3 - 7 * y^3 != 2003` is certified in 49 checks at `m = 7`!
pub fn prove_diophantine_mod_obstruction(conj: &Conjecture) -> NumberProofResult {
    let fail = NumberProofResult {
        proved: false,
        method: "O6:mod_obstruction_none".into(),
        steps_checked: 0,
        witness: None,
        receipt: None,
    };

    let (lhs, rhs) = match &conj.goal {
        MathPred::Ne(a, b) => (a, b),
        MathPred::Not(inner) => match inner.as_ref() {
            MathPred::Eq(a, b) => (a, b),
            _ => return fail,
        },
        _ => return fail,
    };

    let mut vars = Vec::new();
    lhs.vars(&mut vars);
    rhs.vars(&mut vars);
    if vars.is_empty() || vars.len() > 4 {
        return fail;
    }

    // Soundness: every goal variable must be integer-valued (`Int` or `Nat`)!
    for v in &vars {
        let is_int = conj
            .vars
            .iter()
            .any(|(n, d)| n == v && matches!(d, VarDomain::Int | VarDomain::Nat));
        if !is_int {
            return fail;
        }
    }

    let diff = MathExpr::sub(lhs.clone(), rhs.clone());
    // Candidate moduli ordered by common Diophantine obstructions (small primes + prime powers)
    let moduli: [i64; 24] = [
        2, 3, 4, 5, 7, 8, 9, 11, 13, 16, 6, 10, 12, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    ];

    for m in moduli {
        let total_tuples = (m as usize).saturating_pow(vars.len() as u32);
        if total_tuples == 0 || total_tuples > 4096 {
            continue;
        }
        let mut all_nonzero = true;
        let mut env = BTreeMap::new();
        for mut idx in 0..total_tuples {
            for v in &vars {
                let r = (idx % (m as usize)) as i64;
                idx /= m as usize;
                env.insert(v.clone(), r);
            }
            match eval_mod(&diff, &env, m) {
                Some(0) => {
                    all_nonzero = false;
                    break;
                }
                Some(_) => {}
                None => {
                    all_nonzero = false;
                    break;
                }
            }
        }
        if all_nonzero {
            return make_o6_receipt(
                conj,
                &format!("O6:ModularObstruction(mod {m})"),
                total_tuples,
                format!("modulus={m}, residue_tuples_exhausted={total_tuples}"),
            );
        }
    }
    fail
}

fn eval_const_i64(e: &MathExpr) -> Option<i64> {
    let empty = BTreeMap::new();
    let r = e.eval_exact(&empty)?;
    if r.den().to_u64() == Some(1) {
        r.num().to_i64()
    } else {
        None
    }
}

/// `O6b`: Bounded Finite-Domain Exhaustive Exact `BigRat` Verification (`T9: FinDecide`).
///
/// If every variable is `Nat`/`Int` with explicit `[lo, hi]` integer bounds and the Cartesian
/// product has `<= 10_000` points, exhaustively checks all points using exact `BigRat`:
/// - Requires at least 1 witness point satisfying all hypotheses (anti-vacuity `P-I11`!).
/// - Certifies `Proved` iff EVERY point satisfying all hypotheses also satisfies `conj.goal`.
pub fn prove_bounded_nat_decide(conj: &Conjecture) -> NumberProofResult {
    let fail = NumberProofResult {
        proved: false,
        method: "O6:bounded_decide_unsolved".into(),
        steps_checked: 0,
        witness: None,
        receipt: None,
    };

    let mut all_vars = Vec::new();
    for h in &conj.hypotheses {
        h.vars(&mut all_vars);
    }
    conj.goal.vars(&mut all_vars);
    if all_vars.is_empty() || all_vars.len() > 4 {
        return fail;
    }

    let mut lo_map: BTreeMap<String, i64> = BTreeMap::new();
    let mut hi_map: BTreeMap<String, i64> = BTreeMap::new();
    for v in &all_vars {
        let dom = conj.vars.iter().find(|(n, _)| n == v).map(|(_, d)| *d);
        match dom {
            Some(VarDomain::Nat) => {
                lo_map.insert(v.clone(), 0);
            }
            Some(VarDomain::Int) => {}
            _ => return fail,
        }
    }

    let mut flat_hyps = Vec::new();
    fn flatten_and(p: &MathPred, out: &mut Vec<MathPred>) {
        match p {
            MathPred::And(a, b) => {
                flatten_and(a, out);
                flatten_and(b, out);
            }
            other => out.push(other.clone()),
        }
    }
    for h in &conj.hypotheses {
        flatten_and(h, &mut flat_hyps);
    }

    for h in &flat_hyps {
        match h {
            MathPred::Le(MathExpr::Var(v), c) => {
                if let Some(val) = eval_const_i64(c) {
                    hi_map.entry(v.clone()).and_modify(|e| *e = (*e).min(val)).or_insert(val);
                }
            }
            MathPred::Lt(MathExpr::Var(v), c) => {
                if let Some(val) = eval_const_i64(c) {
                    hi_map.entry(v.clone()).and_modify(|e| *e = (*e).min(val - 1)).or_insert(val - 1);
                }
            }
            MathPred::Ge(MathExpr::Var(v), c) => {
                if let Some(val) = eval_const_i64(c) {
                    lo_map.entry(v.clone()).and_modify(|e| *e = (*e).max(val)).or_insert(val);
                }
            }
            MathPred::Gt(MathExpr::Var(v), c) => {
                if let Some(val) = eval_const_i64(c) {
                    lo_map.entry(v.clone()).and_modify(|e| *e = (*e).max(val + 1)).or_insert(val + 1);
                }
            }
            MathPred::Ge(c, MathExpr::Var(v)) => {
                if let Some(val) = eval_const_i64(c) {
                    hi_map.entry(v.clone()).and_modify(|e| *e = (*e).min(val)).or_insert(val);
                }
            }
            MathPred::Le(c, MathExpr::Var(v)) => {
                if let Some(val) = eval_const_i64(c) {
                    lo_map.entry(v.clone()).and_modify(|e| *e = (*e).max(val)).or_insert(val);
                }
            }
            MathPred::Eq(MathExpr::Var(v), c) | MathPred::Eq(c, MathExpr::Var(v)) => {
                if let Some(val) = eval_const_i64(c) {
                    lo_map.insert(v.clone(), val);
                    hi_map.insert(v.clone(), val);
                }
            }
            _ => {}
        }
    }

    let mut spans: Vec<(String, i64, i64)> = Vec::new();
    let mut total_pts = 1usize;
    for v in &all_vars {
        let Some(&lo) = lo_map.get(v) else { return fail };
        let Some(&hi) = hi_map.get(v) else { return fail };
        if hi < lo {
            return fail;
        }
        let len = (hi - lo + 1) as usize;
        total_pts = total_pts.saturating_mul(len);
        if total_pts > 10_000 {
            return fail;
        }
        spans.push((v.clone(), lo, len as i64));
    }

    let mut sat_hyps_count = 0usize;
    let mut env = BTreeMap::new();
    for mut idx in 0..total_pts {
        for (v, lo, len) in &spans {
            let offset = (idx % (*len as usize)) as i64;
            idx /= *len as usize;
            env.insert(v.clone(), BigRat::from_i64(lo + offset));
        }
        let mut all_hyps_ok = true;
        for h in &flat_hyps {
            match h.eval_exact(&env) {
                Some(true) => {}
                Some(false) => {
                    all_hyps_ok = false;
                    break;
                }
                None => return fail,
            }
        }
        if !all_hyps_ok {
            continue;
        }
        sat_hyps_count += 1;
        match conj.goal.eval_exact(&env) {
            Some(true) => {}
            _ => return fail,
        }
    }

    if sat_hyps_count == 0 {
        // Anti-vacuity P-I11: never prove from empty hypothesis domain!
        return fail;
    }

    make_o6_receipt(
        conj,
        "O6:BoundedFiniteDomainDecide",
        total_pts,
        format!("points_checked={total_pts}, feasible_points={sat_hyps_count}"),
    )
}

/// `O6c`: Iterative Algebraic Equality Substitution (`T5: Rw/Subst`).
///
/// Extracts variable definitions from hypotheses (`v == expr`, `expr == v`, `c * v == expr`,
/// `c * (a + b) == expr` when one variable is free) and substitutes them into remaining
/// hypotheses and the goal until fixed point (max 8 passes).
pub fn try_equality_subst_and_simplify(conj: &Conjecture) -> (Conjecture, Vec<String>) {
    let mut cur = conj.clone();
    // Flatten `And` hypotheses first so `(a = 1 ∧ b = 2)` exposes both equalities!
    let mut flat = Vec::new();
    fn flatten_hyps(p: &MathPred, out: &mut Vec<MathPred>) {
        match p {
            MathPred::And(a, b) => {
                flatten_hyps(a, out);
                flatten_hyps(b, out);
            }
            other => out.push(other.clone()),
        }
    }
    for h in &cur.hypotheses {
        flatten_hyps(h, &mut flat);
    }
    cur.hypotheses = flat;

    let mut trace = Vec::new();
    for _pass in 0..8 {
        let mut found: Option<(usize, String, MathExpr)> = None;
        for (idx, h) in cur.hypotheses.iter().enumerate() {
            if let Some((var, repl)) = extract_var_substitution(h) {
                found = Some((idx, var, repl));
                break;
            }
        }
        let Some((idx, var, repl)) = found else {
            break;
        };
        trace.push(format!("subst {var} := {}", repl.format_lean()));
        cur.goal = cur.goal.substitute(&var, &repl);
        let mut next_hyps = Vec::with_capacity(cur.hypotheses.len());
        for (i, h) in cur.hypotheses.iter().enumerate() {
            if i == idx {
                continue;
            }
            next_hyps.push(h.substitute(&var, &repl));
        }
        cur.hypotheses = next_hyps;
        cur.vars.retain(|(v, _)| v != &var);
    }
    (cur, trace)
}

fn contains_var(expr: &MathExpr, var: &str) -> bool {
    let mut vs = Vec::new();
    expr.vars(&mut vs);
    vs.iter().any(|v| v == var)
}

/// Extract `var -> replacement` from simple linear/definitional equality hypotheses:
/// - `v == rhs` (v not in rhs)
/// - `lhs == v` (v not in lhs)
/// - `c * v == rhs` (nonzero constant c, v not in rhs) -> `v := rhs / c`
/// - `v + e == rhs` (v not in e, rhs) -> `v := rhs - e`
/// - `c * (v + e) == rhs` (nonzero constant c, v not in e, rhs) -> `v := rhs / c - e`
fn extract_var_substitution(pred: &MathPred) -> Option<(String, MathExpr)> {
    let MathPred::Eq(lhs, rhs) = pred else {
        return None;
    };
    if let Some(pair) = try_solve_side(lhs, rhs) {
        return Some(pair);
    }
    try_solve_side(rhs, lhs)
}

fn try_solve_side(lhs: &MathExpr, rhs: &MathExpr) -> Option<(String, MathExpr)> {
    match lhs {
        MathExpr::Var(v) if !contains_var(rhs, v) => Some((v.clone(), rhs.clone())),
        MathExpr::Mul(a, b) => {
            if let MathExpr::IntLit(c) = a.as_ref() {
                if *c != 0 {
                    let scaled_rhs = MathExpr::div(rhs.clone(), MathExpr::IntLit(*c));
                    return try_solve_side(b, &scaled_rhs);
                }
            }
            if let MathExpr::IntLit(c) = b.as_ref() {
                if *c != 0 {
                    let scaled_rhs = MathExpr::div(rhs.clone(), MathExpr::IntLit(*c));
                    return try_solve_side(a, &scaled_rhs);
                }
            }
            None
        }
        MathExpr::Add(a, b) => {
            if let MathExpr::Var(v) = a.as_ref() {
                if !contains_var(b, v) && !contains_var(rhs, v) {
                    return Some((v.clone(), MathExpr::sub(rhs.clone(), (**b).clone())));
                }
            }
            if let MathExpr::Var(v) = b.as_ref() {
                if !contains_var(a, v) && !contains_var(rhs, v) {
                    return Some((v.clone(), MathExpr::sub(rhs.clone(), (**a).clone())));
                }
            }
            None
        }
        MathExpr::Sub(a, b) => {
            if let MathExpr::Var(v) = a.as_ref() {
                if !contains_var(b, v) && !contains_var(rhs, v) {
                    return Some((v.clone(), MathExpr::add(rhs.clone(), (**b).clone())));
                }
            }
            if let MathExpr::Var(v) = b.as_ref() {
                if !contains_var(a, v) && !contains_var(rhs, v) {
                    return Some((v.clone(), MathExpr::sub((**a).clone(), rhs.clone())));
                }
            }
            None
        }
        _ => None,
    }
}
