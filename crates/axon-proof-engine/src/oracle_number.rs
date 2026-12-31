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

use crate::ast_math::{gcd_i128, lcm_i128, Conjecture, MathExpr, MathPred, VarDomain};
use axon_proof_kernel::{BigRat, CertCheckReceipt, Monomial, Poly};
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

    let mut vars: Vec<String> = Vec::new();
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

/// Exact extended-Euclidean modular inverse of `a` modulo `m` in `[0, m)`; `None` if `gcd(a, m) != 1`.
fn mod_inv_i64(a: i64, m: i64) -> Option<i64> {
    if m <= 1 {
        return None;
    }
    let r = a.rem_euclid(m);
    if r == 0 {
        return None;
    }
    let (mut s, mut t, mut old_r, mut rem) = (0i128, 1i128, m as i128, r as i128);
    while rem != 0 {
        let q = old_r / rem;
        (old_r, rem) = (rem, old_r - q * rem);
        (s, t) = (t, s - q * t);
    }
    if old_r != 1 {
        return None;
    }
    Some(((s % m as i128 + m as i128) % m as i128) as i64)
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

    // Fixed-point exact modular linear elimination for `ZMod N` systems (`(v * c) % m == 1`, `v % m == r % m`)
    for _pass in 0..6 {
        let mut fixed_env: BTreeMap<String, BigRat> = BTreeMap::new();
        for v in &all_vars {
            if let (Some(&lo), Some(&hi)) = (lo_map.get(v), hi_map.get(v)) {
                if lo == hi {
                    fixed_env.insert(v.clone(), BigRat::from_i64(lo));
                }
            }
        }
        let mut changed = false;
        let eval_fixed_i64 = |e: &MathExpr, env: &BTreeMap<String, BigRat>| -> Option<i64> {
            let r = e.eval_exact(env)?;
            if r.den().to_u64() == Some(1) {
                r.num().to_i64()
            } else {
                None
            }
        };
        let pin_var = |v: &str, val: i64, lo_m: &mut BTreeMap<String, i64>, hi_m: &mut BTreeMap<String, i64>, ch: &mut bool| {
            let cur_lo = lo_m.get(v).copied().unwrap_or(i64::MIN);
            let cur_hi = hi_m.get(v).copied().unwrap_or(i64::MAX);
            if val >= cur_lo && val <= cur_hi && (cur_lo != val || cur_hi != val) {
                lo_m.insert(v.to_string(), val);
                hi_m.insert(v.to_string(), val);
                *ch = true;
            }
        };
        for h in &flat_hyps {
            // (a) Direct unit inverse: `(v * expr) % m == 1` or `(expr * v) % m == 1`
            let direct_mod_mul = match h {
                MathPred::Eq(MathExpr::Mod(prod, m_e), one_e)
                | MathPred::Eq(one_e, MathExpr::Mod(prod, m_e))
                    if eval_const_i64(one_e) == Some(1) =>
                {
                    eval_const_i64(m_e).and_then(|m| match prod.as_ref() {
                        MathExpr::Mul(a, b) => Some((a.as_ref(), b.as_ref(), m, false)),
                        _ => None,
                    })
                }
                // (b) Total prime-field inverse: `((inner % m == 0) && (v % m == 0)) || ((v * inner) % m == 1)`
                // Soundness: MUST validate that `lhs_or` is strictly `And(inner % m == 0, v % m == 0 | v == 0)`
                // for the EXACT same `inner`, `v`, and `m` so arbitrary `P || ((v * c) % m == 1)` never pins `v`!
                MathPred::Or(lhs_or, rhs_or) => match (lhs_or.as_ref(), rhs_or.as_ref()) {
                    (
                        MathPred::And(z1, z2),
                        MathPred::Eq(MathExpr::Mod(prod, m_e), one_e),
                    ) if eval_const_i64(one_e) == Some(1) => {
                        eval_const_i64(m_e).and_then(|m| match prod.as_ref() {
                            MathExpr::Mul(a, b) => {
                                let is_mod_zero = |p: &MathPred, target: &MathExpr| -> bool {
                                    match p {
                                        MathPred::Eq(MathExpr::Mod(x, mx), z)
                                        | MathPred::Eq(z, MathExpr::Mod(x, mx)) => {
                                            eval_const_i64(z) == Some(0)
                                                && eval_const_i64(mx) == Some(m)
                                                && x.as_ref() == target
                                        }
                                        MathPred::Eq(x, z) | MathPred::Eq(z, x) => {
                                            eval_const_i64(z) == Some(0) && x == target
                                        }
                                        _ => false,
                                    }
                                };
                                let lhs_matches = (is_mod_zero(z1, a) && is_mod_zero(z2, b))
                                    || (is_mod_zero(z1, b) && is_mod_zero(z2, a));
                                if lhs_matches {
                                    Some((a.as_ref(), b.as_ref(), m, true))
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        })
                    }
                    _ => None,
                },
                _ => None,
            };
            if let Some((f1, f2, m, allow_zero_branch)) = direct_mod_mul {
                if m >= 2 {
                    let pair = match (f1, f2) {
                        (MathExpr::Var(v), other) => Some((v.as_str(), other)),
                        (other, MathExpr::Var(v)) => Some((v.as_str(), other)),
                        _ => None,
                    };
                    if let Some((v, other)) = pair {
                        if lo_map.get(v).copied() == Some(0) && hi_map.get(v).copied() == Some(m - 1) {
                            if let Some(c) = eval_fixed_i64(other, &fixed_env) {
                                if allow_zero_branch && c.rem_euclid(m) == 0 {
                                    pin_var(v, 0, &mut lo_map, &mut hi_map, &mut changed);
                                } else if let Some(inv) = mod_inv_i64(c, m) {
                                    pin_var(v, inv, &mut lo_map, &mut hi_map, &mut changed);
                                }
                            }
                        }
                    }
                }
            }
            // (c) Direct residue equality: `(v % m) == (rhs % m)`
            if let MathPred::Eq(MathExpr::Mod(a, m1), MathExpr::Mod(b, m2)) = h {
                if let (Some(m), Some(mb)) = (eval_const_i64(m1), eval_const_i64(m2)) {
                    if m >= 2 && m == mb {
                        if let MathExpr::Var(v) = a.as_ref() {
                            if lo_map.get(v).copied() == Some(0) && hi_map.get(v).copied() == Some(m - 1) {
                                if let Some(rv) = eval_fixed_i64(b, &fixed_env) {
                                    pin_var(v, rv.rem_euclid(m), &mut lo_map, &mut hi_map, &mut changed);
                                }
                            }
                        } else if let MathExpr::Var(v) = b.as_ref() {
                            if lo_map.get(v).copied() == Some(0) && hi_map.get(v).copied() == Some(m - 1) {
                                if let Some(rv) = eval_fixed_i64(a, &fixed_env) {
                                    pin_var(v, rv.rem_euclid(m), &mut lo_map, &mut hi_map, &mut changed);
                                }
                            }
                        }
                    }
                }
            }
        }
        if !changed {
            break;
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
    let mut cur = normalize_large_common_base_powers(conj);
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
            let empty = BTreeMap::new();
            if b.eval_exact(&empty).is_some() {
                let shifted = MathExpr::sub(rhs.clone(), (**b).clone());
                if let Some(res) = try_solve_side(a, &shifted) {
                    return Some(res);
                }
            }
            if a.eval_exact(&empty).is_some() {
                let shifted = MathExpr::sub(rhs.clone(), (**a).clone());
                if let Some(res) = try_solve_side(b, &shifted) {
                    return Some(res);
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
        MathExpr::PowExpr(base, exp) => {
            // Exact constant-base integer power equation: `b ^ exp == c` (b >= 2, c == b^k) -> `exp == k`!
            let b = eval_const_i64(base)?;
            let c = eval_const_i64(rhs)?;
            if b >= 2 && c >= 1 {
                if let Some(k) = exact_int_log(c, b) {
                    return try_solve_side(exp, &MathExpr::IntLit(k));
                }
            }
            None
        }
        _ => None,
    }
}

fn exact_int_log(mut value: i64, base: i64) -> Option<i64> {
    if base < 2 || value < 1 {
        return None;
    }
    let mut k = 0i64;
    while value > 1 {
        if value % base != 0 {
            return None;
        }
        value /= base;
        k += 1;
        if k > 62 {
            return None;
        }
    }
    Some(k)
}

/// `O6e`: Certified Periodic Modular Induction on `Nat` (`T4: Induction`).
///
/// Proves universally quantified `n : Nat` modular identities such as `(4^(n + 1) + 20) % 12 == 0`
/// by computing exact Euler/Carmichael preperiod `P` and period `T` of every exponential base mod `m`
/// and verifying ALL `n in 0..=(P + T)` via exact integer `eval_exact_mod`.
/// Soundness: every term `b^(a*n + c) mod m` satisfies `f(n + T) == f(n)` for `n >= P` and
/// every polynomial occurrence of `n` satisfies `(n + m) == n (mod m)`, so checking `0..=(P + T)`
/// yields an exact strong-induction proof for all `n : Nat`!
pub fn prove_periodic_mod_induction(conj: &Conjecture) -> NumberProofResult {
    let fail = NumberProofResult {
        proved: false,
        method: "O6e:periodic_mod_induction_none".into(),
        steps_checked: 0,
        witness: None,
        receipt: None,
    };
    // Fast exact finite residue-class check for `Or`-chains of 1-variable polynomial mod equalities:
    // e.g. `a ^ 2 % 4 = 0 ∨ a ^ 2 % 4 = 1` or `a ^ 2 % 3 = 0 ∨ a ^ 2 % 3 = 1` over `Int`/`Nat` (`2 <= m <= 64`).
    if matches!(&conj.goal, MathPred::Or(_, _)) {
        fn flatten_or<'a>(p: &'a MathPred, out: &mut Vec<&'a MathPred>) {
            match p {
                MathPred::Or(a, b) => {
                    flatten_or(a, out);
                    flatten_or(b, out);
                }
                other => out.push(other),
            }
        }
        let mut disj = Vec::new();
        flatten_or(&conj.goal, &mut disj);
        let mut parsed_disj: Vec<(&MathExpr, i64, i64)> = Vec::new();
        let mut common_m: Option<i64> = None;
        let mut all_vars: Vec<String> = Vec::new();
        let mut ok_shape = !disj.is_empty();
        for d in &disj {
            let (e, m_e, r_e) = match d {
                MathPred::Eq(MathExpr::Mod(a, m), r) | MathPred::Eq(r, MathExpr::Mod(a, m)) => {
                    (a.as_ref(), m.as_ref(), r)
                }
                _ => {
                    ok_shape = false;
                    break;
                }
            };
            let (Some(mv), Some(rv)) = (eval_const_i64(m_e), eval_const_i64(r_e)) else {
                ok_shape = false;
                break;
            };
            if !(2..=64).contains(&mv) || !(0..mv).contains(&rv) {
                ok_shape = false;
                break;
            }
            if let Some(cm) = common_m {
                if cm != mv {
                    ok_shape = false;
                    break;
                }
            } else {
                common_m = Some(mv);
            }
            e.vars(&mut all_vars);
            parsed_disj.push((e, mv, rv));
        }
        all_vars.sort();
        all_vars.dedup();
        if ok_shape && all_vars.len() == 1 {
            if let Some(m) = common_m {
                let var = &all_vars[0];
                let is_int_or_nat = conj
                    .vars
                    .iter()
                    .any(|(n, dom)| n == var && matches!(dom, VarDomain::Int | VarDomain::Nat));
                // Verify each `e` is a pure polynomial in `var` (so `e(x + k*m) ≡ e(x) (mod m)` for ALL `x : Int/Nat`!)
                let mut vmap = BTreeMap::new();
                vmap.insert(var.clone(), 0u16);
                let all_poly = parsed_disj.iter().all(|(e, _, _)| {
                    e.to_poly(&vmap).map_or(false, |p| {
                        p.terms.values().all(|c| c.den().to_u64() == Some(1))
                    })
                });
                if is_int_or_nat && all_poly {
                    let mut all_covered = true;
                    for x_val in 0..m {
                        let mut env = BTreeMap::new();
                        env.insert(var.clone(), BigRat::from_i64(x_val));
                        let mut hit = false;
                        for (e, mv, rv) in &parsed_disj {
                            if let Some(ev) = e.eval_exact(&env) {
                                if ev.den().to_u64() == Some(1) {
                                    if let Some(iv) = ev.num().to_i64() {
                                        if iv.rem_euclid(*mv) == *rv {
                                            hit = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        if !hit {
                            all_covered = false;
                            break;
                        }
                    }
                    if all_covered {
                        return make_o6_receipt(
                            conj,
                            "O6e:mod_residue_disjunction",
                            m as usize,
                            format!("exhaustive mod {m} residue-class disjunction verified for all {var} in 0..{m}"),
                        );
                    }
                }
            }
        }
    }

    let (lhs_mod_expr, mod_expr, rhs_expr, is_ne) = match &conj.goal {
        MathPred::Eq(MathExpr::Mod(a, m), rhs) => (a.as_ref(), m.as_ref(), rhs, false),
        MathPred::Eq(rhs, MathExpr::Mod(a, m)) => (a.as_ref(), m.as_ref(), rhs, false),
        MathPred::Ne(MathExpr::Mod(a, m), rhs) => (a.as_ref(), m.as_ref(), rhs, true),
        MathPred::Ne(rhs, MathExpr::Mod(a, m)) => (a.as_ref(), m.as_ref(), rhs, true),
        _ => return fail,
    };
    let Some(m) = eval_const_i64(mod_expr) else { return fail };
    if !(2..=256).contains(&m) {
        return fail;
    }

    // Soundness (`WrongAcc == 0`): `a % m == rhs` (or `!= rhs`) is exact residue equality/inequality.
    // Accept ONLY either:
    //   (a) `rhs` is `r_inner % m` (same modulus `m`), or
    //   (b) `rhs` is a constant integer `c` with `0 <= c < m`.
    enum ModRhs<'a> {
        ConstResidue(i128),
        ModExpr(&'a MathExpr),
    }
    let rhs_mode = match rhs_expr {
        MathExpr::Mod(r_inner, r_m) if eval_const_i64(r_m) == Some(m) => {
            ModRhs::ModExpr(r_inner.as_ref())
        }
        other => match eval_const_i64(other) {
            Some(c) if (0..m).contains(&c) => ModRhs::ConstResidue(c as i128),
            _ => return fail,
        },
    };

    let mut vars: Vec<String> = Vec::new();
    lhs_mod_expr.vars(&mut vars);
    if let ModRhs::ModExpr(ri) = rhs_mode {
        ri.vars(&mut vars);
    }
    vars.sort();
    vars.dedup();
    if vars.len() != 1 {
        return fail;
    }
    let var = &vars[0];
    let is_nat = conj.vars.iter().any(|(n, d)| n == var && *d == VarDomain::Nat);
    if !is_nat {
        return fail;
    }

    // Extract optional lower-bound `n_start` from hypotheses (`0 < n`, `1 <= n`, `n >= c`, `n > c` for `0 <= c <= 8`).
    // Soundness: proving `∀ n >= n_start, P(n)` is strictly stronger than `(hyps ∧ n >= n_start) => P(n)`!
    let mut n_start: i64 = 0;
    fn collect_lb(p: &MathPred, var: &str, lb: &mut i64) {
        match p {
            MathPred::And(a, b) => {
                collect_lb(a, var, lb);
                collect_lb(b, var, lb);
            }
            MathPred::Gt(MathExpr::Var(v), MathExpr::IntLit(c))
            | MathPred::Lt(MathExpr::IntLit(c), MathExpr::Var(v))
                if v == var && (0..=8).contains(c) =>
            {
                *lb = (*lb).max(*c + 1);
            }
            MathPred::Ge(MathExpr::Var(v), MathExpr::IntLit(c))
            | MathPred::Le(MathExpr::IntLit(c), MathExpr::Var(v))
                if v == var && (0..=8).contains(c) =>
            {
                *lb = (*lb).max(*c);
            }
            MathPred::Ne(MathExpr::Var(v), MathExpr::IntLit(0))
            | MathPred::Ne(MathExpr::IntLit(0), MathExpr::Var(v))
                if v == var =>
            {
                *lb = (*lb).max(1);
            }
            _ => {}
        }
    }
    for h in &conj.hypotheses {
        collect_lb(h, var, &mut n_start);
    }

    // Collect exponential bases + check expression structure is strictly periodic mod m!
    let mut bases = Vec::new();
    let mut has_poly_var = false;
    if !collect_periodic_mod_terms(lhs_mod_expr, var, &mut bases, &mut has_poly_var) {
        return fail;
    }
    if let ModRhs::ModExpr(ri) = rhs_mode {
        if !collect_periodic_mod_terms(ri, var, &mut bases, &mut has_poly_var) {
            return fail;
        }
    }

    let mut preperiod: i64 = 0;
    let mut period: i64 = if has_poly_var { m } else { 1 };
    for b in bases {
        let Some((pre, per)) = find_power_period(b, m) else { return fail };
        preperiod = preperiod.max(pre);
        let Some(next_p) = lcm_i128(period as i128, per as i128) else { return fail };
        if next_p > 1024 {
            return fail;
        }
        period = next_p as i64;
    }

    let max_n = n_start.max(preperiod) + period;
    if max_n > 2048 {
        return fail;
    }
    let mut env = BTreeMap::new();
    for n in n_start..=max_n {
        env.insert(var.clone(), BigRat::from_i64(n));
        let Some(lv) = lhs_mod_expr.eval_exact_mod(&env, m as i128) else { return fail };
        let rv = match rhs_mode {
            ModRhs::ConstResidue(c) => c,
            ModRhs::ModExpr(ri) => match ri.eval_exact_mod(&env, m as i128) {
                Some(v) => v,
                None => return fail,
            },
        };
        let step_ok = if is_ne { lv != rv } else { lv == rv };
        if !step_ok {
            return fail;
        }
    }
    let _ = gcd_i128(period as i128, m as i128);
    let op_tag = if is_ne { "ne" } else { "eq" };
    make_o6_receipt(
        conj,
        &format!("O6e:PeriodicModInduction(mod={m}, op={op_tag}, n0={n_start}, pre={preperiod}, per={period})"),
        (max_n - n_start + 1) as usize,
        format!("strong_induction_verified_n={n_start}..={max_n}_op={op_tag}_period={period}_mod={m}"),
    )
}

fn find_power_period(base: i64, m: i64) -> Option<(i64, i64)> {
    let mut seen: BTreeMap<i64, i64> = BTreeMap::new();
    let mut cur = 1i64.rem_euclid(m);
    let b = base.rem_euclid(m);
    for k in 0..=(m + 1) {
        if let Some(&prev_k) = seen.get(&cur) {
            return Some((prev_k, k - prev_k));
        }
        seen.insert(cur, k);
        cur = ((cur as i128 * b as i128) % (m as i128)) as i64;
    }
    None
}

fn is_nonneg_linear_in(expr: &MathExpr, var: &str) -> bool {
    match expr {
        MathExpr::IntLit(c) => *c >= 0,
        MathExpr::Var(v) => v == var,
        MathExpr::Add(a, b) => is_nonneg_linear_in(a, var) && is_nonneg_linear_in(b, var),
        MathExpr::Mul(a, b) => match (a.as_ref(), b.as_ref()) {
            (MathExpr::IntLit(c), x) | (x, MathExpr::IntLit(c)) => *c >= 0 && is_nonneg_linear_in(x, var),
            _ => false,
        },
        _ => false,
    }
}

fn collect_periodic_mod_terms(
    expr: &MathExpr,
    var: &str,
    bases: &mut Vec<i64>,
    has_poly_var: &mut bool,
) -> bool {
    match expr {
        MathExpr::IntLit(_) => true,
        MathExpr::Var(v) if v == var => {
            *has_poly_var = true;
            true
        }
        MathExpr::Neg(a) | MathExpr::Pow(a, _) => {
            collect_periodic_mod_terms(a, var, bases, has_poly_var)
        }
        MathExpr::Add(a, b) | MathExpr::Sub(a, b) | MathExpr::Mul(a, b) => {
            collect_periodic_mod_terms(a, var, bases, has_poly_var)
                && collect_periodic_mod_terms(b, var, bases, has_poly_var)
        }
        MathExpr::PowExpr(base, exp) => {
            let Some(b) = eval_const_i64(base) else { return false };
            if !is_nonneg_linear_in(exp, var) {
                return false;
            }
            bases.push(b);
            true
        }
        _ => false,
    }
}

/// `T12: FieldSimp` + `O6d` Rational-Function Clearing & Linear Polynomial Elimination.
///
/// Clears denominators of rational equalities (`A/B == C/D` -> `A*D - C*B == 0`) with strict
/// denominator non-zero verification, then performs exact `BigRat` linear polynomial elimination
/// across all equality hypotheses to close linear systems, ratios, and continued fractions!
pub fn prove_field_simp_or_linear_elim(conj: &Conjecture) -> NumberProofResult {
    let fail = NumberProofResult {
        proved: false,
        method: "T12:field_simp_unsolved".into(),
        steps_checked: 0,
        witness: None,
        receipt: None,
    };
    let conj_owned = eliminate_sqrt_subexprs(&eliminate_rat_pow_subexprs(conj));
    let conj = &conj_owned;
    let MathPred::Eq(ga, gb) = &conj.goal else {
        return fail;
    };

    // Build variable index map
    let mut var_idx: BTreeMap<String, u16> = BTreeMap::new();
    for (i, (v, _)) in conj.vars.iter().enumerate() {
        var_idx.insert(v.clone(), i as u16);
    }
    let mut extra = Vec::new();
    for h in &conj.hypotheses {
        h.vars(&mut extra);
    }
    conj.goal.vars(&mut extra);
    for v in extra {
        let next = var_idx.len() as u16;
        var_idx.entry(v).or_insert(next);
    }

    if pred_has_rat_num_den(&conj.goal) {
        return prove_rat_num_den_goal(conj, &var_idx);
    }

    let Some((nga, dga)) = ga.to_rat_poly(&var_idx) else { return fail };
    let Some((ngb, dgb)) = gb.to_rat_poly(&var_idx) else { return fail };

    // Collect nonzero-known variables (`x != 0`, `x > 0`, `0 < x`, `PosReal`),
    // strictly positive variables (`pos_vars`), non-negative variables (`nonneg_vars`),
    // and `< 1` variables (`lt1_vars`).
    let mut nonzero_vars: Vec<u16> = Vec::new();
    let mut pos_vars: Vec<u16> = Vec::new();
    let mut nonneg_vars: Vec<u16> = Vec::new();
    let mut lt1_vars: Vec<u16> = Vec::new();
    for (v, d) in &conj.vars {
        if let Some(&vid) = var_idx.get(v) {
            if *d == VarDomain::PosReal {
                nonzero_vars.push(vid);
                pos_vars.push(vid);
                nonneg_vars.push(vid);
            } else if matches!(d, VarDomain::Nat | VarDomain::NonNegReal | VarDomain::UnitInterval) {
                nonneg_vars.push(vid);
            }
        }
    }
    let mut flat_hyps = Vec::new();
    fn push_flat_h(p: &MathPred, out: &mut Vec<MathPred>) {
        match p {
            MathPred::And(a, b) => {
                push_flat_h(a, out);
                push_flat_h(b, out);
            }
            other => out.push(other.clone()),
        }
    }
    for h in &conj.hypotheses {
        push_flat_h(h, &mut flat_hyps);
    }
    for h in &flat_hyps {
        match h {
            MathPred::Ne(MathExpr::Var(v), MathExpr::IntLit(0))
            | MathPred::Ne(MathExpr::IntLit(0), MathExpr::Var(v))
            | MathPred::Lt(MathExpr::Var(v), MathExpr::IntLit(0))
            | MathPred::Gt(MathExpr::IntLit(0), MathExpr::Var(v)) => {
                if let Some(&vid) = var_idx.get(v) {
                    if !nonzero_vars.contains(&vid) {
                        nonzero_vars.push(vid);
                    }
                }
            }
            MathPred::Gt(MathExpr::Var(v), MathExpr::IntLit(c)) if *c >= 0 => {
                if let Some(&vid) = var_idx.get(v) {
                    if !nonzero_vars.contains(&vid) {
                        nonzero_vars.push(vid);
                    }
                    if !pos_vars.contains(&vid) {
                        pos_vars.push(vid);
                    }
                }
            }
            MathPred::Lt(MathExpr::IntLit(c), MathExpr::Var(v)) if *c >= 0 => {
                if let Some(&vid) = var_idx.get(v) {
                    if !nonzero_vars.contains(&vid) {
                        nonzero_vars.push(vid);
                    }
                    if !pos_vars.contains(&vid) {
                        pos_vars.push(vid);
                    }
                }
            }
            MathPred::Ge(MathExpr::Var(v), MathExpr::IntLit(c)) if *c >= 0 => {
                if let Some(&vid) = var_idx.get(v) {
                    if !nonneg_vars.contains(&vid) {
                        nonneg_vars.push(vid);
                    }
                    if *c > 0 {
                        if !nonzero_vars.contains(&vid) {
                            nonzero_vars.push(vid);
                        }
                        if !pos_vars.contains(&vid) {
                            pos_vars.push(vid);
                        }
                    }
                }
            }
            MathPred::Le(MathExpr::IntLit(c), MathExpr::Var(v)) if *c >= 0 => {
                if let Some(&vid) = var_idx.get(v) {
                    if !nonneg_vars.contains(&vid) {
                        nonneg_vars.push(vid);
                    }
                    if *c > 0 {
                        if !nonzero_vars.contains(&vid) {
                            nonzero_vars.push(vid);
                        }
                        if !pos_vars.contains(&vid) {
                            pos_vars.push(vid);
                        }
                    }
                }
            }
            MathPred::Lt(MathExpr::Var(v), MathExpr::IntLit(1))
            | MathPred::Gt(MathExpr::IntLit(1), MathExpr::Var(v)) => {
                if let Some(&vid) = var_idx.get(v) {
                    if !lt1_vars.contains(&vid) {
                        lt1_vars.push(vid);
                    }
                }
            }
            _ => {}
        }
    }

    for &pv in &pos_vars {
        if !nonneg_vars.contains(&pv) {
            nonneg_vars.push(pv);
        }
    }

    // Soundness check on goal denominators: must be known strictly positive OR product of known nonzero vars!
    if !poly_is_known_nonzero(&dga, &nonzero_vars, &pos_vars, &lt1_vars)
        || !poly_is_known_nonzero(&dgb, &nonzero_vars, &pos_vars, &lt1_vars)
    {
        return fail;
    }

    let lhs_poly_orig = nga.mul(&dgb);
    let rhs_poly_orig = ngb.mul(&dga);
    let mut target = lhs_poly_orig.sub(&rhs_poly_orig);
    let mut eq_polys: Vec<Poly> = Vec::new();
    let strip_nonzero_var_factors = |mut p: Poly| -> Poly {
        // Soundness (integral domain): if `v != 0` and every monomial of `p` is divisible by `v`,
        // then `p == 0 <=> (p / v) == 0`! Cancels shared nonzero denominators from `to_rat_poly`.
        loop {
            if p.is_zero() {
                break;
            }
            let mut divided = false;
            for &nz in &nonzero_vars {
                let all_have = p
                    .terms
                    .keys()
                    .all(|m| m.0.iter().any(|&(v, e)| v == nz && e >= 1));
                if all_have {
                    let mut next = Poly::zero();
                    for (m, c) in &p.terms {
                        let mut new_m = Vec::with_capacity(m.0.len());
                        for &(v, e) in &m.0 {
                            if v == nz {
                                if e > 1 {
                                    new_m.push((v, e - 1));
                                }
                            } else {
                                new_m.push((v, e));
                            }
                        }
                        next.add_term(Monomial::canonical(new_m), c.clone());
                    }
                    p = next;
                    divided = true;
                    break;
                }
            }
            if !divided {
                break;
            }
        }
        p
    };
    for h in &flat_hyps {
        if let MathPred::Eq(a, b) = h {
            if let (Some((na, da)), Some((nb, db))) = (a.to_rat_poly(&var_idx), b.to_rat_poly(&var_idx)) {
                let p = strip_nonzero_var_factors(na.mul(&db).sub(&nb.mul(&da)));
                if !p.is_zero() {
                    eq_polys.push(p);
                }
            }
        }
    }
    // Derive fundamental theorem `gcd(a, b) * lcm(a, b) == a * b` for Nat/PosReal variables!
    for p in derive_gcd_lcm_eq_polys(&flat_hyps, &var_idx, &conj.vars) {
        if !p.is_zero() {
            eq_polys.push(p);
        }
    }
    let eq_polys_orig = eq_polys.clone();

    // Exact BigRat iterative linear elimination (O6d):
    // Find any polynomial `c_v * v + rest == 0` where `v` appears linearly with constant coeff `c_v != 0`
    // and substitute `v := -rest / c_v` across `target` and all remaining `eq_polys`!
    let mut elim_steps = 0usize;
    for _ in 0..16 {
        if target.is_zero() {
            return make_o6_receipt(
                conj,
                "T12:FieldSimp+O6d:ExactLinearElim",
                elim_steps + 1,
                format!("eliminated={elim_steps}, target_reduced_to_0"),
            );
        }
        let mut chosen: Option<(usize, u16, Poly)> = None;
        for (i, p) in eq_polys.iter().enumerate() {
            if let Some((vid, repl_poly)) = solve_poly_linear_var(p) {
                chosen = Some((i, vid, repl_poly));
                break;
            }
        }
        let Some((idx, vid, repl_poly)) = chosen else {
            break;
        };
        elim_steps += 1;
        target = poly_substitute_var(&target, vid, &repl_poly);
        let mut next_eqs = Vec::with_capacity(eq_polys.len());
        for (i, p) in eq_polys.iter().enumerate() {
            if i == idx {
                continue;
            }
            let np = poly_substitute_var(p, vid, &repl_poly);
            if !np.is_zero() {
                next_eqs.push(np);
            }
        }
        eq_polys = next_eqs;
    }

    if target.is_zero() {
        return make_o6_receipt(
            conj,
            "T12:FieldSimp+O6d:ExactLinearElim",
            elim_steps + 1,
            format!("eliminated={elim_steps}, target_reduced_to_0"),
        );
    }

    // Exact univariate polynomial division (`target == q * g`, Layer-0 `C3` verified!):
    // Handles high-degree Chebyshev / algebraic-number identities like `t^2 - 3*t + 1 == 0 |- t^18 - 5778*t^9 + 1 == 0`!
    if !eq_polys.is_empty() {
        if let Some(res_uni) = try_univariate_poly_div_c3(&target, &eq_polys) {
            return res_uni;
        }
    }

    // `O4b`: Bounded Exact `BigRat` Buchberger Gröbner Basis (Layer-0 `C3` verified!)
    // Checks BOTH `target` AND `target^2` (integral-domain nilpotent/double-root closure: `p^2 == 0 <=> p == 0` over R/Q/Z/N!).
    if !eq_polys.is_empty() && eq_polys.len() <= 8 {
        let gb = crate::oracle_cas::prove_poly_ideal_groebner(&target, &eq_polys, None, 64, 6);
        if gb.proved {
            return NumberProofResult {
                proved: true,
                method: "T12:FieldSimp+O4b:GroebnerC3".into(),
                steps_checked: elim_steps + 1,
                witness: Some("groebner_ideal_c3_verified".into()),
                receipt: gb.receipt,
            };
        }
        let t_deg = target.terms.keys().map(|m| m.degree()).max().unwrap_or(0);
        if t_deg <= 3 && target.terms.len() <= 6 {
            let t_sq = target.mul(&target);
            let gb2 = crate::oracle_cas::prove_poly_ideal_groebner(&t_sq, &eq_polys, None, 64, 6);
            if gb2.proved {
                return NumberProofResult {
                    proved: true,
                    method: "T12:FieldSimp+O4b:GroebnerDoubleRootC3".into(),
                    steps_checked: elim_steps + 2,
                    witness: Some("groebner_target_sq_c3_verified".into()),
                    receipt: gb2.receipt,
                };
            }
        }
    }
    // Positive-both-sides square-difference Gröbner closure (`lhs >= 0, rhs >= 0, lhs^2 - rhs^2 == 0 => lhs == rhs`)!
    // Unlocks symmetric positive product identities like `a*(b+c)=152, b*(c+a)=162, c*(a+b)=170 |- a*b*c = 720` (`amc12b_2002_p19`).
    if !eq_polys_orig.is_empty()
        && eq_polys_orig.len() <= 8
        && poly_is_known_nonneg(&lhs_poly_orig, &nonneg_vars, &pos_vars, &lt1_vars)
        && poly_is_known_nonneg(&rhs_poly_orig, &nonneg_vars, &pos_vars, &lt1_vars)
    {
        let l_deg = lhs_poly_orig.terms.keys().map(|m| m.degree()).max().unwrap_or(0);
        let r_deg = rhs_poly_orig.terms.keys().map(|m| m.degree()).max().unwrap_or(0);
        if l_deg <= 3
            && r_deg <= 3
            && lhs_poly_orig.terms.len() <= 6
            && rhs_poly_orig.terms.len() <= 6
        {
            let t_sq_diff = lhs_poly_orig
                .mul(&lhs_poly_orig)
                .sub(&rhs_poly_orig.mul(&rhs_poly_orig));
            let gb_sq = crate::oracle_cas::prove_poly_ideal_groebner(&t_sq_diff, &eq_polys_orig, None, 96, 6);
            if gb_sq.proved {
                return NumberProofResult {
                    proved: true,
                    method: "T12:FieldSimp+O4b:GroebnerNonnegSqDiffC3".into(),
                    steps_checked: elim_steps + 2,
                    witness: Some("groebner_nonneg_lhs2_minus_rhs2_c3_verified".into()),
                    receipt: gb_sq.receipt,
                };
            }
        }
    }

    // Integral-domain nonzero-factor cancellation (`nzp != 0` and `nzp * target in Ideal(eq_polys)` => `target == 0`)!
    // Unlocks factored cancellation with ZERO extra Rabinowitsch variables (e.g. `mathd_algebra_73` over `ℂ` or `ℝ`).
    if !eq_polys.is_empty() && eq_polys.len() <= 6 {
        let mut checked_nz = 0usize;
        for h in &flat_hyps {
            if checked_nz >= 3 {
                break;
            }
            let nz_poly_opt = match h {
                MathPred::Ne(a, b) => match (a.to_poly(&var_idx), b.to_poly(&var_idx)) {
                    (Some(pa), Some(pb)) => Some(pa.sub(&pb)),
                    _ => None,
                },
                MathPred::Gt(a, b) => match (a.to_poly(&var_idx), b.to_poly(&var_idx)) {
                    (Some(pa), Some(pb)) => Some(pa.sub(&pb)),
                    _ => None,
                },
                MathPred::Lt(a, b) => match (a.to_poly(&var_idx), b.to_poly(&var_idx)) {
                    (Some(pa), Some(pb)) => Some(pb.sub(&pa)),
                    _ => None,
                },
                _ => None,
            };
            if let Some(nzp) = nz_poly_opt {
                let d_nz = nzp.terms.keys().map(|m| m.degree()).max().unwrap_or(0);
                let d_t = target.terms.keys().map(|m| m.degree()).max().unwrap_or(0);
                if !nzp.is_zero() && d_nz >= 1 && d_nz <= 2 && d_nz + d_t <= 4 && nzp.terms.len() <= 8 {
                    checked_nz += 1;
                    let prod_target = nzp.mul(&target);
                    let gb_nz = crate::oracle_cas::prove_poly_ideal_groebner(&prod_target, &eq_polys, None, 64, 5);
                    if gb_nz.proved {
                        return NumberProofResult {
                            proved: true,
                            method: "T12:FieldSimp+O4b:GroebnerNonzeroCancelC3".into(),
                            steps_checked: elim_steps + checked_nz + 1,
                            witness: Some("groebner_nonzero_factor_cancel_c3_verified".into()),
                            receipt: gb_nz.receipt,
                        };
                    }
                }
            }
        }
    }

    // `O6f`: Exact 1-Variable Quadratic Root Solver over `BigRat` (with strict domain & multi-root soundness!)
    let mut id_to_var: BTreeMap<u16, String> = BTreeMap::new();
    for (name, &vid) in &var_idx {
        id_to_var.insert(vid, name.clone());
    }
    for (q_idx, p) in eq_polys.iter().enumerate() {
        if let Some((vid, roots)) = solve_poly_quadratic_exact_roots(p) {
            let vname = id_to_var.get(&vid).cloned().unwrap_or_default();
            let vdom = conj.vars.iter().find(|(n, _)| *n == vname).map(|(_, d)| *d);
            let mut feasible_count = 0usize;
            let mut all_feasible_prove = true;

            for root in &roots {
                if !root_satisfies_domain(root, vdom) {
                    continue;
                }
                if !root_satisfies_single_var_hyps(&vname, root, &flat_hyps) {
                    continue;
                }
                let r_poly = Poly::constant(root.clone());
                let mut t_branch = poly_substitute_var(&target, vid, &r_poly);
                let mut eq_branch: Vec<Poly> = eq_polys
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != q_idx)
                    .map(|(_, e)| poly_substitute_var(e, vid, &r_poly))
                    .collect();

                // Run linear elimination on remaining equations in this root branch
                let mut branch_contradiction = false;
                for _ in 0..8 {
                    if eq_branch.iter().any(|e| is_nonzero_const_poly(e)) {
                        branch_contradiction = true;
                        break;
                    }
                    if t_branch.is_zero() {
                        break;
                    }
                    let next_lin = eq_branch
                        .iter()
                        .enumerate()
                        .find_map(|(i, e)| solve_poly_linear_var(e).map(|(v2, rp)| (i, v2, rp)));
                    let Some((i2, v2, rp2)) = next_lin else {
                        break;
                    };
                    t_branch = poly_substitute_var(&t_branch, v2, &rp2);
                    eq_branch = eq_branch
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| *j != i2)
                        .map(|(_, e)| poly_substitute_var(e, v2, &rp2))
                        .collect();
                }
                if branch_contradiction || eq_branch.iter().any(|e| is_nonzero_const_poly(e)) {
                    continue;
                }
                feasible_count += 1;
                let branch_ok = t_branch.is_zero()
                    || (!eq_branch.is_empty()
                        && eq_branch.len() <= 6
                        && crate::oracle_cas::prove_poly_ideal_groebner(&t_branch, &eq_branch, None, 32, 4).proved);
                if !branch_ok {
                    all_feasible_prove = false;
                    break;
                }
            }

            if feasible_count >= 1 && all_feasible_prove {
                return make_o6_receipt(
                    conj,
                    "T12:FieldSimp+O6f:ExactQuadraticRoots",
                    elim_steps + feasible_count + 1,
                    format!("var={vname}, feasible_roots={feasible_count}, all_satisfy_target"),
                );
            }
        }
    }

    // `O6h`: Exact 1-Variable Pure-Power Root Solver (`c * v^k + d == 0`, `k in 2..=10`) over `BigRat`!
    // Unlocks coupled monomial-ratio systems like MiniF2F `mathd_algebra_362` (`b^9 = 512/19683 -> b = 2/3`)!
    for (p_idx, p) in eq_polys.iter().enumerate() {
        if let Some((vid, roots)) = solve_poly_pure_power_exact_roots(p) {
            let vname = id_to_var.get(&vid).cloned().unwrap_or_default();
            let vdom = conj.vars.iter().find(|(n, _)| *n == vname).map(|(_, d)| *d);
            let mut feasible_count = 0usize;
            let mut all_feasible_prove = true;

            for root in &roots {
                if !root_satisfies_domain(root, vdom) {
                    continue;
                }
                if !root_satisfies_single_var_hyps(&vname, root, &flat_hyps) {
                    continue;
                }
                let r_poly = Poly::constant(root.clone());
                let mut t_branch = poly_substitute_var(&target, vid, &r_poly);
                let mut eq_branch: Vec<Poly> = eq_polys
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != p_idx)
                    .map(|(_, e)| poly_substitute_var(e, vid, &r_poly))
                    .collect();

                let mut branch_contradiction = false;
                for _ in 0..8 {
                    if eq_branch.iter().any(|e| is_nonzero_const_poly(e)) {
                        branch_contradiction = true;
                        break;
                    }
                    if t_branch.is_zero() {
                        break;
                    }
                    let next_lin = eq_branch
                        .iter()
                        .enumerate()
                        .find_map(|(i, e)| solve_poly_linear_var(e).map(|(v2, rp)| (i, v2, rp)));
                    let Some((i2, v2, rp2)) = next_lin else {
                        break;
                    };
                    t_branch = poly_substitute_var(&t_branch, v2, &rp2);
                    eq_branch = eq_branch
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| *j != i2)
                        .map(|(_, e)| poly_substitute_var(e, v2, &rp2))
                        .collect();
                }
                if branch_contradiction || eq_branch.iter().any(|e| is_nonzero_const_poly(e)) {
                    continue;
                }
                feasible_count += 1;
                let branch_ok = t_branch.is_zero()
                    || (!eq_branch.is_empty()
                        && eq_branch.len() <= 6
                        && crate::oracle_cas::prove_poly_ideal_groebner(&t_branch, &eq_branch, None, 32, 4).proved);
                if !branch_ok {
                    all_feasible_prove = false;
                    break;
                }
            }

            if feasible_count >= 1 && all_feasible_prove {
                return make_o6_receipt(
                    conj,
                    "T12:FieldSimp+O6h:ExactPowerRoots",
                    elim_steps + feasible_count + 1,
                    format!("var={vname}, feasible_roots={feasible_count}, all_satisfy_target"),
                );
            }
        }
    }

    fail
}

fn is_nonzero_const_poly(p: &Poly) -> bool {
    if p.terms.len() != 1 {
        return false;
    }
    let (mon, c) = p.terms.iter().next().unwrap();
    mon.0.is_empty() && !c.is_zero()
}

fn isqrt_u128(n: u128) -> Option<u128> {
    if n == 0 {
        return Some(0);
    }
    let mut x = (n as f64).sqrt() as u128;
    while x.saturating_mul(x) < n {
        x += 1;
    }
    while x.saturating_mul(x) > n {
        x -= 1;
    }
    if x.checked_mul(x) == Some(n) {
        Some(x)
    } else {
        None
    }
}

fn sqrt_exact_bigrat(r: &BigRat) -> Option<BigRat> {
    if r.is_neg() {
        return None;
    }
    if r.is_zero() {
        return Some(BigRat::zero());
    }
    let num = r.num().to_i64()?;
    let den = r.den().to_u64()?;
    if num < 0 || den == 0 {
        return None;
    }
    let sn = isqrt_u128(num as u128)? as i64;
    let sd = isqrt_u128(den as u128)? as i64;
    BigRat::from_frac(sn, sd).ok()
}

fn iroot_u128(n: u128, k: u32) -> Option<u128> {
    if k == 0 {
        return None;
    }
    if n <= 1 || k == 1 {
        return Some(n);
    }
    let mut lo = 1u128;
    let mut hi = ((n as f64).powf(1.0 / (k as f64)).ceil() as u128).saturating_add(2);
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let mut p = 1u128;
        let mut overflow = false;
        for _ in 0..k {
            match p.checked_mul(mid) {
                Some(v) => p = v,
                None => {
                    overflow = true;
                    break;
                }
            }
        }
        if overflow || p > n {
            if mid == 0 {
                return None;
            }
            hi = mid - 1;
        } else if p < n {
            lo = mid + 1;
        } else {
            return Some(mid);
        }
    }
    None
}

/// Exact rational `k`-th root (`k in 2..=10`), handling negative radicands for odd `k`.
pub fn iroot_exact_bigrat(r: &BigRat, k: u32) -> Option<BigRat> {
    if !(2..=10).contains(&k) {
        return None;
    }
    let neg = r.is_neg();
    if neg && k % 2 == 0 {
        return None;
    }
    let abs_num = r.num().abs();
    let num_u = abs_num.to_u64()? as u128;
    let den_u = r.den().to_u64()? as u128;
    let rn = iroot_u128(num_u, k)?;
    let rd = iroot_u128(den_u, k)?;
    if rn > i64::MAX as u128 || rd > i64::MAX as u128 {
        return None;
    }
    let signed_n = if neg { -(rn as i64) } else { rn as i64 };
    BigRat::from_frac(signed_n, rd as i64).ok()
}

/// Solve a univariate pure-power equation `c * v^k + d == 0` (`k in 2..=10`) for exact real rational root(s).
fn solve_poly_pure_power_exact_roots(p: &Poly) -> Option<(u16, Vec<BigRat>)> {
    let mut vid_opt: Option<u16> = None;
    let mut power_k: Option<u32> = None;
    let mut c_pow = BigRat::zero();
    let mut c_const = BigRat::zero();

    for (mon, coeff) in &p.terms {
        if mon.0.is_empty() {
            c_const = c_const + coeff.clone();
            continue;
        }
        if mon.0.len() != 1 {
            return None;
        }
        let (v, e) = mon.0[0];
        if !(2..=10).contains(&(e as u32)) {
            return None;
        }
        match vid_opt {
            None => vid_opt = Some(v),
            Some(prev) if prev == v => {}
            _ => return None,
        }
        match power_k {
            None => power_k = Some(e as u32),
            Some(pk) if pk == e as u32 => {}
            _ => return None,
        }
        c_pow = c_pow + coeff.clone();
    }

    let vid = vid_opt?;
    let k = power_k?;
    if c_pow.is_zero() {
        return None;
    }
    let rhs = ((-c_const) / c_pow).ok()?;
    let root = iroot_exact_bigrat(&rhs, k)?;
    let mut roots = vec![root.clone()];
    if k % 2 == 0 && !root.is_zero() {
        roots.push(-root);
    }
    Some((vid, roots))
}

/// If `p` is a univariate quadratic `A*v^2 + B*v + C == 0` with `A != 0` and exact rational
/// discriminant square root `s = sqrt(B^2 - 4AC)`, return `(v, exact_roots)`.
fn solve_poly_quadratic_exact_roots(p: &Poly) -> Option<(u16, Vec<BigRat>)> {
    let mut vars: Vec<u16> = Vec::new();
    for mon in p.terms.keys() {
        for &(v, _) in &mon.0 {
            if !vars.contains(&v) {
                vars.push(v);
            }
        }
    }
    if vars.len() != 1 {
        return None;
    }
    let vid = vars[0];
    let mut a = BigRat::zero();
    let mut b = BigRat::zero();
    let mut c = BigRat::zero();
    for (mon, coeff) in &p.terms {
        let deg = mon.0.iter().find(|(v, _)| *v == vid).map(|(_, e)| *e).unwrap_or(0);
        match deg {
            0 => c = c + coeff.clone(),
            1 => b = b + coeff.clone(),
            2 => a = a + coeff.clone(),
            _ => return None,
        }
    }
    if a.is_zero() {
        return None;
    }
    let disc = (b.clone() * b.clone()) - (BigRat::from_i64(4) * a.clone() * c);
    let s = sqrt_exact_bigrat(&disc)?;
    let two_a = BigRat::from_i64(2) * a;
    let r1 = ((-b.clone()) + s.clone()) / two_a.clone();
    let r2 = ((-b) - s) / two_a;
    let r1 = r1.ok()?;
    let r2 = r2.ok()?;
    let mut roots = vec![r1.clone()];
    if r2 != r1 {
        roots.push(r2);
    }
    Some((vid, roots))
}

fn root_satisfies_domain(root: &BigRat, dom: Option<VarDomain>) -> bool {
    match dom {
        Some(VarDomain::Nat) => root.den().to_u64() == Some(1) && !root.is_neg(),
        Some(VarDomain::Int) => root.den().to_u64() == Some(1),
        Some(VarDomain::PosReal) => !root.is_neg() && !root.is_zero(),
        Some(VarDomain::NonNegReal) => !root.is_neg(),
        Some(VarDomain::UnitInterval) => !root.is_neg() && *root <= BigRat::one(),
        _ => true,
    }
}

fn root_satisfies_single_var_hyps(vname: &str, root: &BigRat, hyps: &[MathPred]) -> bool {
    let mut env = BTreeMap::new();
    env.insert(vname.to_string(), root.clone());
    for h in hyps {
        let mut hvars = Vec::new();
        h.vars(&mut hvars);
        if hvars.len() == 1 && hvars[0] == vname {
            if h.eval_exact(&env) == Some(false) {
                return false;
            }
        }
    }
    true
}

fn poly_is_known_pos(p: &Poly, pos_vars: &[u16], lt1_vars: &[u16]) -> bool {
    if p.is_zero() {
        return false;
    }
    // 1. Non-empty sum of strictly positive monomials over `pos_vars` (covers constants > 0, `x`, `m + a`, `x^2 + 1`, `x*y`)
    let all_pos_terms = p
        .terms
        .iter()
        .all(|(mon, c)| !c.is_neg() && !c.is_zero() && mon.0.iter().all(|(vid, _)| pos_vars.contains(vid)));
    if all_pos_terms {
        return true;
    }
    // 2. Check exact polynomial factorization by `(1 - v)` for `v in lt1_vars` (handles `1 - q`, `q*(1 - q)`, `c*(1-p)*(1-q)`)!
    for &v in lt1_vars {
        // Test if substituting `v := 1` kills `p`, and divide `p` by `(1 - v)` via exact univariate synthetic division on `v`!
        let at_one = poly_substitute_var(p, v, &Poly::constant(BigRat::one()));
        if at_one.is_zero() {
            // Divide `p` by `(1 - v)` = `-(v - 1)`: exact quotient `q_poly` satisfies `p == (1 - v) * q_poly`
            if let Some(q_poly) = poly_div_by_one_minus_var(p, v) {
                if poly_is_known_pos(&q_poly, pos_vars, lt1_vars) {
                    return true;
                }
            }
        }
    }
    false
}

/// Exact polynomial division by `(1 - v)` when `p(v = 1) == 0`.
fn poly_div_by_one_minus_var(p: &Poly, vid: u16) -> Option<Poly> {
    // Group terms by monomial without `vid`: `p = sum_m c_{m, d} * m * v^d`.
    let mut by_rest: BTreeMap<Monomial, BTreeMap<u32, BigRat>> = BTreeMap::new();
    for (mon, c) in &p.terms {
        let mut deg = 0u32;
        let mut rest_v = Vec::new();
        for &(v, e) in &mon.0 {
            if v == vid {
                deg = e as u32;
            } else {
                rest_v.push((v, e));
            }
        }
        let entry = by_rest.entry(Monomial::canonical(rest_v)).or_default();
        let cur = entry.entry(deg).or_insert_with(BigRat::zero);
        *cur = cur.clone() + c.clone();
    }

    let mut quot = Poly::zero();
    for (rest_m, deg_map) in by_rest {
        let max_d = *deg_map.keys().max().unwrap_or(&0);
        if max_d == 0 {
            // Non-zero constant in `v` cannot be divisible by `(1 - v)`
            let c0 = deg_map.get(&0).cloned().unwrap_or_else(BigRat::zero);
            if !c0.is_zero() {
                return None;
            }
            continue;
        }
        // Synthetic division by `(v - 1)` gives `p_m = (v - 1) * r`, so `p_m / (1 - v) = -r`!
        let mut carry = BigRat::zero();
        for d in (1..=max_d).rev() {
            let cd = deg_map.get(&d).cloned().unwrap_or_else(BigRat::zero);
            let q_coeff = cd + carry; // coeff of v^{d-1} in r = p_m / (v - 1)
            carry = q_coeff.clone();
            let neg_q = -q_coeff;
            if !neg_q.is_zero() {
                let mut m_terms = rest_m.0.clone();
                if d - 1 > 0 {
                    m_terms.push((vid, (d - 1) as u16));
                }
                quot = quot.add(&poly_single_term(Monomial::canonical(m_terms), neg_q));
            }
        }
        let rem = deg_map.get(&0).cloned().unwrap_or_else(BigRat::zero) + carry;
        if !rem.is_zero() {
            return None;
        }
    }
    Some(quot)
}

fn poly_is_known_nonneg(p: &Poly, nonneg_vars: &[u16], pos_vars: &[u16], lt1_vars: &[u16]) -> bool {
    if p.is_zero() || poly_is_known_pos(p, pos_vars, lt1_vars) {
        return true;
    }
    p.terms.iter().all(|(mon, c)| {
        !c.is_neg()
            && mon
                .0
                .iter()
                .all(|&(vid, e)| e % 2 == 0 || nonneg_vars.contains(&vid))
    })
}

fn poly_is_known_nonzero(p: &Poly, nonzero_vars: &[u16], pos_vars: &[u16], lt1_vars: &[u16]) -> bool {
    if poly_is_known_pos(p, pos_vars, lt1_vars) {
        return true;
    }
    if p.is_zero() || p.terms.len() != 1 {
        return false;
    }
    let (mon, coeff) = p.terms.iter().next().unwrap();
    if coeff.is_zero() {
        return false;
    }
    // Single monomial `c * x1^e1 * ... * xk^ek` is nonzero iff `c != 0` and all `xi` are known nonzero!
    mon.0.iter().all(|(vid, _)| nonzero_vars.contains(vid))
}

fn expr_has_div(e: &MathExpr) -> bool {
    match e {
        MathExpr::Div(_, _) => true,
        MathExpr::Neg(a) | MathExpr::Abs(a) | MathExpr::Exp(a) | MathExpr::Ln(a) | MathExpr::Sqrt(a) | MathExpr::Pow(a, _) => expr_has_div(a),
        MathExpr::Add(a, b) | MathExpr::Sub(a, b) | MathExpr::Mul(a, b) | MathExpr::Mod(a, b) | MathExpr::PowExpr(a, b) => expr_has_div(a) || expr_has_div(b),
        _ => false,
    }
}

/// `T12` Inequality Positive-Denominator Clearing:
/// For rational inequalities `A/B >= C/D` or `A/B <= C/D`, if BOTH `B > 0` and `D > 0` are
/// formally certified by `poly_is_known_pos`, returns the equivalent non-negative polynomial
/// target `A*D - C*B` (for `Ge`) or `C*B - A*D` (for `Le`) for Layer-0 `C2` SOS/Farkas!
pub fn clear_pos_denoms_ineq_target(conj: &Conjecture, var_idx: &BTreeMap<String, u16>) -> Option<Poly> {
    let (ga, gb, is_ge) = match &conj.goal {
        MathPred::Ge(a, b) => (a, b, true),
        MathPred::Le(a, b) => (a, b, false),
        _ => return None,
    };
    if !expr_has_div(ga) && !expr_has_div(gb) {
        return None;
    }
    let (nga, dga) = ga.to_rat_poly(var_idx)?;
    let (ngb, dgb) = gb.to_rat_poly(var_idx)?;

    let mut pos_vars: Vec<u16> = Vec::new();
    let mut lt1_vars: Vec<u16> = Vec::new();
    for (v, d) in &conj.vars {
        if *d == VarDomain::PosReal {
            if let Some(&vid) = var_idx.get(v) {
                pos_vars.push(vid);
            }
        }
    }
    let mut flat_hyps = Vec::new();
    fn push_flat_pos(p: &MathPred, out: &mut Vec<MathPred>) {
        match p {
            MathPred::And(a, b) => {
                push_flat_pos(a, out);
                push_flat_pos(b, out);
            }
            other => out.push(other.clone()),
        }
    }
    for h in &conj.hypotheses {
        push_flat_pos(h, &mut flat_hyps);
    }
    for h in &flat_hyps {
        match h {
            MathPred::Gt(MathExpr::Var(v), MathExpr::IntLit(c)) if *c >= 0 => {
                if let Some(&vid) = var_idx.get(v) {
                    if !pos_vars.contains(&vid) { pos_vars.push(vid); }
                }
            }
            MathPred::Lt(MathExpr::IntLit(c), MathExpr::Var(v)) if *c >= 0 => {
                if let Some(&vid) = var_idx.get(v) {
                    if !pos_vars.contains(&vid) { pos_vars.push(vid); }
                }
            }
            MathPred::Ge(MathExpr::Var(v), MathExpr::IntLit(c)) if *c > 0 => {
                if let Some(&vid) = var_idx.get(v) {
                    if !pos_vars.contains(&vid) { pos_vars.push(vid); }
                }
            }
            MathPred::Le(MathExpr::IntLit(c), MathExpr::Var(v)) if *c > 0 => {
                if let Some(&vid) = var_idx.get(v) {
                    if !pos_vars.contains(&vid) { pos_vars.push(vid); }
                }
            }
            MathPred::Lt(MathExpr::Var(v), MathExpr::IntLit(1))
            | MathPred::Gt(MathExpr::IntLit(1), MathExpr::Var(v)) => {
                if let Some(&vid) = var_idx.get(v) {
                    if !lt1_vars.contains(&vid) { lt1_vars.push(vid); }
                }
            }
            _ => {}
        }
    }

    let mut den_pos_ok = poly_is_known_pos(&dga, &pos_vars, &lt1_vars)
        && poly_is_known_pos(&dgb, &pos_vars, &lt1_vars);
    if !den_pos_ok {
        // Layer-0 `C2` fallback: if `den - 1 >= 0` is certified from non-negative hypotheses, then `den >= 1 > 0`!
        let mut nonneg_hyps: Vec<Poly> = Vec::new();
        for (v, d) in &conj.vars {
            if matches!(d, VarDomain::Nat | VarDomain::NonNegReal | VarDomain::PosReal | VarDomain::UnitInterval) {
                if let Some(&vid) = var_idx.get(v) {
                    nonneg_hyps.push(poly_single_term(Monomial::canonical(vec![(vid, 1)]), BigRat::one()));
                }
            }
        }
        for h in &flat_hyps {
            match h {
                MathPred::Ge(a, b) | MathPred::Gt(a, b) => {
                    if let (Some(pa), Some(pb)) = (a.to_poly(var_idx), b.to_poly(var_idx)) {
                        nonneg_hyps.push(pa.sub(&pb));
                    }
                }
                MathPred::Le(a, b) | MathPred::Lt(a, b) => {
                    if let (Some(pa), Some(pb)) = (a.to_poly(var_idx), b.to_poly(var_idx)) {
                        nonneg_hyps.push(pb.sub(&pa));
                    }
                }
                _ => {}
            }
        }
        let dga_ok = poly_is_known_pos(&dga, &pos_vars, &lt1_vars)
            || crate::oracle_sos::prove_sos_or_farkas(&dga.sub(&Poly::from_i64(1)), &nonneg_hyps).proved;
        let dgb_ok = poly_is_known_pos(&dgb, &pos_vars, &lt1_vars)
            || crate::oracle_sos::prove_sos_or_farkas(&dgb.sub(&Poly::from_i64(1)), &nonneg_hyps).proved;
        den_pos_ok = dga_ok && dgb_ok;
    }
    if !den_pos_ok {
        return None;
    }
    if is_ge {
        Some(nga.mul(&dgb).sub(&ngb.mul(&dga)))
    } else {
        Some(ngb.mul(&dga).sub(&nga.mul(&dgb)))
    }
}

/// `O6g`: Exact Modular Congruence Ring Decider (`Z / mZ` exhaustive residue verification).
///
/// Proves `Nat`/`Int` goals of the form `lhs % m == c` or `lhs % m == rhs % m` (`2 <= m <= 256`)
/// from modular congruence hypotheses `h_lhs % hm == h_rhs` (`m | hm`), enforcing:
///   - `0 <= c < m` whenever a non-mod constant `c` appears as a mod target (zero mirage proofs!),
///   - anti-vacuity (`sat_count >= 1`, `P-I11`),
///   - fail-closed on any unsupported/non-domain extra hypotheses (`WrongAcc == 0`).
pub fn prove_mod_congruence_ring(conj: &Conjecture) -> NumberProofResult {
    let fail = NumberProofResult {
        proved: false,
        method: "O6g:mod_congruence_unsolved".into(),
        steps_checked: 0,
        witness: None,
        receipt: None,
    };

    // Extract `(goal_lhs, goal_rhs, m)` from `Mod(lhs, m) == rhs`, `rhs == Mod(lhs, m)`, or `Mod(lhs, m) == Mod(rhs, m)`
    let MathPred::Eq(ga, gb) = &conj.goal else {
        return fail;
    };
    let (goal_lhs, goal_rhs, m): (&MathExpr, &MathExpr, i64) = match (ga, gb) {
        (MathExpr::Mod(a, m1), MathExpr::Mod(b, m2)) => {
            let (Some(v1), Some(v2)) = (eval_const_i64(m1), eval_const_i64(m2)) else { return fail };
            if v1 != v2 || !(2..=256).contains(&v1) { return fail; }
            (a.as_ref(), b.as_ref(), v1)
        }
        (MathExpr::Mod(a, m1), other) | (other, MathExpr::Mod(a, m1)) => {
            let Some(mv) = eval_const_i64(m1) else { return fail };
            if !(2..=256).contains(&mv) { return fail; }
            // Non-mod side MUST be a constant in `[0, mv)` (e.g. rejects `n % 7 == 11` and `n % 5 == n`!)
            let Some(c) = eval_const_i64(other) else { return fail };
            if c < 0 || c >= mv { return fail; }
            (a.as_ref(), other, mv)
        }
        _ => return fail,
    };

    // Flatten hypotheses and validate that every non-mod hyp is a harmless lower domain bound
    let mut flat_hyps = Vec::new();
    fn push_flat_m(p: &MathPred, out: &mut Vec<MathPred>) {
        match p {
            MathPred::And(a, b) => {
                push_flat_m(a, out);
                push_flat_m(b, out);
            }
            other => out.push(other.clone()),
        }
    }
    for h in &conj.hypotheses {
        push_flat_m(h, &mut flat_hyps);
    }

    let mut mod_hyps: Vec<(&MathExpr, &MathExpr, i64)> = Vec::new();
    let mut ring_m: i64 = m;
    for h in &flat_hyps {
        match h {
            MathPred::Eq(MathExpr::Mod(a, m1), MathExpr::Mod(b, m2)) => {
                let (Some(v1), Some(v2)) = (eval_const_i64(m1), eval_const_i64(m2)) else { return fail };
                if v1 != v2 || !(2..=256).contains(&v1) { return fail; }
                let Some(next_m) = lcm_i128(ring_m as i128, v1 as i128) else { return fail };
                if next_m > 256 { return fail; }
                ring_m = next_m as i64;
                mod_hyps.push((a.as_ref(), b.as_ref(), v1));
            }
            MathPred::Eq(MathExpr::Mod(a, m1), other) | MathPred::Eq(other, MathExpr::Mod(a, m1)) => {
                let Some(mv) = eval_const_i64(m1) else { return fail };
                if !(2..=256).contains(&mv) { return fail; }
                if let Some(c) = eval_const_i64(other) {
                    if c < 0 || c >= mv { return fail; }
                } else {
                    return fail;
                }
                let Some(next_m) = lcm_i128(ring_m as i128, mv as i128) else { return fail };
                if next_m > 256 { return fail; }
                ring_m = next_m as i64;
                mod_hyps.push((a.as_ref(), other, mv));
            }
            // Harmless lower-bound domain constraints on Z/N (every residue class mod ring_m contains arbitrarily large integers)
            MathPred::Ge(MathExpr::Var(_), MathExpr::IntLit(_))
            | MathPred::Gt(MathExpr::Var(_), MathExpr::IntLit(_))
            | MathPred::Le(MathExpr::IntLit(_), MathExpr::Var(_))
            | MathPred::Lt(MathExpr::IntLit(_), MathExpr::Var(_)) => {}
            _ => return fail,
        }
    }

    // Gather all variables and enforce Nat/Int domain + bounded product space `ring_m^k <= 4096`
    let mut all_vars: Vec<String> = Vec::new();
    goal_lhs.vars(&mut all_vars);
    goal_rhs.vars(&mut all_vars);
    for (hl, hr, _) in &mod_hyps {
        hl.vars(&mut all_vars);
        hr.vars(&mut all_vars);
    }
    all_vars.sort();
    all_vars.dedup();
    if all_vars.is_empty() || all_vars.len() > 3 {
        return fail;
    }
    for v in &all_vars {
        let dom = conj.vars.iter().find(|(n, _)| n == v).map(|(_, d)| *d);
        if !matches!(dom, Some(VarDomain::Nat) | Some(VarDomain::Int)) {
            return fail;
        }
    }

    let mut total_tuples = 1usize;
    for _ in 0..all_vars.len() {
        total_tuples = total_tuples.saturating_mul(ring_m as usize);
        if total_tuples > 4096 {
            return fail;
        }
    }

    let mut sat_count = 0usize;
    let mut env = BTreeMap::new();
    for mut idx in 0..total_tuples {
        for v in &all_vars {
            let r = (idx % (ring_m as usize)) as i64;
            idx /= ring_m as usize;
            env.insert(v.clone(), r);
        }
        let mut hyps_ok = true;
        for &(hl, hr, hm) in &mod_hyps {
            let (Some(lv), Some(rv)) = (eval_mod(hl, &env, hm), eval_mod(hr, &env, hm)) else {
                return fail;
            };
            if lv != rv {
                hyps_ok = false;
                break;
            }
        }
        if !hyps_ok {
            continue;
        }
        sat_count += 1;
        let (Some(gl), Some(gr)) = (eval_mod(goal_lhs, &env, m), eval_mod(goal_rhs, &env, m)) else {
            return fail;
        };
        if gl != gr {
            return fail;
        }
    }

    if sat_count == 0 {
        return fail; // Anti-vacuity P-I11!
    }

    make_o6_receipt(
        conj,
        &format!("O6g:ModCongruenceRing(mod {m}, ring={ring_m})"),
        total_tuples,
        format!("modulus={m}, ring={ring_m}, tuples_checked={total_tuples}, feasible_residues={sat_count}"),
    )
}

/// Derive `a * b - g * l == 0` whenever hypotheses contain both `gcd(a, b) == g` and `lcm(a, b) == l`
/// (with `a, b` Nat/NonNeg/PosReal, solving e.g. MiniF2F `mathd_numbertheory_100`).
fn derive_gcd_lcm_eq_polys(
    flat_hyps: &[MathPred],
    var_idx: &BTreeMap<String, u16>,
    vars: &[(String, VarDomain)],
) -> Vec<Poly> {
    let is_nonneg_expr = |e: &MathExpr| -> bool {
        match e {
            MathExpr::IntLit(n) => *n >= 0,
            MathExpr::Var(v) => vars.iter().any(|(n, d)| {
                n == v && matches!(d, VarDomain::Nat | VarDomain::PosReal | VarDomain::NonNegReal)
            }),
            _ => false,
        }
    };
    let pair_key = |a: &MathExpr, b: &MathExpr| -> (String, String) {
        let sa = a.format_lean();
        let sb = b.format_lean();
        if sa <= sb { (sa, sb) } else { (sb, sa) }
    };

    let mut gcds: BTreeMap<(String, String), (MathExpr, MathExpr, MathExpr)> = BTreeMap::new();
    let mut lcms: BTreeMap<(String, String), MathExpr> = BTreeMap::new();

    for h in flat_hyps {
        let MathPred::Eq(lhs, rhs) = h else { continue };
        for (fn_side, val_side) in [(lhs, rhs), (rhs, lhs)] {
            match fn_side {
                MathExpr::Gcd(a, b) if is_nonneg_expr(a) && is_nonneg_expr(b) => {
                    gcds.insert(pair_key(a, b), ((**a).clone(), (**b).clone(), val_side.clone()));
                }
                MathExpr::Lcm(a, b) if is_nonneg_expr(a) && is_nonneg_expr(b) => {
                    lcms.insert(pair_key(a, b), val_side.clone());
                }
                _ => {}
            }
        }
    }

    let mut out = Vec::new();
    for (k, (a, b, g)) in gcds {
        if let Some(l) = lcms.get(&k) {
            if let (Some(pa), Some(pb), Some(pg), Some(pl)) = (
                a.to_poly(var_idx),
                b.to_poly(var_idx),
                g.to_poly(var_idx),
                l.to_poly(var_idx),
            ) {
                out.push(pa.mul(&pb).sub(&pg.mul(&pl)));
            }
        }
    }
    out
}

/// Rewrite constant/symbolic non-negative `Sqrt(inner)` subexpressions into fresh `NonNegReal` variables
/// `s_k` accompanied by `s_k^2 == inner`, `s_k >= 0`, and (for `sqrt(a * b)` with `a, b >= 0`) AM-GM
/// `a + b >= 2 * s_k` plus monotonic bounds `b <= s_k <= a` when `b <= a` is given!
/// Normalize large common-base integer powers `b^e` (b>=2, e>=16) into a fresh
/// positive variable `__pow_{b}_{base_e}` times a small residual power.
/// Only rewrites `e >= base_e` with `e - base_e <= 64`; other exponents are
/// left untouched. This keeps `to_poly` (which loops per exponent) tractable
/// for e.g. `2^2023` vs `2^2022` while preserving exact semantics.
pub fn normalize_large_common_base_powers(conj: &Conjecture) -> Conjecture {
    use std::collections::BTreeMap as Map;
    fn collect_expr(e: &MathExpr, m: &mut Map<i64, Vec<u32>>) {
        match e {
            MathExpr::Pow(b, exp) => {
                if let MathExpr::IntLit(bv) = &**b {
                    if *bv >= 2 && *exp >= 16 { m.entry(*bv).or_default().push(*exp); }
                }
                collect_expr(b, m);
            }
            MathExpr::PowExpr(b, ex) => {
                if let (MathExpr::IntLit(bv), MathExpr::IntLit(ev)) = (&**b, &**ex) {
                    if *bv >= 2 && *ev >= 16 && *ev <= u32::MAX as i64 { m.entry(*bv).or_default().push(*ev as u32); }
                }
                collect_expr(b, m); collect_expr(ex, m);
            }
            MathExpr::Neg(a) | MathExpr::Abs(a) | MathExpr::Sqrt(a) | MathExpr::Exp(a) | MathExpr::Ln(a) | MathExpr::Sin(a) | MathExpr::Cos(a) | MathExpr::Fact(a) | MathExpr::Floor(a) | MathExpr::Ceil(a) | MathExpr::NormSq(a) | MathExpr::IsPrime(a) | MathExpr::DivisorSum(a) | MathExpr::DivisorCount(a) | MathExpr::PrimeDivisorSum(a) | MathExpr::RatNum(a) | MathExpr::RatDen(a) => collect_expr(a, m),
            MathExpr::Add(a, b) | MathExpr::Sub(a, b) | MathExpr::Mul(a, b) | MathExpr::Div(a, b) | MathExpr::Mod(a, b) | MathExpr::Gcd(a, b) | MathExpr::Lcm(a, b) | MathExpr::Choose(a, b) | MathExpr::DigitSum(a, b) => { collect_expr(a, m); collect_expr(b, m); }
            MathExpr::SumRange { body, .. } | MathExpr::ProdRange { body, .. } | MathExpr::FilterSum { body, .. } | MathExpr::FilterProd { body, .. } => collect_expr(body, m),
            _ => {}
        }
    }
    fn collect_pred(p: &MathPred, m: &mut Map<i64, Vec<u32>>) {
        match p {
            MathPred::Eq(a, b) | MathPred::Ne(a, b) | MathPred::Le(a, b) | MathPred::Lt(a, b) | MathPred::Ge(a, b) | MathPred::Gt(a, b) => { collect_expr(a, m); collect_expr(b, m); }
            MathPred::And(a, b) | MathPred::Or(a, b) | MathPred::Implies(a, b) => { collect_pred(a, m); collect_pred(b, m); }
            MathPred::Not(a) => collect_pred(a, m),
            _ => {}
        }
    }
    let mut groups: Map<i64, Vec<u32>> = Map::new();
    for h in &conj.hypotheses { collect_pred(h, &mut groups); }
    collect_pred(&conj.goal, &mut groups);
    // base -> base_e
    let mut bases: Map<i64, u32> = Map::new();
    for (b, es) in &groups {
        let large: Vec<u32> = es.iter().copied().filter(|&e| e > 64).collect();
        if large.is_empty() { continue; }
        let min_e = *large.iter().min().unwrap();
        let max_e = *large.iter().max().unwrap();
        let base_e = if max_e - min_e <= 64 { min_e } else { max_e - 64 };
        bases.insert(*b, base_e);
    }
    if bases.is_empty() { return conj.clone(); }
    fn rewrite_expr(e: &MathExpr, bases: &Map<i64, u32>) -> MathExpr {
        let rw_pow = |b: &MathExpr, exp: u32| -> Option<MathExpr> {
            if let MathExpr::IntLit(bv) = b {
                if *bv >= 2 {
                    if let Some(&base_e) = bases.get(bv) {
                        if exp >= base_e && exp - base_e <= 64 {
                            let v = MathExpr::Var(format!("__pow_{bv}_{base_e}"));
                            return Some(if exp == base_e { v } else { MathExpr::Mul(Box::new(MathExpr::Pow(Box::new(MathExpr::IntLit(*bv)), exp - base_e)), Box::new(v)) });
                        }
                    }
                    if exp <= 64 {
                        return Some(MathExpr::Pow(Box::new(MathExpr::IntLit(*bv)), exp));
                    }
                }
            }
            None
        };
        match e {
            MathExpr::Pow(b, exp) => rw_pow(b, *exp).unwrap_or_else(|| MathExpr::Pow(Box::new(rewrite_expr(b, bases)), *exp)),
            MathExpr::PowExpr(b, ex) => {
                if let MathExpr::IntLit(ev) = &**ex {
                    if *ev >= 0 && *ev <= u32::MAX as i64 {
                        if let Some(r) = rw_pow(b, *ev as u32) { return r; }
                    }
                }
                MathExpr::PowExpr(Box::new(rewrite_expr(b, bases)), Box::new(rewrite_expr(ex, bases)))
            }
            MathExpr::Neg(a) => MathExpr::Neg(Box::new(rewrite_expr(a, bases))),
            MathExpr::Add(a, b) => MathExpr::Add(Box::new(rewrite_expr(a, bases)), Box::new(rewrite_expr(b, bases))),
            MathExpr::Sub(a, b) => MathExpr::Sub(Box::new(rewrite_expr(a, bases)), Box::new(rewrite_expr(b, bases))),
            MathExpr::Mul(a, b) => MathExpr::Mul(Box::new(rewrite_expr(a, bases)), Box::new(rewrite_expr(b, bases))),
            MathExpr::Div(a, b) => MathExpr::Div(Box::new(rewrite_expr(a, bases)), Box::new(rewrite_expr(b, bases))),
            MathExpr::Mod(a, b) => MathExpr::Mod(Box::new(rewrite_expr(a, bases)), Box::new(rewrite_expr(b, bases))),
            MathExpr::Abs(a) => MathExpr::Abs(Box::new(rewrite_expr(a, bases))),
            MathExpr::Sqrt(a) => MathExpr::Sqrt(Box::new(rewrite_expr(a, bases))),
            MathExpr::Exp(a) => MathExpr::Exp(Box::new(rewrite_expr(a, bases))),
            MathExpr::Ln(a) => MathExpr::Ln(Box::new(rewrite_expr(a, bases))),
            MathExpr::Sin(a) => MathExpr::Sin(Box::new(rewrite_expr(a, bases))),
            MathExpr::Cos(a) => MathExpr::Cos(Box::new(rewrite_expr(a, bases))),
            MathExpr::Fact(a) => MathExpr::Fact(Box::new(rewrite_expr(a, bases))),
            MathExpr::Floor(a) => MathExpr::Floor(Box::new(rewrite_expr(a, bases))),
            MathExpr::Ceil(a) => MathExpr::Ceil(Box::new(rewrite_expr(a, bases))),
            MathExpr::NormSq(a) => MathExpr::NormSq(Box::new(rewrite_expr(a, bases))),
            MathExpr::IsPrime(a) => MathExpr::IsPrime(Box::new(rewrite_expr(a, bases))),
            MathExpr::DigitSum(a, b) => MathExpr::DigitSum(Box::new(rewrite_expr(a, bases)), Box::new(rewrite_expr(b, bases))),
            MathExpr::RatNum(a) => MathExpr::RatNum(Box::new(rewrite_expr(a, bases))),
            MathExpr::RatDen(a) => MathExpr::RatDen(Box::new(rewrite_expr(a, bases))),
            MathExpr::Gcd(a, b) => MathExpr::Gcd(Box::new(rewrite_expr(a, bases)), Box::new(rewrite_expr(b, bases))),
            MathExpr::Lcm(a, b) => MathExpr::Lcm(Box::new(rewrite_expr(a, bases)), Box::new(rewrite_expr(b, bases))),
            MathExpr::Choose(a, b) => MathExpr::Choose(Box::new(rewrite_expr(a, bases)), Box::new(rewrite_expr(b, bases))),
            MathExpr::DivisorSum(a) => MathExpr::DivisorSum(Box::new(rewrite_expr(a, bases))),
            MathExpr::DivisorCount(a) => MathExpr::DivisorCount(Box::new(rewrite_expr(a, bases))),
            MathExpr::PrimeDivisorSum(a) => MathExpr::PrimeDivisorSum(Box::new(rewrite_expr(a, bases))),
            other => other.clone(),
        }
    }
    fn rewrite_pred(p: &MathPred, bases: &Map<i64, u32>) -> MathPred {
        match p {
            MathPred::Eq(a, b) => MathPred::Eq(rewrite_expr(a, bases), rewrite_expr(b, bases)),
            MathPred::Ne(a, b) => MathPred::Ne(rewrite_expr(a, bases), rewrite_expr(b, bases)),
            MathPred::Le(a, b) => MathPred::Le(rewrite_expr(a, bases), rewrite_expr(b, bases)),
            MathPred::Lt(a, b) => MathPred::Lt(rewrite_expr(a, bases), rewrite_expr(b, bases)),
            MathPred::Ge(a, b) => MathPred::Ge(rewrite_expr(a, bases), rewrite_expr(b, bases)),
            MathPred::Gt(a, b) => MathPred::Gt(rewrite_expr(a, bases), rewrite_expr(b, bases)),
            MathPred::And(a, b) => MathPred::And(Box::new(rewrite_pred(a, bases)), Box::new(rewrite_pred(b, bases))),
            MathPred::Or(a, b) => MathPred::Or(Box::new(rewrite_pred(a, bases)), Box::new(rewrite_pred(b, bases))),
            MathPred::Implies(a, b) => MathPred::Implies(Box::new(rewrite_pred(a, bases)), Box::new(rewrite_pred(b, bases))),
            MathPred::Not(a) => MathPred::Not(Box::new(rewrite_pred(a, bases))),
            other => other.clone(),
        }
    }
    let mut out = conj.clone();
    out.hypotheses = out.hypotheses.iter().map(|h| rewrite_pred(h, &bases)).collect();
    out.goal = rewrite_pred(&out.goal, &bases);
    for (b, base_e) in &bases {
        let name = format!("__pow_{b}_{base_e}");
        if !out.vars.iter().any(|(v, _)| v == &name) { out.vars.push((name, VarDomain::PosReal)); }
    }
    out
}

pub fn eliminate_sqrt_subexprs(conj: &Conjecture) -> Conjecture {
    fn odd_half_exp(b: &MathExpr, empty: &BTreeMap<String, BigRat>) -> Option<u32> {
        let ex = b.eval_exact(empty)?;
        if ex.den().to_u64() == Some(2) {
            if let Some(k) = ex.num().to_i64() {
                if (1..=15).contains(&k) && k % 2 == 1 {
                    return Some(k as u32);
                }
            }
        }
        None
    }

    fn has_sqrt_expr(e: &MathExpr) -> bool {
        match e {
            MathExpr::Sqrt(_) => true,
            MathExpr::PowExpr(a, b) => {
                if odd_half_exp(b, &BTreeMap::new()).is_some() {
                    return true;
                }
                has_sqrt_expr(a) || has_sqrt_expr(b)
            }
            MathExpr::Neg(a) | MathExpr::Abs(a) | MathExpr::Exp(a) | MathExpr::Ln(a)
            | MathExpr::Sin(a) | MathExpr::Cos(a) | MathExpr::Floor(a) | MathExpr::Fact(a)
            | MathExpr::RatNum(a) | MathExpr::RatDen(a)
            | MathExpr::Pow(a, _) => has_sqrt_expr(a),
            MathExpr::Add(a, b) | MathExpr::Sub(a, b) | MathExpr::Mul(a, b) | MathExpr::Div(a, b)
            | MathExpr::Mod(a, b) | MathExpr::Gcd(a, b)
            | MathExpr::Lcm(a, b) | MathExpr::Choose(a, b) => has_sqrt_expr(a) || has_sqrt_expr(b),
            _ => false,
        }
    }
    fn has_sqrt_pred(p: &MathPred) -> bool {
        match p {
            MathPred::Eq(a, b) | MathPred::Ne(a, b) | MathPred::Le(a, b)
            | MathPred::Lt(a, b) | MathPred::Ge(a, b) | MathPred::Gt(a, b) => has_sqrt_expr(a) || has_sqrt_expr(b),
            MathPred::And(a, b) | MathPred::Or(a, b) | MathPred::Implies(a, b) => has_sqrt_pred(a) || has_sqrt_pred(b),
            MathPred::Not(a) => has_sqrt_pred(a),
            MathPred::True | MathPred::False => false,
        }
    }
    if !has_sqrt_pred(&conj.goal) && !conj.hypotheses.iter().any(has_sqrt_pred) {
        return conj.clone();
    }

    // Collect variables known non-negative from domains/hypotheses AND expressions proven positive
    // by `sqrt(e) == sqrt(c)` (with `c > 0`, since `Real.sqrt(e) = 0` for `e <= 0` contradicts `sqrt(c) > 0`!).
    let mut nonneg_vars: Vec<String> = Vec::new();
    for (v, d) in &conj.vars {
        if matches!(d, VarDomain::Nat | VarDomain::NonNegReal | VarDomain::PosReal | VarDomain::UnitInterval) {
            nonneg_vars.push(v.clone());
        }
    }
    let empty = BTreeMap::new();
    let mut pos_sqrt_keys: Vec<String> = Vec::new();
    fn collect_sqrt_ctx(p: &MathPred, nonneg_vars: &mut Vec<String>, pos_keys: &mut Vec<String>, empty: &BTreeMap<String, BigRat>) {
        match p {
            MathPred::And(a, b) => {
                collect_sqrt_ctx(a, nonneg_vars, pos_keys, empty);
                collect_sqrt_ctx(b, nonneg_vars, pos_keys, empty);
            }
            MathPred::Ge(MathExpr::Var(v), MathExpr::IntLit(c))
            | MathPred::Gt(MathExpr::Var(v), MathExpr::IntLit(c))
            | MathPred::Le(MathExpr::IntLit(c), MathExpr::Var(v))
            | MathPred::Lt(MathExpr::IntLit(c), MathExpr::Var(v))
                if *c >= 0 =>
            {
                if !nonneg_vars.contains(v) {
                    nonneg_vars.push(v.clone());
                }
            }
            MathPred::Eq(a, b) => {
                for (lhs, rhs) in [(a, b), (b, a)] {
                    if let MathExpr::Sqrt(inner) = lhs {
                        // `sqrt(inner) == c` (`c > 0`) or `sqrt(inner) == sqrt(c)` (`c > 0`) implies `inner > 0`!
                        let rhs_pos = match rhs {
                            MathExpr::Sqrt(rc) => rc.eval_exact(empty).map(|v| v.is_pos()).unwrap_or(false),
                            other => other.eval_exact(empty).map(|v| v.is_pos()).unwrap_or(false),
                        };
                        if rhs_pos {
                            let k = inner.format_lean();
                            if !pos_keys.contains(&k) {
                                pos_keys.push(k);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    for h in &conj.hypotheses {
        collect_sqrt_ctx(h, &mut nonneg_vars, &mut pos_sqrt_keys, &empty);
    }

    fn expr_is_nonneg_sym(e: &MathExpr, nonneg_vars: &[String], empty: &BTreeMap<String, BigRat>) -> bool {
        if let Some(val) = e.eval_exact(empty) {
            return !val.is_neg();
        }
        match e {
            MathExpr::Var(v) => nonneg_vars.iter().any(|nv| nv == v),
            MathExpr::Add(a, b) | MathExpr::Mul(a, b) | MathExpr::Div(a, b) => {
                expr_is_nonneg_sym(a, nonneg_vars, empty) && expr_is_nonneg_sym(b, nonneg_vars, empty)
            }
            // Exact BigRat nonnegativity for `A - sqrt(C)` and `A - B * sqrt(C)` (e.g. `52 - 6*sqrt(43) >= 0`).
            MathExpr::Sub(p, q) => {
                if let Some(av) = p.eval_exact(empty) {
                    if !av.is_neg() {
                        let a2 = av.clone() * av;
                        match q.as_ref() {
                            MathExpr::Sqrt(c) => {
                                if let Some(cv) = c.eval_exact(empty) {
                                    return !cv.is_neg() && a2 >= cv;
                                }
                            }
                            MathExpr::Mul(lhs, rhs) => {
                                let pair = match (lhs.as_ref(), rhs.as_ref()) {
                                    (b, MathExpr::Sqrt(c)) | (MathExpr::Sqrt(c), b) => {
                                        Some((b.eval_exact(empty), c.eval_exact(empty)))
                                    }
                                    _ => None,
                                };
                                if let Some((Some(bv), Some(cv))) = pair {
                                    if !bv.is_neg() && !cv.is_neg() {
                                        let b2c = bv.clone() * bv * cv;
                                        return a2 >= b2c;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                false
            }
            MathExpr::Pow(a, k) => k % 2 == 0 || expr_is_nonneg_sym(a, nonneg_vars, empty),
            MathExpr::Abs(_) | MathExpr::Sqrt(_) => true,
            _ => false,
        }
    }

    let mut map: BTreeMap<String, (String, MathExpr)> = BTreeMap::new();
    fn rw_expr(
        e: &MathExpr,
        map: &mut BTreeMap<String, (String, MathExpr)>,
        empty: &BTreeMap<String, BigRat>,
        nonneg_vars: &[String],
        pos_keys: &[String],
    ) -> MathExpr {
        match e {
            MathExpr::Sqrt(inner) => {
                let raw_nonneg = expr_is_nonneg_sym(inner, nonneg_vars, empty);
                let inner_rw = rw_expr(inner, map, empty, nonneg_vars, pos_keys);
                let key = inner_rw.format_lean();
                let ok_nonneg = raw_nonneg
                    || expr_is_nonneg_sym(&inner_rw, nonneg_vars, empty)
                    || pos_keys.iter().any(|pk| pk == &key);
                if ok_nonneg {
                    let vname = if let Some((vn, _)) = map.get(&key) {
                        vn.clone()
                    } else {
                        let vn = format!("__sqrt_{}", map.len());
                        map.insert(key, (vn.clone(), inner_rw));
                        vn
                    };
                    return MathExpr::Var(vname);
                }
                MathExpr::Sqrt(Box::new(inner_rw))
            }
            MathExpr::Neg(a) => MathExpr::Neg(Box::new(rw_expr(a, map, empty, nonneg_vars, pos_keys))),
            MathExpr::Add(a, b) => MathExpr::Add(
                Box::new(rw_expr(a, map, empty, nonneg_vars, pos_keys)),
                Box::new(rw_expr(b, map, empty, nonneg_vars, pos_keys)),
            ),
            MathExpr::Sub(a, b) => MathExpr::Sub(
                Box::new(rw_expr(a, map, empty, nonneg_vars, pos_keys)),
                Box::new(rw_expr(b, map, empty, nonneg_vars, pos_keys)),
            ),
            MathExpr::Mul(a, b) => MathExpr::Mul(
                Box::new(rw_expr(a, map, empty, nonneg_vars, pos_keys)),
                Box::new(rw_expr(b, map, empty, nonneg_vars, pos_keys)),
            ),
            MathExpr::Div(a, b) => MathExpr::Div(
                Box::new(rw_expr(a, map, empty, nonneg_vars, pos_keys)),
                Box::new(rw_expr(b, map, empty, nonneg_vars, pos_keys)),
            ),
            MathExpr::Pow(a, k) => MathExpr::Pow(Box::new(rw_expr(a, map, empty, nonneg_vars, pos_keys)), *k),
            MathExpr::PowExpr(a, b) => {
                if let Some(k) = odd_half_exp(b, empty) {
                    let raw_nonneg = expr_is_nonneg_sym(a, nonneg_vars, empty);
                    let a_rw = rw_expr(a, map, empty, nonneg_vars, pos_keys);
                    let key = a_rw.format_lean();
                    let ok_nonneg = raw_nonneg
                        || expr_is_nonneg_sym(&a_rw, nonneg_vars, empty)
                        || pos_keys.iter().any(|pk| pk == &key);
                    if ok_nonneg {
                        let vname = if let Some((vn, _)) = map.get(&key) {
                            vn.clone()
                        } else {
                            let vn = format!("__sqrt_{}", map.len());
                            map.insert(key, (vn.clone(), a_rw.clone()));
                            vn
                        };
                        let sqrt_v = MathExpr::Var(vname);
                        let m = (k - 1) / 2;
                        return match m {
                            0 => sqrt_v,
                            1 => MathExpr::Mul(Box::new(a_rw), Box::new(sqrt_v)),
                            _ => MathExpr::Mul(
                                Box::new(MathExpr::Pow(Box::new(a_rw), m)),
                                Box::new(sqrt_v),
                            ),
                        };
                    }
                }
                MathExpr::PowExpr(
                    Box::new(rw_expr(a, map, empty, nonneg_vars, pos_keys)),
                    Box::new(rw_expr(b, map, empty, nonneg_vars, pos_keys)),
                )
            }
            MathExpr::Abs(a) => MathExpr::Abs(Box::new(rw_expr(a, map, empty, nonneg_vars, pos_keys))),
            other => other.clone(),
        }
    }
    fn rw_pred(
        p: &MathPred,
        map: &mut BTreeMap<String, (String, MathExpr)>,
        empty: &BTreeMap<String, BigRat>,
        nonneg_vars: &[String],
        pos_keys: &[String],
    ) -> MathPred {
        match p {
            MathPred::Eq(a, b) => MathPred::Eq(
                rw_expr(a, map, empty, nonneg_vars, pos_keys),
                rw_expr(b, map, empty, nonneg_vars, pos_keys),
            ),
            MathPred::Ne(a, b) => MathPred::Ne(
                rw_expr(a, map, empty, nonneg_vars, pos_keys),
                rw_expr(b, map, empty, nonneg_vars, pos_keys),
            ),
            MathPred::Le(a, b) => MathPred::Le(
                rw_expr(a, map, empty, nonneg_vars, pos_keys),
                rw_expr(b, map, empty, nonneg_vars, pos_keys),
            ),
            MathPred::Lt(a, b) => MathPred::Lt(
                rw_expr(a, map, empty, nonneg_vars, pos_keys),
                rw_expr(b, map, empty, nonneg_vars, pos_keys),
            ),
            MathPred::Ge(a, b) => MathPred::Ge(
                rw_expr(a, map, empty, nonneg_vars, pos_keys),
                rw_expr(b, map, empty, nonneg_vars, pos_keys),
            ),
            MathPred::Gt(a, b) => MathPred::Gt(
                rw_expr(a, map, empty, nonneg_vars, pos_keys),
                rw_expr(b, map, empty, nonneg_vars, pos_keys),
            ),
            MathPred::And(a, b) => MathPred::And(
                Box::new(rw_pred(a, map, empty, nonneg_vars, pos_keys)),
                Box::new(rw_pred(b, map, empty, nonneg_vars, pos_keys)),
            ),
            other => other.clone(),
        }
    }

    let mut out = conj.clone();
    out.goal = rw_pred(&out.goal, &mut map, &empty, &nonneg_vars, &pos_sqrt_keys);
    out.hypotheses = out
        .hypotheses
        .iter()
        .map(|h| rw_pred(h, &mut map, &empty, &nonneg_vars, &pos_sqrt_keys))
        .collect();
    let mut flat_orig: Vec<MathPred> = Vec::new();
    fn push_flat_sq(p: &MathPred, out: &mut Vec<MathPred>) {
        match p {
            MathPred::And(a, b) => {
                push_flat_sq(a, out);
                push_flat_sq(b, out);
            }
            other => out.push(other.clone()),
        }
    }
    for h in &conj.hypotheses {
        push_flat_sq(h, &mut flat_orig);
    }

    for (_k, (vname, inner)) in map {
        out.vars.push((vname.clone(), VarDomain::NonNegReal));
        if let MathExpr::Mul(fa, fb) = &inner {
            if expr_is_nonneg_sym(fa, &nonneg_vars, &empty)
                && expr_is_nonneg_sym(fb, &nonneg_vars, &empty)
            {
                // AM-GM: `a >= 0, b >= 0 => a + b >= 2 * sqrt(a * b)`
                out.hypotheses.push(MathPred::Ge(
                    MathExpr::Add(fa.clone(), fb.clone()),
                    MathExpr::Mul(
                        Box::new(MathExpr::IntLit(2)),
                        Box::new(MathExpr::Var(vname.clone())),
                    ),
                ));
                // Monotonicity: if `b <= a` (or `b < a`), then `b <= sqrt(a * b) <= a`!
                let ka = fa.format_lean();
                let kb = fb.format_lean();
                let b_le_a = flat_orig.iter().any(|h| match h {
                    MathPred::Le(x, y) | MathPred::Lt(x, y) => {
                        x.format_lean() == kb && y.format_lean() == ka
                    }
                    MathPred::Ge(x, y) | MathPred::Gt(x, y) => {
                        x.format_lean() == ka && y.format_lean() == kb
                    }
                    _ => false,
                });
                let a_le_b = flat_orig.iter().any(|h| match h {
                    MathPred::Le(x, y) | MathPred::Lt(x, y) => {
                        x.format_lean() == ka && y.format_lean() == kb
                    }
                    MathPred::Ge(x, y) | MathPred::Gt(x, y) => {
                        x.format_lean() == kb && y.format_lean() == ka
                    }
                    _ => false,
                });
                if b_le_a {
                    out.hypotheses.push(MathPred::Ge(MathExpr::Var(vname.clone()), (**fb).clone()));
                    out.hypotheses.push(MathPred::Ge((**fa).clone(), MathExpr::Var(vname.clone())));
                }
                if a_le_b {
                    out.hypotheses.push(MathPred::Ge(MathExpr::Var(vname.clone()), (**fa).clone()));
                    out.hypotheses.push(MathPred::Ge((**fb).clone(), MathExpr::Var(vname.clone())));
                }
            }
        }
        out.hypotheses.push(MathPred::Eq(MathExpr::Pow(Box::new(MathExpr::Var(vname.clone())), 2), inner));
        out.hypotheses.push(MathPred::Ge(MathExpr::Var(vname), MathExpr::IntLit(0)));
    }
    out
}

/// `O6i`: Symbolic `ln` Homomorphism Normalization -> `T12 FieldSimp` + `O4b` Gröbner!
///
/// Rewrites `ln(n)` via prime factorization (`ln(27) -> 3*ln(3)`, `ln(16) -> 4*ln(2)`, `ln(64) -> 6*ln(2)`),
/// `ln(a * b) -> ln(a) + ln(b)`, `ln(a / b) -> ln(a) - ln(b)`, `ln(a^k) -> k*ln(a)`, lifts positive
/// product equalities `x * y == c` (`c >= 2`) to `ln(x) + ln(y) == ln(c)`, and solves algebraically!
pub fn prove_log_algebraic(conj: &Conjecture) -> NumberProofResult {
    let fail = NumberProofResult {
        proved: false,
        method: "O6i:log_algebraic_unsolved".into(),
        steps_checked: 0,
        witness: None,
        receipt: None,
    };
    fn has_ln_expr(e: &MathExpr) -> bool {
        match e {
            MathExpr::Ln(_) => true,
            MathExpr::Neg(a) | MathExpr::Abs(a) | MathExpr::Sqrt(a) | MathExpr::Exp(a) | MathExpr::Pow(a, _) => has_ln_expr(a),
            MathExpr::Add(a, b) | MathExpr::Sub(a, b) | MathExpr::Mul(a, b) | MathExpr::Div(a, b) | MathExpr::PowExpr(a, b) => has_ln_expr(a) || has_ln_expr(b),
            MathExpr::SumRange { body, .. } | MathExpr::ProdRange { body, .. } => has_ln_expr(body),
            _ => false,
        }
    }
    fn has_ln_pred(p: &MathPred) -> bool {
        match p {
            MathPred::Eq(a, b) | MathPred::Ne(a, b) | MathPred::Le(a, b) | MathPred::Lt(a, b) | MathPred::Ge(a, b) | MathPred::Gt(a, b) => has_ln_expr(a) || has_ln_expr(b),
            MathPred::And(a, b) | MathPred::Or(a, b) | MathPred::Implies(a, b) => has_ln_pred(a) || has_ln_pred(b),
            MathPred::Not(a) => has_ln_pred(a),
            _ => false,
        }
    }
    if !has_ln_pred(&conj.goal) && !conj.hypotheses.iter().any(has_ln_pred) {
        return fail;
    }

    fn prime_factor_log(mut n: i64, atoms: &mut BTreeMap<String, (String, bool)>) -> MathExpr {
        if n <= 1 {
            return MathExpr::IntLit(0);
        }
        let mut terms: Vec<MathExpr> = Vec::new();
        let mut d = 2i64;
        while d * d <= n && d <= 1000 {
            let mut cnt = 0i64;
            while n % d == 0 {
                n /= d;
                cnt += 1;
            }
            if cnt > 0 {
                let key = format!("const_{d}");
                let vname = if let Some((vn, _)) = atoms.get(&key) {
                    vn.clone()
                } else {
                    let vn = format!("__ln_{}", atoms.len());
                    atoms.insert(key, (vn.clone(), true)); // ln(p) > 0 for prime p >= 2!
                    vn
                };
                let term = if cnt == 1 {
                    MathExpr::Var(vname)
                } else {
                    MathExpr::Mul(Box::new(MathExpr::IntLit(cnt)), Box::new(MathExpr::Var(vname)))
                };
                terms.push(term);
            }
            d += if d == 2 { 1 } else { 2 };
        }
        if n > 1 {
            let key = format!("const_{n}");
            let vname = if let Some((vn, _)) = atoms.get(&key) {
                vn.clone()
            } else {
                let vn = format!("__ln_{}", atoms.len());
                atoms.insert(key, (vn.clone(), true));
                vn
            };
            terms.push(MathExpr::Var(vname));
        }
        let mut it = terms.into_iter();
        let first = it.next().unwrap_or(MathExpr::IntLit(0));
        it.fold(first, |acc, t| MathExpr::Add(Box::new(acc), Box::new(t)))
    }

    fn lower_ln_arg(
        arg: &MathExpr,
        atoms: &mut BTreeMap<String, (String, bool)>,
        ne1_vars: &[String],
        ne0_vars: &[String],
    ) -> Option<MathExpr> {
        if let Some(c) = eval_const_i64(arg) {
            if c >= 1 {
                return Some(prime_factor_log(c, atoms));
            }
            return None;
        }
        match arg {
            // Soundness: `ln(a * b) = ln(a) + ln(b)` and `ln(a / b) = ln(a) - ln(b)` hold ONLY
            // when both `a != 0` and `b != 0` (`Real.log 0 = 0` in Lean 4 Mathlib!).
            MathExpr::Mul(a, b) => {
                if is_known_nonzero_log_arg(a, ne0_vars) && is_known_nonzero_log_arg(b, ne0_vars) {
                    Some(MathExpr::Add(
                        Box::new(lower_ln_arg(a, atoms, ne1_vars, ne0_vars)?),
                        Box::new(lower_ln_arg(b, atoms, ne1_vars, ne0_vars)?),
                    ))
                } else {
                    None
                }
            }
            MathExpr::Div(a, b) => {
                if is_known_nonzero_log_arg(a, ne0_vars) && is_known_nonzero_log_arg(b, ne0_vars) {
                    Some(MathExpr::Sub(
                        Box::new(lower_ln_arg(a, atoms, ne1_vars, ne0_vars)?),
                        Box::new(lower_ln_arg(b, atoms, ne1_vars, ne0_vars)?),
                    ))
                } else {
                    None
                }
            }
            MathExpr::Pow(a, k) => Some(MathExpr::Mul(
                Box::new(MathExpr::IntLit(*k as i64)),
                Box::new(lower_ln_arg(a, atoms, ne1_vars, ne0_vars)?),
            )),
            MathExpr::PowExpr(a, exp) => {
                let k = eval_const_i64(exp)?;
                if k >= 0 {
                    Some(MathExpr::Mul(
                        Box::new(MathExpr::IntLit(k)),
                        Box::new(lower_ln_arg(a, atoms, ne1_vars, ne0_vars)?),
                    ))
                } else {
                    None
                }
            }
            MathExpr::Var(v) => {
                let key = format!("var_{v}");
                let is_nz = ne1_vars.iter().any(|nv| nv == v);
                let vname = if let Some((vn, prev_nz)) = atoms.get_mut(&key) {
                    if is_nz { *prev_nz = true; }
                    vn.clone()
                } else {
                    let vn = format!("__ln_{}", atoms.len());
                    atoms.insert(key, (vn.clone(), is_nz));
                    vn
                };
                Some(MathExpr::Var(vname))
            }
            _ => None,
        }
    }

    fn lower_expr_ln(
        e: &MathExpr,
        atoms: &mut BTreeMap<String, (String, bool)>,
        ne1_vars: &[String],
        ne0_vars: &[String],
    ) -> Option<MathExpr> {
        Some(match e {
            MathExpr::Ln(inner) => lower_ln_arg(inner, atoms, ne1_vars, ne0_vars)?,
            MathExpr::Neg(a) => MathExpr::Neg(Box::new(lower_expr_ln(a, atoms, ne1_vars, ne0_vars)?)),
            MathExpr::Add(a, b) => MathExpr::Add(Box::new(lower_expr_ln(a, atoms, ne1_vars, ne0_vars)?), Box::new(lower_expr_ln(b, atoms, ne1_vars, ne0_vars)?)),
            MathExpr::Sub(a, b) => MathExpr::Sub(Box::new(lower_expr_ln(a, atoms, ne1_vars, ne0_vars)?), Box::new(lower_expr_ln(b, atoms, ne1_vars, ne0_vars)?)),
            MathExpr::Mul(a, b) => MathExpr::Mul(Box::new(lower_expr_ln(a, atoms, ne1_vars, ne0_vars)?), Box::new(lower_expr_ln(b, atoms, ne1_vars, ne0_vars)?)),
            MathExpr::Div(a, b) => MathExpr::Div(Box::new(lower_expr_ln(a, atoms, ne1_vars, ne0_vars)?), Box::new(lower_expr_ln(b, atoms, ne1_vars, ne0_vars)?)),
            MathExpr::Pow(a, k) => MathExpr::Pow(Box::new(lower_expr_ln(a, atoms, ne1_vars, ne0_vars)?), *k),
            MathExpr::SumRange { var, lo, hi, body } if *lo <= *hi && (*hi - *lo) <= 128 => {
                // Expand bounded `SumRange` over log ratios `c_k * (v_num / v_den)` and combine exact `BigRat` sums!
                fn as_scaled_var(e: &MathExpr) -> Option<(BigRat, String)> {
                    let empty = BTreeMap::new();
                    match e {
                        MathExpr::Var(v) => Some((BigRat::one(), v.clone())),
                        MathExpr::Mul(a, b) => {
                            if let Some(ca) = a.eval_exact(&empty) {
                                let (cb, v) = as_scaled_var(b)?;
                                Some((ca * cb, v))
                            } else if let Some(cb) = b.eval_exact(&empty) {
                                let (ca, v) = as_scaled_var(a)?;
                                Some((ca * cb, v))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                }
                let n_terms = (*hi - *lo + 1) as usize;
                let mut ratio_key: Option<(String, String)> = None;
                let mut ratio_sum = BigRat::zero();
                let mut all_ratio = true;
                let mut lowered_terms: Vec<MathExpr> = Vec::with_capacity(n_terms.min(25));
                for k in *lo..=*hi {
                    let sub_e = body.substitute(var, &MathExpr::IntLit(k));
                    let lt = lower_expr_ln(&sub_e, atoms, ne1_vars, ne0_vars)?;
                    if all_ratio {
                        let mut matched = false;
                        if let MathExpr::Div(num, den) = &lt {
                            if let (Some((cn, vn)), Some((cd, vd))) = (as_scaled_var(num), as_scaled_var(den)) {
                                if !cd.is_zero() {
                                    if let Ok(q) = cn / cd {
                                        let key = (vn, vd);
                                        if ratio_key.is_none() || ratio_key.as_ref() == Some(&key) {
                                            ratio_key = Some(key);
                                            ratio_sum = ratio_sum + q;
                                            matched = true;
                                        }
                                    }
                                }
                            }
                        }
                        if !matched {
                            all_ratio = false;
                            if n_terms > 24 {
                                return None; // Too many non-uniform terms -> fail closed cleanly!
                            }
                        }
                    }
                    if n_terms <= 24 {
                        lowered_terms.push(lt);
                    }
                }
                if all_ratio {
                    if let Some((vn, vd)) = ratio_key {
                        let rn = ratio_sum.num().to_i64()?;
                        let rd = i64::try_from(ratio_sum.den().to_u64()?).ok()?;
                        return Some(MathExpr::Div(
                            Box::new(MathExpr::Mul(Box::new(MathExpr::RatLit(rn, rd)), Box::new(MathExpr::Var(vn)))),
                            Box::new(MathExpr::Var(vd)),
                        ));
                    }
                }
                if n_terms <= 24 && lowered_terms.len() == n_terms {
                    let mut it = lowered_terms.into_iter();
                    let first = it.next().unwrap_or(MathExpr::IntLit(0));
                    it.fold(first, |acc, t| MathExpr::Add(Box::new(acc), Box::new(t)))
                } else {
                    return None;
                }
            }
            other => other.clone(),
        })
    }

    // Collect vars known != 1 (so `ln(v) != 0` when `v > 0` or `v != 1` and `v != -1`, or denominator in log eq!)
    let mut flat_hyps = Vec::new();
    fn push_flat_l(p: &MathPred, out: &mut Vec<MathPred>) {
        match p {
            MathPred::And(a, b) => { push_flat_l(a, out); push_flat_l(b, out); }
            other => out.push(other.clone()),
        }
    }
    for h in &conj.hypotheses {
        push_flat_l(h, &mut flat_hyps);
    }

    // Check which variables satisfy `v != 1` or `v > 0`
    let mut ne1_vars: Vec<String> = Vec::new();
    let mut pos_vars: Vec<String> = Vec::new();
    let mut ne0_vars: Vec<String> = Vec::new();
    for (v, d) in &conj.vars {
        if *d == VarDomain::PosReal {
            if !pos_vars.contains(v) {
                pos_vars.push(v.clone());
            }
            if !ne0_vars.contains(v) {
                ne0_vars.push(v.clone());
            }
        }
    }
    for h in &flat_hyps {
        match h {
            MathPred::Ne(MathExpr::Var(v), MathExpr::IntLit(1))
            | MathPred::Ne(MathExpr::IntLit(1), MathExpr::Var(v)) => {
                if !ne1_vars.contains(v) { ne1_vars.push(v.clone()); }
            }
            MathPred::Ne(MathExpr::Var(v), MathExpr::IntLit(0))
            | MathPred::Ne(MathExpr::IntLit(0), MathExpr::Var(v))
            | MathPred::Lt(MathExpr::Var(v), MathExpr::IntLit(0))
            | MathPred::Gt(MathExpr::IntLit(0), MathExpr::Var(v)) => {
                if !ne0_vars.contains(v) { ne0_vars.push(v.clone()); }
            }
            MathPred::Eq(MathExpr::Var(v), MathExpr::IntLit(c))
            | MathPred::Eq(MathExpr::IntLit(c), MathExpr::Var(v)) if *c != 0 => {
                if !ne0_vars.contains(v) { ne0_vars.push(v.clone()); }
            }
            MathPred::Gt(MathExpr::Var(v), MathExpr::IntLit(c))
            | MathPred::Lt(MathExpr::IntLit(c), MathExpr::Var(v))
                if *c >= 0 =>
            {
                if !pos_vars.contains(v) { pos_vars.push(v.clone()); }
                if !ne0_vars.contains(v) { ne0_vars.push(v.clone()); }
            }
            MathPred::Eq(MathExpr::Mul(a, b), rhs) | MathPred::Eq(rhs, MathExpr::Mul(a, b)) => {
                // In an integral domain, `a * b == c` with `c != 0` implies every multiplicative factor is nonzero!
                if let Some(c) = eval_const_i64(rhs) {
                    if c != 0 {
                        fn collect_mul_vars(e: &MathExpr, out: &mut Vec<String>) {
                            match e {
                                MathExpr::Var(v) => {
                                    if !out.contains(v) { out.push(v.clone()); }
                                }
                                MathExpr::Mul(x, y) => {
                                    collect_mul_vars(x, out);
                                    collect_mul_vars(y, out);
                                }
                                MathExpr::Pow(x, k) if *k >= 1 => collect_mul_vars(x, out),
                                _ => {}
                            }
                        }
                        collect_mul_vars(a, &mut ne0_vars);
                        collect_mul_vars(b, &mut ne0_vars);
                    }
                }
            }
            _ => {}
        }
    }

    fn is_strictly_pos_mul_expr(e: &MathExpr, pos_vars: &[String]) -> bool {
        if let Some(c) = eval_const_i64(e) {
            return c >= 1;
        }
        match e {
            MathExpr::Var(v) => pos_vars.iter().any(|pv| pv == v),
            MathExpr::Mul(a, b) | MathExpr::Div(a, b) => {
                is_strictly_pos_mul_expr(a, pos_vars) && is_strictly_pos_mul_expr(b, pos_vars)
            }
            MathExpr::Pow(a, _) => is_strictly_pos_mul_expr(a, pos_vars),
            _ => false,
        }
    }

    /// Whether `e` is provably nonzero under the known-nonzero variable facts `ne0_vars`:
    /// nonzero constant, variable in `ne0_vars`, or recursive `Mul`/`Div`/`Pow`/`PowExpr` of nonzero args.
    fn is_known_nonzero_log_arg(e: &MathExpr, ne0_vars: &[String]) -> bool {
        if let Some(c) = eval_const_i64(e) {
            return c != 0;
        }
        match e {
            MathExpr::Var(v) => ne0_vars.iter().any(|nv| nv == v),
            MathExpr::Mul(a, b) | MathExpr::Div(a, b) => {
                is_known_nonzero_log_arg(a, ne0_vars) && is_known_nonzero_log_arg(b, ne0_vars)
            }
            MathExpr::Pow(a, _) | MathExpr::Neg(a) | MathExpr::PowExpr(a, _) => {
                is_known_nonzero_log_arg(a, ne0_vars)
            }
            _ => false,
        }
    }

    let mut atoms: BTreeMap<String, (String, bool)> = BTreeMap::new();
    let MathPred::Eq(ga, gb) = &conj.goal else { return fail };
    let (nga, ngb) = if has_ln_pred(&conj.goal) {
        let (Some(a), Some(b)) = (lower_expr_ln(ga, &mut atoms, &ne1_vars, &ne0_vars), lower_expr_ln(gb, &mut atoms, &ne1_vars, &ne0_vars)) else {
            return fail;
        };
        (a, b)
    } else if is_strictly_pos_mul_expr(ga, &pos_vars) && is_strictly_pos_mul_expr(gb, &pos_vars) {
        // Soundness: `ln` is strictly increasing (injective) on `(0, +inf)`, so for positive `ga, gb`,
        // `ln(ga) == ln(gb)` implies `ga == gb` (e.g. `aime_1984_p5`: `a * b == 512`)!
        let (Some(a), Some(b)) = (lower_ln_arg(ga, &mut atoms, &ne1_vars, &ne0_vars), lower_ln_arg(gb, &mut atoms, &ne1_vars, &ne0_vars)) else {
            return fail;
        };
        (a, b)
    } else {
        return fail;
    };

    let mut new_hyps: Vec<MathPred> = Vec::new();
    for h in &flat_hyps {
        if has_ln_pred(h) {
            if let MathPred::Eq(a, b) = h {
                if let (Some(na), Some(nb)) = (lower_expr_ln(a, &mut atoms, &ne1_vars, &ne0_vars), lower_expr_ln(b, &mut atoms, &ne1_vars, &ne0_vars)) {
                    new_hyps.push(MathPred::Eq(na, nb));
                }
            }
        } else if let MathPred::Eq(MathExpr::Mul(a, b), rhs) | MathPred::Eq(rhs, MathExpr::Mul(a, b)) = h {
            // Lift positive product equation `a * b == c` (`c >= 2`) to `ln(a) + ln(b) == ln(c)`!
            if let Some(c) = eval_const_i64(rhs) {
                if c >= 2 {
                    if let (Some(la), Some(lb)) = (lower_ln_arg(a, &mut atoms, &ne1_vars, &ne0_vars), lower_ln_arg(b, &mut atoms, &ne1_vars, &ne0_vars)) {
                        let lc = prime_factor_log(c, &mut atoms);
                        new_hyps.push(MathPred::Eq(MathExpr::Add(Box::new(la), Box::new(lb)), lc));
                    }
                }
            }
        }
    }

    let mut new_vars = conj.vars.clone();
    for (_k, (vname, is_nz)) in &atoms {
        new_vars.push((vname.clone(), VarDomain::Real));
        if *is_nz {
            new_hyps.push(MathPred::Ne(MathExpr::Var(vname.clone()), MathExpr::IntLit(0)));
        }
    }

    let lowered = Conjecture {
        name: format!("{}__o6i_log", conj.name),
        domain: conj.domain.clone(),
        vars: new_vars,
        hypotheses: new_hyps,
        goal: MathPred::Eq(nga, ngb),
        description: conj.description.clone(),
    };
    let res = prove_field_simp_or_linear_elim(&lowered);
    if res.proved {
        return make_o6_receipt(
            conj,
            &format!("O6i:LogHomomorphism -> {}", res.method),
            res.steps_checked + atoms.len(),
            format!("log_atoms={}, {}", atoms.len(), res.witness.unwrap_or_default()),
        );
    }
    fail
}

/// `T4`: Structural `Nat` Induction for Exponential / Bernoulli-Type Inequalities (`lhs(n) <= base^n`).
///
/// Soundness (Layer-0 `C2` verified):
///   1. Base case `n = n0`: `base^(n0) - lhs(n0) >= 0` verified by `prove_sos_or_farkas`.
///   2. Non-negativity of base: `base >= 0` verified by `prove_sos_or_farkas` (rejects `-2 < x`!).
///   3. Inductive step (`n >= n0`): `base * lhs(n) - lhs(n + 1) >= 0` verified by `prove_sos_or_farkas`!
///      Since `IH: lhs(n) <= base^n` and `base >= 0`, `lhs(n + 1) <= base * lhs(n) <= base^(n + 1)`.
pub fn prove_structural_nat_induction(conj: &Conjecture) -> NumberProofResult {
    let fail = NumberProofResult {
        proved: false,
        method: "T4:structural_nat_induction_unsolved".into(),
        steps_checked: 0,
        witness: None,
        receipt: None,
    };
    // Extract `(lhs, base, n_var)` from `lhs <= base ^ n` or `base ^ n >= lhs`
    let (lhs, base, n_var): (&MathExpr, &MathExpr, &str) = match &conj.goal {
        MathPred::Le(l, MathExpr::PowExpr(b, exp)) | MathPred::Ge(MathExpr::PowExpr(b, exp), l) => {
            if let MathExpr::Var(nv) = exp.as_ref() {
                (l, b.as_ref(), nv.as_str())
            } else {
                return fail;
            }
        }
        _ => return fail,
    };

    // `n_var` MUST be `VarDomain::Nat`, and `base` MUST NOT depend on `n_var`!
    if !conj.vars.iter().any(|(v, d)| v == n_var && *d == VarDomain::Nat) {
        return fail;
    }
    let mut bvars = Vec::new();
    base.vars(&mut bvars);
    if bvars.iter().any(|v| v == n_var) {
        return fail;
    }

    // Determine base case `n0` (`1` if `0 < n` or `1 <= n`, else `0`)
    let mut flat_hyps = Vec::new();
    fn push_flat_i(p: &MathPred, out: &mut Vec<MathPred>) {
        match p {
            MathPred::And(a, b) => { push_flat_i(a, out); push_flat_i(b, out); }
            other => out.push(other.clone()),
        }
    }
    for h in &conj.hypotheses {
        push_flat_i(h, &mut flat_hyps);
    }
    let mut n0 = 0i64;
    for h in &flat_hyps {
        match h {
            MathPred::Gt(MathExpr::Var(v), MathExpr::IntLit(c)) | MathPred::Lt(MathExpr::IntLit(c), MathExpr::Var(v))
                if v == n_var && *c >= 0 =>
            {
                n0 = n0.max(*c + 1);
            }
            MathPred::Ge(MathExpr::Var(v), MathExpr::IntLit(c)) | MathPred::Le(MathExpr::IntLit(c), MathExpr::Var(v))
                if v == n_var && *c >= 0 =>
            {
                n0 = n0.max(*c);
            }
            _ => {}
        }
    }
    if n0 > 4 {
        return fail;
    }

    // Build variable map & non-negative polynomial hypotheses (including `n >= n0`)
    let mut var_idx: BTreeMap<String, u16> = BTreeMap::new();
    for (i, (v, _)) in conj.vars.iter().enumerate() {
        var_idx.insert(v.clone(), i as u16);
    }
    let mut extra = Vec::new();
    for h in &flat_hyps { h.vars(&mut extra); }
    conj.goal.vars(&mut extra);
    for v in extra {
        let next = var_idx.len() as u16;
        var_idx.entry(v).or_insert(next);
    }

    let mut nonneg_hyps: Vec<Poly> = Vec::new();
    for (v, d) in &conj.vars {
        if let Some(&vid) = var_idx.get(v) {
            if matches!(d, VarDomain::Nat | VarDomain::NonNegReal | VarDomain::PosReal | VarDomain::UnitInterval) {
                nonneg_hyps.push(poly_single_term(Monomial::canonical(vec![(vid, 1)]), BigRat::one()));
            }
            if *d == VarDomain::UnitInterval {
                nonneg_hyps.push(
                    Poly::from_i64(1).sub(&poly_single_term(Monomial::canonical(vec![(vid, 1)]), BigRat::one())),
                );
            }
        }
    }
    for h in &flat_hyps {
        match h {
            MathPred::Ge(a, b) | MathPred::Gt(a, b) => {
                if let (Some(pa), Some(pb)) = (a.to_poly(&var_idx), b.to_poly(&var_idx)) {
                    nonneg_hyps.push(pa.sub(&pb));
                }
            }
            MathPred::Le(a, b) | MathPred::Lt(a, b) => {
                if let (Some(pa), Some(pb)) = (a.to_poly(&var_idx), b.to_poly(&var_idx)) {
                    nonneg_hyps.push(pb.sub(&pa));
                }
            }
            MathPred::Eq(a, b) => {
                if let (Some(pa), Some(pb)) = (a.to_poly(&var_idx), b.to_poly(&var_idx)) {
                    nonneg_hyps.push(pa.sub(&pb));
                    nonneg_hyps.push(pb.sub(&pa));
                }
            }
            _ => {}
        }
    }
    if n0 > 0 {
        if let Some(&nvid) = var_idx.get(n_var) {
            nonneg_hyps.push(
                poly_single_term(Monomial::canonical(vec![(nvid, 1)]), BigRat::one()).sub(&Poly::from_i64(n0)),
            );
        }
    }

    let Some(base_poly) = base.to_poly(&var_idx) else { return fail };
    let Some(lhs_poly) = lhs.to_poly(&var_idx) else { return fail };
    let lhs_n0 = lhs.substitute(n_var, &MathExpr::IntLit(n0));
    let Some(lhs_n0_poly) = lhs_n0.to_poly(&var_idx) else { return fail };
    let lhs_np1 = lhs.substitute(
        n_var,
        &MathExpr::Add(Box::new(MathExpr::Var(n_var.into())), Box::new(MathExpr::IntLit(1))),
    );
    let Some(lhs_np1_poly) = lhs_np1.to_poly(&var_idx) else { return fail };

    // Compute `base^(n0)`
    let mut base_n0 = Poly::from_i64(1);
    for _ in 0..n0 {
        base_n0 = base_n0.mul(&base_poly);
    }

    // 1. Base case: `base^(n0) - lhs(n0) >= 0`
    let base_target = base_n0.sub(&lhs_n0_poly);
    if !base_target.is_zero() && !crate::oracle_sos::prove_sos_or_farkas(&base_target, &nonneg_hyps).proved {
        return fail;
    }
    // 2. Non-negativity of base: `base >= 0`
    if !crate::oracle_sos::prove_sos_or_farkas(&base_poly, &nonneg_hyps).proved {
        return fail;
    }
    // 3. Inductive step: `base * lhs(n) - lhs(n + 1) >= 0` for `n >= n0`
    let step_target = base_poly.mul(&lhs_poly).sub(&lhs_np1_poly);
    let step_res = crate::oracle_sos::prove_sos_or_farkas(&step_target, &nonneg_hyps);
    if !step_res.proved {
        return fail;
    }

    make_o6_receipt(
        conj,
        "T4:StructuralNatInduction(C2_Base+Step)",
        3,
        format!("n={n_var}, n0={n0}, step_method={}", step_res.method),
    )
}

fn expr_has_rat_num_den(e: &MathExpr) -> bool {
    match e {
        MathExpr::RatNum(_) | MathExpr::RatDen(_) => true,
        MathExpr::Neg(a) | MathExpr::Abs(a) | MathExpr::Sqrt(a) | MathExpr::Exp(a)
        | MathExpr::Ln(a) | MathExpr::Sin(a) | MathExpr::Cos(a) | MathExpr::Floor(a)
        | MathExpr::Fact(a) | MathExpr::Pow(a, _) => expr_has_rat_num_den(a),
        MathExpr::Add(a, b) | MathExpr::Sub(a, b) | MathExpr::Mul(a, b) | MathExpr::Div(a, b)
        | MathExpr::Mod(a, b) | MathExpr::PowExpr(a, b) | MathExpr::Gcd(a, b)
        | MathExpr::Lcm(a, b) | MathExpr::Choose(a, b) => expr_has_rat_num_den(a) || expr_has_rat_num_den(b),
        MathExpr::SumRange { body, .. } | MathExpr::ProdRange { body, .. } => expr_has_rat_num_den(body),
        _ => false,
    }
}

fn pred_has_rat_num_den(p: &MathPred) -> bool {
    match p {
        MathPred::Eq(a, b) | MathPred::Ne(a, b) | MathPred::Le(a, b)
        | MathPred::Lt(a, b) | MathPred::Ge(a, b) | MathPred::Gt(a, b) => {
            expr_has_rat_num_den(a) || expr_has_rat_num_den(b)
        }
        MathPred::And(a, b) | MathPred::Or(a, b) | MathPred::Implies(a, b) => {
            pred_has_rat_num_den(a) || pred_has_rat_num_den(b)
        }
        MathPred::Not(a) => pred_has_rat_num_den(a),
        _ => false,
    }
}

fn poly_as_const_bigrat(p: &Poly) -> Option<BigRat> {
    if p.terms.is_empty() {
        return Some(BigRat::zero());
    }
    if p.terms.len() == 1 {
        if let Some(c) = p.terms.get(&Monomial::one()) {
            return Some(c.clone());
        }
    }
    None
}

/// Exact `BigRat` linear elimination + Layer-0 `C3`-certified `O4b` Gröbner solver for `.num`/`.den` goals
/// (e.g., MiniF2F `mathd_algebra_459`, `aimeI_2000_p7`).
fn prove_rat_num_den_goal(conj: &Conjecture, _var_idx: &BTreeMap<String, u16>) -> NumberProofResult {
    let fail = NumberProofResult {
        proved: false,
        method: "O6d:rat_num_den_unsolved".into(),
        steps_checked: 0,
        witness: None,
        receipt: None,
    };
    // Put goal variables FIRST (smallest `vid`) so Gröbner elimination eliminates non-goal vars first!
    let mut elim_var_idx: BTreeMap<String, u16> = BTreeMap::new();
    let mut gvars = Vec::new();
    conj.goal.vars(&mut gvars);
    for v in gvars {
        let next = elim_var_idx.len() as u16;
        elim_var_idx.entry(v).or_insert(next);
    }
    for (v, _) in &conj.vars {
        let next = elim_var_idx.len() as u16;
        elim_var_idx.entry(v.clone()).or_insert(next);
    }
    let mut extra = Vec::new();
    for h in &conj.hypotheses {
        h.vars(&mut extra);
    }
    for v in extra {
        let next = elim_var_idx.len() as u16;
        elim_var_idx.entry(v).or_insert(next);
    }
    let var_idx = &elim_var_idx;

    let mut flat_hyps = Vec::new();
    fn push_flat_r(p: &MathPred, out: &mut Vec<MathPred>) {
        match p {
            MathPred::And(a, b) => { push_flat_r(a, out); push_flat_r(b, out); }
            other => out.push(other.clone()),
        }
    }
    for h in &conj.hypotheses {
        push_flat_r(h, &mut flat_hyps);
    }

    let mut eq_polys: Vec<Poly> = Vec::new();
    for h in &flat_hyps {
        if let MathPred::Eq(a, b) = h {
            if let (Some((na, da)), Some((nb, db))) = (a.to_rat_poly(var_idx), b.to_rat_poly(var_idx)) {
                let p = na.mul(&db).sub(&nb.mul(&da));
                if !p.is_zero() {
                    eq_polys.push(p);
                }
            }
        }
    }
    if eq_polys.is_empty() {
        return fail;
    }

    // 1. Exact BigRat linear elimination recording substitution stack `v := repl_poly`
    let mut substs: Vec<(u16, Poly)> = Vec::new();
    let mut cur_eqs = eq_polys.clone();
    for _ in 0..16 {
        let mut chosen: Option<(usize, u16, Poly)> = None;
        for (i, p) in cur_eqs.iter().enumerate() {
            if let Some((vid, repl)) = solve_poly_linear_var(p) {
                chosen = Some((i, vid, repl));
                break;
            }
        }
        let Some((idx, vid, repl)) = chosen else { break };
        substs.push((vid, repl.clone()));
        let mut next = Vec::with_capacity(cur_eqs.len());
        for (i, p) in cur_eqs.iter().enumerate() {
            if i == idx {
                continue;
            }
            let np = poly_substitute_var(p, vid, &repl);
            if !np.is_zero() {
                next.push(np);
            }
        }
        cur_eqs = next;
    }

    // 2. Extract any exact C3-verified constant vars from remaining nonlinear equations via O4b Gröbner!
    let mut solved_vids: BTreeMap<u16, BigRat> = BTreeMap::new();
    for p in &cur_eqs {
        if let Some((vid, repl)) = solve_poly_linear_var(p) {
            if let Some(c) = poly_as_const_bigrat(&repl) {
                solved_vids.insert(vid, c);
            }
        }
    }
    if !cur_eqs.is_empty() && cur_eqs.len() <= 8 {
        let gb_consts = crate::oracle_cas::groebner_extract_const_vars(&cur_eqs, 128, 5);
        for (vid, c) in gb_consts {
            solved_vids.insert(vid, c);
        }
    }
    if solved_vids.is_empty() && eq_polys.len() <= 8 {
        let gb_consts = crate::oracle_cas::groebner_extract_const_vars(&eq_polys, 128, 5);
        for (vid, c) in gb_consts {
            solved_vids.insert(vid, c);
        }
    }

    // 3. Back-substitute in reverse order to propagate exact constant values to all eliminated vars!
    for (vid, repl) in substs.iter().rev() {
        let mut p = repl.clone();
        for (&sv, sc) in &solved_vids {
            p = poly_substitute_var(&p, sv, &Poly::constant(sc.clone()));
        }
        if let Some(c) = poly_as_const_bigrat(&p) {
            solved_vids.insert(*vid, c);
        }
    }

    let mut env: BTreeMap<String, BigRat> = BTreeMap::new();
    for (vname, &vid) in var_idx {
        if let Some(c) = solved_vids.get(&vid) {
            env.insert(vname.clone(), c.clone());
        }
    }
    if !env.is_empty() && conj.goal.eval_exact(&env) == Some(true) {
        return make_o6_receipt(
            conj,
            "O6d:ExactRatNumDen(LinearElim+O4bGroebner)",
            substs.len() + env.len(),
            format!("solved_vars={}", env.len()),
        );
    }
    fail
}

/// `O6j`: Exact Modular Multiplicative Order Divisibility (`a^n ≡ 1 (mod m) => ord_m(a) ∣ n`).
///
/// Soundness (`WrongAcc == 0`): For `gcd(a, m) == 1` and `m >= 2`, the cyclic subgroup `<a mod m>`
/// in `(Z/mZ)^*` has exact order `ord_m(a)`. Thus `a^n ≡ 1 (mod m)` iff `ord_m(a) ∣ n`, and if
/// `d ∣ ord_m(a)` then `d ∣ n` unconditionally! (Proves MiniF2F `imo_1964_p1_1` in <0.1 ms.)
pub fn prove_mod_order_divisibility(conj: &Conjecture) -> NumberProofResult {
    let fail = NumberProofResult {
        proved: false,
        method: "O6j:mod_order_unsolved".into(),
        steps_checked: 0,
        witness: None,
        receipt: None,
    };
    // Goal must be `n % d == 0` with `n : Nat` and integer `d >= 2`.
    let (n_var, d_val) = match &conj.goal {
        MathPred::Eq(MathExpr::Mod(a, d), rhs) | MathPred::Eq(rhs, MathExpr::Mod(a, d))
            if eval_const_i64(rhs) == Some(0) =>
        {
            match (a.as_ref(), eval_const_i64(d)) {
                (MathExpr::Var(nv), Some(dv)) if dv >= 2 => (nv.as_str(), dv),
                _ => return fail,
            }
        }
        _ => return fail,
    };
    if !conj.vars.iter().any(|(v, dom)| v == n_var && *dom == VarDomain::Nat) {
        return fail;
    }

    let mut flat_hyps = Vec::new();
    fn push_flat_o(p: &MathPred, out: &mut Vec<MathPred>) {
        match p {
            MathPred::And(a, b) => { push_flat_o(a, out); push_flat_o(b, out); }
            other => out.push(other.clone()),
        }
    }
    for h in &conj.hypotheses {
        push_flat_o(h, &mut flat_hyps);
    }

    for h in &flat_hyps {
        let MathPred::Eq(lhs, rhs) = h else { continue };
        for (mod_side, val_side) in [(lhs, rhs), (rhs, lhs)] {
            let MathExpr::Mod(inner, mod_e) = mod_side else { continue };
            let Some(m) = eval_const_i64(mod_e) else { continue };
            if !(2..=256).contains(&m) {
                continue;
            }
            let Some(val) = eval_const_i64(val_side) else { continue };
            // Extract base `a` from either `(a^n - 1) % m == 0` or `(a^n) % m == 1`
            let base_opt = if val == 0 {
                match inner.as_ref() {
                    MathExpr::Sub(p_box, one_box) if eval_const_i64(one_box) == Some(1) => {
                        match p_box.as_ref() {
                            MathExpr::PowExpr(b, exp) => match exp.as_ref() {
                                MathExpr::Var(v) if v == n_var => eval_const_i64(b),
                                _ => None,
                            },
                            _ => None,
                        }
                    }
                    _ => None,
                }
            } else if val == 1 {
                match inner.as_ref() {
                    MathExpr::PowExpr(b, exp) => match exp.as_ref() {
                        MathExpr::Var(v) if v == n_var => eval_const_i64(b),
                        _ => None,
                    },
                    _ => None,
                }
            } else {
                None
            };
            let Some(a_raw) = base_opt else { continue };
            let a = a_raw.rem_euclid(m);
            if a == 0 || gcd_i128(a as i128, m as i128) != 1 {
                continue;
            }
            // Compute exact multiplicative order `ord_m(a)`
            let mut cur = a;
            let mut ord = 1i64;
            while cur != 1 && ord <= m {
                cur = ((cur as i128 * a as i128) % (m as i128)) as i64;
                ord += 1;
            }
            if cur == 1 && ord % d_val == 0 {
                return make_o6_receipt(
                    conj,
                    &format!("O6j:MultOrderDiv(a={a}, m={m}, ord={ord}, d={d_val})"),
                    ord as usize,
                    format!("ord_{m}({a})={ord}, {d_val} | {ord} => {d_val} | {n_var}"),
                );
            }
        }
    }
    fail
}

/// `O6k`: Exact Monotone `floor` Sum Interval Proof (`WrongAcc == 0`, proves MiniF2F `aime_1991_p6`!).
///
/// Given hypothesis `sum_range(i, lo, hi, floor(r + offset(i))) == S` (monotone non-decreasing and
/// right-continuous in `r`) and goal `floor(c * r) == k` (`c > 0`):
///   - `F((k/c)^-) < S` proves `r >= k/c` (since `F(r) <= F((k/c)^-) < S` for all `r < k/c`).
///   - `F((k+1)/c) > S` proves `r < (k+1)/c` (since `F(r) >= F((k+1)/c) > S` for all `r >= (k+1)/c`).
/// Together, two exact `BigRat` evaluations prove `k/c <= r < (k+1)/c <=> floor(c * r) == k`!
pub fn prove_monotone_floor_sum(conj: &Conjecture) -> NumberProofResult {
    let fail = NumberProofResult {
        proved: false,
        method: "O6k:monotone_floor_sum_unsolved".into(),
        steps_checked: 0,
        witness: None,
        receipt: None,
    };
    // Parse goal `floor(c * r) == k` (or `floor(r) == k` with `c = 1`)
    let (r_var, c_scale, k_target) = match &conj.goal {
        MathPred::Eq(MathExpr::Floor(inner), rhs) | MathPred::Eq(rhs, MathExpr::Floor(inner)) => {
            let Some(kv) = eval_const_i64(rhs) else { return fail };
            match inner.as_ref() {
                MathExpr::Var(rv) => (rv.as_str(), 1i64, kv),
                MathExpr::Mul(a, b) => match (eval_const_i64(a), b.as_ref(), a.as_ref(), eval_const_i64(b)) {
                    (Some(c), MathExpr::Var(rv), _, _) if c > 0 => (rv.as_str(), c, kv),
                    (_, _, MathExpr::Var(rv), Some(c)) if c > 0 => (rv.as_str(), c, kv),
                    _ => return fail,
                },
                _ => return fail,
            }
        }
        _ => return fail,
    };

    let Ok(left_r) = BigRat::from_frac(k_target, c_scale) else { return fail };
    let Ok(right_r) = BigRat::from_frac(k_target + 1, c_scale) else { return fail };

    let mut flat_hyps = Vec::new();
    fn push_flat_f(p: &MathPred, out: &mut Vec<MathPred>) {
        match p {
            MathPred::And(a, b) => { push_flat_f(a, out); push_flat_f(b, out); }
            other => out.push(other.clone()),
        }
    }
    for h in &conj.hypotheses {
        push_flat_f(h, &mut flat_hyps);
    }

    for h in &flat_hyps {
        let MathPred::Eq(lhs, rhs) = h else { continue };
        for (sum_side, val_side) in [(lhs, rhs), (rhs, lhs)] {
            let MathExpr::SumRange { var: iv, lo, hi, body } = sum_side else { continue };
            let Some(target_s) = eval_const_i64(val_side) else { continue };
            if *hi < *lo || (hi - lo) > 512 {
                continue;
            }
            let MathExpr::Floor(f_inner) = body.as_ref() else { continue };
            // Require `f_inner` to be `r + offset(iv)` or `offset(iv) + r` where `offset` does not reference `r`!
            let offset_expr = match f_inner.as_ref() {
                MathExpr::Add(a, b) => match (a.as_ref(), b.as_ref()) {
                    (MathExpr::Var(v), off) if v == r_var => off,
                    (off, MathExpr::Var(v)) if v == r_var => off,
                    _ => continue,
                },
                _ => continue,
            };
            let mut off_vars = Vec::new();
            offset_expr.vars(&mut off_vars);
            if off_vars.iter().any(|v| v != iv) {
                continue;
            }

            let mut sum_left_minus: i128 = 0;
            let mut sum_right: i128 = 0;
            let mut env = BTreeMap::new();
            let mut all_ok = true;
            for idx_k in *lo..=*hi {
                env.insert(iv.clone(), BigRat::from_i64(idx_k));
                let Some(off_q) = offset_expr.eval_exact(&env) else {
                    all_ok = false;
                    break;
                };
                // Left limit `lim_{x -> q^-} floor(x)`: `floor(q) - 1` if `q` is integer, else `floor(q)`
                let ql = left_r.clone() + off_q.clone();
                let (Some(ln), Some(ld)) = (ql.num().to_i64(), ql.den().to_u64()) else {
                    all_ok = false;
                    break;
                };
                let fl_l = (ln as i128).div_euclid(ld as i128);
                let lim_left = if ld == 1 { fl_l - 1 } else { fl_l };
                sum_left_minus += lim_left;

                // Right point `floor(right_r + off_q)`
                let qr = right_r.clone() + off_q;
                let (Some(rn), Some(rd)) = (qr.num().to_i64(), qr.den().to_u64()) else {
                    all_ok = false;
                    break;
                };
                sum_right += (rn as i128).div_euclid(rd as i128);
            }
            if all_ok && sum_left_minus < (target_s as i128) && (target_s as i128) < sum_right {
                return make_o6_receipt(
                    conj,
                    "O6k:MonotoneFloorSum(ExactLeftLimit+RightBound)",
                    (hi - lo + 1) as usize,
                    format!("F(({k_target}/{c_scale})^-)={sum_left_minus} < {target_s} < F({}/{c_scale})={sum_right}", k_target + 1),
                );
            }
        }
    }
    fail
}

/// Factor a univariate integer-coefficient polynomial `coeffs[0] + coeffs[1]*u + ... + coeffs[d]*u^d`
/// (`2 <= d <= 4`, `coeffs[d] != 0`) completely into exact `BigRat` linear factors via Rational Root Theorem.
/// Soundness (`WrongAcc == 0`): returns `Some(roots)` ONLY when exact synthetic division reduces the
/// polynomial to degree 0 with ZERO remainder (complete splitting over `ℚ`).
fn factor_univariate_rational_roots(coeffs: &[i64]) -> Option<Vec<BigRat>> {
    let mut deg = coeffs.len().saturating_sub(1);
    while deg > 0 && coeffs[deg] == 0 {
        deg -= 1;
    }
    if !(2..=4).contains(&deg) {
        return None;
    }
    let mut cur: Vec<BigRat> = coeffs[..=deg].iter().map(|&c| BigRat::from_i64(c)).collect();
    let mut roots: Vec<BigRat> = Vec::new();

    // Collect integer divisors of constant & leading terms for Rational Root Theorem candidates
    let lead_abs = coeffs[deg].abs();
    let const_abs = coeffs[0].abs();
    if lead_abs == 0 || lead_abs > 64 || const_abs > 256 {
        return None;
    }
    let mut p_divs = vec![0i64];
    if const_abs > 0 {
        for d in 1..=const_abs {
            if const_abs % d == 0 {
                p_divs.push(d);
                p_divs.push(-d);
            }
        }
    }
    let mut q_divs = Vec::new();
    for d in 1..=lead_abs {
        if lead_abs % d == 0 {
            q_divs.push(d);
        }
    }

    while cur.len() > 1 {
        let mut found: Option<(BigRat, Vec<BigRat>)> = None;
        'cand: for &p in &p_divs {
            for &q in &q_divs {
                let Ok(r) = BigRat::from_frac(p, q) else { continue };
                // Exact synthetic division by `(u - r)`
                let d = cur.len() - 1;
                let mut quot = vec![BigRat::zero(); d];
                let mut carry = cur[d].clone();
                quot[d - 1] = carry.clone();
                for k in (1..d).rev() {
                    carry = cur[k].clone() + carry * r.clone();
                    quot[k - 1] = carry.clone();
                }
                let rem = cur[0].clone() + carry * r.clone();
                if rem.is_zero() {
                    found = Some((r, quot));
                    break 'cand;
                }
            }
        }
        let Some((r, quot)) = found else {
            return None; // Does not split completely over Q!
        };
        if !roots.contains(&r) {
            roots.push(r);
        }
        cur = quot;
    }
    if roots.is_empty() { None } else { Some(roots) }
}

/// `O6l`: Exact Rational-Root Univariate/Biquadratic Polynomial Factoring & Case-Split (`WrongAcc == 0`).
///
/// Proves goals like MiniF2F `mathd_algebra_156` (`x^4 == 5*x^2 - 6, y^4 == 5*y^2 - 6, x^2 < y^2 |- y^2 - x^2 == 1`)
/// by algebraically factoring univariate equations in `v` or `v^2` into exact rational root sets,
/// enumerating `<= 32` combinations, enforcing anti-vacuity (`sat >= 1`), and checking every feasible case!
pub fn prove_factored_poly_roots(conj: &Conjecture) -> NumberProofResult {
    let fail = NumberProofResult {
        proved: false,
        method: "O6l:factored_poly_roots_unsolved".into(),
        steps_checked: 0,
        witness: None,
        receipt: None,
    };
    // Chain O6c iterative equality substitution FIRST (`b = a+1, c = b+1` -> univariate cubic in `a`, e.g. `amc12b_2002_p7`)!
    let (conj_simp, _) = try_equality_subst_and_simplify(conj);
    let conj = &conj_simp;
    let mut flat_hyps = Vec::new();
    fn push_flat_rt(p: &MathPred, out: &mut Vec<MathPred>) {
        match p {
            MathPred::And(a, b) => { push_flat_rt(a, out); push_flat_rt(b, out); }
            other => out.push(other.clone()),
        }
    }
    for h in &conj.hypotheses {
        push_flat_rt(h, &mut flat_hyps);
    }

    // Build variable map
    let mut var_idx: BTreeMap<String, u16> = BTreeMap::new();
    for (i, (v, _)) in conj.vars.iter().enumerate() {
        var_idx.insert(v.clone(), i as u16);
    }
    let mut all_v = Vec::new();
    for h in &flat_hyps { h.vars(&mut all_v); }
    conj.goal.vars(&mut all_v);
    for v in all_v {
        let next = var_idx.len() as u16;
        var_idx.entry(v).or_insert(next);
    }
    let idx_to_name: BTreeMap<u16, String> = var_idx.iter().map(|(k, &v)| (v, k.clone())).collect();

    // Extract finite root sets for univariate equations in `v` (power=1) OR even-only `v^2` (power=2)!
    let mut direct_roots: BTreeMap<String, Vec<BigRat>> = BTreeMap::new();
    let mut sq_roots: BTreeMap<String, Vec<BigRat>> = BTreeMap::new();

    for h in &flat_hyps {
        let MathPred::Eq(a, b) = h else { continue };
        let (Some(pa), Some(pb)) = (a.to_poly(&var_idx), b.to_poly(&var_idx)) else { continue };
        let diff = pa.sub(&pb);
        if diff.is_zero() {
            continue;
        }
        // Must be strictly univariate in one variable `vid`
        let mut vids: Vec<u16> = Vec::new();
        let mut max_deg = 0u16;
        let mut all_even = true;
        for m in diff.terms.keys() {
            for &(v, e) in &m.0 {
                if !vids.contains(&v) {
                    vids.push(v);
                }
                if e > max_deg {
                    max_deg = e;
                }
                if e % 2 != 0 {
                    all_even = false;
                }
            }
        }
        if vids.len() != 1 {
            continue;
        }
        let vid = vids[0];
        let Some(vname) = idx_to_name.get(&vid) else { continue };

        let step = if all_even && max_deg >= 4 && max_deg <= 8 { 2usize } else { 1usize };
        let red_deg = (max_deg as usize) / step;
        if !(2..=4).contains(&red_deg) {
            continue;
        }
        // Clear rational denominators across coefficients (integer coeffs for Rational Root Theorem)
        let mut lcm_den = 1i128;
        let mut ok_i = true;
        for c in diff.terms.values() {
            let Some(d) = c.den().to_u64() else { ok_i = false; break };
            let Some(nl) = lcm_i128(lcm_den, d as i128) else { ok_i = false; break };
            if nl > 64 { ok_i = false; break; }
            lcm_den = nl;
        }
        if !ok_i {
            continue;
        }
        let mut coeffs = vec![0i64; red_deg + 1];
        for (m, c) in &diff.terms {
            let deg = m.0.first().map(|&(_, e)| (e as usize) / step).unwrap_or(0);
            let scaled = c.clone() * BigRat::from_i64(lcm_den as i64);
            let Some(ci) = scaled.num().to_i64() else { ok_i = false; break };
            coeffs[deg] = ci;
        }
        if !ok_i {
            continue;
        }
        if let Some(roots) = factor_univariate_rational_roots(&coeffs) {
            if step == 2 {
                // Keep only non-negative roots for `v^2 >= 0` over ℝ!
                let nonneg_r: Vec<BigRat> = roots.into_iter().filter(|r| !r.is_neg()).collect();
                if !nonneg_r.is_empty() {
                    sq_roots.insert(vname.clone(), nonneg_r);
                }
            } else {
                direct_roots.insert(vname.clone(), roots);
            }
        }
    }

    // Rewrite `v^2` -> fresh variable `__sq_v` and `v^4` -> `__sq_v^2` if `v` is in `sq_roots` and `v` only appears in even powers!
    let mut use_sq_rewrite = !sq_roots.is_empty();
    let mut rw_goal = conj.goal.clone();
    let mut rw_hyps = flat_hyps.clone();
    let mut domains: Vec<(String, Vec<BigRat>)> = Vec::new();

    if use_sq_rewrite {
        fn rw_even_expr(e: &MathExpr, v: &str, sq_v: &str) -> Option<MathExpr> {
            match e {
                MathExpr::IntLit(_) | MathExpr::RatLit(_, _) => Some(e.clone()),
                MathExpr::Var(n) if n == v => None, // odd power of `v` cannot be rewritten in `v^2` alone!
                MathExpr::Var(_) => Some(e.clone()),
                MathExpr::Pow(base, k) => {
                    if let MathExpr::Var(n) = base.as_ref() {
                        if n == v {
                            if k % 2 == 0 {
                                let half = k / 2;
                                return Some(if half == 1 {
                                    MathExpr::Var(sq_v.into())
                                } else {
                                    MathExpr::Pow(Box::new(MathExpr::Var(sq_v.into())), half)
                                });
                            }
                            return None;
                        }
                    }
                    Some(MathExpr::Pow(Box::new(rw_even_expr(base, v, sq_v)?), *k))
                }
                MathExpr::Neg(a) => Some(MathExpr::Neg(Box::new(rw_even_expr(a, v, sq_v)?))),
                MathExpr::Add(a, b) => Some(MathExpr::Add(Box::new(rw_even_expr(a, v, sq_v)?), Box::new(rw_even_expr(b, v, sq_v)?))),
                MathExpr::Sub(a, b) => Some(MathExpr::Sub(Box::new(rw_even_expr(a, v, sq_v)?), Box::new(rw_even_expr(b, v, sq_v)?))),
                MathExpr::Mul(a, b) => Some(MathExpr::Mul(Box::new(rw_even_expr(a, v, sq_v)?), Box::new(rw_even_expr(b, v, sq_v)?))),
                MathExpr::Div(a, b) => Some(MathExpr::Div(Box::new(rw_even_expr(a, v, sq_v)?), Box::new(rw_even_expr(b, v, sq_v)?))),
                _ => None,
            }
        }
        fn rw_even_pred(p: &MathPred, v: &str, sq_v: &str) -> Option<MathPred> {
            match p {
                MathPred::Eq(a, b) => Some(MathPred::Eq(rw_even_expr(a, v, sq_v)?, rw_even_expr(b, v, sq_v)?)),
                MathPred::Ne(a, b) => Some(MathPred::Ne(rw_even_expr(a, v, sq_v)?, rw_even_expr(b, v, sq_v)?)),
                MathPred::Le(a, b) => Some(MathPred::Le(rw_even_expr(a, v, sq_v)?, rw_even_expr(b, v, sq_v)?)),
                MathPred::Lt(a, b) => Some(MathPred::Lt(rw_even_expr(a, v, sq_v)?, rw_even_expr(b, v, sq_v)?)),
                MathPred::Ge(a, b) => Some(MathPred::Ge(rw_even_expr(a, v, sq_v)?, rw_even_expr(b, v, sq_v)?)),
                MathPred::Gt(a, b) => Some(MathPred::Gt(rw_even_expr(a, v, sq_v)?, rw_even_expr(b, v, sq_v)?)),
                _ => None,
            }
        }
        for (v, roots) in &sq_roots {
            let sq_v = format!("__sq_{v}");
            let Some(ng) = rw_even_pred(&rw_goal, v, &sq_v) else {
                use_sq_rewrite = false;
                break;
            };
            let mut nhs = Vec::with_capacity(rw_hyps.len());
            for h in &rw_hyps {
                let Some(nh) = rw_even_pred(h, v, &sq_v) else {
                    use_sq_rewrite = false;
                    break;
                };
                nhs.push(nh);
            }
            if !use_sq_rewrite {
                break;
            }
            rw_goal = ng;
            rw_hyps = nhs;
            domains.push((sq_v, roots.clone()));
        }
    }
    if !use_sq_rewrite {
        rw_goal = conj.goal.clone();
        rw_hyps = flat_hyps.clone();
        domains.clear();
    }
    for (v, roots) in direct_roots {
        domains.push((v, roots));
    }

    // Verify every variable in `rw_goal` is covered by `domains` and product size <= 32
    let mut gvars = Vec::new();
    rw_goal.vars(&mut gvars);
    if gvars.is_empty() || !gvars.iter().all(|gv| domains.iter().any(|(dv, _)| dv == gv)) {
        return fail;
    }
    let mut total_cases = 1usize;
    for (_, rs) in &domains {
        total_cases = total_cases.saturating_mul(rs.len());
        if total_cases == 0 || total_cases > 32 {
            return fail;
        }
    }

    let mut sat_cases = 0usize;
    let mut env = BTreeMap::new();
    for mut idx in 0..total_cases {
        for (v, rs) in &domains {
            let r = &rs[idx % rs.len()];
            idx /= rs.len();
            env.insert(v.clone(), r.clone());
        }
        let mut hyps_ok = true;
        for h in &rw_hyps {
            match h.eval_exact(&env) {
                Some(true) => {}
                Some(false) => {
                    hyps_ok = false;
                    break;
                }
                None => return fail, // Unresolved extra var in hyp -> fail closed!
            }
        }
        if !hyps_ok {
            continue;
        }
        sat_cases += 1;
        if rw_goal.eval_exact(&env) != Some(true) {
            return fail;
        }
    }
    if sat_cases == 0 {
        return fail; // Anti-vacuity P-I11!
    }
    make_o6_receipt(
        conj,
        "O6l:FactoredPolyRoots(ExactRationalRootSplit)",
        total_cases,
        format!("cases_checked={total_cases}, feasible={sat_cases}"),
    )
}

/// Rewrite fractional powers `r ^ (1 / k)` (`k in 2..=6`, `r > 0`) into fresh `PosReal` variable `t`
/// with `r -> t ^ k` everywhere so radical-power identities (e.g. `r^(1/3) + 1/r^(1/3) == 3 |- r^3 + 1/r^3 == 5778`)
/// reduce to exact polynomial ideals!
fn eliminate_rat_pow_subexprs(conj: &Conjecture) -> Conjecture {
    let mut pos_vars: Vec<String> = Vec::new();
    for (v, d) in &conj.vars {
        if *d == VarDomain::PosReal && !pos_vars.contains(v) {
            pos_vars.push(v.clone());
        }
    }
    fn collect_pos_rp(p: &MathPred, pos_vars: &mut Vec<String>) {
        match p {
            MathPred::And(a, b) => { collect_pos_rp(a, pos_vars); collect_pos_rp(b, pos_vars); }
            MathPred::Gt(MathExpr::Var(v), MathExpr::IntLit(c))
            | MathPred::Lt(MathExpr::IntLit(c), MathExpr::Var(v))
                if *c >= 0 =>
            {
                if !pos_vars.contains(v) { pos_vars.push(v.clone()); }
            }
            _ => {}
        }
    }
    for h in &conj.hypotheses {
        collect_pos_rp(h, &mut pos_vars);
    }

    let mut found: BTreeMap<String, (u32, String)> = BTreeMap::new();
    fn find_rp_expr(e: &MathExpr, pos_vars: &[String], found: &mut BTreeMap<String, (u32, String)>) {
        match e {
            MathExpr::PowExpr(base, exp) => {
                if let (MathExpr::Var(rv), MathExpr::Div(num, den)) = (base.as_ref(), exp.as_ref()) {
                    if pos_vars.iter().any(|p| p == rv)
                        && eval_const_i64(num) == Some(1)
                    {
                        if let Some(k) = eval_const_i64(den) {
                            if (2..=6).contains(&k) && !found.contains_key(rv) {
                                let tv = format!("__rpow_{}", found.len());
                                found.insert(rv.clone(), (k as u32, tv));
                            }
                        }
                    }
                }
                find_rp_expr(base, pos_vars, found);
                find_rp_expr(exp, pos_vars, found);
            }
            MathExpr::Neg(a) | MathExpr::Abs(a) | MathExpr::Sqrt(a) | MathExpr::Pow(a, _) => find_rp_expr(a, pos_vars, found),
            MathExpr::Add(a, b) | MathExpr::Sub(a, b) | MathExpr::Mul(a, b) | MathExpr::Div(a, b) => {
                find_rp_expr(a, pos_vars, found);
                find_rp_expr(b, pos_vars, found);
            }
            _ => {}
        }
    }
    fn find_rp_pred(p: &MathPred, pos_vars: &[String], found: &mut BTreeMap<String, (u32, String)>) {
        match p {
            MathPred::Eq(a, b) | MathPred::Le(a, b) | MathPred::Lt(a, b) | MathPred::Ge(a, b) | MathPred::Gt(a, b) => {
                find_rp_expr(a, pos_vars, found);
                find_rp_expr(b, pos_vars, found);
            }
            MathPred::And(a, b) => { find_rp_pred(a, pos_vars, found); find_rp_pred(b, pos_vars, found); }
            _ => {}
        }
    }
    for h in &conj.hypotheses { find_rp_pred(h, &pos_vars, &mut found); }
    find_rp_pred(&conj.goal, &pos_vars, &mut found);
    if found.is_empty() {
        return conj.clone();
    }

    fn rw_rp_expr(e: &MathExpr, found: &BTreeMap<String, (u32, String)>) -> MathExpr {
        match e {
            MathExpr::PowExpr(base, exp) => {
                if let (MathExpr::Var(rv), MathExpr::Div(num, den)) = (base.as_ref(), exp.as_ref()) {
                    if let Some(&(k, ref tv)) = found.get(rv) {
                        if eval_const_i64(num) == Some(1) && eval_const_i64(den) == Some(k as i64) {
                            return MathExpr::Var(tv.clone());
                        }
                    }
                }
                MathExpr::PowExpr(Box::new(rw_rp_expr(base, found)), Box::new(rw_rp_expr(exp, found)))
            }
            MathExpr::Var(rv) => {
                if let Some(&(k, ref tv)) = found.get(rv) {
                    MathExpr::Pow(Box::new(MathExpr::Var(tv.clone())), k)
                } else {
                    e.clone()
                }
            }
            MathExpr::Neg(a) => MathExpr::Neg(Box::new(rw_rp_expr(a, found))),
            MathExpr::Add(a, b) => MathExpr::Add(Box::new(rw_rp_expr(a, found)), Box::new(rw_rp_expr(b, found))),
            MathExpr::Sub(a, b) => MathExpr::Sub(Box::new(rw_rp_expr(a, found)), Box::new(rw_rp_expr(b, found))),
            MathExpr::Mul(a, b) => MathExpr::Mul(Box::new(rw_rp_expr(a, found)), Box::new(rw_rp_expr(b, found))),
            MathExpr::Div(a, b) => MathExpr::Div(Box::new(rw_rp_expr(a, found)), Box::new(rw_rp_expr(b, found))),
            MathExpr::Pow(a, k) => MathExpr::Pow(Box::new(rw_rp_expr(a, found)), *k),
            MathExpr::Abs(a) => MathExpr::Abs(Box::new(rw_rp_expr(a, found))),
            MathExpr::Sqrt(a) => MathExpr::Sqrt(Box::new(rw_rp_expr(a, found))),
            MathExpr::Ln(a) => MathExpr::Ln(Box::new(rw_rp_expr(a, found))),
            other => other.clone(),
        }
    }
    fn rw_rp_pred(p: &MathPred, found: &BTreeMap<String, (u32, String)>) -> MathPred {
        match p {
            MathPred::Eq(a, b) => MathPred::Eq(rw_rp_expr(a, found), rw_rp_expr(b, found)),
            MathPred::Le(a, b) => MathPred::Le(rw_rp_expr(a, found), rw_rp_expr(b, found)),
            MathPred::Lt(a, b) => MathPred::Lt(rw_rp_expr(a, found), rw_rp_expr(b, found)),
            MathPred::Ge(a, b) => MathPred::Ge(rw_rp_expr(a, found), rw_rp_expr(b, found)),
            MathPred::Gt(a, b) => MathPred::Gt(rw_rp_expr(a, found), rw_rp_expr(b, found)),
            MathPred::And(a, b) => MathPred::And(Box::new(rw_rp_pred(a, found)), Box::new(rw_rp_pred(b, found))),
            other => other.clone(),
        }
    }

    let mut out = conj.clone();
    out.goal = rw_rp_pred(&out.goal, &found);
    out.hypotheses = out.hypotheses.iter().map(|h| rw_rp_pred(h, &found)).collect();
    for (_rv, (_k, tv)) in found {
        out.vars.push((tv.clone(), VarDomain::PosReal));
        out.hypotheses.push(MathPred::Gt(MathExpr::Var(tv), MathExpr::IntLit(0)));
    }
    out
}

/// Exact univariate polynomial division `target == q * g` over `BigRat`, independently verified by Layer-0 `C3`!
fn try_univariate_poly_div_c3(target: &Poly, eq_polys: &[Poly]) -> Option<NumberProofResult> {
    fn univariate_vid_and_coeffs(p: &Poly) -> Option<(u16, Vec<BigRat>)> {
        let mut vid_opt: Option<u16> = None;
        let mut max_d = 0usize;
        for m in p.terms.keys() {
            if m.0.len() > 1 {
                return None;
            }
            if let Some(&(v, e)) = m.0.first() {
                if let Some(prev) = vid_opt {
                    if prev != v {
                        return None;
                    }
                } else {
                    vid_opt = Some(v);
                }
                max_d = max_d.max(e as usize);
            }
        }
        let vid = vid_opt?;
        if max_d > 32 {
            return None;
        }
        let mut coeffs = vec![BigRat::zero(); max_d + 1];
        for (m, c) in &p.terms {
            let d = m.0.first().map(|&(_, e)| e as usize).unwrap_or(0);
            coeffs[d] = coeffs[d].clone() + c.clone();
        }
        while coeffs.len() > 1 && coeffs.last().unwrap().is_zero() {
            coeffs.pop();
        }
        Some((vid, coeffs))
    }

    let (t_vid, mut rem) = univariate_vid_and_coeffs(target)?;
    let t_deg = rem.len().saturating_sub(1);
    for (g_idx, g) in eq_polys.iter().enumerate() {
        let Some((g_vid, gc)) = univariate_vid_and_coeffs(g) else { continue };
        let g_deg = gc.len().saturating_sub(1);
        if g_vid != t_vid || g_deg == 0 || g_deg > t_deg {
            continue;
        }
        let lead_g = gc[g_deg].clone();
        if lead_g.is_zero() {
            continue;
        }
        rem = univariate_vid_and_coeffs(target)?.1;
        let mut quot = vec![BigRat::zero(); t_deg - g_deg + 1];
        for k in (g_deg..=t_deg).rev() {
            if rem[k].is_zero() {
                continue;
            }
            let Ok(q_c) = rem[k].clone() / lead_g.clone() else { break };
            quot[k - g_deg] = q_c.clone();
            for j in 0..=g_deg {
                rem[k - g_deg + j] = rem[k - g_deg + j].clone() - q_c.clone() * gc[j].clone();
            }
        }
        if rem.iter().all(|c| c.is_zero()) {
            let mut q_poly = Poly::zero();
            for (d, c) in quot.into_iter().enumerate() {
                if !c.is_zero() {
                    let mon = if d == 0 { Monomial::one() } else { Monomial::canonical(vec![(t_vid, d as u16)]) };
                    q_poly.add_term(mon, c);
                }
            }
            let mut cofs = vec![Poly::zero(); eq_polys.len()];
            cofs[g_idx] = q_poly;
            let cert = axon_proof_kernel::PolyCofactorCert {
                target: target.clone(),
                generators: eq_polys.to_vec(),
                cofactors: cofs,
                mod_p: None,
            };
            let receipt = axon_proof_kernel::check_poly_cofactor(&cert);
            if receipt.valid {
                return Some(NumberProofResult {
                    proved: true,
                    method: "T12:FieldSimp+O4:UnivariatePolyDivC3".into(),
                    steps_checked: t_deg - g_deg + 1,
                    witness: Some(format!("deg={t_deg}_div_by_deg={g_deg}_c3_verified")),
                    receipt: Some(receipt),
                });
            }
        }
    }
    None
}

/// If `p` is strictly linear in some variable `vid` with a non-zero CONSTANT coefficient `c`,
/// return `(vid, repl)` where `vid == repl` is equivalent to `p == 0`.
fn solve_poly_linear_var(p: &Poly) -> Option<(u16, Poly)> {
    // Gather all variables in `p`
    let mut vars: Vec<u16> = Vec::new();
    for mon in p.terms.keys() {
        for &(v, _) in &mon.0 {
            if !vars.contains(&v) {
                vars.push(v);
            }
        }
    }
    for vid in vars {
        let mut coeff_v: Option<BigRat> = None;
        let mut linear_ok = true;
        let mut rest = Poly::zero();
        for (mon, c) in &p.terms {
            let deg_v = mon.0.iter().find(|(v, _)| *v == vid).map(|(_, e)| *e).unwrap_or(0);
            if deg_v == 0 {
                rest = rest.add(&poly_single_term(mon.clone(), c.clone()));
            } else if deg_v == 1 && mon.0.len() == 1 {
                coeff_v = Some(c.clone());
            } else {
                linear_ok = false;
                break;
            }
        }
        if linear_ok {
            if let Some(cv) = coeff_v {
                if !cv.is_zero() {
                    if let Ok(neg_inv) = BigRat::from_i64(-1) / cv {
                        return Some((vid, rest.scale(&neg_inv)));
                    }
                }
            }
        }
    }
    None
}

fn poly_single_term(mon: Monomial, c: BigRat) -> Poly {
    if c.is_zero() {
        return Poly::zero();
    }
    let mut terms = BTreeMap::new();
    terms.insert(mon, c);
    Poly { terms }
}

fn poly_substitute_var(p: &Poly, vid: u16, repl: &Poly) -> Poly {
    let mut acc = Poly::zero();
    for (mon, c) in &p.terms {
        let mut term = Poly::constant(c.clone());
        let mut other_factors = Vec::new();
        let mut deg_v = 0u32;
        for &(v, e) in &mon.0 {
            if v == vid {
                deg_v = e as u32;
            } else {
                other_factors.push((v, e));
            }
        }
        if !other_factors.is_empty() {
            term = term.mul(&poly_single_term(Monomial(other_factors), BigRat::one()));
        }
        for _ in 0..deg_v {
            term = term.mul(repl);
        }
        acc = acc.add(&term);
    }
    acc
}

/// `O6m`: Exact Integer Divisor Enumeration (`WrongAcc == 0`).
///
/// Proves exact integer/natural goals via exhaustive divisor enumeration with anti-vacuity (`sat >= 1`):
/// 1. Product equations `m * n == C` (`1 <= |C| <= 1_000_000`, e.g. `mathd_numbertheory_541`),
/// 2. Bounded integer modulus `1 <= lo <= m <= hi` (`hi - lo <= 1000`) with auxiliary congruence
///    `(x - c) % m == 0` / `x % m == c` eliminated by exact `Z -> Z/mZ` homomorphism (`mathd_numbertheory_780`),
/// 3. Unit-fraction denominator integrality `rat_den(p/q + k/n) == 1` (`n > 0`, `n | k*q`, e.g. `amc12b_2002_p4`).
pub fn prove_divisor_enum(conj: &Conjecture) -> NumberProofResult {
    let fail = NumberProofResult {
        proved: false,
        method: "O6m:divisor_enum_unsolved".into(),
        steps_checked: 0,
        witness: None,
        receipt: None,
    };
    let mut flat_hyps: Vec<MathPred> = Vec::new();
    fn push_flat_de(p: &MathPred, out: &mut Vec<MathPred>) {
        match p {
            MathPred::And(a, b) => {
                push_flat_de(a, out);
                push_flat_de(b, out);
            }
            other => out.push(other.clone()),
        }
    }
    for h in &conj.hypotheses {
        push_flat_de(h, &mut flat_hyps);
    }
    if flat_hyps.is_empty() {
        return fail;
    }

    let mut var_doms: BTreeMap<String, VarDomain> = BTreeMap::new();
    for (v, d) in &conj.vars {
        var_doms.insert(v.clone(), *d);
    }
    let mut all_vars: Vec<String> = Vec::new();
    for h in &flat_hyps {
        h.vars(&mut all_vars);
    }
    conj.goal.vars(&mut all_vars);
    all_vars.sort();
    all_vars.dedup();
    if all_vars.is_empty() || all_vars.len() > 2 {
        return fail;
    }

    let empty: BTreeMap<String, BigRat> = BTreeMap::new();
    let eval_int = |e: &MathExpr| -> Option<i64> {
        let r = e.eval_exact(&empty)?;
        if r.den().to_u64() != Some(1) {
            return None;
        }
        r.num().to_i64()
    };
    let pos_divisors = |c_abs: i64| -> Vec<i64> {
        let mut divs = Vec::new();
        let mut d = 1i64;
        while d.saturating_mul(d) <= c_abs {
            if c_abs % d == 0 {
                divs.push(d);
                if d != c_abs / d {
                    divs.push(c_abs / d);
                }
            }
            d += 1;
        }
        divs.sort_unstable();
        divs
    };

    // Case A: Exact product equation `v1 * v2 == C` for `Nat`/`Int` vars (`1 <= |C| <= 1_000_000`)!
    if all_vars.len() == 2 {
        for h in &flat_hyps {
            let MathPred::Eq(lhs, rhs) = h else { continue };
            let prod_c = match (lhs, rhs) {
                (MathExpr::Mul(a, b), c_expr) | (c_expr, MathExpr::Mul(a, b)) => {
                    match (a.as_ref(), b.as_ref(), eval_int(c_expr)) {
                        (MathExpr::Var(v1), MathExpr::Var(v2), Some(c)) if v1 != v2 => {
                            Some((v1.clone(), v2.clone(), c))
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            let Some((v1, v2, c)) = prod_c else { continue };
            if c == 0 || c.abs() > 1_000_000 {
                continue;
            }
            let d1 = var_doms.get(&v1).copied();
            let d2 = var_doms.get(&v2).copied();
            if !matches!(d1, Some(VarDomain::Nat | VarDomain::Int))
                || !matches!(d2, Some(VarDomain::Nat | VarDomain::Int))
            {
                continue;
            }
            let divs = pos_divisors(c.abs());
            let mut candidates: Vec<(i64, i64)> = Vec::with_capacity(divs.len() * 2);
            for &d in &divs {
                candidates.push((d, c / d));
                candidates.push((-d, c / (-d)));
            }
            let mut sat_cases = 0usize;
            let mut checked = 0usize;
            let mut all_ok = true;
            for (a, b) in candidates {
                if (d1 == Some(VarDomain::Nat) && a < 0) || (d2 == Some(VarDomain::Nat) && b < 0) {
                    continue;
                }
                checked += 1;
                let mut env = BTreeMap::new();
                env.insert(v1.clone(), BigRat::from_i64(a));
                env.insert(v2.clone(), BigRat::from_i64(b));
                let mut hyps_ok = true;
                for hh in &flat_hyps {
                    match hh.eval_exact(&env) {
                        Some(true) => {}
                        Some(false) => {
                            hyps_ok = false;
                            break;
                        }
                        None => {
                            all_ok = false;
                            break;
                        }
                    }
                }
                if !all_ok {
                    break;
                }
                if !hyps_ok {
                    continue;
                }
                sat_cases += 1;
                if conj.goal.eval_exact(&env) != Some(true) {
                    all_ok = false;
                    break;
                }
            }
            if all_ok && sat_cases >= 1 {
                return make_o6_receipt(
                    conj,
                    "O6m:DivisorEnum(ProductFactor)",
                    checked,
                    format!("prod_c={c}, checked={checked}, sat={sat_cases}"),
                );
            }
        }
    }

    // Case B: Bounded modulus `1 <= lo <= m <= hi` (`hi - lo <= 1000`) + modular substitution
    // `(x - c) % m == 0` / `x % m == c` where `x` is absent from goal and only appears in integer-poly `% m` hyps!
    if all_vars.len() == 2 {
        fn expr_is_int_poly_in(e: &MathExpr, x: &str, empty: &BTreeMap<String, BigRat>) -> bool {
            match e {
                MathExpr::IntLit(_) => true,
                MathExpr::Var(v) => v == x,
                MathExpr::Neg(a) | MathExpr::Pow(a, _) => expr_is_int_poly_in(a, x, empty),
                MathExpr::Add(a, b) | MathExpr::Sub(a, b) | MathExpr::Mul(a, b) => {
                    expr_is_int_poly_in(a, x, empty) && expr_is_int_poly_in(b, x, empty)
                }
                MathExpr::PowExpr(_, _) => {
                    if let Some(r) = e.eval_exact(empty) {
                        r.den().to_u64() == Some(1)
                    } else {
                        false
                    }
                }
                _ => false,
            }
        }

        let mut gvars = Vec::new();
        conj.goal.vars(&mut gvars);
        for m_var in &all_vars {
            if !matches!(var_doms.get(m_var), Some(VarDomain::Nat | VarDomain::Int)) {
                continue;
            }
            let x_var = all_vars.iter().find(|v| *v != m_var).unwrap();
            if !matches!(var_doms.get(x_var), Some(VarDomain::Nat | VarDomain::Int)) {
                continue;
            }
            if gvars.iter().any(|v| v == x_var) {
                continue;
            }
            // Extract finite bounds on `m_var`
            let mut lo: Option<i64> = if var_doms.get(m_var) == Some(&VarDomain::Nat) { Some(0) } else { None };
            let mut hi: Option<i64> = None;
            for h in &flat_hyps {
                match h {
                    MathPred::Le(a, MathExpr::Var(v)) if v == m_var => {
                        if let Some(c) = eval_int(a) { lo = Some(lo.map_or(c, |p| p.max(c))); }
                    }
                    MathPred::Lt(a, MathExpr::Var(v)) if v == m_var => {
                        if let Some(c) = eval_int(a) { lo = Some(lo.map_or(c + 1, |p| p.max(c + 1))); }
                    }
                    MathPred::Ge(MathExpr::Var(v), a) if v == m_var => {
                        if let Some(c) = eval_int(a) { lo = Some(lo.map_or(c, |p| p.max(c))); }
                    }
                    MathPred::Gt(MathExpr::Var(v), a) if v == m_var => {
                        if let Some(c) = eval_int(a) { lo = Some(lo.map_or(c + 1, |p| p.max(c + 1))); }
                    }
                    MathPred::Le(MathExpr::Var(v), a) if v == m_var => {
                        if let Some(c) = eval_int(a) { hi = Some(hi.map_or(c, |p| p.min(c))); }
                    }
                    MathPred::Lt(MathExpr::Var(v), a) if v == m_var => {
                        if let Some(c) = eval_int(a) { hi = Some(hi.map_or(c - 1, |p| p.min(c - 1))); }
                    }
                    MathPred::Ge(a, MathExpr::Var(v)) if v == m_var => {
                        if let Some(c) = eval_int(a) { hi = Some(hi.map_or(c, |p| p.min(c))); }
                    }
                    MathPred::Gt(a, MathExpr::Var(v)) if v == m_var => {
                        if let Some(c) = eval_int(a) { hi = Some(hi.map_or(c - 1, |p| p.min(c - 1))); }
                    }
                    _ => {}
                }
            }
            let (Some(lo_v), Some(hi_v)) = (lo, hi) else { continue };
            if lo_v < 1 || hi_v < lo_v || (hi_v - lo_v) > 1000 {
                continue;
            }
            // Find `(x - c) % m == 0` / `(c - x) % m == 0` / `(x + c) % m == 0` / `x % m == c`
            let mut x_res: Option<i64> = None;
            for h in &flat_hyps {
                let MathPred::Eq(a, b) = h else { continue };
                for (lhs, rhs) in [(a, b), (b, a)] {
                    let MathExpr::Mod(inner, mod_e) = lhs else { continue };
                    let MathExpr::Var(mv) = mod_e.as_ref() else { continue };
                    if mv != m_var {
                        continue;
                    }
                    let Some(rv) = eval_int(rhs) else { continue };
                    if rv == 0 {
                        match inner.as_ref() {
                            MathExpr::Sub(u, w) => {
                                if matches!(u.as_ref(), MathExpr::Var(xv) if xv == x_var) {
                                    if let Some(c) = eval_int(w) { x_res = Some(c); }
                                } else if matches!(w.as_ref(), MathExpr::Var(xv) if xv == x_var) {
                                    if let Some(c) = eval_int(u) { x_res = Some(c); }
                                }
                            }
                            MathExpr::Add(u, w) => {
                                if matches!(u.as_ref(), MathExpr::Var(xv) if xv == x_var) {
                                    if let Some(c) = eval_int(w) { x_res = Some(-c); }
                                } else if matches!(w.as_ref(), MathExpr::Var(xv) if xv == x_var) {
                                    if let Some(c) = eval_int(u) { x_res = Some(-c); }
                                }
                            }
                            MathExpr::Var(xv) if xv == x_var => {
                                x_res = Some(0);
                            }
                            _ => {}
                        }
                    } else if matches!(inner.as_ref(), MathExpr::Var(xv) if xv == x_var) {
                        x_res = Some(rv);
                    }
                }
            }
            let Some(c_val) = x_res else { continue };
            // Verify EVERY hyp mentioning `x_var` is strictly a polynomial-mod-`m_var` congruence!
            let all_x_hyps_mod_poly = flat_hyps.iter().all(|h| {
                let mut hv = Vec::new();
                h.vars(&mut hv);
                if !hv.iter().any(|v| v == x_var) {
                    return true;
                }
                match h {
                    MathPred::Eq(a, b) | MathPred::Ne(a, b) => {
                        let check_side = |lhs: &MathExpr, rhs: &MathExpr| -> bool {
                            let mut rv = Vec::new();
                            rhs.vars(&mut rv);
                            if rv.iter().any(|v| v == x_var) {
                                return false;
                            }
                            if let MathExpr::Mod(inner, mod_e) = lhs {
                                matches!(mod_e.as_ref(), MathExpr::Var(mv) if mv == m_var)
                                    && expr_is_int_poly_in(inner, x_var, &empty)
                            } else {
                                false
                            }
                        };
                        check_side(a, b) || check_side(b, a)
                    }
                    _ => false,
                }
            });
            if !all_x_hyps_mod_poly {
                continue;
            }
            let x_is_nat = var_doms.get(x_var) == Some(&VarDomain::Nat);
            let mut sat_cases = 0usize;
            let mut checked = 0usize;
            let mut all_ok = true;
            for mv in lo_v..=hi_v {
                checked += 1;
                let xv = if x_is_nat { c_val.rem_euclid(mv) } else { c_val };
                let mut env = BTreeMap::new();
                env.insert(m_var.clone(), BigRat::from_i64(mv));
                env.insert(x_var.clone(), BigRat::from_i64(xv));
                let mut hyps_ok = true;
                for hh in &flat_hyps {
                    match hh.eval_exact(&env) {
                        Some(true) => {}
                        Some(false) => {
                            hyps_ok = false;
                            break;
                        }
                        None => {
                            all_ok = false;
                            break;
                        }
                    }
                }
                if !all_ok {
                    break;
                }
                if !hyps_ok {
                    continue;
                }
                sat_cases += 1;
                if conj.goal.eval_exact(&env) != Some(true) {
                    all_ok = false;
                    break;
                }
            }
            if all_ok && sat_cases >= 1 {
                return make_o6_receipt(
                    conj,
                    "O6m:DivisorEnum(BoundedModSubst)",
                    checked,
                    format!("m={lo_v}..={hi_v}, x_mod={c_val}, sat={sat_cases}"),
                );
            }
        }
    }

    // Case C: Unit-fraction denominator integrality `rat_den(p/q + k/n) == 1` (`n > 0`, `n | |k|*q`)!
    if all_vars.len() == 1 {
        let vname = &all_vars[0];
        if matches!(var_doms.get(vname), Some(VarDomain::Nat | VarDomain::Int)) {
            let v_is_pos = flat_hyps.iter().any(|h| match h {
                MathPred::Lt(a, MathExpr::Var(v)) | MathPred::Gt(MathExpr::Var(v), a) if v == vname => {
                    eval_int(a).map(|c| c >= 0).unwrap_or(false)
                }
                MathPred::Le(a, MathExpr::Var(v)) | MathPred::Ge(MathExpr::Var(v), a) if v == vname => {
                    eval_int(a).map(|c| c >= 1).unwrap_or(false)
                }
                _ => false,
            });
            if v_is_pos {
                fn split_const_and_inv(
                    e: &MathExpr,
                    vname: &str,
                    empty: &BTreeMap<String, BigRat>,
                ) -> Option<(BigRat, BigRat)> {
                    if let Some(c) = e.eval_exact(empty) {
                        return Some((c, BigRat::zero()));
                    }
                    match e {
                        MathExpr::Div(num, den) => {
                            if matches!(den.as_ref(), MathExpr::Var(v) if v == vname) {
                                let k = num.eval_exact(empty)?;
                                Some((BigRat::zero(), k))
                            } else {
                                None
                            }
                        }
                        MathExpr::Neg(a) => {
                            let (c, k) = split_const_and_inv(a, vname, empty)?;
                            Some((-c, -k))
                        }
                        MathExpr::Add(a, b) => {
                            let (c1, k1) = split_const_and_inv(a, vname, empty)?;
                            let (c2, k2) = split_const_and_inv(b, vname, empty)?;
                            Some((c1 + c2, k1 + k2))
                        }
                        MathExpr::Sub(a, b) => {
                            let (c1, k1) = split_const_and_inv(a, vname, empty)?;
                            let (c2, k2) = split_const_and_inv(b, vname, empty)?;
                            Some((c1 - c2, k1 - k2))
                        }
                        _ => None,
                    }
                }
                for h in &flat_hyps {
                    let MathPred::Eq(a, b) = h else { continue };
                    let inner_opt = match (a, b) {
                        (MathExpr::RatDen(inner), rhs) | (rhs, MathExpr::RatDen(inner))
                            if eval_int(rhs) == Some(1) =>
                        {
                            Some(inner.as_ref())
                        }
                        _ => None,
                    };
                    let Some(inner) = inner_opt else { continue };
                    let Some((c_rat, k_rat)) = split_const_and_inv(inner, vname, &empty) else {
                        continue;
                    };
                    if k_rat.is_zero() {
                        continue;
                    }
                    let Some(q) = c_rat.den().to_u64() else { continue };
                    let Some(k_num) = k_rat.num().to_i64() else { continue };
                    let bound = (k_num.abs() as i128).saturating_mul(q as i128);
                    if bound < 1 || bound > 1_000_000 {
                        continue;
                    }
                    let divs = pos_divisors(bound as i64);
                    let mut sat_cases = 0usize;
                    let mut checked = 0usize;
                    let mut all_ok = true;
                    for d in divs {
                        checked += 1;
                        let mut env = BTreeMap::new();
                        env.insert(vname.clone(), BigRat::from_i64(d));
                        let mut hyps_ok = true;
                        for hh in &flat_hyps {
                            match hh.eval_exact(&env) {
                                Some(true) => {}
                                Some(false) => {
                                    hyps_ok = false;
                                    break;
                                }
                                None => {
                                    all_ok = false;
                                    break;
                                }
                            }
                        }
                        if !all_ok {
                            break;
                        }
                        if !hyps_ok {
                            continue;
                        }
                        sat_cases += 1;
                        if conj.goal.eval_exact(&env) != Some(true) {
                            all_ok = false;
                            break;
                        }
                    }
                    if all_ok && sat_cases >= 1 {
                        return make_o6_receipt(
                            conj,
                            "O6m:DivisorEnum(UnitFracDen)",
                            checked,
                            format!("bound={bound}, checked={checked}, sat={sat_cases}"),
                        );
                    }
                }
            }
        }
    }

    fail
}

#[cfg(test)]
mod o6i_log_tests {
    use super::*;
    use crate::ast_math::{Conjecture, MathExpr, MathPred, VarDomain};

    #[test]
    fn test_log_homomorphism_rejects_zero_mul() {
        // `x = 0 |- ln(x * 2) = ln(x) + ln(2)` is FALSE (ln 0 undefined / 0 in Lean), must NOT be proved.
        let false_conj = Conjecture {
            name: "o6i_zero_mul".into(),
            domain: "math".into(),
            vars: vec![("x".to_string(), VarDomain::Real)],
            hypotheses: vec![MathPred::Eq(MathExpr::Var("x".into()), MathExpr::IntLit(0))],
            goal: MathPred::Eq(
                MathExpr::Ln(Box::new(MathExpr::Mul(
                    Box::new(MathExpr::Var("x".into())),
                    Box::new(MathExpr::IntLit(2)),
                ))),
                MathExpr::Add(
                    Box::new(MathExpr::Ln(Box::new(MathExpr::Var("x".into())))),
                    Box::new(MathExpr::Ln(Box::new(MathExpr::IntLit(2)))),
                ),
            ),
            description: String::new(),
        };
        let res = prove_log_algebraic(&false_conj);
        assert!(!res.proved, "soundness: x = 0 must not prove ln(x * 2) = ln(x) + ln(2)");

        // `0 < x |- ln(x * 2) = ln(x) + ln(2)` IS proved via the homomorphism lowering.
        let true_conj = Conjecture {
            name: "o6i_pos_mul".into(),
            domain: "math".into(),
            vars: vec![("x".to_string(), VarDomain::PosReal)],
            hypotheses: vec![],
            goal: MathPred::Eq(
                MathExpr::Ln(Box::new(MathExpr::Mul(
                    Box::new(MathExpr::Var("x".into())),
                    Box::new(MathExpr::IntLit(2)),
                ))),
                MathExpr::Add(
                    Box::new(MathExpr::Ln(Box::new(MathExpr::Var("x".into())))),
                    Box::new(MathExpr::Ln(Box::new(MathExpr::IntLit(2)))),
                ),
            ),
            description: String::new(),
        };
        let res2 = prove_log_algebraic(&true_conj);
        assert!(res2.proved, "0 < x must prove ln(x * 2) = ln(x) + ln(2)");
    }

    #[test]
    fn test_half_integer_power_and_exact_radical_nonneg() {
        use crate::ast_math::parse_pred;
        use crate::oracle_falsify::FalsifyBudget;
        use crate::search::{ProofSession, SearchVerdict};

        let mut sess = ProofSession::new_stateless();
        let fb = FalsifyBudget::default();

        // 1. Positive & exact-sub radical half-integer powers prove cleanly via `eliminate_sqrt_subexprs`
        for (name, goal_s) in [
            ("rad_pos_3_2", "(52 + 6 * sqrt(43)) ^ (3 / 2) == (52 + 6 * sqrt(43)) * sqrt(52 + 6 * sqrt(43))"),
            ("rad_sub_3_2", "(52 - 6 * sqrt(43)) ^ (3 / 2) == (52 - 6 * sqrt(43)) * sqrt(52 - 6 * sqrt(43))"),
        ] {
            let c = Conjecture {
                name: name.into(),
                domain: "algebra".into(),
                vars: vec![],
                hypotheses: vec![],
                goal: parse_pred(goal_s).unwrap(),
                description: goal_s.into(),
            };
            let rep = sess.prove_conjecture(&c, &fb);
            assert_eq!(rep.verdict, SearchVerdict::Proved, "expected Proved for {name}: {:?}", rep);
        }

        // 2. Soundness (WrongAcc == 0): negative base & false mutations MUST NOT be proved!
        for (name, vars, goal_s) in [
            ("rad_false_zero", vec![], "(52 + 6 * sqrt(43)) ^ (3 / 2) == 0"),
            ("rad_neg_base", vec![], "(-1) ^ (3 / 2) == (-1) * sqrt(-1)"),
            ("rad_unconstrained_sub", vec![("x".into(), VarDomain::Real)], "(1 - x) ^ (3 / 2) == (1 - x) * sqrt(1 - x)"),
        ] {
            let c = Conjecture {
                name: name.into(),
                domain: "algebra".into(),
                vars,
                hypotheses: vec![],
                goal: parse_pred(goal_s).unwrap(),
                description: goal_s.into(),
            };
            let rep = sess.prove_conjecture(&c, &fb);
            assert_ne!(rep.verdict, SearchVerdict::Proved, "WrongAcc violation for {name}: {:?}", rep);
        }
    }

    #[test]
    fn test_large_common_base_powers() {
        use crate::ast_math::parse_pred;
        use crate::oracle_falsify::FalsifyBudget;
        use crate::search::{ProofSession, SearchVerdict};
        let mut sess = ProofSession::new_stateless();
        let fb = FalsifyBudget::default();
        for (name, goal_s) in [
            ("pow2", "(-(2 ^ 2023) + (2 ^ 2022)) == (-(2 ^ 2022))"),
            ("pow3", "((3 ^ 1959) * ((3 ^ 64) + 1) / 2) == (((3 ^ 2023) + (3 ^ 1959)) / 2)"),
        ] {
            let c = Conjecture { name: name.into(), domain: "algebra".into(), vars: vec![], hypotheses: vec![], goal: parse_pred(goal_s).unwrap(), description: goal_s.into() };
            let rep = sess.prove_conjecture(&c, &fb);
            assert_eq!(rep.verdict, SearchVerdict::Proved, "expected Proved for {name}: {:?}", rep);
        }
        for (name, goal_s) in [
            ("pow2_false", "(-(2 ^ 2023) + (2 ^ 2022)) == (2 ^ 2022)"),
            ("pow3_false", "((3 ^ 1959) * ((3 ^ 64) + 1)) == (3 ^ 2023)"),
        ] {
            let c = Conjecture { name: name.into(), domain: "algebra".into(), vars: vec![], hypotheses: vec![], goal: parse_pred(goal_s).unwrap(), description: goal_s.into() };
            let rep = sess.prove_conjecture(&c, &fb);
            assert_ne!(rep.verdict, SearchVerdict::Proved, "WrongAcc violation for {name}: {:?}", rep);
        }
    }

    #[test]
    fn test_mod_disjunction_pow_div_and_exp_const_fold() {
        use crate::ast_math::parse_pred;
        use crate::oracle_falsify::FalsifyBudget;
        use crate::search::{ProofSession, SearchVerdict};
        let mut sess = ProofSession::new_stateless();
        let fb = FalsifyBudget::default();

        // 1. Modular residue disjunctions over Int
        for (name, goal_s) in [
            ("sq_mod4", "a ^ 2 % 4 == 0 || a ^ 2 % 4 == 1"),
            ("sq_mod3", "a ^ 2 % 3 == 0 || a ^ 2 % 3 == 1"),
        ] {
            let c = Conjecture {
                name: name.into(),
                domain: "number_theory".into(),
                vars: vec![("a".into(), VarDomain::Int)],
                hypotheses: vec![],
                goal: parse_pred(goal_s).unwrap(),
                description: goal_s.into(),
            };
            let rep = sess.prove_conjecture(&c, &fb);
            assert_eq!(rep.verdict, SearchVerdict::Proved, "expected Proved for {name}: {:?}", rep);
        }
        // False mutation MUST NOT prove (`WrongAcc == 0`)
        let bad_disj = Conjecture {
            name: "sq_mod4_bad".into(),
            domain: "number_theory".into(),
            vars: vec![("a".into(), VarDomain::Int)],
            hypotheses: vec![],
            goal: parse_pred("a ^ 2 % 4 == 0 || a ^ 2 % 4 == 2").unwrap(),
            description: "false".into(),
        };
        assert_ne!(sess.prove_conjecture(&bad_disj, &fb).verdict, SearchVerdict::Proved);

        // 2. `n != 0 |- (4 ^ n) % 2 == 0` over Nat (and false without `n != 0`)
        let pow_div_ok = Conjecture {
            name: "two_dvd_4expn".into(),
            domain: "number_theory".into(),
            vars: vec![("n".into(), VarDomain::Nat)],
            hypotheses: vec![parse_pred("n != 0").unwrap()],
            goal: parse_pred("(4 ^ n) % 2 == 0").unwrap(),
            description: "2 | 4^n for n != 0".into(),
        };
        assert_eq!(sess.prove_conjecture(&pow_div_ok, &fb).verdict, SearchVerdict::Proved);

        let pow_div_bad = Conjecture {
            name: "two_dvd_4expn_no_hyp".into(),
            domain: "number_theory".into(),
            vars: vec![("n".into(), VarDomain::Nat)],
            hypotheses: vec![],
            goal: parse_pred("(4 ^ n) % 2 == 0").unwrap(),
            description: "false at n=0".into(),
        };
        assert_ne!(sess.prove_conjecture(&pow_div_bad, &fb).verdict, SearchVerdict::Proved);

        // 3. `4 ^ b + 2 ^ 3 == 12 |- b == 1`
        let exp_eq = Conjecture {
            name: "mathd_alg_59".into(),
            domain: "algebra".into(),
            vars: vec![("b".into(), VarDomain::Real)],
            hypotheses: vec![parse_pred("4 ^ b + 2 ^ 3 == 12").unwrap()],
            goal: parse_pred("b == 1").unwrap(),
            description: "4^b + 2^3 = 12".into(),
        };
        assert_eq!(sess.prove_conjecture(&exp_eq, &fb).verdict, SearchVerdict::Proved);
    }
}
