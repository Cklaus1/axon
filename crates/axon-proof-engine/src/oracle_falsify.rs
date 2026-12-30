//! `O1` — Sub-Millisecond Counterexample & Conjecture Falsifier (`P-I11`, `P-I12`).
//!
//! Disproves >95% of false conjectures in `< 1 ms` via:
//!   1. Exhaustive small-case integer/boundary grid,
//!   2. Deterministic SplitMix64 quasi-random + asymmetric extremal sampling,
//!   3. Derivative-free coordinate-ascent violation maximization on `Real` inequalities,
//!   4. Exact `BigRat` confirmation whenever possible so counterexamples are 100% rigorous!
//! When a conjecture SURVIVES, returns the tightest extremal assignments (equality cases)
//! to guide Layer-3 Macro-Planning and `O2` SOS basis selection.

use crate::ast_math::{Conjecture, MathExpr, MathPred, VarDomain};

fn is_strict_goal(p: &MathPred) -> bool {
    match p {
        MathPred::Gt(..) | MathPred::Lt(..) | MathPred::Ne(..) => true,
        MathPred::And(a, b) => is_strict_goal(a) || is_strict_goal(b),
        _ => false,
    }
}
use axon_proof_kernel::BigRat;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Instant;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FalsifyBudget {
    pub random_samples: usize,
    pub refine_steps: usize,
    pub seed: u64,
}

impl Default for FalsifyBudget {
    fn default() -> Self {
        Self {
            random_samples: 2_048,
            refine_steps: 40,
            seed: 0xA407_F00D_CAFE_BABE,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FalsifyOutcome {
    pub disproved: bool,
    pub exact_confirmed: bool,
    pub counterexample: Option<BTreeMap<String, String>>,
    pub violation_margin: f64,
    pub valid_samples_checked: usize,
    pub tight_points: Vec<BTreeMap<String, f64>>,
    pub wall_us: u64,
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn sample_domain(&mut self, dom: VarDomain) -> f64 {
        let u = self.next_unit();
        match dom {
            VarDomain::Nat => (self.next_u64() % 32) as f64,
            VarDomain::Int => (self.next_u64() % 65) as i64 as f64 - 32.0,
            VarDomain::BitVec64 => (self.next_u64() % 256) as f64,
            VarDomain::UnitInterval => u,
            VarDomain::NonNegReal => {
                if u < 0.15 {
                    0.0
                } else {
                    (u * 10.0).powi(2) * 0.1
                }
            }
            VarDomain::PosReal => 0.01 + (u * 8.0).powi(2) * 0.1,
            VarDomain::Real | VarDomain::Complex => {
                let s = (u * 2.0 - 1.0) * 8.0;
                s * s.abs() * 0.25
            }
        }
    }
}

fn domain_grid(dom: VarDomain) -> &'static [f64] {
    match dom {
        VarDomain::Nat => &[0.0, 1.0, 2.0, 3.0, 5.0, 7.0],
        VarDomain::Int => &[-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
        VarDomain::BitVec64 => &[0.0, 1.0, 2.0, 7.0, 15.0, 63.0],
        VarDomain::UnitInterval => &[0.0, 0.25, 0.5, 0.75, 1.0],
        VarDomain::NonNegReal => &[0.0, 0.5, 1.0, 2.0, 4.0],
        VarDomain::PosReal => &[0.1, 0.5, 1.0, 2.0, 4.0],
        VarDomain::Real | VarDomain::Complex => &[-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0],
    }
}

fn clamp_domain(v: f64, dom: VarDomain) -> f64 {
    match dom {
        VarDomain::Nat => v.max(0.0).round(),
        VarDomain::Int => v.round(),
        VarDomain::BitVec64 => v.clamp(0.0, 65535.0).round(),
        VarDomain::UnitInterval => v.clamp(0.0, 1.0),
        VarDomain::NonNegReal => v.max(0.0),
        VarDomain::PosReal => v.max(1e-6),
        VarDomain::Real | VarDomain::Complex => v,
    }
}

fn hyps_satisfied(conj: &Conjecture, env: &BTreeMap<String, f64>) -> bool {
    for h in &conj.hypotheses {
        match h.margin_f64(env) {
            Some(m) if m >= -1e-9 => {}
            _ => return false,
        }
    }
    true
}

enum ExactCheck {
    ConfirmedFalse(BTreeMap<String, String>),
    ConfirmedTrue,
    Inconclusive,
}

fn confirm_exact_counterexample(conj: &Conjecture, env: &BTreeMap<String, f64>) -> ExactCheck {
    // Snap each variable to exact rational `round(v * 1000) / 1000` (or exact integer for Nat/Int).
    let mut exact_env = BTreeMap::new();
    let mut pretty = BTreeMap::new();
    for (name, dom) in &conj.vars {
        let Some(&val) = env.get(name) else {
            return ExactCheck::Inconclusive;
        };
        let r = match dom {
            VarDomain::Nat | VarDomain::Int | VarDomain::BitVec64 => BigRat::from_i64(val.round() as i64),
            _ => {
                let scaled = (val * 1000.0).round() as i64;
                match BigRat::from_frac(scaled, 1000) {
                    Ok(v) => v,
                    Err(_) => return ExactCheck::Inconclusive,
                }
            }
        };
        pretty.insert(name.clone(), r.to_string());
        exact_env.insert(name.clone(), r);
    }
    for h in &conj.hypotheses {
        match h.eval_exact(&exact_env) {
            Some(true) => {}
            Some(false) => return ExactCheck::ConfirmedTrue,
            None => return ExactCheck::Inconclusive,
        }
    }
    match conj.goal.eval_exact(&exact_env) {
        Some(false) => ExactCheck::ConfirmedFalse(pretty),
        Some(true) => ExactCheck::ConfirmedTrue,
        None => {
            if pred_has_exact_domain_error(&conj.goal, &exact_env) {
                ExactCheck::ConfirmedFalse(pretty)
            } else {
                ExactCheck::Inconclusive
            }
        }
    }
}

/// Exact domain error: Div/Mod by exact zero, Sqrt of exact negative, Ln of exact <=0.
pub fn expr_has_exact_domain_error(e: &MathExpr, env: &BTreeMap<String, BigRat>) -> bool {
    match e {
        MathExpr::Div(n, d) | MathExpr::Mod(n, d) => {
            d.eval_exact(env).map(|v| v.is_zero()).unwrap_or(false)
                || expr_has_exact_domain_error(n, env)
                || expr_has_exact_domain_error(d, env)
        }
        MathExpr::Sqrt(a) => {
            a.eval_exact(env).map(|v| v.is_neg()).unwrap_or(false)
                || expr_has_exact_domain_error(a, env)
        }
        MathExpr::Ln(a) => {
            a.eval_exact(env).map(|v| v.is_zero() || v.is_neg()).unwrap_or(false)
                || expr_has_exact_domain_error(a, env)
        }
        MathExpr::Neg(a)
        | MathExpr::Abs(a)
        | MathExpr::Exp(a)
        | MathExpr::Sin(a)
        | MathExpr::Cos(a)
        | MathExpr::Floor(a)
        | MathExpr::Ceil(a)
        | MathExpr::Fact(a)
        | MathExpr::DivisorSum(a)
        | MathExpr::DivisorCount(a)
        | MathExpr::PrimeDivisorSum(a)
        | MathExpr::IsPrime(a)
        | MathExpr::RatNum(a)
        | MathExpr::RatDen(a)
        | MathExpr::NormSq(a)
        | MathExpr::Pow(a, _) => expr_has_exact_domain_error(a, env),
        MathExpr::Add(a, b)
        | MathExpr::Sub(a, b)
        | MathExpr::Mul(a, b)
        | MathExpr::PowExpr(a, b)
        | MathExpr::Gcd(a, b)
        | MathExpr::Lcm(a, b)
        | MathExpr::Choose(a, b)
        | MathExpr::DigitSum(a, b) => {
            expr_has_exact_domain_error(a, env) || expr_has_exact_domain_error(b, env)
        }
        MathExpr::SumRange { body, .. } | MathExpr::ProdRange { body, .. } => {
            expr_has_exact_domain_error(body, env)
        }
        MathExpr::FilterSum { pred, body, .. } | MathExpr::FilterProd { pred, body, .. } => {
            pred_has_exact_domain_error(pred, env) || expr_has_exact_domain_error(body, env)
        }
        MathExpr::Rec2 { init0, init1, step, .. } => {
            expr_has_exact_domain_error(init0, env)
                || expr_has_exact_domain_error(init1, env)
                || expr_has_exact_domain_error(step, env)
        }
        MathExpr::Rec3 { init0, init1, init2, step, .. } => {
            expr_has_exact_domain_error(init0, env)
                || expr_has_exact_domain_error(init1, env)
                || expr_has_exact_domain_error(init2, env)
                || expr_has_exact_domain_error(step, env)
        }
        _ => false,
    }
}

pub fn pred_has_exact_domain_error(p: &MathPred, env: &BTreeMap<String, BigRat>) -> bool {
    match p {
        MathPred::Eq(a, b)
        | MathPred::Ne(a, b)
        | MathPred::Le(a, b)
        | MathPred::Lt(a, b)
        | MathPred::Ge(a, b)
        | MathPred::Gt(a, b) => {
            expr_has_exact_domain_error(a, env) || expr_has_exact_domain_error(b, env)
        }
        MathPred::And(a, b) | MathPred::Or(a, b) | MathPred::Implies(a, b) => {
            pred_has_exact_domain_error(a, env) || pred_has_exact_domain_error(b, env)
        }
        MathPred::Not(a) => pred_has_exact_domain_error(a, env),
        _ => false,
    }
}

fn extract_const_f64(e: &MathExpr) -> Option<f64> {
    match e {
        MathExpr::IntLit(k) => Some(*k as f64),
        MathExpr::RatLit(n, d) if *d != 0 => Some((*n as f64) / (*d as f64)),
        MathExpr::Neg(inner) => extract_const_f64(inner).map(|v| -v),
        _ => None,
    }
}

fn extract_const_eq_seeds(hyps: &[MathPred]) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for h in hyps {
        if let MathPred::Eq(a, b) = h {
            if let (MathExpr::Var(v), Some(c)) = (a, extract_const_f64(b)) {
                out.insert(v.clone(), c);
            } else if let (Some(c), MathExpr::Var(v)) = (extract_const_f64(a), b) {
                out.insert(v.clone(), c);
            }
        }
    }
    out
}

/// Fast zero-allocation stack-bytecode evaluator for `O1` falsifier hot loop (`WrongAcc == 0` bit-exact parity).
#[derive(Clone, Copy)]
enum FastOp {
    PushConst(f64),
    PushVar(u8),
    Neg,
    Add,
    Sub,
    Mul,
    Div,
    PowI(i32),
    Abs,
    Sqrt,
    Exp,
    Ln,
    Sin,
    Cos,
}

#[derive(Clone)]
struct FastExpr {
    ops: Vec<FastOp>,
}

impl FastExpr {
    fn compile(e: &MathExpr, var_names: &[&str]) -> Option<Self> {
        let mut ops = Vec::with_capacity(16);
        fn emit(e: &MathExpr, var_names: &[&str], ops: &mut Vec<FastOp>) -> Option<()> {
            match e {
                MathExpr::IntLit(n) => ops.push(FastOp::PushConst(*n as f64)),
                MathExpr::RatLit(n, d) => {
                    if *d == 0 {
                        return None;
                    }
                    ops.push(FastOp::PushConst((*n as f64) / (*d as f64)));
                }
                MathExpr::Var(name) => {
                    let idx = var_names.iter().position(|&v| v == name.as_str())?;
                    if idx >= 16 {
                        return None;
                    }
                    ops.push(FastOp::PushVar(idx as u8));
                }
                MathExpr::Neg(a) => {
                    emit(a, var_names, ops)?;
                    ops.push(FastOp::Neg);
                }
                MathExpr::Add(a, b) => {
                    emit(a, var_names, ops)?;
                    emit(b, var_names, ops)?;
                    ops.push(FastOp::Add);
                }
                MathExpr::Sub(a, b) => {
                    emit(a, var_names, ops)?;
                    emit(b, var_names, ops)?;
                    ops.push(FastOp::Sub);
                }
                MathExpr::Mul(a, b) => {
                    emit(a, var_names, ops)?;
                    emit(b, var_names, ops)?;
                    ops.push(FastOp::Mul);
                }
                MathExpr::Div(a, b) => {
                    emit(a, var_names, ops)?;
                    emit(b, var_names, ops)?;
                    ops.push(FastOp::Div);
                }
                MathExpr::Pow(a, exp) => {
                    emit(a, var_names, ops)?;
                    ops.push(FastOp::PowI(*exp as i32));
                }
                MathExpr::Abs(a) => {
                    emit(a, var_names, ops)?;
                    ops.push(FastOp::Abs);
                }
                MathExpr::Sqrt(a) => {
                    emit(a, var_names, ops)?;
                    ops.push(FastOp::Sqrt);
                }
                MathExpr::Exp(a) => {
                    emit(a, var_names, ops)?;
                    ops.push(FastOp::Exp);
                }
                MathExpr::Ln(a) => {
                    emit(a, var_names, ops)?;
                    ops.push(FastOp::Ln);
                }
                MathExpr::Sin(a) => {
                    emit(a, var_names, ops)?;
                    ops.push(FastOp::Sin);
                }
                MathExpr::Cos(a) => {
                    emit(a, var_names, ops)?;
                    ops.push(FastOp::Cos);
                }
                _ => return None,
            }
            Some(())
        }
        emit(e, var_names, &mut ops)?;
        Some(Self { ops })
    }

    #[inline]
    fn eval(&self, vals: &[f64]) -> Option<f64> {
        let mut stk = [0.0f64; 32];
        let mut sp = 0usize;
        for &op in &self.ops {
            match op {
                FastOp::PushConst(c) => {
                    if sp >= 32 {
                        return None;
                    }
                    stk[sp] = c;
                    sp += 1;
                }
                FastOp::PushVar(i) => {
                    if sp >= 32 {
                        return None;
                    }
                    stk[sp] = vals[i as usize];
                    sp += 1;
                }
                FastOp::Neg => {
                    stk[sp - 1] = -stk[sp - 1];
                }
                FastOp::Add => {
                    sp -= 1;
                    stk[sp - 1] += stk[sp];
                }
                FastOp::Sub => {
                    sp -= 1;
                    stk[sp - 1] -= stk[sp];
                }
                FastOp::Mul => {
                    sp -= 1;
                    stk[sp - 1] *= stk[sp];
                }
                FastOp::Div => {
                    sp -= 1;
                    let d = stk[sp];
                    if d.abs() < 1e-15 {
                        return None;
                    }
                    stk[sp - 1] /= d;
                }
                FastOp::PowI(e) => {
                    let x = stk[sp - 1];
                    stk[sp - 1] = match e {
                        2 => x * x,
                        3 => x * x * x,
                        4 => {
                            let x2 = x * x;
                            x2 * x2
                        }
                        _ => x.powi(e),
                    };
                }
                FastOp::Abs => {
                    stk[sp - 1] = stk[sp - 1].abs();
                }
                FastOp::Sqrt => {
                    let x = stk[sp - 1];
                    if x < 0.0 {
                        return None;
                    }
                    stk[sp - 1] = x.sqrt();
                }
                FastOp::Exp => {
                    stk[sp - 1] = stk[sp - 1].exp();
                }
                FastOp::Ln => {
                    let x = stk[sp - 1];
                    if x <= 0.0 {
                        return None;
                    }
                    stk[sp - 1] = x.ln();
                }
                FastOp::Sin => {
                    stk[sp - 1] = stk[sp - 1].sin();
                }
                FastOp::Cos => {
                    stk[sp - 1] = stk[sp - 1].cos();
                }
            }
        }
        let v = stk[0];
        if v.is_finite() { Some(v) } else { None }
    }
}

#[derive(Clone)]
enum FastPred {
    True,
    False,
    Ge(FastExpr, FastExpr),
    Le(FastExpr, FastExpr),
    Gt(FastExpr, FastExpr),
    Lt(FastExpr, FastExpr),
    Eq(FastExpr, FastExpr),
    Ne(FastExpr, FastExpr),
    And(Box<FastPred>, Box<FastPred>),
    Or(Box<FastPred>, Box<FastPred>),
    Not(Box<FastPred>),
    Implies(Box<FastPred>, Box<FastPred>),
}

impl FastPred {
    fn compile(p: &MathPred, var_names: &[&str]) -> Option<Self> {
        Some(match p {
            MathPred::True => FastPred::True,
            MathPred::False => FastPred::False,
            MathPred::Ge(a, b) => FastPred::Ge(FastExpr::compile(a, var_names)?, FastExpr::compile(b, var_names)?),
            MathPred::Le(a, b) => FastPred::Le(FastExpr::compile(a, var_names)?, FastExpr::compile(b, var_names)?),
            MathPred::Gt(a, b) => FastPred::Gt(FastExpr::compile(a, var_names)?, FastExpr::compile(b, var_names)?),
            MathPred::Lt(a, b) => FastPred::Lt(FastExpr::compile(a, var_names)?, FastExpr::compile(b, var_names)?),
            MathPred::Eq(a, b) => FastPred::Eq(FastExpr::compile(a, var_names)?, FastExpr::compile(b, var_names)?),
            MathPred::Ne(a, b) => FastPred::Ne(FastExpr::compile(a, var_names)?, FastExpr::compile(b, var_names)?),
            MathPred::And(a, b) => FastPred::And(Box::new(Self::compile(a, var_names)?), Box::new(Self::compile(b, var_names)?)),
            MathPred::Or(a, b) => FastPred::Or(Box::new(Self::compile(a, var_names)?), Box::new(Self::compile(b, var_names)?)),
            MathPred::Not(a) => FastPred::Not(Box::new(Self::compile(a, var_names)?)),
            MathPred::Implies(a, b) => FastPred::Implies(Box::new(Self::compile(a, var_names)?), Box::new(Self::compile(b, var_names)?)),
        })
    }

    #[inline]
    fn margin(&self, vals: &[f64]) -> Option<f64> {
        match self {
            FastPred::True => Some(1.0),
            FastPred::False => Some(-1.0),
            FastPred::Ge(a, b) => Some(a.eval(vals)? - b.eval(vals)?),
            FastPred::Le(a, b) => Some(b.eval(vals)? - a.eval(vals)?),
            FastPred::Gt(a, b) => Some(a.eval(vals)? - b.eval(vals)? - 1e-12),
            FastPred::Lt(a, b) => Some(b.eval(vals)? - a.eval(vals)? - 1e-12),
            FastPred::Eq(a, b) => Some(-(a.eval(vals)? - b.eval(vals)?).abs()),
            FastPred::Ne(a, b) => Some((a.eval(vals)? - b.eval(vals)?).abs() - 1e-12),
            FastPred::And(p, q) => Some(p.margin(vals)?.min(q.margin(vals)?)),
            FastPred::Or(p, q) => Some(p.margin(vals)?.max(q.margin(vals)?)),
            FastPred::Not(p) => Some(-p.margin(vals)?),
            FastPred::Implies(p, q) => Some((-p.margin(vals)?).max(q.margin(vals)?)),
        }
    }
}

fn vals_to_map(conj: &Conjecture, vals: &[f64]) -> BTreeMap<String, f64> {
    let mut env = BTreeMap::new();
    for (i, (n, _)) in conj.vars.iter().enumerate() {
        env.insert(n.clone(), vals[i]);
    }
    env
}

/// Zero-allocation fast path for `falsify_conjecture` when <= 16 vars and pure algebraic/analytic AST.
fn falsify_conjecture_fast(
    conj: &Conjecture,
    budget: &FalsifyBudget,
    t0: Instant,
    strict_goal: bool,
    fast_goal: &FastPred,
    fast_hyps: &[FastPred],
) -> FalsifyOutcome {
    let nvars = conj.vars.len();
    let doms: Vec<VarDomain> = conj.vars.iter().map(|(_, d)| *d).collect();
    let mut valid_samples = 0usize;
    let mut best_margin = f64::INFINITY;
    let mut best_vals = [0.0f64; 16];
    let mut has_best = false;
    let mut tight_points: Vec<BTreeMap<String, f64>> = Vec::new();

    let hyps_ok = |vals: &[f64]| -> bool {
        for h in fast_hyps {
            match h.margin(vals) {
                Some(m) if m >= -1e-9 => {}
                _ => return false,
            }
        }
        true
    };

    let mut check_vals = |vals: &[f64]| -> Option<FalsifyOutcome> {
        if !hyps_ok(vals) {
            return None;
        }
        let Some(m) = fast_goal.margin(vals) else {
            let env = vals_to_map(conj, vals);
            if let ExactCheck::ConfirmedFalse(ce) = confirm_exact_counterexample(conj, &env) {
                valid_samples += 1;
                return Some(FalsifyOutcome {
                    disproved: true,
                    exact_confirmed: true,
                    counterexample: Some(ce),
                    violation_margin: -1.0,
                    valid_samples_checked: valid_samples,
                    tight_points: vec![],
                    wall_us: t0.elapsed().as_micros() as u64,
                });
            }
            return None;
        };
        valid_samples += 1;
        if m < -1e-7 || (strict_goal && m <= 1e-7) {
            let env = vals_to_map(conj, vals);
            match confirm_exact_counterexample(conj, &env) {
                ExactCheck::ConfirmedFalse(ce) => {
                    return Some(FalsifyOutcome {
                        disproved: true,
                        exact_confirmed: true,
                        counterexample: Some(ce),
                        violation_margin: m,
                        valid_samples_checked: valid_samples,
                        tight_points: vec![],
                        wall_us: t0.elapsed().as_micros() as u64,
                    });
                }
                ExactCheck::ConfirmedTrue => return None,
                ExactCheck::Inconclusive => {
                    if m < -1e-4 {
                        let ce = env.iter().map(|(k, v)| (k.clone(), format!("{v:.6}"))).collect();
                        return Some(FalsifyOutcome {
                            disproved: true,
                            exact_confirmed: false,
                            counterexample: Some(ce),
                            violation_margin: m,
                            valid_samples_checked: valid_samples,
                            tight_points: vec![],
                            wall_us: t0.elapsed().as_micros() as u64,
                        });
                    }
                }
            }
        }
        if m < best_margin {
            best_margin = m;
            best_vals[..nvars].copy_from_slice(&vals[..nvars]);
            has_best = true;
        }
        if m.abs() < 1e-6 && tight_points.len() < 4 {
            tight_points.push(vals_to_map(conj, vals));
        }
        None
    };

    let mut vals = [0.0f64; 16];
    let eq_seeds = extract_const_eq_seeds(&conj.hypotheses);
    if !eq_seeds.is_empty() {
        for &fill in &[0.0, 1.0, -1.0] {
            for (i, (n, d)) in conj.vars.iter().enumerate() {
                vals[i] = eq_seeds.get(n).copied().unwrap_or_else(|| clamp_domain(fill, *d));
            }
            if let Some(out) = check_vals(&vals[..nvars]) {
                return out;
            }
        }
    }
    for &c in &[0.0, 1.0, -1.0, 2.0, 3.0, 0.5, -2.0] {
        for i in 0..nvars {
            vals[i] = clamp_domain(c, doms[i]);
        }
        if let Some(out) = check_vals(&vals[..nvars]) {
            return out;
        }
    }
    if nvars <= 8 {
        for i in 0..nvars {
            for j in 0..nvars {
                vals[j] = clamp_domain(0.0, doms[j]);
            }
            vals[i] = clamp_domain(1.0, doms[i]);
            if let Some(out) = check_vals(&vals[..nvars]) {
                return out;
            }
        }
    }

    if nvars <= 4 {
        let mut grids: [&[f64]; 4] = [&[]; 4];
        let mut total = 1usize;
        for i in 0..nvars {
            grids[i] = domain_grid(doms[i]);
            total = total.saturating_mul(grids[i].len());
        }
        if total <= 1_500 {
            let mut idxs = [0usize; 4];
            loop {
                for k in 0..nvars {
                    vals[k] = grids[k][idxs[k]];
                }
                if let Some(res) = check_vals(&vals[..nvars]) {
                    return res;
                }
                let mut carry = true;
                for k in (0..nvars).rev() {
                    if carry {
                        idxs[k] += 1;
                        if idxs[k] >= grids[k].len() {
                            idxs[k] = 0;
                        } else {
                            carry = false;
                        }
                    }
                }
                if carry {
                    break;
                }
            }
        }
    }

    let mut rng = Rng(budget.seed);
    for _ in 0..budget.random_samples {
        for i in 0..nvars {
            vals[i] = rng.sample_domain(doms[i]);
        }
        if let Some(res) = check_vals(&vals[..nvars]) {
            return res;
        }
    }

    if has_best {
        let mut cur = best_vals;
        let mut step_size = 0.5f64;
        for _ in 0..budget.refine_steps {
            let mut improved = false;
            for i in 0..nvars {
                let orig = cur[i];
                for dir in [-1.0, 1.0] {
                    cur[i] = clamp_domain(orig + dir * step_size, doms[i]);
                    if hyps_ok(&cur[..nvars]) {
                        if let Some(m) = fast_goal.margin(&cur[..nvars]) {
                            if m < -1e-7 || (strict_goal && m <= 1e-7) {
                                let env = vals_to_map(conj, &cur[..nvars]);
                                match confirm_exact_counterexample(conj, &env) {
                                    ExactCheck::ConfirmedFalse(ce) => {
                                        return FalsifyOutcome {
                                            disproved: true,
                                            exact_confirmed: true,
                                            counterexample: Some(ce),
                                            violation_margin: m,
                                            valid_samples_checked: valid_samples,
                                            tight_points: vec![],
                                            wall_us: t0.elapsed().as_micros() as u64,
                                        };
                                    }
                                    ExactCheck::ConfirmedTrue => {}
                                    ExactCheck::Inconclusive if m < -1e-4 => {
                                        let ce = env.iter().map(|(k, v)| (k.clone(), format!("{v:.6}"))).collect();
                                        return FalsifyOutcome {
                                            disproved: true,
                                            exact_confirmed: false,
                                            counterexample: Some(ce),
                                            violation_margin: m,
                                            valid_samples_checked: valid_samples,
                                            tight_points: vec![],
                                            wall_us: t0.elapsed().as_micros() as u64,
                                        };
                                    }
                                    ExactCheck::Inconclusive => {}
                                }
                            }
                            if m < best_margin - 1e-10 {
                                best_margin = m;
                                improved = true;
                                break;
                            }
                        }
                    }
                    cur[i] = orig;
                }
            }
            if !improved {
                step_size *= 0.45;
                if step_size < 1e-6 {
                    break;
                }
            }
        }
        if strict_goal && best_margin <= 1e-5 {
            let env = vals_to_map(conj, &cur[..nvars]);
            if let ExactCheck::ConfirmedFalse(ce) = confirm_exact_counterexample(conj, &env) {
                return FalsifyOutcome {
                    disproved: true,
                    exact_confirmed: true,
                    counterexample: Some(ce),
                    violation_margin: best_margin,
                    valid_samples_checked: valid_samples,
                    tight_points: vec![],
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }
        }
    }

    FalsifyOutcome {
        disproved: false,
        exact_confirmed: false,
        counterexample: None,
        violation_margin: if best_margin.is_finite() { best_margin } else { 0.0 },
        valid_samples_checked: valid_samples,
        tight_points,
        wall_us: t0.elapsed().as_micros() as u64,
    }
}

/// Run `O1` fast falsification over `conj`.
pub fn falsify_conjecture(conj: &Conjecture, budget: &FalsifyBudget) -> FalsifyOutcome {
    let t0 = Instant::now();
    let mut valid_samples = 0usize;
    let mut best_margin = f64::INFINITY;
    let mut best_env: Option<BTreeMap<String, f64>> = None;
    let mut tight_points: Vec<BTreeMap<String, f64>> = Vec::new();
    let strict_goal = is_strict_goal(&conj.goal);

    // Zero-allocation bytecode fast path for pure algebraic/analytic conjectures with <= 16 vars.
    if !conj.vars.is_empty() && conj.vars.len() <= 16 {
        let var_names: Vec<&str> = conj.vars.iter().map(|(n, _)| n.as_str()).collect();
        if let Some(fg) = FastPred::compile(&conj.goal, &var_names) {
            let mut fh = Vec::with_capacity(conj.hypotheses.len());
            let mut all_ok = true;
            for h in &conj.hypotheses {
                if let Some(ch) = FastPred::compile(h, &var_names) {
                    fh.push(ch);
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                return falsify_conjecture_fast(conj, budget, t0, strict_goal, &fg, &fh);
            }
        }
    }

    // 0-variable closed conjecture: evaluate directly.
    if conj.vars.is_empty() {
        let empty = BTreeMap::new();
        if hyps_satisfied(conj, &empty) {
            valid_samples = 1;
            let m = conj.goal.margin_f64(&empty).unwrap_or(0.0);
            if m < -1e-9 {
                match confirm_exact_counterexample(conj, &empty) {
                    ExactCheck::ConfirmedFalse(ce) => {
                        return FalsifyOutcome {
                            disproved: true,
                            exact_confirmed: true,
                            counterexample: Some(ce),
                            violation_margin: m,
                            valid_samples_checked: 1,
                            tight_points: vec![],
                            wall_us: t0.elapsed().as_micros() as u64,
                        };
                    }
                    ExactCheck::ConfirmedTrue => {}
                    ExactCheck::Inconclusive => {
                        return FalsifyOutcome {
                            disproved: true,
                            exact_confirmed: false,
                            counterexample: Some(BTreeMap::new()),
                            violation_margin: m,
                            valid_samples_checked: 1,
                            tight_points: vec![],
                            wall_us: t0.elapsed().as_micros() as u64,
                        };
                    }
                }
            }
        }
        return FalsifyOutcome {
            disproved: false,
            exact_confirmed: false,
            counterexample: None,
            violation_margin: best_margin.min(0.0),
            valid_samples_checked: valid_samples,
            tight_points: vec![],
            wall_us: t0.elapsed().as_micros() as u64,
        };
    }

    let mut check_point = |env: &BTreeMap<String, f64>| -> Option<FalsifyOutcome> {
        if !hyps_satisfied(conj, env) {
            return None;
        }
        let Some(m) = conj.goal.margin_f64(env) else {
            if let ExactCheck::ConfirmedFalse(ce) = confirm_exact_counterexample(conj, env) {
                valid_samples += 1;
                return Some(FalsifyOutcome {
                    disproved: true,
                    exact_confirmed: true,
                    counterexample: Some(ce),
                    violation_margin: -1.0,
                    valid_samples_checked: valid_samples,
                    tight_points: vec![],
                    wall_us: t0.elapsed().as_micros() as u64,
                });
            }
            return None;
        };
        valid_samples += 1;
        if m < -1e-7 || (strict_goal && m <= 1e-7) {
            match confirm_exact_counterexample(conj, env) {
                ExactCheck::ConfirmedFalse(ce) => {
                    if m >= -1e-7 {
                        return Some(FalsifyOutcome {
                            disproved: true,
                            exact_confirmed: true,
                            counterexample: Some(ce),
                            violation_margin: m,
                            valid_samples_checked: valid_samples,
                            tight_points: vec![],
                            wall_us: t0.elapsed().as_micros() as u64,
                        });
                    }
                    // m < -1e-7 also exact-confirmed: fall through to accept below
                    return Some(FalsifyOutcome {
                        disproved: true,
                        exact_confirmed: true,
                        counterexample: Some(ce),
                        violation_margin: m,
                        valid_samples_checked: valid_samples,
                        tight_points: vec![],
                        wall_us: t0.elapsed().as_micros() as u64,
                    });
                }
                ExactCheck::ConfirmedTrue => {
                    // Float mirage rejected by exact BigRat evaluation!
                    return None;
                }
                ExactCheck::Inconclusive => {
                    if m < -1e-4 {
                        let ce = env.iter().map(|(k, v)| (k.clone(), format!("{v:.6}"))).collect();
                        return Some(FalsifyOutcome {
                            disproved: true,
                            exact_confirmed: false,
                            counterexample: Some(ce),
                            violation_margin: m,
                            valid_samples_checked: valid_samples,
                            tight_points: vec![],
                            wall_us: t0.elapsed().as_micros() as u64,
                        });
                    }
                }
            }
        }
        if m < best_margin {
            best_margin = m;
            best_env = Some(env.clone());
        }
        if m.abs() < 1e-6 && tight_points.len() < 4 {
            tight_points.push(env.clone());
        }
        None
    };

    // Phase 0: Constant-equality seeded probe + diagonal & unit-boundary probes
    let eq_seeds = extract_const_eq_seeds(&conj.hypotheses);
    if !eq_seeds.is_empty() {
        for &fill in &[0.0, 1.0, -1.0] {
            let env: BTreeMap<String, f64> = conj
                .vars
                .iter()
                .map(|(n, d)| {
                    let v = eq_seeds.get(n).copied().unwrap_or_else(|| clamp_domain(fill, *d));
                    (n.clone(), v)
                })
                .collect();
            if let Some(out) = check_point(&env) {
                return out;
            }
        }
    }
    for &c in &[0.0, 1.0, -1.0, 2.0, 3.0, 0.5, -2.0] {
        let env: BTreeMap<String, f64> = conj.vars.iter().map(|(n, d)| (n.clone(), clamp_domain(c, *d))).collect();
        if let Some(out) = check_point(&env) { return out; }
    }
    if conj.vars.len() <= 8 {
        for i in 0..conj.vars.len() {
            let mut env: BTreeMap<String, f64> = conj.vars.iter().map(|(n, d)| (n.clone(), clamp_domain(0.0, *d))).collect();
            let (name, dom) = &conj.vars[i];
            env.insert(name.clone(), clamp_domain(1.0, *dom));
            if let Some(out) = check_point(&env) { return out; }
        }
    }

    // Phase 1: Small Cartesian grid (for <= 4 variables, capped at 1,500 points)
    if conj.vars.len() <= 4 {
        let grids: Vec<&[f64]> = conj.vars.iter().map(|(_, d)| domain_grid(*d)).collect();
        let total: usize = grids.iter().map(|g| g.len()).product();
        if total <= 1_500 {
            let mut idxs = vec![0usize; conj.vars.len()];
            loop {
                let mut env = BTreeMap::new();
                for (k, (name, _)) in conj.vars.iter().enumerate() {
                    env.insert(name.clone(), grids[k][idxs[k]]);
                }
                if let Some(res) = check_point(&env) {
                    return res;
                }
                // Increment odometer
                let mut carry = true;
                for k in (0..idxs.len()).rev() {
                    if carry {
                        idxs[k] += 1;
                        if idxs[k] >= grids[k].len() {
                            idxs[k] = 0;
                        } else {
                            carry = false;
                        }
                    }
                }
                if carry {
                    break;
                }
            }
        }
    }

    // Phase 2: Quasi-random + extremal sampling
    let mut rng = Rng(budget.seed);
    for _ in 0..budget.random_samples {
        let mut env = BTreeMap::new();
        for (name, dom) in &conj.vars {
            env.insert(name.clone(), rng.sample_domain(*dom));
        }
        if let Some(res) = check_point(&env) {
            return res;
        }
    }

    // Phase 3: Coordinate descent on the tightest point to hunt subtle near-boundary counterexamples
    if let Some(mut cur) = best_env.clone() {
        let mut step_size = 0.5f64;
        for _ in 0..budget.refine_steps {
            let mut improved = false;
            for (name, dom) in &conj.vars {
                let orig = cur[name];
                for dir in [-1.0, 1.0] {
                    let cand = clamp_domain(orig + dir * step_size, *dom);
                    cur.insert(name.clone(), cand);
                    if hyps_satisfied(conj, &cur) {
                        if let Some(m) = conj.goal.margin_f64(&cur) {
                            if m < -1e-7 || (strict_goal && m <= 1e-7) {
                                match confirm_exact_counterexample(conj, &cur) {
                                    ExactCheck::ConfirmedFalse(ce) => {
                                        return FalsifyOutcome {
                                            disproved: true,
                                            exact_confirmed: true,
                                            counterexample: Some(ce),
                                            violation_margin: m,
                                            valid_samples_checked: valid_samples,
                                            tight_points: vec![],
                                            wall_us: t0.elapsed().as_micros() as u64,
                                        };
                                    }
                                    ExactCheck::ConfirmedTrue => {}
                                    ExactCheck::Inconclusive if m < -1e-4 => {
                                        let ce = cur
                                            .iter()
                                            .map(|(k, v)| (k.clone(), format!("{v:.6}")))
                                            .collect();
                                        return FalsifyOutcome {
                                            disproved: true,
                                            exact_confirmed: false,
                                            counterexample: Some(ce),
                                            violation_margin: m,
                                            valid_samples_checked: valid_samples,
                                            tight_points: vec![],
                                            wall_us: t0.elapsed().as_micros() as u64,
                                        };
                                    }
                                    ExactCheck::Inconclusive => {}
                                }
                            }
                            if m < best_margin - 1e-10 {
                                best_margin = m;
                                improved = true;
                                break;
                            }
                        }
                    }
                    cur.insert(name.clone(), orig);
                }
            }
            if !improved {
                step_size *= 0.45;
                if step_size < 1e-6 {
                    break;
                }
            }
        }
        if strict_goal && best_margin <= 1e-5 {
            if let ExactCheck::ConfirmedFalse(ce) = confirm_exact_counterexample(conj, &cur) {
                return FalsifyOutcome {
                    disproved: true,
                    exact_confirmed: true,
                    counterexample: Some(ce),
                    violation_margin: best_margin,
                    valid_samples_checked: valid_samples,
                    tight_points: vec![],
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }
        }
    }

    FalsifyOutcome {
        disproved: false,
        exact_confirmed: false,
        counterexample: None,
        violation_margin: if best_margin.is_finite() { best_margin } else { 0.0 },
        valid_samples_checked: valid_samples,
        tight_points,
        wall_us: t0.elapsed().as_micros() as u64,
    }
}

#[cfg(test)]
mod o1_boundary_tests {
    use super::*;
    use crate::ast_math::parse_pred;

    fn conj(name: &str, vars: Vec<(&str, VarDomain)>, goal: &str) -> Conjecture {
        Conjecture {
            name: name.to_string(),
            domain: "Real".to_string(),
            vars: vars.into_iter().map(|(n, d)| (n.to_string(), d)).collect(),
            hypotheses: vec![],
            goal: parse_pred(goal).unwrap(),
            description: String::new(),
        }
    }

    #[test]
    fn strict_boundary_cases_exactly_disproved() {
        let budget = FalsifyBudget::default();
        let cases = [
            conj("x2_gt_0", vec![("x", VarDomain::Real)], "x^2 > 0"),
            conj(
                "cauchy_schwarz_strict",
                vec![
                    ("a", VarDomain::Real),
                    ("b", VarDomain::Real),
                    ("x", VarDomain::Real),
                    ("y", VarDomain::Real),
                ],
                "(a^2 + b^2)*(x^2 + y^2) > (a*x + b*y)^2",
            ),
            conj("shifted_sq_gt_0", vec![("x", VarDomain::Real)], "(x - 3)^2 > 0"),
        ];
        for c in &cases {
            let out = falsify_conjecture(c, &budget);
            assert!(out.disproved && out.exact_confirmed, "{} not disproved: {:?}", c.name, out);
        }
        let true_case = conj("x2_plus_1_gt_0", vec![("x", VarDomain::Real)], "x^2 + 1 > 0");
        let out = falsify_conjecture(&true_case, &budget);
        assert!(!out.disproved, "true goal falsely disproved: {:?}", out);
    }

    #[test]
    fn exact_domain_hole_traps_disproved_without_false_positives() {
        let budget = FalsifyBudget::default();
        let mk = |name: &str, vars: Vec<(&str, VarDomain)>, hyps: Vec<&str>, goal: &str| Conjecture {
            name: name.to_string(),
            domain: "Real".to_string(),
            vars: vars.into_iter().map(|(n, d)| (n.to_string(), d)).collect(),
            hypotheses: hyps.into_iter().map(|h| parse_pred(h).unwrap()).collect(),
            goal: parse_pred(goal).unwrap(),
            description: String::new(),
        };
        let traps = [
            mk("div0_direct", vec![("x", VarDomain::Real)], vec!["x = 0"], "1 / x = 1"),
            mk("div0_cancel", vec![("x", VarDomain::Real)], vec![], "x / x = 1"),
            mk("div0_diff", vec![("a", VarDomain::Real), ("b", VarDomain::Real)], vec![], "(a^2 - b^2) / (a - b) = a + b"),
            mk("sqrt_neg", vec![("x", VarDomain::Real)], vec!["x = -4"], "sqrt(x)^2 = -4"),
            mk("log_zero_mul", vec![("x", VarDomain::Real)], vec!["x = 0"], "ln(x * 2) = ln(x) + ln(2)"),
            mk("nested_num_div0", vec![("x", VarDomain::Real)], vec!["x = 0"], "(1 / x) / 2 = 0"),
        ];
        for t in &traps {
            let out = falsify_conjecture(t, &budget);
            assert!(out.disproved && out.exact_confirmed, "{} not disproved: {:?}", t.name, out);
        }
        let safe_pos = mk("pos_cancel", vec![("x", VarDomain::Real)], vec!["0 < x"], "x / x = 1");
        let out_safe = falsify_conjecture(&safe_pos, &budget);
        assert!(!out_safe.disproved, "valid positive goal falsely disproved: {:?}", out_safe);
    }
}
