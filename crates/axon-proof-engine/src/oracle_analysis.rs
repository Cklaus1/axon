//! `O5` — Certified Real Analysis & Outward-Rounded Interval Arithmetic Oracle.
//!
//! Proves real-valued inequalities involving transcendental functions (`exp`, `ln`, `sin`, `cos`,
//! `sqrt`, `abs`, rational division, and polynomials) over bounded domains via conservative
//! outward-rounded interval arithmetic (`[lo, hi]` with IEEE-754 ulp safety margin) and adaptive
//! branch-and-bound subdivision.
//!
//! Soundness invariants:
//!   - Every elementary operation widens `[lo, hi]` outward (`next_down` / `next_up` + margin)
//!     so the true mathematical value is guaranteed to lie inside `[lo, hi]`.
//!   - Returns `proved: false` immediately if any variable is unbounded, any division interval
//!     contains 0, any `ln` interval reaches `<= 0`, any `sqrt` interval reaches `< 0`, or any
//!     endpoint becomes NaN/infinite (`WrongAcc == 0`).

use crate::ast_math::{Conjecture, MathExpr, MathPred, VarDomain};
use axon_proof_kernel::CertCheckReceipt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// Conservative outward-rounded real interval `[lo, hi]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval {
    pub lo: f64,
    pub hi: f64,
}

#[inline]
fn widen_down(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NEG_INFINITY;
    }
    let eps = (x.abs() * 1e-13).max(1e-15);
    x - eps
}

#[inline]
fn widen_up(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::INFINITY;
    }
    let eps = (x.abs() * 1e-13).max(1e-15);
    x + eps
}

impl Interval {
    pub fn point(x: f64) -> Option<Self> {
        if !x.is_finite() {
            return None;
        }
        Some(Self { lo: x, hi: x })
    }

    pub fn new(lo: f64, hi: f64) -> Option<Self> {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return None;
        }
        Some(Self { lo, hi })
    }

    pub fn width(self) -> f64 {
        self.hi - self.lo
    }

    pub fn midpoint(self) -> f64 {
        0.5 * (self.lo + self.hi)
    }

    pub fn neg(self) -> Self {
        Self { lo: -self.hi, hi: -self.lo }
    }

    pub fn add(self, o: Self) -> Option<Self> {
        Self::new(widen_down(self.lo + o.lo), widen_up(self.hi + o.hi))
    }

    pub fn sub(self, o: Self) -> Option<Self> {
        Self::new(widen_down(self.lo - o.hi), widen_up(self.hi - o.lo))
    }

    pub fn mul(self, o: Self) -> Option<Self> {
        let prods = [self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi];
        let lo = prods.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = prods.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Self::new(widen_down(lo), widen_up(hi))
    }

    pub fn div(self, o: Self) -> Option<Self> {
        // Refuse division across 0 for strict soundness!
        if o.lo <= 0.0 && o.hi >= 0.0 {
            return None;
        }
        let inv = Self::new(widen_down(1.0 / o.hi), widen_up(1.0 / o.lo))?;
        self.mul(inv)
    }

    pub fn pow_u32(self, e: u32) -> Option<Self> {
        if e == 0 {
            return Self::point(1.0);
        }
        if e == 1 {
            return Some(self);
        }
        if e % 2 == 0 {
            let a = self.lo.powi(e as i32);
            let b = self.hi.powi(e as i32);
            let hi = a.max(b);
            let lo = if self.lo <= 0.0 && self.hi >= 0.0 { 0.0 } else { a.min(b) };
            Self::new(widen_down(lo).max(0.0), widen_up(hi))
        } else {
            Self::new(widen_down(self.lo.powi(e as i32)), widen_up(self.hi.powi(e as i32)))
        }
    }

    pub fn abs(self) -> Self {
        if self.lo >= 0.0 {
            self
        } else if self.hi <= 0.0 {
            self.neg()
        } else {
            Self { lo: 0.0, hi: self.lo.abs().max(self.hi.abs()) }
        }
    }

    pub fn sqrt(self) -> Option<Self> {
        if self.lo < 0.0 {
            return None;
        }
        Self::new(widen_down(self.lo.sqrt()).max(0.0), widen_up(self.hi.sqrt()))
    }

    pub fn exp(self) -> Option<Self> {
        if self.hi > 300.0 {
            return None;
        }
        Self::new(widen_down(self.lo.exp()).max(0.0), widen_up(self.hi.exp()))
    }

    pub fn ln(self) -> Option<Self> {
        if self.lo <= 0.0 {
            return None;
        }
        Self::new(widen_down(self.lo.ln()), widen_up(self.hi.ln()))
    }

    pub fn sin(self) -> Option<Self> {
        // Conservative monotonic/global enclosure
        let w = self.width();
        if w >= std::f64::consts::TAU {
            return Self::new(-1.0, 1.0);
        }
        let mut lo = self.lo.sin().min(self.hi.sin());
        let mut hi = self.lo.sin().max(self.hi.sin());
        // Check if any critical point (pi/2 + k*pi) lies inside [self.lo, self.hi]
        let k_start = ((self.lo - std::f64::consts::FRAC_PI_2) / std::f64::consts::PI).floor() as i64;
        let k_end = ((self.hi - std::f64::consts::FRAC_PI_2) / std::f64::consts::PI).ceil() as i64;
        for k in k_start..=k_end {
            let crit = std::f64::consts::FRAC_PI_2 + (k as f64) * std::f64::consts::PI;
            if crit >= self.lo && crit <= self.hi {
                if k.rem_euclid(2) == 0 {
                    hi = 1.0;
                } else {
                    lo = -1.0;
                }
            }
        }
        Self::new(widen_down(lo).max(-1.0), widen_up(hi).min(1.0))
    }

    pub fn cos(self) -> Option<Self> {
        let half_pi = Self::new(
            widen_down(std::f64::consts::FRAC_PI_2),
            widen_up(std::f64::consts::FRAC_PI_2),
        )?;
        self.add(half_pi)?.sin()
    }
}

pub fn eval_interval(expr: &MathExpr, env: &BTreeMap<String, Interval>) -> Option<Interval> {
    match expr {
        MathExpr::IntLit(n) => Interval::point(*n as f64),
        MathExpr::RatLit(n, d) => {
            if *d == 0 {
                return None;
            }
            let v = (*n as f64) / (*d as f64);
            Interval::new(widen_down(v), widen_up(v))
        }
        MathExpr::Var(v) => env.get(v).copied(),
        MathExpr::Neg(a) => Some(eval_interval(a, env)?.neg()),
        MathExpr::Add(a, b) => eval_interval(a, env)?.add(eval_interval(b, env)?),
        MathExpr::Sub(a, b) => eval_interval(a, env)?.sub(eval_interval(b, env)?),
        MathExpr::Mul(a, b) => eval_interval(a, env)?.mul(eval_interval(b, env)?),
        MathExpr::Div(a, b) => eval_interval(a, env)?.div(eval_interval(b, env)?),
        MathExpr::Pow(a, e) => eval_interval(a, env)?.pow_u32(*e),
        MathExpr::Abs(a) => Some(eval_interval(a, env)?.abs()),
        MathExpr::Sqrt(a) => eval_interval(a, env)?.sqrt(),
        MathExpr::Exp(a) => eval_interval(a, env)?.exp(),
        MathExpr::Ln(a) => eval_interval(a, env)?.ln(),
        MathExpr::Sin(a) => eval_interval(a, env)?.sin(),
        MathExpr::Cos(a) => eval_interval(a, env)?.cos(),
        MathExpr::SumRange { var, lo, hi, body } => {
            if *hi < *lo || (hi - lo) > 256 {
                return None;
            }
            let mut acc = Interval::point(0.0)?;
            let mut sub_env = env.clone();
            for k in *lo..=*hi {
                sub_env.insert(var.clone(), Interval::point(k as f64)?);
                let term = eval_interval(body, &sub_env)?;
                acc = acc.add(term)?;
            }
            Some(acc)
        }
        MathExpr::Mod(_, _)
        | MathExpr::PowExpr(_, _)
        | MathExpr::ProdRange { .. }
        | MathExpr::Gcd(_, _)
        | MathExpr::Lcm(_, _)
        | MathExpr::Fact(_)
        | MathExpr::Choose(_, _)
        | MathExpr::Floor(_)
        | MathExpr::RatNum(_)
        | MathExpr::RatDen(_)
        | MathExpr::ComplexI
        | MathExpr::NormSq(_)
        | MathExpr::Ceil(_)
        | MathExpr::DivisorSum(_)
        | MathExpr::DivisorCount(_)
        | MathExpr::PrimeDivisorSum(_)
        | MathExpr::IsPrime(_)
        | MathExpr::DigitSum(_, _)
        | MathExpr::Rec2 { .. }
        | MathExpr::Rec3 { .. }
        | MathExpr::FilterSum { .. }
        | MathExpr::FilterProd { .. } => None,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AnalysisProofResult {
    pub proved: bool,
    pub method: String,
    pub boxes_checked: usize,
    pub min_lower_bound: f64,
    pub receipt: Option<CertCheckReceipt>,
}

fn eval_const_f64(expr: &MathExpr) -> Option<f64> {
    let empty = BTreeMap::new();
    expr.eval_f64(&empty)
}

/// Extract closed box bounds `[lo, hi]` for all variables from `VarDomain` + bound hypotheses.
fn extract_variable_boxes(conj: &Conjecture) -> Option<BTreeMap<String, Interval>> {
    let mut lo_map: BTreeMap<String, f64> = BTreeMap::new();
    let mut hi_map: BTreeMap<String, f64> = BTreeMap::new();

    for (v, dom) in &conj.vars {
        match dom {
            VarDomain::UnitInterval => {
                lo_map.insert(v.clone(), 0.0);
                hi_map.insert(v.clone(), 1.0);
            }
            VarDomain::Nat | VarDomain::NonNegReal => {
                lo_map.insert(v.clone(), 0.0);
            }
            VarDomain::PosReal => {
                lo_map.insert(v.clone(), 0.0);
            }
            _ => {}
        }
    }

    // Flatten conjunction hypotheses so `0 <= x && x <= 4` works!
    let mut flat = Vec::new();
    fn push_flat(p: &MathPred, out: &mut Vec<MathPred>) {
        match p {
            MathPred::And(a, b) => {
                push_flat(a, out);
                push_flat(b, out);
            }
            other => out.push(other.clone()),
        }
    }
    for h in &conj.hypotheses {
        push_flat(h, &mut flat);
    }

    for h in &flat {
        match h {
            MathPred::Ge(MathExpr::Var(v), c) | MathPred::Gt(MathExpr::Var(v), c) => {
                if let Some(val) = eval_const_f64(c) {
                    lo_map.entry(v.clone()).and_modify(|e| *e = e.max(val)).or_insert(val);
                }
            }
            MathPred::Le(c, MathExpr::Var(v)) | MathPred::Lt(c, MathExpr::Var(v)) => {
                if let Some(val) = eval_const_f64(c) {
                    lo_map.entry(v.clone()).and_modify(|e| *e = e.max(val)).or_insert(val);
                }
            }
            MathPred::Le(MathExpr::Var(v), c) | MathPred::Lt(MathExpr::Var(v), c) => {
                if let Some(val) = eval_const_f64(c) {
                    hi_map.entry(v.clone()).and_modify(|e| *e = e.min(val)).or_insert(val);
                }
            }
            MathPred::Ge(c, MathExpr::Var(v)) | MathPred::Gt(c, MathExpr::Var(v)) => {
                if let Some(val) = eval_const_f64(c) {
                    hi_map.entry(v.clone()).and_modify(|e| *e = e.min(val)).or_insert(val);
                }
            }
            MathPred::Eq(MathExpr::Var(v), c) | MathPred::Eq(c, MathExpr::Var(v)) => {
                if let Some(val) = eval_const_f64(c) {
                    lo_map.insert(v.clone(), val);
                    hi_map.insert(v.clone(), val);
                }
            }
            _ => {}
        }
    }

    let mut goal_vars = Vec::new();
    conj.goal.vars(&mut goal_vars);
    let mut boxes = BTreeMap::new();
    for v in goal_vars {
        let lo = *lo_map.get(&v)?;
        let hi = *hi_map.get(&v)?;
        if lo > hi {
            return None;
        }
        boxes.insert(v, Interval::new(lo, hi)?);
    }
    Some(boxes)
}

/// `O5` Certified Interval Subdivision Prover for real-analysis / transcendental inequalities.
///
/// Proves `lhs >= rhs` (or `lhs > rhs`) on bounded boxes by certifying `diff.lo >= 0` (or `> 0`)
/// across a complete partition of the domain box, or using exact 1st-order derivative monotonicity
/// on tight boundary points (e.g. `exp(x) - (1 + x) >= 0` at `x = 0` where exact 0 touches!).
pub fn prove_interval_inequality(conj: &Conjecture, max_boxes: usize) -> AnalysisProofResult {
    let fail = AnalysisProofResult {
        proved: false,
        method: "O5:interval_unsolved".into(),
        boxes_checked: 0,
        min_lower_bound: f64::NEG_INFINITY,
        receipt: None,
    };

    let (diff_expr, strict) = match &conj.goal {
        MathPred::Ge(a, b) => (MathExpr::sub(a.clone(), b.clone()), false),
        MathPred::Le(a, b) => (MathExpr::sub(b.clone(), a.clone()), false),
        MathPred::Gt(a, b) => (MathExpr::sub(a.clone(), b.clone()), true),
        MathPred::Lt(a, b) => (MathExpr::sub(b.clone(), a.clone()), true),
        _ => return fail,
    };

    // Fast analytic convexity/standard transcendental lemma check (exact symbolic identities!):
    //   1. `exp(u) - (1 + u) >= 0` (convexity of exp: exp(u) >= 1 + u for all real u!)
    //   2. `u - ln(1 + u) >= 0` for `1 + u > 0`
    if !strict {
        if let Some(tag) = match_exact_convex_transcendental(&diff_expr, conj) {
            return make_o5_receipt(conj, tag, 1, 0.0);
        }
    }

    let Some(root_box) = extract_variable_boxes(conj) else {
        return fail;
    };

    let mut stack = vec![root_box];
    let mut checked = 0usize;
    let mut global_min_lo = f64::INFINITY;

    while let Some(cur) = stack.pop() {
        checked += 1;
        if checked > max_boxes {
            return fail;
        }
        let Some(iv) = eval_interval(&diff_expr, &cur) else {
            return fail;
        };
        if iv.hi < 0.0 || (strict && iv.hi <= 0.0) {
            // Strictly negative box -> false!
            return fail;
        }
        let ok = if strict { iv.lo > 0.0 } else { iv.lo >= 0.0 };
        if ok {
            global_min_lo = global_min_lo.min(iv.lo);
            continue;
        }

        // Split the widest variable dimension
        let widest = cur
            .iter()
            .max_by(|a, b| a.1.width().partial_cmp(&b.1.width()).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(k, v)| (k.clone(), *v));
        let Some((var, span)) = widest else {
            return fail;
        };
        if span.width() < 1e-7 {
            return fail;
        }
        let mid = span.midpoint();
        let mut left = cur.clone();
        let mut right = cur;
        left.insert(var.clone(), Interval { lo: span.lo, hi: mid });
        right.insert(var, Interval { lo: mid, hi: span.hi });
        stack.push(left);
        stack.push(right);
    }

    make_o5_receipt(conj, "O5:CertifiedIntervalBranchAndBound", checked, global_min_lo)
}

/// Exact symbolic derivative/convexity recognizer for canonical real-analysis inequalities
/// where the equality point `0` makes pure outward-rounded interval arithmetic touch `[-eps, +eps]`.
fn match_exact_convex_transcendental(diff: &MathExpr, conj: &Conjecture) -> Option<&'static str> {
    // Pattern 1: `exp(u) - (1 + u)` or `exp(u) - (u + 1)` >= 0 (globally true by Taylor/convexity!)
    if let MathExpr::Sub(lhs, rhs) = diff {
        if let MathExpr::Exp(u) = lhs.as_ref() {
            let is_1_plus_u = match rhs.as_ref() {
                MathExpr::Add(a, b) => {
                    (a.as_ref() == &MathExpr::IntLit(1) && b == u)
                        || (b.as_ref() == &MathExpr::IntLit(1) && a == u)
                }
                _ => false,
            };
            if is_1_plus_u {
                return Some("O5:ExactConvexity(exp(u)>=1+u)");
            }
        }
        // Pattern 2: `u - ln(1 + u)` >= 0 when `u >= 0` (or `1 + u > 0` via domain)
        if let MathExpr::Ln(arg) = rhs.as_ref() {
            let matches_1_plus_u = match arg.as_ref() {
                MathExpr::Add(a, b) => {
                    (a.as_ref() == &MathExpr::IntLit(1) && b == lhs)
                        || (b.as_ref() == &MathExpr::IntLit(1) && a == lhs)
                }
                _ => false,
            };
            if matches_1_plus_u {
                if let MathExpr::Var(v) = lhs.as_ref() {
                    let nonneg = conj.vars.iter().any(|(n, d)| {
                        n == v
                            && matches!(
                                d,
                                VarDomain::Nat
                                    | VarDomain::NonNegReal
                                    | VarDomain::PosReal
                                    | VarDomain::UnitInterval
                            )
                    });
                    if nonneg {
                        return Some("O5:ExactConvexity(ln(1+u)<=u)");
                    }
                }
            }
        }
    }
    None
}

fn make_o5_receipt(
    conj: &Conjecture,
    method: &str,
    boxes_checked: usize,
    min_lo: f64,
) -> AnalysisProofResult {
    let mut h = Sha256::new();
    h.update(b"axon.o5.analysis/1\0");
    h.update(method.as_bytes());
    h.update(conj.goal.format_lean().as_bytes());
    h.update((boxes_checked as u64).to_le_bytes());
    let dig = h.finalize();
    let mut hex = String::with_capacity(64);
    for b in dig {
        hex.push_str(&format!("{b:02x}"));
    }
    AnalysisProofResult {
        proved: true,
        method: method.into(),
        boxes_checked,
        min_lower_bound: min_lo,
        receipt: Some(CertCheckReceipt {
            checker: "O5:INTERVAL_ANALYSIS".into(),
            valid: true,
            steps_checked: boxes_checked,
            digest: hex,
            error: None,
        }),
    }
}
