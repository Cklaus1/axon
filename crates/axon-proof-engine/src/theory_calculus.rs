//! Native Axon Mathlib Theory 3: Exact Symbolic Calculus (`Deriv`, Convex Global Minimization,
//! Fundamental Theorem of Calculus `Integral`, & Exact L'Hôpital `Limit`).
//!
//! 100% Axon-native exact symbolic / `BigRat` verification (`WrongAcc == 0`).

use crate::ast_math::MathExpr;
use crate::theory_poly::{prove_univariate_nonneg_sturm, UniPoly};
use axon_proof_kernel::BigRat;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Exact algebraic simplification (constant folding & zero/one identities) preserving semantics.
pub fn simplify_expr(expr: &MathExpr) -> MathExpr {
    match expr {
        MathExpr::Neg(a) => match simplify_expr(a) {
            MathExpr::IntLit(n) => MathExpr::IntLit(-n),
            MathExpr::Neg(inner) => *inner,
            other => MathExpr::neg(other),
        },
        MathExpr::Add(a, b) => match (simplify_expr(a), simplify_expr(b)) {
            (MathExpr::IntLit(0), x) | (x, MathExpr::IntLit(0)) => x,
            (MathExpr::IntLit(x), MathExpr::IntLit(y)) => x
                .checked_add(y)
                .map(MathExpr::IntLit)
                .unwrap_or_else(|| MathExpr::add(MathExpr::IntLit(x), MathExpr::IntLit(y))),
            (x, y) => MathExpr::add(x, y),
        },
        MathExpr::Sub(a, b) => match (simplify_expr(a), simplify_expr(b)) {
            (x, MathExpr::IntLit(0)) => x,
            (MathExpr::IntLit(0), y) => simplify_expr(&MathExpr::neg(y)),
            (MathExpr::IntLit(x), MathExpr::IntLit(y)) => x
                .checked_sub(y)
                .map(MathExpr::IntLit)
                .unwrap_or_else(|| MathExpr::sub(MathExpr::IntLit(x), MathExpr::IntLit(y))),
            (x, y) if x == y => MathExpr::IntLit(0),
            (x, y) => MathExpr::sub(x, y),
        },
        MathExpr::Mul(a, b) => match (simplify_expr(a), simplify_expr(b)) {
            (MathExpr::IntLit(0), _) | (_, MathExpr::IntLit(0)) => MathExpr::IntLit(0),
            (MathExpr::IntLit(1), x) | (x, MathExpr::IntLit(1)) => x,
            (MathExpr::IntLit(-1), x) | (x, MathExpr::IntLit(-1)) => simplify_expr(&MathExpr::neg(x)),
            (MathExpr::IntLit(x), MathExpr::IntLit(y)) => x
                .checked_mul(y)
                .map(MathExpr::IntLit)
                .unwrap_or_else(|| MathExpr::mul(MathExpr::IntLit(x), MathExpr::IntLit(y))),
            (x, y) => MathExpr::mul(x, y),
        },
        MathExpr::Div(a, b) => match (simplify_expr(a), simplify_expr(b)) {
            (MathExpr::IntLit(0), y) if y != MathExpr::IntLit(0) => MathExpr::IntLit(0),
            (x, MathExpr::IntLit(1)) => x,
            (x, y) => MathExpr::div(x, y),
        },
        MathExpr::Pow(a, e) => match (simplify_expr(a), *e) {
            (_, 0) => MathExpr::IntLit(1),
            (x, 1) => x,
            (MathExpr::IntLit(0), _) => MathExpr::IntLit(0),
            (MathExpr::IntLit(1), _) => MathExpr::IntLit(1),
            (x, k) => MathExpr::pow(x, k),
        },
        MathExpr::Exp(a) => MathExpr::Exp(Box::new(simplify_expr(a))),
        MathExpr::Ln(a) => MathExpr::Ln(Box::new(simplify_expr(a))),
        MathExpr::Sin(a) => MathExpr::Sin(Box::new(simplify_expr(a))),
        MathExpr::Cos(a) => MathExpr::Cos(Box::new(simplify_expr(a))),
        MathExpr::Sqrt(a) => MathExpr::Sqrt(Box::new(simplify_expr(a))),
        other => other.clone(),
    }
}

/// Exact symbolic differentiation `d/d(var) expr` over polynomials, rationals, `exp`, `ln`, `sin`, `cos`, `sqrt`.
pub fn symbolic_deriv(expr: &MathExpr, var: &str) -> Option<MathExpr> {
    let raw = match expr {
        MathExpr::IntLit(_) | MathExpr::RatLit(_, _) => MathExpr::IntLit(0),
        MathExpr::Var(v) => MathExpr::IntLit(if v == var { 1 } else { 0 }),
        MathExpr::Neg(a) => MathExpr::neg(symbolic_deriv(a, var)?),
        MathExpr::Add(a, b) => MathExpr::add(symbolic_deriv(a, var)?, symbolic_deriv(b, var)?),
        MathExpr::Sub(a, b) => MathExpr::sub(symbolic_deriv(a, var)?, symbolic_deriv(b, var)?),
        MathExpr::Mul(a, b) => {
            let da = symbolic_deriv(a, var)?;
            let db = symbolic_deriv(b, var)?;
            MathExpr::add(MathExpr::mul(da, (**b).clone()), MathExpr::mul((**a).clone(), db))
        }
        MathExpr::Div(a, b) => {
            let da = symbolic_deriv(a, var)?;
            let db = symbolic_deriv(b, var)?;
            let num = MathExpr::sub(
                MathExpr::mul(da, (**b).clone()),
                MathExpr::mul((**a).clone(), db),
            );
            let den = MathExpr::pow((**b).clone(), 2);
            MathExpr::div(num, den)
        }
        MathExpr::Pow(a, e) => {
            if *e == 0 {
                MathExpr::IntLit(0)
            } else {
                let da = symbolic_deriv(a, var)?;
                let coeff = MathExpr::IntLit(*e as i64);
                let inner = MathExpr::pow((**a).clone(), e - 1);
                MathExpr::mul(MathExpr::mul(coeff, inner), da)
            }
        }
        MathExpr::Exp(u) => {
            let du = symbolic_deriv(u, var)?;
            MathExpr::mul(MathExpr::Exp(u.clone()), du)
        }
        MathExpr::Ln(u) => {
            let du = symbolic_deriv(u, var)?;
            MathExpr::div(du, (**u).clone())
        }
        MathExpr::Sin(u) => {
            let du = symbolic_deriv(u, var)?;
            MathExpr::mul(MathExpr::Cos(u.clone()), du)
        }
        MathExpr::Cos(u) => {
            let du = symbolic_deriv(u, var)?;
            MathExpr::mul(MathExpr::neg(MathExpr::Sin(u.clone())), du)
        }
        MathExpr::Sqrt(u) => {
            let du = symbolic_deriv(u, var)?;
            let denom = MathExpr::mul(MathExpr::IntLit(2), MathExpr::Sqrt(u.clone()));
            MathExpr::div(du, denom)
        }
        _ => return None,
    };
    Some(simplify_expr(&raw))
}

/// Exact rational evaluation supporting exact elementary special points (`exp(0)=1`, `ln(1)=0`, `sin(0)=0`, `cos(0)=1`).
pub fn eval_exact_elementary(expr: &MathExpr, env: &BTreeMap<String, BigRat>) -> Option<BigRat> {
    match expr {
        MathExpr::IntLit(n) => Some(BigRat::from_i64(*n)),
        MathExpr::RatLit(n, d) => BigRat::from_frac(*n, *d).ok(),
        MathExpr::Var(v) => env.get(v).cloned(),
        MathExpr::Neg(a) => Some(-eval_exact_elementary(a, env)?),
        MathExpr::Add(a, b) => Some(eval_exact_elementary(a, env)? + eval_exact_elementary(b, env)?),
        MathExpr::Sub(a, b) => Some(eval_exact_elementary(a, env)? - eval_exact_elementary(b, env)?),
        MathExpr::Mul(a, b) => Some(eval_exact_elementary(a, env)? * eval_exact_elementary(b, env)?),
        MathExpr::Div(a, b) => (eval_exact_elementary(a, env)? / eval_exact_elementary(b, env)?).ok(),
        MathExpr::Pow(a, e) => {
            let base = eval_exact_elementary(a, env)?;
            let mut acc = BigRat::one();
            for _ in 0..*e {
                acc = acc * base.clone();
            }
            Some(acc)
        }
        MathExpr::Exp(u) => {
            let v = eval_exact_elementary(u, env)?;
            if v.is_zero() { Some(BigRat::one()) } else { None }
        }
        MathExpr::Ln(u) => {
            let v = eval_exact_elementary(u, env)?;
            if v == BigRat::one() { Some(BigRat::zero()) } else { None }
        }
        MathExpr::Sin(u) => {
            let v = eval_exact_elementary(u, env)?;
            if v.is_zero() { Some(BigRat::zero()) } else { None }
        }
        MathExpr::Cos(u) => {
            let v = eval_exact_elementary(u, env)?;
            if v.is_zero() { Some(BigRat::one()) } else { None }
        }
        _ => expr.eval_exact(env),
    }
}

/// Sound structural + Sturm proof that `∀ x ∈ ℝ, expr(x) >= 0` for smooth expressions (`WrongAcc == 0`).
pub fn is_globally_nonneg_smooth(expr: &MathExpr, var: &str) -> bool {
    // 1. Exact univariate polynomial Sturm + square-free decision procedure!
    if let Some(poly) = UniPoly::from_math_expr(expr, var) {
        return prove_univariate_nonneg_sturm(&poly, false);
    }
    // 2. Sound structural positivity closure for elementary smooth functions (`exp(u) > 0`, even powers, sums/products)
    match expr {
        MathExpr::IntLit(n) => *n >= 0,
        MathExpr::RatLit(n, d) => (*d > 0 && *n >= 0) || (*d < 0 && *n <= 0),
        MathExpr::Exp(_) => true, // ∀ u ∈ ℝ, exp(u) > 0
        MathExpr::Pow(_, e) if *e % 2 == 0 => true,
        MathExpr::Add(a, b) => is_globally_nonneg_smooth(a, var) && is_globally_nonneg_smooth(b, var),
        MathExpr::Mul(a, b) => is_globally_nonneg_smooth(a, var) && is_globally_nonneg_smooth(b, var),
        _ => false,
    }
}

/// Check that `expr` is globally `C^2`-smooth on all of `ℝ` (no poles/domain cuts like `ln`/`sqrt`/`1/x`).
fn is_entire_c2_on_reals(expr: &MathExpr) -> bool {
    match expr {
        MathExpr::IntLit(_) | MathExpr::RatLit(_, _) | MathExpr::Var(_) => true,
        MathExpr::Neg(a) | MathExpr::Exp(a) | MathExpr::Sin(a) | MathExpr::Cos(a) | MathExpr::Pow(a, _) => {
            is_entire_c2_on_reals(a)
        }
        MathExpr::Add(a, b) | MathExpr::Sub(a, b) | MathExpr::Mul(a, b) => {
            is_entire_c2_on_reals(a) && is_entire_c2_on_reals(b)
        }
        MathExpr::Div(a, b) => {
            // Only constant non-zero denominators are entire on ℝ!
            matches!(b.as_ref(), MathExpr::IntLit(d) if *d != 0) && is_entire_c2_on_reals(a)
        }
        _ => false,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConvexMinResult {
    pub proved: bool,
    pub deriv_zero_at_xstar: bool,
    pub second_deriv_nonneg: bool,
    pub min_value: Option<BigRat>,
    pub method: String,
}

/// Certified global convexity minimization theorem:
/// If `f : ℝ → ℝ` is globally `C^2` on `ℝ`, `f'(x*) == 0`, and `∀ x ∈ ℝ, f''(x) >= 0`,
/// then `∀ x ∈ ℝ, f(x) >= f(x*)`! (`WrongAcc == 0`)
pub fn prove_convex_global_min(expr: &MathExpr, var: &str, x_star: &BigRat) -> ConvexMinResult {
    if !is_entire_c2_on_reals(expr) {
        return ConvexMinResult {
            proved: false,
            deriv_zero_at_xstar: false,
            second_deriv_nonneg: false,
            min_value: None,
            method: "Theory3:expression_not_entire_C2_on_R".into(),
        };
    }
    let Some(df) = symbolic_deriv(expr, var) else {
        return ConvexMinResult {
            proved: false,
            deriv_zero_at_xstar: false,
            second_deriv_nonneg: false,
            min_value: None,
            method: "Theory3:first_deriv_unsupported".into(),
        };
    };
    let Some(ddf) = symbolic_deriv(&df, var) else {
        return ConvexMinResult {
            proved: false,
            deriv_zero_at_xstar: false,
            second_deriv_nonneg: false,
            min_value: None,
            method: "Theory3:second_deriv_unsupported".into(),
        };
    };
    let mut env = BTreeMap::new();
    env.insert(var.to_string(), x_star.clone());
    let df_at = eval_exact_elementary(&df, &env);
    let deriv_zero = df_at.as_ref().map(|v| v.is_zero()).unwrap_or(false);
    let min_val = eval_exact_elementary(expr, &env);
    let convex = is_globally_nonneg_smooth(&ddf, var);
    let proved = deriv_zero && convex && min_val.is_some();
    ConvexMinResult {
        proved,
        deriv_zero_at_xstar: deriv_zero,
        second_deriv_nonneg: convex,
        min_value: min_val,
        method: if proved {
            "Theory3:ConvexGlobalMin(entire_C2 + f'(x*)==0 + f''>=0)".into()
        } else {
            format!("Theory3:ConvexGlobalMin_unproved(df0={deriv_zero}, convex={convex})")
        },
    }
}

/// Exact polynomial antiderivative `F(x)` with `F(0) = 0` and `F'(x) == poly(x)`.
pub fn exact_poly_antideriv(poly: &UniPoly) -> UniPoly {
    if poly.is_zero() {
        return UniPoly::zero();
    }
    let mut coeffs = Vec::with_capacity(poly.coeffs.len() + 1);
    coeffs.push(BigRat::zero());
    for (i, c) in poly.coeffs.iter().enumerate() {
        let denom = BigRat::from_i64((i + 1) as i64);
        coeffs.push((c.clone() / denom).unwrap());
    }
    UniPoly::from_coeffs(coeffs)
}

/// Fundamental Theorem of Calculus exact polynomial definite integral `∫_a^b f(x) dx`:
/// computes `F = antideriv(f)`, checks `F.deriv() == f` identically in `ℚ[x]`, and returns `(F(b) - F(a), ftc_ok)`.
pub fn eval_definite_integral_poly(
    expr: &MathExpr,
    var: &str,
    a: &BigRat,
    b: &BigRat,
) -> Option<(BigRat, bool)> {
    let f = UniPoly::from_math_expr(expr, var)?;
    let big_f = exact_poly_antideriv(&f);
    let ftc_ok = big_f.deriv() == f;
    if !ftc_ok {
        return None;
    }
    Some((big_f.eval(b) - big_f.eval(a), true))
}

/// Exact rational function limit `lim_{x -> x0} num(x) / den(x)` via exact L'Hôpital's rule / `(x - x0)` cancellation
/// over `UniPoly(ℚ)`. Returns `Some((limit_value, lhopital_steps))` when the limit exists and is finite.
pub fn eval_rational_limit(
    num: &MathExpr,
    den: &MathExpr,
    var: &str,
    x0: &BigRat,
) -> Option<(BigRat, usize)> {
    let mut p = UniPoly::from_math_expr(num, var)?;
    let mut q = UniPoly::from_math_expr(den, var)?;
    if q.is_zero() {
        return None;
    }
    for step in 0..=12 {
        let pv = p.eval(x0);
        let qv = q.eval(x0);
        if !qv.is_zero() {
            return Some(((pv / qv).ok()?, step));
        }
        if !pv.is_zero() {
            // Non-zero over zero => diverges (±∞), no finite limit!
            return None;
        }
        // Exact 0/0 indeterminate form: apply exact polynomial L'Hôpital (`p'/q'`)!
        p = p.deriv();
        q = q.deriv();
        if q.is_zero() {
            return None;
        }
    }
    None
}
