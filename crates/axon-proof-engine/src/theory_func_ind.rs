//! Native Axon Mathlib Theory 5: Functions, Bijections (`Equiv`), Injective Cancellation,
//! Exact Certified Primality (`IsPrime`), & Native Rust Symbolic Peano Induction (`∑`/`∏`).
//!
//! 100% Axon-native exact arithmetic & Layer-0 verification (`WrongAcc == 0`).

use crate::ast_math::{Conjecture, MathExpr, MathPred, VarDomain};
use crate::oracle_falsify::FalsifyBudget;
use crate::search::{ProofSession, SearchVerdict};
use axon_proof_kernel::BigRat;
use serde::{Deserialize, Serialize};

fn mul_mod_u64(a: u64, b: u64, m: u64) -> u64 {
    ((a as u128 * b as u128) % (m as u128)) as u64
}

fn pow_mod_u64(mut base: u64, mut exp: u64, m: u64) -> u64 {
    if m == 1 {
        return 0;
    }
    let mut acc = 1u64;
    base %= m;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = mul_mod_u64(acc, base, m);
        }
        exp >>= 1;
        if exp > 0 {
            base = mul_mod_u64(base, base, m);
        }
    }
    acc
}

/// 100% deterministic primality test for ALL 64-bit unsigned integers (`n < 2^64`).
/// Uses exact small-prime division + proven 12-base deterministic Miller-Rabin set
/// `[2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]` (Sorenson & Webster 2015).
pub fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    const SMALL: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for &p in &SMALL {
        if n == p {
            return true;
        }
        if n % p == 0 {
            return false;
        }
    }
    let mut d = n - 1;
    let mut s = 0u32;
    while d % 2 == 0 {
        d /= 2;
        s += 1;
    }
    'witness: for &a in &SMALL {
        if a >= n {
            continue;
        }
        let mut x = pow_mod_u64(a, d, n);
        if x == 1 || x == n - 1 {
            continue 'witness;
        }
        for _ in 1..s {
            x = mul_mod_u64(x, x, n);
            if x == n - 1 {
                continue 'witness;
            }
        }
        return false;
    }
    true
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrimalityCert {
    Prime { n: u64, witness_method: String },
    Composite { n: u64, factor_a: u64, factor_b: u64 },
    UnitOrZero { n: u64 },
}

/// Produce a self-certifying primality or composite-factor certificate for `n`.
pub fn certify_primality(n: u64) -> PrimalityCert {
    if n < 2 {
        return PrimalityCert::UnitOrZero { n };
    }
    if is_prime_u64(n) {
        let method = if n <= 1_000_000 {
            "exact_trial_and_det_mr12".into()
        } else {
            "deterministic_miller_rabin_12bases_u64".into()
        };
        return PrimalityCert::Prime { n, witness_method: method };
    }
    // Find an explicit non-trivial factor witness `1 < d < n` with `d * (n / d) == n`
    if n % 2 == 0 {
        return PrimalityCert::Composite { n, factor_a: 2, factor_b: n / 2 };
    }
    let mut d = 3u64;
    while d <= 1_000_000 && d.saturating_mul(d) <= n {
        if n % d == 0 {
            return PrimalityCert::Composite { n, factor_a: d, factor_b: n / d };
        }
        d += 2;
    }
    // Pollard-rho deterministic fallback for large semiprimes
    let mut c = 1u64;
    while c < 32 {
        let mut x = 2u64;
        let mut y = 2u64;
        let mut g = 1u64;
        let f = |v: u64| (mul_mod_u64(v, v, n) + c) % n;
        for _ in 0..200_000 {
            x = f(x);
            y = f(f(y));
            let diff = x.abs_diff(y);
            g = gcd_u64(diff, n);
            if g > 1 {
                break;
            }
        }
        if g > 1 && g < n {
            return PrimalityCert::Composite { n, factor_a: g, factor_b: n / g };
        }
        c += 1;
    }
    PrimalityCert::Composite { n, factor_a: 1, factor_b: n }
}

pub fn verify_primality_cert(cert: &PrimalityCert) -> bool {
    match cert {
        PrimalityCert::UnitOrZero { n } => *n < 2,
        PrimalityCert::Prime { n, .. } => is_prime_u64(*n),
        PrimalityCert::Composite { n, factor_a, factor_b } => {
            *factor_a > 1 && *factor_b > 1 && factor_a.checked_mul(*factor_b) == Some(*n)
        }
    }
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Exact rational affine bijection `f(x) = a * x + b` (`a != 0`) with verified inverse `f^{-1}(y) = (y - b) / a`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AffineEquiv {
    pub a: BigRat,
    pub b: BigRat,
}

impl AffineEquiv {
    pub fn new(a: BigRat, b: BigRat) -> Option<Self> {
        if a.is_zero() {
            return None;
        }
        Some(Self { a, b })
    }

    pub fn apply(&self, x: &BigRat) -> BigRat {
        self.a.clone() * x.clone() + self.b.clone()
    }

    pub fn inverse(&self, y: &BigRat) -> BigRat {
        ((y.clone() - self.b.clone()) / self.a.clone()).unwrap()
    }

    /// Exact algebraic bijection verification: `a != 0` and `(a * (1/a)) == 1`, plus round-trip check.
    pub fn verify_bijection(&self, sample: &BigRat) -> bool {
        if self.a.is_zero() {
            return false;
        }
        let inv_a = match BigRat::one() / self.a.clone() {
            Ok(v) => v,
            Err(_) => return false,
        };
        let id_ok = (self.a.clone() * inv_a) == BigRat::one();
        let rt1 = self.inverse(&self.apply(sample)) == *sample;
        let rt2 = self.apply(&self.inverse(sample)) == *sample;
        id_ok && rt1 && rt2
    }
}

/// Check if an expression is guaranteed strictly positive (`> 0`) or non-negative (`>= 0`) by variable domains/hypotheses.
fn expr_guaranteed_sign(
    expr: &MathExpr,
    vars: &[(String, VarDomain)],
    hyps: &[MathPred],
    strict_pos: bool,
) -> bool {
    match expr {
        MathExpr::IntLit(n) => if strict_pos { *n > 0 } else { *n >= 0 },
        MathExpr::RatLit(n, d) => {
            if *d == 0 {
                false
            } else if strict_pos {
                (*n > 0 && *d > 0) || (*n < 0 && *d < 0)
            } else {
                (*n >= 0 && *d > 0) || (*n <= 0 && *d < 0)
            }
        }
        MathExpr::Exp(_) => true,
        MathExpr::Var(v) => {
            for (vn, dom) in vars {
                if vn == v {
                    match dom {
                        VarDomain::PosReal => return true,
                        VarDomain::NonNegReal | VarDomain::Nat | VarDomain::UnitInterval | VarDomain::BitVec64
                            if !strict_pos =>
                        {
                            return true;
                        }
                        _ => {}
                    }
                }
            }
            for h in hyps {
                match h {
                    MathPred::Gt(MathExpr::Var(hv), MathExpr::IntLit(c)) if hv == v && *c >= 0 => return true,
                    MathPred::Lt(MathExpr::IntLit(c), MathExpr::Var(hv)) if hv == v && *c >= 0 => return true,
                    MathPred::Ge(MathExpr::Var(hv), MathExpr::IntLit(c)) if hv == v => {
                        if (*c > 0) || (!strict_pos && *c >= 0) {
                            return true;
                        }
                    }
                    MathPred::Le(MathExpr::IntLit(c), MathExpr::Var(hv)) if hv == v => {
                        if (*c > 0) || (!strict_pos && *c >= 0) {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
            false
        }
        MathExpr::Add(a, b) => {
            let a_pos = expr_guaranteed_sign(a, vars, hyps, true);
            let b_pos = expr_guaranteed_sign(b, vars, hyps, true);
            let a_nn = expr_guaranteed_sign(a, vars, hyps, false);
            let b_nn = expr_guaranteed_sign(b, vars, hyps, false);
            if strict_pos {
                (a_pos && b_nn) || (a_nn && b_pos)
            } else {
                a_nn && b_nn
            }
        }
        MathExpr::Mul(a, b) => {
            expr_guaranteed_sign(a, vars, hyps, strict_pos) && expr_guaranteed_sign(b, vars, hyps, strict_pos)
        }
        MathExpr::Pow(a, e) => {
            if *e == 0 {
                true
            } else if strict_pos {
                expr_guaranteed_sign(a, vars, hyps, true)
            } else {
                (*e % 2 == 0) || expr_guaranteed_sign(a, vars, hyps, false)
            }
        }
        _ => false,
    }
}

/// Sound injective / strictly-monotone function cancellation (`WrongAcc == 0`):
///   - `exp(u) op exp(v)` -> `u op v` (valid for ALL `u, v ∈ ℝ` and all `op ∈ {==, !=, <=, <, >=, >}`)
///   - `ln(u) op ln(v)` -> `u op v` (strictly when `u > 0` AND `v > 0` are domain/hyp-guaranteed!)
///   - `sqrt(u) op sqrt(v)` -> `u op v` (strictly when `u >= 0` AND `v >= 0` are domain/hyp-guaranteed!)
pub fn apply_injective_cancel(
    pred: &MathPred,
    vars: &[(String, VarDomain)],
    hyps: &[MathPred],
) -> Option<(MathPred, String)> {
    let rebuild = |lhs: MathExpr, rhs: MathExpr| -> MathPred {
        match pred {
            MathPred::Eq(_, _) => MathPred::Eq(lhs, rhs),
            MathPred::Ne(_, _) => MathPred::Ne(lhs, rhs),
            MathPred::Le(_, _) => MathPred::Le(lhs, rhs),
            MathPred::Lt(_, _) => MathPred::Lt(lhs, rhs),
            MathPred::Ge(_, _) => MathPred::Ge(lhs, rhs),
            MathPred::Gt(_, _) => MathPred::Gt(lhs, rhs),
            _ => pred.clone(),
        }
    };
    let (lhs, rhs) = match pred {
        MathPred::Eq(a, b)
        | MathPred::Ne(a, b)
        | MathPred::Le(a, b)
        | MathPred::Lt(a, b)
        | MathPred::Ge(a, b)
        | MathPred::Gt(a, b) => (a, b),
        _ => return None,
    };
    match (lhs, rhs) {
        (MathExpr::Exp(u), MathExpr::Exp(v)) => {
            Some((rebuild((**u).clone(), (**v).clone()), "Theory5:exp_strict_mono_cancel".into()))
        }
        (MathExpr::Ln(u), MathExpr::Ln(v))
            if expr_guaranteed_sign(u, vars, hyps, true) && expr_guaranteed_sign(v, vars, hyps, true) =>
        {
            Some((rebuild((**u).clone(), (**v).clone()), "Theory5:ln_strict_mono_cancel".into()))
        }
        (MathExpr::Sqrt(u), MathExpr::Sqrt(v))
            if expr_guaranteed_sign(u, vars, hyps, false) && expr_guaranteed_sign(v, vars, hyps, false) =>
        {
            Some((rebuild((**u).clone(), (**v).clone()), "Theory5:sqrt_strict_mono_cancel".into()))
        }
        _ => None,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PeanoInductionResult {
    pub proved: bool,
    pub base_proved: bool,
    pub step_proved: bool,
    pub method: String,
}

/// Native Rust Layer-0 Peano induction for symbolic sums `∀ n : ℕ, ∑_{k=0}^{n-1} body(k) == closed_form(n)`.
/// Verifies BOTH base case (`0 == closed_form(0)`) AND step (`closed_form(n) + body(n) == closed_form(n+1)`)
/// through `ProofSession` (`WrongAcc == 0`)!
pub fn prove_peano_sum_identity(
    sess: &mut ProofSession,
    k_var: &str,
    n_var: &str,
    body: &MathExpr,
    closed_form: &MathExpr,
) -> PeanoInductionResult {
    let mut b_vars = Vec::new();
    body.vars(&mut b_vars);
    // Soundness guard: `n_var` must NOT occur free in `body` (otherwise summing step changes inner terms!)
    if k_var == n_var || b_vars.iter().any(|v| v == n_var) {
        return PeanoInductionResult {
            proved: false,
            base_proved: false,
            step_proved: false,
            method: "Theory5:peano_sum_guard_failed(n_free_in_body)".into(),
        };
    }
    let fb = FalsifyBudget::default();
    let f0 = closed_form.substitute(n_var, &MathExpr::IntLit(0));
    let f_np1 = closed_form.substitute(n_var, &MathExpr::add(MathExpr::var(n_var), MathExpr::IntLit(1)));
    let body_at_n = body.substitute(k_var, &MathExpr::var(n_var));

    let base_conj = Conjecture {
        name: "theory5_peano_sum_base".into(),
        domain: "theory_func_ind".into(),
        vars: vec![],
        hypotheses: vec![],
        goal: MathPred::Eq(MathExpr::IntLit(0), f0),
        description: "Peano sum base case n=0".into(),
    };
    let step_conj = Conjecture {
        name: "theory5_peano_sum_step".into(),
        domain: "theory_func_ind".into(),
        vars: vec![(n_var.to_string(), VarDomain::Nat)],
        hypotheses: vec![],
        goal: MathPred::Eq(MathExpr::add(closed_form.clone(), body_at_n), f_np1),
        description: "Peano sum inductive step n -> n+1".into(),
    };
    let base_ok = sess.prove_conjecture(&base_conj, &fb).verdict == SearchVerdict::Proved;
    let step_ok = if base_ok {
        sess.prove_conjecture(&step_conj, &fb).verdict == SearchVerdict::Proved
    } else {
        false
    };
    PeanoInductionResult {
        proved: base_ok && step_ok,
        base_proved: base_ok,
        step_proved: step_ok,
        method: if base_ok && step_ok {
            "Theory5:NativePeanoSumInduction(base + step Layer-0 verified)".into()
        } else {
            format!("Theory5:NativePeanoSumInduction_unproved(base={base_ok}, step={step_ok})")
        },
    }
}

/// Native Rust Layer-0 Peano induction for symbolic products `∀ n : ℕ, ∏_{k=0}^{n-1} body(k) == closed_form(n)`.
pub fn prove_peano_prod_identity(
    sess: &mut ProofSession,
    k_var: &str,
    n_var: &str,
    body: &MathExpr,
    closed_form: &MathExpr,
) -> PeanoInductionResult {
    let mut b_vars = Vec::new();
    body.vars(&mut b_vars);
    if k_var == n_var || b_vars.iter().any(|v| v == n_var) {
        return PeanoInductionResult {
            proved: false,
            base_proved: false,
            step_proved: false,
            method: "Theory5:peano_prod_guard_failed(n_free_in_body)".into(),
        };
    }
    let fb = FalsifyBudget::default();
    let f0 = closed_form.substitute(n_var, &MathExpr::IntLit(0));
    let f_np1 = closed_form.substitute(n_var, &MathExpr::add(MathExpr::var(n_var), MathExpr::IntLit(1)));
    let body_at_n = body.substitute(k_var, &MathExpr::var(n_var));

    let base_conj = Conjecture {
        name: "theory5_peano_prod_base".into(),
        domain: "theory_func_ind".into(),
        vars: vec![],
        hypotheses: vec![],
        goal: MathPred::Eq(MathExpr::IntLit(1), f0),
        description: "Peano prod base case n=0".into(),
    };
    let step_conj = Conjecture {
        name: "theory5_peano_prod_step".into(),
        domain: "theory_func_ind".into(),
        vars: vec![(n_var.to_string(), VarDomain::Nat)],
        hypotheses: vec![],
        goal: MathPred::Eq(MathExpr::mul(closed_form.clone(), body_at_n), f_np1),
        description: "Peano prod inductive step n -> n+1".into(),
    };
    let base_ok = sess.prove_conjecture(&base_conj, &fb).verdict == SearchVerdict::Proved;
    let step_ok = if base_ok {
        sess.prove_conjecture(&step_conj, &fb).verdict == SearchVerdict::Proved
    } else {
        false
    };
    PeanoInductionResult {
        proved: base_ok && step_ok,
        base_proved: base_ok,
        step_proved: step_ok,
        method: if base_ok && step_ok {
            "Theory5:NativePeanoProdInduction(base + step Layer-0 verified)".into()
        } else {
            format!("Theory5:NativePeanoProdInduction_unproved(base={base_ok}, step={step_ok})")
        },
    }
}
