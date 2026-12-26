//! Native Axon Mathlib Theory 1: Sets, Exact Intervals (`Set.Icc`/`Set.Ioo`), & Certified Extrema (`IsLeast`/`IsGreatest`).
//!
//! 100% Axon-native exact `BigRat` + Layer-0 `C2` SOS-Farkas verification (`WrongAcc == 0`).

use crate::ast_math::{Conjecture, MathExpr, MathPred, VarDomain};
use crate::oracle_sos::prove_sos_or_farkas;
use axon_proof_kernel::{BigRat, CertCheckReceipt, Poly};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Exact real interval over rational endpoints (`[lo, hi]`, `(lo, hi)`, `[lo, hi)`, `(lo, hi]`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExactInterval {
    pub lo: BigRat,
    pub hi: BigRat,
    pub lo_closed: bool,
    pub hi_closed: bool,
}

impl ExactInterval {
    pub fn icc(lo: BigRat, hi: BigRat) -> Self {
        Self { lo, hi, lo_closed: true, hi_closed: true }
    }

    pub fn ioo(lo: BigRat, hi: BigRat) -> Self {
        Self { lo, hi, lo_closed: false, hi_closed: false }
    }

    pub fn ico(lo: BigRat, hi: BigRat) -> Self {
        Self { lo, hi, lo_closed: true, hi_closed: false }
    }

    pub fn ioc(lo: BigRat, hi: BigRat) -> Self {
        Self { lo, hi, lo_closed: false, hi_closed: true }
    }

    pub fn is_empty(&self) -> bool {
        if self.lo > self.hi {
            return true;
        }
        if self.lo == self.hi {
            return !(self.lo_closed && self.hi_closed);
        }
        false
    }

    pub fn contains(&self, x: &BigRat) -> bool {
        if self.is_empty() {
            return false;
        }
        let ok_lo = if self.lo_closed { *x >= self.lo } else { *x > self.lo };
        let ok_hi = if self.hi_closed { *x <= self.hi } else { *x < self.hi };
        ok_lo && ok_hi
    }

    /// Exact theorem `self ⊆ other`.
    pub fn is_subset_of(&self, other: &Self) -> bool {
        if self.is_empty() {
            return true;
        }
        if other.is_empty() {
            return false;
        }
        let lo_ok = self.lo > other.lo || (self.lo == other.lo && (other.lo_closed || !self.lo_closed));
        let hi_ok = self.hi < other.hi || (self.hi == other.hi && (other.hi_closed || !self.hi_closed));
        lo_ok && hi_ok
    }

    /// Exact interval intersection `self ∩ other`.
    pub fn intersect(&self, other: &Self) -> Self {
        let (lo, lo_closed) = if self.lo > other.lo {
            (self.lo.clone(), self.lo_closed)
        } else if other.lo > self.lo {
            (other.lo.clone(), other.lo_closed)
        } else {
            (self.lo.clone(), self.lo_closed && other.lo_closed)
        };
        let (hi, hi_closed) = if self.hi < other.hi {
            (self.hi.clone(), self.hi_closed)
        } else if other.hi < self.hi {
            (other.hi.clone(), other.hi_closed)
        } else {
            (self.hi.clone(), self.hi_closed && other.hi_closed)
        };
        Self { lo, hi, lo_closed, hi_closed }
    }

    pub fn is_disjoint(&self, other: &Self) -> bool {
        self.intersect(other).is_empty()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SetExtremumResult {
    pub proved: bool,
    pub is_least: bool,
    pub bound_cert: Option<CertCheckReceipt>,
    pub witness_verified: bool,
    pub method: String,
}

/// Layer-0 certified `IsLeast {y | ∃ x, y = expr(x)} bound` (`is_least = true`)
/// or `IsGreatest {y | ∃ x, y = expr(x)} bound` (`is_least = false`).
///
/// Soundness (`WrongAcc == 0`): proves BOTH:
///   1. Exact attainment: `expr.eval_exact(witness) == Some(bound)` AND every hypothesis holds at `witness`,
///   2. Universal bound: `∀ x, hyps(x) -> (expr(x) - bound >= 0)` (or `bound - expr(x) >= 0`),
///      verified by Layer-0 `C2` SOS-Farkas (`receipt.accepted == true`)!
pub fn verify_certified_extremum(
    expr: &MathExpr,
    vars: &[(String, VarDomain)],
    bound: &BigRat,
    witness: &BTreeMap<String, BigRat>,
    is_least: bool,
    hyps: &[MathPred],
) -> SetExtremumResult {
    // 1. Check exact witness domain compatibility, hypotheses, and attainment
    for (vn, dom) in vars {
        let Some(wv) = witness.get(vn) else {
            return SetExtremumResult {
                proved: false,
                is_least,
                bound_cert: None,
                witness_verified: false,
                method: format!("missing witness for variable `{vn}`"),
            };
        };
        let dom_ok = match dom {
            VarDomain::Nat => !wv.is_neg() && wv.den().to_u64() == Some(1),
            VarDomain::Int => wv.den().to_u64() == Some(1),
            VarDomain::NonNegReal => !wv.is_neg(),
            VarDomain::PosReal => wv.is_pos(),
            VarDomain::UnitInterval => !wv.is_neg() && *wv <= BigRat::one(),
            VarDomain::BitVec64 => !wv.is_neg() && wv.den().to_u64() == Some(1),
            VarDomain::Real | VarDomain::Complex => true,
        };
        if !dom_ok {
            return SetExtremumResult {
                proved: false,
                is_least,
                bound_cert: None,
                witness_verified: false,
                method: format!("witness for `{vn}` violates domain {dom:?}"),
            };
        }
    }
    for h in hyps {
        if h.eval_exact(witness) != Some(true) {
            return SetExtremumResult {
                proved: false,
                is_least,
                bound_cert: None,
                witness_verified: false,
                method: "witness does not satisfy all hypotheses".into(),
            };
        }
    }
    let attained = expr.eval_exact(witness);
    if attained.as_ref() != Some(bound) {
        return SetExtremumResult {
            proved: false,
            is_least,
            bound_cert: None,
            witness_verified: false,
            method: "witness does not attain claimed extremum bound".into(),
        };
    }

    // 2. Prove universal bound via Layer-0 O2 SOS-Farkas
    let mut var_idx = BTreeMap::new();
    for (i, (vn, _)) in vars.iter().enumerate() {
        var_idx.insert(vn.clone(), i as u16);
    }
    let Some(p_expr) = expr.to_poly(&var_idx) else {
        return SetExtremumResult {
            proved: false,
            is_least,
            bound_cert: None,
            witness_verified: true,
            method: "expression is not polynomial for SOS bound".into(),
        };
    };
    let p_bound = Poly::constant(bound.clone());
    let target = if is_least { p_expr.sub(&p_bound) } else { p_bound.sub(&p_expr) };

    let mut nonneg_hyps = Vec::new();
    for (vn, dom) in vars {
        if let Some(&vid) = var_idx.get(vn) {
            match dom {
                VarDomain::Nat | VarDomain::NonNegReal | VarDomain::PosReal | VarDomain::BitVec64 => {
                    nonneg_hyps.push(Poly::var(vid));
                }
                VarDomain::UnitInterval => {
                    nonneg_hyps.push(Poly::var(vid));
                    nonneg_hyps.push(Poly::from_i64(1).sub(&Poly::var(vid)));
                }
                VarDomain::Int | VarDomain::Real | VarDomain::Complex => {}
            }
        }
    }
    for h in hyps {
        if let Some(hp) = h.to_nonneg_poly(&var_idx) {
            nonneg_hyps.push(hp);
        } else if let MathPred::Eq(a, b) = h {
            if let (Some(pa), Some(pb)) = (a.to_poly(&var_idx), b.to_poly(&var_idx)) {
                nonneg_hyps.push(pa.sub(&pb));
                nonneg_hyps.push(pb.sub(&pa));
            }
        }
    }

    let sos = prove_sos_or_farkas(&target, &nonneg_hyps);
    let cert_ok = sos.proved && sos.receipt.as_ref().map(|r| r.valid).unwrap_or(false);
    SetExtremumResult {
        proved: cert_ok,
        is_least,
        bound_cert: sos.receipt,
        witness_verified: true,
        method: if cert_ok {
            format!("Theory1:CertifiedExtremum(exact_witness + {})", sos.method)
        } else {
            format!("Theory1:witness_ok_but_universal_bound_unproved({})", sos.method)
        },
    }
}

/// Exact verification of `{x : ℝ | p_minus_c(x) <= 0} = Set.Icc a b` for monic quadratics:
/// holds iff `a <= b` AND `p_minus_c(x) == (x - a) * (x - b)` identically in `ℚ[x]`.
pub fn verify_monic_quad_icc(p_minus_c: &MathExpr, var: &str, a: &BigRat, b: &BigRat) -> bool {
    if a > b {
        return false;
    }
    let mut var_idx = BTreeMap::new();
    var_idx.insert(var.to_string(), 0u16);
    let Some(lhs) = p_minus_c.to_poly(&var_idx) else {
        return false;
    };
    let x = Poly::var(0);
    let rhs = x.sub(&Poly::constant(a.clone())).mul(&x.sub(&Poly::constant(b.clone())));
    lhs.sub(&rhs).is_zero()
}

/// Convenience helper: build a `Conjecture` asserting `expr >= bound` (or `<=`) for `ProofSession`.
pub fn extremum_bound_conjecture(
    name: impl Into<String>,
    expr: &MathExpr,
    vars: Vec<(String, VarDomain)>,
    hyps: Vec<MathPred>,
    bound: &BigRat,
    is_least: bool,
) -> Option<Conjecture> {
    let n = bound.num().to_i64()?;
    let d = bound.den().to_u64()? as i64;
    let b_expr = if d == 1 { MathExpr::IntLit(n) } else { MathExpr::RatLit(n, d) };
    let goal = if is_least {
        MathPred::Ge(expr.clone(), b_expr)
    } else {
        MathPred::Le(expr.clone(), b_expr)
    };
    Some(Conjecture {
        name: name.into(),
        domain: "theory_sets".into(),
        vars,
        hypotheses: hyps,
        goal,
        description: "Theory 1 certified extremum universal bound".into(),
    })
}
