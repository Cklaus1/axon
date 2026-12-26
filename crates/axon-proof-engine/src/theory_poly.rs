//! Native Axon Mathlib Theory 2: Exact Univariate Polynomials over `ℚ` (`Polynomial ℚ`),
//! Formal Derivative, Exact Discriminant, Vieta Relations, Rational Root Theorem,
//! Square-Free Decomposition, and Exact Sturm Real-Root Counting (`WrongAcc == 0`).

use crate::ast_math::MathExpr;
use axon_proof_kernel::{BigInt, BigNat, BigRat};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Exact univariate polynomial `∑_{i=0}^d coeffs[i] * x^i` over `BigRat`,
/// normalized so `coeffs.last()` is never zero (the zero polynomial has `coeffs.is_empty()`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UniPoly {
    pub coeffs: Vec<BigRat>,
}

impl UniPoly {
    pub fn zero() -> Self {
        Self { coeffs: Vec::new() }
    }

    pub fn constant(c: BigRat) -> Self {
        if c.is_zero() {
            Self::zero()
        } else {
            Self { coeffs: vec![c] }
        }
    }

    pub fn from_i64(c: i64) -> Self {
        Self::constant(BigRat::from_i64(c))
    }

    pub fn from_coeffs(mut coeffs: Vec<BigRat>) -> Self {
        while coeffs.last().map(|c| c.is_zero()).unwrap_or(false) {
            coeffs.pop();
        }
        Self { coeffs }
    }

    pub fn x() -> Self {
        Self { coeffs: vec![BigRat::zero(), BigRat::one()] }
    }

    pub fn is_zero(&self) -> bool {
        self.coeffs.is_empty()
    }

    pub fn degree(&self) -> usize {
        if self.coeffs.is_empty() { 0 } else { self.coeffs.len() - 1 }
    }

    pub fn leading_coeff(&self) -> BigRat {
        self.coeffs.last().cloned().unwrap_or_else(BigRat::zero)
    }

    pub fn coeff(&self, i: usize) -> BigRat {
        self.coeffs.get(i).cloned().unwrap_or_else(BigRat::zero)
    }

    pub fn neg(&self) -> Self {
        Self { coeffs: self.coeffs.iter().map(|c| -c.clone()).collect() }
    }

    pub fn scale(&self, s: &BigRat) -> Self {
        if s.is_zero() || self.is_zero() {
            return Self::zero();
        }
        Self::from_coeffs(self.coeffs.iter().map(|c| c.clone() * s.clone()).collect())
    }

    pub fn make_monic(&self) -> Self {
        if self.is_zero() {
            return Self::zero();
        }
        let lc = self.leading_coeff();
        let inv = (BigRat::one() / lc).unwrap();
        self.scale(&inv)
    }

    pub fn add(&self, other: &Self) -> Self {
        let n = self.coeffs.len().max(other.coeffs.len());
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(self.coeff(i) + other.coeff(i));
        }
        Self::from_coeffs(out)
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.add(&other.neg())
    }

    pub fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut out = vec![BigRat::zero(); self.coeffs.len() + other.coeffs.len() - 1];
        for (i, a) in self.coeffs.iter().enumerate() {
            if a.is_zero() {
                continue;
            }
            for (j, b) in other.coeffs.iter().enumerate() {
                if !b.is_zero() {
                    out[i + j] = out[i + j].clone() + (a.clone() * b.clone());
                }
            }
        }
        Self::from_coeffs(out)
    }

    pub fn pow(&self, mut e: u32) -> Self {
        let mut acc = Self::from_i64(1);
        let mut base = self.clone();
        while e > 0 {
            if e & 1 == 1 {
                acc = acc.mul(&base);
            }
            e >>= 1;
            if e > 0 {
                base = base.mul(&base);
            }
        }
        acc
    }

    /// Exact Euclidean division `self = q * divisor + r` with `r == 0 || deg(r) < deg(divisor)`.
    pub fn div_rem(&self, divisor: &Self) -> Option<(Self, Self)> {
        if divisor.is_zero() {
            return None;
        }
        if self.is_zero() || self.degree() < divisor.degree() {
            return Some((Self::zero(), self.clone()));
        }
        let d_deg = divisor.degree();
        let d_lc = divisor.leading_coeff();
        let mut rem = self.coeffs.clone();
        let mut quot = vec![BigRat::zero(); self.degree() - d_deg + 1];
        for k in (0..=self.degree() - d_deg).rev() {
            let lead = rem[k + d_deg].clone();
            if lead.is_zero() {
                continue;
            }
            let q = (lead / d_lc.clone()).ok()?;
            quot[k] = q.clone();
            for j in 0..=d_deg {
                let sub_term = q.clone() * divisor.coeffs[j].clone();
                rem[k + j] = rem[k + j].clone() - sub_term;
            }
        }
        Some((Self::from_coeffs(quot), Self::from_coeffs(rem)))
    }

    /// Exact Horner evaluation `p(x)`.
    pub fn eval(&self, x: &BigRat) -> BigRat {
        let mut acc = BigRat::zero();
        for c in self.coeffs.iter().rev() {
            acc = acc * x.clone() + c.clone();
        }
        acc
    }

    /// Exact formal derivative `p'(x)`.
    pub fn deriv(&self) -> Self {
        if self.coeffs.len() <= 1 {
            return Self::zero();
        }
        let mut out = Vec::with_capacity(self.coeffs.len() - 1);
        for i in 1..self.coeffs.len() {
            out.push(self.coeffs[i].clone() * BigRat::from_i64(i as i64));
        }
        Self::from_coeffs(out)
    }

    /// Exact monic polynomial GCD in `ℚ[x]`.
    pub fn gcd(&self, other: &Self) -> Self {
        let mut a = self.clone();
        let mut b = other.clone();
        while !b.is_zero() {
            let Some((_, r)) = a.div_rem(&b) else {
                break;
            };
            a = b;
            b = r;
        }
        a.make_monic()
    }

    /// Square-free part `p / gcd(p, p')` (monic, exact same set of roots as `p` each with multiplicity 1).
    pub fn square_free_part(&self) -> Self {
        if self.is_zero() {
            return Self::zero();
        }
        if self.degree() == 0 {
            return Self::from_i64(1);
        }
        let g = self.gcd(&self.deriv());
        let (q, _) = self.div_rem(&g).unwrap();
        q.make_monic()
    }

    /// Exact square-free multiplicity decomposition: returns `(mult, f_mult)` where `f_mult` is monic
    /// square-free, pairwise coprime, and `self == lc * ∏ f_mult^mult`.
    pub fn square_free_decomposition(&self) -> Vec<(usize, Self)> {
        if self.is_zero() || self.degree() == 0 {
            return Vec::new();
        }
        let mut g = self.make_monic();
        // `y[k]` = product of all factors of multiplicity >= k
        let mut y_seq: Vec<Self> = Vec::new();
        while g.degree() > 0 {
            let w = g.gcd(&g.deriv());
            let (y, _) = g.div_rem(&w).unwrap();
            y_seq.push(y.make_monic());
            g = w;
        }
        let mut out = Vec::new();
        for k in 0..y_seq.len() {
            let f_k = if k + 1 < y_seq.len() {
                let (q, _) = y_seq[k].div_rem(&y_seq[k + 1]).unwrap();
                q.make_monic()
            } else {
                y_seq[k].clone()
            };
            if f_k.degree() > 0 {
                out.push((k + 1, f_k));
            }
        }
        out
    }

    /// Exact discriminant for degree 1, 2, 3 polynomials (`None` for deg 0 or > 3).
    pub fn discriminant(&self) -> Option<BigRat> {
        match self.degree() {
            1 if !self.is_zero() => Some(BigRat::one()),
            2 => {
                let c = self.coeff(0);
                let b = self.coeff(1);
                let a = self.coeff(2);
                Some(b.clone() * b - BigRat::from_i64(4) * a * c)
            }
            3 => {
                let d = self.coeff(0);
                let c = self.coeff(1);
                let b = self.coeff(2);
                let a = self.coeff(3);
                // 18abcd - 4b^3d + b^2c^2 - 4ac^3 - 27a^2d^2
                let t1 = BigRat::from_i64(18) * a.clone() * b.clone() * c.clone() * d.clone();
                let t2 = BigRat::from_i64(4) * b.clone() * b.clone() * b.clone() * d.clone();
                let t3 = b.clone() * b.clone() * c.clone() * c.clone();
                let t4 = BigRat::from_i64(4) * a.clone() * c.clone() * c.clone() * c;
                let t5 = BigRat::from_i64(27) * a.clone() * a * d.clone() * d;
                Some(t1 - t2 + t3 - t4 - t5)
            }
            _ => None,
        }
    }

    /// Exact Vieta relations `(sum_of_roots, product_of_roots)` for `degree >= 1`:
    /// `sum = -a_{n-1} / a_n`, `prod = (-1)^n * a_0 / a_n`.
    pub fn vieta_sum_prod(&self) -> Option<(BigRat, BigRat)> {
        let d = self.degree();
        if self.is_zero() || d == 0 {
            return None;
        }
        let lc = self.leading_coeff();
        let sum = (-self.coeff(d - 1) / lc.clone()).ok()?;
        let mut prod = (self.coeff(0) / lc).ok()?;
        if d % 2 == 1 {
            prod = -prod;
        }
        Some((sum, prod))
    }

    /// Lower a univariate `MathExpr` in variable `var` into an exact `UniPoly` over `ℚ`.
    /// Returns `None` if another free variable or non-polynomial operator appears.
    pub fn from_math_expr(expr: &MathExpr, var: &str) -> Option<Self> {
        match expr {
            MathExpr::IntLit(n) => Some(Self::from_i64(*n)),
            MathExpr::RatLit(n, d) => Some(Self::constant(BigRat::from_frac(*n, *d).ok()?)),
            MathExpr::Var(v) if v == var => Some(Self::x()),
            MathExpr::Neg(a) => Some(Self::from_math_expr(a, var)?.neg()),
            MathExpr::Add(a, b) => Some(Self::from_math_expr(a, var)?.add(&Self::from_math_expr(b, var)?)),
            MathExpr::Sub(a, b) => Some(Self::from_math_expr(a, var)?.sub(&Self::from_math_expr(b, var)?)),
            MathExpr::Mul(a, b) => Some(Self::from_math_expr(a, var)?.mul(&Self::from_math_expr(b, var)?)),
            MathExpr::Div(a, b) => {
                let pa = Self::from_math_expr(a, var)?;
                let pb = Self::from_math_expr(b, var)?;
                if pb.degree() == 0 && !pb.is_zero() {
                    let inv = (BigRat::one() / pb.leading_coeff()).ok()?;
                    Some(pa.scale(&inv))
                } else {
                    None
                }
            }
            MathExpr::Pow(a, e) if *e <= 32 => Some(Self::from_math_expr(a, var)?.pow(*e)),
            _ => None,
        }
    }

    /// Exact Rational Root Theorem: returns all distinct rational roots sorted ascending.
    /// Clears denominators into a primitive `i128` polynomial (bounded to safe magnitudes).
    pub fn rational_roots(&self) -> Vec<BigRat> {
        if self.is_zero() || self.degree() == 0 {
            return Vec::new();
        }
        // Clear denominators via LCM of all coefficient denominators
        let mut lcm_den = BigNat::one();
        for c in &self.coeffs {
            let d = c.den();
            let g = lcm_den.gcd(d);
            let (q, _) = lcm_den.div_rem(&g);
            lcm_den = q.mul_ref(d);
        }
        let scale_rat = BigRat::new(BigInt::from_bignat(lcm_den, false), BigInt::one()).unwrap();
        let scaled = self.scale(&scale_rat);
        let mut int_coeffs = Vec::with_capacity(scaled.coeffs.len());
        for c in &scaled.coeffs {
            if c.den().to_u64() != Some(1) {
                return Vec::new();
            }
            let Some(v) = c.num().to_i64() else {
                return Vec::new();
            };
            int_coeffs.push(v);
        }

        let mut roots: Vec<BigRat> = Vec::new();
        // Factor out powers of x (root 0)
        let mut first_nz = 0usize;
        while first_nz < int_coeffs.len() && int_coeffs[first_nz] == 0 {
            first_nz += 1;
        }
        if first_nz > 0 {
            roots.push(BigRat::zero());
        }
        if first_nz >= int_coeffs.len() - 1 {
            roots.sort();
            roots.dedup();
            return roots;
        }
        let a0 = (int_coeffs[first_nz] as i128).unsigned_abs();
        let an = (*int_coeffs.last().unwrap() as i128).unsigned_abs();
        if a0 > 1_000_000 || an > 1_000_000 {
            roots.sort();
            roots.dedup();
            return roots;
        }
        let p_divs = positive_divisors_u128(a0);
        let q_divs = positive_divisors_u128(an);
        for &p in &p_divs {
            for &q in &q_divs {
                if gcd_u128(p, q) != 1 {
                    continue;
                }
                if let Ok(r_pos) = BigRat::from_frac(p as i64, q as i64) {
                    if self.eval(&r_pos).is_zero() {
                        roots.push(r_pos);
                    }
                    let r_neg = -BigRat::from_frac(p as i64, q as i64).unwrap();
                    if self.eval(&r_neg).is_zero() {
                        roots.push(r_neg);
                    }
                }
            }
        }
        roots.sort();
        roots.dedup();
        roots
    }

    /// Standard Sturm chain for the square-free part of `self`.
    pub fn sturm_sequence(&self) -> Vec<Self> {
        let p0 = self.square_free_part();
        if p0.is_zero() || p0.degree() == 0 {
            return vec![p0];
        }
        let mut seq = vec![p0.clone(), p0.deriv()];
        while let Some(last) = seq.last() {
            if last.degree() == 0 {
                break;
            }
            let prev = &seq[seq.len() - 2];
            let Some((_, rem)) = prev.div_rem(last) else {
                break;
            };
            if rem.is_zero() {
                break;
            }
            seq.push(rem.neg());
        }
        seq
    }

    /// Exact number of distinct real roots of `self` in the half-open interval `(lo, hi]`
    /// (requires `lo <= hi`, uses exact `BigRat` Sturm sign variations!).
    pub fn sturm_real_root_count(&self, lo: &BigRat, hi: &BigRat) -> usize {
        if self.is_zero() || self.degree() == 0 || lo >= hi {
            return 0;
        }
        let seq = self.sturm_sequence();
        let v_lo = sign_variations_at(&seq, lo);
        let v_hi = sign_variations_at(&seq, hi);
        v_lo.saturating_sub(v_hi)
    }

    /// Exact total number of distinct real roots of `self` on `(-∞, +∞)`.
    pub fn sturm_total_real_roots(&self) -> usize {
        if self.is_zero() || self.degree() == 0 {
            return 0;
        }
        let seq = self.sturm_sequence();
        let v_neg_inf = sign_variations_at_inf(&seq, false);
        let v_pos_inf = sign_variations_at_inf(&seq, true);
        v_neg_inf.saturating_sub(v_pos_inf)
    }
}

fn sign_of_rat(r: &BigRat) -> i8 {
    if r.is_pos() {
        1
    } else if r.is_neg() {
        -1
    } else {
        0
    }
}

fn count_sign_changes(signs: &[i8]) -> usize {
    let mut changes = 0usize;
    let mut prev = 0i8;
    for &s in signs {
        if s == 0 {
            continue;
        }
        if prev != 0 && s != prev {
            changes += 1;
        }
        prev = s;
    }
    changes
}

fn sign_variations_at(seq: &[UniPoly], x: &BigRat) -> usize {
    let signs: Vec<i8> = seq.iter().map(|p| sign_of_rat(&p.eval(x))).collect();
    count_sign_changes(&signs)
}

fn sign_variations_at_inf(seq: &[UniPoly], pos_inf: bool) -> usize {
    let signs: Vec<i8> = seq
        .iter()
        .map(|p| {
            if p.is_zero() {
                return 0;
            }
            let s = sign_of_rat(&p.leading_coeff());
            if pos_inf || p.degree() % 2 == 0 {
                s
            } else {
                -s
            }
        })
        .collect();
    count_sign_changes(&signs)
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn positive_divisors_u128(n: u128) -> Vec<u128> {
    if n == 0 {
        return Vec::new();
    }
    let mut small = Vec::new();
    let mut large = Vec::new();
    let mut d = 1u128;
    while d * d <= n {
        if n % d == 0 {
            small.push(d);
            if d * d != n {
                large.push(n / d);
            }
        }
        d += 1;
    }
    large.reverse();
    small.extend(large);
    small
}

/// Exact Layer-0 decision procedure for `∀ x ∈ ℝ, p(x) >= 0` (or `p(x) > 0` when `strict = true`).
///
/// Necessary and sufficient real algebraic certificate (Sturm + Square-Free Multiplicity):
///   - `deg(p) == 0`: iff `p(0) > 0` (strict) or `p(0) >= 0` (non-strict).
///   - `deg(p) > 0`: requires `deg(p)` even AND `leading_coeff(p) > 0`, AND:
///       * if `strict`: `sturm_total_real_roots(p) == 0`,
///       * if non-strict: every odd-multiplicity square-free factor `f_{2m+1}` satisfies
///         `sturm_total_real_roots(f_{2m+1}) == 0`.
pub fn prove_univariate_nonneg_sturm(p: &UniPoly, strict: bool) -> bool {
    if p.is_zero() {
        return !strict;
    }
    if p.degree() == 0 {
        let c = p.coeff(0);
        return if strict { c.is_pos() } else { !c.is_neg() };
    }
    if p.degree() % 2 != 0 || !p.leading_coeff().is_pos() {
        return false;
    }
    if strict {
        return p.sturm_total_real_roots() == 0;
    }
    for (mult, factor) in p.square_free_decomposition() {
        if mult % 2 == 1 && factor.sturm_total_real_roots() > 0 {
            return false;
        }
    }
    true
}

/// Try proving a single-variable polynomial inequality `P(x) >= 0` / `P(x) > 0` over `ℝ`
/// directly via exact Sturm + square-free decomposition (`WrongAcc == 0`).
pub fn try_prove_univariate_poly_ineq(
    expr_diff: &MathExpr,
    var: &str,
    strict: bool,
) -> Option<(bool, String)> {
    let poly = UniPoly::from_math_expr(expr_diff, var)?;
    if poly.degree() > 16 {
        return None;
    }
    let ok = prove_univariate_nonneg_sturm(&poly, strict);
    let msg = format!(
        "Theory2:SturmSqf(deg={}, strict={}, real_roots={})",
        poly.degree(),
        strict,
        poly.sturm_total_real_roots()
    );
    Some((ok, msg))
}

/// Helper: check if an expression uses at most one variable and return its name.
pub fn single_var_of_expr(expr: &MathExpr) -> Option<String> {
    let mut vs = Vec::new();
    expr.vars(&mut vs);
    if vs.len() == 1 {
        Some(vs.remove(0))
    } else {
        None
    }
}

/// Helper: exact polynomial evaluation over `BTreeMap<String, BigRat>` for verification tests.
pub fn eval_unipoly_at_map(poly: &UniPoly, var: &str, env: &BTreeMap<String, BigRat>) -> Option<BigRat> {
    Some(poly.eval(env.get(var)?))
}
