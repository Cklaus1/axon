//! Mathematical expression & conjecture AST, dual surface parser (Axon `@proof` + Lean 4),
//! polynomial lowering, and fast numeric evaluator.

use axon_proof_kernel::{BigRat, Monomial, Poly};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum VarDomain {
    Nat,
    Int,
    Real,
    NonNegReal,
    PosReal,
    BitVec64,
    UnitInterval, // [0, 1] (probabilities, calibration, attention weights)
    Complex,      // ℂ (lowered losslessly to exact ℝ × ℝ pairs)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MathExpr {
    IntLit(i64),
    RatLit(i64, i64),
    ComplexI,
    Var(String),
    Neg(Box<MathExpr>),
    Add(Box<MathExpr>, Box<MathExpr>),
    Sub(Box<MathExpr>, Box<MathExpr>),
    Mul(Box<MathExpr>, Box<MathExpr>),
    Div(Box<MathExpr>, Box<MathExpr>),
    Mod(Box<MathExpr>, Box<MathExpr>),
    Pow(Box<MathExpr>, u32),
    PowExpr(Box<MathExpr>, Box<MathExpr>),
    Abs(Box<MathExpr>),
    Sqrt(Box<MathExpr>),
    NormSq(Box<MathExpr>),
    Exp(Box<MathExpr>),
    Ln(Box<MathExpr>),
    Sin(Box<MathExpr>),
    Cos(Box<MathExpr>),
    Gcd(Box<MathExpr>, Box<MathExpr>),
    Lcm(Box<MathExpr>, Box<MathExpr>),
    Fact(Box<MathExpr>),
    Choose(Box<MathExpr>, Box<MathExpr>),
    Floor(Box<MathExpr>),
    Ceil(Box<MathExpr>),
    DivisorSum(Box<MathExpr>),
    DivisorCount(Box<MathExpr>),
    PrimeDivisorSum(Box<MathExpr>),
    IsPrime(Box<MathExpr>),
    DigitSum(Box<MathExpr>, Box<MathExpr>),
    RatNum(Box<MathExpr>),
    RatDen(Box<MathExpr>),
    SumRange {
        var: String,
        lo: i64,
        hi: i64,
        body: Box<MathExpr>,
    },
    ProdRange {
        var: String,
        lo: i64,
        hi: i64,
        body: Box<MathExpr>,
    },
    FilterSum {
        var: String,
        lo: i64,
        hi: i64,
        pred: Box<MathPred>,
        body: Box<MathExpr>,
    },
    FilterProd {
        var: String,
        lo: i64,
        hi: i64,
        pred: Box<MathPred>,
        body: Box<MathExpr>,
    },
    Rec2 {
        target_n: i64,
        base_idx: i64,
        init0: Box<MathExpr>,
        init1: Box<MathExpr>,
        step: Box<MathExpr>,
    },
    Rec3 {
        target_n: i64,
        base_idx: i64,
        init0: Box<MathExpr>,
        init1: Box<MathExpr>,
        init2: Box<MathExpr>,
        step: Box<MathExpr>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MathPred {
    True,
    False,
    Eq(MathExpr, MathExpr),
    Ne(MathExpr, MathExpr),
    Le(MathExpr, MathExpr),
    Lt(MathExpr, MathExpr),
    Ge(MathExpr, MathExpr),
    Gt(MathExpr, MathExpr),
    And(Box<MathPred>, Box<MathPred>),
    Or(Box<MathPred>, Box<MathPred>),
    Not(Box<MathPred>),
    Implies(Box<MathPred>, Box<MathPred>),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Conjecture {
    pub name: String,
    pub domain: String,
    pub vars: Vec<(String, VarDomain)>,
    pub hypotheses: Vec<MathPred>,
    pub goal: MathPred,
    pub description: String,
}

impl MathExpr {
    pub fn lit(n: i64) -> Self {
        Self::IntLit(n)
    }
    pub fn var(s: impl Into<String>) -> Self {
        Self::Var(s.into())
    }
    pub fn add(a: Self, b: Self) -> Self {
        Self::Add(Box::new(a), Box::new(b))
    }
    pub fn sub(a: Self, b: Self) -> Self {
        Self::Sub(Box::new(a), Box::new(b))
    }
    pub fn mul(a: Self, b: Self) -> Self {
        Self::Mul(Box::new(a), Box::new(b))
    }
    pub fn div(a: Self, b: Self) -> Self {
        Self::Div(Box::new(a), Box::new(b))
    }
    pub fn pow(a: Self, e: u32) -> Self {
        Self::Pow(Box::new(a), e)
    }
    pub fn neg(a: Self) -> Self {
        Self::Neg(Box::new(a))
    }

    /// Collect all variable names referenced in `self`.
    pub fn vars(&self, out: &mut Vec<String>) {
        match self {
            MathExpr::Var(v) => {
                if !out.contains(v) {
                    out.push(v.clone());
                }
            }
            MathExpr::Neg(a)
            | MathExpr::Abs(a)
            | MathExpr::Sqrt(a)
            | MathExpr::NormSq(a)
            | MathExpr::Exp(a)
            | MathExpr::Ln(a)
            | MathExpr::Sin(a)
            | MathExpr::Cos(a)
            | MathExpr::Fact(a)
            | MathExpr::Floor(a)
            | MathExpr::Ceil(a)
            | MathExpr::DivisorSum(a)
            | MathExpr::DivisorCount(a)
            | MathExpr::PrimeDivisorSum(a)
            | MathExpr::IsPrime(a)
            | MathExpr::RatNum(a)
            | MathExpr::RatDen(a)
            | MathExpr::Pow(a, _) => {
                a.vars(out);
            }
            MathExpr::SumRange { var, body, .. } | MathExpr::ProdRange { var, body, .. } => {
                let mut inner = Vec::new();
                body.vars(&mut inner);
                for v in inner {
                    if v != *var && !out.contains(&v) {
                        out.push(v);
                    }
                }
            }
            MathExpr::FilterSum { var, pred, body, .. }
            | MathExpr::FilterProd { var, pred, body, .. } => {
                let mut inner = Vec::new();
                pred.vars(&mut inner);
                body.vars(&mut inner);
                for v in inner {
                    if v != *var && !out.contains(&v) {
                        out.push(v);
                    }
                }
            }
            MathExpr::Rec2 { init0, init1, step, .. } => {
                init0.vars(out);
                init1.vars(out);
                let mut inner = Vec::new();
                step.vars(&mut inner);
                for v in inner {
                    if !matches!(v.as_str(), "r1" | "r2" | "n") && !out.contains(&v) {
                        out.push(v);
                    }
                }
            }
            MathExpr::Rec3 { init0, init1, init2, step, .. } => {
                init0.vars(out);
                init1.vars(out);
                init2.vars(out);
                let mut inner = Vec::new();
                step.vars(&mut inner);
                for v in inner {
                    if !matches!(v.as_str(), "r1" | "r2" | "r3" | "n") && !out.contains(&v) {
                        out.push(v);
                    }
                }
            }
            MathExpr::Add(a, b)
            | MathExpr::Sub(a, b)
            | MathExpr::Mul(a, b)
            | MathExpr::Div(a, b)
            | MathExpr::Mod(a, b)
            | MathExpr::PowExpr(a, b)
            | MathExpr::Gcd(a, b)
            | MathExpr::Lcm(a, b)
            | MathExpr::Choose(a, b)
            | MathExpr::DigitSum(a, b) => {
                a.vars(out);
                b.vars(out);
            }
            MathExpr::IntLit(_) | MathExpr::RatLit(_, _) | MathExpr::ComplexI => {}
        }
    }

    /// Lower polynomial expression into exact `axon_proof_kernel::Poly` given variable index map.
    pub fn to_poly(&self, var_idx: &BTreeMap<String, u16>) -> Option<Poly> {
        match self {
            MathExpr::IntLit(n) => Some(Poly::from_i64(*n)),
            MathExpr::RatLit(n, d) => BigRat::from_frac(*n, *d).ok().map(Poly::constant),
            MathExpr::Var(v) => var_idx.get(v).map(|&i| Poly::var(i)),
            MathExpr::Neg(a) => a.to_poly(var_idx).map(|p| p.scale(&BigRat::from_i64(-1))),
            MathExpr::Add(a, b) => Some(a.to_poly(var_idx)?.add(&b.to_poly(var_idx)?)),
            MathExpr::Sub(a, b) => Some(a.to_poly(var_idx)?.sub(&b.to_poly(var_idx)?)),
            MathExpr::Mul(a, b) => Some(a.to_poly(var_idx)?.mul(&b.to_poly(var_idx)?)),
            MathExpr::Div(a, b) => {
                let pa = a.to_poly(var_idx)?;
                let pb = b.to_poly(var_idx)?;
                // Constant denominator division is polynomial!
                if pb.terms.len() == 1 {
                    if let Some(c) = pb.terms.get(&Monomial::one()) {
                        let inv = (BigRat::one() / c.clone()).ok()?;
                        return Some(pa.scale(&inv));
                    }
                }
                None
            }
            MathExpr::Pow(a, e) => {
                let base = a.to_poly(var_idx)?;
                let mut acc = Poly::from_i64(1);
                for _ in 0..*e {
                    acc = acc.mul(&base);
                }
                Some(acc)
            }
            MathExpr::SumRange { var, lo, hi, body } => {
                if *hi < *lo || (hi - lo) > 128 {
                    return None;
                }
                let mut acc = Poly::from_i64(0);
                for k in *lo..=*hi {
                    let inst = body.substitute(var, &MathExpr::IntLit(k));
                    acc = acc.add(&inst.to_poly(var_idx)?);
                }
                Some(acc)
            }
            MathExpr::ProdRange { var, lo, hi, body } => {
                if *hi < *lo || (hi - lo) > 32 {
                    return None;
                }
                let mut acc = Poly::from_i64(1);
                for k in *lo..=*hi {
                    let inst = body.substitute(var, &MathExpr::IntLit(k));
                    acc = acc.mul(&inst.to_poly(var_idx)?);
                }
                Some(acc)
            }
            MathExpr::Gcd(_, _)
            | MathExpr::Lcm(_, _)
            | MathExpr::Fact(_)
            | MathExpr::Choose(_, _)
            | MathExpr::Floor(_)
            | MathExpr::RatNum(_)
            | MathExpr::RatDen(_)
            | MathExpr::FilterSum { .. }
            | MathExpr::FilterProd { .. } => {
                let empty = BTreeMap::new();
                self.eval_exact(&empty).map(Poly::constant)
            }
            MathExpr::Mod(_, _)
            | MathExpr::PowExpr(_, _)
            | MathExpr::Abs(_)
            | MathExpr::Sqrt(_)
            | MathExpr::Exp(_)
            | MathExpr::Ln(_)
            | MathExpr::Sin(_)
            | MathExpr::Cos(_)
            | MathExpr::ComplexI
            | MathExpr::NormSq(_)
            | MathExpr::Ceil(_)
            | MathExpr::DivisorSum(_)
            | MathExpr::DivisorCount(_)
            | MathExpr::PrimeDivisorSum(_)
            | MathExpr::IsPrime(_)
            | MathExpr::DigitSum(_, _)
            | MathExpr::Rec2 { .. }
            | MathExpr::Rec3 { .. } => None,
        }
    }

    /// Lower rational function expression into exact polynomial fraction `(num, den)` (`T12: FieldSimp`).
    pub fn to_rat_poly(&self, var_idx: &BTreeMap<String, u16>) -> Option<(Poly, Poly)> {
        if let Some(p) = self.to_poly(var_idx) {
            return Some((p, Poly::from_i64(1)));
        }
        match self {
            MathExpr::Neg(a) => {
                let (n, d) = a.to_rat_poly(var_idx)?;
                Some((n.scale(&BigRat::from_i64(-1)), d))
            }
            MathExpr::Add(a, b) => {
                let (n1, d1) = a.to_rat_poly(var_idx)?;
                let (n2, d2) = b.to_rat_poly(var_idx)?;
                Some((n1.mul(&d2).add(&n2.mul(&d1)), d1.mul(&d2)))
            }
            MathExpr::Sub(a, b) => {
                let (n1, d1) = a.to_rat_poly(var_idx)?;
                let (n2, d2) = b.to_rat_poly(var_idx)?;
                Some((n1.mul(&d2).sub(&n2.mul(&d1)), d1.mul(&d2)))
            }
            MathExpr::Mul(a, b) => {
                let (n1, d1) = a.to_rat_poly(var_idx)?;
                let (n2, d2) = b.to_rat_poly(var_idx)?;
                Some((n1.mul(&n2), d1.mul(&d2)))
            }
            MathExpr::Div(a, b) => {
                let (n1, d1) = a.to_rat_poly(var_idx)?;
                let (n2, d2) = b.to_rat_poly(var_idx)?;
                if n2.is_zero() {
                    return None;
                }
                Some((n1.mul(&d2), d1.mul(&n2)))
            }
            MathExpr::Pow(a, e) => {
                let (n, d) = a.to_rat_poly(var_idx)?;
                let mut an = Poly::from_i64(1);
                let mut ad = Poly::from_i64(1);
                for _ in 0..*e {
                    an = an.mul(&n);
                    ad = ad.mul(&d);
                }
                Some((an, ad))
            }
            MathExpr::PowExpr(a, exp) => {
                let empty = BTreeMap::new();
                let ev = exp.eval_exact(&empty)?;
                if ev.den().to_u64() != Some(1) {
                    return None;
                }
                let k = ev.num().to_i64()?;
                if !(-12..=12).contains(&k) {
                    return None;
                }
                let (n, d) = a.to_rat_poly(var_idx)?;
                let abs_k = k.unsigned_abs() as usize;
                let mut an = Poly::from_i64(1);
                let mut ad = Poly::from_i64(1);
                for _ in 0..abs_k {
                    an = an.mul(&n);
                    ad = ad.mul(&d);
                }
                if k >= 0 {
                    Some((an, ad))
                } else {
                    if an.is_zero() {
                        return None;
                    }
                    Some((ad, an))
                }
            }
            _ => None,
        }
    }

    /// Fast floating-point evaluation for `O1` falsifier.
    pub fn eval_f64(&self, env: &BTreeMap<String, f64>) -> Option<f64> {
        let v = match self {
            MathExpr::IntLit(n) => *n as f64,
            MathExpr::RatLit(n, d) => {
                if *d == 0 {
                    return None;
                }
                (*n as f64) / (*d as f64)
            }
            MathExpr::Var(name) => *env.get(name)?,
            MathExpr::Neg(a) => -a.eval_f64(env)?,
            MathExpr::Add(a, b) => a.eval_f64(env)? + b.eval_f64(env)?,
            MathExpr::Sub(a, b) => a.eval_f64(env)? - b.eval_f64(env)?,
            MathExpr::Mul(a, b) => a.eval_f64(env)? * b.eval_f64(env)?,
            MathExpr::Div(a, b) => {
                let d = b.eval_f64(env)?;
                if d.abs() < 1e-15 {
                    return None;
                }
                a.eval_f64(env)? / d
            }
            MathExpr::Mod(a, b) => {
                let lhs = a.eval_f64(env)?;
                let d = b.eval_f64(env)?;
                if d.abs() < 1e-15 || lhs.abs() > 1e14 {
                    return None;
                }
                lhs.rem_euclid(d.abs())
            }
            MathExpr::Pow(a, e) => a.eval_f64(env)?.powi(*e as i32),
            MathExpr::PowExpr(a, b) => a.eval_f64(env)?.powf(b.eval_f64(env)?),
            MathExpr::Gcd(a, b) => {
                let x = a.eval_f64(env)?.round() as i64;
                let y = b.eval_f64(env)?.round() as i64;
                gcd_i128(x as i128, y as i128) as f64
            }
            MathExpr::Lcm(a, b) => {
                let x = a.eval_f64(env)?.round() as i64;
                let y = b.eval_f64(env)?.round() as i64;
                lcm_i128(x as i128, y as i128)? as f64
            }
            MathExpr::Fact(a) => {
                let n = a.eval_f64(env)?.round() as i64;
                fact_i128(n)? as f64
            }
            MathExpr::Choose(a, b) => {
                let n = a.eval_f64(env)?.round() as i64;
                let k = b.eval_f64(env)?.round() as i64;
                choose_i128(n, k)? as f64
            }
            MathExpr::Floor(a) => a.eval_f64(env)?.floor(),
            MathExpr::Ceil(a) => a.eval_f64(env)?.ceil(),
            MathExpr::DivisorSum(a) => {
                let n = a.eval_f64(env)?.round() as i64;
                divisor_sum_i64(n)? as f64
            }
            MathExpr::DivisorCount(a) => {
                let n = a.eval_f64(env)?.round() as i64;
                divisor_count_i64(n)? as f64
            }
            MathExpr::PrimeDivisorSum(a) => {
                let n = a.eval_f64(env)?.round() as i64;
                prime_divisor_sum_i64(n)? as f64
            }
            MathExpr::IsPrime(a) => {
                let x = a.eval_f64(env)?;
                if (x - x.round()).abs() > 1e-9 || x < 0.0 || x > 1e15 {
                    return None;
                }
                if crate::theory_func_ind::is_prime_u64(x.round() as u64) { 1.0 } else { 0.0 }
            }
            MathExpr::DigitSum(b, a) => {
                let bv = b.eval_f64(env)?.round() as i64;
                let nv = a.eval_f64(env)?.round() as i64;
                digit_sum_i64(bv, nv)? as f64
            }
            MathExpr::NormSq(a) => {
                let x = a.eval_f64(env)?;
                x * x
            }
            MathExpr::ComplexI => return None,
            MathExpr::Rec2 { .. } | MathExpr::Rec3 { .. } => {
                let mut qenv = BTreeMap::new();
                for (k, &v) in env {
                    if v.is_finite() {
                        qenv.insert(k.clone(), BigRat::from_frac((v * 1000.0).round() as i64, 1000).ok()?);
                    }
                }
                let r = self.eval_exact(&qenv)?;
                (r.num().to_i64()? as f64) / (r.den().to_u64()? as f64)
            }
            MathExpr::RatNum(a) => {
                let mut qenv = BTreeMap::new();
                for (k, &v) in env {
                    if v.is_finite() {
                        qenv.insert(k.clone(), BigRat::from_frac((v * 1000.0).round() as i64, 1000).ok()?);
                    }
                }
                a.eval_exact(&qenv)?.num().to_i64()? as f64
            }
            MathExpr::RatDen(a) => {
                let mut qenv = BTreeMap::new();
                for (k, &v) in env {
                    if v.is_finite() {
                        qenv.insert(k.clone(), BigRat::from_frac((v * 1000.0).round() as i64, 1000).ok()?);
                    }
                }
                a.eval_exact(&qenv)?.den().to_u64()? as f64
            }
            MathExpr::ProdRange { var, lo, hi, body } => {
                if *hi < *lo || (hi - lo) > 2048 {
                    return None;
                }
                let mut sub = env.clone();
                let mut acc = 1.0f64;
                for k in *lo..=*hi {
                    sub.insert(var.clone(), k as f64);
                    acc *= body.eval_f64(&sub)?;
                }
                acc
            }
            MathExpr::Abs(a) => a.eval_f64(env)?.abs(),
            MathExpr::Sqrt(a) => {
                let x = a.eval_f64(env)?;
                if x < -1e-12 {
                    return None;
                }
                x.max(0.0).sqrt()
            }
            MathExpr::Exp(a) => a.eval_f64(env)?.exp(),
            MathExpr::Ln(a) => {
                let x = a.eval_f64(env)?;
                if x <= 0.0 {
                    return None;
                }
                x.ln()
            }
            MathExpr::Sin(a) => a.eval_f64(env)?.sin(),
            MathExpr::Cos(a) => a.eval_f64(env)?.cos(),
            MathExpr::SumRange { var, lo, hi, body } => {
                if *hi < *lo || (hi - lo) > 2048 {
                    return None;
                }
                let mut sub = env.clone();
                let mut acc = 0.0f64;
                for k in *lo..=*hi {
                    sub.insert(var.clone(), k as f64);
                    acc += body.eval_f64(&sub)?;
                }
                acc
            }
            MathExpr::FilterSum { var, lo, hi, pred, body } => {
                if *hi < *lo || (hi - lo) > 8192 {
                    return None;
                }
                let mut sub = env.clone();
                let mut acc = 0.0f64;
                for k in *lo..=*hi {
                    sub.insert(var.clone(), k as f64);
                    if pred.margin_f64(&sub)? >= -1e-9 {
                        acc += body.eval_f64(&sub)?;
                    }
                }
                acc
            }
            MathExpr::FilterProd { var, lo, hi, pred, body } => {
                if *hi < *lo || (hi - lo) > 8192 {
                    return None;
                }
                let mut sub = env.clone();
                let mut acc = 1.0f64;
                for k in *lo..=*hi {
                    sub.insert(var.clone(), k as f64);
                    if pred.margin_f64(&sub)? >= -1e-9 {
                        acc *= body.eval_f64(&sub)?;
                    }
                }
                acc
            }
        };
        if v.is_finite() { Some(v) } else { None }
    }

    /// Exact `BigRat` evaluation (for `norm_num` and confirmed exact counterexamples).
    pub fn eval_exact(&self, env: &BTreeMap<String, BigRat>) -> Option<BigRat> {
        match self {
            MathExpr::IntLit(n) => Some(BigRat::from_i64(*n)),
            MathExpr::RatLit(n, d) => BigRat::from_frac(*n, *d).ok(),
            MathExpr::Var(name) => env.get(name).cloned(),
            MathExpr::Neg(a) => Some(-a.eval_exact(env)?),
            MathExpr::Add(a, b) => Some(a.eval_exact(env)? + b.eval_exact(env)?),
            MathExpr::Sub(a, b) => Some(a.eval_exact(env)? - b.eval_exact(env)?),
            MathExpr::Mul(a, b) => Some(a.eval_exact(env)? * b.eval_exact(env)?),
            MathExpr::Div(a, b) => (a.eval_exact(env)? / b.eval_exact(env)?).ok(),
            MathExpr::Pow(a, e) => {
                let base = a.eval_exact(env)?;
                let mut acc = BigRat::one();
                for _ in 0..*e {
                    acc = acc * base.clone();
                }
                Some(acc)
            }
            MathExpr::Abs(a) => {
                let x = a.eval_exact(env)?;
                Some(if x.is_neg() { -x } else { x })
            }
            MathExpr::Mod(a, b) => {
                let vb = b.eval_exact(env)?;
                if vb.den().to_u64() != Some(1) {
                    return None;
                }
                let sb = vb.num().to_i64()? as i128;
                if sb == 0 {
                    return None;
                }
                let m = sb.abs();
                // Fast exact modular evaluation (handles 5 ^ 999999 % 7 in <1 us!)
                if let Some(rem) = a.eval_exact_mod(env, m) {
                    return Some(BigRat::from_i64(rem as i64));
                }
                let va = a.eval_exact(env)?;
                if va.den().to_u64() != Some(1) {
                    return None;
                }
                let sa = va.num().to_i64()? as i128;
                Some(BigRat::from_i64(sa.rem_euclid(m) as i64))
            }
            MathExpr::PowExpr(a, b) => {
                let vb = b.eval_exact(env)?;
                let q = vb.den().to_u64()?;
                let p = vb.num().to_i64()?;
                if q == 1 {
                    if !(0..=256).contains(&p) {
                        return None;
                    }
                    let mut base = a.eval_exact(env)?;
                    let mut acc = BigRat::one();
                    let mut exp = p as u64;
                    while exp > 0 {
                        if (exp & 1) == 1 {
                            acc = acc * base.clone();
                        }
                        exp >>= 1;
                        if exp > 0 {
                            base = base.clone() * base;
                        }
                    }
                    Some(acc)
                } else if (2..=8).contains(&q) && (0..=32).contains(&p) {
                    let base = a.eval_exact(env)?;
                    if base.is_neg() {
                        return None;
                    }
                    let mut root = crate::oracle_number::iroot_exact_bigrat(&base, q as u32)?;
                    let mut acc = BigRat::one();
                    let mut exp = p as u64;
                    while exp > 0 {
                        if (exp & 1) == 1 {
                            acc = acc * root.clone();
                        }
                        exp >>= 1;
                        if exp > 0 {
                            root = root.clone() * root;
                        }
                    }
                    Some(acc)
                } else {
                    None
                }
            }
            MathExpr::Gcd(a, b) => {
                let va = a.eval_exact(env)?;
                let vb = b.eval_exact(env)?;
                if va.den().to_u64() != Some(1) || vb.den().to_u64() != Some(1) {
                    return None;
                }
                let g = gcd_i128(va.num().to_i64()? as i128, vb.num().to_i64()? as i128);
                Some(BigRat::from_i64(g as i64))
            }
            MathExpr::Lcm(a, b) => {
                let va = a.eval_exact(env)?;
                let vb = b.eval_exact(env)?;
                if va.den().to_u64() != Some(1) || vb.den().to_u64() != Some(1) {
                    return None;
                }
                let l = lcm_i128(va.num().to_i64()? as i128, vb.num().to_i64()? as i128)?;
                i64::try_from(l).ok().map(BigRat::from_i64)
            }
            MathExpr::Fact(a) => {
                let va = a.eval_exact(env)?;
                if va.den().to_u64() != Some(1) {
                    return None;
                }
                let f = fact_i128(va.num().to_i64()?)?;
                i64::try_from(f).ok().map(BigRat::from_i64)
            }
            MathExpr::Choose(a, b) => {
                let va = a.eval_exact(env)?;
                let vb = b.eval_exact(env)?;
                if va.den().to_u64() != Some(1) || vb.den().to_u64() != Some(1) {
                    return None;
                }
                let c = choose_i128(va.num().to_i64()?, vb.num().to_i64()?)?;
                i64::try_from(c).ok().map(BigRat::from_i64)
            }
            MathExpr::Floor(a) => {
                if let MathExpr::Sqrt(inner) = a.as_ref() {
                    let va = inner.eval_exact(env)?;
                    return exact_floor_sqrt_rat(&va).map(BigRat::from_i64);
                }
                let va = a.eval_exact(env)?;
                let num = va.num().to_i64()? as i128;
                let den = va.den().to_u64()? as i128;
                if den == 0 {
                    return None;
                }
                Some(BigRat::from_i64(num.div_euclid(den) as i64))
            }
            MathExpr::Ceil(a) => {
                if let MathExpr::Sqrt(inner) = a.as_ref() {
                    let va = inner.eval_exact(env)?;
                    return exact_ceil_sqrt_rat(&va).map(BigRat::from_i64);
                }
                let va = a.eval_exact(env)?;
                let num = va.num().to_i64()? as i128;
                let den = va.den().to_u64()? as i128;
                if den == 0 {
                    return None;
                }
                Some(BigRat::from_i64((num + den - 1).div_euclid(den) as i64))
            }
            MathExpr::DivisorSum(a) => {
                let va = a.eval_exact(env)?;
                if va.den().to_u64() != Some(1) {
                    return None;
                }
                divisor_sum_i64(va.num().to_i64()?).map(BigRat::from_i64)
            }
            MathExpr::DivisorCount(a) => {
                let va = a.eval_exact(env)?;
                if va.den().to_u64() != Some(1) {
                    return None;
                }
                divisor_count_i64(va.num().to_i64()?).map(BigRat::from_i64)
            }
            MathExpr::PrimeDivisorSum(a) => {
                let va = a.eval_exact(env)?;
                if va.den().to_u64() != Some(1) {
                    return None;
                }
                prime_divisor_sum_i64(va.num().to_i64()?).map(BigRat::from_i64)
            }
            MathExpr::IsPrime(a) => {
                let va = a.eval_exact(env)?;
                if va.den().to_u64() != Some(1) {
                    return None;
                }
                let n = va.num().to_i64()?;
                if n < 0 {
                    return Some(BigRat::zero());
                }
                Some(BigRat::from_i64(if crate::theory_func_ind::is_prime_u64(n as u64) { 1 } else { 0 }))
            }
            MathExpr::DigitSum(b, a) => {
                let vb = b.eval_exact(env)?;
                let va = a.eval_exact(env)?;
                if vb.den().to_u64() != Some(1) || va.den().to_u64() != Some(1) {
                    return None;
                }
                digit_sum_i64(vb.num().to_i64()?, va.num().to_i64()?).map(BigRat::from_i64)
            }
            MathExpr::NormSq(a) => {
                let va = a.eval_exact(env)?;
                Some(va.clone() * va)
            }
            MathExpr::Sqrt(a) => {
                let va = a.eval_exact(env)?;
                if va.is_neg() {
                    return None;
                }
                crate::oracle_number::iroot_exact_bigrat(&va, 2)
            }
            MathExpr::Rec2 { target_n, base_idx, init0, init1, step } => {
                if *target_n < *base_idx || (*target_n - *base_idx) > 4096 {
                    return None;
                }
                let mut r2 = init0.eval_exact(env)?;
                if *target_n == *base_idx {
                    return Some(r2);
                }
                let mut r1 = init1.eval_exact(env)?;
                if *target_n == *base_idx + 1 {
                    return Some(r1);
                }
                let mut sub = env.clone();
                for k in (*base_idx + 2)..=*target_n {
                    sub.insert("r1".into(), r1.clone());
                    sub.insert("r2".into(), r2.clone());
                    sub.insert("n".into(), BigRat::from_i64(k));
                    let nxt = step.eval_exact(&sub)?;
                    if nxt.num().to_string().len() > 160 || nxt.den().to_string().len() > 160 {
                        return None;
                    }
                    r2 = r1;
                    r1 = nxt;
                }
                Some(r1)
            }
            MathExpr::Rec3 { target_n, base_idx, init0, init1, init2, step } => {
                if *target_n < *base_idx || (*target_n - *base_idx) > 4096 {
                    return None;
                }
                let mut r3 = init0.eval_exact(env)?;
                if *target_n == *base_idx {
                    return Some(r3);
                }
                let mut r2 = init1.eval_exact(env)?;
                if *target_n == *base_idx + 1 {
                    return Some(r2);
                }
                let mut r1 = init2.eval_exact(env)?;
                if *target_n == *base_idx + 2 {
                    return Some(r1);
                }
                let mut sub = env.clone();
                for k in (*base_idx + 3)..=*target_n {
                    sub.insert("r1".into(), r1.clone());
                    sub.insert("r2".into(), r2.clone());
                    sub.insert("r3".into(), r3.clone());
                    sub.insert("n".into(), BigRat::from_i64(k));
                    let nxt = step.eval_exact(&sub)?;
                    if nxt.num().to_string().len() > 160 || nxt.den().to_string().len() > 160 {
                        return None;
                    }
                    r3 = r2;
                    r2 = r1;
                    r1 = nxt;
                }
                Some(r1)
            }
            MathExpr::ComplexI => None,
            MathExpr::RatNum(a) => {
                let va = a.eval_exact(env)?;
                Some(BigRat::from_i64(va.num().to_i64()?))
            }
            MathExpr::RatDen(a) => {
                let va = a.eval_exact(env)?;
                Some(BigRat::from_i64(i64::try_from(va.den().to_u64()?).ok()?))
            }
            MathExpr::ProdRange { var, lo, hi, body } => {
                if *hi < *lo || (hi - lo) > 2048 {
                    return None;
                }
                let mut sub = env.clone();
                let mut acc = BigRat::one();
                for k in *lo..=*hi {
                    sub.insert(var.clone(), BigRat::from_i64(k));
                    acc = acc * body.eval_exact(&sub)?;
                }
                Some(acc)
            }
            MathExpr::SumRange { var, lo, hi, body } => {
                if *hi < *lo || (hi - lo) > 2048 {
                    return None;
                }
                let mut sub = env.clone();
                let mut acc = BigRat::zero();
                for k in *lo..=*hi {
                    sub.insert(var.clone(), BigRat::from_i64(k));
                    acc = acc + body.eval_exact(&sub)?;
                }
                Some(acc)
            }
            MathExpr::FilterSum { var, lo, hi, pred, body } => {
                if *hi < *lo || (hi - lo) > 8192 {
                    return None;
                }
                let mut sub = env.clone();
                let mut acc = BigRat::zero();
                for k in *lo..=*hi {
                    sub.insert(var.clone(), BigRat::from_i64(k));
                    if pred.eval_exact(&sub)? {
                        acc = acc + body.eval_exact(&sub)?;
                    }
                }
                Some(acc)
            }
            MathExpr::FilterProd { var, lo, hi, pred, body } => {
                if *hi < *lo || (hi - lo) > 8192 {
                    return None;
                }
                let mut sub = env.clone();
                let mut acc = BigRat::one();
                for k in *lo..=*hi {
                    sub.insert(var.clone(), BigRat::from_i64(k));
                    if pred.eval_exact(&sub)? {
                        acc = acc * body.eval_exact(&sub)?;
                    }
                }
                Some(acc)
            }
            MathExpr::Exp(_)
            | MathExpr::Ln(_)
            | MathExpr::Sin(_)
            | MathExpr::Cos(_) => None,
        }
    }

    pub fn substitute(&self, var: &str, repl: &MathExpr) -> MathExpr {
        match self {
            MathExpr::Var(v) if v == var => repl.clone(),
            MathExpr::Var(_) | MathExpr::IntLit(_) | MathExpr::RatLit(_, _) | MathExpr::ComplexI => {
                self.clone()
            }
            MathExpr::Neg(a) => MathExpr::Neg(Box::new(a.substitute(var, repl))),
            MathExpr::Add(a, b) => MathExpr::add(a.substitute(var, repl), b.substitute(var, repl)),
            MathExpr::Sub(a, b) => MathExpr::sub(a.substitute(var, repl), b.substitute(var, repl)),
            MathExpr::Mul(a, b) => MathExpr::mul(a.substitute(var, repl), b.substitute(var, repl)),
            MathExpr::Div(a, b) => MathExpr::div(a.substitute(var, repl), b.substitute(var, repl)),
            MathExpr::Mod(a, b) => {
                MathExpr::Mod(Box::new(a.substitute(var, repl)), Box::new(b.substitute(var, repl)))
            }
            MathExpr::Pow(a, e) => MathExpr::pow(a.substitute(var, repl), *e),
            MathExpr::PowExpr(a, b) => MathExpr::PowExpr(
                Box::new(a.substitute(var, repl)),
                Box::new(b.substitute(var, repl)),
            ),
            MathExpr::Gcd(a, b) => MathExpr::Gcd(
                Box::new(a.substitute(var, repl)),
                Box::new(b.substitute(var, repl)),
            ),
            MathExpr::Lcm(a, b) => MathExpr::Lcm(
                Box::new(a.substitute(var, repl)),
                Box::new(b.substitute(var, repl)),
            ),
            MathExpr::Fact(a) => MathExpr::Fact(Box::new(a.substitute(var, repl))),
            MathExpr::Choose(a, b) => MathExpr::Choose(
                Box::new(a.substitute(var, repl)),
                Box::new(b.substitute(var, repl)),
            ),
            MathExpr::Floor(a) => MathExpr::Floor(Box::new(a.substitute(var, repl))),
            MathExpr::Ceil(a) => MathExpr::Ceil(Box::new(a.substitute(var, repl))),
            MathExpr::DivisorSum(a) => MathExpr::DivisorSum(Box::new(a.substitute(var, repl))),
            MathExpr::DivisorCount(a) => MathExpr::DivisorCount(Box::new(a.substitute(var, repl))),
            MathExpr::PrimeDivisorSum(a) => MathExpr::PrimeDivisorSum(Box::new(a.substitute(var, repl))),
            MathExpr::IsPrime(a) => MathExpr::IsPrime(Box::new(a.substitute(var, repl))),
            MathExpr::DigitSum(b, a) => MathExpr::DigitSum(
                Box::new(b.substitute(var, repl)),
                Box::new(a.substitute(var, repl)),
            ),
            MathExpr::NormSq(a) => MathExpr::NormSq(Box::new(a.substitute(var, repl))),
            MathExpr::Rec2 { target_n, base_idx, init0, init1, step } => MathExpr::Rec2 {
                target_n: *target_n,
                base_idx: *base_idx,
                init0: Box::new(init0.substitute(var, repl)),
                init1: Box::new(init1.substitute(var, repl)),
                step: if matches!(var, "r1" | "r2" | "n") {
                    step.clone()
                } else {
                    Box::new(step.substitute(var, repl))
                },
            },
            MathExpr::Rec3 { target_n, base_idx, init0, init1, init2, step } => MathExpr::Rec3 {
                target_n: *target_n,
                base_idx: *base_idx,
                init0: Box::new(init0.substitute(var, repl)),
                init1: Box::new(init1.substitute(var, repl)),
                init2: Box::new(init2.substitute(var, repl)),
                step: if matches!(var, "r1" | "r2" | "r3" | "n") {
                    step.clone()
                } else {
                    Box::new(step.substitute(var, repl))
                },
            },
            MathExpr::RatNum(a) => MathExpr::RatNum(Box::new(a.substitute(var, repl))),
            MathExpr::RatDen(a) => MathExpr::RatDen(Box::new(a.substitute(var, repl))),
            MathExpr::ProdRange { var: bvar, lo, hi, body } => {
                if bvar == var {
                    self.clone()
                } else {
                    MathExpr::ProdRange {
                        var: bvar.clone(),
                        lo: *lo,
                        hi: *hi,
                        body: Box::new(body.substitute(var, repl)),
                    }
                }
            }
            MathExpr::Abs(a) => MathExpr::Abs(Box::new(a.substitute(var, repl))),
            MathExpr::Sqrt(a) => MathExpr::Sqrt(Box::new(a.substitute(var, repl))),
            MathExpr::Exp(a) => MathExpr::Exp(Box::new(a.substitute(var, repl))),
            MathExpr::Ln(a) => MathExpr::Ln(Box::new(a.substitute(var, repl))),
            MathExpr::Sin(a) => MathExpr::Sin(Box::new(a.substitute(var, repl))),
            MathExpr::Cos(a) => MathExpr::Cos(Box::new(a.substitute(var, repl))),
            MathExpr::SumRange { var: bvar, lo, hi, body } => {
                if bvar == var {
                    self.clone()
                } else {
                    MathExpr::SumRange {
                        var: bvar.clone(),
                        lo: *lo,
                        hi: *hi,
                        body: Box::new(body.substitute(var, repl)),
                    }
                }
            }
            MathExpr::FilterSum { var: bvar, lo, hi, pred, body } => {
                if bvar == var {
                    self.clone()
                } else {
                    MathExpr::FilterSum {
                        var: bvar.clone(),
                        lo: *lo,
                        hi: *hi,
                        pred: Box::new(pred.substitute(var, repl)),
                        body: Box::new(body.substitute(var, repl)),
                    }
                }
            }
            MathExpr::FilterProd { var: bvar, lo, hi, pred, body } => {
                if bvar == var {
                    self.clone()
                } else {
                    MathExpr::FilterProd {
                        var: bvar.clone(),
                        lo: *lo,
                        hi: *hi,
                        pred: Box::new(pred.substitute(var, repl)),
                        body: Box::new(body.substitute(var, repl)),
                    }
                }
            }
        }
    }

    /// Fast exact integer evaluation modulo `m > 0` (handles `5 ^ 999999 % 7` in O(log exp)!).
    pub fn eval_exact_mod(&self, env: &BTreeMap<String, BigRat>, m: i128) -> Option<i128> {
        if m <= 0 {
            return None;
        }
        let r = match self {
            MathExpr::IntLit(n) => (*n as i128).rem_euclid(m),
            MathExpr::Var(v) => {
                let br = env.get(v)?;
                if br.den().to_u64() != Some(1) {
                    return None;
                }
                (br.num().to_i64()? as i128).rem_euclid(m)
            }
            MathExpr::Neg(a) => (-a.eval_exact_mod(env, m)?).rem_euclid(m),
            MathExpr::Add(a, b) => (a.eval_exact_mod(env, m)? + b.eval_exact_mod(env, m)?).rem_euclid(m),
            MathExpr::Sub(a, b) => (a.eval_exact_mod(env, m)? - b.eval_exact_mod(env, m)?).rem_euclid(m),
            MathExpr::Mul(a, b) => (a.eval_exact_mod(env, m)? * b.eval_exact_mod(env, m)?).rem_euclid(m),
            MathExpr::Pow(a, e) => pow_mod_i128(a.eval_exact_mod(env, m)?, *e as u64, m),
            MathExpr::PowExpr(a, b) => {
                let vb = b.eval_exact(env)?;
                if vb.den().to_u64() != Some(1) {
                    return None;
                }
                let e = vb.num().to_i64()?;
                if e < 0 {
                    return None;
                }
                pow_mod_i128(a.eval_exact_mod(env, m)?, e as u64, m)
            }
            MathExpr::SumRange { var, lo, hi, body } => {
                if *hi < *lo || (hi - lo) > 2048 {
                    return None;
                }
                let mut sub = env.clone();
                let mut acc = 0i128;
                for k in *lo..=*hi {
                    sub.insert(var.clone(), BigRat::from_i64(k));
                    acc = (acc + body.eval_exact_mod(&sub, m)?).rem_euclid(m);
                }
                acc
            }
            MathExpr::FilterSum { var, lo, hi, pred, body } => {
                if *hi < *lo || (hi - lo) > 8192 {
                    return None;
                }
                let mut sub = env.clone();
                let mut acc = 0i128;
                for k in *lo..=*hi {
                    sub.insert(var.clone(), BigRat::from_i64(k));
                    if pred.eval_exact(&sub)? {
                        acc = (acc + body.eval_exact_mod(&sub, m)?).rem_euclid(m);
                    }
                }
                acc
            }
            MathExpr::FilterProd { var, lo, hi, pred, body } => {
                if *hi < *lo || (hi - lo) > 8192 {
                    return None;
                }
                let mut sub = env.clone();
                let mut acc = 1i128 % m;
                for k in *lo..=*hi {
                    sub.insert(var.clone(), BigRat::from_i64(k));
                    if pred.eval_exact(&sub)? {
                        acc = (acc * body.eval_exact_mod(&sub, m)?).rem_euclid(m);
                    }
                }
                acc
            }
            MathExpr::ProdRange { var, lo, hi, body } => {
                if *hi < *lo || (hi - lo) > 2048 {
                    return None;
                }
                let mut sub = env.clone();
                let mut acc = 1i128 % m;
                for k in *lo..=*hi {
                    sub.insert(var.clone(), BigRat::from_i64(k));
                    acc = (acc * body.eval_exact_mod(&sub, m)?).rem_euclid(m);
                }
                acc
            }
            MathExpr::Rec2 { target_n, base_idx, init0, init1, step } => {
                if *target_n < *base_idx || (*target_n - *base_idx) > 4096 {
                    return None;
                }
                let mut r2 = init0.eval_exact_mod(env, m)?;
                if *target_n == *base_idx {
                    return Some(r2);
                }
                let mut r1 = init1.eval_exact_mod(env, m)?;
                if *target_n == *base_idx + 1 {
                    return Some(r1);
                }
                let mut sub = env.clone();
                for k in (*base_idx + 2)..=*target_n {
                    sub.insert("r1".into(), BigRat::from_i64(r1 as i64));
                    sub.insert("r2".into(), BigRat::from_i64(r2 as i64));
                    sub.insert("n".into(), BigRat::from_i64(k));
                    let nxt = step.eval_exact_mod(&sub, m)?;
                    r2 = r1;
                    r1 = nxt;
                }
                r1
            }
            MathExpr::Rec3 { target_n, base_idx, init0, init1, init2, step } => {
                if *target_n < *base_idx || (*target_n - *base_idx) > 4096 {
                    return None;
                }
                let mut r3 = init0.eval_exact_mod(env, m)?;
                if *target_n == *base_idx {
                    return Some(r3);
                }
                let mut r2 = init1.eval_exact_mod(env, m)?;
                if *target_n == *base_idx + 1 {
                    return Some(r2);
                }
                let mut r1 = init2.eval_exact_mod(env, m)?;
                if *target_n == *base_idx + 2 {
                    return Some(r1);
                }
                let mut sub = env.clone();
                for k in (*base_idx + 3)..=*target_n {
                    sub.insert("r1".into(), BigRat::from_i64(r1 as i64));
                    sub.insert("r2".into(), BigRat::from_i64(r2 as i64));
                    sub.insert("r3".into(), BigRat::from_i64(r3 as i64));
                    sub.insert("n".into(), BigRat::from_i64(k));
                    let nxt = step.eval_exact_mod(&sub, m)?;
                    r3 = r2;
                    r2 = r1;
                    r1 = nxt;
                }
                r1
            }
            MathExpr::Fact(_)
            | MathExpr::Gcd(_, _)
            | MathExpr::Lcm(_, _)
            | MathExpr::Choose(_, _)
            | MathExpr::DivisorSum(_)
            | MathExpr::DivisorCount(_)
            | MathExpr::PrimeDivisorSum(_)
            | MathExpr::IsPrime(_)
            | MathExpr::DigitSum(_, _) => {
                let v = self.eval_exact(env)?;
                if v.den().to_u64() != Some(1) {
                    return None;
                }
                (v.num().to_i64()? as i128).rem_euclid(m)
            }
            _ => return None,
        };
        Some(r)
    }

    pub fn find_first_abs(&self) -> Option<MathExpr> {
        match self {
            MathExpr::Abs(inner) => inner.find_first_abs().or_else(|| Some((**inner).clone())),
            MathExpr::Neg(a)
            | MathExpr::Sqrt(a)
            | MathExpr::Exp(a)
            | MathExpr::Ln(a)
            | MathExpr::Sin(a)
            | MathExpr::Cos(a)
            | MathExpr::Fact(a)
            | MathExpr::Floor(a)
            | MathExpr::Ceil(a)
            | MathExpr::DivisorSum(a)
            | MathExpr::DivisorCount(a)
            | MathExpr::PrimeDivisorSum(a)
            | MathExpr::IsPrime(a)
            | MathExpr::NormSq(a)
            | MathExpr::RatNum(a)
            | MathExpr::RatDen(a)
            | MathExpr::Pow(a, _) => a.find_first_abs(),
            MathExpr::Add(a, b)
            | MathExpr::Sub(a, b)
            | MathExpr::Mul(a, b)
            | MathExpr::Div(a, b)
            | MathExpr::Mod(a, b)
            | MathExpr::PowExpr(a, b)
            | MathExpr::Gcd(a, b)
            | MathExpr::Lcm(a, b)
            | MathExpr::Choose(a, b)
            | MathExpr::DigitSum(a, b) => a.find_first_abs().or_else(|| b.find_first_abs()),
            MathExpr::SumRange { body, .. } | MathExpr::ProdRange { body, .. } => body.find_first_abs(),
            MathExpr::FilterSum { pred, body, .. }
            | MathExpr::FilterProd { pred, body, .. } => {
                pred.find_first_abs().or_else(|| body.find_first_abs())
            }
            MathExpr::Rec2 { init0, init1, step, .. } => init0
                .find_first_abs()
                .or_else(|| init1.find_first_abs())
                .or_else(|| step.find_first_abs()),
            MathExpr::Rec3 { init0, init1, init2, step, .. } => init0
                .find_first_abs()
                .or_else(|| init1.find_first_abs())
                .or_else(|| init2.find_first_abs())
                .or_else(|| step.find_first_abs()),
            MathExpr::IntLit(_) | MathExpr::RatLit(_, _) | MathExpr::Var(_) | MathExpr::ComplexI => None,
        }
    }

    pub fn replace_subexpr(&self, target: &MathExpr, repl: &MathExpr) -> MathExpr {
        if self == target {
            return repl.clone();
        }
        match self {
            MathExpr::IntLit(_) | MathExpr::RatLit(_, _) | MathExpr::Var(_) | MathExpr::ComplexI => {
                self.clone()
            }
            MathExpr::Neg(a) => MathExpr::Neg(Box::new(a.replace_subexpr(target, repl))),
            MathExpr::Add(a, b) => {
                MathExpr::add(a.replace_subexpr(target, repl), b.replace_subexpr(target, repl))
            }
            MathExpr::Sub(a, b) => {
                MathExpr::sub(a.replace_subexpr(target, repl), b.replace_subexpr(target, repl))
            }
            MathExpr::Mul(a, b) => {
                MathExpr::mul(a.replace_subexpr(target, repl), b.replace_subexpr(target, repl))
            }
            MathExpr::Div(a, b) => {
                MathExpr::div(a.replace_subexpr(target, repl), b.replace_subexpr(target, repl))
            }
            MathExpr::Mod(a, b) => MathExpr::Mod(
                Box::new(a.replace_subexpr(target, repl)),
                Box::new(b.replace_subexpr(target, repl)),
            ),
            MathExpr::Pow(a, e) => MathExpr::pow(a.replace_subexpr(target, repl), *e),
            MathExpr::PowExpr(a, b) => MathExpr::PowExpr(
                Box::new(a.replace_subexpr(target, repl)),
                Box::new(b.replace_subexpr(target, repl)),
            ),
            MathExpr::Abs(a) => MathExpr::Abs(Box::new(a.replace_subexpr(target, repl))),
            MathExpr::Sqrt(a) => MathExpr::Sqrt(Box::new(a.replace_subexpr(target, repl))),
            MathExpr::Exp(a) => MathExpr::Exp(Box::new(a.replace_subexpr(target, repl))),
            MathExpr::Ln(a) => MathExpr::Ln(Box::new(a.replace_subexpr(target, repl))),
            MathExpr::Sin(a) => MathExpr::Sin(Box::new(a.replace_subexpr(target, repl))),
            MathExpr::Cos(a) => MathExpr::Cos(Box::new(a.replace_subexpr(target, repl))),
            MathExpr::Gcd(a, b) => MathExpr::Gcd(
                Box::new(a.replace_subexpr(target, repl)),
                Box::new(b.replace_subexpr(target, repl)),
            ),
            MathExpr::Lcm(a, b) => MathExpr::Lcm(
                Box::new(a.replace_subexpr(target, repl)),
                Box::new(b.replace_subexpr(target, repl)),
            ),
            MathExpr::Fact(a) => MathExpr::Fact(Box::new(a.replace_subexpr(target, repl))),
            MathExpr::Choose(a, b) => MathExpr::Choose(
                Box::new(a.replace_subexpr(target, repl)),
                Box::new(b.replace_subexpr(target, repl)),
            ),
            MathExpr::Floor(a) => MathExpr::Floor(Box::new(a.replace_subexpr(target, repl))),
            MathExpr::Ceil(a) => MathExpr::Ceil(Box::new(a.replace_subexpr(target, repl))),
            MathExpr::DivisorSum(a) => MathExpr::DivisorSum(Box::new(a.replace_subexpr(target, repl))),
            MathExpr::DivisorCount(a) => MathExpr::DivisorCount(Box::new(a.replace_subexpr(target, repl))),
            MathExpr::PrimeDivisorSum(a) => {
                MathExpr::PrimeDivisorSum(Box::new(a.replace_subexpr(target, repl)))
            }
            MathExpr::IsPrime(a) => {
                MathExpr::IsPrime(Box::new(a.replace_subexpr(target, repl)))
            }
            MathExpr::DigitSum(b, a) => MathExpr::DigitSum(
                Box::new(b.replace_subexpr(target, repl)),
                Box::new(a.replace_subexpr(target, repl)),
            ),
            MathExpr::NormSq(a) => MathExpr::NormSq(Box::new(a.replace_subexpr(target, repl))),
            MathExpr::Rec2 { target_n, base_idx, init0, init1, step } => MathExpr::Rec2 {
                target_n: *target_n,
                base_idx: *base_idx,
                init0: Box::new(init0.replace_subexpr(target, repl)),
                init1: Box::new(init1.replace_subexpr(target, repl)),
                step: Box::new(step.replace_subexpr(target, repl)),
            },
            MathExpr::Rec3 { target_n, base_idx, init0, init1, init2, step } => MathExpr::Rec3 {
                target_n: *target_n,
                base_idx: *base_idx,
                init0: Box::new(init0.replace_subexpr(target, repl)),
                init1: Box::new(init1.replace_subexpr(target, repl)),
                init2: Box::new(init2.replace_subexpr(target, repl)),
                step: Box::new(step.replace_subexpr(target, repl)),
            },
            MathExpr::RatNum(a) => MathExpr::RatNum(Box::new(a.replace_subexpr(target, repl))),
            MathExpr::RatDen(a) => MathExpr::RatDen(Box::new(a.replace_subexpr(target, repl))),
            MathExpr::SumRange { var, lo, hi, body } => MathExpr::SumRange {
                var: var.clone(),
                lo: *lo,
                hi: *hi,
                body: Box::new(body.replace_subexpr(target, repl)),
            },
            MathExpr::ProdRange { var, lo, hi, body } => MathExpr::ProdRange {
                var: var.clone(),
                lo: *lo,
                hi: *hi,
                body: Box::new(body.replace_subexpr(target, repl)),
            },
            MathExpr::FilterSum { var, lo, hi, pred, body } => MathExpr::FilterSum {
                var: var.clone(),
                lo: *lo,
                hi: *hi,
                pred: Box::new(pred.replace_subexpr(target, repl)),
                body: Box::new(body.replace_subexpr(target, repl)),
            },
            MathExpr::FilterProd { var, lo, hi, pred, body } => MathExpr::FilterProd {
                var: var.clone(),
                lo: *lo,
                hi: *hi,
                pred: Box::new(pred.replace_subexpr(target, repl)),
                body: Box::new(body.replace_subexpr(target, repl)),
            },
        }
    }

    pub fn contains_div(&self) -> bool {
        use MathExpr::*;
        match self {
            Div(_, _) | RatLit(_, _) => true,
            Neg(a) | Abs(a) | Sqrt(a) | NormSq(a) | Exp(a) | Ln(a) | Sin(a) | Cos(a) | Fact(a) | Floor(a) | Ceil(a) | DivisorSum(a) | DivisorCount(a) | PrimeDivisorSum(a) | IsPrime(a) | RatNum(a) | RatDen(a) => a.contains_div(),
            Add(a,b) | Sub(a,b) | Mul(a,b) | Mod(a,b) | PowExpr(a,b) | Gcd(a,b) | Lcm(a,b) | Choose(a,b) | DigitSum(a,b) => a.contains_div() || b.contains_div(),
            Pow(a,_) => a.contains_div(),
            SumRange{body,..} | ProdRange{body,..} => body.contains_div(),
            FilterSum{pred,body,..} | FilterProd{pred,body,..} => pred.contains_div_expr() || body.contains_div(),
            Rec2 { init0, init1, step, .. } => init0.contains_div() || init1.contains_div() || step.contains_div(),
            Rec3 { init0, init1, init2, step, .. } => init0.contains_div() || init1.contains_div() || init2.contains_div() || step.contains_div(),
            _ => false,
        }
    }
    pub fn contains_mod(&self) -> bool {
        use MathExpr::*;
        match self {
            Mod(_, _) => true,
            Neg(a) | Abs(a) | Sqrt(a) | NormSq(a) | Exp(a) | Ln(a) | Sin(a) | Cos(a) | Fact(a) | Floor(a) | Ceil(a) | DivisorSum(a) | DivisorCount(a) | PrimeDivisorSum(a) | IsPrime(a) | RatNum(a) | RatDen(a) => a.contains_mod(),
            Add(a,b) | Sub(a,b) | Mul(a,b) | Div(a,b) | PowExpr(a,b) | Gcd(a,b) | Lcm(a,b) | Choose(a,b) | DigitSum(a,b) => a.contains_mod() || b.contains_mod(),
            Pow(a,_) => a.contains_mod(),
            SumRange{body,..} | ProdRange{body,..} => body.contains_mod(),
            FilterSum{pred,body,..} | FilterProd{pred,body,..} => pred.contains_mod_expr() || body.contains_mod(),
            Rec2 { init0, init1, step, .. } => init0.contains_mod() || init1.contains_mod() || step.contains_mod(),
            Rec3 { init0, init1, init2, step, .. } => init0.contains_mod() || init1.contains_mod() || init2.contains_mod() || step.contains_mod(),
            _ => false,
        }
    }
    pub fn format_lean_real(&self) -> String {
        match self {
            MathExpr::IntLit(n) => format!("({n} : Real)"),
            MathExpr::RatLit(n, d) => format!("(({n} : Real) / ({d} : Real))"),
            MathExpr::Neg(a) => format!("(-{})", a.format_lean_real()),
            MathExpr::Add(a, b) => format!("({} + {})", a.format_lean_real(), b.format_lean_real()),
            MathExpr::Sub(a, b) => format!("({} - {})", a.format_lean_real(), b.format_lean_real()),
            MathExpr::Mul(a, b) => format!("({} * {})", a.format_lean_real(), b.format_lean_real()),
            MathExpr::Div(a, b) => format!("({} / {})", a.format_lean_real(), b.format_lean_real()),
            MathExpr::Pow(a, e) => format!("({} ^ {e})", a.format_lean_real()),
            MathExpr::PowExpr(a, b) => format!("({} ^ ({}))", a.format_lean_real(), b.format_lean_real()),
            _ => self.format_lean(),
        }
    }

    pub fn format_lean(&self) -> String {
        match self {
            MathExpr::IntLit(n) => n.to_string(),
            MathExpr::RatLit(n, d) => format!("({n} / {d})"),
            MathExpr::ComplexI => "Complex.I".into(),
            MathExpr::Var(v) => v.clone(),
            MathExpr::Neg(a) => format!("(-{})", a.format_lean()),
            MathExpr::Add(a, b) => format!("({} + {})", a.format_lean(), b.format_lean()),
            MathExpr::Sub(a, b) => format!("({} - {})", a.format_lean(), b.format_lean()),
            MathExpr::Mul(a, b) => format!("({} * {})", a.format_lean(), b.format_lean()),
            MathExpr::Div(a, b) => format!("({} / {})", a.format_lean(), b.format_lean()),
            MathExpr::Mod(a, b) => format!("({} % {})", a.format_lean(), b.format_lean()),
            MathExpr::Pow(a, e) => format!("({} ^ {e})", a.format_lean()),
            MathExpr::PowExpr(a, b) => {
                if let MathExpr::IntLit(n) = a.as_ref() {
                    if !matches!(b.as_ref(), MathExpr::IntLit(_) | MathExpr::Mod(_, _)) {
                        return format!("(({n} : Real) ^ ({}))", b.format_lean());
                    }
                }
                format!("({} ^ ({}))", a.format_lean(), b.format_lean())
            }
            MathExpr::Gcd(a, b) => format!("Nat.gcd ({}) ({})", a.format_lean(), b.format_lean()),
            MathExpr::Lcm(a, b) => format!("Nat.lcm ({}) ({})", a.format_lean(), b.format_lean()),
            MathExpr::Fact(a) => format!("({})!", a.format_lean()),
            MathExpr::Choose(a, b) => format!("Nat.choose ({}) ({})", a.format_lean(), b.format_lean()),
            MathExpr::Floor(a) => format!("Int.floor ({})", a.format_lean()),
            MathExpr::Ceil(a) => format!("Int.ceil ({})", a.format_lean()),
            MathExpr::DivisorSum(a) => format!("div_sum({})", a.format_lean()),
            MathExpr::DivisorCount(a) => format!("div_count({})", a.format_lean()),
            MathExpr::PrimeDivisorSum(a) => format!("prime_div_sum({})", a.format_lean()),
            MathExpr::IsPrime(a) => format!("is_prime({})", a.format_lean()),
            MathExpr::DigitSum(b, a) => format!("digit_sum({}, {})", b.format_lean(), a.format_lean()),
            MathExpr::NormSq(a) => format!("Complex.normSq ({})", a.format_lean()),
            MathExpr::Rec2 { target_n, base_idx, init0, init1, step } => format!(
                "rec2({target_n}, {base_idx}, {}, {}, {})",
                init0.format_lean(),
                init1.format_lean(),
                step.format_lean()
            ),
            MathExpr::Rec3 { target_n, base_idx, init0, init1, init2, step } => format!(
                "rec3({target_n}, {base_idx}, {}, {}, {}, {})",
                init0.format_lean(),
                init1.format_lean(),
                init2.format_lean(),
                step.format_lean()
            ),
            MathExpr::RatNum(a) => format!("({}).num", a.format_lean()),
            MathExpr::RatDen(a) => format!("({}).den", a.format_lean()),
            MathExpr::ProdRange { var, lo, hi, body } => {
                format!("(∏ {var} ∈ Finset.Icc {lo} {hi}, {})", body.format_lean())
            }
            MathExpr::Abs(a) => format!("|{}|", a.format_lean()),
            MathExpr::Sqrt(a) => format!("Real.sqrt ({})", a.format_lean()),
            MathExpr::Exp(a) => format!("Real.exp ({})", a.format_lean()),
            MathExpr::Ln(a) => format!("Real.log ({})", a.format_lean()),
            MathExpr::Sin(a) => format!("Real.sin ({})", a.format_lean()),
            MathExpr::Cos(a) => format!("Real.cos ({})", a.format_lean()),
            MathExpr::SumRange { var, lo, hi, body } => {
                format!("(∑ {var} ∈ Finset.Icc {lo} {hi}, {})", body.format_lean())
            }
            MathExpr::FilterSum { var, lo, hi, pred, body } => {
                format!("(∑ {var} ∈ Finset.Icc {lo} {hi} with {}, {})", pred.format_lean(), body.format_lean())
            }
            MathExpr::FilterProd { var, lo, hi, pred, body } => {
                format!("(∏ {var} ∈ Finset.Icc {lo} {hi} with {}, {})", pred.format_lean(), body.format_lean())
            }
        }
    }
}

impl MathPred {
    /// Returns signed margin `>= 0` when satisfied, `< 0` when violated (for `O1` optimization).
    pub fn margin_f64(&self, env: &BTreeMap<String, f64>) -> Option<f64> {
        match self {
            MathPred::True => Some(1.0),
            MathPred::False => Some(-1.0),
            MathPred::Ge(a, b) => Some(a.eval_f64(env)? - b.eval_f64(env)?),
            MathPred::Le(a, b) => Some(b.eval_f64(env)? - a.eval_f64(env)?),
            MathPred::Gt(a, b) => Some(a.eval_f64(env)? - b.eval_f64(env)? - 1e-12),
            MathPred::Lt(a, b) => Some(b.eval_f64(env)? - a.eval_f64(env)? - 1e-12),
            MathPred::Eq(a, b) => Some(-(a.eval_f64(env)? - b.eval_f64(env)?).abs()),
            MathPred::Ne(a, b) => Some((a.eval_f64(env)? - b.eval_f64(env)?).abs() - 1e-12),
            MathPred::And(p, q) => Some(p.margin_f64(env)?.min(q.margin_f64(env)?)),
            MathPred::Or(p, q) => Some(p.margin_f64(env)?.max(q.margin_f64(env)?)),
            MathPred::Not(p) => Some(-p.margin_f64(env)?),
            MathPred::Implies(p, q) => Some((-p.margin_f64(env)?).max(q.margin_f64(env)?)),
        }
    }

    pub fn eval_exact(&self, env: &BTreeMap<String, BigRat>) -> Option<bool> {
        match self {
            MathPred::True => Some(true),
            MathPred::False => Some(false),
            MathPred::Eq(a, b) => Some(a.eval_exact(env)? == b.eval_exact(env)?),
            MathPred::Ne(a, b) => Some(a.eval_exact(env)? != b.eval_exact(env)?),
            MathPred::Le(a, b) => Some(a.eval_exact(env)? <= b.eval_exact(env)?),
            MathPred::Lt(a, b) => Some(a.eval_exact(env)? < b.eval_exact(env)?),
            MathPred::Ge(a, b) => Some(a.eval_exact(env)? >= b.eval_exact(env)?),
            MathPred::Gt(a, b) => Some(a.eval_exact(env)? > b.eval_exact(env)?),
            MathPred::And(p, q) => Some(p.eval_exact(env)? && q.eval_exact(env)?),
            MathPred::Or(p, q) => Some(p.eval_exact(env)? || q.eval_exact(env)?),
            MathPred::Not(p) => Some(!p.eval_exact(env)?),
            MathPred::Implies(p, q) => Some(!p.eval_exact(env)? || q.eval_exact(env)?),
        }
    }

    /// Lower inequality predicate into polynomial `P(x)` such that `P(x) >= 0` represents the predicate.
    pub fn to_nonneg_poly(&self, var_idx: &BTreeMap<String, u16>) -> Option<Poly> {
        match self {
            MathPred::Ge(a, b) => Some(a.to_poly(var_idx)?.sub(&b.to_poly(var_idx)?)),
            MathPred::Le(a, b) => Some(b.to_poly(var_idx)?.sub(&a.to_poly(var_idx)?)),
            _ => None,
        }
    }

    pub fn vars(&self, out: &mut Vec<String>) {
        match self {
            MathPred::True | MathPred::False => {}
            MathPred::Eq(a, b)
            | MathPred::Ne(a, b)
            | MathPred::Le(a, b)
            | MathPred::Lt(a, b)
            | MathPred::Ge(a, b)
            | MathPred::Gt(a, b) => {
                a.vars(out);
                b.vars(out);
            }
            MathPred::And(p, q) | MathPred::Or(p, q) | MathPred::Implies(p, q) => {
                p.vars(out);
                q.vars(out);
            }
            MathPred::Not(p) => p.vars(out),
        }
    }

    pub fn substitute(&self, var: &str, repl: &MathExpr) -> MathPred {
        match self {
            MathPred::True => MathPred::True,
            MathPred::False => MathPred::False,
            MathPred::Eq(a, b) => MathPred::Eq(a.substitute(var, repl), b.substitute(var, repl)),
            MathPred::Ne(a, b) => MathPred::Ne(a.substitute(var, repl), b.substitute(var, repl)),
            MathPred::Le(a, b) => MathPred::Le(a.substitute(var, repl), b.substitute(var, repl)),
            MathPred::Lt(a, b) => MathPred::Lt(a.substitute(var, repl), b.substitute(var, repl)),
            MathPred::Ge(a, b) => MathPred::Ge(a.substitute(var, repl), b.substitute(var, repl)),
            MathPred::Gt(a, b) => MathPred::Gt(a.substitute(var, repl), b.substitute(var, repl)),
            MathPred::And(p, q) => {
                MathPred::And(Box::new(p.substitute(var, repl)), Box::new(q.substitute(var, repl)))
            }
            MathPred::Or(p, q) => {
                MathPred::Or(Box::new(p.substitute(var, repl)), Box::new(q.substitute(var, repl)))
            }
            MathPred::Not(p) => MathPred::Not(Box::new(p.substitute(var, repl))),
            MathPred::Implies(p, q) => MathPred::Implies(
                Box::new(p.substitute(var, repl)),
                Box::new(q.substitute(var, repl)),
            ),
        }
    }

    pub fn find_first_abs(&self) -> Option<MathExpr> {
        match self {
            MathPred::True | MathPred::False => None,
            MathPred::Eq(a, b)
            | MathPred::Ne(a, b)
            | MathPred::Le(a, b)
            | MathPred::Lt(a, b)
            | MathPred::Ge(a, b)
            | MathPred::Gt(a, b) => a.find_first_abs().or_else(|| b.find_first_abs()),
            MathPred::And(p, q) | MathPred::Or(p, q) | MathPred::Implies(p, q) => {
                p.find_first_abs().or_else(|| q.find_first_abs())
            }
            MathPred::Not(p) => p.find_first_abs(),
        }
    }

    pub fn replace_subexpr(&self, target: &MathExpr, repl: &MathExpr) -> MathPred {
        match self {
            MathPred::True => MathPred::True,
            MathPred::False => MathPred::False,
            MathPred::Eq(a, b) => {
                MathPred::Eq(a.replace_subexpr(target, repl), b.replace_subexpr(target, repl))
            }
            MathPred::Ne(a, b) => {
                MathPred::Ne(a.replace_subexpr(target, repl), b.replace_subexpr(target, repl))
            }
            MathPred::Le(a, b) => {
                MathPred::Le(a.replace_subexpr(target, repl), b.replace_subexpr(target, repl))
            }
            MathPred::Lt(a, b) => {
                MathPred::Lt(a.replace_subexpr(target, repl), b.replace_subexpr(target, repl))
            }
            MathPred::Ge(a, b) => {
                MathPred::Ge(a.replace_subexpr(target, repl), b.replace_subexpr(target, repl))
            }
            MathPred::Gt(a, b) => {
                MathPred::Gt(a.replace_subexpr(target, repl), b.replace_subexpr(target, repl))
            }
            MathPred::And(p, q) => MathPred::And(
                Box::new(p.replace_subexpr(target, repl)),
                Box::new(q.replace_subexpr(target, repl)),
            ),
            MathPred::Or(p, q) => MathPred::Or(
                Box::new(p.replace_subexpr(target, repl)),
                Box::new(q.replace_subexpr(target, repl)),
            ),
            MathPred::Not(p) => MathPred::Not(Box::new(p.replace_subexpr(target, repl))),
            MathPred::Implies(p, q) => MathPred::Implies(
                Box::new(p.replace_subexpr(target, repl)),
                Box::new(q.replace_subexpr(target, repl)),
            ),
        }
    }

    pub fn contains_div_expr(&self) -> bool { match self { MathPred::Eq(a,b)|MathPred::Ne(a,b)|MathPred::Le(a,b)|MathPred::Lt(a,b)|MathPred::Ge(a,b)|MathPred::Gt(a,b) => a.contains_div()||b.contains_div(), MathPred::And(a,b)|MathPred::Or(a,b)|MathPred::Implies(a,b) => a.contains_div_expr()||b.contains_div_expr(), MathPred::Not(a) => a.contains_div_expr(), _ => false } }
    pub fn contains_mod_expr(&self) -> bool { match self { MathPred::Eq(a,b)|MathPred::Ne(a,b)|MathPred::Le(a,b)|MathPred::Lt(a,b)|MathPred::Ge(a,b)|MathPred::Gt(a,b) => a.contains_mod()||b.contains_mod(), MathPred::And(a,b)|MathPred::Or(a,b)|MathPred::Implies(a,b) => a.contains_mod_expr()||b.contains_mod_expr(), MathPred::Not(a) => a.contains_mod_expr(), _ => false } }
    pub fn contains_div(&self) -> bool { self.contains_div_expr() }
    pub fn contains_mod(&self) -> bool { self.contains_mod_expr() }
    pub fn format_lean_for_export(&self, has_vars: bool) -> String {
        if !has_vars && self.contains_div() && !self.contains_mod() {
            return match self {
                MathPred::Eq(a, b) => format!("{} = {}", a.format_lean_real(), b.format_lean_real()),
                MathPred::Ne(a, b) => format!("{} ≠ {}", a.format_lean_real(), b.format_lean_real()),
                MathPred::Le(a, b) => format!("{} ≤ {}", a.format_lean_real(), b.format_lean_real()),
                MathPred::Lt(a, b) => format!("{} < {}", a.format_lean_real(), b.format_lean_real()),
                MathPred::Ge(a, b) => format!("{} ≥ {}", a.format_lean_real(), b.format_lean_real()),
                MathPred::Gt(a, b) => format!("{} > {}", a.format_lean_real(), b.format_lean_real()),
                _ => self.format_lean(),
            };
        }
        self.format_lean()
    }
    pub fn format_lean(&self) -> String {
        match self {
            MathPred::True => "True".into(),
            MathPred::False => "False".into(),
            MathPred::Eq(a, b) => format!("{} = {}", a.format_lean(), b.format_lean()),
            MathPred::Ne(a, b) => format!("{} ≠ {}", a.format_lean(), b.format_lean()),
            MathPred::Le(a, b) => format!("{} ≤ {}", a.format_lean(), b.format_lean()),
            MathPred::Lt(a, b) => format!("{} < {}", a.format_lean(), b.format_lean()),
            MathPred::Ge(a, b) => format!("{} ≥ {}", a.format_lean(), b.format_lean()),
            MathPred::Gt(a, b) => format!("{} > {}", a.format_lean(), b.format_lean()),
            MathPred::And(p, q) => format!("({} ∧ {})", p.format_lean(), q.format_lean()),
            MathPred::Or(p, q) => format!("({} ∨ {})", p.format_lean(), q.format_lean()),
            MathPred::Not(p) => format!("¬({})", p.format_lean()),
            MathPred::Implies(p, q) => format!("({} → {})", p.format_lean(), q.format_lean()),
        }
    }
}

// ============================================================================
// Recursive-Descent Surface Parser (ASCII + Unicode aliases)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
enum Tok {
    Int(i64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Caret,
    LParen,
    RParen,
    Comma,
    Eq,
    Ne,
    Le,
    Lt,
    Ge,
    Gt,
    And,
    Or,
    Implies,
    Not,
}

fn tokenize(input: &str) -> Result<Vec<Tok>, String> {
    let chars: Vec<char> = input.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        match c {
            '+' => { out.push(Tok::Plus); i += 1; }
            '*' => { out.push(Tok::Star); i += 1; }
            '/' => { out.push(Tok::Slash); i += 1; }
            '%' => { out.push(Tok::Percent); i += 1; }
            '^' => { out.push(Tok::Caret); i += 1; }
            '(' => { out.push(Tok::LParen); i += 1; }
            ')' => { out.push(Tok::RParen); i += 1; }
            ',' => { out.push(Tok::Comma); i += 1; }
            '≤' => { out.push(Tok::Le); i += 1; }
            '≥' => { out.push(Tok::Ge); i += 1; }
            '≠' => { out.push(Tok::Ne); i += 1; }
            '∧' => { out.push(Tok::And); i += 1; }
            '∨' => { out.push(Tok::Or); i += 1; }
            '→' => { out.push(Tok::Implies); i += 1; }
            '¬' => { out.push(Tok::Not); i += 1; }
            '-' => {
                if chars.get(i + 1) == Some(&'>') {
                    out.push(Tok::Implies);
                    i += 2;
                } else {
                    out.push(Tok::Minus);
                    i += 1;
                }
            }
            '=' => {
                if chars.get(i + 1) == Some(&'=') {
                    out.push(Tok::Eq);
                    i += 2;
                } else {
                    out.push(Tok::Eq);
                    i += 1;
                }
            }
            '!' => {
                if chars.get(i + 1) == Some(&'=') {
                    out.push(Tok::Ne);
                    i += 2;
                } else {
                    out.push(Tok::Not);
                    i += 1;
                }
            }
            '<' => {
                if chars.get(i + 1) == Some(&'=') {
                    out.push(Tok::Le);
                    i += 2;
                } else {
                    out.push(Tok::Lt);
                    i += 1;
                }
            }
            '>' => {
                if chars.get(i + 1) == Some(&'=') {
                    out.push(Tok::Ge);
                    i += 2;
                } else {
                    out.push(Tok::Gt);
                    i += 1;
                }
            }
            '&' if chars.get(i + 1) == Some(&'&') => {
                out.push(Tok::And);
                i += 2;
            }
            '|' if chars.get(i + 1) == Some(&'|') => {
                out.push(Tok::Or);
                i += 2;
            }
            _ if c.is_ascii_digit() => {
                let start = i;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                let n = s.parse::<i64>().map_err(|e| format!("bad int '{s}': {e}"))?;
                out.push(Tok::Int(n));
            }
            _ if c.is_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_' || chars[i] == '.') {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                match s.as_str() {
                    "and" => out.push(Tok::And),
                    "or" => out.push(Tok::Or),
                    "not" => out.push(Tok::Not),
                    _ => out.push(Tok::Ident(s)),
                }
            }
            other => return Err(format!("unexpected character '{other}' in '{input}'")),
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }
    fn bump(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn parse_pred(&mut self) -> Result<MathPred, String> {
        let mut lhs = self.parse_or()?;
        while self.peek() == Some(&Tok::Implies) {
            self.bump();
            let rhs = self.parse_pred()?;
            lhs = MathPred::Implies(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_or(&mut self) -> Result<MathPred, String> {
        let mut lhs = self.parse_and()?;
        while self.peek() == Some(&Tok::Or) {
            self.bump();
            let rhs = self.parse_and()?;
            lhs = MathPred::Or(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<MathPred, String> {
        let mut lhs = self.parse_atom_pred()?;
        while self.peek() == Some(&Tok::And) {
            self.bump();
            let rhs = self.parse_atom_pred()?;
            lhs = MathPred::And(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_atom_pred(&mut self) -> Result<MathPred, String> {
        if self.peek() == Some(&Tok::Not) {
            self.bump();
            return Ok(MathPred::Not(Box::new(self.parse_atom_pred()?)));
        }
        if let Some(Tok::Ident(s)) = self.peek() {
            if s == "True" || s == "true" {
                self.bump();
                return Ok(MathPred::True);
            }
            if s == "False" || s == "false" {
                self.bump();
                return Ok(MathPred::False);
            }
        }
        // Try parenthesized predicate if we hit `(` and it doesn't parse as expr comparison
        let save = self.pos;
        if self.peek() == Some(&Tok::LParen) {
            self.bump();
            if let Ok(p) = self.parse_pred() {
                if self.peek() == Some(&Tok::RParen) {
                    self.bump();
                    // Check if followed by arithmetic op -> then it was an expr paren!
                    if !matches!(
                        self.peek(),
                        Some(Tok::Plus | Tok::Minus | Tok::Star | Tok::Slash | Tok::Caret | Tok::Eq | Tok::Le | Tok::Lt | Tok::Ge | Tok::Gt | Tok::Ne)
                    ) {
                        return Ok(p);
                    }
                }
            }
            self.pos = save;
        }
        let lhs = self.parse_expr()?;
        let op = self.bump().ok_or_else(|| "expected comparison operator".to_string())?;
        let rhs = self.parse_expr()?;
        match op {
            Tok::Eq => Ok(MathPred::Eq(lhs, rhs)),
            Tok::Ne => Ok(MathPred::Ne(lhs, rhs)),
            Tok::Le => Ok(MathPred::Le(lhs, rhs)),
            Tok::Lt => Ok(MathPred::Lt(lhs, rhs)),
            Tok::Ge => Ok(MathPred::Ge(lhs, rhs)),
            Tok::Gt => Ok(MathPred::Gt(lhs, rhs)),
            other => Err(format!("expected comparison op, got {other:?}")),
        }
    }

    fn parse_expr(&mut self) -> Result<MathExpr, String> {
        let mut lhs = self.parse_mul()?;
        while matches!(self.peek(), Some(Tok::Plus | Tok::Minus)) {
            let op = self.bump().unwrap();
            let rhs = self.parse_mul()?;
            lhs = match op {
                Tok::Plus => MathExpr::add(lhs, rhs),
                Tok::Minus => MathExpr::sub(lhs, rhs),
                _ => unreachable!(),
            };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<MathExpr, String> {
        let mut lhs = self.parse_unary()?;
        while matches!(self.peek(), Some(Tok::Star | Tok::Slash | Tok::Percent)) {
            let op = self.bump().unwrap();
            let rhs = self.parse_unary()?;
            lhs = match op {
                Tok::Star => MathExpr::mul(lhs, rhs),
                Tok::Slash => MathExpr::div(lhs, rhs),
                Tok::Percent => MathExpr::Mod(Box::new(lhs), Box::new(rhs)),
                _ => unreachable!(),
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<MathExpr, String> {
        if self.peek() == Some(&Tok::Minus) {
            self.bump();
            return Ok(MathExpr::neg(self.parse_unary()?));
        }
        self.parse_pow()
    }

    fn parse_pow(&mut self) -> Result<MathExpr, String> {
        let base = self.parse_primary()?;
        if self.peek() == Some(&Tok::Caret) {
            self.bump();
            if let Some(Tok::Int(e)) = self.peek().cloned() {
                if (0..=16).contains(&e) {
                    self.bump();
                    return Ok(MathExpr::pow(base, e as u32));
                }
            }
            let exp_expr = self.parse_unary()?;
            Ok(MathExpr::PowExpr(Box::new(base), Box::new(exp_expr)))
        } else {
            Ok(base)
        }
    }

    fn parse_primary(&mut self) -> Result<MathExpr, String> {
        match self.bump() {
            Some(Tok::Int(n)) => Ok(MathExpr::IntLit(n)),
            Some(Tok::Ident(name)) => {
                if name == "complex_i" || name == "Complex.I" {
                    return Ok(MathExpr::ComplexI);
                }
                if matches!(
                    name.as_str(),
                    "sqrt"
                        | "Real.sqrt"
                        | "abs"
                        | "norm_sq"
                        | "Complex.normSq"
                        | "exp"
                        | "Real.exp"
                        | "ln"
                        | "log"
                        | "Real.log"
                        | "sin"
                        | "Real.sin"
                        | "cos"
                        | "Real.cos"
                        | "fact"
                        | "floor"
                        | "Int.floor"
                        | "ceil"
                        | "Int.ceil"
                        | "div_sum"
                        | "div_count"
                        | "prime_div_sum"
                        | "is_prime"
                        | "rat_num"
                        | "rat_den"
                ) && self.peek() == Some(&Tok::LParen)
                {
                    self.bump();
                    let inner = self.parse_expr()?;
                    if self.bump() != Some(Tok::RParen) {
                        return Err("expected ')'".into());
                    }
                    match name.as_str() {
                        "abs" => Ok(MathExpr::Abs(Box::new(inner))),
                        "sqrt" | "Real.sqrt" => Ok(MathExpr::Sqrt(Box::new(inner))),
                        "norm_sq" | "Complex.normSq" => Ok(MathExpr::NormSq(Box::new(inner))),
                        "exp" | "Real.exp" => Ok(MathExpr::Exp(Box::new(inner))),
                        "ln" | "log" | "Real.log" => Ok(MathExpr::Ln(Box::new(inner))),
                        "sin" | "Real.sin" => Ok(MathExpr::Sin(Box::new(inner))),
                        "cos" | "Real.cos" => Ok(MathExpr::Cos(Box::new(inner))),
                        "fact" => Ok(MathExpr::Fact(Box::new(inner))),
                        "floor" | "Int.floor" => Ok(MathExpr::Floor(Box::new(inner))),
                        "ceil" | "Int.ceil" => Ok(MathExpr::Ceil(Box::new(inner))),
                        "div_sum" => Ok(MathExpr::DivisorSum(Box::new(inner))),
                        "div_count" => Ok(MathExpr::DivisorCount(Box::new(inner))),
                        "prime_div_sum" => Ok(MathExpr::PrimeDivisorSum(Box::new(inner))),
                        "is_prime" => Ok(MathExpr::IsPrime(Box::new(inner))),
                        "rat_num" => Ok(MathExpr::RatNum(Box::new(inner))),
                        "rat_den" => Ok(MathExpr::RatDen(Box::new(inner))),
                        _ => unreachable!(),
                    }
                } else if matches!(
                    name.as_str(),
                    "gcd" | "Nat.gcd" | "lcm" | "Nat.lcm" | "choose" | "Nat.choose" | "digit_sum"
                ) && self.peek() == Some(&Tok::LParen)
                {
                    self.bump();
                    let a = self.parse_expr()?;
                    if self.bump() != Some(Tok::Comma) {
                        return Err("expected ',' in 2-arg math function".into());
                    }
                    let b = self.parse_expr()?;
                    if self.bump() != Some(Tok::RParen) {
                        return Err("expected ')' in 2-arg math function".into());
                    }
                    match name.as_str() {
                        "gcd" | "Nat.gcd" => Ok(MathExpr::Gcd(Box::new(a), Box::new(b))),
                        "lcm" | "Nat.lcm" => Ok(MathExpr::Lcm(Box::new(a), Box::new(b))),
                        "digit_sum" => Ok(MathExpr::DigitSum(Box::new(a), Box::new(b))),
                        _ => Ok(MathExpr::Choose(Box::new(a), Box::new(b))),
                    }
                } else if (name == "rec2" || name == "rec3") && self.peek() == Some(&Tok::LParen) {
                    let is_rec3 = name == "rec3";
                    self.bump();
                    let target_n = match self.bump() {
                        Some(Tok::Int(n)) => n,
                        other => return Err(format!("{name} target_n expected, got {other:?}")),
                    };
                    if self.bump() != Some(Tok::Comma) {
                        return Err(format!("expected ',' after {name} target_n"));
                    }
                    let base_idx = match self.bump() {
                        Some(Tok::Int(n)) => n,
                        other => return Err(format!("{name} base_idx expected, got {other:?}")),
                    };
                    if self.bump() != Some(Tok::Comma) {
                        return Err(format!("expected ',' after {name} base_idx"));
                    }
                    let init0 = self.parse_expr()?;
                    if self.bump() != Some(Tok::Comma) {
                        return Err(format!("expected ',' after {name} init0"));
                    }
                    let init1 = self.parse_expr()?;
                    if self.bump() != Some(Tok::Comma) {
                        return Err(format!("expected ',' after {name} init1"));
                    }
                    if is_rec3 {
                        let init2 = self.parse_expr()?;
                        if self.bump() != Some(Tok::Comma) {
                            return Err("expected ',' after rec3 init2".into());
                        }
                        let step = self.parse_expr()?;
                        if self.bump() != Some(Tok::RParen) {
                            return Err("expected ')' after rec3 step".into());
                        }
                        Ok(MathExpr::Rec3 {
                            target_n,
                            base_idx,
                            init0: Box::new(init0),
                            init1: Box::new(init1),
                            init2: Box::new(init2),
                            step: Box::new(step),
                        })
                    } else {
                        let step = self.parse_expr()?;
                        if self.bump() != Some(Tok::RParen) {
                            return Err("expected ')' after rec2 step".into());
                        }
                        Ok(MathExpr::Rec2 {
                            target_n,
                            base_idx,
                            init0: Box::new(init0),
                            init1: Box::new(init1),
                            step: Box::new(step),
                        })
                    }
                } else if (name == "sum_range" || name == "prod_range")
                    && self.peek() == Some(&Tok::LParen)
                {
                    let is_prod = name == "prod_range";
                    self.bump();
                    let var = match self.bump() {
                        Some(Tok::Ident(v)) => v,
                        other => return Err(format!("{name} var expected, got {other:?}")),
                    };
                    if self.bump() != Some(Tok::Comma) {
                        return Err("expected ',' after range var".into());
                    }
                    let lo = match self.bump() {
                        Some(Tok::Int(n)) => n,
                        other => return Err(format!("{name} lo expected, got {other:?}")),
                    };
                    if self.bump() != Some(Tok::Comma) {
                        return Err("expected ',' after range lo".into());
                    }
                    let hi = match self.bump() {
                        Some(Tok::Int(n)) => n,
                        other => return Err(format!("{name} hi expected, got {other:?}")),
                    };
                    if self.bump() != Some(Tok::Comma) {
                        return Err("expected ',' after range hi".into());
                    }
                    let body = self.parse_expr()?;
                    if self.bump() != Some(Tok::RParen) {
                        return Err("expected ')' after range body".into());
                    }
                    if is_prod {
                        Ok(MathExpr::ProdRange { var, lo, hi, body: Box::new(body) })
                    } else {
                        Ok(MathExpr::SumRange { var, lo, hi, body: Box::new(body) })
                    }
                } else if name == "filter_sum" && self.peek() == Some(&Tok::LParen) {
                    self.bump();
                    let var = match self.bump() {
                        Some(Tok::Ident(v)) => v,
                        other => return Err(format!("filter_sum var expected, got {other:?}")),
                    };
                    if self.bump() != Some(Tok::Comma) {
                        return Err("expected ',' after filter_sum var".into());
                    }
                    let lo = match self.bump() {
                        Some(Tok::Int(n)) => n,
                        Some(Tok::Minus) => match self.bump() {
                            Some(Tok::Int(n)) => -n,
                            other => return Err(format!("filter_sum lo expected int, got {other:?}")),
                        },
                        other => return Err(format!("filter_sum lo expected, got {other:?}")),
                    };
                    if self.bump() != Some(Tok::Comma) {
                        return Err("expected ',' after filter_sum lo".into());
                    }
                    let hi = match self.bump() {
                        Some(Tok::Int(n)) => n,
                        Some(Tok::Minus) => match self.bump() {
                            Some(Tok::Int(n)) => -n,
                            other => return Err(format!("filter_sum hi expected int, got {other:?}")),
                        },
                        other => return Err(format!("filter_sum hi expected, got {other:?}")),
                    };
                    if self.bump() != Some(Tok::Comma) {
                        return Err("expected ',' after filter_sum hi".into());
                    }
                    let pred = self.parse_pred()?;
                    if self.bump() != Some(Tok::Comma) {
                        return Err("expected ',' after filter_sum pred".into());
                    }
                    let body = self.parse_expr()?;
                    if self.bump() != Some(Tok::RParen) {
                        return Err("expected ')' after filter_sum body".into());
                    }
                    Ok(MathExpr::FilterSum {
                        var,
                        lo,
                        hi,
                        pred: Box::new(pred),
                        body: Box::new(body),
                    })
                } else if name == "filter_prod" && self.peek() == Some(&Tok::LParen) {
                    self.bump();
                    let var = match self.bump() {
                        Some(Tok::Ident(v)) => v,
                        other => return Err(format!("filter_prod var expected, got {other:?}")),
                    };
                    if self.bump() != Some(Tok::Comma) {
                        return Err("expected ',' after filter_prod var".into());
                    }
                    let lo = match self.bump() {
                        Some(Tok::Int(n)) => n,
                        Some(Tok::Minus) => match self.bump() {
                            Some(Tok::Int(n)) => -n,
                            other => return Err(format!("filter_prod lo expected int, got {other:?}")),
                        },
                        other => return Err(format!("filter_prod lo expected, got {other:?}")),
                    };
                    if self.bump() != Some(Tok::Comma) {
                        return Err("expected ',' after filter_prod lo".into());
                    }
                    let hi = match self.bump() {
                        Some(Tok::Int(n)) => n,
                        Some(Tok::Minus) => match self.bump() {
                            Some(Tok::Int(n)) => -n,
                            other => return Err(format!("filter_prod hi expected int, got {other:?}")),
                        },
                        other => return Err(format!("filter_prod hi expected, got {other:?}")),
                    };
                    if self.bump() != Some(Tok::Comma) {
                        return Err("expected ',' after filter_prod hi".into());
                    }
                    let pred = self.parse_pred()?;
                    if self.bump() != Some(Tok::Comma) {
                        return Err("expected ',' after filter_prod pred".into());
                    }
                    let body = self.parse_expr()?;
                    if self.bump() != Some(Tok::RParen) {
                        return Err("expected ')' after filter_prod body".into());
                    }
                    Ok(MathExpr::FilterProd {
                        var,
                        lo,
                        hi,
                        pred: Box::new(pred),
                        body: Box::new(body),
                    })
                } else {
                    Ok(MathExpr::Var(name))
                }
            }
            Some(Tok::LParen) => {
                let inner = self.parse_expr()?;
                if self.bump() != Some(Tok::RParen) {
                    return Err("expected ')'".into());
                }
                Ok(inner)
            }
            other => Err(format!("unexpected token {other:?}")),
        }
    }
}

pub fn parse_pred(s: &str) -> Result<MathPred, String> {
    let toks = tokenize(s)?;
    let mut p = Parser { toks, pos: 0 };
    let pred = p.parse_pred()?;
    if p.pos != p.toks.len() {
        return Err(format!("trailing tokens starting at {:?}", &p.toks[p.pos..]));
    }
    Ok(pred)
}

pub fn parse_expr(s: &str) -> Result<MathExpr, String> {
    let toks = tokenize(s)?;
    let mut p = Parser { toks, pos: 0 };
    let e = p.parse_expr()?;
    if p.pos != p.toks.len() {
        return Err(format!("trailing tokens starting at {:?}", &p.toks[p.pos..]));
    }
    Ok(e)
}

pub(crate) fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

pub(crate) fn lcm_i128(a: i128, b: i128) -> Option<i128> {
    if a == 0 || b == 0 {
        return Some(0);
    }
    let g = gcd_i128(a, b);
    (a.abs() / g).checked_mul(b.abs())
}

pub(crate) fn fact_i128(n: i64) -> Option<i128> {
    if !(0..=20).contains(&n) {
        return None;
    }
    let mut acc = 1i128;
    for k in 2..=(n as i128) {
        acc = acc.checked_mul(k)?;
    }
    Some(acc)
}

pub(crate) fn choose_i128(n: i64, k: i64) -> Option<i128> {
    if n < 0 || n > 60 || k < 0 {
        return None;
    }
    if k > n {
        return Some(0);
    }
    let k = k.min(n - k) as i128;
    let mut acc = 1i128;
    for i in 1..=k {
        acc = acc.checked_mul((n as i128) - k + i)? / i;
    }
    Some(acc)
}

pub(crate) fn pow_mod_i128(mut base: i128, mut exp: u64, m: i128) -> i128 {
    if m == 1 {
        return 0;
    }
    base = base.rem_euclid(m);
    let mut acc = 1i128;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = (acc * base).rem_euclid(m);
        }
        base = (base * base).rem_euclid(m);
        exp >>= 1;
    }
    acc
}

fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = (n as f64).sqrt() as u128;
    if x == 0 {
        x = 1;
    }
    loop {
        let nx = (x + n / x) / 2;
        if nx >= x {
            break;
        }
        x = nx;
    }
    while (x + 1).saturating_mul(x + 1) <= n {
        x += 1;
    }
    while x.saturating_mul(x) > n {
        x -= 1;
    }
    x
}

pub(crate) fn exact_floor_sqrt_rat(r: &BigRat) -> Option<i64> {
    if r.is_neg() {
        return None;
    }
    let num = r.num().to_i64()? as u128;
    let den = r.den().to_u64()? as u128;
    if den == 0 {
        return None;
    }
    let q = num / den;
    let k = isqrt_u128(q);
    i64::try_from(k).ok()
}

pub(crate) fn exact_ceil_sqrt_rat(r: &BigRat) -> Option<i64> {
    if r.is_neg() {
        return None;
    }
    let num = r.num().to_i64()? as u128;
    let den = r.den().to_u64()? as u128;
    if den == 0 {
        return None;
    }
    let q = num / den;
    let k = isqrt_u128(q);
    let exact = k.checked_mul(k)?.checked_mul(den)? == num;
    i64::try_from(if exact { k } else { k + 1 }).ok()
}

pub(crate) fn divisor_sum_i64(n: i64) -> Option<i64> {
    if !(1..=10_000_000).contains(&n) {
        return None;
    }
    let mut sum: i128 = 0;
    let mut d: i64 = 1;
    while d.saturating_mul(d) <= n {
        if n % d == 0 {
            sum += d as i128;
            if d != n / d {
                sum += (n / d) as i128;
            }
        }
        d += 1;
    }
    i64::try_from(sum).ok()
}

pub(crate) fn divisor_count_i64(n: i64) -> Option<i64> {
    if !(1..=10_000_000).contains(&n) {
        return None;
    }
    let mut cnt: i64 = 0;
    let mut d: i64 = 1;
    while d.saturating_mul(d) <= n {
        if n % d == 0 {
            cnt += if d == n / d { 1 } else { 2 };
        }
        d += 1;
    }
    Some(cnt)
}

pub(crate) fn prime_divisor_sum_i64(mut n: i64) -> Option<i64> {
    if !(1..=10_000_000).contains(&n) {
        return None;
    }
    let mut sum: i64 = 0;
    let mut d: i64 = 2;
    while d.saturating_mul(d) <= n {
        if n % d == 0 {
            sum += d;
            while n % d == 0 {
                n /= d;
            }
        }
        d += 1;
    }
    if n > 1 {
        sum += n;
    }
    Some(sum)
}

pub(crate) fn digit_sum_i64(base: i64, mut n: i64) -> Option<i64> {
    if !(2..=36).contains(&base) || n < 0 {
        return None;
    }
    let mut sum: i64 = 0;
    while n > 0 {
        sum += n % base;
        n /= base;
    }
    Some(sum)
}

/// Fast O(N) check whether `conj` references any complex domain or operator (avoids deep cloning `conj`).
pub fn conjecture_has_complex(conj: &Conjecture) -> bool {
    fn expr_has_complex(e: &MathExpr) -> bool {
        match e {
            MathExpr::ComplexI | MathExpr::NormSq(_) => true,
            MathExpr::Neg(a)
            | MathExpr::Abs(a)
            | MathExpr::Sqrt(a)
            | MathExpr::Exp(a)
            | MathExpr::Ln(a)
            | MathExpr::Sin(a)
            | MathExpr::Cos(a)
            | MathExpr::Fact(a)
            | MathExpr::Floor(a)
            | MathExpr::Ceil(a)
            | MathExpr::DivisorSum(a)
            | MathExpr::DivisorCount(a)
            | MathExpr::PrimeDivisorSum(a)
            | MathExpr::IsPrime(a)
            | MathExpr::RatNum(a)
            | MathExpr::RatDen(a)
            | MathExpr::Pow(a, _) => expr_has_complex(a),
            MathExpr::Add(a, b)
            | MathExpr::Sub(a, b)
            | MathExpr::Mul(a, b)
            | MathExpr::Div(a, b)
            | MathExpr::Mod(a, b)
            | MathExpr::PowExpr(a, b)
            | MathExpr::Gcd(a, b)
            | MathExpr::Lcm(a, b)
            | MathExpr::Choose(a, b)
            | MathExpr::DigitSum(a, b) => expr_has_complex(a) || expr_has_complex(b),
            MathExpr::SumRange { body, .. } | MathExpr::ProdRange { body, .. } => expr_has_complex(body),
            MathExpr::FilterSum { pred, body, .. }
            | MathExpr::FilterProd { pred, body, .. } => pred_has_complex(pred) || expr_has_complex(body),
            MathExpr::Rec2 { init0, init1, step, .. } => {
                expr_has_complex(init0) || expr_has_complex(init1) || expr_has_complex(step)
            }
            MathExpr::Rec3 { init0, init1, init2, step, .. } => {
                expr_has_complex(init0)
                    || expr_has_complex(init1)
                    || expr_has_complex(init2)
                    || expr_has_complex(step)
            }
            MathExpr::IntLit(_) | MathExpr::RatLit(_, _) | MathExpr::Var(_) => false,
        }
    }
    fn pred_has_complex(p: &MathPred) -> bool {
        match p {
            MathPred::Eq(a, b)
            | MathPred::Ne(a, b)
            | MathPred::Le(a, b)
            | MathPred::Lt(a, b)
            | MathPred::Ge(a, b)
            | MathPred::Gt(a, b) => expr_has_complex(a) || expr_has_complex(b),
            MathPred::And(a, b) | MathPred::Or(a, b) | MathPred::Implies(a, b) => {
                pred_has_complex(a) || pred_has_complex(b)
            }
            MathPred::Not(a) => pred_has_complex(a),
            MathPred::True | MathPred::False => false,
        }
    }
    conj.vars.iter().any(|(_, d)| *d == VarDomain::Complex)
        || pred_has_complex(&conj.goal)
        || conj.hypotheses.iter().any(pred_has_complex)
}

/// Losslessly lower a conjecture over `ℂ` (`VarDomain::Complex`, `ComplexI`, `NormSq`)
/// into an exact real conjecture over `ℝ × ℝ` (`z -> (z__re, z__im)`, `Complex.I -> (0, 1)`).
/// Returns the original conjecture untouched if no complex constructs appear or if lowering fails.
pub fn lower_complex_conjecture(conj: &Conjecture) -> Conjecture {
    fn expr_has_complex(e: &MathExpr) -> bool {
        match e {
            MathExpr::ComplexI | MathExpr::NormSq(_) => true,
            MathExpr::Neg(a)
            | MathExpr::Abs(a)
            | MathExpr::Sqrt(a)
            | MathExpr::Exp(a)
            | MathExpr::Ln(a)
            | MathExpr::Sin(a)
            | MathExpr::Cos(a)
            | MathExpr::Fact(a)
            | MathExpr::Floor(a)
            | MathExpr::Ceil(a)
            | MathExpr::DivisorSum(a)
            | MathExpr::DivisorCount(a)
            | MathExpr::PrimeDivisorSum(a)
            | MathExpr::IsPrime(a)
            | MathExpr::RatNum(a)
            | MathExpr::RatDen(a)
            | MathExpr::Pow(a, _) => expr_has_complex(a),
            MathExpr::Add(a, b)
            | MathExpr::Sub(a, b)
            | MathExpr::Mul(a, b)
            | MathExpr::Div(a, b)
            | MathExpr::Mod(a, b)
            | MathExpr::PowExpr(a, b)
            | MathExpr::Gcd(a, b)
            | MathExpr::Lcm(a, b)
            | MathExpr::Choose(a, b)
            | MathExpr::DigitSum(a, b) => expr_has_complex(a) || expr_has_complex(b),
            MathExpr::SumRange { body, .. } | MathExpr::ProdRange { body, .. } => expr_has_complex(body),
            MathExpr::FilterSum { pred, body, .. }
            | MathExpr::FilterProd { pred, body, .. } => {
                pred_has_complex(pred) || expr_has_complex(body)
            }
            MathExpr::Rec2 { init0, init1, step, .. } => {
                expr_has_complex(init0) || expr_has_complex(init1) || expr_has_complex(step)
            }
            MathExpr::Rec3 { init0, init1, init2, step, .. } => {
                expr_has_complex(init0)
                    || expr_has_complex(init1)
                    || expr_has_complex(init2)
                    || expr_has_complex(step)
            }
            MathExpr::IntLit(_) | MathExpr::RatLit(_, _) | MathExpr::Var(_) => false,
        }
    }
    fn pred_has_complex(p: &MathPred) -> bool {
        match p {
            MathPred::Eq(a, b)
            | MathPred::Ne(a, b)
            | MathPred::Le(a, b)
            | MathPred::Lt(a, b)
            | MathPred::Ge(a, b)
            | MathPred::Gt(a, b) => expr_has_complex(a) || expr_has_complex(b),
            MathPred::And(a, b) | MathPred::Or(a, b) | MathPred::Implies(a, b) => {
                pred_has_complex(a) || pred_has_complex(b)
            }
            MathPred::Not(a) => pred_has_complex(a),
            MathPred::True | MathPred::False => false,
        }
    }

    let complex_vars: Vec<String> = conj
        .vars
        .iter()
        .filter(|(_, d)| *d == VarDomain::Complex)
        .map(|(v, _)| v.clone())
        .collect();
    if complex_vars.is_empty()
        && !pred_has_complex(&conj.goal)
        && !conj.hypotheses.iter().any(pred_has_complex)
    {
        return conj.clone();
    }

    let is_zero_lit = |e: &MathExpr| matches!(e, MathExpr::IntLit(0));
    let simp_add = |a: MathExpr, b: MathExpr| -> MathExpr {
        if matches!(a, MathExpr::IntLit(0)) {
            b
        } else if matches!(b, MathExpr::IntLit(0)) {
            a
        } else {
            MathExpr::add(a, b)
        }
    };
    let simp_sub = |a: MathExpr, b: MathExpr| -> MathExpr {
        if matches!(b, MathExpr::IntLit(0)) {
            a
        } else if matches!(a, MathExpr::IntLit(0)) {
            MathExpr::neg(b)
        } else {
            MathExpr::sub(a, b)
        }
    };
    let simp_mul = |a: MathExpr, b: MathExpr| -> MathExpr {
        if matches!(a, MathExpr::IntLit(0)) || matches!(b, MathExpr::IntLit(0)) {
            MathExpr::IntLit(0)
        } else if matches!(a, MathExpr::IntLit(1)) {
            b
        } else if matches!(b, MathExpr::IntLit(1)) {
            a
        } else {
            MathExpr::mul(a, b)
        }
    };
    let cmul = |a: (MathExpr, MathExpr), b: (MathExpr, MathExpr)| -> (MathExpr, MathExpr) {
        let re = simp_sub(simp_mul(a.0.clone(), b.0.clone()), simp_mul(a.1.clone(), b.1.clone()));
        let im = simp_add(simp_mul(a.0, b.1), simp_mul(a.1, b.0));
        (re, im)
    };

    fn lower_expr(e: &MathExpr, cvars: &[String], cmul: &impl Fn((MathExpr, MathExpr), (MathExpr, MathExpr)) -> (MathExpr, MathExpr)) -> Option<(MathExpr, MathExpr)> {
        let is_z = |x: &MathExpr| matches!(x, MathExpr::IntLit(0));
        let sadd = |a: MathExpr, b: MathExpr| -> MathExpr {
            if is_z(&a) { b } else if is_z(&b) { a } else { MathExpr::add(a, b) }
        };
        let ssub = |a: MathExpr, b: MathExpr| -> MathExpr {
            if is_z(&b) { a } else if is_z(&a) { MathExpr::neg(b) } else { MathExpr::sub(a, b) }
        };
        match e {
            MathExpr::IntLit(_) | MathExpr::RatLit(_, _) => Some((e.clone(), MathExpr::IntLit(0))),
            MathExpr::ComplexI => Some((MathExpr::IntLit(0), MathExpr::IntLit(1))),
            MathExpr::Var(v) => {
                if cvars.iter().any(|c| c == v) {
                    Some((MathExpr::Var(format!("{v}__re")), MathExpr::Var(format!("{v}__im"))))
                } else {
                    Some((MathExpr::Var(v.clone()), MathExpr::IntLit(0)))
                }
            }
            MathExpr::Neg(a) => {
                let (ar, ai) = lower_expr(a, cvars, cmul)?;
                let nr = if is_z(&ar) { MathExpr::IntLit(0) } else { MathExpr::neg(ar) };
                let ni = if is_z(&ai) { MathExpr::IntLit(0) } else { MathExpr::neg(ai) };
                Some((nr, ni))
            }
            MathExpr::Add(a, b) => {
                let (ar, ai) = lower_expr(a, cvars, cmul)?;
                let (br, bi) = lower_expr(b, cvars, cmul)?;
                Some((sadd(ar, br), sadd(ai, bi)))
            }
            MathExpr::Sub(a, b) => {
                let (ar, ai) = lower_expr(a, cvars, cmul)?;
                let (br, bi) = lower_expr(b, cvars, cmul)?;
                Some((ssub(ar, br), ssub(ai, bi)))
            }
            MathExpr::Mul(a, b) => {
                let pa = lower_expr(a, cvars, cmul)?;
                let pb = lower_expr(b, cvars, cmul)?;
                Some(cmul(pa, pb))
            }
            MathExpr::Div(a, b) => {
                let (ar, ai) = lower_expr(a, cvars, cmul)?;
                let (br, bi) = lower_expr(b, cvars, cmul)?;
                if is_z(&bi) {
                    let dr = if is_z(&ar) { MathExpr::IntLit(0) } else { MathExpr::div(ar, br.clone()) };
                    let di = if is_z(&ai) { MathExpr::IntLit(0) } else { MathExpr::div(ai, br) };
                    Some((dr, di))
                } else {
                    let den = sadd(MathExpr::pow(br.clone(), 2), MathExpr::pow(bi.clone(), 2));
                    let (nr, ni) = cmul((ar, ai), (br, MathExpr::neg(bi)));
                    let dr = if is_z(&nr) { MathExpr::IntLit(0) } else { MathExpr::div(nr, den.clone()) };
                    let di = if is_z(&ni) { MathExpr::IntLit(0) } else { MathExpr::div(ni, den) };
                    Some((dr, di))
                }
            }
            MathExpr::Pow(a, k) => {
                if *k > 16 {
                    return None;
                }
                let mut base = lower_expr(a, cvars, cmul)?;
                let mut acc = (MathExpr::IntLit(1), MathExpr::IntLit(0));
                let mut exp = *k;
                while exp > 0 {
                    if (exp & 1) == 1 {
                        acc = cmul(acc, base.clone());
                    }
                    exp >>= 1;
                    if exp > 0 {
                        base = cmul(base.clone(), base);
                    }
                }
                Some(acc)
            }
            MathExpr::PowExpr(a, exp) => {
                let empty = BTreeMap::new();
                let ev = exp.eval_exact(&empty)?;
                if ev.den().to_u64() != Some(1) {
                    return None;
                }
                let k = ev.num().to_i64()?;
                if !(0..=16).contains(&k) {
                    return None;
                }
                lower_expr(&MathExpr::Pow(a.clone(), k as u32), cvars, cmul)
            }
            MathExpr::NormSq(a) => {
                let (ar, ai) = lower_expr(a, cvars, cmul)?;
                let nsq = sadd(MathExpr::pow(ar, 2), MathExpr::pow(ai, 2));
                Some((nsq, MathExpr::IntLit(0)))
            }
            MathExpr::Sqrt(a) => {
                let (ar, ai) = lower_expr(a, cvars, cmul)?;
                if !is_z(&ai) {
                    return None;
                }
                Some((MathExpr::Sqrt(Box::new(ar)), MathExpr::IntLit(0)))
            }
            MathExpr::Abs(a) => {
                let (ar, ai) = lower_expr(a, cvars, cmul)?;
                if is_z(&ai) {
                    Some((MathExpr::Abs(Box::new(ar)), MathExpr::IntLit(0)))
                } else {
                    Some((
                        MathExpr::Sqrt(Box::new(sadd(MathExpr::pow(ar, 2), MathExpr::pow(ai, 2)))),
                        MathExpr::IntLit(0),
                    ))
                }
            }
            MathExpr::SumRange { var, lo, hi, body } => {
                let (br, bi) = lower_expr(body, cvars, cmul)?;
                let sr = MathExpr::SumRange { var: var.clone(), lo: *lo, hi: *hi, body: Box::new(br) };
                let si = if is_z(&bi) {
                    MathExpr::IntLit(0)
                } else {
                    MathExpr::SumRange { var: var.clone(), lo: *lo, hi: *hi, body: Box::new(bi) }
                };
                Some((sr, si))
            }
            _ => None,
        }
    }

    fn lower_pred(
        p: &MathPred,
        cvars: &[String],
        cmul: &impl Fn((MathExpr, MathExpr), (MathExpr, MathExpr)) -> (MathExpr, MathExpr),
        is_zero_lit: &impl Fn(&MathExpr) -> bool,
    ) -> Option<MathPred> {
        match p {
            MathPred::True | MathPred::False => Some(p.clone()),
            MathPred::Eq(a, b) => {
                let (ar, ai) = lower_expr(a, cvars, cmul)?;
                let (br, bi) = lower_expr(b, cvars, cmul)?;
                if is_zero_lit(&ai) && is_zero_lit(&bi) {
                    Some(MathPred::Eq(ar, br))
                } else {
                    Some(MathPred::And(
                        Box::new(MathPred::Eq(ar, br)),
                        Box::new(MathPred::Eq(ai, bi)),
                    ))
                }
            }
            MathPred::Ne(a, b) => {
                let (ar, ai) = lower_expr(a, cvars, cmul)?;
                let (br, bi) = lower_expr(b, cvars, cmul)?;
                if is_zero_lit(&ai) && is_zero_lit(&bi) {
                    Some(MathPred::Ne(ar, br))
                } else {
                    let dr = MathExpr::sub(ar, br);
                    let di = MathExpr::sub(ai, bi);
                    let norm_diff = MathExpr::add(MathExpr::pow(dr, 2), MathExpr::pow(di, 2));
                    Some(MathPred::Gt(norm_diff, MathExpr::IntLit(0)))
                }
            }
            MathPred::Le(a, b) => {
                let (ar, ai) = lower_expr(a, cvars, cmul)?;
                let (br, bi) = lower_expr(b, cvars, cmul)?;
                if is_zero_lit(&ai) && is_zero_lit(&bi) { Some(MathPred::Le(ar, br)) } else { None }
            }
            MathPred::Lt(a, b) => {
                let (ar, ai) = lower_expr(a, cvars, cmul)?;
                let (br, bi) = lower_expr(b, cvars, cmul)?;
                if is_zero_lit(&ai) && is_zero_lit(&bi) { Some(MathPred::Lt(ar, br)) } else { None }
            }
            MathPred::Ge(a, b) => {
                let (ar, ai) = lower_expr(a, cvars, cmul)?;
                let (br, bi) = lower_expr(b, cvars, cmul)?;
                if is_zero_lit(&ai) && is_zero_lit(&bi) { Some(MathPred::Ge(ar, br)) } else { None }
            }
            MathPred::Gt(a, b) => {
                let (ar, ai) = lower_expr(a, cvars, cmul)?;
                let (br, bi) = lower_expr(b, cvars, cmul)?;
                if is_zero_lit(&ai) && is_zero_lit(&bi) { Some(MathPred::Gt(ar, br)) } else { None }
            }
            MathPred::And(a, b) => Some(MathPred::And(
                Box::new(lower_pred(a, cvars, cmul, is_zero_lit)?),
                Box::new(lower_pred(b, cvars, cmul, is_zero_lit)?),
            )),
            MathPred::Or(a, b) => Some(MathPred::Or(
                Box::new(lower_pred(a, cvars, cmul, is_zero_lit)?),
                Box::new(lower_pred(b, cvars, cmul, is_zero_lit)?),
            )),
            MathPred::Implies(a, b) => Some(MathPred::Implies(
                Box::new(lower_pred(a, cvars, cmul, is_zero_lit)?),
                Box::new(lower_pred(b, cvars, cmul, is_zero_lit)?),
            )),
            MathPred::Not(a) => Some(MathPred::Not(Box::new(lower_pred(a, cvars, cmul, is_zero_lit)?))),
        }
    }

    let Some(new_goal) = lower_pred(&conj.goal, &complex_vars, &cmul, &is_zero_lit) else {
        return conj.clone();
    };
    let mut new_hyps = Vec::with_capacity(conj.hypotheses.len());
    for h in &conj.hypotheses {
        let Some(nh) = lower_pred(h, &complex_vars, &cmul, &is_zero_lit) else {
            return conj.clone();
        };
        // Flatten top-level `And` hypotheses for cleaner elimination & SOS
        fn push_flat_c(p: MathPred, out: &mut Vec<MathPred>) {
            match p {
                MathPred::And(a, b) => {
                    push_flat_c(*a, out);
                    push_flat_c(*b, out);
                }
                other => out.push(other),
            }
        }
        push_flat_c(nh, &mut new_hyps);
    }
    let mut new_vars = Vec::with_capacity(conj.vars.len() + complex_vars.len());
    for (v, d) in &conj.vars {
        if *d == VarDomain::Complex {
            new_vars.push((format!("{v}__re"), VarDomain::Real));
            new_vars.push((format!("{v}__im"), VarDomain::Real));
        } else {
            new_vars.push((v.clone(), *d));
        }
    }
    Conjecture {
        name: conj.name.clone(),
        domain: conj.domain.clone(),
        vars: new_vars,
        hypotheses: new_hyps,
        goal: new_goal,
        description: conj.description.clone(),
    }
}
