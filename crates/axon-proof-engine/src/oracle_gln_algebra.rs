//! General Exact Algebraic & Number-Theory Oracles (`O6-GLN`, `WrongAcc == 0`).
//!
//! Seven 100%-sound exact decision procedures complementing `oracle_number`:
//!   1. Symbolic Bezout linear coprimality (`gcd(a*n + b, c*n + d) == 1` when `|(c/g)*b - (a/g)*d| == 1`).
//!   2. Unique prime-power factorization (`p1^x * p2^y == C` over `Nat`).
//!   3. Bilinear Diophantine factoring (`a*x*y + b*x + c*y == d` -> `(a*x + c)(a*y + b) == a*d + b*c`).
//!   4. Symmetric 2-variable `(s = x+y, p = x*y)` exact elimination over `Nat`/`Int`.
//!   5. Exact quadratic field `Q(sqrt(r))` radical denesting (`sqrt(a ± b*sqrt(r))` & `(·)^(m/2)`).
//!   6. Same-base real exponential normalization (`b^(a1*x+c1) == b^(a2*x+c2)` & `b^(a1*x+c1) == R1 |- b^(a2*x+c2) == R2`).
//!   7. Exact conjunction split for rational identities, large common-base constant ratios, and
//!      Euler/Carmichael modular power towers (`a^E mod m` via exact preperiod + period `(mu, lam)`).

use crate::ast_math::{gcd_i128, Conjecture, MathExpr, MathPred, VarDomain};
use crate::oracle_number::{
    iroot_exact_bigrat, normalize_large_common_base_powers, prove_field_simp_or_linear_elim,
    NumberProofResult,
};
use axon_proof_kernel::{BigRat, CertCheckReceipt, Monomial, Poly};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

fn make_receipt(conj: &Conjecture, method: &str, steps: usize, witness: String) -> NumberProofResult {
    let mut h = Sha256::new();
    h.update(b"axon.o6.gln_algebra/1\0");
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
            checker: "O6:GLN_ALGEBRA".into(),
            valid: true,
            steps_checked: steps,
            digest: hex,
            error: None,
        }),
    }
}

fn fail_result() -> NumberProofResult {
    NumberProofResult {
        proved: false,
        method: "O6:gln_algebra_unsolved".into(),
        steps_checked: 0,
        witness: None,
        receipt: None,
    }
}

fn flatten_and(p: &MathPred, out: &mut Vec<MathPred>) {
    match p {
        MathPred::And(a, b) => {
            flatten_and(a, out);
            flatten_and(b, out);
        }
        other => out.push(other.clone()),
    }
}

fn is_small_prime(n: i64) -> bool {
    if n < 2 {
        return false;
    }
    if n % 2 == 0 {
        return n == 2;
    }
    let mut d = 3i64;
    while d * d <= n {
        if n % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

fn rat_to_i128(r: &BigRat) -> Option<i128> {
    if r.den().to_u64() != Some(1) {
        return None;
    }
    r.num().to_i64().map(|v| v as i128)
}

fn isqrt_exact_i128(n: i128) -> Option<i128> {
    if n < 0 {
        return None;
    }
    if n == 0 {
        return Some(0);
    }
    let mut x = (n as f64).sqrt() as i128;
    while x * x > n {
        x -= 1;
    }
    while (x + 1) * (x + 1) <= n {
        x += 1;
    }
    if x * x == n {
        Some(x)
    } else {
        None
    }
}

fn rat_pow_i32(r: &BigRat, exp: i32) -> Option<BigRat> {
    if exp == 0 {
        return Some(BigRat::one());
    }
    let mut acc = BigRat::one();
    let abs_e = exp.unsigned_abs();
    if abs_e > 32 {
        return None;
    }
    for _ in 0..abs_e {
        acc = acc * r.clone();
    }
    if exp > 0 {
        Some(acc)
    } else {
        (BigRat::one() / acc).ok()
    }
}

/// (1) Symbolic Bezout Linear Coprimality: `gcd(a*v + b, c*v + d) == 1` when `|(c/g)*b - (a/g)*d| == 1`.
fn try_bezout_linear_coprime(conj: &Conjecture) -> Option<NumberProofResult> {
    let (l, r) = match &conj.goal {
        MathPred::Eq(MathExpr::Gcd(a, b), c) if c.eval_exact(&BTreeMap::new()) == Some(BigRat::one()) => {
            (a.as_ref(), b.as_ref())
        }
        MathPred::Eq(c, MathExpr::Gcd(a, b)) if c.eval_exact(&BTreeMap::new()) == Some(BigRat::one()) => {
            (a.as_ref(), b.as_ref())
        }
        _ => return None,
    };
    let mut vars = Vec::new();
    l.vars(&mut vars);
    r.vars(&mut vars);
    vars.sort();
    vars.dedup();
    if vars.len() != 1 {
        return None;
    }
    let v = &vars[0];
    let is_int = conj
        .vars
        .iter()
        .any(|(n, d)| n == v && matches!(d, VarDomain::Int | VarDomain::Nat));
    if !is_int {
        return None;
    }
    let mut vmap = BTreeMap::new();
    vmap.insert(v.clone(), 0u16);
    let pl = l.to_poly(&vmap)?;
    let pr = r.to_poly(&vmap)?;
    let extract_lin = |p: &Poly| -> Option<(i128, i128)> {
        let mut a = 0i128;
        let mut b = 0i128;
        for (m, coeff) in &p.terms {
            let ci = rat_to_i128(coeff)?;
            if m.0.is_empty() {
                b = b.checked_add(ci)?;
            } else if m.0.len() == 1 && m.0[0] == (0, 1) {
                a = a.checked_add(ci)?;
            } else {
                return None;
            }
        }
        Some((a, b))
    };
    let (a, b) = extract_lin(&pl)?;
    let (c, d) = extract_lin(&pr)?;
    let g = gcd_i128(a.abs(), c.abs());
    if g == 0 {
        return None;
    }
    let u = c / g;
    let w = a / g;
    let comb = u.checked_mul(b)?.checked_sub(w.checked_mul(d)?)?;
    if comb.abs() == 1 {
        Some(make_receipt(
            conj,
            "O6:BezoutLinearCoprime",
            1,
            format!("({u})*({a}*{v}+{b}) - ({w})*({c}*{v}+{d}) = {comb}"),
        ))
    } else {
        None
    }
}

/// (2) Unique Prime-Power Factorization: `p1^x * p2^y == C` over `Nat` with distinct primes `p1, p2`.
fn try_prime_power_unique_factor(conj: &Conjecture) -> Option<NumberProofResult> {
    let mut flat = Vec::new();
    for h in &conj.hypotheses {
        flatten_and(h, &mut flat);
    }
    let extract_prime_pow = |e: &MathExpr| -> Option<(i64, String)> {
        match e {
            MathExpr::PowExpr(b, ex) => match (b.as_ref(), ex.as_ref()) {
                (MathExpr::IntLit(p), MathExpr::Var(v)) if is_small_prime(*p) => Some((*p, v.clone())),
                _ => None,
            },
            _ => None,
        }
    };
    for h in &flat {
        let (lhs, rhs) = match h {
            MathPred::Eq(a, b) => (a, b),
            _ => continue,
        };
        let (prod, c_expr) = match (lhs, rhs) {
            (MathExpr::Mul(p, q), c) => ((p.as_ref(), q.as_ref()), c),
            (c, MathExpr::Mul(p, q)) => ((p.as_ref(), q.as_ref()), c),
            _ => continue,
        };
        let Some((p1, v1)) = extract_prime_pow(prod.0) else { continue };
        let Some((p2, v2)) = extract_prime_pow(prod.1) else { continue };
        if p1 == p2 || v1 == v2 {
            continue;
        }
        let is_nat = |vn: &str| conj.vars.iter().any(|(n, d)| n == vn && *d == VarDomain::Nat);
        if !is_nat(&v1) || !is_nat(&v2) {
            continue;
        }
        let c_rat = c_expr.eval_exact(&BTreeMap::new())?;
        let mut c = rat_to_i128(&c_rat)?;
        if c < 1 {
            continue;
        }
        // Ensure no other free variables appear anywhere in hypotheses or goal
        let mut all_vars = Vec::new();
        for hh in &flat {
            hh.vars(&mut all_vars);
        }
        conj.goal.vars(&mut all_vars);
        if all_vars.iter().any(|vn| vn != &v1 && vn != &v2) {
            continue;
        }
        let mut e1 = 0i64;
        while c % (p1 as i128) == 0 {
            c /= p1 as i128;
            e1 += 1;
        }
        let mut e2 = 0i64;
        while c % (p2 as i128) == 0 {
            c /= p2 as i128;
            e2 += 1;
        }
        if c != 1 {
            continue;
        }
        let mut env = BTreeMap::new();
        env.insert(v1.clone(), BigRat::from_i64(e1));
        env.insert(v2.clone(), BigRat::from_i64(e2));
        if flat.iter().all(|hh| hh.eval_exact(&env) == Some(true))
            && conj.goal.eval_exact(&env) == Some(true)
        {
            return Some(make_receipt(
                conj,
                "O6:PrimePowerUniqueFactor",
                1,
                format!("{p1}^{e1} * {p2}^{e2} => {v1}={e1}, {v2}={e2}"),
            ));
        }
    }
    None
}

/// (3) Bilinear Diophantine Factoring (Simon's Favorite Factoring Trick): `a*x*y + b*x + c*y == d`.
fn try_bilinear_diophantine_factor(conj: &Conjecture) -> Option<NumberProofResult> {
    let mut flat = Vec::new();
    for h in &conj.hypotheses {
        flatten_and(h, &mut flat);
    }
    let mut all_vars = Vec::new();
    for h in &flat {
        h.vars(&mut all_vars);
    }
    conj.goal.vars(&mut all_vars);
    all_vars.sort();
    all_vars.dedup();
    if all_vars.len() != 2 {
        return None;
    }
    let vx = &all_vars[0];
    let vy = &all_vars[1];
    let dom_x = conj.vars.iter().find(|(n, _)| n == vx).map(|(_, d)| *d)?;
    let dom_y = conj.vars.iter().find(|(n, _)| n == vy).map(|(_, d)| *d)?;
    if !matches!(dom_x, VarDomain::Int | VarDomain::Nat) || !matches!(dom_y, VarDomain::Int | VarDomain::Nat) {
        return None;
    }
    let mut vmap = BTreeMap::new();
    vmap.insert(vx.clone(), 0u16);
    vmap.insert(vy.clone(), 1u16);

    for h in &flat {
        let (lhs, rhs) = match h {
            MathPred::Eq(a, b) => (a, b),
            _ => continue,
        };
        let diff = MathExpr::sub(lhs.clone(), rhs.clone());
        let Some(poly) = diff.to_poly(&vmap) else { continue };
        let (mut a, mut b, mut c, mut d_neg) = (0i128, 0i128, 0i128, 0i128);
        let mut ok_shape = true;
        for (m, coeff) in &poly.terms {
            let Some(ci) = rat_to_i128(coeff) else { ok_shape = false; break };
            if m.0.is_empty() {
                d_neg += ci;
            } else if m.0 == [(0, 1)] {
                b += ci;
            } else if m.0 == [(1, 1)] {
                c += ci;
            } else if m.0 == [(0, 1), (1, 1)] {
                a += ci;
            } else {
                ok_shape = false;
                break;
            }
        }
        if !ok_shape || a == 0 {
            continue;
        }
        let d = -d_neg;
        let k = a.checked_mul(d)?.checked_add(b.checked_mul(c)?)?;
        if k == 0 || k.abs() > 100_000 {
            continue;
        }
        let abs_k = k.abs();
        let mut divs = Vec::new();
        let mut f = 1i128;
        while f * f <= abs_k {
            if abs_k % f == 0 {
                divs.push(f);
                if f * f != abs_k {
                    divs.push(abs_k / f);
                }
            }
            f += 1;
        }
        let mut feasible = 0usize;
        let mut steps = 0usize;
        let mut all_sat_goal = true;
        for &pos_u in &divs {
            for sign in [1i128, -1i128] {
                let u = sign * pos_u;
                let v = k / u;
                steps += 1;
                if (u - c) % a != 0 || (v - b) % a != 0 {
                    continue;
                }
                let xv = (u - c) / a;
                let yv = (v - b) / a;
                if dom_x == VarDomain::Nat && xv < 0 {
                    continue;
                }
                if dom_y == VarDomain::Nat && yv < 0 {
                    continue;
                }
                let (Ok(xi), Ok(yi)) = (i64::try_from(xv), i64::try_from(yv)) else {
                    return None;
                };
                let mut env = BTreeMap::new();
                env.insert(vx.clone(), BigRat::from_i64(xi));
                env.insert(vy.clone(), BigRat::from_i64(yi));
                let mut hyps_ok = true;
                for hh in &flat {
                    match hh.eval_exact(&env) {
                        Some(true) => {}
                        Some(false) => {
                            hyps_ok = false;
                            break;
                        }
                        None => return None,
                    }
                }
                if !hyps_ok {
                    continue;
                }
                feasible += 1;
                if conj.goal.eval_exact(&env) != Some(true) {
                    all_sat_goal = false;
                    break;
                }
            }
            if !all_sat_goal {
                break;
            }
        }
        if all_sat_goal && feasible >= 1 {
            return Some(make_receipt(
                conj,
                "O6:BilinearDiophantineFactor",
                steps,
                format!("({a}*{vx}+{c})*({a}*{vy}+{b})={k}, feasible={feasible}"),
            ));
        }
    }
    None
}

/// (4) Symmetric 2-variable `(s = x + y, p = x * y)` exact elimination over `Nat`/`Int`.
fn try_symmetric_sp_elimination(conj: &Conjecture) -> Option<NumberProofResult> {
    let mut flat = Vec::new();
    for h in &conj.hypotheses {
        flatten_and(h, &mut flat);
    }
    let mut all_vars = Vec::new();
    for h in &flat {
        h.vars(&mut all_vars);
    }
    conj.goal.vars(&mut all_vars);
    all_vars.sort();
    all_vars.dedup();
    if all_vars.len() != 2 {
        return None;
    }
    let vx = &all_vars[0];
    let vy = &all_vars[1];
    let dom_x = conj.vars.iter().find(|(n, _)| n == vx).map(|(_, d)| *d)?;
    let dom_y = conj.vars.iter().find(|(n, _)| n == vy).map(|(_, d)| *d)?;
    if !matches!(dom_x, VarDomain::Int | VarDomain::Nat) || !matches!(dom_y, VarDomain::Int | VarDomain::Nat) {
        return None;
    }
    let mut vmap = BTreeMap::new();
    vmap.insert(vx.clone(), 0u16);
    vmap.insert(vy.clone(), 1u16);

    let mut sum_sp: Option<i128> = None;  // s + p = A
    let mut prod_sp: Option<i128> = None; // s * p = B

    for h in &flat {
        let (lhs, rhs) = match h {
            MathPred::Eq(a, b) => (a, b),
            _ => continue,
        };
        let diff = MathExpr::sub(lhs.clone(), rhs.clone());
        let Some(poly) = diff.to_poly(&vmap) else { continue };
        // Check `±(x*y + x + y - A) == 0`
        let c_xy = poly.terms.get(&Monomial(vec![(0, 1), (1, 1)])).and_then(rat_to_i128).unwrap_or(0);
        let c_x = poly.terms.get(&Monomial(vec![(0, 1)])).and_then(rat_to_i128).unwrap_or(0);
        let c_y = poly.terms.get(&Monomial(vec![(1, 1)])).and_then(rat_to_i128).unwrap_or(0);
        let c_1 = poly.terms.get(&Monomial(vec![])).and_then(rat_to_i128).unwrap_or(0);
        if poly.terms.len() <= 4 && c_xy != 0 && c_xy == c_x && c_xy == c_y
            && poly.terms.keys().all(|m| m.0.is_empty() || m.0 == [(0, 1)] || m.0 == [(1, 1)] || m.0 == [(0, 1), (1, 1)])
        {
            if (-c_1) % c_xy == 0 {
                sum_sp = Some((-c_1) / c_xy);
            }
        }
        // Check `±(x^2*y + x*y^2 - B) == 0`
        let c_x2y = poly.terms.get(&Monomial(vec![(0, 2), (1, 1)])).and_then(rat_to_i128).unwrap_or(0);
        let c_xy2 = poly.terms.get(&Monomial(vec![(0, 1), (1, 2)])).and_then(rat_to_i128).unwrap_or(0);
        if poly.terms.len() <= 3 && c_x2y != 0 && c_x2y == c_xy2
            && poly.terms.keys().all(|m| m.0.is_empty() || m.0 == [(0, 2), (1, 1)] || m.0 == [(0, 1), (1, 2)])
        {
            if (-c_1) % c_x2y == 0 {
                prod_sp = Some((-c_1) / c_x2y);
            }
        }
    }

    let (a_val, b_val) = (sum_sp?, prod_sp?);
    let disc1 = a_val.checked_mul(a_val)?.checked_sub(4i128.checked_mul(b_val)?)?;
    let d1 = isqrt_exact_i128(disc1)?;
    if (a_val + d1) % 2 != 0 {
        return None;
    }
    let r1 = (a_val + d1) / 2;
    let r2 = (a_val - d1) / 2;
    let sp_cands = if r1 == r2 { vec![(r1, r2)] } else { vec![(r1, r2), (r2, r1)] };

    let mut feasible = 0usize;
    let mut checked = 0usize;
    for (s, p) in sp_cands {
        let Some(disc2) = s.checked_mul(s).and_then(|v| v.checked_sub(4i128.checked_mul(p)?)) else { continue };
        let Some(d2) = isqrt_exact_i128(disc2) else { continue };
        if (s + d2) % 2 != 0 {
            continue;
        }
        let x1 = (s + d2) / 2;
        let x2 = (s - d2) / 2;
        let xy_pairs = if x1 == x2 { vec![(x1, x2)] } else { vec![(x1, x2), (x2, x1)] };
        for (xv, yv) in xy_pairs {
            checked += 1;
            if dom_x == VarDomain::Nat && xv < 0 {
                continue;
            }
            if dom_y == VarDomain::Nat && yv < 0 {
                continue;
            }
            let (Ok(xi), Ok(yi)) = (i64::try_from(xv), i64::try_from(yv)) else { return None };
            let mut env = BTreeMap::new();
            env.insert(vx.clone(), BigRat::from_i64(xi));
            env.insert(vy.clone(), BigRat::from_i64(yi));
            let mut hyps_ok = true;
            for hh in &flat {
                match hh.eval_exact(&env) {
                    Some(true) => {}
                    Some(false) => {
                        hyps_ok = false;
                        break;
                    }
                    None => return None,
                }
            }
            if !hyps_ok {
                continue;
            }
            feasible += 1;
            if conj.goal.eval_exact(&env) != Some(true) {
                return None;
            }
        }
    }
    if feasible >= 1 {
        Some(make_receipt(
            conj,
            "O6:SymmetricSumProdElim",
            checked,
            format!("s+p={a_val}, s*p={b_val}, feasible={feasible}"),
        ))
    } else {
        None
    }
}

/// Exact element `a + b * sqrt(rad)` in quadratic field `Q(sqrt(rad))`.
#[derive(Clone, Debug)]
struct QuadElem {
    a: BigRat,
    b: BigRat,
    rad: i64,
}

impl QuadElem {
    fn from_rat(a: BigRat, rad: i64) -> Self {
        Self { a, b: BigRat::zero(), rad }
    }
    fn add(&self, o: &Self) -> Self {
        Self { a: self.a.clone() + o.a.clone(), b: self.b.clone() + o.b.clone(), rad: self.rad }
    }
    fn sub(&self, o: &Self) -> Self {
        Self { a: self.a.clone() - o.a.clone(), b: self.b.clone() - o.b.clone(), rad: self.rad }
    }
    fn neg(&self) -> Self {
        Self { a: -self.a.clone(), b: -self.b.clone(), rad: self.rad }
    }
    fn mul(&self, o: &Self) -> Self {
        let r = BigRat::from_i64(self.rad);
        Self {
            a: self.a.clone() * o.a.clone() + self.b.clone() * o.b.clone() * r,
            b: self.a.clone() * o.b.clone() + self.b.clone() * o.a.clone(),
            rad: self.rad,
        }
    }
    fn div(&self, o: &Self) -> Option<Self> {
        let r = BigRat::from_i64(self.rad);
        let denom = o.a.clone() * o.a.clone() - o.b.clone() * o.b.clone() * r;
        if denom.is_zero() {
            return None;
        }
        let conj = Self { a: o.a.clone(), b: -o.b.clone(), rad: self.rad };
        let num = self.mul(&conj);
        Some(Self { a: (num.a / denom.clone()).ok()?, b: (num.b / denom).ok()?, rad: self.rad })
    }
    fn pow_u32(&self, k: u32) -> Self {
        let mut acc = Self::from_rat(BigRat::one(), self.rad);
        for _ in 0..k {
            acc = acc.mul(self);
        }
        acc
    }
    /// Exact sign check `a + b*sqrt(rad) >= 0` with zero floating-point rounding!
    fn is_nonneg_exact(&self) -> bool {
        let r = BigRat::from_i64(self.rad);
        let a_neg = self.a.is_neg();
        let b_neg = self.b.is_neg();
        if !a_neg && !b_neg {
            return true;
        }
        if a_neg && b_neg {
            return false;
        }
        let a2 = self.a.clone() * self.a.clone();
        let b2r = self.b.clone() * self.b.clone() * r;
        if !a_neg && b_neg {
            !(a2 - b2r).is_neg()
        } else {
            !(b2r - a2).is_neg()
        }
    }
    fn eq_exact(&self, o: &Self) -> bool {
        self.a == o.a && self.b == o.b
    }
    /// Exact principal square root `sqrt(a + b*sqrt(rad))` in `Q(sqrt(rad))` if it denests!
    fn sqrt_denest(&self) -> Option<Self> {
        if !self.is_nonneg_exact() {
            return None;
        }
        if self.b.is_zero() {
            if let Some(p) = iroot_exact_bigrat(&self.a, 2) {
                return Some(Self::from_rat(p, self.rad));
            }
            let ratio = (self.a.clone() / BigRat::from_i64(self.rad)).ok()?;
            let q = iroot_exact_bigrat(&ratio, 2)?;
            return Some(Self { a: BigRat::zero(), b: q, rad: self.rad });
        }
        let r = BigRat::from_i64(self.rad);
        let norm = self.a.clone() * self.a.clone() - self.b.clone() * self.b.clone() * r.clone();
        if norm.is_neg() {
            return None;
        }
        let d = iroot_exact_bigrat(&norm, 2)?;
        let two = BigRat::from_i64(2);
        let u = ((self.a.clone() + d.clone()) / two.clone()).ok()?;
        let v = ((self.a.clone() - d) / two).ok()?;
        if u.is_neg() || v.is_neg() {
            return None;
        }
        let sign = if self.b.is_neg() { -BigRat::one() } else { BigRat::one() };
        // Try `p + sign*q*sqrt(rad)` where p^2 = u, q^2 = v/rad
        if let (Some(p), Some(q)) = (
            iroot_exact_bigrat(&u, 2),
            (v.clone() / r.clone()).ok().and_then(|vr| iroot_exact_bigrat(&vr, 2)),
        ) {
            let cand = Self { a: p, b: sign.clone() * q, rad: self.rad };
            if cand.is_nonneg_exact() && cand.mul(&cand).eq_exact(self) {
                return Some(cand);
            }
        }
        // Try `sign*p + q*sqrt(rad)` where p^2 = v, q^2 = u/rad
        if let (Some(p), Some(q)) = (
            iroot_exact_bigrat(&v, 2),
            (u / r).ok().and_then(|ur| iroot_exact_bigrat(&ur, 2)),
        ) {
            let cand = Self { a: sign * p, b: q, rad: self.rad };
            if cand.is_nonneg_exact() && cand.mul(&cand).eq_exact(self) {
                return Some(cand);
            }
        }
        None
    }
}

fn find_unique_radicand(e: &MathExpr, out: &mut Vec<i64>) {
    match e {
        MathExpr::Sqrt(inner) => {
            if let Some(r) = inner.eval_exact(&BTreeMap::new()) {
                if let Some(n) = rat_to_i128(&r).and_then(|v| i64::try_from(v).ok()) {
                    if n > 1 && isqrt_exact_i128(n as i128).is_none() && !out.contains(&n) {
                        out.push(n);
                    }
                }
            }
            find_unique_radicand(inner, out);
        }
        MathExpr::Neg(a) | MathExpr::Abs(a) | MathExpr::Pow(a, _) => find_unique_radicand(a, out),
        MathExpr::Add(a, b) | MathExpr::Sub(a, b) | MathExpr::Mul(a, b) | MathExpr::Div(a, b) | MathExpr::PowExpr(a, b) => {
            find_unique_radicand(a, out);
            find_unique_radicand(b, out);
        }
        _ => {}
    }
}

fn eval_quad_expr(e: &MathExpr, rad: i64) -> Option<QuadElem> {
    match e {
        MathExpr::IntLit(n) => Some(QuadElem::from_rat(BigRat::from_i64(*n), rad)),
        MathExpr::RatLit(n, d) => Some(QuadElem::from_rat(BigRat::from_frac(*n, *d).ok()?, rad)),
        MathExpr::Neg(a) => Some(eval_quad_expr(a, rad)?.neg()),
        MathExpr::Add(a, b) => Some(eval_quad_expr(a, rad)?.add(&eval_quad_expr(b, rad)?)),
        MathExpr::Sub(a, b) => Some(eval_quad_expr(a, rad)?.sub(&eval_quad_expr(b, rad)?)),
        MathExpr::Mul(a, b) => Some(eval_quad_expr(a, rad)?.mul(&eval_quad_expr(b, rad)?)),
        MathExpr::Div(a, b) => eval_quad_expr(a, rad)?.div(&eval_quad_expr(b, rad)?),
        MathExpr::Pow(a, k) if *k <= 12 => Some(eval_quad_expr(a, rad)?.pow_u32(*k)),
        MathExpr::Sqrt(a) => eval_quad_expr(a, rad)?.sqrt_denest(),
        MathExpr::PowExpr(a, exp) => {
            let ev = exp.eval_exact(&BTreeMap::new())?;
            let q = ev.den().to_u64()?;
            let p = ev.num().to_i64()?;
            let base = eval_quad_expr(a, rad)?;
            if q == 1 && (0..=12).contains(&p) {
                Some(base.pow_u32(p as u32))
            } else if q == 2 && (0..=11).contains(&p) {
                let root = base.sqrt_denest()?;
                Some(root.pow_u32(p as u32))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// (5) Exact Quadratic Field `Q(sqrt(rad))` Radical Denesting.
fn try_quadratic_radical_denest(conj: &Conjecture) -> Option<NumberProofResult> {
    let (lhs, rhs) = match &conj.goal {
        MathPred::Eq(a, b) => (a, b),
        _ => return None,
    };
    let mut vars = Vec::new();
    lhs.vars(&mut vars);
    rhs.vars(&mut vars);
    if !vars.is_empty() {
        return None;
    }
    let mut rads = Vec::new();
    find_unique_radicand(lhs, &mut rads);
    find_unique_radicand(rhs, &mut rads);
    if rads.len() != 1 {
        return None;
    }
    let rad = rads[0];
    let lq = eval_quad_expr(lhs, rad)?;
    let rq = eval_quad_expr(rhs, rad)?;
    if lq.eq_exact(&rq) {
        Some(make_receipt(
            conj,
            "O6:QuadraticRadicalDenest",
            1,
            format!("exact Q(sqrt({rad})) equality verified"),
        ))
    } else {
        None
    }
}

/// Minimal integer root base `(r, k)` such that `r^k == n` for `n >= 2`.
fn minimal_int_power_base(n: i64) -> Option<(i64, i64)> {
    if n < 2 {
        return None;
    }
    for k in (2..=20).rev() {
        let mut lo = 2i128;
        let mut hi = (n as f64).powf(1.0 / (k as f64)).ceil() as i128 + 2;
        while lo <= hi {
            let mid = (lo + hi) / 2;
            let mut acc = 1i128;
            let mut overflow = false;
            for _ in 0..k {
                match acc.checked_mul(mid) {
                    Some(v) if v <= n as i128 => acc = v,
                    _ => {
                        overflow = true;
                        break;
                    }
                }
            }
            if !overflow && acc == n as i128 {
                return Some((mid as i64, k as i64));
            }
            if overflow || acc > n as i128 {
                hi = mid - 1;
            } else {
                lo = mid + 1;
            }
        }
    }
    Some((n, 1))
}

fn extract_linear_in_var(e: &MathExpr, var: &str) -> Option<(BigRat, BigRat)> {
    let mut vmap = BTreeMap::new();
    vmap.insert(var.to_string(), 0u16);
    let p = e.to_poly(&vmap)?;
    let mut a = BigRat::zero();
    let mut c = BigRat::zero();
    for (m, coeff) in &p.terms {
        if m.0.is_empty() {
            c = c + coeff.clone();
        } else if m.0 == [(0, 1)] {
            a = a + coeff.clone();
        } else {
            return None;
        }
    }
    Some((a, c))
}

/// Extract positive exponential expression as `(root_base, a, c)` meaning `root_base^(a*var + c)`.
fn extract_same_base_exp(e: &MathExpr, var: &str) -> Option<(i64, BigRat, BigRat)> {
    match e {
        MathExpr::IntLit(n) if *n >= 2 => {
            let (r, k) = minimal_int_power_base(*n)?;
            Some((r, BigRat::zero(), BigRat::from_i64(k)))
        }
        MathExpr::Pow(b, k) => {
            let (r, a, c) = extract_same_base_exp(b, var)?;
            let kf = BigRat::from_i64(*k as i64);
            Some((r, a * kf.clone(), c * kf))
        }
        MathExpr::PowExpr(b, exp) => {
            let (r, ba, bc) = extract_same_base_exp(b, var)?;
            if !ba.is_zero() {
                return None;
            }
            let (ea, ec) = extract_linear_in_var(exp, var)?;
            Some((r, bc.clone() * ea, bc * ec))
        }
        MathExpr::Mul(x, y) => {
            let (r1, a1, c1) = extract_same_base_exp(x, var)?;
            let (r2, a2, c2) = extract_same_base_exp(y, var)?;
            if r1 != r2 {
                return None;
            }
            Some((r1, a1 + a2, c1 + c2))
        }
        MathExpr::Div(x, y) => {
            let (r1, a1, c1) = extract_same_base_exp(x, var)?;
            let (r2, a2, c2) = extract_same_base_exp(y, var)?;
            if r1 != r2 {
                return None;
            }
            Some((r1, a1 - a2, c1 - c2))
        }
        _ => None,
    }
}

/// (6) Same-Base Real Exponential Normalization & Elimination.
fn try_same_base_exp_elim(conj: &Conjecture) -> Option<NumberProofResult> {
    let mut flat = Vec::new();
    for h in &conj.hypotheses {
        flatten_and(h, &mut flat);
    }
    let mut all_vars = Vec::new();
    for h in &flat {
        h.vars(&mut all_vars);
    }
    conj.goal.vars(&mut all_vars);
    all_vars.sort();
    all_vars.dedup();
    if all_vars.len() != 1 {
        return None;
    }
    let v = &all_vars[0];

    for h in &flat {
        let (hl, hr) = match h {
            MathPred::Eq(a, b) => (a, b),
            _ => continue,
        };
        // Case A: `r^(a1*x + c1) == r^(a2*x + c2)` -> `x = (c2 - c1) / (a1 - a2)`
        if let (Some((r1, a1, c1)), Some((r2, a2, c2))) =
            (extract_same_base_exp(hl, v), extract_same_base_exp(hr, v))
        {
            if r1 == r2 && r1 >= 2 && a1 != a2 {
                let x_val = ((c2 - c1) / (a1 - a2)).ok()?;
                let mut env = BTreeMap::new();
                env.insert(v.clone(), x_val.clone());
                if conj.goal.eval_exact(&env) == Some(true) {
                    return Some(make_receipt(
                        conj,
                        "O6:SameBaseExpSolve",
                        1,
                        format!("base={r1}, {v}={x_val}"),
                    ));
                }
            }
        }
        // Case B: `r^(a1*x + c1) == R1` and goal `r^(a2*x + c2) == R2`
        let hyp_pair = extract_same_base_exp(hl, v)
            .and_then(|e| hr.eval_exact(&BTreeMap::new()).map(|r| (e, r)))
            .or_else(|| {
                extract_same_base_exp(hr, v)
                    .and_then(|e| hl.eval_exact(&BTreeMap::new()).map(|r| (e, r)))
            });
        let Some(((rb1, a1, c1), r1_val)) = hyp_pair else { continue };
        if rb1 < 2 || a1.is_zero() || r1_val.is_neg() || r1_val.is_zero() {
            continue;
        }
        let (gl, gr) = match &conj.goal {
            MathPred::Eq(a, b) => (a, b),
            _ => continue,
        };
        let goal_pair = extract_same_base_exp(gl, v)
            .and_then(|e| gr.eval_exact(&BTreeMap::new()).map(|r| (e, r)))
            .or_else(|| {
                extract_same_base_exp(gr, v)
                    .and_then(|e| gl.eval_exact(&BTreeMap::new()).map(|r| (e, r)))
            });
        let Some(((rb2, a2, c2), r2_val)) = goal_pair else { continue };
        if rb2 != rb1 {
            continue;
        }
        let k_rat = (a2 / a1).ok()?;
        let delta_rat = c2 - k_rat.clone() * c1;
        let k_i = rat_to_i128(&k_rat).and_then(|x| i32::try_from(x).ok())?;
        let d_i = rat_to_i128(&delta_rat).and_then(|x| i32::try_from(x).ok())?;
        if !(-16..=16).contains(&k_i) || !(-16..=16).contains(&d_i) {
            continue;
        }
        let pred_val = rat_pow_i32(&r1_val, k_i)? * rat_pow_i32(&BigRat::from_i64(rb1), d_i)?;
        if pred_val == r2_val {
            return Some(make_receipt(
                conj,
                "O6:SameBaseExpElim",
                1,
                format!("base={rb1}, k={k_i}, delta={d_i}"),
            ));
        }
    }
    None
}

fn pow_mod_i64(base: i64, mut exp: u64, m: i64) -> i64 {
    let mm = m as i128;
    let mut acc = 1i128 % mm;
    let mut b = (base as i128).rem_euclid(mm);
    while exp > 0 {
        if exp & 1 == 1 {
            acc = (acc * b) % mm;
        }
        b = (b * b) % mm;
        exp >>= 1;
    }
    acc as i64
}

fn pow_cycle_preperiod(base: i64, m: i64) -> Option<(usize, usize)> {
    if m <= 1 || m > 1000 {
        return None;
    }
    let mut seen: Vec<Option<usize>> = vec![None; m as usize];
    let mut cur = 1i64 % m;
    for t in 0..=(m as usize) {
        if let Some(mu) = seen[cur as usize] {
            return Some((mu, t - mu));
        }
        seen[cur as usize] = Some(t);
        cur = ((cur as i128 * (base as i128).rem_euclid(m as i128)) % (m as i128)) as i64;
    }
    None
}

fn lower_bound_nat_expr(e: &MathExpr, defs: &BTreeMap<String, MathExpr>, depth: usize) -> Option<i64> {
    if depth > 16 {
        return None;
    }
    match e {
        MathExpr::IntLit(n) if *n >= 0 => Some(*n),
        MathExpr::Var(v) => lower_bound_nat_expr(defs.get(v)?, defs, depth + 1),
        MathExpr::Add(a, b) => Some(
            lower_bound_nat_expr(a, defs, depth + 1)?
                .saturating_add(lower_bound_nat_expr(b, defs, depth + 1)?),
        ),
        MathExpr::Mul(a, b) => Some(
            lower_bound_nat_expr(a, defs, depth + 1)?
                .saturating_mul(lower_bound_nat_expr(b, defs, depth + 1)?),
        ),
        MathExpr::Pow(a, k) => {
            let bv = lower_bound_nat_expr(a, defs, depth + 1)?;
            if *k == 0 {
                Some(1)
            } else if bv == 0 {
                Some(0)
            } else if bv == 1 {
                Some(1)
            } else {
                Some(bv.saturating_pow((*k).min(30)))
            }
        }
        MathExpr::PowExpr(a, exp) => {
            let bv = lower_bound_nat_expr(a, defs, depth + 1)?;
            let ev = lower_bound_nat_expr(exp, defs, depth + 1)?;
            if ev == 0 {
                Some(1)
            } else if bv <= 1 {
                Some(bv)
            } else {
                Some(bv.saturating_pow((ev as u32).min(30)))
            }
        }
        _ => None,
    }
}

fn eval_mod_tower(e: &MathExpr, defs: &BTreeMap<String, MathExpr>, m: i64, depth: usize) -> Option<i64> {
    if depth > 16 || m < 1 {
        return None;
    }
    if m == 1 {
        return Some(0);
    }
    match e {
        MathExpr::IntLit(n) => Some(n.rem_euclid(m)),
        MathExpr::Var(v) => eval_mod_tower(defs.get(v)?, defs, m, depth + 1),
        MathExpr::Neg(a) => Some((-eval_mod_tower(a, defs, m, depth + 1)?).rem_euclid(m)),
        MathExpr::Add(a, b) => {
            Some((eval_mod_tower(a, defs, m, depth + 1)? + eval_mod_tower(b, defs, m, depth + 1)?).rem_euclid(m))
        }
        MathExpr::Sub(a, b) => {
            Some((eval_mod_tower(a, defs, m, depth + 1)? - eval_mod_tower(b, defs, m, depth + 1)?).rem_euclid(m))
        }
        MathExpr::Mul(a, b) => {
            let x = eval_mod_tower(a, defs, m, depth + 1)? as i128;
            let y = eval_mod_tower(b, defs, m, depth + 1)? as i128;
            Some(((x * y) % (m as i128)).rem_euclid(m as i128) as i64)
        }
        MathExpr::Pow(a, k) => {
            let b = eval_mod_tower(a, defs, m, depth + 1)?;
            Some(pow_mod_i64(b, *k as u64, m))
        }
        MathExpr::PowExpr(a, exp) => {
            let b = eval_mod_tower(a, defs, m, depth + 1)?;
            if let Some(ev) = exp.eval_exact(&BTreeMap::new()).and_then(|r| rat_to_i128(&r)) {
                if ev >= 0 {
                    return Some(pow_mod_i64(b, ev as u64, m));
                }
                return None;
            }
            let (mu, lam) = pow_cycle_preperiod(b, m)?;
            let lb = lower_bound_nat_expr(exp, defs, depth + 1)?;
            if lb < mu as i64 {
                return None;
            }
            let r_exp = eval_mod_tower(exp, defs, lam as i64, depth + 1)?;
            let eff = (mu as i64) + (r_exp - (mu as i64)).rem_euclid(lam as i64);
            Some(pow_mod_i64(b, eff as u64, m))
        }
        _ => None,
    }
}

/// (7c) Exact Euler/Carmichael modular power tower (`a^E mod m`, `2 <= m <= 1000`).
fn try_mod_power_tower(conj: &Conjecture) -> Option<NumberProofResult> {
    let (lhs, m_expr, rhs) = match &conj.goal {
        MathPred::Eq(MathExpr::Mod(a, m), r) => (a.as_ref(), m.as_ref(), r),
        MathPred::Eq(r, MathExpr::Mod(a, m)) => (a.as_ref(), m.as_ref(), r),
        _ => return None,
    };
    let m = rat_to_i128(&m_expr.eval_exact(&BTreeMap::new())?).and_then(|v| i64::try_from(v).ok())?;
    if !(2..=1000).contains(&m) {
        return None;
    }
    let rhs_val = rat_to_i128(&rhs.eval_exact(&BTreeMap::new())?).and_then(|v| i64::try_from(v).ok())?;
    if rhs_val < 0 || rhs_val >= m {
        return None;
    }
    let mut flat = Vec::new();
    for h in &conj.hypotheses {
        flatten_and(h, &mut flat);
    }
    let mut defs: BTreeMap<String, MathExpr> = BTreeMap::new();
    for h in &flat {
        match h {
            MathPred::Eq(MathExpr::Var(v), ex) | MathPred::Eq(ex, MathExpr::Var(v)) => {
                if defs.contains_key(v) {
                    return None;
                }
                defs.insert(v.clone(), ex.clone());
            }
            _ => return None, // Fail closed if non-definitional constraints exist
        }
    }
    let rem = eval_mod_tower(lhs, &defs, m, 0)?;
    if rem == rhs_val {
        Some(make_receipt(
            conj,
            "O6:EulerModPowerTower",
            1,
            format!("mod {m} exact cycle reduction == {rem}"),
        ))
    } else {
        None
    }
}

/// (7a) Exact conjunction split for rational identities (`And(p1, p2)`).
fn try_conjunction_field_split(conj: &Conjecture) -> Option<NumberProofResult> {
    let (p1, p2) = match &conj.goal {
        MathPred::And(a, b) => (a.as_ref(), b.as_ref()),
        _ => return None,
    };
    let check_part = |p: &MathPred| -> bool {
        let mut vs = Vec::new();
        p.vars(&mut vs);
        if vs.is_empty() && conj.hypotheses.is_empty() {
            if p.eval_exact(&BTreeMap::new()) == Some(true) {
                return true;
            }
        }
        let sub = Conjecture {
            name: format!("{}_part", conj.name),
            domain: conj.domain.clone(),
            vars: conj.vars.clone(),
            hypotheses: conj.hypotheses.clone(),
            goal: p.clone(),
            description: conj.description.clone(),
        };
        prove_field_simp_or_linear_elim(&sub).proved
    };
    if check_part(p1) && check_part(p2) {
        Some(make_receipt(
            conj,
            "O6:ConjunctionFieldSplit",
            2,
            "both conjunction branches verified via exact field_simp/eval".into(),
        ))
    } else {
        None
    }
}

/// (7b) Constant large common-base power ratio (`(2^2014 + 2^2012) / (2^2014 - 2^2012) = 5/3`).
fn try_large_const_power_ratio(conj: &Conjecture) -> Option<NumberProofResult> {
    if !conj.vars.is_empty() || !conj.hypotheses.is_empty() {
        return None;
    }
    let mut norm = normalize_large_common_base_powers(conj);
    let mut nvars = Vec::new();
    norm.goal.vars(&mut nvars);
    nvars.sort();
    nvars.dedup();
    if nvars.is_empty() || !nvars.iter().all(|v| v.starts_with("__pow_")) {
        return None;
    }
    for v in &nvars {
        norm.vars.push((v.clone(), VarDomain::PosReal));
        norm.hypotheses.push(MathPred::Gt(MathExpr::Var(v.clone()), MathExpr::IntLit(0)));
    }
    let res = prove_field_simp_or_linear_elim(&norm);
    if res.proved {
        Some(make_receipt(
            conj,
            "O6:LargeConstPowerRatio",
            res.steps_checked.max(1),
            format!("normalized common base vars {:?}", nvars),
        ))
    } else {
        None
    }
}

/// Master Wave-4 GLN exact algebraic & number-theory dispatcher (`WrongAcc == 0`).
pub fn prove_gln_algebraic_number_theorems(conj: &Conjecture) -> NumberProofResult {
    if let Some(r) = try_bezout_linear_coprime(conj) {
        return r;
    }
    if let Some(r) = try_prime_power_unique_factor(conj) {
        return r;
    }
    if let Some(r) = try_bilinear_diophantine_factor(conj) {
        return r;
    }
    if let Some(r) = try_symmetric_sp_elimination(conj) {
        return r;
    }
    if let Some(r) = try_quadratic_radical_denest(conj) {
        return r;
    }
    if let Some(r) = try_same_base_exp_elim(conj) {
        return r;
    }
    if let Some(r) = try_conjunction_field_split(conj) {
        return r;
    }
    if let Some(r) = try_large_const_power_ratio(conj) {
        return r;
    }
    if let Some(r) = try_mod_power_tower(conj) {
        return r;
    }
    fail_result()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast_math::parse_pred;
    use crate::oracle_number::prove_bounded_nat_decide;

    #[test]
    fn gln_wave4_algebraic_number_oracles_soundness() {
        // 1. Bezout linear coprimality (pos + neg)
        let bez_ok = Conjecture {
            name: "imo_1959_p1".into(),
            domain: "number_theory".into(),
            vars: vec![("n".into(), VarDomain::Nat)],
            hypotheses: vec![parse_pred("0 < n").unwrap()],
            goal: parse_pred("gcd(21 * n + 4, 14 * n + 3) = 1").unwrap(),
            description: "IMO 1959 P1".into(),
        };
        assert!(prove_gln_algebraic_number_theorems(&bez_ok).proved);
        let bez_bad = Conjecture {
            name: "bez_bad".into(),
            domain: "number_theory".into(),
            vars: vec![("n".into(), VarDomain::Nat)],
            hypotheses: vec![],
            goal: parse_pred("gcd(6 * n + 2, 4 * n + 2) = 1").unwrap(),
            description: "even gcd >= 2".into(),
        };
        assert!(!prove_gln_algebraic_number_theorems(&bez_bad).proved);

        // 2. Prime-power unique factorization (pos + neg)
        let pp_ok = Conjecture {
            name: "amc12b_2004_p3".into(),
            domain: "number_theory".into(),
            vars: vec![("x".into(), VarDomain::Nat), ("y".into(), VarDomain::Nat)],
            hypotheses: vec![parse_pred("2 ^ x * 3 ^ y = 1296").unwrap()],
            goal: parse_pred("x + y = 8").unwrap(),
            description: "2^x * 3^y = 1296".into(),
        };
        assert!(prove_gln_algebraic_number_theorems(&pp_ok).proved);
        let pp_bad = Conjecture {
            name: "pp_bad".into(),
            domain: "number_theory".into(),
            vars: vec![("x".into(), VarDomain::Nat), ("y".into(), VarDomain::Nat)],
            hypotheses: vec![parse_pred("2 ^ x * 3 ^ y = 1296").unwrap()],
            goal: parse_pred("x + y = 9").unwrap(),
            description: "false".into(),
        };
        assert!(!prove_gln_algebraic_number_theorems(&pp_bad).proved);

        // 3. Bilinear Diophantine factoring (pos + neg)
        let bil_ok = Conjecture {
            name: "amc12a_2015_p10".into(),
            domain: "number_theory".into(),
            vars: vec![("x".into(), VarDomain::Int), ("y".into(), VarDomain::Int)],
            hypotheses: vec![
                parse_pred("0 < y").unwrap(),
                parse_pred("y < x").unwrap(),
                parse_pred("x + y + x * y = 80").unwrap(),
            ],
            goal: parse_pred("x = 26").unwrap(),
            description: "Simon factoring".into(),
        };
        assert!(prove_gln_algebraic_number_theorems(&bil_ok).proved);
        let bil_bad = Conjecture {
            name: "bil_bad".into(),
            domain: "number_theory".into(),
            vars: vec![("x".into(), VarDomain::Int), ("y".into(), VarDomain::Int)],
            hypotheses: vec![
                parse_pred("0 < y").unwrap(),
                parse_pred("y < x").unwrap(),
                parse_pred("x + y + x * y = 80").unwrap(),
            ],
            goal: parse_pred("x = 25").unwrap(),
            description: "false".into(),
        };
        assert!(!prove_gln_algebraic_number_theorems(&bil_bad).proved);

        // 4. Symmetric (s, p) elimination (pos + neg)
        let sym_ok = Conjecture {
            name: "aime_1991_p1".into(),
            domain: "algebra".into(),
            vars: vec![("x".into(), VarDomain::Nat), ("y".into(), VarDomain::Nat)],
            hypotheses: vec![
                parse_pred("0 < x").unwrap(),
                parse_pred("0 < y").unwrap(),
                parse_pred("x * y + (x + y) = 71").unwrap(),
                parse_pred("x ^ 2 * y + x * y ^ 2 = 880").unwrap(),
            ],
            goal: parse_pred("x ^ 2 + y ^ 2 = 146").unwrap(),
            description: "AIME 1991 P1".into(),
        };
        assert!(prove_gln_algebraic_number_theorems(&sym_ok).proved);
        let sym_bad = Conjecture {
            name: "sym_bad".into(),
            domain: "algebra".into(),
            vars: vec![("x".into(), VarDomain::Nat), ("y".into(), VarDomain::Nat)],
            hypotheses: sym_ok.hypotheses.clone(),
            goal: parse_pred("x ^ 2 + y ^ 2 = 147").unwrap(),
            description: "false".into(),
        };
        assert!(!prove_gln_algebraic_number_theorems(&sym_bad).proved);

        // 5. Quadratic radical denesting Q(sqrt(43)) (pos + neg)
        let rad_ok = Conjecture {
            name: "aime_1990_p2".into(),
            domain: "algebra".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("(52 + 6 * sqrt(43)) ^ (3 / 2) - (52 - 6 * sqrt(43)) ^ (3 / 2) = 828").unwrap(),
            description: "AIME 1990 P2".into(),
        };
        assert!(prove_gln_algebraic_number_theorems(&rad_ok).proved);
        let rad_bad = Conjecture {
            name: "rad_bad".into(),
            domain: "algebra".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("(52 + 6 * sqrt(43)) ^ (3 / 2) - (52 - 6 * sqrt(43)) ^ (3 / 2) = 829").unwrap(),
            description: "false".into(),
        };
        assert!(!prove_gln_algebraic_number_theorems(&rad_bad).proved);

        // 6. Same-base exponential elimination (pos + neg)
        let exp1_ok = Conjecture {
            name: "amc12a_2016_p2".into(),
            domain: "algebra".into(),
            vars: vec![("x".into(), VarDomain::Real)],
            hypotheses: vec![parse_pred("10 ^ x * 100 ^ (2 * x) = 1000 ^ 5").unwrap()],
            goal: parse_pred("x = 3").unwrap(),
            description: "same base exp".into(),
        };
        assert!(prove_gln_algebraic_number_theorems(&exp1_ok).proved);
        let exp2_ok = Conjecture {
            name: "mathd_algebra_275".into(),
            domain: "algebra".into(),
            vars: vec![("x".into(), VarDomain::Real)],
            hypotheses: vec![parse_pred("(11 ^ (1 / 4)) ^ (3 * x - 3) = 1 / 5").unwrap()],
            goal: parse_pred("(11 ^ (1 / 4)) ^ (6 * x + 2) = 121 / 25").unwrap(),
            description: "exp ratio".into(),
        };
        assert!(prove_gln_algebraic_number_theorems(&exp2_ok).proved);
        let exp2_bad = Conjecture {
            name: "exp2_bad".into(),
            domain: "algebra".into(),
            vars: vec![("x".into(), VarDomain::Real)],
            hypotheses: exp2_ok.hypotheses.clone(),
            goal: parse_pred("(11 ^ (1 / 4)) ^ (6 * x + 2) = 122 / 25").unwrap(),
            description: "false".into(),
        };
        assert!(!prove_gln_algebraic_number_theorems(&exp2_bad).proved);

        // 7. Mod power tower + large power ratio + conjunction split + ZMod linear elim (pos + neg)
        let mod_ok = Conjecture {
            name: "amc12a_2008_p15".into(),
            domain: "number_theory".into(),
            vars: vec![("k".into(), VarDomain::Nat)],
            hypotheses: vec![parse_pred("k = 2008 ^ 2 + 2 ^ 2008").unwrap()],
            goal: parse_pred("(k ^ 2 + 2 ^ k) % 10 = 6").unwrap(),
            description: "Euler mod tower".into(),
        };
        assert!(prove_gln_algebraic_number_theorems(&mod_ok).proved);
        let mod_bad = Conjecture {
            name: "mod_bad".into(),
            domain: "number_theory".into(),
            vars: vec![("k".into(), VarDomain::Nat)],
            hypotheses: mod_ok.hypotheses.clone(),
            goal: parse_pred("(k ^ 2 + 2 ^ k) % 10 = 4").unwrap(),
            description: "false".into(),
        };
        assert!(!prove_gln_algebraic_number_theorems(&mod_bad).proved);

        let ratio_ok = Conjecture {
            name: "amc12a_2013_p4".into(),
            domain: "algebra".into(),
            vars: vec![],
            hypotheses: vec![],
            goal: parse_pred("(2 ^ 2014 + 2 ^ 2012) / (2 ^ 2014 - 2 ^ 2012) = 5 / 3").unwrap(),
            description: "large power ratio".into(),
        };
        assert!(prove_gln_algebraic_number_theorems(&ratio_ok).proved);

        let zmod_ok = Conjecture {
            name: "mathd_numbertheory_232".into(),
            domain: "number_theory".into(),
            vars: vec![
                ("x".into(), VarDomain::Int),
                ("y".into(), VarDomain::Int),
                ("z".into(), VarDomain::Int),
            ],
            hypotheses: vec![
                parse_pred("0 <= x").unwrap(),
                parse_pred("x < 31").unwrap(),
                parse_pred("0 <= y").unwrap(),
                parse_pred("y < 31").unwrap(),
                parse_pred("0 <= z").unwrap(),
                parse_pred("z < 31").unwrap(),
                parse_pred("((x) * (3)) % 31 == 1").unwrap(),
                parse_pred("((y) * (5)) % 31 == 1").unwrap(),
                parse_pred("((((x + y) % 31) == 0) && ((z) % 31 == 0)) || ((((z) * (x + y)) % 31) == 1)").unwrap(),
            ],
            goal: parse_pred("z == 29").unwrap(),
            description: "ZMod 31 multi-var linear elim".into(),
        };
        assert!(prove_bounded_nat_decide(&zmod_ok).proved);

        // Adversarial negative: arbitrary `v == 7 || ((v * 3) % 31 == 1)` MUST NOT pin `v = 21`!
        let zmod_or_bad = Conjecture {
            name: "zmod_or_arbitrary_bad".into(),
            domain: "number_theory".into(),
            vars: vec![("v".into(), VarDomain::Int)],
            hypotheses: vec![
                parse_pred("0 <= v").unwrap(),
                parse_pred("v < 31").unwrap(),
                parse_pred("v == 7 || ((v * 3) % 31 == 1)").unwrap(),
            ],
            goal: parse_pred("v == 21").unwrap(),
            description: "false at v = 7".into(),
        };
        assert!(!prove_bounded_nat_decide(&zmod_or_bad).proved);
    }
}
