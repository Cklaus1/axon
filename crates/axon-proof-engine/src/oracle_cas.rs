//! `O4` — Exact Native CAS, Gröbner/Multivariate Cofactor Prover (`C3`), and Exact LLL Lattice Reduction (`P-I12`).
//!
//! Capabilities:
//!   1. **Exact Multivariate Polynomial Division & Cofactor Certificate (`prove_poly_ideal`)** -> verified by `C3`.
//!   2. **Exact Rational LLL Lattice Basis Reduction (`lll_reduce_exact`)** -> zero floating-point instability!
//!      Recovers short vectors for Diophantine integer relations and defensive cryptanalysis
//!      (e.g., low-density subset-sum/knapsack & weak-parameter lattice hole detection),
//!      with exact unimodular transform matrix `U` verified via `B_red == U * B_orig`.
//!   3. **Extended Euclidean Bezout Witness (`bezout_witness`)** -> exact `a*u + b*v = gcd(a,b)`.

use axon_proof_kernel::{
    check_poly_cofactor, BigInt, BigRat, CertCheckReceipt, Monomial, Poly, PolyCofactorCert,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CofactorProofResult {
    pub proved: bool,
    pub cert: Option<PolyCofactorCert>,
    pub receipt: Option<CertCheckReceipt>,
}

/// True Graded Lexicographic (GrLex) monomial order (`v_0 > v_1 > ...`), strictly
/// compatible with multiplication (`m1 < m2 => m * m1 < m * m2`) as required by Buchberger!
fn monomial_grlex_cmp(a: &Monomial, b: &Monomial) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let d_cmp = a.degree().cmp(&b.degree());
    if d_cmp != Ordering::Equal {
        return d_cmp;
    }
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.0.len() && j < b.0.len() {
        let (va, ea) = a.0[i];
        let (vb, eb) = b.0[j];
        if va == vb {
            if ea != eb {
                return ea.cmp(&eb);
            }
            i += 1;
            j += 1;
        } else if va < vb {
            return Ordering::Greater;
        } else {
            return Ordering::Less;
        }
    }
    if i < a.0.len() {
        Ordering::Greater
    } else if j < b.0.len() {
        Ordering::Less
    } else {
        Ordering::Equal
    }
}

fn leading_term(p: &Poly) -> Option<(Monomial, BigRat)> {
    p.terms
        .iter()
        .max_by(|(m1, _), (m2, _)| monomial_grlex_cmp(m1, m2))
        .map(|(m, c)| (m.clone(), c.clone()))
}

fn monomial_div(num: &Monomial, den: &Monomial) -> Option<Monomial> {
    let mut rem = Vec::new();
    let mut j = 0usize;
    for &(v, e) in &num.0 {
        while j < den.0.len() && den.0[j].0 < v {
            return None; // `den` has a variable absent in `num`
        }
        if j < den.0.len() && den.0[j].0 == v {
            if e < den.0[j].1 {
                return None;
            }
            if e > den.0[j].1 {
                rem.push((v, e - den.0[j].1));
            }
            j += 1;
        } else {
            rem.push((v, e));
        }
    }
    if j < den.0.len() {
        return None;
    }
    Some(Monomial::canonical(rem))
}

/// Exact multivariate polynomial division with cofactor tracking -> verified by Layer-0 `C3`.
pub fn prove_poly_ideal(target: &Poly, generators: &[Poly], mod_p: Option<u64>) -> CofactorProofResult {
    let mut rem = target.clone();
    let mut cofactors = vec![Poly::zero(); generators.len()];

    for _step in 0..256 {
        let Some((lt_m, lt_c)) = leading_term(&rem) else {
            break; // Reduced to 0!
        };
        let mut divided = false;
        for (i, g) in generators.iter().enumerate() {
            let Some((g_m, g_c)) = leading_term(g) else {
                continue;
            };
            if let Some(q_m) = monomial_div(&lt_m, &g_m) {
                if let Ok(q_c) = lt_c.clone() / g_c {
                    let mut q_term = Poly::zero();
                    q_term.add_term(q_m, q_c);
                    cofactors[i] = cofactors[i].add(&q_term);
                    rem = rem.sub(&q_term.mul(g));
                    divided = true;
                    break;
                }
            }
        }
        if !divided {
            break;
        }
    }

    let cert = PolyCofactorCert {
        target: target.clone(),
        generators: generators.to_vec(),
        cofactors,
        mod_p,
    };
    let receipt = check_poly_cofactor(&cert);
    CofactorProofResult {
        proved: receipt.valid,
        cert: if receipt.valid { Some(cert) } else { None },
        receipt: Some(receipt),
    }
}

fn monomial_lcm(a: &Monomial, b: &Monomial) -> Monomial {
    let mut map = std::collections::BTreeMap::<u16, u16>::new();
    for &(v, e) in &a.0 {
        map.insert(v, e);
    }
    for &(v, e) in &b.0 {
        let entry = map.entry(v).or_insert(0);
        if e > *entry {
            *entry = e;
        }
    }
    Monomial::canonical(map.into_iter().collect())
}

fn poly_max_deg(p: &Poly) -> u32 {
    p.terms.keys().map(|m| m.degree()).max().unwrap_or(0)
}

fn reduce_with_cofactors(
    p: &Poly,
    p_cofs: &[Poly],
    basis: &[(Poly, Vec<Poly>)],
    max_steps: usize,
) -> (Poly, Vec<Poly>) {
    let mut rem = p.clone();
    let mut cofs = p_cofs.to_vec();
    for _ in 0..max_steps {
        let Some((lt_m, lt_c)) = leading_term(&rem) else {
            break;
        };
        let mut divided = false;
        for (g, g_cofs) in basis {
            let Some((g_m, g_c)) = leading_term(g) else {
                continue;
            };
            if let Some(q_m) = monomial_div(&lt_m, &g_m) {
                if let Ok(q_c) = lt_c.clone() / g_c {
                    let mut q_term = Poly::zero();
                    q_term.add_term(q_m, q_c);
                    rem = rem.sub(&q_term.mul(g));
                    for (acc, gc) in cofs.iter_mut().zip(g_cofs.iter()) {
                        if !gc.is_zero() {
                            *acc = acc.sub(&q_term.mul(gc));
                        }
                    }
                    divided = true;
                    break;
                }
            }
        }
        if !divided {
            break;
        }
    }
    (rem, cofs)
}

/// `O4b`: Degree-Capped Exact `BigRat` Buchberger Gröbner Basis Ideal Membership with
/// Full Cofactor Tracking -> Independently Verified by Layer-0 `C3` `check_poly_cofactor`!
pub fn prove_poly_ideal_groebner(
    target: &Poly,
    generators: &[Poly],
    mod_p: Option<u64>,
    max_spolys: usize,
    max_deg: u32,
) -> CofactorProofResult {
    let n_gen = generators.len();
    if n_gen == 0 || n_gen > 12 {
        return prove_poly_ideal(target, generators, mod_p);
    }

    // Initialize basis `(g_i, e_i)` maintaining invariant `g_k == sum_j cof_k[j] * generators[j]`!
    let mut basis: Vec<(Poly, Vec<Poly>)> = Vec::new();
    for (i, g) in generators.iter().enumerate() {
        if g.is_zero() || poly_max_deg(g) > max_deg {
            continue;
        }
        let mut e = vec![Poly::zero(); n_gen];
        e[i] = Poly::from_i64(1);
        basis.push((g.clone(), e));
    }

    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..basis.len() {
        for j in (i + 1)..basis.len() {
            pairs.push((i, j));
        }
    }

    let mut spoly_done = 0usize;
    let mut p_idx = 0usize;
    while p_idx < pairs.len() && spoly_done < max_spolys && basis.len() < 28 {
        let (i, j) = pairs[p_idx];
        p_idx += 1;
        let (Some((m_i, c_i)), Some((m_j, c_j))) =
            (leading_term(&basis[i].0), leading_term(&basis[j].0))
        else {
            continue;
        };
        let lcm = monomial_lcm(&m_i, &m_j);
        if lcm.degree() > max_deg {
            continue;
        }
        let (Some(q_i), Some(q_j)) = (monomial_div(&lcm, &m_i), monomial_div(&lcm, &m_j)) else {
            continue;
        };
        let (Ok(inv_i), Ok(inv_j)) = (BigRat::one() / c_i, BigRat::one() / c_j) else {
            continue;
        };
        let mut t_i = Poly::zero();
        t_i.add_term(q_i, inv_i);
        let mut t_j = Poly::zero();
        t_j.add_term(q_j, inv_j);

        let sp = t_i.mul(&basis[i].0).sub(&t_j.mul(&basis[j].0));
        if sp.is_zero() || poly_max_deg(&sp) > max_deg {
            continue;
        }
        spoly_done += 1;
        let mut sp_cofs = vec![Poly::zero(); n_gen];
        for k in 0..n_gen {
            sp_cofs[k] = t_i.mul(&basis[i].1[k]).sub(&t_j.mul(&basis[j].1[k]));
        }

        let (rem, rem_cofs) = reduce_with_cofactors(&sp, &sp_cofs, &basis, 64);
        if !rem.is_zero() && poly_max_deg(&rem) <= max_deg && rem.terms.len() <= 64 {
            let new_idx = basis.len();
            for old in 0..new_idx {
                pairs.push((old, new_idx));
            }
            basis.push((rem, rem_cofs));
        }
    }

    // Reduce `target` against the Gröbner basis, accumulating `final_cofs` such that
    // `target - rem == sum_i final_cofs[i] * generators[i]`!
    let zero_cofs = vec![Poly::zero(); n_gen];
    let (rem, neg_cofs) = reduce_with_cofactors(target, &zero_cofs, &basis, 128);
    if !rem.is_zero() {
        return CofactorProofResult {
            proved: false,
            cert: None,
            receipt: None,
        };
    }
    let final_cofs: Vec<Poly> = neg_cofs
        .into_iter()
        .map(|c| c.scale(&BigRat::from_i64(-1)))
        .collect();

    let cert = PolyCofactorCert {
        target: target.clone(),
        generators: generators.to_vec(),
        cofactors: final_cofs,
        mod_p,
    };
    let receipt = check_poly_cofactor(&cert);
    CofactorProofResult {
        proved: receipt.valid,
        cert: if receipt.valid { Some(cert) } else { None },
        receipt: Some(receipt),
    }
}

/// Extract exact Layer-0 `C3`-verified rational constant values `var_id -> c` from any univariate
/// linear polynomial `a * v + b == 0` produced in the bounded `O4b` Gröbner basis of `generators`!
pub fn groebner_extract_const_vars(
    generators: &[Poly],
    max_spolys: usize,
    max_deg: u32,
) -> std::collections::BTreeMap<u16, BigRat> {
    let mut out = std::collections::BTreeMap::new();
    let n_gen = generators.len();
    if n_gen == 0 || n_gen > 12 {
        return out;
    }
    let mut basis: Vec<(Poly, Vec<Poly>)> = Vec::new();
    for (i, g) in generators.iter().enumerate() {
        if g.is_zero() || poly_max_deg(g) > max_deg {
            continue;
        }
        let mut e = vec![Poly::zero(); n_gen];
        e[i] = Poly::from_i64(1);
        basis.push((g.clone(), e));
    }
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..basis.len() {
        for j in (i + 1)..basis.len() {
            pairs.push((i, j));
        }
    }
    let mut spoly_done = 0usize;
    let mut p_idx = 0usize;
    while p_idx < pairs.len() && spoly_done < max_spolys && basis.len() < 48 {
        let (i, j) = pairs[p_idx];
        p_idx += 1;
        let (Some((m_i, c_i)), Some((m_j, c_j))) =
            (leading_term(&basis[i].0), leading_term(&basis[j].0))
        else {
            continue;
        };
        let lcm = monomial_lcm(&m_i, &m_j);
        if lcm.degree() > max_deg {
            continue;
        }
        let (Some(q_i), Some(q_j)) = (monomial_div(&lcm, &m_i), monomial_div(&lcm, &m_j)) else {
            continue;
        };
        let (Ok(inv_i), Ok(inv_j)) = (BigRat::one() / c_i, BigRat::one() / c_j) else {
            continue;
        };
        let mut t_i = Poly::zero();
        t_i.add_term(q_i, inv_i);
        let mut t_j = Poly::zero();
        t_j.add_term(q_j, inv_j);

        let sp = t_i.mul(&basis[i].0).sub(&t_j.mul(&basis[j].0));
        if sp.is_zero() || poly_max_deg(&sp) > max_deg {
            continue;
        }
        spoly_done += 1;
        let mut sp_cofs = vec![Poly::zero(); n_gen];
        for k in 0..n_gen {
            sp_cofs[k] = t_i.mul(&basis[i].1[k]).sub(&t_j.mul(&basis[j].1[k]));
        }
        let (rem, rem_cofs) = reduce_with_cofactors(&sp, &sp_cofs, &basis, 64);
        if !rem.is_zero() && poly_max_deg(&rem) <= max_deg && rem.terms.len() <= 64 {
            let new_idx = basis.len();
            for old in 0..new_idx {
                pairs.push((old, new_idx));
            }
            basis.push((rem, rem_cofs));
        }
    }

    // Fixpoint extraction of C3-verified linear constants `v == c` (tail-eliminating known constants
    // across every polynomial in `basis` while tracking exact Layer-0 C3 cofactors)!
    let mut const_polys: Vec<(u16, BigRat, Vec<Poly>)> = Vec::new();
    for _round in 0..8 {
        let prev_len = out.len();
        for (p, cofs) in &basis {
            let mut cur_p = p.clone();
            let mut cur_cofs = cofs.clone();
            for (cv, cval, ccofs) in &const_polys {
                loop {
                    let hit = cur_p
                        .terms
                        .iter()
                        .find(|(m, _)| m.0.iter().any(|&(v, e)| v == *cv && e >= 1))
                        .map(|(m, c)| (m.clone(), c.clone()));
                    let Some((m, c)) = hit else { break };
                    let mut rest_m = Vec::with_capacity(m.0.len());
                    for &(v, e) in &m.0 {
                        if v == *cv {
                            if e > 1 {
                                rest_m.push((v, e - 1));
                            }
                        } else {
                            rest_m.push((v, e));
                        }
                    }
                    let mut q_term = Poly::zero();
                    q_term.add_term(Monomial::canonical(rest_m), c);
                    let lin_p = Poly::var(*cv).sub(&Poly::constant(cval.clone()));
                    cur_p = cur_p.sub(&q_term.mul(&lin_p));
                    for (acc, cc) in cur_cofs.iter_mut().zip(ccofs.iter()) {
                        *acc = acc.sub(&q_term.mul(cc));
                    }
                }
            }
            if cur_p.terms.is_empty() || cur_p.terms.len() > 2 {
                continue;
            }
            let mut lin_var: Option<(u16, BigRat)> = None;
            let mut const_c = BigRat::zero();
            let mut ok = true;
            for (mon, c) in &cur_p.terms {
                if mon.0.is_empty() {
                    const_c = c.clone();
                } else if mon.0.len() == 1 && mon.0[0].1 == 1 && lin_var.is_none() {
                    lin_var = Some((mon.0[0].0, c.clone()));
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            if let Some((vid, cv)) = lin_var {
                if cv.is_zero() || out.contains_key(&vid) {
                    continue;
                }
                let Ok(inv_cv) = BigRat::one() / cv else { continue };
                let val = (-const_c) * inv_cv.clone();
                let norm_p = Poly::var(vid).sub(&Poly::constant(val.clone()));
                let norm_cofs: Vec<Poly> = cur_cofs.iter().map(|c| c.scale(&inv_cv)).collect();
                let cert = PolyCofactorCert {
                    target: norm_p,
                    generators: generators.to_vec(),
                    cofactors: norm_cofs.clone(),
                    mod_p: None,
                };
                if check_poly_cofactor(&cert).valid {
                    out.insert(vid, val.clone());
                    const_polys.push((vid, val, norm_cofs));
                }
            }
        }
        if out.len() == prev_len {
            break;
        }
    }
    out
}

// ============================================================================
// Exact Rational LLL Lattice Basis Reduction (Cryptanalysis & Diophantine)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LllResult {
    pub reduced_basis: Vec<Vec<i64>>,
    pub transform: Vec<Vec<i64>>,
    pub shortest_vector: Vec<i64>,
    pub shortest_norm_sq: i128,
    pub original_min_norm_sq: i128,
    pub exact_transform_verified: bool,
    pub swaps: usize,
}

fn dot_rat(a: &[BigRat], b: &[BigRat]) -> BigRat {
    let mut acc = BigRat::zero();
    for (x, y) in a.iter().zip(b.iter()) {
        acc = acc + x.clone() * y.clone();
    }
    acc
}

fn round_nearest_int(r: &BigRat) -> BigInt {
    // Round `r = num / den` to nearest integer: floor(r + 1/2)
    let half = BigRat::from_frac(1, 2).unwrap();
    let shifted = r.clone() + half;
    let neg = shifted.is_neg();
    let (q, rem) = shifted.num().abs().div_rem(shifted.den());
    if !neg {
        BigInt::from_bignat(q, false)
    } else if rem.is_zero() {
        BigInt::from_bignat(q, true)
    } else {
        BigInt::from_bignat(q.add_ref(&axon_proof_kernel::BigNat::one()), true)
    }
}

fn gram_schmidt(basis: &[Vec<BigRat>]) -> (Vec<Vec<BigRat>>, Vec<Vec<BigRat>>, Vec<BigRat>) {
    let n = basis.len();
    let m = basis[0].len();
    let mut ortho: Vec<Vec<BigRat>> = vec![vec![BigRat::zero(); m]; n];
    let mut mu: Vec<Vec<BigRat>> = vec![vec![BigRat::zero(); n]; n];
    let mut norms: Vec<BigRat> = vec![BigRat::zero(); n];

    for i in 0..n {
        let mut v = basis[i].clone();
        for j in 0..i {
            if !norms[j].is_zero() {
                let coeff = (dot_rat(&basis[i], &ortho[j]) / norms[j].clone()).unwrap();
                mu[i][j] = coeff.clone();
                for k in 0..m {
                    v[k] = v[k].clone() - coeff.clone() * ortho[j][k].clone();
                }
            }
        }
        norms[i] = dot_rat(&v, &v);
        ortho[i] = v;
    }
    (ortho, mu, norms)
}

/// Exact Lenstra-Lenstra-Lovasz (LLL) lattice basis reduction (`delta = 3/4`) over `BigRat`.
/// Tracks unimodular integer transform `U` and verifies `B_red == U * B_orig` (`WrongAcc == 0`).
pub fn lll_reduce_exact(basis_i64: &[Vec<i64>]) -> Result<LllResult, String> {
    if basis_i64.is_empty() || basis_i64[0].is_empty() {
        return Err("empty lattice basis".into());
    }
    let n = basis_i64.len();
    let m = basis_i64[0].len();
    if basis_i64.iter().any(|r| r.len() != m) {
        return Err("ragged lattice basis".into());
    }

    let original_min_norm_sq = basis_i64
        .iter()
        .map(|row| row.iter().map(|&x| (x as i128) * (x as i128)).sum::<i128>())
        .min()
        .unwrap_or(0);

    let mut b: Vec<Vec<BigRat>> = basis_i64
        .iter()
        .map(|row| row.iter().map(|&x| BigRat::from_i64(x)).collect())
        .collect();
    let mut u: Vec<Vec<BigInt>> = (0..n)
        .map(|i| (0..n).map(|j| if i == j { BigInt::one() } else { BigInt::zero() }).collect())
        .collect();

    let delta = BigRat::from_frac(3, 4).unwrap();
    let half = BigRat::from_frac(1, 2).unwrap();
    let neg_half = BigRat::from_frac(-1, 2).unwrap();

    let (_, mut mu, mut norms) = gram_schmidt(&b);
    let mut k = 1usize;
    let mut swaps = 0usize;
    let max_iters = 4_000usize;
    let mut iters = 0usize;

    while k < n && iters < max_iters {
        iters += 1;
        // Size reduction
        for j in (0..k).rev() {
            if mu[k][j] > half || mu[k][j] < neg_half {
                let q_int = round_nearest_int(&mu[k][j]);
                let q_rat = BigRat::new(q_int.clone(), BigInt::one()).unwrap();
                for col in 0..m {
                    b[k][col] = b[k][col].clone() - q_rat.clone() * b[j][col].clone();
                }
                for col in 0..n {
                    u[k][col] = u[k][col].clone() - q_int.clone() * u[j][col].clone();
                }
                let (_, new_mu, new_norms) = gram_schmidt(&b);
                mu = new_mu;
                norms = new_norms;
            }
        }
        // Lovasz condition: norms[k] >= (delta - mu[k][k-1]^2) * norms[k-1]
        let rhs = (delta.clone() - mu[k][k - 1].clone() * mu[k][k - 1].clone()) * norms[k - 1].clone();
        if norms[k] >= rhs {
            k += 1;
        } else {
            b.swap(k, k - 1);
            u.swap(k, k - 1);
            swaps += 1;
            let (_, new_mu, new_norms) = gram_schmidt(&b);
            mu = new_mu;
            norms = new_norms;
            k = k.saturating_sub(1).max(1);
        }
    }

    let reduced_basis: Vec<Vec<i64>> = b
        .iter()
        .map(|row| row.iter().map(|r| r.num().to_i64().unwrap_or(0)).collect())
        .collect();
    let transform: Vec<Vec<i64>> = u
        .iter()
        .map(|row| row.iter().map(|x| x.to_i64().unwrap_or(0)).collect())
        .collect();

    // Verify exact transform `reduced_basis == transform * basis_i64`!
    let mut exact_ok = true;
    for i in 0..n {
        for col in 0..m {
            let mut sum = 0i128;
            for j in 0..n {
                sum += (transform[i][j] as i128) * (basis_i64[j][col] as i128);
            }
            if sum != reduced_basis[i][col] as i128 {
                exact_ok = false;
            }
        }
    }

    let (best_idx, best_norm) = reduced_basis
        .iter()
        .enumerate()
        .map(|(i, row)| (i, row.iter().map(|&x| (x as i128) * (x as i128)).sum::<i128>()))
        .min_by_key(|&(_, norm)| norm)
        .unwrap();

    Ok(LllResult {
        shortest_vector: reduced_basis[best_idx].clone(),
        shortest_norm_sq: best_norm,
        original_min_norm_sq,
        reduced_basis,
        transform,
        exact_transform_verified: exact_ok,
        swaps,
    })
}

/// Defensive Cryptanalysis Demo (`O4` LLL):
/// Given public weights `w_0..w_{n-1}` and target sum `S` of a low-density subset-sum/knapsack
/// instance, uses Lagarias-Odlyzko / Coster LLL reduction to check if a short `{0,1}` solution
/// witness can be recovered (proving parameter weakness!).
pub fn lll_probe_knapsack_weakness(weights: &[i64], target: i64) -> Option<Vec<u8>> {
    let n = weights.len();
    if n == 0 || n > 12 {
        return None;
    }
    let scale = 2i64.max((n as i64) + 1);
    let mut basis = vec![vec![0i64; n + 1]; n + 1];
    for i in 0..n {
        basis[i][i] = 2;
        basis[i][n] = scale * weights[i];
    }
    for j in 0..n {
        basis[n][j] = 1;
    }
    basis[n][n] = scale * target;

    let res = lll_reduce_exact(&basis).ok()?;
    if !res.exact_transform_verified {
        return None;
    }
    for row in &res.reduced_basis {
        if row[n] != 0 {
            continue;
        }
        // Check if every entry in 0..n is +/- 1 (corresponding to bit in {0, 1})
        if row[..n].iter().all(|&x| x == 1 || x == -1) {
            for sign in [1i64, -1i64] {
                let bits: Vec<u8> = row[..n]
                    .iter()
                    .map(|&x| if x * sign == -1 { 1 } else { 0 })
                    .collect();
                let sum: i64 = bits
                    .iter()
                    .zip(weights.iter())
                    .map(|(&b, &w)| (b as i64) * w)
                    .sum();
                if sum == target {
                    return Some(bits);
                }
            }
        }
    }
    None
}

/// Extended Euclidean Bezout witness: returns `(g, u, v)` with `a * u + b * v == g` and `g >= 0`.
pub fn bezout_witness(a: i128, b: i128) -> (i128, i128, i128) {
    let (mut old_r, mut r) = (a, b);
    let (mut old_s, mut s) = (1i128, 0i128);
    let (mut old_t, mut t) = (0i128, 1i128);
    while r != 0 {
        let q = old_r / r;
        let nr = old_r - q * r;
        old_r = r;
        r = nr;
        let ns = old_s - q * s;
        old_s = s;
        s = ns;
        let nt = old_t - q * t;
        old_t = t;
        t = nt;
    }
    if old_r < 0 {
        (-old_r, -old_s, -old_t)
    } else {
        (old_r, old_s, old_t)
    }
}
