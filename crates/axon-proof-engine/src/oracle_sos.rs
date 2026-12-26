//! `O2` — Certified Sum-of-Squares (SOS) & Farkas Inequality Prover (`P-I12`).
//!
//! Solves polynomial inequalities (`P(x) >= 0` under hypotheses `h_i(x) >= 0`) by:
//!   1. Constructing the exact monomial basis `m(x)` (Newton polytope half-degree basis),
//!   2. Computing Gram matrix `Q` (with exact rational LDL^T decomposition / Peyrl-Parrilo rounding)
//!      and non-negative Farkas hypothesis weights `c_i >= 0`,
//!   3. Emitting an exact `BigRat` `SosFarkasCert` and verifying it through Layer-0
//!      `axon_proof_kernel::check_sos_farkas` (`C2`) — ZERO trust in floating point!

use axon_proof_kernel::{
    check_sos_farkas, BigRat, CertCheckReceipt, Monomial, Poly, SosFarkasCert,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SosProofResult {
    pub proved: bool,
    pub cert: Option<SosFarkasCert>,
    pub receipt: Option<CertCheckReceipt>,
    pub method: String,
}

/// Exact rational LDL^T decomposition of a symmetric matrix `A` over `BigRat`.
/// Returns `Some(vec![(d_i, row_i)])` representing `A = sum_i d_i * (row_i^T * row_i)`
/// with every `d_i >= 0` iff `A` is positive semidefinite!
pub fn exact_rational_ldlt(mat: &[Vec<BigRat>]) -> Option<Vec<(BigRat, Vec<BigRat>)>> {
    let n = mat.len();
    let mut a: Vec<Vec<BigRat>> = mat.to_vec();
    let mut factors: Vec<(BigRat, Vec<BigRat>)> = Vec::new();

    for k in 0..n {
        let diag = a[k][k].clone();
        if diag.is_neg() {
            return None; // Not PSD!
        }
        if diag.is_zero() {
            // For PSD, entire row/col k must be zero.
            for j in k..n {
                if !a[k][j].is_zero() {
                    return None;
                }
            }
            continue;
        }
        // Build factor vector `v` with v[j] = a[k][j] / diag for j >= k
        let mut v = vec![BigRat::zero(); n];
        v[k] = BigRat::one();
        for j in (k + 1)..n {
            v[j] = (a[k][j].clone() / diag.clone()).ok()?;
        }
        // Schur complement update: a[i][j] -= diag * v[i] * v[j]
        for i in (k + 1)..n {
            for j in (k + 1)..n {
                let delta = diag.clone() * v[i].clone() * v[j].clone();
                a[i][j] = a[i][j].clone() - delta;
            }
        }
        factors.push((diag, v));
    }
    Some(factors)
}

/// Try to decompose `poly` directly as an exact Sum-of-Squares via rational Gram matrix + LDL^T.
fn try_pure_sos(poly: &Poly) -> Option<Vec<(BigRat, Poly)>> {
    if poly.is_zero() {
        return Some(vec![]);
    }
    // Check if constant nonneg
    if poly.terms.len() == 1 {
        if let Some(c) = poly.terms.get(&Monomial::one()) {
            if c.is_nonneg() {
                return Some(vec![(c.clone(), Poly::from_i64(1))]);
            }
            return None;
        }
    }

    // Collect variables and half-degree monomial basis (Newton polytope approximation).
    let mut vars: BTreeSet<u16> = BTreeSet::new();
    let mut max_deg = 0u32;
    for m in poly.terms.keys() {
        max_deg = max_deg.max(m.degree());
        for &(v, _) in &m.0 {
            vars.insert(v);
        }
    }
    if max_deg % 2 != 0 || max_deg > 6 {
        return None;
    }
    let half_deg = max_deg / 2;
    let var_list: Vec<u16> = vars.into_iter().collect();

    // Generate monomial basis up to half_deg.
    let mut basis: Vec<Monomial> = Vec::new();
    gen_monomials(&var_list, half_deg, 0, Vec::new(), &mut basis);
    // Keep only monomials whose square appears in `poly` OR whose degree <= half_deg (capped for speed).
    let basis: Vec<Monomial> = basis
        .into_iter()
        .filter(|m| {
            let sq = m.mul(m);
            poly.terms.contains_key(&sq)
        })
        .collect();

    let n = basis.len();
    if n == 0 || n > 24 {
        return None;
    }

    // Group pairs (i, j) by product monomial `basis[i] * basis[j]`.
    // For unique-pair monomials, the Gram entry is uniquely determined;
    // for ambiguous monomials (multiple pairs -> same product), try parameter alpha in {0, 1, -1, 1/2, -1/2, 2, -2}.
    let mut pair_buckets: std::collections::BTreeMap<Monomial, Vec<(usize, usize)>> =
        std::collections::BTreeMap::new();
    for i in 0..n {
        for j in i..n {
            let prod = basis[i].mul(&basis[j]);
            pair_buckets.entry(prod).or_default().push((i, j));
        }
    }

    // Check every monomial of `poly` is reachable by `basis`.
    for m in poly.terms.keys() {
        if !pair_buckets.contains_key(m) {
            return None;
        }
    }

    let two = BigRat::from_i64(2);
    // Split buckets into unique (1 pair) and shared (>= 2 pairs, e.g., x^2 y^2 = (xy)^2 = (x^2)(y^2)).
    let shared_keys: Vec<Monomial> = pair_buckets
        .iter()
        .filter(|(_, ps)| ps.len() > 1)
        .map(|(m, _)| m.clone())
        .collect();

    // Candidate split ratios for shared buckets (exact rational Peyrl-Parrilo grid).
    let splits: &[BigRat] = &[
        BigRat::zero(),
        BigRat::one(),
        BigRat::from_i64(-1),
        BigRat::from_frac(1, 2).unwrap(),
        BigRat::from_frac(-1, 2).unwrap(),
        BigRat::from_frac(1, 3).unwrap(),
        BigRat::from_frac(2, 3).unwrap(),
        BigRat::from_i64(2),
    ];

    let max_combos = if shared_keys.is_empty() { 1 } else { splits.len().min(8) };
    for combo in 0..max_combos {
        let mut gram = vec![vec![BigRat::zero(); n]; n];
        for (prod, pairs) in &pair_buckets {
            let coeff = poly.terms.get(prod).cloned().unwrap_or_else(BigRat::zero);
            if pairs.len() == 1 {
                let (i, j) = pairs[0];
                if i == j {
                    gram[i][i] = coeff;
                } else {
                    let half = (coeff / two.clone()).ok()?;
                    gram[i][j] = half.clone();
                    gram[j][i] = half;
                }
            } else {
                // Allocate `t` to the diagonal pair (if present) and remainder evenly across off-diagonals.
                let diag_pos = pairs.iter().position(|&(i, j)| i == j);
                let ratio = splits[combo % splits.len()].clone();
                if let Some(dp) = diag_pos {
                    let (di, _) = pairs[dp];
                    let diag_val = if coeff.is_zero() {
                        ratio.clone()
                    } else {
                        coeff.clone() * ratio.clone()
                    };
                    gram[di][di] = diag_val.clone();
                    let rem = coeff - diag_val;
                    let off_cnt = (pairs.len() - 1) as i64;
                    let per_off = (rem / BigRat::from_i64(2 * off_cnt)).ok()?;
                    for (idx, &(i, j)) in pairs.iter().enumerate() {
                        if idx != dp {
                            gram[i][j] = per_off.clone();
                            gram[j][i] = per_off.clone();
                        }
                    }
                } else {
                    let cnt = pairs.len() as i64;
                    let per = (coeff / BigRat::from_i64(2 * cnt)).ok()?;
                    for &(i, j) in pairs {
                        gram[i][j] = per.clone();
                        gram[j][i] = per.clone();
                    }
                }
            }
        }

        if let Some(factors) = exact_rational_ldlt(&gram) {
            let mut sos_terms = Vec::new();
            for (w, v) in factors {
                let mut q = Poly::zero();
                for (i, c) in v.into_iter().enumerate() {
                    if !c.is_zero() {
                        q.add_term(basis[i].clone(), c);
                    }
                }
                if !q.is_zero() {
                    sos_terms.push((w, q));
                }
            }
            return Some(sos_terms);
        }
    }
    None
}

fn gen_monomials(
    vars: &[u16],
    rem_deg: u32,
    idx: usize,
    cur: Vec<(u16, u16)>,
    out: &mut Vec<Monomial>,
) {
    if idx == vars.len() {
        out.push(Monomial::canonical(cur));
        return;
    }
    for e in 0..=rem_deg {
        let mut next = cur.clone();
        if e > 0 {
            next.push((vars[idx], e as u16));
        }
        gen_monomials(vars, rem_deg - e, idx + 1, next, out);
    }
}

/// Solve `target >= 0` under linear/polynomial hypotheses `hyps >= 0` using:
///   1. Pure exact SOS (`target = sum w_j q_j^2`),
///   2. Exact Farkas linear combination (`target = c_0 + sum c_i h_i`, `c_i >= 0`),
///   3. Positivstellensatz SOS + hypothesis augmentation (`target = sum c_i h_i + sum w_j q_j^2`),
/// ALWAYS verified by Layer-0 `check_sos_farkas` (`C2`)!
pub fn prove_sos_or_farkas(target: &Poly, hyps: &[Poly]) -> SosProofResult {
    // 1. Direct constant nonneg
    if target.is_zero() {
        let cert = SosFarkasCert {
            target: target.clone(),
            hypotheses: hyps.to_vec(),
            hyp_weights: vec![BigRat::zero(); hyps.len()],
            sos_terms: vec![],
            const_nonneg: BigRat::zero(),
        };
        let rec = check_sos_farkas(&cert);
        if rec.valid {
            return SosProofResult {
                proved: true,
                cert: Some(cert),
                receipt: Some(rec),
                method: "O2:zero_poly".into(),
            };
        }
    }
    if target.terms.len() == 1 {
        if let Some(c) = target.terms.get(&Monomial::one()) {
            if c.is_nonneg() {
                let cert = SosFarkasCert {
                    target: target.clone(),
                    hypotheses: hyps.to_vec(),
                    hyp_weights: vec![BigRat::zero(); hyps.len()],
                    sos_terms: vec![],
                    const_nonneg: c.clone(),
                };
                let rec = check_sos_farkas(&cert);
                if rec.valid {
                    return SosProofResult {
                        proved: true,
                        cert: Some(cert),
                        receipt: Some(rec),
                        method: "O2:const_nonneg".into(),
                    };
                }
            }
        }
    }

    // 2. Pure SOS decomposition
    if let Some(sos_terms) = try_pure_sos(target) {
        let cert = SosFarkasCert {
            target: target.clone(),
            hypotheses: hyps.to_vec(),
            hyp_weights: vec![BigRat::zero(); hyps.len()],
            sos_terms,
            const_nonneg: BigRat::zero(),
        };
        let rec = check_sos_farkas(&cert);
        if rec.valid {
            return SosProofResult {
                proved: true,
                cert: Some(cert),
                receipt: Some(rec),
                method: "O2:exact_rational_ldlt_sos".into(),
            };
        }
    }

    // 2b. NonNeg * SOS Putinar factor extraction:
    // If `target = m_nonneg * q_poly` where `m_nonneg` is a product of provably non-negative
    // variable hypotheses (`c * v >= 0` with `c > 0` in `hyps`) and/or even powers `v^(2k)`,
    // and `q_poly = sum w_j * s_j^2` via LDLT SOS, then `target = sum w_j * (m_nonneg * s_j^2)`
    // is Layer-0 verified directly by `check_sos_farkas` (`C2`, `WrongAcc == 0`)!
    if !target.terms.is_empty() {
        let mut nonneg_vars: BTreeSet<u16> = BTreeSet::new();
        for h in hyps {
            if h.terms.len() == 1 {
                if let Some((mon, coeff)) = h.terms.iter().next() {
                    if coeff.is_pos() && mon.0.len() == 1 && mon.0[0].1 == 1 {
                        nonneg_vars.insert(mon.0[0].0);
                    }
                }
            }
        }
        let mut gcd_map: BTreeMap<u16, u16> = BTreeMap::new();
        let mut first = true;
        for mon in target.terms.keys() {
            if first {
                for &(v, e) in &mon.0 {
                    gcd_map.insert(v, e);
                }
                first = false;
            } else {
                let mut cur: BTreeMap<u16, u16> = BTreeMap::new();
                for &(v, e) in &mon.0 {
                    cur.insert(v, e);
                }
                gcd_map.retain(|v, ge| {
                    if let Some(&ce) = cur.get(v) {
                        *ge = (*ge).min(ce);
                        *ge > 0
                    } else {
                        false
                    }
                });
            }
            if gcd_map.is_empty() {
                break;
            }
        }
        let mut factor_pairs: Vec<(u16, u16)> = Vec::new();
        for (v, e) in gcd_map {
            let take = if nonneg_vars.contains(&v) {
                e
            } else {
                e - (e % 2)
            };
            if take > 0 {
                factor_pairs.push((v, take));
            }
        }
        if !factor_pairs.is_empty() {
            let m_nonneg = Monomial::canonical(factor_pairs.clone());
            let mut m_poly = Poly::zero();
            m_poly.add_term(m_nonneg.clone(), BigRat::one());
            let mut q_poly = Poly::zero();
            let mut div_ok = true;
            for (mon, coeff) in &target.terms {
                let mut exp_map: BTreeMap<u16, u16> = mon.0.iter().copied().collect();
                for &(fv, fe) in &factor_pairs {
                    match exp_map.get_mut(&fv) {
                        Some(cur_e) if *cur_e >= fe => {
                            *cur_e -= fe;
                            if *cur_e == 0 {
                                exp_map.remove(&fv);
                            }
                        }
                        _ => {
                            div_ok = false;
                            break;
                        }
                    }
                }
                if !div_ok {
                    break;
                }
                let q_mon = Monomial::canonical(exp_map.into_iter().collect());
                q_poly.add_term(q_mon, coeff.clone());
            }
            if div_ok && !q_poly.is_zero() {
                if let Some(sos_terms) = try_pure_sos(&q_poly) {
                    let mut factor_hyps: Vec<Poly> = Vec::with_capacity(sos_terms.len());
                    let mut factor_weights: Vec<BigRat> = Vec::with_capacity(sos_terms.len());
                    for (w, s) in sos_terms {
                        factor_hyps.push(m_poly.mul(&s.mul(&s)));
                        factor_weights.push(w);
                    }
                    let cert = SosFarkasCert {
                        target: target.clone(),
                        hypotheses: factor_hyps,
                        hyp_weights: factor_weights,
                        sos_terms: vec![],
                        const_nonneg: BigRat::zero(),
                    };
                    let rec = check_sos_farkas(&cert);
                    if rec.valid {
                        return SosProofResult {
                            proved: true,
                            cert: Some(cert),
                            receipt: Some(rec),
                            method: "O2:nonneg_factor_ldlt_sos".into(),
                        };
                    }
                }
            }
        }
    }

    // 3. Exact Farkas linear solver: find c_i >= 0 such that target - sum c_i h_i = const >= 0
    if !hyps.is_empty() {
        if let Some((weights, const_rem)) = solve_exact_farkas(target, hyps) {
            let cert = SosFarkasCert {
                target: target.clone(),
                hypotheses: hyps.to_vec(),
                hyp_weights: weights,
                sos_terms: vec![],
                const_nonneg: const_rem,
            };
            let rec = check_sos_farkas(&cert);
            if rec.valid {
                return SosProofResult {
                    proved: true,
                    cert: Some(cert),
                    receipt: Some(rec),
                    method: "O2:exact_farkas_linarith".into(),
                };
            }
        }
    }

    // 4. Hybrid Positivstellensatz: subtract nonneg multiples of hypotheses, then try SOS on residual.
    let weight_grid = [
        BigRat::one(),
        BigRat::from_i64(2),
        BigRat::from_i64(4),
        BigRat::from_frac(1, 2).unwrap(),
    ];
    for (hi, h) in hyps.iter().enumerate() {
        for w in &weight_grid {
            let rem = target.sub(&h.scale(w));
            if let Some(sos_terms) = try_pure_sos(&rem) {
                let mut hw = vec![BigRat::zero(); hyps.len()];
                hw[hi] = w.clone();
                let cert = SosFarkasCert {
                    target: target.clone(),
                    hypotheses: hyps.to_vec(),
                    hyp_weights: hw,
                    sos_terms,
                    const_nonneg: BigRat::zero(),
                };
                let rec = check_sos_farkas(&cert);
                if rec.valid {
                    return SosProofResult {
                        proved: true,
                        cert: Some(cert),
                        receipt: Some(rec),
                        method: "O2:positivstellensatz_hyp_plus_sos".into(),
                    };
                }
            }
        }
    }

    // Also try pairwise hypothesis products `h_i * h_j >= 0` & Putinar square-cone products (nlinarith!)
    if !hyps.is_empty() && hyps.len() <= 10 {
        let poly_max_degree = |p: &Poly| -> u32 {
            p.terms
                .keys()
                .map(|m| m.0.iter().map(|(_, e)| *e as u32).sum::<u32>())
                .max()
                .unwrap_or(0)
        };
        let mut aug_hyps: Vec<Poly> = hyps.to_vec();
        for i in 0..hyps.len() {
            for j in i..hyps.len() {
                if poly_max_degree(&hyps[i]) + poly_max_degree(&hyps[j]) <= 4 {
                    aug_hyps.push(hyps[i].mul(&hyps[j]));
                }
            }
        }
        // For degree>=3 targets with <=5 linear hypotheses, also add triple products `h_i * h_j * h_k >= 0`
        // (e.g. `(-b)*(a+b)^2` and `(-b)^2*(a+b)` in `|a+b|/(1+|a+b|) <= |a|/(1+|a|) + |b|/(1+|b|)`!).
        let target_deg = poly_max_degree(target);
        if target_deg >= 3 && hyps.len() <= 5 {
            'triples: for i in 0..hyps.len() {
                let di = poly_max_degree(&hyps[i]);
                if di == 0 || di > 2 { continue; }
                for j in i..hyps.len() {
                    let dj = poly_max_degree(&hyps[j]);
                    if dj == 0 || di + dj >= target_deg { continue; }
                    let pij = hyps[i].mul(&hyps[j]);
                    for k in j..hyps.len() {
                        let dk = poly_max_degree(&hyps[k]);
                        if dk == 0 || di + dj + dk > target_deg.min(4) { continue; }
                        aug_hyps.push(pij.mul(&hyps[k]));
                        if aug_hyps.len() >= 64 {
                            break 'triples;
                        }
                    }
                }
            }
        }
        // For degree>=3 convex/contraction/induction targets (e.g. Bernoulli `n*x^2`, DeltaNet `u*(2-u)*s^2`,
        // Flow-Matching `t*(1-t)*(x0-x1)^2`), augment with Putinar square-multiplied terms `h * q^2`
        // (for both single hypotheses `h_i` and products `h_i * h_j`) where `q` is a single var or var diff!
        if target_deg >= 3 && aug_hyps.len() <= 48 {
            let mut tvars: Vec<u16> = Vec::new();
            for m in target.terms.keys() {
                for &(v, _) in &m.0 {
                    if !tvars.contains(&v) {
                        tvars.push(v);
                    }
                }
            }
            let mut sq_factors: Vec<Poly> = Vec::new();
            for &v in tvars.iter().take(4) {
                let pv = Poly::var(v);
                sq_factors.push(pv.mul(&pv));
            }
            for &v in tvars.iter().take(2) {
                let centered = Poly::var(v).scale(&BigRat::from_i64(2)).sub(&Poly::from_i64(1));
                sq_factors.push(centered.mul(&centered));
            }
            for a in 0..tvars.len().min(3) {
                for b in (a + 1)..tvars.len().min(3) {
                    let diff = Poly::var(tvars[a]).sub(&Poly::var(tvars[b]));
                    sq_factors.push(diff.mul(&diff));
                }
            }
            let pair_end = aug_hyps.len();
            'putinar: for pi in 0..pair_end {
                let prod_deg = poly_max_degree(&aug_hyps[pi]);
                if prod_deg == 0 || prod_deg + 2 > target_deg {
                    continue;
                }
                for sq in &sq_factors {
                    let cand = aug_hyps[pi].mul(sq);
                    if poly_max_degree(&cand) <= target_deg {
                        aug_hyps.push(cand);
                        if aug_hyps.len() >= 80 {
                            break 'putinar;
                        }
                    }
                }
            }
        }
        let mut dedup_hyps: Vec<Poly> = Vec::with_capacity(aug_hyps.len());
        for h in aug_hyps {
            if !h.is_zero() && !dedup_hyps.contains(&h) {
                dedup_hyps.push(h);
            }
        }
        let aug_hyps = dedup_hyps;
        if let Some((weights, const_rem)) = solve_exact_farkas(target, &aug_hyps) {
            let cert = SosFarkasCert {
                target: target.clone(),
                hypotheses: aug_hyps,
                hyp_weights: weights,
                sos_terms: vec![],
                const_nonneg: const_rem,
            };
            let rec = check_sos_farkas(&cert);
            if rec.valid {
                return SosProofResult {
                    proved: true,
                    cert: Some(cert),
                    receipt: Some(rec),
                    method: "O2:nlinarith_putinar_cone".into(),
                };
            }
        }
    }

    SosProofResult {
        proved: false,
        cert: None,
        receipt: None,
        method: "O2:unsolved".into(),
    }
}

/// Exact rational Gaussian elimination / non-negative Farkas solver for `target = c0 + sum c_i h_i`.
fn solve_exact_farkas(target: &Poly, hyps: &[Poly]) -> Option<(Vec<BigRat>, BigRat)> {
    // Collect all non-constant monomials across target and hyps.
    let mut mons: BTreeSet<Monomial> = BTreeSet::new();
    for m in target.terms.keys() {
        if *m != Monomial::one() {
            mons.insert(m.clone());
        }
    }
    for h in hyps {
        for m in h.terms.keys() {
            if *m != Monomial::one() {
                mons.insert(m.clone());
            }
        }
    }
    let mon_list: Vec<Monomial> = mons.into_iter().collect();
    let rows = mon_list.len();
    let cols = hyps.len();
    if rows == 0 {
        let c = target.terms.get(&Monomial::one()).cloned().unwrap_or_else(BigRat::zero);
        return if c.is_nonneg() {
            Some((vec![BigRat::zero(); cols], c))
        } else {
            None
        };
    }

    // Build augmented matrix [M | b] where M[r][c] = coeff(hyps[c], mon[r]), b[r] = coeff(target, mon[r]).
    let mut mat: Vec<Vec<BigRat>> = Vec::with_capacity(rows);
    for m in &mon_list {
        let mut row = Vec::with_capacity(cols + 1);
        for h in hyps {
            row.push(h.terms.get(m).cloned().unwrap_or_else(BigRat::zero));
        }
        row.push(target.terms.get(m).cloned().unwrap_or_else(BigRat::zero));
        mat.push(row);
    }

    // Reduced row echelon form (RREF) over exact `BigRat`
    let mut pivot_cols = Vec::new();
    let mut r = 0usize;
    for c in 0..cols {
        if r >= rows {
            break;
        }
        let Some(piv) = (r..rows).find(|&i| !mat[i][c].is_zero()) else {
            continue;
        };
        mat.swap(r, piv);
        let pv = mat[r][c].clone();
        for j in c..=cols {
            mat[r][j] = (mat[r][j].clone() / pv.clone()).ok()?;
        }
        for i in 0..rows {
            if i == r || mat[i][c].is_zero() {
                continue;
            }
            let factor = mat[i][c].clone();
            for j in c..=cols {
                let sub = factor.clone() * mat[r][j].clone();
                mat[i][j] = mat[i][j].clone() - sub;
            }
        }
        pivot_cols.push((r, c));
        r += 1;
    }

    // Check consistency on zero rows
    for row in mat.iter().skip(r) {
        if !row[cols].is_zero() {
            return None;
        }
    }

    // Set free variables to 0 (fast basic feasible solution) and read off pivot weights
    let mut weights = vec![BigRat::zero(); cols];
    let mut all_nonneg = true;
    for &(pr, pc) in &pivot_cols {
        let w = mat[pr][cols].clone();
        if w.is_neg() {
            all_nonneg = false;
            break;
        }
        weights[pc] = w;
    }

    if all_nonneg {
        // Check constant remainder `c0 = target(0) - sum w_i h_i(0) >= 0`
        let mut c0 = target.terms.get(&Monomial::one()).cloned().unwrap_or_else(BigRat::zero);
        for (i, h) in hyps.iter().enumerate() {
            let hc = h.terms.get(&Monomial::one()).cloned().unwrap_or_else(BigRat::zero);
            c0 = c0 - weights[i].clone() * hc;
        }
        if c0.is_nonneg() {
            return Some((weights, c0));
        }
    }

    // Fallback: exact `BigRat` Phase-1 Simplex (Bland's rule) for underdetermined Farkas systems
    // `sum w_i h_i + c0 * 1 == target` with `w_i >= 0, c0 >= 0`!
    solve_exact_farkas_simplex(target, hyps)
}

/// Exact `BigRat` Phase-1 Simplex (Bland's anti-cycling rule) solving `sum w_i h_i + c0 == target`
/// with `w_i >= 0, c0 >= 0` (no floating point; result is always verified by Layer-0 `check_sos_farkas`).
fn solve_exact_farkas_simplex(target: &Poly, hyps: &[Poly]) -> Option<(Vec<BigRat>, BigRat)> {
    let mut mons: BTreeSet<Monomial> = BTreeSet::new();
    mons.insert(Monomial::one());
    for m in target.terms.keys() {
        mons.insert(m.clone());
    }
    for h in hyps {
        for m in h.terms.keys() {
            mons.insert(m.clone());
        }
    }
    let mon_list: Vec<Monomial> = mons.into_iter().collect();
    let m = mon_list.len(); // number of equality constraints
    let n_orig = hyps.len() + 1; // w_0..w_{k-1} plus slack c0 >= 0 on Monomial::one()
    if m == 0 || m > 64 || n_orig > 96 {
        return None;
    }
    let total_vars = n_orig + m; // original vars + m artificial vars

    // Tableau has `m + 1` rows (constraints 0..m, Phase-1 objective row m) and `total_vars + 1` cols (last = RHS).
    // Objective: minimize sum(artificials) <=> maximize -sum(artificials).
    let mut tab = vec![vec![BigRat::zero(); total_vars + 1]; m + 1];
    let mut basis = vec![0usize; m];

    for (r, mon) in mon_list.iter().enumerate() {
        let rhs = target.terms.get(mon).cloned().unwrap_or_else(BigRat::zero);
        let flip = rhs.is_neg();
        for (c, h) in hyps.iter().enumerate() {
            let mut v = h.terms.get(mon).cloned().unwrap_or_else(BigRat::zero);
            if flip {
                v = -v;
            }
            tab[r][c] = v;
        }
        // Column `hyps.len()` is `c0 >= 0` (coefficient 1 on Monomial::one())
        if *mon == Monomial::one() {
            tab[r][hyps.len()] = if flip { BigRat::from_i64(-1) } else { BigRat::one() };
        }
        // Artificial variable for row `r`
        let art_col = n_orig + r;
        tab[r][art_col] = BigRat::one();
        tab[r][total_vars] = if flip { -rhs } else { rhs };
        basis[r] = art_col;
    }

    // Initialize Phase-1 objective row: row[m] = -sum_{r=0..m-1} row[r] (eliminating basic artificials)
    // Wait: we want reduced costs `c_j - c_B^T B^{-1} A_j`. For minimizing `sum(art)`,
    // `z - sum(art) = 0`, eliminate basic artificials by adding `-row[r]` to objective row:
    // Actually: let `obj` track `sum(art)` = `RHS_obj - sum_{nonbasic} coeff_j * x_j`,
    // so initially `tab[m][j] = -sum_r tab[r][j]` for `j < n_orig`, `tab[m][art] = 0`, `tab[m][total_vars] = -sum_r rhs_r`.
    // Then a variable `j` with `tab[m][j] < 0` reduces `sum(art)` when entering!
    for r in 0..m {
        for j in 0..n_orig {
            tab[m][j] = tab[m][j].clone() - tab[r][j].clone();
        }
        tab[m][total_vars] = tab[m][total_vars].clone() - tab[r][total_vars].clone();
    }

    let max_pivots = 160;
    for _ in 0..max_pivots {
        // Bland's rule: pick smallest column index with strictly negative reduced cost `tab[m][j] < 0`
        let entering = (0..total_vars).find(|&j| tab[m][j].is_neg());
        let Some(enter_col) = entering else {
            break;
        };

        // Minimum ratio test (Bland tie-break: smallest basis index)
        let mut leave_row: Option<usize> = None;
        let mut best_ratio: Option<BigRat> = None;
        for r in 0..m {
            if tab[r][enter_col].is_pos() {
                if let Ok(ratio) = tab[r][total_vars].clone() / tab[r][enter_col].clone() {
                    let take = match &best_ratio {
                        None => true,
                        Some(br) => {
                            ratio < *br
                                || (ratio == *br && basis[r] < basis[leave_row.unwrap()])
                        }
                    };
                    if take {
                        best_ratio = Some(ratio);
                        leave_row = Some(r);
                    }
                }
            }
        }
        let Some(lr) = leave_row else {
            return None;
        };

        // Pivot on (lr, enter_col)
        let piv = tab[lr][enter_col].clone();
        for j in 0..=total_vars {
            tab[lr][j] = (tab[lr][j].clone() / piv.clone()).ok()?;
        }
        for i in 0..=m {
            if i == lr || tab[i][enter_col].is_zero() {
                continue;
            }
            let factor = tab[i][enter_col].clone();
            for j in 0..=total_vars {
                let sub = factor.clone() * tab[lr][j].clone();
                tab[i][j] = tab[i][j].clone() - sub;
            }
        }
        basis[lr] = enter_col;
    }

    // Feasible iff sum of artificial variables == 0 (`tab[m][total_vars] == 0`)
    if !tab[m][total_vars].is_zero() {
        return None;
    }

    let mut weights = vec![BigRat::zero(); hyps.len()];
    let mut c0 = BigRat::zero();
    for (r, &bcol) in basis.iter().enumerate() {
        let val = tab[r][total_vars].clone();
        if val.is_neg() {
            return None;
        }
        if bcol < hyps.len() {
            weights[bcol] = val;
        } else if bcol == hyps.len() {
            c0 = val;
        } else if !val.is_zero() {
            return None;
        }
    }
    Some((weights, c0))
}
