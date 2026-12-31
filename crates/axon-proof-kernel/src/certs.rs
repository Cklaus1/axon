//! Layer-0 Zero-Solver Certificate Checkers (`P-I1`, `P-I12`):
//!   - **C1 (`check_lrat`)**: Linear-time LRAT SAT/combinatorial refutation verifier.
//!   - **C2 (`check_sos_farkas`)**: Exact `BigRat` multivariate polynomial SOS + Farkas verifier.
//!   - **C3 (`check_poly_cofactor`)**: Exact `BigRat` / `F_p` polynomial ideal-membership cofactor verifier.
//!
//! All heavy GPU/SIMD oracles (`O1–O4`) are 100% untrusted; only certificates
//! independently re-verified here can be promoted to `PROVED`.

use crate::bigint::{BigInt, BigNat, BigRat};
use crate::expr::FxHashMap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};

// ============================================================================
// C1: LRAT SAT Proof Checker (~150 LOC, linear-time unit propagation + RAT)
// ============================================================================

/// A signed DIMACS literal (`+v` for positive, `-v` for negated; `v >= 1`).
pub type Lit = i32;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LratStep {
    /// Add clause `id` with `literals` proved via RUP `rup_hints` (and optional RAT `rat_hints`).
    /// For RAT steps, `rat_hints` maps each resolution clause ID (containing `-pivot`) to its RUP hints.
    Add {
        id: u64,
        literals: Vec<Lit>,
        rup_hints: Vec<u64>,
        #[serde(default)]
        rat_hints: Vec<(u64, Vec<u64>)>,
    },
    /// Delete clause IDs from the active clause database.
    Delete { ids: Vec<u64> },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LratProof {
    /// Initial CNF clauses indexed by 1-based clause ID.
    pub initial_clauses: Vec<(u64, Vec<Lit>)>,
    pub steps: Vec<LratStep>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CertCheckReceipt {
    pub checker: String,
    pub valid: bool,
    pub digest: String,
    pub steps_checked: usize,
    pub error: Option<String>,
}

struct Sha256Writer<'a>(&'a mut Sha256);

impl std::io::Write for Sha256Writer<'_> {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }
    #[inline]
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn digest_json<T: Serialize>(tag: &str, v: &T) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut h = Sha256::new();
    h.update(tag.as_bytes());
    h.update([0]);
    let _ = serde_json::to_writer(Sha256Writer(&mut h), v);
    let out = h.finalize();
    let mut s = String::with_capacity(64);
    for b in out {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

/// Verify an LRAT refutation proof (`C1`).
/// Returns `valid == true` iff every step is sound (RUP or RAT) and the empty
/// clause `[]` is explicitly derived.
pub fn check_lrat(proof: &LratProof) -> CertCheckReceipt {
    let digest = digest_json("axon.cert.lrat/1", proof);
    let mut db: FxHashMap<u64, Vec<Lit>> = FxHashMap::default();
    for (id, cl) in &proof.initial_clauses {
        if *id == 0 {
            return CertCheckReceipt {
                checker: "C1:LRAT".into(),
                valid: false,
                digest,
                steps_checked: 0,
                error: Some("clause id 0 is forbidden".into()),
            };
        }
        if cl.iter().any(|&l| l == 0 || l == i32::MIN) {
            return CertCheckReceipt {
                checker: "C1:LRAT".into(),
                valid: false,
                digest,
                steps_checked: 0,
                error: Some(format!("clause {id} contains forbidden literal 0 or i32::MIN")),
            };
        }
        db.insert(*id, cl.clone());
    }

    let mut derived_empty = false;
    let mut steps_checked = 0usize;

    for step in &proof.steps {
        steps_checked += 1;
        match step {
            LratStep::Delete { ids } => {
                for id in ids {
                    db.remove(id);
                }
            }
            LratStep::Add { id, literals, rup_hints, rat_hints } => {
                if *id == 0 || db.contains_key(id) {
                    return CertCheckReceipt {
                        checker: "C1:LRAT".into(),
                        valid: false,
                        digest,
                        steps_checked,
                        error: Some(format!("invalid or duplicate clause id {id}")),
                    };
                }
                if literals.iter().any(|&l| l == 0 || l == i32::MIN) {
                    return CertCheckReceipt {
                        checker: "C1:LRAT".into(),
                        valid: false,
                        digest,
                        steps_checked,
                        error: Some(format!("step {id} contains forbidden literal 0 or i32::MIN")),
                    };
                }
                // Check RUP: assume negation of all literals in `literals` (set them false)
                let mut falsified: HashSet<Lit> = HashSet::new();
                for &l in literals {
                    falsified.insert(l);
                }

                let rup_ok = verify_rup_hints(&db, &mut falsified, rup_hints);
                if !rup_ok {
                    // If RUP failed, check RAT on pivot = literals[0] (must be non-empty).
                    let Some(&pivot) = literals.first() else {
                        return CertCheckReceipt {
                            checker: "C1:LRAT".into(),
                            valid: false,
                            digest,
                            steps_checked,
                            error: Some(format!("empty clause {id} failed RUP verification")),
                        };
                    };
                    if rat_hints.is_empty() {
                        return CertCheckReceipt {
                            checker: "C1:LRAT".into(),
                            valid: false,
                            digest,
                            steps_checked,
                            error: Some(format!("clause {id} failed RUP and provided no RAT hints")),
                        };
                    }
                    // Every active clause containing `-pivot` must be accounted for in `rat_hints`.
                    let neg_pivot = -pivot;
                    let rat_map: FxHashMap<u64, &Vec<u64>> =
                        rat_hints.iter().map(|(cid, hs)| (*cid, hs)).collect();
                    for (&cid, cl) in &db {
                        if !cl.contains(&neg_pivot) {
                            continue;
                        }
                        let Some(hints) = rat_map.get(&cid) else {
                            return CertCheckReceipt {
                                checker: "C1:LRAT".into(),
                                valid: false,
                                digest,
                                steps_checked,
                                error: Some(format!(
                                    "RAT clause {id} missing hint for resolution clause {cid}"
                                )),
                            };
                        };
                        let mut branch_false = falsified.clone();
                        let mut taut = false;
                        for &l in cl {
                            if l == neg_pivot {
                                continue;
                            }
                            if branch_false.contains(&(-l)) {
                                taut = true;
                                break;
                            }
                            branch_false.insert(l);
                        }
                        if !taut && !verify_rup_hints(&db, &mut branch_false, hints) {
                            return CertCheckReceipt {
                                checker: "C1:LRAT".into(),
                                valid: false,
                                digest,
                                steps_checked,
                                error: Some(format!(
                                    "RAT resolvent of clause {id} with {cid} failed RUP"
                                )),
                            };
                        }
                    }
                }

                if literals.is_empty() {
                    derived_empty = true;
                }
                db.insert(*id, literals.clone());
            }
        }
    }

    if !derived_empty {
        return CertCheckReceipt {
            checker: "C1:LRAT".into(),
            valid: false,
            digest,
            steps_checked,
            error: Some("LRAT proof did not derive the empty clause".into()),
        };
    }

    CertCheckReceipt {
        checker: "C1:LRAT".into(),
        valid: true,
        digest,
        steps_checked,
        error: None,
    }
}

/// Propagate `hints` against `falsified` (literals known false); returns true iff a conflict is derived.
fn verify_rup_hints(db: &FxHashMap<u64, Vec<Lit>>, falsified: &mut HashSet<Lit>, hints: &[u64]) -> bool {
    for &hid in hints {
        let Some(cl) = db.get(&hid) else {
            return false;
        };
        let mut unit: Option<Lit> = None;
        let mut satisfied = false;
        let mut unassigned_count = 0usize;
        for &l in cl {
            if falsified.contains(&(-l)) {
                satisfied = true;
                break;
            }
            if !falsified.contains(&l) {
                unit = Some(l);
                unassigned_count += 1;
                if unassigned_count > 1 {
                    return false; // Hint clause is not unit or conflict!
                }
            }
        }
        if satisfied {
            continue;
        }
        if unassigned_count == 0 {
            return true; // Conflict derived!
        }
        if let Some(u) = unit {
            // `u` must be true -> `-u` is falsified.
            falsified.insert(-u);
        }
    }
    false
}

// ============================================================================
// Exact Sparse Multivariate Polynomial over BigRat (for C2 & C3)
// ============================================================================

/// Monomial represented as sorted `(var_index, exponent)` with `exponent > 0`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default, Serialize, Deserialize)]
pub struct Monomial(pub Vec<(u16, u16)>);

impl Monomial {
    pub fn one() -> Self {
        Self(Vec::new())
    }
    pub fn var(v: u16, exp: u16) -> Self {
        if exp == 0 {
            Self::one()
        } else {
            Self(vec![(v, exp)])
        }
    }
    pub fn canonical(mut pairs: Vec<(u16, u16)>) -> Self {
        pairs.sort_by_key(|&(v, _)| v);
        let mut out: Vec<(u16, u16)> = Vec::new();
        for (v, e) in pairs {
            if e == 0 {
                continue;
            }
            if let Some(last) = out.last_mut() {
                if last.0 == v {
                    last.1 = last.1.saturating_add(e);
                    continue;
                }
            }
            out.push((v, e));
        }
        Self(out)
    }
    pub fn mul(&self, other: &Self) -> Self {
        // Single-allocation 2-pointer sorted merge (both inputs canonical/sorted).
        let mut out = Vec::with_capacity(self.0.len() + other.0.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.0.len() && j < other.0.len() {
            let (a, b) = (self.0[i], other.0[j]);
            if a.0 < b.0 { out.push(a); i+=1; }
            else if a.0 > b.0 { out.push(b); j+=1; }
            else { out.push((a.0, a.1.saturating_add(b.1))); i+=1; j+=1; }
        }
        out.extend_from_slice(&self.0[i..]); out.extend_from_slice(&other.0[j..]);
        Monomial(out)
    }
    pub fn degree(&self) -> u32 {
        self.0.iter().map(|&(_, e)| e as u32).sum()
    }
}

/// Exact sparse multivariate polynomial over `BigRat`.
#[derive(Clone, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub struct Poly {
    pub terms: BTreeMap<Monomial, BigRat>,
}

impl Poly {
    pub fn zero() -> Self {
        Self { terms: BTreeMap::new() }
    }
    pub fn constant(c: BigRat) -> Self {
        let mut p = Self::zero();
        if !c.is_zero() {
            p.terms.insert(Monomial::one(), c);
        }
        p
    }
    pub fn from_i64(c: i64) -> Self {
        Self::constant(BigRat::from_i64(c))
    }
    pub fn var(v: u16) -> Self {
        let mut p = Self::zero();
        p.terms.insert(Monomial::var(v, 1), BigRat::one());
        p
    }
    pub fn add_term(&mut self, m: Monomial, c: BigRat) {
        if c.is_zero() {
            return;
        }
        match self.terms.entry(m) {
            std::collections::btree_map::Entry::Occupied(mut e) => {
                let next = e.get().clone() + c;
                if next.is_zero() { e.remove(); } else { e.insert(next); }
            }
            std::collections::btree_map::Entry::Vacant(e) => { if !c.is_zero() { e.insert(c); } }
        }
    }
    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }
    pub fn add(&self, other: &Self) -> Self {
        let mut out = self.clone();
        for (m, c) in &other.terms {
            out.add_term(m.clone(), c.clone());
        }
        out
    }
    pub fn sub(&self, other: &Self) -> Self {
        let mut out = self.clone();
        for (m, c) in &other.terms {
            out.add_term(m.clone(), -c.clone());
        }
        out
    }
    pub fn scale(&self, s: &BigRat) -> Self {
        if s.is_zero() {
            return Self::zero();
        }
        let mut out = Self::zero();
        for (m, c) in &self.terms {
            out.add_term(m.clone(), c.clone() * s.clone());
        }
        out
    }
    pub fn mul(&self, other: &Self) -> Self {
        let mut out = Self::zero();
        for (m1, c1) in &self.terms {
            for (m2, c2) in &other.terms {
                out.add_term(m1.mul(m2), c1.clone() * c2.clone());
            }
        }
        out
    }
    pub fn square(&self) -> Self {
        self.mul(self)
    }
    /// In-place `self += w * other` without allocating an intermediate `Poly`.
    pub fn add_scaled(&mut self, other: &Self, w: &BigRat) {
        if w.is_zero() {
            return;
        }
        for (m, c) in &other.terms {
            self.add_term(m.clone(), c.clone() * w.clone());
        }
    }
    /// In-place `self += w * q^2` exploiting symmetry `(i < j)` with zero intermediate `Poly`.
    pub fn add_scaled_square(&mut self, w: &BigRat, q: &Self) {
        if w.is_zero() || q.terms.is_empty() {
            return;
        }
        let entries: Vec<(&Monomial, &BigRat)> = q.terms.iter().collect();
        let two_w = w.clone() + w.clone();
        for i in 0..entries.len() {
            let (m1, c1) = entries[i];
            let diag = c1.clone() * c1.clone() * w.clone();
            self.add_term(m1.mul(m1), diag);
            for j in (i + 1)..entries.len() {
                let (m2, c2) = entries[j];
                let cross = c1.clone() * c2.clone() * two_w.clone();
                self.add_term(m1.mul(m2), cross);
            }
        }
    }
    /// Reduce integer coefficients modulo prime `p` (requires all denominators == 1).
    pub fn mod_prime(&self, p: u64) -> Result<Self, String> {
        if p < 2 {
            return Err("modulus must be >= 2".into());
        }
        let pm = BigNat::from_u64(p);
        let pi = BigInt::from_bignat(pm.clone(), false);
        let mut out = Self::zero();
        for (m, c) in &self.terms {
            if !c.den().is_one() {
                return Err("non-integer coefficient under modular polynomial check".into());
            }
            let (_, r) = c.num().abs().div_rem(&pm);
            let mut rem = BigInt::from_bignat(r, false);
            if c.num().is_neg() && !rem.is_zero() {
                rem = pi.clone() - rem;
            }
            let coeff = BigRat::new(rem, BigInt::one())?;
            out.add_term(m.clone(), coeff);
        }
        Ok(out)
    }
}

// ============================================================================
// C2: Exact Q Sum-of-Squares & Farkas Certificate Checker
// ============================================================================

/// Proves `target(x) >= 0` whenever every hypothesis `h_i(x) >= 0`, by exhibiting:
///   `target(x) == const_nonneg + sum_i (c_i * h_i(x)) + sum_j (w_j * q_j(x)^2)`
/// with `const_nonneg >= 0`, every `c_i >= 0`, and every `w_j >= 0` in exact `BigRat`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SosFarkasCert {
    pub target: Poly,
    pub hypotheses: Vec<Poly>,
    pub hyp_weights: Vec<BigRat>,
    pub sos_terms: Vec<(BigRat, Poly)>,
    pub const_nonneg: BigRat,
}

/// Independently verify an exact rational SOS / Farkas inequality certificate (`C2`).
pub fn check_sos_farkas(cert: &SosFarkasCert) -> CertCheckReceipt {
    let digest = digest_json("axon.cert.sos_farkas/1", cert);
    if cert.hypotheses.len() != cert.hyp_weights.len() {
        return CertCheckReceipt {
            checker: "C2:SOS_FARKAS".into(),
            valid: false,
            digest,
            steps_checked: 0,
            error: Some("hypotheses and hyp_weights length mismatch".into()),
        };
    }
    if cert.const_nonneg.is_neg() {
        return CertCheckReceipt {
            checker: "C2:SOS_FARKAS".into(),
            valid: false,
            digest,
            steps_checked: 0,
            error: Some("const_nonneg must be >= 0".into()),
        };
    }
    let mut rhs = Poly::constant(cert.const_nonneg.clone());
    let mut steps = 1usize;

    for (idx, (h, w)) in cert.hypotheses.iter().zip(cert.hyp_weights.iter()).enumerate() {
        if w.is_neg() {
            return CertCheckReceipt {
                checker: "C2:SOS_FARKAS".into(),
                valid: false,
                digest,
                steps_checked: steps,
                error: Some(format!("hypothesis weight {idx} is negative: {w}")),
            };
        }
        rhs.add_scaled(h, w);
        steps += 1;
    }

    for (idx, (w, q)) in cert.sos_terms.iter().enumerate() {
        if w.is_neg() {
            return CertCheckReceipt {
                checker: "C2:SOS_FARKAS".into(),
                valid: false,
                digest,
                steps_checked: steps,
                error: Some(format!("SOS weight {idx} is negative: {w}")),
            };
        }
        rhs.add_scaled_square(w, q);
        steps += 1;
    }

    if cert.target != rhs {
        let diff = cert.target.sub(&rhs);
        return CertCheckReceipt {
            checker: "C2:SOS_FARKAS".into(),
            valid: false,
            digest,
            steps_checked: steps,
            error: Some(format!(
                "exact polynomial identity mismatch ({} nonzero residual monomials)",
                diff.terms.len()
            )),
        };
    }

    CertCheckReceipt {
        checker: "C2:SOS_FARKAS".into(),
        valid: true,
        digest,
        steps_checked: steps,
        error: None,
    }
}

// ============================================================================
// C3: Exact Polynomial Cofactor / Ideal Membership Checker
// ============================================================================

/// Proves `target(x) == sum_i a_i(x) * g_i(x)` in `Q[x]` (or `F_p[x]` when `mod_p = Some(p)`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolyCofactorCert {
    pub target: Poly,
    pub generators: Vec<Poly>,
    pub cofactors: Vec<Poly>,
    pub mod_p: Option<u64>,
}

/// Independently verify an exact polynomial cofactor / ideal membership identity (`C3`).
pub fn check_poly_cofactor(cert: &PolyCofactorCert) -> CertCheckReceipt {
    let digest = digest_json("axon.cert.poly_cofactor/1", cert);
    if cert.generators.len() != cert.cofactors.len() {
        return CertCheckReceipt {
            checker: "C3:POLY_COFACTOR".into(),
            valid: false,
            digest,
            steps_checked: 0,
            error: Some("generators and cofactors length mismatch".into()),
        };
    }
    let mut sum = Poly::zero();
    let mut steps = 0usize;
    for (g, a) in cert.generators.iter().zip(cert.cofactors.iter()) {
        sum = sum.add(&a.mul(g));
        steps += 1;
    }
    let diff = cert.target.sub(&sum);
    let residual = match cert.mod_p {
        Some(p) => match diff.mod_prime(p) {
            Ok(r) => r,
            Err(e) => {
                return CertCheckReceipt {
                    checker: "C3:POLY_COFACTOR".into(),
                    valid: false,
                    digest,
                    steps_checked: steps,
                    error: Some(e),
                };
            }
        },
        None => diff,
    };
    if !residual.is_zero() {
        return CertCheckReceipt {
            checker: "C3:POLY_COFACTOR".into(),
            valid: false,
            digest,
            steps_checked: steps,
            error: Some(format!(
                "cofactor identity mismatch ({} nonzero residual monomials)",
                residual.terms.len()
            )),
        };
    }
    CertCheckReceipt {
        checker: "C3:POLY_COFACTOR".into(),
        valid: true,
        digest,
        steps_checked: steps,
        error: None,
    }
}
