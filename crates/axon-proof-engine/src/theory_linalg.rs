//! Native Axon Mathlib Theory 4: Exact Rational Linear Algebra (`Matrix m n ℚ`),
//! Determinant, Trace, Frobenius Norm, Exact LDL^T PSD Certification, Gershgorin Spectrum Bounds,
//! Rayleigh Quotient, and Orthogonal / Hadamard / Householder Kernel Verification (`WrongAcc == 0`).

use crate::oracle_sos::exact_rational_ldlt;
use axon_proof_kernel::BigRat;
use serde::{Deserialize, Serialize};

/// Exact dense matrix over `BigRat` (row-major `data[r * cols + c]`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RatMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<BigRat>,
}

impl RatMatrix {
    pub fn new(rows: usize, cols: usize, data: Vec<BigRat>) -> Option<Self> {
        if rows.checked_mul(cols)? != data.len() {
            return None;
        }
        Some(Self { rows, cols, data })
    }

    pub fn from_i64_rows(rows_data: &[&[i64]]) -> Option<Self> {
        let rows = rows_data.len();
        if rows == 0 {
            return Some(Self { rows: 0, cols: 0, data: Vec::new() });
        }
        let cols = rows_data[0].len();
        let mut data = Vec::with_capacity(rows * cols);
        for r in rows_data {
            if r.len() != cols {
                return None;
            }
            for &v in *r {
                data.push(BigRat::from_i64(v));
            }
        }
        Some(Self { rows, cols, data })
    }

    pub fn identity(n: usize) -> Self {
        let mut data = vec![BigRat::zero(); n * n];
        for i in 0..n {
            data[i * n + i] = BigRat::one();
        }
        Self { rows: n, cols: n, data }
    }

    pub fn get(&self, r: usize, c: usize) -> &BigRat {
        &self.data[r * self.cols + c]
    }

    pub fn set(&mut self, r: usize, c: usize, val: BigRat) {
        self.data[r * self.cols + c] = val;
    }

    pub fn transpose(&self) -> Self {
        let mut data = vec![BigRat::zero(); self.rows * self.cols];
        for r in 0..self.rows {
            for c in 0..self.cols {
                data[c * self.rows + r] = self.get(r, c).clone();
            }
        }
        Self { rows: self.cols, cols: self.rows, data }
    }

    pub fn add(&self, other: &Self) -> Option<Self> {
        if self.rows != other.rows || self.cols != other.cols {
            return None;
        }
        let data = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| a.clone() + b.clone())
            .collect();
        Some(Self { rows: self.rows, cols: self.cols, data })
    }

    pub fn sub(&self, other: &Self) -> Option<Self> {
        if self.rows != other.rows || self.cols != other.cols {
            return None;
        }
        let data = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| a.clone() - b.clone())
            .collect();
        Some(Self { rows: self.rows, cols: self.cols, data })
    }

    pub fn scale(&self, s: &BigRat) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|a| a.clone() * s.clone()).collect(),
        }
    }

    pub fn mul(&self, other: &Self) -> Option<Self> {
        if self.cols != other.rows {
            return None;
        }
        let mut data = vec![BigRat::zero(); self.rows * other.cols];
        for r in 0..self.rows {
            for k in 0..self.cols {
                let a = self.get(r, k);
                if a.is_zero() {
                    continue;
                }
                for c in 0..other.cols {
                    let b = other.get(k, c);
                    if !b.is_zero() {
                        let idx = r * other.cols + c;
                        data[idx] = data[idx].clone() + (a.clone() * b.clone());
                    }
                }
            }
        }
        Some(Self { rows: self.rows, cols: other.cols, data })
    }

    pub fn trace(&self) -> Option<BigRat> {
        if self.rows != self.cols {
            return None;
        }
        let mut acc = BigRat::zero();
        for i in 0..self.rows {
            acc = acc + self.get(i, i).clone();
        }
        Some(acc)
    }

    /// Exact squared Frobenius norm `‖A‖_F^2 = ∑_{i,j} a_{ij}^2 = tr(A^T A)`.
    pub fn frobenius_norm_sq(&self) -> BigRat {
        let mut acc = BigRat::zero();
        for v in &self.data {
            acc = acc + (v.clone() * v.clone());
        }
        acc
    }

    pub fn is_symmetric(&self) -> bool {
        if self.rows != self.cols {
            return false;
        }
        for r in 0..self.rows {
            for c in (r + 1)..self.cols {
                if self.get(r, c) != self.get(c, r) {
                    return false;
                }
            }
        }
        true
    }

    /// Exact determinant over `ℚ` via exact rational Gaussian elimination with partial pivoting.
    pub fn det(&self) -> Option<BigRat> {
        if self.rows != self.cols {
            return None;
        }
        let n = self.rows;
        if n == 0 {
            return Some(BigRat::one());
        }
        let mut m: Vec<Vec<BigRat>> = (0..n)
            .map(|r| (0..n).map(|c| self.get(r, c).clone()).collect())
            .collect();
        let mut det = BigRat::one();
        for col in 0..n {
            let mut piv = col;
            while piv < n && m[piv][col].is_zero() {
                piv += 1;
            }
            if piv == n {
                return Some(BigRat::zero());
            }
            if piv != col {
                m.swap(piv, col);
                det = -det;
            }
            let pval = m[col][col].clone();
            det = det * pval.clone();
            for row in (col + 1)..n {
                if m[row][col].is_zero() {
                    continue;
                }
                let factor = (m[row][col].clone() / pval.clone()).ok()?;
                for j in col..n {
                    let sub = factor.clone() * m[col][j].clone();
                    m[row][j] = m[row][j].clone() - sub;
                }
            }
        }
        Some(det)
    }

    /// Exact Positive Semidefinite (PSD) certification: symmetric AND exact rational LDL^T succeeds with all `d_i >= 0`!
    pub fn is_psd(&self) -> bool {
        if !self.is_symmetric() {
            return false;
        }
        let n = self.rows;
        let rows_vec: Vec<Vec<BigRat>> = (0..n)
            .map(|r| (0..n).map(|c| self.get(r, c).clone()).collect())
            .collect();
        exact_rational_ldlt(&rows_vec).is_some()
    }

    /// Exact orthogonality check `M^T * M == I_n`.
    pub fn verify_orthogonal(&self) -> bool {
        self.verify_scaled_orthogonal(&BigRat::one())
    }

    /// Exact scaled orthogonality check `M^T * M == scale_sq * I_n` (e.g. Hadamard `H_n^T H_n == n * I_n`).
    pub fn verify_scaled_orthogonal(&self, scale_sq: &BigRat) -> bool {
        if self.rows != self.cols {
            return false;
        }
        let Some(prod) = self.transpose().mul(self) else {
            return false;
        };
        prod == Self::identity(self.cols).scale(scale_sq)
    }

    /// Exact Gershgorin real eigenvalue envelope `[min_i (a_ii - R_i), max_i (a_ii + R_i)]` for symmetric matrices.
    /// By Gershgorin Circle Theorem, EVERY real eigenvalue `λ` of symmetric `A` satisfies `lo <= λ <= hi`!
    pub fn gershgorin_bounds(&self) -> Option<(BigRat, BigRat)> {
        if !self.is_symmetric() || self.rows == 0 {
            return None;
        }
        let n = self.rows;
        let mut lo_opt: Option<BigRat> = None;
        let mut hi_opt: Option<BigRat> = None;
        for i in 0..n {
            let center = self.get(i, i).clone();
            let mut radius = BigRat::zero();
            for j in 0..n {
                if i == j {
                    continue;
                }
                let v = self.get(i, j).clone();
                let av = if v.is_neg() { -v } else { v };
                radius = radius + av;
            }
            let disk_lo = center.clone() - radius.clone();
            let disk_hi = center + radius;
            lo_opt = Some(match lo_opt {
                None => disk_lo,
                Some(cur) => if disk_lo < cur { disk_lo } else { cur },
            });
            hi_opt = Some(match hi_opt {
                None => disk_hi,
                Some(cur) => if disk_hi > cur { disk_hi } else { cur },
            });
        }
        Some((lo_opt?, hi_opt?))
    }

    /// Exact Rayleigh quotient `R(A, x) = (x^T A x) / (x^T x)` for non-zero rational vector `x`.
    pub fn rayleigh_quotient(&self, x: &[BigRat]) -> Option<BigRat> {
        if self.rows != self.cols || x.len() != self.rows {
            return None;
        }
        let mut denom = BigRat::zero();
        for xi in x {
            denom = denom + (xi.clone() * xi.clone());
        }
        if denom.is_zero() {
            return None;
        }
        let mut num = BigRat::zero();
        for i in 0..self.rows {
            for j in 0..self.cols {
                num = num + (x[i].clone() * self.get(i, j).clone() * x[j].clone());
            }
        }
        (num / denom).ok()
    }
}

/// Construct exact rational Householder reflection `H = I - (2 / (v^T v)) * v v^T`
/// and certify BOTH symmetry (`H^T == H`) AND involutive orthogonality (`H * H == I`)!
pub fn build_and_verify_householder(v: &[BigRat]) -> Option<RatMatrix> {
    let n = v.len();
    if n == 0 {
        return None;
    }
    let mut norm_sq = BigRat::zero();
    for vi in v {
        norm_sq = norm_sq + (vi.clone() * vi.clone());
    }
    if norm_sq.is_zero() {
        return None;
    }
    let factor = (BigRat::from_i64(2) / norm_sq).ok()?;
    let mut h = RatMatrix::identity(n);
    for i in 0..n {
        for j in 0..n {
            let sub = factor.clone() * v[i].clone() * v[j].clone();
            let cur = h.get(i, j).clone();
            h.set(i, j, cur - sub);
        }
    }
    if h.is_symmetric() && h.verify_orthogonal() && h.mul(&h) == Some(RatMatrix::identity(n)) {
        Some(h)
    } else {
        None
    }
}
