//! CuTe-inspired Layout Algebra (`Layout<Shape, Stride, Swizzle>`) with exact swizzle
//! bijectivity (`|S| >= B`), compile-time composition/tiling/coalescing, and phase-aware
//! LDS/SMEM bank-conflict verification (`V14`).

use serde::{Deserialize, Serialize};

use crate::error::{MetalError, Result};

/// Exact CuTe XOR bit-swizzle `Swizzle<B, M, S>`:
///   `yyy = ((1 << B) - 1) << (M + S)`
///   `swizzled = offset ^ ((offset & yyy) >> S)` (for `S >= 0`; left shift by `-S` if `S < 0`)
/// Requires `|S| >= B` for guaranteed bijectivity (disjoint source & destination bitfields).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Swizzle {
    pub b: u8,
    pub m: u8,
    pub s: i8,
}

impl Swizzle {
    pub const fn new(b: u8, m: u8, s: i8) -> Self {
        Self { b, m, s }
    }

    /// True iff source and destination bitfields are disjoint (`|S| >= B`) and within 64-bit offsets.
    pub fn is_bijective(&self) -> bool {
        if self.b == 0 {
            return true;
        }
        if self.b > 31 {
            return false;
        }
        let abs_s = self.s.unsigned_abs();
        if abs_s < self.b {
            return false;
        }
        let m_i32 = self.m as i32;
        let src_shift = m_i32 + (self.s as i32);
        if src_shift < 0 {
            return false;
        }
        let max_bit = (src_shift as u32).max(self.m as u32) + (self.b as u32);
        max_bit <= 63
    }

    /// Verify swizzle involution: apply(self.apply(x)) == x for all x in 0..domain_limit.
    pub fn verify_involution(&self, domain_limit: u64) -> Result<bool> {
        if !self.is_bijective() {
            return Err(MetalError::LayoutError(format!(
                "non-bijective swizzle<{}, {}, {}>: cannot verify involution",
                self.b, self.m, self.s
            )));
        }
        for x in 0..domain_limit {
            let once = self.apply(x)?;
            let twice = self.apply(once)?;
            if twice != x {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Returns true iff `b == 0` OR `(1 << m) >= atom_bytes` (matching v0.4 §5.4 M >= log2(atom_bytes)).
    pub fn satisfies_atom_alignment(&self, atom_bytes: u32) -> bool {
        if self.b == 0 {
            return true;
        }
        let atom = atom_bytes.max(1) as u64;
        (1u64 << self.m) >= atom
    }

    /// Apply exact CuTe swizzle to a byte/element offset.
    pub fn apply(&self, offset: u64) -> Result<u64> {
        if !self.is_bijective() {
            return Err(MetalError::LayoutError(format!(
                "non-bijective swizzle<{}, {}, {}>: requires |S| >= B and valid bit shifts",
                self.b, self.m, self.s
            )));
        }
        if self.b == 0 {
            return Ok(offset);
        }
        let bit_mask: u64 = (1u64 << self.b) - 1;
        let src_shift = (self.m as i32 + self.s as i32) as u32;
        let yyy = bit_mask << src_shift;
        let masked = offset & yyy;
        let xor_term = if self.s >= 0 {
            masked >> (self.s as u32)
        } else {
            masked << (self.s.unsigned_abs() as u32)
        };
        Ok(offset ^ xor_term)
    }
}

/// Compile-time multidimensional `Layout<Shape, Stride, Swizzle?>`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LayoutSpec {
    pub shape: Vec<u64>,
    pub stride: Vec<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swizzle: Option<Swizzle>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cap_bytes: Option<u64>,
}

impl LayoutSpec {
    pub fn row_major(rows: u64, cols: u64, swizzle: Option<Swizzle>) -> Self {
        Self {
            shape: vec![rows, cols],
            stride: vec![cols, 1],
            swizzle,
            cap_bytes: None,
        }
    }

    pub fn col_major(rows: u64, cols: u64, swizzle: Option<Swizzle>) -> Self {
        Self {
            shape: vec![rows, cols],
            stride: vec![1, rows],
            swizzle,
            cap_bytes: None,
        }
    }

    pub fn with_cap_bytes(mut self, cap_bytes: u64) -> Self {
        self.cap_bytes = Some(cap_bytes);
        self
    }

    pub fn validate(&self) -> Result<()> {
        if self.shape.is_empty() || self.shape.len() != self.stride.len() {
            return Err(MetalError::LayoutError(format!(
                "shape len ({}) must be non-empty and match stride len ({})",
                self.shape.len(),
                self.stride.len()
            )));
        }
        if self.shape.contains(&0) {
            return Err(MetalError::LayoutError(
                "layout shape dimensions must be >= 1".into(),
            ));
        }
        if let Some(sw) = self.swizzle {
            if !sw.is_bijective() {
                return Err(MetalError::LayoutError(format!(
                    "swizzle<{}, {}, {}> fails bijectivity |S| >= B",
                    sw.b, sw.m, sw.s
                )));
            }
        }
        Ok(())
    }

    /// Total logical element count (`prod(shape)`).
    pub fn size(&self) -> Result<u64> {
        self.validate()?;
        self.shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| MetalError::LayoutError("layout size overflow".into()))
    }

    /// Maximum physical offset (cosize = max_coord_offset + 1) ignoring swizzle (which preserves cosize
    /// for power-of-two aligned tiles).
    pub fn cosize(&self) -> Result<u64> {
        self.validate()?;
        let mut max_off: u64 = 0;
        for (&dim, &st) in self.shape.iter().zip(self.stride.iter()) {
            let span = (dim - 1)
                .checked_mul(st)
                .ok_or_else(|| MetalError::LayoutError("layout cosize overflow".into()))?;
            max_off = max_off
                .checked_add(span)
                .ok_or_else(|| MetalError::LayoutError("layout cosize overflow".into()))?;
        }
        max_off
            .checked_add(1)
            .ok_or_else(|| MetalError::LayoutError("layout cosize overflow".into()))
    }

    /// Verify `cosize(Layout) * elem_bytes <= cap_bytes` (`V14` static bounds check).
    pub fn fits_capacity_bytes(&self, elem_bytes: u64, cap_bytes: u64) -> Result<bool> {
        let total = self
            .cosize()?
            .checked_mul(elem_bytes.max(1))
            .ok_or_else(|| MetalError::LayoutError("layout capacity byte size overflow".into()))?;
        Ok(total <= cap_bytes)
    }

    /// Evaluate linear/swizzled element offset for multidimensional coordinates `coords`.
    pub fn eval_offset(&self, coords: &[u64]) -> Result<u64> {
        self.validate()?;
        if coords.len() != self.shape.len() {
            return Err(MetalError::LayoutError(format!(
                "coord rank {} != layout rank {}",
                coords.len(),
                self.shape.len()
            )));
        }
        let mut off: u64 = 0;
        for ((&c, &dim), &st) in coords.iter().zip(&self.shape).zip(&self.stride) {
            if c >= dim {
                return Err(MetalError::LayoutError(format!(
                    "coordinate {c} out of bounds for dim {dim}"
                )));
            }
            let term = c
                .checked_mul(st)
                .ok_or_else(|| MetalError::LayoutError("offset multiply overflow".into()))?;
            off = off
                .checked_add(term)
                .ok_or_else(|| MetalError::LayoutError("offset add overflow".into()))?;
        }
        match self.swizzle {
            Some(sw) => sw.apply(off),
            None => Ok(off),
        }
    }

    /// Coalesce contiguous adjacent modes `(s0, d0), (s1, d1)` where `d1 == s0 * d0`.
    pub fn coalesce(&self) -> Result<Self> {
        self.validate()?;
        let mut out_shape = vec![self.shape[0]];
        let mut out_stride = vec![self.stride[0]];
        for (&dim, &st) in self.shape[1..].iter().zip(&self.stride[1..]) {
            let last_s = *out_shape.last().unwrap();
            let last_d = *out_stride.last().unwrap();
            if last_s.checked_mul(last_d) == Some(st) {
                *out_shape.last_mut().unwrap() = last_s
                    .checked_mul(dim)
                    .ok_or_else(|| MetalError::LayoutError("coalesce overflow".into()))?;
            } else {
                out_shape.push(dim);
                out_stride.push(st);
            }
        }
        Ok(Self {
            shape: out_shape,
            stride: out_stride,
            swizzle: self.swizzle,
            cap_bytes: self.cap_bytes,
        })
    }

    /// Logical tile division: returns `(inner_tile_layout, needs_tail_predicate)`.
    pub fn tile_divide(&self, tile_shape: &[u64]) -> Result<(Self, bool)> {
        self.validate()?;
        if tile_shape.len() != self.shape.len() || tile_shape.contains(&0) {
            return Err(MetalError::LayoutError(
                "tile_shape rank mismatch or zero dim".into(),
            ));
        }
        let mut needs_tail = false;
        for (&dim, &td) in self.shape.iter().zip(tile_shape.iter()) {
            if dim % td != 0 {
                needs_tail = true;
            }
        }
        Ok((
            Self {
                shape: tile_shape.to_vec(),
                stride: self.stride.clone(),
                swizzle: self.swizzle,
                cap_bytes: None,
            },
            needs_tail,
        ))
    }

    /// Compute byte offset: linear element offset * elem_bytes, THEN apply swizzle to the byte value.
    pub fn eval_byte_offset(&self, coords: &[u64], elem_bytes: u64) -> Result<u64> {
        self.validate()?;
        if coords.len() != self.shape.len() {
            return Err(MetalError::LayoutError(format!(
                "coord rank {} != layout rank {}",
                coords.len(),
                self.shape.len()
            )));
        }
        let mut elem_off: u64 = 0;
        for ((&c, &dim), &st) in coords.iter().zip(&self.shape).zip(&self.stride) {
            if c >= dim {
                return Err(MetalError::LayoutError(format!(
                    "coordinate {c} out of bounds for dim {dim}"
                )));
            }
            let term = c
                .checked_mul(st)
                .ok_or_else(|| MetalError::LayoutError("offset multiply overflow".into()))?;
            elem_off = elem_off
                .checked_add(term)
                .ok_or_else(|| MetalError::LayoutError("offset add overflow".into()))?;
        }
        let byte_off = elem_off
            .checked_mul(elem_bytes.max(1))
            .ok_or_else(|| MetalError::LayoutError("byte offset overflow".into()))?;
        match self.swizzle {
            Some(sw) => sw.apply(byte_off),
            None => Ok(byte_off),
        }
    }

    /// Verify byte-level bijection for 2D layouts: all `shape[0] * shape[1]` byte offsets are distinct.
    pub fn verify_bijection_2d(&self, elem_bytes: u64) -> Result<bool> {
        self.validate()?;
        if self.shape.len() != 2 {
            return Err(MetalError::LayoutError(
                "verify_bijection_2d requires rank-2 layout".into(),
            ));
        }
        let rows = self.shape[0];
        let cols = self.shape[1];
        let mut seen = std::collections::HashSet::new();
        for r in 0..rows {
            for c in 0..cols {
                let bo = self.eval_byte_offset(&[r, c], elem_bytes)?;
                if !seen.insert(bo) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Compose two rank-matching layouts `outer(inner)` by scaling strides (`outer.stride * inner.stride`).
    pub fn compose(&self, inner: &Self) -> Result<Self> {
        self.validate()?;
        inner.validate()?;
        if self.shape.len() != inner.shape.len() {
            return Err(MetalError::LayoutError(
                "compose requires matching layout ranks".into(),
            ));
        }
        let mut strides = Vec::with_capacity(self.stride.len());
        for (&so, &si) in self.stride.iter().zip(&inner.stride) {
            strides.push(
                so.checked_mul(si)
                    .ok_or_else(|| MetalError::LayoutError("compose stride overflow".into()))?,
            );
        }
        Ok(Self {
            shape: inner.shape.clone(),
            stride: strides,
            swizzle: self.swizzle.or(inner.swizzle),
            cap_bytes: None,
        })
    }
}

/// Phase-aware LDS / SMEM bank-conflict report (`V14`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BankConflictReport {
    pub phases_checked: usize,
    pub max_way_conflict: usize,
    pub conflict_free: bool,
}

/// Check per-phase bank conflicts across a wave/warp accessing `lane_byte_addrs` with per-lane
/// width `access_bytes` (e.g., 4B for `f32`, 8B for `f64`, 16B for `v4.f32`).
/// Each active lane expands across all `access_bytes.div_ceil(bank_bytes)` consecutive words it
/// touches, while identical word reads within a phase remain hardware broadcasts (0 conflict).
pub fn verify_phase_bank_conflicts_wide(
    lane_byte_addrs: &[u64],
    access_bytes: u32,
    lds_banks: u32,
    bank_bytes: u32,
    phase_lanes: usize,
) -> BankConflictReport {
    let banks = lds_banks.max(1) as u64;
    let bwidth = bank_bytes.max(1) as u64;
    let words_per_lane = (access_bytes as u64).div_ceil(bwidth).max(1);
    let chunk = phase_lanes.max(1);
    let mut max_way = 1usize;
    let mut phases = 0usize;

    for phase in lane_byte_addrs.chunks(chunk) {
        phases += 1;
        // Map bank -> set of distinct word addresses (same word = free broadcast)
        let mut bank_words: std::collections::HashMap<u64, std::collections::HashSet<u64>> =
            std::collections::HashMap::new();
        for &addr in phase {
            let start_word = addr / bwidth;
            for w in 0..words_per_lane {
                let word = start_word.saturating_add(w);
                let bank = word % banks;
                bank_words.entry(bank).or_default().insert(word);
            }
        }
        for words in bank_words.values() {
            if words.len() > max_way {
                max_way = words.len();
            }
        }
    }

    BankConflictReport {
        phases_checked: phases,
        max_way_conflict: max_way,
        conflict_free: max_way <= 1,
    }
}

/// Check per-phase bank conflicts for single-word (`bank_bytes`-wide) accesses.
pub fn verify_phase_bank_conflicts(
    lane_byte_addrs: &[u64],
    lds_banks: u32,
    bank_bytes: u32,
    phase_lanes: usize,
) -> BankConflictReport {
    verify_phase_bank_conflicts_wide(lane_byte_addrs, bank_bytes, lds_banks, bank_bytes, phase_lanes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wave9_cute_byte_swizzle_involution_and_bijection() {
        // 128B TMA atom: M=4 -> 16B atom, |S|=3 >= B=3
        let sw = Swizzle::new(3, 4, 3);
        assert!(sw.verify_involution(2048).unwrap());
        assert!(sw.satisfies_atom_alignment(16));
        assert!(!sw.satisfies_atom_alignment(32));

        // Non-bijective swizzle: |S|=2 < B=3
        let bad_sw = Swizzle::new(3, 4, 2);
        assert!(bad_sw.verify_involution(16).is_err());

        // 2D tile: row_major(16, 16, Swizzle::new(3, 3, 3)) with elem_bytes=2 (f16)
        let layout = LayoutSpec::row_major(16, 16, Some(Swizzle::new(3, 3, 3)));
        assert!(layout.verify_bijection_2d(2).unwrap());
    }
}
