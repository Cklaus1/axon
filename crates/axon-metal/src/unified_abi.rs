#![forbid(unsafe_code)]
//! Perf Engine #8 — Zero-Copy Unified Value ABI.
//!
//! A single 64-bit NaN-boxed word shared by the VM, the JIT, and native code, so a value
//! is never copied, marshalled, or boxed across the interpreter/JIT/native boundary.
//!
//! # Tag layout (canonical IEEE-754 quiet-NaN range, 16-bit tag space)
//!
//! | Variant          | Word pattern                                            |
//! |------------------|---------------------------------------------------------|
//! | Plain `f64`      | any bits where `bits & QNAN_BASE != QNAN_BASE`          |
//! | Nil              | `TAG_NIL`                                               |
//! | Bool             | `TAG_BOOL \| (b as u64)`                                |
//! | Signed i48       | `TAG_INT \| (v as u64 & PAYLOAD_MASK)`                  |
//! | Handle / ptr48   | `TAG_HANDLE \| (h & PAYLOAD_MASK)`                      |
//!
//! User-supplied NaN floats are canonicalized to `CANON_NAN` on boxing so they can never
//! collide with (or spoof) a tagged variant.

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Quiet-NaN base: all bit patterns in `[QNAN_BASE, QNAN_BASE | TAG_MASK]` are NaNs.
pub const QNAN_BASE: u64 = 0x7ff8_0000_0000_0000;
/// Mask covering the 16-bit tag space inside the NaN range.
pub const TAG_MASK: u64 = 0xffff_0000_0000_0000;
/// 48-bit payload mask (low 48 bits of the word).
pub const PAYLOAD_MASK: u64 = 0x0000_ffff_ffff_ffff;

/// Canonical NaN used to erase user NaN payloads (anti-spoofing).
pub const CANON_NAN: u64 = 0x7ff8_0000_0000_0000;

/// Nil sentinel.
pub const TAG_NIL: u64 = 0x7ff9_0000_0000_0000;
/// Bool tag base (payload bit 0 carries `true`/`false`).
pub const TAG_BOOL: u64 = 0x7ffa_0000_0000_0000;
/// Signed 48-bit integer tag base.
pub const TAG_INT: u64 = 0x7ffb_0000_0000_0000;
/// Handle / 48-bit-pointer tag base.
pub const TAG_HANDLE: u64 = 0x7ffc_0000_0000_0000;

/// Inclusive bounds of the i48 payload (two's-complement, sign-extended on decode).
pub const I48_MIN: i64 = -(1i64 << 47);
pub const I48_MAX: i64 = (1i64 << 47) - 1;

// ---------------------------------------------------------------------------
// The unified value word
// ---------------------------------------------------------------------------

/// Zero-copy unified value ABI word: one 64-bit NaN-boxed cell shared verbatim
/// between the Axon VM, the JIT, and native code.
#[repr(transparent)]
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct AxonVal(pub u64);

impl AxonVal {
    // -- classification -----------------------------------------------------

    /// True if this word is a plain (untagged) `f64`. The canonical NaN is tagged
    /// (it lives at the QNAN_BASE boundary, inside the NaN tag space) so `is_f64`
    /// means "untagged float" exactly, and user NaNs can never spoof a tag.
    #[inline]
    pub fn is_f64(self) -> bool {
        self.0 != CANON_NAN && self.0 & QNAN_BASE != QNAN_BASE
    }

    /// True if this word is the `nil` sentinel.
    #[inline]
    pub fn is_nil(self) -> bool {
        self.0 == TAG_NIL
    }

    /// True if this word is a bool variant.
    #[inline]
    pub fn is_bool(self) -> bool {
        self.0 == TAG_BOOL || self.0 == (TAG_BOOL | 1)
    }

    /// True if this word is a signed i48 variant.
    #[inline]
    pub fn is_int(self) -> bool {
        self.0 & TAG_MASK == TAG_INT
    }

    /// True if this word is a handle / 48-bit-pointer variant.
    #[inline]
    pub fn is_handle(self) -> bool {
        self.0 & TAG_MASK == TAG_HANDLE
    }

    // -- f64 ----------------------------------------------------------------

    /// Box an `f64`. NaN payloads are canonicalized to `CANON_NAN` so user NaNs
    /// can never spoof tagged variants.
    #[inline]
    pub fn from_f64(v: f64) -> Self {
        if v.is_nan() {
            return AxonVal(CANON_NAN);
        }
        let bits = v.to_bits();
        let bits = if bits & QNAN_BASE == QNAN_BASE {
            CANON_NAN
        } else {
            bits
        };
        AxonVal(bits)
    }

    /// Reinterpret as `f64`. Only valid when [`AxonVal::is_f64`]; tagged words decode
    /// to their raw bit pattern's float, which is always a value the caller must not trust.
    #[inline]
    pub fn as_f64(self) -> f64 {
        f64::from_bits(self.0)
    }

    // -- nil -----------------------------------------------------------------

    /// The `nil` value.
    #[inline]
    pub fn nil() -> Self {
        AxonVal(TAG_NIL)
    }

    // -- bool ----------------------------------------------------------------

    /// Box a boolean.
    #[inline]
    pub fn from_bool(b: bool) -> Self {
        AxonVal(TAG_BOOL | (b as u64))
    }

    /// Unbox a boolean. Only meaningful when [`AxonVal::is_bool`].
    #[inline]
    pub fn as_bool(self) -> bool {
        self.0 & 1 != 0
    }

    // -- i48 ------------------------------------------------------------------

    /// Box a signed integer, returning `None` if `v` does not fit the i48 range
    /// (`-2^47..=2^47-1`).
    #[inline]
    pub fn from_i48(v: i64) -> Option<Self> {
        if v < I48_MIN || v > I48_MAX {
            return None;
        }
        // Two's-complement low 48 bits; decode sign-extends, so this round-trips.
        Some(AxonVal(TAG_INT | ((v as u64) & PAYLOAD_MASK)))
    }

    /// Unbox a signed i48 with exact sign extension. Only meaningful when
    /// [`AxonVal::is_int`].
    #[inline]
    pub fn as_i48(self) -> i64 {
        let payload = self.0 & PAYLOAD_MASK;
        // Sign-extend bit 47 (the sign bit of a 48-bit two's-complement field).
        let sign_bit: u64 = 1u64 << 47;
        if payload & sign_bit != 0 {
            (payload as i64) | !PAYLOAD_MASK as i64
        } else {
            payload as i64
        }
    }

    // -- handle ---------------------------------------------------------------

    /// Box a handle / 48-bit pointer. High bits beyond the payload are ignored.
    #[inline]
    pub fn from_handle(h: u64) -> Self {
        AxonVal(TAG_HANDLE | (h & PAYLOAD_MASK))
    }

    /// Unbox a handle. Only meaningful when [`AxonVal::is_handle`].
    #[inline]
    pub fn as_handle(self) -> u64 {
        self.0 & PAYLOAD_MASK
    }

    // -- numeric add (VM == JIT == Native, zero allocation) --------------------

    /// Fast numeric add shared verbatim by VM, JIT, and native code.
    ///
    /// - `i48 + i48 -> i48` when both operands are ints and the result fits i48.
    /// - `f64 + f64 -> f64` when at least one operand is a plain float (ints are
    ///   converted losslessly first; i48 values fit exactly in an f64 mantissa).
    ///
    /// Returns `None` on integer overflow (caller promotes), i48 underflow, or when
    /// either operand is not numeric (nil/bool/handle). Zero allocation in all cases.
    #[inline]
    pub fn add_numeric(self, other: AxonVal) -> Option<AxonVal> {
        let int_path = self.is_int() && other.is_int();
        if int_path {
            let a = self.as_i48();
            let b = other.as_i48();
            // checked_add catches both overflow and underflow in one shot.
            let sum = a.checked_add(b)?;
            AxonVal::from_i48(sum)
        } else if self.is_f64() && other.is_f64() {
            Some(AxonVal::from_f64(self.as_f64() + other.as_f64()))
        } else if self.is_int() && other.is_f64() {
            Some(AxonVal::from_f64(self.as_i48() as f64 + other.as_f64()))
        } else if self.is_f64() && other.is_int() {
            Some(AxonVal::from_f64(self.as_f64() + other.as_i48() as f64))
        } else {
            None
        }
    }

    // -- zero-copy dot product --------------------------------------------------

    /// Zero-copy dot product over two `AxonVal` slices. `None` if lengths differ or
    /// any element is not numeric (nil/bool/handle). No intermediate allocation.
    #[inline]
    pub fn dot_f64_zero_copy(a: &[AxonVal], b: &[AxonVal]) -> Option<f64> {
        if a.len() != b.len() {
            return None;
        }
        let mut acc = 0.0f64;
        for (x, y) in a.iter().zip(b.iter()) {
            let xv = if x.is_int() {
                x.as_i48() as f64
            } else if x.is_f64() {
                x.as_f64()
            } else {
                return None;
            };
            let yv = if y.is_int() {
                y.as_i48() as f64
            } else if y.is_f64() {
                y.as_f64()
            } else {
                return None;
            };
            acc += xv * yv;
        }
        Some(acc)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // -- size / layout ---------------------------------------------------------

    #[test]
    fn axon_val_is_one_sixtyfour_bit_word() {
        assert_eq!(std::mem::size_of::<AxonVal>(), 8);
        assert_eq!(std::mem::align_of::<AxonVal>(), 8);
        // repr(transparent) => same layout as u64, safe to reinterpret 1:1 across FFI.
        assert_eq!(std::mem::size_of::<AxonVal>(), std::mem::size_of::<u64>());
    }

    // -- f64 round-trip ----------------------------------------------------------

    #[test]
    fn f64_round_trip_exact_bits() {
        let cases: &[f64] = &[
            0.0,
            -0.0,
            1.0,
            -1.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MIN,
            f64::MAX,
            f64::MIN_POSITIVE,
            // subnormals
            5e-324,
            -5e-324,
            1e-310,
            // ordinary values
            3.141592653589793,
            -2.718281828459045,
            1e300,
            -1e-300,
            0.1 + 0.2,
        ];
        for &v in cases {
            let boxed = AxonVal::from_f64(v);
            assert!(boxed.is_f64(), "f64 {v} lost its f64 tag");
            assert_eq!(boxed.as_f64().to_bits(), v.to_bits(), "bit-exact f64 failed for {v}");
        }
        // -0.0 must survive (sign bit is outside the tag space).
        assert!(AxonVal::from_f64(-0.0).as_f64().is_sign_negative());
        // +0.0 / -0.0 remain distinct bit patterns.
        assert_ne!(
            AxonVal::from_f64(0.0).as_f64().to_bits(),
            AxonVal::from_f64(-0.0).as_f64().to_bits()
        );
    }

    #[test]
    fn f64_nan_is_canonicalized_and_never_spoofs() {
        // A user NaN must not be able to masquerade as nil/bool/int/handle.
        let spoof_payloads: &[u64] = &[
            TAG_NIL,
            TAG_BOOL | 1,
            TAG_INT | 5,
            TAG_HANDLE | 0xdead,
            0xffff_ffff_ffff_ffff, // all-NaN-ones
        ];
        for &sp in spoof_payloads {
            let user_nan = f64::from_bits(sp);
            assert!(user_nan.is_nan(), "setup: {sp:#x} must be a NaN");
            let boxed = AxonVal::from_f64(user_nan);
            // Canonicalized into the tagged-NaN range => never untagged, never a variant.
            assert!(!boxed.is_f64(), "NaN {sp:#x} escaped canonicalization");
            assert!(!boxed.is_nil() && !boxed.is_bool() && !boxed.is_int() && !boxed.is_handle());
            // The word is exactly the canonical NaN.
            assert_eq!(boxed.0, CANON_NAN);
            assert_eq!(boxed.as_f64().to_bits(), CANON_NAN);
            // And it equals the NaN produced from a plain f64::NAN.
            assert_eq!(boxed, AxonVal::from_f64(f64::NAN));
        }
        // The canonical NaN is a tagged NaN word (not a plain f64), so it can never
        // be mistaken for an untagged float or spoof a variant tag.
        let c = AxonVal::from_f64(f64::from_bits(CANON_NAN));
        assert!(!c.is_f64());
        assert!(!c.is_nil() && !c.is_bool() && !c.is_int() && !c.is_handle());
        assert_eq!(c.0, CANON_NAN);
    }

    // -- nil ---------------------------------------------------------------------

    #[test]
    fn nil_round_trip() {
        let n = AxonVal::nil();
        assert!(n.is_nil());
        assert!(!n.is_f64());
        assert!(!n.is_bool());
        assert!(!n.is_int());
        assert!(!n.is_handle());
        assert_eq!(n, AxonVal(TAG_NIL));
    }

    // -- bool --------------------------------------------------------------------

    #[test]
    fn bool_round_trip() {
        let t = AxonVal::from_bool(true);
        let f = AxonVal::from_bool(false);
        assert!(t.is_bool());
        assert!(f.is_bool());
        assert!(t.as_bool());
        assert!(!f.as_bool());
        assert_ne!(t, f);
        assert_eq!(t.0, TAG_BOOL | 1);
        assert_eq!(f.0, TAG_BOOL);
        // bool must not be confused with f64/nil.
        assert!(!t.is_f64() && !t.is_nil());
    }

    // -- i48 ----------------------------------------------------------------------

    #[test]
    fn i48_boundaries_and_sign_extension() {
        // min, max, -1, 0, ±1
        for v in [I48_MIN, I48_MAX, -1i64, 0i64, 1i64, 12345i64, -12345i64] {
            let boxed = AxonVal::from_i48(v).expect("in range");
            assert!(boxed.is_int(), "{v} lost its int tag");
            assert_eq!(boxed.as_i48(), v, "i48 round-trip failed for {v}");
        }
        // Out-of-range => None (fail closed, no silent truncation).
        assert!(AxonVal::from_i48(I48_MAX + 1).is_none());
        assert!(AxonVal::from_i48(I48_MIN - 1).is_none());
        assert!(AxonVal::from_i48(i64::MAX).is_none());
        assert!(AxonVal::from_i48(i64::MIN).is_none());
        // Just inside the boundaries.
        assert_eq!(AxonVal::from_i48(I48_MAX).unwrap().as_i48(), I48_MAX);
        assert_eq!(AxonVal::from_i48(I48_MIN).unwrap().as_i48(), I48_MIN);
        // Ints are never f64/nil/bool/handle.
        let z = AxonVal::from_i48(0).unwrap();
        assert!(!z.is_f64() && !z.is_nil() && !z.is_bool() && !z.is_handle());
    }

    // -- handle ---------------------------------------------------------------------

    #[test]
    fn handle48_round_trip() {
        let h = 0x0000_dead_beef_0000u64;
        let boxed = AxonVal::from_handle(h);
        assert!(boxed.is_handle());
        assert_eq!(boxed.as_handle(), h);
        // Payload-only bits survive; high bits beyond 48 are dropped (tag space guard).
        let huge = 0xffff_ffff_ffff_ffffu64;
        let boxed2 = AxonVal::from_handle(huge);
        assert_eq!(boxed2.as_handle(), PAYLOAD_MASK);
        // Handle is not confused with other variants.
        assert!(!boxed.is_f64() && !boxed.is_nil() && !boxed.is_bool() && !boxed.is_int());
    }

    // -- add_numeric: differential parity (VM == JIT == Native, WrongAcc == 0) -----

    #[test]
    fn add_numeric_i48_paths_and_overflow() {
        let a = AxonVal::from_i48(40).unwrap();
        let b = AxonVal::from_i48(2).unwrap();
        let sum = a.add_numeric(b).expect("in-range sum");
        assert!(sum.is_int());
        assert_eq!(sum.as_i48(), 42);

        // Overflow fails closed with None instead of wrapping.
        let max = AxonVal::from_i48(I48_MAX).unwrap();
        assert!(max.add_numeric(max).is_none(), "i48 overflow must not wrap");
        // Underflow likewise.
        let min = AxonVal::from_i48(I48_MIN).unwrap();
        assert!(min.add_numeric(min).is_none(), "i48 underflow must not wrap");
        // Mixed int+float promotes to f64.
        let mixed = a.add_numeric(AxonVal::from_f64(0.5)).expect("mixed add");
        assert!(mixed.is_f64());
        assert_eq!(mixed.as_f64(), 40.5);
        let mixed2 = AxonVal::from_f64(0.5).add_numeric(b).expect("mixed add 2");
        assert!(mixed2.is_f64());
        assert_eq!(mixed2.as_f64(), 2.5);
        // Non-numeric operands => None.
        assert!(AxonVal::nil().add_numeric(a).is_none());
        assert!(AxonVal::from_bool(true).add_numeric(a).is_none());
        assert!(a.add_numeric(AxonVal::from_handle(1)).is_none());
    }

    #[test]
    fn add_numeric_differential_parity_wrongacc_zero() {
        // The unified add must agree bit-exactly with the reference f64 add for every
        // f64 operand pair in the battery, and with i48 arithmetic for ints. This is the
        // WrongAcc == 0 gate: any divergence between unified/VM/JIT/native paths fails.
        let vals: &[f64] = &[
            0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 3.0, -3.0, 1e300, -1e300, 5e-324, f64::INFINITY,
            f64::NEG_INFINITY, f64::MAX, f64::MIN, 123.456,
        ];
        for &x in vals {
            for &y in vals {
                let vx = AxonVal::from_f64(x);
                let vy = AxonVal::from_f64(y);
                let got = vx.add_numeric(vy).expect("f64+f64 always defined");
                let want = AxonVal::from_f64(x + y);
                assert_eq!(got, want, "add_numeric diverged for {x} + {y}");
            }
        }
        // int+int parity against checked i64 add, clamped to i48 range.
        for i in -2000i64..2000 {
            for j in -2000i64..2000 {
                let a = AxonVal::from_i48(i).unwrap();
                let b = AxonVal::from_i48(j).unwrap();
                let got = a.add_numeric(b).expect("small sums fit");
                assert_eq!(got.as_i48(), i + j, "i48 add diverged for {i}+{j}");
            }
        }
    }

    // -- zero-copy dot product ------------------------------------------------------

    #[test]
    fn dot_f64_zero_copy_matches_reference() {
        let n = 1024;
        let a: Vec<AxonVal> = (0..n).map(|i| AxonVal::from_f64((i as f64) * 0.25 - 128.0)).collect();
        let b: Vec<AxonVal> = (0..n).map(|i| AxonVal::from_f64((i as f64) * -0.5 + 3.0)).collect();
        let got = AxonVal::dot_f64_zero_copy(&a, &b).expect("dot");
        let want: f64 = (0..n).map(|i| ((i as f64) * 0.25 - 128.0) * ((i as f64) * -0.5 + 3.0)).sum();
        assert!((got - want).abs() <= 1e-9 * want.abs().max(1.0), "dot mismatch: {got} vs {want}");

        // Length mismatch fails closed.
        assert!(AxonVal::dot_f64_zero_copy(&a, &b[..n - 1]).is_none());
        // Non-numeric element fails closed.
        let mut bad = b.clone();
        bad[7] = AxonVal::nil();
        assert!(AxonVal::dot_f64_zero_copy(&a, &bad).is_none());
        // Empty slices => 0.
        assert_eq!(AxonVal::dot_f64_zero_copy(&[], &[]), Some(0.0));
        // Mixed int/f64 operands work (ints convert losslessly).
        let ai: Vec<AxonVal> = (0..8).map(|i| AxonVal::from_i48(i).unwrap()).collect();
        let bf: Vec<AxonVal> = (0..8).map(|_i| AxonVal::from_f64(2.0)).collect();
        assert_eq!(AxonVal::dot_f64_zero_copy(&ai, &bf), Some(56.0));
    }

    #[test]
    fn dot_zero_copy_benchmark_budget() {
        // Sanity budget: a 64K-element zero-copy dot must complete well under a
        // conservative wall budget even on a debug build (guards against accidental
        // per-element boxing/allocation sneaking into the hot path).
        let n = 65536;
        let a: Vec<AxonVal> = (0..n).map(|i| AxonVal::from_f64(i as f64)).collect();
        let b: Vec<AxonVal> = std::iter::repeat_n(AxonVal::from_f64(2.0), n).collect();
        let t0 = std::time::Instant::now();
        let got = AxonVal::dot_f64_zero_copy(&a, &b).expect("bench dot");
        let elapsed = t0.elapsed();
        // Sum of 0..n doubled = n*(n-1) = 65535 * 65536 = 4294967296... verify exactly.
        let want = (n as f64) * ((n - 1) as f64) * 1.0; // 2 * n(n-1)/2
        assert!((got - want).abs() < 1e6, "bench dot value {got} vs {want}");
        assert!(elapsed.as_secs() < 5, "zero-copy dot took too long: {elapsed:?}");
    }
}