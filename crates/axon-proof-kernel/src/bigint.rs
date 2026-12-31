//! Exact arbitrary-precision `BigNat`, `BigInt`, and `BigRat` for Layer-0 TCB.
//!
//! Zero external crates: keeps `axon-proof-kernel` self-contained (`P-I1`) and
//! guarantees zero silent overflow in kernel `Nat` reduction and `C2`/`C3`
//! exact rational polynomial certificate verification (`P-I4`, `P-I12`).

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Rem, Sub};

/// Wire-compatible serialization proxy preserving exact `{"limbs":[...]}` JSON/AMDB format.
#[derive(Serialize, Deserialize)]
struct BigNatSerde {
    limbs: Vec<u32>,
}

/// Arbitrary-precision non-negative integer with zero-allocation inline `u64` fast path.
#[derive(Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "BigNatSerde", into = "BigNatSerde")]
pub enum BigNat {
    Small(u64),
    Big(Vec<u32>),
}

impl Default for BigNat {
    #[inline]
    fn default() -> Self {
        Self::Small(0)
    }
}

impl From<BigNatSerde> for BigNat {
    fn from(mut s: BigNatSerde) -> Self {
        while s.limbs.last() == Some(&0) {
            s.limbs.pop();
        }
        match s.limbs.len() {
            0 => BigNat::Small(0),
            1 => BigNat::Small(s.limbs[0] as u64),
            2 => BigNat::Small((s.limbs[0] as u64) | ((s.limbs[1] as u64) << 32)),
            _ => BigNat::Big(s.limbs),
        }
    }
}

impl From<BigNat> for BigNatSerde {
    fn from(n: BigNat) -> Self {
        BigNatSerde { limbs: n.to_limbs_vec() }
    }
}

impl BigNat {
    #[inline]
    pub fn zero() -> Self {
        Self::Small(0)
    }

    #[inline]
    pub fn one() -> Self {
        Self::Small(1)
    }

    #[inline]
    pub fn from_u64(v: u64) -> Self {
        Self::Small(v)
    }

    #[inline]
    pub fn from_u128(mut v: u128) -> Self {
        if v <= u64::MAX as u128 {
            return Self::Small(v as u64);
        }
        let mut limbs = Vec::with_capacity(4);
        while v > 0 {
            limbs.push(v as u32);
            v >>= 32;
        }
        Self::Big(limbs)
    }

    fn from_limbs(mut limbs: Vec<u32>) -> Self {
        while limbs.last() == Some(&0) {
            limbs.pop();
        }
        match limbs.len() {
            0 => Self::Small(0),
            1 => Self::Small(limbs[0] as u64),
            2 => Self::Small((limbs[0] as u64) | ((limbs[1] as u64) << 32)),
            _ => Self::Big(limbs),
        }
    }

    fn to_limbs_vec(&self) -> Vec<u32> {
        match self {
            Self::Small(0) => Vec::new(),
            Self::Small(v) if *v <= u32::MAX as u64 => vec![*v as u32],
            Self::Small(v) => vec![*v as u32, (*v >> 32) as u32],
            Self::Big(ls) => ls.clone(),
        }
    }

    pub fn parse_decimal(s: &str) -> Result<Self, String> {
        let s = s.trim();
        if s.is_empty() {
            return Err("empty decimal".into());
        }
        if let Ok(v) = s.parse::<u64>() {
            return Ok(Self::Small(v));
        }
        let mut acc = BigNat::zero();
        let ten = BigNat::from_u64(10);
        for b in s.bytes() {
            if !b.is_ascii_digit() {
                return Err(format!("invalid decimal digit: {}", b as char));
            }
            acc = acc.mul_ref(&ten).add_ref(&BigNat::from_u64((b - b'0') as u64));
        }
        Ok(acc)
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        matches!(self, Self::Small(0))
    }

    #[inline]
    pub fn is_one(&self) -> bool {
        matches!(self, Self::Small(1))
    }

    #[inline]
    pub fn to_u64(&self) -> Option<u64> {
        match self {
            Self::Small(v) => Some(*v),
            Self::Big(_) => None,
        }
    }

    pub fn bit_len(&self) -> usize {
        match self {
            Self::Small(0) => 0,
            Self::Small(v) => (64 - v.leading_zeros()) as usize,
            Self::Big(limbs) => match limbs.last() {
                None => 0,
                Some(&top) => (limbs.len() - 1) * 32 + (32 - top.leading_zeros() as usize),
            },
        }
    }

    pub fn add_ref(&self, other: &Self) -> Self {
        if let (Self::Small(a), Self::Small(b)) = (self, other) {
            return Self::from_u128((*a as u128) + (*b as u128));
        }
        let la = self.to_limbs_vec();
        let lb = other.to_limbs_vec();
        let n = la.len().max(lb.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u64;
        for i in 0..n {
            let a = *la.get(i).unwrap_or(&0) as u64;
            let b = *lb.get(i).unwrap_or(&0) as u64;
            let sum = a + b + carry;
            out.push(sum as u32);
            carry = sum >> 32;
        }
        if carry > 0 {
            out.push(carry as u32);
        }
        Self::from_limbs(out)
    }

    /// Lean `Nat` saturating subtraction: `a - b = 0` when `a <= b`.
    pub fn saturating_sub_ref(&self, other: &Self) -> Self {
        if let (Self::Small(a), Self::Small(b)) = (self, other) {
            return Self::Small(a.saturating_sub(*b));
        }
        if self <= other {
            return Self::zero();
        }
        let la = self.to_limbs_vec();
        let lb = other.to_limbs_vec();
        let mut out = Vec::with_capacity(la.len());
        let mut borrow = 0i64;
        for i in 0..la.len() {
            let a = la[i] as i64;
            let b = *lb.get(i).unwrap_or(&0) as i64;
            let mut diff = a - b - borrow;
            if diff < 0 {
                diff += 1i64 << 32;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(diff as u32);
        }
        Self::from_limbs(out)
    }

    pub fn mul_ref(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        if let (Self::Small(a), Self::Small(b)) = (self, other) {
            return Self::from_u128((*a as u128) * (*b as u128));
        }
        let la = self.to_limbs_vec();
        let lb = other.to_limbs_vec();
        let mut out = vec![0u32; la.len() + lb.len()];
        for (i, &a) in la.iter().enumerate() {
            let mut carry = 0u64;
            for (j, &b) in lb.iter().enumerate() {
                let prod = (a as u64) * (b as u64) + (out[i + j] as u64) + carry;
                out[i + j] = prod as u32;
                carry = prod >> 32;
            }
            out[i + lb.len()] = carry as u32;
        }
        Self::from_limbs(out)
    }

    fn shl_one_limbs(limbs: &mut Vec<u32>, bit: u32) {
        let mut carry = bit & 1;
        for l in limbs.iter_mut() {
            let next_carry = *l >> 31;
            *l = (*l << 1) | carry;
            carry = next_carry;
        }
        if carry != 0 {
            limbs.push(carry);
        }
    }

    fn get_bit(&self, idx: usize) -> u32 {
        match self {
            Self::Small(v) => {
                if idx >= 64 { 0 } else { ((*v >> idx) & 1) as u32 }
            }
            Self::Big(limbs) => {
                let limb = idx / 32;
                let bit = idx % 32;
                (*limbs.get(limb).unwrap_or(&0) >> bit) & 1
            }
        }
    }

    fn set_bit_limbs(limbs: &mut Vec<u32>, idx: usize) {
        let limb = idx / 32;
        let bit = idx % 32;
        if limb >= limbs.len() {
            limbs.resize(limb + 1, 0);
        }
        limbs[limb] |= 1u32 << bit;
    }

    /// Euclidean division returning `(quot, rem)`. Lean convention: `a / 0 = 0`, `a % 0 = a`.
    pub fn div_rem(&self, divisor: &Self) -> (Self, Self) {
        if divisor.is_zero() {
            return (Self::zero(), self.clone());
        }
        if self < divisor {
            return (Self::zero(), self.clone());
        }
        if let (Self::Small(a), Self::Small(b)) = (self, divisor) {
            return (Self::Small(a / b), Self::Small(a % b));
        }
        let mut q_limbs = Vec::new();
        let mut r_limbs = Vec::new();
        for bit_idx in (0..self.bit_len()).rev() {
            Self::shl_one_limbs(&mut r_limbs, self.get_bit(bit_idx));
            let r_val = Self::from_limbs(r_limbs.clone());
            if &r_val >= divisor {
                let subbed = r_val.saturating_sub_ref(divisor);
                r_limbs = subbed.to_limbs_vec();
                Self::set_bit_limbs(&mut q_limbs, bit_idx);
            }
        }
        (Self::from_limbs(q_limbs), Self::from_limbs(r_limbs))
    }

    pub fn pow(&self, mut exp: u32) -> Self {
        let mut base = self.clone();
        let mut acc = Self::one();
        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc.mul_ref(&base);
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul_ref(&base);
            }
        }
        acc
    }

    pub fn gcd(&self, other: &Self) -> Self {
        if let (Self::Small(a), Self::Small(b)) = (self, other) {
            return Self::Small(gcd_u128(*a as u128, *b as u128) as u64);
        }
        let mut a = self.clone();
        let mut b = other.clone();
        while !b.is_zero() {
            let (_, r) = a.div_rem(&b);
            a = b;
            b = r;
        }
        a
    }

    pub fn to_decimal_string(&self) -> String {
        if self.is_zero() {
            return "0".into();
        }
        if let Some(v) = self.to_u64() {
            return v.to_string();
        }
        let mut cur = self.clone();
        let base = BigNat::from_u64(1_000_000_000);
        let mut chunks = Vec::new();
        while !cur.is_zero() {
            let (q, r) = cur.div_rem(&base);
            chunks.push(r.to_u64().unwrap_or(0));
            cur = q;
        }
        let mut s = chunks.pop().unwrap().to_string();
        for c in chunks.into_iter().rev() {
            s.push_str(&format!("{c:09}"));
        }
        s
    }
}

impl Ord for BigNat {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Small(a), Self::Small(b)) => a.cmp(b),
            (Self::Small(_), Self::Big(_)) => Ordering::Less,
            (Self::Big(_), Self::Small(_)) => Ordering::Greater,
            (Self::Big(a), Self::Big(b)) => {
                a.len().cmp(&b.len()).then_with(|| a.iter().rev().cmp(b.iter().rev()))
            }
        }
    }
}

impl PartialOrd for BigNat {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for BigNat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_decimal_string())
    }
}

impl fmt::Debug for BigNat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BigNat({})", self.to_decimal_string())
    }
}

/// Arbitrary-precision signed integer.
#[derive(Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct BigInt {
    neg: bool,
    mag: BigNat,
}

impl BigInt {
    pub fn zero() -> Self {
        Self { neg: false, mag: BigNat::zero() }
    }
    pub fn one() -> Self {
        Self { neg: false, mag: BigNat::one() }
    }
    pub fn from_i64(v: i64) -> Self {
        if v == 0 {
            Self::zero()
        } else if v < 0 {
            Self { neg: true, mag: BigNat::from_u128(v.unsigned_abs() as u128) }
        } else {
            Self { neg: false, mag: BigNat::from_u64(v as u64) }
        }
    }
    pub fn from_i128(v: i128) -> Self {
        if v == 0 {
            Self::zero()
        } else if v < 0 {
            Self { neg: true, mag: BigNat::from_u128(v.unsigned_abs()) }
        } else {
            Self { neg: false, mag: BigNat::from_u128(v as u128) }
        }
    }
    pub fn from_bignat(mag: BigNat, neg: bool) -> Self {
        if mag.is_zero() {
            Self::zero()
        } else {
            Self { neg, mag }
        }
    }
    pub fn is_zero(&self) -> bool {
        self.mag.is_zero()
    }
    pub fn is_neg(&self) -> bool {
        self.neg && !self.mag.is_zero()
    }
    pub fn is_nonneg(&self) -> bool {
        !self.is_neg()
    }
    pub fn abs(&self) -> BigNat {
        self.mag.clone()
    }
    pub fn to_i64(&self) -> Option<i64> {
        let u = self.mag.to_u64()?;
        if !self.neg {
            i64::try_from(u).ok()
        } else if u == (i64::MAX as u64) + 1 {
            Some(i64::MIN)
        } else {
            i64::try_from(u).ok().map(|x| -x)
        }
    }
    pub fn gcd(&self, other: &Self) -> BigNat {
        self.mag.gcd(&other.mag)
    }
    pub fn div_exact(&self, d: &BigNat) -> Self {
        let (q, _) = self.mag.div_rem(d);
        Self::from_bignat(q, self.neg)
    }
}

impl Neg for BigInt {
    type Output = Self;
    fn neg(self) -> Self {
        Self::from_bignat(self.mag, !self.neg)
    }
}

impl Add for BigInt {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        if self.neg == rhs.neg {
            Self::from_bignat(self.mag.add_ref(&rhs.mag), self.neg)
        } else {
            match self.mag.cmp(&rhs.mag) {
                Ordering::Equal => Self::zero(),
                Ordering::Greater => Self::from_bignat(self.mag.saturating_sub_ref(&rhs.mag), self.neg),
                Ordering::Less => Self::from_bignat(rhs.mag.saturating_sub_ref(&self.mag), rhs.neg),
            }
        }
    }
}

impl Sub for BigInt {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl Mul for BigInt {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::from_bignat(self.mag.mul_ref(&rhs.mag), self.neg ^ rhs.neg)
    }
}

impl Ord for BigInt {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.is_neg(), other.is_neg()) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => self.mag.cmp(&other.mag),
            (true, true) => other.mag.cmp(&self.mag),
        }
    }
}

impl PartialOrd for BigInt {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_neg() {
            write!(f, "-{}", self.mag)
        } else {
            write!(f, "{}", self.mag)
        }
    }
}

impl fmt::Debug for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BigInt({self})")
    }
}

/// Exact reduced rational number `num / den` with `den > 0` and `gcd(|num|, den) == 1`.
#[derive(Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BigRat {
    num: BigInt,
    den: BigNat,
}

impl BigRat {
    pub fn zero() -> Self {
        Self { num: BigInt::zero(), den: BigNat::one() }
    }
    pub fn one() -> Self {
        Self { num: BigInt::one(), den: BigNat::one() }
    }
    pub fn from_i64(v: i64) -> Self {
        Self { num: BigInt::from_i64(v), den: BigNat::one() }
    }
    pub fn from_frac(num: i64, den: i64) -> Result<Self, String> {
        Self::new(BigInt::from_i64(num), BigInt::from_i64(den))
    }
    pub fn new(mut num: BigInt, mut den: BigInt) -> Result<Self, String> {
        if den.is_zero() {
            return Err("division by zero in BigRat".into());
        }
        if den.is_neg() {
            num = -num;
            den = -den;
        }
        if num.is_zero() {
            return Ok(Self::zero());
        }
        let g = num.mag.gcd(&den.mag);
        let n = num.div_exact(&g);
        let (d, _) = den.mag.div_rem(&g);
        Ok(Self { num: n, den: d })
    }
    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }
    pub fn is_neg(&self) -> bool {
        self.num.is_neg()
    }
    pub fn is_nonneg(&self) -> bool {
        self.num.is_nonneg()
    }
    pub fn is_pos(&self) -> bool {
        !self.is_zero() && !self.is_neg()
    }
    pub fn num(&self) -> &BigInt {
        &self.num
    }
    pub fn den(&self) -> &BigNat {
        &self.den
    }
    pub fn to_f64_approx(&self) -> f64 {
        let n = self.num.to_i64().unwrap_or(0) as f64;
        let d = self.den.to_u64().unwrap_or(1) as f64;
        n / d
    }
}

impl Default for BigRat {
    fn default() -> Self {
        Self::zero()
    }
}

impl Neg for BigRat {
    type Output = Self;
    fn neg(self) -> Self {
        Self { num: -self.num, den: self.den }
    }
}

#[inline]
fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline]
fn bigrat_from_i128_u128(num: i128, den: u128) -> BigRat {
    if num == 0 {
        return BigRat::zero();
    }
    let neg = num < 0;
    let abs_n = num.unsigned_abs();
    if den == 1 {
        return BigRat {
            num: BigInt::from_bignat(BigNat::from_u128(abs_n), neg),
            den: BigNat::one(),
        };
    }
    let g = gcd_u128(abs_n, den);
    BigRat {
        num: BigInt::from_bignat(BigNat::from_u128(abs_n / g), neg),
        den: BigNat::from_u128(den / g),
    }
}

impl Add for BigRat {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        if self.is_zero() {
            return rhs;
        }
        if rhs.is_zero() {
            return self;
        }
        if let (Some(a), Some(b), Some(da), Some(db)) = (
            self.num.to_i64(),
            rhs.num.to_i64(),
            self.den.to_u64(),
            rhs.den.to_u64(),
        ) {
            if da == 1 && db == 1 {
                if let Some(s) = (a as i128).checked_add(b as i128) {
                    return bigrat_from_i128_u128(s, 1);
                }
            } else if da == db {
                if let Some(s) = (a as i128).checked_add(b as i128) {
                    return bigrat_from_i128_u128(s, da as u128);
                }
            } else if let (Some(t1), Some(t2), Some(d)) = (
                (a as i128).checked_mul(db as i128),
                (b as i128).checked_mul(da as i128),
                (da as u128).checked_mul(db as u128),
            ) {
                if let Some(s) = t1.checked_add(t2) {
                    return bigrat_from_i128_u128(s, d);
                }
            }
        }
        let n = self.num * BigInt::from_bignat(rhs.den.clone(), false)
            + rhs.num * BigInt::from_bignat(self.den.clone(), false);
        let d = BigInt::from_bignat(self.den.mul_ref(&rhs.den), false);
        Self::new(n, d).unwrap()
    }
}

impl Sub for BigRat {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl Mul for BigRat {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            return Self::zero();
        }
        if let (Some(a), Some(b), Some(da), Some(db)) = (
            self.num.to_i64(),
            rhs.num.to_i64(),
            self.den.to_u64(),
            rhs.den.to_u64(),
        ) {
            if let (Some(n), Some(d)) = (
                (a as i128).checked_mul(b as i128),
                (da as u128).checked_mul(db as u128),
            ) {
                return bigrat_from_i128_u128(n, d);
            }
        }
        let n = self.num * rhs.num;
        let d = BigInt::from_bignat(self.den.mul_ref(&rhs.den), false);
        Self::new(n, d).unwrap()
    }
}

impl Div for BigRat {
    type Output = Result<Self, String>;
    fn div(self, rhs: Self) -> Result<Self, String> {
        if rhs.is_zero() {
            return Err("BigRat division by zero".into());
        }
        if self.is_zero() {
            return Ok(Self::zero());
        }
        if let (Some(a), Some(b), Some(da), Some(db)) = (
            self.num.to_i64(),
            rhs.num.to_i64(),
            self.den.to_u64(),
            rhs.den.to_u64(),
        ) {
            let neg_b = b < 0;
            let abs_b = (b as i128).unsigned_abs();
            if let (Some(mut n), Some(d)) = (
                (a as i128).checked_mul(db as i128),
                (da as u128).checked_mul(abs_b),
            ) {
                if neg_b {
                    if let Some(nn) = n.checked_neg() {
                        n = nn;
                        return Ok(bigrat_from_i128_u128(n, d));
                    }
                } else {
                    return Ok(bigrat_from_i128_u128(n, d));
                }
            }
        }
        let n = self.num * BigInt::from_bignat(rhs.den, false);
        let d = BigInt::from_bignat(self.den, false) * rhs.num;
        Self::new(n, d)
    }
}

impl Rem for BigNat {
    type Output = Self;
    fn rem(self, rhs: Self) -> Self {
        self.div_rem(&rhs).1
    }
}

impl Ord for BigRat {
    fn cmp(&self, other: &Self) -> Ordering {
        let lhs = self.num.clone() * BigInt::from_bignat(other.den.clone(), false);
        let rhs = other.num.clone() * BigInt::from_bignat(self.den.clone(), false);
        lhs.cmp(&rhs)
    }
}

impl PartialOrd for BigRat {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for BigRat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den.is_one() {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

impl fmt::Debug for BigRat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BigRat({self})")
    }
}
