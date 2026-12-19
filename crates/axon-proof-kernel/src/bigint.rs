//! Exact arbitrary-precision `BigNat`, `BigInt`, and `BigRat` for Layer-0 TCB.
//!
//! Zero external crates: keeps `axon-proof-kernel` self-contained (`P-I1`) and
//! guarantees zero silent overflow in kernel `Nat` reduction and `C2`/`C3`
//! exact rational polynomial certificate verification (`P-I4`, `P-I12`).

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Rem, Sub};

/// Arbitrary-precision non-negative integer in little-endian base-2^32 limbs.
#[derive(Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct BigNat {
    limbs: Vec<u32>,
}

impl BigNat {
    pub fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    pub fn one() -> Self {
        Self { limbs: vec![1] }
    }

    pub fn from_u64(v: u64) -> Self {
        if v == 0 {
            Self::zero()
        } else if v <= u32::MAX as u64 {
            Self { limbs: vec![v as u32] }
        } else {
            Self {
                limbs: vec![v as u32, (v >> 32) as u32],
            }
        }
    }

    pub fn from_u128(mut v: u128) -> Self {
        let mut limbs = Vec::new();
        while v > 0 {
            limbs.push(v as u32);
            v >>= 32;
        }
        Self { limbs }
    }

    pub fn parse_decimal(s: &str) -> Result<Self, String> {
        let s = s.trim();
        if s.is_empty() {
            return Err("empty decimal".into());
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

    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    pub fn is_one(&self) -> bool {
        self.limbs.len() == 1 && self.limbs[0] == 1
    }

    pub fn to_u64(&self) -> Option<u64> {
        match self.limbs.len() {
            0 => Some(0),
            1 => Some(self.limbs[0] as u64),
            2 => Some((self.limbs[0] as u64) | ((self.limbs[1] as u64) << 32)),
            _ => None,
        }
    }

    pub fn bit_len(&self) -> usize {
        match self.limbs.last() {
            None => 0,
            Some(&top) => (self.limbs.len() - 1) * 32 + (32 - top.leading_zeros() as usize),
        }
    }

    fn trim(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    pub fn add_ref(&self, other: &Self) -> Self {
        let n = self.limbs.len().max(other.limbs.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u64;
        for i in 0..n {
            let a = *self.limbs.get(i).unwrap_or(&0) as u64;
            let b = *other.limbs.get(i).unwrap_or(&0) as u64;
            let sum = a + b + carry;
            out.push(sum as u32);
            carry = sum >> 32;
        }
        if carry > 0 {
            out.push(carry as u32);
        }
        Self { limbs: out }
    }

    /// Lean `Nat` saturating subtraction: `a - b = 0` when `a <= b`.
    pub fn saturating_sub_ref(&self, other: &Self) -> Self {
        if self <= other {
            return Self::zero();
        }
        let mut out = Vec::with_capacity(self.limbs.len());
        let mut borrow = 0i64;
        for i in 0..self.limbs.len() {
            let a = self.limbs[i] as i64;
            let b = *other.limbs.get(i).unwrap_or(&0) as i64;
            let mut diff = a - b - borrow;
            if diff < 0 {
                diff += 1i64 << 32;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(diff as u32);
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    pub fn mul_ref(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0u32; self.limbs.len() + other.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0u64;
            for (j, &b) in other.limbs.iter().enumerate() {
                let prod = (a as u64) * (b as u64) + (out[i + j] as u64) + carry;
                out[i + j] = prod as u32;
                carry = prod >> 32;
            }
            out[i + other.limbs.len()] = carry as u32;
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn shl_one(&mut self, bit: u32) {
        let mut carry = bit & 1;
        for l in &mut self.limbs {
            let next_carry = *l >> 31;
            *l = (*l << 1) | carry;
            carry = next_carry;
        }
        if carry != 0 {
            self.limbs.push(carry);
        }
    }

    fn get_bit(&self, idx: usize) -> u32 {
        let limb = idx / 32;
        let bit = idx % 32;
        (*self.limbs.get(limb).unwrap_or(&0) >> bit) & 1
    }

    fn set_bit(&mut self, idx: usize) {
        let limb = idx / 32;
        let bit = idx % 32;
        if limb >= self.limbs.len() {
            self.limbs.resize(limb + 1, 0);
        }
        self.limbs[limb] |= 1u32 << bit;
    }

    /// Euclidean division returning `(quot, rem)`. Lean convention: `a / 0 = 0`, `a % 0 = a`.
    pub fn div_rem(&self, divisor: &Self) -> (Self, Self) {
        if divisor.is_zero() {
            return (Self::zero(), self.clone());
        }
        if self < divisor {
            return (Self::zero(), self.clone());
        }
        if let (Some(a), Some(b)) = (self.to_u64(), divisor.to_u64()) {
            return (Self::from_u64(a / b), Self::from_u64(a % b));
        }
        let mut q = Self::zero();
        let mut r = Self::zero();
        for bit_idx in (0..self.bit_len()).rev() {
            r.shl_one(self.get_bit(bit_idx));
            if &r >= divisor {
                r = r.saturating_sub_ref(divisor);
                q.set_bit(bit_idx);
            }
        }
        q.trim();
        r.trim();
        (q, r)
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
        self.limbs
            .len()
            .cmp(&other.limbs.len())
            .then_with(|| self.limbs.iter().rev().cmp(other.limbs.iter().rev()))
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

impl Add for BigRat {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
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
