//! Exact rational & decimal calculator ForgePrimitive
//! (`forge.intel.exact_calculator@1`).
//!
//! Evaluates bounded arithmetic expressions using exact `i128` reduced
//! fractions — never IEEE-754 floating-point arithmetic. Terminating decimals
//! are emitted exactly; non-terminating rationals report `"decimal": null`
//! rather than rounding.

use std::collections::BTreeMap;

use crate::contracts::ForgePrimitiveManifest;
use crate::error::Result;
use crate::primitive::{
    Applicability, Context, ExecutionResult, ForgePrimitive, Native, ResourceEstimate, TypedValue,
};
use crate::proc::CancelToken;

/// The capability reference this ForgePrimitive implements.
pub const CAPABILITY: &str = "forge.intel.exact_calculator@1";

/// Maximum expression length in bytes.
pub const MAX_EXPRESSION_BYTES: usize = 2048;

/// Maximum recursive nesting depth.
const MAX_DEPTH: usize = 32;

/// Maximum exponent magnitude for `^`.
const MAX_EXP: i128 = 64;

const MANIFEST_JSON: &str = include_str!("../../manifests/exact-calculator.manifest.json");
const MODEL_JSON: &str = include_str!("../../manifests/exact-calculator.resource-model.json");
const SOURCE: &[u8] = include_bytes!("calculator.rs");

/// Exact rational & decimal calculator ForgePrimitive.
#[derive(Debug, Clone)]
pub struct ExactCalculator {
    native: Native,
}

impl ExactCalculator {
    /// Embedded checked-in manifest JSON.
    pub const MANIFEST_JSON: &'static str = MANIFEST_JSON;
    /// Embedded source bytes hashed by the manifest's `artifact_digest`.
    pub const SOURCE: &'static [u8] = SOURCE;

    /// Load the checked-in manifest and verify its `artifact_digest` against
    /// this source file.
    pub fn new() -> Result<Self> {
        Ok(Self {
            native: Native::load(CAPABILITY, MANIFEST_JSON, MODEL_JSON, SOURCE)?,
        })
    }
}

impl ForgePrimitive for ExactCalculator {
    fn manifest(&self) -> &ForgePrimitiveManifest {
        &self.native.manifest
    }

    fn supports(&self, input: &TypedValue, _context: &Context) -> Applicability {
        match parse_input(input) {
            Some(expr) if expr.len() <= MAX_EXPRESSION_BYTES && lex(expr).is_some() => {
                Applicability::Applicable
            }
            _ => Applicability::Unsupported,
        }
    }

    fn estimate(&self, input: &TypedValue, context: &Context) -> ResourceEstimate {
        self.native.estimate(self.supports(input, context))
    }

    fn execute(
        &self,
        input: &TypedValue,
        context: &Context,
        cancellation: &CancelToken,
    ) -> ExecutionResult {
        let app = self.supports(input, context);
        self.native.execute(app, context, cancellation, || {
            let expr = parse_input(input)?;
            let (rat, steps) = evaluate(expr)?;
            let mut out = BTreeMap::new();
            out.insert("rational".into(), TypedValue::Text(rat.format_rational()));
            out.insert("integer".into(), TypedValue::Boolean(rat.den == 1));
            out.insert(
                "decimal".into(),
                match rat.format_exact_decimal() {
                    Some(d) => TypedValue::Text(d),
                    None => TypedValue::Null,
                },
            );
            Some((TypedValue::Record(out), steps))
        })
    }
}

fn parse_input(input: &TypedValue) -> Option<&str> {
    let TypedValue::Record(map) = input else {
        return None;
    };
    if map.len() != 1 {
        return None;
    }
    match map.get("expression")? {
        TypedValue::Text(s) if !s.trim().is_empty() => Some(s.as_str()),
        _ => None,
    }
}

/// Reduced exact rational `num / den` with `den > 0` and `gcd(|num|, den) == 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExactRational {
    pub num: i128,
    pub den: i128,
}

impl ExactRational {
    fn new(num: i128, den: i128) -> Option<Self> {
        if den == 0 {
            return None;
        }
        let (num, den) = if den < 0 {
            (num.checked_neg()?, den.checked_neg()?)
        } else {
            (num, den)
        };
        if num == 0 {
            return Some(Self { num: 0, den: 1 });
        }
        let g = gcd_u128(num.unsigned_abs(), den.unsigned_abs()) as i128;
        Some(Self {
            num: num / g,
            den: den / g,
        })
    }

    fn add(self, rhs: Self) -> Option<Self> {
        let g = gcd_u128(self.den.unsigned_abs(), rhs.den.unsigned_abs()) as i128;
        let a = self.num.checked_mul(rhs.den / g)?;
        let b = rhs.num.checked_mul(self.den / g)?;
        let num = a.checked_add(b)?;
        let den = (self.den / g).checked_mul(rhs.den)?;
        Self::new(num, den)
    }

    fn sub(self, rhs: Self) -> Option<Self> {
        self.add(Self {
            num: rhs.num.checked_neg()?,
            den: rhs.den,
        })
    }

    fn mul(self, rhs: Self) -> Option<Self> {
        let g1 = gcd_u128(self.num.unsigned_abs(), rhs.den.unsigned_abs()) as i128;
        let g2 = gcd_u128(rhs.num.unsigned_abs(), self.den.unsigned_abs()) as i128;
        let num = (self.num / g1).checked_mul(rhs.num / g2)?;
        let den = (self.den / g2).checked_mul(rhs.den / g1)?;
        Self::new(num, den)
    }

    fn div(self, rhs: Self) -> Option<Self> {
        if rhs.num == 0 {
            return None;
        }
        self.mul(Self::new(rhs.den, rhs.num)?)
    }

    fn pow(self, exp: Self) -> Option<Self> {
        if exp.den != 1 || exp.num.abs() > MAX_EXP {
            return None;
        }
        let n = exp.num;
        if n == 0 {
            return Some(Self { num: 1, den: 1 });
        }
        let (base, power) = if n < 0 {
            if self.num == 0 {
                return None;
            }
            (Self::new(self.den, self.num)?, (-n) as u32)
        } else {
            (self, n as u32)
        };
        let num = base.num.checked_pow(power)?;
        let den = base.den.checked_pow(power)?;
        Self::new(num, den)
    }

    /// Canonical rational text (`"n"` when integer, else `"n/d"`).
    pub fn format_rational(self) -> String {
        if self.den == 1 {
            self.num.to_string()
        } else {
            format!("{}/{}", self.num, self.den)
        }
    }

    /// Exact terminating decimal string when `den` divides a power of 10, else `None`.
    pub fn format_exact_decimal(self) -> Option<String> {
        if self.den == 1 {
            return Some(self.num.to_string());
        }
        let mut d = self.den as u128;
        let mut twos = 0u32;
        let mut fives = 0u32;
        while d % 2 == 0 {
            d /= 2;
            twos += 1;
        }
        while d % 5 == 0 {
            d /= 5;
            fives += 1;
        }
        if d != 1 {
            return None;
        }
        let scale = twos.max(fives);
        let mult = if twos > fives {
            5u128.checked_pow(twos - fives)?
        } else {
            2u128.checked_pow(fives - twos)?
        };
        let neg = self.num < 0;
        let scaled = self.num.unsigned_abs().checked_mul(mult)?;
        let digits = scaled.to_string();
        let scale = scale as usize;
        let mut out = String::new();
        if neg {
            out.push('-');
        }
        if digits.len() <= scale {
            out.push_str("0.");
            for _ in 0..(scale - digits.len()) {
                out.push('0');
            }
            out.push_str(&digits);
        } else {
            let split = digits.len() - scale;
            out.push_str(&digits[..split]);
            out.push('.');
            out.push_str(&digits[split..]);
        }
        while out.ends_with('0') {
            out.pop();
        }
        if out.ends_with('.') {
            out.pop();
        }
        Some(out)
    }
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    Num(ExactRational),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Comma,
    Ident(String),
}

fn lex(src: &str) -> Option<Vec<Tok>> {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match b {
            b'+' => {
                out.push(Tok::Plus);
                i += 1;
            }
            b'-' => {
                out.push(Tok::Minus);
                i += 1;
            }
            b'*' => {
                out.push(Tok::Star);
                i += 1;
            }
            b'/' => {
                out.push(Tok::Slash);
                i += 1;
            }
            b'^' => {
                out.push(Tok::Caret);
                i += 1;
            }
            b'(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            b',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            b'0'..=b'9' => {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let mut frac_digits = 0u32;
                let mut num_str = String::from(&src[start..i]);
                if i < bytes.len() && bytes[i] == b'.' {
                    i += 1;
                    let frac_start = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == frac_start {
                        return None;
                    }
                    frac_digits = (i - frac_start) as u32;
                    num_str.push_str(&src[frac_start..i]);
                }
                let num = num_str.parse::<i128>().ok()?;
                let den = 10i128.checked_pow(frac_digits)?;
                out.push(Tok::Num(ExactRational::new(num, den)?));
            }
            b'a'..=b'z' | b'A'..=b'Z' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
                    i += 1;
                }
                let ident = src[start..i].to_ascii_lowercase();
                if !matches!(ident.as_str(), "abs" | "gcd" | "lcm" | "mod") {
                    return None;
                }
                out.push(Tok::Ident(ident));
            }
            _ => return None,
        }
    }
    if out.is_empty() {
        return None;
    }
    Some(out)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    steps: u64,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos)?.clone();
        self.pos += 1;
        self.steps += 1;
        Some(t)
    }

    fn parse_expr(&mut self, depth: usize) -> Option<ExactRational> {
        if depth > MAX_DEPTH {
            return None;
        }
        let mut lhs = self.parse_term(depth + 1)?;
        while let Some(tok) = self.peek() {
            match tok {
                Tok::Plus => {
                    self.next();
                    let rhs = self.parse_term(depth + 1)?;
                    lhs = lhs.add(rhs)?;
                }
                Tok::Minus => {
                    self.next();
                    let rhs = self.parse_term(depth + 1)?;
                    lhs = lhs.sub(rhs)?;
                }
                _ => break,
            }
        }
        Some(lhs)
    }

    fn parse_term(&mut self, depth: usize) -> Option<ExactRational> {
        if depth > MAX_DEPTH {
            return None;
        }
        let mut lhs = self.parse_power(depth + 1)?;
        while let Some(tok) = self.peek() {
            match tok {
                Tok::Star => {
                    self.next();
                    let rhs = self.parse_power(depth + 1)?;
                    lhs = lhs.mul(rhs)?;
                }
                Tok::Slash => {
                    self.next();
                    let rhs = self.parse_power(depth + 1)?;
                    lhs = lhs.div(rhs)?;
                }
                _ => break,
            }
        }
        Some(lhs)
    }

    fn parse_power(&mut self, depth: usize) -> Option<ExactRational> {
        if depth > MAX_DEPTH {
            return None;
        }
        let base = self.parse_unary(depth + 1)?;
        if matches!(self.peek(), Some(Tok::Caret)) {
            self.next();
            let exp = self.parse_power(depth + 1)?;
            return base.pow(exp);
        }
        Some(base)
    }

    fn parse_unary(&mut self, depth: usize) -> Option<ExactRational> {
        if depth > MAX_DEPTH {
            return None;
        }
        match self.peek() {
            Some(Tok::Plus) => {
                self.next();
                self.parse_unary(depth + 1)
            }
            Some(Tok::Minus) => {
                self.next();
                let v = self.parse_unary(depth + 1)?;
                ExactRational::new(v.num.checked_neg()?, v.den)
            }
            _ => self.parse_primary(depth + 1),
        }
    }

    fn parse_primary(&mut self, depth: usize) -> Option<ExactRational> {
        if depth > MAX_DEPTH {
            return None;
        }
        match self.next()? {
            Tok::Num(r) => Some(r),
            Tok::LParen => {
                let v = self.parse_expr(depth + 1)?;
                if !matches!(self.next(), Some(Tok::RParen)) {
                    return None;
                }
                Some(v)
            }
            Tok::Ident(name) => {
                if !matches!(self.next(), Some(Tok::LParen)) {
                    return None;
                }
                let mut args = vec![self.parse_expr(depth + 1)?];
                while matches!(self.peek(), Some(Tok::Comma)) {
                    self.next();
                    args.push(self.parse_expr(depth + 1)?);
                }
                if !matches!(self.next(), Some(Tok::RParen)) {
                    return None;
                }
                eval_fn(&name, &args)
            }
            _ => None,
        }
    }
}

fn eval_fn(name: &str, args: &[ExactRational]) -> Option<ExactRational> {
    match (name, args) {
        ("abs", [a]) => ExactRational::new(a.num.checked_abs()?, a.den),
        ("gcd", [a, b]) if a.den == 1 && b.den == 1 => {
            let g = gcd_u128(a.num.unsigned_abs(), b.num.unsigned_abs());
            ExactRational::new(i128::try_from(g).ok()?, 1)
        }
        ("lcm", [a, b]) if a.den == 1 && b.den == 1 => {
            if a.num == 0 || b.num == 0 {
                return Some(ExactRational { num: 0, den: 1 });
            }
            let ua = a.num.unsigned_abs();
            let ub = b.num.unsigned_abs();
            let g = gcd_u128(ua, ub);
            let lcm = (ua / g).checked_mul(ub)?;
            ExactRational::new(i128::try_from(lcm).ok()?, 1)
        }
        ("mod", [a, b]) if a.den == 1 && b.den == 1 && b.num != 0 => {
            let r = a.num.checked_rem_euclid(b.num.checked_abs()?)?;
            ExactRational::new(r, 1)
        }
        _ => None,
    }
}

/// Evaluate an exact arithmetic expression string.
pub fn evaluate(expr: &str) -> Option<(ExactRational, u64)> {
    let toks = lex(expr)?;
    let mut parser = Parser {
        toks,
        pos: 0,
        steps: 0,
    };
    let val = parser.parse_expr(0)?;
    if parser.pos != parser.toks.len() {
        return None;
    }
    Some((val, parser.steps))
}
