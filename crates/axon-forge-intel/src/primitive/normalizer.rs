//! The answer normalizer: a raw answer string to the canonical form of a
//! declared answer type.
//!
//! Input: the record `{"answer_type": <type>, "raw": <text>}`. Output: the
//! record `{"answer_type": <type>, "value": <canonical text>}`.
//!
//! Canonical forms (surrounding whitespace of the raw answer is ignored):
//!
//! | type | accepted | canonical |
//! |---|---|---|
//! | `integer` | `[+-]digits` | no `+`, no leading zero, `0` for any zero |
//! | `decimal` | `[+-]digits[.digits]` | as integer, and no trailing fractional zero; `1.50` is `1.5`, `2.0` is `2` |
//! | `rational` | `[+-]digits` or `[+-]digits/[+-]digits`, spaces around `/` | `p/q` in lowest terms, `q > 0`; `0/1` for zero |
//! | `boolean` | `true`, `false`, any ASCII case | `true`, `false` |
//! | `text` | one line without control characters | runs of spaces and tabs become one space |
//!
//! Anything else is out of type and the guard answers `unsupported`: an
//! exponent, a thousands separator, a zero denominator, a rational whose
//! numerator or denominator does not fit 128 bits, an empty or multi-line
//! text. A type this revision does not declare is answered `unknown`.

use super::{
    AnswerType, Applicability, Context, ExecutionResult, ForgePrimitive, Native, ResourceEstimate,
    TypedValue,
};
use crate::contracts::ForgePrimitiveManifest;
use crate::error::Result;
use crate::proc::CancelToken;

/// The answer normalizer, `forge.intel.answer_normalizer@1`.
#[derive(Debug, Clone)]
pub struct AnswerNormalizer(Native);

/// What the guard found in an input.
enum Parsed {
    /// Not the input record, too long, or out of type.
    Unsupported,
    /// An answer type this revision does not declare.
    Unknown,
    /// The canonical form, with the steps it took.
    Canonical(AnswerType, String, u64),
}

impl AnswerNormalizer {
    /// `<id>@<revision>` of this ForgePrimitive.
    pub const CAPABILITY: &'static str = "forge.intel.answer_normalizer@1";
    /// The checked-in manifest.
    pub const MANIFEST_JSON: &'static str =
        include_str!("../../manifests/answer-normalizer.manifest.json");
    /// The checked-in resource model the manifest names.
    pub const RESOURCE_MODEL_JSON: &'static str =
        include_str!("../../manifests/answer-normalizer.resource-model.json");
    /// The bytes of this source file, the artifact the manifest digests.
    pub const SOURCE: &'static [u8] = include_bytes!("normalizer.rs");

    /// Build it; refuses a manifest that does not describe this source.
    pub fn new() -> Result<AnswerNormalizer> {
        Native::load(
            Self::CAPABILITY,
            Self::MANIFEST_JSON,
            Self::RESOURCE_MODEL_JSON,
            Self::SOURCE,
        )
        .map(AnswerNormalizer)
    }

    fn parse(&self, input: &TypedValue) -> Parsed {
        let Some([TypedValue::Text(answer_type), TypedValue::Text(raw)]) =
            input.closed_record(["answer_type", "raw"])
        else {
            return Parsed::Unsupported;
        };
        let Some(answer_type) = AnswerType::from_wire(answer_type) else {
            return Parsed::Unknown;
        };
        if raw.len() as u64 > self.0.model.max_input_units {
            return Parsed::Unsupported;
        }
        match canonical(answer_type, raw) {
            Some((value, extra_steps)) => {
                Parsed::Canonical(answer_type, value, raw.len() as u64 + extra_steps)
            }
            None => Parsed::Unsupported,
        }
    }
}

impl ForgePrimitive for AnswerNormalizer {
    fn manifest(&self) -> &ForgePrimitiveManifest {
        &self.0.manifest
    }

    fn supports(&self, input: &TypedValue, _context: &Context) -> Applicability {
        match self.parse(input) {
            Parsed::Canonical(..) => Applicability::Applicable,
            Parsed::Unsupported => Applicability::Unsupported,
            Parsed::Unknown => Applicability::Unknown,
        }
    }

    fn estimate(&self, input: &TypedValue, context: &Context) -> ResourceEstimate {
        self.0.estimate(self.supports(input, context))
    }

    fn execute(
        &self,
        input: &TypedValue,
        context: &Context,
        cancellation: &CancelToken,
    ) -> ExecutionResult {
        self.0.execute(
            self.supports(input, context),
            context,
            cancellation,
            || match self.parse(input) {
                Parsed::Canonical(answer_type, value, steps) => Some((
                    TypedValue::record([
                        ("answer_type", TypedValue::text(answer_type.as_str())),
                        ("value", TypedValue::Text(value)),
                    ]),
                    steps,
                )),
                Parsed::Unsupported | Parsed::Unknown => None,
            },
        )
    }
}

/// The canonical form of `raw` as an `answer_type`, with the steps used
/// beyond one per input byte; `None` when `raw` is out of type.
fn canonical(answer_type: AnswerType, raw: &str) -> Option<(String, u64)> {
    let trimmed = raw.trim();
    match answer_type {
        AnswerType::Integer => {
            let (negative, digits) = signed_digits(trimmed)?;
            Some((
                with_sign(negative, strip_leading_zeros(digits).to_string()),
                0,
            ))
        }
        AnswerType::Decimal => {
            let (negative, body) = sign(trimmed);
            let (whole, fraction) = match body.split_once('.') {
                Some((whole, fraction)) => (whole, fraction),
                None => (body, ""),
            };
            if !all_digits(whole) || (body.contains('.') && !all_digits(fraction)) {
                return None;
            }
            let whole = strip_leading_zeros(whole);
            let fraction = fraction.trim_end_matches('0');
            let magnitude = if fraction.is_empty() {
                whole.to_string()
            } else {
                format!("{whole}.{fraction}")
            };
            Some((with_sign(negative, magnitude), 0))
        }
        AnswerType::Rational => {
            let (numerator, denominator) = match trimmed.split_once('/') {
                Some((n, d)) => (n.trim_end(), d.trim_start()),
                None => (trimmed, "1"),
            };
            let (n_negative, n_digits) = signed_digits(numerator)?;
            let (d_negative, d_digits) = signed_digits(denominator)?;
            let n: u128 = strip_leading_zeros(n_digits).parse().ok()?;
            let d: u128 = strip_leading_zeros(d_digits).parse().ok()?;
            if d == 0 {
                return None;
            }
            let (divisor, steps) = gcd(n, d);
            let magnitude = format!("{}/{}", n / divisor, d / divisor);
            let negative = n != 0 && (n_negative != d_negative);
            Some((
                if negative {
                    format!("-{magnitude}")
                } else {
                    magnitude
                },
                steps,
            ))
        }
        AnswerType::Boolean => {
            if trimmed.eq_ignore_ascii_case("true") {
                Some(("true".to_string(), 0))
            } else if trimmed.eq_ignore_ascii_case("false") {
                Some(("false".to_string(), 0))
            } else {
                None
            }
        }
        AnswerType::Text => {
            if trimmed.is_empty() {
                return None;
            }
            let mut out = String::with_capacity(trimmed.len());
            let mut in_gap = false;
            for c in trimmed.chars() {
                if c == ' ' || c == '\t' {
                    in_gap = true;
                    continue;
                }
                if c.is_control() || c == '\u{2028}' || c == '\u{2029}' {
                    return None;
                }
                if in_gap {
                    out.push(' ');
                    in_gap = false;
                }
                out.push(c);
            }
            Some((out, 0))
        }
    }
}

fn sign(s: &str) -> (bool, &str) {
    match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    }
}

fn all_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// `[+-]digits`, as (negative, digits).
fn signed_digits(s: &str) -> Option<(bool, &str)> {
    let (negative, digits) = sign(s);
    all_digits(digits).then_some((negative, digits))
}

/// `digits` without leading zeros; `"0"` when it is all zeros.
fn strip_leading_zeros(digits: &str) -> &str {
    let stripped = digits.trim_start_matches('0');
    if stripped.is_empty() {
        "0"
    } else {
        stripped
    }
}

/// `magnitude` with a minus sign, unless it is zero.
fn with_sign(negative: bool, magnitude: String) -> String {
    if negative && magnitude != "0" {
        format!("-{magnitude}")
    } else {
        magnitude
    }
}

/// Euclid's algorithm on `d > 0`: the divisor and the number of iterations.
fn gcd(mut a: u128, mut b: u128) -> (u128, u64) {
    let mut steps = 0;
    while b != 0 {
        (a, b) = (b, a % b);
        steps += 1;
    }
    (a, steps)
}
