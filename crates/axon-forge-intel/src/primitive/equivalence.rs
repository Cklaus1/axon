//! The exact equivalence checker: are two normalized answers of one declared
//! type the same answer?
//!
//! Input: the record `{"left": A, "right": B}` where each of `A` and `B` is a
//! normalized answer `{"answer_type": <type>, "value": <canonical text>}`.
//! Output: the text `equal` or `not_equal`.
//!
//! The canonical form of each type is unique per value, so two normalized
//! answers are the same answer exactly when their canonical texts are the
//! same. The whole question is therefore whether the inputs are in canonical
//! form, and the guard decides it with recognizers written here, separately
//! from the normalizer's code: this file never calls the normalizer.
//!
//! The guard, not `execute`, answers every input that is not such a pair:
//!
//! * two answers of different declared types: `unsupported`;
//! * a value that is not in the canonical form of its type: `unsupported`;
//! * an answer type this revision does not declare: `unknown`.
//!
//! This is exact comparison only. Algebraic equivalence and comparison under
//! a tolerance are different checks and are not offered here.

use super::{
    AnswerType, Applicability, Context, ExecutionResult, ForgePrimitive, Native, ResourceEstimate,
    TypedValue,
};
use crate::contracts::ForgePrimitiveManifest;
use crate::error::Result;
use crate::proc::CancelToken;

/// The exact equivalence checker, `forge.intel.exact_equivalence@1`.
#[derive(Debug, Clone)]
pub struct ExactEquivalenceChecker(Native);

/// The checker's two outputs.
pub const EQUAL: &str = "equal";
/// See [`EQUAL`].
pub const NOT_EQUAL: &str = "not_equal";

impl ExactEquivalenceChecker {
    /// `<id>@<revision>` of this ForgePrimitive.
    pub const CAPABILITY: &'static str = "forge.intel.exact_equivalence@1";
    /// The checked-in manifest.
    pub const MANIFEST_JSON: &'static str =
        include_str!("../../manifests/exact-equivalence.manifest.json");
    /// The checked-in resource model the manifest names.
    pub const RESOURCE_MODEL_JSON: &'static str =
        include_str!("../../manifests/exact-equivalence.resource-model.json");
    /// The bytes of this source file, the artifact the manifest digests.
    pub const SOURCE: &'static [u8] = include_bytes!("equivalence.rs");

    /// Build it; refuses a manifest that does not describe this source.
    pub fn new() -> Result<ExactEquivalenceChecker> {
        Native::load(
            Self::CAPABILITY,
            Self::MANIFEST_JSON,
            Self::RESOURCE_MODEL_JSON,
            Self::SOURCE,
        )
        .map(ExactEquivalenceChecker)
    }

    /// The two canonical texts of an applicable input, or the guard's answer.
    fn pair<'a>(
        &self,
        input: &'a TypedValue,
    ) -> std::result::Result<(&'a str, &'a str), Applicability> {
        let [left, right] = input
            .closed_record(["left", "right"])
            .ok_or(Applicability::Unsupported)?;
        let answer = |side: &'a TypedValue| match side.closed_record(["answer_type", "value"]) {
            Some([TypedValue::Text(answer_type), TypedValue::Text(value)]) => {
                Ok((answer_type.as_str(), value.as_str()))
            }
            _ => Err(Applicability::Unsupported),
        };
        let (left_type, left_value) = answer(left)?;
        let (right_type, right_value) = answer(right)?;
        let left_type = AnswerType::from_wire(left_type).ok_or(Applicability::Unknown)?;
        let right_type = AnswerType::from_wire(right_type).ok_or(Applicability::Unknown)?;
        let max = self.0.model.max_input_units;
        if left_type != right_type
            || left_value.len() as u64 > max
            || right_value.len() as u64 > max
            || !is_canonical(left_type, left_value)
            || !is_canonical(right_type, right_value)
        {
            return Err(Applicability::Unsupported);
        }
        Ok((left_value, right_value))
    }
}

impl ForgePrimitive for ExactEquivalenceChecker {
    fn manifest(&self) -> &ForgePrimitiveManifest {
        &self.0.manifest
    }

    fn supports(&self, input: &TypedValue, _context: &Context) -> Applicability {
        match self.pair(input) {
            Ok(_) => Applicability::Applicable,
            Err(answer) => answer,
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
        self.0
            .execute(self.supports(input, context), context, cancellation, || {
                let (left, right) = self.pair(input).ok()?;
                let verdict = if left == right { EQUAL } else { NOT_EQUAL };
                // One step per byte recognized, on each side.
                Some((TypedValue::text(verdict), (left.len() + right.len()) as u64))
            })
    }
}

/// Whether `value` is the canonical text of an `answer_type`.
fn is_canonical(answer_type: AnswerType, value: &str) -> bool {
    match answer_type {
        AnswerType::Integer => is_canonical_integer(value),
        AnswerType::Decimal => match value.split_once('.') {
            None => is_canonical_integer(value),
            Some((whole, fraction)) => {
                let magnitude = whole.strip_prefix('-').unwrap_or(whole);
                is_natural(magnitude)
                    && !fraction.is_empty()
                    && fraction.bytes().all(|b| b.is_ascii_digit())
                    && !fraction.ends_with('0')
            }
        },
        AnswerType::Rational => {
            let Some((numerator, denominator)) = value.split_once('/') else {
                return false;
            };
            if !is_canonical_integer(numerator) || !is_natural(denominator) {
                return false;
            }
            let magnitude = numerator.strip_prefix('-').unwrap_or(numerator);
            match (magnitude.parse::<u128>(), denominator.parse::<u128>()) {
                (Ok(n), Ok(d)) => d != 0 && coprime(n, d),
                _ => false,
            }
        }
        AnswerType::Boolean => value == "true" || value == "false",
        AnswerType::Text => {
            !value.is_empty()
                && !value.starts_with(char::is_whitespace)
                && !value.ends_with(char::is_whitespace)
                && !value.contains("  ")
                && !value
                    .chars()
                    .any(|c| c.is_control() || c == '\u{2028}' || c == '\u{2029}')
        }
    }
}

/// Digits without a leading zero, or `0`.
fn is_natural(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) && (s == "0" || !s.starts_with('0'))
}

/// A natural number, or a minus sign and a non-zero natural number.
fn is_canonical_integer(s: &str) -> bool {
    match s.strip_prefix('-') {
        Some(magnitude) => is_natural(magnitude) && magnitude != "0",
        None => is_natural(s),
    }
}

/// Whether the greatest common divisor of `n` and `d` is 1 (binary method,
/// `d > 0`). Zero is coprime only to 1, which makes `0/1` the one zero.
fn coprime(mut n: u128, mut d: u128) -> bool {
    if n == 0 {
        return d == 1;
    }
    if (n | d) & 1 == 0 {
        return false;
    }
    n >>= n.trailing_zeros();
    d >>= d.trailing_zeros();
    while n != d {
        if n > d {
            n -= d;
            n >>= n.trailing_zeros();
        } else {
            d -= n;
            d >>= d.trailing_zeros();
        }
    }
    n == 1
}
