//! The bounds pass and its certificate.
//!
//! Interval arithmetic over the typed circuit, in wire order. For each wire it
//! derives the range the wire can take from the proved ranges of the wires its
//! gate reads, and it derives the largest absolute value any intermediate of
//! the gate can take: `|bias| + sum(|multiplier| * max|input|)`, which bounds
//! every product and every partial sum in any summation order.
//!
//! Two things are proved, and a circuit is refused when either cannot be:
//!
//! * every wire stays in its declared range;
//! * no intermediate exceeds the limit of the numeric profile. The limit is
//!   the largest magnitude the dtype computes integers exactly up to
//!   ([`exact_integer_limit`]), or the smaller `max_abs_intermediate` the
//!   caller declared.
//!
//! The analysis is sound and not complete: it ignores correlation between
//! wires, so a circuit that is in range for a reason intervals cannot see is
//! refused. `D - relu(D - relu(x))` is provable where
//! `relu(x) - relu(x - D)` is not.
//!
//! The proof is a [`BoundsCertificate`]: the proved range of every wire, which
//! a reader can re-check gate by gate. Its document reference is what
//! `bounds_certificate_ref` carries.

use serde_json::Value;

use crate::contracts::walk::Out;
use crate::contracts::{Dtype, NumericProfile, OverflowPolicy};
use crate::error::{ForgeError, Result};

use super::circuit::{Op, TypedCircuit};

const OP: &str = "ws.bounds";

/// The `schema` constant of a bounds certificate. A crate-local document, not
/// one of the nine PKG contracts.
pub const CERTIFICATE_SCHEMA_TAG: &str = "forge.intel.ws-bounds-certificate/1";

/// Host residual/activation precision classes, extending core dtypes with
/// lower-precision host formats (`fp16`, `bf16`) that bindings must qualify
/// against (`architecture/weight-space.md`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HostPrecision {
    /// 64-bit signed integer (`2^63 - 1` exact integer limit).
    Int64,
    /// IEEE-754 binary64 (`2^53` exact integer limit).
    Fp64,
    /// IEEE-754 binary32 (`2^24` exact integer limit).
    Fp32,
    /// IEEE-754 binary16 (`2^11 = 2048` exact integer limit).
    Fp16,
    /// Brain floating-point 16 (`2^8 = 256` exact integer limit).
    Bf16,
}

impl HostPrecision {
    /// Wire name of this host precision.
    pub fn as_str(self) -> &'static str {
        match self {
            HostPrecision::Int64 => "int64",
            HostPrecision::Fp64 => "fp64",
            HostPrecision::Fp32 => "fp32",
            HostPrecision::Fp16 => "fp16",
            HostPrecision::Bf16 => "bf16",
        }
    }

    /// Largest magnitude up to which every integer is exactly represented and
    /// sums/products of integers are exact: `2^63-1` (`int64`), `2^53`
    /// (`fp64`), `2^24` (`fp32`), `2^11 = 2048` (`fp16`), `2^8 = 256` (`bf16`).
    pub fn exact_integer_limit(self) -> u64 {
        match self {
            HostPrecision::Int64 => i64::MAX as u64,
            HostPrecision::Fp64 => 1 << 53,
            HostPrecision::Fp32 => 1 << 24,
            HostPrecision::Fp16 => 1 << 11,
            HostPrecision::Bf16 => 1 << 8,
        }
    }
}

impl From<Dtype> for HostPrecision {
    fn from(dtype: Dtype) -> Self {
        match dtype {
            Dtype::Int64 => HostPrecision::Int64,
            Dtype::Fp32 => HostPrecision::Fp32,
            Dtype::Fp64 => HostPrecision::Fp64,
        }
    }
}

/// The largest magnitude up to which the dtype represents every integer and
/// computes sums and products of integers exactly: `2^63 - 1` for `int64`,
/// `2^24` for `fp32`, `2^53` for `fp64`.
pub fn exact_integer_limit(dtype: Dtype) -> u64 {
    HostPrecision::from(dtype).exact_integer_limit()
}

/// Certifies that `circuit` stays within its declared wire ranges and within
/// the exact integer limit of `host_precision` (including `bf16` and `fp16`
/// host residual precisions). Returns the proved peak intermediate magnitude.
pub fn certify_for_host_precision(
    circuit: &TypedCircuit,
    profile: &NumericProfile,
    host_precision: HostPrecision,
) -> Result<BoundsCertificate> {
    let mut narrowed = profile.clone();
    let host_limit = host_precision.exact_integer_limit();
    let effective = match &profile.max_abs_intermediate {
        Some(text) => match text.parse::<u64>() {
            Ok(declared) if declared <= host_limit => declared,
            Ok(_) => {
                return Err(refuse(
                    "numeric_profile.max_abs_intermediate",
                    format!(
                        "{text} is above {host_limit}, the largest magnitude {} computes \
                         integers exactly up to",
                        host_precision.as_str()
                    ),
                ))
            }
            Err(_) => {
                return Err(refuse(
                    "numeric_profile.max_abs_intermediate",
                    format!("{text} does not fit 64 bits"),
                ))
            }
        },
        None => host_limit.min(exact_integer_limit(profile.dtype)),
    };
    narrowed.max_abs_intermediate = Some(effective.to_string());
    certify(circuit, &narrowed)
}

/// The proved range of one wire, in raw units.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireBound {
    /// The wire name.
    pub name: String,
    /// The declared range, `(min, max)`.
    pub declared: (i64, i64),
    /// The proved range, `(min, max)`, inside the declared one.
    pub proved: (i64, i64),
}

/// The proof that a circuit stays in range under a numeric profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundsCertificate {
    /// The circuit the proof is about.
    pub ir_digest: String,
    /// The dtype of the profile. The overflow policy is always `reject`.
    pub dtype: Dtype,
    /// The limit the intermediates were proved against.
    pub limit: u64,
    /// The proved bound on the absolute value of every intermediate.
    pub max_abs_intermediate: u64,
    /// One entry per wire, in wire order.
    pub wires: Vec<WireBound>,
}

impl BoundsCertificate {
    /// The profile the certificate proves: the dtype, `reject`, and the proved
    /// bound as `max_abs_intermediate`.
    pub fn numeric_profile(&self) -> NumericProfile {
        NumericProfile {
            dtype: self.dtype,
            overflow_policy: OverflowPolicy::Reject,
            max_abs_intermediate: Some(self.max_abs_intermediate.to_string()),
        }
    }

    /// The JSON form. Raw values are decimal strings: they are 64-bit.
    pub fn to_value(&self) -> Value {
        let wires = self
            .wires
            .iter()
            .map(|w| {
                Out::new()
                    .put("name", w.name.as_str())
                    .put("declared_min", w.declared.0.to_string())
                    .put("declared_max", w.declared.1.to_string())
                    .put("proved_min", w.proved.0.to_string())
                    .put("proved_max", w.proved.1.to_string())
                    .done()
            })
            .collect();
        Out::new()
            .put("schema", CERTIFICATE_SCHEMA_TAG)
            .put("ir_digest", self.ir_digest.as_str())
            .put("method", "interval_arithmetic")
            .put("dtype", self.dtype)
            .put("overflow_policy", OverflowPolicy::Reject)
            .put("limit", self.limit.to_string())
            .put(
                "max_abs_intermediate",
                self.max_abs_intermediate.to_string(),
            )
            .put("wires", Value::Array(wires))
            .done()
    }

    /// The canonical bytes of the certificate.
    pub fn canonical_bytes(&self) -> Result<Vec<u8>> {
        Ok(axon_canonical::canonical_bytes(&self.to_value())?)
    }

    /// The document reference: `cl22` of the canonical bytes. A content
    /// address of a document this crate wrote, not an evidence identity.
    pub fn doc_ref(&self) -> Result<String> {
        Ok(axon_canonical::cl22(&self.canonical_bytes()?))
    }
}

fn refuse(field: impl Into<String>, reason: impl Into<String>) -> ForgeError {
    ForgeError::refused(OP, field, reason)
}

/// Runs the bounds pass.
///
/// Refuses an overflow policy other than `reject` (the IR has no saturating
/// or wrapping gate), a declared `max_abs_intermediate` above what the dtype
/// computes exactly, a wire that can leave its declared range, and an
/// intermediate that can exceed the limit.
pub fn certify(circuit: &TypedCircuit, profile: &NumericProfile) -> Result<BoundsCertificate> {
    if profile.overflow_policy != OverflowPolicy::Reject {
        return Err(refuse(
            "numeric_profile.overflow_policy",
            format!(
                "{} is not built: the circuit has no saturating or wrapping gate, so the only \
                 policy is reject",
                profile.overflow_policy
            ),
        ));
    }
    let dtype_limit = exact_integer_limit(profile.dtype);
    let limit = match &profile.max_abs_intermediate {
        None => dtype_limit,
        Some(text) => match text.parse::<u64>() {
            Ok(declared) if declared <= dtype_limit => declared,
            _ => {
                return Err(refuse(
                    "numeric_profile.max_abs_intermediate",
                    format!(
                        "{text} is above {dtype_limit}, the largest magnitude {} computes \
                         integers exactly up to",
                        profile.dtype
                    ),
                ))
            }
        },
    };

    let mut proved: Vec<(i64, i64)> = Vec::with_capacity(circuit.wires().len());
    let mut wires = Vec::with_capacity(circuit.wires().len());
    let mut max_abs_intermediate = 0;
    for wire in circuit.wires() {
        // Wide enough that nothing below wraps before it is compared.
        let (low, high, peak): (i128, i128, u128) = match wire.op() {
            Op::Input => (
                i128::from(wire.min()),
                i128::from(wire.max()),
                u128::from(wire.min().unsigned_abs().max(wire.max().unsigned_abs())),
            ),
            Op::Relu { input } => {
                let (low, high) = proved[*input];
                let (low, high) = (low.max(0), high.max(0));
                (
                    i128::from(low),
                    i128::from(high),
                    high.unsigned_abs().into(),
                )
            }
            Op::Affine { bias, terms } => {
                let mut low = i128::from(*bias);
                let mut high = low;
                let mut peak = u128::from(bias.unsigned_abs());
                for (source, multiplier) in terms {
                    let (source_low, source_high) = proved[*source];
                    let a = i128::from(*multiplier) * i128::from(source_low);
                    let b = i128::from(*multiplier) * i128::from(source_high);
                    low = low.saturating_add(a.min(b));
                    high = high.saturating_add(a.max(b));
                    peak = peak.saturating_add(
                        u128::from(multiplier.unsigned_abs())
                            * u128::from(source_low.unsigned_abs().max(source_high.unsigned_abs())),
                    );
                }
                (low, high, peak)
            }
        };
        if peak > u128::from(limit) {
            return Err(refuse(
                "numeric_profile.max_abs_intermediate",
                format!(
                    "wire {:?} can reach an intermediate of magnitude {peak}, above the limit \
                     {limit} of the {} profile: the result would not be exact",
                    wire.name(),
                    profile.dtype
                ),
            ));
        }
        if low < i128::from(wire.min()) || high > i128::from(wire.max()) {
            return Err(refuse(
                format!("wires.{}", wire.name()),
                format!(
                    "the wire can overflow: it can take any value in [{low}, {high}], and its \
                     declared range is [{}, {}]",
                    wire.min(),
                    wire.max()
                ),
            ));
        }
        // `peak` bounds `|low|` and `|high|` and is at most `limit`, so all
        // three fit their 64-bit types.
        let range = (low as i64, high as i64);
        max_abs_intermediate = max_abs_intermediate.max(peak as u64);
        proved.push(range);
        wires.push(WireBound {
            name: wire.name().to_string(),
            declared: (wire.min(), wire.max()),
            proved: range,
        });
    }
    Ok(BoundsCertificate {
        ir_digest: circuit.ir_digest().to_string(),
        dtype: profile.dtype,
        limit,
        max_abs_intermediate,
        wires,
    })
}
