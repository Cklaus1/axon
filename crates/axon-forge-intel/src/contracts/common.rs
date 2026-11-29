//! Shapes shared by several contracts: the two status enumerations, the
//! evidence classes, the `fallback` union and the `metric` union.

use serde_json::Value;

use super::walk::{is_decimal_string, str_enum, Obj, Out};
use crate::error::{ForgeError, Result};

str_enum! {
    /// How an execution ended. Never to be read as a verification verdict.
    ExecutionStatus {
        Success => "SUCCESS",
        Error => "ERROR",
        Timeout => "TIMEOUT",
        Cancelled => "CANCELLED",
        Unsupported => "UNSUPPORTED",
    }
}

str_enum! {
    /// What a check established. `PASS` requires an execution `SUCCESS`.
    VerificationStatus {
        Pass => "PASS",
        Fail => "FAIL",
        Inconclusive => "INCONCLUSIVE",
        NotRun => "NOT_RUN",
    }
}

str_enum! {
    /// Evidence class labels. They are labels, not an order of trust, which is
    /// why this type has no `Ord`.
    EvidenceClass {
        E0 => "E0",
        E1 => "E1",
        E2 => "E2",
        E3 => "E3",
        E4 => "E4",
        E5 => "E5",
    }
}

impl EvidenceClass {
    /// Classes E3 to E5: a pass or fail in one of them must name an independent
    /// oracle and an external execution receipt (I007).
    pub fn needs_independent_oracle(self) -> bool {
        matches!(
            self,
            EvidenceClass::E3 | EvidenceClass::E4 | EvidenceClass::E5
        )
    }
}

/// What happens when a capability or pathway does not apply: `fallback` in the
/// manifest and the pathway graph. A two-branch closed `oneOf`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fallback {
    /// `{"mode": "refuse"}`
    Refuse,
    /// `{"mode": "capability", "capability_ref": ...}`
    Capability {
        /// The capability that takes over.
        capability_ref: String,
    },
}

impl Fallback {
    pub(crate) fn from_value(kind: &'static str, path: String, v: &Value) -> Result<Self> {
        let mut o = Obj::new(kind, path, v)?;
        let mode = o.req("mode")?;
        let out = match mode.as_str() {
            Some("refuse") => Fallback::Refuse,
            Some("capability") => Fallback::Capability {
                capability_ref: o.string("capability_ref", 1)?,
            },
            _ => return Err(o.refuse("mode", format!("{mode} is not one of refuse, capability"))),
        };
        // Closed per branch: `capability_ref` beside `refuse` is an unknown key.
        o.finish()?;
        Ok(out)
    }

    pub(crate) fn to_value(&self) -> Value {
        match self {
            Fallback::Refuse => Out::new().put("mode", "refuse").done(),
            Fallback::Capability { capability_ref } => Out::new()
                .put("mode", "capability")
                .put("capability_ref", capability_ref.as_str())
                .done(),
        }
    }
}

/// One reported quantity: a decimal string with a unit, or `null` with the
/// reason it is unknown (I021). Zero is a measurement, not a default.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Metric {
    /// `{"value": "<decimal>", "unit": ..., "sample_count"?: n}`
    Known {
        /// `^-?(0|[1-9][0-9]*)(\.[0-9]+)?$`
        value: String,
        /// The unit, non-empty.
        unit: String,
        /// How many samples the value summarises, at least 1.
        sample_count: Option<u64>,
    },
    /// `{"value": null, "unknown_reason": ...}`
    Unknown {
        /// Why the quantity is unknown, non-empty.
        unknown_reason: String,
    },
}

impl Metric {
    /// A known quantity without a sample count.
    pub fn known(value: impl Into<String>, unit: impl Into<String>) -> Metric {
        Metric::Known {
            value: value.into(),
            unit: unit.into(),
            sample_count: None,
        }
    }

    /// An unknown quantity with its reason.
    pub fn unknown(reason: impl Into<String>) -> Metric {
        Metric::Unknown {
            unknown_reason: reason.into(),
        }
    }

    /// Whether the quantity is unknown.
    pub fn is_unknown(&self) -> bool {
        matches!(self, Metric::Unknown { .. })
    }

    pub(crate) fn from_value(kind: &'static str, path: String, v: &Value) -> Result<Self> {
        let mut o = Obj::new(kind, path, v)?;
        // The key `value` must be present in both branches; a present `null`
        // selects the unknown branch, a string the known one.
        let value = o.req("value")?;
        let out = match value {
            Value::Null => Metric::Unknown {
                unknown_reason: o.string("unknown_reason", 1)?,
            },
            Value::String(s) => {
                if !is_decimal_string(s) {
                    return Err(o.refuse(
                        "value",
                        format!("{s:?} does not match pattern ^-?(0|[1-9][0-9]*)(\\.[0-9]+)?$"),
                    ));
                }
                Metric::Known {
                    value: s.clone(),
                    unit: o.string("unit", 1)?,
                    sample_count: o.uint_opt("sample_count", 1)?,
                }
            }
            other => {
                return Err(o.refuse(
                    "value",
                    format!("expected a decimal string or null, found {other}"),
                ))
            }
        };
        o.finish()?;
        Ok(out)
    }

    pub(crate) fn to_value(&self) -> Value {
        match self {
            Metric::Known {
                value,
                unit,
                sample_count,
            } => Out::new()
                .put("value", value.as_str())
                .put("unit", unit.as_str())
                .opt("sample_count", *sample_count)
                .done(),
            Metric::Unknown { unknown_reason } => Out::new()
                .put("value", Value::Null)
                .put("unknown_reason", unknown_reason.as_str())
                .done(),
        }
    }
}

/// A semantic-layer refusal unless `s` is a canonical [`super::ids::Ref`].
pub(crate) fn require_ref(kind: &'static str, path: &str, s: &str) -> Result<()> {
    if super::ids::is_ref(s) {
        Ok(())
    } else {
        Err(ForgeError::semantic(
            kind,
            path,
            format!("{s:?} is not a canonical reference (cl22|acf1|sha256):<64 lowercase hex>"),
        ))
    }
}

/// A semantic-layer refusal unless `s` is `<experiment_id>@<plan_ref>`.
pub(crate) fn require_experiment_ref(kind: &'static str, path: &str, s: &str) -> Result<()> {
    if super::ids::ExperimentRef::parse(s).is_some() {
        Ok(())
    } else {
        Err(ForgeError::semantic(
            kind,
            path,
            format!("{s:?} is not <experiment_id>@cl22:<64 lowercase hex>"),
        ))
    }
}
