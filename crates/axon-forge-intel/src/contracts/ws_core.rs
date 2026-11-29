//! `WeightSpaceCore` (`weight-space-core.schema.json`).

use serde_json::Value;

use super::walk::{
    is_artifact_id, is_digit_string, is_sha256_digest, str_enum, wire_list, ArrayRule, Obj, Out,
};
use super::{Contract, ContractKind};
use crate::error::Result;

const K: &str = "weight-space-core";
/// The `schema` constant of a weight-space core.
pub const SCHEMA_TAG: &str = "forge.intel.ws-core/1";

str_enum! {
    /// A wire type of the circuit. `register` is a data name the schema
    /// mandates, not an operation.
    WireType {
        Bool => "bool",
        BoundedInt => "bounded_int",
        FixedDecimal => "fixed_decimal",
        OneHotSymbol => "one_hot_symbol",
        Register => "register",
        Tensor => "tensor",
    }
}

str_enum! {
    /// The numeric type the circuit is evaluated in.
    Dtype {
        Int64 => "int64",
        Fp32 => "fp32",
        Fp64 => "fp64",
    }
}

str_enum! {
    /// What happens when an intermediate leaves its range.
    OverflowPolicy {
        Reject => "reject",
        Saturate => "saturate",
        WrapDeclared => "wrap_declared",
    }
}

str_enum! {
    /// How exactness was established. There is no `approximate` (I014).
    Exactness {
        ProvedWithinDomain => "proved_within_domain",
        EmpiricallyQualified => "empirically_qualified",
    }
}

str_enum! {
    /// A lowering of the circuit. `native_integer` is always present (I015).
    Lowering {
        NativeInteger => "native_integer",
        SparseTensor => "sparse_tensor",
        FusedKernel => "fused_kernel",
        LayerwiseResidual => "layerwise_residual",
    }
}

/// The declared numeric profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NumericProfile {
    pub dtype: Dtype,
    pub overflow_policy: OverflowPolicy,
    /// `^[0-9]+$`
    pub max_abs_intermediate: Option<String>,
}

/// A portable fixed-coefficient circuit. `mutable_parameters` is the constant
/// `false` (I014) and is not a field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightSpaceCore {
    /// `^[a-z][a-z0-9_.-]{0,127}$`
    pub id: String,
    pub revision: String,
    pub micromachine_ref: String,
    /// `^sha256:[0-9a-f]{64}$`
    pub ir_digest: String,
    /// At least one; unique.
    pub wire_types: Vec<WireType>,
    pub numeric_profile: NumericProfile,
    pub bounds_certificate_ref: String,
    pub exactness: Exactness,
    pub exactness_domain: Option<String>,
    /// At least one.
    pub exactness_evidence_refs: Vec<String>,
    pub native_reference_ref: String,
    /// At least one; unique; contains `native_integer`.
    pub lowerings: Vec<Lowering>,
}

impl Contract for WeightSpaceCore {
    const KIND: ContractKind = ContractKind::WeightSpaceCore;

    fn from_value(value: &Value) -> Result<Self> {
        let mut o = Obj::new(K, "$", value)?;
        o.const_str("schema", SCHEMA_TAG)?;
        let id = o.pattern("id", is_artifact_id, "^[a-z][a-z0-9_.-]{0,127}$")?;
        let revision = o.string("revision", 1)?;
        let micromachine_ref = o.string("micromachine_ref", 1)?;
        let ir_digest = o.pattern("ir_digest", is_sha256_digest, "^sha256:[0-9a-f]{64}$")?;
        let wire_types = o.enumerations(
            "wire_types",
            ArrayRule {
                unique: true,
                ..ArrayRule::NON_EMPTY
            },
        )?;
        let numeric_profile = {
            let mut p = o.object("numeric_profile")?;
            let out = NumericProfile {
                dtype: p.enumeration("dtype")?,
                overflow_policy: p.enumeration("overflow_policy")?,
                max_abs_intermediate: p.pattern_opt(
                    "max_abs_intermediate",
                    is_digit_string,
                    "^[0-9]+$",
                )?,
            };
            p.finish()?;
            out
        };
        let out = WeightSpaceCore {
            id,
            revision,
            micromachine_ref,
            ir_digest,
            wire_types,
            numeric_profile,
            bounds_certificate_ref: o.string("bounds_certificate_ref", 1)?,
            exactness: o.enumeration("exactness")?,
            exactness_domain: o.string_opt("exactness_domain", 0)?,
            exactness_evidence_refs: o.strings("exactness_evidence_refs", ArrayRule::NON_EMPTY)?,
            native_reference_ref: o.string("native_reference_ref", 1)?,
            lowerings: o.enumerations(
                "lowerings",
                ArrayRule {
                    min_items: 1,
                    unique: true,
                    contains: Some("native_integer"),
                },
            )?,
        };
        o.const_false("mutable_parameters")?;
        o.finish()?;
        Ok(out)
    }

    fn to_value(&self) -> Value {
        let profile = Out::new()
            .put("dtype", self.numeric_profile.dtype)
            .put("overflow_policy", self.numeric_profile.overflow_policy)
            .opt(
                "max_abs_intermediate",
                self.numeric_profile.max_abs_intermediate.as_deref(),
            )
            .done();
        Out::new()
            .put("schema", SCHEMA_TAG)
            .put("id", self.id.as_str())
            .put("revision", self.revision.as_str())
            .put("micromachine_ref", self.micromachine_ref.as_str())
            .put("ir_digest", self.ir_digest.as_str())
            .put("wire_types", wire_list(&self.wire_types))
            .put("numeric_profile", profile)
            .put(
                "bounds_certificate_ref",
                self.bounds_certificate_ref.as_str(),
            )
            .put("exactness", self.exactness)
            .opt("exactness_domain", self.exactness_domain.as_deref())
            .put(
                "exactness_evidence_refs",
                self.exactness_evidence_refs.clone(),
            )
            .put("native_reference_ref", self.native_reference_ref.as_str())
            .put("lowerings", wire_list(&self.lowerings))
            .put("mutable_parameters", false)
            .done()
    }

    /// The prose adds no rule to this type beyond its schema. The references it
    /// carries are supplied by the caller of the FI-10 compiler and are checked
    /// where they are produced.
    fn check(&self) -> Result<()> {
        Ok(())
    }
}
