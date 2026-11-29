//! Typed `forge.intel.*` contracts (FI-1): schema layer, semantic layer,
//! canonical bytes, document reference.
//!
//! # Two layers
//!
//! **Schema layer.** [`Contract::parse`] is `axon_canonical::parse_value`
//! (strict JSON: no duplicate key, no float, no unsafe integer) followed by
//! [`Contract::from_value`], a hand-written shape walk that accepts exactly
//! what the PKG schema accepts and only then builds the typed value. Fixture
//! parity is asserted on this layer. One intended tightening: the strict parser
//! refuses `10.0` where JSON Schema reads it as the integer 10.
//!
//! **Semantic layer.** [`Contract::check`] adds what the prose requires and the
//! schema does not: canonical reference forms, no dangling
//! `reference_implementation_id`, `entry` or edge endpoint, counts not above
//! the denominator, an E3-E5 pass or fail with a non-empty independent oracle.
//!
//! # Values built in code
//!
//! Fields are public and a contract is built with a struct literal. Properties
//! the schema fixes to a constant (`schema`, `learned: false`,
//! `is_admission: false`, `is_grant: false`, `mutable_parameters: false`,
//! `state.scope`, the two `packaging` constants) are not fields: they are
//! written on output and required on input, so no value of these types can
//! carry another. [`Contract::canonical_bytes`] re-runs the schema layer on
//! what it is about to emit, so a value built in code that the schema refuses
//! (a `PASS` on a `TIMEOUT`, an empty required list) yields an error and no
//! bytes.
//!
//! # Identity
//!
//! [`Contract::doc_ref`] is the document reference: `cl22` of the canonical
//! bytes. It is a content address, not the artifact identity. A MicroMachine is
//! identified by [`ids::CapabilityRevision`]. A binding's identity is the PKG
//! `FORGE-WSB` construction, which this build does not compute, so `doc_ref` on
//! a [`WeightSpaceBinding`] is refused (spec row FI-94).

pub(crate) mod walk;

pub mod common;
pub mod evidence;
pub mod experiment;
pub mod ids;
pub mod micromachine;
pub mod pathway;
pub mod performance;
pub mod seam;
pub mod strategy;
pub mod ws_binding;
pub mod ws_core;

use serde_json::Value;

use crate::error::{ForgeError, Result};

pub use common::{EvidenceClass, ExecutionStatus, Fallback, Metric, VerificationStatus};
pub use evidence::{ClaimType, EvidenceKind, IntelligenceEvidencePayload};
pub use experiment::{IntelligenceExperimentProfile, MutationClass, DIRECT_NATIVE};
pub use ids::{is_ref, is_task_id, CapabilityRevision, ExperimentRef, Ref};
pub use micromachine::{
    Backend, Determinism, Implementation, MicroMachineContract, MicroMachineKind,
    MicroMachineManifest, SideEffects,
};
pub use pathway::{AppliedRewrite, Effect, PathwayEdge, PathwayGraph, PathwayNode, Rewrite};
pub use performance::{
    BreakEven, LifecycleCosts, PerformanceArm, PerformanceReportPayload, Recommendation,
    REQUIRED_ARM_METRICS,
};
pub use seam::{RuntimeSeamCapabilities, SeamOperations, Support};
pub use strategy::{
    IntelligenceStrategyProfile, StrategyBounds, StrategyKind, Termination, Wave, WaveAction,
};
pub use walk::{is_artifact_id, is_decimal_string, is_digit_string, is_sha256_digest};
pub use ws_binding::{
    BindingHost, BindingPackaging, BindingReader, BindingState, BindingTrigger, BindingWriter,
    CausalScope, InactiveIdentity, ReaderKind, RequestedSite, SiteAccess, TriggerKind,
    WeightSpaceBinding, WriterKind,
};
pub use ws_core::{
    Dtype, Exactness, Lowering, NumericProfile, OverflowPolicy, WeightSpaceCore, WireType,
};

/// One of the nine contract types.
pub trait Contract: Sized {
    /// The contract kind: the PKG schema file name without `.schema.json`.
    const KIND: ContractKind;

    /// Schema layer over a strict-parsed value: the shape walk, then the typed
    /// value. Accepts exactly what the PKG schema accepts.
    fn from_value(value: &Value) -> Result<Self>;

    /// The JSON value this contract serialises to. Absent optional properties
    /// stay absent.
    fn to_value(&self) -> Value;

    /// Semantic layer: rules the prose requires and the schema does not carry.
    fn check(&self) -> Result<()>;

    /// Schema layer over text: strict parse, then [`Contract::from_value`].
    fn parse(json: &str) -> Result<Self> {
        Self::from_value(&axon_canonical::parse_value(json)?)
    }

    /// The canonical bytes of this document. Refuses a value the schema layer
    /// refuses, so no non-conforming bytes are produced.
    fn canonical_bytes(&self) -> Result<Vec<u8>> {
        let value = self.to_value();
        Self::from_value(&value)?;
        Ok(axon_canonical::canonical_bytes(&value)?)
    }

    /// The document reference: `cl22` of [`Contract::canonical_bytes`].
    fn doc_ref(&self) -> Result<String> {
        Ok(axon_canonical::cl22(&self.canonical_bytes()?))
    }
}

walk::str_enum! {
    /// The nine contract kinds, named as their PKG schema files.
    ContractKind {
        MicroMachineManifest => "micromachine-manifest",
        IntelligenceEvidencePayload => "intelligence-evidence-payload",
        IntelligenceExperimentProfile => "intelligence-experiment-profile",
        IntelligenceStrategyProfile => "intelligence-strategy-profile",
        PathwayGraph => "pathway-graph",
        WeightSpaceCore => "weight-space-core",
        WeightSpaceBinding => "weight-space-binding",
        PerformanceReportPayload => "performance-report-payload",
        RuntimeSeamCapabilities => "runtime-seam-capabilities",
    }
}

fn each_layer<C: Contract>(value: &Value, semantic: bool) -> Result<()> {
    let typed = C::from_value(value)?;
    if semantic {
        typed.check()?;
    }
    Ok(())
}

fn dispatch(kind: ContractKind, value: &Value, semantic: bool) -> Result<()> {
    match kind {
        ContractKind::MicroMachineManifest => each_layer::<MicroMachineManifest>(value, semantic),
        ContractKind::IntelligenceEvidencePayload => {
            each_layer::<IntelligenceEvidencePayload>(value, semantic)
        }
        ContractKind::IntelligenceExperimentProfile => {
            each_layer::<IntelligenceExperimentProfile>(value, semantic)
        }
        ContractKind::IntelligenceStrategyProfile => {
            each_layer::<IntelligenceStrategyProfile>(value, semantic)
        }
        ContractKind::PathwayGraph => each_layer::<PathwayGraph>(value, semantic),
        ContractKind::WeightSpaceCore => each_layer::<WeightSpaceCore>(value, semantic),
        ContractKind::WeightSpaceBinding => each_layer::<WeightSpaceBinding>(value, semantic),
        ContractKind::PerformanceReportPayload => {
            each_layer::<PerformanceReportPayload>(value, semantic)
        }
        ContractKind::RuntimeSeamCapabilities => {
            each_layer::<RuntimeSeamCapabilities>(value, semantic)
        }
    }
}

/// Schema layer for a document of the named kind: strict parse and shape walk.
pub fn validate(kind: ContractKind, json: &str) -> Result<()> {
    dispatch(kind, &axon_canonical::parse_value(json)?, false)
}

/// Both layers for a document of the named kind.
pub fn validate_and_check(kind: ContractKind, json: &str) -> Result<()> {
    dispatch(kind, &axon_canonical::parse_value(json)?, true)
}

/// The document reference of any strict JSON document: `cl22` of its canonical
/// bytes. Refuses a weight-space binding, whose identity is the `FORGE-WSB`
/// construction (spec row FI-94).
pub fn document_ref(json: &str) -> Result<String> {
    document_ref_of_value(&axon_canonical::parse_value(json)?)
}

/// [`document_ref`] over a value that is already parsed.
pub fn document_ref_of_value(value: &Value) -> Result<String> {
    if value.get("schema").and_then(Value::as_str) == Some(ws_binding::SCHEMA_TAG) {
        return Err(binding_ref_refusal());
    }
    Ok(axon_canonical::digest_value(value)?)
}

pub(crate) fn binding_ref_refusal() -> ForgeError {
    ForgeError::host_required(
        "ref",
        "a weight-space binding is identified by the FORGE-WSB construction over axon.cjson/1, \
         which this build does not compute (FI-94); a cl22 document reference would be read as \
         that identity",
    )
}

/// Implements `serde::Serialize` for a contract through its `to_value`.
macro_rules! serialize_through_value {
    ($($name:ty),+ $(,)?) => {
        $(impl serde::Serialize for $name {
            fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
                $crate::contracts::Contract::to_value(self).serialize(s)
            }
        })+
    };
}
serialize_through_value!(
    MicroMachineManifest,
    IntelligenceEvidencePayload,
    IntelligenceExperimentProfile,
    IntelligenceStrategyProfile,
    PathwayGraph,
    WeightSpaceCore,
    WeightSpaceBinding,
    PerformanceReportPayload,
    RuntimeSeamCapabilities,
);
