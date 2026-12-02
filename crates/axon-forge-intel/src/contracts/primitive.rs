//! `ForgePrimitiveManifest` (`forge-primitive-manifest.schema.json`).

use serde_json::Value;

use super::common::Fallback;
use super::ids::CapabilityRevision;
use super::walk::{is_artifact_id, is_sha256_digest, str_enum, ArrayRule, Obj, Out};
use super::{Contract, ContractKind};
use crate::error::{ForgeError, Result};

const K: &str = "forge-primitive-manifest";
/// The `schema` constant of a manifest.
pub const SCHEMA_TAG: &str = "forge.intel.primitive/1";

str_enum! {
    /// What kind of non-neural capability a ForgePrimitive is.
    ForgePrimitiveKind {
        DeterministicFunction => "deterministic_function",
        Algorithm => "algorithm",
        SymbolicSolver => "symbolic_solver",
        SmtSolver => "smt_solver",
        SolverConfiguration => "solver_configuration",
        Oracle => "oracle",
        CertificateChecker => "certificate_checker",
        Reducer => "reducer",
        Diagnostic => "diagnostic",
        RecoveryProcedure => "recovery_procedure",
        Dataset => "dataset",
        PerformanceModel => "performance_model",
        WeightSpaceCore => "weight_space_core",
    }
}

str_enum! {
    /// Where an implementation runs.
    Backend {
        NativeCpu => "native_cpu",
        DeviceKernel => "device_kernel",
        SymbolicLibrary => "symbolic_library",
        SmtSolver => "smt_solver",
        Wasm => "wasm",
        WeightSpaceCore => "weight_space_core",
    }
}

str_enum! {
    /// The determinism a ForgePrimitive declares.
    Determinism {
        Exact => "exact",
        DeterministicWithinProfile => "deterministic_within_profile",
        StochasticSeeded => "stochastic_seeded",
    }
}

str_enum! {
    /// The side effects a ForgePrimitive declares.
    SideEffects {
        None => "none",
        ReadOnly => "read_only",
        Declared => "declared",
    }
}

/// The `contract` object: what the capability takes, returns and means.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForgePrimitiveContract {
    pub input_schema_ref: String,
    pub output_schema_ref: String,
    pub semantics_ref: String,
    pub preconditions: Option<Vec<String>>,
    pub postconditions: Option<Vec<String>>,
}

/// One interchangeable implementation. `learned` is the constant `false`
/// (I002) and is therefore not a field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Implementation {
    pub implementation_id: String,
    pub backend: Backend,
    /// `^sha256:[0-9a-f]{64}$`
    pub artifact_digest: String,
    pub build_graph_ref: Option<String>,
    pub numeric_profile: String,
}

/// A non-neural capability contract with interchangeable implementations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForgePrimitiveManifest {
    /// `^[a-z][a-z0-9_.-]{0,127}$`
    pub id: String,
    pub revision: String,
    pub kind: ForgePrimitiveKind,
    pub contract: ForgePrimitiveContract,
    /// At least one.
    pub implementations: Vec<Implementation>,
    pub reference_implementation_id: String,
    pub applicability_guard_ref: String,
    pub determinism: Determinism,
    pub side_effects: SideEffects,
    pub required_capabilities: Option<Vec<String>>,
    pub resource_model_ref: Option<String>,
    pub fallback: Fallback,
    pub known_limits: Option<Vec<String>>,
    pub provenance_ref: String,
}

impl ForgePrimitiveManifest {
    /// The capability revision identity, `<id>@<revision>`. Adding an
    /// implementation changes [`Contract::doc_ref`] and leaves this unchanged.
    pub fn capability_revision(&self) -> CapabilityRevision {
        CapabilityRevision {
            id: self.id.clone(),
            revision: self.revision.clone(),
        }
    }

    /// The implementation `reference_implementation_id` names, if any.
    pub fn reference_implementation(&self) -> Option<&Implementation> {
        self.implementations
            .iter()
            .find(|i| i.implementation_id == self.reference_implementation_id)
    }
}

impl Contract for ForgePrimitiveManifest {
    const KIND: ContractKind = ContractKind::ForgePrimitiveManifest;

    fn from_value(value: &Value) -> Result<Self> {
        let mut o = Obj::new(K, "$", value)?;
        o.const_str("schema", SCHEMA_TAG)?;
        let id = o.pattern("id", is_artifact_id, "^[a-z][a-z0-9_.-]{0,127}$")?;
        let revision = o.string("revision", 1)?;
        let kind = o.enumeration("kind")?;
        let contract = {
            let mut c = o.object("contract")?;
            let out = ForgePrimitiveContract {
                input_schema_ref: c.string("input_schema_ref", 1)?,
                output_schema_ref: c.string("output_schema_ref", 1)?,
                semantics_ref: c.string("semantics_ref", 1)?,
                preconditions: c.strings_opt("preconditions", ArrayRule::ANY)?,
                postconditions: c.strings_opt("postconditions", ArrayRule::ANY)?,
            };
            c.finish()?;
            out
        };
        let mut implementations = Vec::new();
        for (path, item) in o.array("implementations", 1)? {
            let mut i = Obj::new(K, path, item)?;
            let out = Implementation {
                implementation_id: i.string("implementation_id", 1)?,
                backend: i.enumeration("backend")?,
                artifact_digest: i.pattern(
                    "artifact_digest",
                    is_sha256_digest,
                    "^sha256:[0-9a-f]{64}$",
                )?,
                build_graph_ref: i.string_opt("build_graph_ref", 0)?,
                numeric_profile: i.string("numeric_profile", 1)?,
            };
            i.const_false("learned")?;
            i.finish()?;
            implementations.push(out);
        }
        let out = ForgePrimitiveManifest {
            id,
            revision,
            kind,
            contract,
            implementations,
            reference_implementation_id: o.string("reference_implementation_id", 1)?,
            applicability_guard_ref: o.string("applicability_guard_ref", 1)?,
            determinism: o.enumeration("determinism")?,
            side_effects: o.enumeration("side_effects")?,
            required_capabilities: o.strings_opt("required_capabilities", ArrayRule::ANY)?,
            resource_model_ref: o.string_opt("resource_model_ref", 0)?,
            fallback: Fallback::from_value(K, o.at("fallback"), o.req("fallback")?)?,
            known_limits: o.strings_opt("known_limits", ArrayRule::ANY)?,
            provenance_ref: o.string("provenance_ref", 1)?,
        };
        o.finish()?;
        Ok(out)
    }

    fn to_value(&self) -> Value {
        let contract = Out::new()
            .put("input_schema_ref", self.contract.input_schema_ref.as_str())
            .put(
                "output_schema_ref",
                self.contract.output_schema_ref.as_str(),
            )
            .put("semantics_ref", self.contract.semantics_ref.as_str())
            .opt("preconditions", self.contract.preconditions.clone())
            .opt("postconditions", self.contract.postconditions.clone())
            .done();
        let implementations: Vec<Value> = self
            .implementations
            .iter()
            .map(|i| {
                Out::new()
                    .put("implementation_id", i.implementation_id.as_str())
                    .put("backend", i.backend)
                    .put("artifact_digest", i.artifact_digest.as_str())
                    .opt("build_graph_ref", i.build_graph_ref.as_deref())
                    .put("numeric_profile", i.numeric_profile.as_str())
                    .put("learned", false)
                    .done()
            })
            .collect();
        Out::new()
            .put("schema", SCHEMA_TAG)
            .put("id", self.id.as_str())
            .put("revision", self.revision.as_str())
            .put("kind", self.kind)
            .put("contract", contract)
            .put("implementations", implementations)
            .put(
                "reference_implementation_id",
                self.reference_implementation_id.as_str(),
            )
            .put(
                "applicability_guard_ref",
                self.applicability_guard_ref.as_str(),
            )
            .put("determinism", self.determinism)
            .put("side_effects", self.side_effects)
            .opt("required_capabilities", self.required_capabilities.clone())
            .opt("resource_model_ref", self.resource_model_ref.as_deref())
            .put("fallback", self.fallback.to_value())
            .opt("known_limits", self.known_limits.clone())
            .put("provenance_ref", self.provenance_ref.as_str())
            .done()
    }

    /// No two implementations share an id, and `reference_implementation_id`
    /// names one of them (the schema accepts a dangling one).
    fn check(&self) -> Result<()> {
        for (n, i) in self.implementations.iter().enumerate() {
            if self.implementations[..n]
                .iter()
                .any(|earlier| earlier.implementation_id == i.implementation_id)
            {
                return Err(ForgeError::semantic(
                    K,
                    format!("$.implementations[{n}].implementation_id"),
                    format!("duplicate implementation id {:?}", i.implementation_id),
                ));
            }
        }
        if self.reference_implementation().is_none() {
            return Err(ForgeError::semantic(
                K,
                "$.reference_implementation_id",
                format!(
                    "{:?} names no entry of implementations",
                    self.reference_implementation_id
                ),
            ));
        }
        Ok(())
    }
}
