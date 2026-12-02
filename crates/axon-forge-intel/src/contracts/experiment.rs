//! `IntelligenceExperimentProfile`
//! (`intelligence-experiment-profile.schema.json`).

use serde_json::Value;

use super::common::require_experiment_ref;
use super::walk::{str_enum, ArrayRule, Obj, Out};
use super::{Contract, ContractKind};
use crate::error::Result;

const K: &str = "intelligence-experiment-profile";

/// The mandatory baseline (I009).
pub const DIRECT_NATIVE: &str = "direct_native";

str_enum! {
    /// What the experiment changes.
    MutationClass {
        ForgePrimitiveImplementation => "forge_primitive_implementation",
        VerificationPlan => "verification_plan",
        PathwayGraph => "pathway_graph",
        LoopStrategy => "loop_strategy",
        WeightSpaceCore => "weight_space_core",
        WeightSpaceBinding => "weight_space_binding",
        NeuralProgram => "neural_program",
        PerformanceVariant => "performance_variant",
        RecurrenceProfile => "recurrence_profile",
        WeightEdit => "weight_edit",
    }
}

/// Forge facts attached to a canonical CX-33 experiment, which Forge does not
/// own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntelligenceExperimentProfile {
    /// `<experiment_id>@<plan_ref>` at the semantic layer.
    pub axon_experiment_ref: String,
    pub candidate_ref: String,
    pub incumbent_ref: String,
    pub mutation_class: MutationClass,
    /// At least one.
    pub hard_invariants: Vec<String>,
    /// At least one; contains [`DIRECT_NATIVE`].
    pub baselines: Vec<String>,
    pub workload_ref: Option<String>,
    pub obligation_refs: Option<Vec<String>>,
    pub strategy_ref: Option<String>,
}

impl Contract for IntelligenceExperimentProfile {
    const KIND: ContractKind = ContractKind::IntelligenceExperimentProfile;

    fn from_value(value: &Value) -> Result<Self> {
        let mut o = Obj::new(K, "$", value)?;
        let out = IntelligenceExperimentProfile {
            axon_experiment_ref: o.string("axon_experiment_ref", 1)?,
            candidate_ref: o.string("candidate_ref", 1)?,
            incumbent_ref: o.string("incumbent_ref", 1)?,
            mutation_class: o.enumeration("mutation_class")?,
            hard_invariants: o.strings("hard_invariants", ArrayRule::NON_EMPTY)?,
            baselines: o.strings(
                "baselines",
                ArrayRule {
                    contains: Some(DIRECT_NATIVE),
                    ..ArrayRule::NON_EMPTY
                },
            )?,
            workload_ref: o.string_opt("workload_ref", 0)?,
            obligation_refs: o.strings_opt("obligation_refs", ArrayRule::ANY)?,
            strategy_ref: o.string_opt("strategy_ref", 0)?,
        };
        o.finish()?;
        Ok(out)
    }

    fn to_value(&self) -> Value {
        Out::new()
            .put("axon_experiment_ref", self.axon_experiment_ref.as_str())
            .put("candidate_ref", self.candidate_ref.as_str())
            .put("incumbent_ref", self.incumbent_ref.as_str())
            .put("mutation_class", self.mutation_class)
            .put("hard_invariants", self.hard_invariants.clone())
            .put("baselines", self.baselines.clone())
            .opt("workload_ref", self.workload_ref.as_deref())
            .opt("obligation_refs", self.obligation_refs.clone())
            .opt("strategy_ref", self.strategy_ref.as_deref())
            .done()
    }

    /// `axon_experiment_ref` is `<experiment_id>@<plan_ref>` (I008).
    fn check(&self) -> Result<()> {
        require_experiment_ref(K, "$.axon_experiment_ref", &self.axon_experiment_ref)
    }
}
