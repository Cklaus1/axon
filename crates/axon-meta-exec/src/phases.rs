use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::{MetaError, MetaResult};

/// Strictly monotonic compile-time execution phases.
/// Ordering: `Graph < Typed < SemanticIr < Verify`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Graph = 0,
    Typed = 1,
    SemanticIr = 2,
    Verify = 3,
}

impl Phase {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Graph => "graph",
            Self::Typed => "typed",
            Self::SemanticIr => "semantic_ir",
            Self::Verify => "verify",
        }
    }

    /// Enforce monotonic phase progression across invocations on the same context.
    pub fn check_transition(last_phase: Option<Phase>, next_phase: Phase) -> MetaResult<()> {
        if let Some(prev) = last_phase {
            if next_phase < prev {
                return Err(MetaError::PhaseViolation(format!(
                    "cannot transition backward from phase '{}' to '{}'",
                    prev.as_str(),
                    next_phase.as_str()
                )));
            }
        }
        Ok(())
    }

    /// Enforce per-phase operation monotonicity (earlier phases are frozen once passed,
    /// and later-phase IR transforms cannot execute before IR exists).
    pub fn check_op(self, op: MetaOp) -> MetaResult<()> {
        let allowed = match self {
            Phase::Graph => matches!(
                op,
                MetaOp::InspectTypes
                    | MetaOp::InspectIr
                    | MetaOp::GenerateDeclarations
                    | MetaOp::GenerateData
                    | MetaOp::RegisterPass
                    | MetaOp::ProcessAssets
                    | MetaOp::ConstructBuildGraph
                    | MetaOp::EmitDiagnostic
            ),
            Phase::Typed => matches!(
                op,
                MetaOp::InspectTypes
                    | MetaOp::InspectIr
                    | MetaOp::GenerateDeclarations
                    | MetaOp::GenerateData
                    | MetaOp::GenerateCode
                    | MetaOp::RegisterPass
                    | MetaOp::RunTests
                    | MetaOp::GenerateBindings
                    | MetaOp::ProcessAssets
                    | MetaOp::EmitDiagnostic
            ),
            Phase::SemanticIr => matches!(
                op,
                MetaOp::InspectTypes
                    | MetaOp::InspectIr
                    | MetaOp::GenerateDeclarations
                    | MetaOp::GenerateData
                    | MetaOp::GenerateCode
                    | MetaOp::ReplaceIr
                    | MetaOp::SpecializeFunction
                    | MetaOp::RegisterPass
                    | MetaOp::RunTests
                    | MetaOp::GenerateBindings
                    | MetaOp::ProcessAssets
                    | MetaOp::RequestOptimizationExperiment
                    | MetaOp::EmitDiagnostic
            ),
            Phase::Verify => matches!(
                op,
                MetaOp::InspectTypes
                    | MetaOp::InspectIr
                    | MetaOp::RunTests
                    | MetaOp::RequestOptimizationExperiment
                    | MetaOp::EmitDiagnostic
            ),
        };

        if allowed {
            Ok(())
        } else {
            Err(MetaError::PhaseViolation(format!(
                "operation '{}' is forbidden in phase '{}'",
                op.as_str(),
                self.as_str()
            )))
        }
    }
}

impl fmt::Display for Phase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Phase {
    type Err = MetaError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "graph" => Ok(Self::Graph),
            "typed" => Ok(Self::Typed),
            "semantic_ir" | "semantic-ir" | "semanticir" => Ok(Self::SemanticIr),
            "verify" => Ok(Self::Verify),
            other => Err(MetaError::PhaseViolation(format!(
                "unknown phase '{other}' (expected graph|typed|semantic_ir|verify)"
            ))),
        }
    }
}

/// All 14 first-class `forge.meta.*` compile-time operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetaOp {
    InspectTypes,
    InspectIr,
    GenerateDeclarations,
    GenerateData,
    GenerateCode,
    ReplaceIr,
    SpecializeFunction,
    RegisterPass,
    RunTests,
    GenerateBindings,
    ProcessAssets,
    ConstructBuildGraph,
    RequestOptimizationExperiment,
    EmitDiagnostic,
}

impl MetaOp {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InspectTypes => "forge.meta.inspect_types",
            Self::InspectIr => "forge.meta.inspect_ir",
            Self::GenerateDeclarations => "forge.meta.generate_declarations",
            Self::GenerateData => "forge.meta.generate_data",
            Self::GenerateCode => "forge.meta.generate_code",
            Self::ReplaceIr => "forge.meta.replace_ir",
            Self::SpecializeFunction => "forge.meta.specialize_function",
            Self::RegisterPass => "forge.meta.register_pass",
            Self::RunTests => "forge.meta.run_tests",
            Self::GenerateBindings => "forge.meta.generate_bindings",
            Self::ProcessAssets => "forge.meta.process_assets",
            Self::ConstructBuildGraph => "forge.meta.construct_build_graph",
            Self::RequestOptimizationExperiment => "forge.meta.request_optimization_experiment",
            Self::EmitDiagnostic => "forge.meta.emit_diagnostic",
        }
    }
}
