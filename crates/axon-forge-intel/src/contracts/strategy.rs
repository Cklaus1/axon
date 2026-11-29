//! `IntelligenceStrategyProfile`
//! (`intelligence-strategy-profile.schema.json`).

use serde_json::Value;

use super::walk::{str_enum, wire_list, ArrayRule, Obj, Out};
use super::{Contract, ContractKind};
use crate::error::{ForgeError, Result};

const K: &str = "intelligence-strategy-profile";

str_enum! {
    /// What the strategy is for.
    StrategyKind {
        Search => "search",
        Repair => "repair",
        Routing => "routing",
        Evaluation => "evaluation",
    }
}

str_enum! {
    /// What one wave does.
    WaveAction {
        FastPath => "fast_path",
        IndependentMethods => "independent_methods",
        FreshContextRetry => "fresh_context_retry",
        Repair => "repair",
        StrongerExecutor => "stronger_executor",
        ReturnInconclusive => "return_inconclusive",
    }
}

str_enum! {
    /// A termination condition the strategy declares.
    Termination {
        RepeatedAction => "repeated_action",
        NoEvidenceGain => "no_evidence_gain",
        CyclingState => "cycling_state",
        RepeatedToolError => "repeated_tool_error",
        BudgetExhausted => "budget_exhausted",
        Deadline => "deadline",
    }
}

/// The four bounds every strategy declares (I011).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StrategyBounds {
    /// At least 0.
    pub max_depth: u64,
    /// At least 1.
    pub max_concurrent_children: u64,
    /// At least 1.
    pub max_iterations: u64,
    /// At least 0.
    pub max_retries: u64,
}

/// One wave of the strategy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Wave {
    pub wave: u64,
    pub action: WaveAction,
    /// At least 1 when present.
    pub max_fan_out: Option<u64>,
    pub verification_plan_ref: Option<String>,
}

/// A loop or verification policy bound to a canonical StrategyArtifact. Policy
/// only: it carries no budget ledger and no loop state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntelligenceStrategyProfile {
    pub strategy_ref: String,
    pub kind: StrategyKind,
    pub bounds: StrategyBounds,
    /// At least one.
    pub waves: Vec<Wave>,
    /// At least one; unique.
    pub termination: Vec<Termination>,
    /// At least one.
    pub mandatory_obligation_refs: Vec<String>,
}

impl Contract for IntelligenceStrategyProfile {
    const KIND: ContractKind = ContractKind::IntelligenceStrategyProfile;

    fn from_value(value: &Value) -> Result<Self> {
        let mut o = Obj::new(K, "$", value)?;
        let strategy_ref = o.string("strategy_ref", 1)?;
        let kind = o.enumeration("kind")?;
        let bounds = {
            let mut b = o.object("bounds")?;
            let out = StrategyBounds {
                max_depth: b.uint("max_depth", 0)?,
                max_concurrent_children: b.uint("max_concurrent_children", 1)?,
                max_iterations: b.uint("max_iterations", 1)?,
                max_retries: b.uint("max_retries", 0)?,
            };
            b.finish()?;
            out
        };
        let mut waves = Vec::new();
        for (path, item) in o.array("waves", 1)? {
            let mut w = Obj::new(K, path, item)?;
            waves.push(Wave {
                wave: w.uint("wave", 0)?,
                action: w.enumeration("action")?,
                max_fan_out: w.uint_opt("max_fan_out", 1)?,
                verification_plan_ref: w.string_opt("verification_plan_ref", 0)?,
            });
            w.finish()?;
        }
        let out = IntelligenceStrategyProfile {
            strategy_ref,
            kind,
            bounds,
            waves,
            termination: o.enumerations(
                "termination",
                ArrayRule {
                    unique: true,
                    ..ArrayRule::NON_EMPTY
                },
            )?,
            mandatory_obligation_refs: o
                .strings("mandatory_obligation_refs", ArrayRule::NON_EMPTY)?,
        };
        o.finish()?;
        Ok(out)
    }

    fn to_value(&self) -> Value {
        let bounds = Out::new()
            .put("max_depth", self.bounds.max_depth)
            .put(
                "max_concurrent_children",
                self.bounds.max_concurrent_children,
            )
            .put("max_iterations", self.bounds.max_iterations)
            .put("max_retries", self.bounds.max_retries)
            .done();
        let waves: Vec<Value> = self
            .waves
            .iter()
            .map(|w| {
                Out::new()
                    .put("wave", w.wave)
                    .put("action", w.action)
                    .opt("max_fan_out", w.max_fan_out)
                    .opt("verification_plan_ref", w.verification_plan_ref.as_deref())
                    .done()
            })
            .collect();
        Out::new()
            .put("strategy_ref", self.strategy_ref.as_str())
            .put("kind", self.kind)
            .put("bounds", bounds)
            .put("waves", waves)
            .put("termination", wire_list(&self.termination))
            .put(
                "mandatory_obligation_refs",
                self.mandatory_obligation_refs.clone(),
            )
            .done()
    }

    /// No two waves share a wave number. `strategy_ref` stays as loose as the
    /// schema: no Rust type or pattern for a StrategyArtifact identity exists
    /// to check it against.
    fn check(&self) -> Result<()> {
        for (n, w) in self.waves.iter().enumerate() {
            if self.waves[..n].iter().any(|earlier| earlier.wave == w.wave) {
                return Err(ForgeError::semantic(
                    K,
                    format!("$.waves[{n}].wave"),
                    format!("duplicate wave number {}", w.wave),
                ));
            }
        }
        Ok(())
    }
}
