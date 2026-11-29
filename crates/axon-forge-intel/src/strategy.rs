//! Fixed loop strategy profile and its closed mapping to `cortex repair` (FI-5).
//!
//! A strategy profile is policy: bounds, waves, termination conditions and
//! the obligations no wave may drop. It carries no budget ledger and no loop
//! state (I011), and it is bound to a StrategyArtifact the caller names
//! (I010); this crate mints no such identity.
//!
//! One loop can execute a profile in this build: `cortex repair`, reached as a
//! child process by [`crate::bench`]. [`repair_flags`] is the closed mapping
//! from a profile to that command's flags. A schema-valid profile outside the
//! mapping is refused with the field named; nothing is approximated.

use crate::contracts::{
    Contract, IntelligenceStrategyProfile, StrategyBounds, StrategyKind, Termination, Wave,
    WaveAction,
};
use crate::error::{ForgeError, Result};

const PROFILE_OP: &str = "strategy.profile";
const MAP_OP: &str = "strategy.map";

/// What a caller configures. Every bound is an `Option` so that a missing
/// bound is a refusal that names it, never a default.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrategyConfiguration {
    /// What the strategy is for.
    pub kind: StrategyKind,
    /// Recursion depth below the root loop; at least 0.
    pub max_depth: Option<u64>,
    /// Children running at once; at least 1.
    pub max_concurrent_children: Option<u64>,
    /// Iterations of the loop; at least 1.
    pub max_iterations: Option<u64>,
    /// Retries of a failed step; at least 0.
    pub max_retries: Option<u64>,
    /// The waves, at least one, with distinct wave numbers.
    pub waves: Vec<Wave>,
    /// The termination conditions, at least one, each once.
    pub termination: Vec<Termination>,
    /// The obligations every wave keeps, at least one, each non-empty.
    pub mandatory_obligation_refs: Vec<String>,
}

impl StrategyConfiguration {
    /// A one-wave repair configuration inside the closed mapping: depth 0,
    /// one child, no retry, `max_iterations` iterations, a fan-out of
    /// `max_fan_out`, terminating on the deadline or an exhausted budget.
    pub fn repair(
        max_iterations: u64,
        max_fan_out: u64,
        mandatory_obligation_refs: Vec<String>,
    ) -> Self {
        StrategyConfiguration {
            kind: StrategyKind::Repair,
            max_depth: Some(0),
            max_concurrent_children: Some(1),
            max_iterations: Some(max_iterations),
            max_retries: Some(0),
            waves: vec![Wave {
                wave: 0,
                action: WaveAction::Repair,
                max_fan_out: Some(max_fan_out),
                verification_plan_ref: None,
            }],
            termination: vec![Termination::BudgetExhausted, Termination::Deadline],
            mandatory_obligation_refs,
        }
    }
}

fn refuse(
    operation: &'static str,
    field: impl Into<String>,
    reason: impl Into<String>,
) -> ForgeError {
    ForgeError::refused(operation, field, reason)
}

/// Build the bounded profile for `strategy_ref` (API `forge.intel.strategy`).
///
/// Refuses, naming the field:
///
/// * an empty `strategy_ref`: a strategy binds to a StrategyArtifact the
///   caller names (I010);
/// * a missing bound, `max_concurrent_children` or `max_iterations` of 0
///   (I011);
/// * no wave, a duplicate wave number, a `max_fan_out` of 0;
/// * no termination condition, or one named twice;
/// * no mandatory obligation, or an empty one (I011).
///
/// The result has passed both contract layers.
pub fn strategy_profile(
    strategy_ref: &str,
    configuration: &StrategyConfiguration,
) -> Result<IntelligenceStrategyProfile> {
    let refuse = |field: &str, reason: &str| refuse(PROFILE_OP, field, reason);
    if strategy_ref.is_empty() {
        return Err(refuse(
            "strategy_ref",
            "missing: the caller names the StrategyArtifact, it is never minted here",
        ));
    }
    let bound = |field: &str, value: Option<u64>, minimum: u64| match value {
        None => Err(refuse(field, "missing: every strategy declares this bound")),
        Some(v) if v < minimum => Err(refuse(field, "below the minimum of 1")),
        Some(v) => Ok(v),
    };
    let bounds = StrategyBounds {
        max_depth: bound("configuration.max_depth", configuration.max_depth, 0)?,
        max_concurrent_children: bound(
            "configuration.max_concurrent_children",
            configuration.max_concurrent_children,
            1,
        )?,
        max_iterations: bound(
            "configuration.max_iterations",
            configuration.max_iterations,
            1,
        )?,
        max_retries: bound("configuration.max_retries", configuration.max_retries, 0)?,
    };
    if configuration.waves.is_empty() {
        return Err(refuse("configuration.waves", "at least one wave"));
    }
    for (n, wave) in configuration.waves.iter().enumerate() {
        if wave.max_fan_out == Some(0) {
            return Err(refuse(
                &format!("configuration.waves[{n}].max_fan_out"),
                "below the minimum of 1",
            ));
        }
        if configuration.waves[..n].iter().any(|w| w.wave == wave.wave) {
            return Err(refuse(
                &format!("configuration.waves[{n}].wave"),
                "duplicate wave number",
            ));
        }
    }
    if configuration.termination.is_empty() {
        return Err(refuse(
            "configuration.termination",
            "at least one termination condition",
        ));
    }
    for (n, condition) in configuration.termination.iter().enumerate() {
        if configuration.termination[..n].contains(condition) {
            return Err(refuse(
                &format!("configuration.termination[{n}]"),
                "named twice",
            ));
        }
    }
    if configuration.mandatory_obligation_refs.is_empty() {
        return Err(refuse(
            "configuration.mandatory_obligation_refs",
            "at least one: a strategy keeps its mandatory obligations",
        ));
    }
    for (n, obligation) in configuration.mandatory_obligation_refs.iter().enumerate() {
        if obligation.is_empty() {
            return Err(refuse(
                &format!("configuration.mandatory_obligation_refs[{n}]"),
                "empty",
            ));
        }
    }
    let profile = IntelligenceStrategyProfile {
        strategy_ref: strategy_ref.to_string(),
        kind: configuration.kind,
        bounds,
        waves: configuration.waves.clone(),
        termination: configuration.termination.clone(),
        mandatory_obligation_refs: configuration.mandatory_obligation_refs.clone(),
    };
    // Both contract layers: the schema walk over the profile's own canonical
    // bytes, then the semantic check.
    IntelligenceStrategyProfile::parse(std::str::from_utf8(&profile.canonical_bytes()?).map_err(
        |e| ForgeError::refused(PROFILE_OP, "configuration", format!("not UTF-8: {e}")),
    )?)?;
    profile.check()?;
    Ok(profile)
}

/// The two `cortex repair` flags a profile maps to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RepairFlags {
    /// `--max-proposals`: generator calls across the whole walk.
    pub max_proposals: u64,
    /// `--candidates`: ranked candidates the walk tries.
    pub candidates: u64,
}

impl RepairFlags {
    /// The flags as command-line arguments, in a fixed order.
    pub fn to_args(self) -> [String; 4] {
        [
            "--max-proposals".to_string(),
            self.max_proposals.to_string(),
            "--candidates".to_string(),
            self.candidates.to_string(),
        ]
    }
}

/// The closed mapping from a profile to `cortex repair` flags.
///
/// A profile is executable by the harness only if `kind` is `repair`, `waves`
/// is exactly one wave with action `repair`, `bounds.max_depth` is 0,
/// `bounds.max_concurrent_children` is 1 and `bounds.max_retries` is 0. Then
/// `bounds.max_iterations` is `--max-proposals` and the wave's `max_fan_out`
/// (1 when absent) is `--candidates`.
///
/// Any other profile is refused with the field named, in the order above. A
/// wave's `verification_plan_ref` is refused too: `cortex repair` has no flag
/// that would carry it, and dropping it silently would drop a named plan.
/// `termination` and `mandatory_obligation_refs` do not take part: the
/// harness carries them into the run record unchanged.
pub fn repair_flags(profile: &IntelligenceStrategyProfile) -> Result<RepairFlags> {
    let refuse = |field: &str, reason: String| refuse(MAP_OP, field, reason);
    profile.check()?;
    if profile.kind != StrategyKind::Repair {
        return Err(refuse(
            "kind",
            format!(
                "{} has no executor here; only `repair` maps to `cortex repair`",
                profile.kind.as_str()
            ),
        ));
    }
    let wave = match profile.waves.as_slice() {
        [wave] => wave,
        waves => {
            return Err(refuse(
                "waves",
                format!("{} waves; `cortex repair` runs exactly one", waves.len()),
            ))
        }
    };
    if wave.action != WaveAction::Repair {
        return Err(refuse(
            "waves[0].action",
            format!(
                "{} has no executor here; only `repair` maps to `cortex repair`",
                wave.action.as_str()
            ),
        ));
    }
    if wave.verification_plan_ref.is_some() {
        return Err(refuse(
            "waves[0].verification_plan_ref",
            "`cortex repair` takes no verification plan".to_string(),
        ));
    }
    for (field, value, required) in [
        ("bounds.max_depth", profile.bounds.max_depth, 0),
        (
            "bounds.max_concurrent_children",
            profile.bounds.max_concurrent_children,
            1,
        ),
        ("bounds.max_retries", profile.bounds.max_retries, 0),
    ] {
        if value != required {
            return Err(refuse(
                field,
                format!("{value}; `cortex repair` runs only with {required}"),
            ));
        }
    }
    // The contract type can be built by hand, so the schema minimums are
    // restated here rather than assumed.
    if profile.bounds.max_iterations == 0 {
        return Err(refuse(
            "bounds.max_iterations",
            "0; at least one proposal".to_string(),
        ));
    }
    let candidates = wave.max_fan_out.unwrap_or(1);
    if candidates == 0 {
        return Err(refuse(
            "waves[0].max_fan_out",
            "0; at least one candidate".to_string(),
        ));
    }
    Ok(RepairFlags {
        max_proposals: profile.bounds.max_iterations,
        candidates,
    })
}

/// The baseline arm of `profile`: the same profile with `max_iterations` 1
/// and a fan-out of 1. Refuses exactly what [`repair_flags`] refuses, so a
/// baseline exists only for a profile the harness can run.
pub fn baseline_profile(
    profile: &IntelligenceStrategyProfile,
) -> Result<IntelligenceStrategyProfile> {
    repair_flags(profile)?;
    let mut baseline = profile.clone();
    baseline.bounds.max_iterations = 1;
    baseline.waves[0].max_fan_out = Some(1);
    Ok(baseline)
}
