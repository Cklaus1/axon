//! RSI (Recursive Self-Improvement) Failure-Miner & Candidate Proposal Engine.
//!
//! Consumes structured benchmark & orchestration traces (`direct_native` vs
//! verification/strategy arms), classifies failures into a deterministic
//! 6-class taxonomy, computes per-bucket amplification lift and regression
//! counts, and synthesizes ranked, typed offline improvement candidates:
//!
//! - [`ProposalKind::StrategyProfileMutation`]: wave/fan-out/retry/escalation adjustments;
//! - [`ProposalKind::PrimitiveRoute`]: routing exact-computation traps to deterministic Forge Primitives;
//! - [`ProposalKind::GuardGateAddition`]: pinning regression reproducers for verifier blindspots;
//! - [`ProposalKind::EditSwapTrainingSlice`]: exporting verified `(failed -> fixed)` pairs for
//!   offline WeightLab / EditSwap LoRA training on Inkling or Qwen.
//!
//! Strictly zero-authority (I031): produces candidate proposals only, never
//! modifies live policies, never runs online learning, and never admits
//! candidates.

use std::collections::BTreeMap;

use serde_json::{json, Value};

use crate::contracts::walk::{ArrayRule, Obj};
use crate::contracts::{Contract, IntelligenceStrategyProfile, Termination, Wave, WaveAction};
use crate::error::{ForgeError, Result};

const K: &str = "rsi-trace-set";

/// Deterministic root-cause failure taxonomy for RSI mining.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FailureTaxonomy {
    /// Syntax error, missing import, or API hallucination.
    SyntaxOrApi,
    /// Logic bug or unhandled boundary/edge case.
    LogicOrEdgeCase,
    /// Floating-point drift, arithmetic error, or exact rational trap.
    ExactMathTrap,
    /// Passed visible/smoke tests but failed hidden or regression tests.
    VerifierBlindspot,
    /// Exhausted waves and clean-context retries without finding a valid fix.
    CapabilityCeiling,
    /// Tool crash, timeout, or infrastructure/runtime failure.
    RuntimeOrTimeout,
}

impl FailureTaxonomy {
    /// Canonical wire spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            FailureTaxonomy::SyntaxOrApi => "syntax_or_api",
            FailureTaxonomy::LogicOrEdgeCase => "logic_or_edge_case",
            FailureTaxonomy::ExactMathTrap => "exact_math_trap",
            FailureTaxonomy::VerifierBlindspot => "verifier_blindspot",
            FailureTaxonomy::CapabilityCeiling => "capability_ceiling",
            FailureTaxonomy::RuntimeOrTimeout => "runtime_or_timeout",
        }
    }
}

/// Kind of offline candidate improvement proposed by the failure miner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProposalKind {
    StrategyProfileMutation,
    PrimitiveRoute,
    GuardGateAddition,
    EditSwapTrainingSlice,
}

impl ProposalKind {
    /// Canonical wire spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            ProposalKind::StrategyProfileMutation => "strategy_profile_mutation",
            ProposalKind::PrimitiveRoute => "primitive_route",
            ProposalKind::GuardGateAddition => "guard_gate_addition",
            ProposalKind::EditSwapTrainingSlice => "editswap_training_slice",
        }
    }
}

/// One task's paired observation across `direct_native` and a candidate arm.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskTrace {
    pub task_id: String,
    pub bucket: String,
    pub direct_passed: bool,
    pub arm_passed: bool,
    pub arm_visible_passed: bool,
    pub arm_wrong_accepted: bool,
    pub error_class: Option<String>,
    pub failed_attempt_hash: Option<String>,
    pub verified_fix_hash: Option<String>,
    pub direct_tokens: u64,
    pub arm_tokens: u64,
    pub cancelled_branches: u64,
}

/// Collection of task traces from one paired benchmark run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RsiTraceSet {
    pub run_id: String,
    pub model_id: String,
    pub arm_name: String,
    pub edit_stack_digest: Option<String>,
    pub traces: Vec<TaskTrace>,
}

fn opt_nullable_str(o: &mut Obj<'_>, key: &'static str) -> Result<Option<String>> {
    match o.opt(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(o.refuse(key, "expected string or null")),
    }
}

impl RsiTraceSet {
    /// Parse a strict JSON `RsiTraceSet`.
    pub fn parse(json_text: &str) -> Result<Self> {
        let val = axon_canonical::parse_value(json_text)?;
        Self::from_value(&val)
    }

    /// Read from a parsed JSON value.
    pub fn from_value(value: &Value) -> Result<Self> {
        let mut o = Obj::new(K, "$", value)?;
        let run_id = o.string("run_id", 1)?;
        let model_id = o.string("model_id", 1)?;
        let arm_name = o.string("arm_name", 1)?;
        let edit_stack_digest = opt_nullable_str(&mut o, "edit_stack_digest")?;
        let mut traces = Vec::new();
        for (path, item) in o.array("traces", 1)? {
            let mut t = Obj::new(K, path, item)?;
            traces.push(TaskTrace {
                task_id: t.string("task_id", 1)?,
                bucket: t.string("bucket", 1)?,
                direct_passed: t.boolean("direct_passed")?,
                arm_passed: t.boolean("arm_passed")?,
                arm_visible_passed: t.boolean("arm_visible_passed")?,
                arm_wrong_accepted: t.boolean("arm_wrong_accepted")?,
                error_class: opt_nullable_str(&mut t, "error_class")?,
                failed_attempt_hash: opt_nullable_str(&mut t, "failed_attempt_hash")?,
                verified_fix_hash: opt_nullable_str(&mut t, "verified_fix_hash")?,
                direct_tokens: t.uint("direct_tokens", 0)?,
                arm_tokens: t.uint("arm_tokens", 0)?,
                cancelled_branches: t.uint("cancelled_branches", 0)?,
            });
            t.finish()?;
        }
        let _ = ArrayRule::NON_EMPTY;
        o.finish()?;
        Ok(Self {
            run_id,
            model_id,
            arm_name,
            edit_stack_digest,
            traces,
        })
    }
}

/// Per-bucket amplification summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BucketSummary {
    pub bucket: String,
    pub tasks_total: u64,
    pub direct_passed: u64,
    pub arm_passed: u64,
    pub recovered: u64,
    pub regressed: u64,
    pub wrong_accepted: u64,
}

/// One typed offline improvement proposal generated from mined failure patterns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RsiProposal {
    pub proposal_id: String,
    pub kind: ProposalKind,
    pub target_taxonomy: FailureTaxonomy,
    pub affected_tasks: Vec<String>,
    pub rationale: String,
    pub action: Value,
}

/// One verified `(failed -> fixed)` training pair exported for offline WeightLab / EditSwap SFT/DPO.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditSwapTrainingPair {
    pub task_id: String,
    pub bucket: String,
    pub failed_attempt_hash: String,
    pub verified_fix_hash: String,
    pub error_class: String,
}

/// Complete RSI mining report over a paired benchmark run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RsiReport {
    pub run_id: String,
    pub model_id: String,
    pub arm_name: String,
    pub edit_stack_digest: Option<String>,
    pub tasks_total: u64,
    pub direct_passed: u64,
    pub arm_passed: u64,
    pub net_lift: i64,
    pub recovered_tasks: Vec<String>,
    pub regressed_tasks: Vec<String>,
    pub wrong_accepted_tasks: Vec<String>,
    pub total_direct_tokens: u64,
    pub total_arm_tokens: u64,
    pub total_cancelled_branches: u64,
    pub bucket_summaries: Vec<BucketSummary>,
    pub failure_counts: BTreeMap<String, u64>,
    pub proposals: Vec<RsiProposal>,
    pub editswap_training_pairs: Vec<EditSwapTrainingPair>,
}

impl RsiReport {
    /// Render the RSI mining report as strict canonical JSON.
    pub fn to_value(&self) -> Value {
        let buckets: Vec<Value> = self
            .bucket_summaries
            .iter()
            .map(|b| {
                json!({
                    "bucket": b.bucket,
                    "tasks_total": b.tasks_total,
                    "direct_passed": b.direct_passed,
                    "arm_passed": b.arm_passed,
                    "recovered": b.recovered,
                    "regressed": b.regressed,
                    "wrong_accepted": b.wrong_accepted,
                })
            })
            .collect();
        let proposals: Vec<Value> = self
            .proposals
            .iter()
            .map(|p| {
                json!({
                    "proposal_id": p.proposal_id,
                    "kind": p.kind.as_str(),
                    "target_taxonomy": p.target_taxonomy.as_str(),
                    "affected_tasks": p.affected_tasks,
                    "rationale": p.rationale,
                    "action": p.action,
                })
            })
            .collect();
        let pairs: Vec<Value> = self
            .editswap_training_pairs
            .iter()
            .map(|p| {
                json!({
                    "task_id": p.task_id,
                    "bucket": p.bucket,
                    "failed_attempt_hash": p.failed_attempt_hash,
                    "verified_fix_hash": p.verified_fix_hash,
                    "error_class": p.error_class,
                })
            })
            .collect();
        json!({
            "schema": "axon.forge-intel.rsi-report/1",
            "is_admission": false,
            "run_id": self.run_id,
            "model_id": self.model_id,
            "arm_name": self.arm_name,
            "edit_stack_digest": self.edit_stack_digest,
            "tasks_total": self.tasks_total,
            "direct_passed": self.direct_passed,
            "arm_passed": self.arm_passed,
            "net_lift": self.net_lift,
            "recovered_tasks": self.recovered_tasks,
            "regressed_tasks": self.regressed_tasks,
            "wrong_accepted_tasks": self.wrong_accepted_tasks,
            "total_direct_tokens": self.total_direct_tokens,
            "total_arm_tokens": self.total_arm_tokens,
            "total_cancelled_branches": self.total_cancelled_branches,
            "bucket_summaries": buckets,
            "failure_counts": self.failure_counts,
            "proposals": proposals,
            "editswap_training_pairs": pairs,
        })
    }
}

/// Classify one failed task trace into [`FailureTaxonomy`].
pub fn classify_failure(t: &TaskTrace) -> FailureTaxonomy {
    if t.arm_wrong_accepted || (t.arm_visible_passed && !t.arm_passed) {
        return FailureTaxonomy::VerifierBlindspot;
    }
    let err = t
        .error_class
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase();
    let bucket = t.bucket.to_ascii_lowercase();
    if err.contains("timeout")
        || err.contains("tool_error")
        || err.contains("runtime")
        || err.contains("cancel")
    {
        return FailureTaxonomy::RuntimeOrTimeout;
    }
    if err.contains("syntax")
        || err.contains("compile")
        || err.contains("nameerror")
        || err.contains("importerror")
        || err.contains("attributeerror")
        || err.contains("typeerror")
    {
        return FailureTaxonomy::SyntaxOrApi;
    }
    if bucket.contains("math")
        || bucket.contains("exact")
        || err.contains("precision")
        || err.contains("float")
        || err.contains("rational")
        || err.contains("arithmetic")
    {
        return FailureTaxonomy::ExactMathTrap;
    }
    if err.contains("ceiling") || err.contains("exhausted") || err.contains("inconclusive") {
        return FailureTaxonomy::CapabilityCeiling;
    }
    FailureTaxonomy::LogicOrEdgeCase
}

/// Mine failure patterns, amplification metrics, and candidate offline RSI
/// proposals from a paired trace set.
pub fn mine_failures(set: &RsiTraceSet) -> Result<RsiReport> {
    if set.traces.is_empty() {
        return Err(ForgeError::refused(
            "rsi.mine",
            "traces",
            "at least one task trace is required",
        ));
    }

    let mut direct_passed = 0u64;
    let mut arm_passed = 0u64;
    let mut total_direct_tokens = 0u64;
    let mut total_arm_tokens = 0u64;
    let mut total_cancelled_branches = 0u64;

    let mut recovered_tasks = Vec::new();
    let mut regressed_tasks = Vec::new();
    let mut wrong_accepted_tasks = Vec::new();
    let mut by_bucket: BTreeMap<String, BucketSummary> = BTreeMap::new();
    let mut by_tax: BTreeMap<FailureTaxonomy, Vec<String>> = BTreeMap::new();
    let mut training_pairs = Vec::new();

    for t in &set.traces {
        if t.direct_passed {
            direct_passed += 1;
        }
        if t.arm_passed {
            arm_passed += 1;
        }
        total_direct_tokens = total_direct_tokens.saturating_add(t.direct_tokens);
        total_arm_tokens = total_arm_tokens.saturating_add(t.arm_tokens);
        total_cancelled_branches = total_cancelled_branches.saturating_add(t.cancelled_branches);

        let entry = by_bucket
            .entry(t.bucket.clone())
            .or_insert_with(|| BucketSummary {
                bucket: t.bucket.clone(),
                tasks_total: 0,
                direct_passed: 0,
                arm_passed: 0,
                recovered: 0,
                regressed: 0,
                wrong_accepted: 0,
            });
        entry.tasks_total += 1;
        if t.direct_passed {
            entry.direct_passed += 1;
        }
        if t.arm_passed {
            entry.arm_passed += 1;
        }

        if !t.direct_passed && t.arm_passed {
            recovered_tasks.push(t.task_id.clone());
            entry.recovered += 1;
            // Recovered tasks with both failed & verified fix hashes are gold offline SFT/DPO data for EditSwap!
            if let (Some(fail_h), Some(fix_h)) = (&t.failed_attempt_hash, &t.verified_fix_hash) {
                if !fail_h.is_empty() && !fix_h.is_empty() {
                    training_pairs.push(EditSwapTrainingPair {
                        task_id: t.task_id.clone(),
                        bucket: t.bucket.clone(),
                        failed_attempt_hash: fail_h.clone(),
                        verified_fix_hash: fix_h.clone(),
                        error_class: t
                            .error_class
                            .clone()
                            .unwrap_or_else(|| "recovered_by_verification".into()),
                    });
                }
            }
        } else if t.direct_passed && !t.arm_passed {
            regressed_tasks.push(t.task_id.clone());
            entry.regressed += 1;
        }

        if t.arm_wrong_accepted {
            wrong_accepted_tasks.push(t.task_id.clone());
            entry.wrong_accepted += 1;
        }

        if !t.arm_passed {
            let tax = classify_failure(t);
            by_tax.entry(tax).or_default().push(t.task_id.clone());
        }
    }

    let mut failure_counts = BTreeMap::new();
    for (tax, ids) in &by_tax {
        failure_counts.insert(tax.as_str().to_string(), ids.len() as u64);
    }

    // Synthesize ranked, concrete offline candidate proposals.
    let mut proposals = Vec::new();
    let mut seq = 1u32;

    if let Some(ids) = by_tax.get(&FailureTaxonomy::VerifierBlindspot) {
        proposals.push(RsiProposal {
            proposal_id: format!("rsi-prop-{seq}"),
            kind: ProposalKind::GuardGateAddition,
            target_taxonomy: FailureTaxonomy::VerifierBlindspot,
            affected_tasks: ids.clone(),
            rationale: format!(
                "{} task(s) passed visible checks or were wrong-accepted but failed hidden verification; \
                 pin Guard regression reproducers and differential clustering before accept.",
                ids.len()
            ),
            action: json!({
                "enable_guard_check": true,
                "enable_differential_comparator": true,
                "min_repeats": 3,
            }),
        });
        seq += 1;
    }

    if let Some(ids) = by_tax.get(&FailureTaxonomy::ExactMathTrap) {
        proposals.push(RsiProposal {
            proposal_id: format!("rsi-prop-{seq}"),
            kind: ProposalKind::PrimitiveRoute,
            target_taxonomy: FailureTaxonomy::ExactMathTrap,
            affected_tasks: ids.clone(),
            rationale: format!(
                "{} exact-math/precision failure(s) detected; delegate numeric evaluation to \
                 deterministic ForgePrimitive `forge.intel.exact_calculator@1` with IPO-08 memoization.",
                ids.len()
            ),
            action: json!({
                "capability_ref": "forge.intel.exact_calculator@1",
                "memoized": true,
                "fallback": {"mode": "refuse"},
            }),
        });
        seq += 1;
    }

    if let Some(ids) = by_tax.get(&FailureTaxonomy::LogicOrEdgeCase) {
        proposals.push(RsiProposal {
            proposal_id: format!("rsi-prop-{seq}"),
            kind: ProposalKind::StrategyProfileMutation,
            target_taxonomy: FailureTaxonomy::LogicOrEdgeCase,
            affected_tasks: ids.clone(),
            rationale: format!(
                "{} logic/edge-case failure(s) remain; expand Wave 1 diverse-method fan-out and \
                 Wave 2 clean-context FailureDossier retries.",
                ids.len()
            ),
            action: json!({
                "wave_1_action": "independent_methods",
                "wave_1_max_fan_out": 4,
                "wave_2_action": "fresh_context_retry",
                "max_retries": 2,
            }),
        });
        seq += 1;
    }

    if let Some(ids) = by_tax.get(&FailureTaxonomy::CapabilityCeiling) {
        proposals.push(RsiProposal {
            proposal_id: format!("rsi-prop-{seq}"),
            kind: ProposalKind::StrategyProfileMutation,
            target_taxonomy: FailureTaxonomy::CapabilityCeiling,
            affected_tasks: ids.clone(),
            rationale: format!(
                "{} task(s) hit capability ceiling across retries; enable Wave 4 StrongerExecutor \
                 escalation (e.g. Inkling -> Qwen3.8-Flash-Next) or abstain cleanly.",
                ids.len()
            ),
            action: json!({
                "wave_4_action": "stronger_executor",
                "wave_5_action": "return_inconclusive",
            }),
        });
        seq += 1;
    }

    if !training_pairs.is_empty() {
        let pair_ids: Vec<String> = training_pairs.iter().map(|p| p.task_id.clone()).collect();
        proposals.push(RsiProposal {
            proposal_id: format!("rsi-prop-{seq}"),
            kind: ProposalKind::EditSwapTrainingSlice,
            target_taxonomy: FailureTaxonomy::LogicOrEdgeCase,
            affected_tasks: pair_ids,
            rationale: format!(
                "{} verified (failed -> fixed) recovery pair(s) mined; export as an offline \
                 WeightLab / EditSwap PEFT LoRA candidate dataset (zero online learning).",
                training_pairs.len()
            ),
            action: json!({
                "target_runtime": "cere_editswap_merged",
                "pair_count": training_pairs.len(),
                "require_heldout_eval": true,
            }),
        });
    }

    let tasks_total = set.traces.len() as u64;
    let net_lift = (arm_passed as i64) - (direct_passed as i64);

    Ok(RsiReport {
        run_id: set.run_id.clone(),
        model_id: set.model_id.clone(),
        arm_name: set.arm_name.clone(),
        edit_stack_digest: set.edit_stack_digest.clone(),
        tasks_total,
        direct_passed,
        arm_passed,
        net_lift,
        recovered_tasks,
        regressed_tasks,
        wrong_accepted_tasks,
        total_direct_tokens,
        total_arm_tokens,
        total_cancelled_branches,
        bucket_summaries: by_bucket.into_values().collect(),
        failure_counts,
        proposals,
        editswap_training_pairs: training_pairs,
    })
}

// --------------------------------------------------- EVO Strategy Auto-Tuner

/// Hard ceilings enforced on every candidate profile emitted by [`tune_strategy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TuningBounds {
    pub max_concurrent_children_cap: u64,
    pub max_fan_out_cap: u64,
    pub max_retries_cap: u64,
    pub max_iterations_cap: u64,
}

impl Default for TuningBounds {
    fn default() -> Self {
        Self {
            max_concurrent_children_cap: 8,
            max_fan_out_cap: 8,
            max_retries_cap: 4,
            max_iterations_cap: 32,
        }
    }
}

/// One candidate [`IntelligenceStrategyProfile`] synthesized by the EVO strategy auto-tuner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateStrategy {
    pub mutation_id: String,
    pub pareto_axis: String,
    pub rationale: String,
    pub profile_ref: String,
    pub profile: IntelligenceStrategyProfile,
}

impl CandidateStrategy {
    /// Serialize to strict JSON.
    pub fn to_value(&self) -> Value {
        json!({
            "mutation_id": self.mutation_id,
            "pareto_axis": self.pareto_axis,
            "rationale": self.rationale,
            "profile_ref": self.profile_ref,
            "is_admission": false,
            "profile": self.profile.to_value(),
        })
    }
}

fn renumber_waves(waves: &mut [Wave]) {
    for (idx, w) in waves.iter_mut().enumerate() {
        w.wave = idx as u64;
    }
}

fn ensure_terminal_wave(waves: &mut Vec<Wave>) {
    if !waves
        .iter()
        .any(|w| w.action == WaveAction::ReturnInconclusive)
    {
        waves.push(Wave {
            wave: waves.len() as u64,
            action: WaveAction::ReturnInconclusive,
            max_fan_out: None,
            verification_plan_ref: None,
        });
    }
}

/// Synthesize bounded candidate [`IntelligenceStrategyProfile`] mutations from
/// an incumbent profile and an [`RsiReport`].
///
/// Invariants preserved on every emitted candidate:
/// - `mandatory_obligation_refs` is never narrowed or dropped (I011);
/// - all bounds remain strictly within `limits`;
/// - every candidate passes `IntelligenceStrategyProfile::check()` before returning.
pub fn tune_strategy(
    incumbent: &IntelligenceStrategyProfile,
    report: &RsiReport,
    limits: &TuningBounds,
) -> Result<Vec<CandidateStrategy>> {
    incumbent.check()?;
    let mut candidates = Vec::new();
    let count_of = |tax: FailureTaxonomy| -> u64 {
        report
            .failure_counts
            .get(tax.as_str())
            .copied()
            .unwrap_or(0)
    };

    let push_candidate = |out: &mut Vec<CandidateStrategy>,
                          id: &str,
                          axis: &str,
                          rationale: String,
                          mut profile: IntelligenceStrategyProfile|
     -> Result<()> {
        renumber_waves(&mut profile.waves);
        profile.bounds.max_concurrent_children = profile
            .bounds
            .max_concurrent_children
            .clamp(1, limits.max_concurrent_children_cap);
        profile.bounds.max_retries = profile.bounds.max_retries.min(limits.max_retries_cap);
        profile.bounds.max_iterations = profile
            .bounds
            .max_iterations
            .clamp(1, limits.max_iterations_cap);
        // Never alter mandatory obligations (I011).
        profile.mandatory_obligation_refs = incumbent.mandatory_obligation_refs.clone();
        profile.check()?;
        let profile_ref = profile.doc_ref()?;
        if !out.iter().any(|c| c.profile_ref == profile_ref) {
            out.push(CandidateStrategy {
                mutation_id: id.to_string(),
                pareto_axis: axis.to_string(),
                rationale,
                profile_ref,
                profile,
            });
        }
        Ok(())
    };

    // 1. Expand diversity & fresh-context retry when logic or syntax errors persist.
    let logic_or_syntax =
        count_of(FailureTaxonomy::LogicOrEdgeCase) + count_of(FailureTaxonomy::SyntaxOrApi);
    if logic_or_syntax > 0 {
        let mut p = incumbent.clone();
        p.strategy_ref = format!("{}:evo-diverse-retry", incumbent.strategy_ref);
        let new_fan = (p.bounds.max_concurrent_children.saturating_add(2))
            .min(limits.max_fan_out_cap)
            .min(limits.max_concurrent_children_cap);
        p.bounds.max_concurrent_children = new_fan;
        p.bounds.max_retries = (p.bounds.max_retries + 1).min(limits.max_retries_cap);
        p.bounds.max_iterations = (p.bounds.max_iterations + new_fan + 2)
            .min(limits.max_iterations_cap);
        if let Some(w) = p
            .waves
            .iter_mut()
            .find(|w| w.action == WaveAction::IndependentMethods)
        {
            w.max_fan_out = Some(new_fan);
        } else {
            let pos = p
                .waves
                .iter()
                .position(|w| w.action == WaveAction::ReturnInconclusive)
                .unwrap_or(p.waves.len());
            p.waves.insert(
                pos,
                Wave {
                    wave: pos as u64,
                    action: WaveAction::IndependentMethods,
                    max_fan_out: Some(new_fan),
                    verification_plan_ref: Some("plan:differential_diverse".into()),
                },
            );
        }
        if !p
            .waves
            .iter()
            .any(|w| w.action == WaveAction::FreshContextRetry)
        {
            let pos = p
                .waves
                .iter()
                .position(|w| w.action == WaveAction::ReturnInconclusive)
                .unwrap_or(p.waves.len());
            p.waves.insert(
                pos,
                Wave {
                    wave: pos as u64,
                    action: WaveAction::FreshContextRetry,
                    max_fan_out: Some(1),
                    verification_plan_ref: Some("plan:dossier_retry".into()),
                },
            );
        }
        ensure_terminal_wave(&mut p.waves);
        push_candidate(
            &mut candidates,
            "evo-diverse-retry",
            "accuracy",
            format!(
                "Expanded IndependentMethods fan-out to {new_fan} and enabled FreshContextRetry \
                 to recover {logic_or_syntax} logic/syntax failure(s)."
            ),
            p,
        )?;
    }

    // 2. Harden verification & termination guards when verifier blindspots or wrong_accepted occur.
    let blindspots = count_of(FailureTaxonomy::VerifierBlindspot);
    if blindspots > 0 || !report.wrong_accepted_tasks.is_empty() {
        let mut p = incumbent.clone();
        p.strategy_ref = format!("{}:evo-guard-hardened", incumbent.strategy_ref);
        for w in &mut p.waves {
            if w.action != WaveAction::ReturnInconclusive {
                w.verification_plan_ref = Some("plan:guard_and_differential_strict".into());
            }
        }
        for term in [Termination::RepeatedAction, Termination::CyclingState] {
            if !p.termination.contains(&term) {
                p.termination.push(term);
            }
        }
        ensure_terminal_wave(&mut p.waves);
        push_candidate(
            &mut candidates,
            "evo-guard-hardened",
            "safety",
            format!(
                "Attached strict Guard + Differential verification plan to every active wave to \
                 eliminate {blindspots} verifier blindspot(s) and {} wrong-accept(s).",
                report.wrong_accepted_tasks.len()
            ),
            p,
        )?;
    }

    // 3. Add StrongerExecutor escalation wave when capability ceiling is hit.
    let ceiling = count_of(FailureTaxonomy::CapabilityCeiling);
    if ceiling > 0 {
        let mut p = incumbent.clone();
        p.strategy_ref = format!("{}:evo-escalate", incumbent.strategy_ref);
        if !p
            .waves
            .iter()
            .any(|w| w.action == WaveAction::StrongerExecutor)
        {
            let pos = p
                .waves
                .iter()
                .position(|w| w.action == WaveAction::ReturnInconclusive)
                .unwrap_or(p.waves.len());
            p.waves.insert(
                pos,
                Wave {
                    wave: pos as u64,
                    action: WaveAction::StrongerExecutor,
                    max_fan_out: Some(1),
                    verification_plan_ref: Some("plan:stronger_tier_verified".into()),
                },
            );
        }
        p.bounds.max_iterations = (p.bounds.max_iterations + 2).min(limits.max_iterations_cap);
        ensure_terminal_wave(&mut p.waves);
        push_candidate(
            &mut candidates,
            "evo-escalate",
            "accuracy",
            format!(
                "Inserted StrongerExecutor wave prior to ReturnInconclusive for {ceiling} \
                 capability-ceiling task(s)."
            ),
            p,
        )?;
    }

    // 4. Cost/latency Pareto tightening candidate when wrong_accepted == 0.
    if report.wrong_accepted_tasks.is_empty() {
        let mut p = incumbent.clone();
        p.strategy_ref = format!("{}:evo-fastpath-lean", incumbent.strategy_ref);
        if !p
            .waves
            .first()
            .is_some_and(|w| w.action == WaveAction::FastPath)
        {
            p.waves.insert(
                0,
                Wave {
                    wave: 0,
                    action: WaveAction::FastPath,
                    max_fan_out: Some(1),
                    verification_plan_ref: Some("plan:fast_verified".into()),
                },
            );
        }
        for w in &mut p.waves {
            if w.action == WaveAction::IndependentMethods {
                let current = w.max_fan_out.unwrap_or(p.bounds.max_concurrent_children);
                w.max_fan_out = Some((current.saturating_sub(1)).max(2));
            }
        }
        ensure_terminal_wave(&mut p.waves);
        push_candidate(
            &mut candidates,
            "evo-fastpath-lean",
            "cost_latency",
            "Prepended verified FastPath Wave 0 and trimmed Wave 1 fan-out to reduce token/latency cost."
                .into(),
            p,
        )?;
    }

    Ok(candidates)
}

/// Measured evaluation point for Pareto selection across tuned strategy candidates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateEvalPoint {
    pub candidate_id: String,
    pub verified_successes: u64,
    pub wrong_accepted: u64,
    pub tokens_total: u64,
    pub wall_ms_p95: u64,
}

impl CandidateEvalPoint {
    /// True when `self` Pareto-dominates `other` (at least as good on every
    /// objective and strictly better on at least one).
    pub fn dominates(&self, other: &Self) -> bool {
        let ge_all = self.verified_successes >= other.verified_successes
            && self.wrong_accepted <= other.wrong_accepted
            && self.tokens_total <= other.tokens_total
            && self.wall_ms_p95 <= other.wall_ms_p95;
        let gt_any = self.verified_successes > other.verified_successes
            || self.wrong_accepted < other.wrong_accepted
            || self.tokens_total < other.tokens_total
            || self.wall_ms_p95 < other.wall_ms_p95;
        ge_all && gt_any
    }
}

/// Filter candidates that match or beat `incumbent` on safety (`wrong_accepted`)
/// and correctness (`verified_successes`), then return the non-dominated Pareto
/// frontier sorted by highest `verified_successes`, lowest `tokens_total`,
/// lowest `wall_ms_p95`.
pub fn select_pareto_candidates(
    incumbent: &CandidateEvalPoint,
    candidates: &[CandidateEvalPoint],
) -> Vec<CandidateEvalPoint> {
    let eligible: Vec<CandidateEvalPoint> = candidates
        .iter()
        .filter(|c| {
            c.wrong_accepted <= incumbent.wrong_accepted
                && c.verified_successes >= incumbent.verified_successes
        })
        .cloned()
        .collect();

    let mut frontier: Vec<CandidateEvalPoint> = eligible
        .iter()
        .filter(|cand| !eligible.iter().any(|other| other.dominates(cand)))
        .cloned()
        .collect();

    frontier.sort_by(|a, b| {
        b.verified_successes
            .cmp(&a.verified_successes)
            .then_with(|| a.wrong_accepted.cmp(&b.wrong_accepted))
            .then_with(|| a.tokens_total.cmp(&b.tokens_total))
            .then_with(|| a.wall_ms_p95.cmp(&b.wall_ms_p95))
            .then_with(|| a.candidate_id.cmp(&b.candidate_id))
    });
    frontier
}
