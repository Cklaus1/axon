//! Cortex Wave multi-wave verification & test-time amplification orchestrator (v2).
//!
//! Consumes a validated [`IntelligenceStrategyProfile`] and drives waves 0..=5
//! (`fast_path` -> `independent_methods` -> `fresh_context_retry` -> `repair`
//! -> `stronger_executor` -> `return_inconclusive`) while streaming candidate
//! and oracle observations into [`crate::verify::reduce`], cancelling sibling
//! branches on early consensus (`Event::CancelRun`), enforcing per-wave
//! reasoning-token budgets (aborting overthinking branches mid-stream),
//! supporting shared-prefix KV reuse & C4-pinned EditSwap specialist routing,
//! maintaining a compact failure graveyard (with structured counterexamples)
//! for clean-context resets, and enforcing every declared bound and
//! termination condition.
//!
//! Holds no authority: it produces a typed [`OrchestrationReport`] with full
//! trace and consensus provenance, never minting evidence identities or
//! admitting candidates.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::contracts::{
    Contract, ExecutionStatus, IntelligenceStrategyProfile, Termination, WaveAction,
};
use crate::error::{ForgeError, Result};
use crate::proc::CancelToken;
use crate::verify::{reduce, ConsensusOutcome, ConsensusState, Event, EventBatch, RunOracle, RunResult};

/// Compact, transcript-free failure record carried across clean-context resets.
///
/// Contains only structured facts (artifact digest, error class, verified
/// facts, rejected hypotheses, optional adversarial counterexample) — never
/// raw chain-of-thought or stale dialog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailureDossier {
    /// Content digest (`sha256:...`) of the failed candidate artifact or answer.
    pub artifact_hash: String,
    /// Structured error class (e.g. `test_failure`, `reasoning_budget_exceeded`, `oracle_disagreement`).
    pub error_class: String,
    /// Facts already verified by checks or oracles.
    pub verified_facts: Vec<String>,
    /// Approaches or hypotheses already disproven and not to repeat.
    pub rejected_hypotheses: Vec<String>,
    /// Optional structured counterexample witness (fuzz/SMT/differential disagreement).
    pub counterexample: Option<String>,
}

impl FailureDossier {
    /// Serialize the dossier as canonical JSON.
    pub fn to_value(&self) -> Value {
        json!({
            "artifact_hash": self.artifact_hash,
            "error_class": self.error_class,
            "verified_facts": self.verified_facts,
            "rejected_hypotheses": self.rejected_hypotheses,
            "counterexample": self.counterexample,
        })
    }
}

/// Optional C4-pinned CERE EditSwap specialist edit assigned to a wave.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditSwapPin {
    /// Registered edit name in CERE (`[[deployments.native.edits]]`).
    pub name: String,
    /// Expected SHA-256 hex digest pinned via `?expected_sha256=...`.
    pub expected_sha256: String,
}

/// Request dispatched to a [`BranchExecutor`] for one candidate branch in a wave.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchRequest {
    /// Unique identifier for this branch run (`w<wave>-i<idx>-b<b>`).
    pub run_id: String,
    /// Zero-based wave number from the strategy profile.
    pub wave: u64,
    /// Action this wave is performing.
    pub action: WaveAction,
    /// Zero-based index within the wave's fan-out.
    pub branch_index: usize,
    /// Diverse method tag assigned to this branch (e.g. `direct`, `symbolic`, `differential`).
    pub method: String,
    /// Deterministic seed derived for this branch.
    pub seed: u64,
    /// True when the executor should escalate to a stronger model/backend tier.
    pub stronger_tier: bool,
    /// Optional per-wave reasoning token ceiling; executor aborts mid-stream if exceeded before code output.
    pub reasoning_budget_tokens: Option<u64>,
    /// When true, executor places identical task context first and appends the short method suffix last for KV prefix sharing.
    pub prefix_shared: bool,
    /// Optional C4-pinned EditSwap specialist edit to activate for this wave.
    pub editswap_specialist: Option<EditSwapPin>,
    /// Compact failure dossiers from earlier waves (present on fresh-context retry, repair, escalation).
    pub failure_graveyard: Vec<FailureDossier>,
    /// Mandatory obligation references from the strategy profile.
    pub mandatory_obligation_refs: Vec<String>,
}

/// Structured result returned by a [`BranchExecutor`] for one branch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchOutput {
    /// Canonical answer or artifact identifier produced by this branch (`None` if failed/abstained).
    pub answer: Option<String>,
    /// Optional content digest of the candidate artifact (`sha256:...`); derived from `answer` if omitted.
    pub artifact_hash: Option<String>,
    /// Execution status of the branch.
    pub execution_status: ExecutionStatus,
    /// Whether the candidate was extracted mechanically (non-mechanical answers never count).
    pub mechanical: bool,
    /// Independent oracle observation for this branch, if verification ran and passed.
    pub oracle: Option<BranchOracle>,
    /// True when a tool/runtime error occurred during this branch.
    pub tool_error: bool,
    /// Failure class when the branch did not produce a verified answer.
    pub error_class: Option<String>,
    /// Verified facts learned during this branch (e.g. failing test name, invariant violation).
    pub verified_facts: Vec<String>,
    /// Disproven hypothesis to record in the failure graveyard.
    pub rejected_hypothesis: Option<String>,
    /// Optional adversarial counterexample witness discovered during verification.
    pub counterexample: Option<String>,
    /// Tokens consumed by this branch (if measured).
    pub tokens_used: Option<u64>,
    /// Reasoning tokens consumed by this branch (if measured).
    pub reasoning_tokens_used: Option<u64>,
    /// True when the executor aborted this branch mid-stream for exceeding `reasoning_budget_tokens`.
    pub reasoning_budget_exceeded: bool,
    /// Cost units consumed by this branch (if measured).
    pub cost_units: u64,
}

/// Oracle outcome observed for a branch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchOracle {
    /// Oracle identifier (e.g. `oracle:exact_calc`, `oracle:pinned_suite`).
    pub oracle_ref: String,
    /// Whether the oracle passed (`true`) or failed (`false`).
    pub pass: bool,
    /// Candidate answers this oracle is independent of.
    pub independent_of: Vec<String>,
    /// Generator/method names this oracle is independent of.
    pub independent_of_methods: Vec<String>,
}

/// Pluggable branch execution seam for the multi-wave orchestrator.
///
/// Implementations may call CERE (`n > 1` or concurrent requests), Cortex,
/// Forge Primitives, or deterministic test stubs.
pub trait BranchExecutor {
    /// Execute a single branch. Should observe `cancel.is_cancelled()` and stop
    /// early when a sibling branch already reached consensus.
    fn run_branch(&self, request: &BranchRequest, cancel: &CancelToken) -> BranchOutput;
}

/// Configuration for one [`orchestrate`] run.
#[derive(Debug, Clone)]
pub struct OrchestrationConfig {
    /// Distinct-method agreement quorum for [`crate::verify::reduce`].
    pub quorum: NonZeroU32,
    /// Method names cycled across parallel branches in `independent_methods` waves.
    pub diverse_methods: Vec<String>,
    /// Base seed used to derive deterministic per-branch seeds.
    pub base_seed: u64,
    /// Maximum wall-clock duration before `Termination::Deadline` stops the loop.
    pub deadline: Duration,
    /// Optional cost-unit budget ceiling (`Termination::BudgetExhausted`).
    pub max_cost_units: Option<u64>,
    /// Maximum consecutive tool errors before `Termination::RepeatedToolError` halts.
    pub max_repeated_tool_errors: u64,
    /// Per-wave reasoning token caps (e.g. wave 0 -> 1500, wave 1 -> 2500) to abort overthinking mid-stream.
    pub wave_reasoning_budgets: BTreeMap<u64, u64>,
    /// Fallback reasoning token budget when a wave has no explicit override.
    pub default_reasoning_budget: Option<u64>,
    /// Place shared task context first and method suffix last so CERE reuses KV prefix cache across parallel branches.
    pub share_prefix_in_wave: bool,
    /// Optional per-wave C4-pinned EditSwap specialist edits.
    pub specialist_edits: BTreeMap<u64, EditSwapPin>,
}

impl Default for OrchestrationConfig {
    fn default() -> Self {
        Self {
            quorum: NonZeroU32::new(2).unwrap(),
            diverse_methods: vec![
                "direct".into(),
                "symbolic".into(),
                "differential".into(),
                "property_guided".into(),
            ],
            base_seed: 1,
            deadline: Duration::from_secs(300),
            max_cost_units: None,
            max_repeated_tool_errors: 3,
            wave_reasoning_budgets: BTreeMap::new(),
            default_reasoning_budget: None,
            share_prefix_in_wave: true,
            specialist_edits: BTreeMap::new(),
        }
    }
}

/// Trace of one wave executed during [`orchestrate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaveTrace {
    pub wave: u64,
    pub action: WaveAction,
    pub dispatched_runs: Vec<String>,
    pub cancelled_runs: Vec<String>,
    pub outcome_after_wave: ConsensusOutcome,
}

/// Complete, auditable report of a multi-wave orchestration run.
#[derive(Debug, Clone)]
pub struct OrchestrationReport {
    /// Final consensus outcome (`Agreed`, `Resolved`, `Conflict`, `Pending`, `Inconclusive`).
    pub outcome: ConsensusOutcome,
    /// Winning canonical answer/candidate ref when accepted (`Agreed` or `Resolved` or fast-path oracle pass).
    pub winner: Option<String>,
    /// Final reduction state from [`crate::verify::reduce`].
    pub state: ConsensusState,
    /// Per-wave execution trace.
    pub waves_executed: Vec<WaveTrace>,
    /// Run IDs cancelled early after consensus or external cancellation.
    pub cancelled_runs: Vec<String>,
    /// Compact failure graveyard accumulated across waves.
    pub failure_graveyard: Vec<FailureDossier>,
    /// Why the loop halted if it stopped early due to a termination condition.
    pub termination_reason: Option<Termination>,
    /// Total branches actually executed (non-cancelled).
    pub branches_executed: u64,
    /// Total retries consumed across `fresh_context_retry` / `repair` waves.
    pub retries_used: u64,
    /// Total cost units accumulated across executed branches.
    pub total_cost_units: u64,
    /// Total tokens accumulated when reported by branches.
    pub total_tokens: Option<u64>,
    /// Total reasoning tokens accumulated when reported by branches.
    pub total_reasoning_tokens: Option<u64>,
    /// Branches aborted mid-stream by the reasoning-budget governor.
    pub reasoning_aborts: u64,
}

impl OrchestrationReport {
    /// Serialize the orchestration report to canonical JSON.
    pub fn to_value(&self) -> Value {
        let waves: Vec<Value> = self
            .waves_executed
            .iter()
            .map(|w| {
                json!({
                    "wave": w.wave,
                    "action": w.action.as_str(),
                    "dispatched_runs": w.dispatched_runs,
                    "cancelled_runs": w.cancelled_runs,
                    "outcome_after_wave": outcome_label(&w.outcome_after_wave),
                })
            })
            .collect();
        let graveyard: Vec<Value> = self
            .failure_graveyard
            .iter()
            .map(FailureDossier::to_value)
            .collect();
        json!({
            "outcome": outcome_label(&self.outcome),
            "winner": self.winner,
            "state": self.state.to_value(),
            "waves_executed": waves,
            "cancelled_runs": self.cancelled_runs,
            "failure_graveyard": graveyard,
            "termination_reason": self.termination_reason.map(|t| t.as_str()),
            "branches_executed": self.branches_executed,
            "retries_used": self.retries_used,
            "total_cost_units": self.total_cost_units,
            "total_tokens": self.total_tokens,
            "total_reasoning_tokens": self.total_reasoning_tokens,
            "reasoning_aborts": self.reasoning_aborts,
        })
    }
}

fn outcome_label(o: &ConsensusOutcome) -> &'static str {
    match o {
        ConsensusOutcome::Pending => "pending",
        ConsensusOutcome::Agreed { .. } => "agreed",
        ConsensusOutcome::Conflict { .. } => "conflict",
        ConsensusOutcome::Resolved { .. } => "resolved",
        ConsensusOutcome::Undecided => "undecided",
    }
}

fn outcome_winner(o: &ConsensusOutcome) -> Option<String> {
    match o {
        ConsensusOutcome::Agreed { candidate } | ConsensusOutcome::Resolved { candidate, .. } => {
            Some(candidate.clone())
        }
        _ => None,
    }
}

fn hash_text(s: &str) -> String {
    format!("sha256:{:x}", Sha256::digest(s.as_bytes()))
}

fn has_termination(list: &[Termination], target: Termination) -> bool {
    list.contains(&target)
}

/// Run the Cortex Wave multi-wave verification loop for `profile`.
///
/// Validates `profile` first (refusing malformed strategies), then executes its
/// declared waves in order while enforcing `profile.bounds`, streaming results
/// into [`crate::verify::reduce`], enforcing per-wave reasoning budgets,
/// cancelling remaining sibling branches once consensus or independent-oracle
/// acceptance is reached, and stopping cleanly on any declared [`Termination`]
/// condition.
pub fn orchestrate(
    profile: &IntelligenceStrategyProfile,
    config: &OrchestrationConfig,
    executor: &dyn BranchExecutor,
    cancel: &CancelToken,
) -> Result<OrchestrationReport> {
    const OP: &str = "orchestrate";
    profile.check()?;
    if config.diverse_methods.is_empty() {
        return Err(ForgeError::refused(
            OP,
            "diverse_methods",
            "at least one method name is required",
        ));
    }

    let started = Instant::now();
    let max_concurrent = (profile.bounds.max_concurrent_children as usize).max(1);
    let max_iterations = profile.bounds.max_iterations;
    let max_retries = profile.bounds.max_retries;

    let mut events: Vec<Event> = Vec::new();
    let mut waves_executed: Vec<WaveTrace> = Vec::new();
    let mut all_cancelled: Vec<String> = Vec::new();
    let mut graveyard: Vec<FailureDossier> = Vec::new();
    let mut seen_state_hashes: BTreeSet<String> = BTreeSet::new();
    let mut seen_action_fingerprints: BTreeSet<String> = BTreeSet::new();

    let mut branches_executed: u64 = 0;
    let mut retries_used: u64 = 0;
    let mut total_cost_units: u64 = 0;
    let mut total_tokens: Option<u64> = None;
    let mut total_reasoning_tokens: Option<u64> = None;
    let mut reasoning_aborts: u64 = 0;
    let mut consecutive_tool_errors: u64 = 0;
    let mut termination_reason: Option<Termination> = None;
    let mut direct_oracle_winner: Option<(String, String)> = None;

    let reduce_now = |ev: &[Event]| -> Result<ConsensusState> {
        Ok(reduce(&EventBatch {
            quorum: config.quorum,
            events: ev.to_vec(),
        }))
    };

    let mut state = reduce_now(&events)?;

    for (wave_idx, wave) in profile.waves.iter().enumerate() {
        if cancel.is_cancelled() {
            events.push(Event::CancelRequested);
            state = reduce_now(&events)?;
            break;
        }
        if has_termination(&profile.termination, Termination::Deadline)
            && started.elapsed() >= config.deadline
        {
            termination_reason = Some(Termination::Deadline);
            break;
        }
        if has_termination(&profile.termination, Termination::BudgetExhausted)
            && config
                .max_cost_units
                .is_some_and(|cap| total_cost_units >= cap)
        {
            events.push(Event::BudgetExhausted);
            state = reduce_now(&events)?;
            termination_reason = Some(Termination::BudgetExhausted);
            break;
        }
        if branches_executed >= max_iterations {
            if has_termination(&profile.termination, Termination::BudgetExhausted) {
                events.push(Event::BudgetExhausted);
                state = reduce_now(&events)?;
                termination_reason = Some(Termination::BudgetExhausted);
            }
            break;
        }

        if wave.action == WaveAction::ReturnInconclusive {
            waves_executed.push(WaveTrace {
                wave: wave.wave,
                action: wave.action,
                dispatched_runs: Vec::new(),
                cancelled_runs: Vec::new(),
                outcome_after_wave: state.outcome.clone(),
            });
            break;
        }

        if matches!(
            wave.action,
            WaveAction::FreshContextRetry | WaveAction::Repair
        ) {
            if retries_used >= max_retries {
                continue;
            }
            retries_used += 1;
        }

        let desired_fan_out = match wave.action {
            WaveAction::FastPath => 1,
            WaveAction::IndependentMethods => wave
                .max_fan_out
                .map(|f| f as usize)
                .unwrap_or(max_concurrent)
                .min(max_concurrent)
                .max(1),
            WaveAction::FreshContextRetry
            | WaveAction::Repair
            | WaveAction::StrongerExecutor => wave
                .max_fan_out
                .map(|f| f as usize)
                .unwrap_or(1)
                .min(max_concurrent)
                .max(1),
            WaveAction::ReturnInconclusive => 0,
        };

        let remaining_iters = (max_iterations.saturating_sub(branches_executed)) as usize;
        let fan_out = desired_fan_out.min(remaining_iters);
        if fan_out == 0 {
            if has_termination(&profile.termination, Termination::BudgetExhausted) {
                events.push(Event::BudgetExhausted);
                state = reduce_now(&events)?;
                termination_reason = Some(Termination::BudgetExhausted);
            }
            break;
        }

        let mut dispatched_runs = Vec::with_capacity(fan_out);
        let mut wave_cancelled = Vec::new();
        let mut branch_tokens: BTreeMap<String, CancelToken> = BTreeMap::new();
        let mut requests = Vec::with_capacity(fan_out);

        for b in 0..fan_out {
            let run_id = format!("w{}-i{}-b{}", wave.wave, wave_idx, b);
            let method = match wave.action {
                WaveAction::FastPath => "fast_path".to_string(),
                WaveAction::IndependentMethods => {
                    config.diverse_methods[b % config.diverse_methods.len()].clone()
                }
                WaveAction::FreshContextRetry => format!(
                    "fresh_retry_{}",
                    config.diverse_methods[b % config.diverse_methods.len()]
                ),
                WaveAction::Repair => format!(
                    "repair_{}",
                    config.diverse_methods[b % config.diverse_methods.len()]
                ),
                WaveAction::StrongerExecutor => "stronger_executor".to_string(),
                WaveAction::ReturnInconclusive => unreachable!(),
            };
            let seed = config
                .base_seed
                .wrapping_add(wave.wave.wrapping_mul(1009))
                .wrapping_add(b as u64);
            let reasoning_budget_tokens = config
                .wave_reasoning_budgets
                .get(&wave.wave)
                .copied()
                .or(config.default_reasoning_budget);
            let editswap_specialist = config.specialist_edits.get(&wave.wave).cloned();
            let req = BranchRequest {
                run_id: run_id.clone(),
                wave: wave.wave,
                action: wave.action,
                branch_index: b,
                method,
                seed,
                stronger_tier: wave.action == WaveAction::StrongerExecutor,
                reasoning_budget_tokens,
                prefix_shared: config.share_prefix_in_wave,
                editswap_specialist,
                failure_graveyard: if matches!(
                    wave.action,
                    WaveAction::FreshContextRetry
                        | WaveAction::Repair
                        | WaveAction::StrongerExecutor
                ) {
                    graveyard.clone()
                } else {
                    Vec::new()
                },
                mandatory_obligation_refs: profile.mandatory_obligation_refs.clone(),
            };
            events.push(Event::Started {
                run_id: run_id.clone(),
            });
            dispatched_runs.push(run_id.clone());
            branch_tokens.insert(run_id, CancelToken::new());
            requests.push(req);
        }

        let prev_completed = branches_executed;
        let mut wave_gained_evidence = false;
        let mut halted_mid_wave = false;

        let cancel_remaining = |rem: &[BranchRequest],
                                tokens: &BTreeMap<String, CancelToken>,
                                ev: &mut Vec<Event>,
                                w_can: &mut Vec<String>,
                                a_can: &mut Vec<String>| {
            for r in rem {
                tokens[&r.run_id].cancel();
                ev.push(Event::CancelRun {
                    run_id: r.run_id.clone(),
                });
                ev.push(Event::Completed(RunResult {
                    run_id: r.run_id.clone(),
                    candidate: None,
                    method: r.method.clone(),
                    seed: r.seed,
                    role: r.action.as_str().to_string(),
                    execution_status: ExecutionStatus::Cancelled,
                    mechanical: false,
                    oracle: None,
                }));
                w_can.push(r.run_id.clone());
                a_can.push(r.run_id.clone());
            }
        };

        for (idx, req) in requests.iter().enumerate() {
            if cancel.is_cancelled() {
                events.push(Event::CancelRequested);
                cancel_remaining(
                    &requests[idx..],
                    &branch_tokens,
                    &mut events,
                    &mut wave_cancelled,
                    &mut all_cancelled,
                );
                state = reduce_now(&events)?;
                halted_mid_wave = true;
                break;
            }
            if has_termination(&profile.termination, Termination::Deadline)
                && started.elapsed() >= config.deadline
            {
                termination_reason = Some(Termination::Deadline);
                cancel_remaining(
                    &requests[idx..],
                    &branch_tokens,
                    &mut events,
                    &mut wave_cancelled,
                    &mut all_cancelled,
                );
                state = reduce_now(&events)?;
                halted_mid_wave = true;
                break;
            }
            if has_termination(&profile.termination, Termination::BudgetExhausted)
                && config
                    .max_cost_units
                    .is_some_and(|cap| total_cost_units >= cap)
            {
                events.push(Event::BudgetExhausted);
                termination_reason = Some(Termination::BudgetExhausted);
                cancel_remaining(
                    &requests[idx..],
                    &branch_tokens,
                    &mut events,
                    &mut wave_cancelled,
                    &mut all_cancelled,
                );
                state = reduce_now(&events)?;
                halted_mid_wave = true;
                break;
            }

            let out = executor.run_branch(req, &branch_tokens[&req.run_id]);
            branches_executed += 1;
            total_cost_units = total_cost_units.saturating_add(out.cost_units);
            if let Some(t) = out.tokens_used {
                total_tokens = Some(total_tokens.unwrap_or(0).saturating_add(t));
            }
            if let Some(rt) = out.reasoning_tokens_used {
                total_reasoning_tokens = Some(total_reasoning_tokens.unwrap_or(0).saturating_add(rt));
            }
            if out.reasoning_budget_exceeded {
                reasoning_aborts = reasoning_aborts.saturating_add(1);
            }
            if out.tool_error {
                consecutive_tool_errors += 1;
            } else {
                consecutive_tool_errors = 0;
            }

            let oracle_failed = out.oracle.as_ref().is_some_and(|o| !o.pass);
            let run_oracle = out.oracle.as_ref().filter(|o| o.pass).map(|o| RunOracle {
                oracle_ref: o.oracle_ref.clone(),
                independent_of: o.independent_of.clone(),
                independent_of_methods: o.independent_of_methods.clone(),
            });

            // A candidate rejected by a failing oracle or aborted for reasoning exhaustion
            // is NOT eligible for consensus agreement.
            let candidate_for_tally = if oracle_failed || out.reasoning_budget_exceeded {
                None
            } else {
                out.answer.clone()
            };

            events.push(Event::Completed(RunResult {
                run_id: req.run_id.clone(),
                candidate: candidate_for_tally,
                method: req.method.clone(),
                seed: req.seed,
                role: req.action.as_str().to_string(),
                execution_status: out.execution_status,
                mechanical: out.mechanical && !out.reasoning_budget_exceeded,
                oracle: run_oracle,
            }));

            if let Some(ans) = &out.answer {
                wave_gained_evidence = true;
                let art_hash = out
                    .artifact_hash
                    .clone()
                    .unwrap_or_else(|| hash_text(ans));
                let action_fp = format!("{}:{}:{}", wave.action.as_str(), req.method, art_hash);
                let is_repeated = !seen_action_fingerprints.insert(action_fp);
                let is_cycling = !seen_state_hashes.insert(art_hash.clone());

                let branch_failed = oracle_failed
                    || out.reasoning_budget_exceeded
                    || out.execution_status != ExecutionStatus::Success
                    || !out.mechanical
                    || out.tool_error
                    || out.error_class.is_some();
                if branch_failed {
                    let mut facts = out.verified_facts.clone();
                    if out.reasoning_budget_exceeded {
                        facts.push(
                            "reasoning_budget_exceeded: aborted mid-stream; retry concisely"
                                .into(),
                        );
                    }
                    graveyard.push(FailureDossier {
                        artifact_hash: art_hash,
                        error_class: if out.reasoning_budget_exceeded {
                            "reasoning_budget_exceeded".into()
                        } else {
                            out.error_class
                                .clone()
                                .unwrap_or_else(|| "unverified_or_failed".into())
                        },
                        verified_facts: facts,
                        rejected_hypotheses: out.rejected_hypothesis.iter().cloned().collect(),
                        counterexample: out.counterexample.clone(),
                    });
                }

                // Independent verified oracle on single-branch waves (fast path, fresh retry,
                // repair, stronger executor) settles the task directly when declared independent
                // of both the candidate answer and its generator method.
                if let Some(orc) = out.oracle.as_ref().filter(|o| o.pass) {
                    let ind_ans = orc.independent_of.iter().any(|c| c == ans);
                    let ind_method = orc.independent_of_methods.is_empty()
                        || orc.independent_of_methods.iter().any(|m| m == &req.method);
                    if ind_ans
                        && ind_method
                        && out.execution_status == ExecutionStatus::Success
                        && out.mechanical
                        && !out.reasoning_budget_exceeded
                    {
                        direct_oracle_winner = Some((ans.clone(), orc.oracle_ref.clone()));
                    }
                }

                state = reduce_now(&events)?;
                if outcome_winner(&state.outcome).is_some() || direct_oracle_winner.is_some() {
                    cancel_remaining(
                        &requests[idx + 1..],
                        &branch_tokens,
                        &mut events,
                        &mut wave_cancelled,
                        &mut all_cancelled,
                    );
                    state = reduce_now(&events)?;
                    halted_mid_wave = true;
                    break;
                }

                if is_repeated
                    && has_termination(&profile.termination, Termination::RepeatedAction)
                    && idx + 1 == requests.len()
                    && wave_idx > 0
                {
                    termination_reason = Some(Termination::RepeatedAction);
                } else if is_cycling
                    && has_termination(&profile.termination, Termination::CyclingState)
                    && matches!(
                        wave.action,
                        WaveAction::FreshContextRetry | WaveAction::Repair
                    )
                {
                    termination_reason = Some(Termination::CyclingState);
                    cancel_remaining(
                        &requests[idx + 1..],
                        &branch_tokens,
                        &mut events,
                        &mut wave_cancelled,
                        &mut all_cancelled,
                    );
                    state = reduce_now(&events)?;
                    halted_mid_wave = true;
                    break;
                }
            } else {
                let art_hash = out
                    .artifact_hash
                    .clone()
                    .unwrap_or_else(|| hash_text(&format!("empty:{}", req.run_id)));
                let mut facts = out.verified_facts.clone();
                if out.reasoning_budget_exceeded {
                    facts.push(
                        "reasoning_budget_exceeded: aborted mid-stream; retry concisely".into(),
                    );
                }
                graveyard.push(FailureDossier {
                    artifact_hash: art_hash,
                    error_class: if out.reasoning_budget_exceeded {
                        "reasoning_budget_exceeded".into()
                    } else {
                        out.error_class.clone().unwrap_or_else(|| {
                            if out.tool_error {
                                "tool_error".into()
                            } else {
                                "abstained".into()
                            }
                        })
                    },
                    verified_facts: facts,
                    rejected_hypotheses: out.rejected_hypothesis.iter().cloned().collect(),
                    counterexample: out.counterexample.clone(),
                });
                state = reduce_now(&events)?;
            }

            if has_termination(&profile.termination, Termination::RepeatedToolError)
                && consecutive_tool_errors >= config.max_repeated_tool_errors
            {
                termination_reason = Some(Termination::RepeatedToolError);
                cancel_remaining(
                    &requests[idx + 1..],
                    &branch_tokens,
                    &mut events,
                    &mut wave_cancelled,
                    &mut all_cancelled,
                );
                state = reduce_now(&events)?;
                halted_mid_wave = true;
                break;
            }
        }

        if !wave_gained_evidence
            && branches_executed > prev_completed
            && has_termination(&profile.termination, Termination::NoEvidenceGain)
            && termination_reason.is_none()
            && outcome_winner(&state.outcome).is_none()
            && direct_oracle_winner.is_none()
        {
            termination_reason = Some(Termination::NoEvidenceGain);
            halted_mid_wave = true;
        }

        let effective_outcome = if let Some((cand, oref)) = &direct_oracle_winner {
            if outcome_winner(&state.outcome).is_some() {
                state.outcome.clone()
            } else {
                ConsensusOutcome::Resolved {
                    candidate: cand.clone(),
                    oracle_refs: vec![oref.clone()],
                }
            }
        } else {
            state.outcome.clone()
        };

        waves_executed.push(WaveTrace {
            wave: wave.wave,
            action: wave.action,
            dispatched_runs,
            cancelled_runs: wave_cancelled,
            outcome_after_wave: effective_outcome.clone(),
        });

        if outcome_winner(&effective_outcome).is_some()
            || halted_mid_wave
            || termination_reason.is_some()
        {
            break;
        }
    }

    let final_outcome = if let Some((cand, oref)) = direct_oracle_winner {
        if outcome_winner(&state.outcome).is_some() {
            state.outcome.clone()
        } else {
            ConsensusOutcome::Resolved {
                candidate: cand,
                oracle_refs: vec![oref],
            }
        }
    } else {
        state.outcome.clone()
    };
    let winner = outcome_winner(&final_outcome);

    Ok(OrchestrationReport {
        outcome: final_outcome,
        winner,
        state,
        waves_executed,
        cancelled_runs: all_cancelled,
        failure_graveyard: graveyard,
        termination_reason,
        branches_executed,
        retries_used,
        total_cost_units,
        total_tokens,
        total_reasoning_tokens,
        reasoning_aborts,
    })
}
