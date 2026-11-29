//! Verification engine (FI-3): plan, run, reduce.
//!
//! The engine runs candidate results against checks and reports what was
//! observed. It decides nothing about a candidate's fate, and it mints neither
//! an evidence identity nor an execution receipt (spec section 2):
//!
//! * [`plan`] orders the checks for a contract's obligations. A plan can be
//!   narrowed to a cheaper one, never past a mandatory obligation.
//! * [`run`] executes a plan through a caller-supplied [`CheckRunner`] and
//!   returns [`Observation`]s, the crate's one observation type. An
//!   observation becomes an `IntelligenceEvidencePayload` only through
//!   [`crate::attach::evidence_payload`], with an evidence reference the
//!   caller supplies.
//! * [`reduce`] folds one batch of run events into a [`ConsensusState`]. It is
//!   a function of the batch as a multiset: event order never matters (I024).
//!
//! Execution status and verification status stay separate fields throughout.
//! The only route from one to the other is [`verification_status`].

mod reduce;

use serde_json::{Map, Value};

use crate::attach::Observation;
use crate::contracts::walk::Out;
use crate::contracts::{EvidenceClass, EvidenceKind, ExecutionStatus, VerificationStatus};
use crate::error::{ForgeError, Result};
use crate::proc::CancelToken;

pub use reduce::{
    reduce, CandidateTally, ConsensusOutcome, ConsensusState, Event, EventBatch, RunCounts,
    RunOracle, RunResult,
};

/// What a completed check found. Only meaningful beside an execution status of
/// `SUCCESS`; see [`verification_status`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CheckVerdict {
    /// The obligation holds for the candidate.
    Holds,
    /// The obligation is violated by the candidate.
    Violated,
    /// The check completed and could not decide.
    Undetermined,
}

/// The one function from an execution status to a verification status.
///
/// A verdict counts only when the execution succeeded: a timeout, an error or
/// a cancellation is never a pass, whatever verdict accompanies it (I006). A
/// check that could not run at all is `NOT_RUN`; one that started and did not
/// finish is `INCONCLUSIVE`.
pub fn verification_status(
    execution: ExecutionStatus,
    verdict: Option<CheckVerdict>,
) -> VerificationStatus {
    match (execution, verdict) {
        (ExecutionStatus::Success, Some(CheckVerdict::Holds)) => VerificationStatus::Pass,
        (ExecutionStatus::Success, Some(CheckVerdict::Violated)) => VerificationStatus::Fail,
        (ExecutionStatus::Success, Some(CheckVerdict::Undetermined) | None) => {
            VerificationStatus::Inconclusive
        }
        (ExecutionStatus::Error | ExecutionStatus::Timeout, _) => VerificationStatus::Inconclusive,
        (ExecutionStatus::Cancelled | ExecutionStatus::Unsupported, _) => {
            VerificationStatus::NotRun
        }
    }
}

/// One way to discharge an obligation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckOption {
    /// The declared method identity of the check.
    pub method: String,
    /// The kind of observation the check yields.
    pub kind: EvidenceKind,
    /// The class the check declares for its observation. A label, not a rank.
    pub evidence_class: EvidenceClass,
    /// Whether the check executes untrusted code and therefore runs only
    /// through an isolating seam that issues execution receipts.
    pub protected: bool,
    /// Declared cost in the caller's unit; used only to pick the cheaper of
    /// two options for the same obligation.
    pub cost: u64,
}

/// Something the contract requires to be checked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Obligation {
    /// The obligation's reference; unique within one call.
    pub obligation_ref: String,
    /// A mandatory obligation is in every plan, whatever it costs.
    pub mandatory: bool,
    /// The checks that each discharge it; at least one.
    pub options: Vec<CheckOption>,
}

/// One check of a plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedCheck {
    /// The obligation the check discharges.
    pub obligation_ref: String,
    /// Whether that obligation is mandatory.
    pub mandatory: bool,
    /// The declared method identity.
    pub method: String,
    /// The kind of observation.
    pub kind: EvidenceKind,
    /// The declared evidence class.
    pub evidence_class: EvidenceClass,
    /// Whether the check needs the isolating seam.
    pub protected: bool,
    /// The declared cost.
    pub cost: u64,
}

/// The ordered checks for one contract under one strategy.
///
/// The fields are private: a plan exists only as the result of [`plan`] or of
/// [`VerificationPlan::narrowed`], so every plan holds a check for every
/// mandatory obligation it was built from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerificationPlan {
    contract_ref: String,
    strategy_ref: String,
    checks: Vec<PlannedCheck>,
}

fn refuse_plan(field: impl Into<String>, reason: impl Into<String>) -> ForgeError {
    ForgeError::refused("verify.plan", field, reason)
}

/// Build the plan for `obligations`: one check per obligation, in the order
/// given, each the cheapest of its options (ties go to the smaller method
/// identity, so the choice does not depend on option order).
///
/// Refuses an empty reference, an empty obligation list, a repeated obligation
/// and an obligation without a usable check.
pub fn plan(
    contract_ref: &str,
    obligations: &[Obligation],
    strategy_ref: &str,
) -> Result<VerificationPlan> {
    if contract_ref.is_empty() {
        return Err(refuse_plan("contract_ref", "empty"));
    }
    if strategy_ref.is_empty() {
        return Err(refuse_plan("strategy_ref", "empty"));
    }
    if obligations.is_empty() {
        return Err(refuse_plan("obligations", "no obligation to plan"));
    }
    let mut checks = Vec::with_capacity(obligations.len());
    for (n, obligation) in obligations.iter().enumerate() {
        let field = format!("obligations[{n}]");
        if obligation.obligation_ref.is_empty() {
            return Err(refuse_plan(format!("{field}.obligation_ref"), "empty"));
        }
        if obligations[..n]
            .iter()
            .any(|earlier| earlier.obligation_ref == obligation.obligation_ref)
        {
            return Err(refuse_plan(
                format!("{field}.obligation_ref"),
                format!("duplicate obligation {:?}", obligation.obligation_ref),
            ));
        }
        if let Some(m) = obligation.options.iter().position(|o| o.method.is_empty()) {
            return Err(refuse_plan(
                format!("{field}.options[{m}].method"),
                "empty method identity",
            ));
        }
        let Some(chosen) = obligation
            .options
            .iter()
            .min_by(|a, b| (a.cost, &a.method).cmp(&(b.cost, &b.method)))
        else {
            return Err(refuse_plan(
                format!("{field}.options"),
                format!(
                    "obligation {:?} has no check; an obligation is never planned as satisfied \
                     without one",
                    obligation.obligation_ref
                ),
            ));
        };
        checks.push(PlannedCheck {
            obligation_ref: obligation.obligation_ref.clone(),
            mandatory: obligation.mandatory,
            method: chosen.method.clone(),
            kind: chosen.kind,
            evidence_class: chosen.evidence_class,
            protected: chosen.protected,
            cost: chosen.cost,
        });
    }
    Ok(VerificationPlan {
        contract_ref: contract_ref.to_string(),
        strategy_ref: strategy_ref.to_string(),
        checks,
    })
}

impl VerificationPlan {
    /// The contract the plan verifies against.
    pub fn contract_ref(&self) -> &str {
        &self.contract_ref
    }

    /// The strategy the plan belongs to. Carried, not resolved.
    pub fn strategy_ref(&self) -> &str {
        &self.strategy_ref
    }

    /// The checks, in execution order.
    pub fn checks(&self) -> &[PlannedCheck] {
        &self.checks
    }

    /// The sum of the declared costs.
    pub fn total_cost(&self) -> u64 {
        self.checks
            .iter()
            .fold(0u64, |sum, c| sum.saturating_add(c.cost))
    }

    /// The cheaper plan that keeps only the obligations named in `keep`, in
    /// the original order.
    ///
    /// Refuses a `keep` list that omits a mandatory obligation, whatever the
    /// omission would save, and one that names an obligation the plan does not
    /// hold or names one twice.
    pub fn narrowed(&self, keep: &[&str]) -> Result<VerificationPlan> {
        for (n, name) in keep.iter().enumerate() {
            if !self.checks.iter().any(|c| c.obligation_ref == *name) {
                return Err(refuse_plan(
                    format!("keep[{n}]"),
                    format!("{name:?} is not an obligation of this plan"),
                ));
            }
            if keep[..n].contains(name) {
                return Err(refuse_plan(
                    format!("keep[{n}]"),
                    format!("{name:?} is named twice"),
                ));
            }
        }
        if let Some(dropped) = self
            .checks
            .iter()
            .find(|c| c.mandatory && !keep.contains(&c.obligation_ref.as_str()))
        {
            return Err(refuse_plan(
                "keep",
                format!(
                    "mandatory obligation {:?} is omitted; cost or confidence never drops a \
                     mandatory obligation",
                    dropped.obligation_ref
                ),
            ));
        }
        Ok(VerificationPlan {
            contract_ref: self.contract_ref.clone(),
            strategy_ref: self.strategy_ref.clone(),
            checks: self
                .checks
                .iter()
                .filter(|c| keep.contains(&c.obligation_ref.as_str()))
                .cloned()
                .collect(),
        })
    }

    /// Refuses unless the plan holds a check for every reference in
    /// `mandatory_obligation_refs` (the list a strategy profile carries).
    pub fn covers(&self, mandatory_obligation_refs: &[String]) -> Result<()> {
        match mandatory_obligation_refs
            .iter()
            .find(|r| !self.checks.iter().any(|c| &c.obligation_ref == *r))
        {
            Some(missing) => Err(refuse_plan(
                "mandatory_obligation_refs",
                format!("the plan has no check for mandatory obligation {missing:?}"),
            )),
            None => Ok(()),
        }
    }

    /// The plan as a JSON record.
    pub fn to_value(&self) -> Value {
        let checks: Vec<Value> = self
            .checks
            .iter()
            .map(|c| {
                Out::new()
                    .put("obligation_ref", c.obligation_ref.as_str())
                    .put("mandatory", c.mandatory)
                    .put("method", c.method.as_str())
                    .put("kind", c.kind)
                    .put("evidence_class", c.evidence_class)
                    .put("protected", c.protected)
                    .put("cost", c.cost)
                    .done()
            })
            .collect();
        Out::new()
            .put("contract_ref", self.contract_ref.as_str())
            .put("strategy_ref", self.strategy_ref.as_str())
            .put("checks", checks)
            .done()
    }
}

/// A candidate result to verify, named by reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    /// The candidate's reference; the subject of its observations.
    pub candidate_ref: String,
}

/// The oracle a caller supplies for one obligation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OracleDeclaration {
    /// The obligation whose check uses this oracle.
    pub obligation_ref: String,
    /// The oracle's reference.
    pub oracle_ref: String,
    /// The candidates the oracle is declared independent of.
    pub independent_of: Vec<String>,
}

/// What a [`CheckRunner`] reports for one check on one candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckOutcome {
    /// How the execution ended.
    pub execution_status: ExecutionStatus,
    /// What the check found, when it completed.
    pub verdict: Option<CheckVerdict>,
    /// Free-form record of what was seen.
    pub details: Map<String, Value>,
    /// The CX-13 execution receipt of the run, when the runner's seam issued
    /// one. This crate never creates one.
    pub execution_receipt_ref: Option<String>,
    /// Whether the seam reported that this run was hardware-isolated. `false`
    /// when it was not, when the seam does not say, and when nothing ran. A
    /// receipt alone does not say so: a seam may issue receipts and isolate
    /// nothing.
    pub execution_hardware_isolated: bool,
}

/// Executes checks on behalf of [`run`]. Supplied by the caller; the engine
/// itself performs no I/O.
pub trait CheckRunner {
    /// Whether checks run through an isolating seam that issues execution
    /// receipts. When `false`, a protected check is not executed.
    fn isolated(&self) -> bool;

    /// Run `check` on `candidate` to an outcome.
    fn run_check(
        &self,
        check: &PlannedCheck,
        candidate: &Candidate,
        cancel: &CancelToken,
    ) -> CheckOutcome;
}

fn refuse_run(field: impl Into<String>, reason: impl Into<String>) -> ForgeError {
    ForgeError::refused("verify.run", field, reason)
}

/// Run every check of `plan` on every candidate, candidates outermost, and
/// return one observation per pair.
///
/// * A protected check is executed only when the runner is isolated; else it
///   is recorded as `UNSUPPORTED` / `NOT_RUN`. A protected check whose outcome
///   carries no receipt has its verdict discarded.
/// * Once `cancel` is set, the remaining pairs are recorded as `CANCELLED` /
///   `NOT_RUN` without being executed.
/// * An observation keeps a declared class of E3-E5 only with an oracle from
///   `oracle_refs` that is declared independent of the candidate, a receipt
///   from the runner, and a hardware-isolated execution: the runner offers
///   isolation ([`CheckRunner::isolated`]) and the outcome states that this
///   run had it. Otherwise it is lowered to E2 and says so in its `limits`;
///   see [`Observation::capped`].
///
/// Refuses an empty or repeated candidate, and an oracle declaration that
/// names no check of the plan or repeats an obligation.
pub fn run(
    plan: &VerificationPlan,
    candidates: &[Candidate],
    oracle_refs: &[OracleDeclaration],
    runner: &dyn CheckRunner,
    cancel: &CancelToken,
) -> Result<Vec<Observation>> {
    if candidates.is_empty() {
        return Err(refuse_run("candidates", "no candidate to verify"));
    }
    for (n, candidate) in candidates.iter().enumerate() {
        if candidate.candidate_ref.is_empty() {
            return Err(refuse_run(
                format!("candidates[{n}].candidate_ref"),
                "empty",
            ));
        }
        if candidates[..n].contains(candidate) {
            return Err(refuse_run(
                format!("candidates[{n}].candidate_ref"),
                format!("duplicate candidate {:?}", candidate.candidate_ref),
            ));
        }
    }
    for (n, oracle) in oracle_refs.iter().enumerate() {
        if oracle.oracle_ref.is_empty() {
            return Err(refuse_run(format!("oracle_refs[{n}].oracle_ref"), "empty"));
        }
        if !plan
            .checks
            .iter()
            .any(|c| c.obligation_ref == oracle.obligation_ref)
        {
            return Err(refuse_run(
                format!("oracle_refs[{n}].obligation_ref"),
                format!("{:?} names no check of the plan", oracle.obligation_ref),
            ));
        }
        if oracle_refs[..n]
            .iter()
            .any(|earlier| earlier.obligation_ref == oracle.obligation_ref)
        {
            return Err(refuse_run(
                format!("oracle_refs[{n}].obligation_ref"),
                format!("a second oracle for {:?}", oracle.obligation_ref),
            ));
        }
    }

    let mut observations = Vec::with_capacity(candidates.len() * plan.checks.len());
    for candidate in candidates {
        for check in &plan.checks {
            let mut limits = Vec::new();
            let outcome = if cancel.is_cancelled() {
                limits.push("cancelled before the check started".to_string());
                unexecuted(ExecutionStatus::Cancelled)
            } else if check.protected && !runner.isolated() {
                limits.push(
                    "isolation unavailable: a protected check is not run outside the execution \
                     seam"
                        .to_string(),
                );
                unexecuted(ExecutionStatus::Unsupported)
            } else {
                let mut outcome = runner.run_check(check, candidate, cancel);
                let receipt = outcome.execution_receipt_ref.as_deref().unwrap_or("");
                if check.protected && receipt.is_empty() && outcome.verdict.is_some() {
                    limits.push(
                        "protected check returned without an execution receipt: verdict discarded"
                            .to_string(),
                    );
                    outcome.verdict = None;
                }
                outcome
            };
            let oracle = oracle_refs
                .iter()
                .find(|o| o.obligation_ref == check.obligation_ref);
            let mut details = Map::new();
            details.insert("contract_ref".into(), plan.contract_ref.clone().into());
            details.insert("strategy_ref".into(), plan.strategy_ref.clone().into());
            details.insert("obligation_ref".into(), check.obligation_ref.clone().into());
            details.insert("mandatory".into(), check.mandatory.into());
            details.insert("check".into(), Value::Object(outcome.details));
            observations.push(
                Observation {
                    kind: check.kind,
                    subject_ref: candidate.candidate_ref.clone(),
                    declared_class: check.evidence_class,
                    execution_status: outcome.execution_status,
                    verification_status: verification_status(
                        outcome.execution_status,
                        outcome.verdict,
                    ),
                    oracle_ref: oracle.map(|o| o.oracle_ref.clone()),
                    oracle_independent_of_candidate: oracle
                        .map(|o| o.independent_of.contains(&candidate.candidate_ref)),
                    external_execution_ref: outcome.execution_receipt_ref.filter(|r| !r.is_empty()),
                    execution_hardware_isolated: runner.isolated()
                        && outcome.execution_hardware_isolated,
                    methods: vec![check.method.clone()],
                    coverage: None,
                    assumptions: Vec::new(),
                    details,
                    limits,
                }
                .capped(),
            );
        }
    }
    Ok(observations)
}

fn unexecuted(execution_status: ExecutionStatus) -> CheckOutcome {
    CheckOutcome {
        execution_status,
        verdict: None,
        details: Map::new(),
        execution_receipt_ref: None,
        execution_hardware_isolated: false,
    }
}
