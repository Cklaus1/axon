//! The consensus reducer.
//!
//! [`reduce`] is a function of the batch as a multiset of events. It first
//! groups every event by run, so every completed result in the batch is
//! consumed, and only then looks at the cancellation and budget flags (I024).
//! Nothing in it depends on the position of an event.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;

use serde_json::{Map, Value};

use super::{verification_status, CheckVerdict};
use crate::attach::Observation;
use crate::contracts::walk::{self, Obj, Out};
use crate::contracts::{EvidenceClass, EvidenceKind, ExecutionStatus, VerificationStatus};
use crate::error::{ForgeError, Result};

const K: &str = "verify-event-batch";

/// The oracle behind a result, as its producer declares it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunOracle {
    /// The oracle's reference.
    pub oracle_ref: String,
    /// The candidates the oracle is declared independent of.
    pub independent_of: Vec<String>,
    /// The generator/method identities the oracle is declared independent of.
    /// When non-empty, conflict resolution requires independence from every
    /// method that produced a conflicting candidate, not only from answer text.
    pub independent_of_methods: Vec<String>,
}

/// One run's completed result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunResult {
    /// The run this result ends.
    pub run_id: String,
    /// The candidate the run supports (a normalized answer or a candidate
    /// reference). `None` when the run produced none.
    pub candidate: Option<String>,
    /// The declared method identity. Results sharing it count once.
    pub method: String,
    /// The seed of the run. Recorded; it never makes a result distinct.
    pub seed: u64,
    /// The role prompt of the run. Recorded; it never makes a result distinct.
    pub role: String,
    /// How the run ended.
    pub execution_status: ExecutionStatus,
    /// Whether the candidate was obtained mechanically. A fallback extraction
    /// or a prose tie-break is `false` and is never eligible.
    pub mechanical: bool,
    /// The oracle behind the result, when it is an oracle's.
    pub oracle: Option<RunOracle>,
}

impl RunResult {
    /// Whether the result may count toward agreement: the run succeeded, it
    /// names a candidate and a method, and the candidate was obtained
    /// mechanically.
    pub fn eligible(&self) -> bool {
        self.execution_status == ExecutionStatus::Success
            && self.mechanical
            && !self.method.is_empty()
            && self.candidate.as_deref().is_some_and(|c| !c.is_empty())
    }
}

/// One event of a batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// A run was started.
    Started {
        /// The run.
        run_id: String,
    },
    /// A run ended with this result.
    Completed(RunResult),
    /// Cancellation of a single named run was requested (e.g. a losing branch),
    /// without cancelling other in-flight runs such as mandatory checks.
    CancelRun {
        /// The run asked to stop.
        run_id: String,
    },
    /// Cancellation of all remaining runs was requested.
    CancelRequested,
    /// The budget for further runs is spent.
    BudgetExhausted,
}

/// The events that became available together, with the agreement threshold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventBatch {
    /// How many distinct method identities must support one candidate.
    pub quorum: NonZeroU32,
    /// The events. Their order carries no meaning.
    pub events: Vec<Event>,
}

/// How many runs of a batch are in each condition. The conditions are
/// disjoint and sum to the number of distinct runs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RunCounts {
    /// Started, not ended, and no stop was requested.
    pub pending: u64,
    /// Ended `SUCCESS` with an eligible result.
    pub eligible: u64,
    /// Ended `SUCCESS` with a result that may not count (no candidate, no
    /// method, or a non-mechanical extraction).
    pub ineligible: u64,
    /// Ended `ERROR`.
    pub failed: u64,
    /// Ended `TIMEOUT`.
    pub timed_out: u64,
    /// Ended `CANCELLED`: the stop is confirmed.
    pub cancelled: u64,
    /// Started, not ended, and a stop was requested. The stop is not
    /// confirmed, so the work stays a liability and is not counted as stopped.
    pub cancel_unconfirmed: u64,
    /// Ended `UNSUPPORTED`.
    pub unsupported: u64,
    /// Completed more than once with results that are not identical. None of
    /// them counts, and the batch cannot pass.
    pub inconsistent: u64,
}

/// The support one candidate has among eligible results.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateTally {
    /// The candidate.
    pub candidate: String,
    /// The distinct method identities supporting it, sorted. Its length is
    /// the agreement count.
    pub methods: Vec<String>,
    /// How many eligible results support it, counting repeats of a method.
    pub results: u64,
}

/// What the batch establishes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConsensusOutcome {
    /// Too little so far, and runs are still pending.
    Pending,
    /// One candidate, supported by at least `quorum` distinct methods, and no
    /// eligible result for any other candidate.
    Agreed {
        /// The candidate.
        candidate: String,
    },
    /// Eligible results disagree and no independent oracle settles it, or a
    /// run that contradicted itself leaves two or more candidates in dispute.
    Conflict {
        /// Every candidate with an eligible result and every candidate a
        /// completion of an inconsistent run named, sorted.
        candidates: Vec<String>,
    },
    /// Eligible results disagree, and every result whose oracle is declared
    /// independent of all conflicting candidates supports the same one.
    Resolved {
        /// The candidate the independent oracle results support.
        candidate: String,
        /// The oracles that settled it, sorted.
        oracle_refs: Vec<String>,
    },
    /// Nothing more is coming (no run pending, or a stop was requested) and
    /// the quorum was not reached; or a run contradicted itself, which no
    /// later event can repair, and fewer than two candidates are in dispute.
    Undecided,
}

/// The reducer's result for one batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsensusState {
    /// The agreement threshold of the batch.
    pub quorum: u32,
    /// What the batch establishes.
    pub outcome: ConsensusOutcome,
    /// The combined execution status of the runs that ended; `None` when no
    /// run ended. `SUCCESS` exactly when at least one result is eligible.
    pub execution_status: Option<ExecutionStatus>,
    /// `PASS` only for [`ConsensusOutcome::Agreed`] and
    /// [`ConsensusOutcome::Resolved`].
    pub verification_status: VerificationStatus,
    /// The runs by condition.
    pub counts: RunCounts,
    /// Support per candidate, sorted by candidate.
    pub tallies: Vec<CandidateTally>,
    /// Whether the batch holds a cancellation request.
    pub cancel_requested: bool,
    /// Whether the batch reports an exhausted budget.
    pub budget_exhausted: bool,
    /// Runs asked to stop whose stop is unconfirmed, sorted. They stay
    /// charged until a `CANCELLED` result arrives.
    pub liabilities: Vec<String>,
}

#[derive(Default)]
struct Run<'a> {
    results: Vec<&'a RunResult>,
}

/// Fold one batch into its consensus state.
///
/// Total and order-invariant. Results sharing a method identity count once
/// toward a candidate, whatever their seed or role. A stop request or a spent
/// budget never produces a pass and never removes a completed result.
///
/// A run counts with one result. Completions of one run that are identical in
/// every field are one completion; a run with two completions that differ in
/// any field (candidate, method, seed, role, status, extraction or oracle) is
/// inconsistent. Its results support nothing, and it is not dropped either:
/// the batch is then never `Agreed` or `Resolved`. Every candidate it named
/// is in dispute beside the candidates of the eligible results, so the
/// outcome is `Conflict` over them, or `Undecided` when fewer than two are.
pub fn reduce(event_batch: &EventBatch) -> ConsensusState {
    // 1. Drain: group every event by run. Flags are only recorded here.
    let mut runs: BTreeMap<&str, Run<'_>> = BTreeMap::new();
    let mut cancelled_runs: BTreeSet<&str> = BTreeSet::new();
    let mut cancel_requested = false;
    let mut budget_exhausted = false;
    for event in &event_batch.events {
        match event {
            Event::Started { run_id } => {
                runs.entry(run_id).or_default();
            }
            Event::Completed(result) => {
                let run = runs.entry(&result.run_id).or_default();
                // A repeated identical completion is one completion.
                if !run.results.contains(&result) {
                    run.results.push(result);
                }
            }
            Event::CancelRun { run_id } => {
                runs.entry(run_id).or_default();
                cancelled_runs.insert(run_id);
            }
            Event::CancelRequested => cancel_requested = true,
            Event::BudgetExhausted => budget_exhausted = true,
        }
    }

    // 2. Classify every run and tally the eligible results.
    let mut counts = RunCounts::default();
    let mut liabilities = Vec::new();
    let mut support: BTreeMap<&str, (BTreeSet<&str>, u64)> = BTreeMap::new();
    let mut eligible: Vec<&RunResult> = Vec::new();
    // The candidates named by runs that contradicted themselves.
    let mut disputed: BTreeSet<&str> = BTreeSet::new();
    for (run_id, run) in &runs {
        match run.results.as_slice() {
            [] if cancel_requested || cancelled_runs.contains(run_id) => {
                counts.cancel_unconfirmed += 1;
                liabilities.push((*run_id).to_string());
            }
            [] => counts.pending += 1,
            [result] => match result.execution_status {
                ExecutionStatus::Success if result.eligible() => {
                    counts.eligible += 1;
                    let entry = support
                        .entry(result.candidate.as_deref().unwrap_or(""))
                        .or_default();
                    entry.0.insert(&result.method);
                    entry.1 += 1;
                    eligible.push(result);
                }
                ExecutionStatus::Success => counts.ineligible += 1,
                ExecutionStatus::Error => counts.failed += 1,
                ExecutionStatus::Timeout => counts.timed_out += 1,
                ExecutionStatus::Cancelled => counts.cancelled += 1,
                ExecutionStatus::Unsupported => counts.unsupported += 1,
            },
            results => {
                counts.inconsistent += 1;
                disputed.extend(
                    results
                        .iter()
                        .filter_map(|r| r.candidate.as_deref())
                        .filter(|c| !c.is_empty()),
                );
            }
        }
    }

    // 3. Decide, from the tallies alone.
    let quorum = event_batch.quorum.get();
    let stopped = cancel_requested || budget_exhausted;
    let outcome = if counts.inconsistent > 0 {
        // No agreement and no oracle resolution beside a run that
        // contradicted itself: which of its results is the run's is unknown.
        disputed.extend(support.keys().copied());
        if disputed.len() > 1 {
            ConsensusOutcome::Conflict {
                candidates: disputed.iter().map(|c| (*c).to_string()).collect(),
            }
        } else {
            ConsensusOutcome::Undecided
        }
    } else if support.len() > 1 {
        let conflicting: Vec<&str> = support.keys().copied().collect();
        let conflicting_methods: BTreeSet<&str> = support
            .values()
            .flat_map(|(methods, _)| methods.iter().copied())
            .collect();
        let mut backed: BTreeSet<&str> = BTreeSet::new();
        let mut oracle_refs: BTreeSet<&str> = BTreeSet::new();
        for result in &eligible {
            let Some(oracle) = &result.oracle else {
                continue;
            };
            let candidates_ok = conflicting
                .iter()
                .all(|c| oracle.independent_of.iter().any(|i| i == c));
            let methods_ok = if oracle.independent_of_methods.is_empty() {
                true
            } else {
                // Every non-oracle method that produced a conflicting candidate must be
                // declared independent of this oracle.
                conflicting_methods
                    .iter()
                    .filter(|m| **m != result.method.as_str())
                    .all(|m| oracle.independent_of_methods.iter().any(|im| im == m))
            };
            let independent = !oracle.oracle_ref.is_empty() && candidates_ok && methods_ok;
            if independent {
                backed.insert(result.candidate.as_deref().unwrap_or(""));
                oracle_refs.insert(&oracle.oracle_ref);
            }
        }
        match backed.iter().next() {
            Some(candidate) if backed.len() == 1 => ConsensusOutcome::Resolved {
                candidate: (*candidate).to_string(),
                oracle_refs: oracle_refs.iter().map(|o| (*o).to_string()).collect(),
            },
            _ => ConsensusOutcome::Conflict {
                candidates: conflicting.iter().map(|c| (*c).to_string()).collect(),
            },
        }
    } else {
        match support.iter().next() {
            Some((candidate, (methods, _))) if methods.len() >= quorum as usize => {
                ConsensusOutcome::Agreed {
                    candidate: (*candidate).to_string(),
                }
            }
            _ if counts.pending > 0 && !stopped => ConsensusOutcome::Pending,
            _ => ConsensusOutcome::Undecided,
        }
    };

    // 4. Statuses. The execution status summarises the runs that ended; the
    //    verification status comes from it through the one mapping.
    let execution_status = if counts.eligible > 0 {
        Some(ExecutionStatus::Success)
    } else if counts.timed_out > 0 {
        Some(ExecutionStatus::Timeout)
    } else if counts.failed > 0 || counts.inconsistent > 0 || counts.ineligible > 0 {
        Some(ExecutionStatus::Error)
    } else if counts.cancelled > 0 {
        Some(ExecutionStatus::Cancelled)
    } else if counts.unsupported > 0 {
        Some(ExecutionStatus::Unsupported)
    } else {
        None
    };
    let verdict = match &outcome {
        ConsensusOutcome::Agreed { .. } | ConsensusOutcome::Resolved { .. } => {
            Some(CheckVerdict::Holds)
        }
        ConsensusOutcome::Conflict { .. } => Some(CheckVerdict::Undetermined),
        ConsensusOutcome::Pending | ConsensusOutcome::Undecided => None,
    };
    let verification_status = match execution_status {
        Some(execution) => verification_status(execution, verdict),
        None => VerificationStatus::NotRun,
    };

    ConsensusState {
        quorum,
        outcome,
        execution_status,
        verification_status,
        counts,
        tallies: support
            .into_iter()
            .map(|(candidate, (methods, results))| CandidateTally {
                candidate: candidate.to_string(),
                methods: methods.into_iter().map(str::to_string).collect(),
                results,
            })
            .collect(),
        cancel_requested,
        budget_exhausted,
        liabilities,
    }
}

impl ConsensusState {
    /// The candidate the batch settles on, if it does.
    pub fn accepted_candidate(&self) -> Option<&str> {
        match &self.outcome {
            ConsensusOutcome::Agreed { candidate }
            | ConsensusOutcome::Resolved { candidate, .. } => Some(candidate),
            ConsensusOutcome::Pending
            | ConsensusOutcome::Conflict { .. }
            | ConsensusOutcome::Undecided => None,
        }
    }

    /// The state as a JSON record.
    pub fn to_value(&self) -> Value {
        let outcome = match &self.outcome {
            ConsensusOutcome::Pending => Out::new().put("state", "pending"),
            ConsensusOutcome::Agreed { candidate } => Out::new()
                .put("state", "agreed")
                .put("candidate", candidate.as_str()),
            ConsensusOutcome::Conflict { candidates } => Out::new()
                .put("state", "conflict")
                .put("candidates", candidates.clone()),
            ConsensusOutcome::Resolved {
                candidate,
                oracle_refs,
            } => Out::new()
                .put("state", "resolved")
                .put("candidate", candidate.as_str())
                .put("oracle_refs", oracle_refs.clone()),
            ConsensusOutcome::Undecided => Out::new().put("state", "undecided"),
        }
        .done();
        let c = &self.counts;
        let counts = Out::new()
            .put("pending", c.pending)
            .put("eligible", c.eligible)
            .put("ineligible", c.ineligible)
            .put("failed", c.failed)
            .put("timed_out", c.timed_out)
            .put("cancelled", c.cancelled)
            .put("cancel_unconfirmed", c.cancel_unconfirmed)
            .put("unsupported", c.unsupported)
            .put("inconsistent", c.inconsistent)
            .done();
        let tallies: Vec<Value> = self
            .tallies
            .iter()
            .map(|t| {
                Out::new()
                    .put("candidate", t.candidate.as_str())
                    .put("methods", t.methods.clone())
                    .put("results", t.results)
                    .done()
            })
            .collect();
        Out::new()
            .put("quorum", u64::from(self.quorum))
            .put("outcome", outcome)
            .put(
                "execution_status",
                self.execution_status.map_or(Value::Null, Value::from),
            )
            .put("verification_status", self.verification_status)
            .put("counts", counts)
            .put("tallies", tallies)
            .put("cancel_requested", self.cancel_requested)
            .put("budget_exhausted", self.budget_exhausted)
            .put("liabilities", self.liabilities.clone())
            .done()
    }

    /// The observation this state amounts to for `subject_ref`: kind
    /// `consensus`, declared class E2 (agreement between executions), the
    /// state itself as the record.
    ///
    /// Refuses when no run of the batch ended: there is nothing observed.
    pub fn observation(&self, subject_ref: &str) -> Result<Observation> {
        let Some(execution_status) = self.execution_status else {
            return Err(ForgeError::refused(
                "verify.observation",
                "event_batch",
                "no run of the batch has ended; nothing was observed",
            ));
        };
        let mut methods: BTreeSet<&str> = BTreeSet::new();
        for tally in &self.tallies {
            methods.extend(tally.methods.iter().map(String::as_str));
        }
        let mut limits = Vec::new();
        if self.cancel_requested {
            limits.push("cancellation was requested".to_string());
        }
        if self.budget_exhausted {
            limits.push("the budget was exhausted".to_string());
        }
        if !self.liabilities.is_empty() {
            limits.push(format!(
                "{} run(s) asked to stop without a confirmed stop",
                self.liabilities.len()
            ));
        }
        let details = match self.to_value() {
            Value::Object(map) => map,
            _ => Map::new(),
        };
        Ok(Observation {
            kind: EvidenceKind::Consensus,
            subject_ref: subject_ref.to_string(),
            declared_class: EvidenceClass::E2,
            execution_status,
            verification_status: self.verification_status,
            oracle_ref: None,
            oracle_independent_of_candidate: None,
            external_execution_ref: None,
            execution_hardware_isolated: false,
            methods: methods.into_iter().map(str::to_string).collect(),
            coverage: None,
            assumptions: Vec::new(),
            details,
            limits,
        })
    }
}

impl EventBatch {
    /// Read a batch from its JSON form:
    ///
    /// ```json
    /// {"quorum": 2, "events": [
    ///   {"type": "started", "run_id": "r1"},
    ///   {"type": "completed", "run_id": "r1", "candidate": "42", "method": "m",
    ///    "seed": 0, "role": "", "execution_status": "SUCCESS", "mechanical": true,
    ///    "oracle": {"oracle_ref": "o", "independent_of": ["42"]}},
    ///   {"type": "cancel_requested"}, {"type": "budget_exhausted"}]}
    /// ```
    ///
    /// `candidate` may be `null`; `oracle` is optional. Objects are closed.
    pub fn from_value(value: &Value) -> Result<EventBatch> {
        let mut o = Obj::new(K, "$", value)?;
        let quorum = o.uint("quorum", 1)?;
        let quorum = u32::try_from(quorum)
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or_else(|| o.refuse("quorum", format!("{quorum} is out of range")))?;
        let mut events = Vec::new();
        for (path, item) in o.array("events", 0)? {
            let mut e = Obj::new(K, path, item)?;
            let kind = e.string("type", 0)?;
            let event = match kind.as_str() {
                "started" => Event::Started {
                    run_id: e.string("run_id", 1)?,
                },
                "completed" => {
                    let candidate = match e.req("candidate")? {
                        Value::Null => None,
                        other => Some(walk::string(K, &e.at("candidate"), other, 0)?),
                    };
                    let oracle = match e.opt("oracle") {
                        None => None,
                        Some(v) => {
                            let mut r = Obj::new(K, e.at("oracle"), v)?;
                            let out = RunOracle {
                                oracle_ref: r.string("oracle_ref", 1)?,
                                independent_of: r
                                    .strings("independent_of", walk::ArrayRule::ANY)?,
                                independent_of_methods: r
                                    .strings_opt("independent_of_methods", walk::ArrayRule::ANY)?
                                    .unwrap_or_default(),
                            };
                            r.finish()?;
                            Some(out)
                        }
                    };
                    Event::Completed(RunResult {
                        run_id: e.string("run_id", 1)?,
                        candidate,
                        method: e.string("method", 0)?,
                        seed: e.uint("seed", 0)?,
                        role: e.string("role", 0)?,
                        execution_status: e.enumeration("execution_status")?,
                        mechanical: e.boolean("mechanical")?,
                        oracle,
                    })
                }
                "cancel_run" => Event::CancelRun {
                    run_id: e.string("run_id", 1)?,
                },
                "cancel_requested" => Event::CancelRequested,
                "budget_exhausted" => Event::BudgetExhausted,
                other => {
                    return Err(e.refuse(
                        "type",
                        format!(
                            "{other:?} is not one of started, completed, cancel_run, \
                             cancel_requested, budget_exhausted"
                        ),
                    ))
                }
            };
            e.finish()?;
            events.push(event);
        }
        o.finish()?;
        Ok(EventBatch { quorum, events })
    }

    /// Read a batch from strict JSON text.
    pub fn parse(json: &str) -> Result<EventBatch> {
        EventBatch::from_value(&axon_canonical::parse_value(json)?)
    }
}
