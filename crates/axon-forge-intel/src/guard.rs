//! Guard (FI-7): classification of caller-supplied reproducers on a base and a candidate directory.
//!
//! Guard validates a software change with reproducers and reports what it
//! saw. The caller supplies the reproducers and two prepared directories, one
//! holding the base state and one the candidate state. Guard runs each
//! reproducer `k` times per side through the [`ProcRunner`] it is given and
//! classifies the pair of side states with one fixed table ([`classify`]).
//!
//! What Guard does not do, by construction: it prepares no snapshot, generates
//! no reproducer, computes no semantic diff and checks no reproducer's
//! relevance (spec row FI-98); it never applies a patch and never merges
//! (this module opens, creates and writes no file; its only effect is the
//! reproducer processes). A repair is the workflow owner's to apply.
//!
//! A timeout is never a pass: a side with any timed-out run is `timeout`, and
//! every pairing with it is inconclusive.

use std::path::PathBuf;
use std::time::Duration;

use serde_json::{json, Map, Value};

use crate::attach::Observation;
use crate::contracts::walk::{string, ArrayRule, Obj};
use crate::contracts::{EvidenceKind, ExecutionStatus, VerificationStatus};
use crate::error::{ForgeError, Result};
use crate::proc::{survivors_limitation, CancelToken, ProcEnd, ProcRequest, ProcRunner};

const OP: &str = "guard.check";

/// How many times a reproducer runs per side unless the caller says otherwise.
pub const DEFAULT_REPEATS: u32 = 3;

/// The default wall-clock limit of one reproducer run.
pub const DEFAULT_RUN_DEADLINE: Duration = Duration::from_secs(60);

/// The sides a reproducer exists on. A reproducer that does not exist on a
/// side is not run there, and that side is `missing`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReproducerScope {
    /// Runs on both sides.
    Both,
    /// Exists only in the base state.
    BaseOnly,
    /// Exists only in the candidate state.
    CandidateOnly,
}

/// One caller-supplied reproducer: a command that exits 0 when the behaviour
/// it pins is present. The same command runs in the base directory and in the
/// candidate directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reproducer {
    /// Its identity within the request, non-empty and unique.
    pub id: String,
    /// The executable, as a path the caller supplied.
    pub program: PathBuf,
    /// Its arguments.
    pub args: Vec<String>,
    /// Variables removed from the inherited environment.
    pub env_remove: Vec<String>,
    /// Variables set for the run.
    pub env_set: Vec<(String, String)>,
    /// The requirement identifiers this reproducer pins.
    pub requirement_ids: Vec<String>,
    /// The sides it exists on.
    pub scope: ReproducerScope,
}

impl Reproducer {
    /// A reproducer running `program args` on both sides.
    pub fn new<S: Into<String>>(
        id: impl Into<String>,
        program: impl Into<PathBuf>,
        args: impl IntoIterator<Item = S>,
    ) -> Self {
        Reproducer {
            id: id.into(),
            program: program.into(),
            args: args.into_iter().map(Into::into).collect(),
            env_remove: Vec::new(),
            env_set: Vec::new(),
            requirement_ids: Vec::new(),
            scope: ReproducerScope::Both,
        }
    }
}

/// What the caller asks Guard to check, and with what.
#[derive(Debug, Clone)]
pub struct GuardRequirements {
    /// The requirement identifiers the change is checked against.
    pub requirement_ids: Vec<String>,
    /// The reproducers, at least one.
    pub reproducers: Vec<Reproducer>,
    /// The prepared directory holding the base state.
    pub base_dir: PathBuf,
    /// The prepared directory holding the candidate state.
    pub candidate_dir: PathBuf,
    /// Runs per reproducer per side (`k`), at least 1.
    pub repeats: u32,
    /// Wall-clock limit of one run.
    pub run_deadline: Duration,
    /// Cap on each captured stream of one run.
    pub max_output_bytes: usize,
    /// A cancellation request; reproducers not yet run become `missing`.
    pub cancel: Option<CancelToken>,
}

impl GuardRequirements {
    /// Requirements with the default `k` ([`DEFAULT_REPEATS`]), the default
    /// run deadline and output cap, no requirement identifiers and no
    /// cancellation.
    pub fn new(
        base_dir: impl Into<PathBuf>,
        candidate_dir: impl Into<PathBuf>,
        reproducers: Vec<Reproducer>,
    ) -> Self {
        GuardRequirements {
            requirement_ids: Vec::new(),
            reproducers,
            base_dir: base_dir.into(),
            candidate_dir: candidate_dir.into(),
            repeats: DEFAULT_REPEATS,
            run_deadline: DEFAULT_RUN_DEADLINE,
            max_output_bytes: ProcRequest::DEFAULT_MAX_OUTPUT_BYTES,
            cancel: None,
        }
    }
}

/// One `guard check` call as a JSON document: the three references the caller
/// names and the requirements. The JSON input of `forge-intel guard check`.
#[derive(Debug, Clone)]
pub struct GuardRequest {
    /// The repository snapshot the caller prepared the directories from.
    pub repo_snapshot_ref: String,
    /// The base revision.
    pub base_rev: String,
    /// The change under check.
    pub diff_ref: String,
    /// The reproducers and the two prepared directories.
    pub requirements: GuardRequirements,
}

impl GuardRequest {
    /// Reads the JSON form, a closed object: `repo_snapshot_ref`, `base_rev`,
    /// `diff_ref`, `base_dir`, `candidate_dir` and `reproducers`, and
    /// optionally `requirement_ids`, `repeats`, `run_deadline_ms` and
    /// `max_output_bytes`. A reproducer is a closed object: `id` and
    /// `program`, and optionally `args`, `env_remove`, `env_set` (an object
    /// of strings), `requirement_ids` and `scope` (`both`, `base_only` or
    /// `candidate_only`).
    ///
    /// Only the shape is read here, as a schema-layer error of kind
    /// `guard-request`; [`check`] applies the rules and names the field.
    pub fn from_value(value: &Value) -> Result<GuardRequest> {
        const K: &str = "guard-request";
        let mut o = Obj::new(K, "$", value)?;
        let repo_snapshot_ref = o.string("repo_snapshot_ref", 0)?;
        let base_rev = o.string("base_rev", 0)?;
        let diff_ref = o.string("diff_ref", 0)?;
        let mut requirements = GuardRequirements::new(
            o.string("base_dir", 1)?,
            o.string("candidate_dir", 1)?,
            Vec::new(),
        );
        if let Some(ids) = o.strings_opt("requirement_ids", ArrayRule::ANY)? {
            requirements.requirement_ids = ids;
        }
        if let Some(repeats) = o.uint_opt("repeats", 0)? {
            requirements.repeats = u32::try_from(repeats)
                .map_err(|_| o.refuse("repeats", format!("{repeats} is past 2^32 - 1")))?;
        }
        if let Some(ms) = o.uint_opt("run_deadline_ms", 1)? {
            requirements.run_deadline = Duration::from_millis(ms);
        }
        if let Some(bytes) = o.uint_opt("max_output_bytes", 0)? {
            requirements.max_output_bytes = usize::try_from(bytes).map_err(|_| {
                o.refuse(
                    "max_output_bytes",
                    format!("{bytes} is past this host's address space"),
                )
            })?;
        }
        for (path, item) in o.array("reproducers", 0)? {
            let mut r = Obj::new(K, path, item)?;
            let mut reproducer = Reproducer::new(
                r.string("id", 0)?,
                r.string("program", 1)?,
                r.strings_opt("args", ArrayRule::ANY)?.unwrap_or_default(),
            );
            reproducer.env_remove = r
                .strings_opt("env_remove", ArrayRule::ANY)?
                .unwrap_or_default();
            if r.has("env_set") {
                let variables = r.object("env_set")?;
                for (name, v) in variables.map() {
                    let value = string(K, &variables.at(name), v, 0)?;
                    reproducer.env_set.push((name.clone(), value));
                }
            }
            reproducer.requirement_ids = r
                .strings_opt("requirement_ids", ArrayRule::ANY)?
                .unwrap_or_default();
            reproducer.scope = match r.string_opt("scope", 0)?.as_deref() {
                None | Some("both") => ReproducerScope::Both,
                Some("base_only") => ReproducerScope::BaseOnly,
                Some("candidate_only") => ReproducerScope::CandidateOnly,
                Some(other) => {
                    return Err(r.refuse(
                        "scope",
                        format!("{other:?} is not one of both, base_only, candidate_only"),
                    ))
                }
            };
            r.finish()?;
            requirements.reproducers.push(reproducer);
        }
        o.finish()?;
        Ok(GuardRequest {
            repo_snapshot_ref,
            base_rev,
            diff_ref,
            requirements,
        })
    }

    /// A request from text: strict parse, then [`GuardRequest::from_value`].
    pub fn parse(json: &str) -> Result<GuardRequest> {
        GuardRequest::from_value(&axon_canonical::parse_value(json)?)
    }

    /// [`check`] over this request.
    pub fn check(&self, runner: &dyn ProcRunner) -> Result<GuardReport> {
        check(
            runner,
            &self.repo_snapshot_ref,
            &self.base_rev,
            &self.diff_ref,
            &self.requirements,
        )
    }
}

/// What `k` runs of one reproducer on one side showed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SideState {
    /// Every run passed.
    Pass,
    /// Every run failed.
    Fail,
    /// Some runs passed and some failed.
    Flaky,
    /// A run timed out.
    Timeout,
    /// The reproducer was not run to an end on this side.
    Missing,
}

impl SideState {
    /// Every state, in table order.
    pub const ALL: [SideState; 5] = [
        SideState::Pass,
        SideState::Fail,
        SideState::Flaky,
        SideState::Timeout,
        SideState::Missing,
    ];

    /// The name used in reports.
    pub fn as_str(self) -> &'static str {
        match self {
            SideState::Pass => "pass",
            SideState::Fail => "fail",
            SideState::Flaky => "flaky",
            SideState::Timeout => "timeout",
            SideState::Missing => "missing",
        }
    }
}

/// The classification of one reproducer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Classification {
    /// Passes on both sides: no failure reproduced.
    NoRegression,
    /// Passes on base and fails on the candidate, stably.
    DemonstratedRegression,
    /// Fails on base and passes on the candidate, stably.
    FixedByCandidate,
    /// Fails on both sides: not caused by the candidate.
    PreExistingOrEnvironmental,
    /// Anything involving a flaky, timed-out or missing side.
    Inconclusive,
}

impl Classification {
    /// The name used in reports.
    pub fn as_str(self) -> &'static str {
        match self {
            Classification::NoRegression => "no_regression",
            Classification::DemonstratedRegression => "demonstrated_regression",
            Classification::FixedByCandidate => "fixed_by_candidate",
            Classification::PreExistingOrEnvironmental => "pre_existing_or_environmental",
            Classification::Inconclusive => "inconclusive",
        }
    }
}

/// The classification table (I026). Total over both states; only the four
/// pairings of stable states are conclusive.
pub fn classify(base: SideState, candidate: SideState) -> Classification {
    use SideState::{Fail, Flaky, Missing, Pass, Timeout};
    match (base, candidate) {
        (Pass, Pass) => Classification::NoRegression,
        (Pass, Fail) => Classification::DemonstratedRegression,
        (Fail, Pass) => Classification::FixedByCandidate,
        (Fail, Fail) => Classification::PreExistingOrEnvironmental,
        (Pass | Fail, Flaky | Timeout | Missing) => Classification::Inconclusive,
        (Flaky | Timeout | Missing, _) => Classification::Inconclusive,
    }
}

/// Why a side was not run to an end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NotRun {
    /// The reproducer does not exist on this side ([`ReproducerScope`]).
    OutOfScope,
    /// The reproducer could not be started.
    SpawnFailed(String),
    /// Cancellation was requested before or during the run.
    Cancelled,
}

/// One run of a reproducer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunRecord {
    /// How the run ended.
    pub end: ProcEnd,
    /// Its wall time.
    pub elapsed: Duration,
    /// Whether its output was cut at the cap.
    pub output_truncated: bool,
    /// Its process group, when it was started.
    pub process_group: Option<u32>,
    /// Processes it started that the runner could not confirm ended
    /// ([`crate::proc::ProcOutcome::survivors`]). Each is named in the
    /// report's `limits`.
    pub survivors: Vec<u32>,
}

/// One reproducer on one side.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SideResult {
    /// The state the runs add up to.
    pub state: SideState,
    /// The runs made, in order. Fewer than `k` when a timeout or a run that
    /// could not happen settled the state early.
    pub runs: Vec<RunRecord>,
    /// Why the side is `missing`, when it is.
    pub not_run: Option<NotRun>,
}

/// One reproducer on both sides.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReproducerResult {
    /// The reproducer.
    pub reproducer_id: String,
    /// The requirement identifiers it pins.
    pub requirement_ids: Vec<String>,
    /// What the base directory showed.
    pub base: SideResult,
    /// What the candidate directory showed.
    pub candidate: SideResult,
    /// [`classify`] of the two states.
    pub classification: Classification,
}

/// A risk Guard could not settle: an inconclusive reproducer. Reported apart
/// from the demonstrated regressions; it is not a defect finding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuspectedRisk {
    /// The reproducer.
    pub reproducer_id: String,
    /// Why it is inconclusive.
    pub reason: String,
}

/// The overall status of a report. Not a decision: the workflow owner decides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GuardStatus {
    /// At least one reproducer demonstrated a regression.
    RegressionDemonstrated,
    /// No regression was demonstrated and at least one reproducer is
    /// inconclusive.
    Inconclusive,
    /// Every reproducer is conclusive and none demonstrated a regression.
    NoRegressionReproduced,
}

impl GuardStatus {
    /// The name used in reports.
    pub fn as_str(self) -> &'static str {
        match self {
            GuardStatus::RegressionDemonstrated => "regression_demonstrated",
            GuardStatus::Inconclusive => "inconclusive",
            GuardStatus::NoRegressionReproduced => "no_regression_reproduced",
        }
    }
}

/// What Guard saw. It carries no patch and no decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardReport {
    /// The repository snapshot the caller named; carried, not resolved.
    pub repo_snapshot_ref: String,
    /// The base revision the caller named; carried.
    pub base_rev: String,
    /// The diff the caller named; carried, never applied.
    pub diff_ref: String,
    /// The requirement identifiers of the request.
    pub requirement_ids: Vec<String>,
    /// Runs per reproducer per side.
    pub repeats: u32,
    /// One result per reproducer, in request order.
    pub results: Vec<ReproducerResult>,
    /// The reproducers that demonstrated a regression: the confirmed list.
    pub demonstrated_regressions: Vec<String>,
    /// The inconclusive reproducers: the suspected list. Disjoint from
    /// `demonstrated_regressions`.
    pub suspected_risks: Vec<SuspectedRisk>,
    /// The overall status.
    pub status: GuardStatus,
    /// What this report does not show: the limits of every report of this
    /// build, then one entry per run that left a process the runner could not
    /// confirm ended.
    pub limits: Vec<String>,
}

/// The limits every report of this build carries.
const REPORT_LIMITS: [&str; 2] = [
    "relevance of a failing reproducer to the specification was not independently confirmed (FI-98)",
    "reproducers ran as plain child processes: no CX-13 isolation and no execution receipt",
];

fn state_of(passes: usize, fails: usize) -> SideState {
    match (passes, fails) {
        (_, 0) => SideState::Pass,
        (0, _) => SideState::Fail,
        _ => SideState::Flaky,
    }
}

fn missing(runs: Vec<RunRecord>, why: NotRun) -> SideResult {
    SideResult {
        state: SideState::Missing,
        runs,
        not_run: Some(why),
    }
}

fn run_side(
    runner: &dyn ProcRunner,
    reproducer: &Reproducer,
    dir: &std::path::Path,
    in_scope: bool,
    requirements: &GuardRequirements,
) -> SideResult {
    if !in_scope {
        return missing(Vec::new(), NotRun::OutOfScope);
    }
    let request = ProcRequest {
        program: reproducer.program.clone(),
        args: reproducer.args.clone(),
        cwd: Some(dir.to_path_buf()),
        env_remove: reproducer.env_remove.clone(),
        env_set: reproducer.env_set.clone(),
        stdin: None,
        deadline: requirements.run_deadline,
        cancel: requirements.cancel.clone(),
        max_output_bytes: requirements.max_output_bytes,
    };
    let cancelled = || {
        requirements
            .cancel
            .as_ref()
            .is_some_and(CancelToken::is_cancelled)
    };
    let mut runs = Vec::with_capacity(requirements.repeats as usize);
    let (mut passes, mut fails) = (0, 0);
    for _ in 0..requirements.repeats {
        if cancelled() {
            return missing(runs, NotRun::Cancelled);
        }
        let outcome = runner.run(&request);
        runs.push(RunRecord {
            end: outcome.end.clone(),
            elapsed: outcome.elapsed,
            output_truncated: outcome.output_truncated,
            process_group: outcome.process_group,
            survivors: outcome.survivors,
        });
        // One total match: every way a run can end is placed here, and only
        // an exit with code 0 counts as a pass.
        match outcome.end {
            ProcEnd::Exited(0) => passes += 1,
            ProcEnd::Exited(_) | ProcEnd::Signaled(_) => fails += 1,
            ProcEnd::TimedOut => {
                return SideResult {
                    state: SideState::Timeout,
                    runs,
                    not_run: None,
                }
            }
            ProcEnd::Cancelled => return missing(runs, NotRun::Cancelled),
            ProcEnd::SpawnFailed(why) => return missing(runs, NotRun::SpawnFailed(why)),
        }
    }
    SideResult {
        state: state_of(passes, fails),
        runs,
        not_run: None,
    }
}

fn refuse(field: &str, reason: impl Into<String>) -> ForgeError {
    ForgeError::refused(OP, field, reason)
}

fn validate(
    repo_snapshot_ref: &str,
    base_rev: &str,
    diff_ref: &str,
    requirements: &GuardRequirements,
) -> Result<()> {
    for (field, value) in [
        ("repo_snapshot_ref", repo_snapshot_ref),
        ("base_rev", base_rev),
        ("diff_ref", diff_ref),
    ] {
        if value.is_empty() {
            return Err(refuse(field, "empty"));
        }
    }
    if requirements.repeats == 0 {
        return Err(refuse(
            "requirements.repeats",
            "a reproducer runs at least once per side",
        ));
    }
    if requirements.reproducers.is_empty() {
        return Err(refuse(
            "requirements.reproducers",
            "no reproducer was supplied; Guard generates none (FI-98)",
        ));
    }
    if requirements.base_dir == requirements.candidate_dir {
        return Err(refuse(
            "requirements.candidate_dir",
            "the same directory as base_dir: two prepared states are required",
        ));
    }
    for (n, reproducer) in requirements.reproducers.iter().enumerate() {
        if reproducer.id.is_empty() {
            return Err(refuse(
                &format!("requirements.reproducers[{n}].id"),
                "empty",
            ));
        }
        if requirements.reproducers[..n]
            .iter()
            .any(|earlier| earlier.id == reproducer.id)
        {
            return Err(refuse(
                &format!("requirements.reproducers[{n}].id"),
                format!("duplicate reproducer id {:?}", reproducer.id),
            ));
        }
    }
    Ok(())
}

fn risk_reason(result: &ReproducerResult) -> String {
    let side = |name: &str, side: &SideResult| match &side.not_run {
        Some(NotRun::OutOfScope) => format!("{name} missing (reproducer absent on this side)"),
        Some(NotRun::SpawnFailed(why)) => format!("{name} missing ({why})"),
        Some(NotRun::Cancelled) => format!("{name} missing (cancelled)"),
        None => format!("{name} {}", side.state.as_str()),
    };
    format!(
        "{}, {}",
        side("base", &result.base),
        side("candidate", &result.candidate)
    )
}

/// Run every reproducer `k` times on each prepared directory and classify
/// (API `forge.intel.guard.check`).
///
/// `repo_snapshot_ref`, `base_rev` and `diff_ref` identify what the caller
/// prepared; they are carried into the report and never resolved or applied.
/// Each side stops early at the first timed-out run (the side is `timeout`)
/// and at the first run that could not happen (the side is `missing`).
///
/// Refuses, naming the field: an empty reference, `repeats` of 0, no
/// reproducer, an empty or duplicate reproducer id, and one directory given
/// for both sides. A reproducer that fails, hangs or cannot start is a
/// result, not a refusal.
pub fn check(
    runner: &dyn ProcRunner,
    repo_snapshot_ref: &str,
    base_rev: &str,
    diff_ref: &str,
    requirements: &GuardRequirements,
) -> Result<GuardReport> {
    validate(repo_snapshot_ref, base_rev, diff_ref, requirements)?;
    let mut limits: Vec<String> = REPORT_LIMITS.iter().map(|l| l.to_string()).collect();
    let mut results = Vec::with_capacity(requirements.reproducers.len());
    for reproducer in &requirements.reproducers {
        let base = run_side(
            runner,
            reproducer,
            &requirements.base_dir,
            reproducer.scope != ReproducerScope::CandidateOnly,
            requirements,
        );
        let candidate = run_side(
            runner,
            reproducer,
            &requirements.candidate_dir,
            reproducer.scope != ReproducerScope::BaseOnly,
            requirements,
        );
        for (side, result) in [("base", &base), ("candidate", &candidate)] {
            for run in &result.runs {
                limits
                    .extend(survivors_limitation(&run.survivors).map(|l| {
                        format!("reproducer {:?} on the {side} side: {l}", reproducer.id)
                    }));
            }
        }
        let classification = classify(base.state, candidate.state);
        results.push(ReproducerResult {
            reproducer_id: reproducer.id.clone(),
            requirement_ids: reproducer.requirement_ids.clone(),
            base,
            candidate,
            classification,
        });
    }
    let demonstrated_regressions: Vec<String> = results
        .iter()
        .filter(|r| r.classification == Classification::DemonstratedRegression)
        .map(|r| r.reproducer_id.clone())
        .collect();
    let suspected_risks: Vec<SuspectedRisk> = results
        .iter()
        .filter(|r| r.classification == Classification::Inconclusive)
        .map(|r| SuspectedRisk {
            reproducer_id: r.reproducer_id.clone(),
            reason: risk_reason(r),
        })
        .collect();
    let status = if !demonstrated_regressions.is_empty() {
        GuardStatus::RegressionDemonstrated
    } else if !suspected_risks.is_empty() {
        GuardStatus::Inconclusive
    } else {
        GuardStatus::NoRegressionReproduced
    };
    Ok(GuardReport {
        repo_snapshot_ref: repo_snapshot_ref.to_string(),
        base_rev: base_rev.to_string(),
        diff_ref: diff_ref.to_string(),
        requirement_ids: requirements.requirement_ids.clone(),
        repeats: requirements.repeats,
        results,
        demonstrated_regressions,
        suspected_risks,
        status,
        limits,
    })
}

fn end_value(end: &ProcEnd) -> Value {
    match end {
        ProcEnd::Exited(code) => json!({"end": "exited", "code": code}),
        ProcEnd::Signaled(signal) => json!({"end": "signaled", "signal": signal}),
        ProcEnd::TimedOut => json!({"end": "timed_out"}),
        ProcEnd::Cancelled => json!({"end": "cancelled"}),
        ProcEnd::SpawnFailed(why) => json!({"end": "spawn_failed", "reason": why}),
    }
}

fn millis(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

fn side_value(side: &SideResult) -> Value {
    let runs: Vec<Value> = side
        .runs
        .iter()
        .map(|run| {
            let mut v = end_value(&run.end);
            v["elapsed_ms"] = json!(millis(run.elapsed));
            v["output_truncated"] = json!(run.output_truncated);
            v["survivors"] = json!(run.survivors);
            v
        })
        .collect();
    let not_run = match &side.not_run {
        None => Value::Null,
        Some(NotRun::OutOfScope) => json!("out_of_scope"),
        Some(NotRun::SpawnFailed(_)) => json!("spawn_failed"),
        Some(NotRun::Cancelled) => json!("cancelled"),
    };
    json!({"state": side.state.as_str(), "runs": runs, "not_run": not_run})
}

/// The execution status an observation of `result` reports: the most severe
/// thing that happened to a run on either side.
fn execution_status(result: &ReproducerResult) -> ExecutionStatus {
    let sides = [&result.base, &result.candidate];
    let not_run = |pred: fn(&NotRun) -> bool| {
        sides
            .iter()
            .any(|side| side.not_run.as_ref().is_some_and(pred))
    };
    if sides.iter().any(|side| side.state == SideState::Timeout) {
        ExecutionStatus::Timeout
    } else if not_run(|n| matches!(n, NotRun::Cancelled)) {
        ExecutionStatus::Cancelled
    } else if not_run(|n| matches!(n, NotRun::SpawnFailed(_))) {
        ExecutionStatus::Error
    } else if not_run(|n| matches!(n, NotRun::OutOfScope)) {
        ExecutionStatus::Unsupported
    } else {
        ExecutionStatus::Success
    }
}

/// The verification status an observation of `result` reports. One total
/// match; a `PASS` is reached only from two stable sides.
fn verification_status(result: &ReproducerResult) -> VerificationStatus {
    match result.classification {
        Classification::NoRegression | Classification::FixedByCandidate => VerificationStatus::Pass,
        Classification::DemonstratedRegression => VerificationStatus::Fail,
        // A failure the candidate did not cause proves nothing about it.
        Classification::PreExistingOrEnvironmental => VerificationStatus::Inconclusive,
        Classification::Inconclusive => {
            let unrun = [&result.base, &result.candidate]
                .iter()
                .any(|side| side.state == SideState::Missing);
            if unrun {
                VerificationStatus::NotRun
            } else {
                VerificationStatus::Inconclusive
            }
        }
    }
}

impl GuardReport {
    /// The result for one reproducer.
    pub fn result(&self, reproducer_id: &str) -> Option<&ReproducerResult> {
        self.results
            .iter()
            .find(|r| r.reproducer_id == reproducer_id)
    }

    /// The report as a JSON value, for the CLI. Durations are whole
    /// milliseconds.
    pub fn to_value(&self) -> Value {
        let results: Vec<Value> = self
            .results
            .iter()
            .map(|r| {
                json!({
                    "reproducer_id": r.reproducer_id,
                    "requirement_ids": r.requirement_ids,
                    "base": side_value(&r.base),
                    "candidate": side_value(&r.candidate),
                    "classification": r.classification.as_str(),
                })
            })
            .collect();
        let risks: Vec<Value> = self
            .suspected_risks
            .iter()
            .map(|r| json!({"reproducer_id": r.reproducer_id, "reason": r.reason}))
            .collect();
        json!({
            "repo_snapshot_ref": self.repo_snapshot_ref,
            "base_rev": self.base_rev,
            "diff_ref": self.diff_ref,
            "requirement_ids": self.requirement_ids,
            "repeats": self.repeats,
            "results": results,
            "demonstrated_regressions": self.demonstrated_regressions,
            "suspected_risks": risks,
            "status": self.status.as_str(),
            "limits": self.limits,
        })
    }

    /// One observation of kind `guard_regression` per reproducer, about
    /// `subject_ref` (the candidate). Class E2: agreement between `k`
    /// executions run by this crate's own child processes, which carry no
    /// receipt. A payload is built from one only by
    /// [`crate::attach::evidence_payload`], with an evidence reference the
    /// caller supplies.
    pub fn observations(&self, subject_ref: &str) -> Vec<Observation> {
        self.results
            .iter()
            .map(|result| {
                let mut details = Map::new();
                for (key, value) in [
                    ("reproducer_id", json!(result.reproducer_id)),
                    ("classification", json!(result.classification.as_str())),
                    ("base", json!(result.base.state.as_str())),
                    ("candidate", json!(result.candidate.state.as_str())),
                    ("base_runs", json!(result.base.runs.len())),
                    ("candidate_runs", json!(result.candidate.runs.len())),
                    ("repeats", json!(self.repeats)),
                    ("requirement_ids", json!(result.requirement_ids)),
                    ("repo_snapshot_ref", json!(self.repo_snapshot_ref)),
                    ("base_rev", json!(self.base_rev)),
                    ("diff_ref", json!(self.diff_ref)),
                ] {
                    details.insert(key.to_string(), value);
                }
                let mut observation = Observation::new(
                    EvidenceKind::GuardRegression,
                    subject_ref,
                    execution_status(result),
                    verification_status(result),
                );
                observation.methods = vec![format!("reproducer:{}", result.reproducer_id)];
                observation.coverage = Some(format!(
                    "{} run(s) per side of one caller-supplied reproducer",
                    self.repeats
                ));
                observation.details = details;
                observation.limits = self.limits.clone();
                observation
            })
            .collect()
    }
}

/// Optional Forge Semantic (v0.3) diff summary passed into [`check_pipeline`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemanticDiffSummary {
    /// Content reference of the semantic diff artifact.
    pub diff_ref: String,
    /// Symbols modified or invalidated by the candidate change.
    pub changed_symbols: Vec<String>,
    /// Named invariants or contract properties potentially affected.
    pub invariant_deltas: Vec<String>,
    /// Risk tier reported by semantic analysis (e.g. `low`, `medium`, `high`).
    pub risk_tier: String,
}

impl SemanticDiffSummary {
    /// Serialize to canonical JSON.
    pub fn to_value(&self) -> Value {
        json!({
            "diff_ref": self.diff_ref,
            "changed_symbols": self.changed_symbols,
            "invariant_deltas": self.invariant_deltas,
            "risk_tier": self.risk_tier,
        })
    }
}

/// Outcome of checking whether a synthesized reproducer is relevant to the change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RelevanceDecision {
    /// Reproducer targets the declared requirements or changed symbols.
    Relevant,
    /// Reproducer is demonstrably unrelated to the change and may be quarantined.
    Irrelevant { reason: String },
    /// Relevance cannot be proven; fail closed by keeping the reproducer active.
    Uncertain { reason: String },
}

/// Pluggable reproducer generator hook for [`check_pipeline`].
pub trait ReproducerSynthesizer {
    /// Synthesize candidate reproducers for `diff_ref` against `requirement_ids`.
    fn synthesize(
        &self,
        base_rev: &str,
        diff_ref: &str,
        requirement_ids: &[String],
        semantic_diff: Option<&SemanticDiffSummary>,
    ) -> Vec<Reproducer>;
}

/// Pluggable relevance filter hook for synthesized reproducers in [`check_pipeline`].
///
/// Caller-pinned reproducers in `requirements.reproducers` are NEVER passed to
/// this filter and can never be dropped.
pub trait RelevanceVerifier {
    /// Judge whether a synthesized reproducer is relevant to the change.
    fn check_relevance(
        &self,
        reproducer: &Reproducer,
        requirement_ids: &[String],
        semantic_diff: Option<&SemanticDiffSummary>,
    ) -> RelevanceDecision;
}

/// A synthesized reproducer excluded by a [`RelevanceVerifier`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilteredReproducer {
    pub reproducer_id: String,
    pub reason: String,
}

/// Result of running the full Guard pipeline ([`check_pipeline`]).
#[derive(Debug, Clone)]
pub struct GuardPipelineReport {
    /// Underlying [`GuardReport`] produced by [`check`].
    pub report: GuardReport,
    /// Optional Forge Semantic (v0.3) diff summary attached to this check.
    pub semantic_diff: Option<SemanticDiffSummary>,
    /// IDs of reproducers added by the [`ReproducerSynthesizer`] and run.
    pub synthesized_ids: Vec<String>,
    /// Synthesized reproducers quarantined as irrelevant.
    pub filtered_reproducers: Vec<FilteredReproducer>,
}

impl GuardPipelineReport {
    /// Serialize the pipeline report to canonical JSON.
    pub fn to_value(&self) -> Value {
        let filtered: Vec<Value> = self
            .filtered_reproducers
            .iter()
            .map(|f| json!({"reproducer_id": f.reproducer_id, "reason": f.reason}))
            .collect();
        json!({
            "report": self.report.to_value(),
            "semantic_diff": self.semantic_diff.as_ref().map(SemanticDiffSummary::to_value),
            "synthesized_ids": self.synthesized_ids,
            "filtered_reproducers": filtered,
        })
    }
}

/// Run the full Guard workflow: merge caller-pinned reproducers with optional
/// synthesized reproducers, filter irrelevant synthesized reproducers (never
/// dropping caller-pinned ones), attach optional Forge Semantic diff context,
/// and execute [`check`].
#[allow(clippy::too_many_arguments)]
pub fn check_pipeline(
    runner: &dyn ProcRunner,
    repo_snapshot_ref: &str,
    base_rev: &str,
    diff_ref: &str,
    requirements: &GuardRequirements,
    semantic_diff: Option<SemanticDiffSummary>,
    synthesizer: Option<&dyn ReproducerSynthesizer>,
    relevance_verifier: Option<&dyn RelevanceVerifier>,
) -> Result<GuardPipelineReport> {
    let mut merged = requirements.clone();
    let mut seen_ids: std::collections::BTreeSet<String> = merged
        .reproducers
        .iter()
        .map(|r| r.id.clone())
        .collect();
    let mut synthesized_ids = Vec::new();
    let mut filtered_reproducers = Vec::new();

    if let Some(synth) = synthesizer {
        let generated = synth.synthesize(
            base_rev,
            diff_ref,
            &requirements.requirement_ids,
            semantic_diff.as_ref(),
        );
        for rep in generated {
            if rep.id.is_empty() || seen_ids.contains(&rep.id) {
                continue;
            }
            if let Some(verifier) = relevance_verifier {
                if let RelevanceDecision::Irrelevant { reason } = verifier.check_relevance(
                    &rep,
                    &requirements.requirement_ids,
                    semantic_diff.as_ref(),
                ) {
                    filtered_reproducers.push(FilteredReproducer {
                        reproducer_id: rep.id,
                        reason,
                    });
                    continue;
                }
            }
            seen_ids.insert(rep.id.clone());
            synthesized_ids.push(rep.id.clone());
            merged.reproducers.push(rep);
        }
    }

    let report = check(runner, repo_snapshot_ref, base_rev, diff_ref, &merged)?;
    Ok(GuardPipelineReport {
        report,
        semantic_diff,
        synthesized_ids,
        filtered_reproducers,
    })
}
