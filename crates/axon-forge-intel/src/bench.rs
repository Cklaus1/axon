//! Measurement harness over `cortex repair` (FI-5): two arms over a task set,
//! and the direct native baseline as a third when it is given, one
//! measurement row per run.
//!
//! [`bench()`] runs every task under two arms, the baseline
//! ([`crate::strategy::baseline_profile`]) and the supplied profile, each on
//! a fresh copy of the task inside the caller's output directory. The child
//! is `cortex repair`, reached through the [`ProcRunner`] the caller passes.
//!
//! With [`BenchConfig::direct_generator`] (`cmd:PATH`) a third arm,
//! [`ARM_DIRECT_NATIVE`], measures the package's mandatory baseline (I009):
//! the generator called directly, once per task, with no `cortex` and no
//! strategy around it. The program gets [`direct_prompt`] on its stdin (the
//! task file with the hidden check cut out, [`split_hidden_check`]) and
//! answers with the whole corrected file on its stdout, under the run
//! deadline. The harness writes the answer back with the hidden check
//! appended and runs the same check. An exit other than 0, a timeout, an
//! empty, non-UTF-8 or truncated answer, or one that names the hidden check
//! writes nothing, and its row is never a `PASS`. Without a direct generator
//! there is no such arm, and a report names it as not measured.
//!
//! The verdict of a row is never the child's exit code. After the child ends
//! the harness runs the task's hidden check itself, with the `axon` binary,
//! on the arm's copy; the exit code and a reference to the `cortex-repair/1`
//! document (its path in the output directory and its SHA-256) are recorded
//! as the candidate's claim. A child that times out, dies or cannot start is
//! still a row.
//!
//! The harness is a measurement tool outside the PKG API. Its rows are
//! observations of plain child processes: no CX-13 isolation, no receipt.
//! It reads the task directories, and writes only under
//! [`BenchConfig::out_dir`].
//!
//! # Durable rows
//!
//! Each row is kept as soon as it is finished: appended to
//! `<out_dir>/rows.jsonl` ([`ROWS_FILE`]) as one canonical JSON line and
//! synced to disk. The file's first line is a header ([`ROWS_SCHEMA`]): the
//! arms with their profiles and flags, the generators, the tasks, the
//! binaries, the deadlines, the output cap and the job count. The record
//! [`bench()`] returns is rebuilt from that file when the run ends
//! ([`assemble`]), so a run that dies (a crash, `SIGKILL`, a client that
//! gives up) keeps every row it finished: [`assemble`] builds the record of
//! what is there and lists the (task, arm) pairs that are not, and
//! [`BenchConfig::resume`] runs only those, refusing a run whose header
//! differs. One bench at a time writes into an output directory: the rows
//! file is held under an exclusive lock while a run lasts.
//!
//! # Concurrent jobs
//!
//! [`BenchConfig::jobs`] runs up to that many (task, arm) units at once,
//! taking them in run order. The record does not depend on the order they
//! finish in: its rows are in run order. Wall times of runs that overlapped
//! measure the host's load as much as the arm, so a run of more than one job
//! carries [`LATENCY_NOT_CLAIMED`], and a report built from it compares no
//! latency.
//!
//! # The salvage arm
//!
//! With [`BenchConfig::salvage_arm`] a further `cortex` arm, [`ARM_SALVAGE`],
//! runs the supplied profile and generator with [`SALVAGE_ENV`] set to `1`:
//! after an `ai:` reply cut at the reply cap, `cortex` then asks once more
//! for the final code alone. Every other `cortex` child, and the direct
//! program, has the variable removed, so the operator's shell cannot turn it
//! on for another arm. A report compares the arm as a second candidate: the
//! same run record, with a comparison document that names `salvage` as its
//! `candidate_arm`.
//!
//! # Model usage
//!
//! When the `cortex-repair/1` document of a `cortex` child carries a
//! `model_usage` block (an `ai:` generator: one entry per model call and the
//! totals), the row keeps it as [`ModelUsage`]: the totals, the calls, those
//! cut at the reply cap and the salvage follow-ups, and the row's wall time
//! split into model time (the calls' `latency_ms`) and the rest. The row's
//! `tokens_generated` is then the total `completion_tokens` and its
//! `device_ms` the total `device_ms`, each where the block knows it; a total
//! the block gives as `null` leaves the metric unknown, never 0.
//!
//! # Stopping before a time
//!
//! With [`BenchConfig::stop_before`] no (task, arm) unit starts once now plus
//! the mean `wall_ms` of the rows so far (resumed rows included; none yet:
//! 0) would pass that time. The units already running finish and are kept;
//! the record [`bench()`] returns then lists the pairs that did not run, and
//! [`BenchConfig::resume`] runs them.

use std::collections::hash_map::RandomState;
use std::fs::{File, OpenOptions, TryLockError};
use std::hash::{BuildHasher, Hasher};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, SystemTime};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::contracts::walk::{string, ArrayRule, Obj};
use crate::contracts::{
    Contract, ExecutionStatus, IntelligenceStrategyProfile, Metric, VerificationStatus,
    DIRECT_NATIVE,
};
use crate::error::{ForgeError, Result};
use crate::perf::report::{INCOMPLETE, LATENCY_NOT_CLAIMED};
use crate::perf::{mock_limitation, CandidateClaim, Measurement, MockPart, ModelUsage, ReportRef};
use crate::proc::{
    survivors_limitation, CancelToken, ProcEnd, ProcOutcome, ProcRequest, ProcRunner,
};
use crate::strategy::{baseline_profile, repair_flags, RepairFlags};

const OP: &str = "bench";
const TASK_K: &str = "bench-task";

/// The baseline arm's name in a row.
pub const ARM_BASELINE: &str = "baseline";
/// The supplied profile's arm name in a row.
pub const ARM_FIXED_STRATEGY: &str = "fixed_strategy";
/// The direct native baseline's arm name in a row: the baseline every report
/// names (I009).
pub const ARM_DIRECT_NATIVE: &str = DIRECT_NATIVE;
/// The salvage arm's name in a row: the supplied profile and generator, with
/// [`SALVAGE_ENV`] set to `1` for its `cortex` children. It runs only when
/// [`BenchConfig::salvage_arm`] asks for it.
pub const ARM_SALVAGE: &str = "salvage";

/// The variable by which `cortex` makes one follow-up request for the final
/// code alone after an `ai:` reply cut at the reply cap. Set to `1` for the
/// salvage arm's `cortex` children and removed from every other `cortex`
/// child and from the direct program.
pub const SALVAGE_ENV: &str = "AXON_CORTEX_AI_SALVAGE";

/// The file in the output directory that keeps the run as it goes: a header
/// line, then each finished row as one canonical JSON line.
pub const ROWS_FILE: &str = "rows.jsonl";

/// The `schema` of the header line of [`ROWS_FILE`].
pub const ROWS_SCHEMA: &str = "forge-intel-bench-rows/1";

/// What the direct native arm's program reads before the task file.
pub const DIRECT_PROMPT_HEAD: &str = "Repair the defect in the Axon file below so that its \
     tests pass.\nReply with the complete corrected file and nothing else: the reply replaces \
     the file as written.\n\n";

/// The prompt the direct program was given is kept in the output directory
/// as `direct_native/<task>` plus this suffix.
pub const DIRECT_PROMPT_SUFFIX: &str = ".prompt.txt";

/// What the direct program printed is kept in the output directory as
/// `direct_native/<task>` plus this suffix.
pub const DIRECT_RESPONSE_SUFFIX: &str = ".response.txt";

/// The file in a task directory that describes the task.
pub const TASK_FILE: &str = "task.json";

/// The schema string of the document `cortex repair --json` prints.
pub const CORTEX_REPORT_SCHEMA: &str = "cortex-repair/1";

/// The document as the child printed it is kept in the output directory as
/// `<arm>/<task>` plus this suffix, and the row names it by that relative
/// path and the SHA-256 of its bytes ([`ReportRef`]).
pub const RAW_REPORT_SUFFIX: &str = ".cortex-repair.json";

/// Variables removed from every child's environment unless the generator is
/// `ai:`: a stub run must not reach a provider or append to a label log named
/// by the developer's shell.
pub const REMOVED_ENV: [&str; 2] = ["OPENROUTER_API_KEY", "CORTEX_LABEL_LOG"];

/// How `cortex repair` ended, by exit code (its documented codes 0, 2 and
/// 20-29). A code is how the *run* ended, never the verdict:
///
/// * `SUCCESS`: the loop ran to an outcome of its own (verified, budget
///   exhausted, no progress, adjudicated but not clean);
/// * `ERROR`: the command line, the environment, the authority or the
///   generator was wrong, so no repair was attempted to an outcome;
/// * `UNSUPPORTED`: the task is not one this loop can express (no target, a
///   check that cannot witness, a defect suspected outside one symbol).
pub const EXIT_STATUS: [(i32, ExecutionStatus); 12] = [
    (0, ExecutionStatus::Success),
    (2, ExecutionStatus::Error),
    (20, ExecutionStatus::Success),
    (21, ExecutionStatus::Success),
    (22, ExecutionStatus::Error),
    (23, ExecutionStatus::Error),
    (24, ExecutionStatus::Error),
    (25, ExecutionStatus::Unsupported),
    (26, ExecutionStatus::Unsupported),
    (27, ExecutionStatus::Success),
    (28, ExecutionStatus::Unsupported),
    (29, ExecutionStatus::Error),
];

/// The execution status for an exit code of `cortex repair`. A code outside
/// [`EXIT_STATUS`] is `ERROR`: an undocumented ending is not a success.
pub fn exit_status(code: i32) -> ExecutionStatus {
    EXIT_STATUS
        .iter()
        .find(|(c, _)| *c == code)
        .map_or(ExecutionStatus::Error, |(_, status)| *status)
}

/// The execution status for the way the child ended.
pub fn execution_status(end: &ProcEnd) -> ExecutionStatus {
    match end {
        ProcEnd::Exited(code) => exit_status(*code),
        ProcEnd::Signaled(_) | ProcEnd::SpawnFailed(_) => ExecutionStatus::Error,
        ProcEnd::TimedOut => ExecutionStatus::Timeout,
        ProcEnd::Cancelled => ExecutionStatus::Cancelled,
    }
}

fn refuse(field: impl Into<String>, reason: impl Into<String>) -> ForgeError {
    ForgeError::refused(OP, field, reason)
}

// ── Tasks ───────────────────────────────────────────────────────────────────

/// One task: a directory holding one `.ax` file and a `task.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BenchTask {
    /// The task name: the directory's name.
    pub name: String,
    /// The task directory. Never written.
    pub dir: PathBuf,
    /// The `.ax` file, relative to the directory: the function to repair, a
    /// visible failing test and the hidden test.
    pub file: String,
    /// The hidden check: the test that adjudicates, never shown to the
    /// generator.
    pub hidden_check: String,
    /// The type of the answer the function returns, as written in the file.
    pub answer_type: String,
}

fn is_name(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('.')
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn is_identifier(s: &str) -> bool {
    !s.is_empty()
        && !s.as_bytes()[0].is_ascii_digit()
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn io(what: &str, path: &Path, e: std::io::Error) -> ForgeError {
    ForgeError::Io(format!("{what} {}: {e}", path.display()))
}

/// Read the task in `dir`.
///
/// `task.json` is a closed object with three non-empty strings: `file`,
/// `hidden_check` and `answer_type`. Refused: a directory whose name is not
/// `[A-Za-z0-9._-]+`, a `file` that is not the name of the one `.ax` file in
/// the directory, and a `hidden_check` that is not an identifier.
pub fn load_task(dir: &Path) -> Result<BenchTask> {
    let name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| is_name(n))
        .ok_or_else(|| {
            refuse(
                "task",
                format!(
                    "{}: the directory name is the task name, `[A-Za-z0-9._-]+`",
                    dir.display()
                ),
            )
        })?
        .to_string();
    let path = dir.join(TASK_FILE);
    let text = std::fs::read_to_string(&path).map_err(|e| io("read", &path, e))?;
    let value = axon_canonical::parse_value(&text)?;
    let mut o = Obj::new(TASK_K, "$", &value)?;
    let file = o.string("file", 1)?;
    let hidden_check = o.string("hidden_check", 1)?;
    let answer_type = o.string("answer_type", 1)?;
    o.finish()?;
    if !is_identifier(&hidden_check) {
        return Err(ForgeError::semantic(
            TASK_K,
            "$.hidden_check",
            format!("{hidden_check:?} is not a test name"),
        ));
    }
    let mut sources = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(|e| io("list", dir, e))? {
        let entry = entry.map_err(|e| io("list", dir, e))?;
        if let Some(n) = entry.file_name().to_str() {
            if n.ends_with(".ax") {
                sources.push(n.to_string());
            }
        }
    }
    if sources != [file.clone()] {
        sources.sort_unstable();
        return Err(ForgeError::semantic(
            TASK_K,
            "$.file",
            format!("{file:?} is not the one `.ax` file of the task (found {sources:?})"),
        ));
    }
    Ok(BenchTask {
        name,
        dir: dir.to_path_buf(),
        file,
        hidden_check,
        answer_type,
    })
}

/// Read every task under `dir`: each subdirectory is one task. Sorted by
/// name. A directory without tasks is refused.
pub fn load_tasks(dir: &Path) -> Result<Vec<BenchTask>> {
    let mut dirs = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(|e| io("list", dir, e))? {
        let path = entry.map_err(|e| io("list", dir, e))?.path();
        if path.is_dir() {
            dirs.push(path);
        }
    }
    dirs.sort_unstable();
    if dirs.is_empty() {
        return Err(refuse(
            "tasks",
            format!("{}: no task directory", dir.display()),
        ));
    }
    dirs.iter().map(|d| load_task(d)).collect()
}

// ── Configuration ───────────────────────────────────────────────────────────

/// What a run needs beside the profile and the tasks. Every path is absolute:
/// the library looks nothing up.
#[derive(Debug, Clone)]
pub struct BenchConfig {
    /// The `cortex` binary.
    pub cortex: PathBuf,
    /// Arguments placed before `repair`. Empty for the real binary; a test
    /// stub that stands in for `cortex` is `/bin/sh` with `-c <program> <name>`
    /// here. A run with leading arguments is marked in its rows.
    pub cortex_leading_args: Vec<String>,
    /// The `axon` interpreter: handed to `cortex` as `--axon`, and used by the
    /// harness for the hidden check.
    pub axon: PathBuf,
    /// The `--generator` value: `none`, `literal:BODY`, `cmd:PATH` or
    /// `ai:MODEL`.
    pub generator: String,
    /// The direct native arm's program, `cmd:PATH` with an absolute path, or
    /// `None` for no such arm. Called once per task with the prompt on its
    /// stdin, under [`BenchConfig::run_deadline`]; see the module
    /// documentation for the contract.
    pub direct_generator: Option<String>,
    /// Deadline of one `cortex repair` child, and of one direct program
    /// call. The only termination the harness enforces itself.
    pub run_deadline: Duration,
    /// Deadline of one hidden-check run.
    pub check_deadline: Duration,
    /// Cap on each captured stream of a child.
    pub max_output_bytes: usize,
    /// The directory the copies are made in: `<out_dir>/<arm>/<task>/`. Each
    /// copy must not exist yet.
    pub out_dir: PathBuf,
    /// Cancels the run: the child in flight is killed and no further child
    /// is started.
    pub cancel: Option<CancelToken>,
    /// How many (task, arm) units run at once, at least 1. With 1 they run
    /// one after another in run order; with more the record carries
    /// [`LATENCY_NOT_CLAIMED`].
    pub jobs: usize,
    /// Continue the run kept in `<out_dir>/rows.jsonl`: only the (task, arm)
    /// pairs without a row there run. Refused when the file is missing, held
    /// by another bench, or records a run other than this one.
    pub resume: bool,
    /// Run the salvage arm, [`ARM_SALVAGE`], after the supplied profile's.
    pub salvage_arm: bool,
    /// Start no (task, arm) unit once now plus the mean `wall_ms` of the
    /// rows so far would pass this time; `None`: no such limit. The pairs
    /// that did not start are missing from the record and a resumed run
    /// runs them. Not part of the rows header: a resumed run may set another.
    pub stop_before: Option<SystemTime>,
}

impl BenchConfig {
    /// The default cap on a captured stream: 8 MiB. The `cortex-repair/1`
    /// document carries the whole episode and must not be cut.
    pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 8 << 20;

    /// A configuration with a 10-minute run deadline, a 2-minute check
    /// deadline, the default output cap, no leading arguments, no direct
    /// generator, no cancellation, one job, no resume, no salvage arm and no
    /// stop time.
    pub fn new(
        cortex: impl Into<PathBuf>,
        axon: impl Into<PathBuf>,
        generator: impl Into<String>,
        out_dir: impl Into<PathBuf>,
    ) -> Self {
        BenchConfig {
            cortex: cortex.into(),
            cortex_leading_args: Vec::new(),
            axon: axon.into(),
            generator: generator.into(),
            direct_generator: None,
            run_deadline: Duration::from_secs(600),
            check_deadline: Duration::from_secs(120),
            max_output_bytes: Self::DEFAULT_MAX_OUTPUT_BYTES,
            out_dir: out_dir.into(),
            cancel: None,
            jobs: 1,
            resume: false,
            salvage_arm: false,
            stop_before: None,
        }
    }
}

/// The generator family of a `--generator` value, or `None` for a value
/// `cortex repair` does not define.
fn generator_family(spec: &str) -> Option<&'static str> {
    if spec == "none" {
        return Some("none");
    }
    ["literal", "cmd", "ai"].into_iter().find(|family| {
        spec.strip_prefix(family)
            .is_some_and(|rest| rest.starts_with(':'))
    })
}

// ── The run record ──────────────────────────────────────────────────────────

/// One arm as it was run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArmRecord {
    /// The arm name.
    pub arm: &'static str,
    /// The profile the arm ran under. Its `termination` and
    /// `mandatory_obligation_refs` are the supplied profile's, unchanged.
    pub profile: IntelligenceStrategyProfile,
    /// The flags the profile mapped to.
    pub flags: RepairFlags,
}

/// What [`bench()`] returns and [`assemble`] rebuilds: the rows and the
/// record of what ran.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BenchRun {
    /// The `cortex` arms in run order: baseline, the supplied profile, then
    /// the salvage arm when it ran.
    pub arms: Vec<ArmRecord>,
    /// The `--generator` value every `cortex` child was given.
    pub generator: String,
    /// The direct native arm's program, when it ran.
    pub direct_generator: Option<String>,
    /// The task names, in run order.
    pub tasks: Vec<String>,
    /// One row per task and arm that finished, in run order: task by task,
    /// the `cortex` arms in order, then the direct native arm when it ran.
    pub rows: Vec<Measurement>,
    /// The (task, arm) pairs without a row, in run order. Empty for a run
    /// that ended, and then absent from the record.
    pub missing: Vec<(String, String)>,
    /// What the record says of all its rows, ascending: [`INCOMPLETE`] when
    /// a pair has no row, [`LATENCY_NOT_CLAIMED`] for a run of more than one
    /// job. Empty for a complete run of one job, and then absent from the
    /// record.
    pub limitations: Vec<String>,
}

fn arm_value(a: &ArmRecord) -> Value {
    json!({
        "arm": a.arm,
        "profile": a.profile.to_value(),
        "max_proposals": a.flags.max_proposals,
        "candidates": a.flags.candidates,
    })
}

impl BenchRun {
    /// The row for one task under one arm.
    pub fn row(&self, task: &str, arm: &str) -> Option<&Measurement> {
        self.rows.iter().find(|r| r.task == task && r.arm == arm)
    }

    /// The run record as a JSON value: the arms with their profiles and
    /// flags, the generator, the direct generator (`null` when none ran), the
    /// tasks and the rows; then `limitations` and `missing` (each `task` and
    /// `arm`) when they are not empty.
    pub fn to_value(&self) -> Value {
        let mut record = json!({
            "arms": self.arms.iter().map(arm_value).collect::<Vec<_>>(),
            "generator": self.generator,
            "direct_generator": self.direct_generator,
            "tasks": self.tasks,
            "rows": self.rows.iter().map(Measurement::to_value).collect::<Vec<_>>(),
        });
        if let Some(map) = record.as_object_mut() {
            if !self.limitations.is_empty() {
                map.insert("limitations".into(), json!(self.limitations));
            }
            if !self.missing.is_empty() {
                let missing: Vec<Value> = self
                    .missing
                    .iter()
                    .map(|(task, arm)| json!({ "task": task, "arm": arm }))
                    .collect();
                map.insert("missing".into(), Value::Array(missing));
            }
        }
        record
    }
}

// ── The hidden check ────────────────────────────────────────────────────────

/// The token `axon test --completion-key-stdin` prints for a test whose body
/// ran to its end: HMAC-SHA256 of `"axon-test-completion/1\0" + name` under
/// `key`, in lowercase hex. A passing row without it is a test that stopped
/// the process instead of returning, and is not a pass.
pub fn completion_token(key: &[u8], name: &str) -> String {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        k[..32].copy_from_slice(&Sha256::digest(key));
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let inner = Sha256::new()
        .chain_update(k.map(|b| b ^ 0x36))
        .chain_update(b"axon-test-completion/1\0")
        .chain_update(name.as_bytes())
        .finalize();
    let outer = Sha256::new()
        .chain_update(k.map(|b| b ^ 0x5c))
        .chain_update(inner)
        .finalize();
    hex(&outer)
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// A fresh 32-byte key for one hidden-check run. Drawn from the standard
/// library's randomly seeded hasher state, so the library opens no file and
/// reads no environment for it.
fn fresh_key() -> [u8; 32] {
    let mut key = [0u8; 32];
    for (n, chunk) in key.chunks_mut(8).enumerate() {
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_usize(n);
        chunk.copy_from_slice(&hasher.finish().to_le_bytes());
    }
    key
}

/// What one hidden-check run established, and why when it is not a verdict.
///
/// `PASS` needs all of: the process exited, its `--json` output has a summary
/// line, the row named `hidden_check` says `ok` and carries the completion
/// token for `key`, and no row of that name says `failed`. A summary with
/// anything else for that name is `FAIL`. No summary (the file does not
/// compile, the interpreter refused its arguments) or a timeout is
/// `INCONCLUSIVE`; a check that was cancelled or could not start is
/// `NOT_RUN`.
pub fn hidden_verdict(
    outcome: &ProcOutcome,
    hidden_check: &str,
    key: &[u8],
) -> (VerificationStatus, Option<String>) {
    let code = match &outcome.end {
        ProcEnd::Exited(code) => *code,
        ProcEnd::Signaled(signal) => {
            return (
                VerificationStatus::Inconclusive,
                Some(format!("hidden check ended by signal {signal}")),
            )
        }
        ProcEnd::TimedOut => {
            return (
                VerificationStatus::Inconclusive,
                Some("hidden check timed out".to_string()),
            )
        }
        ProcEnd::Cancelled => {
            return (
                VerificationStatus::NotRun,
                Some("hidden check cancelled".to_string()),
            )
        }
        ProcEnd::SpawnFailed(why) => {
            return (
                VerificationStatus::NotRun,
                Some(format!("hidden check could not start: {why}")),
            )
        }
    };
    if outcome.output_truncated {
        return (
            VerificationStatus::Inconclusive,
            Some("hidden check output was cut at the cap".to_string()),
        );
    }
    let want = completion_token(key, hidden_check);
    let (mut summary, mut passed, mut failed) = (false, false, false);
    for line in String::from_utf8_lossy(&outcome.stdout).lines() {
        let Ok(row) = serde_json::from_str::<Value>(line.trim()) else {
            continue;
        };
        if row["type"] == "summary" {
            summary = true;
        } else if row["name"] == hidden_check {
            match row["status"].as_str() {
                Some("ok") if row["completion"] == want.as_str() => passed = true,
                // `ok` without the token, `failed`, or a status this harness
                // does not know: none of them is a pass.
                _ => failed = true,
            }
        }
    }
    if !summary {
        return (
            VerificationStatus::Inconclusive,
            Some(format!(
                "hidden check did not complete (exit {code}, no summary)"
            )),
        );
    }
    if passed && !failed {
        (VerificationStatus::Pass, None)
    } else {
        (VerificationStatus::Fail, None)
    }
}

// ── One run ─────────────────────────────────────────────────────────────────

fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir(to).map_err(|e| io("create", to, e))?;
    for entry in std::fs::read_dir(from).map_err(|e| io("list", from, e))? {
        let entry = entry.map_err(|e| io("list", from, e))?;
        let (source, target) = (entry.path(), to.join(entry.file_name()));
        let kind = entry.file_type().map_err(|e| io("stat", &source, e))?;
        if kind.is_dir() {
            copy_tree(&source, &target)?;
        } else if kind.is_file() {
            std::fs::copy(&source, &target).map_err(|e| io("copy", &source, e))?;
        } else {
            return Err(refuse(
                "tasks",
                format!("{}: not a regular file or directory", source.display()),
            ));
        }
    }
    Ok(())
}

fn unknown_metrics() -> [Metric; 4] {
    [
        Metric::unknown("not attributed: cortex-repair/1 reports no generated-token count"),
        Metric::unknown("not attributed: cortex-repair/1 reports no forced-token count"),
        Metric::unknown("not attributed: a child process carries no device-time attribution"),
        Metric::unknown("not measured: peak memory of the child process group"),
    ]
}

struct Arm<'a> {
    record: &'a ArmRecord,
    limitations: &'a [String],
}

/// A row for a run not yet started: cancelled before it ran, until the run
/// says otherwise.
fn new_row(task: &BenchTask, arm: &str, limitations: &[String]) -> Measurement {
    let [tokens_generated, tokens_forced, device_ms, peak_memory_bytes] = unknown_metrics();
    Measurement {
        task: task.name.clone(),
        arm: arm.to_string(),
        execution_status: ExecutionStatus::Cancelled,
        verification_status: VerificationStatus::NotRun,
        claim: CandidateClaim {
            accepted: false,
            exit_code: None,
            report: None,
        },
        proposals_used: None,
        wall_ms: 0,
        timed_out: false,
        cancel_requested: true,
        cancel_acknowledged: true,
        tokens_generated,
        tokens_forced,
        device_ms,
        peak_memory_bytes,
        model_usage: None,
        limitations: limitations.to_vec(),
    }
}

/// The variables removed from a child's environment: [`REMOVED_ENV`] unless
/// the generator is `ai:`.
fn env_remove(config: &BenchConfig) -> Vec<String> {
    if generator_family(&config.generator) == Some("ai") {
        Vec::new()
    } else {
        REMOVED_ENV.iter().map(|v| v.to_string()).collect()
    }
}

/// The environment of an arm's generating child (a `cortex` child, or the
/// direct program) beside `env_remove`: the salvage arm's children get
/// [`SALVAGE_ENV`]` = 1`, every other arm's have it removed.
fn arm_env(arm: &str, env_remove: &[String]) -> (Vec<String>, Vec<(String, String)>) {
    let mut remove = env_remove.to_vec();
    if arm == ARM_SALVAGE {
        (remove, vec![(SALVAGE_ENV.to_string(), "1".to_string())])
    } else {
        remove.push(SALVAGE_ENV.to_string());
        (remove, Vec::new())
    }
}

fn cancelled(config: &BenchConfig) -> bool {
    config
        .cancel
        .as_ref()
        .is_some_and(CancelToken::is_cancelled)
}

/// The `cortex-repair/1` document in the child's standard output, if it
/// printed one that parses.
fn cortex_report(outcome: &ProcOutcome) -> Option<Value> {
    if outcome.output_truncated {
        return None;
    }
    let text = std::str::from_utf8(&outcome.stdout).ok()?;
    let value: Value = serde_json::from_str(text.trim()).ok()?;
    (value["schema"] == CORTEX_REPORT_SCHEMA).then_some(value)
}

fn run_one(
    runner: &dyn ProcRunner,
    task: &BenchTask,
    arm: &Arm<'_>,
    config: &BenchConfig,
) -> Result<Measurement> {
    let mut row = new_row(task, arm.record.arm, arm.limitations);
    // Cancelled before the run: a row, and nothing is copied or started.
    if cancelled(config) {
        return Ok(row);
    }
    let copy = config.out_dir.join(arm.record.arm).join(&task.name);
    copy_tree(&task.dir, &copy)?;

    let env_remove = env_remove(config);
    let mut args = config.cortex_leading_args.clone();
    args.extend(
        [
            "repair",
            "--workspace",
            &copy.to_string_lossy(),
            "--file",
            &task.file,
            "--check",
            &task.hidden_check,
            "--axon",
            &config.axon.to_string_lossy(),
            "--ranker",
            "spectrum",
            "--audit",
            "off",
            "--write-prefix",
            &task.file,
        ]
        .map(str::to_string),
    );
    args.extend(arm.record.flags.to_args());
    args.extend(["--generator".to_string(), config.generator.clone()]);
    args.push("--json".to_string());
    let (child_remove, child_set) = arm_env(arm.record.arm, &env_remove);
    let outcome = runner.run(&ProcRequest {
        program: config.cortex.clone(),
        args,
        cwd: Some(copy.clone()),
        env_remove: child_remove,
        env_set: child_set,
        stdin: None,
        deadline: config.run_deadline,
        cancel: config.cancel.clone(),
        max_output_bytes: config.max_output_bytes,
    });

    row.execution_status = execution_status(&outcome.end);
    row.timed_out = outcome.end == ProcEnd::TimedOut;
    row.wall_ms = u64::try_from(outcome.elapsed.as_millis()).unwrap_or(u64::MAX);
    row.cancel_acknowledged = outcome.end == ProcEnd::Cancelled;
    row.cancel_requested = row.cancel_acknowledged || cancelled(config);
    let exit_code = match outcome.end {
        ProcEnd::Exited(code) => Some(code),
        _ => None,
    };
    let report = cortex_report(&outcome);
    row.proposals_used = report
        .as_ref()
        .and_then(|r| r["budget"]["proposals_used"].as_u64());
    // What the model calls cost, when the document says: the totals it
    // knows replace the unknown token and device-time metrics.
    row.model_usage = report
        .as_ref()
        .and_then(|r| r.get("model_usage"))
        .and_then(|block| ModelUsage::from_report(block, row.wall_ms));
    if let Some(usage) = &row.model_usage {
        if let Some(tokens) = usage.completion_tokens {
            row.tokens_generated = Metric::known(tokens.to_string(), "tokens");
        }
        if let Some(ms) = usage.device_ms {
            row.device_ms = Metric::known(ms.to_string(), "ms");
        }
    }
    // The document as printed stays beside the copy; the row names it by
    // path and digest and does not embed it.
    let report = match report {
        None => None,
        Some(_) => {
            let relative = format!("{}/{}{RAW_REPORT_SUFFIX}", arm.record.arm, task.name);
            let raw = config.out_dir.join(&relative);
            std::fs::write(&raw, &outcome.stdout).map_err(|e| io("write", &raw, e))?;
            Some(ReportRef::of(relative, &outcome.stdout))
        }
    };
    row.claim = CandidateClaim {
        // The claim is the exit code: 0 is the one code by which `cortex
        // repair` says a hidden check confirmed the repair.
        accepted: exit_code == Some(0),
        exit_code: exit_code.map(i64::from),
        report,
    };
    if outcome.output_truncated {
        row.limitations
            .push("the candidate's output was cut at the cap".to_string());
    }
    row.limitations
        .extend(survivors_limitation(&outcome.survivors).map(|l| format!("the candidate: {l}")));
    match &outcome.end {
        ProcEnd::Signaled(signal) => row
            .limitations
            .push(format!("the candidate was ended by signal {signal}")),
        ProcEnd::SpawnFailed(why) => row
            .limitations
            .push(format!("the candidate could not start: {why}")),
        ProcEnd::Exited(code) if !EXIT_STATUS.iter().any(|(c, _)| c == code) => {
            row.limitations.push(format!(
                "exit code {code} is not one `cortex repair` documents"
            ))
        }
        ProcEnd::Exited(_) | ProcEnd::TimedOut | ProcEnd::Cancelled => {}
    }
    if row.cancel_acknowledged {
        return Ok(row);
    }

    adjudicate(runner, task, copy, env_remove, config, &mut row)?;
    Ok(row)
}

/// The verdict: the harness's own run of the hidden check on the copy, into
/// `row`. A pass on a run that did not end as a success is not counted.
fn adjudicate(
    runner: &dyn ProcRunner,
    task: &BenchTask,
    copy: PathBuf,
    env_remove: Vec<String>,
    config: &BenchConfig,
    row: &mut Measurement,
) -> Result<()> {
    let key = fresh_key();
    let mut stdin = hex(&key).into_bytes();
    stdin.push(b'\n');
    let check = runner.run(&ProcRequest {
        program: config.axon.clone(),
        args: [
            "test",
            &copy.join(&task.file).to_string_lossy(),
            "--json",
            "--filter",
            &task.hidden_check,
            "--exact",
            "--completion-key-stdin",
        ]
        .map(str::to_string)
        .to_vec(),
        cwd: Some(copy),
        env_remove,
        env_set: Vec::new(),
        stdin: Some(stdin),
        deadline: config.check_deadline,
        cancel: config.cancel.clone(),
        max_output_bytes: config.max_output_bytes,
    });
    let (verdict, why) = hidden_verdict(&check, &task.hidden_check, &key);
    row.limitations.extend(why);
    row.limitations
        .extend(survivors_limitation(&check.survivors).map(|l| format!("the hidden check: {l}")));
    row.cancel_requested = row.cancel_requested || cancelled(config);
    row.verification_status = match (verdict, row.execution_status) {
        // A pass is a pass only on a run that ended as a success: a timeout,
        // an error or an unsupported task is never rounded up.
        (VerificationStatus::Pass, status) if status != ExecutionStatus::Success => {
            row.limitations.push(format!(
                "the hidden check passed on a run that ended {status}; not counted as a pass"
            ));
            VerificationStatus::Inconclusive
        }
        (verdict, _) => verdict,
    };
    row.check()
}

// ── The direct native arm ───────────────────────────────────────────────────

/// The byte after the `}` that closes the first `{` at or after `from`,
/// skipping string literals and line comments; `None` when it does not
/// close.
fn closing_brace(src: &str, from: usize) -> Option<usize> {
    let bytes = src.as_bytes();
    let (mut depth, mut i) = (0usize, from);
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'"' {
                    i += if bytes[i] == b'\\' { 2 } else { 1 };
                }
            }
            b'/' if bytes.get(i + 1) == Some(&b'/') => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'{' => depth += 1,
            b'}' if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// `src` split around the definition of the test `name`: the source with the
/// definition cut out, and the definition together with the attribute and
/// comment lines directly above it, through the end of its closing line.
///
/// `None` when there is not exactly one `fn name` (or `pub fn name`) line,
/// its braces do not close, or the name occurs anywhere else in the file: a
/// file that names the hidden check outside its definition cannot be shown
/// without it.
pub fn split_hidden_check(src: &str, name: &str) -> Option<(String, String)> {
    let mut definitions = Vec::new();
    let mut offset = 0;
    for line in src.split_inclusive('\n') {
        let text = line.trim_start();
        let text = text.strip_prefix("pub ").map_or(text, str::trim_start);
        let rest = text
            .strip_prefix("fn ")
            .and_then(|r| r.trim_start().strip_prefix(name));
        if rest.is_some_and(|r| !r.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_')) {
            definitions.push(offset);
        }
        offset += line.len();
    }
    let [definition] = definitions[..] else {
        return None;
    };
    let mut start = definition;
    while start > 0 {
        let above = src[..start - 1].rfind('\n').map_or(0, |i| i + 1);
        let text = src[above..start].trim();
        if text.starts_with("@[") || text.starts_with("//") {
            start = above;
        } else {
            break;
        }
    }
    let close = closing_brace(src, definition)?;
    let end = src[close..].find('\n').map_or(src.len(), |i| close + i + 1);
    let visible = format!("{}{}", &src[..start], &src[end..]);
    if visible.contains(name) {
        return None;
    }
    Some((visible, src[start..end].to_string()))
}

/// What the direct native arm's program reads on its stdin: [`DIRECT_PROMPT_HEAD`]
/// and the task file with the hidden check cut out.
pub fn direct_prompt(visible: &str) -> String {
    format!("{DIRECT_PROMPT_HEAD}{visible}")
}

/// How a direct program ended: exit 0 is the one success.
fn direct_status(end: &ProcEnd) -> ExecutionStatus {
    match end {
        ProcEnd::Exited(0) => ExecutionStatus::Success,
        ProcEnd::Exited(_) | ProcEnd::Signaled(_) | ProcEnd::SpawnFailed(_) => {
            ExecutionStatus::Error
        }
        ProcEnd::TimedOut => ExecutionStatus::Timeout,
        ProcEnd::Cancelled => ExecutionStatus::Cancelled,
    }
}

/// Why the program's answer is not written, or `None` for an answer that is:
/// it exited 0, its stdout was not cut, is UTF-8, is not blank and does not
/// name the hidden check.
fn unusable_answer(outcome: &ProcOutcome, hidden_check: &str) -> Option<String> {
    if outcome.end != ProcEnd::Exited(0) {
        return Some("the direct generator did not exit 0".to_string());
    }
    if outcome.output_truncated {
        return Some("the direct generator's output was cut at the cap".to_string());
    }
    let Ok(text) = std::str::from_utf8(&outcome.stdout) else {
        return Some("the direct generator's output is not UTF-8".to_string());
    };
    if text.trim().is_empty() {
        return Some("the direct generator's output is empty".to_string());
    }
    if text.contains(hidden_check) {
        return Some(format!(
            "the direct generator's output names the hidden check `{hidden_check}`"
        ));
    }
    None
}

/// One task under the direct native arm: `program` once, with
/// [`direct_prompt`] on its stdin, then the hidden check on the answer.
fn run_direct(
    runner: &dyn ProcRunner,
    task: &BenchTask,
    program: &Path,
    limitations: &[String],
    config: &BenchConfig,
) -> Result<Measurement> {
    let mut row = new_row(task, ARM_DIRECT_NATIVE, limitations);
    if cancelled(config) {
        return Ok(row);
    }
    let dir = config.out_dir.join(ARM_DIRECT_NATIVE);
    let copy = dir.join(&task.name);
    copy_tree(&task.dir, &copy)?;
    let file = copy.join(&task.file);
    let src = std::fs::read_to_string(&file).map_err(|e| io("read", &file, e))?;
    let Some((visible, hidden)) = split_hidden_check(&src, &task.hidden_check) else {
        // Nothing can be shown, so nothing is asked and nothing is checked.
        row.execution_status = ExecutionStatus::Unsupported;
        row.cancel_requested = false;
        row.cancel_acknowledged = false;
        row.proposals_used = Some(0);
        row.limitations.push(format!(
            "direct_native: the file cannot be shown without the hidden check `{}` (not one \
             definition, or named outside it); the direct generator was not called",
            task.hidden_check
        ));
        row.check()?;
        return Ok(row);
    };
    let prompt = direct_prompt(&visible);
    let kept = |suffix: &str| dir.join(format!("{}{suffix}", task.name));
    let prompt_path = kept(DIRECT_PROMPT_SUFFIX);
    std::fs::write(&prompt_path, &prompt).map_err(|e| io("write", &prompt_path, e))?;
    let env_remove = env_remove(config);
    let (child_remove, child_set) = arm_env(ARM_DIRECT_NATIVE, &env_remove);
    let outcome = runner.run(&ProcRequest {
        program: program.to_path_buf(),
        args: Vec::new(),
        cwd: Some(copy.clone()),
        env_remove: child_remove,
        env_set: child_set,
        stdin: Some(prompt.into_bytes()),
        deadline: config.run_deadline,
        cancel: config.cancel.clone(),
        max_output_bytes: config.max_output_bytes,
    });
    let response_path = kept(DIRECT_RESPONSE_SUFFIX);
    std::fs::write(&response_path, &outcome.stdout).map_err(|e| io("write", &response_path, e))?;

    row.execution_status = direct_status(&outcome.end);
    row.timed_out = outcome.end == ProcEnd::TimedOut;
    row.wall_ms = u64::try_from(outcome.elapsed.as_millis()).unwrap_or(u64::MAX);
    row.cancel_acknowledged = outcome.end == ProcEnd::Cancelled;
    row.cancel_requested = row.cancel_acknowledged || cancelled(config);
    row.proposals_used = Some(match outcome.end {
        ProcEnd::SpawnFailed(_) => 0,
        _ => 1,
    });
    let exit_code = match outcome.end {
        ProcEnd::Exited(code) => Some(i64::from(code)),
        _ => None,
    };
    row.limitations.extend(
        survivors_limitation(&outcome.survivors).map(|l| format!("the direct generator: {l}")),
    );
    match &outcome.end {
        ProcEnd::Signaled(signal) => row
            .limitations
            .push(format!("the direct generator was ended by signal {signal}")),
        ProcEnd::SpawnFailed(why) => row
            .limitations
            .push(format!("the direct generator could not start: {why}")),
        ProcEnd::Exited(_) | ProcEnd::TimedOut | ProcEnd::Cancelled => {}
    }
    let unusable = unusable_answer(&outcome, &task.hidden_check);
    // The claim: the program answered. It never says whether the answer is
    // right; the hidden check does.
    row.claim = CandidateClaim {
        accepted: unusable.is_none(),
        exit_code,
        report: None,
    };
    if let Some(why) = unusable {
        // Nothing was written, so there is nothing to check: never a pass.
        row.limitations
            .push(format!("{why}; nothing was written or checked"));
        row.check()?;
        return Ok(row);
    }
    let answer = String::from_utf8_lossy(&outcome.stdout);
    let mut written = answer.trim_end().to_string();
    written.push_str("\n\n");
    written.push_str(&hidden);
    std::fs::write(&file, written).map_err(|e| io("write", &file, e))?;
    adjudicate(runner, task, copy, env_remove, config, &mut row)?;
    Ok(row)
}

// ── The rows file ───────────────────────────────────────────────────────────

const ROWS_K: &str = "bench-rows";

/// The SHA-256 of a task directory: every file under it by relative path, in
/// ascending order, each with its length and bytes.
fn tree_digest(dir: &Path) -> Result<String> {
    fn walk(root: &Path, dir: &Path, files: &mut Vec<(String, PathBuf)>) -> Result<()> {
        for entry in std::fs::read_dir(dir).map_err(|e| io("list", dir, e))? {
            let path = entry.map_err(|e| io("list", dir, e))?.path();
            if path.is_dir() {
                walk(root, &path, files)?;
            } else {
                let relative = path.strip_prefix(root).unwrap_or(&path);
                files.push((relative.to_string_lossy().into_owned(), path));
            }
        }
        Ok(())
    }
    let mut files = Vec::new();
    walk(dir, dir, &mut files)?;
    files.sort();
    let mut hash = Sha256::new();
    for (relative, path) in files {
        let bytes = std::fs::read(&path).map_err(|e| io("read", &path, e))?;
        hash.update(relative.as_bytes());
        hash.update([0]);
        hash.update((bytes.len() as u64).to_be_bytes());
        hash.update(&bytes);
    }
    Ok(format!("sha256:{}", hex(&hash.finalize())))
}

fn millis(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

/// The fields of the header line of [`ROWS_FILE`], in the order a resumed
/// run that differs names the first that does.
const HEADER_FIELDS: [&str; 13] = [
    "schema",
    "arms",
    "generator",
    "direct_generator",
    "tasks",
    "task_digests",
    "cortex",
    "cortex_leading_args",
    "axon",
    "run_deadline_ms",
    "check_deadline_ms",
    "max_output_bytes",
    "jobs",
];

/// The header line of [`ROWS_FILE`]: everything a resumed run must share
/// with the run it continues.
fn rows_header(arms: &[ArmRecord], tasks: &[BenchTask], config: &BenchConfig) -> Result<Value> {
    let digests = tasks
        .iter()
        .map(|t| tree_digest(&t.dir))
        .collect::<Result<Vec<_>>>()?;
    Ok(json!({
        "schema": ROWS_SCHEMA,
        "arms": arms.iter().map(arm_value).collect::<Vec<_>>(),
        "generator": config.generator,
        "direct_generator": config.direct_generator,
        "tasks": tasks.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
        "task_digests": digests,
        "cortex": config.cortex.to_string_lossy(),
        "cortex_leading_args": config.cortex_leading_args,
        "axon": config.axon.to_string_lossy(),
        "run_deadline_ms": millis(config.run_deadline),
        "check_deadline_ms": millis(config.check_deadline),
        "max_output_bytes": config.max_output_bytes,
        "jobs": config.jobs,
    }))
}

/// What a header records of the run, beside what it holds only to be
/// compared.
struct Header {
    arms: Vec<ArmRecord>,
    generator: String,
    direct_generator: Option<String>,
    tasks: Vec<String>,
    jobs: u64,
}

fn read_header(value: &Value) -> Result<Header> {
    let mut o = Obj::new(ROWS_K, "$", value)?;
    o.const_str("schema", ROWS_SCHEMA)?;
    let arms = o
        .array("arms", 2)?
        .into_iter()
        .map(|(path, v)| {
            let mut a = Obj::new(ROWS_K, path, v)?;
            let name = a.string("arm", 1)?;
            let arm = [ARM_BASELINE, ARM_FIXED_STRATEGY, ARM_SALVAGE]
                .into_iter()
                .find(|known| *known == name)
                .ok_or_else(|| a.refuse("arm", format!("{name:?} is not a `cortex` arm")))?;
            let profile = IntelligenceStrategyProfile::from_value(a.req("profile")?)?;
            let flags = repair_flags(&profile)?;
            for (key, value) in [
                ("max_proposals", flags.max_proposals),
                ("candidates", flags.candidates),
            ] {
                if a.uint(key, 0)? != value {
                    return Err(a.refuse(key, format!("the profile maps to {value}")));
                }
            }
            a.finish()?;
            Ok(ArmRecord {
                arm,
                profile,
                flags,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let generator = o.string("generator", 1)?;
    let direct_generator = match o.req("direct_generator")? {
        Value::Null => None,
        v => Some(string(ROWS_K, &o.at("direct_generator"), v, 1)?),
    };
    let unique = ArrayRule {
        min_items: 1,
        unique: true,
        contains: None,
    };
    let tasks = o.strings("tasks", unique)?;
    if o.strings("task_digests", ArrayRule::ANY)?.len() != tasks.len() {
        return Err(o.refuse("task_digests", "one digest per task"));
    }
    for key in [
        "cortex",
        "cortex_leading_args",
        "axon",
        "run_deadline_ms",
        "check_deadline_ms",
        "max_output_bytes",
    ] {
        o.req(key)?;
    }
    let jobs = o.uint("jobs", 1)?;
    o.finish()?;
    Ok(Header {
        arms,
        generator,
        direct_generator,
        tasks,
        jobs,
    })
}

/// A rows file as read: the header as written and as read, and the rows.
struct Kept {
    header: Value,
    read: Header,
    rows: Vec<Measurement>,
    /// The bytes through the last newline. A last line without its newline
    /// was cut by an end mid-write: it is not a row.
    complete: usize,
}

fn parse_rows(path: &Path, text: &str) -> Result<Kept> {
    let line = |n: usize| format!("{ROWS_FILE}:{n}");
    let complete = text.rfind('\n').map_or(0, |i| i + 1);
    let mut lines = text[..complete].lines();
    let first = lines.next().ok_or_else(|| {
        refuse(
            line(1),
            format!("{}: no complete header line", path.display()),
        )
    })?;
    let header = axon_canonical::parse_value(first).map_err(|e| refuse(line(1), e.to_string()))?;
    let read = read_header(&header).map_err(|e| refuse(line(1), e.to_string()))?;
    let rows = lines
        .enumerate()
        .map(|(i, text)| Measurement::parse(text).map_err(|e| refuse(line(i + 2), e.to_string())))
        .collect::<Result<Vec<_>>>()?;
    Ok(Kept {
        header,
        read,
        rows,
        complete,
    })
}

/// The record of a rows file: its rows in run order, and the pairs without
/// one. Refuses a row for a pair the header does not name, and a second row
/// for a pair.
fn record(kept: Kept) -> Result<BenchRun> {
    let Kept { read, rows, .. } = kept;
    let mut arms: Vec<&'static str> = read.arms.iter().map(|a| a.arm).collect();
    if read.direct_generator.is_some() {
        arms.push(ARM_DIRECT_NATIVE);
    }
    let mut slots: Vec<Option<Measurement>> = vec![None; read.tasks.len() * arms.len()];
    for (i, row) in rows.into_iter().enumerate() {
        let at = format!("{ROWS_FILE}:{}", i + 2);
        let task = read.tasks.iter().position(|t| *t == row.task);
        let arm = arms.iter().position(|a| *a == row.arm);
        let (Some(task), Some(arm)) = (task, arm) else {
            return Err(refuse(
                at,
                format!(
                    "task {:?} under arm {:?} is not a pair of the run",
                    row.task, row.arm
                ),
            ));
        };
        let slot = &mut slots[task * arms.len() + arm];
        if slot.is_some() {
            return Err(refuse(
                at,
                format!(
                    "a second row for task {:?} under arm {:?}",
                    row.task, row.arm
                ),
            ));
        }
        *slot = Some(row);
    }
    let total = slots.len();
    let (mut found, mut missing) = (Vec::with_capacity(total), Vec::new());
    for (i, slot) in slots.into_iter().enumerate() {
        match slot {
            Some(row) => found.push(row),
            None => missing.push((
                read.tasks[i / arms.len()].clone(),
                arms[i % arms.len()].to_string(),
            )),
        }
    }
    let mut limitations = Vec::new();
    if !missing.is_empty() {
        limitations.push(format!(
            "{INCOMPLETE} {} of {total} rows missing",
            missing.len()
        ));
    }
    if read.jobs > 1 {
        limitations.push(format!(
            "{LATENCY_NOT_CLAIMED} concurrent jobs {}",
            read.jobs
        ));
    }
    limitations.sort();
    Ok(BenchRun {
        arms: read.arms,
        generator: read.generator,
        direct_generator: read.direct_generator,
        tasks: read.tasks,
        rows: found,
        missing,
        limitations,
    })
}

/// The record of the run kept in `<out_dir>/rows.jsonl`, as [`bench()`]
/// returns it when the run ends: for a run that ended any other way (a crash,
/// `SIGKILL`, a client that gave up), the rows it finished, the pairs it did
/// not in [`BenchRun::missing`], and [`INCOMPLETE`] among its limitations.
/// A last line cut mid-write is not a row. Takes no lock: a run still going
/// is read as far as it got.
///
/// Refuses a file without a complete header line, a line that is not
/// canonical JSON of its kind, a row for a pair the header does not name and
/// a second row for a pair, each with the line named (`rows.jsonl:N`).
pub fn assemble(out_dir: &Path) -> Result<BenchRun> {
    let path = out_dir.join(ROWS_FILE);
    let text = std::fs::read_to_string(&path).map_err(|e| io("read", &path, e))?;
    record(parse_rows(&path, &text)?)
}

fn lock(file: &File, path: &Path) -> Result<()> {
    file.try_lock().map_err(|e| match e {
        TryLockError::WouldBlock => refuse(
            "out_dir",
            format!("{}: another bench is writing this run", path.display()),
        ),
        TryLockError::Error(e) => io("lock", path, e),
    })
}

/// The rows file of a new run: created (it must not exist yet), locked, and
/// its header written and synced with the directory entry.
fn create_rows(path: &Path, header: &Value) -> Result<File> {
    let mut file = OpenOptions::new()
        .append(true)
        .create_new(true)
        .open(path)
        .map_err(|e| io("create", path, e))?;
    lock(&file, path)?;
    let mut line = axon_canonical::canonical_bytes(header)?;
    line.push(b'\n');
    file.write_all(&line)
        .and_then(|()| file.sync_all())
        .map_err(|e| io("write", path, e))?;
    if let Some(dir) = path.parent() {
        File::open(dir)
            .and_then(|d| d.sync_all())
            .map_err(|e| io("sync", dir, e))?;
    }
    Ok(file)
}

/// The rows file of a run to resume, locked, with a last line cut mid-write
/// dropped, and the rows it already holds. Refuses a missing file
/// and one whose header differs from this run's, naming the first header
/// field that differs.
fn resume_rows(path: &Path, header: &Value) -> Result<(File, Vec<Measurement>)> {
    let mut file = match OpenOptions::new().read(true).append(true).open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(refuse(
                "resume",
                format!("{}: no run to resume", path.display()),
            ))
        }
        Err(e) => return Err(io("open", path, e)),
    };
    lock(&file, path)?;
    let mut text = String::new();
    file.read_to_string(&mut text)
        .map_err(|e| io("read", path, e))?;
    let kept = parse_rows(path, &text)?;
    if kept.header != *header {
        let field = HEADER_FIELDS
            .into_iter()
            .find(|key| kept.header.get(key) != header.get(key))
            .unwrap_or("schema");
        return Err(refuse(
            field,
            format!(
                "{} records another {field}: a resumed run is the run it records",
                path.display()
            ),
        ));
    }
    if kept.complete < text.len() {
        file.set_len(kept.complete as u64)
            .and_then(|()| file.sync_all())
            .map_err(|e| io("truncate", path, e))?;
    }
    let done = record(kept)?.rows;
    Ok((file, done))
}

/// `Ok` for a removal that succeeded or found nothing to remove.
fn removed(result: std::io::Result<()>, path: &Path) -> Result<()> {
    match result {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(io("remove", path, e)),
        _ => Ok(()),
    }
}

/// Removes what a unit that ran without finishing left in the output
/// directory: its copy, and its kept report, prompt and response.
fn clear_unit(out_dir: &Path, task: &str, arm: &str) -> Result<()> {
    let dir = out_dir.join(arm);
    let copy = dir.join(task);
    removed(std::fs::remove_dir_all(&copy), &copy)?;
    for suffix in [
        RAW_REPORT_SUFFIX,
        DIRECT_PROMPT_SUFFIX,
        DIRECT_RESPONSE_SUFFIX,
    ] {
        let kept = dir.join(format!("{task}{suffix}"));
        removed(std::fs::remove_file(&kept), &kept)?;
    }
    Ok(())
}

// ── The run ─────────────────────────────────────────────────────────────────

/// What a unit runs: a `cortex` arm, or the direct native arm's program.
#[derive(Clone, Copy)]
enum Of<'a> {
    Cortex(&'a ArmRecord),
    Direct(&'a Path),
}

/// One (task, arm) pair of a run.
struct Unit<'a> {
    task: &'a BenchTask,
    of: Of<'a>,
}

impl Unit<'_> {
    fn arm(&self) -> &'static str {
        match self.of {
            Of::Cortex(record) => record.arm,
            Of::Direct(_) => ARM_DIRECT_NATIVE,
        }
    }
}

/// Runs `units` through `run` and hands each row to `keep`, at most `jobs`
/// at once, each worker taking the next unit in order while `go` says so;
/// once it does not, no further unit starts. One job runs them one after
/// another on this thread. The first error, in unit order, among those that
/// occurred is returned; no unit starts after one.
fn run_units(
    units: &[Unit<'_>],
    jobs: usize,
    go: &(dyn Fn() -> bool + Sync),
    run: &(dyn Fn(&Unit<'_>) -> Result<Measurement> + Sync),
    keep: &(dyn Fn(&Measurement) -> Result<()> + Sync),
) -> Result<()> {
    if jobs <= 1 {
        for unit in units {
            if !go() {
                break;
            }
            keep(&run(unit)?)?;
        }
        return Ok(());
    }
    let next = AtomicUsize::new(0);
    let stopped = AtomicBool::new(false);
    let failure: Mutex<Option<(usize, ForgeError)>> = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..jobs.min(units.len()) {
            scope.spawn(|| loop {
                if stopped.load(Ordering::SeqCst)
                    || failure
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .is_some()
                {
                    break;
                }
                if !go() {
                    stopped.store(true, Ordering::SeqCst);
                    break;
                }
                let i = next.fetch_add(1, Ordering::SeqCst);
                let Some(unit) = units.get(i) else {
                    break;
                };
                if let Err(e) = run(unit).and_then(|row| keep(&row)) {
                    let mut first = failure.lock().unwrap_or_else(PoisonError::into_inner);
                    if first.as_ref().is_none_or(|(at, _)| i < *at) {
                        *first = Some((i, e));
                    }
                    break;
                }
            });
        }
    });
    match failure.into_inner().unwrap_or_else(PoisonError::into_inner) {
        Some((_, e)) => Err(e),
        None => Ok(()),
    }
}

/// Run every task under the `cortex` arms (baseline, the supplied profile,
/// and the salvage arm when [`BenchConfig::salvage_arm`] asks for it), and
/// under the direct native arm when [`BenchConfig::direct_generator`] names
/// one, and return one row per task and arm: the record [`assemble`] builds
/// from the rows file once every unit has ended.
///
/// Refuses, naming the field, before anything runs: a profile outside the
/// closed mapping ([`repair_flags`]); a `generator` that is not `none`,
/// `literal:`, `cmd:` or `ai:`; a `direct_generator` that is not `cmd:` and
/// an absolute path; a `cortex`, `axon` or `out_dir` that is not absolute; a
/// zero deadline; zero jobs; no task; two tasks of one name. A new run
/// refuses an output directory that holds a rows file (an `Io` error); a
/// resumed run refuses one without it, one another bench holds, and one
/// whose header differs from this run's, naming the first differing header
/// field (`generator`, `arms`, `tasks`, `task_digests`, `jobs`, ...). A copy
/// directory that already exists is an error when its run is reached; a
/// resumed run first removes what its unfinished pairs left.
///
/// Each `cortex` child gets `repair --workspace <copy> --file <file> --check
/// <hidden> --axon <axon> --ranker spectrum --audit off --write-prefix <file>
/// --max-proposals N --candidates M --generator <spec> --json`; the direct
/// program gets no argument and [`direct_prompt`] on its stdin. Every child
/// has an environment without [`REMOVED_ENV`] unless the generator is `ai:`.
/// The salvage arm's `cortex` children have [`SALVAGE_ENV`] set to `1`; every
/// other `cortex` child and the direct program have it removed. With
/// [`BenchConfig::stop_before`] the record returned may lack pairs: no unit
/// started whose projected end passed that time (see the module docs).
pub fn bench(
    runner: &(dyn ProcRunner + Sync),
    profile: &IntelligenceStrategyProfile,
    tasks: &[BenchTask],
    config: &BenchConfig,
) -> Result<BenchRun> {
    let baseline = baseline_profile(profile)?;
    let supplied = repair_flags(profile)?;
    let mut arms = vec![
        ArmRecord {
            arm: ARM_BASELINE,
            flags: repair_flags(&baseline)?,
            profile: baseline,
        },
        ArmRecord {
            arm: ARM_FIXED_STRATEGY,
            flags: supplied,
            profile: profile.clone(),
        },
    ];
    if config.salvage_arm {
        arms.push(ArmRecord {
            arm: ARM_SALVAGE,
            flags: supplied,
            profile: profile.clone(),
        });
    }
    let family = generator_family(&config.generator).ok_or_else(|| {
        refuse(
            "generator",
            format!(
                "{:?} is not `none`, `literal:BODY`, `cmd:PATH` or `ai:MODEL`",
                config.generator
            ),
        )
    })?;
    for (field, path) in [
        ("cortex", &config.cortex),
        ("axon", &config.axon),
        ("out_dir", &config.out_dir),
    ] {
        if !path.is_absolute() {
            return Err(refuse(
                field,
                format!("{}: an absolute path is required", path.display()),
            ));
        }
    }
    for (field, deadline) in [
        ("run_deadline", config.run_deadline),
        ("check_deadline", config.check_deadline),
    ] {
        if deadline.is_zero() {
            return Err(refuse(field, "zero"));
        }
    }
    if config.jobs == 0 {
        return Err(refuse("jobs", "zero"));
    }
    let direct = match &config.direct_generator {
        None => None,
        Some(spec) => match spec.strip_prefix("cmd:").map(Path::new) {
            Some(path) if path.is_absolute() => Some(path),
            _ => {
                return Err(refuse(
                    "direct_generator",
                    format!("{spec:?} is not `cmd:` and an absolute path"),
                ))
            }
        },
    };
    if tasks.is_empty() {
        return Err(refuse("tasks", "no task"));
    }
    for (n, task) in tasks.iter().enumerate() {
        if !is_name(&task.name) {
            return Err(refuse(format!("tasks[{n}].name"), "not `[A-Za-z0-9._-]+`"));
        }
        if tasks[..n].iter().any(|earlier| earlier.name == task.name) {
            return Err(refuse(
                format!("tasks[{n}].name"),
                format!("duplicate task name {:?}", task.name),
            ));
        }
    }

    let mut limitations =
        vec!["plain child processes: no CX-13 isolation and no execution receipt".to_string()];
    if family != "ai" {
        limitations.push(mock_limitation(MockPart::Generator, family));
    }
    if !config.cortex_leading_args.is_empty() {
        limitations.push(mock_limitation(
            MockPart::Executor,
            &format!(
                "{} with leading arguments stands in for cortex",
                config.cortex.display()
            ),
        ));
    }
    let direct_limitations: Vec<String> = config
        .direct_generator
        .iter()
        .map(|spec| {
            format!(
                "direct_native: `{spec}` called once per task with the file (hidden check cut \
                 out) and no cortex; that it reaches the model `{}` names is the operator's \
                 statement",
                config.generator
            )
        })
        .collect();
    let direct_limitations = [limitations.clone(), direct_limitations].concat();

    let header = rows_header(&arms, tasks, config)?;
    let rows_path = config.out_dir.join(ROWS_FILE);
    let (file, kept) = if config.resume {
        resume_rows(&rows_path, &header)?
    } else {
        std::fs::create_dir_all(&config.out_dir).map_err(|e| io("create", &config.out_dir, e))?;
        (create_rows(&rows_path, &header)?, Vec::new())
    };
    let dirs = arms
        .iter()
        .map(|a| a.arm)
        .chain(direct.map(|_| ARM_DIRECT_NATIVE));
    for arm in dirs {
        let dir = config.out_dir.join(arm);
        std::fs::create_dir_all(&dir).map_err(|e| io("create", &dir, e))?;
    }
    let units: Vec<Unit<'_>> = tasks
        .iter()
        .flat_map(|task| {
            arms.iter()
                .map(Of::Cortex)
                .chain(direct.map(Of::Direct))
                .map(move |of| Unit { task, of })
        })
        .filter(|unit| {
            !kept
                .iter()
                .any(|row| row.task == unit.task.name && row.arm == unit.arm())
        })
        .collect();
    if config.resume {
        for unit in &units {
            clear_unit(&config.out_dir, &unit.task.name, unit.arm())?;
        }
    }

    let file = Mutex::new(file);
    // The wall time and count of the rows so far, resumed ones included: the
    // pace `stop_before` projects from.
    let pace = Mutex::new(kept.iter().fold((0u64, 0u64), |(sum, n), r| {
        (sum.saturating_add(r.wall_ms), n + 1)
    }));
    let go = || {
        let Some(stop) = config.stop_before else {
            return true;
        };
        let (sum, n) = *pace.lock().unwrap_or_else(PoisonError::into_inner);
        let mean = Duration::from_millis(sum.checked_div(n).unwrap_or(0));
        SystemTime::now()
            .checked_add(mean)
            .is_some_and(|end| end <= stop)
    };
    let run = |unit: &Unit<'_>| match unit.of {
        Of::Cortex(record) => {
            let arm = Arm {
                record,
                limitations: &limitations,
            };
            run_one(runner, unit.task, &arm, config)
        }
        Of::Direct(program) => run_direct(runner, unit.task, program, &direct_limitations, config),
    };
    let keep = |row: &Measurement| -> Result<()> {
        let mut line = row.canonical_bytes()?;
        line.push(b'\n');
        let mut file = file.lock().unwrap_or_else(PoisonError::into_inner);
        file.write_all(&line)
            .and_then(|()| file.sync_data())
            .map_err(|e| io("append", &rows_path, e))?;
        let mut pace = pace.lock().unwrap_or_else(PoisonError::into_inner);
        *pace = (pace.0.saturating_add(row.wall_ms), pace.1 + 1);
        Ok(())
    };
    run_units(&units, config.jobs, &go, &run, &keep)?;
    // The lock goes with the file.
    drop(file);
    assemble(&config.out_dir)
}
