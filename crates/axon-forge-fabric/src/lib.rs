//! Forge Intelligence over Compute Fabric: the execution receipt Forge cites.
//!
//! [`FabricRunner`] implements the Forge process trait
//! ([`axon_forge_intel::proc::ProcRunner`]) by submitting a **registered
//! check** through Compute Fabric ([`axon_fabric::submit`]). The outcome's
//! `execution_receipt_ref` is the content reference of the
//! `acf-execution-receipt/1` Fabric recorded for the run: the CX-13 seam of
//! the Forge Intelligence profile (spec row FI-97, receipt half).
//!
//! # What this crate holds, and what it does not
//!
//! It is an adapter and holds no authority. Every identity it sends is the
//! caller's configuration ([`FabricConfig`]): the check registry and the check
//! id, the grant registry, the grant and the principal, the authority epoch
//! source and the expected epoch, the governing policy digest, the task and
//! the trial. It derives two values, both with the recipes Fabric re-derives
//! them with: the executable digest of the registry entry and the
//! WorkspaceVersion reference of the file the check judges.
//!
//! It issues no receipt (Fabric does), mints no CX-32 evidence identity (an
//! evidence payload is still built only under a reference the caller
//! supplies, see `axon_forge_intel::attach::evidence_payload`), and changes
//! nothing about what Fabric accepts.
//!
//! # Rules
//!
//! * **Registered checks only.** The request's `program` must be, exactly as
//!   spelled, the path the caller's check registry holds for
//!   [`FabricConfig::check_id`]. Any other program is refused. This crate
//!   contains no route to a plain child process, so there is nothing to fall
//!   back to.
//! * **Nothing is trimmed.** A request Fabric cannot carry (environment
//!   changes, standard input, arguments other than `[file]` or
//!   `[file, filter]`, a file outside the working directory) is refused
//!   whole.
//! * **A refusal is never a pass and cites no receipt.** A refusal by this
//!   crate, a refusal by Fabric, and a receipt that records no verdict all end
//!   as [`ProcEnd::SpawnFailed`]; a timeout ends as [`ProcEnd::TimedOut`].
//!   Only a receipt of this call's own launch whose verification is `passed`
//!   ends as exit code 0.
//! * **A receipt is cited only for a launch this call made.** A replayed
//!   operation and a refusal Fabric journalled without launching (`denied`,
//!   `unsupported`) carry no receipt reference.
//! * **A receipt does not state isolation.** A run is reported as
//!   hardware-isolated only when the configuration required it *and* the
//!   receipt names a Fabric backend that is ([`hardware_isolated`]). The
//!   process-scoped interpreter backend isolates nothing, so an observation
//!   built on its receipt stays at evidence class E2 under the Forge payload
//!   rule (`axon_forge_intel::attach::Observation::capped`). The
//!   hardware-isolated profile (`linux-microvm-protected`) serves operator
//!   suites (`check:<id>`) with a named test over a published
//!   `WorkspaceVersion`, submitted via [`FabricRunner::run_operator_suite`]
//!   and [`FabricSuiteCheckRunner`].
//!
//! # Mapping
//!
//! | process request | Fabric |
//! |---|---|
//! | `program` | must equal the registered path of `check_id` |
//! | `args` | `argv`: `[file]` or `[file, filter]`, data only |
//! | `cwd` | the directory `file` is read from (else the configured workspace) |
//! | `deadline` | `limits.wall_time_ms`, never above the configured limit |
//! | `max_output_bytes` | `limits.output_bytes`, never above the configured limit |
//! | `cancel` | checked before submission; a submitted check runs to its limit |
//!
//! The outcome's standard output is the check report Fabric parsed, as JSON;
//! its standard error is Fabric's reason text, when there is one.

use std::path::{Component, Path};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use axon_fabric::psv::EvidenceClass as FabricEvidenceClass;
use axon_fabric::{Submission, SubmitConfig};
use axon_forge_intel::contracts::ExecutionStatus;
use axon_forge_intel::proc::{CancelToken, ProcEnd, ProcOutcome, ProcRequest, ProcRunner};
use axon_forge_intel::verify::{Candidate, CheckOutcome, CheckRunner, CheckVerdict, PlannedCheck};
use axon_loop_contracts::{
    ExecutionReceipt, JobKind, Limits, Os, ReceiptStatus, ReceiptVerification, Required,
};
use serde_json::{json, Map, Value};

pub mod snapshot;
pub use snapshot::{
    FirecrackerSnapshotPool, MicroVmSnapshotManifest, SnapshotRestorePlan, PROTECTED_PROFILE,
};

/// The name of this seam in an observation's details.
pub const SEAM: &str = "axon-fabric";

/// Everything a [`FabricRunner`] sends or relies on. All of it is supplied by
/// the caller; nothing here is minted or defaulted by this crate.
#[derive(Debug, Clone)]
pub struct FabricConfig {
    /// Fabric's operator configuration: the journal, the check registry, the
    /// grant registry, the authority epoch source and the epoch the caller was
    /// authorized under, the state directory, the scope budget and the
    /// backends this host offers.
    pub submit: SubmitConfig,
    /// The id, in `submit.registry`, of the one check this runner submits.
    pub check_id: String,
    /// Who the check runs as. Fabric resolves `grant_ref` for this principal.
    pub principal_ref: String,
    /// The operator grant the check runs under.
    pub grant_ref: String,
    /// The `acf1:` digest of the governing policy. Fabric refuses the all-zero
    /// placeholder.
    pub policy_digest: String,
    /// What the backend must be. Fabric selects a backend by what it is and
    /// refuses a combination it does not offer.
    pub required: Required,
    /// Resource limits of one run. `wall_time_ms` and `output_bytes` are
    /// ceilings on what a request may ask for.
    pub limits: Limits,
    /// The task every operation of this runner belongs to.
    pub task_id: String,
    /// The trial every operation of this runner belongs to.
    pub trial_id: String,
    /// Operation ids are `<operation_prefix>-<n>`, `n` counting this runner's
    /// submissions from 1. The caller keeps the prefix unique per journal: an
    /// id the journal already holds is replayed by Fabric, and a replay is not
    /// a run.
    pub operation_prefix: String,
}

/// How one request ended under Fabric.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FabricEnd {
    /// Fabric launched the check and recorded `completed` / `passed`.
    Passed,
    /// Fabric launched the check and recorded `completed` / `failed`.
    Failed,
    /// Fabric launched the check and recorded `timed_out`.
    TimedOut,
    /// Cancellation was requested before submission.
    Cancelled,
    /// This crate refused the request; nothing reached Fabric.
    NotSubmitted {
        /// Why.
        reason: String,
    },
    /// Fabric refused the request with an error.
    Refused {
        /// Fabric's name for the refusal (`SubmitError::kind`).
        kind: &'static str,
        /// Fabric's message.
        reason: String,
    },
    /// Fabric answered with a receipt that carries no verdict about this
    /// call's run: not launched (`denied`, `unsupported`), replayed, or
    /// launched without a `passed` / `failed` verification.
    NoVerdict {
        /// The receipt's status.
        status: ReceiptStatus,
        /// Why there is no verdict.
        reason: String,
    },
}

impl FabricEnd {
    /// The name used in an observation's details.
    pub fn as_str(&self) -> &'static str {
        match self {
            FabricEnd::Passed => "passed",
            FabricEnd::Failed => "failed",
            FabricEnd::TimedOut => "timed_out",
            FabricEnd::Cancelled => "cancelled",
            FabricEnd::NotSubmitted { .. } => "not_submitted",
            FabricEnd::Refused { .. } => "refused",
            FabricEnd::NoVerdict { .. } => "no_verdict",
        }
    }
}

/// One request's run with everything Fabric answered.
#[derive(Debug, Clone)]
pub struct FabricRun {
    /// How the request ended.
    pub end: FabricEnd,
    /// The same end as a process outcome. `execution_receipt_ref` is set
    /// exactly when Fabric launched the check in this call.
    pub outcome: ProcOutcome,
    /// The operation id sent to Fabric; `None` when nothing was submitted.
    pub operation_id: Option<String>,
    /// Fabric's answer, when it answered with a receipt.
    pub submission: Option<Submission>,
    /// Whether this call's launch was hardware-isolated: `outcome` cites a
    /// receipt and [`hardware_isolated`] holds for it. `false` for every end
    /// without a launch.
    pub hardware_isolated: bool,
}

/// Whether a run under `required` that ended with `receipt` was
/// hardware-isolated: the caller required hardware isolation and the receipt
/// names a Fabric backend profile that is hardware-isolated. Neither half is
/// enough alone, and a profile Fabric does not list is not isolated.
pub fn hardware_isolated(required: &Required, receipt: &ExecutionReceipt) -> bool {
    required.hardware_isolation
        && axon_fabric::backend::ALL.iter().any(|profile| {
            profile.hardware_isolation && profile.id == receipt.backend_profile_ref.as_str()
        })
}

/// An operator-registered check suite (`check:<suite_id>`) judging a published
/// `WorkspaceVersion` under Compute Fabric.
///
/// Unlike [`ProcRequest`], which names a single candidate file and can only
/// execute on a process-scoped backend (capped at E2), an operator suite over a
/// published `WorkspaceVersion` with a named test filter satisfies Compute
/// Fabric's PSV-6 contract for `linux-microvm-protected` and can legally yield
/// hardware-isolated receipts (E3/E4) when a qualified Linux microVM backend is
/// configured and executes the suite.
#[derive(Debug, Clone)]
pub struct OperatorSuiteRequest {
    /// Suite id registered in the operator check registry (without the `check:` prefix).
    pub suite_id: String,
    /// Optional test filter (`argv[1]`). Mandatory when `required.hardware_isolation`
    /// and `required.os == Os::Linux` (`linux-microvm-protected` PSV-6 rule).
    pub test_filter: Option<String>,
    /// Published `WorkspaceVersion` reference (`acf1:...`) in Fabric's workspace store.
    pub workspace_version_ref: String,
    /// Per-run wall-time ceiling (clamped to `FabricConfig::limits.wall_time_ms`).
    pub deadline: Duration,
    /// Per-run output byte ceiling (clamped to `FabricConfig::limits.output_bytes`).
    pub max_output_bytes: usize,
    /// Optional pre-submission cancellation token.
    pub cancel: Option<CancelToken>,
}

impl OperatorSuiteRequest {
    /// Create a request for `suite_id` judging `workspace_version_ref`.
    pub fn new(
        suite_id: impl Into<String>,
        workspace_version_ref: impl Into<String>,
        deadline: Duration,
    ) -> Self {
        Self {
            suite_id: suite_id.into(),
            test_filter: None,
            workspace_version_ref: workspace_version_ref.into(),
            deadline,
            max_output_bytes: 1024 * 1024,
            cancel: None,
        }
    }

    /// Pin a named test inside the operator suite (required for `linux-microvm-protected`).
    pub fn with_filter(mut self, filter: impl Into<String>) -> Self {
        self.test_filter = Some(filter.into());
        self
    }

    /// Override the maximum output byte ceiling.
    pub fn with_max_output(mut self, bytes: usize) -> Self {
        self.max_output_bytes = bytes;
        self
    }

    /// Attach a pre-submission cancellation token.
    pub fn with_cancel(mut self, cancel: CancelToken) -> Self {
        self.cancel = Some(cancel);
        self
    }
}

/// A process runner that runs a registered check under Compute Fabric.
#[derive(Debug)]
pub struct FabricRunner {
    config: FabricConfig,
    submitted: AtomicU64,
}

/// What a request resolved to before submission.
struct Resolved<'a> {
    /// The directory the judged file is read from.
    workspace: &'a Path,
    executable_digest: String,
    workspace_version_ref: String,
}

impl FabricRunner {
    /// A runner over the caller's configuration.
    pub fn new(config: FabricConfig) -> Self {
        FabricRunner {
            config,
            submitted: AtomicU64::new(0),
        }
    }

    /// The configuration this runner was given.
    pub fn config(&self) -> &FabricConfig {
        &self.config
    }

    /// Run `request` under Fabric and return the outcome with Fabric's answer.
    /// Blocks until Fabric has recorded the operation's end.
    pub fn run_recorded(&self, request: &ProcRequest) -> FabricRun {
        if request
            .cancel
            .as_ref()
            .is_some_and(CancelToken::is_cancelled)
        {
            return FabricRun {
                end: FabricEnd::Cancelled,
                outcome: ProcOutcome::ended(ProcEnd::Cancelled),
                operation_id: None,
                submission: None,
                hardware_isolated: false,
            };
        }
        let resolved = match self.resolve(request) {
            Ok(resolved) => resolved,
            Err(reason) => {
                return FabricRun {
                    outcome: ProcOutcome::ended(ProcEnd::SpawnFailed(format!(
                        "not submitted to Fabric: {reason}"
                    ))),
                    end: FabricEnd::NotSubmitted { reason },
                    operation_id: None,
                    submission: None,
                    hardware_isolated: false,
                }
            }
        };

        let config = &self.config;
        let n = self.submitted.fetch_add(1, Ordering::Relaxed) + 1;
        let operation_id = format!("{}-{n}", config.operation_prefix);
        let deadline_ms = u64::try_from(request.deadline.as_millis()).unwrap_or(u64::MAX);
        let output_bytes = u64::try_from(request.max_output_bytes).unwrap_or(u64::MAX);
        let limits = Limits {
            wall_time_ms: config.limits.wall_time_ms.min(deadline_ms).max(1),
            output_bytes: config.limits.output_bytes.min(output_bytes).max(1),
            ..config.limits.clone()
        };
        let body = json!({
            "schema": "acf-compute-request/1",
            "operation_id": operation_id,
            "task_id": config.task_id,
            "trial_id": config.trial_id,
            "attempt_id": format!("attempt-{n}"),
            "principal_ref": config.principal_ref,
            "grant_ref": config.grant_ref,
            "approval_ref": null,
            "job_kind": JobKind::RegisteredCheck,
            "registered_executable_ref": config.check_id,
            "executable_digest": resolved.executable_digest,
            "workspace_version_ref": resolved.workspace_version_ref,
            "semantic_state_ref": null,
            "policy_digest": config.policy_digest,
            "required": config.required,
            "limits": limits,
            "argv": request.args,
            "result_schema_ref": "cortex-check-report/1",
        });

        // The file is read from the request's working directory. Fabric copies
        // it into its store and judges the copy under the reference above.
        let moved;
        let submit_config = if resolved.workspace == config.submit.workspace {
            &config.submit
        } else {
            moved = SubmitConfig {
                workspace: resolved.workspace.to_path_buf(),
                ..config.submit.clone()
            };
            &moved
        };
        let started = Instant::now();
        let answer = axon_fabric::submit(&body.to_string(), submit_config);
        let elapsed = started.elapsed();

        let submission = match answer {
            Ok(submission) => submission,
            Err(error) => {
                let kind = error.kind();
                let reason = error.to_string();
                return FabricRun {
                    outcome: ProcOutcome::ended(ProcEnd::SpawnFailed(format!(
                        "Fabric refused the request ({kind}): {reason}"
                    )))
                    .with_elapsed(elapsed),
                    end: FabricEnd::Refused { kind, reason },
                    operation_id: Some(operation_id),
                    submission: None,
                    hardware_isolated: false,
                };
            }
        };

        let (end, proc_end, receipt_ref) =
            judge(&submission, &operation_id, &resolved.workspace_version_ref);
        let mut outcome = ProcOutcome::ended(proc_end).with_elapsed(elapsed);
        if receipt_ref.is_some() {
            if let Some(report) = &submission.check_report {
                outcome.stdout = report.to_string().into_bytes();
            }
        }
        if let Some(reason) = &submission.reason {
            outcome.stderr = reason.clone().into_bytes();
        }
        for stream in [&mut outcome.stdout, &mut outcome.stderr] {
            if stream.len() > request.max_output_bytes {
                stream.truncate(request.max_output_bytes);
                outcome.output_truncated = true;
            }
        }
        let hardware_isolated =
            receipt_ref.is_some() && hardware_isolated(&config.required, &submission.receipt);
        outcome.execution_receipt_ref = receipt_ref;
        FabricRun {
            end,
            outcome,
            operation_id: Some(operation_id),
            submission: Some(submission),
            hardware_isolated,
        }
    }

    /// Check that `request` names the registered check and is something
    /// Fabric can carry whole. Reads the judged file; runs nothing.
    fn resolve<'a>(&'a self, request: &'a ProcRequest) -> Result<Resolved<'a>, String> {
        let config = &self.config;
        let entry = config
            .submit
            .registry
            .get(&config.check_id)
            .map_err(|e| e.to_string())?;
        if request.program != entry.path {
            return Err(format!(
                "program {} is not the registered check `{}` ({}); only a registered check runs \
                 under Fabric",
                request.program.display(),
                config.check_id,
                entry.path.display()
            ));
        }
        if !request.env_remove.is_empty() || !request.env_set.is_empty() {
            return Err(
                "a registered check runs in the environment Fabric builds; the request's \
                 environment changes cannot be carried"
                    .into(),
            );
        }
        if request.stdin.is_some() {
            return Err(
                "a registered check takes no standard input from the request; Fabric owns it"
                    .into(),
            );
        }
        let file = match request.args.as_slice() {
            [file] | [file, _] => file.as_str(),
            _ => {
                return Err(format!(
                    "the arguments of a registered check must be [file] or [file, filter], got \
                     {} argument(s)",
                    request.args.len()
                ))
            }
        };
        if file.starts_with("check:") {
            return Err(format!(
                "{file:?}: an operator suite (`check:<id>`) judges a published WorkspaceVersion, \
                 which a process request cannot name"
            ));
        }
        let path = Path::new(file);
        if file.is_empty() || !path.components().all(|c| matches!(c, Component::Normal(_))) {
            return Err(format!(
                "argument file {file:?} must be a plain relative path inside the working directory"
            ));
        }
        let workspace = request
            .cwd
            .as_deref()
            .unwrap_or(config.submit.workspace.as_path());
        let bytes =
            std::fs::read(workspace.join(path)).map_err(|e| format!("cannot read {file}: {e}"))?;
        Ok(Resolved {
            workspace,
            executable_digest: axon_fabric::submit::executable_digest(&config.check_id, entry)
                .as_str()
                .to_string(),
            workspace_version_ref: axon_workspace_recipe::single_file_workspace_version_ref(
                file, &bytes,
            ),
        })
    }

    /// Run an operator-registered check suite (`check:<suite_id>`) over a
    /// published `WorkspaceVersion` under Compute Fabric.
    ///
    /// When `config.required.hardware_isolation` and `config.required.os == Os::Linux`,
    /// targets `linux-microvm-protected` using the qualified guest interpreter
    /// (`axon_fabric::backend::LINUX_GUEST_AXON_ID`) and enforces a named test filter
    /// (PSV-6). Fails closed if the guest qualification is missing, if Fabric refuses,
    /// or if the resulting receipt does not name a hardware-isolated backend.
    pub fn run_operator_suite(&self, request: &OperatorSuiteRequest) -> FabricRun {
        if request
            .cancel
            .as_ref()
            .is_some_and(CancelToken::is_cancelled)
        {
            return FabricRun {
                end: FabricEnd::Cancelled,
                outcome: ProcOutcome::ended(ProcEnd::Cancelled),
                operation_id: None,
                submission: None,
                hardware_isolated: false,
            };
        }
        let not_submitted = |reason: String| FabricRun {
            outcome: ProcOutcome::ended(ProcEnd::SpawnFailed(format!(
                "not submitted to Fabric: {reason}"
            ))),
            end: FabricEnd::NotSubmitted { reason },
            operation_id: None,
            submission: None,
            hardware_isolated: false,
        };
        if request.suite_id.is_empty()
            || request.suite_id.starts_with("check:")
            || request.suite_id.chars().any(char::is_whitespace)
        {
            return not_submitted(format!(
                "suite_id {:?} must be a non-empty plain identifier without the `check:` prefix",
                request.suite_id
            ));
        }
        if request.workspace_version_ref.is_empty() {
            return not_submitted(
                "workspace_version_ref must name a published WorkspaceVersion".into(),
            );
        }
        let config = &self.config;
        let protected_linux =
            config.required.hardware_isolation && config.required.os == Os::Linux;
        if protected_linux
            && request
                .test_filter
                .as_deref()
                .is_none_or(|f| f.trim().is_empty())
        {
            return not_submitted(
                "linux-microvm-protected runs an operator suite only with a named test filter"
                    .into(),
            );
        }
        let (executable_ref, executable_digest) = if protected_linux {
            let Some(linux) = config.submit.linux.as_ref() else {
                return not_submitted(
                    "hardware_isolation on Linux requires a qualified linux-microvm-protected \
                     backend in SubmitConfig::linux"
                        .into(),
                );
            };
            let q = match linux.qualification() {
                Ok(q) => q,
                Err(e) => {
                    return not_submitted(format!(
                        "linux-microvm-protected qualification invalid: {e}"
                    ))
                }
            };
            (
                axon_fabric::backend::LINUX_GUEST_AXON_ID.to_string(),
                axon_fabric::submit::linux_guest_executable_digest(&q.guest_axon_sha256)
                    .as_str()
                    .to_string(),
            )
        } else {
            let entry = match config.submit.registry.get(&config.check_id) {
                Ok(e) => e,
                Err(e) => return not_submitted(e.to_string()),
            };
            (
                config.check_id.clone(),
                axon_fabric::submit::executable_digest(&config.check_id, entry)
                    .as_str()
                    .to_string(),
            )
        };

        let mut argv = vec![format!("check:{}", request.suite_id)];
        if let Some(filter) = &request.test_filter {
            argv.push(filter.clone());
        }

        let n = self.submitted.fetch_add(1, Ordering::Relaxed) + 1;
        let operation_id = format!("{}-{n}", config.operation_prefix);
        let deadline_ms = u64::try_from(request.deadline.as_millis()).unwrap_or(u64::MAX);
        let output_bytes = u64::try_from(request.max_output_bytes).unwrap_or(u64::MAX);
        let limits = Limits {
            wall_time_ms: config.limits.wall_time_ms.min(deadline_ms).max(1),
            output_bytes: config.limits.output_bytes.min(output_bytes).max(1),
            ..config.limits.clone()
        };
        let body = json!({
            "schema": "acf-compute-request/1",
            "operation_id": operation_id,
            "task_id": config.task_id,
            "trial_id": config.trial_id,
            "attempt_id": format!("attempt-{n}"),
            "principal_ref": config.principal_ref,
            "grant_ref": config.grant_ref,
            "approval_ref": null,
            "job_kind": JobKind::RegisteredCheck,
            "registered_executable_ref": executable_ref,
            "executable_digest": executable_digest,
            "workspace_version_ref": request.workspace_version_ref,
            "semantic_state_ref": null,
            "policy_digest": config.policy_digest,
            "required": config.required,
            "limits": limits,
            "argv": argv,
            "result_schema_ref": "cortex-check-report/1",
        });

        let started = Instant::now();
        let answer = axon_fabric::submit(&body.to_string(), &config.submit);
        let elapsed = started.elapsed();

        let submission = match answer {
            Ok(submission) => submission,
            Err(error) => {
                let kind = error.kind();
                let reason = error.to_string();
                return FabricRun {
                    outcome: ProcOutcome::ended(ProcEnd::SpawnFailed(format!(
                        "Fabric refused the request ({kind}): {reason}"
                    )))
                    .with_elapsed(elapsed),
                    end: FabricEnd::Refused { kind, reason },
                    operation_id: Some(operation_id),
                    submission: None,
                    hardware_isolated: false,
                };
            }
        };

        let (end, proc_end, receipt_ref) =
            judge(&submission, &operation_id, &request.workspace_version_ref);
        let mut outcome = ProcOutcome::ended(proc_end).with_elapsed(elapsed);
        if receipt_ref.is_some() {
            if let Some(report) = &submission.check_report {
                outcome.stdout = report.to_string().into_bytes();
            }
        }
        if let Some(reason) = &submission.reason {
            outcome.stderr = reason.clone().into_bytes();
        }
        for stream in [&mut outcome.stdout, &mut outcome.stderr] {
            if stream.len() > request.max_output_bytes {
                stream.truncate(request.max_output_bytes);
                outcome.output_truncated = true;
            }
        }
        let isolated =
            receipt_ref.is_some() && hardware_isolated(&config.required, &submission.receipt);
        outcome.execution_receipt_ref = receipt_ref;
        FabricRun {
            end,
            outcome,
            operation_id: Some(operation_id),
            submission: Some(submission),
            hardware_isolated: isolated,
        }
    }
}

impl ProcRunner for FabricRunner {
    fn run(&self, request: &ProcRequest) -> ProcOutcome {
        self.run_recorded(request).outcome
    }
}

/// The wire spelling of a contract enum value.
fn wire_name(value: serde_json::Result<Value>) -> String {
    match value {
        Ok(Value::String(name)) => name,
        _ => "unknown".into(),
    }
}

/// Read Fabric's answer: the end, the process end, and the reference of the
/// receipt when Fabric launched the check in this call.
///
/// Fabric's verification decides, never the raw report. A verdict also needs
/// the receipt to bind this operation and the version that was sent, as input
/// and as what the run left behind.
fn judge(
    submission: &Submission,
    operation_id: &str,
    workspace_version_ref: &str,
) -> (FabricEnd, ProcEnd, Option<String>) {
    let receipt = &submission.receipt;
    let no_verdict = |reason: String, receipt_ref: Option<String>| {
        let text = format!(
            "Fabric recorded no verdict (status {}, verification {}): {reason}",
            wire_name(serde_json::to_value(receipt.status)),
            wire_name(serde_json::to_value(receipt.verification)),
        );
        (
            FabricEnd::NoVerdict {
                status: receipt.status,
                reason,
            },
            ProcEnd::SpawnFailed(text),
            receipt_ref,
        )
    };
    let fabric_reason = || {
        submission
            .reason
            .clone()
            .unwrap_or_else(|| "Fabric gave no reason".into())
    };
    if submission.replayed {
        return no_verdict(
            format!(
                "operation {operation_id} is already recorded in Fabric's journal; a replayed \
                 receipt is not a run of this request"
            ),
            None,
        );
    }
    // `ran_under` is set exactly when Fabric reached its launch record.
    if submission.ran_under.is_none() {
        return no_verdict(fabric_reason(), None);
    }
    let receipt_ref = match axon_loop_contracts::digest(receipt) {
        Ok(reference) => reference.as_str().to_string(),
        Err(e) => return no_verdict(format!("the receipt has no content reference: {e}"), None),
    };
    if receipt.status == ReceiptStatus::TimedOut {
        return (FabricEnd::TimedOut, ProcEnd::TimedOut, Some(receipt_ref));
    }
    let binds = receipt.operation_id.as_str() == operation_id
        && receipt.input_workspace_ref.as_str() == workspace_version_ref
        && receipt
            .output_workspace_ref
            .as_ref()
            .is_some_and(|left| left.as_str() == workspace_version_ref);
    match (receipt.status, receipt.verification) {
        (ReceiptStatus::Completed, ReceiptVerification::Passed | ReceiptVerification::Failed)
            if !binds =>
        {
            no_verdict(
                format!(
                    "the receipt does not bind operation {operation_id} and the version \
                     {workspace_version_ref} as input and output"
                ),
                Some(receipt_ref),
            )
        }
        (ReceiptStatus::Completed, ReceiptVerification::Passed)
            if receipt.process_exit_code == Some(0) =>
        {
            (FabricEnd::Passed, ProcEnd::Exited(0), Some(receipt_ref))
        }
        (ReceiptStatus::Completed, ReceiptVerification::Failed) => {
            // The verdict is Fabric's. The process end repeats the recorded
            // exit code and never states one that was not recorded.
            let proc_end = match receipt.process_exit_code {
                Some(code) if code != 0 => ProcEnd::Exited(i32::from(code)),
                other => ProcEnd::SpawnFailed(format!(
                    "Fabric recorded a failed check with process exit code {other:?}"
                )),
            };
            (FabricEnd::Failed, proc_end, Some(receipt_ref))
        }
        _ => no_verdict(fabric_reason(), Some(receipt_ref)),
    }
}

impl FabricRun {
    /// This run as the outcome of a verification check.
    ///
    /// | end | execution status | verdict |
    /// |---|---|---|
    /// | passed | `SUCCESS` | holds |
    /// | failed | `SUCCESS` | violated |
    /// | timed out | `TIMEOUT` | none |
    /// | cancelled | `CANCELLED` | none |
    /// | not submitted, refused before launch, receipt without a launch | `UNSUPPORTED` | none |
    /// | launched without a verdict, Fabric store failure | `ERROR` | none |
    ///
    /// So only `passed` can become a `PASS`; a refusal is `NOT_RUN`.
    pub fn check_outcome(&self) -> CheckOutcome {
        let receipt_ref = self.outcome.execution_receipt_ref.clone();
        let (execution_status, verdict) = match &self.end {
            FabricEnd::Passed => (ExecutionStatus::Success, Some(CheckVerdict::Holds)),
            FabricEnd::Failed => (ExecutionStatus::Success, Some(CheckVerdict::Violated)),
            FabricEnd::TimedOut => (ExecutionStatus::Timeout, None),
            FabricEnd::Cancelled => (ExecutionStatus::Cancelled, None),
            FabricEnd::NotSubmitted { .. } => (ExecutionStatus::Unsupported, None),
            // A journal or store failure can follow a launch, so it is not
            // reported as "not run". Every other refusal precedes the launch.
            FabricEnd::Refused {
                kind: "journal" | "workspace",
                ..
            } => (ExecutionStatus::Error, None),
            FabricEnd::Refused { .. } => (ExecutionStatus::Unsupported, None),
            FabricEnd::NoVerdict { .. } if receipt_ref.is_some() => (ExecutionStatus::Error, None),
            FabricEnd::NoVerdict { .. } => (ExecutionStatus::Unsupported, None),
        };

        let mut details = Map::new();
        details.insert("seam".into(), SEAM.into());
        details.insert("end".into(), self.end.as_str().into());
        match &self.end {
            FabricEnd::NotSubmitted { reason } | FabricEnd::NoVerdict { reason, .. } => {
                details.insert("reason".into(), reason.as_str().into());
            }
            FabricEnd::Refused { kind, reason } => {
                details.insert("refusal_kind".into(), (*kind).into());
                details.insert("reason".into(), reason.as_str().into());
            }
            _ => {}
        }
        if let Some(operation_id) = &self.operation_id {
            details.insert("operation_id".into(), operation_id.as_str().into());
        }
        if let Some(submission) = &self.submission {
            let receipt = &submission.receipt;
            details.insert(
                "receipt_status".into(),
                wire_name(serde_json::to_value(receipt.status)).into(),
            );
            details.insert(
                "receipt_verification".into(),
                wire_name(serde_json::to_value(receipt.verification)).into(),
            );
            details.insert("replayed".into(), submission.replayed.into());
            details.insert("hardware_isolated".into(), self.hardware_isolated.into());
            if let Some(backend) = submission.backend {
                details.insert("backend".into(), backend.into());
            }
            // Fabric's own label for the receipt, reported as Fabric states
            // it. It is not a Forge evidence class and is not read as one.
            if let Some(class) = FabricEvidenceClass::of_receipt(receipt) {
                details.insert("fabric_evidence_class".into(), class.as_str().into());
            }
        }
        CheckOutcome {
            execution_status,
            verdict,
            details,
            execution_receipt_ref: receipt_ref,
            execution_hardware_isolated: self.hardware_isolated,
        }
    }
}

/// A [`CheckRunner`] for the verification engine: each planned check on each
/// candidate is the registered check request the caller maps it to, run by a
/// [`FabricRunner`].
pub struct FabricCheckRunner<'a, F> {
    runner: &'a FabricRunner,
    request_for: F,
}

impl<'a, F> FabricCheckRunner<'a, F>
where
    F: Fn(&PlannedCheck, &Candidate) -> Option<ProcRequest>,
{
    /// `request_for` gives the request for a check on a candidate, or `None`
    /// when the caller has none; such a pair is reported as not run.
    pub fn new(runner: &'a FabricRunner, request_for: F) -> Self {
        FabricCheckRunner {
            runner,
            request_for,
        }
    }
}

impl<F> CheckRunner for FabricCheckRunner<'_, F>
where
    F: Fn(&PlannedCheck, &Candidate) -> Option<ProcRequest>,
{
    /// True only when the configuration requires hardware isolation: Fabric
    /// then runs the check on a hardware-isolated backend or refuses it. The
    /// process-scoped interpreter backend issues receipts but isolates
    /// nothing, so a protected check is not handed to it.
    fn isolated(&self) -> bool {
        self.runner.config.required.hardware_isolation
    }

    fn run_check(
        &self,
        check: &PlannedCheck,
        candidate: &Candidate,
        cancel: &CancelToken,
    ) -> CheckOutcome {
        let Some(mut request) = (self.request_for)(check, candidate) else {
            let mut details = Map::new();
            details.insert("seam".into(), SEAM.into());
            details.insert("end".into(), "not_submitted".into());
            details.insert(
                "reason".into(),
                "the caller maps this check on this candidate to no registered check request"
                    .into(),
            );
            return CheckOutcome {
                execution_status: ExecutionStatus::Unsupported,
                verdict: None,
                details,
                execution_receipt_ref: None,
                execution_hardware_isolated: false,
            };
        };
        if cancel.is_cancelled() {
            request.cancel = Some(cancel.clone());
        }
        self.runner.run_recorded(&request).check_outcome()
    }
}

/// A [`CheckRunner`] that executes operator-registered check suites (`check:<id>`)
/// over published `WorkspaceVersion`s via [`FabricRunner::run_operator_suite`].
///
/// When backed by a `FabricConfig` requiring `hardware_isolation = true` and a
/// qualified `linux-microvm-protected` backend, receipts legally carry
/// `execution_hardware_isolated = true`, unblocking E3/E4 Forge observations.
pub struct FabricSuiteCheckRunner<'a, F> {
    runner: &'a FabricRunner,
    request_for: F,
}

impl<'a, F> FabricSuiteCheckRunner<'a, F>
where
    F: Fn(&PlannedCheck, &Candidate) -> Option<OperatorSuiteRequest>,
{
    /// `request_for` maps a planned check and candidate to an operator suite request,
    /// or `None` when no suite applies (reported as not run).
    pub fn new(runner: &'a FabricRunner, request_for: F) -> Self {
        FabricSuiteCheckRunner {
            runner,
            request_for,
        }
    }
}

impl<F> CheckRunner for FabricSuiteCheckRunner<'_, F>
where
    F: Fn(&PlannedCheck, &Candidate) -> Option<OperatorSuiteRequest>,
{
    fn isolated(&self) -> bool {
        self.runner.config.required.hardware_isolation
    }

    fn run_check(
        &self,
        check: &PlannedCheck,
        candidate: &Candidate,
        cancel: &CancelToken,
    ) -> CheckOutcome {
        let Some(mut request) = (self.request_for)(check, candidate) else {
            let mut details = Map::new();
            details.insert("seam".into(), SEAM.into());
            details.insert("end".into(), "not_submitted".into());
            details.insert(
                "reason".into(),
                "the caller maps this check on this candidate to no operator suite request".into(),
            );
            return CheckOutcome {
                execution_status: ExecutionStatus::Unsupported,
                verdict: None,
                details,
                execution_receipt_ref: None,
                execution_hardware_isolated: false,
            };
        };
        if cancel.is_cancelled() {
            request.cancel = Some(cancel.clone());
        }
        self.runner.run_operator_suite(&request).check_outcome()
    }
}
