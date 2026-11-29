//! Performance Compiler: the measurement row, the report (FI-6) and variant
//! generation (FI-9).
//!
//! [`Measurement`] is the one row type shared by the bench harness (FI-5),
//! which produces rows, and the report (FI-6), which consumes them. It is a
//! crate-local record, not a PKG contract: it has no schema file and no
//! document identity of its own.

pub mod report;
pub mod variants;

use serde_json::Value;

use crate::contracts::walk::{boolean, ArrayRule, Obj, Out};
use crate::contracts::{ExecutionStatus, Metric, VerificationStatus};
use crate::error::{ForgeError, Result};

const K: &str = "measurement";

/// What a stand-in replaced in the run that produced a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MockPart {
    /// The generator: a stub wrote the proposals, not a model.
    Generator,
    /// The executor: another program stood in for `cortex`.
    Executor,
}

/// The limitation that marks a row as stub data: `mock_generator: <detail>`
/// or `mock_executor: <detail>`. The harness writes these markers through
/// this function only, and [`is_mock_limitation`] is their one reader.
pub fn mock_limitation(part: MockPart, detail: &str) -> String {
    let part = match part {
        MockPart::Generator => "generator",
        MockPart::Executor => "executor",
    };
    format!("mock_{part}: {detail}")
}

/// Whether a limitation marks stub data: its text, after leading white space
/// and in any letter case, starts with `mock`. Wider than what
/// [`mock_limitation`] writes on purpose: rows also arrive as JSON from other
/// writers, and a marker that is misspelled (a missing colon, a leading
/// space, another `mock_` part) must still hold a report back. The word
/// later in a limitation is not a marker.
pub fn is_mock_limitation(limitation: &str) -> bool {
    limitation
        .trim_start()
        .as_bytes()
        .get(..4)
        .is_some_and(|start| start.eq_ignore_ascii_case(b"mock"))
}

/// What the candidate process said about its own result. A claim, never the
/// verdict: the verdict is [`Measurement::verification_status`], which the
/// harness establishes itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateClaim {
    /// Whether the candidate reported that it succeeded. A row with
    /// `accepted` and a verification status other than `PASS` is a wrong
    /// acceptance; a row without `accepted` is an abstention.
    pub accepted: bool,
    /// The child's exit code; `None` when it did not exit (killed at the
    /// deadline, ended by a signal, never started).
    pub exit_code: Option<i64>,
    /// Where the JSON document the candidate printed (for `cortex repair`,
    /// the `cortex-repair/1` object) is kept, and its digest; `None` when it
    /// printed none that parsed. The row does not embed the document: a run
    /// record holds one row per (task, arm) and must stay under the canonical
    /// byte limit however large the documents are.
    pub report: Option<ReportRef>,
}

/// A document kept beside a run: its path relative to the run's output
/// directory and the SHA-256 of its bytes as written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReportRef {
    /// Relative, `/`-separated, with no empty, `.` or `..` component.
    pub path: String,
    /// `sha256:` and 64 lowercase hexadecimal digits.
    pub digest: String,
}

impl ReportRef {
    /// The reference to `bytes` kept at `path`.
    pub fn of(path: impl Into<String>, bytes: &[u8]) -> Self {
        use sha2::{Digest, Sha256};
        let hex: String = Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        ReportRef {
            path: path.into(),
            digest: format!("sha256:{hex}"),
        }
    }

    fn to_value(&self) -> Value {
        Out::new()
            .put("path", self.path.as_str())
            .put("digest", self.digest.as_str())
            .done()
    }
}

/// Whether `path` is relative, `/`-separated, and has no empty, `.` or `..`
/// component and no backslash or NUL: it cannot leave the directory it is
/// read against.
fn is_relative_path(path: &str) -> bool {
    !path.contains(['\\', '\0'])
        && path
            .split('/')
            .all(|c| !c.is_empty() && c != "." && c != "..")
}

/// One (task, arm) run. A child that times out or dies is still a row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Measurement {
    /// The task name, non-empty.
    pub task: String,
    /// The arm name, non-empty.
    pub arm: String,
    /// How the run ended.
    pub execution_status: ExecutionStatus,
    /// What the harness's own check established. `PASS` requires an execution
    /// `SUCCESS`.
    pub verification_status: VerificationStatus,
    /// What the candidate said about itself.
    pub claim: CandidateClaim,
    /// Proposals the candidate used; `None` when it reported none.
    pub proposals_used: Option<u64>,
    /// Wall time of the run in milliseconds.
    pub wall_ms: u64,
    /// Whether the harness deadline ended the run. True exactly when
    /// `execution_status` is `TIMEOUT`.
    pub timed_out: bool,
    /// Whether cancellation was requested for this run.
    pub cancel_requested: bool,
    /// Whether the run acknowledged the cancellation. Requires
    /// `cancel_requested`.
    pub cancel_acknowledged: bool,
    /// Tokens the model generated; unknown with a reason when not attributed.
    pub tokens_generated: Metric,
    /// Tokens forced into the output; unknown with a reason when not
    /// attributed.
    pub tokens_forced: Metric,
    /// Device time in milliseconds; unknown with a reason when not attributed.
    pub device_ms: Metric,
    /// Peak memory in bytes; unknown with a reason when not measured.
    pub peak_memory_bytes: Metric,
    /// Limits on what this row shows, carried into the report's
    /// `measurement_limitations`. Stub data is marked here with
    /// [`mock_limitation`] (`mock_generator: <name>`).
    pub limitations: Vec<String>,
}

impl Measurement {
    /// A row from a strict-parsed value. The object is closed, every property
    /// is required, and the three invariants documented on the fields hold.
    pub fn from_value(value: &Value) -> Result<Self> {
        let mut o = Obj::new(K, "$", value)?;
        let task = o.string("task", 1)?;
        let arm = o.string("arm", 1)?;
        let execution_status = o.enumeration("execution_status")?;
        let verification_status = o.enumeration("verification_status")?;
        let claim = {
            let mut c = o.object("claim")?;
            let accepted = c.boolean("accepted")?;
            let exit_code = match c.req("exit_code")? {
                Value::Null => None,
                v => Some(v.as_i64().ok_or_else(|| {
                    c.refuse(
                        "exit_code",
                        format!("expected an integer or null, found {v}"),
                    )
                })?),
            };
            let report = match c.req("report")? {
                Value::Null => None,
                _ => {
                    let mut r = c.object("report")?;
                    let path = r.pattern("path", is_relative_path, "a relative path")?;
                    let digest = r.pattern(
                        "digest",
                        crate::contracts::walk::is_sha256_digest,
                        "^sha256:[0-9a-f]{64}$",
                    )?;
                    r.finish()?;
                    Some(ReportRef { path, digest })
                }
            };
            c.finish()?;
            CandidateClaim {
                accepted,
                exit_code,
                report,
            }
        };
        let proposals_used = match o.req("proposals_used")? {
            Value::Null => None,
            v => Some(crate::contracts::walk::uint(
                K,
                &o.at("proposals_used"),
                v,
                0,
            )?),
        };
        let wall_ms = o.uint("wall_ms", 0)?;
        let timed_out = o.boolean("timed_out")?;
        let cancel_requested = o.boolean("cancel_requested")?;
        let cancel_acknowledged = boolean(
            K,
            &o.at("cancel_acknowledged"),
            o.req("cancel_acknowledged")?,
        )?;
        let mut metric = |key: &'static str| -> Result<Metric> {
            let v = o.req(key)?;
            Metric::from_value(K, o.at(key), v)
        };
        let tokens_generated = metric("tokens_generated")?;
        let tokens_forced = metric("tokens_forced")?;
        let device_ms = metric("device_ms")?;
        let peak_memory_bytes = metric("peak_memory_bytes")?;
        let limitations = o.strings("limitations", ArrayRule::ANY)?;
        o.finish()?;
        let out = Measurement {
            task,
            arm,
            execution_status,
            verification_status,
            claim,
            proposals_used,
            wall_ms,
            timed_out,
            cancel_requested,
            cancel_acknowledged,
            tokens_generated,
            tokens_forced,
            device_ms,
            peak_memory_bytes,
            limitations,
        };
        out.check()?;
        Ok(out)
    }

    /// A row from text: strict parse, then [`Measurement::from_value`].
    pub fn parse(json: &str) -> Result<Self> {
        Self::from_value(&axon_canonical::parse_value(json)?)
    }

    /// The row invariants: a `PASS` only on an execution `SUCCESS` (a timeout,
    /// error or cancellation is never a pass); `timed_out` exactly when the
    /// execution status is `TIMEOUT`; no acknowledgement without a request.
    pub fn check(&self) -> Result<()> {
        if self.verification_status == VerificationStatus::Pass
            && self.execution_status != ExecutionStatus::Success
        {
            return Err(ForgeError::schema(
                K,
                "$.verification_status",
                format!(
                    "PASS requires execution_status SUCCESS, found {}",
                    self.execution_status
                ),
            ));
        }
        if self.timed_out != (self.execution_status == ExecutionStatus::Timeout) {
            return Err(ForgeError::schema(
                K,
                "$.timed_out",
                format!(
                    "timed_out {} disagrees with execution_status {}",
                    self.timed_out, self.execution_status
                ),
            ));
        }
        if self.cancel_acknowledged && !self.cancel_requested {
            return Err(ForgeError::schema(
                K,
                "$.cancel_acknowledged",
                "an acknowledgement without a cancellation request",
            ));
        }
        if self.task.is_empty() || self.arm.is_empty() {
            return Err(ForgeError::schema(K, "$", "task and arm are non-empty"));
        }
        if let Some(report) = &self.claim.report {
            if !is_relative_path(&report.path) {
                return Err(ForgeError::schema(
                    K,
                    "$.claim.report.path",
                    format!("{:?} is not a relative path", report.path),
                ));
            }
            if !crate::contracts::walk::is_sha256_digest(&report.digest) {
                return Err(ForgeError::schema(
                    K,
                    "$.claim.report.digest",
                    format!("{:?} is not `sha256:` and 64 hex digits", report.digest),
                ));
            }
        }
        Ok(())
    }

    /// The JSON value of this row. Unknown `exit_code`, `report` and
    /// `proposals_used` are written as `null`, never omitted.
    pub fn to_value(&self) -> Value {
        let claim = Out::new()
            .put("accepted", self.claim.accepted)
            .put(
                "exit_code",
                self.claim.exit_code.map_or(Value::Null, Value::from),
            )
            .put(
                "report",
                self.claim
                    .report
                    .as_ref()
                    .map_or(Value::Null, ReportRef::to_value),
            )
            .done();
        Out::new()
            .put("task", self.task.as_str())
            .put("arm", self.arm.as_str())
            .put("execution_status", self.execution_status)
            .put("verification_status", self.verification_status)
            .put("claim", claim)
            .put(
                "proposals_used",
                self.proposals_used.map_or(Value::Null, Value::from),
            )
            .put("wall_ms", self.wall_ms)
            .put("timed_out", self.timed_out)
            .put("cancel_requested", self.cancel_requested)
            .put("cancel_acknowledged", self.cancel_acknowledged)
            .put("tokens_generated", self.tokens_generated.to_value())
            .put("tokens_forced", self.tokens_forced.to_value())
            .put("device_ms", self.device_ms.to_value())
            .put("peak_memory_bytes", self.peak_memory_bytes.to_value())
            .put("limitations", self.limitations.clone())
            .done()
    }

    /// The canonical bytes of this row. Refuses a row that breaks an
    /// invariant, so none is written.
    pub fn canonical_bytes(&self) -> Result<Vec<u8>> {
        self.check()?;
        Ok(axon_canonical::canonical_bytes(&self.to_value())?)
    }
}

impl serde::Serialize for Measurement {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        self.to_value().serialize(s)
    }
}
