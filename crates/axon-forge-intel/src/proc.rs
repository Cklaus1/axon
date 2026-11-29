//! The process trait: the only route by which the library runs a child process
//! (FI-1 signature; implementation with FI-7).
//!
//! `guard` and `bench` take a `&dyn ProcRunner`. The production implementation
//! spawns the child as a process group through `axon-jobctl`, enforces the
//! deadline and kills the whole group; tests may pass a scripted runner. This
//! file holds the contract only.
//!
//! Rules every implementation keeps:
//!
//! * `program` is executed as given. No PATH lookup is added by the caller and
//!   no implementation reads an environment variable to find a binary.
//! * At `deadline` the whole process group is killed and the outcome is
//!   [`ProcEnd::TimedOut`]. A timeout is an outcome, never an `Err` and never a
//!   pass.
//! * `execution_receipt_ref` is `None` unless the run went through a seam that
//!   issued a CX-13 execution receipt. A plain child process has none, so a
//!   result built from it is at most evidence class E2 (spec section 2).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// A shared cancellation request. Cloning shares the flag.
#[derive(Debug, Clone, Default)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    /// A token that has not been cancelled.
    pub fn new() -> Self {
        Self::default()
    }

    /// Request cancellation. Idempotent.
    pub fn cancel(&self) {
        self.0.store(true, Ordering::SeqCst);
    }

    /// Whether cancellation was requested.
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

/// One child process to run.
#[derive(Debug, Clone)]
pub struct ProcRequest {
    /// The executable, as a path the caller supplied.
    pub program: PathBuf,
    /// Its arguments, in order.
    pub args: Vec<String>,
    /// Working directory; `None` inherits the caller's.
    pub cwd: Option<PathBuf>,
    /// Variables removed from the inherited environment.
    pub env_remove: Vec<String>,
    /// Variables set in the child, applied after `env_remove`.
    pub env_set: Vec<(String, String)>,
    /// Bytes written to the child's standard input, which is then closed.
    /// `None` gives the child an empty standard input.
    pub stdin: Option<Vec<u8>>,
    /// Wall-clock limit for the whole process group.
    pub deadline: Duration,
    /// A cancellation request the runner polls; on cancellation the group is
    /// killed and the outcome is [`ProcEnd::Cancelled`].
    pub cancel: Option<CancelToken>,
    /// Upper bound on the bytes kept from each of stdout and stderr.
    pub max_output_bytes: usize,
}

/// How the child ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProcEnd {
    /// The child exited with this code.
    Exited(i32),
    /// The child was ended by this signal, not by the runner.
    Signaled(i32),
    /// The deadline passed and the runner killed the group.
    TimedOut,
    /// Cancellation was requested and the runner killed the group.
    Cancelled,
    /// The child could not be started.
    SpawnFailed(String),
}

/// What one run produced. Every request yields an outcome; a child that times
/// out or dies is still a row for the caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcOutcome {
    /// How the child ended.
    pub end: ProcEnd,
    /// Captured standard output, at most `max_output_bytes`.
    pub stdout: Vec<u8>,
    /// Captured standard error, at most `max_output_bytes`.
    pub stderr: Vec<u8>,
    /// Whether either stream was cut at `max_output_bytes`.
    pub output_truncated: bool,
    /// Wall time from spawn to the reaped end.
    pub elapsed: Duration,
    /// The child's process group id, when it was started. Lets a caller show
    /// that no process of the group survived.
    pub process_group: Option<u32>,
    /// A CX-13 execution receipt reference issued by the seam that ran the
    /// child, or `None`. This crate never mints one.
    pub execution_receipt_ref: Option<String>,
}

/// Runs one child process to an outcome.
pub trait ProcRunner {
    /// Run `request` and return its outcome. Blocks until the child and its
    /// group have ended and been reaped.
    fn run(&self, request: &ProcRequest) -> ProcOutcome;
}
