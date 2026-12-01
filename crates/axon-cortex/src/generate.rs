//! The creative step, kept outside the control loop.
//!
//! Cortex can observe, select, authorize, execute and verify — everything
//! except invent the content of a repair. That gap was reported honestly as
//! [`crate::runner::EpisodeOutcome::NeedsInput`], and this is the seam that
//! fills it.
//!
//! The shape is deliberate: a generator contributes ONE thing, a function body,
//! and contributes it as DATA. It does not choose actions, does not touch the
//! filesystem, and is never handed a tool. Everything it proposes re-enters the
//! same typed pipeline as any other action — authorized against the same grant,
//! executed through the same witness, adjudicated by the same hidden check.
//!
//! That division is the whole point. A model driving the loop can do anything
//! the loop can do; a model filling a hole in the loop can only propose text
//! that the loop then has to accept on its own terms.

use crate::action::SymbolRef;
use crate::{Observation, Observed};

/// What a proposal must respect. Passed to the generator so the constraints are
/// stated rather than assumed, and checked by the caller afterwards regardless
/// — a generator that ignores them is a possibility the loop has to survive.
#[derive(Debug, Clone)]
pub struct PatchConstraints {
    /// The symbol whose body is being replaced. A proposal for anything else is
    /// out of scope by construction.
    pub symbol: SymbolRef,
    /// Upper bound on the proposed body. Not a security control — the grant is
    /// that — but a bound on the obviously-wrong.
    pub max_bytes: usize,
    /// The body as it stands, the exact bytes a patch would replace.
    ///
    /// Supplied BY Cortex rather than read by the generator. A generator that
    /// opened the file itself would be a second filesystem agent with its own
    /// view of the workspace, and a disagreement between the two views would
    /// have no arbiter. Here there is nothing to disagree about: it is handed
    /// what Cortex would overwrite, and that is the whole of its read access.
    pub current_body: String,
    /// What has already been tried in this episode and rejected, oldest first.
    ///
    /// Without this a generator is asked the same question repeatedly with no
    /// way to know its last answer was wrong, so a deterministic one repeats
    /// itself and a model retries the same idea in different words. Three
    /// attempts at one idea is a worse use of a budget than one attempt each at
    /// three.
    pub rejected: Vec<RejectedAttempt>,
    /// What else the generator may read: the file it is repairing, minus the
    /// hidden check — or, when that cannot be shown, why not.
    pub context: GenContext,
    /// R3: the walk's wall-clock deadline. A generator that can be cut short
    /// stops at it (a `cmd:` job gets min(its timeout, the time left)); one
    /// that cannot is not started without enough time left
    /// ([`PatchGenerator::uncancellable_for`]). `None`: no deadline.
    pub deadline: Option<std::time::Instant>,
}

/// The material a generator gets beyond the body.
///
/// The body alone was not enough to write a fix: a model shown
/// `Reward { name: name, score: max, max: max }` without the signature could
/// not know `score` was a parameter, and one shown `s.strategy == 1` without
/// the struct could not know what `1` meant. The material is the RANKER's
/// ([`crate::rank::build_view`]), built by the same function with the same
/// size cap and the same leak guard, so there is one definition of "what a
/// model may see of this file", not one per model call.
#[derive(Debug, Clone)]
pub enum GenContext {
    /// The file with the hidden check cut out (or, over the size cap, the
    /// target alone), the source of the VISIBLE failing checks, and the target's
    /// signature; plus what those visible checks report on the file as it
    /// stands (`visible_now`, `None` when they could not be run), as the
    /// plain-text report the first prompt has always carried, bounded to
    /// [`MAX_VISIBLE_NOW_BYTES`]. Typed feedback ([`crate::feedback`]) is
    /// for REJECTED attempts only: the first prompt is the one every task
    /// pays for, and the same report as JSON cost ~31 input tokens on each.
    View {
        view: crate::rank::RankView,
        visible_now: Option<String>,
    },
    /// The view could not be built — the hidden check's name appears outside
    /// its own definition, or no visible failing check is defined in the
    /// file. The prompt is the body-only one, and the caller reports `reason`.
    BodyOnly { reason: String },
}

impl GenContext {
    /// Why the body-only prompt is in use; `None` when the view is.
    pub fn fallback_reason(&self) -> Option<&str> {
        match self {
            GenContext::View { .. } => None,
            GenContext::BodyOnly { reason } => Some(reason),
        }
    }
}

/// Why a previous proposal did not stick.
///
/// The CLASS of rejection; anything more is in [`RejectedAttempt::feedback`],
/// and the line between the two is the hidden check. Nothing about the HIDDEN
/// check reaches a generator — not its name, not its source, not its verdict
/// beyond "rejected", not a byte of its output: a generator that could read why
/// it failed the adjudicator would be writing against the grader, and a result
/// graded by something the author can read stops being evidence. The VISIBLE
/// checks are a different matter. The generator is already shown their source
/// (they are what the operator wants fixed, and a plain coding agent runs them
/// freely), so what they print and assert against an attempt tells it nothing
/// the grader knows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RejectionReason {
    /// The patched file stopped compiling. The feedback carries the compiler's
    /// first diagnostics, from compiling the file with the hidden check cut out.
    DidNotCompile,
    /// It compiled, and the check that adjudicates completion refused it. The
    /// hidden check's name and output are withheld; the feedback carries what
    /// the VISIBLE checks report on the attempt, from a run of the file with
    /// the hidden check cut out.
    CheckRefused,
    /// Every check passed, but `axon check` on the patched file did not exit
    /// 0: it drew a diagnostic of some severity (a note such as `let mut`
    /// counts). A file the checker objects to is not a finished repair. The
    /// feedback carries those diagnostics, from checking the file with the
    /// hidden check cut out.
    CheckerObjected,
    /// A check of the patched file stopped at a process bound — its wall-clock
    /// limit or its output bound — so no verdict came back (R2). Recorded in
    /// the early-stop signals, which skip it like [`Self::DidNotCompile`]; the
    /// generator is shown a plain [`Self::CheckRefused`] for it, plus whatever
    /// its VISIBLE run said, so which hidden spawn hit the bound never leaks.
    TimedOut,
    /// It reaches a capability (or a non-free effect) the original target did
    /// not hold (R1b). Refused before anything of it ran; the feedback's
    /// `refusal.capabilities` names the kinds. Skipped by the early-stop
    /// signals like [`Self::DidNotCompile`]: no check of it ran.
    CapabilityDenied,
    /// Spliced in, it does not stay inside the function it replaces: it
    /// closes the body and reaches the text around it (a new top-level item,
    /// an edit to another one), or opens a brace, string or comment it does
    /// not close. Refused before anything of it ran or was written; skipped by
    /// the early-stop signals like [`Self::DidNotCompile`].
    OutsideSymbol,
}

impl RejectionReason {
    /// The stable name `--json` reports the reason under.
    pub fn slug(&self) -> &'static str {
        match self {
            RejectionReason::DidNotCompile => "did_not_compile",
            RejectionReason::CheckRefused => "check_refused",
            RejectionReason::CheckerObjected => "checker_objected",
            RejectionReason::TimedOut => "timed_out",
            RejectionReason::CapabilityDenied => "capability_denied",
            RejectionReason::OutsideSymbol => "outside_symbol",
        }
    }
}

/// The bound on the first prompt's plain-text report of the visible tests
/// (`GenContext::View::visible_now`).
pub const MAX_VISIBLE_NOW_BYTES: usize = 2048;

impl std::fmt::Display for RejectionReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RejectionReason::DidNotCompile => write!(f, "it did not compile"),
            RejectionReason::CheckRefused => write!(f, "it compiled but did not fix the problem"),
            RejectionReason::CheckerObjected => write!(
                f,
                "it passed the checks, but `axon check` reported diagnostics on the file"
            ),
            RejectionReason::TimedOut => {
                write!(f, "a check of it did not finish within its limits")
            }
            RejectionReason::CapabilityDenied => write!(
                f,
                "it uses a capability the original function does not hold, so it was not run"
            ),
            RejectionReason::OutsideSymbol => write!(
                f,
                "it reaches outside the function it replaces, so it was not run"
            ),
        }
    }
}

/// A body that was already tried and rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RejectedAttempt {
    pub body: String,
    pub reason: RejectionReason,
    /// What the visible side of the workspace said about it — compiler
    /// diagnostics or visible-check results — as data, each field bounded
    /// ([`crate::feedback`]). Gathered from a file that does not contain the
    /// hidden check, so none of it can come from the hidden check. `None`
    /// when nothing could be gathered (and then nothing is invented).
    pub feedback: Option<crate::feedback::Feedback>,
}

/// A generated body, plus WHO generated it.
///
/// `generator_id` is required, not optional, and is recorded in the episode
/// from the first version. The moment two generators exist, the only
/// interesting question is which one produced a given outcome, and an episode
/// that did not record it cannot answer that retrospectively.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProposedPatch {
    pub body: String,
    pub generator_id: String,
}

/// Why no proposal was produced.
///
/// Four reasons, not one, because they imply different remedies — the same
/// discipline `EpisodeOutcome` applies to how an episode ends. "It did not
/// work" would collapse a missing API key, a model declining, a reply cut at
/// the reply cap and a malformed answer into one unactionable fact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenerationFailure {
    /// No generator could be reached — offline, unconfigured, out of quota.
    /// An infrastructure fact, not a statement about the task.
    Unavailable(String),
    /// A generator was reached and declined to propose.
    Declined(String),
    /// The reply stopped at the reply cap (`max_tokens`): what arrived is cut,
    /// or empty when a reasoning model spent the cap thinking. Not a
    /// proposal; the remedy is the cap or the reasoning effort, not the
    /// prompt. The text names the cap.
    Truncated(String),
    /// Something was returned and it is not usable — empty, oversized, or
    /// otherwise failing the stated constraints.
    Invalid(String),
}

impl std::fmt::Display for GenerationFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GenerationFailure::Unavailable(s) => write!(f, "generator unavailable: {s}"),
            GenerationFailure::Declined(s) => write!(f, "generator declined: {s}"),
            GenerationFailure::Truncated(s) => write!(f, "generator {s}"),
            GenerationFailure::Invalid(s) => write!(f, "proposal invalid: {s}"),
        }
    }
}

/// Supplies the one thing the control loop cannot.
pub trait PatchGenerator {
    /// Stable identity of this generator — model name and version, or the name
    /// of a deterministic strategy. Recorded in the episode, so two runs of the
    /// same loop with different generators are distinguishable afterwards.
    fn id(&self) -> String;

    /// Propose a body for `target`, given what was observed.
    ///
    /// Receives the observation rather than the file, so a generator sees what
    /// Cortex saw — including the omissions and the Unknown facts. Handing it
    /// the raw workspace would make it a second observer with a different view,
    /// and then a disagreement between them would have no arbiter.
    fn propose(
        &self,
        observation: &Observation,
        target: &SymbolRef,
        constraints: &PatchConstraints,
    ) -> Result<ProposedPatch, GenerationFailure>;

    /// R3: how long a call runs once started when it cannot be cut short at
    /// the walk deadline (`None`: it can be, or it returns at once). The walk
    /// does not start a call with less time than this left.
    fn uncancellable_for(&self) -> Option<std::time::Duration> {
        None
    }

    /// Every model request this generator has sent, in order, salvage
    /// follow-ups included: the `model_usage` block of `cortex-repair/1`.
    /// `None` (no block) for a generator whose requests this process cannot
    /// see or makes none (`literal:`, `cmd:`).
    fn model_usage(&self) -> Option<Vec<crate::usage::ModelCall>> {
        None
    }
}

/// Check a proposal against its constraints.
///
/// Run by the CALLER, after the generator returns, on every proposal. A
/// generator that respects the constraints passes this trivially; one that does
/// not is caught here rather than at the filesystem. The bound is re-checked
/// rather than trusted because "the constraints were passed in" is not evidence
/// they were honoured.
pub fn validate(
    patch: &ProposedPatch,
    constraints: &PatchConstraints,
) -> Result<(), GenerationFailure> {
    if patch.generator_id.trim().is_empty() {
        return Err(GenerationFailure::Invalid(
            "proposal carries no generator_id; an unattributable patch cannot be recorded"
                .to_string(),
        ));
    }
    if patch.body.trim().is_empty() {
        // An empty body is not a minimal repair. It would delete the function's
        // behaviour while looking like a successful proposal.
        return Err(GenerationFailure::Invalid(format!(
            "empty body proposed for `{}`",
            constraints.symbol.symbol
        )));
    }
    if patch.body.len() > constraints.max_bytes {
        return Err(GenerationFailure::Invalid(format!(
            "proposed body is {} bytes, limit is {}",
            patch.body.len(),
            constraints.max_bytes
        )));
    }
    Ok(())
}

/// What a generator is asked.
///
/// Built from the body, the observed facts, and — when [`GenContext::View`] —
/// the ranker's view of the file: the file with the hidden check cut out, the
/// visible failing checks' source, what those checks report now, and for each
/// rejected attempt what the visible checks or the compiler said about it.
/// NEVER from the hidden check, which decides whether the result is accepted
/// and would stop being evidence the moment the thing under test could read
/// it. Every part shown is either cut from a file the hidden check was removed
/// from, or produced by running such a file.
pub fn build_prompt(obs: &Observation, target: &SymbolRef, c: &PatchConstraints) -> String {
    let mut facts = String::new();
    for (k, v) in &obs.facts {
        let rendered = match v {
            Observed::Known { value } => value.clone(),
            // An unknown fact is passed on AS unknown. Dropping it would
            // present a partial observation as a complete one, which is
            // the collapse `Observed` exists to prevent.
            Observed::Unknown { reason } => format!("unknown ({reason})"),
        };
        facts.push_str(&format!("- {k}: {rendered}\n"));
    }
    // What has already failed, oldest first. A model told only the current
    // state proposes the same thing again; the whole reason this list is
    // threaded through the constraints is so a retry can be a different
    // IDEA rather than the same one reworded.
    let mut history = String::new();
    for (i, r) in c.rejected.iter().enumerate() {
        history.push_str(&format!(
            "\nAttempt {} was REJECTED because {}:\n```\n{}\n```\n",
            i + 1,
            r.reason,
            r.body
        ));
        if let Some(f) = &r.feedback {
            let label = match r.reason {
                RejectionReason::DidNotCompile => "The compiler reported",
                RejectionReason::CheckerObjected => "`axon check` reported",
                // Never constructed for a generator-facing attempt (a bound
                // hit is shown as CheckRefused); labelled like it regardless.
                RejectionReason::CheckRefused | RejectionReason::TimedOut => {
                    "With that attempt applied, the visible tests reported"
                }
                RejectionReason::CapabilityDenied => {
                    "It was refused before running, for capabilities the original does not hold"
                }
                RejectionReason::OutsideSymbol => "It was refused before running",
            };
            history.push_str(&format!("{label} (JSON):\n```json\n{}\n```\n", f.to_json()));
        }
    }
    if !history.is_empty() {
        history = format!(
            "\nAlready tried in this episode — do NOT propose any of these \
             again, and prefer a materially different approach:\n{history}"
        );
    }
    let context = match &c.context {
        GenContext::BodyOnly { .. } => String::new(),
        GenContext::View { view, visible_now } => {
            let signature = view
                .candidates
                .iter()
                .find(|(n, _)| *n == target.symbol)
                .map(|(_, s)| s.as_str())
                .unwrap_or("");
            let what = if view.is_complete() {
                "The file, with one check that is not shown to you removed".to_string()
            } else {
                format!("From the file ({})", view.source_note)
            };
            let names: Vec<&str> = view.failing.iter().map(|(n, _)| n.as_str()).collect();
            let tests: Vec<&str> = view.failing.iter().map(|(_, b)| b.trim_end()).collect();
            let now = visible_now
                .as_deref()
                .map(|t| {
                    format!(
                        "What the visible tests report on the file as it stands:\n```\n{}\n```\n\n",
                        t.trim_end()
                    )
                })
                .unwrap_or_default();
            format!(
                "Signature: {signature}\n\n\
                 {what}:\n```axon\n{source}\n```\n\n\
                 Failing visible test(s): {names}\n```axon\n{tests}\n```\n\n\
                 {now}",
                source = view.source.trim_end(),
                names = names.join(", "),
                tests = tests.join("\n\n"),
            )
        }
    };
    format!(
        "You are repairing one function in an Axon program.\n\n\
         File: {path}\n\
         Function: {symbol}\n\
         {context_sep}{context}\
         Its body is currently:\n\
         ```\n{body}\n```\n\n\
         What a checker observed about the file:\n{facts}\
         {history}\n\
         The function is believed to be semantically wrong. Return the \
         REPLACEMENT BODY only — the text between the function's braces, \
         with no braces, no signature, and no explanation. Keep it under \
         {max} bytes. Preserve the existing indentation style.",
        path = target.path,
        symbol = target.symbol,
        context_sep = if context.is_empty() { "\n" } else { "" },
        body = c.current_body,
        history = history,
        max = c.max_bytes,
    )
}

/// Proposes one fixed body, supplied by the operator.
///
/// Not a test double — it is reachable from the CLI as `--generator
/// literal:BODY`, and it is the honest way to apply a known fix: the patch goes
/// through the same grant check, the same witness and the same hidden check as
/// a model's would, instead of being hand-edited into the file where none of
/// those run. "I already know the answer" is a reason to skip the model, not a
/// reason to skip the adjudication.
///
/// It also makes the loop's success path reachable without a network, which is
/// why the CLI's exit-0 contract can be tested at all.
pub struct LiteralGenerator {
    body: String,
}

impl LiteralGenerator {
    pub fn new(body: impl Into<String>) -> Self {
        Self { body: body.into() }
    }
}

impl PatchGenerator for LiteralGenerator {
    fn id(&self) -> String {
        // Names the mechanism, not the content. The body is already recorded
        // in the episode as a before/after digest pair, and repeating it here
        // would put the patch text in the attribution field.
        "literal@1".to_string()
    }

    fn propose(
        &self,
        _observation: &Observation,
        _target: &SymbolRef,
        _constraints: &PatchConstraints,
    ) -> Result<ProposedPatch, GenerationFailure> {
        Ok(ProposedPatch {
            body: self.body.clone(),
            generator_id: self.id(),
        })
    }
}

/// How much output is read from a generator before giving up on it.
///
/// Generous enough that no honest generator meets it, and bounded so a runaway
/// one cannot exhaust memory and take the episode record with it.
const MAX_GENERATOR_READ: usize = 1 << 20;

/// Asks a program the operator names.
///
/// The prompt goes to its stdin; the proposed body is its stdout. That is the
/// whole protocol, and it exists so Cortex can be driven by whatever model the
/// operator already has — a vendor CLI, a local server, a shell script — with
/// no credentials inside this process and no provider baked into this crate.
///
/// ## Why this is not the thing this crate refuses to do
///
/// Cortex's central discipline is that a MODEL never chooses an action and
/// never holds a tool. That is intact here. The command is named by the
/// OPERATOR on the command line, under their own authority, before any model
/// is involved; a model cannot select it, cannot change it, and cannot reach
/// past it. What crosses the boundary in that direction is a prompt, and what
/// comes back is text that re-enters the same typed pipeline as any other
/// proposal — validated, authorized against the same grant, and adjudicated by
/// the same hidden check.
///
/// The operator is trusting their own program, which they already run. They
/// are not granting a model anything.
pub struct CommandGenerator {
    program: String,
}

impl CommandGenerator {
    /// How long a generator gets to answer.
    ///
    /// `--budget` bounds STEPS, not wall time, and no budget applies to a
    /// child process at all — so without a deadline one program that never
    /// exits stops the loop forever.
    const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

    /// The deadline in force, honouring `AXON_CORTEX_GENERATOR_TIMEOUT_MS`.
    ///
    /// The override exists so the deadline can be TESTED. A 120-second wait is
    /// not something a suite can afford, and an untested deadline is exactly
    /// the class of check that turns out never to fire. A malformed value is
    /// ignored in favour of the default rather than parsed to zero, which
    /// would disable every generator.
    fn timeout() -> std::time::Duration {
        std::env::var("AXON_CORTEX_GENERATOR_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|ms| *ms > 0)
            .map(std::time::Duration::from_millis)
            .unwrap_or(Self::TIMEOUT)
    }

    pub fn new(program: impl Into<String>) -> Self {
        Self {
            program: program.into(),
        }
    }
}

/// How one generator drain ended (FU-3, SF-1): the bytes it kept, and whether
/// they are NOT the generator's whole answer (`pending`): bytes reached the
/// pipe after the generator was reaped and the drain had emptied it (a writer
/// other than the generator), or bytes were waiting at stop. A drain that
/// stays empty from that observation until EOF or stop keeps its bytes: that
/// is the NH1 leftover case — the generator answered and exited, and something
/// it left running holds the pipe without writing.
///
/// Residuals, which one shared pipe cannot tell apart: bytes a leftover
/// writes BEFORE the generator is reaped, or between the reap and the drain's
/// first empty observation after it, look the same as the answer. A leftover
/// that writes at least once more after that observation is caught.
#[derive(Debug, Default)]
struct GenDrain {
    bytes: Vec<u8>,
    pending: bool,
}

/// What one wait on a generator pipe saw.
enum PipeWait {
    /// Data, EOF or an error: the read says which.
    Readable,
    /// `stop` was set.
    Stopped,
    /// One poll interval passed with the pipe empty.
    Idle,
}

/// Wait one poll interval (50 ms, as [`axon_jobctl::wait_readable`]) for `fd`
/// to become readable, unless `stop` is set.
fn wait_pipe(fd: std::os::fd::RawFd, stop: &std::sync::atomic::AtomicBool) -> PipeWait {
    loop {
        if stop.load(std::sync::atomic::Ordering::Acquire) {
            return PipeWait::Stopped;
        }
        let mut p = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one valid pollfd for a descriptor the calling drain owns.
        match unsafe { libc::poll(&mut p, 1, 50) } {
            0 => return PipeWait::Idle,
            n if n > 0 => return PipeWait::Readable,
            _ if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted => {}
            // poll itself failed: let the read fail and end the drain.
            _ => return PipeWait::Readable,
        }
    }
}

/// Drain one of a generator's pipes on its own thread, keeping at most `cap`
/// bytes. Each read waits for data through [`wait_pipe`], so the thread gives
/// up once `stop` is set (KG2): a descendant the generator left running can
/// hold the pipe open, and EOF then never comes. `exited` is set once the
/// generator is reaped (SF-1): from then on, the first time the drain sees
/// the pipe empty, any further byte is a leftover's, never the answer.
fn drain_capped<R>(
    pipe: Option<R>,
    cap: u64,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    exited: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> std::thread::JoinHandle<GenDrain>
where
    R: std::io::Read + std::os::fd::AsRawFd + Send + 'static,
{
    std::thread::spawn(move || {
        use std::io::Read;
        let mut buf = Vec::new();
        let mut pending = false;
        if let Some(p) = pipe {
            let fd = p.as_raw_fd();
            let mut p = p.take(cap);
            let mut chunk = [0u8; 8192];
            // The generator has been reaped and the pipe is empty: whatever
            // it wrote has been read. `exited` is loaded BEFORE the look.
            let quiet = || exited.load(std::sync::atomic::Ordering::Acquire) && !readable_now(fd);
            let mut quiet_after_exit = false;
            let mut late = false;
            loop {
                match wait_pipe(fd, &stop) {
                    PipeWait::Stopped => {
                        // One look that cannot block. Bytes still waiting
                        // mean a writer was mid-answer.
                        pending = late
                            || (readable_now(fd) && matches!(p.read(&mut chunk), Ok(n) if n > 0));
                        break;
                    }
                    PipeWait::Idle => quiet_after_exit = quiet_after_exit || quiet(),
                    PipeWait::Readable => match p.read(&mut chunk) {
                        Ok(0) => {
                            pending = late;
                            break;
                        }
                        Ok(n) => {
                            late = late || quiet_after_exit;
                            buf.extend_from_slice(&chunk[..n]);
                            quiet_after_exit = quiet_after_exit || quiet();
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                        Err(_) => break,
                    },
                }
            }
        }
        GenDrain {
            bytes: buf,
            pending,
        }
    })
}

/// True iff a read of `fd` would not block right now (data, EOF or an error).
fn readable_now(fd: std::os::fd::RawFd) -> bool {
    let mut p = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: one valid pollfd for a descriptor the calling drain owns.
    unsafe { libc::poll(&mut p, 1, 0) > 0 }
}

/// The generator's (stdout, stderr) as joined, or why they are not its whole
/// answer (FU-3). A DETACHED drain (`None`) lost what it read; a `pending`
/// one holds a cut answer or a leftover's late bytes (SF-1). Either is a lost
/// read, never an empty or partial proposal. The third handle, the prompt
/// writer, returns no bytes and is not consulted.
fn generator_output(joined: Vec<Option<GenDrain>>) -> Result<(Vec<u8>, Vec<u8>), &'static str> {
    let mut it = joined.into_iter();
    match (it.next().flatten(), it.next().flatten()) {
        (Some(o), Some(e)) if !o.pending && !e.pending => Ok((o.bytes, e.bytes)),
        (Some(_), Some(_)) => Err(": it was still being written when the drain grace ran out"),
        _ => Err(""),
    }
}

/// [`generator_output`] as `propose` reports it: a lost read is
/// `Unavailable` (the drain, not the task, failed), never `Declined` and
/// never an empty answer.
fn read_answer(
    program: &str,
    joined: Vec<Option<GenDrain>>,
) -> Result<(Vec<u8>, Vec<u8>), GenerationFailure> {
    generator_output(joined).map_err(|why| {
        GenerationFailure::Unavailable(format!("`{program}` output could not be read to EOF{why}"))
    })
}

impl PatchGenerator for CommandGenerator {
    fn id(&self) -> String {
        // The program as written, so the episode records WHICH generator ran.
        // Not the resolved absolute path: what the operator typed is what they
        // will recognise, and two scripts sharing a basename stay
        // distinguishable.
        format!("cmd:{}", self.program)
    }

    fn propose(
        &self,
        observation: &Observation,
        target: &SymbolRef,
        constraints: &PatchConstraints,
    ) -> Result<ProposedPatch, GenerationFailure> {
        use std::io::Write;
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;
        let prompt = build_prompt(observation, target, constraints);
        // A PROCESS-GROUP JOB (KG2): the generator is any program, typically a
        // script that runs a model CLI, so it can have descendants. Killing
        // only the direct child at the deadline left them running. The job is
        // out of the terminal's foreground group: a generator that reads
        // /dev/tty is stopped (SIGTTIN) until the deadline, and terminal
        // Ctrl-C reaches it only through `cortex`'s forwarding handler (KG3).
        let mut job = axon_jobctl::Job::spawn(
            std::process::Command::new(&self.program)
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped()),
        )
        // Could not be STARTED: missing, not executable, wrong path. An
        // infrastructure fact about the operator's setup, not a statement
        // about the task — the same class as a missing API key.
        .map_err(|e| {
            GenerationFailure::Unavailable(format!("cannot run `{}`: {e}", self.program))
        })?;

        // ALL THREE PIPES ARE SERVICED CONCURRENTLY.
        //
        // Writing the prompt in full and only then reading deadlocks against
        // any child that produces output before consuming its input: both
        // sides block on a full pipe buffer (64 KiB on Linux). Polling for
        // exit without draining stdout has the same failure — measured, a
        // program emitting 200 KB before reading stdin sat until the deadline
        // instead of answering.
        //
        // And every one is joined within a TIME BOUND (KG2): a descendant the
        // generator left running after it answered (NH1: it is left alone)
        // can hold all three pipes open for as long as it likes.
        let bytes = prompt.into_bytes();
        let mut stdin = job.child_mut().stdin.take();
        // Typed as a drain (it returns no bytes) so one `join_within` bounds
        // all three threads. If it is still blocked when that bound runs out
        // — a leftover holds the stdin pipe's read end and the prompt is
        // larger than the pipe buffer — it is DETACHED: in the `cortex`
        // binary that ends with the episode; a long-lived host would keep one
        // blocked thread per such generator.
        let writer = std::thread::spawn(move || {
            if let Some(mut w) = stdin.take() {
                let _ = w.write_all(&bytes);
                // Dropped here, closing the pipe: a generator reading to EOF
                // would otherwise wait forever for input already written.
            }
            GenDrain::default()
        });
        let stop = Arc::new(AtomicBool::new(false));
        // SF-1: set once the generator is reaped. A byte that reaches a pipe
        // after that, and after the drain saw it empty, is a leftover's.
        let exited = Arc::new(AtomicBool::new(false));
        // CAPPED. `validate` applies `max_bytes` after the read completes, so
        // it bounds what is APPLIED and never what is buffered; a child
        // writing gigabytes would abort the process on allocation failure and
        // take the episode record with it.
        let out_t = drain_capped(
            job.child_mut().stdout.take(),
            MAX_GENERATOR_READ as u64,
            Arc::clone(&stop),
            Arc::clone(&exited),
        );
        let err_t = drain_capped(
            job.child_mut().stderr.take(),
            MAX_GENERATOR_READ as u64,
            Arc::clone(&stop),
            Arc::clone(&exited),
        );

        // A DEADLINE. `--budget` bounds STEPS, not wall time, and no budget
        // applies to a child process — so without this, one program that never
        // exits stops the loop forever.
        // R3: and never past the walk's deadline — the job is cut at
        // whichever comes first.
        let limit = match constraints.deadline {
            Some(d) => Self::timeout().min(d.saturating_duration_since(std::time::Instant::now())),
            None => Self::timeout(),
        };
        let deadline = std::time::Instant::now() + limit;
        let watched = loop {
            match job.has_exited() {
                Ok(true) => break Ok(false),
                Ok(false) if std::time::Instant::now() >= deadline => {
                    job.kill();
                    break Ok(true);
                }
                Ok(false) => std::thread::sleep(std::time::Duration::from_millis(20)),
                Err(e) => {
                    job.kill();
                    break Err(e);
                }
            }
        };
        let reaped = job.reap();
        exited.store(true, std::sync::atomic::Ordering::Release);
        let joined =
            axon_jobctl::join_within(axon_jobctl::DRAIN_GRACE, vec![out_t, err_t, writer], &stop);
        let status = match watched.and_then(|timed_out| reaped.map(|st| (timed_out, st))) {
            Ok((false, st)) => st,
            Ok((true, _)) => {
                return Err(GenerationFailure::Unavailable(format!(
                    "`{}` did not answer within {}ms",
                    self.program,
                    limit.as_millis()
                )))
            }
            Err(e) => {
                return Err(GenerationFailure::Unavailable(format!(
                    "`{}` could not be waited on: {e}",
                    self.program
                )))
            }
        };

        // FU-3: a lost read is not an answer — never parsed as an empty or
        // cut proposal.
        let (stdout, stderr) = read_answer(&self.program, joined)?;

        if !status.success() {
            // It RAN and refused. Declined, not Unavailable: the remedy is the
            // prompt or the task, not the installation.
            let why = String::from_utf8_lossy(&stderr);
            let why = why.trim();
            return Err(GenerationFailure::Declined(format!(
                "`{}` exited {}{}",
                self.program,
                status.code().unwrap_or(-1),
                if why.is_empty() {
                    String::new()
                } else {
                    format!(": {}", why.lines().next().unwrap_or(""))
                }
            )));
        }
        Ok(ProposedPatch {
            body: String::from_utf8_lossy(&stdout).to_string(),
            generator_id: self.id(),
        })
    }
}

#[cfg(test)]
mod drain_tests {
    use super::{
        drain_capped, generator_output, read_answer, readable_now, GenDrain, GenerationFailure,
    };
    use std::io::Write;
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    fn idle(bytes: &[u8]) -> Option<GenDrain> {
        Some(GenDrain {
            bytes: bytes.to_vec(),
            pending: false,
        })
    }

    /// Wait (at most 10 s) until the drain has emptied `fd`. Ordering in these
    /// tests comes from this wait, never from a wall-clock bound on the drain.
    fn until_drained(fd: std::os::fd::RawFd) {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while readable_now(fd) {
            assert!(
                std::time::Instant::now() < deadline,
                "the drain never emptied the pipe"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// A drain on a fresh socket pair: the write end, the read end's fd for
    /// [`until_drained`], the drain's flags, and its thread.
    struct Started {
        w: UnixStream,
        fd: std::os::fd::RawFd,
        stop: Arc<AtomicBool>,
        exited: Arc<AtomicBool>,
        h: std::thread::JoinHandle<GenDrain>,
    }

    /// Start a drain on a pipe already holding `before`, whose generator has
    /// (`exited`) or has not yet been reaped.
    fn started(before: &[u8], exited: bool) -> Started {
        let (r, mut w) = UnixStream::pair().unwrap();
        w.write_all(before).unwrap();
        let fd = r.as_raw_fd();
        let stop = Arc::new(AtomicBool::new(false));
        let exited = Arc::new(AtomicBool::new(exited));
        let h = drain_capped(Some(r), 1 << 20, Arc::clone(&stop), Arc::clone(&exited));
        Started {
            w,
            fd,
            stop,
            exited,
            h,
        }
    }

    /// Three times: wait until the drain has emptied the pipe, then write.
    /// Returns once the drain has read the last write.
    fn write_late(s: &mut Started) {
        for _ in 0..3 {
            until_drained(s.fd);
            std::thread::sleep(Duration::from_millis(100));
            s.w.write_all(b"x").unwrap();
        }
        until_drained(s.fd);
    }

    /// SF-1 (O-FU-01): the generator was reaped and its answer read; bytes a
    /// leftover writes after the drain saw the pipe empty are not part of the
    /// answer, even though nothing is pending when the drain is stopped.
    #[test]
    fn a_drain_written_to_after_exit_is_not_a_whole_answer() {
        let mut s = started(b"    n * 2\n", true);
        write_late(&mut s);
        s.stop.store(true, Ordering::Release);
        let d = s.h.join().unwrap();
        assert!(
            d.pending,
            "ATTACK: bytes written after the generator exited were taken as its whole answer: {d:?}"
        );
        drop(s.w);
    }

    /// SF-1 (O-FU-01): as above, but the late writer then closes the pipe.
    /// EOF does not make the late bytes part of the answer.
    #[test]
    fn a_late_write_then_eof_is_not_a_whole_answer() {
        let mut s = started(b"    n * 2\n", true);
        write_late(&mut s);
        drop(s.w);
        let d = s.h.join().unwrap();
        assert!(
            d.pending,
            "ATTACK: a late write followed by EOF was taken as the whole answer: {d:?}"
        );
    }

    /// SF-1 (O-FU-01): an empty pipe BEFORE the generator exits is just a
    /// generator that has not answered yet; its answer is kept.
    #[test]
    fn a_quiet_spell_before_exit_does_not_make_the_answer_late() {
        let mut s = started(b"", false);
        std::thread::sleep(Duration::from_millis(200));
        s.w.write_all(b"    n * 2\n").unwrap();
        until_drained(s.fd);
        s.exited.store(true, Ordering::Release);
        s.stop.store(true, Ordering::Release);
        let d = s.h.join().unwrap();
        assert!(
            !d.pending && d.bytes == b"    n * 2\n",
            "ATTACK: an answer written before the generator exited was rejected as a late write: \
             {d:?}"
        );
        drop(s.w);
    }

    /// FU-3, the NH1 leftover case: the generator answered, and something it
    /// left running holds the pipe without writing. The drain is stopped
    /// while idle and keeps the answer.
    #[test]
    fn a_drain_stopped_while_idle_keeps_its_bytes() {
        let (r, mut w) = UnixStream::pair().unwrap();
        w.write_all(b"    n * 2\n").unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let exited = Arc::new(AtomicBool::new(true));
        let h = drain_capped(Some(r), 1 << 20, Arc::clone(&stop), exited);
        let joined =
            axon_jobctl::join_within(std::time::Duration::from_millis(300), vec![h], &stop);
        let d = joined[0].as_ref().expect("a polling drain is joined");
        assert!(!d.pending, "{d:?}");
        assert_eq!(d.bytes, b"    n * 2\n");
        drop(w);
    }

    /// FU-3: a drain stopped while the pipe still holds data was cut
    /// mid-answer: it is marked pending, never a whole answer.
    #[test]
    fn a_drain_stopped_with_data_pending_is_not_a_whole_answer() {
        let (r, mut w) = UnixStream::pair().unwrap();
        w.write_all(b"    n * 2\n").unwrap();
        let stop = Arc::new(AtomicBool::new(true));
        let d = drain_capped(Some(r), 1 << 20, stop, Arc::new(AtomicBool::new(false)))
            .join()
            .unwrap();
        assert!(
            d.pending,
            "ATTACK: a generator drain stopped with data pending was taken as the whole answer: {d:?}"
        );
        drop(w);
    }

    /// FU-3: a DETACHED drain (`None`) or a pending one is a lost read, never
    /// an empty or cut proposal; the writer's slot is not consulted.
    #[test]
    fn a_detached_or_pending_drain_is_a_lost_read() {
        for joined in [
            vec![None, idle(b""), idle(b"")],
            vec![idle(b"    n * 2\n"), None, idle(b"")],
        ] {
            assert!(
                generator_output(joined).is_err(),
                "ATTACK: a detached generator drain was read as an answer"
            );
        }
        let pending = Some(GenDrain {
            bytes: b"    n".to_vec(),
            pending: true,
        });
        assert!(
            generator_output(vec![pending, idle(b""), None]).is_err(),
            "ATTACK: a generator drain stopped with data pending was taken as the whole answer"
        );
        assert_eq!(
            generator_output(vec![idle(b"    n * 2\n"), idle(b"e"), None]),
            Ok((b"    n * 2\n".to_vec(), b"e".to_vec()))
        );
    }

    /// FU-3 × propose (IA-5): a detached or pending drain is reported as
    /// `Unavailable` — the drain failed, not the generator — never as
    /// `Declined`, and never as an empty or cut answer.
    #[test]
    fn a_lost_read_is_unavailable_never_declined_or_empty() {
        let pending = || {
            Some(GenDrain {
                bytes: b"    n".to_vec(),
                pending: true,
            })
        };
        for joined in [
            vec![None, idle(b""), None],
            vec![pending(), idle(b""), None],
        ] {
            match read_answer("gen.sh", joined) {
                Err(GenerationFailure::Unavailable(why)) => assert!(
                    why.starts_with("`gen.sh` output could not be read to EOF"),
                    "{why}"
                ),
                other => {
                    panic!("ATTACK: a lost generator read was not reported Unavailable: {other:?}")
                }
            }
        }
        assert_eq!(
            read_answer("gen.sh", vec![idle(b"    n * 2\n"), idle(b""), None]),
            Ok((b"    n * 2\n".to_vec(), Vec::new()))
        );
    }
}
