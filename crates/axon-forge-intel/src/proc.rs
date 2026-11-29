//! The process trait: the only route by which the library runs a child process
//! (FI-1 signature; implementation with FI-7).
//!
//! `guard` and `bench` take a `&dyn ProcRunner`. The production implementation
//! spawns the child as a process group through `axon-jobctl`, enforces the
//! deadline and kills the whole group ([`GroupRunner`]); tests may pass a
//! scripted runner ([`ScriptedRunner`]).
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
//!
//! # What the production runner does not contain
//!
//! A process group is not a container: a descendant that leaves the group
//! (`setsid`) is not reached by a signal to the group. When the runner ends a
//! run itself (deadline or cancellation) it therefore reads the process tree
//! below the child from `/proc` before SIGTERM and once more after the grace,
//! and sends SIGKILL to every process found there that is still the same
//! process (same pid and same start time). What it found and could not
//! confirm ended is [`ProcOutcome::survivors`].
//!
//! Not covered, and so able to outlive a run:
//!
//! * a descendant whose parent had exited before the tree was read (a double
//!   fork, or anything outside the group that a leader which exits by itself
//!   leaves behind): it was re-parented and is no longer below the child;
//! * a process forked outside the group after the second reading;
//! * a process this user may not signal;
//! * anything, on a host without `/proc`.
//!
//! Containment that holds against these is the CX-13 isolation seam (FI-97),
//! which this crate does not provide.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::process::ExitStatusExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use axon_jobctl::Job;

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

impl ProcRequest {
    /// The default cap on each captured stream: 1 MiB.
    pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 1 << 20;

    /// A request for `program` with this deadline and nothing else: no
    /// arguments, the caller's working directory and environment, an empty
    /// standard input, no cancellation and the default output cap.
    pub fn new(program: impl Into<PathBuf>, deadline: Duration) -> Self {
        ProcRequest {
            program: program.into(),
            args: Vec::new(),
            cwd: None,
            env_remove: Vec::new(),
            env_set: Vec::new(),
            stdin: None,
            deadline,
            cancel: None,
            max_output_bytes: Self::DEFAULT_MAX_OUTPUT_BYTES,
        }
    }

    /// The same request with these arguments.
    pub fn with_args<S: Into<String>>(mut self, args: impl IntoIterator<Item = S>) -> Self {
        self.args = args.into_iter().map(Into::into).collect();
        self
    }

    /// The same request run in this directory.
    pub fn in_dir(mut self, cwd: impl Into<PathBuf>) -> Self {
        self.cwd = Some(cwd.into());
        self
    }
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
    /// Processes below the child that the runner found when it ended the run
    /// and could not confirm ended afterwards, ascending. Empty for a run
    /// that needed none killed and for one whose kills were all confirmed. An
    /// empty list is not a containment proof: see the module documentation.
    /// [`survivors_limitation`] is the text a row or a report carries for it.
    pub survivors: Vec<u32>,
}

/// Runs one child process to an outcome.
pub trait ProcRunner {
    /// Run `request` and return its outcome. Blocks until the child and its
    /// group have ended and been reaped.
    fn run(&self, request: &ProcRequest) -> ProcOutcome;
}

impl ProcOutcome {
    /// An outcome with the given end and nothing else: no output, zero elapsed
    /// time, no group, no survivor and no receipt. For scripted runners.
    pub fn ended(end: ProcEnd) -> Self {
        ProcOutcome {
            end,
            stdout: Vec::new(),
            stderr: Vec::new(),
            output_truncated: false,
            elapsed: Duration::ZERO,
            process_group: None,
            execution_receipt_ref: None,
            survivors: Vec::new(),
        }
    }

    /// The same outcome with this standard output.
    pub fn with_stdout(mut self, stdout: impl Into<Vec<u8>>) -> Self {
        self.stdout = stdout.into();
        self
    }

    /// The same outcome with this elapsed time.
    pub fn with_elapsed(mut self, elapsed: Duration) -> Self {
        self.elapsed = elapsed;
        self
    }
}

/// The limitation a row or a report carries for a run whose
/// [`ProcOutcome::survivors`] is not empty.
pub fn survivors_limitation(survivors: &[u32]) -> Option<String> {
    if survivors.is_empty() {
        return None;
    }
    let pids: Vec<String> = survivors.iter().map(u32::to_string).collect();
    Some(format!(
        "{} descendant process(es) could not be confirmed ended: pid {}",
        pids.len(),
        pids.join(", ")
    ))
}

// ── The production runner ───────────────────────────────────────────────────

/// SIGTERM, the same number on every Linux architecture and in POSIX.
const SIGTERM: i32 = 15;
/// SIGKILL, likewise.
const SIGKILL: i32 = 9;

/// How long the runner waits for the processes it killed one by one to be
/// gone before it reports them as survivors.
const KILL_CONFIRM: Duration = Duration::from_secs(2);

extern "C" {
    /// `killpg(2)` from the C library std already links. Declared here because
    /// the crate's dependency list (spec section 2) has no `libc`, and
    /// `axon_jobctl::Job` offers SIGKILL only. The group id is a typed
    /// integer; no external `kill` program is involved.
    fn killpg(pgrp: i32, sig: i32) -> i32;
    /// `kill(2)`, from the same library and for the same reason: one process
    /// that left the group is signalled by its pid, a typed integer.
    fn kill(pid: i32, sig: i32) -> i32;
}

/// Ask a whole process group to end. A child that forwards termination to
/// jobs of its own (`cortex` does: its generator and its checks run in their
/// own groups, which a SIGKILL of `cortex` would orphan) gets the chance to.
fn terminate_group(pgid: u32) {
    let Ok(pgid) = i32::try_from(pgid) else {
        return;
    };
    // 0 would name the caller's own group and 1 is init's: never signalled.
    if pgid > 1 {
        // SAFETY: `killpg` takes two integers and returns one. `pgid` is the
        // pid of a group leader this process spawned and has not reaped, so
        // the id cannot have been reused. A failure (the group is already
        // gone) needs no action: SIGKILL through the job follows.
        let _ = unsafe { killpg(pgid, SIGTERM) };
    }
}

/// What the runner reads of one `/proc/<pid>/stat` line.
struct Stat {
    pid: u32,
    /// Neither a zombie (exited, not yet reaped by its parent) nor dead.
    live: bool,
    ppid: u32,
    pgrp: u32,
    /// Start time in clock ticks since boot. With the pid it names one
    /// process: a reused pid has another start time.
    start: u64,
}

fn stat_of(pid: u32) -> Option<Stat> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // `pid (comm) state ppid pgrp ...`; comm may hold spaces and `)`.
    let mut fields = stat[stat.rfind(')')? + 1..].split_whitespace();
    let state = fields.next()?;
    let ppid = fields.next()?.parse().ok()?;
    let pgrp = fields.next()?.parse().ok()?;
    // `starttime` is field 22 of the line; the next one here is field 6.
    let start = fields.nth(16)?.parse().ok()?;
    Some(Stat {
        pid,
        live: !matches!(state, "Z" | "X"),
        ppid,
        pgrp,
        start,
    })
}

/// Every process `/proc` lists. Empty where there is no `/proc`.
fn processes() -> Vec<Stat> {
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter_map(|entry| entry.file_name().to_str()?.parse::<u32>().ok())
        .filter_map(stat_of)
        .collect()
}

/// Processes seen below a child: pid to start time.
type Tracked = BTreeMap<u32, u64>;

/// Add to `tracked` every process now below `leader` or below a process that
/// is tracked already and still the same process. The leader is not added:
/// the job holds it.
fn track_descendants(leader: u32, tracked: &mut Tracked) {
    let all = processes();
    let mut below: BTreeSet<u32> = all
        .iter()
        .filter(|p| tracked.get(&p.pid) == Some(&p.start))
        .map(|p| p.pid)
        .collect();
    below.insert(leader);
    // `/proc` is not listed parents first: repeat until nothing is added.
    loop {
        let before = below.len();
        for p in &all {
            if below.contains(&p.ppid) && below.insert(p.pid) {
                tracked.insert(p.pid, p.start);
            }
        }
        if below.len() == before {
            return;
        }
    }
}

/// Whether `pid` is still the live process that started at `start`.
fn still_runs(pid: u32, start: u64) -> bool {
    stat_of(pid).is_some_and(|s| s.live && s.start == start)
}

/// SIGKILL every tracked process that still runs, each by its pid: the ones
/// that left the leader's group are not reached by the group kill.
fn kill_tracked(tracked: &Tracked) {
    for (&pid, &start) in tracked {
        let Ok(raw) = i32::try_from(pid) else {
            continue;
        };
        // 0 would name the caller's own group and 1 is init: never signalled.
        if raw > 1 && still_runs(pid, start) {
            // SAFETY: `kill` takes two integers and returns one. `raw` is
            // positive, so exactly one process is named, and it was read as
            // the process tracked (same pid, same start time) immediately
            // before: the pid would have to be released and given out again
            // between that read and this call to name another process. A
            // failure (the process is gone, or may not be signalled) needs
            // no action here: what still runs is reported as a survivor.
            let _ = unsafe { kill(raw, SIGKILL) };
        }
    }
}

/// The tracked processes still running once [`KILL_CONFIRM`] has passed,
/// ascending. Returns as soon as none runs: death after SIGKILL is
/// asynchronous, and usually a matter of milliseconds.
fn unconfirmed(tracked: &Tracked) -> Vec<u32> {
    let end = Instant::now() + KILL_CONFIRM;
    loop {
        let running: Vec<u32> = tracked
            .iter()
            .filter(|(pid, start)| still_runs(**pid, **start))
            .map(|(pid, _)| *pid)
            .collect();
        if running.is_empty() || Instant::now() >= end {
            return running;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// The production [`ProcRunner`]: one child as the leader of its own process
/// group (`axon_jobctl::Job`), a deadline, a cancellation poll and an output
/// cap.
///
/// How a run ends:
///
/// * the leader exits by itself: whatever is left of its group is killed
///   (SIGKILL), the leader is reaped, the outcome is its exit code or signal;
/// * the deadline passes or cancellation is requested: the tree below the
///   leader is read from `/proc`, the group gets SIGTERM, then at most
///   [`GroupRunner::term_grace`] for the leader to go, the tree is read once
///   more, then SIGKILL to the group in every case and to every process read
///   from the tree that still runs (one that left the group included). The
///   outcome is [`ProcEnd::TimedOut`] or [`ProcEnd::Cancelled`] whatever the
///   leader's status was, and it lists the processes not confirmed ended.
///
/// The module documentation says what this does not contain.
///
/// Output past `max_output_bytes` is read and dropped, so a child that writes
/// without bound neither blocks on a full pipe nor grows this process.
#[derive(Debug, Clone)]
pub struct GroupRunner {
    term_grace: Duration,
}

impl GroupRunner {
    /// A runner with a termination grace of two seconds.
    pub fn new() -> Self {
        GroupRunner {
            term_grace: Duration::from_secs(2),
        }
    }

    /// The same runner with this upper bound on the wait between SIGTERM and
    /// SIGKILL. The wait ends as soon as the leader has exited.
    pub fn with_term_grace(mut self, grace: Duration) -> Self {
        self.term_grace = grace;
        self
    }

    /// The upper bound on the wait between SIGTERM and SIGKILL.
    pub fn term_grace(&self) -> Duration {
        self.term_grace
    }
}

impl Default for GroupRunner {
    fn default() -> Self {
        Self::new()
    }
}

/// What one pipe drain kept, and whether it dropped anything.
type Drained = (Vec<u8>, bool);

/// Read `pipe` to EOF (or until `stop`), keeping at most `cap` bytes.
fn drain<R>(mut pipe: R, cap: usize, stop: Arc<AtomicBool>) -> JoinHandle<Drained>
where
    R: Read + AsRawFd + Send + 'static,
{
    std::thread::spawn(move || {
        let fd = pipe.as_raw_fd();
        let mut kept = Vec::new();
        let mut truncated = false;
        let mut chunk = [0u8; 8192];
        while axon_jobctl::wait_readable(fd, &stop) {
            match pipe.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    let take = n.min(cap - kept.len());
                    kept.extend_from_slice(&chunk[..take]);
                    truncated |= take < n;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => break,
            }
        }
        (kept, truncated)
    })
}

/// Sleep one poll interval: short while the child is young, so a quick child
/// costs little, then 10 ms.
fn poll_sleep(since_spawn: Duration) {
    let ms = if since_spawn < Duration::from_millis(100) {
        1
    } else {
        10
    };
    std::thread::sleep(Duration::from_millis(ms));
}

impl ProcRunner for GroupRunner {
    fn run(&self, request: &ProcRequest) -> ProcOutcome {
        let started = Instant::now();
        let mut cmd = Command::new(&request.program);
        cmd.args(&request.args);
        if let Some(cwd) = &request.cwd {
            cmd.current_dir(cwd);
        }
        for key in &request.env_remove {
            cmd.env_remove(key);
        }
        for (key, value) in &request.env_set {
            cmd.env(key, value);
        }
        cmd.stdin(if request.stdin.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

        let mut job = match Job::spawn(&mut cmd) {
            Ok(job) => job,
            Err(e) => {
                let why = format!("cannot run `{}`: {e}", request.program.display());
                return ProcOutcome::ended(ProcEnd::SpawnFailed(why))
                    .with_elapsed(started.elapsed());
            }
        };
        let pgid = job.id();

        // All three pipes are serviced while the child runs: a child that
        // writes before it reads would otherwise block on a full pipe.
        let stop = Arc::new(AtomicBool::new(false));
        let mut handles: Vec<JoinHandle<Drained>> = Vec::with_capacity(3);
        let cap = request.max_output_bytes;
        let child = job.child_mut();
        if let Some(out) = child.stdout.take() {
            handles.push(drain(out, cap, Arc::clone(&stop)));
        }
        if let Some(err) = child.stderr.take() {
            handles.push(drain(err, cap, Arc::clone(&stop)));
        }
        if let (Some(bytes), Some(mut pipe)) = (request.stdin.clone(), child.stdin.take()) {
            // Dropping `pipe` at the end of the thread closes the child's
            // standard input. A child that never reads leaves this thread
            // blocked until the group is killed; a reader outside the group
            // leaves it detached by `join_within`.
            handles.push(std::thread::spawn(move || {
                let _ = pipe.write_all(&bytes);
                (Vec::new(), false)
            }));
        }

        let deadline = started.checked_add(request.deadline);
        let mut forced = None;
        loop {
            // An error here means the leader is no longer ours to wait for;
            // the reap below reports it.
            if job.has_exited().unwrap_or(true) {
                break;
            }
            if request
                .cancel
                .as_ref()
                .is_some_and(CancelToken::is_cancelled)
            {
                forced = Some(ProcEnd::Cancelled);
                break;
            }
            if deadline.is_some_and(|d| Instant::now() >= d) {
                forced = Some(ProcEnd::TimedOut);
                break;
            }
            poll_sleep(started.elapsed());
        }
        let mut tracked = Tracked::new();
        if forced.is_some() {
            // Before the signal: once the leader has gone, what it started
            // is re-parented and no longer found below it.
            track_descendants(pgid, &mut tracked);
            terminate_group(pgid);
            let grace_end = Instant::now() + self.term_grace;
            while !job.has_exited().unwrap_or(true) && Instant::now() < grace_end {
                std::thread::sleep(Duration::from_millis(2));
            }
            // And what was forked during the grace.
            track_descendants(pgid, &mut tracked);
        }
        // The whole group, in every case: descendants a normally-exited
        // leader left behind, and anything that ignored SIGTERM. The leader
        // is not reaped yet, so its pid still names this group.
        job.kill();
        kill_tracked(&tracked);
        let status = job.reap();
        let joined = axon_jobctl::join_within(axon_jobctl::DRAIN_GRACE, handles, &stop);
        let survivors = unconfirmed(&tracked);
        let elapsed = started.elapsed();

        let end = forced.unwrap_or_else(|| match status {
            Ok(status) => match (status.code(), status.signal()) {
                (Some(code), _) => ProcEnd::Exited(code),
                (None, Some(signal)) => ProcEnd::Signaled(signal),
                (None, None) => ProcEnd::SpawnFailed(format!("no exit status: {status}")),
            },
            Err(e) => ProcEnd::SpawnFailed(format!("the child could not be waited for: {e}")),
        });
        let mut streams = joined.into_iter();
        // A detached drain (`None`) lost what it read: reported as truncation.
        let mut stream = || streams.next().flatten();
        let (stdout, out_cut) = stream().unwrap_or((Vec::new(), true));
        let (stderr, err_cut) = stream().unwrap_or((Vec::new(), true));
        ProcOutcome {
            end,
            stdout,
            stderr,
            output_truncated: out_cut || err_cut,
            elapsed,
            process_group: Some(pgid),
            survivors,
            execution_receipt_ref: None,
        }
    }
}

// ── The scripted runner ─────────────────────────────────────────────────────

/// The function a [`ScriptedRunner`] answers with: the request and the
/// zero-based index of the call.
type Script = dyn Fn(&ProcRequest, usize) -> ProcOutcome + Send + Sync;

/// A [`ProcRunner`] that starts no process: every request is answered by a
/// function and recorded. For unit tests of `guard` and `bench`.
pub struct ScriptedRunner {
    script: Box<Script>,
    requests: Mutex<Vec<ProcRequest>>,
}

impl ScriptedRunner {
    /// A runner answering request number `n` (from zero) with
    /// `script(request, n)`.
    pub fn new(
        script: impl Fn(&ProcRequest, usize) -> ProcOutcome + Send + Sync + 'static,
    ) -> Self {
        ScriptedRunner {
            script: Box::new(script),
            requests: Mutex::new(Vec::new()),
        }
    }

    /// Every request received so far, in order.
    pub fn requests(&self) -> Vec<ProcRequest> {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

impl ProcRunner for ScriptedRunner {
    fn run(&self, request: &ProcRequest) -> ProcOutcome {
        let index = {
            let mut seen = self.requests.lock().unwrap_or_else(|e| e.into_inner());
            seen.push(request.clone());
            seen.len() - 1
        };
        (self.script)(request, index)
    }
}

// ── Showing that a group is gone ────────────────────────────────────────────

/// The pids of the live processes whose process group is `pgid`, read from
/// `/proc`. A zombie (exited, not yet reaped by its parent) is not counted.
/// Empty when no process of the group survives.
///
/// A descendant re-parented to init dies asynchronously after the group is
/// killed, so a caller asserting emptiness polls for a moment.
pub fn group_survivors(pgid: u32) -> Vec<u32> {
    let mut out: Vec<u32> = processes()
        .into_iter()
        .filter(|p| p.pgrp == pgid && p.live)
        .map(|p| p.pid)
        .collect();
    out.sort_unstable();
    out
}
