//! Whole-job cancellation, once per process.
//!
//! A supervisor that runs a child which can have descendants must kill the
//! JOB, not a pid: a `#!/bin/sh` script killed with `Child::kill` leaves the
//! `sleep` it started running, re-parented to init. [`Job::spawn`] makes the
//! child a process-group leader, so every descendant inherits its group and one
//! `killpg` ([`Job::kill`]) reaches all of them.
//!
//! The same move takes the job out of the supervisor's process group, and so
//! out of the terminal's foreground group: Ctrl-C no longer reaches it, and a
//! SIGTERM to the supervisor never did. [`forward_termination_signals`]
//! restores that reach: SIGINT, SIGTERM and SIGHUP to the supervisor become
//! SIGKILL to every registered job's group.
//!
//! # One copy per process
//!
//! The registry of running jobs, the termination flag and the signal handler
//! are process-global. Cargo builds one copy of this crate per binary however
//! many crates in it use [`Job`], so they exist once — which is why this is a
//! crate and not a module in each caller (a second copy would install a second
//! handler over the first, each knowing only its own registry).
//!
//! # Who installs the handler
//!
//! A binary's entry point calls [`forward_termination_signals`], with the
//! [`OnSignal`] mode that binary's exit semantics need: `cortex` and
//! `axon-intent` from `main` ([`OnSignal::Die`]). The one library caller is
//! `axon_os::cli::cmd_run` (the `axon-os run` verb, [`OnSignal::Continue`]),
//! which installs it just before it runs the job, so other `axon-os` verbs and
//! library users of axon-os keep their default dispositions. A binary that
//! spawns a [`Job`] and wants signals to reach it must make that call itself;
//! without it a [`Job`] is still killed as a group at its caller's deadline,
//! but a signal to the process leaves it running. [`Job::spawn`]'s
//! blocked-signal window and the
//! child's disposition reset are unconditional, so they are correct whether or
//! not a handler is installed.
//!
//! # Orphans (opt-in)
//!
//! A process group is not a container: a descendant that leaves the group
//! (`setsid`) is not reached by `killpg`, and once its parent has exited
//! nothing below the leader leads to it either. Linux lets a process stand in
//! for init there: a child subreaper (`PR_SET_CHILD_SUBREAPER`) is given
//! every descendant whose parent exits. Three calls build on that, and
//! nothing in this crate makes any of them for a caller:
//!
//! * [`become_child_subreaper`]: this process is given the orphans of its
//!   descendants, for the rest of its life;
//! * [`Job::spawn_subreaper`]: the job's LEADER is a subreaper as well, so
//!   while it lives the orphans of its job are its children and not this
//!   process's;
//! * [`kill_adopted`]: SIGKILL and reap everything that has been re-parented
//!   to this process.
//!
//! Together they say whose an orphan is without a table: one that has
//! reached this process was left by a leader that has ended, which is a job
//! its supervisor is ending, and the orphans of a job still running are not
//! here to be found. [`kill_adopted`] says what it takes for adopted and what
//! it spares.
//!
//! Current callers (`grep -rn axon_jobctl crates/*/src`): axon-os's legacy
//! adapter (`run_bounded_capped`, `cmd_run`), axon-intent's synthesizer and
//! `main`, axon-cortex's `CommandGenerator` and `cortex` `main`, and
//! axon-forge-intel's `GroupRunner`, the one caller that opts in to the
//! orphan calls.

use std::os::fd::RawFd;
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, ExitStatus};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

// ── Signal forwarding (G2d) ─────────────────────────────────────────────────

/// The signals forwarded to every running job, as SIGKILL to its group.
const TERMINATION_SIGNALS: [libc::c_int; 3] = [libc::SIGINT, libc::SIGTERM, libc::SIGHUP];

/// The process groups of the jobs running now, read by the signal handler.
/// Fixed-size and lock-free because a handler may neither allocate nor lock;
/// `0` is a free slot. Several jobs can be in flight at once (the test suites
/// run them on parallel threads). A job that finds every slot taken runs
/// unregistered: the handler cannot reach it, and a caller's poll loop kills it
/// on its next pass instead (it checks [`termination_signal`]).
static JOB_GROUPS: [AtomicI32; 64] = [const { AtomicI32::new(0) }; 64];

/// The first termination signal received (0: none).
static TERMINATION: AtomicI32 = AtomicI32::new(0);

/// What the handler does once the jobs are killed. One process-global value,
/// set by the first [`forward_termination_signals`] (0: no handler installed).
static MODE: AtomicU8 = AtomicU8::new(0);
const MODE_CONTINUE: u8 = 1;
const MODE_DIE: u8 = 2;

/// What a forwarded termination signal does to the supervisor itself, after it
/// has SIGKILLed every registered job group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnSignal {
    /// The supervisor keeps running: the signal only sets the flag
    /// [`termination_signal`] reads. For a process that owns its signal
    /// handling — `axon-os run` lets its poll loop observe the job's death,
    /// writes the run record, and only then exits 128+signal.
    Continue,
    /// The supervisor then dies by the same signal, as it would have without a
    /// handler: the handler resets the signal's disposition to the default and
    /// raises it. For a process with no record to write and nothing to resume
    /// (`cortex`, `axon-intent`); a [`Continue`](OnSignal::Continue) flag would
    /// be read by no poll loop and swallow Ctrl-C.
    Die,
}

impl OnSignal {
    fn code(self) -> u8 {
        match self {
            OnSignal::Continue => MODE_CONTINUE,
            OnSignal::Die => MODE_DIE,
        }
    }
}

/// The signal handler. Async-signal-safe calls only: atomics, `killpg`,
/// `sigaction`, `raise`, and errno, which it saves and restores (a handler must
/// not clobber the errno of the code it interrupted).
extern "C" fn on_termination_signal(sig: libc::c_int) {
    // SAFETY: `__errno_location` returns this thread's errno slot.
    let errno = unsafe { *libc::__errno_location() };
    // The flag FIRST: the poll loop that sees the job die must see why.
    let _ = TERMINATION.compare_exchange(0, sig, Ordering::SeqCst, Ordering::SeqCst);
    kill_running_jobs();
    if MODE.load(Ordering::SeqCst) == MODE_DIE {
        // Every termination signal is blocked while this handler runs (its
        // `sa_mask`), so the raised signal stays pending until the handler
        // returns and is then delivered under the default disposition.
        // SAFETY: `sigaction` and `raise` are async-signal-safe.
        unsafe {
            set_disposition(sig, libc::SIG_DFL);
            libc::raise(sig);
        }
    }
    // SAFETY: as above.
    unsafe { *libc::__errno_location() = errno };
}

fn handler_address() -> libc::sighandler_t {
    on_termination_signal as extern "C" fn(libc::c_int) as libc::sighandler_t
}

/// The current disposition of `sig` (None if it cannot be read).
///
/// # Safety
/// Async-signal-safe (`sigaction` only); callable in a forked child.
unsafe fn disposition(sig: libc::c_int) -> Option<libc::sighandler_t> {
    let mut cur: libc::sigaction = std::mem::zeroed();
    (libc::sigaction(sig, std::ptr::null(), &mut cur) == 0).then_some(cur.sa_sigaction)
}

/// Set `sig`'s disposition to `handler`, with every termination signal blocked
/// while it runs and interrupted syscalls restarted.
///
/// # Safety
/// Async-signal-safe (`sigaction` only); callable in a forked child.
unsafe fn set_disposition(sig: libc::c_int, handler: libc::sighandler_t) {
    let mut act: libc::sigaction = std::mem::zeroed();
    act.sa_sigaction = handler;
    act.sa_flags = libc::SA_RESTART;
    act.sa_mask = termination_mask();
    libc::sigaction(sig, &act, std::ptr::null_mut());
}

/// The set of [`TERMINATION_SIGNALS`].
fn termination_mask() -> libc::sigset_t {
    // SAFETY: `sigemptyset` initialises the set before `sigaddset` reads it.
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        for sig in TERMINATION_SIGNALS {
            libc::sigaddset(&mut set, sig);
        }
        set
    }
}

/// Set this thread's signal mask (`how`: `SIG_BLOCK` / `SIG_SETMASK`) and
/// return the previous one.
///
/// # Safety
/// Async-signal-safe (`pthread_sigmask` only); callable in a forked child.
unsafe fn swap_thread_mask(how: libc::c_int, set: &libc::sigset_t) -> libc::sigset_t {
    let mut old: libc::sigset_t = std::mem::zeroed();
    libc::pthread_sigmask(how, set, &mut old);
    old
}

/// Forward SIGINT, SIGTERM and SIGHUP to every running [`Job`], as SIGKILL to
/// its process group, instead of letting them kill the supervisor alone; then
/// do what `mode` says.
///
/// Call it from a binary's `main`, never from library code (see the crate
/// docs). A signal already IGNORED stays ignored, so `nohup <binary>` still
/// outlives its terminal.
///
/// The first call sets the mode for the process. A later call with the same
/// mode is a no-op; a later call with a DIFFERENT mode panics: one handler
/// serves the whole process, and a silent last-wins would let one caller's
/// choice change another's exit semantics.
pub fn forward_termination_signals(mode: OnSignal) {
    match MODE.compare_exchange(0, mode.code(), Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => {}
        Err(prev) if prev == mode.code() => return,
        Err(_) => panic!(
            "forward_termination_signals({mode:?}): this process already forwards \
             termination signals in the other mode; one binary must choose one"
        ),
    }
    for sig in TERMINATION_SIGNALS {
        // SAFETY: reads and sets this process's dispositions; the handler is
        // async-signal-safe.
        unsafe {
            if disposition(sig) == Some(libc::SIG_IGN) {
                continue;
            }
            set_disposition(sig, handler_address());
        }
    }
}

/// SIGKILL the process group of every [`Job`] registered now. Async-signal-
/// safe (atomics and `killpg` only). The termination handler calls it, and
/// so does a supervisor's own hard-deadline watchdog (cortex NH-R1 E3), which
/// must stop the running check and generator before it restores and exits.
pub fn kill_running_jobs() {
    for slot in &JOB_GROUPS {
        let pgid = slot.load(Ordering::SeqCst);
        // `killpg(0)` is the SUPERVISOR's own group and 1 is init's: a free
        // slot (0) must never reach the call.
        if pgid > 1 {
            // SAFETY: plain syscall on a pgid registered by `Job::spawn`.
            unsafe { libc::killpg(pgid, libc::SIGKILL) };
        }
    }
}

/// The termination signal this process has received since
/// [`forward_termination_signals`], if any (the first, if several).
pub fn termination_signal() -> Option<i32> {
    match TERMINATION.load(Ordering::SeqCst) {
        0 => None,
        sig => Some(sig),
    }
}

// ── The job ─────────────────────────────────────────────────────────────────

/// A job's slot in [`JOB_GROUPS`]; dropping it frees the slot.
///
/// Dropped BEFORE the job is reaped: while its leader is an unreaped zombie
/// the pid cannot be reused, so the handler can never signal a group that the
/// kernel has since given to an unrelated process.
struct JobGroupSlot(Option<&'static AtomicI32>);

impl JobGroupSlot {
    fn register(pgid: i32) -> JobGroupSlot {
        JobGroupSlot(JOB_GROUPS.iter().find(|s| {
            s.compare_exchange(0, pgid, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
        }))
    }
}

impl Drop for JobGroupSlot {
    fn drop(&mut self) {
        if let Some(slot) = self.0 {
            slot.store(0, Ordering::SeqCst);
        }
    }
}

/// The leaders spawned here and not yet reaped: what [`kill_adopted`] must
/// not take for a process re-parented to this one. A pid is listed from its
/// spawn until its [`Job`]'s wait has returned, and twice if the kernel gives
/// it to a new leader between that return and the removal.
static UNREAPED: Mutex<Vec<i32>> = Mutex::new(Vec::new());

/// Held shared from before a spawn's fork until its leader is listed in
/// [`UNREAPED`], and exclusively while [`kill_adopted`] reads `/proc` and
/// signals what it finds: a child it finds unlisted is then never a leader on
/// its way into the list.
static SPAWNING: RwLock<()> = RwLock::new(());

fn unreaped() -> MutexGuard<'static, Vec<i32>> {
    // Every critical section leaves the list whole, so one that panicked
    // (it cannot, short of an allocation failure) poisons nothing of value.
    UNREAPED.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A job's entry in [`UNREAPED`]; dropping it removes the entry.
///
/// Dropped AFTER the job is reaped (it is a field of [`Job`], which reaps
/// before its fields go), where [`JobGroupSlot`] is dropped before: until the
/// wait returns, the leader is a child of this process that only its job may
/// reap.
struct UnreapedLeader(i32);

impl Drop for UnreapedLeader {
    fn drop(&mut self) {
        let mut listed = unreaped();
        if let Some(at) = listed.iter().position(|pid| *pid == self.0) {
            listed.swap_remove(at);
        }
    }
}

/// A child running as the leader of its own process group, registered with
/// the termination handler until it is reaped.
///
/// Dropping a `Job` that was not [`reap`](Job::reap)ed kills its group, frees
/// its slot and then reaps it, so an early return cannot leak a registered,
/// running job.
pub struct Job {
    child: Child,
    slot: Option<JobGroupSlot>,
    reaped: bool,
    _unreaped: UnreapedLeader,
}

impl Job {
    /// Spawn `cmd` as a process-group leader and register its group.
    ///
    /// The termination signals are blocked in this thread across the spawn
    /// and the registration, so the handler cannot run HERE between the fork
    /// and the registration. Another thread can take the signal in that
    /// window, and the handler then does not see the new group. Under
    /// [`OnSignal::Continue`] the caller's poll loop that checks
    /// [`termination_signal`] covers it (it kills the job itself). Under
    /// [`OnSignal::Die`] nothing does: the process dies by the signal and the
    /// just-spawned job is ORPHANED, running on in its own group.
    /// Any thread that does not block the signal can take it: a pipe-drain
    /// thread, a detached stdin writer, a thread of the caller's own.
    ///
    /// The child inherits the blocked mask — std no longer resets the mask on
    /// spawn — so its `pre_exec` restores the mask this thread had, after
    /// resetting any disposition that is our handler to the default: the
    /// forked copy would otherwise run it, against its copy of the registry,
    /// between the unblock and the exec.
    ///
    /// Stdio, environment and arguments are the caller's: set them on `cmd`
    /// first.
    pub fn spawn(cmd: &mut Command) -> std::io::Result<Job> {
        // KILL THE JOB, NOT A PID: as a group leader, every descendant the
        // child spawns inherits its group, and one `killpg` reaches them all.
        cmd.process_group(0);
        // Shared with every other spawn, exclusive of `kill_adopted`: between
        // the fork and its entry in `UNREAPED` the leader is a child of this
        // process that no job is yet known to hold.
        let spawning = SPAWNING.read().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: changes only this thread's mask; restored below on every path.
        let restore = unsafe { swap_thread_mask(libc::SIG_BLOCK, &termination_mask()) };
        let handler = handler_address();
        // SAFETY: the hook runs in the forked child before exec and calls only
        // `sigaction` and `pthread_sigmask`, both async-signal-safe.
        unsafe {
            cmd.pre_exec(move || {
                for sig in TERMINATION_SIGNALS {
                    if disposition(sig) == Some(handler) {
                        set_disposition(sig, libc::SIG_DFL);
                    }
                }
                swap_thread_mask(libc::SIG_SETMASK, &restore);
                Ok(())
            });
        }
        let spawned = cmd.spawn().map(|child| {
            let pid = child.id() as i32;
            unreaped().push(pid);
            let slot = JobGroupSlot::register(pid);
            Job {
                child,
                slot: Some(slot),
                reaped: false,
                _unreaped: UnreapedLeader(pid),
            }
        });
        drop(spawning);
        // SAFETY: as above.
        unsafe { swap_thread_mask(libc::SIG_SETMASK, &restore) };
        spawned
    }

    /// [`Job::spawn`], with the leader a child subreaper
    /// (`PR_SET_CHILD_SUBREAPER`, set between the fork and the exec, which
    /// keeps it): for as long as the leader lives, a descendant of the job
    /// whose parent exits becomes the LEADER's child, not init's and not this
    /// process's. When the leader ends, what it leaves goes to the next
    /// subreaper above it: this process, if it called
    /// [`become_child_subreaper`], where [`kill_adopted`] finds it.
    ///
    /// What the job's program can see of it: children it did not start. One
    /// that ends stays a zombie until the program reaps it or ends itself, a
    /// `wait` for any child can return one, and a program that waits until it
    /// has no child left waits for them too.
    ///
    /// A leader that cannot be made a subreaper is not started, and the error
    /// is `prctl`'s. Where there is no such thing (not Linux) this is
    /// [`Job::spawn`].
    pub fn spawn_subreaper(cmd: &mut Command) -> std::io::Result<Job> {
        #[cfg(target_os = "linux")]
        // SAFETY: the hook runs in the forked child before exec and makes one
        // `prctl` call, a plain system call (async-signal-safe).
        unsafe {
            cmd.pre_exec(set_child_subreaper);
        }
        Job::spawn(cmd)
    }

    /// The leader's pid, which is also the job's process-group id.
    pub fn id(&self) -> u32 {
        self.child.id()
    }

    /// The leader's `Child`, for its pipes. Never wait on it directly: the
    /// slot must be freed first ([`Job::reap`]).
    pub fn child_mut(&mut self) -> &mut Child {
        &mut self.child
    }

    /// SIGKILL the job's whole process GROUP. Does not reap: [`Job::reap`]
    /// frees the registry slot first.
    ///
    /// Falls back to killing the leader alone if the group signal fails, so a
    /// platform or permission quirk degrades to a direct-child kill rather than
    /// to no kill at all. The leader's pid IS the group id.
    ///
    /// `killpg(2)` DIRECTLY — never an external `kill -KILL -<pid>`.
    ///
    /// That form was in axon-intent's synthesizer, and it took down whole
    /// machines. procps `kill` parses `-<pid>` as ANOTHER OPTION, not a
    /// process group: it reads the leading digit(s) of it as a SIGNAL NUMBER
    /// and then uses that as the pid. Traced with strace on this host:
    ///
    /// ```text
    ///     kill -CONT -5881   ->  kill(-5, SIGCONT)
    ///     kill -CONT -6032   ->  kill(-6, SIGCONT)
    ///     kill -CONT -12345  ->  kill(-1, SIGCONT)      <- EVERY process
    ///     kill -CONT -- -5881 -> kill(-5881, SIGCONT)   <- what was meant
    /// ```
    ///
    /// So a timed-out child with pid 5881 sent SIGKILL to process GROUP 5, and
    /// many pids sent it to `-1` — every process the caller may signal, which
    /// as root is all of them. That is what happened at 2026-09-25 11:39:18:
    /// the journal records cron, dbus, journald, sshd, docker, tailscaled and
    /// seven more services "code=killed, status=9/KILL" in the same second the
    /// gate reached that test, with 105 GB of memory free and no OOM. It
    /// happened again when the test was run on its own, and closed every WSL
    /// window.
    ///
    /// The syscall takes the group id as a typed integer, so there is nothing
    /// to misparse.
    pub fn kill(&mut self) {
        let pid = self.child.id() as i32;
        // SAFETY: `killpg` takes a pgid and a signal and returns an int; the
        // child is a group leader so `pid` is its pgid. A failure (ESRCH: the
        // group is already gone) is not actionable here.
        let rc = unsafe { libc::killpg(pid, libc::SIGKILL) };
        if rc != 0 {
            let _ = self.child.kill();
        }
    }

    /// SIGTERM the job's whole process GROUP: a request to end, where
    /// [`Job::kill`] is the end. For a job that forwards termination to jobs
    /// of its own (`cortex` does: its generator and its checks run in their
    /// own groups, which a SIGKILL of `cortex` alone would orphan). Nothing is
    /// waited for and nothing is reaped: the caller gives the job its grace,
    /// then calls [`Job::kill`] and [`Job::reap`].
    ///
    /// `killpg(2)` directly, for the reason given at [`Job::kill`], and with
    /// its fallback: the leader alone if the group signal fails. A group id
    /// of 0 would name the caller's own group and 1 is init's, so neither is
    /// ever signalled.
    pub fn terminate(&self) {
        let pid = self.child.id() as i32;
        if pid > 1 {
            // SAFETY: both calls take two integers and return one. The child
            // is a group leader, so `pid` is its pgid, and this job has not
            // reaped it, so the id cannot have been given to another process.
            // A failure of both (the group is already gone) is not actionable
            // here.
            unsafe {
                if libc::killpg(pid, libc::SIGTERM) != 0 {
                    libc::kill(pid, libc::SIGTERM);
                }
            }
        }
    }

    /// Has the job's leader exited? Asked WITHOUT reaping it (`WNOWAIT`), so
    /// its registry slot can be freed before the reap ([`Job::reap`]).
    pub fn has_exited(&self) -> std::io::Result<bool> {
        // SAFETY: a zeroed siginfo_t is valid; waitid fills it for a child of ours.
        let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            libc::waitid(
                libc::P_PID,
                self.child.id(),
                &mut info,
                libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
            )
        };
        if rc != 0 {
            let e = std::io::Error::last_os_error();
            if e.kind() == std::io::ErrorKind::Interrupted {
                return Ok(false);
            }
            return Err(e);
        }
        // WNOHANG with nothing to report leaves si_pid zero (the struct was zeroed).
        // SAFETY: si_pid is valid to read for a SIGCHLD-shaped siginfo.
        Ok(unsafe { info.si_pid() } != 0)
    }

    /// Free the job's registry slot, THEN wait for its leader (see
    /// `JobGroupSlot`). Blocks until the leader exits; descendants that are
    /// still running are not waited for.
    pub fn reap(mut self) -> std::io::Result<ExitStatus> {
        self.slot = None;
        self.reaped = true;
        self.child.wait()
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        if !self.reaped {
            self.kill();
            self.slot = None;
            let _ = self.child.wait();
        }
    }
}

// ── Orphans (opt-in) ────────────────────────────────────────────────────────

/// Whether [`become_child_subreaper`] has succeeded in this process.
#[cfg(target_os = "linux")]
static SUBREAPER: AtomicBool = AtomicBool::new(false);

/// Held by the one [`kill_adopted`] running: what it has signalled is then
/// reaped by it alone, so a pid it waits for is never one that another call
/// released and the kernel gave to a new child.
#[cfg(target_os = "linux")]
static SWEEPING: Mutex<()> = Mutex::new(());

/// Make the calling process a child subreaper. One `prctl` call, so
/// async-signal-safe: it is also the `pre_exec` hook of
/// [`Job::spawn_subreaper`].
#[cfg(target_os = "linux")]
fn set_child_subreaper() -> std::io::Result<()> {
    let on: libc::c_ulong = 1;
    let unused: libc::c_ulong = 0;
    // SAFETY: `prctl(PR_SET_CHILD_SUBREAPER)` takes integers only and sets
    // one flag of the calling process.
    let rc = unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, on, unused, unused, unused) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

/// Make this process a child subreaper (`PR_SET_CHILD_SUBREAPER`) for the
/// rest of its life: a descendant whose parent exits is re-parented to its
/// nearest living ancestor that is a subreaper, and from now on this process
/// is one. [`kill_adopted`] then finds what has arrived.
///
/// OPT-IN, and a choice for the whole process: nothing in this crate calls
/// it, and it belongs to a caller that owns every child the process starts.
/// After it,
///
/// * an orphan of ANY child comes here instead of to init (of a plain
///   [`Job`] and of a `std::process::Command` too), stays a zombie once it
///   has ended, and is killed and reaped by the next [`kill_adopted`];
/// * so a process that opts in starts its jobs with
///   [`Job::spawn_subreaper`]: their orphans stay with the job while its
///   leader lives.
///
/// Idempotent. Fails with `prctl`'s error where the kernel refuses, and with
/// [`std::io::ErrorKind::Unsupported`] where there is no such thing (not
/// Linux).
pub fn become_child_subreaper() -> std::io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        set_child_subreaper()?;
        SUBREAPER.store(true, Ordering::SeqCst);
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err(std::io::ErrorKind::Unsupported.into())
    }
}

/// SIGKILL and reap every process that has been re-parented to this process,
/// and what is re-parented to it as those end, until a reading of `/proc`
/// finds none. Returns the pids it could not confirm ended, ascending: one
/// it may not signal, and one still running `confirm` after the call began.
/// Empty when all are gone, and in a process that has not called
/// [`become_child_subreaper`], where the call does nothing: nothing can have
/// been re-parented to it.
///
/// # What is taken for adopted
///
/// A child of this process (the parent in its `/proc/<pid>/stat`) that
///
/// * is not the leader of a [`Job`] spawned and not yet reaped, running or
///   ended; and
/// * is outside this process's own process group.
///
/// The second rule spares what this process started itself without a
/// [`Job`]: a plain `Command` child stays in its parent's group, while a
/// job's descendants are in the job's group or in one they made. It also
/// spares a descendant that moved itself into this process's group, and it
/// does NOT spare a child started in a group of its own by other means than
/// a [`Job`].
///
/// # Whose orphans
///
/// No table says which job an orphan came from, and none is needed where
/// every job was started with [`Job::spawn_subreaper`]: while a leader lives
/// its job's orphans are its own children, so everything found here was left
/// by a leader that has ENDED, a job its supervisor is ending. A supervisor
/// calls this after [`Job::reap`]. The call takes what its job left, and may
/// take what another job that ended at the same moment left (that job's own
/// call then finds it gone). It does not take a descendant of a job whose
/// leader still runs, unless that leader gave up being a subreaper or made a
/// child its parent's (`CLONE_PARENT`).
///
/// # Pids
///
/// An adopted process is this process's child: once it ends it stays a
/// zombie, its pid its own, until this function reaps it. Calls are
/// serialised, and nothing else in a process that opts in may wait for a
/// child it did not start.
pub fn kill_adopted(confirm: Duration) -> Vec<u32> {
    #[cfg(target_os = "linux")]
    {
        if !SUBREAPER.load(Ordering::SeqCst) {
            return Vec::new();
        }
        let _sweeping = SWEEPING.lock().unwrap_or_else(PoisonError::into_inner);
        let end = Instant::now() + confirm;
        // Signalled and not yet reaped, and what refused the signal.
        let mut pending: Vec<i32> = Vec::new();
        let mut refused: Vec<i32> = Vec::new();
        loop {
            pending.retain(|pid| !reaped(*pid));
            if pending.is_empty() {
                // All that was signalled has ended, and what those had
                // started has been re-parented here: read again.
                if has_children() {
                    signal_adopted(&mut pending, &mut refused);
                }
                if pending.is_empty() {
                    break;
                }
            }
            if Instant::now() >= end {
                break;
            }
            // Death after SIGKILL is asynchronous, and usually a matter of
            // less than a millisecond.
            std::thread::sleep(Duration::from_millis(1));
        }
        pending.append(&mut refused);
        pending.sort_unstable();
        pending.into_iter().map(|pid| pid as u32).collect()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = confirm;
        Vec::new()
    }
}

/// Whether this process has a child at all, running or ended and not reaped.
/// One system call: the common case of [`kill_adopted`] (no child left, so
/// nothing adopted) then reads nothing from `/proc`.
#[cfg(target_os = "linux")]
fn has_children() -> bool {
    // SAFETY: a zeroed siginfo_t is valid for waitid to fill, and WNOWAIT
    // leaves whatever child it reports unreaped.
    let rc = unsafe {
        let mut info: libc::siginfo_t = std::mem::zeroed();
        libc::waitid(
            libc::P_ALL,
            0,
            &mut info,
            libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
        )
    };
    rc == 0 || std::io::Error::last_os_error().raw_os_error() != Some(libc::ECHILD)
}

/// Reap `pid`, a child [`kill_adopted`] has signalled, if it has ended.
/// False while it still runs.
#[cfg(target_os = "linux")]
fn reaped(pid: i32) -> bool {
    let mut status = 0;
    // SAFETY: `waitpid` takes a pid, a place for the status and flags. `pid`
    // was read as a child of this process that no job holds, and only the
    // one running `kill_adopted` reaps such a child, so the pid still names
    // it. Any answer but "still running" ends the wait for it: reaped, or
    // (ECHILD) no longer this process's to reap.
    unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) != 0 }
}

/// The parent and the process group in one `/proc/<pid>/stat` line:
/// `pid (comm) state ppid pgrp ...`. The name is the process's to choose and
/// may hold spaces, `)` and bytes that are not UTF-8, so the fields are read
/// from the last `)` on.
#[cfg(target_os = "linux")]
fn parent_and_group(stat: &[u8]) -> Option<(i32, i32)> {
    let after = &stat[stat.iter().rposition(|b| *b == b')')? + 1..];
    let mut fields = after
        .split(|b| b.is_ascii_whitespace())
        .filter(|field| !field.is_empty())
        .skip(1)
        .map(|field| std::str::from_utf8(field).ok()?.parse::<i32>().ok());
    Some((fields.next()??, fields.next()??))
}

/// One reading of `/proc`: SIGKILL every process adopted by this process
/// (see [`kill_adopted`]) that is in neither list yet, and list it: in
/// `pending` to be reaped, in `refused` if it may not be signalled.
#[cfg(target_os = "linux")]
fn signal_adopted(pending: &mut Vec<i32>, refused: &mut Vec<i32>) {
    use std::fmt::Write as _;
    use std::io::Read as _;

    let me = std::process::id() as i32;
    // SAFETY: takes nothing and returns the caller's process group.
    let own_group = unsafe { libc::getpgrp() };
    let _no_spawn = SPAWNING.write().unwrap_or_else(PoisonError::into_inner);
    let leaders = unreaped();
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return;
    };
    let mut path = String::new();
    let mut stat = Vec::new();
    for entry in entries.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.parse::<i32>().ok())
        else {
            continue;
        };
        // 0 would name the caller's own group and 1 is init: never signalled.
        if pid <= 1 || leaders.contains(&pid) || pending.contains(&pid) || refused.contains(&pid) {
            continue;
        }
        path.clear();
        stat.clear();
        let _ = write!(path, "/proc/{pid}/stat");
        let read = std::fs::File::open(&path).and_then(|mut file| file.read_to_end(&mut stat));
        if read.is_err() {
            continue; // gone since it was listed
        }
        match parent_and_group(&stat) {
            Some((parent, group)) if parent == me && group != own_group => {}
            _ => continue,
        }
        // SAFETY: `kill` takes two integers and returns one. `pid` is
        // positive, so it names one process: a child of this process, read
        // as such just above, that no job holds (no spawn is in flight and
        // every unreaped leader is listed). It stays this process's child,
        // its pid its own, until `kill_adopted` reaps it.
        if unsafe { libc::kill(pid, libc::SIGKILL) } == 0 {
            pending.push(pid);
        } else {
            refused.push(pid);
        }
    }
}

// ── Time-bounded drains (G2c) ───────────────────────────────────────────────

/// How long a caller lets its drains run on once the job has been reaped.
/// Normally no time is spent here: every writer is gone, so the pipes are
/// already at EOF. A descendant that left the job's group (`setsid`), or one
/// left running after a normal exit, can keep a pipe open; it used to block
/// the join, and so the supervisor, until it chose to exit.
pub const DRAIN_GRACE: Duration = Duration::from_secs(2);

/// How long [`join_within`] waits for a stopped thread to notice `stop`. A
/// drain that polls with [`wait_readable`] returns within one poll interval
/// (50 ms); a thread that does not poll (a blocked writer) is detached.
const STOP_GRACE: Duration = Duration::from_secs(1);

/// Wait until `fd` is readable or at EOF (true), or `stop` is set (false).
pub fn wait_readable(fd: RawFd, stop: &AtomicBool) -> bool {
    loop {
        if stop.load(Ordering::Acquire) {
            return false;
        }
        let mut p = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one valid pollfd for a descriptor the calling drain owns.
        let n = unsafe { libc::poll(&mut p, 1, 50) };
        if n > 0 {
            return true; // data, EOF or an error: the read says which
        }
        if n < 0 && std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
            return true; // poll itself failed: let the read fail and end the drain
        }
    }
}

/// Join `handles`, waiting at most `grace` for all of them to finish, then set
/// `stop` and give them `STOP_GRACE` more. A handle that finished is joined
/// (`Some`, or `None` if its thread panicked); one that has not is DETACHED
/// (`None`) — it can no longer hold the caller up.
///
/// Drains should poll with [`wait_readable`] on the same `stop`, so they
/// return what they read within one poll interval of it.
pub fn join_within<T>(
    grace: Duration,
    handles: Vec<JoinHandle<T>>,
    stop: &AtomicBool,
) -> Vec<Option<T>> {
    let all_done = |hs: &[JoinHandle<T>]| hs.iter().all(|h| h.is_finished());
    let deadline = Instant::now() + grace;
    while !all_done(&handles) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    stop.store(true, Ordering::Release);
    let deadline = Instant::now() + STOP_GRACE;
    while !all_done(&handles) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    handles
        .into_iter()
        .map(|h| {
            if h.is_finished() {
                h.join().ok()
            } else {
                None // dropping a JoinHandle detaches its thread
            }
        })
        .collect()
}

#[cfg(test)]
fn registered(pgid: i32) -> bool {
    JOB_GROUPS.iter().any(|s| s.load(Ordering::SeqCst) == pgid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::process::ExitStatusExt;
    use std::path::{Path, PathBuf};
    use std::process::Stdio;

    /// Selects the re-executed copy of this test binary's role. Test-only, so
    /// not `AXON_*`: the env registry (axon-core `env_registry.rs`) lists the
    /// controls a shipped binary reads, and no shipped binary reads these.
    const ROLE: &str = "JOBCTL_TEST_ROLE";
    const DIR: &str = "JOBCTL_TEST_DIR";

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("axon-jobctl-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A live process whose command line is exactly `argv`, read from a pid
    /// file. `/proc/<pid>/cmdline` (not `kill(pid, 0)`): a zombie and a reused
    /// pid both read as gone. Dropping it kills whatever is left.
    struct Tracked {
        pid: i32,
        cmdline: Vec<u8>,
    }

    impl Tracked {
        fn wait_alive(pid_file: &Path, argv: &[&str]) -> Tracked {
            let cmdline: Vec<u8> = argv
                .iter()
                .flat_map(|a| a.bytes().chain(std::iter::once(0)))
                .collect();
            let deadline = Instant::now() + Duration::from_secs(20);
            loop {
                let pid = std::fs::read_to_string(pid_file)
                    .ok()
                    .and_then(|s| s.trim().parse::<i32>().ok());
                // Not a `Tracked` until it is seen alive: dropping one kills
                // what it names, and a shell that becomes `argv` between the
                // look here and the look in the drop would be killed by the
                // wait for it.
                if let Some(pid) = pid.filter(|&p| runs(p, &cmdline)) {
                    return Tracked { pid, cmdline };
                }
                assert!(
                    Instant::now() < deadline,
                    "{} never named a live `{}`",
                    pid_file.display(),
                    argv.join(" ")
                );
                std::thread::sleep(Duration::from_millis(20));
            }
        }

        fn alive(&self) -> bool {
            runs(self.pid, &self.cmdline)
        }

        fn gone_within(&self, d: Duration) -> bool {
            let deadline = Instant::now() + d;
            while self.alive() {
                if Instant::now() >= deadline {
                    return false;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            true
        }
    }

    /// Is `pid` a live process whose command line is exactly `cmdline`?
    fn runs(pid: i32, cmdline: &[u8]) -> bool {
        std::fs::read(format!("/proc/{pid}/cmdline")).is_ok_and(|c| c == cmdline)
    }

    impl Drop for Tracked {
        fn drop(&mut self) {
            if self.alive() {
                // SAFETY: plain syscall; the pid was just checked to be ours.
                unsafe { libc::kill(self.pid, libc::SIGKILL) };
            }
        }
    }

    /// A shell job that starts `sleep <gc>` in the background (stdio on
    /// /dev/null, so no pipe of the test is held) and then becomes
    /// `sleep <leader>`, writing both pids into `d`.
    fn shell_job(d: &Path, leader: &str, gc: &str) -> Command {
        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c")
            .arg(format!(
                "sleep {gc} </dev/null >/dev/null 2>&1 & echo $! > '{}'; echo $$ > '{}'; \
                 exec sleep {leader}",
                d.join("grandchild.pid").display(),
                d.join("leader.pid").display()
            ))
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        cmd
    }

    #[test]
    fn a_killed_job_takes_its_grandchild_and_spares_a_bystander() {
        let d = tmp("grandchild");
        // A bystander in the TEST's own group: only the job's group may die.
        let mut bystander = Command::new("sleep")
            .arg("4732")
            .spawn()
            .expect("spawn bystander");
        let mut job = Job::spawn(&mut shell_job(&d, "4731", "4730")).expect("spawn job");
        let leader = Tracked::wait_alive(&d.join("leader.pid"), &["sleep", "4731"]);
        let grandchild = Tracked::wait_alive(&d.join("grandchild.pid"), &["sleep", "4730"]);
        assert!(registered(job.id() as i32));

        job.kill();
        let status = job.reap().expect("reap");
        let bystander_state = bystander.try_wait().expect("poll bystander");
        let _ = bystander.kill();
        let _ = bystander.wait();

        assert_eq!(status.signal(), Some(libc::SIGKILL), "{status:?}");
        assert!(leader.gone_within(Duration::from_secs(5)));
        assert!(
            grandchild.gone_within(Duration::from_secs(5)),
            "ATTACK: the killed job's grandchild (pid {}) survived",
            grandchild.pid
        );
        assert!(
            bystander_state.is_none(),
            "ATTACK: the kill escaped the job's group ({bystander_state:?})"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn reap_frees_the_slot_before_it_waits() {
        let mut cmd = Command::new("sleep");
        cmd.arg("2");
        let job = Job::spawn(&mut cmd).expect("spawn");
        let pgid = job.id() as i32;
        assert!(registered(pgid), "a spawned job is registered");
        let reaper = std::thread::spawn(move || job.reap());
        std::thread::sleep(Duration::from_millis(300));
        assert!(!reaper.is_finished(), "the leader is still running");
        assert!(
            !registered(pgid),
            "the slot must be free while the reap still waits"
        );
        assert!(reaper.join().unwrap().unwrap().success());
    }

    #[test]
    fn dropping_an_unreaped_job_kills_and_reaps_it() {
        let d = tmp("drop");
        let job = Job::spawn(&mut shell_job(&d, "4734", "4733")).expect("spawn job");
        let leader = Tracked::wait_alive(&d.join("leader.pid"), &["sleep", "4734"]);
        let grandchild = Tracked::wait_alive(&d.join("grandchild.pid"), &["sleep", "4733"]);
        let pgid = job.id() as i32;
        drop(job);
        assert!(!registered(pgid));
        // Reaped by the drop: a zombie would still have a /proc entry with an
        // empty cmdline; a reaped pid has none of ours.
        assert!(leader.gone_within(Duration::from_secs(5)));
        assert!(grandchild.gone_within(Duration::from_secs(5)));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_terminated_job_gets_sigterm_as_a_group_and_a_bystander_is_spared() {
        let d = tmp("terminate");
        // A bystander in the TEST's own group: only the job's group is asked.
        let mut bystander = Command::new("sleep")
            .arg("4739")
            .spawn()
            .expect("spawn bystander");
        let job = Job::spawn(&mut shell_job(&d, "4738", "4737")).expect("spawn job");
        let leader = Tracked::wait_alive(&d.join("leader.pid"), &["sleep", "4738"]);
        let grandchild = Tracked::wait_alive(&d.join("grandchild.pid"), &["sleep", "4737"]);

        job.terminate();
        let status = job.reap().expect("reap");
        let bystander_state = bystander.try_wait().expect("poll bystander");
        let _ = bystander.kill();
        let _ = bystander.wait();

        assert_eq!(status.signal(), Some(libc::SIGTERM), "{status:?}");
        assert!(leader.gone_within(Duration::from_secs(5)));
        assert!(
            grandchild.gone_within(Duration::from_secs(5)),
            "ATTACK: the terminated job's grandchild (pid {}) was not asked to end",
            grandchild.pid
        );
        assert!(
            bystander_state.is_none(),
            "ATTACK: the request escaped the job's group ({bystander_state:?})"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_job_that_handles_termination_gets_to_act_on_it() {
        use std::io::{BufRead, BufReader};
        // SIGTERM, not SIGKILL: the leader's handler runs and chooses the exit.
        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c")
            .arg("trap 'exit 7' TERM; echo ready; while :; do sleep 0.05; done")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut job = Job::spawn(&mut cmd).expect("spawn job");
        let mut ready = String::new();
        BufReader::new(job.child_mut().stdout.take().unwrap())
            .read_line(&mut ready)
            .expect("read the job's first line");
        assert_eq!(ready, "ready\n", "the handler is installed first");

        job.terminate();
        let status = job.reap().expect("reap");
        assert_eq!(status.code(), Some(7), "{status:?}");
    }

    #[test]
    fn a_leader_outside_its_own_group_is_still_asked_to_end() {
        // The leader moves itself into the TEST's group before it execs, so
        // the job's own group has no member left and a signal to that group
        // finds no process. std makes the child a group leader first and
        // then runs the hooks in the order they were given: this one runs
        // before the job's own.
        // SAFETY: takes nothing and returns the caller's process group.
        let own_group = unsafe { libc::getpgrp() };
        let mut cmd = Command::new("sleep");
        cmd.arg("4748")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let leave_the_group = move || {
            // SAFETY: `setpgid` takes two integers and moves the caller.
            if unsafe { libc::setpgid(0, own_group) } == 0 {
                Ok(())
            } else {
                Err(std::io::Error::last_os_error())
            }
        };
        // SAFETY: the hook runs in the forked child before exec and makes one
        // `setpgid` call, a plain system call (async-signal-safe).
        unsafe {
            cmd.pre_exec(leave_the_group);
        }
        let mut job = Job::spawn(&mut cmd).expect("spawn job");
        let pid = job.id() as i32;
        // SAFETY: signal 0 is sent to nothing; the call only says whether
        // the group has a member.
        let (rc, errno) = unsafe { (libc::killpg(pid, 0), std::io::Error::last_os_error()) };
        assert_eq!(
            (rc, errno.raw_os_error()),
            (-1, Some(libc::ESRCH)),
            "the job's own group still has a member"
        );

        job.terminate();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !job.has_exited().expect("poll the job") {
            if Instant::now() >= deadline {
                job.kill();
                let _ = job.reap();
                panic!("ATTACK: a leader outside its own group (pid {pid}) was not asked to end");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let status = job.reap().expect("reap");
        assert_eq!(status.signal(), Some(libc::SIGTERM), "{status:?}");
    }

    #[test]
    fn join_within_detaches_a_thread_that_will_not_stop() {
        let stop = AtomicBool::new(false);
        let quick = std::thread::spawn(|| 1);
        let stuck = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_secs(30));
            2
        });
        let began = Instant::now();
        let joined = join_within(Duration::from_millis(100), vec![quick, stuck], &stop);
        assert_eq!(joined, vec![Some(1), None]);
        assert!(stop.load(Ordering::Acquire));
        assert!(
            began.elapsed() < Duration::from_secs(5),
            "{:?}",
            began.elapsed()
        );
    }

    /// Run `test` (this binary's test of that name) again in a child process,
    /// in its own process group, with `role` selected.
    fn reexec(test: &str, role: &str, d: &Path) -> Child {
        Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture", "--test-threads=1"])
            .env(ROLE, role)
            .env(DIR, d)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .process_group(0)
            .spawn()
            .expect("re-exec the test binary")
    }

    fn exit_within(child: &mut Child, d: Duration) -> ExitStatus {
        let deadline = Instant::now() + d;
        loop {
            if let Some(st) = child.try_wait().unwrap() {
                return st;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("the re-executed test did not exit within {d:?}");
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    #[test]
    fn die_kills_the_jobs_and_then_dies_by_the_signal() {
        if std::env::var(ROLE).as_deref() == Ok("die") {
            let d = PathBuf::from(std::env::var(DIR).unwrap());
            forward_termination_signals(OnSignal::Die);
            let _job = Job::spawn(&mut shell_job(&d, "4736", "4735")).expect("spawn job");
            loop {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
        let d = tmp("die");
        let mut sup = reexec(
            "tests::die_kills_the_jobs_and_then_dies_by_the_signal",
            "die",
            &d,
        );
        let leader = Tracked::wait_alive(&d.join("leader.pid"), &["sleep", "4736"]);
        let grandchild = Tracked::wait_alive(&d.join("grandchild.pid"), &["sleep", "4735"]);
        // SAFETY: plain syscall to a child this test spawned and has not reaped.
        assert_eq!(unsafe { libc::kill(sup.id() as i32, libc::SIGTERM) }, 0);
        let status = exit_within(&mut sup, Duration::from_secs(20));
        assert_eq!(
            status.signal(),
            Some(libc::SIGTERM),
            "ATTACK: under OnSignal::Die the supervisor must die by the signal ({status:?})"
        );
        for (who, p) in [("leader", &leader), ("grandchild", &grandchild)] {
            assert!(
                p.gone_within(Duration::from_secs(5)),
                "ATTACK: the job's {who} (pid {}) outlived the supervisor's SIGTERM",
                p.pid
            );
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_second_mode_panics_and_the_same_mode_is_a_no_op() {
        if std::env::var(ROLE).as_deref() == Ok("modes") {
            forward_termination_signals(OnSignal::Continue);
            forward_termination_signals(OnSignal::Continue);
            let other = std::panic::catch_unwind(|| forward_termination_signals(OnSignal::Die));
            std::process::exit(if other.is_err() { 0 } else { 3 });
        }
        let d = tmp("modes");
        let mut child = reexec(
            "tests::a_second_mode_panics_and_the_same_mode_is_a_no_op",
            "modes",
            &d,
        );
        let status = exit_within(&mut child, Duration::from_secs(20));
        assert_eq!(
            status.code(),
            Some(0),
            "a different second mode must panic, the same one must not ({status:?})"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_leader_is_listed_as_unreaped_until_its_reap_returns() {
        let mut cmd = Command::new("sleep");
        cmd.arg("2");
        let job = Job::spawn(&mut cmd).expect("spawn");
        let pid = job.id() as i32;
        assert!(unreaped().contains(&pid), "a spawned leader is listed");
        let reaper = std::thread::spawn(move || job.reap());
        std::thread::sleep(Duration::from_millis(300));
        assert!(!reaper.is_finished(), "the leader is still running");
        assert!(
            unreaped().contains(&pid),
            "the leader must stay listed while the reap still waits"
        );
        assert!(reaper.join().unwrap().unwrap().success());
        assert!(!unreaped().contains(&pid), "a reaped leader is not listed");

        let d = tmp("unreaped");
        let job = Job::spawn(&mut shell_job(&d, "4746", "4745")).expect("spawn job");
        let pid = job.id() as i32;
        assert!(unreaped().contains(&pid));
        drop(job);
        assert!(!unreaped().contains(&pid), "a dropped job was reaped");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_parent_and_the_group_are_read_past_any_command_name() {
        assert_eq!(
            parent_and_group(b"4242 (sleep) S 17 4240 4240 0 -1 4194304 ..."),
            Some((17, 4240))
        );
        // The name is the process's to choose: spaces, `)` and bytes that are
        // not UTF-8 must not hide the fields after it.
        assert_eq!(
            parent_and_group(b"4242 (a) R 1 1 (\xff b) Z 23 99 99 0 -1 ..."),
            Some((23, 99)),
            "ATTACK: a command name stood in for the parent and the group"
        );
        assert_eq!(parent_and_group(b"4242 (sleep) S 17"), None);
        assert_eq!(parent_and_group(b""), None);
    }

    /// The parent of `pid`, read from `/proc`.
    #[cfg(target_os = "linux")]
    fn parent_of(pid: i32) -> i32 {
        let stat = std::fs::read(format!("/proc/{pid}/stat")).expect("read the stat line");
        parent_and_group(&stat).expect("parse the stat line").0
    }

    /// A shell job whose leader starts, through a subshell that exits at once
    /// (a double fork), a process in a session of its own; that process
    /// starts `sleep <below>` and becomes `sleep <daemon>`, and the leader
    /// becomes `sleep <leader>`. The pids are written into `d`, the daemon's
    /// only once the subshell that started it has gone. No stdio of the test
    /// is held.
    #[cfg(target_os = "linux")]
    fn daemon_job(d: &Path, leader: &str, daemon: &str, below: &str) -> Command {
        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c")
            .arg(format!(
                "(setsid sh -c 'sleep {below} & echo $! > below.pid; \
                 until [ -e go ]; do sleep 0.02; done; echo $$ > daemon.pid; \
                 exec sleep {daemon}' &); : > go; echo $$ > leader.pid; exec sleep {leader}"
            ))
            .current_dir(d)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        cmd
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn an_orphan_stays_with_a_living_subreaper_leader_and_is_killed_once_adopted() {
        const NAME: &str =
            "tests::an_orphan_stays_with_a_living_subreaper_leader_and_is_killed_once_adopted";
        if std::env::var(ROLE).as_deref() == Ok("adopt") {
            let d = PathBuf::from(std::env::var(DIR).unwrap());
            become_child_subreaper().expect("become a child subreaper");
            let mut job =
                Job::spawn_subreaper(&mut daemon_job(&d, "4742", "4741", "4740")).expect("spawn");
            let leader = Tracked::wait_alive(&d.join("leader.pid"), &["sleep", "4742"]);
            let daemon = Tracked::wait_alive(&d.join("daemon.pid"), &["sleep", "4741"]);
            let below = Tracked::wait_alive(&d.join("below.pid"), &["sleep", "4740"]);

            // While the leader lives the orphan is the leader's, not this
            // process's: nothing here is adopted, so nothing is killed.
            assert_eq!(
                parent_of(daemon.pid),
                leader.pid,
                "ATTACK: the orphan (pid {}) of a job whose leader lives is not the leader's child",
                daemon.pid
            );
            assert_eq!(kill_adopted(Duration::from_millis(200)), Vec::<u32>::new());
            assert!(leader.alive() && daemon.alive() && below.alive());

            job.kill();
            let status = job.reap().expect("reap");
            assert_eq!(status.signal(), Some(libc::SIGKILL), "{status:?}");
            // It had left the group, so the group kill did not reach it; the
            // leader's end gave it to this process.
            assert!(daemon.alive(), "the daemon was in the job's group");
            assert_eq!(parent_of(daemon.pid), std::process::id() as i32);

            // Killed and reaped, and so is what the daemon had started, which
            // came to this process when the daemon ended. A zombie has no
            // command line and still has its /proc entry.
            let left = kill_adopted(Duration::from_secs(20));
            for (who, p) in [("daemon", &daemon), ("process below it", &below)] {
                assert!(
                    !p.alive(),
                    "ATTACK: the {who} (pid {}) was not killed",
                    p.pid
                );
                assert!(
                    !Path::new(&format!("/proc/{}", p.pid)).exists(),
                    "ATTACK: the {who} (pid {}) was killed and not reaped",
                    p.pid
                );
            }
            assert_eq!(left, Vec::<u32>::new());
            return;
        }
        let d = tmp("adopt");
        let mut child = reexec(NAME, "adopt", &d);
        let status = exit_within(&mut child, Duration::from_secs(120));
        assert_eq!(status.code(), Some(0), "{status:?}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A `pre_exec` hook after which `prctl(PR_SET_CHILD_SUBREAPER)` fails
    /// with `errno` in the process that ran it: a seccomp filter, which a
    /// process without privilege may install once it has given up gaining
    /// any. Every other system call is allowed.
    #[cfg(target_os = "linux")]
    fn refuse_child_subreaper(errno: i32) -> impl FnMut() -> std::io::Result<()> + Send + Sync {
        let stmt = |code: u32, k: u32| libc::sock_filter {
            code: code as u16,
            jt: 0,
            jf: 0,
            k,
        };
        let jump_unless = |k: u32, skip: u8| libc::sock_filter {
            code: (libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K) as u16,
            jt: 0,
            jf: skip,
            k,
        };
        // `struct seccomp_data`: the call's number at 0, its first argument
        // (64 bits, of which the low word is read) at 16.
        let first_argument = if cfg!(target_endian = "little") {
            16
        } else {
            20
        };
        let load = libc::BPF_LD | libc::BPF_W | libc::BPF_ABS;
        let answer = libc::BPF_RET | libc::BPF_K;
        let mut filter = [
            stmt(load, 0),
            jump_unless(libc::SYS_prctl as u32, 3),
            stmt(load, first_argument),
            jump_unless(libc::PR_SET_CHILD_SUBREAPER as u32, 1),
            stmt(answer, libc::SECCOMP_RET_ERRNO | errno as u32),
            stmt(answer, libc::SECCOMP_RET_ALLOW),
        ];
        move || {
            let program = libc::sock_fprog {
                len: filter.len() as libc::c_ushort,
                filter: filter.as_mut_ptr(),
            };
            let on: libc::c_ulong = 1;
            let unused: libc::c_ulong = 0;
            // SAFETY: two `prctl` calls, plain system calls; the second reads
            // `program` and the filter it points to, both alive here.
            let installed = unsafe {
                libc::prctl(libc::PR_SET_NO_NEW_PRIVS, on, unused, unused, unused) == 0
                    && libc::prctl(
                        libc::PR_SET_SECCOMP,
                        libc::SECCOMP_MODE_FILTER as libc::c_ulong,
                        &program as *const libc::sock_fprog,
                    ) == 0
            };
            if installed {
                Ok(())
            } else {
                Err(std::io::Error::last_os_error())
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_leader_that_cannot_be_made_a_subreaper_is_not_started() {
        // An errno neither the hook above nor the exec returns, so the error
        // read below is the refused `prctl`'s.
        const REFUSAL: i32 = libc::EXDEV;
        let d = tmp("refused");
        let started = d.join("started");
        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c")
            .arg(format!(": > '{}'", started.display()))
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        // SAFETY: the hook runs in the forked child before exec and makes
        // two `prctl` calls, plain system calls (async-signal-safe).
        unsafe {
            cmd.pre_exec(refuse_child_subreaper(REFUSAL));
        }
        match Job::spawn_subreaper(&mut cmd) {
            Err(e) => assert_eq!(e.raw_os_error(), Some(REFUSAL), "{e}"),
            Ok(job) => {
                let status = job.reap();
                panic!(
                    "ATTACK: a leader that could not be made a subreaper was started ({status:?})"
                );
            }
        }
        assert!(!started.exists(), "the refused leader ran its program");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn kill_adopted_spares_unreaped_leaders_and_children_in_its_own_group() {
        const NAME: &str =
            "tests::kill_adopted_spares_unreaped_leaders_and_children_in_its_own_group";
        if std::env::var(ROLE).as_deref() == Ok("spare") {
            become_child_subreaper().expect("become a child subreaper");
            // Started by this process directly, in its own group, by no Job.
            let mut bystander = Command::new("sleep")
                .arg("4743")
                .spawn()
                .expect("spawn bystander");
            // A leader that has ended and is not reaped, and one that runs.
            let mut ended = Command::new("/bin/sh");
            ended.args(["-c", "exit 7"]);
            let ended = Job::spawn(&mut ended).expect("spawn");
            let mut running = Command::new("sleep");
            running.arg("4744");
            let mut running = Job::spawn(&mut running).expect("spawn");
            let deadline = Instant::now() + Duration::from_secs(20);
            while !ended.has_exited().expect("poll the ended job") {
                assert!(Instant::now() < deadline, "`exit 7` did not exit");
                std::thread::sleep(Duration::from_millis(10));
            }

            assert_eq!(kill_adopted(Duration::from_millis(200)), Vec::<u32>::new());

            let bystander_state = bystander.try_wait().expect("poll bystander");
            let _ = bystander.kill();
            let _ = bystander.wait();
            assert!(
                bystander_state.is_none(),
                "ATTACK: a child this process started itself was taken for an orphan \
                 ({bystander_state:?})"
            );
            // Its status is still the job's to collect.
            let status = ended
                .reap()
                .expect("ATTACK: the ended leader was reaped as an orphan");
            assert_eq!(status.code(), Some(7), "{status:?}");
            assert!(
                !running.has_exited().expect("poll the running job"),
                "ATTACK: a running leader was taken for an orphan"
            );
            running.kill();
            let status = running.reap().expect("reap");
            assert_eq!(status.signal(), Some(libc::SIGKILL), "{status:?}");
            return;
        }
        let d = tmp("spare");
        let mut child = reexec(NAME, "spare", &d);
        let status = exit_within(&mut child, Duration::from_secs(120));
        assert_eq!(status.code(), Some(0), "{status:?}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn kill_adopted_does_nothing_in_a_process_that_did_not_opt_in() {
        // This process never calls `become_child_subreaper` (the tests that
        // do run in a re-executed copy), so nothing was re-parented to it. A
        // child outside its group that no Job holds is the nearest thing to
        // an adopted process it has.
        let mut child = Command::new("sleep")
            .arg("4747")
            .process_group(0)
            .spawn()
            .expect("spawn");
        let left = kill_adopted(Duration::from_millis(200));
        let state = child.try_wait().expect("poll the child");
        let _ = child.kill();
        let _ = child.wait();
        assert_eq!(left, Vec::<u32>::new());
        assert!(
            state.is_none(),
            "ATTACK: kill_adopted acted without the opt-in ({state:?})"
        );
    }
}
