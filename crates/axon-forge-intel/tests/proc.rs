//! The production process runner (`proc::GroupRunner`) and the scripted one.
//!
//! Every child here is `/bin/sh -c <inline program>`: no script file is run.
//! Deadlines that must fire are short; deadlines that must not are generous,
//! and no assertion puts a tight upper bound on elapsed time (the host may be
//! loaded).

mod common;

use std::path::Path;
use std::time::{Duration, Instant};

use axon_forge_intel::proc::{
    group_survivors, survivors_limitation, CancelToken, GroupRunner, ProcEnd, ProcOutcome,
    ProcRequest, ProcRunner, ScriptedRunner,
};
use common::{SplitMix64, SEEDS};

/// Far beyond anything a passing test waits for.
const GENEROUS: Duration = Duration::from_secs(300);

fn sh(program: &str, deadline: Duration) -> ProcRequest {
    ProcRequest::new("/bin/sh", deadline).with_args(["-c", program])
}

fn run(program: &str, deadline: Duration) -> ProcOutcome {
    GroupRunner::new().run(&sh(program, deadline))
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Wait for the group to empty: members re-parented to init die
/// asynchronously after the group kill.
fn assert_group_gone(outcome: &ProcOutcome) {
    let pgid = outcome.process_group.expect("a started child has a group");
    let give_up = Instant::now() + Duration::from_secs(60);
    loop {
        let alive = group_survivors(pgid);
        if alive.is_empty() {
            return;
        }
        assert!(
            Instant::now() < give_up,
            "processes {alive:?} of group {pgid} survived the run"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn pid_is_live(pid: u32) -> bool {
    match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        Ok(stat) => {
            let state = stat
                .rfind(')')
                .and_then(|i| stat[i + 1..].split_whitespace().next().map(str::to_string));
            state.as_deref() != Some("Z")
        }
        Err(_) => false,
    }
}

fn assert_pid_gone(pid: u32) {
    let give_up = Instant::now() + Duration::from_secs(60);
    while pid_is_live(pid) {
        assert!(Instant::now() < give_up, "process {pid} survived the run");
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn exit_code_and_both_streams_are_captured() {
    let o = run("printf out; printf err >&2; exit 7", GENEROUS);
    assert_eq!(o.end, ProcEnd::Exited(7));
    assert_eq!(text(&o.stdout), "out");
    assert_eq!(text(&o.stderr), "err");
    assert!(!o.output_truncated);
    assert!(o.process_group.is_some());
    assert_eq!(
        o.execution_receipt_ref, None,
        "a plain child has no receipt"
    );
    assert_group_gone(&o);
}

#[test]
fn stdin_bytes_reach_the_child_and_absent_stdin_is_empty() {
    let mut req = sh("cat", GENEROUS);
    req.stdin = Some(b"hello\nworld".to_vec());
    let o = GroupRunner::new().run(&req);
    assert_eq!(
        (o.end, text(&o.stdout)),
        (ProcEnd::Exited(0), "hello\nworld".into())
    );

    // No stdin: `cat` sees EOF at once instead of waiting on the test's own.
    let o = run("cat; echo done", GENEROUS);
    assert_eq!(
        (o.end, text(&o.stdout)),
        (ProcEnd::Exited(0), "done\n".into())
    );
}

#[test]
fn a_child_that_writes_before_it_reads_does_not_deadlock() {
    // 300 kB out before stdin is touched, 300 kB of stdin: both exceed a pipe.
    let mut req = sh("head -c 300000 /dev/zero; wc -c", GENEROUS);
    req.stdin = Some(vec![b'x'; 300_000]);
    let o = GroupRunner::new().run(&req);
    assert_eq!(o.end, ProcEnd::Exited(0), "{}", text(&o.stderr));
    assert_eq!(o.stdout.len(), 300_000 + "300000\n".len());
    assert!(text(&o.stdout).trim_end().ends_with("300000"));
}

#[test]
fn environment_removals_then_settings_and_the_working_directory_apply() {
    let dir = tempfile::tempdir().unwrap();
    let mut req = sh(
        "echo \"${FI_PROC_GONE-unset}|${FI_PROC_SET-unset}|${PATH:+path}\"; pwd -P",
        GENEROUS,
    )
    .in_dir(dir.path());
    // Removal comes first: a name in both lists ends up set.
    req.env_remove = vec!["FI_PROC_GONE".into(), "FI_PROC_SET".into()];
    req.env_set = vec![("FI_PROC_SET".into(), "v".into())];
    let o = GroupRunner::new().run(&req);
    assert_eq!(o.end, ProcEnd::Exited(0));
    let out = text(&o.stdout);
    let mut lines = out.lines();
    assert_eq!(lines.next(), Some("unset|v|path"), "{out}");
    assert_eq!(
        Path::new(lines.next().unwrap()),
        dir.path().canonicalize().unwrap()
    );

    // PATH is removable like any other name.
    let mut req = sh("echo \"${PATH-unset}\"", GENEROUS);
    req.env_remove = vec!["PATH".into()];
    let o = GroupRunner::new().run(&req);
    // A shell may supply its own default PATH; what must not appear is ours.
    assert_ne!(
        text(&o.stdout).trim_end(),
        std::env::var("PATH").unwrap_or_default()
    );
}

#[test]
fn a_program_that_cannot_start_is_an_outcome_and_the_next_run_works() {
    let runner = GroupRunner::new();
    let o = runner.run(&ProcRequest::new(
        "/nonexistent/fi-proc-no-such-program",
        GENEROUS,
    ));
    assert!(
        matches!(&o.end, ProcEnd::SpawnFailed(why) if why.contains("fi-proc-no-such-program")),
        "{:?}",
        o.end
    );
    assert_eq!(o.process_group, None);
    assert_eq!(
        runner.run(&sh("exit 0", GENEROUS)).end,
        ProcEnd::Exited(0),
        "the runner is usable after a failed spawn"
    );
}

#[test]
fn a_child_ended_by_a_signal_is_reported_as_signaled() {
    let o = run("kill -KILL $$", GENEROUS);
    assert_eq!(o.end, ProcEnd::Signaled(9));
    let o = run("kill -TERM $$", GENEROUS);
    assert_eq!(o.end, ProcEnd::Signaled(15));
}

#[test]
fn the_deadline_kills_the_whole_group_and_is_a_timeout() {
    // The leader and a background descendant both sleep; each reports its pid.
    // The deadline leaves a loaded host time to start the shell.
    let deadline = Duration::from_millis(1500);
    let o = run(
        "sleep 600 & echo $!; echo $$; echo ready; sleep 600",
        deadline,
    );
    assert_eq!(o.end, ProcEnd::TimedOut);
    assert!(
        o.elapsed >= deadline,
        "elapsed {:?} is below the deadline",
        o.elapsed
    );
    let out = text(&o.stdout);
    let pids: Vec<u32> = out.lines().take(2).map(|l| l.parse().unwrap()).collect();
    assert_eq!(pids.len(), 2, "{out}");
    assert_eq!(
        Some(pids[1]),
        o.process_group,
        "the leader's pid is the group id"
    );
    assert_group_gone(&o);
    for pid in pids {
        assert_pid_gone(pid);
    }
}

#[test]
fn termination_is_requested_before_the_kill() {
    // A child that handles SIGTERM gets to act on it (cortex forwards it to
    // its own jobs this way); the outcome is still a timeout.
    let dir = tempfile::tempdir().unwrap();
    let o = GroupRunner::new().with_term_grace(GENEROUS).run(
        &sh(
            "trap 'echo asked > marker; exit 0' TERM; echo ready; while :; do sleep 0.05; done",
            Duration::from_millis(2000),
        )
        .in_dir(dir.path()),
    );
    assert_eq!(
        o.end,
        ProcEnd::TimedOut,
        "an exit after the deadline is not an exit"
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("marker")).unwrap(),
        "asked\n"
    );
    assert_group_gone(&o);
}

#[test]
fn a_child_that_ignores_termination_is_killed_after_the_grace() {
    let grace = Duration::from_millis(150);
    let deadline = Duration::from_millis(1500);
    let o = GroupRunner::new().with_term_grace(grace).run(&sh(
        "trap '' TERM; (trap '' TERM; sleep 600) & while :; do sleep 0.05; done",
        deadline,
    ));
    assert_eq!(o.end, ProcEnd::TimedOut);
    assert!(o.elapsed >= deadline + grace, "{:?}", o.elapsed);
    assert_group_gone(&o);
}

#[test]
fn cancellation_kills_the_group_and_is_not_a_timeout() {
    let token = CancelToken::new();
    let mut req = sh("sleep 600 & sleep 600", GENEROUS);
    req.cancel = Some(token.clone());
    let canceller = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(150));
        token.cancel();
    });
    let o = GroupRunner::new().run(&req);
    canceller.join().unwrap();
    assert_eq!(o.end, ProcEnd::Cancelled);
    assert!(o.elapsed < GENEROUS);
    assert_group_gone(&o);

    // A token cancelled before the start: the child is still an outcome.
    let token = CancelToken::new();
    token.cancel();
    let mut req = sh("sleep 600", GENEROUS);
    req.cancel = Some(token);
    let o = GroupRunner::new().run(&req);
    assert_eq!(o.end, ProcEnd::Cancelled);
    assert_group_gone(&o);
}

#[test]
fn descendants_left_by_a_leader_that_exited_are_killed() {
    let o = run("sleep 600 & echo $!; exit 3", GENEROUS);
    assert_eq!(o.end, ProcEnd::Exited(3));
    let pid: u32 = text(&o.stdout).trim().parse().unwrap();
    assert_group_gone(&o);
    assert_pid_gone(pid);
}

/// (pid, process group, session) of a `/proc/<pid>/stat` line.
fn stat_ids(line: &str) -> (u32, u32, u32) {
    let pid = line.split_whitespace().next().unwrap().parse().unwrap();
    // `pid (comm) state ppid pgrp session ...`
    let after = &line[line.rfind(')').unwrap() + 1..];
    let mut ids = after
        .split_whitespace()
        .skip(2)
        .map(|f| f.parse::<u32>().unwrap());
    (pid, ids.next().unwrap(), ids.next().unwrap())
}

/// Prints the stat line of the shell that runs it, which then becomes
/// `sleep`: the line names the process the test looks for afterwards.
const SHOW_SELF: &str = "read -r stat < /proc/self/stat; echo \"$stat\"";

#[test]
fn a_descendant_that_left_the_group_is_killed_at_the_deadline() {
    // `setsid` gives the background job a session and a group of its own, so
    // a signal to the leader's group does not reach it.
    let program = format!("setsid sh -c '{SHOW_SELF}; exec sleep 59917' & sleep 59918");
    let o = GroupRunner::new()
        .with_term_grace(Duration::from_millis(200))
        .run(&sh(&program, Duration::from_secs(2)));
    assert_eq!(o.end, ProcEnd::TimedOut);
    let out = text(&o.stdout);
    let (pid, pgrp, session) = stat_ids(out.lines().next().expect("the descendant's stat line"));
    // The case is the one meant: it had really left the group.
    assert_eq!((pgrp, session), (pid, pid), "{out}");
    assert_ne!(o.process_group, Some(pgrp));
    assert_pid_gone(pid);
    // Killed and confirmed: nothing is left to report.
    assert_eq!(o.survivors, Vec::<u32>::new());
    assert_group_gone(&o);
}

#[test]
fn a_subtree_outside_the_group_that_ignores_sigterm_is_killed_on_cancellation() {
    // The session leader ignores SIGTERM and so does the child it starts.
    let program = format!(
        "setsid sh -c 'trap \"\" TERM; sleep 59919 & echo $!; {SHOW_SELF}; wait' & sleep 59920"
    );
    let token = CancelToken::new();
    let mut req = sh(&program, GENEROUS);
    req.cancel = Some(token.clone());
    let canceller = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(2));
        token.cancel();
    });
    let o = GroupRunner::new()
        .with_term_grace(Duration::from_millis(200))
        .run(&req);
    canceller.join().unwrap();
    assert_eq!(o.end, ProcEnd::Cancelled);
    let out = text(&o.stdout);
    let mut lines = out.lines();
    let grandchild: u32 = lines
        .next()
        .expect("the grandchild's pid")
        .trim()
        .parse()
        .unwrap();
    let (pid, pgrp, _) = stat_ids(lines.next().expect("the session leader's stat line"));
    assert_eq!(pgrp, pid, "{out}");
    assert_ne!(o.process_group, Some(pgrp));
    assert_pid_gone(pid);
    assert_pid_gone(grandchild);
    assert_eq!(o.survivors, Vec::<u32>::new());
    assert_group_gone(&o);
}

#[test]
fn output_past_the_cap_is_dropped_and_flagged_per_stream() {
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        let cap = rng.below(5000) as usize;
        let out_len = rng.below(200_000) as usize;
        let err_len = rng.below(5000) as usize;
        let mut req = sh(
            &format!("head -c {out_len} /dev/zero; head -c {err_len} /dev/zero >&2"),
            GENEROUS,
        );
        req.max_output_bytes = cap;
        let o = GroupRunner::new().run(&req);
        assert_eq!(o.end, ProcEnd::Exited(0), "seed {seed}");
        assert_eq!(o.stdout.len(), out_len.min(cap), "seed {seed}");
        assert_eq!(o.stderr.len(), err_len.min(cap), "seed {seed}");
        assert_eq!(
            o.output_truncated,
            out_len > cap || err_len > cap,
            "seed {seed}: cap {cap}, out {out_len}, err {err_len}"
        );
    }
}

#[test]
fn a_child_that_writes_without_bound_is_capped_and_ends_at_the_deadline() {
    let mut req = sh(
        "while :; do echo yyyyyyyyyyyyyyyy; done",
        Duration::from_millis(300),
    );
    req.max_output_bytes = 1000;
    let o = GroupRunner::new().run(&req);
    assert_eq!(o.end, ProcEnd::TimedOut);
    assert_eq!(o.stdout.len(), 1000);
    assert!(o.output_truncated);
    assert_group_gone(&o);
}

#[test]
fn elapsed_is_never_below_a_deadline_that_fired() {
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        let deadline = Duration::from_millis(20 + rng.below(120));
        let o = run("sleep 600", deadline);
        assert_eq!(o.end, ProcEnd::TimedOut, "seed {seed}");
        assert!(
            o.elapsed >= deadline,
            "seed {seed}: {:?} < {deadline:?}",
            o.elapsed
        );
    }
}

#[test]
fn a_zero_deadline_times_out_and_leaves_nothing() {
    let o = run("sleep 600", Duration::ZERO);
    assert_eq!(o.end, ProcEnd::TimedOut);
    assert_group_gone(&o);
}

#[test]
fn the_scripted_runner_answers_by_index_and_records_requests() {
    let runner = ScriptedRunner::new(|req, n| {
        if req.program == Path::new("fails") {
            ProcOutcome::ended(ProcEnd::Exited(1))
        } else {
            ProcOutcome::ended(ProcEnd::Exited(0))
                .with_stdout(format!("call {n}"))
                .with_elapsed(Duration::from_millis(n as u64))
        }
    });
    let a = runner.run(&ProcRequest::new("ok", GENEROUS));
    let b = runner.run(&ProcRequest::new("fails", GENEROUS));
    let c = runner.run(&ProcRequest::new("ok", GENEROUS).with_args(["x"]));
    assert_eq!(
        (a.end, text(&a.stdout)),
        (ProcEnd::Exited(0), "call 0".into())
    );
    assert_eq!(b.end, ProcEnd::Exited(1));
    assert_eq!(
        (text(&c.stdout), c.elapsed),
        ("call 2".into(), Duration::from_millis(2))
    );
    assert_eq!(c.process_group, None, "no process was started");
    let seen = runner.requests();
    assert_eq!(seen.len(), 3);
    assert_eq!(seen[2].args, vec!["x".to_string()]);
}

#[test]
fn group_survivors_sees_a_live_group_and_not_a_finished_one() {
    // This test process is in some group, and it is alive.
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap();
    let own_group: u32 = stat[stat.rfind(')').unwrap() + 1..]
        .split_whitespace()
        .nth(2)
        .unwrap()
        .parse()
        .unwrap();
    assert!(group_survivors(own_group).contains(&std::process::id()));
    let o = run("exit 0", GENEROUS);
    assert_group_gone(&o);
}

#[test]
fn survivors_are_worded_once_and_only_when_there_are_some() {
    assert_eq!(survivors_limitation(&[]), None);
    assert_eq!(
        survivors_limitation(&[7]).as_deref(),
        Some("1 descendant process(es) could not be confirmed ended: pid 7")
    );
    assert_eq!(
        survivors_limitation(&[7, 19, 23]).as_deref(),
        Some("3 descendant process(es) could not be confirmed ended: pid 7, 19, 23")
    );
    // A run that ended by itself reports none.
    assert_eq!(run("exit 0", GENEROUS).survivors, Vec::<u32>::new());
    assert_eq!(
        ProcOutcome::ended(ProcEnd::TimedOut).survivors,
        Vec::<u32>::new()
    );
}
