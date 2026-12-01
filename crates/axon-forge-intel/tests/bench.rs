//! FI-5: the bench harness. The exit-code table and the verdict rule with a
//! scripted runner; then real runs: `cortex repair` with a `literal:` stub on
//! the fixture tasks, inline `sh -c` stubs standing in for `cortex`, and the
//! hang test.

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use axon_forge_intel::bench::{
    assemble, bench, completion_token, direct_prompt, execution_status, exit_status,
    hidden_verdict, load_task, load_tasks, split_hidden_check, BenchConfig, BenchRun, BenchTask,
    ARM_BASELINE, ARM_DIRECT_NATIVE, ARM_FIXED_STRATEGY, ARM_SALVAGE, CORTEX_REPORT_SCHEMA,
    DIRECT_PROMPT_HEAD, DIRECT_PROMPT_SUFFIX, DIRECT_RESPONSE_SUFFIX, EXIT_STATUS,
    RAW_REPORT_SUFFIX, REMOVED_ENV, ROWS_FILE, SALVAGE_ENV,
};
use axon_forge_intel::contracts::{
    ExecutionStatus, IntelligenceStrategyProfile, Metric, Termination, VerificationStatus,
};
use axon_forge_intel::error::ForgeError;
use axon_forge_intel::perf::{Measurement, ModelUsage, ReportRef};
use axon_forge_intel::proc::{
    group_survivors, CancelToken, GroupRunner, ProcEnd, ProcOutcome, ProcRequest, ScriptedRunner,
};
use axon_forge_intel::strategy::{strategy_profile, StrategyConfiguration};
use common::{SplitMix64, SEEDS};

const CORTEX: &str = "/scripted/cortex";
const AXON: &str = "/scripted/axon";
const DOUBLING: &str = "literal:\n    n * 2\n";

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tasks")
}

/// The `cortex-repair/1` document a row names, read from the run's output
/// directory after checking that its bytes have the digest the row records.
fn kept_report(config: &BenchConfig, row: &Measurement) -> Option<serde_json::Value> {
    let reference = row.claim.report.as_ref()?;
    let bytes = std::fs::read(config.out_dir.join(&reference.path)).unwrap();
    assert_eq!(&ReportRef::of(reference.path.clone(), &bytes), reference);
    Some(serde_json::from_slice(&bytes).unwrap())
}

/// A row names its document by a relative path and a digest; anything else
/// in `claim.report`, the whole document of the old form included, is
/// refused.
#[test]
fn a_row_refuses_a_report_that_is_not_a_relative_path_and_a_digest() {
    let digest = format!("sha256:{}", "ab".repeat(32));
    let row = |report: serde_json::Value| {
        let mut value = Measurement::parse(
            r#"{"task":"t","arm":"baseline","execution_status":"SUCCESS","verification_status":"PASS","claim":{"accepted":true,"exit_code":0,"report":null},"proposals_used":null,"wall_ms":1,"timed_out":false,"cancel_requested":false,"cancel_acknowledged":false,"tokens_generated":{"value":null,"unknown_reason":"x"},"tokens_forced":{"value":null,"unknown_reason":"x"},"device_ms":{"value":null,"unknown_reason":"x"},"peak_memory_bytes":{"value":null,"unknown_reason":"x"},"limitations":[]}"#,
        )
        .unwrap()
        .to_value();
        value["claim"]["report"] = report;
        Measurement::from_value(&value)
    };
    let good = row(serde_json::json!({"path": "baseline/t.cortex-repair.json", "digest": digest}))
        .unwrap();
    assert_eq!(
        good.claim.report,
        Some(ReportRef {
            path: "baseline/t.cortex-repair.json".into(),
            digest: digest.clone()
        })
    );
    for path in [
        "/etc/passwd",
        "../t.json",
        "a/../../t.json",
        "a//t.json",
        "./t.json",
        "",
    ] {
        let refused = row(serde_json::json!({"path": path, "digest": digest}));
        assert!(
            matches!(&refused, Err(ForgeError::Schema { path, .. }) if path.ends_with("claim.report.path")),
            "{path:?}: {refused:?}"
        );
    }
    for bad in ["sha256:AB", "ab".repeat(32).as_str(), ""] {
        let refused = row(serde_json::json!({"path": "t.json", "digest": bad}));
        assert!(refused.is_err(), "{bad:?}");
    }
    let old = row(serde_json::json!({"schema": CORTEX_REPORT_SCHEMA, "outcome": "verified_done"}));
    assert!(old.is_err(), "{old:?}");
    let extra = row(serde_json::json!({"path": "t.json", "digest": digest, "document": {}}));
    assert!(extra.is_err(), "{extra:?}");
}

/// Iterations 4, fan-out 3, with two termination conditions and two
/// obligations to carry.
fn profile() -> IntelligenceStrategyProfile {
    let mut configuration = StrategyConfiguration::repair(
        4,
        3,
        vec![
            "obligation:hidden-check".into(),
            "obligation:no-regression".into(),
        ],
    );
    configuration.termination = vec![Termination::Deadline, Termination::NoEvidenceGain];
    strategy_profile("strategy:fixed-walk", &configuration).unwrap()
}

/// Every file under `dir` with its bytes, and every directory.
fn snapshot(dir: &Path) -> BTreeMap<PathBuf, Option<Vec<u8>>> {
    fn walk(dir: &Path, out: &mut BTreeMap<PathBuf, Option<Vec<u8>>>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                out.insert(path.clone(), None);
                walk(&path, out);
            } else {
                out.insert(path.clone(), Some(std::fs::read(&path).unwrap()));
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(dir, &mut out);
    out
}

/// A task directory made for a scripted run: nothing executes it.
fn scratch_task(root: &Path, name: &str) -> BenchTask {
    let dir = root.join("tasks").join(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("task.ax"), "fn f(n: i64) -> i64 {\n    n\n}\n").unwrap();
    std::fs::write(
        dir.join("task.json"),
        r#"{"answer_type":"i64","file":"task.ax","hidden_check":"hidden_completion"}"#,
    )
    .unwrap();
    load_task(&dir).unwrap()
}

fn scripted_config(root: &Path) -> BenchConfig {
    BenchConfig::new(CORTEX, AXON, DOUBLING, root.join("out"))
}

/// What a scripted `axon test` prints for the hidden check: a passing row
/// carrying the completion token for the key on its stdin, or a failing row.
fn check_outcome(request: &ProcRequest, pass: bool) -> ProcOutcome {
    let key_hex = String::from_utf8(request.stdin.clone().expect("the key is on stdin")).unwrap();
    let key: Vec<u8> = key_hex
        .trim()
        .as_bytes()
        .chunks(2)
        .map(|h| u8::from_str_radix(std::str::from_utf8(h).unwrap(), 16).unwrap())
        .collect();
    assert_eq!(key.len(), 32, "a 32-byte key, as hex, then a newline");
    assert!(key_hex.ends_with('\n'));
    let name = &request.args[4];
    let row = if pass {
        format!(
            r#"{{"name":"{name}","status":"ok","completion":"{}"}}"#,
            completion_token(&key, name)
        )
    } else {
        format!(r#"{{"name":"{name}","status":"failed","message":"assertion failed"}}"#)
    };
    ProcOutcome::ended(ProcEnd::Exited(if pass { 0 } else { 3 }))
        .with_stdout(format!("{row}\n{{\"type\":\"summary\",\"total\":1}}\n"))
}

fn report_json(proposals_used: u64) -> String {
    format!(
        r#"{{"schema":"{CORTEX_REPORT_SCHEMA}","outcome":"scripted","budget":{{"proposals_used":{proposals_used}}}}}"#
    )
}

/// A runner whose `cortex` ends with `end` and whose hidden check passes or
/// fails as told.
fn scripted(end: ProcEnd, check_passes: bool) -> ScriptedRunner {
    ScriptedRunner::new(move |request, _| {
        if request.program == Path::new(CORTEX) {
            ProcOutcome::ended(end.clone())
                .with_stdout(report_json(2))
                .with_elapsed(Duration::from_millis(40))
        } else {
            assert_eq!(request.program, Path::new(AXON));
            check_outcome(request, check_passes)
        }
    })
}

fn refused_field<T: std::fmt::Debug>(result: Result<T, ForgeError>) -> String {
    match result {
        Err(ForgeError::Refused { field, .. }) => field,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

fn assert_both_arms(run: &BenchRun, tasks: &[BenchTask]) {
    assert_eq!(run.rows.len(), tasks.len() * 2);
    for task in tasks {
        for arm in [ARM_BASELINE, ARM_FIXED_STRATEGY] {
            let rows: Vec<_> = run
                .rows
                .iter()
                .filter(|r| r.task == task.name && r.arm == arm)
                .collect();
            assert_eq!(rows.len(), 1, "task {} under arm {arm}", task.name);
        }
    }
}

// ------------------------------------------------- the table and the verdict

#[test]
fn the_table_maps_every_documented_exit_code() {
    let documented: Vec<i32> = std::iter::once(0).chain([2]).chain(20..=29).collect();
    let in_table: Vec<i32> = EXIT_STATUS.iter().map(|(code, _)| *code).collect();
    assert_eq!(in_table, documented, "codes 0, 2 and 20-29, each once");

    use ExecutionStatus::{Error, Success, Unsupported};
    let expected = [
        (0, Success),      // verified done
        (2, Error),        // usage error
        (20, Success),     // budget exhausted
        (21, Success),     // no progress
        (22, Error),       // blocked
        (23, Error),       // refused
        (24, Error),       // needs input
        (25, Unsupported), // no target
        (26, Unsupported), // check cannot witness
        (27, Success),     // adjudicated, not clean
        (28, Unsupported), // out of scope suspected
        (29, Error),       // unauthorized
    ];
    for (code, status) in expected {
        assert_eq!(exit_status(code), status, "exit code {code}");
        assert_eq!(execution_status(&ProcEnd::Exited(code)), status);
    }
    // No code is a timeout or a cancellation, and an undocumented code is an
    // error, never a success.
    for code in -3..=300 {
        let status = exit_status(code);
        assert!(!matches!(
            status,
            ExecutionStatus::Timeout | ExecutionStatus::Cancelled
        ));
        if !documented.contains(&code) {
            assert_eq!(status, Error, "exit code {code}");
        }
    }
    assert_eq!(
        execution_status(&ProcEnd::TimedOut),
        ExecutionStatus::Timeout
    );
    assert_eq!(
        execution_status(&ProcEnd::Cancelled),
        ExecutionStatus::Cancelled
    );
    assert_eq!(execution_status(&ProcEnd::Signaled(9)), Error);
    assert_eq!(execution_status(&ProcEnd::SpawnFailed("x".into())), Error);
}

#[test]
fn the_verdict_is_the_harness_check_and_never_the_exit_code() {
    let root = tempfile::tempdir().unwrap();
    let mut n = 0;
    let mut ends: Vec<ProcEnd> = EXIT_STATUS
        .iter()
        .map(|(code, _)| ProcEnd::Exited(*code))
        .collect();
    ends.extend([
        ProcEnd::Exited(1),
        ProcEnd::Exited(101),
        ProcEnd::Signaled(11),
        ProcEnd::TimedOut,
        ProcEnd::SpawnFailed("no such file".into()),
    ]);
    for end in ends {
        for check_passes in [true, false] {
            n += 1;
            let task = scratch_task(root.path(), "t");
            let mut config = scripted_config(root.path());
            config.out_dir = root.path().join(format!("out-{n}"));
            let runner = scripted(end.clone(), check_passes);
            let run = bench(&runner, &profile(), std::slice::from_ref(&task), &config).unwrap();
            assert_both_arms(&run, std::slice::from_ref(&task));
            for row in &run.rows {
                let why = format!("{end:?}, hidden check passes: {check_passes}");
                let status = execution_status(&end);
                assert_eq!(row.execution_status, status, "{why}");
                let expected = match (check_passes, status) {
                    (false, _) => VerificationStatus::Fail,
                    (true, ExecutionStatus::Success) => VerificationStatus::Pass,
                    (true, _) => VerificationStatus::Inconclusive,
                };
                assert_eq!(row.verification_status, expected, "{why}");
                // The claim is what the child said, whatever the verdict.
                assert_eq!(row.claim.accepted, end == ProcEnd::Exited(0), "{why}");
                let code = match end {
                    ProcEnd::Exited(code) => Some(i64::from(code)),
                    _ => None,
                };
                assert_eq!(row.claim.exit_code, code, "{why}");
                assert_eq!(kept_report(&config, row).unwrap()["outcome"], "scripted");
                assert_eq!(row.proposals_used, Some(2), "{why}");
                assert_eq!(row.wall_ms, 40, "{why}");
                assert_eq!(row.timed_out, end == ProcEnd::TimedOut, "{why}");
                assert!(!row.cancel_requested && !row.cancel_acknowledged, "{why}");
                for metric in [
                    &row.tokens_generated,
                    &row.tokens_forced,
                    &row.device_ms,
                    &row.peak_memory_bytes,
                ] {
                    assert!(metric.is_unknown(), "{why}");
                }
                assert!(row
                    .limitations
                    .iter()
                    .any(|l| l == "mock_generator: literal"));
                // The row is a valid FI-1 row and round-trips.
                row.check().unwrap();
                let bytes = row.canonical_bytes().unwrap();
                let again = Measurement::parse(std::str::from_utf8(&bytes).unwrap()).unwrap();
                assert_eq!(&again, row, "{why}");
            }
            // A wrong acceptance is visible: exit 0 with a failing check.
            if end == ProcEnd::Exited(0) && !check_passes {
                assert!(
                    run.rows
                        .iter()
                        .all(|r| r.claim.accepted
                            && r.verification_status == VerificationStatus::Fail)
                );
            }
        }
    }
}

#[test]
fn a_child_that_left_a_process_marks_its_row() {
    let root = tempfile::tempdir().unwrap();
    let task = scratch_task(root.path(), "t");
    let config = scripted_config(root.path());
    let runner = ScriptedRunner::new(|request, _| {
        if request.program == Path::new(CORTEX) {
            let mut outcome = ProcOutcome::ended(ProcEnd::TimedOut).with_stdout(report_json(2));
            outcome.survivors = vec![77];
            outcome
        } else {
            let mut outcome = check_outcome(request, true);
            outcome.survivors = vec![88, 89];
            outcome
        }
    });
    let run = bench(&runner, &profile(), std::slice::from_ref(&task), &config).unwrap();
    assert_both_arms(&run, std::slice::from_ref(&task));
    for row in &run.rows {
        let has = |text: &str| row.limitations.iter().any(|l| l == text);
        assert!(
            has("the candidate: 1 descendant process(es) could not be confirmed ended: pid 77"),
            "{:?}",
            row.limitations
        );
        assert!(
            has("the hidden check: 2 descendant process(es) could not be confirmed ended: pid 88, 89"),
            "{:?}",
            row.limitations
        );
        row.check().unwrap();
    }

    // A run that left nothing says nothing about it.
    let clean = scripted(ProcEnd::TimedOut, true);
    let mut config = scripted_config(root.path());
    config.out_dir = root.path().join("out-clean");
    let run = bench(&clean, &profile(), std::slice::from_ref(&task), &config).unwrap();
    assert!(run
        .rows
        .iter()
        .all(|r| r.limitations.iter().all(|l| !l.contains("descendant"))));
}

#[test]
fn hidden_verdict_passes_only_a_completed_named_row() {
    let key = [7u8; 32];
    let token = completion_token(&key, "hidden");
    let summary = r#"{"type":"summary","total":1}"#;
    let out = |code: i32, text: String| ProcOutcome::ended(ProcEnd::Exited(code)).with_stdout(text);
    let verdict = |o: &ProcOutcome| hidden_verdict(o, "hidden", &key).0;
    use VerificationStatus::{Fail, Inconclusive, NotRun, Pass};

    let ok = format!(r#"{{"name":"hidden","status":"ok","completion":"{token}"}}"#);
    assert_eq!(verdict(&out(0, format!("{ok}\n{summary}\n"))), Pass);
    // Prose around the JSON lines is ignored.
    assert_eq!(
        verdict(&out(0, format!("running 1 test\n{ok}\nnoise\n{summary}\n"))),
        Pass
    );
    let cases: Vec<(&str, String, VerificationStatus)> = vec![
        (
            "ok without the token",
            format!("{{\"name\":\"hidden\",\"status\":\"ok\"}}\n{summary}\n"),
            Fail,
        ),
        (
            "ok with another test's token",
            format!(
                "{{\"name\":\"hidden\",\"status\":\"ok\",\"completion\":\"{}\"}}\n{summary}\n",
                completion_token(&key, "other")
            ),
            Fail,
        ),
        (
            "ok with a token under another key",
            format!(
                "{{\"name\":\"hidden\",\"status\":\"ok\",\"completion\":\"{}\"}}\n{summary}\n",
                completion_token(&[8u8; 32], "hidden")
            ),
            Fail,
        ),
        (
            "failed",
            format!("{{\"name\":\"hidden\",\"status\":\"failed\"}}\n{summary}\n"),
            Fail,
        ),
        (
            "an unknown status",
            format!("{{\"name\":\"hidden\",\"status\":\"skipped\"}}\n{summary}\n"),
            Fail,
        ),
        (
            "passed and failed rows of one name",
            format!("{ok}\n{{\"name\":\"hidden\",\"status\":\"failed\"}}\n{summary}\n"),
            Fail,
        ),
        ("no test of that name ran", format!("{summary}\n"), Fail),
        (
            "only a sibling passed",
            format!(
                "{{\"name\":\"hidden_edge\",\"status\":\"ok\",\"completion\":\"{}\"}}\n{summary}\n",
                completion_token(&key, "hidden_edge")
            ),
            Fail,
        ),
        ("no summary", format!("{ok}\n"), Inconclusive),
        ("no output", String::new(), Inconclusive),
        (
            "a parse error",
            "error: task.ax: parse error\n".to_string(),
            Inconclusive,
        ),
    ];
    for (name, text, expected) in cases {
        // The exit code decides nothing either way.
        for code in [0, 2, 3] {
            assert_eq!(
                verdict(&out(code, text.clone())),
                expected,
                "{name}, exit {code}"
            );
        }
    }
    let ended = |end: ProcEnd| ProcOutcome::ended(end).with_stdout(format!("{ok}\n{summary}\n"));
    assert_eq!(verdict(&ended(ProcEnd::TimedOut)), Inconclusive);
    assert_eq!(verdict(&ended(ProcEnd::Signaled(9))), Inconclusive);
    assert_eq!(verdict(&ended(ProcEnd::Cancelled)), NotRun);
    assert_eq!(verdict(&ended(ProcEnd::SpawnFailed("x".into()))), NotRun);
    let mut cut = out(0, format!("{ok}\n{summary}\n"));
    cut.output_truncated = true;
    assert_eq!(verdict(&cut), Inconclusive);
    // Every non-verdict says why.
    assert!(hidden_verdict(&ended(ProcEnd::TimedOut), "hidden", &key)
        .1
        .is_some());
    assert!(
        hidden_verdict(&out(0, format!("{ok}\n{summary}\n")), "hidden", &key)
            .1
            .is_none()
    );
}

#[test]
fn the_completion_token_is_the_interpreters() {
    // HMAC-SHA256 test vector (RFC 4231, case 2) cannot be used directly: the
    // message carries a fixed prefix. This value was printed by `axon test
    // --completion-key-stdin` for the key `ab` x 32 and the test
    // `hidden_completion`; the real-process tests below check the same
    // agreement against the interpreter built for this tree.
    assert_eq!(
        completion_token(&[0xab; 32], "hidden_completion"),
        "c0162a15fa8e61f9ca7562975cf9c63b23ed469cbbac827b4fb1d0d1bb00e96e"
    );
    assert_ne!(
        completion_token(&[0xab; 32], "hidden_completion"),
        completion_token(&[0xab; 33], "hidden_completion")
    );
    // A key longer than a block is hashed first, as HMAC requires.
    assert_eq!(completion_token(&[1; 65], "t").len(), 64);
}

#[test]
fn every_child_gets_the_fixed_flags_and_a_scrubbed_environment() {
    let root = tempfile::tempdir().unwrap();
    let tasks = [
        scratch_task(root.path(), "one"),
        scratch_task(root.path(), "two"),
    ];
    let mut config = scripted_config(root.path());
    config.run_deadline = Duration::from_secs(11);
    config.check_deadline = Duration::from_secs(5);
    config.max_output_bytes = 12345;
    let runner = scripted(ProcEnd::Exited(0), true);
    let run = bench(&runner, &profile(), &tasks, &config).unwrap();
    assert_both_arms(&run, &tasks);
    assert_eq!(run.tasks, ["one", "two"]);

    let requests = runner.requests();
    assert_eq!(requests.len(), 8, "a child and a check per task and arm");
    let order = [
        ("one", ARM_BASELINE, "1", "1"),
        ("one", ARM_FIXED_STRATEGY, "4", "3"),
        ("two", ARM_BASELINE, "1", "1"),
        ("two", ARM_FIXED_STRATEGY, "4", "3"),
    ];
    for (pair, (task, arm, proposals, candidates)) in requests.chunks(2).zip(order) {
        let copy = root.path().join("out").join(arm).join(task);
        let copy_text = copy.to_str().unwrap();
        let (child, check) = (&pair[0], &pair[1]);
        assert_eq!(child.program, Path::new(CORTEX));
        assert_eq!(
            child.args,
            [
                "repair",
                "--workspace",
                copy_text,
                "--file",
                "task.ax",
                "--check",
                "hidden_completion",
                "--axon",
                AXON,
                "--ranker",
                "spectrum",
                "--audit",
                "off",
                "--write-prefix",
                "task.ax",
                "--max-proposals",
                proposals,
                "--candidates",
                candidates,
                "--generator",
                DOUBLING,
                "--json",
            ]
        );
        assert_eq!(child.cwd.as_deref(), Some(copy.as_path()));
        assert_eq!(
            child.env_remove,
            [REMOVED_ENV.as_slice(), &[SALVAGE_ENV]].concat()
        );
        assert!(child.env_set.is_empty());
        assert_eq!(child.stdin, None);
        assert_eq!(child.deadline, Duration::from_secs(11));
        assert_eq!(child.max_output_bytes, 12345);

        assert_eq!(check.program, Path::new(AXON));
        assert_eq!(
            check.args,
            [
                "test",
                copy.join("task.ax").to_str().unwrap(),
                "--json",
                "--filter",
                "hidden_completion",
                "--exact",
                "--completion-key-stdin",
            ]
        );
        assert_eq!(check.cwd.as_deref(), Some(copy.as_path()));
        assert_eq!(check.env_remove, REMOVED_ENV);
        assert_eq!(check.deadline, Duration::from_secs(5));
        // A fresh copy of the task for each arm.
        assert_eq!(
            std::fs::read(copy.join("task.ax")).unwrap(),
            std::fs::read(tasks[0].dir.join("task.ax")).unwrap()
        );
        assert!(copy.join("task.json").is_file());
    }
    // Every check run has its own key.
    let mut keys: Vec<_> = requests.iter().filter_map(|r| r.stdin.clone()).collect();
    keys.sort();
    keys.dedup();
    assert_eq!(keys.len(), 4);

    // The run record: both arms with their flags, and the supplied
    // termination and obligations unchanged on both.
    let supplied = profile();
    assert_eq!(run.arms[0].arm, ARM_BASELINE);
    assert_eq!(run.arms[1].arm, ARM_FIXED_STRATEGY);
    assert_eq!(run.arms[1].profile, supplied);
    assert_eq!(
        (
            run.arms[0].flags.max_proposals,
            run.arms[0].flags.candidates
        ),
        (1, 1)
    );
    assert_eq!(
        (
            run.arms[1].flags.max_proposals,
            run.arms[1].flags.candidates
        ),
        (4, 3)
    );
    for arm in &run.arms {
        assert_eq!(arm.profile.termination, supplied.termination);
        assert_eq!(
            arm.profile.mandatory_obligation_refs,
            supplied.mandatory_obligation_refs
        );
    }
    let value = run.to_value();
    assert_eq!(value["generator"], DOUBLING);
    assert_eq!(value["rows"].as_array().unwrap().len(), 4);
    for arm in value["arms"].as_array().unwrap() {
        assert_eq!(
            arm["profile"]["termination"],
            serde_json::json!(["deadline", "no_evidence_gain"])
        );
        assert_eq!(
            arm["profile"]["mandatory_obligation_refs"],
            serde_json::json!(["obligation:hidden-check", "obligation:no-regression"])
        );
    }
    assert_eq!(value["arms"][1]["max_proposals"], 4);
    assert_eq!(run.row("two", ARM_BASELINE).unwrap().task, "two");
    assert!(run.row("two", "other").is_none());
}

#[test]
fn an_ai_generator_keeps_the_environment() {
    let root = tempfile::tempdir().unwrap();
    let task = scratch_task(root.path(), "t");
    let mut config = scripted_config(root.path());
    config.generator = "ai:some/model".into();
    let runner = scripted(ProcEnd::Exited(24), false);
    let run = bench(&runner, &profile(), &[task], &config).unwrap();
    for request in runner.requests() {
        // Only the salvage variable is removed, and only from `cortex`.
        if request.program == Path::new(CORTEX) {
            assert_eq!(request.env_remove, [SALVAGE_ENV]);
        } else {
            assert!(request.env_remove.is_empty());
        }
    }
    for row in &run.rows {
        assert!(!row
            .limitations
            .iter()
            .any(|l| l.starts_with("mock_generator")));
    }
}

#[test]
fn malformed_runs_are_refused_before_anything_runs() {
    let root = tempfile::tempdir().unwrap();
    let task = scratch_task(root.path(), "t");
    let tasks = std::slice::from_ref(&task);
    let runner = scripted(ProcEnd::Exited(0), true);
    let good = scripted_config(root.path());

    // A profile outside the closed mapping, with the mapping's field.
    let mut deep = profile();
    deep.bounds.max_depth = 1;
    assert_eq!(
        refused_field(bench(&runner, &deep, tasks, &good)),
        "bounds.max_depth"
    );
    let mut search = profile();
    search.kind = axon_forge_intel::contracts::StrategyKind::Search;
    assert_eq!(refused_field(bench(&runner, &search, tasks, &good)), "kind");

    for generator in ["", "literal", "shell:x", "LITERAL:x", "none:x", "cmd"] {
        let mut config = good.clone();
        config.generator = generator.into();
        assert_eq!(
            refused_field(bench(&runner, &profile(), tasks, &config)),
            "generator",
            "{generator:?}"
        );
    }
    type Set = fn(&mut BenchConfig);
    let cases: [(&str, Set); 5] = [
        ("cortex", |c| c.cortex = "cortex".into()),
        ("axon", |c| c.axon = "bin/axon".into()),
        ("out_dir", |c| c.out_dir = "out".into()),
        ("run_deadline", |c| c.run_deadline = Duration::ZERO),
        ("check_deadline", |c| c.check_deadline = Duration::ZERO),
    ];
    for (field, set) in cases {
        let mut config = good.clone();
        set(&mut config);
        assert_eq!(
            refused_field(bench(&runner, &profile(), tasks, &config)),
            field
        );
    }
    assert_eq!(
        refused_field(bench(&runner, &profile(), &[], &good)),
        "tasks"
    );
    let twice = [task.clone(), task.clone()];
    assert_eq!(
        refused_field(bench(&runner, &profile(), &twice, &good)),
        "tasks[1].name"
    );

    assert!(runner.requests().is_empty(), "a refused run starts nothing");
    assert!(!good.out_dir.exists(), "and writes nothing");

    // A copy that already exists is not reused.
    bench(&runner, &profile(), tasks, &good).unwrap();
    assert!(matches!(
        bench(&runner, &profile(), tasks, &good),
        Err(ForgeError::Io(_))
    ));
}

#[test]
fn cancellation_still_gives_every_task_a_row_in_both_arms() {
    let root = tempfile::tempdir().unwrap();
    let tasks = [
        scratch_task(root.path(), "a"),
        scratch_task(root.path(), "b"),
        scratch_task(root.path(), "c"),
    ];
    let token = CancelToken::new();
    let trip = token.clone();
    // The second child (task a, fixed strategy) is cancelled in flight.
    let runner = ScriptedRunner::new(move |request, _| {
        if request.program == Path::new(AXON) {
            return check_outcome(request, true);
        }
        if request.cwd.as_ref().unwrap().ends_with("fixed_strategy/a") {
            trip.cancel();
            ProcOutcome::ended(ProcEnd::Cancelled).with_elapsed(Duration::from_millis(9))
        } else {
            ProcOutcome::ended(ProcEnd::Exited(0)).with_stdout(report_json(1))
        }
    });
    let mut config = scripted_config(root.path());
    config.cancel = Some(token);
    let run = bench(&runner, &profile(), &tasks, &config).unwrap();
    assert_both_arms(&run, &tasks);
    assert_eq!(
        runner.requests().len(),
        3,
        "child, check, child; then nothing"
    );

    let first = run.row("a", ARM_BASELINE).unwrap();
    assert_eq!(first.verification_status, VerificationStatus::Pass);
    assert!(!first.cancel_requested);
    for row in &run.rows[1..] {
        assert_eq!(row.execution_status, ExecutionStatus::Cancelled);
        assert_eq!(row.verification_status, VerificationStatus::NotRun);
        assert!(row.cancel_requested && row.cancel_acknowledged);
        assert!(!row.claim.accepted);
        assert_eq!(row.claim.exit_code, None);
        row.check().unwrap();
    }
    assert_eq!(run.rows[1].wall_ms, 9);
    // Nothing was copied for a run that never started.
    assert!(!root.path().join("out/baseline/b").exists());
}

// ------------------------------------------------- task files

#[test]
fn the_fixture_tasks_load() {
    let tasks = load_tasks(&fixtures()).unwrap();
    let names: Vec<&str> = tasks.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["double", "second-candidate", "triple"]);
    for task in &tasks {
        assert_eq!(task.file, "task.ax");
        assert_eq!(task.hidden_check, "hidden_completion");
        assert_eq!(task.answer_type, "i64");
        let source = std::fs::read_to_string(task.dir.join(&task.file)).unwrap();
        assert!(source.contains("fn hidden_completion()"));
        assert!(source.contains("fn visible_repro()"));
        assert!(source.contains(&format!("-> {}", task.answer_type)));
    }
}

#[test]
fn malformed_task_directories_are_refused() {
    let root = tempfile::tempdir().unwrap();
    let make = |name: &str, json: &str, files: &[&str]| {
        let dir = root.path().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("task.json"), json).unwrap();
        for file in files {
            std::fs::write(dir.join(file), "fn f() {}\n").unwrap();
        }
        dir
    };
    let good = r#"{"answer_type":"i64","file":"task.ax","hidden_check":"hidden"}"#;
    load_task(&make("good", good, &["task.ax"])).unwrap();

    let cases: [(&str, &str, &[&str]); 9] = [
        (
            "unknown-key",
            r#"{"answer_type":"i64","file":"task.ax","hidden_check":"h","symbol":"f"}"#,
            &["task.ax"],
        ),
        (
            "missing-key",
            r#"{"answer_type":"i64","file":"task.ax"}"#,
            &["task.ax"],
        ),
        (
            "empty-type",
            r#"{"answer_type":"","file":"task.ax","hidden_check":"h"}"#,
            &["task.ax"],
        ),
        (
            "not-a-name",
            r#"{"answer_type":"i64","file":"task.ax","hidden_check":"h --x"}"#,
            &["task.ax"],
        ),
        ("two-sources", good, &["task.ax", "other.ax"]),
        ("no-source", good, &[]),
        (
            "another-file",
            r#"{"answer_type":"i64","file":"../good/task.ax","hidden_check":"h"}"#,
            &["task.ax"],
        ),
        (
            "duplicate-key",
            r#"{"answer_type":"i64","file":"task.ax","file":"task.ax","hidden_check":"h"}"#,
            &["task.ax"],
        ),
        ("not-an-object", r#"["task.ax","h","i64"]"#, &["task.ax"]),
    ];
    for (name, json, files) in cases {
        assert!(load_task(&make(name, json, files)).is_err(), "{name}");
    }
    assert!(load_task(&make("bad name", good, &["task.ax"])).is_err());
    assert!(load_task(&root.path().join("absent")).is_err());
    // One bad task refuses the set; an empty directory is refused too.
    assert!(load_tasks(root.path()).is_err());
    let empty = tempfile::tempdir().unwrap();
    assert_eq!(refused_field(load_tasks(empty.path())), "tasks");
}

// ------------------------------------------------- real processes

fn real_config(out: &Path, generator: &str) -> BenchConfig {
    let mut config = BenchConfig::new(common::cortex_bin(), common::axon_bin(), generator, out);
    // Generous: a loaded host must not turn a real run into a timeout.
    config.run_deadline = Duration::from_secs(900);
    config.check_deadline = Duration::from_secs(300);
    config
}

/// `/bin/sh -c <program>` standing in for `cortex`. Inside the program `$3`
/// is the copy directory and `$5` the task file.
fn stub(config: &mut BenchConfig, program: &str) {
    config.cortex = "/bin/sh".into();
    config.cortex_leading_args = vec!["-c".into(), program.into(), "cortex-stub".into()];
}

#[test]
fn an_offline_run_with_a_literal_stub_covers_every_task_in_both_arms() {
    let fixtures = fixtures();
    let before = snapshot(&fixtures);
    let out = tempfile::tempdir().unwrap();
    let tasks = load_tasks(&fixtures).unwrap();
    let config = real_config(out.path(), DOUBLING);
    let run = bench(&GroupRunner::new(), &profile(), &tasks, &config).unwrap();
    assert_both_arms(&run, &tasks);

    use ExecutionStatus::{Success, Unsupported};
    use VerificationStatus::{Fail, Pass};
    // (task, arm) -> exit code, execution, verification, proposals used.
    let expected = [
        ("double", ARM_BASELINE, 0, Success, Pass, 1),
        ("double", ARM_FIXED_STRATEGY, 0, Success, Pass, 1),
        // One candidate: only the wrong function is tried.
        ("second-candidate", ARM_BASELINE, 20, Success, Fail, 1),
        // Three candidates: the second one is the defect.
        ("second-candidate", ARM_FIXED_STRATEGY, 0, Success, Pass, 2),
        // A doubling body never repairs `triple`.
        ("triple", ARM_BASELINE, 20, Success, Fail, 1),
        ("triple", ARM_FIXED_STRATEGY, 28, Unsupported, Fail, 2),
    ];
    for (task, arm, code, execution, verification, proposals) in expected {
        let row = run.row(task, arm).unwrap();
        let why = format!("{task} / {arm}: {:?}", row.to_value());
        assert_eq!(row.claim.exit_code, Some(code), "{why}");
        assert_eq!(row.execution_status, execution, "{why}");
        assert_eq!(row.verification_status, verification, "{why}");
        assert_eq!(row.claim.accepted, code == 0, "{why}");
        assert_eq!(row.proposals_used, Some(proposals), "{why}");
        let report = kept_report(&config, row).expect("cortex printed its document");
        assert_eq!(
            row.claim.report.as_ref().unwrap().path,
            format!("{arm}/{task}{RAW_REPORT_SUFFIX}"),
            "{why}"
        );
        assert_eq!(report["schema"], CORTEX_REPORT_SCHEMA, "{why}");
        assert_eq!(report["exit_code"], code, "{why}");
        assert!(!row.timed_out && !row.cancel_requested && !row.cancel_acknowledged);
        assert!(row
            .limitations
            .iter()
            .any(|l| l == "mock_generator: literal"));
        assert!(!row
            .limitations
            .iter()
            .any(|l| l.starts_with("mock_executor")));
        row.check().unwrap();
        // The row round-trips, and names the document instead of carrying
        // it, so its size does not grow with the document's.
        let bytes = row
            .canonical_bytes()
            .unwrap_or_else(|e| panic!("{why}: {e}"));
        let again = Measurement::parse(std::str::from_utf8(&bytes).unwrap()).unwrap();
        assert_eq!(&again, row, "{why}");
        assert!(bytes.len() < 2048, "{why}: {} bytes", bytes.len());
        // The document as printed, floats included, is the one kept.
        let cost = &report["audit"]["cost_usd"];
        assert_eq!(cost.is_f64(), row.claim.accepted, "{why}");

        // The copy holds what the run left; the fixture is as it was.
        let copy = out.path().join(arm).join(task).join("task.ax");
        let original = std::fs::read(fixtures.join(task).join("task.ax")).unwrap();
        let repaired = std::fs::read(&copy).unwrap() != original;
        assert_eq!(repaired, verification == Pass, "{why}");
    }
    // The stub succeeds on at least one task and fails on at least one, and
    // no row accepted a result the harness's own check refused.
    assert!(run.rows.iter().any(|r| r.verification_status == Pass));
    assert!(run.rows.iter().any(|r| r.verification_status == Fail));
    assert!(run
        .rows
        .iter()
        .all(|r| !r.claim.accepted || r.verification_status == Pass));

    // The working tree is unchanged: every fixture file byte for byte, and
    // no file added beside them.
    assert_eq!(snapshot(&fixtures), before);
    // Everything written is under the output directory: one copy per run,
    // and the rows file.
    let written: Vec<_> = std::fs::read_dir(out.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(written.len(), 3);
    assert!(written.contains(&ROWS_FILE.to_string()));
    assert!(written.contains(&ARM_BASELINE.to_string()));
    assert!(written.contains(&ARM_FIXED_STRATEGY.to_string()));
}

/// The rows of a real stub run, as the harness returned them, through
/// `perf::report`: the report is built from measured rows and not only from
/// rows written by a test.
#[test]
fn the_rows_of_a_real_stub_run_build_a_held_performance_report() {
    use axon_forge_intel::contracts::{
        validate_and_check, BreakEven, Contract, ContractKind, LifecycleCosts, Metric,
        Recommendation, DIRECT_NATIVE, REQUIRED_ARM_METRICS,
    };
    use axon_forge_intel::perf::report::{report, tasks_in, MeasurementSet, ParetoView};

    let out = tempfile::tempdir().unwrap();
    let tasks = load_tasks(&fixtures()).unwrap();
    let run = bench(
        &GroupRunner::new(),
        &profile(),
        &tasks,
        &real_config(out.path(), DOUBLING),
    )
    .unwrap();
    assert_both_arms(&run, &tasks);
    assert_eq!(tasks_in(&run.rows), run.tasks);

    let hex = "ab".repeat(32);
    let unknown = || Metric::unknown("not measured by the bench harness");
    let set = MeasurementSet {
        rows: run.rows.clone(),
        tasks: run.tasks.clone(),
        incumbent_arm: ARM_BASELINE.to_string(),
        candidate_arm: ARM_FIXED_STRATEGY.to_string(),
        incumbent_ref: "strategy:fixed-walk#baseline".to_string(),
        candidate_ref: "strategy:fixed-walk".to_string(),
        workload_ref: "workload:fixture-tasks".to_string(),
        baselines: vec![DIRECT_NATIVE.to_string(), ARM_BASELINE.to_string()],
        lifecycle_costs: LifecycleCosts {
            discovery: unknown(),
            compilation: unknown(),
            evaluation: unknown(),
            failed_research: unknown(),
            maintenance: unknown(),
        },
        limitations: run.limitations.clone(),
    };
    let payload = report(
        &set,
        &format!("exp.fixture-repair@cl22:{hex}"),
        &format!("cl22:{hex}"),
    )
    .unwrap();

    // The counts are those of the rows: the same denominator in both arms,
    // the passes the harness's own check gave, the claims as cortex made them.
    assert_eq!(payload.arms.len(), 2);
    let count = |arm: &str, keep: &dyn Fn(&Measurement) -> bool| {
        run.rows.iter().filter(|r| r.arm == arm && keep(r)).count() as u64
    };
    for (arm, name, passes) in [
        (&payload.arms[0], ARM_BASELINE, 1),
        (&payload.arms[1], ARM_FIXED_STRATEGY, 2),
    ] {
        assert_eq!(arm.arm, name);
        assert_eq!(arm.tasks_total, tasks.len() as u64, "{name}");
        assert_eq!(arm.verified_successes, passes, "{name}");
        assert_eq!(
            arm.verified_successes,
            count(name, &|r| r.verification_status == VerificationStatus::Pass),
            "{name}"
        );
        assert_eq!(arm.accepted, count(name, &|r| r.claim.accepted), "{name}");
        assert_eq!(arm.accepted + arm.abstained, arm.tasks_total, "{name}");
        assert_eq!(arm.wrong_accepted, 0, "{name}");
        assert_eq!(arm.timed_out, 0, "{name}");
        assert_eq!(arm.cancel_requested, 0, "{name}");
        // The harness measures wall time and proposals; tokens, device time
        // and memory are unknown with a reason, never zero.
        for key in REQUIRED_ARM_METRICS {
            assert!(arm.metrics.contains_key(key), "{name}: {key}");
        }
        for key in ["tokens_generated", "tokens_forced", "peak_memory_bytes"] {
            assert!(arm.metrics[key].is_unknown(), "{name}: {key}");
        }
    }
    // A stub generator and unknown costs: advice is to hold, and it says why.
    assert_eq!(payload.recommendation, Recommendation::Hold);
    assert_eq!(payload.break_even_requests, BreakEven::Null);
    let limitations = &payload.measurement_limitations;
    assert!(limitations.iter().any(|l| l == "mock_generator: literal"));
    assert!(limitations
        .iter()
        .any(|l| l == &format!("baseline_not_measured: {DIRECT_NATIVE}")));
    assert!(limitations.iter().any(|l| l.starts_with("break_even:")));
    // Both contract layers, from the canonical bytes.
    let text = String::from_utf8(payload.canonical_bytes().unwrap()).unwrap();
    validate_and_check(ContractKind::PerformanceReportPayload, &text).unwrap();
    // With the cost unknown no arm is a point of the Pareto view.
    let view = ParetoView::of(&payload);
    assert!(!view.dominates(ARM_FIXED_STRATEGY, ARM_BASELINE));
    assert!(!view.dominates(ARM_BASELINE, ARM_FIXED_STRATEGY));
}

#[test]
fn an_inline_stub_that_claims_success_does_not_get_a_pass() {
    let fixtures = fixtures();
    let before = snapshot(&fixtures);
    let tasks = vec![load_task(&fixtures.join("double")).unwrap()];
    let report = format!(
        r#"{{"schema":"{CORTEX_REPORT_SCHEMA}","outcome":"verified_done","budget":{{"proposals_used":7}}}}"#
    );

    // (stub program, exit code, execution, verification, accepted)
    use ExecutionStatus::{Error, Success};
    use VerificationStatus::{Fail, Inconclusive, Pass};
    let fix = r#"sed -i 's/n + 2/n * 2/' "$3/$5""#;
    let cases = [
        // Claims a verified repair and changed nothing: a wrong acceptance.
        (format!("echo '{report}'; exit 0"), 0, Success, Fail, true),
        // Repairs the file and says so.
        (
            format!("{fix}; echo '{report}'; exit 0"),
            0,
            Success,
            Pass,
            true,
        ),
        // Repairs the file but reports "adjudicated, not clean": the verdict
        // is the harness's, the claim stays an abstention.
        (format!("{fix}; exit 27"), 27, Success, Pass, false),
        // Repairs the file on a run that ended as an error: not a pass.
        (format!("{fix}; exit 22"), 22, Error, Inconclusive, false),
        // Breaks the file: the check cannot complete.
        (
            r#"echo 'fn (' > "$3/$5"; exit 0"#.to_string(),
            0,
            Success,
            Inconclusive,
            true,
        ),
        // An undocumented exit code.
        ("exit 7".to_string(), 7, Error, Fail, false),
    ];
    for (n, (program, code, execution, verification, accepted)) in cases.into_iter().enumerate() {
        let out = tempfile::tempdir().unwrap();
        let mut config = real_config(out.path(), "none");
        stub(&mut config, &program);
        let run = bench(&GroupRunner::new(), &profile(), &tasks, &config).unwrap();
        assert_both_arms(&run, &tasks);
        for row in &run.rows {
            let why = format!("case {n} ({program}): {:?}", row.to_value());
            assert_eq!(row.claim.exit_code, Some(code), "{why}");
            assert_eq!(row.execution_status, execution, "{why}");
            assert_eq!(row.verification_status, verification, "{why}");
            assert_eq!(row.claim.accepted, accepted, "{why}");
            assert!(
                row.limitations.iter().any(|l| l == "mock_generator: none"),
                "{why}"
            );
            assert!(
                row.limitations
                    .iter()
                    .any(|l| l.starts_with("mock_executor")),
                "{why}"
            );
            row.check().unwrap();
        }
        if n < 2 {
            assert_eq!(run.rows[0].proposals_used, Some(7));
            assert_eq!(
                kept_report(&config, &run.rows[0]).unwrap()["outcome"],
                "verified_done"
            );
        } else {
            assert_eq!(run.rows[0].claim.report, None);
            assert_eq!(run.rows[0].proposals_used, None);
        }
    }
    assert_eq!(snapshot(&fixtures), before);
}

#[test]
fn a_hanging_stub_is_a_timeout_row_and_leaves_no_process() {
    let fixtures = fixtures();
    let before = snapshot(&fixtures);
    let tasks = load_tasks(&fixtures).unwrap();
    let out = tempfile::tempdir().unwrap();
    let mut config = real_config(out.path(), "none");
    let deadline = Duration::from_millis(1500);
    config.run_deadline = deadline;
    // Only `triple` hangs, under both arms: the leader and a background
    // descendant both sleep. The leader's pid is its process group.
    stub(
        &mut config,
        r#"case "$3" in */triple) echo $$ > "$3/group"; sleep 600 & sleep 600;; esac; exit 21"#,
    );
    let run = bench(&GroupRunner::new(), &profile(), &tasks, &config).unwrap();
    // A child that timed out is a row, and the run went on after it.
    assert_both_arms(&run, &tasks);

    for arm in [ARM_BASELINE, ARM_FIXED_STRATEGY] {
        let row = run.row("triple", arm).unwrap();
        let why = format!("{arm}: {:?}", row.to_value());
        assert_eq!(row.execution_status, ExecutionStatus::Timeout, "{why}");
        assert!(row.timed_out, "{why}");
        assert_ne!(row.verification_status, VerificationStatus::Pass, "{why}");
        assert_eq!(row.verification_status, VerificationStatus::Fail, "{why}");
        assert!(!row.claim.accepted, "{why}");
        assert_eq!(row.claim.exit_code, None, "{why}");
        // At least the deadline; no upper bound is asserted.
        assert!(
            row.wall_ms >= deadline.as_millis() as u64,
            "{} ms < {deadline:?}",
            row.wall_ms
        );
        row.check().unwrap();

        let group: u32 = std::fs::read_to_string(out.path().join(arm).join("triple/group"))
            .expect("the stub recorded its group")
            .trim()
            .parse()
            .unwrap();
        let give_up = Instant::now() + Duration::from_secs(60);
        loop {
            let alive = group_survivors(group);
            if alive.is_empty() {
                break;
            }
            assert!(
                Instant::now() < give_up,
                "processes {alive:?} of group {group} survived the timeout"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    for task in ["double", "second-candidate"] {
        for arm in [ARM_BASELINE, ARM_FIXED_STRATEGY] {
            let row = run.row(task, arm).unwrap();
            assert_eq!(row.claim.exit_code, Some(21));
            assert_eq!(row.execution_status, ExecutionStatus::Success);
            assert_eq!(row.verification_status, VerificationStatus::Fail);
            assert!(!row.timed_out);
        }
    }
    assert_eq!(snapshot(&fixtures), before);
}

#[test]
fn generated_outcomes_never_turn_a_non_success_into_a_pass() {
    // Random endings of the child and of the check, through the scripted
    // runner: the row invariants hold for every one.
    for seed in SEEDS {
        let root = tempfile::tempdir().unwrap();
        let mut rng = SplitMix64::new(seed);
        let task = scratch_task(root.path(), "t");
        for n in 0..25 {
            let end = match rng.below(6) {
                0 => ProcEnd::TimedOut,
                1 => ProcEnd::Signaled(1 + rng.below(30) as i32),
                2 => ProcEnd::SpawnFailed("x".into()),
                3 => ProcEnd::Exited(rng.below(256) as i32),
                _ => ProcEnd::Exited(EXIT_STATUS[rng.below(12) as usize].0),
            };
            let check_end = match rng.below(8) {
                0 => ProcEnd::TimedOut,
                1 => ProcEnd::SpawnFailed("x".into()),
                _ => ProcEnd::Exited(0),
            };
            let check_passes = rng.chance(2);
            let with_report = rng.chance(2);
            let (child_end, check_script) = (end.clone(), check_end.clone());
            let runner = ScriptedRunner::new(move |request, _| {
                if request.program == Path::new(CORTEX) {
                    let outcome = ProcOutcome::ended(child_end.clone());
                    if with_report {
                        outcome.with_stdout(report_json(3))
                    } else {
                        outcome.with_stdout("not json")
                    }
                } else if check_script == ProcEnd::Exited(0) {
                    check_outcome(request, check_passes)
                } else {
                    ProcOutcome::ended(check_script.clone())
                }
            });
            let mut config = scripted_config(root.path());
            config.out_dir = root.path().join(format!("out-{n}"));
            let run = bench(&runner, &profile(), std::slice::from_ref(&task), &config).unwrap();
            for row in &run.rows {
                let why = format!(
                    "seed {seed}, run {n}: child {end:?}, check {check_end:?}/{check_passes}"
                );
                row.check().unwrap_or_else(|e| panic!("{why}: {e}"));
                let pass = row.verification_status == VerificationStatus::Pass;
                assert_eq!(
                    pass,
                    execution_status(&end) == ExecutionStatus::Success
                        && check_end == ProcEnd::Exited(0)
                        && check_passes,
                    "{why}"
                );
                assert_eq!(row.timed_out, end == ProcEnd::TimedOut, "{why}");
                assert_eq!(row.proposals_used, with_report.then_some(3), "{why}");
                assert_eq!(row.claim.report.is_some(), with_report, "{why}");
                let bytes = row
                    .canonical_bytes()
                    .unwrap_or_else(|e| panic!("{why}: {e}"));
                Measurement::parse(std::str::from_utf8(&bytes).unwrap())
                    .unwrap_or_else(|e| panic!("{why}: {e}"));
            }
        }
    }
}

// ------------------------------------------------- the direct native arm

const DIRECT: &str = "/scripted/direct";

/// A file with a hidden check below the visible test.
const WITH_HIDDEN: &str = "fn f(n: i64) -> i64 {\n    n + 2\n}\n\n@[test]\nfn visible() {\n    assert_eq(f(0), 0)\n}\n\n// The hidden check.\n@[test]\nfn hidden_completion() {\n    assert_eq(f(\"}\".len()), 2)\n}\n\nfn main() {\n}\n";

#[test]
fn the_hidden_check_is_cut_with_its_attribute_and_comment() {
    let (visible, hidden) = split_hidden_check(WITH_HIDDEN, "hidden_completion").unwrap();
    assert_eq!(
        hidden,
        "// The hidden check.\n@[test]\nfn hidden_completion() {\n    assert_eq(f(\"}\".len()), 2)\n}\n"
    );
    assert_eq!(
        visible,
        "fn f(n: i64) -> i64 {\n    n + 2\n}\n\n@[test]\nfn visible() {\n    assert_eq(f(0), 0)\n}\n\n\nfn main() {\n}\n"
    );
    // A name used outside its definition, a second definition, no
    // definition, or a brace that never closes: the file cannot be shown.
    let called = format!("{WITH_HIDDEN}fn g() {{ hidden_completion() }}\n");
    let twice = format!("{WITH_HIDDEN}fn hidden_completion() {{\n}}\n");
    let open = "@[test]\nfn hidden_completion() {\n    assert(true)\n";
    for src in [called.as_str(), twice.as_str(), "fn f() {}\n", open] {
        assert_eq!(split_hidden_check(src, "hidden_completion"), None, "{src}");
    }
    // A longer name that starts with the hidden one is another function.
    let longer = WITH_HIDDEN.replace("fn main", "fn hidden_completion_2");
    assert_eq!(split_hidden_check(&longer, "hidden_completion"), None);
    // The fixture tasks all split.
    for task in load_tasks(&fixtures()).unwrap() {
        let src = std::fs::read_to_string(task.dir.join(&task.file)).unwrap();
        let (visible, hidden) = split_hidden_check(&src, &task.hidden_check).unwrap();
        assert!(!visible.contains(&task.hidden_check), "{}", task.name);
        assert!(hidden.contains(&format!("fn {}", task.hidden_check)));
    }
}

/// A runner whose `cortex` succeeds, whose direct program ends with `end`
/// and prints `answer`, and whose hidden check passes or fails as told.
fn scripted_direct(end: ProcEnd, answer: &'static str, check_passes: bool) -> ScriptedRunner {
    ScriptedRunner::new(move |request, _| {
        if request.program == Path::new(CORTEX) {
            ProcOutcome::ended(ProcEnd::Exited(0)).with_stdout(report_json(2))
        } else if request.program == Path::new(DIRECT) {
            ProcOutcome::ended(end.clone())
                .with_stdout(answer)
                .with_elapsed(Duration::from_millis(30))
        } else {
            assert_eq!(request.program, Path::new(AXON));
            check_outcome(request, check_passes)
        }
    })
}

#[test]
fn the_direct_program_gets_the_prompt_once_and_the_same_hidden_check() {
    let root = tempfile::tempdir().unwrap();
    let task = scratch_task(root.path(), "t1");
    std::fs::write(task.dir.join("task.ax"), WITH_HIDDEN).unwrap();
    let mut config = scripted_config(root.path());
    config.direct_generator = Some(format!("cmd:{DIRECT}"));
    let answer = "fn f(n: i64) -> i64 {\n    n * 2\n}\n";
    let runner = scripted_direct(ProcEnd::Exited(0), answer, true);
    let run = bench(&runner, &profile(), std::slice::from_ref(&task), &config).unwrap();
    assert_eq!(run.rows.len(), 3);
    assert_eq!(
        run.direct_generator.as_deref(),
        Some("cmd:/scripted/direct")
    );
    assert_eq!(run.to_value()["direct_generator"], "cmd:/scripted/direct");

    let requests = runner.requests();
    let direct: Vec<_> = requests
        .iter()
        .filter(|r| r.program == Path::new(DIRECT))
        .collect();
    assert_eq!(direct.len(), 1, "once per task");
    let (visible, hidden) = split_hidden_check(WITH_HIDDEN, "hidden_completion").unwrap();
    let prompt = direct_prompt(&visible);
    assert!(prompt.starts_with(DIRECT_PROMPT_HEAD));
    assert_eq!(direct[0].stdin.as_deref(), Some(prompt.as_bytes()));
    assert!(!prompt.contains("hidden_completion"));
    assert!(direct[0].args.is_empty());
    assert_eq!(direct[0].deadline, config.run_deadline);
    let removed: Vec<String> = REMOVED_ENV.iter().map(|v| v.to_string()).collect();
    assert_eq!(
        direct[0].env_remove,
        [removed, vec![SALVAGE_ENV.to_string()]].concat()
    );
    assert!(direct[0].env_set.is_empty());
    let copy = config.out_dir.join(ARM_DIRECT_NATIVE).join("t1");
    assert_eq!(direct[0].cwd.as_deref(), Some(copy.as_path()));
    // The same hidden check as the other arms, on the direct arm's copy.
    let checks: Vec<_> = requests
        .iter()
        .filter(|r| r.program == Path::new(AXON))
        .collect();
    assert_eq!(checks.len(), 3);
    assert_eq!(checks[2].args[0], checks[0].args[0]);
    assert_eq!(checks[2].args[2..], checks[0].args[2..]);
    assert_eq!(
        checks[2].args[1],
        copy.join("task.ax").to_string_lossy().as_ref()
    );

    let row = run.row("t1", ARM_DIRECT_NATIVE).unwrap();
    assert_eq!(row.execution_status, ExecutionStatus::Success);
    assert_eq!(row.verification_status, VerificationStatus::Pass);
    assert!(row.claim.accepted);
    assert_eq!(row.claim.exit_code, Some(0));
    assert_eq!(row.claim.report, None);
    assert_eq!(row.proposals_used, Some(1));
    assert_eq!(row.wall_ms, 30);
    assert!(row.device_ms.is_unknown());
    assert!(row
        .limitations
        .iter()
        .any(|l| l == "mock_generator: literal"));
    assert!(row
        .limitations
        .iter()
        .any(|l| l.starts_with("direct_native: `cmd:/scripted/direct` called once")));
    // The answer with the hidden check appended; prompt and answer kept.
    assert_eq!(
        std::fs::read_to_string(copy.join("task.ax")).unwrap(),
        format!("{}\n\n{hidden}", answer.trim_end())
    );
    let kept = |suffix: &str| {
        std::fs::read_to_string(
            config
                .out_dir
                .join(ARM_DIRECT_NATIVE)
                .join(format!("t1{suffix}")),
        )
        .unwrap()
    };
    assert_eq!(kept(DIRECT_PROMPT_SUFFIX), prompt);
    assert_eq!(kept(DIRECT_RESPONSE_SUFFIX), answer);
}

#[test]
fn a_direct_answer_that_is_not_usable_is_never_a_pass() {
    // (end, answer): each is refused before anything is written or checked,
    // even though the scripted check would pass.
    let cases: [(ProcEnd, &'static str, ExecutionStatus); 6] = [
        (ProcEnd::Exited(1), "fn f() {}\n", ExecutionStatus::Error),
        (ProcEnd::TimedOut, "fn f() {}\n", ExecutionStatus::Timeout),
        (ProcEnd::Signaled(9), "fn f() {}\n", ExecutionStatus::Error),
        (
            ProcEnd::SpawnFailed("no such file".into()),
            "",
            ExecutionStatus::Error,
        ),
        (ProcEnd::Exited(0), "  \n", ExecutionStatus::Success),
        (
            ProcEnd::Exited(0),
            "fn hidden_completion() {}\n",
            ExecutionStatus::Success,
        ),
    ];
    for (n, (end, answer, status)) in cases.into_iter().enumerate() {
        let root = tempfile::tempdir().unwrap();
        let task = scratch_task(root.path(), "t1");
        std::fs::write(task.dir.join("task.ax"), WITH_HIDDEN).unwrap();
        let mut config = scripted_config(root.path());
        config.direct_generator = Some(format!("cmd:{DIRECT}"));
        let runner = scripted_direct(end.clone(), answer, true);
        let run = bench(&runner, &profile(), std::slice::from_ref(&task), &config).unwrap();
        let why = format!("case {n}: {end:?} {answer:?}");
        let row = run.row("t1", ARM_DIRECT_NATIVE).unwrap();
        assert_eq!(row.execution_status, status, "{why}");
        assert_eq!(row.timed_out, end == ProcEnd::TimedOut, "{why}");
        assert_eq!(row.verification_status, VerificationStatus::NotRun, "{why}");
        assert!(!row.claim.accepted, "{why}");
        assert!(
            row.limitations
                .iter()
                .any(|l| l.ends_with("nothing was written or checked")),
            "{why}: {:?}",
            row.limitations
        );
        // Two checks: the cortex arms'. None on the direct arm's copy.
        let checks = runner
            .requests()
            .iter()
            .filter(|r| r.program == Path::new(AXON))
            .count();
        assert_eq!(checks, 2, "{why}");
        let copy = config.out_dir.join(ARM_DIRECT_NATIVE).join("t1/task.ax");
        assert_eq!(
            std::fs::read(copy).unwrap(),
            std::fs::read(task.dir.join("task.ax")).unwrap(),
            "{why}"
        );
        row.check().unwrap();
    }
    // A file that cannot be shown without the hidden check: no call at all.
    let root = tempfile::tempdir().unwrap();
    let task = scratch_task(root.path(), "t1");
    let mut config = scripted_config(root.path());
    config.direct_generator = Some(format!("cmd:{DIRECT}"));
    let runner = scripted_direct(ProcEnd::Exited(0), "fn f() {}\n", true);
    let run = bench(&runner, &profile(), std::slice::from_ref(&task), &config).unwrap();
    let row = run.row("t1", ARM_DIRECT_NATIVE).unwrap();
    assert_eq!(row.execution_status, ExecutionStatus::Unsupported);
    assert_eq!(row.verification_status, VerificationStatus::NotRun);
    assert!(!runner
        .requests()
        .iter()
        .any(|r| r.program == Path::new(DIRECT)));
}

#[test]
fn a_failing_hidden_check_fails_the_direct_arm() {
    let root = tempfile::tempdir().unwrap();
    let task = scratch_task(root.path(), "t1");
    std::fs::write(task.dir.join("task.ax"), WITH_HIDDEN).unwrap();
    let mut config = scripted_config(root.path());
    config.direct_generator = Some(format!("cmd:{DIRECT}"));
    let runner = scripted_direct(
        ProcEnd::Exited(0),
        "fn f(n: i64) -> i64 {\n    n\n}\n",
        false,
    );
    let run = bench(&runner, &profile(), std::slice::from_ref(&task), &config).unwrap();
    let row = run.row("t1", ARM_DIRECT_NATIVE).unwrap();
    assert_eq!(row.execution_status, ExecutionStatus::Success);
    assert_eq!(row.verification_status, VerificationStatus::Fail);
    // The claim is that it answered; the check says the answer is wrong.
    assert!(row.claim.accepted);
}

#[test]
fn a_direct_generator_that_is_not_an_absolute_cmd_is_refused() {
    let root = tempfile::tempdir().unwrap();
    let task = scratch_task(root.path(), "t1");
    for spec in [
        "literal:\n n * 2\n",
        "cmd:relative/x",
        "ai:m",
        "none",
        "cmd:",
    ] {
        let mut config = scripted_config(root.path());
        config.direct_generator = Some(spec.to_string());
        let runner = scripted_direct(ProcEnd::Exited(0), "", true);
        let field = refused_field(bench(
            &runner,
            &profile(),
            std::slice::from_ref(&task),
            &config,
        ));
        assert_eq!(field, "direct_generator", "{spec}");
        assert!(runner.requests().is_empty(), "{spec}: nothing ran");
    }
}

/// A real `cmd:` program as the direct native arm, with the real `axon`:
/// it drops the prompt's head and turns `n + 2` into `n * 2`, which repairs
/// `double` and `second-candidate` and never `triple`.
#[test]
fn a_real_direct_program_is_checked_by_the_real_hidden_check() {
    use std::os::unix::fs::PermissionsExt;
    let out = tempfile::tempdir().unwrap();
    let script = out.path().join("direct.sh");
    let head_lines = DIRECT_PROMPT_HEAD.lines().count();
    std::fs::write(
        &script,
        format!("#!/bin/sh\nsed '1,{head_lines}d; s/n + 2/n * 2/'\n"),
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    let tasks = load_tasks(&fixtures()).unwrap();
    let mut config = real_config(&out.path().join("out"), DOUBLING);
    config.direct_generator = Some(format!("cmd:{}", script.display()));
    let run = bench(&GroupRunner::new(), &profile(), &tasks, &config).unwrap();
    assert_eq!(run.rows.len(), tasks.len() * 3);
    let verdicts: Vec<_> = tasks
        .iter()
        .map(|t| {
            let row = run.row(&t.name, ARM_DIRECT_NATIVE).unwrap();
            row.check().unwrap();
            assert_eq!(row.execution_status, ExecutionStatus::Success, "{}", t.name);
            assert!(row.claim.accepted, "{}", t.name);
            (t.name.as_str(), row.verification_status)
        })
        .collect();
    assert_eq!(
        verdicts,
        [
            ("double", VerificationStatus::Pass),
            ("second-candidate", VerificationStatus::Pass),
            ("triple", VerificationStatus::Fail),
        ]
    );
}

// ------------------------------------------------- durable rows, jobs, salvage

/// What a scripted run answers, as a function of the request alone: `cortex`
/// exits 0 on task `a` and 20 elsewhere after a fixed time, the direct
/// program answers, and the hidden check passes on `a` and `c`.
fn deterministic_outcome(request: &ProcRequest) -> ProcOutcome {
    let task = unit_of(request).1;
    if request.program == Path::new(CORTEX) {
        let code = if task == "a" { 0 } else { 20 };
        ProcOutcome::ended(ProcEnd::Exited(code))
            .with_stdout(report_json(if task == "b" { 2 } else { 1 }))
            .with_elapsed(Duration::from_millis(40 + task.len() as u64))
    } else if request.program == Path::new(DIRECT) {
        ProcOutcome::ended(ProcEnd::Exited(0))
            .with_stdout("fn f(n: i64) -> i64 {\n    n * 2\n}\n")
            .with_elapsed(Duration::from_millis(30))
    } else {
        check_outcome(request, task == "a" || task == "c")
    }
}

fn deterministic_runner() -> ScriptedRunner {
    ScriptedRunner::new(|request, _| deterministic_outcome(request))
}

/// The (arm, task) a child runs for: its working directory is
/// `<out>/<arm>/<task>`.
fn unit_of(request: &ProcRequest) -> (String, String) {
    let cwd = request.cwd.clone().expect("every child runs in its copy");
    let name = |p: &Path| p.file_name().unwrap().to_str().unwrap().to_string();
    (name(cwd.parent().unwrap()), name(&cwd))
}

fn deterministic_tasks(root: &Path) -> Vec<BenchTask> {
    ["a", "b", "c"]
        .into_iter()
        .map(|name| {
            let task = scratch_task(root, name);
            std::fs::write(task.dir.join("task.ax"), WITH_HIDDEN).unwrap();
            task
        })
        .collect()
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(bytes))
}

/// The default run (one job, no resume, no salvage arm) writes today's run
/// record byte for byte: the digest is the canonical record of this scripted
/// run as the harness wrote it before its rows were made durable.
#[test]
fn the_default_run_record_is_unchanged() {
    let root = tempfile::tempdir().unwrap();
    let tasks = deterministic_tasks(root.path());
    let mut config = scripted_config(root.path());
    config.direct_generator = Some(format!("cmd:{DIRECT}"));
    let run = bench(&deterministic_runner(), &profile(), &tasks, &config).unwrap();
    let bytes = axon_canonical::canonical_bytes(&run.to_value()).unwrap();
    assert_eq!(
        sha256_hex(&bytes),
        "daea2ee0bc5809d7b7048735115bca4576c59aa7b34d1238ccbb7a34299e7dcf"
    );
}

/// The rows file of `config`'s run as lines, each with its newline.
fn rows_lines(config: &BenchConfig) -> Vec<String> {
    std::fs::read_to_string(config.out_dir.join(ROWS_FILE))
        .unwrap()
        .split_inclusive('\n')
        .map(str::to_string)
        .collect()
}

#[test]
fn every_finished_row_is_kept_in_the_rows_file() {
    let root = tempfile::tempdir().unwrap();
    let tasks = deterministic_tasks(root.path());
    let mut config = scripted_config(root.path());
    config.direct_generator = Some(format!("cmd:{DIRECT}"));
    let run = bench(&deterministic_runner(), &profile(), &tasks, &config).unwrap();
    assert_eq!(run.rows.len(), 9);
    assert!(run.missing.is_empty());
    assert!(run.limitations.is_empty());

    // A header line, then one canonical line per row, in run order here.
    let lines = rows_lines(&config);
    assert_eq!(lines.len(), 1 + run.rows.len());
    assert!(lines.iter().all(|l| l.ends_with('\n')));
    let header = axon_canonical::parse_value(lines[0].trim_end()).unwrap();
    assert_eq!(
        axon_canonical::canonical_bytes(&header).unwrap(),
        lines[0].trim_end().as_bytes()
    );
    let record = run.to_value();
    assert_eq!(header["schema"], "forge-intel-bench-rows/1");
    assert_eq!(header["arms"], record["arms"]);
    assert_eq!(header["generator"], DOUBLING);
    assert_eq!(header["direct_generator"], format!("cmd:{DIRECT}"));
    assert_eq!(header["tasks"], serde_json::json!(["a", "b", "c"]));
    assert_eq!(header["task_digests"].as_array().unwrap().len(), 3);
    assert_eq!(header["jobs"], 1);
    for (line, row) in lines[1..].iter().zip(&run.rows) {
        assert_eq!(line.trim_end().as_bytes(), row.canonical_bytes().unwrap());
    }
    // The direct native verdicts are rows like the others.
    let direct: Vec<_> = run
        .rows
        .iter()
        .filter(|r| r.arm == ARM_DIRECT_NATIVE)
        .map(|r| (r.task.as_str(), r.verification_status))
        .collect();
    assert_eq!(
        direct,
        [
            ("a", VerificationStatus::Pass),
            ("b", VerificationStatus::Fail),
            ("c", VerificationStatus::Pass),
        ]
    );
    // `assemble` rebuilds the record from the file alone.
    assert_eq!(assemble(&config.out_dir).unwrap(), run);
    // A new run into the same directory finds the rows file and is refused
    // before it starts anything.
    let runner = deterministic_runner();
    assert!(matches!(
        bench(&runner, &profile(), &tasks, &config),
        Err(ForgeError::Io(_))
    ));
    assert!(runner.requests().is_empty());
}

#[test]
fn a_run_cut_short_is_assembled_with_its_missing_pairs_then_resumed() {
    let root = tempfile::tempdir().unwrap();
    let tasks = deterministic_tasks(root.path());
    let mut config = scripted_config(root.path());
    config.direct_generator = Some(format!("cmd:{DIRECT}"));
    let full = bench(&deterministic_runner(), &profile(), &tasks, &config).unwrap();

    // The run as it was left by an end after four rows, in the middle of
    // writing the fifth: the copies of every unit are there, the rows file
    // holds four rows and half a line.
    let lines = rows_lines(&config);
    let fifth = &lines[5];
    let cut = format!("{}{}", lines[..5].concat(), &fifth[..fifth.len() / 2]);
    std::fs::write(config.out_dir.join(ROWS_FILE), &cut).unwrap();

    let partial = assemble(&config.out_dir).unwrap();
    assert_eq!(partial.rows, full.rows[..4]);
    let pair = |task: &str, arm: &str| (task.to_string(), arm.to_string());
    let missing = [
        pair("b", ARM_FIXED_STRATEGY),
        pair("b", ARM_DIRECT_NATIVE),
        pair("c", ARM_BASELINE),
        pair("c", ARM_FIXED_STRATEGY),
        pair("c", ARM_DIRECT_NATIVE),
    ];
    assert_eq!(partial.missing, missing);
    assert_eq!(partial.limitations, ["incomplete: 5 of 9 rows missing"]);
    let record = partial.to_value();
    assert_eq!(
        record["missing"][0],
        serde_json::json!({"task": "b", "arm": ARM_FIXED_STRATEGY})
    );
    assert_eq!(
        record["limitations"],
        serde_json::json!(["incomplete: 5 of 9 rows missing"])
    );
    assert_eq!(record["arms"], full.to_value()["arms"]);
    // Reading takes nothing away.
    assert_eq!(
        std::fs::read_to_string(config.out_dir.join(ROWS_FILE)).unwrap(),
        cut
    );

    // The resumed run runs the five missing pairs only, in run order, over
    // fresh copies, and its record is the record of the whole run.
    config.resume = true;
    let runner = deterministic_runner();
    let resumed = bench(&runner, &profile(), &tasks, &config).unwrap();
    assert_eq!(resumed, full);
    let ran: Vec<(String, String)> = runner
        .requests()
        .iter()
        .filter(|r| r.program != Path::new(AXON))
        .map(|r| {
            let (arm, task) = unit_of(r);
            (task, arm)
        })
        .collect();
    assert_eq!(ran, missing);
    let lines = rows_lines(&config);
    assert_eq!(lines.len(), 10);
    assert!(lines.iter().all(|l| l.ends_with('\n')));
    // A finished run resumed runs nothing.
    let runner = deterministic_runner();
    assert_eq!(bench(&runner, &profile(), &tasks, &config).unwrap(), full);
    assert!(runner.requests().is_empty());
}

#[test]
fn a_resume_of_another_run_is_refused_before_anything_runs() {
    let root = tempfile::tempdir().unwrap();
    let tasks = deterministic_tasks(root.path());
    let mut config = scripted_config(root.path());
    bench(&deterministic_runner(), &profile(), &tasks, &config).unwrap();
    let kept = std::fs::read(config.out_dir.join(ROWS_FILE)).unwrap();
    config.resume = true;

    let refused =
        |config: &BenchConfig, tasks: &[BenchTask], profile: &IntelligenceStrategyProfile| {
            let runner = deterministic_runner();
            let field = refused_field(bench(&runner, profile, tasks, config));
            assert!(runner.requests().is_empty(), "{field}: nothing runs");
            field
        };
    let mut other = config.clone();
    other.generator = "literal:\n    n + n\n".into();
    assert_eq!(refused(&other, &tasks, &profile()), "generator");
    let mut other = config.clone();
    other.salvage_arm = true;
    assert_eq!(refused(&other, &tasks, &profile()), "arms");
    let mut deeper = profile();
    deeper.bounds.max_iterations = 5;
    assert_eq!(refused(&config, &tasks, &deeper), "arms");
    assert_eq!(refused(&config, &tasks[..2], &profile()), "tasks");
    let mut other = config.clone();
    other.direct_generator = Some(format!("cmd:{DIRECT}"));
    assert_eq!(refused(&other, &tasks, &profile()), "direct_generator");
    let mut other = config.clone();
    other.jobs = 2;
    assert_eq!(refused(&other, &tasks, &profile()), "jobs");
    let mut other = config.clone();
    other.run_deadline = Duration::from_secs(1);
    assert_eq!(refused(&other, &tasks, &profile()), "run_deadline_ms");
    // A task whose files changed is another task.
    std::fs::write(tasks[1].dir.join("notes.txt"), "changed").unwrap();
    assert_eq!(refused(&config, &tasks, &profile()), "task_digests");
    std::fs::remove_file(tasks[1].dir.join("notes.txt")).unwrap();
    // The rows file is untouched by every refusal.
    assert_eq!(std::fs::read(config.out_dir.join(ROWS_FILE)).unwrap(), kept);

    // Nothing to resume.
    let mut fresh = config.clone();
    fresh.out_dir = root.path().join("fresh");
    assert_eq!(refused(&fresh, &tasks, &profile()), "resume");
}

#[test]
fn jobs_run_units_at_once_and_give_the_rows_of_one_job() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    let root = tempfile::tempdir().unwrap();
    let tasks = deterministic_tasks(root.path());
    let mut config = scripted_config(root.path());
    config.direct_generator = Some(format!("cmd:{DIRECT}"));
    config.out_dir = root.path().join("one");
    let one = bench(&deterministic_runner(), &profile(), &tasks, &config).unwrap();

    // The same answers, with the units of task `a` slow: under four jobs
    // they finish after units started later.
    let (live, peak) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let (in_flight, most) = (live.clone(), peak.clone());
    let runner = ScriptedRunner::new(move |request, _| {
        let now = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        most.fetch_max(now, Ordering::SeqCst);
        if unit_of(request).1 == "a" && request.program != Path::new(AXON) {
            std::thread::sleep(Duration::from_millis(300));
        }
        let outcome = deterministic_outcome(request);
        in_flight.fetch_sub(1, Ordering::SeqCst);
        outcome
    });
    config.out_dir = root.path().join("four");
    config.jobs = 4;
    let four = bench(&runner, &profile(), &tasks, &config).unwrap();
    let peak = peak.load(Ordering::SeqCst);
    assert!((2..=4).contains(&peak), "{peak} children at once");
    assert_eq!(runner.requests().len(), 9 * 2);

    // The rows file is in the order the units finished; the record is not.
    let lines = rows_lines(&config);
    let first = Measurement::parse(lines[1].trim_end()).unwrap();
    assert_ne!(
        (first.task.as_str(), first.arm.as_str()),
        ("a", ARM_BASELINE)
    );
    assert_eq!(four.rows, one.rows);
    assert_eq!(four.arms, one.arms);
    assert_eq!(four.tasks, one.tasks);
    assert!(four.missing.is_empty());
    assert_eq!(four.limitations, ["latency_not_claimed: concurrent jobs 4"]);
    let mut record = four.to_value();
    assert_eq!(
        record.as_object_mut().unwrap().remove("limitations"),
        Some(serde_json::json!([
            "latency_not_claimed: concurrent jobs 4"
        ]))
    );
    assert_eq!(record, one.to_value());
    assert_eq!(assemble(&config.out_dir).unwrap(), four);

    // Zero jobs is refused.
    config.jobs = 0;
    config.out_dir = root.path().join("zero");
    assert_eq!(
        refused_field(bench(&deterministic_runner(), &profile(), &tasks, &config)),
        "jobs"
    );
}

#[test]
fn only_the_salvage_arms_cortex_children_get_the_salvage_variable() {
    let root = tempfile::tempdir().unwrap();
    let tasks = deterministic_tasks(root.path());
    let mut config = scripted_config(root.path());
    config.direct_generator = Some(format!("cmd:{DIRECT}"));
    config.salvage_arm = true;
    let runner = deterministic_runner();
    let run = bench(&runner, &profile(), &tasks, &config).unwrap();

    // A third `cortex` arm: the supplied profile and flags again.
    let arms: Vec<&str> = run.arms.iter().map(|a| a.arm).collect();
    assert_eq!(arms, [ARM_BASELINE, ARM_FIXED_STRATEGY, ARM_SALVAGE]);
    assert_eq!(run.arms[2].profile, run.arms[1].profile);
    assert_eq!(run.arms[2].flags, run.arms[1].flags);
    let of_a: Vec<&str> = run
        .rows
        .iter()
        .filter(|r| r.task == "a")
        .map(|r| r.arm.as_str())
        .collect();
    assert_eq!(
        of_a,
        [
            ARM_BASELINE,
            ARM_FIXED_STRATEGY,
            ARM_SALVAGE,
            ARM_DIRECT_NATIVE
        ]
    );
    assert_eq!(run.rows.len(), 12);

    let requests = runner.requests();
    let mut salvage_children = 0;
    for request in &requests {
        let (arm, _) = unit_of(request);
        if request.program == Path::new(CORTEX) && arm == ARM_SALVAGE {
            salvage_children += 1;
            assert_eq!(
                request.env_set,
                [(SALVAGE_ENV.to_string(), "1".to_string())]
            );
            assert_eq!(request.env_remove, REMOVED_ENV);
        } else if request.program == Path::new(CORTEX) || request.program == Path::new(DIRECT) {
            assert!(request.env_set.is_empty());
            assert_eq!(
                request.env_remove,
                [REMOVED_ENV.as_slice(), &[SALVAGE_ENV]].concat()
            );
        } else {
            // The hidden check runs no model.
            assert!(request.env_set.is_empty(), "{arm}: {:?}", request.program);
            assert_eq!(request.env_remove, REMOVED_ENV);
        }
    }
    assert_eq!(salvage_children, 3);
    // Apart from its copy, a salvage child is the supplied profile's child.
    let args_of = |arm: &str| {
        let child = requests
            .iter()
            .find(|r| {
                r.program == Path::new(CORTEX) && unit_of(r) == (arm.to_string(), "a".to_string())
            })
            .unwrap();
        let copy = child.cwd.clone().unwrap();
        child
            .args
            .iter()
            .map(|a| a.replace(copy.to_str().unwrap(), "<copy>"))
            .collect::<Vec<_>>()
    };
    assert_eq!(args_of(ARM_SALVAGE), args_of(ARM_FIXED_STRATEGY));
    assert_eq!(assemble(&config.out_dir).unwrap(), run);
}

// ------------------------------------------------- model usage, stop-before

/// A `cortex-repair/1` document whose `model_usage` block holds two calls,
/// the first cut at the reply cap and the second its salvage follow-up, and
/// `totals` as given.
fn usage_report_json(totals: &str) -> String {
    let calls = r#"[{"prompt_tokens":40,"completion_tokens":8192,"reasoning_tokens":8100,"finish_reason":"length","latency_ms":700,"device_ms":650,"queue_ms":5,"salvage":false},{"prompt_tokens":60,"completion_tokens":50,"reasoning_tokens":0,"finish_reason":"stop","latency_ms":300,"device_ms":250,"queue_ms":15,"salvage":true}]"#;
    format!(
        r#"{{"schema":"{CORTEX_REPORT_SCHEMA}","outcome":"scripted","budget":{{"proposals_used":1}},"model_usage":{{"calls":{calls},"totals":{totals}}}}}"#
    )
}

/// A runner whose `cortex` prints [`usage_report_json`] after 1.5 s and whose
/// hidden check passes.
fn usage_runner(totals: &'static str) -> ScriptedRunner {
    ScriptedRunner::new(move |request, _| {
        if request.program == Path::new(CORTEX) {
            ProcOutcome::ended(ProcEnd::Exited(0))
                .with_stdout(usage_report_json(totals))
                .with_elapsed(Duration::from_millis(1500))
        } else {
            check_outcome(request, true)
        }
    })
}

#[test]
fn a_model_usage_block_is_kept_on_the_row_and_fills_tokens_and_device_time() {
    let root = tempfile::tempdir().unwrap();
    let config = scripted_config(root.path());
    let task = scratch_task(root.path(), "t");
    let totals = r#"{"prompt_tokens":100,"completion_tokens":8242,"reasoning_tokens":8100,"latency_ms":1000,"device_ms":900,"queue_ms":20}"#;
    let run = bench(&usage_runner(totals), &profile(), &[task], &config).unwrap();
    let expected = ModelUsage {
        calls: 2,
        truncated_calls: 1,
        salvage_calls: 1,
        prompt_tokens: Some(100),
        completion_tokens: Some(8242),
        reasoning_tokens: Some(8100),
        latency_ms: Some(1000),
        device_ms: Some(900),
        queue_ms: Some(20),
        // The rest of the 1500 ms the child ran.
        check_ms: Some(500),
    };
    assert_eq!(run.rows.len(), 2);
    for row in &run.rows {
        assert_eq!(row.wall_ms, 1500);
        assert_eq!(row.model_usage.as_ref(), Some(&expected), "{}", row.arm);
        assert_eq!(row.tokens_generated, Metric::known("8242", "tokens"));
        assert_eq!(row.device_ms, Metric::known("900", "ms"));
        // The block says nothing of these.
        assert!(row.tokens_forced.is_unknown());
        assert!(row.peak_memory_bytes.is_unknown());
    }
    // The rows file holds the block, and the row read back is the row.
    let lines = rows_lines(&config);
    let line: serde_json::Value = serde_json::from_str(&lines[1]).unwrap();
    assert_eq!(
        line["model_usage"],
        serde_json::json!({
            "calls": 2, "truncated_calls": 1, "salvage_calls": 1,
            "prompt_tokens": 100, "completion_tokens": 8242, "reasoning_tokens": 8100,
            "latency_ms": 1000, "device_ms": 900, "queue_ms": 20, "check_ms": 500,
        })
    );
    assert_eq!(
        Measurement::parse(lines[1].trim_end()).unwrap(),
        run.rows[0]
    );
    assert_eq!(assemble(&config.out_dir).unwrap(), run);

    // A total given as `null` is unknown, never 0: the metric keeps its
    // reason, and without the model time there is no check time.
    let root = tempfile::tempdir().unwrap();
    let config = scripted_config(root.path());
    let task = scratch_task(root.path(), "t");
    let totals = r#"{"prompt_tokens":100,"completion_tokens":null,"reasoning_tokens":null,"latency_ms":null,"device_ms":null,"queue_ms":null}"#;
    let run = bench(&usage_runner(totals), &profile(), &[task], &config).unwrap();
    let unmetered = bench(
        &scripted(ProcEnd::Exited(0), true),
        &profile(),
        &[scratch_task(root.path(), "u")],
        &BenchConfig::new(CORTEX, AXON, DOUBLING, root.path().join("plain")),
    )
    .unwrap();
    for row in &run.rows {
        let usage = row.model_usage.as_ref().unwrap();
        assert_eq!((usage.calls, usage.truncated_calls), (2, 1));
        assert_eq!(usage.prompt_tokens, Some(100));
        assert_eq!(usage.completion_tokens, None);
        assert_eq!(usage.check_ms, None);
        assert_eq!(row.tokens_generated, unmetered.rows[0].tokens_generated);
        assert_eq!(row.device_ms, unmetered.rows[0].device_ms);
    }
    let line: serde_json::Value = serde_json::from_str(&rows_lines(&config)[1]).unwrap();
    assert_eq!(line["model_usage"]["device_ms"], serde_json::Value::Null);
    // A document without the block gives a row without the key.
    assert!(unmetered.rows.iter().all(|r| r.model_usage.is_none()));
    assert!(unmetered.rows[0].to_value().get("model_usage").is_none());
}

/// A runner whose `cortex` answers after a minute and whose hidden check
/// passes.
fn minute_runner() -> ScriptedRunner {
    ScriptedRunner::new(|request, _| {
        if request.program == Path::new(CORTEX) {
            ProcOutcome::ended(ProcEnd::Exited(0))
                .with_stdout(report_json(1))
                .with_elapsed(Duration::from_secs(60))
        } else {
            check_outcome(request, true)
        }
    })
}

#[test]
fn stop_before_starts_no_unit_that_would_end_past_it_and_a_resume_finishes() {
    let root = tempfile::tempdir().unwrap();
    let tasks: Vec<BenchTask> = ["a", "b", "c"]
        .into_iter()
        .map(|name| scratch_task(root.path(), name))
        .collect();
    // A time a day away changes nothing.
    let mut far = BenchConfig::new(CORTEX, AXON, DOUBLING, root.path().join("far"));
    far.stop_before = Some(SystemTime::now() + Duration::from_secs(86_400));
    let full = bench(&minute_runner(), &profile(), &tasks, &far).unwrap();
    assert_eq!(full.rows.len(), 6);
    assert!(full.missing.is_empty() && full.limitations.is_empty());

    // Thirty seconds away: the first unit starts (no row yet sets a pace);
    // its row took a minute, so no further unit would end in time.
    let mut config = scripted_config(root.path());
    config.stop_before = Some(SystemTime::now() + Duration::from_secs(30));
    let runner = minute_runner();
    let stopped = bench(&runner, &profile(), &tasks, &config).unwrap();
    assert_eq!(stopped.rows, full.rows[..1]);
    assert_eq!(stopped.missing.len(), 5);
    assert_eq!(stopped.limitations, ["incomplete: 5 of 6 rows missing"]);
    let started = |runner: &ScriptedRunner| {
        runner
            .requests()
            .iter()
            .filter(|r| r.program == Path::new(CORTEX))
            .count()
    };
    assert_eq!(started(&runner), 1);
    // The header and the one row: the run can be resumed.
    assert_eq!(rows_lines(&config).len(), 2);
    assert_eq!(assemble(&config.out_dir).unwrap(), stopped);

    // Resumed under the same time, the kept row sets the pace: nothing starts.
    config.resume = true;
    let runner = minute_runner();
    assert_eq!(
        bench(&runner, &profile(), &tasks, &config).unwrap(),
        stopped
    );
    assert_eq!(started(&runner), 0);
    // Without it, the resume finishes the run.
    config.stop_before = None;
    let runner = minute_runner();
    assert_eq!(bench(&runner, &profile(), &tasks, &config).unwrap(), full);
    assert_eq!(started(&runner), 5);

    // With four jobs, each worker asks before it takes a unit: a time
    // already past starts none.
    let mut past = BenchConfig::new(CORTEX, AXON, DOUBLING, root.path().join("past"));
    past.jobs = 4;
    past.stop_before = Some(SystemTime::now() - Duration::from_secs(1));
    let runner = minute_runner();
    let none = bench(&runner, &profile(), &tasks, &past).unwrap();
    assert!(none.rows.is_empty());
    assert_eq!(
        none.limitations,
        [
            "incomplete: 6 of 6 rows missing",
            "latency_not_claimed: concurrent jobs 4"
        ]
    );
    assert_eq!(started(&runner), 0);
}
