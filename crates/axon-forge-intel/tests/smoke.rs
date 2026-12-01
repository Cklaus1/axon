//! FI-11: the smoke of the run (`tasks/forge-intel-spec.md`, FI-11).
//!
//! In a temp directory, with the built binary only:
//!
//! 1. `forge-intel bench run` over the fixture tasks with a stub generator
//!    and a stub direct native program;
//! 2. `forge-intel perf report` over the run record it printed;
//! 3. `forge-intel validate performance-report-payload` on that report.
//!
//! Signal: three exit 0, the same denominator in all three arms,
//! `recommendation` `HOLD`, a `mock_generator` limitation, no
//! `baseline_not_measured` limitation, and `git status --short --ignored` of
//! the repository identical before and after.

mod common;

use std::path::Path;
use std::process::{Command, Output};

use serde_json::{json, Value};

use axon_forge_intel::bench::{
    ARM_BASELINE, ARM_DIRECT_NATIVE, ARM_FIXED_STRATEGY, DIRECT_PROMPT_HEAD,
};
use axon_forge_intel::contracts::{Contract, Termination, DIRECT_NATIVE};
use axon_forge_intel::strategy::{strategy_profile, StrategyConfiguration};

const HEX: &str = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";

/// The stub generator: every proposal is this body, which repairs `double`
/// and `second-candidate`'s defect and never `triple`.
const GENERATOR: &str = "literal:\n    n * 2\n";

fn repository() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
}

/// `git status --short --ignored` of the repository, as printed.
fn status() -> String {
    let out = Command::new("git")
        .arg("-C")
        .arg(repository())
        .args(["status", "--short", "--ignored"])
        .output()
        .expect("git starts");
    assert!(
        out.status.success(),
        "git status: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("git status prints UTF-8")
}

fn forge(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_forge-intel"))
        .args(args)
        .output()
        .expect("forge-intel starts")
}

/// Exit 0 with an empty stderr; returns stdout.
fn exit_0(step: &str, args: &[&str]) -> Vec<u8> {
    let out = forge(args);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{step}: {stderr}");
    assert_eq!(stderr, "", "{step}");
    out.stdout
}

fn text(path: &Path) -> &str {
    path.to_str().expect("a UTF-8 path")
}

#[test]
fn smoke_bench_run_perf_report_validate() {
    let before = status();

    let dir = tempfile::tempdir().unwrap();
    let at = |name: &str| dir.path().join(name);
    let tasks = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tasks");

    let mut configuration = StrategyConfiguration::repair(
        4,
        3,
        vec![
            "obligation:hidden-check".into(),
            "obligation:no-regression".into(),
        ],
    );
    configuration.termination = vec![Termination::Deadline, Termination::NoEvidenceGain];
    let profile = strategy_profile("strategy:fixed-walk", &configuration).unwrap();
    std::fs::write(at("profile.json"), profile.canonical_bytes().unwrap()).unwrap();
    let unknown = json!({"value": null, "unknown_reason": "not measured by the smoke"});
    let comparison = json!({
        "incumbent_arm": ARM_BASELINE,
        "candidate_arm": ARM_FIXED_STRATEGY,
        "incumbent_ref": "strategy:fixed-walk#baseline",
        "candidate_ref": "strategy:fixed-walk",
        "workload_ref": "workload:fixture-tasks",
        "baselines": [DIRECT_NATIVE, ARM_BASELINE],
        "lifecycle_costs": {
            "discovery": unknown,
            "compilation": unknown,
            "evaluation": unknown,
            "failed_research": unknown,
            "maintenance": unknown,
        },
    });
    std::fs::write(at("comparison.json"), comparison.to_string()).unwrap();
    // The stub direct program: the prompt without its head, `+ 2` made `* 2`.
    {
        use std::os::unix::fs::PermissionsExt;
        let head_lines = DIRECT_PROMPT_HEAD.lines().count();
        std::fs::write(
            at("direct.sh"),
            format!("#!/bin/sh\nsed '1,{head_lines}d; s/n + 2/n * 2/'\n"),
        )
        .unwrap();
        std::fs::set_permissions(at("direct.sh"), std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let direct = format!("cmd:{}", text(&at("direct.sh")));

    // 1. bench run. The deadlines are generous: a loaded host must not turn
    // the run into timeouts.
    let run = exit_0(
        "bench run",
        &[
            "bench",
            "run",
            "--tasks",
            text(&tasks),
            "--profile",
            text(&at("profile.json")),
            "--cortex",
            text(&common::cortex_bin()),
            "--axon",
            text(&common::axon_bin()),
            "--generator",
            GENERATOR,
            "--out",
            text(&at("out")),
            "--direct-generator",
            &direct,
            "--run-deadline-ms",
            "900000",
            "--check-deadline-ms",
            "300000",
        ],
    );
    std::fs::write(at("run.json"), &run).unwrap();

    // 2. perf report.
    let report = exit_0(
        "perf report",
        &[
            "perf",
            "report",
            text(&at("run.json")),
            text(&at("comparison.json")),
            "--experiment-ref",
            &format!("exp.fixture-repair@cl22:{HEX}"),
            "--evidence-ref",
            &format!("cl22:{HEX}"),
        ],
    );
    std::fs::write(at("report.json"), &report).unwrap();

    // 3. validate.
    let verdict = exit_0(
        "validate",
        &[
            "validate",
            "performance-report-payload",
            text(&at("report.json")),
        ],
    );
    let verdict: Value = serde_json::from_slice(&verdict).unwrap();
    assert_eq!(
        verdict,
        json!({"kind": "performance-report-payload", "valid": true})
    );

    let run: Value = serde_json::from_slice(&run).unwrap();
    let assigned = run["tasks"].as_array().unwrap().len() as u64;
    assert_eq!(assigned, 3, "the fixture tasks: {}", run["tasks"]);
    assert_eq!(run["rows"].as_array().unwrap().len() as u64, 3 * assigned);
    assert_eq!(run["direct_generator"], direct.as_str());

    let report: Value = serde_json::from_slice(&report).unwrap();
    let arms = report["arms"].as_array().unwrap();
    assert_eq!(arms.len(), 3);
    assert_eq!(arms[0]["arm"], ARM_BASELINE);
    assert_eq!(arms[1]["arm"], ARM_FIXED_STRATEGY);
    assert_eq!(arms[2]["arm"], ARM_DIRECT_NATIVE);
    // Equal denominators: every arm is counted against the assigned tasks.
    for arm in arms {
        assert_eq!(arm["tasks_total"], assigned, "{}", arm["arm"]);
    }
    assert_eq!(report["recommendation"], "HOLD");
    let limitations = report["measurement_limitations"].as_array().unwrap();
    let has = |prefix: &str| {
        limitations
            .iter()
            .any(|l| l.as_str().is_some_and(|l| l.starts_with(prefix)))
    };
    assert!(has("mock_generator:"), "{limitations:?}");
    assert!(!has("baseline_not_measured:"), "{limitations:?}");

    println!(
        "smoke: bench run 0, perf report 0, validate 0; tasks_total {} / {} / {}; \
         verified_successes {} / {} / {}; recommendation {}; limitations {}",
        arms[0]["tasks_total"],
        arms[1]["tasks_total"],
        arms[2]["tasks_total"],
        arms[0]["verified_successes"],
        arms[1]["verified_successes"],
        arms[2]["verified_successes"],
        report["recommendation"],
        report["measurement_limitations"],
    );

    drop(dir);
    assert_eq!(status(), before, "the smoke changed the repository");
}
