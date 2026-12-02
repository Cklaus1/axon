//! FI-6: the performance report, its arithmetic, the Pareto view and the three
//! recommendations.
//!
//! Every expected number here is computed by this file, with its own integer
//! arithmetic, and compared with what the crate reports.

mod common;

use std::collections::BTreeMap;

use axon_forge_intel::contracts::{
    is_decimal_string, validate, validate_and_check, BreakEven, Contract, ContractKind,
    ExecutionStatus, LifecycleCosts, Metric, PerformanceArm, PerformanceReportPayload,
    Recommendation, VerificationStatus, DIRECT_NATIVE, REQUIRED_ARM_METRICS,
};
use axon_forge_intel::error::ForgeError;
use axon_forge_intel::perf::report::{
    break_even, report, tasks_in, Decimal, MeasurementSet, NoBreakEven, ParetoView,
    BASELINE_NOT_BEATEN, BASELINE_NOT_MEASURED, BREAK_EVEN, COST_METRIC, COST_NOT_CLAIMED,
    LATENCY_METRIC, LATENCY_NOT_CLAIMED, MODEL_CALLS_TOTAL, PROPOSALS_USED_TOTAL,
    SALVAGE_CALLS_TOTAL, SALVAGE_RATE, TASKS_PER_MIN, TRUNCATED_CALLS_TOTAL, TRUNCATION_RATE,
    VERIFIED_PER_MIN, WALL_MS_TOTAL,
};
use axon_forge_intel::perf::{
    is_mock_limitation, mock_limitation, CandidateClaim, Measurement, MockPart, ModelUsage,
};
use common::{SplitMix64, SEEDS};
use serde_json::Value;

const HEX: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const INCUMBENT: &str = "incumbent";
const CANDIDATE: &str = "candidate";

fn evidence() -> String {
    format!("cl22:{HEX}")
}

fn experiment() -> String {
    format!("exp.repair-1@cl22:{HEX}")
}

fn ms(value: &str) -> Metric {
    Metric::known(value, "ms")
}

/// A run that passed and was accepted, with every quantity known.
fn run(task: &str, arm: &str) -> Measurement {
    Measurement {
        task: task.to_string(),
        arm: arm.to_string(),
        execution_status: ExecutionStatus::Success,
        verification_status: VerificationStatus::Pass,
        claim: CandidateClaim {
            accepted: true,
            exit_code: Some(0),
            report: None,
        },
        proposals_used: Some(1),
        wall_ms: 100,
        timed_out: false,
        cancel_requested: false,
        cancel_acknowledged: false,
        tokens_generated: Metric::known("10", "tokens"),
        tokens_forced: Metric::known("0", "tokens"),
        device_ms: ms("10"),
        peak_memory_bytes: Metric::known("1000", "bytes"),
        model_usage: None,
        limitations: Vec::new(),
    }
}

/// A run whose check failed after the candidate abstained.
fn failed(task: &str, arm: &str) -> Measurement {
    let mut r = run(task, arm);
    r.verification_status = VerificationStatus::Fail;
    r.claim.accepted = false;
    r.claim.exit_code = Some(20);
    r
}

fn task_names(count: usize) -> Vec<String> {
    (0..count).map(|i| format!("t{i:02}")).collect()
}

/// The set around `rows`: `count` assigned tasks, every lifecycle cost known
/// in the unit of the cost metric.
fn set(rows: Vec<Measurement>, count: usize) -> MeasurementSet {
    MeasurementSet {
        rows,
        tasks: task_names(count),
        incumbent_arm: INCUMBENT.to_string(),
        candidate_arm: CANDIDATE.to_string(),
        incumbent_ref: "cap.repair@1#baseline".to_string(),
        candidate_ref: "cap.repair@1#fixed".to_string(),
        workload_ref: format!("sha256:{HEX}"),
        baselines: vec!["direct_native".to_string()],
        lifecycle_costs: LifecycleCosts {
            discovery: ms("900"),
            compilation: ms("0"),
            evaluation: ms("40"),
            failed_research: ms("0"),
            maintenance: ms("100"),
        },
        limitations: Vec::new(),
    }
}

/// The direct native baseline's run of one task: it abstains and fails the
/// check, at 20 ms of device time and 150 ms of wall time. Every candidate
/// the recommendation tests start from verifies at least as much, more
/// cheaply and faster, so it never decides their advice.
fn native_abstains(task: &str) -> Measurement {
    let mut r = failed(task, DIRECT_NATIVE);
    r.device_ms = ms("20");
    r.wall_ms = 150;
    r
}

/// `count` tasks, both arms pass every one; the candidate takes `candidate`
/// device and wall milliseconds per task against the incumbent's `incumbent`.
/// The direct native baseline is measured beside them ([`native_abstains`]).
fn both_pass(count: usize, incumbent: (&str, u64), candidate: (&str, u64)) -> Vec<Measurement> {
    let mut rows = Vec::new();
    for task in task_names(count) {
        for (arm, (device, wall)) in [(INCUMBENT, incumbent), (CANDIDATE, candidate)] {
            let mut r = run(&task, arm);
            r.device_ms = ms(device);
            r.wall_ms = wall;
            rows.push(r);
        }
        rows.push(native_abstains(&task));
    }
    rows
}

/// Twenty tasks on which the candidate is as correct, cheaper and faster than
/// the incumbent, and dominates the direct native baseline: the rows every
/// recommendation test starts from. Saving 5 ms a request against 1000 ms of
/// discovery and maintenance: break-even at 200.
fn winning() -> MeasurementSet {
    set(both_pass(20, ("10", 100), ("5", 80)), 20)
}

/// `s` without the rows of `arm`.
fn without_arm(mut s: MeasurementSet, arm: &str) -> MeasurementSet {
    s.rows.retain(|r| r.arm != arm);
    s
}

fn row_mut<'a>(s: &'a mut MeasurementSet, task: usize, arm: &str) -> &'a mut Measurement {
    let name = task_names(task + 1).pop().unwrap();
    s.rows
        .iter_mut()
        .find(|r| r.task == name && r.arm == arm)
        .unwrap_or_else(|| panic!("no row {name} {arm}"))
}

fn built(s: &MeasurementSet) -> PerformanceReportPayload {
    let payload = report(s, &experiment(), &evidence()).unwrap_or_else(|e| panic!("refused: {e}"));
    // What `report` returns passes both contract layers as text.
    let text = String::from_utf8(payload.canonical_bytes().unwrap()).unwrap();
    validate_and_check(ContractKind::PerformanceReportPayload, &text)
        .unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(PerformanceReportPayload::parse(&text).unwrap(), payload);
    payload
}

fn refused(s: &MeasurementSet, field: &str, needle: &str) {
    match report(s, &experiment(), &evidence()) {
        Err(ForgeError::Refused {
            operation,
            field: f,
            reason,
        }) => {
            assert_eq!(operation, "perf.report");
            assert_eq!(f, field, "{reason}");
            assert!(reason.contains(needle), "{reason:?} lacks {needle:?}");
        }
        other => panic!("expected a refusal at {field}, got {other:?}"),
    }
}

fn arm_of<'a>(payload: &'a PerformanceReportPayload, name: &str) -> &'a PerformanceArm {
    payload
        .arms
        .iter()
        .find(|a| a.arm == name)
        .unwrap_or_else(|| panic!("no arm {name}"))
}

fn limitation<'a>(payload: &'a PerformanceReportPayload, prefix: &str) -> Vec<&'a str> {
    payload
        .measurement_limitations
        .iter()
        .filter(|l| l.starts_with(prefix))
        .map(String::as_str)
        .collect()
}

fn known_value(metric: &Metric) -> (&str, &str, Option<u64>) {
    match metric {
        Metric::Known {
            value,
            unit,
            sample_count,
        } => (value, unit, *sample_count),
        Metric::Unknown { unknown_reason } => panic!("unknown: {unknown_reason}"),
    }
}

fn unknown_reason(metric: &Metric) -> &str {
    match metric {
        Metric::Unknown { unknown_reason } => unknown_reason,
        known => panic!("known: {known:?}"),
    }
}

// ----------------------------------------------------------------- counts

#[test]
fn every_arm_reports_the_all_task_denominator_and_both_cancellation_counts_i022() {
    let tasks = task_names(6);
    let mut rows = Vec::new();
    for arm in [INCUMBENT, CANDIDATE, "direct_native"] {
        // t00 passes and is accepted.
        rows.push(run(&tasks[0], arm));
        // t01 is accepted and wrong.
        let mut wrong = run(&tasks[1], arm);
        wrong.verification_status = VerificationStatus::Fail;
        rows.push(wrong);
        // t02 abstains.
        rows.push(failed(&tasks[2], arm));
        // t03 times out.
        let mut slow = failed(&tasks[3], arm);
        slow.execution_status = ExecutionStatus::Timeout;
        slow.verification_status = VerificationStatus::NotRun;
        slow.timed_out = true;
        slow.claim.exit_code = None;
        rows.push(slow);
        // t04 is cancelled and acknowledges it.
        let mut cancelled = failed(&tasks[4], arm);
        cancelled.execution_status = ExecutionStatus::Cancelled;
        cancelled.verification_status = VerificationStatus::NotRun;
        cancelled.cancel_requested = true;
        cancelled.cancel_acknowledged = true;
        rows.push(cancelled);
        // t05: cancellation was requested and never acknowledged; the run
        // passed all the same.
        let mut ignored = run(&tasks[5], arm);
        ignored.cancel_requested = true;
        ignored.claim.accepted = arm != CANDIDATE;
        rows.push(ignored);
    }
    let payload = built(&set(rows, 6));
    assert_eq!(
        payload.arms.iter().map(|a| &a.arm).collect::<Vec<_>>(),
        [INCUMBENT, CANDIDATE, "direct_native"],
        "incumbent, candidate, then the rest by name"
    );
    for arm in &payload.arms {
        assert_eq!(arm.tasks_total, 6, "{}", arm.arm);
        assert_eq!(arm.verified_successes, 2);
        assert_eq!(arm.wrong_accepted, 1);
        assert_eq!(arm.timed_out, 1);
        assert_eq!(arm.cancel_requested, 2);
        assert_eq!(arm.cancel_acknowledged, 1);
        assert_eq!(arm.accepted + arm.abstained, arm.tasks_total);
    }
    // A verified run the candidate did not claim is a success and an
    // abstention, not an acceptance.
    assert_eq!(arm_of(&payload, INCUMBENT).accepted, 3);
    assert_eq!(arm_of(&payload, INCUMBENT).abstained, 3);
    assert_eq!(arm_of(&payload, CANDIDATE).accepted, 2);
    assert_eq!(arm_of(&payload, CANDIDATE).abstained, 4);
    // A measured baseline is not reported as missing.
    assert!(limitation(&payload, BASELINE_NOT_MEASURED).is_empty());
}

/// A row in any state the row invariants allow.
fn seeded_row(rng: &mut SplitMix64, task: &str, arm: &str) -> Measurement {
    let mut r = run(task, arm);
    let executions = ExecutionStatus::ALL;
    r.execution_status = executions[rng.below(executions.len() as u64) as usize];
    let verdicts: &[VerificationStatus] = if r.execution_status == ExecutionStatus::Success {
        VerificationStatus::ALL
    } else {
        &[
            VerificationStatus::Fail,
            VerificationStatus::Inconclusive,
            VerificationStatus::NotRun,
        ]
    };
    r.verification_status = verdicts[rng.below(verdicts.len() as u64) as usize];
    r.claim.accepted = rng.below(2) == 0;
    r.timed_out = r.execution_status == ExecutionStatus::Timeout;
    r.cancel_requested = rng.below(3) == 0;
    r.cancel_acknowledged = r.cancel_requested && rng.below(2) == 0;
    r.wall_ms = rng.below(5000);
    r.proposals_used = (rng.below(4) != 0).then(|| rng.below(9));
    r.device_ms = match rng.below(5) {
        0 => Metric::unknown("the runtime does not attribute device time"),
        _ => ms(&thousandths(rng.below(100_000))),
    };
    r
}

/// `n` thousandths as a decimal string, in one of its spellings.
fn thousandths(n: u64) -> String {
    let (whole, part) = (n / 1000, n % 1000);
    if part == 0 {
        format!("{whole}")
    } else {
        format!("{whole}.{part:03}")
    }
}

#[test]
fn denominators_equal_the_assigned_tasks_on_seeded_rows() {
    let mut seen_arms = 0;
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for round in 0..40 {
            let label = format!("seed {seed} round {round}");
            let count = 1 + rng.below(24) as usize;
            let arms: &[&str] = if rng.below(2) == 0 {
                &[INCUMBENT, CANDIDATE]
            } else {
                &[INCUMBENT, CANDIDATE, "direct_native", "another"]
            };
            let mut rows = Vec::new();
            for task in task_names(count) {
                for arm in arms {
                    rows.push(seeded_row(&mut rng, &task, arm));
                }
            }
            let s = set(rows, count);
            let payload = built(&s);
            assert_eq!(payload.arms.len(), arms.len(), "{label}");
            for arm in &payload.arms {
                seen_arms += 1;
                let mine: Vec<&Measurement> = s.rows.iter().filter(|r| r.arm == arm.arm).collect();
                let tally = |holds: &dyn Fn(&Measurement) -> bool| {
                    mine.iter().filter(|r| holds(r)).count() as u64
                };
                let pass = |r: &Measurement| r.verification_status == VerificationStatus::Pass;
                assert_eq!(arm.tasks_total, s.tasks.len() as u64, "{label}");
                assert_eq!(arm.tasks_total, mine.len() as u64, "{label}");
                assert_eq!(arm.verified_successes, tally(&pass), "{label}");
                assert_eq!(arm.accepted, tally(&|r| r.claim.accepted), "{label}");
                assert_eq!(
                    arm.wrong_accepted,
                    tally(&|r| r.claim.accepted && !pass(r)),
                    "{label}"
                );
                assert_eq!(arm.abstained, tally(&|r| !r.claim.accepted), "{label}");
                assert_eq!(arm.timed_out, tally(&|r| r.timed_out), "{label}");
                assert_eq!(
                    arm.cancel_requested,
                    tally(&|r| r.cancel_requested),
                    "{label}"
                );
                assert_eq!(
                    arm.cancel_acknowledged,
                    tally(&|r| r.cancel_acknowledged),
                    "{label}"
                );
                // Totals, against this file's own sums in thousandths.
                let wall: u64 = mine.iter().map(|r| r.wall_ms).sum();
                assert_eq!(
                    known_value(&arm.metrics[WALL_MS_TOTAL]),
                    (wall.to_string().as_str(), "ms", Some(arm.tasks_total)),
                    "{label}"
                );
                let device: Option<u64> = mine
                    .iter()
                    .map(|r| match &r.device_ms {
                        Metric::Known { value, .. } => Some(in_thousandths(value)),
                        Metric::Unknown { .. } => None,
                    })
                    .sum();
                match device {
                    Some(total) => {
                        let (value, unit, samples) = known_value(&arm.metrics[COST_METRIC]);
                        assert_eq!(
                            (in_thousandths(value), unit, samples),
                            (total, "ms", Some(arm.tasks_total)),
                            "{label}"
                        );
                        // The shortest spelling, whatever the rows used.
                        assert!(
                            !value.contains('.') || !value.ends_with('0'),
                            "{label}: {value}"
                        );
                    }
                    None => assert!(arm.metrics[COST_METRIC].is_unknown(), "{label}"),
                }
                let proposals: Option<u64> = mine.iter().map(|r| r.proposals_used).sum();
                match proposals {
                    Some(total) => assert_eq!(
                        known_value(&arm.metrics[PROPOSALS_USED_TOTAL]).0,
                        total.to_string(),
                        "{label}"
                    ),
                    None => assert!(arm.metrics[PROPOSALS_USED_TOTAL].is_unknown(), "{label}"),
                }
            }
            // The report is a function of the set, not of the row order.
            let mut shuffled = s.clone();
            rng.shuffle(&mut shuffled.rows);
            assert_eq!(
                built(&shuffled).canonical_bytes().unwrap(),
                payload.canonical_bytes().unwrap(),
                "{label}: row order changed the report"
            );
        }
    }
    assert!(
        seen_arms >= SEEDS.len() * 40 * 2,
        "arms compared {seen_arms}"
    );
}

/// A decimal string with at most three fraction digits, in thousandths.
fn in_thousandths(value: &str) -> u64 {
    let (whole, part) = value.split_once('.').unwrap_or((value, ""));
    assert!(part.len() <= 3, "{value}");
    let padded = format!("{part:0<3}");
    whole.parse::<u64>().unwrap() * 1000 + padded.parse::<u64>().unwrap()
}

#[test]
fn a_lost_repeated_or_unassigned_row_is_refused() {
    let good = winning();
    built(&good);

    let mut lost = good.clone();
    lost.rows
        .retain(|r| !(r.task == "t07" && r.arm == CANDIDATE));
    refused(
        &lost,
        "rows",
        r#"arm "candidate" has no row for task "t07""#,
    );

    let mut no_candidate = good.clone();
    no_candidate.rows.retain(|r| r.arm != CANDIDATE);
    refused(&no_candidate, "rows", r#"arm "candidate" has no row"#);

    let mut twice = good.clone();
    twice.rows.push(run("t03", INCUMBENT));
    refused(&twice, "rows[60]", "a second row");

    let mut stray = good.clone();
    stray.rows.push(run("t99", INCUMBENT));
    refused(&stray, "rows[60].task", "not an assigned task");

    // A third arm is held to the same denominator.
    let mut partial = without_arm(good.clone(), DIRECT_NATIVE);
    partial.rows.push(run("t00", DIRECT_NATIVE));
    refused(
        &partial,
        "rows",
        r#"arm "direct_native" has no row for task "t01""#,
    );

    let mut broken = good.clone();
    broken.rows[5].timed_out = true;
    refused(&broken, "rows[5]", "timed_out");

    let mut none = good.clone();
    none.tasks.clear();
    none.rows.clear();
    refused(&none, "tasks", "no task was assigned");

    let mut repeated = good.clone();
    repeated.tasks.push("t00".to_string());
    refused(&repeated, "tasks[20]", "assigned twice");

    let mut same = good.clone();
    same.candidate_arm = INCUMBENT.to_string();
    refused(&same, "candidate_arm", "is the incumbent arm");

    // A refusal leaves nothing behind: the valid set still builds.
    built(&good);
    assert_eq!(tasks_in(&good.rows), good.tasks);
}

// --------------------------------------------------- references, baselines

#[test]
fn the_canonical_references_are_required_i004_i008() {
    let s = winning();
    let ok = report(&s, &experiment(), &evidence()).unwrap();
    assert_eq!(ok.axon_experiment_ref, experiment());
    assert_eq!(ok.axon_evidence_ref, evidence());
    assert_eq!(ok.candidate_ref, s.candidate_ref);
    assert_eq!(ok.incumbent_ref, s.incumbent_ref);
    assert_eq!(ok.workload_ref, s.workload_ref);

    let upper = format!("cl22:{}", HEX.to_uppercase());
    for bad in ["", "fixture:evidence", "cl22:abc", upper.as_str()] {
        match report(&s, &experiment(), bad) {
            Err(ForgeError::Schema { path, .. } | ForgeError::Semantic { path, .. }) => {
                assert_eq!(path, "$.axon_evidence_ref", "{bad:?}")
            }
            other => panic!("{bad:?}: {other:?}"),
        }
    }
    let no_plan = format!("exp.repair-1@{HEX}");
    for bad in ["", "exp.repair-1", no_plan.as_str(), "fixture:experiment"] {
        match report(&s, bad, &evidence()) {
            Err(ForgeError::Schema { path, .. } | ForgeError::Semantic { path, .. }) => {
                assert_eq!(path, "$.axon_experiment_ref", "{bad:?}")
            }
            other => panic!("{bad:?}: {other:?}"),
        }
    }
    for field in ["candidate_ref", "incumbent_ref", "workload_ref"] {
        let mut empty = s.clone();
        match field {
            "candidate_ref" => empty.candidate_ref.clear(),
            "incumbent_ref" => empty.incumbent_ref.clear(),
            _ => empty.workload_ref.clear(),
        }
        match report(&empty, &experiment(), &evidence()) {
            Err(ForgeError::Schema { path, .. }) => assert_eq!(path, format!("$.{field}")),
            other => panic!("{field}: {other:?}"),
        }
    }
    // The next valid call succeeds.
    assert_eq!(report(&s, &experiment(), &evidence()).unwrap(), ok);
}

#[test]
fn the_direct_native_baseline_is_named_and_reported_when_not_measured() {
    let mut s = winning();
    s.baselines = vec!["no_forge".to_string()];
    refused(&s, "baselines", "I009");
    s.baselines.clear();
    refused(&s, "baselines", "direct_native");

    let s = winning();
    let payload = built(&s);
    assert!(limitation(&payload, BASELINE_NOT_MEASURED).is_empty());
    assert_eq!(payload.recommendation, Recommendation::Submit);

    let mut s = without_arm(winning(), DIRECT_NATIVE);
    s.baselines = vec!["direct_native".to_string(), "no_forge".to_string()];
    let payload = built(&s);
    assert_eq!(payload.baselines, s.baselines);
    assert_eq!(
        limitation(&payload, BASELINE_NOT_MEASURED),
        [
            "baseline_not_measured: direct_native",
            "baseline_not_measured: no_forge"
        ]
    );
    // A named baseline without an arm holds the advice: the candidate was
    // not compared with it.
    assert_eq!(payload.recommendation, Recommendation::Hold);
    for (baselines, measured) in [
        (vec![DIRECT_NATIVE], true),
        (vec![DIRECT_NATIVE, "no_forge"], false),
        (vec![DIRECT_NATIVE, INCUMBENT], true),
    ] {
        let mut s = winning();
        s.baselines = baselines.iter().map(|b| b.to_string()).collect();
        let expected = if measured {
            Recommendation::Submit
        } else {
            Recommendation::Hold
        };
        assert_eq!(advice(&s), expected, "{baselines:?}");
    }
    // It outranks STOP as well: unmeasured is unknown, not worse.
    let mut s = without_arm(winning(), DIRECT_NATIVE);
    *row_mut(&mut s, 0, CANDIDATE) = failed("t00", CANDIDATE);
    assert_eq!(advice(&s), Recommendation::Hold);

    // The candidate is never one of the baselines it is compared with.
    let mut s = winning();
    s.baselines.push(CANDIDATE.to_string());
    refused(&s, "candidate_arm", "is a named baseline");
}

#[test]
fn a_measured_direct_native_baseline_takes_part_in_the_advice() {
    // The direct native baseline verifies every task; the candidate is as
    // correct and dominates it and the incumbent: the advice the rules
    // allow is SUBMIT.
    let mut s = winning();
    for r in s.rows.iter_mut().filter(|r| r.arm == DIRECT_NATIVE) {
        r.verification_status = VerificationStatus::Pass;
        r.claim.accepted = true;
        r.claim.exit_code = Some(0);
    }
    let payload = built(&s);
    assert_eq!(arm_of(&payload, DIRECT_NATIVE).verified_successes, 20);
    assert_eq!(arm_of(&payload, DIRECT_NATIVE).tasks_total, 20);
    let view = ParetoView::of(&payload);
    assert!(view.dominates(CANDIDATE, INCUMBENT));
    assert!(view.dominates(CANDIDATE, DIRECT_NATIVE));
    assert!(limitation(&payload, BASELINE_NOT_MEASURED).is_empty());
    assert_eq!(payload.recommendation, Recommendation::Submit);

    // The native baseline dominates the candidate: no measured benefit over
    // it, so no submit.
    let mut cheap = s.clone();
    for r in cheap.rows.iter_mut().filter(|r| r.arm == DIRECT_NATIVE) {
        r.device_ms = ms("1");
        r.wall_ms = 50;
    }
    assert!(ParetoView::of(&built(&cheap)).dominates(DIRECT_NATIVE, CANDIDATE));
    assert_eq!(advice(&cheap), Recommendation::Hold);
    // A tie with it on all three axes is no benefit either.
    let mut tie = s.clone();
    for r in tie.rows.iter_mut().filter(|r| r.arm == DIRECT_NATIVE) {
        r.device_ms = ms("5");
        r.wall_ms = 80;
    }
    assert_eq!(advice(&tie), Recommendation::Hold);
    // A trade with it (a cheaper native that is slower) is a benefit.
    let mut trade = s.clone();
    for r in trade.rows.iter_mut().filter(|r| r.arm == DIRECT_NATIVE) {
        r.device_ms = ms("1");
        r.wall_ms = 300;
    }
    assert_eq!(advice(&trade), Recommendation::Submit);

    // Correctness is matched against the native baseline too: it verifies a
    // task the candidate fails, at equal counts.
    let mut other = s.clone();
    *row_mut(&mut other, 0, CANDIDATE) = failed("t00", CANDIDATE);
    *row_mut(&mut other, 0, INCUMBENT) = failed("t00", INCUMBENT);
    *row_mut(&mut other, 1, DIRECT_NATIVE) = native_abstains("t01");
    let payload = built(&other);
    assert_eq!(
        arm_of(&payload, CANDIDATE).verified_successes,
        arm_of(&payload, DIRECT_NATIVE).verified_successes
    );
    assert!(matches!(
        payload.break_even_requests,
        BreakEven::Requests(_)
    ));
    assert_eq!(payload.recommendation, Recommendation::Hold);
    // And on wrong acceptances: the candidate accepts one more wrong result
    // than the native baseline.
    let mut wrong = s.clone();
    for arm in [INCUMBENT, CANDIDATE, DIRECT_NATIVE] {
        *row_mut(&mut wrong, 2, arm) = failed("t02", arm);
    }
    row_mut(&mut wrong, 2, CANDIDATE).claim.accepted = true;
    row_mut(&mut wrong, 2, INCUMBENT).claim.accepted = true;
    assert_eq!(advice(&wrong), Recommendation::Hold);
    row_mut(&mut wrong, 2, DIRECT_NATIVE).claim.accepted = true;
    assert_eq!(advice(&wrong), Recommendation::Submit);
}

// ----------------------------------------------------------------- metrics

#[test]
fn every_lifecycle_cost_category_is_present_i020() {
    let mut s = winning();
    s.lifecycle_costs.failed_research = Metric::unknown("no research ledger was kept");
    let payload = built(&s);
    let value = payload.to_value();
    let costs = value["lifecycle_costs"].as_object().unwrap();
    assert_eq!(
        costs.keys().map(String::as_str).collect::<Vec<_>>(),
        [
            "compilation",
            "discovery",
            "evaluation",
            "failed_research",
            "maintenance"
        ]
    );
    assert_eq!(costs["discovery"]["value"], "900");
    assert_eq!(costs["compilation"]["value"], "0", "zero is a measurement");
    assert_eq!(costs["failed_research"]["value"], Value::Null);
    assert_eq!(
        costs["failed_research"]["unknown_reason"],
        "no research ledger was kept"
    );
    // The schema layer holds the same line: a report without one category
    // is not a report.
    for category in costs.keys() {
        let mut cut = value.clone();
        cut["lifecycle_costs"]
            .as_object_mut()
            .unwrap()
            .remove(category);
        let text = serde_json::to_string(&cut).unwrap();
        assert!(
            validate(ContractKind::PerformanceReportPayload, &text).is_err(),
            "{category}"
        );
    }
}

/// Every `value` under `metrics` and `lifecycle_costs` is a decimal string or
/// `null` beside a reason; no quantity is a JSON number.
fn assert_quantities_are_strings(value: &Value) {
    let mut metrics: Vec<&Value> = value["lifecycle_costs"]
        .as_object()
        .unwrap()
        .values()
        .collect();
    for arm in value["arms"].as_array().unwrap() {
        metrics.extend(arm["metrics"].as_object().unwrap().values());
    }
    assert!(metrics.len() >= 5 + 2 * REQUIRED_ARM_METRICS.len());
    for metric in metrics {
        match &metric["value"] {
            Value::String(text) => {
                assert!(is_decimal_string(text), "{metric}");
                assert!(metric["unit"].as_str().is_some_and(|u| !u.is_empty()));
            }
            Value::Null => {
                assert!(metric["unknown_reason"]
                    .as_str()
                    .is_some_and(|r| !r.is_empty()))
            }
            other => panic!("a quantity that is neither a string nor null: {other}"),
        }
    }
}

#[test]
fn an_unknown_metric_is_null_with_a_reason_and_quantities_are_decimal_strings_i021() {
    // Rows as a child-process harness writes them: nothing attributed.
    let mut s = winning();
    for r in &mut s.rows {
        r.tokens_generated = Metric::unknown("cortex repair reports no token count");
        r.tokens_forced = Metric::unknown("cortex repair reports no token count");
        r.device_ms = Metric::unknown("a child process has no device attribution");
        r.peak_memory_bytes = Metric::unknown("not sampled");
    }
    let payload = built(&s);
    assert_quantities_are_strings(&payload.to_value());
    for arm in &payload.arms {
        for key in REQUIRED_ARM_METRICS {
            assert!(arm.metrics.contains_key(key), "{key}");
        }
        assert_eq!(
            unknown_reason(&arm.metrics["tokens_generated"]),
            "20 of 20 runs did not report it: cortex repair reports no token count"
        );
        assert_eq!(
            unknown_reason(&arm.metrics["device_ms_total"]),
            "20 of 20 runs did not report it: a child process has no device attribution"
        );
        assert_eq!(
            unknown_reason(&arm.metrics["peak_memory_bytes"]),
            "20 of 20 runs did not report it: not sampled"
        );
        // What was measured is still reported.
        assert!(!arm.metrics["wall_ms_p50"].is_unknown());
        assert!(!arm.metrics[WALL_MS_TOTAL].is_unknown());
    }
    assert_eq!(payload.recommendation, Recommendation::Hold);

    // One unattributed run makes the total unknown: a partial sum is not the
    // total. The reason is the first such run's in task order, whatever the
    // row order.
    let mut s = winning();
    row_mut(&mut s, 9, CANDIDATE).device_ms = Metric::unknown("second");
    row_mut(&mut s, 4, CANDIDATE).device_ms = Metric::unknown("first");
    s.rows.reverse();
    let payload = built(&s);
    assert_eq!(
        unknown_reason(&arm_of(&payload, CANDIDATE).metrics[COST_METRIC]),
        "2 of 20 runs did not report it: first"
    );
    assert!(!arm_of(&payload, INCUMBENT).metrics[COST_METRIC].is_unknown());

    // Two units are not added.
    let mut s = winning();
    row_mut(&mut s, 3, INCUMBENT).device_ms = Metric::known("1", "s");
    let payload = built(&s);
    assert!(
        unknown_reason(&arm_of(&payload, INCUMBENT).metrics[COST_METRIC])
            .contains("different units: ms, s")
    );

    // A quantity too fine or too large to hold exactly is unknown, not
    // rounded.
    for odd in ["0.0000000000000000001", "123456789012345678901"] {
        let mut s = winning();
        row_mut(&mut s, 0, INCUMBENT).device_ms = ms(odd);
        let payload = built(&s);
        assert!(
            unknown_reason(&arm_of(&payload, INCUMBENT).metrics[COST_METRIC])
                .contains("outside the supported decimal range"),
            "{odd}"
        );
    }
}

#[test]
fn totals_are_exact_decimal_sums_and_peak_memory_is_a_maximum() {
    let mut s = set(both_pass(3, ("0", 7), ("0", 7)), 3);
    for (task, device, peak, generated) in [
        (0, "1.5", "4096", "0"),
        (1, "2.25", "65536", "0"),
        (2, "0.25", "512", "0"),
    ] {
        let r = row_mut(&mut s, task, CANDIDATE);
        r.device_ms = ms(device);
        r.peak_memory_bytes = Metric::known(peak, "bytes");
        r.tokens_generated = Metric::known(generated, "tokens");
        r.proposals_used = Some(task as u64 + 2);
    }
    let payload = built(&s);
    let candidate = arm_of(&payload, CANDIDATE);
    assert_eq!(
        known_value(&candidate.metrics["device_ms_total"]),
        ("4", "ms", Some(3))
    );
    assert_eq!(
        known_value(&candidate.metrics["peak_memory_bytes"]),
        ("65536", "bytes", Some(3))
    );
    // Zero is a measurement, not a default.
    assert_eq!(
        known_value(&candidate.metrics["tokens_generated"]),
        ("0", "tokens", Some(3))
    );
    assert_eq!(
        known_value(&candidate.metrics[PROPOSALS_USED_TOTAL]),
        ("9", "proposals", Some(3))
    );
    assert_eq!(
        known_value(&candidate.metrics[WALL_MS_TOTAL]),
        ("21", "ms", Some(3))
    );
    assert_eq!(
        known_value(&arm_of(&payload, INCUMBENT).metrics["device_ms_total"]),
        ("0", "ms", Some(3))
    );

    // Fractions that a float sum gets wrong.
    let mut s = set(both_pass(3, ("0.1", 7), ("0.2", 7)), 3);
    row_mut(&mut s, 2, INCUMBENT).device_ms = ms("0.10");
    let payload = built(&s);
    assert_eq!(
        known_value(&arm_of(&payload, INCUMBENT).metrics[COST_METRIC]).0,
        "0.3"
    );
    assert_eq!(
        known_value(&arm_of(&payload, CANDIDATE).metrics[COST_METRIC]).0,
        "0.6"
    );

    row_mut(&mut s, 1, INCUMBENT).proposals_used = None;
    let payload = built(&s);
    assert_eq!(
        unknown_reason(&arm_of(&payload, INCUMBENT).metrics[PROPOSALS_USED_TOTAL]),
        "1 of 3 runs reported no proposal count"
    );
}

/// The nearest-rank percentile, from its definition: the smallest sample
/// with at least `p` percent of the samples at or below it.
fn nearest_rank(samples: &[u64], p: u64) -> u64 {
    let mut candidates: Vec<u64> = samples
        .iter()
        .copied()
        .filter(|v| {
            let at_or_below = samples.iter().filter(|x| *x <= v).count() as u64;
            at_or_below * 100 >= p * samples.len() as u64
        })
        .collect();
    candidates.sort_unstable();
    candidates[0]
}

#[test]
fn wall_time_percentiles_are_nearest_rank_and_need_enough_samples() {
    let walls = |count: usize, wall: &dyn Fn(usize) -> u64| {
        let mut s = set(both_pass(count, ("1", 1), ("1", 1)), count);
        for task in 0..count {
            row_mut(&mut s, task, CANDIDATE).wall_ms = wall(task);
        }
        let payload = built(&s);
        arm_of(&payload, CANDIDATE).metrics.clone()
    };
    // One run has no median; two have.
    let one = walls(1, &|_| 40);
    assert_eq!(
        unknown_reason(&one["wall_ms_p50"]),
        "too few samples: 1 runs, p50 needs at least 2"
    );
    let two = walls(2, &|task| [90, 30][task]);
    assert_eq!(known_value(&two["wall_ms_p50"]), ("30", "ms", Some(2)));
    assert_eq!(
        unknown_reason(&two["wall_ms_p95"]),
        "too few samples: 2 runs, p95 needs at least 20"
    );
    // 19 runs: still no p95. 20 runs: the 19th of 20. 21 runs: the 20th.
    let descending = |count: usize| move |task: usize| (count - task) as u64 * 10;
    assert!(walls(19, &descending(19))["wall_ms_p95"].is_unknown());
    let twenty = walls(20, &descending(20));
    assert_eq!(known_value(&twenty["wall_ms_p95"]), ("190", "ms", Some(20)));
    assert_eq!(known_value(&twenty["wall_ms_p50"]), ("100", "ms", Some(20)));
    let more = walls(21, &descending(21));
    assert_eq!(known_value(&more["wall_ms_p95"]), ("200", "ms", Some(21)));
    assert_eq!(known_value(&more["wall_ms_p50"]), ("110", "ms", Some(21)));

    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for round in 0..12 {
            let count = 20 + rng.below(30) as usize;
            // Few distinct values, so ranks fall inside runs of equal ones.
            let samples: Vec<u64> = (0..count).map(|_| rng.below(12) * 5).collect();
            let got = walls(count, &|task| samples[task]);
            for (key, p) in [("wall_ms_p50", 50), ("wall_ms_p95", 95)] {
                assert_eq!(
                    known_value(&got[key]).0,
                    nearest_rank(&samples, p).to_string(),
                    "seed {seed} round {round} {key} {samples:?}"
                );
            }
        }
    }
}

// -------------------------------------------------------------- arithmetic

#[test]
fn decimals_are_exact_and_print_in_their_shortest_form() {
    for (text, shortest) in [
        ("0", "0"),
        ("-0", "0"),
        ("0.0", "0"),
        ("-0.50", "-0.5"),
        ("10.00", "10"),
        ("7", "7"),
        ("0.000000000000000001", "0.000000000000000001"),
        ("18446744073709551615", "18446744073709551615"),
        (
            "99999999999999999999.999999999999999999",
            "99999999999999999999.999999999999999999",
        ),
        ("1.2300000000000000000000000", "1.23"),
    ] {
        let value = Decimal::parse(text).unwrap_or_else(|| panic!("{text}"));
        assert_eq!(value.to_string(), shortest);
        assert!(is_decimal_string(&value.to_string()));
        assert_eq!(Decimal::parse(shortest), Some(value));
    }
    for bad in [
        "",
        "1.",
        ".5",
        "01",
        "+1",
        "1e3",
        " 1",
        "--1",
        "0.0000000000000000001",
        "100000000000000000000.5",
    ] {
        assert_eq!(Decimal::parse(bad), None, "{bad:?}");
    }
    let d = |text: &str| Decimal::parse(text).unwrap();
    assert!(d("9.5") < d("10"));
    assert!(d("-2") < d("-1.999"));
    assert_eq!(d("2.50"), d("2.5"));
    assert_eq!(d("0.1").checked_add(d("0.2")), Some(d("0.3")));
    assert_eq!(d("1").checked_sub(d("2.5")), Some(d("-1.5")));
    assert_eq!(Decimal::from(u64::MAX), d("18446744073709551615"));
    assert_eq!(Decimal::ZERO, d("-0.000"));
    // Half the largest quantity can be added to itself; the largest cannot,
    // and that is reported rather than wrapped.
    let top = d("99999999999999999999");
    let half = d("49999999999999999999.5");
    assert_eq!(half.checked_add(half), Some(top));
    assert_eq!(top.checked_sub(half), Some(half));
    assert_eq!(top.checked_add(top), None);
    assert_eq!(
        d("-99999999999999999999").checked_sub(top),
        None,
        "underflow is reported too"
    );
    let mut grown = Some(top);
    for _ in 0..40 {
        grown = grown.and_then(|g| g.checked_add(g));
    }
    assert_eq!(grown, None, "overflow is reported, never wrapped");

    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for _ in 0..200 {
            let (a, b) = (rng.below(2_000_000), rng.below(2_000_000));
            let (x, y) = (d(&thousandths(a)), d(&thousandths(b)));
            assert_eq!(
                x.checked_add(y),
                Some(d(&thousandths(a + b))),
                "seed {seed}"
            );
            assert_eq!(x.cmp(&y), a.cmp(&b), "seed {seed}: {a} {b}");
            if a >= b {
                assert_eq!(
                    x.checked_sub(y),
                    Some(d(&thousandths(a - b))),
                    "seed {seed}"
                );
            }
        }
    }
}

#[test]
fn break_even_is_the_ceiling_of_cost_over_the_per_request_saving() {
    // D + M = 10, incumbent 20 and candidate 14 over 2 requests: s = 3, and
    // 10 / 3 leaves a remainder.
    assert_eq!(
        break_even(&ms("10"), &ms("0"), &ms("20"), &ms("14"), 2),
        Ok(4)
    );
    // No remainder: 9 / 3.
    assert_eq!(
        break_even(&ms("7"), &ms("2"), &ms("20"), &ms("14"), 2),
        Ok(3)
    );
    // One unit over: 9.001 / 3.
    assert_eq!(
        break_even(&ms("7"), &ms("2.001"), &ms("20"), &ms("14"), 2),
        Ok(4)
    );
    // A saving below one: 1 / 0.25.
    assert_eq!(
        break_even(&ms("1"), &ms("0"), &ms("0.75"), &ms("0.5"), 1),
        Ok(4)
    );
    // s = 1/3, which no decimal holds: (1 * 3) / 1 exactly.
    assert_eq!(break_even(&ms("1"), &ms("0"), &ms("2"), &ms("1"), 3), Ok(3));
    assert_eq!(
        break_even(&ms("1.01"), &ms("0"), &ms("2"), &ms("1"), 3),
        Ok(4)
    );
    // Spelling does not matter.
    assert_eq!(
        break_even(&ms("10.00"), &ms("0.0"), &ms("20.000"), &ms("14.0"), 2),
        Ok(4)
    );
    // Nothing to recover: the first request already pays.
    assert_eq!(break_even(&ms("0"), &ms("0"), &ms("2"), &ms("1"), 1), Ok(1));
    // A saving larger than the cost.
    assert_eq!(
        break_even(&ms("0.001"), &ms("0"), &ms("5000"), &ms("0"), 1),
        Ok(1)
    );

    assert_eq!(
        break_even(&ms("10"), &ms("0"), &ms("14"), &ms("14.000"), 2),
        Err(NoBreakEven::ZeroSaving)
    );
    assert_eq!(
        break_even(&ms("10"), &ms("0"), &ms("14"), &ms("14.001"), 2),
        Err(NoBreakEven::NegativeSaving)
    );
    assert_eq!(
        break_even(&ms("0"), &ms("0"), &ms("1"), &ms("2"), 1),
        Err(NoBreakEven::NegativeSaving),
        "a free candidate that costs more has no break-even either"
    );
    assert_eq!(
        break_even(&ms("10"), &ms("0"), &ms("20"), &ms("14"), 0),
        Err(NoBreakEven::NoRequests)
    );
    assert_eq!(
        break_even(&ms("-1"), &ms("0"), &ms("20"), &ms("14"), 2),
        Err(NoBreakEven::NegativeCost("discovery"))
    );
    assert_eq!(
        break_even(&ms("1"), &ms("-0.5"), &ms("20"), &ms("14"), 2),
        Err(NoBreakEven::NegativeCost("maintenance"))
    );
    let unknown = Metric::unknown("no ledger");
    for (slot, quantity) in [
        "discovery",
        "maintenance",
        "incumbent cost",
        "candidate cost",
    ]
    .into_iter()
    .enumerate()
    {
        let mut q = [ms("10"), ms("0"), ms("20"), ms("14")];
        q[slot] = unknown.clone();
        assert_eq!(
            break_even(&q[0], &q[1], &q[2], &q[3], 2),
            Err(NoBreakEven::Unknown {
                quantity,
                reason: "no ledger".to_string()
            })
        );
        let mut q = [ms("10"), ms("0"), ms("20"), ms("14")];
        q[slot] = Metric::known("10", "tokens");
        assert!(matches!(
            break_even(&q[0], &q[1], &q[2], &q[3], 2),
            Err(NoBreakEven::UnitMismatch { .. })
        ));
        let mut q = [ms("10"), ms("0"), ms("20"), ms("14")];
        q[slot] = ms("0.0000000000000000001");
        assert_eq!(
            break_even(&q[0], &q[1], &q[2], &q[3], 2),
            Err(NoBreakEven::OutOfRange)
        );
    }
    // A count that does not fit is refused, not truncated.
    assert_eq!(
        break_even(
            &ms("99999999999999999999"),
            &ms("0"),
            &ms("0.000000000000000001"),
            &ms("0"),
            1
        ),
        Err(NoBreakEven::OutOfRange)
    );
    assert_eq!(
        break_even(
            &ms("99999999999999999999"),
            &ms("0"),
            &ms("2"),
            &ms("1"),
            u64::MAX
        ),
        Err(NoBreakEven::OutOfRange)
    );
    // Each reason prints as a sentence fragment a limitation can carry.
    assert_eq!(
        NoBreakEven::ZeroSaving.to_string(),
        "the measured saving is zero"
    );
    assert_eq!(
        NoBreakEven::NegativeSaving.to_string(),
        "the measured saving is negative"
    );
}

#[test]
fn break_even_agrees_with_integer_arithmetic_on_seeded_quantities() {
    let (mut counts, mut zero, mut negative, mut remainders) = (0, 0, 0, 0);
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for round in 0..500 {
            // Everything in thousandths.
            let discovery = rng.below(50_000);
            let maintenance = rng.below(5_000);
            let incumbent = rng.below(40);
            let candidate = rng.below(40);
            let requests = 1 + rng.below(30);
            let got = break_even(
                &ms(&thousandths(discovery)),
                &ms(&thousandths(maintenance)),
                &ms(&thousandths(incumbent)),
                &ms(&thousandths(candidate)),
                requests,
            );
            let label = format!(
                "seed {seed} round {round}: D {discovery} M {maintenance} incumbent \
                 {incumbent} candidate {candidate} requests {requests}"
            );
            if incumbent == candidate {
                zero += 1;
                assert_eq!(got, Err(NoBreakEven::ZeroSaving), "{label}");
            } else if incumbent < candidate {
                negative += 1;
                assert_eq!(got, Err(NoBreakEven::NegativeSaving), "{label}");
            } else {
                let cost = u128::from(discovery + maintenance) * u128::from(requests);
                let saving = u128::from(incumbent - candidate);
                let (quotient, remainder) = (cost / saving, cost % saving);
                let expected = (quotient + u128::from(remainder != 0)).max(1);
                remainders += usize::from(remainder != 0);
                counts += 1;
                assert_eq!(got.map(u128::from), Ok(expected), "{label}");
                // The least N with N * s >= D + M.
                assert!(expected * saving >= cost, "{label}");
                assert!(expected == 1 || (expected - 1) * saving < cost, "{label}");
            }
        }
    }
    assert!(counts >= 1500, "counts {counts}");
    assert!(remainders >= 1000, "remainders {remainders}");
    assert!(zero >= 50, "zero {zero}");
    assert!(negative >= 1500, "negative {negative}");
}

#[test]
fn the_report_carries_a_break_even_or_null_with_a_reason() {
    // Saving (200 - 100) / 20 = 5 a request against discovery(900) + compilation(0) + evaluation(40) + maintenance(100) = 1040.
    let payload = built(&winning());
    assert_eq!(payload.break_even_requests, BreakEven::Requests(208));
    assert!(limitation(&payload, BREAK_EVEN).is_empty());
    assert_eq!(payload.to_value()["break_even_requests"], 208);

    // A remainder: 1040 / (100 / 20 - 0.3 / 20) = 208.625..., so 209.
    let mut s = winning();
    row_mut(&mut s, 0, CANDIDATE).device_ms = ms("5.3");
    assert_eq!(built(&s).break_even_requests, BreakEven::Requests(209));

    let null_with = |s: &MeasurementSet, reason: &str| {
        let payload = built(s);
        assert_eq!(payload.break_even_requests, BreakEven::Null);
        // Present and null, never left out.
        assert_eq!(
            payload.to_value().get("break_even_requests"),
            Some(&Value::Null)
        );
        assert_eq!(
            limitation(&payload, BREAK_EVEN),
            [format!("{BREAK_EVEN} {reason}")]
        );
        assert_ne!(payload.recommendation, Recommendation::Submit);
        payload
    };
    // Zero saving.
    null_with(
        &set(both_pass(20, ("10", 100), ("10", 80)), 20),
        "the measured saving is zero",
    );
    // Negative saving.
    null_with(
        &set(both_pass(20, ("10", 100), ("10.5", 80)), 20),
        "the measured saving is negative",
    );
    // A positive saving at unmatched correctness is not a break-even.
    let mut s = winning();
    *row_mut(&mut s, 3, CANDIDATE) = failed("t03", CANDIDATE);
    *row_mut(&mut s, 4, INCUMBENT) = failed("t04", INCUMBENT);
    row_mut(&mut s, 3, CANDIDATE).device_ms = ms("5");
    null_with(&s, "correctness is not matched");
    // Unknown and mismatched costs.
    let mut s = winning();
    s.lifecycle_costs.discovery = Metric::unknown("not recorded");
    null_with(&s, "discovery is unknown: not recorded");
    let mut s = winning();
    s.lifecycle_costs.maintenance = Metric::known("3", "usd");
    let payload = null_with(
        &s,
        "the quantities are in different units: ms, ms, ms, usd, ms, ms",
    );
    assert_eq!(payload.recommendation, Recommendation::Hold);
    let mut s = winning();
    row_mut(&mut s, 0, INCUMBENT).device_ms = Metric::unknown("lost");
    null_with(
        &s,
        "incumbent cost is unknown: 1 of 20 runs did not report it: lost",
    );
}

// ------------------------------------------------------------------ Pareto

fn point(name: &str, successes: u64, cost: &str, latency: &str) -> PerformanceArm {
    let mut metrics = BTreeMap::new();
    for key in REQUIRED_ARM_METRICS {
        metrics.insert(key.to_string(), Metric::known("0", "unit"));
    }
    metrics.insert(COST_METRIC.to_string(), ms(cost));
    metrics.insert(LATENCY_METRIC.to_string(), ms(latency));
    PerformanceArm {
        arm: name.to_string(),
        tasks_total: 10,
        verified_successes: successes,
        accepted: successes,
        wrong_accepted: 0,
        abstained: 10 - successes,
        timed_out: 0,
        cancel_requested: 0,
        cancel_acknowledged: 0,
        metrics,
    }
}

fn report_of(arms: Vec<PerformanceArm>) -> PerformanceReportPayload {
    let mut payload = built(&winning());
    payload.arms = arms;
    payload
}

#[test]
fn pareto_dominance_including_ties() {
    let view = |arms: Vec<PerformanceArm>| ParetoView::of(&report_of(arms));

    // Equal on all three: neither dominates, both are in the set.
    let tie = view(vec![
        point("a", 7, "10", "100"),
        point("b", 7, "10.0", "100.00"),
    ]);
    assert!(!tie.dominates("a", "b") && !tie.dominates("b", "a"));
    assert_eq!(tie.frontier, ["a", "b"]);

    // Equal on two axes and worse on the third, each axis in turn.
    for (worse, axis) in [
        (point("b", 6, "10", "100"), "successes"),
        (point("b", 7, "10.001", "100"), "cost"),
        (point("b", 7, "10", "100.5"), "latency"),
    ] {
        let v = view(vec![point("a", 7, "10", "100"), worse]);
        assert!(v.dominates("a", "b"), "{axis}");
        assert!(!v.dominates("b", "a"), "{axis}");
        assert_eq!(v.frontier, ["a"], "{axis}");
    }

    // A trade: neither dominates.
    let trade = view(vec![point("a", 7, "10", "100"), point("b", 8, "12", "100")]);
    assert!(!trade.dominates("a", "b") && !trade.dominates("b", "a"));
    assert_eq!(trade.frontier, ["a", "b"]);

    // Decimal order, not text order: 9.5 is less than 10.
    let v = view(vec![
        point("a", 7, "9.5", "100"),
        point("b", 7, "10", "100"),
    ]);
    assert!(v.dominates("a", "b"));

    // Three arms: c is dominated by b only; a and b trade.
    let v = view(vec![
        point("a", 9, "30", "100"),
        point("b", 7, "10", "100"),
        point("c", 7, "10", "150"),
    ]);
    assert_eq!(v.frontier, ["a", "b"]);
    assert!(v.dominates("b", "c") && !v.dominates("a", "c"));
    assert_eq!(v.tasks_total, Some(10));
    assert_eq!(v.cost_unit.as_deref(), Some("ms"));
    assert_eq!(v.latency_unit.as_deref(), Some("ms"));
    assert_eq!(v.point("a").unwrap().cost, Decimal::from(30));

    // An arm that cannot be compared is set aside with the reason; it
    // neither dominates nor is dominated.
    let mut unknown = point("u", 9, "1", "1");
    unknown
        .metrics
        .insert(COST_METRIC.to_string(), Metric::unknown("not attributed"));
    let mut other_unit = point("s", 9, "1", "1");
    other_unit
        .metrics
        .insert(LATENCY_METRIC.to_string(), Metric::known("1", "s"));
    let mut other_total = point("d", 9, "1", "1");
    other_total.tasks_total = 11;
    let mut absent = point("x", 9, "1", "1");
    absent.metrics.remove(LATENCY_METRIC);
    let v = view(vec![
        point("a", 7, "10", "100"),
        unknown,
        other_unit,
        other_total,
        absent,
        point("b", 7, "11", "100"),
    ]);
    assert_eq!(v.frontier, ["a"]);
    assert_eq!(
        v.unplaced,
        [
            (
                "u".to_string(),
                "device_ms_total is unknown: not attributed".to_string()
            ),
            ("s".to_string(), "wall_ms_p50 is in s, not ms".to_string()),
            (
                "d".to_string(),
                "tasks_total 11 is not the 10 of the arms it is compared with".to_string()
            ),
            ("x".to_string(), "wall_ms_p50 is absent".to_string()),
        ]
    );
    assert!(!v.dominates("u", "a") && !v.dominates("a", "u"));
    assert!(v.point("u").is_none());

    // Nothing placed: an empty view, not a guess.
    let mut lone = point("u", 1, "1", "1");
    lone.metrics
        .insert(COST_METRIC.to_string(), Metric::unknown("x"));
    let v = view(vec![lone.clone(), lone]);
    assert!(v.points.is_empty() && v.frontier.is_empty());
    assert_eq!((v.tasks_total, v.cost_unit.as_deref()), (None, None));
    assert_eq!(v.to_value()["cost_unit"], Value::Null);
}

#[test]
fn pareto_dominance_over_every_pair_and_seeded_sets() {
    // Every pair of points on a 3 x 3 x 3 grid, ties included.
    let grid: Vec<(u64, u64, u64)> = (0..27).map(|i| (i / 9, i / 3 % 3, i % 3)).collect();
    let as_arm = |name: &str, p: &(u64, u64, u64)| {
        point(name, p.0, &thousandths(p.1 * 500), &thousandths(p.2 * 1500))
    };
    let mut dominated_pairs = 0;
    for a in &grid {
        for b in &grid {
            let v = ParetoView::of(&report_of(vec![as_arm("a", a), as_arm("b", b)]));
            // More successes, less cost, less latency.
            let no_worse = a.0 >= b.0 && a.1 <= b.1 && a.2 <= b.2;
            let expected = no_worse && a != b;
            assert_eq!(v.dominates("a", "b"), expected, "{a:?} {b:?}");
            assert!(!v.dominates("a", "a"));
            assert!(!(v.dominates("a", "b") && v.dominates("b", "a")));
            let frontier: Vec<&str> = [("a", "b"), ("b", "a")]
                .into_iter()
                .filter(|(me, other)| !v.dominates(other, me))
                .map(|(me, _)| me)
                .collect();
            assert_eq!(v.frontier, frontier, "{a:?} {b:?}");
            dominated_pairs += usize::from(expected);
        }
    }
    // 27 points: the pairs (a, b) with a no worse on every axis and a != b.
    assert_eq!(dominated_pairs, 6 * 6 * 6 - 27);

    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for round in 0..60 {
            let count = 2 + rng.below(6) as usize;
            let points: Vec<(u64, u64, u64)> = (0..count)
                .map(|_| (rng.below(4), rng.below(4), rng.below(4)))
                .collect();
            let names: Vec<String> = (0..count).map(|i| format!("arm{i}")).collect();
            let arms = points
                .iter()
                .zip(&names)
                .map(|(p, name)| as_arm(name, p))
                .collect();
            let v = ParetoView::of(&report_of(arms));
            let label = format!("seed {seed} round {round} {points:?}");
            let beats = |a: &(u64, u64, u64), b: &(u64, u64, u64)| {
                a.0 >= b.0 && a.1 <= b.1 && a.2 <= b.2 && a != b
            };
            let expected: Vec<&String> = (0..count)
                .filter(|i| !points.iter().any(|other| beats(other, &points[*i])))
                .map(|i| &names[i])
                .collect();
            assert_eq!(v.frontier.iter().collect::<Vec<_>>(), expected, "{label}");
            assert!(!v.frontier.is_empty(), "{label}");
            // Every arm off the set is dominated by an arm on it.
            for name in &names {
                assert!(
                    v.frontier.contains(name) || v.frontier.iter().any(|f| v.dominates(f, name)),
                    "{label}: {name}"
                );
            }
        }
    }
}

#[test]
fn the_pareto_view_is_computed_from_a_report_and_never_written_into_it() {
    let mut s = winning();
    for task in task_names(20) {
        let mut native = run(&task, DIRECT_NATIVE);
        native.device_ms = ms("1");
        native.wall_ms = 300;
        *s.rows
            .iter_mut()
            .find(|r| r.task == task && r.arm == DIRECT_NATIVE)
            .unwrap() = native;
    }
    let payload = built(&s);
    let view = ParetoView::of(&payload);
    // The candidate beats the incumbent; the native baseline is cheapest
    // and slowest, so it stays.
    assert_eq!(view.frontier, [CANDIDATE, "direct_native"]);
    assert!(view.dominates(CANDIDATE, INCUMBENT));

    // The payload has exactly the schema's keys, and nothing of the view.
    let value = payload.to_value();
    assert_eq!(
        value
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        [
            "arms",
            "axon_evidence_ref",
            "axon_experiment_ref",
            "baselines",
            "break_even_requests",
            "candidate_ref",
            "incumbent_ref",
            "is_admission",
            "lifecycle_costs",
            "measurement_limitations",
            "recommendation",
            "workload_ref"
        ]
    );
    let text = String::from_utf8(payload.canonical_bytes().unwrap()).unwrap();
    for word in ["pareto", "frontier", "dominat", "unplaced"] {
        assert!(!text.to_lowercase().contains(word), "{word}");
    }
    // The same view from the document alone.
    let parsed = PerformanceReportPayload::parse(&text).unwrap();
    assert_eq!(ParetoView::of(&parsed), view);
    // And it has a JSON form of its own, for a caller that prints it.
    let printed = view.to_value();
    assert_eq!(
        printed["frontier"],
        serde_json::json!([CANDIDATE, "direct_native"])
    );
    assert_eq!(printed["cost_metric"], COST_METRIC);
    assert_eq!(printed["latency_metric"], LATENCY_METRIC);
    assert_eq!(printed["points"][2]["cost"], "20");
    assert_eq!(printed["points"][2]["latency"], "300");
    assert_eq!(printed["tasks_total"], 20);
    assert_eq!(serde_json::to_value(&view).unwrap(), printed);
}

// --------------------------------------------------------- recommendation

fn advice(s: &MeasurementSet) -> Recommendation {
    let payload = built(s);
    // Advice only, in every case.
    assert_eq!(payload.to_value()["is_admission"], false);
    payload.recommendation
}

#[test]
fn submit_needs_matched_correctness_and_a_measured_positive_saving() {
    let payload = built(&winning());
    assert_eq!(payload.recommendation, Recommendation::Submit);
    assert_eq!(payload.to_value()["recommendation"], "SUBMIT");
    assert_eq!(payload.to_value()["is_admission"], false);
    assert!(matches!(
        payload.break_even_requests,
        BreakEven::Requests(_)
    ));

    // More verified successes at a lower cost is still a submit.
    let mut s = winning();
    *row_mut(&mut s, 2, INCUMBENT) = failed("t02", INCUMBENT);
    assert_eq!(advice(&s), Recommendation::Submit);

    // A cheaper candidate that is slower is not dominated: the saving is
    // measured and correctness is matched.
    assert_eq!(
        advice(&set(both_pass(20, ("10", 100), ("5", 400)), 20)),
        Recommendation::Submit
    );
}

#[test]
fn hold_on_a_mock_generator() {
    for arm in [INCUMBENT, CANDIDATE] {
        let mut s = winning();
        row_mut(&mut s, 11, arm)
            .limitations
            .push("mock_generator: literal".to_string());
        let payload = built(&s);
        assert_eq!(payload.recommendation, Recommendation::Hold, "{arm}");
        assert_eq!(
            limitation(&payload, "mock_generator:"),
            ["mock_generator: literal"]
        );
    }
    // A third arm counts as well: any arm.
    let mut s = winning();
    for r in s.rows.iter_mut().filter(|r| r.arm == DIRECT_NATIVE) {
        r.limitations = vec!["mock_generator: sh".to_string()];
    }
    assert_eq!(advice(&s), Recommendation::Hold);

    // It outranks STOP: a stub's numbers do not condemn a candidate either.
    let mut s = winning();
    for r in &mut s.rows {
        r.limitations = vec![
            "mock_generator: literal".to_string(),
            "cortex-repair numbers kept as strings".to_string(),
        ];
    }
    for task in 0..10 {
        *row_mut(&mut s, task, CANDIDATE) = failed(&task_names(task + 1)[task], CANDIDATE);
    }
    let payload = built(&s);
    assert_eq!(payload.recommendation, Recommendation::Hold);
    // Carried once each, in ascending order, before the report's own lines.
    assert_eq!(
        payload.measurement_limitations,
        [
            "cortex-repair numbers kept as strings",
            "mock_generator: literal",
            "break_even: correctness is not matched",
        ]
    );
    // An unmeasured baseline is named before the break-even line.
    let payload = built(&without_arm(s, DIRECT_NATIVE));
    assert_eq!(
        payload.measurement_limitations,
        [
            "cortex-repair numbers kept as strings",
            "mock_generator: literal",
            "baseline_not_measured: direct_native",
            "break_even: correctness is not matched",
        ]
    );
    // Another limitation is not a mock.
    let mut s = winning();
    row_mut(&mut s, 0, CANDIDATE)
        .limitations
        .push("cold cache not measured".to_string());
    assert_eq!(advice(&s), Recommendation::Submit);
}

#[test]
fn hold_on_every_spelling_of_a_mock_limitation() {
    for text in [
        "mock_executor: /bin/sh with leading arguments stands in for cortex",
        " mock_generator: literal",
        "mock_generator literal",
        "\tMock_Generator: literal",
        "MOCK: stub rows",
        "mock",
    ] {
        for arm in [INCUMBENT, CANDIDATE, DIRECT_NATIVE] {
            let mut s = winning();
            row_mut(&mut s, 3, arm).limitations.push(text.to_string());
            let payload = built(&s);
            assert_eq!(
                payload.recommendation,
                Recommendation::Hold,
                "{text:?} in arm {arm}"
            );
            // Carried as the row wrote it.
            assert!(payload.measurement_limitations.iter().any(|l| l == text));
        }
    }
    // The word elsewhere in a limitation is not the marker.
    for text in ["no mock was used", "smock_generator: x", ""] {
        let mut s = winning();
        row_mut(&mut s, 3, CANDIDATE)
            .limitations
            .push(text.to_string());
        assert_eq!(advice(&s), Recommendation::Submit, "{text:?}");
    }
}

#[test]
fn the_harness_markers_are_read_by_the_one_rule() {
    let generator = mock_limitation(MockPart::Generator, "literal");
    let executor = mock_limitation(MockPart::Executor, "/bin/sh stands in for cortex");
    assert_eq!(generator, "mock_generator: literal");
    assert_eq!(executor, "mock_executor: /bin/sh stands in for cortex");
    for marker in [&generator, &executor] {
        assert!(is_mock_limitation(marker), "{marker:?}");
        // And through the report: either marker alone holds it.
        let mut s = winning();
        row_mut(&mut s, 0, INCUMBENT)
            .limitations
            .push(marker.clone());
        assert_eq!(advice(&s), Recommendation::Hold, "{marker:?}");
    }
    for text in [" mock", "\t\n MOCKED", "Mock_generator literal", "mock"] {
        assert!(is_mock_limitation(text), "{text:?}");
    }
    for text in [
        "",
        "moc",
        "a mock",
        "smock",
        "no mock_generator: x",
        "mo ck",
    ] {
        assert!(!is_mock_limitation(text), "{text:?}");
    }
}

#[test]
fn a_negative_quantity_is_refused_wherever_it_is_written() {
    type Put = fn(&mut Measurement, Metric);
    let per_row: [(&str, &str, Put); 4] = [
        ("tokens_generated", "tokens", |r, m| r.tokens_generated = m),
        ("tokens_forced", "tokens", |r, m| r.tokens_forced = m),
        ("device_ms", "ms", |r, m| r.device_ms = m),
        ("peak_memory_bytes", "bytes", |r, m| r.peak_memory_bytes = m),
    ];
    for (name, unit, put) in per_row {
        // Rows are pushed per task: the incumbent's, the candidate's, then
        // the direct native baseline's.
        for (arm, at) in [(INCUMBENT, 6), (CANDIDATE, 7)] {
            for value in ["-5", "-0.001"] {
                let mut s = winning();
                put(row_mut(&mut s, 2, arm), Metric::known(value, unit));
                refused(&s, &format!("rows[{at}].{name}"), "negative");
            }
            // Zero written with a sign is zero.
            let mut s = winning();
            put(row_mut(&mut s, 2, arm), Metric::known("-0.0", unit));
            built(&s);
        }
    }

    type Cost = fn(&mut LifecycleCosts) -> &mut Metric;
    let categories: [(&str, Cost); 5] = [
        ("discovery", |c| &mut c.discovery),
        ("compilation", |c| &mut c.compilation),
        ("evaluation", |c| &mut c.evaluation),
        ("failed_research", |c| &mut c.failed_research),
        ("maintenance", |c| &mut c.maintenance),
    ];
    for (name, cost) in categories {
        let mut s = winning();
        *cost(&mut s.lifecycle_costs) = ms("-100");
        refused(&s, &format!("lifecycle_costs.{name}"), "negative");
        let mut s = winning();
        *cost(&mut s.lifecycle_costs) = ms("-0");
        built(&s);
    }
    // A sample count does not change the rule.
    let mut s = winning();
    s.lifecycle_costs.evaluation = Metric::Known {
        value: "-1".to_string(),
        unit: "ms".to_string(),
        sample_count: Some(3),
    };
    refused(&s, "lifecycle_costs.evaluation", "negative");
}

#[test]
fn hold_on_an_unknown_required_metric() {
    type Unset = fn(&mut Measurement);
    let per_run: [(&str, Unset); 4] = [
        ("device_ms_total", |r| r.device_ms = Metric::unknown("x")),
        ("peak_memory_bytes", |r| {
            r.peak_memory_bytes = Metric::unknown("x")
        }),
        ("tokens_generated", |r| {
            r.tokens_generated = Metric::unknown("x")
        }),
        ("tokens_forced", |r| r.tokens_forced = Metric::unknown("x")),
    ];
    for arm in [INCUMBENT, CANDIDATE] {
        for (key, unset) in per_run {
            let mut s = winning();
            unset(row_mut(&mut s, 6, arm));
            let payload = built(&s);
            assert!(arm_of(&payload, arm).metrics[key].is_unknown(), "{key}");
            assert_eq!(payload.recommendation, Recommendation::Hold, "{arm} {key}");
        }
    }
    // Too few runs for a p95: the same rows, one task fewer.
    let nineteen = set(both_pass(19, ("10", 100), ("5", 80)), 19);
    let payload = built(&nineteen);
    assert!(arm_of(&payload, CANDIDATE).metrics["wall_ms_p95"].is_unknown());
    assert!(matches!(
        payload.break_even_requests,
        BreakEven::Requests(_)
    ));
    assert_eq!(payload.recommendation, Recommendation::Hold);

    // Each lifecycle category.
    type Category = fn(&mut LifecycleCosts) -> &mut Metric;
    let categories: [Category; 5] = [
        |c| &mut c.discovery,
        |c| &mut c.compilation,
        |c| &mut c.evaluation,
        |c| &mut c.failed_research,
        |c| &mut c.maintenance,
    ];
    for category in categories {
        let mut s = winning();
        *category(&mut s.lifecycle_costs) = Metric::unknown("not recorded");
        assert_eq!(advice(&s), Recommendation::Hold);
    }
    // An unknown metric that is not a required one does not hold a report.
    let mut s = winning();
    row_mut(&mut s, 0, CANDIDATE).proposals_used = None;
    let payload = built(&s);
    assert!(arm_of(&payload, CANDIDATE).metrics[PROPOSALS_USED_TOTAL].is_unknown());
    assert_eq!(payload.recommendation, Recommendation::Submit);

    // It outranks STOP: with the cost unknown the candidate cannot be
    // called worse.
    let mut s = winning();
    *row_mut(&mut s, 0, CANDIDATE) = failed("t00", CANDIDATE);
    assert_eq!(advice(&s), Recommendation::Stop);
    row_mut(&mut s, 1, INCUMBENT).tokens_forced = Metric::unknown("x");
    assert_eq!(advice(&s), Recommendation::Hold);
}

#[test]
fn hold_when_correctness_is_not_matched_or_no_saving_is_measured() {
    // As many verified successes, on other tasks: the candidate lost t03.
    let mut s = winning();
    *row_mut(&mut s, 3, CANDIDATE) = failed("t03", CANDIDATE);
    *row_mut(&mut s, 4, INCUMBENT) = failed("t04", INCUMBENT);
    let payload = built(&s);
    assert_eq!(
        arm_of(&payload, CANDIDATE).verified_successes,
        arm_of(&payload, INCUMBENT).verified_successes
    );
    assert_eq!(payload.recommendation, Recommendation::Hold);

    // The same successes and one more wrong acceptance.
    let mut s = winning();
    for arm in [INCUMBENT, CANDIDATE] {
        *row_mut(&mut s, 8, arm) = failed("t08", arm);
    }
    assert_eq!(advice(&s), Recommendation::Submit);
    row_mut(&mut s, 8, CANDIDATE).claim.accepted = true;
    let payload = built(&s);
    assert_eq!(arm_of(&payload, CANDIDATE).wrong_accepted, 1);
    assert_eq!(arm_of(&payload, INCUMBENT).wrong_accepted, 0);
    assert_eq!(payload.recommendation, Recommendation::Hold);
    // Matched again when the incumbent and the direct native baseline are as
    // wrong.
    row_mut(&mut s, 8, INCUMBENT).claim.accepted = true;
    assert_eq!(advice(&s), Recommendation::Hold);
    row_mut(&mut s, 8, DIRECT_NATIVE).claim.accepted = true;
    assert_eq!(advice(&s), Recommendation::Submit);

    // A tie on all three axes: not dominated, and nothing saved.
    assert_eq!(
        advice(&set(both_pass(20, ("10", 100), ("10", 100)), 20)),
        Recommendation::Hold
    );
    // Faster at the same cost: not dominated, zero saving.
    assert_eq!(
        advice(&set(both_pass(20, ("10", 100), ("10", 80)), 20)),
        Recommendation::Hold
    );
    // Dearer and faster: a trade, negative saving.
    assert_eq!(
        advice(&set(both_pass(20, ("10", 100), ("12", 80)), 20)),
        Recommendation::Hold
    );
    // Dearer with more verified successes: a trade as well.
    let mut s = set(both_pass(20, ("10", 100), ("12", 100)), 20);
    *row_mut(&mut s, 0, INCUMBENT) = failed("t00", INCUMBENT);
    row_mut(&mut s, 0, INCUMBENT).wall_ms = 100;
    assert_eq!(advice(&s), Recommendation::Hold);
}

#[test]
fn stop_on_fewer_verified_successes_or_when_dominated() {
    // One success fewer, however cheap and fast.
    let mut s = set(both_pass(20, ("10", 100), ("1", 10)), 20);
    *row_mut(&mut s, 5, CANDIDATE) = failed("t05", CANDIDATE);
    row_mut(&mut s, 5, CANDIDATE).device_ms = ms("1");
    let payload = built(&s);
    assert_eq!(payload.recommendation, Recommendation::Stop);
    assert_eq!(payload.to_value()["recommendation"], "STOP");
    assert_eq!(payload.to_value()["is_admission"], false);
    assert!(!ParetoView::of(&payload).dominates(INCUMBENT, CANDIDATE));

    // Dominated: equal successes and latency, dearer.
    let dearer = set(both_pass(20, ("10", 100), ("10.5", 100)), 20);
    let payload = built(&dearer);
    assert!(ParetoView::of(&payload).dominates(INCUMBENT, CANDIDATE));
    assert_eq!(payload.recommendation, Recommendation::Stop);
    // Dominated: equal successes and cost, slower.
    assert_eq!(
        advice(&set(both_pass(20, ("10", 100), ("10", 101)), 20)),
        Recommendation::Stop
    );
    // Dominated on both.
    assert_eq!(
        advice(&set(both_pass(20, ("10", 100), ("11", 130)), 20)),
        Recommendation::Stop
    );
}

/// `s` with the device time of every row unknown, as on a real run: the
/// runtime attributes none.
fn device_unknown(mut s: MeasurementSet) -> MeasurementSet {
    for r in &mut s.rows {
        r.device_ms = Metric::unknown("the runtime does not attribute device time");
    }
    s
}

/// [`winning`] with the device time unknown and one more verified success
/// than the incumbent: the incumbent fails t02.
fn success_gain_without_cost() -> MeasurementSet {
    let mut s = winning();
    *row_mut(&mut s, 2, INCUMBENT) = failed("t02", INCUMBENT);
    device_unknown(s)
}

#[test]
fn an_unknown_cost_is_not_claimed_and_does_not_hold() {
    // More verified successes than the incumbent, matched correctness, and a
    // benefit over the direct native baseline: SUBMIT with no cost claim.
    let s = success_gain_without_cost();
    let payload = built(&s);
    assert_eq!(arm_of(&payload, CANDIDATE).verified_successes, 20);
    assert_eq!(arm_of(&payload, INCUMBENT).verified_successes, 19);
    assert_eq!(payload.recommendation, Recommendation::Submit);
    assert_eq!(payload.break_even_requests, BreakEven::Null);
    assert_eq!(
        limitation(&payload, BREAK_EVEN),
        [
            "break_even: incumbent cost is unknown: 20 of 20 runs did not report it: the \
          runtime does not attribute device time"
        ]
    );
    assert_eq!(
        limitation(&payload, COST_NOT_CLAIMED),
        [
            "cost_not_claimed: device_ms_total of incumbent is unknown: 20 of 20 runs did not \
          report it: the runtime does not attribute device time"
        ]
    );
    assert!(limitation(&payload, BASELINE_NOT_BEATEN).is_empty());
    assert!(ParetoView::of(&payload).points.is_empty());

    // The candidate's cost alone unknown, or a lifecycle cost the break-even
    // reads: no cost claim either.
    let mut s = winning();
    *row_mut(&mut s, 2, INCUMBENT) = failed("t02", INCUMBENT);
    row_mut(&mut s, 7, CANDIDATE).device_ms = Metric::unknown("lost");
    let payload = built(&s);
    assert_eq!(
        limitation(&payload, COST_NOT_CLAIMED),
        [
            "cost_not_claimed: device_ms_total of candidate is unknown: 1 of 20 runs did not \
          report it: lost"
        ]
    );
    assert_eq!(payload.recommendation, Recommendation::Submit);
    type Category = fn(&mut LifecycleCosts) -> &mut Metric;
    let read_by_break_even: [(&str, Category); 2] = [
        ("discovery", |c| &mut c.discovery),
        ("maintenance", |c| &mut c.maintenance),
    ];
    for (name, unset) in read_by_break_even {
        let mut s = winning();
        *row_mut(&mut s, 2, INCUMBENT) = failed("t02", INCUMBENT);
        *unset(&mut s.lifecycle_costs) = Metric::unknown("not recorded");
        let payload = built(&s);
        assert_eq!(
            limitation(&payload, COST_NOT_CLAIMED),
            [format!("cost_not_claimed: {name} is unknown: not recorded")]
        );
        assert_eq!(payload.recommendation, Recommendation::Submit, "{name}");
    }

    // A latency gain alone is not a claim the report can make without the
    // cost: HOLD, never SUBMIT.
    let s = device_unknown(set(both_pass(20, ("10", 100), ("5", 40)), 20));
    let payload = built(&s);
    assert_eq!(payload.recommendation, Recommendation::Hold);
    assert_eq!(limitation(&payload, COST_NOT_CLAIMED).len(), 1);
    assert!(limitation(&payload, BASELINE_NOT_BEATEN).is_empty());
    // So is a tie.
    let s = device_unknown(set(both_pass(20, ("10", 100), ("5", 100)), 20));
    assert_eq!(advice(&s), Recommendation::Hold);

    // Fewer verified successes: STOP, however fast.
    let mut s = device_unknown(set(both_pass(20, ("10", 100), ("5", 10)), 20));
    *row_mut(&mut s, 5, CANDIDATE) = failed("t05", CANDIDATE);
    row_mut(&mut s, 5, CANDIDATE).device_ms = Metric::unknown("x");
    assert_eq!(advice(&s), Recommendation::Stop);
    // Dominated on (verified successes, latency): as many successes, slower.
    let s = device_unknown(set(both_pass(20, ("10", 100), ("5", 101)), 20));
    assert_eq!(advice(&s), Recommendation::Stop);
    // A success gain that is slower is not dominated, and submits.
    let mut s = device_unknown(set(both_pass(20, ("10", 100), ("5", 300)), 20));
    *row_mut(&mut s, 2, INCUMBENT) = failed("t02", INCUMBENT);
    row_mut(&mut s, 2, INCUMBENT).device_ms = Metric::unknown("x");
    assert_eq!(advice(&s), Recommendation::Submit);

    // A success gain at unmatched correctness: the candidate loses t03 and
    // wins t04 and t05.
    let mut s = device_unknown(winning());
    for (task, arm) in [(3, CANDIDATE), (4, INCUMBENT), (5, INCUMBENT)] {
        let name = format!("t{task:02}");
        *row_mut(&mut s, task, arm) = failed(&name, arm);
        row_mut(&mut s, task, arm).device_ms = Metric::unknown("x");
    }
    let payload = built(&s);
    assert!(
        arm_of(&payload, CANDIDATE).verified_successes
            > arm_of(&payload, INCUMBENT).verified_successes
    );
    assert_eq!(
        limitation(&payload, BREAK_EVEN),
        ["break_even: correctness is not matched"]
    );
    assert_eq!(payload.recommendation, Recommendation::Hold);
}

#[test]
fn without_a_cost_claim_every_baseline_is_compared_on_successes_and_latency() {
    let pass_native = |s: &mut MeasurementSet, wall_ms: u64| {
        for r in s.rows.iter_mut().filter(|r| r.arm == DIRECT_NATIVE) {
            r.verification_status = VerificationStatus::Pass;
            r.claim.accepted = true;
            r.claim.exit_code = Some(0);
            r.wall_ms = wall_ms;
        }
    };
    // The native baseline verifies every task, as the candidate does, and is
    // faster: no benefit over it.
    let mut s = success_gain_without_cost();
    pass_native(&mut s, 50);
    let payload = built(&s);
    assert_eq!(
        limitation(&payload, BASELINE_NOT_BEATEN),
        [
            "baseline_not_beaten: direct_native: the candidate is better on neither verified \
          successes nor latency"
        ]
    );
    assert_eq!(payload.recommendation, Recommendation::Hold);
    // A tie with it is no benefit either.
    let mut s = success_gain_without_cost();
    pass_native(&mut s, 80);
    assert_eq!(advice(&s), Recommendation::Hold);
    // Slower than the candidate: a benefit on latency over the baseline.
    let mut s = success_gain_without_cost();
    pass_native(&mut s, 300);
    let payload = built(&s);
    assert!(limitation(&payload, BASELINE_NOT_BEATEN).is_empty());
    assert_eq!(payload.recommendation, Recommendation::Submit);
    // Correctness against the baseline is still matched task by task.
    let mut s = winning();
    *row_mut(&mut s, 2, INCUMBENT) = failed("t02", INCUMBENT);
    *row_mut(&mut s, 9, CANDIDATE) = failed("t09", CANDIDATE);
    *row_mut(&mut s, 9, INCUMBENT) = failed("t09", INCUMBENT);
    *row_mut(&mut s, 9, DIRECT_NATIVE) = run("t09", DIRECT_NATIVE);
    let s = device_unknown(s);
    let payload = built(&s);
    assert_eq!(
        limitation(&payload, BASELINE_NOT_BEATEN),
        ["baseline_not_beaten: direct_native: correctness is not matched"]
    );
    assert_eq!(payload.recommendation, Recommendation::Hold);
}

#[test]
fn without_a_cost_claim_other_unknowns_mocks_and_unmeasured_baselines_still_hold() {
    assert_eq!(advice(&success_gain_without_cost()), Recommendation::Submit);
    type Unset = fn(&mut Measurement);
    let per_run: [(&str, Unset); 3] = [
        ("peak_memory_bytes", |r| {
            r.peak_memory_bytes = Metric::unknown("x")
        }),
        ("tokens_generated", |r| {
            r.tokens_generated = Metric::unknown("x")
        }),
        ("tokens_forced", |r| r.tokens_forced = Metric::unknown("x")),
    ];
    for arm in [INCUMBENT, CANDIDATE, DIRECT_NATIVE] {
        for (key, unset) in per_run {
            let mut s = success_gain_without_cost();
            unset(row_mut(&mut s, 6, arm));
            assert_eq!(advice(&s), Recommendation::Hold, "{arm} {key}");
        }
    }
    // Too few runs for a p95.
    let mut s = success_gain_without_cost();
    s.tasks.pop();
    s.rows.retain(|r| r.task != "t19");
    let payload = built(&s);
    assert!(arm_of(&payload, CANDIDATE).metrics["wall_ms_p95"].is_unknown());
    assert_eq!(payload.recommendation, Recommendation::Hold);
    // A lifecycle cost the break-even does not read.
    type Category = fn(&mut LifecycleCosts) -> &mut Metric;
    let categories: [Category; 3] = [
        |c| &mut c.compilation,
        |c| &mut c.evaluation,
        |c| &mut c.failed_research,
    ];
    for category in categories {
        let mut s = success_gain_without_cost();
        *category(&mut s.lifecycle_costs) = Metric::unknown("not recorded");
        assert_eq!(advice(&s), Recommendation::Hold);
    }
    // A stub generator.
    let mut s = success_gain_without_cost();
    row_mut(&mut s, 0, CANDIDATE)
        .limitations
        .push("mock_generator: literal".to_string());
    assert_eq!(advice(&s), Recommendation::Hold);
    // A named baseline with no arm, even when the candidate is worse.
    let s = without_arm(success_gain_without_cost(), DIRECT_NATIVE);
    assert_eq!(advice(&s), Recommendation::Hold);
    let mut s = without_arm(device_unknown(winning()), DIRECT_NATIVE);
    *row_mut(&mut s, 0, CANDIDATE) = failed("t00", CANDIDATE);
    assert_eq!(advice(&s), Recommendation::Hold);
}

#[test]
fn with_the_cost_known_no_cost_claim_line_is_written() {
    for s in [
        winning(),
        set(both_pass(20, ("10", 100), ("10", 80)), 20),
        set(both_pass(20, ("10", 100), ("10.5", 100)), 20),
    ] {
        let payload = built(&s);
        assert!(limitation(&payload, COST_NOT_CLAIMED).is_empty());
    }
}

#[test]
fn every_reachable_advice_is_one_of_three_on_seeded_rows() {
    let mut seen = BTreeMap::new();
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for round in 0..150 {
            let label = format!("seed {seed} round {round}");
            let mut s = set(Vec::new(), 20);
            let unknown_at = (rng.below(4) == 0).then(|| rng.below(40));
            let mock_at = (rng.below(5) == 0).then(|| rng.below(40));
            // Failure rate and candidate saving vary by round, so each of
            // the three recommendations is reached often.
            let fail_one_in = [0, 12, 40][rng.below(3) as usize];
            let (base, spread) = (5 + rng.below(3), 1 + rng.below(2));
            let saving = rng.below(3);
            // The direct native baseline: failing every task (always beaten),
            // passing every task at about the incumbent's cost and latency,
            // or passing every task cheaper and faster than either arm.
            let native = rng.below(3);
            for (t, task) in task_names(20).iter().enumerate() {
                for (a, arm) in [INCUMBENT, CANDIDATE].into_iter().enumerate() {
                    let at = (t * 2 + a) as u64;
                    let mut r = if fail_one_in != 0 && rng.below(fail_one_in) == 0 {
                        failed(task, arm)
                    } else {
                        run(task, arm)
                    };
                    let cheaper = if a == 1 { saving } else { 0 };
                    r.device_ms = ms(&(base - cheaper + rng.below(spread)).to_string());
                    r.wall_ms = 50 + rng.below(3) * 10;
                    if unknown_at == Some(at) {
                        r.tokens_generated = Metric::unknown("x");
                    }
                    if mock_at == Some(at) {
                        r.limitations.push("mock_generator: literal".to_string());
                    }
                    s.rows.push(r);
                }
                s.rows.push(match native {
                    0 => native_abstains(task),
                    1 => {
                        let mut r = run(task, DIRECT_NATIVE);
                        r.device_ms = ms(&(base + rng.below(2)).to_string());
                        r.wall_ms = 50 + rng.below(3) * 10;
                        r
                    }
                    _ => {
                        let mut r = run(task, DIRECT_NATIVE);
                        r.device_ms = ms("1");
                        r.wall_ms = 40;
                        r
                    }
                });
            }
            let payload = built(&s);
            let (incumbent, candidate, native) =
                (&payload.arms[0], &payload.arms[1], &payload.arms[2]);
            assert_eq!(native.arm, DIRECT_NATIVE);
            let pass = |arm: &str, task: &str| {
                s.rows.iter().any(|r| {
                    r.arm == arm
                        && r.task == task
                        && r.verification_status == VerificationStatus::Pass
                })
            };
            // The rules, restated over the report and the rows.
            let expected = if mock_at.is_some() || unknown_at.is_some() {
                Recommendation::Hold
            } else {
                let cost =
                    |arm: &PerformanceArm| in_thousandths(known_value(&arm.metrics[COST_METRIC]).0);
                let latency = |arm: &PerformanceArm| {
                    in_thousandths(known_value(&arm.metrics[LATENCY_METRIC]).0)
                };
                let dominated = incumbent.verified_successes >= candidate.verified_successes
                    && cost(incumbent) <= cost(candidate)
                    && latency(incumbent) <= latency(candidate)
                    && (
                        incumbent.verified_successes,
                        cost(incumbent),
                        latency(incumbent),
                    ) != (
                        candidate.verified_successes,
                        cost(candidate),
                        latency(candidate),
                    );
                let matched_with = |baseline: &PerformanceArm| {
                    candidate.wrong_accepted <= baseline.wrong_accepted
                        && s.tasks
                            .iter()
                            .all(|t| !pass(&baseline.arm, t) || pass(CANDIDATE, t))
                };
                let beats_native = matched_with(native)
                    && (candidate.verified_successes > native.verified_successes
                        || cost(candidate) < cost(native)
                        || latency(candidate) < latency(native));
                if candidate.verified_successes < incumbent.verified_successes || dominated {
                    Recommendation::Stop
                } else if matched_with(incumbent)
                    && cost(candidate) < cost(incumbent)
                    && beats_native
                {
                    Recommendation::Submit
                } else {
                    Recommendation::Hold
                }
            };
            assert_eq!(payload.recommendation, expected, "{label}");
            // A submit always carries its break-even and beats every baseline.
            assert_eq!(
                payload.recommendation == Recommendation::Submit,
                matches!(payload.break_even_requests, BreakEven::Requests(_))
                    && mock_at.is_none()
                    && unknown_at.is_none()
                    && limitation(&payload, BASELINE_NOT_BEATEN).is_empty(),
                "{label}"
            );
            *seen
                .entry(payload.recommendation.as_str())
                .or_insert(0usize) += 1;
        }
    }
    println!("{seen:?}");
    for name in ["SUBMIT", "HOLD", "STOP"] {
        assert!(
            seen.get(name).copied().unwrap_or(0) >= 50,
            "{name}: {seen:?}"
        );
    }
    assert_eq!(seen.len(), 3);
}

// ------------------------------------- latency not claimed, incomplete runs

/// What `bench run --jobs 4` writes into its run record.
const JOBS_4: &str = "latency_not_claimed: concurrent jobs 4";

/// `s` as measured by four concurrent jobs: the run record does not claim
/// the latency.
fn concurrent(mut s: MeasurementSet) -> MeasurementSet {
    s.limitations.push(JOBS_4.to_string());
    s
}

/// Every row of `arm` verifies and is accepted, at `wall_ms` and `device`.
fn all_pass(s: &mut MeasurementSet, arm: &str, wall_ms: u64, device: &str) {
    for r in s.rows.iter_mut().filter(|r| r.arm == arm) {
        r.verification_status = VerificationStatus::Pass;
        r.claim.accepted = true;
        r.claim.exit_code = Some(0);
        r.wall_ms = wall_ms;
        r.device_ms = ms(device);
    }
}

#[test]
fn the_run_records_latency_limitation_is_carried_once() {
    let payload = built(&concurrent(winning()));
    assert_eq!(limitation(&payload, LATENCY_NOT_CLAIMED), [JOBS_4]);
    assert!(limitation(&payload, COST_NOT_CLAIMED).is_empty());
    assert_eq!(payload.recommendation, Recommendation::Submit);
    // On the rows too, and in both places: one line.
    let mut s = concurrent(winning());
    for r in &mut s.rows {
        r.limitations.push(JOBS_4.to_string());
    }
    let payload = built(&s);
    assert_eq!(limitation(&payload, LATENCY_NOT_CLAIMED), [JOBS_4]);
    assert_eq!(payload.recommendation, Recommendation::Submit);
    // A record of one job claims it, and says nothing.
    assert!(limitation(&built(&winning()), LATENCY_NOT_CLAIMED).is_empty());
}

#[test]
fn with_the_latency_not_claimed_successes_and_the_cost_decide() {
    // Equal successes and cost, slower: dominated with the latency, and not
    // without it, where the zero saving holds.
    let slower = set(both_pass(20, ("10", 100), ("10", 101)), 20);
    assert_eq!(advice(&slower), Recommendation::Stop);
    let payload = built(&concurrent(slower));
    assert!(ParetoView::of(&payload).dominates(INCUMBENT, CANDIDATE));
    assert_eq!(payload.recommendation, Recommendation::Hold);
    // Dearer at equal successes is still dominated on the cost.
    let dearer = set(both_pass(20, ("10", 100), ("10.5", 50)), 20);
    assert_eq!(advice(&concurrent(dearer)), Recommendation::Stop);
    // Fewer verified successes: STOP, however cheap.
    let mut s = concurrent(winning());
    *row_mut(&mut s, 5, CANDIDATE) = failed("t05", CANDIDATE);
    row_mut(&mut s, 5, CANDIDATE).device_ms = ms("1");
    assert_eq!(advice(&s), Recommendation::Stop);

    // Too few runs for a p95: an unknown wall time holds only a report that
    // claims the latency.
    let mut few = winning();
    few.tasks.pop();
    few.rows.retain(|r| r.task != "t19");
    let payload = built(&few);
    assert!(arm_of(&payload, CANDIDATE).metrics["wall_ms_p95"].is_unknown());
    assert_eq!(payload.recommendation, Recommendation::Hold);
    assert_eq!(advice(&concurrent(few)), Recommendation::Submit);
    // Any other unknown still holds.
    let mut s = concurrent(winning());
    row_mut(&mut s, 3, CANDIDATE).tokens_generated = Metric::unknown("x");
    assert_eq!(advice(&s), Recommendation::Hold);

    // A baseline as correct and cheaper, beaten on latency alone: beaten
    // with the latency, not beaten without it.
    let mut s = winning();
    all_pass(&mut s, DIRECT_NATIVE, 500, "1");
    assert!(limitation(&built(&s), BASELINE_NOT_BEATEN).is_empty());
    assert_eq!(advice(&s), Recommendation::Submit);
    let payload = built(&concurrent(s));
    assert_eq!(
        limitation(&payload, BASELINE_NOT_BEATEN),
        [
            "baseline_not_beaten: direct_native: the candidate is better on neither verified \
          successes nor cost"
        ]
    );
    assert_eq!(payload.recommendation, Recommendation::Hold);
}

#[test]
fn with_neither_cost_nor_latency_claimed_verified_successes_alone_decide() {
    // More verified successes at matched correctness: SUBMIT.
    let payload = built(&concurrent(success_gain_without_cost()));
    assert_eq!(limitation(&payload, COST_NOT_CLAIMED).len(), 1);
    assert_eq!(limitation(&payload, LATENCY_NOT_CLAIMED), [JOBS_4]);
    assert_eq!(payload.recommendation, Recommendation::Submit);
    // As many successes, slower: STOP with the latency, HOLD without it.
    let slower = device_unknown(set(both_pass(20, ("10", 100), ("5", 101)), 20));
    assert_eq!(advice(&slower), Recommendation::Stop);
    assert_eq!(advice(&concurrent(slower)), Recommendation::Hold);
    // Fewer verified successes: STOP.
    let mut s = concurrent(device_unknown(winning()));
    *row_mut(&mut s, 5, CANDIDATE) = failed("t05", CANDIDATE);
    row_mut(&mut s, 5, CANDIDATE).device_ms = Metric::unknown("x");
    assert_eq!(advice(&s), Recommendation::Stop);
    // A wall time too short for a p95 holds nothing.
    let mut few = success_gain_without_cost();
    few.tasks.pop();
    few.rows.retain(|r| r.task != "t19");
    assert_eq!(advice(&few), Recommendation::Hold);
    assert_eq!(advice(&concurrent(few)), Recommendation::Submit);

    // A baseline as correct and slower is beaten on latency with it, and not
    // beaten without it: the candidate has no more verified successes.
    let mut s = success_gain_without_cost();
    all_pass(&mut s, DIRECT_NATIVE, 300, "1");
    for r in s.rows.iter_mut().filter(|r| r.arm == DIRECT_NATIVE) {
        r.device_ms = Metric::unknown("x");
    }
    assert_eq!(advice(&s), Recommendation::Submit);
    let payload = built(&concurrent(s));
    assert_eq!(
        limitation(&payload, BASELINE_NOT_BEATEN),
        ["baseline_not_beaten: direct_native: the candidate does not have more verified successes"]
    );
    assert_eq!(payload.recommendation, Recommendation::Hold);
}

#[test]
fn an_incomplete_run_is_refused() {
    let mut s = winning();
    s.limitations
        .push("incomplete: 1 of 60 rows missing".to_string());
    refused(&s, "limitations", "complete run only");
    // Among others, in any place.
    let mut s = concurrent(winning());
    s.limitations
        .insert(0, "incomplete: 3 of 60 rows missing".to_string());
    refused(&s, "limitations", "incomplete: 3 of 60 rows missing");
    // The record of an incomplete run, as `bench assemble` writes it, is
    // refused before its comparison is read.
    let run = serde_json::json!({
        "tasks": ["t00"],
        "rows": [],
        "limitations": ["incomplete: 2 of 2 rows missing"],
        "missing": [
            {"task": "t00", "arm": INCUMBENT},
            {"task": "t00", "arm": CANDIDATE},
        ],
    });
    match MeasurementSet::from_values(&run, &serde_json::json!({})) {
        Err(ForgeError::Schema { path, message, .. }) => {
            assert_eq!(path, "$.missing");
            assert!(
                message.contains("2 (task, arm) pair(s) have no row"),
                "{message}"
            );
        }
        other => panic!("expected a refusal at $.missing, got {other:?}"),
    }
}

#[test]
fn a_salvage_arm_is_compared_as_a_second_candidate() {
    const SALVAGE: &str = "salvage";
    // The candidate costs what the incumbent does; the salvage arm, run
    // beside them, is cheaper and faster.
    let mut s = set(both_pass(20, ("10", 100), ("10", 100)), 20);
    let salvage: Vec<Measurement> = s
        .rows
        .iter()
        .filter(|r| r.arm == CANDIDATE)
        .map(|r| {
            let mut r = r.clone();
            r.arm = SALVAGE.to_string();
            r.device_ms = ms("5");
            r.wall_ms = 80;
            r
        })
        .collect();
    s.rows.extend(salvage);

    // One record, two reports: the candidate's, with the salvage arm beside
    // it, and the salvage arm's, with the candidate beside it.
    let payload = built(&s);
    let arms: Vec<&str> = payload.arms.iter().map(|a| a.arm.as_str()).collect();
    assert_eq!(arms, [INCUMBENT, CANDIDATE, DIRECT_NATIVE, SALVAGE]);
    assert_eq!(payload.recommendation, Recommendation::Hold);
    s.candidate_arm = SALVAGE.to_string();
    let payload = built(&s);
    let arms: Vec<&str> = payload.arms.iter().map(|a| a.arm.as_str()).collect();
    assert_eq!(arms, [INCUMBENT, SALVAGE, CANDIDATE, DIRECT_NATIVE]);
    assert_eq!(payload.recommendation, Recommendation::Submit);
    assert_eq!(advice(&without_arm(s, CANDIDATE)), Recommendation::Submit);
}

// ------------------------------------------- throughput and model-call rates

/// Every row of `arm` with a `model_usage` block of `calls` calls, of which
/// `truncated` were cut at the reply cap and `salvage` were follow-ups.
fn metered(s: &mut MeasurementSet, arm: &str, calls: u64, truncated: u64, salvage: u64) {
    for r in s.rows.iter_mut().filter(|r| r.arm == arm) {
        r.model_usage = Some(ModelUsage {
            calls,
            truncated_calls: truncated,
            salvage_calls: salvage,
            ..ModelUsage::default()
        });
    }
}

#[test]
fn throughput_and_model_call_rates_describe_each_arm_and_decide_nothing() {
    // Two tasks: the incumbent takes 30 s a task, the candidate a minute.
    let plain = set(both_pass(2, ("10", 30_000), ("10", 60_000)), 2);
    let mut s = plain.clone();
    metered(&mut s, INCUMBENT, 3, 1, 0);
    metered(&mut s, CANDIDATE, 2, 1, 1);
    let payload = built(&s);
    let value = |arm: &str, key: &str| -> (String, String, Option<u64>) {
        let (v, u, n) = known_value(&arm_of(&payload, arm).metrics[key]);
        (v.to_string(), u.to_string(), n)
    };
    let known = |v: &str, u: &str| (v.to_string(), u.to_string(), Some(2));
    assert_eq!(value(INCUMBENT, TASKS_PER_MIN), known("2", "tasks/min"));
    assert_eq!(
        value(INCUMBENT, VERIFIED_PER_MIN),
        known("2", "verified/min")
    );
    assert_eq!(value(CANDIDATE, TASKS_PER_MIN), known("1", "tasks/min"));
    // The direct native baseline: two runs of 150 ms, none verified.
    assert_eq!(
        value(DIRECT_NATIVE, TASKS_PER_MIN),
        known("400", "tasks/min")
    );
    assert_eq!(
        value(DIRECT_NATIVE, VERIFIED_PER_MIN),
        known("0", "verified/min")
    );

    assert_eq!(value(INCUMBENT, MODEL_CALLS_TOTAL), known("6", "calls"));
    assert_eq!(value(INCUMBENT, TRUNCATED_CALLS_TOTAL), known("2", "calls"));
    assert_eq!(value(INCUMBENT, SALVAGE_CALLS_TOTAL), known("0", "calls"));
    // Rounded down to 10^-18, never up.
    assert_eq!(
        value(INCUMBENT, TRUNCATION_RATE),
        known("0.333333333333333333", "truncated/call")
    );
    assert_eq!(value(INCUMBENT, SALVAGE_RATE), known("0", "salvage/call"));
    assert_eq!(
        value(CANDIDATE, TRUNCATION_RATE),
        known("0.5", "truncated/call")
    );
    assert_eq!(value(CANDIDATE, SALVAGE_RATE), known("0.5", "salvage/call"));
    // An arm with a row lacking the block has no call count, and no rate.
    let native = &arm_of(&payload, DIRECT_NATIVE).metrics;
    for key in [MODEL_CALLS_TOTAL, TRUNCATION_RATE, SALVAGE_RATE] {
        assert_eq!(
            native[key],
            Metric::unknown("2 of 2 runs carry no model_usage block"),
            "{key}"
        );
    }
    // No call at all: the rate has no denominator.
    let mut idle = s.clone();
    metered(&mut idle, CANDIDATE, 0, 0, 0);
    assert_eq!(
        arm_of(&built(&idle), CANDIDATE).metrics[TRUNCATION_RATE],
        Metric::unknown("no model call was made")
    );

    // Descriptive only: the advice and everything it rests on are those of
    // the same rows without the blocks.
    let without = built(&plain);
    assert_eq!(payload.recommendation, without.recommendation);
    assert_eq!(payload.break_even_requests, without.break_even_requests);
    assert_eq!(
        payload.measurement_limitations,
        without.measurement_limitations
    );

    // Overlapping runs share their minutes: no throughput is claimed, the
    // call counts and rates stay.
    let payload = built(&concurrent(s));
    let candidate = &arm_of(&payload, CANDIDATE).metrics;
    for key in [TASKS_PER_MIN, VERIFIED_PER_MIN] {
        assert_eq!(
            candidate[key],
            Metric::unknown(format!("not claimed: {JOBS_4}")),
            "{key}"
        );
    }
    assert_eq!(
        known_value(&candidate[TRUNCATION_RATE]),
        ("0.5", "truncated/call", Some(2))
    );
}

#[test]
fn pareto_view_accounts_for_wrong_accepted_and_p95_tail_latency() {
    // For n = 20, nearest-rank p95 is index 18 (19th sorted value).
    // Candidate beats incumbent on p50 (70 vs 100) and cost (5 vs 10), but has
    // worse p95 tail latency (500 vs 100) -> candidate must NOT dominate incumbent.
    let mut s = winning();
    for i in 0..18 {
        row_mut(&mut s, i, CANDIDATE).wall_ms = 70;
    }
    row_mut(&mut s, 18, CANDIDATE).wall_ms = 500;
    row_mut(&mut s, 19, CANDIDATE).wall_ms = 500;
    let payload = built(&s);
    let view = ParetoView::of(&payload);
    assert!(!view.dominates(CANDIDATE, INCUMBENT));
    assert!(!view.dominates(INCUMBENT, CANDIDATE));
    assert!(view.frontier.contains(&CANDIDATE.to_string()));
    assert!(view.frontier.contains(&INCUMBENT.to_string()));
}
