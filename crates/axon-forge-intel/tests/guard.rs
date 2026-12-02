//! FI-7: Guard. Every cell of the classification table (I026), a timeout is
//! never a pass, the hang test for a reproducer, and Guard changes nothing in
//! the directories it is given.

mod common;

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use axon_forge_intel::attach::evidence_payload;
use axon_forge_intel::contracts::{
    EvidenceClass, EvidenceKind, ExecutionStatus, VerificationStatus,
};
use axon_forge_intel::error::ForgeError;
use axon_forge_intel::guard::{
    check, classify, Classification, GuardReport, GuardRequirements, GuardStatus, NotRun,
    Reproducer, ReproducerScope, SideState, DEFAULT_REPEATS,
};
use axon_forge_intel::proc::{
    group_survivors, CancelToken, GroupRunner, ProcEnd, ProcOutcome, ProcRunner, ScriptedRunner,
};
use common::{SplitMix64, SEEDS};

const BASE: &str = "/guard-test/base";
const CANDIDATE: &str = "/guard-test/candidate";

/// The table of spec item FI-7, written out cell by cell: rows are the base
/// state, columns the candidate state, both in `SideState::ALL` order
/// (pass, fail, flaky, timeout, missing).
const TABLE: [[Classification; 5]; 5] = {
    use Classification::{
        DemonstratedRegression as Regression, FixedByCandidate as Fixed, Inconclusive as Inc,
        NoRegression as NoReg, PreExistingOrEnvironmental as PreExisting,
    };
    [
        [NoReg, Regression, Inc, Inc, Inc],
        [Fixed, PreExisting, Inc, Inc, Inc],
        [Inc, Inc, Inc, Inc, Inc],
        [Inc, Inc, Inc, Inc, Inc],
        [Inc, Inc, Inc, Inc, Inc],
    ]
};

fn expected(base: SideState, candidate: SideState) -> Classification {
    let at = |s: SideState| SideState::ALL.iter().position(|x| *x == s).unwrap();
    TABLE[at(base)][at(candidate)]
}

/// The run ends that make `k` runs add up to `state`. `None` when the state
/// is reached by not running at all (handled through the reproducer's scope).
fn ends_for(state: SideState, k: usize, rng: &mut SplitMix64) -> Vec<ProcEnd> {
    let pass = ProcEnd::Exited(0);
    let fail = |rng: &mut SplitMix64| match rng.below(3) {
        0 => ProcEnd::Exited(1),
        1 => ProcEnd::Exited(101),
        _ => ProcEnd::Signaled(11),
    };
    let any = |rng: &mut SplitMix64| {
        if rng.chance(2) {
            ProcEnd::Exited(0)
        } else {
            ProcEnd::Exited(1)
        }
    };
    match state {
        SideState::Pass => vec![pass; k],
        SideState::Fail => (0..k).map(|_| fail(rng)).collect(),
        SideState::Flaky => {
            assert!(k >= 2, "a flaky side needs two runs");
            let mut ends: Vec<ProcEnd> = (0..k).map(|_| any(rng)).collect();
            // At least one of each, at seeded positions.
            let p = rng.below(k as u64) as usize;
            let mut f = rng.below(k as u64 - 1) as usize;
            if f >= p {
                f += 1;
            }
            ends[p] = pass;
            ends[f] = fail(rng);
            ends
        }
        SideState::Timeout => {
            let mut ends: Vec<ProcEnd> = (0..k).map(|_| any(rng)).collect();
            ends[rng.below(k as u64) as usize] = ProcEnd::TimedOut;
            ends
        }
        SideState::Missing => {
            let mut ends: Vec<ProcEnd> = (0..k).map(|_| any(rng)).collect();
            ends[rng.below(k as u64) as usize] = if rng.chance(2) {
                ProcEnd::SpawnFailed("no such file".into())
            } else {
                ProcEnd::Cancelled
            };
            ends
        }
    }
}

/// A runner that answers the n-th run in each directory with the n-th end
/// scripted for that directory.
fn scripted(base: Vec<ProcEnd>, candidate: Vec<ProcEnd>) -> ScriptedRunner {
    let ends: HashMap<PathBuf, Vec<ProcEnd>> = [
        (PathBuf::from(BASE), base),
        (PathBuf::from(CANDIDATE), candidate),
    ]
    .into();
    let seen: Mutex<HashMap<PathBuf, usize>> = Mutex::new(HashMap::new());
    ScriptedRunner::new(move |request, _| {
        let dir = request.cwd.clone().expect("guard sets the directory");
        let mut seen = seen.lock().unwrap();
        let n = seen.entry(dir.clone()).or_insert(0);
        let end = ends[&dir]
            .get(*n)
            .unwrap_or_else(|| panic!("run {n} in {} was not scripted", dir.display()))
            .clone();
        *n += 1;
        ProcOutcome::ended(end).with_elapsed(Duration::from_millis(3))
    })
}

fn repro(id: &str) -> Reproducer {
    Reproducer::new(id, "/bin/reproducer", ["--case", id])
}

fn requirements(reproducers: Vec<Reproducer>, k: u32) -> GuardRequirements {
    let mut r = GuardRequirements::new(BASE, CANDIDATE, reproducers);
    r.repeats = k;
    r
}

fn guard(runner: &dyn ProcRunner, requirements: &GuardRequirements) -> GuardReport {
    check(runner, "snapshot:s1", "rev:base", "diff:d1", requirements).unwrap()
}

fn refused_field<T: std::fmt::Debug>(result: Result<T, ForgeError>) -> String {
    match result {
        Err(ForgeError::Refused { field, .. }) => field,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn the_default_is_three_runs_per_side() {
    assert_eq!(DEFAULT_REPEATS, 3);
    let reqs = GuardRequirements::new(BASE, CANDIDATE, vec![repro("r")]);
    assert_eq!(reqs.repeats, 3);
    let runner = scripted(vec![ProcEnd::Exited(0); 3], vec![ProcEnd::Exited(0); 3]);
    let report = guard(&runner, &reqs);
    assert_eq!(runner.requests().len(), 6);
    assert_eq!(report.results[0].base.runs.len(), 3);
    assert_eq!(report.results[0].candidate.runs.len(), 3);
}

#[test]
fn i026_classify_matches_the_table_in_every_cell() {
    let mut conclusive = 0;
    for base in SideState::ALL {
        for candidate in SideState::ALL {
            let got = classify(base, candidate);
            assert_eq!(
                got,
                expected(base, candidate),
                "base {} / candidate {}",
                base.as_str(),
                candidate.as_str()
            );
            if got != Classification::Inconclusive {
                conclusive += 1;
            }
        }
    }
    assert_eq!(
        conclusive, 4,
        "only the four stable pairings are conclusive"
    );
}

#[test]
fn i026_every_cell_is_reached_by_running_reproducers() {
    let mut cells = BTreeMap::new();
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for base in SideState::ALL {
            for candidate in SideState::ALL {
                let k = 2 + rng.below(4) as usize;
                let runner = scripted(
                    ends_for(base, k, &mut rng),
                    ends_for(candidate, k, &mut rng),
                );
                let report = guard(&runner, &requirements(vec![repro("r")], k as u32));
                let result = &report.results[0];
                let cell = format!(
                    "seed {seed}, k {k}: base {} / candidate {}",
                    base.as_str(),
                    candidate.as_str()
                );
                assert_eq!(result.base.state, base, "{cell}");
                assert_eq!(result.candidate.state, candidate, "{cell}");
                assert_eq!(result.classification, expected(base, candidate), "{cell}");
                *cells
                    .entry((base.as_str(), candidate.as_str()))
                    .or_insert(0) += 1;

                // The report's lists follow the classification.
                let regression = result.classification == Classification::DemonstratedRegression;
                let inconclusive = result.classification == Classification::Inconclusive;
                assert_eq!(
                    !report.demonstrated_regressions.is_empty(),
                    regression,
                    "{cell}"
                );
                assert_eq!(!report.suspected_risks.is_empty(), inconclusive, "{cell}");
                let status = if regression {
                    GuardStatus::RegressionDemonstrated
                } else if inconclusive {
                    GuardStatus::Inconclusive
                } else {
                    GuardStatus::NoRegressionReproduced
                };
                assert_eq!(report.status, status, "{cell}");
            }
        }
    }
    assert_eq!(cells.len(), 25, "every cell of the table was exercised");
}

#[test]
fn a_missing_side_is_also_reached_through_the_reproducer_scope() {
    for (scope, base, candidate) in [
        (
            ReproducerScope::CandidateOnly,
            SideState::Missing,
            SideState::Fail,
        ),
        (
            ReproducerScope::BaseOnly,
            SideState::Pass,
            SideState::Missing,
        ),
    ] {
        let mut r = repro("r");
        r.scope = scope;
        let runner = scripted(vec![ProcEnd::Exited(0); 3], vec![ProcEnd::Exited(1); 3]);
        let report = guard(&runner, &requirements(vec![r], 3));
        let result = &report.results[0];
        assert_eq!(
            (result.base.state, result.candidate.state),
            (base, candidate)
        );
        assert_eq!(result.classification, Classification::Inconclusive);
        assert_eq!(runner.requests().len(), 3, "the absent side is not run");
        let absent = if base == SideState::Missing {
            &result.base
        } else {
            &result.candidate
        };
        assert_eq!(absent.not_run, Some(NotRun::OutOfScope));
        assert!(absent.runs.is_empty());
    }
}

#[test]
fn a_timeout_is_never_a_pass() {
    // Whatever else the runs of a side did, one timeout makes the side
    // `timeout`, the reproducer inconclusive and the observation not a PASS.
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for _ in 0..40 {
            let k = 1 + rng.below(5) as usize;
            let on_base = rng.chance(2);
            let timed = ends_for(SideState::Timeout, k, &mut rng);
            let other = vec![ProcEnd::Exited(0); k];
            let (base, candidate) = if on_base {
                (timed.clone(), other)
            } else {
                (other, timed.clone())
            };
            let runner = scripted(base, candidate);
            let report = guard(&runner, &requirements(vec![repro("r")], k as u32));
            let result = &report.results[0];
            let side = if on_base {
                &result.base
            } else {
                &result.candidate
            };
            let why = format!("seed {seed}: k {k}, runs {timed:?}");
            assert_eq!(side.state, SideState::Timeout, "{why}");
            assert_ne!(side.state, SideState::Pass, "{why}");
            assert_eq!(result.classification, Classification::Inconclusive, "{why}");
            assert_ne!(report.status, GuardStatus::NoRegressionReproduced, "{why}");
            assert!(report.demonstrated_regressions.is_empty(), "{why}");
            assert_eq!(report.suspected_risks.len(), 1, "{why}");
            // The side stops at the timeout.
            assert_eq!(side.runs.last().unwrap().end, ProcEnd::TimedOut, "{why}");
            let observation = &report.observations("candidate:c1")[0];
            assert_eq!(
                observation.execution_status,
                ExecutionStatus::Timeout,
                "{why}"
            );
            assert_eq!(
                observation.verification_status,
                VerificationStatus::Inconclusive,
                "{why}"
            );
        }
    }
    // A side of timeouts only, against every state of the other side.
    for other in SideState::ALL {
        assert_eq!(
            classify(SideState::Timeout, other),
            Classification::Inconclusive
        );
        assert_eq!(
            classify(other, SideState::Timeout),
            Classification::Inconclusive
        );
    }
}

#[test]
fn a_suspected_risk_is_reported_apart_from_a_demonstrated_regression() {
    let reproducers = vec![
        repro("regresses"),
        repro("flaky"),
        repro("clean"),
        repro("old"),
    ];
    let ends: HashMap<&str, (Vec<ProcEnd>, Vec<ProcEnd>)> = [
        (
            "regresses",
            (vec![ProcEnd::Exited(0); 3], vec![ProcEnd::Exited(1); 3]),
        ),
        (
            "flaky",
            (
                vec![ProcEnd::Exited(0); 3],
                vec![ProcEnd::Exited(0), ProcEnd::Exited(1), ProcEnd::Exited(0)],
            ),
        ),
        (
            "clean",
            (vec![ProcEnd::Exited(0); 3], vec![ProcEnd::Exited(0); 3]),
        ),
        (
            "old",
            (vec![ProcEnd::Exited(2); 3], vec![ProcEnd::Exited(2); 3]),
        ),
    ]
    .into();
    let seen: Mutex<HashMap<(String, PathBuf), usize>> = Mutex::new(HashMap::new());
    let runner = ScriptedRunner::new(move |request, _| {
        let id = request.args[1].clone();
        let dir = request.cwd.clone().unwrap();
        let mut seen = seen.lock().unwrap();
        let n = seen.entry((id.clone(), dir.clone())).or_insert(0);
        let (base, candidate) = &ends[id.as_str()];
        let end = if dir == Path::new(BASE) {
            base[*n].clone()
        } else {
            candidate[*n].clone()
        };
        *n += 1;
        ProcOutcome::ended(end)
    });
    let mut reqs = requirements(reproducers, 3);
    reqs.requirement_ids = vec!["REQ-1".into()];
    reqs.reproducers[0].requirement_ids = vec!["REQ-1".into()];
    let report = guard(&runner, &reqs);

    assert_eq!(
        report.demonstrated_regressions,
        vec!["regresses".to_string()]
    );
    assert_eq!(report.suspected_risks.len(), 1);
    assert_eq!(report.suspected_risks[0].reproducer_id, "flaky");
    assert!(report.suspected_risks[0].reason.contains("candidate flaky"));
    assert_eq!(report.status, GuardStatus::RegressionDemonstrated);
    assert_eq!(
        report.result("old").unwrap().classification,
        Classification::PreExistingOrEnvironmental
    );
    assert_eq!(
        report.result("clean").unwrap().classification,
        Classification::NoRegression
    );
    assert!(report.result("absent").is_none());
    // What this build cannot confirm is said in the report.
    assert!(report.limits.iter().any(|l| l.contains("relevance")));

    // The JSON form keeps the two lists apart and carries the references.
    let value = report.to_value();
    assert_eq!(
        value["demonstrated_regressions"],
        serde_json::json!(["regresses"])
    );
    assert_eq!(value["suspected_risks"][0]["reproducer_id"], "flaky");
    assert_eq!(value["status"], "regression_demonstrated");
    assert_eq!(value["repo_snapshot_ref"], "snapshot:s1");
    assert_eq!(value["base_rev"], "rev:base");
    assert_eq!(value["diff_ref"], "diff:d1");
    assert_eq!(
        value["results"][0]["requirement_ids"],
        serde_json::json!(["REQ-1"])
    );
    assert_eq!(value["results"][1]["candidate"]["state"], "flaky");
    assert_eq!(value["results"][1]["candidate"]["runs"][1]["code"], 1);
    axon_canonical::canonical_bytes(&value).expect("the report is canonical-profile JSON");

    // Observations: kind guard_regression, at most E2, and a payload only
    // under a caller-supplied evidence reference.
    let observations = report.observations("candidate:c1");
    assert_eq!(observations.len(), 4);
    let statuses: Vec<_> = observations
        .iter()
        .map(|o| (o.execution_status, o.verification_status))
        .collect();
    assert_eq!(
        statuses,
        vec![
            (ExecutionStatus::Success, VerificationStatus::Fail),
            (ExecutionStatus::Success, VerificationStatus::Inconclusive),
            (ExecutionStatus::Success, VerificationStatus::Pass),
            (ExecutionStatus::Success, VerificationStatus::Inconclusive),
        ]
    );
    for observation in &observations {
        assert_eq!(observation.kind, EvidenceKind::GuardRegression);
        assert_eq!(observation.declared_class, EvidenceClass::E2);
        assert_eq!(observation.external_execution_ref, None);
        assert!(matches!(
            evidence_payload(observation, ""),
            Err(ForgeError::Refused { .. })
        ));
        let payload = evidence_payload(observation, &format!("cl22:{}", "5".repeat(64))).unwrap();
        assert_eq!(payload.kind, EvidenceKind::GuardRegression);
        assert_eq!(payload.evidence_class, EvidenceClass::E2);
    }
    // Relabelling Guard's own run as E3 without a receipt is refused.
    let mut relabelled = observations[0].clone();
    relabelled.declared_class = EvidenceClass::E3;
    assert!(evidence_payload(&relabelled, &format!("cl22:{}", "5".repeat(64))).is_err());
}

#[test]
fn observations_of_unrun_sides_are_not_run_and_never_pass() {
    for base in SideState::ALL {
        for candidate in SideState::ALL {
            let mut rng = SplitMix64::new(SEEDS[3]);
            let runner = scripted(
                ends_for(base, 3, &mut rng),
                ends_for(candidate, 3, &mut rng),
            );
            let report = guard(&runner, &requirements(vec![repro("r")], 3));
            let observation = &report.observations("candidate:c1")[0];
            let cell = format!("base {} / candidate {}", base.as_str(), candidate.as_str());
            let pass = observation.verification_status == VerificationStatus::Pass;
            assert_eq!(
                pass,
                base != SideState::Flaky
                    && base != SideState::Timeout
                    && base != SideState::Missing
                    && candidate == SideState::Pass,
                "{cell}"
            );
            if pass {
                assert_eq!(
                    observation.execution_status,
                    ExecutionStatus::Success,
                    "{cell}"
                );
            }
            if base == SideState::Missing || candidate == SideState::Missing {
                assert_eq!(
                    observation.verification_status,
                    VerificationStatus::NotRun,
                    "{cell}"
                );
                assert_ne!(
                    observation.execution_status,
                    ExecutionStatus::Success,
                    "{cell}"
                );
            }
            // Every observation is attachable: both contract layers accept it.
            evidence_payload(observation, &format!("sha256:{}", "0".repeat(64)))
                .unwrap_or_else(|e| panic!("{cell}: {e}"));
        }
    }
}

#[test]
fn guard_runs_only_the_reproducers_and_only_in_the_two_directories() {
    // "Guard never applies a patch": the only effects it requests are the
    // caller's own reproducer commands, in the caller's two directories.
    let mut r1 = repro("r1");
    r1.env_remove = vec!["SECRET".into()];
    r1.env_set = vec![("MODE".into(), "check".into())];
    let r2 = Reproducer::new("r2", "/bin/other", ["a", "b"]);
    let runner = ScriptedRunner::new(|_, _| ProcOutcome::ended(ProcEnd::Exited(0)));
    let mut reqs = requirements(vec![r1.clone(), r2.clone()], 2);
    reqs.run_deadline = Duration::from_secs(7);
    reqs.max_output_bytes = 4096;
    guard(&runner, &reqs);
    let requests = runner.requests();
    assert_eq!(requests.len(), 8, "2 reproducers x 2 sides x k=2");
    let mut per_dir: BTreeMap<(PathBuf, PathBuf), usize> = BTreeMap::new();
    for request in &requests {
        let reproducer = if request.program == r1.program {
            &r1
        } else {
            &r2
        };
        assert_eq!(request.program, reproducer.program);
        assert_eq!(request.args, reproducer.args);
        assert_eq!(request.env_remove, reproducer.env_remove);
        assert_eq!(request.env_set, reproducer.env_set);
        assert_eq!(request.stdin, None);
        assert_eq!(request.deadline, Duration::from_secs(7));
        assert_eq!(request.max_output_bytes, 4096);
        let cwd = request.cwd.clone().unwrap();
        assert!(cwd == Path::new(BASE) || cwd == Path::new(CANDIDATE));
        *per_dir.entry((request.program.clone(), cwd)).or_insert(0) += 1;
    }
    assert_eq!(per_dir.len(), 4);
    assert!(per_dir.values().all(|n| *n == 2));
}

#[test]
fn malformed_requests_are_refused_and_run_nothing() {
    let runner = ScriptedRunner::new(|_, _| ProcOutcome::ended(ProcEnd::Exited(0)));
    let good = requirements(vec![repro("r")], 3);
    let run = |snapshot: &str, base: &str, diff: &str, reqs: &GuardRequirements| {
        refused_field(check(&runner, snapshot, base, diff, reqs))
    };
    assert_eq!(run("", "rev", "diff", &good), "repo_snapshot_ref");
    assert_eq!(run("snap", "", "diff", &good), "base_rev");
    assert_eq!(run("snap", "rev", "", &good), "diff_ref");

    let mut zero = good.clone();
    zero.repeats = 0;
    assert_eq!(run("snap", "rev", "diff", &zero), "requirements.repeats");
    let none = requirements(vec![], 3);
    assert_eq!(
        run("snap", "rev", "diff", &none),
        "requirements.reproducers"
    );
    let twice = requirements(vec![repro("r"), repro("s"), repro("r")], 3);
    assert_eq!(
        run("snap", "rev", "diff", &twice),
        "requirements.reproducers[2].id"
    );
    let unnamed = requirements(vec![repro("")], 3);
    assert_eq!(
        run("snap", "rev", "diff", &unnamed),
        "requirements.reproducers[0].id"
    );
    let mut same = good.clone();
    same.candidate_dir = same.base_dir.clone();
    assert_eq!(
        run("snap", "rev", "diff", &same),
        "requirements.candidate_dir"
    );

    assert!(
        runner.requests().is_empty(),
        "a refused request runs nothing"
    );
    // The next valid call succeeds.
    assert_eq!(
        check(&runner, "snap", "rev", "diff", &good).unwrap().status,
        GuardStatus::NoRegressionReproduced
    );
}

#[test]
fn cancellation_leaves_the_remaining_reproducers_missing() {
    let token = CancelToken::new();
    let trip = token.clone();
    // The third run requests cancellation and reports itself cancelled.
    let runner = ScriptedRunner::new(move |_, n| {
        if n == 2 {
            trip.cancel();
            ProcOutcome::ended(ProcEnd::Cancelled)
        } else {
            ProcOutcome::ended(ProcEnd::Exited(0))
        }
    });
    let mut reqs = requirements(vec![repro("first"), repro("second")], 2);
    reqs.cancel = Some(token);
    let report = guard(&runner, &reqs);
    assert_eq!(
        runner.requests().len(),
        3,
        "nothing is started after the request"
    );
    let first = report.result("first").unwrap();
    assert_eq!(first.base.state, SideState::Pass);
    assert_eq!(first.candidate.state, SideState::Missing);
    assert_eq!(first.candidate.not_run, Some(NotRun::Cancelled));
    let second = report.result("second").unwrap();
    assert_eq!(second.base.state, SideState::Missing);
    assert_eq!(second.candidate.state, SideState::Missing);
    assert!(second.base.runs.is_empty());
    assert_eq!(report.status, GuardStatus::Inconclusive);
    let observations = report.observations("candidate:c1");
    assert_eq!(observations[1].execution_status, ExecutionStatus::Cancelled);
    assert_eq!(
        observations[1].verification_status,
        VerificationStatus::NotRun
    );
}

#[test]
fn a_run_that_left_a_process_is_named_in_the_limits() {
    // The second run (the base side's second) reports two processes the
    // runner could not confirm ended.
    let runner = ScriptedRunner::new(|_, n| {
        let mut outcome = ProcOutcome::ended(ProcEnd::Exited(0));
        if n == 1 {
            outcome.survivors = vec![4242, 4250];
        }
        outcome
    });
    let report = guard(&runner, &requirements(vec![repro("first")], 2));
    assert_eq!(runner.requests().len(), 4);
    let first = report.result("first").unwrap();
    assert_eq!(first.base.runs[0].survivors, Vec::<u32>::new());
    assert_eq!(first.base.runs[1].survivors, [4242, 4250]);
    assert!(first.candidate.runs.iter().all(|r| r.survivors.is_empty()));
    // The two limits of every report, then the run's.
    assert_eq!(report.limits.len(), 3, "{:?}", report.limits);
    assert_eq!(
        report.limits[2],
        "reproducer \"first\" on the base side: 2 descendant process(es) could not be \
         confirmed ended: pid 4242, 4250"
    );
    let printed = report.to_value();
    assert_eq!(printed["limits"][2], report.limits[2].as_str());
    // It is a limit of the report, not a verdict: the runs still count.
    assert_eq!(first.base.state, SideState::Pass);

    // No survivor, no extra limit.
    let clean = ScriptedRunner::new(|_, _| ProcOutcome::ended(ProcEnd::Exited(0)));
    let report = guard(&clean, &requirements(vec![repro("first")], 2));
    assert_eq!(report.limits.len(), 2, "{:?}", report.limits);
}

// ------------------------------------------------- real processes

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

/// Two prepared directories under one temp root: `value.txt` holds the given
/// text on each side.
fn prepared(base_value: &str, candidate_value: &str) -> (tempfile::TempDir, PathBuf, PathBuf) {
    let root = tempfile::tempdir().unwrap();
    let base = root.path().join("base");
    let candidate = root.path().join("candidate");
    for (dir, value) in [(&base, base_value), (&candidate, candidate_value)] {
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("value.txt"), value).unwrap();
        std::fs::write(dir.join("src/lib.txt"), "shared\n").unwrap();
    }
    (root, base, candidate)
}

fn sh(id: &str, program: &str) -> Reproducer {
    Reproducer::new(id, "/bin/sh", ["-c", program])
}

#[test]
fn real_reproducers_are_classified_and_both_directories_stay_unchanged() {
    let (root, base, candidate) = prepared("4\n", "5\n");
    let before = snapshot(root.path());
    let reproducers = vec![
        sh("value-is-4", "test \"$(cat value.txt)\" = 4"),
        sh("value-is-5", "test \"$(cat value.txt)\" = 5"),
        sh("shared-file", "grep -q shared src/lib.txt"),
        sh("never", "exit 3"),
        Reproducer::new("cannot-start", "/nonexistent/fi-guard-reproducer", ["x"]),
    ];
    let mut reqs = GuardRequirements::new(&base, &candidate, reproducers);
    reqs.run_deadline = Duration::from_secs(300);
    let report = check(
        &GroupRunner::new(),
        "snapshot:s1",
        "rev:base",
        "diff:d1",
        &reqs,
    )
    .unwrap();
    let class = |id: &str| report.result(id).unwrap().classification;
    assert_eq!(class("value-is-4"), Classification::DemonstratedRegression);
    assert_eq!(class("value-is-5"), Classification::FixedByCandidate);
    assert_eq!(class("shared-file"), Classification::NoRegression);
    assert_eq!(class("never"), Classification::PreExistingOrEnvironmental);
    assert_eq!(class("cannot-start"), Classification::Inconclusive);
    assert!(matches!(
        report.result("cannot-start").unwrap().base.not_run,
        Some(NotRun::SpawnFailed(_))
    ));
    assert_eq!(
        report.demonstrated_regressions,
        vec!["value-is-4".to_string()]
    );
    assert_eq!(report.status, GuardStatus::RegressionDemonstrated);
    assert_eq!(report.result("value-is-4").unwrap().candidate.runs.len(), 3);

    // Guard applied nothing: both prepared directories are byte-identical,
    // with no file added or removed anywhere under the root.
    assert_eq!(snapshot(root.path()), before);
}

#[test]
fn a_hanging_reproducer_is_a_timeout_and_leaves_no_process() {
    // The reproducer passes on base and hangs on the candidate, with a
    // descendant that hangs too.
    let (root, base, candidate) = prepared("ok\n", "hang\n");
    let before = snapshot(root.path());
    let deadline = Duration::from_millis(1500);
    let mut reqs = GuardRequirements::new(
        &base,
        &candidate,
        vec![sh(
            "hangs-on-candidate",
            "if grep -q hang value.txt; then sleep 600 & sleep 600; fi",
        )],
    );
    reqs.run_deadline = deadline;
    let report = check(
        &GroupRunner::new(),
        "snapshot:s1",
        "rev:base",
        "diff:d1",
        &reqs,
    )
    .unwrap();
    let result = &report.results[0];
    assert_eq!(result.base.state, SideState::Pass);
    assert_eq!(result.candidate.state, SideState::Timeout);
    assert_eq!(result.classification, Classification::Inconclusive);
    assert_eq!(report.status, GuardStatus::Inconclusive);
    assert!(report.demonstrated_regressions.is_empty());

    // One run was enough to settle the side, it lasted at least the deadline
    // (no upper bound is asserted), and nothing of its group survives.
    assert_eq!(result.candidate.runs.len(), 1);
    let run = &result.candidate.runs[0];
    assert_eq!(run.end, ProcEnd::TimedOut);
    assert!(run.elapsed >= deadline, "{:?} < {deadline:?}", run.elapsed);
    let group = run.process_group.expect("the run was started");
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

    let observation = &report.observations("candidate:c1")[0];
    assert_eq!(observation.execution_status, ExecutionStatus::Timeout);
    assert_ne!(observation.verification_status, VerificationStatus::Pass);
    assert_eq!(snapshot(root.path()), before);

    // The runner and Guard are usable afterwards.
    let again = check(
        &GroupRunner::new(),
        "snapshot:s1",
        "rev:base",
        "diff:d1",
        &GuardRequirements::new(&base, &candidate, vec![sh("ok", "exit 0")]),
    )
    .unwrap();
    assert_eq!(again.status, GuardStatus::NoRegressionReproduced);
}

#[test]
fn guard_pipeline_synthesizes_filters_irrelevant_and_attaches_semantic_diff() {
    use axon_forge_intel::guard::{
        check_pipeline, RelevanceDecision, RelevanceVerifier, ReproducerSynthesizer,
        SemanticDiffSummary,
    };

    struct Synth;
    impl ReproducerSynthesizer for Synth {
        fn synthesize(
            &self,
            _base_rev: &str,
            _diff_ref: &str,
            _requirement_ids: &[String],
            semantic_diff: Option<&SemanticDiffSummary>,
        ) -> Vec<Reproducer> {
            assert!(semantic_diff.is_some());
            vec![
                sh("synth-relevant", "grep -qx ok value.txt"),
                sh("synth-irrelevant", "exit 1"),
            ]
        }
    }

    struct Filter;
    impl RelevanceVerifier for Filter {
        fn check_relevance(
            &self,
            reproducer: &Reproducer,
            _requirement_ids: &[String],
            _semantic_diff: Option<&SemanticDiffSummary>,
        ) -> RelevanceDecision {
            if reproducer.id == "synth-irrelevant" {
                RelevanceDecision::Irrelevant {
                    reason: "unrelated subsystem".into(),
                }
            } else {
                RelevanceDecision::Relevant
            }
        }
    }

    let (_root, base, candidate) = prepared("ok\n", "broken\n");
    let mut reqs = GuardRequirements::new(&base, &candidate, vec![sh("pinned-ok", "exit 0")]);
    reqs.repeats = 2;
    let sem = SemanticDiffSummary {
        diff_ref: "sem:v1".into(),
        changed_symbols: vec!["value.txt".into()],
        invariant_deltas: vec!["inv:value_ok".into()],
        risk_tier: "high".into(),
    };

    let pipe = check_pipeline(
        &GroupRunner::new(),
        "snapshot:s1",
        "rev:base",
        "diff:d1",
        &reqs,
        Some(sem.clone()),
        Some(&Synth),
        Some(&Filter),
    )
    .unwrap();
    assert_eq!(pipe.semantic_diff, Some(sem));
    assert_eq!(pipe.synthesized_ids, vec!["synth-relevant"]);
    assert_eq!(pipe.filtered_reproducers.len(), 1);
    assert_eq!(pipe.filtered_reproducers[0].reproducer_id, "synth-irrelevant");
    assert_eq!(pipe.report.status, GuardStatus::RegressionDemonstrated);
    assert_eq!(pipe.report.demonstrated_regressions, vec!["synth-relevant"]);
}
