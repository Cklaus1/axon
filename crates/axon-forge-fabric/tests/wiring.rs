//! End to end: the Forge verification engine and Guard run with
//! `FabricRunner`, and the resulting `IntelligenceEvidencePayload` carries the
//! reference of the receipt Fabric recorded while still requiring an evidence
//! identity the caller supplies.
//!
//! Backend: `process_scoped/local-interpreter`, the one the `axon-fabric`
//! submit tests exercise without a guest image. The hardware-isolated profile
//! (`linux-microvm-protected`) needs a qualified guest image and is not run by
//! any test here; what is tested for it is Fabric's refusal when it is not
//! configured.

mod common;

use std::path::PathBuf;
use std::time::Duration;

use axon_forge_fabric::{
    hardware_isolated, FabricCheckRunner, FabricEnd, FabricRunner, FabricSuiteCheckRunner,
    OperatorSuiteRequest,
};
use axon_forge_intel::attach::{evidence_payload, Observation};
use axon_forge_intel::contracts::{
    Contract, EvidenceClass, EvidenceKind, ExecutionStatus, VerificationStatus,
};
use axon_forge_intel::error::ForgeError;
use axon_forge_intel::guard::{self, Classification, GuardRequirements, GuardStatus, Reproducer};
use axon_forge_intel::proc::{CancelToken, ProcRequest};
use axon_forge_intel::verify::{
    plan, run, Candidate, CheckOption, Obligation, OracleDeclaration, PlannedCheck,
};
use common::{Env, BROKEN, EVIDENCE_REF, FIXTURE};

const GOOD: &str = "cand:good";
const BAD: &str = "cand:bad";

fn obligation(class: EvidenceClass, protected: bool) -> Vec<Obligation> {
    vec![Obligation {
        obligation_ref: "ob:tests".into(),
        mandatory: true,
        options: vec![CheckOption {
            method: "pinned_tests".into(),
            kind: EvidenceKind::Property,
            evidence_class: class,
            protected,
            cost: 1,
        }],
    }]
}

fn candidates(refs: &[&str]) -> Vec<Candidate> {
    refs.iter()
        .map(|r| Candidate {
            candidate_ref: r.to_string(),
        })
        .collect()
}

fn oracle(independent_of: &[&str]) -> Vec<OracleDeclaration> {
    vec![OracleDeclaration {
        obligation_ref: "ob:tests".into(),
        oracle_ref: "oracle:pinned-suite".into(),
        independent_of: independent_of.iter().map(|s| s.to_string()).collect(),
    }]
}

/// Two prepared directories: the good candidate's file and the bad one's.
struct Sides {
    good: PathBuf,
    bad: PathBuf,
}

fn sides(env: &Env) -> Sides {
    let good = env.root().join("good");
    let bad = env.root().join("bad");
    for (dir, text) in [(&good, FIXTURE), (&bad, BROKEN)] {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("f.ax"), text).unwrap();
    }
    Sides { good, bad }
}

/// The caller's mapping from a planned check on a candidate to the registered
/// check request: the registered executable, the candidate's directory and the
/// test `t_ok`.
fn request_for<'a>(
    env: &'a Env,
    sides: &'a Sides,
) -> impl Fn(&PlannedCheck, &Candidate) -> Option<ProcRequest> + 'a {
    move |check, candidate| {
        let dir = match candidate.candidate_ref.as_str() {
            GOOD => &sides.good,
            BAD => &sides.bad,
            _ => return None,
        };
        (check.method == "pinned_tests").then(|| {
            ProcRequest::new(&env.exe, Duration::from_secs(60))
                .with_args(["f.ax", "t_ok"])
                .in_dir(dir)
        })
    }
}

fn observe(
    env: &Env,
    prefix: &str,
    class: EvidenceClass,
    oracles: &[OracleDeclaration],
    refs: &[&str],
) -> Vec<Observation> {
    let sides = sides(env);
    let runner = FabricRunner::new(env.config(prefix));
    let checks = FabricCheckRunner::new(&runner, request_for(env, &sides));
    let p = plan("contract:c", &obligation(class, false), "strategy:s").unwrap();
    run(&p, &candidates(refs), oracles, &checks, &CancelToken::new()).unwrap()
}

fn refused_field(error: ForgeError) -> String {
    match error {
        ForgeError::Refused { field, .. } => field,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

// --------------------------------------------------- the verification engine

#[test]
fn the_verification_engine_over_fabric_yields_a_payload_that_cites_the_receipt() {
    let env = Env::new();
    let observations = observe(&env, "wire", EvidenceClass::E2, &[], &[GOOD, BAD]);
    assert_eq!(observations.len(), 2);
    assert_eq!(env.spawn_count(), 2);

    // The good candidate: a pass, with the receipt of operation `wire-1`.
    let good = &observations[0];
    let (_, good_receipt) = env.recorded_receipt("wire-1");
    assert_eq!(good.subject_ref, GOOD);
    assert_eq!(good.execution_status, ExecutionStatus::Success);
    assert_eq!(good.verification_status, VerificationStatus::Pass);
    assert_eq!(
        good.external_execution_ref.as_deref(),
        Some(good_receipt.as_str())
    );
    let check = &good.details["check"];
    assert_eq!(check["seam"], "axon-fabric");
    assert_eq!(check["operation_id"], "wire-1");
    assert_eq!(check["backend"], "process_scoped/local-interpreter");
    assert_eq!(check["receipt_status"], "completed");
    assert_eq!(check["receipt_verification"], "passed");
    assert_eq!(check["fabric_evidence_class"], "development");

    let payload = evidence_payload(good, EVIDENCE_REF).unwrap();
    assert_eq!(payload.axon_evidence_ref.as_str(), EVIDENCE_REF);
    assert_eq!(payload.verification_status, VerificationStatus::Pass);
    assert_eq!(payload.evidence_class, EvidenceClass::E2);
    assert_eq!(
        payload.external_execution_ref.as_deref(),
        Some(good_receipt.as_str())
    );
    payload.check().unwrap();

    // The evidence identity is still the caller's: none is derived from the
    // receipt, and without one there is no payload.
    assert_eq!(
        refused_field(evidence_payload(good, "").unwrap_err()),
        "axon_evidence_ref"
    );
    assert_eq!(
        refused_field(evidence_payload(good, "not-a-ref").unwrap_err()),
        "axon_evidence_ref"
    );
    // The receipt reference is not an evidence identity the payload would
    // take in its place by itself: the caller has to pass it, and what the
    // payload then holds is exactly what the caller passed.
    assert_ne!(payload.axon_evidence_ref.as_str(), good_receipt);

    // The bad candidate: a fail, with its own receipt.
    let bad = &observations[1];
    let (_, bad_receipt) = env.recorded_receipt("wire-2");
    assert_eq!(bad.subject_ref, BAD);
    assert_eq!(bad.execution_status, ExecutionStatus::Success);
    assert_eq!(bad.verification_status, VerificationStatus::Fail);
    assert_eq!(
        bad.external_execution_ref.as_deref(),
        Some(bad_receipt.as_str())
    );
    assert_ne!(good_receipt, bad_receipt);
    let payload = evidence_payload(bad, EVIDENCE_REF).unwrap();
    assert_eq!(payload.verification_status, VerificationStatus::Fail);
}

/// The class rule is the engine's. This test records what it does with a
/// Fabric receipt, in both directions: a receipt from a backend that isolates
/// nothing does not lift a class above E2, and the same observation stands at
/// its declared class only once the execution is stated hardware-isolated,
/// which this adapter never states for the backend these tests reach.
#[test]
fn the_class_rule_applied_to_a_fabric_receipt() {
    let env = Env::new();

    // No oracle: the declared E3 is reported as E2, receipt or not.
    let alone = &observe(&env, "class-a", EvidenceClass::E3, &[], &[GOOD])[0];
    assert!(alone.external_execution_ref.is_some());
    assert_eq!(alone.declared_class, EvidenceClass::E2);
    assert!(
        alone
            .limits
            .iter()
            .any(|l| l.starts_with("declared E3, reported as E2: oracle_ref")),
        "{:?}",
        alone.limits
    );

    // An oracle not declared independent of the candidate: still E2.
    let dependent = &observe(&env, "class-b", EvidenceClass::E3, &oracle(&[]), &[GOOD])[0];
    assert_eq!(dependent.declared_class, EvidenceClass::E2);

    // An oracle the caller declares independent, plus the Fabric receipt:
    // every reference the rule asks for is present, and the declared E3 is
    // still reported as E2, because the receipt is from the process-scoped
    // interpreter backend, which isolates nothing.
    let local = &observe(
        &env,
        "class-c",
        EvidenceClass::E3,
        &oracle(&[GOOD]),
        &[GOOD],
    )[0];
    let receipt_ref = env.recorded_receipt("class-c-1").1;
    assert_eq!(local.verification_status, VerificationStatus::Pass);
    assert_eq!(local.external_execution_ref.as_ref(), Some(&receipt_ref));
    assert!(!local.execution_hardware_isolated);
    assert_eq!(local.declared_class, EvidenceClass::E2);
    assert_eq!(local.limits.len(), 1, "{:?}", local.limits);
    assert!(
        local.limits[0].starts_with("declared E3, reported as E2: execution_hardware_isolated: ")
            && local.limits[0].contains("receipt from a non-isolated execution"),
        "{:?}",
        local.limits
    );
    // What Fabric and the adapter say about the run behind the receipt.
    let check = &local.details["check"];
    assert_eq!(check["backend"], "process_scoped/local-interpreter");
    assert_eq!(check["fabric_evidence_class"], "development");
    assert_eq!(check["hardware_isolated"], false);
    // The payload is E2, cites the receipt and records the lowering.
    let payload = evidence_payload(local, EVIDENCE_REF).unwrap();
    assert_eq!(payload.evidence_class, EvidenceClass::E2);
    assert_eq!(payload.external_execution_ref, Some(receipt_ref.clone()));
    assert_eq!(payload.limits.as_ref(), Some(&local.limits));
    payload.check().unwrap();
    // Relabelling the observation by hand gets no E3 payload.
    let mut relabelled = local.clone();
    relabelled.declared_class = EvidenceClass::E3;
    assert_eq!(
        refused_field(evidence_payload(&relabelled, EVIDENCE_REF).unwrap_err()),
        "execution_hardware_isolated"
    );

    // The other direction of the rule: isolation is the one thing missing.
    // With it stated the same observation yields an E3 payload citing the
    // same receipt. Nothing in this crate states it for this backend; the
    // statement below is this test's, to pin the rule.
    relabelled.execution_hardware_isolated = true;
    let payload = evidence_payload(&relabelled, EVIDENCE_REF).unwrap();
    assert_eq!(payload.evidence_class, EvidenceClass::E3);
    assert_eq!(payload.external_execution_ref, Some(receipt_ref));

    // Requiring isolation does not produce it: this configuration offers no
    // isolated backend, Fabric refuses, and the class is E2 without a receipt.
    let sides = sides(&env);
    let mut required = env.config("class-d");
    required.required.hardware_isolation = true;
    required.required.os = axon_loop_contracts::Os::Linux;
    let runner = FabricRunner::new(required);
    let checks = FabricCheckRunner::new(&runner, request_for(&env, &sides));
    let p = plan(
        "contract:c",
        &obligation(EvidenceClass::E3, false),
        "strategy:s",
    )
    .unwrap();
    let refused = &run(
        &p,
        &candidates(&[GOOD]),
        &oracle(&[GOOD]),
        &checks,
        &CancelToken::new(),
    )
    .unwrap()[0];
    assert_eq!(refused.verification_status, VerificationStatus::NotRun);
    assert_eq!(refused.external_execution_ref, None);
    assert!(!refused.execution_hardware_isolated);
    assert_eq!(refused.declared_class, EvidenceClass::E2);
}

#[test]
fn a_fabric_refusal_reaches_the_payload_as_not_run_without_a_receipt() {
    let env = Env::new();
    // The caller was authorized at epoch 0; the store has moved on.
    let config = env.config("refused");
    env.bump_epoch();
    let sides = sides(&env);
    let runner = FabricRunner::new(config);
    let checks = FabricCheckRunner::new(&runner, request_for(&env, &sides));
    let p = plan(
        "contract:c",
        &obligation(EvidenceClass::E3, false),
        "strategy:s",
    )
    .unwrap();
    let observations = run(
        &p,
        &candidates(&[GOOD]),
        &oracle(&[GOOD]),
        &checks,
        &CancelToken::new(),
    )
    .unwrap();
    let refused = &observations[0];

    assert_eq!(env.spawn_count(), 0);
    assert_eq!(refused.execution_status, ExecutionStatus::Unsupported);
    assert_eq!(refused.verification_status, VerificationStatus::NotRun);
    assert_eq!(refused.external_execution_ref, None);
    assert_eq!(refused.details["check"]["end"], "refused");
    assert_eq!(refused.details["check"]["refusal_kind"], "stale_epoch");
    // No receipt, so the declared E3 does not stand, oracle or not.
    assert_eq!(refused.declared_class, EvidenceClass::E2);
    let payload = evidence_payload(refused, EVIDENCE_REF).unwrap();
    assert_eq!(payload.verification_status, VerificationStatus::NotRun);
    assert_eq!(payload.external_execution_ref, None);
    // Relabelling the refused observation by hand gets no E3 payload.
    let mut relabelled = refused.clone();
    relabelled.declared_class = EvidenceClass::E3;
    assert_eq!(
        refused_field(evidence_payload(&relabelled, EVIDENCE_REF).unwrap_err()),
        "external_execution_ref"
    );
}

#[test]
fn a_candidate_the_caller_maps_to_no_request_is_not_run() {
    let env = Env::new();
    let observations = observe(&env, "unmapped", EvidenceClass::E2, &[], &["cand:unknown"]);
    assert_eq!(env.spawn_count(), 0);
    assert_eq!(
        observations[0].execution_status,
        ExecutionStatus::Unsupported
    );
    assert_eq!(
        observations[0].verification_status,
        VerificationStatus::NotRun
    );
    assert_eq!(observations[0].external_execution_ref, None);
}

#[test]
fn a_protected_check_is_not_run_on_the_backend_without_hardware_isolation() {
    let env = Env::new();
    let sides = sides(&env);
    let runner = FabricRunner::new(env.config("protected"));
    let checks = FabricCheckRunner::new(&runner, request_for(&env, &sides));
    let p = plan(
        "contract:c",
        &obligation(EvidenceClass::E2, true),
        "strategy:s",
    )
    .unwrap();
    let observations = run(&p, &candidates(&[GOOD]), &[], &checks, &CancelToken::new()).unwrap();
    // The engine does not hand a protected check to a seam that is not
    // isolating; nothing was submitted.
    assert_eq!(env.spawn_count(), 0);
    assert!(!env.journal.exists());
    assert_eq!(
        observations[0].execution_status,
        ExecutionStatus::Unsupported
    );
    assert_eq!(
        observations[0].verification_status,
        VerificationStatus::NotRun
    );
    assert_eq!(observations[0].external_execution_ref, None);

    // Asking Fabric for hardware isolation it is not configured to give is a
    // refusal, not a run on the local backend.
    let mut isolated = env.config("protected-iso");
    isolated.required.hardware_isolation = true;
    isolated.required.os = axon_loop_contracts::Os::Linux;
    let runner = FabricRunner::new(isolated);
    let checks = FabricCheckRunner::new(&runner, request_for(&env, &sides));
    let observations = run(&p, &candidates(&[GOOD]), &[], &checks, &CancelToken::new()).unwrap();
    assert_eq!(env.spawn_count(), 0);
    assert_eq!(env.launch_records(), 0);
    assert_eq!(
        observations[0].execution_status,
        ExecutionStatus::Unsupported
    );
    assert_eq!(
        observations[0].verification_status,
        VerificationStatus::NotRun
    );
    assert_eq!(observations[0].external_execution_ref, None);
    assert_eq!(
        observations[0].details["check"]["receipt_status"],
        "unsupported"
    );
}

#[test]
fn the_engine_cancellation_token_stops_submission() {
    let env = Env::new();
    let sides = sides(&env);
    let runner = FabricRunner::new(env.config("cancelled"));
    let token = CancelToken::new();
    let cancel_on_first = {
        let token = token.clone();
        let inner = request_for(&env, &sides);
        move |check: &PlannedCheck, candidate: &Candidate| {
            // The caller cancels while the first request is being prepared.
            token.cancel();
            inner(check, candidate)
        }
    };
    let checks = FabricCheckRunner::new(&runner, cancel_on_first);
    let p = plan(
        "contract:c",
        &obligation(EvidenceClass::E2, false),
        "strategy:s",
    )
    .unwrap();
    let observations = run(&p, &candidates(&[GOOD, BAD]), &[], &checks, &token).unwrap();
    assert_eq!(env.spawn_count(), 0);
    for observation in &observations {
        assert_eq!(observation.execution_status, ExecutionStatus::Cancelled);
        assert_eq!(observation.verification_status, VerificationStatus::NotRun);
        assert_eq!(observation.external_execution_ref, None);
    }
}

// --------------------------------------------------------------------- Guard

#[test]
fn guard_runs_its_reproducers_through_fabric() {
    let env = Env::new();
    let sides = sides(&env);
    let runner = FabricRunner::new(env.config("guard"));
    let mut requirements = GuardRequirements::new(
        &sides.good,
        &sides.bad,
        vec![Reproducer::new("r-double", &env.exe, ["f.ax", "t_ok"])],
    );
    requirements.repeats = 2;
    let report = guard::check(&runner, "snapshot:s", "rev:base", "diff:d", &requirements).unwrap();

    assert_eq!(
        env.spawn_count(),
        4,
        "two runs per side, each a new operation"
    );
    assert_eq!(env.launch_records(), 4);
    assert_eq!(report.status, GuardStatus::RegressionDemonstrated);
    assert_eq!(
        report.results[0].classification,
        Classification::DemonstratedRegression
    );
    assert_eq!(report.demonstrated_regressions, ["r-double"]);
}

#[test]
fn guard_over_fabric_never_reads_a_refusal_as_no_regression() {
    let env = Env::new();
    let sides = sides(&env);
    // A reproducer that is not the registered check: under the plain group
    // runner `true` exits 0 on both sides and reads as "no regression".
    let requirements = GuardRequirements::new(
        &sides.good,
        &sides.bad,
        vec![Reproducer::new("r-true", "/bin/true", ["f.ax", "t_ok"])],
    );
    let runner = FabricRunner::new(env.config("guard-refused"));
    let report = guard::check(&runner, "snapshot:s", "rev:base", "diff:d", &requirements).unwrap();
    assert_eq!(env.spawn_count(), 0);
    assert!(!env.journal.exists());
    assert_eq!(report.status, GuardStatus::Inconclusive);
    assert_eq!(
        report.results[0].classification,
        Classification::Inconclusive
    );

    // A Fabric refusal (no grant) on a registered reproducer: inconclusive too.
    let mut config = env.config("guard-nogrant");
    config.grant_ref = "grant:absent".into();
    let requirements = GuardRequirements::new(
        &sides.good,
        &sides.good,
        vec![Reproducer::new("r-double", &env.exe, ["f.ax", "t_ok"])],
    );
    // Guard refuses one directory for both sides, so use two with equal bytes.
    let twin = env.root().join("twin");
    std::fs::create_dir_all(&twin).unwrap();
    std::fs::write(twin.join("f.ax"), FIXTURE).unwrap();
    let requirements = GuardRequirements {
        candidate_dir: twin,
        ..requirements
    };
    let runner = FabricRunner::new(config);
    let report = guard::check(&runner, "snapshot:s", "rev:base", "diff:d", &requirements).unwrap();
    assert_eq!(env.spawn_count(), 0);
    assert_eq!(report.status, GuardStatus::Inconclusive);
}

// --------------------------------------------------- operator suites & E3/E4 isolation

#[test]
fn operator_suite_runs_against_published_workspace_version_and_feeds_verify() {
    use axon_fabric::workspace::{Quota, WorkspaceStore, WorkspaceTree};

    let env = Env::new();
    let cand_dir = env.root().join("cand_pkg");
    std::fs::create_dir_all(&cand_dir).unwrap();
    std::fs::write(cand_dir.join("lib.ax"), "fn double(n: i64) -> i64 { n * 2 }\n").unwrap();

    let suite_dir = env.root().join("suite_pkg");
    std::fs::create_dir_all(&suite_dir).unwrap();
    std::fs::write(
        suite_dir.join("suite.ax"),
        "mod lib\nuse lib.{double}\n@[test]\nfn t_double() { assert_eq(double(21), 42) }\n",
    )
    .unwrap();

    // Publish candidate WorkspaceVersion and compute suite's pinned WorkspaceVersion ref.
    let mut cfg = env.config("op-suite");
    let store = WorkspaceStore::open(&cfg.submit.state_dir, &common::scope().tenant_id).unwrap();
    let cand_tree = WorkspaceTree::import_dir(&cand_dir, &Quota::default()).unwrap();
    let cand_ref = store.publish(&cand_tree).unwrap();
    let suite_tree = WorkspaceTree::import_dir(&suite_dir, &Quota::default()).unwrap();
    let suite_ref = suite_tree.reference().as_str().to_string();

    // Rewrite registry with the registered operator suite `suite-double`.
    let reg_path = env.root().join("suite-registry.json");
    std::fs::write(
        &reg_path,
        serde_json::json!({
            "schema": "cortex-check-registry/1",
            "executors": [{
                "id": common::CHECK_ID,
                "path": env.exe,
                "sha256": common::sha256_file(&env.exe),
            }],
            "checks": [{
                "id": "suite-double",
                "visibility": "visible",
                "root": suite_dir,
                "entry": "suite.ax",
                "workspace_version_ref": suite_ref,
            }],
        })
        .to_string(),
    )
    .unwrap();
    cfg.submit.registry = axon_cortex::runner::CheckRegistry::load(&reg_path).unwrap();

    let runner = FabricRunner::new(cfg);
    let suite_checks = FabricSuiteCheckRunner::new(&runner, |check, candidate| {
        (check.method == "pinned_tests" && candidate.candidate_ref == GOOD).then(|| {
            OperatorSuiteRequest::new(
                "suite-double",
                cand_ref.as_str(),
                Duration::from_secs(60),
            )
            .with_filter("t_double")
        })
    });
    assert!(
        !axon_forge_intel::verify::CheckRunner::isolated(&suite_checks),
        "process-scoped local config is not hardware-isolated"
    );

    let p = plan("contract:c", &obligation(EvidenceClass::E2, false), "strategy:s").unwrap();
    let obs = run(
        &p,
        &candidates(&[GOOD]),
        &oracle(&[GOOD]),
        &suite_checks,
        &CancelToken::new(),
    )
    .unwrap();
    assert_eq!(obs.len(), 1);
    assert_eq!(obs[0].execution_status, ExecutionStatus::Success);
    assert_eq!(obs[0].verification_status, VerificationStatus::Pass);
    assert!(obs[0].external_execution_ref.is_some());
    assert_eq!(obs[0].details["check"]["backend"], "process_scoped/local-interpreter");
    assert_eq!(obs[0].details["check"]["hardware_isolated"], false);
}

#[test]
fn protected_linux_operator_suite_fails_closed_without_filter_or_qualification() {
    let env = Env::new();
    let mut cfg = env.config("protected-fail-closed");
    cfg.required.hardware_isolation = true;
    cfg.required.os = axon_loop_contracts::Os::Linux;
    cfg.submit.linux = None;

    let runner = FabricRunner::new(cfg);

    // Missing named test filter: refused before submission per PSV-6.
    let no_filter = runner.run_operator_suite(&OperatorSuiteRequest::new(
        "suite-double",
        "acf1:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        Duration::from_secs(10),
    ));
    assert!(
        matches!(no_filter.end, FabricEnd::NotSubmitted { ref reason } if reason.contains("named test filter")),
        "got {:?}",
        no_filter.end
    );
    assert!(!no_filter.hardware_isolated);
    assert!(no_filter.outcome.execution_receipt_ref.is_none());

    // Named filter present, but no qualified Linux microVM backend: refused before submission.
    let no_linux = runner.run_operator_suite(
        &OperatorSuiteRequest::new(
            "suite-double",
            "acf1:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            Duration::from_secs(10),
        )
        .with_filter("t_double"),
    );
    assert!(
        matches!(no_linux.end, FabricEnd::NotSubmitted { ref reason } if reason.contains("linux-microvm-protected")),
        "got {:?}",
        no_linux.end
    );
    assert!(!no_linux.hardware_isolated);
    assert!(no_linux.outcome.execution_receipt_ref.is_none());

    // CheckRunner reports `isolated() == true` when hardware_isolation is required,
    // allowing protected E3/E4 obligations to reach Fabric instead of being dropped.
    let suite_checks = FabricSuiteCheckRunner::new(&runner, |_, _| None);
    assert!(axon_forge_intel::verify::CheckRunner::isolated(&suite_checks));
}

#[test]
fn hardware_isolated_predicate_holds_only_for_protected_microvm_receipt() {
    let env = Env::new();
    let obs = observe(&env, "pred", EvidenceClass::E2, &[], &[GOOD]);
    assert_eq!(obs[0].verification_status, VerificationStatus::Pass);
    let (mut receipt, _) = env.recorded_receipt("pred-1");

    let mut req = env.config("pred-cfg").required;
    req.hardware_isolation = true;
    req.os = axon_loop_contracts::Os::Linux;

    // Local interpreter receipt is never hardware-isolated even when required.
    assert!(!hardware_isolated(&req, &receipt));

    // Only a receipt naming `linux-microvm-protected` with `required.hardware_isolation = true` passes.
    receipt.backend_profile_ref = axon_loop_contracts::OpaqueRef::new("linux-microvm-protected").unwrap();
    assert!(hardware_isolated(&req, &receipt));

    // If caller did not require hardware isolation, predicate stays false.
    req.hardware_isolation = false;
    assert!(!hardware_isolated(&req, &receipt));
}
