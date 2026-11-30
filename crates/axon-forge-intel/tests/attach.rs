//! FI-4: canonical attachment. Refusals of the two builders, and two process
//! tests against the real `axon-loop` in a temporary store: the `plan` verbs
//! a profile's reference is read from, and (FI-96) the `forge attach` and
//! `forge show` verbs that record the built documents against the experiment.
//! The store is written by `axon-loop` alone; this crate only hands it files.

mod common;

use std::path::Path;
use std::time::Duration;

use axon_forge_intel::attach::{
    evidence_payload, experiment_profile, experiment_ref, experiment_ref_from_plan_output,
    ExperimentCandidate, Observation,
};
use axon_forge_intel::contracts::{
    document_ref, Contract, ContractKind, EvidenceClass, EvidenceKind, ExecutionStatus,
    ExperimentRef, IntelligenceEvidencePayload, IntelligenceExperimentProfile, Metric,
    MutationClass, PerformanceReportPayload, VerificationStatus, DIRECT_NATIVE,
};
use axon_forge_intel::error::ForgeError;
use axon_forge_intel::perf::{CandidateClaim, Measurement};
use axon_forge_intel::proc::{GroupRunner, ProcEnd, ProcRequest, ProcRunner};
use common::{SplitMix64, SEEDS};
use serde_json::{json, Value};

fn hex(c: char) -> String {
    c.to_string().repeat(64)
}

fn evidence_ref() -> String {
    format!("cl22:{}", hex('e'))
}

fn experiment() -> String {
    format!("exp-1@cl22:{}", hex('a'))
}

fn observation() -> Observation {
    Observation::new(
        EvidenceKind::GuardRegression,
        "candidate:tree-1",
        ExecutionStatus::Success,
        VerificationStatus::Fail,
    )
}

fn candidate() -> ExperimentCandidate {
    ExperimentCandidate {
        candidate_ref: "strategy:fixed-1".into(),
        incumbent_ref: "strategy:baseline".into(),
        mutation_class: MutationClass::LoopStrategy,
        hard_invariants: vec!["mandatory_obligations_preserved".into()],
        baselines: vec![DIRECT_NATIVE.into(), "incumbent".into()],
        workload_ref: None,
        obligation_refs: None,
        strategy_ref: None,
    }
}

/// The refused field of an operation refusal.
fn refused_field<T: std::fmt::Debug>(result: Result<T, ForgeError>) -> String {
    match result {
        Err(ForgeError::Refused { field, .. }) => field,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// A malformed variant of a well-formed `<scheme>:<64 hex>` reference.
fn broken_ref(good: &str, rng: &mut SplitMix64) -> String {
    let mut s = good.to_string();
    match rng.below(8) {
        0 => {
            s.pop();
            s
        }
        1 => s + "0",
        2 => s.replacen("cl22", "md5", 1),
        3 => s.to_uppercase(),
        4 => {
            // One hex digit becomes a non-hex character.
            let at = s.len() - 1 - rng.below(64) as usize;
            s.replace_range(at..=at, ["g", "Z", " ", "-"][rng.below(4) as usize]);
            s
        }
        5 => s.replacen(':', "", 1),
        6 => format!(" {s}"),
        _ => s.replacen("cl22:", "cl22::", 1),
    }
}

// ------------------------------------------------------------ evidence

#[test]
fn an_observation_becomes_a_payload_only_under_a_supplied_evidence_ref() {
    let mut obs = observation();
    obs.methods = vec!["reproducer:r1".into(), "reproducer:r1".into()];
    obs.limits = vec!["relevance not independently confirmed".into()];
    obs.details
        .insert("classification".into(), json!("demonstrated_regression"));
    let payload = evidence_payload(&obs, &evidence_ref()).unwrap();
    assert_eq!(payload.axon_evidence_ref, evidence_ref());
    assert_eq!(payload.kind, EvidenceKind::GuardRegression);
    assert_eq!(payload.evidence_class, EvidenceClass::E2);
    assert_eq!(
        payload.methods,
        Some(vec!["reproducer:r1".to_string()]),
        "methods are unique"
    );
    assert_eq!(payload.oracle_ref, None);
    assert_eq!(payload.external_execution_ref, None);
    // The written document passes both layers and says it is no admission.
    let text = String::from_utf8(payload.canonical_bytes().unwrap()).unwrap();
    axon_forge_intel::contracts::validate_and_check(
        ContractKind::IntelligenceEvidencePayload,
        &text,
    )
    .unwrap();
    let value: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(value["is_admission"], json!(false));
    assert_eq!(
        value["observations"]["classification"],
        json!("demonstrated_regression")
    );
}

#[test]
fn i004_a_missing_or_malformed_evidence_ref_is_refused() {
    let obs = observation();
    assert_eq!(
        refused_field(evidence_payload(&obs, "")),
        "axon_evidence_ref"
    );
    for bad in [
        "fixture:evidence",
        "cl22:",
        "evidence",
        &format!("exp@cl22:{}", hex('a')),
        &format!("sha1:{}", hex('a')),
    ] {
        assert_eq!(
            refused_field(evidence_payload(&obs, bad)),
            "axon_evidence_ref",
            "{bad}"
        );
    }
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for _ in 0..50 {
            let bad = broken_ref(&evidence_ref(), &mut rng);
            assert_eq!(
                refused_field(evidence_payload(&obs, &bad)),
                "axon_evidence_ref",
                "seed {seed}: {bad:?} was accepted"
            );
        }
    }
    // All three schemes are canonical, and a refusal leaves the builder usable.
    for scheme in ["cl22", "acf1", "sha256"] {
        evidence_payload(&obs, &format!("{scheme}:{}", hex('0'))).unwrap();
    }
}

#[test]
fn i006_a_pass_needs_a_successful_execution() {
    for execution in ExecutionStatus::ALL {
        for verification in VerificationStatus::ALL {
            let obs = Observation::new(
                EvidenceKind::Differential,
                "candidate:x",
                *execution,
                *verification,
            );
            let result = evidence_payload(&obs, &evidence_ref());
            let must_refuse =
                *verification == VerificationStatus::Pass && *execution != ExecutionStatus::Success;
            if must_refuse {
                assert_eq!(
                    refused_field(result),
                    "verification_status",
                    "{execution} {verification}"
                );
            } else {
                let payload = result.unwrap();
                assert_eq!(
                    (payload.execution_status, payload.verification_status),
                    (*execution, *verification),
                    "the two statuses stay separate"
                );
            }
        }
    }
}

#[test]
fn i007_classes_e3_to_e5_need_the_callers_oracle_and_receipt() {
    for class in [EvidenceClass::E3, EvidenceClass::E4, EvidenceClass::E5] {
        // An engine's own observation relabelled, with nothing supplied.
        let mut bare = observation();
        bare.declared_class = class;
        assert_eq!(
            refused_field(evidence_payload(&bare, &evidence_ref())),
            "oracle_ref",
            "{class}"
        );

        let full = observation().classified(class, "oracle:suite-7", true, "receipt:cx13-1", true);
        let payload = evidence_payload(&full, &evidence_ref()).unwrap();
        assert_eq!(payload.evidence_class, class);
        assert_eq!(payload.oracle_ref.as_deref(), Some("oracle:suite-7"));
        assert_eq!(
            payload.external_execution_ref.as_deref(),
            Some("receipt:cx13-1")
        );
        assert_eq!(payload.oracle_independent_of_candidate, Some(true));

        let no_oracle = observation().classified(class, "", true, "receipt:cx13-1", true);
        assert_eq!(
            refused_field(evidence_payload(&no_oracle, &evidence_ref())),
            "oracle_ref"
        );
        let no_receipt = observation().classified(class, "oracle:suite-7", true, "", true);
        assert_eq!(
            refused_field(evidence_payload(&no_receipt, &evidence_ref())),
            "external_execution_ref"
        );
        let mut receipt_absent = full.clone();
        receipt_absent.external_execution_ref = None;
        assert_eq!(
            refused_field(evidence_payload(&receipt_absent, &evidence_ref())),
            "external_execution_ref"
        );
        // A verdict from an oracle that is not independent is refused...
        let dependent =
            observation().classified(class, "oracle:suite-7", false, "receipt:cx13-1", true);
        assert_eq!(
            refused_field(evidence_payload(&dependent, &evidence_ref())),
            "oracle_independent_of_candidate"
        );
        // ...while an inconclusive result may say so.
        let mut inconclusive = dependent.clone();
        inconclusive.verification_status = VerificationStatus::Inconclusive;
        evidence_payload(&inconclusive, &evidence_ref()).unwrap();
        // Even an inconclusive E3-E5 needs the receipt.
        inconclusive.external_execution_ref = None;
        assert_eq!(
            refused_field(evidence_payload(&inconclusive, &evidence_ref())),
            "external_execution_ref"
        );
    }
    // E0-E2 need none of it.
    for class in [EvidenceClass::E0, EvidenceClass::E1, EvidenceClass::E2] {
        let mut obs = observation();
        obs.declared_class = class;
        assert_eq!(
            evidence_payload(&obs, &evidence_ref())
                .unwrap()
                .evidence_class,
            class
        );
    }
}

/// A receipt alone does not carry a class above E2: the caller must also
/// state that the execution behind it was hardware-isolated. Not stated is
/// not isolated.
#[test]
fn classes_e3_to_e5_need_an_execution_the_caller_states_was_hardware_isolated() {
    const FIELD: &str = "execution_hardware_isolated";
    // The default is "not isolated".
    assert!(!observation().execution_hardware_isolated);
    for class in [EvidenceClass::E3, EvidenceClass::E4, EvidenceClass::E5] {
        // Oracle, independence and receipt all present; isolation not stated.
        let unisolated =
            observation().classified(class, "oracle:suite-7", true, "receipt:cx13-1", false);
        assert_eq!(
            refused_field(evidence_payload(&unisolated, &evidence_ref())),
            FIELD,
            "{class}"
        );
        // The three oracle fields set by hand on a fresh observation: the
        // same refusal, because nothing stated the isolation.
        let mut by_hand = observation();
        by_hand.declared_class = class;
        by_hand.oracle_ref = Some("oracle:suite-7".into());
        by_hand.oracle_independent_of_candidate = Some(true);
        by_hand.external_execution_ref = Some("receipt:cx13-1".into());
        assert_eq!(by_hand, unisolated);
        assert_eq!(
            refused_field(evidence_payload(&by_hand, &evidence_ref())),
            FIELD
        );
        // An inconclusive result needs it too, like the receipt.
        let mut inconclusive = unisolated.clone();
        inconclusive.verification_status = VerificationStatus::Inconclusive;
        assert_eq!(
            refused_field(evidence_payload(&inconclusive, &evidence_ref())),
            FIELD
        );

        // The engine path lowers it to E2 and records why. The receipt is
        // still cited: the run happened, it was just not isolated.
        let capped = unisolated.clone().capped();
        assert_eq!(capped.declared_class, EvidenceClass::E2);
        let limit = capped.limits.last().expect("the lowering is recorded");
        assert!(
            limit.starts_with(&format!("declared {class}, reported as E2: {FIELD}: "))
                && limit.contains("receipt from a non-isolated execution"),
            "{limit}"
        );
        let payload = evidence_payload(&capped, &evidence_ref()).unwrap();
        assert_eq!(payload.evidence_class, EvidenceClass::E2);
        assert_eq!(
            payload.external_execution_ref.as_deref(),
            Some("receipt:cx13-1")
        );
        assert_eq!(payload.limits.as_deref(), Some(&capped.limits[..]));
        payload.check().unwrap();

        // Stated isolated: the class stands and nothing is lowered.
        let isolated =
            observation().classified(class, "oracle:suite-7", true, "receipt:cx13-1", true);
        assert_eq!(isolated.clone().capped(), isolated);
        let payload = evidence_payload(&isolated, &evidence_ref()).unwrap();
        assert_eq!(payload.evidence_class, class);
        assert_eq!(payload.limits, None);
        // The statement is the crate's record, not a payload field: the
        // package schema has no property for it.
        let written: Value = serde_json::from_slice(&payload.canonical_bytes().unwrap()).unwrap();
        assert_eq!(written.get(FIELD), None);

        // Isolation does not replace the receipt or the oracle.
        let mut no_receipt = isolated.clone();
        no_receipt.external_execution_ref = None;
        assert_eq!(
            refused_field(evidence_payload(&no_receipt, &evidence_ref())),
            "external_execution_ref"
        );
    }
    // E0-E2 do not depend on it, in either state.
    for class in [EvidenceClass::E0, EvidenceClass::E1, EvidenceClass::E2] {
        for stated in [false, true] {
            let mut obs = observation();
            obs.declared_class = class;
            obs.execution_hardware_isolated = stated;
            assert_eq!(obs.clone().capped(), obs);
            assert_eq!(
                evidence_payload(&obs, &evidence_ref())
                    .unwrap()
                    .evidence_class,
                class
            );
        }
    }
}

#[test]
fn an_empty_subject_is_refused() {
    let mut obs = observation();
    obs.subject_ref.clear();
    assert_eq!(
        refused_field(evidence_payload(&obs, &evidence_ref())),
        "subject_ref"
    );
}

// ---------------------------------------------------------- experiment

#[test]
fn a_profile_is_built_under_a_canonical_experiment() {
    let mut c = candidate();
    c.workload_ref = Some("workload:fixture-tasks".into());
    c.obligation_refs = Some(vec!["obligation:hidden-check".into()]);
    c.strategy_ref = Some("strategy:fixed-1".into());
    let profile = experiment_profile(&c, &experiment()).unwrap();
    assert_eq!(profile.axon_experiment_ref, experiment());
    assert_eq!(profile.baselines, c.baselines);
    let text = String::from_utf8(profile.canonical_bytes().unwrap()).unwrap();
    axon_forge_intel::contracts::validate_and_check(
        ContractKind::IntelligenceExperimentProfile,
        &text,
    )
    .unwrap();
    // The single string parses back into the two values.
    let parsed = ExperimentRef::parse(&profile.axon_experiment_ref).unwrap();
    assert_eq!(parsed.experiment_id, "exp-1");
    assert_eq!(parsed.plan_ref.as_str(), format!("cl22:{}", hex('a')));
}

#[test]
fn i008_a_missing_or_malformed_experiment_ref_is_refused() {
    let c = candidate();
    assert_eq!(
        refused_field(experiment_profile(&c, "")),
        "axon_experiment_ref"
    );
    let plan = format!("cl22:{}", hex('a'));
    for bad in [
        "fixture:experiment".to_string(),
        "exp-1".to_string(),
        plan.clone(),
        format!("@{plan}"),
        format!("exp 1@{plan}"),
        format!("-exp@{plan}"),
        format!("exp-1@sha256:{}", hex('a')),
        format!("exp-1@acf1:{}", hex('a')),
        format!("exp-1@{plan}@{plan}"),
        format!("exp-1#{plan}"),
        format!("{}@{plan}", "x".repeat(129)),
    ] {
        assert_eq!(
            refused_field(experiment_profile(&c, &bad)),
            "axon_experiment_ref",
            "{bad}"
        );
    }
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for _ in 0..50 {
            let bad = format!("exp-1@{}", broken_ref(&plan, &mut rng));
            assert_eq!(
                refused_field(experiment_profile(&c, &bad)),
                "axon_experiment_ref",
                "seed {seed}: {bad:?} was accepted"
            );
        }
    }
    // The longest legal id is accepted; the next valid call after a refusal works.
    experiment_profile(&c, &format!("{}@{plan}", "x".repeat(128))).unwrap();
}

#[test]
fn i009_baselines_without_the_direct_native_implementation_are_refused() {
    for baselines in [
        vec![],
        vec!["incumbent".to_string()],
        vec!["direct_native ".to_string()],
        vec!["Direct_Native".to_string(), "incumbent".to_string()],
    ] {
        let mut c = candidate();
        c.baselines = baselines.clone();
        assert_eq!(
            refused_field(experiment_profile(&c, &experiment())),
            "baselines",
            "{baselines:?}"
        );
    }
    let mut c = candidate();
    c.baselines = vec!["incumbent".into(), DIRECT_NATIVE.into()];
    experiment_profile(&c, &experiment()).unwrap();
}

#[test]
fn empty_candidate_fields_are_refused_by_name() {
    let mut c = candidate();
    c.candidate_ref.clear();
    assert_eq!(
        refused_field(experiment_profile(&c, &experiment())),
        "candidate_ref"
    );
    let mut c = candidate();
    c.incumbent_ref.clear();
    assert_eq!(
        refused_field(experiment_profile(&c, &experiment())),
        "incumbent_ref"
    );
    let mut c = candidate();
    c.hard_invariants.clear();
    assert_eq!(
        refused_field(experiment_profile(&c, &experiment())),
        "hard_invariants"
    );
}

#[test]
fn the_experiment_ref_is_built_from_the_two_printed_values() {
    let plan = format!("cl22:{}", hex('7'));
    let r = experiment_ref("exp.a_b:c-1", &plan).unwrap();
    assert_eq!(r.to_string(), format!("exp.a_b:c-1@{plan}"));
    assert_eq!(ExperimentRef::parse(&r.to_string()), Some(r));

    assert_eq!(refused_field(experiment_ref("", &plan)), "experiment_id");
    assert_eq!(refused_field(experiment_ref("a@b", &plan)), "experiment_id");
    assert_eq!(refused_field(experiment_ref("a/b", &plan)), "experiment_id");
    assert_eq!(refused_field(experiment_ref("exp", "")), "plan_ref");
    assert_eq!(
        refused_field(experiment_ref("exp", &format!("sha256:{}", hex('7')))),
        "plan_ref"
    );
    assert_eq!(refused_field(experiment_ref("exp", "cl22:77")), "plan_ref");

    let printed = json!({"schema": "axon.loop.plan-x/1", "experiment_id": "exp", "plan_ref": plan,
                         "unset_fields": []});
    let r =
        experiment_ref_from_plan_output(&serde_json::to_string_pretty(&printed).unwrap()).unwrap();
    assert_eq!(r.experiment_id, "exp");
    assert_eq!(
        refused_field(experiment_ref_from_plan_output(
            r#"{"experiment_id":"exp"}"#
        )),
        "plan_ref"
    );
    assert_eq!(
        refused_field(experiment_ref_from_plan_output(
            r#"{"plan_ref":7,"experiment_id":3}"#
        )),
        "experiment_id"
    );
    assert!(matches!(
        experiment_ref_from_plan_output("not json"),
        Err(ForgeError::Json(_))
    ));
}

// ------------------------------------------------------- process test

/// A complete pilot document for `axon-loop plan`: every operator field set
/// (the shape of `crates/axon-loop/tests/fixtures/pilot-template.json` with
/// the values `complete_plan` in that crate's tests fills in).
fn pilot_plan(experiment_id: &str, repetitions: u64) -> Value {
    let r = |c: char| format!("cl22:{}", hex(c));
    json!({
        "schema": "axon.closed-loop.pilot/1",
        "experiment_id": experiment_id,
        "scope": {"tenant_id": "fixture-tenant", "task_family": "fixture-coding"},
        "mutable_surface": "eligible_tool_skill_shortlist",
        "runtime_ready": true,
        "deployment_enabled": true,
        "operator_approved": true,
        "live_evidence": [],
        "task_manifest_ref": r('2'),
        "repository_split_ref": r('3'),
        "discovery_manifest_ref": r('4'),
        "confirmation_manifest_ref": r('5'),
        "reporting_manifest_ref": r('6'),
        "controls_ref": r('a'),
        "incumbent_policy_ref": r('b'),
        "candidate_policy_ref": r('c'),
        "analysis_method_ref": r('7'),
        "data_use_ref": r('f'),
        "rollback_policy_ref": r('8'),
        "approval_ref": r('9'),
        "independent_units": 2,
        "repetitions": repetitions,
        "candidate_budget": 1,
        "independent_unit": "task",
        "quality_margin": "pass_rate_margin_ppm=0",
        "economic_threshold": "report_only",
        "uncertainty_rule": "exact_bounds",
        "missing_data_rule": "unknown_bounds",
        "multiplicity_rule": "single_candidate",
        "order_rule": "paired_tasks",
        "cache_rule": "not_enforced_here",
        "budget_rule": "max_unresolved_liability_micro=100000000"
    })
}

/// Run `axon-loop --store <store> <args>` and return its exit code and stdout.
fn axon_loop(store: &Path, args: &[&str]) -> (ProcEnd, String, String) {
    let mut all = vec!["--store".to_string(), store.display().to_string()];
    all.extend(args.iter().map(|a| a.to_string()));
    let o = GroupRunner::new()
        .run(&ProcRequest::new(common::axon_loop_bin(), Duration::from_secs(600)).with_args(all));
    (
        o.end,
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

/// `plan register --in <file>` for `plan`, returning the printed JSON text.
fn plan_register(dir: &Path, store: &Path, name: &str, plan: &Value) -> String {
    let file = dir.join(name);
    std::fs::write(&file, serde_json::to_vec(plan).unwrap()).unwrap();
    let (end, out, err) = axon_loop(store, &["plan", "register", "--in", file.to_str().unwrap()]);
    assert_eq!(end, ProcEnd::Exited(0), "plan register: {out}{err}");
    out
}

/// The `plan_ref` that `plan show` reports for `experiment_id`.
fn shown_plan_ref(store: &Path, experiment_id: &str) -> String {
    let (end, out, err) = axon_loop(store, &["plan", "show", "--experiment", experiment_id]);
    assert_eq!(end, ProcEnd::Exited(0), "plan show: {out}{err}");
    let shown: Value = serde_json::from_str(&out).unwrap();
    shown["plan_ref"].as_str().expect("plan_ref").to_string()
}

#[test]
fn a_profile_names_the_plan_the_real_axon_loop_holds() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store");
    std::fs::create_dir(&store).unwrap();

    // 1. The real `axon-loop` takes a complete pilot document.
    let printed = plan_register(
        dir.path(),
        &store,
        "plan-1.json",
        &pilot_plan("fi-attach-1", 1),
    );
    let printed_value: Value = serde_json::from_str(&printed).unwrap();
    assert_eq!(
        printed_value["unset_fields"],
        json!([]),
        "the pilot document is complete"
    );

    // 2. A profile is built from the two printed values.
    let first = experiment_ref_from_plan_output(&printed).unwrap();
    assert_eq!(first.experiment_id, "fi-attach-1");
    let profile = experiment_profile(&candidate(), &first.to_string()).unwrap();
    assert_eq!(
        profile.axon_experiment_ref,
        format!(
            "{}@{}",
            printed_value["experiment_id"].as_str().unwrap(),
            printed_value["plan_ref"].as_str().unwrap()
        )
    );

    // 3. The id parsed back out of the profile finds the same plan in the store.
    let parsed = ExperimentRef::parse(&profile.axon_experiment_ref).unwrap();
    assert_eq!(
        shown_plan_ref(&store, &parsed.experiment_id),
        parsed.plan_ref.as_str()
    );

    // 4. A second plan gives a different reference, under another id...
    let printed_2 = plan_register(
        dir.path(),
        &store,
        "plan-2.json",
        &pilot_plan("fi-attach-2", 1),
    );
    let second = experiment_ref_from_plan_output(&printed_2).unwrap();
    assert_ne!(second.plan_ref, first.plan_ref);
    let profile_2 = experiment_profile(&candidate(), &second.to_string()).unwrap();
    assert_ne!(profile_2.axon_experiment_ref, profile.axon_experiment_ref);
    assert_ne!(profile_2.doc_ref().unwrap(), profile.doc_ref().unwrap());
    assert_eq!(
        shown_plan_ref(&store, "fi-attach-2"),
        second.plan_ref.as_str()
    );
    assert_eq!(
        shown_plan_ref(&store, "fi-attach-1"),
        first.plan_ref.as_str()
    );

    // ...and under the same id once its content changes: the profile built
    // before the change no longer names the plan the store shows.
    let printed_3 = plan_register(
        dir.path(),
        &store,
        "plan-3.json",
        &pilot_plan("fi-attach-1", 2),
    );
    let third = experiment_ref_from_plan_output(&printed_3).unwrap();
    assert_eq!(third.experiment_id, first.experiment_id);
    assert_ne!(third.plan_ref, first.plan_ref);
    assert_eq!(
        shown_plan_ref(&store, "fi-attach-1"),
        third.plan_ref.as_str()
    );
    assert_ne!(third.to_string(), profile.axon_experiment_ref);

    // An experiment the store does not hold is not shown: the reference is
    // checked by its owner, not by this crate.
    let (end, _, _) = axon_loop(&store, &["plan", "show", "--experiment", "fi-attach-none"]);
    assert_ne!(end, ProcEnd::Exited(0));
}

// ------------------------------------- process test: the attachment (FI-96)

/// Run the built `forge-intel` and return its end, stdout and stderr.
fn forge_intel(args: &[&str]) -> (ProcEnd, String, String) {
    let o = GroupRunner::new().run(
        &ProcRequest::new(env!("CARGO_BIN_EXE_forge-intel"), Duration::from_secs(600))
            .with_args(args.iter().copied()),
    );
    (
        o.end,
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

/// One measured row in the shape `bench run` records: the task passed and was
/// accepted, in `device_ms` milliseconds.
fn measured(task: &str, arm: &str, device_ms: &str) -> Value {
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
        device_ms: Metric::known(device_ms, "ms"),
        peak_memory_bytes: Metric::known("1000", "bytes"),
        model_usage: None,
        limitations: Vec::new(),
    }
    .to_value()
}

/// `forge-intel perf report` over two measured tasks, for `experiment`: the
/// document as the binary printed it (canonical bytes, without the newline).
fn printed_report(dir: &Path, experiment: &str) -> String {
    let run = json!({
        "tasks": ["t0", "t1"],
        "rows": [
            measured("t0", "incumbent", "10"),
            measured("t0", "candidate", "5"),
            measured("t1", "incumbent", "10"),
            measured("t1", "candidate", "5"),
        ],
    });
    let unknown = json!({"value": null, "unknown_reason": "not measured by this test"});
    let comparison = json!({
        "incumbent_arm": "incumbent",
        "candidate_arm": "candidate",
        "incumbent_ref": "strategy:baseline",
        "candidate_ref": "strategy:fixed-1",
        "workload_ref": "workload:two-tasks",
        "baselines": [DIRECT_NATIVE, "incumbent"],
        "lifecycle_costs": {
            "discovery": unknown,
            "compilation": unknown,
            "evaluation": unknown,
            "failed_research": unknown,
            "maintenance": unknown,
        },
    });
    let run_path = dir.join("run.json");
    let comparison_path = dir.join("comparison.json");
    std::fs::write(&run_path, serde_json::to_vec(&run).unwrap()).unwrap();
    std::fs::write(&comparison_path, serde_json::to_vec(&comparison).unwrap()).unwrap();
    let (end, out, err) = forge_intel(&[
        "perf",
        "report",
        run_path.to_str().unwrap(),
        comparison_path.to_str().unwrap(),
        "--experiment-ref",
        experiment,
        "--evidence-ref",
        &evidence_ref(),
    ]);
    assert_eq!(end, ProcEnd::Exited(0), "perf report: {out}{err}");
    out.strip_suffix('\n').expect("a final newline").to_string()
}

/// The request `axon-loop forge attach` reads: Forge's documents embedded
/// whole, under the two values `plan register` printed.
fn attach_request(
    experiment: &ExperimentRef,
    profile: &Value,
    reports: &[Value],
    evidence: &[Value],
) -> Value {
    json!({
        "schema": "axon.loop.forge-attach-request/1",
        "experiment_id": experiment.experiment_id,
        "plan_ref": experiment.plan_ref.as_str(),
        "profile": profile,
        "performance_reports": reports,
        "evidence_payloads": evidence,
    })
}

/// `axon-loop forge attach --in <file>` for `request`: the end, the printed
/// document (null when nothing was printed) and stderr.
fn forge_attach(dir: &Path, store: &Path, name: &str, request: &Value) -> (ProcEnd, Value, String) {
    let file = dir.join(name);
    std::fs::write(&file, serde_json::to_vec(request).unwrap()).unwrap();
    let (end, out, err) = axon_loop(store, &["forge", "attach", "--in", file.to_str().unwrap()]);
    let printed = if out.trim().is_empty() {
        Value::Null
    } else {
        serde_json::from_str(&out).unwrap()
    };
    (end, printed, err)
}

/// `axon-loop forge show --experiment <id>`, which must succeed.
fn forge_show(store: &Path, experiment_id: &str) -> Value {
    let (end, out, err) = axon_loop(store, &["forge", "show", "--experiment", experiment_id]);
    assert_eq!(end, ProcEnd::Exited(0), "forge show: {out}{err}");
    serde_json::from_str(&out).unwrap()
}

/// The whole text `plan show` prints, which an attachment must not change.
fn shown_plan(store: &Path, experiment_id: &str) -> String {
    let (end, out, err) = axon_loop(store, &["plan", "show", "--experiment", experiment_id]);
    assert_eq!(end, ProcEnd::Exited(0), "plan show: {out}{err}");
    out
}

/// The file the store keeps a document in: `<kind dir>/<hex of its ref>.json`.
fn stored_file(store: &Path, kind_dir: &str, reference: &str) -> std::path::PathBuf {
    let hex = reference.strip_prefix("cl22:").expect("a cl22 reference");
    store.join(kind_dir).join(format!("{hex}.json"))
}

#[test]
fn forge_documents_attach_to_the_experiment_the_real_axon_loop_holds() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store");
    std::fs::create_dir(&store).unwrap();

    // 1. The real `axon-loop` registers the experiment; Forge builds its three
    //    documents around the reference that was printed. The performance
    //    report is what the real `forge-intel perf report` prints.
    let printed = plan_register(
        dir.path(),
        &store,
        "plan-1.json",
        &pilot_plan("fi-e2e-1", 1),
    );
    let first = experiment_ref_from_plan_output(&printed).unwrap();
    let profile = experiment_profile(&candidate(), &first.to_string()).unwrap();
    let payload = evidence_payload(&observation(), &evidence_ref()).unwrap();
    let report_text = printed_report(dir.path(), &first.to_string());
    let report = PerformanceReportPayload::parse(&report_text).unwrap();
    assert_eq!(report.axon_experiment_ref, first.to_string());
    let report_ref = document_ref(&report_text).unwrap();
    let plan_shown = shown_plan(&store, "fi-e2e-1");

    // 2. `forge attach` records them. Every reference it prints is the one
    //    Forge computes for the same document: one digest rule on both sides.
    let request = attach_request(
        &first,
        &profile.to_value(),
        &[report.to_value()],
        &[payload.to_value()],
    );
    let (end, attached, err) = forge_attach(dir.path(), &store, "attach-1.json", &request);
    assert_eq!(end, ProcEnd::Exited(0), "forge attach: {err}");
    assert_eq!(attached["schema"], "axon.loop.forge-attach-result/1");
    assert_eq!(attached["recorded_now"], json!(true));
    let entry = &attached["attachment"];
    assert_eq!(entry["experiment_id"], "fi-e2e-1");
    assert_eq!(entry["plan_ref"], first.plan_ref.as_str());
    assert_eq!(entry["profile_ref"], profile.doc_ref().unwrap().as_str());
    assert_eq!(entry["performance_report_refs"], json!([report_ref]));
    assert_eq!(
        entry["evidence_payload_refs"],
        json!([payload.doc_ref().unwrap()])
    );

    // 3. `forge show` reads each document back by that reference, and what it
    //    reads back is the document Forge built: the same typed value and the
    //    same canonical bytes.
    let shown = forge_show(&store, "fi-e2e-1");
    assert_eq!(shown["schema"], "axon.loop.forge-attachments/1");
    assert_eq!(shown["plan_ref"], first.plan_ref.as_str());
    let listed = shown["attachments"].as_array().unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0]["ledger_seq"], attached["ledger_seq"]);
    let back = |document: &Value| axon_canonical::canonical_bytes(document).unwrap();
    let shown_profile = &listed[0]["profile"];
    assert_eq!(shown_profile["ref"], entry["profile_ref"]);
    assert_eq!(
        back(&shown_profile["document"]),
        profile.canonical_bytes().unwrap()
    );
    assert_eq!(
        IntelligenceExperimentProfile::from_value(&shown_profile["document"]).unwrap(),
        profile
    );
    let shown_reports = listed[0]["performance_reports"].as_array().unwrap();
    assert_eq!(shown_reports.len(), 1);
    assert_eq!(shown_reports[0]["ref"], json!(report_ref));
    assert_eq!(back(&shown_reports[0]["document"]), report_text.as_bytes());
    assert_eq!(
        PerformanceReportPayload::from_value(&shown_reports[0]["document"]).unwrap(),
        report
    );
    let shown_evidence = listed[0]["evidence_payloads"].as_array().unwrap();
    assert_eq!(shown_evidence.len(), 1);
    assert_eq!(
        back(&shown_evidence[0]["document"]),
        payload.canonical_bytes().unwrap()
    );
    assert_eq!(
        IntelligenceEvidencePayload::from_value(&shown_evidence[0]["document"]).unwrap(),
        payload
    );

    // 4. The bytes the store keeps are Forge's canonical bytes, named by
    //    their digest; the real `forge-intel` validates each stored file as
    //    its kind and gives it the reference the loop filed it under.
    for (kind, kind_dir, reference, bytes) in [
        (
            ContractKind::IntelligenceExperimentProfile,
            "forge-experiment-profiles",
            profile.doc_ref().unwrap(),
            profile.canonical_bytes().unwrap(),
        ),
        (
            ContractKind::PerformanceReportPayload,
            "forge-performance-reports",
            report_ref.clone(),
            report_text.clone().into_bytes(),
        ),
        (
            ContractKind::IntelligenceEvidencePayload,
            "forge-evidence-payloads",
            payload.doc_ref().unwrap(),
            payload.canonical_bytes().unwrap(),
        ),
    ] {
        let file = stored_file(&store, kind_dir, &reference);
        assert_eq!(std::fs::read(&file).unwrap(), bytes, "{kind_dir}");
        let path = file.to_str().unwrap();
        let (end, out, err) = forge_intel(&["validate", kind.as_str(), path]);
        assert_eq!(end, ProcEnd::Exited(0), "validate {kind_dir}: {out}{err}");
        let (end, out, err) = forge_intel(&["ref", path]);
        assert_eq!(end, ProcEnd::Exited(0), "ref {kind_dir}: {out}{err}");
        let named: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(named["ref"], json!(reference), "{kind_dir}");
    }

    // 5. The attachment changed nothing `plan show` reports, and the same
    //    request again is the entry already made.
    assert_eq!(shown_plan(&store, "fi-e2e-1"), plan_shown);
    let (end, again, err) = forge_attach(dir.path(), &store, "attach-1.json", &request);
    assert_eq!(end, ProcEnd::Exited(0), "forge attach again: {err}");
    assert_eq!(again["recorded_now"], json!(false));
    assert_eq!(again["ledger_seq"], attached["ledger_seq"]);
    assert_eq!(forge_show(&store, "fi-e2e-1"), shown);

    // 6. The owner checks the reference, not this crate. A profile for an
    //    experiment the store does not hold, and a profile that names another
    //    plan than the request's, are refused (exit 4) and nothing is shown.
    let absent = experiment_ref("fi-e2e-none", first.plan_ref.as_str()).unwrap();
    let absent_profile = experiment_profile(&candidate(), &absent.to_string()).unwrap();
    let (end, printed_absent, err) = forge_attach(
        dir.path(),
        &store,
        "attach-absent.json",
        &attach_request(&absent, &absent_profile.to_value(), &[], &[]),
    );
    assert_eq!(end, ProcEnd::Exited(4), "{err}");
    assert_eq!(printed_absent, Value::Null);
    assert!(err.contains("no registered plan fi-e2e-none"), "{err}");
    let elsewhere = experiment_ref("fi-e2e-1", &format!("cl22:{}", hex('a'))).unwrap();
    let elsewhere_profile = experiment_profile(&candidate(), &elsewhere.to_string()).unwrap();
    let (end, _, err) = forge_attach(
        dir.path(),
        &store,
        "attach-elsewhere.json",
        &attach_request(&first, &elsewhere_profile.to_value(), &[], &[]),
    );
    assert_eq!(end, ProcEnd::Exited(4), "{err}");
    assert!(err.contains("profile.axon_experiment_ref"), "{err}");
    assert_eq!(forge_show(&store, "fi-e2e-1"), shown);

    // 7. Once the plan's content changes, the documents built before the
    //    change no longer attach; the entry already made stays under the plan
    //    it named, and a profile built for the new plan is a second entry.
    let printed_2 = plan_register(
        dir.path(),
        &store,
        "plan-2.json",
        &pilot_plan("fi-e2e-1", 2),
    );
    let second = experiment_ref_from_plan_output(&printed_2).unwrap();
    assert_ne!(second.plan_ref, first.plan_ref);
    let (end, _, err) = forge_attach(dir.path(), &store, "attach-1.json", &request);
    assert_eq!(end, ProcEnd::Exited(4), "{err}");
    assert!(err.contains("is not the current plan"), "{err}");
    let profile_2 = experiment_profile(&candidate(), &second.to_string()).unwrap();
    let (end, attached_2, err) = forge_attach(
        dir.path(),
        &store,
        "attach-2.json",
        &attach_request(&second, &profile_2.to_value(), &[], &[]),
    );
    assert_eq!(end, ProcEnd::Exited(0), "forge attach: {err}");
    assert_eq!(attached_2["recorded_now"], json!(true));
    let shown_2 = forge_show(&store, "fi-e2e-1");
    assert_eq!(shown_2["plan_ref"], second.plan_ref.as_str());
    let listed_2 = shown_2["attachments"].as_array().unwrap();
    assert_eq!(listed_2.len(), 2);
    assert_eq!(listed_2[0], listed[0], "the first entry is not rewritten");
    assert_eq!(listed_2[1]["plan_ref"], second.plan_ref.as_str());
    assert_eq!(
        listed_2[1]["profile"]["ref"],
        profile_2.doc_ref().unwrap().as_str()
    );
    assert_eq!(shown_plan_ref(&store, "fi-e2e-1"), second.plan_ref.as_str());
}
