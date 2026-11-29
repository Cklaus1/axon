//! `FabricRunner` as a process runner: a registered check runs under Compute
//! Fabric and the outcome cites the receipt Fabric recorded; everything else
//! is refused without a receipt reference and can never be read as a pass.

mod common;

use std::time::Duration;

use axon_fabric::psv::EvidenceClass as FabricEvidenceClass;
use axon_forge_fabric::{hardware_isolated, FabricEnd, FabricRun, FabricRunner};
use axon_forge_intel::contracts::is_ref;
use axon_forge_intel::proc::{CancelToken, ProcEnd, ProcOutcome, ProcRequest, ProcRunner};
use axon_loop_contracts::{OpaqueRef, ReceiptStatus, ReceiptVerification};
use common::{write_executable, write_registry, Env};
use serde_json::{json, Value};

/// What every refusal must look like to a caller that only sees the outcome:
/// no receipt reference and an end no reader counts as a pass.
fn assert_refused(outcome: &ProcOutcome, needle: &str) {
    assert_eq!(outcome.execution_receipt_ref, None, "{outcome:?}");
    match &outcome.end {
        ProcEnd::SpawnFailed(why) => assert!(why.contains(needle), "{why:?} lacks {needle:?}"),
        other => panic!("a refusal ended as {other:?}"),
    }
    assert!(outcome.stdout.is_empty(), "{outcome:?}");
}

// ------------------------------------------------------------ the receipt

#[test]
fn a_registered_check_runs_under_fabric_and_cites_the_recorded_receipt() {
    let env = Env::new();
    let runner = FabricRunner::new(env.config("forge-pass"));
    let run: FabricRun = runner.run_recorded(&env.request("t_ok"));

    assert_eq!(run.end, FabricEnd::Passed);
    assert_eq!(run.outcome.end, ProcEnd::Exited(0));
    assert_eq!(run.operation_id.as_deref(), Some("forge-pass-1"));
    assert_eq!(env.spawn_count(), 1, "Fabric ran the registered executable");
    assert_eq!(env.launch_records(), 1);

    // The reference is the content reference of the receipt in Fabric's
    // journal, which this test reads back itself.
    let (recorded, reference) = env.recorded_receipt("forge-pass-1");
    assert_eq!(
        run.outcome.execution_receipt_ref.as_deref(),
        Some(reference.as_str())
    );
    assert!(is_ref(&reference), "{reference}");
    assert_eq!(recorded.status, ReceiptStatus::Completed);
    assert_eq!(recorded.verification, ReceiptVerification::Passed);
    assert_eq!(recorded.operation_id.as_str(), "forge-pass-1");
    assert_eq!(recorded.task_id.as_str(), "task-1");
    assert_eq!(recorded.trial_id.as_str(), "trial-1");
    assert_eq!(
        recorded.backend_profile_ref.as_str(),
        "process_scoped/local-interpreter"
    );
    // Fabric's own label for a local run. The adapter reports it; it does not
    // read it as anything stronger.
    assert_eq!(
        FabricEvidenceClass::of_receipt(&recorded),
        Some(FabricEvidenceClass::Development)
    );
    let submission = run.submission.expect("Fabric answered");
    assert_eq!(submission.receipt, recorded);
    assert!(!submission.replayed);

    // What the trait's other slots hold.
    let report: Value = serde_json::from_slice(&run.outcome.stdout).unwrap();
    assert_eq!(report["passed"], json!(["t_ok"]), "{report}");
    assert_eq!(report["failed"], json!([]), "{report}");
    assert_eq!(run.outcome.process_group, None);
    assert!(run.outcome.survivors.is_empty());
    assert!(run.outcome.elapsed > Duration::ZERO);
}

#[test]
fn the_trait_method_returns_the_same_outcome() {
    let env = Env::new();
    let runner = FabricRunner::new(env.config("forge-dyn"));
    let dynamic: &dyn ProcRunner = &runner;
    let outcome = dynamic.run(&env.request("t_ok"));
    assert_eq!(outcome.end, ProcEnd::Exited(0));
    let (_, reference) = env.recorded_receipt("forge-dyn-1");
    assert_eq!(outcome.execution_receipt_ref, Some(reference));
}

#[test]
fn a_violated_check_is_a_fail_with_its_receipt() {
    let env = Env::new();
    let runner = FabricRunner::new(env.config("forge-fail"));
    let run = runner.run_recorded(&env.request("t_bad"));

    assert_eq!(run.end, FabricEnd::Failed);
    assert!(
        matches!(run.outcome.end, ProcEnd::Exited(code) if code != 0),
        "{:?}",
        run.outcome.end
    );
    let (recorded, reference) = env.recorded_receipt("forge-fail-1");
    assert_eq!(recorded.verification, ReceiptVerification::Failed);
    assert_eq!(run.outcome.execution_receipt_ref, Some(reference));
}

#[test]
fn every_run_is_a_new_operation_with_its_own_receipt() {
    let env = Env::new();
    let runner = FabricRunner::new(env.config("forge-seq"));
    let first = runner.run(&env.request("t_ok"));
    let second = runner.run(&env.request("t_ok"));
    assert_eq!(first.end, ProcEnd::Exited(0));
    assert_eq!(second.end, ProcEnd::Exited(0));
    assert_eq!(
        env.spawn_count(),
        2,
        "the second run executed, not replayed"
    );
    assert_eq!(
        first.execution_receipt_ref,
        Some(env.recorded_receipt("forge-seq-1").1)
    );
    assert_eq!(
        second.execution_receipt_ref,
        Some(env.recorded_receipt("forge-seq-2").1)
    );
    assert_ne!(first.execution_receipt_ref, second.execution_receipt_ref);
}

#[test]
fn a_timeout_under_fabric_is_a_timeout_and_never_a_pass() {
    let env = Env::new();
    // A registered executable that never answers.
    let slow = env.root().join("axon-slow.sh");
    write_executable(
        &slow,
        format!(
            "#!/bin/sh\necho start >> '{}'\nexec sleep 300\n",
            env.spawns.display()
        ),
        0o755,
    );
    write_registry(&env.registry, &slow);
    let runner = FabricRunner::new(env.config("forge-slow"));
    let request = ProcRequest::new(&slow, Duration::from_millis(300))
        .with_args(["f.ax", "t_ok"])
        .in_dir(&env.ws);
    let run = runner.run_recorded(&request);

    assert_eq!(run.end, FabricEnd::TimedOut);
    assert_eq!(run.outcome.end, ProcEnd::TimedOut);
    assert_eq!(env.spawn_count(), 1);
    // The run happened, so its receipt is cited; it states a timeout.
    let (recorded, reference) = env.recorded_receipt("forge-slow-1");
    assert_eq!(recorded.status, ReceiptStatus::TimedOut);
    assert_ne!(recorded.verification, ReceiptVerification::Passed);
    assert_eq!(run.outcome.execution_receipt_ref, Some(reference));
    assert!(
        run.outcome.elapsed < Duration::from_secs(60),
        "the request's deadline, not the configured ceiling, bounded the run: {:?}",
        run.outcome.elapsed
    );
}

#[test]
fn the_configured_wall_limit_is_a_ceiling_on_the_request_deadline() {
    let env = Env::new();
    let slow = env.root().join("axon-slow.sh");
    write_executable(&slow, "#!/bin/sh\nexec sleep 300\n", 0o755);
    write_registry(&env.registry, &slow);
    let mut config = env.config("forge-ceiling");
    config.limits.wall_time_ms = 300;
    let runner = FabricRunner::new(config);
    // The request asks for an hour; the operator's ceiling is 300 ms.
    let request = ProcRequest::new(&slow, Duration::from_secs(3600))
        .with_args(["f.ax", "t_ok"])
        .in_dir(&env.ws);
    let outcome = runner.run(&request);
    assert_eq!(outcome.end, ProcEnd::TimedOut);
    assert!(outcome.elapsed < Duration::from_secs(60), "{outcome:?}");
}

// --------------------------------------------------- refused by the adapter

#[test]
fn a_program_that_is_not_the_registered_check_is_refused_and_never_spawned() {
    let env = Env::new();
    // A real executable that would leave a marker if anything ran it.
    let marker = env.root().join("ran.marker");
    let rogue = env.root().join("rogue.sh");
    write_executable(
        &rogue,
        format!("#!/bin/sh\necho ran > '{}'\nexit 0\n", marker.display()),
        0o755,
    );
    let runner = FabricRunner::new(env.config("forge-rogue"));
    let request = ProcRequest::new(&rogue, Duration::from_secs(10))
        .with_args(["f.ax", "t_ok"])
        .in_dir(&env.ws);
    let run = runner.run_recorded(&request);

    assert!(
        matches!(run.end, FabricEnd::NotSubmitted { .. }),
        "{:?}",
        run.end
    );
    assert_refused(&run.outcome, "is not the registered check");
    assert_eq!(run.operation_id, None);
    assert!(!marker.exists(), "the program ran as a plain child process");
    assert_eq!(env.spawn_count(), 0);
    assert!(!env.journal.exists(), "nothing reached Fabric");

    // The interpreter the wrapper runs is not the registered file either.
    let direct = ProcRequest::new(common::axon_bin(), Duration::from_secs(10))
        .with_args(["f.ax", "t_ok"])
        .in_dir(&env.ws);
    assert_refused(&runner.run(&direct), "is not the registered check");
    // Nor is a different spelling of the registered path.
    let spelled = ProcRequest::new(
        env.root().join("ws").join("..").join("axon-counting.sh"),
        Duration::from_secs(10),
    )
    .with_args(["f.ax", "t_ok"])
    .in_dir(&env.ws);
    assert_refused(&runner.run(&spelled), "is not the registered check");
    assert_eq!(env.spawn_count(), 0);
}

#[test]
fn a_check_id_the_registry_does_not_hold_is_refused() {
    let env = Env::new();
    let mut config = env.config("forge-noid");
    config.check_id = "axon-test-absent".into();
    let runner = FabricRunner::new(config);
    let run = runner.run_recorded(&env.request("t_ok"));
    assert!(
        matches!(run.end, FabricEnd::NotSubmitted { .. }),
        "{:?}",
        run.end
    );
    assert_refused(&run.outcome, "not registered");
    assert_eq!(env.spawn_count(), 0);
    assert!(!env.journal.exists());
}

#[test]
fn a_request_fabric_cannot_carry_is_refused_not_trimmed() {
    let env = Env::new();
    let runner = FabricRunner::new(env.config("forge-shape"));
    let base = env.request("t_ok");

    let mut with_env = base.clone();
    with_env.env_set = vec![("AXON_ALLOWED_EFFECTS".into(), "*".into())];
    assert_refused(&runner.run(&with_env), "environment");

    let mut with_removal = base.clone();
    with_removal.env_remove = vec!["AXON_ALLOWED_EFFECTS".into()];
    assert_refused(&runner.run(&with_removal), "environment");

    let mut with_stdin = base.clone();
    with_stdin.stdin = Some(b"input".to_vec());
    assert_refused(&runner.run(&with_stdin), "standard input");

    let no_args = ProcRequest::new(&env.exe, Duration::from_secs(10)).in_dir(&env.ws);
    assert_refused(&runner.run(&no_args), "[file] or [file, filter]");
    let three = base.clone().with_args(["f.ax", "t_ok", "--extra"]);
    assert_refused(&runner.run(&three), "[file] or [file, filter]");

    // The file is data inside the workspace: never a path out of it.
    let escaping = base.clone().with_args(["../ws/f.ax", "t_ok"]);
    assert_refused(&runner.run(&escaping), "plain relative path");
    let absolute = base
        .clone()
        .with_args([env.ws.join("f.ax").display().to_string()]);
    assert_refused(&runner.run(&absolute), "plain relative path");
    let absent = base.clone().with_args(["absent.ax", "t_ok"]);
    assert_refused(&runner.run(&absent), "absent.ax");

    // An operator suite needs a published WorkspaceVersion reference, which a
    // process request cannot carry.
    let suite = base.clone().with_args(["check:acceptance", "t_ok"]);
    assert_refused(&runner.run(&suite), "check:");

    assert_eq!(env.spawn_count(), 0);
    assert!(!env.journal.exists(), "none of these reached Fabric");
}

#[test]
fn a_cancelled_request_is_not_submitted() {
    let env = Env::new();
    let runner = FabricRunner::new(env.config("forge-cancel"));
    let token = CancelToken::new();
    token.cancel();
    let mut request = env.request("t_ok");
    request.cancel = Some(token);
    let run = runner.run_recorded(&request);
    assert_eq!(run.end, FabricEnd::Cancelled);
    assert_eq!(run.outcome.end, ProcEnd::Cancelled);
    assert_eq!(run.outcome.execution_receipt_ref, None);
    assert_eq!(env.spawn_count(), 0);
    assert!(!env.journal.exists());
}

// ------------------------------------------------------- refused by Fabric

/// The `kind` Fabric gave its refusal, or a panic naming what came instead.
fn fabric_refusal(run: &FabricRun) -> &'static str {
    match &run.end {
        FabricEnd::Refused { kind, .. } => kind,
        other => panic!("expected a Fabric refusal, got {other:?}"),
    }
}

#[test]
fn a_backend_fabric_reports_as_not_eligible_is_refused_without_a_receipt_ref() {
    let env = Env::new();
    let mut config = env.config("forge-iso");
    // Hardware isolation on Linux: this configuration offers no such backend
    // (`linux: None`), and Fabric never falls back to another one.
    config.required.hardware_isolation = true;
    config.required.os = axon_loop_contracts::Os::Linux;
    let runner = FabricRunner::new(config);
    let run = runner.run_recorded(&env.request("t_ok"));

    match &run.end {
        FabricEnd::NoVerdict { status, reason } => {
            assert_eq!(*status, ReceiptStatus::Unsupported);
            assert!(!reason.is_empty());
        }
        other => panic!("{other:?}"),
    }
    assert_refused(&run.outcome, "unsupported");
    assert_eq!(env.spawn_count(), 0);
    assert_eq!(env.launch_records(), 0);
    // Fabric journalled its refusal. That record is not an execution receipt,
    // and the outcome does not cite it.
    let (recorded, _) = env.recorded_receipt("forge-iso-1");
    assert_eq!(recorded.status, ReceiptStatus::Unsupported);
}

#[test]
fn a_job_kind_and_engine_fabric_does_not_offer_is_refused() {
    let env = Env::new();
    let mut config = env.config("forge-engine");
    config.required.engine = axon_loop_contracts::Engine::NativeProcess;
    let runner = FabricRunner::new(config);
    let run = runner.run_recorded(&env.request("t_ok"));
    assert!(
        matches!(
            run.end,
            FabricEnd::NoVerdict {
                status: ReceiptStatus::Unsupported,
                ..
            }
        ),
        "{:?}",
        run.end
    );
    assert_refused(&run.outcome, "unsupported");
    assert_eq!(env.spawn_count(), 0);
}

#[test]
fn a_missing_or_foreign_or_stale_grant_is_refused() {
    let env = Env::new();

    let mut absent = env.config("forge-nogrant");
    absent.grant_ref = "grant:absent".into();
    let run = FabricRunner::new(absent).run_recorded(&env.request("t_ok"));
    assert_eq!(fabric_refusal(&run), "unauthorized");
    assert_refused(&run.outcome, "unauthorized");

    // A grant the registry binds to another principal.
    let mut foreign = env.config("forge-foreign");
    foreign.grant_ref = "grant:other".into();
    let run = FabricRunner::new(foreign).run_recorded(&env.request("t_ok"));
    assert_eq!(fabric_refusal(&run), "unauthorized");
    assert_refused(&run.outcome, "unauthorized");

    // A grant file edited after the registry pinned it.
    let stale = env.config("forge-stalegrant");
    let grant_file = env
        .grant_registry
        .parent()
        .unwrap()
        .join("grant_test.axgrant");
    let edited = std::fs::read_to_string(&grant_file)
        .unwrap()
        .replace("cost_micro = 1000", "cost_micro = 999999");
    std::fs::write(&grant_file, edited).unwrap();
    let run = FabricRunner::new(stale).run_recorded(&env.request("t_ok"));
    assert_eq!(fabric_refusal(&run), "unauthorized");
    assert_refused(&run.outcome, "unauthorized");

    assert_eq!(env.spawn_count(), 0);
    assert_eq!(env.launch_records(), 0);
}

#[test]
fn a_stale_or_missing_authority_epoch_is_refused() {
    let env = Env::new();
    // The caller was authorized at epoch 0; the store has moved on.
    let stale = env.config("forge-stale");
    assert_eq!(env.bump_epoch(), 1);
    let run = FabricRunner::new(stale).run_recorded(&env.request("t_ok"));
    assert_eq!(fabric_refusal(&run), "stale_epoch");
    assert_refused(&run.outcome, "stale_epoch");

    // An epoch the store has not reached.
    let mut ahead = env.config("forge-ahead");
    ahead.submit.expected_epoch = axon_loop_contracts::AuthorityEpoch::new(7).unwrap();
    let run = FabricRunner::new(ahead).run_recorded(&env.request("t_ok"));
    assert_eq!(fabric_refusal(&run), "stale_epoch");
    assert_refused(&run.outcome, "stale_epoch");

    // No authority store at all: an absent store is not epoch 0.
    let mut missing = env.config("forge-nostore");
    missing.submit.epoch = axon_fabric::EpochSource::LoopStore {
        store: env.root().join("no-such-store"),
        scope: common::scope(),
    };
    let run = FabricRunner::new(missing).run_recorded(&env.request("t_ok"));
    assert_eq!(fabric_refusal(&run), "stale_epoch");
    assert_refused(&run.outcome, "stale_epoch");

    assert_eq!(env.spawn_count(), 0);
    assert_eq!(env.launch_records(), 0);

    // The same request under the current epoch runs.
    let mut current = env.config("forge-current");
    current.submit.expected_epoch = axon_loop_contracts::AuthorityEpoch::new(1).unwrap();
    let outcome = FabricRunner::new(current).run(&env.request("t_ok"));
    assert_eq!(outcome.end, ProcEnd::Exited(0));
    assert!(outcome.execution_receipt_ref.is_some());
}

#[test]
fn a_registered_executable_whose_bytes_changed_is_refused() {
    let env = Env::new();
    // The configuration pins the registered bytes; the file changes afterwards.
    let config = env.config("forge-drift");
    let marker = env.root().join("ran.marker");
    write_executable(
        &env.exe,
        format!("#!/bin/sh\necho ran > '{}'\nexit 0\n", marker.display()),
        0o755,
    );
    let run = FabricRunner::new(config).run_recorded(&env.request("t_ok"));
    assert_eq!(run.outcome.execution_receipt_ref, None, "{run:?}");
    assert!(
        matches!(run.outcome.end, ProcEnd::SpawnFailed(_)),
        "{:?}",
        run.outcome.end
    );
    assert!(!marker.exists(), "the changed file was executed");
}

#[test]
fn an_all_zero_policy_digest_is_refused_by_fabric() {
    let env = Env::new();
    let mut config = env.config("forge-policy");
    config.policy_digest = format!("acf1:{}", "0".repeat(64));
    let run = FabricRunner::new(config).run_recorded(&env.request("t_ok"));
    assert_eq!(fabric_refusal(&run), "malformed");
    assert_refused(&run.outcome, "malformed");
    assert_eq!(env.spawn_count(), 0);
}

#[test]
fn a_replayed_operation_is_not_a_run_and_carries_no_receipt_ref() {
    let env = Env::new();
    // Two runners under one operation prefix against one journal: the second
    // runner's first operation id is already recorded.
    let first = FabricRunner::new(env.config("forge-replay")).run(&env.request("t_ok"));
    assert_eq!(first.end, ProcEnd::Exited(0));
    assert!(first.execution_receipt_ref.is_some());

    let run = FabricRunner::new(env.config("forge-replay")).run_recorded(&env.request("t_ok"));
    assert!(
        matches!(run.end, FabricEnd::NoVerdict { .. }),
        "{:?}",
        run.end
    );
    assert_refused(&run.outcome, "already recorded");
    assert!(run.submission.expect("Fabric answered").replayed);
    assert_eq!(
        env.spawn_count(),
        1,
        "the recorded operation was not re-run"
    );

    // The same operation id with a different request is a conflict.
    let run = FabricRunner::new(env.config("forge-replay")).run_recorded(&env.request("t_bad"));
    assert_eq!(fabric_refusal(&run), "conflict");
    assert_refused(&run.outcome, "conflict");
    assert_eq!(env.spawn_count(), 1);
}

#[test]
fn a_candidate_file_that_does_not_compile_is_never_a_pass() {
    let env = Env::new();
    std::fs::write(env.ws.join("f.ax"), "fn broken( {\n").unwrap();
    let run = FabricRunner::new(env.config("forge-syntax")).run_recorded(&env.request("t_ok"));
    assert_ne!(run.end, FabricEnd::Passed);
    assert_ne!(run.outcome.end, ProcEnd::Exited(0));
}

// ------------------------------------------------------ hardware isolation

/// A run counts as hardware-isolated only when the configuration required it
/// and the receipt names a Fabric backend that is. The request alone is not
/// enough, and neither is the receipt alone.
#[test]
fn hardware_isolation_needs_the_requirement_and_the_receipt_to_agree() {
    let env = Env::new();
    let run = FabricRunner::new(env.config("forge-isolation")).run_recorded(&env.request("t_ok"));
    assert_eq!(run.end, FabricEnd::Passed);
    // The one backend these tests reach isolates nothing.
    assert!(!run.hardware_isolated);
    let local = run.submission.expect("Fabric answered").receipt;
    assert_eq!(
        local.backend_profile_ref.as_str(),
        axon_fabric::backend::LOCAL_INTERPRETER.id
    );

    let mut required = env.config("unused").required;
    assert!(!required.hardware_isolation);
    assert!(!hardware_isolated(&required, &local));
    // The requirement alone, with the receipt of the local backend.
    required.hardware_isolation = true;
    assert!(!hardware_isolated(&required, &local));

    // The rule's other inputs. No isolated backend ran on this host: these
    // receipts are the local one with the profile name replaced, used only as
    // input to the rule.
    let named = |profile: &str| {
        let mut receipt = local.clone();
        receipt.backend_profile_ref = OpaqueRef::new(profile).unwrap();
        receipt
    };
    for profile in axon_fabric::backend::ALL {
        let receipt = named(profile.id);
        assert_eq!(
            hardware_isolated(&required, &receipt),
            profile.hardware_isolation,
            "{}",
            profile.id
        );
        // The receipt alone, without the requirement.
        required.hardware_isolation = false;
        assert!(!hardware_isolated(&required, &receipt), "{}", profile.id);
        required.hardware_isolation = true;
    }
    assert!(hardware_isolated(
        &required,
        &named(axon_fabric::backend::LINUX_MICROVM_PROTECTED.id)
    ));
    // A profile Fabric does not list, and the names Fabric writes on a
    // receipt that had no backend, are not isolated.
    for unknown in [
        "none",
        "journal",
        "kvm_microvm",
        "linux-microvm-protected-2",
    ] {
        assert!(!hardware_isolated(&required, &named(unknown)), "{unknown}");
    }
}

/// A refusal carries no isolation statement, even when isolation was
/// required.
#[test]
fn a_refused_run_is_never_hardware_isolated() {
    let env = Env::new();
    let mut config = env.config("forge-iso-refused");
    config.required.hardware_isolation = true;
    config.required.os = axon_loop_contracts::Os::Linux;
    let run = FabricRunner::new(config).run_recorded(&env.request("t_ok"));
    assert_refused(&run.outcome, "unsupported");
    assert!(!run.hardware_isolated);
    assert!(!run.check_outcome().execution_hardware_isolated);

    let not_submitted = FabricRunner::new(env.config("forge-iso-none"))
        .run_recorded(&ProcRequest::new("/bin/true", Duration::from_secs(5)).with_args(["f.ax"]));
    assert!(matches!(not_submitted.end, FabricEnd::NotSubmitted { .. }));
    assert!(!not_submitted.hardware_isolated);
}
