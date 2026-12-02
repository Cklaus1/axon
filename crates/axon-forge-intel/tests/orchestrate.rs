//! Tests for Cortex Wave multi-wave orchestration (`orchestrate`), the exact
//! calculator ForgePrimitive (`forge.intel.exact_calculator@1`), and the
//! differential comparator ForgePrimitive (`forge.intel.differential_comparator@1`).

use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axon_forge_intel::contracts::{
    ExecutionStatus, IntelligenceStrategyProfile, StrategyBounds, StrategyKind, Termination, Wave,
    WaveAction,
};
use axon_forge_intel::primitive::{
    Applicability, Context, DifferentialComparator, ExactCalculator, ForgePrimitive, Table,
    TypedValue,
};
use axon_forge_intel::orchestrate::{
    orchestrate, BranchExecutor, BranchOracle, BranchOutput, BranchRequest, OrchestrationConfig,
};
use axon_forge_intel::proc::CancelToken;
use axon_forge_intel::verify::ConsensusOutcome;

// --------------------------------------------------- ExactCalculator ForgePrimitive

#[test]
fn exact_calculator_evaluates_rationals_decimals_and_functions_without_floats() {
    let table = Table::builtin().unwrap();
    let calc = table.lookup("forge.intel.exact_calculator@1").unwrap();
    let ctx = Context::within(Duration::from_secs(5));
    let cancel = CancelToken::new();

    let eval = |expr: &str| {
        let mut rec = BTreeMap::new();
        rec.insert("expression".into(), TypedValue::Text(expr.into()));
        calc.execute(&TypedValue::Record(rec), &ctx, &cancel)
    };

    // Classic float trap: 0.1 + 0.2 == 3/10 == 0.3 exactly.
    let r = eval("0.1 + 0.2");
    assert_eq!(r.status, ExecutionStatus::Success);
    let TypedValue::Record(out) = r.output.unwrap() else {
        panic!("expected record");
    };
    assert_eq!(out["rational"], TypedValue::Text("3/10".into()));
    assert_eq!(out["decimal"], TypedValue::Text("0.3".into()));
    assert_eq!(out["integer"], TypedValue::Boolean(false));

    // Non-terminating rational: decimal is null (never rounded!).
    let r = eval("1 / 3");
    assert_eq!(r.status, ExecutionStatus::Success);
    let TypedValue::Record(out) = r.output.unwrap() else {
        panic!("expected record");
    };
    assert_eq!(out["rational"], TypedValue::Text("1/3".into()));
    assert_eq!(out["decimal"], TypedValue::Null);

    // Powers & functions: gcd(48, 18) + lcm(4, 6) + 2^10 - abs(-5) == 6 + 12 + 1024 - 5 == 1037
    let r = eval("gcd(48, 18) + lcm(4, 6) + 2^10 - abs(-5)");
    assert_eq!(r.status, ExecutionStatus::Success);
    let TypedValue::Record(out) = r.output.unwrap() else {
        panic!("expected record");
    };
    assert_eq!(out["rational"], TypedValue::Text("1037".into()));
    assert_eq!(out["integer"], TypedValue::Boolean(true));

    // Division by zero returns ERROR with no output.
    let r = eval("7 / (3 - 3)");
    assert_eq!(r.status, ExecutionStatus::Error);
    assert!(r.output.is_none());

    // Unsupported syntax returns UNSUPPORTED.
    let mut bad = BTreeMap::new();
    bad.insert("expression".into(), TypedValue::Text("sin(1)".into()));
    assert_eq!(
        calc.supports(&TypedValue::Record(bad.clone()), &ctx),
        Applicability::Unsupported
    );
    let r = calc.execute(&TypedValue::Record(bad), &ctx, &cancel);
    assert_eq!(r.status, ExecutionStatus::Unsupported);
    assert!(ExactCalculator::new().is_ok());
}

// --------------------------------------------------- DifferentialComparator ForgePrimitive

fn cand_val(
    name: &str,
    patch_lines: i64,
    trusted: &[(&str, bool)],
    generated: &[(&str, bool)],
    fps: &[(&str, &str)],
) -> TypedValue {
    let mut rec = BTreeMap::new();
    rec.insert("candidate_ref".into(), TypedValue::Text(name.into()));
    rec.insert("patch_lines".into(), TypedValue::Integer(patch_lines));
    rec.insert(
        "trusted_results".into(),
        TypedValue::Record(
            trusted
                .iter()
                .map(|(k, v)| ((*k).into(), TypedValue::Boolean(*v)))
                .collect(),
        ),
    );
    rec.insert(
        "generated_results".into(),
        TypedValue::Record(
            generated
                .iter()
                .map(|(k, v)| ((*k).into(), TypedValue::Boolean(*v)))
                .collect(),
        ),
    );
    rec.insert(
        "fingerprints".into(),
        TypedValue::Record(
            fps.iter()
                .map(|(k, v)| ((*k).into(), TypedValue::Text((*v).into())))
                .collect(),
        ),
    );
    TypedValue::Record(rec)
}

#[test]
fn differential_comparator_quarantines_suspicious_generated_tests_and_preserves_trusted_gates() {
    let comp = DifferentialComparator::new().unwrap();
    let ctx = Context::within(Duration::from_secs(5));
    let cancel = CancelToken::new();

    // c1 & c2 pass all trusted tests and share behavioral fingerprint; c2 has smaller patch.
    // g_bad fails ALL candidates -> quarantined!
    // c3 fails a trusted test -> never ranked above c1/c2 even if it passed generated tests.
    let mut input = BTreeMap::new();
    input.insert(
        "candidates".into(),
        TypedValue::List(vec![
            cand_val(
                "cand:c1",
                12,
                &[("t1", true), ("t2", true)],
                &[("g_ok", true), ("g_bad", false)],
                &[("in1", "42"), ("in2", "99")],
            ),
            cand_val(
                "cand:c2",
                5,
                &[("t1", true), ("t2", true)],
                &[("g_ok", true), ("g_bad", false)],
                &[("in1", "42"), ("in2", "99")],
            ),
            cand_val(
                "cand:c3",
                2,
                &[("t1", true), ("t2", false)],
                &[("g_ok", true), ("g_bad", false)],
                &[("in1", "42"), ("in2", "0")],
            ),
        ]),
    );

    let res = comp.execute(&TypedValue::Record(input), &ctx, &cancel);
    assert_eq!(res.status, ExecutionStatus::Success);
    let TypedValue::Record(out) = res.output.unwrap() else {
        panic!("expected record");
    };
    assert_eq!(out["best_candidate_ref"], TypedValue::Text("cand:c2".into()));
    assert_eq!(
        out["quarantined_tests"],
        TypedValue::List(vec![TypedValue::Text("g_bad".into())])
    );
    let TypedValue::List(clusters) = &out["clusters"] else {
        panic!("expected clusters");
    };
    // c1 & c2 share one behavioral cluster; c3 is in its own cluster.
    assert_eq!(clusters.len(), 2);

    // If NO candidate passes all trusted tests, best_candidate_ref is null and NOTHING is quarantined.
    let mut all_fail = BTreeMap::new();
    all_fail.insert(
        "candidates".into(),
        TypedValue::List(vec![
            cand_val("cand:a", 3, &[("t1", false)], &[("g1", false)], &[]),
            cand_val("cand:b", 4, &[("t1", false)], &[("g1", false)], &[]),
        ]),
    );
    let res = comp.execute(&TypedValue::Record(all_fail), &ctx, &cancel);
    let TypedValue::Record(out) = res.output.unwrap() else {
        panic!("expected record");
    };
    assert_eq!(out["best_candidate_ref"], TypedValue::Null);
    assert_eq!(out["quarantined_tests"], TypedValue::List(vec![]));
}

// --------------------------------------------------- Cortex Wave Multi-Wave Orchestrator

fn standard_strategy() -> IntelligenceStrategyProfile {
    IntelligenceStrategyProfile {
        strategy_ref: "strategy:cortex-wave-v2".into(),
        kind: StrategyKind::Repair,
        bounds: StrategyBounds {
            max_depth: 2,
            max_concurrent_children: 4,
            max_iterations: 12,
            max_retries: 2,
        },
        waves: vec![
            Wave {
                wave: 0,
                action: WaveAction::FastPath,
                max_fan_out: Some(1),
                verification_plan_ref: Some("plan:fast".into()),
            },
            Wave {
                wave: 1,
                action: WaveAction::IndependentMethods,
                max_fan_out: Some(4),
                verification_plan_ref: Some("plan:diverse".into()),
            },
            Wave {
                wave: 2,
                action: WaveAction::FreshContextRetry,
                max_fan_out: Some(1),
                verification_plan_ref: Some("plan:retry".into()),
            },
            Wave {
                wave: 3,
                action: WaveAction::StrongerExecutor,
                max_fan_out: Some(1),
                verification_plan_ref: Some("plan:strong".into()),
            },
            Wave {
                wave: 4,
                action: WaveAction::ReturnInconclusive,
                max_fan_out: None,
                verification_plan_ref: None,
            },
        ],
        termination: vec![
            Termination::RepeatedToolError,
            Termination::BudgetExhausted,
            Termination::CyclingState,
            Termination::Deadline,
        ],
        mandatory_obligation_refs: vec!["ob:pinned-tests".into()],
    }
}

struct FnExec<F>(F);
impl<F> BranchExecutor for FnExec<F>
where
    F: Fn(&BranchRequest, &CancelToken) -> BranchOutput,
{
    fn run_branch(&self, request: &BranchRequest, cancel: &CancelToken) -> BranchOutput {
        (self.0)(request, cancel)
    }
}

fn plain_out(answer: Option<&str>, oracle: Option<BranchOracle>, cost: u64) -> BranchOutput {
    BranchOutput {
        answer: answer.map(str::to_string),
        artifact_hash: None,
        execution_status: ExecutionStatus::Success,
        mechanical: true,
        oracle,
        tool_error: false,
        error_class: None,
        verified_facts: Vec::new(),
        rejected_hypothesis: None,
        counterexample: None,
        tokens_used: Some(100),
        reasoning_tokens_used: Some(40),
        reasoning_budget_exceeded: false,
        cost_units: cost,
    }
}

#[test]
fn wave0_fast_path_accepts_immediately_when_independent_oracle_passes() {
    let profile = standard_strategy();
    let cfg = OrchestrationConfig::default();
    let exec = FnExec(|req: &BranchRequest, _: &CancelToken| {
        assert_eq!(req.wave, 0);
        plain_out(
            Some("42"),
            Some(BranchOracle {
                oracle_ref: "oracle:exact_calc".into(),
                pass: true,
                independent_of: vec!["42".into()],
                independent_of_methods: vec![req.method.clone()],
            }),
            1,
        )
    });

    let report = orchestrate(&profile, &cfg, &exec, &CancelToken::new()).unwrap();
    assert!(matches!(report.outcome, ConsensusOutcome::Resolved { .. }));
    assert_eq!(report.winner.as_deref(), Some("42"));
    assert_eq!(report.waves_executed.len(), 1);
    assert_eq!(report.branches_executed, 1);
    assert_eq!(report.total_tokens, Some(100));
}

#[test]
fn wave1_early_consensus_cancels_remaining_sibling_branches() {
    let profile = standard_strategy();
    let cfg = OrchestrationConfig {
        quorum: NonZeroU32::new(2).unwrap(),
        ..OrchestrationConfig::default()
    };
    let calls = AtomicUsize::new(0);
    let exec = FnExec(|req: &BranchRequest, _: &CancelToken| {
        calls.fetch_add(1, Ordering::SeqCst);
        match req.wave {
            // Wave 0 fast path fails verification.
            0 => BranchOutput {
                answer: Some("wrong".into()),
                artifact_hash: None,
                execution_status: ExecutionStatus::Success,
                mechanical: true,
                oracle: Some(BranchOracle {
                    oracle_ref: "oracle:pinned".into(),
                    pass: false,
                    independent_of: vec!["wrong".into()],
                    independent_of_methods: vec![req.method.clone()],
                }),
                tool_error: false,
                error_class: Some("test_failure".into()),
                verified_facts: vec!["t_edge failed".into()],
                rejected_hypothesis: Some("naive off-by-one".into()),
                counterexample: None,
                tokens_used: Some(50),
                reasoning_tokens_used: None,
                reasoning_budget_exceeded: false,
                cost_units: 1,
            },
            // Wave 1 branches 0 and 1 agree via two distinct methods (`direct`, `symbolic`).
            // Branches 2 and 3 MUST be cancelled without executing!
            1 => plain_out(Some("fixed"), None, 2),
            _ => panic!("should have stopped at wave 1"),
        }
    });

    let report = orchestrate(&profile, &cfg, &exec, &CancelToken::new()).unwrap();
    assert_eq!(
        report.outcome,
        ConsensusOutcome::Agreed {
            candidate: "fixed".into()
        }
    );
    assert_eq!(report.winner.as_deref(), Some("fixed"));
    // 1 fast_path + 2 independent_methods = 3 executed; 2 sibling branches cancelled!
    assert_eq!(report.branches_executed, 3);
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    assert_eq!(report.cancelled_runs.len(), 2);
    assert_eq!(report.waves_executed.len(), 2);
    assert_eq!(report.failure_graveyard.len(), 1);
    assert_eq!(report.failure_graveyard[0].error_class, "test_failure");
}

#[test]
fn fresh_context_retry_receives_compact_failure_dossier_and_recovers() {
    let profile = standard_strategy();
    let cfg = OrchestrationConfig::default();
    let exec = FnExec(|req: &BranchRequest, _: &CancelToken| match req.wave {
        0 => BranchOutput {
            answer: None,
            artifact_hash: None,
            execution_status: ExecutionStatus::Error,
            mechanical: false,
            oracle: None,
            tool_error: false,
            error_class: Some("compile_error".into()),
            verified_facts: vec!["missing import foo".into()],
            rejected_hypothesis: Some("edit bar.rs".into()),
            counterexample: None,
            tokens_used: Some(40),
            reasoning_tokens_used: None,
            reasoning_budget_exceeded: false,
            cost_units: 1,
        },
        1 => BranchOutput {
            answer: Some(format!("cand_{}", req.branch_index)),
            artifact_hash: None,
            execution_status: ExecutionStatus::Success,
            mechanical: true,
            oracle: Some(BranchOracle {
                oracle_ref: "oracle:pinned".into(),
                pass: false,
                independent_of: vec![format!("cand_{}", req.branch_index)],
                independent_of_methods: vec![req.method.clone()],
            }),
            tool_error: false,
            error_class: Some("assertion_failed".into()),
            verified_facts: vec!["expected 7 got 6".into()],
            rejected_hypothesis: Some(format!("method {}", req.method)),
            counterexample: Some("f(3) -> 6 != 7".into()),
            tokens_used: Some(60),
            reasoning_tokens_used: None,
            reasoning_budget_exceeded: false,
            cost_units: 1,
        },
        2 => {
            // Fresh context retry receives the full compact failure graveyard from waves 0 and 1!
            assert_eq!(req.action, WaveAction::FreshContextRetry);
            assert_eq!(req.failure_graveyard.len(), 5);
            assert_eq!(req.failure_graveyard[0].error_class, "compile_error");
            plain_out(
                Some("clean_fix"),
                Some(BranchOracle {
                    oracle_ref: "oracle:pinned".into(),
                    pass: true,
                    independent_of: vec!["clean_fix".into()],
                    independent_of_methods: vec![req.method.clone()],
                }),
                3,
            )
        }
        _ => panic!("unexpected wave {}", req.wave),
    });

    let report = orchestrate(&profile, &cfg, &exec, &CancelToken::new()).unwrap();
    assert!(matches!(report.outcome, ConsensusOutcome::Resolved { .. }));
    assert_eq!(report.winner.as_deref(), Some("clean_fix"));
    assert_eq!(report.retries_used, 1);
    assert_eq!(report.waves_executed.len(), 3);
}

#[test]
fn repeated_tool_error_termination_halts_cleanly_without_fabricating_pass() {
    let profile = standard_strategy();
    let cfg = OrchestrationConfig {
        max_repeated_tool_errors: 2,
        ..OrchestrationConfig::default()
    };
    let exec = FnExec(|_: &BranchRequest, _: &CancelToken| BranchOutput {
        answer: None,
        artifact_hash: None,
        execution_status: ExecutionStatus::Error,
        mechanical: false,
        oracle: None,
        tool_error: true,
        error_class: Some("sandbox_unavailable".into()),
        verified_facts: Vec::new(),
        rejected_hypothesis: None,
        counterexample: None,
        tokens_used: None,
        reasoning_tokens_used: None,
        reasoning_budget_exceeded: false,
        cost_units: 1,
    });

    let report = orchestrate(&profile, &cfg, &exec, &CancelToken::new()).unwrap();
    assert_eq!(report.outcome, ConsensusOutcome::Undecided);
    assert!(report.winner.is_none());
    assert_eq!(
        report.termination_reason,
        Some(Termination::RepeatedToolError)
    );
    assert_eq!(report.branches_executed, 2);
}

#[test]
fn cortex_wave_v2_enforces_reasoning_budget_aborts_counterexamples_and_editswap_pins() {
    use axon_forge_intel::orchestrate::EditSwapPin;
    use std::collections::BTreeMap;

    let profile = standard_strategy();
    let mut wave_budgets = BTreeMap::new();
    wave_budgets.insert(0, 1500);
    wave_budgets.insert(1, 2500);
    let mut specialist_edits = BTreeMap::new();
    specialist_edits.insert(
        2,
        EditSwapPin {
            name: "coding-edge-v1".into(),
            expected_sha256: "a".repeat(64),
        },
    );
    let cfg = OrchestrationConfig {
        wave_reasoning_budgets: wave_budgets,
        default_reasoning_budget: Some(3000),
        share_prefix_in_wave: true,
        specialist_edits,
        ..OrchestrationConfig::default()
    };

    let exec = FnExec(|req: &BranchRequest, _: &CancelToken| match req.wave {
        0 => {
            assert_eq!(req.reasoning_budget_tokens, Some(1500));
            assert!(req.prefix_shared);
            assert!(req.editswap_specialist.is_none());
            // Wave 0 trips reasoning budget mid-stream!
            BranchOutput {
                answer: None,
                artifact_hash: None,
                execution_status: ExecutionStatus::Cancelled,
                mechanical: false,
                oracle: None,
                tool_error: false,
                error_class: None,
                verified_facts: Vec::new(),
                rejected_hypothesis: Some("overthought wave0".into()),
                counterexample: None,
                tokens_used: Some(1500),
                reasoning_tokens_used: Some(1500),
                reasoning_budget_exceeded: true,
                cost_units: 1,
            }
        }
        1 => {
            assert_eq!(req.reasoning_budget_tokens, Some(2500));
            assert!(req.prefix_shared);
            BranchOutput {
                answer: Some(format!("cand_{}", req.branch_index)),
                artifact_hash: None,
                execution_status: ExecutionStatus::Success,
                mechanical: true,
                oracle: Some(BranchOracle {
                    oracle_ref: "oracle:fuzz".into(),
                    pass: false,
                    independent_of: vec![format!("cand_{}", req.branch_index)],
                    independent_of_methods: vec![req.method.clone()],
                }),
                tool_error: false,
                error_class: Some("fuzz_disagreement".into()),
                verified_facts: vec!["fuzz case failed".into()],
                rejected_hypothesis: None,
                counterexample: Some("input=[-1, 0, -1] expected=0 got=1".into()),
                tokens_used: Some(600),
                reasoning_tokens_used: Some(400),
                reasoning_budget_exceeded: false,
                cost_units: 1,
            }
        }
        2 => {
            assert_eq!(req.reasoning_budget_tokens, Some(3000));
            assert_eq!(
                req.editswap_specialist.as_ref().map(|e| e.name.as_str()),
                Some("coding-edge-v1")
            );
            assert_eq!(
                req.failure_graveyard[0].error_class,
                "reasoning_budget_exceeded"
            );
            assert_eq!(
                req.failure_graveyard[1].counterexample.as_deref(),
                Some("input=[-1, 0, -1] expected=0 got=1")
            );
            plain_out(
                Some("verified_concise_fix"),
                Some(BranchOracle {
                    oracle_ref: "oracle:pinned".into(),
                    pass: true,
                    independent_of: vec!["verified_concise_fix".into()],
                    independent_of_methods: vec![req.method.clone()],
                }),
                2,
            )
        }
        _ => panic!("unexpected wave {}", req.wave),
    });

    let report = orchestrate(&profile, &cfg, &exec, &CancelToken::new()).unwrap();
    assert!(matches!(report.outcome, ConsensusOutcome::Resolved { .. }));
    assert_eq!(report.winner.as_deref(), Some("verified_concise_fix"));
    assert_eq!(report.reasoning_aborts, 1);
    assert_eq!(report.total_reasoning_tokens, Some(1500 + 4 * 400 + 40));
}
