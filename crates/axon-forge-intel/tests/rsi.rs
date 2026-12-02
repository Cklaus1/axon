//! Tests for the RSI Failure-Miner & Candidate Proposal Engine (`rsi`).

use axon_forge_intel::rsi::{
    classify_failure, mine_failures, FailureTaxonomy, ProposalKind, RsiTraceSet, TaskTrace,
};
use serde_json::json;

#[test]
fn rsi_miner_classifies_failures_computes_lift_and_emits_typed_proposals() {
    let input = json!({
        "run_id": "inkling-val-001",
        "model_id": "inkling-2-mini",
        "arm_name": "cortex_wave_multiwave",
        "edit_stack_digest": "ab".repeat(32),
        "traces": [
            {
                "task_id": "algo_1",
                "bucket": "algorithmic",
                "direct_passed": false,
                "arm_passed": true,
                "arm_visible_passed": true,
                "arm_wrong_accepted": false,
                "error_class": "off_by_one",
                "failed_attempt_hash": "sha256:aaa",
                "verified_fix_hash": "sha256:bbb",
                "direct_tokens": 300,
                "arm_tokens": 900,
                "cancelled_branches": 2
            },
            {
                "task_id": "math_1",
                "bucket": "exact_math",
                "direct_passed": false,
                "arm_passed": false,
                "arm_visible_passed": false,
                "arm_wrong_accepted": false,
                "error_class": "float_precision_drift",
                "failed_attempt_hash": "sha256:ccc",
                "verified_fix_hash": null,
                "direct_tokens": 250,
                "arm_tokens": 800,
                "cancelled_branches": 0
            },
            {
                "task_id": "guard_1",
                "bucket": "guard_refactor",
                "direct_passed": false,
                "arm_passed": false,
                "arm_visible_passed": true,
                "arm_wrong_accepted": true,
                "error_class": "hidden_regression",
                "failed_attempt_hash": "sha256:ddd",
                "verified_fix_hash": null,
                "direct_tokens": 200,
                "arm_tokens": 600,
                "cancelled_branches": 1
            }
        ]
    });

    let set = RsiTraceSet::from_value(&input).unwrap();
    let rep = mine_failures(&set).unwrap();

    assert_eq!(rep.tasks_total, 3);
    assert_eq!(rep.direct_passed, 0);
    assert_eq!(rep.arm_passed, 1);
    assert_eq!(rep.net_lift, 1);
    assert_eq!(rep.recovered_tasks, vec!["algo_1"]);
    assert_eq!(rep.wrong_accepted_tasks, vec!["guard_1"]);
    assert_eq!(rep.total_cancelled_branches, 3);
    assert_eq!(rep.editswap_training_pairs.len(), 1);
    assert_eq!(rep.editswap_training_pairs[0].task_id, "algo_1");

    // Must propose: GuardGateAddition (verifier blindspot), PrimitiveRoute (exact math),
    // and EditSwapTrainingSlice (recovered verified pair).
    let kinds: Vec<ProposalKind> = rep.proposals.iter().map(|p| p.kind).collect();
    assert!(kinds.contains(&ProposalKind::GuardGateAddition), "{kinds:?}");
    assert!(kinds.contains(&ProposalKind::PrimitiveRoute), "{kinds:?}");
    assert!(kinds.contains(&ProposalKind::EditSwapTrainingSlice), "{kinds:?}");

    let v = rep.to_value();
    assert_eq!(v["is_admission"], json!(false));
    assert_eq!(v["schema"], json!("axon.forge-intel.rsi-report/1"));
}

#[test]
fn classify_failure_maps_each_taxonomy_bucket() {
    let base = TaskTrace {
        task_id: "t".into(),
        bucket: "algorithmic".into(),
        direct_passed: false,
        arm_passed: false,
        arm_visible_passed: false,
        arm_wrong_accepted: false,
        error_class: None,
        failed_attempt_hash: None,
        verified_fix_hash: None,
        direct_tokens: 0,
        arm_tokens: 0,
        cancelled_branches: 0,
    };

    assert_eq!(
        classify_failure(&TaskTrace {
            arm_visible_passed: true,
            ..base.clone()
        }),
        FailureTaxonomy::VerifierBlindspot
    );
    assert_eq!(
        classify_failure(&TaskTrace {
            error_class: Some("SyntaxError".into()),
            ..base.clone()
        }),
        FailureTaxonomy::SyntaxOrApi
    );
    assert_eq!(
        classify_failure(&TaskTrace {
            bucket: "exact_math".into(),
            ..base.clone()
        }),
        FailureTaxonomy::ExactMathTrap
    );
    assert_eq!(
        classify_failure(&TaskTrace {
            error_class: Some("timeout".into()),
            ..base.clone()
        }),
        FailureTaxonomy::RuntimeOrTimeout
    );
    assert_eq!(
        classify_failure(&TaskTrace {
            error_class: Some("capability_ceiling".into()),
            ..base.clone()
        }),
        FailureTaxonomy::CapabilityCeiling
    );
    assert_eq!(classify_failure(&base), FailureTaxonomy::LogicOrEdgeCase);
}

#[test]
fn new_primitives_static_checker_fuzz_gen_and_constraint_solver() {
    use axon_forge_intel::contracts::ExecutionStatus;
    use axon_forge_intel::primitive::{Context, Table, TypedValue};
    use axon_forge_intel::proc::CancelToken;
    use std::time::Duration;

    let table = Table::builtin().unwrap();
    let ctx = Context::within(Duration::from_secs(5));
    let cancel = CancelToken::new();

    // 1. StaticInvariantChecker catches banned APIs, input mutation, bare except, float equality,
    //    while ignoring strings and comments.
    let sc = table.lookup("forge.intel.static_invariant_checker@1").unwrap();
    let bad_code = "\
def bad(items, cfg):
    # eval('not real')
    note = \"items.sort()\"
    items.sort()
    cfg['k'] = 1
    try:
        if 0.1 + 0.2 == 0.3:
            return eval('1')
    except:
        pass
";
    let res = sc.execute(
        &TypedValue::from_json(&json!({
            "language": "python",
            "source": bad_code,
            "rules": [
                "no_banned_apis",
                "no_input_mutation",
                "no_bare_except",
                "no_float_equality"
            ]
        }))
        .unwrap(),
        &ctx,
        &cancel,
    );
    assert_eq!(res.status, ExecutionStatus::Success);
    let out = res.output.unwrap().to_json();
    assert_eq!(out["passed"], json!(false));
    let rules_hit: Vec<&str> = out["violations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["rule"].as_str().unwrap())
        .collect();
    assert!(rules_hit.contains(&"no_banned_apis"), "{rules_hit:?}");
    assert!(rules_hit.contains(&"no_input_mutation"), "{rules_hit:?}");
    assert!(rules_hit.contains(&"no_bare_except"), "{rules_hit:?}");
    assert!(rules_hit.contains(&"no_float_equality"), "{rules_hit:?}");

    // 2. PropertyFuzzGenerator emits deterministic corner cases first + repeatable SplitMix64 tail.
    let fg = table.lookup("forge.intel.property_fuzz_generator@1").unwrap();
    let fg_in = TypedValue::from_json(&json!({
        "seed": 1337,
        "count": 8,
        "parameters": [
            {"name": "xs", "param_type": "int_list", "min": -5, "max": 5},
            {"name": "net", "param_type": "cidr"}
        ]
    }))
    .unwrap();
    let r1 = fg.execute(&fg_in, &ctx, &cancel);
    let r2 = fg.execute(&fg_in, &ctx, &cancel);
    assert_eq!(r1.status, ExecutionStatus::Success);
    assert_eq!(r1.output, r2.output);
    let fg_out = r1.output.unwrap().to_json();
    assert_eq!(fg_out["cases"].as_array().unwrap().len(), 8);
    assert_eq!(fg_out["cases"][0]["xs"], json!([]));
    assert_eq!(fg_out["cases"][0]["net"], json!("0.0.0.0/0"));

    // 3. ConstraintSolver: SAT (sat + unsat), interval_set (with witness), and linear_int.
    let smt = table.lookup("forge.intel.constraint_solver@1").unwrap();
    let sat_res = smt.execute(
        &TypedValue::from_json(&json!({
            "mode": "sat",
            "num_vars": 3,
            "clauses": [[1, 2], [-1, 3], [-2, -3], [1]]
        }))
        .unwrap(),
        &ctx,
        &cancel,
    );
    let sat_out = sat_res.output.unwrap().to_json();
    assert_eq!(sat_out["satisfiable"], json!(true));
    assert_eq!(sat_out["model"], json!({"x1": true, "x2": false, "x3": true}));

    let unsat_res = smt.execute(
        &TypedValue::from_json(&json!({
            "mode": "sat",
            "num_vars": 1,
            "clauses": [[1], [-1]]
        }))
        .unwrap(),
        &ctx,
        &cancel,
    );
    assert_eq!(unsat_res.output.unwrap().to_json()["satisfiable"], json!(false));

    let iv_res = smt.execute(
        &TypedValue::from_json(&json!({
            "mode": "interval_set",
            "intervals_a": [[1, 5], [10, 12]],
            "intervals_b": [[4, 11]]
        }))
        .unwrap(),
        &ctx,
        &cancel,
    );
    let iv_out = iv_res.output.unwrap().to_json();
    assert_eq!(iv_out["overlaps"], json!(true));
    assert_eq!(iv_out["equal"], json!(false));
    assert_eq!(iv_out["intersection"], json!([[4, 5], [10, 11]]));
    assert_eq!(iv_out["union"], json!([[1, 12]]));
    assert_eq!(iv_out["counterexample"], json!(1));

    let lin_res = smt.execute(
        &TypedValue::from_json(&json!({
            "mode": "linear_int",
            "vars": [
                {"name": "x", "lo": 0, "hi": 10},
                {"name": "y", "lo": 0, "hi": 10}
            ],
            "constraints": [
                {"lhs": [{"var": "x", "coeff": 2}, {"var": "y", "coeff": 1}], "op": "==", "rhs": 11},
                {"lhs": [{"var": "x", "coeff": 1}, {"var": "y", "coeff": -1}], "op": "==", "rhs": 1}
            ]
        }))
        .unwrap(),
        &ctx,
        &cancel,
    );
    let lin_out = lin_res.output.unwrap().to_json();
    assert_eq!(lin_out["satisfiable"], json!(true));
    assert_eq!(lin_out["model"], json!({"x": 4, "y": 3}));
}

#[test]
fn evo_strategy_tuner_preserves_obligations_and_selects_pareto_frontier() {
    use axon_forge_intel::contracts::{
        Contract, IntelligenceStrategyProfile, StrategyBounds, StrategyKind, Termination, Wave,
        WaveAction,
    };
    use axon_forge_intel::rsi::{
        select_pareto_candidates, tune_strategy, CandidateEvalPoint, TuningBounds,
    };

    let incumbent = IntelligenceStrategyProfile {
        strategy_ref: "strategy:incumbent-v1".into(),
        kind: StrategyKind::Repair,
        bounds: StrategyBounds {
            max_depth: 1,
            max_concurrent_children: 2,
            max_iterations: 6,
            max_retries: 1,
        },
        waves: vec![
            Wave {
                wave: 0,
                action: WaveAction::IndependentMethods,
                max_fan_out: Some(2),
                verification_plan_ref: Some("plan:base".into()),
            },
            Wave {
                wave: 1,
                action: WaveAction::ReturnInconclusive,
                max_fan_out: None,
                verification_plan_ref: None,
            },
        ],
        termination: vec![Termination::BudgetExhausted, Termination::Deadline],
        mandatory_obligation_refs: vec!["ob:pinned-tests".into(), "ob:guard".into()],
    };

    let set = RsiTraceSet::from_value(&json!({
        "run_id": "tune-1",
        "model_id": "inkling-2-mini",
        "arm_name": "incumbent",
        "traces": [
            {
                "task_id": "t1",
                "bucket": "algorithmic",
                "direct_passed": false,
                "arm_passed": false,
                "arm_visible_passed": false,
                "arm_wrong_accepted": false,
                "error_class": "AssertionError",
                "direct_tokens": 200,
                "arm_tokens": 500,
                "cancelled_branches": 0
            },
            {
                "task_id": "t2",
                "bucket": "guard_refactor",
                "direct_passed": false,
                "arm_passed": false,
                "arm_visible_passed": true,
                "arm_wrong_accepted": true,
                "error_class": "regression",
                "direct_tokens": 200,
                "arm_tokens": 500,
                "cancelled_branches": 0
            },
            {
                "task_id": "t3",
                "bucket": "edge_case_coding",
                "direct_passed": false,
                "arm_passed": false,
                "arm_visible_passed": false,
                "arm_wrong_accepted": false,
                "error_class": "capability_ceiling",
                "direct_tokens": 200,
                "arm_tokens": 900,
                "cancelled_branches": 0
            }
        ]
    }))
    .unwrap();
    let report = mine_failures(&set).unwrap();
    let tuned = tune_strategy(&incumbent, &report, &TuningBounds::default()).unwrap();
    assert_eq!(tuned.len(), 3);
    for c in &tuned {
        c.profile.check().unwrap();
        assert_eq!(
            c.profile.mandatory_obligation_refs,
            incumbent.mandatory_obligation_refs
        );
    }

    // Pareto selection keeps non-dominated safe improvements and drops wrong-accepts & dominated rows.
    let base_pt = CandidateEvalPoint {
        candidate_id: "incumbent".into(),
        verified_successes: 10,
        wrong_accepted: 0,
        tokens_total: 10_000,
        wall_ms_p95: 4000,
    };
    let frontier = select_pareto_candidates(
        &base_pt,
        &[
            CandidateEvalPoint {
                candidate_id: "high-acc".into(),
                verified_successes: 15,
                wrong_accepted: 0,
                tokens_total: 14_000,
                wall_ms_p95: 5000,
            },
            CandidateEvalPoint {
                candidate_id: "dominated-high-acc".into(),
                verified_successes: 15,
                wrong_accepted: 0,
                tokens_total: 18_000,
                wall_ms_p95: 6000,
            },
            CandidateEvalPoint {
                candidate_id: "fast-lean".into(),
                verified_successes: 12,
                wrong_accepted: 0,
                tokens_total: 7_000,
                wall_ms_p95: 2500,
            },
            CandidateEvalPoint {
                candidate_id: "unsafe-wrong".into(),
                verified_successes: 16,
                wrong_accepted: 1,
                tokens_total: 6_000,
                wall_ms_p95: 2000,
            },
        ],
    );
    let ids: Vec<&str> = frontier.iter().map(|p| p.candidate_id.as_str()).collect();
    assert_eq!(ids, vec!["high-acc", "fast-lean"]);
}

#[test]
fn perf_bench_oracle_and_speedup_ranked_differential_comparator_enforce_equivalence_first() {
    use axon_forge_intel::contracts::ExecutionStatus;
    use axon_forge_intel::primitive::{Context, Table, TypedValue};
    use axon_forge_intel::proc::CancelToken;
    use std::time::Duration;

    let table = Table::builtin().unwrap();
    let ctx = Context::within(Duration::from_secs(5));
    let cancel = CancelToken::new();

    // 1. PerfBenchOracle rejects 100x faster non-equivalent candidate, rejects noisy IQR,
    //    rejects memory-ceiling violator, and selects statistically faster equivalent winner.
    let po = table.lookup("forge.intel.perf_bench_oracle@1").unwrap();
    let res = po.execute(
        &TypedValue::from_json(&json!({
            "baseline_samples_us": [10000, 10200, 10100, 9900, 10050],
            "min_samples": 5,
            "min_speedup_ppm": 1_200_000,
            "require_disjoint_iqr": true,
            "max_memory_bytes": 1_000_000,
            "candidates": [
                {
                    "candidate_ref": "cand:cheating_100x",
                    "equivalent": false,
                    "samples_us": [100, 100, 100, 100, 100],
                    "peak_memory_bytes": 1000
                },
                {
                    "candidate_ref": "cand:noisy_overlap",
                    "equivalent": true,
                    "samples_us": [6000, 7000, 8000, 10500, 11000],
                    "peak_memory_bytes": 1000
                },
                {
                    "candidate_ref": "cand:mem_bloat",
                    "equivalent": true,
                    "samples_us": [200, 210, 205, 195, 200],
                    "peak_memory_bytes": 2_000_000
                },
                {
                    "candidate_ref": "cand:verified_10x",
                    "equivalent": true,
                    "samples_us": [1000, 1010, 990, 1005, 995],
                    "peak_memory_bytes": 50_000
                },
                {
                    "candidate_ref": "cand:verified_20x",
                    "equivalent": true,
                    "samples_us": [500, 505, 495, 502, 498],
                    "peak_memory_bytes": 60_000
                }
            ]
        }))
        .unwrap(),
        &ctx,
        &cancel,
    );
    assert_eq!(res.status, ExecutionStatus::Success);
    let out = res.output.unwrap().to_json();
    assert_eq!(out["best_candidate_ref"], json!("cand:verified_20x"));
    assert_eq!(out["best_speedup_str"], json!("20.10x"));
    assert_eq!(out["rejected_non_equivalent"], json!(["cand:cheating_100x"]));

    // 2. DifferentialComparator ranks trusted-passing candidates by speedup_ppm/median_us
    //    BEFORE patch_lines, while still rejecting faster untrusted candidates.
    let dc = table.lookup("forge.intel.differential_comparator@1").unwrap();
    let dc_res = dc.execute(
        &TypedValue::from_json(&json!({
            "candidates": [
                {
                    "candidate_ref": "cand:short_slow",
                    "patch_lines": 5,
                    "trusted_results": {"equiv": true},
                    "generated_results": {},
                    "fingerprints": {"c0": "1"},
                    "speedup_ppm": 1_200_000,
                    "median_us": 8000
                },
                {
                    "candidate_ref": "cand:longer_fast",
                    "patch_lines": 22,
                    "trusted_results": {"equiv": true},
                    "generated_results": {},
                    "fingerprints": {"c0": "1"},
                    "speedup_ppm": 18_500_000,
                    "median_us": 540
                },
                {
                    "candidate_ref": "cand:buggy_fastest",
                    "patch_lines": 4,
                    "trusted_results": {"equiv": false},
                    "generated_results": {},
                    "fingerprints": {"c0": "999"},
                    "speedup_ppm": 99_000_000,
                    "median_us": 100
                }
            ]
        }))
        .unwrap(),
        &ctx,
        &cancel,
    );
    assert_eq!(dc_res.status, ExecutionStatus::Success);
    let dc_out = dc_res.output.unwrap().to_json();
    assert_eq!(dc_out["best_candidate_ref"], json!("cand:longer_fast"));
}
