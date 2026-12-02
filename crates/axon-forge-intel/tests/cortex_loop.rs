//! Tests for Cortex Loop v2 zero-authority engine (`axon_forge_intel::cortex_loop`).

use std::collections::BTreeSet;

use axon_forge_intel::contracts::{
    IntelligenceStrategyProfile, StrategyBounds, StrategyKind, Termination, Wave, WaveAction,
};
use axon_forge_intel::cortex_loop::{
    check_governor, evaluate_pareto, generate_frontier, plan_generation, CanaryObservation,
    FrontierRequest, GenerationMetric, GenerationPlanRequest, GovernorAction, GovernorRequest,
    GuardBlindspot, ParetoCandidate, RecurringSubproblem,
};
use axon_forge_intel::primitive::synthesize_wasm_primitive;
use axon_forge_intel::rsi::{RsiTraceSet, TaskTrace};
use serde_json::json;

fn sample_incumbent_profile() -> IntelligenceStrategyProfile {
    IntelligenceStrategyProfile {
        strategy_ref: "strategy:cortex-loop-incumbent-v2".into(),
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
    }
}

#[test]
fn pillar1_plans_four_levers_honors_negative_memory_and_compiles_wasm() {
    let traces = RsiTraceSet {
        run_id: "gen-0".into(),
        model_id: "Inkling-2-Mini".into(),
        arm_name: "cortex_wave_full".into(),
        edit_stack_digest: None,
        traces: vec![
            TaskTrace {
                task_id: "t_logic".into(),
                bucket: "algorithmic".into(),
                direct_passed: false,
                arm_passed: true,
                arm_visible_passed: true,
                arm_wrong_accepted: false,
                error_class: None,
                failed_attempt_hash: Some("sha256:fail1".into()),
                verified_fix_hash: Some("sha256:fix1".into()),
                direct_tokens: 1200,
                arm_tokens: 900,
                cancelled_branches: 1,
            },
            TaskTrace {
                task_id: "t_blindspot".into(),
                bucket: "guard_refactor".into(),
                direct_passed: false,
                arm_passed: false,
                arm_visible_passed: true,
                arm_wrong_accepted: true,
                error_class: Some("assertion_error".into()),
                failed_attempt_hash: Some("sha256:fail2".into()),
                verified_fix_hash: None,
                direct_tokens: 1100,
                arm_tokens: 1500,
                cancelled_branches: 0,
            },
        ],
    };

    let mut rejected = BTreeSet::new();
    rejected.insert("compile:forge.intel.bad_kernel@1".to_string());

    let req = GenerationPlanRequest {
        campaign_id: "camp-v2".into(),
        generation: 0,
        incumbent_profile: sample_incumbent_profile(),
        traces,
        recurring_subproblems: vec![
            RecurringSubproblem {
                id: "forge.intel.rate_clamp".into(),
                revision: "1".into(),
                params: vec!["x".into(), "y".into()],
                expression: "clamp(x * 3 + y, 0, 500)".into(),
                observed_calls: 12,
                tokens_burned: 4800,
                test_cases: vec![(vec![10, 5], 35), (vec![200, 10], 500), (vec![-5, 0], 0)],
            },
            RecurringSubproblem {
                id: "forge.intel.bad_kernel".into(),
                revision: "1".into(),
                params: vec!["x".into()],
                expression: "x + 1".into(),
                observed_calls: 5,
                tokens_burned: 2000,
                test_cases: vec![(vec![1], 2)],
            },
        ],
        guard_blindspots: vec![GuardBlindspot {
            task_id: "t_extra_guard".into(),
            bucket: "guard_refactor".into(),
            error_class: "boundary_miss".into(),
            reproducer_hint: "reject negative burst".into(),
        }],
        rejected_mutations: rejected,
        min_subproblem_tokens: 200,
    };

    let plan = plan_generation(&req).unwrap();
    assert_eq!(plan.next_generation, 1);
    assert_eq!(plan.to_value()["is_admission"], json!(false));
    assert_eq!(plan.to_value()["zero_online_learning"], json!(true));
    assert_eq!(plan.primitive_compile_specs.len(), 1);
    assert_eq!(plan.estimated_tokens_saved_by_primitives, 4800);
    assert!(plan
        .skipped_rejected_mutations
        .contains(&"compile:forge.intel.bad_kernel@1".to_string()));
    assert_eq!(plan.guard_candidates.len(), 2);
    assert_eq!(plan.editswap_training_pairs.len(), 1);

    // System 2 -> System 1: the planned spec compiles straight into a fuzz-verified WASM module!
    let compiled = synthesize_wasm_primitive(&plan.primitive_compile_specs[0]).unwrap();
    assert_eq!(compiled.tests_verified, 3);
    assert_eq!(compiled.fuzz_cases_verified, 32);
}

#[test]
fn pillar2_frontier_curriculum_is_deterministic_and_enforces_anti_leakage() {
    let req = FrontierRequest {
        campaign_id: "camp-v2".into(),
        generation: 2,
        seed: 9001,
        count: 6,
        difficulty_level: 3,
        frozen_heldout_digests: BTreeSet::new(),
    };
    let s1 = generate_frontier(&req).unwrap();
    let s2 = generate_frontier(&req).unwrap();
    assert_eq!(s1.to_value(), s2.to_value());
    assert!(s1.anti_leakage_verified);
    assert_eq!(s1.tasks.len(), 6);
    assert!(s1.tasks.iter().all(|t| t.split == "frontier"));

    // Anti-leakage lock: colliding with a frozen held-out digest MUST refuse!
    let mut poisoned = req.clone();
    poisoned
        .frozen_heldout_digests
        .insert(s1.tasks[0].content_digest.clone());
    assert!(generate_frontier(&poisoned).is_err());
}

#[test]
fn pillar3_and_5_pareto_enforces_wrong_acc_zero_and_computes_ratchet_curve() {
    let cands = vec![
        ParetoCandidate {
            candidate_id: "g0-base".into(),
            parent_id: None,
            generation: 0,
            levers: vec!["incumbent".into()],
            pass_rate_bps: 8400,
            wrong_accepted: 0,
            tokens_per_solve: 2000,
            p50_speedup_x100: 100,
            wall_ms: 4000,
            primitive_offload_bps: 1000,
        },
        ParetoCandidate {
            candidate_id: "g1-hacked".into(),
            parent_id: Some("g0-base".into()),
            generation: 1,
            levers: vec!["strategy_profile".into()],
            pass_rate_bps: 10000,
            wrong_accepted: 1, // MUST be disqualified!
            tokens_per_solve: 100,
            p50_speedup_x100: 50000,
            wall_ms: 50,
            primitive_offload_bps: 9000,
        },
        ParetoCandidate {
            candidate_id: "g1-wasm".into(),
            parent_id: Some("g0-base".into()),
            generation: 1,
            levers: vec!["wasm_primitive_compile".into()],
            pass_rate_bps: 9400,
            wrong_accepted: 0,
            tokens_per_solve: 1100,
            p50_speedup_x100: 15000,
            wall_ms: 1200,
            primitive_offload_bps: 4500,
        },
        ParetoCandidate {
            candidate_id: "g2-stacked".into(),
            parent_id: Some("g1-wasm".into()),
            generation: 2,
            levers: vec!["wasm_primitive_compile".into(), "guard_reproducer".into()],
            pass_rate_bps: 10000,
            wrong_accepted: 0,
            tokens_per_solve: 950,
            p50_speedup_x100: 25000,
            wall_ms: 900,
            primitive_offload_bps: 6000,
        },
    ];

    let report = evaluate_pareto(&cands).unwrap();
    assert_eq!(report.disqualified.len(), 1);
    assert_eq!(report.disqualified[0].0, "g1-hacked");
    assert_eq!(report.primary_champion_id.as_deref(), Some("g2-stacked"));
    assert_eq!(report.frontier.len(), 1);
    assert_eq!(report.dominated.len(), 2);
    assert_eq!(report.ratchet_curve["cumulative_pass_lift_bps"], json!(1600));
    assert_eq!(
        report.ratchet_curve["cumulative_primitive_offload_delta_bps"],
        json!(5000)
    );
}

#[test]
fn pillar4_governor_handles_continue_plateau_budget_and_canary_rollback() {
    let base_hist = vec![
        GenerationMetric {
            generation: 0,
            pass_rate_bps: 8500,
            wrong_accepted: 0,
            tokens_spent: 10_000,
            wall_ms: 5_000,
            p50_speedup_x100: 100,
        },
        GenerationMetric {
            generation: 1,
            pass_rate_bps: 9500,
            wrong_accepted: 0,
            tokens_spent: 8_000,
            wall_ms: 4_000,
            p50_speedup_x100: 500,
        },
    ];

    // 1. Healthy progress -> Continue
    let v_cont = check_governor(&GovernorRequest {
        campaign_id: "camp-v2".into(),
        max_generations: 5,
        max_total_tokens: 100_000,
        max_total_wall_ms: 100_000,
        target_pass_rate_bps: 10_000,
        plateau_window: 3,
        min_lift_bps: 50,
        history: base_hist.clone(),
        canary: None,
    });
    assert_eq!(v_cont.action, GovernorAction::Continue);

    // 2. Canary regression -> RollbackRequired (top priority!)
    let v_rb = check_governor(&GovernorRequest {
        campaign_id: "camp-v2".into(),
        max_generations: 5,
        max_total_tokens: 100_000,
        max_total_wall_ms: 100_000,
        target_pass_rate_bps: 10_000,
        plateau_window: 3,
        min_lift_bps: 50,
        history: base_hist.clone(),
        canary: Some(CanaryObservation {
            incumbent_pass_rate_bps: 9500,
            canary_pass_rate_bps: 9200,
            canary_wrong_accepted: 1,
            incumbent_wall_ms: 1000,
            canary_wall_ms: 1050,
            max_latency_ratio_bps: 12_500,
        }),
    });
    assert_eq!(v_rb.action, GovernorAction::RollbackRequired);
    assert!(v_rb.reasons.len() >= 2);

    // 3. Diminishing returns plateau -> StopPlateau
    let mut flat_hist = base_hist;
    flat_hist.push(GenerationMetric {
        generation: 2,
        pass_rate_bps: 9500,
        wrong_accepted: 0,
        tokens_spent: 8_000,
        wall_ms: 4_000,
        p50_speedup_x100: 500,
    });
    flat_hist.push(GenerationMetric {
        generation: 3,
        pass_rate_bps: 9500,
        wrong_accepted: 0,
        tokens_spent: 8_000,
        wall_ms: 4_000,
        p50_speedup_x100: 500,
    });
    let v_plat = check_governor(&GovernorRequest {
        campaign_id: "camp-v2".into(),
        max_generations: 10,
        max_total_tokens: 1_000_000,
        max_total_wall_ms: 1_000_000,
        target_pass_rate_bps: 10_000,
        plateau_window: 3,
        min_lift_bps: 50,
        history: flat_hist,
        canary: None,
    });
    assert_eq!(v_plat.action, GovernorAction::StopPlateau);
}

#[test]
fn v3_weight_consolidation_red_blue_islands_and_counterfactual_pruning() {
    use axon_forge_intel::cortex_loop_v3::{
        evaluate_ablations, evaluate_islands, evaluate_red_blue_round, plan_weight_consolidation,
        ComponentAblation, ConsolidationRequest, IslandCandidate, IslandsRequest, PruneRequest,
        RedBlueRequest, RedTeamProbe, VerifiedTrajectory,
    };

    // 1. Offline Weight Consolidation filters heldout leaks & wrong_accepted!
    let mut heldout = BTreeSet::new();
    heldout.insert("sha256:heldout_secret".to_string());
    let plan = plan_weight_consolidation(&ConsolidationRequest {
        campaign_id: "camp-v3".into(),
        generation: 3,
        student_model: "Inkling-2-Mini".into(),
        objective: "dpo".into(),
        min_pairs: 2,
        frozen_heldout_digests: heldout,
        trajectories: vec![
            VerifiedTrajectory {
                task_id: "t1".into(),
                split: "dev".into(),
                bucket: "algorithmic".into(),
                prompt_digest: "sha256:p1".into(),
                source_kind: "wave4_teacher_rescue".into(),
                teacher_model: Some("Qwen3.8-Next-Flash".into()),
                failed_hash: "sha256:f1".into(),
                verified_fix_hash: "sha256:v1".into(),
                speedup_x100: 100,
                wrong_accepted: false,
            },
            VerifiedTrajectory {
                task_id: "t2".into(),
                split: "dev".into(),
                bucket: "perf".into(),
                prompt_digest: "sha256:p2".into(),
                source_kind: "perf_speedup".into(),
                teacher_model: None,
                failed_hash: "sha256:f2".into(),
                verified_fix_hash: "sha256:v2".into(),
                speedup_x100: 15000,
                wrong_accepted: false,
            },
            // Must be rejected: heldout leak!
            VerifiedTrajectory {
                task_id: "t_leak".into(),
                split: "dev".into(),
                bucket: "algorithmic".into(),
                prompt_digest: "sha256:heldout_secret".into(),
                source_kind: "wave2_recovery".into(),
                teacher_model: None,
                failed_hash: "sha256:f3".into(),
                verified_fix_hash: "sha256:v3".into(),
                speedup_x100: 100,
                wrong_accepted: false,
            },
            // Must be rejected: wrong_accepted!
            VerifiedTrajectory {
                task_id: "t_wa".into(),
                split: "dev".into(),
                bucket: "guard".into(),
                prompt_digest: "sha256:p4".into(),
                source_kind: "wave2_recovery".into(),
                teacher_model: None,
                failed_hash: "sha256:f4".into(),
                verified_fix_hash: "sha256:v4".into(),
                speedup_x100: 100,
                wrong_accepted: true,
            },
        ],
    })
    .unwrap();
    assert!(plan.ready_to_build);
    assert_eq!(plan.accepted_pairs, 2);
    assert_eq!(plan.rejected_heldout_leaks, 1);
    assert_eq!(plan.rejected_wrong_accepted, 1);
    assert_eq!(plan.teacher_rescue_pairs, 1);
    assert_eq!(plan.to_value()["zero_online_learning"], json!(true));

    // 2. Red-Team / Blue-Team Co-Evolution
    let rb = evaluate_red_blue_round(&RedBlueRequest {
        campaign_id: "camp-v3".into(),
        round: 1,
        champion_ref: "cand:g3".into(),
        probes: vec![
            RedTeamProbe {
                probe_id: "p1".into(),
                target_id: "rate_limiter".into(),
                attack_class: "wrong_accepted_trap".into(),
                input_summary: "burst=-1".into(),
                breached_champion: true,
                wrong_accepted: true,
            },
            RedTeamProbe {
                probe_id: "p2".into(),
                target_id: "kadane".into(),
                attack_class: "boundary".into(),
                input_summary: "all negative array".into(),
                breached_champion: false,
                wrong_accepted: false,
            },
        ],
    });
    assert!(!rb.champion_hardened);
    assert_eq!(rb.breaches, 1);
    assert_eq!(rb.wrong_accepted_breaches, 1);
    assert_eq!(rb.blue_team_obligations.len(), 1);
    assert_eq!(rb.blue_team_obligations[0].severity, "critical_wrong_acc");

    // 3. Multi-Island MAP-Elites + Active FLOP Allocation
    let isl = evaluate_islands(&IslandsRequest {
        campaign_id: "camp-v3".into(),
        total_budget_tokens: 100_000,
        candidates: vec![
            IslandCandidate {
                island: "speed".into(),
                candidate_id: "speed-champ".into(),
                pass_rate_bps: 10000,
                wrong_accepted: 0,
                p50_speedup_x100: 36000,
                tokens_per_solve: 1000,
                primitive_offload_bps: 2000,
                recent_gain_score: 500,
                recent_tokens_spent: 5000,
            },
            IslandCandidate {
                island: "primitive_offload".into(),
                candidate_id: "wasm-champ".into(),
                pass_rate_bps: 10000,
                wrong_accepted: 0,
                p50_speedup_x100: 200,
                tokens_per_solve: 300,
                primitive_offload_bps: 7500,
                recent_gain_score: 100,
                recent_tokens_spent: 5000,
            },
            IslandCandidate {
                island: "speed".into(),
                candidate_id: "speed-hacked".into(),
                pass_rate_bps: 10000,
                wrong_accepted: 1, // disqualified!
                p50_speedup_x100: 99999,
                tokens_per_solve: 100,
                primitive_offload_bps: 0,
                recent_gain_score: 999,
                recent_tokens_spent: 100,
            },
        ],
    });
    assert_eq!(isl.disqualified_ids, vec!["speed-hacked"]);
    assert!(
        isl.budget_allocation_tokens["speed"] > isl.budget_allocation_tokens["primitive_offload"]
    );
    assert_eq!(isl.migration_stack_ids.len(), 2);

    // 4. Counterfactual Leave-One-Out Pruning
    let pr = evaluate_ablations(&PruneRequest {
        campaign_id: "camp-v3".into(),
        ablations: vec![
            ComponentAblation {
                component_id: "guard:rate_limiter".into(),
                component_kind: "guard_rule".into(),
                pass_contribution_bps: 0,
                speedup_contribution_x100: 0,
                tokens_saved_per_solve: 0,
                wrong_acc_prevented: 2, // MUST keep!
            },
            ComponentAblation {
                component_id: "wasm:obsolete_v0".into(),
                component_kind: "wasm_primitive".into(),
                pass_contribution_bps: 0,
                speedup_contribution_x100: 0,
                tokens_saved_per_solve: 0,
                wrong_acc_prevented: 0, // MUST prune!
            },
            ComponentAblation {
                component_id: "wasm:kadane_v3".into(),
                component_kind: "wasm_primitive".into(),
                pass_contribution_bps: 0,
                speedup_contribution_x100: 500,
                tokens_saved_per_solve: 600,
                wrong_acc_prevented: 0, // MUST keep!
            },
        ],
    });
    assert_eq!(pr.keep_ids, vec!["guard:rate_limiter", "wasm:kadane_v3"]);
    assert_eq!(pr.prune_ids, vec!["wasm:obsolete_v0"]);
}
