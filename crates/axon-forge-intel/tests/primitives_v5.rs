//! End-to-end tests for System v5 (`primitive::v5` + `cortex_loop_v5`):
//! - Whole-Graph Superoptimizer (algebraic fusion + dead-node elimination + unbounded symbolic proof + `.wasm`)
//! - SIMD (`cc -O3 -ftree-vectorize`) + CUDA `.cu` batched hardware kernel synthesis
//! - Calibrated Neuro-Symbolic Surrogate with automatic exact fallback
//! - Zero-Trust Federated Skill Exchange Bundle verification & tamper refusal
//! - Cortex Loop v5: Memory-Tier Router, Formal Spec Consistency Checker, Milestone DAG, Arch Evolution

use std::collections::BTreeSet;

use axon_forge_intel::cortex_loop_v5::{
    check_spec_consistency, evaluate_arch_proxies, plan_milestone_dag, route_memory_tier,
    ArchProxyCandidate, DiscoveryArtifact, MilestoneSpec,
};
use axon_forge_intel::primitive::{
    emit_simd_and_cuda_batch_kernel, superoptimize_skill_graph, verify_federated_bundle,
    verify_witness, AlgebraicNode, CalibratedSurrogate, FederatedSkillBundle,
};
use serde_json::json;

#[test]
fn v5_superoptimizer_simd_cuda_surrogate_and_zero_trust_federated_bundle() {
    // 1. Whole-Graph Superoptimizer: 4 nodes (1 dead node + 3 algebraic hops that cancel!)
    //    n1 = x + y
    //    n2 = x - y
    //    dead = x * 999  (unreachable from output -> eliminated!)
    //    out = n1 * n2 + y * y   --> simplifies algebraically to `x * x` for ALL (x, y) in Z^2!
    let opt = superoptimize_skill_graph(
        "forge.intel.fused_sq",
        "1",
        vec!["x".into(), "y".into()],
        &[
            AlgebraicNode { node_id: "n1".into(), expr: "x + y".into() },
            AlgebraicNode { node_id: "n2".into(), expr: "x - y".into() },
            AlgebraicNode { node_id: "dead".into(), expr: "x * 999".into() },
            AlgebraicNode { node_id: "out".into(), expr: "n1 * n2 + y * y".into() },
        ],
        "out",
        vec![(vec![7, 13], 49), (vec![-5, 9], 25)],
    )
    .unwrap();
    assert_eq!(opt.original_node_count, 4);
    assert_eq!(opt.eliminated_dead_nodes, vec!["dead"]);
    assert!(verify_witness(&opt.symbolic_proof));
    assert_eq!(opt.compiled_wasm.tests_verified, 2);

    // 2. SIMD (`cc -O3 -ftree-vectorize`) + CUDA `.cu` Hardware Kernel Synthesis
    let dir = tempfile::tempdir().unwrap();
    let hw = emit_simd_and_cuda_batch_kernel(
        "forge_clamp_reflex",
        3,
        -4,
        0,
        20,
        &[-10, 0, 2, 5, 10, 50],
        dir.path(),
    )
    .unwrap();
    assert!(hw.simd_binary_path.is_some());
    assert_eq!(hw.batch_verified_len, 6);
    assert!(std::path::Path::new(&hw.cuda_cu_path).is_file());
    assert!(hw.cuda_source_digest.starts_with("sha256:"));

    // 3. Calibrated Neuro-Symbolic Surrogate (high-confidence fast path + low-confidence exact fallback)
    let surr = CalibratedSurrogate {
        min_confidence_bps: 9000,
        surrogate: |xs: &[i64]| if xs[0].abs() <= 10 { (xs[0] * xs[0], 9800) } else { (0, 4000) },
        exact: |xs: &[i64]| xs[0] * xs[0],
    };
    let fast = surr.evaluate(&[6]);
    assert_eq!(fast.value, 36);
    assert!(!fast.used_exact_fallback);
    let safe = surr.evaluate(&[25]);
    assert_eq!(safe.value, 625);
    assert!(safe.used_exact_fallback);

    // 4. Zero-Trust Federated Skill Bundle (valid verifies; 1-byte tamper refused!)
    let bundle = FederatedSkillBundle::build(
        "node:gpu-cluster-east-1",
        opt.compiled_wasm.manifest.clone(),
        opt.compiled_wasm.wasm_bytes.clone(),
        opt.symbolic_proof.clone(),
        Some(42_000_000),
    )
    .unwrap();
    let v = verify_federated_bundle(&bundle).unwrap();
    assert_eq!(v["verified"], json!(true));

    let roundtrip = FederatedSkillBundle::from_value(&bundle.to_value()).unwrap();
    assert!(verify_federated_bundle(&roundtrip).is_ok());

    let mut tampered = bundle.clone();
    tampered.origin_node_id = "node:attacker".into();
    assert!(verify_federated_bundle(&tampered).is_err());
}

#[test]
fn v5_cortex_loop_memory_tier_spec_check_milestones_and_arch_evolve() {
    // 1. Memory-Tier Router
    let mem = route_memory_tier(&[
        DiscoveryArtifact {
            artifact_id: "d_cache".into(),
            deterministic: true,
            pure_computation: true,
            call_frequency_per_day: 200,
            distinct_inputs_ratio_bps: 500,
            avg_tokens_burned: 800,
            cross_repo_reusable: true,
        },
        DiscoveryArtifact {
            artifact_id: "d_wasm".into(),
            deterministic: true,
            pure_computation: true,
            call_frequency_per_day: 50,
            distinct_inputs_ratio_bps: 9500,
            avg_tokens_burned: 1200,
            cross_repo_reusable: true,
        },
        DiscoveryArtifact {
            artifact_id: "d_lora".into(),
            deterministic: false,
            pure_computation: false,
            call_frequency_per_day: 20,
            distinct_inputs_ratio_bps: 9900,
            avg_tokens_burned: 1500,
            cross_repo_reusable: true,
        },
    ])
    .unwrap();
    assert_eq!(mem["counts"]["ipo08_cache"], json!(1));
    assert_eq!(mem["counts"]["compiled_forge_primitive"], json!(1));
    assert_eq!(mem["counts"]["parametric_editswap_weights"], json!(1));

    // 2. Formal Spec Consistency Checker (consistent vs contradictory UNSAT!)
    let ok_spec = check_spec_consistency(
        "spec:sched-ok",
        &json!({"mode": "sat", "num_vars": 2, "clauses": [[1, 2], [-1, 2]]}),
    )
    .unwrap();
    assert_eq!(ok_spec["status"], json!("consistent_non_vacuous"));

    let bad_spec = check_spec_consistency(
        "spec:contradiction",
        &json!({"mode": "sat", "num_vars": 1, "clauses": [[1], [-1]]}),
    )
    .unwrap();
    assert_eq!(bad_spec["status"], json!("contradictory_unsat"));

    // 3. Multi-Day Hierarchical Milestone Planner
    let done = BTreeSet::from(["m0_vm".to_string()]);
    let dag = plan_milestone_dag(
        "camp-v5",
        100,
        &[
            MilestoneSpec {
                milestone_id: "m0_vm".into(),
                deps: vec![],
                estimated_gpu_hours_x10: 20,
                risk_bps: 500,
                expected_value_score: 90,
            },
            MilestoneSpec {
                milestone_id: "m1_cuda".into(),
                deps: vec!["m0_vm".into()],
                estimated_gpu_hours_x10: 60,
                risk_bps: 1000,
                expected_value_score: 100,
            },
            MilestoneSpec {
                milestone_id: "m2_distill".into(),
                deps: vec!["m1_cuda".into()],
                estimated_gpu_hours_x10: 40,
                risk_bps: 800,
                expected_value_score: 85,
            },
        ],
        &done,
    )
    .unwrap();
    assert_eq!(dag["topological_order"], json!(["m0_vm", "m1_cuda", "m2_distill"]));
    assert_eq!(dag["schedule"][1]["state"], json!("ready_to_execute"));

    // 4. Proxy Scaling-Law Architecture Evolution
    let arch = evaluate_arch_proxies(&[
        ArchProxyCandidate {
            arch_id: "arch:std_transformer".into(),
            family: "transformer".into(),
            proxy_params_m: 150,
            target_params_m: 3000,
            proxy_loss_milli: 2100,
            scaling_alpha_milli: 70,
            proxy_tok_per_sec: 400,
            wrong_accepted: 0,
        },
        ArchProxyCandidate {
            arch_id: "arch:recurrent_latent_ssm".into(),
            family: "recurrent_latent".into(),
            proxy_params_m: 150,
            target_params_m: 3000,
            proxy_loss_milli: 2050,
            scaling_alpha_milli: 95,
            proxy_tok_per_sec: 520,
            wrong_accepted: 0,
        },
        ArchProxyCandidate {
            arch_id: "arch:broken_wa".into(),
            family: "hack".into(),
            proxy_params_m: 150,
            target_params_m: 3000,
            proxy_loss_milli: 100,
            scaling_alpha_milli: 200,
            proxy_tok_per_sec: 9999,
            wrong_accepted: 1,
        },
    ])
    .unwrap();
    assert_eq!(arch["top_architecture_id"], json!("arch:recurrent_latent_ssm"));
    assert_eq!(arch["disqualified"], json!(["arch:broken_wa"]));
}
