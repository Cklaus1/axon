//! Durable Ratchet Ledger, Pareto Archive, and Atomic Rollback tests for Cortex Loop v2.

use axon_loop::cortex_loop::{
    archive, record_consolidation, record_federated_import, record_generation, record_pruning,
    rollback, ConsolidateRecordSchema, FederatedImportSchema, PruneRecordSchema,
    RecordConsolidationRequest, RecordFederatedImportRequest, RecordGenSchema,
    RecordGenerationRequest, RecordPruningRequest, RollbackRequest, RollbackSchema,
};
use axon_loop::Store;
use axon_loop_contracts::OpaqueRef;
use serde_json::json;

fn issuer() -> OpaqueRef {
    OpaqueRef::new("op:cortex-loop-v2").unwrap()
}

fn gen_req(
    generation: u64,
    parent: Option<u64>,
    expected_epoch: u64,
    promoted: bool,
    pass_rate_bps: u64,
    wrong_accepted: u64,
    tokens_per_solve: u64,
    p50_speedup_x100: u64,
    primitive_offload_bps: u64,
) -> RecordGenerationRequest {
    RecordGenerationRequest {
        schema: RecordGenSchema,
        campaign_id: "camp-v2".into(),
        generation,
        parent_generation: parent,
        expected_epoch,
        incumbent_ref: format!("cand:g{}", parent.unwrap_or(0)),
        candidate_ref: format!("cand:g{generation}"),
        promoted,
        pass_rate_bps,
        wrong_accepted,
        tokens_per_solve,
        p50_speedup_x100,
        wall_ms: 1000,
        primitive_offload_bps,
        lever_kinds: vec!["wasm_primitive_compile".into(), "strategy_profile".into()],
        active_primitive_refs: vec!["forge.intel.compiled_backoff@1".into()],
        guard_reproducer_refs: vec!["guard-g1-rate".into()],
        editswap_sha256: None,
        rejected_mutation_ids: vec![],
        issuer_ref: issuer(),
        receipt: json!({
            "generation": generation,
            "pass_rate_bps": pass_rate_bps,
            "wrong_accepted": wrong_accepted,
            "tokens_per_solve": tokens_per_solve,
        }),
    }
}

#[test]
fn cortex_loop_v2_enforces_wrong_acc_monotonic_ratchet_cas_and_atomic_rollback() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open_dir(dir.path()).unwrap();

    // G0 baseline promoted -> epoch 1
    let g0 = record_generation(
        &store,
        &gen_req(0, None, 0, true, 8400, 0, 2000, 100, 1000),
    )
    .unwrap();
    assert_eq!(g0.campaign_epoch, 1);

    // WrongAcc > 0 promotion MUST be refused!
    let bad_wa = record_generation(
        &store,
        &gen_req(1, Some(0), 1, true, 10000, 1, 500, 5000, 5000),
    );
    assert!(bad_wa.is_err());
    assert_eq!(bad_wa.unwrap_err().exit_code(), 4);

    // Monotonic accuracy regression MUST be refused!
    let regressed = record_generation(
        &store,
        &gen_req(1, Some(0), 1, true, 8000, 0, 500, 5000, 5000),
    );
    assert!(regressed.is_err());
    assert_eq!(regressed.unwrap_err().exit_code(), 4);

    // Stale expected_epoch MUST fail with CAS Conflict (exit 5)!
    let stale = record_generation(
        &store,
        &gen_req(1, Some(0), 0, true, 9400, 0, 1200, 15000, 4000),
    );
    assert!(stale.is_err());
    assert_eq!(stale.unwrap_err().exit_code(), 5);

    // G1 verified lift promoted -> epoch 2
    let g1 = record_generation(
        &store,
        &gen_req(1, Some(0), 1, true, 9400, 0, 1200, 15000, 4000),
    )
    .unwrap();
    assert_eq!(g1.campaign_epoch, 2);

    // G2 promoted -> epoch 3
    let g2 = record_generation(
        &store,
        &gen_req(2, Some(1), 2, true, 10000, 0, 900, 25000, 6500),
    )
    .unwrap();
    assert_eq!(g2.campaign_epoch, 3);

    let arch_before = archive(&store, "camp-v2").unwrap();
    assert_eq!(arch_before.campaign_epoch, 3);
    assert_eq!(arch_before.active_generation, Some(2));
    assert_eq!(arch_before.ratchet_summary.cumulative_pass_lift_bps, 1600);
    assert_eq!(
        arch_before.ratchet_summary.cumulative_primitive_offload_delta_bps,
        5500
    );
    assert!(arch_before.ratchet_summary.monotonic_wrong_acc_zero);

    // Canary detects latency spike on G2 -> atomic rollback to G1 (epoch -> 4)!
    let rb = rollback(
        &store,
        &RollbackRequest {
            schema: RollbackSchema,
            campaign_id: "camp-v2".into(),
            expected_epoch: 3,
            to_generation: 1,
            reason: "canary latency spike exceeded 12500bps cap".into(),
            negative_mutation_id: "mut:g2-aggressive-fanout".into(),
            issuer_ref: issuer(),
        },
    )
    .unwrap();
    assert_eq!(rb.campaign_epoch, 4);
    assert_eq!(rb.from_generation, 2);
    assert_eq!(rb.to_generation, 1);

    let arch_after = archive(&store, "camp-v2").unwrap();
    assert_eq!(arch_after.campaign_epoch, 4);
    assert_eq!(arch_after.active_generation, Some(1));
    assert_eq!(arch_after.active_candidate_ref.as_deref(), Some("cand:g1"));
    assert_eq!(arch_after.rollbacks.len(), 1);
    assert!(arch_after
        .negative_hypothesis_memory
        .contains(&"mut:g2-aggressive-fanout".to_string()));
    // G2 is excluded from active Pareto frontier after rollback!
    assert_eq!(arch_after.pareto_frontier.len(), 1);
    assert_eq!(arch_after.pareto_frontier[0].generation, 1);

    // v3 Weight Consolidation: WrongAcc > 0 refused; verified C4 sha256 graduates -> epoch 5!
    let bad_c = record_consolidation(
        &store,
        &RecordConsolidationRequest {
            schema: ConsolidateRecordSchema,
            campaign_id: "camp-v2".into(),
            generation: 1,
            expected_epoch: 4,
            student_model: "Inkling-2-Mini".into(),
            adapter_name: "editswap-bad".into(),
            adapter_sha256: format!("sha256:{}", "a".repeat(64)),
            pairs_count: 12,
            heldout_pass_rate_bps: 9800,
            heldout_wrong_accepted: 1,
            issuer_ref: issuer(),
            receipt: json!({"objective": "dpo"}),
        },
    );
    assert!(bad_c.is_err());

    let ok_c = record_consolidation(
        &store,
        &RecordConsolidationRequest {
            schema: ConsolidateRecordSchema,
            campaign_id: "camp-v2".into(),
            generation: 1,
            expected_epoch: 4,
            student_model: "Inkling-2-Mini".into(),
            adapter_name: "editswap-v3-g1".into(),
            adapter_sha256: format!("sha256:{}", "b".repeat(64)),
            pairs_count: 16,
            heldout_pass_rate_bps: 10000,
            heldout_wrong_accepted: 0,
            issuer_ref: issuer(),
            receipt: json!({"objective": "dpo", "e3_microvm": true}),
        },
    )
    .unwrap();
    assert_eq!(ok_c.campaign_epoch, 5);

    // v3 Counterfactual Pruning -> epoch 6!
    let pr = record_pruning(
        &store,
        &RecordPruningRequest {
            schema: PruneRecordSchema,
            campaign_id: "camp-v2".into(),
            expected_epoch: 5,
            pruned_component_ids: vec!["wasm:dead_v0".into()],
            kept_component_ids: vec!["wasm:kadane_v3".into()],
            reason: "leave-one-out ablation showed 0 contribution".into(),
            issuer_ref: issuer(),
        },
    )
    .unwrap();
    assert_eq!(pr.campaign_epoch, 6);

    let arch_v3 = archive(&store, "camp-v2").unwrap();
    assert_eq!(arch_v3.campaign_epoch, 6);
    assert_eq!(arch_v3.consolidations.len(), 1);
    assert_eq!(arch_v3.prunings.len(), 1);
    assert_eq!(arch_v3.retired_components, vec!["wasm:dead_v0"]);

    // v5 Zero-Trust Federated Multi-Node Skill Bundle Import:
    // Unverified proof MUST be refused!
    let bad_fed = record_federated_import(
        &store,
        &RecordFederatedImportRequest {
            schema: FederatedImportSchema,
            campaign_id: "camp-v2".into(),
            expected_epoch: 6,
            origin_node_id: "peer-gpu-node-7".into(),
            capability: "forge.intel.fused_poly@1".into(),
            bundle_digest: format!("sha256:{}", "c".repeat(64)),
            proof_kind: "symbolic_polynomial_identity".into(),
            proof_verified: false,
            wrong_accepted: 0,
            perf_speedup_ppm: 4_500_000,
            issuer_ref: issuer(),
            receipt: json!({"verified": false}),
        },
    );
    assert!(bad_fed.is_err());

    // Verified proof + WrongAcc == 0 -> epoch 7!
    let ok_fed = record_federated_import(
        &store,
        &RecordFederatedImportRequest {
            schema: FederatedImportSchema,
            campaign_id: "camp-v2".into(),
            expected_epoch: 6,
            origin_node_id: "peer-gpu-node-7".into(),
            capability: "forge.intel.fused_poly@1".into(),
            bundle_digest: format!("sha256:{}", "c".repeat(64)),
            proof_kind: "symbolic_polynomial_identity".into(),
            proof_verified: true,
            wrong_accepted: 0,
            perf_speedup_ppm: 4_500_000,
            issuer_ref: issuer(),
            receipt: json!({"verified": true, "origin": "peer-gpu-node-7"}),
        },
    )
    .unwrap();
    assert_eq!(ok_fed.campaign_epoch, 7);

    let arch_v5 = archive(&store, "camp-v2").unwrap();
    assert_eq!(arch_v5.campaign_epoch, 7);
    assert_eq!(arch_v5.federated_imports.len(), 1);
    assert_eq!(arch_v5.federated_imports[0].origin_node_id, "peer-gpu-node-7");
}
