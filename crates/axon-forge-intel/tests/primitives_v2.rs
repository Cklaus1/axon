//! End-to-end tests for Forge Primitives v2 (all 5 pillars):
//! 1. Dynamic sandboxed WASM plugins with exact fuel/memory metering + MicroVM spec.
//! 2. Neural -> Primitive auto-compilation (`synthesize_wasm_primitive`) + fuzz verification.
//! 3. Automatic mid-thought interception (`PrimitiveRouter`).
//! 4. Proof-carrying witnesses (`verify_witness`) rejecting forged/tampered certificates.
//! 5. Zero-copy `TypedArena` pathways, persistent cross-run IPO-08 `MemoCache`, and
//!    hot pathway -> Weight-Space Core lowering (`lower_pathway_to_weight_space`).

use std::time::Duration;

use axon_forge_intel::contracts::{
    Dtype, Effect, ExecutionStatus, Fallback, NumericProfile, OverflowPolicy, VerificationStatus,
};
use axon_forge_intel::pathway::{
    compile, execute_pathway_arena, lower_pathway_to_weight_space, ops, rewrite, InputPort,
    MemoCache, NodeDeterminism, PathwayRunContext, PathwaySource, PortRef, RewriteRequest,
    SourceEdge, SourceNode, TypedArena,
};
use axon_forge_intel::primitive::{
    synthesize_wasm_primitive, verify_witness, Context, ForgePrimitive, MicroVmPluginSpec,
    PrimitiveRouter, ProofWitness, SynthesisSpec, Table, TypedValue, WasmPluginPrimitive,
    DEFAULT_WASM_MAX_MEMORY_BYTES, DEFAULT_WASM_MAX_STEPS,
};
use axon_forge_intel::proc::CancelToken;
use serde_json::json;

#[test]
fn pillar1_and_2_synthesize_load_run_wasm_plugin_and_enforce_sandbox_bounds() {
    let spec = SynthesisSpec {
        id: "forge.intel.compiled_backoff_clamp".into(),
        revision: "1".into(),
        params: vec!["delay".into(), "jitter".into(), "cap".into()],
        expression: "clamp(delay + jitter, 1, cap)".into(),
        test_cases: vec![
            (vec![200, 25, 1000], 225),
            (vec![500, 200, 500], 500),
            (vec![10, -50, 500], 1),
        ],
        fuzz_count: 24,
        fuzz_seed: 777,
    };

    let synth = synthesize_wasm_primitive(&spec).unwrap();
    assert_eq!(synth.tests_verified, 3);
    assert_eq!(synth.fuzz_cases_verified, 24);
    assert!(synth.wasm_bytes.starts_with(b"\0asm\x01\x00\x00\x00"));
    assert!(synth.max_steps_observed > 0);
    assert_eq!(synth.summary_value()["is_admission"], json!(false));

    // Digest tamper refusal: modifying 1 byte of `.wasm` MUST be refused!
    let mut tampered = synth.wasm_bytes.clone();
    *tampered.last_mut().unwrap() ^= 0xff;
    assert!(WasmPluginPrimitive::load(
        synth.manifest.clone(),
        &tampered,
        DEFAULT_WASM_MAX_STEPS,
        DEFAULT_WASM_MAX_MEMORY_BYTES,
    )
    .is_err());

    // Dynamically mount into Table and execute with proof-carrying witness!
    let table = Table::builtin()
        .unwrap()
        .with_wasm_plugin(
            synth.manifest.clone(),
            &synth.wasm_bytes,
            DEFAULT_WASM_MAX_STEPS,
            DEFAULT_WASM_MAX_MEMORY_BYTES,
        )
        .unwrap();
    let ctx = Context::within(Duration::from_secs(5));
    let cancel = CancelToken::new();
    let input = TypedValue::from_json(&json!({"args": [120, 30, 500]})).unwrap();
    let res = table
        .execute_with_witness(
            "forge.intel.compiled_backoff_clamp@1",
            &input,
            &ctx,
            &cancel,
        )
        .unwrap();
    assert_eq!(res.status, ExecutionStatus::Success);
    assert_eq!(res.output.unwrap().to_json()["result"], json!(150));
    let witness = res.witness.expect("wasm plugin must emit proof witness");
    assert_eq!(witness.kind, "wasm_execution_certificate");
    assert!(verify_witness(&witness));

    // Exact fuel metering: tiny fuel limit (`max_steps = 2`) MUST trap cleanly!
    let tight = WasmPluginPrimitive::load(
        synth.manifest.clone(),
        &synth.wasm_bytes,
        2,
        DEFAULT_WASM_MAX_MEMORY_BYTES,
    )
    .unwrap();
    let trapped = tight.execute(&input, &ctx, &cancel);
    assert_eq!(trapped.status, ExecutionStatus::Error);
    assert!(trapped.reason.unwrap().contains("budget_exhausted"));

    // MicroVM plugin spec emits clean zero-authority binding
    let mv = MicroVmPluginSpec {
        capability: "forge.intel.python_verifier@1".into(),
        manifest_ref: synth.manifest_ref.clone(),
        workspace_version_ref: format!("cl22:{}", "a".repeat(64)),
        check_id: "check:operator-suite".into(),
        max_wall_ms: 5000,
        max_memory_bytes: 256 * 1024 * 1024,
    };
    assert_eq!(mv.to_value()["isolation_profile"], json!("linux-microvm-protected"));
    assert_eq!(mv.to_value()["is_admission"], json!(false));
}

#[test]
fn pillar3_and_4_router_auto_intercepts_prompts_and_verifies_witnesses() {
    let synth = synthesize_wasm_primitive(&SynthesisSpec {
        id: "forge.intel.compiled_fee".into(),
        revision: "1".into(),
        params: vec!["x".into(), "y".into()],
        expression: "max(x * 2 + y, 0)".into(),
        test_cases: vec![(vec![10, 5], 25), (vec![-10, 1], 0)],
        fuzz_count: 10,
        fuzz_seed: 99,
    })
    .unwrap();

    let table = Table::builtin()
        .unwrap()
        .with_wasm_plugin(
            synth.manifest,
            &synth.wasm_bytes,
            DEFAULT_WASM_MAX_STEPS,
            DEFAULT_WASM_MAX_MEMORY_BYTES,
        )
        .unwrap();
    let router = PrimitiveRouter::new(&table);
    let ctx = Context::within(Duration::from_secs(5));
    let cancel = CancelToken::new();

    // 1. Auto-intercepts CNF SAT formula from raw natural-language prompt!
    let sat_hit = router
        .intercept_prompt(
            "Decide satisfiability of `(x1 | x2) & (~x1 | x3) & (~x2 | ~x3) & (x1)`.",
            &ctx,
            &cancel,
        )
        .expect("SAT prompt should be intercepted");
    assert_eq!(sat_hit.capability, "forge.intel.constraint_solver@1");
    assert!(sat_hit.witness_verified);
    let sat_w = sat_hit.witness.clone().unwrap();
    assert_eq!(sat_w.kind, "sat_model_certificate");

    // Forged SAT witness (mutated model) MUST fail `verify_witness`!
    let mut forged = ProofWitness::build(
        &sat_w.capability,
        &sat_w.kind,
        json!({
            "satisfiable": true,
            "clauses": [[1], [-1]],
            "model": {"x1": true}
        }),
    );
    assert!(!verify_witness(&forged));
    forged.digest = "sha256:0000".into();
    assert!(!verify_witness(&forged));

    // 2. Auto-intercepts exact-math prompt (normalizing `%` -> `mod()`)!
    let math_hit = router
        .intercept_prompt(
            "Write `solve_exact()` computing the exact reduced rational for `((10^18 + 1/3) - 10^18) * (7/11) + ((2^60 + 17) % 997) / 33`.",
            &ctx,
            &cancel,
        )
        .expect("exact math prompt should be intercepted");
    assert_eq!(math_hit.capability, "forge.intel.exact_calculator@1");
    assert!(math_hit.witness_verified);
    assert_eq!(
        math_hit.result.output.unwrap().to_json()["rational"],
        json!("271/33")
    );

    // 3. Auto-intercepts dynamically mounted WASM plugin via embedded JSON!
    let wasm_hit = router
        .intercept_prompt("Run primitive on `{\"args\": [7, 3]}`.", &ctx, &cancel)
        .expect("dynamic wasm plugin should be intercepted");
    assert_eq!(wasm_hit.capability, "forge.intel.compiled_fee@1");
    assert!(wasm_hit.witness_verified);
    assert_eq!(wasm_hit.result.output.unwrap().to_json()["result"], json!(17));

    // 4. Plain coding prompt falls back cleanly to neural waves (`None`)!
    assert!(router
        .intercept_prompt("Implement an LRU cache in Python.", &ctx, &cancel)
        .is_none());
}

#[test]
fn pillar5_zero_copy_arena_persistent_ipo08_cache_and_weight_space_lowering() {
    let prov = format!("cl22:{}", "a".repeat(64));
    let proj_ref = format!("cl22:{}", "b".repeat(64));
    // Pure affine pathway: f(x) = (x + 2) * (1 + 3) = 4x + 8
    let src = PathwaySource {
        id: "forge.intel.affine_hot_path".into(),
        revision: "1".into(),
        nodes: vec![
            SourceNode {
                node_id: "add_x".into(),
                capability_ref: "pathway.op.add@1".into(),
                inputs: vec![
                    InputPort::open(ops::INT_TYPE),
                    InputPort::pinned(ops::INT_TYPE, json!(2)),
                ],
                outputs: vec![ops::INT_TYPE.into()],
                effect: Effect::Pure,
                determinism: NodeDeterminism::Deterministic,
                max_iterations: Some(1),
                loop_head: false,
                cancellation_point: true,
                memoized: false,
                audit_record_refs: Vec::new(),
                obligation_refs: Vec::new(),
            },
            SourceNode {
                node_id: "const_k".into(),
                capability_ref: "pathway.op.add@1".into(),
                inputs: vec![
                    InputPort::pinned(ops::INT_TYPE, json!(1)),
                    InputPort::pinned(ops::INT_TYPE, json!(3)),
                ],
                outputs: vec![ops::INT_TYPE.into()],
                effect: Effect::Pure,
                determinism: NodeDeterminism::Deterministic,
                max_iterations: Some(1),
                loop_head: false,
                cancellation_point: false,
                memoized: false,
                audit_record_refs: Vec::new(),
                obligation_refs: Vec::new(),
            },
            SourceNode {
                node_id: "mul_out".into(),
                capability_ref: "pathway.op.mul@1".into(),
                inputs: vec![InputPort::open(ops::INT_TYPE), InputPort::open(ops::INT_TYPE)],
                outputs: vec![ops::INT_TYPE.into()],
                effect: Effect::Pure,
                determinism: NodeDeterminism::Deterministic,
                max_iterations: Some(1),
                loop_head: false,
                cancellation_point: false,
                memoized: false,
                audit_record_refs: Vec::new(),
                obligation_refs: Vec::new(),
            },
        ],
        edges: vec![
            SourceEdge {
                from: PortRef::new("add_x", 0),
                to: PortRef::new("mul_out", 0),
                type_ref: ops::INT_TYPE.into(),
                condition_ref: None,
            },
            SourceEdge {
                from: PortRef::new("const_k", 0),
                to: PortRef::new("mul_out", 1),
                type_ref: ops::INT_TYPE.into(),
                condition_ref: None,
            },
        ],
        entry: "add_x".into(),
        outputs: vec![PortRef::new("mul_out", 0)],
        fallback: Fallback::Refuse,
        verification_obligation_refs: vec!["ob:affine".into()],
        applied_rewrites: Vec::new(),
        provenance_ref: prov,
    };

    let ev_ref = format!("cl22:{}", "c".repeat(64));
    let compiled = compile(&src, &proj_ref).unwrap();
    let compiled = rewrite(
        &compiled,
        &RewriteRequest::Memoization {
            node: "add_x".into(),
        },
        &ev_ref,
    )
    .unwrap();
    let compiled = rewrite(
        &compiled,
        &RewriteRequest::Memoization {
            node: "const_k".into(),
        },
        &ev_ref,
    )
    .unwrap();
    let compiled = rewrite(
        &compiled,
        &RewriteRequest::Memoization {
            node: "mul_out".into(),
        },
        &ev_ref,
    )
    .unwrap();
    let table = Table::builtin().unwrap();
    let ctx = PathwayRunContext::within("env:v2", "scope:hot", Duration::from_secs(5));
    let cancel = CancelToken::new();

    // 1. Zero-copy TypedArena run + persist IPO-08 memo cache to disk!
    let dir = tempfile::tempdir().unwrap();
    let cache_path = dir.path().join("ipo08.jsonl");
    let mut memo1 = MemoCache::new();
    let mut arena1 = TypedArena::new();
    let outs1 = execute_pathway_arena(
        &compiled,
        &[TypedValue::Integer(5)],
        &table,
        &ctx,
        &mut memo1,
        &mut arena1,
        &cancel,
    )
    .unwrap();
    assert_eq!(arena1.get(outs1[0]), Some(&TypedValue::Integer(28)));
    assert_eq!(memo1.misses(), 3);
    memo1.save_jsonl(&cache_path).unwrap();

    // 2. Reload persistent IPO-08 cache in a fresh MemoCache -> 100% cache hits!
    let mut memo2 = MemoCache::load_jsonl(&cache_path).unwrap();
    let mut arena2 = TypedArena::new();
    let outs2 = execute_pathway_arena(
        &compiled,
        &[TypedValue::Integer(5)],
        &table,
        &ctx,
        &mut memo2,
        &mut arena2,
        &cancel,
    )
    .unwrap();
    assert_eq!(arena2.get(outs2[0]), Some(&TypedValue::Integer(28)));
    assert_eq!(memo2.hits(), 3);
    assert_eq!(memo2.misses(), 0);

    // 3. Lower hot pathway directly into a three-way qualified WeightSpaceCore!
    let ws_comp = lower_pathway_to_weight_space(
        &compiled,
        -20,
        20,
        NumericProfile {
            dtype: Dtype::Int64,
            overflow_policy: OverflowPolicy::Reject,
            max_abs_intermediate: Some("1000".into()),
        },
    )
    .unwrap();
    assert!(ws_comp.observation.exactness().is_some());
    assert_eq!(
        ws_comp.observation.verification_status(),
        VerificationStatus::Pass
    );
    assert_eq!(ws_comp.body.native_integer.run(&[5]).unwrap(), vec![28]);
    assert_eq!(ws_comp.body.sparse_tensor.run(&[5]).unwrap(), vec![28]);
}
