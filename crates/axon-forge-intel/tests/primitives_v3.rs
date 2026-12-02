//! End-to-end tests for Forge Primitives v3 (all 5 pillars):
//! 1. Structured imperative subset (`let`, `while`, `if/else`, `mem[i]` linear memory) -> real `.wasm`.
//! 2. Zero-spec automatic trace-to-primitive mining (`mine_primitive_candidates`).
//! 3. Two-stage inline JSON / `<<EXACT:...>>` mid-thought router (`PrimitiveRouter`).
//! 4. Exhaustive universal domain equivalence proofs (`prove_domain_equivalence` + `verify_witness`).
//! 5. Piecewise-linear (`relu`, `abs`, `clamp`) Weight-Space lowering + batched sparse-tensor eval.

use std::time::Duration;

use axon_forge_intel::contracts::{Dtype, ExecutionStatus, NumericProfile, OverflowPolicy, VerificationStatus};
use axon_forge_intel::pathway::{
    eval_weight_space_batch, lower_piecewise_to_weight_space, PiecewiseReflex,
};
use axon_forge_intel::primitive::{
    mine_primitive_candidates, prove_domain_equivalence, synthesize_imperative_wasm_primitive,
    verify_witness, Context, ImperativeSynthesisSpec, ImperativeTestCase, PrimitiveRouter, Table,
    TraceObservation, TypedValue, DEFAULT_WASM_MAX_MEMORY_BYTES, DEFAULT_WASM_MAX_STEPS,
};
use axon_forge_intel::proc::CancelToken;
use serde_json::json;

#[test]
fn v3_pillar1_and_3_imperative_loops_and_linear_memory_array_wasm_plugin() {
    // Real stateful loop over linear-memory i64 array: compute max subarray sum (Kadane's algorithm)!
    let kadane_src = r#"
        let i = 0;
        let cur = 0;
        let best = 0;
        while i < n {
            let v = mem[i];
            cur = max(v, cur + v);
            if i == 0 || cur > best {
                best = cur;
            }
            i = i + 1;
        }
        return best;
    "#;

    let synth = synthesize_imperative_wasm_primitive(&ImperativeSynthesisSpec {
        id: "forge.intel.compiled_kadane".into(),
        revision: "1".into(),
        params: vec!["n".into()],
        program: kadane_src.into(),
        test_cases: vec![
            ImperativeTestCase {
                args: vec![],
                array: Some(vec![-2, 1, -3, 4, -1, 2, 1, -5, 4]),
                expected: 6,
            },
            ImperativeTestCase {
                args: vec![],
                array: Some(vec![-5, -2, -8]),
                expected: -2,
            },
            ImperativeTestCase {
                args: vec![],
                array: Some(vec![10, 20, -5, 15]),
                expected: 40,
            },
        ],
        proof_domain: None,
        max_steps: None,
    })
    .unwrap();

    assert!(synth.uses_memory);
    assert_eq!(synth.bundle.tests_verified, 3);
    assert!(synth.bundle.wasm_bytes.starts_with(b"\0asm\x01\x00\x00\x00"));

    // Mount dynamically into Table and execute directly & via Stage-1 v3 mid-thought router!
    let table = Table::builtin()
        .unwrap()
        .with_wasm_plugin(
            synth.bundle.manifest,
            &synth.bundle.wasm_bytes,
            DEFAULT_WASM_MAX_STEPS,
            DEFAULT_WASM_MAX_MEMORY_BYTES,
        )
        .unwrap();
    let ctx = Context::within(Duration::from_secs(5));
    let cancel = CancelToken::new();

    // Direct structured execution with array payload
    let res = table
        .execute_with_witness(
            "forge.intel.compiled_kadane@1",
            &TypedValue::from_json(&json!({"array": [3, -2, 5, -1]})).unwrap(),
            &ctx,
            &cancel,
        )
        .unwrap();
    assert_eq!(res.status, ExecutionStatus::Success);
    assert_eq!(res.output.unwrap().to_json()["result"], json!(6));
    assert!(verify_witness(res.witness.as_ref().unwrap()));

    // Stage-1 v3 router intercepts inline un-backticked JSON + `<<EXACT:...>>` mid-thought marker!
    let router = PrimitiveRouter::new(&table);
    let hit = router
        .intercept_prompt(
            "Mid-thought: let me check kadane <<PRIMITIVE:{\"array\": [4, -1, 2, 1]}>> before coding.",
            &ctx,
            &cancel,
        )
        .expect("v3 router should intercept inline array JSON");
    assert_eq!(hit.capability, "forge.intel.compiled_kadane@1");
    assert!(hit.witness_verified);
    assert_eq!(hit.result.output.unwrap().to_json()["result"], json!(6));

    let exact_hit = router
        .intercept_prompt(
            "Checking intermediate rational <<EXACT: (1/3 + 1/6) * 14>> in thought.",
            &ctx,
            &cancel,
        )
        .expect("v3 router should intercept <<EXACT:...>> marker");
    assert_eq!(exact_hit.capability, "forge.intel.exact_calculator@1");
    assert!(exact_hit.witness_verified);
    assert_eq!(exact_hit.result.output.unwrap().to_json()["rational"], json!("7"));
}

#[test]
fn v3_pillar2_and_4_zero_spec_miner_and_universal_domain_proof() {
    // 1. Imperative loop primitive with exhaustive universal domain proof across all (x, y) in [-5, 5] x [0, 5] (66 points)!
    let loop_mul = r#"
        let acc = 0;
        let i = 0;
        while i < y {
            acc = acc + x;
            i = i + 1;
        }
        return acc;
    "#;
    let synth = synthesize_imperative_wasm_primitive(&ImperativeSynthesisSpec {
        id: "forge.intel.compiled_iter_mul".into(),
        revision: "1".into(),
        params: vec!["x".into(), "y".into()],
        program: loop_mul.into(),
        test_cases: vec![ImperativeTestCase {
            args: vec![7, 6],
            array: None,
            expected: 42,
        }],
        proof_domain: Some(vec![(-5, 5), (0, 5)]),
        max_steps: None,
    })
    .unwrap();
    let proof = synth
        .universal_proof
        .expect("must emit universal_domain_equivalence_certificate");
    assert_eq!(proof.kind, "universal_domain_equivalence_certificate");
    assert_eq!(proof.certificate["points_proved"], json!(66));
    assert!(verify_witness(&proof));

    // Prove directly against an independent Rust reference (`x * y`) -> PASS
    let ref_digest = format!("sha256:{}", "f".repeat(64));
    let independent = prove_domain_equivalence(
        "forge.intel.compiled_iter_mul@1",
        &synth.bundle.wasm_bytes,
        &[(-5, 5), (0, 5)],
        &ref_digest,
        |pt| Ok(pt[0] * pt[1]),
    )
    .unwrap();
    assert!(verify_witness(&independent));

    // Buggy reference (`x * y + 1`) MUST be refuted with an exact counterexample!
    let refuted = prove_domain_equivalence(
        "forge.intel.compiled_iter_mul@1",
        &synth.bundle.wasm_bytes,
        &[(-5, 5), (0, 5)],
        &ref_digest,
        |pt| Ok(pt[0] * pt[1] + 1),
    );
    assert!(refuted.is_err());

    // 2. Zero-Spec Automatic Trace-to-Primitive Mining
    let obs = vec![
        TraceObservation {
            pattern_key: "prefix_sum_cap".into(),
            params: vec!["n".into(), "cap".into()],
            body: "let i = 0; let s = 0; while i < n { s = min(s + mem[i], cap); i = i + 1; } return s;".into(),
            tokens_burned: 1400,
            sample_inputs: vec![ImperativeTestCase {
                args: vec![10],
                array: Some(vec![4, 5, 6]),
                expected: 10,
            }],
        },
        TraceObservation {
            pattern_key: "prefix_sum_cap".into(),
            params: vec!["n".into(), "cap".into()],
            body: "let i = 0; let s = 0; while i < n { s = min(s + mem[i], cap); i = i + 1; } return s;".into(),
            tokens_burned: 1600,
            sample_inputs: vec![ImperativeTestCase {
                args: vec![50],
                array: Some(vec![4, 5, 6]),
                expected: 15,
            }],
        },
        TraceObservation {
            pattern_key: "one_off_noise".into(),
            params: vec!["x".into()],
            body: "x + 1".into(),
            tokens_burned: 100,
            sample_inputs: vec![],
        },
    ];
    let mined = mine_primitive_candidates(&obs, 2, 1000).unwrap();
    assert_eq!(mined.len(), 1);
    assert_eq!(mined[0].capability, "forge.intel.mined_prefix_sum_cap@1");
    assert!(mined[0].uses_memory);
    assert_eq!(mined[0].total_tokens_burned, 3000);
}

#[test]
fn v3_pillar5_piecewise_linear_relu_clamp_weight_space_and_batched_eval() {
    let profile = NumericProfile {
        dtype: Dtype::Int64,
        overflow_policy: OverflowPolicy::Reject,
        max_abs_intermediate: Some("10000".into()),
    };

    // Lower `clamp(3 * x - 4, 0, 20)` directly into ReLU Weight-Space layers!
    let comp = lower_piecewise_to_weight_space(
        PiecewiseReflex::ClampAffine {
            slope: 3,
            bias: -4,
            lo: 0,
            hi: 20,
        },
        -10,
        15,
        profile.clone(),
    )
    .unwrap();
    assert!(comp.observation.exactness().is_some());
    assert_eq!(comp.observation.verification_status(), VerificationStatus::Pass);

    let batch = vec![vec![-5], vec![1], vec![2], vec![5], vec![10]];
    let outs = eval_weight_space_batch(&comp, &batch).unwrap();
    assert_eq!(outs, vec![vec![0], vec![0], vec![2], vec![11], vec![20]]);

    // Lower `abs(2 * x + 1)` -> exact ReLU pair!
    let abs_comp = lower_piecewise_to_weight_space(
        PiecewiseReflex::AbsAffine { slope: 2, bias: 1 },
        -10,
        10,
        profile,
    )
    .unwrap();
    assert_eq!(
        eval_weight_space_batch(&abs_comp, &[vec![-4], vec![0], vec![3]]).unwrap(),
        vec![vec![7], vec![1], vec![7]]
    );
}
