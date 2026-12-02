//! End-to-end tests for Forge Primitives v4:
//! 1. Typed Python -> Axon-IR -> Dual WASM + AOT Native C (`cc -O3`) Meta-Compiler.
//! 2. Unbounded Symbolic Algebraic Equivalence Proofs (`∀x ∈ ℤ^d`) + counterexample refutation.
//! 3. Composable Skill Graph (`SkillGraph`) chaining dynamic WASM primitives + proof witnesses.

use std::time::Duration;

use axon_forge_intel::primitive::{
    compile_python_v4, execute_skill_graph, prove_symbolic_equivalence, synthesize_wasm_primitive,
    verify_witness, ImperativeTestCase, SkillGraph, SkillGraphNode, SynthesisSpec, Table,
    DEFAULT_WASM_MAX_MEMORY_BYTES, DEFAULT_WASM_MAX_STEPS,
};
use serde_json::json;

#[test]
fn v4_typed_python_meta_compiler_emits_dual_verified_wasm_and_aot_native_binary() {
    let py_src = r#"
def max_window_sum(arr: list[int], k: int) -> int:
    best = 0
    for i in range(len(arr) - k + 1):
        cur = 0
        j = i
        while j < i + k:
            cur += arr[j]
            j += 1
        if i == 0 or cur > best:
            best = cur
    return best
"#;
    let dir = tempfile::tempdir().unwrap();
    let dual = compile_python_v4(
        "forge.intel.py_max_window",
        "1",
        py_src,
        vec![
            ImperativeTestCase {
                args: vec![3],
                array: Some(vec![1, 4, 2, 10, 2, 3, 1, 0, 20]),
                expected: 21,
            },
            ImperativeTestCase {
                args: vec![2],
                array: Some(vec![-5, -1, -8, -2]),
                expected: -6,
            },
        ],
        dir.path(),
    )
    .unwrap();

    assert!(dual.wasm_bundle.uses_memory);
    assert_eq!(dual.wasm_bundle.bundle.tests_verified, 2);
    // `cc` is installed on Linux hosts -> native `-O3` AOT binary built & verified!
    assert!(dual.native_binary_path.is_some());
    assert!(dual.native_binary_digest.as_deref().unwrap().starts_with("sha256:"));
    assert_eq!(dual.native_verified_cases, 2);
    assert_eq!(dual.to_value()["is_admission"], json!(false));
}

#[test]
fn v4_unbounded_symbolic_algebraic_prover_and_counterexample_refutation() {
    // Unbounded identity over all (x, y) in Z^2: (x + y)*(x - y) + y*y == x*x
    let w = prove_symbolic_equivalence(
        "forge.intel.poly_identity@1",
        "(x + y) * (x - y) + y * y",
        "x * x",
    )
    .unwrap();
    assert_eq!(w.kind, "symbolic_algebraic_equivalence_certificate");
    assert_eq!(w.certificate["unbounded"], json!(true));
    assert!(verify_witness(&w));

    // Binomial identity: (a + b) * (a + b) - 2 * a * b == a * a + b * b
    let w2 = prove_symbolic_equivalence(
        "forge.intel.binomial@1",
        "(a + b) * (a + b) - 2 * a * b",
        "a * a + b * b",
    )
    .unwrap();
    assert!(verify_witness(&w2));

    // Non-equivalent polynomial MUST be refuted with an explicit counterexample!
    let err = prove_symbolic_equivalence(
        "forge.intel.bad_poly@1",
        "(x + y) * (x + y)",
        "x * x + y * y",
    );
    assert!(err.is_err());
    assert!(err.unwrap_err().to_string().contains("disproved"));
}

#[test]
fn v4_composable_skill_graph_chains_primitives_with_end_to_end_witnesses() {
    // Skill 1: raw_score(x, y) = x * 3 + y
    let s1 = synthesize_wasm_primitive(&SynthesisSpec {
        id: "forge.intel.skill_raw_score".into(),
        revision: "1".into(),
        params: vec!["x".into(), "y".into()],
        expression: "x * 3 + y".into(),
        test_cases: vec![(vec![10, 5], 35)],
        fuzz_count: 8,
        fuzz_seed: 1,
    })
    .unwrap();
    // Skill 2: clamp_tier(score, cap) = clamp(score, 0, cap)
    let s2 = synthesize_wasm_primitive(&SynthesisSpec {
        id: "forge.intel.skill_clamp_tier".into(),
        revision: "1".into(),
        params: vec!["score".into(), "cap".into()],
        expression: "clamp(score, 0, cap)".into(),
        test_cases: vec![(vec![35, 25], 25)],
        fuzz_count: 8,
        fuzz_seed: 2,
    })
    .unwrap();

    let table = Table::builtin()
        .unwrap()
        .with_wasm_plugin(
            s1.manifest,
            &s1.wasm_bytes,
            DEFAULT_WASM_MAX_STEPS,
            DEFAULT_WASM_MAX_MEMORY_BYTES,
        )
        .unwrap()
        .with_wasm_plugin(
            s2.manifest,
            &s2.wasm_bytes,
            DEFAULT_WASM_MAX_STEPS,
            DEFAULT_WASM_MAX_MEMORY_BYTES,
        )
        .unwrap();

    // Composable Skill Graph: `raw` -> `clamped` (primitive calling primitive via typed edges!)
    let graph = SkillGraph {
        graph_id: "graph:tiered-scoring-v4".into(),
        nodes: vec![
            SkillGraphNode {
                node_id: "raw".into(),
                capability: "forge.intel.skill_raw_score@1".into(),
                input_template: json!({"args": "$input"}),
            },
            SkillGraphNode {
                node_id: "clamped".into(),
                capability: "forge.intel.skill_clamp_tier@1".into(),
                input_template: json!({"args": ["$node:raw.result", 25]}),
            },
        ],
        output_node_id: "clamped".into(),
    };

    let res = execute_skill_graph(&graph, &json!([10, 5]), &table, Duration::from_secs(5)).unwrap();
    assert_eq!(res.output["result"], json!(25));
    assert_eq!(res.witnesses.len(), 2);
    assert!(res.all_witnesses_verified);
}
