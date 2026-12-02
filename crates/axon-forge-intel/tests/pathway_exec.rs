//! Tests for the Pathway runtime executor (`pathway::exec`) and read-only
//! CX-34 capability projection (`registry::CapabilityProjection`).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axon_forge_intel::contracts::{
    Effect, ExecutionStatus, Fallback, ForgePrimitiveKind, SideEffects,
};
use axon_forge_intel::primitive::Table;
use axon_forge_intel::pathway::{
    compile, execute_pathway, ops, rewrite, CompositionState, DispatchError, InputPort, MemoCache,
    NodeDeterminism, PathwayRunContext, PathwaySource, PortRef, RewriteRequest, SourceEdge,
    SourceNode, TableDispatcher,
};
use axon_forge_intel::proc::CancelToken;
use axon_forge_intel::registry::CapabilityProjection;
use serde_json::json;

const EV_REF: &str = "cl22:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const PROV_REF: &str = "cl22:fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

fn pure_node(
    id: &str,
    cap: &str,
    inputs: Vec<InputPort>,
    outputs: Vec<&str>,
    memoized: bool,
) -> SourceNode {
    SourceNode {
        node_id: id.into(),
        capability_ref: cap.into(),
        inputs,
        outputs: outputs.into_iter().map(str::to_string).collect(),
        effect: Effect::Pure,
        determinism: NodeDeterminism::Deterministic,
        max_iterations: Some(1),
        loop_head: false,
        cancellation_point: false,
        audit_record_refs: Vec::new(),
        obligation_refs: Vec::new(),
        memoized,
    }
}

fn arith_pathway(memoized_mul: bool) -> PathwaySource {
    // Computes (x + 3) * (2 + 5) = (x + 3) * 7
    PathwaySource {
        id: "demo.arith".into(),
        revision: "1".into(),
        nodes: vec![
            pure_node(
                "add_x",
                "pathway.op.add@1",
                vec![InputPort::open(ops::INT_TYPE), InputPort::pinned(ops::INT_TYPE, 3)],
                vec![ops::INT_TYPE],
                false,
            ),
            pure_node(
                "const_sum",
                "pathway.op.add@1",
                vec![
                    InputPort::pinned(ops::INT_TYPE, 2),
                    InputPort::pinned(ops::INT_TYPE, 5),
                ],
                vec![ops::INT_TYPE],
                false,
            ),
            pure_node(
                "mul_out",
                "pathway.op.mul@1",
                vec![InputPort::open(ops::INT_TYPE), InputPort::open(ops::INT_TYPE)],
                vec![ops::INT_TYPE],
                memoized_mul,
            ),
        ],
        edges: vec![
            SourceEdge {
                from: PortRef::new("add_x", 0),
                to: PortRef::new("mul_out", 0),
                type_ref: ops::INT_TYPE.into(),
                condition_ref: None,
            },
            SourceEdge {
                from: PortRef::new("const_sum", 0),
                to: PortRef::new("mul_out", 1),
                type_ref: ops::INT_TYPE.into(),
                condition_ref: None,
            },
        ],
        entry: "add_x".into(),
        outputs: vec![PortRef::new("mul_out", 0)],
        fallback: Fallback::Refuse,
        verification_obligation_refs: vec!["ob:arith".into()],
        applied_rewrites: Vec::new(),
        provenance_ref: PROV_REF.into(),
    }
}

#[test]
fn compiled_and_constant_folded_pathways_produce_identical_outputs() {
    let proj = CapabilityProjection::from_builtin_table().unwrap();
    let table = Table::builtin().unwrap();
    let dispatcher = TableDispatcher::new(&table);
    let ctx = PathwayRunContext::within("env:v1", "scope:test", Duration::from_secs(10));
    let cancel = CancelToken::new();

    let compiled = compile(&arith_pathway(false), proj.projection_ref()).unwrap();
    // Fold the constant `const_sum` node and verify both graphs execute to identical outputs.
    let folded = rewrite(
        &compiled,
        &RewriteRequest::ConstantFolding {
            node: "const_sum".into(),
        },
        EV_REF,
    )
    .unwrap();

    for x in [-10, 0, 4, 19] {
        let r1 = execute_pathway(&compiled, &[json!(x)], &dispatcher, None, &ctx, &cancel).unwrap();
        let r2 = execute_pathway(&folded, &[json!(x)], &dispatcher, None, &ctx, &cancel).unwrap();
        assert_eq!(r1.status, ExecutionStatus::Success);
        assert_eq!(r2.status, ExecutionStatus::Success);
        assert_eq!(r1.composition_state, CompositionState::CompleteComposition);
        assert_eq!(r1.outputs, Some(vec![json!((x + 3) * 7)]));
        assert_eq!(r1.outputs, r2.outputs);
    }
}

#[test]
fn ipo08_memoization_caches_by_inputs_env_and_scope() {
    let proj = CapabilityProjection::from_builtin_table().unwrap();
    let table = Table::builtin().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = Arc::clone(&calls);

    let src = PathwaySource {
        id: "demo.memo".into(),
        revision: "1".into(),
        nodes: vec![pure_node(
            "n1",
            "custom.double@1",
            vec![InputPort::open("type.int@1")],
            vec!["type.int@1"],
            false,
        )],
        edges: Vec::new(),
        entry: "n1".into(),
        outputs: vec![PortRef::new("n1", 0)],
        fallback: Fallback::Refuse,
        verification_obligation_refs: vec!["ob:memo".into()],
        applied_rewrites: Vec::new(),
        provenance_ref: PROV_REF.into(),
    };
    let compiled_plain = compile(&src, proj.projection_ref()).unwrap();
    let compiled = rewrite(
        &compiled_plain,
        &RewriteRequest::Memoization { node: "n1".into() },
        EV_REF,
    )
    .unwrap();
    let dispatcher = TableDispatcher::new(&table).with_handler("custom.double@1", move |ins, _, _| {
        calls_cb.fetch_add(1, Ordering::SeqCst);
        Ok(vec![json!(ins[0].as_i64().unwrap() * 2)])
    });

    let mut cache = MemoCache::new();
    let cancel = CancelToken::new();
    let ctx1 = PathwayRunContext::within("env:digest-a", "scope:alpha", Duration::from_secs(10));

    // Run 1: miss -> invokes handler once.
    let r1 = execute_pathway(&compiled, &[json!(21)], &dispatcher, Some(&mut cache), &ctx1, &cancel)
        .unwrap();
    assert_eq!(r1.outputs, Some(vec![json!(42)]));
    assert_eq!((r1.memo_hits, r1.memo_misses), (0, 1));
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Run 2 (same input, env, scope): hit -> handler NOT called again!
    let r2 = execute_pathway(&compiled, &[json!(21)], &dispatcher, Some(&mut cache), &ctx1, &cancel)
        .unwrap();
    assert_eq!(r2.outputs, Some(vec![json!(42)]));
    assert_eq!((r2.memo_hits, r2.memo_misses), (1, 0));
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Run 3 (different env_digest): invalidates -> miss!
    let ctx_env2 = PathwayRunContext::within("env:digest-b", "scope:alpha", Duration::from_secs(10));
    let r3 = execute_pathway(
        &compiled,
        &[json!(21)],
        &dispatcher,
        Some(&mut cache),
        &ctx_env2,
        &cancel,
    )
    .unwrap();
    assert_eq!((r3.memo_hits, r3.memo_misses), (0, 1));
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    // Run 4 (different scope_id): invalidates -> miss!
    let ctx_scope2 =
        PathwayRunContext::within("env:digest-a", "scope:beta", Duration::from_secs(10));
    let r4 = execute_pathway(
        &compiled,
        &[json!(21)],
        &dispatcher,
        Some(&mut cache),
        &ctx_scope2,
        &cancel,
    )
    .unwrap();
    assert_eq!((r4.memo_hits, r4.memo_misses), (0, 1));
    assert_eq!(calls.load(Ordering::SeqCst), 3);
}

#[test]
fn pathway_executes_builtin_primitive_fallback_and_cancellation() {
    let proj = CapabilityProjection::from_builtin_table().unwrap();
    let table = Table::builtin().unwrap();

    // Execute ExactCalculator directly inside a Pathway!
    let calc_src = PathwaySource {
        id: "demo.calc".into(),
        revision: "1".into(),
        nodes: vec![pure_node(
            "calc",
            "forge.intel.exact_calculator@1",
            vec![InputPort::open("type.expr@1")],
            vec!["type.result@1"],
            false,
        )],
        edges: Vec::new(),
        entry: "calc".into(),
        outputs: vec![PortRef::new("calc", 0)],
        fallback: Fallback::Capability {
            capability_ref: "custom.fallback@1".into(),
        },
        verification_obligation_refs: vec!["ob:calc".into()],
        applied_rewrites: Vec::new(),
        provenance_ref: PROV_REF.into(),
    };
    let compiled = compile(&calc_src, proj.projection_ref()).unwrap();
    let dispatcher = TableDispatcher::new(&table).with_handler("custom.fallback@1", |_, _, _| {
        Ok(vec![json!({"fallback": true})])
    });
    let ctx = PathwayRunContext::within("env:1", "scope:1", Duration::from_secs(10));

    // Applicable input: runs ExactCalculator -> CompleteComposition.
    let ok = execute_pathway(
        &compiled,
        &[json!({"expression": "1/4 + 3/4"})],
        &dispatcher,
        None,
        &ctx,
        &CancelToken::new(),
    )
    .unwrap();
    assert_eq!(ok.status, ExecutionStatus::Success);
    assert_eq!(ok.composition_state, CompositionState::CompleteComposition);
    assert_eq!(ok.outputs.as_ref().unwrap()[0]["rational"], json!("1"));

    // Unsupported input (`sin(x)`): cleanly triggers Fallback::Capability -> GenerateFallback!
    let fb = execute_pathway(
        &compiled,
        &[json!({"expression": "sin(x)"})],
        &dispatcher,
        None,
        &ctx,
        &CancelToken::new(),
    )
    .unwrap();
    assert_eq!(fb.status, ExecutionStatus::Success);
    assert_eq!(fb.composition_state, CompositionState::GenerateFallback);
    assert_eq!(fb.fallback_used.as_deref(), Some("custom.fallback@1"));
    assert_eq!(fb.outputs, Some(vec![json!({"fallback": true})]));

    // Cancelled token: stops cleanly with no output.
    let cancelled = CancelToken::new();
    cancelled.cancel();
    let stop = execute_pathway(
        &compiled,
        &[json!({"expression": "1 + 1"})],
        &dispatcher,
        None,
        &ctx,
        &cancelled,
    )
    .unwrap();
    assert_eq!(stop.status, ExecutionStatus::Cancelled);
    assert!(stop.outputs.is_none());

    // Ensure DispatchError::Unsupported with Fallback::Refuse returns NoSuitableCandidate.
    let mut refuse_src = calc_src;
    refuse_src.fallback = Fallback::Refuse;
    let compiled_refuse = compile(&refuse_src, proj.projection_ref()).unwrap();
    let refused = execute_pathway(
        &compiled_refuse,
        &[json!({"expression": "sin(x)"})],
        &dispatcher,
        None,
        &ctx,
        &CancelToken::new(),
    )
    .unwrap();
    assert_eq!(refused.status, ExecutionStatus::Unsupported);
    assert_eq!(refused.composition_state, CompositionState::NoSuitableCandidate);
    assert!(refused.outputs.is_none());
    let _ = DispatchError::Unsupported("ok".into());
}

#[test]
fn capability_projection_resolves_revisions_and_checks_dependency_closure() {
    let proj = CapabilityProjection::from_builtin_table().unwrap();
    assert!(proj.projection_ref().starts_with("cl22:"));
    assert_eq!(proj.capability_keys().len(), 9);

    let calc = proj
        .resolve_primitive("forge.intel.exact_calculator@1")
        .unwrap();
    assert_eq!(calc.id, "forge.intel.exact_calculator");
    assert!(proj
        .resolve_primitive("forge.intel.exact_calculator@2")
        .is_err());

    let pure_fns = proj.query_primitives(
        Some(ForgePrimitiveKind::DeterministicFunction),
        Some(SideEffects::None),
    );
    assert_eq!(pure_fns.len(), 3);

    // Dependency closure passes for built-in ops pathway.
    let compiled_ok = compile(&arith_pathway(false), proj.projection_ref()).unwrap();
    let deps = proj.resolve_dependencies(compiled_ok.graph()).unwrap();
    assert_eq!(deps.len(), 2);

    // Dependency closure refuses pathway referencing unknown capability!
    let bad_src = PathwaySource {
        id: "demo.missing".into(),
        revision: "1".into(),
        nodes: vec![pure_node(
            "n1",
            "forge.intel.nonexistent@1",
            vec![InputPort::open("t@1")],
            vec!["t@1"],
            false,
        )],
        edges: Vec::new(),
        entry: "n1".into(),
        outputs: vec![PortRef::new("n1", 0)],
        fallback: Fallback::Refuse,
        verification_obligation_refs: vec!["ob:1".into()],
        applied_rewrites: Vec::new(),
        provenance_ref: PROV_REF.into(),
    };
    let compiled_bad = compile(&bad_src, proj.projection_ref()).unwrap();
    let err = proj.resolve_dependencies(compiled_bad.graph()).unwrap_err();
    assert!(err.to_string().contains("forge.intel.nonexistent@1"), "{err}");
}
