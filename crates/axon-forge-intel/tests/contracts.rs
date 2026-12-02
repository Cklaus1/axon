//! FI-1: the nine contracts against the PKG fixtures and schemas.
//!
//! Fixture parity is asserted on the schema layer only: the fixture bases use
//! placeholder references (`fixture:evidence`) that the semantic layer refuses
//! by design.

mod common;

use std::collections::BTreeSet;
use std::fmt::Debug;

use axon_forge_intel::contracts::{
    document_ref, document_ref_of_value, validate, validate_and_check, BreakEven,
    CapabilityRevision, Contract, ContractKind, ExperimentRef, IntelligenceEvidencePayload,
    IntelligenceExperimentProfile, IntelligenceStrategyProfile, Metric, ForgePrimitiveManifest,
    PathwayGraph, PerformanceReportPayload, Ref, RuntimeSeamCapabilities, VerificationStatus,
    WeightSpaceBinding, WeightSpaceCore,
};
use axon_forge_intel::contracts::{ExecutionStatus, ReaderKind};
use axon_forge_intel::error::ForgeError;
use axon_forge_intel::perf::{CandidateClaim, Measurement, ModelUsage, ReportRef};
use serde_json::{json, Value};

use common::{pkg_dir, read_json, scrambled_text, SplitMix64, SEEDS};

/// Measured on the package at `forge-v0.4`; the floors of the parity test.
const BASES: usize = 9;
const CASES: usize = 51;
const SCHEMA_VECTORS: usize = 23;
const REJECTING_CASES: usize = 40;

const HEX: &str = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";

fn fixtures() -> Value {
    read_json(&pkg_dir().join("conformance/fixtures.json"))
}

fn base(kind: ContractKind) -> Value {
    fixtures()["bases"][kind.as_str()].clone()
}

fn text(value: &Value) -> String {
    serde_json::to_string(value).unwrap()
}

/// The fixture path walk, as `tools/validate_package.py` does it: `.`-separated,
/// a numeric part indexes an array.
fn parent<'a>(doc: &'a mut Value, path: &str) -> (&'a mut Value, String) {
    let mut parts: Vec<&str> = path.split('.').collect();
    let last = parts.pop().unwrap().to_string();
    let mut node = doc;
    for part in parts {
        node = match node {
            Value::Array(items) => &mut items[part.parse::<usize>().unwrap()],
            Value::Object(map) => map
                .get_mut(part)
                .unwrap_or_else(|| panic!("fixture path {path}: no {part}")),
            other => panic!("fixture path {path}: {part} under {other}"),
        };
    }
    (node, last)
}

fn set(doc: &mut Value, path: &str, value: Value) {
    let (node, last) = parent(doc, path);
    match node {
        Value::Array(items) => items[last.parse::<usize>().unwrap()] = value,
        Value::Object(map) => {
            map.insert(last, value);
        }
        other => panic!("set {path}: under {other}"),
    }
}

fn delete(doc: &mut Value, path: &str) {
    let (node, last) = parent(doc, path);
    match node {
        Value::Array(items) => {
            items.remove(last.parse::<usize>().unwrap());
        }
        Value::Object(map) => {
            assert!(map.remove(&last).is_some(), "delete {path}: absent");
        }
        other => panic!("delete {path}: under {other}"),
    }
}

fn with(kind: ContractKind, path: &str, value: Value) -> Value {
    let mut doc = base(kind);
    set(&mut doc, path, value);
    doc
}

fn without(kind: ContractKind, path: &str) -> Value {
    let mut doc = base(kind);
    delete(&mut doc, path);
    doc
}

#[track_caller]
fn schema_refuses(kind: ContractKind, doc: &Value, path: &str) {
    match validate(kind, &text(doc)) {
        Err(ForgeError::Schema {
            kind: k, path: p, ..
        }) => {
            assert_eq!(k, kind.as_str());
            assert_eq!(p, path, "refusal path for {doc}");
        }
        other => panic!("expected a schema refusal at {path}, got {other:?} for {doc}"),
    }
    // "Refuses" also means the next valid call succeeds.
    validate(kind, &text(&base(kind))).unwrap();
}

#[track_caller]
fn schema_accepts(kind: ContractKind, doc: &Value) {
    if let Err(e) = validate(kind, &text(doc)) {
        panic!("expected acceptance, got {e} for {doc}");
    }
}

// ---------------------------------------------------------------- parity

#[test]
fn fixture_parity_on_the_schema_layer() {
    let fixtures = fixtures();
    let bases = fixtures["bases"].as_object().unwrap();
    let cases = fixtures["cases"].as_array().unwrap();
    assert_eq!(bases.len(), BASES, "fixture bases");
    assert_eq!(cases.len(), CASES, "fixture cases");
    let kinds: BTreeSet<&str> = ContractKind::ALL.iter().map(|k| k.as_str()).collect();
    assert_eq!(
        bases.keys().map(String::as_str).collect::<BTreeSet<_>>(),
        kinds,
        "one base per contract kind"
    );

    let mut vectors = BTreeSet::new();
    let mut rejecting = 0;
    let mut accepting_kinds = BTreeSet::new();
    for (index, case) in cases.iter().enumerate() {
        let name = case["schema"].as_str().unwrap();
        let kind = ContractKind::from_wire(name).unwrap_or_else(|| panic!("case {index}: {name}"));
        let expect = case["expect"].as_bool().unwrap();
        let unmutated = &bases[name];
        let mut doc = unmutated.clone();
        if let Some(sets) = case.get("set") {
            for (path, value) in sets.as_object().unwrap() {
                set(&mut doc, path, value.clone());
            }
        }
        if let Some(deletes) = case.get("delete") {
            for path in deletes.as_array().unwrap() {
                delete(&mut doc, path.as_str().unwrap());
            }
        }
        let got = validate(kind, &text(&doc));
        assert_eq!(
            got.is_ok(),
            expect,
            "case {index} {} {name}: expected valid={expect}, got {got:?}",
            case["vector"]
        );
        if expect {
            accepting_kinds.insert(name);
        } else {
            rejecting += 1;
            assert!(
                matches!(got, Err(ForgeError::Schema { .. })),
                "case {index}: refused by the wrong layer: {got:?}"
            );
            assert_ne!(
                &doc, unmutated,
                "case {index}: the mutation changed nothing"
            );
            validate(kind, &text(unmutated))
                .unwrap_or_else(|e| panic!("case {index}: unmutated base refused: {e}"));
        }
        vectors.insert(case["vector"].as_str().unwrap().to_string());
    }
    assert_eq!(rejecting, REJECTING_CASES, "rejecting cases");
    assert_eq!(accepting_kinds, kinds, "every kind has an accepted case");

    let listed = read_json(&pkg_dir().join("conformance/vectors/core.json"));
    let schema_vectors: BTreeSet<String> = listed
        .as_array()
        .unwrap()
        .iter()
        .filter(|v| v["checked_by"] == "schema")
        .map(|v| v["id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(vectors.len(), SCHEMA_VECTORS, "vectors exercised");
    assert_eq!(
        vectors, schema_vectors,
        "exactly the schema-checked vectors I001-I023"
    );
}

// ------------------------------------------------- crate-own schema cases

#[test]
fn patterns_are_enforced() {
    use ContractKind::*;
    for kind in [
        ForgePrimitiveManifest,
        PathwayGraph,
        WeightSpaceCore,
        WeightSpaceBinding,
    ] {
        for bad in ["", "Math.x", "1x", "a b", "é", &"a".repeat(129)] {
            schema_refuses(kind, &with(kind, "id", json!(bad)), "$.id");
        }
        for good in ["a", "a.b_c-9", &"a".repeat(128)] {
            schema_accepts(kind, &with(kind, "id", json!(good)));
        }
    }
    let upper = format!("sha256:{}", HEX.to_uppercase());
    let short = format!("sha256:{}", &HEX[1..]);
    let scheme = format!("cl22:{HEX}");
    for bad in [upper.as_str(), short.as_str(), scheme.as_str(), HEX] {
        schema_refuses(
            ForgePrimitiveManifest,
            &with(
                ForgePrimitiveManifest,
                "implementations.0.artifact_digest",
                json!(bad),
            ),
            "$.implementations[0].artifact_digest",
        );
        schema_refuses(
            WeightSpaceCore,
            &with(WeightSpaceCore, "ir_digest", json!(bad)),
            "$.ir_digest",
        );
        schema_refuses(
            WeightSpaceBinding,
            &with(
                WeightSpaceBinding,
                "host.model_checkpoint_digest",
                json!(bad),
            ),
            "$.host.model_checkpoint_digest",
        );
        schema_refuses(
            WeightSpaceBinding,
            &with(WeightSpaceBinding, "host.chat_template_digest", json!(bad)),
            "$.host.chat_template_digest",
        );
    }
    schema_accepts(
        WeightSpaceBinding,
        &with(
            WeightSpaceBinding,
            "host.chat_template_digest",
            json!(format!("sha256:{HEX}")),
        ),
    );
    for bad in ["", "01", "1.", ".5", "+1", "1e3", "-", "1,0", " 1", "--1"] {
        schema_refuses(
            PerformanceReportPayload,
            &with(
                PerformanceReportPayload,
                "arms.0.metrics.wall_ms_p50",
                json!({"value": bad, "unit": "ms"}),
            ),
            "$.arms[0].metrics.wall_ms_p50.value",
        );
    }
    for good in [
        "0",
        "-0",
        "-12.050",
        "0.0",
        "123456789012345678901234567890.5",
    ] {
        schema_accepts(
            PerformanceReportPayload,
            &with(
                PerformanceReportPayload,
                "lifecycle_costs.discovery",
                json!({"value": good, "unit": "USD"}),
            ),
        );
    }
    for bad in ["", "-1", "1.0", "0x10", "1e3"] {
        schema_refuses(
            WeightSpaceCore,
            &with(
                WeightSpaceCore,
                "numeric_profile.max_abs_intermediate",
                json!(bad),
            ),
            "$.numeric_profile.max_abs_intermediate",
        );
    }
    schema_accepts(
        WeightSpaceCore,
        &with(
            WeightSpaceCore,
            "numeric_profile.max_abs_intermediate",
            json!("007"),
        ),
    );
}

#[test]
fn min_length_is_enforced() {
    use ContractKind::*;
    let cases: &[(ContractKind, &str, &str)] = &[
        (ForgePrimitiveManifest, "revision", "$.revision"),
        (
            ForgePrimitiveManifest,
            "contract.semantics_ref",
            "$.contract.semantics_ref",
        ),
        (
            ForgePrimitiveManifest,
            "applicability_guard_ref",
            "$.applicability_guard_ref",
        ),
        (
            IntelligenceEvidencePayload,
            "axon_evidence_ref",
            "$.axon_evidence_ref",
        ),
        (
            IntelligenceExperimentProfile,
            "axon_experiment_ref",
            "$.axon_experiment_ref",
        ),
        (
            IntelligenceStrategyProfile,
            "strategy_ref",
            "$.strategy_ref",
        ),
        (
            PathwayGraph,
            "nodes.1.capability_ref",
            "$.nodes[1].capability_ref",
        ),
        (PathwayGraph, "entry", "$.entry"),
        (
            WeightSpaceCore,
            "native_reference_ref",
            "$.native_reference_ref",
        ),
        (
            WeightSpaceBinding,
            "requested_sites.0.site",
            "$.requested_sites[0].site",
        ),
        (
            WeightSpaceBinding,
            "native_fallback_ref",
            "$.native_fallback_ref",
        ),
        (PerformanceReportPayload, "arms.1.arm", "$.arms[1].arm"),
        (
            PerformanceReportPayload,
            "lifecycle_costs.evaluation.unknown_reason",
            "$.lifecycle_costs.evaluation.unknown_reason",
        ),
        (RuntimeSeamCapabilities, "runtime", "$.runtime"),
    ];
    for (kind, fixture_path, path) in cases {
        schema_refuses(*kind, &with(*kind, fixture_path, json!("")), path);
        // A string where the schema says string; a number is not one.
        schema_refuses(*kind, &with(*kind, fixture_path, json!(1)), path);
    }
    // The schema sets no minimum length on these.
    schema_accepts(
        PerformanceReportPayload,
        &with(
            PerformanceReportPayload,
            "measurement_limitations",
            json!([""]),
        ),
    );
    schema_accepts(
        WeightSpaceBinding,
        &with(
            WeightSpaceBinding,
            "packaging.learned_component_refs",
            json!([""]),
        ),
    );
}

#[test]
fn minimum_and_integer_type_are_enforced() {
    use ContractKind::*;
    let cases: &[(ContractKind, &str, &str, u64)] = &[
        (
            IntelligenceStrategyProfile,
            "bounds.max_depth",
            "$.bounds.max_depth",
            0,
        ),
        (
            IntelligenceStrategyProfile,
            "bounds.max_concurrent_children",
            "$.bounds.max_concurrent_children",
            1,
        ),
        (
            IntelligenceStrategyProfile,
            "bounds.max_iterations",
            "$.bounds.max_iterations",
            1,
        ),
        (
            IntelligenceStrategyProfile,
            "bounds.max_retries",
            "$.bounds.max_retries",
            0,
        ),
        (
            IntelligenceStrategyProfile,
            "waves.0.wave",
            "$.waves[0].wave",
            0,
        ),
        (
            IntelligenceStrategyProfile,
            "waves.1.max_fan_out",
            "$.waves[1].max_fan_out",
            1,
        ),
        (
            PathwayGraph,
            "nodes.0.max_iterations",
            "$.nodes[0].max_iterations",
            1,
        ),
        (
            PerformanceReportPayload,
            "arms.0.tasks_total",
            "$.arms[0].tasks_total",
            1,
        ),
        (
            PerformanceReportPayload,
            "arms.0.abstained",
            "$.arms[0].abstained",
            0,
        ),
        (
            PerformanceReportPayload,
            "arms.0.metrics.wall_ms_p50.sample_count",
            "$.arms[0].metrics.wall_ms_p50.sample_count",
            1,
        ),
        (
            PerformanceReportPayload,
            "break_even_requests",
            "$.break_even_requests",
            1,
        ),
        (
            RuntimeSeamCapabilities,
            "executor_abi_version",
            "$.executor_abi_version",
            0,
        ),
        (
            WeightSpaceBinding,
            "state.max_register_bytes",
            "$.state.max_register_bytes",
            0,
        ),
        (
            WeightSpaceBinding,
            "state.history_window_tokens",
            "$.state.history_window_tokens",
            0,
        ),
    ];
    for (kind, fixture_path, path, minimum) in cases {
        schema_accepts(*kind, &with(*kind, fixture_path, json!(minimum)));
        schema_refuses(*kind, &with(*kind, fixture_path, json!(-1)), path);
        if *minimum > 0 {
            schema_refuses(*kind, &with(*kind, fixture_path, json!(minimum - 1)), path);
        }
        for not_integer in [json!("1"), json!(true), json!([1]), json!({})] {
            schema_refuses(*kind, &with(*kind, fixture_path, not_integer), path);
        }
    }
}

#[test]
fn unique_items_min_items_and_contains_are_enforced() {
    use ContractKind::*;
    schema_refuses(
        WeightSpaceCore,
        &with(
            WeightSpaceCore,
            "lowerings",
            json!(["native_integer", "native_integer"]),
        ),
        "$.lowerings",
    );
    schema_refuses(
        WeightSpaceCore,
        &with(
            WeightSpaceCore,
            "wire_types",
            json!(["bool", "register", "bool"]),
        ),
        "$.wire_types",
    );
    schema_refuses(
        WeightSpaceCore,
        &with(WeightSpaceCore, "wire_types", json!([])),
        "$.wire_types",
    );
    schema_refuses(
        WeightSpaceCore,
        &with(WeightSpaceCore, "wire_types", json!(["bool", "qubit"])),
        "$.wire_types[1]",
    );
    schema_refuses(
        WeightSpaceCore,
        &with(WeightSpaceCore, "exactness_evidence_refs", json!([])),
        "$.exactness_evidence_refs",
    );
    schema_refuses(
        IntelligenceStrategyProfile,
        &with(
            IntelligenceStrategyProfile,
            "termination",
            json!(["deadline", "deadline"]),
        ),
        "$.termination",
    );
    schema_refuses(
        IntelligenceStrategyProfile,
        &with(IntelligenceStrategyProfile, "termination", json!([])),
        "$.termination",
    );
    schema_refuses(
        IntelligenceStrategyProfile,
        &with(IntelligenceStrategyProfile, "waves", json!([])),
        "$.waves",
    );
    schema_refuses(
        IntelligenceEvidencePayload,
        &with(
            IntelligenceEvidencePayload,
            "methods",
            json!(["a", "b", "a"]),
        ),
        "$.methods",
    );
    schema_accepts(
        IntelligenceEvidencePayload,
        &with(IntelligenceEvidencePayload, "methods", json!(["a", "b"])),
    );
    // No `uniqueItems` in the schema for these: duplicates are schema-valid.
    schema_accepts(
        PerformanceReportPayload,
        &with(
            PerformanceReportPayload,
            "baselines",
            json!(["direct_native", "direct_native"]),
        ),
    );
    schema_refuses(
        ForgePrimitiveManifest,
        &with(ForgePrimitiveManifest, "implementations", json!([])),
        "$.implementations",
    );
    schema_refuses(
        PathwayGraph,
        &with(PathwayGraph, "nodes", json!([])),
        "$.nodes",
    );
    schema_accepts(PathwayGraph, &with(PathwayGraph, "edges", json!([])));
    let one_arm = json!([base(PerformanceReportPayload)["arms"][0]]);
    schema_refuses(
        PerformanceReportPayload,
        &with(PerformanceReportPayload, "arms", one_arm),
        "$.arms",
    );
    schema_refuses(
        WeightSpaceBinding,
        &with(WeightSpaceBinding, "requested_sites", json!([])),
        "$.requested_sites",
    );
    schema_refuses(
        IntelligenceExperimentProfile,
        &with(IntelligenceExperimentProfile, "hard_invariants", json!([])),
        "$.hard_invariants",
    );
}

#[test]
fn binding_conditional_rules() {
    let kind = ContractKind::WeightSpaceBinding;
    // trained_probe needs a separate learned component.
    schema_refuses(
        kind,
        &with(kind, "reader", json!({"kind": "trained_probe"})),
        "$.reader.learned_component_ref",
    );
    let probe = with(
        kind,
        "reader",
        json!({"kind": "trained_probe", "learned_component_ref": "np:probe"}),
    );
    schema_accepts(kind, &probe);
    let typed = WeightSpaceBinding::parse(&text(&probe)).unwrap();
    assert_eq!(typed.reader.kind, ReaderKind::TrainedProbe);
    assert_eq!(
        typed.reader.learned_component_ref.as_deref(),
        Some("np:probe")
    );
    assert_eq!(typed.reader.vocabulary_rows_validated, None);
    // The schema requires presence only; other readers may carry the field.
    schema_accepts(
        kind,
        &with(
            kind,
            "reader",
            json!({"kind": "token_table", "learned_component_ref": ""}),
        ),
    );
    schema_accepts(
        kind,
        &with(
            kind,
            "trigger",
            json!({"kind": "learned_gate", "learned_component_ref": "np:gate"}),
        ),
    );
    schema_accepts(
        kind,
        &with(
            kind,
            "writer",
            json!({"kind": "final_norm_direction", "margin_evidence_ref": "ev:margin"}),
        ),
    );
    // latent_replace with margin evidence is still research-only.
    schema_refuses(
        kind,
        &with(
            kind,
            "writer",
            json!({"kind": "latent_replace", "margin_evidence_ref": "e"}),
        ),
        "$.research_only",
    );
    // The two packaging constants and the state scope are fixed.
    schema_refuses(
        kind,
        &with(kind, "packaging.identity_domain", json!("FORGE-WSB/v2")),
        "$.packaging.identity_domain",
    );
    schema_refuses(
        kind,
        &with(kind, "packaging.canonical_json_profile", json!("cl22")),
        "$.packaging.canonical_json_profile",
    );
    schema_refuses(kind, &without(kind, "state.scope"), "$.state.scope");
    schema_refuses(
        kind,
        &with(kind, "schema", json!("forge.intel.ws-core/1")),
        "$.schema",
    );
}

#[test]
fn evidence_conditional_rules() {
    let kind = ContractKind::IntelligenceEvidencePayload;
    for status in ["ERROR", "TIMEOUT", "CANCELLED", "UNSUPPORTED"] {
        schema_refuses(
            kind,
            &with(kind, "execution_status", json!(status)),
            "$.execution_status",
        );
    }
    // I007 holds for a FAIL too, and for each of E3, E4, E5.
    for class in ["E3", "E4", "E5"] {
        for verdict in ["PASS", "FAIL"] {
            let mut doc = base(kind);
            set(&mut doc, "evidence_class", json!(class));
            set(&mut doc, "verification_status", json!(verdict));
            schema_accepts(kind, &doc);
            // The schema requires presence only; `false` is left to the
            // semantic layer.
            let mut dependent = doc.clone();
            set(
                &mut dependent,
                "oracle_independent_of_candidate",
                json!(false),
            );
            set(&mut dependent, "axon_evidence_ref", json!(cl22_ref()));
            semantic_refuses::<IntelligenceEvidencePayload>(
                &dependent,
                "$.oracle_independent_of_candidate",
            );
            delete(&mut doc, "oracle_independent_of_candidate");
            schema_refuses(kind, &doc, "$.oracle_independent_of_candidate");
        }
    }
    // Below E3, or without a verdict, the three fields are optional.
    for (class, verdict) in [
        ("E2", "PASS"),
        ("E0", "FAIL"),
        ("E5", "INCONCLUSIVE"),
        ("E4", "NOT_RUN"),
    ] {
        let mut doc = base(kind);
        set(&mut doc, "evidence_class", json!(class));
        set(&mut doc, "verification_status", json!(verdict));
        for field in [
            "oracle_ref",
            "oracle_independent_of_candidate",
            "external_execution_ref",
        ] {
            delete(&mut doc, field);
        }
        schema_accepts(kind, &doc);
    }
    schema_refuses(
        kind,
        &with(kind, "observations", json!([])),
        "$.observations",
    );
    schema_refuses(
        kind,
        &with(kind, "evidence_class", json!("E6")),
        "$.evidence_class",
    );
    schema_refuses(kind, &with(kind, "kind", json!("vibes")), "$.kind");
}

#[test]
fn positional_arrays_variant_nulls_and_one_of_siblings_are_refused() {
    use ContractKind::*;
    // A positional array where an object is required: at the root and nested.
    for kind in ContractKind::ALL {
        let doc = base(*kind);
        let positional = Value::Array(doc.as_object().unwrap().values().cloned().collect());
        schema_refuses(*kind, &positional, "$");
        schema_refuses(*kind, &json!(null), "$");
        schema_refuses(*kind, &json!("x"), "$");
    }
    schema_refuses(
        ForgePrimitiveManifest,
        &with(
            ForgePrimitiveManifest,
            "contract",
            json!(["fixture:in", "fixture:out", "fixture:s"]),
        ),
        "$.contract",
    );
    schema_refuses(
        ForgePrimitiveManifest,
        &with(
            ForgePrimitiveManifest,
            "implementations.0",
            json!([
                "ref",
                "native_cpu",
                format!("sha256:{HEX}"),
                "exact_rational",
                false
            ]),
        ),
        "$.implementations[0]",
    );
    schema_refuses(
        IntelligenceStrategyProfile,
        &with(IntelligenceStrategyProfile, "bounds", json!([1, 4, 6, 2])),
        "$.bounds",
    );
    schema_refuses(
        PathwayGraph,
        &with(
            PathwayGraph,
            "edges.0",
            json!(["normalize", "compare", "t"]),
        ),
        "$.edges[0]",
    );
    schema_refuses(
        WeightSpaceBinding,
        &with(WeightSpaceBinding, "state", json!(["request", 4096, 64])),
        "$.state",
    );
    schema_refuses(
        RuntimeSeamCapabilities,
        &with(
            RuntimeSeamCapabilities,
            "operations",
            json!(vec!["unknown"; 8]),
        ),
        "$.operations",
    );
    // An array where a string or enum is required, and the reverse.
    schema_refuses(
        PathwayGraph,
        &with(PathwayGraph, "nodes", json!({"0": {}})),
        "$.nodes",
    );
    schema_refuses(
        WeightSpaceCore,
        &with(
            WeightSpaceCore,
            "exactness",
            json!(["proved_within_domain"]),
        ),
        "$.exactness",
    );

    // `{"variant": null}`: the externally tagged spelling of an enum.
    for bad in [
        json!({"refuse": null}),
        json!({"Refuse": null}),
        json!({"mode": null}),
        json!("refuse"),
        json!(null),
        json!({"capability": {"capability_ref": "a@1"}}),
    ] {
        for kind in [ForgePrimitiveManifest, PathwayGraph] {
            assert!(
                matches!(
                    validate(kind, &text(&with(kind, "fallback", bad.clone()))),
                    Err(ForgeError::Schema { ref path, .. }) if path.starts_with("$.fallback")
                ),
                "{kind}: fallback {bad} accepted"
            );
        }
    }
    for bad in [
        json!({"Unknown": null}),
        json!({"unknown": {"unknown_reason": "r"}}),
        json!({"Known": {"value": "1", "unit": "ms"}}),
        json!(null),
        json!("1"),
        json!(["1", "ms"]),
    ] {
        assert!(
            matches!(
                validate(
                    PerformanceReportPayload,
                    &text(&with(PerformanceReportPayload, "lifecycle_costs.discovery", bad.clone()))
                ),
                Err(ForgeError::Schema { ref path, .. }) if path.starts_with("$.lifecycle_costs.discovery")
            ),
            "metric {bad} accepted"
        );
    }
    schema_refuses(
        ForgePrimitiveManifest,
        &with(
            ForgePrimitiveManifest,
            "kind",
            json!({"deterministic_function": null}),
        ),
        "$.kind",
    );
    schema_refuses(
        PerformanceReportPayload,
        &with(
            PerformanceReportPayload,
            "recommendation",
            json!({"HOLD": null}),
        ),
        "$.recommendation",
    );
    schema_refuses(
        RuntimeSeamCapabilities,
        &with(
            RuntimeSeamCapabilities,
            "operations.cancel_ack",
            json!({"supported": null}),
        ),
        "$.operations.cancel_ack",
    );
    schema_refuses(
        PerformanceReportPayload,
        &with(
            PerformanceReportPayload,
            "break_even_requests",
            json!({"Requests": 3}),
        ),
        "$.break_even_requests",
    );

    // A sibling beside a `oneOf` branch.
    for kind in [ForgePrimitiveManifest, PathwayGraph] {
        schema_refuses(
            kind,
            &with(
                kind,
                "fallback",
                json!({"mode": "refuse", "capability_ref": "a@1"}),
            ),
            "$.fallback.capability_ref",
        );
        schema_refuses(
            kind,
            &with(
                kind,
                "fallback",
                json!({"mode": "capability", "capability_ref": "a@1", "x": 1}),
            ),
            "$.fallback.x",
        );
        schema_refuses(
            kind,
            &with(kind, "fallback", json!({"mode": "capability"})),
            "$.fallback.capability_ref",
        );
        schema_accepts(
            kind,
            &with(
                kind,
                "fallback",
                json!({"mode": "capability", "capability_ref": "a@1"}),
            ),
        );
    }
    schema_refuses(
        PerformanceReportPayload,
        &with(
            PerformanceReportPayload,
            "lifecycle_costs.discovery",
            json!({"value": null, "unknown_reason": "r", "unit": "ms"}),
        ),
        "$.lifecycle_costs.discovery.unit",
    );
    schema_refuses(
        PerformanceReportPayload,
        &with(
            PerformanceReportPayload,
            "lifecycle_costs.discovery",
            json!({"value": "1", "unit": "ms", "unknown_reason": "r"}),
        ),
        "$.lifecycle_costs.discovery.unknown_reason",
    );
    schema_refuses(
        PerformanceReportPayload,
        &with(
            PerformanceReportPayload,
            "lifecycle_costs.discovery",
            json!({"value": null, "unknown_reason": "r", "sample_count": 3}),
        ),
        "$.lifecycle_costs.discovery.sample_count",
    );
    // The arm metric map is open in its keys and closed in its values.
    schema_accepts(
        PerformanceReportPayload,
        &with(
            PerformanceReportPayload,
            "arms.0.metrics.proposals_total",
            json!({"value": "12", "unit": "proposals"}),
        ),
    );
    schema_refuses(
        PerformanceReportPayload,
        &with(
            PerformanceReportPayload,
            "arms.0.metrics.proposals_total",
            json!(12),
        ),
        "$.arms[0].metrics.proposals_total",
    );
    schema_refuses(
        PerformanceReportPayload,
        &without(PerformanceReportPayload, "arms.0.metrics.tokens_forced"),
        "$.arms[0].metrics.tokens_forced",
    );
}

// ------------------------------------------------------------ extra proof

/// Per type: typed round trip, canonical bytes, reference stability, and the
/// three refusals. Returns the canonical bytes of the base.
fn critical_path<C: Contract + PartialEq + Debug>() -> Vec<u8> {
    let kind = C::KIND;
    let doc = base(kind);
    let typed = C::parse(&text(&doc)).unwrap_or_else(|e| panic!("{kind}: {e}"));
    assert_eq!(typed.to_value(), doc, "{kind}: to_value is the document");

    let bytes = typed.canonical_bytes().unwrap();
    let canonical = std::str::from_utf8(&bytes).unwrap();
    assert_eq!(
        C::parse(canonical).unwrap(),
        typed,
        "{kind}: parse(canonical bytes) == value"
    );
    assert_eq!(
        C::parse(canonical).unwrap().canonical_bytes().unwrap(),
        bytes,
        "{kind}: canonical bytes are a fixed point"
    );
    assert_eq!(
        bytes,
        axon_canonical::canonical_bytes(&doc).unwrap(),
        "{kind}: bytes are cl22 form"
    );

    let reference = (kind != ContractKind::WeightSpaceBinding).then(|| {
        let r = typed.doc_ref().unwrap();
        assert_eq!(r, axon_canonical::cl22(&bytes), "{kind}");
        assert!(
            Ref::parse(&r).is_some_and(|r| r.scheme() == "cl22"),
            "{kind}: {r}"
        );
        assert_eq!(document_ref(canonical).unwrap(), r, "{kind}");
        r
    });
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for round in 0..8 {
            let scrambled = scrambled_text(&doc, &mut rng);
            let again = C::parse(&scrambled)
                .unwrap_or_else(|e| panic!("{kind}: seed {seed:#x} round {round}: {e}"));
            assert_eq!(again, typed, "{kind}: seed {seed:#x} round {round}");
            assert_eq!(
                again.canonical_bytes().unwrap(),
                bytes,
                "{kind}: seed {seed:#x} round {round}: canonical bytes moved"
            );
            if let Some(r) = &reference {
                assert_eq!(
                    &again.doc_ref().unwrap(),
                    r,
                    "{kind}: seed {seed:#x} round {round}"
                );
                assert_eq!(
                    &document_ref(&scrambled).unwrap(),
                    r,
                    "{kind}: seed {seed:#x}"
                );
            }
        }
    }

    // A duplicate key: the same key twice at the root, both spellings.
    let first_key = doc.as_object().unwrap().keys().next().unwrap().clone();
    let first_value = text(&doc[&first_key]);
    let body = text(&doc);
    let duplicated = format!(
        "{{{}:{first_value},{}",
        serde_json::to_string(&first_key).unwrap(),
        &body[1..]
    );
    assert!(
        serde_json::from_str::<Value>(&duplicated).is_ok(),
        "{kind}: probe is JSON"
    );
    assert!(
        matches!(C::parse(&duplicated), Err(ForgeError::Json(ref m)) if m.contains("duplicate")),
        "{kind}: duplicate key accepted: {:?}",
        C::parse(&duplicated).map(|_| ())
    );
    // A float, where a float is not even a schema error (an unknown field
    // would be): inside the document, in place of the first value.
    let floated = format!("{{\"zz_float\":1.5,{}", &body[1..]);
    assert!(
        matches!(C::parse(&floated), Err(ForgeError::Json(_))),
        "{kind}: float accepted"
    );
    // An unknown field at the root.
    let mut unknown = doc.clone();
    set(&mut unknown, "zz_unknown", json!("x"));
    assert!(
        matches!(
            C::parse(&text(&unknown)),
            Err(ForgeError::Schema { ref path, .. }) if path == "$.zz_unknown"
        ),
        "{kind}: unknown field accepted"
    );
    // The next valid call succeeds.
    assert_eq!(C::parse(&body).unwrap(), typed);
    bytes
}

#[test]
fn critical_path_for_every_type() {
    let all = [
        critical_path::<ForgePrimitiveManifest>(),
        critical_path::<IntelligenceEvidencePayload>(),
        critical_path::<IntelligenceExperimentProfile>(),
        critical_path::<IntelligenceStrategyProfile>(),
        critical_path::<PathwayGraph>(),
        critical_path::<WeightSpaceCore>(),
        critical_path::<WeightSpaceBinding>(),
        critical_path::<PerformanceReportPayload>(),
        critical_path::<RuntimeSeamCapabilities>(),
    ];
    assert_eq!(all.len(), ContractKind::ALL.len());
    let distinct: BTreeSet<&Vec<u8>> = all.iter().collect();
    assert_eq!(distinct.len(), all.len(), "nine distinct documents");
}

#[test]
fn optional_fields_round_trip_when_present() {
    // Every optional property of every schema, present at once.
    let mut mm = base(ContractKind::ForgePrimitiveManifest);
    set(&mut mm, "contract.preconditions", json!(["p"]));
    set(&mut mm, "contract.postconditions", json!([]));
    set(&mut mm, "implementations.0.build_graph_ref", json!("bg"));
    set(&mut mm, "required_capabilities", json!(["cap"]));
    set(&mut mm, "resource_model_ref", json!("rm"));
    set(&mut mm, "known_limits", json!(["l"]));
    set(
        &mut mm,
        "fallback",
        json!({"mode": "capability", "capability_ref": "a.b@2"}),
    );
    let typed = ForgePrimitiveManifest::parse(&text(&mm)).unwrap();
    assert_eq!(typed.to_value(), mm);
    typed.check().unwrap();
    assert_eq!(
        typed.capability_revision(),
        CapabilityRevision::parse("math.rational_equivalence@1").unwrap()
    );

    let mut ev = base(ContractKind::IntelligenceEvidencePayload);
    set(&mut ev, "proposed_claim_type", json!("VerifiedProperty"));
    set(&mut ev, "methods", json!(["a", "b"]));
    set(&mut ev, "coverage", json!("all"));
    set(&mut ev, "assumptions", json!([]));
    set(&mut ev, "limits", json!(["x"]));
    set(
        &mut ev,
        "observations",
        json!({"agree": 3, "nested": {"k": [1, null, "s"]}}),
    );
    assert_eq!(
        IntelligenceEvidencePayload::parse(&text(&ev))
            .unwrap()
            .to_value(),
        ev
    );

    let mut ex = base(ContractKind::IntelligenceExperimentProfile);
    set(&mut ex, "workload_ref", json!("w"));
    set(&mut ex, "obligation_refs", json!(["o"]));
    set(&mut ex, "strategy_ref", json!("s"));
    assert_eq!(
        IntelligenceExperimentProfile::parse(&text(&ex))
            .unwrap()
            .to_value(),
        ex
    );

    let mut st = base(ContractKind::IntelligenceStrategyProfile);
    set(&mut st, "waves.0.verification_plan_ref", json!("vp"));
    assert_eq!(
        IntelligenceStrategyProfile::parse(&text(&st))
            .unwrap()
            .to_value(),
        st
    );

    let mut pg = base(ContractKind::PathwayGraph);
    set(&mut pg, "nodes.0.deterministic", json!(true));
    set(&mut pg, "edges.0.condition_ref", json!("c"));
    set(
        &mut pg,
        "applied_rewrites",
        json!([{"rewrite": "cse", "equivalence_evidence_ref": "e"}]),
    );
    assert_eq!(PathwayGraph::parse(&text(&pg)).unwrap().to_value(), pg);

    let mut core = base(ContractKind::WeightSpaceCore);
    set(&mut core, "exactness_domain", json!("depth <= 8"));
    assert_eq!(
        WeightSpaceCore::parse(&text(&core)).unwrap().to_value(),
        core
    );
    delete(&mut core, "numeric_profile.max_abs_intermediate");
    assert_eq!(
        WeightSpaceCore::parse(&text(&core)).unwrap().to_value(),
        core
    );

    let mut seam = base(ContractKind::RuntimeSeamCapabilities);
    set(&mut seam, "executor_abi_version", json!(0));
    assert_eq!(
        RuntimeSeamCapabilities::parse(&text(&seam))
            .unwrap()
            .to_value(),
        seam
    );
}

#[test]
fn absent_and_null_break_even_round_trip_differently() {
    let kind = ContractKind::PerformanceReportPayload;
    let null_doc = base(kind);
    assert_eq!(
        null_doc["break_even_requests"],
        Value::Null,
        "the base carries null"
    );
    let absent_doc = without(kind, "break_even_requests");
    let some_doc = with(kind, "break_even_requests", json!(7));

    let null = PerformanceReportPayload::parse(&text(&null_doc)).unwrap();
    let absent = PerformanceReportPayload::parse(&text(&absent_doc)).unwrap();
    let some = PerformanceReportPayload::parse(&text(&some_doc)).unwrap();
    assert_eq!(null.break_even_requests, BreakEven::Null);
    assert_eq!(absent.break_even_requests, BreakEven::Absent);
    assert_eq!(some.break_even_requests, BreakEven::Requests(7));
    assert_ne!(null, absent);

    let null_bytes = null.canonical_bytes().unwrap();
    let absent_bytes = absent.canonical_bytes().unwrap();
    assert_ne!(null_bytes, absent_bytes);
    assert_ne!(null.doc_ref().unwrap(), absent.doc_ref().unwrap());
    let null_text = String::from_utf8(null_bytes.clone()).unwrap();
    let absent_text = String::from_utf8(absent_bytes.clone()).unwrap();
    assert!(null_text.contains("\"break_even_requests\":null"));
    assert!(!absent_text.contains("break_even_requests"));
    // Byte-identical round trips, each to itself.
    assert_eq!(
        PerformanceReportPayload::parse(&null_text)
            .unwrap()
            .canonical_bytes()
            .unwrap(),
        null_bytes
    );
    assert_eq!(
        PerformanceReportPayload::parse(&absent_text)
            .unwrap()
            .canonical_bytes()
            .unwrap(),
        absent_bytes
    );
    assert_eq!(
        PerformanceReportPayload::parse(&absent_text).unwrap(),
        absent
    );
    assert!(String::from_utf8(some.canonical_bytes().unwrap())
        .unwrap()
        .contains("\"break_even_requests\":7"));
}

#[test]
fn strict_json_is_required_everywhere() {
    let kind = ContractKind::IntelligenceStrategyProfile;
    let body = text(&base(kind));
    // The documented tightening: JSON Schema reads 6.0 as the integer 6.
    let floated = body.replace("\"max_iterations\":6", "\"max_iterations\":6.0");
    assert_ne!(floated, body);
    assert!(matches!(validate(kind, &floated), Err(ForgeError::Json(_))));
    let exponent = body.replace("\"max_iterations\":6", "\"max_iterations\":6e0");
    assert!(matches!(
        validate(kind, &exponent),
        Err(ForgeError::Json(_))
    ));
    let unsafe_integer = body.replace(
        "\"max_iterations\":6",
        "\"max_iterations\":9007199254740992",
    );
    assert!(matches!(
        validate(kind, &unsafe_integer),
        Err(ForgeError::Json(_))
    ));
    // A nested duplicate key, which a plain serde parse would resolve silently.
    let nested = body.replace("\"max_depth\":1", "\"max_depth\":1,\"max_depth\":0");
    assert_ne!(nested, body);
    assert!(matches!(validate(kind, &nested), Err(ForgeError::Json(_))));
    for malformed in ["", "{", "{}{}", "NaN", &format!("{body} x")] {
        assert!(
            matches!(validate(kind, malformed), Err(ForgeError::Json(_))),
            "{malformed:?}"
        );
    }
    validate(kind, &body).unwrap();
    // Nested unknown fields are refused with their path.
    schema_refuses(
        kind,
        &with(kind, "bounds.max_tokens", json!(1)),
        "$.bounds.max_tokens",
    );
    schema_refuses(
        kind,
        &with(kind, "waves.2.state", json!("x")),
        "$.waves[2].state",
    );
}

/// A documented tightening (IMPLEMENTATION_STATUS.md, deviation 11): the PKG
/// schemas put no `maximum` on these integers, so JSON Schema accepts any
/// size, and the strict parser stops at 2^53-1 (`axon-canonical`'s
/// safe-integer rule).
#[test]
fn an_integer_past_2_53_minus_1_is_refused_though_the_schema_accepts_it() {
    const SAFE: u64 = (1 << 53) - 1;
    let fields = [
        (
            ContractKind::IntelligenceStrategyProfile,
            "bounds.max_retries",
        ),
        (ContractKind::PathwayGraph, "nodes.0.max_iterations"),
        (ContractKind::WeightSpaceBinding, "state.max_register_bytes"),
        (ContractKind::PerformanceReportPayload, "arms.0.timed_out"),
    ];
    for (kind, path) in fields {
        // The largest safe integer is read by the schema layer.
        validate(kind, &text(&with(kind, path, json!(SAFE))))
            .unwrap_or_else(|e| panic!("{kind:?} {path}: {e}"));
        for unsafe_integer in [SAFE + 1, SAFE + 2, u64::MAX] {
            match validate(kind, &text(&with(kind, path, json!(unsafe_integer)))) {
                Err(ForgeError::Json(why)) => assert!(
                    why.contains("unsafe") && why.contains(&unsafe_integer.to_string()),
                    "{why}"
                ),
                other => panic!("{kind:?} {path} = {unsafe_integer}: {other:?}"),
            }
        }
    }
}

#[test]
fn a_value_built_in_code_cannot_emit_non_conforming_bytes() {
    let mut ev =
        IntelligenceEvidencePayload::parse(&text(&base(ContractKind::IntelligenceEvidencePayload)))
            .unwrap();
    ev.execution_status = ExecutionStatus::Timeout;
    assert_eq!(ev.verification_status, VerificationStatus::Pass);
    assert!(matches!(
        ev.canonical_bytes(),
        Err(ForgeError::Schema { .. })
    ));
    assert!(matches!(ev.doc_ref(), Err(ForgeError::Schema { .. })));
    ev.verification_status = VerificationStatus::Inconclusive;
    ev.canonical_bytes().unwrap();

    let mut st =
        IntelligenceStrategyProfile::parse(&text(&base(ContractKind::IntelligenceStrategyProfile)))
            .unwrap();
    st.mandatory_obligation_refs.clear();
    assert!(matches!(
        st.canonical_bytes(),
        Err(ForgeError::Schema { ref path, .. }) if path == "$.mandatory_obligation_refs"
    ));

    let mut report =
        PerformanceReportPayload::parse(&text(&base(ContractKind::PerformanceReportPayload)))
            .unwrap();
    report.arms[0].metrics.remove("tokens_forced");
    assert!(report.canonical_bytes().is_err());
    report.arms[0]
        .metrics
        .insert("tokens_forced".into(), Metric::known("1.50", "tokens"));
    report.canonical_bytes().unwrap();
    report.lifecycle_costs.discovery = Metric::known("1e3", "USD");
    assert!(report.canonical_bytes().is_err());
    report.lifecycle_costs.discovery = Metric::unknown("");
    assert!(report.canonical_bytes().is_err());
    report.lifecycle_costs.discovery = Metric::unknown("not measured");
    report.break_even_requests = BreakEven::Requests(0);
    assert!(report.canonical_bytes().is_err());

    // The constants are not fields: no value of these types carries another.
    for kind in [
        ContractKind::IntelligenceEvidencePayload,
        ContractKind::PerformanceReportPayload,
    ] {
        assert_eq!(base(kind)["is_admission"], json!(false));
    }
    let with_admission: Vec<&str> = ContractKind::ALL
        .iter()
        .filter(|k| base(**k).get("is_admission").is_some())
        .map(|k| k.as_str())
        .collect();
    assert_eq!(
        with_admission,
        [
            "intelligence-evidence-payload",
            "performance-report-payload"
        ],
        "is_admission appears only on the two payloads whose schema has it"
    );
}

#[test]
fn a_binding_uses_the_forge_wsb_v1_identity() {
    let doc = base(ContractKind::WeightSpaceBinding);
    let typed = WeightSpaceBinding::parse(&text(&doc)).unwrap();
    let id = typed.binding_id().unwrap();
    assert!(id.starts_with("sha256:"), "{id}");
    assert_eq!(id.len(), "sha256:".len() + 64);
    assert_eq!(typed.doc_ref().unwrap(), id);
    assert_eq!(document_ref(&text(&doc)).unwrap(), id);
    assert_eq!(document_ref_of_value(&doc).unwrap(), id);
    // Distinct from cl22 over raw canonical bytes (domain-separated by FORGE-WSB\0v1\0).
    let canonical = typed.canonical_bytes().unwrap();
    assert_ne!(id, axon_canonical::cl22(&canonical));
    // Any other strict JSON document uses cl22.
    let r = document_ref("{\"b\":1,\"a\":[]}").unwrap();
    assert_eq!(r, document_ref(" { \"a\" : [ ] , \"b\" : 1 } ").unwrap());
    assert_eq!(r, axon_canonical::cl22(b"{\"a\":[],\"b\":1}"));
    assert!(matches!(
        document_ref("{\"a\":1,\"a\":1}"),
        Err(ForgeError::Json(_))
    ));
}

// --------------------------------------------------------- semantic layer

#[track_caller]
fn semantic_refuses<C: Contract>(doc: &Value, path: &str) {
    let typed = C::parse(&text(doc)).unwrap_or_else(|e| panic!("schema layer refused: {e}"));
    match typed.check() {
        Err(ForgeError::Semantic { kind, path: p, .. }) => {
            assert_eq!(kind, C::KIND.as_str());
            assert_eq!(p, path);
        }
        other => panic!("expected a semantic refusal at {path}, got {other:?}"),
    }
    assert!(
        validate(C::KIND, &text(doc)).is_ok(),
        "schema layer accepts it"
    );
    assert!(matches!(
        validate_and_check(C::KIND, &text(doc)),
        Err(ForgeError::Semantic { .. })
    ));
}

fn cl22_ref() -> String {
    format!("cl22:{HEX}")
}

fn experiment_ref() -> String {
    format!("exp.repair-1@cl22:{HEX}")
}

fn canonical_evidence() -> Value {
    let mut doc = base(ContractKind::IntelligenceEvidencePayload);
    set(&mut doc, "axon_evidence_ref", json!(cl22_ref()));
    doc
}

fn canonical_report() -> Value {
    let mut doc = base(ContractKind::PerformanceReportPayload);
    set(&mut doc, "axon_evidence_ref", json!(cl22_ref()));
    set(&mut doc, "axon_experiment_ref", json!(experiment_ref()));
    doc
}

fn canonical_graph() -> Value {
    let mut doc = base(ContractKind::PathwayGraph);
    set(
        &mut doc,
        "nodes.0.capability_ref",
        json!("text.normalize@1"),
    );
    set(
        &mut doc,
        "nodes.1.capability_ref",
        json!("math.compare@2025-01"),
    );
    doc
}

#[test]
fn reference_forms() {
    for good in [
        format!("cl22:{HEX}"),
        format!("acf1:{HEX}"),
        format!("sha256:{HEX}"),
    ] {
        let r = Ref::parse(&good).unwrap();
        assert_eq!(r.as_str(), good);
        assert_eq!(r.to_string(), good);
    }
    for bad in [
        "fixture:evidence".to_string(),
        HEX.to_string(),
        format!("md5:{HEX}"),
        format!("CL22:{HEX}"),
        format!("cl22:{}", HEX.to_uppercase()),
        format!("cl22:{}", &HEX[2..]),
        format!("cl22:{HEX}00"),
        format!(" cl22:{HEX}"),
        format!("cl22:{HEX}\n"),
        String::new(),
    ] {
        assert!(Ref::parse(&bad).is_none(), "{bad:?}");
    }
    let e = ExperimentRef::parse(&experiment_ref()).unwrap();
    assert_eq!(e.experiment_id, "exp.repair-1");
    assert_eq!(e.plan_ref.as_str(), cl22_ref());
    assert_eq!(e.to_string(), experiment_ref());
    assert_eq!(
        ExperimentRef::from_parts("exp.repair-1", &cl22_ref()),
        Some(e)
    );
    for bad in [
        format!("exp@sha256:{HEX}"),
        format!("exp@acf1:{HEX}"),
        format!("@cl22:{HEX}"),
        format!(".exp@cl22:{HEX}"),
        format!("ex p@cl22:{HEX}"),
        format!("{}@cl22:{HEX}", "a".repeat(129)),
        format!("exp@cl22:{HEX}@x"),
        format!("cl22:{HEX}"),
        "exp".to_string(),
    ] {
        assert!(ExperimentRef::parse(&bad).is_none(), "{bad:?}");
    }
    let c = CapabilityRevision::parse("math.rational_equivalence@1").unwrap();
    assert_eq!(
        (c.id.as_str(), c.revision.as_str()),
        ("math.rational_equivalence", "1")
    );
    assert_eq!(c.to_string(), "math.rational_equivalence@1");
    for bad in [
        "fixture:cap-a@1",
        "Math@1",
        "math@",
        "@1",
        "math",
        "math@1@2",
        "",
    ] {
        assert!(CapabilityRevision::parse(bad).is_none(), "{bad:?}");
    }
}

#[test]
fn semantic_canonical_reference_forms() {
    // The fixture placeholders are schema-valid and semantically refused.
    semantic_refuses::<IntelligenceEvidencePayload>(
        &base(ContractKind::IntelligenceEvidencePayload),
        "$.axon_evidence_ref",
    );
    IntelligenceEvidencePayload::parse(&text(&canonical_evidence()))
        .unwrap()
        .check()
        .unwrap();

    semantic_refuses::<IntelligenceExperimentProfile>(
        &base(ContractKind::IntelligenceExperimentProfile),
        "$.axon_experiment_ref",
    );
    semantic_refuses::<IntelligenceExperimentProfile>(
        &with(
            ContractKind::IntelligenceExperimentProfile,
            "axon_experiment_ref",
            json!(cl22_ref()),
        ),
        "$.axon_experiment_ref",
    );
    let ok = with(
        ContractKind::IntelligenceExperimentProfile,
        "axon_experiment_ref",
        json!(experiment_ref()),
    );
    validate_and_check(ContractKind::IntelligenceExperimentProfile, &text(&ok)).unwrap();

    semantic_refuses::<PerformanceReportPayload>(
        &base(ContractKind::PerformanceReportPayload),
        "$.axon_evidence_ref",
    );
    let mut half = canonical_report();
    set(
        &mut half,
        "axon_experiment_ref",
        json!("fixture:experiment"),
    );
    semantic_refuses::<PerformanceReportPayload>(&half, "$.axon_experiment_ref");
    validate_and_check(
        ContractKind::PerformanceReportPayload,
        &text(&canonical_report()),
    )
    .unwrap();

    // Pathway nodes cite `<id>@<revision>`.
    semantic_refuses::<PathwayGraph>(
        &base(ContractKind::PathwayGraph),
        "$.nodes[0].capability_ref",
    );
    let mut second = canonical_graph();
    set(&mut second, "nodes.1.capability_ref", json!("math.compare"));
    semantic_refuses::<PathwayGraph>(&second, "$.nodes[1].capability_ref");
    let mut fallback = canonical_graph();
    set(
        &mut fallback,
        "fallback",
        json!({"mode": "capability", "capability_ref": "nope"}),
    );
    semantic_refuses::<PathwayGraph>(&fallback, "$.fallback.capability_ref");
    set(
        &mut fallback,
        "fallback",
        json!({"mode": "capability", "capability_ref": "math.direct@1"}),
    );
    validate_and_check(ContractKind::PathwayGraph, &text(&fallback)).unwrap();
    validate_and_check(ContractKind::PathwayGraph, &text(&canonical_graph())).unwrap();
}

#[test]
fn semantic_no_dangling_reference_implementation() {
    let kind = ContractKind::ForgePrimitiveManifest;
    validate_and_check(kind, &text(&base(kind))).unwrap();
    semantic_refuses::<ForgePrimitiveManifest>(
        &with(kind, "reference_implementation_id", json!("fast")),
        "$.reference_implementation_id",
    );
    let mut two = base(kind);
    let mut second = two["implementations"][0].clone();
    set(&mut second, "backend", json!("wasm"));
    two["implementations"]
        .as_array_mut()
        .unwrap()
        .push(second.clone());
    semantic_refuses::<ForgePrimitiveManifest>(&two, "$.implementations[1].implementation_id");
    set(
        &mut two,
        "implementations.1.implementation_id",
        json!("fast"),
    );
    let typed = ForgePrimitiveManifest::parse(&text(&two)).unwrap();
    typed.check().unwrap();
    assert_eq!(
        typed.reference_implementation().unwrap().implementation_id,
        "ref"
    );
    // The capability identity ignores implementations; the document reference
    // does not.
    let one = ForgePrimitiveManifest::parse(&text(&base(kind))).unwrap();
    assert_eq!(one.capability_revision(), typed.capability_revision());
    assert_ne!(one.doc_ref().unwrap(), typed.doc_ref().unwrap());
}

#[test]
fn semantic_no_dangling_entry_or_edge_endpoint() {
    semantic_refuses::<PathwayGraph>(
        &{
            let mut d = canonical_graph();
            set(&mut d, "entry", json!("start"));
            d
        },
        "$.entry",
    );
    semantic_refuses::<PathwayGraph>(
        &{
            let mut d = canonical_graph();
            set(&mut d, "edges.0.from", json!("ghost"));
            d
        },
        "$.edges[0].from",
    );
    semantic_refuses::<PathwayGraph>(
        &{
            let mut d = canonical_graph();
            set(&mut d, "edges.0.to", json!("ghost"));
            d
        },
        "$.edges[0].to",
    );
    semantic_refuses::<PathwayGraph>(
        &{
            let mut d = canonical_graph();
            set(&mut d, "nodes.1.node_id", json!("normalize"));
            d
        },
        "$.nodes[1].node_id",
    );
    let typed = PathwayGraph::parse(&text(&canonical_graph())).unwrap();
    assert_eq!(
        typed.node("compare").unwrap().capability_ref,
        "math.compare@2025-01"
    );
    assert!(typed.node("ghost").is_none());
}

#[test]
fn semantic_counts_not_above_the_denominator() {
    validate_and_check(
        ContractKind::PerformanceReportPayload,
        &text(&canonical_report()),
    )
    .unwrap();
    // The fixture's incumbent arm: total 10, verified 7, accepted 8, wrong 1,
    // abstained 2; the candidate arm: cancel requested 2, acknowledged 2.
    for (path, value, refused_at) in [
        (
            "arms.0.verified_successes",
            11,
            "$.arms[0].verified_successes",
        ),
        ("arms.0.accepted", 11, "$.arms[0].accepted"),
        ("arms.0.abstained", 11, "$.arms[0].abstained"),
        ("arms.0.timed_out", 11, "$.arms[0].timed_out"),
        ("arms.1.cancel_requested", 11, "$.arms[1].cancel_requested"),
        ("arms.0.wrong_accepted", 9, "$.arms[0].wrong_accepted"),
        ("arms.1.wrong_accepted", 8, "$.arms[1].wrong_accepted"),
        (
            "arms.1.cancel_acknowledged",
            3,
            "$.arms[1].cancel_acknowledged",
        ),
        (
            "arms.0.cancel_acknowledged",
            1,
            "$.arms[0].cancel_acknowledged",
        ),
    ] {
        let mut doc = canonical_report();
        set(&mut doc, path, json!(value));
        semantic_refuses::<PerformanceReportPayload>(&doc, refused_at);
    }
    // At the denominator is allowed (with accepted + abstained == tasks_total).
    let mut at = canonical_report();
    set(&mut at, "arms.0.verified_successes", json!(10));
    set(&mut at, "arms.0.accepted", json!(10));
    set(&mut at, "arms.0.abstained", json!(0));
    set(&mut at, "arms.0.wrong_accepted", json!(10));
    validate_and_check(ContractKind::PerformanceReportPayload, &text(&at)).unwrap();
    // accepted + abstained != tasks_total is refused.
    let mut mismatch = canonical_report();
    set(&mut mismatch, "arms.0.abstained", json!(1));
    semantic_refuses::<PerformanceReportPayload>(&mismatch, "$.arms[0].abstained");
    let mut twice = canonical_report();
    set(&mut twice, "arms.1.arm", json!("incumbent"));
    semantic_refuses::<PerformanceReportPayload>(&twice, "$.arms[1].arm");
}

#[test]
fn semantic_classified_verdict_needs_a_non_empty_independent_oracle() {
    // The schema requires the three fields to be present; `oracle_ref` and
    // `external_execution_ref` have no minimum length there.
    for class in ["E3", "E4", "E5"] {
        for verdict in ["PASS", "FAIL"] {
            let mut doc = canonical_evidence();
            set(&mut doc, "evidence_class", json!(class));
            set(&mut doc, "verification_status", json!(verdict));
            validate_and_check(ContractKind::IntelligenceEvidencePayload, &text(&doc)).unwrap();
            let mut empty_oracle = doc.clone();
            set(&mut empty_oracle, "oracle_ref", json!(""));
            semantic_refuses::<IntelligenceEvidencePayload>(&empty_oracle, "$.oracle_ref");
            let mut empty_receipt = doc.clone();
            set(&mut empty_receipt, "external_execution_ref", json!(""));
            semantic_refuses::<IntelligenceEvidencePayload>(
                &empty_receipt,
                "$.external_execution_ref",
            );
        }
    }
    // Below E3 an empty oracle is not this rule's business.
    let mut e2 = canonical_evidence();
    set(&mut e2, "evidence_class", json!("E2"));
    set(&mut e2, "oracle_ref", json!(""));
    delete(&mut e2, "external_execution_ref");
    validate_and_check(ContractKind::IntelligenceEvidencePayload, &text(&e2)).unwrap();
    // A value built in code that drops the independence flag fails both layers.
    let mut typed = IntelligenceEvidencePayload::parse(&text(&canonical_evidence())).unwrap();
    typed.oracle_independent_of_candidate = None;
    assert!(matches!(typed.check(), Err(ForgeError::Semantic { .. })));
    assert!(matches!(
        typed.canonical_bytes(),
        Err(ForgeError::Schema { .. })
    ));
}

#[test]
fn semantic_duplicate_wave_numbers() {
    let kind = ContractKind::IntelligenceStrategyProfile;
    validate_and_check(kind, &text(&base(kind))).unwrap();
    semantic_refuses::<IntelligenceStrategyProfile>(
        &with(kind, "waves.2.wave", json!(0)),
        "$.waves[2].wave",
    );
}

// ---------------------------------------------- error and measurement row

#[test]
fn error_exit_codes_and_display() {
    assert_eq!(ForgeError::Usage("x".into()).exit_code(), 2);
    for refusal in [
        ForgeError::Json("x".into()),
        ForgeError::schema("k", "$", "m"),
        ForgeError::semantic("k", "$", "m"),
        ForgeError::refused("strategy.map", "bounds.max_depth", "must be 0"),
        ForgeError::host_required("ws.fit_binding", "FI-94"),
        ForgeError::Process("x".into()),
        ForgeError::Io("x".into()),
    ] {
        assert_eq!(refusal.exit_code(), 3, "{refusal}");
    }
    assert_eq!(
        ForgeError::refused("strategy.map", "bounds.max_depth", "must be 0").to_string(),
        "strategy.map: refused: bounds.max_depth: must be 0"
    );
    assert_eq!(
        ForgeError::schema("pathway-graph", "$.nodes[0]", "m").to_string(),
        "pathway-graph: schema: $.nodes[0]: m"
    );
}

fn row() -> Measurement {
    Measurement {
        task: "bracket-depth".into(),
        arm: "baseline".into(),
        execution_status: ExecutionStatus::Success,
        verification_status: VerificationStatus::Pass,
        claim: CandidateClaim {
            accepted: true,
            exit_code: Some(0),
            report: Some(ReportRef::of(
                "fixed_strategy/double.cortex-repair.json",
                br#"{"schema":"cortex-repair/1","outcome":"repaired"}"#,
            )),
        },
        proposals_used: Some(1),
        wall_ms: 1234,
        timed_out: false,
        cancel_requested: false,
        cancel_acknowledged: false,
        tokens_generated: Metric::unknown("stub generator: no model ran"),
        tokens_forced: Metric::unknown("stub generator: no model ran"),
        device_ms: Metric::unknown("the child process does not attribute device time"),
        peak_memory_bytes: Metric::unknown("not measured"),
        model_usage: None,
        limitations: vec!["mock_generator: literal".into()],
    }
}

#[test]
fn measurement_row_round_trips_and_keeps_its_invariants() {
    let ok = row();
    ok.check().unwrap();
    let bytes = ok.canonical_bytes().unwrap();
    let text_form = String::from_utf8(bytes.clone()).unwrap();
    assert_eq!(Measurement::parse(&text_form).unwrap(), ok);
    assert_eq!(Measurement::from_value(&ok.to_value()).unwrap(), ok);
    let row_value = ok.to_value();
    let fields: BTreeSet<&str> = row_value
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        fields,
        BTreeSet::from([
            "task",
            "arm",
            "execution_status",
            "verification_status",
            "claim",
            "proposals_used",
            "wall_ms",
            "timed_out",
            "cancel_requested",
            "cancel_acknowledged",
            "tokens_generated",
            "tokens_forced",
            "device_ms",
            "peak_memory_bytes",
            "limitations",
        ])
    );
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        let scrambled = scrambled_text(&ok.to_value(), &mut rng);
        assert_eq!(
            Measurement::parse(&scrambled)
                .unwrap()
                .canonical_bytes()
                .unwrap(),
            bytes,
            "seed {seed:#x}"
        );
    }

    // A child that timed out is a row: no exit code, no report, nulls kept.
    let mut hung = row();
    hung.execution_status = ExecutionStatus::Timeout;
    hung.verification_status = VerificationStatus::Inconclusive;
    hung.timed_out = true;
    hung.claim = CandidateClaim {
        accepted: false,
        exit_code: None,
        report: None,
    };
    hung.proposals_used = None;
    let hung_text = String::from_utf8(hung.canonical_bytes().unwrap()).unwrap();
    assert!(hung_text.contains("\"exit_code\":null"), "{hung_text}");
    assert!(hung_text.contains("\"proposals_used\":null"));
    assert_eq!(Measurement::parse(&hung_text).unwrap(), hung);

    // A timeout, error or cancellation is never a pass.
    for status in [
        ExecutionStatus::Timeout,
        ExecutionStatus::Error,
        ExecutionStatus::Cancelled,
        ExecutionStatus::Unsupported,
    ] {
        let mut bad = row();
        bad.execution_status = status;
        bad.timed_out = status == ExecutionStatus::Timeout;
        assert!(bad.check().is_err(), "{status}");
        assert!(bad.canonical_bytes().is_err(), "{status}");
        assert!(
            Measurement::from_value(&bad.to_value()).is_err(),
            "{status}"
        );
    }
    let mut flag = row();
    flag.timed_out = true;
    assert!(flag.check().is_err());
    let mut silent = hung.clone();
    silent.timed_out = false;
    assert!(silent.check().is_err());
    let mut ack = row();
    ack.cancel_acknowledged = true;
    assert!(ack.check().is_err());
    ack.cancel_requested = true;
    ack.check().unwrap();

    // The row is closed and every field is required.
    let value = ok.to_value();
    for key in value.as_object().unwrap().keys() {
        let mut missing = value.clone();
        missing.as_object_mut().unwrap().remove(key);
        assert!(
            Measurement::from_value(&missing).is_err(),
            "missing {key} accepted"
        );
    }
    let mut extra = value.clone();
    extra["cost_usd"] = json!("0");
    assert!(Measurement::from_value(&extra).is_err());
    let mut zero = value.clone();
    zero["tokens_generated"] = json!(0);
    assert!(
        Measurement::from_value(&zero).is_err(),
        "a bare zero is not an unknown metric"
    );
    let mut bare_null = value.clone();
    bare_null["device_ms"] = json!({"value": null});
    assert!(
        Measurement::from_value(&bare_null).is_err(),
        "null without a reason"
    );
    let mut empty_task = value;
    empty_task["task"] = json!("");
    assert!(Measurement::from_value(&empty_task).is_err());
    Measurement::from_value(&ok.to_value()).unwrap();
}

#[test]
fn splitmix64_matches_its_reference_vectors() {
    // Reference outputs for seed 1234567 (Vigna's splitmix64.c).
    let mut rng = SplitMix64::new(1_234_567);
    assert_eq!(rng.next_u64(), 6_457_827_717_110_365_317);
    assert_eq!(rng.next_u64(), 3_203_168_211_198_807_973);
    assert_eq!(rng.next_u64(), 9_817_491_932_198_370_423);
    let mut items: Vec<u32> = (0..32).collect();
    SplitMix64::new(SEEDS[2]).shuffle(&mut items);
    let mut sorted = items.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..32).collect::<Vec<_>>());
    assert_ne!(items, sorted);
}

#[test]
fn a_measurement_row_carries_a_closed_model_usage_block() {
    let mut used = row();
    assert_eq!(used.wall_ms, 1234);
    used.model_usage = Some(ModelUsage {
        calls: 2,
        truncated_calls: 1,
        salvage_calls: 1,
        prompt_tokens: Some(100),
        completion_tokens: None,
        reasoning_tokens: None,
        latency_ms: Some(1000),
        device_ms: None,
        queue_ms: None,
        check_ms: Some(234),
    });
    used.check().unwrap();
    let text = String::from_utf8(used.canonical_bytes().unwrap()).unwrap();
    assert!(
        text.contains(
            r#""model_usage":{"calls":2,"check_ms":234,"completion_tokens":null,"device_ms":null,"latency_ms":1000,"prompt_tokens":100,"queue_ms":null,"reasoning_tokens":null,"salvage_calls":1,"truncated_calls":1}"#
        ),
        "{text}"
    );
    assert_eq!(Measurement::parse(&text).unwrap(), used);

    // The counts and the wall-time split are checked.
    let path_of = |m: &Measurement| match m.check() {
        Err(ForgeError::Schema { path, .. }) => path,
        other => panic!("expected a schema refusal, got {other:?}"),
    };
    let with = |change: fn(&mut ModelUsage)| {
        let mut m = used.clone();
        change(m.model_usage.as_mut().unwrap());
        m
    };
    assert_eq!(path_of(&with(|u| u.truncated_calls = 3)), "$.model_usage");
    assert_eq!(path_of(&with(|u| u.salvage_calls = 3)), "$.model_usage");
    assert_eq!(
        path_of(&with(|u| u.check_ms = Some(235))),
        "$.model_usage.check_ms"
    );
    assert_eq!(
        path_of(&with(|u| u.latency_ms = None)),
        "$.model_usage.check_ms"
    );
    with(|u| {
        u.latency_ms = None;
        u.check_ms = None;
    })
    .check()
    .unwrap();

    // The block is closed: every key, nothing else, a total an integer or
    // `null`.
    let refused = |edit: &dyn Fn(&mut serde_json::Map<String, Value>)| {
        let mut value = used.to_value();
        edit(value["model_usage"].as_object_mut().unwrap());
        assert!(
            matches!(
                Measurement::from_value(&value),
                Err(ForgeError::Schema { .. })
            ),
            "{value}"
        );
    };
    refused(&|o| {
        o.remove("queue_ms");
    });
    refused(&|o| {
        o.insert("cost".into(), json!(1));
    });
    refused(&|o| {
        o.insert("prompt_tokens".into(), json!(-1));
    });
    refused(&|o| {
        o.insert("calls".into(), Value::Null);
    });
}
