//! FI-2: the ForgePrimitive interface, the `id@revision` table and the three
//! native Forge Primitives with their checked-in manifests.

mod common;

use std::path::PathBuf;
use std::time::{Duration, Instant};

use axon_forge_intel::contracts::{
    validate_and_check, Backend, Contract, ContractKind, Determinism, ExecutionStatus, Fallback,
    Implementation, ForgePrimitiveKind, ForgePrimitiveManifest, SideEffects,
};
use axon_forge_intel::error::ForgeError;
use axon_forge_intel::primitive::{
    declared_estimate, source_digest, AnswerNormalizer, AnswerType, Applicability, Bound,
    ConsensusReducer, ConstraintSolver, Context, DifferentialComparator, ExactCalculator,
    ExactEquivalenceChecker, ExecutionResult, ForgePrimitive, PerfBenchOracle,
    PropertyFuzzGenerator, ResourceModel, StaticInvariantChecker, Table, TypedValue,
};
use axon_forge_intel::proc::CancelToken;
use axon_forge_intel::verify::{reduce, EventBatch};
use common::{read_text, SplitMix64, SEEDS};
use serde_json::{json, Value};

const NORMALIZER: &str = "forge.intel.answer_normalizer@1";
const EQUIVALENCE: &str = "forge.intel.exact_equivalence@1";
const REDUCER: &str = "forge.intel.consensus_reducer@1";
const CALCULATOR: &str = "forge.intel.exact_calculator@1";
const COMPARATOR: &str = "forge.intel.differential_comparator@1";
const STATIC_CHECKER: &str = "forge.intel.static_invariant_checker@1";
const FUZZ_GEN: &str = "forge.intel.property_fuzz_generator@1";
const SMT_SOLVER: &str = "forge.intel.constraint_solver@1";
const PERF_ORACLE: &str = "forge.intel.perf_bench_oracle@1";

// ---------------------------------------------------------------- helpers

fn ctx() -> Context {
    Context::within(Duration::from_secs(600))
}

fn live() -> CancelToken {
    CancelToken::new()
}

fn tv(v: Value) -> TypedValue {
    TypedValue::from_json(&v).unwrap()
}

fn raw_answer(answer_type: &str, raw: &str) -> TypedValue {
    tv(json!({"answer_type": answer_type, "raw": raw}))
}

fn answer(answer_type: &str, value: &str) -> Value {
    json!({"answer_type": answer_type, "value": value})
}

fn pair(left: Value, right: Value) -> TypedValue {
    tv(json!({"left": left, "right": right}))
}

/// The canonical form the normalizer gives, or `None` when it does not
/// succeed. Asserts the no-partial-answer rule on the way.
fn normalize(mm: &dyn ForgePrimitive, answer_type: &str, raw: &str) -> Option<String> {
    let input = raw_answer(answer_type, raw);
    let result = mm.execute(&input, &ctx(), &live());
    assert_whole(&result);
    assert_eq!(
        mm.supports(&input, &ctx()) == Applicability::Applicable,
        result.status == ExecutionStatus::Success,
        "{answer_type} {raw:?}: the guard and execute disagree"
    );
    let output = result.output?;
    let fields = output.as_record().unwrap();
    assert_eq!(fields.len(), 2);
    assert_eq!(fields["answer_type"].as_text(), Some(answer_type));
    Some(fields["value"].as_text().unwrap().to_string())
}

/// An output exactly on `SUCCESS`; nothing partial otherwise.
fn assert_whole(result: &ExecutionResult) {
    match result.status {
        ExecutionStatus::Success => {
            assert!(result.output.is_some(), "SUCCESS without output");
            assert_eq!(result.reason, None);
        }
        other => {
            assert_eq!(result.output, None, "{other} carries an output");
            assert_eq!(result.steps_used, 0, "{other} reports steps");
            assert!(result.reason.is_some(), "{other} without a reason");
        }
    }
    assert_eq!(
        result.execution_receipt_ref, None,
        "an in-process run has no receipt"
    );
    assert_eq!(result.seed, None);
}

fn manifests_dir() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/manifests"))
}

fn checked_in(name: &str) -> String {
    read_text(&manifests_dir().join(name))
}

fn doc_ref_of(name: &str) -> String {
    axon_forge_intel::contracts::document_ref(&checked_in(name)).unwrap()
}

/// (file stem, capability, kind, embedded manifest, embedded source).
fn the_three() -> [(
    &'static str,
    &'static str,
    ForgePrimitiveKind,
    &'static str,
    &'static [u8],
); 9] {
    [
        (
            "answer-normalizer",
            NORMALIZER,
            ForgePrimitiveKind::DeterministicFunction,
            AnswerNormalizer::MANIFEST_JSON,
            AnswerNormalizer::SOURCE,
        ),
        (
            "exact-equivalence",
            EQUIVALENCE,
            ForgePrimitiveKind::Oracle,
            ExactEquivalenceChecker::MANIFEST_JSON,
            ExactEquivalenceChecker::SOURCE,
        ),
        (
            "consensus-reducer",
            REDUCER,
            ForgePrimitiveKind::Reducer,
            ConsensusReducer::MANIFEST_JSON,
            ConsensusReducer::SOURCE,
        ),
        (
            "exact-calculator",
            CALCULATOR,
            ForgePrimitiveKind::DeterministicFunction,
            ExactCalculator::MANIFEST_JSON,
            ExactCalculator::SOURCE,
        ),
        (
            "differential-comparator",
            COMPARATOR,
            ForgePrimitiveKind::Reducer,
            DifferentialComparator::MANIFEST_JSON,
            DifferentialComparator::SOURCE,
        ),
        (
            "static-invariant-checker",
            STATIC_CHECKER,
            ForgePrimitiveKind::Diagnostic,
            StaticInvariantChecker::MANIFEST_JSON,
            StaticInvariantChecker::SOURCE,
        ),
        (
            "property-fuzz-generator",
            FUZZ_GEN,
            ForgePrimitiveKind::DeterministicFunction,
            PropertyFuzzGenerator::MANIFEST_JSON,
            PropertyFuzzGenerator::SOURCE,
        ),
        (
            "constraint-solver",
            SMT_SOLVER,
            ForgePrimitiveKind::SmtSolver,
            ConstraintSolver::MANIFEST_JSON,
            ConstraintSolver::SOURCE,
        ),
        (
            "perf-bench-oracle",
            PERF_ORACLE,
            ForgePrimitiveKind::Oracle,
            PerfBenchOracle::MANIFEST_JSON,
            PerfBenchOracle::SOURCE,
        ),
    ]
}

/// A valid input for each ForgePrimitive, by capability.
fn valid_input(capability: &str) -> TypedValue {
    match capability {
        NORMALIZER => raw_answer("rational", " 6 / -4 "),
        EQUIVALENCE => pair(answer("decimal", "1.5"), answer("decimal", "1.5")),
        REDUCER => tv(json!({"quorum": 2, "events": [
            {"type": "completed", "run_id": "r1", "candidate": "42", "method": "m1", "seed": 1,
             "role": "", "execution_status": "SUCCESS", "mechanical": true},
            {"type": "cancel_requested"},
            {"type": "completed", "run_id": "r2", "candidate": "42", "method": "m2", "seed": 2,
             "role": "", "execution_status": "SUCCESS", "mechanical": true},
            {"type": "started", "run_id": "r3"}
        ]})),
        CALCULATOR => tv(json!({"expression": "0.1 + 0.2"})),
        COMPARATOR => tv(json!({"candidates": [{
            "candidate_ref": "cand:a",
            "patch_lines": 4,
            "trusted_results": {"t1": true},
            "generated_results": {"g1": true},
            "fingerprints": {"i1": "42"}
        }]})),
        STATIC_CHECKER => tv(json!({
            "language": "python",
            "source": "def f(x):\n    return x + 1\n",
            "rules": ["no_banned_apis", "no_input_mutation"]
        })),
        FUZZ_GEN => tv(json!({
            "seed": 42,
            "count": 6,
            "parameters": [{"name": "xs", "param_type": "int_list", "min": -5, "max": 5}]
        })),
        SMT_SOLVER => tv(json!({
            "mode": "sat",
            "num_vars": 2,
            "clauses": [[1, 2], [-1, 2]]
        })),
        PERF_ORACLE => tv(json!({
            "baseline_samples_us": [1000, 1020, 1010, 990, 1005],
            "candidates": [{
                "candidate_ref": "cand:fast",
                "equivalent": true,
                "samples_us": [100, 105, 98, 102, 101]
            }]
        })),
        other => panic!("no input for {other}"),
    }
}

/// Inputs no ForgePrimitive of the table accepts, plus per-capability ones.
fn bad_inputs(capability: &str) -> Vec<(TypedValue, Applicability)> {
    use Applicability::{Unknown, Unsupported};
    let mut out: Vec<(TypedValue, Applicability)> = [
        json!(null),
        json!(true),
        json!(7),
        json!("42"),
        json!([]),
        json!({}),
        json!({"answer_type": "integer"}),
        json!({"raw": "1"}),
        json!({"left": {"answer_type": "integer", "value": "1"}}),
        json!({"quorum": 1}),
    ]
    .into_iter()
    .map(|v| (tv(v), Unsupported))
    .collect();
    let specific: Vec<(Value, Applicability)> = match capability {
        NORMALIZER => vec![
            (
                json!({"answer_type": "integer", "raw": "1", "extra": "x"}),
                Unsupported,
            ),
            (json!({"answer_type": "integer", "raw": 1}), Unsupported),
            (json!({"answer_type": 1, "raw": "1"}), Unsupported),
            (json!({"answer_type": "integer", "raw": "1.5"}), Unsupported),
            (
                json!({"answer_type": "integer", "raw": "12abc"}),
                Unsupported,
            ),
            (json!({"answer_type": "integer", "raw": ""}), Unsupported),
            (
                json!({"answer_type": "integer", "raw": "1,000"}),
                Unsupported,
            ),
            (json!({"answer_type": "integer", "raw": "1e3"}), Unsupported),
            (json!({"answer_type": "integer", "raw": "- 1"}), Unsupported),
            (json!({"answer_type": "decimal", "raw": "1."}), Unsupported),
            (json!({"answer_type": "decimal", "raw": ".5"}), Unsupported),
            (json!({"answer_type": "decimal", "raw": "1/2"}), Unsupported),
            (
                json!({"answer_type": "decimal", "raw": "1.2.3"}),
                Unsupported,
            ),
            (json!({"answer_type": "decimal", "raw": "NaN"}), Unsupported),
            (
                json!({"answer_type": "rational", "raw": "1/0"}),
                Unsupported,
            ),
            (
                json!({"answer_type": "rational", "raw": "0.5"}),
                Unsupported,
            ),
            (
                json!({"answer_type": "rational", "raw": "1/2/3"}),
                Unsupported,
            ),
            (json!({"answer_type": "rational", "raw": "/2"}), Unsupported),
            (
                json!({"answer_type": "rational",
                       "raw": "340282366920938463463374607431768211456/1"}),
                Unsupported,
            ),
            (json!({"answer_type": "boolean", "raw": "yes"}), Unsupported),
            (json!({"answer_type": "boolean", "raw": "1"}), Unsupported),
            (
                json!({"answer_type": "text", "raw": "two\nlines"}),
                Unsupported,
            ),
            (
                json!({"answer_type": "text", "raw": "bell\u{7}"}),
                Unsupported,
            ),
            (json!({"answer_type": "text", "raw": "  \t "}), Unsupported),
            (
                json!({"answer_type": "text", "raw": "a\u{2028}b"}),
                Unsupported,
            ),
            (
                json!({"answer_type": "integer", "raw": "1".repeat(4097)}),
                Unsupported,
            ),
            (json!({"answer_type": "matrix", "raw": "1"}), Unknown),
            (json!({"answer_type": "Integer", "raw": "1"}), Unknown),
            (json!({"answer_type": "", "raw": "1"}), Unknown),
        ],
        EQUIVALENCE => vec![
            // Mixed declared types.
            (
                json!({"left": answer("integer", "1"), "right": answer("decimal", "1")}),
                Unsupported,
            ),
            (
                json!({"left": answer("rational", "1/1"), "right": answer("integer", "1")}),
                Unsupported,
            ),
            // Values that are not normalized.
            (
                json!({"left": answer("integer", "01"), "right": answer("integer", "1")}),
                Unsupported,
            ),
            (
                json!({"left": answer("integer", "1"), "right": answer("integer", "+1")}),
                Unsupported,
            ),
            (
                json!({"left": answer("integer", "-0"), "right": answer("integer", "0")}),
                Unsupported,
            ),
            (
                json!({"left": answer("decimal", "1.50"), "right": answer("decimal", "1.5")}),
                Unsupported,
            ),
            (
                json!({"left": answer("decimal", "1.0"), "right": answer("decimal", "1")}),
                Unsupported,
            ),
            (
                json!({"left": answer("rational", "2/4"), "right": answer("rational", "1/2")}),
                Unsupported,
            ),
            (
                json!({"left": answer("rational", "1/-2"), "right": answer("rational", "-1/2")}),
                Unsupported,
            ),
            (
                json!({"left": answer("rational", "0/2"), "right": answer("rational", "0/1")}),
                Unsupported,
            ),
            (
                json!({"left": answer("rational", "1"), "right": answer("rational", "1/1")}),
                Unsupported,
            ),
            (
                json!({"left": answer("boolean", "True"), "right": answer("boolean", "true")}),
                Unsupported,
            ),
            (
                json!({"left": answer("text", "a  b"), "right": answer("text", "a b")}),
                Unsupported,
            ),
            (
                json!({"left": answer("text", " a"), "right": answer("text", "a")}),
                Unsupported,
            ),
            (
                json!({"left": answer("text", ""), "right": answer("text", "")}),
                Unsupported,
            ),
            // Shape.
            (
                json!({"left": answer("integer", "1"), "right": answer("integer", "1"), "tolerance": "0"}),
                Unsupported,
            ),
            (
                json!({"left": {"answer_type": "integer", "value": 1}, "right": answer("integer", "1")}),
                Unsupported,
            ),
            (
                json!({"left": {"answer_type": "integer", "raw": "1"}, "right": answer("integer", "1")}),
                Unsupported,
            ),
            // Undeclared types.
            (
                json!({"left": answer("matrix", "1"), "right": answer("matrix", "1")}),
                Unknown,
            ),
            (
                json!({"left": answer("integer", "1"), "right": answer("set", "1")}),
                Unknown,
            ),
            (
                json!({"left": answer("unit", "1"), "right": answer("integer", "1")}),
                Unknown,
            ),
        ],
        REDUCER => vec![
            (json!({"quorum": 0, "events": []}), Unsupported),
            (
                json!({"quorum": 1, "events": [{"type": "finished"}]}),
                Unsupported,
            ),
            (
                json!({"quorum": 1, "events": [{"type": "started"}]}),
                Unsupported,
            ),
            (json!({"quorum": 1, "events": [], "extra": 1}), Unsupported),
            (
                json!({"quorum": 1, "events": [{"type": "completed", "run_id": "r1", "candidate": "a",
                "method": "m", "seed": 0, "role": "", "execution_status": "PASS",
                "mechanical": true}]}),
                Unsupported,
            ),
            (
                json!({"quorum": 1, "events": vec![json!({"type": "cancel_requested"}); 4097]}),
                Unsupported,
            ),
        ],
        CALCULATOR => vec![
            (json!({"expression": ""}), Unsupported),
            (json!({"expression": "sin(1)"}), Unsupported),
            (json!({"expression": "1 + 2", "extra": true}), Unsupported),
        ],
        COMPARATOR => vec![
            (json!({"candidates": []}), Unsupported),
            (json!({"candidates": [], "extra": 1}), Unsupported),
            (json!({"candidates": [{"candidate_ref": ""}]}), Unsupported),
        ],
        STATIC_CHECKER => vec![
            (json!({"language": "ruby", "source": "x", "rules": ["no_banned_apis"]}), Unsupported),
            (json!({"language": "python", "source": "x", "rules": []}), Unsupported),
            (json!({"language": "python", "source": "x", "rules": ["unknown_rule"]}), Unsupported),
        ],
        FUZZ_GEN => vec![
            (json!({"seed": 1, "count": 0, "parameters": [{"name": "a", "param_type": "int"}]}), Unsupported),
            (json!({"seed": 1, "count": 65, "parameters": [{"name": "a", "param_type": "int"}]}), Unsupported),
            (json!({"seed": 1, "count": 3, "parameters": [{"name": "a", "param_type": "bogus"}]}), Unsupported),
        ],
        SMT_SOLVER => vec![
            (json!({"mode": "unknown"}), Unsupported),
            (json!({"mode": "sat", "num_vars": 0, "clauses": []}), Unsupported),
            (json!({"mode": "interval_set", "intervals_a": [[5, 2]], "intervals_b": []}), Unsupported),
        ],
        PERF_ORACLE => vec![
            (json!({"baseline_samples_us": [], "candidates": []}), Unsupported),
            (json!({"baseline_samples_us": [0, 1, 2], "candidates": [{"candidate_ref": "a", "equivalent": true, "samples_us": [1, 1, 1]}]}), Unsupported),
            (json!({"baseline_samples_us": [100, 100, 100], "candidates": [{"candidate_ref": "a", "equivalent": true, "samples_us": [50, 50, 50]}], "min_speedup_ppm": 500000}), Unsupported),
        ],
        other => panic!("no inputs for {other}"),
    };
    out.extend(specific.into_iter().map(|(v, a)| (tv(v), a)));
    out
}

/// A random typed value: garbage for every ForgePrimitive with overwhelming
/// probability, and shaped like their inputs often enough to reach the
/// deeper guards.
fn random_value(rng: &mut SplitMix64, depth: u32) -> Value {
    const KEYS: [&str; 8] = [
        "answer_type",
        "raw",
        "value",
        "left",
        "right",
        "quorum",
        "events",
        "type",
    ];
    const TEXTS: [&str; 10] = [
        "integer", "decimal", "matrix", "1", "01", "1/2", "true", "", "started", "a b",
    ];
    match rng.below(if depth == 0 { 4 } else { 6 }) {
        0 => Value::Null,
        1 => json!(rng.chance(2)),
        2 => json!(rng.below(5) as i64 - 2),
        3 => json!(TEXTS[rng.below(TEXTS.len() as u64) as usize]),
        4 => Value::Array(
            (0..rng.below(3))
                .map(|_| random_value(rng, depth - 1))
                .collect(),
        ),
        _ => Value::Object(
            (0..rng.below(4))
                .map(|_| {
                    (
                        KEYS[rng.below(KEYS.len() as u64) as usize].to_string(),
                        random_value(rng, depth - 1),
                    )
                })
                .collect(),
        ),
    }
}

/// A value in the shape of one ForgePrimitive's input, with fields drawn at
/// random: valid about as often as not, so both answers of the guard occur.
fn shaped_value(rng: &mut SplitMix64) -> Value {
    const TYPES: [&str; 7] = [
        "integer", "decimal", "rational", "boolean", "text", "matrix", "",
    ];
    const TEXTS: [&str; 10] = [
        "1", "01", "-3/2", "6/4", "1.5", "1.50", "true", "a b", "a  b", "",
    ];
    fn pick(rng: &mut SplitMix64, from: &[&'static str]) -> &'static str {
        from[rng.below(from.len() as u64) as usize]
    }
    match rng.below(3) {
        0 => json!({"answer_type": pick(rng, &TYPES), "raw": pick(rng, &TEXTS)}),
        1 => {
            let left = pick(rng, &TYPES);
            let right = if rng.below(4) == 0 {
                pick(rng, &TYPES)
            } else {
                left
            };
            json!({"left": answer(left, pick(rng, &TEXTS)), "right": answer(right, pick(rng, &TEXTS))})
        }
        _ => {
            let events: Vec<Value> = (0..rng.below(4))
                .map(|i| match rng.below(4) {
                    0 => json!({"type": "cancel_requested"}),
                    1 => json!({"type": "started", "run_id": format!("r{i}")}),
                    2 => json!({"type": "started"}),
                    _ => json!({"type": "budget_exhausted"}),
                })
                .collect();
            json!({"quorum": rng.below(3), "events": events})
        }
    }
}

// ------------------------------------------------------------ the table

#[test]
fn the_table_maps_id_at_revision_to_the_three_primitives() {
    let table = Table::builtin().unwrap();
    let held: Vec<String> = table.capabilities().iter().map(|c| c.to_string()).collect();
    assert_eq!(
        held,
        [
            NORMALIZER,
            EQUIVALENCE,
            REDUCER,
            CALCULATOR,
            COMPARATOR,
            STATIC_CHECKER,
            FUZZ_GEN,
            SMT_SOLVER,
            PERF_ORACLE,
        ]
    );
    for (_, capability, kind, _, _) in the_three() {
        let mm = table.lookup(capability).unwrap();
        assert_eq!(mm.manifest().capability_revision().to_string(), capability);
        assert_eq!(mm.manifest().kind, kind);
    }
    // The revision is part of the key, and nothing else resolves.
    for absent in [
        "forge.intel.answer_normalizer@2",
        "forge.intel.answer_normalizer",
        "forge.intel.unknown@1",
        "",
        "@1",
        "Forge.Intel@1",
        "forge.intel.answer_normalizer@1@1",
    ] {
        match table.lookup(absent) {
            Err(ForgeError::Refused {
                operation: "primitive.lookup",
                field,
                ..
            }) => {
                assert_eq!(field, "capability")
            }
            Err(other) => panic!("{absent:?}: {other}"),
            Ok(_) => panic!("{absent:?} resolved"),
        }
    }
    assert!(table.lookup(NORMALIZER).is_ok());
}

// -------------------------------------------------------- the manifests

#[test]
fn each_checked_in_manifest_passes_both_contract_layers_and_is_the_embedded_one() {
    for (stem, capability, kind, embedded, _) in the_three() {
        let text = checked_in(&format!("{stem}.manifest.json"));
        assert_eq!(text, embedded, "{stem}: the build embeds another manifest");
        validate_and_check(ContractKind::ForgePrimitiveManifest, &text)
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let m = ForgePrimitiveManifest::parse(&text).unwrap();
        m.check().unwrap();
        assert_eq!(m.capability_revision().to_string(), capability);
        assert_eq!(m.kind, kind);
        assert_eq!(m.implementations.len(), 1);
        assert_eq!(m.implementations[0].backend, Backend::NativeCpu);
        assert_eq!(m.determinism, Determinism::Exact);
        assert_eq!(m.side_effects, SideEffects::None);
        assert_eq!(m.fallback, Fallback::Refuse);
        // The canonical bytes parse back to the same manifest.
        let bytes = m.canonical_bytes().unwrap();
        assert_eq!(
            ForgePrimitiveManifest::parse(std::str::from_utf8(&bytes).unwrap()).unwrap(),
            m
        );
    }
}

#[test]
fn manifest_digests_and_references_are_those_of_the_checked_in_files() {
    let mut wrong = Vec::new();
    for (stem, capability, _, _, source) in the_three() {
        let m = ForgePrimitiveManifest::parse(&checked_in(&format!("{stem}.manifest.json"))).unwrap();
        let reference = m.reference_implementation().unwrap();
        let expected = [
            (
                "artifact_digest",
                reference.artifact_digest.clone(),
                source_digest(source),
            ),
            (
                "applicability_guard_ref",
                m.applicability_guard_ref.clone(),
                format!("{capability}#supports"),
            ),
            (
                "contract.input_schema_ref",
                m.contract.input_schema_ref.clone(),
                doc_ref_of(&format!("{stem}.input.schema.json")),
            ),
            (
                "contract.output_schema_ref",
                m.contract.output_schema_ref.clone(),
                doc_ref_of(&format!("{stem}.output.schema.json")),
            ),
            (
                "contract.semantics_ref",
                m.contract.semantics_ref.clone(),
                doc_ref_of(&format!("{stem}.semantics.json")),
            ),
            (
                "resource_model_ref",
                m.resource_model_ref.clone().unwrap_or_default(),
                doc_ref_of(&format!("{stem}.resource-model.json")),
            ),
            (
                "provenance_ref",
                m.provenance_ref.clone(),
                doc_ref_of(&format!("{stem}.provenance.json")),
            ),
        ];
        for (field, got, want) in expected {
            if got != want {
                wrong.push(format!("{stem}.manifest.json {field} = {want}"));
            }
        }
        // The provenance and the resource model name this capability, and
        // the provenance names the file whose bytes are digested.
        let provenance: Value =
            serde_json::from_str(&checked_in(&format!("{stem}.provenance.json"))).unwrap();
        assert_eq!(provenance["capability"], capability);
        let source_path = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
            .join(provenance["source_path"].as_str().unwrap());
        assert_eq!(
            std::fs::read(&source_path).unwrap(),
            source,
            "{stem}: embedded source"
        );
        let model =
            ResourceModel::parse(&checked_in(&format!("{stem}.resource-model.json"))).unwrap();
        assert_eq!(model.capability, capability);
    }
    assert!(
        wrong.is_empty(),
        "the checked-in manifests are stale; set:\n{}",
        wrong.join("\n")
    );
    // 54 files (6 per builtin ForgePrimitive), no stray one that no manifest names.
    let mut files: Vec<String> = std::fs::read_dir(manifests_dir())
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    files.sort();
    assert_eq!(files.len(), 54, "{files:?}");
}

#[test]
fn a_second_implementation_changes_the_document_reference_and_not_the_identity() {
    for (stem, capability, _, embedded, _) in the_three() {
        let one = ForgePrimitiveManifest::parse(embedded).unwrap();
        let mut two = one.clone();
        two.implementations.push(Implementation {
            implementation_id: "wasm_port".into(),
            backend: Backend::Wasm,
            artifact_digest: format!("sha256:{}", "ab".repeat(32)),
            build_graph_ref: None,
            numeric_profile: one.implementations[0].numeric_profile.clone(),
        });
        two.check().unwrap();
        validate_and_check(
            ContractKind::ForgePrimitiveManifest,
            std::str::from_utf8(&two.canonical_bytes().unwrap()).unwrap(),
        )
        .unwrap();
        assert_ne!(one.doc_ref().unwrap(), two.doc_ref().unwrap(), "{stem}");
        assert_eq!(one.capability_revision(), two.capability_revision());
        assert_eq!(two.capability_revision().to_string(), capability);
        assert_eq!(
            two.reference_implementation(),
            one.reference_implementation()
        );
        // The table key is the identity, so it still resolves.
        assert!(Table::builtin()
            .unwrap()
            .lookup(&two.capability_revision().to_string())
            .is_ok());
    }
    // This build holds only the reference implementation: asking for another
    // one is answered UNSUPPORTED, with no output.
    let table = Table::builtin().unwrap();
    for (_, capability, _, _, _) in the_three() {
        let mm = table.lookup(capability).unwrap();
        let mut context = ctx();
        context.implementation_id = Some("wasm_port".into());
        let result = mm.execute(&valid_input(capability), &context, &live());
        assert_eq!(result.status, ExecutionStatus::Unsupported);
        assert_eq!(result.implementation_id, "wasm_port");
        assert_whole(&result);
        context.implementation_id = Some("native_rust".into());
        assert_eq!(
            mm.execute(&valid_input(capability), &context, &live())
                .status,
            ExecutionStatus::Success
        );
    }
}

// ---------------------------------- unsupported, unknown, cancel, repeat

#[test]
fn unsupported_and_unknown_input_never_yields_a_partial_answer() {
    let table = Table::builtin().unwrap();
    let mut by_answer = [0u32; 2];
    for (_, capability, _, _, _) in the_three() {
        let mm = table.lookup(capability).unwrap();
        for (input, want) in bad_inputs(capability) {
            assert_eq!(
                mm.supports(&input, &ctx()),
                want,
                "{capability}: {:?}",
                input.to_json()
            );
            by_answer[(want == Applicability::Unknown) as usize] += 1;
            let result = mm.execute(&input, &ctx(), &live());
            assert_eq!(
                result.status,
                ExecutionStatus::Unsupported,
                "{:?}",
                input.to_json()
            );
            assert_whole(&result);
            assert_eq!(result.to_value()["output"], Value::Null);
            // No declared bound applies outside the domain.
            let estimate = mm.estimate(&input, &ctx());
            assert_eq!(estimate.worst_case_steps.declared(), None);
            assert_eq!(estimate.worst_case_bytes.declared(), None);
        }
        // The next valid call succeeds.
        let result = mm.execute(&valid_input(capability), &ctx(), &live());
        assert_eq!(result.status, ExecutionStatus::Success, "{capability}");
        assert_whole(&result);
    }
    assert!(by_answer[0] >= 70 && by_answer[1] >= 6, "{by_answer:?}");

    // Generated values: an output exists exactly when the guard said
    // applicable, for every ForgePrimitive.
    let mut applicable = 0u32;
    let mut total = 0u32;
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for i in 0..400 {
            let input = tv(if i % 2 == 0 {
                random_value(&mut rng, 3)
            } else {
                shaped_value(&mut rng)
            });
            for (_, capability, _, _, _) in the_three() {
                let mm = table.lookup(capability).unwrap();
                let guard = mm.supports(&input, &ctx());
                let result = mm.execute(&input, &ctx(), &live());
                assert_whole(&result);
                assert_eq!(
                    guard == Applicability::Applicable,
                    result.status == ExecutionStatus::Success,
                    "seed {seed} {capability}: {:?}",
                    input.to_json()
                );
                if guard != Applicability::Applicable {
                    assert_eq!(result.status, ExecutionStatus::Unsupported, "seed {seed}");
                }
                applicable += (guard == Applicability::Applicable) as u32;
                total += 1;
            }
        }
    }
    assert_eq!(total, 8 * 400 * the_three().len() as u32);
    assert!(
        applicable > 0 && applicable < total / 2,
        "applicable {applicable} of {total}"
    );
}

#[test]
fn execute_on_a_cancelled_token_is_cancelled_and_a_later_call_succeeds() {
    let table = Table::builtin().unwrap();
    for (_, capability, _, _, _) in the_three() {
        let mm = table.lookup(capability).unwrap();
        let input = valid_input(capability);
        let token = CancelToken::new();
        let before = mm.execute(&input, &ctx(), &token);
        assert_eq!(before.status, ExecutionStatus::Success);
        token.cancel();
        for _ in 0..2 {
            let cancelled = mm.execute(&input, &ctx(), &token);
            assert_eq!(cancelled.status, ExecutionStatus::Cancelled, "{capability}");
            assert_whole(&cancelled);
        }
        // Cancellation wins over an unsupported input too: nothing is looked at.
        assert_eq!(
            mm.execute(&tv(json!(null)), &ctx(), &token).status,
            ExecutionStatus::Cancelled
        );
        // A later call with a live token succeeds and equals the first.
        let later = mm.execute(&input, &ctx(), &live());
        assert_eq!(later, before, "{capability}");
        // The guard and the estimate do not depend on any token.
        assert_eq!(mm.supports(&input, &ctx()), Applicability::Applicable);
    }
}

#[test]
fn a_passed_deadline_is_a_timeout_without_output() {
    let table = Table::builtin().unwrap();
    for (_, capability, _, _, _) in the_three() {
        let mm = table.lookup(capability).unwrap();
        let input = valid_input(capability);
        let expired = Context::until(Instant::now());
        let result = mm.execute(&input, &expired, &live());
        assert_eq!(result.status, ExecutionStatus::Timeout, "{capability}");
        assert_whole(&result);
        assert_eq!(
            mm.execute(&input, &ctx(), &live()).status,
            ExecutionStatus::Success
        );
    }
}

#[test]
fn repeated_runs_are_identical() {
    let table = Table::builtin().unwrap();
    let other_table = Table::builtin().unwrap();
    for (_, capability, _, _, _) in the_three() {
        let mm = table.lookup(capability).unwrap();
        let mut inputs = vec![valid_input(capability)];
        inputs.extend(bad_inputs(capability).into_iter().map(|(v, _)| v));
        for input in inputs {
            let first = mm.execute(&input, &ctx(), &live());
            for _ in 0..3 {
                assert_eq!(mm.execute(&input, &ctx(), &live()), first);
            }
            // A second instance of the table gives the same result and bytes.
            let again = other_table
                .lookup(capability)
                .unwrap()
                .execute(&input, &ctx(), &live());
            assert_eq!(again, first);
            assert_eq!(
                axon_canonical::canonical_bytes(&again.to_value()).unwrap(),
                axon_canonical::canonical_bytes(&first.to_value()).unwrap()
            );
            assert_eq!(mm.supports(&input, &ctx()), mm.supports(&input, &ctx()));
            assert_eq!(mm.estimate(&input, &ctx()), mm.estimate(&input, &ctx()));
        }
    }
}

// ------------------------------------------------------------- estimate

#[test]
fn estimate_reports_the_declared_worst_case_or_null_with_a_reason() {
    let table = Table::builtin().unwrap();
    let declared = |capability: &str| {
        let mm = table.lookup(capability).unwrap();
        let e = mm.estimate(&valid_input(capability), &ctx());
        (
            e.worst_case_steps.declared(),
            e.worst_case_bytes.declared(),
            e.to_value(),
        )
    };
    // The numbers are the ones in the resource model the manifest names.
    for (stem, capability, _, _, _) in the_three() {
        let model =
            ResourceModel::parse(&checked_in(&format!("{stem}.resource-model.json"))).unwrap();
        let (steps, bytes, _) = declared(capability);
        assert_eq!(steps, model.worst_case_steps, "{stem}");
        assert_eq!(bytes, model.worst_case_bytes, "{stem}");
    }
    assert_eq!(declared(NORMALIZER).0, Some(4352));
    assert_eq!(declared(NORMALIZER).1, Some(8256));
    assert_eq!(
        declared(NORMALIZER).2["worst_case_steps"],
        json!({"value": 4352})
    );
    // The reducer declares steps and no byte bound: null with the reason,
    // never zero.
    let (steps, bytes, record) = declared(REDUCER);
    assert_eq!((steps, bytes), (Some(4096), None));
    assert_eq!(record["worst_case_bytes"]["value"], Value::Null);
    assert!(record["worst_case_bytes"]["unknown_reason"]
        .as_str()
        .unwrap()
        .contains("no worst-case bytes"));

    // A manifest that names no resource model declares nothing.
    let model = ResourceModel::parse(AnswerNormalizer::RESOURCE_MODEL_JSON).unwrap();
    let mut manifest = ForgePrimitiveManifest::parse(AnswerNormalizer::MANIFEST_JSON).unwrap();
    assert!(
        declared_estimate(&manifest, Some(&model), Applicability::Applicable)
            .worst_case_steps
            .declared()
            .is_some()
    );
    for applicability in [Applicability::Unsupported, Applicability::Unknown] {
        let e = declared_estimate(&manifest, Some(&model), applicability);
        assert!(
            matches!(&e.worst_case_steps, Bound::Undeclared { reason } if reason.contains("outside the domain"))
        );
    }
    let unheld = declared_estimate(&manifest, None, Applicability::Applicable);
    assert!(matches!(&unheld.worst_case_bytes, Bound::Undeclared { reason } if !reason.is_empty()));
    manifest.resource_model_ref = None;
    let e = declared_estimate(&manifest, Some(&model), Applicability::Applicable);
    for bound in [&e.worst_case_steps, &e.worst_case_bytes] {
        assert!(
            matches!(bound, Bound::Undeclared { reason } if reason.contains("names no resource model"))
        );
    }
    assert_eq!(e.to_value()["worst_case_steps"]["value"], Value::Null);
}

#[test]
fn a_resource_model_is_a_closed_strict_document() {
    let good: Value = serde_json::from_str(AnswerNormalizer::RESOURCE_MODEL_JSON).unwrap();
    let refused = |mutate: &dyn Fn(&mut Value)| {
        let mut doc = good.clone();
        mutate(&mut doc);
        assert!(ResourceModel::parse(&doc.to_string()).is_err(), "{doc}");
    };
    refused(&|d| d["extra"] = json!(1));
    refused(&|d| d["schema"] = json!("other/1"));
    refused(&|d| d["max_input_units"] = json!(0));
    refused(&|d| d["worst_case_steps"] = json!("4352"));
    refused(&|d| d["worst_case_steps"] = json!(null));
    refused(&|d| {
        d.as_object_mut().unwrap().remove("capability");
    });
    assert!(ResourceModel::parse(r#"{"schema": 1.5}"#).is_err());
    assert!(ResourceModel::parse(&good.to_string()).is_ok());
}

// ----------------------------------------------------- answer normalizer

#[test]
fn the_normalizer_gives_the_canonical_form_of_each_declared_type() {
    let table = Table::builtin().unwrap();
    let mm = table.lookup(NORMALIZER).unwrap();
    let big = "9".repeat(300);
    let cases: Vec<(&str, &str, &str)> = vec![
        ("integer", "42", "42"),
        ("integer", "  +0042\n", "42"),
        ("integer", "-0", "0"),
        ("integer", "+000", "0"),
        ("integer", "-007", "-7"),
        ("decimal", "1.50", "1.5"),
        ("decimal", "2.0", "2"),
        ("decimal", "-0.0", "0"),
        ("decimal", "+001.2300", "1.23"),
        ("decimal", "-0.50", "-0.5"),
        ("decimal", "7", "7"),
        ("decimal", "0.000", "0"),
        ("rational", "6/4", "3/2"),
        ("rational", " 6 / -4 ", "-3/2"),
        ("rational", "-6/-4", "3/2"),
        ("rational", "0/5", "0/1"),
        ("rational", "-0/5", "0/1"),
        ("rational", "3", "3/1"),
        ("rational", "-12", "-12/1"),
        ("rational", "007/021", "1/3"),
        (
            "rational",
            "340282366920938463463374607431768211455/340282366920938463463374607431768211455",
            "1/1",
        ),
        ("boolean", "TRUE", "true"),
        ("boolean", " False ", "false"),
        ("text", "  hello   world \t", "hello world"),
        ("text", "a\tb", "a b"),
        ("text", "naïve — ok", "naïve — ok"),
    ];
    assert_eq!(AnswerType::ALL.len(), 5);
    for answer_type in AnswerType::ALL {
        assert!(
            cases.iter().filter(|c| c.0 == answer_type.as_str()).count() >= 2,
            "{answer_type} has no case"
        );
    }
    for (answer_type, raw, want) in cases {
        assert_eq!(
            normalize(mm, answer_type, raw).as_deref(),
            Some(want),
            "{answer_type} {raw:?}"
        );
        // Normalizing a canonical form returns it unchanged.
        assert_eq!(
            normalize(mm, answer_type, want).as_deref(),
            Some(want),
            "{answer_type} {want:?}"
        );
    }
    // An integer of any length within the size limit is exact.
    assert_eq!(
        normalize(mm, "integer", &format!("+00{big}")),
        Some(big.clone())
    );
    assert_eq!(
        normalize(mm, "decimal", &format!("-{big}.{big}00")),
        Some(format!("-{big}.{big}"))
    );
}

/// A test-local reference: the value of a generated answer, kept apart from
/// the text the normalizer sees.
fn decorate(rng: &mut SplitMix64, negative: bool, digits: &str) -> String {
    let sign = match (negative, rng.below(2)) {
        (true, _) => "-",
        (false, 0) => "+",
        (false, _) => "",
    };
    format!("{sign}{}{digits}", "0".repeat(rng.below(3) as usize))
}

fn pad(rng: &mut SplitMix64, s: String) -> String {
    let ws = [" ", "\t", "\n", ""];
    format!(
        "{}{s}{}",
        ws[rng.below(4) as usize],
        ws[rng.below(4) as usize]
    )
}

fn reference_gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        reference_gcd(b, a % b)
    }
}

#[test]
fn normalized_forms_match_a_reference_and_equality_matches_the_value() {
    let table = Table::builtin().unwrap();
    let normalizer = table.lookup(NORMALIZER).unwrap();
    let checker = table.lookup(EQUIVALENCE).unwrap();
    let model = ResourceModel::parse(AnswerNormalizer::RESOURCE_MODEL_JSON).unwrap();
    let verdict = |answer_type: &str, a: &str, b: &str| {
        let input = pair(answer(answer_type, a), answer(answer_type, b));
        // Every normalizer output is a normalized answer to the checker,
        // whose recognizers share no code with the normalizer.
        assert_eq!(
            checker.supports(&input, &ctx()),
            Applicability::Applicable,
            "{answer_type}: {a:?} {b:?}"
        );
        let result = checker.execute(&input, &ctx(), &live());
        assert_eq!(result.status, ExecutionStatus::Success);
        match result.output.unwrap().as_text().unwrap() {
            "equal" => true,
            "not_equal" => false,
            other => panic!("{other:?}"),
        }
    };
    let mut equal_seen = 0u32;
    let mut unequal_seen = 0u32;
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for _ in 0..300 {
            // Two small values, so that equal values are frequent.
            let mut values = [(false, 0u64, 1u64); 2];
            for v in &mut values {
                *v = (rng.chance(2), rng.below(13), 1 + rng.below(12));
            }
            if rng.below(4) == 0 {
                values[1] = values[0];
            }
            // integer: (negative, n).
            let ints: Vec<String> = values
                .iter()
                .map(|&(neg, n, _)| {
                    let raw = decorate(&mut rng, neg, &n.to_string());
                    let raw = pad(&mut rng, raw);
                    let got = normalize(normalizer, "integer", &raw).unwrap();
                    let want = if neg && n != 0 {
                        format!("-{n}")
                    } else {
                        n.to_string()
                    };
                    assert_eq!(got, want, "seed {seed}: integer {raw:?}");
                    got
                })
                .collect();
            let same = (values[0].0 && values[0].1 != 0, values[0].1)
                == (values[1].0 && values[1].1 != 0, values[1].1);
            assert_eq!(
                verdict("integer", &ints[0], &ints[1]),
                same,
                "seed {seed}: {ints:?}"
            );

            // rational: (negative, n, d), written unreduced with random signs.
            let rats: Vec<String> = values
                .iter()
                .map(|&(neg, n, d)| {
                    let scale = 1 + rng.below(9);
                    let flip = rng.chance(2);
                    let raw = format!(
                        "{}{}/{}{}",
                        decorate(&mut rng, neg != flip, &(n * scale).to_string()),
                        [" ", ""][rng.below(2) as usize],
                        [" ", ""][rng.below(2) as usize],
                        decorate(&mut rng, flip, &(d * scale).to_string()),
                    );
                    let raw = pad(&mut rng, raw);
                    let got = normalize(normalizer, "rational", &raw).unwrap();
                    let g = reference_gcd(n, d);
                    let want = format!(
                        "{}{}/{}",
                        if neg && n != 0 { "-" } else { "" },
                        n / g,
                        d / g
                    );
                    assert_eq!(got, want, "seed {seed}: rational {raw:?}");
                    got
                })
                .collect();
            // Cross-multiplication on signed values: the reference notion of
            // equality, with no reduction.
            let signed = |(neg, n, d): (bool, u64, u64)| {
                (if neg { -(n as i128) } else { n as i128 }, d as i128)
            };
            let (a, b) = (signed(values[0]), signed(values[1]));
            let same = a.0 * b.1 == b.0 * a.1;
            assert_eq!(
                verdict("rational", &rats[0], &rats[1]),
                same,
                "seed {seed}: {rats:?}"
            );
            equal_seen += same as u32;
            unequal_seen += !same as u32;

            // decimal: n / 10^k with trailing zeros appended.
            let decs: Vec<(String, i128)> = values
                .iter()
                .map(|&(neg, n, _)| {
                    let k = rng.below(3) as u32;
                    let zeros = rng.below(3) as usize;
                    let digits = format!("{:0width$}", n, width = k as usize + 1);
                    let (whole, fraction) = digits.split_at(digits.len() - k as usize);
                    let body = if k == 0 && zeros == 0 {
                        whole.to_string()
                    } else {
                        format!(
                            "{whole}.{fraction}{}",
                            "0".repeat(zeros.max((k == 0) as usize))
                        )
                    };
                    let raw = decorate(&mut rng, neg, &body);
                    let raw = pad(&mut rng, raw);
                    let got = normalize(normalizer, "decimal", &raw)
                        .unwrap_or_else(|| panic!("seed {seed}: decimal {raw:?}"));
                    // The value in thousandths.
                    let thousandths = n as i128 * 10i128.pow(3 - k) * if neg { -1 } else { 1 };
                    (got, thousandths)
                })
                .collect();
            assert_eq!(
                verdict("decimal", &decs[0].0, &decs[1].0),
                decs[0].1 == decs[1].1,
                "seed {seed}: {decs:?}"
            );
        }
    }
    assert!(
        equal_seen > 50 && unequal_seen > 500,
        "{equal_seen} equal, {unequal_seen} unequal"
    );

    // Steps and output size stay within the declared worst case, at the
    // largest supported inputs.
    let max = model.max_input_units as usize;
    let worst = [
        ("integer", "7".repeat(max)),
        (
            "decimal",
            format!("{}.{}", "7".repeat(max / 2), "7".repeat(max / 2 - 1)),
        ),
        ("text", "x".repeat(max)),
        // Consecutive Fibonacci numbers: the longest Euclid run below 2^128.
        (
            "rational",
            "205697230343233228174223751303346572685/127127879743834334146972278486287885163"
                .to_string(),
        ),
    ];
    for (answer_type, raw) in worst {
        let input = raw_answer(answer_type, &raw);
        let result = normalizer.execute(&input, &ctx(), &live());
        assert_eq!(result.status, ExecutionStatus::Success, "{answer_type}");
        assert!(result.steps_used > 0);
        assert!(
            result.steps_used <= model.worst_case_steps.unwrap(),
            "{answer_type}: {} steps",
            result.steps_used
        );
        let out = result.output.unwrap();
        let value = out.as_record().unwrap()["value"].as_text().unwrap();
        assert!(value.len() as u64 + raw.len() as u64 <= model.worst_case_bytes.unwrap());
    }
}

// --------------------------------------------------- equivalence checker

#[test]
fn the_checker_answers_equal_or_not_equal_for_two_normalized_answers_of_one_type() {
    let table = Table::builtin().unwrap();
    let mm = table.lookup(EQUIVALENCE).unwrap();
    let cases = [
        ("integer", "42", "42", "equal"),
        ("integer", "42", "-42", "not_equal"),
        ("integer", "0", "0", "equal"),
        ("decimal", "1.5", "1.5", "equal"),
        ("decimal", "1.5", "1.25", "not_equal"),
        ("decimal", "-0.5", "0.5", "not_equal"),
        ("rational", "-3/2", "-3/2", "equal"),
        ("rational", "1/3", "2/3", "not_equal"),
        ("rational", "0/1", "0/1", "equal"),
        ("boolean", "true", "true", "equal"),
        ("boolean", "true", "false", "not_equal"),
        ("text", "hello world", "hello world", "equal"),
        ("text", "hello world", "Hello world", "not_equal"),
    ];
    for (answer_type, left, right, want) in cases {
        for (l, r) in [(left, right), (right, left)] {
            let input = pair(answer(answer_type, l), answer(answer_type, r));
            assert_eq!(
                mm.supports(&input, &ctx()),
                Applicability::Applicable,
                "{answer_type} {l} {r}"
            );
            let result = mm.execute(&input, &ctx(), &live());
            assert_eq!(result.status, ExecutionStatus::Success);
            assert_eq!(
                result.output,
                Some(TypedValue::text(want)),
                "{answer_type} {l} {r}"
            );
            assert_eq!(result.steps_used, (l.len() + r.len()) as u64);
        }
    }
}

#[test]
fn mixed_and_undeclared_types_are_answered_by_the_guard_never_by_execute() {
    let table = Table::builtin().unwrap();
    let mm = table.lookup(EQUIVALENCE).unwrap();
    // The same text under two declared types: not "equal", not "not_equal".
    let mixed = pair(answer("integer", "1"), answer("decimal", "1"));
    assert_eq!(mm.supports(&mixed, &ctx()), Applicability::Unsupported);
    // A type this revision does not declare, even with identical texts.
    let undeclared = pair(answer("matrix", "[[1]]"), answer("matrix", "[[1]]"));
    assert_eq!(mm.supports(&undeclared, &ctx()), Applicability::Unknown);
    for input in [mixed, undeclared] {
        let result = mm.execute(&input, &ctx(), &live());
        assert_eq!(result.status, ExecutionStatus::Unsupported);
        assert_whole(&result);
        let text = result.to_value().to_string();
        assert!(!text.contains("equal"), "execute answered: {text}");
    }
}

// ----------------------------------------------------- consensus reducer

#[test]
fn the_consensus_reducer_primitive_is_the_engine_reducer() {
    let table = Table::builtin().unwrap();
    let mm = table.lookup(REDUCER).unwrap();
    assert_eq!(mm.manifest().kind, ForgePrimitiveKind::Reducer);
    let input = valid_input(REDUCER);
    let result = mm.execute(&input, &ctx(), &live());
    assert_eq!(result.status, ExecutionStatus::Success);
    assert_eq!(result.steps_used, 4);
    let output = result.output.clone().unwrap().to_json();
    // The same state the engine gives for the same batch.
    let batch = EventBatch::from_value(&input.to_json()).unwrap();
    assert_eq!(output, reduce(&batch).to_value());
    // The cancel event sits before a completed result: the result counts.
    assert_eq!(
        output["outcome"],
        json!({"state": "agreed", "candidate": "42"})
    );
    assert_eq!(output["verification_status"], "PASS");
    assert_eq!(output["liabilities"], json!(["r3"]));

    // Invariant to event order through the ForgePrimitive interface too.
    let events = input.to_json()["events"].as_array().unwrap().clone();
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        let mut shuffled = events.clone();
        rng.shuffle(&mut shuffled);
        let again = mm.execute(
            &tv(json!({"quorum": 2, "events": shuffled})),
            &ctx(),
            &live(),
        );
        assert_eq!(again.output, result.output, "seed {seed}");
    }

    // A batch in which nothing ended: the record carries a null status, and
    // the typed value keeps it.
    let pending = mm.execute(
        &tv(json!({"quorum": 1, "events": [{"type": "started", "run_id": "r1"}]})),
        &ctx(),
        &live(),
    );
    let record = pending.output.unwrap();
    assert_eq!(
        record.as_record().unwrap()["execution_status"],
        TypedValue::Null
    );
    assert_eq!(record.to_json()["verification_status"], "NOT_RUN");
}

// ---------------------------------------------------------- typed values

#[test]
fn typed_values_are_exact_and_round_trip_through_json() {
    let doc = json!({"a": [1, -2, true, null, "x"], "b": {"c": 9007199254740991i64}});
    let value = TypedValue::from_json(&doc).unwrap();
    assert_eq!(value.to_json(), doc);
    assert_eq!(
        value.as_record().unwrap()["a"],
        TypedValue::List(vec![
            TypedValue::Integer(1),
            TypedValue::Integer(-2),
            TypedValue::Boolean(true),
            TypedValue::Null,
            TypedValue::text("x"),
        ])
    );
    assert_eq!(
        TypedValue::record([("k", TypedValue::Integer(1))]).to_json(),
        json!({"k": 1})
    );
    // No float, at any depth, and no integer outside the signed range.
    for bad in [json!(1.5), json!({"a": [0.1]}), json!([u64::MAX])] {
        match TypedValue::from_json(&bad) {
            Err(ForgeError::Refused {
                operation: "primitive.value",
                ..
            }) => {}
            other => panic!("{bad}: {other:?}"),
        }
    }
    assert!(TypedValue::from_json(&doc).is_ok());
}
