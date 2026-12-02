//! FI-11: the `forge-intel` binary, every verb once on success and once on a
//! refusal or a usage error.
//!
//! Each test runs the built binary as a child process and reads its exit code
//! and both streams. The rule under test is the same for every verb:
//!
//! * exit 0: stdout is one canonical JSON document and a newline, stderr is
//!   empty;
//! * exit 2: stdout is empty, stderr holds the usage text;
//! * exit 3: stdout is empty, stderr is one JSON object naming the refusal.
//!
//! Where the library gives the same answer in process, the CLI output is
//! compared with it, so a verb cannot print something the library would not.

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use axon_forge_intel::bench::{
    ARM_BASELINE, ARM_DIRECT_NATIVE, ARM_FIXED_STRATEGY, ARM_SALVAGE, ROWS_FILE, SALVAGE_ENV,
};
use axon_forge_intel::contracts::{
    document_ref, validate_and_check, Contract, ContractKind, Dtype, Effect, Fallback,
    NumericProfile, OverflowPolicy, Termination, DIRECT_NATIVE,
};
use axon_forge_intel::primitive::{Context, Table, TypedValue};
use axon_forge_intel::pathway::{
    InputPort, NodeDeterminism, PathwaySource, PortRef, RewriteRequest, SourceEdge, SourceNode,
};
use axon_forge_intel::proc::CancelToken;
use axon_forge_intel::strategy::{strategy_profile, StrategyConfiguration};
use axon_forge_intel::verify::{reduce, EventBatch};
use axon_forge_intel::ws::example::bracket_depth_request;
use axon_forge_intel::ws::{
    Circuit, CoreRequest, CoreSource, Decimal, ReferenceDecl, Wire, WireSpec,
};

use common::{pkg_dir, read_json, scrambled_text, SplitMix64};

const HEX: &str = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
const DOUBLING: &str = "literal:\n    n * 2\n";

// ---------------------------------------------------------------- helpers

struct Ran {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

fn forge(args: &[&str]) -> Ran {
    let out = Command::new(env!("CARGO_BIN_EXE_forge-intel"))
        .args(args)
        .output()
        .expect("forge-intel starts");
    Ran {
        code: out.status.code(),
        stdout: String::from_utf8(out.stdout).expect("stdout is UTF-8"),
        stderr: String::from_utf8(out.stderr).expect("stderr is UTF-8"),
    }
}

/// Exit 0: the document on stdout, which is canonical, and nothing on stderr.
fn ok(args: &[&str]) -> Value {
    let ran = forge(args);
    assert_eq!(ran.code, Some(0), "{args:?}: {}", ran.stderr);
    assert_eq!(ran.stderr, "", "{args:?}");
    let body = ran
        .stdout
        .strip_suffix('\n')
        .unwrap_or_else(|| panic!("{args:?}: no final newline"));
    let value = axon_canonical::parse_value(body)
        .unwrap_or_else(|e| panic!("{args:?}: stdout is not strict JSON ({e:?}): {body}"));
    assert_eq!(
        axon_canonical::canonical_bytes(&value).unwrap(),
        body.as_bytes(),
        "{args:?}: stdout is not canonical"
    );
    value
}

/// Exit 3: nothing on stdout, one JSON object on stderr whose `error` is
/// `error`. Returns the object.
fn refused(args: &[&str], error: &str) -> Value {
    let ran = forge(args);
    assert_eq!(ran.code, Some(3), "{args:?}: {} {}", ran.stdout, ran.stderr);
    assert_eq!(ran.stdout, "", "{args:?}: a refusal leaves no output");
    let record: Value = serde_json::from_str(ran.stderr.trim_end()).unwrap_or_else(|e| {
        panic!(
            "{args:?}: stderr is not one JSON object ({e}): {}",
            ran.stderr
        )
    });
    assert_eq!(record["error"], error, "{args:?}: {record}");
    assert!(
        record["message"].as_str().is_some_and(|m| !m.is_empty()),
        "{args:?}: {record}"
    );
    record
}

/// Exit 2: nothing on stdout; stderr holds `says` and the usage text.
fn usage(args: &[&str], says: &str) {
    let ran = forge(args);
    assert_eq!(ran.code, Some(2), "{args:?}: {} {}", ran.stdout, ran.stderr);
    assert_eq!(ran.stdout, "", "{args:?}");
    assert!(ran.stderr.contains(says), "{args:?}: {}", ran.stderr);
    assert!(
        ran.stderr.contains("usage: forge-intel <verb>"),
        "{args:?}: {}",
        ran.stderr
    );
}

/// Writes `value` under `dir` and returns the path as text.
fn file(dir: &Path, name: &str, value: &Value) -> String {
    text_file(dir, name, &serde_json::to_string(value).unwrap())
}

fn text_file(dir: &Path, name: &str, text: &str) -> String {
    let path = dir.join(name);
    std::fs::write(&path, text).unwrap();
    path.to_str().expect("a UTF-8 temp path").to_string()
}

fn path_text(path: &Path) -> String {
    path.to_str().expect("a UTF-8 path").to_string()
}

fn fixture_bases() -> serde_json::Map<String, Value> {
    read_json(&pkg_dir().join("conformance/fixtures.json"))["bases"]
        .as_object()
        .expect("fixture bases")
        .clone()
}

fn cl22() -> String {
    format!("cl22:{HEX}")
}

// ------------------------------------------------------------ the command line

#[test]
fn a_malformed_command_line_exits_2_with_the_usage_text() {
    usage(&[], "no verb");
    usage(&["frobnicate"], "unknown verb: frobnicate");
    for group in ["primitive", "verify", "guard", "pathway", "ws", "bench", "perf"] {
        usage(&[group], &format!("{group}: no verb"));
        usage(
            &[group, "nothing"],
            &format!("unknown verb: {group} nothing"),
        );
    }
    usage(
        &["ref", "a.json", "--verbose", "1"],
        "unknown flag --verbose",
    );
    usage(
        &["primitive", "run", "x@1", "in.json", "--implementation"],
        "--implementation needs a value",
    );
    usage(
        &[
            "pathway",
            "compile",
            "s.json",
            "--registry-projection-ref",
            "a",
            "--registry-projection-ref",
            "b",
        ],
        "--registry-projection-ref given twice",
    );
}

// ---------------------------------------------------------------- validate

#[test]
fn validate_accepts_every_fixture_base_and_refuses_a_broken_one() {
    let dir = tempfile::tempdir().unwrap();
    let bases = fixture_bases();
    assert_eq!(bases.len(), ContractKind::ALL.len());
    // The verdict is the library's, both layers. The fixture bases are
    // schema-valid; the ones that carry a placeholder where a canonical
    // reference belongs are refused by the semantic layer.
    let (mut valid, mut placeholders) = (0, 0);
    for (name, base) in &bases {
        let kind = ContractKind::from_wire(name).expect("a fixture base names a contract kind");
        let path = file(dir.path(), &format!("{name}.json"), base);
        match validate_and_check(kind, &serde_json::to_string(base).unwrap()) {
            Ok(()) => {
                valid += 1;
                assert_eq!(
                    ok(&["validate", name, &path]),
                    json!({"kind": name, "valid": true})
                );
            }
            Err(refusal) => {
                placeholders += 1;
                let record = refused(&["validate", name, &path], "semantic");
                assert_eq!(record, refusal.to_value());
            }
        }
    }
    assert!(
        valid >= 3 && placeholders >= 2,
        "{valid} valid, {placeholders} refused"
    );
    // With the caller's reference in place of the placeholder it is valid.
    let mut evidence = bases["intelligence-evidence-payload"].clone();
    evidence["axon_evidence_ref"] = json!(cl22());
    let path = file(dir.path(), "evidence.json", &evidence);
    assert_eq!(
        ok(&["validate", "intelligence-evidence-payload", &path]),
        json!({"kind": "intelligence-evidence-payload", "valid": true})
    );

    // The schema layer: a required property is gone.
    let mut broken = bases["performance-report-payload"].clone();
    broken.as_object_mut().unwrap().remove("recommendation");
    let path = file(dir.path(), "broken.json", &broken);
    let record = refused(&["validate", "performance-report-payload", &path], "schema");
    assert_eq!(record["kind"], "performance-report-payload");
    // A document of another kind is not this kind.
    let other = file(dir.path(), "other.json", &bases["pathway-graph"]);
    refused(
        &["validate", "performance-report-payload", &other],
        "schema",
    );
    // Text that is not strict JSON, and a file that is not there.
    let twice = text_file(dir.path(), "twice.json", "{\"a\": 1, \"a\": 2}");
    refused(&["validate", "pathway-graph", &twice], "json");
    refused(
        &[
            "validate",
            "pathway-graph",
            &path_text(&dir.path().join("absent.json")),
        ],
        "io",
    );

    usage(&["validate", "no-such-kind", &path], "unknown kind");
    usage(
        &["validate", "pathway-graph"],
        "1 positional argument(s), expected 2",
    );
}

// --------------------------------------------------------------------- ref

#[test]
fn ref_prints_the_document_reference_and_refuses_text_that_is_not_strict_json() {
    let dir = tempfile::tempdir().unwrap();
    let base = &fixture_bases()["forge-primitive-manifest"];
    let compact = serde_json::to_string(base).unwrap();
    let expected = document_ref(&compact).unwrap();
    assert!(expected.starts_with("cl22:"), "{expected}");
    let path = text_file(dir.path(), "m.json", &compact);
    assert_eq!(ok(&["ref", &path]), json!({"ref": expected}));
    // The reference is of the canonical form, not of the bytes in the file.
    let scrambled = scrambled_text(base, &mut SplitMix64::new(7));
    assert_ne!(scrambled, compact);
    let path = text_file(dir.path(), "scrambled.json", &scrambled);
    assert_eq!(ok(&["ref", &path]), json!({"ref": expected}));

    let path = text_file(dir.path(), "float.json", "{\"a\": 1.5}");
    refused(&["ref", &path], "json");
    usage(&["ref"], "0 positional argument(s), expected 1");
}

// ------------------------------------------------------------------ mm run

#[test]
fn mm_run_executes_a_table_entry_and_refuses_one_the_table_does_not_hold() {
    const NORMALIZER: &str = "forge.intel.answer_normalizer@1";
    let dir = tempfile::tempdir().unwrap();
    let input = json!({"answer_type": "rational", "raw": " 6 / -4 "});
    let path = file(dir.path(), "in.json", &input);
    let printed = ok(&["primitive", "run", NORMALIZER, &path]);
    assert_eq!(printed["status"], "SUCCESS");
    assert_eq!(printed["capability"], NORMALIZER);
    let table = Table::builtin().unwrap();
    let in_process = table
        .lookup(NORMALIZER)
        .unwrap()
        .execute(
            &TypedValue::from_json(&input).unwrap(),
            &Context::within(std::time::Duration::from_secs(600)),
            &CancelToken::new(),
        )
        .to_value();
    assert_eq!(printed, in_process);
    assert!(!printed["output"].is_null());

    // An input outside the domain is a result, not a refusal: the run ended
    // `UNSUPPORTED` with no output, and the call returned.
    let outside = file(
        dir.path(),
        "outside.json",
        &json!({"answer_type": "integer", "raw": "1.5"}),
    );
    let printed = ok(&["primitive", "run", NORMALIZER, &outside]);
    assert_eq!(printed["status"], "UNSUPPORTED");
    assert!(printed["output"].is_null());

    // The revision is part of the key.
    let record = refused(
        &["primitive", "run", "forge.intel.answer_normalizer@2", &path],
        "refused",
    );
    assert_eq!(record["operation"], "primitive.lookup");
    assert_eq!(record["field"], "capability");
    usage(
        &["primitive", "run", NORMALIZER, &path, "--deadline-ms", "0"],
        "not a positive count of milliseconds",
    );
}

// ----------------------------------------------------------- verify reduce

#[test]
fn verify_reduce_prints_the_consensus_state_and_refuses_an_unknown_event() {
    let dir = tempfile::tempdir().unwrap();
    let batch = json!({"quorum": 2, "events": [
        {"type": "completed", "run_id": "r1", "candidate": "42", "method": "m1", "seed": 1,
         "role": "", "execution_status": "SUCCESS", "mechanical": true},
        {"type": "cancel_requested"},
        {"type": "completed", "run_id": "r2", "candidate": "42", "method": "m2", "seed": 2,
         "role": "", "execution_status": "SUCCESS", "mechanical": true},
        {"type": "started", "run_id": "r3"}
    ]});
    let path = file(dir.path(), "batch.json", &batch);
    let printed = ok(&["verify", "reduce", &path]);
    assert_eq!(
        printed,
        reduce(&EventBatch::from_value(&batch).unwrap()).to_value()
    );
    assert_eq!(printed["quorum"], 2);
    assert_eq!(printed["outcome"]["state"], "agreed");
    assert_eq!(printed["outcome"]["candidate"], "42");
    assert_eq!(printed["counts"]["cancel_unconfirmed"], 1);

    let unknown = file(
        dir.path(),
        "unknown.json",
        &json!({"quorum": 1, "events": [{"type": "finished"}]}),
    );
    let record = refused(&["verify", "reduce", &unknown], "schema");
    assert_eq!(record["path"], "$.events[0].type");
    usage(
        &["verify", "reduce"],
        "0 positional argument(s), expected 1",
    );
}

// ------------------------------------------------------------- guard check

#[test]
fn guard_check_classifies_real_reproducers_and_refuses_a_duplicate_id() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let candidate = dir.path().join("candidate");
    for (side, value) in [(&base, "4\n"), (&candidate, "5\n")] {
        std::fs::create_dir(side).unwrap();
        std::fs::write(side.join("value.txt"), value).unwrap();
    }
    let sh =
        |id: &str, program: &str| json!({"id": id, "program": "/bin/sh", "args": ["-c", program]});
    let request = |reproducers: Vec<Value>| {
        json!({
            "repo_snapshot_ref": "snapshot:s1",
            "base_rev": "rev:base",
            "diff_ref": "diff:d1",
            "base_dir": path_text(&base),
            "candidate_dir": path_text(&candidate),
            "run_deadline_ms": 300_000,
            "reproducers": reproducers,
        })
    };
    let path = file(
        dir.path(),
        "request.json",
        &request(vec![
            sh("value-is-4", "test \"$(cat value.txt)\" = 4"),
            sh("value-is-5", "test \"$(cat value.txt)\" = 5"),
        ]),
    );
    let printed = ok(&["guard", "check", &path]);
    assert_eq!(printed["status"], "regression_demonstrated");
    assert_eq!(printed["demonstrated_regressions"], json!(["value-is-4"]));
    assert_eq!(printed["repo_snapshot_ref"], "snapshot:s1");
    let class = |id: &str| {
        printed["results"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["reproducer_id"] == id)
            .unwrap_or_else(|| panic!("no result for {id}"))["classification"]
            .clone()
    };
    assert_eq!(class("value-is-4"), "demonstrated_regression");
    assert_eq!(class("value-is-5"), "fixed_by_candidate");

    let twice = file(
        dir.path(),
        "twice.json",
        &request(vec![sh("same", "true"), sh("same", "true")]),
    );
    let record = refused(&["guard", "check", &twice], "refused");
    assert_eq!(record["operation"], "guard.check");
    assert_eq!(record["field"], "requirements.reproducers[1].id");
    // The shape is read before anything runs.
    let no_dirs = file(dir.path(), "no-dirs.json", &json!({"reproducers": []}));
    refused(&["guard", "check", &no_dirs], "schema");
    usage(&["guard", "check"], "0 positional argument(s), expected 1");
}

// ----------------------------------------------------------------- pathway

const INT: &str = "pathway.type.int@1";

fn op(id: &str, short: &str, inputs: Vec<InputPort>) -> SourceNode {
    SourceNode {
        node_id: id.to_string(),
        capability_ref: format!("pathway.op.{short}@1"),
        inputs,
        outputs: vec![INT.to_string()],
        effect: Effect::Pure,
        determinism: NodeDeterminism::Deterministic,
        max_iterations: Some(1),
        loop_head: false,
        cancellation_point: false,
        audit_record_refs: Vec::new(),
        obligation_refs: Vec::new(),
        memoized: false,
    }
}

fn wire(from: &str, to: (&str, usize)) -> SourceEdge {
    SourceEdge {
        from: PortRef::new(from, 0),
        to: PortRef::new(to.0, to.1),
        type_ref: INT.to_string(),
        condition_ref: None,
    }
}

/// `out = neg(x) + (2 + 3)`: the node `k` has every input pinned.
fn pathway_source() -> PathwaySource {
    PathwaySource {
        id: "pathway.cli".to_string(),
        revision: "1".to_string(),
        entry: "n0".to_string(),
        nodes: vec![
            op("n0", "neg", vec![InputPort::open(INT)]),
            op(
                "k",
                "add",
                vec![InputPort::pinned(INT, 2), InputPort::pinned(INT, 3)],
            ),
            op(
                "out",
                "add",
                vec![InputPort::open(INT), InputPort::open(INT)],
            ),
        ],
        edges: vec![wire("n0", ("out", 0)), wire("k", ("out", 1))],
        outputs: vec![PortRef::new("out", 0)],
        fallback: Fallback::Refuse,
        verification_obligation_refs: vec!["obligation.result-matches-reference".to_string()],
        applied_rewrites: Vec::new(),
        provenance_ref: "test:pathway".to_string(),
    }
}

/// The printed graph passes both contract layers.
fn assert_graph(printed: &Value) {
    validate_and_check(
        ContractKind::PathwayGraph,
        &serde_json::to_string(&printed["graph"]).unwrap(),
    )
    .unwrap();
}

#[test]
fn pathway_compile_prints_a_graph_and_refuses_a_source_that_breaks_a_rule() {
    let dir = tempfile::tempdir().unwrap();
    let source = pathway_source();
    let path = file(dir.path(), "source.json", &source.to_value());
    let registry = cl22();
    let printed = ok(&[
        "pathway",
        "compile",
        &path,
        "--registry-projection-ref",
        &registry,
    ]);
    assert_graph(&printed);
    assert_eq!(printed["registry_projection_ref"], registry.as_str());
    assert_eq!(printed["source"], source.to_value());
    assert_eq!(printed["source_ref"], source.source_ref().unwrap().as_str());
    assert_eq!(printed["graph"]["nodes"].as_array().unwrap().len(), 3);

    // An edge from a node that does not exist.
    let mut dangling = source.clone();
    dangling.edges[1].from = PortRef::new("ghost", 0);
    let bad = file(dir.path(), "dangling.json", &dangling.to_value());
    let record = refused(
        &[
            "pathway",
            "compile",
            &bad,
            "--registry-projection-ref",
            &registry,
        ],
        "refused",
    );
    assert!(
        record["reason"].as_str().unwrap().contains("ghost")
            || record["field"].as_str().unwrap().contains("edges"),
        "{record}"
    );
    // The projection reference is the caller's to supply.
    refused(
        &["pathway", "compile", &path, "--registry-projection-ref", ""],
        "refused",
    );
    usage(
        &["pathway", "compile", &path],
        "--registry-projection-ref is required",
    );
}

#[test]
fn pathway_rewrite_prints_the_rewritten_pathway_and_refuses_an_unsound_request() {
    let dir = tempfile::tempdir().unwrap();
    let source = pathway_source();
    let source_path = file(dir.path(), "source.json", &source.to_value());
    let fold = |node: &str| {
        RewriteRequest::ConstantFolding {
            node: node.to_string(),
        }
        .to_value()
    };
    let request = file(dir.path(), "fold-k.json", &fold("k"));
    let reference = cl22();
    /// `pathway rewrite <source> <request>` with both references.
    fn run<'a>(
        source: &'a str,
        request: &'a str,
        reference: &'a str,
        evidence: &'a str,
    ) -> [&'a str; 8] {
        [
            "pathway",
            "rewrite",
            source,
            request,
            "--registry-projection-ref",
            reference,
            "--equivalence-evidence-ref",
            evidence,
        ]
    }
    let printed = ok(&run(&source_path, &request, &reference, &reference));
    assert_graph(&printed);
    // `k` is gone and its value is pinned on its consumer.
    let nodes = printed["source"]["nodes"].as_array().unwrap();
    assert_eq!(nodes.len(), 2);
    assert!(nodes.iter().all(|n| n["node_id"] != "k"));
    let out = nodes.iter().find(|n| n["node_id"] == "out").unwrap();
    assert_eq!(out["inputs"][1]["constant"], 5);
    let applied = printed["graph"]["applied_rewrites"].as_array().unwrap();
    assert_eq!(applied.len(), 1);
    assert_eq!(applied[0]["rewrite"], "constant_folding");
    assert_eq!(applied[0]["equivalence_evidence_ref"], reference.as_str());
    assert_ne!(printed["source_ref"], source.source_ref().unwrap().as_str());

    // `out` has an open input: folding it would change the meaning.
    let unsound = file(dir.path(), "fold-out.json", &fold("out"));
    let record = refused(
        &run(&source_path, &unsound, &reference, &reference),
        "refused",
    );
    assert!(
        record["reason"].as_str().unwrap().contains("not pinned"),
        "{record}"
    );
    // A rewrite without the caller's equivalence evidence is not applied.
    refused(&run(&source_path, &request, &reference, ""), "refused");
    usage(
        &[
            "pathway",
            "rewrite",
            &source_path,
            &request,
            "--registry-projection-ref",
            &reference,
        ],
        "--equivalence-evidence-ref is required",
    );
}

// --------------------------------------------------------- ws compile-core

#[test]
fn ws_compile_core_prints_a_qualified_body_and_refuses_a_wire_that_can_overflow() {
    let dir = tempfile::tempdir().unwrap();
    let request = bracket_depth_request(4, 2, Dtype::Int64);
    let path = file(dir.path(), "request.json", &request.to_value());
    let printed = ok(&["ws", "compile-core", &path]);
    assert_eq!(printed, request.compile().unwrap().to_value());
    assert_eq!(printed["observation"]["verification_status"], "PASS");
    assert_eq!(printed["observation"]["evidence_class"], "E2");
    assert_eq!(
        printed["observation"]["qualification"]["points_tested"], "81",
        "3^4 points, every one"
    );
    // Without the caller's references there is a body and no core document.
    assert!(printed.get("document").is_none());

    let mut manifest = fixture_bases()["forge-primitive-manifest"].clone();
    manifest["id"] = json!("ws.bracket_depth");
    manifest["kind"] = json!("weight_space_core");
    let evidence = |refs: Value| {
        json!({
            "id": "ws.bracket_depth.core",
            "revision": "1",
            "manifest": manifest,
            "exactness_evidence_refs": refs,
        })
    };
    let supplied = file(dir.path(), "evidence.json", &evidence(json!([cl22()])));
    let with_document = ok(&["ws", "compile-core", &path, "--evidence", &supplied]);
    validate_and_check(
        ContractKind::WeightSpaceCore,
        &serde_json::to_string(&with_document["document"]).unwrap(),
    )
    .unwrap();
    assert_eq!(with_document["body"], printed["body"]);
    // No evidence reference, no document, and no body either.
    let none = file(dir.path(), "no-evidence.json", &evidence(json!([])));
    let record = refused(
        &["ws", "compile-core", &path, "--evidence", &none],
        "refused",
    );
    assert_eq!(record["field"], "evidence.exactness_evidence_refs");

    // y = 2x for x in -3..=10 reaches 20; the declared range stops at 19.
    let overflowing = CoreRequest {
        source: CoreSource {
            circuit: Circuit {
                wires: vec![
                    Wire::input("x", WireSpec::BoundedInt { min: -3, max: 10 }),
                    Wire::affine(
                        "y",
                        WireSpec::BoundedInt { min: -6, max: 19 },
                        Decimal::ZERO,
                        &[("x", Decimal::int(2))],
                    ),
                ],
                outputs: vec!["y".to_string()],
            },
            numeric_profile: NumericProfile {
                dtype: Dtype::Int64,
                overflow_policy: OverflowPolicy::Reject,
                max_abs_intermediate: None,
            },
            domain: None,
            sample: None,
        },
        native_reference: ReferenceDecl::BracketDepth { max_depth: 1 },
    };
    let bad = file(dir.path(), "overflow.json", &overflowing.to_value());
    let record = refused(&["ws", "compile-core", &bad], "refused");
    assert_eq!(record["operation"], "ws.bounds");
    assert_eq!(record["field"], "wires.y");
    usage(
        &["ws", "compile-core"],
        "0 positional argument(s), expected 1",
    );
}

// ------------------------------------------------- bench run, perf report

fn profile_value() -> Value {
    let mut configuration = StrategyConfiguration::repair(
        4,
        3,
        vec![
            "obligation:hidden-check".into(),
            "obligation:no-regression".into(),
        ],
    );
    configuration.termination = vec![Termination::Deadline, Termination::NoEvidenceGain];
    strategy_profile("strategy:fixed-walk", &configuration)
        .unwrap()
        .to_value()
}

fn fixture_tasks() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tasks")
}

/// One real `bench run` over the fixture task `double`, shared by the two
/// tests that read it: the directory that holds the inputs and the run record
/// as printed.
static BENCH_OUTPUT: LazyLock<(tempfile::TempDir, Value)> = LazyLock::new(|| {
    let dir = tempfile::tempdir().unwrap();
    let tasks = dir.path().join("tasks");
    std::fs::create_dir_all(tasks.join("double")).unwrap();
    for name in ["task.ax", "task.json"] {
        std::fs::copy(
            fixture_tasks().join("double").join(name),
            tasks.join("double").join(name),
        )
        .unwrap();
    }
    let profile = file(dir.path(), "profile.json", &profile_value());
    let printed = ok(&[
        "bench",
        "run",
        "--tasks",
        &path_text(&tasks),
        "--profile",
        &profile,
        "--cortex",
        &path_text(&common::cortex_bin()),
        "--axon",
        &path_text(&common::axon_bin()),
        "--generator",
        DOUBLING,
        "--out",
        &path_text(&dir.path().join("out")),
        "--run-deadline-ms",
        "900000",
        "--check-deadline-ms",
        "300000",
    ]);
    (dir, printed)
});

/// A `bench run` command line naming binaries that do not exist.
fn bench_without_binaries<'a>(tasks: &'a str, profile: &'a str, out: &'a str) -> [&'a str; 14] {
    [
        "bench",
        "run",
        "--tasks",
        tasks,
        "--profile",
        profile,
        "--cortex",
        "/nonexistent/cortex",
        "--axon",
        "/nonexistent/axon",
        "--generator",
        DOUBLING,
        "--out",
        out,
    ]
}

#[test]
fn bench_run_prints_one_row_per_task_and_arm_and_refuses_a_broken_profile() {
    let (dir, printed) = &*BENCH_OUTPUT;
    assert_eq!(printed["tasks"], json!(["double"]));
    assert_eq!(printed["generator"], DOUBLING);
    let rows = printed["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    for (row, arm) in rows.iter().zip([ARM_BASELINE, ARM_FIXED_STRATEGY]) {
        assert_eq!(row["task"], "double", "{row}");
        assert_eq!(row["arm"], arm, "{row}");
        assert_eq!(row["execution_status"], "SUCCESS", "{row}");
        assert_eq!(row["verification_status"], "PASS", "{row}");
        assert!(
            row["limitations"]
                .as_array()
                .unwrap()
                .iter()
                .any(|l| l == "mock_generator: literal"),
            "{row}"
        );
    }

    // Refusals stop before any child process: the binaries named here do not
    // exist and are never looked for.
    let tasks = path_text(&fixture_tasks());
    let out = path_text(&dir.path().join("out-refused"));
    let mut broken = profile_value();
    broken.as_object_mut().unwrap().remove("strategy_ref");
    let broken = file(dir.path(), "broken-profile.json", &broken);
    let record = refused(&bench_without_binaries(&tasks, &broken, &out), "schema");
    assert_eq!(record["kind"], "intelligence-strategy-profile");
    assert!(!Path::new(&out).exists(), "a refusal writes nothing");

    let profile = path_text(&dir.path().join("profile.json"));
    let absent = path_text(&dir.path().join("no-such-tasks"));
    refused(&bench_without_binaries(&absent, &profile, &out), "io");

    usage(
        &[
            "bench",
            "run",
            "--tasks",
            &tasks,
            "--profile",
            &profile,
            "--axon",
            "/nonexistent/axon",
            "--generator",
            DOUBLING,
            "--out",
            &out,
        ],
        "--cortex is required",
    );
}

fn comparison() -> Value {
    let unknown = json!({"value": null, "unknown_reason": "not measured by the harness"});
    json!({
        "incumbent_arm": ARM_BASELINE,
        "candidate_arm": ARM_FIXED_STRATEGY,
        "incumbent_ref": "strategy:fixed-walk#baseline",
        "candidate_ref": "strategy:fixed-walk",
        "workload_ref": "workload:fixture-tasks",
        "baselines": [DIRECT_NATIVE, ARM_BASELINE],
        "lifecycle_costs": {
            "discovery": unknown,
            "compilation": unknown,
            "evaluation": unknown,
            "failed_research": unknown,
            "maintenance": unknown,
        },
    })
}

#[test]
fn perf_report_prints_a_valid_payload_and_refuses_a_lost_trial() {
    let (_, run) = &*BENCH_OUTPUT;
    let dir = tempfile::tempdir().unwrap();
    let run_path = file(dir.path(), "run.json", run);
    let comparison_path = file(dir.path(), "comparison.json", &comparison());
    let experiment = format!("exp.fixture-repair@cl22:{HEX}");
    let evidence = cl22();
    let report = |run: &str, experiment: &str| {
        [
            "perf".to_string(),
            "report".to_string(),
            run.to_string(),
            comparison_path.clone(),
            "--experiment-ref".to_string(),
            experiment.to_string(),
            "--evidence-ref".to_string(),
            evidence.clone(),
        ]
    };
    fn words(owned: &[String; 8]) -> [&str; 8] {
        owned.each_ref().map(String::as_str)
    }

    let printed = ok(&words(&report(&run_path, &experiment)));
    validate_and_check(
        ContractKind::PerformanceReportPayload,
        &serde_json::to_string(&printed).unwrap(),
    )
    .unwrap();
    assert_eq!(printed["axon_evidence_ref"], evidence.as_str());
    assert_eq!(printed["axon_experiment_ref"], experiment.as_str());
    assert_eq!(printed["recommendation"], "HOLD");
    let arms = printed["arms"].as_array().unwrap();
    assert_eq!(arms.len(), 2);
    assert_eq!(arms[0]["tasks_total"], 1);
    assert_eq!(arms[1]["tasks_total"], 1);

    // A (task, arm) pair with no row is a lost trial, not a zero.
    let mut lost = run.clone();
    lost["rows"].as_array_mut().unwrap().pop();
    let lost_path = file(dir.path(), "lost.json", &lost);
    let record = refused(&words(&report(&lost_path, &experiment)), "refused");
    assert!(
        record["reason"].as_str().unwrap().contains("double"),
        "{record}"
    );
    // The experiment reference is the caller's, and it must be one.
    let record = refused(&words(&report(&run_path, "not-a-reference")), "semantic");
    assert_eq!(record["path"], "$.axon_experiment_ref");

    usage(
        &["perf", "report", &run_path, &comparison_path],
        "--experiment-ref is required",
    );
}

/// The run record stays under `axon-canonical`'s cap however large the
/// documents `cortex` prints: a row names the document kept in the output
/// directory, by path and digest, and does not embed it. 70 tasks of 2 arms,
/// each printing an 8 KB document, are 1.1 MB of documents.
#[test]
fn a_bench_run_over_many_tasks_keeps_its_record_under_the_canonical_cap() {
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let tasks = dir.path().join("tasks");
    for n in 0..70 {
        let task = tasks.join(format!("t{n:02}"));
        std::fs::create_dir_all(&task).unwrap();
        for name in ["task.ax", "task.json"] {
            std::fs::copy(fixture_tasks().join("double").join(name), task.join(name)).unwrap();
        }
    }
    let document = json!({
        "schema": "cortex-repair/1",
        "outcome": "scripted",
        "exit_code": 20,
        "budget": {"proposals_used": 1},
        "score": 0.5,
        "pad": "a".repeat(8000),
    })
    .to_string();
    let document_path = text_file(dir.path(), "document.json", &document);
    let script = |name: &str, body: &str| {
        let path = text_file(dir.path(), name, &format!("#!/bin/sh\n{body}\n"));
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    };
    // `cortex` prints the document and exits 20; the hidden check fails.
    let cortex = script("cortex", &format!("cat '{document_path}'\nexit 20"));
    let axon = script("axon", "exit 1");
    let profile = file(dir.path(), "profile.json", &profile_value());
    let out = dir.path().join("out");
    let args = [
        "bench",
        "run",
        "--tasks",
        &path_text(&tasks),
        "--profile",
        &profile,
        "--cortex",
        &cortex,
        "--axon",
        &axon,
        "--generator",
        DOUBLING,
        "--out",
        &path_text(&out),
    ];
    let ran = forge(&args);
    assert_eq!(ran.code, Some(0), "{}", ran.stderr);
    assert!(
        ran.stdout.len() < axon_canonical::MAX_BYTES,
        "{} bytes",
        ran.stdout.len()
    );
    assert!(
        140 * document.len() > axon_canonical::MAX_BYTES,
        "the documents alone exceed the cap"
    );
    let run: Value = axon_canonical::parse_value(ran.stdout.trim_end()).unwrap();
    let rows = run["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 140);
    let digest = format!("sha256:{:x}", Sha256::digest(document.as_bytes()));
    for row in rows {
        let reference = &row["claim"]["report"];
        let path = reference["path"].as_str().unwrap();
        assert_eq!(
            path,
            format!(
                "{}/{}.cortex-repair.json",
                row["arm"].as_str().unwrap(),
                row["task"].as_str().unwrap()
            )
        );
        // The document as printed is where the row says, with its digest.
        assert_eq!(std::fs::read_to_string(out.join(path)).unwrap(), document);
        assert_eq!(reference["digest"], digest.as_str(), "{row}");
        assert_eq!(row["proposals_used"], 1, "{row}");
        assert_eq!(row["claim"]["exit_code"], 20, "{row}");
    }

    // `perf report` reads the record it printed.
    let run_path = text_file(dir.path(), "run.json", ran.stdout.trim_end());
    let comparison_path = file(dir.path(), "comparison.json", &comparison());
    let printed = ok(&[
        "perf",
        "report",
        &run_path,
        &comparison_path,
        "--experiment-ref",
        &format!("exp.fixture-repair@cl22:{HEX}"),
        "--evidence-ref",
        &cl22(),
    ]);
    assert_eq!(printed["arms"][0]["tasks_total"], 70);
    assert_eq!(printed["recommendation"], "HOLD");
}

// ------------------------------------- durable rows, resume, the salvage arm

/// Copies of the fixture task `double` under `<dir>/tasks`, one per name.
fn double_tasks(dir: &Path, names: &[&str]) -> PathBuf {
    let tasks = dir.join("tasks");
    for name in names {
        let task = tasks.join(name);
        std::fs::create_dir_all(&task).unwrap();
        for file in ["task.ax", "task.json"] {
            std::fs::copy(fixture_tasks().join("double").join(file), task.join(file)).unwrap();
        }
    }
    tasks
}

/// An executable `/bin/sh` script `name` in `dir`, by its path.
fn script(dir: &Path, name: &str, body: &str) -> String {
    use std::os::unix::fs::PermissionsExt;
    let path = text_file(dir, name, &format!("#!/bin/sh\n{body}\n"));
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

/// Kills (`SIGKILL`) the processes `pids` names and every process whose
/// working directory is under `dir`, until none is left: what a killed
/// `bench run` left running.
fn kill_left_behind(dir: &Path, pids: &[u32]) {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let alive = |pid: &u32| std::fs::read_link(format!("/proc/{pid}/cwd"));
        let mut live: Vec<u32> = pids.iter().copied().filter(|p| alive(p).is_ok()).collect();
        for entry in std::fs::read_dir("/proc").unwrap().flatten() {
            let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
                continue;
            };
            if alive(&pid).is_ok_and(|cwd| cwd.starts_with(dir)) {
                live.push(pid);
            }
        }
        if live.is_empty() {
            return;
        }
        assert!(Instant::now() < deadline, "still running: {live:?}");
        let list: Vec<String> = live.iter().map(u32::to_string).collect();
        Command::new("sh")
            .args(["-c", &format!("kill -9 {} 2>/dev/null", list.join(" "))])
            .status()
            .unwrap();
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// The (task, arm) of every row of a run record, in its order.
fn pairs(run: &Value) -> Vec<(String, String)> {
    run["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let text = |key: &str| r[key].as_str().unwrap().to_string();
            (text("task"), text("arm"))
        })
        .collect()
}

fn pair(task: &str, arm: &str) -> (String, String) {
    (task.to_string(), arm.to_string())
}

/// A `bench run` killed with `SIGKILL` while its generator hangs keeps every
/// row it finished: `bench assemble` builds the record of those and names the
/// pairs it lacks, `perf report` refuses that record, a resume under another
/// generator is refused, and a resume under the same one completes the run.
#[test]
fn a_killed_bench_run_is_assembled_then_resumed() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let tasks = double_tasks(&root, &["a", "b", "c"]);
    let out = root.join("out");
    let (gate, pids) = (root.join("gate"), root.join("pids"));
    std::fs::write(&gate, "").unwrap();
    // The generator answers `n * 2`; while the gate is there and two rows are
    // kept, it hangs instead: the run hangs on task `b`.
    let generator = script(
        &root,
        "generator",
        &r#"cat > /dev/null
if [ -e '@GATE@' ] && [ "$(wc -l < '@ROWS@')" -ge 3 ]; then
  echo $$ > '@PIDS@.part' && mv '@PIDS@.part' '@PIDS@'
  exec sleep 600
fi
printf '\n    n * 2\n'"#
            .replace("@GATE@", &path_text(&gate))
            .replace("@ROWS@", &path_text(&out.join(ROWS_FILE)))
            .replace("@PIDS@", &path_text(&pids)),
    );
    let profile = file(&root, "profile.json", &profile_value());
    let run_args = |generator: &str, resume: bool| -> Vec<String> {
        let mut args: Vec<String> = [
            "bench",
            "run",
            "--tasks",
            &path_text(&tasks),
            "--profile",
            &profile,
            "--cortex",
            &path_text(&common::cortex_bin()),
            "--axon",
            &path_text(&common::axon_bin()),
            "--generator",
            generator,
            "--out",
            &path_text(&out),
            "--run-deadline-ms",
            "900000",
            "--check-deadline-ms",
            "300000",
        ]
        .map(str::to_string)
        .to_vec();
        if resume {
            args.push("--resume".to_string());
        }
        args
    };
    let spec = format!("cmd:{generator}");
    fn words(args: &[String]) -> Vec<&str> {
        args.iter().map(String::as_str).collect()
    }

    let stderr = root.join("stderr");
    let mut child = Command::new(env!("CARGO_BIN_EXE_forge-intel"))
        .args(run_args(&spec, false))
        .stdout(Stdio::null())
        .stderr(std::fs::File::create(&stderr).unwrap())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(600);
    while !pids.exists() {
        if let Some(status) = child.try_wait().unwrap() {
            panic!(
                "bench run ended first ({status}): {}",
                std::fs::read_to_string(&stderr).unwrap()
            );
        }
        assert!(Instant::now() < deadline, "the generator never hung");
        std::thread::sleep(Duration::from_millis(50));
    }
    child.kill().unwrap();
    child.wait().unwrap();
    let hung: u32 = std::fs::read_to_string(&pids)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    kill_left_behind(&out, &[hung]);

    // The two finished rows, and the four pairs without one.
    let partial = ok(&["bench", "assemble", "--out", &path_text(&out)]);
    assert_eq!(
        pairs(&partial),
        [pair("a", ARM_BASELINE), pair("a", ARM_FIXED_STRATEGY)]
    );
    assert_eq!(
        partial["missing"],
        json!([
            {"task": "b", "arm": ARM_BASELINE},
            {"task": "b", "arm": ARM_FIXED_STRATEGY},
            {"task": "c", "arm": ARM_BASELINE},
            {"task": "c", "arm": ARM_FIXED_STRATEGY},
        ])
    );
    assert_eq!(
        partial["limitations"],
        json!(["incomplete: 4 of 6 rows missing"])
    );
    assert_eq!(partial["tasks"], json!(["a", "b", "c"]));

    // A partial run is no run to report on.
    let run_path = file(&root, "partial.json", &partial);
    let comparison_path = file(&root, "comparison.json", &comparison());
    let experiment = format!("exp.fixture-repair@cl22:{HEX}");
    let evidence = cl22();
    let record = refused(
        &[
            "perf",
            "report",
            &run_path,
            &comparison_path,
            "--experiment-ref",
            &experiment,
            "--evidence-ref",
            &evidence,
        ],
        "schema",
    );
    assert_eq!(record["path"], "$.missing");

    // Another generator is another run.
    let kept = std::fs::read(out.join(ROWS_FILE)).unwrap();
    let record = refused(&words(&run_args(DOUBLING, true)), "refused");
    assert_eq!(record["field"], "generator", "{record}");
    assert_eq!(std::fs::read(out.join(ROWS_FILE)).unwrap(), kept);

    // The same generator, no longer hanging, finishes the four pairs.
    std::fs::remove_file(&gate).unwrap();
    let resumed = ok(&words(&run_args(&spec, true)));
    assert_eq!(
        pairs(&resumed),
        ["a", "b", "c"]
            .into_iter()
            .flat_map(|t| [pair(t, ARM_BASELINE), pair(t, ARM_FIXED_STRATEGY)])
            .collect::<Vec<_>>()
    );
    assert_eq!(resumed["rows"][0], partial["rows"][0]);
    assert_eq!(resumed["rows"][1], partial["rows"][1]);
    assert!(resumed.get("missing").is_none(), "{resumed}");
    assert!(resumed.get("limitations").is_none(), "{resumed}");
    for row in resumed["rows"].as_array().unwrap() {
        assert_eq!(row["verification_status"], "PASS", "{row}");
    }
    assert_eq!(
        ok(&["bench", "assemble", "--out", &path_text(&out)]),
        resumed
    );
}

/// The salvage arm runs the supplied profile again, and only its `cortex`
/// children see [`SALVAGE_ENV`]: a generator that writes the variable as it
/// sees it into its proposal leaves `1` in the salvage arm's repaired file and
/// `unset` everywhere else, though `forge-intel` itself has it set. One record
/// gives the salvage report: the comparison names `salvage` as the candidate.
#[test]
fn only_the_salvage_arm_sees_the_salvage_variable() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let tasks = double_tasks(root, &["double"]);
    let generator = script(
        root,
        "generator",
        r#"cat > /dev/null
printf '\n    // salvage=%s\n    n * 2\n' "${AXON_CORTEX_AI_SALVAGE-unset}""#,
    );
    let direct = script(
        root,
        "direct",
        r#"cat > /dev/null
printf '// salvage=%s\nfn double(n: i64) -> i64 {\n    n * 2\n}\n' "${AXON_CORTEX_AI_SALVAGE-unset}""#,
    );
    let profile = file(root, "profile.json", &profile_value());
    let out = root.join("out");
    let ran = Command::new(env!("CARGO_BIN_EXE_forge-intel"))
        .args([
            "bench",
            "run",
            "--tasks",
            &path_text(&tasks),
            "--profile",
            &profile,
            "--cortex",
            &path_text(&common::cortex_bin()),
            "--axon",
            &path_text(&common::axon_bin()),
            "--generator",
            &format!("cmd:{generator}"),
            "--direct-generator",
            &format!("cmd:{direct}"),
            "--out",
            &path_text(&out),
            "--run-deadline-ms",
            "900000",
            "--check-deadline-ms",
            "300000",
            "--salvage-arm",
        ])
        .env(SALVAGE_ENV, "parent")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&ran.stderr);
    assert_eq!(ran.status.code(), Some(0), "{stderr}");
    let run: Value =
        axon_canonical::parse_value(String::from_utf8(ran.stdout).unwrap().trim_end()).unwrap();
    let arms: Vec<&str> = run["arms"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["arm"].as_str().unwrap())
        .collect();
    assert_eq!(arms, [ARM_BASELINE, ARM_FIXED_STRATEGY, ARM_SALVAGE]);
    assert_eq!(run["arms"][2]["profile"], run["arms"][1]["profile"]);
    assert_eq!(
        pairs(&run),
        [
            pair("double", ARM_BASELINE),
            pair("double", ARM_FIXED_STRATEGY),
            pair("double", ARM_SALVAGE),
            pair("double", ARM_DIRECT_NATIVE),
        ]
    );
    for (arm, seen) in [
        (ARM_BASELINE, "unset"),
        (ARM_FIXED_STRATEGY, "unset"),
        (ARM_SALVAGE, "1"),
        (ARM_DIRECT_NATIVE, "unset"),
    ] {
        let repaired = std::fs::read_to_string(out.join(arm).join("double/task.ax")).unwrap();
        assert!(
            repaired.contains(&format!("// salvage={seen}\n")),
            "{arm}: {repaired}"
        );
    }

    // The salvage report: the same record, `salvage` as the candidate.
    let run_path = file(root, "run.json", &run);
    let mut salvage = comparison();
    salvage["candidate_arm"] = json!(ARM_SALVAGE);
    salvage["candidate_ref"] = json!("strategy:fixed-walk#salvage");
    let comparison_path = file(root, "salvage.json", &salvage);
    let printed = ok(&[
        "perf",
        "report",
        &run_path,
        &comparison_path,
        "--experiment-ref",
        &format!("exp.fixture-repair@cl22:{HEX}"),
        "--evidence-ref",
        &cl22(),
    ]);
    let arms: Vec<&str> = printed["arms"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["arm"].as_str().unwrap())
        .collect();
    assert_eq!(
        arms,
        [ARM_BASELINE, ARM_SALVAGE, DIRECT_NATIVE, ARM_FIXED_STRATEGY]
    );
    assert_eq!(printed["recommendation"], "HOLD");
}

fn as_words(args: &[String]) -> Vec<&str> {
    args.iter().map(String::as_str).collect()
}

/// `--stop-before` a time already past starts no unit: exit 4, and on stdout
/// the record with every pair missing; a malformed time is a usage error;
/// a resume without the limit completes the run.
#[test]
fn a_bench_run_stopped_before_its_time_exits_4_and_resumes() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let tasks = double_tasks(&root, &["a"]);
    let out = root.join("out");
    let profile = file(&root, "profile.json", &profile_value());
    let args = |extra: &[&str]| -> Vec<String> {
        let mut args: Vec<String> = [
            "bench",
            "run",
            "--tasks",
            &path_text(&tasks),
            "--profile",
            &profile,
            "--cortex",
            &path_text(&common::cortex_bin()),
            "--axon",
            &path_text(&common::axon_bin()),
            "--generator",
            DOUBLING,
            "--out",
            &path_text(&out),
        ]
        .map(str::to_string)
        .to_vec();
        args.extend(extra.iter().map(|a| a.to_string()));
        args
    };

    let ran = forge(&as_words(&args(&["--stop-before", "soon"])));
    assert_eq!(ran.code, Some(2), "{}", ran.stderr);
    assert_eq!(ran.stdout, "");
    assert!(!out.exists());

    let ran = forge(&as_words(&args(&["--stop-before", "1"])));
    assert_eq!(ran.code, Some(4), "{}", ran.stderr);
    assert_eq!(ran.stderr, "");
    let record: Value = serde_json::from_str(&ran.stdout).unwrap();
    assert_eq!(record["rows"], json!([]));
    assert_eq!(
        record["missing"],
        json!([
            {"task": "a", "arm": ARM_BASELINE},
            {"task": "a", "arm": ARM_FIXED_STRATEGY},
        ])
    );
    assert_eq!(
        record["limitations"],
        json!(["incomplete: 2 of 2 rows missing"])
    );
    // Only the header is kept, and `bench assemble` gives the same record.
    let kept = std::fs::read_to_string(out.join(ROWS_FILE)).unwrap();
    assert_eq!(kept.lines().count(), 1);
    assert_eq!(
        ok(&["bench", "assemble", "--out", &path_text(&out)]),
        record
    );

    let printed = ok(&as_words(&args(&["--resume"])));
    assert_eq!(
        pairs(&printed),
        [pair("a", ARM_BASELINE), pair("a", ARM_FIXED_STRATEGY)]
    );
    assert!(printed.get("missing").is_none());
    assert!(printed.get("limitations").is_none());
}
