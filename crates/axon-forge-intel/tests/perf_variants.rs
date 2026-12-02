//! FI-9: variant enumeration without a model.
//!
//! The expected lists are stated by this file: implementation ids through a
//! sorted set, rewrite names by hand for the fixed sources and through
//! `pathway::sites` (tested by FI-8) for the seeded ones.

mod common;

use std::collections::BTreeSet;

use axon_forge_intel::contracts::{
    Backend, Contract, Effect, Fallback, ForgePrimitiveManifest, Rewrite, DIRECT_NATIVE,
};
use axon_forge_intel::error::ForgeError;
use axon_forge_intel::pathway::{
    compile, sites, CompiledPathway, InputPort, NodeDeterminism, PathwaySource, PortRef,
    SourceEdge, SourceNode,
};
use axon_forge_intel::perf::variants::{variants, CandidateRef, Incumbent};
use serde_json::{json, Value};

use common::{SplitMix64, SEEDS};

const INT: &str = "pathway.type.int@1";
const REGISTRY: &str = "cl22:ffeeddccbbaa99887766554433221100ffeeddccbbaa99887766554433221100";
const WORKLOAD: &str = "workload.fixture-tasks@1";
const CAPABILITY: &str = "math.rational_equivalence@3";
/// A capability only this file knows: one integer in, one out, with an effect.
const EMIT: &str = "test.emit@1";

// ------------------------------------------------------------------ manifest

fn digest(n: u64) -> String {
    format!("sha256:{n:064x}")
}

/// A manifest whose implementations are `(id, backend, digest number)`; the
/// first one listed is the reference implementation.
fn manifest(implementations: &[(&str, Backend, u64)]) -> ForgePrimitiveManifest {
    let entries: Vec<Value> = implementations
        .iter()
        .map(|(id, backend, n)| {
            json!({
                "implementation_id": id,
                "backend": backend.as_str(),
                "artifact_digest": digest(*n),
                "numeric_profile": "exact_rational",
                "learned": false
            })
        })
        .collect();
    let value = json!({
        "schema": "forge.intel.primitive/1",
        "id": "math.rational_equivalence",
        "revision": "3",
        "kind": "deterministic_function",
        "contract": {
            "input_schema_ref": "test:in",
            "output_schema_ref": "test:out",
            "semantics_ref": "test:semantics"
        },
        "implementations": entries,
        "reference_implementation_id": implementations[0].0,
        "applicability_guard_ref": "test:guard",
        "determinism": "exact",
        "side_effects": "none",
        "fallback": {"mode": "refuse"},
        "provenance_ref": "test:prov"
    });
    let m = ForgePrimitiveManifest::from_value(&value).unwrap_or_else(|e| panic!("{e:?}\n{value}"));
    m.check().unwrap_or_else(|e| panic!("{e:?}\n{value}"));
    m
}

fn four() -> ForgePrimitiveManifest {
    manifest(&[
        ("ref", Backend::NativeCpu, 1),
        ("wasm-a", Backend::Wasm, 2),
        ("kernel", Backend::DeviceKernel, 3),
        ("core", Backend::WeightSpaceCore, 4),
    ])
}

fn implementation(id: &str, n: u64) -> CandidateRef {
    CandidateRef::Implementation {
        capability_ref: CAPABILITY.to_string(),
        implementation_id: id.to_string(),
        artifact_digest: digest(n),
    }
}

// ------------------------------------------------------------------- pathway

fn node(id: &str, capability_ref: &str, inputs: Vec<InputPort>) -> SourceNode {
    SourceNode {
        node_id: id.to_string(),
        capability_ref: capability_ref.to_string(),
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

fn op(id: &str, short: &str, inputs: Vec<InputPort>) -> SourceNode {
    node(id, &format!("pathway.op.{short}@1"), inputs)
}

fn open() -> InputPort {
    InputPort::open(INT)
}

fn pin(n: i64) -> InputPort {
    InputPort::pinned(INT, n)
}

fn wire(from: &str, to: (&str, usize)) -> SourceEdge {
    SourceEdge {
        from: PortRef::new(from, 0),
        to: PortRef::new(to.0, to.1),
        type_ref: INT.to_string(),
        condition_ref: None,
    }
}

/// A source whose entry is the first node and whose result is `output`.
fn source(nodes: Vec<SourceNode>, edges: Vec<SourceEdge>, output: &str) -> PathwaySource {
    PathwaySource {
        id: "pathway.test".to_string(),
        revision: "1".to_string(),
        entry: nodes[0].node_id.clone(),
        nodes,
        edges,
        outputs: vec![PortRef::new(output, 0)],
        fallback: Fallback::Refuse,
        verification_obligation_refs: vec!["obligation.result-matches-reference".to_string()],
        applied_rewrites: Vec::new(),
        provenance_ref: "test:pathway".to_string(),
    }
}

fn compiled(s: &PathwaySource) -> CompiledPathway {
    compile(s, REGISTRY).unwrap_or_else(|e| panic!("compile refused {e:?}\n{}", s.to_value()))
}

/// `out = (n0 + 1) * (n0 + 1)` written with a repeated call, plus a node
/// nothing depends on. No input is fully pinned.
fn repeated() -> PathwaySource {
    source(
        vec![
            op("n0", "neg", vec![open()]),
            op("a", "add", vec![open(), pin(1)]),
            op("b", "add", vec![open(), pin(1)]),
            op("out", "mul", vec![open(), open()]),
            op("unused", "neg", vec![open()]),
        ],
        vec![
            wire("n0", ("a", 0)),
            wire("n0", ("b", 0)),
            wire("a", ("out", 0)),
            wire("b", ("out", 1)),
            wire("a", ("unused", 0)),
        ],
        "out",
    )
}

/// `out = -x + (2 + 3)`: one node has every input pinned.
fn pinned() -> PathwaySource {
    source(
        vec![
            op("n0", "neg", vec![open()]),
            op("k", "add", vec![pin(2), pin(3)]),
            op("out", "add", vec![open(), open()]),
        ],
        vec![wire("n0", ("out", 0)), wire("k", ("out", 1))],
        "out",
    )
}

/// One node with an effect and a seeded draw: no rewrite may touch it.
fn untouchable() -> PathwaySource {
    let mut only = node("n0", EMIT, vec![open()]);
    only.effect = Effect::Effectful;
    only.determinism = NodeDeterminism::Stochastic;
    source(vec![only], Vec::new(), "n0")
}

fn proposal(pathway: &CompiledPathway, rewrite: Rewrite) -> CandidateRef {
    CandidateRef::RewriteProposal {
        source_ref: pathway.source_ref().unwrap(),
        rewrite,
    }
}

fn listed(
    contract: &ForgePrimitiveManifest,
    incumbent: Incumbent<'_>,
    workload: &str,
) -> Vec<CandidateRef> {
    variants(contract, incumbent, workload).unwrap_or_else(|e| panic!("refused {e:?}"))
}

#[track_caller]
fn refused(result: Result<Vec<CandidateRef>, ForgeError>, field_is: &str, reason_has: &str) {
    match result {
        Err(ForgeError::Refused {
            operation,
            field,
            reason,
        }) => {
            assert_eq!(operation, "perf.variants", "{field}: {reason}");
            assert_eq!(field, field_is, "{reason}");
            assert!(
                reason.contains(reason_has),
                "reason {reason:?} lacks {reason_has:?}"
            );
        }
        other => panic!("expected a refusal by perf.variants, got {other:?}"),
    }
}

// --------------------------------------------------------------------- tests

#[test]
fn the_other_implementations_of_the_manifest_are_listed_and_the_incumbent_is_not() {
    let m = four();
    // Ascending by implementation id, whatever the manifest's own order.
    let all = [
        implementation("core", 4),
        implementation("kernel", 3),
        implementation("ref", 1),
        implementation("wasm-a", 2),
    ];
    for (skip, id) in ["core", "kernel", "ref", "wasm-a"].into_iter().enumerate() {
        let mut expected = all.to_vec();
        expected.remove(skip);
        assert_eq!(
            listed(&m, Incumbent::Implementation(id), WORKLOAD),
            expected,
            "incumbent {id}"
        );
    }
    // The reference implementation is a candidate like any other when it is
    // not the incumbent, and is left out when it is.
    assert_eq!(m.reference_implementation_id, "ref");
}

#[test]
fn an_incumbent_with_no_alternative_yields_an_empty_list_and_no_error() {
    let m = manifest(&[("ref", Backend::NativeCpu, 1)]);
    assert_eq!(
        variants(&m, Incumbent::Implementation("ref"), WORKLOAD),
        Ok(Vec::new())
    );
    // A pathway no rewrite applies to adds nothing of its own.
    let fixed = compiled(&untouchable());
    assert_eq!(sites(&fixed), Vec::new());
    assert_eq!(
        listed(&m, Incumbent::Pathway(&fixed), WORKLOAD),
        vec![implementation("ref", 1)]
    );
}

#[test]
fn a_compiled_pathway_gets_one_proposal_per_applicable_rewrite() {
    let m = four();
    let implementations = [
        implementation("core", 4),
        implementation("kernel", 3),
        implementation("ref", 1),
        implementation("wasm-a", 2),
    ];

    // Two identical calls (cse), a node nothing reads (dead node), a
    // producer with one consumer (fusion), two compatible calls (batching)
    // and pure deterministic nodes (memoization). No node is fully pinned.
    let pathway = compiled(&repeated());
    let mut expected = implementations.to_vec();
    expected.extend(
        [
            Rewrite::Cse,
            Rewrite::DeadNodeElimination,
            Rewrite::Fusion,
            Rewrite::Batching,
            Rewrite::Memoization,
        ]
        .map(|rewrite| proposal(&pathway, rewrite)),
    );
    let found = listed(&m, Incumbent::Pathway(&pathway), WORKLOAD);
    assert_eq!(found, expected);
    // Several sites of one rewrite are one proposal.
    let memoization_sites = sites(&pathway)
        .iter()
        .filter(|site| site.rewrite() == Rewrite::Memoization)
        .count();
    assert!(memoization_sites >= 2, "{memoization_sites}");

    // A fully pinned node adds constant folding, first in schema order.
    let folding = compiled(&pinned());
    let found = listed(&m, Incumbent::Pathway(&folding), WORKLOAD);
    assert_eq!(found[..4], implementations);
    assert_eq!(found[4], proposal(&folding, Rewrite::ConstantFolding));
    assert_eq!(
        found.last(),
        Some(&proposal(&folding, Rewrite::Memoization))
    );
    assert!(!found.contains(&proposal(&folding, Rewrite::Cse)));
    assert!(!found.contains(&proposal(&folding, Rewrite::DeadNodeElimination)));
    // The two sources have different references.
    assert_ne!(pathway.source_ref(), folding.source_ref());
}

#[test]
fn nothing_is_applied_and_no_evidence_is_cited() {
    let m = four();
    let pathway = compiled(&repeated());
    let (manifest_before, pathway_before) = (m.clone(), pathway.clone());
    let found = listed(&m, Incumbent::Pathway(&pathway), WORKLOAD);
    assert_eq!((&m, &pathway), (&manifest_before, &pathway_before));
    assert!(pathway.graph().applied_rewrites.is_none());
    assert!(pathway.source().applied_rewrites.is_empty());

    for candidate in &found {
        let value = candidate.to_value();
        let keys: Vec<&str> = value
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        match candidate {
            CandidateRef::Implementation { .. } => assert_eq!(
                keys,
                [
                    "artifact_digest",
                    "capability_ref",
                    "implementation_id",
                    "kind"
                ]
            ),
            CandidateRef::RewriteProposal { source_ref, .. } => {
                assert_eq!(keys, ["kind", "rewrite", "source_ref"]);
                // The proposal names the source as it is, not a rewritten one.
                assert_eq!(*source_ref, pathway.source_ref().unwrap());
            }
        }
        let text = value.to_string();
        assert!(!text.contains("evidence"), "{text}");
        assert_eq!(serde_json::to_value(candidate).unwrap(), value);
    }
}

#[test]
fn a_candidate_has_a_closed_json_form_and_a_one_string_form() {
    let m = four();
    let pathway = compiled(&repeated());
    let found = listed(&m, Incumbent::Pathway(&pathway), WORKLOAD);
    assert_eq!(
        found[0].to_value(),
        json!({
            "kind": "implementation",
            "capability_ref": CAPABILITY,
            "implementation_id": "core",
            "artifact_digest": digest(4)
        })
    );
    assert_eq!(
        found[0].to_string(),
        format!("{CAPABILITY}#core@{}", digest(4))
    );
    let source_ref = pathway.source_ref().unwrap();
    assert!(source_ref.starts_with("cl22:") && source_ref.len() == 69);
    assert_eq!(
        found[4].to_value(),
        json!({"kind": "rewrite_proposal", "source_ref": source_ref, "rewrite": "cse"})
    );
    assert_eq!(found[4].to_string(), format!("{source_ref}#cse"));
    // Distinct candidates have distinct strings, and none is empty.
    let strings: BTreeSet<String> = found.iter().map(|c| c.to_string()).collect();
    assert_eq!(strings.len(), found.len());
    assert!(strings.iter().all(|s| !s.is_empty()));
}

#[test]
fn the_direct_native_baseline_and_unproduced_rewrites_are_never_candidates() {
    let m = four();
    for s in [repeated(), pinned(), untouchable()] {
        let pathway = compiled(&s);
        for candidate in listed(&m, Incumbent::Pathway(&pathway), WORKLOAD) {
            match &candidate {
                // Every implementation listed is an entry of the manifest.
                CandidateRef::Implementation {
                    implementation_id,
                    artifact_digest,
                    capability_ref,
                } => {
                    assert!(m.implementations.iter().any(|i| {
                        i.implementation_id == *implementation_id
                            && i.artifact_digest == *artifact_digest
                    }));
                    assert_eq!(*capability_ref, m.capability_revision().to_string());
                    assert_ne!(implementation_id, DIRECT_NATIVE);
                }
                // FI-8 produces no partial evaluation, so it is not proposed.
                CandidateRef::RewriteProposal { rewrite, .. } => {
                    assert_ne!(*rewrite, Rewrite::PartialEvaluation)
                }
            }
            assert!(!candidate.to_string().contains(DIRECT_NATIVE));
        }
    }
}

#[test]
fn the_workload_does_not_change_the_list_and_must_be_named() {
    let m = four();
    let pathway = compiled(&repeated());
    for incumbent in [
        Incumbent::Implementation("kernel"),
        Incumbent::Pathway(&pathway),
    ] {
        assert_eq!(
            listed(&m, incumbent, WORKLOAD),
            listed(&m, incumbent, "another.workload@7")
        );
        refused(variants(&m, incumbent, ""), "workload_ref", "empty");
    }
}

#[test]
fn an_unknown_incumbent_and_an_unsound_manifest_are_refused() {
    let m = four();
    let good = listed(&m, Incumbent::Implementation("ref"), WORKLOAD);

    for unknown in [
        "",
        "REF",
        "ref ",
        "direct_native",
        "math.rational_equivalence@3",
    ] {
        refused(
            variants(&m, Incumbent::Implementation(unknown), WORKLOAD),
            "incumbent",
            "not an implementation of the manifest",
        );
    }

    let pathway = compiled(&repeated());
    let mut dangling = m.clone();
    dangling.reference_implementation_id = "gone".to_string();
    let mut repeated_id = m.clone();
    repeated_id
        .implementations
        .push(m.implementations[1].clone());
    for (bad, path) in [
        (&dangling, "$.reference_implementation_id"),
        (&repeated_id, "$.implementations[4].implementation_id"),
    ] {
        for incumbent in [
            Incumbent::Implementation("ref"),
            Incumbent::Pathway(&pathway),
        ] {
            match variants(bad, incumbent, WORKLOAD) {
                Err(ForgeError::Semantic { path: at, .. }) => assert_eq!(at, path),
                other => panic!("expected a semantic refusal at {path}, got {other:?}"),
            }
        }
    }

    // A refusal leaves nothing behind: the next valid call gives the same list.
    assert_eq!(listed(&m, Incumbent::Implementation("ref"), WORKLOAD), good);
}

const IDS: [&str; 8] = [
    "ref", "wasm-a", "wasm-b", "kernel", "core", "smt", "symbolic", "z.last",
];

#[test]
fn the_order_is_deterministic_on_seeded_manifests_and_pathways() {
    let pathways = [
        compiled(&repeated()),
        compiled(&pinned()),
        compiled(&untouchable()),
    ];
    let (mut with_pathway, mut empty, mut proposals) = (0, 0, 0);
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for round in 0..60 {
            let label = format!("seed {seed} round {round}");
            let mut ids = IDS.to_vec();
            rng.shuffle(&mut ids);
            ids.truncate(1 + rng.below(6) as usize);
            let rows: Vec<(&str, Backend, u64)> = ids
                .iter()
                .map(|id| {
                    let backend = Backend::ALL[rng.below(Backend::ALL.len() as u64) as usize];
                    (*id, backend, rng.next_u64())
                })
                .collect();
            let m = manifest(&rows);
            let pathway = &pathways[rng.below(3) as usize];
            let incumbent_id = ids[rng.below(ids.len() as u64) as usize];
            let incumbent = if rng.chance(2) {
                with_pathway += 1;
                Incumbent::Pathway(pathway)
            } else {
                Incumbent::Implementation(incumbent_id)
            };
            let found = listed(&m, incumbent, WORKLOAD);

            // The same call again, and the same manifest with its
            // implementations in another order, give the same list.
            assert_eq!(listed(&m, incumbent, WORKLOAD), found, "{label}");
            let mut reordered = m.clone();
            rng.shuffle(&mut reordered.implementations);
            assert_eq!(listed(&reordered, incumbent, WORKLOAD), found, "{label}");

            // Implementations first, ascending, each once, without the
            // incumbent; then proposals in schema order, each rewrite once.
            let mut expected_ids: BTreeSet<&str> = ids.iter().copied().collect();
            let mut expected_rewrites = Vec::new();
            match incumbent {
                Incumbent::Implementation(id) => {
                    expected_ids.remove(id);
                }
                Incumbent::Pathway(p) => {
                    let applicable: BTreeSet<&str> =
                        sites(p).iter().map(|s| s.rewrite().as_str()).collect();
                    expected_rewrites = Rewrite::ALL
                        .iter()
                        .filter(|r| applicable.contains(r.as_str()))
                        .map(|r| (p.source_ref().unwrap(), *r))
                        .collect();
                }
            }
            let (heads, tails): (Vec<_>, Vec<_>) = found
                .iter()
                .partition(|c| matches!(c, CandidateRef::Implementation { .. }));
            assert_eq!(
                found[..heads.len()].iter().collect::<Vec<_>>(),
                heads,
                "{label}: implementations come first"
            );
            let found_ids: Vec<&str> = heads
                .iter()
                .map(|c| match c {
                    CandidateRef::Implementation {
                        implementation_id, ..
                    } => implementation_id.as_str(),
                    CandidateRef::RewriteProposal { .. } => unreachable!(),
                })
                .collect();
            assert_eq!(
                found_ids,
                expected_ids.into_iter().collect::<Vec<_>>(),
                "{label}"
            );
            let found_rewrites: Vec<(String, Rewrite)> = tails
                .iter()
                .map(|c| match c {
                    CandidateRef::RewriteProposal {
                        source_ref,
                        rewrite,
                    } => (source_ref.clone(), *rewrite),
                    CandidateRef::Implementation { .. } => unreachable!(),
                })
                .collect();
            assert_eq!(found_rewrites, expected_rewrites, "{label}");

            empty += usize::from(found.is_empty());
            proposals += tails.len();
        }
    }
    // Both kinds of incumbent, the empty list and proposals were all seen.
    println!("with_pathway {with_pathway} empty {empty} proposals {proposals}");
    assert!((120..=360).contains(&with_pathway), "{with_pathway}");
    assert!(empty >= 10, "{empty}");
    assert!(proposals >= 200, "{proposals}");
}
