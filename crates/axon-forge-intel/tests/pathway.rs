//! FI-8: the pathway compiler and the six rewrites.
//!
//! The reference evaluator in this file is the oracle for "a rewrite keeps the
//! meaning". It shares no code with `pathway::ops`: the six operations are
//! written again here over 64-bit arithmetic, and one test compares the two.
//! It evaluates data-flow sources without cycles and without conditional
//! edges; loops and predicates are covered by the refusal tests only, because
//! no build of this crate runs a pathway (spec row FI-91).

mod common;

use std::collections::BTreeMap;

use axon_forge_intel::contracts::{
    validate_and_check, AppliedRewrite, Contract, ContractKind, Effect, Fallback, PathwayGraph,
    Rewrite,
};
use axon_forge_intel::error::ForgeError;
use axon_forge_intel::pathway::{
    compile, ops, rewrite, sites, CompiledPathway, InputPort, NodeDeterminism, PathwaySource,
    PortRef, RewriteRequest, RewriteSite, SourceEdge, SourceNode, SOURCE_SCHEMA_TAG,
};
use serde_json::{json, Value};

use common::{scrambled_text, SplitMix64, SEEDS};

const INT: &str = "pathway.type.int@1";
const BOOL: &str = "pathway.type.bool@1";
const EVIDENCE: &str = "cl22:00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
const REGISTRY: &str = "cl22:ffeeddccbbaa99887766554433221100ffeeddccbbaa99887766554433221100";
const MAX_BOUND: u64 = 9_007_199_254_740_991;
const OBLIGATION: &str = "obligation.result-matches-reference";

/// Capabilities only this file knows. Each takes one integer and returns one.
const EMIT: &str = "test.emit@1";
const READ: &str = "test.read@1";
const DRAW: &str = "test.draw@1";
const TALLY: &str = "test.tally@1";

// ---------------------------------------------------------------- evaluator

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum V {
    I(i32),
    B(bool),
}

impl V {
    fn int(self) -> i64 {
        match self {
            V::I(n) => i64::from(n),
            V::B(_) => panic!("an integer port received a boolean"),
        }
    }

    fn flag(self) -> bool {
        match self {
            V::B(b) => b,
            V::I(_) => panic!("a boolean port received an integer"),
        }
    }

    fn of(constant: &Value) -> V {
        match constant {
            Value::Bool(b) => V::B(*b),
            other => V::I(i32::try_from(other.as_i64().expect("an integer constant")).unwrap()),
        }
    }
}

fn low(n: i64) -> V {
    V::I(n as i32)
}

/// The reference signatures: `(short name, inputs, outputs)`.
const REFERENCE: [(&str, &[&str], &[&str]); 6] = [
    ("neg", &[INT], &[INT]),
    ("add", &[INT, INT], &[INT]),
    ("mul", &[INT, INT], &[INT]),
    ("lt", &[INT, INT], &[BOOL]),
    ("select", &[BOOL, INT, INT], &[INT]),
    ("minmax", &[INT, INT], &[INT, INT]),
];

fn cap(short: &str) -> String {
    format!("pathway.op.{short}@1")
}

fn signature(short: &str) -> (&'static [&'static str], &'static [&'static str]) {
    let row = REFERENCE
        .iter()
        .find(|r| r.0 == short)
        .unwrap_or_else(|| panic!("no reference operation {short}"));
    (row.1, row.2)
}

fn reference(short: &str, v: &[V]) -> Vec<V> {
    match short {
        "neg" => vec![low(-v[0].int())],
        "add" => vec![low(v[0].int() + v[1].int())],
        "mul" => vec![low(v[0].int() * v[1].int())],
        "lt" => vec![V::B(v[0].int() < v[1].int())],
        "select" => vec![if v[0].flag() { v[1] } else { v[2] }],
        "minmax" => {
            if v[0].int() < v[1].int() {
                vec![v[0], v[1]]
            } else {
                vec![v[1], v[0]]
            }
        }
        other => panic!("no reference operation {other}"),
    }
}

/// What a capability computes: a reference operation, or what the test said a
/// replacement capability computes when it requested a fusion or a batch.
#[derive(Debug, Clone)]
enum Sem {
    Op(&'static str),
    /// `wiring[p]` is the producer output that consumer port `p` read, or
    /// `None` for a consumer port that stays an input of the fused node.
    Fused {
        producer: Box<Sem>,
        consumer: Box<Sem>,
        wiring: Vec<Option<usize>>,
    },
    Batched {
        call: Box<Sem>,
        calls: usize,
    },
}

impl Sem {
    fn arity(&self) -> usize {
        match self {
            Sem::Op(short) => signature(short).0.len(),
            Sem::Fused {
                producer, wiring, ..
            } => producer.arity() + wiring.iter().filter(|w| w.is_none()).count(),
            Sem::Batched { call, calls } => call.arity() * calls,
        }
    }

    fn run(&self, inputs: &[V]) -> Vec<V> {
        assert_eq!(inputs.len(), self.arity(), "arity of {self:?}");
        match self {
            Sem::Op(short) => reference(short, inputs),
            Sem::Fused {
                producer,
                consumer,
                wiring,
            } => {
                let (head, mut rest) = inputs.split_at(producer.arity());
                let produced = producer.run(head);
                let mut consumed = Vec::new();
                for wire in wiring {
                    match wire {
                        Some(k) => consumed.push(produced[*k]),
                        None => {
                            consumed.push(rest[0]);
                            rest = &rest[1..];
                        }
                    }
                }
                consumer.run(&consumed)
            }
            Sem::Batched { call, calls } => {
                assert_eq!(inputs.len(), call.arity() * calls);
                inputs
                    .chunks(call.arity())
                    .flat_map(|chunk| call.run(chunk))
                    .collect()
            }
        }
    }
}

type Table = BTreeMap<String, Sem>;

fn sem_of(capability_ref: &str, table: &Table) -> Sem {
    if let Some(row) = REFERENCE.iter().find(|r| cap(r.0) == capability_ref) {
        return Sem::Op(row.0);
    }
    table
        .get(capability_ref)
        .unwrap_or_else(|| panic!("the test never defined {capability_ref}"))
        .clone()
}

fn mix(node_id: &str, x: i64) -> V {
    let h = node_id
        .bytes()
        .fold(17u32, |h, b| h.wrapping_mul(31).wrapping_add(u32::from(b)));
    V::I((h ^ x as u32).wrapping_mul(2_654_435_761) as i32)
}

/// What one evaluation observed.
#[derive(Debug, PartialEq, Eq)]
struct Run {
    /// The declared outputs, in order.
    outputs: Vec<V>,
    /// One entry per node that is not `pure`: its capability and the values it
    /// received, sorted.
    effects: Vec<(String, Vec<V>)>,
}

/// Evaluates every node exactly once, in dependency order.
fn evaluate(s: &PathwaySource, table: &Table, inputs: &[V]) -> Run {
    assert!(
        s.edges.iter().all(|e| e.condition_ref.is_none()),
        "the reference evaluator has no predicates"
    );
    let mut values: BTreeMap<&str, Vec<V>> = BTreeMap::new();
    let mut effects = Vec::new();
    let mut free = inputs.iter();
    while values.len() < s.nodes.len() {
        let before = values.len();
        for node in &s.nodes {
            if values.contains_key(node.node_id.as_str()) {
                continue;
            }
            let feeds: Vec<Option<&SourceEdge>> = (0..node.inputs.len())
                .map(|p| {
                    s.edges
                        .iter()
                        .find(|e| e.to.node == node.node_id && e.to.port == p)
                })
                .collect();
            if feeds
                .iter()
                .flatten()
                .any(|e| !values.contains_key(e.from.node.as_str()))
            {
                continue;
            }
            let mut received = Vec::new();
            for (port, feed) in node.inputs.iter().zip(&feeds) {
                received.push(match (&port.constant, feed) {
                    (Some(c), None) => V::of(c),
                    (None, Some(e)) => values[e.from.node.as_str()][e.from.port],
                    (None, None) => {
                        assert_eq!(node.node_id, s.entry, "a free port off the entry node");
                        *free.next().expect("one value per pathway input")
                    }
                    (Some(_), Some(_)) => panic!("a pinned port with an edge"),
                });
            }
            if node.effect != Effect::Pure {
                effects.push((node.capability_ref.clone(), received.clone()));
            }
            let produced = match node.capability_ref.as_str() {
                EMIT => vec![received[0]],
                READ => vec![low(received[0].int() + 7)],
                DRAW | TALLY => vec![mix(&node.node_id, received[0].int())],
                other => sem_of(other, table).run(&received),
            };
            assert_eq!(produced.len(), node.outputs.len(), "{}", node.node_id);
            values.insert(node.node_id.as_str(), produced);
        }
        assert!(
            values.len() > before,
            "the reference evaluator has no loops"
        );
    }
    assert!(free.next().is_none(), "more values than pathway inputs");
    effects.sort();
    Run {
        outputs: s
            .outputs
            .iter()
            .map(|o| values[o.node.as_str()][o.port])
            .collect(),
        effects,
    }
}

/// Three input vectors for a source, by its input types.
fn input_vectors(s: &PathwaySource) -> Vec<Vec<V>> {
    const INTS: [[i32; 3]; 3] = [[-3, 2, 7], [0, -1, i32::MAX], [5, 5, i32::MIN]];
    const BOOLS: [[bool; 3]; 3] = [
        [true, false, true],
        [false, false, true],
        [true, true, false],
    ];
    let types = s.input_types();
    assert!(types.len() <= 3, "at most three pathway inputs in a test");
    (0..3)
        .map(|v| {
            types
                .iter()
                .enumerate()
                .map(|(i, ty)| match ty.as_str() {
                    INT => V::I(INTS[v][i]),
                    BOOL => V::B(BOOLS[v][i]),
                    other => panic!("no test value of type {other}"),
                })
                .collect()
        })
        .collect()
}

// ----------------------------------------------------------------- builders

fn open(ty: &str) -> InputPort {
    InputPort::open(ty)
}

fn pin(n: i64) -> InputPort {
    InputPort::pinned(INT, n)
}

fn node(id: &str, capability_ref: &str, inputs: Vec<InputPort>, outputs: &[&str]) -> SourceNode {
    SourceNode {
        node_id: id.to_string(),
        capability_ref: capability_ref.to_string(),
        inputs,
        outputs: outputs.iter().map(|t| t.to_string()).collect(),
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

/// A node of a reference operation. Its ports have the operation's types.
fn op(id: &str, short: &str, inputs: Vec<InputPort>) -> SourceNode {
    node(id, &cap(short), inputs, signature(short).1)
}

/// An integer edge `from.port -> to.port`.
fn wire(from: (&str, usize), to: (&str, usize)) -> SourceEdge {
    typed(from, to, INT)
}

fn typed(from: (&str, usize), to: (&str, usize), ty: &str) -> SourceEdge {
    SourceEdge {
        from: PortRef::new(from.0, from.1),
        to: PortRef::new(to.0, to.1),
        type_ref: ty.to_string(),
        condition_ref: None,
    }
}

/// A source whose entry is the first node.
fn source(
    nodes: Vec<SourceNode>,
    edges: Vec<SourceEdge>,
    outputs: &[(&str, usize)],
) -> PathwaySource {
    PathwaySource {
        id: "pathway.test".to_string(),
        revision: "1".to_string(),
        entry: nodes[0].node_id.clone(),
        nodes,
        edges,
        outputs: outputs.iter().map(|(n, p)| PortRef::new(*n, *p)).collect(),
        fallback: Fallback::Refuse,
        verification_obligation_refs: vec![OBLIGATION.to_string()],
        applied_rewrites: Vec::new(),
        provenance_ref: "test:pathway".to_string(),
    }
}

fn compiled(s: &PathwaySource) -> CompiledPathway {
    compile(s, REGISTRY).unwrap_or_else(|e| panic!("compile refused {e:?}\n{}", s.to_value()))
}

fn node_mut<'a>(s: &'a mut PathwaySource, id: &str) -> &'a mut SourceNode {
    s.nodes
        .iter_mut()
        .find(|n| n.node_id == id)
        .unwrap_or_else(|| panic!("no node {id}"))
}

/// Asserts a refusal by this operation whose field and reason contain the
/// given fragments.
#[track_caller]
fn refused<T: std::fmt::Debug>(
    result: Result<T, ForgeError>,
    operation: &str,
    field_has: &str,
    reason_has: &str,
) {
    match result {
        Err(ForgeError::Refused {
            operation: op,
            field,
            reason,
        }) => {
            assert_eq!(op, operation, "{field}: {reason}");
            assert!(
                field.contains(field_has),
                "field {field:?} lacks {field_has:?}: {reason}"
            );
            assert!(
                reason.contains(reason_has),
                "reason {reason:?} lacks {reason_has:?}"
            );
        }
        other => panic!("expected a refusal by {operation}, got {other:?}"),
    }
}

#[track_caller]
fn compile_refused(s: &PathwaySource, field_has: &str, reason_has: &str) {
    refused(
        compile(s, REGISTRY),
        "pathway.compile",
        field_has,
        reason_has,
    );
}

#[track_caller]
fn rewrite_refused(s: &PathwaySource, request: &RewriteRequest, field_has: &str, reason_has: &str) {
    let before = compiled(s);
    let kept = before.clone();
    refused(
        rewrite(&before, request, EVIDENCE),
        "pathway.rewrite",
        field_has,
        reason_has,
    );
    assert_eq!(before, kept, "a refusal leaves its input as it was");
}

fn fold(node: &str) -> RewriteRequest {
    RewriteRequest::ConstantFolding {
        node: node.to_string(),
    }
}

fn cse(keep: &str, merge: &str) -> RewriteRequest {
    RewriteRequest::Cse {
        keep: keep.to_string(),
        merge: merge.to_string(),
    }
}

fn drop_dead(node: &str) -> RewriteRequest {
    RewriteRequest::DeadNodeElimination {
        node: node.to_string(),
    }
}

fn memo(node: &str) -> RewriteRequest {
    RewriteRequest::Memoization {
        node: node.to_string(),
    }
}

fn fuse(producer: &str, consumer: &str, replacement: &str) -> RewriteRequest {
    RewriteRequest::Fusion {
        producer: producer.to_string(),
        consumer: consumer.to_string(),
        replacement_capability_ref: replacement.to_string(),
    }
}

fn batch(nodes: &[&str], replacement: &str) -> RewriteRequest {
    RewriteRequest::Batching {
        nodes: nodes.iter().map(|n| n.to_string()).collect(),
        replacement_capability_ref: replacement.to_string(),
    }
}

/// The request for a site. For fusion and batching the test names a fresh
/// replacement capability and records in `table` what it computes, read off
/// the source independently of the compiler.
fn request_for(s: &PathwaySource, site: &RewriteSite, table: &mut Table) -> RewriteRequest {
    let replacement = format!("test.replacement.r{}@1", table.len());
    match site {
        RewriteSite::Fusion { producer, consumer } => {
            let (p, c) = (s.node(producer).unwrap(), s.node(consumer).unwrap());
            let wiring = (0..c.inputs.len())
                .map(|port| {
                    s.edges
                        .iter()
                        .find(|e| e.to.node == *consumer && e.to.port == port)
                        .filter(|e| e.from.node == *producer)
                        .map(|e| e.from.port)
                })
                .collect();
            let sem = Sem::Fused {
                producer: Box::new(sem_of(&p.capability_ref, table)),
                consumer: Box::new(sem_of(&c.capability_ref, table)),
                wiring,
            };
            table.insert(replacement.clone(), sem);
        }
        RewriteSite::Batching { nodes } => {
            let first = s.node(&nodes[0]).unwrap();
            let sem = Sem::Batched {
                call: Box::new(sem_of(&first.capability_ref, table)),
                calls: nodes.len(),
            };
            table.insert(replacement.clone(), sem);
        }
        _ => {}
    }
    site.request(&replacement)
}

/// A source before any rewrite, with what the reference evaluator observes
/// on three input vectors. A source nothing rewrote names no replacement
/// capability, so it is evaluated without a table.
struct Origin {
    source: PathwaySource,
    runs: Vec<(Vec<V>, Run)>,
}

impl Origin {
    fn of(source: &PathwaySource) -> Origin {
        let runs = input_vectors(source)
            .into_iter()
            .map(|inputs| {
                let run = evaluate(source, &Table::new(), &inputs);
                (inputs, run)
            })
            .collect();
        Origin {
            source: source.clone(),
            runs,
        }
    }
}

/// [`accept_from`] for a single rewrite of `origin` or a short chain.
fn accept(
    before: &CompiledPathway,
    request: &RewriteRequest,
    origin: &PathwaySource,
    table: &Table,
    label: &str,
) -> CompiledPathway {
    accept_from(before, request, &Origin::of(origin), table, label)
}

/// Applies a request that must be accepted and checks everything FI-8 asks of
/// an accepted rewrite against the source before any rewrite:
/// * one more `applied_rewrites` entry, with the rewrite's name and the
///   evidence reference;
/// * the same effect multiset, obligations and audit records (I027);
/// * the same outputs and the same effect observations from the reference
///   evaluator, on three input vectors.
fn accept_from(
    before: &CompiledPathway,
    request: &RewriteRequest,
    origin: &Origin,
    table: &Table,
    label: &str,
) -> CompiledPathway {
    let context = || {
        format!(
            "{label}\nrequest {}\nsource {}",
            request.to_value(),
            before.source().to_value()
        )
    };
    let after = rewrite(before, request, EVIDENCE)
        .unwrap_or_else(|e| panic!("refused {e:?}\n{}", context()));
    let (was, now) = (before.source(), after.source());
    assert_eq!(
        now.applied_rewrites.len(),
        was.applied_rewrites.len() + 1,
        "{}",
        context()
    );
    let recorded = now.applied_rewrites.last().unwrap();
    assert_eq!(recorded.rewrite, request.rewrite(), "{}", context());
    assert_eq!(recorded.equivalence_evidence_ref, EVIDENCE, "{}", context());
    assert_eq!(
        after.graph().applied_rewrites.as_deref(),
        Some(now.applied_rewrites.as_slice())
    );
    let first = &origin.source;
    assert_eq!(now.effects(), first.effects(), "effects\n{}", context());
    assert_eq!(
        now.obligations(),
        first.obligations(),
        "obligations\n{}",
        context()
    );
    assert_eq!(
        now.audit_records(),
        first.audit_records(),
        "audit records\n{}",
        context()
    );
    assert_eq!(after.registry_projection_ref(), REGISTRY);
    for (inputs, expected) in &origin.runs {
        assert_eq!(
            &evaluate(now, table, inputs),
            expected,
            "inputs {inputs:?}\nafter {}\n{}",
            now.to_value(),
            context()
        );
    }
    after
}

/// The source most positive tests start from:
/// `out = (-(x) + 1) * (-(x) + 1)`, with one unused node.
fn sample() -> PathwaySource {
    source(
        vec![
            op("n0", "neg", vec![open(INT)]),
            op("a", "add", vec![open(INT), pin(1)]),
            op("b", "add", vec![open(INT), pin(1)]),
            op("out", "mul", vec![open(INT), open(INT)]),
            op("unused", "neg", vec![open(INT)]),
        ],
        vec![
            wire(("n0", 0), ("a", 0)),
            wire(("n0", 0), ("b", 0)),
            wire(("a", 0), ("out", 0)),
            wire(("b", 0), ("out", 1)),
            wire(("a", 0), ("unused", 0)),
        ],
        &[("out", 0)],
    )
}

// ---------------------------------------------------------- the evaluator

#[test]
fn built_in_operations_agree_with_the_reference() {
    assert_eq!((ops::INT_TYPE, ops::BOOL_TYPE), (INT, BOOL));
    assert_eq!(ops::OPERATIONS.len(), REFERENCE.len());
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for (short, inputs, outputs) in REFERENCE {
            let built_in = ops::operation(&cap(short)).expect("a built-in operation");
            assert_eq!((built_in.inputs, built_in.outputs), (inputs, outputs));
            for _ in 0..200 {
                let values: Vec<V> = inputs
                    .iter()
                    .map(|ty| {
                        if *ty == BOOL {
                            return V::B(rng.chance(2));
                        }
                        // Edge values often, so wrapping is exercised.
                        V::I(match rng.below(4) {
                            0 => i32::MIN,
                            1 => i32::MAX,
                            2 => rng.below(7) as i32 - 3,
                            _ => rng.next_u64() as i32,
                        })
                    })
                    .collect();
                let wire_values: Vec<Value> = values
                    .iter()
                    .map(|v| match v {
                        V::I(n) => json!(n),
                        V::B(b) => json!(b),
                    })
                    .collect();
                let got: Vec<V> = built_in
                    .apply(&wire_values)
                    .unwrap_or_else(|| panic!("seed {seed}: {short} refused {wire_values:?}"))
                    .iter()
                    .map(V::of)
                    .collect();
                assert_eq!(
                    got,
                    reference(short, &values),
                    "seed {seed}: {short} {values:?}"
                );
            }
        }
    }
    // Not a value of the type: refused, not coerced.
    let add = ops::operation(&cap("add")).unwrap();
    assert_eq!(add.apply(&[json!(1), json!(true)]), None);
    assert_eq!(add.apply(&[json!(1)]), None);
    assert_eq!(add.apply(&[json!(1), json!(2_147_483_648_i64)]), None);
    assert!(ops::operation("pathway.op.add@2").is_none());
    assert_eq!(ops::conforms(INT, &json!(-2_147_483_648_i64)), Some(true));
    assert_eq!(ops::conforms(BOOL, &json!(0)), Some(false));
    assert_eq!(ops::conforms("other.type@1", &json!(0)), None);
}

#[test]
fn the_reference_evaluator_tells_a_wrong_rewrite_apart() {
    let s = sample();
    let inputs = [V::I(4)];
    let run = evaluate(&s, &Table::new(), &inputs);
    // (-4 + 1)^2
    assert_eq!(run.outputs, vec![V::I(9)]);
    assert!(run.effects.is_empty());

    // A constant folded to the wrong value.
    let mut wrong = s.clone();
    node_mut(&mut wrong, "b").inputs[1] = pin(2);
    assert_ne!(evaluate(&wrong, &Table::new(), &inputs), run);

    // A batch whose ports are crossed.
    let pair = source(
        vec![
            op("n0", "minmax", vec![open(INT), open(INT)]),
            op("a", "add", vec![open(INT), pin(1)]),
            op("b", "add", vec![open(INT), pin(10)]),
            op("out", "lt", vec![open(INT), open(INT)]),
        ],
        vec![
            wire(("n0", 0), ("a", 0)),
            wire(("n0", 1), ("b", 0)),
            wire(("a", 0), ("out", 0)),
            wire(("b", 0), ("out", 1)),
        ],
        &[("out", 0)],
    );
    let mut table = Table::new();
    let request = request_for(
        &pair,
        &RewriteSite::Batching {
            nodes: vec!["a".to_string(), "b".to_string()],
        },
        &mut table,
    );
    let right = accept(&compiled(&pair), &request, &pair, &table, "batch");
    let mut crossed = right.source().clone();
    for edge in &mut crossed.edges {
        if edge.to.node == "out" {
            edge.to.port = 1 - edge.to.port;
        }
    }
    compiled(&crossed);
    let inputs = [V::I(3), V::I(8)];
    assert_ne!(
        evaluate(&crossed, &table, &inputs),
        evaluate(&pair, &table, &inputs)
    );

    // An effect that receives another value is seen even when no output moves.
    let mut logged = sample();
    let unused = node_mut(&mut logged, "unused");
    unused.capability_ref = EMIT.to_string();
    unused.effect = Effect::Effectful;
    let first = evaluate(&logged, &Table::new(), &[V::I(4)]);
    assert_eq!(first.effects, vec![(EMIT.to_string(), vec![V::I(-3)])]);
    let mut moved = logged.clone();
    moved.edges.retain(|e| e.to.node != "unused");
    moved.edges.push(wire(("b", 0), ("unused", 0)));
    node_mut(&mut moved, "b").inputs[1] = pin(5);
    node_mut(&mut moved, "out").inputs[1] = pin(-3);
    moved.edges.retain(|e| e.to != PortRef::new("out", 1));
    let second = evaluate(&moved, &Table::new(), &[V::I(4)]);
    assert_eq!(second.outputs, first.outputs);
    assert_ne!(second.effects, first.effects);
}

// ------------------------------------------------------------------ compile

#[test]
fn compile_emits_the_pathway_graph_projection() {
    let mut s = sample();
    s.fallback = Fallback::Capability {
        capability_ref: "pathway.fallback@3".to_string(),
    };
    s.edges[3].condition_ref = Some("predicate.b-ready".to_string());
    node_mut(&mut s, "a").cancellation_point = true;
    node_mut(&mut s, "a").max_iterations = Some(4);
    node_mut(&mut s, "unused").determinism = NodeDeterminism::Stochastic;
    let done = compiled(&s);
    assert_eq!(done.source(), &s);
    assert_eq!(done.registry_projection_ref(), REGISTRY);

    let graph = done.graph();
    graph.check().expect("the semantic layer");
    let text = serde_json::to_string(&graph.to_value()).unwrap();
    validate_and_check(ContractKind::PathwayGraph, &text).expect("both contract layers");
    assert_eq!(PathwayGraph::parse(&text).unwrap(), *graph);

    assert_eq!(graph.id, "pathway.test");
    assert_eq!(graph.entry, "n0");
    assert_eq!(graph.fallback, s.fallback);
    assert_eq!(graph.verification_obligation_refs, vec![OBLIGATION]);
    assert_eq!(graph.applied_rewrites, None);
    assert_eq!(graph.provenance_ref, "test:pathway");
    let ids: Vec<&str> = graph.nodes.iter().map(|n| n.node_id.as_str()).collect();
    assert_eq!(ids, ["n0", "a", "b", "out", "unused"]);
    let a = &graph.nodes[1];
    assert_eq!(a.capability_ref, cap("add"));
    assert_eq!(
        (a.effect, a.max_iterations, a.cancellation_point),
        (Effect::Pure, 4, true)
    );
    assert_eq!(a.deterministic, Some(true));
    assert_eq!(graph.nodes[4].deterministic, Some(false));
    let edges: Vec<(&str, &str, &str, Option<&str>)> = graph
        .edges
        .iter()
        .map(|e| {
            (
                e.from.as_str(),
                e.to.as_str(),
                e.type_ref.as_str(),
                e.condition_ref.as_deref(),
            )
        })
        .collect();
    assert_eq!(
        edges,
        [
            ("n0", "a", INT, None),
            ("n0", "b", INT, None),
            ("a", "out", INT, None),
            ("b", "out", INT, Some("predicate.b-ready")),
            ("a", "unused", INT, None),
        ]
    );

    // Two port-level edges between the same nodes are one edge of the graph.
    let twice = source(
        vec![
            op("n0", "minmax", vec![open(INT), open(INT)]),
            op("sum", "add", vec![open(INT), open(INT)]),
        ],
        vec![wire(("n0", 0), ("sum", 0)), wire(("n0", 1), ("sum", 1))],
        &[("sum", 0)],
    );
    assert_eq!(compiled(&twice).graph().edges.len(), 1);
    assert_eq!(twice.input_types(), [INT, INT]);
    assert_eq!(twice.output_types(), [INT]);

    // The registry projection reference is carried; an empty one is refused.
    refused(
        compile(&s, ""),
        "pathway.compile",
        "registry_projection_ref",
        "empty",
    );
}

#[test]
fn the_source_document_is_closed_and_has_a_stable_reference() {
    let s = sample();
    let value = s.to_value();
    assert_eq!(value["schema"], SOURCE_SCHEMA_TAG);
    let text = serde_json::to_string(&value).unwrap();
    assert_eq!(PathwaySource::parse(&text).unwrap(), s);
    assert_eq!(serde_json::to_value(&s).unwrap(), value);

    let reference = s.source_ref().unwrap();
    assert_eq!(
        reference,
        axon_canonical::cl22(&s.canonical_bytes().unwrap())
    );
    assert_eq!(compiled(&s).source_ref().unwrap(), reference);
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        let again = PathwaySource::parse(&scrambled_text(&value, &mut rng))
            .unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
        assert_eq!(again.source_ref().unwrap(), reference, "seed {seed}");
    }
    let mut other = s.clone();
    node_mut(&mut other, "a").inputs[1] = pin(2);
    assert_ne!(other.source_ref().unwrap(), reference);

    let schema = |r: Result<PathwaySource, ForgeError>, path_has: &str| match r {
        Err(ForgeError::Schema { kind, path, .. }) => {
            assert_eq!(kind, "pathway-source");
            assert!(path.contains(path_has), "path {path:?} lacks {path_has:?}");
        }
        other => panic!("expected a schema refusal at {path_has}, got {other:?}"),
    };
    let mut extra = value.clone();
    extra["nodes"][0]["note"] = json!("x");
    schema(PathwaySource::from_value(&extra), "$.nodes[0]");
    // Entry and fallback exist: a document without either is not a source.
    for key in [
        "entry",
        "fallback",
        "verification_obligation_refs",
        "outputs",
    ] {
        let mut missing = value.clone();
        missing.as_object_mut().unwrap().remove(key);
        schema(PathwaySource::from_value(&missing), key);
    }
    let mut null_constant = value.clone();
    null_constant["nodes"][1]["inputs"][1]["constant"] = Value::Null;
    schema(PathwaySource::from_value(&null_constant), "constant");
    let mut wrong_tag = value.clone();
    wrong_tag["schema"] = json!("forge.intel.pathway/1");
    schema(PathwaySource::from_value(&wrong_tag), "schema");
    let mut bad_effect = value.clone();
    bad_effect["nodes"][0]["effect"] = json!("impure");
    schema(PathwaySource::from_value(&bad_effect), "effect");
    let mut negative_port = value;
    negative_port["edges"][0]["to"]["port"] = json!(-1);
    schema(PathwaySource::from_value(&negative_port), "port");
    assert!(matches!(
        PathwaySource::parse("{\"schema\": 1.5}"),
        Err(ForgeError::Json(_))
    ));
}

#[test]
fn compile_refuses_an_edge_whose_type_is_not_both_port_types() {
    // out.0 of `lt` is a boolean; `add` takes integers.
    let mismatch = |edge_type: &str| {
        source(
            vec![
                op("n0", "lt", vec![open(INT), open(INT)]),
                op("sum", "add", vec![open(INT), pin(1)]),
            ],
            vec![typed(("n0", 0), ("sum", 0), edge_type)],
            &[("sum", 0)],
        )
    };
    compile_refused(&mismatch(INT), "$.edges[0].type_ref", "output port n0.0");
    compile_refused(&mismatch(BOOL), "$.edges[0].type_ref", "input port sum.0");
    compile_refused(
        &mismatch("other.type@1"),
        "$.edges[0].type_ref",
        "output port",
    );
    compile_refused(&mismatch(""), "$.edges[0].type_ref", "empty");

    let mut s = sample();
    s.edges[0].from.node = "ghost".to_string();
    compile_refused(&s, "$.edges[0].from", "names no node");
    let mut s = sample();
    s.edges[0].to.node = "ghost".to_string();
    compile_refused(&s, "$.edges[0].to", "names no node");
    let mut s = sample();
    s.edges[0].from.port = 1;
    compile_refused(&s, "$.edges[0].from", "no output port 1");
    let mut s = sample();
    s.edges[0].to.port = 2;
    compile_refused(&s, "$.edges[0].to", "no input port 2");
    // One source per input port.
    let mut s = sample();
    s.edges[0].to.port = 1;
    compile_refused(&s, "$.edges[0].to", "pinned to a constant");
    let mut s = sample();
    s.edges.push(wire(("a", 0), ("out", 1)));
    compile_refused(&s, "$.edges[5].to", "already has a source");
    let mut s = sample();
    s.edges.remove(4);
    compile_refused(&s, "$.nodes[4].inputs[0]", "only the entry node");
    let mut s = sample();
    s.edges[1].condition_ref = Some(String::new());
    compile_refused(&s, "$.edges[1].condition_ref", "empty");
    let mut s = sample();
    s.outputs.push(PortRef::new("out", 1));
    compile_refused(&s, "$.outputs[1]", "names no output port");
}

#[test]
fn compile_refuses_a_node_without_a_bound_i012() {
    let mut s = sample();
    node_mut(&mut s, "b").max_iterations = None;
    compile_refused(&s, "$.nodes[2].max_iterations", "I012");
    node_mut(&mut s, "b").max_iterations = Some(0);
    compile_refused(&s, "$.nodes[2].max_iterations", "I012");
    // The largest bound a canonical document carries, and one more.
    node_mut(&mut s, "b").max_iterations = Some(MAX_BOUND + 1);
    compile_refused(&s, "$.nodes[2].max_iterations", "at most 9007199254740991");
    node_mut(&mut s, "b").max_iterations = Some(MAX_BOUND);
    assert_eq!(compiled(&s).graph().nodes[2].max_iterations, MAX_BOUND);
    // The same through the document form: the property is absent.
    let mut value = sample().to_value();
    value["nodes"][2]
        .as_object_mut()
        .unwrap()
        .remove("max_iterations");
    let parsed = PathwaySource::from_value(&value).unwrap();
    assert_eq!(parsed.nodes[2].max_iterations, None);
    compile_refused(&parsed, "$.nodes[2].max_iterations", "no iteration bound");
}

/// `n0 -> head -> body -> head`: a cycle through `head`.
fn looped(head_declares_it: bool) -> PathwaySource {
    let mut s = source(
        vec![
            op("n0", "neg", vec![open(INT)]),
            op("head", "add", vec![open(INT), open(INT)]),
            op("body", "neg", vec![open(INT)]),
        ],
        vec![
            wire(("n0", 0), ("head", 0)),
            wire(("body", 0), ("head", 1)),
            wire(("head", 0), ("body", 0)),
        ],
        &[("head", 0)],
    );
    let head = node_mut(&mut s, "head");
    head.loop_head = head_declares_it;
    head.max_iterations = Some(8);
    s
}

#[test]
fn compile_allows_a_cycle_only_through_a_declared_loop_head_i012() {
    let bounded = compiled(&looped(true));
    assert_eq!(bounded.graph().nodes[1].max_iterations, 8);
    assert_eq!(bounded.graph().edges.len(), 3);
    compile_refused(
        &looped(false),
        "$.edges",
        "passes through no loop head (I012)",
    );

    // A loop head elsewhere does not bound this cycle.
    let mut elsewhere = looped(false);
    node_mut(&mut elsewhere, "n0").loop_head = true;
    compile_refused(&elsewhere, "$.edges", "no loop head");

    // A loop head without a bound is refused as any node without one.
    let mut unbounded = looped(true);
    node_mut(&mut unbounded, "head").max_iterations = None;
    compile_refused(&unbounded, "$.nodes[1].max_iterations", "I012");

    // A node that feeds itself.
    let own = |declares: bool| {
        let mut s = source(
            vec![op("n0", "add", vec![open(INT), open(INT)])],
            vec![wire(("n0", 0), ("n0", 1))],
            &[("n0", 0)],
        );
        s.nodes[0].loop_head = declares;
        s
    };
    compiled(&own(true));
    compile_refused(&own(false), "$.edges", "\"n0\" lies on a cycle");

    // Two cycles, one of them without a head.
    let mut two = looped(true);
    two.nodes.push(op("x", "add", vec![open(INT), open(INT)]));
    two.nodes.push(op("y", "neg", vec![open(INT)]));
    two.edges.push(wire(("n0", 0), ("x", 0)));
    two.edges.push(wire(("y", 0), ("x", 1)));
    two.edges.push(wire(("x", 0), ("y", 0)));
    compile_refused(&two, "$.edges", "I012");
    node_mut(&mut two, "y").loop_head = true;
    compiled(&two);
}

#[test]
fn compile_requires_entry_fallback_and_obligations_i012_i013() {
    let mut s = sample();
    s.entry = "ghost".to_string();
    compile_refused(&s, "$.entry", "names no node");

    let mut s = sample();
    s.fallback = Fallback::Capability {
        capability_ref: "not a capability".to_string(),
    };
    compile_refused(&s, "$.fallback.capability_ref", "<id>@<revision>");

    let mut s = sample();
    s.verification_obligation_refs.clear();
    compile_refused(&s, "$.verification_obligation_refs", "I013");
    s.verification_obligation_refs = vec![String::new()];
    compile_refused(&s, "$.verification_obligation_refs", "empty");
    s.verification_obligation_refs = vec![OBLIGATION.to_string(), OBLIGATION.to_string()];
    compile_refused(&s, "$.verification_obligation_refs", "twice");

    // A node-level obligation is one of the pathway's.
    let mut s = sample();
    node_mut(&mut s, "a").obligation_refs = vec!["obligation.other".to_string()];
    compile_refused(&s, "$.nodes[1].obligation_refs", "not one of the pathway's");
    node_mut(&mut s, "a").obligation_refs = vec![OBLIGATION.to_string()];
    assert_eq!(
        compiled(&s).source().obligations().1,
        vec![("a".to_string(), OBLIGATION.to_string())]
    );

    // Every rewrite on record cites canonical evidence (I013).
    for bad in ["", "fixture:evidence", "cl22:abc", &EVIDENCE.to_uppercase()] {
        let mut s = sample();
        s.applied_rewrites.push(AppliedRewrite {
            rewrite: Rewrite::Cse,
            equivalence_evidence_ref: bad.to_string(),
        });
        compile_refused(&s, "$.applied_rewrites[0].equivalence_evidence_ref", "I013");
    }
    // A memoized node with no memoization on record cites nothing.
    let mut s = sample();
    node_mut(&mut s, "a").memoized = true;
    compile_refused(&s, "$.applied_rewrites", "I013");
    // A memoized node that could never have been memoized.
    let mut s = sample();
    let a = node_mut(&mut s, "a");
    a.memoized = true;
    a.determinism = NodeDeterminism::Stateful;
    compile_refused(&s, "$.nodes[1].memoized", "I027");
}

#[test]
fn compile_refuses_malformed_nodes() {
    let mut s = sample();
    s.id = "Pathway".to_string();
    compile_refused(&s, "$.id", "does not match");
    let mut s = sample();
    s.revision.clear();
    compile_refused(&s, "$.revision", "empty");
    let mut s = sample();
    s.provenance_ref.clear();
    compile_refused(&s, "$.provenance_ref", "empty");
    let mut s = sample();
    s.nodes.clear();
    compile_refused(&s, "$.nodes", "at least one node");
    let mut s = sample();
    node_mut(&mut s, "b").node_id = "a".to_string();
    compile_refused(&s, "$.nodes[2].node_id", "duplicate node id");
    let mut s = sample();
    node_mut(&mut s, "b").capability_ref = "add".to_string();
    compile_refused(&s, "$.nodes[2].capability_ref", "<id>@<revision>");
    // A built-in operation keeps its signature.
    let mut s = sample();
    node_mut(&mut s, "unused").inputs[0].type_ref = BOOL.to_string();
    compile_refused(&s, "$.nodes[4].inputs", "pathway.op.neg@1 takes");
    let mut s = sample();
    node_mut(&mut s, "unused").outputs.push(INT.to_string());
    compile_refused(&s, "$.nodes[4].outputs", "pathway.op.neg@1 returns");
    // A constant is a value of its port's built-in type.
    let mut s = sample();
    node_mut(&mut s, "a").inputs[1] = InputPort::pinned(INT, true);
    compile_refused(&s, "$.nodes[1].inputs[1].constant", "not a value of type");
    let mut s = sample();
    node_mut(&mut s, "a").inputs[1] = InputPort::pinned(INT, 2_147_483_648_i64);
    compile_refused(&s, "$.nodes[1].inputs[1].constant", "not a value of type");
    let mut s = sample();
    node_mut(&mut s, "a").inputs[1] = InputPort::pinned(INT, Value::Null);
    compile_refused(&s, "$.nodes[1].inputs[1].constant", "not null");
    let mut s = sample();
    node_mut(&mut s, "a").audit_record_refs = vec!["audit.a".to_string(), "audit.a".to_string()];
    compile_refused(&s, "$.nodes[1].audit_record_refs", "twice");
    // A constant of a type the compiler does not know is carried as it is.
    let mut s = sample();
    s.nodes.push(node(
        "opaque",
        "vendor.thing@7",
        vec![InputPort::pinned("vendor.type@1", json!({"k": [1, "two"]}))],
        &[],
    ));
    compiled(&s);
}

// ----------------------------------------------------------- the rewrites

#[test]
fn constant_folding_pins_the_result_on_every_consumer() {
    let s = source(
        vec![
            op("n0", "neg", vec![open(INT)]),
            op("k", "minmax", vec![pin(9), pin(4)]),
            op("sum", "add", vec![open(INT), open(INT)]),
            op("out", "select", vec![open(BOOL), open(INT), open(INT)]),
            op("test", "lt", vec![open(INT), open(INT)]),
        ],
        vec![
            wire(("k", 0), ("sum", 0)),
            wire(("k", 1), ("sum", 1)),
            wire(("n0", 0), ("test", 0)),
            wire(("k", 1), ("test", 1)),
            typed(("test", 0), ("out", 0), BOOL),
            wire(("sum", 0), ("out", 1)),
            wire(("n0", 0), ("out", 2)),
        ],
        &[("out", 0)],
    );
    let before = compiled(&s);
    let after = accept(&before, &fold("k"), &s, &Table::new(), "fold k");
    let now = after.source();
    assert!(now.node("k").is_none());
    assert_eq!(now.node("sum").unwrap().inputs, vec![pin(4), pin(9)]);
    assert_eq!(now.node("test").unwrap().inputs[1], pin(9));
    assert_eq!(now.edges.len(), 4);
    assert_eq!(after.graph().nodes.len(), 4);
    // The input is as it was.
    assert_eq!(before.source(), &s);

    // Folding goes on: `sum` is now pinned on both ports.
    let after = accept(&after, &fold("sum"), &s, &Table::new(), "fold sum");
    assert_eq!(after.source().node("out").unwrap().inputs[1], pin(13));
    let names: Vec<Rewrite> = after
        .source()
        .applied_rewrites
        .iter()
        .map(|r| r.rewrite)
        .collect();
    assert_eq!(names, [Rewrite::ConstantFolding, Rewrite::ConstantFolding]);
    // Wrapping arithmetic folds to what the reference computes.
    let wraps = source(
        vec![
            op("n0", "neg", vec![open(INT)]),
            op("k", "mul", vec![pin(65_536), pin(65_537)]),
            op("out", "add", vec![open(INT), open(INT)]),
        ],
        vec![wire(("n0", 0), ("out", 0)), wire(("k", 0), ("out", 1))],
        &[("out", 0)],
    );
    let after = accept(&compiled(&wraps), &fold("k"), &wraps, &Table::new(), "wrap");
    assert_eq!(after.source().node("out").unwrap().inputs[1], pin(65_536));
}

#[test]
fn constant_folding_refusals() {
    let base = || {
        source(
            vec![
                op("n0", "neg", vec![open(INT)]),
                op("k", "add", vec![pin(2), pin(3)]),
                op("out", "add", vec![open(INT), open(INT)]),
            ],
            vec![wire(("n0", 0), ("out", 0)), wire(("k", 0), ("out", 1))],
            &[("out", 0)],
        )
    };
    compiled(&base());
    rewrite_refused(&base(), &fold("ghost"), "ghost", "names no node");
    rewrite_refused(&base(), &fold("out"), "out.inputs[0]", "not pinned");
    rewrite_refused(&base(), &fold("n0"), "n0", "entry node stays");

    let mut s = base();
    s.outputs.push(PortRef::new("k", 0));
    rewrite_refused(&s, &fold("k"), "outputs", "declared output");

    let mut s = base();
    s.edges[1].condition_ref = Some("predicate.p".to_string());
    rewrite_refused(&s, &fold("k"), "k.outputs[0]", "conditional edge");

    let mut s = base();
    node_mut(&mut s, "k").cancellation_point = true;
    rewrite_refused(
        &s,
        &fold("k"),
        "k.cancellation_point",
        "cancellation boundary",
    );

    // A capability the compiler cannot evaluate: no registry (FI-91).
    let mut s = base();
    node_mut(&mut s, "k").capability_ref = "vendor.add@1".to_string();
    rewrite_refused(&s, &fold("k"), "k.capability_ref", "FI-91");

    // Nothing consumes the result.
    let mut s = base();
    s.edges.remove(1);
    node_mut(&mut s, "out").inputs[1] = pin(0);
    rewrite_refused(&s, &fold("k"), "k", "dead_node_elimination");

    // On a loop.
    let mut s = looped(true);
    node_mut(&mut s, "body").inputs[0] = pin(1);
    s.edges.retain(|e| e.to.node != "body");
    // `body` left the cycle with its edge; put a pinned node on one.
    s.nodes.push(op("spin", "add", vec![pin(1), pin(2)]));
    s.nodes.push(op("back", "add", vec![open(INT), open(INT)]));
    s.edges.push(wire(("spin", 0), ("back", 0)));
    s.edges.push(wire(("back", 0), ("back", 1)));
    node_mut(&mut s, "back").loop_head = true;
    compiled(&s);
    rewrite_refused(&s, &fold("back"), "back.loop_head", "outside loops only");
}

#[test]
fn common_subexpression_elimination_merges_identical_nodes() {
    let s = sample();
    let before = compiled(&s);
    let after = accept(&before, &cse("a", "b"), &s, &Table::new(), "cse a b");
    let now = after.source();
    assert!(now.node("b").is_none());
    assert_eq!(
        now.edges,
        vec![
            wire(("n0", 0), ("a", 0)),
            wire(("a", 0), ("out", 0)),
            wire(("a", 0), ("out", 1)),
            wire(("a", 0), ("unused", 0)),
        ]
    );
    // Either direction is allowed, and a declared output follows the merge.
    let mut declared = sample();
    declared.outputs.push(PortRef::new("a", 0));
    let after = accept(
        &compiled(&declared),
        &cse("b", "a"),
        &declared,
        &Table::new(),
        "cse b a",
    );
    assert_eq!(
        after.source().outputs,
        vec![PortRef::new("out", 0), PortRef::new("b", 0)]
    );
    // Nodes pinned to equal constants are identical too, the entry included.
    let pinned = source(
        vec![
            op("n0", "add", vec![pin(2), pin(3)]),
            op("twin", "add", vec![pin(2), pin(3)]),
            op("out", "mul", vec![open(INT), open(INT)]),
        ],
        vec![wire(("n0", 0), ("out", 0)), wire(("twin", 0), ("out", 1))],
        &[("out", 0)],
    );
    accept(
        &compiled(&pinned),
        &cse("n0", "twin"),
        &pinned,
        &Table::new(),
        "cse entry",
    );
    rewrite_refused(&pinned, &cse("twin", "n0"), "merge", "entry node stays");
}

#[test]
fn common_subexpression_elimination_refusals() {
    rewrite_refused(&sample(), &cse("a", "a"), "merge", "same node");
    rewrite_refused(&sample(), &cse("a", "ghost"), "ghost", "names no node");
    rewrite_refused(
        &sample(),
        &cse("a", "unused"),
        "merge",
        "different capabilities",
    );

    // Identical capability, different input.
    let mut s = sample();
    node_mut(&mut s, "b").inputs[1] = pin(2);
    rewrite_refused(&s, &cse("a", "b"), "b.inputs[1]", "identical input");
    let mut s = sample();
    s.edges[1] = wire(("a", 0), ("b", 0));
    rewrite_refused(&s, &cse("a", "b"), "b.inputs[0]", "identical input");
    // One pinned, one fed.
    let mut s = sample();
    s.edges.remove(1);
    node_mut(&mut s, "b").inputs[0] = pin(1);
    rewrite_refused(&s, &cse("a", "b"), "b.inputs[0]", "identical input");
    // The same producer under different predicates is not the same input.
    let mut s = sample();
    s.edges[1].condition_ref = Some("predicate.p".to_string());
    rewrite_refused(&s, &cse("a", "b"), "b.inputs[0]", "identical input");

    let mut s = sample();
    node_mut(&mut s, "b").max_iterations = Some(2);
    rewrite_refused(&s, &cse("a", "b"), "merge", "different bounds");

    let mut s = sample();
    node_mut(&mut s, "b").cancellation_point = true;
    rewrite_refused(
        &s,
        &cse("a", "b"),
        "b.cancellation_point",
        "cancellation boundary",
    );
    // The other way round keeps the boundary.
    accept(
        &compiled(&s),
        &cse("b", "a"),
        &s,
        &Table::new(),
        "cse keeps it",
    );

    // Stochastic and stateful nodes are not interchangeable (I027).
    for determinism in [NodeDeterminism::Stochastic, NodeDeterminism::Stateful] {
        let mut s = sample();
        node_mut(&mut s, "a").determinism = determinism;
        node_mut(&mut s, "b").determinism = determinism;
        rewrite_refused(
            &s,
            &cse("a", "b"),
            "a.determinism",
            "not interchangeable (I027)",
        );
        let mut s = sample();
        node_mut(&mut s, "b").determinism = determinism;
        rewrite_refused(&s, &cse("a", "b"), "b.determinism", "I027");
    }
}

#[test]
fn dead_node_elimination_removes_what_nothing_depends_on() {
    let s = sample();
    let after = accept(
        &compiled(&s),
        &drop_dead("unused"),
        &s,
        &Table::new(),
        "drop unused",
    );
    assert!(after.source().node("unused").is_none());
    assert_eq!(after.source().edges.len(), 4);
    assert_eq!(after.graph().nodes.len(), 4);

    // A chain dies from its end.
    let mut chain = sample();
    chain.nodes.push(op("tail", "neg", vec![open(INT)]));
    chain.edges.push(wire(("unused", 0), ("tail", 0)));
    rewrite_refused(
        &chain,
        &drop_dead("unused"),
        "unused",
        "dependency would be lost",
    );
    let step = accept(
        &compiled(&chain),
        &drop_dead("tail"),
        &chain,
        &Table::new(),
        "drop tail",
    );
    accept(
        &step,
        &drop_dead("unused"),
        &chain,
        &Table::new(),
        "then unused",
    );
}

#[test]
fn dead_node_elimination_refusals() {
    rewrite_refused(&sample(), &drop_dead("a"), "a", "dependency would be lost");
    rewrite_refused(&sample(), &drop_dead("out"), "outputs", "declared output");
    rewrite_refused(&sample(), &drop_dead("ghost"), "ghost", "names no node");

    let alone = source(vec![op("n0", "neg", vec![open(INT)])], vec![], &[]);
    rewrite_refused(&alone, &drop_dead("n0"), "n0", "entry node stays");

    // Removing it would remove an effect, an audit record or an obligation.
    let mut s = sample();
    node_mut(&mut s, "unused").effect = Effect::Effectful;
    rewrite_refused(
        &s,
        &drop_dead("unused"),
        "unused.effect",
        "remove, merge or skip an effect (I027)",
    );
    let mut s = sample();
    node_mut(&mut s, "unused").audit_record_refs = vec!["audit.unused".to_string()];
    rewrite_refused(
        &s,
        &drop_dead("unused"),
        "unused.audit_record_refs",
        "audit record (I027)",
    );
    let mut s = sample();
    node_mut(&mut s, "unused").obligation_refs = vec![OBLIGATION.to_string()];
    rewrite_refused(
        &s,
        &drop_dead("unused"),
        "unused.obligation_refs",
        "mandatory obligation (I027)",
    );
    let mut s = sample();
    node_mut(&mut s, "unused").cancellation_point = true;
    rewrite_refused(
        &s,
        &drop_dead("unused"),
        "unused.cancellation_point",
        "cancellation boundary",
    );
}

#[test]
fn memoization_marks_a_pure_deterministic_node() {
    let s = sample();
    let before = compiled(&s);
    let after = accept(&before, &memo("a"), &s, &Table::new(), "memo a");
    assert!(after.source().node("a").unwrap().memoized);
    assert!(!before.source().node("a").unwrap().memoized);
    // Nothing else moved, and the projection differs only by the record.
    let mut expected = s.clone();
    node_mut(&mut expected, "a").memoized = true;
    expected.applied_rewrites = after.source().applied_rewrites.clone();
    assert_eq!(after.source(), &expected);
    let mut graph = before.graph().clone();
    graph.applied_rewrites = Some(expected.applied_rewrites.clone());
    assert_eq!(after.graph(), &graph);
    // The result is a source `compile` accepts again, from its document form.
    let text = serde_json::to_string(&after.source().to_value()).unwrap();
    assert_eq!(
        compile(&PathwaySource::parse(&text).unwrap(), REGISTRY).unwrap(),
        after
    );

    rewrite_refused(after.source(), &memo("a"), "a.memoized", "already memoized");
    rewrite_refused(&s, &memo("ghost"), "ghost", "names no node");
    for determinism in [NodeDeterminism::Stochastic, NodeDeterminism::Stateful] {
        let mut s = sample();
        node_mut(&mut s, "a").determinism = determinism;
        rewrite_refused(&s, &memo("a"), "a.determinism", "I027");
    }
    let mut s = sample();
    node_mut(&mut s, "a").effect = Effect::ReadOnly;
    rewrite_refused(&s, &memo("a"), "a.effect", "the node is read_only");
    rewrite_refused(&looped(true), &memo("head"), "head.loop_head", "loop head");
    rewrite_refused(
        &looped(true),
        &memo("body"),
        "body.loop_head",
        "lies on a cycle",
    );
    // Off the loop the same source is rewritten.
    let off_loop = rewrite(&compiled(&looped(true)), &memo("n0"), EVIDENCE).unwrap();
    assert!(off_loop.source().node("n0").unwrap().memoized);
}

/// `c = minmax(p, n0)` with `p = n0 + 4`.
fn fusible() -> PathwaySource {
    source(
        vec![
            op("n0", "neg", vec![open(INT)]),
            op("p", "add", vec![open(INT), pin(4)]),
            op("c", "minmax", vec![open(INT), open(INT)]),
        ],
        vec![
            wire(("n0", 0), ("p", 0)),
            wire(("p", 0), ("c", 0)),
            wire(("n0", 0), ("c", 1)),
        ],
        &[("c", 0), ("c", 1)],
    )
}

#[test]
fn fusion_replaces_a_producer_and_its_only_consumer() {
    let s = fusible();
    let mut table = Table::new();
    let site = RewriteSite::Fusion {
        producer: "p".to_string(),
        consumer: "c".to_string(),
    };
    assert!(sites(&compiled(&s)).contains(&site));
    let request = request_for(&s, &site, &mut table);
    let after = accept(&compiled(&s), &request, &s, &table, "fuse p c");
    let now = after.source();
    assert!(now.node("p").is_none());
    let fused = now.node("c").unwrap();
    assert_eq!(fused.capability_ref, "test.replacement.r0@1");
    // The producer's inputs, then the consumer's inputs the producer did not feed.
    assert_eq!(fused.inputs, vec![open(INT), pin(4), open(INT)]);
    assert_eq!(fused.outputs, [INT, INT]);
    assert_eq!(fused.max_iterations, Some(2));
    assert_eq!(
        now.edges,
        vec![wire(("n0", 0), ("c", 0)), wire(("n0", 0), ("c", 2))]
    );
    assert_eq!(now.outputs, s.outputs);

    // A producer that is the entry hands the entry on, with its inputs.
    let mut from_entry = source(
        vec![
            op("n0", "minmax", vec![open(INT), open(INT)]),
            op("c", "select", vec![open(BOOL), open(INT), open(INT)]),
        ],
        vec![wire(("n0", 1), ("c", 1)), wire(("n0", 0), ("c", 2))],
        &[("c", 0)],
    );
    node_mut(&mut from_entry, "c").inputs[0] = InputPort::pinned(BOOL, true);
    node_mut(&mut from_entry, "c").max_iterations = Some(5);
    let mut table = Table::new();
    let request = request_for(
        &from_entry,
        &RewriteSite::Fusion {
            producer: "n0".to_string(),
            consumer: "c".to_string(),
        },
        &mut table,
    );
    let after = accept(
        &compiled(&from_entry),
        &request,
        &from_entry,
        &table,
        "fuse entry",
    );
    assert_eq!(after.source().entry, "c");
    assert_eq!(after.source().nodes.len(), 1);
    assert_eq!(after.source().nodes[0].max_iterations, Some(6));
    assert_eq!(after.source().input_types(), [INT, INT]);
    assert!(after.source().edges.is_empty());
}

#[test]
fn fusion_refusals() {
    let replacement = "test.fused@1";
    rewrite_refused(
        &fusible(),
        &fuse("p", "p", replacement),
        "consumer",
        "same node",
    );
    rewrite_refused(
        &fusible(),
        &fuse("c", "p", replacement),
        "consumer",
        "does not consume",
    );
    rewrite_refused(
        &fusible(),
        &fuse("p", "ghost", replacement),
        "ghost",
        "names no node",
    );
    rewrite_refused(
        &fusible(),
        &fuse("p", "c", "no revision"),
        "replacement_capability_ref",
        "<id>@<revision>",
    );
    // The intermediate result has another reader: `n0` feeds `p` and `c`.
    rewrite_refused(
        &fusible(),
        &fuse("n0", "p", replacement),
        "producer",
        "also consumes the intermediate",
    );
    // The intermediate result is a declared output.
    let mut s = fusible();
    s.outputs.push(PortRef::new("p", 0));
    rewrite_refused(
        &s,
        &fuse("p", "c", replacement),
        "outputs",
        "declared output",
    );
    // Cancellation boundaries are preserved.
    for id in ["p", "c"] {
        let mut s = fusible();
        node_mut(&mut s, id).cancellation_point = true;
        rewrite_refused(
            &s,
            &fuse("p", "c", replacement),
            "cancellation_point",
            "cancellation boundary",
        );
    }
    let mut s = fusible();
    s.edges[1].condition_ref = Some("predicate.p".to_string());
    rewrite_refused(
        &s,
        &fuse("p", "c", replacement),
        "producer",
        "conditional edge",
    );
    let mut s = fusible();
    node_mut(&mut s, "p").max_iterations = Some(MAX_BOUND);
    rewrite_refused(
        &s,
        &fuse("p", "c", replacement),
        "max_iterations",
        "sum of the two bounds exceeds",
    );
    rewrite_refused(
        &looped(true),
        &fuse("head", "body", replacement),
        "head.loop_head",
        "loop",
    );
    // Intermediate evidence is preserved: a node that carries any stays.
    let mut s = fusible();
    node_mut(&mut s, "p").audit_record_refs = vec!["audit.p".to_string()];
    rewrite_refused(
        &s,
        &fuse("p", "c", replacement),
        "p.audit_record_refs",
        "I027",
    );
}

/// Three independent `add` calls behind one two-output entry.
fn batchable() -> PathwaySource {
    source(
        vec![
            op("n0", "minmax", vec![open(INT), open(INT)]),
            op("a", "add", vec![open(INT), pin(1)]),
            op("b", "add", vec![pin(2), open(INT)]),
            op("c", "add", vec![open(INT), open(INT)]),
            op("o1", "mul", vec![open(INT), open(INT)]),
            op("o2", "lt", vec![open(INT), open(INT)]),
        ],
        vec![
            wire(("n0", 0), ("a", 0)),
            wire(("n0", 1), ("b", 1)),
            wire(("n0", 0), ("c", 0)),
            wire(("n0", 1), ("c", 1)),
            wire(("a", 0), ("o1", 0)),
            wire(("b", 0), ("o1", 1)),
            wire(("o1", 0), ("o2", 0)),
            wire(("c", 0), ("o2", 1)),
        ],
        &[("o2", 0), ("b", 0)],
    )
}

#[test]
fn batching_replaces_independent_calls_by_one_node() {
    let s = batchable();
    for order in [["a", "b", "c"], ["c", "a", "b"], ["b", "c", "a"]] {
        let mut table = Table::new();
        let site = RewriteSite::Batching {
            nodes: order.iter().map(|n| n.to_string()).collect(),
        };
        let request = request_for(&s, &site, &mut table);
        let after = accept(&compiled(&s), &request, &s, &table, "batch three");
        let now = after.source();
        assert_eq!(now.nodes.len(), 4, "{order:?}");
        let batched = now.node(order[0]).unwrap();
        assert_eq!(batched.capability_ref, "test.replacement.r0@1");
        assert_eq!(batched.inputs.len(), 6);
        assert_eq!(batched.outputs, [INT, INT, INT]);
        assert_eq!(batched.max_iterations, Some(1));
        assert_eq!(now.edges.len(), s.edges.len());
    }
    // In the order a, b, c the ports are laid out call by call.
    let mut table = Table::new();
    let request = request_for(
        &s,
        &RewriteSite::Batching {
            nodes: vec!["a".to_string(), "b".to_string(), "c".to_string()],
        },
        &mut table,
    );
    let after = accept(&compiled(&s), &request, &s, &table, "batch layout");
    let now = after.source();
    assert_eq!(
        now.node("a").unwrap().inputs,
        vec![open(INT), pin(1), pin(2), open(INT), open(INT), open(INT)]
    );
    assert_eq!(
        now.edges,
        vec![
            wire(("n0", 0), ("a", 0)),
            wire(("n0", 1), ("a", 3)),
            wire(("n0", 0), ("a", 4)),
            wire(("n0", 1), ("a", 5)),
            wire(("a", 0), ("o1", 0)),
            wire(("a", 1), ("o1", 1)),
            wire(("o1", 0), ("o2", 0)),
            wire(("a", 2), ("o2", 1)),
        ]
    );
    assert_eq!(
        now.outputs,
        vec![PortRef::new("o2", 0), PortRef::new("a", 1)]
    );

    // A batch that takes in the entry keeps the pathway's inputs.
    let wide = source(
        vec![
            op("n0", "add", vec![open(INT), open(INT)]),
            op("k", "add", vec![pin(5), pin(6)]),
            op("out", "mul", vec![open(INT), open(INT)]),
        ],
        vec![wire(("n0", 0), ("out", 0)), wire(("k", 0), ("out", 1))],
        &[("out", 0)],
    );
    let mut table = Table::new();
    let request = request_for(
        &wide,
        &RewriteSite::Batching {
            nodes: vec!["k".to_string(), "n0".to_string()],
        },
        &mut table,
    );
    let after = accept(&compiled(&wide), &request, &wide, &table, "batch entry");
    assert_eq!(after.source().entry, "k");
    assert_eq!(after.source().input_types(), [INT, INT]);
}

#[test]
fn batching_refusals() {
    let replacement = "test.batched@1";
    rewrite_refused(
        &batchable(),
        &batch(&["a"], replacement),
        "nodes",
        "at least two",
    );
    rewrite_refused(
        &batchable(),
        &batch(&[], replacement),
        "nodes",
        "at least two",
    );
    rewrite_refused(
        &batchable(),
        &batch(&["a", "b", "a"], replacement),
        "nodes",
        "listed twice",
    );
    rewrite_refused(
        &batchable(),
        &batch(&["a", "ghost"], replacement),
        "ghost",
        "names no node",
    );
    rewrite_refused(
        &batchable(),
        &batch(&["a", "o1"], replacement),
        "nodes",
        "not compatible calls",
    );
    rewrite_refused(
        &batchable(),
        &batch(&["a", "b"], "Bad@1"),
        "replacement_capability_ref",
        "<id>@<revision>",
    );
    // `o1` and a later `mul` that reads it are not independent.
    let mut s = batchable();
    s.nodes.push(op("o3", "mul", vec![open(INT), pin(2)]));
    s.edges.push(wire(("o1", 0), ("o3", 0)));
    rewrite_refused(
        &s,
        &batch(&["o1", "o3"], replacement),
        "nodes",
        "depend on each other",
    );
    rewrite_refused(
        &s,
        &batch(&["o3", "o1"], replacement),
        "nodes",
        "depend on each other",
    );
    // Per-request deadlines: the calls agree on bound and cancellation point.
    let mut s = batchable();
    node_mut(&mut s, "b").max_iterations = Some(3);
    rewrite_refused(
        &s,
        &batch(&["a", "b"], replacement),
        "nodes",
        "not compatible calls",
    );
    let mut s = batchable();
    node_mut(&mut s, "b").cancellation_point = true;
    rewrite_refused(
        &s,
        &batch(&["a", "b"], replacement),
        "nodes",
        "not compatible calls",
    );
    // Isolation: no predicate guards a batched call.
    let mut s = batchable();
    s.edges[4].condition_ref = Some("predicate.p".to_string());
    rewrite_refused(&s, &batch(&["a", "b"], replacement), "nodes", "isolation");
    let mut s = batchable();
    node_mut(&mut s, "a").determinism = NodeDeterminism::Stateful;
    rewrite_refused(
        &s,
        &batch(&["a", "b"], replacement),
        "a.determinism",
        "I027",
    );
}

#[test]
fn every_rewrite_cites_canonical_evidence_i013() {
    let s = batchable();
    let before = compiled(&s);
    let mut table = Table::new();
    let found = sites(&before);
    let names: std::collections::BTreeSet<&str> =
        found.iter().map(|site| site.rewrite().as_str()).collect();
    assert_eq!(
        names.into_iter().collect::<Vec<_>>(),
        ["batching", "fusion", "memoization"]
    );
    let mut requests: Vec<RewriteRequest> = found
        .iter()
        .map(|site| request_for(&s, site, &mut table))
        .collect();
    // The three rewrites this source has no site for are refused for the
    // evidence all the same: the reference is checked first.
    requests.extend([fold("a"), cse("a", "b"), drop_dead("a")]);
    for request in &requests {
        for bad in [
            "",
            "fixture:evidence",
            "cl22:00112233",
            "md5:00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff",
            &EVIDENCE.to_uppercase(),
            &format!("{EVIDENCE} "),
        ] {
            refused(
                rewrite(&before, request, bad),
                "pathway.rewrite",
                "equivalence_evidence_ref",
                "I013",
            );
        }
    }
    assert_eq!(before.source(), &s);
    // The three reference schemes are accepted.
    for scheme in ["cl22", "acf1", "sha256"] {
        let evidence = EVIDENCE.replace("cl22", scheme);
        let after = rewrite(&before, &memo("a"), &evidence).unwrap();
        assert_eq!(
            after.graph().applied_rewrites.as_ref().unwrap()[0].equivalence_evidence_ref,
            evidence
        );
        after.graph().check().unwrap();
    }
}

#[test]
fn rewrite_requests_have_a_closed_document_form() {
    let requests = [
        fold("k"),
        cse("a", "b"),
        drop_dead("d"),
        memo("m"),
        fuse("p", "c", "test.fused@1"),
        batch(&["a", "b"], "test.batched@1"),
    ];
    let names: Vec<&str> = requests.iter().map(|r| r.rewrite().as_str()).collect();
    assert_eq!(
        names,
        [
            "constant_folding",
            "cse",
            "dead_node_elimination",
            "memoization",
            "fusion",
            "batching"
        ]
    );
    for request in &requests {
        let value = request.to_value();
        assert_eq!(&RewriteRequest::from_value(&value).unwrap(), request);
        let text = serde_json::to_string(&value).unwrap();
        assert_eq!(&RewriteRequest::parse(&text).unwrap(), request);
        let mut extra = value.clone();
        extra["evidence"] = json!("x");
        assert!(matches!(
            RewriteRequest::from_value(&extra),
            Err(ForgeError::Schema { .. })
        ));
    }
    assert_eq!(
        fuse("p", "c", "test.fused@1").to_value(),
        json!({
            "rewrite": "fusion",
            "producer": "p",
            "consumer": "c",
            "replacement_capability_ref": "test.fused@1"
        })
    );
    // The schema knows the name; this build does not produce it.
    refused(
        RewriteRequest::from_value(&json!({"rewrite": "partial_evaluation", "node": "k"})),
        "pathway.rewrite",
        "rewrite",
        "partial_evaluation is not implemented",
    );
    for bad in [
        json!({"rewrite": "inline", "node": "k"}),
        json!({"rewrite": "cse", "keep": "a"}),
        json!({"rewrite": "memoization", "node": ""}),
        json!({"rewrite": "batching", "nodes": "a", "replacement_capability_ref": "t@1"}),
        json!(["memoization", "k"]),
    ] {
        assert!(
            matches!(
                RewriteRequest::from_value(&bad),
                Err(ForgeError::Schema { .. })
            ),
            "{bad}"
        );
    }
    // A site becomes a request; four of the six ignore the replacement.
    let site = RewriteSite::Cse {
        keep: "a".to_string(),
        merge: "b".to_string(),
    };
    assert_eq!(site.request("ignored@1"), cse("a", "b"));
    assert_eq!(site.rewrite(), Rewrite::Cse);
}

/// I027 as a table: every rewrite, on a node of every protected kind.
#[test]
fn no_rewrite_touches_an_effect_an_obligation_an_audit_record_or_an_unstable_node_i027() {
    type Protect = fn(&mut SourceNode);
    let kinds: [(&str, &str, Protect); 6] = [
        ("effect", "effect (I027)", |n| n.effect = Effect::Effectful),
        ("effect", "effect (I027)", |n| n.effect = Effect::ReadOnly),
        ("determinism", "not interchangeable (I027)", |n| {
            n.determinism = NodeDeterminism::Stochastic
        }),
        ("determinism", "not interchangeable (I027)", |n| {
            n.determinism = NodeDeterminism::Stateful
        }),
        ("audit_record_refs", "audit record (I027)", |n| {
            n.audit_record_refs = vec!["audit.t".to_string()]
        }),
        ("obligation_refs", "mandatory obligation (I027)", |n| {
            n.obligation_refs = vec![OBLIGATION.to_string()]
        }),
    ];
    // `t1` and `t2` are identical calls; `k` is pinned; `d` is unused; `t1`
    // feeds only `after`.
    let base = source(
        vec![
            op("n0", "neg", vec![open(INT)]),
            op("t1", "neg", vec![open(INT)]),
            op("t2", "neg", vec![open(INT)]),
            op("k", "neg", vec![pin(5)]),
            op("d", "neg", vec![open(INT)]),
            op("after", "neg", vec![open(INT)]),
            op("out", "add", vec![open(INT), open(INT)]),
            op("sink", "add", vec![open(INT), open(INT)]),
        ],
        vec![
            wire(("n0", 0), ("t1", 0)),
            wire(("n0", 0), ("t2", 0)),
            wire(("n0", 0), ("d", 0)),
            wire(("t1", 0), ("after", 0)),
            wire(("after", 0), ("out", 0)),
            wire(("t2", 0), ("out", 1)),
            wire(("k", 0), ("sink", 0)),
            wire(("out", 0), ("sink", 1)),
        ],
        &[("sink", 0)],
    );
    let cases: [(&str, RewriteRequest); 8] = [
        ("k", fold("k")),
        ("t2", cse("t1", "t2")),
        ("t1", cse("t1", "t2")),
        ("d", drop_dead("d")),
        ("t1", memo("t1")),
        ("t1", fuse("t1", "after", "test.fused@1")),
        ("after", fuse("t1", "after", "test.fused@1")),
        ("t2", batch(&["t1", "t2"], "test.batched@1")),
    ];
    // Unprotected, every one of them is accepted: the refusals below are
    // caused by the protection and by nothing else.
    for (_, request) in &cases {
        rewrite(&compiled(&base), request, EVIDENCE)
            .unwrap_or_else(|e| panic!("{}: {e:?}", request.to_value()));
    }
    let mut checked = 0;
    for (field, reason, protect) in kinds {
        for (target, request) in &cases {
            let mut s = base.clone();
            protect(node_mut(&mut s, target));
            let before = compiled(&s);
            refused(
                rewrite(&before, request, EVIDENCE),
                "pathway.rewrite",
                &format!("{target}.{field}"),
                reason,
            );
            assert_eq!(before.source(), &s);
            // And no site is offered that names the protected node.
            for site in sites(&before) {
                let text = site.request("test.r@1").to_value().to_string();
                assert!(
                    !text.contains(&format!("\"{target}\"")),
                    "{target} is protected ({field}) and {text} names it"
                );
            }
            checked += 1;
        }
    }
    assert_eq!(checked, 48);
}

// ------------------------------------------------- exhaustive and seeded

const REWRITES: [&str; 6] = [
    "constant_folding",
    "cse",
    "dead_node_elimination",
    "memoization",
    "fusion",
    "batching",
];

/// Accepted and refused rewrites seen by a sweep, per rewrite name.
#[derive(Debug, Default)]
struct Tally {
    sources: usize,
    accepted: BTreeMap<&'static str, usize>,
    refused: usize,
}

impl Tally {
    fn absorb(&mut self, other: Tally) {
        self.sources += other.sources;
        self.refused += other.refused;
        for (name, count) in other.accepted {
            *self.accepted.entry(name).or_default() += count;
        }
    }

    /// Asserts a measured floor per rewrite, in the order of [`REWRITES`].
    #[track_caller]
    fn at_least(&self, floors: [usize; 6]) {
        for (name, floor) in REWRITES.iter().zip(floors) {
            let seen = self.accepted.get(name).copied().unwrap_or(0);
            assert!(seen >= floor, "{name}: {seen} accepted, floor {floor}");
        }
    }
}

/// One source of a sweep: every site `sites` lists is accepted and checked
/// with the reference evaluator; every fold, removal or memoization of one
/// node that it does not list is refused.
fn sweep_one(s: &PathwaySource, tally: &mut Tally, label: &str) {
    let before = compiled(s);
    let found = sites(&before);
    let origin = Origin::of(s);
    tally.sources += 1;
    for site in &found {
        let mut table = Table::new();
        let request = request_for(s, site, &mut table);
        accept_from(&before, &request, &origin, &table, label);
        *tally.accepted.entry(site.rewrite().as_str()).or_default() += 1;
    }
    for node in &s.nodes {
        let id = node.node_id.as_str();
        for request in [fold(id), drop_dead(id), memo(id)] {
            if found.iter().any(|site| site.request("unused@1") == request) {
                continue;
            }
            match rewrite(&before, &request, EVIDENCE) {
                Err(ForgeError::Refused { .. }) => tally.refused += 1,
                other => panic!(
                    "{label}: not listed and not refused: {}\n{other:?}\n{}",
                    request.to_value(),
                    s.to_value()
                ),
            }
        }
    }
}

/// What an exhaustive family draws from.
#[derive(Debug, Clone, Copy)]
struct Family {
    ops: &'static [&'static str],
    ints: &'static [i64],
    bools: &'static [bool],
}

#[derive(Clone)]
enum Feed {
    Constant(Value),
    PathwayInput,
    Port(usize, usize),
}

/// Every source of exactly `size` nodes in the family: node `i` is one of the
/// family's operations; each of its input ports is one of the family's
/// constants of the port's type, an output port of that type of an earlier
/// node, or (node 0, the entry) a pathway input. The declared outputs are the
/// output ports of the last node.
///
/// `share` is `(k, n)`: the forms of node 0 are numbered in the order they are
/// made, and only the sources whose node 0 has a number equal to `k` modulo
/// `n` are visited. The `n` shares together are every source.
fn every_source(
    family: &Family,
    size: usize,
    share: (usize, usize),
    visit: &mut dyn FnMut(&PathwaySource),
) {
    fn feeds(family: &Family, nodes: &[SourceNode], ty: &str) -> Vec<Feed> {
        let mut out: Vec<Feed> = if ty == BOOL {
            family
                .bools
                .iter()
                .map(|b| Feed::Constant(json!(b)))
                .collect()
        } else {
            family
                .ints
                .iter()
                .map(|n| Feed::Constant(json!(n)))
                .collect()
        };
        if nodes.is_empty() {
            out.push(Feed::PathwayInput);
        }
        for (i, node) in nodes.iter().enumerate() {
            for (p, port) in node.outputs.iter().enumerate() {
                if port == ty {
                    out.push(Feed::Port(i, p));
                }
            }
        }
        out
    }
    fn grow(
        family: &Family,
        size: usize,
        share: (usize, usize),
        nodes: &mut Vec<SourceNode>,
        edges: &mut Vec<SourceEdge>,
        visit: &mut dyn FnMut(&PathwaySource),
    ) {
        if nodes.len() == size {
            let last = nodes.last().unwrap();
            let outputs: Vec<(&str, usize)> = (0..last.outputs.len())
                .map(|p| (last.node_id.as_str(), p))
                .collect();
            visit(&source(nodes.clone(), edges.clone(), &outputs));
            return;
        }
        let id = format!("n{}", nodes.len());
        let mut form = 0;
        for short in family.ops {
            let types = signature(short).0;
            let choices: Vec<Vec<Feed>> = types.iter().map(|ty| feeds(family, nodes, ty)).collect();
            let mut pick = vec![0usize; types.len()];
            'odometer: loop {
                let kept = edges.len();
                let mut inputs = Vec::new();
                for (port, ty) in types.iter().enumerate() {
                    match &choices[port][pick[port]] {
                        Feed::Constant(c) => inputs.push(InputPort::pinned(*ty, c.clone())),
                        Feed::PathwayInput => inputs.push(open(ty)),
                        Feed::Port(from, from_port) => {
                            inputs.push(open(ty));
                            edges.push(typed(
                                (nodes[*from].node_id.as_str(), *from_port),
                                (id.as_str(), port),
                                ty,
                            ));
                        }
                    }
                }
                if !nodes.is_empty() || form % share.1 == share.0 {
                    nodes.push(op(&id, short, inputs));
                    grow(family, size, share, nodes, edges, visit);
                    nodes.pop();
                }
                form += 1;
                edges.truncate(kept);
                for port in 0..pick.len() {
                    pick[port] += 1;
                    if pick[port] < choices[port].len() {
                        continue 'odometer;
                    }
                    pick[port] = 0;
                }
                break;
            }
        }
    }
    grow(family, size, share, &mut Vec::new(), &mut Vec::new(), visit);
}

/// Sweeps every source of the family at every size, on `threads` threads that
/// each take one share.
fn sweep_family(family: Family, sizes: std::ops::RangeInclusive<usize>, threads: usize) -> Tally {
    let mut total = Tally::default();
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|k| {
                let sizes = sizes.clone();
                scope.spawn(move || {
                    let mut tally = Tally::default();
                    for size in sizes {
                        every_source(&family, size, (k, threads), &mut |s| {
                            let label = format!("family {:?} size {size}", family.ops);
                            sweep_one(s, &mut tally, &label);
                        });
                    }
                    tally
                })
            })
            .collect();
        for worker in workers {
            match worker.join() {
                Ok(tally) => total.absorb(tally),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
    });
    total
}

/// Every source of up to 4 nodes over `neg` and `add`.
#[test]
fn exhaustive_sources_up_to_four_nodes_keep_their_meaning_under_every_rewrite() {
    let family = Family {
        ops: &["neg", "add"],
        ints: &[3],
        bools: &[],
    };
    let tally = sweep_family(family, 1..=4, 3);
    println!("{tally:?}");
    // 6 + 36 + 432 + 8640 sources by construction: node 0 has 2 + 4 forms,
    // node 1 has 2 + 4, node 2 has 3 + 9, node 3 has 4 + 16.
    assert_eq!(tally.sources, 6 + 36 + 432 + 8640);
    tally.at_least([2664, 2522, 7992, 35_934, 11_400, 11_998]);
    assert!(tally.refused >= 61_212, "{tally:?}");
}

/// Every source of up to 3 nodes over the operations with a boolean port, a
/// third input port or a second output port.
#[test]
fn exhaustive_sources_up_to_three_nodes_over_the_typed_operations() {
    let family = Family {
        ops: &["lt", "select", "minmax"],
        ints: &[3],
        bools: &[true],
    };
    let tally = sweep_family(family, 1..=3, 3);
    println!("{tally:?}");
    assert_eq!(tally.sources, 9164);
    tally.at_least([932, 373, 4132, 27_240, 8328, 2336]);
    assert!(tally.refused >= 49_416, "{tally:?}");
}

/// Every source of up to 2 nodes over all six operations, two constants per
/// type.
#[test]
fn exhaustive_sources_up_to_two_nodes_over_every_operation() {
    let family = Family {
        ops: &["neg", "add", "mul", "lt", "select", "minmax"],
        ints: &[3, -1],
        bools: &[true, false],
    };
    let tally = sweep_family(family, 1..=2, 2);
    println!("{tally:?}");
    assert_eq!(tally.sources, 3972);
    // A two-node source has nothing to fold and nothing dead: the entry stays
    // and the last node is the declared output.
    tally.at_least([0, 26, 0, 7878, 2190, 366]);
    assert!(tally.refused >= 15_756, "{tally:?}");
}

/// A seeded source of 5 to 9 nodes over all six operations and the four test
/// capabilities, with effects, unstable nodes, audit records, node-level
/// obligations, cancellation points and repeated calls.
fn seeded_source(rng: &mut SplitMix64) -> PathwaySource {
    let size = 5 + rng.below(5) as usize;
    let mut nodes: Vec<SourceNode> = Vec::new();
    let mut edges: Vec<SourceEdge> = Vec::new();
    let mut free = 0;
    for i in 0..size {
        let id = format!("n{i}");
        // A repeated call: the node before, again, with the same sources.
        if i > 1 && rng.chance(4) {
            let twin = nodes[i - 1].clone();
            let copied: Vec<SourceEdge> = edges
                .iter()
                .filter(|e| e.to.node == twin.node_id)
                .map(|e| SourceEdge {
                    to: PortRef::new(id.as_str(), e.to.port),
                    ..e.clone()
                })
                .collect();
            edges.extend(copied);
            nodes.push(SourceNode {
                node_id: id,
                ..twin
            });
            continue;
        }
        let special = [EMIT, READ, DRAW, TALLY];
        let (capability_ref, types, outputs): (String, &[&str], &[&str]) = if rng.chance(5) {
            let pick = special[rng.below(4) as usize];
            (pick.to_string(), &[INT], &[INT])
        } else {
            let row = REFERENCE[rng.below(6) as usize];
            (cap(row.0), row.1, row.2)
        };
        let mut inputs = Vec::new();
        for (port, ty) in types.iter().enumerate() {
            let producers: Vec<(usize, usize)> = nodes
                .iter()
                .enumerate()
                .flat_map(|(n, node)| {
                    node.outputs
                        .iter()
                        .enumerate()
                        .filter(|(_, t)| t == ty)
                        .map(move |(p, _)| (n, p))
                })
                .collect();
            if i == 0 && free < 3 && rng.chance(2) {
                free += 1;
                inputs.push(open(ty));
            } else if !producers.is_empty() && !rng.chance(3) {
                let (n, p) = producers[rng.below(producers.len() as u64) as usize];
                inputs.push(open(ty));
                edges.push(typed(
                    (nodes[n].node_id.as_str(), p),
                    (id.as_str(), port),
                    ty,
                ));
            } else if *ty == BOOL {
                inputs.push(InputPort::pinned(BOOL, rng.chance(2)));
            } else {
                inputs.push(pin(rng.below(5) as i64 - 2));
            }
        }
        let mut made = node(&id, &capability_ref, inputs, outputs);
        match capability_ref.as_str() {
            EMIT => made.effect = Effect::Effectful,
            READ => made.effect = Effect::ReadOnly,
            DRAW => made.determinism = NodeDeterminism::Stochastic,
            TALLY => made.determinism = NodeDeterminism::Stateful,
            _ => {}
        }
        if rng.chance(8) {
            made.audit_record_refs = vec![format!("audit.{id}")];
        }
        if rng.chance(8) {
            made.obligation_refs = vec![OBLIGATION.to_string()];
        }
        made.cancellation_point = rng.chance(6);
        made.max_iterations = Some(1 + rng.below(3));
        nodes.push(made);
    }
    let mut ports: Vec<(usize, usize)> = nodes
        .iter()
        .enumerate()
        .flat_map(|(n, node)| (0..node.outputs.len()).map(move |p| (n, p)))
        .collect();
    rng.shuffle(&mut ports);
    ports.truncate(1 + rng.below(3) as usize);
    let outputs: Vec<(&str, usize)> = ports
        .iter()
        .map(|(n, p)| (nodes[*n].node_id.as_str(), *p))
        .collect();
    source(nodes.clone(), edges, &outputs)
}

#[test]
fn seeded_larger_sources_keep_their_meaning_under_chains_of_rewrites() {
    let mut tally = Tally::default();
    let mut chained = 0;
    let mut protected = 0;
    for seed in SEEDS {
        let mut rng = SplitMix64::new(seed);
        for round in 0..40 {
            let label = format!("seed {seed} round {round}");
            let origin = seeded_source(&mut rng);
            protected += origin.effects().len() + origin.audit_records().len();
            sweep_one(&origin, &mut tally, &label);
            let first = Origin::of(&origin);
            // A chain: up to eight rewrites, each at a site drawn from those
            // the last result offers, each result compared with the origin.
            let mut table = Table::new();
            let mut current = compiled(&origin);
            for _ in 0..8 {
                let found = sites(&current);
                if found.is_empty() {
                    break;
                }
                let mut site = found[rng.below(found.len() as u64) as usize].clone();
                if let RewriteSite::Batching { nodes } = &mut site {
                    if rng.chance(2) {
                        nodes.reverse();
                    }
                }
                let request = request_for(current.source(), &site, &mut table);
                current = accept_from(&current, &request, &first, &table, &label);
                chained += 1;
            }
        }
    }
    println!("{tally:?} chained {chained} protected {protected}");
    assert_eq!(tally.sources, SEEDS.len() * 40);
    tally.at_least([43, 326, 477, 1351, 77, 384]);
    assert!(tally.refused >= 4780, "{tally:?}");
    assert!(chained >= 1000, "chained {chained}");
    // The effect and audit comparisons had something to compare.
    assert!(protected >= 300, "protected {protected}");
}

#[test]
fn sites_are_listed_in_a_fixed_order() {
    let s = sample();
    let found = sites(&compiled(&s));
    let texts: Vec<String> = found
        .iter()
        .map(|site| site.request("test.r@1").to_value().to_string())
        .collect();
    assert_eq!(
        texts,
        [
            r#"{"keep":"a","merge":"b","rewrite":"cse"}"#,
            r#"{"node":"unused","rewrite":"dead_node_elimination"}"#,
            r#"{"consumer":"out","producer":"b","replacement_capability_ref":"test.r@1","rewrite":"fusion"}"#,
            r#"{"nodes":["a","b"],"replacement_capability_ref":"test.r@1","rewrite":"batching"}"#,
            r#"{"node":"n0","rewrite":"memoization"}"#,
            r#"{"node":"a","rewrite":"memoization"}"#,
            r#"{"node":"b","rewrite":"memoization"}"#,
            r#"{"node":"out","rewrite":"memoization"}"#,
            r#"{"node":"unused","rewrite":"memoization"}"#,
        ]
    );
    // Node order in the document is the only order there is: the same source
    // gives the same list.
    assert_eq!(sites(&compiled(&s)), found);
    assert!(sites(&compiled(&looped(true)))
        .iter()
        .all(|site| site.request("test.r@1") == memo("n0")));
}

#[test]
fn compile_refuses_memoized_non_head_node_on_a_cycle() {
    let mut s = looped(true);
    // Find a non-loop-head node that participates in the loop cycle and mark it memoized.
    let body_id = s
        .nodes
        .iter()
        .find(|n| !n.loop_head && n.node_id != s.entry)
        .expect("loop body node")
        .node_id
        .clone();
    for node in &mut s.nodes {
        if node.node_id == body_id {
            node.memoized = true;
        }
    }
    let err = compile(&s, REGISTRY).unwrap_err();
    assert!(
        err.to_string().contains("cycle") && err.to_string().contains("I027"),
        "{err}"
    );
}
