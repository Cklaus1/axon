//! The six rewrites. Each call applies one rewrite at one site and records
//! one `applied_rewrites` entry with the evidence reference the caller cites.

use serde_json::Value;

use crate::contracts::walk::{ArrayRule, Obj, Out};
use crate::contracts::{is_ref, AppliedRewrite, CapabilityRevision, Effect, Rewrite};
use crate::error::{ForgeError, Result};

use super::check::{feed, on_cycle, outgoing, reaches, MAX_BOUND};
use super::ops;
use super::source::{NodeDeterminism, PathwaySource, PortRef, SourceEdge, SourceNode};
use super::{compile, CompiledPathway};

const OP: &str = "pathway.rewrite";
const K: &str = "pathway-rewrite-request";

fn refuse(field: impl Into<String>, reason: impl Into<String>) -> ForgeError {
    ForgeError::refused(OP, field, reason)
}

/// One rewrite at one site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RewriteRequest {
    /// Evaluate a node whose inputs are all pinned and pin its results on the
    /// ports that consumed them. Only built-in operations ([`super::ops`])
    /// can be evaluated.
    ConstantFolding {
        /// The node to fold away.
        node: String,
    },
    /// Merge `merge` into `keep`: same capability, same bound, identical
    /// input on every port.
    Cse {
        /// The node that stays.
        keep: String,
        /// The node that goes; its consumers read from `keep`.
        merge: String,
    },
    /// Remove a node nothing depends on.
    DeadNodeElimination {
        /// The node to remove.
        node: String,
    },
    /// Mark a node as memoized.
    Memoization {
        /// The node to memoize.
        node: String,
    },
    /// Replace a producer and its only consumer by one node of the capability
    /// the caller names. The fused node keeps the consumer's id and outputs;
    /// its inputs are the producer's inputs followed by the consumer's inputs
    /// the producer did not feed.
    Fusion {
        /// The node whose result is the intermediate.
        producer: String,
        /// The only consumer of that result.
        consumer: String,
        /// The capability revision of the fused node.
        replacement_capability_ref: String,
    },
    /// Replace independent calls of one capability by one node of the
    /// capability the caller names. The batched node keeps the first id; its
    /// inputs and outputs are the calls' ports concatenated in the order
    /// listed.
    Batching {
        /// The calls, at least two.
        nodes: Vec<String>,
        /// The capability revision of the batched node.
        replacement_capability_ref: String,
    },
}

impl RewriteRequest {
    /// The rewrite name recorded in `applied_rewrites`.
    pub fn rewrite(&self) -> Rewrite {
        match self {
            RewriteRequest::ConstantFolding { .. } => Rewrite::ConstantFolding,
            RewriteRequest::Cse { .. } => Rewrite::Cse,
            RewriteRequest::DeadNodeElimination { .. } => Rewrite::DeadNodeElimination,
            RewriteRequest::Memoization { .. } => Rewrite::Memoization,
            RewriteRequest::Fusion { .. } => Rewrite::Fusion,
            RewriteRequest::Batching { .. } => Rewrite::Batching,
        }
    }

    /// A request from a strict-parsed value: a closed object whose `rewrite`
    /// selects the other properties. `partial_evaluation` is a name the PKG
    /// schema knows and this build does not produce; it is refused.
    pub fn from_value(value: &Value) -> Result<Self> {
        let mut o = Obj::new(K, "$", value)?;
        let name: Rewrite = o.enumeration("rewrite")?;
        let out = match name {
            Rewrite::ConstantFolding => RewriteRequest::ConstantFolding {
                node: o.string("node", 1)?,
            },
            Rewrite::Cse => RewriteRequest::Cse {
                keep: o.string("keep", 1)?,
                merge: o.string("merge", 1)?,
            },
            Rewrite::DeadNodeElimination => RewriteRequest::DeadNodeElimination {
                node: o.string("node", 1)?,
            },
            Rewrite::Memoization => RewriteRequest::Memoization {
                node: o.string("node", 1)?,
            },
            Rewrite::Fusion => RewriteRequest::Fusion {
                producer: o.string("producer", 1)?,
                consumer: o.string("consumer", 1)?,
                replacement_capability_ref: o.string("replacement_capability_ref", 1)?,
            },
            Rewrite::Batching => RewriteRequest::Batching {
                nodes: o.strings("nodes", ArrayRule::ANY)?,
                replacement_capability_ref: o.string("replacement_capability_ref", 1)?,
            },
            Rewrite::PartialEvaluation => {
                return Err(refuse(
                    "rewrite",
                    "partial_evaluation is not implemented by this build",
                ))
            }
        };
        o.finish()?;
        Ok(out)
    }

    /// A request from text: strict parse, then [`RewriteRequest::from_value`].
    pub fn parse(json: &str) -> Result<Self> {
        Self::from_value(&axon_canonical::parse_value(json)?)
    }

    /// The JSON value of this request.
    pub fn to_value(&self) -> Value {
        let out = Out::new().put("rewrite", self.rewrite());
        match self {
            RewriteRequest::ConstantFolding { node }
            | RewriteRequest::DeadNodeElimination { node }
            | RewriteRequest::Memoization { node } => out.put("node", node.as_str()),
            RewriteRequest::Cse { keep, merge } => {
                out.put("keep", keep.as_str()).put("merge", merge.as_str())
            }
            RewriteRequest::Fusion {
                producer,
                consumer,
                replacement_capability_ref,
            } => out
                .put("producer", producer.as_str())
                .put("consumer", consumer.as_str())
                .put(
                    "replacement_capability_ref",
                    replacement_capability_ref.as_str(),
                ),
            RewriteRequest::Batching {
                nodes,
                replacement_capability_ref,
            } => out.put("nodes", nodes.clone()).put(
                "replacement_capability_ref",
                replacement_capability_ref.as_str(),
            ),
        }
        .done()
    }
}

/// A place where a rewrite applies: a [`RewriteRequest`] without the
/// replacement capability, which only the caller can name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RewriteSite {
    /// See [`RewriteRequest::ConstantFolding`].
    ConstantFolding {
        /// The node to fold away.
        node: String,
    },
    /// See [`RewriteRequest::Cse`].
    Cse {
        /// The node that stays.
        keep: String,
        /// The node that goes.
        merge: String,
    },
    /// See [`RewriteRequest::DeadNodeElimination`].
    DeadNodeElimination {
        /// The node to remove.
        node: String,
    },
    /// See [`RewriteRequest::Memoization`].
    Memoization {
        /// The node to memoize.
        node: String,
    },
    /// See [`RewriteRequest::Fusion`].
    Fusion {
        /// The node whose result is the intermediate.
        producer: String,
        /// The only consumer of that result.
        consumer: String,
    },
    /// See [`RewriteRequest::Batching`].
    Batching {
        /// The calls.
        nodes: Vec<String>,
    },
}

impl RewriteSite {
    /// The rewrite name.
    pub fn rewrite(&self) -> Rewrite {
        match self {
            RewriteSite::ConstantFolding { .. } => Rewrite::ConstantFolding,
            RewriteSite::Cse { .. } => Rewrite::Cse,
            RewriteSite::DeadNodeElimination { .. } => Rewrite::DeadNodeElimination,
            RewriteSite::Memoization { .. } => Rewrite::Memoization,
            RewriteSite::Fusion { .. } => Rewrite::Fusion,
            RewriteSite::Batching { .. } => Rewrite::Batching,
        }
    }

    /// The request for this site. `replacement_capability_ref` is used by
    /// fusion and batching and ignored by the other four.
    pub fn request(&self, replacement_capability_ref: &str) -> RewriteRequest {
        match self.clone() {
            RewriteSite::ConstantFolding { node } => RewriteRequest::ConstantFolding { node },
            RewriteSite::Cse { keep, merge } => RewriteRequest::Cse { keep, merge },
            RewriteSite::DeadNodeElimination { node } => {
                RewriteRequest::DeadNodeElimination { node }
            }
            RewriteSite::Memoization { node } => RewriteRequest::Memoization { node },
            RewriteSite::Fusion { producer, consumer } => RewriteRequest::Fusion {
                producer,
                consumer,
                replacement_capability_ref: replacement_capability_ref.to_string(),
            },
            RewriteSite::Batching { nodes } => RewriteRequest::Batching {
                nodes,
                replacement_capability_ref: replacement_capability_ref.to_string(),
            },
        }
    }
}

/// Applies one rewrite to a compiled source and returns the compiled result,
/// with one more `applied_rewrites` entry that cites
/// `equivalence_evidence_ref`.
///
/// The compiler cannot prove that a fused or batched node of the capability
/// the caller names computes what the nodes it replaces computed; that is
/// what the cited evidence is for. It refuses everything it can see:
/// * an evidence reference that is not a canonical reference (I013);
/// * a node that is not `pure`, is stochastic or stateful, carries an audit
///   record or an obligation, or lies on a loop (I027);
/// * a site where the rewrite's own conditions do not hold (see
///   [`RewriteRequest`]).
///
/// The input is untouched by a refusal and by a success.
pub fn rewrite(
    graph: &CompiledPathway,
    request: &RewriteRequest,
    equivalence_evidence_ref: &str,
) -> Result<CompiledPathway> {
    if !is_ref(equivalence_evidence_ref) {
        return Err(refuse(
            "equivalence_evidence_ref",
            format!(
                "{equivalence_evidence_ref:?} is not a canonical reference \
                 (cl22|acf1|sha256):<64 lowercase hex>; every rewrite cites equivalence evidence \
                 (I013)"
            ),
        ));
    }
    let before = graph.source();
    let mut next = transform(before, request)?;
    next.applied_rewrites.push(AppliedRewrite {
        rewrite: request.rewrite(),
        equivalence_evidence_ref: equivalence_evidence_ref.to_string(),
    });
    preserved(before, &next)?;
    compile(&next, graph.registry_projection_ref())
}

/// Every site where a rewrite applies, in a fixed order: by rewrite name in
/// schema order, then by node position. Fusion and batching sites are
/// structural: whether a replacement capability exists is the caller's
/// knowledge. Batching sites are listed as pairs; a larger batch is requested
/// directly. Nothing is applied.
pub fn sites(graph: &CompiledPathway) -> Vec<RewriteSite> {
    let s = graph.source();
    let ids: Vec<&str> = s.nodes.iter().map(|n| n.node_id.as_str()).collect();
    let mut out = Vec::new();
    for id in &ids {
        if folded_values(s, id).is_ok() {
            out.push(RewriteSite::ConstantFolding {
                node: id.to_string(),
            });
        }
    }
    // One site per unordered pair: the earlier node stays unless only the
    // other order is allowed (the entry node is never the one merged).
    for (i, first) in ids.iter().enumerate() {
        for second in &ids[i + 1..] {
            let pair = [(first, second), (second, first)]
                .into_iter()
                .find(|(keep, merge)| common(s, keep, merge).is_ok());
            if let Some((keep, merge)) = pair {
                out.push(RewriteSite::Cse {
                    keep: keep.to_string(),
                    merge: merge.to_string(),
                });
            }
        }
    }
    for id in &ids {
        if dead(s, id).is_ok() {
            out.push(RewriteSite::DeadNodeElimination {
                node: id.to_string(),
            });
        }
    }
    for producer in &ids {
        for consumer in &ids {
            if fusible(s, producer, consumer).is_ok() {
                out.push(RewriteSite::Fusion {
                    producer: producer.to_string(),
                    consumer: consumer.to_string(),
                });
            }
        }
    }
    for (i, first) in ids.iter().enumerate() {
        for second in &ids[i + 1..] {
            let nodes = vec![first.to_string(), second.to_string()];
            if batchable(s, &nodes).is_ok() {
                out.push(RewriteSite::Batching { nodes });
            }
        }
    }
    for id in &ids {
        if memoizable(s, id).is_ok() {
            out.push(RewriteSite::Memoization {
                node: id.to_string(),
            });
        }
    }
    out
}

fn transform(s: &PathwaySource, request: &RewriteRequest) -> Result<PathwaySource> {
    match request {
        RewriteRequest::ConstantFolding { node } => fold(s, node),
        RewriteRequest::Cse { keep, merge } => merge_common(s, keep, merge),
        RewriteRequest::DeadNodeElimination { node } => drop_dead(s, node),
        RewriteRequest::Memoization { node } => memoize(s, node),
        RewriteRequest::Fusion {
            producer,
            consumer,
            replacement_capability_ref,
        } => fuse(s, producer, consumer, replacement_capability_ref),
        RewriteRequest::Batching {
            nodes,
            replacement_capability_ref,
        } => batch(s, nodes, replacement_capability_ref),
    }
}

/// I027, checked on the result whatever the rewrite: the effect multiset, the
/// obligations and the audit records are those of the source, and so are the
/// pathway's input and output types.
fn preserved(before: &PathwaySource, after: &PathwaySource) -> Result<()> {
    if before.effects() != after.effects() {
        return Err(refuse(
            "effects",
            "the rewrite would change the effect multiset (I027)",
        ));
    }
    if before.obligations() != after.obligations() {
        return Err(refuse(
            "obligations",
            "the rewrite would change the obligations (I027)",
        ));
    }
    if before.audit_records() != after.audit_records() {
        return Err(refuse(
            "audit_records",
            "the rewrite would change the audit records (I027)",
        ));
    }
    if before.input_types() != after.input_types() || before.output_types() != after.output_types()
    {
        return Err(refuse(
            "signature",
            "the rewrite would change the pathway's input or output types",
        ));
    }
    Ok(())
}

/// The node, if a rewrite may remove, merge or skip it (I027).
fn eligible<'a>(s: &'a PathwaySource, id: &str) -> Result<&'a SourceNode> {
    let node = s
        .node(id)
        .ok_or_else(|| refuse(id, "names no node of the source"))?;
    if node.effect != Effect::Pure {
        return Err(refuse(
            format!("{id}.effect"),
            format!(
                "the node is {}; the rewrite would remove, merge or skip an effect (I027)",
                node.effect
            ),
        ));
    }
    if node.determinism != NodeDeterminism::Deterministic {
        return Err(refuse(
            format!("{id}.determinism"),
            format!(
                "the node is {}; stochastic and stateful nodes are not interchangeable (I027)",
                node.determinism
            ),
        ));
    }
    if !node.obligation_refs.is_empty() {
        return Err(refuse(
            format!("{id}.obligation_refs"),
            "the node discharges a mandatory obligation (I027)",
        ));
    }
    if !node.audit_record_refs.is_empty() {
        return Err(refuse(
            format!("{id}.audit_record_refs"),
            "the node emits an audit record (I027)",
        ));
    }
    if node.loop_head || on_cycle(s, id) {
        return Err(refuse(
            format!("{id}.loop_head"),
            "the node is a loop head or lies on a cycle; rewrites apply outside loops only",
        ));
    }
    Ok(node)
}

/// A node that is removed outright: never the entry, never a cancellation
/// point (the pathway would lose a place where cancellation is observed).
fn removable(s: &PathwaySource, id: &str, node: &SourceNode) -> Result<()> {
    if s.entry == id {
        return Err(refuse(id, "the entry node stays in the pathway"));
    }
    if node.cancellation_point {
        return Err(refuse(
            format!("{id}.cancellation_point"),
            "the node is a cancellation point; removing it would remove a cancellation boundary",
        ));
    }
    Ok(())
}

fn not_declared_output(s: &PathwaySource, id: &str) -> Result<()> {
    if s.outputs.iter().any(|o| o.node == id) {
        return Err(refuse(
            "outputs",
            format!("an output port of {id:?} is a declared output of the pathway"),
        ));
    }
    Ok(())
}

fn replacement(capability_ref: &str) -> Result<()> {
    if CapabilityRevision::parse(capability_ref).is_none() {
        return Err(refuse(
            "replacement_capability_ref",
            format!("{capability_ref:?} is not a capability revision identity <id>@<revision>"),
        ));
    }
    Ok(())
}

// ------------------------------------------------------- constant folding

/// The values a foldable node produces, one per output port.
fn folded_values(s: &PathwaySource, id: &str) -> Result<Vec<Value>> {
    let node = eligible(s, id)?;
    removable(s, id, node)?;
    let op = ops::operation(&node.capability_ref).ok_or_else(|| {
        refuse(
            format!("{id}.capability_ref"),
            format!(
                "{:?} is not a built-in operation; this build resolves no capability registry \
                 and cannot evaluate it (FI-91)",
                node.capability_ref
            ),
        )
    })?;
    let mut constants = Vec::with_capacity(node.inputs.len());
    for (p, input) in node.inputs.iter().enumerate() {
        match &input.constant {
            Some(c) => constants.push(c.clone()),
            None => {
                return Err(refuse(
                    format!("{id}.inputs[{p}]"),
                    "the input is not pinned to a constant",
                ))
            }
        }
    }
    not_declared_output(s, id)?;
    let mut consumed = false;
    for edge in outgoing(s, id) {
        consumed = true;
        if edge.condition_ref.is_some() {
            return Err(refuse(
                format!("{id}.outputs[{}]", edge.from.port),
                "a conditional edge leaves the node; folding would drop its predicate",
            ));
        }
    }
    if !consumed {
        return Err(refuse(
            id,
            "no node consumes the result, so there is nothing to fold into; \
             dead_node_elimination removes such a node",
        ));
    }
    let values = op.apply(&constants).ok_or_else(|| {
        refuse(
            format!("{id}.inputs"),
            "the pinned constants are not values of the operation's input types",
        )
    })?;
    if values.len() != node.outputs.len() {
        return Err(refuse(
            format!("{id}.outputs"),
            "the node's outputs are not the operation's",
        ));
    }
    Ok(values)
}

fn fold(s: &PathwaySource, id: &str) -> Result<PathwaySource> {
    let values = folded_values(s, id)?;
    let mut next = s.clone();
    for edge in outgoing(s, id) {
        let port = next
            .nodes
            .iter_mut()
            .find(|n| n.node_id == edge.to.node)
            .and_then(|n| n.inputs.get_mut(edge.to.port))
            .ok_or_else(|| refuse(id, "an edge of the source is dangling"))?;
        port.constant = Some(values[edge.from.port].clone());
    }
    next.edges.retain(|e| e.from.node != id);
    next.nodes.retain(|n| n.node_id != id);
    Ok(next)
}

// -------------------------------------------------------------------- CSE

fn common(s: &PathwaySource, keep: &str, merge: &str) -> Result<()> {
    if keep == merge {
        return Err(refuse("merge", "names the same node as keep"));
    }
    let k = eligible(s, keep)?;
    let m = eligible(s, merge)?;
    if s.entry == merge {
        return Err(refuse(
            "merge",
            "the entry node stays in the pathway; name it as keep",
        ));
    }
    if k.capability_ref != m.capability_ref {
        return Err(refuse(
            "merge",
            format!(
                "the nodes name different capabilities: {:?} and {:?}",
                k.capability_ref, m.capability_ref
            ),
        ));
    }
    if k.max_iterations != m.max_iterations {
        return Err(refuse("merge", "the nodes declare different bounds"));
    }
    if m.cancellation_point && !k.cancellation_point {
        return Err(refuse(
            format!("{merge}.cancellation_point"),
            "the merged node is a cancellation point and the kept node is not; \
             a cancellation boundary would be lost",
        ));
    }
    if k.outputs != m.outputs || k.inputs.len() != m.inputs.len() {
        return Err(refuse("merge", "the nodes declare different ports"));
    }
    for (p, (a, b)) in k.inputs.iter().zip(&m.inputs).enumerate() {
        let identical = a.type_ref == b.type_ref
            && match (&a.constant, &b.constant) {
                (Some(x), Some(y)) => x == y,
                (None, None) => match (feed(s, keep, p), feed(s, merge, p)) {
                    (Some(x), Some(y)) => x.from == y.from && x.condition_ref == y.condition_ref,
                    // A free port is a pathway input of the entry node; the
                    // other node has no such input.
                    _ => false,
                },
                _ => false,
            };
        if !identical {
            return Err(refuse(
                format!("{merge}.inputs[{p}]"),
                format!("{keep:?} and {merge:?} do not receive identical input on this port"),
            ));
        }
    }
    Ok(())
}

fn merge_common(s: &PathwaySource, keep: &str, merge: &str) -> Result<PathwaySource> {
    common(s, keep, merge)?;
    let mut next = s.clone();
    next.edges.retain(|e| e.to.node != merge);
    for edge in &mut next.edges {
        if edge.from.node == merge {
            edge.from.node = keep.to_string();
        }
    }
    for output in &mut next.outputs {
        if output.node == merge {
            output.node = keep.to_string();
        }
    }
    next.nodes.retain(|n| n.node_id != merge);
    Ok(next)
}

// -------------------------------------------------- dead-node elimination

fn dead(s: &PathwaySource, id: &str) -> Result<()> {
    let node = eligible(s, id)?;
    removable(s, id, node)?;
    if let Some(edge) = outgoing(s, id).next() {
        return Err(refuse(
            id,
            format!(
                "{:?} consumes its result; a dependency would be lost",
                edge.to.node
            ),
        ));
    }
    not_declared_output(s, id)
}

fn drop_dead(s: &PathwaySource, id: &str) -> Result<PathwaySource> {
    dead(s, id)?;
    let mut next = s.clone();
    next.edges.retain(|e| e.to.node != id);
    next.nodes.retain(|n| n.node_id != id);
    Ok(next)
}

// ------------------------------------------------------------ memoization

fn memoizable(s: &PathwaySource, id: &str) -> Result<()> {
    let node = eligible(s, id)?;
    if node.memoized {
        return Err(refuse(
            format!("{id}.memoized"),
            "the node is already memoized",
        ));
    }
    Ok(())
}

fn memoize(s: &PathwaySource, id: &str) -> Result<PathwaySource> {
    memoizable(s, id)?;
    let mut next = s.clone();
    for node in &mut next.nodes {
        if node.node_id == id {
            node.memoized = true;
        }
    }
    Ok(next)
}

// ----------------------------------------------------------------- fusion

/// What fusing a producer into its consumer needs: the fused bound and the
/// consumer's input ports the producer did not feed.
struct FusionPlan {
    bound: u64,
    kept: Vec<usize>,
}

fn fusible(s: &PathwaySource, producer: &str, consumer: &str) -> Result<FusionPlan> {
    if producer == consumer {
        return Err(refuse("consumer", "names the same node as producer"));
    }
    let a = eligible(s, producer)?;
    let b = eligible(s, consumer)?;
    for (id, node) in [(producer, a), (consumer, b)] {
        if node.cancellation_point {
            return Err(refuse(
                format!("{id}.cancellation_point"),
                "the node is a cancellation point; fusion would remove a cancellation boundary",
            ));
        }
    }
    let leaving: Vec<&SourceEdge> = outgoing(s, producer).collect();
    if !leaving.iter().any(|e| e.to.node == consumer) {
        return Err(refuse(
            "consumer",
            format!("{consumer:?} does not consume the result of {producer:?}"),
        ));
    }
    if let Some(other) = leaving.iter().find(|e| e.to.node != consumer) {
        return Err(refuse(
            "producer",
            format!(
                "{:?} also consumes the intermediate result; fusion would lose it",
                other.to.node
            ),
        ));
    }
    not_declared_output(s, producer)?;
    if leaving.iter().any(|e| e.condition_ref.is_some()) {
        return Err(refuse(
            "producer",
            "a conditional edge joins the two nodes; fusion would drop its predicate",
        ));
    }
    let bound = a
        .max_iterations
        .zip(b.max_iterations)
        .and_then(|(x, y)| x.checked_add(y))
        .filter(|sum| *sum <= MAX_BOUND)
        .ok_or_else(|| {
            refuse(
                "max_iterations",
                format!("the sum of the two bounds exceeds {MAX_BOUND}"),
            )
        })?;
    let kept = (0..b.inputs.len())
        .filter(|port| !feed(s, consumer, *port).is_some_and(|e| e.from.node == producer))
        .collect();
    Ok(FusionPlan { bound, kept })
}

fn fuse(
    s: &PathwaySource,
    producer: &str,
    consumer: &str,
    replacement_capability_ref: &str,
) -> Result<PathwaySource> {
    let plan = fusible(s, producer, consumer)?;
    replacement(replacement_capability_ref)?;
    let (Some(a), Some(b)) = (s.node(producer), s.node(consumer)) else {
        return Err(refuse("producer", "names no node of the source"));
    };
    let mut inputs = a.inputs.clone();
    inputs.extend(plan.kept.iter().map(|port| b.inputs[*port].clone()));
    let fused = SourceNode {
        node_id: consumer.to_string(),
        capability_ref: replacement_capability_ref.to_string(),
        inputs,
        outputs: b.outputs.clone(),
        effect: Effect::Pure,
        determinism: NodeDeterminism::Deterministic,
        max_iterations: Some(plan.bound),
        loop_head: false,
        cancellation_point: false,
        audit_record_refs: Vec::new(),
        obligation_refs: Vec::new(),
        memoized: false,
    };
    let mut next = s.clone();
    // Every edge that leaves the producer enters the consumer: all go.
    next.edges.retain(|e| e.from.node != producer);
    for edge in &mut next.edges {
        if edge.to.node == producer {
            edge.to.node = consumer.to_string();
        } else if edge.to.node == consumer {
            let rank = plan
                .kept
                .iter()
                .position(|port| *port == edge.to.port)
                .ok_or_else(|| refuse("consumer", "an edge enters a port that was dropped"))?;
            edge.to.port = a.inputs.len() + rank;
        }
    }
    next.nodes.retain(|n| n.node_id != producer);
    for node in &mut next.nodes {
        if node.node_id == consumer {
            *node = fused.clone();
        }
    }
    if next.entry == producer {
        next.entry = consumer.to_string();
    }
    Ok(next)
}

// --------------------------------------------------------------- batching

fn batchable(s: &PathwaySource, ids: &[String]) -> Result<()> {
    if ids.len() < 2 {
        return Err(refuse("nodes", "a batch has at least two calls"));
    }
    if let Some(dup) = ids
        .iter()
        .enumerate()
        .find(|(i, id)| ids[..*i].contains(*id))
    {
        return Err(refuse("nodes", format!("{:?} is listed twice", dup.1)));
    }
    let mut members = Vec::with_capacity(ids.len());
    for id in ids {
        members.push(eligible(s, id)?);
    }
    let first = members[0];
    for member in &members[1..] {
        let compatible = member.capability_ref == first.capability_ref
            && member.inputs.len() == first.inputs.len()
            && member
                .inputs
                .iter()
                .zip(&first.inputs)
                .all(|(x, y)| x.type_ref == y.type_ref)
            && member.outputs == first.outputs
            && member.max_iterations == first.max_iterations
            && member.cancellation_point == first.cancellation_point;
        if !compatible {
            return Err(refuse(
                "nodes",
                format!(
                    "{:?} and {:?} are not compatible calls: capability, ports, bound and \
                     cancellation point must agree",
                    first.node_id, member.node_id
                ),
            ));
        }
    }
    for (i, x) in ids.iter().enumerate() {
        for y in &ids[i + 1..] {
            if reaches(s, x, y) || reaches(s, y, x) {
                return Err(refuse(
                    "nodes",
                    format!("{x:?} and {y:?} depend on each other; batched calls are independent"),
                ));
            }
        }
    }
    let touches = |e: &SourceEdge| ids.contains(&e.from.node) || ids.contains(&e.to.node);
    if s.edges
        .iter()
        .any(|e| e.condition_ref.is_some() && touches(e))
    {
        return Err(refuse(
            "nodes",
            "a conditional edge touches a batched call; per-request isolation would be lost",
        ));
    }
    Ok(())
}

fn batch(
    s: &PathwaySource,
    ids: &[String],
    replacement_capability_ref: &str,
) -> Result<PathwaySource> {
    batchable(s, ids)?;
    replacement(replacement_capability_ref)?;
    let members: Vec<&SourceNode> = ids.iter().filter_map(|id| s.node(id)).collect();
    let first = members[0];
    let (width_in, width_out) = (first.inputs.len(), first.outputs.len());
    let batched = SourceNode {
        node_id: first.node_id.clone(),
        capability_ref: replacement_capability_ref.to_string(),
        inputs: members
            .iter()
            .flat_map(|m| m.inputs.iter().cloned())
            .collect(),
        outputs: members
            .iter()
            .flat_map(|m| m.outputs.iter().cloned())
            .collect(),
        effect: Effect::Pure,
        determinism: NodeDeterminism::Deterministic,
        max_iterations: first.max_iterations,
        loop_head: false,
        cancellation_point: first.cancellation_point,
        audit_record_refs: Vec::new(),
        obligation_refs: Vec::new(),
        memoized: false,
    };
    let slot = |id: &str| ids.iter().position(|x| x == id);
    let mut next = s.clone();
    for edge in &mut next.edges {
        if let Some(i) = slot(&edge.from.node) {
            edge.from = PortRef::new(first.node_id.clone(), i * width_out + edge.from.port);
        }
        if let Some(i) = slot(&edge.to.node) {
            edge.to = PortRef::new(first.node_id.clone(), i * width_in + edge.to.port);
        }
    }
    for output in &mut next.outputs {
        if let Some(i) = slot(&output.node) {
            *output = PortRef::new(first.node_id.clone(), i * width_out + output.port);
        }
    }
    if slot(&next.entry).is_some() {
        next.entry = first.node_id.clone();
    }
    next.nodes
        .retain(|n| slot(&n.node_id).is_none_or(|i| i == 0));
    for node in &mut next.nodes {
        if node.node_id == first.node_id {
            *node = batched.clone();
        }
    }
    Ok(next)
}
