//! The source checks `compile` runs, and the graph questions the rewrites ask.

use crate::contracts::{is_artifact_id, is_ref, CapabilityRevision, Effect, Fallback, Rewrite};
use crate::error::{ForgeError, Result};

use super::ops;
use super::source::{NodeDeterminism, PathwaySource, SourceEdge};

const OP: &str = "pathway.compile";

/// The largest iteration bound: the largest integer of the canonical profile
/// (2^53 - 1). A larger one could not be written into the projection.
pub(crate) const MAX_BOUND: u64 = (1 << 53) - 1;

fn refuse(field: impl Into<String>, reason: impl Into<String>) -> ForgeError {
    ForgeError::refused(OP, field, reason)
}

fn first_duplicate(items: &[String]) -> Option<&String> {
    items
        .iter()
        .enumerate()
        .find(|(i, item)| items[..*i].contains(item))
        .map(|(_, item)| item)
}

/// Every rule of FI-8 on a source. The first broken rule is the refusal.
pub(crate) fn check_source(s: &PathwaySource) -> Result<()> {
    if !is_artifact_id(&s.id) {
        return Err(refuse(
            "$.id",
            format!("{:?} does not match ^[a-z][a-z0-9_.-]{{0,127}}$", s.id),
        ));
    }
    if s.revision.is_empty() {
        return Err(refuse("$.revision", "the revision is empty"));
    }
    if s.provenance_ref.is_empty() {
        return Err(refuse("$.provenance_ref", "the provenance is empty"));
    }
    if s.nodes.is_empty() {
        return Err(refuse("$.nodes", "a pathway has at least one node"));
    }

    // Obligations are present (I013).
    if s.verification_obligation_refs.is_empty() {
        return Err(refuse(
            "$.verification_obligation_refs",
            "a pathway keeps at least one verification obligation (I013)",
        ));
    }
    if s.verification_obligation_refs.iter().any(String::is_empty) {
        return Err(refuse(
            "$.verification_obligation_refs",
            "an obligation reference is empty",
        ));
    }
    if let Some(dup) = first_duplicate(&s.verification_obligation_refs) {
        return Err(refuse(
            "$.verification_obligation_refs",
            format!("{dup:?} is listed twice"),
        ));
    }

    for (i, node) in s.nodes.iter().enumerate() {
        let at = |key: &str| format!("$.nodes[{i}].{key}");
        if node.node_id.is_empty() {
            return Err(refuse(at("node_id"), "the node id is empty"));
        }
        if s.nodes[..i].iter().any(|n| n.node_id == node.node_id) {
            return Err(refuse(
                at("node_id"),
                format!("duplicate node id {:?}", node.node_id),
            ));
        }
        if CapabilityRevision::parse(&node.capability_ref).is_none() {
            return Err(refuse(
                at("capability_ref"),
                format!(
                    "{:?} is not a capability revision identity <id>@<revision>",
                    node.capability_ref
                ),
            ));
        }
        // Every node has a bound (I012).
        match node.max_iterations {
            None => {
                return Err(refuse(
                    at("max_iterations"),
                    "the node declares no iteration bound (I012)",
                ))
            }
            Some(0) => {
                return Err(refuse(
                    at("max_iterations"),
                    "an iteration bound is at least 1 (I012)",
                ))
            }
            Some(bound) if bound > MAX_BOUND => {
                return Err(refuse(
                    at("max_iterations"),
                    format!(
                        "an iteration bound is at most {MAX_BOUND}, the largest integer a \
                         canonical document carries"
                    ),
                ))
            }
            Some(_) => {}
        }
        for (p, input) in node.inputs.iter().enumerate() {
            if input.type_ref.is_empty() {
                return Err(refuse(
                    format!("$.nodes[{i}].inputs[{p}].type_ref"),
                    "the port type is empty",
                ));
            }
            if let Some(constant) = &input.constant {
                let at = format!("$.nodes[{i}].inputs[{p}].constant");
                if constant.is_null() {
                    return Err(refuse(at, "a constant is not null"));
                }
                if let Err(e) = axon_canonical::canonical_bytes(constant) {
                    return Err(refuse(at, format!("not a canonical JSON value: {e}")));
                }
                if ops::conforms(&input.type_ref, constant) == Some(false) {
                    return Err(refuse(
                        at,
                        format!("{constant} is not a value of type {}", input.type_ref),
                    ));
                }
            }
        }
        if let Some(p) = node.outputs.iter().position(String::is_empty) {
            return Err(refuse(
                format!("$.nodes[{i}].outputs[{p}]"),
                "the port type is empty",
            ));
        }
        if let Some(op) = ops::operation(&node.capability_ref) {
            let inputs: Vec<&str> = node.inputs.iter().map(|p| p.type_ref.as_str()).collect();
            if inputs != op.inputs {
                return Err(refuse(
                    at("inputs"),
                    format!(
                        "{} takes ({}), the node declares ({})",
                        op.capability_ref,
                        op.inputs.join(", "),
                        inputs.join(", ")
                    ),
                ));
            }
            if node.outputs != op.outputs {
                return Err(refuse(
                    at("outputs"),
                    format!(
                        "{} returns ({}), the node declares ({})",
                        op.capability_ref,
                        op.outputs.join(", "),
                        node.outputs.join(", ")
                    ),
                ));
            }
        }
        if node.audit_record_refs.iter().any(String::is_empty) {
            return Err(refuse(
                at("audit_record_refs"),
                "an audit record reference is empty",
            ));
        }
        if let Some(dup) = first_duplicate(&node.audit_record_refs) {
            return Err(refuse(
                at("audit_record_refs"),
                format!("{dup:?} is listed twice"),
            ));
        }
        if let Some(dup) = first_duplicate(&node.obligation_refs) {
            return Err(refuse(
                at("obligation_refs"),
                format!("{dup:?} is listed twice"),
            ));
        }
        if let Some(unknown) = node
            .obligation_refs
            .iter()
            .find(|r| !s.verification_obligation_refs.contains(r))
        {
            return Err(refuse(
                at("obligation_refs"),
                format!("{unknown:?} is not one of the pathway's verification obligations"),
            ));
        }
        if node.memoized
            && !(node.effect == Effect::Pure
                && node.determinism == NodeDeterminism::Deterministic
                && node.audit_record_refs.is_empty()
                && node.obligation_refs.is_empty()
                && !node.loop_head)
        {
            return Err(refuse(
                at("memoized"),
                "only a pure deterministic node without audit records, obligations or a loop \
                 may be memoized (I027)",
            ));
        }
    }

    // Entry and fallback exist (I012).
    if s.node(&s.entry).is_none() {
        return Err(refuse("$.entry", format!("{:?} names no node", s.entry)));
    }
    if let Fallback::Capability { capability_ref } = &s.fallback {
        if CapabilityRevision::parse(capability_ref).is_none() {
            return Err(refuse(
                "$.fallback.capability_ref",
                format!("{capability_ref:?} is not a capability revision identity <id>@<revision>"),
            ));
        }
    }

    // Every edge's type equals both port types, and an input port has exactly
    // one source.
    for (j, edge) in s.edges.iter().enumerate() {
        let at = |key: &str| format!("$.edges[{j}].{key}");
        let Some(from) = s.node(&edge.from.node) else {
            return Err(refuse(
                at("from"),
                format!("{:?} names no node", edge.from.node),
            ));
        };
        let Some(to) = s.node(&edge.to.node) else {
            return Err(refuse(
                at("to"),
                format!("{:?} names no node", edge.to.node),
            ));
        };
        let Some(from_type) = from.outputs.get(edge.from.port) else {
            return Err(refuse(
                at("from"),
                format!("{:?} has no output port {}", edge.from.node, edge.from.port),
            ));
        };
        let Some(to_port) = to.inputs.get(edge.to.port) else {
            return Err(refuse(
                at("to"),
                format!("{:?} has no input port {}", edge.to.node, edge.to.port),
            ));
        };
        if edge.type_ref.is_empty() {
            return Err(refuse(at("type_ref"), "the edge type is empty"));
        }
        if &edge.type_ref != from_type {
            return Err(refuse(
                at("type_ref"),
                format!(
                    "the edge carries {:?}, output port {}.{} is {from_type:?}",
                    edge.type_ref, edge.from.node, edge.from.port
                ),
            ));
        }
        if edge.type_ref != to_port.type_ref {
            return Err(refuse(
                at("type_ref"),
                format!(
                    "the edge carries {:?}, input port {}.{} is {:?}",
                    edge.type_ref, edge.to.node, edge.to.port, to_port.type_ref
                ),
            ));
        }
        if to_port.constant.is_some() {
            return Err(refuse(
                at("to"),
                format!(
                    "input port {}.{} is pinned to a constant and takes no edge",
                    edge.to.node, edge.to.port
                ),
            ));
        }
        if s.edges[..j].iter().any(|e| e.to == edge.to) {
            return Err(refuse(
                at("to"),
                format!(
                    "input port {}.{} already has a source",
                    edge.to.node, edge.to.port
                ),
            ));
        }
        if edge.condition_ref.as_deref() == Some("") {
            return Err(refuse(at("condition_ref"), "the predicate is empty"));
        }
    }
    for (i, node) in s.nodes.iter().enumerate() {
        if node.node_id == s.entry {
            continue;
        }
        for (p, input) in node.inputs.iter().enumerate() {
            if input.constant.is_none() && feed(s, &node.node_id, p).is_none() {
                return Err(refuse(
                    format!("$.nodes[{i}].inputs[{p}]"),
                    "the input port has no source: only the entry node takes pathway inputs",
                ));
            }
        }
    }

    for (k, output) in s.outputs.iter().enumerate() {
        let known = s
            .node(&output.node)
            .is_some_and(|n| output.port < n.outputs.len());
        if !known {
            return Err(refuse(
                format!("$.outputs[{k}]"),
                format!("{}.{} names no output port", output.node, output.port),
            ));
        }
    }

    // A cycle is legal only through a node that declares itself the loop head
    // (its bound, which every node has, bounds the loop). So the graph without
    // its loop heads has no cycle.
    if let Some(node) = unbounded_cycle(s) {
        return Err(refuse(
            "$.edges",
            format!("node {node:?} lies on a cycle that passes through no loop head (I012)"),
        ));
    }

    // No node on any cycle (even a non-loop-head node inside a loop) may be memoized (I027).
    for (i, node) in s.nodes.iter().enumerate() {
        if node.memoized && on_cycle(s, &node.node_id) {
            return Err(refuse(
                format!("$.nodes[{i}].memoized"),
                "a node on a cycle may not be memoized (I027)",
            ));
        }
    }

    // Every rewrite cites equivalence evidence (I013).
    for (r, applied) in s.applied_rewrites.iter().enumerate() {
        if !is_ref(&applied.equivalence_evidence_ref) {
            return Err(refuse(
                format!("$.applied_rewrites[{r}].equivalence_evidence_ref"),
                format!(
                    "{:?} is not a canonical reference (cl22|acf1|sha256):<64 lowercase hex> (I013)",
                    applied.equivalence_evidence_ref
                ),
            ));
        }
    }
    let memoized = s.nodes.iter().filter(|n| n.memoized).count();
    let recorded = s
        .applied_rewrites
        .iter()
        .filter(|r| r.rewrite == Rewrite::Memoization)
        .count();
    if memoized > recorded {
        return Err(refuse(
            "$.applied_rewrites",
            format!(
                "{memoized} node(s) are memoized and {recorded} memoization rewrite(s) cite \
                 evidence (I013)"
            ),
        ));
    }
    Ok(())
}

/// The edge that feeds an input port, if any.
pub(crate) fn feed<'a>(s: &'a PathwaySource, node: &str, port: usize) -> Option<&'a SourceEdge> {
    s.edges
        .iter()
        .find(|e| e.to.node == node && e.to.port == port)
}

/// The edges that leave a node.
pub(crate) fn outgoing<'a>(
    s: &'a PathwaySource,
    node: &'a str,
) -> impl Iterator<Item = &'a SourceEdge> {
    s.edges.iter().filter(move |e| e.from.node == node)
}

/// Whether `to` is reachable from `from` over at least one edge, never
/// stepping onto a node `skip` rejects.
fn reaches_through(s: &PathwaySource, from: &str, to: &str, skip: &dyn Fn(&str) -> bool) -> bool {
    let mut seen: Vec<&str> = Vec::new();
    let mut stack: Vec<&str> = vec![from];
    while let Some(node) = stack.pop() {
        for edge in s.edges.iter().filter(|e| e.from.node == node) {
            let next = edge.to.node.as_str();
            if next == to {
                return true;
            }
            if !skip(next) && !seen.contains(&next) {
                seen.push(next);
                stack.push(next);
            }
        }
    }
    false
}

/// Whether `to` is reachable from `from` over at least one edge.
pub(crate) fn reaches(s: &PathwaySource, from: &str, to: &str) -> bool {
    reaches_through(s, from, to, &|_| false)
}

/// Whether a node lies on a cycle.
pub(crate) fn on_cycle(s: &PathwaySource, node: &str) -> bool {
    reaches(s, node, node)
}

/// A node on a cycle that passes through no loop head, if there is one.
fn unbounded_cycle(s: &PathwaySource) -> Option<&str> {
    let is_head = |id: &str| s.node(id).is_some_and(|n| n.loop_head);
    s.nodes
        .iter()
        .filter(|n| !n.loop_head)
        .map(|n| n.node_id.as_str())
        .find(|id| reaches_through(s, id, id, &is_head))
}
