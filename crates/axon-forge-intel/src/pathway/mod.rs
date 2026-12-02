//! Pathway graph compiler and pure rewrites (FI-8).
//!
//! [`compile`] checks a [`PathwaySource`] and emits the PKG [`PathwayGraph`]
//! projection; [`rewrite`] applies one rewrite to a compiled source and
//! records the equivalence evidence the caller cites. Both produce candidates
//! only: nothing here runs a pathway, resolves a capability or decides that a
//! composition is correct.
//!
//! # The source model
//!
//! A node has typed input and output ports. An input port has exactly one
//! source: a pinned constant, one edge from an output port, or, on the entry
//! node only, the pathway's own input. The pathway's inputs are therefore the
//! entry node's free input ports in port order, and its results are the
//! declared `outputs`.
//!
//! # What `compile` checks
//!
//! * every edge's type equals the type of the output port it leaves and of the
//!   input port it enters;
//! * every node declares an iteration bound of at least 1 (I012);
//! * a cycle is legal only through a node that declares itself the loop head;
//! * the entry names a node and a capability fallback names a capability
//!   revision (I012);
//! * at least one verification obligation is present, and every applied
//!   rewrite cites a canonical evidence reference (I013);
//! * a node that names a built-in operation ([`ops`]) has that operation's
//!   port signature.
//!
//! The registry projection reference is carried, not resolved: no capability
//! registry exists in this build (spec row FI-91).
//!
//! # What a rewrite may touch
//!
//! Only nodes that are `pure`, `deterministic`, carry no audit record and no
//! obligation, and lie on no cycle. A request that names any other node is
//! refused, so no rewrite removes an effect, a mandatory obligation or an
//! audit record, or merges stochastic or stateful nodes (I027). After each
//! rewrite the effect multiset, the obligations, the audit records and the
//! pathway's input and output types are compared with those before it, and the
//! result is compiled again.

mod check;
pub mod exec;
pub mod ops;
mod rewrite;
mod source;
pub mod ws_lower;

pub use exec::{
    execute_pathway, execute_pathway_arena, ArenaSlot, CapabilityDispatcher, CompositionState,
    DispatchError, MemoCache, PathwayRunContext, PathwayRunResult, TableDispatcher, TypedArena,
};
pub use ws_lower::{
    eval_weight_space_batch, lower_pathway_to_weight_space, lower_piecewise_to_weight_space,
    PiecewiseReflex,
};
pub use rewrite::{rewrite, sites, RewriteRequest, RewriteSite};
pub use source::{
    InputPort, NodeDeterminism, PathwaySource, PortRef, SourceEdge, SourceNode, SOURCE_SCHEMA_TAG,
};

use serde_json::Value;

use crate::contracts::walk::Out;
use crate::contracts::{Contract, PathwayEdge, PathwayGraph, PathwayNode};
use crate::error::{ForgeError, Result};

/// A source that passed every check of [`compile`], with its projection. The
/// only way to obtain one is [`compile`] or [`rewrite`], so a rewrite never
/// sees an unchecked source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledPathway {
    source: PathwaySource,
    registry_projection_ref: String,
    graph: PathwayGraph,
}

impl CompiledPathway {
    /// The checked source.
    pub fn source(&self) -> &PathwaySource {
        &self.source
    }

    /// The PKG projection. It passes both contract layers.
    pub fn graph(&self) -> &PathwayGraph {
        &self.graph
    }

    /// The registry projection reference the caller supplied, unresolved.
    pub fn registry_projection_ref(&self) -> &str {
        &self.registry_projection_ref
    }

    /// The source reference: `cl22` of the source's canonical bytes.
    pub fn source_ref(&self) -> Result<String> {
        self.source.source_ref()
    }

    /// The JSON form, the output of `forge-intel pathway compile` and
    /// `pathway rewrite`: the PKG `graph`, the checked `source` it projects,
    /// the `source_ref` and the `registry_projection_ref` as supplied.
    pub fn to_value(&self) -> Result<Value> {
        Ok(Out::new()
            .put("graph", self.graph.to_value())
            .put("registry_projection_ref", self.registry_projection_ref())
            .put("source", self.source.to_value())
            .put("source_ref", self.source_ref()?)
            .done())
    }
}

/// Checks a source and emits its [`PathwayGraph`] projection.
///
/// Refuses, with the offending field named, a source that breaks a rule
/// listed in the module documentation, and an empty registry projection
/// reference.
pub fn compile(
    graph_source: &PathwaySource,
    registry_projection_ref: &str,
) -> Result<CompiledPathway> {
    if registry_projection_ref.is_empty() {
        return Err(ForgeError::refused(
            "pathway.compile",
            "registry_projection_ref",
            "the registry projection reference is empty",
        ));
    }
    check::check_source(graph_source)?;
    let graph = project(graph_source);
    // The projection is a PKG contract: both layers hold before it leaves.
    graph.check()?;
    graph.canonical_bytes()?;
    Ok(CompiledPathway {
        source: graph_source.clone(),
        registry_projection_ref: registry_projection_ref.to_string(),
        graph,
    })
}

/// The PKG form of a checked source. Ports are dropped: several port-level
/// edges that agree on both nodes, the type and the predicate become one
/// edge.
fn project(s: &PathwaySource) -> PathwayGraph {
    let nodes = s
        .nodes
        .iter()
        .map(|n| PathwayNode {
            node_id: n.node_id.clone(),
            capability_ref: n.capability_ref.clone(),
            effect: n.effect,
            deterministic: Some(n.determinism == NodeDeterminism::Deterministic),
            // `check_source` refused a node without a bound.
            max_iterations: n.max_iterations.unwrap_or(1),
            cancellation_point: n.cancellation_point,
        })
        .collect();
    let mut edges: Vec<PathwayEdge> = Vec::new();
    for e in &s.edges {
        let edge = PathwayEdge {
            from: e.from.node.clone(),
            to: e.to.node.clone(),
            type_ref: e.type_ref.clone(),
            condition_ref: e.condition_ref.clone(),
        };
        if !edges.contains(&edge) {
            edges.push(edge);
        }
    }
    PathwayGraph {
        id: s.id.clone(),
        revision: s.revision.clone(),
        nodes,
        edges,
        entry: s.entry.clone(),
        fallback: s.fallback.clone(),
        verification_obligation_refs: s.verification_obligation_refs.clone(),
        applied_rewrites: (!s.applied_rewrites.is_empty()).then(|| s.applied_rewrites.clone()),
        provenance_ref: s.provenance_ref.clone(),
    }
}
