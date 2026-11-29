//! `PathwayGraph` (`pathway-graph.schema.json`).

use serde_json::Value;

use super::common::Fallback;
use super::ids::CapabilityRevision;
use super::walk::{is_artifact_id, str_enum, ArrayRule, Obj, Out};
use super::{Contract, ContractKind};
use crate::error::{ForgeError, Result};

const K: &str = "pathway-graph";
/// The `schema` constant of a pathway graph.
pub const SCHEMA_TAG: &str = "forge.intel.pathway/1";

str_enum! {
    /// The effect a node declares.
    Effect {
        Pure => "pure",
        ReadOnly => "read_only",
        Effectful => "effectful",
    }
}

str_enum! {
    /// A rewrite recorded in `applied_rewrites`.
    Rewrite {
        ConstantFolding => "constant_folding",
        PartialEvaluation => "partial_evaluation",
        Cse => "cse",
        DeadNodeElimination => "dead_node_elimination",
        Fusion => "fusion",
        Batching => "batching",
        Memoization => "memoization",
    }
}

/// One node: a capability revision with a bound.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathwayNode {
    pub node_id: String,
    /// `<id>@<revision>` at the semantic layer.
    pub capability_ref: String,
    pub effect: Effect,
    pub deterministic: Option<bool>,
    /// At least 1 (I012).
    pub max_iterations: u64,
    pub cancellation_point: bool,
}

/// One typed edge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathwayEdge {
    pub from: String,
    pub to: String,
    pub type_ref: String,
    pub condition_ref: Option<String>,
}

/// One applied rewrite with the evidence that it preserves meaning (I013).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppliedRewrite {
    pub rewrite: Rewrite,
    pub equivalence_evidence_ref: String,
}

/// A typed composition of capability revisions. Candidate only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathwayGraph {
    /// `^[a-z][a-z0-9_.-]{0,127}$`
    pub id: String,
    pub revision: String,
    /// At least one.
    pub nodes: Vec<PathwayNode>,
    pub edges: Vec<PathwayEdge>,
    pub entry: String,
    pub fallback: Fallback,
    /// At least one (I013).
    pub verification_obligation_refs: Vec<String>,
    pub applied_rewrites: Option<Vec<AppliedRewrite>>,
    pub provenance_ref: String,
}

impl PathwayGraph {
    /// The node with this id, if any.
    pub fn node(&self, node_id: &str) -> Option<&PathwayNode> {
        self.nodes.iter().find(|n| n.node_id == node_id)
    }
}

fn require_capability(path: String, s: &str) -> Result<()> {
    match CapabilityRevision::parse(s) {
        Some(_) => Ok(()),
        None => Err(ForgeError::semantic(
            K,
            path,
            format!("{s:?} is not a capability revision identity <id>@<revision>"),
        )),
    }
}

impl Contract for PathwayGraph {
    const KIND: ContractKind = ContractKind::PathwayGraph;

    fn from_value(value: &Value) -> Result<Self> {
        let mut o = Obj::new(K, "$", value)?;
        o.const_str("schema", SCHEMA_TAG)?;
        let id = o.pattern("id", is_artifact_id, "^[a-z][a-z0-9_.-]{0,127}$")?;
        let revision = o.string("revision", 1)?;
        let mut nodes = Vec::new();
        for (path, item) in o.array("nodes", 1)? {
            let mut n = Obj::new(K, path, item)?;
            nodes.push(PathwayNode {
                node_id: n.string("node_id", 1)?,
                capability_ref: n.string("capability_ref", 1)?,
                effect: n.enumeration("effect")?,
                deterministic: n.boolean_opt("deterministic")?,
                max_iterations: n.uint("max_iterations", 1)?,
                cancellation_point: n.boolean("cancellation_point")?,
            });
            n.finish()?;
        }
        let mut edges = Vec::new();
        for (path, item) in o.array("edges", 0)? {
            let mut e = Obj::new(K, path, item)?;
            edges.push(PathwayEdge {
                from: e.string("from", 1)?,
                to: e.string("to", 1)?,
                type_ref: e.string("type_ref", 1)?,
                condition_ref: e.string_opt("condition_ref", 0)?,
            });
            e.finish()?;
        }
        let entry = o.string("entry", 1)?;
        let fallback = Fallback::from_value(K, o.at("fallback"), o.req("fallback")?)?;
        let verification_obligation_refs =
            o.strings("verification_obligation_refs", ArrayRule::NON_EMPTY)?;
        let applied_rewrites = match o.opt("applied_rewrites") {
            None => None,
            Some(v) => {
                let mut out = Vec::new();
                for (path, item) in super::walk::array(K, &o.at("applied_rewrites"), v, 0)? {
                    let mut r = Obj::new(K, path, item)?;
                    out.push(AppliedRewrite {
                        rewrite: r.enumeration("rewrite")?,
                        equivalence_evidence_ref: r.string("equivalence_evidence_ref", 1)?,
                    });
                    r.finish()?;
                }
                Some(out)
            }
        };
        let out = PathwayGraph {
            id,
            revision,
            nodes,
            edges,
            entry,
            fallback,
            verification_obligation_refs,
            applied_rewrites,
            provenance_ref: o.string("provenance_ref", 1)?,
        };
        o.finish()?;
        Ok(out)
    }

    fn to_value(&self) -> Value {
        let nodes: Vec<Value> = self
            .nodes
            .iter()
            .map(|n| {
                Out::new()
                    .put("node_id", n.node_id.as_str())
                    .put("capability_ref", n.capability_ref.as_str())
                    .put("effect", n.effect)
                    .opt("deterministic", n.deterministic)
                    .put("max_iterations", n.max_iterations)
                    .put("cancellation_point", n.cancellation_point)
                    .done()
            })
            .collect();
        let edges: Vec<Value> = self
            .edges
            .iter()
            .map(|e| {
                Out::new()
                    .put("from", e.from.as_str())
                    .put("to", e.to.as_str())
                    .put("type_ref", e.type_ref.as_str())
                    .opt("condition_ref", e.condition_ref.as_deref())
                    .done()
            })
            .collect();
        let rewrites = self.applied_rewrites.as_ref().map(|list| {
            list.iter()
                .map(|r| {
                    Out::new()
                        .put("rewrite", r.rewrite)
                        .put(
                            "equivalence_evidence_ref",
                            r.equivalence_evidence_ref.as_str(),
                        )
                        .done()
                })
                .collect::<Vec<Value>>()
        });
        Out::new()
            .put("schema", SCHEMA_TAG)
            .put("id", self.id.as_str())
            .put("revision", self.revision.as_str())
            .put("nodes", nodes)
            .put("edges", edges)
            .put("entry", self.entry.as_str())
            .put("fallback", self.fallback.to_value())
            .put(
                "verification_obligation_refs",
                self.verification_obligation_refs.clone(),
            )
            .opt("applied_rewrites", rewrites)
            .put("provenance_ref", self.provenance_ref.as_str())
            .done()
    }

    /// Node ids are unique; `entry` and both ends of every edge name a node
    /// (the schema accepts dangling ones); every `capability_ref`, the
    /// fallback's included, is a capability revision identity
    /// `<id>@<revision>`, never a mutable name.
    fn check(&self) -> Result<()> {
        for (n, node) in self.nodes.iter().enumerate() {
            if self.nodes[..n].iter().any(|e| e.node_id == node.node_id) {
                return Err(ForgeError::semantic(
                    K,
                    format!("$.nodes[{n}].node_id"),
                    format!("duplicate node id {:?}", node.node_id),
                ));
            }
            require_capability(format!("$.nodes[{n}].capability_ref"), &node.capability_ref)?;
        }
        if self.node(&self.entry).is_none() {
            return Err(ForgeError::semantic(
                K,
                "$.entry",
                format!("{:?} names no node", self.entry),
            ));
        }
        for (n, edge) in self.edges.iter().enumerate() {
            for (end, id) in [("from", &edge.from), ("to", &edge.to)] {
                if self.node(id).is_none() {
                    return Err(ForgeError::semantic(
                        K,
                        format!("$.edges[{n}].{end}"),
                        format!("{id:?} names no node"),
                    ));
                }
            }
        }
        if let Fallback::Capability { capability_ref } = &self.fallback {
            require_capability("$.fallback.capability_ref".to_string(), capability_ref)?;
        }
        Ok(())
    }
}
