//! `PathwaySource`: the compiler's input.
//!
//! The PKG `PathwayGraph` schema holds no port types, constants or outputs, so
//! the checks and rewrites of FI-8 have nothing to work on there. This
//! crate-local document carries what they need. It is not a PKG contract: it
//! has no schema file, and its `schema` tag is this crate's own.

use serde_json::Value;

use crate::contracts::walk::{str_enum, uint, ArrayRule, Obj, Out};
use crate::contracts::{AppliedRewrite, Effect, Fallback};
use crate::error::{ForgeError, Result};

pub(crate) const K: &str = "pathway-source";

/// The `schema` constant of a pathway source.
pub const SOURCE_SCHEMA_TAG: &str = "axon.forge-intel.pathway-source/1";

str_enum! {
    /// Whether two runs of a node on the same inputs give the same outputs.
    /// The three values are not interchangeable: only a `deterministic` node
    /// may be folded, merged, memoized, fused or batched.
    NodeDeterminism {
        Deterministic => "deterministic",
        Stochastic => "stochastic",
        Stateful => "stateful",
    }
}

/// One port of one node: an output port in [`SourceEdge::from`] and
/// [`PathwaySource::outputs`], an input port in [`SourceEdge::to`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PortRef {
    /// The node id.
    pub node: String,
    /// The zero-based port index.
    pub port: usize,
}

impl PortRef {
    /// A port reference.
    pub fn new(node: impl Into<String>, port: usize) -> PortRef {
        PortRef {
            node: node.into(),
            port,
        }
    }

    fn from_value(path: String, v: &Value) -> Result<PortRef> {
        let mut o = Obj::new(K, path, v)?;
        let node = o.string("node", 1)?;
        let at = o.at("port");
        let port = uint(K, &at, o.req("port")?, 0)?;
        let port = usize::try_from(port)
            .map_err(|_| ForgeError::schema(K, at, format!("port index {port} is too large")))?;
        o.finish()?;
        Ok(PortRef { node, port })
    }

    fn to_value(&self) -> Value {
        Out::new()
            .put("node", self.node.as_str())
            .put("port", self.port as u64)
            .done()
    }
}

/// One input port: its type and, when pinned, the constant it always
/// receives. A pinned port takes no edge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputPort {
    /// The port type, non-empty.
    pub type_ref: String,
    /// The pinned constant. Any strict JSON value except `null`.
    pub constant: Option<Value>,
}

impl InputPort {
    /// A port fed by an edge (or, on the entry node, by the pathway input).
    pub fn open(type_ref: impl Into<String>) -> InputPort {
        InputPort {
            type_ref: type_ref.into(),
            constant: None,
        }
    }

    /// A port pinned to a constant.
    pub fn pinned(type_ref: impl Into<String>, constant: impl Into<Value>) -> InputPort {
        InputPort {
            type_ref: type_ref.into(),
            constant: Some(constant.into()),
        }
    }
}

/// One node of a pathway source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceNode {
    /// The node id, unique in the source.
    pub node_id: String,
    /// The capability revision, `<id>@<revision>`.
    pub capability_ref: String,
    /// The input ports, in order.
    pub inputs: Vec<InputPort>,
    /// The output port types, in order.
    pub outputs: Vec<String>,
    /// The effect class.
    pub effect: Effect,
    /// The determinism class.
    pub determinism: NodeDeterminism,
    /// The iteration bound. `None` is a source that declares none; `compile`
    /// refuses it (I012).
    pub max_iterations: Option<u64>,
    /// Whether this node declares itself the head of a loop. A cycle is legal
    /// only through such a node; its `max_iterations` bounds the loop.
    pub loop_head: bool,
    /// Whether cancellation is observed at this node.
    pub cancellation_point: bool,
    /// Audit records this node emits. A node that carries one is never
    /// removed, merged or skipped by a rewrite (I027).
    pub audit_record_refs: Vec<String>,
    /// Verification obligations this node discharges; each is one of the
    /// source's `verification_obligation_refs`. A node that carries one is
    /// never removed, merged or skipped by a rewrite (I027).
    pub obligation_refs: Vec<String>,
    /// Whether the memoization rewrite was applied to this node.
    pub memoized: bool,
}

/// One typed edge from an output port to an input port.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceEdge {
    /// The producing output port.
    pub from: PortRef,
    /// The consuming input port.
    pub to: PortRef,
    /// The edge type; equal to both port types.
    pub type_ref: String,
    /// The predicate that guards a conditional edge.
    pub condition_ref: Option<String>,
}

/// The input of [`super::compile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathwaySource {
    /// `^[a-z][a-z0-9_.-]{0,127}$`
    pub id: String,
    /// The revision, non-empty.
    pub revision: String,
    /// The nodes, at least one.
    pub nodes: Vec<SourceNode>,
    /// The edges.
    pub edges: Vec<SourceEdge>,
    /// The declared outputs of the pathway, in order.
    pub outputs: Vec<PortRef>,
    /// The entry node. Its input ports that are neither pinned nor fed are
    /// the pathway's inputs, in port order.
    pub entry: String,
    /// What happens when the pathway does not apply.
    pub fallback: Fallback,
    /// The obligations the composed result must satisfy, at least one (I013).
    pub verification_obligation_refs: Vec<String>,
    /// The rewrites applied so far, each with its equivalence evidence.
    pub applied_rewrites: Vec<AppliedRewrite>,
    /// Where the source came from, non-empty.
    pub provenance_ref: String,
}

impl PathwaySource {
    /// A source from a strict-parsed value. The object is closed; every
    /// property is required except a node's `max_iterations`, an input port's
    /// `constant` and an edge's `condition_ref`. This is the shape only: the
    /// rules of FI-8 are checked by [`super::compile`].
    pub fn from_value(value: &Value) -> Result<Self> {
        let mut o = Obj::new(K, "$", value)?;
        o.const_str("schema", SOURCE_SCHEMA_TAG)?;
        let id = o.string("id", 0)?;
        let revision = o.string("revision", 0)?;
        let mut nodes = Vec::new();
        for (path, item) in o.array("nodes", 0)? {
            let mut n = Obj::new(K, path, item)?;
            let node_id = n.string("node_id", 0)?;
            let capability_ref = n.string("capability_ref", 0)?;
            let mut inputs = Vec::new();
            for (port_path, port) in n.array("inputs", 0)? {
                let mut p = Obj::new(K, port_path, port)?;
                let type_ref = p.string("type_ref", 0)?;
                let constant = match p.opt("constant") {
                    None => None,
                    Some(Value::Null) => {
                        return Err(p.refuse(
                            "constant",
                            "a constant is not null; omit the property for an unpinned port",
                        ))
                    }
                    Some(v) => Some(v.clone()),
                };
                p.finish()?;
                inputs.push(InputPort { type_ref, constant });
            }
            nodes.push(SourceNode {
                node_id,
                capability_ref,
                inputs,
                outputs: n.strings("outputs", ArrayRule::ANY)?,
                effect: n.enumeration("effect")?,
                determinism: n.enumeration("determinism")?,
                max_iterations: n.uint_opt("max_iterations", 0)?,
                loop_head: n.boolean("loop_head")?,
                cancellation_point: n.boolean("cancellation_point")?,
                audit_record_refs: n.strings("audit_record_refs", ArrayRule::ANY)?,
                obligation_refs: n.strings("obligation_refs", ArrayRule::ANY)?,
                memoized: n.boolean("memoized")?,
            });
            n.finish()?;
        }
        let mut edges = Vec::new();
        for (path, item) in o.array("edges", 0)? {
            let mut e = Obj::new(K, path, item)?;
            let from = PortRef::from_value(e.at("from"), e.req("from")?)?;
            let to = PortRef::from_value(e.at("to"), e.req("to")?)?;
            edges.push(SourceEdge {
                from,
                to,
                type_ref: e.string("type_ref", 0)?,
                condition_ref: e.string_opt("condition_ref", 0)?,
            });
            e.finish()?;
        }
        let mut outputs = Vec::new();
        for (path, item) in o.array("outputs", 0)? {
            outputs.push(PortRef::from_value(path, item)?);
        }
        let entry = o.string("entry", 0)?;
        let fallback = Fallback::from_value(K, o.at("fallback"), o.req("fallback")?)?;
        let verification_obligation_refs =
            o.strings("verification_obligation_refs", ArrayRule::ANY)?;
        let mut applied_rewrites = Vec::new();
        for (path, item) in o.array("applied_rewrites", 0)? {
            let mut r = Obj::new(K, path, item)?;
            applied_rewrites.push(AppliedRewrite {
                rewrite: r.enumeration("rewrite")?,
                equivalence_evidence_ref: r.string("equivalence_evidence_ref", 0)?,
            });
            r.finish()?;
        }
        let provenance_ref = o.string("provenance_ref", 0)?;
        o.finish()?;
        Ok(PathwaySource {
            id,
            revision,
            nodes,
            edges,
            outputs,
            entry,
            fallback,
            verification_obligation_refs,
            applied_rewrites,
            provenance_ref,
        })
    }

    /// A source from text: strict parse, then [`PathwaySource::from_value`].
    pub fn parse(json: &str) -> Result<Self> {
        Self::from_value(&axon_canonical::parse_value(json)?)
    }

    /// The JSON value of this source. Every property is written except an
    /// absent `max_iterations`, `constant` or `condition_ref`.
    pub fn to_value(&self) -> Value {
        let nodes: Vec<Value> = self
            .nodes
            .iter()
            .map(|n| {
                let inputs: Vec<Value> = n
                    .inputs
                    .iter()
                    .map(|p| {
                        Out::new()
                            .put("type_ref", p.type_ref.as_str())
                            .opt("constant", p.constant.clone())
                            .done()
                    })
                    .collect();
                Out::new()
                    .put("node_id", n.node_id.as_str())
                    .put("capability_ref", n.capability_ref.as_str())
                    .put("inputs", inputs)
                    .put("outputs", n.outputs.clone())
                    .put("effect", n.effect)
                    .put("determinism", n.determinism)
                    .opt("max_iterations", n.max_iterations)
                    .put("loop_head", n.loop_head)
                    .put("cancellation_point", n.cancellation_point)
                    .put("audit_record_refs", n.audit_record_refs.clone())
                    .put("obligation_refs", n.obligation_refs.clone())
                    .put("memoized", n.memoized)
                    .done()
            })
            .collect();
        let edges: Vec<Value> = self
            .edges
            .iter()
            .map(|e| {
                Out::new()
                    .put("from", e.from.to_value())
                    .put("to", e.to.to_value())
                    .put("type_ref", e.type_ref.as_str())
                    .opt("condition_ref", e.condition_ref.as_deref())
                    .done()
            })
            .collect();
        let outputs: Vec<Value> = self.outputs.iter().map(PortRef::to_value).collect();
        let rewrites: Vec<Value> = self
            .applied_rewrites
            .iter()
            .map(|r| {
                Out::new()
                    .put("rewrite", r.rewrite)
                    .put(
                        "equivalence_evidence_ref",
                        r.equivalence_evidence_ref.as_str(),
                    )
                    .done()
            })
            .collect();
        Out::new()
            .put("schema", SOURCE_SCHEMA_TAG)
            .put("id", self.id.as_str())
            .put("revision", self.revision.as_str())
            .put("nodes", nodes)
            .put("edges", edges)
            .put("outputs", outputs)
            .put("entry", self.entry.as_str())
            .put("fallback", self.fallback.to_value())
            .put(
                "verification_obligation_refs",
                self.verification_obligation_refs.clone(),
            )
            .put("applied_rewrites", rewrites)
            .put("provenance_ref", self.provenance_ref.as_str())
            .done()
    }

    /// The canonical bytes of this source. Refuses a constant outside the
    /// canonical profile (a float, an unsafe integer) and a `null` constant,
    /// which would not read back.
    pub fn canonical_bytes(&self) -> Result<Vec<u8>> {
        let value = self.to_value();
        Self::from_value(&value)?;
        Ok(axon_canonical::canonical_bytes(&value)?)
    }

    /// The source reference: `cl22` of [`PathwaySource::canonical_bytes`]. A
    /// rewrite proposal (FI-9) names its source by this.
    pub fn source_ref(&self) -> Result<String> {
        Ok(axon_canonical::cl22(&self.canonical_bytes()?))
    }

    /// The node with this id, if any.
    pub fn node(&self, node_id: &str) -> Option<&SourceNode> {
        self.nodes.iter().find(|n| n.node_id == node_id)
    }

    /// The effect multiset: one `(capability_ref, effect)` entry per node
    /// whose effect is not `pure`, sorted. No rewrite changes it (I027).
    pub fn effects(&self) -> Vec<(String, Effect)> {
        let mut out: Vec<(String, Effect)> = self
            .nodes
            .iter()
            .filter(|n| n.effect != Effect::Pure)
            .map(|n| (n.capability_ref.clone(), n.effect))
            .collect();
        out.sort_by(|a, b| (a.0.as_str(), a.1.as_str()).cmp(&(b.0.as_str(), b.1.as_str())));
        out
    }

    /// The obligations: the source's `verification_obligation_refs` followed
    /// by one `(node_id, ref)` entry per node-level obligation, both sorted.
    /// No rewrite changes either (I027).
    pub fn obligations(&self) -> (Vec<String>, Vec<(String, String)>) {
        let mut graph = self.verification_obligation_refs.clone();
        graph.sort();
        let mut nodes: Vec<(String, String)> = self
            .nodes
            .iter()
            .flat_map(|n| {
                n.obligation_refs
                    .iter()
                    .map(|r| (n.node_id.clone(), r.clone()))
            })
            .collect();
        nodes.sort();
        (graph, nodes)
    }

    /// The audit records: one `(node_id, ref)` entry per record a node emits,
    /// sorted. No rewrite changes it (I027).
    pub fn audit_records(&self) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = self
            .nodes
            .iter()
            .flat_map(|n| {
                n.audit_record_refs
                    .iter()
                    .map(|r| (n.node_id.clone(), r.clone()))
            })
            .collect();
        out.sort();
        out
    }

    /// The types of the pathway's inputs: the entry node's input ports that
    /// are neither pinned nor fed, in port order. Empty when `entry` names no
    /// node.
    pub fn input_types(&self) -> Vec<String> {
        let Some(entry) = self.node(&self.entry) else {
            return Vec::new();
        };
        entry
            .inputs
            .iter()
            .enumerate()
            .filter(|(port, input)| {
                input.constant.is_none()
                    && !self
                        .edges
                        .iter()
                        .any(|e| e.to.node == entry.node_id && e.to.port == *port)
            })
            .map(|(_, input)| input.type_ref.clone())
            .collect()
    }

    /// The types of the declared outputs, in order. A dangling output has no
    /// type and is left out; `compile` refuses it.
    pub fn output_types(&self) -> Vec<String> {
        self.outputs
            .iter()
            .filter_map(|o| self.node(&o.node)?.outputs.get(o.port).cloned())
            .collect()
    }
}

impl serde::Serialize for PathwaySource {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        self.to_value().serialize(s)
    }
}
