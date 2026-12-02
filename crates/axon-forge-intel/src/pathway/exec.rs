//! Typed runtime executor for compiled [`CompiledPathway`] graphs.
//!
//! Executes a compiled pathway in topological dataflow order (with bounded
//! loop-head iteration), observing:
//! - IPO-08 verified memoization for `memoized: true` pure deterministic nodes
//!   (keyed by capability, canonical inputs digest, environment digest, and
//!   scope id — never caching effectful, stochastic, audit, or obligation nodes);
//! - Cancellation points (`cancellation_point: true`) and execution deadlines;
//! - Safe fallback dispatch (`Fallback::Capability` vs `Fallback::Refuse`);
//! - CX-26 composition result states (`CompleteComposition`, `GenerateFallback`,
//!   `NoSuitableCandidate`, `InvalidComposition`, etc.).
//!
//! Holds no authority: executes only compiled pathways against caller-provided
//! dispatchers and never admits or modifies registry state.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::time::{Duration, Instant};

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::contracts::{Effect, ExecutionStatus, Fallback};
use crate::error::{ForgeError, Result};
use crate::primitive::{Context as MmContext, Table, TypedValue};
use crate::pathway::{ops, CompiledPathway, NodeDeterminism, PortRef, SourceNode};
use crate::proc::CancelToken;

/// CX-26 composition execution outcome state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompositionState {
    CompleteComposition,
    PartialComposition,
    NoSuitableCandidate,
    BlockedByAuthority,
    InvalidComposition,
    GenerateFallback,
}

impl CompositionState {
    /// Canonical wire name for JSON serialization.
    pub fn as_str(self) -> &'static str {
        match self {
            CompositionState::CompleteComposition => "complete_composition",
            CompositionState::PartialComposition => "partial_composition",
            CompositionState::NoSuitableCandidate => "no_suitable_candidate",
            CompositionState::BlockedByAuthority => "blocked_by_authority",
            CompositionState::InvalidComposition => "invalid_composition",
            CompositionState::GenerateFallback => "generate_fallback",
        }
    }
}

/// Error returned by a [`CapabilityDispatcher`] when invoking a node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DispatchError {
    /// Capability is not known or input is outside its applicability domain.
    Unsupported(String),
    /// Capability ran and failed.
    Error(String),
    /// Execution hit deadline.
    Timeout(String),
    /// Execution observed cancellation.
    Cancelled(String),
}

/// Pluggable capability runtime invoked by [`execute_pathway`].
pub trait CapabilityDispatcher {
    /// Execute `capability_ref` on `inputs` before `deadline`, honoring `cancel`.
    fn invoke(
        &self,
        capability_ref: &str,
        inputs: &[Value],
        deadline: Instant,
        cancel: &CancelToken,
    ) -> std::result::Result<Vec<Value>, DispatchError>;
}

/// Type alias for a custom capability closure.
pub type CustomHandler =
    Box<dyn Fn(&[Value], Instant, &CancelToken) -> std::result::Result<Vec<Value>, DispatchError>>;

/// Default dispatcher backed by built-in [`ops`], a ForgePrimitive [`Table`],
/// and optional caller-supplied handlers.
pub struct TableDispatcher<'a> {
    table: &'a Table,
    handlers: BTreeMap<String, CustomHandler>,
}

impl<'a> TableDispatcher<'a> {
    /// Build a dispatcher backed by `table` and the six built-in [`ops`].
    pub fn new(table: &'a Table) -> Self {
        Self {
            table,
            handlers: BTreeMap::new(),
        }
    }

    /// Attach a custom handler for a capability revision `<id>@<revision>`.
    pub fn with_handler<F>(mut self, capability_ref: impl Into<String>, handler: F) -> Self
    where
        F: Fn(&[Value], Instant, &CancelToken) -> std::result::Result<Vec<Value>, DispatchError>
            + 'static,
    {
        self.handlers
            .insert(capability_ref.into(), Box::new(handler));
        self
    }
}

impl CapabilityDispatcher for TableDispatcher<'_> {
    fn invoke(
        &self,
        capability_ref: &str,
        inputs: &[Value],
        deadline: Instant,
        cancel: &CancelToken,
    ) -> std::result::Result<Vec<Value>, DispatchError> {
        if cancel.is_cancelled() {
            return Err(DispatchError::Cancelled("cancelled before invoke".into()));
        }
        if Instant::now() >= deadline {
            return Err(DispatchError::Timeout("deadline passed before invoke".into()));
        }
        if let Some(op) = ops::operation(capability_ref) {
            return op
                .apply(inputs)
                .ok_or_else(|| DispatchError::Unsupported(format!("invalid inputs for {capability_ref}")));
        }
        if let Some(handler) = self.handlers.get(capability_ref) {
            return handler(inputs, deadline, cancel);
        }
        if let Ok(mm) = self.table.lookup(capability_ref) {
            if inputs.len() != 1 {
                return Err(DispatchError::Unsupported(format!(
                    "{capability_ref} expects 1 input value, got {}",
                    inputs.len()
                )));
            }
            let tv = TypedValue::from_json(&inputs[0])
                .map_err(|e| DispatchError::Unsupported(e.to_string()))?;
            let res = mm.execute(&tv, &MmContext::until(deadline), cancel);
            return match res.status {
                ExecutionStatus::Success => Ok(vec![res
                    .output
                    .map(|o| o.to_json())
                    .unwrap_or(Value::Null)]),
                ExecutionStatus::Unsupported => Err(DispatchError::Unsupported(
                    res.reason.unwrap_or_else(|| "unsupported".into()),
                )),
                ExecutionStatus::Timeout => Err(DispatchError::Timeout(
                    res.reason.unwrap_or_else(|| "timeout".into()),
                )),
                ExecutionStatus::Cancelled => Err(DispatchError::Cancelled(
                    res.reason.unwrap_or_else(|| "cancelled".into()),
                )),
                ExecutionStatus::Error => Err(DispatchError::Error(
                    res.reason.unwrap_or_else(|| "execution error".into()),
                )),
            };
        }
        Err(DispatchError::Unsupported(format!(
            "capability {capability_ref} is not available in dispatcher"
        )))
    }
}

/// Canonical cache key for IPO-08 verified memoization.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct MemoKey {
    capability_ref: String,
    inputs_digest: String,
    env_digest: String,
    scope_id: String,
}

/// In-memory IPO-08 verified memoization cache.
///
/// Entries are strictly scoped by `(capability_ref, canonical_inputs_sha256,
/// env_digest, scope_id)` so any environment or scope change invalidates
/// lookups automatically.
#[derive(Debug, Default, Clone)]
pub struct MemoCache {
    entries: BTreeMap<MemoKey, Vec<Value>>,
    hits: u64,
    misses: u64,
}

impl MemoCache {
    /// Create an empty memoization cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of cached entries currently held.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Cumulative cache hits across runs.
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Cumulative cache misses across runs.
    pub fn misses(&self) -> u64 {
        self.misses
    }

    /// Persist all verified IPO-08 memoized entries to a canonical JSONL file
    /// for cross-run reuse (atomic write via temp file + rename).
    pub fn save_jsonl(&self, path: &std::path::Path) -> Result<()> {
        let mut buf = String::new();
        for (k, outputs) in &self.entries {
            let line = serde_json::json!({
                "capability_ref": k.capability_ref,
                "inputs_digest": k.inputs_digest,
                "env_digest": k.env_digest,
                "scope_id": k.scope_id,
                "outputs": outputs,
            });
            let bytes = axon_canonical::canonical_bytes(&line)?;
            buf.push_str(&String::from_utf8_lossy(&bytes));
            buf.push('\n');
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| ForgeError::Io(format!("create memo dir: {e}")))?;
            }
        }
        let tmp = path.with_extension("jsonl.tmp");
        std::fs::write(&tmp, buf.as_bytes())
            .map_err(|e| ForgeError::Io(format!("write memo cache: {e}")))?;
        std::fs::rename(&tmp, path)
            .map_err(|e| ForgeError::Io(format!("commit memo cache: {e}")))?;
        Ok(())
    }

    /// Load a durable IPO-08 memoization store from disk (missing file yields an empty cache).
    pub fn load_jsonl(path: &std::path::Path) -> Result<Self> {
        let mut cache = Self::new();
        if !path.is_file() {
            return Ok(cache);
        }
        let text = std::fs::read_to_string(path)
            .map_err(|e| ForgeError::Io(format!("read memo cache: {e}")))?;
        for (lineno, raw) in text.lines().enumerate() {
            let s = raw.trim();
            if s.is_empty() {
                continue;
            }
            let v: Value = serde_json::from_str(s).map_err(|e| {
                ForgeError::Io(format!("memo cache line {}: {e}", lineno + 1))
            })?;
            let obj = v.as_object().ok_or_else(|| {
                ForgeError::Io(format!("memo cache line {}: expected object", lineno + 1))
            })?;
            let key = MemoKey {
                capability_ref: obj
                    .get("capability_ref")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ForgeError::Io("memo cache missing capability_ref".into()))?
                    .to_string(),
                inputs_digest: obj
                    .get("inputs_digest")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ForgeError::Io("memo cache missing inputs_digest".into()))?
                    .to_string(),
                env_digest: obj
                    .get("env_digest")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ForgeError::Io("memo cache missing env_digest".into()))?
                    .to_string(),
                scope_id: obj
                    .get("scope_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ForgeError::Io("memo cache missing scope_id".into()))?
                    .to_string(),
            };
            let outs = obj
                .get("outputs")
                .and_then(Value::as_array)
                .ok_or_else(|| ForgeError::Io("memo cache missing outputs array".into()))?
                .clone();
            cache.entries.insert(key, outs);
        }
        Ok(cache)
    }
}

/// Handle into a [`TypedArena`] for zero-copy in-process [`TypedValue`] hops.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArenaSlot(pub usize);

/// Flat in-process arena holding [`TypedValue`]s passed across pathway hops
/// without intermediate JSON serialization/deserialization.
#[derive(Debug, Default, Clone)]
pub struct TypedArena {
    slots: Vec<TypedValue>,
}

impl TypedArena {
    /// Allocate an empty arena.
    pub fn new() -> Self {
        Self::default()
    }

    /// Push a value into the arena and return its slot handle.
    pub fn push(&mut self, value: TypedValue) -> ArenaSlot {
        let idx = self.slots.len();
        self.slots.push(value);
        ArenaSlot(idx)
    }

    /// Borrow the [`TypedValue`] at `slot`.
    pub fn get(&self, slot: ArenaSlot) -> Option<&TypedValue> {
        self.slots.get(slot.0)
    }

    /// Number of allocated slots in the arena.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether the arena holds zero values.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

/// Execution context for one [`execute_pathway`] call.
#[derive(Debug, Clone)]
pub struct PathwayRunContext {
    /// Content digest of the execution environment (part of IPO-08 memoization key).
    pub env_digest: String,
    /// Scope identity (part of IPO-08 memoization key).
    pub scope_id: String,
    /// Absolute deadline for the run.
    pub deadline: Instant,
}

impl PathwayRunContext {
    /// Build a context expiring after `limit`.
    pub fn within(
        env_digest: impl Into<String>,
        scope_id: impl Into<String>,
        limit: Duration,
    ) -> Self {
        Self {
            env_digest: env_digest.into(),
            scope_id: scope_id.into(),
            deadline: Instant::now() + limit,
        }
    }
}

/// Outcome of executing a [`CompiledPathway`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathwayRunResult {
    /// Execution status (`SUCCESS`, `ERROR`, `TIMEOUT`, `CANCELLED`, `UNSUPPORTED`).
    pub status: ExecutionStatus,
    /// CX-26 composition outcome state.
    pub composition_state: CompositionState,
    /// Pathway outputs in declared `PathwaySource::outputs` order (`Some` only on `SUCCESS`).
    pub outputs: Option<Vec<Value>>,
    /// Ordered trace of executed node IDs.
    pub nodes_executed: Vec<String>,
    /// Memoization hits observed during this run.
    pub memo_hits: u64,
    /// Memoization misses observed during this run.
    pub memo_misses: u64,
    /// Audit record references emitted by executed nodes.
    pub audit_records_emitted: Vec<String>,
    /// Verification obligations discharged by executed nodes.
    pub obligations_discharged: Vec<String>,
    /// Fallback capability invoked, if fallback dispatch occurred.
    pub fallback_used: Option<String>,
    /// Diagnostic reason when status is not `SUCCESS` or fallback ran.
    pub reason: Option<String>,
}

fn memo_eligible(node: &SourceNode) -> bool {
    node.memoized
        && node.effect == Effect::Pure
        && node.determinism == NodeDeterminism::Deterministic
        && node.audit_record_refs.is_empty()
        && node.obligation_refs.is_empty()
}

fn canonical_inputs_digest(inputs: &[Value]) -> Result<String> {
    let arr = Value::Array(inputs.to_vec());
    let bytes = axon_canonical::canonical_bytes(&arr)?;
    Ok(format!("sha256:{:x}", Sha256::digest(&bytes)))
}

fn topological_order(pathway: &CompiledPathway) -> Result<Vec<String>> {
    let src = pathway.source();
    let mut indegree: BTreeMap<&str, usize> = BTreeMap::new();
    let mut adj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut loop_heads: BTreeSet<&str> = BTreeSet::new();
    for n in &src.nodes {
        indegree.insert(n.node_id.as_str(), 0);
        adj.insert(n.node_id.as_str(), Vec::new());
        if n.loop_head {
            loop_heads.insert(n.node_id.as_str());
        }
    }
    let mut seen_edges: BTreeSet<(&str, &str)> = BTreeSet::new();
    for e in &src.edges {
        // Ignore back-edges entering a declared loop head for topological ordering.
        if loop_heads.contains(e.to.node.as_str()) {
            continue;
        }
        if seen_edges.insert((e.from.node.as_str(), e.to.node.as_str())) {
            adj.entry(e.from.node.as_str())
                .or_default()
                .push(e.to.node.as_str());
            *indegree.entry(e.to.node.as_str()).or_insert(0) += 1;
        }
    }
    let mut ready: VecDeque<&str> = indegree
        .iter()
        .filter_map(|(&id, &deg)| (deg == 0).then_some(id))
        .collect();
    let mut order = Vec::with_capacity(src.nodes.len());
    while let Some(id) = ready.pop_front() {
        order.push(id.to_string());
        if let Some(nexts) = adj.get(id) {
            let mut sorted = nexts.clone();
            sorted.sort();
            for nxt in sorted {
                let deg = indegree.get_mut(nxt).unwrap();
                *deg -= 1;
                if *deg == 0 {
                    ready.push_back(nxt);
                }
            }
        }
    }
    if order.len() != src.nodes.len() {
        return Err(ForgeError::refused(
            "pathway.exec",
            "edges",
            "pathway contains an unheaded cycle that cannot be ordered",
        ));
    }
    Ok(order)
}

/// Execute `pathway` on `pathway_inputs` (corresponding to the free input ports
/// of `pathway.source().entry`), using `dispatcher` and optional IPO-08 `cache`.
pub fn execute_pathway(
    pathway: &CompiledPathway,
    pathway_inputs: &[Value],
    dispatcher: &dyn CapabilityDispatcher,
    mut cache: Option<&mut MemoCache>,
    ctx: &PathwayRunContext,
    cancel: &CancelToken,
) -> Result<PathwayRunResult> {
    let src = pathway.source();
    let entry_node = src
        .nodes
        .iter()
        .find(|n| n.node_id == src.entry)
        .ok_or_else(|| {
            ForgeError::refused("pathway.exec", "entry", "entry node missing from pathway")
        })?;

    let incoming_by_port: BTreeMap<(String, usize), PortRef> = src
        .edges
        .iter()
        .map(|e| ((e.to.node.clone(), e.to.port), e.from.clone()))
        .collect();

    let free_entry_ports: Vec<usize> = entry_node
        .inputs
        .iter()
        .enumerate()
        .filter(|(idx, port)| {
            port.constant.is_none()
                && !incoming_by_port.contains_key(&(entry_node.node_id.clone(), *idx))
        })
        .map(|(idx, _)| idx)
        .collect();

    if pathway_inputs.len() != free_entry_ports.len() {
        return Err(ForgeError::refused(
            "pathway.exec",
            "inputs",
            format!(
                "pathway expects {} input(s), got {}",
                free_entry_ports.len(),
                pathway_inputs.len()
            ),
        ));
    }

    let order = topological_order(pathway)?;
    let node_map: BTreeMap<&str, &SourceNode> = src
        .nodes
        .iter()
        .map(|n| (n.node_id.as_str(), n))
        .collect();

    let mut port_values: BTreeMap<PortRef, Value> = BTreeMap::new();
    let mut nodes_executed = Vec::new();
    let mut audit_records_emitted = Vec::new();
    let mut obligations_discharged = Vec::new();
    let mut run_hits = 0u64;
    let mut run_misses = 0u64;

    let fail_result = |status: ExecutionStatus,
                       composition_state: CompositionState,
                       reason: String,
                       nodes_executed: Vec<String>,
                       memo_hits: u64,
                       memo_misses: u64,
                       audit_records_emitted: Vec<String>,
                       obligations_discharged: Vec<String>| PathwayRunResult {
        status,
        composition_state,
        outputs: None,
        nodes_executed,
        memo_hits,
        memo_misses,
        audit_records_emitted,
        obligations_discharged,
        fallback_used: None,
        reason: Some(reason),
    };

    if cancel.is_cancelled() {
        return Ok(fail_result(
            ExecutionStatus::Cancelled,
            CompositionState::PartialComposition,
            "cancelled before pathway started".into(),
            nodes_executed,
            run_hits,
            run_misses,
            audit_records_emitted,
            obligations_discharged,
        ));
    }
    if Instant::now() >= ctx.deadline {
        return Ok(fail_result(
            ExecutionStatus::Timeout,
            CompositionState::PartialComposition,
            "deadline passed before pathway started".into(),
            nodes_executed,
            run_hits,
            run_misses,
            audit_records_emitted,
            obligations_discharged,
        ));
    }

    for node_id in &order {
        let node = node_map[node_id.as_str()];
        if node.cancellation_point && cancel.is_cancelled() {
            return Ok(fail_result(
                ExecutionStatus::Cancelled,
                CompositionState::PartialComposition,
                format!("cancelled at cancellation point `{node_id}`"),
                nodes_executed,
                run_hits,
                run_misses,
                audit_records_emitted,
                obligations_discharged,
            ));
        }
        if Instant::now() >= ctx.deadline {
            return Ok(fail_result(
                ExecutionStatus::Timeout,
                CompositionState::PartialComposition,
                format!("deadline passed before node `{node_id}`"),
                nodes_executed,
                run_hits,
                run_misses,
                audit_records_emitted,
                obligations_discharged,
            ));
        }

        // Gather node inputs in port order.
        let mut node_inputs = Vec::with_capacity(node.inputs.len());
        let mut entry_cursor = 0usize;
        for (port_idx, port) in node.inputs.iter().enumerate() {
            if let Some(constant) = &port.constant {
                node_inputs.push(constant.clone());
            } else if let Some(from) = incoming_by_port.get(&(node.node_id.clone(), port_idx)) {
                let val = port_values.get(from).ok_or_else(|| {
                    ForgeError::refused(
                        "pathway.exec",
                        "edges",
                        format!(
                            "missing upstream value from {}:{} for {}:{}",
                            from.node, from.port, node.node_id, port_idx
                        ),
                    )
                })?;
                node_inputs.push(val.clone());
            } else if node.node_id == src.entry {
                node_inputs.push(pathway_inputs[entry_cursor].clone());
                entry_cursor += 1;
            } else {
                return Err(ForgeError::refused(
                    "pathway.exec",
                    "inputs",
                    format!("unconnected input port {}:{}", node.node_id, port_idx),
                ));
            }
        }

        // IPO-08 verified memoization lookup for eligible nodes.
        let can_memo = memo_eligible(node) && cache.is_some();
        let memo_key = if can_memo {
            Some(MemoKey {
                capability_ref: node.capability_ref.clone(),
                inputs_digest: canonical_inputs_digest(&node_inputs)?,
                env_digest: ctx.env_digest.clone(),
                scope_id: ctx.scope_id.clone(),
            })
        } else {
            None
        };

        let cached_outputs = match (&memo_key, &mut cache) {
            (Some(key), Some(c)) => {
                if let Some(hit) = c.entries.get(key).cloned() {
                    c.hits += 1;
                    run_hits += 1;
                    Some(hit)
                } else {
                    c.misses += 1;
                    run_misses += 1;
                    None
                }
            }
            _ => None,
        };

        let outputs = if let Some(hit) = cached_outputs {
            hit
        } else {
            match dispatcher.invoke(&node.capability_ref, &node_inputs, ctx.deadline, cancel) {
                Ok(out) => {
                    if out.len() != node.outputs.len() {
                        return Ok(fail_result(
                            ExecutionStatus::Error,
                            CompositionState::InvalidComposition,
                            format!(
                                "node `{node_id}` ({}) returned {} output(s), expected {}",
                                node.capability_ref,
                                out.len(),
                                node.outputs.len()
                            ),
                            nodes_executed,
                            run_hits,
                            run_misses,
                            audit_records_emitted,
                            obligations_discharged,
                        ));
                    }
                    if let (Some(key), Some(c)) = (memo_key, &mut cache) {
                        c.entries.insert(key, out.clone());
                    }
                    out
                }
                Err(err) => {
                    // Attempt pathway-level Fallback::Capability on Unsupported/Error.
                    if let (
                        DispatchError::Unsupported(msg) | DispatchError::Error(msg),
                        Fallback::Capability { capability_ref },
                    ) = (&err, &pathway.graph().fallback)
                    {
                        match dispatcher.invoke(
                            capability_ref,
                            pathway_inputs,
                            ctx.deadline,
                            cancel,
                        ) {
                            Ok(fb_out) if fb_out.len() == src.outputs.len() => {
                                return Ok(PathwayRunResult {
                                    status: ExecutionStatus::Success,
                                    composition_state: CompositionState::GenerateFallback,
                                    outputs: Some(fb_out),
                                    nodes_executed,
                                    memo_hits: run_hits,
                                    memo_misses: run_misses,
                                    audit_records_emitted,
                                    obligations_discharged,
                                    fallback_used: Some(capability_ref.clone()),
                                    reason: Some(format!(
                                        "node `{node_id}` failed ({msg}); fell back to {capability_ref}"
                                    )),
                                });
                            }
                            Ok(fb_out) => {
                                return Ok(fail_result(
                                    ExecutionStatus::Error,
                                    CompositionState::InvalidComposition,
                                    format!(
                                        "fallback {capability_ref} returned {} output(s), expected {}",
                                        fb_out.len(),
                                        src.outputs.len()
                                    ),
                                    nodes_executed,
                                    run_hits,
                                    run_misses,
                                    audit_records_emitted,
                                    obligations_discharged,
                                ));
                            }
                            Err(fb_err) => {
                                let (st, cs, why) = match fb_err {
                                    DispatchError::Cancelled(r) => (
                                        ExecutionStatus::Cancelled,
                                        CompositionState::PartialComposition,
                                        r,
                                    ),
                                    DispatchError::Timeout(r) => (
                                        ExecutionStatus::Timeout,
                                        CompositionState::PartialComposition,
                                        r,
                                    ),
                                    DispatchError::Unsupported(r) => (
                                        ExecutionStatus::Unsupported,
                                        CompositionState::NoSuitableCandidate,
                                        r,
                                    ),
                                    DispatchError::Error(r) => (
                                        ExecutionStatus::Error,
                                        CompositionState::PartialComposition,
                                        r,
                                    ),
                                };
                                return Ok(fail_result(
                                    st,
                                    cs,
                                    format!(
                                        "node `{node_id}` failed ({msg}) and fallback {capability_ref} failed: {why}"
                                    ),
                                    nodes_executed,
                                    run_hits,
                                    run_misses,
                                    audit_records_emitted,
                                    obligations_discharged,
                                ));
                            }
                        }
                    }

                    let (st, cs, why) = match err {
                        DispatchError::Cancelled(r) => (
                            ExecutionStatus::Cancelled,
                            CompositionState::PartialComposition,
                            r,
                        ),
                        DispatchError::Timeout(r) => (
                            ExecutionStatus::Timeout,
                            CompositionState::PartialComposition,
                            r,
                        ),
                        DispatchError::Unsupported(r) => (
                            ExecutionStatus::Unsupported,
                            CompositionState::NoSuitableCandidate,
                            r,
                        ),
                        DispatchError::Error(r) => (
                            ExecutionStatus::Error,
                            CompositionState::PartialComposition,
                            r,
                        ),
                    };
                    return Ok(fail_result(
                        st,
                        cs,
                        format!("node `{node_id}` ({}): {why}", node.capability_ref),
                        nodes_executed,
                        run_hits,
                        run_misses,
                        audit_records_emitted,
                        obligations_discharged,
                    ));
                }
            }
        };

        nodes_executed.push(node.node_id.clone());
        audit_records_emitted.extend(node.audit_record_refs.iter().cloned());
        obligations_discharged.extend(node.obligation_refs.iter().cloned());
        for (port_idx, val) in outputs.into_iter().enumerate() {
            port_values.insert(PortRef::new(node.node_id.clone(), port_idx), val);
        }
    }

    let mut final_outputs = Vec::with_capacity(src.outputs.len());
    for port_ref in &src.outputs {
        let val = port_values.get(port_ref).ok_or_else(|| {
            ForgeError::refused(
                "pathway.exec",
                "outputs",
                format!("output port {}:{} produced no value", port_ref.node, port_ref.port),
            )
        })?;
        final_outputs.push(val.clone());
    }

    Ok(PathwayRunResult {
        status: ExecutionStatus::Success,
        composition_state: CompositionState::CompleteComposition,
        outputs: Some(final_outputs),
        nodes_executed,
        memo_hits: run_hits,
        memo_misses: run_misses,
        audit_records_emitted,
        obligations_discharged,
        fallback_used: None,
        reason: None,
    })
}

fn apply_builtin_op_typed(cap: &str, inputs: &[&TypedValue]) -> Option<Vec<TypedValue>> {
    match cap {
        "pathway.op.neg@1" => {
            let x = inputs.first()?.as_integer()? as i32;
            Some(vec![TypedValue::Integer(i64::from(x.wrapping_neg()))])
        }
        "pathway.op.add@1" => {
            let a = inputs.first()?.as_integer()? as i32;
            let b = inputs.get(1)?.as_integer()? as i32;
            Some(vec![TypedValue::Integer(i64::from(a.wrapping_add(b)))])
        }
        "pathway.op.mul@1" => {
            let a = inputs.first()?.as_integer()? as i32;
            let b = inputs.get(1)?.as_integer()? as i32;
            Some(vec![TypedValue::Integer(i64::from(a.wrapping_mul(b)))])
        }
        "pathway.op.lt@1" => {
            let a = inputs.first()?.as_integer()? as i32;
            let b = inputs.get(1)?.as_integer()? as i32;
            Some(vec![TypedValue::Boolean(a < b)])
        }
        "pathway.op.select@1" => {
            let cond = matches!(inputs.first()?, TypedValue::Boolean(true));
            let t = inputs.get(1)?.as_integer()?;
            let e = inputs.get(2)?.as_integer()?;
            Some(vec![TypedValue::Integer(if cond { t } else { e })])
        }
        "pathway.op.minmax@1" => {
            let a = inputs.first()?.as_integer()? as i32;
            let b = inputs.get(1)?.as_integer()? as i32;
            Some(vec![
                TypedValue::Integer(i64::from(a.min(b))),
                TypedValue::Integer(i64::from(a.max(b))),
            ])
        }
        _ => None,
    }
}

/// Zero-copy arena execution of an acyclic [`CompiledPathway`] over built-in
/// [`ops`] and a Forge Primitive [`Table`] (including dynamically mounted WASM
/// plugins), avoiding JSON round-trips between intermediate nodes while still
/// honoring cancellation points, deadlines, and IPO-08 [`MemoCache`].
pub fn execute_pathway_arena(
    compiled: &CompiledPathway,
    inputs: &[TypedValue],
    table: &Table,
    ctx: &PathwayRunContext,
    memo: &mut MemoCache,
    arena: &mut TypedArena,
    cancel: &CancelToken,
) -> Result<Vec<ArenaSlot>> {
    const OP: &str = "pathway.exec_arena";
    let src = compiled.source();
    let by_id: BTreeMap<&str, &SourceNode> = src
        .nodes
        .iter()
        .map(|n| (n.node_id.as_str(), n))
        .collect();

    let mut edge_to: BTreeMap<(&str, usize), &PortRef> = BTreeMap::new();
    let mut indeg: BTreeMap<&str, usize> = src.nodes.iter().map(|n| (n.node_id.as_str(), 0)).collect();
    let mut adj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for e in &src.edges {
        edge_to.insert((e.to.node.as_str(), e.to.port), &e.from);
        adj.entry(e.from.node.as_str())
            .or_default()
            .push(e.to.node.as_str());
        *indeg.entry(e.to.node.as_str()).or_insert(0) += 1;
    }
    let mut q: VecDeque<&str> = indeg
        .iter()
        .filter(|(_, &d)| d == 0)
        .map(|(&k, _)| k)
        .collect();
    let mut topo = Vec::new();
    while let Some(u) = q.pop_front() {
        topo.push(u);
        if let Some(nexts) = adj.get(u) {
            for &v in nexts {
                let d = indeg.get_mut(v).unwrap();
                *d -= 1;
                if *d == 0 {
                    q.push_back(v);
                }
            }
        }
    }
    if topo.len() != src.nodes.len() {
        return Err(ForgeError::refused(
            OP,
            "edges",
            "arena executor handles acyclic pathways only",
        ));
    }

    let input_slots: Vec<ArenaSlot> = inputs.iter().cloned().map(|v| arena.push(v)).collect();
    let mut port_slots: BTreeMap<(String, usize), ArenaSlot> = BTreeMap::new();
    let mut free_cursor = 0usize;

    for nid in topo {
        if cancel.is_cancelled() {
            return Err(ForgeError::refused(OP, "cancel", "cancelled"));
        }
        if Instant::now() >= ctx.deadline {
            return Err(ForgeError::refused(OP, "deadline", "deadline exceeded"));
        }
        let node = by_id[nid];
        let mut in_slots = Vec::with_capacity(node.inputs.len());
        for (pidx, port) in node.inputs.iter().enumerate() {
            if let Some(c) = &port.constant {
                let tv = TypedValue::from_json(c)?;
                in_slots.push(arena.push(tv));
            } else if let Some(from) = edge_to.get(&(nid, pidx)) {
                let sl = *port_slots
                    .get(&(from.node.clone(), from.port))
                    .ok_or_else(|| ForgeError::refused(OP, "edges", "missing upstream slot"))?;
                in_slots.push(sl);
            } else if nid == src.entry && free_cursor < input_slots.len() {
                in_slots.push(input_slots[free_cursor]);
                free_cursor += 1;
            } else {
                return Err(ForgeError::refused(OP, "inputs", "missing pathway input"));
            }
        }

        let can_memo = node.memoized
            && node.effect == Effect::Pure
            && node.determinism == NodeDeterminism::Deterministic
            && node.audit_record_refs.is_empty()
            && node.obligation_refs.is_empty();

        let memo_key = if can_memo {
            let mut h = Sha256::new();
            for &sl in &in_slots {
                let bytes = axon_canonical::canonical_bytes(&arena.get(sl).unwrap().to_json())?;
                h.update((bytes.len() as u64).to_be_bytes());
                h.update(&bytes);
            }
            Some(MemoKey {
                capability_ref: node.capability_ref.clone(),
                inputs_digest: format!("sha256:{:x}", h.finalize()),
                env_digest: ctx.env_digest.clone(),
                scope_id: ctx.scope_id.clone(),
            })
        } else {
            None
        };

        let out_vals: Vec<TypedValue> = if let Some(ref k) = memo_key {
            if let Some(cached) = memo.entries.get(k) {
                memo.hits += 1;
                cached
                    .iter()
                    .map(TypedValue::from_json)
                    .collect::<Result<Vec<_>>>()?
            } else {
                memo.misses += 1;
                let refs: Vec<&TypedValue> =
                    in_slots.iter().map(|&s| arena.get(s).unwrap()).collect();
                let computed = if let Some(v) = apply_builtin_op_typed(&node.capability_ref, &refs) {
                    v
                } else {
                    let prim = table.lookup(&node.capability_ref)?;
                    if refs.len() != 1 {
                        return Err(ForgeError::refused(
                            OP,
                            "inputs",
                            "primitive node expects 1 input",
                        ));
                    }
                    let res = prim.execute(refs[0], &MmContext::until(ctx.deadline), cancel);
                    if res.status != ExecutionStatus::Success {
                        return Err(ForgeError::refused(
                            OP,
                            "execute",
                            res.reason.unwrap_or_else(|| "primitive failed".into()),
                        ));
                    }
                    vec![res.output.unwrap_or(TypedValue::Null)]
                };
                memo.entries
                    .insert(k.clone(), computed.iter().map(TypedValue::to_json).collect());
                computed
            }
        } else {
            let refs: Vec<&TypedValue> = in_slots.iter().map(|&s| arena.get(s).unwrap()).collect();
            if let Some(v) = apply_builtin_op_typed(&node.capability_ref, &refs) {
                v
            } else {
                let prim = table.lookup(&node.capability_ref)?;
                if refs.len() != 1 {
                    return Err(ForgeError::refused(
                        OP,
                        "inputs",
                        "primitive node expects 1 input",
                    ));
                }
                let res = prim.execute(refs[0], &MmContext::until(ctx.deadline), cancel);
                if res.status != ExecutionStatus::Success {
                    return Err(ForgeError::refused(
                        OP,
                        "execute",
                        res.reason.unwrap_or_else(|| "primitive failed".into()),
                    ));
                }
                vec![res.output.unwrap_or(TypedValue::Null)]
            }
        };

        for (pidx, tv) in out_vals.into_iter().enumerate() {
            let sl = arena.push(tv);
            port_slots.insert((node.node_id.clone(), pidx), sl);
        }
    }

    let mut out_slots = Vec::with_capacity(src.outputs.len());
    for port in &src.outputs {
        let sl = *port_slots
            .get(&(port.node.clone(), port.port))
            .ok_or_else(|| ForgeError::refused(OP, "outputs", "missing output slot"))?;
        out_slots.push(sl);
    }
    Ok(out_slots)
}
