//! Hot Pathway -> Weight-Space Lowering (Forge Primitives v2 Pillar 5).
//!
//! Lowers eligible acyclic, pure, deterministic integer [`CompiledPathway`]
//! DAGs (built from `pathway.op.add@1`, `pathway.op.neg@1`, and constant-scaled
//! `pathway.op.mul@1`) directly into a typed [`Circuit`] and runs full three-way
//! qualification via [`crate::ws::compile_core`], emitting an exact
//! `BoundsCertificate`, `NativeProgram`, and `SparseProgram` ready for CERE
//! weight-space execution.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::time::Duration;

use serde_json::Value;

use crate::contracts::{Effect, NumericProfile};
use crate::error::{ForgeError, Result};
use crate::pathway::{
    execute_pathway, CompiledPathway, MemoCache, NodeDeterminism, PathwayRunContext, PortRef,
    SourceNode, TableDispatcher,
};
use crate::primitive::Table;
use crate::proc::CancelToken;
use crate::ws::{compile_core, Circuit, CoreCompilation, CoreSource, Decimal, NativeReference, Wire, WireSpec};

const OP: &str = "pathway.lower_to_weight_space";

struct PathwayReference<'a> {
    compiled: &'a CompiledPathway,
    table: Table,
}

impl NativeReference for PathwayReference<'_> {
    fn eval(&self, inputs: &[i64], outputs: &mut [i64]) -> bool {
        let vals: Vec<Value> = inputs.iter().map(|&x| Value::from(x)).collect();
        let dispatcher = TableDispatcher::new(&self.table);
        let ctx = PathwayRunContext::within("ws-lower", "scope:ws-lower", Duration::from_secs(5));
        let mut memo = MemoCache::new();
        let Ok(res) = execute_pathway(
            self.compiled,
            &vals,
            &dispatcher,
            Some(&mut memo),
            &ctx,
            &CancelToken::new(),
        ) else {
            return false;
        };
        let Some(outs) = res.outputs else {
            return false;
        };
        if outs.len() != outputs.len() {
            return false;
        }
        for (dst, src) in outputs.iter_mut().zip(outs.iter()) {
            let Some(n) = src.as_i64() else {
                return false;
            };
            *dst = n;
        }
        true
    }
}

#[derive(Debug, Clone)]
enum WireSource {
    Const(i64),
    Wire { name: String, lo: i64, hi: i64 },
}

/// Lower a pure, acyclic affine integer [`CompiledPathway`] into a qualified
/// [`CoreCompilation`] (bounds certificate + native integer + sparse tensor
/// lowerings).
pub fn lower_pathway_to_weight_space(
    compiled: &CompiledPathway,
    input_min: i64,
    input_max: i64,
    numeric_profile: NumericProfile,
) -> Result<CoreCompilation> {
    if input_min > input_max {
        return Err(ForgeError::refused(
            OP,
            "input_range",
            "input_min must be <= input_max",
        ));
    }
    let src = compiled.source();
    let by_id: BTreeMap<&str, &SourceNode> = src
        .nodes
        .iter()
        .map(|n| (n.node_id.as_str(), n))
        .collect();

    for n in &src.nodes {
        if n.effect != Effect::Pure
            || n.determinism != NodeDeterminism::Deterministic
            || n.loop_head
            || !n.audit_record_refs.is_empty()
            || !n.obligation_refs.is_empty()
        {
            return Err(ForgeError::refused(
                OP,
                "nodes",
                format!(
                    "node {} is not eligible for weight-space lowering (must be pure, deterministic, acyclic, and non-audit/obligation)",
                    n.node_id
                ),
            ));
        }
    }

    // Topological order via Kahn's algorithm.
    let mut indeg: BTreeMap<&str, usize> = src.nodes.iter().map(|n| (n.node_id.as_str(), 0)).collect();
    let mut adj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut edge_to: BTreeMap<(&str, usize), &PortRef> = BTreeMap::new();
    for e in &src.edges {
        if e.condition_ref.is_some() {
            return Err(ForgeError::refused(
                OP,
                "edges",
                "conditional edges cannot lower to a static weight-space circuit",
            ));
        }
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
            "cyclic pathways cannot lower to an acyclic weight-space circuit",
        ));
    }

    let mut wires: Vec<Wire> = Vec::new();
    let mut port_map: BTreeMap<(String, usize), WireSource> = BTreeMap::new();
    let mut input_wire_idx = 0usize;

    // Create input wires for every free input port on the entry node.
    let entry_node = by_id
        .get(src.entry.as_str())
        .ok_or_else(|| ForgeError::refused(OP, "entry", "entry node missing"))?;
    let mut entry_free_inputs: BTreeMap<usize, String> = BTreeMap::new();
    for (pidx, port) in entry_node.inputs.iter().enumerate() {
        if port.constant.is_none() && !edge_to.contains_key(&(entry_node.node_id.as_str(), pidx)) {
            let wname = format!("in_{input_wire_idx}");
            input_wire_idx += 1;
            wires.push(Wire::input(
                wname.clone(),
                WireSpec::BoundedInt {
                    min: input_min,
                    max: input_max,
                },
            ));
            entry_free_inputs.insert(pidx, wname);
        }
    }
    if input_wire_idx == 0 {
        return Err(ForgeError::refused(
            OP,
            "entry",
            "weight-space circuit requires at least one free integer input port",
        ));
    }

    let resolve_port = |node: &SourceNode,
                        pidx: usize,
                        pmap: &BTreeMap<(String, usize), WireSource>|
     -> Result<WireSource> {
        if let Some(c) = &node.inputs[pidx].constant {
            let n = c.as_i64().ok_or_else(|| {
                ForgeError::refused(OP, "constant", "only integer constants can lower to weight-space")
            })?;
            return Ok(WireSource::Const(n));
        }
        if let Some(from) = edge_to.get(&(node.node_id.as_str(), pidx)) {
            return pmap
                .get(&(from.node.clone(), from.port))
                .cloned()
                .ok_or_else(|| ForgeError::refused(OP, "edges", "unresolved upstream port"));
        }
        if node.node_id == src.entry {
            if let Some(wname) = entry_free_inputs.get(&pidx) {
                return Ok(WireSource::Wire {
                    name: wname.clone(),
                    lo: input_min,
                    hi: input_max,
                });
            }
        }
        Err(ForgeError::refused(OP, "inputs", "missing input binding"))
    };

    let mut used_names: BTreeSet<String> = wires.iter().map(|w| w.name.clone()).collect();
    for nid in topo {
        let node = by_id[nid];
        let mut wname = format!("n_{}", node.node_id.replace('-', "_"));
        while !used_names.insert(wname.clone()) {
            wname.push('_');
        }
        match node.capability_ref.as_str() {
            "pathway.op.neg@1" => {
                let a = resolve_port(node, 0, &port_map)?;
                let out_src = match a {
                    WireSource::Const(c) => WireSource::Const(-c),
                    WireSource::Wire { name, lo, hi } => {
                        let (nlo, nhi) = (-hi, -lo);
                        wires.push(Wire::affine(
                            wname.clone(),
                            WireSpec::BoundedInt { min: nlo, max: nhi },
                            Decimal::ZERO,
                            &[(name.as_str(), Decimal::int(-1))],
                        ));
                        WireSource::Wire {
                            name: wname,
                            lo: nlo,
                            hi: nhi,
                        }
                    }
                };
                port_map.insert((node.node_id.clone(), 0), out_src);
            }
            "pathway.op.add@1" => {
                let a = resolve_port(node, 0, &port_map)?;
                let b = resolve_port(node, 1, &port_map)?;
                let out_src = match (a, b) {
                    (WireSource::Const(x), WireSource::Const(y)) => WireSource::Const(x + y),
                    (WireSource::Wire { name, lo, hi }, WireSource::Const(c))
                    | (WireSource::Const(c), WireSource::Wire { name, lo, hi }) => {
                        let (nlo, nhi) = (lo + c, hi + c);
                        wires.push(Wire::affine(
                            wname.clone(),
                            WireSpec::BoundedInt { min: nlo, max: nhi },
                            Decimal::int(c),
                            &[(name.as_str(), Decimal::int(1))],
                        ));
                        WireSource::Wire {
                            name: wname,
                            lo: nlo,
                            hi: nhi,
                        }
                    }
                    (
                        WireSource::Wire {
                            name: na,
                            lo: la,
                            hi: ha,
                        },
                        WireSource::Wire {
                            name: nb,
                            lo: lb,
                            hi: hb,
                        },
                    ) => {
                        let (nlo, nhi) = (la + lb, ha + hb);
                        if na == nb {
                            wires.push(Wire::affine(
                                wname.clone(),
                                WireSpec::BoundedInt { min: nlo, max: nhi },
                                Decimal::ZERO,
                                &[(na.as_str(), Decimal::int(2))],
                            ));
                        } else {
                            wires.push(Wire::affine(
                                wname.clone(),
                                WireSpec::BoundedInt { min: nlo, max: nhi },
                                Decimal::ZERO,
                                &[(na.as_str(), Decimal::int(1)), (nb.as_str(), Decimal::int(1))],
                            ));
                        }
                        WireSource::Wire {
                            name: wname,
                            lo: nlo,
                            hi: nhi,
                        }
                    }
                };
                port_map.insert((node.node_id.clone(), 0), out_src);
            }
            "pathway.op.mul@1" => {
                let a = resolve_port(node, 0, &port_map)?;
                let b = resolve_port(node, 1, &port_map)?;
                let out_src = match (a, b) {
                    (WireSource::Const(x), WireSource::Const(y)) => WireSource::Const(x * y),
                    (WireSource::Wire { name, lo, hi }, WireSource::Const(c))
                    | (WireSource::Const(c), WireSource::Wire { name, lo, hi }) => {
                        let p1 = lo * c;
                        let p2 = hi * c;
                        let (nlo, nhi) = (p1.min(p2), p1.max(p2));
                        wires.push(Wire::affine(
                            wname.clone(),
                            WireSpec::BoundedInt { min: nlo, max: nhi },
                            Decimal::ZERO,
                            &[(name.as_str(), Decimal::int(c))],
                        ));
                        WireSource::Wire {
                            name: wname,
                            lo: nlo,
                            hi: nhi,
                        }
                    }
                    (WireSource::Wire { .. }, WireSource::Wire { .. }) => {
                        return Err(ForgeError::refused(
                            OP,
                            "capability_ref",
                            "non-linear wire*wire multiply cannot lower to an affine weight-space circuit",
                        ));
                    }
                };
                port_map.insert((node.node_id.clone(), 0), out_src);
            }
            other => {
                return Err(ForgeError::refused(
                    OP,
                    "capability_ref",
                    format!("capability `{other}` is not an affine weight-space lowering op"),
                ));
            }
        }
    }

    let mut outputs = Vec::with_capacity(src.outputs.len());
    for (oi, out_port) in src.outputs.iter().enumerate() {
        let resolved = port_map
            .get(&(out_port.node.clone(), out_port.port))
            .ok_or_else(|| ForgeError::refused(OP, "outputs", "output port missing"))?;
        match resolved {
            WireSource::Wire { name, .. } => outputs.push(name.clone()),
            WireSource::Const(c) => {
                let wname = format!("const_out_{oi}");
                wires.push(Wire::affine(
                    wname.clone(),
                    WireSpec::BoundedInt { min: *c, max: *c },
                    Decimal::int(*c),
                    &[],
                ));
                outputs.push(wname);
            }
        }
    }

    let circuit = Circuit { wires, outputs };
    let core_source = CoreSource {
        circuit,
        numeric_profile,
        domain: None,
        sample: None,
    };
    let reference = PathwayReference {
        compiled,
        table: Table::builtin()?,
    };
    compile_core(&core_source, &reference)
}

/// Piecewise-linear reflex family eligible for direct ReLU Weight-Space lowering (Forge Primitives v3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PiecewiseReflex {
    /// `max(0, slope * x + bias)`
    ReluAffine { slope: i64, bias: i64 },
    /// `abs(slope * x + bias) = relu(u) + relu(-u)`
    AbsAffine { slope: i64, bias: i64 },
    /// `clamp(slope * x + bias, lo, hi) = lo + relu(u - lo) - relu(u - hi)`
    ClampAffine {
        slope: i64,
        bias: i64,
        lo: i64,
        hi: i64,
    },
}

struct PiecewiseReference {
    reflex: PiecewiseReflex,
}

impl NativeReference for PiecewiseReference {
    fn eval(&self, inputs: &[i64], outputs: &mut [i64]) -> bool {
        if inputs.len() != 1 || outputs.len() != 1 {
            return false;
        }
        let x = inputs[0];
        outputs[0] = match self.reflex {
            PiecewiseReflex::ReluAffine { slope, bias } => (slope * x + bias).max(0),
            PiecewiseReflex::AbsAffine { slope, bias } => (slope * x + bias).abs(),
            PiecewiseReflex::ClampAffine {
                slope,
                bias,
                lo,
                hi,
            } => (slope * x + bias).clamp(lo, hi),
        };
        true
    }
}

/// Lower a piecewise-linear reflex (`ReluAffine`, `AbsAffine`, `ClampAffine`)
/// directly into a three-way qualified [`CoreCompilation`] (`native_integer` +
/// `sparse_tensor` ReLU layers) ready for batched GPU/tensor execution in CERE.
pub fn lower_piecewise_to_weight_space(
    reflex: PiecewiseReflex,
    input_min: i64,
    input_max: i64,
    numeric_profile: NumericProfile,
) -> Result<CoreCompilation> {
    if input_min > input_max {
        return Err(ForgeError::refused(OP, "input_range", "input_min must be <= input_max"));
    }
    let range_affine = |slope: i64, bias: i64| -> (i64, i64) {
        let a = slope.saturating_mul(input_min).saturating_add(bias);
        let b = slope.saturating_mul(input_max).saturating_add(bias);
        (a.min(b), a.max(b))
    };

    let mut wires = vec![Wire::input(
        "in_0",
        WireSpec::BoundedInt {
            min: input_min,
            max: input_max,
        },
    )];
    let out_name = match reflex {
        PiecewiseReflex::ReluAffine { slope, bias } => {
            let (ulo, uhi) = range_affine(slope, bias);
            wires.push(Wire::affine(
                "u",
                WireSpec::BoundedInt { min: ulo, max: uhi },
                Decimal::int(bias),
                &[("in_0", Decimal::int(slope))],
            ));
            wires.push(Wire::relu(
                "out",
                WireSpec::BoundedInt {
                    min: 0,
                    max: uhi.max(0),
                },
                "u",
            ));
            "out".to_string()
        }
        PiecewiseReflex::AbsAffine { slope, bias } => {
            let (ulo, uhi) = range_affine(slope, bias);
            let r_pos_max = uhi.max(0);
            let r_neg_max = (-ulo).max(0);
            wires.push(Wire::affine(
                "u_pos",
                WireSpec::BoundedInt { min: ulo, max: uhi },
                Decimal::int(bias),
                &[("in_0", Decimal::int(slope))],
            ));
            wires.push(Wire::affine(
                "u_neg",
                WireSpec::BoundedInt {
                    min: -uhi,
                    max: -ulo,
                },
                Decimal::int(-bias),
                &[("in_0", Decimal::int(-slope))],
            ));
            wires.push(Wire::relu(
                "r_pos",
                WireSpec::BoundedInt {
                    min: 0,
                    max: r_pos_max,
                },
                "u_pos",
            ));
            wires.push(Wire::relu(
                "r_neg",
                WireSpec::BoundedInt {
                    min: 0,
                    max: r_neg_max,
                },
                "u_neg",
            ));
            wires.push(Wire::affine(
                "out",
                WireSpec::BoundedInt {
                    min: 0,
                    max: r_pos_max.saturating_add(r_neg_max),
                },
                Decimal::ZERO,
                &[("r_pos", Decimal::int(1)), ("r_neg", Decimal::int(1))],
            ));
            "out".to_string()
        }
        PiecewiseReflex::ClampAffine {
            slope,
            bias,
            lo,
            hi,
        } => {
            if lo > hi {
                return Err(ForgeError::refused(OP, "clamp", "lo must be <= hi"));
            }
            let (ulo, uhi) = range_affine(slope, bias);
            let (dlo_min, dlo_max) = (ulo - lo, uhi - lo);
            let (dhi_min, dhi_max) = (ulo - hi, uhi - hi);
            wires.push(Wire::affine(
                "d_lo",
                WireSpec::BoundedInt {
                    min: dlo_min,
                    max: dlo_max,
                },
                Decimal::int(bias - lo),
                &[("in_0", Decimal::int(slope))],
            ));
            wires.push(Wire::affine(
                "d_hi",
                WireSpec::BoundedInt {
                    min: dhi_min,
                    max: dhi_max,
                },
                Decimal::int(bias - hi),
                &[("in_0", Decimal::int(slope))],
            ));
            let r_lo_max = dlo_max.max(0);
            let r_hi_max = dhi_max.max(0);
            wires.push(Wire::relu(
                "r_lo",
                WireSpec::BoundedInt {
                    min: 0,
                    max: r_lo_max,
                },
                "d_lo",
            ));
            wires.push(Wire::relu(
                "r_hi",
                WireSpec::BoundedInt {
                    min: 0,
                    max: r_hi_max,
                },
                "d_hi",
            ));
            wires.push(Wire::affine(
                "out",
                WireSpec::BoundedInt {
                    min: lo.saturating_sub(r_hi_max),
                    max: lo.saturating_add(r_lo_max),
                },
                Decimal::int(lo),
                &[("r_lo", Decimal::int(1)), ("r_hi", Decimal::int(-1))],
            ));
            "out".to_string()
        }
    };

    let circuit = Circuit {
        wires,
        outputs: vec![out_name],
    };
    let core_source = CoreSource {
        circuit,
        numeric_profile,
        domain: None,
        sample: None,
    };
    let reference = PiecewiseReference { reflex };
    compile_core(&core_source, &reference)
}

/// Evaluate a qualified [`CoreCompilation`]'s `sparse_tensor` lowering across a
/// batch of inputs and verify exact bitwise agreement against `native_integer`.
pub fn eval_weight_space_batch(
    comp: &CoreCompilation,
    batch: &[Vec<i64>],
) -> Result<Vec<Vec<i64>>> {
    let mut results = Vec::with_capacity(batch.len());
    for (idx, inp) in batch.iter().enumerate() {
        let native_out = comp
            .body
            .native_integer
            .run(inp)
            .map_err(|e| ForgeError::refused(OP, "native_integer", format!("batch[{idx}]: {e:?}")))?;
        let sparse_out = comp
            .body
            .sparse_tensor
            .run(inp)
            .map_err(|e| ForgeError::refused(OP, "sparse_tensor", format!("batch[{idx}]: {e:?}")))?;
        if native_out != sparse_out {
            return Err(ForgeError::refused(
                OP,
                "equivalence",
                format!("batch[{idx}] mismatch: native={native_out:?} != sparse={sparse_out:?}"),
            ));
        }
        results.push(sparse_out);
    }
    Ok(results)
}
