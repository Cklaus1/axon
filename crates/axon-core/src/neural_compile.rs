//! Native `.ax` refinement-typed -> fixed-weight neural-weights compiler backend (Option E).
//!
//! Lowers pure, bounded Axon functions (using `type Name = int where _ >= lo && _ <= hi`
//! refinement types or `requires` clauses for exact integer domain bounds) directly into:
//!   1. Canonical `axon.neural_ir/1` JSON IR (100% schema-compatible with
//!      `tools/forge_inkling_eval/axon_neural_compiler.py`),
//!   2. Exact zero-training frozen `f64` ReLU neural layer weights,
//!   3. Standard HuggingFace `weights.safetensors` + SHA-256 `manifest.json`
//!      (zero new crate dependencies; directly loadable by `safetensors.torch.load_file`),
//!   4. Pure-Rust ReLU forward evaluator + differential verification against `interp.rs`
//!      (`WrongAcc == 0`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::path::Path;

use serde_json::{json, Map as JsonMap, Value as JsonValue};
use sha2::{Digest, Sha256};

use crate::ast::{AxonType, BinOp, Expr, FnDef, Item, Literal, Program, UnaryOp};

pub const SCHEMA_IR: &str = "axon.neural_ir/1";
pub const SCHEMA_MANIFEST: &str = "axon.neural_compiler_manifest/1";
pub const BACKEND_RELU_TENSOR: &str = "relu_tensor_v1";

#[derive(Debug, Clone)]
pub struct NeuralCompileError {
    pub message: String,
}

impl NeuralCompileError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
        }
    }
}

impl fmt::Display for NeuralCompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "neural-compile error: {}", self.message)
    }
}

impl std::error::Error for NeuralCompileError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParamDomain {
    Bool,
    BoundedInt { min_val: i64, max_val: i64 },
}

#[derive(Debug, Clone)]
pub struct InputDecl {
    pub name: String,
    pub domain: ParamDomain,
}

#[derive(Debug, Clone)]
pub struct IrOp {
    pub dst: String,
    pub op: String,
    pub args: Vec<String>,
    pub const_bool: Option<bool>,
    pub const_int: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct Step1Layer {
    pub w_lin: Vec<f64>, // [n_slots, n_slots]
    pub b_lin: Vec<f64>, // [n_slots]
    pub w1: Vec<f64>,    // [h_dim, n_slots]
    pub b1: Vec<f64>,    // [h_dim]
    pub w2: Vec<f64>,    // [n_slots, h_dim]
    pub h_dim: usize,
}

#[derive(Debug, Clone)]
pub struct Select2Layer {
    pub s1: Vec<f64>,  // [4, n_slots]
    pub s2h: Vec<f64>, // [4, 4]
    pub s2s: Vec<f64>, // [4, n_slots]
    pub sb2: Vec<f64>, // [4]
    pub s3: Vec<f64>,  // [n_slots, 4]
}

#[derive(Debug, Clone)]
pub enum CompiledLayer {
    Step1(Step1Layer),
    Select2(Select2Layer),
}

#[derive(Debug, Clone)]
pub struct CompiledNeuralArtifact {
    pub fn_name: String,
    pub overflow_policy: String,
    pub min_val: i64,
    pub max_val: i64,
    pub max_steps: usize,
    pub inputs: Vec<InputDecl>,
    pub ops: Vec<IrOp>,
    pub output_name: String,
    pub slot_of: HashMap<String, usize>,
    pub n_slots: usize,
    pub layers: Vec<CompiledLayer>,
    pub canonical_ir: JsonValue,
}

#[derive(Debug, Clone)]
pub struct ArtifactWriteSummary {
    pub out_dir: String,
    pub weights_path: String,
    pub manifest_path: String,
    pub source_sha256: String,
    pub weights_sha256: String,
    pub param_count: usize,
}

#[derive(Debug, Clone)]
pub struct VerifySummary {
    pub ok: bool,
    pub wrong_acc: usize,
    pub total_cases: usize,
}

impl CompiledNeuralArtifact {
    pub fn param_count(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| match layer {
                CompiledLayer::Step1(l) => {
                    l.w_lin.len() + l.b_lin.len() + l.w1.len() + l.b1.len() + l.w2.len()
                }
                CompiledLayer::Select2(l) => {
                    l.s1.len() + l.s2h.len() + l.s2s.len() + l.sb2.len() + l.s3.len()
                }
            })
            .sum()
    }
}

fn as_signed_int_literal(expr: &Expr) -> Option<i64> {
    match expr {
        Expr::Literal(Literal::Int(n)) => Some(*n),
        Expr::UnaryOp {
            op: UnaryOp::Neg,
            operand,
        } => match operand.as_ref() {
            Expr::Literal(Literal::Int(n)) => n.checked_neg(),
            _ => None,
        },
        _ => None,
    }
}

fn len_call_param(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::Call { callee, args, .. } => {
            if let Expr::Ident(fn_name) = callee.as_ref() {
                if fn_name == "len" && args.len() == 1 {
                    if let Expr::Ident(param) = &args[0] {
                        return Some(param.as_str());
                    }
                }
            }
            None
        }
        Expr::MethodCall {
            receiver,
            method,
            args,
        } => {
            if method == "len" && args.is_empty() {
                if let Expr::Ident(param) = receiver.as_ref() {
                    return Some(param.as_str());
                }
            }
            None
        }
        _ => None,
    }
}

fn flip_cmp(op: &BinOp) -> Option<BinOp> {
    match op {
        BinOp::Lt => Some(BinOp::Gt),
        BinOp::LtEq => Some(BinOp::GtEq),
        BinOp::Gt => Some(BinOp::Lt),
        BinOp::GtEq => Some(BinOp::LtEq),
        BinOp::Eq => Some(BinOp::Eq),
        _ => None,
    }
}

/// Exact `i64` conjunction decoder for `ident OP K` (handles negative literals like `-5`).
fn decode_int_conjunction(expr: &Expr) -> Option<Vec<(String, BinOp, i64)>> {
    fn collect(expr: &Expr, out: &mut Vec<(String, BinOp, i64)>) -> bool {
        if let Expr::BinOp {
            op: BinOp::And,
            left,
            right,
        } = expr
        {
            return collect(left, out) && collect(right, out);
        }
        if let Expr::BinOp { op, left, right } = expr {
            if let (Expr::Ident(name), Some(val)) = (left.as_ref(), as_signed_int_literal(right)) {
                out.push((name.clone(), op.clone(), val));
                return true;
            }
            if let (Some(val), Expr::Ident(name)) = (as_signed_int_literal(left), right.as_ref()) {
                if let Some(flipped) = flip_cmp(op) {
                    out.push((name.clone(), flipped, val));
                    return true;
                }
            }
        }
        false
    }
    let mut atoms = Vec::new();
    if collect(expr, &mut atoms) && !atoms.is_empty() {
        Some(atoms)
    } else {
        None
    }
}

/// Extract `[min_val, max_val]` for `ident` from a conjunction predicate (e.g. `_ >= -5 && _ <= 5`).
fn extract_int_bounds_for_ident(expr: &Expr, target_ident: &str) -> Option<(i64, i64)> {
    let atoms = decode_int_conjunction(expr)?;
    let mut lo: Option<i64> = None;
    let mut hi: Option<i64> = None;
    for (ident, op, v) in atoms {
        if ident != target_ident {
            continue;
        }
        match op {
            BinOp::GtEq => lo = Some(lo.map_or(v, |cur| cur.max(v))),
            BinOp::Gt => lo = Some(lo.map_or(v.saturating_add(1), |cur| cur.max(v.saturating_add(1)))),
            BinOp::LtEq => hi = Some(hi.map_or(v, |cur| cur.min(v))),
            BinOp::Lt => hi = Some(hi.map_or(v.saturating_sub(1), |cur| cur.min(v.saturating_sub(1)))),
            BinOp::Eq => {
                lo = Some(lo.map_or(v, |cur| cur.max(v)));
                hi = Some(hi.map_or(v, |cur| cur.min(v)));
            }
            _ => {}
        }
    }
    match (lo, hi) {
        (Some(l), Some(h)) if l <= h => Some((l, h)),
        _ => None,
    }
}

fn collect_refinement_bounds(program: &Program) -> HashMap<String, (i64, i64)> {
    let mut map = HashMap::new();
    for item in &program.items {
        if let Item::RefineDef(r) = item {
            if matches!(&r.base, AxonType::Named(b) if b == "int" || b == "i64" || b == "i32") {
                if let Some(bounds) = extract_int_bounds_for_ident(&r.predicate, "_") {
                    map.insert(r.name.clone(), bounds);
                }
            }
        }
    }
    map
}

/// Detect `requires len(p) == K` (or `K == len(p)`) clauses and return exact fixed
/// lengths for each parameter (only `1 <= K <= 64` is accepted; conflicting lengths fail closed).
pub fn extract_requires_len_bounds(
    fn_def: &FnDef,
) -> Result<HashMap<String, usize>, NeuralCompileError> {
    fn collect_len<'a>(expr: &'a Expr, out: &mut Vec<(&'a str, i64)>) {
        if let Expr::BinOp {
            op: BinOp::And,
            left,
            right,
        } = expr
        {
            collect_len(left, out);
            collect_len(right, out);
            return;
        }
        if let Expr::BinOp {
            op: BinOp::Eq,
            left,
            right,
        } = expr
        {
            if let (Some(p), Some(k)) = (len_call_param(left), as_signed_int_literal(right)) {
                out.push((p, k));
            } else if let (Some(k), Some(p)) = (as_signed_int_literal(left), len_call_param(right)) {
                out.push((p, k));
            }
        }
    }
    let mut map: HashMap<String, usize> = HashMap::new();
    for req in &fn_def.requires {
        let mut pairs = Vec::new();
        collect_len(&req.expr, &mut pairs);
        for (p, k) in pairs {
            if p.is_empty() || k == i64::MIN {
                continue;
            }
            if (1..=64).contains(&k) {
                let k_u = k as usize;
                if let Some(&prev) = map.get(p) {
                    if prev != k_u {
                        return Err(NeuralCompileError::new(format!(
                            "conflicting fixed length constraints for `{p}`: {prev} vs {k_u}"
                        )));
                    }
                }
                map.insert(p.to_string(), k_u);
            }
        }
    }
    Ok(map)
}

fn extract_requires_bounds(fn_def: &FnDef) -> HashMap<String, (i64, i64)> {
    let mut lo_map: HashMap<String, i64> = HashMap::new();
    let mut hi_map: HashMap<String, i64> = HashMap::new();
    for req in &fn_def.requires {
        if let Some(atoms) = decode_int_conjunction(&req.expr) {
            for (ident, op, v) in atoms {
                match op {
                    BinOp::GtEq => {
                        lo_map
                            .entry(ident)
                            .and_modify(|cur| *cur = (*cur).max(v))
                            .or_insert(v);
                    }
                    BinOp::Gt => {
                        let lo_v = v.saturating_add(1);
                        lo_map
                            .entry(ident)
                            .and_modify(|cur| *cur = (*cur).max(lo_v))
                            .or_insert(lo_v);
                    }
                    BinOp::LtEq => {
                        hi_map
                            .entry(ident)
                            .and_modify(|cur| *cur = (*cur).min(v))
                            .or_insert(v);
                    }
                    BinOp::Lt => {
                        let hi_v = v.saturating_sub(1);
                        hi_map
                            .entry(ident)
                            .and_modify(|cur| *cur = (*cur).min(hi_v))
                            .or_insert(hi_v);
                    }
                    _ => {}
                }
            }
        }
    }
    let mut out = HashMap::new();
    for (k, lo) in lo_map {
        if let Some(&hi) = hi_map.get(&k) {
            if lo <= hi {
                out.insert(k, (lo, hi));
            }
        }
    }
    out
}

struct Lowerer {
    ops: Vec<IrOp>,
    counter: usize,
    min_val: i64,
    max_val: i64,
    overflow_policy: String,
    array_params: HashMap<String, usize>,
}

impl Lowerer {
    fn new(min_val: i64, max_val: i64, overflow_policy: String) -> Self {
        Self {
            ops: Vec::new(),
            counter: 0,
            min_val,
            max_val,
            overflow_policy,
            array_params: HashMap::new(),
        }
    }

    fn fresh(&mut self, prefix: &str) -> String {
        let name = format!("__{prefix}_{}", self.counter);
        self.counter += 1;
        name
    }

    fn emit_const_int(&mut self, v: i64) -> Result<String, NeuralCompileError> {
        if self.overflow_policy == "reject" && (v < self.min_val || v > self.max_val) {
            return Err(NeuralCompileError::new(format!(
                "integer literal {v} outside declared bounds [{}, {}] under overflow_policy='reject'",
                self.min_val, self.max_val
            )));
        }
        let dst = self.fresh("c");
        self.ops.push(IrOp {
            dst: dst.clone(),
            op: "const".into(),
            args: vec![],
            const_bool: None,
            const_int: Some(v),
        });
        Ok(dst)
    }

    fn emit_const_bool(&mut self, v: bool) -> String {
        let dst = self.fresh("b");
        self.ops.push(IrOp {
            dst: dst.clone(),
            op: "const".into(),
            args: vec![],
            const_bool: Some(v),
            const_int: None,
        });
        dst
    }

    fn emit_op(&mut self, op: &str, args: Vec<String>) -> String {
        let dst = self.fresh(op);
        self.ops.push(IrOp {
            dst: dst.clone(),
            op: op.into(),
            args,
            const_bool: None,
            const_int: None,
        });
        dst
    }

    fn lower_expr(
        &mut self,
        expr: &Expr,
        env: &mut HashMap<String, String>,
    ) -> Result<String, NeuralCompileError> {
        match expr {
            Expr::Literal(Literal::Bool(b)) => Ok(self.emit_const_bool(*b)),
            Expr::Literal(Literal::Int(i)) => self.emit_const_int(*i),
            Expr::Index { receiver, index } => {
                if let Expr::Ident(name) = receiver.as_ref() {
                    if let Some(&k) = self.array_params.get(name) {
                        let idx = as_signed_int_literal(index).ok_or_else(|| {
                            NeuralCompileError::new(format!(
                                "dynamic index on fixed-length array `{name}` is not supported in neural-compile"
                            ))
                        })?;
                        if idx < 0 || idx >= k as i64 {
                            return Err(NeuralCompileError::new(format!(
                                "index {idx} out of bounds for fixed-length array `{name}` of length {k}"
                            )));
                        }
                        return Ok(format!("{name}__{idx}"));
                    }
                }
                return Err(NeuralCompileError::new(format!(
                    "indexing `{:?}` is unsupported in neural-compile",
                    receiver
                )));
            }
            Expr::Ident(name) => env
                .get(name)
                .cloned()
                .ok_or_else(|| NeuralCompileError::new(format!("undefined identifier `{name}`"))),
            Expr::UnaryOp { op, operand } => {
                let inner = self.lower_expr(operand, env)?;
                match op {
                    UnaryOp::Not => Ok(self.emit_op("not", vec![inner])),
                    UnaryOp::Neg => {
                        let zero = self.emit_const_int(0)?;
                        Ok(self.emit_op("sub", vec![zero, inner]))
                    }
                    _ => Err(NeuralCompileError::new(format!(
                        "unsupported unary op `{op:?}` in neural-compile"
                    ))),
                }
            }
            Expr::BinOp { op, left, right } => {
                let l = self.lower_expr(left, env)?;
                let r = self.lower_expr(right, env)?;
                let ir_op = match op {
                    BinOp::And => "and",
                    BinOp::Or => "or",
                    BinOp::BitXor => "xor",
                    BinOp::Eq => "eq",
                    BinOp::NotEq => {
                        let eq_dst = self.emit_op("eq", vec![l, r]);
                        return Ok(self.emit_op("not", vec![eq_dst]));
                    }
                    BinOp::Lt => "lt",
                    BinOp::LtEq => "le",
                    BinOp::Gt => "gt",
                    BinOp::GtEq => "ge",
                    BinOp::Add => "add",
                    BinOp::Sub => "sub",
                    _ => {
                        return Err(NeuralCompileError::new(format!(
                            "unsupported binary op `{op:?}` in neural-compile"
                        )));
                    }
                };
                Ok(self.emit_op(ir_op, vec![l, r]))
            }
            Expr::If { cond, then, else_ } => {
                let else_expr = else_.as_deref().ok_or_else(|| {
                    NeuralCompileError::new("`if` without `else` is unsupported in neural-compile")
                })?;
                let c = self.lower_expr(cond, env)?;
                let mut then_env = env.clone();
                let t = self.lower_expr(then, &mut then_env)?;
                let mut else_env = env.clone();
                let e = self.lower_expr(else_expr, &mut else_env)?;
                Ok(self.emit_op("select", vec![c, t, e]))
            }
            Expr::Let { name, value, .. } => {
                let v = self.lower_expr(value, env)?;
                env.insert(name.clone(), v.clone());
                Ok(v)
            }
            Expr::Block(stmts) => {
                if stmts.is_empty() {
                    return Err(NeuralCompileError::new(
                        "empty block cannot produce a neural-compiled scalar value",
                    ));
                }
                let mut block_env = env.clone();
                let mut last = String::new();
                for s in stmts {
                    last = self.lower_expr(&s.expr, &mut block_env)?;
                }
                Ok(last)
            }
            Expr::Return(Some(inner)) => self.lower_expr(inner, env),
            other => Err(NeuralCompileError::new(format!(
                "unsupported AST expression in neural-compile: {other:?}"
            ))),
        }
    }
}

/// Allocate SSA register slots with lifetime-aware reuse (recycling dead temporaries).
/// Returns the slot mapping and the total number of distinct slots required. `src` and `dst`
/// never alias: a dead temporary is freed only *after* its successor `op.dst` is assigned.
pub fn allocate_slots_colored(
    inputs: &[InputDecl],
    ops: &[IrOp],
    output_name: &str,
) -> (HashMap<String, usize>, usize) {
    let mut slot_of: HashMap<String, usize> = HashMap::new();
    let mut next_free: usize = 0;
    for inp in inputs {
        slot_of.insert(inp.name.clone(), next_free);
        next_free += 1;
    }
    // Compute last-use index for every temp, with the output staying live through the end.
    let mut last_use: HashMap<String, usize> = HashMap::new();
    let total = ops.len();
    for (i, op) in ops.iter().enumerate() {
        for a in &op.args {
            if let Some(v) = last_use.get_mut(a) {
                *v = i;
            }
        }
        last_use.insert(op.dst.clone(), i);
    }
    if !output_name.is_empty() {
        last_use.insert(output_name.to_string(), total);
    }
    let mut free_slots: Vec<(usize, String)> = Vec::new();
    let occupied: HashSet<String> = inputs
        .iter()
        .map(|i| i.name.clone())
        .chain(std::iter::once(output_name.to_string()))
        .collect();
    let mut used_max = slot_of.len();
    for (name, s) in &slot_of {
        if occupied.contains(name) && s + 1 > used_max {
            used_max = s + 1;
        }
    }
    for (i, op) in ops.iter().enumerate() {
        // 1. Assign dst: recycle a free slot if the same name was previously freed, else new slot
        let dst_slot = if let Some(&s) = slot_of.get(&op.dst) {
            s
        } else if let Some((s, _)) = free_slots.pop() {
            s
        } else {
            let s = next_free;
            next_free += 1;
            s
        };
        slot_of.insert(op.dst.clone(), dst_slot);
        // 2. Free dead temps only after dst is assigned so src and dst never alias.
        for a in &op.args {
            if occupied.contains(a.as_str()) || a == &op.dst {
                continue;
            }
            let last = match last_use.get(a) {
                Some(&lu) => lu,
                None => continue,
            };
            if last != i {
                continue;
            }
            if let Some(&s) = slot_of.get(a) {
                if s != dst_slot && !free_slots.iter().any(|(fs, _)| *fs == s) {
                    free_slots.push((s, a.clone()));
                }
            }
        }
    }
    (slot_of, next_free.max(used_max))
}

fn synthesize_layers(
    n_slots: usize,
    slot_of: &HashMap<String, usize>,
    ops: &[IrOp],
    min_val: i64,
    max_val: i64,
    overflow_policy: &str,
) -> Vec<CompiledLayer> {
    let lo = min_val as f64;
    let hi = max_val as f64;
    let base_bound = min_val.unsigned_abs().max(max_val.unsigned_abs()) as f64;
    // Under `reject`, unclamped intermediate sums/diffs can exceed `[min_val, max_val]`
    // before final output domain checking; compute exact per-SSA-register magnitude upper
    // bounds keyed by SSA name (safe under slot coloring!) so `select2`'s `big_m` strictly
    // dominates every reachable intermediate.
    let mut reg_abs_bound: HashMap<&str, f64> = HashMap::new();
    for node in ops {
        let arg_bound = |idx: usize| -> f64 {
            reg_abs_bound
                .get(node.args[idx].as_str())
                .copied()
                .unwrap_or(base_bound)
        };
        let b = match node.op.as_str() {
            "const" => {
                if node.const_bool.is_some() {
                    1.0
                } else {
                    let v = (node.const_int.unwrap_or(0) as f64).abs();
                    if overflow_policy == "clamp" {
                        v.min(base_bound)
                    } else {
                        v
                    }
                }
            }
            "copy" => arg_bound(0),
            "not" | "and" | "or" | "xor" | "eq" | "lt" | "le" | "gt" | "ge" => 1.0,
            "add" | "sub" => {
                if overflow_policy == "clamp" {
                    base_bound
                } else {
                    arg_bound(0) + arg_bound(1)
                }
            }
            "select" => arg_bound(1).max(arg_bound(2)),
            _ => base_bound,
        };
        reg_abs_bound.insert(node.dst.as_str(), b);
    }
    let mut layers = Vec::with_capacity(ops.len());
    let mut slot_dirty = vec![false; n_slots];

    for node in ops {
        let dst = slot_of[&node.dst];
        let args: Vec<usize> = node.args.iter().map(|a| slot_of[a]).collect();

        if node.op == "select" {
            if slot_dirty[dst] {
                // Clear recycled destination slot before additive Select2 residual.
                let mut clear_w = vec![0.0_f64; n_slots * n_slots];
                clear_w[dst * n_slots + dst] = -1.0;
                layers.push(CompiledLayer::Step1(Step1Layer {
                    w_lin: clear_w,
                    b_lin: vec![0.0_f64; n_slots],
                    w1: vec![0.0_f64; n_slots],
                    b1: vec![0.0_f64; 1],
                    w2: vec![0.0_f64; n_slots],
                    h_dim: 1,
                }));
            }
            let (c_i, a_i, b_i) = (args[0], args[1], args[2]);
            let a_bound = reg_abs_bound.get(node.args[1].as_str()).copied().unwrap_or(base_bound);
            let b_bound = reg_abs_bound.get(node.args[2].as_str()).copied().unwrap_or(base_bound);
            let big_m = a_bound.max(b_bound).max(base_bound) + 1.0;
            let mut s1 = vec![0.0_f64; 4 * n_slots];
            s1[0 * n_slots + a_i] = 1.0;
            s1[1 * n_slots + a_i] = -1.0;
            s1[2 * n_slots + b_i] = 1.0;
            s1[3 * n_slots + b_i] = -1.0;

            let mut s2h = vec![0.0_f64; 16];
            for d in 0..4 {
                s2h[d * 4 + d] = 1.0;
            }
            let mut s2s = vec![0.0_f64; 4 * n_slots];
            s2s[0 * n_slots + c_i] = big_m;
            s2s[1 * n_slots + c_i] = big_m;
            s2s[2 * n_slots + c_i] = -big_m;
            s2s[3 * n_slots + c_i] = -big_m;
            let sb2 = vec![-big_m, -big_m, 0.0, 0.0];

            let mut s3 = vec![0.0_f64; n_slots * 4];
            s3[dst * 4 + 0] = 1.0;
            s3[dst * 4 + 1] = -1.0;
            s3[dst * 4 + 2] = 1.0;
            s3[dst * 4 + 3] = -1.0;

            layers.push(CompiledLayer::Select2(Select2Layer {
                s1,
                s2h,
                s2s,
                sb2,
                s3,
            }));
            slot_dirty[dst] = true;
            continue;
        }

        let h_dim = match node.op.as_str() {
            "eq" => 4,
            "lt" | "le" | "gt" | "ge" | "add" | "sub" => 2,
            _ => 1,
        };
        let mut w_lin = vec![0.0_f64; n_slots * n_slots];
        if slot_dirty[dst] {
            // Cancel prior value in recycled slot under additive residual update `x + W_lin x`.
            w_lin[dst * n_slots + dst] = -1.0;
        }
        let mut b_lin = vec![0.0_f64; n_slots];
        let mut w1 = vec![0.0_f64; h_dim * n_slots];
        let mut b1 = vec![0.0_f64; h_dim];
        let mut w2 = vec![0.0_f64; n_slots * h_dim];

        match node.op.as_str() {
            "const" => {
                let mut val_f = if let Some(bv) = node.const_bool {
                    if bv { 1.0 } else { 0.0 }
                } else {
                    node.const_int.unwrap_or(0) as f64
                };
                if overflow_policy == "clamp" && node.const_bool.is_none() {
                    val_f = val_f.clamp(lo, hi);
                }
                b_lin[dst] = val_f;
            }
            "copy" => {
                w_lin[dst * n_slots + args[0]] = 1.0;
            }
            "not" => {
                w_lin[dst * n_slots + args[0]] = -1.0;
                b_lin[dst] = 1.0;
            }
            "and" => {
                w1[0 * n_slots + args[0]] += 1.0;
                w1[0 * n_slots + args[1]] += 1.0;
                b1[0] = -1.0;
                w2[dst * h_dim + 0] = 1.0;
            }
            "or" => {
                w_lin[dst * n_slots + args[0]] += 1.0;
                w_lin[dst * n_slots + args[1]] += 1.0;
                w1[0 * n_slots + args[0]] += 1.0;
                w1[0 * n_slots + args[1]] += 1.0;
                b1[0] = -1.0;
                w2[dst * h_dim + 0] = -1.0;
            }
            "xor" => {
                w_lin[dst * n_slots + args[0]] += 1.0;
                w_lin[dst * n_slots + args[1]] += 1.0;
                w1[0 * n_slots + args[0]] += 1.0;
                w1[0 * n_slots + args[1]] += 1.0;
                b1[0] = -1.0;
                w2[dst * h_dim + 0] = -2.0;
            }
            "ge" => {
                w1[0 * n_slots + args[0]] += 1.0;
                w1[0 * n_slots + args[1]] -= 1.0;
                b1[0] = 1.0;
                w1[1 * n_slots + args[0]] += 1.0;
                w1[1 * n_slots + args[1]] -= 1.0;
                b1[1] = 0.0;
                w2[dst * h_dim + 0] = 1.0;
                w2[dst * h_dim + 1] = -1.0;
            }
            "le" => {
                w1[0 * n_slots + args[1]] += 1.0;
                w1[0 * n_slots + args[0]] -= 1.0;
                b1[0] = 1.0;
                w1[1 * n_slots + args[1]] += 1.0;
                w1[1 * n_slots + args[0]] -= 1.0;
                b1[1] = 0.0;
                w2[dst * h_dim + 0] = 1.0;
                w2[dst * h_dim + 1] = -1.0;
            }
            "lt" => {
                w1[0 * n_slots + args[1]] += 1.0;
                w1[0 * n_slots + args[0]] -= 1.0;
                b1[0] = 0.0;
                w1[1 * n_slots + args[1]] += 1.0;
                w1[1 * n_slots + args[0]] -= 1.0;
                b1[1] = -1.0;
                w2[dst * h_dim + 0] = 1.0;
                w2[dst * h_dim + 1] = -1.0;
            }
            "gt" => {
                w1[0 * n_slots + args[0]] += 1.0;
                w1[0 * n_slots + args[1]] -= 1.0;
                b1[0] = 0.0;
                w1[1 * n_slots + args[0]] += 1.0;
                w1[1 * n_slots + args[1]] -= 1.0;
                b1[1] = -1.0;
                w2[dst * h_dim + 0] = 1.0;
                w2[dst * h_dim + 1] = -1.0;
            }
            "eq" => {
                b_lin[dst] = 1.0;
                w1[0 * n_slots + args[1]] += 1.0;
                w1[0 * n_slots + args[0]] -= 1.0;
                b1[0] = 0.0;
                w1[1 * n_slots + args[1]] += 1.0;
                w1[1 * n_slots + args[0]] -= 1.0;
                b1[1] = -1.0;
                w1[2 * n_slots + args[0]] += 1.0;
                w1[2 * n_slots + args[1]] -= 1.0;
                b1[2] = 0.0;
                w1[3 * n_slots + args[0]] += 1.0;
                w1[3 * n_slots + args[1]] -= 1.0;
                b1[3] = -1.0;
                w2[dst * h_dim + 0] = -1.0;
                w2[dst * h_dim + 1] = 1.0;
                w2[dst * h_dim + 2] = -1.0;
                w2[dst * h_dim + 3] = 1.0;
            }
            "add" | "sub" => {
                let sgn = if node.op == "add" { 1.0 } else { -1.0 };
                if overflow_policy == "clamp" {
                    b_lin[dst] = lo;
                    w1[0 * n_slots + args[0]] += 1.0;
                    w1[0 * n_slots + args[1]] += sgn;
                    b1[0] = -lo;
                    w1[1 * n_slots + args[0]] += 1.0;
                    w1[1 * n_slots + args[1]] += sgn;
                    b1[1] = -hi;
                    w2[dst * h_dim + 0] = 1.0;
                    w2[dst * h_dim + 1] = -1.0;
                } else {
                    w_lin[dst * n_slots + args[0]] += 1.0;
                    w_lin[dst * n_slots + args[1]] += sgn;
                }
            }
            _ => {}
        }

        layers.push(CompiledLayer::Step1(Step1Layer {
            w_lin,
            b_lin,
            w1,
            b1,
            w2,
            h_dim,
        }));
        slot_dirty[dst] = true;
    }
    layers
}

/// Compile a named (or first pure) function in an Axon `Program` directly into fixed-weight ReLU neural weights.
pub fn compile_program_fn(
    program: &Program,
    fn_name: Option<&str>,
    overflow_policy: &str,
) -> Result<CompiledNeuralArtifact, NeuralCompileError> {
    compile_program_fn_with_options(program, fn_name, overflow_policy, false)
}

/// Like [`compile_program_fn`], but with optional SSA register-liveness slot reuse (`slot_coloring`),
/// which strictly reduces the allocated slot count by recycling dead temporaries.
pub fn compile_program_fn_with_options(
    program: &Program,
    fn_name: Option<&str>,
    overflow_policy: &str,
    slot_coloring: bool,
) -> Result<CompiledNeuralArtifact, NeuralCompileError> {
    if overflow_policy != "clamp" && overflow_policy != "reject" {
        return Err(NeuralCompileError::new(format!(
            "overflow_policy must be 'clamp' or 'reject', got '{overflow_policy}'"
        )));
    }
    let refine_bounds = collect_refinement_bounds(program);
    let target_fn: &FnDef = program
        .items
        .iter()
        .filter_map(|it| match it {
            Item::FnDef(f) => Some(f),
            _ => None,
        })
        .find(|f| match fn_name {
            Some(name) => f.name == name,
            None => f.name != "main",
        })
        .ok_or_else(|| {
            NeuralCompileError::new(format!(
                "function {} not found in program",
                fn_name.unwrap_or("<non-main>")
            ))
        })?;

    // Purity gate: refuse any function declaring side effects
    if let Some(ref eff) = target_fn.effect_row {
        if !eff.effects.is_empty() || eff.row_var.is_some() {
            return Err(NeuralCompileError::new(format!(
                "function `{}` declares effects {:?}; only pure functions can compile to neural weights",
                target_fn.name, eff.effects
            )));
        }
    }

    let req_bounds = extract_requires_bounds(target_fn);
    let req_len_bounds = extract_requires_len_bounds(target_fn)?;
    let mut inputs = Vec::new();
    let mut array_params: HashMap<String, usize> = HashMap::new();
    let mut global_min: i64 = 0;
    let mut global_max: i64 = 1;
    let mut has_int = false;

    for param in &target_fn.params {
        // Expand fixed-length `&[T]` / `&[T;]` array params into scalar `p__idx` inputs
        if let Some(inner) = match &param.ty {
            AxonType::Slice(inner) => Some(inner.as_ref()),
            AxonType::Ref(b) if matches!(**b, AxonType::Slice(_)) => match &**b {
                AxonType::Slice(inner) => Some(inner.as_ref()),
                _ => None,
            },
            _ => None,
        } {
            let domain = match inner {
                AxonType::Named(tname) if tname == "bool" => ParamDomain::Bool,
                AxonType::Named(tname) => {
                    if let Some(&(lo, hi)) = refine_bounds.get(tname) {
                        ParamDomain::BoundedInt {
                            min_val: lo,
                            max_val: hi,
                        }
                    } else if (tname == "int" || tname == "i64" || tname == "i32")
                        && req_bounds.contains_key(&param.name)
                    {
                        let (lo, hi) = req_bounds[&param.name];
                        ParamDomain::BoundedInt {
                            min_val: lo,
                            max_val: hi,
                        }
                    } else {
                        return Err(NeuralCompileError::new(format!(
                            "parameter `{}` (array of `{tname}`) lacks explicit finite bounds",
                            param.name
                        )));
                    }
                }
                other => {
                    return Err(NeuralCompileError::new(format!(
                        "unsupported array element type `{other:?}` in neural-compile"
                    )))
                }
            };
            let k = match req_len_bounds.get(&param.name) {
                Some(&k) if k >= 1 && k <= 64 => k,
                _ => {
                    return Err(NeuralCompileError::new(format!(
                        "array parameter `{}` requires an explicit `len({}) == K` (1 <= K <= 64) to compile",
                        param.name, param.name
                    )))
                }
            };
            if let ParamDomain::BoundedInt { min_val, max_val } = domain.clone() {
                if !has_int {
                    global_min = min_val;
                    global_max = max_val;
                    has_int = true;
                } else {
                    global_min = global_min.min(min_val);
                    global_max = global_max.max(max_val);
                }
            }
            array_params.insert(param.name.clone(), k);
            for idx in 0..k {
                inputs.push(InputDecl {
                    name: format!("{}__{}", param.name, idx),
                    domain: domain.clone(),
                });
            }
            continue;
        }

        let domain = match &param.ty {
            AxonType::Named(tname) if tname == "bool" => ParamDomain::Bool,
            AxonType::Named(tname) => {
                if let Some(&(lo, hi)) = refine_bounds.get(tname) {
                    ParamDomain::BoundedInt {
                        min_val: lo,
                        max_val: hi,
                    }
                } else if (tname == "int" || tname == "i64" || tname == "i32")
                    && req_bounds.contains_key(&param.name)
                {
                    let (lo, hi) = req_bounds[&param.name];
                    ParamDomain::BoundedInt {
                        min_val: lo,
                        max_val: hi,
                    }
                } else {
                    return Err(NeuralCompileError::new(format!(
                        "parameter `{}: {}` lacks explicit finite bounds (use `type T = int where _ >= lo && _ <= hi` or `requires {} >= lo && {} <= hi`)",
                        param.name, tname, param.name, param.name
                    )));
                }
            }
            other => {
                return Err(NeuralCompileError::new(format!(
                    "unsupported parameter type `{other:?}` for `{}` in neural-compile",
                    param.name
                )));
            }
        };
        if let ParamDomain::BoundedInt { min_val, max_val } = domain {
            if !has_int {
                global_min = min_val;
                global_max = max_val;
                has_int = true;
            } else {
                global_min = global_min.min(min_val);
                global_max = global_max.max(max_val);
            }
        }
        inputs.push(InputDecl {
            name: param.name.clone(),
            domain,
        });
    }

    let mut env: HashMap<String, String> = HashMap::new();
    for inp in &inputs {
        env.insert(inp.name.clone(), inp.name.clone());
    }
    let mut lowerer = Lowerer::new(global_min, global_max, overflow_policy.to_string());
    lowerer.array_params = array_params;
    let mut out_name = lowerer.lower_expr(&target_fn.body, &mut env)?;
    if lowerer.ops.is_empty() {
        // Ensure at least one SSA op (e.g. identity `fn id(x: SmallInt) -> int { x }`)
        out_name = lowerer.emit_op("copy", vec![out_name]);
    }

    let mut slot_of: HashMap<String, usize> = HashMap::new();
    let n_slots = if slot_coloring {
        let (mapped, count) = allocate_slots_colored(&inputs, &lowerer.ops, &out_name);
        slot_of = mapped;
        count
    } else {
        for inp in &inputs {
            let idx = slot_of.len();
            slot_of.insert(inp.name.clone(), idx);
        }
        for op in &lowerer.ops {
            let idx = slot_of.len();
            slot_of.insert(op.dst.clone(), idx);
        }
        slot_of.len()
    };
    let layers = synthesize_layers(
        n_slots,
        &slot_of,
        &lowerer.ops,
        global_min,
        global_max,
        overflow_policy,
    );

    let max_steps = lowerer.ops.len().max(1);
    let ir_inputs: Vec<JsonValue> = inputs
        .iter()
        .map(|i| match i.domain {
            ParamDomain::Bool => json!({"name": i.name, "type": {"kind": "bool"}}),
            ParamDomain::BoundedInt { min_val, max_val } => json!({
                "name": i.name,
                "type": {"kind": "bounded_int", "min_val": min_val, "max_val": max_val}
            }),
        })
        .collect();
    let ir_ops: Vec<JsonValue> = lowerer
        .ops
        .iter()
        .map(|o| {
            if o.op == "const" {
                let val = if let Some(b) = o.const_bool {
                    JsonValue::Bool(b)
                } else {
                    json!(o.const_int.unwrap_or(0))
                };
                json!({"dst": o.dst, "op": "const", "value": val})
            } else {
                json!({"dst": o.dst, "op": o.op, "args": o.args})
            }
        })
        .collect();

    let canonical_ir = json!({
        "bounds": {"max_val": global_max, "min_val": global_min},
        "inputs": ir_inputs,
        "max_steps": max_steps,
        "name": target_fn.name,
        "ops": ir_ops,
        "outputs": [out_name],
        "overflow_policy": overflow_policy,
        "schema": SCHEMA_IR
    });

    Ok(CompiledNeuralArtifact {
        fn_name: target_fn.name.clone(),
        overflow_policy: overflow_policy.to_string(),
        min_val: global_min,
        max_val: global_max,
        max_steps,
        inputs,
        ops: lowerer.ops,
        output_name: out_name,
        slot_of,
        n_slots,
        layers,
        canonical_ir,
    })
}

fn matvec(w: &[f64], rows: usize, cols: usize, x: &[f64], b: Option<&[f64]>) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows];
    for r in 0..rows {
        let mut acc = b.map_or(0.0, |bias| bias[r]);
        let row_off = r * cols;
        for c in 0..cols {
            acc += w[row_off + c] * x[c];
        }
        out[r] = acc;
    }
    out
}

/// Pure-Rust forward pass executing ONLY the synthesized fixed-weight ReLU matrices.
pub fn eval_compiled(
    artifact: &CompiledNeuralArtifact,
    input_vals: &[(String, i64)],
) -> Result<i64, NeuralCompileError> {
    let provided: HashMap<&str, i64> = input_vals.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let mut state = vec![0.0_f64; artifact.n_slots];
    for inp in &artifact.inputs {
        let &v = provided.get(inp.name.as_str()).ok_or_else(|| {
            NeuralCompileError::new(format!("missing runtime input `{}`", inp.name))
        })?;
        match inp.domain {
            ParamDomain::Bool => {
                if v != 0 && v != 1 {
                    return Err(NeuralCompileError::new(format!(
                        "bool input `{}` must be 0 or 1, got {v}",
                        inp.name
                    )));
                }
            }
            ParamDomain::BoundedInt { min_val, max_val } => {
                if v < min_val || v > max_val {
                    return Err(NeuralCompileError::new(format!(
                        "input `{}` value {v} outside [{min_val}, {max_val}]",
                        inp.name
                    )));
                }
            }
        }
        state[artifact.slot_of[&inp.name]] = v as f64;
    }

    let n = artifact.n_slots;
    for layer in &artifact.layers {
        match layer {
            CompiledLayer::Step1(l) => {
                let lin = matvec(&l.w_lin, n, n, &state, Some(&l.b_lin));
                let mut h = matvec(&l.w1, l.h_dim, n, &state, Some(&l.b1));
                for v in &mut h {
                    *v = v.max(0.0);
                }
                let nl = matvec(&l.w2, n, l.h_dim, &h, None);
                for i in 0..n {
                    state[i] += lin[i] + nl[i];
                }
            }
            CompiledLayer::Select2(l) => {
                let mut h1 = matvec(&l.s1, 4, n, &state, None);
                for v in &mut h1 {
                    *v = v.max(0.0);
                }
                let p_h = matvec(&l.s2h, 4, 4, &h1, None);
                let p_s = matvec(&l.s2s, 4, n, &state, Some(&l.sb2));
                let mut h2 = vec![0.0_f64; 4];
                for i in 0..4 {
                    h2[i] = (p_h[i] + p_s[i]).max(0.0);
                }
                let delta = matvec(&l.s3, n, 4, &h2, None);
                for i in 0..n {
                    state[i] += delta[i];
                }
            }
        }
    }

    let out_slot = artifact.slot_of[&artifact.output_name];
    let val = state[out_slot].round() as i64;
    if artifact.overflow_policy == "reject" && (val < artifact.min_val || val > artifact.max_val) {
        return Err(NeuralCompileError::new(format!(
            "compiled output {val} outside [{}, {}] under overflow_policy='reject'",
            artifact.min_val, artifact.max_val
        )));
    }
    Ok(val)
}

fn canonicalize_json(v: &JsonValue) -> JsonValue {
    match v {
        JsonValue::Object(map) => {
            let mut sorted = BTreeMap::new();
            for (k, val) in map {
                sorted.insert(k.clone(), canonicalize_json(val));
            }
            let mut out = JsonMap::new();
            for (k, val) in sorted {
                out.insert(k, val);
            }
            JsonValue::Object(out)
        }
        JsonValue::Array(arr) => JsonValue::Array(arr.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        hex.push_str(&format!("{b:02x}"));
    }
    hex
}

/// Write standard HuggingFace `weights.safetensors` + SHA-256 `manifest.json`
/// directly loadable by `tools/forge_inkling_eval/axon_neural_compiler.py`.
pub fn write_artifact(
    artifact: &CompiledNeuralArtifact,
    out_dir: &Path,
) -> Result<ArtifactWriteSummary, NeuralCompileError> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| NeuralCompileError::new(format!("mkdir {} failed: {e}", out_dir.display())))?;

    let mut tensors: BTreeMap<String, (Vec<usize>, Vec<f64>)> = BTreeMap::new();
    let n = artifact.n_slots;
    let mut s1_idx = 0usize;
    let mut sel_idx = 0usize;

    for layer in &artifact.layers {
        match layer {
            CompiledLayer::Step1(l) => {
                tensors.insert(
                    format!("scalar_circuit.step_w_lin.{s1_idx}"),
                    (vec![n, n], l.w_lin.clone()),
                );
                tensors.insert(
                    format!("scalar_circuit.step_b_lin.{s1_idx}"),
                    (vec![n], l.b_lin.clone()),
                );
                tensors.insert(
                    format!("scalar_circuit.step_w1.{s1_idx}"),
                    (vec![l.h_dim, n], l.w1.clone()),
                );
                tensors.insert(
                    format!("scalar_circuit.step_b1.{s1_idx}"),
                    (vec![l.h_dim], l.b1.clone()),
                );
                tensors.insert(
                    format!("scalar_circuit.step_w2.{s1_idx}"),
                    (vec![n, l.h_dim], l.w2.clone()),
                );
                s1_idx += 1;
            }
            CompiledLayer::Select2(l) => {
                tensors.insert(
                    format!("scalar_circuit.sel_s1.{sel_idx}"),
                    (vec![4, n], l.s1.clone()),
                );
                tensors.insert(
                    format!("scalar_circuit.sel_s2h.{sel_idx}"),
                    (vec![4, 4], l.s2h.clone()),
                );
                tensors.insert(
                    format!("scalar_circuit.sel_s2s.{sel_idx}"),
                    (vec![4, n], l.s2s.clone()),
                );
                tensors.insert(
                    format!("scalar_circuit.sel_sb2.{sel_idx}"),
                    (vec![4], l.sb2.clone()),
                );
                tensors.insert(
                    format!("scalar_circuit.sel_s3.{sel_idx}"),
                    (vec![n, 4], l.s3.clone()),
                );
                sel_idx += 1;
            }
        }
    }

    let mut raw_data: Vec<u8> = Vec::new();
    let mut header_map = JsonMap::new();
    for (name, (shape, vals)) in &tensors {
        let start = raw_data.len();
        for &v in vals {
            raw_data.extend_from_slice(&v.to_le_bytes());
        }
        let end = raw_data.len();
        header_map.insert(
            name.clone(),
            json!({
                "dtype": "F64",
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    }

    let header_bytes = serde_json::to_vec(&JsonValue::Object(header_map))
        .map_err(|e| NeuralCompileError::new(format!("safetensors header encode failed: {e}")))?;
    let header_len = header_bytes.len() as u64;
    let mut st_bytes = Vec::with_capacity(8 + header_bytes.len() + raw_data.len());
    st_bytes.extend_from_slice(&header_len.to_le_bytes());
    st_bytes.extend_from_slice(&header_bytes);
    st_bytes.extend_from_slice(&raw_data);

    let weights_path = out_dir.join("weights.safetensors");
    std::fs::write(&weights_path, &st_bytes)
        .map_err(|e| NeuralCompileError::new(format!("write weights.safetensors failed: {e}")))?;

    let weights_sha256 = sha256_hex(&st_bytes);
    let canon_ir_val = canonicalize_json(&artifact.canonical_ir);
    let canon_ir_str = serde_json::to_string(&canon_ir_val)
        .map_err(|e| NeuralCompileError::new(format!("canonical IR serialize failed: {e}")))?;
    let source_sha256 = sha256_hex(canon_ir_str.as_bytes());
    let param_count = artifact.param_count();

    // CX-36: domain-separated artifact digest over canonical manifest core fields.
    let core_json = json!({
        "schema_version": SCHEMA_MANIFEST,
        "backend": BACKEND_RELU_TENSOR,
        "source_sha256": source_sha256,
        "weights_sha256": weights_sha256,
        "domain_bounds": {"min_val": artifact.min_val, "max_val": artifact.max_val},
        "max_steps": artifact.max_steps,
    });
    let core_canon = canonicalize_json(&core_json);
    let core_bytes = serde_json::to_vec(&core_canon)
        .map_err(|e| NeuralCompileError::new(format!("canonical manifest core serialize failed: {e}")))?;
    let mut domain_input = Vec::with_capacity(11 + core_bytes.len());
    domain_input.extend_from_slice(b"AXON-NP\0v1\0");
    domain_input.extend_from_slice(&core_bytes);
    let domain_digest = sha256_hex(&domain_input);

    let manifest = json!({
        "schema_version": SCHEMA_MANIFEST,
        "backend": BACKEND_RELU_TENSOR,
        "canonical_ir": canon_ir_val,
        "source_sha256": source_sha256,
        "weights_sha256": weights_sha256,
        "domain_bounds": {"min_val": artifact.min_val, "max_val": artifact.max_val},
        "max_steps": artifact.max_steps,
        "param_count": param_count,
        "artifact_digest": domain_digest,
        "n_slots": artifact.n_slots,
        "precision": "float64",
        "supported_devices": ["cpu"],
        "host_ops": ["input_domain_validation", "int_rounding_decode"],
        "weight_ops": ["linear_relu_scalar_circuit"],
        "verification_report": null
    });
    let manifest_path = out_dir.join("manifest.json");
    let manifest_pretty = serde_json::to_string_pretty(&canonicalize_json(&manifest))
        .map_err(|e| NeuralCompileError::new(format!("manifest serialize failed: {e}")))?;
    std::fs::write(&manifest_path, manifest_pretty)
        .map_err(|e| NeuralCompileError::new(format!("write manifest.json failed: {e}")))?;

    Ok(ArtifactWriteSummary {
        out_dir: out_dir.display().to_string(),
        weights_path: weights_path.display().to_string(),
        manifest_path: manifest_path.display().to_string(),
        source_sha256,
        weights_sha256,
        param_count,
    })
}

/// Differential verifier against expected values (e.g., from `axon-core` interpreter).
pub fn verify_cases(
    artifact: &CompiledNeuralArtifact,
    cases: &[(Vec<(String, i64)>, i64)],
) -> Result<VerifySummary, NeuralCompileError> {
    let mut wrong_acc = 0usize;
    for (inp, expected) in cases {
        let got = eval_compiled(artifact, inp)?;
        if got != *expected {
            wrong_acc += 1;
        }
    }
    Ok(VerifySummary {
        ok: wrong_acc == 0,
        wrong_acc,
        total_cases: cases.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_ax(src: &str) -> Program {
        let tokens: Vec<_> = crate::lexer::Lexer::tokenize(src)
            .unwrap()
            .into_iter()
            .map(|s| s.0)
            .collect();
        crate::parser::Parser::new(tokens).parse_program().unwrap()
    }

    fn interp_call_i64(base_src: &str, call_expr: &str) -> i64 {
        let full = format!("{base_src}\nfn main() -> int {{ println(to_str({call_expr})); 0 }}\n");
        let prog = parse_ax(&full);
        let (code, stdout) = crate::interp::run_program_capturing(&prog);
        assert_eq!(code, 0, "interpreter failed with stdout={stdout}");
        let tok = stdout.trim();
        if tok == "true" {
            1
        } else if tok == "false" {
            0
        } else {
            tok.parse::<i64>()
                .unwrap_or_else(|e| panic!("cannot parse interp stdout {tok:?}: {e}"))
        }
    }

    #[test]
    fn refinement_clamped_max_matches_interp_exhaustively() {
        let src = r#"
type SmallInt = int where _ >= -5 && _ <= 5

fn clamped_max(x: SmallInt, y: SmallInt) -> int {
    if x < y { y } else { x }
}
"#;
        let prog = parse_ax(src);
        let art = compile_program_fn(&prog, Some("clamped_max"), "clamp").unwrap();
        let mut wrong = 0usize;
        let mut total = 0usize;
        for x in -5..=5 {
            for y in -5..=5 {
                let got = eval_compiled(&art, &[("x".into(), x), ("y".into(), y)]).unwrap();
                let expected = x.max(y);
                if got != expected {
                    wrong += 1;
                }
                total += 1;
            }
        }
        assert_eq!(total, 121);
        assert_eq!(wrong, 0);

        // Spot-check directly against Axon's reference interpreter (`interp.rs`)
        for &(x, y) in &[(-5, 5), (4, -2), (0, 0), (-3, -4)] {
            let ref_val = interp_call_i64(src, &format!("clamped_max({x}, {y})"));
            let got = eval_compiled(&art, &[("x".into(), x), ("y".into(), y)]).unwrap();
            assert_eq!(got, ref_val);
        }
    }

    #[test]
    fn bool_and_let_arithmetic_matches_interp() {
        let src = r#"
type Small = int where _ >= -4 && _ <= 4

fn policy_score(allow: bool, blocked: bool, x: Small, y: Small) -> int {
    let ok = allow && !blocked
    let diff = x - y
    if ok && x != y { diff } else { 0 }
}
"#;
        let prog = parse_ax(src);
        let art = compile_program_fn(&prog, Some("policy_score"), "clamp").unwrap();
        let test_points = [
            (1, 0, 3, 1),
            (1, 1, 3, 1),
            (0, 0, 2, -2),
            (1, 0, -4, 4), // clamped to -4
            (1, 0, 2, 2),
        ];
        for &(a, b, x, y) in &test_points {
            let got = eval_compiled(
                &art,
                &[
                    ("allow".into(), a),
                    ("blocked".into(), b),
                    ("x".into(), x),
                    ("y".into(), y),
                ],
            )
            .unwrap();
            let ab = if a == 1 { "true" } else { "false" };
            let bb = if b == 1 { "true" } else { "false" };
            let raw_interp = interp_call_i64(src, &format!("policy_score({ab}, {bb}, {x}, {y})"));
            let clamped_ref = raw_interp.clamp(-4, 4);
            assert_eq!(got, clamped_ref, "mismatch on ({a},{b},{x},{y})");
        }
    }

    #[test]
    fn rejects_impure_and_unbounded_functions_fail_closed() {
        let impure = r#"
fn noisy(a: bool) -> bool | {IO} {
    !a
}
"#;
        let err1 = compile_program_fn(&parse_ax(impure), Some("noisy"), "clamp").unwrap_err();
        assert!(err1.message.contains("pure"));

        let unbounded = r#"
fn raw_add(x: int, y: int) -> int {
    x + y
}
"#;
        let err2 = compile_program_fn(&parse_ax(unbounded), Some("raw_add"), "clamp").unwrap_err();
        assert!(err2.message.contains("bounds"));
    }

    #[test]
    fn writes_valid_safetensors_and_manifest_hashes() {
        let src = r#"
type Small = int where _ >= -3 && _ <= 3
fn pick(a: bool, x: Small, y: Small) -> int {
    if a { x + y } else { x - y }
}
"#;
        let art = compile_program_fn(&parse_ax(src), Some("pick"), "clamp").unwrap();
        let tmp = std::env::temp_dir().join(format!("axon_nc_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let summary = write_artifact(&art, &tmp).unwrap();
        assert!(summary.param_count > 0);
        let st_bytes = std::fs::read(&summary.weights_path).unwrap();
        assert_eq!(sha256_hex(&st_bytes), summary.weights_sha256);
        let header_len = u64::from_le_bytes(st_bytes[0..8].try_into().unwrap()) as usize;
        let header_json: JsonValue =
            serde_json::from_slice(&st_bytes[8..8 + header_len]).unwrap();
        assert!(header_json.get("scalar_circuit.sel_s1.0").is_some());
        assert!(header_json.get("scalar_circuit.step_w_lin.0").is_some());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn fixed_len_slice_inputs_compile_and_eval()
    {
        let src = r#"
type Feat = int where _ >= 0 && _ <= 3
fn route_vec(xs: &[Feat]) -> bool requires { len(xs) == 3 } {
    (xs[0] == 0) && (xs[1] != 0)
}
"#;
        let prog = parse_ax(src);
        let art = compile_program_fn(&prog, Some("route_vec"), "clamp").unwrap();
        let cases = vec![
            (vec![(0, 0, 1)], false),
            (vec![(0, 1, 3)], true),
            (vec![(1, 2, 0)], false),
            (vec![(0, 3, 0)], true),
        ];
        for (vals, expected) in cases {
            let named: Vec<(String, i64)> = vals
                .into_iter()
                .flat_map(|(a, b, c)| {
                    vec![
                        ("xs__0".to_string(), a),
                        ("xs__1".to_string(), b),
                        ("xs__2".to_string(), c),
                    ]
                })
                .collect();
            let got = eval_compiled(&art, &named).unwrap();
            assert_eq!(got as u8 == 1, expected);
        }
        // Out-of-bounds index fails closed at compile time
        let bad = "type Feat = int where _ >= 0 && _ <= 63
fn oob(xs: &[Feat]) -> bool requires { len(xs) == 2 } {
    xs[2] >= 0
}
";
        assert!(compile_program_fn(&parse_ax(bad), Some("oob"), "clamp").is_err());
    }

    #[test]
    fn slot_coloring_reduces_slots_and_matches_eval()
    {
        let src = r#"
type N = int where _ >= 0 && _ <= 7
fn multi(a: N, b: N, c: N) -> int {
    let s = a + b
    let t = s + c
    let u = if s > t { s } else { t }
    let d = u - a
    let e = d + b
    e
}
"#;
        let prog = parse_ax(src);
        let art0 = compile_program_fn_with_options(&prog, Some("multi"), "clamp", false).unwrap();
        let art1 =
            compile_program_fn_with_options(&prog, Some("multi"), "clamp", true).unwrap();
        assert!(art1.n_slots < art0.n_slots);
        assert!(art1.param_count() <= art0.param_count());
        let cases = [(0i64, 0, 0), (3, 1, 3), (0, 0, 0), (1, 2, 2)];
        for &(a, b, c) in &cases {
            let vals = vec![("a".to_string(), a), ("b".to_string(), b), ("c".to_string(), c)];
            let got = eval_compiled(&art1, &vals).unwrap();
            assert_eq!(got, eval_compiled(&art0, &vals).unwrap());
        }
    }

    #[test]
    fn write_artifact_emits_domain_separated_digest()
    {
        let src = r#"
type Small = int where _ >= -3 && _ <= 3
fn pick(a: bool, x: Small, y: Small) -> int {
    if a { x + y } else { x - y }
}
"#;
        let art = compile_program_fn(&parse_ax(src), Some("pick"), "clamp").unwrap();
        let tmp = std::env::temp_dir().join(format!("axon_nc_digest_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let summary = write_artifact(&art, &tmp).unwrap();
        let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&summary.manifest_path).unwrap()).unwrap();
        let digest = manifest["artifact_digest"].as_str().unwrap();
        assert_eq!(digest.len(), 64);
        let core = json!({
            "schema_version": SCHEMA_MANIFEST,
            "backend": BACKEND_RELU_TENSOR,
            "source_sha256": summary.source_sha256,
            "weights_sha256": summary.weights_sha256,
            "domain_bounds": {"min_val": art.min_val, "max_val": art.max_val},
            "max_steps": art.max_steps,
        });
        let canonical = canonicalize_json(&core);
        let mut expected_input = Vec::new();
        expected_input.extend_from_slice(b"AXON-NP\0v1\0");
        expected_input.extend_from_slice(&serde_json::to_vec(&canonical).unwrap());
        assert_eq!(sha256_hex(&expected_input), digest);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn reject_overflow_with_unclamped_intermediate_select_is_exact() {
        // x + y can reach +10 (exceeding max_val=5), then (x + y) - 5 returns to [-5, 5].
        // Verifies per-register `big_m` keeps `select` 100% exact under `--overflow reject`.
        let src = r#"
type Small = int where _ >= -5 && _ <= 5

fn shifted_select(flag: bool, x: Small, y: Small) -> int {
    let s = x + y
    let picked = if flag { s } else { x }
    if flag { picked - 5 } else { picked }
}
"#;
        let art = compile_program_fn(&parse_ax(src), Some("shifted_select"), "reject").unwrap();
        // When flag=1, x=5, y=5: s=10 (>5), picked=10, final=5 (in bounds -> exact!)
        assert_eq!(
            eval_compiled(&art, &[("flag".into(), 1), ("x".into(), 5), ("y".into(), 5)]).unwrap(),
            5
        );
        assert_eq!(
            eval_compiled(&art, &[("flag".into(), 1), ("x".into(), 3), ("y".into(), 4)]).unwrap(),
            2
        );
        assert_eq!(
            eval_compiled(&art, &[("flag".into(), 0), ("x".into(), -4), ("y".into(), 5)]).unwrap(),
            -4
        );
        // When flag=1, x=-5, y=-5: final=-15 (out of [-5, 5] -> rejected fail-closed!)
        assert!(
            eval_compiled(&art, &[("flag".into(), 1), ("x".into(), -5), ("y".into(), -5)]).is_err()
        );
    }
}
