use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{MetaError, MetaResult};
use crate::phases::Phase;

/// Primitive and composite types in the structured Semantic IR.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IrType {
    Unit,
    Bool,
    I64,
    F64,
    Str,
    Bytes,
    Struct(String),
    List(Box<IrType>),
}

impl IrType {
    pub fn display_name(&self) -> String {
        match self {
            Self::Unit => "unit".to_string(),
            Self::Bool => "bool".to_string(),
            Self::I64 => "i64".to_string(),
            Self::F64 => "f64".to_string(),
            Self::Str => "str".to_string(),
            Self::Bytes => "bytes".to_string(),
            Self::Struct(name) => name.clone(),
            Self::List(inner) => format!("list<{}>", inner.display_name()),
        }
    }
}

/// Typed runtime / constant values in the Semantic IR.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum IrValue {
    Unit,
    Bool(bool),
    I64(i64),
    F64(f64),
    Str(String),
    Bytes(Vec<u8>),
    List(Vec<IrValue>),
}

impl IrValue {
    pub fn matches_type(&self, ty: &IrType) -> bool {
        match (self, ty) {
            (Self::Unit, IrType::Unit) => true,
            (Self::Bool(_), IrType::Bool) => true,
            (Self::I64(_), IrType::I64) => true,
            (Self::F64(v), IrType::F64) => !v.is_nan(),
            (Self::Str(_), IrType::Str) => true,
            (Self::Bytes(_), IrType::Bytes) => true,
            (Self::List(items), IrType::List(inner)) => items.iter().all(|i| i.matches_type(inner)),
            _ => false,
        }
    }

    pub fn inferred_type(&self) -> IrType {
        match self {
            Self::Unit => IrType::Unit,
            Self::Bool(_) => IrType::Bool,
            Self::I64(_) => IrType::I64,
            Self::F64(_) => IrType::F64,
            Self::Str(_) => IrType::Str,
            Self::Bytes(_) => IrType::Bytes,
            Self::List(items) => {
                let inner = items
                    .first()
                    .map(Self::inferred_type)
                    .unwrap_or(IrType::Unit);
                IrType::List(Box::new(inner))
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldDef {
    pub name: String,
    pub ty: IrType,
    #[serde(default)]
    pub doc: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypeDef {
    pub name: String,
    #[serde(default)]
    pub fields: Vec<FieldDef>,
    #[serde(default)]
    pub attributes: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamDef {
    pub name: String,
    pub ty: IrType,
}

/// Typed SSA IR instruction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum IrOp {
    Const {
        dst: String,
        ty: IrType,
        value: IrValue,
    },
    Add {
        dst: String,
        lhs: String,
        rhs: String,
    },
    Sub {
        dst: String,
        lhs: String,
        rhs: String,
    },
    Mul {
        dst: String,
        lhs: String,
        rhs: String,
    },
    Div {
        dst: String,
        lhs: String,
        rhs: String,
    },
    Eq {
        dst: String,
        lhs: String,
        rhs: String,
    },
    Lt {
        dst: String,
        lhs: String,
        rhs: String,
    },
    Gt {
        dst: String,
        lhs: String,
        rhs: String,
    },
    And {
        dst: String,
        lhs: String,
        rhs: String,
    },
    Or {
        dst: String,
        lhs: String,
        rhs: String,
    },
    Not {
        dst: String,
        operand: String,
    },
    Select {
        dst: String,
        cond: String,
        then_val: String,
        else_val: String,
    },
    Call {
        dst: String,
        callee: String,
        args: Vec<String>,
    },
    Return {
        value: Option<String>,
    },
}

impl IrOp {
    pub fn dst(&self) -> Option<&str> {
        match self {
            Self::Const { dst, .. }
            | Self::Add { dst, .. }
            | Self::Sub { dst, .. }
            | Self::Mul { dst, .. }
            | Self::Div { dst, .. }
            | Self::Eq { dst, .. }
            | Self::Lt { dst, .. }
            | Self::Gt { dst, .. }
            | Self::And { dst, .. }
            | Self::Or { dst, .. }
            | Self::Not { dst, .. }
            | Self::Select { dst, .. }
            | Self::Call { dst, .. } => Some(dst.as_str()),
            Self::Return { .. } => None,
        }
    }

    pub fn used_regs(&self) -> Vec<&str> {
        match self {
            Self::Const { .. } => vec![],
            Self::Add { lhs, rhs, .. }
            | Self::Sub { lhs, rhs, .. }
            | Self::Mul { lhs, rhs, .. }
            | Self::Div { lhs, rhs, .. }
            | Self::Eq { lhs, rhs, .. }
            | Self::Lt { lhs, rhs, .. }
            | Self::Gt { lhs, rhs, .. }
            | Self::And { lhs, rhs, .. }
            | Self::Or { lhs, rhs, .. } => vec![lhs.as_str(), rhs.as_str()],
            Self::Not { operand, .. } => vec![operand.as_str()],
            Self::Select {
                cond,
                then_val,
                else_val,
                ..
            } => vec![cond.as_str(), then_val.as_str(), else_val.as_str()],
            Self::Call { args, .. } => args.iter().map(|s| s.as_str()).collect(),
            Self::Return { value } => value.as_deref().into_iter().collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunctionIr {
    pub name: String,
    #[serde(default)]
    pub params: Vec<ParamDef>,
    pub return_type: IrType,
    #[serde(default)]
    pub ops: Vec<IrOp>,
    #[serde(default)]
    pub attributes: BTreeMap<String, String>,
}

impl FunctionIr {
    pub fn content_hash(&self) -> MetaResult<String> {
        let json = serde_json::to_string(self)
            .map_err(|e| MetaError::IrInvalid(format!("failed to serialize FunctionIr: {e}")))?;
        let mut hasher = Sha256::new();
        hasher.update(json.as_bytes());
        Ok(hex::encode(hasher.finalize()))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Declaration {
    pub name: String,
    pub kind: String,
    pub body: String,
    #[serde(default)]
    pub type_def: Option<TypeDef>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildNode {
    pub id: String,
    pub kind: String,
    #[serde(default)]
    pub inputs: Vec<String>,
    #[serde(default)]
    pub outputs: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BuildEdge {
    pub from: String,
    pub to: String,
    #[serde(default)]
    pub label: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildGraph {
    #[serde(default)]
    pub nodes: BTreeMap<String, BuildNode>,
    #[serde(default)]
    pub edges: BTreeSet<BuildEdge>,
}

impl BuildGraph {
    /// Validate that all edge endpoints exist and the graph is a DAG (no cycles).
    /// Returns a deterministic lexicographical topological ordering of node IDs.
    pub fn validate_and_topo_sort(&self) -> MetaResult<Vec<String>> {
        let mut in_degree: BTreeMap<String, usize> =
            self.nodes.keys().map(|k| (k.clone(), 0usize)).collect();
        let mut adj: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

        for edge in &self.edges {
            if !self.nodes.contains_key(&edge.from) {
                return Err(MetaError::IrInvalid(format!(
                    "build graph edge references unknown source node '{}'",
                    edge.from
                )));
            }
            if !self.nodes.contains_key(&edge.to) {
                return Err(MetaError::IrInvalid(format!(
                    "build graph edge references unknown target node '{}'",
                    edge.to
                )));
            }
            if edge.from == edge.to {
                return Err(MetaError::CycleDetected(format!(
                    "self-loop on build graph node '{}'",
                    edge.from
                )));
            }
            if adj.entry(edge.from.clone()).or_default().insert(edge.to.clone()) {
                *in_degree.entry(edge.to.clone()).or_insert(0) += 1;
            }
        }

        let mut ready: BTreeSet<String> = in_degree
            .iter()
            .filter_map(|(k, &deg)| if deg == 0 { Some(k.clone()) } else { None })
            .collect();

        let mut order = Vec::with_capacity(self.nodes.len());
        while let Some(node) = ready.pop_first() {
            order.push(node.clone());
            if let Some(neighbors) = adj.get(&node) {
                for next in neighbors {
                    let deg = in_degree.get_mut(next).expect("node exists");
                    *deg -= 1;
                    if *deg == 0 {
                        ready.insert(next.clone());
                    }
                }
            }
        }

        if order.len() != self.nodes.len() {
            let cycle_nodes: Vec<String> = in_degree
                .into_iter()
                .filter_map(|(k, deg)| if deg > 0 { Some(k) } else { None })
                .collect();
            return Err(MetaError::CycleDetected(format!(
                "cycle detected involving build graph nodes: [{}]",
                cycle_nodes.join(", ")
            )));
        }

        Ok(order)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PassSpec {
    pub name: String,
    pub target_phase: Phase,
    #[serde(default)]
    pub priority: i32,
    #[serde(default)]
    pub config: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Note,
    Warning,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span {
    pub file: String,
    pub line: u32,
    pub column: u32,
    #[serde(default)]
    pub length: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub severity: Severity,
    pub code: String,
    pub message: String,
    #[serde(default)]
    pub span: Option<Span>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizationTicket {
    pub ticket_id: String,
    pub fn_name: String,
    pub input_ir_hash: String,
    pub goal: String,
    pub constraints: BTreeMap<String, serde_json::Value>,
    pub virtual_time_ms: u64,
    pub replayed_from_lockfile: bool,
    #[serde(default)]
    pub applied_ir_hash: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuperoptLockEntry {
    #[serde(default)]
    pub ticket_id: Option<String>,
    pub fn_name: String,
    pub input_ir_hash: String,
    pub goal: String,
    pub verified: bool,
    pub rewritten_ir: FunctionIr,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SuperoptLockfile {
    #[serde(default)]
    pub version: u32,
    #[serde(default)]
    pub entries: Vec<SuperoptLockEntry>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompileTimeTest {
    pub name: String,
    pub fn_name: String,
    #[serde(default)]
    pub args: Vec<IrValue>,
    pub expected: IrValue,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompileTimeTestResult {
    pub name: String,
    pub fn_name: String,
    pub passed: bool,
    pub expected: IrValue,
    pub actual: Option<IrValue>,
    #[serde(default)]
    pub error: Option<String>,
}

/// Complete structured Semantic IR module operated on across compile-time phases.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SemanticModule {
    pub name: String,
    #[serde(default)]
    pub types: BTreeMap<String, TypeDef>,
    #[serde(default)]
    pub functions: BTreeMap<String, FunctionIr>,
    #[serde(default)]
    pub declarations: Vec<Declaration>,
    #[serde(default)]
    pub generated_data: BTreeMap<String, Vec<u8>>,
    #[serde(default)]
    pub generated_code: BTreeMap<String, String>,
    #[serde(default)]
    pub bindings: BTreeMap<String, String>,
    #[serde(default)]
    pub build_graph: BuildGraph,
    #[serde(default)]
    pub registered_passes: Vec<PassSpec>,
    #[serde(default)]
    pub diagnostics: Vec<Diagnostic>,
    #[serde(default)]
    pub experiment_tickets: Vec<OptimizationTicket>,
    #[serde(default)]
    pub test_results: Vec<CompileTimeTestResult>,
}

impl SemanticModule {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Self::default()
        }
    }

    pub fn add_type(&mut self, ty: TypeDef) {
        self.types.insert(ty.name.clone(), ty);
    }

    pub fn add_function(&mut self, func: FunctionIr) -> MetaResult<()> {
        let mut probe = self.functions.clone();
        probe.insert(func.name.clone(), func.clone());
        validate_function_ir(&probe, &func)?;
        self.functions.insert(func.name.clone(), func);
        Ok(())
    }

    pub fn content_hash(&self) -> MetaResult<String> {
        let json = serde_json::to_string(self)
            .map_err(|e| MetaError::IrInvalid(format!("failed to serialize module: {e}")))?;
        let mut hasher = Sha256::new();
        hasher.update(json.as_bytes());
        Ok(hex::encode(hasher.finalize()))
    }
}

/// Validate SSA single assignment, register dominance/use-before-def, types, call arities, and returns.
pub fn validate_function_ir(
    functions: &BTreeMap<String, FunctionIr>,
    func: &FunctionIr,
) -> MetaResult<()> {
    if func.name.trim().is_empty() {
        return Err(MetaError::IrInvalid(
            "function name cannot be empty".to_string(),
        ));
    }

    let mut env: BTreeMap<String, IrType> = BTreeMap::new();
    for p in &func.params {
        if p.name.trim().is_empty() {
            return Err(MetaError::IrInvalid(format!(
                "function '{}' has empty parameter name",
                func.name
            )));
        }
        if env.insert(p.name.clone(), p.ty.clone()).is_some() {
            return Err(MetaError::IrInvalid(format!(
                "function '{}' has duplicate parameter '{}'",
                func.name, p.name
            )));
        }
    }

    let mut saw_return = false;

    for (idx, op) in func.ops.iter().enumerate() {
        if saw_return {
            return Err(MetaError::IrInvalid(format!(
                "function '{}' has unreachable op after Return at index {idx}",
                func.name
            )));
        }

        // Check destination SSA uniqueness
        if let Some(dst) = op.dst() {
            if dst.trim().is_empty() {
                return Err(MetaError::IrInvalid(format!(
                    "function '{}' op {idx} has empty dst register",
                    func.name
                )));
            }
            if env.contains_key(dst) {
                return Err(MetaError::IrInvalid(format!(
                    "SSA violation in '{}': register '{dst}' redefined at op {idx}",
                    func.name
                )));
            }
        }

        let lookup = |reg: &str, env: &BTreeMap<String, IrType>| -> MetaResult<IrType> {
            env.get(reg).cloned().ok_or_else(|| {
                MetaError::IrInvalid(format!(
                    "use of undefined register '{reg}' in '{}' at op {idx}",
                    func.name
                ))
            })
        };

        match op {
            IrOp::Const { dst, ty, value } => {
                if !value.matches_type(ty) {
                    return Err(MetaError::IrInvalid(format!(
                        "type mismatch in '{}' op {idx}: Const value {:?} does not match {:?}",
                        func.name, value, ty
                    )));
                }
                env.insert(dst.clone(), ty.clone());
            }
            IrOp::Add { dst, lhs, rhs }
            | IrOp::Sub { dst, lhs, rhs }
            | IrOp::Mul { dst, lhs, rhs }
            | IrOp::Div { dst, lhs, rhs } => {
                let lt = lookup(lhs, &env)?;
                let rt = lookup(rhs, &env)?;
                if lt != rt || !matches!(lt, IrType::I64 | IrType::F64) {
                    return Err(MetaError::IrInvalid(format!(
                        "arithmetic type error in '{}' op {idx}: lhs={:?}, rhs={:?} (expected matching i64 or f64)",
                        func.name, lt, rt
                    )));
                }
                env.insert(dst.clone(), lt);
            }
            IrOp::Eq { dst, lhs, rhs } => {
                let lt = lookup(lhs, &env)?;
                let rt = lookup(rhs, &env)?;
                if lt != rt {
                    return Err(MetaError::IrInvalid(format!(
                        "equality type mismatch in '{}' op {idx}: {:?} vs {:?}",
                        func.name, lt, rt
                    )));
                }
                env.insert(dst.clone(), IrType::Bool);
            }
            IrOp::Lt { dst, lhs, rhs } | IrOp::Gt { dst, lhs, rhs } => {
                let lt = lookup(lhs, &env)?;
                let rt = lookup(rhs, &env)?;
                if lt != rt || !matches!(lt, IrType::I64 | IrType::F64) {
                    return Err(MetaError::IrInvalid(format!(
                        "comparison type error in '{}' op {idx}: {:?} vs {:?}",
                        func.name, lt, rt
                    )));
                }
                env.insert(dst.clone(), IrType::Bool);
            }
            IrOp::And { dst, lhs, rhs } | IrOp::Or { dst, lhs, rhs } => {
                let lt = lookup(lhs, &env)?;
                let rt = lookup(rhs, &env)?;
                if lt != IrType::Bool || rt != IrType::Bool {
                    return Err(MetaError::IrInvalid(format!(
                        "boolean op type error in '{}' op {idx}: {:?}, {:?}",
                        func.name, lt, rt
                    )));
                }
                env.insert(dst.clone(), IrType::Bool);
            }
            IrOp::Not { dst, operand } => {
                let ot = lookup(operand, &env)?;
                if ot != IrType::Bool {
                    return Err(MetaError::IrInvalid(format!(
                        "not op type error in '{}' op {idx}: expected bool, got {:?}",
                        func.name, ot
                    )));
                }
                env.insert(dst.clone(), IrType::Bool);
            }
            IrOp::Select {
                dst,
                cond,
                then_val,
                else_val,
            } => {
                let ct = lookup(cond, &env)?;
                let tt = lookup(then_val, &env)?;
                let et = lookup(else_val, &env)?;
                if ct != IrType::Bool {
                    return Err(MetaError::IrInvalid(format!(
                        "select cond in '{}' op {idx} must be bool, got {:?}",
                        func.name, ct
                    )));
                }
                if tt != et {
                    return Err(MetaError::IrInvalid(format!(
                        "select branches in '{}' op {idx} differ: {:?} vs {:?}",
                        func.name, tt, et
                    )));
                }
                env.insert(dst.clone(), tt);
            }
            IrOp::Call { dst, callee, args } => {
                let target = if callee == &func.name {
                    func
                } else {
                    functions.get(callee).ok_or_else(|| {
                        MetaError::IrInvalid(format!(
                            "call to unknown callee '{callee}' in '{}' op {idx}",
                            func.name
                        ))
                    })?
                };
                if args.len() != target.params.len() {
                    return Err(MetaError::IrInvalid(format!(
                        "arity mismatch calling '{callee}' in '{}' op {idx}: expected {}, got {}",
                        func.name,
                        target.params.len(),
                        args.len()
                    )));
                }
                for (arg_idx, (arg_reg, param)) in args.iter().zip(&target.params).enumerate() {
                    let at = lookup(arg_reg, &env)?;
                    if at != param.ty {
                        return Err(MetaError::IrInvalid(format!(
                            "arg {arg_idx} type mismatch calling '{callee}' in '{}' op {idx}: expected {:?}, got {:?}",
                            func.name, param.ty, at
                        )));
                    }
                }
                env.insert(dst.clone(), target.return_type.clone());
            }
            IrOp::Return { value } => {
                match (&func.return_type, value) {
                    (IrType::Unit, None) => {}
                    (IrType::Unit, Some(reg)) => {
                        let rt = lookup(reg, &env)?;
                        if rt != IrType::Unit {
                            return Err(MetaError::IrInvalid(format!(
                                "return type mismatch in '{}': expected unit, got {:?}",
                                func.name, rt
                            )));
                        }
                    }
                    (expected, Some(reg)) => {
                        let rt = lookup(reg, &env)?;
                        if &rt != expected {
                            return Err(MetaError::IrInvalid(format!(
                                "return type mismatch in '{}': expected {:?}, got {:?}",
                                func.name, expected, rt
                            )));
                        }
                    }
                    (expected, None) => {
                        return Err(MetaError::IrInvalid(format!(
                            "missing return value in '{}': expected {:?}",
                            func.name, expected
                        )));
                    }
                }
                saw_return = true;
            }
        }
    }

    if !saw_return && func.return_type != IrType::Unit {
        return Err(MetaError::IrInvalid(format!(
            "function '{}' returns {:?} but has no Return op",
            func.name, func.return_type
        )));
    }

    Ok(())
}

/// Partial evaluation & constant propagation producing a specialized clone of `fn_name`.
pub fn specialize_function_ir(
    functions: &BTreeMap<String, FunctionIr>,
    fn_name: &str,
    const_args: &BTreeMap<String, IrValue>,
) -> MetaResult<FunctionIr> {
    let orig = functions.get(fn_name).ok_or_else(|| {
        MetaError::IrInvalid(format!(
            "cannot specialize unknown function '{fn_name}'"
        ))
    })?;

    // Verify all bound const_args match actual parameters & types.
    for (arg_name, val) in const_args {
        let param = orig
            .params
            .iter()
            .find(|p| &p.name == arg_name)
            .ok_or_else(|| {
                MetaError::IrInvalid(format!(
                    "specialize_function: unknown parameter '{arg_name}' on '{fn_name}'"
                ))
            })?;
        if !val.matches_type(&param.ty) {
            return Err(MetaError::IrInvalid(format!(
                "specialize_function: constant for param '{arg_name}' has wrong type (expected {:?})",
                param.ty
            )));
        }
    }

    // Build deterministic specialized name.
    let spec_payload = serde_json::to_string(const_args)
        .map_err(|e| MetaError::IrInvalid(format!("failed to hash const_args: {e}")))?;
    let mut hasher = Sha256::new();
    hasher.update(fn_name.as_bytes());
    hasher.update(b"::");
    hasher.update(spec_payload.as_bytes());
    let short_hash = &hex::encode(hasher.finalize())[..8];
    let spec_name = format!("{fn_name}__spec_{short_hash}");

    let remaining_params: Vec<ParamDef> = orig
        .params
        .iter()
        .filter(|p| !const_args.contains_key(&p.name))
        .cloned()
        .collect();

    // Known constant values per register
    let mut const_env: BTreeMap<String, (IrType, IrValue)> = BTreeMap::new();
    for p in &orig.params {
        if let Some(val) = const_args.get(&p.name) {
            const_env.insert(p.name.clone(), (p.ty.clone(), val.clone()));
        }
    }

    // Alias map for algebraic simplifications like `x + 0 -> x` or `Select(true, a, b) -> a`.
    let mut alias_map: BTreeMap<String, String> = BTreeMap::new();
    let resolve_alias = |reg: &str, aliases: &BTreeMap<String, String>| -> String {
        let mut cur = reg.to_string();
        for _ in 0..32 {
            if let Some(next) = aliases.get(&cur) {
                cur = next.clone();
            } else {
                break;
            }
        }
        cur
    };

    let mut raw_ops: Vec<IrOp> = Vec::new();
    for op in &orig.ops {
        match op {
            IrOp::Const { dst, ty, value } => {
                const_env.insert(dst.clone(), (ty.clone(), value.clone()));
            }
            IrOp::Add { dst, lhs, rhs } => {
                let l = resolve_alias(lhs, &alias_map);
                let r = resolve_alias(rhs, &alias_map);
                match (const_env.get(&l), const_env.get(&r)) {
                    (Some((ty, lv)), Some((_, rv))) => {
                        if let Some(folded) = fold_bin_arith("add", lv, rv) {
                            const_env.insert(dst.clone(), (ty.clone(), folded));
                            continue;
                        }
                    }
                    (_, Some((_, IrValue::I64(0)))) => {
                        alias_map.insert(dst.clone(), l);
                        continue;
                    }
                    (Some((_, IrValue::I64(0))), _) => {
                        alias_map.insert(dst.clone(), r);
                        continue;
                    }
                    _ => {}
                }
                raw_ops.push(IrOp::Add {
                    dst: dst.clone(),
                    lhs: l,
                    rhs: r,
                });
            }
            IrOp::Sub { dst, lhs, rhs } => {
                let l = resolve_alias(lhs, &alias_map);
                let r = resolve_alias(rhs, &alias_map);
                match (const_env.get(&l), const_env.get(&r)) {
                    (Some((ty, lv)), Some((_, rv))) => {
                        if let Some(folded) = fold_bin_arith("sub", lv, rv) {
                            const_env.insert(dst.clone(), (ty.clone(), folded));
                            continue;
                        }
                    }
                    (_, Some((_, IrValue::I64(0)))) => {
                        alias_map.insert(dst.clone(), l);
                        continue;
                    }
                    _ => {}
                }
                raw_ops.push(IrOp::Sub {
                    dst: dst.clone(),
                    lhs: l,
                    rhs: r,
                });
            }
            IrOp::Mul { dst, lhs, rhs } => {
                let l = resolve_alias(lhs, &alias_map);
                let r = resolve_alias(rhs, &alias_map);
                match (const_env.get(&l), const_env.get(&r)) {
                    (Some((ty, lv)), Some((_, rv))) => {
                        if let Some(folded) = fold_bin_arith("mul", lv, rv) {
                            const_env.insert(dst.clone(), (ty.clone(), folded));
                            continue;
                        }
                    }
                    (_, Some((_, IrValue::I64(1)))) => {
                        alias_map.insert(dst.clone(), l);
                        continue;
                    }
                    (Some((_, IrValue::I64(1))), _) => {
                        alias_map.insert(dst.clone(), r);
                        continue;
                    }
                    (_, Some((ty, IrValue::I64(0)))) | (Some((ty, IrValue::I64(0))), _) => {
                        const_env.insert(dst.clone(), (ty.clone(), IrValue::I64(0)));
                        continue;
                    }
                    _ => {}
                }
                raw_ops.push(IrOp::Mul {
                    dst: dst.clone(),
                    lhs: l,
                    rhs: r,
                });
            }
            IrOp::Div { dst, lhs, rhs } => {
                let l = resolve_alias(lhs, &alias_map);
                let r = resolve_alias(rhs, &alias_map);
                match (const_env.get(&l), const_env.get(&r)) {
                    (Some((ty, lv)), Some((_, rv))) => {
                        if let Some(folded) = fold_bin_arith("div", lv, rv) {
                            const_env.insert(dst.clone(), (ty.clone(), folded));
                            continue;
                        }
                    }
                    (_, Some((_, IrValue::I64(1)))) => {
                        alias_map.insert(dst.clone(), l);
                        continue;
                    }
                    _ => {}
                }
                raw_ops.push(IrOp::Div {
                    dst: dst.clone(),
                    lhs: l,
                    rhs: r,
                });
            }
            IrOp::Eq { dst, lhs, rhs } => {
                let l = resolve_alias(lhs, &alias_map);
                let r = resolve_alias(rhs, &alias_map);
                if let (Some((_, lv)), Some((_, rv))) = (const_env.get(&l), const_env.get(&r)) {
                    const_env.insert(dst.clone(), (IrType::Bool, IrValue::Bool(lv == rv)));
                    continue;
                }
                raw_ops.push(IrOp::Eq {
                    dst: dst.clone(),
                    lhs: l,
                    rhs: r,
                });
            }
            IrOp::Lt { dst, lhs, rhs } => {
                let l = resolve_alias(lhs, &alias_map);
                let r = resolve_alias(rhs, &alias_map);
                if let (Some((_, lv)), Some((_, rv))) = (const_env.get(&l), const_env.get(&r)) {
                    if let Some(b) = fold_cmp_lt(lv, rv) {
                        const_env.insert(dst.clone(), (IrType::Bool, IrValue::Bool(b)));
                        continue;
                    }
                }
                raw_ops.push(IrOp::Lt {
                    dst: dst.clone(),
                    lhs: l,
                    rhs: r,
                });
            }
            IrOp::Gt { dst, lhs, rhs } => {
                let l = resolve_alias(lhs, &alias_map);
                let r = resolve_alias(rhs, &alias_map);
                if let (Some((_, lv)), Some((_, rv))) = (const_env.get(&l), const_env.get(&r)) {
                    if let Some(b) = fold_cmp_lt(rv, lv) {
                        const_env.insert(dst.clone(), (IrType::Bool, IrValue::Bool(b)));
                        continue;
                    }
                }
                raw_ops.push(IrOp::Gt {
                    dst: dst.clone(),
                    lhs: l,
                    rhs: r,
                });
            }
            IrOp::And { dst, lhs, rhs } => {
                let l = resolve_alias(lhs, &alias_map);
                let r = resolve_alias(rhs, &alias_map);
                if let (Some((_, IrValue::Bool(a))), Some((_, IrValue::Bool(b)))) =
                    (const_env.get(&l), const_env.get(&r))
                {
                    const_env.insert(dst.clone(), (IrType::Bool, IrValue::Bool(*a && *b)));
                    continue;
                }
                raw_ops.push(IrOp::And {
                    dst: dst.clone(),
                    lhs: l,
                    rhs: r,
                });
            }
            IrOp::Or { dst, lhs, rhs } => {
                let l = resolve_alias(lhs, &alias_map);
                let r = resolve_alias(rhs, &alias_map);
                if let (Some((_, IrValue::Bool(a))), Some((_, IrValue::Bool(b)))) =
                    (const_env.get(&l), const_env.get(&r))
                {
                    const_env.insert(dst.clone(), (IrType::Bool, IrValue::Bool(*a || *b)));
                    continue;
                }
                raw_ops.push(IrOp::Or {
                    dst: dst.clone(),
                    lhs: l,
                    rhs: r,
                });
            }
            IrOp::Not { dst, operand } => {
                let o = resolve_alias(operand, &alias_map);
                if let Some((_, IrValue::Bool(b))) = const_env.get(&o) {
                    const_env.insert(dst.clone(), (IrType::Bool, IrValue::Bool(!*b)));
                    continue;
                }
                raw_ops.push(IrOp::Not {
                    dst: dst.clone(),
                    operand: o,
                });
            }
            IrOp::Select {
                dst,
                cond,
                then_val,
                else_val,
            } => {
                let c = resolve_alias(cond, &alias_map);
                let t = resolve_alias(then_val, &alias_map);
                let e = resolve_alias(else_val, &alias_map);
                if let Some((_, IrValue::Bool(flag))) = const_env.get(&c) {
                    let chosen = if *flag { t } else { e };
                    if let Some((ty, val)) = const_env.get(&chosen).cloned() {
                        const_env.insert(dst.clone(), (ty, val));
                    } else {
                        alias_map.insert(dst.clone(), chosen);
                    }
                    continue;
                }
                raw_ops.push(IrOp::Select {
                    dst: dst.clone(),
                    cond: c,
                    then_val: t,
                    else_val: e,
                });
            }
            IrOp::Call { dst, callee, args } => {
                let mapped_args: Vec<String> =
                    args.iter().map(|a| resolve_alias(a, &alias_map)).collect();
                raw_ops.push(IrOp::Call {
                    dst: dst.clone(),
                    callee: callee.clone(),
                    args: mapped_args,
                });
            }
            IrOp::Return { value } => {
                let mapped = value.as_ref().map(|v| resolve_alias(v, &alias_map));
                raw_ops.push(IrOp::Return { value: mapped });
            }
        }
    }

    // Materialize ONLY constants that are referenced by residual ops (dead-code elimination).
    let mut needed_consts: BTreeSet<String> = BTreeSet::new();
    for op in &raw_ops {
        for reg in op.used_regs() {
            if const_env.contains_key(reg) {
                needed_consts.insert(reg.to_string());
            }
        }
    }

    let mut final_ops: Vec<IrOp> = Vec::with_capacity(needed_consts.len() + raw_ops.len());
    for reg in needed_consts {
        if let Some((ty, value)) = const_env.get(&reg) {
            final_ops.push(IrOp::Const {
                dst: reg,
                ty: ty.clone(),
                value: value.clone(),
            });
        }
    }
    final_ops.extend(raw_ops);

    let mut attributes = orig.attributes.clone();
    attributes.insert("specialized_from".to_string(), fn_name.to_string());
    attributes.insert("specialized_args".to_string(), spec_payload);

    let specialized = FunctionIr {
        name: spec_name,
        params: remaining_params,
        return_type: orig.return_type.clone(),
        ops: final_ops,
        attributes,
    };

    let mut probe = functions.clone();
    probe.insert(specialized.name.clone(), specialized.clone());
    validate_function_ir(&probe, &specialized)?;

    Ok(specialized)
}

fn fold_bin_arith(op: &str, lhs: &IrValue, rhs: &IrValue) -> Option<IrValue> {
    match (lhs, rhs) {
        (IrValue::I64(a), IrValue::I64(b)) => match op {
            "add" => a.checked_add(*b).map(IrValue::I64),
            "sub" => a.checked_sub(*b).map(IrValue::I64),
            "mul" => a.checked_mul(*b).map(IrValue::I64),
            "div" if *b != 0 => a.checked_div(*b).map(IrValue::I64),
            _ => None,
        },
        (IrValue::F64(a), IrValue::F64(b)) => {
            let res = match op {
                "add" => a + b,
                "sub" => a - b,
                "mul" => a * b,
                "div" if *b != 0.0 => a / b,
                _ => return None,
            };
            if res.is_nan() {
                None
            } else {
                Some(IrValue::F64(res))
            }
        }
        _ => None,
    }
}

fn fold_cmp_lt(lhs: &IrValue, rhs: &IrValue) -> Option<bool> {
    match (lhs, rhs) {
        (IrValue::I64(a), IrValue::I64(b)) => Some(a < b),
        (IrValue::F64(a), IrValue::F64(b)) => Some(a < b),
        _ => None,
    }
}

/// Deterministic interpreter for evaluating `FunctionIr` during compile-time `run_tests()`.
pub fn eval_function_ir(
    functions: &BTreeMap<String, FunctionIr>,
    fn_name: &str,
    args: &[IrValue],
    fuel: &mut u64,
    depth: u32,
) -> MetaResult<IrValue> {
    if depth > 64 {
        return Err(MetaError::BudgetCpu(
            "IR evaluation recursion depth exceeded (max 64)".to_string(),
        ));
    }
    let func = functions.get(fn_name).ok_or_else(|| {
        MetaError::IrInvalid(format!("unknown function '{fn_name}' during IR eval"))
    })?;
    if args.len() != func.params.len() {
        return Err(MetaError::IrInvalid(format!(
            "arity mismatch evaluating '{fn_name}': expected {}, got {}",
            func.params.len(),
            args.len()
        )));
    }
    let mut regs: BTreeMap<String, IrValue> = BTreeMap::new();
    for (p, v) in func.params.iter().zip(args.iter()) {
        if !v.matches_type(&p.ty) {
            return Err(MetaError::IrInvalid(format!(
                "argument type mismatch for param '{}' of '{fn_name}'",
                p.name
            )));
        }
        regs.insert(p.name.clone(), v.clone());
    }

    for op in &func.ops {
        if *fuel == 0 {
            return Err(MetaError::BudgetCpu(
                "IR evaluation fuel exhausted".to_string(),
            ));
        }
        *fuel -= 1;

        let get = |r: &str, regs: &BTreeMap<String, IrValue>| -> MetaResult<IrValue> {
            regs.get(r).cloned().ok_or_else(|| {
                MetaError::IrInvalid(format!("missing register '{r}' in '{fn_name}'"))
            })
        };

        match op {
            IrOp::Const { dst, value, .. } => {
                regs.insert(dst.clone(), value.clone());
            }
            IrOp::Add { dst, lhs, rhs } => {
                let v = fold_bin_arith("add", &get(lhs, &regs)?, &get(rhs, &regs)?)
                    .ok_or_else(|| MetaError::IrInvalid("add overflow/type error".to_string()))?;
                regs.insert(dst.clone(), v);
            }
            IrOp::Sub { dst, lhs, rhs } => {
                let v = fold_bin_arith("sub", &get(lhs, &regs)?, &get(rhs, &regs)?)
                    .ok_or_else(|| MetaError::IrInvalid("sub overflow/type error".to_string()))?;
                regs.insert(dst.clone(), v);
            }
            IrOp::Mul { dst, lhs, rhs } => {
                let v = fold_bin_arith("mul", &get(lhs, &regs)?, &get(rhs, &regs)?)
                    .ok_or_else(|| MetaError::IrInvalid("mul overflow/type error".to_string()))?;
                regs.insert(dst.clone(), v);
            }
            IrOp::Div { dst, lhs, rhs } => {
                let v = fold_bin_arith("div", &get(lhs, &regs)?, &get(rhs, &regs)?)
                    .ok_or_else(|| MetaError::IrInvalid("div by zero or overflow".to_string()))?;
                regs.insert(dst.clone(), v);
            }
            IrOp::Eq { dst, lhs, rhs } => {
                let eq = get(lhs, &regs)? == get(rhs, &regs)?;
                regs.insert(dst.clone(), IrValue::Bool(eq));
            }
            IrOp::Lt { dst, lhs, rhs } => {
                let b = fold_cmp_lt(&get(lhs, &regs)?, &get(rhs, &regs)?)
                    .ok_or_else(|| MetaError::IrInvalid("lt type error".to_string()))?;
                regs.insert(dst.clone(), IrValue::Bool(b));
            }
            IrOp::Gt { dst, lhs, rhs } => {
                let b = fold_cmp_lt(&get(rhs, &regs)?, &get(lhs, &regs)?)
                    .ok_or_else(|| MetaError::IrInvalid("gt type error".to_string()))?;
                regs.insert(dst.clone(), IrValue::Bool(b));
            }
            IrOp::And { dst, lhs, rhs } => {
                let (IrValue::Bool(a), IrValue::Bool(b)) = (get(lhs, &regs)?, get(rhs, &regs)?)
                else {
                    return Err(MetaError::IrInvalid("and expects bools".to_string()));
                };
                regs.insert(dst.clone(), IrValue::Bool(a && b));
            }
            IrOp::Or { dst, lhs, rhs } => {
                let (IrValue::Bool(a), IrValue::Bool(b)) = (get(lhs, &regs)?, get(rhs, &regs)?)
                else {
                    return Err(MetaError::IrInvalid("or expects bools".to_string()));
                };
                regs.insert(dst.clone(), IrValue::Bool(a || b));
            }
            IrOp::Not { dst, operand } => {
                let IrValue::Bool(a) = get(operand, &regs)? else {
                    return Err(MetaError::IrInvalid("not expects bool".to_string()));
                };
                regs.insert(dst.clone(), IrValue::Bool(!a));
            }
            IrOp::Select {
                dst,
                cond,
                then_val,
                else_val,
            } => {
                let IrValue::Bool(c) = get(cond, &regs)? else {
                    return Err(MetaError::IrInvalid("select expects bool cond".to_string()));
                };
                let chosen = if c {
                    get(then_val, &regs)?
                } else {
                    get(else_val, &regs)?
                };
                regs.insert(dst.clone(), chosen);
            }
            IrOp::Call { dst, callee, args } => {
                let mut eval_args = Vec::with_capacity(args.len());
                for a in args {
                    eval_args.push(get(a, &regs)?);
                }
                let res = eval_function_ir(functions, callee, &eval_args, fuel, depth + 1)?;
                regs.insert(dst.clone(), res);
            }
            IrOp::Return { value } => {
                return match value {
                    Some(r) => get(r, &regs),
                    None => Ok(IrValue::Unit),
                };
            }
        }
    }

    Ok(IrValue::Unit)
}
