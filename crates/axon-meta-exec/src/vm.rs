use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::error::{MetaError, MetaResult};
use crate::host::{AssetTransform, MetaHost};
use crate::ir::{
    BuildEdge, BuildNode, CompileTimeTest, Declaration, FunctionIr, IrValue, PassSpec, Severity,
    Span,
};

/// A meta-program executable by `forge.meta.execute`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "format", content = "program", rename_all = "snake_case")]
pub enum MetaProgram {
    Script(String),
    JsonAst(ProgramAst),
}

impl MetaProgram {
    pub fn script(src: impl Into<String>) -> Self {
        Self::Script(src.into())
    }

    pub fn from_json(json_str: &str) -> MetaResult<Self> {
        let ast: ProgramAst = serde_json::from_str(json_str)
            .map_err(|e| MetaError::VmParse(format!("JSON AST parse error: {e}")))?;
        Ok(Self::JsonAst(ast))
    }

    pub fn compile(&self) -> MetaResult<ProgramAst> {
        match self {
            Self::Script(src) => parse_script(src),
            Self::JsonAst(ast) => Ok(ast.clone()),
        }
    }

    /// Deterministic canonical SHA-256 digest of the program.
    pub fn digest_sha256(&self) -> MetaResult<String> {
        let canonical = match self {
            Self::Script(s) => format!("script:{s}"),
            Self::JsonAst(ast) => {
                let json = serde_json::to_string(ast)
                    .map_err(|e| MetaError::VmParse(format!("AST serialize error: {e}")))?;
                format!("json_ast:{json}")
            }
        };
        let mut hasher = Sha256::new();
        hasher.update(canonical.as_bytes());
        Ok(hex::encode(hasher.finalize()))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgramAst {
    pub statements: Vec<Stmt>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "stmt", rename_all = "snake_case")]
pub enum Stmt {
    Let {
        name: String,
        value: Expr,
    },
    Assign {
        name: String,
        value: Expr,
    },
    If {
        cond: Expr,
        then_body: Vec<Stmt>,
        #[serde(default)]
        else_body: Vec<Stmt>,
    },
    While {
        cond: Expr,
        body: Vec<Stmt>,
    },
    Assert {
        cond: Expr,
        #[serde(default)]
        message: Option<Expr>,
    },
    Return {
        #[serde(default)]
        value: Option<Expr>,
    },
    Expr {
        expr: Expr,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "expr", rename_all = "snake_case")]
pub enum Expr {
    Lit {
        value: Value,
    },
    Var {
        name: String,
    },
    List {
        items: Vec<Expr>,
    },
    Object {
        entries: BTreeMap<String, Expr>,
    },
    Unary {
        op: UnaryOp,
        operand: Box<Expr>,
    },
    Binary {
        op: BinaryOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Field {
        object: Box<Expr>,
        field: String,
    },
    Index {
        object: Box<Expr>,
        index: Box<Expr>,
    },
    Call {
        callee: String,
        #[serde(default)]
        args: Vec<Expr>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnaryOp {
    Not,
    Neg,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

/// Deterministic, fuel-metered, memory-tracked AST VM for compile-time meta-programs.
pub struct MetaVm {
    env: BTreeMap<String, Value>,
    returned: Option<Value>,
}

impl MetaVm {
    pub fn new() -> Self {
        Self {
            env: BTreeMap::new(),
            returned: None,
        }
    }

    pub fn execute(&mut self, ast: &ProgramAst, host: &mut MetaHost<'_>) -> MetaResult<Value> {
        self.exec_block(&ast.statements, host)?;
        Ok(self.returned.clone().unwrap_or(Value::Null))
    }

    fn exec_block(&mut self, stmts: &[Stmt], host: &mut MetaHost<'_>) -> MetaResult<()> {
        for stmt in stmts {
            if self.returned.is_some() {
                break;
            }
            self.exec_stmt(stmt, host)?;
        }
        Ok(())
    }

    fn exec_stmt(&mut self, stmt: &Stmt, host: &mut MetaHost<'_>) -> MetaResult<()> {
        host.sandbox.consume_fuel(1)?;
        match stmt {
            Stmt::Let { name, value } => {
                let val = self.eval_expr(value, host)?;
                let est_mem = estimate_json_bytes(&val);
                host.sandbox.allocate_memory(est_mem)?;
                self.env.insert(name.clone(), val);
            }
            Stmt::Assign { name, value } => {
                if !self.env.contains_key(name) {
                    return Err(MetaError::VmRuntime(format!(
                        "assignment to undeclared variable '{name}'"
                    )));
                }
                let val = self.eval_expr(value, host)?;
                self.env.insert(name.clone(), val);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let c = self.eval_expr(cond, host)?;
                if is_truthy(&c) {
                    self.exec_block(then_body, host)?;
                } else if !else_body.is_empty() {
                    self.exec_block(else_body, host)?;
                }
            }
            Stmt::While { cond, body } => {
                loop {
                    host.sandbox.consume_fuel(1)?;
                    let c = self.eval_expr(cond, host)?;
                    if !is_truthy(&c) {
                        break;
                    }
                    self.exec_block(body, host)?;
                    if self.returned.is_some() {
                        break;
                    }
                }
            }
            Stmt::Assert { cond, message } => {
                let c = self.eval_expr(cond, host)?;
                if !is_truthy(&c) {
                    let msg = match message {
                        Some(m) => value_to_display(&self.eval_expr(m, host)?),
                        None => "assertion failed".to_string(),
                    };
                    return Err(MetaError::AssertFailed(msg));
                }
            }
            Stmt::Return { value } => {
                let val = match value {
                    Some(e) => self.eval_expr(e, host)?,
                    None => Value::Null,
                };
                self.returned = Some(val);
            }
            Stmt::Expr { expr } => {
                let _ = self.eval_expr(expr, host)?;
            }
        }
        Ok(())
    }

    fn eval_expr(&mut self, expr: &Expr, host: &mut MetaHost<'_>) -> MetaResult<Value> {
        host.sandbox.consume_fuel(1)?;
        match expr {
            Expr::Lit { value } => Ok(value.clone()),
            Expr::Var { name } => self.env.get(name).cloned().ok_or_else(|| {
                MetaError::VmRuntime(format!("undefined variable '{name}'"))
            }),
            Expr::List { items } => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(self.eval_expr(item, host)?);
                }
                Ok(Value::Array(out))
            }
            Expr::Object { entries } => {
                let mut map = Map::new();
                for (k, v) in entries {
                    map.insert(k.clone(), self.eval_expr(v, host)?);
                }
                Ok(Value::Object(map))
            }
            Expr::Unary { op, operand } => {
                let v = self.eval_expr(operand, host)?;
                match op {
                    UnaryOp::Not => Ok(Value::Bool(!is_truthy(&v))),
                    UnaryOp::Neg => {
                        if let Some(i) = v.as_i64() {
                            Ok(Value::from(i.wrapping_neg()))
                        } else if let Some(f) = v.as_f64() {
                            Ok(Value::from(-f))
                        } else {
                            Err(MetaError::VmRuntime(format!(
                                "cannot negate non-numeric value {v}"
                            )))
                        }
                    }
                }
            }
            Expr::Binary { op, lhs, rhs } => {
                // Short-circuit boolean ops
                if matches!(op, BinaryOp::And) {
                    let lv = self.eval_expr(lhs, host)?;
                    if !is_truthy(&lv) {
                        return Ok(Value::Bool(false));
                    }
                    let rv = self.eval_expr(rhs, host)?;
                    return Ok(Value::Bool(is_truthy(&rv)));
                }
                if matches!(op, BinaryOp::Or) {
                    let lv = self.eval_expr(lhs, host)?;
                    if is_truthy(&lv) {
                        return Ok(Value::Bool(true));
                    }
                    let rv = self.eval_expr(rhs, host)?;
                    return Ok(Value::Bool(is_truthy(&rv)));
                }
                let lv = self.eval_expr(lhs, host)?;
                let rv = self.eval_expr(rhs, host)?;
                eval_binary(*op, &lv, &rv)
            }
            Expr::Field { object, field } => {
                let obj = self.eval_expr(object, host)?;
                match obj {
                    Value::Object(map) => Ok(map.get(field).cloned().unwrap_or(Value::Null)),
                    other => Err(MetaError::VmRuntime(format!(
                        "cannot access field '.{field}' on non-object {other}"
                    ))),
                }
            }
            Expr::Index { object, index } => {
                let obj = self.eval_expr(object, host)?;
                let idx = self.eval_expr(index, host)?;
                match (&obj, &idx) {
                    (Value::Array(arr), Value::Number(n)) => {
                        let i = n.as_u64().ok_or_else(|| {
                            MetaError::VmRuntime(format!("invalid array index {n}"))
                        })? as usize;
                        arr.get(i).cloned().ok_or_else(|| {
                            MetaError::VmRuntime(format!(
                                "array index {i} out of bounds (len {})",
                                arr.len()
                            ))
                        })
                    }
                    (Value::Object(map), Value::String(k)) => {
                        Ok(map.get(k).cloned().unwrap_or(Value::Null))
                    }
                    _ => Err(MetaError::VmRuntime(format!(
                        "invalid index operation {obj}[{idx}]"
                    ))),
                }
            }
            Expr::Call { callee, args } => {
                let mut eval_args = Vec::with_capacity(args.len());
                for a in args {
                    eval_args.push(self.eval_expr(a, host)?);
                }
                dispatch_call(callee, eval_args, host)
            }
        }
    }
}

impl Default for MetaVm {
    fn default() -> Self {
        Self::new()
    }
}

fn dispatch_call(callee: &str, args: Vec<Value>, host: &mut MetaHost<'_>) -> MetaResult<Value> {
    match callee {
        // ---- Builtin helpers ----
        "len" => {
            expect_arity(callee, &args, 1, 1)?;
            let n = match &args[0] {
                Value::String(s) => s.len(),
                Value::Array(a) => a.len(),
                Value::Object(m) => m.len(),
                other => {
                    return Err(MetaError::VmRuntime(format!(
                        "len() unsupported for {other}"
                    )));
                }
            };
            Ok(Value::from(n as u64))
        }

        // ---- 14 first-class forge.meta.* operations ----
        "forge.meta.inspect_types" => {
            expect_arity(callee, &args, 0, 0)?;
            let types = host.inspect_types()?;
            to_json(types)
        }
        "forge.meta.inspect_ir" => {
            expect_arity(callee, &args, 0, 1)?;
            let fn_name = args.first().and_then(|v| v.as_str());
            let fns = host.inspect_ir(fn_name)?;
            to_json(fns)
        }
        "forge.meta.generate_declarations" => {
            expect_arity(callee, &args, 1, 1)?;
            let decls: Vec<Declaration> = from_json(callee, args[0].clone())?;
            let count = host.generate_declarations(decls)?;
            Ok(Value::from(count as u64))
        }
        "forge.meta.generate_data" => {
            expect_arity(callee, &args, 2, 3)?;
            let name = expect_str(callee, &args[0])?;
            let bytes = match &args[1] {
                Value::String(s) => s.as_bytes().to_vec(),
                Value::Array(arr) => {
                    let mut out = Vec::with_capacity(arr.len());
                    for item in arr {
                        let b = item.as_u64().ok_or_else(|| {
                            MetaError::VmRuntime(
                                "generate_data byte array must contain u8 integers".to_string(),
                            )
                        })?;
                        if b > 255 {
                            return Err(MetaError::VmRuntime(format!(
                                "generate_data byte out of range: {b}"
                            )));
                        }
                        out.push(b as u8);
                    }
                    out
                }
                other => {
                    return Err(MetaError::VmRuntime(format!(
                        "generate_data expects string or byte array, got {other}"
                    )));
                }
            };
            let write_path = args.get(2).and_then(|v| v.as_str());
            let digest = host.generate_data(name, bytes, write_path)?;
            Ok(Value::String(digest))
        }
        "forge.meta.generate_code" => {
            expect_arity(callee, &args, 2, 3)?;
            let name = expect_str(callee, &args[0])?;
            let source = expect_str(callee, &args[1])?;
            let write_path = args.get(2).and_then(|v| v.as_str());
            let digest = host.generate_code(name, source, write_path)?;
            Ok(Value::String(digest))
        }
        "forge.meta.replace_ir" => {
            expect_arity(callee, &args, 2, 2)?;
            let fn_name = expect_str(callee, &args[0])?;
            let new_ir: FunctionIr = from_json(callee, args[1].clone())?;
            let digest = host.replace_ir(fn_name, new_ir)?;
            Ok(Value::String(digest))
        }
        "forge.meta.specialize_function" => {
            expect_arity(callee, &args, 2, 2)?;
            let fn_name = expect_str(callee, &args[0])?;
            let raw_map = args[1].as_object().ok_or_else(|| {
                MetaError::VmRuntime("specialize_function expects const_args object".to_string())
            })?;
            let mut const_args: BTreeMap<String, IrValue> = BTreeMap::new();
            for (k, v) in raw_map {
                let ir_val = json_to_ir_value(v)?;
                const_args.insert(k.clone(), ir_val);
            }
            let specialized = host.specialize_function(fn_name, const_args)?;
            to_json(specialized)
        }
        "forge.meta.register_pass" => {
            expect_arity(callee, &args, 1, 1)?;
            let pass: PassSpec = from_json(callee, args[0].clone())?;
            host.register_pass(pass)?;
            Ok(Value::Bool(true))
        }
        "forge.meta.run_tests" => {
            expect_arity(callee, &args, 1, 1)?;
            let tests: Vec<CompileTimeTest> = from_json(callee, args[0].clone())?;
            let results = host.run_tests(tests)?;
            to_json(results)
        }
        "forge.meta.generate_bindings" => {
            expect_arity(callee, &args, 1, 2)?;
            let target_lang = expect_str(callee, &args[0])?;
            let write_path = args.get(1).and_then(|v| v.as_str());
            let code = host.generate_bindings(target_lang, write_path)?;
            Ok(Value::String(code))
        }
        "forge.meta.process_assets" => {
            expect_arity(callee, &args, 3, 3)?;
            let glob = expect_str(callee, &args[0])?;
            let transform = match &args[1] {
                Value::String(s) => AssetTransform::from_name(s)?,
                obj @ Value::Object(_) => from_json(callee, obj.clone())?,
                other => {
                    return Err(MetaError::VmRuntime(format!(
                        "process_assets expects transform string or object, got {other}"
                    )));
                }
            };
            let output_dir = expect_str(callee, &args[2])?;
            let paths = host.process_assets(glob, transform, output_dir)?;
            to_json(paths)
        }
        "forge.meta.construct_build_graph" => {
            expect_arity(callee, &args, 2, 2)?;
            let nodes: Vec<BuildNode> = from_json(callee, args[0].clone())?;
            let edges: Vec<BuildEdge> = from_json(callee, args[1].clone())?;
            let order = host.construct_build_graph(nodes, edges)?;
            to_json(order)
        }
        "forge.meta.request_optimization_experiment" => {
            expect_arity(callee, &args, 2, 3)?;
            let fn_name = expect_str(callee, &args[0])?;
            let goal = expect_str(callee, &args[1])?;
            let constraints: BTreeMap<String, Value> = match args.get(2) {
                Some(Value::Null) | None => BTreeMap::new(),
                Some(v) => from_json(callee, v.clone())?,
            };
            let ticket = host.request_optimization_experiment(fn_name, goal, constraints)?;
            to_json(ticket)
        }
        "forge.meta.emit_diagnostic" => {
            expect_arity(callee, &args, 3, 4)?;
            let sev_str = expect_str(callee, &args[0])?;
            let severity = match sev_str.to_ascii_lowercase().as_str() {
                "note" | "info" => Severity::Note,
                "warning" | "warn" => Severity::Warning,
                "error" | "err" => Severity::Error,
                other => {
                    return Err(MetaError::VmRuntime(format!(
                        "invalid diagnostic severity '{other}'"
                    )));
                }
            };
            let code = expect_str(callee, &args[1])?;
            let message = expect_str(callee, &args[2])?;
            let span: Option<Span> = match args.get(3) {
                Some(Value::Null) | None => None,
                Some(v) => Some(from_json(callee, v.clone())?),
            };
            let diag = host.emit_diagnostic(severity, code, message, span)?;
            to_json(diag)
        }

        // ---- Sandboxed capability host primitives ----
        "forge.fs.read" => {
            expect_arity(callee, &args, 1, 1)?;
            let path = expect_str(callee, &args[0])?;
            let content = host.sandbox.read_file_string(path)?;
            Ok(Value::String(content))
        }
        "forge.fs.write" => {
            expect_arity(callee, &args, 2, 2)?;
            let path = expect_str(callee, &args[0])?;
            let content = expect_str(callee, &args[1])?;
            let rel = host.sandbox.stage_write(path, content.as_bytes().to_vec())?;
            Ok(Value::String(rel))
        }
        "forge.net.fetch" => {
            expect_arity(callee, &args, 1, 1)?;
            let url = expect_str(callee, &args[0])?;
            host.sandbox.check_network(url)?;
            Ok(Value::Null)
        }
        "forge.proc.spawn" => {
            expect_arity(callee, &args, 1, 1)?;
            let cmd = expect_str(callee, &args[0])?;
            host.sandbox.check_process_spawn(cmd)?;
            Ok(Value::Null)
        }
        "forge.env.get" => {
            expect_arity(callee, &args, 1, 1)?;
            let key = expect_str(callee, &args[0])?;
            let val = host.sandbox.read_env(key)?;
            Ok(val.map(Value::String).unwrap_or(Value::Null))
        }
        "forge.secrets.get" => {
            expect_arity(callee, &args, 1, 1)?;
            let name = expect_str(callee, &args[0])?;
            let val = host.sandbox.read_secret(name)?;
            Ok(Value::String(val))
        }
        "forge.sys.clock_ms" => {
            expect_arity(callee, &args, 0, 0)?;
            let ms = host.sandbox.clock_ms()?;
            Ok(Value::from(ms))
        }
        "forge.sys.rand_u64" => {
            expect_arity(callee, &args, 0, 0)?;
            let r = host.sandbox.rand_u64()?;
            Ok(Value::from(r))
        }
        "forge.mem.alloc" => {
            expect_arity(callee, &args, 1, 1)?;
            let bytes = args[0].as_u64().ok_or_else(|| {
                MetaError::VmRuntime("forge.mem.alloc expects non-negative integer bytes".into())
            })?;
            host.sandbox.allocate_memory(bytes)?;
            Ok(Value::from(bytes))
        }
        other => Err(MetaError::VmRuntime(format!(
            "unknown host function '{other}'"
        ))),
    }
}

fn json_to_ir_value(v: &Value) -> MetaResult<IrValue> {
    // Support either tagged IrValue JSON (`{"kind": "i64", "value": 4}`) or plain JSON literals.
    if let Value::Object(map) = v {
        if map.contains_key("kind") {
            if let Ok(ir_val) = serde_json::from_value::<IrValue>(v.clone()) {
                return Ok(ir_val);
            }
        }
    }
    match v {
        Value::Null => Ok(IrValue::Unit),
        Value::Bool(b) => Ok(IrValue::Bool(*b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(IrValue::I64(i))
            } else if let Some(f) = n.as_f64() {
                Ok(IrValue::F64(f))
            } else {
                Err(MetaError::VmRuntime(format!("unsupported numeric literal {n}")))
            }
        }
        Value::String(s) => Ok(IrValue::Str(s.clone())),
        Value::Array(arr) => {
            let mut items = Vec::with_capacity(arr.len());
            for item in arr {
                items.push(json_to_ir_value(item)?);
            }
            Ok(IrValue::List(items))
        }
        other => Err(MetaError::VmRuntime(format!(
            "cannot convert JSON value to IrValue: {other}"
        ))),
    }
}

fn expect_arity(name: &str, args: &[Value], min: usize, max: usize) -> MetaResult<()> {
    if args.len() < min || args.len() > max {
        return Err(MetaError::VmRuntime(format!(
            "{name} expects {min}..={max} args, got {}",
            args.len()
        )));
    }
    Ok(())
}

fn expect_str<'a>(name: &str, val: &'a Value) -> MetaResult<&'a str> {
    val.as_str()
        .ok_or_else(|| MetaError::VmRuntime(format!("{name} expected string argument, got {val}")))
}

fn from_json<T: serde::de::DeserializeOwned>(name: &str, val: Value) -> MetaResult<T> {
    serde_json::from_value(val)
        .map_err(|e| MetaError::VmRuntime(format!("{name} argument decode error: {e}")))
}

fn to_json<T: Serialize>(val: T) -> MetaResult<Value> {
    serde_json::to_value(val)
        .map_err(|e| MetaError::VmRuntime(format!("result encode error: {e}")))
}

fn is_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_i64().map(|i| i != 0).unwrap_or_else(|| {
            n.as_f64().map(|f| f != 0.0).unwrap_or(false)
        }),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(m) => !m.is_empty(),
    }
}

fn value_to_display(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn estimate_json_bytes(v: &Value) -> u64 {
    match v {
        Value::Null | Value::Bool(_) | Value::Number(_) => 16,
        Value::String(s) => 24 + s.len() as u64,
        Value::Array(arr) => 24 + arr.iter().map(estimate_json_bytes).sum::<u64>(),
        Value::Object(map) => {
            32 + map
                .iter()
                .map(|(k, v)| k.len() as u64 + estimate_json_bytes(v))
                .sum::<u64>()
        }
    }
}

fn eval_binary(op: BinaryOp, lv: &Value, rv: &Value) -> MetaResult<Value> {
    match op {
        BinaryOp::Eq => Ok(Value::Bool(lv == rv)),
        BinaryOp::Ne => Ok(Value::Bool(lv != rv)),
        BinaryOp::Add => {
            if let (Some(a), Some(b)) = (lv.as_i64(), rv.as_i64()) {
                Ok(Value::from(a.wrapping_add(b)))
            } else if let (Some(a), Some(b)) = (lv.as_f64(), rv.as_f64()) {
                Ok(Value::from(a + b))
            } else if let (Value::String(a), Value::String(b)) = (lv, rv) {
                Ok(Value::String(format!("{a}{b}")))
            } else {
                Err(MetaError::VmRuntime(format!(
                    "cannot add {lv} and {rv}"
                )))
            }
        }
        BinaryOp::Sub => numeric_binop(lv, rv, |a, b| a.wrapping_sub(b), |a, b| a - b),
        BinaryOp::Mul => numeric_binop(lv, rv, |a, b| a.wrapping_mul(b), |a, b| a * b),
        BinaryOp::Div => {
            if let (Some(a), Some(b)) = (lv.as_i64(), rv.as_i64()) {
                if b == 0 {
                    return Err(MetaError::VmRuntime("division by zero".to_string()));
                }
                Ok(Value::from(a / b))
            } else if let (Some(a), Some(b)) = (lv.as_f64(), rv.as_f64()) {
                if b == 0.0 {
                    return Err(MetaError::VmRuntime("division by zero".to_string()));
                }
                Ok(Value::from(a / b))
            } else {
                Err(MetaError::VmRuntime(format!("cannot divide {lv} by {rv}")))
            }
        }
        BinaryOp::Mod => {
            if let (Some(a), Some(b)) = (lv.as_i64(), rv.as_i64()) {
                if b == 0 {
                    return Err(MetaError::VmRuntime("modulo by zero".to_string()));
                }
                Ok(Value::from(a % b))
            } else {
                Err(MetaError::VmRuntime(format!(
                    "modulo expects integers, got {lv} and {rv}"
                )))
            }
        }
        BinaryOp::Lt => numeric_cmp(lv, rv, |a, b| a < b, |a, b| a < b),
        BinaryOp::Le => numeric_cmp(lv, rv, |a, b| a <= b, |a, b| a <= b),
        BinaryOp::Gt => numeric_cmp(lv, rv, |a, b| a > b, |a, b| a > b),
        BinaryOp::Ge => numeric_cmp(lv, rv, |a, b| a >= b, |a, b| a >= b),
        BinaryOp::And | BinaryOp::Or => unreachable!("handled with short-circuit"),
    }
}

fn numeric_binop(
    lv: &Value,
    rv: &Value,
    fi: impl FnOnce(i64, i64) -> i64,
    ff: impl FnOnce(f64, f64) -> f64,
) -> MetaResult<Value> {
    if let (Some(a), Some(b)) = (lv.as_i64(), rv.as_i64()) {
        Ok(Value::from(fi(a, b)))
    } else if let (Some(a), Some(b)) = (lv.as_f64(), rv.as_f64()) {
        Ok(Value::from(ff(a, b)))
    } else {
        Err(MetaError::VmRuntime(format!(
            "numeric binary op invalid on {lv} and {rv}"
        )))
    }
}

fn numeric_cmp(
    lv: &Value,
    rv: &Value,
    fi: impl FnOnce(i64, i64) -> bool,
    ff: impl FnOnce(f64, f64) -> bool,
) -> MetaResult<Value> {
    if let (Some(a), Some(b)) = (lv.as_i64(), rv.as_i64()) {
        Ok(Value::Bool(fi(a, b)))
    } else if let (Some(a), Some(b)) = (lv.as_f64(), rv.as_f64()) {
        Ok(Value::Bool(ff(a, b)))
    } else {
        Err(MetaError::VmRuntime(format!(
            "numeric comparison invalid on {lv} and {rv}"
        )))
    }
}

// ============================================================================
// Recursive-descent tokenizer & parser for the textual Meta-Program DSL
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
    True,
    False,
    Null,
    Let,
    If,
    Else,
    While,
    Assert,
    Return,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Colon,
    Semi,
    Dot,
    Eq,
    EqEq,
    Bang,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    AndAnd,
    OrOr,
    Eof,
}

fn tokenize(src: &str) -> MetaResult<Vec<Token>> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut tokens = Vec::new();

    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment
        if c == '/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment
        if c == '/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err(MetaError::VmParse("unterminated block comment".to_string()));
            }
            continue;
        }
        // String literal
        if c == '"' {
            i += 1;
            let mut s = String::new();
            let mut closed = false;
            while i < bytes.len() {
                let ch = bytes[i] as char;
                if ch == '"' {
                    i += 1;
                    closed = true;
                    break;
                }
                if ch == '\\' {
                    i += 1;
                    if i >= bytes.len() {
                        return Err(MetaError::VmParse("unterminated escape in string".into()));
                    }
                    match bytes[i] as char {
                        'n' => s.push('\n'),
                        'r' => s.push('\r'),
                        't' => s.push('\t'),
                        '"' => s.push('"'),
                        '\\' => s.push('\\'),
                        other => s.push(other),
                    }
                    i += 1;
                } else {
                    // Handle UTF-8 char boundary safely
                    let rest = &src[i..];
                    let ch = rest.chars().next().unwrap();
                    s.push(ch);
                    i += ch.len_utf8();
                }
            }
            if !closed {
                return Err(MetaError::VmParse("unterminated string literal".into()));
            }
            tokens.push(Token::Str(s));
            continue;
        }
        // Number literal
        if c.is_ascii_digit() {
            let start = i;
            let mut is_float = false;
            while i < bytes.len() && (bytes[i] as char).is_ascii_digit() {
                i += 1;
            }
            if i < bytes.len()
                && bytes[i] == b'.'
                && i + 1 < bytes.len()
                && (bytes[i + 1] as char).is_ascii_digit()
            {
                is_float = true;
                i += 1;
                while i < bytes.len() && (bytes[i] as char).is_ascii_digit() {
                    i += 1;
                }
            }
            let lexeme = &src[start..i];
            if is_float {
                let f: f64 = lexeme
                    .parse()
                    .map_err(|e| MetaError::VmParse(format!("bad float '{lexeme}': {e}")))?;
                tokens.push(Token::Float(f));
            } else {
                let n: i64 = lexeme
                    .parse()
                    .map_err(|e| MetaError::VmParse(format!("bad int '{lexeme}': {e}")))?;
                tokens.push(Token::Int(n));
            }
            continue;
        }
        // Identifier or keyword
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < bytes.len()
                && ((bytes[i] as char).is_ascii_alphanumeric() || bytes[i] == b'_')
            {
                i += 1;
            }
            let ident = &src[start..i];
            let tok = match ident {
                "true" => Token::True,
                "false" => Token::False,
                "null" => Token::Null,
                "let" => Token::Let,
                "if" => Token::If,
                "else" => Token::Else,
                "while" => Token::While,
                "assert" => Token::Assert,
                "return" => Token::Return,
                _ => Token::Ident(ident.to_string()),
            };
            tokens.push(tok);
            continue;
        }

        // Two-char operators
        let next = bytes.get(i + 1).copied();
        match (bytes[i], next) {
            (b'=', Some(b'=')) => {
                tokens.push(Token::EqEq);
                i += 2;
                continue;
            }
            (b'!', Some(b'=')) => {
                tokens.push(Token::BangEq);
                i += 2;
                continue;
            }
            (b'<', Some(b'=')) => {
                tokens.push(Token::Le);
                i += 2;
                continue;
            }
            (b'>', Some(b'=')) => {
                tokens.push(Token::Ge);
                i += 2;
                continue;
            }
            (b'&', Some(b'&')) => {
                tokens.push(Token::AndAnd);
                i += 2;
                continue;
            }
            (b'|', Some(b'|')) => {
                tokens.push(Token::OrOr);
                i += 2;
                continue;
            }
            _ => {}
        }

        let single = match c {
            '(' => Token::LParen,
            ')' => Token::RParen,
            '{' => Token::LBrace,
            '}' => Token::RBrace,
            '[' => Token::LBracket,
            ']' => Token::RBracket,
            ',' => Token::Comma,
            ':' => Token::Colon,
            ';' => Token::Semi,
            '.' => Token::Dot,
            '=' => Token::Eq,
            '!' => Token::Bang,
            '<' => Token::Lt,
            '>' => Token::Gt,
            '+' => Token::Plus,
            '-' => Token::Minus,
            '*' => Token::Star,
            '/' => Token::Slash,
            '%' => Token::Percent,
            other => {
                return Err(MetaError::VmParse(format!(
                    "unexpected character '{other}' at byte {i}"
                )));
            }
        };
        tokens.push(single);
        i += 1;
    }

    tokens.push(Token::Eof);
    Ok(tokens)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> &Token {
        self.tokens.get(self.pos).unwrap_or(&Token::Eof)
    }

    fn peek_next(&self) -> &Token {
        self.tokens.get(self.pos + 1).unwrap_or(&Token::Eof)
    }

    fn advance(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn expect(&mut self, expected: &Token) -> MetaResult<()> {
        let got = self.advance();
        if &got != expected {
            return Err(MetaError::VmParse(format!(
                "expected {:?}, got {:?}",
                expected, got
            )));
        }
        Ok(())
    }

    fn parse_program(&mut self) -> MetaResult<ProgramAst> {
        let mut statements = Vec::new();
        while !matches!(self.peek(), Token::Eof) {
            statements.push(self.parse_stmt()?);
        }
        Ok(ProgramAst { statements })
    }

    fn parse_block(&mut self) -> MetaResult<Vec<Stmt>> {
        self.expect(&Token::LBrace)?;
        let mut stmts = Vec::new();
        while !matches!(self.peek(), Token::RBrace | Token::Eof) {
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&Token::RBrace)?;
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> MetaResult<Stmt> {
        match self.peek() {
            Token::Let => {
                self.advance();
                let name = match self.advance() {
                    Token::Ident(s) => s,
                    other => {
                        return Err(MetaError::VmParse(format!(
                            "expected identifier after 'let', got {other:?}"
                        )));
                    }
                };
                self.expect(&Token::Eq)?;
                let value = self.parse_expr()?;
                self.expect(&Token::Semi)?;
                Ok(Stmt::Let { name, value })
            }
            Token::If => {
                self.advance();
                let cond = self.parse_expr()?;
                let then_body = self.parse_block()?;
                let else_body = if matches!(self.peek(), Token::Else) {
                    self.advance();
                    if matches!(self.peek(), Token::If) {
                        vec![self.parse_stmt()?]
                    } else {
                        self.parse_block()?
                    }
                } else {
                    vec![]
                };
                Ok(Stmt::If {
                    cond,
                    then_body,
                    else_body,
                })
            }
            Token::While => {
                self.advance();
                let cond = self.parse_expr()?;
                let body = self.parse_block()?;
                Ok(Stmt::While { cond, body })
            }
            Token::Assert => {
                self.advance();
                self.expect(&Token::LParen)?;
                let cond = self.parse_expr()?;
                let message = if matches!(self.peek(), Token::Comma) {
                    self.advance();
                    Some(self.parse_expr()?)
                } else {
                    None
                };
                self.expect(&Token::RParen)?;
                self.expect(&Token::Semi)?;
                Ok(Stmt::Assert { cond, message })
            }
            Token::Return => {
                self.advance();
                let value = if matches!(self.peek(), Token::Semi) {
                    None
                } else {
                    Some(self.parse_expr()?)
                };
                self.expect(&Token::Semi)?;
                Ok(Stmt::Return { value })
            }
            Token::Ident(_) if matches!(self.peek_next(), Token::Eq) => {
                let Token::Ident(name) = self.advance() else {
                    unreachable!();
                };
                self.advance(); // '='
                let value = self.parse_expr()?;
                self.expect(&Token::Semi)?;
                Ok(Stmt::Assign { name, value })
            }
            _ => {
                let expr = self.parse_expr()?;
                self.expect(&Token::Semi)?;
                Ok(Stmt::Expr { expr })
            }
        }
    }

    fn parse_expr(&mut self) -> MetaResult<Expr> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> MetaResult<Expr> {
        let mut lhs = self.parse_and()?;
        while matches!(self.peek(), Token::OrOr) {
            self.advance();
            let rhs = self.parse_and()?;
            lhs = Expr::Binary {
                op: BinaryOp::Or,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> MetaResult<Expr> {
        let mut lhs = self.parse_equality()?;
        while matches!(self.peek(), Token::AndAnd) {
            self.advance();
            let rhs = self.parse_equality()?;
            lhs = Expr::Binary {
                op: BinaryOp::And,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_equality(&mut self) -> MetaResult<Expr> {
        let mut lhs = self.parse_cmp()?;
        loop {
            let op = match self.peek() {
                Token::EqEq => BinaryOp::Eq,
                Token::BangEq => BinaryOp::Ne,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_cmp()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> MetaResult<Expr> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek() {
                Token::Lt => BinaryOp::Lt,
                Token::Le => BinaryOp::Le,
                Token::Gt => BinaryOp::Gt,
                Token::Ge => BinaryOp::Ge,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_add()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> MetaResult<Expr> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                Token::Plus => BinaryOp::Add,
                Token::Minus => BinaryOp::Sub,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_mul()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> MetaResult<Expr> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Token::Star => BinaryOp::Mul,
                Token::Slash => BinaryOp::Div,
                Token::Percent => BinaryOp::Mod,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_unary()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> MetaResult<Expr> {
        match self.peek() {
            Token::Bang => {
                self.advance();
                let operand = self.parse_unary()?;
                Ok(Expr::Unary {
                    op: UnaryOp::Not,
                    operand: Box::new(operand),
                })
            }
            Token::Minus => {
                self.advance();
                let operand = self.parse_unary()?;
                Ok(Expr::Unary {
                    op: UnaryOp::Neg,
                    operand: Box::new(operand),
                })
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> MetaResult<Expr> {
        let mut expr = self.parse_primary()?;
        loop {
            match self.peek() {
                Token::Dot => {
                    self.advance();
                    let field = match self.advance() {
                        Token::Ident(s) => s,
                        other => {
                            return Err(MetaError::VmParse(format!(
                                "expected field name after '.', got {other:?}"
                            )));
                        }
                    };
                    expr = Expr::Field {
                        object: Box::new(expr),
                        field,
                    };
                }
                Token::LBracket => {
                    self.advance();
                    let index = self.parse_expr()?;
                    self.expect(&Token::RBracket)?;
                    expr = Expr::Index {
                        object: Box::new(expr),
                        index: Box::new(index),
                    };
                }
                Token::LParen => {
                    let callee = extract_callee_path(&expr).ok_or_else(|| {
                        MetaError::VmParse("invalid call target expression".to_string())
                    })?;
                    self.advance();
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Token::RParen) {
                        loop {
                            args.push(self.parse_expr()?);
                            if matches!(self.peek(), Token::Comma) {
                                self.advance();
                                if matches!(self.peek(), Token::RParen) {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(&Token::RParen)?;
                    expr = Expr::Call { callee, args };
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> MetaResult<Expr> {
        match self.advance() {
            Token::Null => Ok(Expr::Lit { value: Value::Null }),
            Token::True => Ok(Expr::Lit {
                value: Value::Bool(true),
            }),
            Token::False => Ok(Expr::Lit {
                value: Value::Bool(false),
            }),
            Token::Int(n) => Ok(Expr::Lit {
                value: Value::from(n),
            }),
            Token::Float(f) => Ok(Expr::Lit {
                value: Value::from(f),
            }),
            Token::Str(s) => Ok(Expr::Lit {
                value: Value::String(s),
            }),
            Token::Ident(name) => Ok(Expr::Var { name }),
            Token::LParen => {
                let inner = self.parse_expr()?;
                self.expect(&Token::RParen)?;
                Ok(inner)
            }
            Token::LBracket => {
                let mut items = Vec::new();
                if !matches!(self.peek(), Token::RBracket) {
                    loop {
                        items.push(self.parse_expr()?);
                        if matches!(self.peek(), Token::Comma) {
                            self.advance();
                            if matches!(self.peek(), Token::RBracket) {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }
                self.expect(&Token::RBracket)?;
                Ok(Expr::List { items })
            }
            Token::LBrace => {
                let mut entries = BTreeMap::new();
                if !matches!(self.peek(), Token::RBrace) {
                    loop {
                        let key = match self.advance() {
                            Token::Str(s) => s,
                            Token::Ident(s) => s,
                            other => {
                                return Err(MetaError::VmParse(format!(
                                    "expected object key, got {other:?}"
                                )));
                            }
                        };
                        self.expect(&Token::Colon)?;
                        let val = self.parse_expr()?;
                        entries.insert(key, val);
                        if matches!(self.peek(), Token::Comma) {
                            self.advance();
                            if matches!(self.peek(), Token::RBrace) {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }
                self.expect(&Token::RBrace)?;
                Ok(Expr::Object { entries })
            }
            other => Err(MetaError::VmParse(format!(
                "unexpected token in expression: {other:?}"
            ))),
        }
    }
}

fn extract_callee_path(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Var { name } => Some(name.clone()),
        Expr::Field { object, field } => {
            let prefix = extract_callee_path(object)?;
            Some(format!("{prefix}.{field}"))
        }
        _ => None,
    }
}

pub fn parse_script(src: &str) -> MetaResult<ProgramAst> {
    let tokens = tokenize(src)?;
    let mut parser = Parser::new(tokens);
    parser.parse_program()
}
