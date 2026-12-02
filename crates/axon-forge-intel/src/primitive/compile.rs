//! Neural -> Primitive Auto-Compilation (Forge Primitives v2 Pillar 2).
//!
//! Compiles recurring pure integer/arithmetic/comparison/conditional subproblem
//! expressions discovered during Cortex Wave runs directly into real, valid
//! WebAssembly MVP binary modules (`.wasm`), builds a content-addressed
//! [`ForgePrimitiveManifest`], executes the compiled `.wasm` module inside
//! [`WasmPluginPrimitive`], and verifies 100% exact equivalence across supplied
//! test cases and deterministic [`PropertyFuzzGenerator`] inputs.
//!
//! Holds no authority (`is_admission: false`): produces a verified candidate
//! bundle ready for CX-11 / CX-34 admission in `axon-loop`.

use std::collections::BTreeMap;
use std::time::Duration;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::contracts::{
    Backend, Contract, Determinism, ExecutionStatus, Fallback, ForgePrimitiveContract,
    ForgePrimitiveKind, ForgePrimitiveManifest, Implementation, SideEffects,
};
use crate::error::{ForgeError, Result};
use crate::primitive::wasm::{
    WasmPluginPrimitive, DEFAULT_WASM_MAX_MEMORY_BYTES, DEFAULT_WASM_MAX_STEPS,
};
use crate::primitive::{Context, ForgePrimitive, PropertyFuzzGenerator, TypedValue};
use crate::proc::CancelToken;

/// Specification for synthesizing a deterministic WASM Forge Primitive.
#[derive(Debug, Clone)]
pub struct SynthesisSpec {
    /// Capability id (e.g. `forge.intel.compiled_clamp_fee`).
    pub id: String,
    /// Revision string (e.g. `"1"`).
    pub revision: String,
    /// Ordered parameter names (mapped to WASM `i64` locals `0..N`).
    pub params: Vec<String>,
    /// Pure integer/conditional expression over `params`.
    pub expression: String,
    /// Explicit `(args, expected)` verification cases.
    pub test_cases: Vec<(Vec<i64>, i64)>,
    /// Number of deterministic `PropertyFuzzGenerator` equivalence probes.
    pub fuzz_count: usize,
    /// Deterministic fuzz seed.
    pub fuzz_seed: u64,
}

/// Verified candidate primitive bundle emitted by [`synthesize_wasm_primitive`].
#[derive(Debug, Clone)]
pub struct SynthesizedPrimitive {
    pub manifest: ForgePrimitiveManifest,
    pub wasm_bytes: Vec<u8>,
    pub artifact_digest: String,
    pub manifest_ref: String,
    pub tests_verified: usize,
    pub fuzz_cases_verified: usize,
    pub max_steps_observed: u64,
}

impl SynthesizedPrimitive {
    /// Render synthesis summary JSON (`is_admission: false`).
    pub fn summary_value(&self) -> Value {
        json!({
            "schema": "forge.intel.synthesized-primitive/1",
            "capability": self.manifest.capability_revision().to_string(),
            "artifact_digest": self.artifact_digest,
            "manifest_ref": self.manifest_ref,
            "wasm_size_bytes": self.wasm_bytes.len(),
            "tests_verified": self.tests_verified,
            "fuzz_cases_verified": self.fuzz_cases_verified,
            "max_steps_observed": self.max_steps_observed,
            "is_admission": false,
        })
    }
}

#[derive(Debug, Clone)]
enum Expr {
    Int(i64),
    Var(usize),
    Neg(Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    If(Box<Expr>, Box<Expr>, Box<Expr>),
    Min(Box<Expr>, Box<Expr>),
    Max(Box<Expr>, Box<Expr>),
    Abs(Box<Expr>),
}

#[derive(Debug, Clone, Copy)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    Int(i64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    LParen,
    RParen,
    Comma,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

fn lex(src: &str) -> std::result::Result<Vec<Tok>, String> {
    let b = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        match b[i] {
            b' ' | b'\t' | b'\n' | b'\r' => i += 1,
            b'+' => {
                out.push(Tok::Plus);
                i += 1;
            }
            b'-' => {
                out.push(Tok::Minus);
                i += 1;
            }
            b'*' => {
                out.push(Tok::Star);
                i += 1;
            }
            b'/' => {
                out.push(Tok::Slash);
                i += 1;
            }
            b'%' => {
                out.push(Tok::Percent);
                i += 1;
            }
            b'(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            b',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            b'=' if b.get(i + 1) == Some(&b'=') => {
                out.push(Tok::Eq);
                i += 2;
            }
            b'!' if b.get(i + 1) == Some(&b'=') => {
                out.push(Tok::Ne);
                i += 2;
            }
            b'<' if b.get(i + 1) == Some(&b'=') => {
                out.push(Tok::Le);
                i += 2;
            }
            b'>' if b.get(i + 1) == Some(&b'=') => {
                out.push(Tok::Ge);
                i += 2;
            }
            b'<' => {
                out.push(Tok::Lt);
                i += 1;
            }
            b'>' => {
                out.push(Tok::Gt);
                i += 1;
            }
            b'0'..=b'9' => {
                let start = i;
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
                let n = std::str::from_utf8(&b[start..i])
                    .unwrap()
                    .parse::<i64>()
                    .map_err(|_| "integer literal out of i64 range")?;
                out.push(Tok::Int(n));
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                    i += 1;
                }
                out.push(Tok::Ident(
                    std::str::from_utf8(&b[start..i]).unwrap().to_string(),
                ));
            }
            other => return Err(format!("unexpected character {:?}", other as char)),
        }
    }
    Ok(out)
}

struct Parser<'a> {
    toks: &'a [Tok],
    pos: usize,
    params: &'a [String],
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&'a Tok> {
        self.toks.get(self.pos)
    }
    fn next(&mut self) -> Option<&'a Tok> {
        let t = self.toks.get(self.pos);
        if t.is_some() {
            self.pos += 1;
        }
        t
    }
    fn expect(&mut self, want: &Tok) -> std::result::Result<(), String> {
        match self.next() {
            Some(t) if t == want => Ok(()),
            other => Err(format!("expected {want:?}, found {other:?}")),
        }
    }
    fn parse_cmp(&mut self) -> std::result::Result<Expr, String> {
        let mut left = self.parse_add()?;
        while let Some(op) = match self.peek() {
            Some(Tok::Eq) => Some(BinOp::Eq),
            Some(Tok::Ne) => Some(BinOp::Ne),
            Some(Tok::Lt) => Some(BinOp::Lt),
            Some(Tok::Le) => Some(BinOp::Le),
            Some(Tok::Gt) => Some(BinOp::Gt),
            Some(Tok::Ge) => Some(BinOp::Ge),
            _ => None,
        } {
            self.next();
            let right = self.parse_add()?;
            left = Expr::Bin(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_add(&mut self) -> std::result::Result<Expr, String> {
        let mut left = self.parse_mul()?;
        while let Some(op) = match self.peek() {
            Some(Tok::Plus) => Some(BinOp::Add),
            Some(Tok::Minus) => Some(BinOp::Sub),
            _ => None,
        } {
            self.next();
            let right = self.parse_mul()?;
            left = Expr::Bin(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_mul(&mut self) -> std::result::Result<Expr, String> {
        let mut left = self.parse_unary()?;
        while let Some(op) = match self.peek() {
            Some(Tok::Star) => Some(BinOp::Mul),
            Some(Tok::Slash) => Some(BinOp::Div),
            Some(Tok::Percent) => Some(BinOp::Rem),
            _ => None,
        } {
            self.next();
            let right = self.parse_unary()?;
            left = Expr::Bin(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_unary(&mut self) -> std::result::Result<Expr, String> {
        if self.peek() == Some(&Tok::Minus) {
            self.next();
            return Ok(Expr::Neg(Box::new(self.parse_unary()?)));
        }
        self.parse_atom()
    }
    fn parse_atom(&mut self) -> std::result::Result<Expr, String> {
        match self.next() {
            Some(Tok::Int(n)) => Ok(Expr::Int(*n)),
            Some(Tok::LParen) => {
                let e = self.parse_cmp()?;
                self.expect(&Tok::RParen)?;
                Ok(e)
            }
            Some(Tok::Ident(name)) => {
                if self.peek() == Some(&Tok::LParen) {
                    self.next();
                    match name.as_str() {
                        "abs" => {
                            let a = self.parse_cmp()?;
                            self.expect(&Tok::RParen)?;
                            Ok(Expr::Abs(Box::new(a)))
                        }
                        "min" => {
                            let a = self.parse_cmp()?;
                            self.expect(&Tok::Comma)?;
                            let b = self.parse_cmp()?;
                            self.expect(&Tok::RParen)?;
                            Ok(Expr::Min(Box::new(a), Box::new(b)))
                        }
                        "max" => {
                            let a = self.parse_cmp()?;
                            self.expect(&Tok::Comma)?;
                            let b = self.parse_cmp()?;
                            self.expect(&Tok::RParen)?;
                            Ok(Expr::Max(Box::new(a), Box::new(b)))
                        }
                        "clamp" => {
                            let x = self.parse_cmp()?;
                            self.expect(&Tok::Comma)?;
                            let lo = self.parse_cmp()?;
                            self.expect(&Tok::Comma)?;
                            let hi = self.parse_cmp()?;
                            self.expect(&Tok::RParen)?;
                            Ok(Expr::Min(
                                Box::new(Expr::Max(Box::new(x), Box::new(lo))),
                                Box::new(hi),
                            ))
                        }
                        "if" => {
                            let c = self.parse_cmp()?;
                            self.expect(&Tok::Comma)?;
                            let t = self.parse_cmp()?;
                            self.expect(&Tok::Comma)?;
                            let e = self.parse_cmp()?;
                            self.expect(&Tok::RParen)?;
                            Ok(Expr::If(Box::new(c), Box::new(t), Box::new(e)))
                        }
                        other => Err(format!("unknown builtin `{other}`")),
                    }
                } else {
                    let idx = self
                        .params
                        .iter()
                        .position(|p| p == name)
                        .ok_or_else(|| format!("unknown parameter `{name}`"))?;
                    Ok(Expr::Var(idx))
                }
            }
            other => Err(format!("unexpected token {other:?}")),
        }
    }
}

fn eval_ref(expr: &Expr, args: &[i64]) -> Option<i64> {
    Some(match expr {
        Expr::Int(n) => *n,
        Expr::Var(i) => *args.get(*i)?,
        Expr::Neg(a) => 0i64.wrapping_sub(eval_ref(a, args)?),
        Expr::Bin(op, a, b) => {
            let x = eval_ref(a, args)?;
            let y = eval_ref(b, args)?;
            match op {
                BinOp::Add => x.wrapping_add(y),
                BinOp::Sub => x.wrapping_sub(y),
                BinOp::Mul => x.wrapping_mul(y),
                BinOp::Div => {
                    if y == 0 || (x == i64::MIN && y == -1) {
                        return None;
                    }
                    x / y
                }
                BinOp::Rem => {
                    if y == 0 {
                        return None;
                    }
                    if x == i64::MIN && y == -1 {
                        0
                    } else {
                        x % y
                    }
                }
                BinOp::Eq => i64::from(x == y),
                BinOp::Ne => i64::from(x != y),
                BinOp::Lt => i64::from(x < y),
                BinOp::Le => i64::from(x <= y),
                BinOp::Gt => i64::from(x > y),
                BinOp::Ge => i64::from(x >= y),
            }
        }
        Expr::If(c, t, e) => {
            if eval_ref(c, args)? != 0 {
                eval_ref(t, args)?
            } else {
                eval_ref(e, args)?
            }
        }
        Expr::Min(a, b) => eval_ref(a, args)?.min(eval_ref(b, args)?),
        Expr::Max(a, b) => eval_ref(a, args)?.max(eval_ref(b, args)?),
        Expr::Abs(a) => {
            let x = eval_ref(a, args)?;
            if x < 0 {
                0i64.wrapping_sub(x)
            } else {
                x
            }
        }
    })
}

fn push_u32_leb(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn push_i64_leb(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        let done = (v == 0 && (b & 0x40) == 0) || (v == -1 && (b & 0x40) != 0);
        out.push(if done { b } else { b | 0x80 });
        if done {
            break;
        }
    }
}

fn emit_expr(expr: &Expr, code: &mut Vec<u8>, scratch_base: u32, next_scratch: &mut u32) {
    let mut alloc_tmp = || -> u32 {
        let idx = *next_scratch;
        *next_scratch += 1;
        idx
    };
    match expr {
        Expr::Int(n) => {
            code.push(0x42); // i64.const
            push_i64_leb(code, *n);
        }
        Expr::Var(i) => {
            code.push(0x20); // local.get
            push_u32_leb(code, *i as u32);
        }
        Expr::Neg(a) => {
            code.push(0x42);
            push_i64_leb(code, 0);
            emit_expr(a, code, scratch_base, next_scratch);
            code.push(0x7d); // i64.sub
        }
        Expr::Bin(op, a, b) => {
            emit_expr(a, code, scratch_base, next_scratch);
            emit_expr(b, code, scratch_base, next_scratch);
            match op {
                BinOp::Add => code.push(0x7c),
                BinOp::Sub => code.push(0x7d),
                BinOp::Mul => code.push(0x7e),
                BinOp::Div => code.push(0x7f),
                BinOp::Rem => code.push(0x81),
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                    let cmp = match op {
                        BinOp::Eq => 0x51,
                        BinOp::Ne => 0x52,
                        BinOp::Lt => 0x53,
                        BinOp::Gt => 0x55,
                        BinOp::Le => 0x57,
                        BinOp::Ge => 0x59,
                        _ => unreachable!(),
                    };
                    code.push(cmp); // produces i32
                    // Convert i32 boolean to i64 (0 or 1) via select(1, 0, cond)
                    code.push(0x04); // if (result i64)
                    code.push(0x7e);
                    code.push(0x42);
                    push_i64_leb(code, 1);
                    code.push(0x05); // else
                    code.push(0x42);
                    push_i64_leb(code, 0);
                    code.push(0x0b); // end
                }
            }
        }
        Expr::If(c, t, e) => {
            emit_expr(c, code, scratch_base, next_scratch);
            code.push(0x42);
            push_i64_leb(code, 0);
            code.push(0x52); // i64.ne -> i32
            code.push(0x04); // if (result i64)
            code.push(0x7e);
            emit_expr(t, code, scratch_base, next_scratch);
            code.push(0x05); // else
            emit_expr(e, code, scratch_base, next_scratch);
            code.push(0x0b); // end
        }
        Expr::Min(a, b) | Expr::Max(a, b) => {
            let la = alloc_tmp();
            let lb = alloc_tmp();
            emit_expr(a, code, scratch_base, next_scratch);
            code.push(0x21); // local.set la
            push_u32_leb(code, la);
            emit_expr(b, code, scratch_base, next_scratch);
            code.push(0x21); // local.set lb
            push_u32_leb(code, lb);
            code.push(0x20);
            push_u32_leb(code, la);
            code.push(0x20);
            push_u32_leb(code, lb);
            code.push(0x20);
            push_u32_leb(code, la);
            code.push(0x20);
            push_u32_leb(code, lb);
            code.push(if matches!(expr, Expr::Min(_, _)) {
                0x53 // i64.lt_s
            } else {
                0x55 // i64.gt_s
            });
            code.push(0x1b); // select
        }
        Expr::Abs(a) => {
            let lx = alloc_tmp();
            emit_expr(a, code, scratch_base, next_scratch);
            code.push(0x21);
            push_u32_leb(code, lx);
            code.push(0x42);
            push_i64_leb(code, 0);
            code.push(0x20);
            push_u32_leb(code, lx);
            code.push(0x7d); // 0 - x
            code.push(0x20);
            push_u32_leb(code, lx);
            code.push(0x20);
            push_u32_leb(code, lx);
            code.push(0x42);
            push_i64_leb(code, 0);
            code.push(0x53); // x < 0
            code.push(0x1b); // select
        }
    }
}

fn push_section(wasm: &mut Vec<u8>, id: u8, payload: &[u8]) {
    wasm.push(id);
    push_u32_leb(wasm, payload.len() as u32);
    wasm.extend_from_slice(payload);
}

/// Compile a pure integer/conditional expression over `params` into a valid
/// WebAssembly MVP binary module (`.wasm`) exporting `run(i64, ...) -> i64`.
pub fn compile_expr_to_wasm(params: &[String], expression: &str) -> Result<Vec<u8>> {
    const OP: &str = "primitive.compile";
    let toks = lex(expression).map_err(|e| ForgeError::refused(OP, "expression", e))?;
    let mut parser = Parser {
        toks: &toks,
        pos: 0,
        params,
    };
    let ast = parser
        .parse_cmp()
        .map_err(|e| ForgeError::refused(OP, "expression", e))?;
    if parser.pos != toks.len() {
        return Err(ForgeError::refused(
            OP,
            "expression",
            "trailing tokens after expression",
        ));
    }

    let mut body_code = Vec::new();
    let scratch_base = params.len() as u32;
    let mut next_scratch = scratch_base;
    emit_expr(&ast, &mut body_code, scratch_base, &mut next_scratch);
    body_code.push(0x0b); // end function

    let num_scratch = next_scratch - scratch_base;

    let mut wasm = Vec::new();
    wasm.extend_from_slice(b"\0asm\x01\x00\x00\x00");

    // Section 1: Type section — 1 functype `(i64 * params.len()) -> (i64)`
    let mut sec1 = Vec::new();
    push_u32_leb(&mut sec1, 1);
    sec1.push(0x60);
    push_u32_leb(&mut sec1, params.len() as u32);
    for _ in params {
        sec1.push(0x7e); // i64
    }
    push_u32_leb(&mut sec1, 1);
    sec1.push(0x7e); // i64
    push_section(&mut wasm, 1, &sec1);

    // Section 3: Function section — func 0 has type 0
    let mut sec3 = Vec::new();
    push_u32_leb(&mut sec3, 1);
    push_u32_leb(&mut sec3, 0);
    push_section(&mut wasm, 3, &sec3);

    // Section 7: Export section — export "run" -> func 0
    let mut sec7 = Vec::new();
    push_u32_leb(&mut sec7, 1);
    push_u32_leb(&mut sec7, 3);
    sec7.extend_from_slice(b"run");
    sec7.push(0x00); // func export
    push_u32_leb(&mut sec7, 0);
    push_section(&mut wasm, 7, &sec7);

    // Section 10: Code section — 1 body
    let mut func_blob = Vec::new();
    if num_scratch > 0 {
        push_u32_leb(&mut func_blob, 1); // 1 local group
        push_u32_leb(&mut func_blob, num_scratch);
        func_blob.push(0x7e); // i64
    } else {
        push_u32_leb(&mut func_blob, 0);
    }
    func_blob.extend_from_slice(&body_code);

    let mut sec10 = Vec::new();
    push_u32_leb(&mut sec10, 1);
    push_u32_leb(&mut sec10, func_blob.len() as u32);
    sec10.extend_from_slice(&func_blob);
    push_section(&mut wasm, 10, &sec10);

    Ok(wasm)
}

fn cl22_of_json(v: &Value) -> String {
    let bytes = axon_canonical::canonical_bytes(v).unwrap_or_else(|_| v.to_string().into_bytes());
    format!("cl22:{:x}", Sha256::digest(&bytes))
}

/// Compile, sandbox-load, and fuzz-verify a synthesized WASM Forge Primitive.
pub fn synthesize_wasm_primitive(spec: &SynthesisSpec) -> Result<SynthesizedPrimitive> {
    const OP: &str = "primitive.synthesize";
    let toks = lex(&spec.expression).map_err(|e| ForgeError::refused(OP, "expression", e))?;
    let mut parser = Parser {
        toks: &toks,
        pos: 0,
        params: &spec.params,
    };
    let ast = parser
        .parse_cmp()
        .map_err(|e| ForgeError::refused(OP, "expression", e))?;

    let wasm_bytes = compile_expr_to_wasm(&spec.params, &spec.expression)?;
    let artifact_digest = format!("sha256:{:x}", Sha256::digest(&wasm_bytes));

    let in_schema = json!({
        "type": "object",
        "required": ["args"],
        "properties": {"args": {"type": "array", "minItems": spec.params.len(), "maxItems": spec.params.len()}}
    });
    let out_schema = json!({
        "type": "object",
        "required": ["result", "steps_used", "memory_bytes"]
    });
    let semantics = json!({
        "schema": "forge.intel.primitive-semantics/1",
        "params": spec.params,
        "expression": spec.expression,
    });
    let provenance = json!({
        "schema": "forge.intel.primitive-provenance/1",
        "synthesized_by": "forge-intel::primitive::compile",
        "artifact_digest": artifact_digest,
    });
    let resource_model = json!({
        "schema": "axon-forge-intel.resource-model/1",
        "capability": format!("{}@{}", spec.id, spec.revision),
        "input_unit": "i64 args",
        "max_input_units": spec.params.len().max(1),
        "step_unit": "wasm bytecode instructions",
        "worst_case_steps": DEFAULT_WASM_MAX_STEPS,
        "worst_case_bytes": DEFAULT_WASM_MAX_MEMORY_BYTES,
    });

    let manifest = ForgePrimitiveManifest {
        id: spec.id.clone(),
        revision: spec.revision.clone(),
        kind: ForgePrimitiveKind::DeterministicFunction,
        contract: ForgePrimitiveContract {
            input_schema_ref: cl22_of_json(&in_schema),
            output_schema_ref: cl22_of_json(&out_schema),
            semantics_ref: cl22_of_json(&semantics),
            preconditions: Some(vec![format!("args contains {} i64 integers", spec.params.len())]),
            postconditions: Some(vec!["result equals exact expression semantics".into()]),
        },
        implementations: vec![Implementation {
            implementation_id: "compiled_wasm".into(),
            backend: Backend::Wasm,
            artifact_digest: artifact_digest.clone(),
            build_graph_ref: None,
            numeric_profile: "exact_i64_wasm_mvp".into(),
        }],
        reference_implementation_id: "compiled_wasm".into(),
        applicability_guard_ref: format!("{}@{}#supports", spec.id, spec.revision),
        determinism: Determinism::Exact,
        side_effects: SideEffects::None,
        required_capabilities: None,
        resource_model_ref: Some(cl22_of_json(&resource_model)),
        fallback: Fallback::Refuse,
        known_limits: Some(vec!["bounded i64 wrapping arithmetic; division by zero traps cleanly".into()]),
        provenance_ref: cl22_of_json(&provenance),
    };
    manifest.check()?;
    let manifest_ref = manifest.doc_ref()?;

    let plugin = WasmPluginPrimitive::load(
        manifest.clone(),
        &wasm_bytes,
        DEFAULT_WASM_MAX_STEPS,
        DEFAULT_WASM_MAX_MEMORY_BYTES,
    )?;
    let ctx = Context::within(Duration::from_secs(5));
    let cancel = CancelToken::new();
    let mut max_steps_observed = 0u64;

    // 1. Verify all explicit test cases
    for (args, expected) in &spec.test_cases {
        let mut rec = BTreeMap::new();
        rec.insert(
            "args".into(),
            TypedValue::List(args.iter().copied().map(TypedValue::Integer).collect()),
        );
        let res = plugin.execute(&TypedValue::Record(rec), &ctx, &cancel);
        if res.status != ExecutionStatus::Success {
            return Err(ForgeError::refused(
                OP,
                "test_cases",
                format!("compiled wasm failed on {args:?}: {:?}", res.reason),
            ));
        }
        let got = res
            .output
            .as_ref()
            .and_then(|o| o.as_record())
            .and_then(|m| m.get("result"))
            .and_then(|v| v.as_integer());
        if got != Some(*expected) {
            return Err(ForgeError::refused(
                OP,
                "test_cases",
                format!("mismatch on {args:?}: got {got:?}, expected {expected}"),
            ));
        }
        max_steps_observed = max_steps_observed.max(res.steps_used);
    }

    // 2. Verify equivalence against deterministic PropertyFuzzGenerator inputs!
    let mut fuzz_verified = 0usize;
    if spec.fuzz_count > 0 && !spec.params.is_empty() {
        let fg = PropertyFuzzGenerator::new()?;
        let params_json: Vec<Value> = spec
            .params
            .iter()
            .map(|p| json!({"name": p, "param_type": "int", "min": -50, "max": 50}))
            .collect();
        let fg_in = TypedValue::from_json(&json!({
            "seed": spec.fuzz_seed,
            "count": spec.fuzz_count.min(64),
            "parameters": params_json,
        }))?;
        let fg_res = fg.execute(&fg_in, &ctx, &cancel);
        if let Some(TypedValue::Record(out)) = fg_res.output {
            if let Some(TypedValue::List(cases)) = out.get("cases") {
                for case in cases {
                    let Some(cmap) = case.as_record() else {
                        continue;
                    };
                    let mut args = Vec::with_capacity(spec.params.len());
                    for p in &spec.params {
                        if let Some(v) = cmap.get(p).and_then(|x| x.as_integer()) {
                            args.push(v);
                        }
                    }
                    if args.len() != spec.params.len() {
                        continue;
                    }
                    let Some(expected) = eval_ref(&ast, &args) else {
                        continue; // skip division-by-zero traps
                    };
                    let mut rec = BTreeMap::new();
                    rec.insert(
                        "args".into(),
                        TypedValue::List(args.iter().copied().map(TypedValue::Integer).collect()),
                    );
                    let res = plugin.execute(&TypedValue::Record(rec), &ctx, &cancel);
                    let got = res
                        .output
                        .as_ref()
                        .and_then(|o| o.as_record())
                        .and_then(|m| m.get("result"))
                        .and_then(|v| v.as_integer());
                    if res.status != ExecutionStatus::Success || got != Some(expected) {
                        return Err(ForgeError::refused(
                            OP,
                            "fuzz_verification",
                            format!("fuzz mismatch on {args:?}: got {got:?}, expected {expected}"),
                        ));
                    }
                    max_steps_observed = max_steps_observed.max(res.steps_used);
                    fuzz_verified += 1;
                }
            }
        }
    }

    Ok(SynthesizedPrimitive {
        manifest,
        wasm_bytes,
        artifact_digest,
        manifest_ref,
        tests_verified: spec.test_cases.len(),
        fuzz_cases_verified: fuzz_verified,
        max_steps_observed,
    })
}
