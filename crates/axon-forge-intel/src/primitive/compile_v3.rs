//! Forge Primitives v3 — Imperative Structured Subset -> WASM Compiler,
//! Zero-Spec Automatic Trace-to-Primitive Miner, and Universal Domain Equivalence Prover.
//!
//! Extends v2's scalar expression compiler to a real deterministic imperative
//! subset supporting:
//! - Mutable typed `i64` locals (`let acc = 0; acc = acc + 1;`)
//! - Structured control flow (`if cond { ... } else { ... }`, `while cond { ... }`)
//! - Bounded linear-memory array reads & writes (`mem[i]`, `mem[i] = val;`)
//! - Arithmetic, comparisons, boolean combinators (`&&`, `||`), and `min/max/abs/clamp`
//!
//! Emits real, pure, import-free WebAssembly MVP binary modules (`\0asm\x01\x00\x00\x00`)
//! executed inside [`WasmPluginPrimitive`] with exact fuel and memory bounds.
//! Strictly zero-authority (`I031`, `is_admission: false`).

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::contracts::{
    Backend, Contract, Determinism, ExecutionStatus, Fallback, ForgePrimitiveContract,
    ForgePrimitiveKind, ForgePrimitiveManifest, Implementation, SideEffects,
};
use crate::error::{ForgeError, Result};
use crate::primitive::compile::{synthesize_wasm_primitive, SynthesisSpec, SynthesizedPrimitive};
use crate::primitive::wasm::{
    WasmModule, WasmPluginPrimitive, DEFAULT_WASM_MAX_MEMORY_BYTES, DEFAULT_WASM_MAX_STEPS,
};
use crate::primitive::witness::ProofWitness;
use crate::primitive::{Context, ForgePrimitive, TypedValue};
use crate::proc::CancelToken;

const OP_COMPILE: &str = "primitive.compile_v3";
const OP_PROVE: &str = "primitive.prove_domain";
const OP_MINE: &str = "primitive.mine_traces";

/// Test case for an imperative WASM Forge Primitive (scalar or array+args).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImperativeTestCase {
    pub args: Vec<i64>,
    pub array: Option<Vec<i64>>,
    pub expected: i64,
}

/// Specification for compiling a structured imperative program into a WASM Forge Primitive.
#[derive(Debug, Clone)]
pub struct ImperativeSynthesisSpec {
    pub id: String,
    pub revision: String,
    /// Parameter names. When the program accesses `mem[...]`, param 0 is the
    /// array length (`len`) and remaining params are extra scalar args.
    pub params: Vec<String>,
    /// Structured imperative source (`let`, `=`, `mem[i]`, `if/else`, `while`, `return`).
    pub program: String,
    pub test_cases: Vec<ImperativeTestCase>,
    /// Optional bounded box `[(lo, hi), ...]` for an exhaustive universal domain proof.
    pub proof_domain: Option<Vec<(i64, i64)>>,
    pub max_steps: Option<u64>,
}

/// Result of synthesizing & verifying an imperative v3 WASM Forge Primitive.
#[derive(Debug, Clone)]
pub struct ImperativeSynthesizedPrimitive {
    pub bundle: SynthesizedPrimitive,
    pub uses_memory: bool,
    pub universal_proof: Option<ProofWitness>,
}

impl ImperativeSynthesizedPrimitive {
    pub fn to_value(&self) -> Value {
        json!({
            "schema": "forge.intel.synthesized-primitive/3",
            "capability": self.bundle.manifest.capability_revision().to_string(),
            "artifact_digest": self.bundle.artifact_digest,
            "manifest_ref": self.bundle.manifest_ref,
            "wasm_size_bytes": self.bundle.wasm_bytes.len(),
            "uses_memory": self.uses_memory,
            "tests_verified": self.bundle.tests_verified,
            "max_steps_observed": self.bundle.max_steps_observed,
            "universal_proof": self.universal_proof.as_ref().map(ProofWitness::to_value),
            "is_admission": false,
        })
    }
}

// ── Lexer & AST ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    Int(i64),
    Ident(String),
    Let,
    If,
    Else,
    While,
    Return,
    Mem,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Assign,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    AndAnd,
    OrOr,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semi,
}

fn lex(src: &str) -> Result<Vec<Tok>> {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c == '/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && (bytes[i] as char).is_ascii_digit() {
                i += 1;
            }
            let n: i64 = src[start..i]
                .parse()
                .map_err(|_| ForgeError::refused(OP_COMPILE, "program", "integer literal overflow"))?;
            out.push(Tok::Int(n));
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < bytes.len()
                && ((bytes[i] as char).is_ascii_alphanumeric() || bytes[i] == b'_')
            {
                i += 1;
            }
            let word = &src[start..i];
            out.push(match word {
                "let" => Tok::Let,
                "if" => Tok::If,
                "else" => Tok::Else,
                "while" => Tok::While,
                "return" => Tok::Return,
                "mem" => Tok::Mem,
                _ => Tok::Ident(word.to_string()),
            });
            continue;
        }
        let next = bytes.get(i + 1).copied();
        match (c, next) {
            ('=', Some(b'=')) => {
                out.push(Tok::Eq);
                i += 2;
            }
            ('!', Some(b'=')) => {
                out.push(Tok::Ne);
                i += 2;
            }
            ('<', Some(b'=')) => {
                out.push(Tok::Le);
                i += 2;
            }
            ('>', Some(b'=')) => {
                out.push(Tok::Ge);
                i += 2;
            }
            ('&', Some(b'&')) => {
                out.push(Tok::AndAnd);
                i += 2;
            }
            ('|', Some(b'|')) => {
                out.push(Tok::OrOr);
                i += 2;
            }
            ('+', _) => {
                out.push(Tok::Plus);
                i += 1;
            }
            ('-', _) => {
                out.push(Tok::Minus);
                i += 1;
            }
            ('*', _) => {
                out.push(Tok::Star);
                i += 1;
            }
            ('/', _) => {
                out.push(Tok::Slash);
                i += 1;
            }
            ('%', _) => {
                out.push(Tok::Percent);
                i += 1;
            }
            ('=', _) => {
                out.push(Tok::Assign);
                i += 1;
            }
            ('<', _) => {
                out.push(Tok::Lt);
                i += 1;
            }
            ('>', _) => {
                out.push(Tok::Gt);
                i += 1;
            }
            ('(', _) => {
                out.push(Tok::LParen);
                i += 1;
            }
            (')', _) => {
                out.push(Tok::RParen);
                i += 1;
            }
            ('{', _) => {
                out.push(Tok::LBrace);
                i += 1;
            }
            ('}', _) => {
                out.push(Tok::RBrace);
                i += 1;
            }
            ('[', _) => {
                out.push(Tok::LBracket);
                i += 1;
            }
            (']', _) => {
                out.push(Tok::RBracket);
                i += 1;
            }
            (',', _) => {
                out.push(Tok::Comma);
                i += 1;
            }
            (';', _) => {
                out.push(Tok::Semi);
                i += 1;
            }
            _ => {
                return Err(ForgeError::refused(
                    OP_COMPILE,
                    "program",
                    format!("unexpected character `{c}`"),
                ));
            }
        }
    }
    Ok(out)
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
    And,
    Or,
}

#[derive(Debug, Clone)]
enum Expr {
    Int(i64),
    Var(u32),
    MemLoad(Box<Expr>),
    Neg(Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Min(Box<Expr>, Box<Expr>),
    Max(Box<Expr>, Box<Expr>),
    Abs(Box<Expr>),
}

#[derive(Debug, Clone)]
enum Stmt {
    Assign(u32, Expr),
    MemStore(Expr, Expr),
    If {
        cond: Expr,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    While {
        cond: Expr,
        body: Vec<Stmt>,
    },
    Return(Expr),
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    locals: BTreeMap<String, u32>,
    next_local: u32,
    uses_memory: bool,
}

impl Parser {
    fn new(toks: Vec<Tok>, params: &[String]) -> Result<Self> {
        let mut locals = BTreeMap::new();
        for (idx, p) in params.iter().enumerate() {
            if locals.insert(p.clone(), idx as u32).is_some() {
                return Err(ForgeError::refused(
                    OP_COMPILE,
                    "params",
                    format!("duplicate parameter `{p}`"),
                ));
            }
        }
        Ok(Self {
            toks,
            pos: 0,
            locals,
            next_local: params.len() as u32,
            uses_memory: false,
        })
    }

    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Result<Tok> {
        self.toks
            .get(self.pos)
            .cloned()
            .map(|t| {
                self.pos += 1;
                t
            })
            .ok_or_else(|| ForgeError::refused(OP_COMPILE, "program", "unexpected end of program"))
    }

    fn expect(&mut self, want: Tok) -> Result<()> {
        let got = self.next()?;
        if got != want {
            return Err(ForgeError::refused(
                OP_COMPILE,
                "program",
                format!("expected {want:?}, found {got:?}"),
            ));
        }
        Ok(())
    }

    fn parse_block_stmts(&mut self) -> Result<Vec<Stmt>> {
        self.expect(Tok::LBrace)?;
        let mut stmts = Vec::new();
        while self.peek().is_some() && self.peek() != Some(&Tok::RBrace) {
            stmts.push(self.parse_stmt()?);
        }
        self.expect(Tok::RBrace)?;
        Ok(stmts)
    }

    fn parse_program(&mut self) -> Result<Vec<Stmt>> {
        let mut stmts = Vec::new();
        while self.peek().is_some() {
            stmts.push(self.parse_stmt()?);
        }
        if stmts.is_empty() {
            return Err(ForgeError::refused(OP_COMPILE, "program", "empty program"));
        }
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt> {
        match self.peek() {
            Some(Tok::Let) => {
                self.next()?;
                let Tok::Ident(name) = self.next()? else {
                    return Err(ForgeError::refused(OP_COMPILE, "program", "expected local name"));
                };
                self.expect(Tok::Assign)?;
                let expr = self.parse_expr()?;
                self.expect(Tok::Semi)?;
                let idx = if let Some(&existing) = self.locals.get(&name) {
                    existing
                } else {
                    let id = self.next_local;
                    self.next_local += 1;
                    self.locals.insert(name, id);
                    id
                };
                Ok(Stmt::Assign(idx, expr))
            }
            Some(Tok::If) => {
                self.next()?;
                let cond = self.parse_expr()?;
                let then_body = self.parse_block_stmts()?;
                let else_body = if self.peek() == Some(&Tok::Else) {
                    self.next()?;
                    if self.peek() == Some(&Tok::If) {
                        vec![self.parse_stmt()?]
                    } else {
                        self.parse_block_stmts()?
                    }
                } else {
                    Vec::new()
                };
                Ok(Stmt::If {
                    cond,
                    then_body,
                    else_body,
                })
            }
            Some(Tok::While) => {
                self.next()?;
                let cond = self.parse_expr()?;
                let body = self.parse_block_stmts()?;
                Ok(Stmt::While { cond, body })
            }
            Some(Tok::Return) => {
                self.next()?;
                let expr = self.parse_expr()?;
                self.expect(Tok::Semi)?;
                Ok(Stmt::Return(expr))
            }
            Some(Tok::Mem) => {
                self.next()?;
                self.uses_memory = true;
                self.expect(Tok::LBracket)?;
                let idx_expr = self.parse_expr()?;
                self.expect(Tok::RBracket)?;
                self.expect(Tok::Assign)?;
                let val_expr = self.parse_expr()?;
                self.expect(Tok::Semi)?;
                Ok(Stmt::MemStore(idx_expr, val_expr))
            }
            Some(Tok::Ident(_)) => {
                let Tok::Ident(name) = self.next()? else {
                    unreachable!()
                };
                let &idx = self.locals.get(&name).ok_or_else(|| {
                    ForgeError::refused(
                        OP_COMPILE,
                        "program",
                        format!("assignment to undeclared local `{name}`"),
                    )
                })?;
                self.expect(Tok::Assign)?;
                let expr = self.parse_expr()?;
                self.expect(Tok::Semi)?;
                Ok(Stmt::Assign(idx, expr))
            }
            other => Err(ForgeError::refused(
                OP_COMPILE,
                "program",
                format!("unexpected token {other:?} at statement start"),
            )),
        }
    }

    fn parse_expr(&mut self) -> Result<Expr> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_and()?;
        while self.peek() == Some(&Tok::OrOr) {
            self.next()?;
            let rhs = self.parse_and()?;
            lhs = Expr::Bin(BinOp::Or, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_cmp()?;
        while self.peek() == Some(&Tok::AndAnd) {
            self.next()?;
            let rhs = self.parse_cmp()?;
            lhs = Expr::Bin(BinOp::And, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Eq) => BinOp::Eq,
                Some(Tok::Ne) => BinOp::Ne,
                Some(Tok::Lt) => BinOp::Lt,
                Some(Tok::Le) => BinOp::Le,
                Some(Tok::Gt) => BinOp::Gt,
                Some(Tok::Ge) => BinOp::Ge,
                _ => break,
            };
            self.next()?;
            let rhs = self.parse_add()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Plus) => BinOp::Add,
                Some(Tok::Minus) => BinOp::Sub,
                _ => break,
            };
            self.next()?;
            let rhs = self.parse_mul()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Star) => BinOp::Mul,
                Some(Tok::Slash) => BinOp::Div,
                Some(Tok::Percent) => BinOp::Rem,
                _ => break,
            };
            self.next()?;
            let rhs = self.parse_unary()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr> {
        if self.peek() == Some(&Tok::Minus) {
            self.next()?;
            return Ok(Expr::Neg(Box::new(self.parse_unary()?)));
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<Expr> {
        match self.next()? {
            Tok::Int(n) => Ok(Expr::Int(n)),
            Tok::LParen => {
                let e = self.parse_expr()?;
                self.expect(Tok::RParen)?;
                Ok(e)
            }
            Tok::Mem => {
                self.uses_memory = true;
                self.expect(Tok::LBracket)?;
                let idx = self.parse_expr()?;
                self.expect(Tok::RBracket)?;
                Ok(Expr::MemLoad(Box::new(idx)))
            }
            Tok::Ident(name) => {
                if self.peek() == Some(&Tok::LParen) {
                    self.next()?;
                    let mut args = Vec::new();
                    if self.peek() != Some(&Tok::RParen) {
                        loop {
                            args.push(self.parse_expr()?);
                            if self.peek() == Some(&Tok::Comma) {
                                self.next()?;
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(Tok::RParen)?;
                    match (name.as_str(), args.len()) {
                        ("min", 2) => {
                            let b = args.pop().unwrap();
                            let a = args.pop().unwrap();
                            Ok(Expr::Min(Box::new(a), Box::new(b)))
                        }
                        ("max", 2) => {
                            let b = args.pop().unwrap();
                            let a = args.pop().unwrap();
                            Ok(Expr::Max(Box::new(a), Box::new(b)))
                        }
                        ("abs", 1) => Ok(Expr::Abs(Box::new(args.pop().unwrap()))),
                        ("clamp", 3) => {
                            let hi = args.pop().unwrap();
                            let lo = args.pop().unwrap();
                            let x = args.pop().unwrap();
                            Ok(Expr::Min(Box::new(Expr::Max(Box::new(x), Box::new(lo))), Box::new(hi)))
                        }
                        _ => Err(ForgeError::refused(
                            OP_COMPILE,
                            "program",
                            format!("unsupported builtin call `{name}` with {} args", args.len()),
                        )),
                    }
                } else {
                    let &idx = self.locals.get(&name).ok_or_else(|| {
                        ForgeError::refused(
                            OP_COMPILE,
                            "program",
                            format!("unknown variable `{name}`"),
                        )
                    })?;
                    Ok(Expr::Var(idx))
                }
            }
            other => Err(ForgeError::refused(
                OP_COMPILE,
                "program",
                format!("unexpected token {other:?} in expression"),
            )),
        }
    }
}

// ── Reference Evaluator (for equivalence checks & domain proofs) ────────────

fn eval_expr_ref(expr: &Expr, locals: &[i64], mem: &[i64]) -> Result<i64> {
    match expr {
        Expr::Int(n) => Ok(*n),
        Expr::Var(idx) => Ok(locals[*idx as usize]),
        Expr::MemLoad(idx_e) => {
            let i = eval_expr_ref(idx_e, locals, mem)?;
            if i < 0 || (i as usize) >= mem.len() {
                return Err(ForgeError::refused(OP_COMPILE, "mem", "array index out of bounds"));
            }
            Ok(mem[i as usize])
        }
        Expr::Neg(a) => Ok(eval_expr_ref(a, locals, mem)?.wrapping_neg()),
        Expr::Min(a, b) => Ok(eval_expr_ref(a, locals, mem)?.min(eval_expr_ref(b, locals, mem)?)),
        Expr::Max(a, b) => Ok(eval_expr_ref(a, locals, mem)?.max(eval_expr_ref(b, locals, mem)?)),
        Expr::Abs(a) => Ok(eval_expr_ref(a, locals, mem)?.wrapping_abs()),
        Expr::Bin(op, a, b) => {
            let av = eval_expr_ref(a, locals, mem)?;
            let bv = eval_expr_ref(b, locals, mem)?;
            Ok(match op {
                BinOp::Add => av.wrapping_add(bv),
                BinOp::Sub => av.wrapping_sub(bv),
                BinOp::Mul => av.wrapping_mul(bv),
                BinOp::Div => {
                    if bv == 0 {
                        return Err(ForgeError::refused(OP_COMPILE, "div", "division by zero"));
                    }
                    av.wrapping_div(bv)
                }
                BinOp::Rem => {
                    if bv == 0 {
                        return Err(ForgeError::refused(OP_COMPILE, "rem", "remainder by zero"));
                    }
                    av.wrapping_rem(bv)
                }
                BinOp::Eq => i64::from(av == bv),
                BinOp::Ne => i64::from(av != bv),
                BinOp::Lt => i64::from(av < bv),
                BinOp::Le => i64::from(av <= bv),
                BinOp::Gt => i64::from(av > bv),
                BinOp::Ge => i64::from(av >= bv),
                BinOp::And => i64::from(av != 0 && bv != 0),
                BinOp::Or => i64::from(av != 0 || bv != 0),
            })
        }
    }
}

fn eval_stmts_ref(
    stmts: &[Stmt],
    locals: &mut [i64],
    mem: &mut [i64],
    budget: &mut u64,
) -> Result<Option<i64>> {
    for s in stmts {
        if *budget == 0 {
            return Err(ForgeError::refused(OP_COMPILE, "budget", "reference evaluator step limit"));
        }
        *budget -= 1;
        match s {
            Stmt::Assign(idx, e) => {
                locals[*idx as usize] = eval_expr_ref(e, locals, mem)?;
            }
            Stmt::MemStore(idx_e, val_e) => {
                let i = eval_expr_ref(idx_e, locals, mem)?;
                let v = eval_expr_ref(val_e, locals, mem)?;
                if i < 0 || (i as usize) >= mem.len() {
                    return Err(ForgeError::refused(OP_COMPILE, "mem", "array write out of bounds"));
                }
                mem[i as usize] = v;
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let c = eval_expr_ref(cond, locals, mem)?;
                let branch = if c != 0 { then_body } else { else_body };
                if let Some(r) = eval_stmts_ref(branch, locals, mem, budget)? {
                    return Ok(Some(r));
                }
            }
            Stmt::While { cond, body } => {
                while eval_expr_ref(cond, locals, mem)? != 0 {
                    if *budget == 0 {
                        return Err(ForgeError::refused(
                            OP_COMPILE,
                            "budget",
                            "reference evaluator loop limit",
                        ));
                    }
                    *budget -= 1;
                    if let Some(r) = eval_stmts_ref(body, locals, mem, budget)? {
                        return Ok(Some(r));
                    }
                }
            }
            Stmt::Return(e) => return Ok(Some(eval_expr_ref(e, locals, mem)?)),
        }
    }
    Ok(None)
}

// ── WebAssembly MVP Binary Emitter ──────────────────────────────────────────

fn push_u32_leb(out: &mut Vec<u8>, mut val: u32) {
    loop {
        let mut byte = (val & 0x7f) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn push_i64_leb(out: &mut Vec<u8>, mut val: i64) {
    loop {
        let byte = (val & 0x7f) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        } else {
            out.push(byte | 0x80);
        }
    }
}

fn push_section(wasm: &mut Vec<u8>, id: u8, payload: &[u8]) {
    wasm.push(id);
    push_u32_leb(wasm, payload.len() as u32);
    wasm.extend_from_slice(payload);
}

struct Emitter {
    code: Vec<u8>,
    scratch_a: u32,
    scratch_b: u32,
}

impl Emitter {
    fn emit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Int(n) => {
                self.code.push(0x42); // i64.const
                push_i64_leb(&mut self.code, *n);
            }
            Expr::Var(idx) => {
                self.code.push(0x20); // local.get
                push_u32_leb(&mut self.code, *idx);
            }
            Expr::MemLoad(idx_e) => {
                // byte_offset = i32.wrap_i64(idx * 8)
                self.emit_expr(idx_e);
                self.code.push(0x42);
                push_i64_leb(&mut self.code, 8);
                self.code.push(0x7e); // i64.mul
                self.code.push(0xa7); // i32.wrap_i64
                self.code.push(0x29); // i64.load
                push_u32_leb(&mut self.code, 3); // align = 8 bytes
                push_u32_leb(&mut self.code, 0); // offset = 0
            }
            Expr::Neg(a) => {
                self.code.push(0x42);
                push_i64_leb(&mut self.code, 0);
                self.emit_expr(a);
                self.code.push(0x7d); // i64.sub
            }
            Expr::Min(a, b) => {
                self.emit_expr(a);
                self.code.push(0x21);
                push_u32_leb(&mut self.code, self.scratch_a);
                self.emit_expr(b);
                self.code.push(0x21);
                push_u32_leb(&mut self.code, self.scratch_b);
                self.code.push(0x20);
                push_u32_leb(&mut self.code, self.scratch_a);
                self.code.push(0x20);
                push_u32_leb(&mut self.code, self.scratch_b);
                self.code.push(0x53); // i64.lt_s
                self.code.push(0x04); // if i64
                self.code.push(0x7e);
                self.code.push(0x20);
                push_u32_leb(&mut self.code, self.scratch_a);
                self.code.push(0x05); // else
                self.code.push(0x20);
                push_u32_leb(&mut self.code, self.scratch_b);
                self.code.push(0x0b); // end
            }
            Expr::Max(a, b) => {
                self.emit_expr(a);
                self.code.push(0x21);
                push_u32_leb(&mut self.code, self.scratch_a);
                self.emit_expr(b);
                self.code.push(0x21);
                push_u32_leb(&mut self.code, self.scratch_b);
                self.code.push(0x20);
                push_u32_leb(&mut self.code, self.scratch_a);
                self.code.push(0x20);
                push_u32_leb(&mut self.code, self.scratch_b);
                self.code.push(0x55); // i64.gt_s
                self.code.push(0x04); // if i64
                self.code.push(0x7e);
                self.code.push(0x20);
                push_u32_leb(&mut self.code, self.scratch_a);
                self.code.push(0x05); // else
                self.code.push(0x20);
                push_u32_leb(&mut self.code, self.scratch_b);
                self.code.push(0x0b); // end
            }
            Expr::Abs(a) => {
                self.emit_expr(a);
                self.code.push(0x21);
                push_u32_leb(&mut self.code, self.scratch_a);
                self.code.push(0x20);
                push_u32_leb(&mut self.code, self.scratch_a);
                self.code.push(0x42);
                push_i64_leb(&mut self.code, 0);
                self.code.push(0x53); // i64.lt_s
                self.code.push(0x04); // if i64
                self.code.push(0x7e);
                self.code.push(0x42);
                push_i64_leb(&mut self.code, 0);
                self.code.push(0x20);
                push_u32_leb(&mut self.code, self.scratch_a);
                self.code.push(0x7d); // i64.sub
                self.code.push(0x05); // else
                self.code.push(0x20);
                push_u32_leb(&mut self.code, self.scratch_a);
                self.code.push(0x0b); // end
            }
            Expr::Bin(op, a, b) => {
                self.emit_expr(a);
                self.emit_expr(b);
                match op {
                    BinOp::Add => self.code.push(0x7c),
                    BinOp::Sub => self.code.push(0x7d),
                    BinOp::Mul => self.code.push(0x7e),
                    BinOp::Div => self.code.push(0x7f),
                    BinOp::Rem => self.code.push(0x81),
                    BinOp::Eq => {
                        self.code.push(0x51); // i64.eq -> i32
                        self.code.push(0xad); // i64.extend_i32_u -> 0 or 1
                    }
                    BinOp::Ne => {
                        self.code.push(0x52);
                        self.code.push(0xad);
                    }
                    BinOp::Lt => {
                        self.code.push(0x53);
                        self.code.push(0xad);
                    }
                    BinOp::Le => {
                        self.code.push(0x57);
                        self.code.push(0xad);
                    }
                    BinOp::Gt => {
                        self.code.push(0x55);
                        self.code.push(0xad);
                    }
                    BinOp::Ge => {
                        self.code.push(0x59);
                        self.code.push(0xad);
                    }
                    BinOp::And => {
                        // (a != 0) & (b != 0) -> i64 (0 or 1)
                        self.code.push(0x21);
                        push_u32_leb(&mut self.code, self.scratch_b);
                        self.code.push(0x42);
                        push_i64_leb(&mut self.code, 0);
                        self.code.push(0x52); // a != 0 (i32)
                        self.code.push(0x20);
                        push_u32_leb(&mut self.code, self.scratch_b);
                        self.code.push(0x42);
                        push_i64_leb(&mut self.code, 0);
                        self.code.push(0x52); // b != 0 (i32)
                        self.code.push(0x71); // i32.and
                        self.code.push(0xad); // i64.extend_i32_u
                    }
                    BinOp::Or => {
                        self.code.push(0x21);
                        push_u32_leb(&mut self.code, self.scratch_b);
                        self.code.push(0x42);
                        push_i64_leb(&mut self.code, 0);
                        self.code.push(0x52); // a != 0 (i32)
                        self.code.push(0x20);
                        push_u32_leb(&mut self.code, self.scratch_b);
                        self.code.push(0x42);
                        push_i64_leb(&mut self.code, 0);
                        self.code.push(0x52); // b != 0 (i32)
                        self.code.push(0x72); // i32.or
                        self.code.push(0xad); // i64.extend_i32_u
                    }
                }
            }
        }
    }

    fn emit_cond_i32(&mut self, cond: &Expr) {
        self.emit_expr(cond);
        self.code.push(0x42);
        push_i64_leb(&mut self.code, 0);
        self.code.push(0x52); // i64.ne -> i32 (1 if non-zero)
    }

    fn emit_stmts(&mut self, stmts: &[Stmt]) {
        for s in stmts {
            match s {
                Stmt::Assign(idx, e) => {
                    self.emit_expr(e);
                    self.code.push(0x21); // local.set
                    push_u32_leb(&mut self.code, *idx);
                }
                Stmt::MemStore(idx_e, val_e) => {
                    self.emit_expr(idx_e);
                    self.code.push(0x42);
                    push_i64_leb(&mut self.code, 8);
                    self.code.push(0x7e); // i64.mul
                    self.code.push(0xa7); // i32.wrap_i64
                    self.emit_expr(val_e);
                    self.code.push(0x37); // i64.store
                    push_u32_leb(&mut self.code, 3);
                    push_u32_leb(&mut self.code, 0);
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    self.emit_cond_i32(cond);
                    self.code.push(0x04); // if void
                    self.code.push(0x40);
                    self.emit_stmts(then_body);
                    if !else_body.is_empty() {
                        self.code.push(0x05); // else
                        self.emit_stmts(else_body);
                    }
                    self.code.push(0x0b); // end
                }
                Stmt::While { cond, body } => {
                    // block $exit { loop $head { if (!cond) br $exit; body; br $head; } }
                    self.code.push(0x02); // block void
                    self.code.push(0x40);
                    self.code.push(0x03); // loop void
                    self.code.push(0x40);
                    self.emit_expr(cond);
                    self.code.push(0x50); // i64.eqz -> i32 (1 when cond == 0)
                    self.code.push(0x0d); // br_if 1 (break to outer block)
                    push_u32_leb(&mut self.code, 1);
                    self.emit_stmts(body);
                    self.code.push(0x0c); // br 0 (continue loop)
                    push_u32_leb(&mut self.code, 0);
                    self.code.push(0x0b); // end loop
                    self.code.push(0x0b); // end block
                }
                Stmt::Return(e) => {
                    self.emit_expr(e);
                    self.code.push(0x0f); // return
                }
            }
        }
    }
}

/// Compile a structured imperative program into a valid WebAssembly MVP module.
/// Returns `(wasm_bytes, uses_memory)`.
pub fn compile_program_to_wasm(params: &[String], program: &str) -> Result<(Vec<u8>, bool)> {
    let toks = lex(program)?;
    let mut parser = Parser::new(toks, params)?;
    let stmts = parser.parse_program()?;
    let user_locals_count = parser.next_local - (params.len() as u32);
    let scratch_a = parser.next_local;
    let scratch_b = parser.next_local + 1;
    let extra_i64_locals = user_locals_count + 2;

    let mut em = Emitter {
        code: Vec::new(),
        scratch_a,
        scratch_b,
    };
    em.emit_stmts(&stmts);
    // Fallback return 0 if control reaches end without explicit return
    em.code.push(0x42);
    push_i64_leb(&mut em.code, 0);
    em.code.push(0x0b); // end function

    let mut wasm = Vec::new();
    wasm.extend_from_slice(b"\0asm\x01\x00\x00\x00");

    // Section 1: Type (fn(i64 * params.len()) -> i64)
    let mut sec_type = Vec::new();
    push_u32_leb(&mut sec_type, 1);
    sec_type.push(0x60);
    push_u32_leb(&mut sec_type, params.len() as u32);
    for _ in params {
        sec_type.push(0x7e); // i64
    }
    push_u32_leb(&mut sec_type, 1);
    sec_type.push(0x7e);
    push_section(&mut wasm, 1, &sec_type);

    // Section 3: Function (func 0 -> type 0)
    let mut sec_func = Vec::new();
    push_u32_leb(&mut sec_func, 1);
    push_u32_leb(&mut sec_func, 0);
    push_section(&mut wasm, 3, &sec_func);

    // Section 5: Memory (1 page = 64 KiB when `mem[...]` is used)
    if parser.uses_memory {
        let mut sec_mem = Vec::new();
        push_u32_leb(&mut sec_mem, 1);
        sec_mem.push(0x00); // min only
        push_u32_leb(&mut sec_mem, 1); // 1 page (64 KiB)
        push_section(&mut wasm, 5, &sec_mem);
    }

    // Section 7: Export ("run" -> func 0)
    let mut sec_exp = Vec::new();
    push_u32_leb(&mut sec_exp, 1);
    push_u32_leb(&mut sec_exp, 3);
    sec_exp.extend_from_slice(b"run");
    sec_exp.push(0x00); // func export
    push_u32_leb(&mut sec_exp, 0);
    push_section(&mut wasm, 7, &sec_exp);

    // Section 10: Code
    let mut func_body = Vec::new();
    push_u32_leb(&mut func_body, 1); // 1 local decl group
    push_u32_leb(&mut func_body, extra_i64_locals);
    func_body.push(0x7e); // i64
    func_body.extend_from_slice(&em.code);

    let mut sec_code = Vec::new();
    push_u32_leb(&mut sec_code, 1);
    push_u32_leb(&mut sec_code, func_body.len() as u32);
    sec_code.extend_from_slice(&func_body);
    push_section(&mut wasm, 10, &sec_code);

    Ok((wasm, parser.uses_memory))
}

// ── Pillar 4: Universal Domain Equivalence Prover ───────────────────────────

/// Exhaustively prove `wasm(x) == reference(x)` across EVERY point in `domain_box`.
///
/// Caps domain cardinality at `100_000` points so verification stays deterministic
/// and sub-second. Returns a checkable `universal_domain_equivalence_certificate`
/// [`ProofWitness`], or `Err` naming the exact counterexample on any mismatch.
pub fn prove_domain_equivalence<F>(
    capability: &str,
    wasm_bytes: &[u8],
    domain_box: &[(i64, i64)],
    reference_digest: &str,
    mut reference: F,
) -> Result<ProofWitness>
where
    F: FnMut(&[i64]) -> Result<i64>,
{
    if domain_box.is_empty() {
        return Err(ForgeError::refused(OP_PROVE, "domain_box", "must be non-empty"));
    }
    let module = WasmModule::parse(wasm_bytes)
        .map_err(|e| ForgeError::refused(OP_PROVE, "wasm_bytes", e))?;
    let arity = module
        .i64_export_arity("run")
        .ok_or_else(|| ForgeError::refused(OP_PROVE, "export", "missing `run` export"))?;
    if arity != domain_box.len() {
        return Err(ForgeError::refused(
            OP_PROVE,
            "domain_box",
            format!("domain dim {} != wasm arity {arity}", domain_box.len()),
        ));
    }

    let mut total: u128 = 1;
    for &(lo, hi) in domain_box {
        if lo > hi {
            return Err(ForgeError::refused(OP_PROVE, "domain_box", "lo > hi"));
        }
        total = total.saturating_mul((i128::from(hi) - i128::from(lo) + 1) as u128);
        if total > 100_000 {
            return Err(ForgeError::refused(
                OP_PROVE,
                "domain_box",
                "exhaustive domain exceeds 100,000 points",
            ));
        }
    }

    let cancel = CancelToken::new();
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut point: Vec<i64> = domain_box.iter().map(|&(lo, _)| lo).collect();
    let mut points_proved: u64 = 0;

    loop {
        let expected = reference(&point)?;
        let (actual, _, _) = module
            .exec_i64(
                "run",
                &point,
                DEFAULT_WASM_MAX_STEPS,
                DEFAULT_WASM_MAX_MEMORY_BYTES,
                deadline,
                &cancel,
            )
            .map_err(|t| ForgeError::refused(OP_PROVE, "wasm", format!("trap {t:?} on {point:?}")))?;
        if actual != expected {
            return Err(ForgeError::refused(
                OP_PROVE,
                "counterexample",
                format!(
                    "equivalence disproved at {point:?}: wasm={actual} != reference={expected}"
                ),
            ));
        }
        points_proved += 1;

        // Lexicographic odometer increment across `domain_box`.
        let mut dim = domain_box.len();
        let mut advanced = false;
        while dim > 0 {
            dim -= 1;
            if point[dim] < domain_box[dim].1 {
                point[dim] += 1;
                for d in (dim + 1)..domain_box.len() {
                    point[d] = domain_box[d].0;
                }
                advanced = true;
                break;
            }
        }
        if !advanced {
            break;
        }
    }

    let art_digest = format!("sha256:{:x}", Sha256::digest(wasm_bytes));
    let box_json: Vec<Value> = domain_box.iter().map(|&(lo, hi)| json!([lo, hi])).collect();
    Ok(ProofWitness::build(
        capability,
        "universal_domain_equivalence_certificate",
        json!({
            "artifact_digest": art_digest,
            "reference_digest": reference_digest,
            "domain_box": box_json,
            "points_proved": points_proved,
            "disagreements": 0,
            "exhaustive": true,
        }),
    ))
}

/// Compile, verify, and (when `proof_domain` is given) universally prove a v3
/// imperative WASM Forge Primitive.
pub fn synthesize_imperative_wasm_primitive(
    spec: &ImperativeSynthesisSpec,
) -> Result<ImperativeSynthesizedPrimitive> {
    if spec.params.is_empty() {
        return Err(ForgeError::refused(OP_COMPILE, "params", "at least one parameter required"));
    }
    let (wasm_bytes, uses_memory) = compile_program_to_wasm(&spec.params, &spec.program)?;
    let artifact_digest = format!("sha256:{:x}", Sha256::digest(&wasm_bytes));

    let cl22_of = |v: &Value| -> Result<String> {
        let bytes = axon_canonical::canonical_bytes(v)?;
        Ok(format!("cl22:{:x}", Sha256::digest(&bytes)))
    };
    let in_schema = if uses_memory {
        json!({"type": "object", "required": ["array"]})
    } else {
        json!({"type": "object", "required": ["args"], "arity": spec.params.len()})
    };
    let out_schema = json!({"type": "object", "required": ["result", "steps_used", "memory_bytes"]});
    let semantics = json!({
        "schema": "forge.intel.primitive-semantics/3",
        "params": spec.params,
        "uses_memory": uses_memory,
        "program": spec.program,
    });
    let provenance = json!({
        "schema": "forge.intel.primitive-provenance/3",
        "synthesized_by": "forge-intel::primitive::compile_v3",
        "artifact_digest": artifact_digest,
    });
    let resource_model = json!({
        "schema": "axon-forge-intel.resource-model/1",
        "capability": format!("{}@{}", spec.id, spec.revision),
        "input_unit": if uses_memory { "i64 array + args" } else { "i64 args" },
        "max_input_units": spec.params.len().max(1),
        "step_unit": "wasm bytecode instructions",
        "worst_case_steps": spec.max_steps.unwrap_or(DEFAULT_WASM_MAX_STEPS),
        "worst_case_bytes": if uses_memory { 65_536 } else { DEFAULT_WASM_MAX_MEMORY_BYTES },
    });

    let manifest = ForgePrimitiveManifest {
        id: spec.id.clone(),
        revision: spec.revision.clone(),
        kind: ForgePrimitiveKind::DeterministicFunction,
        contract: ForgePrimitiveContract {
            input_schema_ref: cl22_of(&in_schema)?,
            output_schema_ref: cl22_of(&out_schema)?,
            semantics_ref: cl22_of(&semantics)?,
            preconditions: Some(vec![if uses_memory {
                "linear-memory i64 array with optional scalar args".into()
            } else {
                format!("args contains {} i64 integers", spec.params.len())
            }]),
            postconditions: Some(vec!["result equals exact imperative WASM semantics".into()]),
        },
        implementations: vec![Implementation {
            implementation_id: "compiled_wasm_v3".into(),
            backend: Backend::Wasm,
            artifact_digest: artifact_digest.clone(),
            build_graph_ref: None,
            numeric_profile: "exact_i64_wasm_mvp".into(),
        }],
        reference_implementation_id: "compiled_wasm_v3".into(),
        applicability_guard_ref: format!("{}@{}#supports", spec.id, spec.revision),
        determinism: Determinism::Exact,
        side_effects: SideEffects::None,
        required_capabilities: None,
        resource_model_ref: Some(cl22_of(&resource_model)?),
        fallback: Fallback::Refuse,
        known_limits: Some(vec![
            "bounded fuel and linear-memory sandbox; traps cleanly on out-of-bounds or fuel exhaustion".into(),
        ]),
        provenance_ref: cl22_of(&provenance)?,
    };
    manifest.check()?;
    let manifest_ref = manifest.doc_ref()?;

    let max_steps = spec.max_steps.unwrap_or(DEFAULT_WASM_MAX_STEPS);
    let plugin = WasmPluginPrimitive::load(
        manifest.clone(),
        &wasm_bytes,
        max_steps,
        DEFAULT_WASM_MAX_MEMORY_BYTES,
    )?;

    let ctx = Context::within(Duration::from_secs(5));
    let cancel = CancelToken::new();
    let mut max_steps_observed = 0u64;

    for (idx, tc) in spec.test_cases.iter().enumerate() {
        let input_json = if let Some(ref arr) = tc.array {
            if tc.args.is_empty() {
                json!({ "array": arr })
            } else {
                json!({ "array": arr, "args": tc.args })
            }
        } else {
            json!({ "args": tc.args })
        };
        let tv = TypedValue::from_json(&input_json)?;
        let res = plugin.execute(&tv, &ctx, &cancel);
        if res.status != ExecutionStatus::Success {
            return Err(ForgeError::refused(
                OP_COMPILE,
                "test_cases",
                format!("test_case[{idx}] failed: {:?} ({:?})", res.status, res.reason),
            ));
        }
        let got = res
            .output
            .and_then(|o| o.to_json().get("result").and_then(Value::as_i64))
            .ok_or_else(|| ForgeError::refused(OP_COMPILE, "test_cases", "missing integer result"))?;
        if got != tc.expected {
            return Err(ForgeError::refused(
                OP_COMPILE,
                "test_cases",
                format!("test_case[{idx}] mismatch: got {got}, expected {}", tc.expected),
            ));
        }
        max_steps_observed = max_steps_observed.max(res.steps_used);
    }

    // Optional exhaustive universal domain equivalence proof against the AST reference evaluator!
    let universal_proof = if let Some(ref box_dims) = spec.proof_domain {
        if uses_memory {
            return Err(ForgeError::refused(
                OP_PROVE,
                "proof_domain",
                "scalar universal domain proof applies to pure scalar programs",
            ));
        }
        let toks = lex(&spec.program)?;
        let mut parser = Parser::new(toks, &spec.params)?;
        let stmts = parser.parse_program()?;
        let total_locals = parser.next_local as usize;
        let ref_digest = format!("sha256:{:x}", Sha256::digest(spec.program.as_bytes()));
        let cap = manifest.capability_revision().to_string();
        let w = prove_domain_equivalence(&cap, &wasm_bytes, box_dims, &ref_digest, |pt| {
            let mut locals = vec![0i64; total_locals];
            for (i, &v) in pt.iter().enumerate() {
                locals[i] = v;
            }
            let mut mem = Vec::new();
            let mut budget = 100_000u64;
            Ok(eval_stmts_ref(&stmts, &mut locals, &mut mem, &mut budget)?.unwrap_or(0))
        })?;
        Some(w)
    } else {
        None
    };

    Ok(ImperativeSynthesizedPrimitive {
        bundle: SynthesizedPrimitive {
            manifest,
            wasm_bytes,
            artifact_digest,
            manifest_ref,
            tests_verified: spec.test_cases.len(),
            fuzz_cases_verified: 0,
            max_steps_observed,
        },
        uses_memory,
        universal_proof,
    })
}

// ── Pillar 2: Zero-Spec Automatic Trace-to-Primitive Miner ──────────────────

/// One raw recurring computation trace emitted by Cortex Wave.
#[derive(Debug, Clone)]
pub struct TraceObservation {
    pub pattern_key: String,
    pub params: Vec<String>,
    /// Either a single expression (v2) or structured imperative block containing `return` (v3).
    pub body: String,
    pub tokens_burned: u64,
    pub sample_inputs: Vec<ImperativeTestCase>,
}

/// Automatically mined & compiled candidate primitive from raw traces (zero manual spec!).
#[derive(Debug, Clone)]
pub struct MinedPrimitiveCandidate {
    pub pattern_key: String,
    pub capability: String,
    pub occurrences: usize,
    pub total_tokens_burned: u64,
    pub uses_memory: bool,
    pub artifact_digest: String,
    pub manifest_ref: String,
    pub wasm_bytes: Vec<u8>,
    pub manifest: ForgePrimitiveManifest,
}

impl MinedPrimitiveCandidate {
    pub fn to_value(&self) -> Value {
        json!({
            "pattern_key": self.pattern_key,
            "capability": self.capability,
            "occurrences": self.occurrences,
            "total_tokens_burned": self.total_tokens_burned,
            "uses_memory": self.uses_memory,
            "artifact_digest": self.artifact_digest,
            "manifest_ref": self.manifest_ref,
            "wasm_size_bytes": self.wasm_bytes.len(),
            "is_admission": false,
        })
    }
}

/// Cluster recurring raw execution traces by `pattern_key` and automatically
/// synthesize + verify WASM Forge Primitives for every hot pattern meeting
/// `(min_occurrences, min_total_tokens)`.
pub fn mine_primitive_candidates(
    observations: &[TraceObservation],
    min_occurrences: usize,
    min_total_tokens: u64,
) -> Result<Vec<MinedPrimitiveCandidate>> {
    let mut grouped: BTreeMap<&str, Vec<&TraceObservation>> = BTreeMap::new();
    for obs in observations {
        grouped.entry(obs.pattern_key.as_str()).or_default().push(obs);
    }

    let mut out = Vec::new();
    for (key, group) in grouped {
        let total_tokens: u64 = group.iter().map(|o| o.tokens_burned).sum();
        if group.len() < min_occurrences || total_tokens < min_total_tokens {
            continue;
        }
        let rep = group[0];
        let safe_slug: String = key
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' })
            .collect();
        let cap_id = format!("forge.intel.mined_{safe_slug}");

        // Aggregate unique sample test cases across all clustered occurrences.
        let mut samples = Vec::new();
        for o in &group {
            for tc in &o.sample_inputs {
                if !samples.contains(tc) {
                    samples.push(tc.clone());
                }
            }
        }

        if rep.body.contains("return ") || rep.body.contains(';') {
            let synth = synthesize_imperative_wasm_primitive(&ImperativeSynthesisSpec {
                id: cap_id,
                revision: "1".into(),
                params: rep.params.clone(),
                program: rep.body.clone(),
                test_cases: samples,
                proof_domain: None,
                max_steps: None,
            })?;
            out.push(MinedPrimitiveCandidate {
                pattern_key: key.to_string(),
                capability: synth.bundle.manifest.capability_revision().to_string(),
                occurrences: group.len(),
                total_tokens_burned: total_tokens,
                uses_memory: synth.uses_memory,
                artifact_digest: synth.bundle.artifact_digest,
                manifest_ref: synth.bundle.manifest_ref,
                wasm_bytes: synth.bundle.wasm_bytes,
                manifest: synth.bundle.manifest,
            });
        } else {
            let scalar_tcs: Vec<(Vec<i64>, i64)> = samples
                .iter()
                .filter(|tc| tc.array.is_none())
                .map(|tc| (tc.args.clone(), tc.expected))
                .collect();
            let synth = synthesize_wasm_primitive(&SynthesisSpec {
                id: cap_id,
                revision: "1".into(),
                params: rep.params.clone(),
                expression: rep.body.clone(),
                test_cases: scalar_tcs,
                fuzz_count: 24,
                fuzz_seed: 2026 + total_tokens,
            })?;
            out.push(MinedPrimitiveCandidate {
                pattern_key: key.to_string(),
                capability: synth.manifest.capability_revision().to_string(),
                occurrences: group.len(),
                total_tokens_burned: total_tokens,
                uses_memory: false,
                artifact_digest: synth.artifact_digest,
                manifest_ref: synth.manifest_ref,
                wasm_bytes: synth.wasm_bytes,
                manifest: synth.manifest,
            });
        }
    }

    // Rank highest token savings first.
    out.sort_by(|a, b| {
        b.total_tokens_burned
            .cmp(&a.total_tokens_burned)
            .then_with(|| a.capability.cmp(&b.capability))
    });
    let _ = OP_MINE;
    Ok(out)
}
