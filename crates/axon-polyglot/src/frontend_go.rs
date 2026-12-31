//! Tier 1B: Pure-Rust Go Subset Frontend & Tier-3A Hot-Region Outliner (ZERO external `go` compiler).
//!
//! Parses typed Go compute/parsing/loop functions directly into `PolyModule` (`PolyIR`):
//! - `package <name>`, `import "..."` / `import (...)`, `//` and `/* ... */` comments
//! - `func name(a, b int64, x []float64) int64` (Go grouped parameter types & slice params)
//! - `:=` short variable declarations, `var name type = expr`, `const`
//! - `for i := 0; i < n; i++`, `for cond { ... }`, `for { ... }`
//! - `if cond { ... } else if ... { ... } else { ... }`, `return`, `break`, `continue`
//! - Indexing `a[i]`, `a[i] = v`, compound ops `+=`, `-=`, `*=`, `/=`, `%=`, `++`, `--`
//! - Scalar type casts `int64(x)`, `int(x)`, `float64(x)`, `float32(x)`, `int32(x)`, `uint32(x)`
//! - `outline_go_hot_regions`: separates pure numeric/slice hot functions (compiled natively with zero GC)
//!   from goroutine/channel/map/interface host functions.

use std::collections::HashMap;

use crate::error::{PolyglotError, Result};
use crate::ir::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt, UnaryOp};

fn go_err(msg: impl Into<String>) -> PolyglotError {
    PolyglotError::ParseError {
        lang: "go".into(),
        line: 0,
        col: 0,
        msg: msg.into(),
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Dot,
    ColonEq,
    Eq,
    EqEq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    PlusPlus,
    MinusMinus,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    PercentEq,
    Amp,
    AmpAmp,
    Pipe,
    PipePipe,
    Caret,
    Shl,
    Shr,
    Bang,
    Newline,
}

fn tokenize_go(src: &str) -> Result<Vec<Tok>> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b == b' ' || b == b'\t' || b == b'\r' {
            i += 1;
            continue;
        }
        if b == b'\n' {
            if !matches!(out.last(), Some(Tok::Newline) | None) {
                out.push(Tok::Newline);
            }
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if b == b'"' || b == b'`' {
            let quote = b;
            i += 1;
            let mut s = String::new();
            while i < bytes.len() && bytes[i] != quote {
                if quote == b'"' && bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 1;
                }
                s.push(bytes[i] as char);
                i += 1;
            }
            i = (i + 1).min(bytes.len());
            out.push(Tok::Str(s));
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            let mut is_float = false;
            if b == b'0' && i + 1 < bytes.len() && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
                i += 2;
                while i < bytes.len() && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    i += 1;
                }
                let raw = src[start + 2..i].replace('_', "");
                let v = i64::from_str_radix(&raw, 16).map_err(|e| go_err(format!("hex int: {e}")))?;
                out.push(Tok::Int(v));
                continue;
            }
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'.' && (i + 1 >= bytes.len() || bytes[i + 1] != b'.') {
                is_float = true;
                i += 1;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
            }
            if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                is_float = true;
                i += 1;
                if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                    i += 1;
                }
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let raw = src[start..i].replace('_', "");
            if is_float {
                let v = raw.parse::<f64>().map_err(|e| go_err(format!("float: {e}")))?;
                out.push(Tok::Float(v));
            } else {
                let v = raw.parse::<i64>().map_err(|e| go_err(format!("int: {e}")))?;
                out.push(Tok::Int(v));
            }
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Ident(src[start..i].to_string()));
            continue;
        }
        let two = if i + 1 < bytes.len() { &src[i..i + 2] } else { "" };
        match two {
            ":=" => { out.push(Tok::ColonEq); i += 2; continue; }
            "==" => { out.push(Tok::EqEq); i += 2; continue; }
            "!=" => { out.push(Tok::Ne); i += 2; continue; }
            "<=" => { out.push(Tok::Le); i += 2; continue; }
            ">=" => { out.push(Tok::Ge); i += 2; continue; }
            "++" => { out.push(Tok::PlusPlus); i += 2; continue; }
            "--" => { out.push(Tok::MinusMinus); i += 2; continue; }
            "+=" => { out.push(Tok::PlusEq); i += 2; continue; }
            "-=" => { out.push(Tok::MinusEq); i += 2; continue; }
            "*=" => { out.push(Tok::StarEq); i += 2; continue; }
            "/=" => { out.push(Tok::SlashEq); i += 2; continue; }
            "%=" => { out.push(Tok::PercentEq); i += 2; continue; }
            "&&" => { out.push(Tok::AmpAmp); i += 2; continue; }
            "||" => { out.push(Tok::PipePipe); i += 2; continue; }
            "<<" => { out.push(Tok::Shl); i += 2; continue; }
            ">>" => { out.push(Tok::Shr); i += 2; continue; }
            _ => {}
        }
        match b {
            b'(' => out.push(Tok::LParen),
            b')' => out.push(Tok::RParen),
            b'{' => out.push(Tok::LBrace),
            b'}' => out.push(Tok::RBrace),
            b'[' => out.push(Tok::LBracket),
            b']' => out.push(Tok::RBracket),
            b',' => out.push(Tok::Comma),
            b';' => out.push(Tok::Semi),
            b'.' => out.push(Tok::Dot),
            b'=' => out.push(Tok::Eq),
            b'<' => out.push(Tok::Lt),
            b'>' => out.push(Tok::Gt),
            b'+' => out.push(Tok::Plus),
            b'-' => out.push(Tok::Minus),
            b'*' => out.push(Tok::Star),
            b'/' => out.push(Tok::Slash),
            b'%' => out.push(Tok::Percent),
            b'&' => out.push(Tok::Amp),
            b'|' => out.push(Tok::Pipe),
            b'^' => out.push(Tok::Caret),
            b'!' => out.push(Tok::Bang),
            other => return Err(go_err(format!("unexpected character '{}'", other as char))),
        }
        i += 1;
    }
    Ok(out)
}

struct GoParser {
    toks: Vec<Tok>,
    pos: usize,
    locals: HashMap<String, PolyType>,
}

impl GoParser {
    fn new(toks: Vec<Tok>) -> Self {
        Self {
            toks,
            pos: 0,
            locals: HashMap::new(),
        }
    }

    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn peek_at(&self, offset: usize) -> Option<&Tok> {
        self.toks.get(self.pos + offset)
    }

    fn bump(&mut self) -> Option<Tok> {
        if self.pos < self.toks.len() {
            let t = self.toks[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn skip_newlines(&mut self) {
        while matches!(self.peek(), Some(Tok::Newline) | Some(Tok::Semi)) {
            self.pos += 1;
        }
    }

    fn expect(&mut self, expected: &Tok) -> Result<()> {
        match self.bump() {
            Some(ref t) if t == expected => Ok(()),
            other => Err(go_err(format!("expected {expected:?}, got {other:?}"))),
        }
    }

    fn expect_ident(&mut self) -> Result<String> {
        match self.bump() {
            Some(Tok::Ident(s)) => Ok(s),
            other => Err(go_err(format!("expected identifier, got {other:?}"))),
        }
    }

    fn parse_go_type(&mut self) -> Result<PolyType> {
        if matches!(self.peek(), Some(Tok::LBracket)) {
            self.bump();
            self.expect(&Tok::RBracket)?;
            let elem = self.expect_ident()?;
            return match elem.as_str() {
                "int" | "int64" | "uint64" | "uint" => Ok(PolyType::PtrI64),
                "int32" | "uint32" => Ok(PolyType::PtrI32),
                "float64" => Ok(PolyType::PtrF64),
                "float32" => Ok(PolyType::PtrF32),
                "byte" | "uint8" | "int8" => Ok(PolyType::PtrU8),
                other => Err(go_err(format!("unsupported Go slice type []{other}"))),
            };
        }
        if matches!(self.peek(), Some(Tok::Star)) {
            self.bump();
            let elem = self.expect_ident()?;
            return match elem.as_str() {
                "int" | "int64" | "uint64" => Ok(PolyType::PtrI64),
                "int32" | "uint32" => Ok(PolyType::PtrI32),
                "float64" => Ok(PolyType::PtrF64),
                "float32" => Ok(PolyType::PtrF32),
                "byte" | "uint8" => Ok(PolyType::PtrU8),
                other => Err(go_err(format!("unsupported Go pointer type *{other}"))),
            };
        }
        let name = self.expect_ident()?;
        match name.as_str() {
            "int" | "int64" | "uint64" | "uint" => Ok(PolyType::I64),
            "int32" => Ok(PolyType::I32),
            "uint32" => Ok(PolyType::U32),
            "float64" => Ok(PolyType::F64),
            "float32" => Ok(PolyType::F32),
            "bool" => Ok(PolyType::Bool),
            "byte" | "uint8" => Ok(PolyType::I64),
            other => Err(go_err(format!("unsupported Go type '{other}'"))),
        }
    }

    fn parse_module(&mut self, module_name: &str) -> Result<PolyModule> {
        let mut module = PolyModule::new(module_name);
        loop {
            self.skip_newlines();
            let Some(tok) = self.peek().cloned() else {
                break;
            };
            match tok {
                Tok::Ident(ref kw) if kw == "package" => {
                    self.bump();
                    let _ = self.expect_ident()?;
                }
                Tok::Ident(ref kw) if kw == "import" => {
                    self.bump();
                    if matches!(self.peek(), Some(Tok::LParen)) {
                        self.bump();
                        while !matches!(self.peek(), Some(Tok::RParen) | None) {
                            self.bump();
                        }
                        let _ = self.expect(&Tok::RParen);
                    } else {
                        while !matches!(self.peek(), Some(Tok::Newline) | Some(Tok::Semi) | None) {
                            self.bump();
                        }
                    }
                }
                Tok::Ident(ref kw) if kw == "func" => {
                    let f = self.parse_func()?;
                    module.functions.push(f);
                }
                other => {
                    return Err(go_err(format!("unexpected top-level Go token {other:?}")));
                }
            }
        }
        Ok(module)
    }

    fn parse_func(&mut self) -> Result<PolyFunction> {
        self.expect(&Tok::Ident("func".into()))?;
        let name = self.expect_ident()?;
        self.expect(&Tok::LParen)?;
        self.locals.clear();

        // Parse Go parameter list supporting grouped types: `a, b int64, x []float64`
        let mut params = Vec::new();
        let mut pending_names: Vec<String> = Vec::new();
        while !matches!(self.peek(), Some(Tok::RParen) | None) {
            if matches!(self.peek(), Some(Tok::Newline)) {
                self.bump();
                continue;
            }
            let pname = self.expect_ident()?;
            pending_names.push(pname);
            if matches!(self.peek(), Some(Tok::Comma)) {
                self.bump();
                continue;
            }
            let ty = self.parse_go_type()?;
            for n in pending_names.drain(..) {
                self.locals.insert(n.clone(), ty);
                params.push(Param::new(n, ty));
            }
            if matches!(self.peek(), Some(Tok::Comma)) {
                self.bump();
            }
        }
        if !pending_names.is_empty() {
            return Err(go_err(format!("Go function '{name}' parameters missing type")));
        }
        self.expect(&Tok::RParen)?;

        let ret_type = if matches!(self.peek(), Some(Tok::LBrace)) {
            PolyType::Void
        } else {
            self.parse_go_type()?
        };

        let body = self.parse_block()?;
        Ok(PolyFunction {
            name,
            source_lang: SourceLang::PolyIr,
            params,
            ret_type,
            noalias: true,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body,
        })
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>> {
        self.expect(&Tok::LBrace)?;
        let mut stmts = Vec::new();
        loop {
            self.skip_newlines();
            if matches!(self.peek(), Some(Tok::RBrace) | None) {
                break;
            }
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&Tok::RBrace)?;
        Ok(stmts)
    }

    fn infer_expr_type(&self, e: &Expr) -> PolyType {
        match e {
            Expr::FloatLit { .. } => PolyType::F64,
            Expr::BoolLit { .. } => PolyType::Bool,
            Expr::IntLit { .. } => PolyType::I64,
            Expr::Var { name } => self.locals.get(name).copied().unwrap_or(PolyType::I64),
            Expr::Cast { target, .. } => *target,
            Expr::Index { base, .. } => self
                .infer_expr_type(base)
                .elem_type()
                .unwrap_or(PolyType::I64),
            Expr::BinOp { op, lhs, rhs } => {
                if op.is_comparison() || op.is_logical() {
                    PolyType::Bool
                } else if self.infer_expr_type(lhs).is_float() || self.infer_expr_type(rhs).is_float()
                {
                    PolyType::F64
                } else {
                    PolyType::I64
                }
            }
            Expr::UnaryOp { expr, .. } => self.infer_expr_type(expr),
            _ => PolyType::I64,
        }
    }

    fn parse_stmt(&mut self) -> Result<Stmt> {
        self.skip_newlines();
        match self.peek().cloned() {
            Some(Tok::Ident(ref kw)) if kw == "return" => {
                self.bump();
                if matches!(self.peek(), Some(Tok::Newline) | Some(Tok::Semi) | Some(Tok::RBrace) | None) {
                    Ok(Stmt::Return { value: None })
                } else {
                    let v = self.parse_expr()?;
                    Ok(Stmt::Return { value: Some(v) })
                }
            }
            Some(Tok::Ident(ref kw)) if kw == "break" => {
                self.bump();
                Ok(Stmt::Break)
            }
            Some(Tok::Ident(ref kw)) if kw == "continue" => {
                self.bump();
                Ok(Stmt::Continue)
            }
            Some(Tok::Ident(ref kw)) if kw == "var" => {
                self.bump();
                let name = self.expect_ident()?;
                let explicit_ty = if matches!(self.peek(), Some(Tok::Eq)) {
                    None
                } else {
                    Some(self.parse_go_type()?)
                };
                let init = if matches!(self.peek(), Some(Tok::Eq)) {
                    self.bump();
                    self.parse_expr()?
                } else if explicit_ty.map(|t| t.is_float()).unwrap_or(false) {
                    Expr::float(0.0)
                } else {
                    Expr::int(0)
                };
                let ty = explicit_ty.unwrap_or_else(|| self.infer_expr_type(&init));
                self.locals.insert(name.clone(), ty);
                Ok(Stmt::VarDecl {
                    name,
                    ty: Some(ty),
                    init,
                })
            }
            Some(Tok::Ident(ref kw)) if kw == "if" => self.parse_if(),
            Some(Tok::Ident(ref kw)) if kw == "for" => self.parse_for(),
            _ => self.parse_simple_stmt(),
        }
    }

    fn parse_if(&mut self) -> Result<Stmt> {
        self.expect(&Tok::Ident("if".into()))?;
        let cond = self.parse_expr()?;
        let then_body = self.parse_block()?;
        let mut else_body = Vec::new();
        if matches!(self.peek(), Some(Tok::Ident(ref k)) if k == "else") {
            self.bump();
            if matches!(self.peek(), Some(Tok::Ident(ref k)) if k == "if") {
                else_body.push(self.parse_if()?);
            } else {
                else_body = self.parse_block()?;
            }
        }
        Ok(Stmt::If {
            cond,
            then_body,
            else_body,
        })
    }

    fn parse_for(&mut self) -> Result<Stmt> {
        self.expect(&Tok::Ident("for".into()))?;
        // Infinite `for { ... }`
        if matches!(self.peek(), Some(Tok::LBrace)) {
            let body = self.parse_block()?;
            return Ok(Stmt::While {
                cond: Expr::bool(true),
                body,
            });
        }
        // Check 3-clause C-style Go loop `for init; cond; post { ... }`
        let save = self.pos;
        let has_semi_before_brace = {
            let mut k = self.pos;
            let mut found = false;
            while k < self.toks.len() {
                match self.toks[k] {
                    Tok::Semi => { found = true; break; }
                    Tok::LBrace | Tok::Newline => break,
                    _ => k += 1,
                }
            }
            found
        };

        if !has_semi_before_brace {
            let cond = self.parse_expr()?;
            let body = self.parse_block()?;
            return Ok(Stmt::While { cond, body });
        }

        // 3-clause `for init; cond; post { body }`
        let _ = save;
        let init_stmt = if matches!(self.peek(), Some(Tok::Semi)) {
            None
        } else {
            Some(self.parse_simple_stmt()?)
        };
        self.expect(&Tok::Semi)?;
        let cond_expr = if matches!(self.peek(), Some(Tok::Semi)) {
            Expr::bool(true)
        } else {
            self.parse_expr()?
        };
        self.expect(&Tok::Semi)?;
        let post_stmt = if matches!(self.peek(), Some(Tok::LBrace)) {
            None
        } else {
            Some(self.parse_simple_stmt()?)
        };
        let mut body = self.parse_block()?;

        // Recognize canonical `for i := start; i < end; i++` -> `Stmt::ForRange`
        if let (
            Some(Stmt::VarDecl { name: ref iv, init: ref start_e, .. }),
            Expr::BinOp { op: BinOp::Lt, lhs: ref clhs, rhs: ref end_e },
            Some(Stmt::Assign { name: ref pv, value: Expr::BinOp { op: BinOp::Add, lhs: ref plhs, rhs: ref step_e } }),
        ) = (&init_stmt, &cond_expr, &post_stmt)
        {
            if matches!(clhs.as_ref(), Expr::Var { name } if name == iv)
                && pv == iv
                && matches!(plhs.as_ref(), Expr::Var { name } if name == iv)
            {
                return Ok(Stmt::ForRange {
                    var: iv.clone(),
                    start: start_e.clone(),
                    end: end_e.as_ref().clone(),
                    step: Some(step_e.as_ref().clone()),
                    body,
                });
            }
        }

        if let Some(p) = post_stmt {
            body.push(p);
        }
        let while_stmt = Stmt::While {
            cond: cond_expr,
            body,
        };
        if let Some(init) = init_stmt {
            Ok(Stmt::If {
                cond: Expr::bool(true),
                then_body: vec![init, while_stmt],
                else_body: vec![],
            })
        } else {
            Ok(while_stmt)
        }
    }

    fn parse_simple_stmt(&mut self) -> Result<Stmt> {
        // Short var decl: `x := expr`
        if let (Some(Tok::Ident(name)), Some(Tok::ColonEq)) = (self.peek().cloned(), self.peek_at(1).cloned()) {
            self.bump();
            self.bump();
            let init = self.parse_expr()?;
            let ty = self.infer_expr_type(&init);
            self.locals.insert(name.clone(), ty);
            return Ok(Stmt::VarDecl {
                name,
                ty: Some(ty),
                init,
            });
        }
        // `x++` / `x--`
        if let (Some(Tok::Ident(name)), Some(Tok::PlusPlus)) = (self.peek().cloned(), self.peek_at(1).cloned()) {
            self.bump();
            self.bump();
            return Ok(Stmt::Assign {
                name: name.clone(),
                value: Expr::bin(BinOp::Add, Expr::var(name), Expr::int(1)),
            });
        }
        if let (Some(Tok::Ident(name)), Some(Tok::MinusMinus)) = (self.peek().cloned(), self.peek_at(1).cloned()) {
            self.bump();
            self.bump();
            return Ok(Stmt::Assign {
                name: name.clone(),
                value: Expr::bin(BinOp::Sub, Expr::var(name), Expr::int(1)),
            });
        }
        // Direct scalar assign / compound assign: `x = expr`, `x += expr`
        if let Some(Tok::Ident(name)) = self.peek().cloned() {
            if matches!(
                self.peek_at(1),
                Some(Tok::Eq | Tok::PlusEq | Tok::MinusEq | Tok::StarEq | Tok::SlashEq | Tok::PercentEq)
            ) {
                self.bump();
                let op_tok = self.bump().unwrap();
                let rhs = self.parse_expr()?;
                let value = match op_tok {
                    Tok::Eq => rhs,
                    Tok::PlusEq => Expr::bin(BinOp::Add, Expr::var(&name), rhs),
                    Tok::MinusEq => Expr::bin(BinOp::Sub, Expr::var(&name), rhs),
                    Tok::StarEq => Expr::bin(BinOp::Mul, Expr::var(&name), rhs),
                    Tok::SlashEq => Expr::bin(BinOp::Div, Expr::var(&name), rhs),
                    Tok::PercentEq => Expr::bin(BinOp::Mod, Expr::var(&name), rhs),
                    _ => unreachable!(),
                };
                return Ok(Stmt::Assign { name, value });
            }
            // Indexed assign: `a[idx] = expr` or `a[idx] += expr`
            if matches!(self.peek_at(1), Some(Tok::LBracket)) {
                let save = self.pos;
                self.bump();
                self.bump();
                let idx_expr = self.parse_expr()?;
                if matches!(self.peek(), Some(Tok::RBracket)) {
                    self.bump();
                    if matches!(
                        self.peek(),
                        Some(Tok::Eq | Tok::PlusEq | Tok::MinusEq | Tok::StarEq | Tok::SlashEq)
                    ) {
                        let op_tok = self.bump().unwrap();
                        let rhs = self.parse_expr()?;
                        let value = match op_tok {
                            Tok::Eq => rhs,
                            Tok::PlusEq => Expr::bin(
                                BinOp::Add,
                                Expr::Index {
                                    base: Box::new(Expr::var(&name)),
                                    index: Box::new(idx_expr.clone()),
                                },
                                rhs,
                            ),
                            Tok::MinusEq => Expr::bin(
                                BinOp::Sub,
                                Expr::Index {
                                    base: Box::new(Expr::var(&name)),
                                    index: Box::new(idx_expr.clone()),
                                },
                                rhs,
                            ),
                            Tok::StarEq => Expr::bin(
                                BinOp::Mul,
                                Expr::Index {
                                    base: Box::new(Expr::var(&name)),
                                    index: Box::new(idx_expr.clone()),
                                },
                                rhs,
                            ),
                            Tok::SlashEq => Expr::bin(
                                BinOp::Div,
                                Expr::Index {
                                    base: Box::new(Expr::var(&name)),
                                    index: Box::new(idx_expr.clone()),
                                },
                                rhs,
                            ),
                            _ => unreachable!(),
                        };
                        return Ok(Stmt::IndexAssign {
                            array: name,
                            index: idx_expr,
                            value,
                        });
                    }
                }
                self.pos = save;
            }
        }
        let expr = self.parse_expr()?;
        Ok(Stmt::ExprStmt { expr })
    }

    fn parse_expr(&mut self) -> Result<Expr> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_and()?;
        while matches!(self.peek(), Some(Tok::PipePipe)) {
            self.bump();
            let rhs = self.parse_and()?;
            lhs = Expr::bin(BinOp::Or, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_cmp()?;
        while matches!(self.peek(), Some(Tok::AmpAmp)) {
            self.bump();
            let rhs = self.parse_cmp()?;
            lhs = Expr::bin(BinOp::And, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_add()?;
        while let Some(op) = match self.peek() {
            Some(Tok::EqEq) => Some(BinOp::Eq),
            Some(Tok::Ne) => Some(BinOp::Ne),
            Some(Tok::Lt) => Some(BinOp::Lt),
            Some(Tok::Le) => Some(BinOp::Le),
            Some(Tok::Gt) => Some(BinOp::Gt),
            Some(Tok::Ge) => Some(BinOp::Ge),
            _ => None,
        } {
            self.bump();
            let rhs = self.parse_add()?;
            lhs = Expr::bin(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_mul()?;
        while let Some(op) = match self.peek() {
            Some(Tok::Plus) => Some(BinOp::Add),
            Some(Tok::Minus) => Some(BinOp::Sub),
            Some(Tok::Pipe) => Some(BinOp::BitOr),
            Some(Tok::Caret) => Some(BinOp::BitXor),
            _ => None,
        } {
            self.bump();
            let rhs = self.parse_mul()?;
            lhs = Expr::bin(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_unary()?;
        while let Some(op) = match self.peek() {
            Some(Tok::Star) => Some(BinOp::Mul),
            Some(Tok::Slash) => Some(BinOp::Div),
            Some(Tok::Percent) => Some(BinOp::Mod),
            Some(Tok::Amp) => Some(BinOp::BitAnd),
            Some(Tok::Shl) => Some(BinOp::Shl),
            Some(Tok::Shr) => Some(BinOp::Shr),
            _ => None,
        } {
            self.bump();
            let rhs = self.parse_unary()?;
            lhs = Expr::bin(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr> {
        match self.peek() {
            Some(Tok::Minus) => {
                self.bump();
                let e = self.parse_unary()?;
                Ok(Expr::unary(UnaryOp::Neg, e))
            }
            Some(Tok::Bang) => {
                self.bump();
                let e = self.parse_unary()?;
                Ok(Expr::unary(UnaryOp::Not, e))
            }
            Some(Tok::Caret) => {
                self.bump();
                let e = self.parse_unary()?;
                Ok(Expr::unary(UnaryOp::BitNot, e))
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<Expr> {
        let mut expr = self.parse_primary()?;
        loop {
            match self.peek() {
                Some(Tok::LBracket) => {
                    self.bump();
                    let idx = self.parse_expr()?;
                    self.expect(&Tok::RBracket)?;
                    expr = Expr::Index {
                        base: Box::new(expr),
                        index: Box::new(idx),
                    };
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr> {
        match self.bump() {
            Some(Tok::Int(v)) => Ok(Expr::int(v)),
            Some(Tok::Float(v)) => Ok(Expr::float(v)),
            Some(Tok::Ident(s)) if s == "true" => Ok(Expr::bool(true)),
            Some(Tok::Ident(s)) if s == "false" => Ok(Expr::bool(false)),
            Some(Tok::LParen) => {
                let e = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                Ok(e)
            }
            Some(Tok::Ident(name)) => {
                if matches!(self.peek(), Some(Tok::LParen)) {
                    self.bump();
                    let mut args = Vec::new();
                    while !matches!(self.peek(), Some(Tok::RParen) | None) {
                        args.push(self.parse_expr()?);
                        if matches!(self.peek(), Some(Tok::Comma)) {
                            self.bump();
                        }
                    }
                    self.expect(&Tok::RParen)?;
                    // Recognize Go scalar conversion casts `float64(x)`, `int64(x)`, etc.
                    if args.len() == 1 {
                        let cast_ty = match name.as_str() {
                            "int64" | "int" | "uint64" => Some(PolyType::I64),
                            "int32" => Some(PolyType::I32),
                            "uint32" => Some(PolyType::U32),
                            "float64" => Some(PolyType::F64),
                            "float32" => Some(PolyType::F32),
                            _ => None,
                        };
                        if let Some(target) = cast_ty {
                            return Ok(Expr::Cast {
                                expr: Box::new(args.into_iter().next().unwrap()),
                                target,
                            });
                        }
                    }
                    Ok(Expr::Call { callee: name, args })
                } else {
                    Ok(Expr::var(name))
                }
            }
            other => Err(go_err(format!("unexpected Go expression token {other:?}"))),
        }
    }
}

/// Parse a Go source file into an Axon `PolyModule` (zero external tools).
pub fn parse_go(module_name: &str, source: &str) -> Result<PolyModule> {
    let toks = tokenize_go(source)?;
    let mut parser = GoParser::new(toks);
    parser.parse_module(module_name)
}

/// Tier-3A Go hot-region outliner: extracts compilable pure-numeric/slice Go functions into a
/// zero-GC `PolyModule`, cleanly skipping dynamic host functions that use goroutines, channels,
/// `defer`, `map[`, or `interface{}`.
pub fn outline_go_hot_regions(module_name: &str, source: &str) -> Result<(PolyModule, Vec<String>)> {
    let mut out = PolyModule::new(module_name);
    let mut skipped = Vec::new();

    let bytes = source.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if source[i..].starts_with("func ")
            && (i == 0 || matches!(bytes[i - 1], b'\n' | b'\r' | b' ' | b'\t'))
        {
            let fn_start = i;
            let mut j = i + 5;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let name_start = j;
            while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                j += 1;
            }
            let fn_name = source[name_start..j].to_string();
            while j < bytes.len() && bytes[j] != b'{' {
                j += 1;
            }
            if j >= bytes.len() {
                break;
            }
            let mut depth = 0usize;
            let mut k = j;
            while k < bytes.len() {
                if bytes[k] == b'{' {
                    depth += 1;
                } else if bytes[k] == b'}' {
                    depth -= 1;
                    if depth == 0 {
                        k += 1;
                        break;
                    }
                }
                k += 1;
            }
            let fn_src = &source[fn_start..k];
            let has_dynamic_go = fn_src.contains("go ")
                || fn_src.contains("chan ")
                || fn_src.contains("<-")
                || fn_src.contains("defer ")
                || fn_src.contains("map[")
                || fn_src.contains("interface{")
                || fn_src.contains("select {");
            if has_dynamic_go {
                if !fn_name.is_empty() {
                    skipped.push(fn_name);
                }
            } else {
                match parse_go(module_name, fn_src) {
                    Ok(m) => out.merge(m),
                    Err(_) => {
                        if !fn_name.is_empty() {
                            skipped.push(fn_name);
                        }
                    }
                }
            }
            i = k;
            continue;
        }
        i += 1;
    }

    Ok((out, skipped))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_x86_64::{compile_module_to_x86_64, NativeJitModule};

    #[test]
    fn test_go_zero_llvm_jit_fib_and_dot_product() {
        let go_src = r#"
package main

import "fmt"

func go_fib(n int64) int64 {
    if n <= 1 {
        return n
    }
    return go_fib(n - 1) + go_fib(n - 2)
}

func go_dot(a, b []float64, n int64) float64 {
    acc := 0.0
    for i := 0; i < n; i++ {
        acc += a[i] * b[i]
    }
    return acc
}
"#;
        let m = parse_go("go_kernels", go_src).expect("parse_go");
        let art = compile_module_to_x86_64(&m).expect("compile_module_to_x86_64");
        let jit = NativeJitModule::from_artifact(&art).expect("NativeJitModule");

        let fib: extern "C" fn(i64) -> i64 = unsafe { jit.get_fn("go_fib").expect("go_fib") };
        assert_eq!(fib(10), 55);
        assert_eq!(fib(12), 144);

        let dot: extern "C" fn(*const f64, *const f64, i64) -> f64 =
            unsafe { jit.get_fn("go_dot").expect("go_dot") };
        let x = [1.5f64, 2.0, -3.0, 4.5];
        let y = [2.0f64, -1.0, 4.0, 2.0];
        let got = dot(x.as_ptr(), y.as_ptr(), x.len() as i64);
        let want: f64 = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
        assert!((got - want).abs() < 1e-12, "got={got} want={want}");
    }

    #[test]
    fn test_go_hot_region_outliner_skips_goroutines() {
        let go_src = r#"
package server

func hot_sum_squares(a []int64, n int64) int64 {
    total := 0
    for i := 0; i < n; i++ {
        total += a[i] * a[i]
    }
    return total
}

func serve_async(ch chan int64) {
    go func() {
        ch <- 42
    }()
}
"#;
        let (m, skipped) = outline_go_hot_regions("server", go_src).expect("outline_go_hot_regions");
        assert_eq!(m.functions.len(), 1);
        assert_eq!(m.functions[0].name, "hot_sum_squares");
        assert_eq!(skipped, vec!["serve_async".to_string()]);

        let art = compile_module_to_x86_64(&m).expect("compile_module_to_x86_64");
        let jit = NativeJitModule::from_artifact(&art).expect("NativeJitModule");
        let f: extern "C" fn(*const i64, i64) -> i64 =
            unsafe { jit.get_fn("hot_sum_squares").expect("hot_sum_squares") };
        let xs = [2i64, 3, 5, 7];
        assert_eq!(f(xs.as_ptr(), xs.len() as i64), 4 + 9 + 25 + 49);
    }
}
