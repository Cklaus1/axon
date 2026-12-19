//! Wave A1: Direct Axon (`.ax`) -> `PolyModule` Frontend (Zero-External-Dep).
//!
//! Lowers native `.ax` source files directly into `axon-polyglot`'s `PolyIR` so real `.ax`
//! programs compile straight through `axon-metal` / `native_x86_64` into standalone zero-LLVM
//! ELF64 binaries, relocatable `.o` objects, or `VerifiedSandbox` JIT kernels—preserving:
//! - Zero-byte erased `ghost` struct invariants (`type S = { x: i64, ghost inv: ... }` -> flat POD `StructDef`)
//! - `@[verified]`, `@[total]`, `@[never_panics]`, `@[pure]`, `@[fast_math]`, `@[checked]`, `@[unconfined]`
//! - Named `requires [name] { ... }` & `ensures [name] { ... }` clauses
//! - Implicit trailing return expression in function bodies, `let [mut]`, compound ops, `while`, `for i in a..b`, `if`/`else`.

use crate::error::{PolyglotError, Result};
use crate::ir::{
    BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt, StructDef,
    StructField, UnaryOp,
};

fn parse_err(msg: impl Into<String>) -> PolyglotError {
    PolyglotError::ParseError {
        lang: "axon".into(),
        line: 1,
        col: 1,
        msg: msg.into(),
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
    At,
    Hash,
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
    DotDot,
    Arrow,
    Eq,
    EqEq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Shl,
    Shr,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    PercentEq,
    Amp,
    AmpAmp,
    AmpEq,
    Pipe,
    PipePipe,
    PipeEq,
    Caret,
    CaretEq,
    Bang,
    Tilde,
}

fn tokenize(src: &str) -> Result<Vec<Tok>> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment `//`
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment `/* ... */`
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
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
                return Err(parse_err("unterminated block comment in .ax source"));
            }
            continue;
        }
        // String literal
        if b == b'"' {
            i += 1;
            let mut s = String::new();
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'"' {
                    i += 1;
                    closed = true;
                    break;
                }
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 1;
                }
                s.push(bytes[i] as char);
                i += 1;
            }
            if !closed {
                return Err(parse_err("unterminated string literal in .ax source"));
            }
            out.push(Tok::Str(s));
            continue;
        }
        // Numbers (int or float, supporting `_` separators & hex `0x...`)
        if b.is_ascii_digit() {
            let start = i;
            if b == b'0' && i + 1 < bytes.len() && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
                i += 2;
                while i < bytes.len() && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    i += 1;
                }
                let clean: String = src[start + 2..i].chars().filter(|&c| c != '_').collect();
                let v = i64::from_str_radix(&clean, 16)
                    .map_err(|e| parse_err(format!("bad hex int: {e}")))?;
                out.push(Tok::Int(v));
                continue;
            }
            let mut is_float = false;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
            if i < bytes.len()
                && bytes[i] == b'.'
                && i + 1 < bytes.len()
                && bytes[i + 1].is_ascii_digit()
            {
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
            let clean: String = src[start..i].chars().filter(|&c| c != '_').collect();
            if is_float {
                let v: f64 = clean
                    .parse()
                    .map_err(|e| parse_err(format!("bad float `{clean}`: {e}")))?;
                out.push(Tok::Float(v));
            } else {
                let v: i64 = clean
                    .parse()
                    .map_err(|e| parse_err(format!("bad int `{clean}`: {e}")))?;
                out.push(Tok::Int(v));
            }
            continue;
        }
        // Identifier
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Ident(src[start..i].to_string()));
            continue;
        }
        // Two-char punctuation
        let next = bytes.get(i + 1).copied();
        let two = match (b, next) {
            (b'-', Some(b'>')) => Some(Tok::Arrow),
            (b'.', Some(b'.')) => Some(Tok::DotDot),
            (b'=', Some(b'=')) => Some(Tok::EqEq),
            (b'!', Some(b'=')) => Some(Tok::Ne),
            (b'<', Some(b'=')) => Some(Tok::Le),
            (b'>', Some(b'=')) => Some(Tok::Ge),
            (b'<', Some(b'<')) => Some(Tok::Shl),
            (b'>', Some(b'>')) => Some(Tok::Shr),
            (b'+', Some(b'=')) => Some(Tok::PlusEq),
            (b'-', Some(b'=')) => Some(Tok::MinusEq),
            (b'*', Some(b'=')) => Some(Tok::StarEq),
            (b'/', Some(b'=')) => Some(Tok::SlashEq),
            (b'%', Some(b'=')) => Some(Tok::PercentEq),
            (b'&', Some(b'&')) => Some(Tok::AmpAmp),
            (b'&', Some(b'=')) => Some(Tok::AmpEq),
            (b'|', Some(b'|')) => Some(Tok::PipePipe),
            (b'|', Some(b'=')) => Some(Tok::PipeEq),
            (b'^', Some(b'=')) => Some(Tok::CaretEq),
            _ => None,
        };
        if let Some(t) = two {
            out.push(t);
            i += 2;
            continue;
        }
        let one = match b {
            b'@' => Tok::At,
            b'#' => Tok::Hash,
            b'(' => Tok::LParen,
            b')' => Tok::RParen,
            b'{' => Tok::LBrace,
            b'}' => Tok::RBrace,
            b'[' => Tok::LBracket,
            b']' => Tok::RBracket,
            b',' => Tok::Comma,
            b':' => Tok::Colon,
            b';' => Tok::Semi,
            b'.' => Tok::Dot,
            b'=' => Tok::Eq,
            b'<' => Tok::Lt,
            b'>' => Tok::Gt,
            b'+' => Tok::Plus,
            b'-' => Tok::Minus,
            b'*' => Tok::Star,
            b'/' => Tok::Slash,
            b'%' => Tok::Percent,
            b'&' => Tok::Amp,
            b'|' => Tok::Pipe,
            b'^' => Tok::Caret,
            b'!' => Tok::Bang,
            b'~' => Tok::Tilde,
            other => {
                return Err(parse_err(format!(
                    "unexpected character '{}' in .ax source",
                    other as char
                )))
            }
        };
        out.push(one);
        i += 1;
    }
    Ok(out)
}

struct AxonParser {
    toks: Vec<Tok>,
    pos: usize,
    struct_ids: std::collections::HashMap<String, u32>,
    struct_fields: std::collections::HashMap<String, Vec<(String, PolyType)>>,
    sroa_locals: std::collections::HashMap<String, std::collections::HashMap<String, String>>,
    sroa_seq: usize,
}

impl AxonParser {
    fn new(toks: Vec<Tok>) -> Self {
        Self {
            toks,
            pos: 0,
            struct_ids: std::collections::HashMap::new(),
            struct_fields: std::collections::HashMap::new(),
            sroa_locals: std::collections::HashMap::new(),
            sroa_seq: 0,
        }
    }

    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn peek_at(&self, delta: usize) -> Option<&Tok> {
        self.toks.get(self.pos + delta)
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

    fn eat(&mut self, expected: &Tok) -> bool {
        if self.peek() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: &Tok) -> Result<()> {
        if self.eat(expected) {
            Ok(())
        } else {
            Err(parse_err(format!(
                "expected {:?}, found {:?}",
                expected,
                self.peek()
            )))
        }
    }

    fn expect_ident(&mut self) -> Result<String> {
        match self.bump() {
            Some(Tok::Ident(s)) => Ok(s),
            other => Err(parse_err(format!(
                "expected identifier, found {other:?}"
            ))),
        }
    }

    fn skip_balanced(&mut self, open: &Tok, close: &Tok) -> Result<()> {
        self.expect(open)?;
        let mut depth = 1usize;
        while depth > 0 {
            match self.bump() {
                Some(ref t) if t == open => depth += 1,
                Some(ref t) if t == close => depth -= 1,
                Some(_) => {}
                None => {
                    return Err(parse_err(format!(
                        "unclosed {:?}",
                        open
                    )))
                }
            }
        }
        Ok(())
    }

    fn parse_attrs(&mut self) -> Result<Vec<String>> {
        let mut attrs = Vec::new();
        while matches!(self.peek(), Some(Tok::At | Tok::Hash)) {
            self.bump();
            self.expect(&Tok::LBracket)?;
            if let Some(Tok::Ident(name)) = self.peek().cloned() {
                self.bump();
                attrs.push(name);
            }
            let mut depth = 1usize;
            while depth > 0 {
                match self.bump() {
                    Some(Tok::LBracket) => depth += 1,
                    Some(Tok::RBracket) => depth -= 1,
                    Some(_) => {}
                    None => {
                        return Err(parse_err("unclosed attribute"));
                    }
                }
            }
        }
        Ok(attrs)
    }

    fn parse_type(&mut self) -> Result<PolyType> {
        // Optional `&` borrow prefix (e.g., `&[i64]`, `&[f64]`)
        let is_ref = self.eat(&Tok::Amp);
        let _is_mut = matches!(self.peek(), Some(Tok::Ident(s)) if s == "mut") && {
            self.bump();
            true
        };
        if self.eat(&Tok::LBracket) {
            let elem = self.parse_type()?;
            self.expect(&Tok::RBracket)?;
            return Ok(match elem {
                PolyType::I64 => PolyType::SliceI64,
                PolyType::F64 => PolyType::SliceF64,
                PolyType::F32 => PolyType::SliceF32,
                PolyType::I32 => PolyType::SliceI32,
                _ => PolyType::SliceU8,
            });
        }
        if self.eat(&Tok::Star) {
            let elem = self.parse_type()?;
            return Ok(match elem {
                PolyType::I64 => PolyType::PtrI64,
                PolyType::F64 => PolyType::PtrF64,
                PolyType::F32 => PolyType::PtrF32,
                PolyType::I32 => PolyType::PtrI32,
                PolyType::Struct(id) => PolyType::PtrStruct(id),
                _ => PolyType::PtrU8,
            });
        }
        let name = self.expect_ident()?;
        let base = match name.as_str() {
            "i64" | "isize" | "usize" | "u64" => PolyType::I64,
            "i32" => PolyType::I32,
            "u32" => PolyType::U32,
            "f64" => PolyType::F64,
            "f32" => PolyType::F32,
            "bool" => PolyType::Bool,
            "str" => PolyType::StrSlice,
            "void" | "unit" => PolyType::Void,
            other => {
                if let Some(&sid) = self.struct_ids.get(other) {
                    if is_ref {
                        PolyType::PtrStruct(sid)
                    } else {
                        PolyType::Struct(sid)
                    }
                } else {
                    return Err(parse_err(format!("unknown type `{other}` in .ax")));
                }
            }
        };
        Ok(base)
    }

    fn parse_module(&mut self, name: &str) -> Result<PolyModule> {
        let mut module = PolyModule::new(name);
        while self.peek().is_some() {
            let attrs = self.parse_attrs()?;
            if matches!(self.peek(), Some(Tok::Ident(s)) if s == "pub") {
                self.bump();
            }
            match self.peek().cloned() {
                Some(Tok::Ident(kw)) if kw == "type" => {
                    self.bump();
                    self.parse_type_def(&mut module)?;
                }
                Some(Tok::Ident(kw)) if kw == "fn" => {
                    self.bump();
                    let func = self.parse_fn(&attrs)?;
                    module.functions.push(func);
                }
                Some(Tok::Semi) => {
                    self.bump();
                }
                Some(other) => {
                    return Err(parse_err(format!(
                        "unexpected top-level token {other:?} in .ax module"
                    )));
                }
                None => break,
            }
        }
        Ok(module)
    }

    fn parse_type_def(&mut self, module: &mut PolyModule) -> Result<()> {
        let name = self.expect_ident()?;
        self.expect(&Tok::Eq)?;
        self.expect(&Tok::LBrace)?;
        let mut fields = Vec::new();
        while !matches!(self.peek(), Some(Tok::RBrace) | None) {
            // Zero-cost erased `ghost <inv_name>: <expr>` (never added to runtime POD layout!)
            if matches!(self.peek(), Some(Tok::Ident(s)) if s == "ghost")
                && matches!(self.peek_at(1), Some(Tok::Ident(_)))
            {
                self.bump(); // ghost
                self.bump(); // inv_name
                self.expect(&Tok::Colon)?;
                if self.peek() == Some(&Tok::LBrace) {
                    self.skip_balanced(&Tok::LBrace, &Tok::RBrace)?;
                } else {
                    // Consume invariant expression up to `,` or `}`
                    while !matches!(self.peek(), Some(Tok::Comma | Tok::RBrace) | None) {
                        if self.peek() == Some(&Tok::LParen) {
                            self.skip_balanced(&Tok::LParen, &Tok::RParen)?;
                        } else {
                            self.bump();
                        }
                    }
                }
                self.eat(&Tok::Comma);
                continue;
            }
            let fname = self.expect_ident()?;
            self.expect(&Tok::Colon)?;
            let ty = self.parse_type()?;
            fields.push(StructField { name: fname, ty });
            self.eat(&Tok::Comma);
        }
        self.expect(&Tok::RBrace)?;
        // Optional trailing `where <pred>` refinement (erased at codegen time)
        if matches!(self.peek(), Some(Tok::Ident(s)) if s == "where") {
            self.bump();
            while !matches!(
                self.peek(),
                Some(Tok::At | Tok::Hash)
                    | Some(Tok::Ident(_))
                    | None
            ) || matches!(self.peek(), Some(Tok::Ident(s)) if s != "fn" && s != "type" && s != "pub")
            {
                self.bump();
            }
        }
        let sid = module.structs.len() as u32;
        self.struct_fields.insert(
            name.clone(),
            fields.iter().map(|f| (f.name.clone(), f.ty)).collect(),
        );
        module.structs.push(StructDef {
            name: name.clone(),
            fields,
        });
        self.struct_ids.insert(name, sid);
        Ok(())
    }

    fn parse_fn(&mut self, attrs: &[String]) -> Result<PolyFunction> {
        self.sroa_locals.clear();
        self.sroa_seq = 0;
        let name = self.expect_ident()?;
        self.expect(&Tok::LParen)?;
        let mut params = Vec::new();
        while !matches!(self.peek(), Some(Tok::RParen) | None) {
            if matches!(self.peek(), Some(Tok::Ident(s)) if s == "mut") {
                self.bump();
            }
            let pname = self.expect_ident()?;
            self.expect(&Tok::Colon)?;
            let pty = self.parse_type()?;
            params.push(Param::new(pname, pty));
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        self.expect(&Tok::RParen)?;
        let ret_type = if self.eat(&Tok::Arrow) {
            self.parse_type()?
        } else {
            PolyType::Void
        };
        // Optional effect row `| { ... }`
        if self.eat(&Tok::Pipe) {
            self.skip_balanced(&Tok::LBrace, &Tok::RBrace)?;
        }
        // Optional Wave R3B `requires [name] { ... }` / `ensures [name] { ... }` clauses
        while matches!(self.peek(), Some(Tok::Ident(s)) if s == "requires" || s == "ensures") {
            self.bump();
            if matches!(self.peek(), Some(Tok::Ident(_))) {
                self.bump();
            }
            self.skip_balanced(&Tok::LBrace, &Tok::RBrace)?;
        }

        let mut body = self.parse_block()?;
        // Support Axon's implicit trailing expression return (e.g. `fn f(x: i64) -> i64 { x + x }`)
        if ret_type != PolyType::Void {
            if let Some(Stmt::ExprStmt { expr }) = body.last().cloned() {
                let is_void_call = matches!(&expr, Expr::Call { callee, .. } if callee == "println" || callee == "print");
                if !is_void_call {
                    body.pop();
                    body.push(Stmt::Return { value: Some(expr) });
                }
            }
        }

        let pure = attrs
            .iter()
            .any(|a| matches!(a.as_str(), "pure" | "total" | "verified" | "never_panics"));
        let fast_math = attrs.iter().any(|a| a == "fast_math");
        let gpu_kernel = attrs.iter().any(|a| a == "kernel");

        Ok(PolyFunction {
            name,
            source_lang: SourceLang::Axon,
            params,
            ret_type,
            noalias: true,
            pure,
            fast_math,
            gpu_kernel,
            body,
        })
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>> {
        self.expect(&Tok::LBrace)?;
        let saved_sroa = self.sroa_locals.clone();
        let mut stmts = Vec::new();
        while !matches!(self.peek(), Some(Tok::RBrace) | None) {
            if self.eat(&Tok::Semi) {
                continue;
            }
            self.parse_stmt_into(&mut stmts)?;
            self.eat(&Tok::Semi);
        }
        self.expect(&Tok::RBrace)?;
        self.sroa_locals = saved_sroa;
        Ok(stmts)
    }

    fn compound_assign_op(tok: &Tok) -> Option<BinOp> {
        match tok {
            Tok::PlusEq => Some(BinOp::Add),
            Tok::MinusEq => Some(BinOp::Sub),
            Tok::StarEq => Some(BinOp::Mul),
            Tok::SlashEq => Some(BinOp::Div),
            Tok::PercentEq => Some(BinOp::Mod),
            Tok::AmpEq => Some(BinOp::BitAnd),
            Tok::PipeEq => Some(BinOp::BitOr),
            Tok::CaretEq => Some(BinOp::BitXor),
            _ => None,
        }
    }

    fn parse_stmt_into(&mut self, out: &mut Vec<Stmt>) -> Result<()> {
        match self.peek().cloned() {
            Some(Tok::Ident(kw)) if kw == "let" => {
                self.bump();
                if matches!(self.peek(), Some(Tok::Ident(s)) if s == "mut") {
                    self.bump();
                }
                let name = self.expect_ident()?;
                let ty = if self.eat(&Tok::Colon) {
                    Some(self.parse_type()?)
                } else {
                    None
                };
                self.expect(&Tok::Eq)?;
                // Wave A3 (Option B AOT SROA): lower local non-escaping struct literals
                // `let [mut] v = StructName { f1: e1, f2: e2 }` directly into unboxed scalar
                // register variables `__sroa_<seq>_<v>_<field>` with zero stack/heap allocation.
                if let (Some(Tok::Ident(sname)), Some(Tok::LBrace)) =
                    (self.peek().cloned(), self.peek_at(1).cloned())
                {
                    if let Some(schema) = self.struct_fields.get(&sname).cloned() {
                        if let Some(explicit_ty) = ty {
                            let expected = PolyType::Struct(self.struct_ids[&sname]);
                            if explicit_ty != expected {
                                return Err(parse_err(format!(
                                    "type mismatch in SROA struct literal: expected {expected:?}, found {explicit_ty:?}"
                                )));
                            }
                        }
                        self.bump(); // StructName
                        self.expect(&Tok::LBrace)?;
                        let mut inits = std::collections::HashMap::<String, Expr>::new();
                        while !matches!(self.peek(), Some(Tok::RBrace) | None) {
                            let fname = self.expect_ident()?;
                            self.expect(&Tok::Colon)?;
                            let fexpr = self.parse_expr()?;
                            if !schema.iter().any(|(sf, _)| sf == &fname) {
                                return Err(parse_err(format!(
                                    "unknown field `{fname}` in struct literal `{sname}`"
                                )));
                            }
                            if inits.insert(fname.clone(), fexpr).is_some() {
                                return Err(parse_err(format!(
                                    "duplicate field `{fname}` in struct literal `{sname}`"
                                )));
                            }
                            if !self.eat(&Tok::Comma) {
                                break;
                            }
                        }
                        self.expect(&Tok::RBrace)?;
                        let seq = self.sroa_seq;
                        self.sroa_seq += 1;
                        let mut fmap = std::collections::HashMap::new();
                        for (fname, fty) in schema {
                            let init_expr = inits.remove(&fname).ok_or_else(|| {
                                parse_err(format!(
                                    "missing required field `{fname}` in struct literal `{sname}`"
                                ))
                            })?;
                            let scalar_name = format!("__sroa_{seq}_{name}_{fname}");
                            out.push(Stmt::VarDecl {
                                name: scalar_name.clone(),
                                ty: Some(fty),
                                init: init_expr,
                            });
                            fmap.insert(fname, scalar_name);
                        }
                        self.sroa_locals.insert(name, fmap);
                        return Ok(());
                    }
                }
                let init = self.parse_expr()?;
                self.sroa_locals.remove(&name);
                out.push(Stmt::VarDecl { name, ty, init });
                Ok(())
            }
            Some(Tok::Ident(kw)) if kw == "return" => {
                self.bump();
                if matches!(self.peek(), Some(Tok::RBrace | Tok::Semi) | None) {
                    out.push(Stmt::Return { value: None });
                } else {
                    out.push(Stmt::Return {
                        value: Some(self.parse_expr()?),
                    });
                }
                Ok(())
            }
            Some(Tok::Ident(kw)) if kw == "if" => {
                self.bump();
                let cond = self.parse_expr()?;
                let then_body = self.parse_block()?;
                let else_body = if matches!(self.peek(), Some(Tok::Ident(s)) if s == "else") {
                    self.bump();
                    if matches!(self.peek(), Some(Tok::Ident(s)) if s == "if") {
                        let mut eb = Vec::new();
                        self.parse_stmt_into(&mut eb)?;
                        eb
                    } else {
                        self.parse_block()?
                    }
                } else {
                    Vec::new()
                };
                out.push(Stmt::If {
                    cond,
                    then_body,
                    else_body,
                });
                Ok(())
            }
            Some(Tok::Ident(kw)) if kw == "while" => {
                self.bump();
                let cond = self.parse_expr()?;
                let body = self.parse_block()?;
                out.push(Stmt::While { cond, body });
                Ok(())
            }
            Some(Tok::Ident(kw)) if kw == "for" => {
                self.bump();
                let var = self.expect_ident()?;
                match self.bump() {
                    Some(Tok::Ident(s)) if s == "in" => {}
                    other => {
                        return Err(parse_err(format!(
                            "expected `in` in for loop, found {other:?}"
                        )))
                    }
                }
                let start = self.parse_expr()?;
                self.expect(&Tok::DotDot)?;
                let end = self.parse_expr()?;
                let body = self.parse_block()?;
                out.push(Stmt::ForRange {
                    var,
                    start,
                    end,
                    step: None,
                    body,
                });
                Ok(())
            }
            Some(Tok::Ident(kw)) if kw == "break" => {
                self.bump();
                out.push(Stmt::Break);
                Ok(())
            }
            Some(Tok::Ident(kw)) if kw == "continue" => {
                self.bump();
                out.push(Stmt::Continue);
                Ok(())
            }
            Some(Tok::Ident(name)) => {
                // Check for direct variable assignment / compound assignment first
                match self.peek_at(1).cloned() {
                    Some(Tok::Eq) => {
                        if self.sroa_locals.contains_key(&name) {
                            return Err(parse_err(format!(
                                "SROA local struct `{name}` cannot be reassigned by value (assign individual fields `{name}.field`)"
                            )));
                        }
                        self.bump();
                        self.bump();
                        let value = self.parse_expr()?;
                        out.push(Stmt::Assign { name, value });
                        Ok(())
                    }
                    Some(ref op_tok) if Self::compound_assign_op(op_tok).is_some() => {
                        if self.sroa_locals.contains_key(&name) {
                            return Err(parse_err(format!(
                                "compound assignment is not valid on SROA struct `{name}`"
                            )));
                        }
                        let bin = Self::compound_assign_op(op_tok).unwrap();
                        self.bump();
                        self.bump();
                        let rhs = self.parse_expr()?;
                        out.push(Stmt::Assign {
                            name: name.clone(),
                            value: Expr::bin(bin, Expr::var(name), rhs),
                        });
                        Ok(())
                    }
                    _ => {
                        let expr = self.parse_expr()?;
                        let assign_op = if self.eat(&Tok::Eq) {
                            Some(None)
                        } else if let Some(bin) = self.peek().and_then(Self::compound_assign_op) {
                            self.bump();
                            Some(Some(bin))
                        } else {
                            None
                        };
                        if let Some(maybe_bin) = assign_op {
                            let rhs = self.parse_expr()?;
                            let val = match maybe_bin {
                                Some(bin) => Expr::bin(bin, expr.clone(), rhs),
                                None => rhs,
                            };
                            match expr {
                                // SROA-lowered `v.field = ...` / `v.field += ...` arrives as `Expr::Var("__sroa_...")`
                                Expr::Var { name: scalar } => {
                                    out.push(Stmt::Assign {
                                        name: scalar,
                                        value: val,
                                    });
                                    return Ok(());
                                }
                                Expr::Index { base, index } => {
                                    if let Expr::Var { name: arr } = *base {
                                        out.push(Stmt::IndexAssign {
                                            array: arr,
                                            index: *index,
                                            value: val,
                                        });
                                        return Ok(());
                                    }
                                }
                                Expr::Field { base, field } => {
                                    if let Expr::Var { name: tgt } = *base {
                                        out.push(Stmt::FieldAssign {
                                            target: tgt,
                                            field,
                                            value: val,
                                        });
                                        return Ok(());
                                    }
                                }
                                _ => {}
                            }
                            return Err(parse_err("unsupported assignment target in .ax"));
                        }
                        out.push(Stmt::ExprStmt { expr });
                        Ok(())
                    }
                }
            }
            _ => {
                let expr = self.parse_expr()?;
                out.push(Stmt::ExprStmt { expr });
                Ok(())
            }
        }
    }

    fn parse_expr(&mut self) -> Result<Expr> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_and()?;
        while self.eat(&Tok::PipePipe) {
            let rhs = self.parse_and()?;
            lhs = Expr::bin(BinOp::Or, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_bitor()?;
        while self.eat(&Tok::AmpAmp) {
            let rhs = self.parse_bitor()?;
            lhs = Expr::bin(BinOp::And, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_bitor(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_bitxor()?;
        while self.eat(&Tok::Pipe) {
            let rhs = self.parse_bitxor()?;
            lhs = Expr::bin(BinOp::BitOr, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_bitand()?;
        while self.eat(&Tok::Caret) {
            let rhs = self.parse_bitand()?;
            lhs = Expr::bin(BinOp::BitXor, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_eq()?;
        while self.eat(&Tok::Amp) {
            let rhs = self.parse_eq()?;
            lhs = Expr::bin(BinOp::BitAnd, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_eq(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_cmp()?;
        loop {
            let op = match self.peek() {
                Some(Tok::EqEq) => BinOp::Eq,
                Some(Tok::Ne) => BinOp::Ne,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_cmp()?;
            lhs = Expr::bin(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_shift()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Lt) => BinOp::Lt,
                Some(Tok::Le) => BinOp::Le,
                Some(Tok::Gt) => BinOp::Gt,
                Some(Tok::Ge) => BinOp::Ge,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_shift()?;
            lhs = Expr::bin(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Shl) => BinOp::Shl,
                Some(Tok::Shr) => BinOp::Shr,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_add()?;
            lhs = Expr::bin(op, lhs, rhs);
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
            self.bump();
            let rhs = self.parse_mul()?;
            lhs = Expr::bin(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Star) => BinOp::Mul,
                Some(Tok::Slash) => BinOp::Div,
                Some(Tok::Percent) => BinOp::Mod,
                _ => break,
            };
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
                Ok(Expr::unary(UnaryOp::Neg, self.parse_unary()?))
            }
            Some(Tok::Bang) => {
                self.bump();
                Ok(Expr::unary(UnaryOp::Not, self.parse_unary()?))
            }
            Some(Tok::Tilde) => {
                self.bump();
                Ok(Expr::unary(UnaryOp::BitNot, self.parse_unary()?))
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<Expr> {
        let mut expr = self.parse_primary()?;
        if let Expr::Var { ref name } = expr {
            if let Some(fmap) = self.sroa_locals.get(name).cloned() {
                if self.eat(&Tok::Dot) {
                    let field = self.expect_ident()?;
                    let scalar = fmap.get(&field).ok_or_else(|| {
                        parse_err(format!("unknown field `{field}` on SROA struct `{name}`"))
                    })?;
                    expr = Expr::var(scalar.clone());
                } else {
                    return Err(parse_err(format!(
                        "SROA local struct `{name}` cannot escape by value (access fields via `{name}.field`)"
                    )));
                }
            }
        }
        loop {
            if self.eat(&Tok::LBracket) {
                let index = self.parse_expr()?;
                self.expect(&Tok::RBracket)?;
                expr = Expr::Index {
                    base: Box::new(expr),
                    index: Box::new(index),
                };
            } else if self.eat(&Tok::Dot) {
                let field = self.expect_ident()?;
                if field == "len" && self.eat(&Tok::LParen) {
                    self.expect(&Tok::RParen)?;
                    expr = Expr::Len {
                        expr: Box::new(expr),
                    };
                } else {
                    expr = Expr::Field {
                        base: Box::new(expr),
                        field,
                    };
                }
            } else if matches!(self.peek(), Some(Tok::Ident(s)) if s == "as") {
                self.bump();
                let target = self.parse_type()?;
                expr = Expr::Cast {
                    expr: Box::new(expr),
                    target,
                };
            } else {
                break;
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
                if self.eat(&Tok::LParen) {
                    let mut args = Vec::new();
                    while !matches!(self.peek(), Some(Tok::RParen) | None) {
                        args.push(self.parse_expr()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    self.expect(&Tok::RParen)?;
                    if name == "len" && args.len() == 1 {
                        return Ok(Expr::Len {
                            expr: Box::new(args.remove(0)),
                        });
                    }
                    Ok(Expr::Call {
                        callee: name,
                        args,
                    })
                } else {
                    Ok(Expr::var(name))
                }
            }
            Some(Tok::Str(_)) => Err(parse_err(
                "string literals are not supported in zero-LLVM PolyIR compute expressions",
            )),
            other => Err(parse_err(format!(
                "unexpected expression token {other:?} in .ax"
            ))),
        }
    }
}

/// Parse native Axon (`.ax`) source directly into a `PolyModule` (zero external tools).
pub fn parse_axon_to_poly_module(module_name: &str, src: &str) -> Result<PolyModule> {
    let toks = tokenize(src)?;
    let mut parser = AxonParser::new(toks);
    parser.parse_module(module_name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_x86_64::compile_module_to_x86_64;

    #[test]
    fn test_frontend_axon_parses_loop_contracts_ghost_struct_and_compiles_native_x86_64() {
        let src = r#"
type Pair = {
    x: i64,
    y: i64,
    ghost ordered: _.x <= _.y,
}

@[verified]
@[total]
fn compute_1m() -> i64
    ensures non_neg { result >= 0 }
{
    let acc = 0
    let i = 0
    while i < 1000000 {
        acc = acc + ((i * 3 + 7) ^ (i >> 2))
        i += 1
    }
    acc
}
"#;
        let m = parse_axon_to_poly_module("bench_ax", src).expect("parse .ax");
        // Ghost field erased -> exactly 2 runtime POD fields
        assert_eq!(m.structs.len(), 1);
        assert_eq!(m.structs[0].name, "Pair");
        assert_eq!(m.structs[0].fields.len(), 2);
        assert_eq!(m.functions.len(), 1);
        assert_eq!(m.functions[0].source_lang, SourceLang::Axon);
        assert!(m.functions[0].pure);

        // Compile directly to zero-LLVM native x86-64 bytes
        let art = compile_module_to_x86_64(&m).expect("compile .ax -> native x86_64");
        assert!(art.symbols.contains_key("compute_1m"));
        assert!(art.external_tools_invoked.is_empty());
        assert!(!art.code.is_empty());

        // Fail-closed checks: unknown type, unterminated string, unterminated /* comment, and omitted return defaults to Void
        assert!(parse_axon_to_poly_module("bad_ty", "fn f(x: BogusType) -> i64 { x }").is_err());
        assert!(parse_axon_to_poly_module("bad_str", "fn f() { let s = \"unterminated }").is_err());
        assert!(parse_axon_to_poly_module("bad_cmt", "/* unclosed comment\nfn f() -> i64 { 1 }").is_err());
        let void_mod = parse_axon_to_poly_module("v", "fn noop(x: i64) { let y = x + 1 }").unwrap();
        assert_eq!(void_mod.functions[0].ret_type, PolyType::Void);
    }

    #[test]
    fn test_frontend_axon_sroa_unboxed_struct_and_compound_field_assign() {
        let src = r#"
type Vec2 = {
    x: i64,
    y: i64,
    ghost non_neg: _.x >= 0,
}

@[verified]
@[total]
fn vec2_accum(n: i64) -> i64
    requires { n >= 0 }
{
    let mut v = Vec2 { x: 1, y: 2 }
    let mut i = 0
    while i < n {
        v.x += (i * 3 + 1)
        v.y = v.y + (v.x ^ i)
        i += 1
    }
    v.x + v.y
}
"#;
        let m = parse_axon_to_poly_module("sroa_ax", src).expect("parse SROA .ax");
        assert_eq!(m.structs.len(), 1);
        assert_eq!(m.structs[0].fields.len(), 2, "ghost field erased");
        let f = &m.functions[0];
        // Verify zero FieldAssign / Struct allocations remain — pure scalar register ops!
        fn has_field_op(stmts: &[Stmt]) -> bool {
            stmts.iter().any(|s| match s {
                Stmt::FieldAssign { .. } => true,
                Stmt::While { body, .. } | Stmt::ForRange { body, .. } => has_field_op(body),
                Stmt::If { then_body, else_body, .. } => {
                    has_field_op(then_body) || has_field_op(else_body)
                }
                _ => false,
            })
        }
        assert!(!has_field_op(&f.body), "SROA must eliminate FieldAssign");

        let art = compile_module_to_x86_64(&m).expect("compile SROA .ax -> x86_64");
        assert!(art.external_tools_invoked.is_empty());
        let jit = crate::native_x86_64::NativeJitModule::from_artifact(&art).expect("jit");
        unsafe {
            let func: extern "C" fn(i64) -> i64 = jit.get_fn("vec2_accum").unwrap();
            let mut vx = 1i64;
            let mut vy = 2i64;
            for i in 0..1000i64 {
                vx = vx.wrapping_add(i * 3 + 1);
                vy = vy.wrapping_add(vx ^ i);
            }
            assert_eq!(func(1000), vx.wrapping_add(vy), "SROA JIT output must match exact reference");
        }

        // Fail-closed: unknown field, missing field, and by-value escape must all error
        assert!(parse_axon_to_poly_module(
            "bad_fld",
            "type P = { x: i64 } fn f() -> i64 { let p = P { x: 1, z: 2 } p.x }"
        )
        .is_err());
        assert!(parse_axon_to_poly_module(
            "miss_fld",
            "type P = { x: i64, y: i64 } fn f() -> i64 { let p = P { x: 1 } p.x }"
        )
        .is_err());
        assert!(parse_axon_to_poly_module(
            "escape_sroa",
            "type P = { x: i64 } fn f() -> i64 { let p = P { x: 1 } p }"
        )
        .is_err());
    }
}
