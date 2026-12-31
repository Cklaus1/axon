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
    BinOp, Expr, ExternDecl, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt,
    StructDef, StructField, UnaryOp,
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
    ColonColon,
    Semi,
    Dot,
    DotDot,
    Arrow,
    FatArrow,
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
    Question,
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
                    let esc = match bytes[i] {
                        b'n' => '\n',
                        b't' => '\t',
                        b'r' => '\r',
                        b'0' => '\0',
                        b'\\' => '\\',
                        b'"' => '"',
                        other => other as char,
                    };
                    s.push(esc);
                    i += 1;
                    continue;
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
            (b':', Some(b':')) => Some(Tok::ColonColon),
            (b'-', Some(b'>')) => Some(Tok::Arrow),
            (b'=', Some(b'>')) => Some(Tok::FatArrow),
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
            b'?' => Tok::Question,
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

/// Wave B1 (Option A): Per-function static slice bounds-elision audit report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AxonBoundsReport {
    pub fn_name: String,
    pub slice_params: Vec<String>,
    pub loops_checked: usize,
    pub bounds_elided_loops: usize,
    pub guarded_loops: usize,
    pub proved_facts: Vec<String>,
    /// Wave B4 (Option D): true when `@[abba]` or `@[self_opt]` is attached to this function.
    pub abba_opt: bool,
}

#[derive(Debug, Clone)]
struct GenericFnTemplate {
    attrs: Vec<String>,
    type_params: Vec<String>,
    /// Token slice starting at `(` through the matching closing `}` of the body.
    rest_toks: Vec<Tok>,
}

struct AxonParser {
    toks: Vec<Tok>,
    pos: usize,
    struct_ids: std::collections::HashMap<String, u32>,
    struct_fields: std::collections::HashMap<String, Vec<(String, PolyType)>>,
    /// Wave E1: unboxed C-like `enum Name { A, B, ... }` types & variant integer tags.
    enum_names: std::collections::HashSet<String>,
    enum_variants: std::collections::HashMap<String, i64>,
    sroa_locals: std::collections::HashMap<String, std::collections::HashMap<String, String>>,
    sroa_seq: usize,
    /// Wave B3: unboxed local `Option<T>` -> `(tag_var, val_var, inner_ty)`.
    option_locals: std::collections::HashMap<String, (String, String, PolyType)>,
    /// Wave D1: unboxed local `Result<T, E>` -> `(tag_var, ok_var, err_var, ok_ty, err_ty)`.
    result_locals: std::collections::HashMap<String, (String, String, String, PolyType, PolyType)>,
    /// Wave D1: unboxed SROA fixed-size local arrays `[T; N]` -> `(elem_vars, elem_ty)`.
    sroa_arrays: std::collections::HashMap<String, (Vec<String>, PolyType)>,
    slice_len_vars: std::collections::HashMap<String, String>,
    bounds_reports: Vec<AxonBoundsReport>,
    /// Wave B3: generic function templates (`fn f<T>(...)`) & on-demand monomorphizations.
    generic_fns: std::collections::HashMap<String, GenericFnTemplate>,
    monomorphized_fns: Vec<PolyFunction>,
    monomorphized_names: std::collections::HashSet<String>,
    mono_depth: usize,
}

impl AxonParser {
    fn new(toks: Vec<Tok>) -> Self {
        Self {
            toks,
            pos: 0,
            struct_ids: std::collections::HashMap::new(),
            struct_fields: std::collections::HashMap::new(),
            enum_names: std::collections::HashSet::new(),
            enum_variants: std::collections::HashMap::new(),
            sroa_locals: std::collections::HashMap::new(),
            sroa_seq: 0,
            option_locals: std::collections::HashMap::new(),
            result_locals: std::collections::HashMap::new(),
            sroa_arrays: std::collections::HashMap::new(),
            slice_len_vars: std::collections::HashMap::new(),
            bounds_reports: Vec::new(),
            generic_fns: std::collections::HashMap::new(),
            monomorphized_fns: Vec::new(),
            monomorphized_names: std::collections::HashSet::new(),
            mono_depth: 0,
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
                } else if self.enum_names.contains(other) {
                    PolyType::I64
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
                Some(Tok::Ident(kw)) if kw == "enum" => {
                    self.bump();
                    self.parse_enum_def()?;
                }
                Some(Tok::Ident(kw)) if kw == "extern" => {
                    self.bump();
                    let ext = self.parse_extern_fn(&attrs)?;
                    module.externs.push(ext);
                }
                Some(Tok::Ident(kw)) if kw == "fn" => {
                    self.bump();
                    if let Some(func) = self.parse_fn_or_generic(&attrs)? {
                        module.functions.push(func);
                    }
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
        module.functions.extend(std::mem::take(&mut self.monomorphized_fns));
        Ok(module)
    }

    fn parse_extern_fn(&mut self, attrs: &[String]) -> Result<ExternDecl> {
        if let Some(Tok::Str(abi)) = self.peek().cloned() {
            if abi != "C" {
                return Err(parse_err(format!("unsupported extern ABI `{abi}` (expected \"C\")")));
            }
            self.bump();
        }
        match self.bump() {
            Some(Tok::Ident(kw)) if kw == "fn" => {}
            other => {
                return Err(parse_err(format!(
                    "expected `fn` after `extern`, found {other:?}"
                )))
            }
        }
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
        self.eat(&Tok::Semi);
        let pure = attrs
            .iter()
            .any(|a| matches!(a.as_str(), "pure" | "total" | "verified" | "never_panics"));
        Ok(ExternDecl {
            name,
            source_lang: SourceLang::Axon,
            params,
            ret_type,
            pure,
        })
    }

    fn parse_fn_or_generic(&mut self, attrs: &[String]) -> Result<Option<PolyFunction>> {
        // Peek ahead: `ident < ... > (` marks a generic function template.
        if matches!(self.peek(), Some(Tok::Ident(_))) && self.peek_at(1) == Some(&Tok::Lt) {
            let name = self.expect_ident()?;
            self.expect(&Tok::Lt)?;
            let mut type_params = Vec::new();
            while !matches!(self.peek(), Some(Tok::Gt) | None) {
                let tp = self.expect_ident()?;
                // Optional trait bound `: Trait + ...` skipped cleanly
                if self.eat(&Tok::Colon) {
                    while !matches!(self.peek(), Some(Tok::Comma | Tok::Gt) | None) {
                        self.bump();
                    }
                }
                type_params.push(tp);
                if !self.eat(&Tok::Comma) {
                    break;
                }
            }
            self.expect(&Tok::Gt)?;
            if type_params.is_empty() {
                return Err(parse_err(format!("generic fn `{name}` has empty type parameter list")));
            }
            let start = self.pos;
            // Capture tokens from `(` through the matching closing `}` of the body.
            self.skip_balanced(&Tok::LParen, &Tok::RParen)?;
            while !matches!(self.peek(), Some(Tok::LBrace) | None) {
                if self.peek() == Some(&Tok::LParen) {
                    self.skip_balanced(&Tok::LParen, &Tok::RParen)?;
                } else {
                    self.bump();
                }
            }
            self.skip_balanced(&Tok::LBrace, &Tok::RBrace)?;
            let rest_toks = self.toks[start..self.pos].to_vec();
            self.generic_fns.insert(
                name,
                GenericFnTemplate {
                    attrs: attrs.to_vec(),
                    type_params,
                    rest_toks,
                },
            );
            return Ok(None);
        }
        self.parse_fn(attrs).map(Some)
    }

    fn instantiate_generic_fn(&mut self, name: &str, ty_names: &[String]) -> Result<String> {
        let tmpl = self.generic_fns.get(name).cloned().ok_or_else(|| {
            parse_err(format!("unknown generic function `{name}` in turbofish call"))
        })?;
        if tmpl.type_params.len() != ty_names.len() {
            return Err(parse_err(format!(
                "generic function `{name}` expects {} type arg(s), got {}",
                tmpl.type_params.len(),
                ty_names.len()
            )));
        }
        if self.mono_depth >= 8 {
            return Err(parse_err(format!(
                "generic monomorphization depth cap exceeded for `{name}`"
            )));
        }
        let mangled = format!("{name}__{}", ty_names.join("_"));
        if self.monomorphized_names.contains(&mangled) {
            return Ok(mangled);
        }
        self.monomorphized_names.insert(mangled.clone());
        let mut subst = std::collections::HashMap::new();
        for (tp, concrete) in tmpl.type_params.iter().zip(ty_names.iter()) {
            subst.insert(tp.as_str(), concrete.as_str());
        }
        let mut mono_toks = Vec::with_capacity(tmpl.rest_toks.len() + 1);
        mono_toks.push(Tok::Ident(mangled.clone()));
        for tok in &tmpl.rest_toks {
            if let Tok::Ident(id) = tok {
                if let Some(&rep) = subst.get(id.as_str()) {
                    mono_toks.push(Tok::Ident(rep.to_string()));
                    continue;
                }
            }
            mono_toks.push(tok.clone());
        }
        let mut sub = AxonParser::new(mono_toks);
        sub.struct_ids = self.struct_ids.clone();
        sub.struct_fields = self.struct_fields.clone();
        sub.generic_fns = self.generic_fns.clone();
        sub.monomorphized_names = self.monomorphized_names.clone();
        sub.mono_depth = self.mono_depth + 1;
        let func = sub.parse_fn(&tmpl.attrs)?;
        self.monomorphized_names = sub.monomorphized_names;
        self.monomorphized_fns.extend(sub.monomorphized_fns);
        self.monomorphized_fns.push(func);
        self.bounds_reports.extend(sub.bounds_reports);
        Ok(mangled)
    }

    fn parse_enum_def(&mut self) -> Result<()> {
        let ename = self.expect_ident()?;
        self.expect(&Tok::LBrace)?;
        let mut next_tag: i64 = 0;
        while !matches!(self.peek(), Some(Tok::RBrace) | None) {
            let vname = self.expect_ident()?;
            let tag = if self.eat(&Tok::Eq) {
                let neg = self.eat(&Tok::Minus);
                match self.bump() {
                    Some(Tok::Int(v)) => if neg { -v } else { v },
                    other => {
                        return Err(parse_err(format!(
                            "expected integer discriminant in enum `{ename}::{vname}`, found {other:?}"
                        )));
                    }
                }
            } else {
                next_tag
            };
            self.enum_variants.insert(format!("{ename}::{vname}"), tag);
            next_tag = tag.saturating_add(1);
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        self.expect(&Tok::RBrace)?;
        self.enum_names.insert(ename);
        Ok(())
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
        self.option_locals.clear();
        self.result_locals.clear();
        self.sroa_arrays.clear();
        self.slice_len_vars.clear();
        let name = self.expect_ident()?;
        self.expect(&Tok::LParen)?;
        let mut params = Vec::new();
        let mut slice_params = Vec::new();
        while !matches!(self.peek(), Some(Tok::RParen) | None) {
            if matches!(self.peek(), Some(Tok::Ident(s)) if s == "mut") {
                self.bump();
            }
            let pname = self.expect_ident()?;
            self.expect(&Tok::Colon)?;
            let pty = self.parse_type()?;
            // Wave B1: Lower slice params `&[T]` / `&mut [T]` to SysV64/Rust-compatible
            // 2-register `(ptr: Ptr*, __len_<name>: I64)` ABI so native_x86_64 AVX-512/AVX2
            // vectorizers optimize `.ax` slice loops directly.
            let slice_ptr_ty = match pty {
                PolyType::SliceF64 => Some(PolyType::PtrF64),
                PolyType::SliceF32 => Some(PolyType::PtrF32),
                PolyType::SliceI64 => Some(PolyType::PtrI64),
                PolyType::SliceI32 => Some(PolyType::PtrI32),
                PolyType::SliceU8 => Some(PolyType::PtrU8),
                _ => None,
            };
            if let Some(ptr_ty) = slice_ptr_ty {
                let len_name = format!("__len_{pname}");
                params.push(Param::new(pname.clone(), ptr_ty));
                params.push(Param::new(len_name.clone(), PolyType::I64));
                self.slice_len_vars.insert(pname.clone(), len_name);
                slice_params.push(pname);
            } else {
                params.push(Param::new(pname, pty));
            }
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
        // Wave B1: Parse `requires [name] { <expr> }` into actual AST predicates for static
        // slice bounds-elision proofs (while skipping `ensures` clauses safely).
        let mut requires_exprs = Vec::new();
        while matches!(self.peek(), Some(Tok::Ident(s)) if s == "requires" || s == "ensures") {
            let is_req = matches!(self.peek(), Some(Tok::Ident(s)) if s == "requires");
            self.bump();
            if matches!(self.peek(), Some(Tok::Ident(_))) {
                self.bump();
            }
            if is_req {
                self.expect(&Tok::LBrace)?;
                let req_expr = self.parse_expr()?;
                self.eat(&Tok::Semi);
                self.expect(&Tok::RBrace)?;
                requires_exprs.push(req_expr);
            } else {
                self.skip_balanced(&Tok::LBrace, &Tok::RBrace)?;
            }
        }

        let mut body = self.parse_block()?;
        // Support Axon's implicit trailing expression return (including `if c { a } else { b }`)
        if ret_type != PolyType::Void {
            promote_tail_return(&mut body);
        }

        // Static slice bounds-elision & fail-closed hoisted guard pass (Wave B1)
        let mut le_facts: std::collections::BTreeSet<(String, String)> =
            std::collections::BTreeSet::new();
        let mut non_neg_vars: std::collections::BTreeSet<String> =
            std::collections::BTreeSet::new();
        for len_var in self.slice_len_vars.values() {
            non_neg_vars.insert(len_var.clone());
        }
        for req in &requires_exprs {
            extract_bounds_facts(req, &mut le_facts, &mut non_neg_vars);
        }
        // Small transitive closure on `a <= b && b <= c => a <= c`
        loop {
            let mut added = Vec::new();
            for (a, b) in &le_facts {
                for (c, d) in &le_facts {
                    if b == c && a != d && !le_facts.contains(&(a.clone(), d.clone())) {
                        added.push((a.clone(), d.clone()));
                    }
                }
            }
            if added.is_empty() {
                break;
            }
            for pair in added {
                le_facts.insert(pair);
            }
        }
        let abba_opt = attrs.iter().any(|a| a == "abba" || a == "self_opt");
        let mut report = AxonBoundsReport {
            fn_name: name.clone(),
            slice_params,
            loops_checked: 0,
            bounds_elided_loops: 0,
            guarded_loops: 0,
            proved_facts: le_facts
                .iter()
                .map(|(a, b)| format!("{a} <= {b}"))
                .collect(),
            abba_opt,
        };
        if !self.slice_len_vars.is_empty() {
            body = apply_slice_bounds_elision(
                body,
                ret_type,
                &self.slice_len_vars,
                &le_facts,
                &non_neg_vars,
                &mut report,
            );
        }
        self.bounds_reports.push(report);

        let pure = attrs
            .iter()
            .any(|a| matches!(a.as_str(), "pure" | "total" | "verified" | "never_panics"));
        let fast_math = attrs.iter().any(|a| a == "fast_math");
        let gpu_kernel = attrs.iter().any(|a| a == "kernel" || a == "gpu");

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
        let saved_opts = self.option_locals.clone();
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
        self.option_locals = saved_opts;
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
                // Wave B3: unboxed local `Option<T>` via SROA (`let [mut] o: Option<i64> = Some(e) | None`)
                // Wave D1: unboxed local `Result<T, E>` & fixed-size `[T; N]` stack arrays via SROA
                let mut option_inner_ty: Option<PolyType> = None;
                let mut result_tys: Option<(PolyType, PolyType)> = None;
                let mut array_spec: Option<(PolyType, usize)> = None;
                let ty = if self.eat(&Tok::Colon) {
                    if matches!(self.peek(), Some(Tok::Ident(s)) if s == "Option")
                        && self.peek_at(1) == Some(&Tok::Lt)
                    {
                        self.bump(); // Option
                        self.expect(&Tok::Lt)?;
                        let inner = self.parse_type()?;
                        self.expect(&Tok::Gt)?;
                        if !Self::is_scalar_sroa_ty(inner) {
                            return Err(parse_err(format!(
                                "unboxed AOT Option<{inner:?}> only supports scalar primitive types"
                            )));
                        }
                        option_inner_ty = Some(inner);
                        None
                    } else if matches!(self.peek(), Some(Tok::Ident(s)) if s == "Result")
                        && self.peek_at(1) == Some(&Tok::Lt)
                    {
                        self.bump(); // Result
                        self.expect(&Tok::Lt)?;
                        let ok_ty = self.parse_type()?;
                        self.expect(&Tok::Comma)?;
                        let err_ty = self.parse_type()?;
                        self.expect(&Tok::Gt)?;
                        if !Self::is_scalar_sroa_ty(ok_ty) || !Self::is_scalar_sroa_ty(err_ty) {
                            return Err(parse_err(format!(
                                "unboxed AOT Result<{ok_ty:?}, {err_ty:?}> only supports scalar primitive types"
                            )));
                        }
                        result_tys = Some((ok_ty, err_ty));
                        None
                    } else if self.peek() == Some(&Tok::LBracket) {
                        self.bump(); // [
                        let elem_ty = self.parse_type()?;
                        self.expect(&Tok::Semi)?;
                        let n = match self.bump() {
                            Some(Tok::Int(v)) if (1..=16).contains(&v) => v as usize,
                            other => {
                                return Err(parse_err(format!(
                                    "unboxed AOT fixed-size array length must be integer 1..=16, found {other:?}"
                                )));
                            }
                        };
                        self.expect(&Tok::RBracket)?;
                        if !Self::is_scalar_sroa_ty(elem_ty) {
                            return Err(parse_err(format!(
                                "unboxed AOT [{elem_ty:?}; {n}] only supports scalar primitive types"
                            )));
                        }
                        array_spec = Some((elem_ty, n));
                        None
                    } else {
                        Some(self.parse_type()?)
                    }
                } else {
                    None
                };
                self.expect(&Tok::Eq)?;
                if let Some(inner_ty) = option_inner_ty {
                    let (is_some, val_expr) = self.parse_option_rhs(inner_ty)?;
                    let seq = self.sroa_seq;
                    self.sroa_seq += 1;
                    let tag_var = format!("__opt_{seq}_{name}_tag");
                    let val_var = format!("__opt_{seq}_{name}_val");
                    out.push(Stmt::VarDecl {
                        name: tag_var.clone(),
                        ty: Some(PolyType::Bool),
                        init: Expr::bool(is_some),
                    });
                    out.push(Stmt::VarDecl {
                        name: val_var.clone(),
                        ty: Some(inner_ty),
                        init: val_expr,
                    });
                    self.sroa_locals.remove(&name);
                    self.result_locals.remove(&name);
                    self.sroa_arrays.remove(&name);
                    self.option_locals.insert(name, (tag_var, val_var, inner_ty));
                    return Ok(());
                }
                if let Some((ok_ty, err_ty)) = result_tys {
                    let (is_ok, ok_expr, err_expr) = self.parse_result_rhs(ok_ty, err_ty)?;
                    let seq = self.sroa_seq;
                    self.sroa_seq += 1;
                    let tag_var = format!("__res_{seq}_{name}_tag");
                    let ok_var = format!("__res_{seq}_{name}_ok");
                    let err_var = format!("__res_{seq}_{name}_err");
                    out.push(Stmt::VarDecl {
                        name: tag_var.clone(),
                        ty: Some(PolyType::Bool),
                        init: Expr::bool(is_ok),
                    });
                    out.push(Stmt::VarDecl {
                        name: ok_var.clone(),
                        ty: Some(ok_ty),
                        init: ok_expr,
                    });
                    out.push(Stmt::VarDecl {
                        name: err_var.clone(),
                        ty: Some(err_ty),
                        init: err_expr,
                    });
                    self.sroa_locals.remove(&name);
                    self.option_locals.remove(&name);
                    self.sroa_arrays.remove(&name);
                    self.result_locals
                        .insert(name, (tag_var, ok_var, err_var, ok_ty, err_ty));
                    return Ok(());
                }
                if let Some((elem_ty, n)) = array_spec {
                    let init_exprs = self.parse_sroa_array_rhs(n)?;
                    let seq = self.sroa_seq;
                    self.sroa_seq += 1;
                    let mut elem_vars = Vec::with_capacity(n);
                    for (k, e) in init_exprs.into_iter().enumerate() {
                        let ev = format!("__arr_{seq}_{name}_{k}");
                        out.push(Stmt::VarDecl {
                            name: ev.clone(),
                            ty: Some(elem_ty),
                            init: e,
                        });
                        elem_vars.push(ev);
                    }
                    self.sroa_locals.remove(&name);
                    self.option_locals.remove(&name);
                    self.result_locals.remove(&name);
                    self.sroa_arrays.insert(name, (elem_vars, elem_ty));
                    return Ok(());
                }
                // Wave D1: `let [mut] x = r?` early-return lowering for unboxed Result<T, E>
                if let (Some(Tok::Ident(res_name)), Some(Tok::Question)) =
                    (self.peek().cloned(), self.peek_at(1).cloned())
                {
                    if let Some((tag_var, ok_var, err_var, ok_ty, _)) =
                        self.result_locals.get(&res_name).cloned()
                    {
                        self.bump(); // res_name
                        self.bump(); // ?
                        out.push(Stmt::If {
                            cond: Expr::unary(UnaryOp::Not, Expr::var(tag_var)),
                            then_body: vec![Stmt::Return {
                                value: Some(Expr::var(err_var)),
                            }],
                            else_body: Vec::new(),
                        });
                        self.sroa_locals.remove(&name);
                        self.option_locals.remove(&name);
                        self.result_locals.remove(&name);
                        self.sroa_arrays.remove(&name);
                        out.push(Stmt::VarDecl {
                            name,
                            ty: ty.or(Some(ok_ty)),
                            init: Expr::var(ok_var),
                        });
                        return Ok(());
                    }
                }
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
                self.option_locals.remove(&name);
                self.result_locals.remove(&name);
                self.sroa_arrays.remove(&name);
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
                // Wave E1: `sys_write_str(fd, "utf8 literal")` inline PIC byte emitter
                if name == "sys_write_str" && self.peek_at(1) == Some(&Tok::LParen) {
                    self.bump(); // sys_write_str
                    self.bump(); // (
                    let fd_expr = self.parse_expr()?;
                    self.expect(&Tok::Comma)?;
                    let literal = match self.bump() {
                        Some(Tok::Str(s)) => s,
                        other => {
                            return Err(parse_err(format!(
                                "sys_write_str expects a string literal as 2nd arg, found {other:?}"
                            )));
                        }
                    };
                    self.expect(&Tok::RParen)?;
                    let seq = self.sroa_seq;
                    self.sroa_seq += 1;
                    let fd_var = format!("__wstr_fd_{seq}");
                    out.push(Stmt::VarDecl {
                        name: fd_var.clone(),
                        ty: Some(PolyType::I64),
                        init: fd_expr,
                    });
                    for &byte in literal.as_bytes() {
                        out.push(Stmt::ExprStmt {
                            expr: Expr::Call {
                                callee: "sys_write_fd".to_string(),
                                args: vec![Expr::var(fd_var.clone()), Expr::int(byte as i64)],
                            },
                        });
                    }
                    return Ok(());
                }
                // Check for direct variable assignment / compound assignment first
                match self.peek_at(1).cloned() {
                    Some(Tok::Question) => {
                        if let Some((tag_var, _ok_var, err_var, _, _)) =
                            self.result_locals.get(&name).cloned()
                        {
                            self.bump(); // name
                            self.bump(); // ?
                            out.push(Stmt::If {
                                cond: Expr::unary(UnaryOp::Not, Expr::var(tag_var)),
                                then_body: vec![Stmt::Return {
                                    value: Some(Expr::var(err_var)),
                                }],
                                else_body: Vec::new(),
                            });
                            return Ok(());
                        }
                        return Err(parse_err(format!(
                            "`?` operator requires an unboxed Result<T, E> variable, found `{name}`"
                        )));
                    }
                    Some(Tok::LBracket) if self.sroa_arrays.contains_key(&name) => {
                        let saved_pos = self.pos;
                        let (elem_vars, elem_ty) = self.sroa_arrays.get(&name).cloned().unwrap();
                        self.bump(); // name
                        self.bump(); // [
                        let idx_expr = self.parse_expr()?;
                        self.expect(&Tok::RBracket)?;
                        let assign_op = if self.eat(&Tok::Eq) {
                            Some(None)
                        } else if let Some(bin) = self.peek().and_then(Self::compound_assign_op) {
                            self.bump();
                            Some(Some(bin))
                        } else {
                            None
                        };
                        let Some(maybe_bin) = assign_op else {
                            self.pos = saved_pos;
                            let expr = self.parse_expr()?;
                            out.push(Stmt::ExprStmt { expr });
                            return Ok(());
                        };
                        let rhs = self.parse_expr()?;
                        if let Expr::IntLit { value: k } = idx_expr {
                            if k < 0 || (k as usize) >= elem_vars.len() {
                                return Err(parse_err(format!(
                                    "compile-time out-of-bounds write `{name}[{k}]` (len={})",
                                    elem_vars.len()
                                )));
                            }
                            let slot = elem_vars[k as usize].clone();
                            let new_val = match maybe_bin {
                                Some(bin) => Expr::bin(bin, Expr::var(slot.clone()), rhs),
                                None => rhs,
                            };
                            out.push(Stmt::Assign {
                                name: slot,
                                value: new_val,
                            });
                            return Ok(());
                        }
                        let seq = self.sroa_seq;
                        self.sroa_seq += 1;
                        let idx_var = format!("__arridx_{seq}");
                        let rhs_var = format!("__arrrhs_{seq}");
                        out.push(Stmt::VarDecl {
                            name: idx_var.clone(),
                            ty: Some(PolyType::I64),
                            init: idx_expr,
                        });
                        out.push(Stmt::VarDecl {
                            name: rhs_var.clone(),
                            ty: Some(elem_ty),
                            init: rhs,
                        });
                        for (k, slot) in elem_vars.iter().enumerate() {
                            let updated = match maybe_bin {
                                Some(bin) => {
                                    Expr::bin(bin, Expr::var(slot.clone()), Expr::var(rhs_var.clone()))
                                }
                                None => Expr::var(rhs_var.clone()),
                            };
                            out.push(Stmt::Assign {
                                name: slot.clone(),
                                value: Expr::Select {
                                    cond: Box::new(Expr::bin(
                                        BinOp::Eq,
                                        Expr::var(idx_var.clone()),
                                        Expr::int(k as i64),
                                    )),
                                    then_expr: Box::new(updated),
                                    else_expr: Box::new(Expr::var(slot.clone())),
                                },
                            });
                        }
                        Ok(())
                    }
                    Some(Tok::Eq) => {
                        if let Some((tag_var, val_var, inner_ty)) = self.option_locals.get(&name).cloned() {
                            self.bump();
                            self.bump();
                            let (is_some, val_expr) = self.parse_option_rhs(inner_ty)?;
                            out.push(Stmt::Assign {
                                name: tag_var,
                                value: Expr::bool(is_some),
                            });
                            out.push(Stmt::Assign {
                                name: val_var,
                                value: val_expr,
                            });
                            return Ok(());
                        }
                        if let Some((tag_var, ok_var, err_var, ok_ty, err_ty)) =
                            self.result_locals.get(&name).cloned()
                        {
                            self.bump();
                            self.bump();
                            let (is_ok, ok_expr, err_expr) = self.parse_result_rhs(ok_ty, err_ty)?;
                            out.push(Stmt::Assign {
                                name: tag_var,
                                value: Expr::bool(is_ok),
                            });
                            out.push(Stmt::Assign {
                                name: ok_var,
                                value: ok_expr,
                            });
                            out.push(Stmt::Assign {
                                name: err_var,
                                value: err_expr,
                            });
                            return Ok(());
                        }
                        if self.sroa_arrays.contains_key(&name) {
                            return Err(parse_err(format!(
                                "SROA fixed-size array `{name}` cannot be reassigned by value (assign elements via `{name}[i] = ...`)"
                            )));
                        }
                        if self.sroa_locals.contains_key(&name) {
                            return Err(parse_err(format!(
                                "SROA local struct `{name}` cannot be reassigned by value (assign individual fields `{name}.field`)"
                            )));
                        }
                        self.bump();
                        self.bump();
                        if let (Some(Tok::Ident(res_name)), Some(Tok::Question)) =
                            (self.peek().cloned(), self.peek_at(1).cloned())
                        {
                            if let Some((tag_var, ok_var, err_var, _, _)) =
                                self.result_locals.get(&res_name).cloned()
                            {
                                self.bump();
                                self.bump();
                                out.push(Stmt::If {
                                    cond: Expr::unary(UnaryOp::Not, Expr::var(tag_var)),
                                    then_body: vec![Stmt::Return {
                                        value: Some(Expr::var(err_var)),
                                    }],
                                    else_body: Vec::new(),
                                });
                                out.push(Stmt::Assign {
                                    name,
                                    value: Expr::var(ok_var),
                                });
                                return Ok(());
                            }
                        }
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
            if let Some((tag_var, val_var, _)) = self.option_locals.get(name).cloned() {
                if self.eat(&Tok::Dot) {
                    let method = self.expect_ident()?;
                    self.expect(&Tok::LParen)?;
                    match method.as_str() {
                        "is_some" => {
                            self.expect(&Tok::RParen)?;
                            expr = Expr::var(tag_var);
                        }
                        "is_none" => {
                            self.expect(&Tok::RParen)?;
                            expr = Expr::unary(UnaryOp::Not, Expr::var(tag_var));
                        }
                        "unwrap_or" => {
                            let default_expr = self.parse_expr()?;
                            self.expect(&Tok::RParen)?;
                            expr = Expr::Select {
                                cond: Box::new(Expr::var(tag_var)),
                                then_expr: Box::new(Expr::var(val_var)),
                                else_expr: Box::new(default_expr),
                            };
                        }
                        other => {
                            return Err(parse_err(format!(
                                "unsupported method `{other}` on unboxed Option `{name}` (use is_some/is_none/unwrap_or)"
                            )));
                        }
                    }
                } else {
                    return Err(parse_err(format!(
                        "unboxed Option `{name}` cannot escape by value (use `{name}.is_some()`, `{name}.is_none()`, or `{name}.unwrap_or(default)`)"
                    )));
                }
            } else if let Some((tag_var, ok_var, err_var, _, _)) =
                self.result_locals.get(name).cloned()
            {
                if self.eat(&Tok::Dot) {
                    let method = self.expect_ident()?;
                    self.expect(&Tok::LParen)?;
                    match method.as_str() {
                        "is_ok" => {
                            self.expect(&Tok::RParen)?;
                            expr = Expr::var(tag_var);
                        }
                        "is_err" => {
                            self.expect(&Tok::RParen)?;
                            expr = Expr::unary(UnaryOp::Not, Expr::var(tag_var));
                        }
                        "unwrap_or" => {
                            let default_expr = self.parse_expr()?;
                            self.expect(&Tok::RParen)?;
                            expr = Expr::Select {
                                cond: Box::new(Expr::var(tag_var)),
                                then_expr: Box::new(Expr::var(ok_var)),
                                else_expr: Box::new(default_expr),
                            };
                        }
                        "unwrap_err_or" => {
                            let default_expr = self.parse_expr()?;
                            self.expect(&Tok::RParen)?;
                            expr = Expr::Select {
                                cond: Box::new(Expr::var(tag_var)),
                                then_expr: Box::new(default_expr),
                                else_expr: Box::new(Expr::var(err_var)),
                            };
                        }
                        other => {
                            return Err(parse_err(format!(
                                "unsupported method `{other}` on unboxed Result `{name}` (use is_ok/is_err/unwrap_or/unwrap_err_or)"
                            )));
                        }
                    }
                } else {
                    return Err(parse_err(format!(
                        "unboxed Result `{name}` cannot escape by value (use `{name}.is_ok()`, `{name}.is_err()`, `{name}.unwrap_or(d)`, `{name}.unwrap_err_or(d)`, or `{name}?`)"
                    )));
                }
            } else if let Some((elem_vars, elem_ty)) = self.sroa_arrays.get(name).cloned() {
                if self.eat(&Tok::LBracket) {
                    let idx_expr = self.parse_expr()?;
                    self.expect(&Tok::RBracket)?;
                    expr = Self::build_sroa_array_read(&elem_vars, elem_ty, idx_expr)?;
                } else if self.eat(&Tok::Dot) {
                    let method = self.expect_ident()?;
                    if method == "len" && self.eat(&Tok::LParen) {
                        self.expect(&Tok::RParen)?;
                        expr = Expr::int(elem_vars.len() as i64);
                    } else {
                        return Err(parse_err(format!(
                            "unsupported method `{method}` on unboxed fixed-size array `{name}`"
                        )));
                    }
                } else {
                    return Err(parse_err(format!(
                        "unboxed fixed-size array `{name}` cannot escape by value (use `{name}[i]` or `{name}.len()`)"
                    )));
                }
            } else if let Some(fmap) = self.sroa_locals.get(name).cloned() {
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
                    if let Expr::Var { ref name } = expr {
                        if let Some(len_var) = self.slice_len_vars.get(name) {
                            expr = Expr::var(len_var.clone());
                            continue;
                        }
                    }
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
            Some(Tok::Ident(s)) if s == "match" => {
                let scrutinee = self.parse_expr()?;
                self.expect(&Tok::LBrace)?;
                let mut arms: Vec<(Option<i64>, Expr)> = Vec::new();
                while !matches!(self.peek(), Some(Tok::RBrace) | None) {
                    let pat = match self.peek().cloned() {
                        Some(Tok::Ident(w)) if w == "_" => {
                            self.bump();
                            None
                        }
                        Some(Tok::Minus) => {
                            self.bump();
                            match self.bump() {
                                Some(Tok::Int(v)) => Some(-v),
                                other => {
                                    return Err(parse_err(format!(
                                        "expected integer after `-` in match pattern, found {other:?}"
                                    )));
                                }
                            }
                        }
                        Some(Tok::Int(v)) => {
                            self.bump();
                            Some(v)
                        }
                        Some(Tok::Ident(ename)) => {
                            self.bump();
                            self.expect(&Tok::ColonColon)?;
                            let vname = self.expect_ident()?;
                            let key = format!("{ename}::{vname}");
                            let tag = *self.enum_variants.get(&key).ok_or_else(|| {
                                parse_err(format!("unknown enum variant `{key}` in match arm"))
                            })?;
                            Some(tag)
                        }
                        other => {
                            return Err(parse_err(format!(
                                "unsupported match pattern token {other:?} in .ax"
                            )));
                        }
                    };
                    self.expect(&Tok::FatArrow)?;
                    let body = if self.eat(&Tok::LBrace) {
                        let e = self.parse_expr()?;
                        self.eat(&Tok::Semi);
                        self.expect(&Tok::RBrace)?;
                        e
                    } else {
                        self.parse_expr()?
                    };
                    arms.push((pat, body));
                    let _ = self.eat(&Tok::Comma);
                }
                self.expect(&Tok::RBrace)?;
                if arms.is_empty() {
                    return Err(parse_err("empty match expression in .ax"));
                }
                let default_expr = if let Some(pos) = arms.iter().position(|(p, _)| p.is_none()) {
                    arms.remove(pos).1
                } else {
                    arms.pop().unwrap().1
                };
                let mut acc = default_expr;
                for (pat, arm_expr) in arms.into_iter().rev() {
                    if let Some(tag) = pat {
                        acc = Expr::Select {
                            cond: Box::new(Expr::bin(
                                BinOp::Eq,
                                scrutinee.clone(),
                                Expr::int(tag),
                            )),
                            then_expr: Box::new(arm_expr),
                            else_expr: Box::new(acc),
                        };
                    }
                }
                Ok(acc)
            }
            Some(Tok::Ident(s)) if s == "if" => {
                let cond = self.parse_expr()?;
                self.expect(&Tok::LBrace)?;
                let then_expr = self.parse_expr()?;
                self.eat(&Tok::Semi);
                self.expect(&Tok::RBrace)?;
                match self.bump() {
                    Some(Tok::Ident(ek)) if ek == "else" => {}
                    other => {
                        return Err(parse_err(format!(
                            "expected `else` in `if` expression, found {other:?}"
                        )));
                    }
                }
                self.expect(&Tok::LBrace)?;
                let else_expr = self.parse_expr()?;
                self.eat(&Tok::Semi);
                self.expect(&Tok::RBrace)?;
                Ok(Expr::Select {
                    cond: Box::new(cond),
                    then_expr: Box::new(then_expr),
                    else_expr: Box::new(else_expr),
                })
            }
            Some(Tok::LParen) => {
                let e = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                Ok(e)
            }
            Some(Tok::Ident(name)) => {
                // Wave E1: Enum variant literal `EnumName::Variant`
                // Wave B3: turbofish monomorphized generic call `name::<Ty1, Ty2>(args...)`
                if self.eat(&Tok::ColonColon) {
                    if let Some(Tok::Ident(vname)) = self.peek().cloned() {
                        let key = format!("{name}::{vname}");
                        if let Some(&tag) = self.enum_variants.get(&key) {
                            self.bump();
                            return Ok(Expr::int(tag));
                        }
                    }
                    self.expect(&Tok::Lt)?;
                    let mut ty_names = Vec::new();
                    while !matches!(self.peek(), Some(Tok::Gt) | None) {
                        ty_names.push(self.expect_ident()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    self.expect(&Tok::Gt)?;
                    self.expect(&Tok::LParen)?;
                    let mut args = Vec::new();
                    while !matches!(self.peek(), Some(Tok::RParen) | None) {
                        args.push(self.parse_expr()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    self.expect(&Tok::RParen)?;
                    let mangled = self.instantiate_generic_fn(&name, &ty_names)?;
                    return Ok(Expr::Call {
                        callee: mangled,
                        args,
                    });
                }
                if self.eat(&Tok::LParen) {
                    if name == "len" {
                        if let (Some(Tok::Ident(arr_name)), Some(Tok::RParen)) =
                            (self.peek().cloned(), self.peek_at(1).cloned())
                        {
                            if let Some((elem_vars, _)) = self.sroa_arrays.get(&arr_name) {
                                let n = elem_vars.len() as i64;
                                self.bump(); // arr_name
                                self.bump(); // )
                                return Ok(Expr::int(n));
                            }
                        }
                    }
                    let mut args = Vec::new();
                    while !matches!(self.peek(), Some(Tok::RParen) | None) {
                        args.push(self.parse_expr()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    self.expect(&Tok::RParen)?;
                    if name == "len" && args.len() == 1 {
                        let inner = args.remove(0);
                        if let Expr::Var { ref name } = inner {
                            if let Some(len_var) = self.slice_len_vars.get(name) {
                                return Ok(Expr::var(len_var.clone()));
                            }
                            if let Some((elem_vars, _)) = self.sroa_arrays.get(name) {
                                return Ok(Expr::int(elem_vars.len() as i64));
                            }
                        }
                        return Ok(Expr::Len {
                            expr: Box::new(inner),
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

    fn is_scalar_sroa_ty(ty: PolyType) -> bool {
        matches!(
            ty,
            PolyType::I64 | PolyType::F64 | PolyType::I32 | PolyType::F32 | PolyType::Bool
        )
    }

    fn zero_expr_for_ty(ty: PolyType) -> Expr {
        match ty {
            PolyType::F64 | PolyType::F32 => Expr::float(0.0),
            PolyType::Bool => Expr::bool(false),
            _ => Expr::int(0),
        }
    }

    fn parse_option_rhs(&mut self, inner_ty: PolyType) -> Result<(bool, Expr)> {
        match self.bump() {
            Some(Tok::Ident(s)) if s == "Some" => {
                self.expect(&Tok::LParen)?;
                let v = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                Ok((true, v))
            }
            Some(Tok::Ident(s)) if s == "None" => Ok((false, Self::zero_expr_for_ty(inner_ty))),
            other => Err(parse_err(format!(
                "expected `Some(expr)` or `None` for Option value, found {other:?}"
            ))),
        }
    }

    fn parse_result_rhs(&mut self, ok_ty: PolyType, err_ty: PolyType) -> Result<(bool, Expr, Expr)> {
        match self.bump() {
            Some(Tok::Ident(s)) if s == "Ok" => {
                self.expect(&Tok::LParen)?;
                let v = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                Ok((true, v, Self::zero_expr_for_ty(err_ty)))
            }
            Some(Tok::Ident(s)) if s == "Err" => {
                self.expect(&Tok::LParen)?;
                let e = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                Ok((false, Self::zero_expr_for_ty(ok_ty), e))
            }
            other => Err(parse_err(format!(
                "expected `Ok(expr)` or `Err(expr)` for Result value, found {other:?}"
            ))),
        }
    }

    fn parse_sroa_array_rhs(&mut self, expected_len: usize) -> Result<Vec<Expr>> {
        self.expect(&Tok::LBracket)?;
        let first = self.parse_expr()?;
        if self.eat(&Tok::Semi) {
            let count = match self.bump() {
                Some(Tok::Int(v)) if v >= 0 && (v as usize) == expected_len => v as usize,
                other => {
                    return Err(parse_err(format!(
                        "array repeat length mismatch: expected {expected_len}, found {other:?}"
                    )));
                }
            };
            self.expect(&Tok::RBracket)?;
            return Ok(vec![first; count]);
        }
        let mut elems = vec![first];
        while self.eat(&Tok::Comma) {
            if self.peek() == Some(&Tok::RBracket) {
                break;
            }
            elems.push(self.parse_expr()?);
        }
        self.expect(&Tok::RBracket)?;
        if elems.len() != expected_len {
            return Err(parse_err(format!(
                "fixed-size array initializer length mismatch: expected {expected_len}, found {}",
                elems.len()
            )));
        }
        Ok(elems)
    }

    fn build_sroa_array_read(
        elem_vars: &[String],
        elem_ty: PolyType,
        idx_expr: Expr,
    ) -> Result<Expr> {
        if let Expr::IntLit { value: k } = idx_expr {
            if k < 0 || (k as usize) >= elem_vars.len() {
                return Err(parse_err(format!(
                    "compile-time out-of-bounds read at index {k} (len={})",
                    elem_vars.len()
                )));
            }
            return Ok(Expr::var(elem_vars[k as usize].clone()));
        }
        let mut acc = Self::zero_expr_for_ty(elem_ty);
        for (k, ev) in elem_vars.iter().enumerate().rev() {
            acc = Expr::Select {
                cond: Box::new(Expr::bin(BinOp::Eq, idx_expr.clone(), Expr::int(k as i64))),
                then_expr: Box::new(Expr::var(ev.clone())),
                else_expr: Box::new(acc),
            };
        }
        Ok(acc)
    }
}

fn promote_tail_return(body: &mut Vec<Stmt>) {
    match body.last_mut() {
        Some(Stmt::ExprStmt { expr }) => {
            let is_void_call = matches!(
                expr,
                Expr::Call { callee, .. } if callee == "println" || callee == "print"
            );
            if !is_void_call {
                let e = expr.clone();
                body.pop();
                body.push(Stmt::Return { value: Some(e) });
            }
        }
        Some(Stmt::If {
            then_body,
            else_body,
            ..
        }) if !else_body.is_empty() => {
            promote_tail_return(then_body);
            promote_tail_return(else_body);
        }
        _ => {}
    }
}

fn extract_bounds_facts(
    expr: &Expr,
    le_facts: &mut std::collections::BTreeSet<(String, String)>,
    non_neg_vars: &mut std::collections::BTreeSet<String>,
) {
    if let Expr::BinOp { op, lhs, rhs } = expr {
        match op {
            BinOp::And => {
                extract_bounds_facts(lhs, le_facts, non_neg_vars);
                extract_bounds_facts(rhs, le_facts, non_neg_vars);
            }
            BinOp::Le => {
                if let (Expr::Var { name: a }, Expr::Var { name: b }) = (lhs.as_ref(), rhs.as_ref()) {
                    le_facts.insert((a.clone(), b.clone()));
                } else if let (Expr::IntLit { value: 0 }, Expr::Var { name: b }) = (lhs.as_ref(), rhs.as_ref()) {
                    non_neg_vars.insert(b.clone());
                }
            }
            BinOp::Ge => {
                if let (Expr::Var { name: a }, Expr::Var { name: b }) = (lhs.as_ref(), rhs.as_ref()) {
                    le_facts.insert((b.clone(), a.clone()));
                } else if let (Expr::Var { name: a }, Expr::IntLit { value: 0 }) = (lhs.as_ref(), rhs.as_ref()) {
                    non_neg_vars.insert(a.clone());
                }
            }
            BinOp::Eq => {
                if let (Expr::Var { name: a }, Expr::Var { name: b }) = (lhs.as_ref(), rhs.as_ref()) {
                    le_facts.insert((a.clone(), b.clone()));
                    le_facts.insert((b.clone(), a.clone()));
                }
            }
            _ => {}
        }
    }
}

fn collect_indexed_slices_in_expr(
    expr: &Expr,
    idx_var: &str,
    slice_len_vars: &std::collections::HashMap<String, String>,
    out: &mut std::collections::BTreeSet<String>,
) {
    match expr {
        Expr::Index { base, index } => {
            if let (Expr::Var { name: arr }, Expr::Var { name: iv }) = (base.as_ref(), index.as_ref()) {
                if iv == idx_var && slice_len_vars.contains_key(arr) {
                    out.insert(arr.clone());
                }
            }
            collect_indexed_slices_in_expr(base, idx_var, slice_len_vars, out);
            collect_indexed_slices_in_expr(index, idx_var, slice_len_vars, out);
        }
        Expr::BinOp { lhs, rhs, .. } => {
            collect_indexed_slices_in_expr(lhs, idx_var, slice_len_vars, out);
            collect_indexed_slices_in_expr(rhs, idx_var, slice_len_vars, out);
        }
        Expr::UnaryOp { expr: e, .. }
        | Expr::Cast { expr: e, .. }
        | Expr::Len { expr: e }
        | Expr::Field { base: e, .. } => {
            collect_indexed_slices_in_expr(e, idx_var, slice_len_vars, out);
        }
        Expr::Call { args, .. } => {
            for a in args {
                collect_indexed_slices_in_expr(a, idx_var, slice_len_vars, out);
            }
        }
        Expr::Select { cond, then_expr, else_expr } => {
            collect_indexed_slices_in_expr(cond, idx_var, slice_len_vars, out);
            collect_indexed_slices_in_expr(then_expr, idx_var, slice_len_vars, out);
            collect_indexed_slices_in_expr(else_expr, idx_var, slice_len_vars, out);
        }
        _ => {}
    }
}

fn collect_indexed_slices_in_stmts(
    stmts: &[Stmt],
    idx_var: &str,
    slice_len_vars: &std::collections::HashMap<String, String>,
    out: &mut std::collections::BTreeSet<String>,
) {
    for s in stmts {
        match s {
            Stmt::VarDecl { init, .. } | Stmt::Assign { value: init, .. } | Stmt::ExprStmt { expr: init } => {
                collect_indexed_slices_in_expr(init, idx_var, slice_len_vars, out);
            }
            Stmt::IndexAssign { array, index, value } => {
                if matches!(index, Expr::Var { name: iv } if iv == idx_var) && slice_len_vars.contains_key(array) {
                    out.insert(array.clone());
                }
                collect_indexed_slices_in_expr(index, idx_var, slice_len_vars, out);
                collect_indexed_slices_in_expr(value, idx_var, slice_len_vars, out);
            }
            Stmt::FieldAssign { value, .. } => {
                collect_indexed_slices_in_expr(value, idx_var, slice_len_vars, out);
            }
            Stmt::If { cond, then_body, else_body } => {
                collect_indexed_slices_in_expr(cond, idx_var, slice_len_vars, out);
                collect_indexed_slices_in_stmts(then_body, idx_var, slice_len_vars, out);
                collect_indexed_slices_in_stmts(else_body, idx_var, slice_len_vars, out);
            }
            Stmt::While { cond, body } => {
                collect_indexed_slices_in_expr(cond, idx_var, slice_len_vars, out);
                collect_indexed_slices_in_stmts(body, idx_var, slice_len_vars, out);
            }
            Stmt::ForRange { start, end, body, .. } => {
                collect_indexed_slices_in_expr(start, idx_var, slice_len_vars, out);
                collect_indexed_slices_in_expr(end, idx_var, slice_len_vars, out);
                collect_indexed_slices_in_stmts(body, idx_var, slice_len_vars, out);
            }
            Stmt::Return { value: Some(v) } => {
                collect_indexed_slices_in_expr(v, idx_var, slice_len_vars, out);
            }
            _ => {}
        }
    }
}

fn default_fail_closed_return(ret_type: PolyType) -> Stmt {
    let val = match ret_type {
        PolyType::Void => None,
        PolyType::F64 | PolyType::F32 => Some(Expr::float(0.0)),
        PolyType::Bool => Some(Expr::bool(false)),
        _ => Some(Expr::int(0)),
    };
    Stmt::Return { value: val }
}

fn apply_slice_bounds_elision(
    stmts: Vec<Stmt>,
    ret_type: PolyType,
    slice_len_vars: &std::collections::HashMap<String, String>,
    le_facts: &std::collections::BTreeSet<(String, String)>,
    non_neg_vars: &std::collections::BTreeSet<String>,
    report: &mut AxonBoundsReport,
) -> Vec<Stmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        match s {
            Stmt::ForRange { var, start, end, step, body } => {
                let rec_body = apply_slice_bounds_elision(
                    body,
                    ret_type,
                    slice_len_vars,
                    le_facts,
                    non_neg_vars,
                    report,
                );
                let mut indexed = std::collections::BTreeSet::new();
                collect_indexed_slices_in_stmts(&rec_body, &var, slice_len_vars, &mut indexed);
                if !indexed.is_empty() {
                    report.loops_checked += 1;
                    let start_non_neg = matches!(start, Expr::IntLit { value } if value >= 0);
                    let mut unproved = Vec::new();
                    for sname in &indexed {
                        let len_var = &slice_len_vars[sname];
                        let proved = start_non_neg
                            && match &end {
                                Expr::Var { name: ev } => {
                                    (ev == len_var || le_facts.contains(&(ev.clone(), len_var.clone())))
                                        && non_neg_vars.contains(ev)
                                }
                                _ => false,
                            };
                        if !proved {
                            unproved.push(len_var.clone());
                        }
                    }
                    if unproved.is_empty() {
                        report.bounds_elided_loops += 1;
                    } else {
                        report.guarded_loops += 1;
                        if !start_non_neg {
                            out.push(Stmt::If {
                                cond: Expr::bin(BinOp::Lt, start.clone(), Expr::int(0)),
                                then_body: vec![default_fail_closed_return(ret_type)],
                                else_body: Vec::new(),
                            });
                        }
                        for len_var in unproved {
                            let guard_cond = Expr::bin(
                                BinOp::Or,
                                Expr::bin(BinOp::Lt, end.clone(), Expr::int(0)),
                                Expr::bin(BinOp::Gt, end.clone(), Expr::var(len_var)),
                            );
                            out.push(Stmt::If {
                                cond: guard_cond,
                                then_body: vec![default_fail_closed_return(ret_type)],
                                else_body: Vec::new(),
                            });
                        }
                    }
                }
                out.push(Stmt::ForRange {
                    var,
                    start,
                    end,
                    step,
                    body: rec_body,
                });
            }
            Stmt::If { cond, then_body, else_body } => {
                let tb = apply_slice_bounds_elision(then_body, ret_type, slice_len_vars, le_facts, non_neg_vars, report);
                let eb = apply_slice_bounds_elision(else_body, ret_type, slice_len_vars, le_facts, non_neg_vars, report);
                out.push(Stmt::If { cond, then_body: tb, else_body: eb });
            }
            Stmt::While { cond, body } => {
                let wb = apply_slice_bounds_elision(body, ret_type, slice_len_vars, le_facts, non_neg_vars, report);
                out.push(Stmt::While { cond, body: wb });
            }
            other => out.push(other),
        }
    }
    out
}

/// Wave C1 (Option A): resolve top-level `mod <name>;` / `use <name>;` directives
/// by inlining the sibling `<dir>/<name>.ax` file. Cycle-safe via a canonicalized
/// visited set (depth cap 16). Imported sources are concatenated so the combined
/// program parses into a single `PolyModule`. Any `mod`/`use` directive that could
/// not be resolved on disk is left in place for the parser to ignore.
pub fn parse_axon_file_to_poly_module(
    path: &std::path::Path,
) -> Result<(PolyModule, Vec<AxonBoundsReport>)> {
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut seen: std::collections::HashSet<std::path::PathBuf> =
        std::collections::HashSet::new();
    seen.insert(canon.clone());
    let src = std::fs::read_to_string(path)
        .map_err(|e| parse_err(format!("cannot read .ax file `{}`: {e}", path.display())))?;
    let module_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("anon")
        .to_string();
    let mut combined = src.clone();
    inline_axon_mods(&path, &mut combined, &mut seen, 0)?;
    parse_axon_with_bounds_report(&module_name, &combined)
}

fn inline_axon_mods(
    current_file: &std::path::Path,
    src: &mut String,
    seen: &mut std::collections::HashSet<std::path::PathBuf>,
    depth: usize,
) -> Result<()> {
    if depth >= 16 {
        return Err(parse_err("module import depth cap (16) exceeded in .ax"));
    }
    let dir = current_file.parent().unwrap_or_else(|| std::path::Path::new("."));
    let mut out = String::with_capacity(src.len());
    for raw_line in src.lines() {
        let line = raw_line.trim();
        let rest = line
            .strip_prefix("mod ")
            .or_else(|| line.strip_prefix("use "));
        if let Some(rest) = rest {
            let name = rest.trim_end_matches(';').trim();
            let is_ident = !name.is_empty()
                && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
            if is_ident {
                let child = dir.join(format!("{name}.ax"));
                if !child.is_file() {
                    return Err(parse_err(format!(
                        "unresolved module `{name}`: `{}` not found",
                        child.display()
                    )));
                }
                let canon = std::fs::canonicalize(&child).unwrap_or_else(|_| child.clone());
                if seen.insert(canon) {
                    let mut sub = std::fs::read_to_string(&child).map_err(|e| {
                        parse_err(format!("cannot read imported `.ax` `{}`: {e}", child.display()))
                    })?;
                    inline_axon_mods(&child, &mut sub, seen, depth + 1)?;
                    out.push_str(&sub);
                    out.push('\n');
                }
                continue;
            }
        }
        out.push_str(raw_line);
        out.push('\n');
    }
    *src = out;
    Ok(())
}

/// Parse native Axon (`.ax`) source directly into a `PolyModule` plus per-function
/// static slice bounds-elision reports (Wave B1).
pub fn parse_axon_with_bounds_report(
    module_name: &str,
    src: &str,
) -> Result<(PolyModule, Vec<AxonBoundsReport>)> {
    let toks = tokenize(src)?;
    let mut parser = AxonParser::new(toks);
    let module = parser.parse_module(module_name)?;
    Ok((module, parser.bounds_reports))
}

/// Parse native Axon (`.ax`) source directly into a `PolyModule` (zero external tools).
pub fn parse_axon_to_poly_module(module_name: &str, src: &str) -> Result<PolyModule> {
    Ok(parse_axon_with_bounds_report(module_name, src)?.0)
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

    #[test]
    fn test_wave_b1_axon_slice_bounds_elision_and_avx_fma3() {
        let src = r#"
@[verified]
@[total]
fn dot_f64(a: &[f64], b: &[f64]) -> f64
    requires same_len { a.len() <= b.len() }
{
    let acc: f64 = 0.0
    for i in 0..a.len() {
        acc = acc + a[i] * b[i]
    }
    acc
}

@[verified]
@[total]
fn fma3_f64(out: &mut [f64], a: &[f64], b: &[f64], c: &[f64])
    requires same_len { out.len() == a.len() && a.len() <= b.len() && a.len() <= c.len() }
{
    for i in 0..a.len() {
        out[i] = a[i] * b[i] + c[i]
    }
}

fn unguarded_sum(a: &[f64], n: i64) -> f64 {
    let acc: f64 = 0.0
    for i in 0..n {
        acc = acc + a[i]
    }
    acc
}
"#;
        let (m, reports) = parse_axon_with_bounds_report("wave_b1_vec", src).expect("parse wave_b1");
        assert_eq!(reports.len(), 3);
        assert_eq!(reports[0].fn_name, "dot_f64");
        assert_eq!(reports[0].bounds_elided_loops, 1);
        assert_eq!(reports[0].guarded_loops, 0);
        assert_eq!(reports[1].fn_name, "fma3_f64");
        assert_eq!(reports[1].bounds_elided_loops, 1);
        assert_eq!(reports[1].guarded_loops, 0);
        assert_eq!(reports[2].fn_name, "unguarded_sum");
        assert_eq!(reports[2].bounds_elided_loops, 0);
        assert_eq!(reports[2].guarded_loops, 1);

        let art = compile_module_to_x86_64(&m).expect("compile wave_b1 -> x86_64");
        assert!(art.external_tools_invoked.is_empty());
        // Verify real SIMD VEX (0xC4/0xC5) or EVEX (0x62) bytes were emitted when AVX2/FMA is supported
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            let dot_off = art.symbols["dot_f64"];
            let fma_off = art.symbols["fma3_f64"];
            let ung_off = art.symbols["unguarded_sum"];
            let dot_bytes = &art.code[dot_off..fma_off];
            let fma_bytes = &art.code[fma_off..ung_off];
            assert!(
                dot_bytes.iter().any(|&b| b == 0x62 || b == 0xC4 || b == 0xC5),
                "dot_f64 must emit AVX2/AVX-512 SIMD bytes"
            );
            assert!(
                fma_bytes.iter().any(|&b| b == 0x62 || b == 0xC4 || b == 0xC5),
                "fma3_f64 must emit AVX2/AVX-512 FMA3 SIMD bytes"
            );
        }

        let jit = crate::native_x86_64::NativeJitModule::from_artifact(&art).expect("jit");
        unsafe {
            let dot_fn: extern "C" fn(*const f64, i64, *const f64, i64) -> f64 =
                jit.get_fn("dot_f64").unwrap();
            let fma_fn: extern "C" fn(*mut f64, i64, *const f64, i64, *const f64, i64, *const f64, i64) =
                jit.get_fn("fma3_f64").unwrap();
            let ung_fn: extern "C" fn(*const f64, i64, i64) -> f64 =
                jit.get_fn("unguarded_sum").unwrap();

            for n in [0usize, 1, 7, 15, 33, 128] {
                let a: Vec<f64> = (0..n).map(|i| (i as f64) * 0.5 + 1.0).collect();
                let b: Vec<f64> = (0..n).map(|i| (i as f64) * 0.25 + 2.0).collect();
                let c: Vec<f64> = (0..n).map(|i| (i as f64) * 0.125 - 0.5).collect();
                let mut out = vec![0.0_f64; n];

                let got_dot = dot_fn(a.as_ptr(), n as i64, b.as_ptr(), n as i64);
                let want_dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
                assert!(
                    (got_dot - want_dot).abs() <= 1e-9 * want_dot.abs().max(1.0),
                    "dot_f64(n={n}): got={got_dot} want={want_dot}"
                );

                fma_fn(
                    out.as_mut_ptr(), n as i64,
                    a.as_ptr(), n as i64,
                    b.as_ptr(), n as i64,
                    c.as_ptr(), n as i64,
                );
                for i in 0..n {
                    let want = a[i] * b[i] + c[i];
                    assert!(
                        (out[i] - want).abs() <= 1e-12,
                        "fma3_f64(n={n})[{i}]: got={} want={want}",
                        out[i]
                    );
                }

                // In-bounds unguarded_sum succeeds
                let got_sum = ung_fn(a.as_ptr(), n as i64, n as i64);
                let want_sum: f64 = a.iter().sum();
                assert!((got_sum - want_sum).abs() <= 1e-9);
                // Out-of-bounds unguarded_sum fails closed -> 0.0 (zero OOB read!)
                assert_eq!(ung_fn(a.as_ptr(), n as i64, (n as i64) + 1), 0.0);
                assert_eq!(ung_fn(a.as_ptr(), n as i64, -1), 0.0);
            }
        }
    }

    #[test]
    fn test_wave_b3_aot_generics_unboxed_option_and_extern_c() {
        let src = r#"
extern "C" fn host_tick(x: i64) -> i64;

@[verified]
fn clamp_hi<T>(a: T, b: T) -> T {
    if a > b { a } else { b }
}

fn use_generics_i64(x: i64, y: i64) -> i64 {
    clamp_hi::<i64>(x, y)
}

fn use_generics_f64(x: f64, y: f64) -> f64 {
    clamp_hi::<f64>(x, y)
}

fn unboxed_opt_cmov(flag: i64, val: i64) -> i64 {
    let mut o: Option<i64> = None
    if flag > 0 {
        o = Some(val)
    }
    o.unwrap_or(99)
}
"#;
        let m = parse_axon_to_poly_module("wave_b3_sys", src).expect("parse wave_b3");
        // 1. extern "C" lowered cleanly
        assert_eq!(m.externs.len(), 1);
        assert_eq!(m.externs[0].name, "host_tick");
        assert_eq!(m.externs[0].ret_type, PolyType::I64);
        // 2. Monomorphized generics materialized (`clamp_hi__i64` & `clamp_hi__f64`)
        assert!(m.functions.iter().any(|f| f.name == "clamp_hi__i64"));
        assert!(m.functions.iter().any(|f| f.name == "clamp_hi__f64"));

        // Compile all pure functions (skip unlinked extern symbol) and JIT-execute!
        let art = compile_module_to_x86_64(&m).expect("compile wave_b3 -> x86_64");
        assert!(art.external_tools_invoked.is_empty());
        let jit = crate::native_x86_64::NativeJitModule::from_artifact(&art).expect("jit");
        unsafe {
            let gi: extern "C" fn(i64, i64) -> i64 = jit.get_fn("use_generics_i64").unwrap();
            let gf: extern "C" fn(f64, f64) -> f64 = jit.get_fn("use_generics_f64").unwrap();
            let opt: extern "C" fn(i64, i64) -> i64 = jit.get_fn("unboxed_opt_cmov").unwrap();
            assert_eq!(gi(10, 42), 42);
            assert_eq!(gi(100, -5), 100);
            assert_eq!(gf(1.5, 3.25), 3.25);
            assert_eq!(gf(-2.0, -7.5), -2.0);
            assert_eq!(opt(0, 777), 99);
            assert_eq!(opt(1, 777), 777);
        }

        // Fail-closed: escaping unboxed Option by value or wrong generic arity must error
        assert!(parse_axon_to_poly_module(
            "opt_escape",
            "fn f() -> i64 { let o: Option<i64> = Some(1) o }"
        )
        .is_err());
        assert!(parse_axon_to_poly_module(
            "bad_arity",
            "fn id<T>(x: T) -> T { x } fn g() -> i64 { id::<i64, i64>(1) }"
        )
        .is_err());
    }

    #[test]
    fn test_wave_c1_multi_file_mod_and_aot_syscall_codegen() {
        let tmp = std::env::temp_dir().join(format!("axon_wave_c1_mod_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("mkdir tmp");
        std::fs::write(
            tmp.join("math_helper.ax"),
            "fn triple(x: i64) -> i64 { x * 3 }\n",
        )
        .expect("write helper");
        let main_path = tmp.join("main.ax");
        std::fs::write(
            &main_path,
            "mod math_helper;\n\
             fn run_calc(n: i64) -> i64 { triple(n) + 1 }\n\
             fn io_probe() -> i64 {\n\
                 let b = sys_read_byte()\n\
                 if b >= 0 { sys_write_byte(b) }\n\
                 sys_write_i64(42)\n\
                 sys_copy_fd(0, 1)\n\
             }\n",
        )
        .expect("write main");

        let (m, _) = parse_axon_file_to_poly_module(&main_path).expect("parse multi-file .ax");
        let _ = std::fs::remove_dir_all(&tmp);

        let art = compile_module_to_x86_64(&m).expect("compile multi-file + syscalls");
        assert!(art.external_tools_invoked.is_empty());
        // Verify x86-64 `syscall` opcode (`0x0F, 0x05`) is emitted in `io_probe`
        let io_off = art.symbols["io_probe"];
        assert!(
            art.code[io_off..].windows(2).any(|w| w == [0x0F, 0x05]),
            "io_probe must emit real Linux x86-64 syscall instructions"
        );
        let jit = crate::native_x86_64::NativeJitModule::from_artifact(&art).expect("jit");
        unsafe {
            let f: extern "C" fn(i64) -> i64 = jit.get_fn("run_calc").unwrap();
            assert_eq!(f(10), 31);
        }
    }

    #[test]
    fn test_wave_d1_aot_result_question_sroa_arrays_and_syscalls() {
        let src = r#"
@[verified]
fn try_div_nonzero(a: i64, b: i64) -> i64 {
    let mut r: Result<i64, i64> = Err(-99)
    if b != 0 {
        r = Ok(a / b)
    }
    let q = r?
    q + 1
}

@[verified]
fn result_methods(flag: i64) -> i64 {
    let mut r: Result<i64, i64> = Err(7)
    if flag != 0 {
        r = Ok(40)
    }
    let a = r.unwrap_or(10)
    let b = r.unwrap_err_or(2)
    let bonus = if r.is_ok() { 1 } else { 0 }
    let pen = if r.is_err() { 100 } else { 0 }
    a + b + bonus + pen
}

@[verified]
fn sroa_array_dot(k: i64) -> i64 {
    let mut buf: [i64; 4] = [10, 20, 30, 40]
    buf[2] += 5
    buf[k] = 99
    let mut sum = 0
    let mut i = 0
    while i < buf.len() {
        sum += buf[i]
        i += 1
    }
    sum
}

@[verified]
fn sroa_array_repeat() -> i64 {
    let a: [i64; 5] = [7; 5]
    a[0] + a[4] + len(a)
}

fn sys_ext_probe() -> i64 {
    let w = sys_write_fd(1, 65)
    if w < 0 {
        sys_exit(1)
    }
    0
}
"#;
        let m = parse_axon_to_poly_module("wave_d1", src).expect("parse wave_d1");
        let art = compile_module_to_x86_64(&m).expect("compile wave_d1");
        assert!(art.external_tools_invoked.is_empty());
        let probe_off = art.symbols["sys_ext_probe"];
        assert!(
            art.code[probe_off..].windows(2).any(|w| w == [0x0F, 0x05]),
            "sys_ext_probe must emit Linux x86-64 syscall instructions"
        );
        let jit = crate::native_x86_64::NativeJitModule::from_artifact(&art).expect("jit");
        unsafe {
            let f_div: extern "C" fn(i64, i64) -> i64 = jit.get_fn("try_div_nonzero").unwrap();
            assert_eq!(f_div(20, 4), 6);
            assert_eq!(f_div(20, 0), -99);

            let f_res: extern "C" fn(i64) -> i64 = jit.get_fn("result_methods").unwrap();
            assert_eq!(f_res(1), 40 + 2 + 1 + 0);
            assert_eq!(f_res(0), 10 + 7 + 0 + 100);

            let f_arr: extern "C" fn(i64) -> i64 = jit.get_fn("sroa_array_dot").unwrap();
            assert_eq!(f_arr(1), 184);
            assert_eq!(f_arr(9), 105);

            let f_rep: extern "C" fn() -> i64 = jit.get_fn("sroa_array_repeat").unwrap();
            assert_eq!(f_rep(), 7 + 7 + 5);
        }
        assert!(parse_axon_to_poly_module(
            "oob_const",
            "fn f() -> i64 { let a: [i64; 3] = [0; 3] a[3] }"
        )
        .is_err());
        assert!(parse_axon_to_poly_module(
            "res_escape",
            "fn f() -> i64 { let r: Result<i64, i64> = Ok(1) r }"
        )
        .is_err());
    }

    #[test]
    fn test_wave_e1_enum_match_cli_argv_file_io_and_str() {
        // 1. Test unboxed enum + match JIT execution
        let enum_src = r#"
enum Op { Add = 1, Sub = 2, Mul = 3 }

@[verified]
fn apply_op(op: Op, a: i64, b: i64) -> i64 {
    match op {
        Op::Add => a + b,
        Op::Sub => a - b,
        Op::Mul => a * b,
        _ => 0,
    }
}

fn test_enum() -> i64 {
    apply_op(Op::Add, 10, 5) + apply_op(Op::Mul, 3, 9)
}
"#;
        let em = parse_axon_to_poly_module("wave_e1_enum", enum_src).expect("parse enum");
        let eart = compile_module_to_x86_64(&em).expect("compile enum");
        let ejit = crate::native_x86_64::NativeJitModule::from_artifact(&eart).expect("jit");
        unsafe {
            let f: extern "C" fn() -> i64 = ejit.get_fn("test_enum").unwrap();
            assert_eq!(f(), 15 + 27);
        }

        // 2. Test real standalone zero-glibc ELF64 binary with argc/argv + file I/O + sys_write_str!
        let cli_src = r#"
@[verified]
fn main(argc: i64, argv: i64) -> i64 {
    sys_write_str(1, "ARGS=")
    sys_write_i64(argc)
    if argc >= 2 {
        sys_write_str(1, "ARG1=")
        sys_write_argv(1, argv, 1)
        sys_write_str(1, "\nB0=")
        let b0 = sys_argv_byte(argv, 1, 0)
        sys_write_byte(b0)
        sys_write_str(1, "\nFILE=")
        let fd = sys_open_argv_ro(argv, 1)
        if fd >= 0 {
            let mut ch = sys_read_fd_byte(fd)
            while ch >= 0 {
                sys_write_byte(ch)
                ch = sys_read_fd_byte(fd)
            }
            sys_close(fd)
        }
    }
    0
}
"#;
        let cm = parse_axon_to_poly_module("wave_e1_cli", cli_src).expect("parse cli");
        let cart = compile_module_to_x86_64(&cm).expect("compile cli");
        let tmp = std::env::temp_dir().join(format!("axon_wave_e1_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let elf_path = tmp.join("cli_probe");
        let data_path = tmp.join("hello.txt");
        std::fs::write(&data_path, b"AXON_E1_FILE_OK\n").unwrap();
        crate::native_elf64::write_static_elf64(&cart, "main", &elf_path, false)
            .expect("write elf64");

        let out = std::process::Command::new(&elf_path)
            .arg(&data_path)
            .output()
            .expect("exec elf64");
        assert!(out.status.success(), "stderr={}", String::from_utf8_lossy(&out.stderr));
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("ARGS=2\n"), "stdout={stdout:?}");
        assert!(stdout.contains(&format!("ARG1={}\n", data_path.display())), "stdout={stdout:?}");
        assert!(stdout.contains("B0=/\n"), "stdout={stdout:?}");
        assert!(stdout.contains("FILE=AXON_E1_FILE_OK\n"), "stdout={stdout:?}");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_wave_f2_fs_syscalls() {
        let src = r#"
@[verified]
fn main(argc: i64, argv: i64) -> i64 {
    if argc < 6 { return 2 }
    // argv: 1=dir, 2=src, 3=copy, 4=moved, 5=link
    if sys_mkdir_argv(argv, 1, 493) < 0 { return 10 }
    let fd = sys_open_argv_create(argv, 2, 420)
    if fd < 0 { return 11 }
    sys_write_str(fd, "AXON_F2_FS_OK")
    sys_close(fd)

    let rfd = sys_open_argv_ro(argv, 2)
    let wfd = sys_open_argv_create(argv, 3, 420)
    if rfd < 0 || wfd < 0 { return 12 }
    if sys_ioctl_ficlone(wfd, rfd) < 0 {
        sys_copy_fd(rfd, wfd)
    }
    sys_close(rfd)
    sys_close(wfd)

    if sys_chmod_argv(argv, 3, 493) < 0 { return 13 }
    if sys_rename_argv(argv, 3, 4) < 0 { return 14 }
    if sys_symlink_argv(argv, 4, 5) < 0 { return 15 }
    if sys_unlink_argv(argv, 2) < 0 { return 16 }
    0
}
"#;
        let m = parse_axon_to_poly_module("wave_f2_fs", src).expect("parse wave_f2_fs");
        let art = compile_module_to_x86_64(&m).expect("compile wave_f2_fs");
        let tmp = std::env::temp_dir().join(format!("axon_wave_f2_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let elf = tmp.join("fs_probe");
        crate::native_elf64::write_static_elf64(&art, "main", &elf, false).expect("write elf64");

        let d = tmp.join("sub");
        let f_src = d.join("src.txt");
        let f_cpy = d.join("cpy.txt");
        let f_mov = d.join("mov.txt");
        let f_lnk = d.join("lnk.txt");
        let out = std::process::Command::new(&elf)
            .args([&d, &f_src, &f_cpy, &f_mov, &f_lnk])
            .output()
            .expect("exec fs_probe");
        assert!(
            out.status.success(),
            "fs_probe failed rc={:?}",
            out.status.code()
        );
        assert!(d.is_dir());
        assert!(!f_src.exists(), "src should be unlinked");
        assert!(!f_cpy.exists(), "cpy should be renamed");
        assert_eq!(std::fs::read_to_string(&f_mov).unwrap(), "AXON_F2_FS_OK");
        assert_eq!(std::fs::read_to_string(&f_lnk).unwrap(), "AXON_F2_FS_OK");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&f_mov).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o755);
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_axon_wave_g3a_tier1_syscalls_elf() {
        let src = r#"
@[verified]
fn main(argc: i64, argv: i64) -> i64 {
    if argc < 3 { return 2 }
    let buf = sys_mmap_anon(65536)
    if buf <= 0 { return 10 }
    // Copy argv[1] (file path) into buf[0..]
    let mut i = 0
    while i < 512 {
        let b = sys_argv_byte(argv, 1, i)
        if b < 0 {
            sys_mem_set_u8(buf, i, 0)
            break
        }
        sys_mem_set_u8(buf, i, b)
        i = i + 1
    }
    // Create file via sys_open_cstr (O_WRONLY|O_CREAT|O_TRUNC = 577, mode 0644 = 420)
    let wfd = sys_open_cstr(buf, 577, 420)
    if wfd < 0 { return 11 }
    // Write payload via sys_mem_set_u8 + sys_write_buf
    let p = buf + 1024
    sys_mem_set_u8(p, 0, 71) // G
    sys_mem_set_u8(p, 1, 51) // 3
    sys_mem_set_u8(p, 2, 65) // A
    sys_mem_set_u8(p, 3, 10) // \n
    if sys_write_buf(wfd, p, 4) != 4 { return 12 }
    sys_close(wfd)

    // Verify i64 arena read/write
    let arr = buf + 2048
    sys_mem_set_i64(arr, 3, 123456789)
    if sys_mem_get_i64(arr, 3) != 123456789 { return 13 }

    // Verify sys_read_buf
    let rfd = sys_open_cstr(buf, 0, 0)
    if rfd < 0 { return 14 }
    let rd = buf + 4096
    if sys_read_buf(rfd, rd, 16) != 4 { return 15 }
    sys_close(rfd)
    if sys_mem_get_u8(rd, 0) != 71 || sys_mem_get_u8(rd, 2) != 65 { return 16 }

    // Verify sys_statx_cstr (stx_size at byte offset 40 = i64 index 5)
    let st = buf + 8192
    if sys_statx_cstr(buf, 0, st) != 0 { return 17 }
    if sys_mem_get_i64(st, 5) != 4 { return 18 }

    // Verify sys_getdents64 on argv[2] (dir)
    let dfd = sys_open_argv_ro(argv, 2)
    if dfd < 0 { return 19 }
    let nent = sys_getdents64(dfd, buf + 16384, 4096)
    sys_close(dfd)
    if nent <= 0 { return 20 }

    // Verify sys_getrandom + sys_nanosleep_ms
    if sys_getrandom(buf + 24576, 16) != 16 { return 21 }
    if sys_nanosleep_ms(1) < 0 { return 22 }

    // Verify sys_fork + sys_wait4_status
    let pid = sys_fork()
    if pid < 0 { return 23 }
    if pid == 0 {
        sys_exit(7)
    }
    let wst = sys_wait4_status(pid, 0)
    if wst != 8 { return 24 } // 1 + exit_code(7)

    sys_write_str(1, "G3A_SYSCALLS_OK\n")
    sys_munmap(buf, 65536)
    0
}
"#;
        let m = parse_axon_to_poly_module("wave_g3a_sys", src).expect("parse wave_g3a_sys");
        let art = compile_module_to_x86_64(&m).expect("compile wave_g3a_sys");
        let tmp = std::env::temp_dir().join(format!("axon_wave_g3a_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let elf = tmp.join("g3a_probe");
        crate::native_elf64::write_static_elf64(&art, "main", &elf, false).expect("write elf64");

        let fpath = tmp.join("probe.txt");
        let out = std::process::Command::new(&elf)
            .args([&fpath, &tmp])
            .output()
            .expect("exec g3a_probe");
        assert!(
            out.status.success(),
            "g3a_probe failed rc={:?} stderr={}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout), "G3A_SYSCALLS_OK\n");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_axon_wave_t2_0_syscalls_elf() {
        let src = r#"
@[verified]
fn copy_argv_cstr(argv: i64, idx: i64, dst: i64) -> i64 {
    let mut k = 0
    while k < 511 {
        let ch = sys_argv_byte(argv, idx, k)
        if ch <= 0 { break }
        sys_mem_set_u8(dst, k, ch)
        k += 1
    }
    sys_mem_set_u8(dst, k, 0)
    k
}

@[verified]
fn main(argc: i64, argv: i64) -> i64 {
    if argc < 7 { return 2 }
    // argv: 1=file, 2=hardlink, 3=symlink, 4=empty_dir, 5=fifo_path, 6=/bin/true
    let arena = sys_mmap_anon(65536)
    if arena <= 0 { return 10 }

    // 1. getcwd + uname + uid/gid/euid/egid + clock + statfs
    if sys_getcwd(arena, 4096) <= 0 { return 11 }
    if sys_uname(arena + 4096) != 0 { return 12 }
    if sys_getuid() < 0 || sys_getgid() < 0 || sys_geteuid() < 0 || sys_getegid() < 0 { return 13 }
    if sys_clock_realtime_sec() < 1700000000 { return 14 }

    let p_file = arena + 8192
    copy_argv_cstr(argv, 1, p_file)
    if sys_statfs_cstr(p_file, arena + 12288) != 0 { return 15 }
    if sys_utimensat_now(p_file) != 0 { return 16 }

    // 2. truncate to 3 bytes + hardlink + readlink on symlink + rmdir + mkfifo
    if sys_truncate_argv(argv, 1, 3) != 0 { return 17 }
    if sys_link_argv(argv, 1, 2) != 0 { return 18 }
    let p_sym = arena + 16384
    copy_argv_cstr(argv, 3, p_sym)
    if sys_readlink_cstr(p_sym, arena + 20480, 512) <= 0 { return 19 }
    if sys_rmdir_argv(argv, 4) != 0 { return 20 }
    // S_IFIFO | 0600 = 0x1000 | 0o600 = 4096 + 384 = 4480
    if sys_mknod_argv(argv, 5, 4480, 0) != 0 { return 21 }

    // 3. ignore SIGHUP + setpriority + chown no-op (-1, -1)
    if sys_ignore_sighup() != 0 { return 22 }
    if sys_setpriority(0) < -100 { return 23 }
    if sys_chown_argv(argv, 1, -1, -1) != 0 { return 24 }

    // 4. fork + sys_execve_vec running argv[6] (/bin/true)
    let p_true = arena + 24576
    copy_argv_cstr(argv, 6, p_true)
    let vec_ptr = arena + 28672
    sys_mem_set_i64(vec_ptr, 0, p_true)
    sys_mem_set_i64(vec_ptr, 1, 0)
    let pid = sys_fork()
    if pid < 0 { return 25 }
    if pid == 0 {
        sys_execve_vec(p_true, vec_ptr, argv)
        sys_exit(127)
    }
    if sys_wait4_status(pid, 0) != 1 { return 26 }

    sys_write_str(1, "T2_0_SYSCALLS_OK\n")
    sys_munmap(arena, 65536)
    0
}
"#;
        let m = parse_axon_to_poly_module("wave_t2_0_sys", src).expect("parse wave_t2_0_sys");
        let art = compile_module_to_x86_64(&m).expect("compile wave_t2_0_sys");
        let tmp = std::env::temp_dir().join(format!("axon_wave_t2_0_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("empty_sub")).unwrap();
        let f_orig = tmp.join("orig.txt");
        let f_hard = tmp.join("hard.txt");
        let f_sym = tmp.join("sym.txt");
        let d_empty = tmp.join("empty_sub");
        let f_fifo = tmp.join("pipe.fifo");
        std::fs::write(&f_orig, "ABCDEFGHIJ").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&f_orig, &f_sym).unwrap();

        let elf = tmp.join("t2_0_probe");
        crate::native_elf64::write_static_elf64(&art, "main", &elf, false).expect("write elf64");
        let out = std::process::Command::new(&elf)
            .args([
                f_orig.to_str().unwrap(),
                f_hard.to_str().unwrap(),
                f_sym.to_str().unwrap(),
                d_empty.to_str().unwrap(),
                f_fifo.to_str().unwrap(),
                "/bin/true",
            ])
            .output()
            .expect("exec t2_0_probe");
        assert!(
            out.status.success(),
            "t2_0_probe failed rc={:?} stderr={}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout), "T2_0_SYSCALLS_OK\n");
        assert_eq!(std::fs::read_to_string(&f_orig).unwrap(), "ABC");
        assert_eq!(std::fs::read_to_string(&f_hard).unwrap(), "ABC");
        assert!(!d_empty.exists());
        assert!(f_fifo.exists());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
