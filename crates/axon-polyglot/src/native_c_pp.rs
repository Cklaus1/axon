//! Pure AI-written C11 Preprocessor & Native C-to-PolyIR Frontend (ZERO `clang` frontend!).
//!
//! Replaces `clang -E` and `clang -emit-llvm` for C compute kernels:
//!   1. `preprocess_c`: Full comment stripping, line continuations, `#define` (object & function-like),
//!      `#undef`, `#ifdef`/`#ifndef`/`#if`/`#elif`/`#else`/`#endif`, and local `#include "..."`.
//!   2. `parse_c_to_poly_module`: Recursive-descent C11 expression/statement parser lowering directly
//!      into `PolyModule` (`PolyFunction`, `Stmt`, `Expr`) so `.c` compiles straight to x86_64 ELF64
//!      with ZERO `clang`, ZERO LLVM, ZERO `lld`, and ZERO `glibc`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use crate::error::{PolyglotError, Result};
use crate::ir::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt, UnaryOp};

fn c_parse_err(msg: impl Into<String>) -> PolyglotError {
    PolyglotError::ParseError {
        lang: "c".into(),
        line: 0,
        col: 0,
        msg: msg.into(),
    }
}

#[derive(Debug, Clone)]
struct MacroDef {
    params: Option<Vec<String>>,
    body: String,
}

/// Pure-Rust C11 preprocessor (`#define`, `#undef`, `#ifdef/#ifndef/#if/#elif/#else/#endif`, `#include`).
pub fn preprocess_c(source: &str, base_dir: Option<&Path>) -> Result<String> {
    let mut macros: HashMap<String, MacroDef> = HashMap::new();
    macros.insert(
        "__AXON_ZERO_LEGACY__".into(),
        MacroDef {
            params: None,
            body: "1".into(),
        },
    );
    macros.insert(
        "__STDC__".into(),
        MacroDef {
            params: None,
            body: "1".into(),
        },
    );
    preprocess_inner(source, base_dir, &mut macros, 0)
}

fn preprocess_inner(
    source: &str,
    base_dir: Option<&Path>,
    macros: &mut HashMap<String, MacroDef>,
    depth: usize,
) -> Result<String> {
    if depth > 32 {
        return Err(c_parse_err("C preprocessor #include depth exceeded 32"));
    }
    let joined = join_line_continuations(source);
    let stripped = strip_comments_preserving_strings(&joined);

    let mut out = String::with_capacity(stripped.len());
    // Stack of (parent_active, this_branch_active, any_branch_taken)
    let mut cond_stack: Vec<(bool, bool, bool)> = Vec::new();
    let is_active = |stk: &[(bool, bool, bool)]| stk.iter().all(|(_, a, _)| *a);

    for raw_line in stripped.lines() {
        let trimmed = raw_line.trim_start();
        if let Some(rest) = trimmed.strip_prefix('#') {
            let dir_line = rest.trim();
            let mut parts = dir_line.splitn(2, char::is_whitespace);
            let dir = parts.next().unwrap_or("");
            let arg = parts.next().unwrap_or("").trim();

            match dir {
                "ifdef" => {
                    let parent = is_active(&cond_stack);
                    let taken = parent && macros.contains_key(arg);
                    cond_stack.push((parent, taken, taken));
                }
                "ifndef" => {
                    let parent = is_active(&cond_stack);
                    let taken = parent && !macros.contains_key(arg);
                    cond_stack.push((parent, taken, taken));
                }
                "if" => {
                    let parent = is_active(&cond_stack);
                    let taken = parent && eval_pp_cond(arg, macros);
                    cond_stack.push((parent, taken, taken));
                }
                "elif" => {
                    if let Some((parent, active, any_taken)) = cond_stack.last_mut() {
                        if *parent && !*any_taken && eval_pp_cond(arg, macros) {
                            *active = true;
                            *any_taken = true;
                        } else {
                            *active = false;
                        }
                    }
                }
                "else" => {
                    if let Some((parent, active, any_taken)) = cond_stack.last_mut() {
                        if *parent && !*any_taken {
                            *active = true;
                            *any_taken = true;
                        } else {
                            *active = false;
                        }
                    }
                }
                "endif" => {
                    cond_stack.pop();
                }
                "define" if is_active(&cond_stack) => {
                    parse_define(arg, macros);
                }
                "undef" if is_active(&cond_stack) => {
                    macros.remove(arg);
                }
                "include" if is_active(&cond_stack) => {
                    if let Some(local) = arg.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
                        if let Some(dir_p) = base_dir {
                            let inc_path = dir_p.join(local);
                            let inc_src = fs::read_to_string(&inc_path).map_err(|e| {
                                c_parse_err(format!(
                                    "C preprocessor failed to #include \"{}\": {e}",
                                    inc_path.display()
                                ))
                            })?;
                            let expanded =
                                preprocess_inner(&inc_src, inc_path.parent(), macros, depth + 1)?;
                            out.push_str(&expanded);
                            out.push('\n');
                        }
                    }
                    // System headers like <stdint.h>, <stddef.h>, <stdbool.h> are built-in to the native C parser.
                }
                _ => {}
            }
            continue;
        }

        if is_active(&cond_stack) {
            let expanded = expand_macros(raw_line, macros, &mut HashSet::new());
            out.push_str(&expanded);
            out.push('\n');
        }
    }
    Ok(out)
}

fn join_line_continuations(src: &str) -> String {
    src.replace("\\\r\n", "").replace("\\\n", "")
}

fn strip_comments_preserving_strings(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'"' || b[i] == b'\'' {
            let q = b[i];
            out.push(q as char);
            i += 1;
            while i < b.len() {
                let c = b[i];
                out.push(c as char);
                i += 1;
                if c == b'\\' && i < b.len() {
                    out.push(b[i] as char);
                    i += 1;
                } else if c == q {
                    break;
                }
            }
            continue;
        }
        if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                if b[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            i = (i + 2).min(b.len());
            out.push(' ');
            continue;
        }
        out.push(b[i] as char);
        i += 1;
    }
    out
}

fn parse_define(arg: &str, macros: &mut HashMap<String, MacroDef>) {
    let bytes = arg.as_bytes();
    let mut i = 0;
    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
        i += 1;
    }
    if i == 0 {
        return;
    }
    let name = arg[..i].to_string();
    // Function-like macro ONLY if '(' immediately follows name with no whitespace
    if i < bytes.len() && bytes[i] == b'(' {
        if let Some(close_rel) = arg[i + 1..].find(')') {
            let params_str = &arg[i + 1..i + 1 + close_rel];
            let params: Vec<String> = params_str
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let body = arg[i + 2 + close_rel..].trim().to_string();
            macros.insert(
                name,
                MacroDef {
                    params: Some(params),
                    body,
                },
            );
            return;
        }
    }
    let body = arg[i..].trim().to_string();
    macros.insert(name, MacroDef { params: None, body });
}

fn expand_macros(
    line: &str,
    macros: &HashMap<String, MacroDef>,
    active: &mut HashSet<String>,
) -> String {
    let b = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'"' || b[i] == b'\'' {
            let q = b[i];
            out.push(q as char);
            i += 1;
            while i < b.len() {
                let c = b[i];
                out.push(c as char);
                i += 1;
                if c == b'\\' && i < b.len() {
                    out.push(b[i] as char);
                    i += 1;
                } else if c == q {
                    break;
                }
            }
            continue;
        }
        if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let ident = &line[start..i];
            if !active.contains(ident) {
                if let Some(m) = macros.get(ident) {
                    if let Some(ref params) = m.params {
                        let mut j = i;
                        while j < b.len() && b[j].is_ascii_whitespace() {
                            j += 1;
                        }
                        if j < b.len() && b[j] == b'(' {
                            if let Some((args, after_paren)) = parse_macro_call_args(line, j) {
                                if args.len() == params.len() {
                                    let mut subst = m.body.clone();
                                    for (p, a) in params.iter().zip(args.iter()) {
                                        let expanded_arg = expand_macros(a, macros, active);
                                        subst = replace_ident(&subst, p, &expanded_arg);
                                    }
                                    active.insert(ident.to_string());
                                    let res = expand_macros(&subst, macros, active);
                                    active.remove(ident);
                                    out.push_str(&res);
                                    i = after_paren;
                                    continue;
                                }
                            }
                        }
                    } else {
                        active.insert(ident.to_string());
                        let res = expand_macros(&m.body, macros, active);
                        active.remove(ident);
                        out.push_str(&res);
                        continue;
                    }
                }
            }
            out.push_str(ident);
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    out
}

fn parse_macro_call_args(line: &str, open_paren: usize) -> Option<(Vec<String>, usize)> {
    let b = line.as_bytes();
    let mut depth = 0usize;
    let mut args = Vec::new();
    let mut cur_start = open_paren + 1;
    let mut i = open_paren;
    while i < b.len() {
        match b[i] {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    let tail = line[cur_start..i].trim();
                    if !tail.is_empty() || !args.is_empty() {
                        args.push(tail.to_string());
                    }
                    return Some((args, i + 1));
                }
            }
            b',' if depth == 1 => {
                args.push(line[cur_start..i].trim().to_string());
                cur_start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn replace_ident(src: &str, target: &str, repl: &str) -> String {
    let b = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < b.len() {
        if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let id = &src[s..i];
            if id == target {
                out.push_str(repl);
            } else {
                out.push_str(id);
            }
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    out
}

fn eval_pp_cond(expr: &str, macros: &HashMap<String, MacroDef>) -> bool {
    // Handle `defined(NAME)` and `defined NAME` respecting identifier token boundaries.
    let mut s = expr.to_string();
    let mut search_from = 0usize;
    while search_from < s.len() {
        let Some(rel) = s[search_from..].find("defined") else {
            break;
        };
        let pos = search_from + rel;
        let before_ok = pos == 0
            || !(s.as_bytes()[pos - 1].is_ascii_alphanumeric() || s.as_bytes()[pos - 1] == b'_');
        let after_idx = pos + 7;
        let after_ok = after_idx < s.len()
            && (s.as_bytes()[after_idx].is_ascii_whitespace() || s.as_bytes()[after_idx] == b'(');
        if !before_ok || !after_ok {
            search_from = after_idx;
            continue;
        }
        let after = s[after_idx..].trim_start();
        let (name, rest_start) = if let Some(inner) = after.strip_prefix('(') {
            if let Some(close) = inner.find(')') {
                let n = inner[..close].trim().to_string();
                let consumed = (after.as_ptr() as usize - s.as_ptr() as usize) + 1 + close + 1;
                (n, consumed)
            } else {
                break;
            }
        } else {
            let end = after
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(after.len());
            let n = after[..end].to_string();
            let consumed = (after.as_ptr() as usize - s.as_ptr() as usize) + end;
            (n, consumed)
        };
        let val = if macros.contains_key(&name) { "1" } else { "0" };
        s = format!("{}{}{}", &s[..pos], val, &s[rest_start..]);
        search_from = pos + 1;
    }
    let expanded = expand_macros(&s, macros, &mut HashSet::new());
    eval_const_int_expr(expanded.trim()).unwrap_or(0) != 0
}

fn eval_const_int_expr(s: &str) -> Option<i64> {
    let s = s.trim();
    if let Some(i) = s.find("||") {
        let a = eval_const_int_expr(&s[..i])?;
        let b = eval_const_int_expr(&s[i + 2..])?;
        return Some(if a != 0 || b != 0 { 1 } else { 0 });
    }
    if let Some(i) = s.find("&&") {
        let a = eval_const_int_expr(&s[..i])?;
        let b = eval_const_int_expr(&s[i + 2..])?;
        return Some(if a != 0 && b != 0 { 1 } else { 0 });
    }
    for (op, f) in [
        ("==", (|a, b| a == b) as fn(i64, i64) -> bool),
        ("!=", |a, b| a != b),
        ("<=", |a, b| a <= b),
        (">=", |a, b| a >= b),
        ("<", |a, b| a < b),
        (">", |a, b| a > b),
    ] {
        if let Some(i) = s.find(op) {
            let a = eval_const_int_expr(&s[..i])?;
            let b = eval_const_int_expr(&s[i + op.len()..])?;
            return Some(if f(a, b) { 1 } else { 0 });
        }
    }
    if let Some(inner) = s.strip_prefix('!') {
        return Some(if eval_const_int_expr(inner)? == 0 { 1 } else { 0 });
    }
    if s.starts_with('(') && s.ends_with(')') {
        return eval_const_int_expr(&s[1..s.len() - 1]);
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        return i64::from_str_radix(hex.trim_end_matches(['u', 'U', 'l', 'L']), 16).ok();
    }
    s.trim_end_matches(['u', 'U', 'l', 'L']).parse::<i64>().ok()
}

// ============================================================================
// Pure-Rust C11 Tokenizer & Recursive-Descent Parser -> PolyModule
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
enum CTok {
    Ident(String),
    Int(i64),
    Float(f64),
    Sym(String),
    Eof,
}

fn lex_c(src: &str) -> Vec<CTok> {
    let b = src.as_bytes();
    let mut toks = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            toks.push(CTok::Ident(src[s..i].to_string()));
            continue;
        }
        if b[i].is_ascii_digit() {
            let s = i;
            let mut is_float = false;
            if b[i] == b'0' && i + 1 < b.len() && (b[i + 1] == b'x' || b[i + 1] == b'X') {
                i += 2;
                while i < b.len() && b[i].is_ascii_hexdigit() {
                    i += 1;
                }
                let hex_str = &src[s + 2..i];
                while i < b.len() && matches!(b[i], b'u' | b'U' | b'l' | b'L') {
                    i += 1;
                }
                let v = u64::from_str_radix(hex_str, 16).unwrap_or(0) as i64;
                toks.push(CTok::Int(v));
                continue;
            }
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            if i < b.len() && b[i] == b'.' {
                is_float = true;
                i += 1;
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                is_float = true;
                i += 1;
                if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
                    i += 1;
                }
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let num_slice = &src[s..i];
            while i < b.len() && matches!(b[i], b'u' | b'U' | b'l' | b'L' | b'f' | b'F') {
                if matches!(b[i], b'f' | b'F') {
                    is_float = true;
                }
                i += 1;
            }
            if is_float {
                toks.push(CTok::Float(num_slice.parse::<f64>().unwrap_or(0.0)));
            } else {
                toks.push(CTok::Int(num_slice.parse::<i64>().unwrap_or(0)));
            }
            continue;
        }
        // Multi-char operators
        let two = if i + 2 <= b.len() { &src[i..i + 2] } else { "" };
        let three = if i + 3 <= b.len() { &src[i..i + 3] } else { "" };
        if matches!(three, "<<=" | ">>=") {
            toks.push(CTok::Sym(three.to_string()));
            i += 3;
            continue;
        }
        if matches!(
            two,
            "==" | "!="
                | "<="
                | ">="
                | "&&"
                | "||"
                | "<<"
                | ">>"
                | "+="
                | "-="
                | "*="
                | "/="
                | "%="
                | "&="
                | "|="
                | "^="
                | "++"
                | "--"
        ) {
            toks.push(CTok::Sym(two.to_string()));
            i += 2;
            continue;
        }
        toks.push(CTok::Sym((b[i] as char).to_string()));
        i += 1;
    }
    toks.push(CTok::Eof);
    toks
}

struct CParser {
    toks: Vec<CTok>,
    pos: usize,
}

impl CParser {
    fn peek(&self) -> &CTok {
        self.toks.get(self.pos).unwrap_or(&CTok::Eof)
    }

    fn next(&mut self) -> CTok {
        let t = self.peek().clone();
        if self.pos < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn eat_sym(&mut self, s: &str) -> bool {
        if matches!(self.peek(), CTok::Sym(x) if x == s) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect_sym(&mut self, s: &str) -> Result<()> {
        if self.eat_sym(s) {
            Ok(())
        } else {
            Err(c_parse_err(format!(
                "C parser expected '{s}', found {:?}",
                self.peek()
            )))
        }
    }

    fn expect_ident(&mut self) -> Result<String> {
        match self.next() {
            CTok::Ident(s) => Ok(s),
            other => Err(c_parse_err(format!(
                "C parser expected identifier, found {other:?}"
            ))),
        }
    }

    fn is_type_keyword(s: &str) -> bool {
        matches!(
            s,
            "void"
                | "bool"
                | "_Bool"
                | "char"
                | "short"
                | "int"
                | "long"
                | "signed"
                | "unsigned"
                | "float"
                | "double"
                | "int8_t"
                | "uint8_t"
                | "int32_t"
                | "uint32_t"
                | "int64_t"
                | "uint64_t"
                | "size_t"
                | "const"
                | "volatile"
                | "restrict"
                | "__restrict"
                | "__restrict__"
                | "static"
                | "inline"
                | "__inline__"
                | "extern"
        )
    }

    fn parse_type(&mut self) -> Result<PolyType> {
        let mut parts = Vec::new();
        while let CTok::Ident(id) = self.peek() {
            if Self::is_type_keyword(id) {
                parts.push(id.clone());
                self.pos += 1;
            } else {
                break;
            }
        }
        let mut is_ptr = false;
        while self.eat_sym("*") {
            is_ptr = true;
            while let CTok::Ident(id) = self.peek() {
                if matches!(
                    id.as_str(),
                    "const" | "volatile" | "restrict" | "__restrict" | "__restrict__"
                ) {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        let filtered: Vec<&str> = parts
            .iter()
            .map(|s| s.as_str())
            .filter(|s| {
                !matches!(
                    *s,
                    "const"
                        | "volatile"
                        | "restrict"
                        | "__restrict"
                        | "__restrict__"
                        | "static"
                        | "inline"
                        | "__inline__"
                        | "extern"
                )
            })
            .collect();
        let joined = filtered.join(" ");
        let ty = match (joined.as_str(), is_ptr) {
            (
                "int64_t" | "uint64_t" | "long" | "long long" | "unsigned long"
                | "unsigned long long" | "size_t",
                false,
            ) => PolyType::I64,
            ("int32_t" | "int" | "signed" | "signed int", false) => PolyType::I32,
            ("uint32_t" | "unsigned" | "unsigned int", false) => PolyType::U32,
            ("double", false) => PolyType::F64,
            ("float", false) => PolyType::F32,
            ("bool" | "_Bool", false) => PolyType::Bool,
            ("void", false) => PolyType::Void,
            ("int64_t" | "uint64_t" | "long" | "long long", true) => PolyType::PtrI64,
            ("int32_t" | "int" | "uint32_t", true) => PolyType::PtrI32,
            ("double", true) => PolyType::PtrF64,
            ("float", true) => PolyType::PtrF32,
            ("uint8_t" | "int8_t" | "char" | "unsigned char" | "void", true) => PolyType::PtrU8,
            _ => {
                return Err(c_parse_err(format!(
                    "C parser unsupported type '{joined}' (ptr={is_ptr})"
                )));
            }
        };
        Ok(ty)
    }

    fn parse_module(&mut self, name: &str) -> Result<PolyModule> {
        let mut m = PolyModule::new(name);
        while !matches!(self.peek(), CTok::Eof) {
            let ret_type = self.parse_type()?;
            let fn_name = self.expect_ident()?;
            self.expect_sym("(")?;
            let mut params = Vec::new();
            if !self.eat_sym(")") {
                loop {
                    if matches!(self.peek(), CTok::Ident(id) if id == "void")
                        && matches!(self.toks.get(self.pos + 1), Some(CTok::Sym(s)) if s == ")")
                    {
                        self.pos += 1;
                        break;
                    }
                    let mut pty = self.parse_type()?;
                    let pname = self.expect_ident()?;
                    if self.eat_sym("[") {
                        self.expect_sym("]")?;
                        pty = match pty {
                            PolyType::I64 => PolyType::PtrI64,
                            PolyType::F64 => PolyType::PtrF64,
                            PolyType::I32 | PolyType::U32 => PolyType::PtrI32,
                            PolyType::F32 => PolyType::PtrF32,
                            other => other,
                        };
                    }
                    params.push(Param::new(pname, pty));
                    if !self.eat_sym(",") {
                        break;
                    }
                }
                self.expect_sym(")")?;
            }
            if self.eat_sym(";") {
                // Forward declaration — skip
                continue;
            }
            let body = self.parse_block()?;
            m.functions.push(PolyFunction {
                name: fn_name,
                source_lang: SourceLang::C,
                params,
                ret_type,
                noalias: true,
                pure: false,
                fast_math: false,
                gpu_kernel: false,
                body,
            });
        }
        Ok(m)
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>> {
        self.expect_sym("{")?;
        let mut stmts = Vec::new();
        while !self.eat_sym("}") {
            if matches!(self.peek(), CTok::Eof) {
                return Err(c_parse_err("unterminated '{' block in C source"));
            }
            stmts.push(self.parse_stmt()?);
        }
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt> {
        if let CTok::Ident(id) = self.peek().clone() {
            match id.as_str() {
                "return" => {
                    self.pos += 1;
                    if self.eat_sym(";") {
                        return Ok(Stmt::Return { value: None });
                    }
                    let e = self.parse_expr()?;
                    self.expect_sym(";")?;
                    return Ok(Stmt::Return { value: Some(e) });
                }
                "break" => {
                    self.pos += 1;
                    self.expect_sym(";")?;
                    return Ok(Stmt::Break);
                }
                "continue" => {
                    self.pos += 1;
                    self.expect_sym(";")?;
                    return Ok(Stmt::Continue);
                }
                "if" => {
                    self.pos += 1;
                    self.expect_sym("(")?;
                    let cond = self.parse_expr()?;
                    self.expect_sym(")")?;
                    let then_body = self.parse_stmt_or_block()?;
                    let else_body = if matches!(self.peek(), CTok::Ident(w) if w == "else") {
                        self.pos += 1;
                        self.parse_stmt_or_block()?
                    } else {
                        Vec::new()
                    };
                    return Ok(Stmt::If {
                        cond,
                        then_body,
                        else_body,
                    });
                }
                "while" => {
                    self.pos += 1;
                    self.expect_sym("(")?;
                    let cond = self.parse_expr()?;
                    self.expect_sym(")")?;
                    let body = self.parse_stmt_or_block()?;
                    return Ok(Stmt::While { cond, body });
                }
                "for" => {
                    self.pos += 1;
                    self.expect_sym("(")?;
                    let init = if self.eat_sym(";") {
                        None
                    } else {
                        Some(self.parse_simple_stmt()?)
                    };
                    let cond = if self.eat_sym(";") {
                        Expr::BoolLit { value: true }
                    } else {
                        let c = self.parse_expr()?;
                        self.expect_sym(";")?;
                        c
                    };
                    let step = if self.eat_sym(")") {
                        None
                    } else {
                        let s = self.parse_assign_or_expr_no_semi()?;
                        self.expect_sym(")")?;
                        Some(s)
                    };
                    let mut body = self.parse_stmt_or_block()?;
                    if let Some(st) = step {
                        // Ensure `continue;` inside this `for` body executes `step` before re-checking `cond`
                        // (without rewriting `continue;` inside nested inner loops).
                        body = inject_step_before_continue(body, &st);
                        body.push(st);
                    }
                    let while_stmt = Stmt::While { cond, body };
                    if let Some(init_stmt) = init {
                        // Emit as `if (true) { init; while (cond) { ... } }` so we return a single Stmt
                        return Ok(Stmt::If {
                            cond: Expr::BoolLit { value: true },
                            then_body: vec![init_stmt, while_stmt],
                            else_body: Vec::new(),
                        });
                    }
                    return Ok(while_stmt);
                }
                s if Self::is_type_keyword(s) => {
                    let ty = self.parse_type()?;
                    let mut decls = Vec::new();
                    loop {
                        let name = self.expect_ident()?;
                        let init = if self.eat_sym("=") {
                            self.parse_expr()?
                        } else if ty.is_float() {
                            Expr::FloatLit { value: 0.0 }
                        } else {
                            Expr::IntLit { value: 0 }
                        };
                        decls.push(Stmt::VarDecl {
                            name,
                            ty: Some(ty),
                            init,
                        });
                        if !self.eat_sym(",") {
                            break;
                        }
                    }
                    self.expect_sym(";")?;
                    if decls.len() == 1 {
                        return Ok(decls.pop().unwrap());
                    }
                    return Ok(Stmt::If {
                        cond: Expr::BoolLit { value: true },
                        then_body: decls,
                        else_body: Vec::new(),
                    });
                }
                _ => {}
            }
        }
        self.parse_simple_stmt()
    }

    fn parse_stmt_or_block(&mut self) -> Result<Vec<Stmt>> {
        if matches!(self.peek(), CTok::Sym(s) if s == "{") {
            self.parse_block()
        } else {
            Ok(vec![self.parse_stmt()?])
        }
    }

    fn parse_simple_stmt(&mut self) -> Result<Stmt> {
        if let CTok::Ident(id) = self.peek().clone() {
            if Self::is_type_keyword(&id) {
                let ty = self.parse_type()?;
                let name = self.expect_ident()?;
                let init = if self.eat_sym("=") {
                    self.parse_expr()?
                } else {
                    Expr::IntLit { value: 0 }
                };
                self.expect_sym(";")?;
                return Ok(Stmt::VarDecl {
                    name,
                    ty: Some(ty),
                    init,
                });
            }
        }
        let st = self.parse_assign_or_expr_no_semi()?;
        self.expect_sym(";")?;
        Ok(st)
    }

    fn parse_assign_or_expr_no_semi(&mut self) -> Result<Stmt> {
        let save = self.pos;
        if let CTok::Ident(name) = self.peek().clone() {
            self.pos += 1;
            if self.eat_sym("[") {
                let idx = self.parse_expr()?;
                self.expect_sym("]")?;
                if self.eat_sym("=") {
                    let val = self.parse_expr()?;
                    return Ok(Stmt::IndexAssign {
                        array: name,
                        index: idx,
                        value: val,
                    });
                }
                self.pos = save;
            } else if self.eat_sym("=") {
                let val = self.parse_expr()?;
                return Ok(Stmt::Assign { name, value: val });
            } else if self.eat_sym("++") {
                return Ok(Stmt::Assign {
                    name: name.clone(),
                    value: Expr::bin(BinOp::Add, Expr::var(name), Expr::int(1)),
                });
            } else if self.eat_sym("--") {
                return Ok(Stmt::Assign {
                    name: name.clone(),
                    value: Expr::bin(BinOp::Sub, Expr::var(name), Expr::int(1)),
                });
            } else if let CTok::Sym(op) = self.peek().clone() {
                let bin = match op.as_str() {
                    "+=" => Some(BinOp::Add),
                    "-=" => Some(BinOp::Sub),
                    "*=" => Some(BinOp::Mul),
                    "/=" => Some(BinOp::Div),
                    "%=" => Some(BinOp::Mod),
                    "&=" => Some(BinOp::BitAnd),
                    "|=" => Some(BinOp::BitOr),
                    "^=" => Some(BinOp::BitXor),
                    "<<=" => Some(BinOp::Shl),
                    ">>=" => Some(BinOp::Shr),
                    _ => None,
                };
                if let Some(bop) = bin {
                    self.pos += 1;
                    let rhs = self.parse_expr()?;
                    return Ok(Stmt::Assign {
                        name: name.clone(),
                        value: Expr::bin(bop, Expr::var(name), rhs),
                    });
                }
                self.pos = save;
            } else {
                self.pos = save;
            }
        }
        // Handle prefix `++i` / `--i`
        if self.eat_sym("++") {
            let name = self.expect_ident()?;
            return Ok(Stmt::Assign {
                name: name.clone(),
                value: Expr::bin(BinOp::Add, Expr::var(name), Expr::int(1)),
            });
        }
        if self.eat_sym("--") {
            let name = self.expect_ident()?;
            return Ok(Stmt::Assign {
                name: name.clone(),
                value: Expr::bin(BinOp::Sub, Expr::var(name), Expr::int(1)),
            });
        }
        Ok(Stmt::ExprStmt {
            expr: self.parse_expr()?,
        })
    }

    fn parse_expr(&mut self) -> Result<Expr> {
        let cond = self.parse_or()?;
        if self.eat_sym("?") {
            let then_e = self.parse_expr()?;
            self.expect_sym(":")?;
            let else_e = self.parse_expr()?;
            return Ok(Expr::Select {
                cond: Box::new(cond),
                then_expr: Box::new(then_e),
                else_expr: Box::new(else_e),
            });
        }
        Ok(cond)
    }

    fn parse_or(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_and()?;
        while self.eat_sym("||") {
            let rhs = self.parse_and()?;
            lhs = Expr::bin(BinOp::Or, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_bitor()?;
        while self.eat_sym("&&") {
            let rhs = self.parse_bitor()?;
            lhs = Expr::bin(BinOp::And, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_bitor(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_bitxor()?;
        while self.eat_sym("|") {
            let rhs = self.parse_bitxor()?;
            lhs = Expr::bin(BinOp::BitOr, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_bitand()?;
        while self.eat_sym("^") {
            let rhs = self.parse_bitand()?;
            lhs = Expr::bin(BinOp::BitXor, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_eq()?;
        while self.eat_sym("&") {
            let rhs = self.parse_eq()?;
            lhs = Expr::bin(BinOp::BitAnd, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_eq(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_rel()?;
        loop {
            if self.eat_sym("==") {
                let rhs = self.parse_rel()?;
                lhs = Expr::bin(BinOp::Eq, lhs, rhs);
            } else if self.eat_sym("!=") {
                let rhs = self.parse_rel()?;
                lhs = Expr::bin(BinOp::Ne, lhs, rhs);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_rel(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_shift()?;
        loop {
            if self.eat_sym("<=") {
                lhs = Expr::bin(BinOp::Le, lhs, self.parse_shift()?);
            } else if self.eat_sym(">=") {
                lhs = Expr::bin(BinOp::Ge, lhs, self.parse_shift()?);
            } else if self.eat_sym("<") {
                lhs = Expr::bin(BinOp::Lt, lhs, self.parse_shift()?);
            } else if self.eat_sym(">") {
                lhs = Expr::bin(BinOp::Gt, lhs, self.parse_shift()?);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_add()?;
        loop {
            if self.eat_sym("<<") {
                lhs = Expr::bin(BinOp::Shl, lhs, self.parse_add()?);
            } else if self.eat_sym(">>") {
                lhs = Expr::bin(BinOp::Shr, lhs, self.parse_add()?);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_mul()?;
        loop {
            if self.eat_sym("+") {
                lhs = Expr::bin(BinOp::Add, lhs, self.parse_mul()?);
            } else if self.eat_sym("-") {
                lhs = Expr::bin(BinOp::Sub, lhs, self.parse_mul()?);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_unary()?;
        loop {
            if self.eat_sym("*") {
                lhs = Expr::bin(BinOp::Mul, lhs, self.parse_unary()?);
            } else if self.eat_sym("/") {
                lhs = Expr::bin(BinOp::Div, lhs, self.parse_unary()?);
            } else if self.eat_sym("%") {
                lhs = Expr::bin(BinOp::Mod, lhs, self.parse_unary()?);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr> {
        if self.eat_sym("-") {
            return Ok(Expr::unary(UnaryOp::Neg, self.parse_unary()?));
        }
        if self.eat_sym("!") {
            return Ok(Expr::unary(UnaryOp::Not, self.parse_unary()?));
        }
        if self.eat_sym("~") {
            return Ok(Expr::unary(UnaryOp::BitNot, self.parse_unary()?));
        }
        // C cast `(type)expr`
        if matches!(self.peek(), CTok::Sym(s) if s == "(") {
            if let Some(CTok::Ident(id)) = self.toks.get(self.pos + 1) {
                if Self::is_type_keyword(id) {
                    let save = self.pos;
                    self.pos += 1;
                    if let Ok(target) = self.parse_type() {
                        if self.eat_sym(")") {
                            let inner = self.parse_unary()?;
                            return Ok(Expr::Cast {
                                expr: Box::new(inner),
                                target,
                            });
                        }
                    }
                    self.pos = save;
                }
            }
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr> {
        let mut expr = self.parse_primary()?;
        loop {
            if self.eat_sym("[") {
                let idx = self.parse_expr()?;
                self.expect_sym("]")?;
                expr = Expr::Index {
                    base: Box::new(expr),
                    index: Box::new(idx),
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr> {
        match self.next() {
            CTok::Int(v) => Ok(Expr::IntLit { value: v }),
            CTok::Float(v) => Ok(Expr::FloatLit { value: v }),
            CTok::Ident(id) => {
                if id == "true" {
                    return Ok(Expr::BoolLit { value: true });
                }
                if id == "false" {
                    return Ok(Expr::BoolLit { value: false });
                }
                if self.eat_sym("(") {
                    let mut args = Vec::new();
                    if !self.eat_sym(")") {
                        loop {
                            args.push(self.parse_expr()?);
                            if !self.eat_sym(",") {
                                break;
                            }
                        }
                        self.expect_sym(")")?;
                    }
                    return Ok(Expr::Call { callee: id, args });
                }
                Ok(Expr::Var { name: id })
            }
            CTok::Sym(ref s) if s == "(" => {
                let e = self.parse_expr()?;
                self.expect_sym(")")?;
                Ok(e)
            }
            other => Err(c_parse_err(format!(
                "C parser unexpected token {other:?}"
            ))),
        }
    }
}

/// Preprocess and parse C source directly into `PolyModule` with ZERO `clang` invocations.
pub fn parse_c_to_poly_module(
    module_name: &str,
    source: &str,
    base_dir: Option<&Path>,
) -> Result<PolyModule> {
    let pp = preprocess_c(source, base_dir)?;
    let toks = lex_c(&pp);
    let mut parser = CParser { toks, pos: 0 };
    parser.parse_module(module_name)
}

/// Rewrite direct `Stmt::Continue` inside a C `for`-loop body to execute `step` first (skipping inner loops).
fn inject_step_before_continue(stmts: Vec<Stmt>, step: &Stmt) -> Vec<Stmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        match s {
            Stmt::Continue => {
                out.push(step.clone());
                out.push(Stmt::Continue);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => out.push(Stmt::If {
                cond,
                then_body: inject_step_before_continue(then_body, step),
                else_body: inject_step_before_continue(else_body, step),
            }),
            // Do not rewrite `continue` belonging to nested `While` or `ForRange` loops.
            other => out.push(other),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_elf64::write_static_elf64;
    use crate::native_x86_64::{compile_module_to_x86_64, NativeJitModule};
    use std::process::Command;

    #[test]
    fn test_zero_clang_c11_preprocess_compile_and_execute_elf64() {
        let c_src = r#"
#include <stdint.h>
#define SCALE 3
#define ADD_MUL(a, b) (((a) + (b)) * SCALE)
#ifdef __AXON_ZERO_LEGACY__
#define BONUS 7
#else
#define BONUS 999
#endif

int64_t sum_scaled(const int64_t *arr, int64_t n) {
    int64_t acc = 0;
    for (int64_t i = 0; i < n; i++) {
        acc += ADD_MUL(arr[i], i);
    }
    return acc + BONUS;
}

int64_t main(void) {
    int64_t s = 0;
    for (int64_t i = 1; i <= 10; i++) {
        s += ADD_MUL(i, 1);
    }
    return s + BONUS;
}
"#;
        let m = parse_c_to_poly_module("c_zero_test", c_src, None).expect("parse C zero-clang");
        assert_eq!(m.functions.len(), 2);
        let art = compile_module_to_x86_64(&m).expect("compile C zero-llvm");
        assert!(art.external_tools_invoked.is_empty());

        // 1. In-memory JIT test on pointer array
        let jit = NativeJitModule::from_artifact(&art).unwrap();
        unsafe {
            let f: extern "C" fn(*const i64, i64) -> i64 = jit.get_fn("sum_scaled").unwrap();
            let data = [10i64, 20, 30, 40];
            // ((10+0)+(20+1)+(30+2)+(40+3))*3 + 7 = (10+21+32+43)*3 + 7 = 106*3 + 7 = 325
            assert_eq!(f(data.as_ptr(), 4), 325);
        }

        // 2. Standalone zero-glibc static ELF64 execution test
        let out_path = std::env::temp_dir().join(format!(
            "axon_zero_c_elf64_{}",
            std::process::id()
        ));
        let rcpt = write_static_elf64(&art, "main", &out_path, true).unwrap();
        assert!(rcpt.external_tools_invoked.is_empty());
        let run = Command::new(&out_path).output().unwrap();
        let _ = fs::remove_file(&out_path);
        assert!(run.status.success());
        // sum_{i=1..10} (i+1)*3 + 7 = (2+3+...+11)*3 + 7 = 65*3 + 7 = 202
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "202");
    }

    #[test]
    fn test_c_for_loop_continue_executes_step_and_defined_token_boundary() {
        let c_src = r#"
#define is_defined 1
#if is_defined && defined(is_defined)
int64_t sum_odd(int64_t n) {
    int64_t s = 0;
    for (int64_t i = 0; i < n; i++) {
        if ((i % 2) == 0) {
            continue;
        }
        s += i;
    }
    return s;
}
#endif
"#;
        let m = parse_c_to_poly_module("c_continue_test", c_src, None).expect("parse C continue");
        let art = compile_module_to_x86_64(&m).expect("compile C continue");
        let jit = NativeJitModule::from_artifact(&art).unwrap();
        unsafe {
            let f: extern "C" fn(i64) -> i64 = jit.get_fn("sum_odd").unwrap();
            assert_eq!(f(10), 25); // 1+3+5+7+9 = 25
        }
    }
}
