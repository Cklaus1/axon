//! Tier 3A — Hybrid Hot-Region Outlining, Speculative Deopt Guards & Host Callback Trampolines.
//!
//! Scans real, unmodified dynamic Python or TypeScript source files containing arbitrary
//! Tier-3C outer code (I/O, async/await, JSON, dicts, HTTP, eval, exceptions), extracts ONLY
//! the compilable Tier 0–2 hot functions/loops into a native `PolyModule` (optionally wrapped
//! with speculative `Stmt::DeoptGuard` bailouts and typed `Expr::HostCallback` slow-path hooks),
//! explicitly delegates Tier-3C functions back to the host runtime, and emits a runnable
//! `ctypes` host fallback wrapper with `WrongAcc == 0` equivalence.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::frontend_python::parse_python;
use crate::frontend_ts::parse_typescript;
use crate::ir::{CapabilityTier, Expr, PolyFunction, PolyModule, PolyType, Stmt};

/// Disposition of each top-level function analyzed by the Tier-3A hybrid outliner.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "disposition", rename_all = "snake_case")]
pub enum OutlineDisposition {
    OutlinedNative {
        tier: CapabilityTier,
        deopt_guarded: bool,
    },
    DelegatedTier3C {
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutlinedFnReport {
    pub name: String,
    pub disposition: OutlineDisposition,
}

/// Complete output of Tier-3A hybrid hot-region outlining.
#[derive(Debug, Clone)]
pub struct OutlinePlan {
    pub module: PolyModule,
    pub functions: Vec<OutlinedFnReport>,
    pub host_wrapper_source: String,
}

impl OutlinePlan {
    pub fn outlined_count(&self) -> usize {
        self.functions
            .iter()
            .filter(|f| matches!(f.disposition, OutlineDisposition::OutlinedNative { .. }))
            .count()
    }

    pub fn delegated_tier3c_count(&self) -> usize {
        self.functions
            .iter()
            .filter(|f| matches!(f.disposition, OutlineDisposition::DelegatedTier3C { .. }))
            .count()
    }
}

const PY_TIER3C_MARKERS: &[(&str, &str)] = &[
    ("async def ", "async_coroutine_host_only"),
    ("await ", "async_await_host_only"),
    ("eval(", "dynamic_eval_host_only"),
    ("exec(", "dynamic_exec_host_only"),
    ("open(", "host_filesystem_io"),
    ("try:", "exception_handling_host_only"),
    ("raise ", "exception_handling_host_only"),
    ("yield ", "dynamic_generator_needs_tier3b_or_host"),
    ("json.", "dynamic_json_stdlib_host_only"),
    ("requests.", "network_io_host_only"),
    ("subprocess.", "process_io_host_only"),
    ("dict(", "dynamic_dict_gc_host_only"),
    ("print(", "host_stdout_io"),
];

const TS_TIER3C_MARKERS: &[(&str, &str)] = &[
    ("async function", "async_promise_host_only"),
    ("await ", "async_await_host_only"),
    ("eval(", "dynamic_eval_host_only"),
    ("new Proxy", "dynamic_proxy_host_only"),
    ("new Map", "dynamic_map_gc_host_only"),
    ("new Set", "dynamic_set_gc_host_only"),
    ("fetch(", "network_io_host_only"),
    ("require(", "dynamic_module_loader_host_only"),
    ("try {", "exception_handling_host_only"),
    ("console.", "host_console_io"),
    ("JSON.", "dynamic_json_stdlib_host_only"),
];

/// Wrap an existing `I64` or `F64` `PolyFunction` with one or more speculative Tier-3A
/// `Stmt::DeoptGuard` predicates, rewriting its return type to `DeoptI64` or `DeoptF64`.
///
/// On guard failure, the compiled native function returns `{ deopted: true, value: 0, reason_id }`
/// with zero side effects so the host runtime seamlessly executes the unoptimized fallback.
pub fn wrap_function_with_deopt_guards(
    func: &PolyFunction,
    guards: Vec<(Expr, i32)>,
) -> Option<PolyFunction> {
    let deopt_ty = match func.ret_type {
        PolyType::I64 => PolyType::DeoptI64,
        PolyType::F64 => PolyType::DeoptF64,
        _ => return None,
    };

    let mut new_body: Vec<Stmt> = guards
        .into_iter()
        .map(|(cond, reason_id)| Stmt::DeoptGuard { cond, reason_id })
        .collect();
    for s in &func.body {
        new_body.push(rewrite_returns_to_deopt_ok(s, deopt_ty));
    }

    Some(PolyFunction {
        name: format!("{}_guarded", func.name),
        source_lang: func.source_lang,
        params: func.params.clone(),
        ret_type: deopt_ty,
        noalias: func.noalias,
        pure: func.pure,
        fast_math: func.fast_math,
        gpu_kernel: false,
        body: new_body,
    })
}

fn rewrite_returns_to_deopt_ok(stmt: &Stmt, deopt_ty: PolyType) -> Stmt {
    match stmt {
        Stmt::Return { value } => {
            let inner = value.clone().unwrap_or_else(|| {
                if deopt_ty == PolyType::DeoptF64 {
                    Expr::float(0.0)
                } else {
                    Expr::int(0)
                }
            });
            Stmt::Return {
                value: Some(Expr::DeoptOk {
                    value: Box::new(inner),
                    deopt_ty,
                }),
            }
        }
        Stmt::If {
            cond,
            then_body,
            else_body,
        } => Stmt::If {
            cond: cond.clone(),
            then_body: then_body
                .iter()
                .map(|s| rewrite_returns_to_deopt_ok(s, deopt_ty))
                .collect(),
            else_body: else_body
                .iter()
                .map(|s| rewrite_returns_to_deopt_ok(s, deopt_ty))
                .collect(),
        },
        Stmt::While { cond, body } => Stmt::While {
            cond: cond.clone(),
            body: body
                .iter()
                .map(|s| rewrite_returns_to_deopt_ok(s, deopt_ty))
                .collect(),
        },
        Stmt::ForRange {
            var,
            start,
            end,
            step,
            body,
        } => Stmt::ForRange {
            var: var.clone(),
            start: start.clone(),
            end: end.clone(),
            step: step.clone(),
            body: body
                .iter()
                .map(|s| rewrite_returns_to_deopt_ok(s, deopt_ty))
                .collect(),
        },
        other => other.clone(),
    }
}

/// Conservatively infer scalar numeric (`int` / `float`) annotations for untyped Python
/// hot-loop / recursive functions (e.g. `def sum_sq(n): ...`) so Tier-3A can outline them
/// into native LLVM without requiring manual type hints.
///
/// Strictly fail-closed (`WrongAcc == 0`):
/// - Only triggers on functions with a loop (`for`/`while`) or recursive self-call.
/// - Rejects strings, containers (`[]`/`{}`), attribute access, tuple returns, default/`*args`.
/// - Runtime `ctypes` wrapper still validates every argument and falls back to CPython on any
///   type mismatch or 64-bit overflow.
fn try_infer_untyped_python_hot_fn(fn_name: &str, block: &str) -> Option<String> {
    let mut lines = block.lines();
    let header = lines.next()?.trim_end();
    if !header.starts_with("def ") || !header.ends_with(':') {
        return None;
    }
    let body_lines: Vec<&str> = lines.collect();
    if body_lines.is_empty() {
        return None;
    }
    let body = body_lines.join("\n");

    // Must actually be a hot loop or recursive function (avoid touching trivial duck-typed helpers).
    let is_hot = body.contains("for ")
        || body.contains("while ")
        || body.contains(&format!("{fn_name}("));
    if !is_hot {
        return None;
    }

    // Must return a single value (not bare return or tuple return).
    let mut has_value_return = false;
    for bl in &body_lines {
        let t = bl.trim();
        if let Some(rest) = t.strip_prefix("return ") {
            if rest.trim().is_empty() || rest.contains(',') || rest.trim() == "None" {
                return None;
            }
            has_value_return = true;
        } else if t == "return" {
            return None;
        }
    }
    if !has_value_return {
        return None;
    }

    // Reject dynamic / container / string / attribute constructs fail-closed.
    for forbidden in [
        "\"", "'", "[", "]", "{", "}", "import ", "lambda ", "global ", "nonlocal ", "None",
        "class ", "with ",
    ] {
        if body.contains(forbidden) {
            return None;
        }
    }

    // Reject any `.` that is NOT a decimal point inside a float literal (`digit.digit`).
    let bbytes = body.as_bytes();
    let mut has_float_lit = false;
    for (idx, &ch) in bbytes.iter().enumerate() {
        if ch == b'.' {
            let prev_digit = idx > 0 && bbytes[idx - 1].is_ascii_digit();
            let next_digit = idx + 1 < bbytes.len() && bbytes[idx + 1].is_ascii_digit();
            if prev_digit && next_digit {
                has_float_lit = true;
            } else {
                return None;
            }
        }
    }

    // Detect single `/` (Python float true-division) vs `//` (integer floor-division).
    let mut has_true_div = false;
    let mut i = 0usize;
    while i < bbytes.len() {
        if bbytes[i] == b'/' {
            if i + 1 < bbytes.len() && bbytes[i + 1] == b'/' {
                i += 2;
                continue;
            }
            has_true_div = true;
        }
        i += 1;
    }

    // Parse `def fn_name(params)[ -> ret]:`
    let lp = header.find('(')?;
    let rp = header.rfind(')')?;
    if rp < lp {
        return None;
    }
    let params_raw = header[lp + 1..rp].trim();
    let after_rp = header[rp + 1..header.len() - 1].trim();
    let explicit_ret = after_rp.strip_prefix("->").map(|s| s.trim().to_string());
    if let Some(ref r) = explicit_ret {
        if !matches!(r.as_str(), "int" | "float" | "bool") {
            return None;
        }
    }

    if params_raw.contains('*') || params_raw.contains('=') || params_raw.contains('/') {
        return None;
    }

    let mut is_float_fn = has_float_lit
        || has_true_div
        || explicit_ret.as_deref() == Some("float");

    let mut parsed_params: Vec<(String, Option<String>)> = Vec::new();
    if !params_raw.is_empty() {
        for part in params_raw.split(',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            if let Some((pname, pty)) = p.split_once(':') {
                let pname = pname.trim();
                let pty = pty.trim();
                if pname == "self" || pname == "cls" || !matches!(pty, "int" | "float" | "bool") {
                    return None;
                }
                if pty == "float" {
                    is_float_fn = true;
                }
                parsed_params.push((pname.to_string(), Some(pty.to_string())));
            } else {
                if p == "self"
                    || p == "cls"
                    || !p.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                {
                    return None;
                }
                parsed_params.push((p.to_string(), None));
            }
        }
    }

    // Only rewrite if at least one parameter or return type was missing.
    if explicit_ret.is_some() && parsed_params.iter().all(|(_, ty)| ty.is_some()) {
        return None;
    }

    let mut annotated_params = Vec::with_capacity(parsed_params.len());
    for (pname, existing_ty) in parsed_params {
        let ty = if let Some(t) = existing_ty {
            t
        } else {
            let used_in_range = body.contains(&format!("range({pname})"))
                || body.contains(&format!("range(0, {pname})"))
                || body.contains(&format!("range(1, {pname}"))
                || body.contains(&format!(", {pname})"))
                || body.contains(&format!(", {pname} +"));
            if used_in_range || !is_float_fn {
                "int".to_string()
            } else {
                "float".to_string()
            }
        };
        annotated_params.push(format!("{pname}: {ty}"));
    }
    let ret_ty = explicit_ret.unwrap_or_else(|| {
        if is_float_fn {
            "float".to_string()
        } else {
            "int".to_string()
        }
    });

    let new_header = format!("def {fn_name}({}) -> {ret_ty}:", annotated_params.join(", "));
    Some(format!("{new_header}\n{body}"))
}

/// Split a dynamic Python module into top-level function blocks `(name, raw_source)`.
fn extract_python_top_level_defs(source: &str) -> Vec<(String, String)> {
    let lines: Vec<&str> = source.lines().collect();
    let mut blocks = Vec::new();
    let mut i = 0usize;

    while i < lines.len() {
        let line = lines[i];
        let is_top_def = line.starts_with("def ") || line.starts_with("async def ");
        let is_top_dec = line.starts_with('@');

        if is_top_dec || is_top_def {
            let start = i;
            if is_top_dec {
                while i < lines.len() && lines[i].starts_with('@') {
                    i += 1;
                }
            }
            if i >= lines.len()
                || !(lines[i].starts_with("def ") || lines[i].starts_with("async def "))
            {
                i = start + 1;
                continue;
            }
            let def_line = lines[i];
            let after_def = def_line
                .strip_prefix("async def ")
                .or_else(|| def_line.strip_prefix("def "))
                .unwrap_or("");
            let fn_name = after_def
                .split('(')
                .next()
                .unwrap_or("")
                .trim()
                .to_string();
            i += 1;
            while i < lines.len() {
                let l = lines[i];
                if !l.trim().is_empty() && !l.starts_with(' ') && !l.starts_with('\t') {
                    break;
                }
                i += 1;
            }
            if !fn_name.is_empty() {
                blocks.push((fn_name, lines[start..i].join("\n")));
            }
        } else {
            i += 1;
        }
    }
    blocks
}

/// Extract top-level module scalar numeric constants (`LIMIT = 300_000`, `SCALE = 1.5`, etc.)
/// so Tier-3A outlined functions referencing module-level constants compile natively without
/// unresolved variable errors (`WrongAcc == 0`: never shadows parameters or assigned locals).
fn extract_python_module_scalar_constants(source: &str) -> Vec<(String, String, bool)> {
    let mut consts: Vec<(String, String, bool)> = Vec::new();
    let mut int_vals: BTreeMap<String, i64> = BTreeMap::new();
    let mut seen: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for raw in source.lines() {
        if raw.starts_with(' ') || raw.starts_with('\t') {
            continue;
        }
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty()
            || line.starts_with("def ")
            || line.starts_with("class ")
            || line.starts_with("import ")
            || line.starts_with("from ")
            || line.starts_with("if ")
            || line.starts_with('@')
        {
            continue;
        }
        let Some((lhs, rhs)) = line.split_once('=') else {
            continue;
        };
        if rhs.starts_with('=') {
            continue;
        }
        // Optional type annotation on constant: `LIMIT: int = 300_000`
        let name = lhs.split(':').next().unwrap_or("").trim();
        if name.is_empty()
            || !(name.as_bytes()[0].is_ascii_alphabetic() || name.as_bytes()[0] == b'_')
            || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            continue;
        }
        let val = rhs.trim();
        let clean_num = val.replace('_', "");
        if let Ok(iv) = clean_num.parse::<i64>() {
            if seen.insert(name.to_string()) {
                int_vals.insert(name.to_string(), iv);
                consts.push((name.to_string(), val.to_string(), false));
            }
            continue;
        }
        if clean_num.contains('.') && clean_num.parse::<f64>().is_ok() {
            if seen.insert(name.to_string()) {
                consts.push((name.to_string(), val.to_string(), true));
            }
            continue;
        }
        // Dependent integer constant: `MASK = CAP - 1` or `LIMIT = CAP + 1`
        let dep_val = val
            .split_once(" - ")
            .and_then(|(a, b)| {
                let av = int_vals.get(a.trim()).copied()?;
                let bv = b.trim().replace('_', "").parse::<i64>().ok()?;
                av.checked_sub(bv)
            })
            .or_else(|| {
                val.split_once(" + ").and_then(|(a, b)| {
                    let av = int_vals.get(a.trim()).copied()?;
                    let bv = b.trim().replace('_', "").parse::<i64>().ok()?;
                    av.checked_add(bv)
                })
            });
        if let Some(iv) = dep_val {
            if seen.insert(name.to_string()) {
                int_vals.insert(name.to_string(), iv);
                consts.push((name.to_string(), iv.to_string(), false));
            }
        }
    }
    consts
}

fn contains_ident_word(haystack: &str, ident: &str) -> bool {
    let bytes = haystack.as_bytes();
    let ibytes = ident.as_bytes();
    if ibytes.is_empty() || bytes.len() < ibytes.len() {
        return false;
    }
    let mut pos = 0usize;
    while let Some(idx) = haystack[pos..].find(ident) {
        let abs = pos + idx;
        let left_ok = abs == 0
            || !(bytes[abs - 1].is_ascii_alphanumeric()
                || bytes[abs - 1] == b'_'
                || bytes[abs - 1] == b'.');
        let end = abs + ibytes.len();
        let right_ok = end == bytes.len()
            || !(bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_');
        if left_ok && right_ok {
            return true;
        }
        pos = abs + 1;
    }
    false
}

fn inject_referenced_module_constants(
    block: &str,
    consts: &[(String, String, bool)],
) -> String {
    if consts.is_empty() {
        return block.to_string();
    }
    let lines: Vec<&str> = block.lines().collect();
    let Some(def_idx) = lines
        .iter()
        .position(|l| l.starts_with("def ") || l.starts_with("async def "))
    else {
        return block.to_string();
    };
    let header = lines[def_idx];
    let body_lines = &lines[def_idx + 1..];
    if body_lines.is_empty() {
        return block.to_string();
    }
    let body = body_lines.join("\n");
    let indent = body_lines
        .iter()
        .find(|l| !l.trim().is_empty())
        .map(|l| &l[..l.len() - l.trim_start().len()])
        .unwrap_or("    ");

    // Extract parameter names to avoid shadowing
    let mut param_names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    if let (Some(lp), Some(rp)) = (header.find('('), header.rfind(')')) {
        if rp > lp {
            for part in header[lp + 1..rp].split(',') {
                let pname = part.split(':').next().unwrap_or("").trim();
                if !pname.is_empty() {
                    param_names.insert(pname.to_string());
                }
            }
        }
    }

    let mut injected = Vec::new();
    for (cname, lit, is_float) in consts {
        if param_names.contains(cname) || !contains_ident_word(&body, cname) {
            continue;
        }
        // Never shadow if function assigns to `cname`
        let assigned = body_lines.iter().any(|l| {
            let t = l.trim();
            t.starts_with(&format!("{cname} ="))
                || t.starts_with(&format!("{cname}:"))
                || t.starts_with(&format!("{cname} +="))
                || t.starts_with(&format!("{cname} -="))
        });
        if assigned {
            continue;
        }
        let ty = if *is_float { "float" } else { "int" };
        injected.push(format!("{indent}{cname}: {ty} = {lit}"));
    }
    if injected.is_empty() {
        return block.to_string();
    }

    let mut out = Vec::with_capacity(lines.len() + injected.len());
    for l in &lines[..=def_idx] {
        out.push((*l).to_string());
    }
    out.extend(injected);
    for l in body_lines {
        out.push((*l).to_string());
    }
    out.join("\n")
}

/// Attempt to extract a pure integer compute kernel from `def main() [-> None]:`
/// whose final statement is `print(v1)` or `print(v1, v2)` (with zero other I/O or
/// Tier-3C markers), returning `(PolyFunction, print_arity)` where `print_arity` is `1`
/// (direct `int64_t`) or `2` (fail-closed 31-bit packed `(v1 << 32) | v2`, returning `-1`
/// on overflow so the host falls back to CPython with `WrongAcc == 0`).
/// Split a comma-separated Python expression list respecting nested `()`, `[]`, `{}`.
fn split_top_level_commas(s: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for ch in s.chars() {
        match ch {
            '(' | '[' | '{' => {
                depth += 1;
                cur.push(ch);
            }
            ')' | ']' | '}' => {
                depth -= 1;
                cur.push(ch);
            }
            ',' if depth == 0 => {
                parts.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        parts.push(cur.trim().to_string());
    }
    parts
}

/// Find the byte index of a top-level single `=` (not `==`, `!=`, `<=`, `>=`, `+=`, `-=`, `*=`, `/=`, `%=`, `//=`).
fn find_top_level_assign(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut i = 0usize;
    let mut in_quote: u8 = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_quote != 0 {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == in_quote {
                in_quote = 0;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' | b'\'' => in_quote = b,
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b'=' if depth == 0 => {
                let prev = if i > 0 { bytes[i - 1] } else { 0 };
                let next = if i + 1 < bytes.len() { bytes[i + 1] } else { 0 };
                if next == b'=' {
                    i += 2;
                    continue;
                }
                if matches!(prev, b'!' | b'<' | b'>' | b'+' | b'-' | b'*' | b'/' | b'%' | b'&' | b'|' | b'^') {
                    i += 1;
                    continue;
                }
                return Some(i);
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Split an inline Python ternary `A if COND else B` at top level.
fn split_top_level_ternary(expr: &str) -> Option<(String, String, String)> {
    let bytes = expr.as_bytes();
    let mut depth = 0i32;
    let mut if_pos = None;
    let mut else_pos = None;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            _ if depth == 0 => {
                if if_pos.is_none() && expr[i..].starts_with(" if ") {
                    if_pos = Some(i);
                    i += 4;
                    continue;
                }
                if if_pos.is_some() && else_pos.is_none() && expr[i..].starts_with(" else ") {
                    else_pos = Some(i);
                    break;
                }
            }
            _ => {}
        }
        i += 1;
    }
    let ip = if_pos?;
    let ep = else_pos?;
    Some((
        expr[..ip].trim().to_string(),
        expr[ip + 4..ep].trim().to_string(),
        expr[ep + 6..].trim().to_string(),
    ))
}

fn is_valid_py_ident(s: &str) -> bool {
    !s.is_empty()
        && (s.as_bytes()[0].is_ascii_alphabetic() || s.as_bytes()[0] == b'_')
        && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Desugar simple Python idioms (chained assign, tuple unpack, inline ternary assign) into flat lines.
fn desugar_python_compute_lines(lines: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    let mut tmp_counter = 0usize;
    for raw in lines {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            out.push((*raw).to_string());
            continue;
        }
        let indent = &raw[..raw.len() - raw.trim_start().len()];
        if let Some(eq_idx) = find_top_level_assign(trimmed) {
            let lhs = trimmed[..eq_idx].trim();
            let rhs = trimmed[eq_idx + 1..].trim();
            // 1. Chained assignment `a = b = ... = expr` (supports 2+ ident or `arr[idx]` targets)
            let is_assign_target = |t: &str| -> bool {
                is_valid_py_ident(t) || (t.contains('[') && t.ends_with(']') && !t.contains(','))
            };
            if is_assign_target(lhs) && find_top_level_assign(rhs).is_some() {
                let mut targets = vec![lhs];
                let mut rest = rhs;
                let mut ok = true;
                while let Some(eq_next) = find_top_level_assign(rest) {
                    let t_next = rest[..eq_next].trim();
                    if !is_assign_target(t_next) {
                        ok = false;
                        break;
                    }
                    targets.push(t_next);
                    rest = rest[eq_next + 1..].trim();
                }
                if ok && targets.len() >= 2 && !rest.is_empty() {
                    let tn = format!("__axon_t{tmp_counter}");
                    tmp_counter += 1;
                    out.push(format!("{indent}{tn} = {rest}"));
                    for tgt in targets {
                        out.push(format!("{indent}{tgt} = {tn}"));
                    }
                    continue;
                }
            }
            // 2. Tuple unpacking `a, b = e1, e2`
            let lhs_parts = split_top_level_commas(lhs);
            let rhs_parts = split_top_level_commas(rhs);
            if lhs_parts.len() > 1 && lhs_parts.len() == rhs_parts.len() {
                let mut tmps = Vec::new();
                for r in &rhs_parts {
                    let tn = format!("__axon_t{tmp_counter}");
                    tmp_counter += 1;
                    out.push(format!("{indent}{tn} = {r}"));
                    tmps.push(tn);
                }
                for (l, tn) in lhs_parts.iter().zip(tmps.iter()) {
                    out.push(format!("{indent}{l} = {tn}"));
                }
                continue;
            }
            // Note: inline ternary `v = a if cond else b` is lowered directly to C `((cond) ? (a) : (b))`
            // by `rewrite_py_expr_to_c`, preserving outer variable scope!
        }
        out.push((*raw).to_string());
    }
    out
}

/// Rewrite Python `//` floor division inside a numeric expression into C `__axon_floordiv(a, b)`
/// (or safe C `/` when wrapped appropriately). Only handles clean single-operator or parenthesized forms.
fn split_top_level_py_ternary(expr: &str) -> Option<(&str, &str, &str)> {
    let bytes = expr.as_bytes();
    let mut depth = 0i32;
    let mut if_pos: Option<usize> = None;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth -= 1,
            _ if depth == 0 => {
                if if_pos.is_none() && expr[i..].starts_with(" if ") {
                    if_pos = Some(i);
                    i += 4;
                    continue;
                }
                if let Some(ip) = if_pos {
                    if expr[i..].starts_with(" else ") {
                        let then_e = expr[..ip].trim();
                        let cond_e = expr[ip + 4..i].trim();
                        let else_e = expr[i + 6..].trim();
                        if !then_e.is_empty() && !cond_e.is_empty() && !else_e.is_empty() {
                            return Some((then_e, cond_e, else_e));
                        }
                        return None;
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Rewrite simple side-effect-free Python chained range comparisons `A <= X <= B` (and `<` variants)
/// into `((A <= X) && (X <= B))` where `X` is a plain identifier or simple `arr[idx]` subscript.
fn rewrite_py_chained_range_cmps(input: &str) -> String {
    let mut out = input.to_string();
    let is_simple_atom = |t: &str| -> bool {
        let t = t.trim();
        if t.is_empty() {
            return false;
        }
        if t.bytes().all(|b| b.is_ascii_digit()) {
            return true;
        }
        if is_valid_py_ident(t) {
            return true;
        }
        if let Some((a, rest)) = t.split_once('[') {
            if let Some(idx) = rest.strip_suffix(']') {
                let it = idx.trim();
                return is_valid_py_ident(a.trim())
                    && !it.is_empty()
                    && (is_valid_py_ident(it) || it.bytes().all(|b| b.is_ascii_digit()));
            }
        }
        false
    };
    let is_delim = |b: u8| matches!(b, b'(' | b')' | b'&' | b'|' | b',');
    // Iterate until fixed point (bounded by 8 rewrites)
    for _ in 0..8 {
        let bytes = out.as_bytes();
        let mut found: Option<(usize, usize, String)> = None;
        let mut i = 0usize;
        while i + 2 < bytes.len() {
            if (bytes[i] == b'<' || bytes[i] == b'>')
                && bytes[i + 1] != bytes[i]
                && (i == 0 || bytes[i - 1] != bytes[i])
            {
                let op1_end = if bytes[i + 1] == b'=' { i + 2 } else { i + 1 };
                let op1 = &out[i..op1_end];
                // Scan left for atom A
                let mut l = i;
                while l > 0 && bytes[l - 1] == b' ' {
                    l -= 1;
                }
                let a_end = l;
                while l > 0 && !is_delim(bytes[l - 1]) && bytes[l - 1] != b' ' {
                    l -= 1;
                }
                let a_start = l;
                let a_tok = &out[a_start..a_end];
                // Scan right for atom X
                let mut r = op1_end;
                while r < bytes.len() && bytes[r] == b' ' {
                    r += 1;
                }
                let x_start = r;
                while r < bytes.len() && !is_delim(bytes[r]) && bytes[r] != b' ' && bytes[r] != b'<' && bytes[r] != b'>' {
                    r += 1;
                }
                let x_end = r;
                let x_tok = &out[x_start..x_end];
                while r < bytes.len() && bytes[r] == b' ' {
                    r += 1;
                }
                if r < bytes.len()
                    && (bytes[r] == b'<' || bytes[r] == b'>')
                    && (r + 1 >= bytes.len() || bytes[r + 1] != bytes[r])
                {
                    let op2_end = if r + 1 < bytes.len() && bytes[r + 1] == b'=' { r + 2 } else { r + 1 };
                    let op2 = &out[r..op2_end];
                    let mut b_pos = op2_end;
                    while b_pos < bytes.len() && bytes[b_pos] == b' ' {
                        b_pos += 1;
                    }
                    let b_start = b_pos;
                    while b_pos < bytes.len() && !is_delim(bytes[b_pos]) && bytes[b_pos] != b' ' {
                        b_pos += 1;
                    }
                    let b_tok = &out[b_start..b_pos];
                    // Soundness: require pure simple atoms (ident, integer literal, or simple `arr[i]` read)
                    // and safe comparison boundaries before A and after B so higher-precedence ops
                    // like `0 <= x < n + 1` or `a + 1 <= x < 3` are NEVER mis-parenthesized; those fail closed.
                    let mut pre_a = a_start;
                    while pre_a > 0 && bytes[pre_a - 1] == b' ' {
                        pre_a -= 1;
                    }
                    let left_safe = pre_a == 0
                        || matches!(bytes[pre_a - 1], b'(' | b'&' | b'|' | b'!' | b',' | b'?' | b':');
                    let mut post_b = b_pos;
                    while post_b < bytes.len() && bytes[post_b] == b' ' {
                        post_b += 1;
                    }
                    let right_safe = post_b == bytes.len()
                        || matches!(bytes[post_b], b')' | b'&' | b'|' | b',' | b'?' | b':');
                    if left_safe && right_safe && is_simple_atom(a_tok) && is_simple_atom(x_tok) && is_simple_atom(b_tok) {
                        found = Some((a_start, b_pos, format!("(({a_tok} {op1} {x_tok}) && ({x_tok} {op2} {b_tok}))")));
                        break;
                    }
                }
            }
            i += 1;
        }
        if let Some((st, en, repl)) = found {
            out = format!("{}{repl}{}", &out[..st], &out[en..]);
        } else {
            break;
        }
    }
    out
}

fn rewrite_py_expr_to_c(expr: &str, float_vars: &BTreeSet<String>, float_arrays: &BTreeSet<String>) -> Option<String> {
    let expr_trim = expr.trim();
    if expr_trim == "True" {
        return Some("1".to_string());
    }
    if expr_trim == "False" {
        return Some("0".to_string());
    }
    // Strip outer balanced parens to catch nested ternaries like `(16383 if r == 1 else 500000000)`
    if expr_trim.starts_with('(') && expr_trim.ends_with(')') {
        let mut d = 0i32;
        let mut wraps_all = true;
        for (idx, b) in expr_trim.bytes().enumerate() {
            match b {
                b'(' | b'[' => d += 1,
                b')' | b']' => {
                    d -= 1;
                    if d == 0 && idx + 1 < expr_trim.len() {
                        wraps_all = false;
                        break;
                    }
                }
                _ => {}
            }
        }
        if wraps_all && split_top_level_py_ternary(&expr_trim[1..expr_trim.len() - 1]).is_some() {
            let inner = rewrite_py_expr_to_c(&expr_trim[1..expr_trim.len() - 1], float_vars, float_arrays)?;
            return Some(format!("({inner})"));
        }
    }
    if let Some((then_e, cond_e, else_e)) = split_top_level_py_ternary(expr_trim) {
        let cond_c = rewrite_py_expr_to_c(cond_e, float_vars, float_arrays)?;
        let then_c = rewrite_py_expr_to_c(then_e, float_vars, float_arrays)?;
        let else_c = rewrite_py_expr_to_c(else_e, float_vars, float_arrays)?;
        return Some(format!("(({cond_c}) ? ({then_c}) : ({else_c}))"));
    }
    let mut s = expr.replace("math.sqrt(", "sqrt(");
    // Reject unsupported Python expression tokens
    for bad in ["\"", "'", "{", "}", "lambda", "yield", "await", "import", "getattr", "setattr", "eval", "exec"] {
        if s.contains(bad) {
            return None;
        }
    }
    // Logical operators for `while` / `if` conditions
    s = s.replace(" and ", " && ").replace(" or ", " || ");
    // Rewrite simple side-effect-free chained range comparisons `97 <= c <= 122` -> `((97 <= c) && (c <= 122))`
    s = rewrite_py_chained_range_cmps(&s);
    // Replace numeric underscore separators like `300_000` -> `300000`
    let mut clean = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    for i in 0..chars.len() {
        if chars[i] == '_'
            && i > 0
            && i + 1 < chars.len()
            && chars[i - 1].is_ascii_digit()
            && chars[i + 1].is_ascii_digit()
        {
            continue;
        }
        clean.push(chars[i]);
    }
    s = clean;
    // Reject chained comparisons like `0 <= x < 10` at top level between logical ops (C parses as `(0 <= x) < 10`)
    for clause in s.split(" && ").flat_map(|c| c.split(" || ")) {
        let mut depth = 0i32;
        let mut cmp_count = 0usize;
        let cb = clause.as_bytes();
        let mut j = 0usize;
        while j < cb.len() {
            match cb[j] {
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth -= 1,
                b'<' | b'>' if depth == 0 => {
                    if j + 1 < cb.len() && cb[j + 1] == cb[j] {
                        // Bitshift `<<` or `>>`, not a comparison operator!
                        j += 1;
                    } else {
                        cmp_count += 1;
                        if j + 1 < cb.len() && cb[j + 1] == b'=' {
                            j += 1;
                        }
                    }
                }
                b'=' | b'!' if depth == 0 && j + 1 < cb.len() && cb[j + 1] == b'=' => {
                    cmp_count += 1;
                    j += 1;
                }
                _ => {}
            }
            j += 1;
        }
        if cmp_count > 1 {
            return None;
        }
    }
    // Lower `a // b` (Python integer floor division) by splitting around `//`
    while let Some(pos) = s.find("//") {
        let left_slice = s[..pos].trim_end();
        let l_start = find_operand_start(left_slice)?;
        let before = left_slice[..l_start].trim_end();
        // Fail closed on preceding unary minus or equal-precedence `*`/`/`/`%` (preserves left-to-right semantics)
        if before.ends_with('-') || before.ends_with('*') || before.ends_with('/') || before.ends_with('%') {
            return None;
        }
        let l_expr = left_slice[l_start..].trim();
        let right_slice = s[pos + 2..].trim_start();
        let r_end = find_operand_end(right_slice)?;
        let r_expr = right_slice[..r_end].trim();
        if expr_looks_float(l_expr, float_vars, float_arrays) || expr_looks_float(r_expr, float_vars, float_arrays) {
            return None;
        }
        let prefix = &left_slice[..l_start];
        let suffix = &right_slice[r_end..];
        s = format!("{prefix}__axon_floordiv((int64_t)({l_expr}), (int64_t)({r_expr})){suffix}");
    }
    // Lower `a % b` (Python floored integer modulo) -> `__axon_mod((int64_t)(a), (int64_t)(b))`
    while let Some(pos) = s.find('%') {
        let left_slice = s[..pos].trim_end();
        let l_start = find_operand_start(left_slice)?;
        let before = left_slice[..l_start].trim_end();
        if before.ends_with('-') || before.ends_with('*') || before.ends_with('/') || before.ends_with('%') {
            return None;
        }
        let l_expr = left_slice[l_start..].trim();
        let right_slice = s[pos + 1..].trim_start();
        let r_end = find_operand_end(right_slice)?;
        let r_expr = right_slice[..r_end].trim();
        if expr_looks_float(l_expr, float_vars, float_arrays) || expr_looks_float(r_expr, float_vars, float_arrays) {
            return None;
        }
        let prefix = &left_slice[..l_start];
        let suffix = &right_slice[r_end..];
        s = format!("{prefix}__axon_mod((int64_t)({l_expr}), (int64_t)({r_expr})){suffix}");
    }
    // Lower Python `/` (always floating-point division) -> `((double)(a) / (double)(b))` only if both sides look int
    // Note: in our numeric expressions, if either side contains `.` or a float var/array, C `/` is already double;
    // otherwise wrap numerator in `(double)` so `3 / 2` matches Python `1.5`.
    let _ = (float_vars, float_arrays);
    let mut out = String::with_capacity(s.len() + 16);
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == b'/' && (i + 1 >= b.len() || b[i + 1] != b'/') && (i == 0 || b[i - 1] != b'/') {
            out.push_str("/ (double)");
            i += 1;
            continue;
        }
        out.push(b[i] as char);
        i += 1;
    }
    Some(out)
}

fn find_operand_start(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.is_empty() {
        return None;
    }
    let mut i = b.len();
    if b[i - 1] == b')' {
        let mut depth = 0i32;
        while i > 0 {
            i -= 1;
            if b[i] == b')' {
                depth += 1;
            } else if b[i] == b'(' {
                depth -= 1;
                if depth == 0 {
                    // include optional function name before '('
                    while i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_') {
                        i -= 1;
                    }
                    return Some(i);
                }
            }
        }
        return None;
    }
    while i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_' || b[i - 1] == b'.') {
        i -= 1;
    }
    if i == b.len() { None } else { Some(i) }
}

fn find_operand_end(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.is_empty() {
        return None;
    }
    let mut i = 0usize;
    if b[0] == b'(' {
        let mut depth = 0i32;
        while i < b.len() {
            if b[i] == b'(' {
                depth += 1;
            } else if b[i] == b')' {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            i += 1;
        }
        return None;
    }
    while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'.') {
        i += 1;
    }
    if i == 0 { None } else { Some(i) }
}

fn expr_looks_float(expr: &str, float_vars: &BTreeSet<String>, float_arrays: &BTreeSet<String>) -> bool {
    if expr.contains('.') || expr.contains("sqrt(") {
        return true;
    }
    if expr.replace("//", "").contains('/') {
        return true;
    }
    // Scientific notation float literals like `1e-3`, `1E5` (require numeric token boundary, not ident like `v1e2`)
    let b = expr.as_bytes();
    for i in 1..b.len().saturating_sub(1) {
        if (b[i] == b'e' || b[i] == b'E')
            && b[i - 1].is_ascii_digit()
            && (b[i + 1].is_ascii_digit() || ((b[i + 1] == b'+' || b[i + 1] == b'-') && i + 2 < b.len() && b[i + 2].is_ascii_digit()))
        {
            let mut k = i - 1;
            while k > 0 && b[k - 1].is_ascii_digit() {
                k -= 1;
            }
            if k == 0 || !(b[k - 1].is_ascii_alphabetic() || b[k - 1] == b'_') {
                return true;
            }
        }
    }
    for tok in expr.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
        if float_vars.contains(tok) || float_arrays.contains(tok) {
            return true;
        }
    }
    false
}

/// Parse an indexed LHS `arr[idx_expr]` into `(arr_name, rewritten_idx_c)`.
fn parse_indexed_lhs(lhs: &str, float_vars: &BTreeSet<String>, float_arrays: &BTreeSet<String>) -> Option<(String, String)> {
    let lb = lhs.find('[')?;
    if !lhs.ends_with(']') {
        return None;
    }
    let arr = lhs[..lb].trim();
    if !is_valid_py_ident(arr) {
        return None;
    }
    let idx = &lhs[lb + 1..lhs.len() - 1];
    if idx.contains(':') || idx.contains(',') || expr_looks_float(idx.trim(), float_vars, float_arrays) {
        return None;
    }
    let idx_c = rewrite_py_expr_to_c(idx.trim(), float_vars, float_arrays)?;
    Some((arr.to_string(), idx_c))
}

/// Replace `sum(arr)` only at a non-identifier boundary so `my_sum(arr)` is never corrupted.
fn replace_call_token_boundary(expr: &str, needle: &str, replacement: &str) -> (String, bool) {
    let mut out = String::with_capacity(expr.len());
    let mut rest = expr;
    let mut changed = false;
    while let Some(pos) = rest.find(needle) {
        let before_ok = if pos == 0 {
            out.bytes().last().map_or(true, |ch| !(ch.is_ascii_alphanumeric() || ch == b'_'))
        } else {
            let ch = rest.as_bytes()[pos - 1];
            !(ch.is_ascii_alphanumeric() || ch == b'_')
        };
        out.push_str(&rest[..pos]);
        if before_ok {
            out.push_str(replacement);
            changed = true;
        } else {
            out.push_str(needle);
        }
        rest = &rest[pos + needle.len()..];
    }
    out.push_str(rest);
    (out, changed)
}

/// Rewrite every `arr_name[idx]` read inside a C expression into a bounds-checked
/// `__axon_read_i64(arr_name, len_var, (idx), &__axon_err)` call (nested brackets supported).
fn rewrite_checked_i64_reads(expr: &str, arr_name: &str, len_var: &str) -> Option<(String, bool)> {
    let needle = format!("{arr_name}[");
    let mut out = String::with_capacity(expr.len() + 32);
    let mut rest = expr;
    let mut replaced_any = false;
    while let Some(pos) = rest.find(&needle) {
        let before_ok = if pos == 0 {
            out.bytes().last().map_or(true, |ch| !(ch.is_ascii_alphanumeric() || ch == b'_'))
        } else {
            let ch = rest.as_bytes()[pos - 1];
            !(ch.is_ascii_alphanumeric() || ch == b'_')
        };
        out.push_str(&rest[..pos]);
        if !before_ok {
            out.push_str(&needle);
            rest = &rest[pos + needle.len()..];
            continue;
        }
        let after = &rest[pos + needle.len()..];
        let mut depth = 1i32;
        let mut close_pos: Option<usize> = None;
        for (i, ch) in after.char_indices() {
            if ch == '[' {
                depth += 1;
            } else if ch == ']' {
                depth -= 1;
                if depth == 0 {
                    close_pos = Some(i);
                    break;
                }
            }
        }
        let cp = close_pos?;
        let idx_inner = &after[..cp];
        let (idx_rewritten, _) = rewrite_checked_i64_reads(idx_inner, arr_name, len_var)?;
        out.push_str(&format!("__axon_read_i64({arr_name}, {len_var}, ({idx_rewritten}), &__axon_err)"));
        replaced_any = true;
        rest = &after[cp + 1..];
    }
    out.push_str(rest);
    Some((out, replaced_any))
}

/// Lower a typed void in-place integer-list helper `def name(arr: list[int], p1: int, ...) -> None:`
/// into `static int name(int64_t *arr, size_t __axon_len_arr, int64_t p1, ...)` returning `0` on ok
/// and `1` on any runtime bounds error (fail-closed -> CPython fallback).
/// Parse a Python byte-string literal `b"..."` supporting basic escapes (`\n`, `\r`, `\t`, `\\`, `\"`).
fn parse_py_bytes_literal(raw: &str) -> Option<Vec<u8>> {
    let inner = raw.strip_prefix("b\"")?.strip_suffix('"')?;
    let mut out = Vec::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next()? {
                'n' => out.push(b'\n'),
                'r' => out.push(b'\r'),
                't' => out.push(b'\t'),
                '\\' => out.push(b'\\'),
                '"' => out.push(b'"'),
                '\'' => out.push(b'\''),
                _ => return None,
            }
        } else if c.is_ascii() {
            out.push(c as u8);
        } else {
            return None;
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// Lower a pure integer-returning Python helper taking 1+ `list[int]` params and 1+ `int` params
/// (e.g., recursive AST/tree evaluators like `eval_node(kind, val, lhs, rhs, idx, bias)`).
/// Returns `(fn_name, param_is_list_mask, c_proto, c_body)`.
fn lower_py_int_ret_list_helper(block: &str) -> Option<(String, Vec<bool>, String, String)> {
    let lines: Vec<&str> = block.lines().collect();
    if lines.len() < 2 {
        return None;
    }
    let header = lines[0].trim();
    let rest = header.strip_prefix("def ")?;
    let (fn_name, after_name) = rest.split_once('(')?;
    let fn_name = fn_name.trim();
    if !is_valid_py_ident(fn_name) || fn_name == "main" {
        return None;
    }
    let (params_str, ret_part) = after_name.rsplit_once(')')?;
    let ret_part = ret_part.trim();
    if ret_part != ":" && ret_part != "-> int:" {
        return None;
    }
    let body_raw = &lines[1..];
    let joined = body_raw.join("\n");
    if !joined.contains("return ") {
        return None;
    }
    for bad in [
        "dict(", "set(", "open(", "eval(", "exec(", "lambda", "yield", "import ", "try:", "except",
        "print(", "class ", "def ", "for ", "while ", "\"", "'",
    ] {
        if joined.contains(bad) {
            return None;
        }
    }
    let raw_params = split_top_level_commas(params_str);
    if raw_params.len() < 2 {
        return None;
    }
    let mut param_names: Vec<String> = Vec::new();
    let mut param_is_list: Vec<bool> = Vec::new();
    let mut list_params: BTreeSet<String> = BTreeSet::new();
    for rp in &raw_params {
        let (pn, is_l) = if let Some((p, pt)) = rp.split_once(':') {
            let p = p.trim();
            let pt = pt.trim();
            if pt == "list[int]" {
                (p, true)
            } else if pt == "int" {
                (p, false)
            } else {
                return None;
            }
        } else {
            let p = rp.trim();
            // Word-boundary check so scalar param `a` never matches `data[i]`
            let pat = format!("{p}[");
            let pb = joined.as_bytes();
            let mut has_idx = false;
            let mut sf = 0usize;
            while let Some(rel) = joined[sf..].find(&pat) {
                let pos = sf + rel;
                if pos == 0 || !(pb[pos - 1].is_ascii_alphanumeric() || pb[pos - 1] == b'_') {
                    has_idx = true;
                    break;
                }
                sf = pos + pat.len();
            }
            (p, has_idx)
        };
        if !is_valid_py_ident(pn) || param_names.iter().any(|x| x == pn) {
            return None;
        }
        param_names.push(pn.to_string());
        param_is_list.push(is_l);
        if is_l {
            list_params.insert(pn.to_string());
        }
    }
    if list_params.is_empty() {
        return None;
    }

    let float_vars: BTreeSet<String> = BTreeSet::new();
    let float_arrays: BTreeSet<String> = BTreeSet::new();
    let mut declared_scopes: Vec<BTreeSet<String>> = vec![param_names.iter().cloned().collect()];
    let is_decl = |scopes: &[BTreeSet<String>], name: &str| -> bool {
        scopes.iter().any(|s| s.contains(name))
    };

    // Lower Python expression to C FIRST, then rewrite ALL `arr[idx]` reads (including nested
    // `a[a[idx]]` and cross-list `a[b[idx]]`) to fixed point into bounds-checked
    // `__axon_read_i64(arr, __axon_len_arr, (idx), __axon_err)` calls.
    let rewrite_reads = |raw_expr: &str| -> Option<String> {
        let mut s = rewrite_py_expr_to_c(raw_expr, &float_vars, &float_arrays)?;
        // Reject unlowered recursive calls inside general expressions (must go via rewrite_self_call)
        if s.contains(&format!("{fn_name}(")) {
            return None;
        }
        for _ in 0..16 {
            let mut changed = false;
            for lp in &list_params {
                let needle = format!("{lp}[");
                let mut search_from = 0usize;
                while let Some(rel) = s[search_from..].find(&needle) {
                    let pos = search_from + rel;
                    if pos > 0 {
                        let prev = s.as_bytes()[pos - 1];
                        if prev.is_ascii_alphanumeric() || prev == b'_' {
                            search_from = pos + needle.len();
                            continue;
                        }
                    }
                    let idx_start = pos + needle.len();
                    let mut depth = 1i32;
                    let mut end = idx_start;
                    let sb = s.as_bytes();
                    while end < sb.len() && depth > 0 {
                        match sb[end] {
                            b'[' => depth += 1,
                            b']' => depth -= 1,
                            _ => {}
                        }
                        if depth > 0 {
                            end += 1;
                        }
                    }
                    if depth != 0 {
                        return None;
                    }
                    let idx_inner = &s[idx_start..end];
                    let prefix_repl = format!("__axon_read_i64({lp}, __axon_len_{lp}, (");
                    let repl = format!("{prefix_repl}{idx_inner}), __axon_err)");
                    s = format!("{}{repl}{}", &s[..pos], &s[end + 1..]);
                    // Advance only past `prefix_repl` so nested `lp[lp[idx]]` inside `idx_inner` is visited!
                    search_from = pos + prefix_repl.len();
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // Fail closed if any unchecked `lp[` still remains (e.g. >16-deep nesting)
        for lp in &list_params {
            let needle = format!("{lp}[");
            let mut sf = 0usize;
            while let Some(rel) = s[sf..].find(&needle) {
                let pos = sf + rel;
                if pos == 0 || !(s.as_bytes()[pos - 1].is_ascii_alphanumeric() || s.as_bytes()[pos - 1] == b'_') {
                    return None;
                }
                sf = pos + needle.len();
            }
        }
        Some(s)
    };

    let rewrite_self_call = |expr: &str| -> Option<String> {
        let prefix = format!("{fn_name}(");
        let args_s = strip_balanced_call(expr.trim(), &prefix)?;
        let args = split_top_level_commas(args_s);
        if args.len() != param_names.len() {
            return None;
        }
        let mut c_args: Vec<String> = Vec::new();
        for (arg, &is_l) in args.iter().zip(param_is_list.iter()) {
            let at = arg.trim();
            if is_l {
                if !list_params.contains(at) {
                    return None;
                }
                c_args.push(at.to_string());
                c_args.push(format!("__axon_len_{at}"));
            } else {
                let ac = rewrite_reads(at)?;
                c_args.push(format!("(int64_t)({ac})"));
            }
        }
        c_args.push("__axon_depth + 1".to_string());
        c_args.push("__axon_err".to_string());
        Some(format!("{fn_name}({})", c_args.join(", ")))
    };

    let mut sig_params: Vec<String> = Vec::new();
    for (pn, &is_l) in param_names.iter().zip(param_is_list.iter()) {
        if is_l {
            sig_params.push(format!("const int64_t *{pn}"));
            sig_params.push(format!("size_t __axon_len_{pn}"));
        } else {
            sig_params.push(format!("int64_t {pn}"));
        }
    }
    sig_params.push("int __axon_depth".to_string());
    sig_params.push("int *__axon_err".to_string());
    let sig = format!("static int64_t {fn_name}({})", sig_params.join(", "));
    let proto = format!("{sig};\n");
    let mut body_c = format!("{sig} {{\n  if (*__axon_err || __axon_depth > 1000) {{ *__axon_err = 1; return 0; }}\n");

    let base_ind = body_raw
        .iter()
        .find(|l| !l.trim().is_empty())
        .map(|l| l.len() - l.trim_start().len())
        .unwrap_or(4);
    let mut ind_stack = vec![base_ind];
    let mut expect_child = false;

    for raw in body_raw {
        let t = raw.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let ind = raw.len() - raw.trim_start().len();
        if expect_child {
            if ind <= *ind_stack.last().unwrap() {
                return None;
            }
            ind_stack.push(ind);
            declared_scopes.push(BTreeSet::new());
            expect_child = false;
        } else {
            while ind_stack.len() > 1 && ind < *ind_stack.last().unwrap() {
                ind_stack.pop();
                declared_scopes.pop();
                let p = "  ".repeat(ind_stack.len());
                body_c.push_str(&format!("{p}}}\n"));
            }
            if ind != *ind_stack.last().unwrap() {
                return None;
            }
        }
        let pad = "  ".repeat(ind_stack.len());
        if let Some(cond) = t.strip_prefix("if ").and_then(|s| s.strip_suffix(':')) {
            let cc = rewrite_reads(cond.trim())?;
            body_c.push_str(&format!("{pad}if ({cc}) {{\n"));
            expect_child = true;
            continue;
        }
        if let Some(ret_e) = t.strip_prefix("return ") {
            let ret_trim = ret_e.trim();
            let rc = if let Some(sc) = rewrite_self_call(ret_trim) {
                sc
            } else {
                rewrite_reads(ret_trim)?
            };
            body_c.push_str(&format!("{pad}return (int64_t)({rc});\n"));
            continue;
        }
        if let Some(eq) = find_top_level_assign(t) {
            let lhs = t[..eq].trim();
            let rhs = t[eq + 1..].trim();
            if !is_valid_py_ident(lhs) || list_params.contains(lhs) {
                return None;
            }
            let rhs_c = if let Some(sc) = rewrite_self_call(rhs) {
                sc
            } else {
                rewrite_reads(rhs)?
            };
            if !is_decl(&declared_scopes, lhs) {
                declared_scopes.last_mut().unwrap().insert(lhs.to_string());
                body_c.push_str(&format!("{pad}int64_t {lhs} = (int64_t)({rhs_c});\n"));
            } else {
                body_c.push_str(&format!("{pad}{lhs} = (int64_t)({rhs_c});\n"));
            }
            continue;
        }
        return None;
    }
    if expect_child {
        return None;
    }
    while ind_stack.len() > 1 {
        ind_stack.pop();
        let p = "  ".repeat(ind_stack.len());
        body_c.push_str(&format!("{p}}}\n"));
    }
    body_c.push_str("  return 0;\n}\n\n");
    Some((fn_name.to_string(), param_is_list, proto, body_c))
}

fn lower_py_void_int_list_helper(
    block: &str,
    known_helpers: &BTreeMap<String, usize>,
) -> Option<(String, usize, String, String)> {
    let lines: Vec<&str> = block.lines().collect();
    if lines.len() < 2 {
        return None;
    }
    let header = lines[0].trim();
    let rest = header.strip_prefix("def ")?;
    let (fn_name, after_name) = rest.split_once('(')?;
    let fn_name = fn_name.trim();
    if !is_valid_py_ident(fn_name) || fn_name == "main" {
        return None;
    }
    let (params_str, ret_part) = after_name.rsplit_once(')')?;
    let ret_part = ret_part.trim();
    if ret_part != ":" && ret_part != "-> None:" {
        return None;
    }
    let raw_params = split_top_level_commas(params_str);
    if raw_params.len() < 2 {
        return None;
    }
    // Param 0 must be `<arr>: list[int]` (or untyped `<arr>` indexed in body); remaining params `<p>: int` (or untyped)
    let (arr_name, untyped_mode) = if let Some((arr_p, arr_ty)) = raw_params[0].split_once(':') {
        let an = arr_p.trim();
        if !is_valid_py_ident(an) || arr_ty.trim() != "list[int]" {
            return None;
        }
        (an, false)
    } else {
        let an = raw_params[0].trim();
        if !is_valid_py_ident(an) || !block.contains(&format!("{an}[")) {
            return None;
        }
        (an, true)
    };
    let mut scalar_params: Vec<String> = Vec::new();
    for rp in &raw_params[1..] {
        let pn = if let Some((p, pt)) = rp.split_once(':') {
            if pt.trim() != "int" {
                return None;
            }
            p.trim()
        } else if untyped_mode {
            rp.trim()
        } else {
            return None;
        };
        if !is_valid_py_ident(pn) || pn == arr_name || scalar_params.iter().any(|x| x == pn) {
            return None;
        }
        scalar_params.push(pn.to_string());
    }
    let body_raw = &lines[1..];
    let joined = body_raw.join("\n");
    for bad in ["dict(", "set(", "open(", "eval(", "exec(", "lambda", "yield", "import ", "try:", "except", "print(", "class ", "def "] {
        if joined.contains(bad) {
            return None;
        }
    }
    let desugared = desugar_python_compute_lines(body_raw);
    let float_vars: BTreeSet<String> = BTreeSet::new();
    let float_arrays: BTreeSet<String> = BTreeSet::new();
    let mut int_vars: BTreeSet<String> = BTreeSet::new();
    let mut int_var_alias: BTreeMap<String, String> = BTreeMap::new();
    let mut declared_scopes: Vec<BTreeSet<String>> = vec![BTreeSet::new()];
    let is_declared = |scopes: &[BTreeSet<String>], name: &str| -> bool {
        scopes.iter().any(|s| s.contains(name))
    };
    declared_scopes[0].insert(arr_name.to_string());
    for p in &scalar_params {
        int_vars.insert(p.clone());
        declared_scopes[0].insert(p.clone());
    }
    let len_var = format!("__axon_len_{arr_name}");
    let is_recursive = desugared.iter().any(|l| l.contains(&format!("{fn_name}(")));
    let kw = if is_recursive { "static int" } else { "static inline int" };
    let mut proto = format!("{kw} {fn_name}(int64_t * restrict {arr_name}, size_t {len_var}");
    for p in &scalar_params {
        proto.push_str(&format!(", int64_t {p}"));
    }
    proto.push(')');
    let mut c_out = format!("{proto} {{\n  int __axon_err = 0;\n");
    let proto_decl = format!("{proto};\n");

    let base_indent = desugared
        .iter()
        .find(|l| {
            let t = l.trim();
            !t.is_empty() && !t.starts_with('#') && !(t.starts_with("\"\"\"") && t.ends_with("\"\"\""))
        })
        .map(|l| l.len() - l.trim_start().len())?;
    let mut indent_stack: Vec<usize> = vec![base_indent];
    let mut expect_child_indent = false;
    let mut loop_counter = 0usize;

    let mut di = 0usize;
    while di < desugared.len() {
        let raw = &desugared[di];
        di += 1;
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || (trimmed.len() >= 6 && trimmed.starts_with("\"\"\"") && trimmed.ends_with("\"\"\""))
        {
            continue;
        }
        let ind = raw.len() - raw.trim_start().len();
        if expect_child_indent {
            if ind <= *indent_stack.last().unwrap() {
                return None;
            }
            indent_stack.push(ind);
            expect_child_indent = false;
        } else {
            while indent_stack.len() > 1 && ind < *indent_stack.last().unwrap() {
                indent_stack.pop();
                declared_scopes.pop();
                let pad = "  ".repeat(indent_stack.len());
                c_out.push_str(&format!("{pad}}}\n"));
            }
            if ind != *indent_stack.last().unwrap() {
                return None;
            }
        }
        let pad = "  ".repeat(indent_stack.len());
        if trimmed == "return" {
            c_out.push_str(&format!("{pad}return 0;\n"));
            continue;
        }
        if trimmed == "else:" {
            if c_out.ends_with("}\n") {
                c_out.truncate(c_out.len() - 1);
                c_out.push_str(" else {\n");
            } else {
                return None;
            }
            expect_child_indent = true;
            declared_scopes.push(BTreeSet::new());
            continue;
        }
        if let Some(cond_raw) = trimmed.strip_prefix("if ").and_then(|s| s.strip_suffix(':')) {
            if expr_looks_float(cond_raw, &float_vars, &float_arrays) {
                return None;
            }
            let cond_c = rewrite_py_expr_to_c(cond_raw.trim(), &float_vars, &float_arrays)?;
            let (cond_c, used_rd) = rewrite_checked_i64_reads(&cond_c, arr_name, &len_var)?;
            if used_rd {
                let cv = format!("__axon_c_{loop_counter}");
                loop_counter += 1;
                c_out.push_str(&format!("{pad}int {cv} = ({cond_c}); if (__axon_err) return 1;\n{pad}if ({cv}) {{\n"));
            } else {
                c_out.push_str(&format!("{pad}if ({cond_c}) {{\n"));
            }
            expect_child_indent = true;
            declared_scopes.push(BTreeSet::new());
            continue;
        }
        if let Some(cond_raw) = trimmed.strip_prefix("while ").and_then(|s| s.strip_suffix(':')) {
            if expr_looks_float(cond_raw, &float_vars, &float_arrays) {
                return None;
            }
            let cond_c = rewrite_py_expr_to_c(cond_raw.trim(), &float_vars, &float_arrays)?;
            let (cond_c, used_rd) = rewrite_checked_i64_reads(&cond_c, arr_name, &len_var)?;
            if used_rd {
                c_out.push_str(&format!("{pad}while (1) {{ int __axon_wc = ({cond_c}); if (__axon_err) return 1; if (!__axon_wc) break;\n"));
            } else {
                c_out.push_str(&format!("{pad}while ({cond_c}) {{\n"));
            }
            expect_child_indent = true;
            declared_scopes.push(BTreeSet::new());
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("for ").and_then(|s| s.strip_suffix(':')) {
            let (var_raw, iter_raw) = rest.split_once(" in ")?;
            let var_name = var_raw.trim();
            if !is_valid_py_ident(var_name) || is_declared(&declared_scopes, var_name) {
                return None;
            }
            let range_args = iter_raw.trim().strip_prefix("range(")?.strip_suffix(')')?;
            let rparts = split_top_level_commas(range_args);
            let (start_c, stop_c) = match rparts.len() {
                1 => {
                    if expr_looks_float(&rparts[0], &float_vars, &float_arrays) { return None; }
                    ("0LL".to_string(), rewrite_py_expr_to_c(&rparts[0], &float_vars, &float_arrays)?)
                }
                2 => {
                    if expr_looks_float(&rparts[0], &float_vars, &float_arrays) || expr_looks_float(&rparts[1], &float_vars, &float_arrays) { return None; }
                    (
                        rewrite_py_expr_to_c(&rparts[0], &float_vars, &float_arrays)?,
                        rewrite_py_expr_to_c(&rparts[1], &float_vars, &float_arrays)?,
                    )
                }
                _ => return None,
            };
            // Sound loop-versioned bounds-check hoisting for Lomuto/filter partition loops:
            // `for j in range(lo, hi): if a[j] <op> pivot: a[i], a[j] = a[j], a[i]; i += 1`
            // Precondition `!__axon_err && lo >= 0 && hi >= 0 && (size_t)hi <= len && i == lo`
            // mathematically guarantees `0 <= lo <= i <= j < hi <= len` on every iteration.
            if rparts.len() == 2 {
                let lo_ident = rparts[0].trim();
                let hi_ident = rparts[1].trim();
                if is_valid_py_ident(lo_ident)
                    && is_valid_py_ident(hi_ident)
                    && int_vars.contains(lo_ident)
                    && int_vars.contains(hi_ident)
                    && lo_ident != var_name
                    && hi_ident != var_name
                {
                    let mut body_indices: Vec<usize> = Vec::new();
                    let mut scan = di;
                    while scan < desugared.len() {
                        let st = desugared[scan].trim();
                        if st.is_empty()
                            || st.starts_with('#')
                            || (st.len() >= 6 && st.starts_with("\"\"\"") && st.ends_with("\"\"\""))
                        {
                            scan += 1;
                            continue;
                        }
                        let sind = desugared[scan].len() - desugared[scan].trim_start().len();
                        if sind <= ind {
                            break;
                        }
                        body_indices.push(scan);
                        scan += 1;
                        if body_indices.len() > 6 {
                            break;
                        }
                    }
                    let next_is_else = scan < desugared.len()
                        && desugared[scan].trim() == "else:"
                        && (desugared[scan].len() - desugared[scan].trim_start().len()) == ind;
                    if body_indices.len() == 6 && !next_is_else {
                        let l0 = &desugared[body_indices[0]];
                        let if_ind = l0.len() - l0.trim_start().len();
                        let b1_ind = desugared[body_indices[1]].len() - desugared[body_indices[1]].trim_start().len();
                        let all_body_same_ind = body_indices[1..].iter().all(|&bi| {
                            (desugared[bi].len() - desugared[bi].trim_start().len()) == b1_ind
                        });
                        if if_ind > ind && b1_ind > if_ind && all_body_same_ind {
                            let if_line = l0.trim();
                            let s1 = desugared[body_indices[1]].trim();
                            let s2 = desugared[body_indices[2]].trim();
                            let s3 = desugared[body_indices[3]].trim();
                            let s4 = desugared[body_indices[4]].trim();
                            let s5 = desugared[body_indices[5]].trim();
                            let arr_j = format!("{arr_name}[{var_name}]");
                            // Parse `if a[j] <op> rhs:` or `if rhs <op> a[j]:` with bare int rhs
                            let mut parsed_cond: Option<(String, String)> = None;
                            if let Some(cond_inner) = if_line.strip_prefix("if ").and_then(|s| s.strip_suffix(':')) {
                                let ct = cond_inner.trim();
                                for op in ["<=", ">=", "==", "!=", "<", ">"] {
                                    if let Some((cl, cr)) = ct.split_once(op) {
                                        let cl = cl.trim();
                                        let cr = cr.trim();
                                        if cl == arr_j
                                            && is_valid_py_ident(cr)
                                            && cr != var_name
                                            && cr != arr_name
                                            && int_vars.contains(cr)
                                        {
                                            parsed_cond = Some((format!("{arr_name}[{var_name}] {op} {cr}"), format!("__axon_rdj {op} {cr}")));
                                            break;
                                        }
                                        if cr == arr_j
                                            && is_valid_py_ident(cl)
                                            && cl != var_name
                                            && cl != arr_name
                                            && int_vars.contains(cl)
                                        {
                                            parsed_cond = Some((format!("{cl} {op} {arr_name}[{var_name}]"), format!("{cl} {op} __axon_rdj")));
                                            break;
                                        }
                                    }
                                }
                            }
                            // Parse 4-line desugared swap + `<i_var> += 1`
                            if let (Some((fast_cond, slow_cond_tpl)), Some(i_var_raw)) = (
                                parsed_cond,
                                s5.strip_suffix("+= 1").map(|x| x.trim()),
                            ) {
                                let i_var = i_var_raw;
                                fn parse_arr_rd<'a>(line: &'a str, arr_name: &str) -> Option<(&'a str, &'a str)> {
                                    let eq = find_top_level_assign(line)?;
                                    let t = line[..eq].trim();
                                    let r = line[eq + 1..].trim();
                                    let rest = r.strip_prefix(arr_name)?.strip_prefix('[')?;
                                    let idx = rest.strip_suffix(']')?.trim();
                                    Some((t, idx))
                                }
                                fn parse_arr_wr<'a>(line: &'a str, arr_name: &str) -> Option<(&'a str, &'a str)> {
                                    let eq = find_top_level_assign(line)?;
                                    let l = line[..eq].trim();
                                    let v = line[eq + 1..].trim();
                                    let rest = l.strip_prefix(arr_name)?.strip_prefix('[')?;
                                    let idx = rest.strip_suffix(']')?.trim();
                                    Some((idx, v))
                                }
                                if is_valid_py_ident(i_var)
                                    && int_vars.contains(i_var)
                                    && is_declared(&declared_scopes, i_var)
                                    && i_var != var_name
                                    && i_var != lo_ident
                                    && i_var != hi_ident
                                    && int_var_alias.get(i_var).map(|s| s.as_str()) == Some(lo_ident)
                                    && !py_line_has_ident(&fast_cond, i_var)
                                {
                                    if let (Some((t1, x1)), Some((t2, x2)), Some((y1, v1)), Some((y2, v2))) =
                                        (parse_arr_rd(s1, arr_name), parse_arr_rd(s2, arr_name), parse_arr_wr(s3, arr_name), parse_arr_wr(s4, arr_name))
                                    {
                                        let temps_ok = t1.starts_with("__axon_t")
                                            && t2.starts_with("__axon_t")
                                            && t1 != t2
                                            && !is_declared(&declared_scopes, t1)
                                            && !is_declared(&declared_scopes, t2)
                                            && v1 == t1
                                            && v2 == t2;
                                        let indices_swap = (x1 == var_name && x2 == i_var && y1 == i_var && y2 == var_name)
                                            || (x1 == i_var && x2 == var_name && y1 == var_name && y2 == i_var);
                                        if temps_ok && indices_swap {
                                            let stop_var = format!("__axon_stop_{loop_counter}");
                                            let sw_var = format!("__axon_sw_{loop_counter}");
                                            let rdj_var = format!("__axon_rdj_{loop_counter}");
                                            let rda_var = format!("__axon_rda_{loop_counter}");
                                            let rdb_var = format!("__axon_rdb_{loop_counter}");
                                            loop_counter += 1;
                                            let slow_cond = slow_cond_tpl.replace("__axon_rdj", &rdj_var);
                                            c_out.push_str(&format!(
                                                "{pad}if (!__axon_err && {lo_ident} >= 0 && {hi_ident} >= 0 && (size_t){hi_ident} <= {len_var} && {i_var} == {lo_ident}) {{\n\
                                                 {pad}  for (int64_t {var_name} = {lo_ident}, {stop_var} = {hi_ident}; {var_name} < {stop_var}; {var_name}++) {{\n\
                                                 {pad}    if ({fast_cond}) {{\n\
                                                 {pad}      int64_t {sw_var} = {arr_name}[{i_var}]; {arr_name}[{i_var}] = {arr_name}[{var_name}]; {arr_name}[{var_name}] = {sw_var};\n\
                                                 {pad}      {i_var} += 1;\n\
                                                 {pad}    }}\n\
                                                 {pad}  }}\n\
                                                 {pad}}} else {{\n\
                                                 {pad}  for (int64_t {var_name} = {lo_ident}, {stop_var} = {hi_ident}; {var_name} < {stop_var}; {var_name}++) {{\n\
                                                 {pad}    int64_t {rdj_var} = __axon_read_i64({arr_name}, {len_var}, {var_name}, &__axon_err);\n\
                                                 {pad}    if (__axon_err) return 1;\n\
                                                 {pad}    if ({slow_cond}) {{\n\
                                                 {pad}      int64_t {rda_var} = __axon_read_i64({arr_name}, {len_var}, {x1}, &__axon_err);\n\
                                                 {pad}      int64_t {rdb_var} = __axon_read_i64({arr_name}, {len_var}, {x2}, &__axon_err);\n\
                                                 {pad}      if (__axon_err || {y1} < 0 || (size_t){y1} >= {len_var} || {y2} < 0 || (size_t){y2} >= {len_var}) return 1;\n\
                                                 {pad}      {arr_name}[{y1}] = {rda_var};\n\
                                                 {pad}      {arr_name}[{y2}] = {rdb_var};\n\
                                                 {pad}      {i_var} += 1;\n\
                                                 {pad}    }}\n\
                                                 {pad}  }}\n\
                                                 {pad}}}\n"
                                            ));
                                            int_var_alias.remove(i_var);
                                            int_var_alias.retain(|_, v| v != i_var);
                                            di = body_indices[5] + 1;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let (start_c, rd1) = rewrite_checked_i64_reads(&start_c, arr_name, &len_var)?;
            let (stop_c, rd2) = rewrite_checked_i64_reads(&stop_c, arr_name, &len_var)?;
            int_vars.insert(var_name.to_string());
            let start_var = format!("__axon_start_{loop_counter}");
            let stop_var = format!("__axon_stop_{loop_counter}");
            loop_counter += 1;
            if rd1 || rd2 {
                c_out.push_str(&format!(
                    "{pad}int64_t {start_var} = ({start_c}), {stop_var} = ({stop_c}); if (__axon_err) return 1;\n\
                     {pad}for (int64_t {var_name} = {start_var}; {var_name} < {stop_var}; {var_name}++) {{\n"
                ));
            } else {
                c_out.push_str(&format!(
                    "{pad}for (int64_t {var_name} = ({start_c}), {stop_var} = ({stop_c}); {var_name} < {stop_var}; {var_name}++) {{\n"
                ));
            }
            expect_child_indent = true;
            let mut loop_scope = BTreeSet::new();
            loop_scope.insert(var_name.to_string());
            declared_scopes.push(loop_scope);
            continue;
        }
        // Recursive or sibling void helper call `callee(arr, e1, e2)`
        if let Some((callee, args_rest)) = trimmed.split_once('(') {
            let callee = callee.trim();
            if is_valid_py_ident(callee) && args_rest.ends_with(')') && known_helpers.contains_key(callee) {
                let expected_scalars = known_helpers[callee];
                let args = split_top_level_commas(&args_rest[..args_rest.len() - 1]);
                if args.len() != expected_scalars + 1 || args[0].trim() != arr_name {
                    return None;
                }
                let mut arg_decls = String::new();
                let mut call_c = format!("{callee}({arr_name}, {len_var}");
                let mut any_rd = false;
                for (ai, a) in args[1..].iter().enumerate() {
                    if expr_looks_float(a, &float_vars, &float_arrays) {
                        return None;
                    }
                    let ac = rewrite_py_expr_to_c(a, &float_vars, &float_arrays)?;
                    let (ac, rd) = rewrite_checked_i64_reads(&ac, arr_name, &len_var)?;
                    any_rd |= rd;
                    let av = format!("__axon_arg_{loop_counter}_{ai}");
                    arg_decls.push_str(&format!("int64_t {av} = (int64_t)({ac}); "));
                    call_c.push_str(&format!(", {av}"));
                }
                loop_counter += 1;
                call_c.push(')');
                if any_rd {
                    c_out.push_str(&format!("{pad}{{ {arg_decls}if (__axon_err || {call_c}) return 1; }}\n"));
                } else {
                    c_out.push_str(&format!("{pad}{{ {arg_decls}if ({call_c}) return 1; }}\n"));
                }
                continue;
            }
        }
        // Augmented assign
        let mut handled_aug = false;
        for op in ["+=", "-=", "*="] {
            if let Some((lhs_r, rhs_r)) = trimmed.split_once(op) {
                let lhs_trim = lhs_r.trim();
                let rhs = rhs_r.trim();
                if lhs_trim == arr_name || expr_looks_float(rhs, &float_vars, &float_arrays) {
                    return None;
                }
                let rhs_c = rewrite_py_expr_to_c(rhs, &float_vars, &float_arrays)?;
                let (rhs_c, rd) = rewrite_checked_i64_reads(&rhs_c, arr_name, &len_var)?;
                if is_valid_py_ident(lhs_trim) && int_vars.contains(lhs_trim) && is_declared(&declared_scopes, lhs_trim) {
                    int_var_alias.remove(lhs_trim);
                    int_var_alias.retain(|_, v| v != lhs_trim);
                    if rd {
                        let rv = format!("__axon_rv_{loop_counter}");
                        loop_counter += 1;
                        c_out.push_str(&format!("{pad}{{ int64_t {rv} = (int64_t)({rhs_c}); if (__axon_err) return 1; {lhs_trim} {op} {rv}; }}\n"));
                    } else {
                        c_out.push_str(&format!("{pad}{lhs_trim} {op} ({rhs_c});\n"));
                    }
                    handled_aug = true;
                    break;
                }
                return None;
            }
        }
        if handled_aug {
            continue;
        }
        // Plain assign (scalar or indexed `arr[idx] = expr`)
        if let Some(eq) = find_top_level_assign(trimmed) {
            let lhs = trimmed[..eq].trim();
            let rhs = trimmed[eq + 1..].trim();
            if lhs == arr_name || expr_looks_float(rhs, &float_vars, &float_arrays) {
                return None;
            }
            let rhs_c = rewrite_py_expr_to_c(rhs, &float_vars, &float_arrays)?;
            let (rhs_c, rd_rhs) = rewrite_checked_i64_reads(&rhs_c, arr_name, &len_var)?;
            if is_valid_py_ident(lhs) {
                int_var_alias.remove(lhs);
                int_var_alias.retain(|_, v| v != lhs);
                if indent_stack.len() == 1
                    && is_valid_py_ident(rhs)
                    && int_vars.contains(rhs)
                    && lhs != rhs
                {
                    int_var_alias.insert(lhs.to_string(), rhs.to_string());
                }
                if !is_declared(&declared_scopes, lhs) {
                    int_vars.insert(lhs.to_string());
                    declared_scopes.last_mut().unwrap().insert(lhs.to_string());
                    c_out.push_str(&format!("{pad}int64_t {lhs} = (int64_t)({rhs_c});\n"));
                } else {
                    c_out.push_str(&format!("{pad}{lhs} = (int64_t)({rhs_c});\n"));
                }
                if rd_rhs {
                    c_out.push_str(&format!("{pad}if (__axon_err) return 1;\n"));
                }
                continue;
            }
            if let Some((a_lhs, idx_c)) = parse_indexed_lhs(lhs, &float_vars, &float_arrays) {
                if a_lhs != arr_name {
                    return None;
                }
                let (idx_c, rd_idx) = rewrite_checked_i64_reads(&idx_c, arr_name, &len_var)?;
                let iv = format!("__axon_hi_{loop_counter}");
                let rv = format!("__axon_hv_{loop_counter}");
                loop_counter += 1;
                let err_chk = if rd_rhs || rd_idx { "__axon_err || " } else { "" };
                c_out.push_str(&format!(
                    "{pad}{{ int64_t {iv} = ({idx_c}), {rv} = (int64_t)({rhs_c}); if ({err_chk}{iv} < 0 || (size_t){iv} >= {len_var}) return 1; {arr_name}[{iv}] = {rv}; }}\n"
                ));
                continue;
            }
        }
        return None;
    }
    if expect_child_indent {
        return None;
    }
    while indent_stack.len() > 1 {
        indent_stack.pop();
        let pad = "  ".repeat(indent_stack.len());
        c_out.push_str(&format!("{pad}}}\n"));
    }
    c_out.push_str("  return 0;\n}\n\n");
    Some((fn_name.to_string(), scalar_params.len(), proto_decl, c_out))
}

/// Strip `prefix` ending in `(` and a matching final `)` ONLY when the opening `(` matches the final `)`
/// (depth never drops to 0 before the last character). Prevents `print(fib(1) + fib(2))` mis-stripping!
fn strip_balanced_call<'a>(s: &'a str, prefix_with_lparen: &str) -> Option<&'a str> {
    let rest = s.trim().strip_prefix(prefix_with_lparen)?;
    if !rest.ends_with(')') {
        return None;
    }
    let inner = &rest[..rest.len() - 1];
    let mut depth = 1i32;
    for ch in inner.chars() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth <= 0 {
                    return None;
                }
            }
            _ => {}
        }
    }
    if depth == 1 { Some(inner) } else { None }
}

fn is_forbidden_c_ident(name: &str) -> bool {
    matches!(
        name,
        "auto" | "break" | "case" | "char" | "const" | "continue" | "default" | "do" | "double"
            | "else" | "enum" | "extern" | "float" | "for" | "goto" | "if" | "inline" | "int"
            | "long" | "register" | "restrict" | "return" | "short" | "signed" | "sizeof"
            | "static" | "struct" | "switch" | "typedef" | "union" | "unsigned" | "void"
            | "volatile" | "while" | "main" | "exit" | "div" | "abs" | "labs" | "printf"
            | "malloc" | "calloc" | "realloc" | "free" | "memset" | "sqrt" | "fabs"
    )
}

/// Lower a pure single-return typed integer helper `def fn(p1: int, ...) -> int: return <expr>`
/// (supporting inline ternary `a if cond else b` and self-recursion) into a zero-libpython C `static int64_t` helper.
fn lower_py_pure_int_helper(block: &str, module_const_names: &BTreeSet<String>) -> Option<(String, usize, String, String)> {
    let lines: Vec<&str> = block.lines().collect();
    if lines.len() < 2 {
        return None;
    }
    let header = lines[0].trim();
    let rest = header.strip_prefix("def ")?;
    let (fn_name, after_name) = rest.split_once('(')?;
    let fn_name = fn_name.trim();
    if !is_valid_py_ident(fn_name) || is_forbidden_c_ident(fn_name) {
        return None;
    }
    let (params_str, ret_part) = after_name.rsplit_once(')')?;
    if ret_part.trim() != "-> int:" {
        return None;
    }
    let raw_params = split_top_level_commas(params_str);
    if raw_params.is_empty() {
        return None;
    }
    let mut params: Vec<String> = Vec::new();
    for rp in &raw_params {
        let (pn, pt) = rp.split_once(':')?;
        let pn = pn.trim();
        if !is_valid_py_ident(pn) || is_forbidden_c_ident(pn) || pt.trim() != "int" || params.iter().any(|x| x == pn) {
            return None;
        }
        params.push(pn.to_string());
    }
    let body_lines: Vec<&str> = lines[1..]
        .iter()
        .map(|l| l.trim())
        .filter(|t| !t.is_empty() && !t.starts_with('#') && !(t.len() >= 6 && t.starts_with("\"\"\"") && t.ends_with("\"\"\"")))
        .collect();
    if body_lines.len() != 1 {
        return None;
    }
    let ret_expr = body_lines[0].strip_prefix("return ")?.trim();
    let empty_set: BTreeSet<String> = BTreeSet::new();
    if expr_looks_float(ret_expr, &empty_set, &empty_set) || ret_expr.replace("//", "").contains('/') {
        return None;
    }
    // Validate every identifier token in ret_expr is a param, module const, keyword (`if`/`else`/`and`/`or`), or self-call `fn_name`
    let param_set: BTreeSet<&str> = params.iter().map(|s| s.as_str()).collect();
    for tok in ret_expr.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
        if tok.is_empty() || tok.as_bytes()[0].is_ascii_digit() {
            continue;
        }
        if matches!(tok, "if" | "else" | "and" | "or")
            || tok == fn_name
            || param_set.contains(tok)
            || module_const_names.contains(tok)
        {
            continue;
        }
        return None;
    }
    let body_c = if let Some((a_e, cond_e, b_e)) = split_top_level_ternary(ret_expr) {
        // General associative binary self-recursion tail-accumulator + 1-level peel
        // (e.g., `return n if n < 2 else f(n - 1) + f(n - 2)`): eliminates 75% of call
        // frames just like GCC -O3 while preserving exact O(phi^n) recursive evaluation
        // and UB-free unsigned accumulation.
        let mut peeled_opt: Option<String> = None;
        if params.len() == 1 && !params[0].starts_with("__axon_") {
            let p = &params[0];
            let cond_t = cond_e.trim();
            let base_t = a_e.trim();
            let rec_t = b_e.trim();
            let cmp_parsed: Option<(&str, &str, i64)> = if let Some((l, r)) = cond_t.split_once("<=") {
                if l.trim() == p {
                    r.trim().replace('_', "").parse::<i64>().ok().filter(|&k| (0..=1024).contains(&k)).map(|k| ("<=", ">", k))
                } else { None }
            } else if let Some((l, r)) = cond_t.split_once('<') {
                if l.trim() == p {
                    r.trim().replace('_', "").parse::<i64>().ok().filter(|&k| (0..=1024).contains(&k)).map(|k| ("<", ">=", k))
                } else { None }
            } else {
                None
            };
            let base_is_param = base_t == p;
            let base_lit = base_t.replace('_', "").parse::<i64>().ok().filter(|&v| (-1024..=1024).contains(&v));
            let parse_self_sub = |s: &str| -> Option<i64> {
                let inner = strip_balanced_call(s.trim(), &format!("{fn_name}("))?;
                let (vl, dr) = inner.split_once('-')?;
                if vl.trim() != p {
                    return None;
                }
                dr.trim().replace('_', "").parse::<i64>().ok().filter(|&d| (1..=16).contains(&d))
            };
            if let (Some((cmp_op, neg_op, k_val)), Some((r1, r2))) = (cmp_parsed, rec_t.split_once('+')) {
                if base_is_param || base_lit.is_some() {
                    if let (Some(d1), Some(d2)) = (parse_self_sub(r1), parse_self_sub(r2)) {
                        let base_for = |var: &str| -> String {
                            if base_is_param {
                                format!("(uint64_t){var}")
                            } else {
                                format!("(uint64_t)({}LL)", base_lit.unwrap())
                            }
                        };
                        let b_n1 = base_for("__axon_n1");
                        let b_n1a = base_for("__axon_n1a");
                        let b_n1b = base_for("__axon_n1b");
                        let b_cur = base_for(p);
                        peeled_opt = Some(format!(
                            "uint64_t __axon_acc = 0;\n\
                             \x20\x20while ({p} {neg_op} {k_val}LL) {{\n\
                             \x20\x20\x20\x20int64_t __axon_n1 = {p} - {d1}LL;\n\
                             \x20\x20\x20\x20if (__axon_n1 {cmp_op} {k_val}LL) {{\n\
                             \x20\x20\x20\x20\x20\x20__axon_acc += {b_n1};\n\
                             \x20\x20\x20\x20}} else {{\n\
                             \x20\x20\x20\x20\x20\x20int64_t __axon_n1a = __axon_n1 - {d1}LL;\n\
                             \x20\x20\x20\x20\x20\x20int64_t __axon_n1b = __axon_n1 - {d2}LL;\n\
                             \x20\x20\x20\x20\x20\x20__axon_acc += (__axon_n1a {cmp_op} {k_val}LL ? {b_n1a} : (uint64_t){fn_name}(__axon_n1a));\n\
                             \x20\x20\x20\x20\x20\x20__axon_acc += (__axon_n1b {cmp_op} {k_val}LL ? {b_n1b} : (uint64_t){fn_name}(__axon_n1b));\n\
                             \x20\x20\x20\x20}}\n\
                             \x20\x20\x20\x20{p} -= {d2}LL;\n\
                             \x20\x20}}\n\
                             \x20\x20return (int64_t)(__axon_acc + {b_cur});"
                        ));
                    }
                }
            }
        }
        if let Some(peeled) = peeled_opt {
            peeled
        } else {
            let ac = rewrite_py_expr_to_c(&a_e, &empty_set, &empty_set)?;
            let cc = rewrite_py_expr_to_c(&cond_e, &empty_set, &empty_set)?;
            let bc = rewrite_py_expr_to_c(&b_e, &empty_set, &empty_set)?;
            format!("if ({cc}) return (int64_t)({ac});\n  return (int64_t)({bc});")
        }
    } else {
        let rc = rewrite_py_expr_to_c(ret_expr, &empty_set, &empty_set)?;
        format!("return (int64_t)({rc});")
    };
    let params_c: Vec<String> = params.iter().map(|p| format!("int64_t {p}")).collect();
    let proto = format!("static int64_t {fn_name}({})", params_c.join(", "));
    let body = format!("{proto} {{\n  {body_c}\n}}\n\n");
    Some((fn_name.to_string(), params.len(), format!("{proto};\n"), body))
}

/// Fail-closed general Python-to-C lowerer for standalone numeric `def main() -> None:` compute
/// programs (handles scalar loops, chained/tuple assigns, inline ternary, `math.sqrt`, 1D/2D
/// numeric list comprehensions, `bytearray`, dynamic `list[int]`, typed void `list[int]` helpers,
/// and pure typed integer helpers). Returns `None` on any unsupported Python construct so callers
/// fall back safely to CPython (`WrongAcc == 0`).
fn py_line_has_ident(s: &str, ident: &str) -> bool {
    let bytes = s.as_bytes();
    let ib = ident.as_bytes();
    if ib.is_empty() || ib.len() > bytes.len() {
        return false;
    }
    let mut i = 0;
    while i + ib.len() <= bytes.len() {
        if &bytes[i..i + ib.len()] == ib {
            let left_ok = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let right_ok = i + ib.len() == bytes.len()
                || !(bytes[i + ib.len()].is_ascii_alphanumeric() || bytes[i + ib.len()] == b'_');
            if left_ok && right_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

pub fn try_lower_python_numeric_array_main_to_c(dynamic_python_src: &str) -> Option<String> {
    let module_consts = extract_python_module_scalar_constants(dynamic_python_src);
    let defs = extract_python_top_level_defs(dynamic_python_src);
    let main_pos = defs.iter().position(|(n, _)| n == "main")?;
    // Fast path: 1 pure typed integer helper + `def main() -> None: print(helper(const_int))` (e.g., fib-recursive)
    if defs.len() == 2 {
        let helper_pos = 1 - main_pos;
        let const_names: BTreeSet<String> = module_consts.iter().map(|(k, _, _)| k.clone()).collect();
        if let Some((hname, harity, hproto, hbody)) = lower_py_pure_int_helper(&defs[helper_pos].1, &const_names) {
            let main_lines: Vec<&str> = defs[main_pos]
                .1
                .lines()
                .skip(1)
                .map(|l| l.trim())
                .filter(|t| !t.is_empty() && !t.starts_with('#'))
                .collect();
            if main_lines.len() == 1 {
                if let Some(p_inner) = strip_balanced_call(main_lines[0], "print(") {
                    if let Some(args_s) = strip_balanced_call(p_inner, &format!("{hname}(")) {
                        let args = split_top_level_commas(args_s);
                        let empty_set: BTreeSet<String> = BTreeSet::new();
                        let args_valid = args.len() == harity
                            && args.iter().all(|a| {
                                !expr_looks_float(a, &empty_set, &empty_set)
                                    && !a.replace("//", "").contains('/')
                                    && a.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                                        .all(|tok| tok.is_empty() || tok.as_bytes()[0].is_ascii_digit() || const_names.contains(tok))
                            });
                        if args_valid {
                            // Verify top-level lines outside `def ...` are clean
                            let mut top_ok = true;
                            let mut in_def = false;
                            let mut in_guard = false;
                            for line in dynamic_python_src.lines() {
                                let t = line.trim();
                                if t.is_empty() || t.starts_with('#') {
                                    continue;
                                }
                                let ind = line.len() - line.trim_start().len();
                                if ind == 0 {
                                    in_def = t == "def main():"
                                        || t == "def main() -> None:"
                                        || t.starts_with(&format!("def {hname}("));
                                    in_guard = t == r#"if __name__ == "__main__":"# || t == "if __name__ == '__main__':";
                                    if !in_def && !in_guard {
                                        if let Some(eq) = find_top_level_assign(t) {
                                            let lhs = t[..eq].trim();
                                            if !(is_valid_py_ident(lhs) && module_consts.iter().any(|(k, _, _)| k == lhs)) {
                                                top_ok = false;
                                                break;
                                            }
                                        } else {
                                            top_ok = false;
                                            break;
                                        }
                                    }
                                } else if in_guard && t != "main()" {
                                    top_ok = false;
                                    break;
                                } else if !in_guard && !in_def {
                                    top_ok = false;
                                    break;
                                }
                            }
                            if top_ok {
                                let mut args_c = Vec::new();
                                for a in &args {
                                    args_c.push(format!("(int64_t)({})", rewrite_py_expr_to_c(a, &empty_set, &empty_set)?));
                                }
                                let mut c = String::from("#include <stdint.h>\n#include <stdio.h>\n\n");
                                for (k, v, is_f) in &module_consts {
                                    let clean_v = v.replace('_', "");
                                    let parsed_ok = clean_v.parse::<i64>().map_or(false, |n| n != i64::MIN);
                                    if *is_f || clean_v.contains('.') || !parsed_ok || is_forbidden_c_ident(k) {
                                        return None;
                                    }
                                    c.push_str(&format!("static const int64_t {k} = {clean_v}LL;\n"));
                                }
                                c.push_str(&hproto);
                                c.push_str(&hbody);
                                c.push_str(&format!(
                                    "int main(void) {{\n  printf(\"%lld\\n\", (long long){hname}({}));\n  return 0;\n}}\n",
                                    args_c.join(", ")
                                ));
                                return Some(c);
                            }
                        }
                    }
                }
            }
        }
    }
    // Pre-register void helper arities (exclude any helper returning a value so void helpers
    // defined earlier can never emit a mismatched void call to an int-returning helper).
    let mut helper_arities: BTreeMap<String, usize> = BTreeMap::new();
    for (name, block) in &defs {
        if name == "main" {
            continue;
        }
        if block.lines().skip(1).any(|l| l.trim().starts_with("return ")) {
            continue;
        }
        let header = block.lines().next()?.trim();
        let after_name = header.strip_prefix("def ")?.split_once('(')?.1;
        let params_str = after_name.rsplit_once(')')?.0;
        let raw_params = split_top_level_commas(params_str);
        if raw_params.len() < 2 {
            return None;
        }
        helper_arities.insert(name.clone(), raw_params.len() - 1);
    }
    let mut helper_protos = String::new();
    let mut helpers_c = String::new();
    let mut int_ret_helpers: BTreeMap<String, Vec<bool>> = BTreeMap::new();
    for (name, block) in &defs {
        if name == "main" {
            continue;
        }
        if let Some((_, _, hp, hc)) = lower_py_void_int_list_helper(block, &helper_arities) {
            helper_protos.push_str(&hp);
            helpers_c.push_str(&hc);
        } else if let Some((hname, list_mask, hp, hc)) = lower_py_int_ret_list_helper(block) {
            helper_arities.remove(&hname);
            int_ret_helpers.insert(hname, list_mask);
            helper_protos.push_str(&hp);
            helpers_c.push_str(&hc);
        } else {
            return None;
        }
    }
    // Verify top-level lines outside `def ...` contain ONLY imports (math), scalar consts, comments, or `if __name__ == "__main__": main()`
    let mut in_def = false;
    let mut in_name_guard = false;
    for line in dynamic_python_src.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let ind = line.len() - line.trim_start().len();
        if ind == 0 {
            in_def = trimmed == "def main():"
                || trimmed == "def main() -> None:"
                || (trimmed.starts_with("def ")
                    && (helper_arities.keys().any(|h| trimmed.starts_with(&format!("def {h}(")))
                        || int_ret_helpers.keys().any(|h| trimmed.starts_with(&format!("def {h}(")))));
            in_name_guard = trimmed == r#"if __name__ == "__main__":"# || trimmed == "if __name__ == '__main__':";
            if in_def || in_name_guard || trimmed == "import math" {
                continue;
            }
            if let Some(eq) = find_top_level_assign(trimmed) {
                let lhs = trimmed[..eq].trim();
                if is_valid_py_ident(lhs) && module_consts.iter().any(|(k, _, _)| k == lhs) {
                    continue;
                }
            }
            return None;
        } else if in_name_guard {
            if trimmed != "main()" {
                return None;
            }
        } else if !in_def {
            return None;
        }
    }

    let (_, main_block) = &defs[main_pos];
    let lines: Vec<&str> = main_block.lines().collect();
    if lines.len() < 3 {
        return None;
    }
    let mut last_idx = lines.len() - 1;
    while last_idx > 0 && (lines[last_idx].trim().is_empty() || lines[last_idx].trim().starts_with('#')) {
        last_idx -= 1;
    }
    let last_line = lines[last_idx].trim();
    let print_inner = last_line.strip_prefix("print(")?.strip_suffix(')')?.trim();
    let is_fstring_print = (print_inner.starts_with("f\"") && print_inner.ends_with('"'))
        || (print_inner.starts_with("f'") && print_inner.ends_with('\''));
    if print_inner.is_empty() || (!is_fstring_print && (print_inner.contains('"') || print_inner.contains('\''))) {
        return None;
    }

    let body_raw = &lines[1..last_idx];
    let joined = body_raw.join("\n");
    if !(joined.contains("for ") || joined.contains("while ")) {
        return None;
    }
    if joined.contains("return") || joined.contains("print(") || joined.contains("class ") || joined.contains("def ") {
        return None;
    }
    for bad in ["dict(", "set(", "open(", "eval(", "exec(", "lambda", "yield", "import ", "try:", "except"] {
        if joined.contains(bad) {
            return None;
        }
    }

    let desugared = desugar_python_compute_lines(body_raw);
    let mut float_vars: BTreeSet<String> = BTreeSet::new();
    let mut int_vars: BTreeSet<String> = BTreeSet::new();
    let mut float_arrays: BTreeSet<String> = BTreeSet::new();
    let mut array_lens: BTreeMap<String, String> = BTreeMap::new();
    let mut int_arrays: BTreeSet<String> = BTreeSet::new();
    let mut nonneg_int_arrays: BTreeSet<String> = BTreeSet::new();
    let mut growable_int_arrays: BTreeSet<String> = BTreeSet::new();
    let mut byte_arrays: BTreeSet<String> = BTreeSet::new();
    let mut byte_lits: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut declared_scopes: Vec<BTreeSet<String>> = vec![BTreeSet::new()];
    let mut alloc_arrays: Vec<String> = Vec::new();
    let is_declared = |scopes: &[BTreeSet<String>], name: &str| -> bool {
        scopes.iter().any(|s| s.contains(name))
    };

    let mut c_out = String::new();
    c_out.push_str("#include <math.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n\n");
    c_out.push_str(
        "static inline int64_t __axon_floordiv(int64_t a, int64_t b) {\n\
         \x20\x20if (b == 2) return a >= 0 ? (a >> 1) : (int64_t)(~((~(uint64_t)a) >> 1));\n\
         \x20\x20int64_t q = a / b;\n\
         \x20\x20int64_t r = a % b;\n\
         \x20\x20if (r != 0 && ((r < 0) != (b < 0))) q -= 1;\n\
         \x20\x20return q;\n\
         }\n\n\
         static inline int64_t __axon_mod(int64_t a, int64_t b) {\n\
         \x20\x20int64_t r = a % b;\n\
         \x20\x20if (r != 0 && ((r < 0) != (b < 0))) r += b;\n\
         \x20\x20return r;\n\
         }\n\n\
         static inline int64_t __axon_read_i64(const int64_t *a, size_t len, int64_t idx, int *err) {\n\
         \x20\x20if (idx < 0 || (size_t)idx >= len) { *err = 1; return 0; }\n\
         \x20\x20return a[idx];\n\
         }\n\n",
    );
    for (k, v, is_f) in &module_consts {
        let clean_v = v.replace('_', "");
        if *is_f || clean_v.contains('.') {
            c_out.push_str(&format!("static const double {k} = {clean_v};\n"));
            float_vars.insert(k.clone());
        } else {
            c_out.push_str(&format!("static const int64_t {k} = {clean_v}LL;\n"));
            int_vars.insert(k.clone());
        }
        declared_scopes[0].insert(k.clone());
    }
    c_out.push_str(&helper_protos);
    c_out.push_str(&helpers_c);
    c_out.push_str("int main(void) {\n  int __axon_err = 0;\n  (void)__axon_err;\n");

    let base_indent = desugared
        .iter()
        .find(|l| !l.trim().is_empty())
        .map(|l| l.len() - l.trim_start().len())
        .unwrap_or(4);
    let mut indent_stack: Vec<usize> = vec![base_indent];
    let mut expect_child_indent = false;
    let mut loop_counter = 0usize;

    for (line_idx, raw) in desugared.iter().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let ind = raw.len() - raw.trim_start().len();
        if expect_child_indent {
            if ind <= *indent_stack.last().unwrap() {
                return None;
            }
            indent_stack.push(ind);
            expect_child_indent = false;
        } else {
            while indent_stack.len() > 1 && ind < *indent_stack.last().unwrap() {
                indent_stack.pop();
                declared_scopes.pop();
                let pad = "  ".repeat(indent_stack.len());
                c_out.push_str(&format!("{pad}}}\n"));
            }
            if ind != *indent_stack.last().unwrap() {
                return None;
            }
        }
        let pad = "  ".repeat(indent_stack.len());

        // Compile-time `byte_lits` bindings have no C variable: reject any statement referencing them
        // except the tiled byte-buffer initializer `buf = (pat * (N // len(pat) + 1))[:N]`.
        if !byte_lits.is_empty() && byte_lits.keys().any(|k| py_line_has_ident(trimmed, k)) {
            let is_tiled_init = find_top_level_assign(trimmed).map_or(false, |eq| {
                let r = trimmed[eq + 1..].trim();
                r.starts_with('(') && r.ends_with(']') && r.contains(")[:")
            });
            if !is_tiled_init {
                return None;
            }
        }

        // Skip `sqrt = math.sqrt` alias
        if trimmed == "sqrt = math.sqrt" {
            continue;
        }
        // `break` / `continue`
        if trimmed == "break" {
            c_out.push_str(&format!("{pad}break;\n"));
            continue;
        }
        if trimmed == "continue" {
            c_out.push_str(&format!("{pad}continue;\n"));
            continue;
        }
        // `elif <cond>:`
        if let Some(cond_raw) = trimmed.strip_prefix("elif ").and_then(|s| s.strip_suffix(':')) {
            if c_out.ends_with("}\n") {
                let cond_c = rewrite_py_expr_to_c(cond_raw.trim(), &float_vars, &float_arrays)?;
                c_out.truncate(c_out.len() - 1);
                c_out.push_str(&format!(" else if ({cond_c}) {{\n"));
                expect_child_indent = true;
                declared_scopes.push(BTreeSet::new());
                continue;
            }
            return None;
        }
        // `else:`
        if trimmed == "else:" {
            if c_out.ends_with("}\n") {
                c_out.truncate(c_out.len() - 1);
                c_out.push_str(" else {\n");
            } else {
                return None;
            }
            expect_child_indent = true;
            declared_scopes.push(BTreeSet::new());
            continue;
        }
        // `if <cond>:`
        if let Some(cond_raw) = trimmed.strip_prefix("if ").and_then(|s| s.strip_suffix(':')) {
            let cond_c = rewrite_py_expr_to_c(cond_raw.trim(), &float_vars, &float_arrays)?;
            c_out.push_str(&format!("{pad}if ({cond_c}) {{\n"));
            expect_child_indent = true;
            declared_scopes.push(BTreeSet::new());
            continue;
        }
        // `while <cond>:`
        if let Some(cond_raw) = trimmed.strip_prefix("while ").and_then(|s| s.strip_suffix(':')) {
            let cond_c = rewrite_py_expr_to_c(cond_raw.trim(), &float_vars, &float_arrays)?;
            c_out.push_str(&format!("{pad}while ({cond_c}) {{\n"));
            expect_child_indent = true;
            declared_scopes.push(BTreeSet::new());
            continue;
        }
        // `for <var> in range(...):` or `for <var> in <arr>:`
        if let Some(rest) = trimmed.strip_prefix("for ").and_then(|s| s.strip_suffix(':')) {
            let (var_raw, iter_raw) = rest.split_once(" in ")?;
            let var_name = if var_raw.trim() == "_" {
                let n = format!("__axon_unused_{loop_counter}");
                loop_counter += 1;
                n
            } else {
                if !is_valid_py_ident(var_raw.trim()) || is_declared(&declared_scopes, var_raw.trim()) {
                    return None;
                }
                var_raw.trim().to_string()
            };
            let iter_trim = iter_raw.trim();
            if let Some(len_c) = array_lens.get(iter_trim).cloned() {
                let idx_v = format!("__axon_fi_{loop_counter}");
                loop_counter += 1;
                let elem_ty = if float_arrays.contains(iter_trim) {
                    float_vars.insert(var_name.clone());
                    "double"
                } else {
                    int_vars.insert(var_name.clone());
                    "int64_t"
                };
                c_out.push_str(&format!(
                    "{pad}for (size_t {idx_v} = 0; {idx_v} < {len_c}; {idx_v}++) {{ {elem_ty} {var_name} = {iter_trim}[{idx_v}];\n"
                ));
                expect_child_indent = true;
                let mut loop_scope = BTreeSet::new();
                loop_scope.insert(var_name);
                declared_scopes.push(loop_scope);
                continue;
            }
            let range_args = iter_trim.strip_prefix("range(")?.strip_suffix(')')?;
            let rparts = split_top_level_commas(range_args);
            let (start_c, stop_c) = match rparts.len() {
                1 => ("0LL".to_string(), rewrite_py_expr_to_c(&rparts[0], &float_vars, &float_arrays)?),
                2 => (
                    rewrite_py_expr_to_c(&rparts[0], &float_vars, &float_arrays)?,
                    rewrite_py_expr_to_c(&rparts[1], &float_vars, &float_arrays)?,
                ),
                _ => return None,
            };
            int_vars.insert(var_name.clone());
            let stop_var = format!("__axon_stop_{loop_counter}");
            loop_counter += 1;
            c_out.push_str(&format!(
                "{pad}for (int64_t {var_name} = ({start_c}), {stop_var} = ({stop_c}); {var_name} < {stop_var}; {var_name}++) {{\n"
            ));
            expect_child_indent = true;
            let mut loop_scope = BTreeSet::new();
            loop_scope.insert(var_name);
            declared_scopes.push(loop_scope);
            continue;
        }
        // `arr.append(expr)` on growable `growable_int_arrays`
        if let Some((arr_raw, arg_rest)) = trimmed.split_once(".append(") {
            let arr_name = arr_raw.trim();
            if growable_int_arrays.contains(arr_name) && arg_rest.ends_with(')') {
                let arg = arg_rest[..arg_rest.len() - 1].trim();
                if arg.contains(',') || expr_looks_float(arg, &float_vars, &float_arrays) {
                    return None;
                }
                let val_c = rewrite_py_expr_to_c(arg, &float_vars, &float_arrays)?;
                let len_var = format!("__axon_len_{arr_name}");
                let cap_var = format!("__axon_cap_{arr_name}");
                let nc_var = format!("__axon_nc_{loop_counter}");
                let tmp_var = format!("__axon_np_{loop_counter}");
                loop_counter += 1;
                c_out.push_str(&format!(
                    "{pad}{{ if ({len_var} == {cap_var}) {{ size_t {nc_var} = {cap_var} ? {cap_var} * 2 : 1024; \
                     if ({nc_var} < {cap_var} || {nc_var} > SIZE_MAX / sizeof(int64_t)) return 1; \
                     int64_t *{tmp_var} = (int64_t *)realloc({arr_name}, {nc_var} * sizeof(int64_t)); \
                     if (!{tmp_var}) return 1; {arr_name} = {tmp_var}; {cap_var} = {nc_var}; }} \
                     {arr_name}[{len_var}++] = (int64_t)({val_c}); }}\n"
                ));
                continue;
            }
        }
        // Void `list[int]` helper call: `quicksort(a, 0, N - 1)`
        if let Some((callee, args_rest)) = trimmed.split_once('(') {
            let callee = callee.trim();
            if is_valid_py_ident(callee) && args_rest.ends_with(')') && helper_arities.contains_key(callee) {
                let expected_scalars = helper_arities[callee];
                let args = split_top_level_commas(&args_rest[..args_rest.len() - 1]);
                if args.len() == expected_scalars + 1 {
                    let arr_arg = args[0].trim();
                    if let Some(len_c) = array_lens.get(arr_arg) {
                        if int_arrays.contains(arr_arg) {
                            let mut call_c = format!("{callee}({arr_arg}, {len_c}");
                            let mut ok = true;
                            for a in &args[1..] {
                                if expr_looks_float(a, &float_vars, &float_arrays) {
                                    ok = false;
                                    break;
                                }
                                let ac = rewrite_py_expr_to_c(a, &float_vars, &float_arrays)?;
                                call_c.push_str(&format!(", (int64_t)({ac})"));
                            }
                            if ok {
                                call_c.push(')');
                                c_out.push_str(&format!("{pad}if ({call_c}) return 1;\n"));
                                continue;
                            }
                        }
                    }
                }
                return None;
            }
        }
        // Augmented assignment (`+=`, `-=`, `*=`, `>>=`, `<<=`), including generator `total += sum(expr for x in xs)`
        let mut handled_aug = false;
        for op in ["+=", "-=", "*=", ">>=", "<<="] {
            if let Some((lhs_r, rhs_r)) = trimmed.split_once(op) {
                let lhs_trim = lhs_r.trim();
                let rhs = rhs_r.trim();
                if op == "+=" && is_valid_py_ident(lhs_trim) && rhs.starts_with("sum(") && rhs.ends_with(')') {
                    let inner = rhs[4..rhs.len() - 1].trim();
                    if let Some((elem_e, for_part)) = inner.split_once(" for ") {
                        if let Some((iv, arr_name)) = for_part.split_once(" in ") {
                            let iv = iv.trim();
                            let arr_name = arr_name.trim();
                            if is_valid_py_ident(iv) && !is_declared(&declared_scopes, iv) {
                                if let Some(len_c) = array_lens.get(arr_name).cloned() {
                                    let is_f_arr = float_arrays.contains(arr_name);
                                    if is_f_arr {
                                        float_vars.insert(iv.to_string());
                                    }
                                    let elem_c = rewrite_py_expr_to_c(elem_e.trim(), &float_vars, &float_arrays);
                                    let elem_is_float = expr_looks_float(elem_e, &float_vars, &float_arrays);
                                    if is_f_arr {
                                        float_vars.remove(iv);
                                    }
                                    let elem_c = elem_c?;
                                    if int_vars.contains(lhs_trim) && (is_f_arr || elem_is_float) {
                                        return None;
                                    }
                                    let idx_v = format!("__axon_si_{loop_counter}");
                                    let sl_v = format!("__axon_sl_{}", loop_counter + 1);
                                    loop_counter += 2;
                                    let elem_ty = if is_f_arr { "double" } else { "int64_t" };
                                    // Fast-path for immutable non-negative `list(range(N))` modulo:
                                    // when `x >= 0` and `m > 0`, Python floored `x % m` is identical
                                    // to unsigned `(uint64_t)x % (uint64_t)m` with zero sign-fixup branch.
                                    let mut emitted_nonneg_mod = false;
                                    if !is_f_arr && nonneg_int_arrays.contains(arr_name) {
                                        if let Some((ml, mr)) = elem_e.trim().split_once('%') {
                                            let ml = ml.trim();
                                            let mr = mr.trim();
                                            if ml == iv
                                                && mr != iv
                                                && is_valid_py_ident(mr)
                                                && int_vars.contains(mr)
                                                && !float_vars.contains(mr)
                                            {
                                                let mv = format!("__axon_modv_{loop_counter}");
                                                loop_counter += 1;
                                                c_out.push_str(&format!(
                                                    "{pad}{{ int64_t {mv} = {mr}; if ({mv} > 0) {{ uint64_t {mv}_u = (uint64_t){mv}; \
                                                     for (size_t {idx_v} = 0, {sl_v} = (size_t)({len_c}); {idx_v} < {sl_v}; {idx_v}++) {{ {lhs_trim} += (int64_t)((uint64_t){arr_name}[{idx_v}] % {mv}_u); }} }} \
                                                     else {{ for (size_t {idx_v} = 0, {sl_v} = (size_t)({len_c}); {idx_v} < {sl_v}; {idx_v}++) {{ int64_t {iv} = {arr_name}[{idx_v}]; {lhs_trim} += ({elem_c}); }} }} }}\n"
                                                ));
                                                emitted_nonneg_mod = true;
                                            }
                                        }
                                    }
                                    if !emitted_nonneg_mod {
                                        c_out.push_str(&format!(
                                            "{pad}for (size_t {idx_v} = 0, {sl_v} = (size_t)({len_c}); {idx_v} < {sl_v}; {idx_v}++) {{ {elem_ty} {iv} = {arr_name}[{idx_v}]; {lhs_trim} += ({elem_c}); }}\n"
                                        ));
                                    }
                                    handled_aug = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                let rhs_c = rewrite_py_expr_to_c(rhs, &float_vars, &float_arrays)?;
                if is_valid_py_ident(lhs_trim) {
                    if int_vars.contains(lhs_trim) && expr_looks_float(rhs, &float_vars, &float_arrays) {
                        return None;
                    }
                    c_out.push_str(&format!("{pad}{lhs_trim} {op} ({rhs_c});\n"));
                } else {
                    let (arr, idx_c) = parse_indexed_lhs(lhs_trim, &float_vars, &float_arrays)?;
                    if byte_arrays.contains(&arr) {
                        return None;
                    }
                    let len_c = array_lens.get(&arr)?;
                    if (int_arrays.contains(&arr) || byte_arrays.contains(&arr))
                        && expr_looks_float(rhs, &float_vars, &float_arrays)
                    {
                        return None;
                    }
                    let iv = format!("__axon_ai_{loop_counter}");
                    loop_counter += 1;
                    c_out.push_str(&format!(
                        "{pad}{{ int64_t {iv} = ({idx_c}); if ({iv} < 0 || (size_t){iv} >= {len_c}) return 1; {arr}[{iv}] {op} ({rhs_c}); }}\n"
                    ));
                }
                handled_aug = true;
                break;
            }
        }
        if handled_aug {
            continue;
        }
        // Plain assignment (including 1D/2D list comps, `[0.0] * N`, `list(range(N))`, `bytearray([1]) * N`, slice zero-fill)
        if let Some(eq) = find_top_level_assign(trimmed) {
            let lhs = trimmed[..eq].trim();
            let rhs = trimmed[eq + 1..].trim();
            // Bytearray slice zero-fill: `flags[start::step] = bytes(len(range(start, stop, step)))`
            if lhs.contains("::") && lhs.ends_with(']') && rhs.starts_with("bytes(len(range(") && rhs.ends_with(")))") {
                let lb = lhs.find('[')?;
                let arr = lhs[..lb].trim();
                if !byte_arrays.contains(arr) {
                    return None;
                }
                let slice_inner = &lhs[lb + 1..lhs.len() - 1];
                let (s_start, s_step) = slice_inner.split_once("::")?;
                let rng_inner = &rhs["bytes(len(range(".len()..rhs.len() - 3];
                let rparts = split_top_level_commas(rng_inner);
                if rparts.len() != 3 || rparts[0].trim() != s_start.trim() || rparts[2].trim() != s_step.trim() {
                    return None;
                }
                let st_c = rewrite_py_expr_to_c(s_start.trim(), &float_vars, &float_arrays)?;
                let stop_c = rewrite_py_expr_to_c(rparts[1].trim(), &float_vars, &float_arrays)?;
                let step_c = rewrite_py_expr_to_c(s_step.trim(), &float_vars, &float_arrays)?;
                if expr_looks_float(s_start.trim(), &float_vars, &float_arrays)
                    || expr_looks_float(rparts[1].trim(), &float_vars, &float_arrays)
                    || expr_looks_float(s_step.trim(), &float_vars, &float_arrays)
                {
                    return None;
                }
                let len_c = array_lens.get(arr)?;
                let lv = format!("__axon_bs_{loop_counter}");
                let sv = format!("__axon_be_{loop_counter}");
                let stv = format!("__axon_bt_{loop_counter}");
                loop_counter += 1;
                c_out.push_str(&format!(
                    "{pad}{{ int64_t {lv} = ({st_c}), {sv} = ({stop_c}), {stv} = ({step_c}); \
                     if ({lv} < 0 || {stv} <= 0 || {sv} < 0 || (size_t){sv} != {len_c}) return 1; \
                     size_t {lv}_u = (size_t){lv}, {sv}_u = (size_t){sv}, {stv}_u = (size_t){stv}; \
                     if ({sv}_u <= SIZE_MAX - {stv}_u) {{ for (; {lv}_u < {sv}_u; {lv}_u += {stv}_u) {{ {arr}[{lv}_u] = 0; }} }} \
                     else {{ for (; {lv}_u < {sv}_u; ) {{ {arr}[{lv}_u] = 0; if ({sv}_u - {lv}_u <= {stv}_u) break; {lv}_u += {stv}_u; }} }} }}\n"
                ));
                continue;
            }
            // `a = []` growable dynamic integer list (top-level scope only so `free(a)` at main exit is always in scope)
            if is_valid_py_ident(lhs) && rhs == "[]" {
                if is_declared(&declared_scopes, lhs) || indent_stack.len() != 1 {
                    return None;
                }
                let len_var = format!("__axon_len_{lhs}");
                let cap_var = format!("__axon_cap_{lhs}");
                int_arrays.insert(lhs.to_string());
                growable_int_arrays.insert(lhs.to_string());
                array_lens.insert(lhs.to_string(), len_var.clone());
                declared_scopes.last_mut().unwrap().insert(lhs.to_string());
                alloc_arrays.push(lhs.to_string());
                c_out.push_str(&format!(
                    "{pad}int64_t *{lhs} = NULL;\n\
                     {pad}size_t {len_var} = 0, {cap_var} = 0;\n"
                ));
                continue;
            }
            // `pat = b"..."` byte literal (used for tiled byte buffers)
            if is_valid_py_ident(lhs) && rhs.starts_with("b\"") && rhs.ends_with('"') {
                if is_declared(&declared_scopes, lhs) || indent_stack.len() != 1 {
                    return None;
                }
                let bytes = parse_py_bytes_literal(rhs)?;
                byte_lits.insert(lhs.to_string(), bytes);
                declared_scopes.last_mut().unwrap().insert(lhs.to_string());
                continue;
            }
            // Tiled byte buffer: `buf = (pat * (N // len(pat) + 1))[:N]`
            if is_valid_py_ident(lhs) && rhs.starts_with('(') && rhs.ends_with(']') {
                if let Some((rep_part, slice_part)) = rhs.rsplit_once(")[:") {
                    if is_declared(&declared_scopes, lhs) || indent_stack.len() != 1 {
                        return None;
                    }
                    let n_expr = slice_part.strip_suffix(']')?.trim();
                    let rep_inner = rep_part[1..].trim();
                    if let Some((pat_name, mult_part)) = rep_inner.split_once(" * ") {
                        let pat_name = pat_name.trim();
                        if let Some(pat_bytes) = byte_lits.get(pat_name) {
                            let expected_mult = format!("({n_expr} // len({pat_name}) + 1)");
                            if mult_part.trim() == expected_mult
                                && !expr_looks_float(n_expr, &float_vars, &float_arrays)
                            {
                                let n_c = rewrite_py_expr_to_c(n_expr, &float_vars, &float_arrays)?;
                                let len_var = format!("__axon_len_{lhs}");
                                let raw_var = format!("__axon_raw_{loop_counter}");
                                let pv_var = format!("__axon_pat_{loop_counter}");
                                let ti_var = format!("__axon_ti_{loop_counter}");
                                loop_counter += 1;
                                byte_arrays.insert(lhs.to_string());
                                array_lens.insert(lhs.to_string(), len_var.clone());
                                declared_scopes.last_mut().unwrap().insert(lhs.to_string());
                                alloc_arrays.push(lhs.to_string());
                                let byte_csv = pat_bytes
                                    .iter()
                                    .map(|b| b.to_string())
                                    .collect::<Vec<_>>()
                                    .join(",");
                                let plen = pat_bytes.len();
                                c_out.push_str(&format!(
                                    "{pad}static const uint8_t {pv_var}[{plen}] = {{{byte_csv}}};\n\
                                     {pad}int64_t {raw_var} = ({n_c});\n\
                                     {pad}if ({raw_var} < 0) return 1;\n\
                                     {pad}size_t {len_var} = (size_t){raw_var};\n\
                                     {pad}uint8_t *{lhs} = (uint8_t *)malloc({len_var} > 0 ? {len_var} : 1);\n\
                                     {pad}if (!{lhs}) return 1;\n\
                                     {pad}for (size_t {ti_var} = 0; {ti_var} < {len_var}; {ti_var}++) {{ {lhs}[{ti_var}] = {pv_var}[{ti_var} % {plen}]; }}\n"
                                ));
                                continue;
                            }
                        }
                    }
                }
            }
            // Any other reference to a compile-time `byte_lits` binding (which has no C variable) fails closed.
            if byte_lits.keys().any(|k| py_line_has_ident(trimmed, k)) {
                return None;
            }
            // `buf = bytearray(N)` zero-filled byte array (top-level or inner-scope hoisted)
            if is_valid_py_ident(lhs) && rhs.starts_with("bytearray(") && rhs.ends_with(')') && !rhs.starts_with("bytearray([") {
                if is_declared(&declared_scopes, lhs) {
                    return None;
                }
                let n_expr = rhs["bytearray(".len()..rhs.len() - 1].trim();
                if n_expr.contains(',') || expr_looks_float(n_expr, &float_vars, &float_arrays) {
                    return None;
                }
                let n_c = rewrite_py_expr_to_c(n_expr, &float_vars, &float_arrays)?;
                let len_var = format!("__axon_len_{lhs}");
                let raw_var = format!("__axon_raw_{loop_counter}");
                loop_counter += 1;
                if indent_stack.len() == 1 {
                    byte_arrays.insert(lhs.to_string());
                    array_lens.insert(lhs.to_string(), len_var.clone());
                    declared_scopes.last_mut().unwrap().insert(lhs.to_string());
                    alloc_arrays.push(lhs.to_string());
                    c_out.push_str(&format!(
                        "{pad}int64_t {raw_var} = ({n_c});\n\
                         {pad}size_t {len_var} = {raw_var} > 0 ? (size_t){raw_var} : 0;\n\
                         {pad}uint8_t *{lhs} = (uint8_t *)calloc({len_var} > 0 ? {len_var} : 1, 1);\n\
                         {pad}if (!{lhs}) return 1;\n"
                    ));
                } else {
                    if int_arrays.contains(lhs) || float_arrays.contains(lhs) || int_vars.contains(lhs) || float_vars.contains(lhs) {
                        return None;
                    }
                    if !byte_arrays.contains(lhs) {
                        let marker = "int main(void) {\n";
                        if let Some(mpos) = c_out.find(marker) {
                            let ins = format!("  uint8_t *{lhs} = NULL;\n  size_t {len_var} = 0;\n");
                            c_out.insert_str(mpos + marker.len(), &ins);
                            byte_arrays.insert(lhs.to_string());
                            array_lens.insert(lhs.to_string(), len_var.clone());
                            alloc_arrays.push(lhs.to_string());
                        } else {
                            return None;
                        }
                    }
                    declared_scopes.last_mut().unwrap().insert(lhs.to_string());
                    c_out.push_str(&format!(
                        "{pad}{{ int64_t {raw_var} = ({n_c});\n\
                         {pad}  size_t __axon_nl_{loop_counter} = {raw_var} > 0 ? (size_t){raw_var} : 0;\n\
                         {pad}  free({lhs});\n\
                         {pad}  {lhs} = (uint8_t *)calloc(__axon_nl_{loop_counter} > 0 ? __axon_nl_{loop_counter} : 1, 1);\n\
                         {pad}  if (!{lhs}) return 1;\n\
                         {pad}  {len_var} = __axon_nl_{loop_counter}; }}\n"
                    ));
                }
                continue;
            }
            // `arr = bytearray([1]) * (N)`
            if is_valid_py_ident(lhs) && rhs.starts_with("bytearray([") {
                if let Some((head, n_expr)) = rhs.split_once("]) * ") {
                    if is_declared(&declared_scopes, lhs) {
                        return None;
                    }
                    let fill_val = head.strip_prefix("bytearray([")?.trim();
                    if fill_val.contains(',')
                        || expr_looks_float(fill_val, &float_vars, &float_arrays)
                        || expr_looks_float(n_expr.trim(), &float_vars, &float_arrays)
                    {
                        return None;
                    }
                    let fill_c = rewrite_py_expr_to_c(fill_val, &float_vars, &float_arrays)?;
                    let n_c = rewrite_py_expr_to_c(n_expr.trim(), &float_vars, &float_arrays)?;
                    let len_var = format!("__axon_len_{lhs}");
                    let raw_var = format!("__axon_raw_{loop_counter}");
                    let fv_var = format!("__axon_fv_{loop_counter}");
                    loop_counter += 1;
                    byte_arrays.insert(lhs.to_string());
                    array_lens.insert(lhs.to_string(), len_var.clone());
                    declared_scopes.last_mut().unwrap().insert(lhs.to_string());
                    alloc_arrays.push(lhs.to_string());
                    c_out.push_str(&format!(
                        "{pad}int64_t {fv_var} = ({fill_c});\n\
                         {pad}if ({fv_var} < 0 || {fv_var} > 255) return 1;\n\
                         {pad}int64_t {raw_var} = ({n_c});\n\
                         {pad}size_t {len_var} = {raw_var} > 0 ? (size_t){raw_var} : 0;\n\
                         {pad}uint8_t *{lhs} = (uint8_t *)malloc({len_var} > 0 ? {len_var} : 1);\n\
                         {pad}if (!{lhs}) return 1;\n\
                         {pad}if ({len_var} > 0) memset({lhs}, (int){fv_var}, {len_var});\n"
                    ));
                    continue;
                }
            }
            // `xs = list(range(N))`
            if is_valid_py_ident(lhs) && rhs.starts_with("list(range(") && rhs.ends_with("))") {
                if is_declared(&declared_scopes, lhs) {
                    return None;
                }
                let n_expr = &rhs["list(range(".len()..rhs.len() - 2];
                if n_expr.contains(',') || expr_looks_float(n_expr.trim(), &float_vars, &float_arrays) {
                    return None;
                }
                let n_c = rewrite_py_expr_to_c(n_expr.trim(), &float_vars, &float_arrays)?;
                let len_var = format!("__axon_len_{lhs}");
                let raw_var = format!("__axon_raw_{loop_counter}");
                let iv = format!("__axon_ri_{loop_counter}");
                loop_counter += 1;
                int_arrays.insert(lhs.to_string());
                growable_int_arrays.insert(lhs.to_string());
                // Strict allowlist: mark `list(range(N))` as provably immutable & non-negative
                // ONLY if every other occurrence of `lhs` in `main` is a strictly read-only
                // iteration (`for v in lhs:` or `acc += sum(expr for v in lhs)` where neither
                // `acc`, `v`, nor `expr` references `lhs`). Any reassignment, aliasing,
                // subscripting, method call, or argument passing conservatively disables it.
                let is_readonly_nonneg = desugared.iter().enumerate().all(|(idx, l)| {
                    if idx == line_idx {
                        return true;
                    }
                    let lt = l.trim();
                    if lt.is_empty() || lt.starts_with('#') || !py_line_has_ident(lt, lhs) {
                        return true;
                    }
                    // Allow `for <v> in <lhs>:`
                    if let Some(rest) = lt.strip_prefix("for ").and_then(|s| s.strip_suffix(':')) {
                        if let Some((v, iter_e)) = rest.split_once(" in ") {
                            let vt = v.trim();
                            if (vt == "_" || is_valid_py_ident(vt)) && vt != lhs && iter_e.trim() == lhs {
                                return true;
                            }
                        }
                    }
                    // Allow `<acc> += sum(<elem> for <v> in <lhs>)`
                    if let Some((acc_raw, rhs_raw)) = lt.split_once("+=") {
                        let acc_t = acc_raw.trim();
                        if is_valid_py_ident(acc_t) && acc_t != lhs {
                            if let Some(inner) = rhs_raw.trim().strip_prefix("sum(").and_then(|s| s.strip_suffix(')')) {
                                if let Some((elem_e, rest)) = inner.split_once(" for ") {
                                    if let Some((iv, iter_e)) = rest.split_once(" in ") {
                                        let ivt = iv.trim();
                                        if is_valid_py_ident(ivt)
                                            && ivt != lhs
                                            && iter_e.trim() == lhs
                                            && !py_line_has_ident(elem_e, lhs)
                                        {
                                            return true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    false
                });
                if is_readonly_nonneg {
                    nonneg_int_arrays.insert(lhs.to_string());
                }
                array_lens.insert(lhs.to_string(), len_var.clone());
                declared_scopes.last_mut().unwrap().insert(lhs.to_string());
                alloc_arrays.push(lhs.to_string());
                c_out.push_str(&format!(
                    "{pad}int64_t {raw_var} = ({n_c});\n\
                     {pad}size_t {len_var} = {raw_var} > 0 ? (size_t){raw_var} : 0;\n\
                     {pad}int64_t *{lhs} = (int64_t *)malloc(({len_var} > 0 ? {len_var} : 1) * sizeof(int64_t));\n\
                     {pad}if (!{lhs}) return 1;\n\
                     {pad}for (size_t {iv} = 0; {iv} < {len_var}; {iv}++) {{ {lhs}[{iv}] = (int64_t){iv}; }}\n"
                ));
                continue;
            }
            // `arr = [<int_expr>] * <n_expr>` integer-filled array (supports top-level & loop-reallocated arrays!)
            if is_valid_py_ident(lhs) && rhs.starts_with('[') && !rhs.starts_with("[0.0] * ") {
                if let Some((head, n_expr)) = rhs.split_once("] * ") {
                    let fill_val = head[1..].trim();
                    let n_expr = n_expr.trim();
                    if !fill_val.is_empty()
                        && !fill_val.contains(',')
                        && !fill_val.contains(" for ")
                        && !n_expr.contains(',')
                        && !expr_looks_float(fill_val, &float_vars, &float_arrays)
                        && !expr_looks_float(n_expr, &float_vars, &float_arrays)
                    {
                        if !is_declared(&declared_scopes, lhs) && indent_stack.len() == 1 {
                            let fill_c = rewrite_py_expr_to_c(fill_val, &float_vars, &float_arrays)?;
                            let n_c = rewrite_py_expr_to_c(n_expr, &float_vars, &float_arrays)?;
                            let len_var = format!("__axon_len_{lhs}");
                            let raw_var = format!("__axon_raw_{loop_counter}");
                            let fv_var = format!("__axon_fv_{loop_counter}");
                            let fi_var = format!("__axon_fi_{loop_counter}");
                            loop_counter += 1;
                            int_arrays.insert(lhs.to_string());
                            array_lens.insert(lhs.to_string(), len_var.clone());
                            declared_scopes.last_mut().unwrap().insert(lhs.to_string());
                            alloc_arrays.push(lhs.to_string());
                            if fill_val == "0" {
                                c_out.push_str(&format!(
                                    "{pad}int64_t {raw_var} = ({n_c});\n\
                                     {pad}size_t {len_var} = {raw_var} > 0 ? (size_t){raw_var} : 0;\n\
                                     {pad}int64_t *{lhs} = (int64_t *)calloc({len_var} > 0 ? {len_var} : 1, sizeof(int64_t));\n\
                                     {pad}if (!{lhs}) return 1;\n"
                                ));
                            } else {
                                c_out.push_str(&format!(
                                    "{pad}int64_t {raw_var} = ({n_c}), {fv_var} = (int64_t)({fill_c});\n\
                                     {pad}size_t {len_var} = {raw_var} > 0 ? (size_t){raw_var} : 0;\n\
                                     {pad}int64_t *{lhs} = (int64_t *)malloc(({len_var} > 0 ? {len_var} : 1) * sizeof(int64_t));\n\
                                     {pad}if (!{lhs}) return 1;\n\
                                     {pad}for (size_t {fi_var} = 0; {fi_var} < {len_var}; {fi_var}++) {{ {lhs}[{fi_var}] = {fv_var}; }}\n"
                                ));
                            }
                            continue;
                        } else if !is_declared(&declared_scopes, lhs) && indent_stack.len() > 1 {
                            // Loop-scoped integer fill array: emit stack-freed allocation by hoisting declaration?
                            // Use block-local pointer with cleanup only if `lhs` is never skipped by break/continue,
                            // or better: hoist `int64_t *lhs = NULL; size_t __axon_len_lhs = 0;` into `int main(void) {`!
                            let fill_c = rewrite_py_expr_to_c(fill_val, &float_vars, &float_arrays)?;
                            let n_c = rewrite_py_expr_to_c(n_expr, &float_vars, &float_arrays)?;
                            let len_var = format!("__axon_len_{lhs}");
                            let raw_var = format!("__axon_raw_{loop_counter}");
                            let fv_var = format!("__axon_fv_{loop_counter}");
                            let fi_var = format!("__axon_fi_{loop_counter}");
                            loop_counter += 1;
                            if !int_arrays.contains(lhs) {
                                let marker = "int main(void) {\n";
                                if let Some(mpos) = c_out.find(marker) {
                                    let ins = format!("  int64_t *{lhs} = NULL;\n  size_t {len_var} = 0;\n");
                                    c_out.insert_str(mpos + marker.len(), &ins);
                                    int_arrays.insert(lhs.to_string());
                                    array_lens.insert(lhs.to_string(), len_var.clone());
                                    alloc_arrays.push(lhs.to_string());
                                } else {
                                    return None;
                                }
                            }
                            declared_scopes.last_mut().unwrap().insert(lhs.to_string());
                            c_out.push_str(&format!(
                                "{pad}{{ int64_t {raw_var} = ({n_c}), {fv_var} = (int64_t)({fill_c});\n\
                                 {pad}  size_t __axon_nl_{loop_counter} = {raw_var} > 0 ? (size_t){raw_var} : 0;\n\
                                 {pad}  if (!{lhs} || {len_var} < __axon_nl_{loop_counter}) {{ free({lhs}); {lhs} = (int64_t *)malloc((__axon_nl_{loop_counter} > 0 ? __axon_nl_{loop_counter} : 1) * sizeof(int64_t)); if (!{lhs}) return 1; }}\n\
                                 {pad}  {len_var} = __axon_nl_{loop_counter};\n\
                                 {pad}  for (size_t {fi_var} = 0; {fi_var} < {len_var}; {fi_var}++) {{ {lhs}[{fi_var}] = {fv_var}; }} }}\n"
                            ));
                            continue;
                        }
                    }
                }
            }
            // `c = [0.0] * (N * N)` zero-filled float array
            if is_valid_py_ident(lhs) && rhs.starts_with("[0.0] * ") {
                if is_declared(&declared_scopes, lhs) {
                    return None;
                }
                let n_expr = rhs.strip_prefix("[0.0] * ")?.trim();
                if n_expr.contains(',') || expr_looks_float(n_expr, &float_vars, &float_arrays) {
                    return None;
                }
                let n_c = rewrite_py_expr_to_c(n_expr, &float_vars, &float_arrays)?;
                let len_var = format!("__axon_len_{lhs}");
                let raw_var = format!("__axon_raw_{loop_counter}");
                loop_counter += 1;
                float_arrays.insert(lhs.to_string());
                array_lens.insert(lhs.to_string(), len_var.clone());
                declared_scopes.last_mut().unwrap().insert(lhs.to_string());
                alloc_arrays.push(lhs.to_string());
                c_out.push_str(&format!(
                    "{pad}int64_t {raw_var} = ({n_c});\n\
                     {pad}size_t {len_var} = {raw_var} > 0 ? (size_t){raw_var} : 0;\n\
                     {pad}double *{lhs} = (double *)calloc({len_var} > 0 ? {len_var} : 1, sizeof(double));\n\
                     {pad}if (!{lhs}) return 1;\n"
                ));
                continue;
            }
            // 1D or 2D List comprehension: `arr = [expr for v1 in range(N1) [for v2 in range(N2)]]`
            if is_valid_py_ident(lhs) && rhs.starts_with('[') && rhs.ends_with(']') {
                if is_declared(&declared_scopes, lhs) {
                    return None;
                }
                let inner = rhs[1..rhs.len() - 1].trim();
                let (elem_expr, for_rest) = inner.split_once(" for ")?;
                if for_rest.contains(" if ") {
                    return None;
                }
                if let Some((for1, for2)) = for_rest.split_once(" for ") {
                    if for2.contains(" for ") {
                        return None;
                    }
                    // 2D flattened comprehension
                    let (v1, it1) = for1.split_once(" in ")?;
                    let (v2, it2) = for2.split_once(" in ")?;
                    let (v1, v2) = (v1.trim(), v2.trim());
                    if !is_valid_py_ident(v1) || !is_valid_py_ident(v2) || v1 == v2 {
                        return None;
                    }
                    let r1 = it1.trim().strip_prefix("range(")?.strip_suffix(')')?.trim();
                    let r2 = it2.trim().strip_prefix("range(")?.strip_suffix(')')?.trim();
                    if r1.contains(',') || r2.contains(',')
                        || expr_looks_float(r1, &float_vars, &float_arrays)
                        || expr_looks_float(r2, &float_vars, &float_arrays)
                    {
                        return None;
                    }
                    let n1 = rewrite_py_expr_to_c(r1, &float_vars, &float_arrays)?;
                    let n2 = rewrite_py_expr_to_c(r2, &float_vars, &float_arrays)?;
                    let elem_c = rewrite_py_expr_to_c(elem_expr.trim(), &float_vars, &float_arrays)?;
                    let len_var = format!("__axon_len_{lhs}");
                    let idx_v = format!("__axon_ci_{loop_counter}");
                    let n1_v = format!("__axon_n1_{}", loop_counter + 1);
                    let n2_v = format!("__axon_n2_{}", loop_counter + 1);
                    loop_counter += 2;
                    float_arrays.insert(lhs.to_string());
                    array_lens.insert(lhs.to_string(), len_var.clone());
                    declared_scopes.last_mut().unwrap().insert(lhs.to_string());
                    alloc_arrays.push(lhs.to_string());
                    c_out.push_str(&format!(
                        "{pad}int64_t {n1_v} = ({n1}), {n2_v} = ({n2});\n\
                         {pad}if ({n1_v} < 0) {n1_v} = 0; if ({n2_v} < 0) {n2_v} = 0;\n\
                         {pad}if ({n1_v} > 0 && (size_t){n2_v} > SIZE_MAX / (size_t){n1_v}) return 1;\n\
                         {pad}size_t {len_var} = (size_t){n1_v} * (size_t){n2_v};\n\
                         {pad}double *{lhs} = (double *)calloc({len_var} > 0 ? {len_var} : 1, sizeof(double));\n\
                         {pad}if (!{lhs}) return 1;\n\
                         {pad}size_t {idx_v} = 0;\n\
                         {pad}for (int64_t {v1} = 0; {v1} < {n1_v}; {v1}++) {{\n\
                         {pad}  for (int64_t {v2} = 0; {v2} < {n2_v}; {v2}++) {{ {lhs}[{idx_v}++] = (double)({elem_c}); }}\n\
                         {pad}}}\n"
                    ));
                    continue;
                }
                let (lvar, iter_part) = for_rest.split_once(" in ")?;
                let lvar = lvar.trim();
                if !is_valid_py_ident(lvar) {
                    return None;
                }
                let n_expr = iter_part.trim().strip_prefix("range(")?.strip_suffix(')')?.trim();
                if n_expr.contains(',') || expr_looks_float(n_expr, &float_vars, &float_arrays) {
                    return None;
                }
                let n_c = rewrite_py_expr_to_c(n_expr, &float_vars, &float_arrays)?;
                let elem_is_float = expr_looks_float(elem_expr.trim(), &float_vars, &float_arrays);
                let elem_c = rewrite_py_expr_to_c(elem_expr.trim(), &float_vars, &float_arrays)?;
                let len_var = format!("__axon_len_{lhs}");
                let raw_var = format!("__axon_raw_{loop_counter}");
                loop_counter += 1;
                array_lens.insert(lhs.to_string(), len_var.clone());
                declared_scopes.last_mut().unwrap().insert(lhs.to_string());
                alloc_arrays.push(lhs.to_string());
                if elem_is_float {
                    float_arrays.insert(lhs.to_string());
                    c_out.push_str(&format!(
                        "{pad}int64_t {raw_var} = ({n_c});\n\
                         {pad}size_t {len_var} = {raw_var} > 0 ? (size_t){raw_var} : 0;\n\
                         {pad}double *{lhs} = (double *)calloc({len_var} > 0 ? {len_var} : 1, sizeof(double));\n\
                         {pad}if (!{lhs}) return 1;\n\
                         {pad}for (int64_t {lvar} = 0; {lvar} < (int64_t){len_var}; {lvar}++) {{ {lhs}[{lvar}] = (double)({elem_c}); }}\n"
                    ));
                } else {
                    int_arrays.insert(lhs.to_string());
                    c_out.push_str(&format!(
                        "{pad}int64_t {raw_var} = ({n_c});\n\
                         {pad}size_t {len_var} = {raw_var} > 0 ? (size_t){raw_var} : 0;\n\
                         {pad}int64_t *{lhs} = (int64_t *)calloc({len_var} > 0 ? {len_var} : 1, sizeof(int64_t));\n\
                         {pad}if (!{lhs}) return 1;\n\
                         {pad}for (int64_t {lvar} = 0; {lvar} < (int64_t){len_var}; {lvar}++) {{ {lhs}[{lvar}] = (int64_t)({elem_c}); }}\n"
                    ));
                }
                continue;
            }
            // Pure integer-returning `list[int]` helper call: `v = eval_node(kind, val, lhs, rhs, 0, rep * 13)`
            if is_valid_py_ident(lhs) {
                if let Some((callee, _)) = rhs.split_once('(') {
                    let callee = callee.trim();
                    if let Some(list_mask) = int_ret_helpers.get(callee) {
                        if let Some(args_s) = strip_balanced_call(rhs, &format!("{callee}(")) {
                            let args = split_top_level_commas(args_s);
                            if args.len() == list_mask.len() {
                                let mut c_args: Vec<String> = Vec::new();
                                let mut ok = true;
                                for (a, &is_l) in args.iter().zip(list_mask.iter()) {
                                    let at = a.trim();
                                    if is_l {
                                        if let Some(len_c) = array_lens.get(at) {
                                            if int_arrays.contains(at) {
                                                c_args.push(at.to_string());
                                                c_args.push(len_c.clone());
                                            } else {
                                                ok = false;
                                                break;
                                            }
                                        } else {
                                            ok = false;
                                            break;
                                        }
                                    } else if array_lens.contains_key(at)
                                        || expr_looks_float(at, &float_vars, &float_arrays)
                                    {
                                        ok = false;
                                        break;
                                    } else if let Some(ac) = rewrite_py_expr_to_c(at, &float_vars, &float_arrays) {
                                        c_args.push(format!("(int64_t)({ac})"));
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                }
                                if ok {
                                    c_args.push("0".to_string());
                                    c_args.push("&__axon_err".to_string());
                                    let call_c = format!("{callee}({})", c_args.join(", "));
                                    if !is_declared(&declared_scopes, lhs) {
                                        int_vars.insert(lhs.to_string());
                                        declared_scopes.last_mut().unwrap().insert(lhs.to_string());
                                        c_out.push_str(&format!("{pad}int64_t {lhs} = {call_c}; if (__axon_err) return 1;\n"));
                                    } else if !float_vars.contains(lhs) {
                                        c_out.push_str(&format!("{pad}{lhs} = {call_c}; if (__axon_err) return 1;\n"));
                                    } else {
                                        return None;
                                    }
                                    continue;
                                }
                            }
                            return None;
                        }
                    }
                }
            }
            // Same-kind array pointer move-reassignment (e.g. `state = nstate`, `keys = nkeys`)
            if is_valid_py_ident(lhs)
                && is_valid_py_ident(rhs)
                && lhs != rhs
                && array_lens.contains_key(lhs)
                && array_lens.contains_key(rhs)
                && !growable_int_arrays.contains(lhs)
                && !growable_int_arrays.contains(rhs)
                && alloc_arrays.iter().any(|a| a == lhs)
                && alloc_arrays.iter().any(|a| a == rhs)
            {
                let same_kind = (byte_arrays.contains(lhs) && byte_arrays.contains(rhs))
                    || (int_arrays.contains(lhs) && int_arrays.contains(rhs))
                    || (float_arrays.contains(lhs) && float_arrays.contains(rhs));
                if !same_kind {
                    return None;
                }
                let dst_len = array_lens[lhs].clone();
                let src_len = array_lens[rhs].clone();
                c_out.push_str(&format!(
                    "{pad}free({lhs}); {lhs} = {rhs}; {dst_len} = {src_len}; {rhs} = NULL; {src_len} = 0;\n"
                ));
                continue;
            }
            let rhs_c = rewrite_py_expr_to_c(rhs, &float_vars, &float_arrays)?;
            if is_valid_py_ident(lhs) {
                if !is_declared(&declared_scopes, lhs) {
                    let is_f = expr_looks_float(rhs, &float_vars, &float_arrays);
                    if is_f {
                        float_vars.insert(lhs.to_string());
                        c_out.push_str(&format!("{pad}double {lhs} = (double)({rhs_c});\n"));
                    } else {
                        int_vars.insert(lhs.to_string());
                        c_out.push_str(&format!("{pad}int64_t {lhs} = (int64_t)({rhs_c});\n"));
                    }
                    declared_scopes.last_mut().unwrap().insert(lhs.to_string());
                } else {
                    if int_vars.contains(lhs) && expr_looks_float(rhs, &float_vars, &float_arrays) {
                        return None;
                    }
                    c_out.push_str(&format!("{pad}{lhs} = ({rhs_c});\n"));
                }
                continue;
            }
            // Indexed assignment `arr[idx_expr] = expr` with bounds check and fail-closed type check
            if let Some((arr, idx_c)) = parse_indexed_lhs(lhs, &float_vars, &float_arrays) {
                let len_c = array_lens.get(&arr)?;
                if (int_arrays.contains(&arr) || byte_arrays.contains(&arr))
                    && expr_looks_float(rhs, &float_vars, &float_arrays)
                {
                    return None;
                }
                let iv = format!("__axon_wi_{loop_counter}");
                loop_counter += 1;
                if byte_arrays.contains(&arr) {
                    let bv = format!("__axon_bv_{loop_counter}");
                    loop_counter += 1;
                    c_out.push_str(&format!(
                        "{pad}{{ int64_t {iv} = ({idx_c}), {bv} = ({rhs_c}); if ({iv} < 0 || (size_t){iv} >= {len_c} || {bv} < 0 || {bv} > 255) return 1; {arr}[{iv}] = (uint8_t){bv}; }}\n"
                    ));
                } else {
                    c_out.push_str(&format!(
                        "{pad}{{ int64_t {iv} = ({idx_c}); if ({iv} < 0 || (size_t){iv} >= {len_c}) return 1; {arr}[{iv}] = ({rhs_c}); }}\n"
                    ));
                }
                continue;
            }
        }
        // Any unrecognized statement -> fail closed!
        return None;
    }

    if expect_child_indent {
        return None;
    }
    while indent_stack.len() > 1 {
        indent_stack.pop();
        let pad = "  ".repeat(indent_stack.len());
        c_out.push_str(&format!("{pad}}}\n"));
    }

    // Final print statement (fail closed on raw float prints or compile-time byte_lits refs)
    if !byte_lits.is_empty() && byte_lits.keys().any(|k| py_line_has_ident(print_inner, k)) {
        return None;
    }
    if is_fstring_print {
        let fbody = &print_inner[2..print_inner.len() - 1];
        let mut fmt_str = String::new();
        let mut fmt_args: Vec<String> = Vec::new();
        let mut chars = fbody.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '{' {
                let mut expr_buf = String::new();
                let mut closed = false;
                while let Some(ec) = chars.next() {
                    if ec == '}' {
                        closed = true;
                        break;
                    }
                    expr_buf.push(ec);
                }
                let eb = expr_buf.trim();
                if !closed
                    || eb.is_empty()
                    || eb.contains(':')
                    || eb.contains('!')
                    || expr_looks_float(eb, &float_vars, &float_arrays)
                {
                    return None;
                }
                let ec = rewrite_py_expr_to_c(eb, &float_vars, &float_arrays)?;
                fmt_str.push_str("%lld");
                fmt_args.push(format!("(long long)({ec})"));
            } else if ch == '}' || ch == '%' || ch == '\\' || ch == '"' {
                return None;
            } else {
                fmt_str.push(ch);
            }
        }
        if fmt_args.is_empty() {
            return None;
        }
        c_out.push_str(&format!("  printf(\"{fmt_str}\\n\", {});\n", fmt_args.join(", ")));
    } else if let Some((arr_raw, cnt_arg)) = print_inner.split_once(".count(").and_then(|(a, r)| Some((a.trim(), r.strip_suffix(')')?.trim()))) {
        if !byte_arrays.contains(arr_raw) || cnt_arg.contains(',') || expr_looks_float(cnt_arg, &float_vars, &float_arrays) {
            return None;
        }
        let len_c = array_lens.get(arr_raw)?;
        let val_c = rewrite_py_expr_to_c(cnt_arg, &float_vars, &float_arrays)?;
        c_out.push_str(&format!(
            "  int64_t __axon_cv = ({val_c});\n\
             \x20\x20if (__axon_cv < 0 || __axon_cv > 255) return 1;\n\
             \x20\x20int64_t __axon_cnt = 0;\n\
             \x20\x20for (size_t __axon_ci = 0; __axon_ci < {len_c}; __axon_ci++) {{ __axon_cnt += ({arr_raw}[__axon_ci] == (uint8_t)__axon_cv); }}\n\
             \x20\x20printf(\"%lld\\n\", (long long)__axon_cnt);\n"
        ));
    } else if let Some(int_arg) = print_inner.strip_prefix("int(").and_then(|s| s.strip_suffix(')')) {
        let mut inner_expr = int_arg.trim().to_string();
        // Expand `sum(arr)` inside `print(int(sum(c) * 64.0))` using token-boundary matching
        for (arr_name, len_c) in &array_lens {
            let needle = format!("sum({arr_name})");
            let sum_var = format!("__axon_sum_{arr_name}");
            let (replaced, changed) = replace_call_token_boundary(&inner_expr, &needle, &sum_var);
            if changed {
                let ty = if float_arrays.contains(arr_name) { "double" } else { "int64_t" };
                c_out.push_str(&format!(
                    "  {ty} {sum_var} = 0;\n\
                     \x20\x20for (size_t __axon_si = 0; __axon_si < {len_c}; __axon_si++) {{ {sum_var} += {arr_name}[__axon_si]; }}\n"
                ));
                if float_arrays.contains(arr_name) {
                    float_vars.insert(sum_var.clone());
                } else {
                    int_vars.insert(sum_var.clone());
                }
                inner_expr = replaced;
            }
        }
        let expr_c = rewrite_py_expr_to_c(&inner_expr, &float_vars, &float_arrays)?;
        c_out.push_str(&format!(
            "  double __axon_pv = (double)({expr_c});\n\
             \x20\x20if (!isfinite(__axon_pv) || fabs(__axon_pv) >= 9.0e18) return 1;\n\
             \x20\x20printf(\"%lld\\n\", (long long)((int64_t)__axon_pv));\n"
        ));
    } else {
        let pvars = split_top_level_commas(print_inner);
        if pvars.is_empty() || pvars.len() > 8 {
            return None;
        }
        let mut pexprs: Vec<String> = Vec::new();
        for (pi, pv) in pvars.iter().enumerate() {
            let pv = pv.trim();
            if is_valid_py_ident(pv) && int_vars.contains(pv) && !float_vars.contains(pv) {
                pexprs.push(pv.to_string());
            } else if let Some((arr, idx_c)) = parse_indexed_lhs(pv, &float_vars, &float_arrays) {
                if !int_arrays.contains(&arr) {
                    return None;
                }
                let len_c = array_lens.get(&arr)?;
                let iv = format!("__axon_pi_{pi}");
                let val_v = format!("__axon_pv_{pi}");
                c_out.push_str(&format!(
                    "  int64_t {iv} = ({idx_c});\n\
                     \x20\x20if ({iv} < 0) {iv} += (int64_t){len_c};\n\
                     \x20\x20if ({iv} < 0 || (size_t){iv} >= {len_c}) return 1;\n\
                     \x20\x20int64_t {val_v} = {arr}[{iv}];\n"
                ));
                pexprs.push(val_v);
            } else {
                return None;
            }
        }
        let fmt = vec!["%lld"; pexprs.len()].join(" ");
        let args_c: Vec<String> = pexprs.into_iter().map(|e| format!("(long long)({e})")).collect();
        c_out.push_str(&format!("  printf(\"{fmt}\\n\", {});\n", args_c.join(", ")));
    }

    for arr in &alloc_arrays {
        c_out.push_str(&format!("  free({arr});\n"));
    }
    c_out.push_str("  return 0;\n}\n");
    Some(c_out)
}

pub fn try_extract_python_main_compute(
    dynamic_python_src: &str,
) -> Option<(PolyFunction, usize)> {
    let module_consts = extract_python_module_scalar_constants(dynamic_python_src);
    let defs = extract_python_top_level_defs(dynamic_python_src);
    let (_, main_block) = defs.into_iter().find(|(n, _)| n == "main")?;

    let lines: Vec<&str> = main_block.lines().collect();
    if lines.len() < 3 {
        return None;
    }
    let header = lines[0].trim();
    // Must be zero-arg `def main():` or `def main() -> None:`
    if header != "def main():" && header != "def main() -> None:" {
        return None;
    }

    // Find last non-empty, non-comment statement in main body
    let mut last_idx = lines.len() - 1;
    while last_idx > 0 && (lines[last_idx].trim().is_empty() || lines[last_idx].trim().starts_with('#')) {
        last_idx -= 1;
    }
    if last_idx < 2 {
        return None;
    }
    let last_line = lines[last_idx].trim();
    let print_inner = last_line.strip_prefix("print(")?.strip_suffix(')')?.trim();
    if print_inner.is_empty() || print_inner.contains('=') || print_inner.contains('(') || print_inner.contains('"') || print_inner.contains('\'') {
        return None;
    }
    let vars: Vec<&str> = print_inner.split(',').map(|s| s.trim()).collect();
    if vars.is_empty() || vars.len() > 2 {
        return None;
    }
    for v in &vars {
        if v.is_empty()
            || !(v.as_bytes()[0].is_ascii_alphabetic() || v.as_bytes()[0] == b'_')
            || !v.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return None;
        }
    }

    let compute_body_lines = &lines[1..last_idx];
    let compute_body = compute_body_lines.join("\n");
    // Must actually contain a hot loop and ZERO Tier-3C markers or other prints/returns
    if !(compute_body.contains("for ") || compute_body.contains("while ")) {
        return None;
    }
    if PY_TIER3C_MARKERS.iter().any(|(pat, _)| compute_body.contains(pat)) {
        return None;
    }
    if compute_body.contains("return") {
        return None;
    }

    let indent = compute_body_lines
        .iter()
        .find(|l| !l.trim().is_empty())
        .map(|l| &l[..l.len() - l.trim_start().len()])
        .unwrap_or("    ");

    let mut synth = String::new();
    synth.push_str("def __axon_main_compute() -> int:\n");
    for l in compute_body_lines {
        synth.push_str(l);
        synth.push('\n');
    }
    if vars.len() == 1 {
        synth.push_str(&format!("{indent}return {}\n", vars[0]));
    } else {
        let (v0, v1) = (vars[0], vars[1]);
        synth.push_str(&format!(
            "{indent}if {v0} >= 0 and {v0} < 2147483648 and {v1} >= 0 and {v1} < 2147483648:\n"
        ));
        synth.push_str(&format!("{indent}    return ({v0} << 32) | {v1}\n"));
        synth.push_str(&format!("{indent}return -1\n"));
    }

    let with_consts = inject_referenced_module_constants(&synth, &module_consts);
    let parsed = parse_python("__axon_main_compute", &with_consts).ok()?;
    let func = parsed.functions.into_iter().next()?;
    if func.ret_type != PolyType::I64 || !func.params.is_empty() {
        return None;
    }
    Some((func, vars.len()))
}

/// Analyze a real dynamic Python source file, outline all Tier 0–2 hot functions into a
/// native `PolyModule` (with optional speculative Tier-3A deopt guards), delegate Tier-3C
/// functions cleanly to CPython, and synthesize a runnable `ctypes` fallback host wrapper.
pub fn outline_python_hot_regions(
    module_name: &str,
    dynamic_python_src: &str,
    emit_deopt_guards: bool,
) -> OutlinePlan {
    let mut module = PolyModule::new(module_name);
    let mut reports = Vec::new();
    let mut outlined_specs: Vec<(String, PolyFunction, bool)> = Vec::new();
    let module_consts = extract_python_module_scalar_constants(dynamic_python_src);

    for (name, block) in extract_python_top_level_defs(dynamic_python_src) {
        if let Some((_, reason)) = PY_TIER3C_MARKERS.iter().find(|(pat, _)| block.contains(pat)) {
            reports.push(OutlinedFnReport {
                name,
                disposition: OutlineDisposition::DelegatedTier3C {
                    reason: (*reason).to_string(),
                },
            });
            continue;
        }

        let block_with_consts = inject_referenced_module_constants(&block, &module_consts);
        let candidate_block = try_infer_untyped_python_hot_fn(&name, &block_with_consts)
            .unwrap_or_else(|| block_with_consts.clone());

        match parse_python(&name, &candidate_block) {
            Ok(parsed) if !parsed.functions.is_empty() => {
                let f = parsed.functions[0].clone();
                let mut tier = parsed.classify_tier();
                let mut guarded = false;

                if emit_deopt_guards
                    && matches!(f.ret_type, PolyType::I64 | PolyType::F64)
                    && !f.params.is_empty()
                {
                    // Auto-inject speculative bounds guard on integer iteration/size parameters
                    // (e.g. bail cleanly to Python bigint fallback if |n| > 10_000_000).
                    let mut guards = Vec::new();
                    for (idx, p) in f.params.iter().enumerate() {
                        if p.ty == PolyType::I64 {
                            guards.push((
                                Expr::bin(
                                    crate::ir::BinOp::And,
                                    Expr::bin(
                                        crate::ir::BinOp::Ge,
                                        Expr::var(&p.name),
                                        Expr::int(-10_000_000),
                                    ),
                                    Expr::bin(
                                        crate::ir::BinOp::Le,
                                        Expr::var(&p.name),
                                        Expr::int(10_000_000),
                                    ),
                                ),
                                (idx as i32) + 1,
                            ));
                        }
                    }
                    if !guards.is_empty() {
                        if let Some(gf) = wrap_function_with_deopt_guards(&f, guards) {
                            tier = CapabilityTier::Tier3AHybridOutlining;
                            guarded = true;
                            outlined_specs.push((name.clone(), gf.clone(), true));
                            module.functions.push(gf);
                        }
                    }
                }
                if !guarded {
                    outlined_specs.push((name.clone(), f.clone(), false));
                    module.functions.push(f);
                }
                reports.push(OutlinedFnReport {
                    name,
                    disposition: OutlineDisposition::OutlinedNative {
                        tier,
                        deopt_guarded: guarded,
                    },
                });
            }
            Ok(_) => {
                reports.push(OutlinedFnReport {
                    name,
                    disposition: OutlineDisposition::DelegatedTier3C {
                        reason: "extern_or_empty_stub".into(),
                    },
                });
            }
            Err(err) => {
                reports.push(OutlinedFnReport {
                    name,
                    disposition: OutlineDisposition::DelegatedTier3C {
                        reason: format!("dynamic_python_syntax_or_type: {err}"),
                    },
                });
            }
        }
    }

    let host_wrapper_source = generate_python_ctypes_fallback_wrapper(
        dynamic_python_src,
        &outlined_specs,
    );

    OutlinePlan {
        module,
        functions: reports,
        host_wrapper_source,
    }
}

fn poly_type_to_ctypes(ty: PolyType) -> Option<&'static str> {
    match ty {
        PolyType::I64 => Some("ctypes.c_int64"),
        PolyType::I32 => Some("ctypes.c_int32"),
        PolyType::U32 => Some("ctypes.c_uint32"),
        PolyType::F64 => Some("ctypes.c_double"),
        PolyType::F32 => Some("ctypes.c_float"),
        PolyType::Bool => Some("ctypes.c_bool"),
        PolyType::DeoptI64 => Some("_AxonDeoptI64"),
        PolyType::DeoptF64 => Some("_AxonDeoptF64"),
        _ => None,
    }
}

fn generate_python_ctypes_fallback_wrapper(
    original_python: &str,
    outlined: &[(String, PolyFunction, bool)],
) -> String {
    let mut out = String::new();
    out.push_str("# Auto-generated by Axon Tier-3A Hybrid Hot-Region Outliner\n");
    out.push_str("import ctypes\n\n");
    out.push_str("class _AxonDeoptI64(ctypes.Structure):\n");
    out.push_str("    _fields_ = [('deopt_reason', ctypes.c_int64), ('value', ctypes.c_int64)]\n\n");
    out.push_str("class _AxonDeoptF64(ctypes.Structure):\n");
    out.push_str("    _fields_ = [('deopt_reason', ctypes.c_int64), ('value', ctypes.c_double)]\n\n");
    out.push_str("# --- Original dynamic Python module (Tier-3C + exact fallback oracle) ---\n");
    out.push_str(original_python);
    out.push_str("\n\n# --- Tier-3A Native Dispatch + Speculative Deopt Fallback Bindings ---\n");
    out.push_str("def bind_axon_native(so_path: str):\n");
    out.push_str("    lib = ctypes.CDLL(so_path)\n");
    out.push_str("    stats = {'native_hits': 0, 'deopt_fallbacks': 0}\n");

    for (orig_name, func, is_guarded) in outlined {
        let Some(ret_ct) = poly_type_to_ctypes(func.ret_type) else {
            continue;
        };
        let mut arg_cts = Vec::new();
        let mut all_ok = true;
        for p in &func.params {
            if let Some(ct) = poly_type_to_ctypes(p.ty) {
                arg_cts.push(ct);
            } else {
                all_ok = false;
                break;
            }
        }
        if !all_ok {
            continue;
        }
        let sym = &func.name;
        out.push_str(&format!("    _orig_{orig_name} = globals()['{orig_name}']\n"));
        out.push_str(&format!("    _c_{orig_name} = lib.{sym}\n"));
        out.push_str(&format!(
            "    _c_{orig_name}.argtypes = [{}]\n",
            arg_cts.join(", ")
        ));
        out.push_str(&format!("    _c_{orig_name}.restype = {ret_ct}\n"));
        out.push_str(&format!("    def _wrapped_{orig_name}(*args):\n"));
        out.push_str("        try:\n");
        if *is_guarded {
            out.push_str(&format!("            res = _c_{orig_name}(*args)\n"));
            out.push_str("            if res.deopt_reason != 0:\n");
            out.push_str("                stats['deopt_fallbacks'] += 1\n");
            out.push_str(&format!("                return _orig_{orig_name}(*args)\n"));
            out.push_str("            stats['native_hits'] += 1\n");
            out.push_str("            return res.value\n");
        } else {
            out.push_str(&format!("            val = _c_{orig_name}(*args)\n"));
            out.push_str("            stats['native_hits'] += 1\n");
            out.push_str("            return val\n");
        }
        out.push_str("        except (ctypes.ArgumentError, TypeError, OverflowError):\n");
        out.push_str("            stats['deopt_fallbacks'] += 1\n");
        out.push_str(&format!("            return _orig_{orig_name}(*args)\n"));
        out.push_str(&format!(
            "    globals()['{orig_name}'] = _wrapped_{orig_name}\n"
        ));
    }
    out.push_str("    return stats\n");
    out
}

/// Extract top-level TypeScript function blocks `(name, raw_source)` using brace depth tracking.
fn extract_ts_top_level_functions(source: &str) -> Vec<(String, String)> {
    let bytes = source.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut brace_depth = 0usize;

    while i < bytes.len() {
        if brace_depth == 0 {
            let rest = &source[i..];
            let starts_fn = rest.starts_with("export function ")
                || rest.starts_with("function ")
                || rest.starts_with("export async function ")
                || rest.starts_with("async function ");
            if starts_fn {
                let start = i;
                // Extract function name after "function "
                let fn_kw_idx = rest.find("function ").unwrap() + "function ".len();
                let after_kw = &rest[fn_kw_idx..];
                let fn_name = after_kw
                    .split('(')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_string();

                // Scan until matching closing brace
                let mut seen_open = false;
                while i < bytes.len() {
                    if bytes[i] == b'{' {
                        brace_depth += 1;
                        seen_open = true;
                    } else if bytes[i] == b'}' {
                        brace_depth = brace_depth.saturating_sub(1);
                        if seen_open && brace_depth == 0 {
                            i += 1;
                            break;
                        }
                    }
                    i += 1;
                }
                if !fn_name.is_empty() && seen_open {
                    out.push((fn_name, source[start..i].to_string()));
                }
                continue;
            }
        }
        if bytes[i] == b'{' {
            brace_depth += 1;
        } else if bytes[i] == b'}' {
            brace_depth = brace_depth.saturating_sub(1);
        }
        i += 1;
    }
    out
}

/// Analyze a real dynamic TypeScript/JS source file, outline compilable Tier 0–2 hot functions
/// into a native `PolyModule`, and delegate Tier-3C async/I/O/dynamic functions to Node/V8.
pub fn outline_ts_hot_regions(
    module_name: &str,
    dynamic_ts_src: &str,
) -> OutlinePlan {
    let mut module = PolyModule::new(module_name);
    let mut reports = Vec::new();

    for (name, block) in extract_ts_top_level_functions(dynamic_ts_src) {
        if let Some((_, reason)) = TS_TIER3C_MARKERS.iter().find(|(pat, _)| block.contains(pat)) {
            reports.push(OutlinedFnReport {
                name,
                disposition: OutlineDisposition::DelegatedTier3C {
                    reason: (*reason).to_string(),
                },
            });
            continue;
        }

        match parse_typescript(&name, &block) {
            Ok(parsed) if !parsed.functions.is_empty() => {
                let tier = parsed.classify_tier();
                for f in parsed.functions {
                    module.functions.push(f);
                }
                reports.push(OutlinedFnReport {
                    name,
                    disposition: OutlineDisposition::OutlinedNative {
                        tier,
                        deopt_guarded: false,
                    },
                });
            }
            Ok(_) => {
                reports.push(OutlinedFnReport {
                    name,
                    disposition: OutlineDisposition::DelegatedTier3C {
                        reason: "declare_only_or_empty".into(),
                    },
                });
            }
            Err(err) => {
                reports.push(OutlinedFnReport {
                    name,
                    disposition: OutlineDisposition::DelegatedTier3C {
                        reason: format!("dynamic_ts_syntax_or_type: {err}"),
                    },
                });
            }
        }
    }

    let manifest_json = serde_json::to_string_pretty(&reports).unwrap_or_else(|_| "[]".into());
    OutlinePlan {
        module,
        functions: reports,
        host_wrapper_source: manifest_json,
    }
}

/// Rewrite every `arr[idx]` read inside a C expression into a bounds-checked accessor
/// `{fn_name}(arr, len_var, (int64_t)(idx), &__axon_err)` (handles nested brackets).
fn rewrite_checked_ts_arr_reads(expr: &str, arr_name: &str, len_var: &str, fn_name: &str) -> Option<String> {
    let needle = format!("{arr_name}[");
    let mut out = String::with_capacity(expr.len() + 32);
    let mut rest = expr;
    while let Some(pos) = rest.find(&needle) {
        let before_ok = if pos == 0 {
            out.bytes().last().map_or(true, |ch| !(ch.is_ascii_alphanumeric() || ch == b'_'))
        } else {
            let ch = rest.as_bytes()[pos - 1];
            !(ch.is_ascii_alphanumeric() || ch == b'_')
        };
        out.push_str(&rest[..pos]);
        if !before_ok {
            out.push_str(&needle);
            rest = &rest[pos + needle.len()..];
            continue;
        }
        let after = &rest[pos + needle.len()..];
        let mut depth = 1i32;
        let mut close_pos: Option<usize> = None;
        for (i, ch) in after.char_indices() {
            if ch == '[' {
                depth += 1;
            } else if ch == ']' {
                depth -= 1;
                if depth == 0 {
                    close_pos = Some(i);
                    break;
                }
            }
        }
        let cp = close_pos?;
        let idx_inner = rewrite_checked_ts_arr_reads(&after[..cp], arr_name, len_var, fn_name)?;
        out.push_str(&format!("{fn_name}({arr_name}, {len_var}, (int64_t)({idx_inner}), &__axon_err)"));
        rest = &after[cp + 1..];
    }
    out.push_str(rest);
    Some(out)
}

fn is_exact_ts_even_halving(s: &str, expected_var: Option<&str>) -> bool {
    if s.matches('/').count() != 1 {
        return false;
    }
    let Some((cond_part, rest)) = s.split_once('?') else { return false; };
    let Some((t_branch, _f_branch)) = rest.split_once(':') else { return false; };
    let cond = cond_part.trim();
    let v = cond
        .strip_suffix("% 2 == 0")
        .or_else(|| cond.strip_suffix("% 2 === 0"))
        .map(|x| x.trim());
    let Some(v) = v else { return false; };
    if !is_valid_py_ident(v) {
        return false;
    }
    if let Some(ev) = expected_var {
        if v != ev {
            return false;
        }
    }
    t_branch.trim() == format!("{v} / 2")
}

/// Return true iff `s` is wrapped in a single balanced outer `(...)` pair (so `s` is an atomic
/// parenthesized group, NOT `(a) + (b)`).
fn is_single_balanced_parens(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() < 2 || b[0] != b'(' || b[b.len() - 1] != b')' {
        return false;
    }
    let mut depth = 0i32;
    for (i, &ch) in b.iter().enumerate() {
        if ch == b'(' {
            depth += 1;
        } else if ch == b')' {
            depth -= 1;
            if depth == 0 && i + 1 < b.len() {
                return false;
            }
        }
    }
    depth == 0
}

/// Return true iff every identifier inside `expr` is in `known_int_vars` (so `expr` is provably
/// integer-valued, never referencing a `double` variable).
fn expr_idents_all_in(expr: &str, known_int_vars: &BTreeSet<String>) -> bool {
    let b = expr.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let start = i;
            i += 1;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            if !known_int_vars.contains(&expr[start..i]) {
                return false;
            }
        } else {
            i += 1;
        }
    }
    true
}

/// Rewrite exact integer `Math.floor(<atomic_int_expr> / 2)` into two's-complement arithmetic shift
/// `(((int64_t)(<atomic_int_expr>)) >> 1)`, which is mathematically identical to `floor(x / 2.0)`
/// for all integers while avoiding FP64 conversion/rounding on every call.
/// Strictly requires `<atomic_int_expr>` to be a single identifier/integer literal or wrapped in
/// one balanced `(...)` pair AND every identifier inside it to be in `known_int_vars` (preventing
/// both operator-precedence bugs like `a + b / 2` and float-truncation bugs on `double` vars).
fn rewrite_ts_floor_div2(expr: &str, known_int_vars: &BTreeSet<String>) -> String {
    let needle = "Math.floor(";
    let mut out = String::with_capacity(expr.len());
    let mut rest = expr;
    while let Some(pos) = rest.find(needle) {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + needle.len()..];
        let mut depth = 1i32;
        let mut close_pos = None;
        for (i, ch) in after.char_indices() {
            if ch == '(' {
                depth += 1;
            } else if ch == ')' {
                depth -= 1;
                if depth == 0 {
                    close_pos = Some(i);
                    break;
                }
            }
        }
        if let Some(cp) = close_pos {
            let inner = after[..cp].trim();
            if let Some(num_raw) = inner.strip_suffix("/ 2").or_else(|| inner.strip_suffix("/2")) {
                let num = num_raw.trim();
                let is_atomic = is_valid_py_ident(num)
                    || (!num.is_empty() && num.bytes().all(|c| c.is_ascii_digit()))
                    || is_single_balanced_parens(num);
                if is_atomic
                    && !num.contains('.')
                    && !num.contains('/')
                    && !num.contains("Math.")
                    && !num.contains('[')
                    && expr_idents_all_in(num, known_int_vars)
                {
                    out.push_str(&format!("(((int64_t)({num})) >> 1)"));
                    rest = &after[cp + 1..];
                    continue;
                }
            }
        }
        out.push_str(needle);
        rest = after;
    }
    out.push_str(rest);
    out
}

/// Strip numeric underscores (`50_000_000` -> `50000000`) and normalize JS/TS numeric expressions to C
/// with fail-closed rejection of 32-bit bitwise ops and bounds-checked typed array reads.
fn ts_clean_num_expr_with_ints(
    expr: &str,
    arr_lens: &BTreeMap<String, String>,
    float_arrays: &BTreeSet<String>,
    int_arrays: &BTreeSet<String>,
    byte_arrays: &BTreeSet<String>,
    known_int_vars: Option<&BTreeSet<String>>,
) -> Option<String> {
    for bad in ["\"", "'", "`", "=>", "new ", "typeof", "instanceof", "delete ", "void ", "null", "undefined", "NaN", "Infinity", "eval(", "Function(", "^", "~", "<<", ">>", "/*"] {
        if expr.contains(bad) {
            return None;
        }
    }
    // Reject single bitwise `&` or `|` (allowing logical `&&`/`||`, and exact 32-bit pow2-mask `& <pow2-1>` like `blk & 15`)
    let eb = expr.as_bytes();
    for i in 0..eb.len() {
        if eb[i] == b'&' || eb[i] == b'|' {
            let prev_same = i > 0 && eb[i - 1] == eb[i];
            let next_same = i + 1 < eb.len() && eb[i + 1] == eb[i];
            if !(prev_same ^ next_same) {
                if eb[i] == b'&' && !prev_same && !next_same {
                    // Allow `& <k>` ONLY when RHS is a positive power-of-two mask (k & (k + 1)) == 0 <= 0x7FFF_FFFF
                    let after = expr[i + 1..].trim_start();
                    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
                    let rest_after = &after[digits.len()..];
                    let boundary_ok = rest_after.is_empty()
                        || !rest_after.as_bytes()[0].is_ascii_alphanumeric()
                            && rest_after.as_bytes()[0] != b'_'
                            && rest_after.as_bytes()[0] != b'.';
                    let mask_ok = !digits.is_empty()
                        && boundary_ok
                        && digits
                            .parse::<u64>()
                            .ok()
                            .map_or(false, |k| k > 0 && k <= 0x7FFF_FFFF && (k & (k + 1)) == 0);
                    if mask_ok {
                        continue;
                    }
                }
                return None;
            }
        }
    }
    let mut s = expr.trim().to_string();
    // Strip numeric underscores between digits
    let chars: Vec<char> = s.chars().collect();
    let mut clean = String::with_capacity(s.len());
    for i in 0..chars.len() {
        if chars[i] == '_'
            && i > 0
            && i + 1 < chars.len()
            && chars[i - 1].is_ascii_digit()
            && chars[i + 1].is_ascii_digit()
        {
            continue;
        }
        clean.push(chars[i]);
    }
    s = if let Some(iv) = known_int_vars {
        rewrite_ts_floor_div2(&clean, iv)
    } else {
        clean
    };
    s = s
        .replace("===", "==")
        .replace("!==", "!=")
        .replace("Math.sqrt(", "sqrt(")
        .replace("Math.floor(", "(int64_t)floor(")
        .replace("Math.trunc(", "(int64_t)trunc(");
    // Replace `<arr>.length` with `__axon_len_<arr>`
    for (arr, len_var) in arr_lens {
        let needle = format!("{arr}.length");
        if s.contains(&needle) {
            let (rep, _) = replace_call_token_boundary(&s, &needle, len_var);
            s = rep;
        }
    }
    // Exact integer Collatz halving (`v % 2 == 0 ? v / 2 : ...`) stays pure int64_t only for matching ident & single `/`
    let is_even_halving = is_exact_ts_even_halving(&s, None);
    let mut out = String::with_capacity(s.len() + 16);
    if is_even_halving {
        out.push_str(&s);
    } else {
        // In JS, `/` is always IEEE-754 double division
        let b = s.as_bytes();
        for &ch in b {
            if ch == b'/' {
                out.push_str("/ (double)");
            } else {
                out.push(ch as char);
            }
        }
    }
    // Rewrite ALL array reads through bounds-checked accessors (setting `__axon_err = 1` on OOB)
    let has_mod = out.contains('%');
    for (arr, len_var) in arr_lens {
        let fn_name = if float_arrays.contains(arr) {
            if has_mod { "__axon_ts_rd_f64_as_i64" } else { "__axon_ts_rd_f64" }
        } else if int_arrays.contains(arr) {
            "__axon_ts_rd_i64"
        } else if byte_arrays.contains(arr) {
            "__axon_ts_rd_u8"
        } else {
            return None;
        };
        out = rewrite_checked_ts_arr_reads(&out, arr, len_var, fn_name)?;
    }
    Some(out)
}

fn ts_clean_num_expr_with_ints_and_fvars(
    expr: &str,
    arr_lens: &BTreeMap<String, String>,
    float_arrays: &BTreeSet<String>,
    int_arrays: &BTreeSet<String>,
    int32_arrays: &BTreeSet<String>,
    byte_arrays: &BTreeSet<String>,
    known_int_vars: Option<&BTreeSet<String>>,
    float_vars: Option<&BTreeSet<String>>,
) -> Option<String> {
    let mut out = ts_clean_num_expr_with_ints(
        expr,
        arr_lens,
        float_arrays,
        int_arrays,
        byte_arrays,
        known_int_vars,
    );
    if out.is_none() {
        // Retry with int32_arrays merged into int_arrays temporarily, then rewrite __axon_ts_rd_i64 -> __axon_ts_rd_i32 for int32_arrays
        if !int32_arrays.is_empty() {
            let mut merged_ints = int_arrays.clone();
            for a in int32_arrays {
                merged_ints.insert(a.clone());
            }
            let mut raw = ts_clean_num_expr_with_ints(
                expr,
                arr_lens,
                float_arrays,
                &merged_ints,
                byte_arrays,
                known_int_vars,
            )?;
            for a in int32_arrays {
                raw = raw.replace(
                    &format!("__axon_ts_rd_i64({a},"),
                    &format!("__axon_ts_rd_i32({a},"),
                );
            }
            out = Some(raw);
        }
    }
    let mut s = out?;
    // When `%` is present, coerce any `double` scalar variable via checked `__axon_ts_f64_to_i64`
    if s.contains('%') {
        if let Some(fvs) = float_vars {
            for fv in fvs {
                if py_line_has_ident(&s, fv) {
                    let repl = format!("__axon_ts_f64_to_i64({fv}, &__axon_err)");
                    let (next_s, _) = replace_call_token_boundary(&s, fv, &repl);
                    s = next_s;
                }
            }
        }
    }
    Some(s)
}

/// Expand single-line `if (cond) { s1; s2; }`, multi-statement `;` lines, and multi-var
/// `let a = 0, b = 0;` declarations in TS `main()` into normalized one-statement-per-line form.
fn expand_ts_main_lines(lines: &[String]) -> Vec<String> {
    let split_top_level_semi = |s: &str| -> Vec<String> {
        let mut parts = Vec::new();
        let mut depth = 0i32;
        let mut start = 0usize;
        let mut in_quote: u8 = 0;
        let b = s.as_bytes();
        let mut i = 0usize;
        while i < b.len() {
            let ch = b[i];
            if in_quote != 0 {
                if ch == b'\\' && i + 1 < b.len() {
                    i += 2;
                    continue;
                }
                if ch == in_quote {
                    in_quote = 0;
                }
                i += 1;
                continue;
            }
            match ch {
                b'"' | b'\'' | b'`' => in_quote = ch,
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => depth -= 1,
                b';' if depth == 0 => {
                    let seg = s[start..i].trim();
                    if !seg.is_empty() {
                        parts.push(format!("{seg};"));
                    }
                    start = i + 1;
                }
                _ => {}
            }
            i += 1;
        }
        let tail = s[start..].trim();
        if !tail.is_empty() {
            parts.push(tail.to_string());
        }
        parts
    };
    let expand_postfix_inc = |stmt: &str, out: &mut Vec<String>| {
        let body = stmt.strip_suffix(';').unwrap_or(stmt).trim();
        // `arr[idx++] = rhs` -> `arr[idx] = rhs;` + `idx++;` (only if rhs does not reference idx)
        if let Some(eq) = find_top_level_assign(body) {
            let lhs = body[..eq].trim();
            let rhs = body[eq + 1..].trim();
            if let Some(lb) = lhs.find('[') {
                if let Some(inner) = lhs[lb + 1..].strip_suffix(']') {
                    if let Some(iv) = inner.trim().strip_suffix("++") {
                        let iv = iv.trim();
                        let arr = lhs[..lb].trim();
                        if is_valid_py_ident(arr) && is_valid_py_ident(iv) && !py_line_has_ident(rhs, iv) {
                            out.push(format!("{arr}[{iv}] = {rhs};"));
                            out.push(format!("{iv}++;"));
                            return;
                        }
                    }
                }
            }
            // `const/let v = arr[idx++]` -> `const/let v = arr[idx];` + `idx++;`
            // `const/let v = hsz++` -> `const/let v = hsz;` + `hsz++;`
            for kw in ["const ", "let "] {
                if let Some(lhs_decl) = lhs.strip_prefix(kw) {
                    let vname = lhs_decl.split(':').next().unwrap_or("").trim();
                    if is_valid_py_ident(vname) {
                        if let Some(iv) = rhs.strip_suffix("++") {
                            let iv = iv.trim();
                            if is_valid_py_ident(iv) && iv != vname {
                                out.push(format!("{kw}{lhs_decl} = {iv};"));
                                out.push(format!("{iv}++;"));
                                return;
                            }
                        }
                        if let Some(lb) = rhs.find('[') {
                            if let Some(inner) = rhs[lb + 1..].strip_suffix(']') {
                                if let Some(iv) = inner.trim().strip_suffix("++") {
                                    let iv = iv.trim();
                                    let arr = rhs[..lb].trim();
                                    if is_valid_py_ident(arr) && is_valid_py_ident(iv) && iv != vname {
                                        out.push(format!("{kw}{lhs_decl} = {arr}[{iv}];"));
                                        out.push(format!("{iv}++;"));
                                        return;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        out.push(stmt.to_string());
    };
    let expand_multi_decl = |stmt: &str, out: &mut Vec<String>| {
        let body = stmt.strip_suffix(';').unwrap_or(stmt).trim();
        for kw in ["let ", "const "] {
            if let Some(rest) = body.strip_prefix(kw) {
                let items = split_top_level_commas(rest);
                if items.len() > 1 && items.iter().all(|it| find_top_level_assign(it).is_some()) {
                    for it in items {
                        expand_postfix_inc(&format!("{kw}{};", it.trim()), out);
                    }
                    return;
                }
            }
        }
        expand_postfix_inc(stmt, out);
    };
    let find_matching_rparen = |s: &str, start_after_lparen: usize| -> Option<usize> {
        let mut depth = 1i32;
        for (off, ch) in s[start_after_lparen..].char_indices() {
            if ch == '(' {
                depth += 1;
            } else if ch == ')' {
                depth -= 1;
                if depth == 0 {
                    return Some(start_after_lparen + off);
                }
            }
        }
        None
    };
    let mut out = Vec::with_capacity(lines.len() + 16);
    for line in lines {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if t.contains('`') || t.starts_with("for (") || t.starts_with("console.log(") || t.contains("new TextEncoder().encode(") {
            out.push(t.to_string());
            continue;
        }
        // Single-line `if (<cond>) { s1; s2; }` or `if (<cond>) <stmt>;`
        if t.starts_with("if (") && !t.ends_with(") {") {
            if let Some(rp) = find_matching_rparen(t, 4) {
                let head = &t[..rp];
                let after = t[rp + 1..].trim();
                if after.starts_with('{') && after.ends_with('}') {
                    let inner = after[1..after.len() - 1].trim();
                    if !inner.contains('{') && !inner.contains('}') {
                        out.push(format!("{head}) {{"));
                        for seg in split_top_level_semi(inner) {
                            expand_multi_decl(&seg, &mut out);
                        }
                        out.push("}".to_string());
                        continue;
                    }
                } else if !after.is_empty() && !after.contains('{') && !after.contains('}') {
                    out.push(format!("{head}) {{"));
                    for seg in split_top_level_semi(after) {
                        expand_multi_decl(&seg, &mut out);
                    }
                    out.push("}".to_string());
                    continue;
                }
            }
        }
        // Single-line `while (<cond>) { s1; s2; }` or `while (<cond>) <stmt>;`
        if t.starts_with("while (") && !t.ends_with(") {") {
            if let Some(rp) = find_matching_rparen(t, 7) {
                let head = &t[..rp];
                let after = t[rp + 1..].trim();
                if after.starts_with('{') && after.ends_with('}') {
                    let inner = after[1..after.len() - 1].trim();
                    if !inner.contains('{') && !inner.contains('}') {
                        out.push(format!("{head}) {{"));
                        for seg in split_top_level_semi(inner) {
                            expand_multi_decl(&seg, &mut out);
                        }
                        out.push("}".to_string());
                        continue;
                    }
                } else if !after.is_empty() && !after.contains('{') && !after.contains('}') {
                    out.push(format!("{head}) {{"));
                    for seg in split_top_level_semi(after) {
                        expand_multi_decl(&seg, &mut out);
                    }
                    out.push("}".to_string());
                    continue;
                }
            }
        }
        // Multi-statement `;`-separated line (excluding lines with `{` or `}`)
        if !t.contains('{') && !t.contains('}') {
            let segs = split_top_level_semi(t);
            if segs.len() > 1 {
                for seg in segs {
                    expand_multi_decl(&seg, &mut out);
                }
                continue;
            }
        }
        expand_multi_decl(t, &mut out);
    }
    out
}

/// Lower a pure single-return boolean predicate helper `function f(c: number): boolean { return <expr>; }`
/// into a C `static inline int f(int64_t c)`.
fn lower_ts_bool_helper(block: &str) -> Option<(String, String, String)> {
    let open = block.find('{')?;
    let close = block.rfind('}')?;
    let header = block[..open].trim();
    let rest = header.strip_prefix("function ")?;
    let (fn_name, after_name) = rest.split_once('(')?;
    let fn_name = fn_name.trim();
    if !is_valid_py_ident(fn_name) || is_forbidden_c_ident(fn_name) || fn_name == "main" {
        return None;
    }
    let (params_str, ret_part) = after_name.rsplit_once(')')?;
    if ret_part.trim() != ": boolean" {
        return None;
    }
    let raw_params: Vec<String> = split_top_level_commas(params_str)
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if raw_params.len() != 1 {
        return None;
    }
    let (pn, pt) = raw_params[0].split_once(':')?;
    let pn = pn.trim();
    if !is_valid_py_ident(pn) || is_forbidden_c_ident(pn) || pt.trim() != "number" {
        return None;
    }
    let body = block[open + 1..close].trim();
    let ret_e = body.strip_prefix("return ")?.strip_suffix(';').unwrap_or(body.strip_prefix("return ")?).trim();
    if ret_e.contains(';') || ret_e.contains('{') || ret_e.contains('}') {
        return None;
    }
    let empty_map: BTreeMap<String, String> = BTreeMap::new();
    let empty_set: BTreeSet<String> = BTreeSet::new();
    let cc = ts_clean_num_expr(ret_e, &empty_map, &empty_set, &empty_set, &empty_set)?;
    let sig = format!("static inline int {fn_name}(int64_t {pn})");
    let proto = format!("{sig};\n");
    let def = format!("{sig} {{\n  return ({cc}) ? 1 : 0;\n}}\n\n");
    Some((fn_name.to_string(), proto, def))
}

/// Lower a pure single-return integer scalar helper `function f(x: number): number { return <expr>; }`
/// into a C `static inline int64_t f(int64_t x)`.
fn lower_ts_num_helper(block: &str) -> Option<(String, String, String)> {
    let open = block.find('{')?;
    let close = block.rfind('}')?;
    let header = block[..open].trim();
    let rest = header.strip_prefix("function ")?;
    let (fn_name, after_name) = rest.split_once('(')?;
    let fn_name = fn_name.trim();
    if !is_valid_py_ident(fn_name) || is_forbidden_c_ident(fn_name) || fn_name == "main" {
        return None;
    }
    let (params_str, ret_part) = after_name.rsplit_once(')')?;
    if ret_part.trim() != ": number" {
        return None;
    }
    let raw_params: Vec<String> = split_top_level_commas(params_str)
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if raw_params.len() != 1 {
        return None;
    }
    let (pn, pt) = raw_params[0].split_once(':')?;
    let pn = pn.trim();
    if !is_valid_py_ident(pn) || is_forbidden_c_ident(pn) || pt.trim() != "number" {
        return None;
    }
    let body = block[open + 1..close].trim();
    let ret_e = body.strip_prefix("return ")?.strip_suffix(';').unwrap_or(body.strip_prefix("return ")?).trim();
    if ret_e.contains(';') || ret_e.contains('{') || ret_e.contains('}') || ret_e.contains('/') {
        return None;
    }
    let empty_map: BTreeMap<String, String> = BTreeMap::new();
    let empty_set: BTreeSet<String> = BTreeSet::new();
    if expr_looks_float(ret_e, &empty_set, &empty_set) {
        return None;
    }
    let cc = ts_clean_num_expr(ret_e, &empty_map, &empty_set, &empty_set, &empty_set)?;
    let sig = format!("static inline int64_t {fn_name}(int64_t {pn})");
    let proto = format!("{sig};\n");
    let def = format!("{sig} {{\n  return (int64_t)({cc});\n}}\n\n");
    Some((fn_name.to_string(), proto, def))
}

/// Lower a pure recursive `Int32Array`-reading TS helper `function f(a: Int32Array, ..., idx: number): number`
/// into a depth-guarded, bounds-checked C `static int64_t` helper.
fn lower_ts_i32_ret_helper(block: &str) -> Option<(String, Vec<bool>, String, String)> {
    let open = block.find('{')?;
    let close = block.rfind('}')?;
    let header = block[..open].trim();
    let rest = header.strip_prefix("function ")?;
    let (fn_name, after_name) = rest.split_once('(')?;
    let fn_name = fn_name.trim();
    if !is_valid_py_ident(fn_name) || is_forbidden_c_ident(fn_name) || fn_name == "main" {
        return None;
    }
    let (params_str, ret_part) = after_name.rsplit_once(')')?;
    if ret_part.trim() != ": number" {
        return None;
    }
    let raw_params: Vec<String> = split_top_level_commas(params_str)
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if raw_params.len() < 2 {
        return None;
    }
    let mut param_names: Vec<String> = Vec::new();
    let mut param_is_arr: Vec<bool> = Vec::new();
    let mut arr_lens: BTreeMap<String, String> = BTreeMap::new();
    let mut i32_arrs: BTreeSet<String> = BTreeSet::new();
    for rp in &raw_params {
        let (pn, pt) = rp.split_once(':')?;
        let pn = pn.trim();
        let pt = pt.trim();
        if !is_valid_py_ident(pn) || is_forbidden_c_ident(pn) || param_names.iter().any(|x| x == pn) {
            return None;
        }
        let is_arr = match pt {
            "Int32Array" => true,
            "number" => false,
            _ => return None,
        };
        param_names.push(pn.to_string());
        param_is_arr.push(is_arr);
        if is_arr {
            i32_arrs.insert(pn.to_string());
            arr_lens.insert(pn.to_string(), format!("__axon_len_{pn}"));
        }
    }
    if i32_arrs.is_empty() {
        return None;
    }
    let empty: BTreeSet<String> = BTreeSet::new();
    let clean_expr = |raw: &str| -> Option<String> {
        if raw.contains(&format!("{fn_name}(")) {
            return None;
        }
        let s = ts_clean_num_expr_with_ints_and_fvars(
            raw, &arr_lens, &empty, &empty, &i32_arrs, &empty, None, None,
        )?;
        Some(s.replace("&__axon_err", "__axon_err"))
    };
    let rewrite_self_call = |expr: &str| -> Option<String> {
        let args_s = strip_balanced_call(expr.trim(), &format!("{fn_name}("))?;
        let args = split_top_level_commas(args_s);
        if args.len() != param_names.len() {
            return None;
        }
        let mut c_args: Vec<String> = Vec::new();
        for (a, &is_a) in args.iter().zip(param_is_arr.iter()) {
            let at = a.trim();
            if is_a {
                if !i32_arrs.contains(at) {
                    return None;
                }
                c_args.push(at.to_string());
                c_args.push(format!("__axon_len_{at}"));
            } else {
                if i32_arrs.contains(at) {
                    return None;
                }
                let ac = clean_expr(at)?;
                c_args.push(format!("(int64_t)({ac})"));
            }
        }
        c_args.push("__axon_depth + 1".to_string());
        c_args.push("__axon_err".to_string());
        Some(format!("{fn_name}({})", c_args.join(", ")))
    };

    let mut sig_params: Vec<String> = Vec::new();
    for (pn, &is_a) in param_names.iter().zip(param_is_arr.iter()) {
        if is_a {
            sig_params.push(format!("const int32_t *{pn}"));
            sig_params.push(format!("size_t __axon_len_{pn}"));
        } else {
            sig_params.push(format!("int64_t {pn}"));
        }
    }
    sig_params.push("int __axon_depth".to_string());
    sig_params.push("int *__axon_err".to_string());
    let sig = format!("static int64_t {fn_name}({})", sig_params.join(", "));
    let proto = format!("{sig};\n");
    let mut c_out = format!("{sig} {{\n  if (*__axon_err || __axon_depth > 1000) {{ *__axon_err = 1; return 0; }}\n");
    let mut brace_depth = 0usize;
    let body = &block[open + 1..close];
    for raw in body.lines() {
        let t = raw.trim();
        if t.is_empty() {
            continue;
        }
        if t == "}" {
            if brace_depth == 0 { return None; }
            brace_depth -= 1;
            c_out.push_str("  }\n");
            continue;
        }
        if let Some(rest) = t.strip_prefix("if (") {
            if let Some(cond) = rest.strip_suffix(") {") {
                let cc = clean_expr(cond.trim())?;
                c_out.push_str(&format!("  if ({cc}) {{\n"));
                brace_depth += 1;
                continue;
            }
            if let Some((cond, after)) = rest.split_once(") return ") {
                let ret_e = after.strip_suffix(';').unwrap_or(after).trim();
                let cc = clean_expr(cond.trim())?;
                let rc = if let Some(sc) = rewrite_self_call(ret_e) { sc } else { clean_expr(ret_e)? };
                c_out.push_str(&format!("  if ({cc}) return (int64_t)({rc});\n"));
                continue;
            }
            return None;
        }
        let stmt = t.strip_suffix(';').unwrap_or(t).trim();
        if let Some(ret_e) = stmt.strip_prefix("return ") {
            let ret_t = ret_e.trim();
            let rc = if let Some(sc) = rewrite_self_call(ret_t) { sc } else { clean_expr(ret_t)? };
            c_out.push_str(&format!("  return (int64_t)({rc});\n"));
            continue;
        }
        if let Some(decl) = stmt.strip_prefix("const ").or_else(|| stmt.strip_prefix("let ")) {
            let eq = find_top_level_assign(decl)?;
            let lhs = decl[..eq].split(':').next()?.trim();
            let rhs = decl[eq + 1..].trim();
            if !is_valid_py_ident(lhs) || is_forbidden_c_ident(lhs) || i32_arrs.contains(lhs) {
                return None;
            }
            let rc = if let Some(sc) = rewrite_self_call(rhs) { sc } else { clean_expr(rhs)? };
            c_out.push_str(&format!("  int64_t {lhs} = (int64_t)({rc});\n"));
            continue;
        }
        return None;
    }
    if brace_depth != 0 {
        return None;
    }
    c_out.push_str("  return 0;\n}\n\n");
    Some((fn_name.to_string(), param_is_arr, proto, c_out))
}

fn ts_clean_num_expr(
    expr: &str,
    arr_lens: &BTreeMap<String, String>,
    float_arrays: &BTreeSet<String>,
    int_arrays: &BTreeSet<String>,
    byte_arrays: &BTreeSet<String>,
) -> Option<String> {
    ts_clean_num_expr_with_ints(expr, arr_lens, float_arrays, int_arrays, byte_arrays, None)
}

fn ts_strip_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        let mut cut = line.len();
        let b = line.as_bytes();
        let mut in_tick = false;
        let mut i = 0;
        while i + 1 < b.len() {
            if b[i] == b'`' { in_tick = !in_tick; }
            if !in_tick && b[i] == b'/' && b[i + 1] == b'/' {
                cut = i;
                break;
            }
            i += 1;
        }
        out.push_str(&line[..cut]);
        out.push('\n');
    }
    out
}

/// Soundness predicate for promoting `Float64Array` storage to exact `int64_t *` in standalone
/// TS numeric-compute programs (e.g. `blake3-hash`, `async-pipeline`).
/// Returns `true` only when:
/// - The program uses `Float64Array`, has zero floating-point/division/`Math.`/`fill` operations,
/// - No decimal or scientific float literals appear anywhere,
/// - Every integer literal and hoisted module constant fits in `|v| <= 2_147_483_647`,
/// - At least one `%` modulo appears and every `%` has a known positive divisor `1..=2_147_483_647`.
fn ts_program_f64_arrays_purely_int(
    cleaned: &str,
    file_const_vals: &BTreeMap<String, i64>,
) -> bool {
    if !cleaned.contains("Float64Array") {
        return false;
    }
    for bad in ["Math.", "/", "Number(", "Infinity", "NaN", ".fill("] {
        if cleaned.contains(bad) {
            return false;
        }
    }
    if file_const_vals.values().any(|&v| v.abs() > 2_147_483_647) {
        return false;
    }
    let bytes = cleaned.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut saw_mod = false;
    while i < n {
        let ch = bytes[i];
        // Skip string/template literals except we still reject decimal floats conservatively
        if ch.is_ascii_digit() {
            let prev_is_ident = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            if !prev_is_ident {
                let start = i;
                while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
                if i < n && bytes[i] == b'.' && i + 1 < n && bytes[i + 1].is_ascii_digit() {
                    return false;
                }
                if i < n && (bytes[i] == b'e' || bytes[i] == b'E') {
                    return false;
                }
                // Non-decimal integer prefixes (0x/0X/0b/0B/0o/0O) are rejected conservatively
                if bytes[start] == b'0' && i < n && matches!(bytes[i], b'x' | b'X' | b'b' | b'B' | b'o' | b'O') {
                    return false;
                }
                let lit_str = cleaned[start..i].replace('_', "");
                match lit_str.parse::<i64>() {
                    Ok(v) if v <= 4_294_967_295 => {}
                    _ => return false,
                }
                continue;
            }
        }
        if ch == b'%' {
            saw_mod = true;
            let mut j = i + 1;
            while j < n && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j >= n {
                return false;
            }
            if bytes[j].is_ascii_digit() {
                let s = j;
                while j < n && (bytes[j].is_ascii_digit() || bytes[j] == b'_') {
                    j += 1;
                }
                if j < n && (bytes[j] == b'.' || (bytes[s] == b'0' && matches!(bytes[j], b'x' | b'X' | b'b' | b'B' | b'o' | b'O'))) {
                    return false;
                }
                let div_s = cleaned[s..j].replace('_', "");
                match div_s.parse::<i64>() {
                    Ok(v) if (1..=2_147_483_647).contains(&v) => {}
                    _ => return false,
                }
            } else if bytes[j].is_ascii_alphabetic() || bytes[j] == b'_' {
                let s = j;
                while j < n && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                    j += 1;
                }
                let ident = &cleaned[s..j];
                match file_const_vals.get(ident) {
                    Some(&v) if (1..=2_147_483_647).contains(&v) => {}
                    _ => return false,
                }
            } else {
                return false;
            }
        }
        i += 1;
    }
    saw_mod
}

/// Lower a typed void Float64Array helper `function name(a: Float64Array, p1: number, ...): void { ... }`
/// into a bounds-checked C `static int name(<c_elem> *a, size_t __axon_len_a, int64_t p1, ...)`.
/// When `promote_f64_to_int` is true, `a` is lowered as exact `int64_t * restrict` instead of `double * restrict`,
/// eliminating `__axon_ts_f64_to_i64` round-trips and enabling full inlining.
/// Also emits a companion `static inline void __axon_unchecked_<name>(...)` for straight-line leaf
/// helpers so loop-versioned provably-in-bounds loops can hoist all bounds checks cleanly.
fn lower_ts_f64_array_helper(
    block: &str,
    helper_arities: &BTreeMap<String, usize>,
    unchecked_helpers: &BTreeSet<String>,
    promote_f64_to_int: bool,
) -> Option<(String, String, String, bool)> {
    let open = block.find('{')?;
    let close = block.rfind('}')?;
    let header = block[..open].trim();
    let rest = header.strip_prefix("function ")?;
    let (fn_name, after_name) = rest.split_once('(')?;
    let fn_name = fn_name.trim();
    if !is_valid_py_ident(fn_name) || is_forbidden_c_ident(fn_name) {
        return None;
    }
    let (params_str, ret_part) = after_name.rsplit_once(')')?;
    let ret_part = ret_part.trim();
    if ret_part != "" && ret_part != ": void" {
        return None;
    }
    let raw_params = split_top_level_commas(params_str);
    if raw_params.len() < 2 {
        return None;
    }
    let (arr_p, arr_ty) = raw_params[0].split_once(':')?;
    let arr_name = arr_p.trim();
    if !is_valid_py_ident(arr_name) || arr_ty.trim() != "Float64Array" {
        return None;
    }
    let mut scalar_params: Vec<String> = Vec::new();
    for rp in &raw_params[1..] {
        let (pn, pt) = rp.split_once(':')?;
        let pn = pn.trim();
        if !is_valid_py_ident(pn) || is_forbidden_c_ident(pn) || pt.trim() != "number" {
            return None;
        }
        scalar_params.push(pn.to_string());
    }
    let len_var = format!("__axon_len_{arr_name}");
    let body = &block[open + 1..close];
    let is_recursive = body.contains(&format!("{fn_name}("));
    let kw = if is_recursive { "static int" } else { "static inline int" };
    let c_elem = if promote_f64_to_int { "int64_t" } else { "double" };
    let mut proto = format!("{kw} {fn_name}({c_elem} * restrict {arr_name}, size_t {len_var}");
    for p in &scalar_params {
        proto.push_str(&format!(", int64_t {p}"));
    }
    proto.push(')');
    let mut c_out = format!("{proto} {{\n  int __axon_err = 0;\n");
    let mut float_vars: BTreeSet<String> = BTreeSet::new();
    let mut int_vars: BTreeSet<String> = scalar_params.iter().cloned().collect();
    let mut int_var_alias: BTreeMap<String, String> = BTreeMap::new();
    let mut float_arrays: BTreeSet<String> = BTreeSet::new();
    let mut int_arrays: BTreeSet<String> = BTreeSet::new();
    let empty_arrs: BTreeSet<String> = BTreeSet::new();
    if promote_f64_to_int {
        int_arrays.insert(arr_name.to_string());
    } else {
        float_arrays.insert(arr_name.to_string());
    }
    let mut arr_lens: BTreeMap<String, String> = BTreeMap::new();
    arr_lens.insert(arr_name.to_string(), len_var.clone());
    let mut brace_depth = 0usize;
    let mut counter = 0usize;
    let mut can_emit_unchecked_leaf = !is_recursive;
    let mut unchecked_leaf_body = String::new();

    let body_lines: Vec<&str> = body.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
    let mut li = 0usize;
    while li < body_lines.len() {
        let t = body_lines[li];
        li += 1;
        if t == "}" {
            if brace_depth == 0 { return None; }
            brace_depth -= 1;
            c_out.push_str("  }\n");
            continue;
        }
        if t == "return;" {
            can_emit_unchecked_leaf = false;
            c_out.push_str("  return __axon_err ? 1 : 0;\n");
            continue;
        }
        if let Some(cond_rest) = t.strip_prefix("if (") {
            can_emit_unchecked_leaf = false;
            if let Some((cond, after)) = cond_rest.split_once(") ") {
                if after.trim() == "return;" {
                    let cc = ts_clean_num_expr(cond, &arr_lens, &float_arrays, &int_arrays, &empty_arrs)?;
                    c_out.push_str(&format!("  if ({cc}) return __axon_err ? 1 : 0;\n"));
                    continue;
                }
            }
            if let Some(cond) = cond_rest.strip_suffix(") {") {
                let cc = ts_clean_num_expr(cond, &arr_lens, &float_arrays, &int_arrays, &empty_arrs)?;
                c_out.push_str(&format!("  if ({cc}) {{\n"));
                brace_depth += 1;
                continue;
            }
            return None;
        }
        if let Some(for_inner) = t.strip_prefix("for (").and_then(|s| s.strip_suffix(") {")) {
            can_emit_unchecked_leaf = false;
            let parts: Vec<&str> = for_inner.split(';').map(|x| x.trim()).collect();
            if parts.len() != 3 { return None; }
            let init_r = parts[0].strip_prefix("let ")?;
            let (iv, init_e) = init_r.split_once('=')?;
            let iv = iv.trim();
            if !is_valid_py_ident(iv) || is_forbidden_c_ident(iv) || iv == arr_name || float_vars.contains(iv) { return None; }
            if expr_looks_float(init_e, &float_vars, &float_arrays)
                || expr_looks_float(parts[2], &float_vars, &float_arrays)
            {
                return None;
            }
            let init_c = ts_clean_num_expr(init_e, &arr_lens, &float_arrays, &int_arrays, &empty_arrs)?;
            let cond_c = ts_clean_num_expr(parts[1], &arr_lens, &float_arrays, &int_arrays, &empty_arrs)?;
            let step_c = ts_clean_num_expr(parts[2], &arr_lens, &float_arrays, &int_arrays, &empty_arrs)?;
            int_vars.insert(iv.to_string());

            // Sound loop-versioned bounds-check hoisting: detect simple Lomuto/filter loops
            // `for (let j = lo; j < hi; j++) { if (a[j] <op> pivot) { leaf(a, i, j); i++; } }`
            // where `i` was initialized to `lo` and only executes `i++` at most once per `j` step.
            // Precondition `!__axon_err && lo >= 0 && (size_t)hi <= len && i == lo` proves
            // `0 <= lo <= i <= j < hi <= len` on every iteration (zero OOB possible!).
            let lo_ident = init_e.trim();
            let hi_ident_opt = parts[1]
                .trim()
                .strip_prefix(&format!("{iv} <"))
                .map(|x| x.trim());
            let step_is_inc = parts[2].trim() == format!("{iv}++") || parts[2].trim() == format!("{iv} += 1");
            if step_is_inc
                && is_valid_py_ident(lo_ident)
                && int_vars.contains(lo_ident)
                && hi_ident_opt.map_or(false, |h| is_valid_py_ident(h) && int_vars.contains(h))
                && li + 4 < body_lines.len()
            {
                let hi_ident = hi_ident_opt.unwrap();
                let l_if = body_lines[li];
                let l_call = body_lines[li + 1].strip_suffix(';').unwrap_or(body_lines[li + 1]).trim();
                let l_inc = body_lines[li + 2].strip_suffix(';').unwrap_or(body_lines[li + 2]).trim();
                let l_c1 = body_lines[li + 3];
                let l_c2 = body_lines[li + 4];
                if l_c1 == "}" && l_c2 == "}" {
                    if let (Some(if_cond), Some(inc_var)) = (
                        l_if.strip_prefix("if (").and_then(|s| s.strip_suffix(") {")),
                        l_inc.strip_suffix("++").map(|s| s.trim()),
                    ) {
                        let arr_j_tok = format!("{arr_name}[{iv}]");
                        let single_safe_arr_read = if_cond.matches('[').count() == 1
                            && if_cond.matches(']').count() == 1
                            && if_cond.contains(&arr_j_tok);
                        if int_var_alias.get(inc_var).map(|s| s.as_str()) == Some(lo_ident)
                            && single_safe_arr_read
                        {
                            if let Some((callee, args_rest)) = l_call.split_once('(') {
                                let callee = callee.trim();
                                if unchecked_helpers.contains(callee) && args_rest.ends_with(')') {
                                    let args = split_top_level_commas(&args_rest[..args_rest.len() - 1]);
                                    if args.len() == 3
                                        && args[0].trim() == arr_name
                                        && [iv, inc_var].contains(&args[1].trim())
                                        && [iv, inc_var].contains(&args[2].trim())
                                    {
                                        let a1 = args[1].trim();
                                        let a2 = args[2].trim();
                                        let fast_cond = if_cond.replace("===", "==").replace("!==", "!=");
                                        let slow_cond = ts_clean_num_expr(if_cond, &arr_lens, &float_arrays, &int_arrays, &empty_arrs)?;
                                        c_out.push_str(&format!(
                                            "  if (!__axon_err && {lo_ident} >= 0 && (size_t){hi_ident} <= {len_var} && {inc_var} == {lo_ident}) {{\n\
                                             \x20\x20\x20\x20for (int64_t {iv} = {lo_ident}; {iv} < {hi_ident}; {iv}++) {{\n\
                                             \x20\x20\x20\x20\x20\x20if ({fast_cond}) {{\n\
                                             \x20\x20\x20\x20\x20\x20\x20\x20__axon_unchecked_{callee}({arr_name}, {a1}, {a2});\n\
                                             \x20\x20\x20\x20\x20\x20\x20\x20{inc_var}++;\n\
                                             \x20\x20\x20\x20\x20\x20}}\n\
                                             \x20\x20\x20\x20}}\n\
                                             \x20\x20}} else {{\n\
                                             \x20\x20\x20\x20for (int64_t {iv} = (int64_t)({init_c}); {cond_c}; {step_c}) {{\n\
                                             \x20\x20\x20\x20\x20\x20if ({slow_cond}) {{\n\
                                             \x20\x20\x20\x20\x20\x20\x20\x20if (__axon_err || {callee}({arr_name}, {len_var}, (int64_t)({a1}), (int64_t)({a2}))) return 1;\n\
                                             \x20\x20\x20\x20\x20\x20\x20\x20{inc_var}++;\n\
                                             \x20\x20\x20\x20\x20\x20}}\n\
                                             \x20\x20\x20\x20}}\n\
                                             \x20\x20}}\n"
                                        ));
                                        li += 5;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            c_out.push_str(&format!("  for (int64_t {iv} = (int64_t)({init_c}); {cond_c}; {step_c}) {{\n"));
            brace_depth += 1;
            continue;
        }
        let stmt = t.strip_suffix(';').unwrap_or(t).trim();
        if let Some(inc_v) = stmt.strip_suffix("++") {
            can_emit_unchecked_leaf = false;
            let inc_v = inc_v.trim();
            if is_valid_py_ident(inc_v) && inc_v != arr_name && (int_vars.contains(inc_v) || float_vars.contains(inc_v)) {
                c_out.push_str(&format!("  {inc_v}++;\n"));
                continue;
            }
            return None;
        }
        // Helper call `callee(a, e1, e2)`
        if let Some((callee, args_rest)) = stmt.split_once('(') {
            let callee = callee.trim();
            if is_valid_py_ident(callee) && args_rest.ends_with(')') && helper_arities.contains_key(callee) {
                can_emit_unchecked_leaf = false;
                let expected = helper_arities[callee];
                let args = split_top_level_commas(&args_rest[..args_rest.len() - 1]);
                if args.len() != expected + 1 || args[0].trim() != arr_name {
                    return None;
                }
                let mut call_c = format!("{callee}({arr_name}, {len_var}");
                for a in &args[1..] {
                    let ac = ts_clean_num_expr_with_ints(a, &arr_lens, &float_arrays, &int_arrays, &empty_arrs, Some(&int_vars))?;
                    call_c.push_str(&format!(", (int64_t)({ac})"));
                }
                call_c.push(')');
                c_out.push_str(&format!("  if (__axon_err || {call_c}) return 1;\n"));
                continue;
            }
        }
        // `const`/`let` decl
        if let Some(decl) = stmt.strip_prefix("const ").or_else(|| stmt.strip_prefix("let ")) {
            let (lhs, rhs) = decl.split_once('=')?;
            let lhs = lhs.split(':').next()?.trim();
            if !is_valid_py_ident(lhs) || is_forbidden_c_ident(lhs) || lhs == arr_name { return None; }
            let rhs_c = ts_clean_num_expr(rhs, &arr_lens, &float_arrays, &int_arrays, &empty_arrs)?;
            let is_f = expr_looks_float(rhs, &float_vars, &float_arrays);
            if is_f && int_vars.contains(lhs) { return None; }
            if !is_f && float_vars.contains(lhs) { return None; }
            if is_f {
                float_vars.insert(lhs.to_string());
                c_out.push_str(&format!("  double {lhs} = (double)({rhs_c});\n"));
                if can_emit_unchecked_leaf {
                    let raw_rhs = rhs.trim();
                    let safe_leaf_rhs = is_valid_py_ident(raw_rhs)
                        || raw_rhs
                            .strip_prefix(&format!("{arr_name}["))
                            .and_then(|s| s.strip_suffix(']'))
                            .map_or(false, |idx| scalar_params.iter().any(|p| p == idx.trim()));
                    if safe_leaf_rhs {
                        unchecked_leaf_body.push_str(&format!("  double {lhs} = (double)({raw_rhs});\n"));
                    } else {
                        can_emit_unchecked_leaf = false;
                    }
                }
            } else {
                int_vars.insert(lhs.to_string());
                if is_valid_py_ident(rhs.trim()) && int_vars.contains(rhs.trim()) {
                    int_var_alias.insert(lhs.to_string(), rhs.trim().to_string());
                }
                c_out.push_str(&format!("  int64_t {lhs} = (int64_t)({rhs_c});\n"));
                if can_emit_unchecked_leaf {
                    can_emit_unchecked_leaf = false;
                }
            }
            continue;
        }
        // Indexed write `a[idx] = expr`
        if let Some(eq) = find_top_level_assign(stmt) {
            let lhs = stmt[..eq].trim();
            let rhs = stmt[eq + 1..].trim();
            let rhs_c = ts_clean_num_expr(rhs, &arr_lens, &float_arrays, &int_arrays, &empty_arrs)?;
            if let Some(lb) = lhs.find('[') {
                if lhs.ends_with(']') && lhs[..lb].trim() == arr_name {
                    let idx_raw = lhs[lb + 1..lhs.len() - 1].trim();
                    let idx_c = ts_clean_num_expr(idx_raw, &arr_lens, &float_arrays, &int_arrays, &empty_arrs)?;
                    let iv = format!("__axon_ti_{counter}");
                    counter += 1;
                    c_out.push_str(&format!(
                        "  {{ int64_t {iv} = (int64_t)({idx_c}); if (__axon_err || {iv} < 0 || (size_t){iv} >= {len_var}) return 1; {arr_name}[{iv}] = ({c_elem})({rhs_c}); }}\n"
                    ));
                    if can_emit_unchecked_leaf {
                        let idx_is_bare_param = scalar_params.iter().any(|p| p == idx_raw);
                        let rhs_is_safe = is_valid_py_ident(rhs)
                            || rhs
                                .strip_prefix(&format!("{arr_name}["))
                                .and_then(|s| s.strip_suffix(']'))
                                .map_or(false, |ridx| scalar_params.iter().any(|p| p == ridx.trim()));
                        if idx_is_bare_param && rhs_is_safe {
                            unchecked_leaf_body.push_str(&format!("  {arr_name}[{idx_raw}] = ({c_elem})({rhs});\n"));
                        } else {
                            can_emit_unchecked_leaf = false;
                        }
                    }
                    continue;
                }
            } else if is_valid_py_ident(lhs) && lhs != arr_name {
                can_emit_unchecked_leaf = false;
                if int_vars.contains(lhs) && expr_looks_float(rhs, &float_vars, &float_arrays) {
                    return None;
                }
                c_out.push_str(&format!("  {lhs} = ({rhs_c});\n"));
                continue;
            }
        }
        return None;
    }
    if brace_depth != 0 {
        return None;
    }
    c_out.push_str("  if (__axon_err) return 1;\n  return 0;\n}\n\n");
    let mut proto_out = format!("{proto};\n");
    let emitted_unchecked = can_emit_unchecked_leaf && !unchecked_leaf_body.is_empty();
    if emitted_unchecked {
        let mut u_proto = format!("static inline void __axon_unchecked_{fn_name}({c_elem} * restrict {arr_name}");
        for p in &scalar_params {
            u_proto.push_str(&format!(", int64_t {p}"));
        }
        u_proto.push(')');
        proto_out.push_str(&format!("{u_proto};\n"));
        c_out.push_str(&format!("{u_proto} {{\n{unchecked_leaf_body}}}\n\n"));
    }
    Some((fn_name.to_string(), proto_out, c_out, emitted_unchecked))
}

/// Fail-closed native C numeric-compute lowerer for standalone TypeScript compute benchmarks
/// (`collatz`, `sieve`, `mandelbrot`, `arr-sum`, `matmul`, `nbody`, `qsort`). Compiles with
/// zero Node/V8 runtime overhead and falls back cleanly (`None`) on any dynamic/async TS.
pub fn try_lower_ts_numeric_compute_to_c(dynamic_ts_src: &str) -> Option<String> {
    let cleaned = ts_strip_comments(dynamic_ts_src);
    for bad in [
        "async ", "await ", "import ", "export ", "require(", "fetch(", "process.", "fs.",
        "class ", "try {", "catch", "eval(", "new Map", "new Set", "Object.", "Promise",
        "setTimeout", "JSON.", "throw ", "switch ", "/*",
    ] {
        if cleaned.contains(bad) {
            return None;
        }
    }
    if !(cleaned.contains("for (") || cleaned.contains("while (")) || !cleaned.contains("console.log(") {
        return None;
    }

    let funcs = extract_ts_top_level_functions(&cleaned);
    let mut helper_arities: BTreeMap<String, usize> = BTreeMap::new();
    let mut main_body_lines: Vec<String> = Vec::new();
    let mut top_const_lines: Vec<String> = Vec::new();

    if funcs.is_empty() {
        // Top-level script style (matmul, nbody)
        for line in cleaned.lines() {
            let t = line.trim();
            if !t.is_empty() {
                main_body_lines.push(t.to_string());
            }
        }
    } else {
        // Function-structured style: top-level consts + optional void Float64Array helpers + `function main(): void` + `main();`
        let main_fn = funcs.iter().find(|(n, _)| n == "main")?;
        for (name, block) in &funcs {
            if name == "main" { continue; }
            let open = block.find('{')?;
            let header = block[..open].trim();
            let after_lp = header.split_once('(')?.1;
            let (params_str, ret_part) = after_lp.rsplit_once(')')?;
            let rp: Vec<String> = split_top_level_commas(params_str)
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if (ret_part.trim() == ": boolean" || ret_part.trim() == ": number") && rp.len() == 1 {
                continue;
            }
            if rp.len() < 2 { return None; }
            if ret_part.trim() != ": number" {
                helper_arities.insert(name.clone(), rp.len() - 1);
            }
        }
        // Extract top-level lines outside function blocks
        let mut stripped_outside = cleaned.clone();
        for (_, blk) in &funcs {
            stripped_outside = stripped_outside.replacen(blk, "", 1);
        }
        let mut saw_main_call = false;
        for line in stripped_outside.lines() {
            let t = line.trim();
            if t.is_empty() { continue; }
            if t == "main();" {
                saw_main_call = true;
                continue;
            }
            if t.starts_with("const ") {
                top_const_lines.push(t.to_string());
            } else {
                return None;
            }
        }
        if !saw_main_call {
            return None;
        }
        let open = main_fn.1.find('{')?;
        let close = main_fn.1.rfind('}')?;
        for line in main_fn.1[open + 1..close].lines() {
            let t = line.trim();
            if !t.is_empty() {
                main_body_lines.push(t.to_string());
            }
        }
    }

    // Hoist literal top-level `const NAME = <int>;` to file-scope `static const int64_t`
    // BEFORE lowering helpers so helper functions and the integer-array promotion check
    // know all module-level integer constants.
    let mut file_consts_c = String::new();
    let mut file_const_names: Vec<String> = Vec::new();
    let mut file_const_vals: BTreeMap<String, i64> = BTreeMap::new();
    let mut remaining_top_consts: Vec<String> = Vec::new();
    for line in top_const_lines {
        let stmt = line.strip_suffix(';').unwrap_or(&line).trim();
        let mut hoisted = false;
        if let Some(decl) = stmt.strip_prefix("const ") {
            if let Some(eq) = find_top_level_assign(decl) {
                let lhs = decl[..eq].split(':').next().unwrap_or("").trim();
                let raw_rhs = decl[eq + 1..].trim();
                let rhs = raw_rhs.replace('_', "");
                if is_valid_py_ident(lhs) && !is_forbidden_c_ident(lhs) {
                    let parsed_v = rhs.parse::<i64>().ok().or_else(|| {
                        raw_rhs
                            .split_once(" - ")
                            .and_then(|(a, b)| {
                                let av = file_const_vals.get(a.trim()).copied()?;
                                let bv = b.trim().replace('_', "").parse::<i64>().ok()?;
                                av.checked_sub(bv)
                            })
                            .or_else(|| {
                                raw_rhs.split_once(" + ").and_then(|(a, b)| {
                                    let av = file_const_vals.get(a.trim()).copied()?;
                                    let bv = b.trim().replace('_', "").parse::<i64>().ok()?;
                                    av.checked_add(bv)
                                })
                            })
                    });
                    if let Some(v) = parsed_v {
                        if v != i64::MIN {
                            file_consts_c.push_str(&format!("static const int64_t {lhs} = {v}LL;\n"));
                            file_const_names.push(lhs.to_string());
                            file_const_vals.insert(lhs.to_string(), v);
                            hoisted = true;
                        }
                    }
                }
            }
        }
        if !hoisted {
            remaining_top_consts.push(line);
        }
    }

    let promote_f64_to_int = ts_program_f64_arrays_purely_int(&cleaned, &file_const_vals);

    let mut helper_protos = String::new();
    let mut helpers_c = String::new();
    let mut unchecked_helpers: BTreeSet<String> = BTreeSet::new();
    let mut i32_ret_helpers: BTreeMap<String, Vec<bool>> = BTreeMap::new();
    for (name, block) in &funcs {
        if name == "main" { continue; }
        if let Some((_, hp, hc)) = lower_ts_bool_helper(block) {
            helper_protos.push_str(&hp);
            helpers_c.push_str(&hc);
        } else if let Some((_, hp, hc)) = lower_ts_num_helper(block) {
            helper_protos.push_str(&hp);
            helpers_c.push_str(&hc);
        } else if let Some((hname, hp, hc, has_unchecked)) =
            lower_ts_f64_array_helper(block, &helper_arities, &unchecked_helpers, promote_f64_to_int)
        {
            if has_unchecked {
                unchecked_helpers.insert(hname);
            }
            helper_protos.push_str(&hp);
            helpers_c.push_str(&hc);
        } else if let Some((hname, arr_mask, hp, hc)) = lower_ts_i32_ret_helper(block) {
            i32_ret_helpers.insert(hname, arr_mask);
            helper_protos.push_str(&hp);
            helpers_c.push_str(&hc);
        } else {
            return None;
        }
    }

    let mut all_stmts: Vec<String> = Vec::new();
    all_stmts.extend(remaining_top_consts);
    all_stmts.extend(expand_ts_main_lines(&main_body_lines));
    // Substitute hoisted immutable pow2-mask constants after single `&` (e.g. `& MASK` -> `& 131071`)
    // so `ts_clean_num_expr_with_ints`'s strict pow2-mask validator proves 32-bit exactness cleanly.
    let pow2_mask_consts: Vec<(String, i64)> = file_const_vals
        .iter()
        .filter(|(k, &v)| {
            v > 0
                && v <= 0x7FFF_FFFF
                && (v & (v + 1)) == 0
                && !all_stmts.iter().any(|s| {
                    let st = s.trim();
                    st.starts_with(&format!("let {k} "))
                        || st.starts_with(&format!("let {k}:"))
                        || st.starts_with(&format!("const {k} "))
                        || st.starts_with(&format!("const {k}:"))
                })
        })
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    if !pow2_mask_consts.is_empty() {
        for stmt in &mut all_stmts {
            if !stmt.contains('&') {
                continue;
            }
            for (k, v) in &pow2_mask_consts {
                let mut rebuilt = String::with_capacity(stmt.len());
                let bytes = stmt.as_bytes();
                let mut i = 0usize;
                while i < bytes.len() {
                    if bytes[i] == b'&'
                        && (i == 0 || bytes[i - 1] != b'&')
                        && (i + 1 >= bytes.len() || bytes[i + 1] != b'&')
                    {
                        let mut j = i + 1;
                        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                            j += 1;
                        }
                        if stmt[j..].starts_with(k.as_str()) {
                            let end = j + k.len();
                            let boundary_ok = end == bytes.len()
                                || !(bytes[end].is_ascii_alphanumeric()
                                    || bytes[end] == b'_'
                                    || bytes[end] == b'.'
                                    || bytes[end] == b'(');
                            if boundary_ok {
                                rebuilt.push_str(&format!("& {v}"));
                                i = end;
                                continue;
                            }
                        }
                    }
                    rebuilt.push(bytes[i] as char);
                    i += 1;
                }
                *stmt = rebuilt;
            }
        }
    }
    let last_line = all_stmts.pop()?;
    let log_inner = strip_balanced_call(last_line.strip_suffix(';').unwrap_or(&last_line), "console.log(")?;

    let mut c_out = String::from(
        "#include <math.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n\n\
         static inline double __axon_ts_rd_f64(const double *a, size_t len, int64_t idx, int *err) {\n\
         \x20\x20if (idx < 0 || (size_t)idx >= len) { *err = 1; return 0.0; }\n\
         \x20\x20return a[idx];\n\
         }\n\
         static inline int64_t __axon_ts_f64_to_i64(double v, int *err) {\n\
         \x20\x20if (!isfinite(v) || fabs(v) >= 9.0e15 || v != trunc(v)) { *err = 1; return 0; }\n\
         \x20\x20return (int64_t)v;\n\
         }\n\
         static inline int64_t __axon_ts_rd_f64_as_i64(const double *a, size_t len, int64_t idx, int *err) {\n\
         \x20\x20if (idx < 0 || (size_t)idx >= len) { *err = 1; return 0; }\n\
         \x20\x20return __axon_ts_f64_to_i64(a[idx], err);\n\
         }\n\
         static inline int64_t __axon_ts_rd_i64(const int64_t *a, size_t len, int64_t idx, int *err) {\n\
         \x20\x20if (idx < 0 || (size_t)idx >= len) { *err = 1; return 0; }\n\
         \x20\x20return a[idx];\n\
         }\n\
         static inline int64_t __axon_ts_rd_i32(const int32_t *a, size_t len, int64_t idx, int *err) {\n\
         \x20\x20if (idx < 0 || (size_t)idx >= len) { *err = 1; return 0; }\n\
         \x20\x20return (int64_t)a[idx];\n\
         }\n\
         static inline uint8_t __axon_ts_rd_u8(const uint8_t *a, size_t len, int64_t idx, int *err) {\n\
         \x20\x20if (idx < 0 || (size_t)idx >= len) { *err = 1; return 0; }\n\
         \x20\x20return a[idx];\n\
         }\n\n",
    );
    c_out.push_str(&file_consts_c);
    c_out.push_str(&helper_protos);
    c_out.push_str(&helpers_c);
    c_out.push_str("int main(void) {\n  int __axon_err = 0;\n");

    let mut float_vars: BTreeSet<String> = BTreeSet::new();
    let mut int_vars: BTreeSet<String> = file_const_names.iter().cloned().collect();
    let mut all_declared: BTreeSet<String> = file_const_names.into_iter().collect();
    let mut scope_added_ints: Vec<Vec<String>> = vec![Vec::new()];
    let mut scope_added_floats: Vec<Vec<String>> = vec![Vec::new()];
    let mut float_arrays: BTreeSet<String> = BTreeSet::new();
    let mut int_arrays: BTreeSet<String> = BTreeSet::new();
    let mut int32_arrays: BTreeSet<String> = BTreeSet::new();
    let mut byte_arrays: BTreeSet<String> = BTreeSet::new();
    let mut arr_lens: BTreeMap<String, String> = BTreeMap::new();
    let mut alloc_arrays: Vec<String> = Vec::new();
    let mut brace_depth = 0usize;
    let mut counter = 0usize;

    for raw in &all_stmts {
        let t = raw.trim();
        if t.is_empty() { continue; }
        if t == "}" {
            if brace_depth == 0 { return None; }
            brace_depth -= 1;
            if let Some(vars) = scope_added_ints.pop() {
                for v in vars { int_vars.remove(&v); }
            }
            if let Some(vars) = scope_added_floats.pop() {
                for v in vars { float_vars.remove(&v); }
            }
            c_out.push_str("  }\n");
            continue;
        }
        if t == "} else {" {
            if brace_depth == 0 { return None; }
            if let Some(vars) = scope_added_ints.pop() {
                for v in vars { int_vars.remove(&v); }
            }
            if let Some(vars) = scope_added_floats.pop() {
                for v in vars { float_vars.remove(&v); }
            }
            scope_added_ints.push(Vec::new());
            scope_added_floats.push(Vec::new());
            c_out.push_str("  } else {\n");
            continue;
        }
        if let Some(cond) = t.strip_prefix("} else if (").and_then(|s| s.strip_suffix(") {")) {
            if brace_depth == 0 { return None; }
            if let Some(vars) = scope_added_ints.pop() {
                for v in vars { int_vars.remove(&v); }
            }
            if let Some(vars) = scope_added_floats.pop() {
                for v in vars { float_vars.remove(&v); }
            }
            let cc = ts_clean_num_expr_with_ints_and_fvars(cond, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
            scope_added_ints.push(Vec::new());
            scope_added_floats.push(Vec::new());
            c_out.push_str(&format!("  }} else if ({cc}) {{\n"));
            continue;
        }
        if t == "for (;;) {" {
            scope_added_ints.push(Vec::new());
            scope_added_floats.push(Vec::new());
            brace_depth += 1;
            c_out.push_str("  for (;;) {\n");
            continue;
        }
        if t == "break;" {
            if brace_depth == 0 { return None; }
            c_out.push_str("  break;\n");
            continue;
        }
        if t == "continue;" {
            if brace_depth == 0 { return None; }
            c_out.push_str("  continue;\n");
            continue;
        }
        // Single-line `for (...) <stmt>;` without braces (e.g., `for (let j = i * i; j <= LIMIT; j += i) flags[j] = 0;`)
        if t.starts_with("for (") && !t.ends_with('{') {
            let after_for = &t[5..];
            let mut depth = 1i32;
            let mut rp = None;
            for (ci, ch) in after_for.char_indices() {
                if ch == '(' { depth += 1; }
                else if ch == ')' { depth -= 1; if depth == 0 { rp = Some(ci); break; } }
            }
            let rpos = rp?;
            let header_s = &after_for[..rpos];
            let body_s = after_for[rpos + 1..].trim().strip_suffix(';').unwrap_or(after_for[rpos + 1..].trim()).trim();
            let parts: Vec<&str> = header_s.split(';').map(|x| x.trim()).collect();
            if parts.len() != 3 { return None; }
            let (iv, init_e) = parts[0].strip_prefix("let ")?.split_once('=')?;
            let iv = iv.trim();
            if !is_valid_py_ident(iv) || is_forbidden_c_ident(iv) || arr_lens.contains_key(iv) || float_vars.contains(iv) { return None; }
            if expr_looks_float(init_e, &float_vars, &float_arrays)
                || expr_looks_float(parts[2], &float_vars, &float_arrays)
            {
                return None;
            }
            let init_c = ts_clean_num_expr_with_ints_and_fvars(init_e, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
            let cond_c = ts_clean_num_expr_with_ints_and_fvars(parts[1], &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
            let step_c = ts_clean_num_expr_with_ints_and_fvars(parts[2], &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
            let body_c = if let Some((l, r)) = body_s.split_once("+=") {
                let lc = l.trim();
                if !is_valid_py_ident(lc) || arr_lens.contains_key(lc) { return None; }
                if int_vars.contains(lc) && expr_looks_float(r, &float_vars, &float_arrays) { return None; }
                let rc = ts_clean_num_expr_with_ints_and_fvars(r, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                format!("{lc} += ({rc});")
            } else if let Some(eq) = find_top_level_assign(body_s) {
                let l = body_s[..eq].trim();
                let r = body_s[eq + 1..].trim();
                let rc = ts_clean_num_expr_with_ints_and_fvars(r, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                if let Some(lb) = l.find('[') {
                    if !l.ends_with(']') { return None; }
                    let arr = l[..lb].trim();
                    let len_c = arr_lens.get(arr)?;
                    if (int_arrays.contains(arr) || int32_arrays.contains(arr) || byte_arrays.contains(arr))
                        && expr_looks_float(&r.replace(".length", ""), &float_vars, &float_arrays)
                    {
                        return None;
                    }
                    let idx_c = ts_clean_num_expr_with_ints_and_fvars(&l[lb + 1..l.len() - 1], &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                    let cast = if int32_arrays.contains(arr) { "(int32_t)(int64_t)" } else { "" };
                    format!("{{ int64_t __ax_i = (int64_t)({idx_c}); if (__axon_err || __ax_i < 0 || (size_t)__ax_i >= {len_c}) return 1; {arr}[__ax_i] = {cast}({rc}); }}")
                } else if is_valid_py_ident(l) && !arr_lens.contains_key(l) {
                    let rhs_is_f = expr_looks_float(r, &float_vars, &float_arrays) && !(r.contains('%') && !r.contains('/'));
                    if int_vars.contains(l) && rhs_is_f { return None; }
                    format!("{l} = ({rc});")
                } else {
                    return None;
                }
            } else {
                return None;
            };
            // Wave 27B: hoisted O(1) bounds-check fast path for canonical
            // upward monotonic loops with a single array store / accumulation.
            let fast: Option<(bool, String, String, String, String)> = (|| {
                let cond_raw = parts[1].trim();
                let (inclusive, lhs, bound_e) = if let Some((l, r)) = cond_raw.split_once("<=") {
                    (true, l, r.trim())
                } else if let Some((l, r)) = cond_raw.split_once('<') {
                    (false, l, r.trim())
                } else { return None; };
                if lhs.trim() != iv { return None; }
                let step_raw = parts[2].trim();
                let step_e = if let Some((l, r)) = step_raw.split_once("+=") {
                    if l.trim() != iv { return None; }
                    r.trim()
                } else if step_raw == format!("{iv}++") || step_raw == format!("++{iv}") {
                    "1"
                } else { return None; };
                let bound_c = ts_clean_num_expr_with_ints_and_fvars(bound_e, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                let step_c2 = ts_clean_num_expr_with_ints_and_fvars(step_e, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                if let Some((l, r)) = body_s.split_once("+=") {
                    let acc = l.trim();
                    if !is_valid_py_ident(acc) || arr_lens.contains_key(acc) { return None; }
                    let rt = r.trim();
                    let lb = rt.find('[')?;
                    let arr = rt[..lb].trim();
                    let len_c = arr_lens.get(arr)?;
                    if !rt.ends_with(']') || rt[lb + 1..rt.len() - 1].trim() != iv { return None; }
                    if float_arrays.contains(arr) && int_vars.contains(acc) { return None; }
                    let elem = if float_arrays.contains(arr) {
                        format!("{arr}[{iv}]")
                    } else {
                        format!("(int64_t){arr}[{iv}]")
                    };
                    Some((inclusive, bound_c, step_c2, len_c.clone(), format!("{acc} += {elem};")))
                } else if let Some(eq) = find_top_level_assign(body_s) {
                    let l = body_s[..eq].trim();
                    let r = body_s[eq + 1..].trim();
                    let lb = l.find('[')?;
                    let arr = l[..lb].trim();
                    let len_c = arr_lens.get(arr)?;
                    if !l.ends_with(']') || l[lb + 1..l.len() - 1].trim() != iv { return None; }
                    let rc = ts_clean_num_expr_with_ints_and_fvars(r, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                    if rc.contains("__axon_err") { return None; }
                    let cast = if int32_arrays.contains(arr) { "(int32_t)(int64_t)" } else { "" };
                    Some((inclusive, bound_c, step_c2, len_c.clone(), format!("{arr}[{iv}] = {cast}({rc});")))
                } else { None }
            })();
            if let Some((inclusive, bound_c, step_c2, len_c, fast_body)) = fast {
                let lim_setup = if inclusive {
                    format!("int64_t __ax_lim = (int64_t)({bound_c}); int __ax_lim_ok = (__ax_lim >= 0);")
                } else {
                    format!("int64_t __ax_raw_lim = (int64_t)({bound_c}); int __ax_lim_ok = (__ax_raw_lim > 0); int64_t __ax_lim = __ax_lim_ok ? (__ax_raw_lim - 1) : 0;")
                };
                c_out.push_str(&format!(
                    "  {{ int64_t __ax_init = (int64_t)({init_c}); {lim_setup} int64_t __ax_step = (int64_t)({step_c2}); if (!__axon_err && __ax_step > 0 && __ax_init >= 0 && __ax_lim_ok && (size_t)__ax_lim < {len_c} && __ax_lim <= INT64_MAX - __ax_step) {{ for (int64_t {iv} = __ax_init; {iv} <= __ax_lim; {iv} += __ax_step) {{ {fast_body} }} }} else {{ for (int64_t {iv} = (int64_t)({init_c}); {cond_c}; {step_c}) {{ {body_c} }} }} }}\n"
                ));
            } else {
                c_out.push_str(&format!(
                    "  for (int64_t {iv} = (int64_t)({init_c}); {cond_c}; {step_c}) {{ {body_c} }}\n"
                ));
            }
            continue;
        }
        // Block `for (let i = ...; ...; ...) {`
        if let Some(for_inner) = t.strip_prefix("for (").and_then(|s| s.strip_suffix(") {")) {
            let parts: Vec<&str> = for_inner.split(';').map(|x| x.trim()).collect();
            if parts.len() != 3 { return None; }
            let (iv, init_e) = parts[0].strip_prefix("let ")?.split_once('=')?;
            let iv = iv.trim();
            if !is_valid_py_ident(iv) || is_forbidden_c_ident(iv) || arr_lens.contains_key(iv) || float_vars.contains(iv) { return None; }
            if expr_looks_float(init_e, &float_vars, &float_arrays)
                || expr_looks_float(parts[2], &float_vars, &float_arrays)
            {
                return None;
            }
            let init_c = ts_clean_num_expr_with_ints_and_fvars(init_e, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
            let cond_c = ts_clean_num_expr_with_ints_and_fvars(parts[1], &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
            let step_c = ts_clean_num_expr_with_ints_and_fvars(parts[2], &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
            scope_added_ints.push(vec![iv.to_string()]);
            scope_added_floats.push(Vec::new());
            int_vars.insert(iv.to_string());
            c_out.push_str(&format!("  for (int64_t {iv} = (int64_t)({init_c}); {cond_c}; {step_c}) {{\n"));
            brace_depth += 1;
            continue;
        }
        if let Some(cond) = t.strip_prefix("while (").and_then(|s| s.strip_suffix(") {")) {
            let cc = ts_clean_num_expr_with_ints_and_fvars(cond, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
            c_out.push_str(&format!("  while ({cc}) {{\n"));
            scope_added_ints.push(Vec::new());
            scope_added_floats.push(Vec::new());
            brace_depth += 1;
            continue;
        }
        if let Some(cond) = t.strip_prefix("if (").and_then(|s| s.strip_suffix(") {")) {
            let cc = ts_clean_num_expr_with_ints_and_fvars(cond, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
            c_out.push_str(&format!("  if ({cc}) {{\n"));
            scope_added_ints.push(Vec::new());
            scope_added_floats.push(Vec::new());
            brace_depth += 1;
            continue;
        }
        let stmt = t.strip_suffix(';').unwrap_or(t).trim();
        if let Some(inc_v) = stmt.strip_suffix("++") {
            let inc_v = inc_v.trim();
            if is_valid_py_ident(inc_v) && !arr_lens.contains_key(inc_v) && (int_vars.contains(inc_v) || float_vars.contains(inc_v)) {
                c_out.push_str(&format!("  {inc_v}++;\n"));
                continue;
            }
            return None;
        }
        if let Some(dec_v) = stmt.strip_suffix("--") {
            let dec_v = dec_v.trim();
            if is_valid_py_ident(dec_v) && !arr_lens.contains_key(dec_v) && (int_vars.contains(dec_v) || float_vars.contains(dec_v)) {
                c_out.push_str(&format!("  {dec_v}--;\n"));
                continue;
            }
            return None;
        }
        // `<arr>.fill(<expr>)` statement (e.g. `dist.fill(INF);`)
        if let Some((arr_raw, val_rest)) = stmt.split_once(".fill(") {
            let arr = arr_raw.trim();
            if is_valid_py_ident(arr) && val_rest.ends_with(')') && arr_lens.contains_key(arr) {
                let val_expr = &val_rest[..val_rest.len() - 1];
                let vc = ts_clean_num_expr_with_ints_and_fvars(val_expr, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                let len_c = arr_lens[arr].clone();
                let fi = format!("__axon_fl_{counter}");
                counter += 1;
                if float_arrays.contains(arr) {
                    c_out.push_str(&format!("  {{ double __axon_fv = (double)({vc}); for (size_t {fi} = 0; {fi} < {len_c}; {fi}++) {{ {arr}[{fi}] = __axon_fv; }} }}\n"));
                } else if int32_arrays.contains(arr) {
                    c_out.push_str(&format!("  {{ int32_t __axon_fv = (int32_t)(int64_t)({vc}); for (size_t {fi} = 0; {fi} < {len_c}; {fi}++) {{ {arr}[{fi}] = __axon_fv; }} }}\n"));
                } else if int_arrays.contains(arr) {
                    c_out.push_str(&format!("  {{ int64_t __axon_fv = (int64_t)({vc}); for (size_t {fi} = 0; {fi} < {len_c}; {fi}++) {{ {arr}[{fi}] = __axon_fv; }} }}\n"));
                } else if byte_arrays.contains(arr) {
                    c_out.push_str(&format!("  if ({len_c} > 0) memset({arr}, (int)({vc}), {len_c});\n"));
                } else {
                    return None;
                }
                continue;
            }
        }
        // `total += xs.reduce((s, x) => s + (x % m), 0)`
        if let Some((lhs_r, rhs_r)) = stmt.split_once("+=") {
            let lhs = lhs_r.trim();
            let rhs = rhs_r.trim();
            if is_valid_py_ident(lhs) && !arr_lens.contains_key(lhs) && rhs.contains(".reduce(") && rhs.ends_with(')') {
                let (arr_name, red_rest) = rhs.split_once(".reduce(")?;
                let arr_name = arr_name.trim();
                let len_c = arr_lens.get(arr_name)?;
                let inner = &red_rest[..red_rest.len() - 1];
                let (arrow_lhs, after_arrow) = inner.split_once("=>")?;
                let params = arrow_lhs.trim().strip_prefix('(')?.strip_suffix(')')?;
                let pparts = split_top_level_commas(params);
                if pparts.len() != 2 { return None; }
                let (acc_v, elem_v) = (pparts[0].trim(), pparts[1].trim());
                if !is_valid_py_ident(acc_v)
                    || !is_valid_py_ident(elem_v)
                    || is_forbidden_c_ident(acc_v)
                    || is_forbidden_c_ident(elem_v)
                    || arr_lens.contains_key(elem_v)
                    || elem_v == lhs
                    || all_declared.contains(elem_v)
                {
                    return None;
                }
                let (expr_part, init_part) = after_arrow.rsplit_once(',')?;
                if init_part.trim() != "0" { return None; }
                let add_expr = expr_part.trim().strip_prefix(&format!("{acc_v} + "))?;
                if int_vars.contains(lhs) && (float_arrays.contains(arr_name) || expr_looks_float(add_expr, &float_vars, &float_arrays)) {
                    return None;
                }
                let add_c = ts_clean_num_expr_with_ints_and_fvars(add_expr, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                let iv = format!("__axon_ri_{counter}");
                counter += 1;
                let ety = if float_arrays.contains(arr_name) { "double" } else { "int64_t" };
                c_out.push_str(&format!(
                    "  for (size_t {iv} = 0; {iv} < {len_c}; {iv}++) {{ {ety} {elem_v} = {arr_name}[{iv}]; {lhs} += ({add_c}); }}\n"
                ));
                continue;
            }
        }
        // Void Float64Array helper call `quicksort(a, 0, N - 1)`
        if let Some((callee, args_rest)) = stmt.split_once('(') {
            let callee = callee.trim();
            if is_valid_py_ident(callee) && args_rest.ends_with(')') && helper_arities.contains_key(callee) {
                let expected = helper_arities[callee];
                let args = split_top_level_commas(&args_rest[..args_rest.len() - 1]);
                if args.len() != expected + 1 { return None; }
                let arr = args[0].trim();
                let len_c = arr_lens.get(arr)?;
                let arr_ok = if promote_f64_to_int {
                    int_arrays.contains(arr)
                } else {
                    float_arrays.contains(arr)
                };
                if !arr_ok { return None; }
                let mut call_c = format!("{callee}({arr}, {len_c}");
                for a in &args[1..] {
                    let ac = ts_clean_num_expr_with_ints_and_fvars(a, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                    call_c.push_str(&format!(", (int64_t)({ac})"));
                }
                call_c.push(')');
                c_out.push_str(&format!("  if (__axon_err || {call_c}) return 1;\n"));
                continue;
            }
        }
        // `const` / `let` declarations (arrays & scalars) — reject cross-scope shadowing with different type
        if let Some(decl) = stmt.strip_prefix("const ").or_else(|| stmt.strip_prefix("let ")) {
            let eq = find_top_level_assign(decl)?;
            let lhs = decl[..eq].split(':').next()?.trim();
            let rhs = decl[eq + 1..].trim();
            if !is_valid_py_ident(lhs) || is_forbidden_c_ident(lhs) { return None; }
            // `const pat = new TextEncoder().encode("...")` (ASCII byte buffer, stack/static — not freed)
            if let Some(lit_raw) = rhs.strip_prefix("new TextEncoder().encode(").and_then(|s| s.strip_suffix(')')) {
                if brace_depth != 0 || all_declared.contains(lhs) { return None; }
                let lit_t = lit_raw.trim();
                if !lit_t.starts_with('"') || !lit_t.ends_with('"') { return None; }
                let bytes = parse_py_bytes_literal(&format!("b{lit_t}"))?;
                let len_var = format!("__axon_len_{lhs}");
                let plen = bytes.len();
                let csv = bytes.iter().map(|b| b.to_string()).collect::<Vec<_>>().join(",");
                all_declared.insert(lhs.to_string());
                byte_arrays.insert(lhs.to_string());
                arr_lens.insert(lhs.to_string(), len_var.clone());
                c_out.push_str(&format!(
                    "  static const uint8_t {lhs}[{plen}] = {{{csv}}};\n\
                     \x20\x20size_t {len_var} = {plen};\n"
                ));
                continue;
            }
            // `new Uint8Array(N).fill(1)`
            if let Some(rest) = rhs.strip_prefix("new Uint8Array(") {
                if let Some((n_s, fill_s)) = rest.split_once(").fill(") {
                    if brace_depth != 0 || all_declared.contains(lhs) { return None; }
                    let fill_v = fill_s.strip_suffix(')')?.trim();
                    let n_c = ts_clean_num_expr_with_ints_and_fvars(n_s, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                    let f_c = ts_clean_num_expr_with_ints_and_fvars(fill_v, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                    let len_var = format!("__axon_len_{lhs}");
                    let raw_var = format!("__axon_raw_{counter}");
                    counter += 1;
                    all_declared.insert(lhs.to_string());
                    byte_arrays.insert(lhs.to_string());
                    arr_lens.insert(lhs.to_string(), len_var.clone());
                    alloc_arrays.push(lhs.to_string());
                    c_out.push_str(&format!(
                        "  int64_t {raw_var} = (int64_t)({n_c});\n\
                         \x20\x20size_t {len_var} = {raw_var} > 0 ? (size_t){raw_var} : 0;\n\
                         \x20\x20uint8_t *{lhs} = (uint8_t *)malloc({len_var} > 0 ? {len_var} : 1);\n\
                         \x20\x20if (!{lhs}) return 1;\n\
                         \x20\x20if ({len_var} > 0) memset({lhs}, (int)({f_c}), {len_var});\n"
                    ));
                    continue;
                }
            }
            // `new Uint8Array(N)` (zero-filled; supports top-level and inner-scope hoisted rehash buffers)
            if let Some(n_s) = rhs.strip_prefix("new Uint8Array(").and_then(|s| s.strip_suffix(')')) {
                if !n_s.contains(").fill(") {
                    if all_declared.contains(lhs) { return None; }
                    let n_c = ts_clean_num_expr_with_ints_and_fvars(n_s, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                    let len_var = format!("__axon_len_{lhs}");
                    let raw_var = format!("__axon_raw_{counter}");
                    counter += 1;
                    all_declared.insert(lhs.to_string());
                    byte_arrays.insert(lhs.to_string());
                    arr_lens.insert(lhs.to_string(), len_var.clone());
                    alloc_arrays.push(lhs.to_string());
                    if brace_depth == 0 {
                        c_out.push_str(&format!(
                            "  int64_t {raw_var} = (int64_t)({n_c});\n\
                             \x20\x20size_t {len_var} = {raw_var} > 0 ? (size_t){raw_var} : 0;\n\
                             \x20\x20uint8_t *{lhs} = (uint8_t *)calloc({len_var} > 0 ? {len_var} : 1, 1);\n\
                             \x20\x20if (!{lhs}) return 1;\n"
                        ));
                    } else {
                        let marker = "int main(void) {\n";
                        let mpos = c_out.find(marker)?;
                        let ins = format!("  uint8_t *{lhs} = NULL;\n  size_t {len_var} = 0;\n");
                        c_out.insert_str(mpos + marker.len(), &ins);
                        c_out.push_str(&format!(
                            "  {{ int64_t {raw_var} = (int64_t)({n_c});\n\
                             \x20\x20\x20\x20size_t __axon_nl_{counter} = {raw_var} > 0 ? (size_t){raw_var} : 0;\n\
                             \x20\x20\x20\x20free({lhs});\n\
                             \x20\x20\x20\x20{lhs} = (uint8_t *)calloc(__axon_nl_{counter} > 0 ? __axon_nl_{counter} : 1, 1);\n\
                             \x20\x20\x20\x20if (!{lhs}) return 1;\n\
                             \x20\x20\x20\x20{len_var} = __axon_nl_{counter}; }}\n"
                        ));
                    }
                    continue;
                }
            }
            // `new Int32Array(N).fill(v)` or `new Int32Array(N)`
            if let Some(rest) = rhs.strip_prefix("new Int32Array(") {
                if let Some((n_s, fill_s)) = rest.split_once(").fill(") {
                    if brace_depth != 0 || all_declared.contains(lhs) { return None; }
                    let fill_v = fill_s.strip_suffix(')')?.trim();
                    let n_c = ts_clean_num_expr_with_ints_and_fvars(n_s, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                    let f_c = ts_clean_num_expr_with_ints_and_fvars(fill_v, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                    let len_var = format!("__axon_len_{lhs}");
                    let raw_var = format!("__axon_raw_{counter}");
                    let fi_var = format!("__axon_fi_{counter}");
                    let fv_var = format!("__axon_fv_{counter}");
                    counter += 1;
                    all_declared.insert(lhs.to_string());
                    int32_arrays.insert(lhs.to_string());
                    arr_lens.insert(lhs.to_string(), len_var.clone());
                    alloc_arrays.push(lhs.to_string());
                    c_out.push_str(&format!(
                        "  int64_t {raw_var} = (int64_t)({n_c}); int32_t {fv_var} = (int32_t)(int64_t)({f_c});\n\
                         \x20\x20size_t {len_var} = {raw_var} > 0 ? (size_t){raw_var} : 0;\n\
                         \x20\x20int32_t *{lhs} = (int32_t *)malloc(({len_var} > 0 ? {len_var} : 1) * sizeof(int32_t));\n\
                         \x20\x20if (!{lhs}) return 1;\n\
                         \x20\x20for (size_t {fi_var} = 0; {fi_var} < {len_var}; {fi_var}++) {{ {lhs}[{fi_var}] = {fv_var}; }}\n"
                    ));
                    continue;
                } else if let Some(n_s) = rest.strip_suffix(')') {
                    if brace_depth != 0 || all_declared.contains(lhs) { return None; }
                    let n_c = ts_clean_num_expr_with_ints_and_fvars(n_s, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                    let len_var = format!("__axon_len_{lhs}");
                    let raw_var = format!("__axon_raw_{counter}");
                    counter += 1;
                    all_declared.insert(lhs.to_string());
                    int32_arrays.insert(lhs.to_string());
                    arr_lens.insert(lhs.to_string(), len_var.clone());
                    alloc_arrays.push(lhs.to_string());
                    c_out.push_str(&format!(
                        "  int64_t {raw_var} = (int64_t)({n_c});\n\
                         \x20\x20size_t {len_var} = {raw_var} > 0 ? (size_t){raw_var} : 0;\n\
                         \x20\x20int32_t *{lhs} = (int32_t *)calloc({len_var} > 0 ? {len_var} : 1, sizeof(int32_t));\n\
                         \x20\x20if (!{lhs}) return 1;\n"
                    ));
                    continue;
                }
            }
            // `new Float64Array(N)` (promoted to exact `int64_t *` when provably integer-only; supports inner-scope hoisted buffers)
            if let Some(n_s) = rhs.strip_prefix("new Float64Array(").and_then(|s| s.strip_suffix(')')) {
                if all_declared.contains(lhs) { return None; }
                let n_c = ts_clean_num_expr_with_ints_and_fvars(n_s, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                let len_var = format!("__axon_len_{lhs}");
                let raw_var = format!("__axon_raw_{counter}");
                counter += 1;
                all_declared.insert(lhs.to_string());
                arr_lens.insert(lhs.to_string(), len_var.clone());
                alloc_arrays.push(lhs.to_string());
                let c_ty = if promote_f64_to_int {
                    int_arrays.insert(lhs.to_string());
                    "int64_t"
                } else {
                    float_arrays.insert(lhs.to_string());
                    "double"
                };
                if brace_depth == 0 {
                    c_out.push_str(&format!(
                        "  int64_t {raw_var} = (int64_t)({n_c});\n\
                         \x20\x20size_t {len_var} = {raw_var} > 0 ? (size_t){raw_var} : 0;\n\
                         \x20\x20{c_ty} *{lhs} = ({c_ty} *)calloc({len_var} > 0 ? {len_var} : 1, sizeof({c_ty}));\n\
                         \x20\x20if (!{lhs}) return 1;\n"
                    ));
                } else {
                    let marker = "int main(void) {\n";
                    let mpos = c_out.find(marker)?;
                    let ins = format!("  {c_ty} *{lhs} = NULL;\n  size_t {len_var} = 0;\n");
                    c_out.insert_str(mpos + marker.len(), &ins);
                    c_out.push_str(&format!(
                        "  {{ int64_t {raw_var} = (int64_t)({n_c});\n\
                         \x20\x20\x20\x20size_t __axon_nl_{counter} = {raw_var} > 0 ? (size_t){raw_var} : 0;\n\
                         \x20\x20\x20\x20free({lhs});\n\
                         \x20\x20\x20\x20{lhs} = ({c_ty} *)calloc(__axon_nl_{counter} > 0 ? __axon_nl_{counter} : 1, sizeof({c_ty}));\n\
                         \x20\x20\x20\x20if (!{lhs}) return 1;\n\
                         \x20\x20\x20\x20{len_var} = __axon_nl_{counter}; }}\n"
                    ));
                }
                continue;
            }
            // `Array.from({ length: N }, (_, i) => i)` — match exact callback after `}`
            if let Some(after) = rhs.strip_prefix("Array.from({ length:") {
                if let Some((n_s, cb_rest)) = after.split_once('}') {
                    if cb_rest.trim() == ", (_, i) => i)" {
                        if brace_depth != 0 || all_declared.contains(lhs) { return None; }
                        let n_c = ts_clean_num_expr_with_ints_and_fvars(n_s.trim(), &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                        let len_var = format!("__axon_len_{lhs}");
                        let raw_var = format!("__axon_raw_{counter}");
                        let iv = format!("__axon_ai_{counter}");
                        counter += 1;
                        all_declared.insert(lhs.to_string());
                        int_arrays.insert(lhs.to_string());
                        arr_lens.insert(lhs.to_string(), len_var.clone());
                        alloc_arrays.push(lhs.to_string());
                        c_out.push_str(&format!(
                            "  int64_t {raw_var} = (int64_t)({n_c});\n\
                             \x20\x20size_t {len_var} = {raw_var} > 0 ? (size_t){raw_var} : 0;\n\
                             \x20\x20int64_t *{lhs} = (int64_t *)malloc(({len_var} > 0 ? {len_var} : 1) * sizeof(int64_t));\n\
                             \x20\x20if (!{lhs}) return 1;\n\
                             \x20\x20for (size_t {iv} = 0; {iv} < {len_var}; {iv}++) {{ {lhs}[{iv}] = (int64_t){iv}; }}\n"
                        ));
                        continue;
                    }
                }
            }
            // Scalar decl (including Int32Array-returning helper call `const v = evalNode(...)`)
            if arr_lens.contains_key(lhs) { return None; }
            if let Some((callee, _)) = rhs.split_once('(') {
                let callee = callee.trim();
                if let Some(arr_mask) = i32_ret_helpers.get(callee) {
                    if let Some(args_s) = strip_balanced_call(rhs, &format!("{callee}(")) {
                        let args = split_top_level_commas(args_s);
                        if args.len() == arr_mask.len() {
                            let mut c_args: Vec<String> = Vec::new();
                            let mut ok = true;
                            for (a, &is_a) in args.iter().zip(arr_mask.iter()) {
                                let at = a.trim();
                                if is_a {
                                    if int32_arrays.contains(at) {
                                        if let Some(lc) = arr_lens.get(at) {
                                            c_args.push(at.to_string());
                                            c_args.push(lc.clone());
                                        } else { ok = false; break; }
                                    } else { ok = false; break; }
                                } else if arr_lens.contains_key(at) || expr_looks_float(at, &float_vars, &float_arrays) {
                                    ok = false; break;
                                } else if let Some(ac) = ts_clean_num_expr_with_ints_and_fvars(at, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars)) {
                                    c_args.push(format!("(int64_t)({ac})"));
                                } else { ok = false; break; }
                            }
                            if ok {
                                c_args.push("0".to_string());
                                c_args.push("&__axon_err".to_string());
                                if float_vars.contains(lhs) { return None; }
                                all_declared.insert(lhs.to_string());
                                if int_vars.insert(lhs.to_string()) {
                                    scope_added_ints.last_mut().unwrap().push(lhs.to_string());
                                }
                                c_out.push_str(&format!("  int64_t {lhs} = {callee}({}); if (__axon_err) return 1;\n", c_args.join(", ")));
                                continue;
                            }
                        }
                        return None;
                    }
                }
            }
            // Exact JS 32-bit signed shift by 1: `const p = (idx - 1) >> 1;`
            if let Some(inner_sh) = rhs.strip_suffix(">> 1") {
                let inner_t = inner_sh.trim();
                if !expr_looks_float(inner_t, &float_vars, &float_arrays) {
                    let ic = ts_clean_num_expr_with_ints_and_fvars(inner_t, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                    if float_vars.contains(lhs) { return None; }
                    all_declared.insert(lhs.to_string());
                    if int_vars.insert(lhs.to_string()) {
                        scope_added_ints.last_mut().unwrap().push(lhs.to_string());
                    }
                    c_out.push_str(&format!("  int64_t {lhs} = (int64_t)((int32_t)(uint32_t)(int64_t)({ic}) >> 1);\n"));
                    continue;
                }
            }
            let rhs_c = ts_clean_num_expr_with_ints_and_fvars(rhs, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
            let is_f = expr_looks_float(rhs, &float_vars, &float_arrays) && !(rhs.contains('%') && !rhs.contains('/'));
            if is_f && int_vars.contains(lhs) { return None; }
            if !is_f && float_vars.contains(lhs) { return None; }
            all_declared.insert(lhs.to_string());
            if is_f {
                if float_vars.insert(lhs.to_string()) {
                    scope_added_floats.last_mut().unwrap().push(lhs.to_string());
                }
                c_out.push_str(&format!("  double {lhs} = (double)({rhs_c});\n"));
            } else {
                if int_vars.insert(lhs.to_string()) {
                    scope_added_ints.last_mut().unwrap().push(lhs.to_string());
                }
                c_out.push_str(&format!("  int64_t {lhs} = (int64_t)({rhs_c});\n"));
            }
            continue;
        }
        // Augmented assignment (`+=`, `-=`, `*=`)
        let mut handled_aug = false;
        for op in ["+=", "-=", "*="] {
            if let Some((l_r, r_r)) = stmt.split_once(op) {
                let lhs = l_r.trim();
                let rc = ts_clean_num_expr_with_ints_and_fvars(r_r, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                if is_valid_py_ident(lhs) {
                    if arr_lens.contains_key(lhs) {
                        return None;
                    }
                    if int_vars.contains(lhs) && expr_looks_float(r_r, &float_vars, &float_arrays) {
                        return None;
                    }
                    c_out.push_str(&format!("  {lhs} {op} ({rc});\n"));
                } else if let Some(lb) = lhs.find('[') {
                    if !lhs.ends_with(']') { return None; }
                    let arr = lhs[..lb].trim();
                    let len_c = arr_lens.get(arr)?;
                    if (int_arrays.contains(arr) || byte_arrays.contains(arr))
                        && expr_looks_float(r_r, &float_vars, &float_arrays)
                    {
                        return None;
                    }
                    let idx_c = ts_clean_num_expr_with_ints_and_fvars(&lhs[lb + 1..lhs.len() - 1], &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                    let iv = format!("__axon_ai_{counter}");
                    counter += 1;
                    c_out.push_str(&format!(
                        "  {{ int64_t {iv} = (int64_t)({idx_c}); if (__axon_err || {iv} < 0 || (size_t){iv} >= {len_c}) return 1; {arr}[{iv}] {op} ({rc}); }}\n"
                    ));
                } else {
                    return None;
                }
                handled_aug = true;
                break;
            }
        }
        if handled_aug { continue; }
        // Plain assignment (`x = ...`, `arr_dst = arr_src`, or `arr[idx] = ...`)
        if let Some(eq) = find_top_level_assign(stmt) {
            let lhs = stmt[..eq].trim();
            let rhs = stmt[eq + 1..].trim();
            if is_valid_py_ident(lhs)
                && is_valid_py_ident(rhs)
                && lhs != rhs
                && arr_lens.contains_key(lhs)
                && arr_lens.contains_key(rhs)
                && alloc_arrays.iter().any(|a| a == lhs)
                && alloc_arrays.iter().any(|a| a == rhs)
            {
                let same_kind = (byte_arrays.contains(lhs) && byte_arrays.contains(rhs))
                    || (int_arrays.contains(lhs) && int_arrays.contains(rhs))
                    || (int32_arrays.contains(lhs) && int32_arrays.contains(rhs))
                    || (float_arrays.contains(lhs) && float_arrays.contains(rhs));
                if !same_kind {
                    return None;
                }
                let dst_len = arr_lens[lhs].clone();
                let src_len = arr_lens[rhs].clone();
                c_out.push_str(&format!(
                    "  free({lhs}); {lhs} = {rhs}; {dst_len} = {src_len}; {rhs} = NULL; {src_len} = 0;\n"
                ));
                continue;
            }
            let rc = ts_clean_num_expr_with_ints_and_fvars(rhs, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
            if is_valid_py_ident(lhs) {
                if arr_lens.contains_key(lhs) {
                    return None;
                }
                if int_vars.contains(lhs) {
                    let is_safe_halving = is_exact_ts_even_halving(rhs, Some(lhs));
                    let is_int_mod = rhs.contains('%') && !rhs.contains('/');
                    let is_int_floor = strip_balanced_call(rhs, "Math.floor(").is_some()
                        || strip_balanced_call(rhs, "Math.trunc(").is_some();
                    if !is_safe_halving && !is_int_mod && !is_int_floor && expr_looks_float(rhs, &float_vars, &float_arrays) {
                        return None;
                    }
                    c_out.push_str(&format!("  {lhs} = (int64_t)({rc});\n"));
                } else {
                    c_out.push_str(&format!("  {lhs} = ({rc});\n"));
                }
                continue;
            }
            if let Some(lb) = lhs.find('[') {
                if lhs.ends_with(']') {
                    let arr = lhs[..lb].trim();
                    let len_c = arr_lens.get(arr)?;
                    let rhs_is_float_var = is_valid_py_ident(rhs) && float_vars.contains(rhs);
                    if (int_arrays.contains(arr) || int32_arrays.contains(arr) || byte_arrays.contains(arr))
                        && expr_looks_float(rhs, &float_vars, &float_arrays)
                        && !(rhs.contains('%') && !rhs.contains('/'))
                        && !rhs_is_float_var
                    {
                        return None;
                    }
                    let idx_c = ts_clean_num_expr_with_ints_and_fvars(&lhs[lb + 1..lhs.len() - 1], &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
                    let iv = format!("__axon_wi_{counter}");
                    counter += 1;
                    let val_c = if rhs_is_float_var && (int_arrays.contains(arr) || int32_arrays.contains(arr) || byte_arrays.contains(arr)) {
                        format!("__axon_ts_f64_to_i64({rhs}, &__axon_err)")
                    } else {
                        rc.clone()
                    };
                    let cast = if int32_arrays.contains(arr) { "(int32_t)(int64_t)" } else { "" };
                    c_out.push_str(&format!(
                        "  {{ int64_t {iv} = (int64_t)({idx_c}); if (__axon_err || {iv} < 0 || (size_t){iv} >= {len_c}) return 1; {arr}[{iv}] = {cast}({val_c}); }}\n"
                    ));
                    continue;
                }
            }
        }
        return None;
    }
    if brace_depth != 0 {
        return None;
    }

    // Lower final `console.log(...)`
    c_out.push_str("  if (__axon_err) return 1;\n");
    if is_valid_py_ident(log_inner) && int_vars.contains(log_inner) && !arr_lens.contains_key(log_inner) {
        c_out.push_str(&format!("  printf(\"%lld\\n\", (long long)({log_inner}));\n"));
    } else if let Some(inner) = strip_balanced_call(log_inner, "String(") {
        if !is_valid_py_ident(inner.trim()) || !int_vars.contains(inner.trim()) {
            return None;
        }
        c_out.push_str(&format!("  printf(\"%lld\\n\", (long long)({}));\n", inner.trim()));
    } else if let Some(inner) = strip_balanced_call(log_inner, "Math.trunc(") {
        let ec = ts_clean_num_expr_with_ints_and_fvars(inner, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
        c_out.push_str(&format!(
            "  double __axon_pv = (double)({ec});\n\
             \x20\x20if (__axon_err || !isfinite(__axon_pv) || fabs(__axon_pv) >= 9.0e18) return 1;\n\
             \x20\x20printf(\"%lld\\n\", (long long)((int64_t)trunc(__axon_pv)));\n"
        ));
    } else if log_inner.starts_with('`') && log_inner.ends_with('`') {
        let tpl = &log_inner[1..log_inner.len() - 1];
        // Parse 1..=3 `${expr}` interpolations separated by single spaces (allows spaces inside `${a[N - 1]}`)
        let mut exprs: Vec<&str> = Vec::new();
        let mut pos = 0usize;
        while pos < tpl.len() {
            let rest = &tpl[pos..];
            if !rest.starts_with("${") {
                return None;
            }
            let after_open = &rest[2..];
            let close_rel = after_open.find('}')?;
            let expr = after_open[..close_rel].trim();
            if expr.is_empty() || expr.contains('{') {
                return None;
            }
            exprs.push(expr);
            pos += 2 + close_rel + 1;
            if pos < tpl.len() {
                if !tpl[pos..].starts_with(' ') || pos + 1 >= tpl.len() {
                    return None;
                }
                pos += 1;
            }
        }
        if exprs.is_empty() || exprs.len() > 8 { return None; }
        let mut pvals: Vec<String> = Vec::new();
        for (pi, expr) in exprs.iter().enumerate() {
            let ec = ts_clean_num_expr_with_ints_and_fvars(expr, &arr_lens, &float_arrays, &int_arrays, &int32_arrays, &byte_arrays, None, Some(&float_vars))?;
            let pv = format!("__axon_tv_{pi}");
            c_out.push_str(&format!(
                "  double {pv} = (double)({ec});\n\
                 \x20\x20if (__axon_err || !isfinite({pv}) || fabs({pv}) >= 9.0e15 || {pv} != trunc({pv})) return 1;\n"
            ));
            pvals.push(format!("(long long)((int64_t){pv})"));
        }
        let fmt = vec!["%lld"; pvals.len()].join(" ");
        c_out.push_str(&format!("  printf(\"{fmt}\\n\", {});\n", pvals.join(", ")));
    } else {
        return None;
    }

    for arr in &alloc_arrays {
        c_out.push_str(&format!("  free({arr});\n"));
    }
    c_out.push_str("  return 0;\n}\n");
    Some(c_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_outline_python_module_constant_and_tuple_unpacking() {
        let src = r#"
LIMIT = 300_000

def collatz_best_steps():
    best_n, best_steps = 1, 0
    for n in range(1, LIMIT + 1):
        x, steps = n, 0
        while x != 1:
            x = x // 2 if x % 2 == 0 else 3 * x + 1
            steps += 1
        if steps > best_steps:
            best_n, best_steps = n, steps
    return best_steps

def main():
    print(collatz_best_steps())
"#;
        let plan = outline_python_hot_regions("collatz_mod", src, false);
        assert_eq!(plan.outlined_count(), 1, "expected collatz_best_steps to outline natively: {:?}", plan.functions);
        assert_eq!(plan.module.functions[0].name, "collatz_best_steps");
        let ir = crate::llvm_emit::emit_llvm_ir(&plan.module).expect("outlined collatz IR should emit");
        assert!(ir.contains("@collatz_best_steps"), "IR was:\n{ir}");
    }

    #[test]
    fn test_lower_python_numeric_array_main_to_c_and_fail_closed() {
        let nbody_like = r#"
import math

def main() -> None:
    N = 8
    x = [i * 0.5 for i in range(N)]
    sqrt = math.sqrt
    s = 0.0
    for i in range(N):
        xi, yi = x[i], x[i] + 1.0
        s += sqrt(xi * xi + yi * yi)
    print(int(s * 100.0))

if __name__ == "__main__":
    main()
"#;
        let c = try_lower_python_numeric_array_main_to_c(nbody_like).expect("should lower numeric array main");
        assert!(c.contains("calloc("));
        assert!(c.contains("free(x);"));
        assert!(c.contains("isfinite(__axon_pv)"));

        // Dynamic Python with dict/open must fail closed (None)
        let dynamic = "def main():\n    d = dict()\n    for i in range(5):\n        d[i] = i\n    print(d)\n";
        assert!(try_lower_python_numeric_array_main_to_c(dynamic).is_none());

        // 2-space indentation must track dynamic child indentation (not close early)
        let two_space = "def main():\n  s = 0\n  for i in range(5):\n    s += i\n  print(s)\n";
        let c2 = try_lower_python_numeric_array_main_to_c(two_space).expect("2-space indent should lower");
        assert!(c2.contains("s += (i);\n  }"));

        // Silent int->float truncation, compound chained comparisons, and raw float print must fail closed;
        // pure-atom chained range comparisons (`0 <= i < 3`) lower safely to `((0 <= i) && (i < 3))`.
        let int_to_float = "def main():\n    s = 0\n    for i in range(5):\n        s += 0.5\n    print(s)\n";
        assert!(try_lower_python_numeric_array_main_to_c(int_to_float).is_none());
        let chained_safe = "def main():\n    s = 0\n    for i in range(5):\n        if 0 <= i < 3:\n            s += 1\n    print(s)\n";
        let c_chained = try_lower_python_numeric_array_main_to_c(chained_safe).expect("pure-atom chained range should lower");
        assert!(c_chained.contains("((0 <= i) && (i < 3))"));
        let chained_compound = "def main():\n    s = 0\n    n = 3\n    for i in range(5):\n        if 0 <= i < n + 1:\n            s += 1\n    print(s)\n";
        assert!(try_lower_python_numeric_array_main_to_c(chained_compound).is_none());
        let chained_mid_expr = "def main():\n    s = 0\n    for i in range(5):\n        if 0 <= i + 1 < 3:\n            s += 1\n    print(s)\n";
        assert!(try_lower_python_numeric_array_main_to_c(chained_mid_expr).is_none());
        let raw_float_print = "def main():\n    s = 0.0\n    for i in range(5):\n        s += 0.5\n    print(s)\n";
        assert!(try_lower_python_numeric_array_main_to_c(raw_float_print).is_none());

        // arr-sum, matmul (flattened 2D list comp + [0.0]*N + sum), sieve (bytearray + slice + .count(1)), sci-notation
        let arr_sum = "def main():\n    xs = list(range(10))\n    s = 0\n    for _ in range(2):\n        s += sum(x * 2 + 1 for x in xs)\n    print(s)\n";
        let c_arr = try_lower_python_numeric_array_main_to_c(arr_sum).expect("arr-sum should lower");
        assert!(c_arr.contains("xs[__axon_ri_0] = (int64_t)__axon_ri_0;"));

        let matmul = "def main():\n    N = 4\n    a = [(i + j) * 1e-3 for i in range(N) for j in range(N)]\n    c = [0.0] * (N * N)\n    for i in range(N):\n        for j in range(N):\n            c[i * N + j] = a[i * N + j]\n    print(int(sum(c) * 1000.0))\n";
        let c_mm = try_lower_python_numeric_array_main_to_c(matmul).expect("matmul should lower");
        assert!(c_mm.contains("double *a = (double *)calloc("));
        assert!(c_mm.contains("__axon_sum_c"));

        let sieve = "def main():\n    N = 20\n    flags = bytearray([1]) * N\n    flags[0] = flags[1] = 0\n    for p in range(2, 5):\n        if flags[p]:\n            flags[p * p::p] = bytes(len(range(p * p, N, p)))\n    print(flags.count(1))\n";
        let c_sv = try_lower_python_numeric_array_main_to_c(sieve).expect("sieve should lower");
        assert!(c_sv.contains("uint8_t *flags"));
        assert!(c_sv.contains("__axon_cnt"));

        // Safety checks: duplicate array decl, float write to int array, ident `v1e2` not treated as float
        let dup_arr = "def main():\n    xs = list(range(5))\n    xs = list(range(5))\n    for i in range(5):\n        xs[i] = i\n    print(0)\n";
        assert!(try_lower_python_numeric_array_main_to_c(dup_arr).is_none());
        let float_to_int_arr = "def main():\n    xs = list(range(5))\n    for i in range(5):\n        xs[i] = 1.5\n    print(0)\n";
        assert!(try_lower_python_numeric_array_main_to_c(float_to_int_arr).is_none());
        assert!(!expr_looks_float("v1e2 + x0e1", &BTreeSet::new(), &BTreeSet::new()));
        assert!(expr_looks_float("1e-3 + 2", &BTreeSet::new(), &BTreeSet::new()));

        // qsort-style void list[int] helper + dynamic list append + for-in-list + negative print index
        let qsort_like = r#"
N = 100
def quicksort(a: list[int], lo: int, hi: int) -> None:
    """Lomuto partition."""
    if lo >= hi:
        return
    mid = (lo + hi) // 2
    a[mid], a[hi] = a[hi], a[mid]
    pivot = a[hi]
    i = lo
    for j in range(lo, hi):
        if a[j] < pivot:
            a[i], a[j] = a[j], a[i]
            i += 1
    a[i], a[hi] = a[hi], a[i]
    quicksort(a, lo, i - 1)
    quicksort(a, i + 1, hi)

def main() -> None:
    a = []
    x = 1
    for _ in range(N):
        x = (x * 48271) % 2147483647
        a.append(x)
    quicksort(a, 0, N - 1)
    cs = 0
    for v in a:
        cs = (cs * 31 + v) % 1000000007
    print(a[0], a[-1], cs)
"#;
        let c_qs = try_lower_python_numeric_array_main_to_c(qsort_like).expect("qsort should lower natively");
        assert!(c_qs.contains("static int quicksort(int64_t * restrict a, size_t __axon_len_a, int64_t lo, int64_t hi)"));
        assert!(c_qs.contains("if (quicksort(a, __axon_len_a, (int64_t)(0), (int64_t)(N - 1))) return 1;"));

        // fib-recursive pure typed integer helper fast path (zero libpython) + fail-closed paren/keyword guards
        let fib_py = "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n\ndef main() -> None:\n    print(fib(32))\n";
        let c_fib = try_lower_python_numeric_array_main_to_c(fib_py).expect("fib-recursive should lower natively");
        assert!(c_fib.contains("static int64_t fib(int64_t n)"));
        assert!(c_fib.contains("fib((int64_t)(32))"));

        let bad_parens = "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n\ndef main() -> None:\n    print(fib(1) + fib(2))\n";
        assert!(try_lower_python_numeric_array_main_to_c(bad_parens).is_none());
        let bad_c_kw = "def exit(n: int) -> int:\n    return n + 1\n\ndef main() -> None:\n    print(exit(5))\n";
        assert!(try_lower_python_numeric_array_main_to_c(bad_c_kw).is_none());
    }

    #[test]
    fn test_lower_ts_numeric_compute_to_c_and_fail_closed() {
        let ts_sieve = r#"
const LIMIT = 100;
function main(): void {
  const flags = new Uint8Array(LIMIT + 1).fill(1);
  flags[0] = 0;
  flags[1] = 0;
  for (let i = 2; i * i <= LIMIT; i++) {
    if (flags[i]) {
      for (let j = i * i; j <= LIMIT; j += i) flags[j] = 0;
    }
  }
  let count = 0;
  for (let k = 0; k <= LIMIT; k++) count += flags[k];
  console.log(String(count));
}
main();
"#;
        let c = try_lower_ts_numeric_compute_to_c(ts_sieve).expect("ts sieve should lower natively");
        assert!(c.contains("uint8_t *flags"));
        assert!(c.contains("free(flags);"));
        // Wave 27B hoisted fast path + checked fallback.
        assert!(c.contains("INT64_MAX - __ax_step"), "fast path missing: {c}");
        assert!(c.contains("flags[j] = (0)"), "unchecked fast store missing: {c}");
        assert!(c.contains("count += (int64_t)flags[k]"), "unchecked fast accum missing: {c}");
        assert!(c.contains("__ax_i < 0"), "checked fallback missing: {c}");

        // Dynamic/async TS, bitwise ops, float->int truncation, and block comments must fail closed to Node/Bun
        let async_ts = "async function main() { const r = await fetch('http://x'); for (let i = 0; i < 3; i++) console.log(r); }\nmain();\n";
        assert!(try_lower_ts_numeric_compute_to_c(async_ts).is_none());
        let bitwise_ts = "function main(): void {\n  let s = 0;\n  for (let i = 0; i < 5; i++) { s = (s | i); }\n  console.log(String(s));\n}\nmain();\n";
        assert!(try_lower_ts_numeric_compute_to_c(bitwise_ts).is_none());
        let float_trunc_ts = "function main(): void {\n  let s = 0;\n  for (let i = 0; i < 5; i++) { s += 0.5; }\n  console.log(String(s));\n}\nmain();\n";
        assert!(try_lower_ts_numeric_compute_to_c(float_trunc_ts).is_none());
        let float_step_ts = "function main(): void {\n  let s = 0;\n  for (let i = 0; i < 5; i += 0.5) { s += i; }\n  console.log(String(s));\n}\nmain();\n";
        assert!(try_lower_ts_numeric_compute_to_c(float_step_ts).is_none());
        let reduce_shadow_ts = "function main(): void {\n  const xs = Array.from({ length: 4 }, (_, i) => i);\n  let total = 0;\n  total += xs.reduce((s, total) => s + total, 0);\n  console.log(String(total));\n}\nmain();\n";
        assert!(try_lower_ts_numeric_compute_to_c(reduce_shadow_ts).is_none());

        // TS qsort with void Float64Array helpers and spaced template interpolation `${a[N - 1]}`
        let ts_qsort = r#"
const N = 100;
function swap(a: Float64Array, i: number, j: number): void {
  const t = a[i];
  a[i] = a[j];
  a[j] = t;
}
function quicksort(a: Float64Array, lo: number, hi: number): void {
  if (lo >= hi) return;
  swap(a, Math.floor((lo + hi) / 2), hi);
  const pivot = a[hi];
  let i = lo;
  for (let j = lo; j < hi; j++) {
    if (a[j] < pivot) {
      swap(a, i, j);
      i++;
    }
  }
  swap(a, i, hi);
  quicksort(a, lo, i - 1);
  quicksort(a, i + 1, hi);
}
function main(): void {
  const a = new Float64Array(N);
  let x = 1;
  for (let i = 0; i < N; i++) {
    x = (x * 48271) % 2147483647;
    a[i] = x;
  }
  quicksort(a, 0, N - 1);
  let cs = 0;
  for (let i = 0; i < N; i++) cs = (cs * 31 + a[i]) % 1000000007;
  console.log(`${a[0]} ${a[N - 1]} ${cs}`);
}
main();
"#;
        let c_qs = try_lower_ts_numeric_compute_to_c(ts_qsort).expect("ts qsort should lower natively");
        assert!(c_qs.contains("static inline int swap(double * restrict a, size_t __axon_len_a, int64_t i, int64_t j)"));
        assert!(c_qs.contains("static int quicksort(double * restrict a, size_t __axon_len_a, int64_t lo, int64_t hi)"));
        assert!(c_qs.contains("__axon_ts_rd_f64(a, __axon_len_a, (int64_t)(N - 1), &__axon_err)"));
        assert!(c_qs.contains("__axon_unchecked_swap(a, i, j);"));
        assert!(c_qs.contains(">> 1"));
        assert!(c_qs.contains("printf(\"%lld %lld %lld\\n\""));
    }

    #[test]
    fn test_ts_opt_soundness_guards() {
        // 1. Precedence & float-var guards in rewrite_ts_floor_div2
        let mut ints = BTreeSet::new();
        ints.insert("lo".to_string());
        ints.insert("hi".to_string());
        assert_eq!(
            rewrite_ts_floor_div2("Math.floor((lo + hi) / 2)", &ints),
            "(((int64_t)((lo + hi))) >> 1)"
        );
        // Must NOT rewrite non-atomic `lo + hi / 2` (precedence bug!)
        assert_eq!(
            rewrite_ts_floor_div2("Math.floor(lo + hi / 2)", &ints),
            "Math.floor(lo + hi / 2)"
        );
        // Must NOT rewrite unknown/float var `x`
        assert_eq!(
            rewrite_ts_floor_div2("Math.floor(x / 2)", &ints),
            "Math.floor(x / 2)"
        );

        // 2. Unchecked leaf helper must NOT be emitted if it indexes `a[i + 1]`
        let ts_oob_leaf = r#"
const N = 16;
function bad_swap(a: Float64Array, i: number, j: number): void {
  const t = a[i + 1];
  a[i] = a[j];
  a[j] = t;
}
function part(a: Float64Array, lo: number, hi: number): void {
  if (lo >= hi) return;
  const pivot = a[hi];
  let i = lo;
  for (let j = lo; j < hi; j++) {
    if (a[j] < pivot) {
      bad_swap(a, i, j);
      i++;
    }
  }
}
function main(): void {
  const a = new Float64Array(N);
  for (let i = 0; i < N; i++) a[i] = i;
  part(a, 0, N - 1);
  console.log(`${a[0]}`);
}
main();
"#;
        let c_oob = try_lower_ts_numeric_compute_to_c(ts_oob_leaf).expect("should still lower safely");
        assert!(!c_oob.contains("__axon_unchecked_bad_swap"));

        // 3. Fast loop path must NOT be emitted if `if_cond` has a secondary array read `a[hi]`
        let ts_sec_read = r#"
const N = 16;
function swap(a: Float64Array, i: number, j: number): void {
  const t = a[i];
  a[i] = a[j];
  a[j] = t;
}
function part2(a: Float64Array, lo: number, hi: number): void {
  if (lo >= hi) return;
  let i = lo;
  for (let j = lo; j < hi; j++) {
    if (a[j] < a[hi]) {
      swap(a, i, j);
      i++;
    }
  }
}
function main(): void {
  const a = new Float64Array(N);
  for (let i = 0; i < N; i++) a[i] = i;
  part2(a, 0, N - 1);
  console.log(`${a[0]}`);
}
main();
"#;
        let c_sec = try_lower_ts_numeric_compute_to_c(ts_sec_read).expect("should still lower safely");
        assert!(!c_sec.contains("__axon_unchecked_swap(a, i, j);"));
    }

    #[test]
    fn test_py_nonneg_mod_and_sieve_soundness() {
        // 1. Immutable list(range(N)) allows branchless unsigned modulo fast-path when m > 0
        let py_ro = r#"
N = 100
def main() -> None:
    xs = list(range(N))
    total = 0
    for rep in range(3):
        m = rep + 7
        total += sum(x % m for x in xs)
    print(total)
"#;
        let c_ro = try_lower_python_numeric_array_main_to_c(py_ro).expect("ro arr-sum should lower");
        assert!(c_ro.contains("(uint64_t)xs["));
        assert!(c_ro.contains("__axon_mod(")); // m <= 0 fallback preserved

        // 2. Mutated list(range(N)) (xs[0] = -5) MUST NOT emit unsigned modulo cast
        let py_mut = r#"
N = 100
def main() -> None:
    xs = list(range(N))
    xs[0] = -5
    total = 0
    m = 7
    total += sum(x % m for x in xs)
    print(total)
"#;
        let c_mut = try_lower_python_numeric_array_main_to_c(py_mut).expect("mutated arr-sum should lower");
        assert!(!c_mut.contains("(uint64_t)xs["));

        // 3. Escaped via no-space helper call foo(1,xs) MUST NOT emit unsigned modulo cast
        let py_esc = r#"
N = 100
def touch(k: int, arr: list[int]) -> None:
    arr[0] = -k
def main() -> None:
    xs = list(range(N))
    touch(1,xs)
    total = 0
    m = 7
    total += sum(x % m for x in xs)
    print(total)
"#;
        if let Some(c_esc) = try_lower_python_numeric_array_main_to_c(py_esc) {
            assert!(!c_esc.contains("(uint64_t)xs["));
        }

        // 4. Appended negative value MUST NOT emit unsigned modulo cast
        let py_app = r#"
N = 100
def main() -> None:
    xs = list(range(N))
    xs.append(-3)
    total = 0
    m = 7
    total += sum(x % m for x in xs)
    print(total)
"#;
        let c_app = try_lower_python_numeric_array_main_to_c(py_app).expect("appended arr-sum should lower");
        assert!(!c_app.contains("(uint64_t)xs["));

        // 5. Sieve slice zero-fill hoists SIZE_MAX overflow check out of inner loop
        let py_sieve = r#"
LIMIT = 1000
def main() -> None:
    flags = bytearray([1]) * (LIMIT + 1)
    flags[0] = flags[1] = 0
    i = 2
    while i * i <= LIMIT:
        if flags[i]:
            start = i * i
            flags[start::i] = bytes(len(range(start, LIMIT + 1, i)))
        i += 1
    print(flags.count(1))
"#;
        let c_sieve = try_lower_python_numeric_array_main_to_c(py_sieve).expect("sieve should lower");
        assert!(c_sieve.contains("SIZE_MAX -"));
    }

    #[test]
    fn test_py_qsort_loop_versioning_and_floordiv2_soundness() {
        // 1. Positive: standard Lomuto partition emits loop-versioned fast path + floordiv2
        let py_qs = r#"
N = 16
def quicksort(a: list[int], lo: int, hi: int) -> None:
    if lo >= hi:
        return
    mid = (lo + hi) // 2
    a[mid], a[hi] = a[hi], a[mid]
    pivot = a[hi]
    i = lo
    for j in range(lo, hi):
        if a[j] < pivot:
            a[i], a[j] = a[j], a[i]
            i += 1
    a[i], a[hi] = a[hi], a[i]
    quicksort(a, lo, i - 1)
    quicksort(a, i + 1, hi)
def main() -> None:
    a = list(range(N))
    quicksort(a, 0, N - 1)
    cs = 0
    for v in a:
        cs += v
    print(a[0], cs)
"#;
        let c_qs = try_lower_python_numeric_array_main_to_c(py_qs).expect("qsort should lower");
        assert!(c_qs.contains("if (b == 2)"));
        assert!(c_qs.contains("&& (size_t)hi <= __axon_len_a && i == lo)"));
        assert!(c_qs.contains("if (a[j] < pivot)"));

        // 2. Negative: secondary array read `a[hi]` in if-condition MUST NOT use fast path
        let py_sec = r#"
N = 16
def part(a: list[int], lo: int, hi: int) -> None:
    if lo >= hi:
        return
    i = lo
    for j in range(lo, hi):
        if a[j] < a[hi]:
            a[i], a[j] = a[j], a[i]
            i += 1
def main() -> None:
    a = list(range(N))
    part(a, 0, N - 1)
    cs = 0
    for v in a:
        cs += v
    print(a[0], cs)
"#;
        let c_sec = try_lower_python_numeric_array_main_to_c(py_sec).expect("secondary-read should still lower");
        assert!(!c_sec.contains("&& (size_t)hi <= __axon_len_a && i == lo)"));

        // 3. Negative: mutating `lo` after `i = lo` breaks alias and MUST NOT use fast path
        let py_alias_break = r#"
N = 16
def part2(a: list[int], lo: int, hi: int) -> None:
    if lo >= hi:
        return
    pivot = a[hi]
    i = lo
    lo += 1
    for j in range(lo, hi):
        if a[j] < pivot:
            a[i], a[j] = a[j], a[i]
            i += 1
def main() -> None:
    a = list(range(N))
    part2(a, 0, N - 1)
    cs = 0
    for v in a:
        cs += v
    print(a[0], cs)
"#;
        let c_brk = try_lower_python_numeric_array_main_to_c(py_alias_break).expect("broken-alias should lower");
        assert!(!c_brk.contains("&& (size_t)hi <= __axon_len_a && i == lo)"));
    }

    #[test]
    fn test_py_binary_add_tailrec_peel_soundness() {
        // Positive: fib-like binary additive self-recursion emits peeled tail-accumulator loop
        let py_fib = "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\ndef main() -> None:\n    print(fib(32))\n";
        let c_fib = try_lower_python_numeric_array_main_to_c(py_fib).expect("fib should lower");
        assert!(c_fib.contains("uint64_t __axon_acc = 0;"));
        assert!(c_fib.contains("while (n >= 2LL)"));

        // Negative: subtraction `f(n - 1) - f(n - 2)` is NOT associative; must NOT peel
        let py_sub = "def f(n: int) -> int:\n    return n if n < 2 else f(n - 1) - f(n - 2)\ndef main() -> None:\n    print(f(10))\n";
        let c_sub = try_lower_python_numeric_array_main_to_c(py_sub).expect("sub should still lower");
        assert!(!c_sub.contains("__axon_acc"));
    }

    #[test]
    fn test_py_numeric_compute_wave_c_constructs() {
        // 1. Ternary + bitshift `>>` + `bytearray(N)` + `while True`/`break` + f-string print
        let py_varint = r#"
N = 32
def main():
    src = [0] * N
    buf = bytearray(N * 6)
    for i in range(N):
        r = i & 3
        span = 127 if r == 0 else (16383 if r == 1 else 500000)
        src[i] = span - i
    pos = 0
    for v in src:
        u = v * 2 if v >= 0 else (-v * 2 - 1)
        while u >= 128:
            buf[pos] = (u & 127) | 128
            pos += 1
            u >>= 7
        buf[pos] = u
        pos += 1
    rpos = 0
    cs = 0
    for want in src:
        u = 0
        mult = 1
        while True:
            b = buf[rpos]
            rpos += 1
            if b < 128:
                u += b * mult
                break
            u += (b - 128) * mult
            mult *= 128
        dec = (u >> 1) if (u & 1) == 0 else -((u + 1) >> 1)
        cs += dec
    print(f"{pos} {cs}")
if __name__ == "__main__":
    main()
"#;
        let c_vi = try_lower_python_numeric_array_main_to_c(py_varint).expect("varint should lower");
        assert!(c_vi.contains("printf(\"%lld %lld\\n\""));
        assert!(c_vi.contains("while (1)"));

        // 2. Integer 1D list comp + untyped list[int] helper + module const visible in helper
        let py_mix = r#"
M31 = 2147483647
def mix2(s, a, b, mx):
    sa = (s[a] + s[b] + mx) % M31
    sb = (s[b] * 3 + sa) % M31
    s[a], s[b] = sa, sb
def main():
    s = [((i + 1) * 7) % M31 for i in range(4)]
    for blk in range(10):
        mix2(s, 0, 1, blk)
    print(f"{s[0]} {s[1]}")
if __name__ == "__main__":
    main()
"#;
        let c_mx = try_lower_python_numeric_array_main_to_c(py_mix).expect("mix should lower");
        assert!(c_mx.contains("static const int64_t M31 = 2147483647LL;"));

        // 3. Chained 3-target assign + loop-reallocated int array + `continue`
        let py_chain = r#"
N = 16
def main():
    a = b = c = 0
    for s in range(2):
        dist = [999] * N
        dist[0] = s
        for i in range(N):
            if i == 3:
                continue
            a += dist[i]
    print(f"{a} {b} {c}")
if __name__ == "__main__":
    main()
"#;
        let c_ch = try_lower_python_numeric_array_main_to_c(py_chain).expect("chain/loop-arr should lower");
        assert!(c_ch.contains("continue;"));
        assert!(c_ch.contains("free(dist);"));

        // 4. Tiled byte literal + chained range comparisons (`97 <= c <= 122`) + `elif`
        let py_lex = r#"
BUF_LEN = 64
def main():
    pat = b"let a1 = 42;\n"
    buf = (pat * (BUF_LEN // len(pat) + 1))[:BUF_LEN]
    toks = 0
    i = 0
    while i < BUF_LEN:
        c = buf[i]
        if (97 <= c <= 122) or c == 95:
            toks += 1
        elif 48 <= c <= 57:
            toks += 2
        i += 1
    print(f"{toks}")
if __name__ == "__main__":
    main()
"#;
        let c_lex = try_lower_python_numeric_array_main_to_c(py_lex).expect("lexer should lower");
        assert!(c_lex.contains("((97 <= c) && (c <= 122))"));
        assert!(c_lex.contains("else if"));

        // 5. Recursive integer-returning multi-list helper (`eval_node`)
        let py_ast = r#"
N = 7
MOD = 1000000007
def eval_node(kind, val, lhs, rhs, idx, bias):
    k = kind[idx]
    if k == 0:
        return (val[idx] + bias) % MOD
    a = eval_node(kind, val, lhs, rhs, lhs[idx], bias)
    b = eval_node(kind, val, lhs, rhs, rhs[idx], bias)
    return (a + b) % MOD
def main():
    kind = [0] * N
    val = [1] * N
    lhs = [-1] * N
    rhs = [-1] * N
    kind[0] = 1
    lhs[0] = 1
    rhs[0] = 2
    acc = 0
    for rep in range(3):
        v = eval_node(kind, val, lhs, rhs, 0, rep)
        acc = (acc + v) % MOD
    print(acc)
if __name__ == "__main__":
    main()
"#;
        let c_ast = try_lower_python_numeric_array_main_to_c(py_ast).expect("ast-eval should lower");
        assert!(c_ast.contains("static int64_t eval_node("));

        // Nested self-indexing `a[a[idx]]` inside int-returning helper must wrap BOTH reads in __axon_read_i64
        let py_nested_idx = r#"
def hop(a, idx):
    return a[a[idx]]
def main():
    a = [1] * 4
    s = 0
    for i in range(2):
        v = hop(a, i)
        s += v
    print(s)
"#;
        let c_nested = try_lower_python_numeric_array_main_to_c(py_nested_idx).expect("nested self-index should lower");
        let hop_fn_c = c_nested.rsplit("static int64_t hop(").next().unwrap().split("int main(void)").next().unwrap();
        assert!(hop_fn_c.contains("__axon_read_i64(a, __axon_len_a, (__axon_read_i64(a, __axon_len_a, (idx), __axon_err)), __axon_err)"));
        assert!(!hop_fn_c.contains("a["));
        assert!(hop_fn_c.contains("__axon_depth > 1000"));
    }

    #[test]
    fn test_ts_numeric_compute_wave3_constructs() {
        // 1. blake3-hash shape: hoisted consts + Float64Array helper + `& 15` pow2 mask + template log
        let ts_blake3 = r#"
const M31 = 2147483647;
const MOD = 1000000007;
function mix4(s: Float64Array, a: number, b: number, c: number, d: number, mx: number, my: number): void {
  s[a] = (s[a] + s[b] + mx) % M31;
  s[d] = (s[d] * 3 + s[a] + 17) % M31;
}
function main(): void {
  const s = new Float64Array(16);
  for (let i = 0; i < 16; i++) s[i] = ((i + 1) * 26544357) % M31;
  let cs = 0;
  for (let blk = 0; blk < 4; blk++) {
    mix4(s, 0, 4, 8, 12, blk + 1, blk + 2);
    cs = (cs * 31 + s[blk & 15]) % MOD;
  }
  console.log(`${s[0]} ${s[7]} ${cs}`);
}
main();
"#;
        let c_b3 = try_lower_ts_numeric_compute_to_c(ts_blake3).expect("blake3 TS should lower");
        assert!(c_b3.contains("static const int64_t M31 = 2147483647LL;"));
        assert!(c_b3.contains("static inline int mix4(int64_t * restrict s,"));
        assert!(c_b3.contains("int64_t *s = (int64_t *)calloc("));
        let mix4_body = c_b3.split("static inline int mix4(").nth(1).unwrap().split("int main(void)").next().unwrap();
        assert!(!mix4_body.contains("__axon_ts_f64_to_i64"), "promoted mix4 must avoid f64->i64 round-trips");

        // 2. async-pipeline shape: multi-var let, multi-stmt `;`, single-line if-block, `--`, sibling scope re-decl
        //    Also verify unpromoted Float64Array (with float literal) stays double * and uses __axon_ts_f64_to_i64 on `%`.
        let ts_pipe = r#"
const CAP = 16;
const MOD = 1000000007;
function main(): void {
  const q1 = new Float64Array(CAP);
  const q2 = new Float64Array(CAP);
  let h1 = 0, t1 = 0, c1 = 0, h2 = 0, t2 = 0, c2 = 0, produced = 0;
  let x = 1, accepted = 0, cs = 0;
  while (produced < 10 || c1 > 0 || c2 > 0) {
    let step = 0;
    while (produced < 10 && c1 < CAP && step < 4) {
      x = (x * 48271) % 2147483647;
      q1[t1] = x; t1 = (t1 + 1) % CAP; c1++; produced++; step++;
    }
    step = 0;
    while (c1 > 0 && c2 < CAP && step < 4) {
      const v = q1[h1]; h1 = (h1 + 1) % CAP; c1--; step++;
      const u = (v * 7 + 13) % 1000003;
      if (u % 3 !== 0) { q2[t2] = u; t2 = (t2 + 1) % CAP; c2++; }
    }
    step = 0;
    while (c2 > 0 && step < 4) {
      const u = q2[h2]; h2 = (h2 + 1) % CAP; c2--; step++;
      accepted++;
      cs = (cs * 31 + u) % MOD;
    }
  }
  console.log(`${accepted} ${cs}`);
}
main();
"#;
        let c_pipe = try_lower_ts_numeric_compute_to_c(ts_pipe).expect("async-pipeline TS should lower");
        assert!(c_pipe.contains("int64_t *q1 = (int64_t *)calloc("));
        assert!(c_pipe.contains("c1--;"));

        let ts_float_mod = r#"
const CAP = 4;
function main(): void {
  const q = new Float64Array(CAP);
  let acc = 0;
  for (let i = 0; i < CAP; i++) {
    q[i] = i + 0.0;
    const v = q[i];
    const u = (v * 7 + 13) % 1000003;
    acc = (acc + u) % 1000003;
  }
  console.log(acc);
}
main();
"#;
        let c_fmod = try_lower_ts_numeric_compute_to_c(ts_float_mod).expect("float-mod TS should lower");
        assert!(c_fmod.contains("double *q = (double *)calloc("));
        assert!(c_fmod.contains("__axon_ts_f64_to_i64(v, &__axon_err)"));

        // 3. ast-eval shape: Int32Array + .fill(-1) + recursive Int32Array helper + bare console.log(acc)
        let ts_ast = r#"
const N = 7;
const MOD = 1000000007;
function evalNode(
  kind: Int32Array,
  val: Int32Array,
  lhs: Int32Array,
  rhs: Int32Array,
  idx: number,
  bias: number,
): number {
  const k = kind[idx];
  if (k === 0) return (val[idx] + bias) % MOD;
  const a = evalNode(kind, val, lhs, rhs, lhs[idx], bias);
  const b = evalNode(kind, val, lhs, rhs, rhs[idx], bias);
  return (a + b) % MOD;
}
function main(): void {
  const kind = new Int32Array(N);
  const val = new Int32Array(N);
  const lhs = new Int32Array(N).fill(-1);
  const rhs = new Int32Array(N).fill(-1);
  for (let i = 0; i < N; i++) {
    if (2 * i + 2 >= N) {
      kind[i] = 0;
      val[i] = i + 1;
    } else {
      kind[i] = 1;
      lhs[i] = 2 * i + 1;
      rhs[i] = 2 * i + 2;
    }
  }
  let acc = 0;
  for (let rep = 0; rep < 3; rep++) {
    const v = evalNode(kind, val, lhs, rhs, 0, rep);
    acc = (acc * 31 + v) % MOD;
  }
  console.log(acc);
}
main();
"#;
        let c_ast = try_lower_ts_numeric_compute_to_c(ts_ast).expect("ast-eval TS should lower");
        assert!(c_ast.contains("static int64_t evalNode("));
        assert!(c_ast.contains("__axon_depth > 1000"));
        assert!(c_ast.contains("int32_t *lhs"));

        // 4. varint-codec / dijkstra-heap / lexer-scanner Wave 5 shapes
        let ts_lex = r#"
const BUF_LEN = 32;
const MOD = 1000000007;
function isAlpha(c: number): boolean { return (c >= 97 && c <= 122) || c === 95; }
function isDigit(c: number): boolean { return c >= 48 && c <= 57; }
function main(): void {
  const pat = new TextEncoder().encode("let a = 1; # c\n");
  const buf = new Uint8Array(BUF_LEN);
  for (let i = 0; i < BUF_LEN; i++) buf[i] = pat[i % pat.length];
  let toks = 0, cs = 0;
  let i = 0;
  while (i < BUF_LEN) {
    const c = buf[i];
    if (c === 32 || c === 10) {
      i++;
    } else if (c === 35) {
      let ln = 0;
      while (i < BUF_LEN && buf[i] !== 10) { i++; ln++; }
      toks++; cs = (cs * 31 + ln) % MOD;
    } else if (isAlpha(c)) {
      while (i < BUF_LEN && (isAlpha(buf[i]) || isDigit(buf[i]))) { i++; }
      toks++;
    } else {
      toks++; i++;
    }
  }
  console.log(`${toks} ${cs}`);
}
main();
"#;
        let c_lex = try_lower_ts_numeric_compute_to_c(ts_lex).expect("lexer-scanner TS should lower");
        assert!(c_lex.contains("static inline int isAlpha(int64_t c)"));
        assert!(c_lex.contains("static const uint8_t pat[15]"));
        assert!(!c_lex.contains("free(pat);"));

        let ts_varint = r#"
const N = 8;
const MOD = 1000000007;
function main(): void {
  const src = new Int32Array(N);
  const buf = new Uint8Array(N * 6);
  for (let i = 0; i < N; i++) src[i] = i * 3 - 5;
  let pos = 0;
  for (let i = 0; i < N; i++) {
    const v = src[i];
    let u = v >= 0 ? v * 2 : -v * 2 - 1;
    while (u >= 128) { buf[pos++] = (u % 128) + 128; u = Math.floor(u / 128); }
    buf[pos++] = u;
  }
  let rpos = 0, mismatches = 0;
  for (let i = 0; i < N; i++) {
    let u = 0, mult = 1;
    for (;;) {
      const b = buf[rpos++];
      if (b < 128) { u += b * mult; break; }
      u += (b - 128) * mult;
      mult *= 128;
    }
    const dec = u % 2 === 0 ? u / 2 : -(u + 1) / 2;
    if (dec !== src[i]) mismatches++;
  }
  console.log(`${pos} ${mismatches}`);
}
main();
"#;
        let c_vi = try_lower_ts_numeric_compute_to_c(ts_varint).expect("varint-codec TS should lower");
        assert!(c_vi.contains("for (;;) {"));
        assert!(c_vi.contains("break;"));

        // 5. Non-decimal literal (0x) must NOT promote Float64Array -> int64_t*
        let ts_hex = r#"
const CAP = 4;
function main(): void {
  const q = new Float64Array(CAP);
  let acc = 0;
  for (let i = 0; i < CAP; i++) {
    q[i] = (i + 0x10) % 1000003;
    acc = (acc + q[i]) % 1000003;
  }
  console.log(acc);
}
main();
"#;
        let c_hex = try_lower_ts_numeric_compute_to_c(ts_hex).expect("hex TS should lower safely");
        assert!(c_hex.contains("double *q = (double *)calloc("));

        // 6. hashmap-churn (TS & Python): dependent const, 1-arg number helper, inner rehash arrays + pointer move, 6-arg print
        let ts_hm = r#"
const CAP = 16;
const MASK = CAP - 1;
const MOD = 1_000_000_007;
function hashSlot(key: number): number {
  return (key * 2654435761) % CAP;
}
function main(): void {
  let state = new Uint8Array(CAP);
  let keys = new Float64Array(CAP);
  let vals = new Float64Array(CAP);
  let size = 0, tombstones = 0, hits = 0, deletes = 0, rehashes = 0, lookupCs = 0;
  for (let step = 0; step < 8; step++) {
    let slot = hashSlot(step);
    if (size + tombstones >= 4) {
      const nstate = new Uint8Array(CAP);
      const nkeys = new Float64Array(CAP);
      const nvals = new Float64Array(CAP);
      for (let i = 0; i < CAP; i++) {
        if (state[i] === 1) {
          let s = hashSlot(keys[i]);
          while (nstate[s] === 1) s = (s + 1) & MASK;
          nstate[s] = 1; nkeys[s] = keys[i]; nvals[s] = vals[i];
        }
      }
      state = nstate; keys = nkeys; vals = nvals;
      tombstones = 0; rehashes++;
    }
    state[slot] = 1; keys[slot] = step; vals[slot] = step + 1; size++;
  }
  console.log(`${size} ${hits} ${deletes} ${rehashes} ${lookupCs} ${tombstones}`);
}
main();
"#;
        let c_ts_hm = try_lower_ts_numeric_compute_to_c(ts_hm).expect("hashmap-churn TS should lower");
        assert!(c_ts_hm.contains("static const int64_t MASK = 15LL;"));
        assert!(c_ts_hm.contains("static inline int64_t hashSlot(int64_t key)"));
        assert!(c_ts_hm.contains("int64_t *keys = (int64_t *)calloc("));
        assert!(c_ts_hm.contains("free(state); state = nstate;"));

        let py_hm = r#"
CAP = 16
MASK = CAP - 1
MOD = 1_000_000_007

def main() -> None:
    state = bytearray(CAP)
    keys = [0] * CAP
    vals = [0] * CAP
    size = 0
    tombstones = 0
    hits = 0
    deletes = 0
    rehashes = 0
    lookup_cs = 0
    for step in range(8):
        slot = (step * 2654435761) & MASK
        if size + tombstones >= 4:
            nstate = bytearray(CAP)
            nkeys = [0] * CAP
            nvals = [0] * CAP
            for i in range(CAP):
                if state[i] == 1:
                    s = (keys[i] * 2654435761) & MASK
                    while nstate[s] == 1:
                        s = (s + 1) & MASK
                    nstate[s] = 1
                    nkeys[s] = keys[i]
                    nvals[s] = vals[i]
            state = nstate
            keys = nkeys
            vals = nvals
            tombstones = 0
            rehashes += 1
        state[slot] = 1
        keys[slot] = step
        vals[slot] = step + 1
        size += 1
    print(size, hits, deletes, rehashes, lookup_cs, tombstones)

if __name__ == "__main__":
    main()
"#;
        let c_py_hm = try_lower_python_numeric_array_main_to_c(py_hm).expect("hashmap-churn Python should lower");
        assert!(c_py_hm.contains("static const int64_t MASK = 15LL;"));
        assert!(c_py_hm.contains("free(state); state = nstate;"));
        assert!(c_py_hm.contains("free(keys); keys = nkeys;"));
    }
}
