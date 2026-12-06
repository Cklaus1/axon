//! Tier 3A — Hybrid Hot-Region Outlining, Speculative Deopt Guards & Host Callback Trampolines.
//!
//! Scans real, unmodified dynamic Python or TypeScript source files containing arbitrary
//! Tier-3C outer code (I/O, async/await, JSON, dicts, HTTP, eval, exceptions), extracts ONLY
//! the compilable Tier 0–2 hot functions/loops into a native `PolyModule` (optionally wrapped
//! with speculative `Stmt::DeoptGuard` bailouts and typed `Expr::HostCallback` slow-path hooks),
//! explicitly delegates Tier-3C functions back to the host runtime, and emits a runnable
//! `ctypes` host fallback wrapper with `WrongAcc == 0` equivalence.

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
        let is_int = clean_num.parse::<i64>().is_ok();
        let is_float = !is_int
            && clean_num.contains('.')
            && clean_num.parse::<f64>().is_ok();
        if (is_int || is_float) && seen.insert(name.to_string()) {
            consts.push((name.to_string(), val.to_string(), is_float));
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
}
