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

        match parse_python(&name, &block) {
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
