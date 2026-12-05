//! Tier 3B — Closed-World Monomorphized Generics, Non-Escaping Closure/Iterator Fusion,
//! Tagged Enums (`switch`), Idiomatic Rust Iterator Lowering, and Stackless State-Machine Generators.
//!
//! 100% static, deterministic, zero-GC, and LLVM `-O3 -flto=full` native.

use std::collections::HashMap;

use crate::error::{PolyglotError, Result};
use crate::ir::{
    BinOp, Expr, MatchArm, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt, StructDef,
    StructField,
};

// ============================================================================
// 1. Closed-World Generic Monomorphization
// ============================================================================

/// A generic scalar+slice function template parameterized by a single type variable `T`.
///
/// Inside the template, `PolyType::I64` (scalar) and `PolyType::SliceI64` / `PolyType::PtrI64`
/// (containers of `T`) act as the generic `T` placeholder and are concretized per instantiation
/// (`i64`, `i32`, `f32`, `f64`), producing specialized zero-overhead functions `<base>__<suffix>`.
#[derive(Debug, Clone)]
pub struct GenericFnTemplate {
    pub base_name: String,
    pub body_builder: fn(elem_ty: PolyType, slice_ty: PolyType) -> PolyFunction,
}

/// Instantiate a closed-world generic function template for each requested concrete element type
/// (`I64`, `I32`, `F32`, `F64`), adding every monomorphized specialization to `module`.
pub fn monomorphize_template(
    module: &mut PolyModule,
    template: &GenericFnTemplate,
    instantiations: &[PolyType],
) -> Result<Vec<String>> {
    let mut names = Vec::with_capacity(instantiations.len());
    for &elem_ty in instantiations {
        let (slice_ty, suffix) = match elem_ty {
            PolyType::I64 => (PolyType::SliceI64, "i64"),
            PolyType::I32 => (PolyType::SliceI32, "i32"),
            PolyType::F32 => (PolyType::SliceF32, "f32"),
            PolyType::F64 => (PolyType::SliceF64, "f64"),
            other => {
                return Err(PolyglotError::TypeError {
                    function: template.base_name.clone(),
                    msg: format!("unsupported monomorphization element type {other:?}"),
                });
            }
        };
        let mut func = (template.body_builder)(elem_ty, slice_ty);
        let spec_name = format!("{}__{suffix}", template.base_name);
        func.name = spec_name.clone();
        module.functions.push(func);
        names.push(spec_name);
    }
    Ok(names)
}

// ============================================================================
// 2. Zero-Allocation Non-Escaping Closure & Iterator Pipeline Fusion
// ============================================================================

/// Source of a fused Tier-3B iterator pipeline.
#[derive(Debug, Clone)]
pub enum IterSource {
    Slice { param_name: String, slice_ty: PolyType },
    Range { start: Expr, end: Expr },
}

/// Intermediate non-escaping closure stage in an iterator pipeline.
#[derive(Debug, Clone)]
pub enum IterStage {
    /// `.filter(|param| pred)` — inlined as `if !pred { continue; }`
    Filter { param: String, pred: Expr },
    /// `.map(|param| expr)` — inlined as SSA variable rebinding
    Map {
        param: String,
        out_ty: PolyType,
        expr: Expr,
    },
    /// `.take(limit)` — inlined as counter check + `break`
    Take { limit: Expr },
}

/// Terminal consumer of a fused iterator pipeline.
#[derive(Debug, Clone)]
pub enum IterTerminal {
    Sum { ret_ty: PolyType },
    Count,
    Fold {
        acc_name: String,
        elem_name: String,
        ret_ty: PolyType,
        init: Expr,
        step: Expr,
    },
    CollectArena {
        arena_param: String,
        vec_ty: PolyType,
        initial_cap: i64,
    },
}

/// Complete Tier-3B iterator pipeline specification that fuses into ONE zero-allocation LLVM loop.
#[derive(Debug, Clone)]
pub struct IteratorPipeline {
    pub fn_name: String,
    pub source: IterSource,
    pub extra_params: Vec<Param>,
    pub stages: Vec<IterStage>,
    pub terminal: IterTerminal,
}

/// Substitute variable references inside an `Expr` (used to inline non-escaping closure bodies).
pub fn subst_expr(expr: &Expr, env: &HashMap<String, Expr>) -> Expr {
    match expr {
        Expr::Var { name } => env.get(name).cloned().unwrap_or_else(|| expr.clone()),
        Expr::BinOp { op, lhs, rhs } => Expr::BinOp {
            op: *op,
            lhs: Box::new(subst_expr(lhs, env)),
            rhs: Box::new(subst_expr(rhs, env)),
        },
        Expr::UnaryOp { op, expr } => Expr::UnaryOp {
            op: *op,
            expr: Box::new(subst_expr(expr, env)),
        },
        Expr::Call { callee, args } => Expr::Call {
            callee: callee.clone(),
            args: args.iter().map(|a| subst_expr(a, env)).collect(),
        },
        Expr::Index { base, index } => Expr::Index {
            base: Box::new(subst_expr(base, env)),
            index: Box::new(subst_expr(index, env)),
        },
        Expr::Cast { expr, target } => Expr::Cast {
            expr: Box::new(subst_expr(expr, env)),
            target: *target,
        },
        Expr::Select {
            cond,
            then_expr,
            else_expr,
        } => Expr::Select {
            cond: Box::new(subst_expr(cond, env)),
            then_expr: Box::new(subst_expr(then_expr, env)),
            else_expr: Box::new(subst_expr(else_expr, env)),
        },
        Expr::Len { expr } => Expr::Len {
            expr: Box::new(subst_expr(expr, env)),
        },
        Expr::Field { base, field } => Expr::Field {
            base: Box::new(subst_expr(base, env)),
            field: field.clone(),
        },
        other => other.clone(),
    }
}

/// Fuse a Tier-3B iterator/closure pipeline into a single tight zero-allocation `PolyFunction`.
pub fn fuse_iterator_pipeline(pipe: &IteratorPipeline) -> Result<PolyFunction> {
    let mut params = Vec::new();
    let (loop_start, loop_end, elem_init_expr, mut cur_elem_ty) = match &pipe.source {
        IterSource::Slice {
            param_name,
            slice_ty,
        } => {
            let elem_ty = slice_ty.elem_type().ok_or_else(|| PolyglotError::TypeError {
                function: pipe.fn_name.clone(),
                msg: format!("iterator source must be slice, got {slice_ty:?}"),
            })?;
            params.push(Param {
                name: param_name.clone(),
                ty: *slice_ty,
                noalias: false,
            });
            (
                Expr::int(0),
                Expr::Len {
                    expr: Box::new(Expr::var(param_name)),
                },
                Expr::Index {
                    base: Box::new(Expr::var(param_name)),
                    index: Box::new(Expr::var("__iter_i")),
                },
                elem_ty,
            )
        }
        IterSource::Range { start, end } => (
            start.clone(),
            end.clone(),
            Expr::var("__iter_i"),
            PolyType::I64,
        ),
    };
    params.extend(pipe.extra_params.iter().cloned());

    let mut pre_stmts = Vec::new();
    let mut loop_body = Vec::new();

    // Initialize accumulator / collector before loop
    let (ret_type, final_return_expr) = match &pipe.terminal {
        IterTerminal::Sum { ret_ty } => {
            let zero = if ret_ty.is_float() {
                Expr::Cast {
                    expr: Box::new(Expr::float(0.0)),
                    target: *ret_ty,
                }
            } else {
                Expr::Cast {
                    expr: Box::new(Expr::int(0)),
                    target: *ret_ty,
                }
            };
            pre_stmts.push(Stmt::VarDecl {
                name: "__iter_acc".into(),
                ty: Some(*ret_ty),
                init: zero,
            });
            (*ret_ty, Expr::var("__iter_acc"))
        }
        IterTerminal::Count => {
            pre_stmts.push(Stmt::VarDecl {
                name: "__iter_acc".into(),
                ty: Some(PolyType::I64),
                init: Expr::int(0),
            });
            (PolyType::I64, Expr::var("__iter_acc"))
        }
        IterTerminal::Fold {
            ret_ty, init, ..
        } => {
            pre_stmts.push(Stmt::VarDecl {
                name: "__iter_acc".into(),
                ty: Some(*ret_ty),
                init: init.clone(),
            });
            (*ret_ty, Expr::var("__iter_acc"))
        }
        IterTerminal::CollectArena {
            arena_param,
            vec_ty,
            initial_cap,
        } => {
            if !params.iter().any(|p| p.name == *arena_param) {
                params.push(Param {
                    name: arena_param.clone(),
                    ty: PolyType::PtrArena,
                    noalias: true,
                });
            }
            pre_stmts.push(Stmt::VarDecl {
                name: "__iter_vec".into(),
                ty: Some(*vec_ty),
                init: Expr::ArenaVecNew {
                    arena: Box::new(Expr::var(arena_param)),
                    initial_cap: Box::new(Expr::int(*initial_cap)),
                    vec_ty: *vec_ty,
                },
            });
            let slice_ret_ty = match vec_ty {
                PolyType::ArenaVecI64 => PolyType::SliceI64,
                PolyType::ArenaVecF64 => PolyType::SliceF64,
                PolyType::ArenaVecF32 => PolyType::SliceF32,
                PolyType::ArenaVecU8 => PolyType::SliceU8,
                _ => PolyType::SliceI64,
            };
            (
                slice_ret_ty,
                Expr::SliceMake {
                    ptr: Box::new(Expr::var("__iter_vec")),
                    len: Box::new(Expr::Len {
                        expr: Box::new(Expr::var("__iter_vec")),
                    }),
                    slice_ty: slice_ret_ty,
                },
            )
        }
    };

    // Load current item
    let mut cur_var = "__iter_v0".to_string();
    loop_body.push(Stmt::VarDecl {
        name: cur_var.clone(),
        ty: Some(cur_elem_ty),
        init: elem_init_expr,
    });

    let mut stage_idx = 0usize;
    for stage in &pipe.stages {
        stage_idx += 1;
        match stage {
            IterStage::Filter { param, pred } => {
                let mut env = HashMap::new();
                env.insert(param.clone(), Expr::var(&cur_var));
                let cond = subst_expr(pred, &env);
                loop_body.push(Stmt::If {
                    cond: Expr::unary(crate::ir::UnaryOp::Not, cond),
                    then_body: vec![Stmt::Continue],
                    else_body: vec![],
                });
            }
            IterStage::Map {
                param,
                out_ty,
                expr,
            } => {
                let mut env = HashMap::new();
                env.insert(param.clone(), Expr::var(&cur_var));
                let mapped = subst_expr(expr, &env);
                let next_var = format!("__iter_v{stage_idx}");
                loop_body.push(Stmt::VarDecl {
                    name: next_var.clone(),
                    ty: Some(*out_ty),
                    init: mapped,
                });
                cur_var = next_var;
                cur_elem_ty = *out_ty;
            }
            IterStage::Take { limit } => {
                let cnt_var = format!("__iter_taken_{stage_idx}");
                pre_stmts.push(Stmt::VarDecl {
                    name: cnt_var.clone(),
                    ty: Some(PolyType::I64),
                    init: Expr::int(0),
                });
                loop_body.push(Stmt::If {
                    cond: Expr::bin(BinOp::Ge, Expr::var(&cnt_var), limit.clone()),
                    then_body: vec![Stmt::Break],
                    else_body: vec![],
                });
                loop_body.push(Stmt::Assign {
                    name: cnt_var.clone(),
                    value: Expr::bin(BinOp::Add, Expr::var(&cnt_var), Expr::int(1)),
                });
            }
        }
    }

    // Emit fused terminal step
    match &pipe.terminal {
        IterTerminal::Sum { ret_ty } => {
            let rhs = if cur_elem_ty == *ret_ty {
                Expr::var(&cur_var)
            } else {
                Expr::Cast {
                    expr: Box::new(Expr::var(&cur_var)),
                    target: *ret_ty,
                }
            };
            loop_body.push(Stmt::Assign {
                name: "__iter_acc".into(),
                value: Expr::bin(BinOp::Add, Expr::var("__iter_acc"), rhs),
            });
        }
        IterTerminal::Count => {
            loop_body.push(Stmt::Assign {
                name: "__iter_acc".into(),
                value: Expr::bin(BinOp::Add, Expr::var("__iter_acc"), Expr::int(1)),
            });
        }
        IterTerminal::Fold {
            acc_name,
            elem_name,
            step,
            ..
        } => {
            let mut env = HashMap::new();
            env.insert(acc_name.clone(), Expr::var("__iter_acc"));
            env.insert(elem_name.clone(), Expr::var(&cur_var));
            let next_acc = subst_expr(step, &env);
            loop_body.push(Stmt::Assign {
                name: "__iter_acc".into(),
                value: next_acc,
            });
        }
        IterTerminal::CollectArena { arena_param, .. } => {
            loop_body.push(Stmt::VecPush {
                vec: "__iter_vec".into(),
                arena: arena_param.clone(),
                value: Expr::var(&cur_var),
            });
        }
    }

    pre_stmts.push(Stmt::ForRange {
        var: "__iter_i".into(),
        start: loop_start,
        end: loop_end,
        step: None,
        body: loop_body,
    });
    pre_stmts.push(Stmt::Return {
        value: Some(final_return_expr),
    });

    Ok(PolyFunction {
        name: pipe.fn_name.clone(),
        source_lang: SourceLang::PolyIr,
        params,
        ret_type,
        noalias: true,
        pure: false,
        fast_math: false,
        gpu_kernel: false,
        body: pre_stmts,
    })
}

// ============================================================================
// 3. Stackless State-Machine Generator Lowering (Zero Heap Frames / Zero GC)
// ============================================================================

/// Specification for a bounded Tier-3B stackless generator:
/// `for cur in start..end { if filter_pred(cur) { yield yield_expr(cur); } }`
#[derive(Debug, Clone)]
pub struct StacklessGeneratorSpec {
    pub gen_name: String,
    pub elem_var: String,
    pub filter_pred: Option<Expr>,
    pub yield_expr: Expr,
}

/// Lower a bounded loop generator into:
///   1. A POD `#[repr(C)]` state struct `<GenName>State { state: i32, cur: i64, end: i64 }`
///   2. An initializer `<gen_name>_init(st: *mut State, start: i64, end: i64)`
///   3. A resumable step function `<gen_name>_next(st: *mut State) -> OptionI64`
///      dispatched via O(1) LLVM `switch i32 %state` (`Stmt::MatchEnum`)!
pub fn lower_stackless_generator(
    module: &mut PolyModule,
    spec: &StacklessGeneratorSpec,
) -> (u32, String, String) {
    let struct_name = format!("{}State", spec.gen_name);
    let struct_id = module.add_struct(StructDef {
        name: struct_name,
        fields: vec![
            StructField {
                name: "state".into(),
                ty: PolyType::I32,
            },
            StructField {
                name: "cur".into(),
                ty: PolyType::I64,
            },
            StructField {
                name: "end".into(),
                ty: PolyType::I64,
            },
        ],
    });

    let init_name = format!("{}_init", spec.gen_name);
    let next_name = format!("{}_next", spec.gen_name);

    module.functions.push(PolyFunction {
        name: init_name.clone(),
        source_lang: SourceLang::PolyIr,
        params: vec![
            Param {
                name: "st".into(),
                ty: PolyType::PtrStruct(struct_id),
                noalias: true,
            },
            Param::new("start", PolyType::I64),
            Param::new("end", PolyType::I64),
        ],
        ret_type: PolyType::Void,
        noalias: true,
        pure: false,
        fast_math: false,
        gpu_kernel: false,
        body: vec![
            Stmt::FieldAssign {
                target: "st".into(),
                field: "state".into(),
                value: Expr::Cast {
                    expr: Box::new(Expr::int(0)),
                    target: PolyType::I32,
                },
            },
            Stmt::FieldAssign {
                target: "st".into(),
                field: "cur".into(),
                value: Expr::var("start"),
            },
            Stmt::FieldAssign {
                target: "st".into(),
                field: "end".into(),
                value: Expr::var("end"),
            },
            Stmt::Return { value: None },
        ],
    });

    // Running loop inside state 0: advance `st.cur` until predicate passes (yield Some) or cur >= end (transition to state 1 = Done, return None).
    let mut env = HashMap::new();
    env.insert(spec.elem_var.clone(), Expr::var("__g_cur"));
    let y_expr = subst_expr(&spec.yield_expr, &env);

    let mut while_body = vec![
        Stmt::VarDecl {
            name: "__g_cur".into(),
            ty: Some(PolyType::I64),
            init: Expr::Field {
                base: Box::new(Expr::var("st")),
                field: "cur".into(),
            },
        },
        Stmt::FieldAssign {
            target: "st".into(),
            field: "cur".into(),
            value: Expr::bin(BinOp::Add, Expr::var("__g_cur"), Expr::int(1)),
        },
    ];
    if let Some(pred) = &spec.filter_pred {
        let p = subst_expr(pred, &env);
        while_body.push(Stmt::If {
            cond: Expr::unary(crate::ir::UnaryOp::Not, p),
            then_body: vec![Stmt::Continue],
            else_body: vec![],
        });
    }
    while_body.push(Stmt::Return {
        value: Some(Expr::OptionSome {
            value: Box::new(y_expr),
            opt_ty: PolyType::OptionI64,
        }),
    });

    let arm_running = MatchArm {
        tag: 0,
        binding: None,
        body: vec![
            Stmt::While {
                cond: Expr::bin(
                    BinOp::Lt,
                    Expr::Field {
                        base: Box::new(Expr::var("st")),
                        field: "cur".into(),
                    },
                    Expr::Field {
                        base: Box::new(Expr::var("st")),
                        field: "end".into(),
                    },
                ),
                body: while_body,
            },
            Stmt::FieldAssign {
                target: "st".into(),
                field: "state".into(),
                value: Expr::Cast {
                    expr: Box::new(Expr::int(1)),
                    target: PolyType::I32,
                },
            },
            Stmt::Return {
                value: Some(Expr::OptionNone {
                    opt_ty: PolyType::OptionI64,
                }),
            },
        ],
    };

    let arm_done = MatchArm {
        tag: 1,
        binding: None,
        body: vec![Stmt::Return {
            value: Some(Expr::OptionNone {
                opt_ty: PolyType::OptionI64,
            }),
        }],
    };

    module.functions.push(PolyFunction {
        name: next_name.clone(),
        source_lang: SourceLang::PolyIr,
        params: vec![Param {
            name: "st".into(),
            ty: PolyType::PtrStruct(struct_id),
            noalias: true,
        }],
        ret_type: PolyType::OptionI64,
        noalias: true,
        pure: false,
        fast_math: false,
        gpu_kernel: false,
        body: vec![Stmt::MatchEnum {
            scrutinee: Expr::Field {
                base: Box::new(Expr::var("st")),
                field: "state".into(),
            },
            arms: vec![arm_running, arm_done],
            default_body: vec![Stmt::Return {
                value: Some(Expr::OptionNone {
                    opt_ty: PolyType::OptionI64,
                }),
            }],
        }],
    });

    (struct_id, init_name, next_name)
}

// ============================================================================
// 4. Idiomatic Rust `.iter().filter().map().sum()/count()/fold()` -> Fused C Kernel
// ============================================================================

/// Result of lowering a Tier-3B idiomatic Rust iterator chain into a fused C kernel for `axon-superopt`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoweredRustIterKernel {
    pub fn_name: String,
    pub c_signature: String,
    pub c_source: String,
    pub abi_class: &'static str,
}

/// Lower idiomatic Rust slice iterator chains such as:
///   `pub fn foo(xs: &[i64]) -> i64 { xs.iter().copied().filter(|&x| x > 0).map(|x| x * x).sum() }`
/// or `&[f32]`, `&[f64]`, `&[i32]`, `&[u8]` with `.filter(...)`, `.map(...)`, `.sum()`, `.count()`
/// directly into a fused, zero-allocation C kernel suitable for `axon-superopt`!
pub fn lower_rust_iterator_fn_to_c(rust_source: &str) -> Option<LoweredRustIterKernel> {
    let trimmed = rust_source.trim();
    let fn_pos = trimmed.find("fn ")?;
    let after_fn = &trimmed[fn_pos + 3..];
    let lparen = after_fn.find('(')?;
    let fn_name = after_fn[..lparen].trim();
    if fn_name.is_empty() || !fn_name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    let rparen = after_fn[lparen + 1..].find(')').map(|p| lparen + 1 + p)?;
    let param_str = after_fn[lparen + 1..rparen].trim();
    let colon = param_str.find(':')?;
    let param_name = param_str[..colon].trim();
    let param_ty = param_str[colon + 1..].trim();

    let after_rparen = &after_fn[rparen + 1..];
    let brace = after_rparen.find('{')?;
    let ret_part = after_rparen[..brace].trim();
    let ret_ty = ret_part.strip_prefix("->")?.trim();
    let body_end = after_rparen.rfind('}')?;
    let body = after_rparen[brace + 1..body_end].trim().trim_end_matches(';').trim();

    let (c_elem_ty, c_ret_ty, abi_class, zero_lit) = match (param_ty, ret_ty) {
        ("&[i64]", "i64") => ("int64_t", "int64_t", "ArrayI64Reduce", "0"),
        ("&[f64]", "f64") => ("double", "double", "ArrayF64Reduce", "0.0"),
        ("&[f32]", "f32") => ("float", "float", "ArrayF32Reduce", "0.0f"),
        ("&[i32]", "i64") => ("int32_t", "int64_t", "ArrayI32Reduce", "0"),
        ("&[u8]", "i64") | ("&[u8]", "usize") => ("uint8_t", "int64_t", "BytesScanI64", "0"),
        _ => return None,
    };

    // Must start with `<param>.iter()`
    let iter_prefix = format!("{param_name}.iter()");
    let mut rest = body.strip_prefix(&iter_prefix)?;

    let mut cur_expr = format!("({c_elem_ty}){param_name}[i]");
    let mut filters: Vec<String> = Vec::new();
    let mut terminal_kind: Option<&'static str> = None;

    while !rest.is_empty() {
        rest = rest.trim_start();
        if let Some(r) = rest.strip_prefix(".copied()") {
            rest = r;
        } else if let Some(r) = rest.strip_prefix(".cloned()") {
            rest = r;
        } else if let Some(r) = rest.strip_prefix(".filter(") {
            let (inner, after) = split_balanced_paren(r)?;
            let (var, expr) = parse_rust_unary_closure(inner)?;
            filters.push(replace_ident_c(expr, var, &cur_expr));
            rest = after;
        } else if let Some(r) = rest.strip_prefix(".map(") {
            let (inner, after) = split_balanced_paren(r)?;
            let (var, expr) = parse_rust_unary_closure(inner)?;
            cur_expr = format!("({})", replace_ident_c(expr, var, &cur_expr));
            rest = after;
        } else if rest
            .strip_prefix(".sum()")
            .or_else(|| rest.strip_prefix(".sum::<i64>()"))
            .or_else(|| rest.strip_prefix(".sum::<f64>()"))
            .or_else(|| rest.strip_prefix(".sum::<f32>()"))
            .is_some()
        {
            terminal_kind = Some("sum");
            break;
        } else if rest.strip_prefix(".count()").is_some() {
            terminal_kind = Some("count");
            break;
        } else {
            return None;
        }
    }

    let term = terminal_kind?;
    let c_sig = format!("{c_ret_ty} {fn_name}(const {c_elem_ty} *{param_name}, int64_t n)");
    let mut inner_stmt = match term {
        "sum" => format!("acc += ({c_ret_ty})({cur_expr});"),
        "count" => "acc += 1;".to_string(),
        _ => return None,
    };
    if !filters.is_empty() {
        let cond = filters.join(" && ");
        inner_stmt = format!("if ({cond}) {{ {inner_stmt} }}");
    }

    let c_source = format!(
        "#include <stdint.h>\n\n{c_sig} {{\n    {c_ret_ty} acc = {zero_lit};\n    for (int64_t i = 0; i < n; i++) {{\n        {inner_stmt}\n    }}\n    return acc;\n}}\n"
    );

    Some(LoweredRustIterKernel {
        fn_name: fn_name.to_string(),
        c_signature: c_sig,
        c_source,
        abi_class,
    })
}

fn split_balanced_paren(s: &str) -> Option<(&str, &str)> {
    let mut depth = 1usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some((&s[..idx], &s[idx + 1..]));
                }
            }
            _ => {}
        }
    }
    None
}

fn parse_rust_unary_closure(s: &str) -> Option<(&str, &str)> {
    let t = s.trim();
    let after_first = t.strip_prefix('|')?;
    let second = after_first.find('|')?;
    let param = after_first[..second]
        .trim()
        .trim_start_matches("&&")
        .trim_start_matches('&')
        .trim();
    let body = after_first[second + 1..].trim();
    if param.is_empty() || body.is_empty() {
        return None;
    }
    Some((param, body))
}

fn replace_ident_c(src: &str, ident: &str, replacement: &str) -> String {
    let bytes = src.as_bytes();
    let ib = ident.as_bytes();
    let mut out = String::with_capacity(src.len() + 16);
    let mut i = 0usize;
    while i < bytes.len() {
        if i + ib.len() <= bytes.len() && &bytes[i..i + ib.len()] == ib {
            let prev_ok = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let next_ok = i + ib.len() == bytes.len()
                || !(bytes[i + ib.len()].is_ascii_alphanumeric() || bytes[i + ib.len()] == b'_');
            if prev_ok && next_ok {
                out.push_str(replacement);
                i += ib.len();
                continue;
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}
