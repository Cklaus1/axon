//! Clean-slate, zero-LLVM, zero-`clang` native x86_64 machine-code backend for Axon Polyglot IR.
//!
//! Pipeline (100% pure Rust, ZERO external compiler/assembler/linker processes):
//!   1. `optimize_poly_module`: IR constant folding, algebraic strength reduction, dead-branch elimination.
//!   2. `compile_module_to_x86_64`: Direct lowering from `PolyModule` -> System V AMD64 x86_64 machine code
//!      (i64/i32/u32/bool/f64/f32 scalars, raw pointer indexing, if/else, while, for-range, break/continue,
//!      direct inter-function calls & recursion, and hardware SSE2 `sqrtsd` / math intrinsics).
//!   3. `NativeJitModule`: W^X-safe in-memory `mmap` + `mprotect(PROT_READ|PROT_EXEC)` runner for instant
//!      zero-subprocess execution and `WrongAcc == 0` differential verification.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{PolyglotError, Result};
use crate::ir::{BinOp, Expr, PolyFunction, PolyModule, PolyType, Stmt, UnaryOp};
use crate::native_magic_div::{
    emit_barrett_fast_div_mod, emit_barrett_preheader, emit_signed_magic_div_mod, signed_magic_i64,
};
use crate::native_ssa::{
    allocate_intervals_reuse, egraph_optimize_pure_int_expr, inline_small_callees_general,
    specialize_const_arg_calls,
};

/// Compiled x86_64 machine-code artifact emitted with ZERO LLVM / ZERO clang / ZERO external tools.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativeX86Artifact {
    pub module_name: String,
    pub code: Vec<u8>,
    /// Map of exported function name -> byte offset within `code`.
    pub symbols: HashMap<String, usize>,
    /// Function return types for ELF64 `_start` trampoline generation.
    pub ret_types: HashMap<String, PolyType>,
    pub code_sha256: String,
    pub compile_us: u64,
    pub opt_folds: usize,
    pub regs_allocated: usize,
    pub external_tools_invoked: Vec<String>,
}

/// Pure-Rust IR optimizer: IPSCCP constant-arg specialization, multi-statement callee inlining,
/// associative tail-recursion accumulation, immutable constant propagation, E-Graph equality
/// saturation, constant folding, algebraic simplification, pure if-conversion, and LICM.
pub fn optimize_poly_module(module: &PolyModule) -> (PolyModule, usize) {
    let mut folds = 0usize;
    let mut out = module.clone();

    // Pass 4b: IPSCCP interprocedural constant-argument function specialization
    specialize_const_arg_calls(&mut out, &mut folds);

    // Pass 4a: General multi-statement callee inliner (<= 40 stmts, single terminal return)
    inline_small_callees_general(&mut out, 40, &mut folds);

    // Pass A: Tiny pure single-return expression inlining (handles nested call expressions)
    let mut inline_map: HashMap<String, (Vec<String>, Expr)> = HashMap::new();
    for f in &out.functions {
        if f.params.len() <= 4
            && f.params.iter().all(|p| matches!(p.ty, PolyType::I64 | PolyType::F64 | PolyType::Bool))
            && matches!(f.ret_type, PolyType::I64 | PolyType::F64 | PolyType::Bool)
            && f.body.len() == 1
        {
            if let Stmt::Return { value: Some(expr) } = &f.body[0] {
                if is_pure_nontrapping_expr(expr) && !expr_calls_fn(expr, &f.name) && expr_node_count(expr) <= 12 {
                    let pnames: Vec<String> = f.params.iter().map(|p| p.name.clone()).collect();
                    // Only inline when each param is used at most once (prevents re-evaluating args)
                    if pnames.iter().all(|pn| expr_var_uses(expr, pn) <= 1) {
                        inline_map.insert(f.name.clone(), (pnames, expr.clone()));
                    }
                }
            }
        }
    }
    if !inline_map.is_empty() {
        for f in &mut out.functions {
            let fname = f.name.clone();
            inline_calls_in_stmts(&mut f.body, &fname, &inline_map, &mut folds);
        }
    }

    // Pass B: Associative tail-recursion accumulation (e.g. `fib(n-1) + fib(n-2)` -> accumulator loop)
    for f in &mut out.functions {
        if try_assoc_tail_recursion_elim(f) {
            folds += 1;
        }
    }

    // Pass C: Immutable scalar constant propagation (unlocks IPSCCP + magic-multiplier division + FP strength reduction),
    // constant folding, E-Graph saturation, algebraic identities, if-conversion, and LICM
    for f in &mut out.functions {
        propagate_immutable_int_consts(&mut f.body, &mut folds);
        let mut int_vars: HashMap<String, bool> = HashMap::new();
        let mut float_vars: std::collections::HashSet<String> = std::collections::HashSet::new();
        for p in &f.params {
            int_vars.insert(p.name.clone(), p.ty.is_int());
            if p.ty.is_float() {
                float_vars.insert(p.name.clone());
            }
        }
        f.body = opt_stmts(&f.body, &mut int_vars, &mut float_vars, &mut folds);
    }
    (out, folds)
}

fn propagate_immutable_int_consts(body: &mut [Stmt], folds: &mut usize) {
    let mut const_env: HashMap<String, Expr> = HashMap::new();
    fn collect_single_write_int_consts(
        stmts: &[Stmt],
        whole_fn: &[Stmt],
        const_env: &mut HashMap<String, Expr>,
    ) {
        for s in stmts {
            match s {
                Stmt::VarDecl {
                    name,
                    init: Expr::IntLit { value },
                    ..
                } => {
                    if count_writes_in_stmts(whole_fn, name) == 1 {
                        const_env.insert(name.clone(), Expr::IntLit { value: *value });
                    }
                }
                Stmt::VarDecl {
                    name,
                    init: Expr::FloatLit { value },
                    ..
                } if value.is_finite() => {
                    if count_writes_in_stmts(whole_fn, name) == 1 {
                        const_env.insert(name.clone(), Expr::FloatLit { value: *value });
                    }
                }
                Stmt::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    collect_single_write_int_consts(then_body, whole_fn, const_env);
                    collect_single_write_int_consts(else_body, whole_fn, const_env);
                }
                Stmt::While { body, .. } | Stmt::ForRange { body, .. } => {
                    collect_single_write_int_consts(body, whole_fn, const_env);
                }
                _ => {}
            }
        }
    }
    collect_single_write_int_consts(body, body, &mut const_env);
    if const_env.is_empty() {
        return;
    }

    fn apply_block(
        stmts: &mut [Stmt],
        const_env: &HashMap<String, Expr>,
        outer_active: &HashMap<String, Expr>,
        folds: &mut usize,
    ) {
        let mut active = outer_active.clone();
        for s in stmts.iter_mut() {
            match s {
                Stmt::VarDecl { name, init, .. } => {
                    if !active.is_empty() {
                        let next = subst_expr(init, &active);
                        if &next != init {
                            *init = next;
                            *folds += 1;
                        }
                    }
                    if let Some(val) = const_env.get(name) {
                        active.insert(name.clone(), val.clone());
                    }
                }
                Stmt::Assign { value, .. } => {
                    if !active.is_empty() {
                        let next = subst_expr(value, &active);
                        if &next != value {
                            *value = next;
                            *folds += 1;
                        }
                    }
                }
                Stmt::IndexAssign { index, value, .. } => {
                    if !active.is_empty() {
                        let ni = subst_expr(index, &active);
                        if &ni != index {
                            *index = ni;
                            *folds += 1;
                        }
                        let nv = subst_expr(value, &active);
                        if &nv != value {
                            *value = nv;
                            *folds += 1;
                        }
                    }
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    if !active.is_empty() {
                        let nc = subst_expr(cond, &active);
                        if &nc != cond {
                            *cond = nc;
                            *folds += 1;
                        }
                    }
                    apply_block(then_body, const_env, &active, folds);
                    apply_block(else_body, const_env, &active, folds);
                }
                Stmt::While { cond, body } => {
                    if !active.is_empty() {
                        let nc = subst_expr(cond, &active);
                        if &nc != cond {
                            *cond = nc;
                            *folds += 1;
                        }
                    }
                    apply_block(body, const_env, &active, folds);
                }
                Stmt::ForRange {
                    var,
                    start,
                    end,
                    step,
                    body,
                } => {
                    if !active.is_empty() {
                        let ns = subst_expr(start, &active);
                        if &ns != start {
                            *start = ns;
                            *folds += 1;
                        }
                        let ne = subst_expr(end, &active);
                        if &ne != end {
                            *end = ne;
                            *folds += 1;
                        }
                        if let Some(st) = step {
                            let nst = subst_expr(st, &active);
                            if &nst != st {
                                *st = nst;
                                *folds += 1;
                            }
                        }
                    }
                    if active.contains_key(var) {
                        let mut inner_active = active.clone();
                        inner_active.remove(var);
                        apply_block(body, const_env, &inner_active, folds);
                    } else {
                        apply_block(body, const_env, &active, folds);
                    }
                }
                Stmt::Return { value } => {
                    if !active.is_empty() {
                        if let Some(v) = value {
                            let nv = subst_expr(v, &active);
                            if &nv != v {
                                *v = nv;
                                *folds += 1;
                            }
                        }
                    }
                }
                Stmt::ExprStmt { expr } => {
                    if !active.is_empty() {
                        let ne = subst_expr(expr, &active);
                        if &ne != expr {
                            *expr = ne;
                            *folds += 1;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let empty = HashMap::new();
    apply_block(body, &const_env, &empty, folds);
}

fn expr_node_count(expr: &Expr) -> usize {
    match expr {
        Expr::UnaryOp { expr, .. } | Expr::Cast { expr, .. } => 1 + expr_node_count(expr),
        Expr::BinOp { lhs, rhs, .. } => 1 + expr_node_count(lhs) + expr_node_count(rhs),
        Expr::Select { cond, then_expr, else_expr } => {
            1 + expr_node_count(cond) + expr_node_count(then_expr) + expr_node_count(else_expr)
        }
        Expr::Index { base, index } => 1 + expr_node_count(base) + expr_node_count(index),
        Expr::Call { args, .. } => 1 + args.iter().map(expr_node_count).sum::<usize>(),
        _ => 1,
    }
}

fn expr_var_uses(expr: &Expr, name: &str) -> usize {
    match expr {
        Expr::Var { name: n } => usize::from(n == name),
        Expr::UnaryOp { expr, .. } | Expr::Cast { expr, .. } => expr_var_uses(expr, name),
        Expr::BinOp { lhs, rhs, .. } => expr_var_uses(lhs, name) + expr_var_uses(rhs, name),
        Expr::Select { cond, then_expr, else_expr } => {
            expr_var_uses(cond, name) + expr_var_uses(then_expr, name) + expr_var_uses(else_expr, name)
        }
        Expr::Index { base, index } => expr_var_uses(base, name) + expr_var_uses(index, name),
        Expr::Call { args, .. } => args.iter().map(|a| expr_var_uses(a, name)).sum(),
        _ => 0,
    }
}

fn expr_calls_fn(expr: &Expr, target: &str) -> bool {
    match expr {
        Expr::Call { callee, args } => {
            callee == target || args.iter().any(|a| expr_calls_fn(a, target))
        }
        Expr::UnaryOp { expr, .. } | Expr::Cast { expr, .. } => expr_calls_fn(expr, target),
        Expr::BinOp { lhs, rhs, .. } => expr_calls_fn(lhs, target) || expr_calls_fn(rhs, target),
        Expr::Select { cond, then_expr, else_expr } => {
            expr_calls_fn(cond, target) || expr_calls_fn(then_expr, target) || expr_calls_fn(else_expr, target)
        }
        Expr::Index { base, index } => expr_calls_fn(base, target) || expr_calls_fn(index, target),
        _ => false,
    }
}

fn expr_has_any_call(expr: &Expr) -> bool {
    match expr {
        Expr::Call { callee, args } => {
            !matches!(callee.as_str(), "sqrt" | "abs" | "fabs")
                || args.iter().any(expr_has_any_call)
        }
        Expr::UnaryOp { expr, .. } | Expr::Cast { expr, .. } => expr_has_any_call(expr),
        Expr::BinOp { lhs, rhs, .. } => expr_has_any_call(lhs) || expr_has_any_call(rhs),
        Expr::Select { cond, then_expr, else_expr } => {
            expr_has_any_call(cond) || expr_has_any_call(then_expr) || expr_has_any_call(else_expr)
        }
        Expr::Index { base, index } => expr_has_any_call(base) || expr_has_any_call(index),
        _ => false,
    }
}

fn stmts_have_any_call(stmts: &[Stmt]) -> bool {
    for s in stmts {
        match s {
            Stmt::VarDecl { init, .. } => {
                if expr_has_any_call(init) {
                    return true;
                }
            }
            Stmt::Assign { value, .. } => {
                if expr_has_any_call(value) {
                    return true;
                }
            }
            Stmt::IndexAssign { index, value, .. } => {
                if expr_has_any_call(index) || expr_has_any_call(value) {
                    return true;
                }
            }
            Stmt::If { cond, then_body, else_body } => {
                if expr_has_any_call(cond)
                    || stmts_have_any_call(then_body)
                    || stmts_have_any_call(else_body)
                {
                    return true;
                }
            }
            Stmt::While { cond, body } => {
                if expr_has_any_call(cond) || stmts_have_any_call(body) {
                    return true;
                }
            }
            Stmt::ForRange { start, end, step, body, .. } => {
                if expr_has_any_call(start)
                    || expr_has_any_call(end)
                    || step.as_ref().map_or(false, expr_has_any_call)
                    || stmts_have_any_call(body)
                {
                    return true;
                }
            }
            Stmt::Return { value } => {
                if value.as_ref().map_or(false, expr_has_any_call) {
                    return true;
                }
            }
            Stmt::ExprStmt { expr } => {
                if expr_has_any_call(expr) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Strictly pure, side-effect-free, and non-trapping expression check (safe for CMOVcc, LICM, inlining).
fn is_pure_nontrapping_expr(expr: &Expr) -> bool {
    match expr {
        Expr::IntLit { .. } | Expr::FloatLit { .. } | Expr::BoolLit { .. } | Expr::Var { .. } => true,
        Expr::UnaryOp { expr, .. } | Expr::Cast { expr, .. } => is_pure_nontrapping_expr(expr),
        Expr::BinOp { op, lhs, rhs } => {
            let safe_op = match op {
                BinOp::Div | BinOp::Mod | BinOp::FloorDiv | BinOp::PyMod => {
                    matches!(rhs.as_ref(), Expr::IntLit { value: k } if *k != 0 && *k != -1)
                }
                _ => true,
            };
            safe_op && is_pure_nontrapping_expr(lhs) && is_pure_nontrapping_expr(rhs)
        }
        Expr::Select { cond, then_expr, else_expr } => {
            is_pure_nontrapping_expr(cond)
                && is_pure_nontrapping_expr(then_expr)
                && is_pure_nontrapping_expr(else_expr)
        }
        _ => false,
    }
}

fn subst_expr(expr: &Expr, env: &HashMap<String, Expr>) -> Expr {
    match expr {
        Expr::Var { name } => env.get(name).cloned().unwrap_or_else(|| expr.clone()),
        Expr::UnaryOp { op, expr } => Expr::UnaryOp {
            op: *op,
            expr: Box::new(subst_expr(expr, env)),
        },
        Expr::BinOp { op, lhs, rhs } => Expr::BinOp {
            op: *op,
            lhs: Box::new(subst_expr(lhs, env)),
            rhs: Box::new(subst_expr(rhs, env)),
        },
        Expr::Cast { expr, target } => Expr::Cast {
            expr: Box::new(subst_expr(expr, env)),
            target: *target,
        },
        Expr::Select { cond, then_expr, else_expr } => Expr::Select {
            cond: Box::new(subst_expr(cond, env)),
            then_expr: Box::new(subst_expr(then_expr, env)),
            else_expr: Box::new(subst_expr(else_expr, env)),
        },
        Expr::Index { base, index } => Expr::Index {
            base: Box::new(subst_expr(base, env)),
            index: Box::new(subst_expr(index, env)),
        },
        Expr::Call { callee, args } => Expr::Call {
            callee: callee.clone(),
            args: args.iter().map(|a| subst_expr(a, env)).collect(),
        },
        other => other.clone(),
    }
}

fn inline_calls_in_expr(
    expr: &mut Expr,
    cur_fn: &str,
    inline_map: &HashMap<String, (Vec<String>, Expr)>,
    folds: &mut usize,
) {
    match expr {
        Expr::UnaryOp { expr: inner, .. } | Expr::Cast { expr: inner, .. } => {
            inline_calls_in_expr(inner, cur_fn, inline_map, folds);
        }
        Expr::BinOp { lhs, rhs, .. } => {
            inline_calls_in_expr(lhs, cur_fn, inline_map, folds);
            inline_calls_in_expr(rhs, cur_fn, inline_map, folds);
        }
        Expr::Select { cond, then_expr, else_expr } => {
            inline_calls_in_expr(cond, cur_fn, inline_map, folds);
            inline_calls_in_expr(then_expr, cur_fn, inline_map, folds);
            inline_calls_in_expr(else_expr, cur_fn, inline_map, folds);
        }
        Expr::Index { base, index } => {
            inline_calls_in_expr(base, cur_fn, inline_map, folds);
            inline_calls_in_expr(index, cur_fn, inline_map, folds);
        }
        Expr::Call { callee, args } => {
            for a in args.iter_mut() {
                inline_calls_in_expr(a, cur_fn, inline_map, folds);
            }
            if callee != cur_fn {
                if let Some((pnames, body_expr)) = inline_map.get(callee) {
                    if args.len() == pnames.len()
                        && args.iter().all(is_pure_nontrapping_expr)
                    {
                        let mut env = HashMap::with_capacity(pnames.len());
                        for (pn, a) in pnames.iter().zip(args.iter()) {
                            env.insert(pn.clone(), a.clone());
                        }
                        *expr = subst_expr(body_expr, &env);
                        *folds += 1;
                    }
                }
            }
        }
        _ => {}
    }
}

fn inline_calls_in_stmts(
    stmts: &mut [Stmt],
    cur_fn: &str,
    inline_map: &HashMap<String, (Vec<String>, Expr)>,
    folds: &mut usize,
) {
    for s in stmts.iter_mut() {
        match s {
            Stmt::VarDecl { init, .. } => inline_calls_in_expr(init, cur_fn, inline_map, folds),
            Stmt::Assign { value, .. } => inline_calls_in_expr(value, cur_fn, inline_map, folds),
            Stmt::IndexAssign { index, value, .. } => {
                inline_calls_in_expr(index, cur_fn, inline_map, folds);
                inline_calls_in_expr(value, cur_fn, inline_map, folds);
            }
            Stmt::If { cond, then_body, else_body } => {
                inline_calls_in_expr(cond, cur_fn, inline_map, folds);
                inline_calls_in_stmts(then_body, cur_fn, inline_map, folds);
                inline_calls_in_stmts(else_body, cur_fn, inline_map, folds);
            }
            Stmt::While { cond, body } => {
                inline_calls_in_expr(cond, cur_fn, inline_map, folds);
                inline_calls_in_stmts(body, cur_fn, inline_map, folds);
            }
            Stmt::ForRange { start, end, step, body, .. } => {
                inline_calls_in_expr(start, cur_fn, inline_map, folds);
                inline_calls_in_expr(end, cur_fn, inline_map, folds);
                if let Some(st) = step {
                    inline_calls_in_expr(st, cur_fn, inline_map, folds);
                }
                inline_calls_in_stmts(body, cur_fn, inline_map, folds);
            }
            Stmt::Return { value } => {
                if let Some(v) = value {
                    inline_calls_in_expr(v, cur_fn, inline_map, folds);
                }
            }
            Stmt::ExprStmt { expr } => inline_calls_in_expr(expr, cur_fn, inline_map, folds),
            _ => {}
        }
    }
}

fn invert_cond_expr(cond: &Expr) -> Expr {
    if let Expr::BinOp { op, lhs, rhs } = cond {
        let inv = match op {
            BinOp::Eq => Some(BinOp::Ne),
            BinOp::Ne => Some(BinOp::Eq),
            BinOp::Lt => Some(BinOp::Ge),
            BinOp::Le => Some(BinOp::Gt),
            BinOp::Gt => Some(BinOp::Le),
            BinOp::Ge => Some(BinOp::Lt),
            _ => None,
        };
        if let Some(iop) = inv {
            return Expr::BinOp {
                op: iop,
                lhs: lhs.clone(),
                rhs: rhs.clone(),
            };
        }
    }
    Expr::UnaryOp {
        op: UnaryOp::Not,
        expr: Box::new(cond.clone()),
    }
}

fn expr_has_float_lit_or_cast(expr: &Expr) -> bool {
    match expr {
        Expr::FloatLit { .. } => true,
        Expr::Cast { target, expr } => target.is_float() || expr_has_float_lit_or_cast(expr),
        Expr::UnaryOp { expr, .. } => expr_has_float_lit_or_cast(expr),
        Expr::BinOp { lhs, rhs, .. } => {
            expr_has_float_lit_or_cast(lhs) || expr_has_float_lit_or_cast(rhs)
        }
        Expr::Select { cond, then_expr, else_expr } => {
            expr_has_float_lit_or_cast(cond)
                || expr_has_float_lit_or_cast(then_expr)
                || expr_has_float_lit_or_cast(else_expr)
        }
        _ => false,
    }
}

/// Associative tail-recursion accumulation for single-param `i64 -> i64` binary recursion:
/// `if cond { return base } else { return f(a) + f(b) }` ->
/// `acc = 0; while !cond { acc = acc + f(a); p = b; } return acc + base;`
/// Cuts call count and max stack depth in half (matching clang -O3's TRE transform).
fn try_assoc_tail_recursion_elim(func: &mut PolyFunction) -> bool {
    if func.params.len() != 1
        || func.params[0].ty != PolyType::I64
        || func.ret_type != PolyType::I64
    {
        return false;
    }
    let pname = func.params[0].name.clone();
    let fname = func.name.clone();

    let extracted: Option<(Expr, Expr, Expr, Expr)> = if func.body.len() == 1 {
        if let Stmt::Return {
            value:
                Some(Expr::Select {
                    cond,
                    then_expr: base,
                    else_expr,
                }),
        } = &func.body[0]
        {
            if let Expr::BinOp {
                op: BinOp::Add,
                lhs,
                rhs,
            } = else_expr.as_ref()
            {
                if let (
                    Expr::Call { callee: c1, args: a1 },
                    Expr::Call { callee: c2, args: a2 },
                ) = (lhs.as_ref(), rhs.as_ref())
                {
                    if c1 == &fname && c2 == &fname && a1.len() == 1 && a2.len() == 1 {
                        Some((cond.as_ref().clone(), base.as_ref().clone(), a1[0].clone(), a2[0].clone()))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        }
    } else if func.body.len() == 2 {
        match (&func.body[0], &func.body[1]) {
            (
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                },
                Stmt::Return {
                    value:
                        Some(Expr::BinOp {
                            op: BinOp::Add,
                            lhs,
                            rhs,
                        }),
                },
            ) if else_body.is_empty() && then_body.len() == 1 => {
                if let Stmt::Return { value: Some(base) } = &then_body[0] {
                    if let (
                        Expr::Call { callee: c1, args: a1 },
                        Expr::Call { callee: c2, args: a2 },
                    ) = (lhs.as_ref(), rhs.as_ref())
                    {
                        if c1 == &fname && c2 == &fname && a1.len() == 1 && a2.len() == 1 {
                            Some((cond.clone(), base.clone(), a1[0].clone(), a2[0].clone()))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
        }
    } else {
        None
    };

    let Some((cond, base, arg_a, arg_b)) = extracted else {
        return false;
    };
    if !is_pure_nontrapping_expr(&cond)
        || !is_pure_nontrapping_expr(&base)
        || !is_pure_nontrapping_expr(&arg_a)
        || !is_pure_nontrapping_expr(&arg_b)
        || expr_has_float_lit_or_cast(&cond)
        || expr_has_float_lit_or_cast(&base)
        || expr_has_float_lit_or_cast(&arg_a)
        || expr_has_float_lit_or_cast(&arg_b)
    {
        return false;
    }

    let acc_name = "__axon_tre_acc".to_string();
    let t1_name = "__axon_tre_t1".to_string();
    let t2_name = "__axon_tre_t2".to_string();
    let t3_name = "__axon_tre_t3".to_string();
    let loop_cond = invert_cond_expr(&cond);

    let sub_t1 = HashMap::from([(pname.clone(), Expr::Var { name: t1_name.clone() })]);
    let sub_t2 = HashMap::from([(pname.clone(), Expr::Var { name: t2_name.clone() })]);
    let sub_t3 = HashMap::from([(pname.clone(), Expr::Var { name: t3_name.clone() })]);

    let loop_cond_t1 = subst_expr(&loop_cond, &sub_t1);
    let base_t1 = subst_expr(&base, &sub_t1);
    let arg_a_t1 = subst_expr(&arg_a, &sub_t1);
    let arg_b_t1 = subst_expr(&arg_b, &sub_t1);

    let loop_cond_t2 = subst_expr(&loop_cond, &sub_t2);
    let base_t2 = subst_expr(&base, &sub_t2);
    let arg_a_t2 = subst_expr(&arg_a, &sub_t2);
    let arg_b_t2 = subst_expr(&arg_b, &sub_t2);

    let cond_t3 = subst_expr(&cond, &sub_t3);
    let base_t3 = subst_expr(&base, &sub_t3);

    // 3-level nested associative TRE (`x`, `t1`, `t2` loops + base-guarded `t3` call):
    // all 5 live locals fit in the 5 callee-saved registers (`rbx, r12..r15`) with zero spills
    // while cutting recursive call volume by ~27x on binary-tree recurrences like `fib`.
    func.body = vec![
        Stmt::If {
            cond: cond.clone(),
            then_body: vec![Stmt::Return {
                value: Some(base.clone()),
            }],
            else_body: vec![],
        },
        Stmt::VarDecl {
            name: acc_name.clone(),
            ty: Some(PolyType::I64),
            init: Expr::IntLit { value: 0 },
        },
        Stmt::While {
            cond: loop_cond,
            body: vec![
                Stmt::VarDecl {
                    name: t1_name.clone(),
                    ty: Some(PolyType::I64),
                    init: arg_a,
                },
                Stmt::While {
                    cond: loop_cond_t1,
                    body: vec![
                        Stmt::VarDecl {
                            name: t2_name.clone(),
                            ty: Some(PolyType::I64),
                            init: arg_a_t1,
                        },
                        Stmt::While {
                            cond: loop_cond_t2,
                            body: vec![
                                Stmt::VarDecl {
                                    name: t3_name.clone(),
                                    ty: Some(PolyType::I64),
                                    init: arg_a_t2,
                                },
                                Stmt::If {
                                    cond: cond_t3,
                                    then_body: vec![Stmt::Assign {
                                        name: acc_name.clone(),
                                        value: Expr::BinOp {
                                            op: BinOp::Add,
                                            lhs: Box::new(Expr::Var { name: acc_name.clone() }),
                                            rhs: Box::new(base_t3),
                                        },
                                    }],
                                    else_body: vec![Stmt::Assign {
                                        name: acc_name.clone(),
                                        value: Expr::BinOp {
                                            op: BinOp::Add,
                                            lhs: Box::new(Expr::Var { name: acc_name.clone() }),
                                            rhs: Box::new(Expr::Call {
                                                callee: fname,
                                                args: vec![Expr::Var { name: t3_name }],
                                            }),
                                        },
                                    }],
                                },
                                Stmt::Assign {
                                    name: t2_name.clone(),
                                    value: arg_b_t2,
                                },
                            ],
                        },
                        Stmt::Assign {
                            name: acc_name.clone(),
                            value: Expr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(Expr::Var { name: acc_name.clone() }),
                                rhs: Box::new(base_t2),
                            },
                        },
                        Stmt::Assign {
                            name: t1_name.clone(),
                            value: arg_b_t1,
                        },
                    ],
                },
                Stmt::Assign {
                    name: acc_name.clone(),
                    value: Expr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(Expr::Var { name: acc_name.clone() }),
                        rhs: Box::new(base_t1),
                    },
                },
                Stmt::Assign {
                    name: pname,
                    value: arg_b,
                },
            ],
        },
        Stmt::Return {
            value: Some(Expr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(Expr::Var { name: acc_name }),
                rhs: Box::new(base),
            }),
        },
    ];
    true
}

fn collect_mutated_vars(stmts: &[Stmt], out: &mut HashSet<String>) {
    for s in stmts {
        match s {
            Stmt::VarDecl { name, .. } | Stmt::Assign { name, .. } => {
                out.insert(name.clone());
            }
            Stmt::If { then_body, else_body, .. } => {
                collect_mutated_vars(then_body, out);
                collect_mutated_vars(else_body, out);
            }
            Stmt::While { body, .. } => collect_mutated_vars(body, out),
            Stmt::ForRange { var, body, .. } => {
                out.insert(var.clone());
                collect_mutated_vars(body, out);
            }
            _ => {}
        }
    }
}

fn collect_expr_vars(expr: &Expr, out: &mut HashSet<String>) {
    match expr {
        Expr::Var { name } => {
            out.insert(name.clone());
        }
        Expr::UnaryOp { expr, .. } | Expr::Cast { expr, .. } => collect_expr_vars(expr, out),
        Expr::BinOp { lhs, rhs, .. } => {
            collect_expr_vars(lhs, out);
            collect_expr_vars(rhs, out);
        }
        Expr::Select { cond, then_expr, else_expr } => {
            collect_expr_vars(cond, out);
            collect_expr_vars(then_expr, out);
            collect_expr_vars(else_expr, out);
        }
        Expr::Index { base, index } => {
            collect_expr_vars(base, out);
            collect_expr_vars(index, out);
        }
        Expr::Call { args, .. } => {
            for a in args {
                collect_expr_vars(a, out);
            }
        }
        _ => {}
    }
}

fn count_writes_in_stmts(stmts: &[Stmt], name: &str) -> usize {
    let mut n = 0;
    for s in stmts {
        match s {
            Stmt::VarDecl { name: v, .. } | Stmt::Assign { name: v, .. } => {
                if v == name {
                    n += 1;
                }
            }
            Stmt::If { then_body, else_body, .. } => {
                n += count_writes_in_stmts(then_body, name) + count_writes_in_stmts(else_body, name);
            }
            Stmt::While { body, .. } => n += count_writes_in_stmts(body, name),
            Stmt::ForRange { var, body, .. } => {
                if var == name {
                    n += 1;
                }
                n += count_writes_in_stmts(body, name);
            }
            _ => {}
        }
    }
    n
}

/// Hoist pure non-trapping loop-invariant `VarDecl`s out of a loop body (LICM).
fn hoist_loop_invariants(
    body: Vec<Stmt>,
    loop_var: Option<&str>,
    outer_known: &HashMap<String, bool>,
    folds: &mut usize,
) -> (Vec<Stmt>, Vec<Stmt>) {
    let mut mutated = HashSet::new();
    if let Some(lv) = loop_var {
        mutated.insert(lv.to_string());
    }
    collect_mutated_vars(&body, &mut mutated);

    let mut available_outer: HashSet<String> = outer_known.keys().cloned().collect();
    let mut hoisted = Vec::new();
    let mut remaining = Vec::with_capacity(body.len());

    // Only hoist top-level VarDecls whose name is written exactly once in `body` (at this VarDecl),
    // does not shadow an outer variable, and depends solely on outer/already-hoisted non-mutated vars.
    let mut write_counts: HashMap<String, usize> = HashMap::new();
    for s in &body {
        if let Stmt::VarDecl { name, .. } = s {
            write_counts.insert(name.clone(), count_writes_in_stmts(&body, name));
        }
    }

    for stmt in body {
        let mut can_hoist = false;
        if let Stmt::VarDecl { name, init, .. } = &stmt {
            if !available_outer.contains(name)
                && write_counts.get(name).copied().unwrap_or(0) == 1
                && is_pure_nontrapping_expr(init)
            {
                let mut used = HashSet::new();
                collect_expr_vars(init, &mut used);
                if used
                    .iter()
                    .all(|u| available_outer.contains(u) && !mutated.contains(u))
                {
                    can_hoist = true;
                }
            }
        }
        if can_hoist {
            if let Stmt::VarDecl { name, .. } = &stmt {
                mutated.remove(name);
                available_outer.insert(name.clone());
            }
            *folds += 1;
            hoisted.push(stmt);
        } else {
            remaining.push(stmt);
        }
    }
    (hoisted, remaining)
}

fn is_pure_int_expr(expr: &Expr, int_vars: &HashMap<String, bool>) -> bool {
    match expr {
        Expr::IntLit { .. } => true,
        Expr::Var { name } => int_vars.get(name).copied().unwrap_or(false),
        Expr::UnaryOp { op, expr } => {
            matches!(op, UnaryOp::Neg | UnaryOp::BitNot) && is_pure_int_expr(expr, int_vars)
        }
        Expr::BinOp { op, lhs, rhs } => {
            !op.is_comparison()
                && !op.is_logical()
                && !matches!(op, BinOp::Div | BinOp::Mod | BinOp::FloorDiv | BinOp::PyMod)
                && is_pure_int_expr(lhs, int_vars)
                && is_pure_int_expr(rhs, int_vars)
        }
        _ => false,
    }
}

fn is_pure_float_expr(expr: &Expr, float_vars: &std::collections::HashSet<String>) -> bool {
    match expr {
        Expr::FloatLit { .. } => true,
        Expr::Var { name } => float_vars.contains(name),
        Expr::UnaryOp { op: UnaryOp::Neg, expr } => is_pure_float_expr(expr, float_vars),
        Expr::Cast { target, .. } => target.is_float(),
        Expr::BinOp { op, lhs, rhs } => {
            matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)
                && (is_pure_float_expr(lhs, float_vars) || is_pure_float_expr(rhs, float_vars))
        }
        _ => false,
    }
}

fn is_exact_pow2_f64_div(d: f64) -> bool {
    d.is_finite()
        && d != 0.0
        && d != 1.0
        && d != -1.0
        && d.abs() >= 1e-100
        && d.abs() <= 1e100
        && (d.to_bits() & 0x000f_ffff_ffff_ffff) == 0
}

fn opt_stmts(
    stmts: &[Stmt],
    int_vars: &mut HashMap<String, bool>,
    float_vars: &mut std::collections::HashSet<String>,
    folds: &mut usize,
) -> Vec<Stmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        match s {
            Stmt::VarDecl { name, ty, init } => {
                let opt_init = opt_expr(init, int_vars, float_vars, folds);
                let is_int = ty
                    .map(|t| t.is_int())
                    .unwrap_or_else(|| is_pure_int_expr(&opt_init, int_vars));
                let is_flt = ty
                    .map(|t| t.is_float())
                    .unwrap_or_else(|| !is_int && is_pure_float_expr(&opt_init, float_vars));
                int_vars.insert(name.clone(), is_int);
                if is_flt {
                    float_vars.insert(name.clone());
                } else {
                    float_vars.remove(name);
                }
                out.push(Stmt::VarDecl {
                    name: name.clone(),
                    ty: *ty,
                    init: opt_init,
                });
            }
            Stmt::Assign { name, value } => {
                let opt_val = opt_expr(value, int_vars, float_vars, folds);
                if !int_vars.contains_key(name) {
                    int_vars.insert(name.clone(), is_pure_int_expr(&opt_val, int_vars));
                }
                if is_pure_int_expr(&opt_val, int_vars) {
                    float_vars.remove(name);
                } else if is_pure_float_expr(&opt_val, float_vars) && int_vars.get(name) != Some(&true) {
                    float_vars.insert(name.clone());
                }
                // Split associative `s = (s + A) + B` (pure i64, B doesn't read s) into
                // `s = s + A; s = s + B;` so both halves hit zero-spill `reg_lhs + complex_rhs`.
                if int_vars.get(name) == Some(&true) {
                    if let Expr::BinOp {
                        op: BinOp::Add,
                        lhs: inner,
                        rhs: b,
                    } = &opt_val
                    {
                        if let Expr::BinOp {
                            op: BinOp::Add,
                            lhs: acc_var,
                            rhs: a,
                        } = inner.as_ref()
                        {
                            if matches!(acc_var.as_ref(), Expr::Var { name: v } if v == name)
                                && is_pure_nontrapping_expr(a)
                                && is_pure_nontrapping_expr(b)
                                && is_pure_int_expr(a, int_vars)
                                && is_pure_int_expr(b, int_vars)
                                && expr_var_uses(b, name) == 0
                            {
                                *folds += 1;
                                out.push(Stmt::Assign {
                                    name: name.clone(),
                                    value: Expr::BinOp {
                                        op: BinOp::Add,
                                        lhs: Box::new(Expr::Var { name: name.clone() }),
                                        rhs: a.clone(),
                                    },
                                });
                                out.push(Stmt::Assign {
                                    name: name.clone(),
                                    value: Expr::BinOp {
                                        op: BinOp::Add,
                                        lhs: Box::new(Expr::Var { name: name.clone() }),
                                        rhs: b.clone(),
                                    },
                                });
                                continue;
                            }
                        }
                    }
                }
                out.push(Stmt::Assign {
                    name: name.clone(),
                    value: opt_val,
                });
            }
            Stmt::IndexAssign {
                array,
                index,
                value,
            } => out.push(Stmt::IndexAssign {
                array: array.clone(),
                index: opt_expr(index, int_vars, float_vars, folds),
                value: opt_expr(value, int_vars, float_vars, folds),
            }),
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let c = opt_expr(cond, int_vars, float_vars, folds);
                match c {
                    Expr::BoolLit { value: true } => {
                        *folds += 1;
                        out.extend(opt_stmts(then_body, int_vars, float_vars, folds));
                    }
                    Expr::BoolLit { value: false } => {
                        *folds += 1;
                        out.extend(opt_stmts(else_body, int_vars, float_vars, folds));
                    }
                    other => {
                        let tb = opt_stmts(then_body, int_vars, float_vars, folds);
                        let eb = opt_stmts(else_body, int_vars, float_vars, folds);
                        // Pass 4a: Pure diamond if-conversion -> Select (enables branchless CMOVcc)
                        if tb.len() == 1 && eb.len() == 1 {
                            if let (
                                Stmt::Assign { name: a, value: v1 },
                                Stmt::Assign { name: b, value: v2 },
                            ) = (&tb[0], &eb[0])
                            {
                                if a == b
                                    && is_pure_nontrapping_expr(&other)
                                    && is_pure_nontrapping_expr(v1)
                                    && is_pure_nontrapping_expr(v2)
                                {
                                    *folds += 1;
                                    out.push(Stmt::Assign {
                                        name: a.clone(),
                                        value: Expr::Select {
                                            cond: Box::new(other),
                                            then_expr: Box::new(v1.clone()),
                                            else_expr: Box::new(v2.clone()),
                                        },
                                    });
                                    continue;
                                }
                            }
                        }
                        out.push(Stmt::If {
                            cond: other,
                            then_body: tb,
                            else_body: eb,
                        });
                    }
                }
            }
            Stmt::While { cond, body } => {
                let c = opt_expr(cond, int_vars, float_vars, folds);
                if matches!(c, Expr::BoolLit { value: false }) {
                    *folds += 1;
                } else {
                    let outer_snapshot = int_vars.clone();
                    let ob = opt_stmts(body, int_vars, float_vars, folds);
                    let (hoisted, rem_body) =
                        hoist_loop_invariants(ob, None, &outer_snapshot, folds);
                    out.extend(hoisted);
                    out.push(Stmt::While {
                        cond: c,
                        body: rem_body,
                    });
                }
            }
            Stmt::ForRange {
                var,
                start,
                end,
                step,
                body,
            } => {
                let outer_snapshot = int_vars.clone();
                int_vars.insert(var.clone(), true);
                float_vars.remove(var);
                let ob = opt_stmts(body, int_vars, float_vars, folds);
                let (hoisted, rem_body) =
                    hoist_loop_invariants(ob, Some(var.as_str()), &outer_snapshot, folds);
                out.extend(hoisted);
                out.push(Stmt::ForRange {
                    var: var.clone(),
                    start: opt_expr(start, int_vars, float_vars, folds),
                    end: opt_expr(end, int_vars, float_vars, folds),
                    step: step.as_ref().map(|e| opt_expr(e, int_vars, float_vars, folds)),
                    body: rem_body,
                });
            }
            Stmt::Return { value } => {
                out.push(Stmt::Return {
                    value: value.as_ref().map(|e| opt_expr(e, int_vars, float_vars, folds)),
                });
                break; // dead code after unconditional return
            }
            Stmt::ExprStmt { expr } => out.push(Stmt::ExprStmt {
                expr: opt_expr(expr, int_vars, float_vars, folds),
            }),
            other => out.push(other.clone()),
        }
    }
    out
}

fn opt_expr(
    expr: &Expr,
    int_vars: &HashMap<String, bool>,
    float_vars: &std::collections::HashSet<String>,
    folds: &mut usize,
) -> Expr {
    match expr {
        Expr::UnaryOp { op, expr: inner } => {
            let e = opt_expr(inner, int_vars, float_vars, folds);
            match (*op, &e) {
                (UnaryOp::Neg, Expr::IntLit { value }) => {
                    *folds += 1;
                    Expr::IntLit {
                        value: value.wrapping_neg(),
                    }
                }
                (UnaryOp::Neg, Expr::FloatLit { value }) => {
                    *folds += 1;
                    Expr::FloatLit { value: -value }
                }
                (UnaryOp::Not, Expr::BoolLit { value }) => {
                    *folds += 1;
                    Expr::BoolLit { value: !value }
                }
                (UnaryOp::BitNot, Expr::IntLit { value }) => {
                    *folds += 1;
                    Expr::IntLit { value: !value }
                }
                _ => Expr::UnaryOp {
                    op: *op,
                    expr: Box::new(e),
                },
            }
        }
        Expr::BinOp { op, lhs, rhs } => {
            let l = opt_expr(lhs, int_vars, float_vars, folds);
            let r = opt_expr(rhs, int_vars, float_vars, folds);
            if let (Expr::IntLit { value: a }, Expr::IntLit { value: b }) = (&l, &r) {
                let folded = match op {
                    BinOp::Add => Some(Expr::IntLit {
                        value: a.wrapping_add(*b),
                    }),
                    BinOp::Sub => Some(Expr::IntLit {
                        value: a.wrapping_sub(*b),
                    }),
                    BinOp::Mul => Some(Expr::IntLit {
                        value: a.wrapping_mul(*b),
                    }),
                    BinOp::Div if *b != 0 && !(*a == i64::MIN && *b == -1) => {
                        Some(Expr::IntLit { value: a / b })
                    }
                    BinOp::Mod if *b != 0 && !(*a == i64::MIN && *b == -1) => {
                        Some(Expr::IntLit { value: a % b })
                    }
                    BinOp::BitAnd => Some(Expr::IntLit { value: a & b }),
                    BinOp::BitOr => Some(Expr::IntLit { value: a | b }),
                    BinOp::BitXor => Some(Expr::IntLit { value: a ^ b }),
                    BinOp::Shl => Some(Expr::IntLit {
                        value: a.wrapping_shl(*b as u32),
                    }),
                    BinOp::Shr => Some(Expr::IntLit {
                        value: a.wrapping_shr(*b as u32),
                    }),
                    BinOp::Eq => Some(Expr::BoolLit { value: a == b }),
                    BinOp::Ne => Some(Expr::BoolLit { value: a != b }),
                    BinOp::Lt => Some(Expr::BoolLit { value: a < b }),
                    BinOp::Le => Some(Expr::BoolLit { value: a <= b }),
                    BinOp::Gt => Some(Expr::BoolLit { value: a > b }),
                    BinOp::Ge => Some(Expr::BoolLit { value: a >= b }),
                    _ => None,
                };
                if let Some(res) = folded {
                    *folds += 1;
                    return res;
                }
            }
            if let (Expr::FloatLit { value: a }, Expr::FloatLit { value: b }) = (&l, &r) {
                let folded = match op {
                    BinOp::Add => Some(Expr::FloatLit { value: a + b }),
                    BinOp::Sub => Some(Expr::FloatLit { value: a - b }),
                    BinOp::Mul => Some(Expr::FloatLit { value: a * b }),
                    BinOp::Div => Some(Expr::FloatLit { value: a / b }),
                    BinOp::Eq => Some(Expr::BoolLit { value: a == b }),
                    BinOp::Ne => Some(Expr::BoolLit { value: a != b }),
                    BinOp::Lt => Some(Expr::BoolLit { value: a < b }),
                    BinOp::Le => Some(Expr::BoolLit { value: a <= b }),
                    BinOp::Gt => Some(Expr::BoolLit { value: a > b }),
                    BinOp::Ge => Some(Expr::BoolLit { value: a >= b }),
                    _ => None,
                };
                if let Some(res) = folded {
                    *folds += 1;
                    return res;
                }
            }
            // Algebraic identities & strength reduction strictly on provably pure integer operands
            // (never rewrites float ops to integer Shl or drops side effects / NaN semantics)
            match (*op, &l, &r) {
                (BinOp::Add, _, Expr::IntLit { value: 0 }) if is_pure_int_expr(&l, int_vars) => {
                    *folds += 1;
                    return l;
                }
                (BinOp::Add, Expr::IntLit { value: 0 }, _) if is_pure_int_expr(&r, int_vars) => {
                    *folds += 1;
                    return r;
                }
                (BinOp::Sub, _, Expr::IntLit { value: 0 }) if is_pure_int_expr(&l, int_vars) => {
                    *folds += 1;
                    return l;
                }
                (BinOp::Mul, _, Expr::IntLit { value: 1 }) if is_pure_int_expr(&l, int_vars) => {
                    *folds += 1;
                    return l;
                }
                (BinOp::Mul, Expr::IntLit { value: 1 }, _) if is_pure_int_expr(&r, int_vars) => {
                    *folds += 1;
                    return r;
                }
                (BinOp::Mul, _, Expr::IntLit { value: 0 }) if is_pure_int_expr(&l, int_vars) => {
                    *folds += 1;
                    return Expr::IntLit { value: 0 };
                }
                (BinOp::Mul, Expr::IntLit { value: 0 }, _) if is_pure_int_expr(&r, int_vars) => {
                    *folds += 1;
                    return Expr::IntLit { value: 0 };
                }
                // Pure integer x * 2^k -> x << k
                (BinOp::Mul, _, Expr::IntLit { value: k })
                    if *k > 1 && (*k as u64).is_power_of_two() && is_pure_int_expr(&l, int_vars) =>
                {
                    *folds += 1;
                    let shift = (*k as u64).trailing_zeros() as i64;
                    return Expr::BinOp {
                        op: BinOp::Shl,
                        lhs: Box::new(l),
                        rhs: Box::new(Expr::IntLit { value: shift }),
                    };
                }
                // Wave A3 (Option C): strictly IEEE-754 bit-exact FP power-of-two strength reduction.
                // Exact power-of-two reciprocal (`x / 2.0 -> x * 0.5`, `x / 4.0 -> x * 0.25`, etc.)
                // preserves NaN/Inf/subnormal/±0.0 bits and mixed int->float promotion identically.
                (BinOp::Div, _, Expr::FloatLit { value: d }) if is_exact_pow2_f64_div(*d) => {
                    *folds += 1;
                    return Expr::BinOp {
                        op: BinOp::Mul,
                        lhs: Box::new(l),
                        rhs: Box::new(Expr::FloatLit { value: 1.0 / *d }),
                    };
                }
                // `v * 2.0` / `2.0 * v` -> `v + v` strictly on provably float variables (zero subtree duplication,
                // IEEE-754 exact for normals/subnormals/±0.0/Inf/NaN, never alters int->float promotion).
                (BinOp::Mul, Expr::Var { name }, Expr::FloatLit { value: c })
                    if c.to_bits() == 2.0_f64.to_bits() && float_vars.contains(name) =>
                {
                    *folds += 1;
                    return Expr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(Expr::var(name.clone())),
                        rhs: Box::new(Expr::var(name.clone())),
                    };
                }
                (BinOp::Mul, Expr::FloatLit { value: c }, Expr::Var { name })
                    if c.to_bits() == 2.0_f64.to_bits() && float_vars.contains(name) =>
                {
                    *folds += 1;
                    return Expr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(Expr::var(name.clone())),
                        rhs: Box::new(Expr::var(name.clone())),
                    };
                }
                _ => {}
            }
            let built = Expr::BinOp {
                op: *op,
                lhs: Box::new(l),
                rhs: Box::new(r),
            };
            // Pass 5: Bounded E-Graph equality saturation on provably pure integer expression trees
            if is_pure_int_expr(&built, int_vars) && expr_node_count(&built) >= 4 {
                if let Some(eg_opt) = egraph_optimize_pure_int_expr(&built) {
                    *folds += 1;
                    return eg_opt;
                }
            }
            built
        }
        Expr::Call { callee, args } => Expr::Call {
            callee: callee.clone(),
            args: args.iter().map(|a| opt_expr(a, int_vars, float_vars, folds)).collect(),
        },
        Expr::Index { base, index } => Expr::Index {
            base: Box::new(opt_expr(base, int_vars, float_vars, folds)),
            index: Box::new(opt_expr(index, int_vars, float_vars, folds)),
        },
        Expr::Cast { expr: e, target } => Expr::Cast {
            expr: Box::new(opt_expr(e, int_vars, float_vars, folds)),
            target: *target,
        },
        Expr::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            let c = opt_expr(cond, int_vars, float_vars, folds);
            match c {
                Expr::BoolLit { value: true } => {
                    *folds += 1;
                    opt_expr(then_expr, int_vars, float_vars, folds)
                }
                Expr::BoolLit { value: false } => {
                    *folds += 1;
                    opt_expr(else_expr, int_vars, float_vars, folds)
                }
                other => Expr::Select {
                    cond: Box::new(other),
                    then_expr: Box::new(opt_expr(then_expr, int_vars, float_vars, folds)),
                    else_expr: Box::new(opt_expr(else_expr, int_vars, float_vars, folds)),
                },
            }
        }
        other => other.clone(),
    }
}

/// Low-level direct x86_64 machine-code assembler (System V AMD64 ABI).
#[derive(Default)]
pub struct X86Asm {
    pub buf: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Reg64 {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

const CALLEE_SAVED_POOL: [Reg64; 5] = [
    Reg64::Rbx,
    Reg64::R12,
    Reg64::R13,
    Reg64::R14,
    Reg64::R15,
];

/// Leaf functions allocate caller-saved `R8..R11` FIRST (zero push/pop overhead!),
/// then spill into callee-saved `RBX, R12..R15` (9 GP scalar registers total).
const LEAF_INT_POOL: [Reg64; 9] = [
    Reg64::R8,
    Reg64::R9,
    Reg64::R10,
    Reg64::R11,
    Reg64::Rbx,
    Reg64::R12,
    Reg64::R13,
    Reg64::R14,
    Reg64::R15,
];

/// Leaf functions allocate `XMM4..XMM15` (12 FP scalar registers; `XMM0..XMM3` reserved for
/// expression evaluation and AVX2/FMA vector lanes).
const LEAF_XMM_POOL: [u8; 12] = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

fn is_callee_saved(reg: Reg64) -> bool {
    matches!(
        reg,
        Reg64::Rbx | Reg64::R12 | Reg64::R13 | Reg64::R14 | Reg64::R15
    )
}

const ARG_INT_REGS: [Reg64; 6] = [
    Reg64::Rdi,
    Reg64::Rsi,
    Reg64::Rdx,
    Reg64::Rcx,
    Reg64::R8,
    Reg64::R9,
];

impl X86Asm {
    pub fn pos(&self) -> usize {
        self.buf.len()
    }

    pub fn emit(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    pub fn emit_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn emit_i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn emit_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn push_rbp(&mut self) {
        self.emit(&[0x55]);
    }

    pub fn mov_rbp_rsp(&mut self) {
        self.emit(&[0x48, 0x89, 0xE5]);
    }

    pub fn sub_rsp_imm32(&mut self, bytes: i32) -> usize {
        self.emit(&[0x48, 0x81, 0xEC]);
        let patch_at = self.pos();
        self.emit_i32(bytes);
        patch_at
    }

    pub fn leave_ret(&mut self) {
        self.emit(&[0xC9, 0xC3]);
    }

    pub fn ret(&mut self) {
        self.emit(&[0xC3]);
    }

    pub fn push_r64(&mut self, reg: Reg64) {
        let r = reg as u8;
        if r >= 8 {
            self.emit(&[0x41]);
        }
        self.emit(&[0x50 + (r & 7)]);
    }

    pub fn pop_r64(&mut self, reg: Reg64) {
        let r = reg as u8;
        if r >= 8 {
            self.emit(&[0x41]);
        }
        self.emit(&[0x58 + (r & 7)]);
    }

    pub fn sub_rsp_imm8(&mut self, bytes: u8) {
        self.emit(&[0x48, 0x83, 0xEC, bytes]);
    }

    pub fn add_rsp_imm8(&mut self, bytes: u8) {
        self.emit(&[0x48, 0x83, 0xC4, bytes]);
    }

    pub fn mov_r64_imm64(&mut self, reg: Reg64, imm: u64) {
        let r = reg as u8;
        if imm == 0 {
            // `xor r32, r32` (zero-extends to 64-bit, breaks dependency chain, 2-3 bytes)
            if r >= 8 {
                self.emit(&[0x45]);
            }
            let rr = r & 7;
            self.emit(&[0x31, 0xC0 | (rr << 3) | rr]);
        } else if imm <= u32::MAX as u64 {
            // `mov r32, imm32` (zero-extends to 64-bit, 5-6 bytes)
            if r >= 8 {
                self.emit(&[0x41]);
            }
            self.emit(&[0xB8 + (r & 7)]);
            self.emit_u32(imm as u32);
        } else if let Ok(s32) = i32::try_from(imm as i64) {
            // `mov r64, sign_extend(imm32)` (7 bytes)
            let rex = 0x48 | ((r >> 3) & 1);
            self.emit(&[rex, 0xC7, 0xC0 | (r & 7)]);
            self.emit_i32(s32);
        } else {
            let rex = 0x48 | ((r >> 3) & 1);
            self.emit(&[rex, 0xB8 + (r & 7)]);
            self.emit_u64(imm);
        }
    }

    pub fn mov_r64_r64(&mut self, dst: Reg64, src: Reg64) {
        if dst == src {
            return;
        }
        let d = dst as u8;
        let s = src as u8;
        let rex = 0x48 | (((s >> 3) & 1) << 2) | ((d >> 3) & 1);
        let modrm = 0xC0 | ((s & 7) << 3) | (d & 7);
        self.emit(&[rex, 0x89, modrm]);
    }

    /// Emit `alu dst, imm32` (`subop`: 0=add, 1=or, 4=and, 5=sub, 6=xor, 7=cmp).
    pub fn alu_r64_imm32(&mut self, subop: u8, dst: Reg64, imm: i32) {
        let d = dst as u8;
        let rex = 0x48 | ((d >> 3) & 1);
        let modrm = 0xC0 | ((subop & 7) << 3) | (d & 7);
        if let Ok(i8v) = i8::try_from(imm) {
            self.emit(&[rex, 0x83, modrm, i8v as u8]);
        } else {
            self.emit(&[rex, 0x81, modrm]);
            self.emit_i32(imm);
        }
    }

    pub fn add_r64_imm32(&mut self, dst: Reg64, imm: i32) {
        self.alu_r64_imm32(0, dst, imm);
    }

    pub fn sub_r64_imm32(&mut self, dst: Reg64, imm: i32) {
        self.alu_r64_imm32(5, dst, imm);
    }

    pub fn cmp_r64_imm32(&mut self, dst: Reg64, imm: i32) {
        self.alu_r64_imm32(7, dst, imm);
    }

    pub fn test_r64_imm32(&mut self, dst: Reg64, imm: i32) {
        let d = dst as u8;
        let rex = 0x48 | ((d >> 3) & 1);
        self.emit(&[rex, 0xF7, 0xC0 | (d & 7)]);
        self.emit_i32(imm);
    }

    /// Emit `op dst, src` (`opcode`: 0x01=add, 0x09=or, 0x21=and, 0x29=sub, 0x31=xor, 0x39=cmp, 0x85=test).
    pub fn alu_r64_r64(&mut self, opcode: u8, dst: Reg64, src: Reg64) {
        let d = dst as u8;
        let s = src as u8;
        let rex = 0x48 | (((s >> 3) & 1) << 2) | ((d >> 3) & 1);
        let modrm = 0xC0 | ((s & 7) << 3) | (d & 7);
        self.emit(&[rex, opcode, modrm]);
    }

    pub fn add_r64_r64(&mut self, dst: Reg64, src: Reg64) {
        self.alu_r64_r64(0x01, dst, src);
    }

    pub fn sub_r64_r64(&mut self, dst: Reg64, src: Reg64) {
        self.alu_r64_r64(0x29, dst, src);
    }

    pub fn and_r64_r64(&mut self, dst: Reg64, src: Reg64) {
        self.alu_r64_r64(0x21, dst, src);
    }

    pub fn or_r64_r64(&mut self, dst: Reg64, src: Reg64) {
        self.alu_r64_r64(0x09, dst, src);
    }

    pub fn xor_r64_r64(&mut self, dst: Reg64, src: Reg64) {
        self.alu_r64_r64(0x31, dst, src);
    }

    pub fn cmp_r64_r64(&mut self, lhs: Reg64, rhs: Reg64) {
        self.alu_r64_r64(0x39, lhs, rhs);
    }

    pub fn test_r64_r64(&mut self, a: Reg64, b: Reg64) {
        self.alu_r64_r64(0x85, a, b);
    }

    pub fn imul_r64_r64(&mut self, dst: Reg64, src: Reg64) {
        let d = dst as u8;
        let s = src as u8;
        let rex = 0x48 | (((d >> 3) & 1) << 2) | ((s >> 3) & 1);
        let modrm = 0xC0 | ((d & 7) << 3) | (s & 7);
        self.emit(&[rex, 0x0F, 0xAF, modrm]);
    }

    /// `idiv src` — signed 64-bit divide (REX.W). Dividend is `RAX:RDX`,
    /// quotient lands in `RAX`, remainder in `RDX`. Truncates toward zero;
    /// the remainder carries the dividend's sign (C/LLVM `srem` semantics).
    /// Raises #DE on divisor zero or on `i64::MIN / -1` overflow.
    pub fn idiv_r64(&mut self, src: Reg64) {
        let s = src as u8;
        let rex = 0x48 | ((s >> 3) & 1); // REX.W | REX.R (extends to R8..R15)
        let modrm = 0xC0 | ((s & 7) << 3); // reg field must be 0 (reserved)
        self.emit(&[rex, 0xF7, modrm]);
    }

    /// `div src` — unsigned 64-bit divide (REX.W). Dividend is `RAX:RDX`,
    /// quotient lands in `RAX`, remainder in `RDX`. Raises #DE on divisor zero
    /// or on a quotient that does not fit in 64 bits.
    pub fn div_r64(&mut self, src: Reg64) {
        let s = src as u8;
        let rex = 0x48 | ((s >> 3) & 1); // REX.W | REX.R (extends to R8..R15)
        let modrm = 0xC0 | ((s & 7) << 3); // reg field must be 0 (reserved)
        self.emit(&[rex, 0xF7, modrm]);
    }

    /// `imul dst, src, imm32` (uses 8-bit form `0x6B` when `imm` fits in `i8`, else `0x69`).
    pub fn imul_r64_r64_imm32(&mut self, dst: Reg64, src: Reg64, imm: i32) {
        let d = dst as u8;
        let s = src as u8;
        let rex = 0x48 | (((d >> 3) & 1) << 2) | ((s >> 3) & 1);
        let modrm = 0xC0 | ((d & 7) << 3) | (s & 7);
        if let Ok(i8v) = i8::try_from(imm) {
            self.emit(&[rex, 0x6B, modrm, i8v as u8]);
        } else {
            self.emit(&[rex, 0x69, modrm]);
            self.emit_i32(imm);
        }
    }

    /// `lea dst, [base + disp]` (handles RSP/R12 SIB and RBP/R13 disp8 encodings cleanly).
    pub fn lea_r64_base_disp(&mut self, dst: Reg64, base: Reg64, disp: i32) {
        if disp == 0 {
            self.mov_r64_r64(dst, base);
            return;
        }
        let d = dst as u8;
        let b = base as u8;
        let rex = 0x48 | (((d >> 3) & 1) << 2) | ((b >> 3) & 1);
        let needs_sib = (b & 7) == 4; // RSP / R12
        if let Ok(d8) = i8::try_from(disp) {
            self.emit(&[rex, 0x8D, 0x40 | ((d & 7) << 3) | (b & 7)]);
            if needs_sib {
                self.emit(&[0x24]);
            }
            self.emit(&[d8 as u8]);
        } else {
            self.emit(&[rex, 0x8D, 0x80 | ((d & 7) << 3) | (b & 7)]);
            if needs_sib {
                self.emit(&[0x24]);
            }
            self.emit_i32(disp);
        }
    }

    /// `cmovcc dst, src` (`cc`: 0x44=E, 0x45=NE, 0x4C=L, 0x4E=LE, 0x4F=G, 0x4D=GE).
    pub fn cmovcc_r64_r64(&mut self, cc: u8, dst: Reg64, src: Reg64) {
        let d = dst as u8;
        let s = src as u8;
        let rex = 0x48 | (((d >> 3) & 1) << 2) | ((s >> 3) & 1);
        let modrm = 0xC0 | ((d & 7) << 3) | (s & 7);
        self.emit(&[rex, 0x0F, cc, modrm]);
    }

    /// `shl/sar/shr dst, imm8` (`subop`: 4=shl, 5=shr, 7=sar).
    pub fn shift_r64_imm8(&mut self, subop: u8, dst: Reg64, shift: u8) {
        let d = dst as u8;
        let rex = 0x48 | ((d >> 3) & 1);
        let modrm = 0xC0 | ((subop & 7) << 3) | (d & 7);
        if shift == 1 {
            self.emit(&[rex, 0xD1, modrm]);
        } else {
            self.emit(&[rex, 0xC1, modrm, shift & 63]);
        }
    }

    /// `lea dst, [base + idx * (1<<scale_bits) + disp]` (`idx != Rsp`, `scale_bits in 0..=3`).
    pub fn lea_r64_sib_disp(&mut self, dst: Reg64, base: Reg64, idx: Reg64, scale_bits: u8, disp: i32) {
        debug_assert!(idx != Reg64::Rsp);
        let d = dst as u8;
        let b = base as u8;
        let x = idx as u8;
        let rex = 0x48 | (((d >> 3) & 1) << 2) | (((x >> 3) & 1) << 1) | ((b >> 3) & 1);
        let sib = ((scale_bits & 3) << 6) | ((x & 7) << 3) | (b & 7);
        if disp == 0 && (b & 7) != 5 {
            self.emit(&[rex, 0x8D, 0x04 | ((d & 7) << 3), sib]);
        } else if let Ok(d8) = i8::try_from(disp) {
            self.emit(&[rex, 0x8D, 0x44 | ((d & 7) << 3), sib, d8 as u8]);
        } else {
            self.emit(&[rex, 0x8D, 0x84 | ((d & 7) << 3), sib]);
            self.emit_i32(disp);
        }
    }

    /// Emit ModRM + SIB (+ disp8 when disp != 0 or base is Rbp/R13) for `[base + idx * (1<<scale_bits) + disp]`.
    fn emit_sib_indexed_disp(&mut self, reg_field: u8, base: Reg64, idx: Reg64, scale_bits: u8, disp: i8) {
        debug_assert!(idx != Reg64::Rsp);
        let b = base as u8;
        let x = idx as u8;
        let sib = ((scale_bits & 3) << 6) | ((x & 7) << 3) | (b & 7);
        if disp != 0 || (b & 7) == 5 {
            self.emit(&[0x44 | ((reg_field & 7) << 3), sib, disp as u8]);
        } else {
            self.emit(&[0x04 | ((reg_field & 7) << 3), sib]);
        }
    }

    /// Emit ModRM + SIB (+ disp8=0 when base is Rbp/R13) for `[base + idx * (1<<scale_bits)]`.
    fn emit_sib_indexed(&mut self, reg_field: u8, base: Reg64, idx: Reg64, scale_bits: u8) {
        self.emit_sib_indexed_disp(reg_field, base, idx, scale_bits, 0);
    }

    /// `mov dst, [base + idx*8]`
    pub fn load_indexed_i64(&mut self, dst: Reg64, base: Reg64, idx: Reg64) {
        let d = dst as u8;
        let b = base as u8;
        let x = idx as u8;
        let rex = 0x48 | (((d >> 3) & 1) << 2) | (((x >> 3) & 1) << 1) | ((b >> 3) & 1);
        self.emit(&[rex, 0x8B]);
        self.emit_sib_indexed(d, base, idx, 3);
    }

    /// `movsxd dst, dword [base + idx*4]`
    pub fn load_indexed_i32(&mut self, dst: Reg64, base: Reg64, idx: Reg64) {
        let d = dst as u8;
        let b = base as u8;
        let x = idx as u8;
        let rex = 0x48 | (((d >> 3) & 1) << 2) | (((x >> 3) & 1) << 1) | ((b >> 3) & 1);
        self.emit(&[rex, 0x63]);
        self.emit_sib_indexed(d, base, idx, 2);
    }

    /// `movzx dst, byte [base + idx*1]`
    pub fn load_indexed_u8(&mut self, dst: Reg64, base: Reg64, idx: Reg64) {
        let d = dst as u8;
        let b = base as u8;
        let x = idx as u8;
        let rex = 0x48 | (((d >> 3) & 1) << 2) | (((x >> 3) & 1) << 1) | ((b >> 3) & 1);
        self.emit(&[rex, 0x0F, 0xB6]);
        self.emit_sib_indexed(d, base, idx, 0);
    }

    /// `movsd xmm, [base + idx*8]`
    pub fn load_indexed_f64(&mut self, dst_xmm: u8, base: Reg64, idx: Reg64) {
        let b = base as u8;
        let x = idx as u8;
        self.emit(&[0xF2]);
        let rex = 0x40 | (((dst_xmm >> 3) & 1) << 2) | (((x >> 3) & 1) << 1) | ((b >> 3) & 1);
        if rex != 0x40 {
            self.emit(&[rex]);
        }
        self.emit(&[0x0F, 0x10]);
        self.emit_sib_indexed(dst_xmm, base, idx, 3);
    }

    /// `movss xmm, [base + idx*4]`
    pub fn load_indexed_f32(&mut self, dst_xmm: u8, base: Reg64, idx: Reg64) {
        let b = base as u8;
        let x = idx as u8;
        self.emit(&[0xF3]);
        let rex = 0x40 | (((dst_xmm >> 3) & 1) << 2) | (((x >> 3) & 1) << 1) | ((b >> 3) & 1);
        if rex != 0x40 {
            self.emit(&[rex]);
        }
        self.emit(&[0x0F, 0x10]);
        self.emit_sib_indexed(dst_xmm, base, idx, 2);
    }

    /// `mov [base + idx*8], src`
    pub fn store_indexed_i64(&mut self, base: Reg64, idx: Reg64, src: Reg64) {
        let s = src as u8;
        let b = base as u8;
        let x = idx as u8;
        let rex = 0x48 | (((s >> 3) & 1) << 2) | (((x >> 3) & 1) << 1) | ((b >> 3) & 1);
        self.emit(&[rex, 0x89]);
        self.emit_sib_indexed(s, base, idx, 3);
    }

    /// `mov dword [base + idx*4], src32`
    pub fn store_indexed_i32(&mut self, base: Reg64, idx: Reg64, src: Reg64) {
        let s = src as u8;
        let b = base as u8;
        let x = idx as u8;
        let rex = 0x40 | (((s >> 3) & 1) << 2) | (((x >> 3) & 1) << 1) | ((b >> 3) & 1);
        if rex != 0x40 {
            self.emit(&[rex]);
        }
        self.emit(&[0x89]);
        self.emit_sib_indexed(s, base, idx, 2);
    }

    /// `mov byte [base + idx*1], src8`
    pub fn store_indexed_u8(&mut self, base: Reg64, idx: Reg64, src: Reg64) {
        let s = src as u8;
        let b = base as u8;
        let x = idx as u8;
        let rex = 0x40 | (((s >> 3) & 1) << 2) | (((x >> 3) & 1) << 1) | ((b >> 3) & 1);
        if rex != 0x40 || s >= 4 {
            self.emit(&[rex]);
        }
        self.emit(&[0x88]);
        self.emit_sib_indexed(s, base, idx, 0);
    }

    /// `movsd [base + idx*8], src_xmm`
    pub fn store_indexed_f64(&mut self, base: Reg64, idx: Reg64, src_xmm: u8) {
        let b = base as u8;
        let x = idx as u8;
        self.emit(&[0xF2]);
        let rex = 0x40 | (((src_xmm >> 3) & 1) << 2) | (((x >> 3) & 1) << 1) | ((b >> 3) & 1);
        if rex != 0x40 {
            self.emit(&[rex]);
        }
        self.emit(&[0x0F, 0x11]);
        self.emit_sib_indexed(src_xmm, base, idx, 3);
    }

    /// `movss [base + idx*4], src_xmm`
    pub fn store_indexed_f32(&mut self, base: Reg64, idx: Reg64, src_xmm: u8) {
        let b = base as u8;
        let x = idx as u8;
        self.emit(&[0xF3]);
        let rex = 0x40 | (((src_xmm >> 3) & 1) << 2) | (((x >> 3) & 1) << 1) | ((b >> 3) & 1);
        if rex != 0x40 {
            self.emit(&[rex]);
        }
        self.emit(&[0x0F, 0x11]);
        self.emit_sib_indexed(src_xmm, base, idx, 2);
    }

    /// Generic SSE2 `prefix [REX] 0F opcode modrm(dst, src)`.
    pub fn sse2_xmm_xmm(&mut self, prefix: u8, opcode: u8, dst: u8, src: u8) {
        self.emit(&[prefix]);
        let rex = 0x40 | (((dst >> 3) & 1) << 2) | ((src >> 3) & 1);
        if rex != 0x40 {
            self.emit(&[rex]);
        }
        self.emit(&[0x0F, opcode, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
    }

    pub fn movapd_xmm(&mut self, dst: u8, src: u8) {
        if dst != src {
            self.sse2_xmm_xmm(0x66, 0x28, dst, src);
        }
    }

    pub fn addsd_xmm(&mut self, dst: u8, src: u8) {
        self.sse2_xmm_xmm(0xF2, 0x58, dst, src);
    }

    pub fn subsd_xmm(&mut self, dst: u8, src: u8) {
        self.sse2_xmm_xmm(0xF2, 0x5C, dst, src);
    }

    pub fn mulsd_xmm(&mut self, dst: u8, src: u8) {
        self.sse2_xmm_xmm(0xF2, 0x59, dst, src);
    }

    pub fn divsd_xmm(&mut self, dst: u8, src: u8) {
        self.sse2_xmm_xmm(0xF2, 0x5E, dst, src);
    }

    pub fn xorpd_xmm(&mut self, dst: u8, src: u8) {
        self.sse2_xmm_xmm(0x66, 0x57, dst, src);
    }

    pub fn ucomisd_xmm(&mut self, lhs: u8, rhs: u8) {
        self.sse2_xmm_xmm(0x66, 0x2E, lhs, rhs);
    }

    /// Emit 3-byte VEX prefix (`0xC4`) for AVX2/FMA instructions across all 16 YMM/GP regs.
    #[allow(clippy::too_many_arguments)]
    fn emit_vex3(
        &mut self,
        r_bit: u8,
        x_bit: u8,
        b_bit: u8,
        mmmmm: u8,
        w: u8,
        vvvv: u8,
        l: u8,
        pp: u8,
    ) {
        let b1 = (((!r_bit) & 1) << 7)
            | (((!x_bit) & 1) << 6)
            | (((!b_bit) & 1) << 5)
            | (mmmmm & 0x1F);
        let b2 = ((w & 1) << 7) | (((!vvvv) & 0xF) << 3) | ((l & 1) << 2) | (pp & 0x3);
        self.emit(&[0xC4, b1, b2]);
    }

    pub fn vzeroupper(&mut self) {
        self.emit(&[0xC5, 0xF8, 0x77]);
    }

    pub fn vxorpd_ymm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_vex3((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 0, s1, 1, 1);
        self.emit(&[0x57, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    pub fn vpxor_ymm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_vex3((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 0, s1, 1, 1);
        self.emit(&[0xEF, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    pub fn vmovupd_load_indexed(&mut self, dst_ymm: u8, base: Reg64, idx: Reg64) {
        let b = base as u8;
        let x = idx as u8;
        self.emit_vex3((dst_ymm >> 3) & 1, (x >> 3) & 1, (b >> 3) & 1, 1, 0, 0, 1, 1);
        self.emit(&[0x10]);
        self.emit_sib_indexed(dst_ymm, base, idx, 3);
    }

    pub fn vmovupd_store_indexed(&mut self, base: Reg64, idx: Reg64, src_ymm: u8) {
        let b = base as u8;
        let x = idx as u8;
        self.emit_vex3((src_ymm >> 3) & 1, (x >> 3) & 1, (b >> 3) & 1, 1, 0, 0, 1, 1);
        self.emit(&[0x11]);
        self.emit_sib_indexed(src_ymm, base, idx, 3);
    }

    pub fn vmovdqu_load_indexed(&mut self, dst_ymm: u8, base: Reg64, idx: Reg64) {
        let b = base as u8;
        let x = idx as u8;
        self.emit_vex3((dst_ymm >> 3) & 1, (x >> 3) & 1, (b >> 3) & 1, 1, 0, 0, 1, 2);
        self.emit(&[0x6F]);
        self.emit_sib_indexed(dst_ymm, base, idx, 3);
    }

    /// `vaddsd xmm{dst}, xmm{s1}, xmm{s2}` (3-operand VEX scalar f64 add).
    pub fn vaddsd_xmm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_vex3((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 0, s1, 0, 3);
        self.emit(&[0x58, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    /// `vsubsd xmm{dst}, xmm{s1}, xmm{s2}` (3-operand VEX scalar f64 sub).
    pub fn vsubsd_xmm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_vex3((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 0, s1, 0, 3);
        self.emit(&[0x5C, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    /// `vmulsd xmm{dst}, xmm{s1}, xmm{s2}` (3-operand VEX scalar f64 mul).
    pub fn vmulsd_xmm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_vex3((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 0, s1, 0, 3);
        self.emit(&[0x59, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    /// `vdivsd xmm{dst}, xmm{s1}, xmm{s2}` (3-operand VEX scalar f64 div).
    pub fn vdivsd_xmm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_vex3((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 0, s1, 0, 3);
        self.emit(&[0x5E, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    /// `vunpckhpd xmm{dst}, xmm{s1}, xmm{s2}` (extract upper f64 lane).
    pub fn vunpckhpd_xmm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_vex3((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 0, s1, 0, 1);
        self.emit(&[0x15, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    /// `vextractf128 xmm{dst}, ymm{src}, imm8` (MR encoding: reg=src, rm=dst).
    pub fn vextractf128_xmm_ymm(&mut self, dst_xmm: u8, src_ymm: u8, imm: u8) {
        self.emit_vex3((src_ymm >> 3) & 1, 0, (dst_xmm >> 3) & 1, 3, 0, 0, 1, 1);
        self.emit(&[0x19, 0xC0 | ((src_ymm & 7) << 3) | (dst_xmm & 7), imm]);
    }

    pub fn vaddpd_ymm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_vex3((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 0, s1, 1, 1);
        self.emit(&[0x58, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    pub fn vmulpd_ymm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_vex3((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 0, s1, 1, 1);
        self.emit(&[0x59, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    /// `vfmadd231pd dst, a, b` => `dst = a * b + dst` (4x f64 fused multiply-add).
    pub fn vfmadd231pd_ymm(&mut self, dst: u8, a: u8, b: u8) {
        self.emit_vex3((dst >> 3) & 1, 0, (b >> 3) & 1, 2, 1, a, 1, 1);
        self.emit(&[0xB8, 0xC0 | ((dst & 7) << 3) | (b & 7)]);
    }

    pub fn vpaddq_ymm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_vex3((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 0, s1, 1, 1);
        self.emit(&[0xD4, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    pub fn vbroadcastsd_ymm_xmm(&mut self, dst_ymm: u8, src_xmm: u8) {
        self.emit_vex3((dst_ymm >> 3) & 1, 0, (src_xmm >> 3) & 1, 2, 0, 0, 1, 1);
        self.emit(&[0x19, 0xC0 | ((dst_ymm & 7) << 3) | (src_xmm & 7)]);
    }

    /// Horizontal sum of 4xf64 lanes in `ymm0` -> scalar f64 in `xmm0` (clobbers `ymm0, ymm1`, ends with `vzeroupper`).
    pub fn hsum_ymm0_f64_to_xmm0(&mut self) {
        // vextractf128 xmm1, ymm0, 1
        self.emit_vex3(0, 0, 0, 3, 0, 0, 1, 1);
        self.emit(&[0x19, 0xC1, 0x01]);
        // vaddpd xmm0, xmm0, xmm1 (L=0)
        self.emit_vex3(0, 0, 0, 1, 0, 0, 0, 1);
        self.emit(&[0x58, 0xC1]);
        // vunpckhpd xmm1, xmm0, xmm0 (L=0)
        self.emit_vex3(0, 0, 0, 1, 0, 0, 0, 1);
        self.emit(&[0x15, 0xC8]);
        // vaddsd xmm0, xmm0, xmm1 (L=0, pp=3 F2)
        self.emit_vex3(0, 0, 0, 1, 0, 0, 0, 3);
        self.emit(&[0x58, 0xC1]);
        self.vzeroupper();
    }

    pub fn vmovupd_load_indexed_disp(&mut self, dst_ymm: u8, base: Reg64, idx: Reg64, disp: i8) {
        let b = base as u8;
        let x = idx as u8;
        self.emit_vex3((dst_ymm >> 3) & 1, (x >> 3) & 1, (b >> 3) & 1, 1, 0, 0, 1, 1);
        self.emit(&[0x10]);
        self.emit_sib_indexed_disp(dst_ymm, base, idx, 3, disp);
    }

    pub fn vmovupd_store_indexed_disp(&mut self, base: Reg64, idx: Reg64, src_ymm: u8, disp: i8) {
        let b = base as u8;
        let x = idx as u8;
        self.emit_vex3((src_ymm >> 3) & 1, (x >> 3) & 1, (b >> 3) & 1, 1, 0, 0, 1, 1);
        self.emit(&[0x11]);
        self.emit_sib_indexed_disp(src_ymm, base, idx, 3, disp);
    }

    /// `vaddpd ymm{dst}, ymm{s1}, [base + idx*8 + disp]` (fused 256-bit load + add).
    pub fn vaddpd_ymm_mem_indexed_disp(
        &mut self,
        dst: u8,
        s1: u8,
        base: Reg64,
        idx: Reg64,
        disp: i8,
    ) {
        let b = base as u8;
        let x = idx as u8;
        self.emit_vex3((dst >> 3) & 1, (x >> 3) & 1, (b >> 3) & 1, 1, 0, s1, 1, 1);
        self.emit(&[0x58]);
        self.emit_sib_indexed_disp(dst, base, idx, 3, disp);
    }

    /// `vfmadd231pd ymm{dst}, ymm{a}, [base + idx*8 + disp]` (`dst += a * mem`).
    pub fn vfmadd231pd_ymm_mem_indexed_disp(
        &mut self,
        dst: u8,
        a: u8,
        base: Reg64,
        idx: Reg64,
        disp: i8,
    ) {
        let b = base as u8;
        let x = idx as u8;
        self.emit_vex3((dst >> 3) & 1, (x >> 3) & 1, (b >> 3) & 1, 2, 1, a, 1, 1);
        self.emit(&[0xB8]);
        self.emit_sib_indexed_disp(dst, base, idx, 3, disp);
    }

    /// `vhaddpd ymm{dst}, ymm{s1}, ymm{s2}` (`VEX.256.66.0F.WIG 7C /r`).
    pub fn vhaddpd_ymm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_vex3((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 0, s1, 1, 1);
        self.emit(&[0x7C, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    /// `vperm2f128 ymm{dst}, ymm{s1}, ymm{s2}, imm8` (`VEX.256.66.0F3A.W0 06 /r ib`).
    pub fn vperm2f128_ymm(&mut self, dst: u8, s1: u8, s2: u8, imm8: u8) {
        self.emit_vex3((dst >> 3) & 1, 0, (s2 >> 3) & 1, 3, 0, s1, 1, 1);
        self.emit(&[0x06, 0xC0 | ((dst & 7) << 3) | (s2 & 7), imm8]);
    }

    /// Horizontal sum of 4 `ymm` accumulators `(c0, c1, c2, c3)` into one 256-bit `dst` =
    /// `[sum(c0), sum(c1), sum(c2), sum(c3)]`, using scratch `t0, t1, t2`.
    pub fn hsum4_ymm_f64(&mut self, dst: u8, c0: u8, c1: u8, c2: u8, c3: u8, t0: u8, t1: u8, t2: u8) {
        self.vhaddpd_ymm(t0, c0, c1);
        self.vhaddpd_ymm(t1, c2, c3);
        self.vperm2f128_ymm(t2, t0, t1, 0x20);
        self.vperm2f128_ymm(dst, t0, t1, 0x31);
        self.vaddpd_ymm(dst, t2, dst);
    }

    /// Pad code buffer to a power-of-two boundary using canonical multi-byte x86-64 NOPs.
    pub fn align_to(&mut self, align: usize) {
        if align <= 1 {
            return;
        }
        let rem = self.pos() % align;
        if rem == 0 {
            return;
        }
        let mut need = align - rem;
        const NOPS: [&[u8]; 9] = [
            &[0x90],
            &[0x66, 0x90],
            &[0x0F, 0x1F, 0x00],
            &[0x0F, 0x1F, 0x40, 0x00],
            &[0x0F, 0x1F, 0x44, 0x00, 0x00],
            &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
            &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00],
            &[0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
            &[0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
        ];
        while need > 0 {
            let chunk = need.min(9);
            self.emit(NOPS[chunk - 1]);
            need -= chunk;
        }
    }

    /// Emit 4-byte EVEX prefix (`0x62, P0, P1, P2`) for `zmm0..zmm15` (`R'=1, V'=1, z=0, b=0, aaa=0`).
    /// `mm`: 1=`0F`, 2=`0F38`, 3=`0F3A`. `ll`: 0=128b, 1=256b, 2=512b. `pp`: 0=none, 1=66, 2=F3, 3=F2.
    #[allow(clippy::too_many_arguments)]
    fn emit_evex(
        &mut self,
        r_bit: u8,
        x_bit: u8,
        b_bit: u8,
        mm: u8,
        w: u8,
        vvvv: u8,
        ll: u8,
        pp: u8,
    ) {
        let p0 = (((!r_bit) & 1) << 7)
            | (((!x_bit) & 1) << 6)
            | (((!b_bit) & 1) << 5)
            | (1 << 4)
            | (mm & 0x3);
        let p1 = ((w & 1) << 7)
            | (((!vvvv) & 0xF) << 3)
            | (1 << 2)
            | (pp & 0x3);
        let p2 = ((ll & 0x3) << 5) | (1 << 3);
        self.emit(&[0x62, p0, p1, p2]);
    }

    /// `vmovupd zmm{dst}, [base + idx*8 + disp_64x*64]` (AVX-512F 512-bit load, EVEX compressed `disp8*64`).
    pub fn vmovupd_zmm_load_indexed_disp64(
        &mut self,
        dst_zmm: u8,
        base: Reg64,
        idx: Reg64,
        disp_64x: i8,
    ) {
        let b = base as u8;
        let x = idx as u8;
        self.emit_evex((dst_zmm >> 3) & 1, (x >> 3) & 1, (b >> 3) & 1, 1, 1, 0, 2, 1);
        self.emit(&[0x10]);
        self.emit_sib_indexed_disp(dst_zmm, base, idx, 3, disp_64x);
    }

    /// `vaddpd zmm{dst}, zmm{s1}, zmm{s2}` (AVX-512F 8x f64 add).
    pub fn vaddpd_zmm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_evex((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 1, s1, 2, 1);
        self.emit(&[0x58, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    /// `vaddpd zmm{dst}, zmm{s1}, [base + idx*8 + disp_64x*64]` (AVX-512F fused load+add, `disp8*64`).
    pub fn vaddpd_zmm_mem_indexed_disp64(
        &mut self,
        dst: u8,
        s1: u8,
        base: Reg64,
        idx: Reg64,
        disp_64x: i8,
    ) {
        let b = base as u8;
        let x = idx as u8;
        self.emit_evex((dst >> 3) & 1, (x >> 3) & 1, (b >> 3) & 1, 1, 1, s1, 2, 1);
        self.emit(&[0x58]);
        self.emit_sib_indexed_disp(dst, base, idx, 3, disp_64x);
    }

    /// `vfmadd231pd zmm{dst}, zmm{a}, [base + idx*8 + disp_64x*64]` (`dst += a * mem`, `disp8*64`).
    pub fn vfmadd231pd_zmm_mem_indexed_disp64(
        &mut self,
        dst: u8,
        a: u8,
        base: Reg64,
        idx: Reg64,
        disp_64x: i8,
    ) {
        let b = base as u8;
        let x = idx as u8;
        self.emit_evex((dst >> 3) & 1, (x >> 3) & 1, (b >> 3) & 1, 2, 1, a, 2, 1);
        self.emit(&[0xB8]);
        self.emit_sib_indexed_disp(dst, base, idx, 3, disp_64x);
    }

    /// Fold 8x f64 lanes in `zmm0` into 4x f64 lanes in `ymm0` (clobbers `ymm1`).
    pub fn fold_zmm0_to_ymm0_f64(&mut self) {
        // vextractf64x4 ymm1, zmm0, 1 (`EVEX.512.66.0F3A.W1 1B /r 01`)
        self.emit_evex(0, 0, 0, 3, 1, 0, 2, 1);
        self.emit(&[0x1B, 0xC1, 0x01]);
        self.vaddpd_ymm(0, 0, 1);
    }

    /// `vmovupd [base + idx*8 + disp_64x*64], zmm{src}` (AVX-512F 512-bit store, `disp8*64`).
    pub fn vmovupd_zmm_store_indexed_disp64(
        &mut self,
        base: Reg64,
        idx: Reg64,
        src_zmm: u8,
        disp_64x: i8,
    ) {
        let b = base as u8;
        let x = idx as u8;
        self.emit_evex((src_zmm >> 3) & 1, (x >> 3) & 1, (b >> 3) & 1, 1, 1, 0, 2, 1);
        self.emit(&[0x11]);
        self.emit_sib_indexed_disp(src_zmm, base, idx, 3, disp_64x);
    }

    /// `vbroadcastsd zmm{dst}, xmm{src}` (AVX-512F broadcast 64-bit double to 8 lanes).
    pub fn vbroadcastsd_zmm_xmm(&mut self, dst_zmm: u8, src_xmm: u8) {
        self.emit_evex((dst_zmm >> 3) & 1, 0, (src_xmm >> 3) & 1, 2, 1, 0, 2, 1);
        self.emit(&[0x19, 0xC0 | ((dst_zmm & 7) << 3) | (src_xmm & 7)]);
    }

    /// `vfmadd231pd zmm{dst}, zmm{a}, zmm{b}` (`dst = a * b + dst`, 8x f64).
    pub fn vfmadd231pd_zmm(&mut self, dst: u8, a: u8, b: u8) {
        self.emit_evex((dst >> 3) & 1, 0, (b >> 3) & 1, 2, 1, a, 2, 1);
        self.emit(&[0xB8, 0xC0 | ((dst & 7) << 3) | (b & 7)]);
    }

    /// `vmulpd zmm{dst}, zmm{s1}, zmm{s2}` (8x f64 mul).
    pub fn vmulpd_zmm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_evex((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 1, s1, 2, 1);
        self.emit(&[0x59, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    /// `vsubpd zmm{dst}, zmm{s1}, zmm{s2}` (8x f64 sub).
    pub fn vsubpd_zmm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_evex((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 1, s1, 2, 1);
        self.emit(&[0x5C, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    /// `vdivpd zmm{dst}, zmm{s1}, zmm{s2}` (8x f64 div).
    pub fn vdivpd_zmm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_evex((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 1, s1, 2, 1);
        self.emit(&[0x5E, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    /// `vextractf64x4 ymm{dst}, zmm{src}, imm8` (MR encoding: reg=src, rm=dst).
    pub fn vextractf64x4_ymm_zmm(&mut self, dst_ymm: u8, src_zmm: u8, imm: u8) {
        self.emit_evex((src_zmm >> 3) & 1, 0, (dst_ymm >> 3) & 1, 3, 1, 0, 2, 1);
        self.emit(&[0x1B, 0xC0 | ((src_zmm & 7) << 3) | (dst_ymm & 7), imm]);
    }

    /// `vmaxpd ymm{dst}, ymm{s1}, ymm{s2}` (4x f64 max).
    pub fn vmaxpd_ymm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_vex3((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 0, s1, 1, 1);
        self.emit(&[0x5F, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    /// `vminpd ymm{dst}, ymm{s1}, ymm{s2}` (4x f64 min).
    pub fn vminpd_ymm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_vex3((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 0, s1, 1, 1);
        self.emit(&[0x5D, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    /// `vmaxpd zmm{dst}, zmm{s1}, zmm{s2}` (8x f64 max).
    pub fn vmaxpd_zmm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_evex((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 1, s1, 2, 1);
        self.emit(&[0x5F, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    /// `vminpd zmm{dst}, zmm{s1}, zmm{s2}` (8x f64 min).
    pub fn vminpd_zmm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_evex((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 1, s1, 2, 1);
        self.emit(&[0x5D, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    /// `vcvtps2pd zmm{dst}, ymmword [base + idx*4 + disp_32x*32]` (8x f32 -> 8x f64, TupleType HV `disp8*32`).
    pub fn vcvtps2pd_zmm_load_indexed_disp32(
        &mut self,
        dst_zmm: u8,
        base: Reg64,
        idx: Reg64,
        disp_32x: i8,
    ) {
        let b = base as u8;
        let x = idx as u8;
        self.emit_evex((dst_zmm >> 3) & 1, (x >> 3) & 1, (b >> 3) & 1, 1, 0, 0, 2, 0);
        self.emit(&[0x5A]);
        self.emit_sib_indexed_disp(dst_zmm, base, idx, 2, disp_32x);
    }

    /// `vpmovsxdq zmm{dst}, ymmword [base + idx*4 + disp_32x*32]` (8x i32 -> 8x i64, TupleType HVM `disp8*32`).
    pub fn vpmovsxdq_zmm_load_indexed_disp32(
        &mut self,
        dst_zmm: u8,
        base: Reg64,
        idx: Reg64,
        disp_32x: i8,
    ) {
        let b = base as u8;
        let x = idx as u8;
        self.emit_evex((dst_zmm >> 3) & 1, (x >> 3) & 1, (b >> 3) & 1, 2, 0, 0, 2, 1);
        self.emit(&[0x25]);
        self.emit_sib_indexed_disp(dst_zmm, base, idx, 2, disp_32x);
    }

    /// `vpaddq zmm{dst}, zmm{s1}, zmm{s2}` (8x i64 add).
    pub fn vpaddq_zmm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_evex((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 1, s1, 2, 1);
        self.emit(&[0xD4, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    /// Fold 8x i64 lanes in `zmm0` into 4x i64 lanes in `ymm0` (clobbers `ymm1`).
    pub fn fold_zmm0_to_ymm0_i64(&mut self) {
        // vextracti64x4 ymm1, zmm0, 1 (`EVEX.512.66.0F3A.W1 3B /r 01`)
        self.emit_evex(0, 0, 0, 3, 1, 0, 2, 1);
        self.emit(&[0x3B, 0xC1, 0x01]);
        self.vpaddq_ymm(0, 0, 1);
    }

    /// `movq xmm{dst}, rax`
    pub fn movq_xmm_rax(&mut self, dst_xmm: u8) {
        let rex = 0x48 | if dst_xmm >= 8 { 0x04 } else { 0 };
        self.emit(&[0x66, rex, 0x0F, 0x6E, 0xC0 | ((dst_xmm & 7) << 3)]);
    }

    fn emit_modrm_base(&mut self, reg: u8, base: Reg64) {
        let b = base as u8;
        let r = reg & 7;
        match b & 7 {
            4 => self.emit(&[0x00 | (r << 3) | 4, 0x24]),
            5 => self.emit(&[0x40 | (r << 3) | 5, 0x00]),
            low => self.emit(&[0x00 | (r << 3) | low]),
        }
    }

    /// `vmovupd zmm{dst}, [base]` (AVX-512F 512-bit unaligned load).
    pub fn vmovupd_zmm_load_base(&mut self, dst_zmm: u8, base: Reg64) {
        let b = base as u8;
        self.emit_evex((dst_zmm >> 3) & 1, 0, (b >> 3) & 1, 1, 1, 0, 2, 1);
        self.emit(&[0x10]);
        self.emit_modrm_base(dst_zmm, base);
    }

    /// `vmovupd [base], zmm{src}` (AVX-512F 512-bit unaligned store).
    pub fn vmovupd_zmm_store_base(&mut self, base: Reg64, src_zmm: u8) {
        let b = base as u8;
        self.emit_evex((src_zmm >> 3) & 1, 0, (b >> 3) & 1, 1, 1, 0, 2, 1);
        self.emit(&[0x11]);
        self.emit_modrm_base(src_zmm, base);
    }

    /// `vbroadcastsd zmm{dst}, qword [base + idx*8]` (AVX-512F broadcast load).
    pub fn vbroadcastsd_zmm_mem_indexed(&mut self, dst_zmm: u8, base: Reg64, idx: Reg64) {
        let b = base as u8;
        let x = idx as u8;
        self.emit_evex((dst_zmm >> 3) & 1, (x >> 3) & 1, (b >> 3) & 1, 2, 1, 0, 2, 1);
        self.emit(&[0x19]);
        self.emit_sib_indexed(dst_zmm, base, idx, 3);
    }

    /// `vmovdqu ymm{dst}, [base + idx]` (AVX2 32-byte unaligned load, scale 1).
    pub fn vmovdqu_load_u8_indexed(&mut self, dst_ymm: u8, base: Reg64, idx: Reg64) {
        let b = base as u8;
        let x = idx as u8;
        self.emit_vex3((dst_ymm >> 3) & 1, (x >> 3) & 1, (b >> 3) & 1, 1, 0, 0, 1, 2);
        self.emit(&[0x6F]);
        self.emit_sib_indexed(dst_ymm, base, idx, 0);
    }

    /// `vmovdqu [base + idx], ymm{src}` (AVX2 32-byte unaligned store, scale 1).
    pub fn vmovdqu_store_u8_indexed(&mut self, base: Reg64, idx: Reg64, src_ymm: u8) {
        let b = base as u8;
        let x = idx as u8;
        self.emit_vex3((src_ymm >> 3) & 1, (x >> 3) & 1, (b >> 3) & 1, 1, 0, 0, 1, 2);
        self.emit(&[0x7F]);
        self.emit_sib_indexed(src_ymm, base, idx, 0);
    }

    /// `vpbroadcastb ymm{dst}, xmm{src}` (AVX2 broadcast low byte to 32 bytes).
    pub fn vpbroadcastb_ymm_xmm(&mut self, dst_ymm: u8, src_xmm: u8) {
        self.emit_vex3((dst_ymm >> 3) & 1, 0, (src_xmm >> 3) & 1, 2, 0, 0, 1, 1);
        self.emit(&[0x78, 0xC0 | ((dst_ymm & 7) << 3) | (src_xmm & 7)]);
    }

    /// `vpcmpeqb ymm{dst}, ymm{s1}, ymm{s2}` (AVX2 32x byte equality).
    pub fn vpcmpeqb_ymm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_vex3((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 0, s1, 1, 1);
        self.emit(&[0x74, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    /// `vpmovmskb eax, ymm{src}` (extract 32 sign bits to eax).
    pub fn vpmovmskb_eax_ymm(&mut self, src_ymm: u8) {
        self.emit_vex3(0, 0, (src_ymm >> 3) & 1, 1, 0, 0, 1, 1);
        self.emit(&[0xD7, 0xC0 | (src_ymm & 7)]);
    }

    /// `not eax` (32-bit bitwise invert, zero-extends to rax).
    pub fn not_eax(&mut self) {
        self.emit(&[0xF7, 0xD0]);
    }

    /// `popcnt eax, eax` (count set bits in eax, zero-extends to rax).
    pub fn popcnt_eax_eax(&mut self) {
        self.emit(&[0xF3, 0x0F, 0xB8, 0xC0]);
    }

    pub fn vmovdqu_load_indexed_disp(&mut self, dst_ymm: u8, base: Reg64, idx: Reg64, disp: i8) {
        let b = base as u8;
        let x = idx as u8;
        self.emit_vex3((dst_ymm >> 3) & 1, (x >> 3) & 1, (b >> 3) & 1, 1, 0, 0, 1, 2);
        self.emit(&[0x6F]);
        self.emit_sib_indexed_disp(dst_ymm, base, idx, 3, disp);
    }

    /// `vmovups ymm_dst, [base + idx*4 + disp]` (8x f32 unaligned load).
    pub fn vmovups_load_indexed_disp(&mut self, dst_ymm: u8, base: Reg64, idx: Reg64, disp: i8) {
        let b = base as u8;
        let x = idx as u8;
        self.emit_vex3((dst_ymm >> 3) & 1, (x >> 3) & 1, (b >> 3) & 1, 1, 0, 0, 1, 0);
        self.emit(&[0x10]);
        self.emit_sib_indexed_disp(dst_ymm, base, idx, 2, disp);
    }

    /// `vcvtps2pd ymm_dst, [base + idx*4 + disp]` (load 4x f32 and widen exact to 4x f64 in 1 instruction!).
    pub fn vcvtps2pd_load_indexed_disp(&mut self, dst_ymm: u8, base: Reg64, idx: Reg64, disp: i8) {
        let b = base as u8;
        let x = idx as u8;
        // VEX.256.0F.WIG 5A /r (map_sel=1, w=0, vvvv=0, l=1, pp=0)
        self.emit_vex3((dst_ymm >> 3) & 1, (x >> 3) & 1, (b >> 3) & 1, 1, 0, 0, 1, 0);
        self.emit(&[0x5A]);
        self.emit_sib_indexed_disp(dst_ymm, base, idx, 2, disp);
    }

    /// `vpmovsxdq ymm_dst, [base + idx*4 + disp]` (load 4x i32 and sign-extend to 4x i64 in 1 instruction!).
    pub fn vpmovsxdq_load_indexed_disp(&mut self, dst_ymm: u8, base: Reg64, idx: Reg64, disp: i8) {
        let b = base as u8;
        let x = idx as u8;
        self.emit_vex3((dst_ymm >> 3) & 1, (x >> 3) & 1, (b >> 3) & 1, 2, 0, 0, 1, 1);
        self.emit(&[0x25]);
        self.emit_sib_indexed_disp(dst_ymm, base, idx, 2, disp);
    }

    pub fn vxorps_ymm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_vex3((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 0, s1, 1, 0);
        self.emit(&[0x57, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    pub fn vaddps_ymm(&mut self, dst: u8, s1: u8, s2: u8) {
        self.emit_vex3((dst >> 3) & 1, 0, (s2 >> 3) & 1, 1, 0, s1, 1, 0);
        self.emit(&[0x58, 0xC0 | ((dst & 7) << 3) | (s2 & 7)]);
    }

    /// `vfmadd231ps dst, a, b` => `dst = a * b + dst` (8x f32 fused multiply-add, W=0).
    pub fn vfmadd231ps_ymm(&mut self, dst: u8, a: u8, b: u8) {
        self.emit_vex3((dst >> 3) & 1, 0, (b >> 3) & 1, 2, 0, a, 1, 1);
        self.emit(&[0xB8, 0xC0 | ((dst & 7) << 3) | (b & 7)]);
    }

    /// Horizontal sum of 8xf32 lanes in `ymm0` -> scalar f64 in `xmm0` (ends with `vzeroupper`).
    pub fn hsum_ymm0_f32_to_xmm0_f64(&mut self) {
        // vextractf128 xmm1, ymm0, 1
        self.emit_vex3(0, 0, 0, 3, 0, 0, 1, 1);
        self.emit(&[0x19, 0xC1, 0x01]);
        // vaddps xmm0, xmm0, xmm1 (L=0, pp=0)
        self.emit_vex3(0, 0, 0, 1, 0, 0, 0, 0);
        self.emit(&[0x58, 0xC1]);
        // vmovhlps xmm1, xmm1, xmm0 (L=0, pp=0, vvvv=1, op=0x12, modrm=0xC8)
        self.emit_vex3(0, 0, 0, 1, 0, 1, 0, 0);
        self.emit(&[0x12, 0xC8]);
        // vaddps xmm0, xmm0, xmm1
        self.emit_vex3(0, 0, 0, 1, 0, 0, 0, 0);
        self.emit(&[0x58, 0xC1]);
        // vshufps xmm1, xmm0, xmm0, 1 (L=0, pp=0, vvvv=0, op=0xC6, modrm=0xC8, imm8=1)
        self.emit_vex3(0, 0, 0, 1, 0, 0, 0, 0);
        self.emit(&[0xC6, 0xC8, 0x01]);
        // vaddss xmm0, xmm0, xmm1 (L=0, pp=2 F3, op=0x58, modrm=0xC1)
        self.emit_vex3(0, 0, 0, 1, 0, 0, 0, 2);
        self.emit(&[0x58, 0xC1]);
        self.vzeroupper();
        self.cvtss2sd_xmm0();
    }

    /// Horizontal sum of 4xi64 lanes in `ymm0` -> scalar i64 in `rax` (clobbers `ymm0, ymm1`, ends with `vzeroupper`).
    pub fn hsum_ymm0_i64_to_rax(&mut self) {
        // vextracti128 xmm1, ymm0, 1
        self.emit_vex3(0, 0, 0, 3, 0, 0, 1, 1);
        self.emit(&[0x39, 0xC1, 0x01]);
        // vpaddq xmm0, xmm0, xmm1 (L=0)
        self.emit_vex3(0, 0, 0, 1, 0, 0, 0, 1);
        self.emit(&[0xD4, 0xC1]);
        // vpsrldq xmm1, xmm0, 8 (L=0, vvvv=1, /3, rm=0)
        self.emit_vex3(0, 0, 0, 1, 0, 1, 0, 1);
        self.emit(&[0x73, 0xD8, 0x08]);
        // vpaddq xmm0, xmm0, xmm1 (L=0)
        self.emit_vex3(0, 0, 0, 1, 0, 0, 0, 1);
        self.emit(&[0xD4, 0xC1]);
        self.vzeroupper();
        self.movq_rax_xmm0();
    }

    /// `mov [rbp + disp], reg`
    pub fn store_rbp_r64(&mut self, disp: i32, reg: Reg64) {
        let r = reg as u8;
        let rex = 0x48 | (((r >> 3) & 1) << 2);
        let modrm = 0x85 | ((r & 7) << 3);
        self.emit(&[rex, 0x89, modrm]);
        self.emit_i32(disp);
    }

    /// `mov reg, [rbp + disp]`
    pub fn load_rbp_r64(&mut self, reg: Reg64, disp: i32) {
        let r = reg as u8;
        let rex = 0x48 | (((r >> 3) & 1) << 2);
        let modrm = 0x85 | ((r & 7) << 3);
        self.emit(&[rex, 0x8B, modrm]);
        self.emit_i32(disp);
    }

    /// `movsd [rbp + disp], xmm`
    pub fn store_rbp_xmm(&mut self, disp: i32, xmm: u8) {
        self.emit(&[0xF2]);
        if xmm >= 8 {
            self.emit(&[0x44]);
        }
        let modrm = 0x85 | ((xmm & 7) << 3);
        self.emit(&[0x0F, 0x11, modrm]);
        self.emit_i32(disp);
    }

    /// `movsd xmm, [rbp + disp]`
    pub fn load_rbp_xmm(&mut self, xmm: u8, disp: i32) {
        self.emit(&[0xF2]);
        if xmm >= 8 {
            self.emit(&[0x44]);
        }
        let modrm = 0x85 | ((xmm & 7) << 3);
        self.emit(&[0x0F, 0x10, modrm]);
        self.emit_i32(disp);
    }

    pub fn movq_xmm0_rax(&mut self) {
        self.emit(&[0x66, 0x48, 0x0F, 0x6E, 0xC0]);
    }

    pub fn movq_rax_xmm0(&mut self) {
        self.emit(&[0x66, 0x48, 0x0F, 0x7E, 0xC0]);
    }

    pub fn cvtsi2sd_xmm0_rax(&mut self) {
        self.emit(&[0xF2, 0x48, 0x0F, 0x2A, 0xC0]);
    }

    pub fn cvttsd2si_rax_xmm0(&mut self) {
        self.emit(&[0xF2, 0x48, 0x0F, 0x2C, 0xC0]);
    }

    pub fn cvtsd2ss_xmm0(&mut self) {
        self.emit(&[0xF2, 0x0F, 0x5A, 0xC0]);
    }

    pub fn cvtss2sd_xmm0(&mut self) {
        self.emit(&[0xF3, 0x0F, 0x5A, 0xC0]);
    }

    pub fn sqrtsd_xmm0(&mut self) {
        self.emit(&[0xF2, 0x0F, 0x51, 0xC0]);
    }

    pub fn jmp_rel32_placeholder(&mut self) -> usize {
        self.emit(&[0xE9]);
        let p = self.pos();
        self.emit_i32(0);
        p
    }

    pub fn jcc_rel32_placeholder(&mut self, cc: u8) -> usize {
        self.emit(&[0x0F, cc]);
        let p = self.pos();
        self.emit_i32(0);
        p
    }

    /// Emit a short (rel8) conditional jump: `0x7<cc> rel8`. Use when the branch target is
    /// within ±127 bytes (e.g. tight vector pre-headers / latches); otherwise fall back to
    /// `jcc_rel32_placeholder` + `patch_rel32`.
    ///
    /// Returns the patch site (the offset of the `rel8` displacement byte, i.e. the
    /// byte *after* the opcode). Patch it once the target is known with
    /// [`Self::patch_rel8`]; the displacement is measured from the next instruction
    /// (opcode + 1 byte) to the target.
    pub fn jcc_rel8_placeholder(&mut self, cc: u8) -> usize {
        self.emit(&[0x70 | (cc & 0x0F)]);
        let p = self.pos();
        self.emit(&[0x00]); // rel8 displacement placeholder
        p
    }

    /// Emit a short (rel8) unconditional jump: `0xEB rel8`.
    ///
    /// Returns the patch site (offset of the `rel8` displacement byte). Patch it
    /// with [`Self::patch_rel8`] once the target is known.
    pub fn jmp_rel8_placeholder(&mut self) -> usize {
        self.emit(&[0xEB]);
        let p = self.pos();
        self.emit(&[0x00]); // rel8 displacement placeholder
        p
    }

    /// Patch a `rel8` jump displacement emitted by [`Self::jcc_rel8_placeholder`] or
    /// [`Self::jmp_rel8_placeholder`]. `patch_at` is the offset of the displacement
    /// byte (the value returned by those helpers); the displacement is the signed
    /// distance from the byte *after* the displacement to `target_pos`.
    ///
    /// # Panics
    /// Panics if `patch_at` is out of bounds or the relative displacement does not
    /// fit in a signed byte (±127). Callers that cannot guarantee the range must use
    /// the `rel32` placeholder + [`Self::patch_rel32`] pair instead.
    pub fn patch_rel8(&mut self, patch_at: usize, target_pos: usize) {
        let next_ip = (patch_at + 1) as isize; // displacement is measured from the byte after it
        let rel = target_pos as isize - next_ip;
        if !(-128..=127).contains(&rel) {
            panic!("patch_rel8: rel8 displacement {rel} out of range (-128..=127)");
        }
        self.buf[patch_at] = rel as u8;
    }

    pub fn call_rel32_placeholder(&mut self) -> usize {
        self.emit(&[0xE8]);
        let p = self.pos();
        self.emit_i32(0);
        p
    }

    pub fn patch_rel32(&mut self, patch_at: usize, target_pos: usize) {
        let next_ip = (patch_at + 4) as isize;
        let rel = (target_pos as isize - next_ip) as i32;
        self.buf[patch_at..patch_at + 4].copy_from_slice(&rel.to_le_bytes());
    }

    pub fn patch_i32(&mut self, patch_at: usize, val: i32) {
        self.buf[patch_at..patch_at + 4].copy_from_slice(&val.to_le_bytes());
    }

    pub fn syscall(&mut self) {
        self.emit(&[0x0F, 0x05]);
    }
}

struct LoopCtx {
    break_patches: Vec<usize>,
    continue_patches: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LocalLoc {
    Stack(i32),
    Reg(Reg64),
    Xmm(u8),
}

/// Returns true if `expr` contains a division (PyMod/Mod/FloorDiv/Div) anywhere.
/// Used by the soundness gate to route division-containing branch conditions
/// through the general (correct) compile path, never a fast path that could
/// miscompile a divide-by-zero trap.
fn cond_contains_division(expr: &Expr) -> bool {
    match expr {
        Expr::BinOp { op, lhs, rhs } => {
            matches!(op, BinOp::PyMod | BinOp::Mod | BinOp::FloorDiv | BinOp::Div)
                || cond_contains_division(lhs)
                || cond_contains_division(rhs)
        }
        Expr::UnaryOp { expr, .. } => cond_contains_division(expr),
        Expr::Call { args, .. } => args.iter().any(cond_contains_division),
        Expr::Index { base, index } => cond_contains_division(base) || cond_contains_division(index),
        Expr::Cast { expr, .. } => cond_contains_division(expr),
        Expr::Select { cond, then_expr, else_expr } => {
            cond_contains_division(cond)
                || cond_contains_division(then_expr)
                || cond_contains_division(else_expr)
        }
        Expr::Len { expr } => cond_contains_division(expr),
        Expr::Field { base, .. } => cond_contains_division(base),
        Expr::SliceMake { ptr, len, .. } => {
            cond_contains_division(ptr) || cond_contains_division(len)
        }
        Expr::SliceSub { base, start, end } => {
            cond_contains_division(base)
                || cond_contains_division(start)
                || cond_contains_division(end)
        }
        Expr::OptionSome { value, .. }
        | Expr::ResultOk { value }
        | Expr::ResultErr { code: value }
        | Expr::IsSome { expr: value }
        | Expr::UnwrapOr { expr: value, .. } => cond_contains_division(value),
        Expr::OptionNone { .. } => false,
        Expr::ArenaVecNew { arena, initial_cap, .. } => {
            cond_contains_division(arena) || cond_contains_division(initial_cap)
        }
        Expr::DeoptOk { value, .. } => cond_contains_division(value),
        Expr::HostCallback { fn_ptr, args, .. } => {
            cond_contains_division(fn_ptr) || args.iter().any(cond_contains_division)
        }
        Expr::EnumMake { payload, .. } => {
            if let Some(p) = payload {
                cond_contains_division(p)
            } else {
                false
            }
        }
        Expr::EnumTag { expr } | Expr::EnumPayload { expr, .. } => cond_contains_division(expr),
        Expr::IntLit { .. }
        | Expr::FloatLit { .. }
        | Expr::BoolLit { .. }
        | Expr::StrLit { .. }
        | Expr::Var { .. } => false,
    }
}

fn avx2_fma_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn avx512f_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn scan_expr_weights(
    expr: &Expr,
    weight: usize,
    weights: &mut HashMap<String, usize>,
    float_vars: &mut HashSet<String>,
) {
    match expr {
        Expr::Var { name } => {
            *weights.entry(name.clone()).or_insert(0) += weight;
        }
        Expr::UnaryOp { expr, .. } => scan_expr_weights(expr, weight, weights, float_vars),
        Expr::BinOp { lhs, rhs, .. } => {
            scan_expr_weights(lhs, weight, weights, float_vars);
            scan_expr_weights(rhs, weight, weights, float_vars);
        }
        Expr::Call { args, .. } => {
            for a in args {
                scan_expr_weights(a, weight, weights, float_vars);
            }
        }
        Expr::Index { base, index } => {
            scan_expr_weights(base, weight, weights, float_vars);
            scan_expr_weights(index, weight, weights, float_vars);
        }
        Expr::Cast { expr, .. } => scan_expr_weights(expr, weight, weights, float_vars),
        Expr::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            scan_expr_weights(cond, weight, weights, float_vars);
            scan_expr_weights(then_expr, weight, weights, float_vars);
            scan_expr_weights(else_expr, weight, weights, float_vars);
        }
        _ => {}
    }
}

fn expr_might_be_float(
    expr: &Expr,
    float_vars: &HashSet<String>,
    float_ptr_vars: &HashSet<String>,
    fn_sigs: &HashMap<String, (Vec<PolyType>, PolyType)>,
) -> bool {
    match expr {
        Expr::FloatLit { .. } => true,
        Expr::Var { name } => float_vars.contains(name),
        Expr::Cast { target, .. } => target.is_float(),
        Expr::BinOp { op, lhs, rhs } => {
            !op.is_comparison()
                && !op.is_logical()
                && (expr_might_be_float(lhs, float_vars, float_ptr_vars, fn_sigs)
                    || expr_might_be_float(rhs, float_vars, float_ptr_vars, fn_sigs))
        }
        Expr::UnaryOp { op, expr } => {
            !matches!(op, UnaryOp::Not)
                && expr_might_be_float(expr, float_vars, float_ptr_vars, fn_sigs)
        }
        Expr::Index { base, .. } => match base.as_ref() {
            Expr::Var { name } => float_ptr_vars.contains(name),
            _ => true,
        },
        Expr::Call { callee, args } => {
            if callee == "sqrt" && args.len() == 1 {
                true
            } else if (callee == "abs" || callee == "fabs") && args.len() == 1 {
                expr_might_be_float(&args[0], float_vars, float_ptr_vars, fn_sigs)
            } else {
                fn_sigs
                    .get(callee)
                    .map(|(_, rt)| rt.is_float())
                    .unwrap_or(false)
            }
        }
        Expr::Select {
            then_expr,
            else_expr,
            ..
        } => {
            expr_might_be_float(then_expr, float_vars, float_ptr_vars, fn_sigs)
                || expr_might_be_float(else_expr, float_vars, float_ptr_vars, fn_sigs)
        }
        _ => false,
    }
}

fn scan_stmts_weights(
    stmts: &[Stmt],
    weight: usize,
    weights: &mut HashMap<String, usize>,
    float_vars: &mut HashSet<String>,
    float_ptr_vars: &HashSet<String>,
    fn_sigs: &HashMap<String, (Vec<PolyType>, PolyType)>,
) {
    for s in stmts {
        match s {
            Stmt::VarDecl { name, ty, init } => {
                if ty.map(|t| t.is_float()).unwrap_or_else(|| {
                    expr_might_be_float(init, float_vars, float_ptr_vars, fn_sigs)
                }) {
                    float_vars.insert(name.clone());
                }
                *weights.entry(name.clone()).or_insert(0) += weight;
                scan_expr_weights(init, weight, weights, float_vars);
            }
            Stmt::Assign { name, value } => {
                if expr_might_be_float(value, float_vars, float_ptr_vars, fn_sigs) {
                    float_vars.insert(name.clone());
                }
                *weights.entry(name.clone()).or_insert(0) += weight;
                scan_expr_weights(value, weight, weights, float_vars);
            }
            Stmt::IndexAssign {
                array,
                index,
                value,
            } => {
                *weights.entry(array.clone()).or_insert(0) += weight;
                scan_expr_weights(index, weight, weights, float_vars);
                scan_expr_weights(value, weight, weights, float_vars);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                scan_expr_weights(cond, weight, weights, float_vars);
                scan_stmts_weights(
                    then_body,
                    weight,
                    weights,
                    float_vars,
                    float_ptr_vars,
                    fn_sigs,
                );
                scan_stmts_weights(
                    else_body,
                    weight,
                    weights,
                    float_vars,
                    float_ptr_vars,
                    fn_sigs,
                );
            }
            Stmt::While { cond, body } => {
                let lw = weight.saturating_mul(10);
                scan_expr_weights(cond, lw, weights, float_vars);
                scan_stmts_weights(body, lw, weights, float_vars, float_ptr_vars, fn_sigs);
            }
            Stmt::ForRange {
                var,
                start,
                end,
                step,
                body,
            } => {
                let lw = weight.saturating_mul(10);
                *weights.entry(var.clone()).or_insert(0) += lw * 2;
                scan_expr_weights(start, weight, weights, float_vars);
                scan_expr_weights(end, lw, weights, float_vars);
                if let Some(st) = step {
                    scan_expr_weights(st, lw, weights, float_vars);
                }
                scan_stmts_weights(body, lw, weights, float_vars, float_ptr_vars, fn_sigs);
            }
            Stmt::Return { value } => {
                if let Some(e) = value {
                    scan_expr_weights(e, weight, weights, float_vars);
                }
            }
            Stmt::ExprStmt { expr } => scan_expr_weights(expr, weight, weights, float_vars),
            _ => {}
        }
    }
}

/// Frequency-weighted register allocator:
/// - Leaf functions: up to 9 GP regs (`R8..R11` caller-saved FIRST excluding incoming arg regs,
///   then `RBX, R12..R15`) + up to 12 XMM float regs (`XMM4..XMM15` excluding incoming float args).
/// - Non-leaf functions: 5 callee-saved GP regs (`RBX, R12..R15`); floats remain on stack across calls.
fn plan_register_allocations(
    func: &PolyFunction,
    fn_sigs: &HashMap<String, (Vec<PolyType>, PolyType)>,
) -> (HashMap<String, LocalLoc>, bool) {
    let is_leaf = !stmts_have_any_call(&func.body);
    let mut weights: HashMap<String, usize> = HashMap::new();
    let mut float_vars: HashSet<String> = HashSet::new();
    let mut float_ptr_vars: HashSet<String> = HashSet::new();
    let mut int_param_count = 0usize;
    let mut flt_param_count = 0usize;
    for p in &func.params {
        if p.ty.is_float() {
            float_vars.insert(p.name.clone());
            *weights.entry(p.name.clone()).or_insert(0) += 1;
            flt_param_count += 1;
        } else {
            if matches!(p.ty, PolyType::PtrF64 | PolyType::PtrF32) {
                float_ptr_vars.insert(p.name.clone());
            }
            *weights.entry(p.name.clone()).or_insert(0) += 1;
            int_param_count += 1;
        }
    }
    scan_stmts_weights(
        &func.body,
        1,
        &mut weights,
        &mut float_vars,
        &float_ptr_vars,
        fn_sigs,
    );

    let min_weight = if is_leaf { 1 } else { 2 };
    let mut plan: HashMap<String, LocalLoc> = HashMap::new();
    if is_leaf {
        // Fast path for pure single-return integer leaf functions (2..=6 int params, no Div/Mod/dynamic-shift/Index):
        // Pin params directly to their incoming SysV ABI registers (Rdi, Rsi, Rdx, R10 for param 3 so Rcx stays scratch, R8, R9)
        // so zero callee-saved registers are touched and 5/6 params need zero copy moves.
        fn expr_needs_rdx_rcx_or_mem(e: &Expr) -> bool {
            match e {
                Expr::Index { .. } | Expr::Call { .. } => true,
                Expr::UnaryOp { expr, .. } | Expr::Cast { expr, .. } => expr_needs_rdx_rcx_or_mem(expr),
                Expr::Select { cond, then_expr, else_expr } => {
                    expr_needs_rdx_rcx_or_mem(cond)
                        || expr_needs_rdx_rcx_or_mem(then_expr)
                        || expr_needs_rdx_rcx_or_mem(else_expr)
                }
                Expr::BinOp { op, lhs, rhs } => {
                    matches!(op, BinOp::Div | BinOp::Mod)
                        || (matches!(op, BinOp::Shl | BinOp::Shr) && !matches!(rhs.as_ref(), Expr::IntLit { .. }))
                        || expr_needs_rdx_rcx_or_mem(lhs)
                        || expr_needs_rdx_rcx_or_mem(rhs)
                }
                _ => false,
            }
        }
        let pure_single_ret_leaf = func.body.len() == 1
            && flt_param_count == 0
            && (2..=6).contains(&int_param_count)
            && matches!(&func.body[0], Stmt::Return { value: Some(v) } if !expr_needs_rdx_rcx_or_mem(v));
        if pure_single_ret_leaf {
            const LEAF_PARAM_REGS: [Reg64; 6] = [
                Reg64::Rdi,
                Reg64::Rsi,
                Reg64::Rdx,
                Reg64::R10,
                Reg64::R8,
                Reg64::R9,
            ];
            for (i, p) in func.params.iter().enumerate() {
                plan.insert(p.name.clone(), LocalLoc::Reg(LEAF_PARAM_REGS[i]));
            }
            return (plan, is_leaf);
        }

        // Avoid assigning caller-saved R8/R9 if incoming args arrive in R8/R9 (int_param_count >= 5/6)
        let int_pool: Vec<Reg64> = LEAF_INT_POOL
            .iter()
            .copied()
            .filter(|r| match r {
                Reg64::R8 => int_param_count < 5,
                Reg64::R9 => int_param_count < 6,
                _ => true,
            })
            .collect();
        // Pass 1: Poletto–Sarkar live-range interval allocator with physical reg reuse across disjoint loops!
        for (name, reg) in allocate_intervals_reuse(func, &float_vars, false, min_weight, &int_pool) {
            plan.insert(name, LocalLoc::Reg(reg));
        }

        // Allocate leaf float locals into XMM4..XMM15 with disjoint-lifetime reuse
        let min_xmm = 4usize.max(flt_param_count) as u8;
        let xmm_pool: Vec<u8> = LEAF_XMM_POOL
            .iter()
            .copied()
            .filter(|&x| x >= min_xmm)
            .collect();
        for (name, xmm) in allocate_intervals_reuse(func, &float_vars, true, 1, &xmm_pool) {
            plan.insert(name, LocalLoc::Xmm(xmm));
        }
    } else {
        for (name, reg) in
            allocate_intervals_reuse(func, &float_vars, false, min_weight, &CALLEE_SAVED_POOL)
        {
            plan.insert(name, LocalLoc::Reg(reg));
        }
    }
    (plan, is_leaf)
}

#[derive(Clone, Copy)]
enum CmpFlagCc {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpFlagCc {
    fn from_binop(op: BinOp) -> Option<Self> {
        match op {
            BinOp::Eq => Some(Self::Eq),
            BinOp::Ne => Some(Self::Ne),
            BinOp::Lt => Some(Self::Lt),
            BinOp::Le => Some(Self::Le),
            BinOp::Gt => Some(Self::Gt),
            BinOp::Ge => Some(Self::Ge),
            _ => None,
        }
    }

    fn flip(self) -> Self {
        match self {
            Self::Eq => Self::Eq,
            Self::Ne => Self::Ne,
            Self::Lt => Self::Gt,
            Self::Le => Self::Ge,
            Self::Gt => Self::Lt,
            Self::Ge => Self::Le,
        }
    }

    /// x86 `jcc rel32` opcode byte (`0F <byte>`) when the condition is FALSE (for branch-if-false).
    fn jcc_if_false(self) -> u8 {
        match self {
            Self::Eq => 0x85, // jne
            Self::Ne => 0x84, // je
            Self::Lt => 0x8D, // jge
            Self::Le => 0x8F, // jg
            Self::Gt => 0x8E, // jle
            Self::Ge => 0x8C, // jl
        }
    }

    /// x86 `jcc rel32` opcode byte (`0F <byte>`) when the condition is TRUE (for branch-if-true).
    fn jcc_if_true(self) -> u8 {
        match self {
            Self::Eq => 0x84, // je
            Self::Ne => 0x85, // jne
            Self::Lt => 0x8C, // jl
            Self::Le => 0x8E, // jle
            Self::Gt => 0x8F, // jg
            Self::Ge => 0x8D, // jge
        }
    }

    /// x86 `cmovcc` opcode byte (`0F <byte>`) when the condition is TRUE.
    fn cmov_if_true(self) -> u8 {
        match self {
            Self::Eq => 0x44, // cmove
            Self::Ne => 0x45, // cmovne
            Self::Lt => 0x4C, // cmovl
            Self::Le => 0x4E, // cmovle
            Self::Gt => 0x4F, // cmovg
            Self::Ge => 0x4D, // cmovge
        }
    }
}

fn expr_contains_select(expr: &Expr) -> bool {
    match expr {
        Expr::Select { .. } => true,
        Expr::UnaryOp { expr, .. } | Expr::Cast { expr, .. } => expr_contains_select(expr),
        Expr::BinOp { lhs, rhs, .. } => expr_contains_select(lhs) || expr_contains_select(rhs),
        Expr::Index { base, index } => expr_contains_select(base) || expr_contains_select(index),
        Expr::Call { args, .. } => args.iter().any(expr_contains_select),
        _ => false,
    }
}

fn expr_contains_call(expr: &Expr) -> bool {
    match expr {
        Expr::Call { .. } => true,
        Expr::UnaryOp { expr, .. } | Expr::Cast { expr, .. } => expr_contains_call(expr),
        Expr::BinOp { lhs, rhs, .. } => expr_contains_call(lhs) || expr_contains_call(rhs),
        Expr::Index { base, index } => expr_contains_call(base) || expr_contains_call(index),
        Expr::Select {
            cond,
            then_expr,
            else_expr,
        } => expr_contains_call(cond) || expr_contains_call(then_expr) || expr_contains_call(else_expr),
        _ => false,
    }
}

fn collect_loop_f64_consts_expr(expr: &Expr, out: &mut Vec<u64>) {
    match expr {
        Expr::FloatLit { value } => {
            let bits = value.to_bits();
            // Skip +0.0 (handled via xorpd)
            if bits != 0 && !out.contains(&bits) {
                out.push(bits);
            }
        }
        Expr::UnaryOp { expr, .. } | Expr::Cast { expr, .. } => {
            collect_loop_f64_consts_expr(expr, out);
        }
        Expr::BinOp { op, lhs, rhs } => {
            // Skip 2.0 only when it is a direct factor of `BinOp::Mul` (strength-reduced to `addsd x, x`),
            // while still hoisting `2.0` when used in `Sub`/`Add`/`Div` (e.g. `px * 0.0075 - 2.0`).
            let skip_l = *op == BinOp::Mul
                && matches!(lhs.as_ref(), Expr::FloatLit { value } if value.to_bits() == 2.0_f64.to_bits());
            let skip_r = *op == BinOp::Mul
                && matches!(rhs.as_ref(), Expr::FloatLit { value } if value.to_bits() == 2.0_f64.to_bits());
            if !skip_l {
                collect_loop_f64_consts_expr(lhs, out);
            }
            if !skip_r {
                collect_loop_f64_consts_expr(rhs, out);
            }
        }
        Expr::Index { base, index } => {
            collect_loop_f64_consts_expr(base, out);
            collect_loop_f64_consts_expr(index, out);
        }
        Expr::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            collect_loop_f64_consts_expr(cond, out);
            collect_loop_f64_consts_expr(then_expr, out);
            collect_loop_f64_consts_expr(else_expr, out);
        }
        Expr::Call { args, .. } => {
            for a in args {
                collect_loop_f64_consts_expr(a, out);
            }
        }
        _ => {}
    }
}

fn collect_loop_f64_consts_stmts(stmts: &[Stmt], in_loop: bool, out: &mut Vec<u64>) {
    for s in stmts {
        match s {
            Stmt::VarDecl { init, .. } => {
                if in_loop {
                    collect_loop_f64_consts_expr(init, out);
                }
            }
            Stmt::Assign { value, .. } => {
                if in_loop {
                    collect_loop_f64_consts_expr(value, out);
                }
            }
            Stmt::IndexAssign { index, value, .. } => {
                if in_loop {
                    collect_loop_f64_consts_expr(index, out);
                    collect_loop_f64_consts_expr(value, out);
                }
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                if in_loop {
                    collect_loop_f64_consts_expr(cond, out);
                }
                collect_loop_f64_consts_stmts(then_body, in_loop, out);
                collect_loop_f64_consts_stmts(else_body, in_loop, out);
            }
            Stmt::While { cond, body } => {
                collect_loop_f64_consts_expr(cond, out);
                collect_loop_f64_consts_stmts(body, true, out);
            }
            Stmt::ForRange {
                start,
                end,
                step,
                body,
                ..
            } => {
                if in_loop {
                    collect_loop_f64_consts_expr(start, out);
                    collect_loop_f64_consts_expr(end, out);
                    if let Some(st) = step {
                        collect_loop_f64_consts_expr(st, out);
                    }
                }
                collect_loop_f64_consts_stmts(body, true, out);
            }
            Stmt::Return { value } => {
                if in_loop {
                    if let Some(v) = value {
                        collect_loop_f64_consts_expr(v, out);
                    }
                }
            }
            Stmt::ExprStmt { expr } => {
                if in_loop {
                    collect_loop_f64_consts_expr(expr, out);
                }
            }
            _ => {}
        }
    }
}

struct FnCompiler<'a> {
    asm: X86Asm,
    fn_sigs: &'a HashMap<String, (Vec<PolyType>, PolyType)>,
    local_call_patches: Vec<(usize, String)>,
    return_patches: Vec<usize>,
    reg_plan: HashMap<String, LocalLoc>,
    locals: HashMap<String, (LocalLoc, PolyType)>,
    next_slot: i32, // negative offset from rbp, e.g. -8, -16, ...
    free_temp_slots: Vec<i32>,
    has_stack_args: bool,
    is_leaf: bool,
    scratch_save_used: bool,
    barrett_divisors: HashMap<String, (Reg64, i32)>,
    hoisted_f64_consts: HashMap<u64, u8>,
    loops: Vec<LoopCtx>,
    ret_type: PolyType,
}

impl<'a> FnCompiler<'a> {
    fn alloc_slot(&mut self) -> i32 {
        self.next_slot -= 8;
        self.next_slot
    }

    fn alloc_temp_slot(&mut self) -> i32 {
        if let Some(s) = self.free_temp_slots.pop() {
            s
        } else {
            self.alloc_slot()
        }
    }

    fn free_temp_slot(&mut self, slot: i32) {
        self.free_temp_slots.push(slot);
    }

    /// Return all YMM registers in `0..16` that are NOT occupied by any planned or live
    /// `LocalLoc::Xmm` variable (`0..4` are always reserved as scratch and appear first).
    fn free_scratch_ymms(&self) -> Vec<u8> {
        let mut used = [false; 16];
        for loc in self.reg_plan.values() {
            if let LocalLoc::Xmm(x) = *loc {
                if (x as usize) < 16 {
                    used[x as usize] = true;
                }
            }
        }
        for (loc, _) in self.locals.values() {
            if let LocalLoc::Xmm(x) = *loc {
                if (x as usize) < 16 {
                    used[x as usize] = true;
                }
            }
        }
        for &x in self.hoisted_f64_consts.values() {
            if (x as usize) < 16 {
                used[x as usize] = true;
            }
        }
        (0u8..16).filter(|&r| !used[r as usize]).collect()
    }

    fn hoisted_f64_xmm(&self, fv: f64) -> Option<u8> {
        self.hoisted_f64_consts.get(&fv.to_bits()).copied()
    }

    fn load_f64_const_to_xmm(&mut self, dst: u8, fv: f64) {
        let bits = fv.to_bits();
        if bits == 0 {
            self.asm.xorpd_xmm(dst, dst);
        } else if let Some(&hx) = self.hoisted_f64_consts.get(&bits) {
            self.asm.movapd_xmm(dst, hx);
        } else {
            self.asm.mov_r64_imm64(Reg64::Rax, bits);
            self.asm.movq_xmm_rax(dst);
        }
    }

    fn hoist_leaf_f64_consts(&mut self, func: &PolyFunction) {
        if !self.is_leaf {
            return;
        }
        // Only hoist into high XMM regs in pure scalar leaf functions (no pointer/array params
        // that could enter AVX2/AVX-512 kernels), keeping `free_scratch_ymms()` consistent too.
        if func.params.iter().any(|p| p.ty.elem_type().is_some()) {
            return;
        }
        let mut consts = Vec::new();
        collect_loop_f64_consts_stmts(&func.body, false, &mut consts);
        if consts.is_empty() {
            return;
        }
        let free_high: Vec<u8> = self
            .free_scratch_ymms()
            .into_iter()
            .filter(|&r| r >= 4)
            .rev()
            .collect();
        for (bits, xmm) in consts.into_iter().take(4).zip(free_high.into_iter()) {
            self.asm.mov_r64_imm64(Reg64::Rax, bits);
            self.asm.movq_xmm_rax(xmm);
            self.hoisted_f64_consts.insert(bits, xmm);
        }
    }

    /// Pass 2: Hoist loop-invariant runtime divisor reciprocals (`M = u64::MAX / m`)
    /// into preheader slots for 5-cycle Barrett fastmod/fastdiv across both `ForRange` and `While` loops.
    /// Safe before 0-trip loop entry checks because `emit_barrett_preheader` guards `cmp div_reg, 2; jl bad`
    /// and writes sentinel `0` without executing `div` whenever `m < 2` (including `m == 0`).
    fn hoist_barrett_divisors(
        &mut self,
        body: &[Stmt],
        exclude_var: Option<&str>,
        body_mutated: &HashSet<String>,
    ) -> Vec<(String, i32)> {
        fn scan_e(e: &Expr, out: &mut Vec<String>) {
            match e {
                Expr::BinOp { op, lhs, rhs } => {
                    if matches!(op, BinOp::Div | BinOp::Mod | BinOp::FloorDiv | BinOp::PyMod) {
                        if let Expr::Var { name } = rhs.as_ref() {
                            if !out.contains(name) {
                                out.push(name.clone());
                            }
                        }
                    }
                    scan_e(lhs, out);
                    scan_e(rhs, out);
                }
                Expr::UnaryOp { expr, .. } | Expr::Cast { expr, .. } => scan_e(expr, out),
                Expr::Index { base, index } => {
                    scan_e(base, out);
                    scan_e(index, out);
                }
                Expr::Select { cond, then_expr, else_expr } => {
                    scan_e(cond, out);
                    scan_e(then_expr, out);
                    scan_e(else_expr, out);
                }
                Expr::Call { args, .. } => {
                    for a in args {
                        scan_e(a, out);
                    }
                }
                _ => {}
            }
        }
        fn collect_div_vars(stmts: &[Stmt], out: &mut Vec<String>) {
            for s in stmts {
                match s {
                    Stmt::VarDecl { init, .. } => scan_e(init, out),
                    Stmt::Assign { value, .. } => scan_e(value, out),
                    Stmt::IndexAssign { index, value, .. } => {
                        scan_e(index, out);
                        scan_e(value, out);
                    }
                    Stmt::If { cond, then_body, else_body } => {
                        scan_e(cond, out);
                        collect_div_vars(then_body, out);
                        collect_div_vars(else_body, out);
                    }
                    Stmt::While { cond, body } => {
                        scan_e(cond, out);
                        collect_div_vars(body, out);
                    }
                    Stmt::ForRange { body, .. } => collect_div_vars(body, out),
                    Stmt::Return { value } => {
                        if let Some(v) = value {
                            scan_e(v, out);
                        }
                    }
                    Stmt::ExprStmt { expr } => scan_e(expr, out),
                    _ => {}
                }
            }
        }
        let mut div_cands = Vec::new();
        collect_div_vars(body, &mut div_cands);
        let mut hoisted = Vec::new();
        for dname in div_cands.into_iter().take(2) {
            if exclude_var.is_some_and(|ex| ex == dname)
                || body_mutated.contains(&dname)
                || self.barrett_divisors.contains_key(&dname)
            {
                continue;
            }
            if let Some(&(LocalLoc::Reg(div_reg), ty)) = self.locals.get(&dname) {
                if !ty.is_float()
                    && !matches!(div_reg, Reg64::Rax | Reg64::Rcx | Reg64::Rdx | Reg64::Rdi)
                {
                    let magic_slot = self.alloc_temp_slot();
                    emit_barrett_preheader(&mut self.asm, div_reg, magic_slot);
                    self.barrett_divisors.insert(dname.clone(), (div_reg, magic_slot));
                    hoisted.push((dname, magic_slot));
                }
            }
        }
        hoisted
    }

    fn release_barrett_divisors(&mut self, hoisted: Vec<(String, i32)>) {
        for (dname, mslot) in hoisted {
            self.barrett_divisors.remove(&dname);
            self.free_temp_slot(mslot);
        }
    }

    fn alloc_local(&mut self, name: &str, ty: PolyType) -> LocalLoc {
        if let Some((loc, _)) = self.locals.get(name) {
            return *loc;
        }
        let loc = if let Some(&planned) = self.reg_plan.get(name) {
            match (ty.is_float(), planned) {
                (false, LocalLoc::Reg(r)) => LocalLoc::Reg(r),
                (true, LocalLoc::Xmm(x)) => LocalLoc::Xmm(x),
                _ => LocalLoc::Stack(self.alloc_slot()),
            }
        } else {
            LocalLoc::Stack(self.alloc_slot())
        };
        self.locals.insert(name.to_string(), (loc, ty));
        loc
    }

    fn store_local_r64(&mut self, loc: LocalLoc, src: Reg64) {
        match loc {
            LocalLoc::Reg(r) => self.asm.mov_r64_r64(r, src),
            LocalLoc::Stack(slot) => self.asm.store_rbp_r64(slot, src),
            LocalLoc::Xmm(x) => {
                self.asm.mov_r64_r64(Reg64::Rax, src);
                self.asm.cvtsi2sd_xmm0_rax();
                self.asm.movapd_xmm(x, 0);
            }
        }
    }

    fn load_local_r64(&mut self, dst: Reg64, loc: LocalLoc) {
        match loc {
            LocalLoc::Reg(r) => self.asm.mov_r64_r64(dst, r),
            LocalLoc::Stack(slot) => self.asm.load_rbp_r64(dst, slot),
            LocalLoc::Xmm(x) => {
                self.asm.movapd_xmm(0, x);
                self.asm.cvttsd2si_rax_xmm0();
                self.asm.mov_r64_r64(dst, Reg64::Rax);
            }
        }
    }

    fn load_local_xmm(&mut self, dst_xmm: u8, loc: LocalLoc) {
        match loc {
            LocalLoc::Xmm(x) => self.asm.movapd_xmm(dst_xmm, x),
            LocalLoc::Stack(slot) => self.asm.load_rbp_xmm(dst_xmm, slot),
            LocalLoc::Reg(r) => {
                self.asm.mov_r64_r64(Reg64::Rax, r);
                self.asm.movq_xmm0_rax();
                self.asm.movapd_xmm(dst_xmm, 0);
            }
        }
    }

    fn store_local_xmm(&mut self, loc: LocalLoc, src_xmm: u8) {
        match loc {
            LocalLoc::Xmm(x) => self.asm.movapd_xmm(x, src_xmm),
            LocalLoc::Stack(slot) => self.asm.store_rbp_xmm(slot, src_xmm),
            LocalLoc::Reg(r) => {
                self.asm.movapd_xmm(0, src_xmm);
                self.asm.movq_rax_xmm0();
                self.asm.mov_r64_r64(r, Reg64::Rax);
            }
        }
    }

    fn local_int_reg(&self, expr: &Expr) -> Option<Reg64> {
        if let Expr::Var { name } = expr {
            if let Some(&(LocalLoc::Reg(r), ty)) = self.locals.get(name) {
                if !ty.is_float() {
                    return Some(r);
                }
            }
        }
        None
    }

    fn local_float_xmm(&self, expr: &Expr) -> Option<u8> {
        if let Expr::Var { name } = expr {
            if let Some(&(LocalLoc::Xmm(x), ty)) = self.locals.get(name) {
                if ty.is_float() {
                    return Some(x);
                }
            }
        }
        None
    }

    fn expr_may_be_float(&self, expr: &Expr) -> bool {
        match expr {
            Expr::FloatLit { .. } => true,
            Expr::IntLit { .. } | Expr::BoolLit { .. } => false,
            Expr::Var { name } => self
                .locals
                .get(name)
                .map(|(_, t)| t.is_float())
                .unwrap_or(true),
            Expr::UnaryOp { op, expr } => {
                !matches!(op, UnaryOp::Not) && self.expr_may_be_float(expr)
            }
            Expr::BinOp { op, lhs, rhs } => {
                !op.is_comparison()
                    && !op.is_logical()
                    && (self.expr_may_be_float(lhs) || self.expr_may_be_float(rhs))
            }
            Expr::Call { callee, args } => {
                // Match compile_expr builtin interception precedence before fn_sigs lookup
                if callee == "sqrt" && args.len() == 1 {
                    true
                } else if (callee == "abs" || callee == "fabs") && args.len() == 1 {
                    self.expr_may_be_float(&args[0])
                } else if let Some((_, rt)) = self.fn_sigs.get(callee) {
                    rt.is_float()
                } else {
                    true
                }
            }
            Expr::Index { base, .. } => self
                .infer_expr_type(base)
                .elem_type()
                .map(|t| t.is_float())
                .unwrap_or(true),
            Expr::Cast { target, .. } => target.is_float(),
            Expr::Select {
                then_expr,
                else_expr,
                ..
            } => self.expr_may_be_float(then_expr) || self.expr_may_be_float(else_expr),
            _ => true,
        }
    }

    fn infer_expr_type(&self, expr: &Expr) -> PolyType {
        match expr {
            Expr::IntLit { .. } => PolyType::I64,
            Expr::FloatLit { .. } => PolyType::F64,
            Expr::BoolLit { .. } => PolyType::Bool,
            Expr::Var { name } => self
                .locals
                .get(name)
                .map(|(_, t)| *t)
                .unwrap_or(PolyType::I64),
            Expr::UnaryOp { op, expr } => match op {
                UnaryOp::Not => PolyType::Bool,
                _ => self.infer_expr_type(expr),
            },
            Expr::BinOp { op, lhs, rhs } => {
                if op.is_comparison() || op.is_logical() {
                    return PolyType::Bool;
                }
                let lt = self.infer_expr_type(lhs);
                let rt = self.infer_expr_type(rhs);
                if lt.is_float() || rt.is_float() {
                    PolyType::F64
                } else {
                    PolyType::I64
                }
            }
            Expr::Call { callee, args } => {
                if callee == "sqrt" && args.len() == 1 {
                    PolyType::F64
                } else if (callee == "abs" || callee == "fabs") && args.len() == 1 {
                    self.infer_expr_type(&args[0])
                } else if let Some((_, rt)) = self.fn_sigs.get(callee) {
                    *rt
                } else {
                    PolyType::I64
                }
            }
            Expr::Index { base, .. } => self
                .infer_expr_type(base)
                .elem_type()
                .unwrap_or(PolyType::I64),
            Expr::Cast { target, .. } => *target,
            Expr::Select { then_expr, .. } => self.infer_expr_type(then_expr),
            _ => PolyType::I64,
        }
    }

    /// Compile function into `out_asm` with automatic Pass 2 zero-frame leaf / small-function
    /// frame elimination when `next_slot == 0 && !has_stack_args`.
    fn compile_fn_into(
        &mut self,
        func: &PolyFunction,
        out_asm: &mut X86Asm,
        global_call_patches: &mut Vec<(usize, String)>,
    ) -> Result<()> {
        // Move System V AMD64 incoming register/stack args into dedicated locals (reg, xmm, or stack)
        let mut int_idx = 0usize;
        let mut flt_idx = 0usize;
        let mut stack_arg_off = 16i32;
        for p in &func.params {
            let loc = self.alloc_local(&p.name, p.ty);
            if p.ty.is_float() {
                if flt_idx < 8 {
                    if p.ty == PolyType::F32 {
                        // Promote incoming f32 in xmmN to f64 for uniform internal arithmetic
                        if flt_idx > 0 {
                            self.asm.emit(&[0xF3, 0x0F, 0x10, 0xC0 | (flt_idx as u8)]);
                        }
                        self.asm.cvtss2sd_xmm0();
                        self.store_local_xmm(loc, 0);
                    } else {
                        self.store_local_xmm(loc, flt_idx as u8);
                    }
                    flt_idx += 1;
                } else {
                    self.has_stack_args = true;
                    self.asm.load_rbp_r64(Reg64::Rax, stack_arg_off);
                    self.asm.movq_xmm0_rax();
                    self.store_local_xmm(loc, 0);
                    stack_arg_off += 8;
                }
            } else if int_idx < 6 {
                let reg = ARG_INT_REGS[int_idx];
                if p.ty == PolyType::I32 {
                    self.asm.mov_r64_r64(Reg64::Rax, reg);
                    self.asm.emit(&[0x48, 0x63, 0xC0]); // movsxd rax, eax
                    self.store_local_r64(loc, Reg64::Rax);
                } else if p.ty == PolyType::U32 {
                    self.asm.mov_r64_r64(Reg64::Rax, reg);
                    self.asm.emit(&[0x89, 0xC0]); // mov eax, eax
                    self.store_local_r64(loc, Reg64::Rax);
                } else {
                    self.store_local_r64(loc, reg);
                }
                int_idx += 1;
            } else {
                self.has_stack_args = true;
                self.asm.load_rbp_r64(Reg64::Rax, stack_arg_off);
                self.store_local_r64(loc, Reg64::Rax);
                stack_arg_off += 8;
            }
        }

        // Hoist loop-invariant f64 literals into free high XMM regs in pure scalar leaf functions.
        self.hoist_leaf_f64_consts(func);

        let body_len = func.body.len();
        let mut ended_with_return = false;
        for (idx, stmt) in func.body.iter().enumerate() {
            let is_last = idx + 1 == body_len;
            if is_last && matches!(stmt, Stmt::Return { .. }) {
                if let Stmt::Return { value } = stmt {
                    self.compile_return_value(value.as_ref())?;
                }
                ended_with_return = true;
            } else {
                let gemm_done = match self
                    .try_compile_avx2_gemm_transposed(stmt, &func.body[idx + 1..])?
                {
                    Some(p) => Some(p),
                    None => self.try_compile_avx512_gemm_nt(stmt, &func.body[idx + 1..])?,
                };
                self.compile_stmt(stmt)?;
                if let Some(done_patch) = gemm_done {
                    let done_pos = self.asm.pos();
                    self.asm.patch_rel32(done_patch, done_pos);
                }
            }
        }

        if !ended_with_return {
            if self.ret_type.is_float() {
                self.asm.xorpd_xmm(0, 0);
            } else {
                self.asm.mov_r64_imm64(Reg64::Rax, 0);
            }
        }

        // Patch all early returns to the shared epilogue at the end of `self.asm`
        let epilogue_pos = self.asm.pos();
        for rp in std::mem::take(&mut self.return_patches) {
            self.asm.patch_rel32(rp, epilogue_pos);
        }

        // Collect callee-saved GP registers actually used by this function
        let mut used_callee: Vec<Reg64> = self
            .locals
            .values()
            .filter_map(|(loc, _)| match *loc {
                LocalLoc::Reg(r) if is_callee_saved(r) => Some(r),
                _ => None,
            })
            .collect();
        used_callee.sort_by_key(|r| *r as u8);
        used_callee.dedup();

        let need_frame = self.next_slot < 0 || self.has_stack_args;
        if !need_frame {
            // Pass 2: Zero-frame leaf / small-function prologue & epilogue!
            for &r in &used_callee {
                out_asm.push_r64(r);
            }
            // System V AMD64: entry RSP is 8 mod 16; each push shifts by 8.
            // If function makes calls and pushed an even number of regs, subtract 8 to align RSP to 16.
            let pad_rsp = !self.is_leaf && (used_callee.len() % 2 == 0);
            if pad_rsp {
                out_asm.sub_rsp_imm8(8);
            }
            let body_base = out_asm.pos();
            out_asm.emit(&self.asm.buf);
            for (p, callee) in std::mem::take(&mut self.local_call_patches) {
                global_call_patches.push((body_base + p, callee));
            }
            if pad_rsp {
                out_asm.add_rsp_imm8(8);
            }
            for &r in used_callee.iter().rev() {
                out_asm.pop_r64(r);
            }
            out_asm.ret();
        } else {
            // Standard RBP frame with callee-saved register save slots placed below local slots
            let mut slot = self.next_slot;
            let mut save_slots: Vec<(Reg64, i32)> = Vec::with_capacity(used_callee.len());
            for &r in &used_callee {
                slot -= 8;
                save_slots.push((r, slot));
            }
            let aligned = ((-slot).max(0) + 15) & !15;
            out_asm.push_rbp();
            out_asm.mov_rbp_rsp();
            if aligned > 0 {
                if let Ok(a8) = u8::try_from(aligned) {
                    if a8 <= 127 {
                        out_asm.sub_rsp_imm8(a8);
                    } else {
                        out_asm.sub_rsp_imm32(aligned);
                    }
                } else {
                    out_asm.sub_rsp_imm32(aligned);
                }
            }
            for &(r, s) in &save_slots {
                out_asm.store_rbp_r64(s, r);
            }
            let body_base = out_asm.pos();
            out_asm.emit(&self.asm.buf);
            for (p, callee) in std::mem::take(&mut self.local_call_patches) {
                global_call_patches.push((body_base + p, callee));
            }
            for &(r, s) in save_slots.iter().rev() {
                out_asm.load_rbp_r64(r, s);
            }
            out_asm.leave_ret();
        }
        Ok(())
    }

    fn compile_return_value(&mut self, value: Option<&Expr>) -> Result<()> {
        if let Some(expr) = value {
            let got = self.compile_expr(expr)?;
            if self.ret_type.is_float() {
                if !got.is_float() {
                    self.asm.cvtsi2sd_xmm0_rax();
                }
                if self.ret_type == PolyType::F32 {
                    self.asm.cvtsd2ss_xmm0();
                }
            } else if got.is_float() {
                self.asm.cvttsd2si_rax_xmm0();
            }
        }
        Ok(())
    }

    /// Pass 1: Check if `cond` is a parity / bitmask zero check `(x % 2^s == 0)` or `(x & mask == 0)`
    /// (exact for all signed i64 including negative & i64::MIN!). Returns `(inner_expr, mask_i32, is_eq_zero)`.
    fn match_bitmask_zero_cond<'b>(&self, cond: &'b Expr) -> Option<(&'b Expr, i32, bool)> {
        let Expr::BinOp { op, lhs, rhs } = cond else {
            return None;
        };
        let is_eq_zero = match op {
            BinOp::Eq => true,
            BinOp::Ne => false,
            _ => return None,
        };
        let candidate = match (lhs.as_ref(), rhs.as_ref()) {
            (other, Expr::IntLit { value: 0 }) | (Expr::IntLit { value: 0 }, other) => other,
            _ => return None,
        };
        if let Expr::BinOp {
            op: inner_op,
            lhs: il,
            rhs: ir,
        } = candidate
        {
            match (inner_op, il.as_ref(), ir.as_ref()) {
                (BinOp::Mod | BinOp::PyMod, x, Expr::IntLit { value: k })
                    if !self.expr_may_be_float(x)
                        && *k > 1
                        && (*k as u64).is_power_of_two()
                        && *k <= (1i64 << 30) =>
                {
                    return Some((x, (*k - 1) as i32, is_eq_zero));
                }
                (BinOp::BitAnd, x, Expr::IntLit { value: m })
                | (BinOp::BitAnd, Expr::IntLit { value: m }, x)
                    if !self.expr_may_be_float(x) && *m >= 0 && i32::try_from(*m).is_ok() =>
                {
                    return Some((x, *m as i32, is_eq_zero));
                }
                _ => {}
            }
        }
        None
    }

    /// Emit EFLAGS for an integer/bitmask condition if possible, returning `(CmpFlagCc, clobbered_rax)`.
    /// When `clobbered_rax == false`, `RAX` is completely untouched (crucial for branchless CMOVcc!).
    fn try_emit_cond_flags(&mut self, cond: &Expr) -> Result<Option<(CmpFlagCc, bool)>> {
        // DEBUG GATE: force-defer ALL conditions to the general path.
        if cond_contains_division(cond) {
            eprintln!("[GATE] deferred condition containing division to general path");
            return Ok(None);
        }
        // Case A: `(x % 2^s == 0)` or `(x & mask == 0)` -> `test reg, mask`
        if let Some((x, mask, is_eq_zero)) = self.match_bitmask_zero_cond(cond) {
            let cc = if is_eq_zero { CmpFlagCc::Eq } else { CmpFlagCc::Ne };
            if let Some(rx) = self.local_int_reg(x) {
                self.asm.test_r64_imm32(rx, mask);
                return Ok(Some((cc, false)));
            }
            let xt = self.compile_expr(x)?;
            if xt.is_float() {
                return Err(PolyglotError::CodegenError(
                    "internal float/int mismatch in bitmask condition".into(),
                ));
            }
            self.asm.test_r64_imm32(Reg64::Rax, mask);
            return Ok(Some((cc, true)));
        }

        // Case B: Direct integer comparison `lhs <cmp> rhs`
        if let Expr::BinOp { op, lhs, rhs } = cond {
            if let Some(cc) = CmpFlagCc::from_binop(*op) {
                if !self.expr_may_be_float(lhs) && !self.expr_may_be_float(rhs) {
                    // B1: `reg <cmp> imm32` (zero moves, doesn't touch RAX!)
                    if let (Some(rl), Expr::IntLit { value: imm }) =
                        (self.local_int_reg(lhs), rhs.as_ref())
                    {
                        if let Ok(imm32) = i32::try_from(*imm) {
                            if imm32 == 0 && matches!(cc, CmpFlagCc::Eq | CmpFlagCc::Ne) {
                                self.asm.test_r64_r64(rl, rl);
                            } else {
                                self.asm.cmp_r64_imm32(rl, imm32);
                            }
                            return Ok(Some((cc, false)));
                        }
                    }
                    // B2: `imm32 <cmp> reg`
                    if let (Expr::IntLit { value: imm }, Some(rr)) =
                        (lhs.as_ref(), self.local_int_reg(rhs))
                    {
                        if let Ok(imm32) = i32::try_from(*imm) {
                            self.asm.cmp_r64_imm32(rr, imm32);
                            return Ok(Some((cc.flip(), false)));
                        }
                    }
                    // B3: `reg <cmp> reg` (zero moves, doesn't touch RAX!)
                    if let (Some(rl), Some(rr)) =
                        (self.local_int_reg(lhs), self.local_int_reg(rhs))
                    {
                        self.asm.cmp_r64_r64(rl, rr);
                        return Ok(Some((cc, false)));
                    }
                    // B4: `expr <cmp> imm32`
                    // SOUNDERNESS GATE (zero-build): if the LHS expression contains a
                    // division (PyMod/Mod/FloorDiv/Div), defer to the general compile path.
                    // The fast-path below emits `compile_expr(lhs)` which, for a non-power-of-
                    // two Python `%`, uses signed-magic truncating (C `%`) semantics — but the
                    // condition is tested against Python floor-mod parity, so a negative lhs
                    // diverges. Deferring makes div-by-zero a hard CodegenError, never silent.
                    if cond_contains_division(lhs) {
                        return Ok(None);
                    }
                    // B5: `expr <cmp> reg`
                    if let Some(rr) = self.local_int_reg(rhs) {
                        // SOUNDERNESS GATE: same as B4 — a division in the LHS defers.
                        if cond_contains_division(lhs) {
                            return Ok(None);
                        }
                        let lt = self.compile_expr(lhs)?;
                        if lt.is_float() {
                            return Err(PolyglotError::CodegenError(
                                "internal float/int mismatch in cmp-reg fastpath".into(),
                            ));
                        }
                        self.asm.cmp_r64_r64(Reg64::Rax, rr);
                        return Ok(Some((cc, true)));
                    }
                    if let Expr::IntLit { value: imm } = rhs.as_ref() {
                        if let Ok(imm32) = i32::try_from(*imm) {
                            let lt = self.compile_expr(lhs)?;
                            if lt.is_float() {
                                return Err(PolyglotError::CodegenError(
                                    "internal float/int mismatch in cmp fastpath".into(),
                                ));
                            }
                            if imm32 == 0 && matches!(cc, CmpFlagCc::Eq | CmpFlagCc::Ne) {
                                self.asm.test_r64_r64(Reg64::Rax, Reg64::Rax);
                            } else {
                                self.asm.cmp_r64_imm32(Reg64::Rax, imm32);
                            }
                            return Ok(Some((cc, true)));
                        }
                    }
                }
            }
        }

        // Case C: Integer register truthiness `if x`
        if let Some(rx) = self.local_int_reg(cond) {
            self.asm.test_r64_r64(rx, rx);
            return Ok(Some((CmpFlagCc::Ne, false)));
        }

        Ok(None)
    }

    /// Pass 1: Fused compare-and-branch (emits `cmp/test` + `jcc` directly, skipping `setcc; movzx; test`).
    fn compile_branch_if_false(&mut self, cond: &Expr) -> Result<usize> {
        // SOUNDERNESS GATE (zero-build): a branch condition containing a division
        // (PyMod/Mod/FloorDiv/Div) falls back to the general compile path so a
        // divide-by-zero trap is a hard CodegenError, never a silent miscompile.
        if cond_contains_division(cond) {
            self.compile_cond_to_rax(cond)?;
            self.asm.test_r64_r64(Reg64::Rax, Reg64::Rax);
            return Ok(self.asm.jcc_rel32_placeholder(0x84));
        }
        if let Some((cc, _)) = self.try_emit_cond_flags(cond)? {
            return Ok(self.asm.jcc_rel32_placeholder(cc.jcc_if_false()));
        }
        // Fused IEEE-754 NaN-safe float comparison branch: `a < b`, `a <= b`, `a > b`, `a >= b`
        if let Expr::BinOp { op, lhs, rhs } = cond {
            if matches!(op, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge)
                && (self.expr_may_be_float(lhs) || self.expr_may_be_float(rhs))
            {
                if let (Some(xl), Some(xr)) =
                    (self.local_float_xmm(lhs), self.local_float_xmm(rhs))
                {
                    match op {
                        BinOp::Lt => {
                            // true iff xr > xl (CF=0 && ZF=0 -> ja); false -> jbe (0x86)
                            self.asm.ucomisd_xmm(xr, xl);
                            return Ok(self.asm.jcc_rel32_placeholder(0x86));
                        }
                        BinOp::Le => {
                            // true iff xr >= xl (CF=0 -> jae); false -> jb (0x82)
                            self.asm.ucomisd_xmm(xr, xl);
                            return Ok(self.asm.jcc_rel32_placeholder(0x82));
                        }
                        BinOp::Gt => {
                            self.asm.ucomisd_xmm(xl, xr);
                            return Ok(self.asm.jcc_rel32_placeholder(0x86));
                        }
                        BinOp::Ge => {
                            self.asm.ucomisd_xmm(xl, xr);
                            return Ok(self.asm.jcc_rel32_placeholder(0x82));
                        }
                        _ => {}
                    }
                } else if self.local_float_xmm(rhs).is_some()
                    || matches!(rhs.as_ref(), Expr::FloatLit { .. })
                {
                    let lt = self.compile_expr(lhs)?;
                    if !lt.is_float() {
                        self.asm.cvtsi2sd_xmm0_rax();
                    }
                    let xr = if let Some(xr) = self.local_float_xmm(rhs) {
                        xr
                    } else if let Expr::FloatLit { value: fv } = rhs.as_ref() {
                        if let Some(hx) = self.hoisted_f64_xmm(*fv) {
                            hx
                        } else {
                            self.load_f64_const_to_xmm(1, *fv);
                            1
                        }
                    } else {
                        unreachable!()
                    };
                    match op {
                        BinOp::Lt => {
                            self.asm.ucomisd_xmm(xr, 0);
                            return Ok(self.asm.jcc_rel32_placeholder(0x86));
                        }
                        BinOp::Le => {
                            self.asm.ucomisd_xmm(xr, 0);
                            return Ok(self.asm.jcc_rel32_placeholder(0x82));
                        }
                        BinOp::Gt => {
                            self.asm.ucomisd_xmm(0, xr);
                            return Ok(self.asm.jcc_rel32_placeholder(0x86));
                        }
                        BinOp::Ge => {
                            self.asm.ucomisd_xmm(0, xr);
                            return Ok(self.asm.jcc_rel32_placeholder(0x82));
                        }
                        _ => {}
                    }
                }
            }
        }
        self.compile_cond_to_rax(cond)?;
        self.asm.test_r64_r64(Reg64::Rax, Reg64::Rax);
        Ok(self.asm.jcc_rel32_placeholder(0x84))
    }

    /// Fused compare-and-branch when `cond` is TRUE (used for direct conditional break/continue
    /// and bottom-tested loop back-edges). Strictly IEEE-754 NaN-safe (`ja`/`jae` never taken on NaN).
    fn compile_branch_if_true(&mut self, cond: &Expr) -> Result<usize> {
        // SOUNDERNESS GATE (mirror of compile_branch_if_false): a branch
        // condition containing a division (PyMod/Mod/FloorDiv/Div) falls back
        // to the general compile path so the remainder is computed correctly
        // and a divide-by-zero trap is a hard CodegenError, never a silent
        // miscompile. Without this gate a condition like `i % 3 == 0` took the
        // fused bitmask path (wrong for non-power-of-2 moduli) and miscompiled.
        if cond_contains_division(cond) {
            self.compile_cond_to_rax(cond)?;
            self.asm.test_r64_r64(Reg64::Rax, Reg64::Rax);
            return Ok(self.asm.jcc_rel32_placeholder(0x85));
        }
        if let Some((cc, _)) = self.try_emit_cond_flags(cond)? {
            return Ok(self.asm.jcc_rel32_placeholder(cc.jcc_if_true()));
        }
        if let Expr::BinOp { op, lhs, rhs } = cond {
            if matches!(op, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge)
                && (self.expr_may_be_float(lhs) || self.expr_may_be_float(rhs))
            {
                if let (Some(xl), Some(xr)) =
                    (self.local_float_xmm(lhs), self.local_float_xmm(rhs))
                {
                    match op {
                        BinOp::Lt => {
                            // true iff xr > xl (CF=0 && ZF=0 -> ja = 0x87; NaN sets CF=1,ZF=1 -> not taken)
                            self.asm.ucomisd_xmm(xr, xl);
                            return Ok(self.asm.jcc_rel32_placeholder(0x87));
                        }
                        BinOp::Le => {
                            // true iff xr >= xl (CF=0 -> jae = 0x83; NaN sets CF=1 -> not taken)
                            self.asm.ucomisd_xmm(xr, xl);
                            return Ok(self.asm.jcc_rel32_placeholder(0x83));
                        }
                        BinOp::Gt => {
                            self.asm.ucomisd_xmm(xl, xr);
                            return Ok(self.asm.jcc_rel32_placeholder(0x87));
                        }
                        BinOp::Ge => {
                            self.asm.ucomisd_xmm(xl, xr);
                            return Ok(self.asm.jcc_rel32_placeholder(0x83));
                        }
                        _ => {}
                    }
                } else if self.local_float_xmm(rhs).is_some()
                    || matches!(rhs.as_ref(), Expr::FloatLit { .. })
                {
                    let lt = self.compile_expr(lhs)?;
                    if !lt.is_float() {
                        self.asm.cvtsi2sd_xmm0_rax();
                    }
                    let xr = if let Some(xr) = self.local_float_xmm(rhs) {
                        xr
                    } else if let Expr::FloatLit { value: fv } = rhs.as_ref() {
                        if let Some(hx) = self.hoisted_f64_xmm(*fv) {
                            hx
                        } else {
                            self.load_f64_const_to_xmm(1, *fv);
                            1
                        }
                    } else {
                        unreachable!()
                    };
                    match op {
                        BinOp::Lt => {
                            self.asm.ucomisd_xmm(xr, 0);
                            return Ok(self.asm.jcc_rel32_placeholder(0x87));
                        }
                        BinOp::Le => {
                            self.asm.ucomisd_xmm(xr, 0);
                            return Ok(self.asm.jcc_rel32_placeholder(0x83));
                        }
                        BinOp::Gt => {
                            self.asm.ucomisd_xmm(0, xr);
                            return Ok(self.asm.jcc_rel32_placeholder(0x87));
                        }
                        BinOp::Ge => {
                            self.asm.ucomisd_xmm(0, xr);
                            return Ok(self.asm.jcc_rel32_placeholder(0x83));
                        }
                        _ => {}
                    }
                }
            }
        }
        self.compile_cond_to_rax(cond)?;
        self.asm.test_r64_r64(Reg64::Rax, Reg64::Rax);
        Ok(self.asm.jcc_rel32_placeholder(0x85))
    }

    /// Pass 1: Direct in-place register assignment fast-paths (`x = x + 1`, `x = x + y`, `x = y`, `x = imm`).
    fn try_compile_inplace_assign(&mut self, name: &str, value: &Expr) -> Result<bool> {
        let Some(&(loc, target_ty)) = self.locals.get(name) else {
            return Ok(false);
        };
        if let LocalLoc::Reg(rx) = loc {
            if !target_ty.is_float() {
                // x = imm
                if let Expr::IntLit { value: imm } = value {
                    self.asm.mov_r64_imm64(rx, *imm as u64);
                    return Ok(true);
                }
                // x = y (reg-to-reg)
                if let Some(ry) = self.local_int_reg(value) {
                    self.asm.mov_r64_r64(rx, ry);
                    return Ok(true);
                }
                // x = x OP imm32 / x = x OP y (in-place!)
                if let Expr::BinOp { op, lhs, rhs } = value {
                    let lhs_is_x = matches!(lhs.as_ref(), Expr::Var { name: n } if n == name);
                    let rhs_is_x = matches!(rhs.as_ref(), Expr::Var { name: n } if n == name);
                    if lhs_is_x {
                        if let Expr::IntLit { value: imm } = rhs.as_ref() {
                            if let Ok(imm32) = i32::try_from(*imm) {
                                match op {
                                    BinOp::Add => {
                                        self.asm.add_r64_imm32(rx, imm32);
                                        return Ok(true);
                                    }
                                    BinOp::Sub => {
                                        self.asm.sub_r64_imm32(rx, imm32);
                                        return Ok(true);
                                    }
                                    BinOp::BitAnd => {
                                        self.asm.alu_r64_imm32(4, rx, imm32);
                                        return Ok(true);
                                    }
                                    BinOp::BitOr => {
                                        self.asm.alu_r64_imm32(1, rx, imm32);
                                        return Ok(true);
                                    }
                                    BinOp::BitXor => {
                                        self.asm.alu_r64_imm32(6, rx, imm32);
                                        return Ok(true);
                                    }
                                    BinOp::Shl if (0..64).contains(&imm32) => {
                                        self.asm.shift_r64_imm8(4, rx, imm32 as u8);
                                        return Ok(true);
                                    }
                                    BinOp::Shr if (0..64).contains(&imm32) => {
                                        self.asm.shift_r64_imm8(7, rx, imm32 as u8);
                                        return Ok(true);
                                    }
                                    BinOp::UShr if (0..64).contains(&imm32) => {
                                        self.asm.shift_r64_imm8(5, rx, imm32 as u8);
                                        return Ok(true);
                                    }
                                    _ => {}
                                }
                            }
                        }
                        if let Some(ry) = self.local_int_reg(rhs) {
                            match op {
                                BinOp::Add => {
                                    self.asm.add_r64_r64(rx, ry);
                                    return Ok(true);
                                }
                                BinOp::Sub => {
                                    self.asm.sub_r64_r64(rx, ry);
                                    return Ok(true);
                                }
                                BinOp::Mul => {
                                    self.asm.imul_r64_r64(rx, ry);
                                    return Ok(true);
                                }
                                BinOp::BitAnd => {
                                    self.asm.and_r64_r64(rx, ry);
                                    return Ok(true);
                                }
                                BinOp::BitOr => {
                                    self.asm.or_r64_r64(rx, ry);
                                    return Ok(true);
                                }
                                BinOp::BitXor => {
                                    self.asm.xor_r64_r64(rx, ry);
                                    return Ok(true);
                                }
                                _ => {}
                            }
                        }
                        // x = x + expr (where expr is non-float, e.g. `acc = acc + fib(n - 1)`!)
                        if matches!(op, BinOp::Add | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor)
                            && !self.expr_may_be_float(rhs)
                        {
                            let rt = self.compile_expr(rhs)?;
                            if rt.is_float() {
                                return Err(PolyglotError::CodegenError(
                                    "internal float/int mismatch in in-place assign".into(),
                                ));
                            }
                            match op {
                                BinOp::Add => self.asm.add_r64_r64(rx, Reg64::Rax),
                                BinOp::BitAnd => self.asm.and_r64_r64(rx, Reg64::Rax),
                                BinOp::BitOr => self.asm.or_r64_r64(rx, Reg64::Rax),
                                BinOp::BitXor => self.asm.xor_r64_r64(rx, Reg64::Rax),
                                _ => unreachable!(),
                            }
                            return Ok(true);
                        }
                    } else if rhs_is_x
                        && matches!(op, BinOp::Add | BinOp::Mul | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor)
                    {
                        if let Some(ry) = self.local_int_reg(lhs) {
                            match op {
                                BinOp::Add => self.asm.add_r64_r64(rx, ry),
                                BinOp::Mul => self.asm.imul_r64_r64(rx, ry),
                                BinOp::BitAnd => self.asm.and_r64_r64(rx, ry),
                                BinOp::BitOr => self.asm.or_r64_r64(rx, ry),
                                BinOp::BitXor => self.asm.xor_r64_r64(rx, ry),
                                _ => unreachable!(),
                            }
                            return Ok(true);
                        }
                    }
                }
            }
        }
        // Pass 3: Direct in-place XMM float accumulation `acc = acc + expr` / `acc = acc - expr`
        if let LocalLoc::Xmm(xx) = loc {
            if target_ty.is_float() {
                if let Expr::BinOp { op, lhs, rhs } = value {
                    if matches!(lhs.as_ref(), Expr::Var { name: n } if n == name)
                        && matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)
                    {
                        if let Some(xr) = self.local_float_xmm(rhs) {
                            match op {
                                BinOp::Add => self.asm.addsd_xmm(xx, xr),
                                BinOp::Sub => self.asm.subsd_xmm(xx, xr),
                                BinOp::Mul => self.asm.mulsd_xmm(xx, xr),
                                BinOp::Div => self.asm.divsd_xmm(xx, xr),
                                _ => unreachable!(),
                            }
                            return Ok(true);
                        }
                        let rt = self.compile_expr(rhs)?;
                        if !rt.is_float() {
                            self.asm.cvtsi2sd_xmm0_rax();
                        }
                        match op {
                            BinOp::Add => self.asm.addsd_xmm(xx, 0),
                            BinOp::Sub => self.asm.subsd_xmm(xx, 0),
                            BinOp::Mul => self.asm.mulsd_xmm(xx, 0),
                            BinOp::Div => self.asm.divsd_xmm(xx, 0),
                            _ => unreachable!(),
                        }
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }

    /// Pass 5b: 2x4 register-blocked AVX2+FMA transposed GEMM microkernel (`C[i,j] = sum_k A[i,k]*BT[j,k]`).
    /// Emits a guarded fast path (`n > 0 && n <= 1_000_000 && (n & 3) == 0 && non-overlapping(C, A, BT)`)
    /// with 8 independent YMM FMA accumulators and 4-wide `vhaddpd`/`vperm2f128` vector stores (ONE
    /// `vzeroupper` at exit). Returns `Ok(Some(done_patch))` when matched; any guard failure falls
    /// straight through into the caller's general `ForRange` fallback loop.
    fn try_compile_avx2_gemm_transposed(
        &mut self,
        stmt: &Stmt,
        rest_stmts: &[Stmt],
    ) -> Result<Option<usize>> {
        if !avx2_fma_supported() {
            return Ok(None);
        }
        let free_ymms = self.free_scratch_ymms();
        if free_ymms.len() < 11 {
            return Ok(None);
        }

        // Match outer: `for i in range(0, n)`
        let Stmt::ForRange {
            var: i_var,
            start: Expr::IntLit { value: 0 },
            end: Expr::Var { name: n_var },
            step: i_step,
            body: i_body,
        } = stmt
        else {
            return Ok(None);
        };
        if let Some(st) = i_step {
            if !matches!(st, Expr::IntLit { value: 1 }) {
                return Ok(None);
            }
        }
        if i_body.len() != 2 {
            return Ok(None);
        }

        // Match `row_off = i * n` (or `n * i`)
        let row_off_var = match &i_body[0] {
            Stmt::VarDecl {
                name,
                init: Expr::BinOp { op: BinOp::Mul, lhs, rhs },
                ..
            } => {
                let ok = matches!((lhs.as_ref(), rhs.as_ref()),
                    (Expr::Var { name: a }, Expr::Var { name: b })
                    if (a == i_var && b == n_var) || (a == n_var && b == i_var)
                );
                if !ok {
                    return Ok(None);
                }
                name.clone()
            }
            _ => return Ok(None),
        };

        // Match middle: `for j in range(0, n)`
        let Stmt::ForRange {
            var: j_var,
            start: Expr::IntLit { value: 0 },
            end: Expr::Var { name: n_var2 },
            step: j_step,
            body: j_body,
        } = &i_body[1]
        else {
            return Ok(None);
        };
        if n_var2 != n_var || j_var == i_var || j_var == n_var || j_var == &row_off_var {
            return Ok(None);
        }
        if let Some(st) = j_step {
            if !matches!(st, Expr::IntLit { value: 1 }) {
                return Ok(None);
            }
        }
        if j_body.len() != 4 {
            return Ok(None);
        }

        // Match `col_off = j * n` (or `n * j`)
        let col_off_var = match &j_body[0] {
            Stmt::VarDecl {
                name,
                init: Expr::BinOp { op: BinOp::Mul, lhs, rhs },
                ..
            } => {
                let ok = matches!((lhs.as_ref(), rhs.as_ref()),
                    (Expr::Var { name: a }, Expr::Var { name: b })
                    if (a == j_var && b == n_var) || (a == n_var && b == j_var)
                );
                if !ok {
                    return Ok(None);
                }
                name.clone()
            }
            _ => return Ok(None),
        };

        // Match `acc = 0.0`
        let acc_var = match &j_body[1] {
            Stmt::VarDecl {
                name,
                init: Expr::FloatLit { value },
                ..
            } if *value == 0.0 => name.clone(),
            _ => return Ok(None),
        };

        // Match inner: `for k in range(0, n): acc = acc + a[row_off + k] * bt[col_off + k]`
        let Stmt::ForRange {
            var: k_var,
            start: Expr::IntLit { value: 0 },
            end: Expr::Var { name: n_var3 },
            step: k_step,
            body: k_body,
        } = &j_body[2]
        else {
            return Ok(None);
        };
        if n_var3 != n_var || k_body.len() != 1 {
            return Ok(None);
        }
        if let Some(st) = k_step {
            if !matches!(st, Expr::IntLit { value: 1 }) {
                return Ok(None);
            }
        }
        let match_idx_add = |e: &Expr, off_var: &str, k: &str| -> Option<String> {
            let Expr::Index { base, index } = e else {
                return None;
            };
            let Expr::Var { name: arr } = base.as_ref() else {
                return None;
            };
            let Expr::BinOp { op: BinOp::Add, lhs, rhs } = index.as_ref() else {
                return None;
            };
            let ok = matches!((lhs.as_ref(), rhs.as_ref()),
                (Expr::Var { name: u }, Expr::Var { name: v })
                if (u == off_var && v == k) || (u == k && v == off_var)
            );
            if ok { Some(arr.clone()) } else { None }
        };
        let (a_var, bt_var) = match &k_body[0] {
            Stmt::Assign {
                name,
                value: Expr::BinOp { op: BinOp::Add, lhs, rhs },
            } if name == &acc_var => {
                let prod = match (lhs.as_ref(), rhs.as_ref()) {
                    (Expr::Var { name: v }, other) if v == &acc_var => other,
                    (other, Expr::Var { name: v }) if v == &acc_var => other,
                    _ => return Ok(None),
                };
                let Expr::BinOp { op: BinOp::Mul, lhs: ml, rhs: mr } = prod else {
                    return Ok(None);
                };
                if let (Some(a), Some(bt)) = (
                    match_idx_add(ml, &row_off_var, k_var),
                    match_idx_add(mr, &col_off_var, k_var),
                ) {
                    (a, bt)
                } else if let (Some(a), Some(bt)) = (
                    match_idx_add(mr, &row_off_var, k_var),
                    match_idx_add(ml, &col_off_var, k_var),
                ) {
                    (a, bt)
                } else {
                    return Ok(None);
                }
            }
            _ => return Ok(None),
        };

        // Match `c[row_off + j] = acc`
        let c_var = match &j_body[3] {
            Stmt::IndexAssign {
                array,
                index: Expr::BinOp { op: BinOp::Add, lhs, rhs },
                value: Expr::Var { name: v },
            } if v == &acc_var => {
                let ok = matches!((lhs.as_ref(), rhs.as_ref()),
                    (Expr::Var { name: u }, Expr::Var { name: w })
                    if (u == &row_off_var && w == j_var) || (u == j_var && w == &row_off_var)
                );
                if !ok {
                    return Ok(None);
                }
                array.clone()
            }
            _ => return Ok(None),
        };

        // Verify `a, bt, c` are PtrF64 locals in registers and `n` is an I64 local in a register.
        let (Some(&(LocalLoc::Reg(ra), PolyType::PtrF64)), Some(&(LocalLoc::Reg(rbt), PolyType::PtrF64)), Some(&(LocalLoc::Reg(rc), PolyType::PtrF64)), Some(&(LocalLoc::Reg(rn), n_ty))) = (
            self.locals.get(&a_var),
            self.locals.get(&bt_var),
            self.locals.get(&c_var),
            self.locals.get(n_var),
        ) else {
            return Ok(None);
        };
        if !n_ty.is_int() || a_var == c_var || bt_var == c_var {
            return Ok(None);
        }

        // Verify loop-scoped variables do not already exist and are never read after this loop.
        let loop_locals = [
            i_var.as_str(),
            j_var.as_str(),
            k_var.as_str(),
            row_off_var.as_str(),
            col_off_var.as_str(),
            acc_var.as_str(),
        ];
        if loop_locals.iter().any(|v| self.locals.contains_key(*v)) {
            return Ok(None);
        }
        fn stmts_mention(stmts: &[Stmt], target: &str) -> bool {
            for s in stmts {
                match s {
                    Stmt::VarDecl { name, init, .. } => {
                        if name == target || expr_var_uses(init, target) > 0 {
                            return true;
                        }
                    }
                    Stmt::Assign { name, value } => {
                        if name == target || expr_var_uses(value, target) > 0 {
                            return true;
                        }
                    }
                    Stmt::IndexAssign { array, index, value } => {
                        if array == target || expr_var_uses(index, target) > 0 || expr_var_uses(value, target) > 0 {
                            return true;
                        }
                    }
                    Stmt::If { cond, then_body, else_body } => {
                        if expr_var_uses(cond, target) > 0
                            || stmts_mention(then_body, target)
                            || stmts_mention(else_body, target)
                        {
                            return true;
                        }
                    }
                    Stmt::While { cond, body } => {
                        if expr_var_uses(cond, target) > 0 || stmts_mention(body, target) {
                            return true;
                        }
                    }
                    Stmt::ForRange { var, start, end, step, body } => {
                        if var == target
                            || expr_var_uses(start, target) > 0
                            || expr_var_uses(end, target) > 0
                            || step.as_ref().map_or(false, |e| expr_var_uses(e, target) > 0)
                            || stmts_mention(body, target)
                        {
                            return true;
                        }
                    }
                    Stmt::Return { value } => {
                        if value.as_ref().map_or(false, |e| expr_var_uses(e, target) > 0) {
                            return true;
                        }
                    }
                    Stmt::ExprStmt { expr } => {
                        if expr_var_uses(expr, target) > 0 {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
            false
        }
        if loop_locals.iter().any(|v| stmts_mention(rest_stmts, v)) {
            return Ok(None);
        }

        // Guard: `n > 0 && n <= 1_000_000 && (n & 3) == 0 && non-overlapping(c, a) && non-overlapping(c, bt)`
        let mut fallback_patches: Vec<usize> = Vec::new();
        self.asm.cmp_r64_imm32(rn, 0);
        fallback_patches.push(self.asm.jcc_rel32_placeholder(0x8E)); // jle fallback
        self.asm.cmp_r64_imm32(rn, 1_000_000);
        fallback_patches.push(self.asm.jcc_rel32_placeholder(0x8F)); // jg fallback
        self.asm.test_r64_imm32(rn, 3);
        fallback_patches.push(self.asm.jcc_rel32_placeholder(0x85)); // jnz fallback

        // Runtime non-overlap check: bytes = n * n * 8 (overflow-free since 0 < n <= 1_000_000).
        // `c` overlaps `p` iff `c < p + bytes && p < c + bytes`.
        self.asm.mov_r64_r64(Reg64::Rax, rn);
        self.asm.imul_r64_r64(Reg64::Rax, rn);
        self.asm.shift_r64_imm8(4, Reg64::Rax, 3); // rax = bytes = n * n * 8
        for ptr_reg in [ra, rbt] {
            self.asm.mov_r64_r64(Reg64::Rcx, ptr_reg);
            self.asm.add_r64_r64(Reg64::Rcx, Reg64::Rax); // rcx = p + bytes
            self.asm.cmp_r64_r64(rc, Reg64::Rcx);
            let jae_ok = self.asm.jcc_rel32_placeholder(0x83); // jae ok (c >= p + bytes)
            self.asm.mov_r64_r64(Reg64::Rdx, rc);
            self.asm.add_r64_r64(Reg64::Rdx, Reg64::Rax); // rdx = c + bytes
            self.asm.cmp_r64_r64(ptr_reg, Reg64::Rdx);
            fallback_patches.push(self.asm.jcc_rel32_placeholder(0x82)); // jb fallback (p < c + bytes)
            let ok_pos = self.asm.pos();
            self.asm.patch_rel32(jae_ok, ok_pos);
        }

        // Allocate stack temp slots for pointers, loop state, and saved R8..R11.
        let slot_a = self.alloc_temp_slot();
        let slot_bt = self.alloc_temp_slot();
        let slot_c = self.alloc_temp_slot();
        let slot_n = self.alloc_temp_slot();
        let slot_stride = self.alloc_temp_slot();
        let slot_i = self.alloc_temp_slot();
        let slot_j = self.alloc_temp_slot();
        let slot_a0 = self.alloc_temp_slot();
        let slot_c0 = self.alloc_temp_slot();
        let save_r8 = self.alloc_temp_slot();
        let save_r9 = self.alloc_temp_slot();
        let save_r10 = self.alloc_temp_slot();
        let save_r11 = self.alloc_temp_slot();

        self.asm.store_rbp_r64(slot_a, ra);
        self.asm.store_rbp_r64(slot_bt, rbt);
        self.asm.store_rbp_r64(slot_c, rc);
        self.asm.store_rbp_r64(slot_n, rn);
        self.asm.mov_r64_r64(Reg64::Rax, rn);
        self.asm.shift_r64_imm8(4, Reg64::Rax, 3); // stride = n * 8
        self.asm.store_rbp_r64(slot_stride, Reg64::Rax);

        self.asm.store_rbp_r64(save_r8, Reg64::R8);
        self.asm.store_rbp_r64(save_r9, Reg64::R9);
        self.asm.store_rbp_r64(save_r10, Reg64::R10);
        self.asm.store_rbp_r64(save_r11, Reg64::R11);

        let c00 = free_ymms[0];
        let c10 = free_ymms[1];
        let c01 = free_ymms[2];
        let c11 = free_ymms[3];
        let c02 = free_ymms[4];
        let c12 = free_ymms[5];
        let c03 = free_ymms[6];
        let c13 = free_ymms[7];
        let va0 = free_ymms[8];
        let va1 = free_ymms[9];
        let vb = free_ymms[10];

        // R10 = n, R11 = stride (= n * 8)
        self.asm.load_rbp_r64(Reg64::R10, slot_n);
        self.asm.load_rbp_r64(Reg64::R11, slot_stride);

        // Initialize i = 0, a0 = a, c0 = c
        self.asm.mov_r64_imm64(Reg64::Rax, 0);
        self.asm.store_rbp_r64(slot_i, Reg64::Rax);
        self.asm.load_rbp_r64(Reg64::Rax, slot_a);
        self.asm.store_rbp_r64(slot_a0, Reg64::Rax);
        self.asm.load_rbp_r64(Reg64::Rax, slot_c);
        self.asm.store_rbp_r64(slot_c0, Reg64::Rax);

        // Outer loop: i = 0, 2, ..., n - 2
        let i_loop = self.asm.pos();
        self.asm.load_rbp_r64(Reg64::Rsi, slot_a0); // rsi = &A[i, 0]
        self.asm.mov_r64_r64(Reg64::Rdi, Reg64::Rsi);
        self.asm.add_r64_r64(Reg64::Rdi, Reg64::R11); // rdi = &A[i+1, 0]

        // j = 0, b0 = bt
        self.asm.mov_r64_imm64(Reg64::Rax, 0);
        self.asm.store_rbp_r64(slot_j, Reg64::Rax);
        self.asm.load_rbp_r64(Reg64::Rax, slot_bt); // rax = b0 = &BT[0, 0]

        // Middle loop: j = 0, 4, ..., n - 4 (b0 stays in Rax across iterations via R8 + stride!)
        let j_loop = self.asm.pos();
        self.asm.mov_r64_r64(Reg64::Rdx, Reg64::Rax);
        self.asm.add_r64_r64(Reg64::Rdx, Reg64::R11); // rdx = b1
        self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdx);
        self.asm.add_r64_r64(Reg64::Rcx, Reg64::R11); // rcx = b2
        self.asm.mov_r64_r64(Reg64::R8, Reg64::Rcx);
        self.asm.add_r64_r64(Reg64::R8, Reg64::R11); // r8 = b3

        // Zero 8 YMM accumulators
        for &acc in &[c00, c10, c01, c11, c02, c12, c03, c13] {
            self.asm.vxorpd_ymm(acc, acc, acc);
        }

        // Inner k-loop: k = 0, 4, ..., n - 4 (100% registers, 8 FMAs / 6 loads per 4-double step)
        self.asm.mov_r64_imm64(Reg64::R9, 0);
        self.asm.align_to(32);
        let k_loop = self.asm.pos();
        self.asm.vmovupd_load_indexed_disp(va0, Reg64::Rsi, Reg64::R9, 0);
        self.asm.vmovupd_load_indexed_disp(va1, Reg64::Rdi, Reg64::R9, 0);

        self.asm.vmovupd_load_indexed_disp(vb, Reg64::Rax, Reg64::R9, 0);
        self.asm.vfmadd231pd_ymm(c00, va0, vb);
        self.asm.vfmadd231pd_ymm(c10, va1, vb);

        self.asm.vmovupd_load_indexed_disp(vb, Reg64::Rdx, Reg64::R9, 0);
        self.asm.vfmadd231pd_ymm(c01, va0, vb);
        self.asm.vfmadd231pd_ymm(c11, va1, vb);

        self.asm.vmovupd_load_indexed_disp(vb, Reg64::Rcx, Reg64::R9, 0);
        self.asm.vfmadd231pd_ymm(c02, va0, vb);
        self.asm.vfmadd231pd_ymm(c12, va1, vb);

        self.asm.vmovupd_load_indexed_disp(vb, Reg64::R8, Reg64::R9, 0);
        self.asm.vfmadd231pd_ymm(c03, va0, vb);
        self.asm.vfmadd231pd_ymm(c13, va1, vb);

        self.asm.add_r64_imm32(Reg64::R9, 4);
        self.asm.cmp_r64_r64(Reg64::R9, Reg64::R10);
        let jb_k = self.asm.jcc_rel32_placeholder(0x82); // jb k_loop
        self.asm.patch_rel32(jb_k, k_loop);

        // Horizontally reduce row 0 -> c01 and row 1 -> c11, then store 4 doubles per row!
        self.asm.hsum4_ymm_f64(c01, c00, c01, c02, c03, va0, vb, c00);
        self.asm.hsum4_ymm_f64(c11, c10, c11, c12, c13, va0, vb, c10);

        self.asm.load_rbp_r64(Reg64::Rcx, slot_c0);
        self.asm.load_rbp_r64(Reg64::R9, slot_j);
        self.asm.vmovupd_store_indexed_disp(Reg64::Rcx, Reg64::R9, c01, 0);
        self.asm.add_r64_r64(Reg64::Rcx, Reg64::R11); // c1 = c0 + stride
        self.asm.vmovupd_store_indexed_disp(Reg64::Rcx, Reg64::R9, c11, 0);

        // Advance j += 4 and b0 = b3 + stride
        self.asm.add_r64_imm32(Reg64::R9, 4);
        self.asm.store_rbp_r64(slot_j, Reg64::R9);
        self.asm.mov_r64_r64(Reg64::Rax, Reg64::R8);
        self.asm.add_r64_r64(Reg64::Rax, Reg64::R11);
        self.asm.cmp_r64_r64(Reg64::R9, Reg64::R10);
        let jb_j = self.asm.jcc_rel32_placeholder(0x82); // jb j_loop
        self.asm.patch_rel32(jb_j, j_loop);

        // Advance i += 2, a0 += 2*stride, c0 += 2*stride
        self.asm.mov_r64_r64(Reg64::Rdx, Reg64::R11);
        self.asm.add_r64_r64(Reg64::Rdx, Reg64::R11); // 2 * stride
        self.asm.load_rbp_r64(Reg64::Rax, slot_a0);
        self.asm.add_r64_r64(Reg64::Rax, Reg64::Rdx);
        self.asm.store_rbp_r64(slot_a0, Reg64::Rax);
        self.asm.load_rbp_r64(Reg64::Rax, slot_c0);
        self.asm.add_r64_r64(Reg64::Rax, Reg64::Rdx);
        self.asm.store_rbp_r64(slot_c0, Reg64::Rax);

        self.asm.load_rbp_r64(Reg64::R9, slot_i);
        self.asm.add_r64_imm32(Reg64::R9, 2);
        self.asm.store_rbp_r64(slot_i, Reg64::R9);
        self.asm.cmp_r64_r64(Reg64::R9, Reg64::R10);
        let jb_i = self.asm.jcc_rel32_placeholder(0x82); // jb i_loop
        self.asm.patch_rel32(jb_i, i_loop);

        // ONE vzeroupper for the entire matrix multiply!
        self.asm.vzeroupper();

        // Restore R8..R11 and jump past fallback loop
        self.asm.load_rbp_r64(Reg64::R8, save_r8);
        self.asm.load_rbp_r64(Reg64::R9, save_r9);
        self.asm.load_rbp_r64(Reg64::R10, save_r10);
        self.asm.load_rbp_r64(Reg64::R11, save_r11);

        for slot in [
            save_r11, save_r10, save_r9, save_r8, slot_c0, slot_a0, slot_j, slot_i, slot_stride,
            slot_n, slot_c, slot_bt, slot_a,
        ] {
            self.free_temp_slot(slot);
        }

        let done_patch = self.asm.jmp_rel32_placeholder();
        let fallback_pos = self.asm.pos();
        for fp in fallback_patches {
            self.asm.patch_rel32(fp, fallback_pos);
        }
        Ok(Some(done_patch))
    }

    /// Pass 5c: 4x8 register-blocked AVX-512F non-transposed GEMM microkernel (`C[i,j] = sum_k A[i,k]*B[k,j]`).
    /// Interchanges `k` and `j` across 4 rows of `A` and 8 contiguous columns of `B` (4 FMAs per B load!),
    /// guarded by `n > 0 && n <= 1_000_000 && (n & 7) == 0 && non-overlapping(C, A, B)`.
    fn try_compile_avx512_gemm_nt(
        &mut self,
        stmt: &Stmt,
        rest_stmts: &[Stmt],
    ) -> Result<Option<usize>> {
        if !avx512f_supported() {
            return Ok(None);
        }
        let free_ymms = self.free_scratch_ymms();
        if free_ymms.len() < 6 {
            return Ok(None);
        }

        // Match outer: `for i in range(0, n)`
        let Stmt::ForRange {
            var: i_var,
            start: Expr::IntLit { value: 0 },
            end: Expr::Var { name: n_var },
            step: i_step,
            body: i_body,
        } = stmt
        else {
            return Ok(None);
        };
        if i_step.as_ref().map_or(false, |st| !matches!(st, Expr::IntLit { value: 1 }))
            || i_body.len() != 2
        {
            return Ok(None);
        }
        let row_off_var = match &i_body[0] {
            Stmt::VarDecl {
                name,
                init: Expr::BinOp { op: BinOp::Mul, lhs, rhs },
                ..
            } if matches!((lhs.as_ref(), rhs.as_ref()),
                (Expr::Var { name: a }, Expr::Var { name: b })
                if (a == i_var && b == n_var) || (a == n_var && b == i_var)
            ) =>
            {
                name.clone()
            }
            _ => return Ok(None),
        };

        // Match middle: `for j in range(0, n)` with `[acc = 0.0, for k in range(0, n) { ... }, c[row + j] = acc]`
        let Stmt::ForRange {
            var: j_var,
            start: Expr::IntLit { value: 0 },
            end: Expr::Var { name: n_var2 },
            step: j_step,
            body: j_body,
        } = &i_body[1]
        else {
            return Ok(None);
        };
        if n_var2 != n_var
            || j_var == i_var
            || j_var == n_var
            || j_var == &row_off_var
            || j_step.as_ref().map_or(false, |st| !matches!(st, Expr::IntLit { value: 1 }))
            || j_body.len() != 3
        {
            return Ok(None);
        }
        let acc_var = match &j_body[0] {
            Stmt::VarDecl {
                name,
                init: Expr::FloatLit { value },
                ..
            } if *value == 0.0 => name.clone(),
            _ => return Ok(None),
        };
        let Stmt::ForRange {
            var: k_var,
            start: Expr::IntLit { value: 0 },
            end: Expr::Var { name: n_var3 },
            step: k_step,
            body: k_body,
        } = &j_body[1]
        else {
            return Ok(None);
        };
        if n_var3 != n_var
            || k_step.as_ref().map_or(false, |st| !matches!(st, Expr::IntLit { value: 1 }))
            || k_body.len() != 1
        {
            return Ok(None);
        }

        // Match `a[row + k]` and `b[k * n + j]`
        let match_a = |e: &Expr| -> Option<String> {
            let Expr::Index { base, index } = e else { return None };
            let Expr::Var { name: arr } = base.as_ref() else { return None };
            let Expr::BinOp { op: BinOp::Add, lhs, rhs } = index.as_ref() else { return None };
            let ok = matches!((lhs.as_ref(), rhs.as_ref()),
                (Expr::Var { name: u }, Expr::Var { name: v })
                if (u == &row_off_var && v == k_var) || (u == k_var && v == &row_off_var)
            );
            if ok { Some(arr.clone()) } else { None }
        };
        let match_b = |e: &Expr| -> Option<String> {
            let Expr::Index { base, index } = e else { return None };
            let Expr::Var { name: arr } = base.as_ref() else { return None };
            let Expr::BinOp { op: BinOp::Add, lhs, rhs } = index.as_ref() else { return None };
            let is_kn = |x: &Expr| {
                matches!(x, Expr::BinOp { op: BinOp::Mul, lhs: ml, rhs: mr }
                    if matches!((ml.as_ref(), mr.as_ref()),
                        (Expr::Var { name: u }, Expr::Var { name: v })
                        if (u == k_var && v == n_var) || (u == n_var && v == k_var)))
            };
            let ok = (is_kn(lhs.as_ref()) && matches!(rhs.as_ref(), Expr::Var { name } if name == j_var))
                || (is_kn(rhs.as_ref()) && matches!(lhs.as_ref(), Expr::Var { name } if name == j_var));
            if ok { Some(arr.clone()) } else { None }
        };
        let (a_var, b_var) = match &k_body[0] {
            Stmt::Assign {
                name,
                value: Expr::BinOp { op: BinOp::Add, lhs, rhs },
            } if name == &acc_var => {
                let prod = match (lhs.as_ref(), rhs.as_ref()) {
                    (Expr::Var { name: v }, other) if v == &acc_var => other,
                    (other, Expr::Var { name: v }) if v == &acc_var => other,
                    _ => return Ok(None),
                };
                let Expr::BinOp { op: BinOp::Mul, lhs: ml, rhs: mr } = prod else {
                    return Ok(None);
                };
                if let (Some(a), Some(b)) = (match_a(ml), match_b(mr)) {
                    (a, b)
                } else if let (Some(a), Some(b)) = (match_a(mr), match_b(ml)) {
                    (a, b)
                } else {
                    return Ok(None);
                }
            }
            _ => return Ok(None),
        };
        let c_var = match &j_body[2] {
            Stmt::IndexAssign {
                array,
                index: Expr::BinOp { op: BinOp::Add, lhs, rhs },
                value: Expr::Var { name: v },
            } if v == &acc_var
                && matches!((lhs.as_ref(), rhs.as_ref()),
                    (Expr::Var { name: u }, Expr::Var { name: w })
                    if (u == &row_off_var && w == j_var) || (u == j_var && w == &row_off_var)
                ) =>
            {
                array.clone()
            }
            _ => return Ok(None),
        };

        let (Some(&(LocalLoc::Reg(ra), PolyType::PtrF64)), Some(&(LocalLoc::Reg(rb), PolyType::PtrF64)), Some(&(LocalLoc::Reg(rc), PolyType::PtrF64)), Some(&(LocalLoc::Reg(rn), n_ty))) = (
            self.locals.get(&a_var),
            self.locals.get(&b_var),
            self.locals.get(&c_var),
            self.locals.get(n_var),
        ) else {
            return Ok(None);
        };
        if !n_ty.is_int() || a_var == c_var || b_var == c_var {
            return Ok(None);
        }
        let loop_locals = [i_var.as_str(), j_var.as_str(), k_var.as_str(), row_off_var.as_str(), acc_var.as_str()];
        if loop_locals.iter().any(|v| self.locals.contains_key(*v)) {
            return Ok(None);
        }
        // Conservative check: none of the loop-local names appear in rest_stmts
        for s in rest_stmts {
            if let Stmt::Return { value: Some(e) } = s {
                if loop_locals.iter().any(|v| expr_var_uses(e, v) > 0) {
                    return Ok(None);
                }
            } else if !matches!(s, Stmt::Return { value: None }) {
                return Ok(None);
            }
        }

        // Guard: `n > 0 && n <= 1_000_000 && (n & 7) == 0 && non-overlapping(c, a, b)`
        let mut fallback_patches: Vec<usize> = Vec::new();
        self.asm.cmp_r64_imm32(rn, 0);
        fallback_patches.push(self.asm.jcc_rel32_placeholder(0x8E));
        self.asm.cmp_r64_imm32(rn, 1_000_000);
        fallback_patches.push(self.asm.jcc_rel32_placeholder(0x8F));
        self.asm.test_r64_imm32(rn, 7);
        fallback_patches.push(self.asm.jcc_rel32_placeholder(0x85));

        self.asm.mov_r64_r64(Reg64::Rax, rn);
        self.asm.imul_r64_r64(Reg64::Rax, rn);
        self.asm.shift_r64_imm8(4, Reg64::Rax, 3); // bytes = n * n * 8
        for ptr_reg in [ra, rb] {
            self.asm.mov_r64_r64(Reg64::Rcx, ptr_reg);
            self.asm.add_r64_r64(Reg64::Rcx, Reg64::Rax);
            self.asm.cmp_r64_r64(rc, Reg64::Rcx);
            let jae_ok = self.asm.jcc_rel32_placeholder(0x83);
            self.asm.mov_r64_r64(Reg64::Rdx, rc);
            self.asm.add_r64_r64(Reg64::Rdx, Reg64::Rax);
            self.asm.cmp_r64_r64(ptr_reg, Reg64::Rdx);
            fallback_patches.push(self.asm.jcc_rel32_placeholder(0x82));
            let ok_pos = self.asm.pos();
            self.asm.patch_rel32(jae_ok, ok_pos);
        }

        let slot_b = self.alloc_temp_slot();
        let slot_n = self.alloc_temp_slot();
        let slot_stride = self.alloc_temp_slot();
        let slot_i = self.alloc_temp_slot();
        let slot_jbytes = self.alloc_temp_slot();
        let slot_a0 = self.alloc_temp_slot();
        let slot_c0 = self.alloc_temp_slot();
        let save_r8 = self.alloc_temp_slot();
        let save_r9 = self.alloc_temp_slot();
        let save_r10 = self.alloc_temp_slot();
        let save_r11 = self.alloc_temp_slot();

        self.asm.store_rbp_r64(slot_b, rb);
        self.asm.store_rbp_r64(slot_n, rn);
        self.asm.store_rbp_r64(slot_a0, ra);
        self.asm.store_rbp_r64(slot_c0, rc);
        self.asm.mov_r64_r64(Reg64::Rax, rn);
        self.asm.shift_r64_imm8(4, Reg64::Rax, 3); // stride = n * 8
        self.asm.store_rbp_r64(slot_stride, Reg64::Rax);

        self.asm.store_rbp_r64(save_r8, Reg64::R8);
        self.asm.store_rbp_r64(save_r9, Reg64::R9);
        self.asm.store_rbp_r64(save_r10, Reg64::R10);
        self.asm.store_rbp_r64(save_r11, Reg64::R11);

        let c0 = free_ymms[0];
        let c1 = free_ymms[1];
        let c2 = free_ymms[2];
        let c3 = free_ymms[3];
        let vb = free_ymms[4];
        let va = free_ymms[5];

        self.asm.load_rbp_r64(Reg64::R10, slot_n);
        self.asm.load_rbp_r64(Reg64::R11, slot_stride);

        // i = 0
        self.asm.mov_r64_imm64(Reg64::Rax, 0);
        self.asm.store_rbp_r64(slot_i, Reg64::Rax);

        let i_head = self.asm.pos();
        // Set R8 = a0, Rdx = a0 + stride, Rsi = a0 + 2*stride, Rdi = a0 + 3*stride
        self.asm.load_rbp_r64(Reg64::R8, slot_a0);
        self.asm.mov_r64_r64(Reg64::Rdx, Reg64::R8);
        self.asm.add_r64_r64(Reg64::Rdx, Reg64::R11);
        self.asm.mov_r64_r64(Reg64::Rsi, Reg64::Rdx);
        self.asm.add_r64_r64(Reg64::Rsi, Reg64::R11);
        self.asm.mov_r64_r64(Reg64::Rdi, Reg64::Rsi);
        self.asm.add_r64_r64(Reg64::Rdi, Reg64::R11);

        // j_bytes = 0
        self.asm.mov_r64_imm64(Reg64::Rax, 0);
        self.asm.store_rbp_r64(slot_jbytes, Reg64::Rax);

        let j_head = self.asm.pos();
        self.asm.vxorpd_ymm(c0, c0, c0);
        self.asm.vxorpd_ymm(c1, c1, c1);
        self.asm.vxorpd_ymm(c2, c2, c2);
        self.asm.vxorpd_ymm(c3, c3, c3);

        // R9 = B + j_bytes; Rcx = k = 0
        self.asm.load_rbp_r64(Reg64::R9, slot_b);
        self.asm.load_rbp_r64(Reg64::Rax, slot_jbytes);
        self.asm.add_r64_r64(Reg64::R9, Reg64::Rax);
        self.asm.mov_r64_imm64(Reg64::Rcx, 0);

        self.asm.align_to(32);
        let k_head = self.asm.pos();
        self.asm.vmovupd_zmm_load_base(vb, Reg64::R9);
        self.asm.vbroadcastsd_zmm_mem_indexed(va, Reg64::R8, Reg64::Rcx);
        self.asm.vfmadd231pd_zmm(c0, va, vb);
        self.asm.vbroadcastsd_zmm_mem_indexed(va, Reg64::Rdx, Reg64::Rcx);
        self.asm.vfmadd231pd_zmm(c1, va, vb);
        self.asm.vbroadcastsd_zmm_mem_indexed(va, Reg64::Rsi, Reg64::Rcx);
        self.asm.vfmadd231pd_zmm(c2, va, vb);
        self.asm.vbroadcastsd_zmm_mem_indexed(va, Reg64::Rdi, Reg64::Rcx);
        self.asm.vfmadd231pd_zmm(c3, va, vb);
        self.asm.add_r64_r64(Reg64::R9, Reg64::R11);
        self.asm.add_r64_imm32(Reg64::Rcx, 1);
        self.asm.cmp_r64_r64(Reg64::Rcx, Reg64::R10);
        let jb_k = self.asm.jcc_rel32_placeholder(0x82);
        self.asm.patch_rel32(jb_k, k_head);

        // Store 4 rows of 8 doubles to C[i..i+3, j..j+8] using R9 as c_ptr
        self.asm.load_rbp_r64(Reg64::R9, slot_c0);
        self.asm.load_rbp_r64(Reg64::Rax, slot_jbytes);
        self.asm.add_r64_r64(Reg64::R9, Reg64::Rax);
        self.asm.vmovupd_zmm_store_base(Reg64::R9, c0);
        self.asm.add_r64_r64(Reg64::R9, Reg64::R11);
        self.asm.vmovupd_zmm_store_base(Reg64::R9, c1);
        self.asm.add_r64_r64(Reg64::R9, Reg64::R11);
        self.asm.vmovupd_zmm_store_base(Reg64::R9, c2);
        self.asm.add_r64_r64(Reg64::R9, Reg64::R11);
        self.asm.vmovupd_zmm_store_base(Reg64::R9, c3);

        // j_bytes += 64; if j_bytes < stride goto j_head
        self.asm.add_r64_imm32(Reg64::Rax, 64);
        self.asm.store_rbp_r64(slot_jbytes, Reg64::Rax);
        self.asm.cmp_r64_r64(Reg64::Rax, Reg64::R11);
        let jb_j = self.asm.jcc_rel32_placeholder(0x82);
        self.asm.patch_rel32(jb_j, j_head);

        // Advance a0, c0 by 4 * stride; i += 4; if i < n goto i_head
        self.asm.mov_r64_r64(Reg64::Rax, Reg64::R11);
        self.asm.shift_r64_imm8(4, Reg64::Rax, 2); // 4 * stride
        self.asm.load_rbp_r64(Reg64::Rcx, slot_a0);
        self.asm.add_r64_r64(Reg64::Rcx, Reg64::Rax);
        self.asm.store_rbp_r64(slot_a0, Reg64::Rcx);
        self.asm.load_rbp_r64(Reg64::Rcx, slot_c0);
        self.asm.add_r64_r64(Reg64::Rcx, Reg64::Rax);
        self.asm.store_rbp_r64(slot_c0, Reg64::Rcx);

        self.asm.load_rbp_r64(Reg64::Rax, slot_i);
        self.asm.add_r64_imm32(Reg64::Rax, 4);
        self.asm.store_rbp_r64(slot_i, Reg64::Rax);
        self.asm.cmp_r64_r64(Reg64::Rax, Reg64::R10);
        let jb_i = self.asm.jcc_rel32_placeholder(0x82);
        self.asm.patch_rel32(jb_i, i_head);

        self.asm.vzeroupper();
        self.asm.load_rbp_r64(Reg64::R8, save_r8);
        self.asm.load_rbp_r64(Reg64::R9, save_r9);
        self.asm.load_rbp_r64(Reg64::R10, save_r10);
        self.asm.load_rbp_r64(Reg64::R11, save_r11);

        let done_patch = self.asm.jmp_rel32_placeholder();
        let fallback_pos = self.asm.pos();
        for p in fallback_patches {
            self.asm.patch_rel32(p, fallback_pos);
        }
        Ok(Some(done_patch))
    }

    /// Pass 5: 4-Wide AVX2 + FMA auto-vectorization for inner `ForRange` loops over
    /// `PtrF64` / `PtrI64` with step == 1 and contiguous `a[i]` indexing.
    fn try_compile_avx2_for_range(
        &mut self,
        var: &str,
        start: &Expr,
        end: &Expr,
        step: Option<&Expr>,
        body: &[Stmt],
    ) -> Result<bool> {
        if !avx2_fma_supported() || (body.len() != 1 && body.len() != 4) || expr_var_uses(end, var) > 0 {
            return Ok(false);
        }
        if let Some(st) = step {
            if !matches!(st, Expr::IntLit { value: 1 }) {
                return Ok(false);
            }
        }

        // Helper: match `arr[var]` OR `arr[off_var + var]` / `arr[var + off_var]`
        // (unwrapping widening casts like `(double)a[i]` or `(int64_t)a[i]`).
        let match_idx_with_off = |mut e: &Expr| -> Option<(String, Option<String>)> {
            while let Expr::Cast {
                expr: inner,
                target: PolyType::F64 | PolyType::I64,
            } = e
            {
                e = inner.as_ref();
            }
            let Expr::Index { base, index } = e else {
                return None;
            };
            let Expr::Var { name: arr } = base.as_ref() else {
                return None;
            };
            match index.as_ref() {
                Expr::Var { name: idx } if idx == var => Some((arr.clone(), None)),
                Expr::BinOp { op: BinOp::Add, lhs, rhs } => match (lhs.as_ref(), rhs.as_ref()) {
                    (Expr::Var { name: off }, Expr::Var { name: idx }) if idx == var && off != var => {
                        Some((arr.clone(), Some(off.clone())))
                    }
                    (Expr::Var { name: idx }, Expr::Var { name: off }) if idx == var && off != var => {
                        Some((arr.clone(), Some(off.clone())))
                    }
                    _ => None,
                },
                _ => None,
            }
        };
        let match_idx = |e: &Expr| -> Option<String> {
            match_idx_with_off(e).and_then(|(a, off)| if off.is_none() { Some(a) } else { None })
        };

        enum VecPattern {
            DotF64 {
                acc: String,
                a: String,
                a_off: Option<String>,
                b: String,
                b_off: Option<String>,
            },
            DotF32 {
                acc: String,
                a: String,
                b: String,
            },
            SumF64 {
                acc: String,
                a: String,
            },
            SumF32 {
                acc: String,
                a: String,
            },
            SumI64 {
                acc: String,
                a: String,
            },
            SumI32 {
                acc: String,
                a: String,
            },
            MapF64 {
                out: String,
                a: String,
                b: String,
                alpha: Option<String>,
                is_mul: bool,
            },
            /// Wave B1: `out[i] = a[i] * b[i] + c[i]` (or `c[i] + a[i] * b[i]`)
            /// lowered to 16-wide AVX-512F / 4-wide AVX2 fused `vfmadd231pd`.
            Fma3F64 {
                out: String,
                a: String,
                b: String,
                c: String,
            },
            ReluClampF64 {
                out: String,
                src: String,
                lo: f64,
                hi: f64,
            },
            FillU8 {
                arr: String,
                val: u8,
            },
            CountNonZeroU8 {
                acc: String,
                arr: String,
            },
        }

        let pat = if body.len() == 4 {
            // Match `v = src[i]; if (v < lo) v = lo; if (v > hi) v = hi; out[i] = v;`
            let as_f64_lit = |e: &Expr| -> Option<f64> {
                match e {
                    Expr::FloatLit { value } => Some(*value),
                    Expr::IntLit { value } => Some(*value as f64),
                    _ => None,
                }
            };
            let match_clamp_if = |st: &Stmt, vname: &str, expect_op: BinOp| -> Option<f64> {
                let Stmt::If {
                    cond: Expr::BinOp { op, lhs, rhs },
                    then_body,
                    else_body,
                } = st
                else {
                    return None;
                };
                if *op != expect_op || !else_body.is_empty() || then_body.len() != 1 {
                    return None;
                }
                if !matches!(lhs.as_ref(), Expr::Var { name } if name == vname) {
                    return None;
                }
                let bound = as_f64_lit(rhs.as_ref())?;
                if let Stmt::Assign { name, value } = &then_body[0] {
                    if name == vname && as_f64_lit(value) == Some(bound) {
                        return Some(bound);
                    }
                }
                None
            };
            let v_init = match &body[0] {
                Stmt::VarDecl { name, init, .. } if !self.locals.contains_key(name) => {
                    match_idx(init).map(|src| (name.clone(), src))
                }
                _ => None,
            };
            if let (
                Some((vname, src)),
                Stmt::IndexAssign {
                    array: out,
                    index,
                    value: Expr::Var { name: out_v },
                },
            ) = (v_init, &body[3])
            {
                if out_v == &vname
                    && matches!(index, Expr::Var { name: idx } if idx == var)
                    && matches!(self.locals.get(&src), Some(&(LocalLoc::Reg(_), PolyType::PtrF64)))
                    && matches!(self.locals.get(out), Some(&(LocalLoc::Reg(_), PolyType::PtrF64)))
                    && src != var
                    && out != var
                {
                    if let (Some(lo), Some(hi)) = (
                        match_clamp_if(&body[1], &vname, BinOp::Lt),
                        match_clamp_if(&body[2], &vname, BinOp::Gt),
                    ) {
                        if lo <= hi {
                            Some(VecPattern::ReluClampF64 {
                                out: out.clone(),
                                src,
                                lo,
                                hi,
                            })
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            match &body[0] {
            Stmt::Assign { name: acc, value } => {
                let Some(&(_, acc_ty)) = self.locals.get(acc) else {
                    return Ok(false);
                };
                if let Expr::BinOp {
                    op: BinOp::Add,
                    lhs,
                    rhs,
                } = value
                {
                    let other = if matches!(lhs.as_ref(), Expr::Var { name: n } if n == acc) {
                        Some(rhs.as_ref())
                    } else if matches!(rhs.as_ref(), Expr::Var { name: n } if n == acc) {
                        Some(lhs.as_ref())
                    } else {
                        None
                    };
                    if let Some(term) = other {
                        if acc_ty.is_float() {
                            if let Expr::BinOp {
                                op: BinOp::Mul,
                                lhs: ml,
                                rhs: mr,
                            } = term
                            {
                                if let (Some((a, a_off)), Some((b, b_off))) =
                                    (match_idx_with_off(ml), match_idx_with_off(mr))
                                {
                                    let a_info = self.locals.get(&a).copied();
                                    let b_info = self.locals.get(&b).copied();
                                    let not_rsi_rdx = |r: Reg64| !matches!(r, Reg64::Rsi | Reg64::Rdx);
                                    let off_ok = |o: &Option<String>| {
                                        o.as_ref().map_or(true, |on| {
                                            matches!(self.locals.get(on), Some(&(LocalLoc::Reg(r), ty)) if !ty.is_float() && not_rsi_rdx(r))
                                        })
                                    };
                                    if matches!(a_info, Some((LocalLoc::Reg(ra_r), PolyType::PtrF64)) if not_rsi_rdx(ra_r))
                                        && matches!(b_info, Some((LocalLoc::Reg(rb_r), PolyType::PtrF64)) if not_rsi_rdx(rb_r))
                                        && a != var
                                        && b != var
                                        && off_ok(&a_off)
                                        && off_ok(&b_off)
                                    {
                                        Some(VecPattern::DotF64 {
                                            acc: acc.clone(),
                                            a,
                                            a_off,
                                            b,
                                            b_off,
                                        })
                                    } else if a_off.is_none()
                                        && b_off.is_none()
                                        && matches!(a_info, Some((LocalLoc::Reg(_), PolyType::PtrF32)))
                                        && matches!(b_info, Some((LocalLoc::Reg(_), PolyType::PtrF32)))
                                        && a != var
                                        && b != var
                                    {
                                        Some(VecPattern::DotF32 {
                                            acc: acc.clone(),
                                            a,
                                            b,
                                        })
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            } else if let Some(a) = match_idx(term) {
                                match self.locals.get(&a) {
                                    Some(&(LocalLoc::Reg(_), PolyType::PtrF64)) if a != var => {
                                        Some(VecPattern::SumF64 {
                                            acc: acc.clone(),
                                            a,
                                        })
                                    }
                                    Some(&(LocalLoc::Reg(_), PolyType::PtrF32)) if a != var => {
                                        Some(VecPattern::SumF32 {
                                            acc: acc.clone(),
                                            a,
                                        })
                                    }
                                    _ => None,
                                }
                            } else {
                                None
                            }
                        } else if acc_ty == PolyType::I64 {
                            if let Some(a) = match_idx(term) {
                                match self.locals.get(&a) {
                                    Some(&(LocalLoc::Reg(_), PolyType::PtrI64))
                                        if a != var && acc != var =>
                                    {
                                        Some(VecPattern::SumI64 {
                                            acc: acc.clone(),
                                            a,
                                        })
                                    }
                                    Some(&(LocalLoc::Reg(_), PolyType::PtrI32))
                                        if a != var && acc != var =>
                                    {
                                        Some(VecPattern::SumI32 {
                                            acc: acc.clone(),
                                            a,
                                        })
                                    }
                                    _ => None,
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            Stmt::IndexAssign {
                array: out,
                index,
                value,
            } => {
                if !matches!(index, Expr::Var { name: idx } if idx == var) {
                    None
                } else if matches!(
                    self.locals.get(out),
                    Some(&(LocalLoc::Reg(_), PolyType::PtrU8))
                ) && out != var
                {
                    if let Expr::IntLit { value: iv } = value {
                        Some(VecPattern::FillU8 {
                            arr: out.clone(),
                            val: (*iv & 0xFF) as u8,
                        })
                    } else {
                        None
                    }
                } else if !matches!(
                    self.locals.get(out),
                    Some(&(LocalLoc::Reg(_), PolyType::PtrF64))
                ) {
                    None
                } else if let Expr::BinOp {
                    op: BinOp::Add | BinOp::Mul,
                    lhs,
                    rhs,
                } = value
                {
                    let is_mul = matches!(value, Expr::BinOp { op: BinOp::Mul, .. });
                    if let (Some(a), Some(b)) = (match_idx(lhs), match_idx(rhs)) {
                        let ok = matches!(
                            self.locals.get(&a),
                            Some(&(LocalLoc::Reg(_), PolyType::PtrF64))
                        ) && matches!(
                            self.locals.get(&b),
                            Some(&(LocalLoc::Reg(_), PolyType::PtrF64))
                        );
                        if ok && out != var && a != var && b != var {
                            Some(VecPattern::MapF64 {
                                out: out.clone(),
                                a,
                                b,
                                alpha: None,
                                is_mul,
                            })
                        } else {
                            None
                        }
                    } else if !is_mul {
                        // Match DAXPY: `alpha * a[i] + b[i]` or `b[i] + alpha * a[i]`
                        let match_daxpy = |mul_side: &Expr, add_side: &Expr| -> Option<VecPattern> {
                            let b = match_idx(add_side)?;
                            let Expr::BinOp {
                                op: BinOp::Mul,
                                lhs: ml,
                                rhs: mr,
                            } = mul_side
                            else {
                                return None;
                            };
                            let (alpha_name, a) = match (ml.as_ref(), mr.as_ref()) {
                                (Expr::Var { name: al }, idx_e) => (al.clone(), match_idx(idx_e)?),
                                (idx_e, Expr::Var { name: al }) => (al.clone(), match_idx(idx_e)?),
                                _ => return None,
                            };
                            let a_ok = matches!(
                                self.locals.get(&a),
                                Some(&(LocalLoc::Reg(_), PolyType::PtrF64))
                            );
                            let b_ok = matches!(
                                self.locals.get(&b),
                                Some(&(LocalLoc::Reg(_), PolyType::PtrF64))
                            );
                            let al_ok = matches!(
                                self.locals.get(&alpha_name),
                                Some(&(_, ty)) if ty.is_float()
                            );
                            if a_ok
                                && b_ok
                                && al_ok
                                && out != var
                                && a != var
                                && b != var
                                && alpha_name != var
                            {
                                Some(VecPattern::MapF64 {
                                    out: out.clone(),
                                    a,
                                    b,
                                    alpha: Some(alpha_name),
                                    is_mul: false,
                                })
                            } else {
                                None
                            }
                        };
                        // Match 3-array FMA3: `a[i] * b[i] + c[i]` or `c[i] + a[i] * b[i]`
                        let match_fma3 = |mul_side: &Expr, add_side: &Expr| -> Option<VecPattern> {
                            let c = match_idx(add_side)?;
                            let Expr::BinOp {
                                op: BinOp::Mul,
                                lhs: ml,
                                rhs: mr,
                            } = mul_side
                            else {
                                return None;
                            };
                            let (a, b) = (match_idx(ml)?, match_idx(mr)?);
                            let ok = matches!(
                                self.locals.get(&a),
                                Some(&(LocalLoc::Reg(_), PolyType::PtrF64))
                            ) && matches!(
                                self.locals.get(&b),
                                Some(&(LocalLoc::Reg(_), PolyType::PtrF64))
                            ) && matches!(
                                self.locals.get(&c),
                                Some(&(LocalLoc::Reg(_), PolyType::PtrF64))
                            );
                            if ok && out != var && a != var && b != var && c != var {
                                Some(VecPattern::Fma3F64 {
                                    out: out.clone(),
                                    a,
                                    b,
                                    c,
                                })
                            } else {
                                None
                            }
                        };
                        match_daxpy(lhs, rhs)
                            .or_else(|| match_daxpy(rhs, lhs))
                            .or_else(|| match_fma3(lhs, rhs))
                            .or_else(|| match_fma3(rhs, lhs))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            Stmt::If {
                cond: Expr::BinOp { op: BinOp::Ne, lhs, rhs },
                then_body,
                else_body,
            } if else_body.is_empty() && then_body.len() == 1 => {
                let arr_opt = if matches!(rhs.as_ref(), Expr::IntLit { value: 0 }) {
                    match_idx(lhs.as_ref())
                } else if matches!(lhs.as_ref(), Expr::IntLit { value: 0 }) {
                    match_idx(rhs.as_ref())
                } else {
                    None
                };
                if let (
                    Some(arr),
                    Stmt::Assign {
                        name: acc,
                        value: Expr::BinOp { op: BinOp::Add, lhs: al, rhs: ar },
                    },
                ) = (arr_opt, &then_body[0])
                {
                    let is_inc1 = (matches!(al.as_ref(), Expr::Var { name } if name == acc)
                        && matches!(ar.as_ref(), Expr::IntLit { value: 1 }))
                        || (matches!(ar.as_ref(), Expr::Var { name } if name == acc)
                            && matches!(al.as_ref(), Expr::IntLit { value: 1 }));
                    if is_inc1
                        && arr != var
                        && acc != var
                        && matches!(self.locals.get(&arr), Some(&(LocalLoc::Reg(_), PolyType::PtrU8)))
                        && matches!(self.locals.get(acc), Some(&(_, PolyType::I64)))
                    {
                        Some(VecPattern::CountNonZeroU8 {
                            acc: acc.clone(),
                            arr,
                        })
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
            }
        };

        let Some(pat) = pat else {
            return Ok(false);
        };

        let var_loc = self.alloc_local(var, PolyType::I64);
        let LocalLoc::Reg(idx_reg) = var_loc else {
            return Ok(false);
        };
        if matches!(idx_reg, Reg64::Rsi | Reg64::Rdx | Reg64::Rdi | Reg64::Rcx | Reg64::Rax) {
            return Ok(false);
        }

        // Evaluate start -> idx_reg; end -> Rdi
        let st_ty = self.compile_expr(start)?;
        if st_ty.is_float() {
            self.asm.cvttsd2si_rax_xmm0();
        }
        self.asm.mov_r64_r64(idx_reg, Reg64::Rax);

        let end_ty = self.compile_expr(end)?;
        if end_ty.is_float() {
            self.asm.cvttsd2si_rax_xmm0();
        }
        self.asm.mov_r64_r64(Reg64::Rdi, Reg64::Rax);

        // If idx >= end, exit immediately
        self.asm.cmp_r64_r64(idx_reg, Reg64::Rdi);
        let jge_done = self.asm.jcc_rel32_placeholder(0x8D);

        // rdi = exact unsigned trip count = end - idx (>= 1, zero signed overflow!)
        self.asm.sub_r64_r64(Reg64::Rdi, idx_reg);

        match pat {
            VecPattern::DotF64 { acc, a, a_off, b, b_off } => {
                let (acc_loc, _) = self.locals[&acc];
                let (LocalLoc::Reg(ra_raw), _) = self.locals[&a] else {
                    unreachable!()
                };
                let (LocalLoc::Reg(rb_raw), _) = self.locals[&b] else {
                    unreachable!()
                };
                // Support matmul-style `a[row_off + k] * b[col_off + k]` via 1-instruction `lea` base shift!
                let ra = if let Some(off_name) = a_off {
                    let (LocalLoc::Reg(roff), _) = self.locals[&off_name] else {
                        unreachable!()
                    };
                    self.asm.lea_r64_sib_disp(Reg64::Rsi, ra_raw, roff, 3, 0);
                    Reg64::Rsi
                } else {
                    ra_raw
                };
                let rb = if let Some(off_name) = b_off {
                    let (LocalLoc::Reg(roff), _) = self.locals[&off_name] else {
                        unreachable!()
                    };
                    self.asm.lea_r64_sib_disp(Reg64::Rdx, rb_raw, roff, 3, 0);
                    Reg64::Rdx
                } else {
                    rb_raw
                };

                // Pass 3: AVX-512F 4x-unrolled 32-wide ZMM+FMA loop when available, otherwise
                // 4x-unrolled 16-wide AVX2+FMA loop (falling back to 2x if fewer than 6 YMMs are free).
                let free_ymms = self.free_scratch_ymms();
                let extra_accs: Vec<u8> = free_ymms
                    .iter()
                    .copied()
                    .filter(|&r| r >= 4)
                    .collect();
                if avx512f_supported() && extra_accs.len() >= 2 {
                    let acc2 = extra_accs[0];
                    let acc3 = extra_accs[1];
                    // VEX `vxorpd ymm` zero-extends upper bits to clear all 512 bits of `zmm`.
                    self.asm.vxorpd_ymm(0, 0, 0);
                    self.asm.vxorpd_ymm(3, 3, 3);
                    self.asm.vxorpd_ymm(acc2, acc2, acc2);
                    self.asm.vxorpd_ymm(acc3, acc3, acc3);

                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                    self.asm.shift_r64_imm8(5, Reg64::Rcx, 5); // shr rcx, 5 (32-element chunks)
                    self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let jz_rem16 = self.asm.jcc_rel32_placeholder(0x84);

                    self.asm.align_to(32);
                    let vec32_head = self.asm.pos();
                    self.asm.vmovupd_zmm_load_indexed_disp64(1, ra, idx_reg, 0);
                    self.asm.vfmadd231pd_zmm_mem_indexed_disp64(0, 1, rb, idx_reg, 0);
                    self.asm.vmovupd_zmm_load_indexed_disp64(2, ra, idx_reg, 1);
                    self.asm.vfmadd231pd_zmm_mem_indexed_disp64(3, 2, rb, idx_reg, 1);
                    self.asm.vmovupd_zmm_load_indexed_disp64(1, ra, idx_reg, 2);
                    self.asm.vfmadd231pd_zmm_mem_indexed_disp64(acc2, 1, rb, idx_reg, 2);
                    self.asm.vmovupd_zmm_load_indexed_disp64(2, ra, idx_reg, 3);
                    self.asm.vfmadd231pd_zmm_mem_indexed_disp64(acc3, 2, rb, idx_reg, 3);
                    self.asm.add_r64_imm32(idx_reg, 32);
                    self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                    let jnz_vec32 = self.asm.jcc_rel32_placeholder(0x85);
                    self.asm.patch_rel32(jnz_vec32, vec32_head);
                    self.asm.vaddpd_zmm(0, 0, 3);
                    self.asm.vaddpd_zmm(acc2, acc2, acc3);
                    self.asm.vaddpd_zmm(0, 0, acc2);

                    let rem16_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_rem16, rem16_pos);
                    self.asm.test_r64_imm32(Reg64::Rdi, 16);
                    let jz_rem8 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.vmovupd_zmm_load_indexed_disp64(1, ra, idx_reg, 0);
                    self.asm.vfmadd231pd_zmm_mem_indexed_disp64(0, 1, rb, idx_reg, 0);
                    self.asm.vmovupd_zmm_load_indexed_disp64(2, ra, idx_reg, 1);
                    self.asm.vfmadd231pd_zmm_mem_indexed_disp64(0, 2, rb, idx_reg, 1);
                    self.asm.add_r64_imm32(idx_reg, 16);

                    let rem8_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_rem8, rem8_pos);
                    self.asm.test_r64_imm32(Reg64::Rdi, 8);
                    let jz_fold = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.vmovupd_zmm_load_indexed_disp64(1, ra, idx_reg, 0);
                    self.asm.vfmadd231pd_zmm_mem_indexed_disp64(0, 1, rb, idx_reg, 0);
                    self.asm.add_r64_imm32(idx_reg, 8);

                    let fold_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_fold, fold_pos);
                    self.asm.fold_zmm0_to_ymm0_f64();
                } else if extra_accs.len() >= 2 {
                    let acc2 = extra_accs[0];
                    let acc3 = extra_accs[1];
                    self.asm.vxorpd_ymm(0, 0, 0);
                    self.asm.vxorpd_ymm(3, 3, 3);
                    self.asm.vxorpd_ymm(acc2, acc2, acc2);
                    self.asm.vxorpd_ymm(acc3, acc3, acc3);

                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                    self.asm.shift_r64_imm8(5, Reg64::Rcx, 4); // shr rcx, 4 (16-element chunks)
                    self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let jz_vec8 = self.asm.jcc_rel32_placeholder(0x84);

                    let vec16_head = self.asm.pos();
                    self.asm.vmovupd_load_indexed_disp(1, ra, idx_reg, 0);
                    self.asm.vfmadd231pd_ymm_mem_indexed_disp(0, 1, rb, idx_reg, 0);
                    self.asm.vmovupd_load_indexed_disp(2, ra, idx_reg, 32);
                    self.asm.vfmadd231pd_ymm_mem_indexed_disp(3, 2, rb, idx_reg, 32);
                    self.asm.vmovupd_load_indexed_disp(1, ra, idx_reg, 64);
                    self.asm.vfmadd231pd_ymm_mem_indexed_disp(acc2, 1, rb, idx_reg, 64);
                    self.asm.vmovupd_load_indexed_disp(2, ra, idx_reg, 96);
                    self.asm.vfmadd231pd_ymm_mem_indexed_disp(acc3, 2, rb, idx_reg, 96);
                    self.asm.add_r64_imm32(idx_reg, 16);
                    self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                    let jnz_vec16 = self.asm.jcc_rel32_placeholder(0x85);
                    self.asm.patch_rel32(jnz_vec16, vec16_head);
                    self.asm.vaddpd_ymm(0, 0, 3);
                    self.asm.vaddpd_ymm(acc2, acc2, acc3);
                    self.asm.vaddpd_ymm(0, 0, acc2);

                    let vec8_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_vec8, vec8_pos);
                    self.asm.test_r64_imm32(Reg64::Rdi, 8);
                    let jz_vec4 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.vmovupd_load_indexed_disp(1, ra, idx_reg, 0);
                    self.asm.vfmadd231pd_ymm_mem_indexed_disp(0, 1, rb, idx_reg, 0);
                    self.asm.vmovupd_load_indexed_disp(2, ra, idx_reg, 32);
                    self.asm.vfmadd231pd_ymm_mem_indexed_disp(0, 2, rb, idx_reg, 32);
                    self.asm.add_r64_imm32(idx_reg, 8);

                    let vec4_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_vec4, vec4_pos);
                } else {
                    self.asm.vxorpd_ymm(0, 0, 0);
                    self.asm.vxorpd_ymm(3, 3, 3);
                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                    self.asm.shift_r64_imm8(5, Reg64::Rcx, 3); // shr rcx, 3 (8-element chunks)
                    self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let jz_vec4 = self.asm.jcc_rel32_placeholder(0x84);

                    let vec8_head = self.asm.pos();
                    self.asm.vmovupd_load_indexed_disp(1, ra, idx_reg, 0);
                    self.asm.vfmadd231pd_ymm_mem_indexed_disp(0, 1, rb, idx_reg, 0);
                    self.asm.vmovupd_load_indexed_disp(2, ra, idx_reg, 32);
                    self.asm.vfmadd231pd_ymm_mem_indexed_disp(3, 2, rb, idx_reg, 32);
                    self.asm.add_r64_imm32(idx_reg, 8);
                    self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                    let jnz_vec8 = self.asm.jcc_rel32_placeholder(0x85);
                    self.asm.patch_rel32(jnz_vec8, vec8_head);
                    self.asm.vaddpd_ymm(0, 0, 3);

                    let vec4_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_vec4, vec4_pos);
                }
                // Optional remaining 4-element chunk if `(trip & 4) != 0`
                self.asm.test_r64_imm32(Reg64::Rdi, 4);
                let jz_reduce = self.asm.jcc_rel32_placeholder(0x84);
                self.asm.vmovupd_load_indexed_disp(1, ra, idx_reg, 0);
                self.asm.vfmadd231pd_ymm_mem_indexed_disp(0, 1, rb, idx_reg, 0);
                self.asm.add_r64_imm32(idx_reg, 4);

                let reduce_pos = self.asm.pos();
                self.asm.patch_rel32(jz_reduce, reduce_pos);
                self.asm.hsum_ymm0_f64_to_xmm0();
                match acc_loc {
                    LocalLoc::Xmm(xa) => self.asm.addsd_xmm(xa, 0),
                    _ => {
                        self.load_local_xmm(1, acc_loc);
                        self.asm.addsd_xmm(0, 1);
                        self.store_local_xmm(acc_loc, 0);
                    }
                }

                self.asm.alu_r64_imm32(4, Reg64::Rdi, 3); // and rdi, 3
                let jz_done = self.asm.jcc_rel32_placeholder(0x84);

                let tail_head = self.asm.pos();
                self.asm.load_indexed_f64(0, ra, idx_reg);
                self.asm.load_indexed_f64(1, rb, idx_reg);
                self.asm.mulsd_xmm(0, 1);
                match acc_loc {
                    LocalLoc::Xmm(xa) => self.asm.addsd_xmm(xa, 0),
                    _ => {
                        self.load_local_xmm(1, acc_loc);
                        self.asm.addsd_xmm(0, 1);
                        self.store_local_xmm(acc_loc, 0);
                    }
                }
                self.asm.add_r64_imm32(idx_reg, 1);
                self.asm.sub_r64_imm32(Reg64::Rdi, 1);
                let jnz_tail = self.asm.jcc_rel32_placeholder(0x85);
                self.asm.patch_rel32(jnz_tail, tail_head);

                let done_pos = self.asm.pos();
                self.asm.patch_rel32(jge_done, done_pos);
                self.asm.patch_rel32(jz_done, done_pos);
            }
            VecPattern::DotF32 { acc, a, b } => {
                let (acc_loc, _) = self.locals[&acc];
                let (LocalLoc::Reg(ra), _) = self.locals[&a] else {
                    unreachable!()
                };
                let (LocalLoc::Reg(rb), _) = self.locals[&b] else {
                    unreachable!()
                };

                let free_ymms = self.free_scratch_ymms();
                let extra_accs: Vec<u8> = free_ymms.iter().copied().filter(|&r| r >= 4).collect();
                if avx512f_supported() && extra_accs.len() >= 2 {
                    // AVX-512F 4x-unrolled 32-wide F32->F64 widening ZMM+FMA (`vcvtps2pd` + `vfmadd231pd`)!
                    let acc2 = extra_accs[0];
                    let acc3 = extra_accs[1];
                    self.asm.vxorpd_ymm(0, 0, 0);
                    self.asm.vxorpd_ymm(3, 3, 3);
                    self.asm.vxorpd_ymm(acc2, acc2, acc2);
                    self.asm.vxorpd_ymm(acc3, acc3, acc3);

                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                    self.asm.shift_r64_imm8(5, Reg64::Rcx, 5); // shr rcx, 5 (32 f32/iter)
                    self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let jz_rem16 = self.asm.jcc_rel32_placeholder(0x84);

                    self.asm.align_to(32);
                    let vec32_head = self.asm.pos();
                    self.asm.vcvtps2pd_zmm_load_indexed_disp32(1, ra, idx_reg, 0);
                    self.asm.vcvtps2pd_zmm_load_indexed_disp32(2, rb, idx_reg, 0);
                    self.asm.vfmadd231pd_zmm(0, 1, 2);
                    self.asm.vcvtps2pd_zmm_load_indexed_disp32(1, ra, idx_reg, 1);
                    self.asm.vcvtps2pd_zmm_load_indexed_disp32(2, rb, idx_reg, 1);
                    self.asm.vfmadd231pd_zmm(3, 1, 2);
                    self.asm.vcvtps2pd_zmm_load_indexed_disp32(1, ra, idx_reg, 2);
                    self.asm.vcvtps2pd_zmm_load_indexed_disp32(2, rb, idx_reg, 2);
                    self.asm.vfmadd231pd_zmm(acc2, 1, 2);
                    self.asm.vcvtps2pd_zmm_load_indexed_disp32(1, ra, idx_reg, 3);
                    self.asm.vcvtps2pd_zmm_load_indexed_disp32(2, rb, idx_reg, 3);
                    self.asm.vfmadd231pd_zmm(acc3, 1, 2);
                    self.asm.add_r64_imm32(idx_reg, 32);
                    self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                    let jnz_vec32 = self.asm.jcc_rel32_placeholder(0x85);
                    self.asm.patch_rel32(jnz_vec32, vec32_head);
                    self.asm.vaddpd_zmm(0, 0, 3);
                    self.asm.vaddpd_zmm(acc2, acc2, acc3);
                    self.asm.vaddpd_zmm(0, 0, acc2);

                    let rem16_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_rem16, rem16_pos);
                    self.asm.test_r64_imm32(Reg64::Rdi, 16);
                    let jz_rem8 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.vcvtps2pd_zmm_load_indexed_disp32(1, ra, idx_reg, 0);
                    self.asm.vcvtps2pd_zmm_load_indexed_disp32(2, rb, idx_reg, 0);
                    self.asm.vfmadd231pd_zmm(0, 1, 2);
                    self.asm.vcvtps2pd_zmm_load_indexed_disp32(1, ra, idx_reg, 1);
                    self.asm.vcvtps2pd_zmm_load_indexed_disp32(2, rb, idx_reg, 1);
                    self.asm.vfmadd231pd_zmm(0, 1, 2);
                    self.asm.add_r64_imm32(idx_reg, 16);

                    let rem8_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_rem8, rem8_pos);
                    self.asm.test_r64_imm32(Reg64::Rdi, 8);
                    let jz_fold = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.vcvtps2pd_zmm_load_indexed_disp32(1, ra, idx_reg, 0);
                    self.asm.vcvtps2pd_zmm_load_indexed_disp32(2, rb, idx_reg, 0);
                    self.asm.vfmadd231pd_zmm(0, 1, 2);
                    self.asm.add_r64_imm32(idx_reg, 8);

                    let fold_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_fold, fold_pos);
                    self.asm.fold_zmm0_to_ymm0_f64();
                } else {
                    // 2x-unrolled 8-wide F32->F64 widening AVX2+FMA (`vcvtps2pd` + `vfmadd231pd`)
                    self.asm.vxorpd_ymm(0, 0, 0);
                    self.asm.vxorpd_ymm(3, 3, 3);
                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                    self.asm.shift_r64_imm8(5, Reg64::Rcx, 3); // shr rcx, 3 (8 f32/iter)
                    self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let jz_vec4 = self.asm.jcc_rel32_placeholder(0x84);

                    let vec8_head = self.asm.pos();
                    self.asm.vcvtps2pd_load_indexed_disp(1, ra, idx_reg, 0);
                    self.asm.vcvtps2pd_load_indexed_disp(2, rb, idx_reg, 0);
                    self.asm.vfmadd231pd_ymm(0, 1, 2);
                    self.asm.vcvtps2pd_load_indexed_disp(1, ra, idx_reg, 16);
                    self.asm.vcvtps2pd_load_indexed_disp(2, rb, idx_reg, 16);
                    self.asm.vfmadd231pd_ymm(3, 1, 2);
                    self.asm.add_r64_imm32(idx_reg, 8);
                    self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                    let jnz_vec8 = self.asm.jcc_rel32_placeholder(0x85);
                    self.asm.patch_rel32(jnz_vec8, vec8_head);
                    self.asm.vaddpd_ymm(0, 0, 3);

                    let vec4_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_vec4, vec4_pos);
                }
                self.asm.test_r64_imm32(Reg64::Rdi, 4);
                let jz_reduce = self.asm.jcc_rel32_placeholder(0x84);
                self.asm.vcvtps2pd_load_indexed_disp(1, ra, idx_reg, 0);
                self.asm.vcvtps2pd_load_indexed_disp(2, rb, idx_reg, 0);
                self.asm.vfmadd231pd_ymm(0, 1, 2);
                self.asm.add_r64_imm32(idx_reg, 4);

                let reduce_pos = self.asm.pos();
                self.asm.patch_rel32(jz_reduce, reduce_pos);
                self.asm.hsum_ymm0_f64_to_xmm0();
                match acc_loc {
                    LocalLoc::Xmm(xa) => self.asm.addsd_xmm(xa, 0),
                    _ => {
                        self.load_local_xmm(1, acc_loc);
                        self.asm.addsd_xmm(0, 1);
                        self.store_local_xmm(acc_loc, 0);
                    }
                }

                self.asm.alu_r64_imm32(4, Reg64::Rdi, 3);
                let jz_done = self.asm.jcc_rel32_placeholder(0x84);

                let tail_head = self.asm.pos();
                self.asm.load_indexed_f32(0, ra, idx_reg);
                self.asm.cvtss2sd_xmm0();
                self.asm.load_indexed_f32(1, rb, idx_reg);
                self.asm.sse2_xmm_xmm(0xF3, 0x5A, 1, 1);
                self.asm.mulsd_xmm(0, 1);
                match acc_loc {
                    LocalLoc::Xmm(xa) => self.asm.addsd_xmm(xa, 0),
                    _ => {
                        self.load_local_xmm(1, acc_loc);
                        self.asm.addsd_xmm(0, 1);
                        self.store_local_xmm(acc_loc, 0);
                    }
                }
                self.asm.add_r64_imm32(idx_reg, 1);
                self.asm.sub_r64_imm32(Reg64::Rdi, 1);
                let jnz_tail = self.asm.jcc_rel32_placeholder(0x85);
                self.asm.patch_rel32(jnz_tail, tail_head);

                let done_pos = self.asm.pos();
                self.asm.patch_rel32(jge_done, done_pos);
                self.asm.patch_rel32(jz_done, done_pos);
            }
            VecPattern::SumF64 { acc, a } => {
                let (acc_loc, _) = self.locals[&acc];
                let (LocalLoc::Reg(ra), _) = self.locals[&a] else {
                    unreachable!()
                };

                // AVX-512F 8x-unrolled 64-wide ZMM fused load+add loop when >=8 scratch ZMMs are
                // free (hides 3-cycle latency at 2/cycle issue with 1-byte EVEX disp8*64), else
                // 4x-unrolled 32-wide ZMM (reserved zmm0..zmm3), else AVX2 fallback.
                let free_ymms = self.free_scratch_ymms();
                if avx512f_supported() && free_ymms.len() >= 8 {
                    let accs = [
                        0u8,
                        free_ymms[1],
                        free_ymms[2],
                        free_ymms[3],
                        free_ymms[4],
                        free_ymms[5],
                        free_ymms[6],
                        free_ymms[7],
                    ];
                    for &a_reg in &accs {
                        self.asm.vxorpd_ymm(a_reg, a_reg, a_reg);
                    }
                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                    self.asm.shift_r64_imm8(5, Reg64::Rcx, 6); // shr rcx, 6 (64-element chunks)
                    self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let jz_rem32 = self.asm.jcc_rel32_placeholder(0x84);

                    self.asm.align_to(32);
                    let vec64_head = self.asm.pos();
                    for (k, &a_reg) in accs.iter().enumerate() {
                        self.asm.vaddpd_zmm_mem_indexed_disp64(a_reg, a_reg, ra, idx_reg, k as i8);
                    }
                    self.asm.add_r64_imm32(idx_reg, 64);
                    self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                    let jnz_vec64 = self.asm.jcc_rel32_placeholder(0x85);
                    self.asm.patch_rel32(jnz_vec64, vec64_head);

                    self.asm.vaddpd_zmm(accs[0], accs[0], accs[1]);
                    self.asm.vaddpd_zmm(accs[2], accs[2], accs[3]);
                    self.asm.vaddpd_zmm(accs[4], accs[4], accs[5]);
                    self.asm.vaddpd_zmm(accs[6], accs[6], accs[7]);
                    self.asm.vaddpd_zmm(accs[0], accs[0], accs[2]);
                    self.asm.vaddpd_zmm(accs[4], accs[4], accs[6]);
                    self.asm.vaddpd_zmm(0, accs[0], accs[4]);

                    let rem32_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_rem32, rem32_pos);
                    self.asm.test_r64_imm32(Reg64::Rdi, 32);
                    let jz_rem16 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.vaddpd_zmm_mem_indexed_disp64(0, 0, ra, idx_reg, 0);
                    self.asm.vaddpd_zmm_mem_indexed_disp64(0, 0, ra, idx_reg, 1);
                    self.asm.vaddpd_zmm_mem_indexed_disp64(0, 0, ra, idx_reg, 2);
                    self.asm.vaddpd_zmm_mem_indexed_disp64(0, 0, ra, idx_reg, 3);
                    self.asm.add_r64_imm32(idx_reg, 32);

                    let rem16_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_rem16, rem16_pos);
                    self.asm.test_r64_imm32(Reg64::Rdi, 16);
                    let jz_rem8 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.vaddpd_zmm_mem_indexed_disp64(0, 0, ra, idx_reg, 0);
                    self.asm.vaddpd_zmm_mem_indexed_disp64(0, 0, ra, idx_reg, 1);
                    self.asm.add_r64_imm32(idx_reg, 16);

                    let rem8_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_rem8, rem8_pos);
                    self.asm.test_r64_imm32(Reg64::Rdi, 8);
                    let jz_fold = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.vaddpd_zmm_mem_indexed_disp64(0, 0, ra, idx_reg, 0);
                    self.asm.add_r64_imm32(idx_reg, 8);

                    let fold_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_fold, fold_pos);
                    self.asm.fold_zmm0_to_ymm0_f64();
                } else if avx512f_supported() {
                    self.asm.vxorpd_ymm(0, 0, 0);
                    self.asm.vxorpd_ymm(1, 1, 1);
                    self.asm.vxorpd_ymm(2, 2, 2);
                    self.asm.vxorpd_ymm(3, 3, 3);
                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                    self.asm.shift_r64_imm8(5, Reg64::Rcx, 5); // shr rcx, 5 (32-element chunks)
                    self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let jz_rem16 = self.asm.jcc_rel32_placeholder(0x84);

                    self.asm.align_to(32);
                    let vec32_head = self.asm.pos();
                    self.asm.vaddpd_zmm_mem_indexed_disp64(0, 0, ra, idx_reg, 0);
                    self.asm.vaddpd_zmm_mem_indexed_disp64(1, 1, ra, idx_reg, 1);
                    self.asm.vaddpd_zmm_mem_indexed_disp64(2, 2, ra, idx_reg, 2);
                    self.asm.vaddpd_zmm_mem_indexed_disp64(3, 3, ra, idx_reg, 3);
                    self.asm.add_r64_imm32(idx_reg, 32);
                    self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                    let jnz_vec32 = self.asm.jcc_rel32_placeholder(0x85);
                    self.asm.patch_rel32(jnz_vec32, vec32_head);

                    self.asm.vaddpd_zmm(0, 0, 1);
                    self.asm.vaddpd_zmm(2, 2, 3);
                    self.asm.vaddpd_zmm(0, 0, 2);

                    let rem16_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_rem16, rem16_pos);
                    self.asm.test_r64_imm32(Reg64::Rdi, 16);
                    let jz_rem8 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.vaddpd_zmm_mem_indexed_disp64(0, 0, ra, idx_reg, 0);
                    self.asm.vaddpd_zmm_mem_indexed_disp64(0, 0, ra, idx_reg, 1);
                    self.asm.add_r64_imm32(idx_reg, 16);

                    let rem8_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_rem8, rem8_pos);
                    self.asm.test_r64_imm32(Reg64::Rdi, 8);
                    let jz_fold = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.vaddpd_zmm_mem_indexed_disp64(0, 0, ra, idx_reg, 0);
                    self.asm.add_r64_imm32(idx_reg, 8);

                    let fold_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_fold, fold_pos);
                    self.asm.fold_zmm0_to_ymm0_f64();
                } else if free_ymms.len() >= 8 {
                    let accs = [
                        0u8,
                        free_ymms[1],
                        free_ymms[2],
                        free_ymms[3],
                        free_ymms[4],
                        free_ymms[5],
                        free_ymms[6],
                        free_ymms[7],
                    ];
                    for &a_reg in &accs {
                        self.asm.vxorpd_ymm(a_reg, a_reg, a_reg);
                    }
                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                    self.asm.shift_r64_imm8(5, Reg64::Rcx, 5); // shr rcx, 5 (32-element chunks)
                    self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let jz_rem = self.asm.jcc_rel32_placeholder(0x84);

                    let vec32_head = self.asm.pos();
                    self.asm.vaddpd_ymm_mem_indexed_disp(accs[0], accs[0], ra, idx_reg, 0);
                    self.asm.vaddpd_ymm_mem_indexed_disp(accs[1], accs[1], ra, idx_reg, 32);
                    self.asm.vaddpd_ymm_mem_indexed_disp(accs[2], accs[2], ra, idx_reg, 64);
                    self.asm.vaddpd_ymm_mem_indexed_disp(accs[3], accs[3], ra, idx_reg, 96);
                    self.asm.add_r64_imm32(idx_reg, 16);
                    self.asm.vaddpd_ymm_mem_indexed_disp(accs[4], accs[4], ra, idx_reg, 0);
                    self.asm.vaddpd_ymm_mem_indexed_disp(accs[5], accs[5], ra, idx_reg, 32);
                    self.asm.vaddpd_ymm_mem_indexed_disp(accs[6], accs[6], ra, idx_reg, 64);
                    self.asm.vaddpd_ymm_mem_indexed_disp(accs[7], accs[7], ra, idx_reg, 96);
                    self.asm.add_r64_imm32(idx_reg, 16);
                    self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                    let jnz_vec32 = self.asm.jcc_rel32_placeholder(0x85);
                    self.asm.patch_rel32(jnz_vec32, vec32_head);

                    self.asm.vaddpd_ymm(accs[0], accs[0], accs[1]);
                    self.asm.vaddpd_ymm(accs[2], accs[2], accs[3]);
                    self.asm.vaddpd_ymm(accs[4], accs[4], accs[5]);
                    self.asm.vaddpd_ymm(accs[6], accs[6], accs[7]);
                    self.asm.vaddpd_ymm(accs[0], accs[0], accs[2]);
                    self.asm.vaddpd_ymm(accs[4], accs[4], accs[6]);
                    self.asm.vaddpd_ymm(0, accs[0], accs[4]);

                    let rem_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_rem, rem_pos);
                    // Handle remaining 16 / 8 / 4 chunks cleanly
                    self.asm.test_r64_imm32(Reg64::Rdi, 16);
                    let jz_rem8 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.vaddpd_ymm_mem_indexed_disp(0, 0, ra, idx_reg, 0);
                    self.asm.vaddpd_ymm_mem_indexed_disp(0, 0, ra, idx_reg, 32);
                    self.asm.vaddpd_ymm_mem_indexed_disp(0, 0, ra, idx_reg, 64);
                    self.asm.vaddpd_ymm_mem_indexed_disp(0, 0, ra, idx_reg, 96);
                    self.asm.add_r64_imm32(idx_reg, 16);

                    let rem8_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_rem8, rem8_pos);
                    self.asm.test_r64_imm32(Reg64::Rdi, 8);
                    let jz_vec4 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.vaddpd_ymm_mem_indexed_disp(0, 0, ra, idx_reg, 0);
                    self.asm.vaddpd_ymm_mem_indexed_disp(0, 0, ra, idx_reg, 32);
                    self.asm.add_r64_imm32(idx_reg, 8);

                    let vec4_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_vec4, vec4_pos);
                } else {
                    // 2x-unrolled dual-accumulator 8-wide F64 sum fallback
                    self.asm.vxorpd_ymm(0, 0, 0);
                    self.asm.vxorpd_ymm(3, 3, 3);
                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                    self.asm.shift_r64_imm8(5, Reg64::Rcx, 3);
                    self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let jz_vec4 = self.asm.jcc_rel32_placeholder(0x84);

                    let vec8_head = self.asm.pos();
                    self.asm.vaddpd_ymm_mem_indexed_disp(0, 0, ra, idx_reg, 0);
                    self.asm.vaddpd_ymm_mem_indexed_disp(3, 3, ra, idx_reg, 32);
                    self.asm.add_r64_imm32(idx_reg, 8);
                    self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                    let jnz_vec8 = self.asm.jcc_rel32_placeholder(0x85);
                    self.asm.patch_rel32(jnz_vec8, vec8_head);
                    self.asm.vaddpd_ymm(0, 0, 3);

                    let vec4_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_vec4, vec4_pos);
                }
                self.asm.test_r64_imm32(Reg64::Rdi, 4);
                let jz_reduce = self.asm.jcc_rel32_placeholder(0x84);
                self.asm.vaddpd_ymm_mem_indexed_disp(0, 0, ra, idx_reg, 0);
                self.asm.add_r64_imm32(idx_reg, 4);

                let reduce_pos = self.asm.pos();
                self.asm.patch_rel32(jz_reduce, reduce_pos);
                self.asm.hsum_ymm0_f64_to_xmm0();
                match acc_loc {
                    LocalLoc::Xmm(xa) => self.asm.addsd_xmm(xa, 0),
                    _ => {
                        self.load_local_xmm(1, acc_loc);
                        self.asm.addsd_xmm(0, 1);
                        self.store_local_xmm(acc_loc, 0);
                    }
                }

                self.asm.alu_r64_imm32(4, Reg64::Rdi, 3);
                let jz_done = self.asm.jcc_rel32_placeholder(0x84);

                let tail_head = self.asm.pos();
                self.asm.load_indexed_f64(0, ra, idx_reg);
                match acc_loc {
                    LocalLoc::Xmm(xa) => self.asm.addsd_xmm(xa, 0),
                    _ => {
                        self.load_local_xmm(1, acc_loc);
                        self.asm.addsd_xmm(0, 1);
                        self.store_local_xmm(acc_loc, 0);
                    }
                }
                self.asm.add_r64_imm32(idx_reg, 1);
                self.asm.sub_r64_imm32(Reg64::Rdi, 1);
                let jnz_tail = self.asm.jcc_rel32_placeholder(0x85);
                self.asm.patch_rel32(jnz_tail, tail_head);

                let done_pos = self.asm.pos();
                self.asm.patch_rel32(jge_done, done_pos);
                self.asm.patch_rel32(jz_done, done_pos);
            }
            VecPattern::SumF32 { acc, a } => {
                let (acc_loc, _) = self.locals[&acc];
                let (LocalLoc::Reg(ra), _) = self.locals[&a] else {
                    unreachable!()
                };

                // 2x-unrolled 8-wide F32->F64 widening sum (`vcvtps2pd` + `vaddpd`)
                self.asm.vxorpd_ymm(0, 0, 0);
                self.asm.vxorpd_ymm(3, 3, 3);
                self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                self.asm.shift_r64_imm8(5, Reg64::Rcx, 3);
                self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                let jz_vec4 = self.asm.jcc_rel32_placeholder(0x84);

                let vec8_head = self.asm.pos();
                self.asm.vcvtps2pd_load_indexed_disp(1, ra, idx_reg, 0);
                self.asm.vaddpd_ymm(0, 0, 1);
                self.asm.vcvtps2pd_load_indexed_disp(2, ra, idx_reg, 16);
                self.asm.vaddpd_ymm(3, 3, 2);
                self.asm.add_r64_imm32(idx_reg, 8);
                self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                let jnz_vec8 = self.asm.jcc_rel32_placeholder(0x85);
                self.asm.patch_rel32(jnz_vec8, vec8_head);
                self.asm.vaddpd_ymm(0, 0, 3);

                let vec4_pos = self.asm.pos();
                self.asm.patch_rel32(jz_vec4, vec4_pos);
                self.asm.test_r64_imm32(Reg64::Rdi, 4);
                let jz_reduce = self.asm.jcc_rel32_placeholder(0x84);
                self.asm.vcvtps2pd_load_indexed_disp(1, ra, idx_reg, 0);
                self.asm.vaddpd_ymm(0, 0, 1);
                self.asm.add_r64_imm32(idx_reg, 4);

                let reduce_pos = self.asm.pos();
                self.asm.patch_rel32(jz_reduce, reduce_pos);
                self.asm.hsum_ymm0_f64_to_xmm0();
                match acc_loc {
                    LocalLoc::Xmm(xa) => self.asm.addsd_xmm(xa, 0),
                    _ => {
                        self.load_local_xmm(1, acc_loc);
                        self.asm.addsd_xmm(0, 1);
                        self.store_local_xmm(acc_loc, 0);
                    }
                }

                self.asm.alu_r64_imm32(4, Reg64::Rdi, 3);
                let jz_done = self.asm.jcc_rel32_placeholder(0x84);

                let tail_head = self.asm.pos();
                self.asm.load_indexed_f32(0, ra, idx_reg);
                self.asm.cvtss2sd_xmm0();
                match acc_loc {
                    LocalLoc::Xmm(xa) => self.asm.addsd_xmm(xa, 0),
                    _ => {
                        self.load_local_xmm(1, acc_loc);
                        self.asm.addsd_xmm(0, 1);
                        self.store_local_xmm(acc_loc, 0);
                    }
                }
                self.asm.add_r64_imm32(idx_reg, 1);
                self.asm.sub_r64_imm32(Reg64::Rdi, 1);
                let jnz_tail = self.asm.jcc_rel32_placeholder(0x85);
                self.asm.patch_rel32(jnz_tail, tail_head);

                let done_pos = self.asm.pos();
                self.asm.patch_rel32(jge_done, done_pos);
                self.asm.patch_rel32(jz_done, done_pos);
            }
            VecPattern::SumI64 { acc, a } => {
                let (acc_loc, _) = self.locals[&acc];
                let (LocalLoc::Reg(ra), _) = self.locals[&a] else {
                    unreachable!()
                };

                // 2x-unrolled dual-accumulator 8-wide I64 sum (bit-exact mod 2^64!)
                self.asm.vpxor_ymm(0, 0, 0);
                self.asm.vpxor_ymm(3, 3, 3);
                self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                self.asm.shift_r64_imm8(5, Reg64::Rcx, 3);
                self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                let jz_vec4 = self.asm.jcc_rel32_placeholder(0x84);

                let vec8_head = self.asm.pos();
                self.asm.vmovdqu_load_indexed_disp(1, ra, idx_reg, 0);
                self.asm.vpaddq_ymm(0, 0, 1);
                self.asm.vmovdqu_load_indexed_disp(2, ra, idx_reg, 32);
                self.asm.vpaddq_ymm(3, 3, 2);
                self.asm.add_r64_imm32(idx_reg, 8);
                self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                let jnz_vec8 = self.asm.jcc_rel32_placeholder(0x85);
                self.asm.patch_rel32(jnz_vec8, vec8_head);
                self.asm.vpaddq_ymm(0, 0, 3);

                let vec4_pos = self.asm.pos();
                self.asm.patch_rel32(jz_vec4, vec4_pos);
                self.asm.test_r64_imm32(Reg64::Rdi, 4);
                let jz_reduce = self.asm.jcc_rel32_placeholder(0x84);
                self.asm.vmovdqu_load_indexed_disp(1, ra, idx_reg, 0);
                self.asm.vpaddq_ymm(0, 0, 1);
                self.asm.add_r64_imm32(idx_reg, 4);

                let reduce_pos = self.asm.pos();
                self.asm.patch_rel32(jz_reduce, reduce_pos);
                self.asm.hsum_ymm0_i64_to_rax();
                match acc_loc {
                    LocalLoc::Reg(racc) => self.asm.add_r64_r64(racc, Reg64::Rax),
                    _ => {
                        self.load_local_r64(Reg64::Rdx, acc_loc);
                        self.asm.add_r64_r64(Reg64::Rax, Reg64::Rdx);
                        self.store_local_r64(acc_loc, Reg64::Rax);
                    }
                }

                self.asm.alu_r64_imm32(4, Reg64::Rdi, 3);
                let jz_done = self.asm.jcc_rel32_placeholder(0x84);

                let tail_head = self.asm.pos();
                self.asm.load_indexed_i64(Reg64::Rax, ra, idx_reg);
                match acc_loc {
                    LocalLoc::Reg(racc) => self.asm.add_r64_r64(racc, Reg64::Rax),
                    _ => {
                        self.load_local_r64(Reg64::Rdx, acc_loc);
                        self.asm.add_r64_r64(Reg64::Rax, Reg64::Rdx);
                        self.store_local_r64(acc_loc, Reg64::Rax);
                    }
                }
                self.asm.add_r64_imm32(idx_reg, 1);
                self.asm.sub_r64_imm32(Reg64::Rdi, 1);
                let jnz_tail = self.asm.jcc_rel32_placeholder(0x85);
                self.asm.patch_rel32(jnz_tail, tail_head);

                let done_pos = self.asm.pos();
                self.asm.patch_rel32(jge_done, done_pos);
                self.asm.patch_rel32(jz_done, done_pos);
            }
            VecPattern::SumI32 { acc, a } => {
                let (acc_loc, _) = self.locals[&acc];
                let (LocalLoc::Reg(ra), _) = self.locals[&a] else {
                    unreachable!()
                };

                let free_ymms = self.free_scratch_ymms();
                let extra_accs: Vec<u8> = free_ymms.iter().copied().filter(|&r| r >= 4).collect();
                if avx512f_supported() && extra_accs.len() >= 2 {
                    // AVX-512F 4x-unrolled 32-wide I32->I64 widening ZMM sum (`vpmovsxdq` + `vpaddq`, ZERO overflow!)
                    let acc2 = extra_accs[0];
                    let acc3 = extra_accs[1];
                    self.asm.vpxor_ymm(0, 0, 0);
                    self.asm.vpxor_ymm(3, 3, 3);
                    self.asm.vpxor_ymm(acc2, acc2, acc2);
                    self.asm.vpxor_ymm(acc3, acc3, acc3);

                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                    self.asm.shift_r64_imm8(5, Reg64::Rcx, 5); // shr rcx, 5 (32 i32/iter)
                    self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let jz_rem16 = self.asm.jcc_rel32_placeholder(0x84);

                    self.asm.align_to(32);
                    let vec32_head = self.asm.pos();
                    self.asm.vpmovsxdq_zmm_load_indexed_disp32(1, ra, idx_reg, 0);
                    self.asm.vpaddq_zmm(0, 0, 1);
                    self.asm.vpmovsxdq_zmm_load_indexed_disp32(2, ra, idx_reg, 1);
                    self.asm.vpaddq_zmm(3, 3, 2);
                    self.asm.vpmovsxdq_zmm_load_indexed_disp32(1, ra, idx_reg, 2);
                    self.asm.vpaddq_zmm(acc2, acc2, 1);
                    self.asm.vpmovsxdq_zmm_load_indexed_disp32(2, ra, idx_reg, 3);
                    self.asm.vpaddq_zmm(acc3, acc3, 2);
                    self.asm.add_r64_imm32(idx_reg, 32);
                    self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                    let jnz_vec32 = self.asm.jcc_rel32_placeholder(0x85);
                    self.asm.patch_rel32(jnz_vec32, vec32_head);
                    self.asm.vpaddq_zmm(0, 0, 3);
                    self.asm.vpaddq_zmm(acc2, acc2, acc3);
                    self.asm.vpaddq_zmm(0, 0, acc2);

                    let rem16_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_rem16, rem16_pos);
                    self.asm.test_r64_imm32(Reg64::Rdi, 16);
                    let jz_rem8 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.vpmovsxdq_zmm_load_indexed_disp32(1, ra, idx_reg, 0);
                    self.asm.vpaddq_zmm(0, 0, 1);
                    self.asm.vpmovsxdq_zmm_load_indexed_disp32(2, ra, idx_reg, 1);
                    self.asm.vpaddq_zmm(0, 0, 2);
                    self.asm.add_r64_imm32(idx_reg, 16);

                    let rem8_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_rem8, rem8_pos);
                    self.asm.test_r64_imm32(Reg64::Rdi, 8);
                    let jz_fold = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.vpmovsxdq_zmm_load_indexed_disp32(1, ra, idx_reg, 0);
                    self.asm.vpaddq_zmm(0, 0, 1);
                    self.asm.add_r64_imm32(idx_reg, 8);

                    let fold_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_fold, fold_pos);
                    self.asm.fold_zmm0_to_ymm0_i64();
                } else {
                    // 2x-unrolled 8-wide I32 -> I64 sum via `vpmovsxdq` + `vpaddq` (ZERO 32-bit overflow!)
                    self.asm.vpxor_ymm(0, 0, 0);
                    self.asm.vpxor_ymm(3, 3, 3);
                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                    self.asm.shift_r64_imm8(5, Reg64::Rcx, 3);
                    self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let jz_vec4 = self.asm.jcc_rel32_placeholder(0x84);

                    let vec8_head = self.asm.pos();
                    self.asm.vpmovsxdq_load_indexed_disp(1, ra, idx_reg, 0);
                    self.asm.vpaddq_ymm(0, 0, 1);
                    self.asm.vpmovsxdq_load_indexed_disp(2, ra, idx_reg, 16);
                    self.asm.vpaddq_ymm(3, 3, 2);
                    self.asm.add_r64_imm32(idx_reg, 8);
                    self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                    let jnz_vec8 = self.asm.jcc_rel32_placeholder(0x85);
                    self.asm.patch_rel32(jnz_vec8, vec8_head);
                    self.asm.vpaddq_ymm(0, 0, 3);

                    let vec4_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_vec4, vec4_pos);
                }
                self.asm.test_r64_imm32(Reg64::Rdi, 4);
                let jz_reduce = self.asm.jcc_rel32_placeholder(0x84);
                self.asm.vpmovsxdq_load_indexed_disp(1, ra, idx_reg, 0);
                self.asm.vpaddq_ymm(0, 0, 1);
                self.asm.add_r64_imm32(idx_reg, 4);

                let reduce_pos = self.asm.pos();
                self.asm.patch_rel32(jz_reduce, reduce_pos);
                self.asm.hsum_ymm0_i64_to_rax();
                match acc_loc {
                    LocalLoc::Reg(racc) => self.asm.add_r64_r64(racc, Reg64::Rax),
                    _ => {
                        self.load_local_r64(Reg64::Rdx, acc_loc);
                        self.asm.add_r64_r64(Reg64::Rax, Reg64::Rdx);
                        self.store_local_r64(acc_loc, Reg64::Rax);
                    }
                }

                self.asm.alu_r64_imm32(4, Reg64::Rdi, 3);
                let jz_done = self.asm.jcc_rel32_placeholder(0x84);

                let tail_head = self.asm.pos();
                self.asm.load_indexed_i32(Reg64::Rax, ra, idx_reg);
                match acc_loc {
                    LocalLoc::Reg(racc) => self.asm.add_r64_r64(racc, Reg64::Rax),
                    _ => {
                        self.load_local_r64(Reg64::Rdx, acc_loc);
                        self.asm.add_r64_r64(Reg64::Rax, Reg64::Rdx);
                        self.store_local_r64(acc_loc, Reg64::Rax);
                    }
                }
                self.asm.add_r64_imm32(idx_reg, 1);
                self.asm.sub_r64_imm32(Reg64::Rdi, 1);
                let jnz_tail = self.asm.jcc_rel32_placeholder(0x85);
                self.asm.patch_rel32(jnz_tail, tail_head);

                let done_pos = self.asm.pos();
                self.asm.patch_rel32(jge_done, done_pos);
                self.asm.patch_rel32(jz_done, done_pos);
            }
            VecPattern::MapF64 {
                out,
                a,
                b,
                alpha,
                is_mul,
            } => {
                let (LocalLoc::Reg(rout), _) = self.locals[&out] else {
                    unreachable!()
                };
                let (LocalLoc::Reg(ra), _) = self.locals[&a] else {
                    unreachable!()
                };
                let (LocalLoc::Reg(rb), _) = self.locals[&b] else {
                    unreachable!()
                };
                let alpha_loc = alpha.as_ref().map(|an| self.locals[an].0);

                let use_zmm = avx512f_supported();
                let alias_width: i32 = if use_zmm { 128 } else { 32 };
                // Unconditional runtime aliasing guard: verify `out` does not partially
                // overlap `a` or `b` within `alias_width` bytes (`0 < out - src < alias_width`).
                let mut alias_fallback_patches = Vec::new();
                for &src in &[ra, rb] {
                    if src != rout {
                        self.asm.mov_r64_r64(Reg64::Rax, rout);
                        self.asm.sub_r64_r64(Reg64::Rax, src);
                        self.asm.test_r64_r64(Reg64::Rax, Reg64::Rax);
                        let jz_exact = self.asm.jcc_rel32_placeholder(0x84);
                        self.asm.cmp_r64_imm32(Reg64::Rax, alias_width);
                        alias_fallback_patches.push(self.asm.jcc_rel32_placeholder(0x82)); // jb scalar
                        let ok_pos = self.asm.pos();
                        self.asm.patch_rel32(jz_exact, ok_pos);
                    }
                }

                if use_zmm {
                    // AVX-512F 2x-unrolled 16-wide ZMM DAXPY / MapF64!
                    if let Some(aloc) = alpha_loc {
                        self.load_local_xmm(3, aloc);
                        self.asm.vbroadcastsd_zmm_xmm(3, 3);
                    }
                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                    self.asm.shift_r64_imm8(5, Reg64::Rcx, 4); // shr rcx, 4 (16 f64/iter)
                    self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let jz_rem8 = self.asm.jcc_rel32_placeholder(0x84);

                    self.asm.align_to(32);
                    let vec16_head = self.asm.pos();
                    for chunk in 0..2i8 {
                        self.asm.vmovupd_zmm_load_indexed_disp64(0, ra, idx_reg, chunk);
                        self.asm.vmovupd_zmm_load_indexed_disp64(1, rb, idx_reg, chunk);
                        if alpha_loc.is_some() {
                            self.asm.vfmadd231pd_zmm(1, 3, 0);
                            self.asm.vmovupd_zmm_store_indexed_disp64(rout, idx_reg, 1, chunk);
                        } else if is_mul {
                            self.asm.vmulpd_zmm(0, 0, 1);
                            self.asm.vmovupd_zmm_store_indexed_disp64(rout, idx_reg, 0, chunk);
                        } else {
                            self.asm.vaddpd_zmm(0, 0, 1);
                            self.asm.vmovupd_zmm_store_indexed_disp64(rout, idx_reg, 0, chunk);
                        }
                    }
                    self.asm.add_r64_imm32(idx_reg, 16);
                    self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                    let jnz_vec16 = self.asm.jcc_rel32_placeholder(0x85);
                    self.asm.patch_rel32(jnz_vec16, vec16_head);

                    let rem8_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_rem8, rem8_pos);
                    self.asm.test_r64_imm32(Reg64::Rdi, 8);
                    let jz_tail = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.vmovupd_zmm_load_indexed_disp64(0, ra, idx_reg, 0);
                    self.asm.vmovupd_zmm_load_indexed_disp64(1, rb, idx_reg, 0);
                    if alpha_loc.is_some() {
                        self.asm.vfmadd231pd_zmm(1, 3, 0);
                        self.asm.vmovupd_zmm_store_indexed_disp64(rout, idx_reg, 1, 0);
                    } else if is_mul {
                        self.asm.vmulpd_zmm(0, 0, 1);
                        self.asm.vmovupd_zmm_store_indexed_disp64(rout, idx_reg, 0, 0);
                    } else {
                        self.asm.vaddpd_zmm(0, 0, 1);
                        self.asm.vmovupd_zmm_store_indexed_disp64(rout, idx_reg, 0, 0);
                    }
                    self.asm.add_r64_imm32(idx_reg, 8);

                    let tail_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_tail, tail_pos);
                    self.asm.vzeroupper();
                    self.asm.alu_r64_imm32(4, Reg64::Rdi, 7); // and rdi, 7
                } else {
                    // rcx = trip >> 2
                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                    self.asm.shift_r64_imm8(5, Reg64::Rcx, 2);
                    self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let jz_tail = self.asm.jcc_rel32_placeholder(0x84);

                    if let Some(aloc) = alpha_loc {
                        self.load_local_xmm(3, aloc);
                        self.asm.vbroadcastsd_ymm_xmm(3, 3);
                    }

                    let vec_head = self.asm.pos();
                    self.asm.vmovupd_load_indexed(0, ra, idx_reg);
                    self.asm.vmovupd_load_indexed(1, rb, idx_reg);
                    if alpha_loc.is_some() {
                        // ymm1 = ymm3 * ymm0 + ymm1 (alpha * a[i] + b[i])
                        self.asm.vfmadd231pd_ymm(1, 3, 0);
                        self.asm.vmovupd_store_indexed(rout, idx_reg, 1);
                    } else if is_mul {
                        self.asm.vmulpd_ymm(0, 0, 1);
                        self.asm.vmovupd_store_indexed(rout, idx_reg, 0);
                    } else {
                        self.asm.vaddpd_ymm(0, 0, 1);
                        self.asm.vmovupd_store_indexed(rout, idx_reg, 0);
                    }
                    self.asm.add_r64_imm32(idx_reg, 4);
                    self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                    let jnz_vec = self.asm.jcc_rel32_placeholder(0x85);
                    self.asm.patch_rel32(jnz_vec, vec_head);
                    self.asm.vzeroupper();

                    let tail_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_tail, tail_pos);
                    self.asm.alu_r64_imm32(4, Reg64::Rdi, 3); // and rdi, 3
                }
                let jz_done = self.asm.jcc_rel32_placeholder(0x84);

                // Shared scalar tail (also target for runtime aliasing fallback with full `rdi` trip!)
                let scalar_entry = self.asm.pos();
                for p in alias_fallback_patches {
                    self.asm.patch_rel32(p, scalar_entry);
                }
                let tail_head = self.asm.pos();
                self.asm.load_indexed_f64(0, ra, idx_reg);
                self.asm.load_indexed_f64(1, rb, idx_reg);
                if let Some(aloc) = alpha_loc {
                    self.load_local_xmm(2, aloc);
                    self.asm.mulsd_xmm(0, 2);
                    self.asm.addsd_xmm(0, 1);
                } else if is_mul {
                    self.asm.mulsd_xmm(0, 1);
                } else {
                    self.asm.addsd_xmm(0, 1);
                }
                self.asm.store_indexed_f64(rout, idx_reg, 0);
                self.asm.add_r64_imm32(idx_reg, 1);
                self.asm.sub_r64_imm32(Reg64::Rdi, 1);
                let jnz_tail = self.asm.jcc_rel32_placeholder(0x85);
                self.asm.patch_rel32(jnz_tail, tail_head);

                let done_pos = self.asm.pos();
                self.asm.patch_rel32(jge_done, done_pos);
                self.asm.patch_rel32(jz_done, done_pos);
            }
            VecPattern::Fma3F64 { out, a, b, c } => {
                let (LocalLoc::Reg(rout), _) = self.locals[&out] else {
                    unreachable!()
                };
                let (LocalLoc::Reg(ra), _) = self.locals[&a] else {
                    unreachable!()
                };
                let (LocalLoc::Reg(rb), _) = self.locals[&b] else {
                    unreachable!()
                };
                let (LocalLoc::Reg(rc), _) = self.locals[&c] else {
                    unreachable!()
                };

                let use_zmm = avx512f_supported();
                let alias_width: i32 = if use_zmm { 128 } else { 32 };
                // Unconditional runtime aliasing guard against all 3 inputs `a, b, c`.
                let mut alias_fallback_patches = Vec::new();
                for &src in &[ra, rb, rc] {
                    if src != rout {
                        self.asm.mov_r64_r64(Reg64::Rax, rout);
                        self.asm.sub_r64_r64(Reg64::Rax, src);
                        self.asm.test_r64_r64(Reg64::Rax, Reg64::Rax);
                        let jz_exact = self.asm.jcc_rel32_placeholder(0x84);
                        self.asm.cmp_r64_imm32(Reg64::Rax, alias_width);
                        alias_fallback_patches.push(self.asm.jcc_rel32_placeholder(0x82));
                        let ok_pos = self.asm.pos();
                        self.asm.patch_rel32(jz_exact, ok_pos);
                    }
                }

                if use_zmm {
                    // AVX-512F 2x-unrolled 16-wide ZMM FMA3 (`out[i] = a[i] * b[i] + c[i]`)
                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                    self.asm.shift_r64_imm8(5, Reg64::Rcx, 4); // shr rcx, 4 (16 f64/iter)
                    self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let jz_rem8 = self.asm.jcc_rel32_placeholder(0x84);

                    self.asm.align_to(32);
                    let vec16_head = self.asm.pos();
                    for chunk in 0..2i8 {
                        self.asm.vmovupd_zmm_load_indexed_disp64(0, ra, idx_reg, chunk);
                        self.asm.vmovupd_zmm_load_indexed_disp64(1, rb, idx_reg, chunk);
                        self.asm.vmovupd_zmm_load_indexed_disp64(2, rc, idx_reg, chunk);
                        self.asm.vfmadd231pd_zmm(2, 0, 1);
                        self.asm.vmovupd_zmm_store_indexed_disp64(rout, idx_reg, 2, chunk);
                    }
                    self.asm.add_r64_imm32(idx_reg, 16);
                    self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                    let jnz_vec16 = self.asm.jcc_rel32_placeholder(0x85);
                    self.asm.patch_rel32(jnz_vec16, vec16_head);

                    let rem8_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_rem8, rem8_pos);
                    self.asm.test_r64_imm32(Reg64::Rdi, 8);
                    let jz_tail = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.vmovupd_zmm_load_indexed_disp64(0, ra, idx_reg, 0);
                    self.asm.vmovupd_zmm_load_indexed_disp64(1, rb, idx_reg, 0);
                    self.asm.vmovupd_zmm_load_indexed_disp64(2, rc, idx_reg, 0);
                    self.asm.vfmadd231pd_zmm(2, 0, 1);
                    self.asm.vmovupd_zmm_store_indexed_disp64(rout, idx_reg, 2, 0);
                    self.asm.add_r64_imm32(idx_reg, 8);

                    let tail_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_tail, tail_pos);
                    self.asm.vzeroupper();
                    self.asm.alu_r64_imm32(4, Reg64::Rdi, 7); // and rdi, 7
                } else {
                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                    self.asm.shift_r64_imm8(5, Reg64::Rcx, 2); // shr rcx, 2 (4 f64/iter)
                    self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let jz_tail = self.asm.jcc_rel32_placeholder(0x84);

                    let vec_head = self.asm.pos();
                    self.asm.vmovupd_load_indexed(0, ra, idx_reg);
                    self.asm.vmovupd_load_indexed(1, rb, idx_reg);
                    self.asm.vmovupd_load_indexed(2, rc, idx_reg);
                    self.asm.vfmadd231pd_ymm(2, 0, 1);
                    self.asm.vmovupd_store_indexed(rout, idx_reg, 2);
                    self.asm.add_r64_imm32(idx_reg, 4);
                    self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                    let jnz_vec = self.asm.jcc_rel32_placeholder(0x85);
                    self.asm.patch_rel32(jnz_vec, vec_head);
                    self.asm.vzeroupper();

                    let tail_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_tail, tail_pos);
                    self.asm.alu_r64_imm32(4, Reg64::Rdi, 3); // and rdi, 3
                }
                let jz_done = self.asm.jcc_rel32_placeholder(0x84);

                let scalar_entry = self.asm.pos();
                for p in alias_fallback_patches {
                    self.asm.patch_rel32(p, scalar_entry);
                }
                let tail_head = self.asm.pos();
                self.asm.load_indexed_f64(0, ra, idx_reg);
                self.asm.load_indexed_f64(1, rb, idx_reg);
                self.asm.load_indexed_f64(2, rc, idx_reg);
                self.asm.mulsd_xmm(0, 1);
                self.asm.addsd_xmm(0, 2);
                self.asm.store_indexed_f64(rout, idx_reg, 0);
                self.asm.add_r64_imm32(idx_reg, 1);
                self.asm.sub_r64_imm32(Reg64::Rdi, 1);
                let jnz_tail = self.asm.jcc_rel32_placeholder(0x85);
                self.asm.patch_rel32(jnz_tail, tail_head);

                let done_pos = self.asm.pos();
                self.asm.patch_rel32(jge_done, done_pos);
                self.asm.patch_rel32(jz_done, done_pos);
            }
            VecPattern::ReluClampF64 { out, src, lo, hi } => {
                let (LocalLoc::Reg(rout), _) = self.locals[&out] else {
                    unreachable!()
                };
                let (LocalLoc::Reg(rsrc), _) = self.locals[&src] else {
                    unreachable!()
                };

                let use_zmm = avx512f_supported();
                let alias_width: i32 = if use_zmm { 128 } else { 32 };
                let mut alias_fallback_patches = Vec::new();
                if rsrc != rout {
                    self.asm.mov_r64_r64(Reg64::Rax, rout);
                    self.asm.sub_r64_r64(Reg64::Rax, rsrc);
                    self.asm.test_r64_r64(Reg64::Rax, Reg64::Rax);
                    let jz_exact = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.cmp_r64_imm32(Reg64::Rax, alias_width);
                    alias_fallback_patches.push(self.asm.jcc_rel32_placeholder(0x82));
                    let ok_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_exact, ok_pos);
                }

                // Load lo -> xmm2, hi -> xmm3
                self.asm.mov_r64_imm64(Reg64::Rax, lo.to_bits());
                self.asm.movq_xmm_rax(2);
                self.asm.mov_r64_imm64(Reg64::Rax, hi.to_bits());
                self.asm.movq_xmm_rax(3);

                if use_zmm {
                    self.asm.vbroadcastsd_zmm_xmm(2, 2);
                    self.asm.vbroadcastsd_zmm_xmm(3, 3);
                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                    self.asm.shift_r64_imm8(5, Reg64::Rcx, 4); // shr rcx, 4 (16 f64/iter)
                    self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let jz_rem8 = self.asm.jcc_rel32_placeholder(0x84);

                    self.asm.align_to(32);
                    let vec16_head = self.asm.pos();
                    self.asm.vmovupd_zmm_load_indexed_disp64(0, rsrc, idx_reg, 0);
                    self.asm.vmovupd_zmm_load_indexed_disp64(1, rsrc, idx_reg, 1);
                    self.asm.vmaxpd_zmm(0, 2, 0);
                    self.asm.vmaxpd_zmm(1, 2, 1);
                    self.asm.vminpd_zmm(0, 3, 0);
                    self.asm.vminpd_zmm(1, 3, 1);
                    self.asm.vmovupd_zmm_store_indexed_disp64(rout, idx_reg, 0, 0);
                    self.asm.vmovupd_zmm_store_indexed_disp64(rout, idx_reg, 1, 1);
                    self.asm.add_r64_imm32(idx_reg, 16);
                    self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                    let jnz_vec16 = self.asm.jcc_rel32_placeholder(0x85);
                    self.asm.patch_rel32(jnz_vec16, vec16_head);

                    let rem8_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_rem8, rem8_pos);
                    self.asm.test_r64_imm32(Reg64::Rdi, 8);
                    let jz_tail = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.vmovupd_zmm_load_indexed_disp64(0, rsrc, idx_reg, 0);
                    self.asm.vmaxpd_zmm(0, 2, 0);
                    self.asm.vminpd_zmm(0, 3, 0);
                    self.asm.vmovupd_zmm_store_indexed_disp64(rout, idx_reg, 0, 0);
                    self.asm.add_r64_imm32(idx_reg, 8);

                    let tail_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_tail, tail_pos);
                    self.asm.vzeroupper();
                    self.asm.alu_r64_imm32(4, Reg64::Rdi, 7);
                } else {
                    self.asm.vbroadcastsd_ymm_xmm(2, 2);
                    self.asm.vbroadcastsd_ymm_xmm(3, 3);
                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                    self.asm.shift_r64_imm8(5, Reg64::Rcx, 2);
                    self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let jz_tail = self.asm.jcc_rel32_placeholder(0x84);

                    let vec_head = self.asm.pos();
                    self.asm.vmovupd_load_indexed(0, rsrc, idx_reg);
                    self.asm.vmaxpd_ymm(0, 2, 0);
                    self.asm.vminpd_ymm(0, 3, 0);
                    self.asm.vmovupd_store_indexed(rout, idx_reg, 0);
                    self.asm.add_r64_imm32(idx_reg, 4);
                    self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                    let jnz_vec = self.asm.jcc_rel32_placeholder(0x85);
                    self.asm.patch_rel32(jnz_vec, vec_head);
                    self.asm.vzeroupper();

                    let tail_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_tail, tail_pos);
                    self.asm.alu_r64_imm32(4, Reg64::Rdi, 3);
                }
                let jz_done = self.asm.jcc_rel32_placeholder(0x84);

                // Scalar tail (also runtime aliasing fallback)
                let scalar_entry = self.asm.pos();
                for p in alias_fallback_patches {
                    self.asm.patch_rel32(p, scalar_entry);
                }
                self.asm.mov_r64_imm64(Reg64::Rax, lo.to_bits());
                self.asm.movq_xmm_rax(2);
                self.asm.mov_r64_imm64(Reg64::Rax, hi.to_bits());
                self.asm.movq_xmm_rax(3);
                let tail_head = self.asm.pos();
                self.asm.load_indexed_f64(0, rsrc, idx_reg);
                self.asm.sse2_xmm_xmm(0xF2, 0x10, 1, 2); // movsd xmm1, xmm2
                self.asm.sse2_xmm_xmm(0xF2, 0x5F, 1, 0); // maxsd xmm1, xmm0
                self.asm.sse2_xmm_xmm(0xF2, 0x10, 0, 3); // movsd xmm0, xmm3
                self.asm.sse2_xmm_xmm(0xF2, 0x5D, 0, 1); // minsd xmm0, xmm1
                self.asm.store_indexed_f64(rout, idx_reg, 0);
                self.asm.add_r64_imm32(idx_reg, 1);
                self.asm.sub_r64_imm32(Reg64::Rdi, 1);
                let jnz_tail = self.asm.jcc_rel32_placeholder(0x85);
                self.asm.patch_rel32(jnz_tail, tail_head);

                let done_pos = self.asm.pos();
                self.asm.patch_rel32(jge_done, done_pos);
                self.asm.patch_rel32(jz_done, done_pos);
            }
            VecPattern::FillU8 { arr, val } => {
                let (LocalLoc::Reg(ra), _) = self.locals[&arr] else {
                    unreachable!()
                };
                // 32-byte AVX2 `vmovdqu` store loop
                self.asm.mov_r64_imm64(Reg64::Rax, val as u64);
                self.asm.movq_xmm_rax(0);
                self.asm.vpbroadcastb_ymm_xmm(0, 0);

                self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                self.asm.shift_r64_imm8(5, Reg64::Rcx, 5); // shr rcx, 5 (32 bytes/iter)
                self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                let jz_tail = self.asm.jcc_rel32_placeholder(0x84);

                self.asm.align_to(32);
                let vec_head = self.asm.pos();
                self.asm.vmovdqu_store_u8_indexed(ra, idx_reg, 0);
                self.asm.add_r64_imm32(idx_reg, 32);
                self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                let jnz_vec = self.asm.jcc_rel32_placeholder(0x85);
                self.asm.patch_rel32(jnz_vec, vec_head);
                self.asm.vzeroupper();

                let tail_pos = self.asm.pos();
                self.asm.patch_rel32(jz_tail, tail_pos);
                self.asm.alu_r64_imm32(4, Reg64::Rdi, 31);
                let jz_done = self.asm.jcc_rel32_placeholder(0x84);

                self.asm.mov_r64_imm64(Reg64::Rax, val as u64);
                let tail_head = self.asm.pos();
                self.asm.store_indexed_u8(ra, idx_reg, Reg64::Rax);
                self.asm.add_r64_imm32(idx_reg, 1);
                self.asm.sub_r64_imm32(Reg64::Rdi, 1);
                let jnz_tail = self.asm.jcc_rel32_placeholder(0x85);
                self.asm.patch_rel32(jnz_tail, tail_head);

                let done_pos = self.asm.pos();
                self.asm.patch_rel32(jge_done, done_pos);
                self.asm.patch_rel32(jz_done, done_pos);
            }
            VecPattern::CountNonZeroU8 { acc, arr } => {
                let (acc_loc, _) = self.locals[&acc];
                let (LocalLoc::Reg(ra), _) = self.locals[&arr] else {
                    unreachable!()
                };
                // 32-byte branchless AVX2 `vpcmpeqb` + `vpmovmskb` + `not` + `popcnt`!
                self.asm.vpxor_ymm(0, 0, 0);
                self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rdi);
                self.asm.shift_r64_imm8(5, Reg64::Rcx, 5); // shr rcx, 5 (32 bytes/iter)
                self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                let jz_tail = self.asm.jcc_rel32_placeholder(0x84);

                self.asm.align_to(32);
                let vec_head = self.asm.pos();
                self.asm.vmovdqu_load_u8_indexed(1, ra, idx_reg);
                self.asm.vpcmpeqb_ymm(1, 1, 0);
                self.asm.vpmovmskb_eax_ymm(1);
                self.asm.not_eax();
                self.asm.popcnt_eax_eax();
                match acc_loc {
                    LocalLoc::Reg(racc) => self.asm.add_r64_r64(racc, Reg64::Rax),
                    _ => {
                        self.load_local_r64(Reg64::Rdx, acc_loc);
                        self.asm.add_r64_r64(Reg64::Rax, Reg64::Rdx);
                        self.store_local_r64(acc_loc, Reg64::Rax);
                    }
                }
                self.asm.add_r64_imm32(idx_reg, 32);
                self.asm.sub_r64_imm32(Reg64::Rcx, 1);
                let jnz_vec = self.asm.jcc_rel32_placeholder(0x85);
                self.asm.patch_rel32(jnz_vec, vec_head);
                self.asm.vzeroupper();

                let tail_pos = self.asm.pos();
                self.asm.patch_rel32(jz_tail, tail_pos);
                self.asm.alu_r64_imm32(4, Reg64::Rdi, 31);
                let jz_done = self.asm.jcc_rel32_placeholder(0x84);

                let tail_head = self.asm.pos();
                self.asm.load_indexed_u8(Reg64::Rax, ra, idx_reg);
                self.asm.test_r64_r64(Reg64::Rax, Reg64::Rax);
                let jz_skip = self.asm.jcc_rel32_placeholder(0x84);
                match acc_loc {
                    LocalLoc::Reg(racc) => self.asm.add_r64_imm32(racc, 1),
                    _ => {
                        self.load_local_r64(Reg64::Rdx, acc_loc);
                        self.asm.add_r64_imm32(Reg64::Rdx, 1);
                        self.store_local_r64(acc_loc, Reg64::Rdx);
                    }
                }
                let skip_pos = self.asm.pos();
                self.asm.patch_rel32(jz_skip, skip_pos);
                self.asm.add_r64_imm32(idx_reg, 1);
                self.asm.sub_r64_imm32(Reg64::Rdi, 1);
                let jnz_tail = self.asm.jcc_rel32_placeholder(0x85);
                self.asm.patch_rel32(jnz_tail, tail_head);

                let done_pos = self.asm.pos();
                self.asm.patch_rel32(jge_done, done_pos);
                self.asm.patch_rel32(jz_done, done_pos);
            }
        }
        Ok(true)
    }

    /// Emit a 3-operand VEX scalar f64 assignment directly into `LocalLoc::Xmm(dst)` when AVX2 is
    /// available (eliminating `movapd` round-trips through `xmm0` while staying 100% IEEE-754 exact).
    fn try_compile_vex_f64_to_xmm(&mut self, dst: u8, expr: &Expr) -> Result<bool> {
        if !avx2_fma_supported() {
            return Ok(false);
        }
        let Expr::BinOp { op, lhs, rhs } = expr else {
            return Ok(false);
        };
        if !matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div) {
            return Ok(false);
        }
        let resolve_xmm = |fc: &Self, e: &Expr| -> Option<u8> {
            fc.local_float_xmm(e).or_else(|| match e {
                Expr::FloatLit { value } => fc.hoisted_f64_xmm(*value),
                _ => None,
            })
        };
        if let (Some(xl), Some(xr)) = (resolve_xmm(self, lhs), resolve_xmm(self, rhs)) {
            match op {
                BinOp::Add => self.asm.vaddsd_xmm(dst, xl, xr),
                BinOp::Sub => self.asm.vsubsd_xmm(dst, xl, xr),
                BinOp::Mul => self.asm.vmulsd_xmm(dst, xl, xr),
                BinOp::Div => self.asm.vdivsd_xmm(dst, xl, xr),
                _ => unreachable!(),
            }
            return Ok(true);
        }
        if let Some(xr) = resolve_xmm(self, rhs) {
            let lt = self.compile_expr(lhs)?;
            if !lt.is_float() {
                self.asm.cvtsi2sd_xmm0_rax();
            }
            match op {
                BinOp::Add => self.asm.vaddsd_xmm(dst, 0, xr),
                BinOp::Sub => self.asm.vsubsd_xmm(dst, 0, xr),
                BinOp::Mul => self.asm.vmulsd_xmm(dst, 0, xr),
                BinOp::Div => self.asm.vdivsd_xmm(dst, 0, xr),
                _ => unreachable!(),
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// 8-wide AVX-512F bit-exact scalar-order-preserving `f64` induction-loop reduction pre-loop
    /// (e.g., `newton-sqrt-5m`: `while (i <= N) { x = (double)i; g = ...; s = s + g; i = i + 1; }`).
    /// Accumulates all 8 lanes in exact left-to-right IEEE-754 scalar order (`WrongAcc == 0`) and
    /// falls through cleanly to the scalar `While` loop for the remaining `0..7` tail iterations.
    fn try_emit_avx512_f64_while_preloop(&mut self, cond: &Expr, body: &[Stmt]) -> Result<bool> {
        if !avx512f_supported() || !self.is_leaf || self.has_stack_args || body.len() < 3 {
            return Ok(false);
        }
        // 1. Match `cond`: `i <= end` or `i < end` with `i` in a GP register and `end` immutable.
        let Expr::BinOp {
            op: cond_op,
            lhs: cond_lhs,
            rhs: cond_rhs,
        } = cond
        else {
            return Ok(false);
        };
        let is_le = match cond_op {
            BinOp::Le => true,
            BinOp::Lt => false,
            _ => return Ok(false),
        };
        let Expr::Var { name: ivar } = cond_lhs.as_ref() else {
            return Ok(false);
        };
        let Some(ri) = self.local_int_reg(cond_lhs) else {
            return Ok(false);
        };
        enum VecEnd {
            Imm(i32),
            Reg(Reg64, String),
        }
        let vec_end = match cond_rhs.as_ref() {
            Expr::IntLit { value } => match i32::try_from(*value) {
                Ok(v) => VecEnd::Imm(v),
                Err(_) => return Ok(false),
            },
            Expr::Var { name: ename } if ename != ivar => match self.local_int_reg(cond_rhs) {
                Some(rend) => VecEnd::Reg(rend, ename.clone()),
                None => return Ok(false),
            },
            _ => return Ok(false),
        };

        // 2. Last statement must be `i = i + 1` (and `i` not mutated elsewhere in `body`).
        let Some(Stmt::Assign {
            name: step_var,
            value: step_val,
        }) = body.last()
        else {
            return Ok(false);
        };
        if step_var != ivar {
            return Ok(false);
        }
        let step_ok = matches!(
            step_val,
            Expr::BinOp { op: BinOp::Add, lhs, rhs }
                if (matches!(lhs.as_ref(), Expr::Var { name } if name == ivar)
                    && matches!(rhs.as_ref(), Expr::IntLit { value: 1 }))
                || (matches!(rhs.as_ref(), Expr::Var { name } if name == ivar)
                    && matches!(lhs.as_ref(), Expr::IntLit { value: 1 }))
        );
        if !step_ok {
            return Ok(false);
        }

        // 3. Second-to-last statement must be `acc = acc + rhs_var` with `acc` in XMM.
        let Stmt::Assign {
            name: acc_name,
            value: acc_val,
        } = &body[body.len() - 2]
        else {
            return Ok(false);
        };
        if acc_name == ivar {
            return Ok(false);
        }
        let Some(&(LocalLoc::Xmm(acc_xmm), acc_ty)) = self.locals.get(acc_name) else {
            return Ok(false);
        };
        if !acc_ty.is_float() {
            return Ok(false);
        }
        let rhs_var = match acc_val {
            Expr::BinOp {
                op: BinOp::Add,
                lhs,
                rhs,
            } => match (lhs.as_ref(), rhs.as_ref()) {
                (Expr::Var { name: l }, Expr::Var { name: r }) if l == acc_name && r != acc_name => {
                    r.as_str()
                }
                (Expr::Var { name: l }, Expr::Var { name: r }) if r == acc_name && l != acc_name => {
                    l.as_str()
                }
                _ => return Ok(false),
            },
            _ => return Ok(false),
        };

        // 4. Validate all earlier statements are pure straight-line f64 ops on loop-local vars.
        let compute_stmts = &body[..body.len() - 2];
        let mut loop_locals: Vec<String> = Vec::new();
        let mut float_consts: Vec<u64> = Vec::new();
        let mut uses_iv_cast = false;

        fn check_vec_expr(
            e: &Expr,
            ivar: &str,
            acc_name: &str,
            defined: &[String],
            consts: &mut Vec<u64>,
            uses_iv_cast: &mut bool,
        ) -> bool {
            match e {
                Expr::Cast { expr, target } if *target == PolyType::F64 => {
                    if matches!(expr.as_ref(), Expr::Var { name } if name == ivar) {
                        *uses_iv_cast = true;
                        true
                    } else {
                        false
                    }
                }
                Expr::FloatLit { value } => {
                    let b = value.to_bits();
                    if !consts.contains(&b) {
                        consts.push(b);
                    }
                    true
                }
                Expr::Var { name } => name != acc_name && name != ivar && defined.iter().any(|d| d == name),
                Expr::BinOp { op, lhs, rhs } => {
                    matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)
                        && check_vec_expr(lhs, ivar, acc_name, defined, consts, uses_iv_cast)
                        && check_vec_expr(rhs, ivar, acc_name, defined, consts, uses_iv_cast)
                }
                _ => false,
            }
        }

        for st in compute_stmts {
            match st {
                Stmt::VarDecl { name, ty, init } => {
                    if name == ivar
                        || name == acc_name
                        || self.locals.contains_key(name)
                        || matches!(&vec_end, VecEnd::Reg(_, en) if en == name)
                    {
                        return Ok(false);
                    }
                    if let Some(t) = ty {
                        if !t.is_float() {
                            return Ok(false);
                        }
                    }
                    if !check_vec_expr(init, ivar, acc_name, &loop_locals, &mut float_consts, &mut uses_iv_cast) {
                        return Ok(false);
                    }
                    if !loop_locals.contains(name) {
                        loop_locals.push(name.clone());
                    }
                }
                Stmt::Assign { name, value } => {
                    if !loop_locals.contains(name) {
                        return Ok(false);
                    }
                    if !check_vec_expr(value, ivar, acc_name, &loop_locals, &mut float_consts, &mut uses_iv_cast) {
                        return Ok(false);
                    }
                }
                _ => return Ok(false),
            }
        }
        if !uses_iv_cast || !loop_locals.iter().any(|n| n == rhs_var) {
            return Ok(false);
        }

        // 5. Allocate strictly disjoint ZMM registers (preserve all live outer `self.locals` XMMs
        //    and all `self.hoisted_f64_consts` XMMs; scratch zmm0..zmm3 are always available).
        let mut reserved = [false; 16];
        for (loc, _) in self.locals.values() {
            if let LocalLoc::Xmm(x) = *loc {
                if (x as usize) < 16 {
                    reserved[x as usize] = true;
                }
            }
        }
        for &x in self.hoisted_f64_consts.values() {
            if (x as usize) < 16 {
                reserved[x as usize] = true;
            }
        }
        // Scratch registers zmm0, zmm1, zmm2, zmm3 are reserved for expression evaluation + hsum.
        for s in 0..4usize {
            if reserved[s] {
                return Ok(false);
            }
            reserved[s] = true;
        }
        let mut free_zmm: Vec<u8> = (4u8..16).filter(|&r| !reserved[r as usize]).collect();
        let needed = 2 + loop_locals.len() + float_consts.len();
        if free_zmm.len() < needed {
            return Ok(false);
        }
        let zmm_iv = free_zmm.remove(0);
        let zmm_step8 = free_zmm.remove(0);
        let mut local_zmm: HashMap<String, u8> = HashMap::new();
        for name in &loop_locals {
            local_zmm.insert(name.clone(), free_zmm.remove(0));
        }
        let mut const_zmm: HashMap<u64, u8> = HashMap::new();
        for bits in &float_consts {
            const_zmm.insert(*bits, free_zmm.remove(0));
        }

        // Recursive ZMM expression emitter: evaluates sub-expressions strictly into scratch pool
        // `scratch..=3` (never overwriting any `local_zmm` variable before it is read!), and writes
        // the final root operation directly into `root_dst` when `is_root` is true.
        fn emit_zmm_expr(
            asm: &mut X86Asm,
            e: &Expr,
            root_dst: Option<u8>,
            scratch: u8,
            zmm_iv: u8,
            local_zmm: &HashMap<String, u8>,
            const_zmm: &HashMap<u64, u8>,
        ) -> Option<u8> {
            match e {
                Expr::Cast { .. } => Some(zmm_iv),
                Expr::FloatLit { value } => const_zmm.get(&value.to_bits()).copied(),
                Expr::Var { name } => local_zmm.get(name).copied(),
                Expr::BinOp { op, lhs, rhs } => {
                    let lr = emit_zmm_expr(asm, lhs, None, scratch, zmm_iv, local_zmm, const_zmm)?;
                    let next_scratch = if lr <= 3 { scratch.max(lr + 1) } else { scratch };
                    let rr = emit_zmm_expr(asm, rhs, None, next_scratch, zmm_iv, local_zmm, const_zmm)?;
                    let dst = match root_dst {
                        Some(d) => d,
                        None => {
                            if scratch > 3 {
                                return None;
                            }
                            scratch
                        }
                    };
                    match op {
                        BinOp::Add => asm.vaddpd_zmm(dst, lr, rr),
                        BinOp::Sub => asm.vsubpd_zmm(dst, lr, rr),
                        BinOp::Mul => asm.vmulpd_zmm(dst, lr, rr),
                        BinOp::Div => asm.vdivpd_zmm(dst, lr, rr),
                        _ => return None,
                    }
                    Some(dst)
                }
                _ => None,
            }
        }

        // Pre-verify expression nesting fits in scratch registers `0..=3` BEFORE emitting ANY bytes.
        {
            let mut dry_asm = X86Asm::default();
            for st in compute_stmts {
                let (name, expr) = match st {
                    Stmt::VarDecl { name, init, .. } => (name, init),
                    Stmt::Assign { name, value } => (name, value),
                    _ => unreachable!(),
                };
                let dst = local_zmm[name];
                if emit_zmm_expr(&mut dry_asm, expr, Some(dst), 0, zmm_iv, &local_zmm, &const_zmm).is_none() {
                    return Ok(false);
                }
            }
        }

        // 6. Emit runtime bounds & exact-f64-range guard (`-(2^50) <= i, end <= +(2^50)` and >= 8 iters).
        //    Skip cleanly to scalar tail if not satisfied (leaving `ri` and `acc_xmm` untouched).
        let mut skip_patches: Vec<usize> = Vec::new();
        self.asm.mov_r64_imm64(Reg64::Rax, (-(1i64 << 50)) as u64);
        self.asm.cmp_r64_r64(ri, Reg64::Rax);
        skip_patches.push(self.asm.jcc_rel32_placeholder(0x8C)); // jl skip
        let limit_delta: i32 = if is_le { 7 } else { 8 };
        match &vec_end {
            VecEnd::Imm(e32) => {
                let lim = (*e32 as i64) - (limit_delta as i64);
                self.asm.mov_r64_imm64(Reg64::Rdx, lim as u64);
            }
            VecEnd::Reg(rend, _) => {
                // Guard lower bound before subtracting `limit_delta` to prevent signed i64 underflow.
                self.asm.cmp_r64_r64(*rend, Reg64::Rax);
                skip_patches.push(self.asm.jcc_rel32_placeholder(0x8C)); // jl skip
                self.asm.mov_r64_imm64(Reg64::Rax, (1i64 << 50) as u64);
                self.asm.cmp_r64_r64(*rend, Reg64::Rax);
                skip_patches.push(self.asm.jcc_rel32_placeholder(0x8F)); // jg skip
                self.asm.mov_r64_r64(Reg64::Rdx, *rend);
                self.asm.sub_r64_imm32(Reg64::Rdx, limit_delta);
            }
        }
        self.asm.cmp_r64_r64(ri, Reg64::Rdx);
        skip_patches.push(self.asm.jcc_rel32_placeholder(0x8F)); // jg skip (fewer than 8 iters)

        // 7. Initialize `zmm_iv = [(f64)ri, (f64)(ri+1), ..., (f64)(ri+7)]` on stack (16B aligned).
        self.asm.sub_rsp_imm8(64);
        for lane in 0..8i32 {
            self.asm.lea_r64_base_disp(Reg64::Rax, ri, lane);
            self.asm.cvtsi2sd_xmm0_rax();
            // movsd [rsp + lane*8], xmm0
            self.asm.emit(&[0xF2, 0x0F, 0x11, 0x44, 0x24, (lane * 8) as u8]);
        }
        self.asm.vmovupd_zmm_load_base(zmm_iv, Reg64::Rsp);
        self.asm.add_rsp_imm8(64);

        // Broadcast `8.0` and every distinct f64 literal into dedicated ZMM registers.
        self.asm.mov_r64_imm64(Reg64::Rax, 8.0_f64.to_bits());
        self.asm.movq_xmm_rax(0);
        self.asm.vbroadcastsd_zmm_xmm(zmm_step8, 0);
        for (&bits, &zreg) in &const_zmm {
            self.asm.mov_r64_imm64(Reg64::Rax, bits);
            self.asm.movq_xmm_rax(0);
            self.asm.vbroadcastsd_zmm_xmm(zreg, 0);
        }

        // 8. Emit 16-byte aligned 8-wide AVX-512F hot loop!
        self.asm.align_to(16);
        let vec_head = self.asm.pos();
        for st in compute_stmts {
            let (name, expr) = match st {
                Stmt::VarDecl { name, init, .. } => (name, init),
                Stmt::Assign { name, value } => (name, value),
                _ => unreachable!(),
            };
            let dst = local_zmm[name];
            let res_reg =
                emit_zmm_expr(&mut self.asm, expr, Some(dst), 0, zmm_iv, &local_zmm, &const_zmm)
                    .unwrap();
            if res_reg != dst {
                // `vmovapd zmm{dst}, zmm{res_reg}` (EVEX.512.66.0F.W1 28 /r)
                self.asm.emit_evex((dst >> 3) & 1, 0, (res_reg >> 3) & 1, 1, 1, 0, 2, 1);
                self.asm.emit(&[0x28, 0xC0 | ((dst & 7) << 3) | (res_reg & 7)]);
            }
        }

        // Exact left-to-right IEEE-754 scalar order horizontal accumulation of `res_zmm` into `acc_xmm`!
        let res_zmm = local_zmm[rhs_var];
        // Lanes 0, 1 (low 128b of res_zmm)
        self.asm.vaddsd_xmm(acc_xmm, acc_xmm, res_zmm);
        self.asm.vunpckhpd_xmm(0, res_zmm, res_zmm);
        self.asm.vaddsd_xmm(acc_xmm, acc_xmm, 0);
        // Lanes 2, 3 (high 128b of low 256b of res_zmm)
        self.asm.vextractf128_xmm_ymm(1, res_zmm, 1);
        self.asm.vaddsd_xmm(acc_xmm, acc_xmm, 1);
        self.asm.vunpckhpd_xmm(0, 1, 1);
        self.asm.vaddsd_xmm(acc_xmm, acc_xmm, 0);
        // Extract upper 256b (lanes 4..7) into ymm2
        self.asm.vextractf64x4_ymm_zmm(2, res_zmm, 1);
        // Lanes 4, 5
        self.asm.vaddsd_xmm(acc_xmm, acc_xmm, 2);
        self.asm.vunpckhpd_xmm(0, 2, 2);
        self.asm.vaddsd_xmm(acc_xmm, acc_xmm, 0);
        // Lanes 6, 7
        self.asm.vextractf128_xmm_ymm(1, 2, 1);
        self.asm.vaddsd_xmm(acc_xmm, acc_xmm, 1);
        self.asm.vunpckhpd_xmm(0, 1, 1);
        self.asm.vaddsd_xmm(acc_xmm, acc_xmm, 0);

        // Advance induction vector & scalar counter by 8
        self.asm.vaddpd_zmm(zmm_iv, zmm_iv, zmm_step8);
        self.asm.add_r64_imm32(ri, 8);
        self.asm.cmp_r64_r64(ri, Reg64::Rdx);
        let jle_back = self.asm.jcc_rel32_placeholder(0x8E);
        self.asm.patch_rel32(jle_back, vec_head);

        self.asm.vzeroupper();
        let skip_pos = self.asm.pos();
        for sp in skip_patches {
            self.asm.patch_rel32(sp, skip_pos);
        }
        Ok(true)
    }

    fn compile_stmt(&mut self, stmt: &Stmt) -> Result<()> {
        match stmt {
            Stmt::VarDecl { name, ty, init } => {
                let expr_ty = self.infer_expr_type(init);
                let final_ty = ty.unwrap_or(expr_ty);
                let slot = self.alloc_local(name, final_ty);
                if let (LocalLoc::Reg(rx), Expr::IntLit { value: imm }) = (slot, init) {
                    if !final_ty.is_float() {
                        self.asm.mov_r64_imm64(rx, *imm as u64);
                        return Ok(());
                    }
                }
                if let (LocalLoc::Reg(rx), Some(ry)) = (slot, self.local_int_reg(init)) {
                    if !final_ty.is_float() {
                        self.asm.mov_r64_r64(rx, ry);
                        return Ok(());
                    }
                }
                if let LocalLoc::Xmm(dst) = slot {
                    if final_ty.is_float() && self.try_compile_vex_f64_to_xmm(dst, init)? {
                        return Ok(());
                    }
                }
                let got_ty = self.compile_expr(init)?;
                self.coerce_and_store(slot, got_ty, final_ty);
                Ok(())
            }
            Stmt::Assign { name, value } => {
                if self.try_compile_inplace_assign(name, value)? {
                    return Ok(());
                }
                if let Some(&(LocalLoc::Xmm(dst), target_ty)) = self.locals.get(name) {
                    if target_ty.is_float() && self.try_compile_vex_f64_to_xmm(dst, value)? {
                        return Ok(());
                    }
                }
                let got_ty = self.compile_expr(value)?;
                let (slot, target_ty) = if let Some((s, t)) = self.locals.get(name) {
                    (*s, *t)
                } else {
                    let s = self.alloc_local(name, got_ty);
                    (s, got_ty)
                };
                self.coerce_and_store(slot, got_ty, target_ty);
                Ok(())
            }
            Stmt::IndexAssign {
                array,
                index,
                value,
            } => {
                let (arr_loc, arr_ty) = *self.locals.get(array).ok_or_else(|| {
                    PolyglotError::CodegenError(format!("unknown array variable '{array}'"))
                })?;
                // Zero-spill fast path when array & index are both in GP registers!
                if let (LocalLoc::Reg(rb), Some(ri)) = (arr_loc, self.local_int_reg(index)) {
                    let val_ty = self.compile_expr(value)?;
                    match arr_ty {
                        PolyType::PtrI64 => {
                            if val_ty.is_float() {
                                self.asm.cvttsd2si_rax_xmm0();
                            }
                            self.asm.store_indexed_i64(rb, ri, Reg64::Rax);
                        }
                        PolyType::PtrI32 => {
                            if val_ty.is_float() {
                                self.asm.cvttsd2si_rax_xmm0();
                            }
                            self.asm.store_indexed_i32(rb, ri, Reg64::Rax);
                        }
                        PolyType::PtrU8 => {
                            if val_ty.is_float() {
                                self.asm.cvttsd2si_rax_xmm0();
                            }
                            self.asm.store_indexed_u8(rb, ri, Reg64::Rax);
                        }
                        PolyType::PtrF64 => {
                            if !val_ty.is_float() {
                                self.asm.cvtsi2sd_xmm0_rax();
                            }
                            self.asm.store_indexed_f64(rb, ri, 0);
                        }
                        PolyType::PtrF32 => {
                            if !val_ty.is_float() {
                                self.asm.cvtsi2sd_xmm0_rax();
                            }
                            self.asm.cvtsd2ss_xmm0();
                            self.asm.store_indexed_f32(rb, ri, 0);
                        }
                        other => {
                            return Err(PolyglotError::CodegenError(format!(
                                "zero-legacy x86_64 backend does not yet support index store on {other:?}"
                            )));
                        }
                    }
                    return Ok(());
                }

                let idx_ty = self.compile_expr(index)?;
                if idx_ty.is_float() {
                    self.asm.cvttsd2si_rax_xmm0();
                }
                let idx_slot = self.alloc_temp_slot();
                self.asm.store_rbp_r64(idx_slot, Reg64::Rax);

                let val_ty = self.compile_expr(value)?;
                self.load_local_r64(Reg64::Rdx, arr_loc);
                self.asm.load_rbp_r64(Reg64::Rcx, idx_slot);
                self.free_temp_slot(idx_slot);
                match arr_ty {
                    PolyType::PtrI64 => {
                        if val_ty.is_float() {
                            self.asm.cvttsd2si_rax_xmm0();
                        }
                        self.asm.store_indexed_i64(Reg64::Rdx, Reg64::Rcx, Reg64::Rax);
                    }
                    PolyType::PtrI32 => {
                        if val_ty.is_float() {
                            self.asm.cvttsd2si_rax_xmm0();
                        }
                        self.asm.store_indexed_i32(Reg64::Rdx, Reg64::Rcx, Reg64::Rax);
                    }
                    PolyType::PtrU8 => {
                        if val_ty.is_float() {
                            self.asm.cvttsd2si_rax_xmm0();
                        }
                        self.asm.store_indexed_u8(Reg64::Rdx, Reg64::Rcx, Reg64::Rax);
                    }
                    PolyType::PtrF64 => {
                        if !val_ty.is_float() {
                            self.asm.cvtsi2sd_xmm0_rax();
                        }
                        self.asm.store_indexed_f64(Reg64::Rdx, Reg64::Rcx, 0);
                    }
                    PolyType::PtrF32 => {
                        if !val_ty.is_float() {
                            self.asm.cvtsi2sd_xmm0_rax();
                        }
                        self.asm.cvtsd2ss_xmm0();
                        self.asm.store_indexed_f32(Reg64::Rdx, Reg64::Rcx, 0);
                    }
                    other => {
                        return Err(PolyglotError::CodegenError(format!(
                            "zero-legacy x86_64 backend does not yet support index store on {other:?}"
                        )));
                    }
                }
                Ok(())
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                // Direct conditional break/continue: emit a single `jcc_if_true target` instead of `jcc +5; jmp target`.
                if else_body.is_empty() && !self.loops.is_empty() && then_body.len() == 1 {
                    match &then_body[0] {
                        Stmt::Break => {
                            let p = self.compile_branch_if_true(cond)?;
                            self.loops.last_mut().unwrap().break_patches.push(p);
                            return Ok(());
                        }
                        Stmt::Continue => {
                            let p = self.compile_branch_if_true(cond)?;
                            self.loops.last_mut().unwrap().continue_patches.push(p);
                            return Ok(());
                        }
                        _ => {}
                    }
                }
                let jz_else = self.compile_branch_if_false(cond)?;
                for s in then_body {
                    self.compile_stmt(s)?;
                }
                if else_body.is_empty() {
                    let end_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_else, end_pos);
                } else {
                    let jmp_end = self.asm.jmp_rel32_placeholder();
                    let else_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_else, else_pos);
                    for s in else_body {
                        self.compile_stmt(s)?;
                    }
                    let end_pos = self.asm.pos();
                    self.asm.patch_rel32(jmp_end, end_pos);
                }
                Ok(())
            }
            Stmt::While { cond, body } => {
                // Pass 6: 8-wide AVX-512F bit-exact scalar-order-preserving f64 induction reduction pre-loop
                // (falls through cleanly to the scalar While loop below for the remaining 0..7 tail iterations).
                let _ = self.try_emit_avx512_f64_while_preloop(cond, body)?;
                let mut body_mutated = HashSet::new();
                collect_mutated_vars(body, &mut body_mutated);
                let hoisted_barrett = self.hoist_barrett_divisors(body, None, &body_mutated);
                // Bottom-tested loop rotation for cheap pure integer/bitmask conditions (1 branch/iter instead of 2).
                let cheap_int_cond = is_pure_nontrapping_expr(cond)
                    && (self.match_bitmask_zero_cond(cond).is_some()
                        || self.local_int_reg(cond).is_some()
                        || matches!(
                            cond,
                            Expr::BinOp { op, lhs, rhs }
                                if CmpFlagCc::from_binop(*op).is_some()
                                    && !self.expr_may_be_float(lhs)
                                    && !self.expr_may_be_float(rhs)
                        ));
                if cheap_int_cond {
                    let jz_exit = self.compile_branch_if_false(cond)?;
                    if !self.has_stack_args && self.next_slot == 0 {
                        self.asm.align_to(16);
                    }
                    let body_head = self.asm.pos();
                    self.loops.push(LoopCtx {
                        break_patches: Vec::new(),
                        continue_patches: Vec::new(),
                    });
                    for s in body {
                        self.compile_stmt(s)?;
                    }
                    let ctx = self.loops.pop().unwrap();
                    let cont_pos = self.asm.pos();
                    for cp in ctx.continue_patches {
                        self.asm.patch_rel32(cp, cont_pos);
                    }
                    let j_back = self.compile_branch_if_true(cond)?;
                    self.asm.patch_rel32(j_back, body_head);
                    let exit_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_exit, exit_pos);
                    for bp in ctx.break_patches {
                        self.asm.patch_rel32(bp, exit_pos);
                    }
                } else {
                    let loop_head = self.asm.pos();
                    let jz_exit = self.compile_branch_if_false(cond)?;
                    self.loops.push(LoopCtx {
                        break_patches: Vec::new(),
                        continue_patches: Vec::new(),
                    });
                    for s in body {
                        self.compile_stmt(s)?;
                    }
                    let ctx = self.loops.pop().unwrap();
                    for cp in ctx.continue_patches {
                        self.asm.patch_rel32(cp, loop_head);
                    }
                    let jmp_back = self.asm.jmp_rel32_placeholder();
                    self.asm.patch_rel32(jmp_back, loop_head);
                    let exit_pos = self.asm.pos();
                    self.asm.patch_rel32(jz_exit, exit_pos);
                    for bp in ctx.break_patches {
                        self.asm.patch_rel32(bp, exit_pos);
                    }
                }
                self.release_barrett_divisors(hoisted_barrett);
                Ok(())
            }
            Stmt::ForRange {
                var,
                start,
                end,
                step,
                body,
            } => {
                // SOUNDERNESS GATE (zero-build): the AVX2 vectorizer only recognizes
                // pure index-store accumulation bodies (e.g. `acc += a[i]*b[j]`). A body
                // containing an `If` (or any control flow) must fall through to the scalar
                // ForRange path, which is the correct general compile path. Without this
                // gate a mis-recognized body could miscompile (the `i % 3 == 0` parity bug).
                let body_has_if = body.iter().any(|s| matches!(s, Stmt::If { .. }));
                if !body_has_if {
                    // Pass 5: Try 4-wide AVX2+FMA auto-vectorization on inner contiguous loops
                    if self.try_compile_avx2_for_range(var, start, end, step.as_ref(), body)? {
                        return Ok(());
                    }
                }

                let var_loc = self.alloc_local(var, PolyType::I64);
                let st_ty = self.compile_expr(start)?;
                if st_ty.is_float() {
                    self.asm.cvttsd2si_rax_xmm0();
                }
                self.store_local_r64(var_loc, Reg64::Rax);

                // Pass 1: Constant positive step fast path (no runtime step sign-check or step stack slot!)
                let const_pos_step: Option<i32> = match step {
                    None => Some(1),
                    Some(Expr::IntLit { value: s }) if *s > 0 && i32::try_from(*s).is_ok() => {
                        Some(*s as i32)
                    }
                    _ => None,
                };
                if let Some(step_imm) = const_pos_step {
                    enum EndBound {
                        Imm(i32),
                        Reg(Reg64),
                        Slot(i32),
                    }
                    let mut body_mutated = HashSet::new();
                    collect_mutated_vars(body, &mut body_mutated);
                    let bound = if let Expr::IntLit { value: e } = end {
                        if let Ok(e32) = i32::try_from(*e) {
                            EndBound::Imm(e32)
                        } else {
                            let end_slot = self.alloc_temp_slot();
                            self.asm.mov_r64_imm64(Reg64::Rax, *e as u64);
                            self.asm.store_rbp_r64(end_slot, Reg64::Rax);
                            EndBound::Slot(end_slot)
                        }
                    } else if let Expr::Var { name: ename } = end {
                        if !body_mutated.contains(ename) {
                            if let Some(rend) = self.local_int_reg(end) {
                                EndBound::Reg(rend)
                            } else {
                                let end_ty = self.compile_expr(end)?;
                                if end_ty.is_float() {
                                    self.asm.cvttsd2si_rax_xmm0();
                                }
                                let end_slot = self.alloc_temp_slot();
                                self.asm.store_rbp_r64(end_slot, Reg64::Rax);
                                EndBound::Slot(end_slot)
                            }
                        } else {
                            let end_ty = self.compile_expr(end)?;
                            if end_ty.is_float() {
                                self.asm.cvttsd2si_rax_xmm0();
                            }
                            let end_slot = self.alloc_temp_slot();
                            self.asm.store_rbp_r64(end_slot, Reg64::Rax);
                            EndBound::Slot(end_slot)
                        }
                    } else {
                        let end_ty = self.compile_expr(end)?;
                        if end_ty.is_float() {
                            self.asm.cvttsd2si_rax_xmm0();
                        }
                        let end_slot = self.alloc_temp_slot();
                        self.asm.store_rbp_r64(end_slot, Reg64::Rax);
                        EndBound::Slot(end_slot)
                    };

                    let hoisted_barrett = self.hoist_barrett_divisors(body, Some(var), &body_mutated);

                    // Bottom-tested loop layout: 0-trip entry guard once + single `cmp; jl body_head` back-edge!
                    let emit_cmp_var_bound = |fc: &mut Self, b: &EndBound| match (var_loc, b) {
                        (LocalLoc::Reg(rv), EndBound::Imm(e32)) => {
                            fc.asm.cmp_r64_imm32(rv, *e32);
                        }
                        (LocalLoc::Reg(rv), EndBound::Reg(rend)) => {
                            fc.asm.cmp_r64_r64(rv, *rend);
                        }
                        (LocalLoc::Reg(rv), EndBound::Slot(eslot)) => {
                            fc.asm.load_rbp_r64(Reg64::Rcx, *eslot);
                            fc.asm.cmp_r64_r64(rv, Reg64::Rcx);
                        }
                        (_, EndBound::Imm(e32)) => {
                            fc.load_local_r64(Reg64::Rax, var_loc);
                            fc.asm.cmp_r64_imm32(Reg64::Rax, *e32);
                        }
                        (_, EndBound::Reg(rend)) => {
                            fc.load_local_r64(Reg64::Rax, var_loc);
                            fc.asm.cmp_r64_r64(Reg64::Rax, *rend);
                        }
                        (_, EndBound::Slot(eslot)) => {
                            fc.load_local_r64(Reg64::Rax, var_loc);
                            fc.asm.load_rbp_r64(Reg64::Rcx, *eslot);
                            fc.asm.cmp_r64_r64(Reg64::Rax, Reg64::Rcx);
                        }
                    };
                    emit_cmp_var_bound(self, &bound);
                    let jge_exit = self.asm.jcc_rel32_placeholder(0x8D);
                    if !self.has_stack_args && self.next_slot == 0 {
                        self.asm.align_to(16);
                    }
                    let body_head = self.asm.pos();

                    self.loops.push(LoopCtx {
                        break_patches: Vec::new(),
                        continue_patches: Vec::new(),
                    });
                    for s in body {
                        self.compile_stmt(s)?;
                    }
                    let ctx = self.loops.pop().unwrap();
                    let step_pos = self.asm.pos();
                    for cp in ctx.continue_patches {
                        self.asm.patch_rel32(cp, step_pos);
                    }
                    match var_loc {
                        LocalLoc::Reg(rv) => self.asm.add_r64_imm32(rv, step_imm),
                        _ => {
                            self.load_local_r64(Reg64::Rax, var_loc);
                            self.asm.add_r64_imm32(Reg64::Rax, step_imm);
                            self.store_local_r64(var_loc, Reg64::Rax);
                        }
                    }
                    emit_cmp_var_bound(self, &bound);
                    let jl_back = self.asm.jcc_rel32_placeholder(0x8C);
                    self.asm.patch_rel32(jl_back, body_head);

                    let exit_pos = self.asm.pos();
                    self.asm.patch_rel32(jge_exit, exit_pos);
                    for bp in ctx.break_patches {
                        self.asm.patch_rel32(bp, exit_pos);
                    }
                    self.release_barrett_divisors(hoisted_barrett);
                    if let EndBound::Slot(eslot) = bound {
                        self.free_temp_slot(eslot);
                    }
                    return Ok(());
                }

                let end_ty = self.compile_expr(end)?;
                if end_ty.is_float() {
                    self.asm.cvttsd2si_rax_xmm0();
                }
                let end_slot = self.alloc_temp_slot();
                self.asm.store_rbp_r64(end_slot, Reg64::Rax);

                let step_slot = self.alloc_temp_slot();
                if let Some(st_expr) = step {
                    let s_ty = self.compile_expr(st_expr)?;
                    if s_ty.is_float() {
                        self.asm.cvttsd2si_rax_xmm0();
                    }
                    self.asm.store_rbp_r64(step_slot, Reg64::Rax);
                } else {
                    self.asm.mov_r64_imm64(Reg64::Rax, 1);
                    self.asm.store_rbp_r64(step_slot, Reg64::Rax);
                }

                let loop_head = self.asm.pos();
                self.asm.load_rbp_r64(Reg64::Rdx, step_slot);
                self.load_local_r64(Reg64::Rax, var_loc);
                self.asm.load_rbp_r64(Reg64::Rcx, end_slot);
                self.asm.test_r64_r64(Reg64::Rdx, Reg64::Rdx);
                let jns_pos = self.asm.jcc_rel32_placeholder(0x89); // jns pos_step
                self.asm.cmp_r64_r64(Reg64::Rax, Reg64::Rcx);
                let jle_exit = self.asm.jcc_rel32_placeholder(0x8E);
                let jmp_body = self.asm.jmp_rel32_placeholder();
                let pos_step_pos = self.asm.pos();
                self.asm.patch_rel32(jns_pos, pos_step_pos);
                self.asm.cmp_r64_r64(Reg64::Rax, Reg64::Rcx);
                let jge_exit = self.asm.jcc_rel32_placeholder(0x8D);
                let body_pos = self.asm.pos();
                self.asm.patch_rel32(jmp_body, body_pos);

                self.loops.push(LoopCtx {
                    break_patches: Vec::new(),
                    continue_patches: Vec::new(),
                });
                for s in body {
                    self.compile_stmt(s)?;
                }
                let ctx = self.loops.pop().unwrap();
                let step_pos = self.asm.pos();
                for cp in ctx.continue_patches {
                    self.asm.patch_rel32(cp, step_pos);
                }
                self.load_local_r64(Reg64::Rax, var_loc);
                self.asm.load_rbp_r64(Reg64::Rcx, step_slot);
                self.asm.add_r64_r64(Reg64::Rax, Reg64::Rcx);
                self.store_local_r64(var_loc, Reg64::Rax);
                let jmp_back = self.asm.jmp_rel32_placeholder();
                self.asm.patch_rel32(jmp_back, loop_head);

                let exit_pos = self.asm.pos();
                self.asm.patch_rel32(jge_exit, exit_pos);
                self.asm.patch_rel32(jle_exit, exit_pos);
                for bp in ctx.break_patches {
                    self.asm.patch_rel32(bp, exit_pos);
                }
                self.free_temp_slot(step_slot);
                self.free_temp_slot(end_slot);
                Ok(())
            }
            Stmt::Break => {
                let p = self.asm.jmp_rel32_placeholder();
                let cur = self.loops.last_mut().ok_or_else(|| {
                    PolyglotError::CodegenError("'break' outside of loop".into())
                })?;
                cur.break_patches.push(p);
                Ok(())
            }
            Stmt::Continue => {
                let p = self.asm.jmp_rel32_placeholder();
                let cur = self.loops.last_mut().ok_or_else(|| {
                    PolyglotError::CodegenError("'continue' outside of loop".into())
                })?;
                cur.continue_patches.push(p);
                Ok(())
            }
            Stmt::Return { value } => {
                self.compile_return_value(value.as_ref())?;
                let p = self.asm.jmp_rel32_placeholder();
                self.return_patches.push(p);
                Ok(())
            }
            Stmt::ExprStmt { expr } => {
                let _ = self.compile_expr(expr)?;
                Ok(())
            }
            other => Err(PolyglotError::CodegenError(format!(
                "zero-legacy x86_64 backend does not yet support statement {other:?}"
            ))),
        }
    }

    fn coerce_and_store(&mut self, loc: LocalLoc, got_ty: PolyType, target_ty: PolyType) {
        if target_ty.is_float() {
            if !got_ty.is_float() {
                self.asm.cvtsi2sd_xmm0_rax();
            }
            self.store_local_xmm(loc, 0);
        } else {
            if got_ty.is_float() {
                self.asm.cvttsd2si_rax_xmm0();
            }
            self.store_local_r64(loc, Reg64::Rax);
        }
    }

    fn compile_cond_to_rax(&mut self, cond: &Expr) -> Result<()> {
        let ty = self.compile_expr(cond)?;
        if ty.is_float() {
            // IEEE-754 truthiness: xmm0 != 0.0 || isnan(xmm0) => ZF=0 || PF=1
            self.asm.xorpd_xmm(1, 1);
            self.asm.ucomisd_xmm(0, 1);
            self.asm.emit(&[0x0F, 0x95, 0xC0]); // setne al
            self.asm.emit(&[0x0F, 0x9A, 0xC2]); // setp dl
            self.asm.emit(&[0x08, 0xD0]); // or al, dl
            self.asm.emit(&[0x48, 0x0F, 0xB6, 0xC0]); // movzx rax, al
        }
        Ok(())
    }

    /// Pass 1: Match `k * reg + c` (or `c + k * reg`, `k * reg - c`) for 1-instruction `lea`!
    fn try_compile_lea_affine(&mut self, op: BinOp, lhs: &Expr, rhs: &Expr) -> bool {
        if !matches!(op, BinOp::Add | BinOp::Sub) {
            return false;
        }
        let (mul_side, disp_i64) = match (op, lhs, rhs) {
            (BinOp::Add, m, Expr::IntLit { value: c }) => (m, *c),
            (BinOp::Add, Expr::IntLit { value: c }, m) => (m, *c),
            (BinOp::Sub, m, Expr::IntLit { value: c }) => (m, c.wrapping_neg()),
            _ => return false,
        };
        let Ok(disp) = i32::try_from(disp_i64) else {
            return false;
        };
        // Match `k * reg` or `reg * k` for k in {2, 3, 5, 9}
        if let Expr::BinOp {
            op: BinOp::Mul,
            lhs: ml,
            rhs: mr,
        } = mul_side
        {
            let pair = match (ml.as_ref(), mr.as_ref()) {
                (Expr::IntLit { value: k }, r) => self.local_int_reg(r).map(|reg| (*k, reg)),
                (r, Expr::IntLit { value: k }) => self.local_int_reg(r).map(|reg| (*k, reg)),
                _ => None,
            };
            if let Some((k, reg)) = pair {
                let scale_bits = match k {
                    2 => Some(0u8),
                    3 => Some(1u8),
                    5 => Some(2u8),
                    9 => Some(3u8),
                    _ => None,
                };
                if let Some(sb) = scale_bits {
                    self.asm.lea_r64_sib_disp(Reg64::Rax, reg, reg, sb, disp);
                    return true;
                }
            }
        }
        // Match `reg + reg2 + disp` or `reg + disp` -> 1-instruction `lea`!
        if let Some(reg) = self.local_int_reg(mul_side) {
            // `lea rax, [reg + disp]` using `mov + add`? No, `lea` directly avoids modifying `reg`!
            let r = reg as u8;
            let rex = 0x48 | ((r >> 3) & 1);
            if let Ok(d8) = i8::try_from(disp) {
                if (r & 7) == 4 {
                    // R12 needs SIB byte [r12 + disp8]
                    self.asm.emit(&[rex, 0x8D, 0x44, 0x24, d8 as u8]);
                } else {
                    self.asm.emit(&[rex, 0x8D, 0x40 | (r & 7), d8 as u8]);
                }
            } else if (r & 7) == 4 {
                self.asm.emit(&[rex, 0x8D, 0x84, 0x24]);
                self.asm.emit_i32(disp);
            } else {
                self.asm.emit(&[rex, 0x8D, 0x80 | (r & 7)]);
                self.asm.emit_i32(disp);
            }
            return true;
        }
        false
    }

    /// Pass 4: Branchless `CMOVcc` lowering for pure non-trapping integer `Expr::Select`.
    fn try_compile_cmov_select(
        &mut self,
        cond: &Expr,
        then_expr: &Expr,
        else_expr: &Expr,
    ) -> Result<Option<PolyType>> {
        if !is_pure_nontrapping_expr(cond)
            || !is_pure_nontrapping_expr(then_expr)
            || !is_pure_nontrapping_expr(else_expr)
            || self.expr_may_be_float(then_expr)
            || self.expr_may_be_float(else_expr)
            || expr_contains_select(then_expr)
            || expr_contains_select(else_expr)
            || expr_contains_select(cond)
        {
            return Ok(None);
        }

        // Special exact fast path: `(x % 2 == 0) ? x / 2 : else_expr`
        // Whenever `(x & 1) == 0`, C truncating `x / 2` == `x >> 1` for ALL signed i64 (including i64::MIN!).
        let even_div2_reg: Option<Reg64> = if let Some((cx, 1, true)) =
            self.match_bitmask_zero_cond(cond)
        {
            if let Expr::Var { name: cname } = cx {
                if let Expr::BinOp {
                    op: BinOp::Div | BinOp::FloorDiv,
                    lhs,
                    rhs: rhs_lit,
                } = then_expr
                {
                    if matches!(lhs.as_ref(), Expr::Var { name: ln } if ln == cname)
                        && matches!(rhs_lit.as_ref(), Expr::IntLit { value: 2 })
                    {
                        self.local_int_reg(cx)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        // 1. Compute `then_expr` into RSI (clobbers only RAX/RCX/RDX)
        let t1 = if let Some(rx) = even_div2_reg {
            self.asm.mov_r64_r64(Reg64::Rsi, rx);
            self.asm.shift_r64_imm8(7, Reg64::Rsi, 1); // sar rsi, 1
            PolyType::I64
        } else {
            let t = self.compile_expr(then_expr)?;
            if t.is_float() {
                return Err(PolyglotError::CodegenError(
                    "internal float/int mismatch in CMOVcc then_expr".into(),
                ));
            }
            self.asm.mov_r64_r64(Reg64::Rsi, Reg64::Rax);
            t
        };

        // 2. Compute `else_expr` into RAX (pure non-trapping -> never touches RSI or RDI)
        let t2 = self.compile_expr(else_expr)?;
        if t2.is_float() {
            return Err(PolyglotError::CodegenError(
                "internal float/int mismatch in CMOVcc else_expr".into(),
            ));
        }

        // 3. Emit flags for `cond` (save RAX -> RDI first ONLY if cond may touch RAX!)
        // Check first if `cond` can emit flags without touching RAX (direct reg/imm/bitmask).
        let cond_needs_rax = match cond {
            _ if self
                .match_bitmask_zero_cond(cond)
                .map_or(false, |(x, _, _)| self.local_int_reg(x).is_some()) =>
            {
                false
            }
            Expr::BinOp { op, lhs, rhs }
                if CmpFlagCc::from_binop(*op).is_some()
                    && !self.expr_may_be_float(lhs)
                    && !self.expr_may_be_float(rhs) =>
            {
                let direct_ri = self.local_int_reg(lhs).is_some()
                    && matches!(rhs.as_ref(), Expr::IntLit { value } if i32::try_from(*value).is_ok());
                let direct_ir = self.local_int_reg(rhs).is_some()
                    && matches!(lhs.as_ref(), Expr::IntLit { value } if i32::try_from(*value).is_ok());
                let direct_rr =
                    self.local_int_reg(lhs).is_some() && self.local_int_reg(rhs).is_some();
                !(direct_ri || direct_ir || direct_rr)
            }
            _ => self.local_int_reg(cond).is_none(),
        };

        if cond_needs_rax {
            self.asm.mov_r64_r64(Reg64::Rdi, Reg64::Rax);
        }
        let cc = if let Some((c, clob_rax)) = self.try_emit_cond_flags(cond)? {
            debug_assert!(!clob_rax || cond_needs_rax);
            c
        } else {
            self.compile_cond_to_rax(cond)?;
            self.asm.test_r64_r64(Reg64::Rax, Reg64::Rax);
            CmpFlagCc::Ne
        };
        if cond_needs_rax {
            // `mov` preserves EFLAGS!
            self.asm.mov_r64_r64(Reg64::Rax, Reg64::Rdi);
        }
        // 4. Branchless select: if cond is true, RAX = RSI (then_val), else keep RAX (else_val)!
        self.asm
            .cmovcc_r64_r64(cc.cmov_if_true(), Reg64::Rax, Reg64::Rsi);
        Ok(Some(t1))
    }

    /// Evaluates `expr`, placing int/ptr/bool result in `RAX` or float result in `XMM0`.
    fn compile_expr(&mut self, expr: &Expr) -> Result<PolyType> {
        match expr {
            Expr::IntLit { value } => {
                self.asm.mov_r64_imm64(Reg64::Rax, *value as u64);
                Ok(PolyType::I64)
            }
            Expr::FloatLit { value } => {
                self.load_f64_const_to_xmm(0, *value);
                Ok(PolyType::F64)
            }
            Expr::BoolLit { value } => {
                self.asm
                    .mov_r64_imm64(Reg64::Rax, if *value { 1 } else { 0 });
                Ok(PolyType::Bool)
            }
            Expr::Var { name } => {
                let (loc, ty) = *self.locals.get(name).ok_or_else(|| {
                    PolyglotError::CodegenError(format!("unknown variable '{name}'"))
                })?;
                if ty.is_float() {
                    self.load_local_xmm(0, loc);
                    Ok(PolyType::F64)
                } else {
                    self.load_local_r64(Reg64::Rax, loc);
                    Ok(ty)
                }
            }
            Expr::UnaryOp { op, expr: inner } => {
                let ty = self.compile_expr(inner)?;
                match op {
                    UnaryOp::Neg => {
                        if ty.is_float() {
                            self.asm.movq_rax_xmm0();
                            self.asm.mov_r64_imm64(Reg64::Rcx, 0x8000_0000_0000_0000);
                            self.asm.xor_r64_r64(Reg64::Rax, Reg64::Rcx);
                            self.asm.movq_xmm0_rax();
                            Ok(PolyType::F64)
                        } else {
                            self.asm.emit(&[0x48, 0xF7, 0xD8]); // neg rax
                            Ok(PolyType::I64)
                        }
                    }
                    UnaryOp::Not => {
                        if ty.is_float() {
                            self.asm.xorpd_xmm(1, 1);
                            self.asm.ucomisd_xmm(0, 1);
                            self.asm.emit(&[0x0F, 0x94, 0xC0]); // sete al
                            self.asm.emit(&[0x0F, 0x9B, 0xC2]); // setnp dl
                            self.asm.emit(&[0x20, 0xD0]); // and al, dl
                            self.asm.emit(&[0x48, 0x0F, 0xB6, 0xC0]); // movzx rax, al
                        } else {
                            self.asm.test_r64_r64(Reg64::Rax, Reg64::Rax);
                            self.asm.emit(&[0x0F, 0x94, 0xC0, 0x48, 0x0F, 0xB6, 0xC0]);
                        }
                        Ok(PolyType::Bool)
                    }
                    UnaryOp::BitNot => {
                        self.asm.emit(&[0x48, 0xF7, 0xD0]); // not rax
                        Ok(PolyType::I64)
                    }
                }
            }
            Expr::BinOp { op, lhs, rhs } => {
                // Short-circuit logical And / Or
                if matches!(op, BinOp::And | BinOp::Or) {
                    self.compile_cond_to_rax(lhs)?;
                    self.asm.test_r64_r64(Reg64::Rax, Reg64::Rax);
                    let short_cc = if *op == BinOp::And { 0x84 } else { 0x85 };
                    let j_short = self.asm.jcc_rel32_placeholder(short_cc);
                    self.compile_cond_to_rax(rhs)?;
                    self.asm.test_r64_r64(Reg64::Rax, Reg64::Rax);
                    self.asm.emit(&[0x0F, 0x95, 0xC0, 0x48, 0x0F, 0xB6, 0xC0]);
                    let j_done = self.asm.jmp_rel32_placeholder();
                    let short_pos = self.asm.pos();
                    self.asm.patch_rel32(j_short, short_pos);
                    self.asm
                        .mov_r64_imm64(Reg64::Rax, if *op == BinOp::And { 0 } else { 1 });
                    let done_pos = self.asm.pos();
                    self.asm.patch_rel32(j_done, done_pos);
                    return Ok(PolyType::Bool);
                }

                // Pass 1: 1-instruction `lea` for `k*reg + c` (e.g. `3*x + 1`) and `reg +/- c`
                if !self.expr_may_be_float(lhs)
                    && !self.expr_may_be_float(rhs)
                    && self.try_compile_lea_affine(*op, lhs, rhs)
                {
                    return Ok(PolyType::I64);
                }

                // Zero-spill fast path for integer BinOp with i32 immediate RHS (or commutative LHS like `3 * x`)
                let imm_fast = match (lhs.as_ref(), rhs.as_ref()) {
                    (_, Expr::IntLit { value: imm })
                        if !self.expr_may_be_float(lhs) && i32::try_from(*imm).is_ok() =>
                    {
                        Some((lhs.as_ref(), *imm as i32))
                    }
                    (Expr::IntLit { value: imm }, _)
                        if matches!(
                            op,
                            BinOp::Add | BinOp::Mul | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor
                        ) && !self.expr_may_be_float(rhs)
                            && i32::try_from(*imm).is_ok() =>
                    {
                        Some((rhs.as_ref(), *imm as i32))
                    }
                    _ => None,
                };
                if let Some((var_side, imm)) = imm_fast {
                    let can_fast = match op {
                        BinOp::Add
                        | BinOp::Sub
                        | BinOp::Mul
                        | BinOp::BitAnd
                        | BinOp::BitOr
                        | BinOp::BitXor
                        | BinOp::Eq
                        | BinOp::Ne
                        | BinOp::Lt
                        | BinOp::Le
                        | BinOp::Gt
                        | BinOp::Ge => true,
                        BinOp::Shl | BinOp::Shr | BinOp::UShr => (0..64).contains(&imm),
                        BinOp::Div | BinOp::Mod | BinOp::FloorDiv | BinOp::PyMod => {
                            imm == 1 || signed_magic_i64(imm as i64).is_some()
                        }
                        _ => false,
                    };
                    if can_fast {
                        let vt = self.compile_expr(var_side)?;
                        if vt.is_float() {
                            return Err(PolyglotError::CodegenError(
                                "internal type mismatch: float expression entered integer immediate fastpath"
                                    .into(),
                            ));
                        }
                        match op {
                            BinOp::Add => {
                                self.asm.add_r64_imm32(Reg64::Rax, imm);
                                return Ok(PolyType::I64);
                            }
                            BinOp::Sub => {
                                self.asm.sub_r64_imm32(Reg64::Rax, imm);
                                return Ok(PolyType::I64);
                            }
                            BinOp::Mul => {
                                if imm == 3 {
                                    self.asm.lea_r64_sib_disp(Reg64::Rax, Reg64::Rax, Reg64::Rax, 1, 0);
                                } else if imm == 5 {
                                    self.asm.lea_r64_sib_disp(Reg64::Rax, Reg64::Rax, Reg64::Rax, 2, 0);
                                } else if imm == 9 {
                                    self.asm.lea_r64_sib_disp(Reg64::Rax, Reg64::Rax, Reg64::Rax, 3, 0);
                                } else {
                                    self.asm.imul_r64_r64_imm32(Reg64::Rax, Reg64::Rax, imm);
                                }
                                return Ok(PolyType::I64);
                            }
                            BinOp::BitAnd => {
                                self.asm.alu_r64_imm32(4, Reg64::Rax, imm);
                                return Ok(PolyType::I64);
                            }
                            BinOp::BitOr => {
                                self.asm.alu_r64_imm32(1, Reg64::Rax, imm);
                                return Ok(PolyType::I64);
                            }
                            BinOp::BitXor => {
                                self.asm.alu_r64_imm32(6, Reg64::Rax, imm);
                                return Ok(PolyType::I64);
                            }
                            BinOp::Shl => {
                                self.asm.shift_r64_imm8(4, Reg64::Rax, imm as u8);
                                return Ok(PolyType::I64);
                            }
                            BinOp::Shr => {
                                self.asm.shift_r64_imm8(7, Reg64::Rax, imm as u8);
                                return Ok(PolyType::I64);
                            }
                            BinOp::UShr => {
                                self.asm.shift_r64_imm8(5, Reg64::Rax, imm as u8);
                                return Ok(PolyType::I64);
                            }
                            BinOp::FloorDiv => {
                                if imm == 1 {
                                    return Ok(PolyType::I64);
                                }
                                if imm > 1 && (imm as u32).is_power_of_two() && (imm as u32) <= (1u32 << 30) {
                                    let s = (imm as u32).trailing_zeros() as u8;
                                    self.asm.shift_r64_imm8(7, Reg64::Rax, s);
                                } else {
                                    let m = signed_magic_i64(imm as i64).unwrap();
                                    emit_signed_magic_div_mod(&mut self.asm, BinOp::FloorDiv, m);
                                }
                                return Ok(PolyType::I64);
                            }
                            BinOp::PyMod => {
                                if imm == 1 {
                                    self.asm.mov_r64_imm64(Reg64::Rax, 0);
                                    return Ok(PolyType::I64);
                                }
                                if imm > 1 && (imm as u32).is_power_of_two() && (imm as u32) <= (1u32 << 30) {
                                    let mask = imm - 1;
                                    self.asm.alu_r64_imm32(4, Reg64::Rax, mask);
                                } else {
                                    let m = signed_magic_i64(imm as i64).unwrap();
                                    emit_signed_magic_div_mod(&mut self.asm, BinOp::PyMod, m);
                                }
                                return Ok(PolyType::I64);
                            }
                            BinOp::Div => {
                                if imm == 1 {
                                    return Ok(PolyType::I64);
                                }
                                if imm > 1 && (imm as u32).is_power_of_two() && (imm as u32) <= (1u32 << 30) {
                                    let s = (imm as u32).trailing_zeros() as u8;
                                    self.asm.mov_r64_r64(Reg64::Rdx, Reg64::Rax);
                                    if s == 1 {
                                        self.asm.shift_r64_imm8(5, Reg64::Rdx, 63);
                                        self.asm.add_r64_r64(Reg64::Rax, Reg64::Rdx);
                                        self.asm.shift_r64_imm8(7, Reg64::Rax, 1);
                                    } else {
                                        self.asm.shift_r64_imm8(7, Reg64::Rdx, 63);
                                        self.asm.alu_r64_imm32(4, Reg64::Rdx, imm - 1);
                                        self.asm.add_r64_r64(Reg64::Rax, Reg64::Rdx);
                                        self.asm.shift_r64_imm8(7, Reg64::Rax, s);
                                    }
                                } else {
                                    let m = signed_magic_i64(imm as i64).unwrap();
                                    emit_signed_magic_div_mod(&mut self.asm, BinOp::Div, m);
                                }
                                return Ok(PolyType::I64);
                            }
                            BinOp::Mod => {
                                if imm == 1 {
                                    self.asm.mov_r64_imm64(Reg64::Rax, 0);
                                    return Ok(PolyType::I64);
                                }
                                if imm > 1 && (imm as u32).is_power_of_two() && (imm as u32) <= (1u32 << 30) {
                                    let s = (imm as u32).trailing_zeros() as u8;
                                    let mask = imm - 1;
                                    self.asm.mov_r64_r64(Reg64::Rdx, Reg64::Rax);
                                    if s == 1 {
                                        self.asm.shift_r64_imm8(5, Reg64::Rdx, 63);
                                    } else {
                                        self.asm.shift_r64_imm8(7, Reg64::Rdx, 63);
                                        self.asm.alu_r64_imm32(4, Reg64::Rdx, mask);
                                    }
                                    self.asm.add_r64_r64(Reg64::Rax, Reg64::Rdx);
                                    self.asm.alu_r64_imm32(4, Reg64::Rax, mask);
                                    self.asm.sub_r64_r64(Reg64::Rax, Reg64::Rdx);
                                } else {
                                    let m = signed_magic_i64(imm as i64).unwrap();
                                    emit_signed_magic_div_mod(&mut self.asm, BinOp::Mod, m);
                                }
                                return Ok(PolyType::I64);
                            }
                            BinOp::Eq
                            | BinOp::Ne
                            | BinOp::Lt
                            | BinOp::Le
                            | BinOp::Gt
                            | BinOp::Ge => {
                                self.asm.cmp_r64_imm32(Reg64::Rax, imm);
                                let cc = match op {
                                    BinOp::Eq => 0x94,
                                    BinOp::Ne => 0x95,
                                    BinOp::Lt => 0x9C,
                                    BinOp::Le => 0x9E,
                                    BinOp::Gt => 0x9F,
                                    BinOp::Ge => 0x9D,
                                    _ => unreachable!(),
                                };
                                self.asm.emit(&[0x0F, cc, 0xC0, 0x48, 0x0F, 0xB6, 0xC0]);
                                return Ok(PolyType::Bool);
                            }
                            _ => {
                                return Err(PolyglotError::CodegenError(format!(
                                    "internal error: unhandled op {op:?} in immediate fastpath"
                                )));
                            }
                        }
                    }
                }

                // Pass 1: Zero-spill fast path for integer `lhs OP reg_rhs`!
                if let Some(rr) = self.local_int_reg(rhs) {
                    if !self.expr_may_be_float(lhs) {
                        let lt = self.compile_expr(lhs)?;
                        if lt.is_float() {
                            return Err(PolyglotError::CodegenError(
                                "internal float/int mismatch in reg-rhs fastpath".into(),
                            ));
                        }
                        match op {
                            BinOp::Add => {
                                self.asm.add_r64_r64(Reg64::Rax, rr);
                                return Ok(PolyType::I64);
                            }
                            BinOp::Sub => {
                                self.asm.sub_r64_r64(Reg64::Rax, rr);
                                return Ok(PolyType::I64);
                            }
                            BinOp::Mul => {
                                self.asm.imul_r64_r64(Reg64::Rax, rr);
                                return Ok(PolyType::I64);
                            }
                            BinOp::BitAnd => {
                                self.asm.and_r64_r64(Reg64::Rax, rr);
                                return Ok(PolyType::I64);
                            }
                            BinOp::BitOr => {
                                self.asm.or_r64_r64(Reg64::Rax, rr);
                                return Ok(PolyType::I64);
                            }
                            BinOp::BitXor => {
                                self.asm.xor_r64_r64(Reg64::Rax, rr);
                                return Ok(PolyType::I64);
                            }
                            BinOp::Eq
                            | BinOp::Ne
                            | BinOp::Lt
                            | BinOp::Le
                            | BinOp::Gt
                            | BinOp::Ge => {
                                self.asm.cmp_r64_r64(Reg64::Rax, rr);
                                let cc = match op {
                                    BinOp::Eq => 0x94,
                                    BinOp::Ne => 0x95,
                                    BinOp::Lt => 0x9C,
                                    BinOp::Le => 0x9E,
                                    BinOp::Gt => 0x9F,
                                    BinOp::Ge => 0x9D,
                                    _ => unreachable!(),
                                };
                                self.asm.emit(&[0x0F, cc, 0xC0, 0x48, 0x0F, 0xB6, 0xC0]);
                                return Ok(PolyType::Bool);
                            }
                            _ => {
                                // Pass 2: Use preheader-hoisted Barrett reciprocal if `rhs` is a loop-invariant divisor!
                                if matches!(op, BinOp::Div | BinOp::Mod | BinOp::FloorDiv | BinOp::PyMod) {
                                    if let Expr::Var { name: dname } = rhs.as_ref() {
                                        if let Some(&(div_reg, magic_slot)) = self.barrett_divisors.get(dname) {
                                            emit_barrett_fast_div_mod(&mut self.asm, *op, div_reg, magic_slot);
                                            return Ok(PolyType::I64);
                                        }
                                    }
                                }
                                // Div/Mod/Shift with register RHS: move rr -> rcx, no stack spill!
                                self.asm.mov_r64_r64(Reg64::Rcx, rr);
                                return self.emit_int_binop_rax_rcx(*op);
                            }
                        }
                    }
                }

                // Pass 1b: Symmetric zero-spill fast path for commutative integer `reg_lhs OP complex_rhs`!
                // Avoids spilling `lhs` to the stack on `y ^ (y >> 3)`, `s + (x % 97)`, etc.
                if matches!(
                    op,
                    BinOp::Add | BinOp::Mul | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor
                ) {
                    if let Some(lr) = self.local_int_reg(lhs) {
                        if !self.expr_may_be_float(rhs) && is_pure_nontrapping_expr(rhs) {
                            let rt = self.compile_expr(rhs)?;
                            if rt.is_float() {
                                return Err(PolyglotError::CodegenError(
                                    "internal float/int mismatch in reg-lhs fastpath".into(),
                                ));
                            }
                            match op {
                                BinOp::Add => self.asm.add_r64_r64(Reg64::Rax, lr),
                                BinOp::Mul => self.asm.imul_r64_r64(Reg64::Rax, lr),
                                BinOp::BitAnd => self.asm.and_r64_r64(Reg64::Rax, lr),
                                BinOp::BitOr => self.asm.or_r64_r64(Reg64::Rax, lr),
                                BinOp::BitXor => self.asm.xor_r64_r64(Reg64::Rax, lr),
                                _ => unreachable!(),
                            }
                            return Ok(PolyType::I64);
                        }
                    }
                }

                // Pass 3: Zero-spill fast paths for float `2.0 * x`, `lhs OP xmm_rhs`, `lhs OP FloatLit`,
                // and commutative `FloatLit OP rhs` / `xmm_lhs OP rhs`!
                if *op == BinOp::Mul {
                    let mul2_other = match (lhs.as_ref(), rhs.as_ref()) {
                        (Expr::FloatLit { value }, other) if value.to_bits() == 2.0_f64.to_bits() => {
                            Some(other)
                        }
                        (other, Expr::FloatLit { value }) if value.to_bits() == 2.0_f64.to_bits() => {
                            Some(other)
                        }
                        _ => None,
                    };
                    if let Some(other) = mul2_other {
                        let ot = self.compile_expr(other)?;
                        if !ot.is_float() {
                            self.asm.cvtsi2sd_xmm0_rax();
                        }
                        self.asm.addsd_xmm(0, 0);
                        return Ok(PolyType::F64);
                    }
                }
                if let Some(xr) = self.local_float_xmm(rhs) {
                    let lt = self.compile_expr(lhs)?;
                    if !lt.is_float() {
                        self.asm.cvtsi2sd_xmm0_rax();
                    }
                    return self.emit_float_binop_xmm0_xmm(*op, xr);
                }
                if let Expr::FloatLit { value: fv } = rhs.as_ref() {
                    let lt = self.compile_expr(lhs)?;
                    if !lt.is_float() {
                        self.asm.cvtsi2sd_xmm0_rax();
                    }
                    let xr = if let Some(hx) = self.hoisted_f64_xmm(*fv) {
                        hx
                    } else {
                        self.load_f64_const_to_xmm(1, *fv);
                        1
                    };
                    return self.emit_float_binop_xmm0_xmm(*op, xr);
                }
                if matches!(op, BinOp::Add | BinOp::Mul) {
                    if let Expr::FloatLit { value: fv } = lhs.as_ref() {
                        let rt = self.compile_expr(rhs)?;
                        if !rt.is_float() {
                            self.asm.cvtsi2sd_xmm0_rax();
                        }
                        let xr = if let Some(hx) = self.hoisted_f64_xmm(*fv) {
                            hx
                        } else {
                            self.load_f64_const_to_xmm(1, *fv);
                            1
                        };
                        return self.emit_float_binop_xmm0_xmm(*op, xr);
                    }
                    if let Some(xl) = self.local_float_xmm(lhs) {
                        if !expr_contains_call(rhs) {
                            let rt = self.compile_expr(rhs)?;
                            if !rt.is_float() {
                                self.asm.cvtsi2sd_xmm0_rax();
                            }
                            return self.emit_float_binop_xmm0_xmm(*op, xl);
                        }
                    }
                }
                // Zero-spill integer fast path: `lhs OP (var_reg * imm32)` (e.g. `a*3 + b*5 + c*7`)
                if matches!(
                    op,
                    BinOp::Add | BinOp::Sub | BinOp::BitXor | BinOp::BitOr | BinOp::BitAnd
                ) && !self.expr_may_be_float(lhs)
                {
                    if let Expr::BinOp {
                        op: BinOp::Mul,
                        lhs: ml,
                        rhs: mr,
                    } = rhs.as_ref()
                    {
                        let reg_mul: Option<(Reg64, i32)> =
                            if let (Some(vr), Expr::IntLit { value: k }) =
                                (self.local_int_reg(ml), mr.as_ref())
                            {
                                i32::try_from(*k).ok().map(|k32| (vr, k32))
                            } else if let (Expr::IntLit { value: k }, Some(vr)) =
                                (ml.as_ref(), self.local_int_reg(mr))
                            {
                                i32::try_from(*k).ok().map(|k32| (vr, k32))
                            } else {
                                None
                            };
                        if let Some((vr, k32)) = reg_mul {
                            let lt = self.compile_expr(lhs)?;
                            if lt.is_float() {
                                return Err(PolyglotError::CodegenError(
                                    "internal float/int mismatch in mul-rhs fastpath".into(),
                                ));
                            }
                            match k32 {
                                0 => self.asm.mov_r64_imm64(Reg64::Rcx, 0),
                                1 => self.asm.mov_r64_r64(Reg64::Rcx, vr),
                                3 => self.asm.lea_r64_sib_disp(Reg64::Rcx, vr, vr, 1, 0),
                                5 => self.asm.lea_r64_sib_disp(Reg64::Rcx, vr, vr, 2, 0),
                                7 => {
                                    self.asm.mov_r64_r64(Reg64::Rcx, vr);
                                    self.asm.shift_r64_imm8(4, Reg64::Rcx, 3);
                                    self.asm.sub_r64_r64(Reg64::Rcx, vr);
                                }
                                9 => self.asm.lea_r64_sib_disp(Reg64::Rcx, vr, vr, 3, 0),
                                15 => {
                                    self.asm.mov_r64_r64(Reg64::Rcx, vr);
                                    self.asm.shift_r64_imm8(4, Reg64::Rcx, 4);
                                    self.asm.sub_r64_r64(Reg64::Rcx, vr);
                                }
                                17 => {
                                    self.asm.mov_r64_r64(Reg64::Rcx, vr);
                                    self.asm.shift_r64_imm8(4, Reg64::Rcx, 4);
                                    self.asm.add_r64_r64(Reg64::Rcx, vr);
                                }
                                k if k > 0 && (k & (k - 1)) == 0 => {
                                    self.asm.mov_r64_r64(Reg64::Rcx, vr);
                                    self.asm.shift_r64_imm8(4, Reg64::Rcx, k.trailing_zeros() as u8);
                                }
                                k => self.asm.imul_r64_r64_imm32(Reg64::Rcx, vr, k),
                            }
                            return self.emit_int_binop_rax_rcx(*op);
                        }
                    }
                }
                if let Expr::Index { base, index } = rhs.as_ref() {
                    if let (Some(rb), Some(ri)) =
                        (self.local_int_reg(base), self.local_int_reg(index))
                    {
                        let base_ty = self.infer_expr_type(base);
                        if matches!(base_ty, PolyType::PtrF64 | PolyType::PtrF32) {
                            let lt = self.compile_expr(lhs)?;
                            if !lt.is_float() {
                                self.asm.cvtsi2sd_xmm0_rax();
                            }
                            if base_ty == PolyType::PtrF64 {
                                self.asm.load_indexed_f64(1, rb, ri);
                            } else {
                                self.asm.load_indexed_f32(1, rb, ri);
                                self.asm.sse2_xmm_xmm(0xF3, 0x5A, 1, 1); // cvtss2sd xmm1, xmm1
                            }
                            return self.emit_float_binop_xmm0_xmm(*op, 1);
                        }
                        if matches!(base_ty, PolyType::PtrI64 | PolyType::PtrI32 | PolyType::PtrU8)
                            && !self.expr_may_be_float(lhs)
                        {
                            let lt = self.compile_expr(lhs)?;
                            if lt.is_float() {
                                return Err(PolyglotError::CodegenError(
                                    "internal float/int mismatch in indexed rhs fastpath".into(),
                                ));
                            }
                            match base_ty {
                                PolyType::PtrI64 => self.asm.load_indexed_i64(Reg64::Rcx, rb, ri),
                                PolyType::PtrI32 => self.asm.load_indexed_i32(Reg64::Rcx, rb, ri),
                                PolyType::PtrU8 => self.asm.load_indexed_u8(Reg64::Rcx, rb, ri),
                                _ => unreachable!(),
                            }
                            return self.emit_int_binop_rax_rcx(*op);
                        }
                    }
                }

                // Leaf zero-spill scratch-reg path for compound integer BinOp when R11 is free!
                let r11_free = self.is_leaf
                    && !self.scratch_save_used
                    && !self.locals.values().any(|(loc, _)| matches!(*loc, LocalLoc::Reg(Reg64::R11)))
                    && !self.reg_plan.values().any(|loc| matches!(*loc, LocalLoc::Reg(Reg64::R11)));
                if r11_free && !self.expr_may_be_float(lhs) && !self.expr_may_be_float(rhs) {
                    let lt = self.compile_expr(lhs)?;
                    if !lt.is_float() {
                        self.scratch_save_used = true;
                        self.asm.mov_r64_r64(Reg64::R11, Reg64::Rax);
                        let rt_res = self.compile_expr(rhs);
                        self.scratch_save_used = false;
                        let rt = rt_res?;
                        if !rt.is_float() {
                            self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rax);
                            self.asm.mov_r64_r64(Reg64::Rax, Reg64::R11);
                            return self.emit_int_binop_rax_rcx(*op);
                        }
                        // Fallback if rhs surprisingly turned out float
                        self.asm.movapd_xmm(1, 0);
                        self.asm.mov_r64_r64(Reg64::Rax, Reg64::R11);
                        self.asm.cvtsi2sd_xmm0_rax();
                        return self.emit_float_binop_xmm0_xmm(*op, 1);
                    }
                }

                // General compound BinOp using reusable temp stack slot
                let lt = self.compile_expr(lhs)?;
                let lhs_slot = self.alloc_temp_slot();
                if lt.is_float() {
                    self.asm.store_rbp_xmm(lhs_slot, 0);
                } else {
                    self.asm.store_rbp_r64(lhs_slot, Reg64::Rax);
                }
                let rt = self.compile_expr(rhs)?;

                if lt.is_float() || rt.is_float() {
                    if !rt.is_float() {
                        self.asm.cvtsi2sd_xmm0_rax();
                    }
                    self.asm.movapd_xmm(1, 0);
                    if lt.is_float() {
                        self.asm.load_rbp_xmm(0, lhs_slot);
                    } else {
                        self.asm.load_rbp_r64(Reg64::Rax, lhs_slot);
                        self.asm.cvtsi2sd_xmm0_rax();
                    }
                    self.free_temp_slot(lhs_slot);
                    self.emit_float_binop_xmm0_xmm(*op, 1)
                } else {
                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rax);
                    self.asm.load_rbp_r64(Reg64::Rax, lhs_slot);
                    self.free_temp_slot(lhs_slot);
                    self.emit_int_binop_rax_rcx(*op)
                }
            }
            Expr::Index { base, index } => {
                // Pass 3: Zero-spill direct indexed load `[rb + ri*scale]` when base & index are in GP regs!
                if let (Some(rb), Some(ri)) = (self.local_int_reg(base), self.local_int_reg(index))
                {
                    let base_ty = self.infer_expr_type(base);
                    return self.emit_indexed_load(base_ty, rb, ri);
                }
                // Zero-spill when base is in GP reg and index is any expression
                if let Some(rb) = self.local_int_reg(base) {
                    let base_ty = self.infer_expr_type(base);
                    let idx_ty = self.compile_expr(index)?;
                    if idx_ty.is_float() {
                        self.asm.cvttsd2si_rax_xmm0();
                    }
                    return self.emit_indexed_load(base_ty, rb, Reg64::Rax);
                }

                let base_ty = self.compile_expr(base)?;
                let base_slot = self.alloc_temp_slot();
                self.asm.store_rbp_r64(base_slot, Reg64::Rax);
                let idx_ty = self.compile_expr(index)?;
                if idx_ty.is_float() {
                    self.asm.cvttsd2si_rax_xmm0();
                }
                self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rax);
                self.asm.load_rbp_r64(Reg64::Rdx, base_slot);
                self.free_temp_slot(base_slot);
                self.emit_indexed_load(base_ty, Reg64::Rdx, Reg64::Rcx)
            }
            Expr::Cast {
                expr: inner,
                target,
            } => {
                let src = self.compile_expr(inner)?;
                if target.is_float() && !src.is_float() {
                    self.asm.cvtsi2sd_xmm0_rax();
                    Ok(PolyType::F64)
                } else if !target.is_float() && src.is_float() {
                    self.asm.cvttsd2si_rax_xmm0();
                    Ok(*target)
                } else {
                    Ok(*target)
                }
            }
            Expr::Select {
                cond,
                then_expr,
                else_expr,
            } => {
                // Pass 4: Try zero-branch CMOVcc lowering first!
                if let Some(ty) = self.try_compile_cmov_select(cond, then_expr, else_expr)? {
                    return Ok(ty);
                }
                let jz_else = self.compile_branch_if_false(cond)?;
                let t1 = self.compile_expr(then_expr)?;
                let jmp_done = self.asm.jmp_rel32_placeholder();
                let else_pos = self.asm.pos();
                self.asm.patch_rel32(jz_else, else_pos);
                let _t2 = self.compile_expr(else_expr)?;
                let done_pos = self.asm.pos();
                self.asm.patch_rel32(jmp_done, done_pos);
                Ok(t1)
            }
            Expr::Call { callee, args } => {
                // Built-in zero-libc hardware intrinsics
                if callee == "sqrt" && args.len() == 1 {
                    let t = self.compile_expr(&args[0])?;
                    if !t.is_float() {
                        self.asm.cvtsi2sd_xmm0_rax();
                    }
                    self.asm.sqrtsd_xmm0();
                    return Ok(PolyType::F64);
                }
                if (callee == "abs" || callee == "fabs") && args.len() == 1 {
                    let t = self.compile_expr(&args[0])?;
                    if t.is_float() {
                        self.asm.movq_rax_xmm0();
                        self.asm.mov_r64_imm64(Reg64::Rcx, 0x7FFF_FFFF_FFFF_FFFF);
                        self.asm.and_r64_r64(Reg64::Rax, Reg64::Rcx);
                        self.asm.movq_xmm0_rax();
                        return Ok(PolyType::F64);
                    }
                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rax);
                    self.asm.shift_r64_imm8(7, Reg64::Rcx, 63);
                    self.asm.xor_r64_r64(Reg64::Rax, Reg64::Rcx);
                    self.asm.sub_r64_r64(Reg64::Rax, Reg64::Rcx);
                    return Ok(PolyType::I64);
                }
                // Wave C1 (Option A): Safe, stack-bounded zero-glibc Linux x86-64 syscall intrinsics
                // for standalone `.ax` CLI utilities (`axon-cat`, `axon-wc`, `axon-head`).
                if callee == "sys_read_byte" && args.is_empty() {
                    self.asm.push_r64(Reg64::R11);
                    self.asm.push_r64(Reg64::Rcx);
                    self.asm.push_r64(Reg64::Rdi);
                    self.asm.push_r64(Reg64::Rsi);
                    self.asm.push_r64(Reg64::Rdx);
                    self.asm.sub_rsp_imm8(8);
                    self.asm.mov_r64_imm64(Reg64::Rax, 0); // SYS_read
                    self.asm.mov_r64_imm64(Reg64::Rdi, 0); // stdin
                    self.asm.mov_r64_r64(Reg64::Rsi, Reg64::Rsp);
                    self.asm.mov_r64_imm64(Reg64::Rdx, 1);
                    self.asm.syscall();
                    self.asm.test_r64_r64(Reg64::Rax, Reg64::Rax);
                    let jle_eof = self.asm.jcc_rel32_placeholder(0x8E);
                    self.asm.emit(&[0x0F, 0xB6, 0x04, 0x24]); // movzx eax, byte ptr [rsp]
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let eof_pos = self.asm.pos();
                    self.asm.patch_rel32(jle_eof, eof_pos);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_pos = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_pos);
                    self.asm.add_rsp_imm8(8);
                    self.asm.pop_r64(Reg64::Rdx);
                    self.asm.pop_r64(Reg64::Rsi);
                    self.asm.pop_r64(Reg64::Rdi);
                    self.asm.pop_r64(Reg64::Rcx);
                    self.asm.pop_r64(Reg64::R11);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_write_byte" && args.len() == 1 {
                    let t = self.compile_expr(&args[0])?;
                    if t.is_float() {
                        self.asm.cvttsd2si_rax_xmm0();
                    }
                    self.asm.push_r64(Reg64::R11);
                    self.asm.push_r64(Reg64::Rcx);
                    self.asm.push_r64(Reg64::Rdi);
                    self.asm.push_r64(Reg64::Rsi);
                    self.asm.push_r64(Reg64::Rdx);
                    self.asm.sub_rsp_imm8(8);
                    self.asm.emit(&[0x88, 0x04, 0x24]); // mov byte ptr [rsp], al
                    self.asm.mov_r64_imm64(Reg64::Rax, 1); // SYS_write
                    self.asm.mov_r64_imm64(Reg64::Rdi, 1); // stdout
                    self.asm.mov_r64_r64(Reg64::Rsi, Reg64::Rsp);
                    self.asm.mov_r64_imm64(Reg64::Rdx, 1);
                    self.asm.syscall();
                    self.asm.add_rsp_imm8(8);
                    self.asm.pop_r64(Reg64::Rdx);
                    self.asm.pop_r64(Reg64::Rsi);
                    self.asm.pop_r64(Reg64::Rdi);
                    self.asm.pop_r64(Reg64::Rcx);
                    self.asm.pop_r64(Reg64::R11);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_write_i64" && args.len() == 1 {
                    let t = self.compile_expr(&args[0])?;
                    if t.is_float() {
                        self.asm.cvttsd2si_rax_xmm0();
                    }
                    for r in [
                        Reg64::R11,
                        Reg64::Rcx,
                        Reg64::Rdi,
                        Reg64::Rsi,
                        Reg64::Rdx,
                        Reg64::R8,
                        Reg64::R9,
                        Reg64::R10,
                    ] {
                        self.asm.push_r64(r);
                    }
                    self.asm.sub_rsp_imm8(32);
                    // r9 = sign flag; handle negative including i64::MIN via unsigned div
                    self.asm.mov_r64_imm64(Reg64::R9, 0);
                    self.asm.test_r64_r64(Reg64::Rax, Reg64::Rax);
                    let jge_pos = self.asm.jcc_rel32_placeholder(0x8D);
                    self.asm.mov_r64_imm64(Reg64::R9, 1);
                    self.asm.emit(&[0x48, 0xF7, 0xD8]); // neg rax
                    let pos_lbl = self.asm.pos();
                    self.asm.patch_rel32(jge_pos, pos_lbl);
                    // rsi = rsp + 31; *rsi = '\n'
                    self.asm.emit(&[0x48, 0x8D, 0x74, 0x24, 31]); // lea rsi, [rsp+31]
                    self.asm.emit(&[0xC6, 0x06, 10]); // mov byte ptr [rsi], '\n'
                    self.asm.mov_r64_imm64(Reg64::R8, 10);
                    let digit_loop = self.asm.pos();
                    self.asm.emit(&[0x31, 0xD2]); // xor edx, edx
                    self.asm.emit(&[0x49, 0xF7, 0xF0]); // div r8
                    self.asm.emit(&[0x80, 0xC2, 48]); // add dl, '0'
                    self.asm.emit(&[0x48, 0x83, 0xEE, 1]); // sub rsi, 1
                    self.asm.emit(&[0x88, 0x16]); // mov byte ptr [rsi], dl
                    self.asm.test_r64_r64(Reg64::Rax, Reg64::Rax);
                    let jnz_dig = self.asm.jcc_rel32_placeholder(0x85);
                    self.asm.patch_rel32(jnz_dig, digit_loop);
                    self.asm.test_r64_r64(Reg64::R9, Reg64::R9);
                    let jz_write = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.emit(&[0x48, 0x83, 0xEE, 1]); // sub rsi, 1
                    self.asm.emit(&[0xC6, 0x06, b'-']); // mov byte ptr [rsi], '-'
                    let write_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_write, write_lbl);
                    self.asm.emit(&[0x48, 0x8D, 0x54, 0x24, 32]); // lea rdx, [rsp+32]
                    self.asm.sub_r64_r64(Reg64::Rdx, Reg64::Rsi);
                    self.asm.mov_r64_imm64(Reg64::Rax, 1); // SYS_write
                    self.asm.mov_r64_imm64(Reg64::Rdi, 1); // stdout
                    self.asm.syscall();
                    self.asm.add_rsp_imm8(32);
                    for r in [
                        Reg64::R10,
                        Reg64::R9,
                        Reg64::R8,
                        Reg64::Rdx,
                        Reg64::Rsi,
                        Reg64::Rdi,
                        Reg64::Rcx,
                        Reg64::R11,
                    ] {
                        self.asm.pop_r64(r);
                    }
                    return Ok(PolyType::I64);
                }
                if callee == "sys_copy_fd" && args.len() == 2 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() {
                        self.asm.cvttsd2si_rax_xmm0();
                    }
                    self.asm.push_r64(Reg64::Rax); // [rsp+8] after arg1 push = in_fd
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() {
                        self.asm.cvttsd2si_rax_xmm0();
                    }
                    self.asm.push_r64(Reg64::Rax); // [rsp] = out_fd
                    for r in [
                        Reg64::R11,
                        Reg64::Rcx,
                        Reg64::Rdi,
                        Reg64::Rsi,
                        Reg64::Rdx,
                        Reg64::R8,
                        Reg64::R9,
                        Reg64::R10,
                    ] {
                        self.asm.push_r64(r);
                    }
                    // mov r8, [rsp+72] (in_fd); mov r9, [rsp+64] (out_fd)
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 72]);
                    self.asm.emit(&[0x4C, 0x8B, 0x4C, 0x24, 64]);
                    self.asm.mov_r64_imm64(Reg64::R10, 0); // total bytes copied
                    // sub rsp, 4096
                    self.asm.emit(&[0x48, 0x81, 0xEC, 0x00, 0x10, 0x00, 0x00]);
                    let read_loop = self.asm.pos();
                    self.asm.mov_r64_imm64(Reg64::Rax, 0); // SYS_read
                    self.asm.mov_r64_r64(Reg64::Rdi, Reg64::R8);
                    self.asm.mov_r64_r64(Reg64::Rsi, Reg64::Rsp);
                    self.asm.mov_r64_imm64(Reg64::Rdx, 4096);
                    self.asm.syscall();
                    self.asm.test_r64_r64(Reg64::Rax, Reg64::Rax);
                    let jz_done = self.asm.jcc_rel32_placeholder(0x84);
                    let js_err = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.add_r64_r64(Reg64::R10, Reg64::Rax);
                    self.asm.mov_r64_r64(Reg64::Rdx, Reg64::Rax); // remaining
                    self.asm.mov_r64_r64(Reg64::Rsi, Reg64::Rsp); // cursor
                    let write_loop = self.asm.pos();
                    self.asm.push_r64(Reg64::Rdx);
                    self.asm.push_r64(Reg64::Rsi);
                    self.asm.mov_r64_imm64(Reg64::Rax, 1); // SYS_write
                    self.asm.mov_r64_r64(Reg64::Rdi, Reg64::R9);
                    self.asm.syscall();
                    self.asm.pop_r64(Reg64::Rsi);
                    self.asm.pop_r64(Reg64::Rdx);
                    self.asm.test_r64_r64(Reg64::Rax, Reg64::Rax);
                    let jle_err = self.asm.jcc_rel32_placeholder(0x8E);
                    self.asm.add_r64_r64(Reg64::Rsi, Reg64::Rax);
                    self.asm.sub_r64_r64(Reg64::Rdx, Reg64::Rax);
                    let jnz_write = self.asm.jcc_rel32_placeholder(0x85);
                    self.asm.patch_rel32(jnz_write, write_loop);
                    let jmp_read = self.asm.jmp_rel32_placeholder();
                    self.asm.patch_rel32(jmp_read, read_loop);
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(js_err, err_lbl);
                    self.asm.patch_rel32(jle_err, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::R10, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_done, done_lbl);
                    self.asm.mov_r64_r64(Reg64::Rax, Reg64::R10);
                    // add rsp, 4096
                    self.asm.emit(&[0x48, 0x81, 0xC4, 0x00, 0x10, 0x00, 0x00]);
                    for r in [
                        Reg64::R10,
                        Reg64::R9,
                        Reg64::R8,
                        Reg64::Rdx,
                        Reg64::Rsi,
                        Reg64::Rdi,
                        Reg64::Rcx,
                        Reg64::R11,
                    ] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(16);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_write_fd" && args.len() == 2 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() {
                        self.asm.cvttsd2si_rax_xmm0();
                    }
                    self.asm.push_r64(Reg64::Rax); // [rsp+8] after arg1 push = fd
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() {
                        self.asm.cvttsd2si_rax_xmm0();
                    }
                    self.asm.push_r64(Reg64::Rax); // [rsp] = byte
                    for r in [
                        Reg64::R11,
                        Reg64::Rcx,
                        Reg64::Rdi,
                        Reg64::Rsi,
                        Reg64::Rdx,
                        Reg64::R8,
                        Reg64::R9,
                        Reg64::R10,
                    ] {
                        self.asm.push_r64(r);
                    }
                    // mov rdi, [rsp+72] (fd); lea rsi, [rsp+64] (&byte)
                    self.asm.emit(&[0x48, 0x8B, 0x7C, 0x24, 72]);
                    self.asm.emit(&[0x48, 0x8D, 0x74, 0x24, 64]);
                    self.asm.mov_r64_imm64(Reg64::Rdx, 1);
                    self.asm.mov_r64_imm64(Reg64::Rax, 1); // SYS_write
                    self.asm.syscall();
                    for r in [
                        Reg64::R10,
                        Reg64::R9,
                        Reg64::R8,
                        Reg64::Rdx,
                        Reg64::Rsi,
                        Reg64::Rdi,
                        Reg64::Rcx,
                        Reg64::R11,
                    ] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(16);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_exit" && args.len() == 1 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() {
                        self.asm.cvttsd2si_rax_xmm0();
                    }
                    // and rax, 0xff; mov rdi, rax; mov rax, 231 (SYS_exit_group); syscall
                    self.asm.emit(&[0x48, 0x25, 0xFF, 0x00, 0x00, 0x00]);
                    self.asm.mov_r64_r64(Reg64::Rdi, Reg64::Rax);
                    self.asm.mov_r64_imm64(Reg64::Rax, 231);
                    self.asm.syscall();
                    return Ok(PolyType::I64);
                }
                if callee == "sys_close" && args.len() == 1 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() {
                        self.asm.cvttsd2si_rax_xmm0();
                    }
                    for r in [
                        Reg64::R11,
                        Reg64::Rcx,
                        Reg64::Rdi,
                        Reg64::Rsi,
                        Reg64::Rdx,
                        Reg64::R8,
                        Reg64::R9,
                        Reg64::R10,
                    ] {
                        self.asm.push_r64(r);
                    }
                    self.asm.mov_r64_r64(Reg64::Rdi, Reg64::Rax);
                    self.asm.mov_r64_imm64(Reg64::Rax, 3); // SYS_close
                    self.asm.syscall();
                    for r in [
                        Reg64::R10,
                        Reg64::R9,
                        Reg64::R8,
                        Reg64::Rdx,
                        Reg64::Rsi,
                        Reg64::Rdi,
                        Reg64::Rcx,
                        Reg64::R11,
                    ] {
                        self.asm.pop_r64(r);
                    }
                    return Ok(PolyType::I64);
                }
                if callee == "sys_read_fd_byte" && args.len() == 1 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() {
                        self.asm.cvttsd2si_rax_xmm0();
                    }
                    for r in [
                        Reg64::R11,
                        Reg64::Rcx,
                        Reg64::Rdi,
                        Reg64::Rsi,
                        Reg64::Rdx,
                        Reg64::R8,
                        Reg64::R9,
                        Reg64::R10,
                    ] {
                        self.asm.push_r64(r);
                    }
                    self.asm.sub_rsp_imm8(16);
                    // mov qword ptr [rsp], 0
                    self.asm.emit(&[0x48, 0xC7, 0x04, 0x24, 0x00, 0x00, 0x00, 0x00]);
                    self.asm.mov_r64_r64(Reg64::Rdi, Reg64::Rax);
                    self.asm.mov_r64_r64(Reg64::Rsi, Reg64::Rsp);
                    self.asm.mov_r64_imm64(Reg64::Rdx, 1);
                    self.asm.mov_r64_imm64(Reg64::Rax, 0); // SYS_read
                    self.asm.syscall();
                    // cmp rax, 1; jne eof_lbl
                    self.asm.emit(&[0x48, 0x83, 0xF8, 0x01]);
                    let jne_eof = self.asm.jcc_rel32_placeholder(0x85);
                    // movzx eax, byte ptr [rsp]
                    self.asm.emit(&[0x0F, 0xB6, 0x04, 0x24]);
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let eof_lbl = self.asm.pos();
                    self.asm.patch_rel32(jne_eof, eof_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    self.asm.add_rsp_imm8(16);
                    for r in [
                        Reg64::R10,
                        Reg64::R9,
                        Reg64::R8,
                        Reg64::Rdx,
                        Reg64::Rsi,
                        Reg64::Rdi,
                        Reg64::Rcx,
                        Reg64::R11,
                    ] {
                        self.asm.pop_r64(r);
                    }
                    return Ok(PolyType::I64);
                }
                if callee == "sys_open_argv_ro" && args.len() == 2 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() {
                        self.asm.cvttsd2si_rax_xmm0();
                    }
                    self.asm.push_r64(Reg64::Rax); // argv -> [rsp+72] after pushes
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() {
                        self.asm.cvttsd2si_rax_xmm0();
                    }
                    self.asm.push_r64(Reg64::Rax); // idx -> [rsp+64] after pushes
                    for r in [
                        Reg64::R11,
                        Reg64::Rcx,
                        Reg64::Rdi,
                        Reg64::Rsi,
                        Reg64::Rdx,
                        Reg64::R8,
                        Reg64::R9,
                        Reg64::R10,
                    ] {
                        self.asm.push_r64(r);
                    }
                    // mov r8, [rsp+72] (argv); mov r9, [rsp+64] (idx)
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 72]);
                    self.asm.emit(&[0x4C, 0x8B, 0x4C, 0x24, 64]);
                    // guard argv != 0 && idx >= 0
                    self.asm.test_r64_r64(Reg64::R8, Reg64::R8);
                    let jz_err1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::R9, Reg64::R9);
                    let js_err2 = self.asm.jcc_rel32_placeholder(0x88);
                    // mov rsi, [r8 + r9*8]
                    self.asm.emit(&[0x4B, 0x8B, 0x34, 0xC8]);
                    self.asm.test_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    let jz_err3 = self.asm.jcc_rel32_placeholder(0x84);
                    // SYS_openat(AT_FDCWD=-100, pathname=rsi, flags=O_RDONLY=0, mode=0)
                    self.asm.mov_r64_imm64(Reg64::Rax, 257);
                    self.asm.mov_r64_imm64(Reg64::Rdi, -100i64 as u64);
                    self.asm.mov_r64_imm64(Reg64::Rdx, 0);
                    self.asm.mov_r64_imm64(Reg64::R10, 0);
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_err1, err_lbl);
                    self.asm.patch_rel32(js_err2, err_lbl);
                    self.asm.patch_rel32(jz_err3, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [
                        Reg64::R10,
                        Reg64::R9,
                        Reg64::R8,
                        Reg64::Rdx,
                        Reg64::Rsi,
                        Reg64::Rdi,
                        Reg64::Rcx,
                        Reg64::R11,
                    ] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(16);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_write_argv" && args.len() == 3 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() {
                        self.asm.cvttsd2si_rax_xmm0();
                    }
                    self.asm.push_r64(Reg64::Rax); // fd -> [rsp+80]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() {
                        self.asm.cvttsd2si_rax_xmm0();
                    }
                    self.asm.push_r64(Reg64::Rax); // argv -> [rsp+72]
                    let t2 = self.compile_expr(&args[2])?;
                    if t2.is_float() {
                        self.asm.cvttsd2si_rax_xmm0();
                    }
                    self.asm.push_r64(Reg64::Rax); // idx -> [rsp+64]
                    for r in [
                        Reg64::R11,
                        Reg64::Rcx,
                        Reg64::Rdi,
                        Reg64::Rsi,
                        Reg64::Rdx,
                        Reg64::R8,
                        Reg64::R9,
                        Reg64::R10,
                    ] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x48, 0x8B, 0x7C, 0x24, 80]); // mov rdi, [rsp+80] (fd)
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 72]); // mov r8,  [rsp+72] (argv)
                    self.asm.emit(&[0x4C, 0x8B, 0x4C, 0x24, 64]); // mov r9,  [rsp+64] (idx)
                    self.asm.test_r64_r64(Reg64::R8, Reg64::R8);
                    let jz_err1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::R9, Reg64::R9);
                    let js_err2 = self.asm.jcc_rel32_placeholder(0x88);
                    // mov rsi, [r8 + r9*8]
                    self.asm.emit(&[0x4B, 0x8B, 0x34, 0xC8]);
                    self.asm.test_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    let jz_err3 = self.asm.jcc_rel32_placeholder(0x84);
                    // Compute strlen in rdx
                    self.asm.emit(&[0x48, 0x31, 0xD2]); // xor rdx, rdx
                    let len_loop = self.asm.pos();
                    // cmp byte ptr [rsi + rdx], 0
                    self.asm.emit(&[0x80, 0x3C, 0x16, 0x00]);
                    let jz_write = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.emit(&[0x48, 0xFF, 0xC2]); // inc rdx
                    let jmp_len = self.asm.jmp_rel32_placeholder();
                    self.asm.patch_rel32(jmp_len, len_loop);
                    let write_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_write, write_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, 1); // SYS_write
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_err1, err_lbl);
                    self.asm.patch_rel32(js_err2, err_lbl);
                    self.asm.patch_rel32(jz_err3, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [
                        Reg64::R10,
                        Reg64::R9,
                        Reg64::R8,
                        Reg64::Rdx,
                        Reg64::Rsi,
                        Reg64::Rdi,
                        Reg64::Rcx,
                        Reg64::R11,
                    ] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(24);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_argv_byte" && args.len() == 3 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() {
                        self.asm.cvttsd2si_rax_xmm0();
                    }
                    self.asm.push_r64(Reg64::Rax); // argv -> [rsp+80]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() {
                        self.asm.cvttsd2si_rax_xmm0();
                    }
                    self.asm.push_r64(Reg64::Rax); // idx -> [rsp+72]
                    let t2 = self.compile_expr(&args[2])?;
                    if t2.is_float() {
                        self.asm.cvttsd2si_rax_xmm0();
                    }
                    self.asm.push_r64(Reg64::Rax); // off -> [rsp+64]
                    for r in [
                        Reg64::R11,
                        Reg64::Rcx,
                        Reg64::Rdi,
                        Reg64::Rsi,
                        Reg64::Rdx,
                        Reg64::R8,
                        Reg64::R9,
                        Reg64::R10,
                    ] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 80]); // mov r8,  [rsp+80] (argv)
                    self.asm.emit(&[0x4C, 0x8B, 0x4C, 0x24, 72]); // mov r9,  [rsp+72] (idx)
                    self.asm.emit(&[0x4C, 0x8B, 0x54, 0x24, 64]); // mov r10, [rsp+64] (off)
                    self.asm.test_r64_r64(Reg64::R8, Reg64::R8);
                    let jz_zero1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::R9, Reg64::R9);
                    let js_zero2 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.test_r64_r64(Reg64::R10, Reg64::R10);
                    let js_zero3 = self.asm.jcc_rel32_placeholder(0x88);
                    // mov rsi, [r8 + r9*8]
                    self.asm.emit(&[0x4B, 0x8B, 0x34, 0xC8]);
                    self.asm.test_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    let jz_zero4 = self.asm.jcc_rel32_placeholder(0x84);
                    // Safe NUL-checked scan from rcx=0..=r10 (never reads past NUL terminator!)
                    self.asm.emit(&[0x48, 0x31, 0xC9]); // xor rcx, rcx
                    let scan_loop = self.asm.pos();
                    // movzx eax, byte ptr [rsi + rcx]
                    self.asm.emit(&[0x0F, 0xB6, 0x04, 0x0E]);
                    self.asm.emit(&[0x85, 0xC0]); // test eax, eax
                    let jz_done1 = self.asm.jcc_rel32_placeholder(0x84);
                    // cmp rcx, r10
                    self.asm.emit(&[0x4C, 0x39, 0xD1]);
                    let je_done2 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.emit(&[0x48, 0xFF, 0xC1]); // inc rcx
                    let jmp_scan = self.asm.jmp_rel32_placeholder();
                    self.asm.patch_rel32(jmp_scan, scan_loop);
                    let zero_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_zero1, zero_lbl);
                    self.asm.patch_rel32(js_zero2, zero_lbl);
                    self.asm.patch_rel32(js_zero3, zero_lbl);
                    self.asm.patch_rel32(jz_zero4, zero_lbl);
                    self.asm.emit(&[0x31, 0xC0]); // xor eax, eax
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_done1, done_lbl);
                    self.asm.patch_rel32(je_done2, done_lbl);
                    for r in [
                        Reg64::R10,
                        Reg64::R9,
                        Reg64::R8,
                        Reg64::Rdx,
                        Reg64::Rsi,
                        Reg64::Rdi,
                        Reg64::Rcx,
                        Reg64::R11,
                    ] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(24);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_open_argv_create" && args.len() == 3 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // argv -> [rsp+80]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // idx -> [rsp+72]
                    let t2 = self.compile_expr(&args[2])?;
                    if t2.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // mode -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 80]); // mov r8,  [rsp+80] (argv)
                    self.asm.emit(&[0x4C, 0x8B, 0x4C, 0x24, 72]); // mov r9,  [rsp+72] (idx)
                    self.asm.emit(&[0x4C, 0x8B, 0x54, 0x24, 64]); // mov r10, [rsp+64] (mode)
                    self.asm.test_r64_r64(Reg64::R8, Reg64::R8);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::R9, Reg64::R9);
                    let js_e2 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.emit(&[0x4B, 0x8B, 0x34, 0xC8]); // mov rsi, [r8 + r9*8]
                    self.asm.test_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    let jz_e3 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.mov_r64_imm64(Reg64::Rax, 257); // SYS_openat
                    self.asm.mov_r64_imm64(Reg64::Rdi, -100i64 as u64); // AT_FDCWD
                    self.asm.mov_r64_imm64(Reg64::Rdx, 0x241); // O_WRONLY|O_CREAT|O_TRUNC
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(js_e2, err_lbl);
                    self.asm.patch_rel32(jz_e3, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(24);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_unlink_argv" && args.len() == 2 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // argv -> [rsp+72]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // idx -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 72]); // mov r8, [rsp+72]
                    self.asm.emit(&[0x4C, 0x8B, 0x4C, 0x24, 64]); // mov r9, [rsp+64]
                    self.asm.test_r64_r64(Reg64::R8, Reg64::R8);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::R9, Reg64::R9);
                    let js_e2 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.emit(&[0x4B, 0x8B, 0x34, 0xC8]); // mov rsi, [r8 + r9*8]
                    self.asm.test_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    let jz_e3 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.mov_r64_imm64(Reg64::Rax, 263); // SYS_unlinkat
                    self.asm.mov_r64_imm64(Reg64::Rdi, -100i64 as u64);
                    self.asm.mov_r64_imm64(Reg64::Rdx, 0);
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(js_e2, err_lbl);
                    self.asm.patch_rel32(jz_e3, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(16);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_rename_argv" && args.len() == 3 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // argv -> [rsp+80]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // src_idx -> [rsp+72]
                    let t2 = self.compile_expr(&args[2])?;
                    if t2.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // dst_idx -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 80]); // mov r8,  [rsp+80]
                    self.asm.emit(&[0x4C, 0x8B, 0x4C, 0x24, 72]); // mov r9,  [rsp+72]
                    self.asm.emit(&[0x4C, 0x8B, 0x54, 0x24, 64]); // mov r10, [rsp+64]
                    self.asm.test_r64_r64(Reg64::R8, Reg64::R8);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::R9, Reg64::R9);
                    let js_e2 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.test_r64_r64(Reg64::R10, Reg64::R10);
                    let js_e3 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.emit(&[0x4B, 0x8B, 0x34, 0xC8]); // mov rsi, [r8 + r9*8]
                    self.asm.test_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    let jz_e4 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.emit(&[0x4B, 0x8B, 0x0C, 0xD0]); // mov rcx, [r8 + r10*8]
                    self.asm.test_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let jz_e5 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.mov_r64_imm64(Reg64::Rax, 316); // SYS_renameat2
                    self.asm.mov_r64_imm64(Reg64::Rdi, -100i64 as u64);
                    self.asm.mov_r64_imm64(Reg64::Rdx, -100i64 as u64);
                    self.asm.mov_r64_r64(Reg64::R10, Reg64::Rcx);
                    self.asm.mov_r64_imm64(Reg64::R8, 0);
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(js_e2, err_lbl);
                    self.asm.patch_rel32(js_e3, err_lbl);
                    self.asm.patch_rel32(jz_e4, err_lbl);
                    self.asm.patch_rel32(jz_e5, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(24);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_mkdir_argv" && args.len() == 3 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // argv -> [rsp+80]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // idx -> [rsp+72]
                    let t2 = self.compile_expr(&args[2])?;
                    if t2.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // mode -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 80]);
                    self.asm.emit(&[0x4C, 0x8B, 0x4C, 0x24, 72]);
                    self.asm.emit(&[0x4C, 0x8B, 0x54, 0x24, 64]);
                    self.asm.test_r64_r64(Reg64::R8, Reg64::R8);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::R9, Reg64::R9);
                    let js_e2 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.emit(&[0x4B, 0x8B, 0x34, 0xC8]); // mov rsi, [r8 + r9*8]
                    self.asm.test_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    let jz_e3 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.mov_r64_imm64(Reg64::Rax, 258); // SYS_mkdirat
                    self.asm.mov_r64_imm64(Reg64::Rdi, -100i64 as u64);
                    self.asm.mov_r64_r64(Reg64::Rdx, Reg64::R10);
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(js_e2, err_lbl);
                    self.asm.patch_rel32(jz_e3, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(24);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_chmod_argv" && args.len() == 3 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // argv -> [rsp+80]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // idx -> [rsp+72]
                    let t2 = self.compile_expr(&args[2])?;
                    if t2.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // mode -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 80]);
                    self.asm.emit(&[0x4C, 0x8B, 0x4C, 0x24, 72]);
                    self.asm.emit(&[0x4C, 0x8B, 0x54, 0x24, 64]);
                    self.asm.test_r64_r64(Reg64::R8, Reg64::R8);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::R9, Reg64::R9);
                    let js_e2 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.emit(&[0x4B, 0x8B, 0x34, 0xC8]); // mov rsi, [r8 + r9*8]
                    self.asm.test_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    let jz_e3 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.mov_r64_imm64(Reg64::Rax, 268); // SYS_fchmodat
                    self.asm.mov_r64_imm64(Reg64::Rdi, -100i64 as u64);
                    self.asm.mov_r64_r64(Reg64::Rdx, Reg64::R10);
                    self.asm.mov_r64_imm64(Reg64::R10, 0);
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(js_e2, err_lbl);
                    self.asm.patch_rel32(jz_e3, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(24);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_symlink_argv" && args.len() == 3 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // argv -> [rsp+80]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // tgt_idx -> [rsp+72]
                    let t2 = self.compile_expr(&args[2])?;
                    if t2.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // lnk_idx -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 80]);
                    self.asm.emit(&[0x4C, 0x8B, 0x4C, 0x24, 72]);
                    self.asm.emit(&[0x4C, 0x8B, 0x54, 0x24, 64]);
                    self.asm.test_r64_r64(Reg64::R8, Reg64::R8);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::R9, Reg64::R9);
                    let js_e2 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.test_r64_r64(Reg64::R10, Reg64::R10);
                    let js_e3 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.emit(&[0x4B, 0x8B, 0x3C, 0xC8]); // mov rdi, [r8 + r9*8] (tgt)
                    self.asm.test_r64_r64(Reg64::Rdi, Reg64::Rdi);
                    let jz_e4 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.emit(&[0x4B, 0x8B, 0x14, 0xD0]); // mov rdx, [r8 + r10*8] (lnk)
                    self.asm.test_r64_r64(Reg64::Rdx, Reg64::Rdx);
                    let jz_e5 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.mov_r64_imm64(Reg64::Rax, 266); // SYS_symlinkat
                    self.asm.mov_r64_imm64(Reg64::Rsi, -100i64 as u64); // AT_FDCWD
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(js_e2, err_lbl);
                    self.asm.patch_rel32(js_e3, err_lbl);
                    self.asm.patch_rel32(jz_e4, err_lbl);
                    self.asm.patch_rel32(jz_e5, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(24);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_ioctl_ficlone" && args.len() == 2 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // dst_fd -> [rsp+72]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // src_fd -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 72]); // mov r8, [rsp+72] (dst_fd)
                    self.asm.emit(&[0x4C, 0x8B, 0x4C, 0x24, 64]); // mov r9, [rsp+64] (src_fd)
                    self.asm.mov_r64_r64(Reg64::Rdi, Reg64::R8);
                    self.asm.mov_r64_imm64(Reg64::Rsi, 0x40049409); // FICLONE
                    self.asm.mov_r64_r64(Reg64::Rdx, Reg64::R9);
                    self.asm.mov_r64_imm64(Reg64::Rax, 16); // SYS_ioctl
                    self.asm.syscall();
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(16);
                    return Ok(PolyType::I64);
                }
                // Wave G3a: Tier-1/2 zero-glibc arena, directory, statx, random, sleep & process syscalls.
                if callee == "sys_mmap_anon" && args.len() == 1 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // len -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x48, 0x8B, 0x74, 0x24, 64]); // mov rsi, [rsp+64] (len)
                    self.asm.cmp_r64_imm32(Reg64::Rsi, 0);
                    let jle_err = self.asm.jcc_rel32_placeholder(0x8E);
                    self.asm.xor_r64_r64(Reg64::Rdi, Reg64::Rdi); // addr = NULL
                    self.asm.mov_r64_imm64(Reg64::Rdx, 3); // PROT_READ | PROT_WRITE
                    self.asm.mov_r64_imm64(Reg64::R10, 0x22); // MAP_PRIVATE | MAP_ANONYMOUS
                    self.asm.mov_r64_imm64(Reg64::R8, -1i64 as u64); // fd = -1
                    self.asm.xor_r64_r64(Reg64::R9, Reg64::R9); // off = 0
                    self.asm.mov_r64_imm64(Reg64::Rax, 9); // SYS_mmap
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jle_err, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(8);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_munmap" && args.len() == 2 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // ptr -> [rsp+72]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // len -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x48, 0x8B, 0x7C, 0x24, 72]); // mov rdi, [rsp+72]
                    self.asm.emit(&[0x48, 0x8B, 0x74, 0x24, 64]); // mov rsi, [rsp+64]
                    self.asm.mov_r64_imm64(Reg64::Rax, 11); // SYS_munmap
                    self.asm.syscall();
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(16);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_mem_get_u8" && args.len() == 2 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // ptr -> [rsp+72]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // off -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 72]); // mov r8, [rsp+72]
                    self.asm.emit(&[0x4C, 0x8B, 0x4C, 0x24, 64]); // mov r9, [rsp+64]
                    self.asm.test_r64_r64(Reg64::R8, Reg64::R8);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::R9, Reg64::R9);
                    let js_e2 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.load_indexed_u8(Reg64::Rax, Reg64::R8, Reg64::R9);
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(js_e2, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(16);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_mem_set_u8" && args.len() == 3 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // ptr -> [rsp+80]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // off -> [rsp+72]
                    let t2 = self.compile_expr(&args[2])?;
                    if t2.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // val -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 80]); // r8 = ptr
                    self.asm.emit(&[0x4C, 0x8B, 0x4C, 0x24, 72]); // r9 = off
                    self.asm.emit(&[0x4C, 0x8B, 0x54, 0x24, 64]); // r10 = val
                    self.asm.test_r64_r64(Reg64::R8, Reg64::R8);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::R9, Reg64::R9);
                    let js_e2 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.store_indexed_u8(Reg64::R8, Reg64::R9, Reg64::R10);
                    self.asm.xor_r64_r64(Reg64::Rax, Reg64::Rax);
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(js_e2, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(24);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_mem_get_i64" && args.len() == 2 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // ptr -> [rsp+72]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // idx -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 72]); // r8 = ptr
                    self.asm.emit(&[0x4C, 0x8B, 0x4C, 0x24, 64]); // r9 = idx
                    self.asm.test_r64_r64(Reg64::R8, Reg64::R8);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::R9, Reg64::R9);
                    let js_e2 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.load_indexed_i64(Reg64::Rax, Reg64::R8, Reg64::R9);
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(js_e2, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(16);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_mem_set_i64" && args.len() == 3 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // ptr -> [rsp+80]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // idx -> [rsp+72]
                    let t2 = self.compile_expr(&args[2])?;
                    if t2.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // val -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 80]); // r8 = ptr
                    self.asm.emit(&[0x4C, 0x8B, 0x4C, 0x24, 72]); // r9 = idx
                    self.asm.emit(&[0x4C, 0x8B, 0x54, 0x24, 64]); // r10 = val
                    self.asm.test_r64_r64(Reg64::R8, Reg64::R8);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::R9, Reg64::R9);
                    let js_e2 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.store_indexed_i64(Reg64::R8, Reg64::R9, Reg64::R10);
                    self.asm.xor_r64_r64(Reg64::Rax, Reg64::Rax);
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(js_e2, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(24);
                    return Ok(PolyType::I64);
                }
                if (callee == "sys_read_buf" || callee == "sys_write_buf" || callee == "sys_getdents64") && args.len() == 3 {
                    let sysno: u64 = match callee.as_str() {
                        "sys_read_buf" => 0,
                        "sys_write_buf" => 1,
                        _ => 217,
                    };
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // fd -> [rsp+80]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // ptr -> [rsp+72]
                    let t2 = self.compile_expr(&args[2])?;
                    if t2.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // len -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x48, 0x8B, 0x7C, 0x24, 80]); // rdi = fd
                    self.asm.emit(&[0x48, 0x8B, 0x74, 0x24, 72]); // rsi = ptr
                    self.asm.emit(&[0x48, 0x8B, 0x54, 0x24, 64]); // rdx = len
                    self.asm.test_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::Rdx, Reg64::Rdx);
                    let js_e2 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.mov_r64_imm64(Reg64::Rax, sysno);
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(js_e2, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(24);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_open_cstr" && args.len() == 3 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // ptr -> [rsp+80]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // flags -> [rsp+72]
                    let t2 = self.compile_expr(&args[2])?;
                    if t2.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // mode -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x48, 0x8B, 0x74, 0x24, 80]); // rsi = ptr
                    self.asm.emit(&[0x48, 0x8B, 0x54, 0x24, 72]); // rdx = flags
                    self.asm.emit(&[0x4C, 0x8B, 0x54, 0x24, 64]); // r10 = mode
                    self.asm.test_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    let jz_err = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.mov_r64_imm64(Reg64::Rdi, -100i64 as u64); // AT_FDCWD
                    self.asm.mov_r64_imm64(Reg64::Rax, 257); // SYS_openat
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_err, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(24);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_statx_cstr" && args.len() == 3 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // ptr -> [rsp+80]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // flags -> [rsp+72]
                    let t2 = self.compile_expr(&args[2])?;
                    if t2.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // out_buf -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x48, 0x8B, 0x74, 0x24, 80]); // rsi = ptr
                    self.asm.emit(&[0x48, 0x8B, 0x54, 0x24, 72]); // rdx = flags
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 64]); // r8 = out_buf
                    self.asm.test_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::R8, Reg64::R8);
                    let jz_e2 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.mov_r64_imm64(Reg64::Rdi, -100i64 as u64); // AT_FDCWD
                    self.asm.mov_r64_imm64(Reg64::R10, 0x7ff); // STATX_BASIC_STATS
                    self.asm.mov_r64_imm64(Reg64::Rax, 332); // SYS_statx
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(jz_e2, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(24);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_getrandom" && args.len() == 2 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // ptr -> [rsp+72]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // len -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x48, 0x8B, 0x7C, 0x24, 72]); // rdi = ptr
                    self.asm.emit(&[0x48, 0x8B, 0x74, 0x24, 64]); // rsi = len
                    self.asm.test_r64_r64(Reg64::Rdi, Reg64::Rdi);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    let js_e2 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.xor_r64_r64(Reg64::Rdx, Reg64::Rdx); // flags = 0
                    self.asm.mov_r64_imm64(Reg64::Rax, 318); // SYS_getrandom
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(js_e2, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(16);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_nanosleep_ms" && args.len() == 1 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // ms -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x48, 0x8B, 0x44, 0x24, 64]); // rax = ms
                    self.asm.cmp_r64_imm32(Reg64::Rax, 0);
                    let jle_zero = self.asm.jcc_rel32_placeholder(0x8E);
                    self.asm.xor_r64_r64(Reg64::Rdx, Reg64::Rdx);
                    self.asm.mov_r64_imm64(Reg64::R8, 1000);
                    self.asm.emit(&[0x49, 0xF7, 0xF0]); // div r8 -> rax=sec, rdx=rem_ms
                    self.asm.imul_r64_r64_imm32(Reg64::Rdx, Reg64::Rdx, 1_000_000); // rdx = nsec
                    self.asm.push_r64(Reg64::Rdx); // tv_nsec
                    self.asm.push_r64(Reg64::Rax); // tv_sec -> [rsp]
                    self.asm.mov_r64_r64(Reg64::Rdi, Reg64::Rsp);
                    self.asm.xor_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    self.asm.mov_r64_imm64(Reg64::Rax, 35); // SYS_nanosleep
                    self.asm.syscall();
                    self.asm.add_rsp_imm8(16);
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let zero_lbl = self.asm.pos();
                    self.asm.patch_rel32(jle_zero, zero_lbl);
                    self.asm.xor_r64_r64(Reg64::Rax, Reg64::Rax);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(8);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_fork" && args.is_empty() {
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.mov_r64_imm64(Reg64::Rax, 57); // SYS_fork
                    self.asm.syscall();
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    return Ok(PolyType::I64);
                }
                if callee == "sys_kill" && args.len() == 2 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // pid -> [rsp+72]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // sig -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x48, 0x8B, 0x7C, 0x24, 72]); // rdi = pid
                    self.asm.emit(&[0x48, 0x8B, 0x74, 0x24, 64]); // rsi = sig
                    self.asm.mov_r64_imm64(Reg64::Rax, 62); // SYS_kill
                    self.asm.syscall();
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(16);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_wait4_status" && args.len() == 2 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // pid -> [rsp+72]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // opts -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x48, 0x8B, 0x7C, 0x24, 72]); // rdi = pid
                    self.asm.emit(&[0x48, 0x8B, 0x54, 0x24, 64]); // rdx = opts
                    self.asm.xor_r64_r64(Reg64::R8, Reg64::R8);
                    self.asm.push_r64(Reg64::R8); // pad
                    self.asm.push_r64(Reg64::R8); // wstatus slot at [rsp]
                    self.asm.mov_r64_r64(Reg64::Rsi, Reg64::Rsp);
                    self.asm.xor_r64_r64(Reg64::R10, Reg64::R10); // rusage = NULL
                    self.asm.mov_r64_imm64(Reg64::Rax, 61); // SYS_wait4
                    self.asm.syscall();
                    self.asm.cmp_r64_imm32(Reg64::Rax, 0);
                    let jle_raw = self.asm.jcc_rel32_placeholder(0x8E);
                    // Load zero-extended 32-bit wstatus from [rsp]: mov eax, dword [rsp]
                    self.asm.emit(&[0x8B, 0x04, 0x24]);
                    self.asm.mov_r64_r64(Reg64::R8, Reg64::Rax);
                    self.asm.mov_r64_imm64(Reg64::R9, 0x7f);
                    self.asm.and_r64_r64(Reg64::R8, Reg64::R9); // sig = wstatus & 0x7f
                    self.asm.test_r64_r64(Reg64::R8, Reg64::R8);
                    let jnz_sig = self.asm.jcc_rel32_placeholder(0x85);
                    // Normal exit: 1 + ((wstatus >> 8) & 0xff)
                    self.asm.shift_r64_imm8(5, Reg64::Rax, 8); // shr rax, 8
                    self.asm.mov_r64_imm64(Reg64::R9, 0xff);
                    self.asm.and_r64_r64(Reg64::Rax, Reg64::R9);
                    self.asm.add_r64_imm32(Reg64::Rax, 1);
                    let jmp_done1 = self.asm.jmp_rel32_placeholder();
                    // Signaled exit: 129 + sig
                    let sig_lbl = self.asm.pos();
                    self.asm.patch_rel32(jnz_sig, sig_lbl);
                    self.asm.mov_r64_r64(Reg64::Rax, Reg64::R8);
                    self.asm.add_r64_imm32(Reg64::Rax, 129);
                    let raw_lbl = self.asm.pos();
                    self.asm.patch_rel32(jle_raw, raw_lbl);
                    self.asm.patch_rel32(jmp_done1, raw_lbl);
                    self.asm.add_rsp_imm8(16);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(16);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_execve_argv" && args.len() == 2 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // argv -> [rsp+72]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // start_idx -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 72]); // r8 = argv
                    self.asm.emit(&[0x4C, 0x8B, 0x4C, 0x24, 64]); // r9 = start_idx
                    self.asm.test_r64_r64(Reg64::R8, Reg64::R8);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::R9, Reg64::R9);
                    let js_e2 = self.asm.jcc_rel32_placeholder(0x88);
                    // Bounds-check start_idx against argv's NULL terminator by walking 0..=start_idx.
                    self.asm.xor_r64_r64(Reg64::R10, Reg64::R10); // r10 = i = 0
                    let bnd_lbl = self.asm.pos();
                    self.asm.load_indexed_i64(Reg64::Rdi, Reg64::R8, Reg64::R10); // rdi = argv[i]
                    self.asm.test_r64_r64(Reg64::Rdi, Reg64::Rdi);
                    let jz_e3 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.cmp_r64_r64(Reg64::R10, Reg64::R9);
                    let je_found = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.add_r64_imm32(Reg64::R10, 1);
                    let jmp_bnd = self.asm.jmp_rel32_placeholder();
                    self.asm.patch_rel32(jmp_bnd, bnd_lbl);
                    let found_lbl = self.asm.pos();
                    self.asm.patch_rel32(je_found, found_lbl);
                    // rsi = &argv[start_idx], rdi = argv[start_idx] (already loaded & non-null)
                    self.asm.lea_r64_sib_disp(Reg64::Rsi, Reg64::R8, Reg64::R9, 3, 0);
                    // Scan rdx = rsi until [rdx] == 0, then rdx += 8 (envp)
                    self.asm.mov_r64_r64(Reg64::Rdx, Reg64::Rsi);
                    let scan_lbl = self.asm.pos();
                    self.asm.emit(&[0x4C, 0x8B, 0x12]); // mov r10, [rdx]
                    self.asm.test_r64_r64(Reg64::R10, Reg64::R10);
                    let jz_envp = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.add_r64_imm32(Reg64::Rdx, 8);
                    let jmp_scan = self.asm.jmp_rel32_placeholder();
                    self.asm.patch_rel32(jmp_scan, scan_lbl);
                    let envp_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_envp, envp_lbl);
                    self.asm.add_r64_imm32(Reg64::Rdx, 8);
                    self.asm.mov_r64_imm64(Reg64::Rax, 59); // SYS_execve
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(js_e2, err_lbl);
                    self.asm.patch_rel32(jz_e3, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(16);
                    return Ok(PolyType::I64);
                }
                // Wave T2-0: 16 Zero-Glibc Tier-2 POSIX / Workstation Linux x86-64 Syscalls.
                if matches!(
                    callee.as_str(),
                    "sys_sync" | "sys_getuid" | "sys_getgid" | "sys_geteuid" | "sys_getegid"
                ) && args.is_empty()
                {
                    let sysno: u64 = match callee.as_str() {
                        "sys_sync" => 162,
                        "sys_getuid" => 102,
                        "sys_getgid" => 104,
                        "sys_geteuid" => 107,
                        _ => 108,
                    };
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.mov_r64_imm64(Reg64::Rax, sysno);
                    self.asm.syscall();
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    return Ok(PolyType::I64);
                }
                if callee == "sys_getcwd" && args.len() == 2 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // buf -> [rsp+72]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // len -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x48, 0x8B, 0x7C, 0x24, 72]); // rdi = buf
                    self.asm.emit(&[0x48, 0x8B, 0x74, 0x24, 64]); // rsi = len
                    self.asm.test_r64_r64(Reg64::Rdi, Reg64::Rdi);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.cmp_r64_imm32(Reg64::Rsi, 0);
                    let jle_e2 = self.asm.jcc_rel32_placeholder(0x8E);
                    self.asm.mov_r64_imm64(Reg64::Rax, 79); // SYS_getcwd
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(jle_e2, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(16);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_statfs_cstr" && args.len() == 2 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // path -> [rsp+72]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // buf -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x48, 0x8B, 0x7C, 0x24, 72]); // rdi = path
                    self.asm.emit(&[0x48, 0x8B, 0x74, 0x24, 64]); // rsi = buf
                    self.asm.test_r64_r64(Reg64::Rdi, Reg64::Rdi);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    let jz_e2 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.mov_r64_imm64(Reg64::Rax, 137); // SYS_statfs
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(jz_e2, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(16);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_readlink_cstr" && args.len() == 3 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // path -> [rsp+80]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // buf -> [rsp+72]
                    let t2 = self.compile_expr(&args[2])?;
                    if t2.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // len -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x48, 0x8B, 0x74, 0x24, 80]); // rsi = path
                    self.asm.emit(&[0x48, 0x8B, 0x54, 0x24, 72]); // rdx = buf
                    self.asm.emit(&[0x4C, 0x8B, 0x54, 0x24, 64]); // r10 = len
                    self.asm.test_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::Rdx, Reg64::Rdx);
                    let jz_e2 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.cmp_r64_imm32(Reg64::R10, 0);
                    let jle_e3 = self.asm.jcc_rel32_placeholder(0x8E);
                    self.asm.mov_r64_imm64(Reg64::Rdi, -100i64 as u64); // AT_FDCWD
                    self.asm.mov_r64_imm64(Reg64::Rax, 267); // SYS_readlinkat
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(jz_e2, err_lbl);
                    self.asm.patch_rel32(jle_e3, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(24);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_uname" && args.len() == 1 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // buf -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x48, 0x8B, 0x7C, 0x24, 64]); // rdi = buf
                    self.asm.test_r64_r64(Reg64::Rdi, Reg64::Rdi);
                    let jz_err = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.mov_r64_imm64(Reg64::Rax, 63); // SYS_uname
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_err, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(8);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_utimensat_now" && args.len() == 1 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // path -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x48, 0x8B, 0x74, 0x24, 64]); // rsi = path
                    self.asm.test_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    let jz_err = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.mov_r64_imm64(Reg64::Rdi, -100i64 as u64); // AT_FDCWD
                    self.asm.xor_r64_r64(Reg64::Rdx, Reg64::Rdx); // times = NULL (now)
                    self.asm.xor_r64_r64(Reg64::R10, Reg64::R10); // flags = 0
                    self.asm.mov_r64_imm64(Reg64::Rax, 280); // SYS_utimensat
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_err, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(8);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_setpriority" && args.len() == 1 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // prio -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.xor_r64_r64(Reg64::Rdi, Reg64::Rdi); // PRIO_PROCESS = 0
                    self.asm.xor_r64_r64(Reg64::Rsi, Reg64::Rsi); // who = 0 (self)
                    self.asm.emit(&[0x48, 0x8B, 0x54, 0x24, 64]); // rdx = prio
                    self.asm.mov_r64_imm64(Reg64::Rax, 141); // SYS_setpriority
                    self.asm.syscall();
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(8);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_clock_realtime_sec" && args.is_empty() {
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.xor_r64_r64(Reg64::R8, Reg64::R8);
                    self.asm.push_r64(Reg64::R8); // tv_nsec
                    self.asm.push_r64(Reg64::R8); // tv_sec at [rsp]
                    self.asm.xor_r64_r64(Reg64::Rdi, Reg64::Rdi); // CLOCK_REALTIME = 0
                    self.asm.mov_r64_r64(Reg64::Rsi, Reg64::Rsp);
                    self.asm.mov_r64_imm64(Reg64::Rax, 228); // SYS_clock_gettime
                    self.asm.syscall();
                    self.asm.test_r64_r64(Reg64::Rax, Reg64::Rax);
                    let jnz_err = self.asm.jcc_rel32_placeholder(0x85);
                    self.asm.emit(&[0x48, 0x8B, 0x04, 0x24]); // mov rax, [rsp] (tv_sec)
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jnz_err, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    self.asm.add_rsp_imm8(16);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    return Ok(PolyType::I64);
                }
                if callee == "sys_ignore_sighup" && args.is_empty() {
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.xor_r64_r64(Reg64::R8, Reg64::R8);
                    self.asm.mov_r64_imm64(Reg64::R9, 1); // SIG_IGN = 1
                    self.asm.push_r64(Reg64::R8); // sa_mask
                    self.asm.push_r64(Reg64::R8); // sa_restorer
                    self.asm.push_r64(Reg64::R8); // sa_flags
                    self.asm.push_r64(Reg64::R9); // sa_handler at [rsp]
                    self.asm.mov_r64_imm64(Reg64::Rdi, 1); // SIGHUP = 1
                    self.asm.mov_r64_r64(Reg64::Rsi, Reg64::Rsp);
                    self.asm.xor_r64_r64(Reg64::Rdx, Reg64::Rdx); // oldact = NULL
                    self.asm.mov_r64_imm64(Reg64::R10, 8); // sigsetsize = 8
                    self.asm.mov_r64_imm64(Reg64::Rax, 13); // SYS_rt_sigaction
                    self.asm.syscall();
                    self.asm.add_rsp_imm8(32);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    return Ok(PolyType::I64);
                }
                if callee == "sys_rmdir_argv" && args.len() == 2 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // argv -> [rsp+72]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // idx -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 72]); // r8 = argv
                    self.asm.emit(&[0x4C, 0x8B, 0x4C, 0x24, 64]); // r9 = idx
                    self.asm.test_r64_r64(Reg64::R8, Reg64::R8);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::R9, Reg64::R9);
                    let js_e2 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.xor_r64_r64(Reg64::R10, Reg64::R10);
                    let lp = self.asm.pos();
                    self.asm.load_indexed_i64(Reg64::Rsi, Reg64::R8, Reg64::R10);
                    self.asm.test_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    let jz_e3 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.cmp_r64_r64(Reg64::R10, Reg64::R9);
                    let je_ok = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.add_r64_imm32(Reg64::R10, 1);
                    let jmp_lp = self.asm.jmp_rel32_placeholder();
                    self.asm.patch_rel32(jmp_lp, lp);
                    let ok_lbl = self.asm.pos();
                    self.asm.patch_rel32(je_ok, ok_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rdi, -100i64 as u64); // AT_FDCWD
                    self.asm.mov_r64_imm64(Reg64::Rdx, 0x200); // AT_REMOVEDIR
                    self.asm.mov_r64_imm64(Reg64::Rax, 263); // SYS_unlinkat
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(js_e2, err_lbl);
                    self.asm.patch_rel32(jz_e3, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(16);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_truncate_argv" && args.len() == 3 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // argv -> [rsp+80]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // idx -> [rsp+72]
                    let t2 = self.compile_expr(&args[2])?;
                    if t2.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // len -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 80]); // r8 = argv
                    self.asm.emit(&[0x4C, 0x8B, 0x4C, 0x24, 72]); // r9 = idx
                    self.asm.emit(&[0x48, 0x8B, 0x74, 0x24, 64]); // rsi = len
                    self.asm.test_r64_r64(Reg64::R8, Reg64::R8);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::R9, Reg64::R9);
                    let js_e2 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.test_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    let js_e3 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.xor_r64_r64(Reg64::R10, Reg64::R10);
                    let lp = self.asm.pos();
                    self.asm.load_indexed_i64(Reg64::Rdi, Reg64::R8, Reg64::R10);
                    self.asm.test_r64_r64(Reg64::Rdi, Reg64::Rdi);
                    let jz_e4 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.cmp_r64_r64(Reg64::R10, Reg64::R9);
                    let je_ok = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.add_r64_imm32(Reg64::R10, 1);
                    let jmp_lp = self.asm.jmp_rel32_placeholder();
                    self.asm.patch_rel32(jmp_lp, lp);
                    let ok_lbl = self.asm.pos();
                    self.asm.patch_rel32(je_ok, ok_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, 76); // SYS_truncate
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(js_e2, err_lbl);
                    self.asm.patch_rel32(js_e3, err_lbl);
                    self.asm.patch_rel32(jz_e4, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(24);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_link_argv" && args.len() == 3 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // argv -> [rsp+80]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // old_idx -> [rsp+72]
                    let t2 = self.compile_expr(&args[2])?;
                    if t2.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // new_idx -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 80]); // r8 = argv
                    self.asm.emit(&[0x4C, 0x8B, 0x4C, 0x24, 72]); // r9 = old_idx
                    self.asm.emit(&[0x4C, 0x8B, 0x54, 0x24, 64]); // r10 = new_idx
                    self.asm.test_r64_r64(Reg64::R8, Reg64::R8);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::R9, Reg64::R9);
                    let js_e2 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.test_r64_r64(Reg64::R10, Reg64::R10);
                    let js_e3 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.xor_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let lp1 = self.asm.pos();
                    self.asm.load_indexed_i64(Reg64::Rsi, Reg64::R8, Reg64::Rcx);
                    self.asm.test_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    let jz_e4 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.cmp_r64_r64(Reg64::Rcx, Reg64::R9);
                    let je_ok1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.add_r64_imm32(Reg64::Rcx, 1);
                    let jmp_lp1 = self.asm.jmp_rel32_placeholder();
                    self.asm.patch_rel32(jmp_lp1, lp1);
                    let ok1_lbl = self.asm.pos();
                    self.asm.patch_rel32(je_ok1, ok1_lbl);
                    self.asm.xor_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let lp2 = self.asm.pos();
                    self.asm.load_indexed_i64(Reg64::R11, Reg64::R8, Reg64::Rcx);
                    self.asm.test_r64_r64(Reg64::R11, Reg64::R11);
                    let jz_e5 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.cmp_r64_r64(Reg64::Rcx, Reg64::R10);
                    let je_ok2 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.add_r64_imm32(Reg64::Rcx, 1);
                    let jmp_lp2 = self.asm.jmp_rel32_placeholder();
                    self.asm.patch_rel32(jmp_lp2, lp2);
                    let ok2_lbl = self.asm.pos();
                    self.asm.patch_rel32(je_ok2, ok2_lbl);
                    self.asm.mov_r64_r64(Reg64::R10, Reg64::R11); // newpath
                    self.asm.mov_r64_imm64(Reg64::Rdi, -100i64 as u64); // AT_FDCWD
                    self.asm.mov_r64_imm64(Reg64::Rdx, -100i64 as u64); // AT_FDCWD
                    self.asm.xor_r64_r64(Reg64::R8, Reg64::R8); // flags = 0
                    self.asm.mov_r64_imm64(Reg64::Rax, 265); // SYS_linkat
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(js_e2, err_lbl);
                    self.asm.patch_rel32(js_e3, err_lbl);
                    self.asm.patch_rel32(jz_e4, err_lbl);
                    self.asm.patch_rel32(jz_e5, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(24);
                    return Ok(PolyType::I64);
                }
                if (callee == "sys_chown_argv" || callee == "sys_mknod_argv") && args.len() == 4 {
                    let is_chown = callee == "sys_chown_argv";
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // argv -> [rsp+88]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // idx -> [rsp+80]
                    let t2 = self.compile_expr(&args[2])?;
                    if t2.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // uid or mode -> [rsp+72]
                    let t3 = self.compile_expr(&args[3])?;
                    if t3.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // gid or dev -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x4C, 0x8B, 0x44, 0x24, 88]); // r8 = argv
                    self.asm.emit(&[0x4C, 0x8B, 0x4C, 0x24, 80]); // r9 = idx
                    self.asm.emit(&[0x48, 0x8B, 0x54, 0x24, 72]); // rdx = uid/mode
                    self.asm.emit(&[0x4C, 0x8B, 0x54, 0x24, 64]); // r10 = gid/dev
                    self.asm.test_r64_r64(Reg64::R8, Reg64::R8);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::R9, Reg64::R9);
                    let js_e2 = self.asm.jcc_rel32_placeholder(0x88);
                    self.asm.xor_r64_r64(Reg64::Rcx, Reg64::Rcx);
                    let lp = self.asm.pos();
                    self.asm.load_indexed_i64(Reg64::Rsi, Reg64::R8, Reg64::Rcx);
                    self.asm.test_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    let jz_e3 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.cmp_r64_r64(Reg64::Rcx, Reg64::R9);
                    let je_ok = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.add_r64_imm32(Reg64::Rcx, 1);
                    let jmp_lp = self.asm.jmp_rel32_placeholder();
                    self.asm.patch_rel32(jmp_lp, lp);
                    let ok_lbl = self.asm.pos();
                    self.asm.patch_rel32(je_ok, ok_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rdi, -100i64 as u64); // AT_FDCWD
                    if is_chown {
                        self.asm.xor_r64_r64(Reg64::R8, Reg64::R8); // flags = 0
                        self.asm.mov_r64_imm64(Reg64::Rax, 260); // SYS_fchownat
                    } else {
                        self.asm.mov_r64_imm64(Reg64::Rax, 259); // SYS_mknodat
                    }
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(js_e2, err_lbl);
                    self.asm.patch_rel32(jz_e3, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(32);
                    return Ok(PolyType::I64);
                }
                if callee == "sys_execve_vec" && args.len() == 3 {
                    let t0 = self.compile_expr(&args[0])?;
                    if t0.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // path_cstr -> [rsp+80]
                    let t1 = self.compile_expr(&args[1])?;
                    if t1.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // argv_ptr -> [rsp+72]
                    let t2 = self.compile_expr(&args[2])?;
                    if t2.is_float() { self.asm.cvttsd2si_rax_xmm0(); }
                    self.asm.push_r64(Reg64::Rax); // orig_argv -> [rsp+64]
                    for r in [Reg64::R11, Reg64::Rcx, Reg64::Rdi, Reg64::Rsi, Reg64::Rdx, Reg64::R8, Reg64::R9, Reg64::R10] {
                        self.asm.push_r64(r);
                    }
                    self.asm.emit(&[0x48, 0x8B, 0x7C, 0x24, 80]); // rdi = path_cstr
                    self.asm.emit(&[0x48, 0x8B, 0x74, 0x24, 72]); // rsi = argv_ptr
                    self.asm.emit(&[0x48, 0x8B, 0x54, 0x24, 64]); // rdx = orig_argv
                    self.asm.test_r64_r64(Reg64::Rdi, Reg64::Rdi);
                    let jz_e1 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::Rsi, Reg64::Rsi);
                    let jz_e2 = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.test_r64_r64(Reg64::Rdx, Reg64::Rdx);
                    let jz_e3 = self.asm.jcc_rel32_placeholder(0x84);
                    let scan_lbl = self.asm.pos();
                    self.asm.emit(&[0x4C, 0x8B, 0x12]); // mov r10, [rdx]
                    self.asm.test_r64_r64(Reg64::R10, Reg64::R10);
                    let jz_envp = self.asm.jcc_rel32_placeholder(0x84);
                    self.asm.add_r64_imm32(Reg64::Rdx, 8);
                    let jmp_scan = self.asm.jmp_rel32_placeholder();
                    self.asm.patch_rel32(jmp_scan, scan_lbl);
                    let envp_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_envp, envp_lbl);
                    self.asm.add_r64_imm32(Reg64::Rdx, 8);
                    self.asm.mov_r64_imm64(Reg64::Rax, 59); // SYS_execve
                    self.asm.syscall();
                    let jmp_done = self.asm.jmp_rel32_placeholder();
                    let err_lbl = self.asm.pos();
                    self.asm.patch_rel32(jz_e1, err_lbl);
                    self.asm.patch_rel32(jz_e2, err_lbl);
                    self.asm.patch_rel32(jz_e3, err_lbl);
                    self.asm.mov_r64_imm64(Reg64::Rax, -1i64 as u64);
                    let done_lbl = self.asm.pos();
                    self.asm.patch_rel32(jmp_done, done_lbl);
                    for r in [Reg64::R10, Reg64::R9, Reg64::R8, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi, Reg64::Rcx, Reg64::R11] {
                        self.asm.pop_r64(r);
                    }
                    self.asm.add_rsp_imm8(24);
                    return Ok(PolyType::I64);
                }

                let (param_tys, ret_ty) = self
                    .fn_sigs
                    .get(callee)
                    .cloned()
                    .ok_or_else(|| {
                        PolyglotError::CodegenError(format!(
                            "zero-legacy x86_64 backend: unresolved callee '{callee}'"
                        ))
                    })?;
                if args.len() != param_tys.len() {
                    return Err(PolyglotError::CodegenError(format!(
                        "call to '{callee}' expected {} args, got {}",
                        param_tys.len(),
                        args.len()
                    )));
                }

                // Pass 2: Zero-spill fast path for 0-arg and 1-arg calls (huge win on recursive `fib(n-1)`!)
                if args.len() == 1 {
                    let got = self.compile_expr(&args[0])?;
                    let pty = param_tys[0];
                    if pty.is_float() {
                        if !got.is_float() {
                            self.asm.cvtsi2sd_xmm0_rax();
                        }
                        if pty == PolyType::F32 {
                            self.asm.cvtsd2ss_xmm0();
                        }
                    } else {
                        if got.is_float() {
                            self.asm.cvttsd2si_rax_xmm0();
                        }
                        self.asm.mov_r64_r64(Reg64::Rdi, Reg64::Rax);
                    }
                } else if !args.is_empty() {
                    // Pass 4: Zero-spill direct multi-arg integer call fast path (2..=6 I64/ptr args).
                    // Because every source register is callee-saved, writing directly to ARG_INT_REGS[0..6]
                    // can never clobber any subsequent argument's source register.
                    let direct_int_ok = args.len() <= 6
                        && param_tys
                            .iter()
                            .all(|t| !t.is_float() && !matches!(t, PolyType::I32 | PolyType::U32))
                        && args.iter().all(|a| match a {
                            Expr::IntLit { .. } => true,
                            Expr::Var { .. } => self
                                .local_int_reg(a)
                                .map_or(false, is_callee_saved),
                            Expr::BinOp { op, lhs, rhs } => {
                                matches!(
                                    op,
                                    BinOp::Add
                                        | BinOp::Sub
                                        | BinOp::BitAnd
                                        | BinOp::BitOr
                                        | BinOp::BitXor
                                ) && self.local_int_reg(lhs).map_or(false, is_callee_saved)
                                    && matches!(rhs.as_ref(), Expr::IntLit { value: k } if i32::try_from(*k).is_ok())
                            }
                            _ => false,
                        });
                    if direct_int_ok {
                        for (i, arg) in args.iter().enumerate() {
                            let dst = ARG_INT_REGS[i];
                            match arg {
                                Expr::IntLit { value } => {
                                    self.asm.mov_r64_imm64(dst, *value as u64);
                                }
                                Expr::Var { .. } => {
                                    let src = self.local_int_reg(arg).unwrap();
                                    self.asm.mov_r64_r64(dst, src);
                                }
                                Expr::BinOp { op, lhs, rhs } => {
                                    let src = self.local_int_reg(lhs).unwrap();
                                    let Expr::IntLit { value: k } = rhs.as_ref() else {
                                        unreachable!()
                                    };
                                    let k32 = *k as i32;
                                    match op {
                                        BinOp::Add => self.asm.lea_r64_base_disp(dst, src, k32),
                                        BinOp::Sub => {
                                            if let Some(neg) = k32.checked_neg() {
                                                self.asm.lea_r64_base_disp(dst, src, neg);
                                            } else {
                                                self.asm.mov_r64_r64(dst, src);
                                                self.asm.sub_r64_imm32(dst, k32);
                                            }
                                        }
                                        BinOp::BitAnd => {
                                            self.asm.mov_r64_r64(dst, src);
                                            self.asm.alu_r64_imm32(4, dst, k32);
                                        }
                                        BinOp::BitOr => {
                                            self.asm.mov_r64_r64(dst, src);
                                            self.asm.alu_r64_imm32(1, dst, k32);
                                        }
                                        BinOp::BitXor => {
                                            self.asm.mov_r64_r64(dst, src);
                                            self.asm.alu_r64_imm32(6, dst, k32);
                                        }
                                        _ => unreachable!(),
                                    }
                                }
                                _ => unreachable!(),
                            }
                        }
                    } else {
                    let mut arg_slots: Vec<(i32, PolyType)> = Vec::with_capacity(args.len());
                    for (arg, &pty) in args.iter().zip(param_tys.iter()) {
                        let got = self.compile_expr(arg)?;
                        let slot = self.alloc_temp_slot();
                        self.coerce_and_store(LocalLoc::Stack(slot), got, pty);
                        arg_slots.push((slot, pty));
                    }
                    let mut int_idx = 0usize;
                    let mut flt_idx = 0usize;
                    for &(slot, pty) in &arg_slots {
                        if pty.is_float() {
                            if flt_idx >= 8 {
                                return Err(PolyglotError::CodegenError(
                                    "zero-legacy x86_64 call supports up to 8 float args".into(),
                                ));
                            }
                            self.asm.load_rbp_xmm(flt_idx as u8, slot);
                            if pty == PolyType::F32 {
                                let r = flt_idx as u8;
                                self.asm.emit(&[0xF2, 0x0F, 0x5A, 0xC0 | (r << 3) | r]);
                            }
                            flt_idx += 1;
                        } else {
                            if int_idx >= 6 {
                                return Err(PolyglotError::CodegenError(
                                    "zero-legacy x86_64 call supports up to 6 integer/ptr args"
                                        .into(),
                                ));
                            }
                            self.asm.load_rbp_r64(ARG_INT_REGS[int_idx], slot);
                            int_idx += 1;
                        }
                    }
                    for &(slot, _) in arg_slots.iter().rev() {
                        self.free_temp_slot(slot);
                    }
                    }
                }

                let patch = self.asm.call_rel32_placeholder();
                self.local_call_patches.push((patch, callee.clone()));
                if ret_ty == PolyType::F32 {
                    self.asm.cvtss2sd_xmm0();
                    return Ok(PolyType::F64);
                }
                Ok(ret_ty)
            }
            other => Err(PolyglotError::CodegenError(format!(
                "zero-legacy x86_64 backend does not yet support expression {other:?}"
            ))),
        }
    }

    fn emit_indexed_load(&mut self, base_ty: PolyType, base: Reg64, idx: Reg64) -> Result<PolyType> {
        match base_ty {
            PolyType::PtrI64 => {
                self.asm.load_indexed_i64(Reg64::Rax, base, idx);
                Ok(PolyType::I64)
            }
            PolyType::PtrI32 => {
                self.asm.load_indexed_i32(Reg64::Rax, base, idx);
                Ok(PolyType::I64)
            }
            PolyType::PtrU8 => {
                self.asm.load_indexed_u8(Reg64::Rax, base, idx);
                Ok(PolyType::I64)
            }
            PolyType::PtrF64 => {
                self.asm.load_indexed_f64(0, base, idx);
                Ok(PolyType::F64)
            }
            PolyType::PtrF32 => {
                self.asm.load_indexed_f32(0, base, idx);
                self.asm.cvtss2sd_xmm0();
                Ok(PolyType::F64)
            }
            other => Err(PolyglotError::CodegenError(format!(
                "zero-legacy x86_64 backend cannot index {other:?}"
            ))),
        }
    }

    fn emit_float_binop_xmm0_xmm(&mut self, op: BinOp, rhs_xmm: u8) -> Result<PolyType> {
        match op {
            BinOp::Add => {
                self.asm.addsd_xmm(0, rhs_xmm);
                Ok(PolyType::F64)
            }
            BinOp::Sub => {
                self.asm.subsd_xmm(0, rhs_xmm);
                Ok(PolyType::F64)
            }
            BinOp::Mul => {
                self.asm.mulsd_xmm(0, rhs_xmm);
                Ok(PolyType::F64)
            }
            BinOp::Div => {
                self.asm.divsd_xmm(0, rhs_xmm);
                Ok(PolyType::F64)
            }
            BinOp::Eq => {
                self.asm.ucomisd_xmm(0, rhs_xmm);
                self.asm.emit(&[0x0F, 0x94, 0xC0]); // sete al
                self.asm.emit(&[0x0F, 0x9B, 0xC2]); // setnp dl
                self.asm.emit(&[0x20, 0xD0]); // and al, dl
                self.asm.emit(&[0x48, 0x0F, 0xB6, 0xC0]); // movzx rax, al
                Ok(PolyType::Bool)
            }
            BinOp::Ne => {
                self.asm.ucomisd_xmm(0, rhs_xmm);
                self.asm.emit(&[0x0F, 0x95, 0xC0]); // setne al
                self.asm.emit(&[0x0F, 0x9A, 0xC2]); // setp dl
                self.asm.emit(&[0x08, 0xD0]); // or al, dl
                self.asm.emit(&[0x48, 0x0F, 0xB6, 0xC0]); // movzx rax, al
                Ok(PolyType::Bool)
            }
            BinOp::Lt => {
                self.asm.ucomisd_xmm(rhs_xmm, 0);
                self.asm.emit(&[0x0F, 0x97, 0xC0, 0x48, 0x0F, 0xB6, 0xC0]);
                Ok(PolyType::Bool)
            }
            BinOp::Le => {
                self.asm.ucomisd_xmm(rhs_xmm, 0);
                self.asm.emit(&[0x0F, 0x93, 0xC0, 0x48, 0x0F, 0xB6, 0xC0]);
                Ok(PolyType::Bool)
            }
            BinOp::Gt => {
                self.asm.ucomisd_xmm(0, rhs_xmm);
                self.asm.emit(&[0x0F, 0x97, 0xC0, 0x48, 0x0F, 0xB6, 0xC0]);
                Ok(PolyType::Bool)
            }
            BinOp::Ge => {
                self.asm.ucomisd_xmm(0, rhs_xmm);
                self.asm.emit(&[0x0F, 0x93, 0xC0, 0x48, 0x0F, 0xB6, 0xC0]);
                Ok(PolyType::Bool)
            }
            other => Err(PolyglotError::CodegenError(format!(
                "unsupported float binary op {other:?}"
            ))),
        }
    }

    fn emit_int_binop_rax_rcx(&mut self, op: BinOp) -> Result<PolyType> {
        match op {
            BinOp::Add => {
                self.asm.add_r64_r64(Reg64::Rax, Reg64::Rcx);
                Ok(PolyType::I64)
            }
            BinOp::Sub => {
                self.asm.sub_r64_r64(Reg64::Rax, Reg64::Rcx);
                Ok(PolyType::I64)
            }
            BinOp::Mul => {
                self.asm.imul_r64_r64(Reg64::Rax, Reg64::Rcx);
                Ok(PolyType::I64)
            }
            BinOp::Div => {
                self.asm.emit(&[0x48, 0x99, 0x48, 0xF7, 0xF9]); // cqo; idiv rcx
                Ok(PolyType::I64)
            }
            BinOp::Mod => {
                self.asm.emit(&[0x48, 0x99, 0x48, 0xF7, 0xF9]);
                self.asm.mov_r64_r64(Reg64::Rax, Reg64::Rdx);
                Ok(PolyType::I64)
            }
            BinOp::FloorDiv => {
                self.asm.emit(&[0x48, 0x99, 0x48, 0xF7, 0xF9]);
                self.asm.test_r64_r64(Reg64::Rdx, Reg64::Rdx);
                let jz_ok = self.asm.jcc_rel32_placeholder(0x84);
                self.asm.xor_r64_r64(Reg64::Rdx, Reg64::Rcx);
                self.asm.test_r64_r64(Reg64::Rdx, Reg64::Rdx);
                let jns_ok = self.asm.jcc_rel32_placeholder(0x89);
                self.asm.sub_r64_imm32(Reg64::Rax, 1);
                let done = self.asm.pos();
                self.asm.patch_rel32(jz_ok, done);
                self.asm.patch_rel32(jns_ok, done);
                Ok(PolyType::I64)
            }
            BinOp::PyMod => {
                self.asm.emit(&[0x48, 0x99, 0x48, 0xF7, 0xF9]);
                self.asm.mov_r64_r64(Reg64::Rax, Reg64::Rdx);
                self.asm.test_r64_r64(Reg64::Rax, Reg64::Rax);
                let jz_ok = self.asm.jcc_rel32_placeholder(0x84);
                self.asm.xor_r64_r64(Reg64::Rdx, Reg64::Rcx);
                self.asm.test_r64_r64(Reg64::Rdx, Reg64::Rdx);
                let jns_ok = self.asm.jcc_rel32_placeholder(0x89);
                self.asm.add_r64_r64(Reg64::Rax, Reg64::Rcx);
                let done = self.asm.pos();
                self.asm.patch_rel32(jz_ok, done);
                self.asm.patch_rel32(jns_ok, done);
                Ok(PolyType::I64)
            }
            BinOp::BitAnd => {
                self.asm.and_r64_r64(Reg64::Rax, Reg64::Rcx);
                Ok(PolyType::I64)
            }
            BinOp::BitOr => {
                self.asm.or_r64_r64(Reg64::Rax, Reg64::Rcx);
                Ok(PolyType::I64)
            }
            BinOp::BitXor => {
                self.asm.xor_r64_r64(Reg64::Rax, Reg64::Rcx);
                Ok(PolyType::I64)
            }
            BinOp::Shl => {
                self.asm.emit(&[0x48, 0xD3, 0xE0]);
                Ok(PolyType::I64)
            }
            BinOp::Shr => {
                self.asm.emit(&[0x48, 0xD3, 0xF8]);
                Ok(PolyType::I64)
            }
            BinOp::UShr => {
                self.asm.emit(&[0x48, 0xD3, 0xE8]);
                Ok(PolyType::I64)
            }
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                self.asm.cmp_r64_r64(Reg64::Rax, Reg64::Rcx);
                let cc = match op {
                    BinOp::Eq => 0x94,
                    BinOp::Ne => 0x95,
                    BinOp::Lt => 0x9C,
                    BinOp::Le => 0x9E,
                    BinOp::Gt => 0x9F,
                    BinOp::Ge => 0x9D,
                    _ => unreachable!(),
                };
                self.asm.emit(&[0x0F, cc, 0xC0, 0x48, 0x0F, 0xB6, 0xC0]);
                Ok(PolyType::Bool)
            }
            BinOp::And | BinOp::Or => unreachable!(),
        }
    }
}

/// Compile a `PolyModule` directly to x86_64 machine code with ZERO LLVM, ZERO clang, ZERO external tools.
pub fn compile_module_to_x86_64(module: &PolyModule) -> Result<NativeX86Artifact> {
    compile_module_to_x86_64_inner(module, true)
}

/// Wave B4 (Option D): Compile an unoptimized baseline `PolyModule` directly to x86_64 machine code
/// for hardware A-B-B-A self-optimization comparison against `compile_module_to_x86_64`.
pub fn compile_module_to_x86_64_unoptimized(module: &PolyModule) -> Result<NativeX86Artifact> {
    compile_module_to_x86_64_inner(module, false)
}

fn compile_module_to_x86_64_inner(module: &PolyModule, run_opt: bool) -> Result<NativeX86Artifact> {
    let t0 = Instant::now();
    let (opt_mod, opt_folds) = if run_opt {
        optimize_poly_module(module)
    } else {
        (module.clone(), 0)
    };

    let mut fn_sigs: HashMap<String, (Vec<PolyType>, PolyType)> = HashMap::new();
    let mut ret_types: HashMap<String, PolyType> = HashMap::new();
    for f in &opt_mod.functions {
        let ptys: Vec<PolyType> = f.params.iter().map(|p| p.ty).collect();
        fn_sigs.insert(f.name.clone(), (ptys, f.ret_type));
        ret_types.insert(f.name.clone(), f.ret_type);
    }

    let mut asm = X86Asm::default();
    let mut symbols: HashMap<String, usize> = HashMap::new();
    let mut call_patches: Vec<(usize, String)> = Vec::new();
    let mut total_regs_allocated = 0usize;

    for f in &opt_mod.functions {
        while asm.pos() % 16 != 0 {
            asm.emit(&[0x90]);
        }
        let start_off = asm.pos();
        symbols.insert(f.name.clone(), start_off);
        let (reg_plan, is_leaf) = plan_register_allocations(f, &fn_sigs);
        total_regs_allocated += reg_plan.len();
        let mut fc = FnCompiler {
            asm: X86Asm::default(),
            fn_sigs: &fn_sigs,
            local_call_patches: Vec::new(),
            return_patches: Vec::new(),
            reg_plan,
            locals: HashMap::new(),
            next_slot: 0,
            free_temp_slots: Vec::new(),
            has_stack_args: false,
            is_leaf,
            scratch_save_used: false,
            barrett_divisors: HashMap::new(),
            hoisted_f64_consts: HashMap::new(),
            loops: Vec::new(),
            ret_type: f.ret_type,
        };
        fc.compile_fn_into(f, &mut asm, &mut call_patches)?;
    }

    for (patch_at, callee) in call_patches {
        let target = *symbols.get(&callee).ok_or_else(|| {
            PolyglotError::CodegenError(format!(
                "zero-legacy x86_64 link error: missing symbol '{callee}'"
            ))
        })?;
        asm.patch_rel32(patch_at, target);
    }

    let code_sha256 = hex::encode(Sha256::digest(&asm.buf));
    Ok(NativeX86Artifact {
        module_name: module.name.clone(),
        code: asm.buf,
        symbols,
        ret_types,
        code_sha256,
        compile_us: t0.elapsed().as_micros() as u64,
        opt_folds,
        regs_allocated: total_regs_allocated,
        external_tools_invoked: Vec::new(),
    })
}

/// W^X-safe in-memory native x86_64 JIT executable buffer (ZERO subprocesses, ZERO temp files).
pub struct NativeJitModule {
    ptr: *mut u8,
    len: usize,
    symbols: HashMap<String, usize>,
}

impl NativeJitModule {
    /// Map compiled x86_64 machine code into W^X executable memory (`RW -> RX`).
    pub fn from_artifact(art: &NativeX86Artifact) -> Result<Self> {
        if !cfg!(target_arch = "x86_64") {
            return Err(PolyglotError::CodegenError(
                "NativeJitModule requires an x86_64 host".into(),
            ));
        }
        let page = 4096usize;
        let len = art.code.len().max(1).div_ceil(page) * page;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(PolyglotError::CodegenError(
                "mmap(PROT_READ|PROT_WRITE) failed for NativeJitModule".into(),
            ));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(art.code.as_ptr(), ptr as *mut u8, art.code.len());
            if libc::mprotect(ptr, len, libc::PROT_READ | libc::PROT_EXEC) != 0 {
                libc::munmap(ptr, len);
                return Err(PolyglotError::CodegenError(
                    "mprotect(PROT_READ|PROT_EXEC) failed for NativeJitModule".into(),
                ));
            }
        }
        Ok(Self {
            ptr: ptr as *mut u8,
            len,
            symbols: art.symbols.clone(),
        })
    }

    pub fn symbol_ptr(&self, name: &str) -> Result<*const u8> {
        let off = *self.symbols.get(name).ok_or_else(|| {
            PolyglotError::CodegenError(format!("symbol '{name}' not found in NativeJitModule"))
        })?;
        if off >= self.len {
            return Err(PolyglotError::CodegenError(format!(
                "symbol '{name}' offset {off} out of bounds (len={})",
                self.len
            )));
        }
        Ok(unsafe { self.ptr.add(off) })
    }

    /// # Safety
    /// Caller must match the compiled function's System V AMD64 signature `F`.
    pub unsafe fn get_fn<F: Copy>(&self, name: &str) -> Result<F> {
        let p = self.symbol_ptr(name)?;
        Ok(std::mem::transmute_copy(&p))
    }
}

impl Drop for NativeJitModule {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

mod hex {
    pub fn encode(bytes: impl AsRef<[u8]>) -> String {
        const LUT: &[u8; 16] = b"0123456789abcdef";
        let bs = bytes.as_ref();
        let mut s = String::with_capacity(bs.len() * 2);
        for &b in bs {
            s.push(LUT[(b >> 4) as usize] as char);
            s.push(LUT[(b & 0x0F) as usize] as char);
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend_python::parse_python;
    use crate::frontend_ts::parse_typescript;

    #[test]
    fn test_zero_llvm_python_fib_and_dot_product_jit() {
        let py = r#"
def fib(n: int) -> int:
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)

def dot_f64(a: list[float], b: list[float], n: int) -> float:
    acc: float = 0.0
    for i in range(n):
        acc = acc + a[i] * b[i]
    return acc
"#;
        let m = parse_python("py_zero_test", py).expect("parse python");
        let art = compile_module_to_x86_64(&m).expect("compile zero-llvm x86_64");
        assert!(art.external_tools_invoked.is_empty());
        assert!(art.regs_allocated >= 2, "expected linear-scan regalloc to promote hot vars, got {}", art.regs_allocated);
        let jit = NativeJitModule::from_artifact(&art).expect("jit map");

        unsafe {
            let fib: extern "C" fn(i64) -> i64 = jit.get_fn("fib").unwrap();
            assert_eq!(fib(0), 0);
            assert_eq!(fib(1), 1);
            assert_eq!(fib(10), 55);
            assert_eq!(fib(20), 6765);

            let dot: extern "C" fn(*const f64, *const f64, i64) -> f64 =
                jit.get_fn("dot_f64").unwrap();
            let a = [1.5f64, -2.0, 4.25, 8.0];
            let b = [2.0f64, 3.5, 4.0, 0.5];
            let got = dot(a.as_ptr(), b.as_ptr(), 4);
            let want = 1.5 * 2.0 + (-2.0) * 3.5 + 4.25 * 4.0 + 8.0 * 0.5;
            assert!((got - want).abs() < 1e-12, "got={got} want={want}");
        }
    }

    #[test]
    fn test_zero_llvm_ts_sum_and_const_fold() {
        let ts = r#"
export function weightedSum(n: number): number {
    let total: number = 0;
    const scale: number = 2 * 4;
    for (let i: number = 0; i < n; i = i + 1) {
        total = total + i * 2 + i * scale;
    }
    return total;
}
"#;
        let m = parse_typescript("ts_zero_test", ts).expect("parse ts");
        let art = compile_module_to_x86_64(&m).expect("compile ts zero-llvm");
        assert!(art.opt_folds >= 1, "expected constant folding/strength reduction");
        let jit = NativeJitModule::from_artifact(&art).expect("jit map");
        unsafe {
            let f: extern "C" fn(f64) -> f64 = jit.get_fn("weightedSum").unwrap();
            // sum(i=0..99) * (2 + 8) = 4950 * 10 = 49500.0 (verifies float `i * 2` is NOT rewritten to int Shl!)
            let got = f(100.0);
            assert!((got - 49500.0).abs() < 1e-9, "got={got} want=49500.0");
        }
    }

    #[test]
    fn test_zero_llvm_f32_call_abi_and_nan_comparisons() {
        use crate::ir::{Param, PolyFunction, SourceLang};
        let mut m = PolyModule::new("f32_nan_test");
        m.functions.push(PolyFunction {
            name: "add_f32".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("a", PolyType::F32), Param::new("b", PolyType::F32)],
            ret_type: PolyType::F32,
            noalias: true,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::bin(BinOp::Add, Expr::var("a"), Expr::var("b"))),
            }],
        });
        m.functions.push(PolyFunction {
            name: "call_add_f32".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("x", PolyType::F64)],
            ret_type: PolyType::F64,
            noalias: true,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::Call {
                    callee: "add_f32".into(),
                    args: vec![Expr::var("x"), Expr::float(1.5)],
                }),
            }],
        });
        m.functions.push(PolyFunction {
            name: "nan_eq".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("x", PolyType::F64)],
            ret_type: PolyType::I64,
            noalias: true,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::bin(BinOp::Eq, Expr::var("x"), Expr::var("x"))),
            }],
        });
        m.functions.push(PolyFunction {
            name: "nan_lt".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("x", PolyType::F64)],
            ret_type: PolyType::I64,
            noalias: true,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::bin(BinOp::Lt, Expr::var("x"), Expr::float(1.0))),
            }],
        });
        let art = compile_module_to_x86_64(&m).expect("compile f32+nan");
        let jit = NativeJitModule::from_artifact(&art).unwrap();
        unsafe {
            let call_add: extern "C" fn(f64) -> f64 = jit.get_fn("call_add_f32").unwrap();
            assert!((call_add(2.25) - 3.75).abs() < 1e-6);
            let nan_eq: extern "C" fn(f64) -> i64 = jit.get_fn("nan_eq").unwrap();
            let nan_lt: extern "C" fn(f64) -> i64 = jit.get_fn("nan_lt").unwrap();
            assert_eq!(nan_eq(f64::NAN), 0);
            assert_eq!(nan_eq(2.0), 1);
            assert_eq!(nan_lt(f64::NAN), 0);
            assert_eq!(nan_lt(0.5), 1);
        }
    }

    #[test]
    fn test_zero_llvm_pow2_div_mod_strength_reduction_signed_exact() {
        use crate::ir::{Param, PolyFunction, SourceLang};
        let mut m = PolyModule::new("pow2_exact");
        let mk = |name: &str, op: BinOp, k: i64| PolyFunction {
            name: name.into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("x", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: true,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::bin(op, Expr::var("x"), Expr::int(k))),
            }],
        };
        m.functions.push(mk("c_div2", BinOp::Div, 2));
        m.functions.push(mk("c_mod2", BinOp::Mod, 2));
        m.functions.push(mk("c_div8", BinOp::Div, 8));
        m.functions.push(mk("c_mod8", BinOp::Mod, 8));
        m.functions.push(mk("py_fdiv2", BinOp::FloorDiv, 2));
        m.functions.push(mk("py_mod2", BinOp::PyMod, 2));
        m.functions.push(mk("py_fdiv8", BinOp::FloorDiv, 8));
        m.functions.push(mk("py_mod8", BinOp::PyMod, 8));
        let art = compile_module_to_x86_64(&m).expect("compile pow2");
        let jit = NativeJitModule::from_artifact(&art).unwrap();
        unsafe {
            let c_div2: extern "C" fn(i64) -> i64 = jit.get_fn("c_div2").unwrap();
            let c_mod2: extern "C" fn(i64) -> i64 = jit.get_fn("c_mod2").unwrap();
            let c_div8: extern "C" fn(i64) -> i64 = jit.get_fn("c_div8").unwrap();
            let c_mod8: extern "C" fn(i64) -> i64 = jit.get_fn("c_mod8").unwrap();
            let py_fdiv2: extern "C" fn(i64) -> i64 = jit.get_fn("py_fdiv2").unwrap();
            let py_mod2: extern "C" fn(i64) -> i64 = jit.get_fn("py_mod2").unwrap();
            let py_fdiv8: extern "C" fn(i64) -> i64 = jit.get_fn("py_fdiv8").unwrap();
            let py_mod8: extern "C" fn(i64) -> i64 = jit.get_fn("py_mod8").unwrap();
            for x in [0i64, 1, -1, 2, -2, 3, -3, 7, -7, 8, -8, 15, -15, 1023, -1023, i64::MAX, i64::MIN] {
                assert_eq!(c_div2(x), x / 2, "c_div2({x})");
                assert_eq!(c_mod2(x), x % 2, "c_mod2({x})");
                assert_eq!(c_div8(x), x / 8, "c_div8({x})");
                assert_eq!(c_mod8(x), x % 8, "c_mod8({x})");
                assert_eq!(py_fdiv2(x), x.div_euclid(2), "py_fdiv2({x})");
                assert_eq!(py_mod2(x), x.rem_euclid(2), "py_mod2({x})");
                assert_eq!(py_fdiv8(x), x.div_euclid(8), "py_fdiv8({x})");
                assert_eq!(py_mod8(x), x.rem_euclid(8), "py_mod8({x})");
            }
        }
    }

    #[test]
    fn test_debug_mod3_direct() {
        // Diagnostic: print the register plan to see what register `i` gets.
        use crate::ir::{Param, PolyFunction, SourceLang};
        let mut m = PolyModule::new("dbg7");
        let f = PolyFunction {
            name: "mod3_sum".into(),
            source_lang: SourceLang::Python,
            params: vec![Param::new("total", PolyType::I64), Param::new("n", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: true,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::Assign { name: "total".into(), value: Expr::int(0) },
                Stmt::ForRange {
                    var: "i".into(), start: Expr::int(0), end: Expr::var("n"), step: None,
                    body: vec![Stmt::If {
                        cond: Expr::bin(BinOp::Eq, Expr::bin(BinOp::PyMod, Expr::var("i"), Expr::int(3)), Expr::int(0)),
                        then_body: vec![Stmt::Assign { name: "total".into(), value: Expr::bin(BinOp::Add, Expr::var("total"), Expr::var("i")) }],
                        else_body: vec![Stmt::Assign { name: "total".into(), value: Expr::bin(BinOp::Add, Expr::var("total"), Expr::var("i")) }],
                    }],
                },
                Stmt::Return { value: Some(Expr::var("total")) },
            ],
        };
        m.functions.push(f);
        let fn_sigs: std::collections::HashMap<String, (Vec<PolyType>, PolyType)> =
            [("mod3_sum".to_string(), (vec![PolyType::I64, PolyType::I64], PolyType::I64))]
                .into_iter().collect();
        let (reg_plan, is_leaf) = plan_register_allocations(&m.functions[0], &fn_sigs);
        eprintln!("=== reg_plan for mod3_sum (is_leaf={is_leaf}) ===");
        for (k, v) in &reg_plan {
            eprintln!("  {k} -> {v:?}");
        }
        let art = compile_module_to_x86_64(&m).expect("compile");
        let jit = NativeJitModule::from_artifact(&art).unwrap();
        unsafe {
            let f: extern "C" fn(i64, i64) -> i64 = jit.get_fn("mod3_sum").unwrap();
            for n in [0i64, 1, 2, 3, 4, 5] {
                let mut ref_sum = 0i64;
                for i in 0..n { ref_sum += i; }
                let got = f(0, n);
                eprintln!("mod3_sum({n}) = {got}  (expected {ref_sum})");
            }
        }
    }

    #[test]
    fn test_zero_llvm_python_mod_non_pow2_parity_correctness() {
        // Regression: python `x % k == 0` / `x % k` for NON-power-of-two k
        // (e.g. 3, 5, 7) must use the exact signed-magic div/mod path, not the
        // parity/bitmask (test+mask) fast-path which is only valid for 2^s.
        let py = r#"
def mod3_sum(n: int) -> int:
    total = 0
    for i in range(n):
        if i % 3 == 0:
            total += i
        else:
            total += i
    return total

def mod5_neg(x: int) -> int:
    return x % 5

def mod7_pos(x: int) -> int:
    return x % 7
"#;
        let m = parse_python("mod_non_pow2", py).expect("parse python");
        let art = compile_module_to_x86_64(&m).expect("compile zero-llvm x86_64");
        let jit = NativeJitModule::from_artifact(&art).unwrap();
        unsafe {
            let mod3_sum: extern "C" fn(i64) -> i64 = jit.get_fn("mod3_sum").unwrap();
            let mod5_neg: extern "C" fn(i64) -> i64 = jit.get_fn("mod5_neg").unwrap();
            let mod7_pos: extern "C" fn(i64) -> i64 = jit.get_fn("mod7_pos").unwrap();
            // Reference: python floor-mod semantics (result sign follows divisor).
            let ref_mod3 = |n: i64| -> i64 {
                let mut t = 0i64;
                for i in 0..n {
                    if i.rem_euclid(3) == 0 { t += i; } else { t += i; }
                }
                t
            };
            for n in [0i64, 1, 2, 3, 10, 100, 1000] {
                assert_eq!(mod3_sum(n), ref_mod3(n), "mod3_sum({n})");
            }
            for x in [0i64, 1, -1, 4, -4, 5, -5, 7, -7, 1023, -1023, i64::MAX, i64::MIN] {
                assert_eq!(mod5_neg(x), x.rem_euclid(5), "mod5_neg({x})");
                assert_eq!(mod7_pos(x), x.rem_euclid(7), "mod7_pos({x})");
            }
        }
    }

    #[test]
    fn test_zero_llvm_passes_1_to_5_cmov_tre_licm_inline_and_avx2_fma() {
        // 1. Pass 1 + Pass 4: Collatz with branchless CMOVcc + LEA 3*x+1 + fused compare-and-branch
        //    + Pass 2: Tiny-callee inlining + TRE fib(32) + leaf zero-frame multi-param
        //    + Pass 3: Leaf XMM float regs + Pass 5: 4-wide AVX2/FMA dot, sum_f64, sum_i64, daxpy (with alias check)
        let py = r#"
def add_one(v: int) -> int:
    return v + 1

def fib(n: int) -> int:
    return n if n < 2 else fib(n - 1) + fib(n - 2)

def collatz_max(limit: int) -> int:
    best_steps: int = 0
    for n in range(1, limit + 1):
        x: int = n
        steps: int = 0
        while x != 1:
            x = x // 2 if x % 2 == 0 else 3 * x + 1
            steps = add_one(steps)
        if steps > best_steps:
            best_steps = steps
    return best_steps

def cmov_signed_edge(x: int) -> int:
    return x // 2 if x % 2 == 0 else 3 * x + 1

def sum_f64(a: list[float], n: int) -> float:
    acc: float = 0.0
    for i in range(n):
        acc = acc + a[i]
    return acc

def sum_i64(a: list[int], n: int) -> int:
    acc: int = 0
    for i in range(n):
        acc = acc + a[i]
    return acc

def dot_f64(a: list[float], b: list[float], n: int) -> float:
    acc: float = 0.0
    for i in range(n):
        acc = acc + a[i] * b[i]
    return acc

def daxpy_f64(out: list[float], a: list[float], b: list[float], n: int, alpha: float) -> float:
    for i in range(n):
        out[i] = alpha * a[i] + b[i]
    return out[0]

def leaf_many_params(p0: int, p1: int, p2: int, p3: int, p4: int, p5: int) -> int:
    return p0 + p1 * 2 + p2 * 3 + p3 * 4 + p4 * 5 + p5 * 6

def licm_check(n: int, a: int, b: int) -> int:
    acc: int = 0
    for i in range(n):
        inv: int = a * 3 + b
        acc = acc + inv + i
    return acc
"#;
        let m = parse_python("passes_1_to_5", py).expect("parse python");
        let art = compile_module_to_x86_64(&m).expect("compile passes 1-5");
        assert!(art.external_tools_invoked.is_empty());
        let jit = NativeJitModule::from_artifact(&art).expect("jit map");

        unsafe {
            let fib: extern "C" fn(i64) -> i64 = jit.get_fn("fib").unwrap();
            assert_eq!(fib(0), 0);
            assert_eq!(fib(1), 1);
            assert_eq!(fib(2), 1);
            assert_eq!(fib(10), 55);
            assert_eq!(fib(32), 2178309);

            let collatz_max: extern "C" fn(i64) -> i64 = jit.get_fn("collatz_max").unwrap();
            assert_eq!(collatz_max(1000), 178);

            let cmov_signed: extern "C" fn(i64) -> i64 = jit.get_fn("cmov_signed_edge").unwrap();
            for x in [0i64, 1, -1, 2, -2, -4, -7, 100, i64::MIN] {
                let want = if x.rem_euclid(2) == 0 { x.div_euclid(2) } else { x.wrapping_mul(3).wrapping_add(1) };
                assert_eq!(cmov_signed(x), want, "cmov_signed({x})");
            }

            let sum_f64: extern "C" fn(*const f64, i64) -> f64 = jit.get_fn("sum_f64").unwrap();
            let sum_i64: extern "C" fn(*const i64, i64) -> i64 = jit.get_fn("sum_i64").unwrap();
            let dot_f64: extern "C" fn(*const f64, *const f64, i64) -> f64 = jit.get_fn("dot_f64").unwrap();
            let daxpy_f64: extern "C" fn(*mut f64, *const f64, *const f64, i64, f64) -> f64 =
                jit.get_fn("daxpy_f64").unwrap();

            // Test every tail remainder class: 0, 1, 2, 3, 4, 5, 7, 8, 9, 131
            for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 131] {
                let af: Vec<f64> = (0..n).map(|i| (i as f64) * 0.5 - 3.0).collect();
                let bf: Vec<f64> = (0..n).map(|i| (i as f64) * 0.25 + 1.5).collect();
                let ai: Vec<i64> = (0..n).map(|i| (i as i64) * 7 - 50).collect();

                let want_sf: f64 = af.iter().sum();
                let got_sf = sum_f64(af.as_ptr(), n as i64);
                assert!((got_sf - want_sf).abs() < 1e-9, "sum_f64(n={n}): got={got_sf} want={want_sf}");

                let want_si: i64 = ai.iter().sum();
                let got_si = sum_i64(ai.as_ptr(), n as i64);
                assert_eq!(got_si, want_si, "sum_i64(n={n})");

                let want_dot: f64 = af.iter().zip(bf.iter()).map(|(x, y)| x * y).sum();
                let got_dot = dot_f64(af.as_ptr(), bf.as_ptr(), n as i64);
                assert!((got_dot - want_dot).abs() < 1e-8, "dot_f64(n={n}): got={got_dot} want={want_dot}");

                if n > 0 {
                    let mut out = vec![0.0f64; n];
                    let alpha = 2.5f64;
                    let r0 = daxpy_f64(out.as_mut_ptr(), af.as_ptr(), bf.as_ptr(), n as i64, alpha);
                    assert!((r0 - out[0]).abs() < 1e-12);
                    for i in 0..n {
                        let want = alpha * af[i] + bf[i];
                        assert!((out[i] - want).abs() < 1e-11, "daxpy(n={n}, i={i})");
                    }
                }
            }

            // Runtime aliasing check: out = buf[1..], a = buf[0..] (8-byte forward overlap!)
            // Must fall back to exact scalar loop instead of corrupting forward dependencies!
            let mut buf = vec![1.0f64; 16];
            let mut ref_buf = buf.clone();
            let b_add = vec![2.0f64; 16];
            let _ = daxpy_f64(buf.as_mut_ptr().add(1), buf.as_ptr(), b_add.as_ptr(), 12, 0.5);
            for i in 0..12 {
                ref_buf[i + 1] = 0.5 * ref_buf[i] + b_add[i];
            }
            for i in 0..16 {
                assert!((buf[i] - ref_buf[i]).abs() < 1e-12, "aliased daxpy mismatch at {i}: got={} want={}", buf[i], ref_buf[i]);
            }

            let leaf_many: extern "C" fn(i64, i64, i64, i64, i64, i64) -> i64 =
                jit.get_fn("leaf_many_params").unwrap();
            assert_eq!(leaf_many(1, 2, 3, 4, 5, 6), 1 + 4 + 9 + 16 + 25 + 36);

            let licm: extern "C" fn(i64, i64, i64) -> i64 = jit.get_fn("licm_check").unwrap();
            assert_eq!(licm(10, 4, 5), 10 * (4 * 3 + 5) + 45);
        }
    }

    #[test]
    fn test_zero_llvm_99pct_passes_magic_div_barrett_ipsccp_unrolled_avx2_matmul() {
        use crate::ir::{Param, PolyFunction, SourceLang};
        let mut m = PolyModule::new("passes_99pct");
        // 1. Compile-time Granlund-Montgomery constant Div/Mod/FloorDiv/PyMod (d = 3, 7, 10, -7, 1)
        let mk_c = |name: &str, op: BinOp, d: i64| PolyFunction {
            name: name.into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("x", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: true,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::bin(op, Expr::var("x"), Expr::int(d))),
            }],
        };
        m.functions.push(mk_c("div3", BinOp::Div, 3));
        m.functions.push(mk_c("mod7", BinOp::Mod, 7));
        m.functions.push(mk_c("div10", BinOp::Div, 10));
        m.functions.push(mk_c("div_neg7", BinOp::Div, -7));
        m.functions.push(mk_c("mod_neg7", BinOp::Mod, -7));
        m.functions.push(mk_c("fdiv7", BinOp::FloorDiv, 7));
        m.functions.push(mk_c("pymod7", BinOp::PyMod, 7));
        m.functions.push(mk_c("div1", BinOp::Div, 1));
        m.functions.push(mk_c("mod1", BinOp::Mod, 1));

        // 2. Runtime Barrett loop-invariant fastmod (`arr-sum`: xs[i] % m)
        m.functions.push(PolyFunction {
            name: "barrett_mod_sum".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("xs", PolyType::PtrI64),
                Param::new("n", PolyType::I64),
                Param::new("m", PolyType::I64),
            ],
            ret_type: PolyType::I64,
            noalias: true,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "s".into(), ty: Some(PolyType::I64), init: Expr::int(0) },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::int(0),
                    end: Expr::var("n"),
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "s".into(),
                        value: Expr::bin(
                            BinOp::Add,
                            Expr::var("s"),
                            Expr::bin(
                                BinOp::Mod,
                                Expr::Index {
                                    base: Box::new(Expr::var("xs")),
                                    index: Box::new(Expr::var("i")),
                                },
                                Expr::var("m"),
                            ),
                        ),
                    }],
                },
                Stmt::Return { value: Some(Expr::var("s")) },
            ],
        });

        // 3. IPSCCP constant-arg specialization + multi-stmt callee inlining (`mod_sum_const7`)
        m.functions.push(PolyFunction {
            name: "mod_sum_const7".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("xs", PolyType::PtrI64),
                Param::new("n", PolyType::I64),
            ],
            ret_type: PolyType::I64,
            noalias: true,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::Call {
                    callee: "barrett_mod_sum".into(),
                    args: vec![Expr::var("xs"), Expr::var("n"), Expr::int(7)],
                }),
            }],
        });

        // 4. Pass 3: 8-wide F32 Dot + Sum + 8-wide overflow-free I32->I64 Sum + MatmulRowDotF64
        m.functions.push(PolyFunction {
            name: "dot_f32".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("a", PolyType::PtrF32),
                Param::new("b", PolyType::PtrF32),
                Param::new("n", PolyType::I64),
            ],
            ret_type: PolyType::F64,
            noalias: true,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "acc".into(), ty: Some(PolyType::F64), init: Expr::float(0.0) },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::int(0),
                    end: Expr::var("n"),
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "acc".into(),
                        value: Expr::bin(
                            BinOp::Add,
                            Expr::var("acc"),
                            Expr::bin(
                                BinOp::Mul,
                                Expr::Index { base: Box::new(Expr::var("a")), index: Box::new(Expr::var("i")) },
                                Expr::Index { base: Box::new(Expr::var("b")), index: Box::new(Expr::var("i")) },
                            ),
                        ),
                    }],
                },
                Stmt::Return { value: Some(Expr::var("acc")) },
            ],
        });
        m.functions.push(PolyFunction {
            name: "sum_i32_to_i64".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("a", PolyType::PtrI32),
                Param::new("n", PolyType::I64),
            ],
            ret_type: PolyType::I64,
            noalias: true,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "acc".into(), ty: Some(PolyType::I64), init: Expr::int(0) },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::int(0),
                    end: Expr::var("n"),
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "acc".into(),
                        value: Expr::bin(
                            BinOp::Add,
                            Expr::var("acc"),
                            Expr::Index { base: Box::new(Expr::var("a")), index: Box::new(Expr::var("i")) },
                        ),
                    }],
                },
                Stmt::Return { value: Some(Expr::var("acc")) },
            ],
        });
        m.functions.push(PolyFunction {
            name: "matmul_row_dot".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("a", PolyType::PtrF64),
                Param::new("b", PolyType::PtrF64),
                Param::new("row_off", PolyType::I64),
                Param::new("n", PolyType::I64),
            ],
            ret_type: PolyType::F64,
            noalias: true,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "acc".into(), ty: Some(PolyType::F64), init: Expr::float(0.0) },
                Stmt::ForRange {
                    var: "k".into(),
                    start: Expr::int(0),
                    end: Expr::var("n"),
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "acc".into(),
                        value: Expr::bin(
                            BinOp::Add,
                            Expr::var("acc"),
                            Expr::bin(
                                BinOp::Mul,
                                Expr::Index {
                                    base: Box::new(Expr::var("a")),
                                    index: Box::new(Expr::bin(BinOp::Add, Expr::var("row_off"), Expr::var("k"))),
                                },
                                Expr::Index { base: Box::new(Expr::var("b")), index: Box::new(Expr::var("k")) },
                            ),
                        ),
                    }],
                },
                Stmt::Return { value: Some(Expr::var("acc")) },
            ],
        });

        let art = compile_module_to_x86_64(&m).expect("compile 99pct passes");
        let jit = NativeJitModule::from_artifact(&art).unwrap();
        unsafe {
            let div3: extern "C" fn(i64) -> i64 = jit.get_fn("div3").unwrap();
            let mod7: extern "C" fn(i64) -> i64 = jit.get_fn("mod7").unwrap();
            let div10: extern "C" fn(i64) -> i64 = jit.get_fn("div10").unwrap();
            let div_neg7: extern "C" fn(i64) -> i64 = jit.get_fn("div_neg7").unwrap();
            let mod_neg7: extern "C" fn(i64) -> i64 = jit.get_fn("mod_neg7").unwrap();
            let fdiv7: extern "C" fn(i64) -> i64 = jit.get_fn("fdiv7").unwrap();
            let pymod7: extern "C" fn(i64) -> i64 = jit.get_fn("pymod7").unwrap();
            let div1: extern "C" fn(i64) -> i64 = jit.get_fn("div1").unwrap();
            let mod1: extern "C" fn(i64) -> i64 = jit.get_fn("mod1").unwrap();
            for x in [0i64, 1, -1, 3, -3, 6, -6, 7, -7, 13, -13, 100, -100, i64::MAX, i64::MIN] {
                assert_eq!(div3(x), x / 3, "div3({x})");
                assert_eq!(mod7(x), x % 7, "mod7({x})");
                assert_eq!(div10(x), x / 10, "div10({x})");
                assert_eq!(div_neg7(x), x / -7, "div_neg7({x})");
                assert_eq!(mod_neg7(x), x % -7, "mod_neg7({x})");
                assert_eq!(fdiv7(x), x.div_euclid(7), "fdiv7({x})");
                assert_eq!(pymod7(x), x.rem_euclid(7), "pymod7({x})");
                assert_eq!(div1(x), x, "div1({x})");
                assert_eq!(mod1(x), 0, "mod1({x})");
            }

            let bmod: extern "C" fn(*const i64, i64, i64) -> i64 = jit.get_fn("barrett_mod_sum").unwrap();
            let bmod7: extern "C" fn(*const i64, i64) -> i64 = jit.get_fn("mod_sum_const7").unwrap();
            let xs: Vec<i64> = (0..137).map(|i| i * 17).collect();
            for mval in [1i64, 2, 7, 13, 16, 97, -7] {
                let want: i64 = xs.iter().map(|&v| v % mval).sum();
                assert_eq!(bmod(xs.as_ptr(), xs.len() as i64, mval), want, "barrett m={mval}");
            }
            let xs_neg = vec![-15i64, -7, -1, 0, 1, 7, 15, i64::MAX];
            assert_eq!(
                bmod(xs_neg.as_ptr(), xs_neg.len() as i64, 7),
                xs_neg.iter().map(|&v| v % 7).sum::<i64>()
            );
            // Verify 0-trip loop with divisor == 0 does NOT SIGFPE in Barrett preheader!
            assert_eq!(bmod(xs.as_ptr(), 0, 0), 0);
            assert_eq!(
                bmod7(xs.as_ptr(), xs.len() as i64),
                xs.iter().map(|&v| v % 7).sum::<i64>()
            );

            let dot_f32: extern "C" fn(*const f32, *const f32, i64) -> f64 = jit.get_fn("dot_f32").unwrap();
            let sum_i32: extern "C" fn(*const i32, i64) -> i64 = jit.get_fn("sum_i32_to_i64").unwrap();
            let mm_dot: extern "C" fn(*const f64, *const f64, i64, i64) -> f64 =
                jit.get_fn("matmul_row_dot").unwrap();
            for n in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 131] {
                let af: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 - 2.0).collect();
                let bf: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 + 1.0).collect();
                let want_f32: f64 = af.iter().zip(bf.iter()).map(|(&x, &y)| (x as f64) * (y as f64)).sum();
                let got_f32 = dot_f32(af.as_ptr(), bf.as_ptr(), n as i64);
                assert!((got_f32 - want_f32).abs() < 1e-9, "dot_f32(n={n}): got={got_f32} want={want_f32}");

                // Overflow-free i32 -> i64 sum (values near i32::MAX!)
                let ai32: Vec<i32> = (0..n).map(|i| 1_000_000_000 + (i as i32)).collect();
                let want_i64: i64 = ai32.iter().map(|&v| v as i64).sum();
                assert_eq!(sum_i32(ai32.as_ptr(), n as i64), want_i64, "sum_i32(n={n})");

                // MatmulRowDotF64 with non-zero row offset
                let row_off = 5usize;
                let ad: Vec<f64> = (0..n + row_off).map(|i| (i as f64) * 0.5 - 1.0).collect();
                let bd: Vec<f64> = (0..n).map(|i| (i as f64) * 0.25 + 2.0).collect();
                let want_mm: f64 = (0..n).map(|k| ad[row_off + k] * bd[k]).sum();
                let got_mm = mm_dot(ad.as_ptr(), bd.as_ptr(), row_off as i64, n as i64);
                assert!((got_mm - want_mm).abs() < 1e-8, "matmul_row_dot(n={n}): got={got_mm} want={want_mm}");
            }
        }
    }

    #[test]
    fn test_metalbench_optimizations_mersenne_tre_avx512_and_gemm_2x4() {
        use crate::ir::{Param, SourceLang};
        let mut m = PolyModule::new("metalbench_opts");

        // 1. Mersenne mod (d = 2^31 - 1) & PyMod boundary verification
        m.functions.push(PolyFunction {
            name: "mod_mersenne".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("x", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: true,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::bin(BinOp::Mod, Expr::var("x"), Expr::int(2_147_483_647))),
            }],
        });
        m.functions.push(PolyFunction {
            name: "pymod_mersenne".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("x", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: true,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::bin(BinOp::PyMod, Expr::var("x"), Expr::int(2_147_483_647))),
            }],
        });

        // 2. 3-level nested associative TRE (`fib`)
        m.functions.push(PolyFunction {
            name: "fib".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("n", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: true,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::If {
                    cond: Expr::bin(BinOp::Le, Expr::var("n"), Expr::int(1)),
                    then_body: vec![Stmt::Return { value: Some(Expr::var("n")) }],
                    else_body: vec![],
                },
                Stmt::Return {
                    value: Some(Expr::bin(
                        BinOp::Add,
                        Expr::Call {
                            callee: "fib".into(),
                            args: vec![Expr::bin(BinOp::Sub, Expr::var("n"), Expr::int(1))],
                        },
                        Expr::Call {
                            callee: "fib".into(),
                            args: vec![Expr::bin(BinOp::Sub, Expr::var("n"), Expr::int(2))],
                        },
                    )),
                },
            ],
        });

        // 3. AVX-512 / AVX2 DotF64 & SumF64
        m.functions.push(PolyFunction {
            name: "dot_f64".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("a", PolyType::PtrF64),
                Param::new("b", PolyType::PtrF64),
                Param::new("n", PolyType::I64),
            ],
            ret_type: PolyType::F64,
            noalias: true,
            pure: true,
            fast_math: true,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "s".into(), ty: Some(PolyType::F64), init: Expr::float(0.0) },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::int(0),
                    end: Expr::var("n"),
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "s".into(),
                        value: Expr::bin(
                            BinOp::Add,
                            Expr::var("s"),
                            Expr::bin(
                                BinOp::Mul,
                                Expr::Index { base: Box::new(Expr::var("a")), index: Box::new(Expr::var("i")) },
                                Expr::Index { base: Box::new(Expr::var("b")), index: Box::new(Expr::var("i")) },
                            ),
                        ),
                    }],
                },
                Stmt::Return { value: Some(Expr::var("s")) },
            ],
        });
        m.functions.push(PolyFunction {
            name: "sum_f64".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("a", PolyType::PtrF64),
                Param::new("n", PolyType::I64),
            ],
            ret_type: PolyType::F64,
            noalias: true,
            pure: true,
            fast_math: true,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "s".into(), ty: Some(PolyType::F64), init: Expr::float(0.0) },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::int(0),
                    end: Expr::var("n"),
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "s".into(),
                        value: Expr::bin(
                            BinOp::Add,
                            Expr::var("s"),
                            Expr::Index { base: Box::new(Expr::var("a")), index: Box::new(Expr::var("i")) },
                        ),
                    }],
                },
                Stmt::Return { value: Some(Expr::var("s")) },
            ],
        });

        // 4. Transposed 2x4 AVX2 GEMM (plus non-multiple-of-4 & aliased fallback verification)
        m.functions.push(PolyFunction {
            name: "matmul_t".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("a", PolyType::PtrF64),
                Param::new("bt", PolyType::PtrF64),
                Param::new("c", PolyType::PtrF64),
                Param::new("n", PolyType::I64),
            ],
            ret_type: PolyType::F64,
            noalias: false,
            pure: false,
            fast_math: true,
            gpu_kernel: false,
            body: vec![
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::int(0),
                    end: Expr::var("n"),
                    step: None,
                    body: vec![
                        Stmt::VarDecl {
                            name: "row".into(),
                            ty: Some(PolyType::I64),
                            init: Expr::bin(BinOp::Mul, Expr::var("i"), Expr::var("n")),
                        },
                        Stmt::ForRange {
                            var: "j".into(),
                            start: Expr::int(0),
                            end: Expr::var("n"),
                            step: None,
                            body: vec![
                                Stmt::VarDecl {
                                    name: "col".into(),
                                    ty: Some(PolyType::I64),
                                    init: Expr::bin(BinOp::Mul, Expr::var("j"), Expr::var("n")),
                                },
                                Stmt::VarDecl {
                                    name: "acc".into(),
                                    ty: Some(PolyType::F64),
                                    init: Expr::float(0.0),
                                },
                                Stmt::ForRange {
                                    var: "k".into(),
                                    start: Expr::int(0),
                                    end: Expr::var("n"),
                                    step: None,
                                    body: vec![Stmt::Assign {
                                        name: "acc".into(),
                                        value: Expr::bin(
                                            BinOp::Add,
                                            Expr::var("acc"),
                                            Expr::bin(
                                                BinOp::Mul,
                                                Expr::Index {
                                                    base: Box::new(Expr::var("a")),
                                                    index: Box::new(Expr::bin(BinOp::Add, Expr::var("row"), Expr::var("k"))),
                                                },
                                                Expr::Index {
                                                    base: Box::new(Expr::var("bt")),
                                                    index: Box::new(Expr::bin(BinOp::Add, Expr::var("col"), Expr::var("k"))),
                                                },
                                            ),
                                        ),
                                    }],
                                },
                                Stmt::IndexAssign {
                                    array: "c".into(),
                                    index: Expr::bin(BinOp::Add, Expr::var("row"), Expr::var("j")),
                                    value: Expr::var("acc"),
                                },
                            ],
                        },
                    ],
                },
                Stmt::Return {
                    value: Some(Expr::Index { base: Box::new(Expr::var("c")), index: Box::new(Expr::int(0)) }),
                },
            ],
        });

        let art = compile_module_to_x86_64(&m).expect("compile metalbench_opts");
        let jit = NativeJitModule::from_artifact(&art).unwrap();
        unsafe {
            let mod_m: extern "C" fn(i64) -> i64 = jit.get_fn("mod_mersenne").unwrap();
            let pymod_m: extern "C" fn(i64) -> i64 = jit.get_fn("pymod_mersenne").unwrap();
            let mp: i64 = 2_147_483_647;
            for x in [
                0i64, 1, mp - 1, mp, mp + 1, 2 * mp, 2 * mp + 1,
                (1i64 << 61) - 1, 1i64 << 61, (1i64 << 61) + 7,
                i64::MAX - 1, i64::MAX, -1, -mp, -mp - 1, i64::MIN + 1, i64::MIN,
            ] {
                assert_eq!(mod_m(x), x % mp, "mod_mersenne({x})");
                assert_eq!(pymod_m(x), x.rem_euclid(mp), "pymod_mersenne({x})");
            }

            let fib: extern "C" fn(i64) -> i64 = jit.get_fn("fib").unwrap();
            let want_fibs = [
                (-3, -3), (0, 0), (1, 1), (2, 1), (3, 2), (4, 3),
                (5, 5), (10, 55), (20, 6765), (32, 2_178_309),
            ];
            for (n, want) in want_fibs {
                assert_eq!(fib(n), want, "fib({n})");
            }

            let dot_f64: extern "C" fn(*const f64, *const f64, i64) -> f64 = jit.get_fn("dot_f64").unwrap();
            let sum_f64: extern "C" fn(*const f64, i64) -> f64 = jit.get_fn("sum_f64").unwrap();
            for n in [0usize, 1, 3, 4, 7, 8, 15, 16, 23, 31, 32, 33, 47, 63, 64, 67] {
                let a: Vec<f64> = (0..n).map(|i| (i as f64) * 0.25 - 3.5).collect();
                let b: Vec<f64> = (0..n).map(|i| (i as f64) * 0.125 + 1.25).collect();
                let want_dot: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
                let want_sum: f64 = a.iter().sum();
                let got_dot = dot_f64(a.as_ptr(), b.as_ptr(), n as i64);
                let got_sum = sum_f64(a.as_ptr(), n as i64);
                assert!((got_dot - want_dot).abs() < 1e-9, "dot_f64(n={n}): got={got_dot} want={want_dot}");
                assert!((got_sum - want_sum).abs() < 1e-9, "sum_f64(n={n}): got={got_sum} want={want_sum}");
            }

            let matmul_t: extern "C" fn(*const f64, *const f64, *mut f64, i64) -> f64 =
                jit.get_fn("matmul_t").unwrap();
            for n in [4usize, 5, 8, 12] {
                let a: Vec<f64> = (0..n * n).map(|i| ((i % 11) as f64) * 0.5 - 2.0).collect();
                let bt: Vec<f64> = (0..n * n).map(|i| ((i % 7) as f64) * 0.25 + 0.5).collect();
                let mut c = vec![0.0f64; n * n];
                let ret = matmul_t(a.as_ptr(), bt.as_ptr(), c.as_mut_ptr(), n as i64);
                for i in 0..n {
                    for j in 0..n {
                        let want: f64 = (0..n).map(|k| a[i * n + k] * bt[j * n + k]).sum();
                        assert!(
                            (c[i * n + j] - want).abs() < 1e-9,
                            "matmul_t(n={n})[{i},{j}]: got={} want={want}",
                            c[i * n + j]
                        );
                    }
                }
                assert!((ret - c[0]).abs() < 1e-9);
            }
            // Aliased `c == a` must safely take the non-overlap fallback path (exact scalar-order result).
            let n = 4usize;
            let mut a_inplace: Vec<f64> = (0..n * n).map(|i| ((i % 9) as f64) * 0.5 + 1.0).collect();
            let bt: Vec<f64> = (0..n * n).map(|i| ((i % 5) as f64) * 0.25 + 0.5).collect();
            let mut ref_inplace = a_inplace.clone();
            for i in 0..n {
                for j in 0..n {
                    let mut acc = 0.0;
                    for k in 0..n {
                        acc += ref_inplace[i * n + k] * bt[j * n + k];
                    }
                    ref_inplace[i * n + j] = acc;
                }
            }
            matmul_t(a_inplace.as_ptr(), bt.as_ptr(), a_inplace.as_mut_ptr(), n as i64);
            for idx in 0..n * n {
                assert!(
                    (a_inplace[idx] - ref_inplace[idx]).abs() < 1e-9,
                    "aliased matmul_t[{idx}]: got={} want={}",
                    a_inplace[idx],
                    ref_inplace[idx]
                );
            }
        }
    }

    #[test]
    fn test_zero_llvm_leaf_6arg_frameless_and_nan_safe_float_lit_branch() {
        use crate::ir::{Param, SourceLang};
        let mut m = PolyModule::new("leaf_6arg_and_f64_branch");
        // 6-arg pure leaf function (identical shape to MetalBench multi-fn-abi-10m)
        m.functions.push(PolyFunction {
            name: "poly6".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("a", PolyType::I64),
                Param::new("b", PolyType::I64),
                Param::new("c", PolyType::I64),
                Param::new("d", PolyType::I64),
                Param::new("e", PolyType::I64),
                Param::new("f", PolyType::I64),
            ],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::bin(
                    BinOp::BitXor,
                    Expr::bin(
                        BinOp::Add,
                        Expr::bin(
                            BinOp::Add,
                            Expr::bin(BinOp::Mul, Expr::var("a"), Expr::int(3)),
                            Expr::bin(BinOp::Mul, Expr::var("b"), Expr::int(5)),
                        ),
                        Expr::bin(BinOp::Mul, Expr::var("c"), Expr::int(7)),
                    ),
                    Expr::bin(
                        BinOp::Add,
                        Expr::bin(
                            BinOp::Add,
                            Expr::bin(BinOp::Mul, Expr::var("d"), Expr::int(11)),
                            Expr::bin(BinOp::Mul, Expr::var("e"), Expr::int(13)),
                        ),
                        Expr::bin(BinOp::Mul, Expr::var("f"), Expr::int(17)),
                    ),
                )),
            }],
        });
        // Caller calling poly6(i, i+1, i+2, i+3, i+4, s & 255) in a loop
        m.functions.push(PolyFunction {
            name: "run_poly6".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("n", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "s".into(), ty: Some(PolyType::I64), init: Expr::int(0) },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::int(0),
                    end: Expr::var("n"),
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "s".into(),
                        value: Expr::bin(
                            BinOp::Add,
                            Expr::var("s"),
                            Expr::Call {
                                callee: "poly6".into(),
                                args: vec![
                                    Expr::var("i"),
                                    Expr::bin(BinOp::Add, Expr::var("i"), Expr::int(1)),
                                    Expr::bin(BinOp::Add, Expr::var("i"), Expr::int(2)),
                                    Expr::bin(BinOp::Add, Expr::var("i"), Expr::int(3)),
                                    Expr::bin(BinOp::Add, Expr::var("i"), Expr::int(4)),
                                    Expr::bin(BinOp::BitAnd, Expr::var("s"), Expr::int(255)),
                                ],
                            },
                        ),
                    }],
                },
                Stmt::Return { value: Some(Expr::var("s")) },
            ],
        });
        // NaN-safe float comparison with FloatLit RHS (`(x + y) > 4.0`)
        m.functions.push(PolyFunction {
            name: "gt4".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("x", PolyType::F64),
                Param::new("y", PolyType::F64),
            ],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::If {
                    cond: Expr::bin(
                        BinOp::Gt,
                        Expr::bin(BinOp::Add, Expr::var("x"), Expr::var("y")),
                        Expr::float(4.0),
                    ),
                    then_body: vec![Stmt::Return { value: Some(Expr::int(1)) }],
                    else_body: vec![Stmt::Return { value: Some(Expr::int(0)) }],
                },
            ],
        });

        let art = compile_module_to_x86_64(&m).expect("compile leaf_6arg_and_f64_branch");
        // Verify poly6 is frameless (no `push rbp` = 0x55 at function entry!)
        let poly6_off = art.symbols["poly6"];
        assert_ne!(art.code[poly6_off], 0x55, "poly6 should be frameless (no push rbp)");

        let jit = NativeJitModule::from_artifact(&art).expect("jit");
        unsafe {
            let run_poly6: extern "C" fn(i64) -> i64 = jit.get_fn("run_poly6").unwrap();
            let mut want = 0i64;
            for i in 0..1000i64 {
                let (a, b, c, d, e, f) = (i, i + 1, i + 2, i + 3, i + 4, want & 255);
                let p = (a.wrapping_mul(3).wrapping_add(b.wrapping_mul(5)).wrapping_add(c.wrapping_mul(7)))
                    ^ (d.wrapping_mul(11).wrapping_add(e.wrapping_mul(13)).wrapping_add(f.wrapping_mul(17)));
                want = want.wrapping_add(p);
            }
            assert_eq!(run_poly6(1000), want);

            let gt4: extern "C" fn(f64, f64) -> i64 = jit.get_fn("gt4").unwrap();
            assert_eq!(gt4(2.5, 2.0), 1);
            assert_eq!(gt4(2.0, 2.0), 0);
            assert_eq!(gt4(1.0, 2.0), 0);
            assert_eq!(gt4(f64::NAN, 10.0), 0, "NaN > 4.0 must be false");
            assert_eq!(gt4(10.0, f64::NAN), 0, "10.0 + NaN > 4.0 must be false");
        }
    }

    #[test]
    fn test_wave3a_hoisted_f64_bottom_loops_and_direct_break() {
        use crate::ir::{Param, SourceLang};
        let mut m = PolyModule::new("wave3a_scalar");
        // 1. Newton-sqrt inner loop: `0.5 * (g + x / g)` should compile frameless & bit-exact
        m.functions.push(PolyFunction {
            name: "newton_sum".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("n", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "s".into(), ty: Some(PolyType::F64), init: Expr::float(0.0) },
                Stmt::VarDecl { name: "i".into(), ty: Some(PolyType::I64), init: Expr::int(1) },
                Stmt::While {
                    cond: Expr::bin(BinOp::Le, Expr::var("i"), Expr::var("n")),
                    body: vec![
                        Stmt::VarDecl {
                            name: "x".into(),
                            ty: Some(PolyType::F64),
                            init: Expr::Cast { expr: Box::new(Expr::var("i")), target: PolyType::F64 },
                        },
                        Stmt::VarDecl {
                            name: "g".into(),
                            ty: Some(PolyType::F64),
                            init: Expr::bin(BinOp::Mul, Expr::var("x"), Expr::float(0.5)),
                        },
                        Stmt::Assign {
                            name: "g".into(),
                            value: Expr::bin(
                                BinOp::Mul,
                                Expr::float(0.5),
                                Expr::bin(BinOp::Add, Expr::var("g"), Expr::bin(BinOp::Div, Expr::var("x"), Expr::var("g"))),
                            ),
                        },
                        Stmt::Assign {
                            name: "g".into(),
                            value: Expr::bin(
                                BinOp::Mul,
                                Expr::float(0.5),
                                Expr::bin(BinOp::Add, Expr::var("g"), Expr::bin(BinOp::Div, Expr::var("x"), Expr::var("g"))),
                            ),
                        },
                        Stmt::Assign {
                            name: "s".into(),
                            value: Expr::bin(BinOp::Add, Expr::var("s"), Expr::var("g")),
                        },
                        Stmt::Assign {
                            name: "i".into(),
                            value: Expr::bin(BinOp::Add, Expr::var("i"), Expr::int(1)),
                        },
                    ],
                },
                Stmt::Return {
                    value: Some(Expr::Cast { expr: Box::new(Expr::var("s")), target: PolyType::I64 }),
                },
            ],
        });

        // 2. Mandelbrot-style escape loop with `2.0 * zr * zi` and direct conditional `if (zr2 + zi2 > 4.0) break;`
        m.functions.push(PolyFunction {
            name: "mandel_point".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("cr", PolyType::F64),
                Param::new("ci", PolyType::F64),
                Param::new("max_it", PolyType::I64),
            ],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "zr".into(), ty: Some(PolyType::F64), init: Expr::float(0.0) },
                Stmt::VarDecl { name: "zi".into(), ty: Some(PolyType::F64), init: Expr::float(0.0) },
                Stmt::VarDecl { name: "it".into(), ty: Some(PolyType::I64), init: Expr::int(0) },
                Stmt::While {
                    cond: Expr::bin(BinOp::Lt, Expr::var("it"), Expr::var("max_it")),
                    body: vec![
                        Stmt::VarDecl {
                            name: "zr2".into(),
                            ty: Some(PolyType::F64),
                            init: Expr::bin(BinOp::Mul, Expr::var("zr"), Expr::var("zr")),
                        },
                        Stmt::VarDecl {
                            name: "zi2".into(),
                            ty: Some(PolyType::F64),
                            init: Expr::bin(BinOp::Mul, Expr::var("zi"), Expr::var("zi")),
                        },
                        Stmt::If {
                            cond: Expr::bin(
                                BinOp::Gt,
                                Expr::bin(BinOp::Add, Expr::var("zr2"), Expr::var("zi2")),
                                Expr::float(4.0),
                            ),
                            then_body: vec![Stmt::Break],
                            else_body: vec![],
                        },
                        Stmt::Assign {
                            name: "zi".into(),
                            value: Expr::bin(
                                BinOp::Add,
                                Expr::bin(
                                    BinOp::Mul,
                                    Expr::bin(BinOp::Mul, Expr::float(2.0), Expr::var("zr")),
                                    Expr::var("zi"),
                                ),
                                Expr::var("ci"),
                            ),
                        },
                        Stmt::Assign {
                            name: "zr".into(),
                            value: Expr::bin(
                                BinOp::Add,
                                Expr::bin(BinOp::Sub, Expr::var("zr2"), Expr::var("zi2")),
                                Expr::var("cr"),
                            ),
                        },
                        Stmt::Assign {
                            name: "it".into(),
                            value: Expr::bin(BinOp::Add, Expr::var("it"), Expr::int(1)),
                        },
                    ],
                },
                Stmt::Return { value: Some(Expr::var("it")) },
            ],
        });

        // 3. 0-trip + continue edge cases for bottom-tested ForRange and While
        m.functions.push(PolyFunction {
            name: "sum_odd".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("n", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "acc".into(), ty: Some(PolyType::I64), init: Expr::int(0) },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::int(0),
                    end: Expr::var("n"),
                    step: None,
                    body: vec![
                        Stmt::If {
                            cond: Expr::bin(BinOp::Eq, Expr::bin(BinOp::BitAnd, Expr::var("i"), Expr::int(1)), Expr::int(0)),
                            then_body: vec![Stmt::Continue],
                            else_body: vec![],
                        },
                        Stmt::Assign { name: "acc".into(), value: Expr::bin(BinOp::Add, Expr::var("acc"), Expr::var("i")) },
                    ],
                },
                Stmt::Return { value: Some(Expr::var("acc")) },
            ],
        });

        // 4. Self-referencing RHS assignment (`g = (x + 1.0) + g`) + i64::MIN underflow guard test
        m.functions.push(PolyFunction {
            name: "self_ref_vec".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("n", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "s".into(), ty: Some(PolyType::F64), init: Expr::float(0.0) },
                Stmt::VarDecl { name: "i".into(), ty: Some(PolyType::I64), init: Expr::int(1) },
                Stmt::While {
                    cond: Expr::bin(BinOp::Le, Expr::var("i"), Expr::var("n")),
                    body: vec![
                        Stmt::VarDecl {
                            name: "x".into(),
                            ty: Some(PolyType::F64),
                            init: Expr::Cast { expr: Box::new(Expr::var("i")), target: PolyType::F64 },
                        },
                        Stmt::VarDecl {
                            name: "g".into(),
                            ty: Some(PolyType::F64),
                            init: Expr::bin(BinOp::Mul, Expr::var("x"), Expr::float(0.5)),
                        },
                        Stmt::Assign {
                            name: "g".into(),
                            value: Expr::bin(
                                BinOp::Add,
                                Expr::bin(BinOp::Add, Expr::var("x"), Expr::float(1.0)),
                                Expr::var("g"),
                            ),
                        },
                        Stmt::Assign { name: "s".into(), value: Expr::bin(BinOp::Add, Expr::var("s"), Expr::var("g")) },
                        Stmt::Assign { name: "i".into(), value: Expr::bin(BinOp::Add, Expr::var("i"), Expr::int(1)) },
                    ],
                },
                Stmt::Return {
                    value: Some(Expr::Cast { expr: Box::new(Expr::var("s")), target: PolyType::I64 }),
                },
            ],
        });

        let art = compile_module_to_x86_64(&m).expect("compile wave3a");
        // Verify newton_sum is frameless (no `push rbp` = 0x55)!
        assert_ne!(art.code[art.symbols["newton_sum"]], 0x55, "newton_sum must be zero-spill frameless");
        let jit = NativeJitModule::from_artifact(&art).expect("jit");
        unsafe {
            let newton_sum: extern "C" fn(i64) -> i64 = jit.get_fn("newton_sum").unwrap();
            for n in [i64::MIN, -10, 0i64, 1, 7, 8, 9, 15, 16, 17, 1000, 10003] {
                let mut want_s = 0.0f64;
                if n >= 1 {
                    for i in 1..=n {
                        let x = i as f64;
                        let mut g = x * 0.5;
                        g = 0.5 * (g + x / g);
                        g = 0.5 * (g + x / g);
                        want_s += g;
                    }
                }
                assert_eq!(newton_sum(n), want_s as i64, "newton_sum({n}) bit-exact");
            }
            let self_ref_vec: extern "C" fn(i64) -> i64 = jit.get_fn("self_ref_vec").unwrap();
            for n in [i64::MIN, 0i64, 8, 17, 100] {
                let mut want_s = 0.0f64;
                if n >= 1 {
                    for i in 1..=n {
                        let x = i as f64;
                        let mut g = x * 0.5;
                        g = (x + 1.0) + g;
                        want_s += g;
                    }
                }
                assert_eq!(self_ref_vec(n), want_s as i64, "self_ref_vec({n}) bit-exact");
            }

            let mandel_point: extern "C" fn(f64, f64, i64) -> i64 = jit.get_fn("mandel_point").unwrap();
            assert_eq!(mandel_point(0.0, 0.0, 120), 120);
            assert_eq!(mandel_point(2.5, 0.0, 120), 1);
            assert_eq!(mandel_point(-0.75, 0.1, 120), 33);
            assert_eq!(mandel_point(f64::NAN, 0.0, 10), 10, "NaN > 4.0 must not break");

            let sum_odd: extern "C" fn(i64) -> i64 = jit.get_fn("sum_odd").unwrap();
            assert_eq!(sum_odd(0), 0, "0-trip ForRange");
            assert_eq!(sum_odd(-5), 0, "negative-bound 0-trip ForRange");
            assert_eq!(sum_odd(10), 1 + 3 + 5 + 7 + 9);
        }
    }

    #[test]
    fn test_wave_a3_fp_const_prop_and_pow2_strength_reduction() {
        let mut m = PolyModule::new("wave_a3_fp_sr");
        m.functions.push(PolyFunction {
            name: "fp_sr".into(),
            source_lang: crate::ir::SourceLang::Axon,
            params: vec![crate::ir::Param::new("x", PolyType::F64)],
            ret_type: PolyType::F64,
            noalias: true,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl {
                    name: "scale".into(),
                    ty: Some(PolyType::F64),
                    init: Expr::float(2.0),
                },
                Stmt::VarDecl {
                    name: "half".into(),
                    ty: Some(PolyType::F64),
                    init: Expr::bin(BinOp::Div, Expr::var("x"), Expr::var("scale")),
                },
                Stmt::VarDecl {
                    name: "dbl".into(),
                    ty: Some(PolyType::F64),
                    init: Expr::bin(BinOp::Mul, Expr::var("half"), Expr::var("scale")),
                },
                Stmt::Return {
                    value: Some(Expr::var("dbl")),
                },
            ],
        });
        let (opt_m, folds) = optimize_poly_module(&m);
        assert!(folds >= 4, "expected >= 4 folds (2 const props + div->mul + mul2->add), got {folds}");
        let body = &opt_m.functions[0].body;
        // Verify `half = x * 0.5` and `dbl = half + half`
        assert!(matches!(
            &body[1],
            Stmt::VarDecl { name, init: Expr::BinOp { op: BinOp::Mul, rhs, .. }, .. }
                if name == "half" && matches!(rhs.as_ref(), Expr::FloatLit { value } if value.to_bits() == 0.5_f64.to_bits())
        ), "x / 2.0 must strength-reduce to x * 0.5: {:?}", body[1]);
        assert!(matches!(
            &body[2],
            Stmt::VarDecl { name, init: Expr::BinOp { op: BinOp::Add, lhs, rhs }, .. }
                if name == "dbl"
                && matches!(lhs.as_ref(), Expr::Var { name: a } if a == "half")
                && matches!(rhs.as_ref(), Expr::Var { name: b } if b == "half")
        ), "half * 2.0 must strength-reduce to half + half: {:?}", body[2]);

        let art = compile_module_to_x86_64(&m).expect("compile wave_a3_fp_sr");
        let jit = NativeJitModule::from_artifact(&art).expect("jit");
        unsafe {
            let fp_sr: extern "C" fn(f64) -> f64 = jit.get_fn("fp_sr").unwrap();
            for v in [0.0_f64, -0.0_f64, 3.25_f64, -42.5_f64, 1e-308_f64, f64::INFINITY] {
                let got = fp_sr(v);
                let want = (v / 2.0) * 2.0;
                assert_eq!(got.to_bits(), want.to_bits(), "IEEE-754 bit-exact for {v:?}");
            }
            assert!(fp_sr(f64::NAN).is_nan());
        }
    }
}
