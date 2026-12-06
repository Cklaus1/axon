//! Expression-emission methods on `Codegen<'ctx>`.
//!
//! Phase 2.7 of the §7.5 module split: the giant `emit_expr` method
//! (~1380 lines) plus closely-related literal / binop / if-else emitters.
//!
//! No decomposition done here — `emit_expr` is moved as one giant single
//! method.  Decomposing it into per-`Expr` variant helpers is a separate
//! refactor, deferred until the codegen-feature build is fast enough to
//! validate iteratively.
//!
//! Visibility: all methods `pub(super)` so the parent `codegen::mod` can
//! call them from `emit_fn` (the function-body emission entry point).
//!
//! Imports are deliberately broad — `emit_expr` uses essentially the
//! whole inkwell surface.

#[allow(unused_imports)]
use std::collections::HashMap;

use inkwell::types::{BasicMetadataTypeEnum, BasicType, BasicTypeEnum, StructType};
use inkwell::values::{
    BasicMetadataValueEnum, BasicValue, BasicValueEnum, FunctionValue, InstructionOpcode,
    PointerValue,
};
use inkwell::AddressSpace;
use inkwell::FloatPredicate;
use inkwell::IntPredicate;

use crate::ast;
use crate::types::Type;

use super::build_wrappers;
use super::builtins::AI_COMPLETE_FALLBACK_FN;

/// Where an array place expression is flowing; decides whether
/// `emit_expr_owned` must snapshot it (see "Array value semantics").
#[derive(Clone, Copy)]
pub(super) enum CopySink<'a> {
    /// Into an aggregate or an unknown owner: always copy.
    Always,
    /// Into the named local: copy only if this fn writes it or the source.
    Local(&'a str),
}

/// Reduction kind for `emit_arr_f64_loop` — a counted loop over an f64 slice.
enum ArrReduceF64 {
    /// Σ of all elements (f64 result).
    Sum,
    /// Arithmetic mean (f64): Σ / len, or 0.0 for empty (no panic).
    Mean,
    /// Max/min element (f64). `true` = max. Panics (exit 101) on empty.
    Extreme { is_max: bool },
    /// Index of the max/min element (i64 result). `true` = argmax. Panics
    /// (exit 101) on empty. First index wins ties (strict compare).
    ArgExtreme { is_max: bool },
}

/// Predicate-reduction kind for `emit_arr_i64_pred`.
enum PredReduce {
    /// Count elements where the predicate is true (i64 result).
    Count,
    /// True iff ALL elements satisfy the predicate (i1; short-circuits false).
    All,
    /// True iff ANY element satisfies the predicate (i1; short-circuits true).
    Any,
}

/// How `emit_arr_i64_closure` turns the per-element lambda result into output.
#[derive(Clone, Copy, PartialEq)]
enum ClosureMode {
    /// `arr_map`: dst[i] = lambda(elem); result len = src len.
    Map,
    /// `arr_filter`: keep elem where lambda(elem) != 0; result len = #kept.
    Filter,
    /// `arr_take_while`: keep the leading prefix while lambda(elem) != 0; stop
    /// (keep nothing further) at the first element that fails.
    TakeWhile,
    /// `arr_drop_while`: skip the leading prefix while lambda(elem) != 0; once an
    /// element fails, keep it and every element after.
    DropWhile,
}

/// Reduction kind for `emit_arr_i64_loop` — a counted loop over an i64 slice.
enum ArrReduce<'ctx> {
    /// Σ of all elements (i64 result).
    Sum,
    /// Whether any element equals the needle (i1 result).
    Contains(inkwell::values::IntValue<'ctx>),
    /// Max / min of the elements (i64 result). `true` = max. Panics (exit 101,
    /// matching the interpreter) on an empty array.
    Extreme { is_max: bool },
    /// Arithmetic mean of the elements (f64 result): Σ / len, or 0.0 for empty
    /// (matching the interpreter, which does NOT panic on an empty mean).
    Mean,
    /// Index of the max/min element (i64 result). `true` = argmax. Panics
    /// (exit 101) on an empty array, matching the interpreter.
    ArgExtreme { is_max: bool },
    /// Index of the FIRST element equal to the needle, or -1 if none (i64
    /// result). Empty array → -1 (no panic), matching the interpreter.
    IndexOf(inkwell::values::IntValue<'ctx>),
}

/// AX-75: identifies a function's shared `__axon_arith_panic` block: the
/// function, the fault kind (0 overflow / 1 div0 / 2 rem0), the operator
/// glyph and the operand bit width.
pub(super) type ArithPanicKey<'ctx> = (FunctionValue<'ctx>, i64, &'static str, u32);

/// AX-75: a shared `__axon_arith_panic` block and, for an overflow block, the
/// phis that carry the faulting operands `a` and `b` in from each check.
/// AX-79: for `+`/`-` the first phi carries the op's WRAPPED result instead
/// of `a` (see [`lhs_from_wrapped`]); the block recovers `a` from it.
#[derive(Clone, Copy)]
pub(super) struct ArithPanicBlock<'ctx> {
    block: inkwell::basic_block::BasicBlock<'ctx>,
    operands: Option<(
        inkwell::values::PhiValue<'ctx>,
        inkwell::values::PhiValue<'ctx>,
    )>,
}

/// AX-79: whether an overflow check of `op_glyph` hands its shared panic
/// block the op's wrapped result `r` rather than its left operand `a`. For
/// `+` and `-` the block recovers `a` exactly as `r - b` / `r + b` (two's
/// complement at the operand width: `r = a ± b mod 2^w`, so `r ∓ b = a mod
/// 2^w`, and `a` fits the width), so the message is unchanged. The point is
/// the hot path: `r` is live past the check anyway (it is the op's value),
/// while `a` is usually dead there, so passing `a` kept a copy of it alive
/// across every check. In a reduction `acc = acc + v` that copy is one `mov`
/// per element (the `add` overwrites `acc`'s register). `*` has no such
/// inverse (`r / b` is not `a` once the product wrapped), so it passes `a`.
fn lhs_from_wrapped(op_glyph: &str) -> bool {
    matches!(op_glyph, "+" | "-")
}

/// AX-70: how `emit_arith_guard` treats a checked op's fault predicate.
pub(super) enum ArithMode<'ctx> {
    /// Branch to the shared panic block (every op outside a speculated `if`).
    Checked,
    /// Speculating an `if` arm (`emit_if_speculated`): record the fault and
    /// fall through with the wrapped value; the caller selects the arms'
    /// faults and re-runs the arm checked if the selected one is set.
    Collect(Speculation<'ctx>),
}

/// AX-70: the faults of one speculated `if` arm, ORed by `fault`.
#[derive(Default)]
pub(super) struct Speculation<'ctx> {
    /// Overflow flags of ops lowered through an intrinsic.
    flags: Vec<inkwell::values::IntValue<'ctx>>,
    /// `(root, lo, hi)`: the arm faults unless `lo <= root <= hi`.
    domains: Vec<(inkwell::values::IntValue<'ctx>, i128, i128)>,
    /// `(value, root, a, c)`: `value == a * root + c` while `root` is in its
    /// domain.
    affine: Vec<(
        inkwell::values::IntValue<'ctx>,
        inkwell::values::IntValue<'ctx>,
        i128,
        i128,
    )>,
}

impl<'ctx> Speculation<'ctx> {
    /// The i1 "some op of the arm overflowed", `None` when none can.
    fn fault(
        self,
        b: &inkwell::builder::Builder<'ctx>,
        i64_ty: inkwell::types::IntType<'ctx>,
    ) -> Option<inkwell::values::IntValue<'ctx>> {
        const MIN: i128 = i64::MIN as i128;
        const MAX: i128 = i64::MAX as i128;
        let ranges = self.domains.into_iter().filter_map(|(root, lo, hi)| {
            if lo == MIN && hi == MAX {
                return None;
            }
            if lo > hi {
                return Some(i64_ty.get_context().bool_type().const_all_ones());
            }
            // lo <= root <= hi  <=>  (root - lo) <=u (hi - lo)
            let lo_c = i64_ty.const_int(lo as i64 as u64, true);
            let off = build_wrappers::w_int_sub(b, root, lo_c, "spec_off");
            let span = i64_ty.const_int((hi - lo) as u64, false);
            Some(build_wrappers::w_int_compare(
                b,
                IntPredicate::UGT,
                off,
                span,
                "spec_range",
            ))
        });
        let all: Vec<_> = self.flags.into_iter().chain(ranges).collect();
        all.into_iter()
            .reduce(|x, y| build_wrappers::w_or(b, x, y, "spec_ovf"))
    }
}

/// `floor(n / d)` for `d != 0`.
fn floor_div(n: i128, d: i128) -> i128 {
    let q = n / d;
    if n % d != 0 && ((n < 0) != (d < 0)) {
        q - 1
    } else {
        q
    }
}

/// `ceil(n / d)` for `d != 0`.
fn ceil_div(n: i128, d: i128) -> i128 {
    -floor_div(-n, d)
}

impl<'ctx> super::Codegen<'ctx> {
    // ── Expression emission ───────────────────────────────────────────────────

    /// Core expression emitter. Returns the LLVM value (or None for Unit/void).
    pub(super) fn emit_expr(
        &mut self,
        expr: &ast::Expr,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        match expr {
            // ── Literal ──────────────────────────────────────────────────────
            ast::Expr::Literal(lit) => Some(self.emit_literal(lit)),

            // Phase 6: a `with handler { … } { body }`. Native codegen does NOT
            // yet lower handler discharge/`resume` (the interpreter does). If the
            // handler would actually INTERCEPT a builtin effect performed in the
            // body, erasing it to the body would silently ship WRONG output
            // (e.g. a print the interpreter suppresses would run natively) — an
            // I-2 violation. So we REFUSE such a program honestly with E0910
            // instead of miscompiling it. An INERT handler (nothing in the body
            // performs a handled builtin effect — e.g. it wraps pure code or a
            // synthetic-row user fn) is genuinely equivalent to its body and is
            // erased as before, keeping the example corpus building natively.
            ast::Expr::WithHandler { handler, body } => {
                if !crate::effects::handler_intercepts_effect(
                    &self.transitive_effects,
                    handler,
                    body,
                ) {
                    // Inert handler — nothing in the body performs a handled
                    // effect. Erasing to the body is exactly equivalent.
                    return self.emit_expr(body, fn_val);
                }
                // The handler genuinely intercepts. If it is in the narrow
                // tail-resumptive direct-builtin subset, LOWER it: push the arms
                // as a compile-time frame so `emit_call` substitutes a handled
                // builtin's call with the arm's `resume(v)` value, then emit the
                // body. Otherwise REFUSE honestly (E0910) — never miscompile.
                if let ast::HandlerExpr::Inline { arms, .. } = handler.as_ref() {
                    if crate::effects::handler_is_tail_resumptive_lowerable(handler, body) {
                        self.handler_ctx.push(arms.clone());
                        let v = self.emit_expr(body, fn_val);
                        self.handler_ctx.pop();
                        return v;
                    }
                }
                let msg =
                    "codegen error [E0910]: native codegen does not yet lower this effect-handler \
                     (`resume`) shape — only an inline, tail-resumptive handler over a direct \
                     builtin is lowered; this one is outside that subset. Run it under the \
                     interpreter (`axon run`)."
                        .to_string();
                self.record_error(msg);
                self.emit_expr(body, fn_val)
            }

            // ── Identifier (load from local) ─────────────────────────────────
            ast::Expr::Ident(name) => {
                if let Some((ptr, llvm_ty)) = self.locals.get(name).cloned() {
                    let val = build_wrappers::w_load(&self.ir.builder, llvm_ty, ptr, name);
                    return Some(val);
                }
                // Fall back to checking module-level comptime constants.
                if let Some(cv) = self.comptime_env.get(name).cloned() {
                    return Some(self.comptime_val_to_llvm(&cv));
                }
                // AX-25: a top-level, non-generic user fn named as a VALUE is a
                // capture-free closure (see `emit_fn_value`). Builtins, generic
                // fns and a fn that shadows a builtin are not values (resolver
                // E0306), so no other function name is lowered here.
                if self
                    .fndefs
                    .get(name)
                    .is_some_and(|f| f.generic_params.is_empty())
                    && self.functions.contains_key(name)
                {
                    return self.emit_fn_value(name);
                }
                // Closure-env fallback: if we're emitting a lambda body and the
                // resolver listed `name` as a capture, load it from the env
                // struct via GEP. The primary path (see Lambda handler) already
                // binds capture field-pointers into `self.locals`; this is a
                // safety net for resolver gaps and AST rewrites that introduce
                // new identifiers after `fill_captures` ran.
                let env_lookup: Option<(PointerValue<'ctx>, StructType<'ctx>, u32)> = self
                    .current_lambda_env
                    .as_ref()
                    .and_then(|(env_ptr, env_ty, idx_map)| {
                        idx_map.get(name).map(|&idx| (*env_ptr, *env_ty, idx))
                    });
                if let Some((env_ptr, env_ty, idx)) = env_lookup {
                    let field_ptr = self
                        .ir
                        .builder
                        .build_struct_gep(env_ty, env_ptr, idx, name)
                        .unwrap();
                    let i64_ty = self.ir.context.i64_type();
                    let val = self.ir.builder.build_load(i64_ty, field_ptr, name).unwrap();
                    return Some(val);
                }
                // A binding that was never created because its value or type
                // could not be lowered (AX-45). Its refusal is the real
                // diagnostic; E0701 here would call a valid name unknown.
                if let Some(deferred) = self.poisoned.get(name).cloned() {
                    match deferred {
                        Some(msg) => self.record_error(msg),
                        // Already explained by a recorded refusal: count the
                        // read as that refusal, so a caller checking "did this
                        // sub-expression refuse?" does not add a follow-on.
                        None => self.errors_reported += 1,
                    }
                    return None;
                }
                // Genuinely unknown identifier. Record it in `codegen_errors`,
                // not just on stderr: the build pipeline decides whether to
                // abort by consulting that list, so a printed-but-unrecorded
                // error let the build PRINT `codegen error [E0701]` and then
                // emit a binary anyway. `let f = char_is_space  f(" ")` (a
                // builtin is not a first-class value) is diagnosed by both
                // engines, yet the interpreter panics while the binary this
                // produced exited 0 in silence -- a divergence on a program the
                // compiler had already rejected.
                let msg = format!(
                    "codegen error [E0701]: identifier '{name}' not found in current scope"
                );
                self.record_error(msg);
                None
            }

            // ── Let / Own / RefBind ──────────────────────────────────────────
            ast::Expr::Let { name, value, ty }
            | ast::Expr::Own { name, value, ty }
            | ast::Expr::RefBind { name, value, ty } => {
                // Prefer the EXPLICIT type annotation when present — the value
                // alone can't always be fully inferred. Critically for
                // `let r: Result<i64, str> = Ok(7)`: `infer_expr_sem_type(Ok(7))`
                // yields `Result<i64, Unknown>` (the value can't reveal the Err
                // type), so a later `match r { Err(e) => … }` would extract the
                // Err payload with the wrong type and fail IR verification. The
                // annotation carries the full `Result<i64, str>`.
                let sem_ty = ty
                    .as_ref()
                    .map(|t| self.axon_type_to_semantic(t))
                    .or_else(|| self.let_value_sem_type(value));
                // When the annotation is a Result<T,E>, set current_result_types
                // around the VALUE emission so `emit_result` allocates the full
                // canonical union layout `{ i1, [max(sizeof T, sizeof E)] }`
                // instead of the value-only fallback `{ i1, sizeof(Ok-value) }`.
                // Without this, `let r: Result<i64,str> = Ok(1)` lays r out as
                // `{i1,i64}` (8-byte payload), too small for a later `Err(str)`
                // (16 bytes) — a reassignment then stored a wrong-sized payload
                // and the match read GARBAGE at exit 0 (I-9), and passing r to a
                // fn expecting the full layout failed IR verification.
                let saved_rt = self.current_result_types.clone();
                let saved_oi = self.current_option_inner.clone();
                // The annotation may be the sum type directly, OR a slice of it
                // (`let a: [Result<i64,str>] = [Ok(1), Err("x")]`) — in the slice
                // case each ELEMENT is the sum type, so unwrap one level so the
                // array-literal elements get the right layout (a mismatched-size
                // element array otherwise SIGSEGVs at exit 139, not just IR-fail).
                let target = match &sem_ty {
                    Some(Type::Slice(inner)) => Some((**inner).clone()),
                    other => other.clone(),
                };
                if let Some(Type::Result(ok_ty, err_ty)) = &target {
                    self.current_result_types = Some((*ok_ty.clone(), *err_ty.clone()));
                }
                if let Some(Type::Option(inner)) = &target {
                    self.current_option_inner = Some(*inner.clone());
                }
                let errors_before = self.errors_reported;
                let val = self.emit_expr_owned(value, fn_val, CopySink::Local(name.as_str()));
                self.current_result_types = saved_rt;
                self.current_option_inner = saved_oi;
                // A Unit value binds nothing. If `name` SHADOWS an existing
                // local, later reads would silently see the OLD value (AX-24):
                // refuse that unless the value already reported its own error.
                // Otherwise the name is poisoned (AX-45), so a later read
                // reports the real cause instead of E0701 on a valid name.
                let Some(val) = val else {
                    if self.errors_reported != errors_before {
                        // The value's own refusal is already recorded.
                        self.poison_binding(name, None);
                    } else if self.locals.contains_key(name) {
                        let msg = format!(
                            "codegen error [E0910]: native codegen could not lower the value \
                             bound to `{name}`, which shadows an earlier `{name}`. The \
                             interpreter supports it; run under `axon run`. Emitting nothing \
                             would leave later reads seeing the old value."
                        );
                        self.record_error(msg);
                    } else {
                        // Harmless while unread; a read is refused then.
                        let msg = format!(
                            "codegen error [E0910]: `{name}` is read, but native codegen \
                             produced no value for its binding. The interpreter supports it; \
                             run under `axon run`."
                        );
                        self.poison_binding(name, Some(msg));
                    }
                    return None;
                };
                // R19 Slice C: when the annotation is a fixed-width integer type
                // (i8/i16/i32/u8/u16/u32), coerce the emitted LLVM value (which
                // `emit_literal` always produces as i64) to the correct narrow LLVM
                // int type. This ensures locals are stored at their declared width so
                // subsequent loads produce narrow IntValues and `emit_binop` selects
                // the correct intrinsic (uadd.with.overflow.i32 etc.), giving
                // byte-identical overflow semantics to the interp (I-2/I-9).
                let val = if let Some(target_sem) = &sem_ty {
                    self.coerce_to_fixed_width(val, target_sem)
                } else {
                    val
                };
                let alloca = build_wrappers::w_alloca(&self.ir.builder, val.get_type(), name);
                build_wrappers::w_store(&self.ir.builder, alloca, val);
                self.locals.insert(name.clone(), (alloca, val.get_type()));
                if let Some(ty) = sem_ty.clone() {
                    self.local_types.insert(name.clone(), ty);
                }
                // AUDIT T37 (finding F061). Record the closure's DECLARED signature
                // so its call site can build a matching indirect-call type and
                // convert the i64-ABI result back. Without this the call site
                // guessed from the argument's own LLVM type, which is UB when the
                // lambda declares something narrower.
                if let ast::Expr::Lambda { params, body, .. } = value.as_ref() {
                    let param_tys: Vec<Option<Type>> = params
                        .iter()
                        .map(|p| p.ty.as_ref().map(|t| self.axon_type_to_semantic(t)))
                        .collect();
                    let ret_ty = self.lambda_body_sem_type(params, body);
                    self.closure_sigs.insert(name.clone(), (param_tys, ret_ty));
                } else {
                    // A rebinding of the name to a non-lambda value (`let f = f0`,
                    // `let f = table[0]`) must not inherit an earlier lambda's
                    // signature; its `Type::Fn` (if any) is in `local_types`.
                    self.closure_sigs.remove(name.as_str());
                }
                // Phase 5: a `let p: T where P = …` annotation carries a refinement
                // obligation — check the bound value at runtime (the codegen dual
                // of the interp Let check; exit 6 on violation, I-2).
                if let Some(ast::AxonType::Named(rn)) = ty {
                    if self.refine_preds.contains_key(rn) {
                        let rn = rn.clone();
                        self.emit_refine_let_check(
                            name,
                            &rn,
                            alloca,
                            val.get_type(),
                            sem_ty,
                            fn_val,
                        );
                    }
                }
                None
            }

            // ── Block ────────────────────────────────────────────────────────
            ast::Expr::Block(stmts) => {
                let mut last = None;
                for stmt in stmts {
                    last = self.emit_expr(&stmt.expr, fn_val);
                }
                last
            }

            // ── Binary operation ─────────────────────────────────────────────
            ast::Expr::BinOp { op, left, right } => {
                if self.bounded_bumps.contains(&(expr as *const ast::Expr)) {
                    if let Some(v) = self.emit_bounded_bump(left, right, fn_val) {
                        return Some(v);
                    }
                }
                // Layer-2 ASI: if either operand is `Uncertain<T>`, route through
                // the dedicated emitter that propagates `min(c1, c2)` confidence.
                let lt_sem = self.infer_expr_sem_type(left);
                let rt_sem = self.infer_expr_sem_type(right);
                let is_unc = |t: &Option<Type>| matches!(t, Some(Type::Uncertain(_)));
                if is_unc(&lt_sem) || is_unc(&rt_sem) {
                    return self.emit_binop_uncertain(op, left, right, &lt_sem, &rt_sem, fn_val);
                }
                // Layer-2 ASI: a `Temporal<T>` operand unwraps to its present
                // value (field 0) and operates as a plain `T` — a plain result,
                // no propagation (mirrors the interp's Temporal binop path). Lets
                // `t > 5` / `t + n` compile instead of an IR type mismatch.
                let is_temp = |t: &Option<Type>| matches!(t, Some(Type::Temporal(_)));
                if is_temp(&lt_sem) || is_temp(&rt_sem) {
                    let mut lhs = self.emit_expr(left, fn_val)?;
                    let mut rhs = self.emit_expr(right, fn_val)?;
                    if is_temp(&lt_sem) {
                        if let BasicValueEnum::StructValue(sv) = lhs {
                            lhs = self.ir.builder.build_extract_value(sv, 0, "temp_l").ok()?;
                        }
                    }
                    if is_temp(&rt_sem) {
                        if let BasicValueEnum::StructValue(sv) = rhs {
                            rhs = self.ir.builder.build_extract_value(sv, 0, "temp_r").ok()?;
                        }
                    }
                    // The inner T from whichever side is Temporal.
                    let inner_ty = match (&lt_sem, &rt_sem) {
                        (Some(Type::Temporal(t)), _) => (**t).clone(),
                        (_, Some(Type::Temporal(t))) => (**t).clone(),
                        _ => Type::I64,
                    };
                    return Some(self.emit_binop(op, lhs, rhs, &inner_ty));
                }
                // Enum `==`/`!=` lowers to a TAG comparison when that is exact:
                // the question cannot be "are these two values of the same
                // PAYLOAD-carrying variant equal?" (`Op::Zero == Op::Zero`,
                // `Op::Add{..} != Op::Zero`, real code in
                // `examples/feature_tour.ax`). Otherwise it compares the
                // payloads as the interpreter does (`emit_value_eq`), and when
                // a payload field has a type that cannot be compared faithfully
                // it refuses: tag-compare alone answered `Op::Add{n:1} ==
                // Op::Add{n:2}` with `true`, a silent wrong answer.
                if matches!(op, ast::BinOp::Eq | ast::BinOp::NotEq) {
                    let enum_name = match (&lt_sem, &rt_sem) {
                        (Some(Type::Enum(n)), _) | (_, Some(Type::Enum(n))) => Some(n.clone()),
                        _ => None,
                    };
                    if let Some(n) = enum_name.filter(|n| !self.enum_eq_is_exact(n, left, right)) {
                        let enum_ty = Type::Enum(n.clone());
                        if self.value_eq_supported(&enum_ty, &mut std::collections::HashSet::new())
                        {
                            let l = self.emit_expr(left, fn_val)?;
                            let r = self.emit_expr(right, fn_val)?;
                            if let Some(eq) = self.emit_value_eq(l, r, &enum_ty) {
                                let out = if matches!(op, ast::BinOp::NotEq) {
                                    build_wrappers::w_not(&self.ir.builder, eq, "ene")
                                } else {
                                    eq
                                };
                                return Some(out.into());
                            }
                        }
                        let msg = format!(
                            "codegen error [E0910]: native codegen cannot compare `{n}` values: a payload field of `{n}` has a type whose equality it does not lower, and the variants' tags alone cannot decide equality between two values of the same variant. The interpreter compares the fields too; run under `axon run`, or match on the variants and compare the fields explicitly."
                        );
                        self.record_error(msg);
                        return Some(self.ir.context.bool_type().const_int(0, false).into());
                    }
                }
                let lhs = self.emit_expr(left, fn_val)?;
                // `&&` / `||` on a bool SHORT-CIRCUIT (interp `eval_binop`
                // returns on a decided left before evaluating the right). Both
                // operands used to be emitted unconditionally, so
                // `i > 0 && ys[i - 1] > ys[i]` bounds-panicked at `i = 0` and
                // `false && f()` ran `f`'s side effects.
                if let (ast::BinOp::And | ast::BinOp::Or, BasicValueEnum::IntValue(l)) = (op, lhs) {
                    if l.get_type().get_bit_width() == 1 {
                        return self.emit_short_circuit(
                            matches!(op, ast::BinOp::And),
                            l,
                            right,
                            fn_val,
                        );
                    }
                }
                let rhs = self.emit_expr(right, fn_val)?;
                // A NARROW int beside a 64-bit literal must be brought to one
                // width before the op. Inference already permits this pairing
                // (it skips the constrain for sized-int-op-literal), so the
                // program type-checks — and then codegen emitted mismatched
                // operands and LLVM refused the module:
                //
                //   let a: u32 = as_u32(5);  a > 100
                //   -> icmp ugt i32 %a1, i64 100   (IR verification failed)
                //
                // Measured across u8/u32/i32, for comparisons AND arithmetic,
                // so the most natural use of a sized int — comparing it to a
                // number — did not build at all.
                //
                // Only a CONSTANT is adjusted, and only to the other operand's
                // width. Two different-width VARIABLES are left alone: that is
                // a genuine type error and silently coercing it would hide one.
                let (lhs, rhs) = match (lhs, rhs) {
                    (BasicValueEnum::IntValue(l), BasicValueEnum::IntValue(r))
                        if l.get_type().get_bit_width() != r.get_type().get_bit_width() =>
                    {
                        let lw = l.get_type().get_bit_width();
                        let rw = r.get_type().get_bit_width();
                        if r.is_const() && rw > lw {
                            let v = r.get_zero_extended_constant().unwrap_or(0);
                            (l.into(), l.get_type().const_int(v, false).into())
                        } else if l.is_const() && lw > rw {
                            let v = l.get_zero_extended_constant().unwrap_or(0);
                            (r.get_type().const_int(v, false).into(), r.into())
                        } else {
                            (l.into(), r.into())
                        }
                    }
                    other => other,
                };
                // `[T] + [T]` is concatenation into a fresh array (interp
                // `eval_binop_vals`: `(Add, Array(a), Array(b))`). Any element
                // type with a layout lowers; the `emit_binop` refusal remains
                // for one without.
                if matches!(op, ast::BinOp::Add) {
                    if let Some(Type::Slice(inner)) = lt_sem.as_ref().or(rt_sem.as_ref()) {
                        let inner = (**inner).clone();
                        if let Some(v) = self.emit_arr_concat_any(lhs, rhs, &inner, fn_val) {
                            return Some(v);
                        }
                    }
                }
                // AX-77: an i64 op whose operand ranges keep the result in i64
                // (`ranges::no_overflow_ops`) cannot overflow: no intrinsic,
                // fault branch or continuation block. Only when inference
                // says i64: a u64 op wraps, so its ranges mean nothing here.
                let inferred_i64 = matches!(lt_sem.as_ref().or(rt_sem.as_ref()), Some(Type::I64));
                if let (true, BasicValueEnum::IntValue(l), BasicValueEnum::IntValue(r)) =
                    (inferred_i64, lhs, rhs)
                {
                    if l.get_type().get_bit_width() == 64
                        && r.get_type().get_bit_width() == 64
                        && self.no_overflow_ops.contains(&(expr as *const ast::Expr))
                    {
                        let b = &self.ir.builder;
                        let v = match op {
                            ast::BinOp::Add => b.build_int_nsw_add(l, r, "add"),
                            ast::BinOp::Sub => b.build_int_nsw_sub(l, r, "sub"),
                            _ => b.build_int_nsw_mul(l, r, "mul"),
                        };
                        return v.ok().map(Into::into);
                    }
                }
                // Prefer the semantic type from inference (distinguishes u32/u64
                // from i32/i64) then fall back to the LLVM-level value hint.
                let ty = lt_sem
                    .or(rt_sem)
                    .unwrap_or_else(|| self.value_type_hint(&lhs));
                Some(self.emit_binop(op, lhs, rhs, &ty))
            }

            // ── Unary operation ──────────────────────────────────────────────
            ast::Expr::UnaryOp { op, operand } => {
                let val = self.emit_expr(operand, fn_val)?;
                match op {
                    ast::UnaryOp::Neg => match val {
                        BasicValueEnum::IntValue(i) => {
                            let neg = build_wrappers::w_int_neg(&self.ir.builder, i, "neg");
                            Some(neg.into())
                        }
                        BasicValueEnum::FloatValue(f) => {
                            let neg = build_wrappers::w_float_neg(&self.ir.builder, f, "fneg");
                            Some(neg.into())
                        }
                        _ => None,
                    },
                    ast::UnaryOp::Not => match val {
                        BasicValueEnum::IntValue(i) => {
                            let r = build_wrappers::w_not(&self.ir.builder, i, "not");
                            Some(r.into())
                        }
                        _ => None,
                    },
                    ast::UnaryOp::Ref => {
                        // Reference is currently a no-op at the LLVM level: all
                        // values are passed by value (i64-wide) and the borrow
                        // checker enforces aliasing rules at the AST level.
                        // True address-taking requires a re-design of the local
                        // ABI (alloca-everywhere or escape analysis) — tracked
                        // for a future phase rather than emitted as a stub here.
                        Some(val)
                    }
                    ast::UnaryOp::RefMut => {
                        // AX-08: `&mut a` is lowered only as the argument of a
                        // `&mut [T]` parameter (`emit_call`, which passes the
                        // slot's address). The checker (E0605) rejects every
                        // other position, so reaching here is a refusal, never
                        // a silent by-value copy.
                        let msg = "codegen error [E0910]: `&mut` outside the argument of a \
                                   `&mut [T]` parameter cannot be lowered natively."
                            .to_string();
                        self.record_error(msg);
                        None
                    }
                    ast::UnaryOp::BitNot => match val {
                        BasicValueEnum::IntValue(i) => {
                            // LLVM `not` on an integer flips all bits — identical
                            // to C's `~` operator.
                            let r = build_wrappers::w_not(&self.ir.builder, i, "bitnot");
                            Some(r.into())
                        }
                        _ => None,
                    },
                }
            }

            // ── Function call ─────────────────────────────────────────────────
            // R3b: codegen drops the per-call `tier:`. The old comment here said
            // this was safe because "native AI calls aren't in the codegen path"
            // — which was simply false: `ai_complete` is fully lowered in
            // codegen/builtins.rs. Dropping the tier meant a `tier: "cheap"` call
            // silently routed to the default (sonnet) natively while the
            // interpreter routed it to haiku (AUDIT T46 / F062).
            //
            // Dropping it here is now sound only because the refusal scan in
            // mod.rs REFUSES (E0910) any fn whose body carries a per-call
            // `tier:`, so no such program reaches this point.
            ast::Expr::Call { callee, args, .. } => self.emit_call(callee, args, fn_val),

            // ── Method call — dispatches to mangled `TypeName__method` fn ──────
            ast::Expr::MethodCall {
                receiver,
                method,
                args,
            } => self.emit_method_call(receiver, method, args, fn_val),

            // ── If / else ─────────────────────────────────────────────────────
            ast::Expr::If { cond, then, else_ } => {
                let cond_val = self.emit_expr(cond, fn_val)?;
                let cond_int = match cond_val {
                    BasicValueEnum::IntValue(i) => i,
                    // An `Uncertain<bool>` condition (`if a > 5` where `a` is
                    // Uncertain — the comparison stays Uncertain `{bool,f64,i64}`)
                    // branches on its inner bool (field 0); confidence is
                    // irrelevant to control flow. Matches the interpreter.
                    BasicValueEnum::StructValue(sv) => {
                        match self.ir.builder.build_extract_value(sv, 0, "unc_cond") {
                            Ok(BasicValueEnum::IntValue(i)) => i,
                            _ => return None,
                        }
                    }
                    _ => return None,
                };
                self.emit_if(cond_int.into(), then, else_.as_deref(), fn_val)
            }

            // ── Match ─────────────────────────────────────────────────────────
            ast::Expr::Match { subject, arms } => {
                let subj_sem_ty = self.infer_expr_sem_type(subject);
                let errors_before = self.errors_reported;
                // `()` and `_` test true without reading the subject and bind nothing.
                let reads_no_subject = |p: &ast::Pattern| {
                    matches!(p, ast::Pattern::Wildcard)
                        || matches!(p, ast::Pattern::Tuple(ps) if ps.is_empty())
                };
                let subj_val = match self.emit_expr(subject, fn_val) {
                    Some(v) => v,
                    // The subject's lowering refused: already reported.
                    None if self.errors_reported != errors_before => return None,
                    // LF-1: a value-less (unit) subject whose arms never read it:
                    // a placeholder stands in for it, the first arm whose guard
                    // holds runs (as in the interpreter), never a skipped `match`.
                    None if arms.iter().all(|a| reads_no_subject(&a.pattern)) => {
                        self.ir.context.i8_type().const_zero().into()
                    }
                    // Any other pattern would bind or test the placeholder.
                    None => {
                        self.record_error(
                            "codegen error [E0910]: native codegen cannot match on a value-less \
                             (unit) subject with this pattern. The interpreter supports it; run \
                             under `axon run`."
                                .to_string(),
                        );
                        return None;
                    }
                };
                // Temporarily override current_result_types when matching a Result,
                // so pattern binding can extract typed payloads from the union.
                let saved_result_types = self.current_result_types.clone();
                if let Some(Type::Result(ok_ty, err_ty)) = &subj_sem_ty {
                    self.current_result_types = Some((*ok_ty.clone(), *err_ty.clone()));
                }
                let result = self.emit_match(subj_val, arms, fn_val, subj_sem_ty.as_ref());
                self.current_result_types = saved_result_types;
                result
            }

            // ── ? operator ────────────────────────────────────────────────────
            ast::Expr::Question(inner) => {
                let val = self.emit_expr(inner, fn_val)?;
                // The Ok payload has the OPERAND's Ok type, not the enclosing
                // fn's: `let r = ai_extract_uncertain_i64(s)?` inside a
                // `-> Result<i64, str>` fn yields an `Uncertain<i64>`.
                let inner_ok = match self
                    .sem_type_of_expr(inner)
                    .or_else(|| self.infer_expr_sem_type(inner))
                {
                    Some(Type::Result(ok, _)) => Some(*ok),
                    _ => None,
                };
                Some(self.emit_question(val, inner_ok, fn_val))
            }

            // ── Ok / Err wrappers ─────────────────────────────────────────────
            ast::Expr::Ok(inner) => {
                let val = self.emit_expr_owned(inner, fn_val, CopySink::Always)?;
                Some(self.emit_result(true, val))
            }
            ast::Expr::Err(inner) => {
                let val = self.emit_expr_owned(inner, fn_val, CopySink::Always)?;
                Some(self.emit_result(false, val))
            }

            // ── Some / None wrappers ──────────────────────────────────────────
            ast::Expr::Some(inner) => {
                let val = self.emit_expr_owned(inner, fn_val, CopySink::Always)?;
                let ty = self.value_type_hint(&val);
                Some(self.emit_option(std::option::Option::Some(val), &ty))
            }
            ast::Expr::None => {
                // Use the target Option<T> inner type when known (from a `let
                // o: Option<str> = None` annotation or an Option-typed assign
                // target), so the layout is `{ i1, T }` — not the `{i1,i64}`
                // default that mis-sizes a later `Some(str)` / match.
                let inner = self.current_option_inner.clone().unwrap_or(Type::I64);
                Some(self.emit_option(std::option::Option::None, &inner))
            }

            // ── Return ────────────────────────────────────────────────────────
            ast::Expr::Return(maybe_val) => self.emit_return(maybe_val, fn_val),

            // ── Array literal ─────────────────────────────────────────────────
            ast::Expr::Array(elems) => self.emit_array_lit(elems, fn_val),

            // ── Tuple literal ─────────────────────────────────────────────────
            ast::Expr::Tuple(elems) => self.emit_tuple_lit(elems, fn_val),

            // ── Struct literal: Name { field: expr, ... } ─────────────────────
            ast::Expr::StructLit { name, fields } => self.emit_struct_lit(name, fields, fn_val),

            // ── Field access: receiver.field ──────────────────────────────────
            ast::Expr::FieldAccess { receiver, field } => {
                self.emit_field_access(receiver, field, fn_val)
            }

            // ── Index: receiver[index] ────────────────────────────────────────
            ast::Expr::Index { receiver, index } => {
                self.emit_index(expr, receiver, index, fn_val)
            }

            // ── Spawn: compile lambda then call __axon_spawn(fn_ptr, env_ptr) ──
            ast::Expr::Spawn(inner) => self.emit_spawn(inner, fn_val),

            // ── Comptime: evaluate at compile time, emit LLVM constant ──────────
            ast::Expr::Comptime(inner) => self.emit_comptime_expr(inner),

            // ── Lambda: lower to a named module-level function with closure ABI ─
            //
            // Closure ABI (Phase 4):
            //   - Every lambda function's LLVM signature is:
            //       fn(__env: i8*, param0: i64, param1: i64, ...) -> i64
            //   - If the lambda has captures, we malloc an env struct at the
            //     creation site and populate it with the current values.
            //   - Inside the lambda body, loads of captured names go through
            //     the env struct (GEP + load).
            //   - The result value is a fat-pointer struct `{ i8*, i8* }`:
            //       (fn_ptr, env_ptr)  — env_ptr is null for capture-free lambdas.
            ast::Expr::Lambda {
                params,
                body,
                captures,
            } => self.emit_lambda(params, body, captures, fn_val),

            // ── Select (phase 1: stub) ────────────────────────────────────────
            // ── Select: non-blocking channel dispatch ────────────────────────
            // Lowers to:
            //   chans[n] = { emit_expr(arm.recv) for each arm }
            //   let ready = __axon_select(chans, n)
            //   switch ready -> arm bodies
            ast::Expr::Select(arms) => self.emit_select_expr(arms, fn_val),

            // ── While loop ────────────────────────────────────────────────────
            ast::Expr::While { cond, body } => self.emit_while(cond, body, fn_val),

            // ── While-let loop ───────────────────────────────────────────────
            // `while let <pattern> = <expr> { body }` — compiled as:
            //   loop { val = expr; if !pattern_matches(val) { break }; bind; body }
            ast::Expr::WhileLet {
                pattern,
                expr,
                body,
            } => self.emit_while_let(pattern, expr, body, fn_val),

            // ── For-in range loop ─────────────────────────────────────────────
            // `for i in start..end { body }` or `start..=end` (inclusive).
            ast::Expr::For {
                var,
                start,
                end,
                body,
                inclusive,
            } => self.emit_for_in(var, start, end, body, *inclusive, fn_val),

            // ── Break / Continue ──────────────────────────────────────────────
            // native-parity NP-4: with no loop of this frame open, the
            // interpreter panics at the frame edge (`FrameEdge::
            // loop_control_escape`); native used to emit nothing and run on.
            ast::Expr::Break => {
                if let Some(&(_cont, exit)) = self.loop_stack.last() {
                    build_wrappers::w_br(&self.ir.builder, exit);
                } else {
                    self.emit_loop_control_escape(fn_val);
                }
                None
            }
            ast::Expr::Continue => {
                if let Some(&(cont, _exit)) = self.loop_stack.last() {
                    build_wrappers::w_br(&self.ir.builder, cont);
                } else {
                    self.emit_loop_control_escape(fn_val);
                }
                None
            }

            // ── Assign (rebind existing local without let) ────────────────────
            ast::Expr::Assign { name, value } => {
                // If the target local is a Result<T,E>, emit the new value with
                // current_result_types set so a reassigned `Err(..)`/`Ok(..)`
                // builds the SAME canonical union layout the slot was allocated
                // for. Without this, `r = Err("no")` (str payload) built a
                // `{i1,ptr}` and stored it into the `{i1,[16 x i8]}` slot —
                // mismatched, and the later match read garbage at exit 0 (I-9).
                let saved_rt = self.current_result_types.clone();
                let saved_oi = self.current_option_inner.clone();
                match self.local_types.get(name).cloned() {
                    Some(Type::Result(ok_ty, err_ty)) => {
                        self.current_result_types = Some((*ok_ty, *err_ty));
                    }
                    Some(Type::Option(inner)) => {
                        self.current_option_inner = Some(*inner);
                    }
                    _ => {}
                }
                let errors_before = self.errors_reported;
                let emitted = self.emit_expr_owned(value, fn_val, CopySink::Local(name.as_str()));
                self.current_result_types = saved_rt;
                self.current_option_inner = saved_oi;
                // Every way this can fail to store is REFUSED (E0910, I-2), never
                // skipped: a skipped store leaves the old value in place and the
                // build "succeeds" with a wrong answer (AX-24). A value that
                // reported its own error is not reported twice.
                let reason = match (emitted, self.locals.get(name).copied()) {
                    (Some(val), Some((ptr, _))) => {
                        build_wrappers::w_store(&self.ir.builder, ptr, val);
                        // `let toks = []` records `[Unknown]`; the first
                        // `toks = arr_push(toks, Tok { .. })` reveals the
                        // element type (AX-44). Every slice shares one LLVM
                        // layout and the checker allows one `T`, so filling
                        // in the unknown element only adds information.
                        if let Some(Type::Slice(old)) = self.local_types.get(name) {
                            if Self::type_has_unknown(old) {
                                if let Some(new @ Type::Slice(_)) = self.infer_expr_sem_type(value)
                                {
                                    if !Self::type_has_unknown(&new) {
                                        self.local_types.insert(name.clone(), new);
                                    }
                                }
                            }
                        }
                        None
                    }
                    // A Unit value rebinding a Unit binding: nothing to store.
                    (None, None) if self.errors_reported == errors_before => None,
                    (Some(_), None) => Some("a binding with no native storage"),
                    (None, _) if self.errors_reported == errors_before => {
                        Some("a value that produced no result")
                    }
                    (None, _) => None,
                };
                if let Some(reason) = reason {
                    let msg = format!(
                        "codegen error [E0910]: native codegen does not lower assignment of \
                         {reason} to `{name}`. The interpreter supports it; run under `axon \
                         run`. Emitting nothing would silently discard the write."
                    );
                    self.record_error(msg);
                }
                None
            }

            // Place assignment (`xs[i] = v`, `s.field = v`, and chains of both).
            // Anything `lower_assign_to` cannot lower faithfully is REFUSED with
            // E0910 (I-2) - never dropped: a silently discarded write computes a
            // wrong answer with no error (`examples/asi/rank.ax` sorted nothing).
            ast::Expr::AssignTo { place, value } => {
                if let Err(Some(reason)) = self.lower_assign_to(place, value, fn_val) {
                    let msg = format!(
                        "codegen error [E0910]: native codegen does not lower assignment to \
                         {reason}. The interpreter supports it; run under `axon run`. Emitting \
                         nothing would silently discard the write."
                    );
                    self.record_error(msg);
                }
                None
            }

            // ── FmtStr: lower to a chain of axon_concat calls ────────────────
            ast::Expr::FmtStr { parts } => self.emit_fmt_str(parts, fn_val),

            // ── Inline asm (R17 Slice 1) ──────────────────────────────────────
            ast::Expr::InlineAsm {
                template,
                outputs,
                inputs,
                clobbers,
            } => {
                self.emit_inline_asm(template, outputs, inputs, clobbers);
                None
            }
        }
    }

    /// `l && right` (`is_and`) / `l || right` with the interpreter's
    /// short-circuit: `right` is emitted in its own block, reached only when
    /// `l` does not already decide the result, and a phi joins the two paths.
    fn emit_short_circuit(
        &mut self,
        is_and: bool,
        l: inkwell::values::IntValue<'ctx>,
        right: &ast::Expr,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let bool_ty = self.ir.context.bool_type();
        let lhs_bb = self.ir.builder.get_insert_block()?;
        let rhs_bb = self.ir.context.append_basic_block(fn_val, "sc.rhs");
        let end_bb = self.ir.context.append_basic_block(fn_val, "sc.end");
        // `&&`: a true left needs the right; `||`: a false left does.
        let (on_true, on_false) = if is_and {
            (rhs_bb, end_bb)
        } else {
            (end_bb, rhs_bb)
        };
        build_wrappers::w_cond_br(&self.ir.builder, l, on_true, on_false);

        self.ir.builder.position_at_end(rhs_bb);
        let r = match self.emit_expr(right, fn_val)? {
            BasicValueEnum::IntValue(r) if r.get_type().get_bit_width() == 1 => r,
            BasicValueEnum::IntValue(r) => build_wrappers::w_int_compare(
                &self.ir.builder,
                IntPredicate::NE,
                r,
                r.get_type().const_zero(),
                "sc.rb",
            ),
            _ => {
                let msg = "codegen error [E0910]: native codegen does not lower `&&`/`||` with a non-boolean right operand. The interpreter supports it; run under `axon run`.".to_string();
                self.record_error(msg);
                return None;
            }
        };
        let rhs_end = self.ir.builder.get_insert_block()?;
        let rhs_falls_through = rhs_end.get_terminator().is_none();
        if rhs_falls_through {
            build_wrappers::w_br(&self.ir.builder, end_bb);
        }

        self.ir.builder.position_at_end(end_bb);
        let phi = self.ir.builder.build_phi(bool_ty, "sc").unwrap();
        // The left alone decided: `false` for `&&`, `true` for `||`.
        let decided = bool_ty.const_int(u64::from(!is_and), false);
        phi.add_incoming(&[(&decided, lhs_bb)]);
        if rhs_falls_through {
            phi.add_incoming(&[(&r, rhs_end)]);
        }
        Some(phi.as_basic_value())
    }

    /// Record E0910 for a sub-expression whose `None` would otherwise be
    /// skipped (an argument dropped from a call, a field left uninitialised,
    /// a guard ignored): the build must refuse, never emit a wrong program.
    pub(super) fn refuse_unlowered(&mut self, what: &str) {
        let msg = format!(
            "codegen error [E0910]: native codegen could not lower {what}. The interpreter \
             supports it; run under `axon run`. Skipping it would silently compute a wrong answer."
        );
        self.record_error(msg);
    }

    /// Emit an `asm(template : outputs : inputs : clobbers)` expression as an
    /// LLVM inline-asm call. Always returns void (Unit in Axon).
    fn emit_inline_asm(&mut self, template: &str, outputs: &str, inputs: &str, clobbers: &str) {
        // Build the LLVM constraint string.
        // Format: output_constraints,input_constraints,~{clobber1},~{clobber2}
        let mut parts: Vec<String> = Vec::new();
        if !outputs.is_empty() {
            parts.push(outputs.to_string());
        }
        if !inputs.is_empty() {
            parts.push(inputs.to_string());
        }
        if !clobbers.is_empty() {
            for clobber in clobbers.split(',') {
                let c = clobber.trim();
                if !c.is_empty() {
                    if c.starts_with("~{") {
                        parts.push(c.to_string());
                    } else {
                        parts.push(format!("~{{{c}}}"));
                    }
                }
            }
        }
        // Always mark as side-effecting and add ~{memory} as a baseline clobber
        // so the compiler doesn't reorder/eliminate the asm.
        if !parts.iter().any(|p| p == "~{memory}") {
            parts.push("~{memory}".to_string());
        }
        let constraint_str = parts.join(",");
        let void_ty = self.ir.context.void_type();
        let asm_fn_ty = void_ty.fn_type(&[], false);
        let asm_ptr = self.ir.context.create_inline_asm(
            asm_fn_ty,
            template.to_string(),
            constraint_str,
            true,  // sideeffects
            false, // alignstack
            None,  // dialect (None = ATT)
            false, // can_throw
        );
        self.ir
            .builder
            .build_indirect_call(asm_fn_ty, asm_ptr, &[], "asm_call")
            .unwrap();
    }

    /// R17 §12 Q9: define a minimal, self-contained trap directly in this
    /// module — used in place of declaring an external panic-hook symbol for
    /// `--freestanding` builds, since `axon-rt` is never linked into one.
    /// Ignores every argument (no formatting capability without a host
    /// runtime); signals `marker` and then halts forever. The function never
    /// returns (matches the external symbol's noreturn contract the call sites
    /// already assume via a trailing `unreachable`), so no block needs a `ret`.
    ///
    /// R25: the signal and the halt are inline assembly, so both are chosen by
    /// TARGET ARCHITECTURE — there is no architecture-neutral spelling:
    ///
    /// * **x86** (the R17 bare-metal kernel): write `marker` to the QEMU
    ///   debugcon port (0xE9) with `outb`, the same diagnostic convention every
    ///   other R17 example/test uses, then `hlt` in a loop.
    /// * **ARM / thumb** (Cortex-M, the R25 Zephyr target): Cortex-M has NO
    ///   port I/O at all, so there is nothing for `outb` to be — and its
    ///   x86 register constraints (`{dx}`, `{al}`) name registers that do not
    ///   exist on ARM, which made every `--freestanding --target zephyr` build
    ///   die in the backend with `couldn't allocate input reg for constraint
    ///   '{dx}'`. The marker is carried instead in the immediate of a `bkpt`
    ///   (`bkpt #marker`, an 8-bit field that holds an ASCII marker exactly),
    ///   which is visible to a debugger and faults to the Zephyr fault handler
    ///   when none is attached; the halt loop is `wfi`. Nothing external is
    ///   referenced, so the object stays self-contained.
    pub(super) fn synthesize_freestanding_trap(
        &mut self,
        name: &str,
        fn_ty: inkwell::types::FunctionType<'ctx>,
        marker: u8,
    ) -> FunctionValue<'ctx> {
        let fn_val = self.ir.module.add_function(name, fn_ty, None);
        let entry = self.ir.context.append_basic_block(fn_val, "entry");
        let halt = self.ir.context.append_basic_block(fn_val, "halt");
        self.ir.builder.position_at_end(entry);

        let void_ty = self.ir.context.void_type();
        let is_arm = self.target_is_arm();

        // ── signal the marker ────────────────────────────────────────────────
        if is_arm {
            // `bkpt #<marker>` — no operands, the marker is an immediate baked
            // into the instruction text (Cortex-M has no port I/O to write to).
            let bkpt_fn_ty = void_ty.fn_type(&[], false);
            let bkpt_asm = self.ir.context.create_inline_asm(
                bkpt_fn_ty,
                format!("bkpt #{marker}"),
                "~{memory}".to_string(),
                true,
                false,
                None,
                false,
            );
            self.ir
                .builder
                .build_indirect_call(bkpt_fn_ty, bkpt_asm, &[], "trap_bkpt")
                .unwrap();
        } else {
            let i16_ty = self.ir.context.i16_type();
            let i8_ty = self.ir.context.i8_type();
            let outb_fn_ty = void_ty.fn_type(&[i16_ty.into(), i8_ty.into()], false);
            let outb_asm = self.ir.context.create_inline_asm(
                outb_fn_ty,
                "outb $1, $0".to_string(),
                "{dx},{al},~{memory}".to_string(),
                true,
                false,
                None,
                false,
            );
            let port = i16_ty.const_int(0xE9, false);
            let val = i8_ty.const_int(marker as u64, false);
            self.ir
                .builder
                .build_indirect_call(
                    outb_fn_ty,
                    outb_asm,
                    &[port.into(), val.into()],
                    "trap_outb",
                )
                .unwrap();
        }
        self.ir.builder.build_unconditional_branch(halt).unwrap();

        // ── halt forever ─────────────────────────────────────────────────────
        self.ir.builder.position_at_end(halt);
        let halt_fn_ty = void_ty.fn_type(&[], false);
        let halt_asm = self.ir.context.create_inline_asm(
            halt_fn_ty,
            if is_arm { "wfi" } else { "hlt" }.to_string(),
            "~{memory}".to_string(),
            true,
            false,
            None,
            false,
        );
        self.ir
            .builder
            .build_indirect_call(halt_fn_ty, halt_asm, &[], "trap_halt")
            .unwrap();
        self.ir.builder.build_unconditional_branch(halt).unwrap();

        fn_val
    }

    /// R17 Slice 2: resolve an atomic builtin's `ordering` argument — which MUST
    /// be a compile-time integer literal (0=relaxed,1=acquire,2=release,
    /// 3=acq_rel,4=seq_cst) — to its LLVM `AtomicOrdering`. A non-literal or
    /// out-of-range value is an E1706 codegen error (returns `None`); the memory
    /// order is fixed in the emitted instruction and is never a runtime value.
    fn atomic_ordering_arg(
        &mut self,
        arg: &ast::Expr,
        builtin: &str,
    ) -> Option<inkwell::AtomicOrdering> {
        use inkwell::AtomicOrdering as O;
        if let ast::Expr::Literal(ast::Literal::Int(n)) = arg {
            let ord = match n {
                0 => O::Monotonic, // relaxed
                1 => O::Acquire,
                2 => O::Release,
                3 => O::AcquireRelease,
                4 => O::SequentiallyConsistent,
                _ => {
                    let msg = format!(
                        "codegen error [E1706]: `{builtin}` ordering argument {n} is out of range \
                         — must be 0=relaxed, 1=acquire, 2=release, 3=acq_rel, or 4=seq_cst"
                    );
                    self.record_error(msg);
                    return None;
                }
            };
            Some(ord)
        } else {
            let msg = format!(
                "codegen error [E1706]: `{builtin}` ordering argument must be a compile-time \
                 integer literal (0=relaxed,1=acquire,2=release,3=acq_rel,4=seq_cst), not a \
                 runtime expression — the memory order is fixed in the emitted instruction"
            );
            self.record_error(msg);
            None
        }
    }

    /// R17 §12 Q7: resolve `fn_addr`'s argument — which MUST be a compile-time string
    /// literal naming a function defined in this program — to that function's
    /// `FunctionValue`. A non-literal argument, or a literal naming no known function,
    /// is an E1707 codegen error (returns `None`), mirroring `atomic_ordering_arg`'s own
    /// E1706 precedent: the address is resolved once at compile time, never a runtime
    /// string lookup (unlike `goal_run`'s dynamic dispatch, which this is NOT — `goal_run`
    /// re-resolves its name argument at RUNTIME against a table of registered adaptive
    /// fns; `fn_addr` needs the actual LLVM symbol, which only exists at compile time).
    fn fn_addr_target(&mut self, arg: &ast::Expr) -> Option<inkwell::values::FunctionValue<'ctx>> {
        let name = match arg {
            ast::Expr::Literal(ast::Literal::Str(s)) => s.clone(),
            _ => {
                let msg = "codegen error [E1707]: `fn_addr` argument must be a compile-time \
                           string literal naming a function defined in this program, not a \
                           runtime expression — the address is resolved once at compile time"
                    .to_string();
                self.record_error(msg);
                return None;
            }
        };
        match self.functions.get(&name).copied() {
            Some(f) => Some(f),
            None => {
                let msg = format!(
                    "codegen error [E1707]: `fn_addr(\"{name}\")` names no function defined in \
                     this program"
                );
                self.record_error(msg);
                None
            }
        }
    }

    // ── Literal emission ──────────────────────────────────────────────────────

    pub(super) fn comptime_val_to_llvm(
        &self,
        cv: &crate::comptime::ComptimeVal,
    ) -> BasicValueEnum<'ctx> {
        use crate::comptime::ComptimeVal;
        match cv {
            ComptimeVal::Int(n) => self.ir.context.i64_type().const_int(*n as u64, true).into(),
            ComptimeVal::Bool(b) => self
                .ir
                .context
                .bool_type()
                .const_int(*b as u64, false)
                .into(),
            ComptimeVal::Float(f) => self.ir.context.f64_type().const_float(*f).into(),
            ComptimeVal::Str(s) => {
                let global =
                    build_wrappers::w_global_string_ptr(&self.ir.builder, s, "comptime_str");
                let i64_ty = self.ir.context.i64_type();
                let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
                let str_ty = self
                    .ir
                    .context
                    .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
                let mut sv = str_ty.get_undef();
                sv = build_wrappers::w_insert_value(
                    &self.ir.builder,
                    sv,
                    i64_ty.const_int(s.len() as u64, false).into(),
                    0,
                    "s_len",
                )
                .into_struct_value();
                sv =
                    build_wrappers::w_insert_value(&self.ir.builder, sv, global.into(), 1, "s_ptr")
                        .into_struct_value();
                sv.into()
            }
        }
    }

    pub(super) fn emit_literal(&self, lit: &ast::Literal) -> BasicValueEnum<'ctx> {
        match lit {
            ast::Literal::Int(n) => {
                self.ir
                    .context
                    .i64_type()
                    .const_int(*n as u64, /*sign_extend=*/ true)
                    .into()
            }
            ast::Literal::Float(f) => self.ir.context.f64_type().const_float(*f).into(),
            // R21 — Decimal literal: a full i128 mantissa. const_int only takes a
            // u64, so build the 128-bit value from its two 64-bit halves via the
            // arbitrary-precision constructor (low word, high word).
            ast::Literal::Decimal(m) => {
                let bits = *m as u128;
                let lo = bits as u64;
                let hi = (bits >> 64) as u64;
                self.ir
                    .context
                    .i128_type()
                    .const_int_arbitrary_precision(&[lo, hi])
                    .into()
            }
            ast::Literal::Bool(b) => self
                .ir
                .context
                .bool_type()
                .const_int(if *b { 1 } else { 0 }, false)
                .into(),
            ast::Literal::Str(s) => {
                // Build a global constant for the string bytes, then construct
                // the { i64, ptr } struct.
                let bytes = s.as_bytes();
                let len_val = self
                    .ir
                    .context
                    .i64_type()
                    .const_int(bytes.len() as u64, false);

                // Create a global byte array for the string data.
                let i8_ty = self.ir.context.i8_type();
                let arr_ty = i8_ty.array_type(bytes.len() as u32 + 1); // null-terminated
                                                                       // Use add_global which auto-dedups by letting LLVM pick unique names.
                let global = self.ir.module.add_global(arr_ty, None, "str_data");
                let byte_vals: Vec<_> = bytes
                    .iter()
                    .chain(std::iter::once(&0u8)) // null terminator
                    .map(|&b| i8_ty.const_int(b as u64, false))
                    .collect();
                global.set_initializer(&i8_ty.const_array(&byte_vals));
                global.set_constant(true);

                let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
                let ptr = global.as_pointer_value();
                let cast_ptr = self
                    .ir
                    .builder
                    .build_pointer_cast(ptr, ptr_ty, "strptr")
                    .unwrap();

                let i64_ty = self.ir.context.i64_type();
                let str_ty = self
                    .ir
                    .context
                    .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
                // Build the struct value via an alloca + stores.
                let alloca = build_wrappers::w_alloca(&self.ir.builder, str_ty.into(), "strlit");
                let len_ptr = self
                    .ir
                    .builder
                    .build_struct_gep(str_ty, alloca, 0, "lenptr")
                    .unwrap();
                build_wrappers::w_store(&self.ir.builder, len_ptr, len_val.into());
                let data_ptr = self
                    .ir
                    .builder
                    .build_struct_gep(str_ty, alloca, 1, "dataptr")
                    .unwrap();
                build_wrappers::w_store(&self.ir.builder, data_ptr, cast_ptr.into());
                build_wrappers::w_load(&self.ir.builder, str_ty.into(), alloca, "strval")
            }
        }
    }

    /// Soundness guard for the v1 INT-valued native dict. After a `__axon_dict_get`
    /// /`_remove` call has written the value's tag to `tag_slot` and returned
    /// `found` (i1): if the found value is NON-INT (tag != 0 — a Str (2) or Float
    /// (1)), codegen cannot reconstruct it here, and reinterpreting the payload as
    /// i64 would SILENTLY return a wrong value (the interpreter returns the str /
    /// float — an I-2 divergence; e.g. a stored 3.14 reads back as its f64 bits
    /// 4614253070214989087). Split the current block and, on the non-int path,
    /// abort via `__axon_msg_panic` (exit 101) with a clear "use `axon run`"
    /// message; the builder is left positioned on the int continuation block.
    /// `who` names the calling builtin. (The non-int-valued *sources* —
    /// `dict_from_str`/`arr_group_by` — stay E0910-refused; this catches the
    /// `dict_set(d,k,<non-int>)` + read path that has no compile-time type signal.)
    fn emit_dict_nonint_value_guard(
        &mut self,
        found: inkwell::values::IntValue<'ctx>,
        tag_slot: PointerValue<'ctx>,
        fn_val: FunctionValue<'ctx>,
        who: &str,
    ) {
        // Defensive: if the current block is already terminated, do nothing.
        if self
            .ir
            .builder
            .get_insert_block()
            .and_then(|b| b.get_terminator())
            .is_some()
        {
            return;
        }
        let i64_ty = self.ir.context.i64_type();
        let tag = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), tag_slot, "dvg_tag")
            .into_int_value();
        // tag 0 = Int (the only natively-readable case); 1 = Float, 2 = Str.
        let is_nonint_tag = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::NE,
            tag,
            i64_ty.const_zero(),
            "dvg_isnonint",
        );
        let is_nonint =
            build_wrappers::w_and(&self.ir.builder, found, is_nonint_tag, "dvg_nonintfound");
        let panic_bb = self.ir.context.append_basic_block(fn_val, "dvg_panic");
        let cont_bb = self.ir.context.append_basic_block(fn_val, "dvg_cont");
        build_wrappers::w_cond_br(&self.ir.builder, is_nonint, panic_bb, cont_bb);
        self.ir.builder.position_at_end(panic_bb);
        let msg = format!(
            "{who}: non-int-valued dicts (str/float) are not supported by native codegen \
             (v1 dict is int-valued) — use `axon run`"
        );
        if let Some(panic_fn) = self.ir.module.get_function("__axon_msg_panic") {
            let g = build_wrappers::w_global_string_ptr(&self.ir.builder, &msg, "dvg_msg");
            let mlen = i64_ty.const_int(msg.len() as u64, false);
            build_wrappers::w_call(&self.ir.builder, panic_fn, &[g.into(), mlen.into()], "");
        }
        build_wrappers::w_unreachable(&self.ir.builder);
        self.ir.builder.position_at_end(cont_bb);
    }

    // ── Binary operation emission ─────────────────────────────────────────────

    /// Emit a guarded branch to `__axon_arith_panic` on the *current* block's
    /// failure edge, then leave the builder positioned at a fresh "ok" block
    /// so the caller can continue emitting the success value. `cond_fail` is the
    /// i1 "the fault happened" predicate. `kind` selects the runtime message (0
    /// overflow / 1 div0 / 2 rem0); `a`/`b` are the operands passed through for
    /// the overflow message (the runtime ignores them for kinds 1/2, which pass
    /// 0). AX-79: an overflow check of `+`/`-` passes the op's wrapped result
    /// as `a` instead ([`lhs_from_wrapped`]); the panic block recovers the
    /// left operand from it.
    ///
    /// AX-75: the failure edge goes to the function's shared panic block for
    /// this kind, glyph and width (`arith_panic_block`); an overflow check
    /// adds its operands to that block's phis. A check costs its predicate
    /// and one branch, not a block, a call and a string global of its own.
    fn emit_arith_guard(
        &mut self,
        cond_fail: inkwell::values::IntValue<'ctx>,
        kind: i64,
        op_glyph: &'static str,
        a: inkwell::values::IntValue<'ctx>,
        b: inkwell::values::IntValue<'ctx>,
    ) {
        if let ArithMode::Collect(spec) = &mut self.arith_mode {
            // Only overflow is speculated: a div/rem guard protects the
            // instruction after it (`is_speculable` admits no such guard).
            debug_assert_eq!(kind, 0, "a speculated arm reached a div/rem guard");
            spec.flags.push(cond_fail);
            return;
        }
        let cur_block = match self.ir.builder.get_insert_block() {
            Some(b) if b.get_terminator().is_none() => b,
            _ => return,
        };
        let llvm_fn = match cur_block.get_parent() {
            Some(f) => f,
            None => return,
        };
        let Some(shared) = self.arith_panic_block(llvm_fn, kind, op_glyph, a.get_type()) else {
            return; // runtime extern absent — leave the raw op (defensive)
        };
        let ok_bb = self.ir.context.append_basic_block(llvm_fn, "arith_ok");
        // The first guard to use the shared block appended it just before
        // `ok_bb`: put the continuation first so it stays the fall-through
        // (an unoptimised build lays blocks out in order, and the hot path
        // would otherwise take an extra `jmp` per op).
        if shared.block.get_next_basic_block() == Some(ok_bb) {
            let _ = ok_bb.move_before(shared.block);
        }
        // cond_fail ? panic : ok
        build_wrappers::w_cond_br(&self.ir.builder, cond_fail, shared.block, ok_bb);
        if let Some((pa, pb)) = shared.operands {
            pa.add_incoming(&[(&a, cur_block)]);
            pb.add_incoming(&[(&b, cur_block)]);
        }
        self.ir.builder.position_at_end(ok_bb);
    }

    /// AX-75: the function's shared `__axon_arith_panic` block for `kind`,
    /// `op_glyph` and operand type `ty`, built on first use: phis for the
    /// operands (overflow only; sign-extended to i64 as the runtime expects),
    /// the call with the module's one glyph global, `unreachable`. `None` when
    /// the runtime extern is not declared. AX-79: for `+`/`-` the first phi
    /// is the wrapped result `r` and the left operand passed on is `r - b` /
    /// `r + b` at the operand width ([`lhs_from_wrapped`]).
    fn arith_panic_block(
        &mut self,
        llvm_fn: FunctionValue<'ctx>,
        kind: i64,
        op_glyph: &'static str,
        ty: inkwell::types::IntType<'ctx>,
    ) -> Option<ArithPanicBlock<'ctx>> {
        let key = (llvm_fn, kind, op_glyph, ty.get_bit_width());
        if let Some(shared) = self.arith_panic_blocks.get(&key) {
            return Some(*shared);
        }
        let panic_fn = self.ir.module.get_function("__axon_arith_panic")?;
        let resume = self.ir.builder.get_insert_block()?;
        let block = self.ir.context.append_basic_block(llvm_fn, "arith_panic");
        self.ir.builder.position_at_end(block);
        let i64_ty = self.ir.context.i64_type();
        let (operands, a_i64, b_i64) = if kind == 0 {
            let wrapped = lhs_from_wrapped(op_glyph);
            let pa = build_wrappers::w_phi(
                &self.ir.builder,
                ty.into(),
                if wrapped { "arith_r" } else { "arith_a" },
            );
            let pb = build_wrappers::w_phi(&self.ir.builder, ty.into(), "arith_b");
            let (a, b) = (
                pa.as_basic_value().into_int_value(),
                pb.as_basic_value().into_int_value(),
            );
            let a = match op_glyph {
                "+" => build_wrappers::w_int_sub(&self.ir.builder, a, b, "arith_a"),
                "-" => build_wrappers::w_int_add(&self.ir.builder, a, b, "arith_a"),
                _ => a,
            };
            // __axon_arith_panic expects i64 for `a` and `b`; sign-extend narrower values.
            let (a, b) = if ty.get_bit_width() < 64 {
                (
                    build_wrappers::w_int_s_extend(&self.ir.builder, a, i64_ty, "a_ext"),
                    build_wrappers::w_int_s_extend(&self.ir.builder, b, i64_ty, "b_ext"),
                )
            } else {
                (a, b)
            };
            (Some((pa, pb)), a, b)
        } else {
            (None, i64_ty.const_zero(), i64_ty.const_zero())
        };
        let op_g = match self.arith_op_globals.get(op_glyph) {
            Some(g) => *g,
            None => {
                let g = build_wrappers::w_global_string_ptr(&self.ir.builder, op_glyph, "arith_op");
                self.arith_op_globals.insert(op_glyph, g);
                g
            }
        };
        let _ = build_wrappers::w_call(
            &self.ir.builder,
            panic_fn,
            &[
                i64_ty.const_int(kind as u64, true).into(),
                op_g.into(),
                i64_ty.const_int(op_glyph.len() as u64, false).into(),
                a_i64.into(),
                b_i64.into(),
            ],
            "",
        );
        build_wrappers::w_unreachable(&self.ir.builder);
        self.ir.builder.position_at_end(resume);
        let shared = ArithPanicBlock { block, operands };
        self.arith_panic_blocks.insert(key, shared);
        Some(shared)
    }

    /// Constant-fold a checked signed-i64 op when BOTH operands are compile-time
    /// constants and the checked operation succeeds (no overflow / no div0).
    /// Returns the folded constant so the caller can skip the runtime guard
    /// entirely — both a perf win and the reason a pure-constant program (e.g.
    /// `21 + 21`) emits NO `__axon_arith_panic` extern. Returns `None` when an
    /// operand isn't constant or the fold would fault (leave it to the runtime
    /// guard, which produces the same panic the interpreter does). Mirrors the
    /// interpreter's checked_add/sub/mul + zero-divisor / wrapping_div.
    fn try_const_fold_int(
        &self,
        op: &ast::BinOp,
        l: inkwell::values::IntValue<'ctx>,
        r: inkwell::values::IntValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let a = l.get_sign_extended_constant()?;
        let b = r.get_sign_extended_constant()?;
        let folded: i64 = match op {
            ast::BinOp::Add => a.checked_add(b)?,
            ast::BinOp::Sub => a.checked_sub(b)?,
            ast::BinOp::Mul => a.checked_mul(b)?,
            ast::BinOp::Div => {
                if b == 0 {
                    return None;
                }
                a.wrapping_div(b)
            }
            ast::BinOp::Rem => {
                if b == 0 {
                    return None;
                }
                a.wrapping_rem(b)
            }
            _ => return None,
        };
        Some(
            self.ir
                .context
                .i64_type()
                .const_int(folded as u64, true)
                .into(),
        )
    }

    /// Emit a bounds guard for an `a[i]` access: if `idx < 0 || idx >= len`,
    /// divert to `__axon_bounds_panic(idx, len)` (exit 101, same message the
    /// interpreter prints), else fall through to the load. Leaves the builder
    /// positioned at the "in-bounds" block. No-op (raw access kept) if the
    /// runtime extern is absent or the current block is already terminated.
    fn emit_bounds_guard(
        &mut self,
        idx: inkwell::values::IntValue<'ctx>,
        len: inkwell::values::IntValue<'ctx>,
    ) {
        let panic_fn = match self.ir.module.get_function("__axon_bounds_panic") {
            Some(f) => f,
            None => return,
        };
        let cur_block = match self.ir.builder.get_insert_block() {
            Some(b) if b.get_terminator().is_none() => b,
            _ => return,
        };
        let llvm_fn = match cur_block.get_parent() {
            Some(f) => f,
            None => return,
        };
        // One unsigned compare: a negative idx wraps to a huge u64 (and `len`
        // is never negative), so `idx as u64 >= len as u64` is exactly
        // `idx < 0 || idx >= len`.
        let oob = build_wrappers::w_int_compare(
            &self.ir.builder,
            IntPredicate::UGE,
            idx,
            len,
            "oob",
        );

        // #301/#302: `len` is a non-negative array length (the unsigned
        // compare above already relies on it). Telling LLVM lets IndVarSimplify
        // / CorrelatedValuePropagation turn `i <u len` into the loop's signed
        // `i < len` exit test and delete the redundant check. Optimized builds
        // only: O0 keeps the IR minimal.
        if self.opt_level != crate::codegen::OptLevel::O0 {
            self.emit_assume_nonneg(len);
        }
        let panic_bb = self.ir.context.append_basic_block(llvm_fn, "bounds_panic");
        let ok_bb = self.ir.context.append_basic_block(llvm_fn, "bounds_ok");
        build_wrappers::w_cond_br_cold_then(
            self.ir.context,
            &self.ir.builder,
            oob,
            panic_bb,
            ok_bb,
        );

        self.ir.builder.position_at_end(panic_bb);
        let _ = build_wrappers::w_call(&self.ir.builder, panic_fn, &[idx.into(), len.into()], "");
        build_wrappers::w_unreachable(&self.ir.builder);

        self.ir.builder.position_at_end(ok_bb);
    }

    /// `llvm.assume(v >=s 0)` at the current insertion point. Best-effort:
    /// silently skipped if the intrinsic can't be resolved.
    pub(super) fn emit_assume_nonneg(&mut self, v: inkwell::values::IntValue<'ctx>) {
        let Some(intr) = inkwell::intrinsics::Intrinsic::find("llvm.assume") else {
            return;
        };
        let Some(decl) = intr.get_declaration(&self.ir.module, &[]) else {
            return;
        };
        let zero = v.get_type().const_zero();
        let Ok(ok) = self
            .ir
            .builder
            .build_int_compare(IntPredicate::SGE, v, zero, "len_nonneg")
        else {
            return;
        };
        let _ = self.ir.builder.build_call(decl, &[ok.into()], "");
    }

    /// Checked `+`/`-`/`*` using the LLVM `llvm.{s,u}{add,sub,mul}.with.overflow`
    /// intrinsics at the operand's native bit-width. Returns the result; on
    /// overflow control never reaches the return — `emit_arith_guard` diverts to
    /// the runtime trap (exit 101), matching the interpreter's checked arithmetic
    /// (I-9). Returns `None` if the intrinsic can't be resolved, so the caller
    /// falls back to the raw (unchecked) op rather than miscompiling.
    pub(super) fn emit_checked_overflow_op(
        &mut self,
        intrinsic_name: &str,
        op_glyph: &'static str,
        l: inkwell::values::IntValue<'ctx>,
        r: inkwell::values::IntValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        // AX-70: in a speculated `if` arm, an op with a constant operand
        // checks overflow as a range test on the value it derives from, so
        // the value stays a plain `add`/`mul` the backend folds into `lea`
        // (the intrinsic's `imul`/`seto` would carry it).
        if matches!(self.arith_mode, ArithMode::Collect(_)) {
            if let Some(v) = self.speculate_const_operand_op(op_glyph, l, r) {
                return Some(v.into());
            }
        }
        let i64_ty = self.ir.context.i64_type();
        let intr = inkwell::intrinsics::Intrinsic::find(intrinsic_name)?;
        let decl = intr.get_declaration(&self.ir.module, &[i64_ty.into()])?;
        let call = build_wrappers::w_call(&self.ir.builder, decl, &[l.into(), r.into()], "ovf");
        let agg = call.try_as_basic_value().basic()?.into_struct_value();
        // Field 0 = result, field 1 = i1 overflow flag.
        let result = build_wrappers::w_extract_value(&self.ir.builder, agg, 0, "ovf_res");
        let flag =
            build_wrappers::w_extract_value(&self.ir.builder, agg, 1, "ovf_flag").into_int_value();
        let a = if lhs_from_wrapped(op_glyph) {
            result.into_int_value()
        } else {
            l
        };
        self.emit_arith_guard(flag, 0, op_glyph, a, r);
        Some(result)
    }

    /// The two's-complement `+`/`-`/`*` for `op_glyph`.
    fn emit_wrapping_arith(
        &self,
        op_glyph: &str,
        l: inkwell::values::IntValue<'ctx>,
        r: inkwell::values::IntValue<'ctx>,
    ) -> BasicValueEnum<'ctx> {
        let b = &self.ir.builder;
        match op_glyph {
            "+" => build_wrappers::w_int_add(b, l, r, "add").into(),
            "-" => build_wrappers::w_int_sub(b, l, r, "sub").into(),
            _ => build_wrappers::w_int_mul(b, l, r, "mul").into(),
        }
    }

    /// AX-70: `l op r` with one constant operand `k`, in a speculated arm.
    /// The other operand `v` is `a * root + c` for some `root` (itself when
    /// it was not made this way), exact while every op on the way stayed in
    /// i64. This op stays in i64 iff `v` lies in an interval, i.e. iff `root`
    /// does, so the arm's checks on one root merge into one interval, and
    /// `3 * x + 1` faults iff `x` leaves `[MIN / 3, (MAX - 1) / 3]`: one
    /// compare. ORing the per-root tests gives exactly the OR of the ops'
    /// overflow flags: the first op to overflow moves `root` out of its
    /// interval. `None` (emit the intrinsic) when neither operand is constant.
    fn speculate_const_operand_op(
        &mut self,
        op_glyph: &str,
        l: inkwell::values::IntValue<'ctx>,
        r: inkwell::values::IntValue<'ctx>,
    ) -> Option<inkwell::values::IntValue<'ctx>> {
        const MIN: i128 = i64::MIN as i128;
        const MAX: i128 = i64::MAX as i128;
        let (v, k, k_left) = match (
            l.get_sign_extended_constant(),
            r.get_sign_extended_constant(),
        ) {
            (None, Some(k)) => (l, k as i128, false),
            (Some(k), None) => (r, k as i128, true),
            _ => return None,
        };
        // The op stays in i64 iff `v` is in `[vlo, vhi]`; it yields `s * v + t`.
        let ((vlo, vhi), (s, t)) = match (op_glyph, k_left) {
            ("+", _) => ((MIN - k, MAX - k), (1, k)),
            ("-", false) => ((MIN + k, MAX + k), (1, -k)),
            ("-", true) => ((k - MAX, k - MIN), (-1, k)),
            ("*", _) if k > 0 => ((ceil_div(MIN, k), floor_div(MAX, k)), (k, 0)),
            ("*", _) if k < 0 => ((ceil_div(MAX, k), floor_div(MIN, k)), (k, 0)),
            ("*", _) => ((MIN, MAX), (0, 0)),
            _ => return None,
        };
        let value = self.emit_wrapping_arith(op_glyph, l, r).into_int_value();
        let ArithMode::Collect(spec) = &mut self.arith_mode else {
            return None;
        };
        let (root, a, c) = spec
            .affine
            .iter()
            .find(|e| e.0 == v)
            .map_or((v, 1, 0), |e| (e.1, e.2, e.3));
        // The interval of `root` that keeps `a * root + c` in `[vlo, vhi]`.
        let (rlo, rhi) = match a {
            a if a > 0 => (ceil_div(vlo - c, a), floor_div(vhi - c, a)),
            a if a < 0 => (ceil_div(vhi - c, a), floor_div(vlo - c, a)),
            _ if (vlo..=vhi).contains(&c) => (MIN, MAX),
            _ => (MAX, MIN), // `v` is a constant out of range: always faults
        };
        match spec.domains.iter_mut().find(|d| d.0 == root) {
            Some(d) => {
                d.1 = d.1.max(rlo);
                d.2 = d.2.min(rhi);
            }
            None => spec.domains.push((root, rlo.max(MIN), rhi.min(MAX))),
        }
        // `value = s * (a * root + c) + t`; past 2^64 the interval math could
        // overflow i128, so such a value starts its own chain instead.
        let lim = 1i128 << 64;
        if let (Some(a2), Some(c2)) = (s.checked_mul(a), s.checked_mul(c).map(|x| x + t)) {
            if a2.abs() <= lim && c2.abs() <= lim {
                spec.affine.push((value, root, a2, c2));
            }
        }
        Some(value)
    }

    /// Width-parametric variant of `emit_checked_overflow_op` for narrow integer
    /// types (8/16/32-bit signed or unsigned). Uses the LLVM intrinsic on the
    /// operand's native width — byte-identical overflow semantics to the
    /// interpreter's `sized_checked_{add,sub,mul}` (I-2/I-9, R19 Slice C).
    /// Returns `None` if the intrinsic is unavailable (caller falls back to raw op).
    fn emit_checked_overflow_op_narrow(
        &mut self,
        intrinsic_name: &str,
        op_glyph: &'static str,
        l: inkwell::values::IntValue<'ctx>,
        r: inkwell::values::IntValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let int_ty = l.get_type(); // e.g. i8 / i16 / i32
        let intr = inkwell::intrinsics::Intrinsic::find(intrinsic_name)?;
        let decl = intr.get_declaration(&self.ir.module, &[int_ty.into()])?;
        let call = build_wrappers::w_call(&self.ir.builder, decl, &[l.into(), r.into()], "ovfn");
        let agg = call.try_as_basic_value().basic()?.into_struct_value();
        let result = build_wrappers::w_extract_value(&self.ir.builder, agg, 0, "ovfn_res");
        let flag =
            build_wrappers::w_extract_value(&self.ir.builder, agg, 1, "ovfn_flag").into_int_value();
        let a = if lhs_from_wrapped(op_glyph) {
            result.into_int_value()
        } else {
            l
        };
        self.emit_arith_guard(flag, 0, op_glyph, a, r);
        Some(result)
    }

    /// Checked unsigned div/rem for narrow integer types (8/16/32-bit).
    /// Guards divisor == 0 → runtime panic (exit 101), matching the interp's
    /// `sized_div`/`sized_rem` (I-2/I-9, R19 Slice C).
    fn emit_checked_unsigned_div_rem_narrow(
        &mut self,
        is_rem: bool,
        l: inkwell::values::IntValue<'ctx>,
        r: inkwell::values::IntValue<'ctx>,
    ) -> BasicValueEnum<'ctx> {
        let int_ty = l.get_type();
        let zero = int_ty.const_zero();
        // AX-74: a non-zero constant divisor needs no zero check.
        if !matches!(r.get_zero_extended_constant(), Some(c) if c != 0) {
            let is_zero = build_wrappers::w_int_compare(
                &self.ir.builder,
                IntPredicate::EQ,
                r,
                zero,
                "udivzero",
            );
            self.emit_arith_guard(
                is_zero,
                if is_rem { 2 } else { 1 },
                if is_rem { "%" } else { "/" },
                l,
                r,
            );
        }
        if is_rem {
            build_wrappers::w_int_unsigned_rem(&self.ir.builder, l, r, "uremn").into()
        } else {
            build_wrappers::w_int_unsigned_div(&self.ir.builder, l, r, "udivn").into()
        }
    }

    /// Checked signed div/rem for narrow integer types (8/16/32-bit signed).
    /// Guards divisor == 0 → runtime panic, matching interp's `sized_div`/
    /// `sized_rem` signed path (I-2/I-9, R19 Slice C).
    fn emit_checked_signed_div_rem_narrow(
        &mut self,
        is_rem: bool,
        l: inkwell::values::IntValue<'ctx>,
        r: inkwell::values::IntValue<'ctx>,
    ) -> BasicValueEnum<'ctx> {
        let int_ty = l.get_type();
        let zero = int_ty.const_zero();
        // AX-74: a non-zero constant divisor needs no zero check.
        if !matches!(r.get_zero_extended_constant(), Some(c) if c != 0) {
            let is_zero = build_wrappers::w_int_compare(
                &self.ir.builder,
                IntPredicate::EQ,
                r,
                zero,
                "sdivzero",
            );
            self.emit_arith_guard(
                is_zero,
                if is_rem { 2 } else { 1 },
                if is_rem { "%" } else { "/" },
                l,
                r,
            );
        }
        if let Some(q) = self.emit_pow2_div_rem(is_rem, l, r) {
            return q;
        }
        if is_rem {
            build_wrappers::w_int_signed_rem(&self.ir.builder, l, r, "sremn").into()
        } else {
            build_wrappers::w_int_signed_div(&self.ir.builder, l, r, "sdivn").into()
        }
    }

    /// Checked signed-i64 `/` or `%`. Guards divisor == 0 (→ runtime trap, exit
    /// 101) and neutralises the `INT_MIN / -1` hardware trap with a select that
    /// reproduces the interpreter's `wrapping_div`/`wrapping_rem` (INT_MIN for
    /// div, 0 for rem) — so native never SIGFPEs (exit 136) where the
    /// interpreter returns a defined value or a clean panic.
    ///
    /// AX-74: a constant divisor drops the guards it cannot trip. Neither 0 nor
    /// -1 → a plain `sdiv`/`srem` (AX-80: shifts for `±2^k` at O0); -1 → no
    /// zero check, `% -1` is 0 and `/ -1` keeps only the `INT_MIN` overflow
    /// guard.
    fn emit_checked_div_rem(
        &mut self,
        is_rem: bool,
        l: inkwell::values::IntValue<'ctx>,
        r: inkwell::values::IntValue<'ctx>,
    ) -> BasicValueEnum<'ctx> {
        let i64_ty = self.ir.context.i64_type();
        let zero = i64_ty.const_zero();
        let int_min = i64_ty.const_int(i64::MIN as u64, false);
        match r.get_sign_extended_constant() {
            Some(0) | None => {}
            Some(-1) => {
                if is_rem {
                    return zero.into();
                }
                let l_is_min = build_wrappers::w_int_compare(
                    &self.ir.builder,
                    IntPredicate::EQ,
                    l,
                    int_min,
                    "l_is_min",
                );
                self.emit_arith_guard(l_is_min, 0, "/", l, r);
                return build_wrappers::w_int_sub(&self.ir.builder, zero, l, "neg").into();
            }
            Some(_) => {
                if let Some(q) = self.emit_pow2_div_rem(is_rem, l, r) {
                    return q;
                }
                let q = if is_rem {
                    build_wrappers::w_int_signed_rem(&self.ir.builder, l, r, "rem")
                } else {
                    build_wrappers::w_int_signed_div(&self.ir.builder, l, r, "div")
                };
                return q.into();
            }
        }
        // divisor == 0 → trap (kind 1 div0 / 2 rem0).
        let is_zero =
            build_wrappers::w_int_compare(&self.ir.builder, IntPredicate::EQ, r, zero, "divzero");
        self.emit_arith_guard(
            is_zero,
            if is_rem { 2 } else { 1 },
            if is_rem { "%" } else { "/" },
            l,
            r,
        );

        // Guard INT_MIN / -1 (the one signed-division case that traps in
        // hardware). Replace the divisor with 1 on that path and patch the
        // result via select, matching wrapping_div/wrapping_rem.
        let neg_one = i64_ty.const_int((-1i64) as u64, true);
        let l_is_min = build_wrappers::w_int_compare(
            &self.ir.builder,
            IntPredicate::EQ,
            l,
            int_min,
            "l_is_min",
        );
        let r_is_neg1 = build_wrappers::w_int_compare(
            &self.ir.builder,
            IntPredicate::EQ,
            r,
            neg_one,
            "r_is_neg1",
        );
        let is_trap = self
            .ir
            .builder
            .build_and(l_is_min, r_is_neg1, "minneg1")
            .unwrap();
        // DIVISION overflows here: `i64::MIN / -1` is 2^63, which i64 cannot
        // hold, so this is a genuine arithmetic overflow and gets the same
        // treatment as `+`/`-`/`*` (kind 0 → "integer overflow: a / b exceeds
        // i64"). It previously returned `i64::MIN` silently, matching the
        // interpreter's `wrapping_div` — both engines agreed on a WRONG answer,
        // which is why no parity harness could find it.
        //
        // REMAINDER does not overflow: `i64::MIN % -1` is 0, which i64 holds
        // fine. Rust's `checked_rem` rejects the pair only because x86 `idiv`
        // traps on it — a fact about the instruction, not the answer — so the
        // select below still yields 0 and no guard is emitted.
        if !is_rem {
            self.emit_arith_guard(is_trap, 0, "/", l, r);
        }
        // Safe divisor: 1 when the trap case, else r.
        let one = i64_ty.const_int(1, false);
        let safe_r = self
            .ir
            .builder
            .build_select(is_trap, one, r, "safe_div")
            .unwrap()
            .into_int_value();
        let raw = if is_rem {
            build_wrappers::w_int_signed_rem(&self.ir.builder, l, safe_r, "rem")
        } else {
            build_wrappers::w_int_signed_div(&self.ir.builder, l, safe_r, "div")
        };
        // wrapping_div(INT_MIN,-1)=INT_MIN ; wrapping_rem(INT_MIN,-1)=0.
        let patched = if is_rem { zero } else { int_min };
        self.ir
            .builder
            .build_select(is_trap, patched, raw, "divrem_fix")
            .unwrap()
    }

    /// AX-80: at O0, a signed `/`/`%` by a constant `±2^k` (`1 <= k <=
    /// width - 2`) as the shift sequence LLVM's optimiser emits, since O0's
    /// instruction selector lowers `sdiv`/`srem` by a constant to `idiv`.
    /// `q = (x + ((x ashr (w-1)) lshr (w-k))) ashr k` adds `2^k - 1` to a
    /// negative dividend, so the shift truncates toward zero as `sdiv`
    /// does; `x % 2^k = x - (q shl k)`. For `-2^k`, `x / -d = -(x / d)`
    /// (`|x / d| <= 2^(w-2)`, so the negation cannot wrap) and `x % -d =
    /// x % d` (the sign follows the dividend). No such divisor is 0 or -1,
    /// so nothing can fault. `None`: not this case, or an optimising level
    /// (whose pipeline does this itself; release IR stays `sdiv`/`srem`).
    fn emit_pow2_div_rem(
        &mut self,
        is_rem: bool,
        l: inkwell::values::IntValue<'ctx>,
        r: inkwell::values::IntValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        if self.opt_level.is_optimized() {
            return None;
        }
        let ty = l.get_type();
        let width = ty.get_bit_width();
        let d = r.get_sign_extended_constant()?;
        let mag = d.unsigned_abs();
        let k = mag.trailing_zeros();
        if !mag.is_power_of_two() || k == 0 || k > width.checked_sub(2)? {
            return None;
        }
        let b = &self.ir.builder;
        let c = |n: u32| ty.const_int(u64::from(n), false);
        let sign = build_wrappers::w_right_shift(b, l, c(width - 1), true, "pow2_sign");
        let bias = build_wrappers::w_right_shift(b, sign, c(width - k), false, "pow2_bias");
        let biased = build_wrappers::w_int_add(b, l, bias, "pow2_biased");
        let q = build_wrappers::w_right_shift(b, biased, c(k), true, "pow2_q");
        Some(if is_rem {
            let back = build_wrappers::w_left_shift(b, q, c(k), "pow2_back");
            build_wrappers::w_int_sub(b, l, back, "pow2_rem").into()
        } else if d < 0 {
            build_wrappers::w_int_sub(b, ty.const_zero(), q, "pow2_neg").into()
        } else {
            q.into()
        })
    }

    /// The statically-known `(enum, variant)` of an enum literal, if this
    /// expression is one. Both `Op::Zero` and `Op::Add { n: 1 }` parse as a
    /// `StructLit` whose name carries `::`; anything else (a variable, a call)
    /// is not statically known.
    fn static_enum_variant(expr: &ast::Expr) -> Option<(String, String)> {
        if let ast::Expr::StructLit { name, .. } = expr {
            if let Some((e, v)) = name.split_once("::") {
                return Some((e.to_string(), v.to_string()));
            }
        }
        None
    }

    /// Whether a TAG comparison decides `left == right` exactly for this enum.
    ///
    /// Exact when: no variant carries fields at all; or the two sides are known
    /// to be DIFFERENT variants; or either side is known to be a FIELDLESS
    /// variant (then equality holds exactly when the tags match). Otherwise the
    /// answer depends on payload contents the tag does not carry.
    fn enum_eq_is_exact(&self, enum_name: &str, left: &ast::Expr, right: &ast::Expr) -> bool {
        let Some(variants) = self.enum_variants.get(enum_name) else {
            // Unknown enum — say NOT exact rather than assuming. An unknown
            // shape is not a safe shape.
            return false;
        };
        if variants.iter().all(|(_, _, fields)| fields.is_empty()) {
            return true;
        }
        let lv = Self::static_enum_variant(left);
        let rv = Self::static_enum_variant(right);
        let fieldless = |v: &str| {
            variants
                .iter()
                .any(|(name, _, fields)| name == v && fields.is_empty())
        };
        match (&lv, &rv) {
            (Some((_, a)), Some((_, b))) if a != b => true,
            _ => {
                lv.as_ref().map(|(_, v)| fieldless(v)).unwrap_or(false)
                    || rv.as_ref().map(|(_, v)| fieldless(v)).unwrap_or(false)
            }
        }
    }

    /// `to_str` for a 64-bit UNSIGNED value, via `__axon_u64_to_str`.
    pub(super) fn emit_u64_to_str(
        &mut self,
        v: inkwell::values::IntValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let i8_ptr = self.ir.context.ptr_type(AddressSpace::default());
        let i64_ptr = i64_ty.get_context().ptr_type(AddressSpace::default());
        let i8_ptr_ptr = i8_ptr.get_context().ptr_type(AddressSpace::default());
        let f = self
            .ir
            .module
            .get_function("__axon_u64_to_str")
            .unwrap_or_else(|| {
                let t = self
                    .ir
                    .context
                    .void_type()
                    .fn_type(&[i64_ty.into(), i64_ptr.into(), i8_ptr_ptr.into()], false);
                self.ir.module.add_function("__axon_u64_to_str", t, None)
            });
        let len_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "u64s_len");
        let ptr_slot = build_wrappers::w_alloca(&self.ir.builder, i8_ptr.into(), "u64s_ptr");
        build_wrappers::w_call(
            &self.ir.builder,
            f,
            &[v.into(), len_slot.into(), ptr_slot.into()],
            "u64s",
        );
        let len = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), len_slot, "u64s_l");
        let ptr = build_wrappers::w_load(&self.ir.builder, i8_ptr.into(), ptr_slot, "u64s_p");
        let str_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), i8_ptr.into()], false);
        let sv = str_ty.get_undef();
        let sv = self
            .ir
            .builder
            .build_insert_value(sv, len, 0, "u64s_s0")
            .ok()?;
        let sv = self
            .ir
            .builder
            .build_insert_value(sv.into_struct_value(), ptr, 1, "u64s_s1")
            .ok()?;
        Some(sv.as_basic_value_enum())
    }

    /// Structural equality for one value of semantic type `ty`, as an i1.
    ///
    /// Recursive by design: a struct field that is itself a struct or a tuple
    /// is compared the same way, so `==` means the same thing at every depth
    /// rather than only at the top. Returns `None` for a type this cannot
    /// compare FAITHFULLY — the caller refuses rather than guessing, because a
    /// wrong `==` is the worst shape available (it answers, and it is wrong).
    fn emit_value_eq(
        &mut self,
        lhs: BasicValueEnum<'ctx>,
        rhs: BasicValueEnum<'ctx>,
        ty: &Type,
    ) -> Option<inkwell::values::IntValue<'ctx>> {
        match ty {
            // Integers and bool: a plain integer compare at their own width.
            Type::I8
            | Type::I16
            | Type::I32
            | Type::I64
            | Type::U8
            | Type::U16
            | Type::U32
            | Type::U64
            | Type::Bool => {
                let (l, r) = (lhs.into_int_value(), rhs.into_int_value());
                Some(build_wrappers::w_int_compare(
                    &self.ir.builder,
                    inkwell::IntPredicate::EQ,
                    l,
                    r,
                    "feq_i",
                ))
            }
            // Floats: ORDERED equality, so NaN != NaN — matching the
            // interpreter, which compares with Rust's `==` on f64.
            Type::F32 | Type::F64 => {
                let (l, r) = (lhs.into_float_value(), rhs.into_float_value());
                self.ir
                    .builder
                    .build_float_compare(inkwell::FloatPredicate::OEQ, l, r, "feq_f")
                    .ok()
            }
            // Strings: the existing str_eq, which compares length then bytes.
            Type::Str => {
                let f = self.ir.module.get_function("str_eq")?;
                build_wrappers::w_call(&self.ir.builder, f, &[lhs.into(), rhs.into()], "feq_s")
                    .try_as_basic_value()
                    .basic()
                    .map(|v| v.into_int_value())
            }
            // Arrays of fixed-size SCALARS: length + memcmp over len*stride.
            //
            // Both halves of that sentence are load-bearing, and I got both
            // wrong first: this passed `ty` (the SLICE) where the ELEMENT type
            // belongs, so the stride came out as the slice struct's width, and
            // it skipped the scalar check the other call site makes. A struct
            // with a `[str]` field then compared equal values as UNEQUAL —
            // interp `true`, native `false`. memcmp over a str element
            // compares POINTERS.
            Type::Slice(elem)
                if matches!(
                    **elem,
                    Type::I8
                        | Type::I16
                        | Type::I32
                        | Type::I64
                        | Type::U8
                        | Type::U16
                        | Type::U32
                        | Type::U64
                        | Type::F32
                        | Type::F64
                        | Type::Bool
                        | Type::Decimal
                ) =>
            {
                self.emit_scalar_array_eq(&ast::BinOp::Eq, lhs, rhs, elem)
                    .map(|v| v.into_int_value())
            }
            // Structs and tuples: field-wise, AND-ed. An empty aggregate is
            // trivially equal, which is the right answer and also keeps the
            // fold below total.
            Type::Struct(name) => {
                let tys = self.struct_field_sem_types.get(name.as_str())?.clone();
                self.emit_fieldwise_eq(lhs, rhs, &tys)
            }
            Type::Tuple(tys) => {
                let tys = tys.clone();
                self.emit_fieldwise_eq(lhs, rhs, &tys)
            }
            // Enums: same tag, then the payload fields of that variant, by the
            // same rules - in a helper function, because a recursive variant
            // compares its boxed fields with this very comparison.
            Type::Enum(name) => {
                if !self.value_eq_supported(ty, &mut std::collections::HashSet::new()) {
                    return None;
                }
                let f = self.enum_eq_fn(name)?;
                build_wrappers::w_call(&self.ir.builder, f, &[lhs.into(), rhs.into()], "feq_e")
                    .try_as_basic_value()
                    .basic()
                    .map(|v| v.into_int_value())
            }
            _ => None,
        }
    }

    /// Whether `emit_value_eq` compares `ty` faithfully: the same cases, decided
    /// from the semantic types alone. `enum_eq_fn` asks before emitting
    /// anything, so a helper is never left half-built - one that another,
    /// finished helper already calls. `visiting` holds the enums being decided:
    /// reaching one again (a recursive variant) adds no new obligation.
    fn value_eq_supported(
        &self,
        ty: &Type,
        visiting: &mut std::collections::HashSet<String>,
    ) -> bool {
        match ty {
            Type::I8
            | Type::I16
            | Type::I32
            | Type::I64
            | Type::U8
            | Type::U16
            | Type::U32
            | Type::U64
            | Type::Bool
            | Type::F32
            | Type::F64 => true,
            Type::Str => self.ir.module.get_function("str_eq").is_some(),
            Type::Slice(elem) => matches!(
                **elem,
                Type::I8
                    | Type::I16
                    | Type::I32
                    | Type::I64
                    | Type::U8
                    | Type::U16
                    | Type::U32
                    | Type::U64
                    | Type::F32
                    | Type::F64
                    | Type::Bool
                    | Type::Decimal
            ),
            Type::Struct(name) => match self.struct_field_sem_types.get(name.as_str()) {
                Some(tys) => tys.iter().all(|t| self.value_eq_supported(t, visiting)),
                None => false,
            },
            Type::Tuple(tys) => tys.iter().all(|t| self.value_eq_supported(t, visiting)),
            Type::Enum(name) => {
                if !visiting.insert(name.clone()) {
                    return true;
                }
                let Some(variants) = self.enum_variants.get(name) else {
                    return false;
                };
                variants.iter().flat_map(|(_, _, fs)| fs).all(|f| {
                    self.llvm_type(&f.ty).is_some() && self.value_eq_supported(&f.ty, visiting)
                })
            }
            _ => false,
        }
    }

    /// `__axon_enum_eq_{name}(a, b) -> i1`: structural equality of two
    /// `{name}_enum` values, built once per module (the interpreter's
    /// `values_equal` on `Value::Enum`: same variant, fields equal).
    ///
    /// Tags first; on a match, a switch to the variant's block compares its
    /// payload fields, which are only meaningful for that variant (a boxed
    /// field of another is not a pointer). The caller has checked
    /// `value_eq_supported`.
    fn enum_eq_fn(&mut self, name: &str) -> Option<FunctionValue<'ctx>> {
        let fn_name = format!("__axon_enum_eq_{name}");
        if let Some(f) = self.ir.module.get_function(&fn_name) {
            return Some(f);
        }
        let enum_ty = self.llvm_type(&Type::Enum(name.to_string()))?;
        let variants = self.enum_variants.get(name)?.clone();
        let bool_ty = self.ir.context.bool_type();
        let f = self.ir.module.add_function(
            &fn_name,
            bool_ty.fn_type(&[enum_ty.into(), enum_ty.into()], false),
            Some(inkwell::module::Linkage::Internal),
        );
        let saved_bb = self.ir.builder.get_insert_block();
        let body = self.emit_enum_eq_body(f, name, &variants);
        if let Some(bb) = saved_bb {
            self.ir.builder.position_at_end(bb);
        }
        if body.is_none() {
            // SAFETY: `f` was added above and nothing outside this call
            // references it yet, except the recursive calls inside its own body.
            // Its shared arith-panic blocks (AX-75) go with it.
            self.arith_panic_blocks.retain(|k, _| k.0 != f);
            unsafe { f.delete() };
            return None;
        }
        Some(f)
    }

    fn emit_enum_eq_body(
        &mut self,
        f: FunctionValue<'ctx>,
        name: &str,
        variants: &[super::enum_layout::EnumVariantLayout],
    ) -> Option<()> {
        let ctx = self.ir.context;
        let bool_ty = ctx.bool_type();
        let entry = ctx.append_basic_block(f, "entry");
        let differ = ctx.append_basic_block(f, "differ");
        let dispatch = ctx.append_basic_block(f, "dispatch");
        self.ir.builder.position_at_end(differ);
        self.ir
            .builder
            .build_return(Some(&bool_ty.const_zero()))
            .ok()?;

        self.ir.builder.position_at_end(entry);
        let a = f.get_nth_param(0)?.into_struct_value();
        let b = f.get_nth_param(1)?.into_struct_value();
        let at = build_wrappers::w_extract_value(&self.ir.builder, a, 0, "atag").into_int_value();
        let bt = build_wrappers::w_extract_value(&self.ir.builder, b, 0, "btag").into_int_value();
        let same = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::EQ,
            at,
            bt,
            "same",
        );
        build_wrappers::w_cond_br(&self.ir.builder, same, dispatch, differ);

        let mut cases = Vec::with_capacity(variants.len());
        for (vname, tag, fields) in variants {
            let bb = ctx.append_basic_block(f, &format!("v_{vname}"));
            cases.push((at.get_type().const_int(*tag as u64, false), bb));
            self.ir.builder.position_at_end(bb);
            let mut acc = bool_ty.const_int(1, false);
            if !fields.is_empty() {
                let pa = self.enum_payload_ptr(a, name)?;
                let pb = self.enum_payload_ptr(b, name)?;
                for field in fields {
                    let l = self.load_enum_field(pa, field)?;
                    let r = self.load_enum_field(pb, field)?;
                    let eq = self.emit_value_eq(l, r, &field.ty)?;
                    acc = build_wrappers::w_and(&self.ir.builder, acc, eq, "eq_and");
                }
            }
            self.ir.builder.build_return(Some(&acc)).ok()?;
        }
        self.ir.builder.position_at_end(dispatch);
        build_wrappers::w_switch(&self.ir.builder, at, differ, &cases);
        Some(())
    }

    /// AND together `emit_value_eq` over each field of two aggregates.
    fn emit_fieldwise_eq(
        &mut self,
        lhs: BasicValueEnum<'ctx>,
        rhs: BasicValueEnum<'ctx>,
        field_tys: &[Type],
    ) -> Option<inkwell::values::IntValue<'ctx>> {
        let (BasicValueEnum::StructValue(l), BasicValueEnum::StructValue(r)) = (lhs, rhs) else {
            return None;
        };
        let bool_ty = self.ir.context.bool_type();
        let mut acc = bool_ty.const_int(1, false);
        for (i, fty) in field_tys.iter().enumerate() {
            let lf = build_wrappers::w_extract_value(&self.ir.builder, l, i as u32, "lf");
            let rf = build_wrappers::w_extract_value(&self.ir.builder, r, i as u32, "rf");
            // One unfaithful field makes the whole comparison unfaithful.
            let eq = self.emit_value_eq(lf, rf, fty)?;
            acc = build_wrappers::w_and(&self.ir.builder, acc, eq, "feq_and");
        }
        Some(acc)
    }

    /// `==`/`!=` for an array of fixed-size scalars: lengths equal AND the
    /// element bytes equal.
    ///
    /// Branchless on purpose. The byte count is `select(lens_eq, len * stride,
    /// 0)` so that when the lengths DIFFER memcmp is handed 0 and never reads
    /// past the shorter array — a plain `memcmp(a, b, a_len * stride)` would be
    /// an out-of-bounds read on the shorter side.
    fn emit_scalar_array_eq(
        &mut self,
        op: &ast::BinOp,
        lhs: BasicValueEnum<'ctx>,
        rhs: BasicValueEnum<'ctx>,
        elem: &Type,
    ) -> Option<BasicValueEnum<'ctx>> {
        let (BasicValueEnum::StructValue(a), BasicValueEnum::StructValue(b)) = (lhs, rhs) else {
            return None;
        };
        // The stride is whatever ELEMENT TYPE indexing uses, not an assumption:
        // `emit_index` GEPs with `llvm_type(elem)`, so taking the size from the
        // same place keeps the two consistent by construction.
        let elem_ty = self.llvm_type(elem)?;
        let stride = elem_ty.size_of()?;
        let i64_ty = self.ir.context.i64_type();
        let i32_ty = self.ir.context.i32_type();
        let i8_ptr = self.ir.context.ptr_type(AddressSpace::default());

        let a_len =
            build_wrappers::w_extract_value(&self.ir.builder, a, 0, "ae_alen").into_int_value();
        let b_len =
            build_wrappers::w_extract_value(&self.ir.builder, b, 0, "ae_blen").into_int_value();
        let a_ptr =
            build_wrappers::w_extract_value(&self.ir.builder, a, 1, "ae_aptr").into_pointer_value();
        let b_ptr =
            build_wrappers::w_extract_value(&self.ir.builder, b, 1, "ae_bptr").into_pointer_value();

        let lens_eq = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::EQ,
            a_len,
            b_len,
            "ae_leneq",
        );
        let nbytes = self.ir.builder.build_int_mul(a_len, stride, "ae_nb").ok()?;
        let safe_nbytes = self
            .ir
            .builder
            .build_select(lens_eq, nbytes, i64_ty.const_zero(), "ae_nbsafe")
            .ok()?
            .into_int_value();

        let memcmp_fn = self.ir.module.get_function("memcmp").unwrap_or_else(|| {
            let t = i32_ty.fn_type(&[i8_ptr.into(), i8_ptr.into(), i64_ty.into()], false);
            self.ir.module.add_function("memcmp", t, None)
        });
        let c = build_wrappers::w_call(
            &self.ir.builder,
            memcmp_fn,
            &[a_ptr.into(), b_ptr.into(), safe_nbytes.into()],
            "ae_cmp",
        )
        .try_as_basic_value()
        .basic()?
        .into_int_value();
        let bytes_eq = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::EQ,
            c,
            i32_ty.const_zero(),
            "ae_byteq",
        );
        let eq = build_wrappers::w_and(&self.ir.builder, lens_eq, bytes_eq, "ae_eq");
        let out = if matches!(op, ast::BinOp::NotEq) {
            build_wrappers::w_not(&self.ir.builder, eq, "ae_ne")
        } else {
            eq
        };
        Some(out.into())
    }

    pub(super) fn emit_binop(
        &mut self,
        op: &ast::BinOp,
        lhs: BasicValueEnum<'ctx>,
        rhs: BasicValueEnum<'ctx>,
        ty: &Type,
    ) -> BasicValueEnum<'ctx> {
        // `str + str` is CONCATENATION: lowered to the same `axon_concat`
        // (malloc + memcpy) that string interpolation uses, so native and the
        // interpreter agree byte-for-byte.
        //
        // `[T] + [T]` is lowered by the `BinOp` arm of `emit_expr`
        // (`emit_arr_concat_any`). Reaching here with a slice means its element
        // has no layout; the value arms below would silently yield the LEFT
        // operand (`[1,2] + [3]` printed length 2) — an I-2 violation. Refuse.
        if matches!(op, ast::BinOp::Add) && matches!(ty, Type::Str) {
            if let (BasicValueEnum::StructValue(_), BasicValueEnum::StructValue(_)) = (lhs, rhs) {
                if let Some(concat_fn) = self.functions.get("axon_concat").copied() {
                    if let Some(v) = build_wrappers::w_call(
                        &self.ir.builder,
                        concat_fn,
                        &[lhs.into(), rhs.into()],
                        "strcat",
                    )
                    .try_as_basic_value()
                    .basic()
                    {
                        return v;
                    }
                }
            }
        }
        if matches!(op, ast::BinOp::Add) && matches!(ty, Type::Slice(_)) {
            let msg = "codegen error [E0910]: native codegen does not lower array concatenation (`+`) for this element type (it has no native layout). The interpreter supports it; run under `axon run`.".to_string();
            self.record_error(msg);
            return lhs;
        }

        // True when the semantic type is an unsigned integer.
        let is_unsigned = matches!(ty, Type::U8 | Type::U16 | Type::U32 | Type::U64);

        match (lhs, rhs) {
            // Integer arithmetic.
            (BasicValueEnum::IntValue(l), BasicValueEnum::IntValue(r)) => match op {
                // Checked +/-/* — match the interpreter's checked arithmetic
                // (overflow / div-by-zero → graceful panic exit 101, never a silent
                // wrap or a raw SIGFPE; I-9).
                //
                // i64 signed path: uses the existing sadd/ssub/smul intrinsics.
                // Narrow (8/16/32-bit) path (R19 Slice C): uses width-parametric
                // uadd/sadd intrinsics at the operand's native width — byte-identical
                // to the interp's `sized_checked_{add,sub,mul}`.
                ast::BinOp::Add if !is_unsigned && l.get_type().get_bit_width() == 64 => self
                    .try_const_fold_int(op, l, r)
                    .or_else(|| self.emit_checked_overflow_op("llvm.sadd.with.overflow", "+", l, r))
                    .unwrap_or_else(|| {
                        build_wrappers::w_int_add(&self.ir.builder, l, r, "add").into()
                    }),
                ast::BinOp::Sub if !is_unsigned && l.get_type().get_bit_width() == 64 => self
                    .try_const_fold_int(op, l, r)
                    .or_else(|| self.emit_checked_overflow_op("llvm.ssub.with.overflow", "-", l, r))
                    .unwrap_or_else(|| {
                        build_wrappers::w_int_sub(&self.ir.builder, l, r, "sub").into()
                    }),
                ast::BinOp::Mul if !is_unsigned && l.get_type().get_bit_width() == 64 => self
                    .try_const_fold_int(op, l, r)
                    .or_else(|| self.emit_checked_overflow_op("llvm.smul.with.overflow", "*", l, r))
                    .unwrap_or_else(|| {
                        build_wrappers::w_int_mul(&self.ir.builder, l, r, "mul").into()
                    }),
                ast::BinOp::Div if !is_unsigned && l.get_type().get_bit_width() == 64 => self
                    .try_const_fold_int(op, l, r)
                    .unwrap_or_else(|| self.emit_checked_div_rem(false, l, r)),
                // R19 Slice C: checked +/-/* for narrow unsigned types (U8/U16/U32).
                ast::BinOp::Add if is_unsigned && l.get_type().get_bit_width() < 64 => self
                    .emit_checked_overflow_op_narrow("llvm.uadd.with.overflow", "+", l, r)
                    .unwrap_or_else(|| {
                        build_wrappers::w_int_add(&self.ir.builder, l, r, "add").into()
                    }),
                ast::BinOp::Sub if is_unsigned && l.get_type().get_bit_width() < 64 => self
                    .emit_checked_overflow_op_narrow("llvm.usub.with.overflow", "-", l, r)
                    .unwrap_or_else(|| {
                        build_wrappers::w_int_sub(&self.ir.builder, l, r, "sub").into()
                    }),
                ast::BinOp::Mul if is_unsigned && l.get_type().get_bit_width() < 64 => self
                    .emit_checked_overflow_op_narrow("llvm.umul.with.overflow", "*", l, r)
                    .unwrap_or_else(|| {
                        build_wrappers::w_int_mul(&self.ir.builder, l, r, "mul").into()
                    }),
                // R19 Slice C: checked +/-/* for narrow signed types (I8/I16/I32).
                ast::BinOp::Add if !is_unsigned && l.get_type().get_bit_width() < 64 => self
                    .emit_checked_overflow_op_narrow("llvm.sadd.with.overflow", "+", l, r)
                    .unwrap_or_else(|| {
                        build_wrappers::w_int_add(&self.ir.builder, l, r, "add").into()
                    }),
                ast::BinOp::Sub if !is_unsigned && l.get_type().get_bit_width() < 64 => self
                    .emit_checked_overflow_op_narrow("llvm.ssub.with.overflow", "-", l, r)
                    .unwrap_or_else(|| {
                        build_wrappers::w_int_sub(&self.ir.builder, l, r, "sub").into()
                    }),
                ast::BinOp::Mul if !is_unsigned && l.get_type().get_bit_width() < 64 => self
                    .emit_checked_overflow_op_narrow("llvm.smul.with.overflow", "*", l, r)
                    .unwrap_or_else(|| {
                        build_wrappers::w_int_mul(&self.ir.builder, l, r, "mul").into()
                    }),
                ast::BinOp::Add => build_wrappers::w_int_add(&self.ir.builder, l, r, "add").into(),
                ast::BinOp::Sub => build_wrappers::w_int_sub(&self.ir.builder, l, r, "sub").into(),
                ast::BinOp::Mul => build_wrappers::w_int_mul(&self.ir.builder, l, r, "mul").into(),
                // R19 Slice C: checked div/rem for narrow types (unsigned and signed).
                ast::BinOp::Div if is_unsigned && l.get_type().get_bit_width() < 64 => {
                    self.emit_checked_unsigned_div_rem_narrow(false, l, r)
                }
                ast::BinOp::Rem if is_unsigned && l.get_type().get_bit_width() < 64 => {
                    self.emit_checked_unsigned_div_rem_narrow(true, l, r)
                }
                ast::BinOp::Div if !is_unsigned && l.get_type().get_bit_width() < 64 => {
                    self.emit_checked_signed_div_rem_narrow(false, l, r)
                }
                ast::BinOp::Rem if !is_unsigned && l.get_type().get_bit_width() < 64 => {
                    self.emit_checked_signed_div_rem_narrow(true, l, r)
                }
                ast::BinOp::Div => {
                    if is_unsigned {
                        build_wrappers::w_int_unsigned_div(&self.ir.builder, l, r, "udiv").into()
                    } else {
                        build_wrappers::w_int_signed_div(&self.ir.builder, l, r, "div").into()
                    }
                }
                ast::BinOp::Eq => self
                    .ir
                    .builder
                    .build_int_compare(IntPredicate::EQ, l, r, "eq")
                    .unwrap()
                    .into(),
                ast::BinOp::NotEq => self
                    .ir
                    .builder
                    .build_int_compare(IntPredicate::NE, l, r, "ne")
                    .unwrap()
                    .into(),
                ast::BinOp::Lt => self
                    .ir
                    .builder
                    .build_int_compare(
                        if is_unsigned {
                            IntPredicate::ULT
                        } else {
                            IntPredicate::SLT
                        },
                        l,
                        r,
                        "lt",
                    )
                    .unwrap()
                    .into(),
                ast::BinOp::Gt => self
                    .ir
                    .builder
                    .build_int_compare(
                        if is_unsigned {
                            IntPredicate::UGT
                        } else {
                            IntPredicate::SGT
                        },
                        l,
                        r,
                        "gt",
                    )
                    .unwrap()
                    .into(),
                ast::BinOp::LtEq => self
                    .ir
                    .builder
                    .build_int_compare(
                        if is_unsigned {
                            IntPredicate::ULE
                        } else {
                            IntPredicate::SLE
                        },
                        l,
                        r,
                        "le",
                    )
                    .unwrap()
                    .into(),
                ast::BinOp::GtEq => self
                    .ir
                    .builder
                    .build_int_compare(
                        if is_unsigned {
                            IntPredicate::UGE
                        } else {
                            IntPredicate::SGE
                        },
                        l,
                        r,
                        "ge",
                    )
                    .unwrap()
                    .into(),
                ast::BinOp::Rem if !is_unsigned && l.get_type().get_bit_width() == 64 => self
                    .try_const_fold_int(op, l, r)
                    .unwrap_or_else(|| self.emit_checked_div_rem(true, l, r)),
                ast::BinOp::Rem => {
                    if is_unsigned {
                        build_wrappers::w_int_unsigned_rem(&self.ir.builder, l, r, "urem").into()
                    } else {
                        build_wrappers::w_int_signed_rem(&self.ir.builder, l, r, "rem").into()
                    }
                }
                ast::BinOp::And => build_wrappers::w_and(&self.ir.builder, l, r, "and").into(),
                ast::BinOp::Or => build_wrappers::w_or(&self.ir.builder, l, r, "or").into(),
                ast::BinOp::BitAnd => build_wrappers::w_and(&self.ir.builder, l, r, "band").into(),
                ast::BinOp::BitOr => build_wrappers::w_or(&self.ir.builder, l, r, "bor").into(),
                ast::BinOp::BitXor => build_wrappers::w_xor(&self.ir.builder, l, r, "bxor").into(),
                ast::BinOp::Shl => {
                    build_wrappers::w_left_shift(&self.ir.builder, l, r, "shl").into()
                }
                ast::BinOp::Shr => {
                    if is_unsigned {
                        build_wrappers::w_right_shift(&self.ir.builder, l, r, false, "lshr").into()
                    } else {
                        build_wrappers::w_right_shift(&self.ir.builder, l, r, true, "ashr").into()
                    }
                }
            },

            // Float arithmetic.
            (BasicValueEnum::FloatValue(l), BasicValueEnum::FloatValue(r)) => match op {
                ast::BinOp::Add => {
                    build_wrappers::w_float_add(&self.ir.builder, l, r, "fadd").into()
                }
                ast::BinOp::Sub => {
                    build_wrappers::w_float_sub(&self.ir.builder, l, r, "fsub").into()
                }
                ast::BinOp::Mul => {
                    build_wrappers::w_float_mul(&self.ir.builder, l, r, "fmul").into()
                }
                ast::BinOp::Div => {
                    build_wrappers::w_float_div(&self.ir.builder, l, r, "fdiv").into()
                }
                ast::BinOp::Eq => self
                    .ir
                    .builder
                    .build_float_compare(FloatPredicate::OEQ, l, r, "feq")
                    .unwrap()
                    .into(),
                ast::BinOp::NotEq => self
                    .ir
                    .builder
                    .build_float_compare(FloatPredicate::ONE, l, r, "fne")
                    .unwrap()
                    .into(),
                ast::BinOp::Lt => self
                    .ir
                    .builder
                    .build_float_compare(FloatPredicate::OLT, l, r, "flt")
                    .unwrap()
                    .into(),
                ast::BinOp::Gt => self
                    .ir
                    .builder
                    .build_float_compare(FloatPredicate::OGT, l, r, "fgt")
                    .unwrap()
                    .into(),
                ast::BinOp::LtEq => self
                    .ir
                    .builder
                    .build_float_compare(FloatPredicate::OLE, l, r, "fle")
                    .unwrap()
                    .into(),
                ast::BinOp::GtEq => self
                    .ir
                    .builder
                    .build_float_compare(FloatPredicate::OGE, l, r, "fge")
                    .unwrap()
                    .into(),
                ast::BinOp::Rem => {
                    build_wrappers::w_float_rem(&self.ir.builder, l, r, "frem").into()
                }
                // Bool ops on floats — truncate to i1 first.
                ast::BinOp::And | ast::BinOp::Or => {
                    let zero = l.get_type().const_zero();
                    let li = self
                        .ir
                        .builder
                        .build_float_compare(FloatPredicate::ONE, l, zero, "ftoi_l")
                        .unwrap();
                    let ri = self
                        .ir
                        .builder
                        .build_float_compare(FloatPredicate::ONE, r, zero, "ftoi_r")
                        .unwrap();
                    match op {
                        ast::BinOp::And => {
                            build_wrappers::w_and(&self.ir.builder, li, ri, "fand").into()
                        }
                        _ => build_wrappers::w_or(&self.ir.builder, li, ri, "for").into(),
                    }
                }
                // Bitwise ops on floats are rejected by the type-checker; unreachable here.
                ast::BinOp::BitAnd
                | ast::BinOp::BitOr
                | ast::BinOp::BitXor
                | ast::BinOp::Shl
                | ast::BinOp::Shr => {
                    unreachable!(
                        "bitwise op on float — should have been rejected by the type checker"
                    )
                }
            },

            // Enum equality: `a == b` where both are `{name}_enum` = { i32 tag,
            // [N x i8] payload }. Compare the TAG (discriminant, field 0) as
            // ints — an enum StructValue would otherwise fall into the str_eq
            // arm below and fail IR verification (BUG_HUNT #41). The interpreter
            // oracle compares (enum, variant, fields); tag-compare is exact for
            // fieldless variants and for any two DIFFERENT-tag variants (the
            // example usages: `Op::Zero == Op::Zero`, `Op::Add{..} != Op::Zero`).
            // The other cases compare payloads in `emit_expr`'s BinOp arm
            // (`emit_value_eq` on `Type::Enum`) and never reach this one.
            (BasicValueEnum::StructValue(l), BasicValueEnum::StructValue(r))
                if matches!(op, ast::BinOp::Eq | ast::BinOp::NotEq)
                    && l.get_type()
                        .get_name()
                        .and_then(|n| n.to_str().ok())
                        .map(|n| n.ends_with("_enum"))
                        .unwrap_or(false) =>
            {
                let lt = build_wrappers::w_extract_value(&self.ir.builder, l, 0, "ltag")
                    .into_int_value();
                let rt = build_wrappers::w_extract_value(&self.ir.builder, r, 0, "rtag")
                    .into_int_value();
                let pred = if matches!(op, ast::BinOp::NotEq) {
                    inkwell::IntPredicate::NE
                } else {
                    inkwell::IntPredicate::EQ
                };
                build_wrappers::w_int_compare(&self.ir.builder, pred, lt, rt, "enumeq").into()
            }

            // Anything else aggregate reaching `==`/`!=` is NOT a str and must
            // not be compared as one. An array is `{ i64 len, ptr data }` —
            // byte-identical in LLVM to a str — so `[1,2] == [1,3]` was handed
            // to `str_eq`, which compared `len` BYTES of the element data: both
            // arrays begin with the low bytes of the integer 1, so it answered
            // TRUE. Measured: interp `false`, native `true`, from a build that
            // reported success. A struct is worse — `P{x,y}` would have `y`
            // read as a POINTER and dereferenced.
            //
            // The enum arm above exists for exactly this fallthrough; enums were
            // caught only because their LLVM type differs enough to fail IR
            // verification (BUG_HUNT #41). Arrays share the str layout exactly,
            // so nothing failed and the wrong answer shipped. Refuse instead —
            // the same choice the `+` guard at the top of this function makes.
            (BasicValueEnum::StructValue(_), BasicValueEnum::StructValue(_))
                if matches!(op, ast::BinOp::Eq | ast::BinOp::NotEq) && !matches!(ty, Type::Str) =>
            {
                // An array of FIXED-SIZE SCALARS can be compared exactly:
                // same length, then memcmp over `len * stride` bytes. That is
                // what `str_eq` already does with a stride of 1 — which is
                // precisely why it gave the wrong answer here.
                //
                // Only for scalar elements. An element type containing a
                // POINTER (str, nested slice, struct) would have memcmp compare
                // the pointers, so two equal-by-value arrays at different
                // addresses would read as different. Those keep refusing.
                if let Type::Slice(elem) = ty {
                    if matches!(
                        **elem,
                        Type::I8
                            | Type::I16
                            | Type::I32
                            | Type::I64
                            | Type::U8
                            | Type::U16
                            | Type::U32
                            | Type::U64
                            | Type::F32
                            | Type::F64
                            | Type::Bool
                            | Type::Decimal
                    ) {
                        if let Some(v) = self.emit_scalar_array_eq(op, lhs, rhs, elem) {
                            return v;
                        }
                    }
                }
                // Structs and tuples compare FIELD-WISE, recursively. Refusing
                // them was sound but a capability gap: `a == b` on a plain
                // record is ordinary code, and the interpreter has always done
                // structural equality. `emit_value_eq` returns None for any
                // field it cannot compare faithfully, and then this still
                // refuses — a PARTIAL comparison would be a wrong answer
                // wearing the shape of a right one.
                if matches!(ty, Type::Struct(_) | Type::Tuple(_)) {
                    if let Some(eq) = self.emit_value_eq(lhs, rhs, ty) {
                        let out = if matches!(op, ast::BinOp::NotEq) {
                            build_wrappers::w_not(&self.ir.builder, eq, "cne")
                        } else {
                            eq
                        };
                        return out.into();
                    }
                }
                let what = match ty {
                    Type::Slice(_) => "array",
                    _ => "composite value",
                };
                let msg = format!(
                    "codegen error [E0910]: native codegen does not lower {what} equality (`==`/`!=`). The interpreter compares them structurally; run under `axon run`."
                );
                self.record_error(msg);
                self.ir.context.bool_type().const_int(0, false).into()
            }

            // String struct equality: `a == b` / `a != b` where both are { i64, i8* }.
            // Delegates to the str_eq builtin function declared in declare_builtins.
            (BasicValueEnum::StructValue(l), BasicValueEnum::StructValue(r))
                if matches!(op, ast::BinOp::Eq | ast::BinOp::NotEq) =>
            {
                let str_eq_fn = self.ir.module.get_function("str_eq");
                if let Some(eq_fn) = str_eq_fn {
                    let result = self
                        .ir
                        .builder
                        .build_call(eq_fn, &[l.into(), r.into()], "seq")
                        .unwrap()
                        .try_as_basic_value()
                        .basic()
                        .unwrap()
                        .into_int_value();
                    if matches!(op, ast::BinOp::NotEq) {
                        // Flip the result: NotEq = !Eq
                        build_wrappers::w_not(&self.ir.builder, result, "sne").into()
                    } else {
                        result.into()
                    }
                } else {
                    // str_eq not declared yet — return false (shouldn't happen)
                    self.ir.context.bool_type().const_int(0, false).into()
                }
            }

            // Mismatched or unsupported operands. This returned `lhs`
            // unchanged — a successful build printing the left operand as
            // the result. Refuse instead (AX-24 audit).
            (l, _) => {
                let msg = format!(
                    "codegen error [E0910]: native codegen does not lower the binary operator `{op:?}` on operands of type `{ty:?}`. The interpreter supports it; run under `axon run`. Returning the left operand would silently produce a wrong answer."
                );
                self.record_error(msg);
                l
            }
        }
    }

    // ── If/else emission ──────────────────────────────────────────────────────

    pub(super) fn emit_if(
        &mut self,
        cond: BasicValueEnum<'ctx>,
        then_expr: &ast::Expr,
        else_expr: Option<&ast::Expr>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let cond_int = match cond {
            BasicValueEnum::IntValue(i) => i,
            _ => return None,
        };
        if let Some(done) = self.emit_if_speculated(cond_int, then_expr, else_expr, fn_val) {
            return done;
        }

        let then_bb = self.ir.context.append_basic_block(fn_val, "if_then");
        let else_bb = self.ir.context.append_basic_block(fn_val, "if_else");
        let merge_bb = self.ir.context.append_basic_block(fn_val, "if_merge");

        self.ir
            .builder
            .build_conditional_branch(cond_int, then_bb, else_bb)
            .unwrap();

        // Then branch.
        self.ir.builder.position_at_end(then_bb);
        let then_val = self.emit_expr(then_expr, fn_val);
        let then_end = self.ir.builder.get_insert_block().unwrap();
        if then_end.get_terminator().is_none() {
            build_wrappers::w_br(&self.ir.builder, merge_bb);
        }

        // Else branch.
        self.ir.builder.position_at_end(else_bb);
        let else_val = if let Some(e) = else_expr {
            self.emit_expr(e, fn_val)
        } else {
            None
        };
        let else_end = self.ir.builder.get_insert_block().unwrap();
        if else_end.get_terminator().is_none() {
            build_wrappers::w_br(&self.ir.builder, merge_bb);
        }

        self.ir.builder.position_at_end(merge_bb);

        // Build phi if both branches produce a value of the same type.
        match (then_val, else_val) {
            (Some(tv), Some(ev)) if tv.get_type() == ev.get_type() => {
                let phi = build_wrappers::w_phi(&self.ir.builder, tv.get_type(), "ifval");
                phi.add_incoming(&[(&tv, then_end), (&ev, else_end)]);
                Some(phi.as_basic_value())
            }
            (Some(tv), None) => {
                // No else branch. We need a phi only if then_end actually flows
                // to merge_bb (i.e., it did not end with `return`).
                // else_end always flows to merge_bb (unconditional branch above).
                let zero = tv.get_type().const_zero();
                // Check if then_end branches to merge_bb (not a return).
                let then_flows_to_merge = then_end
                    .get_terminator()
                    .map(|t| {
                        // It's a branch, not unreachable/return
                        matches!(
                            t.get_opcode(),
                            InstructionOpcode::UncondBr | InstructionOpcode::CondBr
                        )
                    })
                    .unwrap_or(false);
                if then_flows_to_merge {
                    let phi = build_wrappers::w_phi(&self.ir.builder, tv.get_type(), "ifval");
                    phi.add_incoming(&[(&tv, then_end), (&zero, else_end)]);
                    Some(phi.as_basic_value())
                } else {
                    // then_end returns — merge_bb only has else_end as predecessor.
                    // Return zero as the value (the if-without-else produces Unit).
                    Some(zero)
                }
            }
            _ => None,
        }
    }

    /// AX-70: an `if` whose arms are side-effect-free i64 arithmetic with at
    /// least one checked `+`/`-`/`*` (`if c { a } else { b }`, or arms that
    /// assign one i64 local: `if c { n = n + 1 }`) evaluates both arms with
    /// the wrapping ops and `select`s the value. A fault in either arm goes
    /// to a cold path: if the taken arm faulted, it re-runs that arm checked,
    /// which panics with the same message as the branchy lowering; a fault
    /// in the other arm returns to the selected value. A checked op in an
    /// arm is an exit LLVM cannot speculate, so the branchy form kept a
    /// data-dependent branch; this one leaves a `select` the backend turns
    /// into `cmov`, and a fault branch that is never taken.
    ///
    /// `None`: not this shape, emit the branchy `if`. `Some(v)`: done, `v`
    /// is the `if`'s value.
    fn emit_if_speculated(
        &mut self,
        cond: inkwell::values::IntValue<'ctx>,
        then_expr: &ast::Expr,
        else_expr: Option<&ast::Expr>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<Option<BasicValueEnum<'ctx>>> {
        if !matches!(self.arith_mode, ArithMode::Checked) || cond.get_type().get_bit_width() != 1 {
            return None;
        }
        let i64_ty = self.ir.context.i64_type();
        let then_e = Self::single_expr(then_expr);
        let else_e = else_expr.map(Self::single_expr);
        // `target`: the local both arms assign (a missing else keeps it).
        let (target, then_v, else_v) = match (then_e, else_e) {
            (ast::Expr::Assign { name, value }, None) => (Some(name), &**value, None),
            (
                ast::Expr::Assign { name, value },
                Some(ast::Expr::Assign {
                    name: n2,
                    value: v2,
                }),
            ) if name == n2 => (Some(name), &**value, Some(&**v2)),
            (t, Some(e)) => (None, t, Some(e)),
            _ => return None,
        };
        let target_ptr = match target {
            Some(name) if self.is_i64_local(name) => Some(self.locals.get(name)?.0),
            Some(_) => return None,
            None => None,
        };
        let arms_ok = self.is_speculable(then_v)
            && else_v.is_none_or(|e| self.is_speculable(e))
            && (Self::has_overflow_op(then_v) || else_v.is_some_and(Self::has_overflow_op));
        if !arms_ok {
            return None;
        }

        // Two passes over the arms. The first, here, computes each arm's
        // wrapped value and fault bit; the fast path branches on the faults'
        // OR before the `if`, so the test depends on neither the condition
        // nor a phi that jump threading could push back into an arm. At an
        // optimising level the second pass emits the value as a diamond of
        // wrapping arms meeting in a phi: every arm op stays under its
        // condition, so `x / 2` in `if x % 2 == 0 { x / 2 }` becomes an exact
        // `ashr` (AX-76), which a `select` built here would hide. The arms
        // hold no call and no branch, so SimplifyCFG folds the diamond into a
        // `select`, the if-conversion clang's C gets. O0 runs no SimplifyCFG,
        // so the diamond would stay a data-dependent branch there (AX-80):
        // it `select`s the first pass's values instead.
        let fresh = || ArithMode::Collect(Speculation::default());
        let saved = std::mem::replace(&mut self.arith_mode, fresh());
        let spec_tv = self.emit_expr(then_v, fn_val);
        let ArithMode::Collect(t_spec) = std::mem::replace(&mut self.arith_mode, fresh()) else {
            unreachable!("AX-70: arith mode left Collect inside a speculated arm");
        };
        let t_flag = t_spec.fault(&self.ir.builder, i64_ty);
        let spec_ev = else_v.and_then(|e| self.emit_expr(e, fn_val));
        let ArithMode::Collect(e_spec) = std::mem::replace(&mut self.arith_mode, saved) else {
            unreachable!("AX-70: arith mode left Collect inside a speculated arm");
        };
        let e_flag = e_spec.fault(&self.ir.builder, i64_ty);
        let fault = match (t_flag, e_flag) {
            (Some(t), Some(e)) => Some(build_wrappers::w_or(&self.ir.builder, t, e, "spec_fault")),
            (f, None) | (None, f) => f,
        };
        let head_bb = self.ir.context.append_basic_block(fn_val, "spec_head");
        if let Some(fault) = fault {
            let slow_bb = self.ir.context.append_basic_block(fn_val, "spec_slow");
            let rerun_bb = self.ir.context.append_basic_block(fn_val, "spec_rerun");
            build_wrappers::w_cond_br(&self.ir.builder, fault, slow_bb, head_bb);
            // Some arm overflowed. If it is not the taken one, the fast
            // path's value is right; else re-run the taken arm checked: its
            // first faulting op panics with its own operands (the wrapped
            // values before it equal the checked ones).
            self.ir.builder.position_at_end(slow_bb);
            let no = self.ir.context.bool_type().const_zero();
            let taken = build_wrappers::w_select(
                &self.ir.builder,
                cond,
                t_flag.unwrap_or(no).into(),
                e_flag.unwrap_or(no).into(),
                "spec_taken_fault",
            )
            .into_int_value();
            build_wrappers::w_cond_br(&self.ir.builder, taken, rerun_bb, head_bb);
            let rerun_arm = |bb, arm: Option<&ast::Expr>, this: &mut Self| {
                this.ir.builder.position_at_end(bb);
                if let Some(arm) = arm {
                    let _ = this.emit_expr(arm, fn_val);
                }
                build_wrappers::w_unreachable(&this.ir.builder);
            };
            match (t_flag.is_some(), e_flag.is_some()) {
                (true, true) => {
                    let rt = self
                        .ir
                        .context
                        .append_basic_block(fn_val, "spec_rerun_then");
                    let re = self
                        .ir
                        .context
                        .append_basic_block(fn_val, "spec_rerun_else");
                    self.ir.builder.position_at_end(rerun_bb);
                    build_wrappers::w_cond_br(&self.ir.builder, cond, rt, re);
                    rerun_arm(rt, Some(then_v), self);
                    rerun_arm(re, else_v, self);
                }
                (true, false) => rerun_arm(rerun_bb, Some(then_v), self),
                _ => rerun_arm(rerun_bb, else_v, self),
            }
        } else {
            build_wrappers::w_br(&self.ir.builder, head_bb);
        }

        self.ir.builder.position_at_end(head_bb);
        let value = if self.opt_level.is_optimized() {
            self.emit_spec_diamond(cond, then_v, else_v, target_ptr, fn_val)
        } else {
            // Both values were computed before the fault branch, whose block
            // dominates `head_bb`. A missing else keeps the target, which no
            // speculable arm writes.
            let ev = match (spec_ev, target_ptr) {
                (Some(ev), _) => Some(ev),
                (None, Some(ptr)) if else_v.is_none() => Some(build_wrappers::w_load(
                    &self.ir.builder,
                    i64_ty.into(),
                    ptr,
                    "spec_keep",
                )),
                _ => None,
            };
            let (Some(BasicValueEnum::IntValue(tv)), Some(BasicValueEnum::IntValue(ev))) =
                (spec_tv, ev)
            else {
                unreachable!("AX-70: a speculable if arm did not lower to an i64");
            };
            assert!(
                tv.get_type() == i64_ty && ev.get_type() == i64_ty,
                "AX-70: a speculable if arm is not i64"
            );
            build_wrappers::w_select(&self.ir.builder, cond, tv.into(), ev.into(), "spec_val")
        };
        match target_ptr {
            Some(ptr) => {
                build_wrappers::w_store(&self.ir.builder, ptr, value);
                Some(None)
            }
            None => Some(Some(value)),
        }
    }

    /// AX-76: the speculated `if`'s value as a diamond of wrapping arms
    /// meeting in a phi, emitted from `head_bb` (the builder's block); the
    /// builder ends in the merge block.
    fn emit_spec_diamond(
        &mut self,
        cond: inkwell::values::IntValue<'ctx>,
        then_v: &ast::Expr,
        else_v: Option<&ast::Expr>,
        target_ptr: Option<inkwell::values::PointerValue<'ctx>>,
        fn_val: FunctionValue<'ctx>,
    ) -> BasicValueEnum<'ctx> {
        let i64_ty = self.ir.context.i64_type();
        let then_bb = self.ir.context.append_basic_block(fn_val, "spec_then");
        let else_bb = self.ir.context.append_basic_block(fn_val, "spec_else");
        let merge_bb = self.ir.context.append_basic_block(fn_val, "spec_merge");
        build_wrappers::w_cond_br(&self.ir.builder, cond, then_bb, else_bb);
        let saved = std::mem::replace(
            &mut self.arith_mode,
            ArithMode::Collect(Speculation::default()),
        );
        self.ir.builder.position_at_end(then_bb);
        let tv = self.emit_expr(then_v, fn_val);
        let then_end = self
            .ir
            .builder
            .get_insert_block()
            .expect("builder is positioned");
        build_wrappers::w_br(&self.ir.builder, merge_bb);
        self.ir.builder.position_at_end(else_bb);
        let ev = match (else_v, target_ptr) {
            (Some(e), _) => self.emit_expr(e, fn_val),
            (None, Some(ptr)) => Some(build_wrappers::w_load(
                &self.ir.builder,
                i64_ty.into(),
                ptr,
                "spec_keep",
            )),
            (None, None) => None,
        };
        let else_end = self
            .ir
            .builder
            .get_insert_block()
            .expect("builder is positioned");
        build_wrappers::w_br(&self.ir.builder, merge_bb);
        // The faults were taken above; this pass's collected bits are dead.
        self.arith_mode = saved;
        self.ir.builder.position_at_end(merge_bb);
        // `is_speculable` admits only i64 arithmetic, so both arms lower to
        // an i64; anything else is a lowering bug.
        let (Some(BasicValueEnum::IntValue(tv)), Some(BasicValueEnum::IntValue(ev))) = (tv, ev)
        else {
            unreachable!("AX-70: a speculable if arm did not lower to an i64");
        };
        assert!(
            tv.get_type() == i64_ty && ev.get_type() == i64_ty,
            "AX-70: a speculable if arm is not i64"
        );
        let value = build_wrappers::w_phi(&self.ir.builder, i64_ty.into(), "spec_val");
        value.add_incoming(&[(&tv, then_end), (&ev, else_end)]);
        value.as_basic_value()
    }

    /// The expression a block of exactly one statement evaluates (a block
    /// opens no scope native code lowers), else `e`.
    fn single_expr(e: &ast::Expr) -> &ast::Expr {
        match e {
            ast::Expr::Block(stmts) if stmts.len() == 1 => Self::single_expr(&stmts[0].expr),
            _ => e,
        }
    }

    /// A local whose native slot is a signed (or untyped) i64.
    fn is_i64_local(&self, name: &str) -> bool {
        self.locals
            .get(name)
            .is_some_and(|(_, ty)| *ty == self.ir.context.i64_type().into())
            && matches!(self.local_types.get(name), None | Some(Type::I64))
    }

    /// AX-70: `e` is i64 arithmetic that may run when its `if` arm is not
    /// taken: literals, i64 locals, `+`/`-`/`*` (checked: its fault is
    /// collected, not raised) and `/`/`%` by a constant other than 0 and -1
    /// (AX-74: no guard at all). Anything else may trap or have an effect.
    fn is_speculable(&self, e: &ast::Expr) -> bool {
        match e {
            ast::Expr::Literal(ast::Literal::Int(_)) => true,
            ast::Expr::Ident(name) => self.is_i64_local(name),
            ast::Expr::BinOp { op, left, right } => match op {
                ast::BinOp::Add | ast::BinOp::Sub | ast::BinOp::Mul => {
                    self.is_speculable(left) && self.is_speculable(right)
                }
                ast::BinOp::Div | ast::BinOp::Rem => {
                    self.is_speculable(left)
                        && matches!(**right, ast::Expr::Literal(ast::Literal::Int(k)) if k != 0 && k != -1)
                }
                _ => false,
            },
            ast::Expr::Block(stmts) if stmts.len() == 1 => self.is_speculable(&stmts[0].expr),
            _ => false,
        }
    }

    /// `e` contains a `+`/`-`/`*` (the ops whose check blocks if-conversion).
    fn has_overflow_op(e: &ast::Expr) -> bool {
        match e {
            ast::Expr::BinOp { op, left, right } => {
                matches!(op, ast::BinOp::Add | ast::BinOp::Sub | ast::BinOp::Mul)
                    || Self::has_overflow_op(left)
                    || Self::has_overflow_op(right)
            }
            ast::Expr::Block(stmts) => stmts.iter().any(|s| Self::has_overflow_op(&s.expr)),
            _ => false,
        }
    }

    /// AX-76: collect into `out` the `n + 1` value of every `n = n + 1` that
    /// cannot overflow, because it is a counter bumped at most once per trip
    /// of an exclusive range loop `for k in lo..end` with a literal `lo`
    /// and `n` starts at a literal `c0 <= lo`. The loop runs at most
    /// `end - lo <= i64::MAX - lo` trips, so `n` stays at most
    /// `c0 + i64::MAX - lo <= i64::MAX`. The proof is syntactic and bails
    /// on anything it cannot see through: the bump must be the only write
    /// to `n` in the body and outside every nested loop; the body must not
    /// rebind `n`, borrow it, write the loop variable, or hold a closure,
    /// `match`, `while let`, handler, `spawn`, `select`, `comptime` or
    /// inline asm; and `let n = c0` must be an earlier statement of the
    /// loop's own statement list, with no statement between them (nor the
    /// range bounds) mentioning `n`.
    pub(super) fn collect_bounded_bumps(
        root: &ast::Expr,
        out: &mut std::collections::HashSet<*const ast::Expr>,
    ) {
        ast::walk_expr(root, &mut |e| {
            let stmts: &[ast::Stmt] = match e {
                ast::Expr::Block(s) => s,
                ast::Expr::While { body, .. }
                | ast::Expr::WhileLet { body, .. }
                | ast::Expr::For { body, .. } => body,
                _ => return,
            };
            for (i, s) in stmts.iter().enumerate() {
                if let ast::Expr::For {
                    var,
                    start,
                    end,
                    body,
                    inclusive: false,
                } = &s.expr
                {
                    if let ast::Expr::Literal(ast::Literal::Int(lo)) = **start {
                        Self::loop_bounded_bumps(var, lo, end, body, &stmts[..i], out);
                    }
                }
            }
        });
    }

    fn loop_bounded_bumps(
        var: &str,
        lo: i64,
        end: &ast::Expr,
        body: &[ast::Stmt],
        before: &[ast::Stmt],
        out: &mut std::collections::HashSet<*const ast::Expr>,
    ) {
        use ast::Expr as E;
        let mut nodes: Vec<&ast::Expr> = Vec::new();
        for s in body {
            ast::walk_expr(&s.expr, &mut |e| nodes.push(e));
        }
        if nodes.iter().any(|e| {
            matches!(
                e,
                E::Lambda { .. }
                    | E::Spawn(_)
                    | E::InlineAsm { .. }
                    | E::WithHandler { .. }
                    | E::Match { .. }
                    | E::WhileLet { .. }
                    | E::Select(_)
                    | E::Comptime(_)
                    | E::Own { .. }
                    | E::RefBind { .. }
            )
        }) {
            return;
        }
        let writes = |n: &str| {
            nodes
                .iter()
                .filter(|e| matches!(e, E::Assign { name, .. } if name == n))
                .count()
        };
        let binds = |n: &str| {
            nodes.iter().any(|e| match e {
                E::Let { name, .. } => name == n,
                E::For { var, .. } => var == n,
                E::UnaryOp {
                    op: ast::UnaryOp::Ref | ast::UnaryOp::RefMut,
                    operand,
                } => matches!(&**operand, E::Ident(x) if x == n),
                E::AssignTo { place, .. } => Self::mentions(place, n),
                _ => false,
            })
        };
        if writes(var) > 0 || binds(var) {
            return;
        }
        // Names written inside a loop nested in the body: such a write can
        // run many times per trip.
        let mut looped: Vec<&str> = Vec::new();
        for e in &nodes {
            if matches!(e, E::While { .. } | E::For { .. }) {
                ast::walk_expr(e, &mut |w| {
                    if let E::Assign { name, .. } = w {
                        looped.push(name);
                    }
                });
            }
        }
        for e in &nodes {
            let E::Assign { name: n, value } = e else {
                continue;
            };
            let E::BinOp {
                op: ast::BinOp::Add,
                left,
                right,
            } = &**value
            else {
                continue;
            };
            let is_n = |x: &ast::Expr| matches!(x, E::Ident(id) if id == n);
            let is_one = |x: &ast::Expr| matches!(x, E::Literal(ast::Literal::Int(1)));
            if !(is_n(left) && is_one(right) || is_one(left) && is_n(right))
                || n == var
                || writes(n) != 1
                || binds(n)
                || looped.contains(&n.as_str())
                || Self::mentions(end, n)
            {
                continue;
            }
            if Self::literal_start(n, before).is_some_and(|c0| c0 <= lo) {
                out.insert(&**value as *const ast::Expr);
            }
        }
    }

    /// The literal `c0` of the last `let n = c0` in `before`, if no later
    /// statement there mentions `n`.
    fn literal_start(n: &str, before: &[ast::Stmt]) -> Option<i64> {
        for s in before.iter().rev() {
            match &s.expr {
                ast::Expr::Let { name, value, .. } if name == n => {
                    return match **value {
                        ast::Expr::Literal(ast::Literal::Int(c0)) => Some(c0),
                        _ => None,
                    };
                }
                e if Self::mentions(e, n) => return None,
                _ => {}
            }
        }
        None
    }

    /// `e` reads, writes, binds or captures the name `n` anywhere.
    fn mentions(e: &ast::Expr, n: &str) -> bool {
        let mut hit = false;
        ast::walk_expr(e, &mut |x| {
            hit |= match x {
                ast::Expr::Ident(id) => id == n,
                ast::Expr::Assign { name, .. }
                | ast::Expr::Let { name, .. }
                | ast::Expr::Own { name, .. }
                | ast::Expr::RefBind { name, .. } => name == n,
                ast::Expr::For { var, .. } => var == n,
                ast::Expr::Lambda { captures, .. } => captures.iter().any(|(c, _)| c == n),
                _ => false,
            };
        });
        hit
    }

    /// AX-76: a bump [`Self::collect_bounded_bumps`] proved cannot
    /// overflow, as an unchecked `add nsw`. `None` (emit it checked) when
    /// the counter's slot is not a signed i64.
    fn emit_bounded_bump(
        &mut self,
        left: &ast::Expr,
        right: &ast::Expr,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let id = if matches!(left, ast::Expr::Ident(_)) {
            left
        } else {
            right
        };
        let ast::Expr::Ident(n) = id else {
            return None;
        };
        if !self.is_i64_local(n) {
            return None;
        }
        let BasicValueEnum::IntValue(v) = self.emit_expr(id, fn_val)? else {
            return None;
        };
        let one = v.get_type().const_int(1, false);
        Some(
            self.ir
                .builder
                .build_int_nsw_add(v, one, "bump")
                .ok()?
                .into(),
        )
    }
    // ── Phase 3 decomposition: per-Expr-variant helper methods ────────

    /// Auto-extracted from `emit_expr` (Phase 3 decomposition).
    pub(super) fn emit_fmt_str(
        &mut self,
        parts: &[ast::FmtPart],
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        // We build the result left-to-right:
        //   acc = ""
        //   for each part: acc = axon_concat(acc, part_value)
        let i8_ptr = self.ir.context.ptr_type(inkwell::AddressSpace::default());
        let i64_ty = self.ir.context.i64_type();
        let str_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), i8_ptr.into()], false);

        // Start with an empty string literal (use a unique name per fmtstr).
        let fmtstr_id = self.fmtstr_counter;
        self.fmtstr_counter += 1;
        let empty_arr_ty = self.ir.context.i8_type().array_type(1);
        let empty_name = format!("fmtstr_empty_{fmtstr_id}");
        let empty_global = self.ir.module.add_global(empty_arr_ty, None, &empty_name);
        empty_global.set_initializer(
            &self.ir.context.i8_type().const_array(&[self
                .ir
                .context
                .i8_type()
                .const_int(0, false)]),
        );
        empty_global.set_constant(true);
        let empty_ptr = self
            .ir
            .builder
            .build_pointer_cast(empty_global.as_pointer_value(), i8_ptr, "emptyptr")
            .unwrap();

        // Build the empty str struct as the initial accumulator.
        let init_alloca = build_wrappers::w_alloca(&self.ir.builder, str_ty.into(), "fmtinit");
        let init_len_ptr =
            build_wrappers::w_struct_gep(&self.ir.builder, str_ty.into(), init_alloca, 0, "il");
        let init_dat_ptr =
            build_wrappers::w_struct_gep(&self.ir.builder, str_ty.into(), init_alloca, 1, "id");
        build_wrappers::w_store(
            &self.ir.builder,
            init_len_ptr,
            i64_ty.const_int(0, false).into(),
        );
        build_wrappers::w_store(&self.ir.builder, init_dat_ptr, empty_ptr.into());
        let mut acc: BasicValueEnum<'ctx> = self
            .ir
            .builder
            .build_load(str_ty, init_alloca, "fmtacc0")
            .unwrap();

        let concat_fn = self.functions.get("axon_concat").copied()?;

        for part in parts {
            let part_val: BasicValueEnum<'ctx> = match part {
                ast::FmtPart::Lit(s) => {
                    // Emit the literal as a str value.
                    let bytes = s.as_bytes();
                    let lit_len = i64_ty.const_int(bytes.len() as u64, false);
                    let arr_ty = self.ir.context.i8_type().array_type(bytes.len() as u32 + 1);
                    let lit_name = format!("fmtlit_{fmtstr_id}_{}", self.fmtstr_counter);
                    self.fmtstr_counter += 1;
                    let g = self.ir.module.add_global(arr_ty, None, &lit_name);
                    let byte_vals: Vec<_> = bytes
                        .iter()
                        .chain(std::iter::once(&0u8))
                        .map(|&b| self.ir.context.i8_type().const_int(b as u64, false))
                        .collect();
                    g.set_initializer(&self.ir.context.i8_type().const_array(&byte_vals));
                    g.set_constant(true);
                    let lit_ptr = self
                        .ir
                        .builder
                        .build_pointer_cast(g.as_pointer_value(), i8_ptr, "litptr")
                        .unwrap();
                    let lit_alloca =
                        build_wrappers::w_alloca(&self.ir.builder, str_ty.into(), "litstr");
                    let lp = build_wrappers::w_struct_gep(
                        &self.ir.builder,
                        str_ty.into(),
                        lit_alloca,
                        0,
                        "lp",
                    );
                    let dp = build_wrappers::w_struct_gep(
                        &self.ir.builder,
                        str_ty.into(),
                        lit_alloca,
                        1,
                        "dp",
                    );
                    build_wrappers::w_store(&self.ir.builder, lp, lit_len.into());
                    build_wrappers::w_store(&self.ir.builder, dp, lit_ptr.into());
                    build_wrappers::w_load(&self.ir.builder, str_ty.into(), lit_alloca, "litval")
                }
                ast::FmtPart::Expr(e) => {
                    // Render by the STATIC type (AX-49). The interpreter
                    // prints any value (`P { x: 1 }`, `A::Lit { v: 4 }`,
                    // `Some(3)`, `[1, 2]`), and the LLVM shape cannot tell
                    // those apart: a `str`, an array and a struct
                    // `{ n: i64, p: *T }` are all `{i64, ptr}`. `display.rs`
                    // renders each type as the interpreter does. The static
                    // type is used only when its layout IS the value's, so a
                    // wrong guess cannot reinterpret the value's bytes.
                    let sem = self.sem_type_of_expr(e);
                    let v = self.emit_expr(e, fn_val)?;
                    let sem = sem.filter(|t| {
                        !Self::type_has_unknown(t) && self.llvm_type(t) == Some(v.get_type())
                    });
                    if let Some(t) = sem {
                        match self.display_blocker(&t, &mut std::collections::HashSet::new()) {
                            None => self.emit_value_display(v, &t)?,
                            Some(blocker) => {
                                let held = if blocker == t {
                                    String::new()
                                } else {
                                    format!(", which holds a `{}`", blocker.display())
                                };
                                self.record_error(format!(
                                    "codegen error [E0910]: native codegen cannot interpolate \
                                     a value of type `{}` in a string{held}: it has no native \
                                     rendering for that type. Interpolate the parts that \
                                     render, or use `axon run` (the interpreter prints it).",
                                    t.display()
                                ));
                                // Placeholder str so emission continues; the build
                                // aborts afterward on codegen_errors (never runs).
                                str_ty.const_zero().into()
                            }
                        }
                    } else {
                        // The static type is not known here: go by the value's
                        // shape, which is unambiguous only for scalars and `str`.
                        match v {
                            BasicValueEnum::StructValue(sv) => {
                                // A str is EXACTLY `{i64, i8*}`. Passing any other
                                // struct to axon_concat, which wants `{i64,ptr}`,
                                // was a raw "IR verification failed" crash.
                                let ft = sv.get_type();
                                let is_str = ft.count_fields() == 2
                                    && ft
                                        .get_field_type_at_index(0)
                                        .map(|t| {
                                            t.is_int_type()
                                                && t.into_int_type().get_bit_width() == 64
                                        })
                                        .unwrap_or(false)
                                    && ft
                                        .get_field_type_at_index(1)
                                        .map(|t| t.is_pointer_type())
                                        .unwrap_or(false);
                                if is_str {
                                    v
                                } else {
                                    let msg =
                                        "codegen error [E0910]: native codegen cannot interpolate \
                                    this value in a string: its static type is not known to \
                                    codegen at this point, so it cannot be rendered. Bind it \
                                    with a type-annotated `let` first, or use `axon run`."
                                            .to_string();
                                    self.record_error(msg);
                                    // Placeholder str so emission continues; the build
                                    // aborts afterward on codegen_errors (never runs).
                                    str_ty.const_zero().into()
                                }
                            }
                            BasicValueEnum::IntValue(iv) => {
                                if iv.get_type().get_bit_width() == 1 {
                                    // bool → to_str_bool
                                    if let Some(f) = self.functions.get("to_str_bool").copied() {
                                        build_wrappers::w_call(
                                            &self.ir.builder,
                                            f,
                                            &[iv.into()],
                                            "fmtb",
                                        )
                                        .try_as_basic_value()
                                        .basic()?
                                    } else {
                                        v
                                    }
                                } else {
                                    // i64 → to_str
                                    if let Some(f) = self.functions.get("to_str").copied() {
                                        build_wrappers::w_call(
                                            &self.ir.builder,
                                            f,
                                            &[iv.into()],
                                            "fmti",
                                        )
                                        .try_as_basic_value()
                                        .basic()?
                                    } else {
                                        v
                                    }
                                }
                            }
                            BasicValueEnum::FloatValue(fv) => {
                                // f64 → to_str_f64
                                if let Some(f) = self.functions.get("to_str_f64").copied() {
                                    build_wrappers::w_call(
                                        &self.ir.builder,
                                        f,
                                        &[fv.into()],
                                        "fmtf",
                                    )
                                    .try_as_basic_value()
                                    .basic()?
                                } else {
                                    v
                                }
                            }
                            _ => v,
                        }
                    }
                }
            };
            // acc = axon_concat(acc, part_val)
            let res = build_wrappers::w_call(
                &self.ir.builder,
                concat_fn,
                &[acc.into(), part_val.into()],
                "fmtcat",
            );
            acc = res.try_as_basic_value().basic()?;
        }

        Some(acc)
    }

    /// Auto-extracted from `emit_expr` (Phase 3 decomposition).
    pub(super) fn emit_for_in(
        &mut self,
        var: &str,
        start: &ast::Expr,
        end: &ast::Expr,
        body: &[ast::Stmt],
        inclusive: bool,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();

        // Evaluate start and end once before the loop.
        let start_val = match self.emit_expr(start, fn_val) {
            Some(BasicValueEnum::IntValue(i)) => i,
            _ => i64_ty.const_zero(),
        };
        let end_val = match self.emit_expr(end, fn_val) {
            Some(BasicValueEnum::IntValue(i)) => i,
            _ => i64_ty.const_zero(),
        };

        // Allocate induction variable on the stack.
        let var_ptr = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), var);
        build_wrappers::w_store(&self.ir.builder, var_ptr, start_val.into());
        // Register the variable so body statements can read it.
        self.locals
            .insert(var.to_string(), (var_ptr, i64_ty.into()));
        // ...and its type: without it `let v = [i, i + 1]` in the body had no
        // element type, so `v[0]` lowered to nothing and the enclosing `s = s +
        // v[0]` was silently dropped (native printed 0).
        let saved_var_type = self.local_types.insert(var.to_string(), Type::I64);

        let cond_bb = self.ir.context.append_basic_block(fn_val, "for.cond");
        let body_bb = self.ir.context.append_basic_block(fn_val, "for.body");
        let incr_bb = self.ir.context.append_basic_block(fn_val, "for.incr");
        let exit_bb = self.ir.context.append_basic_block(fn_val, "for.exit");

        self.loop_stack.push((incr_bb, exit_bb));

        // Jump to condition.
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        // Condition: i < end  (exclusive)  or  i <= end  (inclusive)
        self.ir.builder.position_at_end(cond_bb);
        let cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), var_ptr, "for.i")
            .into_int_value();
        let pred = if inclusive {
            inkwell::IntPredicate::SLE
        } else {
            inkwell::IntPredicate::SLT
        };
        let cmp = build_wrappers::w_int_compare(&self.ir.builder, pred, cur, end_val, "for.cmp");
        build_wrappers::w_cond_br(&self.ir.builder, cmp, body_bb, exit_bb);

        // Body.
        self.ir.builder.position_at_end(body_bb);
        for stmt in body {
            self.emit_expr(&stmt.expr, fn_val);
            if self
                .ir
                .builder
                .get_insert_block()
                .unwrap()
                .get_terminator()
                .is_some()
            {
                break;
            }
        }
        if self
            .ir
            .builder
            .get_insert_block()
            .unwrap()
            .get_terminator()
            .is_none()
        {
            build_wrappers::w_br(&self.ir.builder, incr_bb);
        }

        // Increment: i = i + 1
        self.ir.builder.position_at_end(incr_bb);
        let cur2 = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), var_ptr, "for.i2")
            .into_int_value();
        let next = build_wrappers::w_int_add(
            &self.ir.builder,
            cur2,
            i64_ty.const_int(1, false),
            "for.next",
        );
        build_wrappers::w_store(&self.ir.builder, var_ptr, next.into());
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.loop_stack.pop();
        self.locals.remove(var);
        match saved_var_type {
            Some(t) => self.local_types.insert(var.to_string(), t),
            None => self.local_types.remove(var),
        };

        self.ir.builder.position_at_end(exit_bb);
        Some(i64_ty.const_zero().into())
    }

    /// Auto-extracted from `emit_expr` (Phase 3 decomposition).
    pub(super) fn emit_while_let(
        &mut self,
        pattern: &ast::Pattern,
        expr: &ast::Expr,
        body: &[ast::Stmt],
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let cond_bb = self.ir.context.append_basic_block(fn_val, "wl.cond");
        let body_bb = self.ir.context.append_basic_block(fn_val, "wl.body");
        let exit_bb = self.ir.context.append_basic_block(fn_val, "wl.exit");

        self.loop_stack.push((cond_bb, exit_bb));
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        // Evaluate the scrutinee and test the pattern.
        self.ir.builder.position_at_end(cond_bb);
        let subject = match self.emit_expr(expr, fn_val) {
            Some(v) => v,
            None => {
                // A `while let` whose SUBJECT fails to lower used to branch
                // unconditionally into the body — compiling a lowering failure
                // into an INFINITE LOOP, with no diagnostic. That is the same
                // invent-something-rather-than-refuse shape as the fabricated
                // return value, in its worst form: a wrong answer can at least
                // be observed, a hang cannot be distinguished from slow work.
                //
                // MEASURED: unreached by all 328 corpus programs, and I could
                // not construct a witness — every subject I could write either
                // lowers or is already E0910-refused upstream with the build
                // aborting. So this is NOT claimed as a fixed live defect.
                //
                // It is changed anyway because it adds no dead code: the branch
                // already existed, and this only changes what it DOES. If it is
                // unreachable, both versions are equally unreachable; if it ever
                // becomes reachable, a refusal is correct where a silent hang is
                // catastrophic. The infinite branch is still emitted so the IR
                // stays well-formed, exactly as the zero placeholder is.
                self.record_error(format!(
                    "codegen error [E0910]: native codegen could not lower the subject of a `while let` in `{}` to a value. Refusing to emit a loop that would never terminate. Run it under the interpreter (`axon run`).",
                    fn_val.get_name().to_str().unwrap_or("<fn>")
                ));
                build_wrappers::w_br(&self.ir.builder, body_bb);
                self.loop_stack.pop();
                self.ir.builder.position_at_end(exit_bb);
                return Some(self.ir.context.i64_type().const_zero().into());
            }
        };
        let matches =
            self.emit_pattern_test(pattern, subject, self.infer_expr_sem_type(expr).as_ref());
        let cond_int = match matches {
            BasicValueEnum::IntValue(i) => i,
            _ => self.ir.context.bool_type().const_int(1, false),
        };
        build_wrappers::w_cond_br(&self.ir.builder, cond_int, body_bb, exit_bb);

        // Bind pattern variables and emit body.
        self.ir.builder.position_at_end(body_bb);
        let subject_sem_ty = self.infer_expr_sem_type(expr);
        let scope = self.begin_pattern_scope(pattern);
        self.emit_pattern_bindings(pattern, subject, subject_sem_ty.as_ref());
        for stmt in body {
            self.emit_expr(&stmt.expr, fn_val);
            if self
                .ir
                .builder
                .get_insert_block()
                .unwrap()
                .get_terminator()
                .is_some()
            {
                break;
            }
        }
        self.end_pattern_scope(scope);
        if self
            .ir
            .builder
            .get_insert_block()
            .unwrap()
            .get_terminator()
            .is_none()
        {
            build_wrappers::w_br(&self.ir.builder, cond_bb);
        }

        self.loop_stack.pop();
        self.ir.builder.position_at_end(exit_bb);
        Some(self.ir.context.i64_type().const_zero().into())
    }

    /// Auto-extracted from `emit_expr` (Phase 3 decomposition).
    pub(super) fn emit_while(
        &mut self,
        cond: &ast::Expr,
        body: &[ast::Stmt],
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let cond_bb = self.ir.context.append_basic_block(fn_val, "while.cond");
        let body_bb = self.ir.context.append_basic_block(fn_val, "while.body");
        let exit_bb = self.ir.context.append_basic_block(fn_val, "while.exit");

        // Push loop context so break/continue can find their targets.
        self.loop_stack.push((cond_bb, exit_bb));

        // Jump to condition check.
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        // Emit condition.
        self.ir.builder.position_at_end(cond_bb);
        let cond_val = match self.emit_expr(cond, fn_val) {
            Some(BasicValueEnum::IntValue(i)) => i,
            // An `Uncertain<bool>` condition branches on its inner bool (field 0),
            // same as `if` — confidence is irrelevant to control flow.
            Some(BasicValueEnum::StructValue(sv)) => {
                match self.ir.builder.build_extract_value(sv, 0, "unc_wcond") {
                    Ok(BasicValueEnum::IntValue(i)) => i,
                    _ => {
                        build_wrappers::w_br(&self.ir.builder, body_bb);
                        self.loop_stack.pop();
                        self.ir.builder.position_at_end(exit_bb);
                        return Some(self.ir.context.i64_type().const_zero().into());
                    }
                }
            }
            _ => {
                // If condition didn't produce a value, treat as infinite loop.
                build_wrappers::w_br(&self.ir.builder, body_bb);
                self.loop_stack.pop();
                self.ir.builder.position_at_end(exit_bb);
                return Some(self.ir.context.i64_type().const_zero().into());
            }
        };
        build_wrappers::w_cond_br(&self.ir.builder, cond_val, body_bb, exit_bb);

        // Emit body.
        self.ir.builder.position_at_end(body_bb);
        for stmt in body {
            self.emit_expr(&stmt.expr, fn_val);
            // Stop emitting if a terminator was added (e.g., return, break, continue).
            if self
                .ir
                .builder
                .get_insert_block()
                .unwrap()
                .get_terminator()
                .is_some()
            {
                break;
            }
        }
        // Jump back to condition if not already terminated.
        if self
            .ir
            .builder
            .get_insert_block()
            .unwrap()
            .get_terminator()
            .is_none()
        {
            build_wrappers::w_br(&self.ir.builder, cond_bb);
        }

        // Pop loop context after body is fully emitted.
        self.loop_stack.pop();

        // Continue after loop.
        self.ir.builder.position_at_end(exit_bb);
        Some(self.ir.context.i64_type().const_zero().into())
    }

    /// Auto-extracted from `emit_expr` (Phase 3 decomposition).
    pub(super) fn emit_select_expr(
        &mut self,
        arms: &[ast::SelectArm],
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i8_ptr = self.ir.context.ptr_type(AddressSpace::default());
        let i64_ty = self.ir.context.i64_type();
        let n = arms.len() as u64;

        // Allocate an array of i8* on the stack: [n x i8*]
        let arr_ty = i8_ptr.array_type(n as u32);
        let chans_alloca =
            build_wrappers::w_alloca(&self.ir.builder, arr_ty.into(), "select_chans");

        // Fill each slot with the channel pointer from each arm.
        // arm.recv is typically `ch.recv()` — extract the channel (receiver).
        for (i, arm) in arms.iter().enumerate() {
            let chan_expr = match &arm.recv {
                // `ch.recv()` — use the receiver `ch` as the channel
                ast::Expr::MethodCall { receiver, .. } => receiver.as_ref(),
                // `ch` — the channel expression itself
                other => other,
            };
            if let Some(chan_val) = self.emit_expr(chan_expr, fn_val) {
                // cast to i8* if needed
                let as_ptr = match chan_val {
                    BasicValueEnum::PointerValue(pv) => {
                        build_wrappers::w_pointer_cast(&self.ir.builder, pv, i8_ptr, "chan_ptr")
                    }
                    _ => continue,
                };
                let slot = unsafe {
                    build_wrappers::w_gep(
                        &self.ir.builder,
                        arr_ty.into(),
                        chans_alloca,
                        &[
                            i64_ty.const_int(0, false),
                            i64_ty.const_int(i as u64, false),
                        ],
                        "chan_slot",
                    )
                };
                build_wrappers::w_store(&self.ir.builder, slot, as_ptr.into());
            }
        }

        // Cast array pointer to i8** for __axon_select.
        let chans_ptr = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            chans_alloca,
            i8_ptr.get_context().ptr_type(AddressSpace::default()),
            "chans_ptr",
        );

        // Call __axon_select(chans, n) → i64 ready_idx.
        let ready_idx = if let Some(sel_fn) = self.functions.get("__axon_select").copied() {
            build_wrappers::w_call(
                &self.ir.builder,
                sel_fn,
                &[chans_ptr.into(), i64_ty.const_int(n, false).into()],
                "select_idx",
            )
            .try_as_basic_value()
            .basic()
        } else {
            None
        };

        let merge_bb = self.ir.context.append_basic_block(fn_val, "select.merge");
        let else_bb = self.ir.context.append_basic_block(fn_val, "select.else");

        // Build arm basic blocks.
        let arm_bbs: Vec<_> = arms
            .iter()
            .enumerate()
            .map(|(i, _)| {
                self.ir
                    .context
                    .append_basic_block(fn_val, &format!("select.arm{i}"))
            })
            .collect();

        // Build switch: pass all (tag, bb) cases at once.
        if let Some(BasicValueEnum::IntValue(iv)) = ready_idx {
            let cases: Vec<_> = arm_bbs
                .iter()
                .enumerate()
                .map(|(i, bb)| (i64_ty.const_int(i as u64, false), *bb))
                .collect();
            build_wrappers::w_switch(&self.ir.builder, iv, else_bb, &cases);
        } else {
            build_wrappers::w_br(&self.ir.builder, else_bb);
        }

        // Emit each arm body and jump to merge.
        for (arm, bb) in arms.iter().zip(arm_bbs.iter()) {
            self.ir.builder.position_at_end(*bb);
            self.emit_expr(&arm.body, fn_val);
            build_wrappers::w_br(&self.ir.builder, merge_bb);
        }

        // else: no arm ready — branch to merge (runtime will have blocked).
        self.ir.builder.position_at_end(else_bb);
        build_wrappers::w_br(&self.ir.builder, merge_bb);

        self.ir.builder.position_at_end(merge_bb);
        None
    }

    /// The `Type::Fn` of a lambda: annotated param types (`Unknown` for an
    /// unannotated `|x|`) and the body's inferred return type.
    fn lambda_sem_type(&mut self, params: &[ast::LambdaParam], body: &ast::Expr) -> Type {
        let ps = params
            .iter()
            .map(|p| {
                p.ty.as_ref()
                    .map(|t| self.axon_type_to_semantic(t))
                    .unwrap_or(Type::Unknown)
            })
            .collect();
        let ret = self
            .lambda_body_sem_type(params, body)
            .unwrap_or(Type::Unknown);
        Type::Fn(ps, Box::new(ret))
    }

    /// The semantic type an unannotated `let` binds. Lambdas (and arrays of
    /// them) need `&mut self` to type their bodies, so they are handled here
    /// rather than in `infer_expr_sem_type`: `let table = [|x: i64| x + 1, ..]`
    /// is a `[fn(i64) -> i64]`, so `table[0]` indexes with the closure layout
    /// and `let f = table[0]` is a callable `fn(i64) -> i64` (AX-24 / AX-25).
    fn let_value_sem_type(&mut self, value: &ast::Expr) -> Option<Type> {
        match value {
            ast::Expr::Lambda { params, body, .. } => Some(self.lambda_sem_type(params, body)),
            ast::Expr::Array(elems) => match elems.first() {
                Some(ast::Expr::Lambda { params, body, .. }) => {
                    Some(Type::Slice(Box::new(self.lambda_sem_type(params, body))))
                }
                _ => self.infer_expr_sem_type(value),
            },
            _ => self.infer_expr_sem_type(value),
        }
    }

    /// AX-25: the closure value of the top-level fn `name` named in VALUE
    /// position: the fat pointer `{__axon_fnval_<name>, null}`, exactly the
    /// shape a capture-free lambda has, so every closure consumer (a call
    /// through a local or an array element, `spawn`, a higher-order builtin)
    /// takes it unchanged. The interpreter's value is the forwarding lambda
    /// `|a0, ..| name(a0, ..)`; the thunk is that lambda's native form.
    fn emit_fn_value(&mut self, name: &str) -> Option<BasicValueEnum<'ctx>> {
        let thunk = self.fn_value_thunk(name)?;
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let closure_ty = self
            .ir
            .context
            .struct_type(&[ptr_ty.into(), ptr_ty.into()], false);
        let fn_ptr = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            thunk.as_global_value().as_pointer_value(),
            ptr_ty,
            "fnval_fp",
        );
        let fat = closure_ty.const_zero();
        let fat = build_wrappers::w_insert_value(&self.ir.builder, fat, fn_ptr.into(), 0, "fnval0")
            .into_struct_value();
        let fat = build_wrappers::w_insert_value(
            &self.ir.builder,
            fat,
            ptr_ty.const_null().into(),
            1,
            "fnval1",
        )
        .into_struct_value();
        Some(fat.into())
    }

    /// The closure-ABI thunk `i64 __axon_fnval_<name>(ptr env, params..)` of the
    /// top-level fn `name`: it ignores `env`, calls `name` directly (so the
    /// fn's own contracts, refinement checks and `@[adaptive]` logging run as
    /// for any direct call) and returns the result through the closure ABI
    /// exactly as `emit_lambda`'s return site does — bool zero-extended, other
    /// narrow ints sign- or zero-extended by signedness, f64 bitcast, unit as 0.
    /// A return type that ABI cannot carry (str, slice, tuple, struct,
    /// Option/Result, ...) is refused with E0910 — the same limit, for the same
    /// reason, that `emit_lambda` enforces. Built once per fn.
    fn fn_value_thunk(&mut self, name: &str) -> Option<FunctionValue<'ctx>> {
        if let Some(t) = self.fn_value_thunks.get(name) {
            return Some(*t);
        }
        let target = *self.functions.get(name)?;
        let ret_sem = self
            .fn_return_types
            .get(name)
            .cloned()
            .unwrap_or(Type::Unit);
        let ret_fits = matches!(
            ret_sem,
            Type::I8
                | Type::I16
                | Type::I32
                | Type::I64
                | Type::U8
                | Type::U16
                | Type::U32
                | Type::U64
                | Type::Bool
                | Type::F64
                | Type::Unit
                | Type::Never
        );
        let has_dyn_param = self.fndefs.get(name).is_some_and(|f| {
            f.params
                .iter()
                .any(|p| matches!(p.ty, ast::AxonType::DynTrait(_)))
        });
        if !ret_fits || has_dyn_param {
            let why = if has_dyn_param {
                "a `dyn` parameter (a closure call passes its argument unconverted)".to_string()
            } else {
                format!(
                    "a {} return — the closure ABI is i64-return (a closure value carries no \
                     return-type tag), the same limit lambdas have",
                    crate::doc::render_type(
                        self.fndefs
                            .get(name)
                            .and_then(|f| f.return_type.as_ref())
                            .expect("a non-unit return has a declared type")
                    )
                )
            };
            let msg = format!(
                "codegen error [E0910]: native codegen does not yet support using fn `{name}` as \
                 a value: it has {why}. Wrap the use in a lambda that returns a supported type, or \
                 run under the interpreter (`axon run`)."
            );
            self.record_error(msg);
            return None;
        }

        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let target_params = target.get_type().get_param_types();
        let mut thunk_params: Vec<BasicMetadataTypeEnum<'ctx>> = vec![ptr_ty.into()];
        thunk_params.extend(target_params.iter().copied());
        let thunk = self.ir.module.add_function(
            &format!("__axon_fnval_{name}"),
            i64_ty.fn_type(&thunk_params, false),
            Some(inkwell::module::Linkage::Internal),
        );
        let saved_ip = self.ir.builder.get_insert_block();
        let entry = self.ir.context.append_basic_block(thunk, "entry");
        self.ir.builder.position_at_end(entry);
        let fwd: Vec<BasicMetadataValueEnum<'ctx>> = (1..=target_params.len() as u32)
            .map(|i| thunk.get_nth_param(i).expect("thunk param").into())
            .collect();
        let call = build_wrappers::w_call(&self.ir.builder, target, &fwd, "fnval_call");
        call.set_call_convention(target.get_call_conventions());
        let unsigned = matches!(ret_sem, Type::U8 | Type::U16 | Type::U32 | Type::U64);
        let ret: BasicValueEnum<'ctx> = match call.try_as_basic_value().basic() {
            None => i64_ty.const_zero().into(),
            Some(BasicValueEnum::IntValue(iv)) => match iv.get_type().get_bit_width() {
                64 => iv.into(),
                1 => build_wrappers::w_int_z_extend(&self.ir.builder, iv, i64_ty, "fnval_zext")
                    .into(),
                _ if unsigned => {
                    build_wrappers::w_int_z_extend(&self.ir.builder, iv, i64_ty, "fnval_zext")
                        .into()
                }
                _ => build_wrappers::w_int_s_extend(&self.ir.builder, iv, i64_ty, "fnval_sext")
                    .into(),
            },
            Some(BasicValueEnum::FloatValue(fv)) => self
                .ir
                .builder
                .build_bit_cast(fv, i64_ty, "fnval_f2i")
                .unwrap(),
            Some(other) => unreachable!(
                "fn `{name}` returns {ret_sem:?} (checked closure-ABI-representable) but lowered \
                 to {other:?}"
            ),
        };
        build_wrappers::w_ret(&self.ir.builder, ret);
        if let Some(b) = saved_ip {
            self.ir.builder.position_at_end(b);
        }
        self.fn_value_thunks.insert(name.to_string(), thunk);
        Some(thunk)
    }

    /// Call the closure `fat` (`{fn_ptr, env_ptr}`) with `args`. `sig` is the
    /// closure's declared signature when known (see `closure_call_sig`): each
    /// argument is coerced to its declared parameter type and built against it
    /// (a bare `None`/`Ok(..)` gets the param's full layout, as on the direct
    /// call path), and the i64-ABI result is converted back to the declared
    /// return type.
    fn emit_closure_call(
        &mut self,
        fat: inkwell::values::StructValue<'ctx>,
        sig: Option<(Vec<Option<Type>>, Option<Type>)>,
        args: &[ast::Expr],
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let i64_ty = self.ir.context.i64_type();
        let fp = build_wrappers::w_extract_value(&self.ir.builder, fat, 0, "cfp");
        let ep = build_wrappers::w_extract_value(&self.ir.builder, fat, 1, "cep");
        // Build arg list: env_ptr first, then explicit args.
        // Track each arg's ACTUAL LLVM type so the indirect-call
        // signature matches the value passed (a str arg is a
        // {i64,ptr} struct, not an i64) — and emit_lambda declares
        // its params from the same annotation, so the two agree.
        //
        // AUDIT T37 (finding F061). Using the ARGUMENT's own LLVM
        // type here is wrong whenever the lambda declared something
        // narrower: `let g = |x: i32| …; g(0-3)` emitted
        // `call i64 %cfp(ptr, i64 -3)` against a function declared
        // `(ptr, i32)`. That mismatch is UB, and it showed: the same
        // lambda printed -5 or 4294967291 depending purely on
        // whether an unrelated f64 lambda had been emitted first.
        // Coerce each argument to the lambda's DECLARED parameter
        // type when we know it.
        let mut call_args: Vec<BasicMetadataValueEnum<'ctx>> = vec![ep.into()];
        let mut arg_tys: Vec<BasicMetadataTypeEnum<'ctx>> = vec![ptr_ty.into()];
        for (i, a) in args.iter().enumerate() {
            let declared = sig
                .as_ref()
                .and_then(|(ps, _)| ps.get(i))
                .and_then(|t| t.clone());
            let saved_oi = self.current_option_inner.clone();
            let saved_rt = self.current_result_types.clone();
            match &declared {
                Some(Type::Option(inner)) => self.current_option_inner = Some((**inner).clone()),
                Some(Type::Result(ok, err)) => {
                    self.current_result_types = Some(((**ok).clone(), (**err).clone()))
                }
                _ => {}
            }
            let emitted = self.emit_expr(a, fn_val);
            self.current_option_inner = saved_oi;
            self.current_result_types = saved_rt;
            // An argument that fails to lower must sink the call, not shorten
            // its argument list (the direct-call path's rule).
            let Some(v) = emitted else {
                let msg = format!(
                    "codegen error [E0910]: argument {} of a call through a closure value could \
                     not be lowered by native codegen, so the call cannot be emitted. The \
                     interpreter supports it; run under `axon run`.",
                    i + 1
                );
                self.record_error(msg);
                return None;
            };
            let v = match declared {
                Some(t) => self.coerce_to_fixed_width(v, &t),
                None => v,
            };
            call_args.push(v.into());
            arg_tys.push(v.get_type().into());
        }
        // Build an indirect call via fn pointer.
        let fn_ptr = self
            .ir
            .builder
            .build_pointer_cast(fp.into_pointer_value(), ptr_ty, "fp_cast")
            .unwrap();
        let indirect_ty = i64_ty.fn_type(&arg_tys, false);
        let call = self
            .ir
            .builder
            .build_indirect_call(indirect_ty, fn_ptr, &call_args, "icall")
            .unwrap();
        let raw = call.try_as_basic_value().basic();
        // The closure ABI returns i64 for every lambda. An f64 body
        // is TRANSPORTED as its bit pattern (see the return site in
        // emit_lambda), so the caller must bitcast it back — reading
        // it as an i64 printed 4618441417868443648 for 6.0, silently,
        // at exit 0.
        match (raw, sig.and_then(|(_, r)| r)) {
            (Some(v), Some(Type::F64)) => Some(
                self.ir
                    .builder
                    .build_bit_cast(
                        v.into_int_value(),
                        self.ir.context.f64_type(),
                        "lam_ret_i2f",
                    )
                    .unwrap(),
            ),
            // A bool body rides the i64 ABI as 0/1. Read back as
            // i64 it reached `to_str` as an integer and printed
            // "1"/"0" where the interpreter prints "true"/"false"
            // — found by the very harness written for this fix,
            // not by the finding. Narrow it back to i1 so the
            // call-site to_str dispatch picks to_str_bool.
            (Some(v), Some(Type::Bool)) => Some(
                build_wrappers::w_int_truncate(
                    &self.ir.builder,
                    v.into_int_value(),
                    self.ir.context.bool_type(),
                    "lam_ret_i2b",
                )
                .into(),
            ),
            // A narrower int rides the ABI sign/zero-extended (emit_lambda's and
            // fn_value_thunk's return sites); narrow it back to the declared
            // width so `fn apply(f: fn(i32) -> i32, ..) -> i32 { f(x) }` returns
            // an i32, not the i64 transport value.
            (Some(BasicValueEnum::IntValue(iv)), Some(t))
                if matches!(
                    t,
                    Type::I8 | Type::I16 | Type::I32 | Type::U8 | Type::U16 | Type::U32
                ) =>
            {
                match self.llvm_type(&t) {
                    Some(BasicTypeEnum::IntType(nt)) => Some(
                        build_wrappers::w_int_truncate(&self.ir.builder, iv, nt, "lam_ret_narrow")
                            .into(),
                    ),
                    _ => Some(iv.into()),
                }
            }
            (raw, _) => raw,
        }
    }

    /// Auto-extracted from `emit_expr` (Phase 3 decomposition).
    /// The semantic type a lambda body yields, inferred with the lambda's own
    /// declared parameters temporarily in scope (T37 / F061). Without the params
    /// in scope a body like `x * 2.0` cannot be typed at all.
    fn lambda_body_sem_type(
        &mut self,
        params: &[ast::LambdaParam],
        body: &ast::Expr,
    ) -> Option<Type> {
        let saved: Vec<(String, Option<Type>)> = params
            .iter()
            .map(|p| (p.name.clone(), self.local_types.get(&p.name).cloned()))
            .collect();
        for p in params {
            if let Some(t) = p.ty.as_ref().map(|t| self.axon_type_to_semantic(t)) {
                self.local_types.insert(p.name.clone(), t);
            }
        }
        let out = self.infer_expr_sem_type(body);
        for (name, prev) in saved {
            match prev {
                Some(t) => {
                    self.local_types.insert(name, t);
                }
                None => {
                    self.local_types.remove(&name);
                }
            }
        }
        out
    }

    /// native-parity NP-4: a `break`/`continue` with no loop of its frame open
    /// panics with the interpreter's frame-edge text: "a closure" in a lambda
    /// body, else the source fn (`current_src_fn`: an impl method's unmangled
    /// name; a mono-instantiated generic keeps its mangled symbol).
    fn emit_loop_control_escape(&mut self, fn_val: FunctionValue<'ctx>) {
        let edge = if fn_val.get_name().to_bytes().starts_with(b"__lambda_") {
            "a closure".to_string()
        } else {
            format!("`{}`", self.current_src_fn)
        };
        self.emit_msg_panic(&format!("`break`/`continue` outside a loop in {edge}"));
    }

    pub(super) fn emit_lambda(
        &mut self,
        params: &[ast::LambdaParam],
        body: &ast::Expr,
        captures: &[(String, Option<crate::types::Type>)],
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let lambda_name = format!("__lambda_{}", self.lambda_counter);
        self.lambda_counter += 1;

        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let closure_ty = self
            .ir
            .context
            .struct_type(&[ptr_ty.into(), ptr_ty.into()], false);

        // ── Build the env struct type for captures ────────────────────
        // Each captured variable's env slot uses its ACTUAL LLVM type, read from
        // the caller's locals (still in scope here — `self.locals` is saved
        // below). This lets a pointer (e.g. a Dict handle), f64, or str capture
        // round-trip instead of being forced through an i64 slot (which crashed
        // IR-verification when the body used it as its real type). A capture the
        // caller doesn't have a local for falls back to i64 (the old default).
        let n_captures = captures.len();
        let capture_llvm_tys: Vec<BasicTypeEnum<'ctx>> = captures
            .iter()
            .map(|(name, _)| {
                self.locals
                    .get(name.as_str())
                    .map(|&(_, ty)| ty)
                    .unwrap_or_else(|| i64_ty.into())
            })
            .collect();
        let env_struct_ty = self.ir.context.struct_type(&capture_llvm_tys, false);

        // Each parameter's LLVM type: a caller-supplied hint
        // (`pending_lambda_param_tys`, set by a builtin lowering like dict_filter
        // whose `fn(str,V)` sig types an inline `|k,v|`) takes priority, then the
        // param's explicit annotation, then i64 for an un-annotated `|x|` — which
        // keeps every existing i64/bool closure byte-identical. The generic
        // closure-call site types the indirect call from the actual arg values,
        // so the declaration and the call agree.
        let hint = self.pending_lambda_param_tys.take();
        let param_llvm_tys: Vec<BasicTypeEnum<'ctx>> = params
            .iter()
            .enumerate()
            .map(|(i, p)| {
                hint.as_ref()
                    .and_then(|h| h.get(i).copied())
                    .or_else(|| p.ty.as_ref().and_then(|t| self.llvm_type_from_axon(t)))
                    .unwrap_or_else(|| i64_ty.into())
            })
            .collect();

        // Honest gate (E0910): the closure ABI is i64-RETURN — a closure value is
        // a bare `{fn_ptr, env_ptr}` fat pointer carrying no return-type tag, so a
        // polymorphic call site can only assume i64 back. A lambda whose body
        // yields a str (a {i64,ptr} struct), a slice, or a tuple therefore can't
        // round-trip its result; emitting it crashes IR-verification. Predict the
        // body type (the same inference used elsewhere) and, when it's clearly
        // non-i64, record a clean E0910 so the build aborts with an actionable
        // message instead of a raw LLVM error. (i64/bool/f64 bodies are fine —
        // f64 is bitcast-transported through the i64 slot; see the return site.)
        // AUDIT T37 (finding F061). The body's semantic type also decides how the
        // narrow-int return is widened (sext vs zext) at the return site below —
        // zero-extending a signed i32 silently produced 4294967291 for -5.
        let mut lambda_ret_is_unsigned = false;
        if let Some(bt) = self.infer_expr_sem_type(body) {
            lambda_ret_is_unsigned = matches!(
                bt,
                crate::types::Type::U8
                    | crate::types::Type::U16
                    | crate::types::Type::U32
                    | crate::types::Type::U64
            );
            let unsupported_ret = match &bt {
                crate::types::Type::Str => Some("str"),
                crate::types::Type::Slice(_) => Some("slice"),
                crate::types::Type::Tuple(_) => Some("tuple"),
                _ => None,
            };
            if let Some(kind) = unsupported_ret {
                let msg = format!(
                    "codegen error [E0910]: native codegen does not yet support a lambda whose \
                     body returns a {kind} — the closure ABI is i64-return (a closure value \
                     carries no return-type tag, so a str/slice/tuple result can't round-trip). \
                     This program runs under the interpreter (`axon run`)."
                );
                self.record_error(msg);
            }
        }

        // ── Declare the lambda function (env_ptr first, then params) ──
        let mut lambda_param_tys: Vec<BasicMetadataTypeEnum<'ctx>> = vec![ptr_ty.into()]; // env_ptr
        for t in &param_llvm_tys {
            lambda_param_tys.push((*t).into());
        }
        let fn_ty = i64_ty.fn_type(&lambda_param_tys, false);
        let lambda_fn = self.ir.module.add_function(&lambda_name, fn_ty, None);

        // ── Emit the lambda body ──────────────────────────────────────
        let entry_bb = self.ir.context.append_basic_block(lambda_fn, "entry");
        let saved_ip = self.ir.builder.get_insert_block();
        let saved_locals = std::mem::take(&mut self.locals);
        let saved_local_types = std::mem::take(&mut self.local_types);
        // The body still sees the enclosing poisons (a capture of one is not an
        // unknown name); the poisons it adds end with it.
        let saved_poisoned = self.poisoned.clone();
        // A capture keeps the semantic type it has in the enclosing scope, so a
        // captured dispatch table `t` still indexes and calls as a
        // `[fn(i64) -> i64]` inside the body (`|x| t[0](x)`, AX-25).
        for (cap_name, _) in captures {
            if let Some(t) = saved_local_types.get(cap_name) {
                self.local_types.insert(cap_name.clone(), t.clone());
            }
        }
        let saved_lambda_env = self.current_lambda_env.take();
        // native-parity NP-4: the body is its own frame. An enclosing loop's
        // blocks belong to another LLVM fn, so a `break` in the body must not
        // see them (it branched there and failed IR verification).
        let saved_loop_stack = std::mem::take(&mut self.loop_stack);

        self.ir.builder.position_at_end(entry_bb);

        // env_ptr is param 0; explicit params start at 1.
        let env_ptr_arg = lambda_fn.get_nth_param(0).unwrap().into_pointer_value();

        // Bind captured variables directly to their env struct field pointers.
        // Using the field pointer as the "alloca" means stores inside the lambda
        // persist across calls (required for mutable closures like make_counter).
        let mut capture_idx_map: HashMap<String, u32> = HashMap::new();
        if n_captures > 0 {
            for (idx, (cap_name, _)) in captures.iter().enumerate() {
                let field_ptr = self
                    .ir
                    .builder
                    .build_struct_gep(env_struct_ty, env_ptr_arg, idx as u32, cap_name)
                    .unwrap();
                self.locals
                    .insert(cap_name.clone(), (field_ptr, capture_llvm_tys[idx]));
                // The capture keeps its semantic type, so the body can index /
                // field-access / match it exactly like the enclosing scope can.
                if let Some(t) = saved_local_types.get(cap_name.as_str()) {
                    self.local_types.insert(cap_name.clone(), t.clone());
                }
                capture_idx_map.insert(cap_name.clone(), idx as u32);
            }
        }

        // Publish the env context so nested `Ident` lookups can fall back
        // to loading captures via GEP if the resolver missed them.
        self.current_lambda_env = Some((env_ptr_arg, env_struct_ty, capture_idx_map));

        // Bind explicit parameters (offset by 1 for env_ptr), each with its real
        // LLVM type so the body sees a correctly-typed local (a str param is a
        // {i64,ptr} struct local that str_len/str_contains/etc. read directly).
        for (i, p) in params.iter().enumerate() {
            if let Some(arg) = lambda_fn.get_nth_param((i + 1) as u32) {
                let pty = param_llvm_tys[i];
                let alloca = build_wrappers::w_alloca(&self.ir.builder, pty, &p.name);
                build_wrappers::w_store(&self.ir.builder, alloca, arg);
                self.locals.insert(p.name.clone(), (alloca, pty));
            }
        }
        // checker-soundness-2 CS2-7: a parameter declared as a refinement
        // (`|x: Pos| ..`) is checked at entry, as a named fn's is (exit 6).
        if !self.refine_preds.is_empty() {
            let refined: Vec<(&str, &ast::AxonType)> = params
                .iter()
                .filter_map(|p| p.ty.as_ref().map(|t| (p.name.as_str(), t)))
                .collect();
            self.emit_refine_preconditions("lambda", &refined, lambda_fn);
        }

        let body_val = self.emit_expr(body, lambda_fn);
        if self
            .ir
            .builder
            .get_insert_block()
            .and_then(|b| b.get_terminator())
            .is_none()
        {
            match body_val {
                Some(v) => {
                    // The lambda ABI declares an i64 return, but a bool-bodied
                    // lambda (`|x| x > 2`, the filter/any/all predicate shape)
                    // produces i1 — zero-extend it to i64 so the `ret` matches
                    // the function type (callers read it back as i64 and test
                    // != 0). Other narrow ints widen the same way.
                    let coerced = match v {
                        // A bool body (`|x| x > 2` — the filter/any/all predicate
                        // shape) is i1 and must ZERO-extend: true is 1, and
                        // sign-extending i1 1 would give -1.
                        BasicValueEnum::IntValue(iv) if iv.get_type().get_bit_width() == 1 => {
                            build_wrappers::w_int_z_extend(
                                &self.ir.builder,
                                iv,
                                i64_ty,
                                "lam_ret_zext",
                            )
                            .into()
                        }
                        // AUDIT T37 (finding F061). Every other narrow int used to
                        // zero-extend too, which is WRONG FOR SIGNED VALUES and
                        // produced a silent wrong answer:
                        //   let g = |x: i32| min_i32(x, 0-5); g(0-3)
                        //   interp -5   native 4294967291   (zext of 0xFFFFFFFB)
                        // exit 0, no diagnostic, from a compiler that documents
                        // "refuse, never miscompile" (I-2). Sign-extend instead;
                        // unsigned types are handled by their own narrow widths
                        // never reaching here as negative bit patterns.
                        BasicValueEnum::IntValue(iv) if iv.get_type().get_bit_width() < 64 => {
                            if lambda_ret_is_unsigned {
                                build_wrappers::w_int_z_extend(
                                    &self.ir.builder,
                                    iv,
                                    i64_ty,
                                    "lam_ret_zext",
                                )
                                .into()
                            } else {
                                build_wrappers::w_int_s_extend(
                                    &self.ir.builder,
                                    iv,
                                    i64_ty,
                                    "lam_ret_sext",
                                )
                                .into()
                            }
                        }
                        // An f64-bodied lambda (e.g. a numeric `key_fn` for
                        // arr_max_by/min_by) is transported through the uniform
                        // i64-return ABI by BITCASTING its bits to i64 (a pure
                        // reinterpret — no value change). The caller bitcasts the
                        // i64 back to f64 to recover the key. Keeps every lambda's
                        // ABI i64-return without an f64-specific function type.
                        BasicValueEnum::FloatValue(fv) => self
                            .ir
                            .builder
                            .build_bit_cast(fv, i64_ty, "lam_ret_f2i")
                            .unwrap(),
                        other => other,
                    };
                    build_wrappers::w_ret(&self.ir.builder, coerced);
                }
                None => {
                    // Only a body that was SUPPOSED to produce a value. A
                    // statement-bodied closure legitimately yields nothing —
                    // `dict_each(d, |k: str, v: i64| { println(...) })` is the
                    // common case — and refusing those broke 1 codegen parity
                    // test the moment this guard shipped without the condition.
                    // `lambda_body_sem_type` binds the params' DECLARED types
                    // before inferring, which is exactly why it can tell the two
                    // apart: `|p: P| -> i64 { p.y }` infers Some(I64) while the
                    // println closure infers nothing. Same non-Unit test the
                    // named-function site uses; omitting it was the bug.
                    let body_should_have_a_value = matches!(
                        self.lambda_body_sem_type(params, body),
                        Some(t) if !matches!(t, crate::types::Type::Unit)
                    );
                    // The SECOND fabrication site, and the one the named-function
                    // guard in codegen/mod.rs cannot reach. A lambda whose body
                    // fails to lower returned a silent zero exactly as `emit_fn`
                    // used to, so the invariant held for `fn` and leaked here:
                    //
                    //   fn f() -> i64 { let g = |p: P| -> i64 { p.y }  g(P{x:1,y:8}) }
                    //
                    // built clean and printed 0 where the interpreter printed 8.
                    // Found by checking that the closure case STILL fabricated
                    // after the named-function safety net landed — the gate
                    // reported success on a program it was supposed to refuse.
                    //
                    // Same rule, stated once more because it is the whole point:
                    // a successful native build may never invent a return value
                    // solely because codegen failed to produce one. The zero
                    // stays as the placeholder that keeps the IR well-formed,
                    // but only behind a recorded error that aborts the build.
                    if body_should_have_a_value {
                        self.record_error(format!(
                            "codegen error [E0910]: native codegen could not lower the body of `{lambda_name}` (a closure) to a value. Refusing to return a fabricated zero. Run it under the interpreter (`axon run`)."
                        ));
                    }
                    build_wrappers::w_ret(&self.ir.builder, i64_ty.const_zero().into());
                }
            }
        }

        // Restore caller's state.
        self.locals = saved_locals;
        self.local_types = saved_local_types;
        self.poisoned = saved_poisoned;
        self.current_lambda_env = saved_lambda_env;
        self.loop_stack = saved_loop_stack;
        if let Some(b) = saved_ip {
            self.ir.builder.position_at_end(b);
        }
        self.functions.insert(lambda_name.clone(), lambda_fn);

        // ── At the creation site: build the fat pointer struct ─────────
        let fn_ptr = self
            .ir
            .builder
            .build_pointer_cast(
                lambda_fn.as_global_value().as_pointer_value(),
                ptr_ty,
                "lfp",
            )
            .unwrap();

        let env_ptr: BasicValueEnum<'ctx> = if n_captures > 0 {
            // Malloc an env struct and populate it.
            let malloc_fn = self.ir.module.get_function("malloc").unwrap_or_else(|| {
                let ty = ptr_ty.fn_type(&[i64_ty.into()], false);
                self.ir.module.add_function("malloc", ty, None)
            });
            // Size the env buffer by the ACTUAL struct (its fields now have their
            // real types, so a str/ptr capture is wider than 8 bytes). `size_of`
            // returns an i64 including alignment padding — exactly what the
            // `build_struct_gep` field offsets below assume.
            let env_size = env_struct_ty
                .size_of()
                .unwrap_or_else(|| i64_ty.const_int((n_captures * 8) as u64, false));
            let raw = self
                .ir
                .builder
                .build_call(
                    malloc_fn,
                    &[self.msize(env_size, "msz").into()],
                    "env_alloc",
                )
                .unwrap()
                .try_as_basic_value()
                .basic()
                .unwrap()
                .into_pointer_value();

            // Cast to env_struct_ty pointer for GEP.
            for (idx, (cap_name, _)) in captures.iter().enumerate() {
                // Load current value of the captured variable from caller scope
                // (self.locals has been restored to the caller's locals at this point).
                let Some(&(alloca, ty)) = self.locals.get(cap_name.as_str()) else {
                    // Storing a placeholder would hand the closure a fabricated
                    // value; refuse instead (I-2).
                    let msg = format!(
                        "codegen error [E0701]: identifier '{cap_name}' captured by \
                         `{lambda_name}` not found in current scope"
                    );
                    self.record_error(msg);
                    continue;
                };
                let mut cap_val = build_wrappers::w_load(&self.ir.builder, ty, alloca, cap_name);
                // The interpreter snapshots the environment when the closure is
                // created, so an array captured here must not observe later
                // writes through the outer binding (or leak the closure's own
                // writes back out). Copy it when this fn writes into it.
                if self.cur_written_roots.contains(cap_name.as_str()) {
                    if let Some(sem) = self.local_types.get(cap_name.as_str()).cloned() {
                        if self.type_needs_deep_clone(&sem, 0) {
                            cap_val = self.emit_clone_value(cap_val, &sem, fn_val);
                        }
                    }
                }
                let field_ptr = self
                    .ir
                    .builder
                    .build_struct_gep(env_struct_ty, raw, idx as u32, &format!("env_f{idx}"))
                    .unwrap();
                build_wrappers::w_store(&self.ir.builder, field_ptr, cap_val);
            }
            // Cast back to i8* for the fat pointer.
            self.ir
                .builder
                .build_pointer_cast(raw, ptr_ty, "env_i8")
                .unwrap()
                .into()
        } else {
            ptr_ty.const_null().into()
        };

        // Build { fn_ptr, env_ptr } fat pointer struct.
        let mut fat = closure_ty.get_undef();
        fat = build_wrappers::w_insert_value(&self.ir.builder, fat, fn_ptr.into(), 0, "fat0")
            .into_struct_value();
        fat = build_wrappers::w_insert_value(&self.ir.builder, fat, env_ptr, 1, "fat1")
            .into_struct_value();
        Some(fat.into())
    }

    /// Auto-extracted from `emit_expr` (Phase 3 decomposition).
    pub(super) fn emit_comptime_expr(&mut self, inner: &ast::Expr) -> Option<BasicValueEnum<'ctx>> {
        let evaluator = crate::comptime::Evaluator {
            env: self.comptime_env.clone(),
            fns: &self.fndefs,
        };
        match evaluator.eval(inner) {
            Ok(crate::comptime::ComptimeVal::Int(n)) => {
                Some(self.ir.context.i64_type().const_int(n as u64, true).into())
            }
            Ok(crate::comptime::ComptimeVal::Bool(b)) => Some(
                self.ir
                    .context
                    .bool_type()
                    .const_int(b as u64, false)
                    .into(),
            ),
            Ok(crate::comptime::ComptimeVal::Float(f)) => {
                Some(self.ir.context.f64_type().const_float(f).into())
            }
            Ok(crate::comptime::ComptimeVal::Str(s)) => {
                // Emit as a { i64 len, i8* ptr } struct matching Axon's Str layout.
                let len = s.len() as u64;
                let global =
                    build_wrappers::w_global_string_ptr(&self.ir.builder, &s, "comptime_str");
                let i64_ty = self.ir.context.i64_type();
                let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
                let str_ty = self
                    .ir
                    .context
                    .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
                let mut sv = str_ty.get_undef();
                sv = build_wrappers::w_insert_value(
                    &self.ir.builder,
                    sv,
                    i64_ty.const_int(len, false).into(),
                    0,
                    "str_len",
                )
                .into_struct_value();
                sv = build_wrappers::w_insert_value(
                    &self.ir.builder,
                    sv,
                    global.into(),
                    1,
                    "str_ptr",
                )
                .into_struct_value();
                Some(sv.into())
            }
            Err(e) => {
                self.record_comptime_error(&e, "this `comptime` block");
                None
            }
        }
    }

    /// Auto-extracted from `emit_expr` (Phase 3 decomposition).
    pub(super) fn emit_spawn(
        &mut self,
        inner: &ast::Expr,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        // `spawn { ... }` parses as `Expr::Spawn(Expr::Block(...))`, not an explicit
        // `Expr::Lambda`. Wrap any non-lambda body in a zero-parameter closure capturing
        // all enclosing locals referenced inside `inner` so `__axon_spawn` receives a
        // real `{ fn_ptr, env_ptr }` thunk to run on an OS thread instead of evaluating
        // `inner` synchronously on the caller thread.
        let fat = match inner {
            ast::Expr::Lambda { .. } => self.emit_expr(inner, fn_val)?,
            _ => {
                let mut seen = std::collections::HashSet::new();
                let mut captures: Vec<(String, Option<crate::types::Type>)> = Vec::new();
                ast::walk_expr(inner, &mut |e| {
                    if let ast::Expr::Ident(name) = e {
                        if self.locals.contains_key(name.as_str()) && seen.insert(name.clone()) {
                            captures.push((
                                name.clone(),
                                self.local_types.get(name.as_str()).cloned(),
                            ));
                        }
                    }
                });
                self.emit_lambda(&[], inner, &captures, fn_val)?
            }
        };
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());

        // If we got a struct back, extract fn_ptr and env_ptr.
        let (fn_ptr_val, env_ptr_val) = match fat {
            BasicValueEnum::StructValue(sv) => {
                let fp = build_wrappers::w_extract_value(&self.ir.builder, sv, 0, "spawn_fp");
                let ep = build_wrappers::w_extract_value(&self.ir.builder, sv, 1, "spawn_ep");
                (fp, ep)
            }
            other => {
                // Bare function pointer — wrap with null env.
                let null_env = ptr_ty.const_null();
                (other, null_env.into())
            }
        };

        if let Some(spawn_fn) = self.functions.get("__axon_spawn").copied() {
            build_wrappers::w_call(
                &self.ir.builder,
                spawn_fn,
                &[fn_ptr_val.into(), env_ptr_val.into()],
                "spawn",
            );
        }
        // spawn returns unit
        None
    }

    /// Auto-extracted from `emit_expr` (Phase 3 decomposition).
    pub(super) fn emit_index(
        &mut self,
        index_node: &ast::Expr,
        receiver: &ast::Expr,
        index: &ast::Expr,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        // Element LLVM type: from a named local's tracked Slice type, OR — for a
        // non-Ident receiver like a chained index `b[1][0]` — from the inferred
        // sem-type of the receiver expression (e.g. arr_chunk → Slice(Slice)).
        let elem_llvm_ty = if let ast::Expr::Ident(n) = receiver {
            self.local_types.get(n.as_str()).and_then(|ty| {
                if let Type::Slice(inner) = ty {
                    self.llvm_type(inner)
                } else {
                    None
                }
            })
        } else {
            self.infer_expr_sem_type(receiver).and_then(|ty| {
                if let Type::Slice(inner) = ty {
                    self.llvm_type(&inner)
                } else {
                    None
                }
            })
        };

        let slice_val = self.emit_expr(receiver, fn_val)?;
        let idx_val = self.emit_expr(index, fn_val)?;
        let elem_ty = elem_llvm_ty?;
        let idx_int = match idx_val {
            BasicValueEnum::IntValue(i) => i,
            _ => return None,
        };

        // Slice struct { i64, ptr }: extract the data pointer (field 1).
        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
        let slice_alloca = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "slicetmp");
        build_wrappers::w_store(&self.ir.builder, slice_alloca, slice_val);
        // Bounds check (I-9 + memory safety): trap on idx<0 || idx>=len before
        // the load, matching the interpreter. Extract len (field 0) first.
        let len_field_ptr = self
            .ir
            .builder
            .build_struct_gep(slice_ty, slice_alloca, 0, "lenptr")
            .unwrap();
        let len_val = self
            .ir
            .builder
            .build_load(i64_ty, len_field_ptr, "lenval")
            .unwrap()
            .into_int_value();
        if !self.bounds_safe_indices.contains(&(index_node as *const ast::Expr)) {
            self.emit_bounds_guard(idx_int, len_val);
        }
        let data_field_ptr = self
            .ir
            .builder
            .build_struct_gep(slice_ty, slice_alloca, 1, "dataptr")
            .unwrap();
        let data_ptr = self
            .ir
            .builder
            .build_load(ptr_ty, data_field_ptr, "dataval")
            .unwrap()
            .into_pointer_value();
        let elem_ptr = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(elem_ty, data_ptr, &[idx_int], "elemptr")
                .unwrap()
        };
        let elem = build_wrappers::w_load(&self.ir.builder, elem_ty, elem_ptr, "elemval");
        Some(elem)
    }

    // -- Array value semantics ------------------------------------------------
    //
    // The interpreter gives arrays COPY semantics: every read of an array
    // value clones it, so `let b = a; b[0] = 9` leaves `a` untouched and a
    // callee's writes to its array param never reach the caller. Native arrays
    // are `{len, data*}` headers, so a plain copy of the header SHARES the
    // buffer. Before in-place writes were lowered that was invisible; with
    // them it is a wrong answer. We therefore snapshot the buffer wherever a
    // place expression flows into a new owner AND a write could observe the
    // sharing (the function writes the destination or the source), plus
    // unconditionally into aggregates; params are snapshotted at fn entry.

    /// Root identifier of a place expression chain (`a`, `a.f`, `a[i].f[j]`).
    fn place_root(e: &ast::Expr) -> Option<&str> {
        match e {
            ast::Expr::Ident(n) => Some(n.as_str()),
            ast::Expr::FieldAccess { receiver, .. } => Self::place_root(receiver),
            ast::Expr::Index { receiver, .. } => Self::place_root(receiver),
            _ => None,
        }
    }

    /// Root names of every place assignment inside `body` (lambdas included),
    /// plus every local lent out as `&mut a` (AX-08): the callee writes it
    /// in place, so a copy of `a` taken in this function must not share its
    /// buffer either.
    pub(super) fn written_place_roots(body: &ast::Expr) -> std::collections::HashSet<String> {
        let mut roots = std::collections::HashSet::new();
        ast::walk_expr(body, &mut |e| {
            let place = match e {
                ast::Expr::AssignTo { place, .. } => place.as_ref(),
                ast::Expr::UnaryOp {
                    op: ast::UnaryOp::RefMut,
                    operand,
                } => operand.as_ref(),
                _ => return,
            };
            if let Some(r) = Self::place_root(place) {
                roots.insert(r.to_string());
            }
        });
        roots
    }

    /// AX-08: does `e` evaluate to (a part of) a `&mut` param's value, i.e.
    /// a header sharing the CALLER's buffer? Follows block/if/match tails.
    pub(super) fn yields_mut_param(&self, e: &ast::Expr) -> bool {
        if self.cur_mut_params.is_empty() {
            return false;
        }
        match e {
            ast::Expr::Block(stmts) => stmts.last().is_some_and(|s| self.yields_mut_param(&s.expr)),
            ast::Expr::If { then, else_, .. } => {
                self.yields_mut_param(then)
                    || else_.as_ref().is_some_and(|x| self.yields_mut_param(x))
            }
            ast::Expr::Match { arms, .. } => arms.iter().any(|a| self.yields_mut_param(&a.body)),
            ast::Expr::UnaryOp {
                op: ast::UnaryOp::Ref,
                operand,
            } => self.yields_mut_param(operand),
            other => Self::place_root(other).is_some_and(|r| self.cur_mut_params.contains(r)),
        }
    }

    /// Does a value of this type own (transitively) an array buffer?
    pub(super) fn type_has_slice(&self, ty: &Type, depth: u8) -> bool {
        if depth > 8 {
            return false;
        }
        match ty {
            Type::Slice(_) => true,
            Type::Struct(n) => self
                .struct_field_sem_types
                .get(n.as_str())
                .is_some_and(|fs| fs.iter().any(|f| self.type_has_slice(f, depth + 1))),
            Type::Tuple(xs) => xs.iter().any(|x| self.type_has_slice(x, depth + 1)),
            Type::Option(i) => self.type_has_slice(i, depth + 1),
            Type::Result(a, b) => {
                self.type_has_slice(a, depth + 1) || self.type_has_slice(b, depth + 1)
            }
            _ => false,
        }
    }

    /// Does cloning a value of this type need more than one memcpy? Only
    /// `Slice` and `Struct` are walked: those are the only containers a place
    /// write can traverse, so they are the only ones whose buffers can be
    /// observed through a second path.
    fn type_needs_deep_clone(&self, ty: &Type, depth: u8) -> bool {
        if depth > 8 {
            return false;
        }
        match ty {
            Type::Slice(_) => true,
            Type::Struct(n) => self
                .struct_field_sem_types
                .get(n.as_str())
                .is_some_and(|fs| fs.iter().any(|f| self.type_needs_deep_clone(f, depth + 1))),
            _ => false,
        }
    }

    /// Deep-copy `val` of semantic type `ty`: a fresh buffer per array
    /// (recursively through arrays-of-arrays and structs that own arrays).
    /// Types holding no array buffer are returned unchanged.
    pub(super) fn emit_clone_value(
        &mut self,
        val: BasicValueEnum<'ctx>,
        ty: &Type,
        fn_val: FunctionValue<'ctx>,
    ) -> BasicValueEnum<'ctx> {
        match ty {
            Type::Slice(inner) => {
                let (BasicValueEnum::StructValue(sv), Some(elem_ty)) = (val, self.llvm_type(inner))
                else {
                    return val;
                };
                let Some(elem_size) = elem_ty.size_of() else {
                    return val;
                };
                let b = &self.ir.builder;
                let len = b
                    .build_extract_value(sv, 0, "cl_len")
                    .unwrap()
                    .into_int_value();
                let src = b
                    .build_extract_value(sv, 1, "cl_src")
                    .unwrap()
                    .into_pointer_value();
                let bytes = b.build_int_mul(len, elem_size, "cl_bytes").unwrap();
                let dst = self.emit_malloc(bytes, "cl_dst");
                let _ = self.ir.builder.build_memcpy(dst, 1, src, 1, bytes);
                self.emit_clone_elems_in_place(dst, len, inner, elem_ty, fn_val);
                let b = &self.ir.builder;
                let mut out = sv.get_type().get_undef();
                out = b
                    .build_insert_value(out, len, 0, "cl_o0")
                    .unwrap()
                    .into_struct_value();
                out = b
                    .build_insert_value(out, dst, 1, "cl_o1")
                    .unwrap()
                    .into_struct_value();
                out.into()
            }
            Type::Struct(n) => {
                let (BasicValueEnum::StructValue(mut sv), Some(fields)) =
                    (val, self.struct_field_sem_types.get(n.as_str()).cloned())
                else {
                    return val;
                };
                for (idx, fty) in fields.iter().enumerate() {
                    if !self.type_needs_deep_clone(fty, 0) {
                        continue;
                    }
                    let f = self
                        .ir
                        .builder
                        .build_extract_value(sv, idx as u32, "cl_f")
                        .unwrap();
                    let c = self.emit_clone_value(f, fty, fn_val);
                    sv = self
                        .ir
                        .builder
                        .build_insert_value(sv, c, idx as u32, "cl_fs")
                        .unwrap()
                        .into_struct_value();
                }
                sv.into()
            }
            _ => val,
        }
    }

    /// Replace each of the `len` elements at `dst` (stride `elem_ty`) with a
    /// deep clone of itself, so a buffer filled by memcpy owns every level
    /// below it. A no-op for element types holding no array buffer.
    pub(super) fn emit_clone_elems_in_place(
        &mut self,
        dst: inkwell::values::PointerValue<'ctx>,
        len: inkwell::values::IntValue<'ctx>,
        inner: &Type,
        elem_ty: BasicTypeEnum<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) {
        if !self.type_needs_deep_clone(inner, 0) {
            return;
        }
        // for i in 0..len { dst[i] = clone(dst[i]) }
        let i64_ty = self.ir.context.i64_type();
        let pre = self.ir.builder.get_insert_block().unwrap();
        let f = pre.get_parent().unwrap_or(fn_val);
        let hdr = self.ir.context.append_basic_block(f, "cl_hdr");
        let body = self.ir.context.append_basic_block(f, "cl_body");
        let exit = self.ir.context.append_basic_block(f, "cl_exit");
        self.ir.builder.build_unconditional_branch(hdr).unwrap();
        self.ir.builder.position_at_end(hdr);
        let i = self.ir.builder.build_phi(i64_ty, "cl_i").unwrap();
        i.add_incoming(&[(&i64_ty.const_zero(), pre)]);
        let iv = i.as_basic_value().into_int_value();
        let more = self
            .ir
            .builder
            .build_int_compare(IntPredicate::ULT, iv, len, "cl_more")
            .unwrap();
        self.ir
            .builder
            .build_conditional_branch(more, body, exit)
            .unwrap();
        self.ir.builder.position_at_end(body);
        let sp = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(elem_ty, dst, &[iv], "cl_sp")
                .unwrap()
        };
        let elem = build_wrappers::w_load(&self.ir.builder, elem_ty, sp, "cl_elem");
        let cloned = self.emit_clone_value(elem, inner, fn_val);
        build_wrappers::w_store(&self.ir.builder, sp, cloned);
        let next = self
            .ir
            .builder
            .build_int_add(iv, i64_ty.const_int(1, false), "cl_next")
            .unwrap();
        let end = self.ir.builder.get_insert_block().unwrap();
        self.ir.builder.build_unconditional_branch(hdr).unwrap();
        i.add_incoming(&[(&next, end)]);
        self.ir.builder.position_at_end(exit);
    }

    /// `emit_expr`, then snapshot the result when it is an array PLACE
    /// expression (`a`, `s.xs`, `g[i]`, or `&` of one) flowing into a new
    /// owner and the sharing could be observed. Fresh values (literals, call
    /// results, builtins) already own their buffer and are never copied.
    pub(super) fn emit_expr_owned(
        &mut self,
        expr: &ast::Expr,
        fn_val: FunctionValue<'ctx>,
        sink: CopySink<'_>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let val = self.emit_expr(expr, fn_val)?;
        let mut place = expr;
        while let ast::Expr::UnaryOp {
            op: ast::UnaryOp::Ref,
            operand,
        } = place
        {
            place = operand;
        }
        let Some(root) = Self::place_root(place) else {
            return Some(val);
        };
        let Some(owned_ty) = self.sem_type_of_expr(place) else {
            return Some(val);
        };
        if !self.type_needs_deep_clone(&owned_ty, 0) {
            return Some(val);
        }
        let observable = match sink {
            CopySink::Always => true,
            CopySink::Local(dest) => {
                // AX-08: a `&mut` param's buffer belongs to the caller, who can
                // write it after this fn returns - always observable.
                self.cur_written_roots.contains(dest)
                    || self.cur_written_roots.contains(root)
                    || self.cur_mut_params.contains(root)
            }
        };
        if !observable {
            return Some(val);
        }
        Some(self.emit_clone_value(val, &owned_ty, fn_val))
    }

    /// Lower `place = value` where `place` is a chain of field accesses and
    /// indexings rooted at a local (`xs[i] = v`, `p.x = v`, `a[i].f[j] = v`).
    ///
    /// Mirrors the interpreter (`Expr::AssignTo` in `interp/eval.rs`): the VALUE
    /// is evaluated first, then the place is walked; every index is
    /// bounds-checked with the same `__axon_bounds_panic` as the read path; no
    /// refinement re-check happens on the write.
    ///
    /// `Err(Some(reason))` = shape not lowerable, caller reports E0910 (I-2:
    /// refuse, never drop the write). `Err(None)` = a sub-expression already
    /// reported its own error.
    fn lower_assign_to(
        &mut self,
        place: &ast::Expr,
        value: &ast::Expr,
        fn_val: FunctionValue<'ctx>,
    ) -> Result<(), Option<&'static str>> {
        // A `Result`/`Option` slot has a canonical union layout; the value must
        // be built against it (same reason as `Expr::Assign`).
        let saved_rt = self.current_result_types.clone();
        let saved_oi = self.current_option_inner.clone();
        match self.sem_type_of_expr(place) {
            Some(Type::Result(ok_ty, err_ty)) => {
                self.current_result_types = Some((*ok_ty, *err_ty))
            }
            Some(Type::Option(inner)) => self.current_option_inner = Some(*inner),
            _ => {}
        }
        let errors_before = self.errors_reported;
        let emitted = self.emit_expr_owned(value, fn_val, CopySink::Always);
        self.current_result_types = saved_rt;
        self.current_option_inner = saved_oi;
        let Some(val) = emitted else {
            return if self.errors_reported == errors_before {
                Err(Some("a value that produced no result"))
            } else {
                Err(None)
            };
        };

        let (ptr, slot_ty, slot_sem) = self.emit_place_ptr(place, fn_val)?;
        let val = match &slot_sem {
            Some(t) => self.coerce_to_fixed_width(val, t),
            None => val,
        };
        if val.get_type() != slot_ty {
            return Err(Some(
                "a place whose layout differs from the assigned value (narrow-int, \
                 Result/Option or nested-container slot)",
            ));
        }
        build_wrappers::w_store(&self.ir.builder, ptr, val);
        Ok(())
    }

    /// Address of an assignable place: `(pointer, pointee LLVM type, semantic type)`.
    fn emit_place_ptr(
        &mut self,
        place: &ast::Expr,
        fn_val: FunctionValue<'ctx>,
    ) -> Result<
        (
            inkwell::values::PointerValue<'ctx>,
            BasicTypeEnum<'ctx>,
            Option<Type>,
        ),
        Option<&'static str>,
    > {
        match place {
            ast::Expr::Ident(name) => {
                let (ptr, ty) = self
                    .locals
                    .get(name)
                    .copied()
                    .ok_or(Some("a place whose base is not a local variable"))?;
                Ok((ptr, ty, self.local_types.get(name).cloned()))
            }
            ast::Expr::FieldAccess { receiver, field } => {
                let (rptr, rty, rsem) = self.emit_place_ptr(receiver, fn_val)?;
                const NOT_STRUCT: &str =
                    "a field of a value that is not a record struct (tuple, enum and \
                     Uncertain/Temporal fields are interpreter-only)";
                let Some(Type::Struct(sname)) = rsem else {
                    return Err(Some(NOT_STRUCT));
                };
                let names = self.struct_fields.get(sname.as_str()).cloned();
                let idx = names
                    .and_then(|ns| ns.iter().position(|n| n == field))
                    .ok_or(Some(NOT_STRUCT))?;
                let struct_ty = self
                    .ir
                    .module
                    .get_struct_type(&sname)
                    .ok_or(Some(NOT_STRUCT))?;
                if rty != BasicTypeEnum::StructType(struct_ty) {
                    return Err(Some(NOT_STRUCT));
                }
                let fty = struct_ty
                    .get_field_type_at_index(idx as u32)
                    .ok_or(Some(NOT_STRUCT))?;
                let fptr = self
                    .ir
                    .builder
                    .build_struct_gep(struct_ty, rptr, idx as u32, field)
                    .unwrap();
                let fsem = self
                    .struct_field_sem_types
                    .get(sname.as_str())
                    .and_then(|v| v.get(idx))
                    .cloned();
                Ok((fptr, fty, fsem))
            }
            ast::Expr::Index { receiver, index } => {
                let (rptr, rty, rsem) = self.emit_place_ptr(receiver, fn_val)?;
                const NOT_ARRAY: &str = "an indexed element of a non-array value";
                let Some(Type::Slice(inner)) = rsem else {
                    return Err(Some(NOT_ARRAY));
                };
                let elem_ty = self.llvm_type(&inner).ok_or(Some(NOT_ARRAY))?;
                let i64_ty = self.ir.context.i64_type();
                let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
                let slice_ty = self
                    .ir
                    .context
                    .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
                if rty != BasicTypeEnum::StructType(slice_ty) {
                    return Err(Some(NOT_ARRAY));
                }
                let idx_int = match self.emit_expr(index, fn_val) {
                    Some(BasicValueEnum::IntValue(i)) if i.get_type().get_bit_width() == 64 => i,
                    Some(_) => return Err(Some("an index that is not a 64-bit integer")),
                    None => return Err(None),
                };
                let len_ptr = self
                    .ir
                    .builder
                    .build_struct_gep(slice_ty, rptr, 0, "wlenptr")
                    .unwrap();
                let len = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), len_ptr, "wlen")
                    .into_int_value();
                // Same trap as the read path (interp: "index {i} out of bounds").
                if !self.bounds_safe_indices.contains(&(place as *const ast::Expr)) {
                    self.emit_bounds_guard(idx_int, len);
                }
                let data_field_ptr = self
                    .ir
                    .builder
                    .build_struct_gep(slice_ty, rptr, 1, "wdataptr")
                    .unwrap();
                let data_ptr = build_wrappers::w_load(
                    &self.ir.builder,
                    ptr_ty.into(),
                    data_field_ptr,
                    "wdata",
                )
                .into_pointer_value();
                let elem_ptr = unsafe {
                    self.ir
                        .builder
                        .build_in_bounds_gep(elem_ty, data_ptr, &[idx_int], "welemptr")
                        .unwrap()
                };
                Ok((elem_ptr, elem_ty, Some(*inner)))
            }
            _ => Err(Some("a place expression")),
        }
    }

    /// Emit a counted loop over an i64 slice `{i64 len, i8* data}` performing a
    /// reduction. Pure IR (no runtime extern), so it works on native AND wasm.
    /// Returns the reduced scalar (i64 for Sum, i1 for Contains).
    fn emit_arr_i64_loop(
        &mut self,
        slice_val: BasicValueEnum<'ctx>,
        op: ArrReduce<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let i1_ty = self.ir.context.bool_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);

        // Unpack len (field 0) and data ptr (field 1).
        let slice_alloca = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "arr_s");
        build_wrappers::w_store(&self.ir.builder, slice_alloca, slice_val);
        let len = build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, slice_alloca, 0, "arr_lenp")
                .unwrap(),
            "arr_len",
        )
        .into_int_value();
        let data_ptr = build_wrappers::w_load(
            &self.ir.builder,
            ptr_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, slice_alloca, 1, "arr_datp")
                .unwrap(),
            "arr_dat",
        )
        .into_pointer_value();
        let i64_data = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            data_ptr,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "arr_i64p",
        );

        // Max/min and argmax/argmin panic on an empty array (interp parity,
        // exit 101). Emit the check before the loop: if len == 0, call exit(101).
        if matches!(op, ArrReduce::Extreme { .. } | ArrReduce::ArgExtreme { .. }) {
            let empty_bb = self.ir.context.append_basic_block(fn_val, "arr.empty");
            let nonempty_bb = self.ir.context.append_basic_block(fn_val, "arr.nonempty");
            let is_empty = build_wrappers::w_int_compare(
                &self.ir.builder,
                inkwell::IntPredicate::EQ,
                len,
                i64_ty.const_zero(),
                "arr_isempty",
            );
            build_wrappers::w_cond_br(&self.ir.builder, is_empty, empty_bb, nonempty_bb);
            self.ir.builder.position_at_end(empty_bb);
            // Panic with the SAME message the interpreter prints (e.g.
            // "arr_max_i64: array is empty") via __axon_msg_panic (exit 101).
            // Previously this called the bare C exit(101) with NO message, so
            // native diverged from the interpreter's stderr text.
            let msg = match &op {
                ArrReduce::Extreme { is_max: true } | ArrReduce::ArgExtreme { is_max: true } => {
                    if matches!(op, ArrReduce::ArgExtreme { .. }) {
                        "arr_argmax_i64: array is empty"
                    } else {
                        "arr_max_i64: array is empty"
                    }
                }
                _ => {
                    if matches!(op, ArrReduce::ArgExtreme { .. }) {
                        "arr_argmin_i64: array is empty"
                    } else {
                        "arr_min_i64: array is empty"
                    }
                }
            };
            if let Some(panic_fn) = self.ir.module.get_function("__axon_msg_panic") {
                let g = build_wrappers::w_global_string_ptr(&self.ir.builder, msg, "arr_empty_msg");
                let len = i64_ty.const_int(msg.len() as u64, false);
                build_wrappers::w_call(&self.ir.builder, panic_fn, &[g.into(), len.into()], "");
            } else if let Some(exit_fn) = self.ir.module.get_function("exit") {
                let code = self.ir.context.i32_type().const_int(101, false);
                build_wrappers::w_call(&self.ir.builder, exit_fn, &[code.into()], "");
            }
            self.ir.builder.build_unreachable().unwrap();
            self.ir.builder.position_at_end(nonempty_bb);
        }

        // Accumulator + index slots. Mean accumulates in i128 (exact; a mean
        // cannot overflow), every other reduction in i64.
        let i128_ty = self.ir.context.i128_type();
        let acc_ty = if matches!(op, ArrReduce::Mean) {
            i128_ty
        } else {
            i64_ty
        };
        let acc_slot = build_wrappers::w_alloca(&self.ir.builder, acc_ty.into(), "arr_acc");
        // Sentinel init: 0 for Sum/Contains; i64::MIN for max / i64::MAX for min
        // so the first element always wins the running compare.
        let init: u64 = match &op {
            ArrReduce::Sum | ArrReduce::Mean | ArrReduce::Contains(_) | ArrReduce::IndexOf(_) => 0,
            ArrReduce::Extreme { is_max: true } | ArrReduce::ArgExtreme { is_max: true } => {
                i64::MIN as u64
            }
            ArrReduce::Extreme { is_max: false } | ArrReduce::ArgExtreme { is_max: false } => {
                i64::MAX as u64
            }
        };
        build_wrappers::w_store(
            &self.ir.builder,
            acc_slot,
            acc_ty.const_int(init, false).into(),
        );
        let idx_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "arr_i");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i64_ty.const_zero().into());
        // For argmax/argmin: track the best element's INDEX (acc holds its value).
        // For IndexOf: holds the first-match index, init -1 (not found).
        let best_idx_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "arr_bidx");
        let best_idx_init = match &op {
            ArrReduce::IndexOf(_) => i64_ty.const_int(-1i64 as u64, true),
            _ => i64_ty.const_zero(),
        };
        build_wrappers::w_store(&self.ir.builder, best_idx_slot, best_idx_init.into());

        let cond_bb = self.ir.context.append_basic_block(fn_val, "arr.cond");
        let body_bb = self.ir.context.append_basic_block(fn_val, "arr.body");
        let exit_bb = self.ir.context.append_basic_block(fn_val, "arr.exit");
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        // cond: i < len  (and, for Contains, not-yet-found short-circuits below)
        self.ir.builder.position_at_end(cond_bb);
        let i_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), idx_slot, "arr_icur")
            .into_int_value();
        let in_range = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i_cur,
            len,
            "arr_inr",
        );
        build_wrappers::w_cond_br(&self.ir.builder, in_range, body_bb, exit_bb);

        // body: load elem, update accumulator, i++.
        self.ir.builder.position_at_end(body_bb);
        let elem_ptr = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(i64_ty, i64_data, &[i_cur], "arr_ep")
                .unwrap()
        };
        let elem = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), elem_ptr, "arr_e")
            .into_int_value();
        match &op {
            ArrReduce::Sum => {
                let acc =
                    build_wrappers::w_load(&self.ir.builder, i64_ty.into(), acc_slot, "arr_a")
                        .into_int_value();
                // CHECKED add: overflow panics like `+` (the same
                // `__axon_arith_panic` path and message), as the interpreter's
                // checked_add does (checker-soundness-2 CS2-2). It used to
                // saturate: a wrong total reported as success.
                let nacc = self
                    .emit_checked_overflow_op("llvm.sadd.with.overflow", "+", acc, elem)
                    .unwrap_or_else(|| {
                        build_wrappers::w_int_add(&self.ir.builder, acc, elem, "arr_na").into()
                    });
                build_wrappers::w_store(&self.ir.builder, acc_slot, nacc);
            }
            ArrReduce::Mean => {
                let acc =
                    build_wrappers::w_load(&self.ir.builder, i128_ty.into(), acc_slot, "arr_a")
                        .into_int_value();
                let wide =
                    build_wrappers::w_int_s_extend(&self.ir.builder, elem, i128_ty, "arr_e128");
                let nacc = build_wrappers::w_int_add(&self.ir.builder, acc, wide, "arr_na");
                build_wrappers::w_store(&self.ir.builder, acc_slot, nacc.into());
            }
            ArrReduce::Contains(needle) => {
                let eq = build_wrappers::w_int_compare(
                    &self.ir.builder,
                    inkwell::IntPredicate::EQ,
                    elem,
                    *needle,
                    "arr_eq",
                );
                // acc = acc | (elem == needle)  (kept as i64 0/1 for a uniform slot)
                let eq64 = build_wrappers::w_int_z_extend(&self.ir.builder, eq, i64_ty, "arr_eq64");
                let acc =
                    build_wrappers::w_load(&self.ir.builder, i64_ty.into(), acc_slot, "arr_a")
                        .into_int_value();
                let nacc = build_wrappers::w_or(&self.ir.builder, acc, eq64, "arr_or");
                build_wrappers::w_store(&self.ir.builder, acc_slot, nacc.into());
            }
            ArrReduce::Extreme { is_max } => {
                let acc =
                    build_wrappers::w_load(&self.ir.builder, i64_ty.into(), acc_slot, "arr_a")
                        .into_int_value();
                // pick = (is_max ? elem > acc : elem < acc) ? elem : acc
                let pred = if *is_max {
                    inkwell::IntPredicate::SGT
                } else {
                    inkwell::IntPredicate::SLT
                };
                let better =
                    build_wrappers::w_int_compare(&self.ir.builder, pred, elem, acc, "arr_better");
                let nacc = self
                    .ir
                    .builder
                    .build_select(better, elem, acc, "arr_pick")
                    .unwrap()
                    .into_int_value();
                build_wrappers::w_store(&self.ir.builder, acc_slot, nacc.into());
            }
            ArrReduce::ArgExtreme { is_max } => {
                let acc =
                    build_wrappers::w_load(&self.ir.builder, i64_ty.into(), acc_slot, "arr_a")
                        .into_int_value();
                // STRICT compare (interp updates only on strictly-better), so the
                // FIRST max/min index wins ties — matching the interpreter.
                let pred = if *is_max {
                    inkwell::IntPredicate::SGT
                } else {
                    inkwell::IntPredicate::SLT
                };
                let better = build_wrappers::w_int_compare(
                    &self.ir.builder,
                    pred,
                    elem,
                    acc,
                    "arr_argbetter",
                );
                let nacc = self
                    .ir
                    .builder
                    .build_select(better, elem, acc, "arr_argval")
                    .unwrap()
                    .into_int_value();
                build_wrappers::w_store(&self.ir.builder, acc_slot, nacc.into());
                let cur_best = build_wrappers::w_load(
                    &self.ir.builder,
                    i64_ty.into(),
                    best_idx_slot,
                    "arr_cb",
                )
                .into_int_value();
                let nbest = self
                    .ir
                    .builder
                    .build_select(better, i_cur, cur_best, "arr_argidx")
                    .unwrap()
                    .into_int_value();
                build_wrappers::w_store(&self.ir.builder, best_idx_slot, nbest.into());
            }
            ArrReduce::IndexOf(needle) => {
                // Record i_cur the FIRST time elem == needle; leave it otherwise.
                // best_idx starts at -1, so `best == -1` means "not yet found":
                // update = (elem == needle) && (best == -1).
                let eq = build_wrappers::w_int_compare(
                    &self.ir.builder,
                    inkwell::IntPredicate::EQ,
                    elem,
                    *needle,
                    "arr_ioeq",
                );
                let cur_best = build_wrappers::w_load(
                    &self.ir.builder,
                    i64_ty.into(),
                    best_idx_slot,
                    "arr_iocb",
                )
                .into_int_value();
                let not_found = build_wrappers::w_int_compare(
                    &self.ir.builder,
                    inkwell::IntPredicate::EQ,
                    cur_best,
                    i64_ty.const_int(-1i64 as u64, true),
                    "arr_ionf",
                );
                let do_set = self
                    .ir
                    .builder
                    .build_and(eq, not_found, "arr_ioset")
                    .unwrap();
                let nbest = self
                    .ir
                    .builder
                    .build_select(do_set, i_cur, cur_best, "arr_ioidx")
                    .unwrap()
                    .into_int_value();
                build_wrappers::w_store(&self.ir.builder, best_idx_slot, nbest.into());
            }
        }
        let i_next = build_wrappers::w_int_add(
            &self.ir.builder,
            i_cur,
            i64_ty.const_int(1, false),
            "arr_inext",
        );
        build_wrappers::w_store(&self.ir.builder, idx_slot, i_next.into());
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        // exit: produce the result.
        self.ir.builder.position_at_end(exit_bb);
        let acc = build_wrappers::w_load(&self.ir.builder, acc_ty.into(), acc_slot, "arr_res")
            .into_int_value();
        match op {
            ArrReduce::Sum | ArrReduce::Extreme { .. } => Some(acc.into()),
            ArrReduce::ArgExtreme { .. } | ArrReduce::IndexOf(_) => {
                // Return the tracked best index (ArgExtreme: best max/min;
                // IndexOf: first-match index, or the -1 sentinel if none).
                let bidx = build_wrappers::w_load(
                    &self.ir.builder,
                    i64_ty.into(),
                    best_idx_slot,
                    "arr_bres",
                )
                .into_int_value();
                Some(bidx.into())
            }
            ArrReduce::Contains(_) => {
                // acc is 0/1 → truncate to i1 (bool).
                let b = self
                    .ir
                    .builder
                    .build_int_truncate(acc, i1_ty, "arr_found")
                    .unwrap();
                Some(b.into())
            }
            ArrReduce::Mean => {
                // mean = len == 0 ? 0.0 : (f64)sum / (f64)len, the sum an
                // exact i128 rounded once to f64 as the interpreter's `i128 as
                // f64` is. Guard div-by-zero (interp returns 0.0 for an empty
                // array, never panics).
                let f64_ty = self.ir.context.f64_type();
                let is_empty = build_wrappers::w_int_compare(
                    &self.ir.builder,
                    inkwell::IntPredicate::EQ,
                    len,
                    i64_ty.const_zero(),
                    "arr_meane",
                );
                let sum_f = build_wrappers::w_signed_int_to_float(
                    &self.ir.builder,
                    acc,
                    f64_ty,
                    "arr_sumf",
                );
                let len_f = build_wrappers::w_signed_int_to_float(
                    &self.ir.builder,
                    len,
                    f64_ty,
                    "arr_lenf",
                );
                let div = self
                    .ir
                    .builder
                    .build_float_div(sum_f, len_f, "arr_mean")
                    .unwrap();
                let zero_f = f64_ty.const_float(0.0);
                let mean = self
                    .ir
                    .builder
                    .build_select(is_empty, zero_f, div, "arr_meansel")
                    .unwrap();
                Some(mean)
            }
        }
    }

    /// Reverse an i64 slice into a freshly malloc'd buffer, returning a new
    /// `{i64 len, i8* data}` slice. Pure IR + malloc (target-size-aware via
    /// `emit_malloc`), so it works native AND wasm. dst[i] = src[len-1-i].
    fn emit_arr_i64_reverse(
        &mut self,
        slice_val: BasicValueEnum<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);

        // Unpack src len + data ptr.
        let src_alloca = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "rev_s");
        build_wrappers::w_store(&self.ir.builder, src_alloca, slice_val);
        let len = build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 0, "rev_lenp")
                .unwrap(),
            "rev_len",
        )
        .into_int_value();
        let src_raw = build_wrappers::w_load(
            &self.ir.builder,
            ptr_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 1, "rev_datp")
                .unwrap(),
            "rev_dat",
        )
        .into_pointer_value();
        let src_i64 = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            src_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "rev_srci",
        );

        // Malloc len*8 bytes for the destination (target-size-aware).
        let eight = i64_ty.const_int(8, false);
        let total = build_wrappers::w_int_mul(&self.ir.builder, len, eight, "rev_bytes");
        let dst_raw = self.emit_malloc(total, "rev_dst");
        let dst_i64 = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            dst_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "rev_dsti",
        );

        // for i in 0..len: dst[i] = src[len-1-i]
        let idx_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "rev_i");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i64_ty.const_zero().into());
        let cond_bb = self.ir.context.append_basic_block(fn_val, "rev.cond");
        let body_bb = self.ir.context.append_basic_block(fn_val, "rev.body");
        let exit_bb = self.ir.context.append_basic_block(fn_val, "rev.exit");
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(cond_bb);
        let i_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), idx_slot, "rev_ic")
            .into_int_value();
        let in_range = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i_cur,
            len,
            "rev_inr",
        );
        build_wrappers::w_cond_br(&self.ir.builder, in_range, body_bb, exit_bb);

        self.ir.builder.position_at_end(body_bb);
        // src index = len - 1 - i
        let len_m1 =
            build_wrappers::w_int_sub(&self.ir.builder, len, i64_ty.const_int(1, false), "rev_lm1");
        let src_idx = build_wrappers::w_int_sub(&self.ir.builder, len_m1, i_cur, "rev_si");
        let sp = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(i64_ty, src_i64, &[src_idx], "rev_sp")
                .unwrap()
        };
        let v = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), sp, "rev_v");
        let dp = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(i64_ty, dst_i64, &[i_cur], "rev_dp")
                .unwrap()
        };
        build_wrappers::w_store(&self.ir.builder, dp, v);
        let i_next = build_wrappers::w_int_add(
            &self.ir.builder,
            i_cur,
            i64_ty.const_int(1, false),
            "rev_in",
        );
        build_wrappers::w_store(&self.ir.builder, idx_slot, i_next.into());
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        // Build the result slice { len, dst_raw(as i8*) }.
        self.ir.builder.position_at_end(exit_bb);
        let out = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "rev_out");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 0, "rev_olen")
                .unwrap(),
            len.into(),
        );
        let dst_i8 = build_wrappers::w_pointer_cast(&self.ir.builder, dst_raw, ptr_ty, "rev_di8");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 1, "rev_optr")
                .unwrap(),
            dst_i8.into(),
        );
        Some(build_wrappers::w_load(
            &self.ir.builder,
            slice_ty.into(),
            out,
            "rev_res",
        ))
    }

    /// arr_take / arr_drop on an i64 slice → a fresh slice holding a contiguous
    /// range. `n` is clamped to [0, len]; take copies src[0..n], drop copies
    /// src[n..len]. Pure IR + malloc (native AND wasm).
    fn emit_arr_i64_take_drop(
        &mut self,
        slice_val: BasicValueEnum<'ctx>,
        n: inkwell::values::IntValue<'ctx>,
        is_take: bool,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);

        let src_alloca = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "td_s");
        build_wrappers::w_store(&self.ir.builder, src_alloca, slice_val);
        let len = build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 0, "td_lenp")
                .unwrap(),
            "td_len",
        )
        .into_int_value();
        let src_raw = build_wrappers::w_load(
            &self.ir.builder,
            ptr_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 1, "td_datp")
                .unwrap(),
            "td_dat",
        )
        .into_pointer_value();
        let src_i64 = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            src_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "td_srci",
        );

        // clamp n to [0, len]: nc = max(0, min(n, len)).
        let zero = i64_ty.const_zero();
        let n_le_len = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            n,
            len,
            "td_nlt",
        );
        let n_min = self
            .ir
            .builder
            .build_select(n_le_len, n, len, "td_nmin")
            .unwrap()
            .into_int_value();
        let n_ge_0 = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SGT,
            n_min,
            zero,
            "td_ngt",
        );
        let nc = self
            .ir
            .builder
            .build_select(n_ge_0, n_min, zero, "td_nc")
            .unwrap()
            .into_int_value();

        // take: start=0, count=nc ; drop: start=nc, count=len-nc.
        let (start, count) = if is_take {
            (zero, nc)
        } else {
            (
                nc,
                build_wrappers::w_int_sub(&self.ir.builder, len, nc, "td_cnt"),
            )
        };

        let eight = i64_ty.const_int(8, false);
        let total = build_wrappers::w_int_mul(&self.ir.builder, count, eight, "td_bytes");
        let dst_raw = self.emit_malloc(total, "td_dst");
        let dst_i64 = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            dst_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "td_dsti",
        );

        // for i in 0..count: dst[i] = src[start + i]
        let idx_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "td_i");
        build_wrappers::w_store(&self.ir.builder, idx_slot, zero.into());
        let cond_bb = self.ir.context.append_basic_block(fn_val, "td.cond");
        let body_bb = self.ir.context.append_basic_block(fn_val, "td.body");
        let exit_bb = self.ir.context.append_basic_block(fn_val, "td.exit");
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(cond_bb);
        let i_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), idx_slot, "td_ic")
            .into_int_value();
        let in_range = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i_cur,
            count,
            "td_inr",
        );
        build_wrappers::w_cond_br(&self.ir.builder, in_range, body_bb, exit_bb);

        self.ir.builder.position_at_end(body_bb);
        let s_idx = build_wrappers::w_int_add(&self.ir.builder, start, i_cur, "td_si");
        let sp = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(i64_ty, src_i64, &[s_idx], "td_sp")
                .unwrap()
        };
        let v = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), sp, "td_v");
        let dp = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(i64_ty, dst_i64, &[i_cur], "td_dp")
                .unwrap()
        };
        build_wrappers::w_store(&self.ir.builder, dp, v);
        let i_next =
            build_wrappers::w_int_add(&self.ir.builder, i_cur, i64_ty.const_int(1, false), "td_in");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i_next.into());
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(exit_bb);
        let out = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "td_out");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 0, "td_olen")
                .unwrap(),
            count.into(),
        );
        let dst_i8 = build_wrappers::w_pointer_cast(&self.ir.builder, dst_raw, ptr_ty, "td_di8");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 1, "td_optr")
                .unwrap(),
            dst_i8.into(),
        );
        Some(build_wrappers::w_load(
            &self.ir.builder,
            slice_ty.into(),
            out,
            "td_res",
        ))
    }

    /// arr_push(&a, x) → a fresh `[i64]` = a ++ [x] (copy semantics, input
    /// untouched). Malloc (len+1)*8, copy the `len` source elements, write `x`
    /// at index `len`, return the {len+1, dst} slice. Pure IR (native + wasm).
    fn emit_arr_i64_push(
        &mut self,
        slice_val: BasicValueEnum<'ctx>,
        x: inkwell::values::IntValue<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);

        let src_alloca = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "ps_s");
        build_wrappers::w_store(&self.ir.builder, src_alloca, slice_val);
        let len = build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 0, "ps_lenp")
                .unwrap(),
            "ps_len",
        )
        .into_int_value();
        let src_raw = build_wrappers::w_load(
            &self.ir.builder,
            ptr_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 1, "ps_datp")
                .unwrap(),
            "ps_dat",
        )
        .into_pointer_value();
        let src_i64 = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            src_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "ps_srci",
        );

        // new_len = len + 1; malloc new_len * 8.
        let one = i64_ty.const_int(1, false);
        let new_len = build_wrappers::w_int_add(&self.ir.builder, len, one, "ps_nlen");
        let eight = i64_ty.const_int(8, false);
        let total = build_wrappers::w_int_mul(&self.ir.builder, new_len, eight, "ps_bytes");
        let dst_raw = self.emit_malloc(total, "ps_dst");
        let dst_i64 = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            dst_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "ps_dsti",
        );

        // for i in 0..len: dst[i] = src[i]
        let idx_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "ps_i");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i64_ty.const_zero().into());
        let cond_bb = self.ir.context.append_basic_block(fn_val, "ps.cond");
        let body_bb = self.ir.context.append_basic_block(fn_val, "ps.body");
        let exit_bb = self.ir.context.append_basic_block(fn_val, "ps.exit");
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(cond_bb);
        let i_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), idx_slot, "ps_ic")
            .into_int_value();
        let in_range = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i_cur,
            len,
            "ps_inr",
        );
        build_wrappers::w_cond_br(&self.ir.builder, in_range, body_bb, exit_bb);

        self.ir.builder.position_at_end(body_bb);
        let sp = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(i64_ty, src_i64, &[i_cur], "ps_sp")
                .unwrap()
        };
        let v = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), sp, "ps_v");
        let dp = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(i64_ty, dst_i64, &[i_cur], "ps_dp")
                .unwrap()
        };
        build_wrappers::w_store(&self.ir.builder, dp, v);
        let i_next = build_wrappers::w_int_add(&self.ir.builder, i_cur, one, "ps_in");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i_next.into());
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        // dst[len] = x; assemble + return the {new_len, dst} slice.
        self.ir.builder.position_at_end(exit_bb);
        let tailp = unsafe {
            self.ir
                .builder
                .build_gep(i64_ty, dst_i64, &[len], "ps_tp")
                .unwrap()
        };
        build_wrappers::w_store(&self.ir.builder, tailp, x.into());
        let out = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "ps_out");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 0, "ps_olen")
                .unwrap(),
            new_len.into(),
        );
        let dst_i8 = build_wrappers::w_pointer_cast(&self.ir.builder, dst_raw, ptr_ty, "ps_di8");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 1, "ps_optr")
                .unwrap(),
            dst_i8.into(),
        );
        Some(build_wrappers::w_load(
            &self.ir.builder,
            slice_ty.into(),
            out,
            "ps_res",
        ))
    }

    /// Is this call argument statically an array of i64?
    ///
    /// Gates every i64-only slice lowering in the `arr_*` family. The callback
    /// ones came first:
    /// `arr_max_by`/`arr_min_by`, `arr_count_if`/`arr_all`/`arr_any`,
    /// `arr_find`, `arr_partition`. All of these dispatched on name + arity
    /// alone and walked a `[Struct]` array as if its elements were i64 —
    /// `arr_max_by` emitted invalid IR, but the predicate reductions built
    /// fine and returned a WRONG ANSWER (`arr_count_if` interp=2 / native=0).
    ///
    /// Then a sweep of the WHOLE family found eleven more, closure-taking and
    /// not: `arr_map`/`arr_filter`/`arr_take_while`/`arr_drop_while`,
    /// `arr_fold`, `arr_zip_with`, `arr_sort_by`, `arr_reverse`,
    /// `arr_take`/`arr_drop`, `arr_concat`, `arr_unique`, `arr_enumerate`,
    /// `arr_zip`, `arr_chunk` (and `arr_flatten` via the `_slice` sibling).
    /// Every one is `[T]` at the source level and i64-stride in the lowering.
    ///
    /// A ONE-FIELD struct hid most of them: `{ s: i64 }` is 8 bytes, exactly
    /// the i64 stride, so those probes agreed by coincidence. The second field
    /// is what made the divergence visible — an element-size probe needs an
    /// element whose size is not the one being assumed.
    ///
    /// Returns FALSE when the type is unknown, which is the safe direction: an
    /// unproven element type falls through to the E0910 refusal rather than
    /// into a lowering that assumes i64 — refuse, never miscompile.
    fn arr_arg_elem_is_i64(&self, arg: &ast::Expr) -> bool {
        matches!(self.arr_arg_slice_ty(arg), Some(Type::Slice(e)) if *e == Type::I64)
    }

    /// The static type of a slice-taking builtin argument, with a leading `&`
    /// unwrapped — these are conventionally called as `f(&xs, ...)`.
    fn arr_arg_slice_ty(&self, arg: &ast::Expr) -> Option<Type> {
        let inner = match arg {
            ast::Expr::UnaryOp {
                op: ast::UnaryOp::Ref,
                operand,
            } => operand.as_ref(),
            other => other,
        };
        self.sem_type_of_expr(inner)
    }

    /// Record an honest E0910 for a dict operation whose VALUE type native
    /// codegen cannot represent.
    ///
    /// The dict runtime is a tagged union of exactly three scalars — i64
    /// (tag 0), f64 (tag 1), str (tag 2). A struct/array/Option value has no
    /// tag, and the call sites reacted to that badly: `dict_set`'s `_ =>
    /// return None` arm is INDISTINGUISHABLE from its success path (it yields
    /// `()`, so it returns `None` either way), which silently DROPPED the
    /// store — `dict_values` then gave len 0 where the interpreter gives 2,
    /// and `dict_map_values` gave `none` where the interpreter gives 30.
    /// `dict_get`/`dict_get_or` over the same value produced invalid IR.
    ///
    /// Refusing explicitly is the only option that reads correctly at the
    /// `dict_set` site: there is no "fall through to the generic gate" for a
    /// call whose successful lowering also returns `None`.
    fn refuse_dict_value(&mut self, what: &str) {
        let msg = format!(
            "codegen error [E0910]: native codegen cannot store a non-scalar value in a Dict \
             (`{what}`) — the native dict is a tagged union of i64/f64/str. The interpreter \
             supports it; run under `axon run`, or key a parallel array by index."
        );
        self.record_error(msg);
    }

    /// E0910 for an `arr_*` builtin whose native lowering does not cover this
    /// array's ELEMENT TYPE (AX-44). The builtin itself may lower fine for
    /// other element types, so the generic "builtin is not yet supported"
    /// message would be false; this one names the element type and why.
    /// Recorded only - the build pipeline prints `codegen_errors` once.
    fn refuse_arr_elem(&mut self, builtin: &str, elem: Option<&Type>, why: &str) {
        let arr = match elem {
            Some(t) => format!("`[{}]`", t.display()),
            None => "an array whose element type is not known statically".to_string(),
        };
        let msg = format!(
            "codegen error [E0910]: native codegen cannot lower `{builtin}` on {arr}: {why}. \
             The interpreter supports it - use `axon run`."
        );
        self.record_error(msg);
    }

    /// The element type of an `arr_*` builtin's array argument, when it is
    /// statically known (no `Unknown` anywhere in it).
    fn arr_arg_elem_ty(&self, arg: &ast::Expr) -> Option<Type> {
        let operand = match arg {
            ast::Expr::UnaryOp {
                op: ast::UnaryOp::Ref,
                operand,
            } => operand.as_ref(),
            other => other,
        };
        match self
            .sem_type_of_expr(operand)
            .or_else(|| self.infer_expr_sem_type(operand))
        {
            Some(Type::Slice(e)) if !Self::type_has_unknown(&e) => Some(*e),
            _ => None,
        }
    }

    /// Is this array argument statically known to hold something other than
    /// i64? (Unknown → false: the caller keeps its pre-existing path.)
    fn arr_arg_elem_is_not_i64(&self, arg: &ast::Expr) -> bool {
        self.arr_arg_elem_ty(arg).is_some_and(|e| e != Type::I64)
    }

    /// A zero-length `{i64 len, ptr data}` slice: the value a refused
    /// array-returning builtin yields so emission continues without a
    /// cascade of secondary type errors (the build aborts on the E0910).
    fn empty_slice_value(&self) -> BasicValueEnum<'ctx> {
        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        self.ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false)
            .const_named_struct(&[i64_ty.const_zero().into(), ptr_ty.const_null().into()])
            .into()
    }

    /// `dict_from_pairs` refusal: the runtime side reads `(str, i64)` only.
    fn refuse_from_pairs_elem(&mut self) {
        let msg = "codegen error [E0910]: native codegen supports `dict_from_pairs` only for \
                   `[(str, i64)]` — the runtime reads the pairs as (str, i64) with no value tag, \
                   so an f64 or str value would be misread. The interpreter supports it; run \
                   under `axon run`."
            .to_string();
        self.record_error(msg);
    }

    /// `as_*` refusal: these convert SCALARS. A struct/str/array argument used to
    /// fall through `return None`, out of the builtin arm and into the generic
    /// user-call path, which emitted a call to a nonexistent function with the
    /// wrong arity — "Incorrect number of arguments passed to called function!"
    /// from the verifier, naming neither the builtin nor the file. The
    /// interpreter panics with the actual reason; say the same at build time.
    fn refuse_as_cast_nonscalar(&mut self, what: &str) {
        let msg = format!(
            "codegen error [E0910]: `{what}` expects a scalar (i64/f64/bool/fixed-width int); \
             a struct, str, or array argument cannot be converted. The interpreter raises this \
             as a runtime panic; native refuses at build time."
        );
        self.record_error(msg);
    }

    /// Is this call argument statically an array OF ARRAYS of i64?
    ///
    /// `arr_flatten`'s lowering walks a 16-byte `{i64 len, ptr}` slice-struct
    /// stride and concatenates the inner elements as i64. A `[[Struct]]` sent
    /// down it produced invalid IR. Same safe direction as
    /// [`Self::arr_arg_elem_is_i64`]: unknown ⇒ false ⇒ E0910 refusal.
    fn arr_arg_elem_is_i64_slice(&self, arg: &ast::Expr) -> bool {
        match self.arr_arg_slice_ty(arg) {
            Some(Type::Slice(outer)) => matches!(&*outer, Type::Slice(e) if **e == Type::I64),
            _ => false,
        }
    }

    /// arr_max_by / arr_min_by(&a, key_fn) → the i64 ELEMENT that maximizes
    /// (resp. minimizes) the numeric key. `key_fn` returns f64, transported
    /// through the i64 lambda ABI as bitcast bits; we bitcast back to f64 to
    /// compare. STRICT compare so the FIRST best element wins ties (interp
    /// parity). Empty array → exit(101), matching the interpreter's panic.
    fn emit_arr_i64_max_by(
        &mut self,
        slice_val: BasicValueEnum<'ctx>,
        lam: inkwell::values::StructValue<'ctx>,
        is_max: bool,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let f64_ty = self.ir.context.f64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);

        let fn_raw =
            build_wrappers::w_extract_value(&self.ir.builder, lam, 0, "mb_fn").into_pointer_value();
        let env_ptr = build_wrappers::w_extract_value(&self.ir.builder, lam, 1, "mb_env")
            .into_pointer_value();
        let fn_ptr = build_wrappers::w_pointer_cast(&self.ir.builder, fn_raw, ptr_ty, "mb_fp");
        let indirect_ty = i64_ty.fn_type(&[ptr_ty.into(), i64_ty.into()], false);

        let src_alloca = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "mb_s");
        build_wrappers::w_store(&self.ir.builder, src_alloca, slice_val);
        let len = build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 0, "mb_lenp")
                .unwrap(),
            "mb_len",
        )
        .into_int_value();
        let src_raw = build_wrappers::w_load(
            &self.ir.builder,
            ptr_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 1, "mb_datp")
                .unwrap(),
            "mb_dat",
        )
        .into_pointer_value();
        let src_i64 = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            src_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "mb_srci",
        );

        // Empty → panic(101) with the SAME message the interpreter prints
        // ("arr_max_by: array is empty" / "arr_min_by: array is empty"), via
        // __axon_msg_panic (was a bare exit(101) with no message → stderr text
        // diverged from interp).
        let empty_bb = self.ir.context.append_basic_block(fn_val, "mb.empty");
        let nonempty_bb = self.ir.context.append_basic_block(fn_val, "mb.nonempty");
        let is_empty = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::EQ,
            len,
            i64_ty.const_zero(),
            "mb_isempty",
        );
        build_wrappers::w_cond_br(&self.ir.builder, is_empty, empty_bb, nonempty_bb);
        self.ir.builder.position_at_end(empty_bb);
        let mb_msg = if is_max {
            "arr_max_by: array is empty"
        } else {
            "arr_min_by: array is empty"
        };
        if let Some(panic_fn) = self.ir.module.get_function("__axon_msg_panic") {
            let g = build_wrappers::w_global_string_ptr(&self.ir.builder, mb_msg, "mb_empty_msg");
            let mlen = i64_ty.const_int(mb_msg.len() as u64, false);
            build_wrappers::w_call(&self.ir.builder, panic_fn, &[g.into(), mlen.into()], "");
        } else if let Some(exit_fn) = self.ir.module.get_function("exit") {
            let code = self.ir.context.i32_type().const_int(101, false);
            build_wrappers::w_call(&self.ir.builder, exit_fn, &[code.into()], "");
        }
        self.ir.builder.build_unreachable().unwrap();
        self.ir.builder.position_at_end(nonempty_bb);

        // Helper to compute the f64 key of element at index `i`.
        // best_val (the element) + best_key (its f64 key); init from element 0.
        let best_val_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "mb_bv");
        let best_key_slot = build_wrappers::w_alloca(&self.ir.builder, f64_ty.into(), "mb_bk");
        let e0p = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(i64_ty, src_i64, &[i64_ty.const_zero()], "mb_e0p")
                .unwrap()
        };
        let e0 =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), e0p, "mb_e0").into_int_value();
        let k0_i = self
            .ir
            .builder
            .build_indirect_call(indirect_ty, fn_ptr, &[env_ptr.into(), e0.into()], "mb_k0c")
            .unwrap()
            .try_as_basic_value()
            .basic()?
            .into_int_value();
        let k0 = self
            .ir
            .builder
            .build_bit_cast(k0_i, f64_ty, "mb_k0")
            .unwrap()
            .into_float_value();
        build_wrappers::w_store(&self.ir.builder, best_val_slot, e0.into());
        build_wrappers::w_store(&self.ir.builder, best_key_slot, k0.into());

        // for i in 1..len: k = bitcast(key_fn(elem)); if strictly better, update.
        let idx_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "mb_i");
        build_wrappers::w_store(
            &self.ir.builder,
            idx_slot,
            i64_ty.const_int(1, false).into(),
        );
        let cond_bb = self.ir.context.append_basic_block(fn_val, "mb.cond");
        let body_bb = self.ir.context.append_basic_block(fn_val, "mb.body");
        let exit_bb = self.ir.context.append_basic_block(fn_val, "mb.exit");
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(cond_bb);
        let i_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), idx_slot, "mb_ic")
            .into_int_value();
        let in_range = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i_cur,
            len,
            "mb_inr",
        );
        build_wrappers::w_cond_br(&self.ir.builder, in_range, body_bb, exit_bb);

        self.ir.builder.position_at_end(body_bb);
        let ep = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(i64_ty, src_i64, &[i_cur], "mb_ep")
                .unwrap()
        };
        let elem =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), ep, "mb_e").into_int_value();
        let k_i = self
            .ir
            .builder
            .build_indirect_call(indirect_ty, fn_ptr, &[env_ptr.into(), elem.into()], "mb_kc")
            .unwrap()
            .try_as_basic_value()
            .basic()?
            .into_int_value();
        let k = self
            .ir
            .builder
            .build_bit_cast(k_i, f64_ty, "mb_k")
            .unwrap()
            .into_float_value();
        let best_key =
            build_wrappers::w_load(&self.ir.builder, f64_ty.into(), best_key_slot, "mb_bkl")
                .into_float_value();
        // STRICT: max uses OGT, min uses OLT → first best wins ties (interp parity).
        let pred = if is_max {
            inkwell::FloatPredicate::OGT
        } else {
            inkwell::FloatPredicate::OLT
        };
        let better = self
            .ir
            .builder
            .build_float_compare(pred, k, best_key, "mb_better")
            .unwrap();
        let cur_val =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), best_val_slot, "mb_cv")
                .into_int_value();
        let new_val = self
            .ir
            .builder
            .build_select(better, elem, cur_val, "mb_nv")
            .unwrap()
            .into_int_value();
        let new_key = self
            .ir
            .builder
            .build_select(better, k, best_key, "mb_nk")
            .unwrap()
            .into_float_value();
        build_wrappers::w_store(&self.ir.builder, best_val_slot, new_val.into());
        build_wrappers::w_store(&self.ir.builder, best_key_slot, new_key.into());
        let i_next =
            build_wrappers::w_int_add(&self.ir.builder, i_cur, i64_ty.const_int(1, false), "mb_in");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i_next.into());
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(exit_bb);
        Some(build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            best_val_slot,
            "mb_res",
        ))
    }

    /// arr_map / arr_filter on an i64 slice with a lambda fat-pointer `{i8* fn,
    /// i8* env}`. Per element, indirect-call `fn(env, elem) -> i64`:
    ///   map    → dst[i] = result          (result len == src len)
    ///   filter → keep elem where result≠0 (result len ≤ src len, write-index)
    /// Returns a fresh `{len, ptr}` slice. Pure IR + malloc (native AND wasm).
    fn emit_arr_i64_closure(
        &mut self,
        slice_val: BasicValueEnum<'ctx>,
        lam: inkwell::values::StructValue<'ctx>,
        mode: ClosureMode,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
        let is_map = mode == ClosureMode::Map;

        // Extract the lambda fn ptr + env ptr from the fat pointer.
        let fn_raw =
            build_wrappers::w_extract_value(&self.ir.builder, lam, 0, "cl_fn").into_pointer_value();
        let env_ptr = build_wrappers::w_extract_value(&self.ir.builder, lam, 1, "cl_env")
            .into_pointer_value();
        let fn_ptr = build_wrappers::w_pointer_cast(&self.ir.builder, fn_raw, ptr_ty, "cl_fp");
        // Indirect-call signature: i64 fn(i8* env, i64 arg). The lambda ABI is
        // uniformly i64-return — a bool predicate (filter) is zero-extended to
        // i64 at the lambda's return site, so we read it back as i64 and test
        // `!= 0` below.
        let indirect_ty = i64_ty.fn_type(&[ptr_ty.into(), i64_ty.into()], false);

        // Unpack src len + data ptr.
        let src_alloca = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "cl_s");
        build_wrappers::w_store(&self.ir.builder, src_alloca, slice_val);
        let len = build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 0, "cl_lenp")
                .unwrap(),
            "cl_len",
        )
        .into_int_value();
        let src_raw = build_wrappers::w_load(
            &self.ir.builder,
            ptr_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 1, "cl_datp")
                .unwrap(),
            "cl_dat",
        )
        .into_pointer_value();
        let src_i64 = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            src_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "cl_srci",
        );

        // Malloc len*8 for the destination (filter may use fewer — over-alloc ok).
        let eight = i64_ty.const_int(8, false);
        let total = build_wrappers::w_int_mul(&self.ir.builder, len, eight, "cl_bytes");
        let dst_raw = self.emit_malloc(total, "cl_dst");
        let dst_i64 = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            dst_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "cl_dsti",
        );

        // Loop index `i` and (for filter) write index `w`.
        let idx_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "cl_i");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i64_ty.const_zero().into());
        let w_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "cl_w");
        build_wrappers::w_store(&self.ir.builder, w_slot, i64_ty.const_zero().into());
        // take_while/drop_while: a one-way "transition done" flag. For TakeWhile
        // it latches to 1 at the first failing element (stop keeping). For
        // DropWhile it latches to 1 at the first failing element (start keeping).
        let done_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "cl_done");
        build_wrappers::w_store(&self.ir.builder, done_slot, i64_ty.const_zero().into());

        let cond_bb = self.ir.context.append_basic_block(fn_val, "cl.cond");
        let body_bb = self.ir.context.append_basic_block(fn_val, "cl.body");
        let exit_bb = self.ir.context.append_basic_block(fn_val, "cl.exit");
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(cond_bb);
        let i_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), idx_slot, "cl_ic")
            .into_int_value();
        let in_range = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i_cur,
            len,
            "cl_inr",
        );
        build_wrappers::w_cond_br(&self.ir.builder, in_range, body_bb, exit_bb);

        self.ir.builder.position_at_end(body_bb);
        let sp = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(i64_ty, src_i64, &[i_cur], "cl_sp")
                .unwrap()
        };
        let elem =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), sp, "cl_e").into_int_value();
        // r = lambda(env, elem)
        let r = self
            .ir
            .builder
            .build_indirect_call(
                indirect_ty,
                fn_ptr,
                &[env_ptr.into(), elem.into()],
                "cl_call",
            )
            .unwrap()
            .try_as_basic_value()
            .basic()?
            .into_int_value();
        let w_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), w_slot, "cl_wc")
            .into_int_value();
        if is_map {
            // dst[i] = r ; (write index tracks i)
            let dp = unsafe {
                self.ir
                    .builder
                    .build_in_bounds_gep(i64_ty, dst_i64, &[i_cur], "cl_dp")
                    .unwrap()
            };
            build_wrappers::w_store(&self.ir.builder, dp, r.into());
        } else {
            // r is the i64-widened predicate result; pred = (r != 0).
            let pred = build_wrappers::w_int_compare(
                &self.ir.builder,
                inkwell::IntPredicate::NE,
                r,
                i64_ty.const_zero(),
                "cl_pred",
            );
            // Decide `keep` (whether to append elem) per mode:
            //   Filter:    keep = pred
            //   TakeWhile: keep = !done && pred; latch done when !pred
            //   DropWhile: keep = done || !pred; latch done when !pred
            let keep = match mode {
                ClosureMode::Filter => pred,
                ClosureMode::TakeWhile | ClosureMode::DropWhile => {
                    let done =
                        build_wrappers::w_load(&self.ir.builder, i64_ty.into(), done_slot, "cl_dn")
                            .into_int_value();
                    let done_b = build_wrappers::w_int_compare(
                        &self.ir.builder,
                        inkwell::IntPredicate::NE,
                        done,
                        i64_ty.const_zero(),
                        "cl_dnb",
                    );
                    // Latch done on the first failing element (!pred): done |= !pred.
                    let not_pred = self.ir.builder.build_not(pred, "cl_npred").unwrap();
                    let new_done = self
                        .ir
                        .builder
                        .build_or(done_b, not_pred, "cl_ndn")
                        .unwrap();
                    let new_done_i = build_wrappers::w_int_z_extend(
                        &self.ir.builder,
                        new_done,
                        i64_ty,
                        "cl_ndni",
                    );
                    build_wrappers::w_store(&self.ir.builder, done_slot, new_done_i.into());
                    if mode == ClosureMode::TakeWhile {
                        // keep = pred && !was-already-done (use the PRE-update done)
                        let not_done = self.ir.builder.build_not(done_b, "cl_ntd").unwrap();
                        self.ir.builder.build_and(pred, not_done, "cl_tw").unwrap()
                    } else {
                        // DropWhile: keep = new_done (true once we've stopped
                        // dropping, i.e. at and after the first failing element).
                        new_done
                    }
                }
                ClosureMode::Map => unreachable!(),
            };
            let keep_bb = self.ir.context.append_basic_block(fn_val, "cl.keep");
            let skip_bb = self.ir.context.append_basic_block(fn_val, "cl.skip");
            build_wrappers::w_cond_br(&self.ir.builder, keep, keep_bb, skip_bb);
            self.ir.builder.position_at_end(keep_bb);
            let dp = unsafe {
                self.ir
                    .builder
                    .build_in_bounds_gep(i64_ty, dst_i64, &[w_cur], "cl_dpf")
                    .unwrap()
            };
            build_wrappers::w_store(&self.ir.builder, dp, elem.into());
            let w_next = build_wrappers::w_int_add(
                &self.ir.builder,
                w_cur,
                i64_ty.const_int(1, false),
                "cl_wn",
            );
            build_wrappers::w_store(&self.ir.builder, w_slot, w_next.into());
            build_wrappers::w_br(&self.ir.builder, skip_bb);
            self.ir.builder.position_at_end(skip_bb);
        }
        let i_next =
            build_wrappers::w_int_add(&self.ir.builder, i_cur, i64_ty.const_int(1, false), "cl_in");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i_next.into());
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        // Result length: map → src len; filter → write index.
        self.ir.builder.position_at_end(exit_bb);
        let out_len = if is_map {
            len
        } else {
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), w_slot, "cl_wf")
                .into_int_value()
        };
        let out = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "cl_out");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 0, "cl_olen")
                .unwrap(),
            out_len.into(),
        );
        let dst_i8 = build_wrappers::w_pointer_cast(&self.ir.builder, dst_raw, ptr_ty, "cl_di8");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 1, "cl_optr")
                .unwrap(),
            dst_i8.into(),
        );
        Some(build_wrappers::w_load(
            &self.ir.builder,
            slice_ty.into(),
            out,
            "cl_res",
        ))
    }

    /// arr_fold on an i64 slice with a 2-arg lambda fat-pointer: acc starts at
    /// `init`, then per element `acc = fn(env, acc, elem)`. Returns the final
    /// i64 acc. Pure IR (no allocation), native AND wasm.
    fn emit_arr_i64_fold(
        &mut self,
        slice_val: BasicValueEnum<'ctx>,
        init: inkwell::values::IntValue<'ctx>,
        lam: inkwell::values::StructValue<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);

        let fn_raw =
            build_wrappers::w_extract_value(&self.ir.builder, lam, 0, "fd_fn").into_pointer_value();
        let env_ptr = build_wrappers::w_extract_value(&self.ir.builder, lam, 1, "fd_env")
            .into_pointer_value();
        let fn_ptr = build_wrappers::w_pointer_cast(&self.ir.builder, fn_raw, ptr_ty, "fd_fp");
        // i64 fn(i8* env, i64 acc, i64 elem).
        let indirect_ty = i64_ty.fn_type(&[ptr_ty.into(), i64_ty.into(), i64_ty.into()], false);

        let src_alloca = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "fd_s");
        build_wrappers::w_store(&self.ir.builder, src_alloca, slice_val);
        let len = build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 0, "fd_lenp")
                .unwrap(),
            "fd_len",
        )
        .into_int_value();
        let src_raw = build_wrappers::w_load(
            &self.ir.builder,
            ptr_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 1, "fd_datp")
                .unwrap(),
            "fd_dat",
        )
        .into_pointer_value();
        let src_i64 = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            src_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "fd_srci",
        );

        let acc_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "fd_acc");
        build_wrappers::w_store(&self.ir.builder, acc_slot, init.into());
        let idx_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "fd_i");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i64_ty.const_zero().into());

        let cond_bb = self.ir.context.append_basic_block(fn_val, "fd.cond");
        let body_bb = self.ir.context.append_basic_block(fn_val, "fd.body");
        let exit_bb = self.ir.context.append_basic_block(fn_val, "fd.exit");
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(cond_bb);
        let i_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), idx_slot, "fd_ic")
            .into_int_value();
        let in_range = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i_cur,
            len,
            "fd_inr",
        );
        build_wrappers::w_cond_br(&self.ir.builder, in_range, body_bb, exit_bb);

        self.ir.builder.position_at_end(body_bb);
        let sp = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(i64_ty, src_i64, &[i_cur], "fd_sp")
                .unwrap()
        };
        let elem =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), sp, "fd_e").into_int_value();
        let acc = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), acc_slot, "fd_a")
            .into_int_value();
        let r = self
            .ir
            .builder
            .build_indirect_call(
                indirect_ty,
                fn_ptr,
                &[env_ptr.into(), acc.into(), elem.into()],
                "fd_call",
            )
            .unwrap()
            .try_as_basic_value()
            .basic()?
            .into_int_value();
        build_wrappers::w_store(&self.ir.builder, acc_slot, r.into());
        let i_next =
            build_wrappers::w_int_add(&self.ir.builder, i_cur, i64_ty.const_int(1, false), "fd_in");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i_next.into());
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(exit_bb);
        Some(build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            acc_slot,
            "fd_res",
        ))
    }

    /// arr_zip_with(a, b, f) on two i64 slices: result[i] = f(a[i], b[i]) for
    /// i in 0..min(len_a, len_b). Mallocs an i64 result of length n; returns a
    /// fresh `{len, ptr}` slice. Pure IR + malloc (native AND wasm).
    fn emit_arr_i64_zip_with(
        &mut self,
        a_slice: BasicValueEnum<'ctx>,
        b_slice: BasicValueEnum<'ctx>,
        lam: inkwell::values::StructValue<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);

        let fn_raw =
            build_wrappers::w_extract_value(&self.ir.builder, lam, 0, "zw_fn").into_pointer_value();
        let env_ptr = build_wrappers::w_extract_value(&self.ir.builder, lam, 1, "zw_env")
            .into_pointer_value();
        let fn_ptr = build_wrappers::w_pointer_cast(&self.ir.builder, fn_raw, ptr_ty, "zw_fp");
        let indirect_ty = i64_ty.fn_type(&[ptr_ty.into(), i64_ty.into(), i64_ty.into()], false);

        // Unpack both slices.
        let unpack = |slf: &mut Self, sv: BasicValueEnum<'ctx>, tag: &str| {
            let al = build_wrappers::w_alloca(&slf.ir.builder, slice_ty.into(), tag);
            build_wrappers::w_store(&slf.ir.builder, al, sv);
            let l = build_wrappers::w_load(
                &slf.ir.builder,
                i64_ty.into(),
                slf.ir
                    .builder
                    .build_struct_gep(slice_ty, al, 0, "zw_lp")
                    .unwrap(),
                "zw_l",
            )
            .into_int_value();
            let d = build_wrappers::w_load(
                &slf.ir.builder,
                ptr_ty.into(),
                slf.ir
                    .builder
                    .build_struct_gep(slice_ty, al, 1, "zw_dp")
                    .unwrap(),
                "zw_d",
            )
            .into_pointer_value();
            let di = build_wrappers::w_pointer_cast(
                &slf.ir.builder,
                d,
                i64_ty.get_context().ptr_type(AddressSpace::default()),
                "zw_di",
            );
            (l, di)
        };
        let (a_len, a_data) = unpack(self, a_slice, "zw_a");
        let (b_len, b_data) = unpack(self, b_slice, "zw_b");

        // n = min(a_len, b_len).
        let a_le = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            a_len,
            b_len,
            "zw_alt",
        );
        let n = self
            .ir
            .builder
            .build_select(a_le, a_len, b_len, "zw_n")
            .unwrap()
            .into_int_value();

        let eight = i64_ty.const_int(8, false);
        let total = build_wrappers::w_int_mul(&self.ir.builder, n, eight, "zw_bytes");
        let dst_raw = self.emit_malloc(total, "zw_dst");
        let dst_i64 = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            dst_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "zw_dsti",
        );

        let idx_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "zw_i");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i64_ty.const_zero().into());
        let cond_bb = self.ir.context.append_basic_block(fn_val, "zw.cond");
        let body_bb = self.ir.context.append_basic_block(fn_val, "zw.body");
        let exit_bb = self.ir.context.append_basic_block(fn_val, "zw.exit");
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(cond_bb);
        let i_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), idx_slot, "zw_ic")
            .into_int_value();
        let in_range = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i_cur,
            n,
            "zw_inr",
        );
        build_wrappers::w_cond_br(&self.ir.builder, in_range, body_bb, exit_bb);

        self.ir.builder.position_at_end(body_bb);
        let ap = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(i64_ty, a_data, &[i_cur], "zw_ap")
                .unwrap()
        };
        let av =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), ap, "zw_av").into_int_value();
        let bp = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(i64_ty, b_data, &[i_cur], "zw_bp")
                .unwrap()
        };
        let bv =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), bp, "zw_bv").into_int_value();
        let r = self
            .ir
            .builder
            .build_indirect_call(
                indirect_ty,
                fn_ptr,
                &[env_ptr.into(), av.into(), bv.into()],
                "zw_call",
            )
            .unwrap()
            .try_as_basic_value()
            .basic()?
            .into_int_value();
        let dp = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(i64_ty, dst_i64, &[i_cur], "zw_dpst")
                .unwrap()
        };
        build_wrappers::w_store(&self.ir.builder, dp, r.into());
        let i_next =
            build_wrappers::w_int_add(&self.ir.builder, i_cur, i64_ty.const_int(1, false), "zw_in");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i_next.into());
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(exit_bb);
        let out = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "zw_out");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 0, "zw_olen")
                .unwrap(),
            n.into(),
        );
        let dst_i8 = build_wrappers::w_pointer_cast(&self.ir.builder, dst_raw, ptr_ty, "zw_di8");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 1, "zw_optr")
                .unwrap(),
            dst_i8.into(),
        );
        Some(build_wrappers::w_load(
            &self.ir.builder,
            slice_ty.into(),
            out,
            "zw_res",
        ))
    }

    /// arr_partition(&a, pred) → ([yes], [no]): a `{slice, slice}` tuple of two
    /// i64 slices. Per element, the predicate lambda routes it to the yes-buffer
    /// or no-buffer (both over-allocated to len). Returns a 2-slice tuple.
    fn emit_arr_i64_partition(
        &mut self,
        slice_val: BasicValueEnum<'ctx>,
        lam: inkwell::values::StructValue<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
        let pair_ty = self
            .ir
            .context
            .struct_type(&[slice_ty.into(), slice_ty.into()], false);
        let one = i64_ty.const_int(1, false);

        let fn_raw =
            build_wrappers::w_extract_value(&self.ir.builder, lam, 0, "pt_fn").into_pointer_value();
        let env_ptr = build_wrappers::w_extract_value(&self.ir.builder, lam, 1, "pt_env")
            .into_pointer_value();
        let fn_ptr = build_wrappers::w_pointer_cast(&self.ir.builder, fn_raw, ptr_ty, "pt_fp");
        let indirect_ty = i64_ty.fn_type(&[ptr_ty.into(), i64_ty.into()], false);

        let src_alloca = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "pt_s");
        build_wrappers::w_store(&self.ir.builder, src_alloca, slice_val);
        let len = build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 0, "pt_lp")
                .unwrap(),
            "pt_len",
        )
        .into_int_value();
        let src_raw = build_wrappers::w_load(
            &self.ir.builder,
            ptr_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 1, "pt_dp")
                .unwrap(),
            "pt_dat",
        )
        .into_pointer_value();
        let src = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            src_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "pt_si",
        );

        let eight = i64_ty.const_int(8, false);
        let bytes = build_wrappers::w_int_mul(&self.ir.builder, len, eight, "pt_bytes");
        let yes_raw = self.emit_malloc(bytes, "pt_yes");
        let yes = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            yes_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "pt_yi",
        );
        let no_raw = self.emit_malloc(bytes, "pt_no");
        let no = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            no_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "pt_ni",
        );
        let yc = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "pt_yc");
        build_wrappers::w_store(&self.ir.builder, yc, i64_ty.const_zero().into());
        let nc = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "pt_nc");
        build_wrappers::w_store(&self.ir.builder, nc, i64_ty.const_zero().into());

        let idx_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "pt_i");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i64_ty.const_zero().into());
        let cond_bb = self.ir.context.append_basic_block(fn_val, "pt.cond");
        let body_bb = self.ir.context.append_basic_block(fn_val, "pt.body");
        let exit_bb = self.ir.context.append_basic_block(fn_val, "pt.exit");
        build_wrappers::w_br(&self.ir.builder, cond_bb);
        self.ir.builder.position_at_end(cond_bb);
        let i_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), idx_slot, "pt_ic")
            .into_int_value();
        let go = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i_cur,
            len,
            "pt_go",
        );
        build_wrappers::w_cond_br(&self.ir.builder, go, body_bb, exit_bb);
        self.ir.builder.position_at_end(body_bb);
        let ep = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(i64_ty, src, &[i_cur], "pt_ep")
                .unwrap()
        };
        let elem =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), ep, "pt_e").into_int_value();
        let r = self
            .ir
            .builder
            .build_indirect_call(
                indirect_ty,
                fn_ptr,
                &[env_ptr.into(), elem.into()],
                "pt_call",
            )
            .unwrap()
            .try_as_basic_value()
            .basic()?
            .into_int_value();
        let yes_bb = self.ir.context.append_basic_block(fn_val, "pt.yes");
        let no_bb = self.ir.context.append_basic_block(fn_val, "pt.no");
        let cont_bb = self.ir.context.append_basic_block(fn_val, "pt.cont");
        let truthy = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::NE,
            r,
            i64_ty.const_zero(),
            "pt_t",
        );
        build_wrappers::w_cond_br(&self.ir.builder, truthy, yes_bb, no_bb);
        self.ir.builder.position_at_end(yes_bb);
        let yw =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), yc, "pt_yw").into_int_value();
        let yp = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(i64_ty, yes, &[yw], "pt_yp")
                .unwrap()
        };
        build_wrappers::w_store(&self.ir.builder, yp, elem.into());
        build_wrappers::w_store(
            &self.ir.builder,
            yc,
            build_wrappers::w_int_add(&self.ir.builder, yw, one, "pt_yw1").into(),
        );
        build_wrappers::w_br(&self.ir.builder, cont_bb);
        self.ir.builder.position_at_end(no_bb);
        let nw =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), nc, "pt_nw").into_int_value();
        let np = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(i64_ty, no, &[nw], "pt_np")
                .unwrap()
        };
        build_wrappers::w_store(&self.ir.builder, np, elem.into());
        build_wrappers::w_store(
            &self.ir.builder,
            nc,
            build_wrappers::w_int_add(&self.ir.builder, nw, one, "pt_nw1").into(),
        );
        build_wrappers::w_br(&self.ir.builder, cont_bb);
        self.ir.builder.position_at_end(cont_bb);
        let i_next = build_wrappers::w_int_add(&self.ir.builder, i_cur, one, "pt_in");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i_next.into());
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        // exit: build the ({yc, yes}, {nc, no}) pair tuple.
        self.ir.builder.position_at_end(exit_bb);
        let yfin =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), yc, "pt_yf").into_int_value();
        let nfin =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), nc, "pt_nf").into_int_value();
        let pair = build_wrappers::w_alloca(&self.ir.builder, pair_ty.into(), "pt_pair");
        // pair.0 = {yfin, yes_i8}
        let p0 = self
            .ir
            .builder
            .build_struct_gep(pair_ty, pair, 0, "pt_p0")
            .unwrap();
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, p0, 0, "pt_p0l")
                .unwrap(),
            yfin.into(),
        );
        let yes_i8 = build_wrappers::w_pointer_cast(&self.ir.builder, yes_raw, ptr_ty, "pt_yi8");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, p0, 1, "pt_p0p")
                .unwrap(),
            yes_i8.into(),
        );
        // pair.1 = {nfin, no_i8}
        let p1 = self
            .ir
            .builder
            .build_struct_gep(pair_ty, pair, 1, "pt_p1")
            .unwrap();
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, p1, 0, "pt_p1l")
                .unwrap(),
            nfin.into(),
        );
        let no_i8 = build_wrappers::w_pointer_cast(&self.ir.builder, no_raw, ptr_ty, "pt_ni8");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, p1, 1, "pt_p1p")
                .unwrap(),
            no_i8.into(),
        );
        Some(build_wrappers::w_load(
            &self.ir.builder,
            pair_ty.into(),
            pair,
            "pt_res",
        ))
    }

    /// arr_enumerate(&a) → [(i64 idx, i64 val)]. Result is a slice whose
    /// elements are `{i64, i64}` tuples (16-byte stride). dst[i] = (i, src[i]).
    /// Pure IR + malloc. The element type is the tuple, so indexing the result
    /// (`b[k].0`) flows through the standard tuple field-access codegen.
    fn emit_arr_i64_enumerate(
        &mut self,
        slice_val: BasicValueEnum<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
        let tup_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), i64_ty.into()], false);

        let src_alloca = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "en_s");
        build_wrappers::w_store(&self.ir.builder, src_alloca, slice_val);
        let len = build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 0, "en_lp")
                .unwrap(),
            "en_len",
        )
        .into_int_value();
        let src_raw = build_wrappers::w_load(
            &self.ir.builder,
            ptr_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 1, "en_dp")
                .unwrap(),
            "en_dat",
        )
        .into_pointer_value();
        let src = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            src_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "en_si",
        );

        // malloc len * sizeof({i64,i64}) = len * 16.
        let sixteen = i64_ty.const_int(16, false);
        let total = build_wrappers::w_int_mul(&self.ir.builder, len, sixteen, "en_bytes");
        let dst_raw = self.emit_malloc(total, "en_dst");
        let dst = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            dst_raw,
            tup_ty.get_context().ptr_type(AddressSpace::default()),
            "en_dt",
        );

        let idx_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "en_i");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i64_ty.const_zero().into());
        let cond_bb = self.ir.context.append_basic_block(fn_val, "en.cond");
        let body_bb = self.ir.context.append_basic_block(fn_val, "en.body");
        let exit_bb = self.ir.context.append_basic_block(fn_val, "en.exit");
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(cond_bb);
        let i_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), idx_slot, "en_ic")
            .into_int_value();
        let go = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i_cur,
            len,
            "en_go",
        );
        build_wrappers::w_cond_br(&self.ir.builder, go, body_bb, exit_bb);

        self.ir.builder.position_at_end(body_bb);
        let sp = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(i64_ty, src, &[i_cur], "en_sp")
                .unwrap()
        };
        let v =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), sp, "en_v").into_int_value();
        // dst[i] = { i_cur, v } — GEP the tuple slot, store both fields.
        let tp = unsafe {
            self.ir
                .builder
                .build_in_bounds_gep(tup_ty, dst, &[i_cur], "en_tp")
                .unwrap()
        };
        let f0 = self
            .ir
            .builder
            .build_struct_gep(tup_ty, tp, 0, "en_f0")
            .unwrap();
        build_wrappers::w_store(&self.ir.builder, f0, i_cur.into());
        let f1 = self
            .ir
            .builder
            .build_struct_gep(tup_ty, tp, 1, "en_f1")
            .unwrap();
        build_wrappers::w_store(&self.ir.builder, f1, v.into());
        let i_next =
            build_wrappers::w_int_add(&self.ir.builder, i_cur, i64_ty.const_int(1, false), "en_in");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i_next.into());
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(exit_bb);
        let out = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "en_out");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 0, "en_ol")
                .unwrap(),
            len.into(),
        );
        let dst_i8 = build_wrappers::w_pointer_cast(&self.ir.builder, dst_raw, ptr_ty, "en_di8");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 1, "en_op")
                .unwrap(),
            dst_i8.into(),
        );
        Some(build_wrappers::w_load(
            &self.ir.builder,
            slice_ty.into(),
            out,
            "en_res",
        ))
    }

    /// arr_chunk(&a, n) — [i64] → [[i64]] in chunks of n (last shorter). n<=0 →
    /// exit(101). Outer = ceil(len/n) slice structs; each chunk mallocs its own
    /// i64 buffer + copies its range. Nested allocation. Pure IR + malloc.
    fn emit_arr_i64_chunk(
        &mut self,
        slice_val: BasicValueEnum<'ctx>,
        n: inkwell::values::IntValue<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
        let one = i64_ty.const_int(1, false);
        let eight = i64_ty.const_int(8, false);

        let src_alloca = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "ck_s");
        build_wrappers::w_store(&self.ir.builder, src_alloca, slice_val);
        let len = build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 0, "ck_lp")
                .unwrap(),
            "ck_len",
        )
        .into_int_value();
        let src_raw = build_wrappers::w_load(
            &self.ir.builder,
            ptr_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 1, "ck_dp")
                .unwrap(),
            "ck_dat",
        )
        .into_pointer_value();
        let src = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            src_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "ck_si",
        );

        // n <= 0 → panic(101) with the interpreter's message, which interpolates
        // the value: "arr_chunk: chunk size must be positive, got <n>". Use the
        // i64-appending panic helper (was a bare exit(101) with no message).
        let bad_bb = self.ir.context.append_basic_block(fn_val, "ck.bad");
        let ok_bb = self.ir.context.append_basic_block(fn_val, "ck.ok");
        let npos = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SGT,
            n,
            i64_ty.const_zero(),
            "ck_np",
        );
        build_wrappers::w_cond_br(&self.ir.builder, npos, ok_bb, bad_bb);
        self.ir.builder.position_at_end(bad_bb);
        let ck_msg = "arr_chunk: chunk size must be positive, got ";
        if let Some(panic_fn) = self.ir.module.get_function("__axon_msg_panic_i64") {
            let g = build_wrappers::w_global_string_ptr(&self.ir.builder, ck_msg, "ck_bad_msg");
            let mlen = i64_ty.const_int(ck_msg.len() as u64, false);
            build_wrappers::w_call(
                &self.ir.builder,
                panic_fn,
                &[g.into(), mlen.into(), n.into()],
                "",
            );
        } else if let Some(exit_fn) = self.ir.module.get_function("exit") {
            let code = self.ir.context.i32_type().const_int(101, false);
            build_wrappers::w_call(&self.ir.builder, exit_fn, &[code.into()], "");
        }
        self.ir.builder.build_unreachable().unwrap();
        self.ir.builder.position_at_end(ok_bb);

        // outer count = ceil(len / n) = (len + n - 1) / n.
        let lpn = build_wrappers::w_int_add(&self.ir.builder, len, n, "ck_lpn");
        let lpnm1 = build_wrappers::w_int_sub(&self.ir.builder, lpn, one, "ck_lpnm1");
        let ocount = self
            .ir
            .builder
            .build_int_signed_div(lpnm1, n, "ck_oc")
            .unwrap();
        // malloc outer = ocount * 16 (slice structs).
        let sixteen = i64_ty.const_int(16, false);
        let obytes = build_wrappers::w_int_mul(&self.ir.builder, ocount, sixteen, "ck_obytes");
        let outer_raw = self.emit_malloc(obytes, "ck_outer");
        let outer = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            outer_raw,
            slice_ty.get_context().ptr_type(AddressSpace::default()),
            "ck_od",
        );

        // for c in 0..ocount: start = c*n; clen = min(n, len-start); malloc
        // clen*8; copy src[start..start+clen]; outer[c] = {clen, buf}.
        let cs = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "ck_c");
        build_wrappers::w_store(&self.ir.builder, cs, i64_ty.const_zero().into());
        let oc = self.ir.context.append_basic_block(fn_val, "ck.oc");
        let ob = self.ir.context.append_basic_block(fn_val, "ck.ob");
        let oe = self.ir.context.append_basic_block(fn_val, "ck.oe");
        build_wrappers::w_br(&self.ir.builder, oc);
        self.ir.builder.position_at_end(oc);
        let cc =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), cs, "ck_cc").into_int_value();
        let og = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            cc,
            ocount,
            "ck_og",
        );
        build_wrappers::w_cond_br(&self.ir.builder, og, ob, oe);
        self.ir.builder.position_at_end(ob);
        let start = build_wrappers::w_int_mul(&self.ir.builder, cc, n, "ck_start");
        let rem = build_wrappers::w_int_sub(&self.ir.builder, len, start, "ck_rem");
        let n_le_rem = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            n,
            rem,
            "ck_nlr",
        );
        let clen = self
            .ir
            .builder
            .build_select(n_le_rem, n, rem, "ck_clen")
            .unwrap()
            .into_int_value();
        let cbytes = build_wrappers::w_int_mul(&self.ir.builder, clen, eight, "ck_cbytes");
        let cbuf_raw = self.emit_malloc(cbytes, "ck_cbuf");
        let cbuf = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            cbuf_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "ck_cb",
        );
        // inner copy j in 0..clen: cbuf[j] = src[start+j].
        let js = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "ck_j");
        build_wrappers::w_store(&self.ir.builder, js, i64_ty.const_zero().into());
        let jc = self.ir.context.append_basic_block(fn_val, "ck.jc");
        let jb = self.ir.context.append_basic_block(fn_val, "ck.jb");
        let je = self.ir.context.append_basic_block(fn_val, "ck.je");
        build_wrappers::w_br(&self.ir.builder, jc);
        self.ir.builder.position_at_end(jc);
        let jcur =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), js, "ck_jcur").into_int_value();
        let jg = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            jcur,
            clen,
            "ck_jg",
        );
        build_wrappers::w_cond_br(&self.ir.builder, jg, jb, je);
        self.ir.builder.position_at_end(jb);
        let sidx = build_wrappers::w_int_add(&self.ir.builder, start, jcur, "ck_sidx");
        let sp = unsafe {
            self.ir
                .builder
                .build_gep(i64_ty, src, &[sidx], "ck_sp")
                .unwrap()
        };
        let sv = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), sp, "ck_sv");
        let cp = unsafe {
            self.ir
                .builder
                .build_gep(i64_ty, cbuf, &[jcur], "ck_cp")
                .unwrap()
        };
        build_wrappers::w_store(&self.ir.builder, cp, sv);
        let jn = build_wrappers::w_int_add(&self.ir.builder, jcur, one, "ck_jn");
        build_wrappers::w_store(&self.ir.builder, js, jn.into());
        build_wrappers::w_br(&self.ir.builder, jc);
        self.ir.builder.position_at_end(je);
        // outer[c] = { clen, cbuf as i8* }.
        let op = unsafe {
            self.ir
                .builder
                .build_gep(slice_ty, outer, &[cc], "ck_op")
                .unwrap()
        };
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, op, 0, "ck_olp")
                .unwrap(),
            clen.into(),
        );
        let cbuf_i8 = build_wrappers::w_pointer_cast(&self.ir.builder, cbuf_raw, ptr_ty, "ck_cbi8");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, op, 1, "ck_odp")
                .unwrap(),
            cbuf_i8.into(),
        );
        let cn = build_wrappers::w_int_add(&self.ir.builder, cc, one, "ck_cn");
        build_wrappers::w_store(&self.ir.builder, cs, cn.into());
        build_wrappers::w_br(&self.ir.builder, oc);
        self.ir.builder.position_at_end(oe);

        let out = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "ck_out");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 0, "ck_ol2")
                .unwrap(),
            ocount.into(),
        );
        let outer_i8 =
            build_wrappers::w_pointer_cast(&self.ir.builder, outer_raw, ptr_ty, "ck_oi8");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 1, "ck_op2")
                .unwrap(),
            outer_i8.into(),
        );
        Some(build_wrappers::w_load(
            &self.ir.builder,
            slice_ty.into(),
            out,
            "ck_res",
        ))
    }

    /// arr_flatten(&a) — [[i64]] → [i64]. The outer slice's elements are
    /// `{i64 len, i8* ptr}` slice structs (16-byte stride). Two passes: sum all
    /// inner lengths → total; malloc total*8; copy each inner slice's i64s into
    /// the destination, advancing a write cursor. Pure IR + malloc.
    fn emit_arr_i64_flatten(
        &mut self,
        slice_val: BasicValueEnum<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);

        // Unpack outer slice: len = #inner slices, data → array of slice structs.
        let o_alloca = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "ft_o");
        build_wrappers::w_store(&self.ir.builder, o_alloca, slice_val);
        let olen = build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, o_alloca, 0, "ft_olp")
                .unwrap(),
            "ft_olen",
        )
        .into_int_value();
        let odata_raw = build_wrappers::w_load(
            &self.ir.builder,
            ptr_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, o_alloca, 1, "ft_odp")
                .unwrap(),
            "ft_odat",
        )
        .into_pointer_value();
        // Outer data as a pointer to slice structs (16-byte stride).
        let odata = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            odata_raw,
            slice_ty.get_context().ptr_type(AddressSpace::default()),
            "ft_od",
        );

        // Pass 1: total = Σ inner_len.
        let total_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "ft_total");
        build_wrappers::w_store(&self.ir.builder, total_slot, i64_ty.const_zero().into());
        let p1i = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "ft_p1i");
        build_wrappers::w_store(&self.ir.builder, p1i, i64_ty.const_zero().into());
        let c1 = self.ir.context.append_basic_block(fn_val, "ft.c1");
        let b1 = self.ir.context.append_basic_block(fn_val, "ft.b1");
        let e1 = self.ir.context.append_basic_block(fn_val, "ft.e1");
        build_wrappers::w_br(&self.ir.builder, c1);
        self.ir.builder.position_at_end(c1);
        let i1 =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), p1i, "ft_i1").into_int_value();
        let g1 = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i1,
            olen,
            "ft_g1",
        );
        build_wrappers::w_cond_br(&self.ir.builder, g1, b1, e1);
        self.ir.builder.position_at_end(b1);
        let inner_p = unsafe {
            self.ir
                .builder
                .build_gep(slice_ty, odata, &[i1], "ft_ip")
                .unwrap()
        };
        let il = build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, inner_p, 0, "ft_ilp")
                .unwrap(),
            "ft_il",
        )
        .into_int_value();
        let cur_t = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), total_slot, "ft_ct")
            .into_int_value();
        let nt = build_wrappers::w_int_add(&self.ir.builder, cur_t, il, "ft_nt");
        build_wrappers::w_store(&self.ir.builder, total_slot, nt.into());
        let n1 =
            build_wrappers::w_int_add(&self.ir.builder, i1, i64_ty.const_int(1, false), "ft_n1");
        build_wrappers::w_store(&self.ir.builder, p1i, n1.into());
        build_wrappers::w_br(&self.ir.builder, c1);
        self.ir.builder.position_at_end(e1);
        let total = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), total_slot, "ft_totf")
            .into_int_value();

        // malloc total*8.
        let eight = i64_ty.const_int(8, false);
        let bytes = build_wrappers::w_int_mul(&self.ir.builder, total, eight, "ft_bytes");
        let dst_raw = self.emit_malloc(bytes, "ft_dst");
        let dst = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            dst_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "ft_di",
        );

        // Pass 2: copy, with a write cursor `w`.
        let w_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "ft_w");
        build_wrappers::w_store(&self.ir.builder, w_slot, i64_ty.const_zero().into());
        let p2i = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "ft_p2i");
        build_wrappers::w_store(&self.ir.builder, p2i, i64_ty.const_zero().into());
        let c2 = self.ir.context.append_basic_block(fn_val, "ft.c2");
        let b2 = self.ir.context.append_basic_block(fn_val, "ft.b2");
        let e2 = self.ir.context.append_basic_block(fn_val, "ft.e2");
        build_wrappers::w_br(&self.ir.builder, c2);
        self.ir.builder.position_at_end(c2);
        let i2 =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), p2i, "ft_i2").into_int_value();
        let g2 = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i2,
            olen,
            "ft_g2",
        );
        build_wrappers::w_cond_br(&self.ir.builder, g2, b2, e2);
        self.ir.builder.position_at_end(b2);
        // Inner slice i2: len + data ptr.
        let inp = unsafe {
            self.ir
                .builder
                .build_gep(slice_ty, odata, &[i2], "ft_inp")
                .unwrap()
        };
        let inlen = build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, inp, 0, "ft_inlp")
                .unwrap(),
            "ft_inlen",
        )
        .into_int_value();
        let indat_raw = build_wrappers::w_load(
            &self.ir.builder,
            ptr_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, inp, 1, "ft_indp")
                .unwrap(),
            "ft_indat",
        )
        .into_pointer_value();
        let indat = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            indat_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "ft_ind",
        );
        // Inner copy loop j in 0..inlen: dst[w]=inner[j]; w++.
        let js = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "ft_j");
        build_wrappers::w_store(&self.ir.builder, js, i64_ty.const_zero().into());
        let jc = self.ir.context.append_basic_block(fn_val, "ft.jc");
        let jb = self.ir.context.append_basic_block(fn_val, "ft.jb");
        let je = self.ir.context.append_basic_block(fn_val, "ft.je");
        build_wrappers::w_br(&self.ir.builder, jc);
        self.ir.builder.position_at_end(jc);
        let jcur =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), js, "ft_jc").into_int_value();
        let jg = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            jcur,
            inlen,
            "ft_jg",
        );
        build_wrappers::w_cond_br(&self.ir.builder, jg, jb, je);
        self.ir.builder.position_at_end(jb);
        let sp = unsafe {
            self.ir
                .builder
                .build_gep(i64_ty, indat, &[jcur], "ft_sp")
                .unwrap()
        };
        let sv = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), sp, "ft_sv");
        let wcur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), w_slot, "ft_wc")
            .into_int_value();
        let dp = unsafe {
            self.ir
                .builder
                .build_gep(i64_ty, dst, &[wcur], "ft_dp2")
                .unwrap()
        };
        build_wrappers::w_store(&self.ir.builder, dp, sv);
        let wn =
            build_wrappers::w_int_add(&self.ir.builder, wcur, i64_ty.const_int(1, false), "ft_wn");
        build_wrappers::w_store(&self.ir.builder, w_slot, wn.into());
        let jn =
            build_wrappers::w_int_add(&self.ir.builder, jcur, i64_ty.const_int(1, false), "ft_jn");
        build_wrappers::w_store(&self.ir.builder, js, jn.into());
        build_wrappers::w_br(&self.ir.builder, jc);
        self.ir.builder.position_at_end(je);
        let n2 =
            build_wrappers::w_int_add(&self.ir.builder, i2, i64_ty.const_int(1, false), "ft_n2");
        build_wrappers::w_store(&self.ir.builder, p2i, n2.into());
        build_wrappers::w_br(&self.ir.builder, c2);
        self.ir.builder.position_at_end(e2);

        let out = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "ft_out");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 0, "ft_ol")
                .unwrap(),
            total.into(),
        );
        let dst_i8 = build_wrappers::w_pointer_cast(&self.ir.builder, dst_raw, ptr_ty, "ft_di8");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 1, "ft_op")
                .unwrap(),
            dst_i8.into(),
        );
        Some(build_wrappers::w_load(
            &self.ir.builder,
            slice_ty.into(),
            out,
            "ft_res",
        ))
    }

    /// arr_zip(a, b) → [(a[i], b[i])] for i in 0..min(len_a, len_b). Result is
    /// a slice of {i64, i64} tuples (16-byte stride). Pure IR + malloc.
    fn emit_arr_i64_zip(
        &mut self,
        a_slice: BasicValueEnum<'ctx>,
        b_slice: BasicValueEnum<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
        let tup_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), i64_ty.into()], false);

        let unpack = |slf: &mut Self, sv: BasicValueEnum<'ctx>, tag: &str| {
            let al = build_wrappers::w_alloca(&slf.ir.builder, slice_ty.into(), tag);
            build_wrappers::w_store(&slf.ir.builder, al, sv);
            let l = build_wrappers::w_load(
                &slf.ir.builder,
                i64_ty.into(),
                slf.ir
                    .builder
                    .build_struct_gep(slice_ty, al, 0, "zp_lp")
                    .unwrap(),
                "zp_l",
            )
            .into_int_value();
            let d = build_wrappers::w_load(
                &slf.ir.builder,
                ptr_ty.into(),
                slf.ir
                    .builder
                    .build_struct_gep(slice_ty, al, 1, "zp_dp")
                    .unwrap(),
                "zp_d",
            )
            .into_pointer_value();
            let di = build_wrappers::w_pointer_cast(
                &slf.ir.builder,
                d,
                i64_ty.get_context().ptr_type(AddressSpace::default()),
                "zp_di",
            );
            (l, di)
        };
        let (a_len, a_data) = unpack(self, a_slice, "zp_a");
        let (b_len, b_data) = unpack(self, b_slice, "zp_b");
        let a_le = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            a_len,
            b_len,
            "zp_alt",
        );
        let n = self
            .ir
            .builder
            .build_select(a_le, a_len, b_len, "zp_n")
            .unwrap()
            .into_int_value();

        let sixteen = i64_ty.const_int(16, false);
        let total = build_wrappers::w_int_mul(&self.ir.builder, n, sixteen, "zp_bytes");
        let dst_raw = self.emit_malloc(total, "zp_dst");
        let dst = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            dst_raw,
            tup_ty.get_context().ptr_type(AddressSpace::default()),
            "zp_dt",
        );

        let idx_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "zp_i");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i64_ty.const_zero().into());
        let cond_bb = self.ir.context.append_basic_block(fn_val, "zp.cond");
        let body_bb = self.ir.context.append_basic_block(fn_val, "zp.body");
        let exit_bb = self.ir.context.append_basic_block(fn_val, "zp.exit");
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(cond_bb);
        let i_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), idx_slot, "zp_ic")
            .into_int_value();
        let go = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i_cur,
            n,
            "zp_go",
        );
        build_wrappers::w_cond_br(&self.ir.builder, go, body_bb, exit_bb);

        self.ir.builder.position_at_end(body_bb);
        let ap = unsafe {
            self.ir
                .builder
                .build_gep(i64_ty, a_data, &[i_cur], "zp_ap")
                .unwrap()
        };
        let av =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), ap, "zp_av").into_int_value();
        let bp = unsafe {
            self.ir
                .builder
                .build_gep(i64_ty, b_data, &[i_cur], "zp_bp")
                .unwrap()
        };
        let bv =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), bp, "zp_bv").into_int_value();
        let tp = unsafe {
            self.ir
                .builder
                .build_gep(tup_ty, dst, &[i_cur], "zp_tp")
                .unwrap()
        };
        let f0 = self
            .ir
            .builder
            .build_struct_gep(tup_ty, tp, 0, "zp_f0")
            .unwrap();
        build_wrappers::w_store(&self.ir.builder, f0, av.into());
        let f1 = self
            .ir
            .builder
            .build_struct_gep(tup_ty, tp, 1, "zp_f1")
            .unwrap();
        build_wrappers::w_store(&self.ir.builder, f1, bv.into());
        let i_next =
            build_wrappers::w_int_add(&self.ir.builder, i_cur, i64_ty.const_int(1, false), "zp_in");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i_next.into());
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(exit_bb);
        let out = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "zp_out");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 0, "zp_ol")
                .unwrap(),
            n.into(),
        );
        let dst_i8 = build_wrappers::w_pointer_cast(&self.ir.builder, dst_raw, ptr_ty, "zp_di8");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 1, "zp_op")
                .unwrap(),
            dst_i8.into(),
        );
        Some(build_wrappers::w_load(
            &self.ir.builder,
            slice_ty.into(),
            out,
            "zp_res",
        ))
    }

    /// arr_find(&a, pred) → Option<i64>: first element where the predicate
    /// lambda returns truthy (Some), else None. Loops the whole slice tracking
    /// a found-flag + found-value (no short-circuit — observably identical for
    /// pure predicates), then builds the Option via emit_option.
    fn emit_arr_i64_find(
        &mut self,
        slice_val: BasicValueEnum<'ctx>,
        lam: inkwell::values::StructValue<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);

        let fn_raw = build_wrappers::w_extract_value(&self.ir.builder, lam, 0, "fd2_fn")
            .into_pointer_value();
        let env_ptr = build_wrappers::w_extract_value(&self.ir.builder, lam, 1, "fd2_env")
            .into_pointer_value();
        let fn_ptr = build_wrappers::w_pointer_cast(&self.ir.builder, fn_raw, ptr_ty, "fd2_fp");
        let indirect_ty = i64_ty.fn_type(&[ptr_ty.into(), i64_ty.into()], false);

        let src_alloca = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "fd2_s");
        build_wrappers::w_store(&self.ir.builder, src_alloca, slice_val);
        let len = build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 0, "fd2_lp")
                .unwrap(),
            "fd2_len",
        )
        .into_int_value();
        let src_raw = build_wrappers::w_load(
            &self.ir.builder,
            ptr_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 1, "fd2_dp")
                .unwrap(),
            "fd2_dat",
        )
        .into_pointer_value();
        let src = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            src_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "fd2_si",
        );

        // found flag (0/1) + found value. Keep the FIRST match: only update when
        // not-yet-found AND predicate true.
        let found_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "fd2_f");
        build_wrappers::w_store(&self.ir.builder, found_slot, i64_ty.const_zero().into());
        let val_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "fd2_v");
        build_wrappers::w_store(&self.ir.builder, val_slot, i64_ty.const_zero().into());
        let idx_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "fd2_i");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i64_ty.const_zero().into());

        let cond_bb = self.ir.context.append_basic_block(fn_val, "fd2.cond");
        let body_bb = self.ir.context.append_basic_block(fn_val, "fd2.body");
        let exit_bb = self.ir.context.append_basic_block(fn_val, "fd2.exit");
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(cond_bb);
        let i_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), idx_slot, "fd2_ic")
            .into_int_value();
        let go = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i_cur,
            len,
            "fd2_go",
        );
        build_wrappers::w_cond_br(&self.ir.builder, go, body_bb, exit_bb);

        self.ir.builder.position_at_end(body_bb);
        let ep = unsafe {
            self.ir
                .builder
                .build_gep(i64_ty, src, &[i_cur], "fd2_ep")
                .unwrap()
        };
        let elem =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), ep, "fd2_e").into_int_value();
        let r = self
            .ir
            .builder
            .build_indirect_call(
                indirect_ty,
                fn_ptr,
                &[env_ptr.into(), elem.into()],
                "fd2_call",
            )
            .unwrap()
            .try_as_basic_value()
            .basic()?
            .into_int_value();
        let truthy = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::NE,
            r,
            i64_ty.const_zero(),
            "fd2_t",
        );
        let cur_found =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), found_slot, "fd2_cf")
                .into_int_value();
        let not_found = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::EQ,
            cur_found,
            i64_ty.const_zero(),
            "fd2_nf",
        );
        // take = truthy && not-yet-found
        let take = build_wrappers::w_and(&self.ir.builder, truthy, not_found, "fd2_take");
        // val = take ? elem : val ; found = take ? 1 : found
        let cur_val = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), val_slot, "fd2_cv")
            .into_int_value();
        let nval = self
            .ir
            .builder
            .build_select(take, elem, cur_val, "fd2_nv")
            .unwrap()
            .into_int_value();
        build_wrappers::w_store(&self.ir.builder, val_slot, nval.into());
        let take64 = build_wrappers::w_int_z_extend(&self.ir.builder, take, i64_ty, "fd2_t64");
        let nfound = build_wrappers::w_or(&self.ir.builder, cur_found, take64, "fd2_nfound");
        build_wrappers::w_store(&self.ir.builder, found_slot, nfound.into());
        let i_next = build_wrappers::w_int_add(
            &self.ir.builder,
            i_cur,
            i64_ty.const_int(1, false),
            "fd2_in",
        );
        build_wrappers::w_store(&self.ir.builder, idx_slot, i_next.into());
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        // exit: build Some(val) if found, else None — via a select on the
        // Option struct (both branches built, select picks).
        self.ir.builder.position_at_end(exit_bb);
        let found = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), found_slot, "fd2_ff")
            .into_int_value();
        let val = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), val_slot, "fd2_fv");
        let found_i1 = self
            .ir
            .builder
            .build_int_truncate(found, self.ir.context.bool_type(), "fd2_fi1")
            .unwrap();
        let some_v = self.emit_option(Some(val), &Type::I64);
        let none_v = self.emit_option(None, &Type::I64);
        let chosen = self
            .ir
            .builder
            .build_select(found_i1, some_v, none_v, "fd2_opt")
            .unwrap();
        Some(chosen)
    }

    /// arr_unique(&a) — keep the FIRST occurrence of each i64 value. Mallocs a
    /// len-sized buffer; for each src element, linearly scan the already-written
    /// `cnt` entries; if absent, append. O(n²). Result length = cnt.
    fn emit_arr_i64_unique(
        &mut self,
        slice_val: BasicValueEnum<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
        let one = i64_ty.const_int(1, false);

        let src_alloca = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "uq_s");
        build_wrappers::w_store(&self.ir.builder, src_alloca, slice_val);
        let len = build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 0, "uq_lp")
                .unwrap(),
            "uq_len",
        )
        .into_int_value();
        let src_raw = build_wrappers::w_load(
            &self.ir.builder,
            ptr_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 1, "uq_dp")
                .unwrap(),
            "uq_dat",
        )
        .into_pointer_value();
        let src = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            src_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "uq_si",
        );

        let eight = i64_ty.const_int(8, false);
        let total = build_wrappers::w_int_mul(&self.ir.builder, len, eight, "uq_bytes");
        let dst_raw = self.emit_malloc(total, "uq_dst");
        let dst = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            dst_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "uq_di",
        );
        let cnt_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "uq_cnt");
        build_wrappers::w_store(&self.ir.builder, cnt_slot, i64_ty.const_zero().into());

        // Outer i in 0..len.
        let i_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "uq_i");
        build_wrappers::w_store(&self.ir.builder, i_slot, i64_ty.const_zero().into());
        let o_cond = self.ir.context.append_basic_block(fn_val, "uq.ocond");
        let o_body = self.ir.context.append_basic_block(fn_val, "uq.obody");
        let o_exit = self.ir.context.append_basic_block(fn_val, "uq.oexit");
        build_wrappers::w_br(&self.ir.builder, o_cond);
        self.ir.builder.position_at_end(o_cond);
        let i_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), i_slot, "uq_ic")
            .into_int_value();
        let o_go = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i_cur,
            len,
            "uq_og",
        );
        build_wrappers::w_cond_br(&self.ir.builder, o_go, o_body, o_exit);

        self.ir.builder.position_at_end(o_body);
        let xp = unsafe {
            self.ir
                .builder
                .build_gep(i64_ty, src, &[i_cur], "uq_xp")
                .unwrap()
        };
        let x =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), xp, "uq_x").into_int_value();
        let cnt = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), cnt_slot, "uq_c")
            .into_int_value();
        // Inner scan j in 0..cnt: found = any(dst[j] == x). Use a found-slot.
        let found_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "uq_f");
        build_wrappers::w_store(&self.ir.builder, found_slot, i64_ty.const_zero().into());
        let j_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "uq_j");
        build_wrappers::w_store(&self.ir.builder, j_slot, i64_ty.const_zero().into());
        let s_cond = self.ir.context.append_basic_block(fn_val, "uq.scond");
        let s_body = self.ir.context.append_basic_block(fn_val, "uq.sbody");
        let s_exit = self.ir.context.append_basic_block(fn_val, "uq.sexit");
        build_wrappers::w_br(&self.ir.builder, s_cond);
        self.ir.builder.position_at_end(s_cond);
        let j_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), j_slot, "uq_jc")
            .into_int_value();
        let s_go = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            j_cur,
            cnt,
            "uq_sg",
        );
        build_wrappers::w_cond_br(&self.ir.builder, s_go, s_body, s_exit);
        self.ir.builder.position_at_end(s_body);
        let djp = unsafe {
            self.ir
                .builder
                .build_gep(i64_ty, dst, &[j_cur], "uq_djp")
                .unwrap()
        };
        let dj =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), djp, "uq_dj").into_int_value();
        let eq = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::EQ,
            dj,
            x,
            "uq_eq",
        );
        let eq64 = build_wrappers::w_int_z_extend(&self.ir.builder, eq, i64_ty, "uq_eq64");
        let cur_f = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), found_slot, "uq_cf")
            .into_int_value();
        let nf = build_wrappers::w_or(&self.ir.builder, cur_f, eq64, "uq_nf");
        build_wrappers::w_store(&self.ir.builder, found_slot, nf.into());
        let j_next = build_wrappers::w_int_add(&self.ir.builder, j_cur, one, "uq_jn");
        build_wrappers::w_store(&self.ir.builder, j_slot, j_next.into());
        build_wrappers::w_br(&self.ir.builder, s_cond);
        // After scan: if !found → dst[cnt] = x; cnt++.
        self.ir.builder.position_at_end(s_exit);
        let found = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), found_slot, "uq_ff")
            .into_int_value();
        let is_new = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::EQ,
            found,
            i64_ty.const_zero(),
            "uq_new",
        );
        let app_bb = self.ir.context.append_basic_block(fn_val, "uq.app");
        let skip_bb = self.ir.context.append_basic_block(fn_val, "uq.skip");
        build_wrappers::w_cond_br(&self.ir.builder, is_new, app_bb, skip_bb);
        self.ir.builder.position_at_end(app_bb);
        let wp = unsafe {
            self.ir
                .builder
                .build_gep(i64_ty, dst, &[cnt], "uq_wp")
                .unwrap()
        };
        build_wrappers::w_store(&self.ir.builder, wp, x.into());
        let cnt2 = build_wrappers::w_int_add(&self.ir.builder, cnt, one, "uq_c2");
        build_wrappers::w_store(&self.ir.builder, cnt_slot, cnt2.into());
        build_wrappers::w_br(&self.ir.builder, skip_bb);
        self.ir.builder.position_at_end(skip_bb);
        let i_next = build_wrappers::w_int_add(&self.ir.builder, i_cur, one, "uq_in");
        build_wrappers::w_store(&self.ir.builder, i_slot, i_next.into());
        build_wrappers::w_br(&self.ir.builder, o_cond);

        self.ir.builder.position_at_end(o_exit);
        let final_cnt = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), cnt_slot, "uq_fc")
            .into_int_value();
        let out = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "uq_out");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 0, "uq_ol")
                .unwrap(),
            final_cnt.into(),
        );
        let dst_i8 = build_wrappers::w_pointer_cast(&self.ir.builder, dst_raw, ptr_ty, "uq_di8");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 1, "uq_op")
                .unwrap(),
            dst_i8.into(),
        );
        Some(build_wrappers::w_load(
            &self.ir.builder,
            slice_ty.into(),
            out,
            "uq_res",
        ))
    }

    /// Build a fresh i64 slice `{i64 len, i8* data}` of length `count`, filling
    /// each slot via `fill(self, dst_i64_ptr, index)`. Shared backend for the
    /// constructor builtins. `count` must be ≥ 0 (callers clamp); `builtin`
    /// names the caller in an allocation-refusal panic.
    fn emit_arr_i64_build(
        &mut self,
        builtin: &str,
        count: inkwell::values::IntValue<'ctx>,
        fn_val: FunctionValue<'ctx>,
        fill: impl FnMut(
            &mut Self,
            inkwell::values::PointerValue<'ctx>,
            inkwell::values::IntValue<'ctx>,
        ),
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        self.emit_arr_build_elem(builtin, i64_ty.into(), count, fn_val, fill)
    }

    /// native-parity NP-5: if `fail`, panic like the interpreter's
    /// `alloc_array_err` (`<builtin>: cannot allocate an array of <count>
    /// elements (...)`, exit 101) via `__axon_alloc_array_panic`; `kind` 0 is
    /// a byte size above `isize::MAX`, 1 a null `malloc`. Freestanding: the
    /// message trap. Leaves the builder in the not-failed block.
    fn emit_alloc_array_panic_if(
        &mut self,
        fail: inkwell::values::IntValue<'ctx>,
        builtin: &str,
        count: inkwell::values::IntValue<'ctx>,
        kind: u64,
        fn_val: FunctionValue<'ctx>,
    ) {
        let fail_bb = self.ir.context.append_basic_block(fn_val, "ab.nomem");
        let ok_bb = self.ir.context.append_basic_block(fn_val, "ab.mem");
        build_wrappers::w_cond_br(&self.ir.builder, fail, fail_bb, ok_bb);
        self.ir.builder.position_at_end(fail_bb);
        match self.ir.module.get_function("__axon_alloc_array_panic") {
            Some(panic_fn) if !self.freestanding => {
                let i64_ty = self.ir.context.i64_type();
                let g = build_wrappers::w_global_string_ptr(&self.ir.builder, builtin, "ab_name");
                let len = i64_ty.const_int(builtin.len() as u64, false);
                let kind = i64_ty.const_int(kind, false);
                build_wrappers::w_call(
                    &self.ir.builder,
                    panic_fn,
                    &[g.into(), len.into(), count.into(), kind.into()],
                    "",
                );
                build_wrappers::w_unreachable(&self.ir.builder);
            }
            _ => self.emit_msg_panic(&format!("{builtin}: cannot allocate an array")),
        }
        self.ir.builder.position_at_end(ok_bb);
    }

    /// Same as `emit_arr_i64_build` for an arbitrary element type: `dp` points
    /// at element `i` with the stride the READ path (`emit_index`, which GEPs
    /// on the semantic element type) uses, so bool arrays are 1 byte/element.
    fn emit_arr_build_elem(
        &mut self,
        builtin: &str,
        elem_ty: BasicTypeEnum<'ctx>,
        count: inkwell::values::IntValue<'ctx>,
        fn_val: FunctionValue<'ctx>,
        mut fill: impl FnMut(
            &mut Self,
            inkwell::values::PointerValue<'ctx>,
            inkwell::values::IntValue<'ctx>,
        ),
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
        let elem_size = elem_ty.size_of()?;
        // native-parity NP-5: a byte size above the target's isize::MAX is
        // the interpreter's capacity-overflow refusal (the multiply below
        // used to wrap, and `malloc` got a wrong size).
        let isize_max = if self.target_is_wasm {
            i32::MAX as u64
        } else {
            i64::MAX as u64
        };
        let max_count = self
            .ir
            .builder
            .build_int_unsigned_div(i64_ty.const_int(isize_max, false), elem_size, "ab_maxn")
            .unwrap();
        let too_big = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::UGT,
            count,
            max_count,
            "ab_big",
        );
        self.emit_alloc_array_panic_if(too_big, builtin, count, 0, fn_val);
        // #301/#302: past the guard above `count <=u isize::MAX/elem_size`, so
        // it is a non-negative i64 and the stored `len` field is too. Say so
        // once; LLVM carries it to every later `len` reload (bounds checks,
        // `i < len` loop tests).
        if self.opt_level != crate::codegen::OptLevel::O0 {
            self.emit_assume_nonneg(count);
        }
        let total = build_wrappers::w_int_mul(&self.ir.builder, count, elem_size, "ab_bytes");
        let dst_raw = self.emit_malloc(total, "ab_dst");
        // native-parity NP-5: a refused allocation (null, for a nonzero size)
        // is the interpreter's allocator refusal, not a SIGSEGV on the first
        // store (reported as "stack overflow").
        let is_null = self.ir.builder.build_is_null(dst_raw, "ab_null").unwrap();
        let nonzero = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::NE,
            total,
            i64_ty.const_zero(),
            "ab_nz",
        );
        let refused = self
            .ir
            .builder
            .build_and(is_null, nonzero, "ab_refused")
            .unwrap();
        self.emit_alloc_array_panic_if(refused, builtin, count, 1, fn_val);
        let dst = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            dst_raw,
            self.ir.context.ptr_type(AddressSpace::default()),
            "ab_di",
        );

        let idx_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "ab_i");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i64_ty.const_zero().into());
        let cond_bb = self.ir.context.append_basic_block(fn_val, "ab.cond");
        let body_bb = self.ir.context.append_basic_block(fn_val, "ab.body");
        let exit_bb = self.ir.context.append_basic_block(fn_val, "ab.exit");
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(cond_bb);
        let i_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), idx_slot, "ab_ic")
            .into_int_value();
        let go = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i_cur,
            count,
            "ab_go",
        );
        build_wrappers::w_cond_br(&self.ir.builder, go, body_bb, exit_bb);

        self.ir.builder.position_at_end(body_bb);
        let dp = unsafe {
            self.ir
                .builder
                .build_gep(elem_ty, dst, &[i_cur], "ab_dp")
                .unwrap()
        };
        fill(self, dp, i_cur);
        let i_next =
            build_wrappers::w_int_add(&self.ir.builder, i_cur, i64_ty.const_int(1, false), "ab_in");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i_next.into());
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(exit_bb);
        let out = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "ab_out");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 0, "ab_olen")
                .unwrap(),
            count.into(),
        );
        let dst_i8 = build_wrappers::w_pointer_cast(&self.ir.builder, dst_raw, ptr_ty, "ab_di8");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 1, "ab_optr")
                .unwrap(),
            dst_i8.into(),
        );
        Some(build_wrappers::w_load(
            &self.ir.builder,
            slice_ty.into(),
            out,
            "ab_res",
        ))
    }

    /// arr_range(start, end) → [start, start+1, …, end-1]. count = max(0,
    /// end-start); dst[i] = start + i.
    fn emit_arr_i64_range(
        &mut self,
        start: inkwell::values::IntValue<'ctx>,
        end: inkwell::values::IntValue<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        // native-parity NP-5: the span is `end > start`, and the count is the
        // wrapped difference read as unsigned (equal to the true difference
        // for every `end > start`, up to 2^64-1), like the interpreter's i128
        // length. Testing the wrapped difference `> 0` turned a span above
        // i64::MAX into `[]`.
        let raw = build_wrappers::w_int_sub(&self.ir.builder, end, start, "rg_raw");
        let pos = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SGT,
            end,
            start,
            "rg_pos",
        );
        let count = self
            .ir
            .builder
            .build_select(pos, raw, i64_ty.const_zero(), "rg_cnt")
            .unwrap()
            .into_int_value();
        self.emit_arr_i64_build("arr_range", count, fn_val, move |slf, dp, i| {
            let v = build_wrappers::w_int_add(&slf.ir.builder, start, i, "rg_v");
            build_wrappers::w_store(&slf.ir.builder, dp, v.into());
        })
    }

    /// arr_repeat(v, n) → [v; max(0,n)]. dst[i] = v.
    fn emit_arr_i64_repeat(
        &mut self,
        v: inkwell::values::IntValue<'ctx>,
        n: inkwell::values::IntValue<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let pos = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SGT,
            n,
            i64_ty.const_zero(),
            "rp_pos",
        );
        let count = self
            .ir
            .builder
            .build_select(pos, n, i64_ty.const_zero(), "rp_cnt")
            .unwrap()
            .into_int_value();
        // Preserve narrow integer element layouts (`bool` = i1, `u8`/`i8` = i8,
        // `u16`/`i16` = i16, `u32`/`i32` = i32) so `arr_repeat(0 as u8, n)` builds
        // a packed 1-byte `[u8]` matching `infer_expr_sem_type`; everything else
        // keeps the 8-byte i64 layout.
        let elem_ty: BasicTypeEnum<'ctx> = match v.get_type().get_bit_width() {
            1 | 8 | 16 | 32 => v.get_type().into(),
            _ => i64_ty.into(),
        };
        // A bool is stored as the byte it occupies: LLVM turns a loop of
        // `i8` stores of one value into `memset`, but not a loop of `i1`
        // stores (their bit width is not their store size), and sieve's
        // `arr_repeat(true, n)` then filled byte by byte (AX-76).
        // `i8` (`u8`/`i8`) already stores a byte, so LLVM turns it into `memset`.
        let stored: BasicValueEnum<'ctx> = if v.get_type().get_bit_width() == 1 {
            build_wrappers::w_int_z_extend(
                &self.ir.builder,
                v,
                self.ir.context.i8_type(),
                "rp_byte",
            )
            .into()
        } else {
            v.into()
        };
        self.emit_arr_build_elem("arr_repeat", elem_ty, count, fn_val, move |slf, dp, _i| {
            build_wrappers::w_store(&slf.ir.builder, dp, stored);
        })
    }

    /// `arr_repeat(v: f64, n: i64)` → native `[f64]` filled in a tight LLVM loop
    /// (zero O(N²) `arr_push` realloc overhead).
    pub(super) fn emit_arr_f64_repeat(
        &mut self,
        v: inkwell::values::FloatValue<'ctx>,
        n: inkwell::values::IntValue<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let pos = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SGT,
            n,
            i64_ty.const_zero(),
            "rpf_pos",
        );
        let count = self
            .ir
            .builder
            .build_select(pos, n, i64_ty.const_zero(), "rpf_cnt")
            .unwrap()
            .into_int_value();
        let elem_ty: BasicTypeEnum<'ctx> = v.get_type().into();
        let stored: BasicValueEnum<'ctx> = v.into();
        self.emit_arr_build_elem("arr_repeat", elem_ty, count, fn_val, move |slf, dp, _i| {
            build_wrappers::w_store(&slf.ir.builder, dp, stored);
        })
    }

    /// `a + b` on arrays of any element type with a layout → a fresh array
    /// holding `a`'s elements then `b`'s (interp: `(Add, Array(a), Array(b))`).
    /// Two memcpys into one malloc'd buffer. Elements that themselves own an
    /// array buffer are deep-cloned, so a later place write through the result
    /// cannot reach `a` or `b` (the interpreter's value semantics).
    pub(super) fn emit_arr_concat_any(
        &mut self,
        lhs: BasicValueEnum<'ctx>,
        rhs: BasicValueEnum<'ctx>,
        inner: &Type,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let (BasicValueEnum::StructValue(l), BasicValueEnum::StructValue(r)) = (lhs, rhs) else {
            return None;
        };
        let elem_size = self.llvm_type(inner)?.size_of()?;
        let i8_ty = self.ir.context.i8_type();
        let b = &self.ir.builder;
        let l_len = b
            .build_extract_value(l, 0, "acat_ll")
            .ok()?
            .into_int_value();
        let l_src = b
            .build_extract_value(l, 1, "acat_ls")
            .ok()?
            .into_pointer_value();
        let r_len = b
            .build_extract_value(r, 0, "acat_rl")
            .ok()?
            .into_int_value();
        let r_src = b
            .build_extract_value(r, 1, "acat_rs")
            .ok()?
            .into_pointer_value();
        let len = b.build_int_add(l_len, r_len, "acat_len").ok()?;
        let l_bytes = b.build_int_mul(l_len, elem_size, "acat_lb").ok()?;
        let r_bytes = b.build_int_mul(r_len, elem_size, "acat_rb").ok()?;
        let bytes = b.build_int_add(l_bytes, r_bytes, "acat_b").ok()?;
        let dst = self.emit_malloc(bytes, "acat_dst");
        let b = &self.ir.builder;
        b.build_memcpy(dst, 1, l_src, 1, l_bytes).ok()?;
        let dst_r = unsafe { b.build_gep(i8_ty, dst, &[l_bytes], "acat_dr").ok()? };
        b.build_memcpy(dst_r, 1, r_src, 1, r_bytes).ok()?;
        let out = b.build_insert_value(l, len, 0, "acat_o0").ok()?;
        let out = b.build_insert_value(out, dst, 1, "acat_o1").ok()?;
        let out: BasicValueEnum<'ctx> = out.into_struct_value().into();
        if self.type_needs_deep_clone(inner, 0) {
            // Shallow copies of `a`'s and `b`'s element headers share their
            // buffers; clone the result once so it owns every level.
            let slice_ty = Type::Slice(Box::new(inner.clone()));
            return Some(self.emit_clone_value(out, &slice_ty, fn_val));
        }
        Some(out)
    }

    /// `arr_push(a, x)` on an array of any element type with a layout → a
    /// fresh array holding `a`'s elements then `x` (interp: `arr_push` clones
    /// the input `Vec` and pushes). One malloc of `(len+1) * sizeof(elem)`, a
    /// memcpy of `a`'s elements, then `x` stored at index `len` with the same
    /// stride `emit_index` reads with. `a`'s elements that own an array buffer
    /// are deep-cloned, so a later place write through the result cannot
    /// reach `a` (the interpreter's value semantics); the caller hands in an
    /// `x` that already owns its buffer.
    fn emit_arr_push_any(
        &mut self,
        slice_val: BasicValueEnum<'ctx>,
        x: BasicValueEnum<'ctx>,
        inner: &Type,
        elem_ty: BasicTypeEnum<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let BasicValueEnum::StructValue(s) = slice_val else {
            return None;
        };
        let elem_size = elem_ty.size_of()?;
        let b = &self.ir.builder;
        let len = b
            .build_extract_value(s, 0, "apush_len")
            .ok()?
            .into_int_value();
        let src = b
            .build_extract_value(s, 1, "apush_src")
            .ok()?
            .into_pointer_value();
        let one = self.ir.context.i64_type().const_int(1, false);
        let new_len = b.build_int_add(len, one, "apush_nlen").ok()?;
        let old_bytes = b.build_int_mul(len, elem_size, "apush_ob").ok()?;
        let bytes = b.build_int_mul(new_len, elem_size, "apush_b").ok()?;
        let dst = self.emit_malloc(bytes, "apush_dst");
        self.ir
            .builder
            .build_memcpy(dst, 1, src, 1, old_bytes)
            .ok()?;
        self.emit_clone_elems_in_place(dst, len, inner, elem_ty, fn_val);
        let b = &self.ir.builder;
        let tail = unsafe { b.build_gep(elem_ty, dst, &[len], "apush_tail").ok()? };
        build_wrappers::w_store(b, tail, x);
        let out = b.build_insert_value(s, new_len, 0, "apush_o0").ok()?;
        let out = b.build_insert_value(out, dst, 1, "apush_o1").ok()?;
        Some(out.into_struct_value().into())
    }

    /// `arr_take(a, n)` / `arr_drop(a, n)` on an array of any element type
    /// with a layout → a fresh array of the leading `min(max(n,0), len)`
    /// elements (take) or the rest (drop), as in the interpreter. One malloc
    /// and one memcpy; elements owning an array buffer are deep-cloned.
    fn emit_arr_take_drop_any(
        &mut self,
        slice_val: BasicValueEnum<'ctx>,
        n: inkwell::values::IntValue<'ctx>,
        is_take: bool,
        inner: &Type,
        elem_ty: BasicTypeEnum<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let BasicValueEnum::StructValue(s) = slice_val else {
            return None;
        };
        let elem_size = elem_ty.size_of()?;
        let i8_ty = self.ir.context.i8_type();
        let zero = self.ir.context.i64_type().const_zero();
        let b = &self.ir.builder;
        let len = b
            .build_extract_value(s, 0, "atd_len")
            .ok()?
            .into_int_value();
        let src = b
            .build_extract_value(s, 1, "atd_src")
            .ok()?
            .into_pointer_value();
        let n = b
            .build_int_s_extend_or_bit_cast(n, zero.get_type(), "atd_n")
            .ok()?;
        // nc = max(0, min(n, len))
        let lt = b
            .build_int_compare(IntPredicate::SLT, n, len, "atd_lt")
            .ok()?;
        let n_min = b.build_select(lt, n, len, "atd_min").ok()?.into_int_value();
        let pos = b
            .build_int_compare(IntPredicate::SGT, n_min, zero, "atd_pos")
            .ok()?;
        let nc = b
            .build_select(pos, n_min, zero, "atd_nc")
            .ok()?
            .into_int_value();
        let (start, count) = if is_take {
            (zero, nc)
        } else {
            (nc, b.build_int_sub(len, nc, "atd_rest").ok()?)
        };
        let bytes = b.build_int_mul(count, elem_size, "atd_b").ok()?;
        let skip = b.build_int_mul(start, elem_size, "atd_skip").ok()?;
        let from = unsafe { b.build_gep(i8_ty, src, &[skip], "atd_from").ok()? };
        let dst = self.emit_malloc(bytes, "atd_dst");
        self.ir.builder.build_memcpy(dst, 1, from, 1, bytes).ok()?;
        self.emit_clone_elems_in_place(dst, count, inner, elem_ty, fn_val);
        let b = &self.ir.builder;
        let out = b.build_insert_value(s, count, 0, "atd_o0").ok()?;
        let out = b.build_insert_value(out, dst, 1, "atd_o1").ok()?;
        Some(out.into_struct_value().into())
    }

    /// `arr_reverse(a)` on an array of any element type with a layout → a
    /// fresh array with `dst[i] = src[len-1-i]`, stepping by the element
    /// layout; elements owning an array buffer are deep-cloned.
    fn emit_arr_reverse_any(
        &mut self,
        slice_val: BasicValueEnum<'ctx>,
        inner: &Type,
        elem_ty: BasicTypeEnum<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let BasicValueEnum::StructValue(s) = slice_val else {
            return None;
        };
        let elem_size = elem_ty.size_of()?;
        let i64_ty = self.ir.context.i64_type();
        let one = i64_ty.const_int(1, false);
        let b = &self.ir.builder;
        let len = b
            .build_extract_value(s, 0, "arv_len")
            .ok()?
            .into_int_value();
        let src = b
            .build_extract_value(s, 1, "arv_src")
            .ok()?
            .into_pointer_value();
        let bytes = b.build_int_mul(len, elem_size, "arv_b").ok()?;
        let dst = self.emit_malloc(bytes, "arv_dst");
        // for i in 0..len { dst[i] = src[len-1-i] }
        let pre = self.ir.builder.get_insert_block()?;
        let f = pre.get_parent().unwrap_or(fn_val);
        let hdr = self.ir.context.append_basic_block(f, "arv_hdr");
        let body = self.ir.context.append_basic_block(f, "arv_body");
        let exit = self.ir.context.append_basic_block(f, "arv_exit");
        let b = &self.ir.builder;
        b.build_unconditional_branch(hdr).ok()?;
        b.position_at_end(hdr);
        let i = b.build_phi(i64_ty, "arv_i").ok()?;
        i.add_incoming(&[(&i64_ty.const_zero(), pre)]);
        let iv = i.as_basic_value().into_int_value();
        let more = b
            .build_int_compare(IntPredicate::ULT, iv, len, "arv_more")
            .ok()?;
        b.build_conditional_branch(more, body, exit).ok()?;
        b.position_at_end(body);
        let last = b.build_int_sub(len, one, "arv_last").ok()?;
        let j = b.build_int_sub(last, iv, "arv_j").ok()?;
        let sp = unsafe { b.build_gep(elem_ty, src, &[j], "arv_sp").ok()? };
        let dp = unsafe { b.build_gep(elem_ty, dst, &[iv], "arv_dp").ok()? };
        let elem = build_wrappers::w_load(b, elem_ty, sp, "arv_elem");
        build_wrappers::w_store(b, dp, elem);
        let next = b.build_int_add(iv, one, "arv_next").ok()?;
        b.build_unconditional_branch(hdr).ok()?;
        i.add_incoming(&[(&next, body)]);
        b.position_at_end(exit);
        self.emit_clone_elems_in_place(dst, len, inner, elem_ty, fn_val);
        let b = &self.ir.builder;
        let out = b.build_insert_value(s, len, 0, "arv_o0").ok()?;
        let out = b.build_insert_value(out, dst, 1, "arv_o1").ok()?;
        Some(out.into_struct_value().into())
    }

    /// arr_std_f64(&a) → sample standard deviation. <2 elements → 0.0 (no
    /// spread). Two passes over the f64 slice: Σ → mean; Σ(x-mean)² → var/(n-1);
    /// sqrt. Pure IR + llvm.sqrt.f64 (native + wasm).
    fn emit_arr_f64_std(
        &mut self,
        slice_val: BasicValueEnum<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let f64_ty = self.ir.context.f64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);

        let s_alloca = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "sd_s");
        build_wrappers::w_store(&self.ir.builder, s_alloca, slice_val);
        let len = build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, s_alloca, 0, "sd_lp")
                .unwrap(),
            "sd_len",
        )
        .into_int_value();
        let data_raw = build_wrappers::w_load(
            &self.ir.builder,
            ptr_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, s_alloca, 1, "sd_dp")
                .unwrap(),
            "sd_dat",
        )
        .into_pointer_value();
        let data = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            data_raw,
            f64_ty.get_context().ptr_type(AddressSpace::default()),
            "sd_fd",
        );

        // <2 elements → return 0.0 immediately.
        let small_bb = self.ir.context.append_basic_block(fn_val, "sd.small");
        let ok_bb = self.ir.context.append_basic_block(fn_val, "sd.ok");
        let done_bb = self.ir.context.append_basic_block(fn_val, "sd.done");
        let result_slot = build_wrappers::w_alloca(&self.ir.builder, f64_ty.into(), "sd_res");
        let two = i64_ty.const_int(2, false);
        let lt2 = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            len,
            two,
            "sd_lt2",
        );
        build_wrappers::w_cond_br(&self.ir.builder, lt2, small_bb, ok_bb);
        self.ir.builder.position_at_end(small_bb);
        build_wrappers::w_store(
            &self.ir.builder,
            result_slot,
            f64_ty.const_float(0.0).into(),
        );
        build_wrappers::w_br(&self.ir.builder, done_bb);

        self.ir.builder.position_at_end(ok_bb);
        // helper to run a counted loop accumulating an f64 via a callback.
        let len_f = build_wrappers::w_signed_int_to_float(&self.ir.builder, len, f64_ty, "sd_lf");

        // Pass 1: sum.
        let sum_slot = build_wrappers::w_alloca(&self.ir.builder, f64_ty.into(), "sd_sum");
        build_wrappers::w_store(&self.ir.builder, sum_slot, f64_ty.const_float(0.0).into());
        let i1s = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "sd_i1");
        build_wrappers::w_store(&self.ir.builder, i1s, i64_ty.const_zero().into());
        let c1 = self.ir.context.append_basic_block(fn_val, "sd.c1");
        let b1 = self.ir.context.append_basic_block(fn_val, "sd.b1");
        let e1 = self.ir.context.append_basic_block(fn_val, "sd.e1");
        build_wrappers::w_br(&self.ir.builder, c1);
        self.ir.builder.position_at_end(c1);
        let i1c =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), i1s, "sd_i1c").into_int_value();
        let g1 = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i1c,
            len,
            "sd_g1",
        );
        build_wrappers::w_cond_br(&self.ir.builder, g1, b1, e1);
        self.ir.builder.position_at_end(b1);
        let p1 = unsafe {
            self.ir
                .builder
                .build_gep(f64_ty, data, &[i1c], "sd_p1")
                .unwrap()
        };
        let v1 =
            build_wrappers::w_load(&self.ir.builder, f64_ty.into(), p1, "sd_v1").into_float_value();
        let s1 = build_wrappers::w_load(&self.ir.builder, f64_ty.into(), sum_slot, "sd_s1")
            .into_float_value();
        let ns1 = build_wrappers::w_float_add(&self.ir.builder, s1, v1, "sd_ns1");
        build_wrappers::w_store(&self.ir.builder, sum_slot, ns1.into());
        let n1 =
            build_wrappers::w_int_add(&self.ir.builder, i1c, i64_ty.const_int(1, false), "sd_n1");
        build_wrappers::w_store(&self.ir.builder, i1s, n1.into());
        build_wrappers::w_br(&self.ir.builder, c1);
        self.ir.builder.position_at_end(e1);
        let sum = build_wrappers::w_load(&self.ir.builder, f64_ty.into(), sum_slot, "sd_sumf")
            .into_float_value();
        let mean = self
            .ir
            .builder
            .build_float_div(sum, len_f, "sd_mean")
            .unwrap();

        // Pass 2: Σ(x-mean)².
        let var_slot = build_wrappers::w_alloca(&self.ir.builder, f64_ty.into(), "sd_var");
        build_wrappers::w_store(&self.ir.builder, var_slot, f64_ty.const_float(0.0).into());
        let i2s = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "sd_i2");
        build_wrappers::w_store(&self.ir.builder, i2s, i64_ty.const_zero().into());
        let c2 = self.ir.context.append_basic_block(fn_val, "sd.c2");
        let b2 = self.ir.context.append_basic_block(fn_val, "sd.b2");
        let e2 = self.ir.context.append_basic_block(fn_val, "sd.e2");
        build_wrappers::w_br(&self.ir.builder, c2);
        self.ir.builder.position_at_end(c2);
        let i2c =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), i2s, "sd_i2c").into_int_value();
        let g2 = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i2c,
            len,
            "sd_g2",
        );
        build_wrappers::w_cond_br(&self.ir.builder, g2, b2, e2);
        self.ir.builder.position_at_end(b2);
        let p2 = unsafe {
            self.ir
                .builder
                .build_gep(f64_ty, data, &[i2c], "sd_p2")
                .unwrap()
        };
        let v2 =
            build_wrappers::w_load(&self.ir.builder, f64_ty.into(), p2, "sd_v2").into_float_value();
        let d = self.ir.builder.build_float_sub(v2, mean, "sd_d").unwrap();
        let dd = self.ir.builder.build_float_mul(d, d, "sd_dd").unwrap();
        let va = build_wrappers::w_load(&self.ir.builder, f64_ty.into(), var_slot, "sd_va")
            .into_float_value();
        let nva = build_wrappers::w_float_add(&self.ir.builder, va, dd, "sd_nva");
        build_wrappers::w_store(&self.ir.builder, var_slot, nva.into());
        let n2 =
            build_wrappers::w_int_add(&self.ir.builder, i2c, i64_ty.const_int(1, false), "sd_n2");
        build_wrappers::w_store(&self.ir.builder, i2s, n2.into());
        build_wrappers::w_br(&self.ir.builder, c2);
        self.ir.builder.position_at_end(e2);
        let var_acc = build_wrappers::w_load(&self.ir.builder, f64_ty.into(), var_slot, "sd_vaf")
            .into_float_value();
        // variance = var_acc / (len - 1); std = sqrt(variance).
        let lm1 =
            build_wrappers::w_int_sub(&self.ir.builder, len, i64_ty.const_int(1, false), "sd_lm1");
        let lm1_f = build_wrappers::w_signed_int_to_float(&self.ir.builder, lm1, f64_ty, "sd_lm1f");
        let variance = self
            .ir
            .builder
            .build_float_div(var_acc, lm1_f, "sd_variance")
            .unwrap();
        let sqrt_fn = self.ir.module.get_function("sqrt")?;
        let std = self
            .ir
            .builder
            .build_call(sqrt_fn, &[variance.into()], "sd_sqrt")
            .unwrap()
            .try_as_basic_value()
            .basic()?
            .into_float_value();
        build_wrappers::w_store(&self.ir.builder, result_slot, std.into());
        build_wrappers::w_br(&self.ir.builder, done_bb);

        self.ir.builder.position_at_end(done_bb);
        Some(build_wrappers::w_load(
            &self.ir.builder,
            f64_ty.into(),
            result_slot,
            "sd_final",
        ))
    }

    /// f64-element reductions over a slice `{i64 len, f64* data}` (Sum/Mean/
    /// Extreme). len/index stay i64; the element + accumulator are f64. Mean
    /// guards empty→0.0; Extreme panics (exit 101) on empty. Pure IR (native+wasm).
    fn emit_arr_f64_loop(
        &mut self,
        slice_val: BasicValueEnum<'ctx>,
        op: ArrReduceF64,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let f64_ty = self.ir.context.f64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);

        let s_alloca = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "af_s");
        build_wrappers::w_store(&self.ir.builder, s_alloca, slice_val);
        let len = build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, s_alloca, 0, "af_lp")
                .unwrap(),
            "af_len",
        )
        .into_int_value();
        let data_raw = build_wrappers::w_load(
            &self.ir.builder,
            ptr_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, s_alloca, 1, "af_dp")
                .unwrap(),
            "af_dat",
        )
        .into_pointer_value();
        let f64_data = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            data_raw,
            f64_ty.get_context().ptr_type(AddressSpace::default()),
            "af_fd",
        );

        // Extreme/ArgExtreme panic on empty (interp parity). Sum/Mean do not.
        if matches!(
            op,
            ArrReduceF64::Extreme { .. } | ArrReduceF64::ArgExtreme { .. }
        ) {
            let empty_bb = self.ir.context.append_basic_block(fn_val, "af.empty");
            let ne_bb = self.ir.context.append_basic_block(fn_val, "af.ne");
            let is_empty = build_wrappers::w_int_compare(
                &self.ir.builder,
                inkwell::IntPredicate::EQ,
                len,
                i64_ty.const_zero(),
                "af_e",
            );
            build_wrappers::w_cond_br(&self.ir.builder, is_empty, empty_bb, ne_bb);
            self.ir.builder.position_at_end(empty_bb);
            // Same message the interpreter prints (e.g. "arr_max_f64: array is
            // empty") via __axon_msg_panic — was a bare exit(101) with no text.
            let msg = match &op {
                ArrReduceF64::Extreme { is_max: true } => "arr_max_f64: array is empty",
                ArrReduceF64::Extreme { is_max: false } => "arr_min_f64: array is empty",
                ArrReduceF64::ArgExtreme { is_max: true } => "arr_argmax_f64: array is empty",
                ArrReduceF64::ArgExtreme { is_max: false } => "arr_argmin_f64: array is empty",
                _ => "array is empty",
            };
            if let Some(panic_fn) = self.ir.module.get_function("__axon_msg_panic") {
                let g = build_wrappers::w_global_string_ptr(&self.ir.builder, msg, "af_empty_msg");
                let mlen = i64_ty.const_int(msg.len() as u64, false);
                build_wrappers::w_call(&self.ir.builder, panic_fn, &[g.into(), mlen.into()], "");
            } else if let Some(exit_fn) = self.ir.module.get_function("exit") {
                let code = self.ir.context.i32_type().const_int(101, false);
                build_wrappers::w_call(&self.ir.builder, exit_fn, &[code.into()], "");
            }
            self.ir.builder.build_unreachable().unwrap();
            self.ir.builder.position_at_end(ne_bb);
        }

        // acc: Sum/Mean start 0.0. Extreme/ArgExtreme start at the FIRST ELEMENT
        // (xs[0] — `len>0` is guaranteed by the empty-check above), matching the
        // interpreter (`best = xs[0]`). A ±inf sentinel diverged on NaN: the
        // ordered OGT/OLT predicate is false when either operand is NaN, so an
        // all-NaN array never beat the sentinel and native returned ±inf where the
        // interp keeps NaN (arr_max_f64([NaN]) → interp NaN, native -inf). Seeding
        // with xs[0] makes the self-compare a no-op and NaN propagate identically.
        let acc_slot = build_wrappers::w_alloca(&self.ir.builder, f64_ty.into(), "af_acc");
        let init: inkwell::values::FloatValue = match &op {
            ArrReduceF64::Sum | ArrReduceF64::Mean => f64_ty.const_float(0.0),
            ArrReduceF64::Extreme { .. } | ArrReduceF64::ArgExtreme { .. } => {
                let p0 = unsafe {
                    self.ir
                        .builder
                        .build_gep(f64_ty, f64_data, &[i64_ty.const_zero()], "af_first")
                        .unwrap()
                };
                build_wrappers::w_load(&self.ir.builder, f64_ty.into(), p0, "af_first_v")
                    .into_float_value()
            }
        };
        build_wrappers::w_store(&self.ir.builder, acc_slot, init.into());
        let idx_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "af_i");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i64_ty.const_zero().into());
        // For argmax/argmin_f64: track the best element's INDEX.
        let best_idx_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "af_bidx");
        build_wrappers::w_store(&self.ir.builder, best_idx_slot, i64_ty.const_zero().into());

        let cond_bb = self.ir.context.append_basic_block(fn_val, "af.cond");
        let body_bb = self.ir.context.append_basic_block(fn_val, "af.body");
        let exit_bb = self.ir.context.append_basic_block(fn_val, "af.exit");
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(cond_bb);
        let i_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), idx_slot, "af_ic")
            .into_int_value();
        let go = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i_cur,
            len,
            "af_go",
        );
        build_wrappers::w_cond_br(&self.ir.builder, go, body_bb, exit_bb);

        self.ir.builder.position_at_end(body_bb);
        let ep = unsafe {
            self.ir
                .builder
                .build_gep(f64_ty, f64_data, &[i_cur], "af_ep")
                .unwrap()
        };
        let elem =
            build_wrappers::w_load(&self.ir.builder, f64_ty.into(), ep, "af_e").into_float_value();
        let acc = build_wrappers::w_load(&self.ir.builder, f64_ty.into(), acc_slot, "af_a")
            .into_float_value();
        let nacc = match &op {
            ArrReduceF64::Sum | ArrReduceF64::Mean => {
                build_wrappers::w_float_add(&self.ir.builder, acc, elem, "af_na")
            }
            ArrReduceF64::Extreme { is_max } => {
                let pred = if *is_max {
                    inkwell::FloatPredicate::OGT
                } else {
                    inkwell::FloatPredicate::OLT
                };
                let better =
                    build_wrappers::w_float_compare(&self.ir.builder, pred, elem, acc, "af_b");
                self.ir
                    .builder
                    .build_select(better, elem, acc, "af_pick")
                    .unwrap()
                    .into_float_value()
            }
            ArrReduceF64::ArgExtreme { is_max } => {
                let pred = if *is_max {
                    inkwell::FloatPredicate::OGT
                } else {
                    inkwell::FloatPredicate::OLT
                };
                let better =
                    build_wrappers::w_float_compare(&self.ir.builder, pred, elem, acc, "af_argb");
                let cur_best =
                    build_wrappers::w_load(&self.ir.builder, i64_ty.into(), best_idx_slot, "af_cb")
                        .into_int_value();
                let nbest = self
                    .ir
                    .builder
                    .build_select(better, i_cur, cur_best, "af_argidx")
                    .unwrap()
                    .into_int_value();
                build_wrappers::w_store(&self.ir.builder, best_idx_slot, nbest.into());
                self.ir
                    .builder
                    .build_select(better, elem, acc, "af_argval")
                    .unwrap()
                    .into_float_value()
            }
        };
        build_wrappers::w_store(&self.ir.builder, acc_slot, nacc.into());
        let i_next =
            build_wrappers::w_int_add(&self.ir.builder, i_cur, i64_ty.const_int(1, false), "af_in");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i_next.into());
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(exit_bb);
        let acc = build_wrappers::w_load(&self.ir.builder, f64_ty.into(), acc_slot, "af_res")
            .into_float_value();
        match op {
            ArrReduceF64::Sum | ArrReduceF64::Extreme { .. } => Some(acc.into()),
            ArrReduceF64::ArgExtreme { .. } => {
                let bidx = build_wrappers::w_load(
                    &self.ir.builder,
                    i64_ty.into(),
                    best_idx_slot,
                    "af_bres",
                )
                .into_int_value();
                Some(bidx.into())
            }
            ArrReduceF64::Mean => {
                // mean = len==0 ? 0.0 : acc / (f64)len.
                let is_empty = build_wrappers::w_int_compare(
                    &self.ir.builder,
                    inkwell::IntPredicate::EQ,
                    len,
                    i64_ty.const_zero(),
                    "af_me",
                );
                let len_f =
                    build_wrappers::w_signed_int_to_float(&self.ir.builder, len, f64_ty, "af_lf");
                let div = self
                    .ir
                    .builder
                    .build_float_div(acc, len_f, "af_mean")
                    .unwrap();
                let mean = self
                    .ir
                    .builder
                    .build_select(is_empty, f64_ty.const_float(0.0), div, "af_msel")
                    .unwrap();
                Some(mean)
            }
        }
    }

    /// arr_count_if / arr_all / arr_any — a predicate reduction over an i64
    /// slice. Per element calls the lambda `i64 fn(env, elem)` (predicate, i64-
    /// widened) and folds: Count sums the truthy count; All accumulates AND;
    /// Any accumulates OR. (A full loop — no short-circuit — is observably
    /// identical for pure predicates and keeps the IR simple.) Returns i64 for
    /// Count, i1 for All/Any.
    fn emit_arr_i64_pred(
        &mut self,
        slice_val: BasicValueEnum<'ctx>,
        lam: inkwell::values::StructValue<'ctx>,
        kind: PredReduce,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let i1_ty = self.ir.context.bool_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);

        let fn_raw =
            build_wrappers::w_extract_value(&self.ir.builder, lam, 0, "pr_fn").into_pointer_value();
        let env_ptr = build_wrappers::w_extract_value(&self.ir.builder, lam, 1, "pr_env")
            .into_pointer_value();
        let fn_ptr = build_wrappers::w_pointer_cast(&self.ir.builder, fn_raw, ptr_ty, "pr_fp");
        let indirect_ty = i64_ty.fn_type(&[ptr_ty.into(), i64_ty.into()], false);

        let src_alloca = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "pr_s");
        build_wrappers::w_store(&self.ir.builder, src_alloca, slice_val);
        let len = build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 0, "pr_lp")
                .unwrap(),
            "pr_len",
        )
        .into_int_value();
        let src_raw = build_wrappers::w_load(
            &self.ir.builder,
            ptr_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 1, "pr_dp")
                .unwrap(),
            "pr_dat",
        )
        .into_pointer_value();
        let src_i64 = build_wrappers::w_pointer_cast(
            &self.ir.builder,
            src_raw,
            i64_ty.get_context().ptr_type(AddressSpace::default()),
            "pr_si",
        );

        // acc: Count starts 0; All starts 1 (true); Any starts 0 (false).
        let acc_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "pr_acc");
        let init: u64 = match kind {
            PredReduce::Count | PredReduce::Any => 0,
            PredReduce::All => 1,
        };
        build_wrappers::w_store(
            &self.ir.builder,
            acc_slot,
            i64_ty.const_int(init, false).into(),
        );
        let idx_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "pr_i");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i64_ty.const_zero().into());

        let cond_bb = self.ir.context.append_basic_block(fn_val, "pr.cond");
        let body_bb = self.ir.context.append_basic_block(fn_val, "pr.body");
        let exit_bb = self.ir.context.append_basic_block(fn_val, "pr.exit");
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(cond_bb);
        let i_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), idx_slot, "pr_ic")
            .into_int_value();
        let go = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i_cur,
            len,
            "pr_go",
        );
        build_wrappers::w_cond_br(&self.ir.builder, go, body_bb, exit_bb);

        self.ir.builder.position_at_end(body_bb);
        let ep = unsafe {
            self.ir
                .builder
                .build_gep(i64_ty, src_i64, &[i_cur], "pr_ep")
                .unwrap()
        };
        let elem =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), ep, "pr_e").into_int_value();
        let r = self
            .ir
            .builder
            .build_indirect_call(
                indirect_ty,
                fn_ptr,
                &[env_ptr.into(), elem.into()],
                "pr_call",
            )
            .unwrap()
            .try_as_basic_value()
            .basic()?
            .into_int_value();
        // truthy = (r != 0) as i64 0/1.
        let truthy = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::NE,
            r,
            i64_ty.const_zero(),
            "pr_t",
        );
        let truthy64 = build_wrappers::w_int_z_extend(&self.ir.builder, truthy, i64_ty, "pr_t64");
        let acc = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), acc_slot, "pr_a")
            .into_int_value();
        let nacc = match kind {
            PredReduce::Count => {
                build_wrappers::w_int_add(&self.ir.builder, acc, truthy64, "pr_na")
            }
            PredReduce::All => build_wrappers::w_and(&self.ir.builder, acc, truthy64, "pr_na"),
            PredReduce::Any => build_wrappers::w_or(&self.ir.builder, acc, truthy64, "pr_na"),
        };
        build_wrappers::w_store(&self.ir.builder, acc_slot, nacc.into());
        let i_next =
            build_wrappers::w_int_add(&self.ir.builder, i_cur, i64_ty.const_int(1, false), "pr_in");
        build_wrappers::w_store(&self.ir.builder, idx_slot, i_next.into());
        build_wrappers::w_br(&self.ir.builder, cond_bb);

        self.ir.builder.position_at_end(exit_bb);
        let acc = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), acc_slot, "pr_res")
            .into_int_value();
        match kind {
            PredReduce::Count => Some(acc.into()),
            PredReduce::All | PredReduce::Any => {
                // acc is 0/1 → truncate to i1.
                let b = self
                    .ir
                    .builder
                    .build_int_truncate(acc, i1_ty, "pr_b")
                    .unwrap();
                Some(b.into())
            }
        }
    }

    /// arr_sort_by(&a, cmp) — stable bottom-up merge sort of an i64 slice using
    /// an i64-comparator lambda (cmp(x, y) < 0 ⇒ x before y). O(n log n)
    /// comparisons. Copies src into a fresh buffer, then merges runs of width
    /// 1, 2, 4, … ping-ponging with one scratch buffer. When merging, the right
    /// run's head `r` is taken before the left head `l` only if cmp(r, l) < 0,
    /// so equal elements keep input order — the same contract (and argument
    /// orientation: later element first) as the interpreter's merge sort.
    /// Pure IR + malloc (native AND wasm). The spare buffer is not freed:
    /// codegen never emits `free` (wasm's runtime `free` is a no-op).
    fn emit_arr_i64_sort_by(
        &mut self,
        slice_val: BasicValueEnum<'ctx>,
        lam: inkwell::values::StructValue<'ctx>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let i64_ptr_ty = i64_ty.get_context().ptr_type(AddressSpace::default());
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
        let one = i64_ty.const_int(1, false);
        let zero = i64_ty.const_zero();

        let fn_raw =
            build_wrappers::w_extract_value(&self.ir.builder, lam, 0, "so_fn").into_pointer_value();
        let env_ptr = build_wrappers::w_extract_value(&self.ir.builder, lam, 1, "so_env")
            .into_pointer_value();
        let fn_ptr = build_wrappers::w_pointer_cast(&self.ir.builder, fn_raw, ptr_ty, "so_fp");
        let indirect_ty = i64_ty.fn_type(&[ptr_ty.into(), i64_ty.into(), i64_ty.into()], false);

        // Unpack src.
        let src_alloca = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "so_s");
        build_wrappers::w_store(&self.ir.builder, src_alloca, slice_val);
        let len = build_wrappers::w_load(
            &self.ir.builder,
            i64_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 0, "so_lp")
                .unwrap(),
            "so_len",
        )
        .into_int_value();
        let src_raw = build_wrappers::w_load(
            &self.ir.builder,
            ptr_ty.into(),
            self.ir
                .builder
                .build_struct_gep(slice_ty, src_alloca, 1, "so_dp")
                .unwrap(),
            "so_dat",
        )
        .into_pointer_value();

        // Two len*8 buffers: `a` holds the current runs (seeded with a copy of
        // src), `b` receives the merged runs; swapped after every pass.
        let eight = i64_ty.const_int(8, false);
        let total = build_wrappers::w_int_mul(&self.ir.builder, len, eight, "so_bytes");
        let buf0 = self.emit_malloc(total, "so_buf0");
        let buf1 = self.emit_malloc(total, "so_buf1");
        let _ = self.ir.builder.build_memcpy(buf0, 1, src_raw, 1, total);
        let a_slot = build_wrappers::w_alloca(&self.ir.builder, ptr_ty.into(), "so_a");
        let b_slot = build_wrappers::w_alloca(&self.ir.builder, ptr_ty.into(), "so_b");
        build_wrappers::w_store(&self.ir.builder, a_slot, buf0.into());
        build_wrappers::w_store(&self.ir.builder, b_slot, buf1.into());
        let w_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "so_w");
        let lo_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "so_lo");
        let i_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "so_i");
        let j_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "so_j");
        let k_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "so_k");
        build_wrappers::w_store(&self.ir.builder, w_slot, one.into());

        let w_cond = self.ir.context.append_basic_block(fn_val, "so.wcond");
        let w_body = self.ir.context.append_basic_block(fn_val, "so.wbody");
        let l_cond = self.ir.context.append_basic_block(fn_val, "so.lcond");
        let l_body = self.ir.context.append_basic_block(fn_val, "so.lbody");
        let m_cond = self.ir.context.append_basic_block(fn_val, "so.mcond");
        let m_body = self.ir.context.append_basic_block(fn_val, "so.mbody");
        let m_chkj = self.ir.context.append_basic_block(fn_val, "so.mchkj");
        let m_cmp = self.ir.context.append_basic_block(fn_val, "so.mcmp");
        let take_l = self.ir.context.append_basic_block(fn_val, "so.takel");
        let take_r = self.ir.context.append_basic_block(fn_val, "so.taker");
        let l_next = self.ir.context.append_basic_block(fn_val, "so.lnext");
        let w_next = self.ir.context.append_basic_block(fn_val, "so.wnext");
        let done = self.ir.context.append_basic_block(fn_val, "so.done");
        build_wrappers::w_br(&self.ir.builder, w_cond);

        // while w < len
        self.ir.builder.position_at_end(w_cond);
        let w_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), w_slot, "so_wc")
            .into_int_value();
        let w_go = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            w_cur,
            len,
            "so_wg",
        );
        build_wrappers::w_cond_br(&self.ir.builder, w_go, w_body, done);

        self.ir.builder.position_at_end(w_body);
        build_wrappers::w_store(&self.ir.builder, lo_slot, zero.into());
        build_wrappers::w_br(&self.ir.builder, l_cond);

        // while lo < len: merge a[lo..mid] and a[mid..hi] into b[lo..hi].
        self.ir.builder.position_at_end(l_cond);
        let lo_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), lo_slot, "so_loc")
            .into_int_value();
        let l_go = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            lo_cur,
            len,
            "so_lg",
        );
        build_wrappers::w_cond_br(&self.ir.builder, l_go, l_body, w_next);

        self.ir.builder.position_at_end(l_body);
        let w_l = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), w_slot, "so_wl")
            .into_int_value();
        let clamp = |this: &Self, v: inkwell::values::IntValue<'ctx>, nm: &str| {
            let lt = build_wrappers::w_int_compare(
                &this.ir.builder,
                inkwell::IntPredicate::SLT,
                v,
                len,
                "so_clt",
            );
            this.ir
                .builder
                .build_select(lt, v, len, nm)
                .unwrap()
                .into_int_value()
        };
        let mid_raw = build_wrappers::w_int_add(&self.ir.builder, lo_cur, w_l, "so_midr");
        let mid = clamp(self, mid_raw, "so_mid");
        let hi_raw = build_wrappers::w_int_add(&self.ir.builder, mid, w_l, "so_hir");
        let hi = clamp(self, hi_raw, "so_hi");
        build_wrappers::w_store(&self.ir.builder, i_slot, lo_cur.into());
        build_wrappers::w_store(&self.ir.builder, j_slot, mid.into());
        build_wrappers::w_store(&self.ir.builder, k_slot, lo_cur.into());
        let a_cur = build_wrappers::w_load(&self.ir.builder, ptr_ty.into(), a_slot, "so_ac")
            .into_pointer_value();
        let b_cur = build_wrappers::w_load(&self.ir.builder, ptr_ty.into(), b_slot, "so_bc")
            .into_pointer_value();
        let a_i64 = build_wrappers::w_pointer_cast(&self.ir.builder, a_cur, i64_ptr_ty, "so_ai");
        let b_i64 = build_wrappers::w_pointer_cast(&self.ir.builder, b_cur, i64_ptr_ty, "so_bi");
        build_wrappers::w_br(&self.ir.builder, m_cond);

        // while k < hi
        self.ir.builder.position_at_end(m_cond);
        let k_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), k_slot, "so_kc")
            .into_int_value();
        let m_go = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            k_cur,
            hi,
            "so_mg",
        );
        build_wrappers::w_cond_br(&self.ir.builder, m_go, m_body, l_next);

        // Left exhausted → take right.
        self.ir.builder.position_at_end(m_body);
        let i_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), i_slot, "so_ic")
            .into_int_value();
        let i_ok = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            i_cur,
            mid,
            "so_iok",
        );
        build_wrappers::w_cond_br(&self.ir.builder, i_ok, m_chkj, take_r);

        // Right exhausted → take left.
        self.ir.builder.position_at_end(m_chkj);
        let j_cur = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), j_slot, "so_jc")
            .into_int_value();
        let j_ok = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            j_cur,
            hi,
            "so_jok",
        );
        build_wrappers::w_cond_br(&self.ir.builder, j_ok, m_cmp, take_l);

        // Both live: take right iff cmp(a[j], a[i]) < 0 (stability).
        self.ir.builder.position_at_end(m_cmp);
        let ai_p = unsafe {
            self.ir
                .builder
                .build_gep(i64_ty, a_i64, &[i_cur], "so_aip")
                .unwrap()
        };
        let ai =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), ai_p, "so_av").into_int_value();
        let aj_p = unsafe {
            self.ir
                .builder
                .build_gep(i64_ty, a_i64, &[j_cur], "so_ajp")
                .unwrap()
        };
        let aj =
            build_wrappers::w_load(&self.ir.builder, i64_ty.into(), aj_p, "so_bv").into_int_value();
        let cmp_r = self
            .ir
            .builder
            .build_indirect_call(
                indirect_ty,
                fn_ptr,
                &[env_ptr.into(), aj.into(), ai.into()],
                "so_cmp",
            )
            .unwrap()
            .try_as_basic_value()
            .basic()?
            .into_int_value();
        let neg = build_wrappers::w_int_compare(
            &self.ir.builder,
            inkwell::IntPredicate::SLT,
            cmp_r,
            zero,
            "so_neg",
        );
        build_wrappers::w_cond_br(&self.ir.builder, neg, take_r, take_l);

        // b[k] = a[idx]; idx++; k++.
        for (blk, slot, tag) in [(take_l, i_slot, "l"), (take_r, j_slot, "r")] {
            self.ir.builder.position_at_end(blk);
            let idx = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), slot, "so_tx")
                .into_int_value();
            let k = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), k_slot, "so_tk")
                .into_int_value();
            let from_p = unsafe {
                self.ir
                    .builder
                    .build_in_bounds_gep(i64_ty, a_i64, &[idx], &format!("so_f{tag}"))
                    .unwrap()
            };
            let v = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), from_p, "so_tv");
            let to_p = unsafe {
                self.ir
                    .builder
                    .build_in_bounds_gep(i64_ty, b_i64, &[k], &format!("so_t{tag}"))
                    .unwrap()
            };
            build_wrappers::w_store(&self.ir.builder, to_p, v);
            let idx2 = build_wrappers::w_int_add(&self.ir.builder, idx, one, "so_tx2");
            build_wrappers::w_store(&self.ir.builder, slot, idx2.into());
            let k2 = build_wrappers::w_int_add(&self.ir.builder, k, one, "so_tk2");
            build_wrappers::w_store(&self.ir.builder, k_slot, k2.into());
            build_wrappers::w_br(&self.ir.builder, m_cond);
        }

        // lo = hi (next run pair).
        self.ir.builder.position_at_end(l_next);
        build_wrappers::w_store(&self.ir.builder, lo_slot, hi.into());
        build_wrappers::w_br(&self.ir.builder, l_cond);

        // Swap a/b, w *= 2.
        self.ir.builder.position_at_end(w_next);
        let a_s = build_wrappers::w_load(&self.ir.builder, ptr_ty.into(), a_slot, "so_as");
        let b_s = build_wrappers::w_load(&self.ir.builder, ptr_ty.into(), b_slot, "so_bs");
        build_wrappers::w_store(&self.ir.builder, a_slot, b_s);
        build_wrappers::w_store(&self.ir.builder, b_slot, a_s);
        let w_n = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), w_slot, "so_wn")
            .into_int_value();
        let w2 = build_wrappers::w_int_add(&self.ir.builder, w_n, w_n, "so_w2");
        build_wrappers::w_store(&self.ir.builder, w_slot, w2.into());
        build_wrappers::w_br(&self.ir.builder, w_cond);

        // Result slice { len, a }.
        self.ir.builder.position_at_end(done);
        let res_ptr = build_wrappers::w_load(&self.ir.builder, ptr_ty.into(), a_slot, "so_rp");
        let out = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "so_out");
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 0, "so_olen")
                .unwrap(),
            len.into(),
        );
        build_wrappers::w_store(
            &self.ir.builder,
            self.ir
                .builder
                .build_struct_gep(slice_ty, out, 1, "so_optr")
                .unwrap(),
            res_ptr,
        );
        Some(build_wrappers::w_load(
            &self.ir.builder,
            slice_ty.into(),
            out,
            "so_res",
        ))
    }

    /// Auto-extracted from `emit_expr` (Phase 3 decomposition).
    pub(super) fn emit_field_access(
        &mut self,
        receiver: &ast::Expr,
        field: &str,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        // Layer-1 ASI: handle Uncertain<T> / Temporal<T> field access via
        // a direct GEP on the inferred struct shape (no named LLVM struct).
        let recv_ty = self.sem_type_of_expr(receiver);
        if let Some(Type::Uncertain(_)) | Some(Type::Temporal(_)) = recv_ty.clone() {
            let ty = recv_ty.unwrap();
            let idx_opt: Option<u32> = match (&ty, field) {
                (Type::Uncertain(_), "value") => Some(0),
                (Type::Uncertain(_), "confidence") => Some(1),
                (Type::Uncertain(_), "source_tag") => Some(2),
                (Type::Temporal(_), "value") => Some(0),
                (Type::Temporal(_), "confidence") => Some(1),
                (Type::Temporal(_), "horizon_ms") => Some(2),
                (Type::Temporal(_), "decay") => Some(3),
                (Type::Temporal(_), "valid_until_ms") => Some(4),
                _ => None,
            };
            if let (Some(idx), Some(BasicTypeEnum::StructType(struct_ty))) =
                (idx_opt, self.llvm_type(&ty))
            {
                let recv_val = self.emit_expr(receiver, fn_val)?;
                let recv_alloca =
                    build_wrappers::w_alloca(&self.ir.builder, struct_ty.into(), "asi_recv_tmp");
                build_wrappers::w_store(&self.ir.builder, recv_alloca, recv_val);
                let fptr = self
                    .ir
                    .builder
                    .build_struct_gep(struct_ty, recv_alloca, idx, field)
                    .unwrap();
                if let Some(fty) = struct_ty.get_field_type_at_index(idx) {
                    let fval = build_wrappers::w_load(&self.ir.builder, fty, fptr, field);
                    return Some(fval);
                }
            }
        }

        // Determine the struct name from the receiver's semantic type.
        // Handle both bare Ident receivers and chained FieldAccess receivers.
        let struct_name = self.sem_type_of_expr(receiver).and_then(|ty| {
            if let Type::Struct(sn) = ty {
                Some(sn)
            } else {
                None
            }
        });

        if let Some(sname) = struct_name {
            if let (Some(struct_ty), Some(field_names)) = (
                self.ir.module.get_struct_type(&sname),
                self.struct_fields.get(&sname).cloned(),
            ) {
                if let Some(idx) = field_names.iter().position(|n| n == field) {
                    let recv_val = self.emit_expr(receiver, fn_val)?;
                    let recv_alloca =
                        build_wrappers::w_alloca(&self.ir.builder, struct_ty.into(), "recv_tmp");
                    build_wrappers::w_store(&self.ir.builder, recv_alloca, recv_val);
                    let fptr = self
                        .ir
                        .builder
                        .build_struct_gep(struct_ty, recv_alloca, idx as u32, field)
                        .unwrap();
                    if let Some(field_ty) = struct_ty.get_field_type_at_index(idx as u32) {
                        let fval = build_wrappers::w_load(&self.ir.builder, field_ty, fptr, field);
                        return Some(fval);
                    }
                }
            }
        }
        // ── Tuple field access ───────────────────────────────────────────
        // For FieldAccess on a tuple, sem_type_of_expr returns None (it falls
        // through to infer_expr_sem_type). We need to get the type from the
        // base identifier in local_types.
        let tuple_ty = self.sem_type_of_expr(receiver).or_else(|| {
            // For chained field access like `t.0.1`, the receiver is a FieldAccess;
            // walk down to the base Ident and look it up.
            let mut base = receiver;
            loop {
                base = match base {
                    ast::Expr::FieldAccess { receiver, .. } => receiver.as_ref(),
                    _ => break,
                };
            }
            match base {
                ast::Expr::Ident(name) => self.local_types.get(name).cloned(),
                _ => None,
            }
        });
        if let Some(Type::Tuple(_elts)) = tuple_ty {
            if let Ok(field_idx) = field.parse::<u32>() {
                let recv_val = self.emit_expr(receiver, fn_val)?;
                // Tuple values are anonymous struct types stored on the stack
                // via alloca.  GEP + load to extract field N.
                let struct_ty = match recv_val {
                    BasicValueEnum::StructValue(s) => s.get_type(),
                    _ => return None,
                };
                let recv_alloca =
                    build_wrappers::w_alloca(&self.ir.builder, struct_ty.into(), "tup_recv_tmp");
                build_wrappers::w_store(&self.ir.builder, recv_alloca, recv_val);
                let fptr = self
                    .ir
                    .builder
                    .build_struct_gep(struct_ty, recv_alloca, field_idx, field)
                    .unwrap();
                if let Some(field_ty) = struct_ty.get_field_type_at_index(field_idx) {
                    let fval = build_wrappers::w_load(&self.ir.builder, field_ty, fptr, field);
                    return Some(fval);
                }
            }
        }
        // Fallback: emit receiver for side-effects only.
        let _ = self.emit_expr(receiver, fn_val);
        None
    }

    /// Emit a tuple literal as an anonymous LLVM struct value.
    fn emit_tuple_lit(
        &mut self,
        elems: &[ast::Expr],
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let elem_vals: Vec<BasicValueEnum<'ctx>> = elems
            .iter()
            .map(|e| self.emit_expr_owned(e, fn_val, CopySink::Always))
            .collect::<Option<_>>()?;

        // Build the struct type from the element LLVM types.
        let elem_types: Vec<BasicTypeEnum<'ctx>> = elem_vals.iter().map(|v| v.get_type()).collect();
        let struct_ty = self.ir.context.struct_type(&elem_types, false);

        // Allocate stack slot, store each field, load back for callers to use.
        let alloca = build_wrappers::w_alloca(&self.ir.builder, struct_ty.into(), "tup_lit");
        for (i, elem_val) in elem_vals.iter().enumerate() {
            let fptr = self
                .ir
                .builder
                .build_struct_gep(struct_ty, alloca, i as u32, "tup_elem")
                .unwrap();
            self.ir.builder.build_store(fptr, *elem_val).unwrap();
        }
        let loaded = self
            .ir
            .builder
            .build_load(struct_ty, alloca, "tup_copy")
            .unwrap();
        Some(loaded)
    }

    /// Auto-extracted from `emit_expr` (Phase 3 decomposition).
    pub(super) fn emit_struct_lit(
        &mut self,
        name: &str,
        fields: &[(String, ast::Expr)],
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        if name.contains("::") {
            // Enum variant construction: "EnumName::VariantName"
            let mut parts = name.splitn(2, "::");
            let enum_name = parts.next().unwrap().to_string();
            let variant_name = parts.next().unwrap().to_string();

            // Look up variant info.
            let variants = self.enum_variants.get(&enum_name).cloned()?;
            let (tag_int, field_layout) = variants
                .iter()
                .find(|(vn, _, _)| vn == &variant_name)
                .map(|(_, tag, fs)| (*tag, fs.clone()))?;

            // Look up the LLVM struct type for the enum.
            let struct_name = format!("{enum_name}_enum");
            let enum_struct_ty = self.ir.module.get_struct_type(&struct_name)?;

            // Alloca for the enum struct { i32, [N x i8] }.
            let alloca =
                build_wrappers::w_alloca(&self.ir.builder, enum_struct_ty.into(), &struct_name);

            // Store tag (field 0).
            let i32_ty = self.ir.context.i32_type();
            let tag_ptr = self
                .ir
                .builder
                .build_struct_gep(enum_struct_ty, alloca, 0, "tagptr")
                .unwrap();
            self.ir
                .builder
                .build_store(tag_ptr, i32_ty.const_int(tag_int as u64, false))
                .unwrap();

            // Store each field into the payload (field 1) at its laid-out
            // offset, found by NAME: a literal may list fields in any order
            // (`P::Pt { s: "hi", x: 7 }`), and indexing the declared layout by
            // the literal's position stored `s` into `x`'s slot.
            if !fields.is_empty() {
                let pay_ptr = self
                    .ir
                    .builder
                    .build_struct_gep(enum_struct_ty, alloca, 1, "payptr")
                    .unwrap();
                for (fname, fexpr) in fields {
                    let Some(slot) = field_layout.iter().find(|f| &f.name == fname) else {
                        self.refuse_unlowered(&format!("payload field `{fname}` of `{name}`"));
                        continue;
                    };
                    // Same declared-type context and narrow-int coercion as a
                    // struct-literal field (below), so the value is built in
                    // the slot's own layout.
                    let saved_oi = self.current_option_inner.clone();
                    let saved_rt = self.current_result_types.clone();
                    match &slot.ty {
                        Type::Option(inner) => self.current_option_inner = Some((**inner).clone()),
                        Type::Result(ok, err) => {
                            self.current_result_types = Some(((**ok).clone(), (**err).clone()))
                        }
                        _ => {}
                    }
                    let emitted = self.emit_expr_owned(fexpr, fn_val, CopySink::Always);
                    self.current_option_inner = saved_oi;
                    self.current_result_types = saved_rt;
                    let Some(fval) = emitted else {
                        self.refuse_unlowered(&format!(
                            "payload field `{fname}` of an enum variant"
                        ));
                        continue;
                    };
                    let fval = self.coerce_to_fixed_width(fval, &slot.ty);
                    // The slot holds exactly `llvm_type(slot.ty)`, which is what
                    // a match binding loads back. A value of another layout
                    // would overrun the slot or be read back as garbage.
                    if self.llvm_type(&slot.ty) != Some(fval.get_type()) {
                        self.refuse_unlowered(&format!(
                            "payload field `{fname}` of `{name}` (its value's layout differs \
                             from the field's declared type)"
                        ));
                        continue;
                    }
                    // checker-soundness-2 CS2-7: a refined variant field is
                    // checked at construction, as a struct field is (exit 6).
                    if self.struct_field_refines.contains_key(name) {
                        self.emit_refine_variant_field_check(
                            name,
                            fname,
                            fval,
                            slot.ty.clone(),
                            fn_val,
                        );
                    }
                    if self.store_enum_field(pay_ptr, slot, fval).is_none() {
                        self.refuse_unlowered(&format!("payload field `{fname}` of `{name}`"));
                    }
                }
            }

            let val = build_wrappers::w_load(&self.ir.builder, enum_struct_ty.into(), alloca, name);
            Some(val)
        } else {
            // Regular struct literal.
            let struct_ty = self.ir.module.get_struct_type(name)?;
            let field_names = self.struct_fields.get(name).cloned().unwrap_or_default();
            let field_sem_types = self
                .struct_field_sem_types
                .get(name)
                .cloned()
                .unwrap_or_default();
            let alloca = build_wrappers::w_alloca(&self.ir.builder, struct_ty.into(), name);
            for (fname, fexpr) in fields {
                // `unwrap_or(0)` mapped an UNKNOWN field name to index 0 and
                // let the GEP below `unwrap()`-panic on it (`Err(GEPIndex)`),
                // naming neither the struct nor the file. Two ways to get here:
                // a genuinely misspelled field, or — the shipped case — a
                // struct `declare_types` already REFUSED (E0910, un-lowerable
                // field type), whose body is still opaque with no fields at
                // all. Emission continues after a refusal by design (so one
                // build reports every problem), so this site has to tolerate a
                // struct that was never given a layout.
                let Some(idx) = field_names
                    .iter()
                    .position(|n| n == fname)
                    .map(|i| i as u32)
                else {
                    let msg = format!(
                        "codegen error [E0910]: struct `{name}` has no field `{fname}` that \
                         native codegen can lay out (an earlier E0910 on this struct explains \
                         why). The interpreter supports it; run under `axon run`."
                    );
                    self.record_error(msg);
                    return None;
                };
                // Set the Option/Result context from the field's DECLARED type so
                // a sum-type field initializer (`Box { r: Err("x") }`) builds the
                // field's full canonical layout, not a value-only `{i1,ptr}` that
                // mismatches the struct's `{i1,[16 x i8]}` field slot.
                let saved_oi = self.current_option_inner.clone();
                let saved_rt = self.current_result_types.clone();
                match field_sem_types.get(idx as usize) {
                    Some(Type::Option(inner)) => {
                        self.current_option_inner = Some((**inner).clone())
                    }
                    Some(Type::Result(ok, err)) => {
                        self.current_result_types = Some(((**ok).clone(), (**err).clone()))
                    }
                    _ => {}
                }
                let emitted = self.emit_expr_owned(fexpr, fn_val, CopySink::Always);
                self.current_option_inner = saved_oi;
                self.current_result_types = saved_rt;
                if let Some(fval) = emitted {
                    // R19 Slice C coerces a fixed-width `let` binding's i64
                    // literal down to its declared narrow width (above), but
                    // never covered THIS sibling site — a struct-literal
                    // field. Without it, `store i64 <val>, ptr <fptr>` writes
                    // 8 bytes at a GEP offset the layout only reserved 1/2/4
                    // bytes for (a `@[packed]` struct has no padding to
                    // absorb the overrun), silently corrupting the following
                    // field(s) or overrunning the alloca entirely. Found
                    // while wiring `fn_addr`/`as uN` into an IDT-entry-style
                    // struct — pre-existing since Slice 3 (@[repr(C)]), not
                    // introduced here; every literal-valued narrow field in
                    // hello_kernel_slice3.ax's GdtEntry hit the same bug.
                    let fval = if let Some(field_ty) = field_sem_types.get(idx as usize) {
                        self.coerce_to_fixed_width(fval, field_ty)
                    } else {
                        fval
                    };
                    let fptr = self
                        .ir
                        .builder
                        .build_struct_gep(struct_ty, alloca, idx, fname)
                        .unwrap();
                    build_wrappers::w_store(&self.ir.builder, fptr, fval);
                } else {
                    self.refuse_unlowered(&format!(
                        "the value of field `{fname}` of a struct literal"
                    ));
                }
            }
            // Phase 5: refinement obligations at construction — per-field
            // refinements and the whole-struct `where` predicate — checked on the
            // assembled struct before it's loaded out. The codegen dual of the
            // interp StructLit checks; exits 6 on violation (I-2).
            self.emit_refine_struct_checks(
                name,
                alloca,
                struct_ty,
                &field_names,
                &field_sem_types,
                fn_val,
            );
            let val = build_wrappers::w_load(&self.ir.builder, struct_ty.into(), alloca, name);
            Some(val)
        }
    }

    /// Auto-extracted from `emit_expr` (Phase 3 decomposition).
    pub(super) fn emit_array_lit(
        &mut self,
        elems: &[ast::Expr],
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        if elems.is_empty() {
            // Return a zero-length slice struct.
            let i64_ty = self.ir.context.i64_type();
            let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
            let slice_ty = self
                .ir
                .context
                .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
            let zero = i64_ty.const_zero();
            let null = ptr_ty.const_null();
            let agg = slice_ty.const_named_struct(&[zero.into(), null.into()]);
            return Some(agg.into());
        }

        // Emit each element. An element that fails to emit must SINK the whole
        // literal: pushing only the successes built a SHORTER array than the
        // source asked for, so `[10, <unlowerable>, 30]` became a 2-element
        // array and `len` answered 2. Today every failing sub-expression also
        // pushes a codegen error (which aborts the build), so this is belt and
        // braces — but the guard has to live here, because the day one doesn't,
        // the symptom is a wrong answer rather than a refusal.
        let mut vals: Vec<BasicValueEnum<'ctx>> = Vec::with_capacity(elems.len());
        for e in elems {
            vals.push(self.emit_expr_owned(e, fn_val, CopySink::Always)?);
        }
        if vals.is_empty() {
            return None;
        }

        let elem_ty = vals[0].get_type();
        let n = vals.len() as u32;

        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        // AX-12: a site the escape analysis proved frame-local with a single
        // live value (`escape.rs`, spec/runtime.md §3) gets a fixed entry-block
        // slot that every evaluation of this emission reuses - nothing to free,
        // RSS stays flat in loops. Every other literal keeps a heap buffer,
        // because its value may outlive the frame or the site's next evaluation.
        let raw_ptr = if self.stack_array_sites.contains(&(elems.as_ptr() as usize))
            && super::escape::fits_stack_slot(elem_ty, n)
        {
            build_wrappers::w_alloca(&self.ir.builder, elem_ty.array_type(n).into(), "arrlit")
        } else {
            // Element size: use the type's REAL ABI size via LLVM `size_of()`, not a
            // hardcoded guess. The old code used 8 bytes for ANY struct, which
            // under-allocated an array of enums (`{i32 tag, [N x i8]}`, often 16-24
            // bytes): the GEP stores then wrote past the buffer → heap corruption
            // (`malloc(): corrupted top size`, BUG_HUNT #42). `size_of()` returns an
            // i64 LLVM constant that is exact for every element type (int/float/
            // struct/array/ptr), so `n * size_of` is the correct malloc size and
            // matches the GEP stride below.
            let elem_size = elem_ty
                .size_of()
                .unwrap_or_else(|| i64_ty.const_int(8, false));
            let n_val = i64_ty.const_int(n as u64, false);
            let total_bytes =
                build_wrappers::w_int_mul(&self.ir.builder, elem_size, n_val, "arrbytes");
            // R7: target-aware malloc (i32 size on wasm32, i64 on native).
            self.emit_malloc(total_bytes, "arrdata")
        };
        // Cast to typed element pointer for GEP.
        let elem_ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        let elem_data_ptr = self
            .ir
            .builder
            .build_pointer_cast(raw_ptr, elem_ptr_ty, "arrelemptr")
            .unwrap();
        for (idx, v) in vals.iter().enumerate() {
            let idx_val = i64_ty.const_int(idx as u64, false);
            let gep = unsafe {
                self.ir
                    .builder
                    .build_gep(elem_ty, elem_data_ptr, &[idx_val], "arrelem")
                    .unwrap()
            };
            build_wrappers::w_store(&self.ir.builder, gep, *v);
        }

        // Build slice struct { len, ptr }.
        let slice_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
        let len_val = i64_ty.const_int(n as u64, false);
        // Cast malloc ptr to opaque i8* for the slice data field.
        let data_ptr = self
            .ir
            .builder
            .build_pointer_cast(raw_ptr, ptr_ty, "sliceptr")
            .unwrap();
        let slice_alloca = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "slice");
        // Store len.
        let len_ptr = self
            .ir
            .builder
            .build_struct_gep(slice_ty, slice_alloca, 0, "lenptr")
            .unwrap();
        build_wrappers::w_store(&self.ir.builder, len_ptr, len_val.into());
        // Store data ptr.
        let data_field_ptr = self
            .ir
            .builder
            .build_struct_gep(slice_ty, slice_alloca, 1, "dataptr")
            .unwrap();
        build_wrappers::w_store(&self.ir.builder, data_field_ptr, data_ptr.into());
        let slice_val = self
            .ir
            .builder
            .build_load(slice_ty, slice_alloca, "sliceval")
            .unwrap();
        Some(slice_val)
    }

    /// Auto-extracted from `emit_expr` (Phase 3 decomposition).
    pub(super) fn emit_return(
        &mut self,
        maybe_val: &Option<Box<ast::Expr>>,
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        match maybe_val {
            std::option::Option::Some(e) => {
                // A bare local is the fn's own array (params are snapshotted at
                // entry); a place INTO a param/struct must not leak the shared buffer.
                let returned = if self.yields_mut_param(e) {
                    // AX-08: a `&mut` param shares the CALLER's buffer; the
                    // returned value must be a copy, as in the interpreter.
                    let ret_ty = fn_val
                        .get_name()
                        .to_str()
                        .ok()
                        .and_then(|n| self.fn_return_types.get(n).cloned());
                    let v = self.emit_expr(e, fn_val);
                    match (v, ret_ty) {
                        (Some(v), Some(t)) => Some(self.emit_clone_value(v, &t, fn_val)),
                        (v, _) => v,
                    }
                } else if matches!(**e, ast::Expr::Ident(_)) {
                    self.emit_expr(e, fn_val)
                } else {
                    self.emit_expr_owned(e, fn_val, CopySink::Always)
                };
                if let Some(v) = returned {
                    self.log_return_if_adaptive_val(v);
                    self.emit_verify_check_if_needed(v, fn_val);
                    self.emit_refine_return_check_if_needed(v, fn_val);
                    // An EXPLICIT `return n` from `main` is as much a chosen exit
                    // status as a tail expression is, so it goes through the same
                    // rule — otherwise the guard would cover one of `main`'s two
                    // exits and read as covering both.
                    let v = self.map_main_exit_status(fn_val, v);
                    build_wrappers::w_ret(&self.ir.builder, v);
                } else {
                    self.log_return_if_adaptive();
                    build_wrappers::w_ret_void(&self.ir.builder);
                }
            }
            std::option::Option::None => {
                self.log_return_if_adaptive();
                build_wrappers::w_ret_void(&self.ir.builder);
            }
        }
        None
    }

    /// Auto-extracted from `emit_expr` (Phase 3 decomposition).
    pub(super) fn emit_method_call(
        &mut self,
        receiver: &ast::Expr,
        method: &str,
        args: &[ast::Expr],
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        // --- DynTrait: vtable dispatch ---
        let recv_sem_ty = self.infer_expr_sem_type(receiver);
        if let Some(Type::DynTrait(trait_name)) = recv_sem_ty {
            let recv_val = self.emit_expr(receiver, fn_val)?;
            let fat = recv_val.into_struct_value();
            let data_ptr = build_wrappers::w_extract_value(&self.ir.builder, fat, 0, "data_ptr")
                .into_pointer_value();
            let vtbl_ptr = build_wrappers::w_extract_value(&self.ir.builder, fat, 1, "vtbl_ptr")
                .into_pointer_value();

            // Find method index in the trait definition.
            let trait_def = self.trait_defs.get(&trait_name).cloned()?;
            let method_idx = trait_def.methods.iter().position(|m| m.name == *method)?;

            // GEP into vtable array to get the function pointer slot.
            let i8_ptr = self.ir.context.ptr_type(AddressSpace::default());
            let arr_ty = i8_ptr.array_type(trait_def.methods.len() as u32);
            let idx_zero = self.ir.context.i64_type().const_zero();
            let idx_m = self
                .ir
                .context
                .i64_type()
                .const_int(method_idx as u64, false);
            let fn_slot = unsafe {
                build_wrappers::w_gep(
                    &self.ir.builder,
                    arr_ty.into(),
                    vtbl_ptr,
                    &[idx_zero, idx_m],
                    "fn_slot",
                )
            };
            let fn_ptr = build_wrappers::w_load(&self.ir.builder, i8_ptr.into(), fn_slot, "fn_ptr")
                .into_pointer_value();

            // Build call args: data_ptr + any extra args.
            let mut call_args: Vec<BasicMetadataValueEnum<'ctx>> = vec![data_ptr.into()];
            for a in args {
                if let Some(v) = self.emit_expr(a, fn_val) {
                    call_args.push(v.into());
                } else {
                    self.refuse_unlowered(&format!(
                        "an argument of the `dyn` method call `.{method}`"
                    ));
                }
            }

            let thunk_ty = self
                .vtable_thunk_types
                .get(&(trait_name, method.to_string()))
                .copied()?;
            let call = build_wrappers::w_indirect_call(
                &self.ir.builder,
                thunk_ty,
                fn_ptr,
                &call_args,
                "vtbl_call",
            );
            return call.try_as_basic_value().basic();
        }

        // --- Static dispatch (struct/enum method) ---
        // Determine the receiver's struct/enum type for name mangling.
        let type_name = self.infer_expr_sem_type(receiver).and_then(|t| match t {
            Type::Struct(n) | Type::Enum(n) => Some(n),
            _ => None,
        });

        let recv_val = self.emit_expr(receiver, fn_val);

        // Try mangled name first, fall back to bare method name.
        let mangled = type_name.as_deref().map(|tn| format!("{tn}__{method}"));
        let fn_v = mangled
            .as_deref()
            .and_then(|m| self.functions.get(m).copied())
            .or_else(|| self.functions.get(method).copied());

        if let Some(fn_v) = fn_v {
            let mut arg_vals: Vec<BasicMetadataValueEnum<'ctx>> = Vec::new();
            // Prepend the receiver as the first argument.
            // For Chan methods, cast receiver to i8* (opaque pointer ABI).
            if let Some(rv) = recv_val {
                let is_chan_method = matches!(method, "send" | "recv" | "clone");
                let rv = if is_chan_method {
                    if let BasicValueEnum::PointerValue(pv) = rv {
                        let i8_ptr = self.ir.context.ptr_type(AddressSpace::default());
                        build_wrappers::w_pointer_cast(&self.ir.builder, pv, i8_ptr, "chan_cast")
                            .into()
                    } else {
                        rv
                    }
                } else {
                    rv
                };
                arg_vals.push(rv.into());
            } else {
                self.refuse_unlowered(&format!("the receiver of the method call `.{method}`"));
            }
            for a in args {
                if let Some(v) = self.emit_expr(a, fn_val) {
                    arg_vals.push(v.into());
                } else {
                    self.refuse_unlowered(&format!("an argument of the method call `.{method}`"));
                }
            }
            let call = self
                .ir
                .builder
                .build_call(fn_v, &arg_vals, "mcall")
                .unwrap();
            return call.try_as_basic_value().basic();
        }
        None
    }

    /// R13 slice 4 — lower a native-module call `M::fn(args)` to a C-ABI call
    /// into the linked shim (`axon-rt::gfx_mock_ffi::__axon_*`). One impl, two
    /// engines: this is the codegen counterpart of `interp::eval_native_call`,
    /// reaching the SAME shared `axon-gfx-mock` dispatch — across the C ABI here
    /// vs in-process there. The marshalling boundary (this fn) is the one place
    /// they differ, so it gets the fuzzer + the call-trace oracle.
    ///
    /// The representable arg/ret set is enforced at CHECK time (E1801), so every
    /// param/ret reaching here is one of: scalar (i64/i32/f64/bool), `str`
    /// (`{i64,ptr}`), `[scalar]` (`{i64,ptr}`), a `Handle` (`{i64 tag, i64
    /// payload}`), or `Unit` return. A handle is FORWARDED as the `{tag,payload}`
    /// struct the shim returned — codegen never constructs a tag (no forging:
    /// the only source of a handle is a prior native call's return). A
    /// forged/stale slab index reaching the shim is a graceful exit-101 panic
    /// (I-4), never a host abort.
    fn emit_native_call(
        &mut self,
        qualified: &str,
        args: &[ast::Expr],
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let (_module, nf) = crate::native::resolve_call(qualified)?;
        // R22: the domain-interop modules (`modbus`/`fhir`/`fix`) are INTERP-ONLY
        // — they do live network I/O (`modbus`/`fhir`) or are kept interp-only
        // for a uniform domain story (`fix`). Codegen E0910-refuses them (the
        // `host_await`/native precedent — sound-by-refusal). Run under `axon run`.
        if crate::native::is_codegen_refused(_module.name) {
            return Some(self.refuse_native(qualified, "domain-interop module (interp-only)"));
        }
        let i64_ty = self.ir.context.i64_type();
        let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
        // The frozen `str`/`[scalar]`/`Handle` aggregate is `{i64, X}`.
        let str_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
        let handle_ty = self
            .ir
            .context
            .struct_type(&[i64_ty.into(), i64_ty.into()], false);
        let bool_ty = self.ir.context.bool_type();
        let f64_ty = self.ir.context.f64_type();
        let void_ty = self.ir.context.void_type();

        // Map one FFI type to its LLVM param/ret shape. Returns None for an
        // out-of-subset type (which CHECK should have refused — if one slips
        // through we re-refuse below rather than emit an unsound call). Captures
        // only the prebuilt LLVM types so it does not hold a `self` borrow.
        let ffi_basic = |ft: &crate::native::FfiType| -> Option<BasicTypeEnum<'ctx>> {
            use crate::native::FfiType as F;
            Some(match ft {
                F::I64 => i64_ty.as_basic_type_enum(),
                F::Bool => bool_ty.as_basic_type_enum(),
                F::F64 => f64_ty.as_basic_type_enum(),
                F::Str | F::SliceI64 | F::SliceF64 => str_ty.as_basic_type_enum(),
                F::Handle { .. } => handle_ty.as_basic_type_enum(),
                F::Unit => return None, // Unit is a RETURN-only marker (void).
            })
        };

        // Build the extern fn type from the manifest signature.
        let mut param_tys: Vec<BasicMetadataTypeEnum<'ctx>> = Vec::with_capacity(nf.params.len());
        for (ft, _mode) in nf.params {
            match ffi_basic(ft) {
                Some(t) => param_tys.push(t.into()),
                None => {
                    // A `Unit` PARAM is not in the representable set — refuse.
                    return Some(self.refuse_native(qualified, "Unit parameter"));
                }
            }
        }
        let fn_ty = match &nf.ret {
            crate::native::FfiType::Unit => void_ty.fn_type(&param_tys, false),
            ret => match ffi_basic(ret) {
                Some(t) => t.fn_type(&param_tys, false),
                None => return Some(self.refuse_native(qualified, "unsupported return")),
            },
        };

        // Declare (idempotently) the `#[no_mangle] extern "C"` symbol — the
        // BUILTIN_EXTERNS path generalized to native modules. The matching Rust
        // impl is linked from axon-rt's staticlib.
        let callee = self
            .ir
            .module
            .get_function(nf.symbol)
            .unwrap_or_else(|| self.ir.module.add_function(nf.symbol, fn_ty, None));

        // Marshal each arg. The emitted value already has the right LLVM shape
        // (a `str` expr yields the `{i64,ptr}` struct; a handle local yields the
        // `{i64,i64}` struct; scalars are direct), so we forward it as-is. The
        // CHECK pass guarantees arity + representability.
        let mut arg_vals: Vec<BasicMetadataValueEnum<'ctx>> = Vec::with_capacity(args.len());
        for a in args {
            match self.emit_expr(a, fn_val) {
                Some(v) => arg_vals.push(v.into()),
                None => return Some(self.refuse_native(qualified, "unrepresentable argument")),
            }
        }

        let call = self
            .ir
            .builder
            .build_call(callee, &arg_vals, "native_call")
            .ok()?;
        // Unit return → a placeholder i64 0 (the call's value is never used —
        // a native `clear`/`present`/`*_close` is a statement). A value/handle
        // return flows out as the call's basic value.
        match call.try_as_basic_value().basic() {
            Some(v) => Some(v),
            None => Some(i64_ty.const_zero().into()),
        }
    }

    /// Re-refuse a native call whose marshalling falls outside the lowered
    /// subset (CHECK should have caught it at E1801; this is the codegen
    /// backstop — sound-by-refusal, same discipline as host_await's E0910).
    fn refuse_native(&mut self, qualified: &str, why: &str) -> BasicValueEnum<'ctx> {
        let msg = format!(
            "codegen error [E0910]: native FFI call `{qualified}` has a {why} not lowerable to \
             native codegen — this should have been refused at check time (E1801). Run it under \
             the interpreter (`axon run`)."
        );
        self.record_error(msg);
        self.ir.context.i64_type().const_zero().into()
    }

    /// Auto-extracted from `emit_expr` (Phase 3 decomposition).
    pub(super) fn emit_call(
        &mut self,
        callee: &ast::Expr,
        args: &[ast::Expr],
        fn_val: FunctionValue<'ctx>,
    ) -> Option<BasicValueEnum<'ctx>> {
        let i64_ty = self.ir.context.i64_type();

        // Phase 6 handler lowering. `resume(v)` inside a (lowered) handler arm
        // emits `v` as the value flowing into where the intercepted builtin's
        // result would go — straight-line, tail-resumptive. `resume` only ever
        // appears inside an arm body we are emitting (the resolver binds it only
        // in arm scope), so it is always this handler form — independent of the
        // current handler_ctx depth (which is popped while emitting the arm).
        if let ast::Expr::Ident(name) = callee {
            if name == "resume" {
                return match args.first() {
                    Some(a) => self.emit_expr(a, fn_val),
                    None => Some(i64_ty.const_zero().into()),
                };
            }
        }

        // CS-4: a call `call_prefers_builtin` sends to a user fn named like a
        // builtin (`P`/`E`/`Var`, or a `&mut` argument) calls the user fn,
        // declared under its private name; every other call by that name
        // falls through to the builtin's inline lowering or extern below.
        if let ast::Expr::Ident(name) = callee {
            if crate::builtins::is_builtin(name)
                && !crate::builtins::call_prefers_builtin(
                    name,
                    crate::builtins::call_has_mut_arg(args),
                )
            {
                let user = Self::user_fn_llvm_name(name);
                if self.functions.contains_key(user.as_str()) {
                    return self.emit_call(&ast::Expr::Ident(user), args, fn_val);
                }
            }
        }
        // If `callee` is a builtin carrying an effect handled by an active
        // compile-time handler frame, SUBSTITUTE the matching arm's body in
        // place of the call (the effect is discharged). Shallow: the arm is
        // emitted with its own frame popped so a self-effecting arm doesn't
        // re-intercept. Args are still emitted first (matching the interpreter's
        // eval-then-intercept order) but their values discarded.
        if let ast::Expr::Ident(name) = callee {
            if !self.handler_ctx.is_empty() {
                let effs: Vec<&str> = crate::builtins::builtin_effect_row(name).to_vec();
                if !effs.is_empty() {
                    // Find the innermost frame with an arm matching one of effs.
                    let found = self
                        .handler_ctx
                        .iter()
                        .enumerate()
                        .rev()
                        .find_map(|(i, frame)| {
                            frame
                                .iter()
                                .find(|arm| effs.contains(&arm.effect.as_str()))
                                .map(|arm| (i, arm.body.clone()))
                        });
                    if let Some((idx, arm_body)) = found {
                        // Emit args for side effects/order, discard values.
                        for a in args {
                            let _ = self.emit_expr(a, fn_val);
                        }
                        // Shallow: pop the handling frame (and inner) while
                        // emitting the arm, restore after.
                        let suspended: Vec<Vec<ast::HandlerArm>> = self.handler_ctx.split_off(idx);
                        let r = self.emit_expr(&arm_body, fn_val);
                        self.handler_ctx.extend(suspended);
                        // The arm is tail-resumptive (lowerability guaranteed it),
                        // so its value is the intercepted op's result.
                        return r;
                    }
                }
            }
        }

        // ceilings CE-8: an `ai_complete` in a fn declaring
        // `@[ai(policy(fallback: ..))]` calls the variant that hands the
        // fallback to the runtime, which answers it when no model is reachable
        // (no key, no mock), as the interpreter does.
        if let (ast::Expr::Ident(name), Some(fb)) = (callee, self.current_ai_fallback.as_ref()) {
            if name == "ai_complete" && self.functions.contains_key(AI_COMPLETE_FALLBACK_FN) {
                let mut with_fb = args.to_vec();
                with_fb.push(ast::Expr::Literal(ast::Literal::Str(fb.clone())));
                return self.emit_call(
                    &ast::Expr::Ident(AI_COMPLETE_FALLBACK_FN.to_string()),
                    &with_fb,
                    fn_val,
                );
            }
        }

        // Try to resolve callee as a global function first.
        let maybe_fn_v = match callee {
            ast::Expr::Ident(name) => self.functions.get(name.as_str()).copied(),
            // Chan::new / chan<T>() — StructLit callees with known names.
            ast::Expr::StructLit { name, fields } if fields.is_empty() => {
                // R13 native FFI: a `M::fn(...)` call. Lower it to a C-ABI call
                // into the linked shim (slice 4). The representable arg/ret set
                // is enforced at CHECK time (E1801), so anything reaching here is
                // marshallable; a non-representable case would have been refused
                // before codegen. An out-of-subset case re-refuses with E0910
                // inside the helper rather than emitting an unsound boundary.
                if crate::native::is_native_call(name) {
                    return self.emit_native_call(name, args, fn_val);
                } else if name.starts_with("chan::<") {
                    self.functions.get("Chan::new").copied()
                } else if let Some(inner) = crate::builtins::ai_extract_turbofish_type(name) {
                    // ai_extract::<T> → dispatch to the per-T helper the
                    // shared mapping names (`builtins::ai_extract_target`, the
                    // one infer refuses `None` of, E1304). The concrete LLVM
                    // functions are emitted in declare_builtins under the
                    // same names.
                    crate::builtins::ai_extract_target(inner)
                        .and_then(|helper| self.functions.get(helper).copied())
                } else {
                    self.functions.get(name.as_str()).copied()
                }
            }
            _ => None,
        };

        // Closure call. A local holding a `{fn_ptr, env_ptr}` value (a lambda,
        // a fn value, a `fn(..)` param), or ANY other callee expression that
        // yields one: `t[i](x)`, `g()(x)`, `(p.f)(x)` (AX-25). A `StructLit`
        // callee is a `Type::fn` path call, resolved above or not at all.
        if maybe_fn_v.is_none() {
            if let ast::Expr::Ident(name) = callee {
                if let Some(&(alloca, ty)) = self.locals.get(name.as_str()) {
                    let fat = build_wrappers::w_load(&self.ir.builder, ty, alloca, "closure");
                    if let BasicValueEnum::StructValue(sv) = fat {
                        let sig = self.closure_call_sig(callee);
                        return self.emit_closure_call(sv, sig, args, fn_val);
                    }
                }
            } else if !matches!(callee, ast::Expr::StructLit { .. }) {
                let sig = self.closure_call_sig(callee);
                let errors_before = self.errors_reported;
                let closure = match self.emit_expr(callee, fn_val) {
                    Some(BasicValueEnum::StructValue(sv))
                        if sv.get_type().count_fields() == 2
                            && sv
                                .get_type()
                                .get_field_types()
                                .iter()
                                .all(|t| t.is_pointer_type()) =>
                    {
                        Some(sv)
                    }
                    _ => None,
                };
                let Some(sv) = closure else {
                    // The checker typed this callee as a function, so a callee
                    // that did not lower to a closure is a codegen gap — refuse
                    // rather than drop the call (the AX-24 silent-assign class).
                    if self.errors_reported == errors_before {
                        let msg = "codegen error [E0910]: native codegen could not lower this \
                                   call's callee expression to a closure value, so the call \
                                   cannot be emitted. The interpreter supports it; run under \
                                   `axon run`."
                            .to_string();
                        self.record_error(msg);
                    }
                    return None;
                };
                return self.emit_closure_call(sv, sig, args, fn_val);
            }
        }

        // `to_str` is polymorphic over scalars (BUG_HUNT #29/#40): the
        // interpreter dispatches on the runtime value, so codegen must dispatch
        // on the arg's LLVM type at the CALL SITE — `to_str` is declared
        // `i64→str`, so passing an f64/bool would otherwise be silently coerced
        // (float→int truncation; bool reinterpret) producing wrong output.
        // Mirror the string-interpolation path (`emit_fmt`): bool→to_str_bool,
        // f64→to_str_f64, i64→to_str. The interpreter is the oracle (I-2).
        if let ast::Expr::Ident(name) = callee {
            if name == "to_str" && args.len() == 1 {
                // `to_str` of a `str` is the IDENTITY — emit the value and return
                // it, calling nothing.
                //
                // Decided on the STATIC type, not the LLVM value: an Axon `str` is
                // a `{i64 len, ptr data}` StructValue, and so are enums and
                // structs, so a `BasicValueEnum::StructValue` arm could not tell
                // them apart and would silently return a struct where a string was
                // expected. The static type is unambiguous.
                //
                // The interpreter is the oracle (I-2) and it returns the string
                // unchanged, so anything other than identity here is a divergence.
                if matches!(
                    self.infer_expr_sem_type(&args[0]),
                    Some(crate::types::Type::Str)
                ) {
                    return self.emit_expr(&args[0], fn_val);
                }
                let v = self.emit_expr(&args[0], fn_val)?;
                let dispatched = match v {
                    BasicValueEnum::IntValue(iv) if iv.get_type().get_bit_width() == 1 => self
                        .functions
                        .get("to_str_bool")
                        .copied()
                        .map(|f| (f, BasicMetadataValueEnum::from(iv))),
                    BasicValueEnum::FloatValue(fv) => self
                        .functions
                        .get("to_str_f64")
                        .copied()
                        .map(|f| (f, BasicMetadataValueEnum::from(fv))),
                    BasicValueEnum::IntValue(iv) => {
                        // `to_str` takes i64; a narrower int (i8/i16/i32, e.g.
                        // from `abs_i32`) must be extended to 64-bit first or
                        // the call fails IR verification (BUG_HUNT #40 i32 case).
                        // R19 Slice C: use ZERO-extend for unsigned types so
                        // `to_str(u32::MAX)` prints "4294967295", not "-1"
                        // (sign-extend would give -1 for the 0xFFFFFFFF bit pattern).
                        let i64_ty = self.ir.context.i64_type();
                        // A U64 is already 64 bits, so the zero-extend branch
                        // below never runs and `to_str`'s signed formatter
                        // printed `as_u64(-1)` as `-1`. Route it to the
                        // unsigned formatter, which is the only place that can
                        // know at this width.
                        if matches!(
                            self.infer_expr_sem_type(&args[0]),
                            Some(crate::types::Type::U64)
                        ) && iv.get_type().get_bit_width() == 64
                        {
                            if let Some(v) = self.emit_u64_to_str(iv) {
                                return Some(v);
                            }
                        }
                        let widened = if iv.get_type().get_bit_width() < 64 {
                            // Check if the arg is an unsigned type (from local_types).
                            let arg_sem = self.infer_expr_sem_type(&args[0]);
                            let is_unsigned_arg = matches!(
                                arg_sem,
                                Some(crate::types::Type::U8)
                                    | Some(crate::types::Type::U16)
                                    | Some(crate::types::Type::U32)
                                    | Some(crate::types::Type::U64)
                            );
                            if is_unsigned_arg {
                                build_wrappers::w_int_z_extend(
                                    &self.ir.builder,
                                    iv,
                                    i64_ty,
                                    "to_str_zext",
                                )
                            } else {
                                build_wrappers::w_int_s_extend(
                                    &self.ir.builder,
                                    iv,
                                    i64_ty,
                                    "to_str_sext",
                                )
                            }
                        } else {
                            iv
                        };
                        self.functions
                            .get("to_str")
                            .copied()
                            .map(|f| (f, BasicMetadataValueEnum::from(widened)))
                    }
                    // Non-scalar (shouldn't reach here — checker rejects it):
                    // fall through to the default i64 path for a clean error.
                    _ => None,
                };
                if let Some((f, arg)) = dispatched {
                    return build_wrappers::w_call(&self.ir.builder, f, &[arg], "to_str_call")
                        .try_as_basic_value()
                        .basic();
                }
            }
        }

        // `parse_bool_or(s, default)` — desugared INLINE here rather than as a
        // hand-built LLVM function. The hand-built form mishandled the i1 (bool)
        // default *parameter* across the call boundary (it read back as 0 — an
        // ABI corner that the i64/f64 `*_or` wrappers don't hit). Lowering it
        // inline keeps the i1 default as an SSA value in THIS frame, so there is
        // no cross-function i1 param: call `parse_bool(s)` (Result<bool,str>),
        // read the i1 Ok/Err tag, and `select` the Ok payload (i1) or `default`.
        // Matches the interpreter `parse_bool_or` (I-2).
        if let ast::Expr::Ident(name) = callee {
            if name == "parse_bool_or" && args.len() == 2 {
                if let Some(parse_bool_fn) = self.functions.get("parse_bool").copied() {
                    let s_val = self.emit_expr(&args[0], fn_val)?;
                    let default_val = self.emit_expr(&args[1], fn_val)?.into_int_value();
                    let result_ty = parse_bool_fn.get_type().get_return_type().unwrap();
                    let r = build_wrappers::w_call(
                        &self.ir.builder,
                        parse_bool_fn,
                        &[s_val.into()],
                        "pbo_r",
                    )
                    .try_as_basic_value()
                    .basic()?;
                    let r_slot = build_wrappers::w_alloca(&self.ir.builder, result_ty, "pbo_rslot");
                    build_wrappers::w_store(&self.ir.builder, r_slot, r);
                    // tag (field 0, i1): Ok=1.
                    let tag_ptr = build_wrappers::w_struct_gep(
                        &self.ir.builder,
                        result_ty,
                        r_slot,
                        0,
                        "pbo_tagp",
                    );
                    let tag = build_wrappers::w_load(
                        &self.ir.builder,
                        self.ir.context.bool_type().into(),
                        tag_ptr,
                        "pbo_tag",
                    )
                    .into_int_value();
                    // Ok payload (field 1, reinterpreted as i1).
                    let pay_ptr = build_wrappers::w_struct_gep(
                        &self.ir.builder,
                        result_ty,
                        r_slot,
                        1,
                        "pbo_payp",
                    );
                    let pay_i1_ptr = build_wrappers::w_pointer_cast(
                        &self.ir.builder,
                        pay_ptr,
                        self.ir.context.ptr_type(AddressSpace::default()),
                        "pbo_payvp",
                    );
                    let ok_val = build_wrappers::w_load(
                        &self.ir.builder,
                        self.ir.context.bool_type().into(),
                        pay_i1_ptr,
                        "pbo_okv",
                    )
                    .into_int_value();
                    let chosen = self
                        .ir
                        .builder
                        .build_select(tag, ok_val, default_val, "pbo_sel")
                        .unwrap();
                    return Some(chosen);
                }
            }
        }

        // Bitwise / shift builtins — had NO codegen lowering, so native silently
        // returned 0 (a real native↔interp divergence). They are trivial integer
        // ops, lowered INLINE here. Semantics match the interpreter (interp.rs):
        // bit_and/or/xor → a&b / a|b / a^b ; bit_not → ~n ; shl/shr → wrapping
        // left / ARITHMETIC right shift (i64 is signed). The interpreter is I-2.
        if let ast::Expr::Ident(name) = callee {
            let bin = |s: &str| -> bool { name == s && args.len() == 2 };
            if bin("bit_and") || bin("bit_or") || bin("bit_xor") || bin("shl") || bin("shr") {
                let a = self.emit_expr(&args[0], fn_val)?.into_int_value();
                let b = self.emit_expr(&args[1], fn_val)?.into_int_value();
                let r = match name.as_str() {
                    "bit_and" => build_wrappers::w_and(&self.ir.builder, a, b, "band"),
                    "bit_or" => build_wrappers::w_or(&self.ir.builder, a, b, "bor"),
                    "bit_xor" => build_wrappers::w_xor(&self.ir.builder, a, b, "bxor"),
                    "shl" => build_wrappers::w_left_shift(&self.ir.builder, a, b, "shl"),
                    // i64 is signed → arithmetic shift right (asr=true), matching
                    // the interpreter's `wrapping_shr` on i64.
                    "shr" => build_wrappers::w_right_shift(&self.ir.builder, a, b, true, "shr"),
                    _ => unreachable!(),
                };
                return Some(r.into());
            }
            if name == "bit_not" && args.len() == 1 {
                let a = self.emit_expr(&args[0], fn_val)?.into_int_value();
                return Some(build_wrappers::w_not(&self.ir.builder, a, "bnot").into());
            }
        }

        // Polymorphic numeric casts as_i64 / as_f64 — like to_str, the
        // interpreter dispatches on the runtime value, so codegen dispatches on
        // the arg's LLVM type at the CALL SITE. Without a lowering native
        // returned 0 (silent divergence). Semantics (interp.rs): as_i64 accepts
        // i64 (identity), f64 (truncating), bool (0/1); as_f64 accepts i64/f64/
        // bool → f64. i1(bool) is sign-irrelevant (0/1) so zero-extend to i64.
        if let ast::Expr::Ident(name) = callee {
            if (name == "as_i64" || name == "as_f64") && args.len() == 1 {
                let v = self.emit_expr(&args[0], fn_val)?;
                let i64_ty = self.ir.context.i64_type();
                let f64_ty = self.ir.context.f64_type();
                if name == "as_i64" {
                    let out = match v {
                        BasicValueEnum::IntValue(iv) if iv.get_type().get_bit_width() == 64 => iv,
                        // bool / narrow int → zero-extend (bool is 0/1).
                        BasicValueEnum::IntValue(iv) => build_wrappers::w_int_z_extend(
                            &self.ir.builder,
                            iv,
                            i64_ty,
                            "as_i64_zext",
                        ),
                        BasicValueEnum::FloatValue(fv) => build_wrappers::w_float_to_signed_int(
                            &self.ir.builder,
                            fv,
                            i64_ty,
                            "as_i64_ftoi",
                        ),
                        _ => {
                            self.refuse_as_cast_nonscalar(name);
                            return None;
                        }
                    };
                    return Some(out.into());
                } else {
                    let out = match v {
                        BasicValueEnum::FloatValue(fv) => fv,
                        // i64 / bool → signed-int-to-float (bool 0/1 widens fine).
                        BasicValueEnum::IntValue(iv) => {
                            let widened = if iv.get_type().get_bit_width() < 64 {
                                build_wrappers::w_int_z_extend(
                                    &self.ir.builder,
                                    iv,
                                    i64_ty,
                                    "as_f64_zext",
                                )
                            } else {
                                iv
                            };
                            build_wrappers::w_signed_int_to_float(
                                &self.ir.builder,
                                widened,
                                f64_ty,
                                "as_f64_itof",
                            )
                        }
                        _ => {
                            self.refuse_as_cast_nonscalar(name);
                            return None;
                        }
                    };
                    return Some(out.into());
                }
            }
        }

        // R19 follow-up: fixed-width `as` casts (as_u8/u16/u32/u64/i8/i16/i32)
        // — the missing callees the `x as u16`-style operator already
        // desugars to (parser.rs); as_i64/as_f64 above were the only two that
        // existed. Truncating/masking (no panic on narrowing, like Rust's
        // `as`). Route through i64 uniformly, then reuse R19 Slice C's
        // `coerce_to_fixed_width` for the final narrow/widen — matching
        // as_i64's own existing zero-extend-only handling of narrow sources
        // (sign is not recoverable from a bare LLVM int's bit width alone;
        // this is an existing limitation, not one introduced here — the
        // realistic i64-source path this exists for is unaffected, since
        // truncating a 64-bit value's low bits is sign-agnostic).
        if let ast::Expr::Ident(name) = callee {
            let fixed_width_target = match name.as_str() {
                "as_u8" => Some(Type::U8),
                "as_u16" => Some(Type::U16),
                "as_u32" => Some(Type::U32),
                "as_u64" => Some(Type::U64),
                "as_i8" => Some(Type::I8),
                "as_i16" => Some(Type::I16),
                "as_i32" => Some(Type::I32),
                _ => None,
            };
            if let Some(target) = fixed_width_target {
                if args.len() == 1 {
                    let v = self.emit_expr(&args[0], fn_val)?;
                    let i64_ty = self.ir.context.i64_type();
                    let as_i64_val = match v {
                        BasicValueEnum::IntValue(iv) if iv.get_type().get_bit_width() == 64 => iv,
                        BasicValueEnum::IntValue(iv) => build_wrappers::w_int_z_extend(
                            &self.ir.builder,
                            iv,
                            i64_ty,
                            "cast_wzext",
                        ),
                        BasicValueEnum::FloatValue(fv) => build_wrappers::w_float_to_signed_int(
                            &self.ir.builder,
                            fv,
                            i64_ty,
                            "cast_ftoi",
                        ),
                        _ => {
                            self.refuse_as_cast_nonscalar(name);
                            return None;
                        }
                    };
                    let out = self.coerce_to_fixed_width(as_i64_val.into(), &target);
                    return Some(out);
                }
            }
        }

        // ── Dict builtins (R1c) — opaque i8* handle + tagged-value runtime ──
        if let ast::Expr::Ident(name) = callee {
            if name == "dict_new" && args.is_empty() {
                let f = self
                    .functions
                    .get("__axon_dict_new")
                    .copied()
                    .or_else(|| self.ir.module.get_function("__axon_dict_new"))?;
                return self
                    .ir
                    .builder
                    .build_call(f, &[], "dict_new")
                    .unwrap()
                    .try_as_basic_value()
                    .basic();
            }
            if name == "dict_set" && args.len() == 3 {
                let d = self.emit_expr(&args[0], fn_val)?;
                let key = self.emit_expr(&args[1], fn_val)?;
                let v = self.emit_expr(&args[2], fn_val)?;
                let i64_ty = self.ir.context.i64_type();
                let i8_ptr = self.ir.context.ptr_type(AddressSpace::default());
                let str_ty = self
                    .ir
                    .context
                    .struct_type(&[i64_ty.into(), i8_ptr.into()], false);
                // Tag dispatch on the value's LLVM type (call-site, like to_str).
                let (tag, payload, pstr, plen) = match v {
                    BasicValueEnum::FloatValue(fv) => {
                        // tag=1; payload = bitcast f64→i64.
                        let bits = self
                            .ir
                            .builder
                            .build_bit_cast(fv, i64_ty, "ds_fbits")
                            .unwrap()
                            .into_int_value();
                        (1i64, bits, i8_ptr.const_null(), i64_ty.const_zero())
                    }
                    BasicValueEnum::StructValue(sv) if sv.get_type() == str_ty => {
                        // tag=2; pass the str's (ptr,len) as the str payload.
                        let slen =
                            build_wrappers::w_extract_value(&self.ir.builder, sv, 0, "ds_sl")
                                .into_int_value();
                        let sptr =
                            build_wrappers::w_extract_value(&self.ir.builder, sv, 1, "ds_sp")
                                .into_pointer_value();
                        (2i64, i64_ty.const_zero(), sptr, slen)
                    }
                    BasicValueEnum::IntValue(iv) => {
                        // tag=0; widen narrow ints (bool/i32) to i64 payload.
                        let p = if iv.get_type().get_bit_width() < 64 {
                            build_wrappers::w_int_s_extend(&self.ir.builder, iv, i64_ty, "ds_iw")
                        } else {
                            iv
                        };
                        (0i64, p, i8_ptr.const_null(), i64_ty.const_zero())
                    }
                    // A struct/array/Option value has no runtime tag. Returning
                    // None here would be READ AS SUCCESS (dict_set yields `()`,
                    // so the lowered path returns None too) and the store would
                    // vanish — a silent miscompile. Refuse honestly instead.
                    _ => {
                        self.refuse_dict_value("dict_set");
                        return None;
                    }
                };
                let f = self
                    .functions
                    .get("__axon_dict_set")
                    .copied()
                    .or_else(|| self.ir.module.get_function("__axon_dict_set"))?;
                self.ir
                    .builder
                    .build_call(
                        f,
                        &[
                            d.into(),
                            key.into(),
                            i64_ty.const_int(tag as u64, false).into(),
                            payload.into(),
                            pstr.into(),
                            plen.into(),
                        ],
                        "",
                    )
                    .unwrap();
                return None;
            }
            if name == "dict_has" && args.len() == 2 {
                let d = self.emit_expr(&args[0], fn_val)?;
                let key = self.emit_expr(&args[1], fn_val)?;
                let f = self
                    .functions
                    .get("__axon_dict_has")
                    .copied()
                    .or_else(|| self.ir.module.get_function("__axon_dict_has"))?;
                return self
                    .ir
                    .builder
                    .build_call(f, &[d.into(), key.into()], "dict_has")
                    .unwrap()
                    .try_as_basic_value()
                    .basic();
            }
            // dict_get(d, k) → Option<i64>. v1: the value is reinterpreted as i64
            // (the int-valued case — the common state-counter shape). Str-valued
            // dicts are a follow-on (would need Option<str>, dispatched by the
            // surrounding match's expected type). Calls the extern with out-param
            // slots, then builds Some(payload)/None from the found flag.
            if name == "dict_get" && args.len() == 2 {
                let d = self.emit_expr(&args[0], fn_val)?;
                let key = self.emit_expr(&args[1], fn_val)?;
                let i64_ty = self.ir.context.i64_type();
                let tag_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "dg_tag");
                let pay_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "dg_pay");
                let sl_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "dg_sl");
                let f = self
                    .functions
                    .get("__axon_dict_get")
                    .copied()
                    .or_else(|| self.ir.module.get_function("__axon_dict_get"))?;
                let found = self
                    .ir
                    .builder
                    .build_call(
                        f,
                        &[
                            d.into(),
                            key.into(),
                            tag_slot.into(),
                            pay_slot.into(),
                            sl_slot.into(),
                        ],
                        "dg_call",
                    )
                    .unwrap()
                    .try_as_basic_value()
                    .basic()?
                    .into_int_value();
                // Soundness guard (I-2): the v1 native dict is INT-valued. If the
                // found value is a STR (tag 2), codegen cannot reconstruct an
                // Option<str> here — building Option<i64> from the str pointer
                // would SILENTLY return a wrong value (the interpreter returns the
                // str). Abort LOUDLY instead of miscomputing. (dict_from_str /
                // arr_group_by — the str/array-valued sources — stay E0910-refused;
                // this catches the dict_set(d,k,"…")+get path.)
                self.emit_dict_nonint_value_guard(found, tag_slot, fn_val, "dict_get");
                let payload =
                    build_wrappers::w_load(&self.ir.builder, i64_ty.into(), pay_slot, "dg_p")
                        .into_int_value();
                // Build Option<i64> via emit_option + select on the found flag.
                let some_v = self.emit_option(Some(payload.into()), &Type::I64);
                let none_v = self.emit_option(None, &Type::I64);
                let chosen = self
                    .ir
                    .builder
                    .build_select(found, some_v, none_v, "dg_opt")
                    .unwrap();
                return Some(chosen);
            }
            // `len(d)` on a DICT dispatches to the same extern as `dict_len(d)`.
            //
            // Two defects meet here. The interpreter accepts `len(dict)` (a dict has
            // exactly one obvious length, and `dict_len` already computed it), so
            // native must agree or I-2 is violated. And native did not merely
            // disagree — it failed LLVM IR VERIFICATION with
            // "Call parameter type does not match function signature", because
            // `len` is declared over the `{i64 len, ptr data}` str/slice struct and
            // a dict handle is not one. That was already true BEFORE the
            // interpreter widened (verified against the prior commit), so it is a
            // pre-existing codegen bug, and a raw IR failure is the worst available
            // outcome: not a clean E0910 refusal, not a working program, just an
            // internal error surfacing to the user.
            //
            // Dispatched on the STATIC type for the same reason as `to_str(str)`: a
            // dict handle and a str are both non-scalar at the value level.
            // `len(x)` — one arm handling BOTH shapes, because the arg must be
            // emitted exactly once (emitting twice would duplicate any side effects
            // in it).
            //
            // Dispatched on the LLVM VALUE rather than the static type, because
            // there is no `Type::Dict` — a dict is `Type::Deferred` in the type
            // system, which is also why `len(dict)` had no static check at all.
            // The value check is unambiguous for THIS builtin: `len` accepts only
            // str and array, both of which are `{i64 len, ptr data}` StructValues,
            // while a dict handle is a bare `Ptr` (see `__axon_dict_len`'s
            // ExternSig). A PointerValue reaching `len` in a program that
            // type-checked can therefore only be a dict. That reasoning does not
            // generalise, so it stays local to this arm.
            //
            // Before this, `len(dict)` failed LLVM IR VERIFICATION —
            // "Call parameter type does not match function signature" — because the
            // hand-built `len` takes the str/slice struct and a dict handle is not
            // one. That was already true before the interpreter widened (verified
            // against the prior commit), so it is a pre-existing codegen bug, and a
            // raw IR failure is the worst available outcome: neither a working
            // program nor a clean E0910 refusal, just an internal error reaching the
            // user.
            if name == "len" && args.len() == 1 {
                let v = self.emit_expr(&args[0], fn_val)?;
                let sym = if matches!(v, BasicValueEnum::PointerValue(_)) {
                    "__axon_dict_len"
                } else {
                    "len"
                };
                let f = self
                    .functions
                    .get(sym)
                    .copied()
                    .or_else(|| self.ir.module.get_function(sym))?;
                return self
                    .ir
                    .builder
                    .build_call(f, &[v.into()], "len")
                    .unwrap()
                    .try_as_basic_value()
                    .basic();
            }
            if name == "dict_len" && args.len() == 1 {
                let d = self.emit_expr(&args[0], fn_val)?;
                let f = self
                    .functions
                    .get("__axon_dict_len")
                    .copied()
                    .or_else(|| self.ir.module.get_function("__axon_dict_len"))?;
                return self
                    .ir
                    .builder
                    .build_call(f, &[d.into()], "dict_len")
                    .unwrap()
                    .try_as_basic_value()
                    .basic();
            }
            // dict_keys(d) → [str]: the runtime mallocs an array of AxonStr +
            // each key's bytes; codegen wraps it in a {len, ptr} slice struct.
            if name == "dict_keys" && args.len() == 1 {
                let d = self.emit_expr(&args[0], fn_val)?;
                let i64_ty = self.ir.context.i64_type();
                let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
                let slice_ty = self
                    .ir
                    .context
                    .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
                let len_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "dk_len");
                let data_slot =
                    build_wrappers::w_alloca(&self.ir.builder, ptr_ty.into(), "dk_data");
                let f = self
                    .functions
                    .get("__axon_dict_keys")
                    .copied()
                    .or_else(|| self.ir.module.get_function("__axon_dict_keys"))?;
                self.ir
                    .builder
                    .build_call(f, &[d.into(), len_slot.into(), data_slot.into()], "dk_call")
                    .unwrap();
                let len = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), len_slot, "dk_l")
                    .into_int_value();
                let data =
                    build_wrappers::w_load(&self.ir.builder, ptr_ty.into(), data_slot, "dk_d")
                        .into_pointer_value();
                let out = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "dk_out");
                build_wrappers::w_store(
                    &self.ir.builder,
                    self.ir
                        .builder
                        .build_struct_gep(slice_ty, out, 0, "dk_ol")
                        .unwrap(),
                    len.into(),
                );
                build_wrappers::w_store(
                    &self.ir.builder,
                    self.ir
                        .builder
                        .build_struct_gep(slice_ty, out, 1, "dk_op")
                        .unwrap(),
                    data.into(),
                );
                return Some(build_wrappers::w_load(
                    &self.ir.builder,
                    slice_ty.into(),
                    out,
                    "dk_res",
                ));
            }
            // str_split(s, sep) → [str]: the runtime mallocs an array of AxonStr
            // (each part's bytes too); codegen wraps it in a {len, ptr} slice.
            // Same out-param shape as dict_keys, but two str args by value.
            if name == "str_split" && args.len() == 2 {
                let s = self.emit_expr(&args[0], fn_val)?;
                let sep = self.emit_expr(&args[1], fn_val)?;
                let i64_ty = self.ir.context.i64_type();
                let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
                let slice_ty = self
                    .ir
                    .context
                    .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
                let len_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "ss_len");
                let data_slot =
                    build_wrappers::w_alloca(&self.ir.builder, ptr_ty.into(), "ss_data");
                let f = self
                    .functions
                    .get("__axon_str_split")
                    .copied()
                    .or_else(|| self.ir.module.get_function("__axon_str_split"))?;
                self.ir
                    .builder
                    .build_call(
                        f,
                        &[s.into(), sep.into(), len_slot.into(), data_slot.into()],
                        "ss_call",
                    )
                    .unwrap();
                let len = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), len_slot, "ss_l")
                    .into_int_value();
                let data =
                    build_wrappers::w_load(&self.ir.builder, ptr_ty.into(), data_slot, "ss_d")
                        .into_pointer_value();
                let out = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "ss_out");
                build_wrappers::w_store(
                    &self.ir.builder,
                    self.ir
                        .builder
                        .build_struct_gep(slice_ty, out, 0, "ss_ol")
                        .unwrap(),
                    len.into(),
                );
                build_wrappers::w_store(
                    &self.ir.builder,
                    self.ir
                        .builder
                        .build_struct_gep(slice_ty, out, 1, "ss_op")
                        .unwrap(),
                    data.into(),
                );
                return Some(build_wrappers::w_load(
                    &self.ir.builder,
                    slice_ty.into(),
                    out,
                    "ss_res",
                ));
            }
            // str_join(parts, sep) → str: the inverse of str_split. Unpack the
            // [str] slice arg into its (len, data) scalars (data → AxonStr*),
            // pass them + the sep str to the runtime, assemble the str result.
            if name == "str_join" && args.len() == 2 {
                let parts = self.emit_expr(&args[0], fn_val)?;
                let sep = self.emit_expr(&args[1], fn_val)?;
                let i64_ty = self.ir.context.i64_type();
                let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
                let str_ty = self
                    .ir
                    .context
                    .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
                let str_ptr_ty = str_ty.get_context().ptr_type(AddressSpace::default());
                // Spill the slice to extract its {len, data} fields.
                let parts_slot =
                    build_wrappers::w_alloca(&self.ir.builder, str_ty.into(), "sj_parts");
                build_wrappers::w_store(&self.ir.builder, parts_slot, parts);
                let slen = build_wrappers::w_load(
                    &self.ir.builder,
                    i64_ty.into(),
                    self.ir
                        .builder
                        .build_struct_gep(str_ty, parts_slot, 0, "sj_lp")
                        .unwrap(),
                    "sj_len",
                )
                .into_int_value();
                let sdata_i8 = build_wrappers::w_load(
                    &self.ir.builder,
                    ptr_ty.into(),
                    self.ir
                        .builder
                        .build_struct_gep(str_ty, parts_slot, 1, "sj_dp")
                        .unwrap(),
                    "sj_data",
                )
                .into_pointer_value();
                // data points at an array of AxonStr (== str_ty); cast i8* → str_ty*.
                let sdata = build_wrappers::w_pointer_cast(
                    &self.ir.builder,
                    sdata_i8,
                    str_ptr_ty,
                    "sj_dcast",
                );
                let out_len_slot =
                    build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "sj_olen");
                let out_ptr_slot =
                    build_wrappers::w_alloca(&self.ir.builder, ptr_ty.into(), "sj_optr");
                let f = self
                    .functions
                    .get("__axon_str_join")
                    .copied()
                    .or_else(|| self.ir.module.get_function("__axon_str_join"))?;
                self.ir
                    .builder
                    .build_call(
                        f,
                        &[
                            slen.into(),
                            sdata.into(),
                            sep.into(),
                            out_len_slot.into(),
                            out_ptr_slot.into(),
                        ],
                        "sj_call",
                    )
                    .unwrap();
                let out_len =
                    build_wrappers::w_load(&self.ir.builder, i64_ty.into(), out_len_slot, "sj_ol")
                        .into_int_value();
                let out_ptr =
                    build_wrappers::w_load(&self.ir.builder, ptr_ty.into(), out_ptr_slot, "sj_op")
                        .into_pointer_value();
                let res = build_wrappers::w_alloca(&self.ir.builder, str_ty.into(), "sj_res");
                build_wrappers::w_store(
                    &self.ir.builder,
                    self.ir
                        .builder
                        .build_struct_gep(str_ty, res, 0, "sj_rl")
                        .unwrap(),
                    out_len.into(),
                );
                build_wrappers::w_store(
                    &self.ir.builder,
                    self.ir
                        .builder
                        .build_struct_gep(str_ty, res, 1, "sj_rp")
                        .unwrap(),
                    out_ptr.into(),
                );
                return Some(build_wrappers::w_load(
                    &self.ir.builder,
                    str_ty.into(),
                    res,
                    "sj_resv",
                ));
            }
            // dict_from_pairs([(str,i64)]) → Dict: unpack the slice's {len,data}
            // and hand them to the runtime, which reads `data` as an array of
            // (str,i64) tuples and inserts each into a fresh dict. Returns the
            // i8* handle directly (no out-params).
            if name == "dict_from_pairs" && args.len() == 1 {
                // The runtime reads `data` as `[StrI64Pair]` — a (str, i64)
                // tuple — with no tag to say otherwise. A `[(str, f64)]`
                // therefore stored the double's BIT PATTERN as an i64 (built
                // clean, wrong answer), and a `[(str, str)]` read the value
                // str's `{len,ptr}` as one i64 and died later with a bogus
                // "stack overflow". Same name+arity dispatch hazard as the
                // `arr_*` family: refuse what the lowering cannot represent.
                if !matches!(
                    self.arr_arg_slice_ty(&args[0]),
                    Some(Type::Slice(ref e))
                        if matches!(&**e, Type::Tuple(ts) if ts.len() == 2 && ts[1] == Type::I64)
                ) {
                    self.refuse_from_pairs_elem();
                    return None;
                }
                let pairs = self.emit_expr(&args[0], fn_val)?;
                let i64_ty = self.ir.context.i64_type();
                let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
                let slice_ty = self
                    .ir
                    .context
                    .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
                let slot = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "dfp_s");
                build_wrappers::w_store(&self.ir.builder, slot, pairs);
                let len = build_wrappers::w_load(
                    &self.ir.builder,
                    i64_ty.into(),
                    self.ir
                        .builder
                        .build_struct_gep(slice_ty, slot, 0, "dfp_lp")
                        .unwrap(),
                    "dfp_len",
                )
                .into_int_value();
                let data = build_wrappers::w_load(
                    &self.ir.builder,
                    ptr_ty.into(),
                    self.ir
                        .builder
                        .build_struct_gep(slice_ty, slot, 1, "dfp_dp")
                        .unwrap(),
                    "dfp_data",
                )
                .into_pointer_value();
                let f = self
                    .functions
                    .get("__axon_dict_from_pairs")
                    .copied()
                    .or_else(|| self.ir.module.get_function("__axon_dict_from_pairs"))?;
                return self
                    .ir
                    .builder
                    .build_call(f, &[len.into(), data.into()], "dfp_call")
                    .unwrap()
                    .try_as_basic_value()
                    .basic();
            }
            // dict_values(d) → [i64] (v1 int-valued): the runtime mallocs an
            // i64 array in key-sorted order; codegen wraps it in a {len, ptr}
            // slice. Same out-param shape as dict_keys, but the element is a
            // fixed-width i64 (no per-element malloc), reinterpreted with the
            // dict_get convention.
            if name == "dict_values" && args.len() == 1 {
                let d = self.emit_expr(&args[0], fn_val)?;
                let i64_ty = self.ir.context.i64_type();
                let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
                let slice_ty = self
                    .ir
                    .context
                    .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
                let len_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "dv_len");
                let data_slot =
                    build_wrappers::w_alloca(&self.ir.builder, ptr_ty.into(), "dv_data");
                let f = self
                    .functions
                    .get("__axon_dict_values")
                    .copied()
                    .or_else(|| self.ir.module.get_function("__axon_dict_values"))?;
                self.ir
                    .builder
                    .build_call(f, &[d.into(), len_slot.into(), data_slot.into()], "dv_call")
                    .unwrap();
                let len = build_wrappers::w_load(&self.ir.builder, i64_ty.into(), len_slot, "dv_l")
                    .into_int_value();
                let data =
                    build_wrappers::w_load(&self.ir.builder, ptr_ty.into(), data_slot, "dv_d")
                        .into_pointer_value();
                let out = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "dv_out");
                build_wrappers::w_store(
                    &self.ir.builder,
                    self.ir
                        .builder
                        .build_struct_gep(slice_ty, out, 0, "dv_ol")
                        .unwrap(),
                    len.into(),
                );
                build_wrappers::w_store(
                    &self.ir.builder,
                    self.ir
                        .builder
                        .build_struct_gep(slice_ty, out, 1, "dv_op")
                        .unwrap(),
                    data.into(),
                );
                return Some(build_wrappers::w_load(
                    &self.ir.builder,
                    slice_ty.into(),
                    out,
                    "dv_res",
                ));
            }
            // dict_to_pairs(d) → [(str,i64)] (inverse of dict_from_pairs): the
            // runtime mallocs an array of StrI64Pair tuples; codegen wraps it in
            // a {len, ptr} slice. Identical out-param shape to dict_keys/values;
            // the element-tuple type is set by infer_expr_sem_type.
            if name == "dict_to_pairs" && args.len() == 1 {
                let d = self.emit_expr(&args[0], fn_val)?;
                let i64_ty = self.ir.context.i64_type();
                let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
                let slice_ty = self
                    .ir
                    .context
                    .struct_type(&[i64_ty.into(), ptr_ty.into()], false);
                let len_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "dtp_len");
                let data_slot =
                    build_wrappers::w_alloca(&self.ir.builder, ptr_ty.into(), "dtp_data");
                let f = self
                    .functions
                    .get("__axon_dict_to_pairs")
                    .copied()
                    .or_else(|| self.ir.module.get_function("__axon_dict_to_pairs"))?;
                self.ir
                    .builder
                    .build_call(
                        f,
                        &[d.into(), len_slot.into(), data_slot.into()],
                        "dtp_call",
                    )
                    .unwrap();
                let len =
                    build_wrappers::w_load(&self.ir.builder, i64_ty.into(), len_slot, "dtp_l")
                        .into_int_value();
                let data =
                    build_wrappers::w_load(&self.ir.builder, ptr_ty.into(), data_slot, "dtp_d")
                        .into_pointer_value();
                let out = build_wrappers::w_alloca(&self.ir.builder, slice_ty.into(), "dtp_out");
                build_wrappers::w_store(
                    &self.ir.builder,
                    self.ir
                        .builder
                        .build_struct_gep(slice_ty, out, 0, "dtp_ol")
                        .unwrap(),
                    len.into(),
                );
                build_wrappers::w_store(
                    &self.ir.builder,
                    self.ir
                        .builder
                        .build_struct_gep(slice_ty, out, 1, "dtp_op")
                        .unwrap(),
                    data.into(),
                );
                return Some(build_wrappers::w_load(
                    &self.ir.builder,
                    slice_ty.into(),
                    out,
                    "dtp_res",
                ));
            }
            // dict_map_values(d, f) → Dict: hand the dict handle + the lambda's
            // (fn_ptr, env) to the runtime, which iterates and indirect-calls
            // `i64 f(i8* env, i64 val)` per value (the __axon_spawn callback
            // pattern). Returns the new handle. v1: int-valued.
            if name == "dict_map_values" && args.len() == 2 {
                let d = self.emit_expr(&args[0], fn_val)?;
                let lam = match self.emit_expr(&args[1], fn_val)? {
                    BasicValueEnum::StructValue(s) => s,
                    _ => return None,
                };
                let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
                let fn_raw = build_wrappers::w_extract_value(&self.ir.builder, lam, 0, "dmv_fn")
                    .into_pointer_value();
                let env_raw = build_wrappers::w_extract_value(&self.ir.builder, lam, 1, "dmv_env")
                    .into_pointer_value();
                let fn_p =
                    build_wrappers::w_pointer_cast(&self.ir.builder, fn_raw, ptr_ty, "dmv_fp");
                let env_p =
                    build_wrappers::w_pointer_cast(&self.ir.builder, env_raw, ptr_ty, "dmv_ep");
                let f = self
                    .functions
                    .get("__axon_dict_map_values")
                    .copied()
                    .or_else(|| self.ir.module.get_function("__axon_dict_map_values"))?;
                return self
                    .ir
                    .builder
                    .build_call(f, &[d.into(), fn_p.into(), env_p.into()], "dmv_call")
                    .unwrap()
                    .try_as_basic_value()
                    .basic();
            }
            // dict_filter(d, pred) → Dict: same runtime-callback lowering as
            // dict_map_values, but the predicate is `fn(str key, i64 val) -> bool`
            // (works now that lambda params are typed by annotation) and the
            // runtime keeps each entry iff the call returns non-zero.
            if name == "dict_filter" && args.len() == 2 {
                let d = self.emit_expr(&args[0], fn_val)?;
                // The predicate is `fn(str key, i64 val) -> bool`; hint those
                // param types so an inline `|k, v|` (no annotations) types `k` as
                // the str struct and `v` as i64.
                let i64_ty = self.ir.context.i64_type();
                let i8p = self.ir.context.ptr_type(AddressSpace::default());
                let str_ty = self
                    .ir
                    .context
                    .struct_type(&[i64_ty.into(), i8p.into()], false);
                self.pending_lambda_param_tys = Some(vec![str_ty.into(), i64_ty.into()]);
                let lam = match self.emit_expr(&args[1], fn_val)? {
                    BasicValueEnum::StructValue(s) => s,
                    _ => {
                        self.pending_lambda_param_tys = None;
                        return None;
                    }
                };
                let ptr_ty = self.ir.context.ptr_type(AddressSpace::default());
                let fn_raw = build_wrappers::w_extract_value(&self.ir.builder, lam, 0, "dfl_fn")
                    .into_pointer_value();
                let env_raw = build_wrappers::w_extract_value(&self.ir.builder, lam, 1, "dfl_env")
                    .into_pointer_value();
                let fn_p =
                    build_wrappers::w_pointer_cast(&self.ir.builder, fn_raw, ptr_ty, "dfl_fp");
                let env_p =
                    build_wrappers::w_pointer_cast(&self.ir.builder, env_raw, ptr_ty, "dfl_ep");
                let f = self
                    .functions
                    .get("__axon_dict_filter")
                    .copied()
                    .or_else(|| self.ir.module.get_function("__axon_dict_filter"))?;
                return self
                    .ir
                    .builder
                    .build_call(f, &[d.into(), fn_p.into(), env_p.into()], "dfl_call")
                    .unwrap()
                    .try_as_basic_value()
                    .basic();
            }
            // dict_each(d, f) → (): same runtime-callback as dict_filter but the
            // result is discarded and nothing is returned (side effects only).
            // The predicate `fn(str key, i64 val)` works via the [str,i64] hint.
            if name == "dict_each" && args.len() == 2 {
                let d = self.emit_expr(&args[0], fn_val)?;
                let i64_ty = self.ir.context.i64_type();
                let i8p = self.ir.context.ptr_type(AddressSpace::default());
                let str_ty = self
                    .ir
                    .context
                    .struct_type(&[i64_ty.into(), i8p.into()], false);
                self.pending_lambda_param_tys = Some(vec![str_ty.into(), i64_ty.into()]);
                let lam = match self.emit_expr(&args[1], fn_val)? {
                    BasicValueEnum::StructValue(s) => s,
                    _ => {
                        self.pending_lambda_param_tys = None;
                        return None;
                    }
                };
                let ptr_ty = i8p;
                let fn_raw = build_wrappers::w_extract_value(&self.ir.builder, lam, 0, "dea_fn")
                    .into_pointer_value();
                let env_raw = build_wrappers::w_extract_value(&self.ir.builder, lam, 1, "dea_env")
                    .into_pointer_value();
                let fn_p =
                    build_wrappers::w_pointer_cast(&self.ir.builder, fn_raw, ptr_ty, "dea_fp");
                let env_p =
                    build_wrappers::w_pointer_cast(&self.ir.builder, env_raw, ptr_ty, "dea_ep");
                let f = self
                    .functions
                    .get("__axon_dict_each")
                    .copied()
                    .or_else(|| self.ir.module.get_function("__axon_dict_each"))?;
                self.ir
                    .builder
                    .build_call(f, &[d.into(), fn_p.into(), env_p.into()], "dea_call")
                    .unwrap();
                // Unit-returning: produce a placeholder i64 0 (Unit values are
                // never read; matches how other Unit builtins lower).
                return Some(i64_ty.const_zero().into());
            }
            if name == "dict_inc" && args.len() == 2 {
                let d = self.emit_expr(&args[0], fn_val)?;
                let key = self.emit_expr(&args[1], fn_val)?;
                let f = self
                    .functions
                    .get("__axon_dict_inc")
                    .copied()
                    .or_else(|| self.ir.module.get_function("__axon_dict_inc"))?;
                return self
                    .ir
                    .builder
                    .build_call(f, &[d.into(), key.into()], "dict_inc")
                    .unwrap()
                    .try_as_basic_value()
                    .basic();
            }
            // dict_remove(d, k) → Option<i64> (v1 int-valued): remove + return
            // the prior value. Same out-param + emit_option shape as dict_get.
            if name == "dict_remove" && args.len() == 2 {
                let d = self.emit_expr(&args[0], fn_val)?;
                let key = self.emit_expr(&args[1], fn_val)?;
                let i64_ty = self.ir.context.i64_type();
                let tag_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "dr_tag");
                let pay_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "dr_pay");
                let sl_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "dr_sl");
                let f = self
                    .functions
                    .get("__axon_dict_remove")
                    .copied()
                    .or_else(|| self.ir.module.get_function("__axon_dict_remove"))?;
                let found = self
                    .ir
                    .builder
                    .build_call(
                        f,
                        &[
                            d.into(),
                            key.into(),
                            tag_slot.into(),
                            pay_slot.into(),
                            sl_slot.into(),
                        ],
                        "dr_call",
                    )
                    .unwrap()
                    .try_as_basic_value()
                    .basic()?
                    .into_int_value();
                // Same I-2 soundness guard as dict_get: a removed STR value can't
                // be read back as i64 here — abort loudly rather than miscompute.
                self.emit_dict_nonint_value_guard(found, tag_slot, fn_val, "dict_remove");
                let payload =
                    build_wrappers::w_load(&self.ir.builder, i64_ty.into(), pay_slot, "dr_p")
                        .into_int_value();
                let some_v = self.emit_option(Some(payload.into()), &Type::I64);
                let none_v = self.emit_option(None, &Type::I64);
                let chosen = self
                    .ir
                    .builder
                    .build_select(found, some_v, none_v, "dr_opt")
                    .unwrap();
                return Some(chosen);
            }
            // dict_get_or(d, k, default) → value-or-default. v1: int-valued —
            // calls dict_get's extern and selects payload (found) vs default.
            if name == "dict_get_or" && args.len() == 3 {
                let d = self.emit_expr(&args[0], fn_val)?;
                let key = self.emit_expr(&args[1], fn_val)?;
                let default = self.emit_expr(&args[2], fn_val)?;
                // The lowering `select`s between the found payload and this
                // default, so a non-scalar default reached `build_select` with
                // mismatched operand types — "Invalid operands for select
                // instruction". Unlike dict_set this one fails LOUDLY, but an
                // honest E0910 beats an IR-verifier crash as the user-facing
                // error. (str defaults are handled by the str arm below.)
                if !matches!(default, BasicValueEnum::IntValue(_)) {
                    self.refuse_dict_value("dict_get_or");
                    return None;
                }
                let i64_ty = self.ir.context.i64_type();
                let tag_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "go_tag");
                let pay_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "go_pay");
                let sl_slot = build_wrappers::w_alloca(&self.ir.builder, i64_ty.into(), "go_sl");
                let f = self
                    .functions
                    .get("__axon_dict_get")
                    .copied()
                    .or_else(|| self.ir.module.get_function("__axon_dict_get"))?;
                let found = self
                    .ir
                    .builder
                    .build_call(
                        f,
                        &[
                            d.into(),
                            key.into(),
                            tag_slot.into(),
                            pay_slot.into(),
                            sl_slot.into(),
                        ],
                        "go_call",
                    )
                    .unwrap()
                    .try_as_basic_value()
                    .basic()?
                    .into_int_value();
                // Same I-2 soundness guard as dict_get: a str value can't be read
                // back as i64 here — abort loudly rather than miscompute.
                self.emit_dict_nonint_value_guard(found, tag_slot, fn_val, "dict_get_or");
                let payload =
                    build_wrappers::w_load(&self.ir.builder, i64_ty.into(), pay_slot, "go_p");
                // select(found, payload, default).
                let chosen = self
                    .ir
                    .builder
                    .build_select(found, payload, default, "go_sel")
                    .unwrap();
                return Some(chosen);
            }
        }

        // Array reductions over an i64 slice (`{i64 len, i8* data}`), lowered
        // INLINE as a counted loop (pure IR → works native AND wasm). These had
        // no codegen (E0910). Semantics match the interpreter (interp.rs):
        //   arr_sum_i64(&a)      → Σ elements (0 for empty)
        //   arr_contains(&a, x)  → bool, any element == x
        // The slice arg is `&a`; `&` is a no-op at the LLVM level so it yields
        // the slice value directly. (arr_sum uses a checked add that panics on
        // i64 overflow like `+`, as the interpreter's checked_add does.)
        if let ast::Expr::Ident(name) = callee {
            if name == "arr_sum_i64" && args.len() == 1 {
                if let Some(slice_val) = self.emit_expr(&args[0], fn_val) {
                    return self.emit_arr_i64_loop(slice_val, ArrReduce::Sum, fn_val);
                }
            }
            // ELEMENT-TYPE GUARD (both below): the loop compares i64 elements
            // at an 8-byte stride, so a `[bool]`/`[i32]`/`[str]` array failed IR
            // verification. A statically non-i64 array is refused by element
            // type at the end of this block; an unproven one keeps the old
            // integer path.
            if name == "arr_contains" && args.len() == 2 && !self.arr_arg_elem_is_not_i64(&args[0])
            {
                if let (Some(slice_val), Some(BasicValueEnum::IntValue(n))) = (
                    self.emit_expr(&args[0], fn_val),
                    self.emit_expr(&args[1], fn_val),
                ) {
                    return self.emit_arr_i64_loop(slice_val, ArrReduce::Contains(n), fn_val);
                }
            }
            // arr_index_of(&a, x) → Option<i64>: Some(first index where elem == x),
            // or None. The loop yields the index (or the -1 sentinel for "none");
            // wrap it in Option<i64> here (Some(idx) iff idx != -1), matching the
            // interpreter's `Some(i)`/`None` return — same shape as dict_get.
            if name == "arr_index_of" && args.len() == 2 && !self.arr_arg_elem_is_not_i64(&args[0])
            {
                if let (Some(slice_val), Some(BasicValueEnum::IntValue(n))) = (
                    self.emit_expr(&args[0], fn_val),
                    self.emit_expr(&args[1], fn_val),
                ) {
                    let idx = self
                        .emit_arr_i64_loop(slice_val, ArrReduce::IndexOf(n), fn_val)?
                        .into_int_value();
                    let i64_ty = self.ir.context.i64_type();
                    let found = build_wrappers::w_int_compare(
                        &self.ir.builder,
                        inkwell::IntPredicate::NE,
                        idx,
                        i64_ty.const_int(-1i64 as u64, true),
                        "aio_found",
                    );
                    let some_v = self.emit_option(Some(idx.into()), &Type::I64);
                    let none_v = self.emit_option(None, &Type::I64);
                    let chosen = self
                        .ir
                        .builder
                        .build_select(found, some_v, none_v, "aio_opt")
                        .unwrap();
                    return Some(chosen);
                }
            }
            if (name == "arr_max_i64" || name == "arr_min_i64") && args.len() == 1 {
                if let Some(slice_val) = self.emit_expr(&args[0], fn_val) {
                    let is_max = name == "arr_max_i64";
                    return self.emit_arr_i64_loop(
                        slice_val,
                        ArrReduce::Extreme { is_max },
                        fn_val,
                    );
                }
            }
            if name == "arr_mean_i64" && args.len() == 1 {
                if let Some(slice_val) = self.emit_expr(&args[0], fn_val) {
                    return self.emit_arr_i64_loop(slice_val, ArrReduce::Mean, fn_val);
                }
            }
            if (name == "arr_argmax_i64" || name == "arr_argmin_i64") && args.len() == 1 {
                if let Some(slice_val) = self.emit_expr(&args[0], fn_val) {
                    let is_max = name == "arr_argmax_i64";
                    return self.emit_arr_i64_loop(
                        slice_val,
                        ArrReduce::ArgExtreme { is_max },
                        fn_val,
                    );
                }
            }
            // f64-element reductions: arr_sum_f64 / arr_mean_f64 / arr_max_f64 /
            // arr_min_f64 — same loop shape as the i64 ones but the slice element
            // is f64 (8-byte load/store, float compares).
            // arr_std_f64(&a) → sample standard deviation (n-1 denominator),
            // 0.0 for <2 elements. Two-pass: Σ→mean, then Σ(x-mean)²/(n-1), sqrt.
            if name == "arr_std_f64" && args.len() == 1 {
                if let Some(slice_val) = self.emit_expr(&args[0], fn_val) {
                    return self.emit_arr_f64_std(slice_val, fn_val);
                }
            }
            if (name == "arr_sum_f64"
                || name == "arr_mean_f64"
                || name == "arr_max_f64"
                || name == "arr_min_f64"
                || name == "arr_argmax_f64"
                || name == "arr_argmin_f64")
                && args.len() == 1
            {
                if let Some(slice_val) = self.emit_expr(&args[0], fn_val) {
                    let kind = match name.as_str() {
                        "arr_sum_f64" => ArrReduceF64::Sum,
                        "arr_mean_f64" => ArrReduceF64::Mean,
                        "arr_max_f64" => ArrReduceF64::Extreme { is_max: true },
                        "arr_min_f64" => ArrReduceF64::Extreme { is_max: false },
                        "arr_argmax_f64" => ArrReduceF64::ArgExtreme { is_max: true },
                        _ => ArrReduceF64::ArgExtreme { is_max: false },
                    };
                    return self.emit_arr_f64_loop(slice_val, kind, fn_val);
                }
            }
            // arr_reverse(&a) / arr_take(&a, n) / arr_drop(&a, n) — fresh arrays
            // copied out of `a` (take = first min(n,len); drop = from min(n,len)
            // on). `[i64]` keeps its dedicated i64-stride lowering; every other
            // element type with a native layout copies by that layout (AX-44).
            // Anything still unlowerable is refused by element type, never
            // walked as if its elements were i64 (refuse, never miscompile).
            if (name == "arr_reverse" && args.len() == 1)
                || ((name == "arr_take" || name == "arr_drop") && args.len() == 2)
            {
                let elem = self.arr_arg_elem_ty(&args[0]);
                let errors_before = self.codegen_errors.len();
                let mut why = "the array argument did not lower";
                match &elem {
                    Some(Type::I64) => {
                        if name == "arr_reverse" {
                            if let Some(slice_val) = self.emit_expr(&args[0], fn_val) {
                                if let Some(r) = self.emit_arr_i64_reverse(slice_val, fn_val) {
                                    return Some(r);
                                }
                            }
                        } else if let (Some(slice_val), Some(BasicValueEnum::IntValue(n))) = (
                            self.emit_expr(&args[0], fn_val),
                            self.emit_expr(&args[1], fn_val),
                        ) {
                            let is_take = name == "arr_take";
                            if let Some(r) =
                                self.emit_arr_i64_take_drop(slice_val, n, is_take, fn_val)
                            {
                                return Some(r);
                            }
                        }
                    }
                    Some(inner) => match self.llvm_type(inner) {
                        Some(elem_ty) => {
                            if let Some(slice_val) = self.emit_expr(&args[0], fn_val) {
                                let r = if name == "arr_reverse" {
                                    self.emit_arr_reverse_any(slice_val, inner, elem_ty, fn_val)
                                } else if let Some(BasicValueEnum::IntValue(n)) =
                                    self.emit_expr(&args[1], fn_val)
                                {
                                    let is_take = name == "arr_take";
                                    self.emit_arr_take_drop_any(
                                        slice_val, n, is_take, inner, elem_ty, fn_val,
                                    )
                                } else {
                                    why = "the count argument is not an integer";
                                    None
                                };
                                if let Some(r) = r {
                                    return Some(r);
                                }
                            }
                        }
                        None => why = "the element type has no native layout",
                    },
                    None => why = "the element layout is needed to copy elements",
                }
                if maybe_fn_v.is_none() {
                    // A sub-expression that already reported its own error
                    // needs no second, misleading one here.
                    if self.codegen_errors.len() == errors_before {
                        self.refuse_arr_elem(name, elem.as_ref(), why);
                    }
                    return Some(self.empty_slice_value());
                }
            }
            // arr_push(&a, x) → a ++ [x] (fresh array; input untouched — the
            // interpreter clones the input `Vec` and pushes).
            //
            // `[i64]` keeps its dedicated 8-byte-stride lowering. Every other
            // element type with a native layout (str, f64, bool, sized ints,
            // enums, structs, tuples, nested arrays, Option/Result) goes through
            // `emit_arr_push_any`, which strides by the element layout — the
            // same one array literals and `emit_index` use (AX-44). The element
            // type comes from the array argument, else from the pushed value
            // (`arr_push([], "a")`). With neither known, the pre-generic i64
            // path still takes a non-bool integer, as it always has; anything
            // else is refused by element type (I-2: match the interpreter or
            // refuse honestly).
            if name == "arr_push" && args.len() == 2 {
                let elem = self.arr_arg_elem_ty(&args[0]).or_else(|| {
                    self.infer_expr_sem_type(&args[1])
                        .filter(|t| !Self::type_has_unknown(t))
                });
                let errors_before = self.codegen_errors.len();
                let mut why = "the array argument did not lower";
                match &elem {
                    Some(Type::I64) | None => {
                        if let (Some(slice_val), Some(x)) = (
                            self.emit_expr(&args[0], fn_val),
                            self.emit_expr(&args[1], fn_val),
                        ) {
                            match x {
                                BasicValueEnum::IntValue(x) if x.get_type().get_bit_width() > 1 => {
                                    if let Some(r) = self.emit_arr_i64_push(slice_val, x, fn_val) {
                                        return Some(r);
                                    }
                                }
                                _ => {
                                    why =
                                        "the element layout is needed to store a non-integer value"
                                }
                            }
                        }
                    }
                    Some(inner) => match self.llvm_type(inner) {
                        Some(elem_ty) => {
                            if let Some(slice_val) = self.emit_expr(&args[0], fn_val) {
                                // Build an Option/Result value in the element's
                                // full canonical layout (a bare `None` would
                                // otherwise pick a layout of its own).
                                let saved_oi = self.current_option_inner.clone();
                                let saved_rt = self.current_result_types.clone();
                                match inner {
                                    Type::Option(o) => {
                                        self.current_option_inner = Some((**o).clone())
                                    }
                                    Type::Result(ok, err) => {
                                        self.current_result_types =
                                            Some(((**ok).clone(), (**err).clone()))
                                    }
                                    _ => {}
                                }
                                // The new element must own its buffer: a pushed
                                // array place (`arr_push(rows, row)`) is
                                // snapshotted, as the interpreter's value copy.
                                let x = self.emit_expr_owned(&args[1], fn_val, CopySink::Always);
                                self.current_option_inner = saved_oi;
                                self.current_result_types = saved_rt;
                                if let Some(x) = x {
                                    let x = self.coerce_to_fixed_width(x, inner);
                                    if x.get_type() == elem_ty {
                                        if let Some(r) = self
                                            .emit_arr_push_any(slice_val, x, inner, elem_ty, fn_val)
                                        {
                                            return Some(r);
                                        }
                                    } else {
                                        why = "the pushed value's native layout differs from the \
                                               element slot";
                                    }
                                } else {
                                    why = "the pushed value did not lower";
                                }
                            }
                        }
                        None => why = "the element type has no native layout",
                    },
                }
                if maybe_fn_v.is_none() {
                    if self.codegen_errors.len() == errors_before {
                        self.refuse_arr_elem(name, elem.as_ref(), why);
                    }
                    return Some(self.empty_slice_value());
                }
            }
            // arr_map(&a, |x| ...) / arr_filter(&a, |x| ...) — the first
            // CLOSURE-taking arr_* lowerings. The 2nd arg is a lambda fat-pointer
            // `{i8* fn, i8* env}`; per element we indirect-call `fn(env, elem)`.
            // map → mapped value into the result; filter → keep where pred true.
            // map → mapped value; filter → keep where pred true; take_while →
            // keep the leading pred-true prefix; drop_while → keep from the first
            // pred-false element on. All four share emit_arr_i64_closure (a bool
            // predicate is the i64-widened lambda result, read back as != 0).
            if matches!(
                name.as_str(),
                "arr_map" | "arr_filter" | "arr_take_while" | "arr_drop_while"
            ) && args.len() == 2
                && self.arr_arg_elem_is_i64(&args[0])
            {
                if let (Some(slice_val), Some(BasicValueEnum::StructValue(lam))) = (
                    self.emit_expr(&args[0], fn_val),
                    self.emit_expr(&args[1], fn_val),
                ) {
                    let cmode = match name.as_str() {
                        "arr_map" => ClosureMode::Map,
                        "arr_filter" => ClosureMode::Filter,
                        "arr_take_while" => ClosureMode::TakeWhile,
                        _ => ClosureMode::DropWhile,
                    };
                    if let Some(r) = self.emit_arr_i64_closure(slice_val, lam, cmode, fn_val) {
                        return Some(r);
                    }
                }
            }
            // arr_max_by / arr_min_by(&a, key_fn) → the i64 element maximizing /
            // minimizing the f64 key. key_fn returns f64, transported through the
            // i64 lambda ABI as bitcast bits (recovered with a bitcast back).
            // ELEMENT-TYPE GUARD. `emit_arr_i64_max_by` returns the i64 ELEMENT,
            // so it is only correct for an i64 array. Dispatching on name+arity
            // alone sent `[Struct]` down it too, yielding an i64 where a struct
            // was expected -- the module then failed IR verification with
            // "Incorrect number of arguments passed to called function". Falling
            // through instead reaches the E0910 refusal, which is the parity
            // contract for what native cannot yet lower: refuse, never
            // miscompile. (Struct arrays are the DOCUMENTED use of these two --
            // "returns the ELEMENT, not the key" -- so this is the common case,
            // and it was uncovered because every parity row used an i64 array.)
            if (name == "arr_max_by" || name == "arr_min_by")
                && args.len() == 2
                && self.arr_arg_elem_is_i64(&args[0])
            {
                if let (Some(slice_val), Some(BasicValueEnum::StructValue(lam))) = (
                    self.emit_expr(&args[0], fn_val),
                    self.emit_expr(&args[1], fn_val),
                ) {
                    let is_max = name == "arr_max_by";
                    if let Some(r) = self.emit_arr_i64_max_by(slice_val, lam, is_max, fn_val) {
                        return Some(r);
                    }
                }
            }
            // arr_fold(&a, init, |acc, x| ...) — reduce with a 2-arg i64 closure.
            // acc starts at `init`; per element acc = f(acc, elem). Returns the
            // final i64 acc (no allocation).
            if name == "arr_fold" && args.len() == 3 && self.arr_arg_elem_is_i64(&args[0]) {
                if let (
                    Some(slice_val),
                    Some(BasicValueEnum::IntValue(init)),
                    Some(BasicValueEnum::StructValue(lam)),
                ) = (
                    self.emit_expr(&args[0], fn_val),
                    self.emit_expr(&args[1], fn_val),
                    self.emit_expr(&args[2], fn_val),
                ) {
                    if let Some(r) = self.emit_arr_i64_fold(slice_val, init, lam, fn_val) {
                        return Some(r);
                    }
                }
            }
            // arr_zip_with(a, b, |x, y| ...) — the first TWO-SLICE closure op.
            // result[i] = f(a[i], b[i]) for i in 0..min(len_a, len_b); i64 result.
            if name == "arr_zip_with"
                && args.len() == 3
                && self.arr_arg_elem_is_i64(&args[0])
                && self.arr_arg_elem_is_i64(&args[1])
            {
                if let (Some(a_slice), Some(b_slice), Some(BasicValueEnum::StructValue(lam))) = (
                    self.emit_expr(&args[0], fn_val),
                    self.emit_expr(&args[1], fn_val),
                    self.emit_expr(&args[2], fn_val),
                ) {
                    if let Some(r) = self.emit_arr_i64_zip_with(a_slice, b_slice, lam, fn_val) {
                        return Some(r);
                    }
                }
            }
            // arr_sort_by(&a, |x, y| cmp) — stable merge sort with an i64
            // comparator (negative ⇒ x sorts before y) into a fresh slice.
            if name == "arr_sort_by" && args.len() == 2 && self.arr_arg_elem_is_i64(&args[0]) {
                if let (Some(slice_val), Some(BasicValueEnum::StructValue(lam))) = (
                    self.emit_expr(&args[0], fn_val),
                    self.emit_expr(&args[1], fn_val),
                ) {
                    if let Some(r) = self.emit_arr_i64_sort_by(slice_val, lam, fn_val) {
                        return Some(r);
                    }
                }
            }
            // arr_range(start, end) → [start, start+1, …, end-1] (empty if
            // end<=start). arr_repeat(v, n) → [v; max(0,n)]. Both allocate an
            // i64 slice; no closure.
            if name == "arr_range" && args.len() == 2 {
                if let (
                    Some(BasicValueEnum::IntValue(start)),
                    Some(BasicValueEnum::IntValue(end)),
                ) = (
                    self.emit_expr(&args[0], fn_val),
                    self.emit_expr(&args[1], fn_val),
                ) {
                    return self.emit_arr_i64_range(start, end, fn_val);
                }
            }
            if name == "arr_repeat" && args.len() == 2 {
                match (
                    self.emit_expr(&args[0], fn_val),
                    self.emit_expr(&args[1], fn_val),
                ) {
                    (Some(BasicValueEnum::IntValue(v)), Some(BasicValueEnum::IntValue(n))) => {
                        return self.emit_arr_i64_repeat(v, n, fn_val);
                    }
                    (Some(BasicValueEnum::FloatValue(v)), Some(BasicValueEnum::IntValue(n))) => {
                        return self.emit_arr_f64_repeat(v, n, fn_val);
                    }
                    _ => {}
                }
            }
            // arr_concat(a, b) → a ++ b: the same lowering as array `+`, for
            // any element type with a native layout.
            if name == "arr_concat" && args.len() == 2 {
                let slice_ty = self
                    .arr_arg_slice_ty(&args[0])
                    .or_else(|| self.arr_arg_slice_ty(&args[1]))
                    .or_else(|| self.infer_expr_sem_type(&args[0]))
                    .or_else(|| self.infer_expr_sem_type(&args[1]));
                if let Some(Type::Slice(inner)) = slice_ty {
                    if let (Some(a_slice), Some(b_slice)) = (
                        self.emit_expr(&args[0], fn_val),
                        self.emit_expr(&args[1], fn_val),
                    ) {
                        if let Some(v) = self.emit_arr_concat_any(a_slice, b_slice, &inner, fn_val)
                        {
                            return Some(v);
                        }
                    }
                }
            }
            // arr_unique(&a) → first occurrence of each value (O(n²) seen-scan).
            if name == "arr_unique" && args.len() == 1 && self.arr_arg_elem_is_i64(&args[0]) {
                if let Some(slice_val) = self.emit_expr(&args[0], fn_val) {
                    return self.emit_arr_i64_unique(slice_val, fn_val);
                }
            }
            // arr_enumerate(&a) → [(i, a[i])] : a slice of {i64 idx, i64 val}
            // tuples (16-byte stride). The first nested/tuple-element arr_*.
            if name == "arr_enumerate" && args.len() == 1 && self.arr_arg_elem_is_i64(&args[0]) {
                if let Some(slice_val) = self.emit_expr(&args[0], fn_val) {
                    return self.emit_arr_i64_enumerate(slice_val, fn_val);
                }
            }
            // arr_zip(a, b) → [(a[i], b[i])] for i in 0..min(len) : a slice of
            // {i64, i64} tuples (16-byte stride).
            if name == "arr_zip"
                && args.len() == 2
                && self.arr_arg_elem_is_i64(&args[0])
                && self.arr_arg_elem_is_i64(&args[1])
            {
                if let (Some(a_slice), Some(b_slice)) = (
                    self.emit_expr(&args[0], fn_val),
                    self.emit_expr(&args[1], fn_val),
                ) {
                    return self.emit_arr_i64_zip(a_slice, b_slice, fn_val);
                }
            }
            // arr_flatten(&a) — [[i64]] → [i64]. Outer slice has 16-byte
            // {i64 len, ptr} slice-struct elements; concatenate all inner i64s.
            if name == "arr_flatten" && args.len() == 1 && self.arr_arg_elem_is_i64_slice(&args[0])
            {
                if let Some(slice_val) = self.emit_expr(&args[0], fn_val) {
                    return self.emit_arr_i64_flatten(slice_val, fn_val);
                }
            }
            // arr_chunk(&a, n) — [i64] → [[i64]] in chunks of n (last may be
            // shorter). n<=0 → exit(101) panic. Each chunk is a fresh slice.
            if name == "arr_chunk" && args.len() == 2 && self.arr_arg_elem_is_i64(&args[0]) {
                if let (Some(slice_val), Some(BasicValueEnum::IntValue(n))) = (
                    self.emit_expr(&args[0], fn_val),
                    self.emit_expr(&args[1], fn_val),
                ) {
                    return self.emit_arr_i64_chunk(slice_val, n, fn_val);
                }
            }
            // arr_partition(&a, |x| pred) → ([yes], [no]): a tuple of two i64
            // slices — elements where the predicate is true / false.
            if name == "arr_partition" && args.len() == 2 && self.arr_arg_elem_is_i64(&args[0]) {
                if let (Some(slice_val), Some(BasicValueEnum::StructValue(lam))) = (
                    self.emit_expr(&args[0], fn_val),
                    self.emit_expr(&args[1], fn_val),
                ) {
                    return self.emit_arr_i64_partition(slice_val, lam, fn_val);
                }
            }
            // arr_find(&a, |x| pred) → Option<i64>: the first element satisfying
            // the predicate (Some), else None.
            if name == "arr_find" && args.len() == 2 && self.arr_arg_elem_is_i64(&args[0]) {
                if let (Some(slice_val), Some(BasicValueEnum::StructValue(lam))) = (
                    self.emit_expr(&args[0], fn_val),
                    self.emit_expr(&args[1], fn_val),
                ) {
                    return self.emit_arr_i64_find(slice_val, lam, fn_val);
                }
            }
            // arr_count_if / arr_all / arr_any — predicate reductions over an i64
            // slice. count_if → i64 count of true; all → i1 (false on first
            // false, short-circuits); any → i1 (true on first true).
            // ELEMENT-TYPE GUARD: `emit_arr_i64_pred` walks the slice as i64
            // elements, so a `[Struct]` array read garbage and returned a wrong
            // ANSWER (interp=2/native=0 for count_if; any=true/false) — a silent
            // miscompile, worse than the invalid IR the `arr_max_by` sibling
            // produced. Falling through reaches the E0910 refusal: refuse,
            // never miscompile.
            if (name == "arr_count_if" || name == "arr_all" || name == "arr_any")
                && args.len() == 2
                && self.arr_arg_elem_is_i64(&args[0])
            {
                if let (Some(slice_val), Some(BasicValueEnum::StructValue(lam))) = (
                    self.emit_expr(&args[0], fn_val),
                    self.emit_expr(&args[1], fn_val),
                ) {
                    let kind = match name.as_str() {
                        "arr_count_if" => PredReduce::Count,
                        "arr_all" => PredReduce::All,
                        _ => PredReduce::Any,
                    };
                    if let Some(r) = self.emit_arr_i64_pred(slice_val, lam, kind, fn_val) {
                        return Some(r);
                    }
                }
            }
            // Every remaining `arr_*` lowering above handles only `[i64]`
            // arrays (`[[i64]]` for `arr_flatten`): they compare elements as
            // i64 or call an i64-ABI closure per element. Reaching here with a
            // statically known other element type means that gate turned it
            // away. Refuse by ELEMENT TYPE (AX-44): the builtin does lower for
            // `[i64]`, so "builtin not yet supported" would be false.
            if maybe_fn_v.is_none() {
                let (arrays, returns_slice): (&[usize], bool) = match name.as_str() {
                    "arr_zip" | "arr_zip_with" => (&[0, 1], true),
                    "arr_unique" | "arr_enumerate" | "arr_chunk" | "arr_map" | "arr_filter"
                    | "arr_take_while" | "arr_drop_while" | "arr_sort_by" | "arr_flatten" => {
                        (&[0], true)
                    }
                    "arr_partition" | "arr_find" | "arr_max_by" | "arr_min_by" | "arr_count_if"
                    | "arr_all" | "arr_any" | "arr_fold" | "arr_contains" | "arr_index_of" => {
                        (&[0], false)
                    }
                    _ => (&[], false),
                };
                let lowered = if name == "arr_flatten" {
                    Type::Slice(Box::new(Type::I64))
                } else {
                    Type::I64
                };
                let other = arrays
                    .iter()
                    .filter_map(|&i| args.get(i))
                    .filter_map(|a| self.arr_arg_elem_ty(a))
                    .find(|e| *e != lowered);
                if let Some(elem) = other {
                    let why = format!(
                        "its native lowering handles only `[{}]` arrays",
                        lowered.display()
                    );
                    self.refuse_arr_elem(name, Some(&elem), &why);
                    // A placeholder of the builtin's result type, so emission
                    // continues without secondary errors (the build aborts).
                    let i64_zero: BasicValueEnum<'ctx> =
                        self.ir.context.i64_type().const_zero().into();
                    return Some(match name.as_str() {
                        _ if returns_slice => self.empty_slice_value(),
                        "arr_contains" | "arr_all" | "arr_any" => {
                            self.ir.context.bool_type().const_zero().into()
                        }
                        "arr_index_of" => self.emit_option(None, &Type::I64),
                        "arr_find" => self.emit_option(None, &elem),
                        "arr_max_by" | "arr_min_by" => {
                            self.llvm_type(&elem).map_or(i64_zero, |t| t.const_zero())
                        }
                        "arr_partition" => {
                            let e = self.empty_slice_value();
                            self.ir.context.const_struct(&[e, e], false).into()
                        }
                        _ => i64_zero,
                    });
                }
            }
        }

        // ── R17 HAL builtin inline lowering ────────────────────────────────────
        // These builtins are substrate-only and have no axon-rt extern; they
        // lower directly to LLVM inttoptr / volatile load / volatile store /
        // inline asm intrinsics.  They are inserted here (before the E0910
        // honest-error gate) so maybe_fn_v.is_none() doesn't fire for them.
        if let ast::Expr::Ident(name) = callee {
            let ptr_ty_opaque = self.ir.context.ptr_type(AddressSpace::default());
            match name.as_str() {
                "ptr_from_addr" if args.len() == 1 => {
                    // ptr_from_addr(addr: u64) -> opaque ptr (u64)
                    // Lower as: bitcast the i64 integer to an opaque ptr, then
                    // ptrtoint back to i64 so the type system stays uniform.
                    if let Some(addr_val) = self.emit_expr(&args[0], fn_val) {
                        let addr_int = addr_val.into_int_value();
                        let ptr_val = self
                            .ir
                            .builder
                            .build_int_to_ptr(addr_int, ptr_ty_opaque, "hal_ptr")
                            .unwrap();
                        // Return as i64 (our opaque pointer representation)
                        let as_int = self
                            .ir
                            .builder
                            .build_ptr_to_int(ptr_val, self.ir.context.i64_type(), "hal_addr")
                            .unwrap();
                        return Some(as_int.into());
                    }
                }
                "volatile_load_u8" | "volatile_load_u16" | "volatile_load_u32"
                | "volatile_load_u64"
                    if args.len() == 1 =>
                {
                    let elem_ty = match name.as_str() {
                        "volatile_load_u8" => self.ir.context.i8_type(),
                        "volatile_load_u16" => self.ir.context.i16_type(),
                        "volatile_load_u32" => self.ir.context.i32_type(),
                        _ => self.ir.context.i64_type(),
                    };
                    if let Some(addr_val) = self.emit_expr(&args[0], fn_val) {
                        let addr_int = addr_val.into_int_value();
                        let ptr = self
                            .ir
                            .builder
                            .build_int_to_ptr(addr_int, ptr_ty_opaque, "vl_ptr")
                            .unwrap();
                        let load = self.ir.builder.build_load(elem_ty, ptr, "vload").unwrap();
                        if let Some(i) = load.as_instruction_value() {
                            i.set_volatile(true).unwrap();
                        }
                        // Zero-extend to i64 for the value stack.
                        let ext = self
                            .ir
                            .builder
                            .build_int_z_extend(
                                load.into_int_value(),
                                self.ir.context.i64_type(),
                                "vl_ext",
                            )
                            .unwrap();
                        return Some(ext.into());
                    }
                }
                "volatile_store_u8" | "volatile_store_u16" | "volatile_store_u32"
                | "volatile_store_u64"
                    if args.len() == 2 =>
                {
                    let elem_ty = match name.as_str() {
                        "volatile_store_u8" => self.ir.context.i8_type(),
                        "volatile_store_u16" => self.ir.context.i16_type(),
                        "volatile_store_u32" => self.ir.context.i32_type(),
                        _ => self.ir.context.i64_type(),
                    };
                    if let (Some(addr_val), Some(data_val)) = (
                        self.emit_expr(&args[0], fn_val),
                        self.emit_expr(&args[1], fn_val),
                    ) {
                        let addr_int = addr_val.into_int_value();
                        let ptr = self
                            .ir
                            .builder
                            .build_int_to_ptr(addr_int, ptr_ty_opaque, "vs_ptr")
                            .unwrap();
                        // Truncate the i64 data value to the target width.
                        let trunc = self
                            .ir
                            .builder
                            .build_int_truncate(data_val.into_int_value(), elem_ty, "vs_trunc")
                            .unwrap();
                        let store = self.ir.builder.build_store(ptr, trunc).unwrap();
                        store.set_volatile(true).unwrap();
                        return Some(self.ir.context.i64_type().const_zero().into());
                    }
                }
                "hlt" if args.is_empty() => {
                    self.emit_inline_asm("hlt", "", "", "memory");
                    return Some(self.ir.context.i64_type().const_zero().into());
                }
                "cli" if args.is_empty() => {
                    self.emit_inline_asm("cli", "", "", "memory");
                    return Some(self.ir.context.i64_type().const_zero().into());
                }
                "sti" if args.is_empty() => {
                    self.emit_inline_asm("sti", "", "", "memory");
                    return Some(self.ir.context.i64_type().const_zero().into());
                }
                // R17 Slice 1: x86 I/O port access via inline asm
                "port_out_u8" if args.len() == 2 => {
                    if let (Some(port_v), Some(val_v)) = (
                        self.emit_expr(&args[0], fn_val),
                        self.emit_expr(&args[1], fn_val),
                    ) {
                        let i16_ty = self.ir.context.i16_type();
                        let i8_ty = self.ir.context.i8_type();
                        let void_ty = self.ir.context.void_type();
                        let port_t = self
                            .ir
                            .builder
                            .build_int_truncate(port_v.into_int_value(), i16_ty, "port16")
                            .unwrap();
                        let val_t = self
                            .ir
                            .builder
                            .build_int_truncate(val_v.into_int_value(), i8_ty, "val8")
                            .unwrap();
                        // outb %al, %dx  (AT&T: src, dst)
                        let fn_ty = void_ty.fn_type(&[i16_ty.into(), i8_ty.into()], false);
                        let asm_ptr = self.ir.context.create_inline_asm(
                            fn_ty,
                            "outb $1, $0".to_string(),
                            "{dx},{al},~{memory}".to_string(),
                            true,
                            false,
                            None,
                            false,
                        );
                        self.ir
                            .builder
                            .build_indirect_call(
                                fn_ty,
                                asm_ptr,
                                &[port_t.into(), val_t.into()],
                                "outb",
                            )
                            .unwrap();
                        return Some(self.ir.context.i64_type().const_zero().into());
                    }
                }
                "port_in_u8" if args.len() == 1 => {
                    if let Some(port_v) = self.emit_expr(&args[0], fn_val) {
                        let i16_ty = self.ir.context.i16_type();
                        let i8_ty = self.ir.context.i8_type();
                        let i64_ty = self.ir.context.i64_type();
                        let port_t = self
                            .ir
                            .builder
                            .build_int_truncate(port_v.into_int_value(), i16_ty, "port16")
                            .unwrap();
                        // inb %dx, %al  (AT&T: src, dst)
                        let fn_ty = i8_ty.fn_type(&[i16_ty.into()], false);
                        let asm_ptr = self.ir.context.create_inline_asm(
                            fn_ty,
                            "inb $1, $0".to_string(),
                            "={al},{dx},~{memory}".to_string(),
                            true,
                            false,
                            None,
                            false,
                        );
                        let call = self
                            .ir
                            .builder
                            .build_indirect_call(fn_ty, asm_ptr, &[port_t.into()], "inb")
                            .unwrap();
                        let i8_result = call.try_as_basic_value().basic().unwrap().into_int_value();
                        let ext = self
                            .ir
                            .builder
                            .build_int_z_extend(i8_result, i64_ty, "port_in_ext")
                            .unwrap();
                        return Some(ext.into());
                    }
                }
                // `lidt (%0)` — load the IDT register from a 10-byte IDTR
                // structure (2-byte limit, 8-byte base) at the given address.
                // A general-purpose register constraint ("r"), not a fixed
                // register like port I/O's {dx}/{al} — any GPR can hold a
                // pointer for register-indirect addressing. `~{memory}` since
                // it changes how subsequent memory accesses (interrupts) are
                // dispatched, even though it doesn't itself touch memory
                // through this operand.
                "lidt" if args.len() == 1 => {
                    if let Some(addr_v) = self.emit_expr(&args[0], fn_val) {
                        let i64_ty = self.ir.context.i64_type();
                        let void_ty = self.ir.context.void_type();
                        let fn_ty = void_ty.fn_type(&[i64_ty.into()], false);
                        let asm_ptr = self.ir.context.create_inline_asm(
                            fn_ty,
                            "lidt ($0)".to_string(),
                            "r,~{memory}".to_string(),
                            true,
                            false,
                            None,
                            false,
                        );
                        self.ir
                            .builder
                            .build_indirect_call(fn_ty, asm_ptr, &[addr_v.into()], "lidt")
                            .unwrap();
                        return Some(self.ir.context.i64_type().const_zero().into());
                    }
                }
                // ── R25: Zephyr console hook ──────────────────────────────────
                // `zephyr_console_putc(b)` lowers to a call to the extern C symbol
                // `void axon_console_putc(int)` which the Zephyr application
                // provides (typically a `printk("%c", b)` wrapper). This is the
                // architecture-neutral console primitive used when an Axon
                // freestanding object links INTO a Zephyr app on ARM Cortex-M
                // (or any Zephyr target) — the console is a Zephyr driver, not a
                // fixed x86 I/O port. The i64 byte is truncated to i32 for the C
                // `int` ABI.
                "zephyr_console_putc" if args.len() == 1 => {
                    if let Some(byte_v) = self.emit_expr(&args[0], fn_val) {
                        let i32_ty = self.ir.context.i32_type();
                        let void_ty = self.ir.context.void_type();
                        let putc_fn = self
                            .ir
                            .module
                            .get_function("axon_console_putc")
                            .unwrap_or_else(|| {
                                let fn_ty = void_ty.fn_type(&[i32_ty.into()], false);
                                self.ir
                                    .module
                                    .add_function("axon_console_putc", fn_ty, None)
                            });
                        let byte_i32 = self
                            .ir
                            .builder
                            .build_int_truncate(byte_v.into_int_value(), i32_ty, "putc_b")
                            .unwrap();
                        self.ir
                            .builder
                            .build_call(putc_fn, &[byte_i32.into()], "putc")
                            .unwrap();
                        return Some(self.ir.context.i64_type().const_zero().into());
                    }
                }
                // ── R17 §12 Q7: fn_addr ─────────────────────────────────────────
                // Resolves once at compile time (see fn_addr_target's own doc comment
                // for why this is not goal_run-style runtime dispatch): the target
                // fn's LLVM global value, cast to a plain i64 address via ptrtoint —
                // the same "take a function's address" primitive codegen/asi.rs
                // already uses internally for adaptive-fn registration, now exposed
                // to substrate .ax source.
                "fn_addr" if args.len() == 1 => {
                    if let Some(target_fn) = self.fn_addr_target(&args[0]) {
                        let i64_ty = self.ir.context.i64_type();
                        let ptr_val = target_fn.as_global_value().as_pointer_value();
                        let addr = self
                            .ir
                            .builder
                            .build_ptr_to_int(ptr_val, i64_ty, "fn_addr")
                            .unwrap();
                        return Some(addr.into());
                    }
                    return Some(self.ir.context.i64_type().const_zero().into());
                }
                // ── R17 Slice 2: SMP atomics ───────────────────────────────────
                // Each lowers to the real LLVM atomic with the named memory order.
                // The ordering arg MUST be a compile-time integer literal (the
                // memory order is fixed in the instruction, never a runtime value)
                // → E1706 otherwise.
                "atomic_load_i64" if args.len() == 2 => {
                    if let Some(ord) = self.atomic_ordering_arg(&args[1], name) {
                        if let Some(addr_val) = self.emit_expr(&args[0], fn_val) {
                            let i64_ty = self.ir.context.i64_type();
                            let ptr = self
                                .ir
                                .builder
                                .build_int_to_ptr(
                                    addr_val.into_int_value(),
                                    i64_ty.get_context().ptr_type(AddressSpace::default()),
                                    "atomic_ptr",
                                )
                                .unwrap();
                            let load = self
                                .ir
                                .builder
                                .build_load(i64_ty, ptr, "atomic_load")
                                .unwrap();
                            if let Some(inst) = load.as_instruction_value() {
                                inst.set_alignment(8).unwrap();
                                inst.set_atomic_ordering(ord).unwrap();
                            }
                            return Some(load);
                        }
                    }
                    return Some(self.ir.context.i64_type().const_zero().into());
                }
                "atomic_store_i64" if args.len() == 3 => {
                    if let Some(ord) = self.atomic_ordering_arg(&args[2], name) {
                        if let (Some(addr_val), Some(data_val)) = (
                            self.emit_expr(&args[0], fn_val),
                            self.emit_expr(&args[1], fn_val),
                        ) {
                            let i64_ty = self.ir.context.i64_type();
                            let ptr = self
                                .ir
                                .builder
                                .build_int_to_ptr(
                                    addr_val.into_int_value(),
                                    i64_ty.get_context().ptr_type(AddressSpace::default()),
                                    "atomic_ptr",
                                )
                                .unwrap();
                            let store = self
                                .ir
                                .builder
                                .build_store(ptr, data_val.into_int_value())
                                .unwrap();
                            store.set_alignment(8).unwrap();
                            store.set_atomic_ordering(ord).unwrap();
                        }
                    }
                    return Some(self.ir.context.i64_type().const_zero().into());
                }
                "atomic_fetch_add_i64" if args.len() == 3 => {
                    if let Some(ord) = self.atomic_ordering_arg(&args[2], name) {
                        if let (Some(addr_val), Some(delta_val)) = (
                            self.emit_expr(&args[0], fn_val),
                            self.emit_expr(&args[1], fn_val),
                        ) {
                            let i64_ty = self.ir.context.i64_type();
                            let ptr = self
                                .ir
                                .builder
                                .build_int_to_ptr(
                                    addr_val.into_int_value(),
                                    i64_ty.get_context().ptr_type(AddressSpace::default()),
                                    "atomic_ptr",
                                )
                                .unwrap();
                            let prior = self
                                .ir
                                .builder
                                .build_atomicrmw(
                                    inkwell::AtomicRMWBinOp::Add,
                                    ptr,
                                    delta_val.into_int_value(),
                                    ord,
                                )
                                .unwrap();
                            return Some(prior.into());
                        }
                    }
                    return Some(self.ir.context.i64_type().const_zero().into());
                }
                "atomic_cas_i64" if args.len() == 4 => {
                    if let Some(ord) = self.atomic_ordering_arg(&args[3], name) {
                        if let (Some(addr_val), Some(exp_val), Some(des_val)) = (
                            self.emit_expr(&args[0], fn_val),
                            self.emit_expr(&args[1], fn_val),
                            self.emit_expr(&args[2], fn_val),
                        ) {
                            let i64_ty = self.ir.context.i64_type();
                            let ptr = self
                                .ir
                                .builder
                                .build_int_to_ptr(
                                    addr_val.into_int_value(),
                                    i64_ty.get_context().ptr_type(AddressSpace::default()),
                                    "atomic_ptr",
                                )
                                .unwrap();
                            // cmpxchg requires the failure ordering to be no
                            // stronger than success and not release/acq_rel; use
                            // Monotonic as the conservative failure order.
                            let res = self
                                .ir
                                .builder
                                .build_cmpxchg(
                                    ptr,
                                    exp_val.into_int_value(),
                                    des_val.into_int_value(),
                                    ord,
                                    inkwell::AtomicOrdering::Monotonic,
                                )
                                .unwrap();
                            // cmpxchg yields { iN old, i1 success }; return the
                            // OLD value (== expected iff the swap happened).
                            let old = self
                                .ir
                                .builder
                                .build_extract_value(res, 0, "cas_old")
                                .unwrap();
                            return Some(old);
                        }
                    }
                    return Some(self.ir.context.i64_type().const_zero().into());
                }
                _ => {}
            }
        }

        // Honest-error guard: if the callee is a KNOWN builtin (in the BUILTINS
        // table) that reached here unresolved — no registered LLVM fn and no
        // inline lowering above — it has no native codegen. Emitting None here
        // would silently drop the call and yield a 0/garbage value (the
        // arr_*/dict_* "returns 0 natively" divergence class). Record a hard
        // error so the build pipeline aborts instead of shipping a wrong binary.
        if maybe_fn_v.is_none() {
            if let ast::Expr::Ident(name) = callee {
                if crate::builtins::BUILTINS
                    .iter()
                    .any(|b| b.name == name.as_str())
                {
                    let msg = format!(
                        "codegen error [E0910]: builtin `{name}` is not yet supported by the \
                         native codegen backend (it runs under the interpreter — use `axon run`). \
                         Building it would silently compute a wrong value."
                    );
                    self.record_error(msg);
                    // Return a zero of a best-effort type so emission continues
                    // (the build aborts afterward on codegen_errors); this avoids
                    // a cascade of confusing secondary diagnostics.
                    return Some(self.ir.context.i64_type().const_zero().into());
                }
            }
        }

        // native-parity NP-3: a call by name that still resolves to nothing (a
        // generic fn mono could not rename to an instance) is refused. The
        // `?` below used to drop it silently, so the program ran on without it.
        if maybe_fn_v.is_none() {
            if let ast::Expr::Ident(name) = callee {
                self.record_error(format!(
                    "codegen error [E0910]: native codegen could not resolve the call to `{name}` \
                     (a generic fn used at several types?); building it would silently drop the \
                     call. The interpreter supports it; run under `axon run`."
                ));
                return Some(self.ir.context.i64_type().const_zero().into());
            }
        }

        // Resolve the callee to an LLVM FunctionValue (direct call).
        let fn_v = maybe_fn_v?;

        // Get declared parameter types to coerce mismatched integer widths.
        // `None` marks a metadata parameter, which no Axon or runtime fn has.
        let param_tys: Vec<Option<BasicTypeEnum<'ctx>>> = fn_v
            .get_type()
            .get_param_types()
            .into_iter()
            .map(|t| BasicTypeEnum::try_from(t).ok())
            .collect();

        // Get Axon-level param types for DynTrait coercion.
        let axon_params: Vec<ast::AxonType> = if let ast::Expr::Ident(name) = callee {
            self.fn_axon_params.get(name).cloned().unwrap_or_default()
        } else {
            Vec::new()
        };

        let mut arg_vals: Vec<BasicMetadataValueEnum<'ctx>> = Vec::new();
        for (i, a) in args.iter().enumerate() {
            // Check for DynTrait coercion: concrete type → fat pointer.
            let axon_param_ty = axon_params.get(i);
            let is_dyn_param = matches!(axon_param_ty, Some(ast::AxonType::DynTrait(_)));

            // Set the Option/Result type context from the DECLARED param type so a
            // bare `None` / `Ok(..)`/`Err(..)` argument builds the param's full
            // canonical layout — otherwise `g(None)` where `g(o: Option<str>)`
            // emits `{i1,i64}` and fails IR verification against the `{i1,ptr}`
            // param. Restored at the end of this iteration.
            let saved_oi_arg = self.current_option_inner.clone();
            let saved_rt_arg = self.current_result_types.clone();
            if let Some(pt) = axon_param_ty {
                match self.axon_type_to_semantic(pt) {
                    Type::Option(inner) => self.current_option_inner = Some(*inner),
                    Type::Result(ok, err) => self.current_result_types = Some((*ok, *err)),
                    _ => {}
                }
            }

            if is_dyn_param {
                let trait_name = match axon_param_ty {
                    Some(ast::AxonType::DynTrait(t)) => t.clone(),
                    _ => unreachable!(),
                };
                // Get the concrete argument's type to find the right vtable.
                let arg_sem_ty = self.infer_expr_sem_type(a);
                let type_name = match &arg_sem_ty {
                    Some(Type::Struct(n)) | Some(Type::Enum(n)) => Some(n.clone()),
                    _ => None,
                };

                if let Some(type_name) = type_name {
                    let vtable_key = (trait_name.clone(), type_name.clone());
                    if let Some(vtable_global) = self.vtable_globals.get(&vtable_key).copied() {
                        let concrete_val = self.emit_expr(a, fn_val);
                        if let Some(val) = concrete_val {
                            // Alloca the concrete value; store it so we have a data ptr.
                            let concrete_llvm_ty = val.get_type();
                            let data_alloca = build_wrappers::w_alloca(
                                &self.ir.builder,
                                concrete_llvm_ty,
                                "dyn_data",
                            );
                            build_wrappers::w_store(&self.ir.builder, data_alloca, val);

                            // Build fat pointer { data_ptr, vtable_ptr }.
                            let i8_ptr = self.ir.context.ptr_type(AddressSpace::default());
                            let fat_ty = self
                                .ir
                                .context
                                .struct_type(&[i8_ptr.into(), i8_ptr.into()], false);
                            let fat_undef = fat_ty.get_undef();

                            let data_cast = build_wrappers::w_pointer_cast(
                                &self.ir.builder,
                                data_alloca,
                                i8_ptr,
                                "data_cast",
                            );
                            let vtbl_ptr = vtable_global.as_pointer_value();
                            let vtbl_cast = build_wrappers::w_pointer_cast(
                                &self.ir.builder,
                                vtbl_ptr,
                                i8_ptr,
                                "vtbl_cast",
                            );

                            let fat0 = build_wrappers::w_insert_value(
                                &self.ir.builder,
                                fat_undef,
                                data_cast.into(),
                                0,
                                "fat0",
                            );
                            let fat1 = build_wrappers::w_insert_value(
                                &self.ir.builder,
                                fat0.into_struct_value(),
                                vtbl_cast.into(),
                                1,
                                "fat1",
                            );
                            // AggregateValueEnum → StructValue → BasicMetadataValueEnum
                            arg_vals
                                .push(BasicValueEnum::StructValue(fat1.into_struct_value()).into());
                            continue;
                        }
                    }
                }
                // Fallthrough: emit arg as-is if coercion wasn't possible.
                // Same rule as the non-dyn path below — an argument that fails
                // to emit must SINK the call, not quietly shorten its argument
                // list (which the IR verifier reports as a wrong argument
                // count, naming neither the call nor the file).
                match self.emit_expr(a, fn_val) {
                    Some(v) => arg_vals.push(v.into()),
                    None => {
                        let msg = format!(
                            "codegen error [E0910]: argument {} of the call to `{}` could not \
                             be lowered by native codegen, so the call cannot be emitted. The \
                             interpreter supports it; run under `axon run`.",
                            i + 1,
                            fn_v.get_name().to_string_lossy()
                        );
                        self.record_error(msg);
                        return None;
                    }
                }
                continue;
            }

            // AX-08: a `&mut [T]` parameter receives the ADDRESS of the
            // caller's slot, so the callee's writes (and reborrows) land in it.
            if matches!(axon_param_ty, Some(ast::AxonType::RefMut(_))) {
                let slot = match a {
                    ast::Expr::UnaryOp {
                        op: ast::UnaryOp::RefMut,
                        operand,
                    } => match operand.as_ref() {
                        ast::Expr::Ident(n) => self.locals.get(n).map(|(p, _)| *p),
                        _ => None,
                    },
                    _ => None,
                };
                let Some(slot) = slot else {
                    let msg = format!(
                        "codegen error [E0910]: argument {} of the call to `{}` must be \
                         `&mut` of a local variable to bind a `&mut [T]` parameter natively.",
                        i + 1,
                        fn_v.get_name().to_string_lossy()
                    );
                    self.record_error(msg);
                    return None;
                };
                arg_vals.push(slot.into());
                self.current_option_inner = saved_oi_arg;
                self.current_result_types = saved_rt_arg;
                continue;
            }
            let val = match self.emit_expr(a, fn_val) {
                Some(v) => v,
                // `continue` DROPPED the argument and emitted the call with a
                // short argument list — `call void @println()` with no args,
                // which dies in the IR verifier as "Incorrect number of
                // arguments passed to called function!", naming neither the
                // call nor the file. (Three shipped examples died exactly this
                // way.) Same family as the struct/param/return desyncs: a
                // filtered list joined by position against an unfiltered one.
                // The sub-expression that failed already pushed its own
                // codegen error in most cases; add one naming THIS call so the
                // report says where, and bail rather than emit a short call.
                None => {
                    let msg = format!(
                        "codegen error [E0910]: argument {} of the call to `{}` could not be \
                         lowered by native codegen, so the call cannot be emitted. The \
                         interpreter supports it; run under `axon run`.",
                        i + 1,
                        fn_v.get_name().to_string_lossy()
                    );
                    self.record_error(msg);
                    return None;
                }
            };
            // Coerce argument types to match declared parameter types.
            let expected_ty = param_tys.get(i).copied().flatten();
            let coerced = match (expected_ty, val) {
                // int width mismatch: truncate or extend (zext for unsigned, sext for signed)
                (Some(BasicTypeEnum::IntType(exp_int)), BasicValueEnum::IntValue(iv)) => {
                    let actual = iv.get_type().get_bit_width();
                    let expect = exp_int.get_bit_width();
                    if actual > expect {
                        build_wrappers::w_int_truncate(&self.ir.builder, iv, exp_int, "trunc")
                            .into()
                    } else if actual < expect {
                        let sem_ty = self.infer_expr_sem_type(a);
                        let is_unsigned = matches!(
                            sem_ty,
                            Some(Type::U8) | Some(Type::U16) | Some(Type::U32) | Some(Type::U64)
                        );
                        if is_unsigned {
                            build_wrappers::w_int_z_extend(&self.ir.builder, iv, exp_int, "zext")
                                .into()
                        } else {
                            build_wrappers::w_int_s_extend(&self.ir.builder, iv, exp_int, "sext")
                                .into()
                        }
                    } else {
                        val
                    }
                }
                // float → int: e.g. to_str(f64_val) where to_str takes i64
                (Some(BasicTypeEnum::IntType(exp_int)), BasicValueEnum::FloatValue(fv)) => {
                    build_wrappers::w_float_to_signed_int(&self.ir.builder, fv, exp_int, "ftoi")
                        .into()
                }
                // int → float
                (Some(BasicTypeEnum::FloatType(exp_flt)), BasicValueEnum::IntValue(iv)) => {
                    build_wrappers::w_signed_int_to_float(&self.ir.builder, iv, exp_flt, "itof")
                        .into()
                }
                // Soft typing: an `Uncertain<T>` argument (`{ T, f64, i64 }`
                // struct) passed to a plain-`T` parameter — unwrap to the inner
                // value (field 0), matching the interpreter. Confidence is dropped
                // at the T-typed boundary. Only when the param is a scalar (the
                // struct passed to an Uncertain param stays a struct).
                (
                    Some(BasicTypeEnum::IntType(_) | BasicTypeEnum::FloatType(_)),
                    BasicValueEnum::StructValue(sv),
                ) => match self.ir.builder.build_extract_value(sv, 0, "unc_arg") {
                    Ok(inner) => inner,
                    Err(_) => val,
                },
                _ => val,
            };
            arg_vals.push(coerced.into());
            // Restore the Option/Result context after this arg.
            self.current_option_inner = saved_oi_arg;
            self.current_result_types = saved_rt_arg;
        }

        // R4 §4.3: if this is a capability-bearing builtin called inside an
        // `@[agent]` fn, emit the mandatory agent_action audit log before the
        // call (no-op otherwise). Keyed on the callee name + the agent context.
        if let ast::Expr::Ident(name) = callee {
            self.emit_agent_action_log(name);
        }

        let call = self.ir.builder.build_call(fn_v, &arg_vals, "call").unwrap();
        call.try_as_basic_value().basic()
    }
}

#[cfg(test)]
mod freestanding_trap_tests {
    use crate::codegen::Codegen;
    use inkwell::context::Context;

    /// Emit the implicit freestanding trap for one target triple and return the
    /// module's IR text.
    fn trap_ir(triple: &str) -> String {
        let ctx = Context::create();
        let mut cg = Codegen::new(&ctx, "trap_test");
        cg.set_freestanding(true);
        cg.set_target_triple(triple);
        let void_ty = ctx.void_type();
        let fn_ty = void_ty.fn_type(&[], false);
        cg.synthesize_freestanding_trap("__axon_arith_panic", fn_ty, b'A');
        cg.emit_llvm_ir()
    }

    /// R25: the trap is inline assembly, so it MUST be chosen per architecture.
    /// x86 keeps the QEMU debugcon `outb` + `hlt`; ARM/thumb — which has no
    /// port I/O and no `dx`/`al` registers, so the x86 form made the backend
    /// die with `couldn't allocate input reg for constraint '{dx}'` — carries
    /// the marker in a `bkpt` immediate and halts with `wfi`.
    #[test]
    fn freestanding_trap_is_target_aware() {
        let x86 = trap_ir("x86_64-unknown-none");
        assert!(
            x86.contains("outb"),
            "x86 trap lost its debugcon write:\n{x86}"
        );
        assert!(
            x86.contains("{dx}"),
            "x86 trap lost its port constraint:\n{x86}"
        );
        assert!(x86.contains("hlt"), "x86 trap lost its halt:\n{x86}");
        assert!(!x86.contains("bkpt"), "x86 trap emitted ARM asm:\n{x86}");

        let arm = trap_ir("thumbv7m-none-eabi");
        assert!(
            arm.contains("bkpt #65"),
            "ARM trap lost its marker bkpt:\n{arm}"
        );
        assert!(arm.contains("wfi"), "ARM trap lost its halt:\n{arm}");
        assert!(
            !arm.contains("outb"),
            "ARM trap emitted x86 port I/O:\n{arm}"
        );
        assert!(
            !arm.contains("{dx}"),
            "ARM trap emitted an x86 register constraint:\n{arm}"
        );
    }

    /// The default (no `--target`) is the historical x86_64 freestanding
    /// assumption `link.rs` also substitutes, so an unchanged R17 kernel build
    /// keeps the exact asm it had.
    #[test]
    fn freestanding_trap_defaults_to_x86() {
        let ir = trap_ir("");
        assert!(
            ir.contains("outb"),
            "empty triple changed the x86 default:\n{ir}"
        );
    }
}

#[cfg(test)]
mod tests {
    use crate::codegen::Codegen;
    use inkwell::context::Context;

    /// native-parity NP-3 step 1: a call by name that resolves to no fn (a
    /// generic fn mono could not rename, say) is refused E0910. It used to be
    /// dropped silently, so the program ran on without the call. The checker
    /// is bypassed: no check-clean program reaches this path once mono renames
    /// every site, which is exactly why the guard needs its own test.
    #[test]
    fn an_unresolved_user_callee_is_refused_e0910() {
        let prog = crate::parse_source("fn main() -> i64 {\n  ghost(1)\n  0\n}\n")
            .expect("fixture must parse");
        let ctx = Context::create();
        let mut cg = Codegen::new(&ctx, "np3_ghost");
        cg.declare_functions(&prog);
        cg.emit_program(&prog);
        assert!(
            cg.codegen_errors()
                .iter()
                .any(|e| e.contains("E0910") && e.contains("ghost")),
            "ATTACK: a call to an unresolved fn was dropped silently natively [ghost]: errors {:?}",
            cg.codegen_errors()
        );
    }
}

#[cfg(test)]
mod checked_arith_ir_tests {
    use crate::codegen::Codegen;
    use inkwell::context::Context;

    /// Lower `src` (checker bypassed) and return the module IR text.
    fn module_ir(src: &str) -> String {
        module_ir_at(src, crate::codegen::OptLevel::O0)
    }

    /// `module_ir`, emitting for a build at `opt` (before its pipeline).
    fn module_ir_at(src: &str, opt: crate::codegen::OptLevel) -> String {
        let prog = crate::parse_source(src).expect("fixture must parse");
        let ctx = Context::create();
        let mut cg = Codegen::new(&ctx, "checked_arith");
        cg.set_opt_level(opt);
        cg.declare_functions(&prog);
        cg.emit_program(&prog);
        assert!(
            cg.codegen_errors().is_empty(),
            "fixture failed to lower: {:?}",
            cg.codegen_errors()
        );
        let ir = cg.emit_llvm_ir();
        cg.ir
            .module
            .verify()
            .unwrap_or_else(|e| panic!("IR verification failed: {}\n{ir}", e.to_string()));
        ir
    }

    const IDX_LOOP_SRC: &str = "fn sum(a: &[i64]) -> i64 {\n    let mut s = 0\n    let mut i = 0\n    while i < len(a) {\n        s = s + a[i]\n        i = i + 1\n    }\n    s\n}\nfn small(x: i64) -> i64 { x + 1 }\nfn main() -> i64 {\n    let v = arr_repeat(3, 8)\n    small(sum(&v))\n}\n";

    /// #301/#302: every bounds check is ONE unsigned compare whose trap edge
    /// carries `branch_weights 1:100000`; the panic fn is `cold noreturn`;
    /// optimized builds assume `len >= 0`; O0 stays minimal.
    #[test]
    fn bounds_check_is_single_ucmp_with_cold_weights_and_len_assume() {
        let o2 = module_ir_at(IDX_LOOP_SRC, crate::codegen::OptLevel::O2);
        let sum = fn_ir(&o2, "sum");
        assert_eq!(
            sum.matches("icmp uge").count(),
            1,
            "exactly one unsigned bounds compare:\n{sum}"
        );
        assert!(
            sum.contains("!prof"),
            "bounds branch must carry !prof weights:\n{sum}"
        );
        assert!(
            o2.contains("!{!\"branch_weights\", i32 1, i32 100000}"),
            "1:100000 cold weights missing:\n{o2}"
        );
        assert!(
            sum.contains("@llvm.assume") || o2.contains("call void @llvm.assume"),
            "len >= 0 assume missing at O2:\n{o2}"
        );
        let decl = o2
            .lines()
            .find(|l| l.starts_with("declare") && l.contains("@__axon_bounds_panic"))
            .expect("panic decl");
        let attr_id: String = decl
            .rsplit('#')
            .next()
            .unwrap()
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        let attrs = o2
            .lines()
            .find(|l| l.starts_with(&format!("attributes #{attr_id} ")))
            .expect("panic attr group");
        assert!(
            attrs.contains("noreturn") && attrs.contains("cold"),
            "panic fn attrs missing: {attrs}"
        );
        // O0: no assume noise, but still the single compare + weights.
        let o0 = module_ir_at(IDX_LOOP_SRC, crate::codegen::OptLevel::O0);
        assert!(
            !o0.contains("@llvm.assume"),
            "O0 must not emit assume:\n{o0}"
        );
        assert_eq!(fn_ir(&o0, "sum").matches("icmp uge").count(), 1);
    }

    /// #301/#302: small non-recursive helpers get `inlinehint` at O2; loops,
    /// self-recursion and O0 builds do not.
    #[test]
    fn small_nonrecursive_fns_get_inlinehint_only_when_optimized() {
        let src = "fn small(x: i64) -> i64 { x + 1 }\nfn rec(n: i64) -> i64 { if n <= 0 { 0 } else { rec(n - 1) } }\nfn looped(n: i64) -> i64 {\n    let mut i = 0\n    while i < n { i = i + 1 }\n    i\n}\nfn main() -> i64 { small(rec(2)) + looped(3) }\n";
        let attrs_of = |ir: &str, name: &str| -> String {
            let d = ir
                .lines()
                .find(|l| l.starts_with("define") && l.contains(&format!(" @{name}(")))
                .unwrap_or_else(|| panic!("no define for {name}"))
                .to_string();
            let attr_id = d.split('#').nth(1).map(|t| {
                t.chars()
                    .take_while(|c| c.is_ascii_digit())
                    .collect::<String>()
            });
            match attr_id {
                Some(id) => ir
                    .lines()
                    .find(|l| l.starts_with(&format!("attributes #{id} ")))
                    .unwrap_or("")
                    .to_string(),
                None => String::new(),
            }
        };
        let o2 = module_ir_at(src, crate::codegen::OptLevel::O2);
        assert!(attrs_of(&o2, "small").contains("inlinehint"));
        assert!(!attrs_of(&o2, "rec").contains("inlinehint"));
        assert!(!attrs_of(&o2, "looped").contains("inlinehint"));
        let o0 = module_ir_at(src, crate::codegen::OptLevel::O0);
        assert!(!attrs_of(&o0, "small").contains("inlinehint"));
    }

    /// #306: release links pass `--gc-sections` (ELF dead-code strip).
    #[test]
    fn release_link_line_keeps_gc_sections() {
        let src = include_str!("link.rs");
        assert!(
            src.contains("--gc-sections"),
            "#306: link.rs must pass --gc-sections"
        );
    }

    /// The IR text of `define ... @<name>(` up to its closing brace.
    fn fn_ir(module: &str, name: &str) -> String {
        let pat = format!(" @{name}(");
        let body = module
            .split("\ndefine ")
            .find(|d| d.lines().next().is_some_and(|l| l.contains(&pat)))
            .unwrap_or_else(|| panic!("fn {name} defined:\n{module}"));
        body[..body.find("\n}").expect("fn closes")].to_string()
    }

    /// AX-80: at O0 a signed `/`/`%` by `±2^k` lowers to shifts (O0's
    /// instruction selector turns `sdiv`/`srem` by a constant into `idiv`);
    /// an optimising level keeps `sdiv`/`srem` for its pipeline, and a
    /// divisor that is not a power of two keeps them at O0.
    #[test]
    fn pow2_divisor_lowers_to_shifts_at_o0() {
        use crate::codegen::OptLevel;
        let src = "fn d(a: i64) -> i64 {\n  a / 8\n}\n\
             fn r(a: i64) -> i64 {\n  a % 2\n}\n\
             fn nd(a: i64) -> i64 {\n  a / -4\n}\n\
             fn nr(a: i64) -> i64 {\n  a % -16\n}\n\
             fn s(a: i64) -> i64 {\n  a / 6\n}\n\
             fn main() -> i64 {\n  d(1) + r(2) + nd(3) + nr(4) + s(5)\n}\n";
        let o0 = module_ir_at(src, OptLevel::O0);
        for name in ["d", "r", "nd", "nr"] {
            let f = fn_ir(&o0, name);
            assert!(
                !f.contains("sdiv") && !f.contains("srem") && f.contains("%pow2_q = ashr i64"),
                "O0: fn {name} still divides:\n{f}"
            );
        }
        assert!(
            fn_ir(&o0, "nd").contains("%pow2_neg"),
            "O0: `/ -4` lost its negation"
        );
        assert!(
            fn_ir(&o0, "s").contains("sdiv i64"),
            "O0: `/ 6` is not a power of two"
        );
        let o3 = module_ir_at(src, OptLevel::O3);
        for (name, op) in [("d", "sdiv"), ("r", "srem"), ("nd", "sdiv"), ("nr", "srem")] {
            let f = fn_ir(&o3, name);
            assert!(
                f.contains(op) && !f.contains("pow2_"),
                "O3: fn {name} must keep its {op} for the pipeline:\n{f}"
            );
        }
    }

    /// AX-74: a constant divisor that is neither 0 nor -1 can neither divide
    /// by zero nor hit `i64::MIN / -1`, so it lowers to a bare `sdiv`/`srem`
    /// with no zero check, no MIN/-1 guard and no panic block. `-1` keeps
    /// only the `i64::MIN / -1` overflow guard (and `% -1` folds to 0); a
    /// variable divisor keeps both checks.
    #[test]
    fn constant_divisor_emits_no_zero_check() {
        let ir = module_ir(
            "fn d(a: i64) -> i64 {\n  a / 7\n}\n\
             fn r(a: i64) -> i64 {\n  a % 1000003\n}\n\
             fn dm(a: i64) -> i64 {\n  a / -1\n}\n\
             fn rm(a: i64) -> i64 {\n  a % -1\n}\n\
             fn v(a: i64, b: i64) -> i64 {\n  a / b\n}\n\
             fn main() -> i64 {\n  d(1) + r(2) + dm(3) + rm(4) + v(5, 6)\n}\n",
        );
        for (name, op) in [("d", "sdiv i64 %"), ("r", "srem i64 %")] {
            let f = fn_ir(&ir, name);
            assert!(f.contains(op), "fn {name} lost its {op}:\n{f}");
            for absent in [
                "divzero",
                "l_is_min",
                "safe_div",
                "divrem_fix",
                "arith_panic",
            ] {
                assert!(
                    !f.contains(absent),
                    "fn {name}: a constant divisor still emits `{absent}`:\n{f}"
                );
            }
        }
        let dm = fn_ir(&ir, "dm");
        assert!(!dm.contains("divzero"), "`/ -1` kept a zero check:\n{dm}");
        assert!(dm.contains("l_is_min"), "`/ -1` lost its MIN guard:\n{dm}");
        let rm = fn_ir(&ir, "rm");
        assert!(
            !rm.contains("srem") && !rm.contains("arith_panic"),
            "`% -1` is always 0:\n{rm}"
        );
        let v = fn_ir(&ir, "v");
        assert!(
            v.contains("divzero") && v.contains("minneg1"),
            "a variable divisor lost a check:\n{v}"
        );
    }

    /// AX-77: an op whose operand ranges keep the result in i64 lowers to a
    /// plain `nsw` op: `x % 1000003` is within ±1000002, so `a * 7 + 1`
    /// cannot overflow and gets no intrinsic, branch or panic block, while
    /// `x * 3` on the unbounded parameter keeps its check. A product that
    /// can leave i64 (`a * a` for `|a| < 4e9`) stays checked, and so does
    /// a local doubled in a loop (its hull has no bound).
    #[test]
    fn bounded_operands_emit_no_overflow_check() {
        let ir = module_ir(
            "fn f(x: i64) -> i64 {\n  let a = x % 1000003\n  for i in 0..7 {\n    a = (a * 7 + i) % 1000003\n  }\n  a * 7 + 1\n}\n\
             fn p(x: i64) -> i64 {\n  x * 3\n}\n\
             fn g(x: i64) -> i64 {\n  let a = x % 4000000000\n  a * a\n}\n\
             fn d(n: i64) -> i64 {\n  let s = 1\n  for i in 0..n {\n    s = s * 2\n  }\n  s\n}\n\
             fn main() -> i64 {\n  f(1) % 2 + p(2) % 2 + g(3) % 2 + d(4) % 2\n}\n",
        );
        let f = fn_ir(&ir, "f");
        assert!(
            !f.contains("with.overflow") && !f.contains("arith_panic"),
            "bounded ops kept a check:\n{f}"
        );
        assert!(
            f.contains("mul nsw i64") && f.contains("add nsw i64"),
            "bounded ops lost their nsw op:\n{f}"
        );
        for (name, check) in [
            ("p", "llvm.smul.with.overflow.i64"),
            ("g", "llvm.smul.with.overflow.i64"),
            ("d", "llvm.smul.with.overflow.i64"),
        ] {
            let body = fn_ir(&ir, name);
            assert!(body.contains(check), "fn {name} lost its {check}:\n{body}");
        }
    }

    /// AX-77: the first checked op of a function creates the shared panic
    /// block; its continuation still directly follows the guarded block, so
    /// an unoptimised build falls through on the hot path instead of jumping
    /// over the cold call.
    #[test]
    fn first_checked_op_falls_through_to_its_continuation() {
        let ir = module_ir(
            "fn f(a: i64, b: i64) -> i64 {\n  a + b\n}\n\
             fn main() -> i64 {\n  f(1, 2)\n}\n",
        );
        let f = fn_ir(&ir, "f");
        let labels: Vec<&str> = f
            .lines()
            .filter_map(|l| l.split_once(':').map(|(name, _)| name))
            .filter(|name| !name.starts_with(' ') && !name.is_empty())
            .collect();
        assert_eq!(
            labels,
            ["entry", "arith_ok", "arith_panic"],
            "continuation must follow the guarded block:\n{f}"
        );
    }

    /// AX-75: checked ops share one private glyph global per operator per
    /// module and one `__axon_arith_panic` call per function and fault kind;
    /// each overflow check feeds its operands to that call through phis.
    #[test]
    fn checked_ops_share_glyph_globals_and_panic_blocks() {
        let ir = module_ir(
            "fn f(a: i64, b: i64) -> i64 {\n  a + b + a * b + a - b + a * a + b / a + a / b\n}\n\
             fn g(a: i64, b: i64) -> i64 {\n  a + b + a + b * b\n}\n\
             fn main() -> i64 {\n  f(1, 2) + g(3, 4)\n}\n",
        );
        for glyph in ["+", "-", "*", "/"] {
            let decl = format!("c\"{glyph}\\00\"");
            let globals = ir
                .lines()
                .filter(|l| l.starts_with("@arith_op") && l.contains(&decl))
                .count();
            assert_eq!(
                globals, 1,
                "want one `{glyph}` glyph global per module:\n{ir}"
            );
        }
        let f = fn_ir(&ir, "f");
        // f's faults: overflow of + - * /, and division by zero.
        let calls = f.matches("call void @__axon_arith_panic(").count();
        assert_eq!(
            calls, 5,
            "want one panic call per kind and glyph in f:\n{f}"
        );
        // AX-79: the `+` block's first phi carries the wrapped results.
        let add_phi = f
            .lines()
            .find(|l| l.contains("%arith_r = phi i64"))
            .unwrap_or_else(|| panic!("no shared operand phi:\n{f}"));
        assert!(
            add_phi.matches('[').count() >= 4,
            "the four `+` checks do not share one block: {add_phi}"
        );
        let g = fn_ir(&ir, "g");
        assert_eq!(
            g.matches("call void @__axon_arith_panic(").count(),
            2,
            "want one panic call per kind and glyph in g:\n{g}"
        );
    }

    /// AX-79: an i64 `+`/`-` overflow check hands its panic block the op's
    /// wrapped result, which is live past the check anyway, and the block
    /// recovers the left operand as `r - b` / `r + b`; passing the left
    /// operand itself kept it alive across the check (a `mov` per element of
    /// an `acc = acc + v` reduction). `*` has no such inverse and still
    /// passes its left operand.
    #[test]
    fn add_sub_overflow_panic_recovers_lhs_from_wrapped_result() {
        let ir = module_ir(
            "fn add(a: i64, b: i64) -> i64 {\n  a + b\n}\n\
             fn sub(a: i64, b: i64) -> i64 {\n  a - b\n}\n\
             fn mul(a: i64, b: i64) -> i64 {\n  a * b\n}\n\
             fn main() -> i64 {\n  add(1, 2) + sub(3, 4) + mul(5, 6)\n}\n",
        );
        for (name, intr, recover) in [
            ("add", "sadd", "%arith_a = sub i64 %arith_r, %arith_b"),
            ("sub", "ssub", "%arith_a = add i64 %arith_r, %arith_b"),
        ] {
            let f = fn_ir(&ir, name);
            let res = format!("%ovf = call {{ i64, i1 }} @llvm.{intr}.with.overflow.i64");
            assert!(f.contains(&res), "fn {name} lost its checked op:\n{f}");
            assert!(
                f.contains("%arith_r = phi i64 [ %ovf_res, %entry ]"),
                "fn {name}: the panic block is not fed the wrapped result:\n{f}"
            );
            assert!(
                f.contains(recover),
                "fn {name}: the panic block does not recover the left operand:\n{f}"
            );
            assert!(
                f.contains("i64 %arith_a, i64 %arith_b)"),
                "fn {name}: the panic call lost its operands:\n{f}"
            );
        }
        let mul = fn_ir(&ir, "mul");
        assert!(
            mul.contains("%arith_a = phi i64") && !mul.contains("%arith_r"),
            "`*` must pass its left operand:\n{mul}"
        );
    }

    /// AX-70/AX-76/AX-80: an `if` whose arms are checked i64 arithmetic
    /// computes both arms' faults up front and branches once on their OR.
    /// At an optimising level the value is wrapping arms meeting in a phi
    /// (which SimplifyCFG folds into a `select`); at O0, which runs no
    /// SimplifyCFG, it is a `select` of the arms' wrapped values, so no
    /// branch on the condition is left. `3 * x + 1` faults through one range
    /// test on `x`, not a `smul`/`sadd` intrinsic per op. The cold path
    /// re-runs the taken arm checked so the panic names the faulting op. An
    /// arm that can trap (a variable divisor) or has an effect (a call)
    /// keeps the branches.
    #[test]
    fn checked_op_in_if_arm_is_speculated() {
        use crate::codegen::OptLevel;
        let src = "fn step(x: i64) -> i64 {\n  if x % 2 == 0 { x / 2 } else { 3 * x + 1 }\n}\n\
             fn count(c: bool, n: i64) -> i64 {\n  let k = n\n  if c { k = k + 1 }\n  k\n}\n\
             fn div(x: i64, d: i64) -> i64 {\n  if d != 0 { x / d } else { x + 1 }\n}\n\
             fn main() -> i64 {\n  step(7) + count(true, 1) + div(4, 2)\n}\n";
        for opt in [OptLevel::O0, OptLevel::O3] {
            let ir = module_ir_at(src, opt);
            let step = fn_ir(&ir, "step");
            assert!(
                step.contains("br i1 %spec_range, label %spec_slow"),
                "{opt:?}: the fault branch is not on the arm's range test alone:\n{step}"
            );
            assert_eq!(
                step.matches("icmp ugt").count(),
                1,
                "{opt:?}: `3 * x + 1` must fault through one range test on x:\n{step}"
            );
            assert!(
                !step.contains("if_then"),
                "{opt:?}: the arms still branch:\n{step}"
            );
            let fast = &step[..step.find("spec_slow:").expect("cold re-run path")];
            assert!(
                !fast.contains("with.overflow"),
                "{opt:?}: the speculated arms still use the intrinsics:\n{step}"
            );
            let count = fn_ir(&ir, "count");
            assert!(
                !count.contains("if_then"),
                "{opt:?}: `if c {{ k = k + 1 }}` was not speculated:\n{count}"
            );
            for (name, f) in [("step", &step), ("count", &count)] {
                if opt == OptLevel::O0 {
                    assert!(
                        f.contains("%spec_val = select i1") && !f.contains("spec_then"),
                        "O0: {name}'s value must be a select, not a branch on the condition:\n{f}"
                    );
                } else {
                    assert!(
                        f.contains("%spec_val = phi i64") && f.contains("spec_then:"),
                        "{opt:?}: {name}'s value must be the wrapping-arm diamond:\n{f}"
                    );
                }
            }
            let div = fn_ir(&ir, "div");
            assert!(
                div.contains("if_then") && !div.contains("spec_val"),
                "{opt:?}: a variable divisor was speculated:\n{div}"
            );
        }
    }

    /// AX-76: a counter started at a literal `c0 <= lo` and bumped once per
    /// trip of `for k in lo..end` cannot overflow, so the bump is a plain
    /// `add nsw`. A start above `lo`, a write between the `let` and the
    /// loop, or a bump inside a nested loop keeps it checked.
    #[test]
    fn bounded_counter_bump_is_unchecked() {
        let ir = module_ir(
            "fn tally(n: i64) -> i64 {\n  let c = 0\n  for k in 0..n {\n    if k % 3 == 0 { c = c + 1 }\n  }\n  c\n}\n\
             fn above(n: i64) -> i64 {\n  let c = 1\n  for k in 0..n {\n    c = c + 1\n  }\n  c\n}\n\
             fn between(n: i64) -> i64 {\n  let c = 0\n  c = c + 5\n  for k in 0..n {\n    c = c + 1\n  }\n  c\n}\n\
             fn nested(n: i64) -> i64 {\n  let c = 0\n  for k in 0..n {\n    let j = 0\n    while j < 2 {\n      c = c + 1\n      j = j + 1\n    }\n  }\n  c\n}\n\
             fn main() -> i64 {\n  tally(9) + above(2) + between(2) + nested(2)\n}\n",
        );
        let tally = fn_ir(&ir, "tally");
        assert!(
            tally.contains("%bump = add nsw i64") && !tally.contains("with.overflow"),
            "the bounded bump is still checked:\n{tally}"
        );
        for name in ["above", "between", "nested"] {
            let f = fn_ir(&ir, name);
            assert!(
                !f.contains("%bump") && f.contains("sadd.with.overflow"),
                "{name}: an unproven bump lost its check:\n{f}"
            );
        }
    }

    #[test]
    fn arr_repeat_u8_uses_byte_stride() {
        let ir = module_ir(
            "fn f(n: i64) -> i64 {\n  let buf = arr_repeat(0 as u8, n)\n  buf[0] = 65 as u8\n  as_i64(buf[0])\n}\n\
             fn main() -> i64 { f(16) }\n",
        );
        let f = fn_ir(&ir, "f");
        assert!(
            f.contains("getelementptr i8,") || f.contains("getelementptr inbounds i8,"),
            "arr_repeat(0 as u8, n) must emit 1-byte i8 GEP, not 8-byte i64:\n{f}"
        );
        assert!(
            f.contains("store i8 "),
            "arr_repeat(0 as u8, n) must emit 1-byte i8 stores:\n{f}"
        );
    }

    #[test]
    fn spawn_block_emits_closure_for_axon_spawn() {
        let ir = module_ir(
            "fn work(x: i64, ch: chan<i64>) -> i64 { ch.send(x + 1)\n 0 }\n\
             fn main() -> i64 {\n  let c = chan<i64>()\n  let x = 41\n  spawn { work(x, c) }\n  c.recv()\n}\n",
        );
        let m = fn_ir(&ir, "main");
        assert!(
            m.contains("@__lambda_") && m.contains("call void @__axon_spawn(ptr "),
            "spawn block must pass generated lambda fn_ptr to __axon_spawn:\n{m}"
        );
    }
}
