//! Bidirectional Bridge: Lower `axon_polyglot::PolyModule` -> `axon_metal::MetalModule`
//! (`axon.metal.ir/1`) with automatic `V1–V15` static verification.
//!
//! **Soundness (fail-closed)**: every unsupported construct — `PolyType`, `Expr`,
//! `BinOp`, `Stmt` variant, undefined variable, `IndexAssign` to an unknown array, or
//! an `If` branch mutating an outer variable without an SSA phi — returns `Err` so the
//! caller (e.g. `axon-metal build-obj`) can fall back to
//! `axon_polyglot::compile_module_to_x86_64` instead of silently miscompiling.

use std::collections::{BTreeSet, HashMap};

use axon_polyglot::{BinOp, Expr, PolyFunction, PolyModule, PolyType, Stmt, UnaryOp};

use crate::error::{MetalError, Result};
use crate::ir::{
    AddrSpace, CmpOp, LoopCarry, MemOrder, MemScope, MetalAbi, MetalKernel, MetalModule, MetalNode,
    MetalOp, MetalParam, MetalType, PinSpec, RegClass, RoundMode, ScalarType, TargetArch, TokenKind,
};
use crate::machine::MachineFile;
use crate::verify::{verify_module_strict, VerifyReport};

/// Maximum number of iterations a constant-bound `Stmt::ForRange` may be
/// unrolled into straight-line SSA. Loops exceeding this trip count fail
/// closed (no runtime-loop lowering in this path).
pub const MAX_FOR_RANGE_UNROLL: usize = 64;

/// Maximum nesting depth for runtime-bound `CountedLoop` lowering on x86-64.
/// The x86-64 emitter uses `rbx, r12..r15` (4 callee-saved registers) for the
/// loop iv and carries, and the `TEMP_GP_POOL` scratch registers are shared
/// with nested bodies. Beyond this depth the pool is exhausted and the emitter
/// fails closed. GPUs are unaffected: the depth guard only applies to the
/// x86-64 structured-loop path.
const MAX_NESTED_COUNTED_LOOPS: u32 = 4;

/// Maximum nesting depth for the recursive constant-integer expression folder
/// (`const_int_depth`). Bounds worst-case recursion on deeply nested literal
/// arithmetic; expressions past the budget fail closed (return `None`).
const MAX_CONST_INT_DEPTH: u8 = 16;

/// Maximum nesting depth for the recursive pure-branch scan (`is_pure_select_branch_depth`).
/// Bounds worst-case recursion on deeply nested `if / else if / else` chains; anything
/// past the budget fails closed (no speculative `Select` merge).
const MAX_SELECT_BRANCH_DEPTH: u8 = 8;

fn err_unsupported(target: TargetArch, what: &str) -> MetalError {
    MetalError::EmitError {
        target: format!("{target:?}"),
        msg: format!("unsupported {what} in polyglot lowering; use the axon-polyglot x86_64 backend"),
    }
}

fn map_poly_type(ty: PolyType) -> Result<MetalType> {
    match ty {
        PolyType::I64 => Ok(MetalType::Scalar(ScalarType::I64)),
        PolyType::I32 => Ok(MetalType::Scalar(ScalarType::I32)),
        PolyType::U32 => Ok(MetalType::Scalar(ScalarType::U32)),
        PolyType::F64 => Ok(MetalType::Scalar(ScalarType::F64)),
        PolyType::F32 => Ok(MetalType::Scalar(ScalarType::F32)),
        PolyType::Bool => Ok(MetalType::Scalar(ScalarType::Bool)),
        PolyType::Void => Ok(MetalType::Scalar(ScalarType::Void)),
        PolyType::PtrF64 => Ok(MetalType::Ptr {
            space: AddrSpace::Global,
            elem: ScalarType::F64,
            layout: None,
            residency: None,
            noalias: false,
        }),
        PolyType::PtrF32 => Ok(MetalType::Ptr {
            space: AddrSpace::Global,
            elem: ScalarType::F32,
            layout: None,
            residency: None,
            noalias: false,
        }),
        PolyType::PtrI64 => Ok(MetalType::Ptr {
            space: AddrSpace::Global,
            elem: ScalarType::I64,
            layout: None,
            residency: None,
            noalias: false,
        }),
        PolyType::PtrI32 => Ok(MetalType::Ptr {
            space: AddrSpace::Global,
            elem: ScalarType::I32,
            layout: None,
            residency: None,
            noalias: false,
        }),
        PolyType::PtrU8 => Ok(MetalType::Ptr {
            space: AddrSpace::Global,
            elem: ScalarType::U8,
            layout: None,
            residency: None,
            noalias: false,
        }),
        other => Err(err_unsupported_untyped(other)),
    }
}

fn err_unsupported_untyped(ty: PolyType) -> MetalError {
    MetalError::EmitError {
        target: "any".into(),
        msg: format!("unsupported polyglot type {ty:?} in metal lowering"),
    }
}

struct LowerCtx {
    target: TargetArch,
    seq: u32,
    env: HashMap<String, (String, MetalType, RegClass)>,
    pending_vs_tokens: Vec<String>,
    counted_loop_depth: u32,
    fast_math: bool,
}

impl LowerCtx {
    fn fresh(&mut self, prefix: &str) -> String {
        self.seq += 1;
        format!("{prefix}_{}", self.seq)
    }

    /// Constant integer value of `e` via a depth-bounded recursive constant folder
    /// (`Self::const_int_depth`), else `None`. Unlocks constant-folded loop bounds
    /// (`0..(4 * 4)`), negative steps (`-1` parses as `UnaryOp::Neg(IntLit(1))`), and
    /// constant-folded shift amounts (`x << (1 + 2)`) while staying overflow-safe:
    /// every arithmetic combination uses checked ops and fails closed on `None`.
    fn const_int(e: &Expr) -> Option<i64> {
        Self::const_int_depth(e, MAX_CONST_INT_DEPTH)
    }

    /// Recursive depth-bounded constant integer folder. `depth == 0` returns `None`
    /// (fail-closed); all arithmetic is checked (`checked_add`/`checked_sub`/`checked_mul`/
    /// `checked_neg`), bitwise ops are exact, and shifts are only folded when the shift
    /// amount is a constant in `0..=63`.
    fn const_int_depth(e: &Expr, depth: u8) -> Option<i64> {
        if depth == 0 {
            return None;
        }
        match e {
            Expr::IntLit { value } => Some(*value),
            Expr::UnaryOp { op, expr } => match op {
                UnaryOp::Neg => Self::const_int_depth(expr, depth - 1)?.checked_neg(),
                UnaryOp::BitNot => Some(!Self::const_int_depth(expr, depth - 1)?),
                _ => None,
            },
            Expr::BinOp { op, lhs, rhs } => {
                let l = Self::const_int_depth(lhs, depth - 1)?;
                let r = Self::const_int_depth(rhs, depth - 1)?;
                match op {
                    BinOp::Add => l.checked_add(r),
                    BinOp::Sub => l.checked_sub(r),
                    BinOp::Mul => l.checked_mul(r),
                    BinOp::BitAnd => Some(l & r),
                    BinOp::BitOr => Some(l | r),
                    BinOp::BitXor => Some(l ^ r),
                    BinOp::Shl if (0..=63).contains(&r) => Some(l.wrapping_shl(r as u32)),
                    BinOp::Shr if (0..=63).contains(&r) => Some(l.wrapping_shr(r as u32)),
                    BinOp::UShr if (0..=63).contains(&r) => {
                        Some(((l as u64).wrapping_shr(r as u32)) as i64)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Extract a compile-time float literal (or negated float literal) for typed
    /// `F32` literal emission (`float acc = 0.0f;`, `x < 0.0f`, etc.).
    fn const_float_lit(e: &Expr) -> Option<f64> {
        match e {
            Expr::FloatLit { value } => Some(*value),
            Expr::UnaryOp { op: UnaryOp::Neg, expr } => {
                if let Expr::FloatLit { value } = expr.as_ref() {
                    Some(-*value)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// `MetalOp::Shl`/`Sar`/`Shr` carry a constant `u8` shift amount, so a shift is
    /// only lowerable when the RHS is an integer literal in `0..=63`.
    fn const_shift(e: &Expr) -> Option<u8> {
        match Self::const_int(e) {
            Some(v) if (0..=63).contains(&v) => Some(v as u8),
            _ => None,
        }
    }

    fn lower_expr(&mut self, e: &Expr, out: &mut Vec<MetalNode>) -> Result<(String, MetalType, RegClass)> {
        let def_cls = if self.target.is_gpu() { RegClass::Vgpr } else { RegClass::Gp };
        match e {
            Expr::IntLit { value } => {
                let id = self.fresh("ic");
                let ty = MetalType::Scalar(ScalarType::I64);
                let cls = if self.target.is_gpu() { RegClass::Sgpr } else { RegClass::Gp };
                out.push(MetalNode::new(id.clone(), MetalOp::IntConst { value: *value }).with_ty(ty.clone(), cls));
                Ok((id, ty, cls))
            }
            Expr::FloatLit { value } => {
                let id = self.fresh("fc");
                let ty = MetalType::Scalar(ScalarType::F64);
                let cls = if self.target.is_gpu() { RegClass::Sgpr } else { RegClass::Xmm };
                out.push(MetalNode::new(id.clone(), MetalOp::FloatConst { value: *value }).with_ty(ty.clone(), cls));
                Ok((id, ty, cls))
            }
            Expr::BoolLit { value } => {
                let id = self.fresh("bc");
                let ty = MetalType::Scalar(ScalarType::Bool);
                let cls = if self.target.is_gpu() { RegClass::Sgpr } else { RegClass::Gp };
                out.push(MetalNode::new(
                    id.clone(),
                    MetalOp::IntConst { value: i64::from(*value) },
                ).with_ty(ty.clone(), cls));
                Ok((id, ty, cls))
            }
            Expr::Var { name } => match self.env.get(name) {
                Some(info) => Ok(info.clone()),
                None => Err(MetalError::EmitError {
                    target: format!("{:?}", self.target),
                    msg: format!("undefined variable `{name}` in polyglot lowering"),
                }),
            },
            Expr::Call { callee, .. } if callee == "gpu_global_id_x" => {
                let id = self.fresh("gid");
                let ty = MetalType::Scalar(ScalarType::I64);
                out.push(MetalNode::new(id.clone(), MetalOp::GidX).with_ty(ty.clone(), RegClass::Vgpr));
                Ok((id, ty, RegClass::Vgpr))
            }
            Expr::Index { base, index } => {
                let (b_id, b_ty, _) = self.lower_expr(base, out)?;
                let (i_id, _, _) = self.lower_expr(index, out)?;
                let elem = match b_ty.strip_secret() {
                    MetalType::Ptr { elem, .. } => *elem,
                    _ => {
                        return Err(MetalError::EmitError {
                            target: format!("{:?}", self.target),
                            msg: format!("indexing into non-pointer of type {b_ty:?}"),
                        });
                    }
                };
                let off_id = self.fresh("off");
                out.push(
                    MetalNode::new(off_id.clone(), MetalOp::IndexBytes { idx: i_id, elem })
                        .with_ty(MetalType::Scalar(ScalarType::U64), def_cls),
                );
                let ld_id = self.fresh("ld");
                let ld_ty = MetalType::Scalar(elem);
                let ld_cls = if self.target.is_gpu() {
                    RegClass::Vgpr
                } else if elem.is_float() {
                    RegClass::Xmm
                } else {
                    RegClass::Gp
                };
                let async_op = self.target.is_gpu();
                let mut n = MetalNode::new(
                    ld_id.clone(),
                    MetalOp::Load {
                        base: b_id,
                        byte_off: off_id,
                        space: AddrSpace::Global,
                        async_op,
                        order: MemOrder::Relaxed,
                        scope: MemScope::Device,
                        align_bytes: 1,
                        claim_conflict_free: false,
                    },
                )
                .with_ty(ld_ty.clone(), ld_cls);
                if async_op {
                    let tok = self.fresh("tok_vm");
                    let tk = match self.target {
                        TargetArch::Gfx1151 => TokenKind::Vm { seq: self.seq },
                        _ => TokenKind::SbWr { bar: 0 },
                    };
                    n.out_token = Some((tok.clone(), tk));
                    out.push(n);
                    out.push(MetalNode::new(self.fresh("await"), MetalOp::Await { tokens: vec![tok] }));
                } else {
                    out.push(n);
                }
                Ok((ld_id, ld_ty, ld_cls))
            }
            Expr::UnaryOp { op, expr: inner } => {
                // --- UnaryOp::Not optimization: !(a cmp b) -> single inverted Cmp ---
                // For integer/bool comparisons, fold `!(a < b)` into a single
                // `Cmp(Ge, a, b)` node instead of the generic `Cmp(Eq, v, 0)` path.
                // Float operands are rejected (IEEE-754 NaN breaks `!(a < b) == (a >= b)`).
                if matches!(op, UnaryOp::Not) {
                    if let Expr::BinOp { op: cmp_op, lhs, rhs } = inner.as_ref() {
                        if matches!(cmp_op, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne) {
                            let (l_id, l_ty, _) = self.lower_expr(lhs, out)?;
                            let (r_id, r_ty, _) = self.lower_expr(rhs, out)?;
                            // IEEE-754 NaN breaks `!(a < b) == (a >= b)` for float
                            // operands, so reject on either side (fail closed, incl.
                            // mixed float/int comparisons).
                            if l_ty.is_float() || r_ty.is_float() {
                                return Err(err_unsupported(
                                    self.target,
                                    "negated comparison on float operand (IEEE-754 NaN safety)",
                                ));
                            }
                            let inv_pred = match cmp_op {
                                BinOp::Lt => CmpOp::Ge,
                                BinOp::Le => CmpOp::Gt,
                                BinOp::Gt => CmpOp::Le,
                                BinOp::Ge => CmpOp::Lt,
                                BinOp::Eq => CmpOp::Ne,
                                BinOp::Ne => CmpOp::Eq,
                                _ => unreachable!(),
                            };
                            let id = self.fresh("ncmp");
                            let cmp_cls = if self.target.is_gpu() { RegClass::Pred } else { RegClass::Flags };
                            out.push(
                                MetalNode::new(id.clone(), MetalOp::Cmp { pred: inv_pred, lhs: l_id, rhs: r_id })
                                    .with_ty(MetalType::Scalar(ScalarType::Bool), cmp_cls),
                            );
                            return Ok((id, MetalType::Scalar(ScalarType::Bool), cmp_cls));
                        }
                    }
                }

                let (v_id, v_ty, v_cls) = self.lower_expr(inner, out)?;
                // F64 `UnaryOp::Neg` (non-Secret): `-0.0 - x` is IEEE-754 exact for
                // `-x` across finite inputs (including `+0.0 -> -0.0` and
                // `-0.0 -> +0.0`, and `NaN -> NaN`), so lower it directly into the
                // IEEE-754 NaN-safe F64 XMM backend (`FloatConst(-0.0)` + `Sub`).
                if matches!(op, UnaryOp::Neg)
                    && matches!(v_ty, MetalType::Scalar(ScalarType::F64 | ScalarType::F32))
                {
                    let neg_zero_id = self.fresh("fzc");
                    let neg_zero_cls = if self.target.is_gpu() { RegClass::Sgpr } else { RegClass::Xmm };
                    out.push(
                        MetalNode::new(neg_zero_id.clone(), MetalOp::FloatConst { value: -0.0 })
                            .with_ty(v_ty.clone(), neg_zero_cls),
                    );
                    let id = self.fresh("fneg");
                    out.push(
                        MetalNode::new(id.clone(), MetalOp::Sub { lhs: neg_zero_id, rhs: v_id })
                            .with_ty(v_ty.clone(), v_cls),
                    );
                    return Ok((id, v_ty, v_cls));
                }
                if v_ty.is_float() || matches!(v_ty.strip_secret(), MetalType::Ptr { .. }) {
                    return Err(err_unsupported(
                        self.target,
                        &format!("unary operator {op:?} on {v_ty:?}"),
                    ));
                }
                let const_cls = if self.target.is_gpu() { RegClass::Sgpr } else { RegClass::Gp };
                match op {
                    UnaryOp::Neg => {
                        let z_id = self.fresh("ic");
                        out.push(
                            MetalNode::new(z_id.clone(), MetalOp::IntConst { value: 0 })
                                .with_ty(v_ty.clone(), const_cls),
                        );
                        let id = self.fresh("neg");
                        out.push(
                            MetalNode::new(id.clone(), MetalOp::Sub { lhs: z_id, rhs: v_id })
                                .with_ty(v_ty.clone(), v_cls),
                        );
                        Ok((id, v_ty, v_cls))
                    }
                    UnaryOp::BitNot => {
                        let m1_id = self.fresh("ic");
                        out.push(
                            MetalNode::new(m1_id.clone(), MetalOp::IntConst { value: -1 })
                                .with_ty(v_ty.clone(), const_cls),
                        );
                        let id = self.fresh("bnot");
                        out.push(
                            MetalNode::new(id.clone(), MetalOp::BitXor { lhs: v_id, rhs: m1_id })
                                .with_ty(v_ty.clone(), v_cls),
                        );
                        Ok((id, v_ty, v_cls))
                    }
                    UnaryOp::Not => {
                        if matches!(v_cls, RegClass::Flags | RegClass::Pred) {
                            return Err(err_unsupported(
                                self.target,
                                "unary operator Not over flag/predicate comparison result",
                            ));
                        }
                        let z_id = self.fresh("ic");
                        out.push(
                            MetalNode::new(z_id.clone(), MetalOp::IntConst { value: 0 })
                                .with_ty(v_ty.clone(), const_cls),
                        );
                        let id = self.fresh("lnot");
                        let cmp_cls = if self.target.is_gpu() { RegClass::Pred } else { RegClass::Flags };
                        out.push(
                            MetalNode::new(id.clone(), MetalOp::Cmp { pred: CmpOp::Eq, lhs: v_id, rhs: z_id })
                                .with_ty(MetalType::Scalar(ScalarType::Bool), cmp_cls),
                        );
                        Ok((id, MetalType::Scalar(ScalarType::Bool), cmp_cls))
                    }
                }
            }
            Expr::BinOp { op, lhs, rhs } => {
                // Shifts only lower when the RHS is a constant `u8` shift amount; a
                // variable shift amount has no IR representation here and MUST NOT
                // silently degrade to `Add`/`IntConst(0)`.
                if matches!(op, BinOp::Shl | BinOp::Shr | BinOp::UShr) {
                    let Some(shift) = Self::const_shift(rhs) else {
                        return Err(MetalError::EmitError {
                            target: format!("{:?}", self.target),
                            msg: format!(
                                "unsupported shift `{op:?}` with non-constant shift amount in polyglot lowering"
                            ),
                        });
                    };
                    let (l_id, l_ty, l_cls) = self.lower_expr(lhs, out)?;
                    if l_ty.is_float() {
                        return Err(err_unsupported(self.target, &format!("float shift {op:?}")));
                    }
                    // Shift-by-0 elision: shifting a plain non-Secret integer scalar by
                    // zero is the identity, so return the lowered operand directly and
                    // emit no redundant shift node. `Secret` operands (and any non
                    // integer-scalar type) keep the shift node so taint and timing are
                    // preserved.
                    if shift == 0
                        && matches!(
                            l_ty,
                            MetalType::Scalar(
                                ScalarType::I64 | ScalarType::I32 | ScalarType::U64 | ScalarType::U32
                            )
                        )
                    {
                        return Ok((l_id, l_ty, l_cls));
                    }
                    let id = self.fresh("sh");
                    let mop = match op {
                        BinOp::Shl => MetalOp::Shl { val: l_id, shift },
                        BinOp::Shr => MetalOp::Sar { val: l_id, shift },
                        BinOp::UShr => MetalOp::Shr { val: l_id, shift },
                        _ => unreachable!(),
                    };
                    out.push(MetalNode::new(id.clone(), mop).with_ty(l_ty.clone(), l_cls));
                    return Ok((id, l_ty, l_cls));
                }
                // Constant-divisor Div/Rem: when the RHS is a compile-time non-zero
                // integer constant other than -1, the divisor is provably non-zero and
                // the `i64::MIN / -1` overflow trap is avoided, so we can mark the op
                // `proven_safe: true` (which lets it pass V9 even under speculation/masks).
                // Zero / -1 / non-constant / float divisors keep failing closed.
                // `FloorDiv` / `PyMod` are Python floor-division semantics (not the bare
                // sdiv/srem this MetalOp models), so they are excluded too. A negative
                // constant divisor is still a valid, safe integer divisor.
                // The `proven_safe` proof describes the emitted 64-bit node exactly:
                // a literal RHS lowers to a full-width I64 `IntConst`, so a narrower
                // context constant like `1 << 32` can never truncate to 0 here.
                // Note: no float-operand gate is needed. In AXON/polyglot source,
                // bare `Div`/`Mod` on float operands is not a thing that arises --
                // C int/float division is lowered by the frontend to fdiv ops before
                // this layer, and Python `float / int` is `PyDiv` (excluded above).
                let is_safe_div_rem = matches!(op, BinOp::Div | BinOp::Mod)
                    && Self::const_int(rhs).map(|d| d != 0 && d != -1) == Some(true);
                if is_safe_div_rem {
                    let (l_id, l_ty, l_cls) = self.lower_expr(lhs, out)?;
                    let (r_id, _r_ty, r_cls) = self.lower_expr(rhs, out)?;
                    // Only bare integer sdiv/srem is proven-safe here. A float LHS
                    // (F32/F64) would emit a Div/Rem node over F64 operands, which is
                    // neither a valid i64 division nor representable in MetalOp -- fail
                    // closed to the normal unproven path instead of emitting it.
                    if l_ty.is_float() {
                        let id = self.fresh("bin");
                        let out_cls = if self.target.is_gpu() {
                            if l_cls == RegClass::Vgpr || r_cls == RegClass::Vgpr {
                                RegClass::Vgpr
                            } else {
                                RegClass::Sgpr
                            }
                        } else {
                            RegClass::Xmm
                        };
                        let mop = match op {
                            BinOp::Div => MetalOp::Div { lhs: l_id, rhs: r_id, proven_safe: false },
                            _ => MetalOp::Rem { lhs: l_id, rhs: r_id, proven_safe: false },
                        };
                        out.push(MetalNode::new(id.clone(), mop).with_ty(l_ty.clone(), out_cls));
                        return Ok((id, l_ty, out_cls));
                    }
                    let id = self.fresh("bin");
                    let out_cls = if self.target.is_gpu() {
                        if l_cls == RegClass::Vgpr || r_cls == RegClass::Vgpr {
                            RegClass::Vgpr
                        } else {
                            RegClass::Sgpr
                        }
                    } else if l_ty.is_float() {
                        RegClass::Xmm
                    } else {
                        RegClass::Gp
                    };
                    let mop = match op {
                        BinOp::Div => MetalOp::Div { lhs: l_id, rhs: r_id, proven_safe: true },
                        _ => MetalOp::Rem { lhs: l_id, rhs: r_id, proven_safe: true },
                    };
                    out.push(MetalNode::new(id.clone(), mop).with_ty(l_ty.clone(), out_cls));
                    return Ok((id, l_ty, out_cls));
                }
                // --- Logical And/Or: short-circuit semantics via speculation-safe 0/1 mask ops ---
                // Eagerly evaluating `rhs` is only semantically equivalent to short-circuit
                // `&&`/`||` when `rhs` is pure and speculation-safe (no faults, no memory
                // loads, no unproven traps such as division, no calls), so check that FIRST
                // and fail closed with `err_unsupported` otherwise. Each side is then
                // canonicalized to a `0`/`1` I64 scalar register (`Select(0, 1)` for
                // comparison/Flags/Pred results, direct for integer scalars) and combined
                // with `BitAnd`/`BitOr`, which is exact on 0/1 operands.
                if matches!(op, BinOp::And | BinOp::Or) {
                    if !Self::expr_is_pure_select_safe(rhs) {
                        return Err(err_unsupported(
                            self.target,
                            &format!(
                                "logical operator {op:?} with impure or speculation-unsafe right operand"
                            ),
                        ));
                    }
                    let (l01, l_cls) = self.lower_bool_as_i64(lhs, out)?;
                    let rhs_start = out.len();
                    let (r01, r_cls) = self.lower_bool_as_i64(rhs, out)?;
                    if !Self::nodes_are_speculation_safe(&out[rhs_start..]) {
                        return Err(err_unsupported(
                            self.target,
                            &format!("logical operator {op:?} with speculation-unsafe lowered right operand"),
                        ));
                    }
                    let id = self.fresh("log");
                    let out_cls = if self.target.is_gpu() {
                        if l_cls == RegClass::Vgpr || r_cls == RegClass::Vgpr {
                            RegClass::Vgpr
                        } else {
                            RegClass::Sgpr
                        }
                    } else {
                        RegClass::Gp
                    };
                    let mop = if matches!(op, BinOp::And) {
                        MetalOp::BitAnd { lhs: l01, rhs: r01 }
                    } else {
                        MetalOp::BitOr { lhs: l01, rhs: r01 }
                    };
                    out.push(MetalNode::new(id.clone(), mop)
                        .with_ty(MetalType::Scalar(ScalarType::I64), out_cls));
                    return Ok((id, MetalType::Scalar(ScalarType::I64), out_cls));
                }
                // --- fast_math auto-FMA peephole fusion ---
                // When `fast_math` is enabled and we see `a * b + c` (or `c + a * b`),
                // fuse into a single `MetalOp::Fma` node if all operands are plain
                // non-Secret F64/F32 scalars.  Speculatively lower the three operands;
                // on any mismatch (wrong type, Secret, taint, or lowering error) roll
                // back cleanly (truncate out, restore seq and pending_vs_tokens) and
                // fall through to standard BinOp lowering — single-lowering contract.
                if self.fast_math && matches!(op, BinOp::Add) {
                    // Extract `(ma, mb, c)` in a single match — `ma`/`mb` are the two
                    // `Mul` operands, `c` is the remaining Add operand. Destructure the
                    // pair directly so nothing shadows the outer `BinOp::Add` operands
                    // (a shadowed `c` would silently lower the wrong expression).
                    let fma_operands: Option<(&Expr, &Expr, &Expr)> = match (lhs.as_ref(), rhs.as_ref()) {
                        (Expr::BinOp { op: BinOp::Mul, lhs: ma, rhs: mb }, c) =>
                            Some((ma.as_ref(), mb.as_ref(), c)),
                        (c, Expr::BinOp { op: BinOp::Mul, lhs: ma, rhs: mb }) =>
                            Some((ma.as_ref(), mb.as_ref(), c)),
                        _ => None,
                    };
                    if let Some((ma, mb, c)) = fma_operands {
                        let mark = out.len();
                        let saved_seq = self.seq;
                        let saved_vs = self.pending_vs_tokens.len();
                        let r = (|| -> Result<(String, String, String, MetalType, RegClass)> {
                            let (a_id, a_ty, a_cls) = self.lower_expr(ma, out)?;
                            let (b_id, b_ty, b_cls) = self.lower_expr(mb, out)?;
                            let (c_id, c_ty, c_cls) = self.lower_expr(c, out)?;
                            if !matches!(a_ty, MetalType::Scalar(ScalarType::F64 | ScalarType::F32))
                                || b_ty != a_ty
                                || c_ty != a_ty
                                || matches!(a_cls, RegClass::Flags | RegClass::Pred)
                                || matches!(b_cls, RegClass::Flags | RegClass::Pred)
                                || matches!(c_cls, RegClass::Flags | RegClass::Pred)
                            {
                                return Err(MetalError::EmitError {
                                    target: "fma_probe".into(),
                                    msg: "not a plain float Fma".into(),
                                });
                            }
                            Ok((a_id, b_id, c_id, a_ty, a_cls))
                        })();
                        match r {
                            Ok((a_id, b_id, c_id, fma_ty, _fma_cls)) => {
                                let id = self.fresh("fma_auto");
                                let out_cls = if self.target.is_gpu() {
                                    RegClass::Vgpr
                                } else {
                                    RegClass::Xmm
                                };
                                out.push(
                                    MetalNode::new(
                                        id.clone(),
                                        MetalOp::Fma { a: a_id, b: b_id, c: c_id },
                                    )
                                    .with_ty(fma_ty.clone(), out_cls),
                                );
                                return Ok((id, fma_ty, out_cls));
                            }
                            Err(_) => {
                                out.truncate(mark);
                                self.seq = saved_seq;
                                self.pending_vs_tokens.truncate(saved_vs);
                            }
                        }
                    }
                }
                // --- Integer strength-reduction & algebraic identity simplification ---
                // (1) Pure constant folding: when BOTH operands are compile-time integer
                //     constants (checked arithmetic, fail-closed on overflow), skip
                //     lowering lhs/rhs entirely and emit one `IntConst`.
                // (2) Zero-identity elimination: x+0, 0+x, x-0, x|0, x^0 elide the op.
                // (3) Mul by power-of-2 constant -> `Shl`; Mul by 1 elides the op.
                // Single-lowering contract: if a speculative probe determines the
                // non-constant operand is float, pointer, `Secret`, `Bool`, or has a
                // shift out of range for its bit width, we cleanly truncate `out` and
                // restore `self.seq` and `self.pending_vs_tokens` before falling through
                // to generic lowering — leaving zero duplicated or dangling IR nodes.
                if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor) {
                    if let Some(val) = Self::const_int(e) {
                        let id = self.fresh("fold");
                        let ty = MetalType::Scalar(ScalarType::I64);
                        let cls = if self.target.is_gpu() { RegClass::Sgpr } else { RegClass::Gp };
                        out.push(MetalNode::new(id.clone(), MetalOp::IntConst { value: val })
                            .with_ty(ty.clone(), cls));
                        return Ok((id, ty, cls));
                    }

                    // `Shl`-eligible Mul candidate: `k` is a power-of-two >= 2, the
                    // non-constant side `side` is a plain integer scalar (never float,
                    // pointer, `Secret`, or `Bool`), and `shift` is representable at the
                    // side's bit width (x86-64 `shl r32, imm8` masks the count mod 32,
                    // so a `shift >= 32` on an I32/U32 would silently wrap to 0).
                    let shl_shift_for = |k: i64, side: &MetalType| -> Option<u8> {
                        if k <= 1 || !(k as u64).is_power_of_two() {
                            return None;
                        }
                        let shift = (k as u64).trailing_zeros() as u8;
                        if !(1..=62).contains(&shift) {
                            return None;
                        }
                        let bit_width = match side {
                            MetalType::Scalar(ScalarType::I64 | ScalarType::U64) => 64,
                            MetalType::Scalar(ScalarType::I32 | ScalarType::U32) => 32,
                            _ => return None,
                        };
                        if shift < bit_width as u8 { Some(shift) } else { None }
                    };

                    // The non-constant side qualifies for identity elision when it is a
                    // plain integer scalar: never float, pointer, `Secret`, or `Bool`.
                    let plain_int_scalar = |t: &MetalType| -> bool {
                        matches!(t, MetalType::Scalar(s)
                            if matches!(s, ScalarType::I64 | ScalarType::I32
                                | ScalarType::U64 | ScalarType::U32))
                    };

                    let l_const = Self::const_int(lhs);
                    let r_const = Self::const_int(rhs);

                    match op {
                        // x + 0 / 0 + x: elide the Add when the other side is an
                        // integer scalar.
                        BinOp::Add if l_const == Some(0) || r_const == Some(0) => {
                            let mark = out.len();
                            let saved_seq = self.seq;
                            let saved_vs = self.pending_vs_tokens.len();
                            let var_e = if l_const == Some(0) { rhs } else { lhs };
                            if let Ok((vid, vty, vcls)) = self.lower_expr(var_e, out) {
                                if plain_int_scalar(&vty) {
                                    return Ok((vid, vty, vcls));
                                }
                            }
                            out.truncate(mark);
                            self.seq = saved_seq;
                            self.pending_vs_tokens.truncate(saved_vs);
                        }
                        // x - 0: elide the Sub when the other side is an integer scalar.
                        BinOp::Sub if r_const == Some(0) => {
                            let mark = out.len();
                            let saved_seq = self.seq;
                            let saved_vs = self.pending_vs_tokens.len();
                            if let Ok((l_id, l_ty, l_cls)) = self.lower_expr(lhs, out) {
                                if plain_int_scalar(&l_ty) {
                                    return Ok((l_id, l_ty, l_cls));
                                }
                            }
                            out.truncate(mark);
                            self.seq = saved_seq;
                            self.pending_vs_tokens.truncate(saved_vs);
                        }
                        // x | 0 / x ^ 0: elide the bitwise op when the other side is
                        // an integer scalar.
                        BinOp::BitOr | BinOp::BitXor if l_const == Some(0) || r_const == Some(0) => {
                            let mark = out.len();
                            let saved_seq = self.seq;
                            let saved_vs = self.pending_vs_tokens.len();
                            let var_e = if l_const == Some(0) { rhs } else { lhs };
                            if let Ok((vid, vty, vcls)) = self.lower_expr(var_e, out) {
                                if plain_int_scalar(&vty) {
                                    return Ok((vid, vty, vcls));
                                }
                            }
                            out.truncate(mark);
                            self.seq = saved_seq;
                            self.pending_vs_tokens.truncate(saved_vs);
                        }
                        // x & -1 / -1 & x: elide the BitAnd when the other side is an
                        // integer scalar (the all-ones mask is the multiplicative/bitwise
                        // identity). Same single-lowering contract as the arms above:
                        // speculative probe, clean rollback on float/pointer/Secret/Bool.
                        BinOp::BitAnd if l_const == Some(-1) || r_const == Some(-1) => {
                            let mark = out.len();
                            let saved_seq = self.seq;
                            let saved_vs = self.pending_vs_tokens.len();
                            let var_e = if l_const == Some(-1) { rhs } else { lhs };
                            if let Ok((vid, vty, vcls)) = self.lower_expr(var_e, out) {
                                if plain_int_scalar(&vty) {
                                    return Ok((vid, vty, vcls));
                                }
                            }
                            out.truncate(mark);
                            self.seq = saved_seq;
                            self.pending_vs_tokens.truncate(saved_vs);
                        }
                        // x * 1: elide the Mul when the other side is an integer scalar.
                        BinOp::Mul if l_const == Some(1) || r_const == Some(1) => {
                            let mark = out.len();
                            let saved_seq = self.seq;
                            let saved_vs = self.pending_vs_tokens.len();
                            let var_e = if l_const == Some(1) { rhs } else { lhs };
                            if let Ok((vid, vty, vcls)) = self.lower_expr(var_e, out) {
                                if plain_int_scalar(&vty) {
                                    return Ok((vid, vty, vcls));
                                }
                            }
                            out.truncate(mark);
                            self.seq = saved_seq;
                            self.pending_vs_tokens.truncate(saved_vs);
                        }
                        // x * 2^k (k >= 1): rewrite to `Shl { shift: k }` when the
                        // other side is an integer scalar and the shift is representable
                        // at its bit width.
                        BinOp::Mul => {
                            if let Some(k) = l_const {
                                let mark = out.len();
                                let saved_seq = self.seq;
                                let saved_vs = self.pending_vs_tokens.len();
                                if let Ok((r_id, r_ty, r_cls)) = self.lower_expr(rhs, out) {
                                    if let Some(shift) = shl_shift_for(k, &r_ty) {
                                        let id = self.fresh("shl");
                                        out.push(MetalNode::new(id.clone(), MetalOp::Shl { val: r_id, shift })
                                            .with_ty(r_ty.clone(), r_cls));
                                        return Ok((id, r_ty, r_cls));
                                    }
                                }
                                out.truncate(mark);
                                self.seq = saved_seq;
                                self.pending_vs_tokens.truncate(saved_vs);
                            }
                            if let Some(k) = r_const {
                                let mark = out.len();
                                let saved_seq = self.seq;
                                let saved_vs = self.pending_vs_tokens.len();
                                if let Ok((l_id, l_ty, l_cls)) = self.lower_expr(lhs, out) {
                                    if let Some(shift) = shl_shift_for(k, &l_ty) {
                                        let id = self.fresh("shl");
                                        out.push(MetalNode::new(id.clone(), MetalOp::Shl { val: l_id, shift })
                                            .with_ty(l_ty.clone(), l_cls));
                                        return Ok((id, l_ty, l_cls));
                                    }
                                }
                                out.truncate(mark);
                                self.seq = saved_seq;
                                self.pending_vs_tokens.truncate(saved_vs);
                            }
                        }
                        _ => {}
                    }
                }

                // When one operand is a plain FloatLit and the other is `Scalar(F32)`,
                // emit the literal as `Scalar(F32)` so C expressions like `x < 0.0f` or
                // `2.0f * x` stay single-precision end-to-end without V2 type mismatch.
                let (mut l_id, mut l_ty, mut l_cls, mut r_id, mut r_ty, mut r_cls) = if let Some(lfv) = Self::const_float_lit(lhs) {
                    let (r_id, r_ty, r_cls) = self.lower_expr(rhs, out)?;
                    let l_ty = if r_ty == MetalType::Scalar(ScalarType::F32) {
                        MetalType::Scalar(ScalarType::F32)
                    } else {
                        MetalType::Scalar(ScalarType::F64)
                    };
                    let l_cls = if self.target.is_gpu() { RegClass::Sgpr } else { RegClass::Xmm };
                    let l_id = self.fresh("fc");
                    out.push(MetalNode::new(l_id.clone(), MetalOp::FloatConst { value: lfv }).with_ty(l_ty.clone(), l_cls));
                    (l_id, l_ty, l_cls, r_id, r_ty, r_cls)
                } else {
                    let (l_id, l_ty, l_cls) = self.lower_expr(lhs, out)?;
                    if l_ty == MetalType::Scalar(ScalarType::F32) {
                        if let Some(rfv) = Self::const_float_lit(rhs) {
                            let r_ty = MetalType::Scalar(ScalarType::F32);
                            let r_cls = if self.target.is_gpu() { RegClass::Sgpr } else { RegClass::Xmm };
                            let r_id = self.fresh("fc");
                            out.push(MetalNode::new(r_id.clone(), MetalOp::FloatConst { value: rfv }).with_ty(r_ty.clone(), r_cls));
                            (l_id, l_ty, l_cls, r_id, r_ty, r_cls)
                        } else {
                            let (r_id, r_ty, r_cls) = self.lower_expr(rhs, out)?;
                            (l_id, l_ty, l_cls, r_id, r_ty, r_cls)
                        }
                    } else {
                        let (r_id, r_ty, r_cls) = self.lower_expr(rhs, out)?;
                        (l_id, l_ty, l_cls, r_id, r_ty, r_cls)
                    }
                };
                // Promote plain non-Secret I32 <-> I64 mixed arithmetic/comparisons via
                // explicit `MetalOp::SignExtend` (e.g. `i * K + k` where `i` is a CountedLoop
                // I64 induction variable and `K` is an `int` I32 C parameter), keeping V2 strict!
                if matches!(
                    op,
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne
                ) {
                    let i64_ty = MetalType::Scalar(ScalarType::I64);
                    let i32_ty = MetalType::Scalar(ScalarType::I32);
                    if l_ty == i64_ty && r_ty == i32_ty && !matches!(r_cls, RegClass::Flags | RegClass::Pred) {
                        let sid = self.fresh("sext");
                        let scls = if self.target.is_gpu() { r_cls } else { RegClass::Gp };
                        out.push(MetalNode::new(sid.clone(), MetalOp::SignExtend { val: r_id }).with_ty(i64_ty.clone(), scls));
                        r_id = sid;
                        r_ty = i64_ty;
                        r_cls = scls;
                    } else if l_ty == i32_ty && r_ty == i64_ty && !matches!(l_cls, RegClass::Flags | RegClass::Pred) {
                        let sid = self.fresh("sext");
                        let scls = if self.target.is_gpu() { l_cls } else { RegClass::Gp };
                        out.push(MetalNode::new(sid.clone(), MetalOp::SignExtend { val: l_id }).with_ty(i64_ty.clone(), scls));
                        l_id = sid;
                        l_ty = i64_ty;
                        l_cls = scls;
                    }
                }
                let _ = &r_ty;
                let id = self.fresh("bin");
                let out_cls = if self.target.is_gpu() {
                    if l_cls == RegClass::Vgpr || r_cls == RegClass::Vgpr {
                        RegClass::Vgpr
                    } else {
                        RegClass::Sgpr
                    }
                } else if l_ty.is_float() {
                    RegClass::Xmm
                } else {
                    RegClass::Gp
                };
                let (mop, mty, fcls) = match op {
                    BinOp::Add => (MetalOp::Add { lhs: l_id, rhs: r_id }, l_ty, out_cls),
                    BinOp::Sub => (MetalOp::Sub { lhs: l_id, rhs: r_id }, l_ty, out_cls),
                    BinOp::Mul => (MetalOp::Mul { lhs: l_id, rhs: r_id }, l_ty, out_cls),
                    BinOp::Div | BinOp::FloorDiv => (MetalOp::Div { lhs: l_id, rhs: r_id, proven_safe: false }, l_ty, out_cls),
                    BinOp::Mod | BinOp::PyMod => (MetalOp::Rem { lhs: l_id, rhs: r_id, proven_safe: false }, l_ty, out_cls),
                    BinOp::BitAnd => (MetalOp::BitAnd { lhs: l_id, rhs: r_id }, l_ty, out_cls),
                    BinOp::BitOr => (MetalOp::BitOr { lhs: l_id, rhs: r_id }, l_ty, out_cls),
                    BinOp::BitXor => (MetalOp::BitXor { lhs: l_id, rhs: r_id }, l_ty, out_cls),
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne => {
                        let pred = match op {
                            BinOp::Lt => CmpOp::Lt,
                            BinOp::Le => CmpOp::Le,
                            BinOp::Gt => CmpOp::Gt,
                            BinOp::Ge => CmpOp::Ge,
                            BinOp::Eq => CmpOp::Eq,
                            BinOp::Ne => CmpOp::Ne,
                            _ => unreachable!(),
                        };
                        (
                            MetalOp::Cmp { pred, lhs: l_id, rhs: r_id },
                            MetalType::Scalar(ScalarType::Bool),
                            if self.target.is_gpu() { RegClass::Pred } else { RegClass::Flags },
                        )
                    }
                    BinOp::And | BinOp::Or => unreachable!(), // handled before operand lowering
                    BinOp::Shl | BinOp::Shr | BinOp::UShr => unreachable!(),
                };
                out.push(MetalNode::new(id.clone(), mop).with_ty(mty.clone(), fcls));
                Ok((id, mty, fcls))
            }
            Expr::Select { cond, then_expr, else_expr } => {
                // Constant-boolean fold: when the condition is a compile-time boolean
                // literal, lower ONLY the selected branch and emit no `MetalOp::Select`
                // at all (the unselected branch is never lowered).
                if let Expr::BoolLit { value } = cond.as_ref() {
                    return self.lower_expr(if *value { then_expr } else { else_expr }, out);
                }
                let (c_id, _, c_cls) = self.lower_expr(cond, out)?;
                let (t_id, t_ty, t_cls) = self.lower_expr(then_expr, out)?;
                let (e_id, _, e_cls) = self.lower_expr(else_expr, out)?;
                let out_cls = if self.target.is_gpu()
                    && (c_cls == RegClass::Vgpr || t_cls == RegClass::Vgpr || e_cls == RegClass::Vgpr)
                {
                    RegClass::Vgpr
                } else {
                    t_cls
                };
                let id = self.fresh("sel");
                out.push(
                    MetalNode::new(id.clone(), MetalOp::Select { cond: c_id, then_val: t_id, else_val: e_id })
                        .with_ty(t_ty.clone(), out_cls),
                );
                Ok((id, t_ty, out_cls))
            }
            Expr::Cast { expr, target } => {
                let (v_id, v_ty, v_cls) = self.lower_expr(expr, out)?;
                let dst_ty = map_poly_type(*target)?;
                // Same-type no-op cast (including floats/pointers) — identity.
                // (An exact no-op preserves the type as-is, so any taint on
                // `v_ty` is carried through unchanged.)
                if v_ty == dst_ty {
                    return Ok((v_id, v_ty, v_cls));
                }
                // Never strip taint: a reinterpretation cast must not change the
                // secrecy of the value. Fail closed whenever the operand or the
                // destination is secret, so a secret value can never be silently
                // declassified into a public type (or vice versa).
                if v_ty.is_secret() || dst_ty.is_secret() {
                    return Err(err_unsupported(
                        self.target,
                        &format!("cast from {v_ty:?} to {dst_ty:?} (secret operand)"),
                    ));
                }
                // Same-bit-width signed/unsigned integer reinterpretation.
                let is_int_scalar =
                    |t: &MetalType| matches!(t, MetalType::Scalar(ScalarType::I64 | ScalarType::I32 | ScalarType::U64 | ScalarType::U32));
                let v_int = matches!(v_ty, MetalType::Scalar(_s) if is_int_scalar(&v_ty));
                let d_int = matches!(dst_ty, MetalType::Scalar(_s) if is_int_scalar(&dst_ty));
                if v_int && d_int && !matches!(v_cls, RegClass::Flags | RegClass::Pred) {
                    if let (MetalType::Scalar(v_s), MetalType::Scalar(d_s)) = (&v_ty, &dst_ty) {
                        if v_s.byte_size() == d_s.byte_size() {
                            return Ok((v_id, dst_ty, v_cls));
                        }
                    }
                }
                // Signed 64-bit integer <-> IEEE-754 f64 conversions (`cvtsi2sd` / `cvttsd2si`).
                // Secret operands were already rejected above; I32/U32/U64/pointer casts
                // continue to fail closed.
                if !matches!(v_cls, RegClass::Flags | RegClass::Pred) {
                    match (&v_ty, &dst_ty) {
                        (MetalType::Scalar(ScalarType::I64), MetalType::Scalar(ScalarType::F64)) => {
                            let id = self.fresh("i2f");
                            let out_cls = if self.target.is_gpu() { RegClass::Vgpr } else { RegClass::Xmm };
                            out.push(
                                MetalNode::new(id.clone(), MetalOp::IntToFloat { val: v_id })
                                    .with_ty(MetalType::Scalar(ScalarType::F64), out_cls),
                            );
                            return Ok((id, MetalType::Scalar(ScalarType::F64), out_cls));
                        }
                        (MetalType::Scalar(ScalarType::I64), MetalType::Scalar(ScalarType::F32)) => {
                            let id = self.fresh("i2f32");
                            let out_cls = if self.target.is_gpu() { RegClass::Vgpr } else { RegClass::Xmm };
                            out.push(
                                MetalNode::new(id.clone(), MetalOp::IntToFloat { val: v_id })
                                    .with_ty(MetalType::Scalar(ScalarType::F32), out_cls),
                            );
                            return Ok((id, MetalType::Scalar(ScalarType::F32), out_cls));
                        }
                        (MetalType::Scalar(ScalarType::F64), MetalType::Scalar(ScalarType::I64)) => {
                            let id = self.fresh("f2i");
                            let out_cls = if self.target.is_gpu() { RegClass::Vgpr } else { RegClass::Gp };
                            out.push(
                                MetalNode::new(id.clone(), MetalOp::FloatToInt { val: v_id })
                                    .with_ty(MetalType::Scalar(ScalarType::I64), out_cls),
                            );
                            return Ok((id, MetalType::Scalar(ScalarType::I64), out_cls));
                        }
                        (MetalType::Scalar(ScalarType::F32), MetalType::Scalar(ScalarType::I64)) => {
                            let id = self.fresh("f322i");
                            let out_cls = if self.target.is_gpu() { RegClass::Vgpr } else { RegClass::Gp };
                            out.push(
                                MetalNode::new(id.clone(), MetalOp::FloatToInt { val: v_id })
                                    .with_ty(MetalType::Scalar(ScalarType::I64), out_cls),
                            );
                            return Ok((id, MetalType::Scalar(ScalarType::I64), out_cls));
                        }
                        (MetalType::Scalar(ScalarType::F32), MetalType::Scalar(ScalarType::F64)) => {
                            let id = self.fresh("f322f64");
                            let out_cls = if self.target.is_gpu() { RegClass::Vgpr } else { RegClass::Xmm };
                            out.push(
                                MetalNode::new(id.clone(), MetalOp::FloatToFloat { val: v_id })
                                    .with_ty(MetalType::Scalar(ScalarType::F64), out_cls),
                            );
                            return Ok((id, MetalType::Scalar(ScalarType::F64), out_cls));
                        }
                        (MetalType::Scalar(ScalarType::F64), MetalType::Scalar(ScalarType::F32)) => {
                            let id = self.fresh("f642f32");
                            let out_cls = if self.target.is_gpu() { RegClass::Vgpr } else { RegClass::Xmm };
                            out.push(
                                MetalNode::new(id.clone(), MetalOp::FloatToFloat { val: v_id })
                                    .with_ty(MetalType::Scalar(ScalarType::F32), out_cls),
                            );
                            return Ok((id, MetalType::Scalar(ScalarType::F32), out_cls));
                        }
                        (MetalType::Scalar(ScalarType::I32), MetalType::Scalar(ScalarType::I64)) => {
                            let id = self.fresh("sext");
                            let out_cls = if self.target.is_gpu() { v_cls } else { RegClass::Gp };
                            out.push(
                                MetalNode::new(id.clone(), MetalOp::SignExtend { val: v_id })
                                    .with_ty(MetalType::Scalar(ScalarType::I64), out_cls),
                            );
                            return Ok((id, MetalType::Scalar(ScalarType::I64), out_cls));
                        }
                        _ => {}
                    }
                }
                // Fail closed on narrowing/widening/unsigned/pointer casts.
                Err(err_unsupported(
                    self.target,
                    &format!("cast from {v_ty:?} to {dst_ty:?}"),
                ))
            }
            Expr::Call { callee, args } => {
                // Pure fail-closed math intrinsics (plain non-Secret scalars only).
                match (callee.as_str(), args.as_slice()) {
                    ("sqrt" | "sqrtf" | "math.sqrt" | "Math.sqrt", [arg]) => {
                        let (v_id, v_ty, v_cls) = self.lower_expr(arg, out)?;
                        if !matches!(v_ty, MetalType::Scalar(ScalarType::F64 | ScalarType::F32))
                            || matches!(v_cls, RegClass::Flags | RegClass::Pred)
                        {
                            return Err(err_unsupported(
                                self.target,
                                &format!("sqrt on non-F64/F32 operand {v_ty:?}"),
                            ));
                        }
                        let id = self.fresh("sqrt");
                        let out_cls = if self.target.is_gpu() { RegClass::Vgpr } else { RegClass::Xmm };
                        out.push(
                            MetalNode::new(id.clone(), MetalOp::Sqrt { val: v_id })
                                .with_ty(v_ty.clone(), out_cls),
                        );
                        Ok((id, v_ty, out_cls))
                    }
                    (
                        "floor" | "floorf" | "math.floor" | "Math.floor"
                        | "ceil" | "ceilf" | "math.ceil" | "Math.ceil"
                        | "trunc" | "truncf" | "math.trunc" | "Math.trunc",
                        [arg],
                    ) => {
                        let (v_id, v_ty, v_cls) = self.lower_expr(arg, out)?;
                        if !matches!(v_ty, MetalType::Scalar(ScalarType::F64 | ScalarType::F32))
                            || matches!(v_cls, RegClass::Flags | RegClass::Pred)
                        {
                            return Err(err_unsupported(
                                self.target,
                                &format!("{callee} on non-F64/F32 operand {v_ty:?}"),
                            ));
                        }
                        let mode = if callee.contains("floor") {
                            RoundMode::Floor
                        } else if callee.contains("ceil") {
                            RoundMode::Ceil
                        } else {
                            RoundMode::Trunc
                        };
                        let id = self.fresh("rnd");
                        let out_cls = if self.target.is_gpu() { RegClass::Vgpr } else { RegClass::Xmm };
                        out.push(
                            MetalNode::new(id.clone(), MetalOp::Round { mode, val: v_id })
                                .with_ty(v_ty.clone(), out_cls),
                        );
                        Ok((id, v_ty, out_cls))
                    }
                    ("fabs" | "fabsf" | "Math.abs", [arg]) => {
                        let (v_id, v_ty, v_cls) = self.lower_expr(arg, out)?;
                        if !matches!(v_ty, MetalType::Scalar(ScalarType::F64 | ScalarType::F32))
                            || matches!(v_cls, RegClass::Flags | RegClass::Pred)
                        {
                            return Err(err_unsupported(
                                self.target,
                                &format!("{callee} on non-F64/F32 operand {v_ty:?}"),
                            ));
                        }
                        let id = self.fresh("fabs");
                        let out_cls = if self.target.is_gpu() { RegClass::Vgpr } else { RegClass::Xmm };
                        out.push(
                            MetalNode::new(id.clone(), MetalOp::Abs { val: v_id })
                                .with_ty(v_ty.clone(), out_cls),
                        );
                        Ok((id, v_ty, out_cls))
                    }
                    ("fma" | "fmaf" | "math.fma", [a_e, b_e, c_e]) => {
                        let (a_id, a_ty, a_cls) = self.lower_expr(a_e, out)?;
                        let (b_id, b_ty, b_cls) = self.lower_expr(b_e, out)?;
                        let (c_id, c_ty, c_cls) = self.lower_expr(c_e, out)?;
                        let is_valid_fp = matches!(a_ty, MetalType::Scalar(ScalarType::F64 | ScalarType::F32));
                        if !is_valid_fp
                            || b_ty != a_ty
                            || c_ty != a_ty
                            || matches!(a_cls, RegClass::Flags | RegClass::Pred)
                            || matches!(b_cls, RegClass::Flags | RegClass::Pred)
                            || matches!(c_cls, RegClass::Flags | RegClass::Pred)
                        {
                            return Err(err_unsupported(
                                self.target,
                                &format!("fma on invalid/mismatched operands ({a_ty:?}, {b_ty:?}, {c_ty:?})"),
                            ));
                        }
                        let id = self.fresh("fma");
                        let out_cls = if self.target.is_gpu() { RegClass::Vgpr } else { RegClass::Xmm };
                        out.push(
                            MetalNode::new(id.clone(), MetalOp::Fma { a: a_id, b: b_id, c: c_id })
                                .with_ty(a_ty.clone(), out_cls),
                        );
                        Ok((id, a_ty, out_cls))
                    }
                    ("min" | "max", [a_e, b_e]) => {
                        let (a_id, a_ty, a_cls) = self.lower_expr(a_e, out)?;
                        let (b_id, b_ty, b_cls) = self.lower_expr(b_e, out)?;
                        let i64_ty = MetalType::Scalar(ScalarType::I64);
                        if a_ty != i64_ty
                            || b_ty != i64_ty
                            || matches!(a_cls, RegClass::Flags | RegClass::Pred)
                            || matches!(b_cls, RegClass::Flags | RegClass::Pred)
                        {
                            return Err(err_unsupported(
                                self.target,
                                &format!("{callee} on non-I64 operands ({a_ty:?}, {b_ty:?})"),
                            ));
                        }
                        let pred = if callee == "min" { CmpOp::Lt } else { CmpOp::Gt };
                        let cmp_id = self.fresh("mmcmp");
                        let cmp_cls = if self.target.is_gpu() { RegClass::Pred } else { RegClass::Flags };
                        out.push(
                            MetalNode::new(
                                cmp_id.clone(),
                                MetalOp::Cmp { pred, lhs: a_id.clone(), rhs: b_id.clone() },
                            )
                            .with_ty(MetalType::Scalar(ScalarType::Bool), cmp_cls),
                        );
                        let id = self.fresh(callee);
                        let out_cls = if self.target.is_gpu() { RegClass::Vgpr } else { RegClass::Gp };
                        out.push(
                            MetalNode::new(
                                id.clone(),
                                MetalOp::Select { cond: cmp_id, then_val: a_id, else_val: b_id },
                            )
                            .with_ty(i64_ty.clone(), out_cls),
                        );
                        Ok((id, i64_ty, out_cls))
                    }
                    _ => Err(err_unsupported(self.target, &format!("call `{callee}` with {} args", args.len()))),
                }
            }
            other => Err(err_unsupported(self.target, &format!("expression {other:?}"))),
        }
    }

    /// Lower `expr` to a canonical `0`/`1` I64 scalar register.
    ///
    /// Fail closed on `Secret`-wrapped values (never silently strip taint), floats,
    /// pointers, vectors, void, and any other non-scalar type. Comparison results
    /// (`Flags`/`Pred`) and integer scalar registers are both canonicalized through a
    /// `Select(cond, 1, 0)` node: on x86_64 a fused `cmp_map` condition emits
    /// `cmp`+`cmov<cc>`, while a plain integer condition emits `test cond, cond; cmovne`.
    ///
    /// The `Select` node defines an `I64` *value* (never a condition class): `Gp` on
    /// x86_64, and `Vgpr` on GPU (avoiding any V3 `vgpr -> sgpr` demotion from per-lane
    /// comparison operands, with `wave_uniform_effect = true` for V6).
    fn lower_bool_as_i64(
        &mut self,
        expr: &Expr,
        out: &mut Vec<MetalNode>,
    ) -> Result<(String, RegClass)> {
        let (v_id, v_ty, _v_cls) = self.lower_expr(expr, out)?;
        // Explicit fail-closed allowlist: match `v_ty` directly (no `.strip_secret()`)
        // so `Secret`-wrapped operands are rejected instead of silently declassified,
        // and floats, void, pointers, and vectors are refused.
        if !matches!(v_ty, MetalType::Scalar(s) if !matches!(s, ScalarType::Void))
            || v_ty.is_float()
        {
            return Err(err_unsupported(
                self.target,
                &format!(
                    "logical operand of type {v_ty:?} (only non-secret, non-float, non-void scalar operands are supported)"
                ),
            ));
        }
        // Canonicalize to a 0/1 I64 register. The constant operands are uniform
        // (Sgpr on GPU, Gp on x86_64); the Select *defines a value* and must never
        // propagate the operand's `Flags`/`Pred` class.
        //
        // GPU: the Select is always `Vgpr`-class. V3 forbids an SGPR op reading a
        // VGPR-class value, and a comparison operand is lane data, so an SGPR-class
        // Select would immediately demote. The 0/1 canonicalization only reads
        // uniform constants plus the (already V1-V15 validated) operand value, so
        // its effect is uniform across the wave; mark it `wave_uniform_effect` (the
        // V6 divergent-mask escape hatch) so the lane data needs no extra
        // `s_mov_b32` hop.
        //
        // x86_64: single scalar `Gp` register; no wave concept, no mask context.
        let const_cls = if self.target.is_gpu() { RegClass::Sgpr } else { RegClass::Gp };
        let sel_cls = if self.target.is_gpu() { RegClass::Vgpr } else { RegClass::Gp };
        let ty_i64 = MetalType::Scalar(ScalarType::I64);
        let one_id = self.fresh("ic");
        out.push(
            MetalNode::new(one_id.clone(), MetalOp::IntConst { value: 1 })
                .with_ty(ty_i64.clone(), const_cls),
        );
        let zero_id = self.fresh("ic");
        out.push(
            MetalNode::new(zero_id.clone(), MetalOp::IntConst { value: 0 })
                .with_ty(ty_i64.clone(), const_cls),
        );
        let id = self.fresh("b01");
        let mut sel = MetalNode::new(
            id.clone(),
            MetalOp::Select { cond: v_id, then_val: one_id, else_val: zero_id },
        )
        .with_ty(ty_i64.clone(), sel_cls);
        if self.target.is_gpu() {
            // 0/1 canonicalization of a validated operand is wave-uniform (see above).
            sel.wave_uniform_effect = true;
        }
        out.push(sel);
        Ok((id, sel_cls))
    }

    /// Return true iff an expression is pure, non-floating, and free of memory loads
    /// or calls — safe to evaluate speculatively for branchless `MetalOp::Select` merge.
    fn expr_is_pure_select_safe(e: &Expr) -> bool {
        match e {
            Expr::IntLit { .. } | Expr::FloatLit { .. } | Expr::BoolLit { .. } | Expr::Var { .. } => true,
            Expr::UnaryOp { expr, .. } => Self::expr_is_pure_select_safe(expr),
            Expr::BinOp { lhs, rhs, .. } => {
                Self::expr_is_pure_select_safe(lhs) && Self::expr_is_pure_select_safe(rhs)
            }
            Expr::Select { cond, then_expr, else_expr } => {
                Self::expr_is_pure_select_safe(cond)
                    && Self::expr_is_pure_select_safe(then_expr)
                    && Self::expr_is_pure_select_safe(else_expr)
            }
            Expr::Cast { expr, .. } => Self::expr_is_pure_select_safe(expr),
            Expr::Call { callee, args } => {
                matches!(
                    (callee.as_str(), args.len()),
                    ("sqrt" | "sqrtf" | "math.sqrt" | "Math.sqrt", 1)
                        | ("floor" | "floorf" | "math.floor" | "Math.floor", 1)
                        | ("ceil" | "ceilf" | "math.ceil" | "Math.ceil", 1)
                        | ("trunc" | "truncf" | "math.trunc" | "Math.trunc", 1)
                        | ("fabs" | "fabsf" | "Math.abs", 1)
                        | ("fma" | "fmaf" | "math.fma", 3)
                        | ("min" | "max", 2)
                ) && args.iter().all(Self::expr_is_pure_select_safe)
            }
            _ => false,
        }
    }

    /// Return true iff a branch body consists exclusively of pure scalar variable
    /// declarations/assignments (no side effects, control flow, or memory ops).
    /// Nested `Stmt::If` bodies are scanned recursively (depth-bounded, `MAX_SELECT_BRANCH_DEPTH`):
    /// an inner `If` qualifies as pure when *both* of its branches are pure, because its
    /// speculative `Select` merge either succeeds (yielding speculation-safe nodes) or the
    /// whole outer merge fails closed — so a depth-limited scan stays sound.
    fn is_pure_select_branch(stmts: &[Stmt]) -> bool {
        Self::is_pure_select_branch_depth(stmts, MAX_SELECT_BRANCH_DEPTH)
    }

    /// Depth-bounded recursive pure-branch scan. `depth == 0` rejects any `Stmt::If`
    /// (fail-closed); only pure scalar decls/assigns and, while depth remains, `If`s whose
    /// condition is pure and whose both bodies are recursively pure qualify.
    fn is_pure_select_branch_depth(stmts: &[Stmt], depth: u8) -> bool {
        stmts.iter().all(|s| match s {
            Stmt::VarDecl { init, .. } | Stmt::Assign { value: init, .. } => {
                Self::expr_is_pure_select_safe(init)
            }
            Stmt::If { cond, then_body, else_body } if depth > 0 => {
                Self::expr_is_pure_select_safe(cond)
                    && Self::is_pure_select_branch_depth(then_body, depth - 1)
                    && Self::is_pure_select_branch_depth(else_body, depth - 1)
            }
            _ => false,
        })
    }

    /// Return true iff every lowered node is provably speculation-safe (V9):
    /// no memory loads/stores, calls, barriers, control flow, or unproven traps.
    fn nodes_are_speculation_safe(nodes: &[MetalNode]) -> bool {
        nodes.iter().all(|n| match &n.op {
            MetalOp::Load { .. }
            | MetalOp::LoadVec4 { .. }
            | MetalOp::TmaLoad { .. }
            | MetalOp::Store { .. }
            | MetalOp::StoreVec4 { .. }
            | MetalOp::Return { .. }
            | MetalOp::Call { .. }
            | MetalOp::Await { .. }
            | MetalOp::Barrier { .. }
            | MetalOp::If { .. }
            | MetalOp::Mask { .. }
            | MetalOp::Loop { .. }
            | MetalOp::CountedLoop { .. }
            | MetalOp::WhileMask { .. }
            | MetalOp::Break
            | MetalOp::Continue => false,
            MetalOp::Div { proven_safe, .. } | MetalOp::Rem { proven_safe, .. } => *proven_safe,
            _ => true,
        })
    }

    /// Scalar types cleanly supported by branchless `MetalOp::Select`
    /// (`CMOVcc` / `SEL` / `v_cndmask` / `v_blendpd`) across all three targets.
    /// `F64` selects go through the IEEE-754 NaN-safe F64 XMM `Select` path
    /// (`movapd` + `comisd`-patched branch); `F32` stays excluded because the
    /// x86_64 emitter is F64-only. `Secret`-wrapped types are checked via
    /// `strip_secret`, mirroring the pre-existing integer policy (integer
    /// `Secret` types were already mergeable here); the per-branch
    /// `nodes_are_speculation_safe` scan keeps V9 speculation safety intact.
    fn is_select_mergeable_ty(ty: &MetalType) -> bool {
        matches!(
            ty.strip_secret(),
            MetalType::Scalar(
                ScalarType::I64
                    | ScalarType::I32
                    | ScalarType::U64
                    | ScalarType::U32
                    | ScalarType::Bool
                    | ScalarType::F64
                    | ScalarType::F32
            )
        )
    }

    /// Scan a runtime `CountedLoop` body for unsupported control flow (`while`,
    /// `break`/`continue`/`return`, or shadowing outer variables / active loop
    /// induction vars) and recursively collect all outer variables mutated inside
    /// `body` — including mutations inside nested `Stmt::ForRange` and `Stmt::If`
    /// blocks (sorted deterministically via `BTreeSet`).
    fn scan_counted_loop_body(
        stmts: &[Stmt],
        loop_vars: &mut Vec<String>,
        outer_env: &HashMap<String, (String, MetalType, RegClass)>,
        mutated_outer: &mut BTreeSet<String>,
        target: TargetArch,
    ) -> Result<()> {
        for s in stmts {
            match s {
                Stmt::Break | Stmt::Continue | Stmt::Return { .. } => {
                    return Err(err_unsupported(
                        target,
                        "`CountedLoop` body containing `break`/`continue`/`return`",
                    ));
                }
                Stmt::While { .. } => {
                    return Err(err_unsupported(
                        target,
                        "`while` loop inside `CountedLoop`",
                    ));
                }
                Stmt::ForRange { var: inner_var, body: inner_body, .. } => {
                    if outer_env.contains_key(inner_var) || loop_vars.iter().any(|v| v == inner_var) {
                        return Err(err_unsupported(
                            target,
                            &format!("nested `ForRange` shadows outer/loop variable `{inner_var}`"),
                        ));
                    }
                    loop_vars.push(inner_var.clone());
                    let res = Self::scan_counted_loop_body(inner_body, loop_vars, outer_env, mutated_outer, target);
                    loop_vars.pop();
                    res?;
                }
                Stmt::VarDecl { name, .. } => {
                    if outer_env.contains_key(name) || loop_vars.iter().any(|v| v == name) {
                        return Err(err_unsupported(
                            target,
                            &format!("`CountedLoop` body shadows outer/loop variable `{name}`"),
                        ));
                    }
                }
                Stmt::Assign { name, .. } => {
                    if loop_vars.iter().any(|v| v == name) {
                        return Err(err_unsupported(
                            target,
                            "`CountedLoop` body reassigns loop induction variable",
                        ));
                    }
                    if outer_env.contains_key(name) {
                        mutated_outer.insert(name.clone());
                    }
                }
                Stmt::If { then_body, else_body, .. } => {
                    Self::scan_counted_loop_body(then_body, loop_vars, outer_env, mutated_outer, target)?;
                    Self::scan_counted_loop_body(else_body, loop_vars, outer_env, mutated_outer, target)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Recursively scan a statement tree for `Stmt::Break` / `Stmt::Continue`.
    /// Constant-bound `ForRange` unrolling cannot honor a `break`/`continue` (it would
    /// require a runtime loop with a latch), so any such control-flow jump in the body
    /// fails closed.
    fn contains_break_continue(stmts: &[Stmt]) -> bool {
        for s in stmts {
            match s {
                Stmt::Break | Stmt::Continue => return true,
                Stmt::If { then_body, else_body, .. } => {
                    if Self::contains_break_continue(then_body) || Self::contains_break_continue(else_body) {
                        return true;
                    }
                }
                Stmt::While { body, .. } | Stmt::ForRange { body, .. } => {
                    if Self::contains_break_continue(body) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn lower_stmts(&mut self, stmts: &[Stmt], out: &mut Vec<MetalNode>) -> Result<()> {
        for s in stmts {
            match s {
                Stmt::VarDecl { name, ty, init } => {
                    let info = if *ty == Some(PolyType::F32) {
                        if let Some(fv) = Self::const_float_lit(init) {
                            let id = self.fresh("fc32");
                            let mty = MetalType::Scalar(ScalarType::F32);
                            let cls = if self.target.is_gpu() { RegClass::Sgpr } else { RegClass::Xmm };
                            out.push(MetalNode::new(id.clone(), MetalOp::FloatConst { value: fv }).with_ty(mty.clone(), cls));
                            (id, mty, cls)
                        } else {
                            self.lower_expr(init, out)?
                        }
                    } else {
                        self.lower_expr(init, out)?
                    };
                    self.env.insert(name.clone(), info);
                }
                Stmt::Assign { name, value: init } => {
                    let existing_f32 = matches!(
                        self.env.get(name),
                        Some((_, MetalType::Scalar(ScalarType::F32), _))
                    );
                    let info = if existing_f32 {
                        if let Some(fv) = Self::const_float_lit(init) {
                            let id = self.fresh("fc32");
                            let mty = MetalType::Scalar(ScalarType::F32);
                            let cls = if self.target.is_gpu() { RegClass::Sgpr } else { RegClass::Xmm };
                            out.push(MetalNode::new(id.clone(), MetalOp::FloatConst { value: fv }).with_ty(mty.clone(), cls));
                            (id, mty, cls)
                        } else {
                            self.lower_expr(init, out)?
                        }
                    } else {
                        self.lower_expr(init, out)?
                    };
                    self.env.insert(name.clone(), info);
                }
                Stmt::IndexAssign { array, index, value } => {
                    let (b_id, b_ty, _) = match self.env.get(array) {
                        Some(info) => info.clone(),
                        None => {
                            return Err(MetalError::EmitError {
                                target: format!("{:?}", self.target),
                                msg: format!("index-assignment to unknown array `{array}` in polyglot lowering"),
                            });
                        }
                    };
                    let (i_id, _, _) = self.lower_expr(index, out)?;
                    let (v_id, _, _) = self.lower_expr(value, out)?;
                    let elem = match b_ty.strip_secret() {
                        MetalType::Ptr { elem, .. } => *elem,
                        _ => {
                            return Err(MetalError::EmitError {
                                target: format!("{:?}", self.target),
                                msg: format!("index-assignment into non-pointer `{array}` of type {b_ty:?}"),
                            });
                        }
                    };
                    let off_id = self.fresh("off");
                    let def_cls = if self.target.is_gpu() { RegClass::Vgpr } else { RegClass::Gp };
                    out.push(
                        MetalNode::new(off_id.clone(), MetalOp::IndexBytes { idx: i_id, elem })
                            .with_ty(MetalType::Scalar(ScalarType::U64), def_cls),
                    );
                    let mut st = MetalNode::new(
                        self.fresh("st"),
                        MetalOp::Store {
                            base: b_id,
                            byte_off: off_id,
                            val: v_id,
                            space: AddrSpace::Global,
                            order: MemOrder::Relaxed,
                            scope: MemScope::Device,
                            align_bytes: 1,
                            lane_injective: true,
                        },
                    );
                    if self.target == TargetArch::Gfx1151 {
                        let tok = self.fresh("tok_vs");
                        st.out_token = Some((tok.clone(), TokenKind::Vs { seq: self.seq }));
                        self.pending_vs_tokens.push(tok);
                    }
                    out.push(st);
                }
                Stmt::If { cond, then_body, else_body } => {
                    let (c_id, _, c_cls) = self.lower_expr(cond, out)?;
                    let env_before = self.env.clone();

                    // Fast-path: pure scalar branchless SSA `Select` merge (`CMOVcc` / `SEL` / `v_cndmask`).
                    // Speculatively lowers both pure branches and merges mutated outer integer scalars
                    // via `MetalOp::Select`, avoiding phi nodes while preserving V9 speculation safety.
                    if Self::is_pure_select_branch(then_body) && Self::is_pure_select_branch(else_body) {
                        let saved_seq = self.seq;
                        let mut tb = Vec::new();
                        let mut eb = Vec::new();
                        let then_ok = self.lower_stmts(then_body, &mut tb).is_ok();
                        let env_then = self.env.clone();
                        self.env = env_before.clone();
                        let else_ok = if then_ok {
                            self.lower_stmts(else_body, &mut eb).is_ok()
                        } else {
                            false
                        };
                        let env_else = self.env.clone();
                        self.env = env_before.clone();

                        if then_ok
                            && else_ok
                            && Self::nodes_are_speculation_safe(&tb)
                            && Self::nodes_are_speculation_safe(&eb)
                        {
                            let mut mutated_outer: Vec<String> = env_before
                                .keys()
                                .filter(|k| {
                                    env_then.get(*k) != env_before.get(*k)
                                        || env_else.get(*k) != env_before.get(*k)
                                })
                                .cloned()
                                .collect();
                            mutated_outer.sort();

                            let mergeable = !mutated_outer.is_empty()
                                && mutated_outer.iter().all(|k| {
                                    let Some((_, t_ty, t_cls)) = env_then.get(k) else { return false };
                                    let Some((_, e_ty, e_cls)) = env_else.get(k) else { return false };
                                    t_ty == e_ty
                                        && Self::is_select_mergeable_ty(t_ty)
                                        && !matches!(t_cls, RegClass::Flags | RegClass::Pred)
                                        && !matches!(e_cls, RegClass::Flags | RegClass::Pred)
                                });

                            if mergeable {
                                out.extend(tb);
                                out.extend(eb);
                                let mut env_merged = env_before.clone();
                                for name in mutated_outer {
                                    let (t_id, t_ty, t_cls) = env_then[&name].clone();
                                    let (e_id, _, e_cls) = env_else[&name].clone();
                                    let out_cls = if self.target.is_gpu()
                                        && (c_cls == RegClass::Vgpr
                                            || t_cls == RegClass::Vgpr
                                            || e_cls == RegClass::Vgpr)
                                    {
                                        RegClass::Vgpr
                                    } else {
                                        t_cls
                                    };
                                    let sel_id = self.fresh("sel");
                                    out.push(
                                        MetalNode::new(
                                            sel_id.clone(),
                                            MetalOp::Select {
                                                cond: c_id.clone(),
                                                then_val: t_id,
                                                else_val: e_id,
                                            },
                                        )
                                        .with_ty(t_ty.clone(), out_cls),
                                    );
                                    env_merged.insert(name, (sel_id, t_ty, out_cls));
                                }
                                self.env = env_merged;
                                continue;
                            }
                        }
                        // Speculative select path did not apply — restore sequence counter & fall back.
                        self.seq = saved_seq;
                        self.env = env_before.clone();
                    }

                    // Fallback structured `If` / `Mask` path: `lower.rs` emits NO phi
                    // nodes here, so any branch that mutates an outer variable fails closed.
                    let mut tb = Vec::new();
                    let mut eb = Vec::new();
                    let saved_vs = std::mem::take(&mut self.pending_vs_tokens);
                    // Lower the then-branch, then check for mutations against the
                    // snapshot BEFORE restoring, so a mutation is detected.
                    self.lower_stmts(then_body, &mut tb)?;
                    self.check_no_outer_mutations(&env_before, "if then-branch")?;
                    if !self.pending_vs_tokens.is_empty() {
                        let toks = std::mem::take(&mut self.pending_vs_tokens);
                        tb.push(MetalNode::new(self.fresh("await_vs"), MetalOp::Await { tokens: toks }));
                    }
                    // Restore before lowering the else-branch so each branch is lowered
                    // against the pre-`If` environment (SSA phi-free invariant).
                    self.env = env_before.clone();
                    self.lower_stmts(else_body, &mut eb)?;
                    self.check_no_outer_mutations(&env_before, "if else-branch")?;
                    if !self.pending_vs_tokens.is_empty() {
                        let toks = std::mem::take(&mut self.pending_vs_tokens);
                        eb.push(MetalNode::new(self.fresh("await_vs"), MetalOp::Await { tokens: toks }));
                    }
                    self.pending_vs_tokens = saved_vs;
                    if self.target.is_gpu() {
                        out.push(MetalNode::new(
                            self.fresh("mask"),
                            MetalOp::Mask { cond: c_id, body: tb, else_body: eb },
                        ));
                    } else {
                        out.push(MetalNode::new(
                            self.fresh("if"),
                            MetalOp::If { cond: c_id, then_body: tb, else_body: eb },
                        ));
                    }
                }
                Stmt::Return { value } => {
                    let rv = match value {
                        Some(e) => Some(self.lower_expr(e, out)?.0),
                        None => None,
                    };
                    if !self.pending_vs_tokens.is_empty() {
                        let toks = std::mem::take(&mut self.pending_vs_tokens);
                        out.push(MetalNode::new(self.fresh("await_vs"), MetalOp::Await { tokens: toks }));
                    }
                    out.push(MetalNode::new(self.fresh("ret"), MetalOp::Return { value: rv }));
                }
                Stmt::ForRange { var, start, end, step, body } => {
                    let step_val = match step {
                        Some(e) => {
                            let s = Self::const_int(e).ok_or_else(|| {
                                err_unsupported(self.target, "`Stmt::ForRange` with non-constant step")
                            })?;
                            if s == 0 {
                                return Err(err_unsupported(self.target, "`Stmt::ForRange` with zero step"));
                            }
                            s
                        }
                        None => 1i64,
                    };
                    // Fast path: compile-time SSA unrolling for small constant-bound range loops
                    // (trip_count <= MAX_FOR_RANGE_UNROLL = 64).
                    let const_bounds = match (Self::const_int(start), Self::const_int(end)) {
                        (Some(sv), Some(ev)) => {
                            let (s128, e128, st128) = (sv as i128, ev as i128, step_val as i128);
                            let tc = if st128 > 0 {
                                if s128 >= e128 {
                                    Some((sv, st128, 0i128))
                                } else {
                                    Some((sv, st128, ((e128 - s128) + st128 - 1) / st128))
                                }
                            } else if s128 <= e128 {
                                Some((sv, st128, 0i128))
                            } else {
                                Some((sv, st128, ((s128 - e128) + (-st128) - 1) / (-st128)))
                            };
                            tc
                        }
                        _ => None,
                    };
                    if let Some((start_val, st128, trip_count)) = const_bounds {
                        if trip_count == 0 {
                            return Err(err_unsupported(
                                self.target,
                                if st128 > 0 {
                                    "`Stmt::ForRange` with non-positive trip count (start >= end, step > 0)"
                                } else {
                                    "`Stmt::ForRange` with non-positive trip count (start <= end, step < 0)"
                                },
                            ));
                        }
                        if trip_count <= MAX_FOR_RANGE_UNROLL as i128 {
                            if Self::contains_break_continue(body) {
                                return Err(err_unsupported(
                                    self.target,
                                    "`Stmt::ForRange` body containing `break`/`continue` (unrolling cannot honor them)",
                                ));
                            }
                            let prior_outer = self.env.get(var).cloned();
                            let var_ty = MetalType::Scalar(ScalarType::I64);
                            let mut cur = start_val as i128;
                            for _ in 0..trip_count {
                                let val = i64::try_from(cur).map_err(|_| {
                                    err_unsupported(self.target, "`Stmt::ForRange` loop var out of i64 range")
                                })?;
                                let id = self.fresh("forvar");
                                let cls = if self.target.is_gpu() { RegClass::Sgpr } else { RegClass::Gp };
                                out.push(
                                    MetalNode::new(id.clone(), MetalOp::IntConst { value: val })
                                        .with_ty(var_ty.clone(), cls),
                                );
                                self.env.insert(var.clone(), (id, var_ty.clone(), cls));
                                self.lower_stmts(body, out)?;
                                cur += st128;
                            }
                            match prior_outer {
                                Some(info) => self.env.insert(var.clone(), info),
                                None => self.env.remove(var),
                            };
                            continue;
                        }
                    }

                    // Runtime-bound or >MAX_FOR_RANGE_UNROLL counted loop on x86_64:
                    // lower to structured SSA `MetalOp::CountedLoop` with explicit carries.
                    if self.counted_loop_depth >= MAX_NESTED_COUNTED_LOOPS {
                        return Err(err_unsupported(
                            self.target,
                            "nested `CountedLoop` depth exceeds `MAX_NESTED_COUNTED_LOOPS` (x86-64 callee-saved register pool exhausted)",
                        ));
                    }
                    if self.target != TargetArch::X86_64 {
                        return Err(err_unsupported(
                            self.target,
                            "`Stmt::ForRange` with dynamic bounds or trip count > MAX_FOR_RANGE_UNROLL on non-x86_64 target",
                        ));
                    }
                    if i32::try_from(step_val).is_err() {
                        return Err(err_unsupported(
                            self.target,
                            "`CountedLoop` step exceeds i32 immediate range",
                        ));
                    }
                    let (start_id, start_ty, start_cls) = self.lower_expr(start, out)?;
                    let (end_id, end_ty, end_cls) = self.lower_expr(end, out)?;
                    if !matches!(start_ty, MetalType::Scalar(ScalarType::I64 | ScalarType::I32))
                        || !matches!(end_ty, MetalType::Scalar(ScalarType::I64 | ScalarType::I32))
                        || matches!(start_cls, RegClass::Flags | RegClass::Pred)
                        || matches!(end_cls, RegClass::Flags | RegClass::Pred)
                    {
                        return Err(err_unsupported(
                            self.target,
                            "`CountedLoop` requires plain non-Secret Scalar(I64|I32) start/end bounds",
                        ));
                    }
                    let mut mutated_outer = BTreeSet::new();
                    let mut active_loop_vars = vec![var.clone()];
                    Self::scan_counted_loop_body(
                        body,
                        &mut active_loop_vars,
                        &self.env,
                        &mut mutated_outer,
                        self.target,
                    )?;

                    let env_before = self.env.clone();
                    let iv_id = self.fresh("iv");
                    let mut carry_specs: Vec<(String, String, String, MetalType, RegClass)> = Vec::new();
                    for vname in &mutated_outer {
                        let (init_id, ty, cls) = env_before.get(vname).cloned().ok_or_else(|| {
                            err_unsupported(self.target, &format!("missing outer carry `{vname}`"))
                        })?;
                        if !matches!(ty, MetalType::Scalar(ScalarType::I64 | ScalarType::F64 | ScalarType::F32))
                            || matches!(cls, RegClass::Flags | RegClass::Pred)
                        {
                            return Err(err_unsupported(
                                self.target,
                                &format!("`CountedLoop` carry `{vname}` must be plain non-Secret Scalar(I64|F64|F32), got {ty:?}"),
                            ));
                        }
                        let phi_id = self.fresh(&format!("phi_{vname}"));
                        carry_specs.push((vname.clone(), phi_id, init_id, ty, cls));
                    }

                    // Enter loop body scope: bind `var -> iv_id` and each carry `vname -> phi_id`.
                    self.env.insert(var.clone(), (iv_id.clone(), MetalType::Scalar(ScalarType::I64), RegClass::Gp));
                    for (vname, phi_id, _, ty, cls) in &carry_specs {
                        self.env.insert(vname.clone(), (phi_id.clone(), ty.clone(), *cls));
                    }
                    let mut loop_body = Vec::new();
                    self.counted_loop_depth += 1;
                    let body_res = self.lower_stmts(body, &mut loop_body);
                    self.counted_loop_depth -= 1;
                    let env_after_body = std::mem::replace(&mut self.env, env_before);
                    body_res?;
                    if !self.pending_vs_tokens.is_empty() {
                        return Err(err_unsupported(
                            self.target,
                            "`CountedLoop` body left pending async tokens",
                        ));
                    }

                    let mut carries = Vec::with_capacity(carry_specs.len());
                    for (vname, phi_id, init_id, ty, cls) in carry_specs {
                        let (next_id, next_ty, next_cls) = env_after_body.get(&vname).cloned().ok_or_else(|| {
                            err_unsupported(self.target, &format!("`CountedLoop` lost binding for `{vname}`"))
                        })?;
                        if next_ty != ty || matches!(next_cls, RegClass::Flags | RegClass::Pred) {
                            return Err(err_unsupported(
                                self.target,
                                &format!("`CountedLoop` carry `{vname}` changed type from {ty:?} to {next_ty:?}"),
                            ));
                        }
                        self.env.insert(vname, (phi_id.clone(), ty.clone(), cls));
                        carries.push(LoopCarry { phi_id, init_id, next_id, ty });
                    }

                    // Bottom-up pure-node LICM: hoist non-trapping, loop-invariant arithmetic
                    // and `SignExtend` out of `loop_body` into the loop preheader (`out`).
                    Self::hoist_loop_invariants(&iv_id, &carries, &mut loop_body, out);

                    let lid = self.fresh("cloop");
                    out.push(
                        MetalNode::new(
                            lid,
                            MetalOp::CountedLoop {
                                iv_id,
                                start: start_id,
                                end: end_id,
                                step: step_val,
                                carries,
                                body: loop_body,
                            },
                        )
                        .with_ty(MetalType::Scalar(ScalarType::Void), RegClass::Gp),
                    );
                }
                other => {
                    return Err(err_unsupported(self.target, &format!("statement {other:?}")));
                }
            }
        }
        Ok(())
    }

/// Collect every SSA id defined inside `nodes` (including nested `CountedLoop` IVs and carries).
fn collect_defined_ids(nodes: &[MetalNode], out: &mut std::collections::HashSet<String>) {
    for n in nodes {
        out.insert(n.id.clone());
        match &n.op {
            MetalOp::If { then_body, else_body, .. } => {
                Self::collect_defined_ids(then_body, out);
                Self::collect_defined_ids(else_body, out);
            }
            MetalOp::Mask { body, else_body, .. } => {
                Self::collect_defined_ids(body, out);
                Self::collect_defined_ids(else_body, out);
            }
            MetalOp::Loop { body, .. } | MetalOp::WhileMask { body, .. } => {
                Self::collect_defined_ids(body, out);
            }
            MetalOp::CountedLoop { iv_id, carries, body, .. } => {
                out.insert(iv_id.clone());
                for c in carries {
                    out.insert(c.phi_id.clone());
                }
                Self::collect_defined_ids(body, out);
            }
            _ => {}
        }
    }
}

/// Hoist pure, non-trapping, loop-invariant nodes out of `loop_body` into `preheader`.
///
/// Safety invariants:
/// - NEVER hoists `IndexBytes` (0 instructions; `emit.rs` `mark_op_uses` scans same-block prefix).
/// - NEVER hoists `IntConst` / `FloatConst` (avoids pinning constant regs across nested loops).
/// - NEVER hoists memory, branch, flag, async/token, or unproven integer `Div`/`Rem` ops
///   (preheader executes unconditionally even on 0-trip loops).
/// - Caps hoisted GP/XMM counts per loop level to prevent register-pool exhaustion.
fn hoist_loop_invariants(
    iv_id: &str,
    carries: &[LoopCarry],
    loop_body: &mut Vec<MetalNode>,
    preheader: &mut Vec<MetalNode>,
) {
    const MAX_GP_HOISTS: usize = 3;
    const MAX_SEXT_HOISTS: usize = 4;
    const MAX_XMM_HOISTS: usize = 4;

    let mut loop_defined: std::collections::HashSet<String> = std::collections::HashSet::new();
    loop_defined.insert(iv_id.to_string());
    for c in carries {
        loop_defined.insert(c.phi_id.clone());
    }

    let mut gp_hoists = 0usize;
    let mut sext_hoists = 0usize;
    let mut xmm_hoists = 0usize;

    let orig = std::mem::take(loop_body);
    let mut kept = Vec::with_capacity(orig.len());

    for node in orig {
        let mut can_hoist = node.out_token.is_none() && !loop_defined.contains(&node.id);
        let mut is_sext = false;
        let is_xmm = matches!(
            node.class,
            Some(RegClass::Xmm)
        ) || matches!(
            node.ty.as_ref().map(|t| t.strip_secret()),
            Some(MetalType::Scalar(ScalarType::F64 | ScalarType::F32))
        );

        if can_hoist {
            let is_fp_div = matches!(
                node.ty.as_ref().map(|t| t.strip_secret()),
                Some(MetalType::Scalar(ScalarType::F64 | ScalarType::F32))
            );
            can_hoist = match &node.op {
                MetalOp::Add { lhs, rhs }
                | MetalOp::Sub { lhs, rhs }
                | MetalOp::Mul { lhs, rhs }
                | MetalOp::BitAnd { lhs, rhs }
                | MetalOp::BitOr { lhs, rhs }
                | MetalOp::BitXor { lhs, rhs } => {
                    !loop_defined.contains(lhs) && !loop_defined.contains(rhs)
                }
                MetalOp::Div { lhs, rhs, proven_safe } => {
                    (*proven_safe || is_fp_div)
                        && !loop_defined.contains(lhs)
                        && !loop_defined.contains(rhs)
                }
                MetalOp::Rem { lhs, rhs, proven_safe } => {
                    *proven_safe
                        && !loop_defined.contains(lhs)
                        && !loop_defined.contains(rhs)
                }
                MetalOp::Fma { a, b, c } => {
                    !loop_defined.contains(a)
                        && !loop_defined.contains(b)
                        && !loop_defined.contains(c)
                }
                MetalOp::SignExtend { val } => {
                    is_sext = true;
                    !loop_defined.contains(val)
                }
                MetalOp::Sar { val, .. }
                | MetalOp::Shl { val, .. }
                | MetalOp::Shr { val, .. }
                | MetalOp::LeaAffine { base: val, .. }
                | MetalOp::IntToFloat { val }
                | MetalOp::FloatToInt { val }
                | MetalOp::FloatToFloat { val }
                | MetalOp::Sqrt { val }
                | MetalOp::Round { val, .. }
                | MetalOp::Abs { val } => !loop_defined.contains(val),
                // Never hoist IntConst, FloatConst, IndexBytes, VMov, Declassify, Load, Store,
                // Cmp, Select, branches, loops, calls, async/sync ops, etc.
                _ => false,
            };
        }

        if can_hoist {
            let within_budget = if is_sext {
                sext_hoists < MAX_SEXT_HOISTS
            } else if is_xmm {
                xmm_hoists < MAX_XMM_HOISTS
            } else {
                gp_hoists < MAX_GP_HOISTS
            };
            if within_budget {
                if is_sext {
                    sext_hoists += 1;
                } else if is_xmm {
                    xmm_hoists += 1;
                } else {
                    gp_hoists += 1;
                }
                preheader.push(node);
                continue;
            }
        }

        loop_defined.insert(node.id.clone());
        match &node.op {
            MetalOp::If { then_body, else_body, .. } => {
                Self::collect_defined_ids(then_body, &mut loop_defined);
                Self::collect_defined_ids(else_body, &mut loop_defined);
            }
            MetalOp::Mask { body, else_body, .. } => {
                Self::collect_defined_ids(body, &mut loop_defined);
                Self::collect_defined_ids(else_body, &mut loop_defined);
            }
            MetalOp::Loop { body, .. } | MetalOp::WhileMask { body, .. } => {
                Self::collect_defined_ids(body, &mut loop_defined);
            }
            MetalOp::CountedLoop { iv_id: inner_iv, carries: inner_carries, body: inner_body, .. } => {
                loop_defined.insert(inner_iv.clone());
                for c in inner_carries {
                    loop_defined.insert(c.phi_id.clone());
                }
                Self::collect_defined_ids(inner_body, &mut loop_defined);
            }
            _ => {}
        }
        kept.push(node);
    }

    *loop_body = kept;
}

/// Fail closed if any variable binding changed while inside an `If` body. The
    /// lowering emits no phi nodes for variables mutated across `If` branches, so any
    /// such mutation would silently miscompile. Only `Return` and `If` are allowed
    /// inside branches, so this check is cheap and airtight.
    fn check_no_outer_mutations(&self, env_before: &HashMap<String, (String, MetalType, RegClass)>, ctx: &str) -> Result<()> {
        if self.env == *env_before {
            return Ok(());
        }
        let changed: Vec<&str> = self
            .env
            .iter()
            .filter(|(k, v)| env_before.get(k.as_str()).map(|old| *old != **v).unwrap_or(true))
            .map(|(k, _)| k.as_str())
            .collect();
        Err(MetalError::EmitError {
            target: format!("{:?}", self.target),
            msg: format!(
                "variable(s) {changed:?} mutated or introduced inside `{ctx}` without SSA phi support in polyglot lowering"
            ),
        })
    }
}

fn lower_fn(f: &PolyFunction, target: TargetArch) -> Result<MetalKernel> {
    let mut ctx = LowerCtx {
        target,
        seq: 0,
        env: HashMap::new(),
        pending_vs_tokens: Vec::new(),
        counted_loop_depth: 0,
        fast_math: f.fast_math,
    };
    let mut params = Vec::new();
    let mut ka_off = 0u32;
    for p in &f.params {
        let mty = map_poly_type(p.ty)?;
        let cls = if target.is_gpu() {
            RegClass::Sgpr
        } else if mty.is_float() {
            RegClass::Xmm
        } else {
            RegClass::Gp
        };
        let pin = if target == TargetArch::Gfx1151 {
            let sz = mty.byte_size().max(4);
            // Guard against arithmetic overflow when ka_off is near usize::MAX
            // align_up(ka_off, 8) must not wrap: use checked_add(7) and saturate
            if sz >= 8 && ka_off % 8 != 0 {
                let aligned = match ka_off.checked_add(7) {
                    Some(v) => v & !7, // normal: no overflow
                    None => u32::MAX & !7, // overflow: saturate to largest aligned
                };
                // Detect wrap-around: if aligned < ka_off, then overflow occurred
                if aligned < ka_off {
                    // Wrap-around detected: aligned value is smaller than original
                    return Err(err_unsupported(target, "Gfx1151 kernarg offset overflow during 8-byte alignment"));
                }
                ka_off = aligned;
            }
            let off = ka_off;
            ka_off += sz;
            Some(PinSpec::Kernarg(off))
        } else {
            None
        };
        ctx.env.insert(p.name.clone(), (p.name.clone(), mty.clone(), cls));
        params.push(MetalParam {
            name: p.name.clone(),
            ty: mty,
            class: cls,
            pin,
        });
    }
    let mut body = Vec::new();
    ctx.lower_stmts(&f.body, &mut body)?;
    if !ctx.pending_vs_tokens.is_empty() {
        let toks = std::mem::take(&mut ctx.pending_vs_tokens);
        body.push(MetalNode::new(ctx.fresh("await_vs"), MetalOp::Await { tokens: toks }));
    }
    let ret_ty = map_poly_type(f.ret_type)?;
    let abi = match target {
        TargetArch::X86_64 => MetalAbi::SysV64,
        TargetArch::Gfx1151 => MetalAbi::AmdhsaWave32,
        TargetArch::Sm120 | TargetArch::Sm100a => MetalAbi::PtxKernel,
    };
    Ok(MetalKernel {
        name: f.name.clone(),
        is_kernel: target.is_gpu() || f.gpu_kernel,
        target,
        abi,
        wave_size: if target.is_gpu() { 32 } else { 1 },
        features: Vec::new(),
        refines: Some(f.name.clone()),
        fast_math: f.fast_math,
        domain: None,
        constant_time: false,
        machine: None,
        no_frame: false,
        vgpr_limit: None,
        sgpr_limit: None,
        lds_bytes: 0,
        tmem_bytes: 0,
        params,
        ret_type: ret_ty,
        body,
    })
}

/// Lower `PolyModule` into canonical `axon.metal.ir/1` and run `V1–V15` verification.
///
/// Returns `Err(MetalError::EmitError)` for any construct that cannot be lowered
/// soundly (see module docs) so callers can fall back to
/// `axon_polyglot::compile_module_to_x86_64` instead of silently miscompiling.
pub fn lower_poly_to_metal(
    poly: &PolyModule,
    target: TargetArch,
    machine: Option<&MachineFile>,
) -> Result<(MetalModule, VerifyReport)> {
    let mut mm = MetalModule::new(&poly.name);
    for f in &poly.functions {
        mm.kernels.push(lower_fn(f, target)?);
    }
    let rep = verify_module_strict(&mm, machine, false)?;
    Ok((mm, rep))
}

/// Wave C3 (Option C): Direct `.ax` `@[gpu]` data-parallel loop lowering to V1–V15 strict-verified
/// GPU `MetalModule`s targeting AMD RDNA 3.5 (`gfx1151`) or NVIDIA Blackwell (`sm_120`).
///
/// Lowers slice-based `for i in 0..end { out[i] = <fma3 | daxpy | add | mul> }` functions from
/// `axon-polyglot::frontend_axon` into async-token-tracked `MetalKernel`s with disjoint buffer
/// proofs so a SINGLE `.ax` file compiles cleanly to AVX-512F `x86_64`, `gfx1151` KFD, and `sm_120` PTX.
pub fn lower_axon_gpu_to_metal(
    poly: &PolyModule,
    target: TargetArch,
    machine: Option<&MachineFile>,
) -> Result<(MetalModule, VerifyReport)> {
    if !matches!(target, TargetArch::Gfx1151 | TargetArch::Sm120 | TargetArch::Sm100a) {
        return Err(err_unsupported(
            target,
            "lower_axon_gpu_to_metal requires GPU target gfx1151, sm_120, or sm_100a",
        ));
    }
    let abi = match target {
        TargetArch::Gfx1151 => MetalAbi::AmdhsaWave32,
        _ => MetalAbi::PtxKernel,
    };
    let (idx_cls, flt_cls, ptr_cls) = match target {
        TargetArch::Gfx1151 => (RegClass::Sgpr, RegClass::Vgpr, RegClass::Sgpr),
        _ => (RegClass::Gp, RegClass::Xmm, RegClass::Gp),
    };
    let tagged: Vec<&PolyFunction> = poly.functions.iter().filter(|f| f.gpu_kernel).collect();
    let funcs: Vec<&PolyFunction> = if !tagged.is_empty() {
        tagged
    } else {
        poly.functions
            .iter()
            .filter(|f| f.params.iter().any(|p| matches!(p.ty, PolyType::PtrF64 | PolyType::PtrF32)))
            .collect()
    };
    if funcs.is_empty() {
        return Err(err_unsupported(
            target,
            "no @[gpu] or slice-compute functions found in .ax module",
        ));
    }

    let mut mm = MetalModule::new(&poly.name);
    for f in funcs {
        let loop_stmt = f.body.iter().find_map(|s| match s {
            Stmt::ForRange { var, start, end, body, .. } => Some((var, start, end, body)),
            _ => None,
        });
        let Some((var, start, end, loop_body)) = loop_stmt else {
            return Err(err_unsupported(
                target,
                &format!("`{}`: GPU lowering requires a data-parallel `for i in 0..n` loop", f.name),
            ));
        };
        if !matches!(start, Expr::IntLit { value: 0 }) || loop_body.len() != 1 {
            return Err(err_unsupported(
                target,
                &format!("`{}`: GPU lowering requires 0-based single-assignment loop body", f.name),
            ));
        }
        let Stmt::IndexAssign { array: out_arr, index, value } = &loop_body[0] else {
            return Err(err_unsupported(
                target,
                &format!("`{}`: GPU loop body must be an element store `out[i] = expr`", f.name),
            ));
        };
        if !matches!(index, Expr::Var { name } if name == var) {
            return Err(err_unsupported(
                target,
                &format!("`{}`: GPU store index must match loop variable", f.name),
            ));
        }
        let param_ty = |pname: &str| -> Option<PolyType> {
            f.params.iter().find(|p| p.name == pname).map(|p| p.ty)
        };
        let (elem_sc, elem_bytes) = match param_ty(out_arr) {
            Some(PolyType::PtrF64) => (ScalarType::F64, 8u32),
            Some(PolyType::PtrF32) => (ScalarType::F32, 4u32),
            _ => {
                return Err(err_unsupported(
                    target,
                    &format!("`{}`: GPU output slice must be &[f64] or &[f32]", f.name),
                ));
            }
        };
        let match_idx = |e: &Expr| -> Option<String> {
            let Expr::Index { base, index } = e else {
                return None;
            };
            let Expr::Var { name: arr } = base.as_ref() else {
                return None;
            };
            if matches!(index.as_ref(), Expr::Var { name: iv } if iv == var) {
                Some(arr.clone())
            } else {
                None
            }
        };

        enum GpuElemOp {
            Fma3 { a: String, b: String, c: String },
            Daxpy { alpha: String, a: String, b: String },
            Add { a: String, b: String },
            Mul { a: String, b: String },
        }
        let elem_op = match value {
            Expr::BinOp { op: BinOp::Add, lhs, rhs } => {
                let match_fma = |mul_e: &Expr, add_e: &Expr| -> Option<GpuElemOp> {
                    let c = match_idx(add_e)?;
                    let Expr::BinOp { op: BinOp::Mul, lhs: ml, rhs: mr } = mul_e else {
                        return None;
                    };
                    if let (Some(a), Some(b)) = (match_idx(ml), match_idx(mr)) {
                        return Some(GpuElemOp::Fma3 { a, b, c });
                    }
                    if let (Expr::Var { name: al }, Some(a)) = (ml.as_ref(), match_idx(mr)) {
                        return Some(GpuElemOp::Daxpy { alpha: al.clone(), a, b: c });
                    }
                    if let (Some(a), Expr::Var { name: al }) = (match_idx(ml), mr.as_ref()) {
                        return Some(GpuElemOp::Daxpy { alpha: al.clone(), a, b: c });
                    }
                    None
                };
                if let Some(op) = match_fma(lhs, rhs).or_else(|| match_fma(rhs, lhs)) {
                    op
                } else if let (Some(a), Some(b)) = (match_idx(lhs), match_idx(rhs)) {
                    GpuElemOp::Add { a, b }
                } else {
                    return Err(err_unsupported(target, &format!("`{}`: unsupported GPU add pattern", f.name)));
                }
            }
            Expr::BinOp { op: BinOp::Mul, lhs, rhs } => {
                if let (Some(a), Some(b)) = (match_idx(lhs), match_idx(rhs)) {
                    GpuElemOp::Mul { a, b }
                } else {
                    return Err(err_unsupported(target, &format!("`{}`: unsupported GPU mul pattern", f.name)));
                }
            }
            _ => return Err(err_unsupported(target, &format!("`{}`: unsupported GPU element expression", f.name))),
        };

        let mut metal_params = Vec::new();
        let mut ka_off = 0u32;
        for p in &f.params {
            let (mty, cls) = match p.ty {
                PolyType::PtrF64 => (
                    MetalType::Ptr {
                        space: AddrSpace::Global,
                        elem: ScalarType::F64,
                        layout: None,
                        residency: None,
                        noalias: true,
                    },
                    ptr_cls,
                ),
                PolyType::PtrF32 => (
                    MetalType::Ptr {
                        space: AddrSpace::Global,
                        elem: ScalarType::F32,
                        layout: None,
                        residency: None,
                        noalias: true,
                    },
                    ptr_cls,
                ),
                PolyType::F64 => (MetalType::Scalar(ScalarType::F64), flt_cls),
                PolyType::F32 => (MetalType::Scalar(ScalarType::F32), flt_cls),
                _ => (MetalType::Scalar(ScalarType::I64), idx_cls),
            };
            let pin = if target == TargetArch::Gfx1151 {
                let sz = mty.byte_size().max(4);
                // Guard against arithmetic overflow when ka_off is near usize::MAX
                // align_up(ka_off, 8) must not wrap: use checked_add(7) and saturate
                if sz >= 8 && ka_off % 8 != 0 {
                    let aligned = match ka_off.checked_add(7) {
                        Some(v) => v & !7, // normal: no overflow
                        None => u32::MAX & !7, // overflow: saturate to largest aligned
                    };
                    // Detect wrap-around: if aligned < ka_off, then overflow occurred
                    if aligned < ka_off {
                        // Wrap-around detected: aligned value is smaller than original
                        return Err(err_unsupported(target, "Gfx1151 kernarg offset overflow during 8-byte alignment"));
                    }
                    ka_off = aligned;
                }
                let off = ka_off;
                ka_off += sz;
                Some(PinSpec::Kernarg(off))
            } else {
                None
            };
            metal_params.push(MetalParam {
                name: p.name.clone(),
                ty: mty,
                class: cls,
                pin,
            });
        }

        let i64_ty = MetalType::Scalar(ScalarType::I64);
        let elem_ty = MetalType::Scalar(elem_sc);
        let mut pre_nodes = Vec::new();
        pre_nodes.push(MetalNode::new("zero_i", MetalOp::IntConst { value: 0 }).with_ty(i64_ty.clone(), idx_cls));
        let end_id = match end {
            Expr::Var { name } => name.clone(),
            Expr::IntLit { value: k } => {
                pre_nodes.push(MetalNode::new("end_k", MetalOp::IntConst { value: *k }).with_ty(i64_ty.clone(), idx_cls));
                "end_k".into()
            }
            _ => return Err(err_unsupported(target, &format!("`{}`: GPU loop upper bound must be variable or int literal", f.name))),
        };

        let mut seq = 0u32;
        let mut make_load = |base: &str, lbody: &mut Vec<MetalNode>| -> String {
            seq += 1;
            let val_id = format!("ld_{base}_{seq}");
            let tok_id = format!("tok_ld_{seq}");
            let tk = match target {
                TargetArch::Gfx1151 => TokenKind::Vm { seq },
                _ => TokenKind::SbWr { bar: (seq % 6) as u8 },
            };
            let mut n = MetalNode::new(
                val_id.clone(),
                MetalOp::Load {
                    base: base.into(),
                    byte_off: "byte_off".into(),
                    space: AddrSpace::Global,
                    async_op: true,
                    order: MemOrder::Relaxed,
                    scope: MemScope::Device,
                    align_bytes: elem_bytes,
                    claim_conflict_free: false,
                },
            )
            .with_ty(elem_ty.clone(), flt_cls);
            n.out_token = Some((tok_id.clone(), tk));
            lbody.push(n);
            lbody.push(MetalNode::new(
                format!("aw_ld_{seq}"),
                MetalOp::Await { tokens: vec![tok_id] },
            ));
            val_id
        };

        let off_cls = match target {
            TargetArch::Gfx1151 => RegClass::Vgpr,
            _ => RegClass::Gp,
        };
        let mut lbody = Vec::new();
        lbody.push(
            MetalNode::new(
                "byte_off",
                MetalOp::IndexBytes {
                    idx: var.clone(),
                    elem: elem_sc,
                },
            )
            .with_ty(i64_ty.clone(), off_cls),
        );
        let res_id = match elem_op {
            GpuElemOp::Fma3 { a, b, c } => {
                let va = make_load(&a, &mut lbody);
                let vb = make_load(&b, &mut lbody);
                let vc = make_load(&c, &mut lbody);
                lbody.push(
                    MetalNode::new("fma_res", MetalOp::Fma { a: va, b: vb, c: vc })
                        .with_ty(elem_ty.clone(), flt_cls),
                );
                "fma_res".to_string()
            }
            GpuElemOp::Daxpy { alpha, a, b } => {
                let va = make_load(&a, &mut lbody);
                let vb = make_load(&b, &mut lbody);
                lbody.push(
                    MetalNode::new("fma_res", MetalOp::Fma { a: alpha, b: va, c: vb })
                        .with_ty(elem_ty.clone(), flt_cls),
                );
                "fma_res".to_string()
            }
            GpuElemOp::Add { a, b } => {
                let va = make_load(&a, &mut lbody);
                let vb = make_load(&b, &mut lbody);
                lbody.push(
                    MetalNode::new("add_res", MetalOp::Add { lhs: va, rhs: vb })
                        .with_ty(elem_ty.clone(), flt_cls),
                );
                "add_res".to_string()
            }
            GpuElemOp::Mul { a, b } => {
                let va = make_load(&a, &mut lbody);
                let vb = make_load(&b, &mut lbody);
                lbody.push(
                    MetalNode::new("mul_res", MetalOp::Mul { lhs: va, rhs: vb })
                        .with_ty(elem_ty.clone(), flt_cls),
                );
                "mul_res".to_string()
            }
        };
        let mut st_node = MetalNode::new(
            "st_out",
            MetalOp::Store {
                base: out_arr.clone(),
                byte_off: "byte_off".into(),
                val: res_id,
                space: AddrSpace::Global,
                order: MemOrder::Relaxed,
                scope: MemScope::Device,
                align_bytes: elem_bytes,
                lane_injective: true,
            },
        );
        if target == TargetArch::Gfx1151 {
            let st_tok = "tok_st_out".to_string();
            st_node.out_token = Some((st_tok.clone(), TokenKind::Vs { seq: 1 }));
            lbody.push(st_node);
            lbody.push(MetalNode::new(
                "aw_st_out",
                MetalOp::Await { tokens: vec![st_tok] },
            ));
        } else {
            lbody.push(st_node);
        }

        pre_nodes.push(MetalNode::new(
            "gpu_loop",
            MetalOp::CountedLoop {
                iv_id: var.clone(),
                start: "zero_i".into(),
                end: end_id,
                step: 1,
                carries: Vec::new(),
                body: lbody,
            },
        ));
        pre_nodes.push(MetalNode::new("ret", MetalOp::Return { value: None }));

        mm.kernels.push(MetalKernel {
            name: f.name.clone(),
            is_kernel: true,
            target,
            abi,
            wave_size: 32,
            features: Vec::new(),
            refines: Some(f.name.clone()),
            fast_math: f.fast_math,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: false,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: metal_params,
            ret_type: MetalType::Scalar(ScalarType::Void),
            body: pre_nodes,
        });
    }

    let rep = verify_module_strict(&mm, machine, true)?;
    Ok((mm, rep))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn while_module() -> PolyModule {
        let py = "\
def affine_loop(n: int) -> int:
    acc: int = 0
    i: int = 0
    while i < n:
        acc = acc + i
        i = i + 1
    return acc
";
        axon_polyglot::parse_python("affine_loop", py).expect("parse python")
    }

    #[test]
    fn test_lower_while_loop_fails_closed_and_polyglot_fallback_is_exact() {
        let poly = while_module();

        // The old lowering silently dropped `Stmt::While` and emitted `return 0;`.
        // It MUST now fail closed on every target.
        for target in [TargetArch::X86_64, TargetArch::Gfx1151, TargetArch::Sm120] {
            let res = lower_poly_to_metal(&poly, target, None);
            assert!(res.is_err(), "while-loop lowering must fail closed on {target:?}");
            let err_msg = format!("{}", res.unwrap_err());
            assert!(
                err_msg.contains("unsupported") && err_msg.to_lowercase().contains("while"),
                "error must name the unsupported construct, got: {err_msg}"
            );
        }

        // The documented fallback path (`axon-metal build-obj` Err arm) must produce
        // the exact right result. The loop body adds `i` BEFORE incrementing, so
        // affine_loop(n) == 0+1+...+(n-1). Verify end-to-end through the zero-LLVM
        // polyglot x86_64 backend: compile a `main` that calls affine_loop(<n>),
        // emit a static ELF, execute it, and check the printed i64.
        for (n, expected) in [(10i64, 45i64), (0i64, 0i64), (5i64, 10i64)] {
            assert_eq!(fallback_affine_loop_result(n), expected, "affine_loop({n}) via fallback backend");
        }
    }

    /// Compile `affine_loop(n)` plus a 0-arg `main` returning `affine_loop(<n>)` through
    /// the polyglot x86_64 backend, emit a static ELF, run it, and return the printed i64.
    fn fallback_affine_loop_result(n: i64) -> i64 {
        let src = format!(
            "def affine_loop(n: int) -> int:\n    acc: int = 0\n    i: int = 0\n    while i < n:\n        acc = acc + i\n        i = i + 1\n    return acc\n\ndef main() -> int:\n    return affine_loop({n})\n"
        );
        let poly = axon_polyglot::parse_python("affine_loop", &src).expect("parse python");
        // Sanity: the metal lowering must reject this module (the bug under test).
        assert!(
            lower_poly_to_metal(&poly, TargetArch::X86_64, None).is_err(),
            "metal lowering must fail closed on while loops"
        );
        let art = axon_polyglot::compile_module_to_x86_64(&poly).expect("polyglot x86_64 compile");
        let out_path = std::env::temp_dir().join(format!("axon_metal_lower_test_affine_{n}.elf"));
        let receipt =
            axon_polyglot::write_static_elf64(&art, "main", &out_path, true).expect("static elf64");
        let output = std::process::Command::new(&out_path)
            .output()
            .expect("exec static elf64");
        assert!(
            output.status.success(),
            "static elf64 exited with {:?}",
            output.status.code()
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let printed: i64 = stdout
            .trim()
            .parse()
            .unwrap_or_else(|e| panic!("expected decimal i64 on stdout, got {stdout:?}: {e}"));
        let _ = std::fs::remove_file(&out_path);
        assert_eq!(receipt.entry_symbol, "main");
        printed
    }

    #[test]
    fn test_lower_unsupported_expr_and_type_fail_closed() {
        // Unsupported Stmt::Expr statement
        let py = "\
def call_only(x: int) -> int:
    print(x)
    return x
";
        let poly = axon_polyglot::parse_python("call_only", py).expect("parse python");
        assert!(lower_poly_to_metal(&poly, TargetArch::X86_64, None).is_err());

        // Unsupported Expr::Call (not gpu_global_id_x)
        let py = "\
def call_expr(x: int) -> int:
    return other_fn(x)
";
        let poly = axon_polyglot::parse_python("call_expr", py).expect("parse python");
        assert!(lower_poly_to_metal(&poly, TargetArch::X86_64, None).is_err());

        // Unsupported PolyType (Slice)
        let poly_func = PolyFunction {
            name: "slice_fn".into(),
            source_lang: axon_polyglot::SourceLang::Python,
            params: vec![axon_polyglot::Param::new("s", PolyType::SliceF64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::Var { name: "s".into() }),
            }],
        };
        let mod_ = PolyModule {
            name: "slice_mod".into(),
            functions: vec![poly_func],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        assert!(lower_poly_to_metal(&mod_, TargetArch::X86_64, None).is_err());
    }

    #[test]
    fn test_lower_if_branch_mutation_fails_closed() {
        // Pure scalar single-sided `if x < 0: r = 0 - x` now lowers via branchless `MetalOp::Select`!
        let py_pure = "\
def maybe_neg(x: int) -> int:
    r: int = x
    if x < 0:
        r = 0 - x
    return r
";
        let poly_pure = axon_polyglot::parse_python("maybe_neg", py_pure).expect("parse python");
        let (mm_pure, _) = lower_poly_to_metal(&poly_pure, TargetArch::X86_64, None)
            .expect("pure scalar if-mutation lowers via branchless Select");
        assert!(
            mm_pure.kernels[0].body.iter().any(|n| matches!(n.op, MetalOp::Select { .. })),
            "maybe_neg must emit MetalOp::Select"
        );
        assert!(crate::verify::verify_module(&mm_pure, None, false).passed);
        assert!(crate::emit::emit_metal_x86_64(&mm_pure, None).is_ok());

        // Nested pure if-mutation (no `else`) inside a pure then-branch now lowers via
        // the recursive pure-branch scan: the inner `if x < -10` becomes its own
        // speculation-safe nested `Select`, and the whole nest merges branchlessly.
        let py_nested = "\
def nested_mut(x: int) -> int:
    r: int = x
    if x < 0:
        if x < -10:
            r = 0 - x
    return r
";
        let poly_nested = axon_polyglot::parse_python("nested_mut", py_nested).expect("parse python");
        let (mm_nested, rep_nested) = lower_poly_to_metal(&poly_nested, TargetArch::X86_64, None)
            .expect("pure nested if-branch mutation must lower branchlessly");
        assert!(
            mm_nested.kernels[0].body.iter().all(|n| !matches!(
                n.op,
                MetalOp::If { .. } | MetalOp::Mask { .. }
            )),
            "nested pure if-mutation must merge branchlessly (no MetalOp::If/Mask)"
        );
        assert!(rep_nested.passed, "nested pure mutation must verify: {:?}", rep_nested.diagnostics);
        let em_nested = crate::emit::emit_metal_x86_64(&mm_nested, None).expect("nested pure mutation must emit x86_64");
        assert!(!em_nested.binary_sha256.is_empty());
    }

    #[test]
    fn test_lower_logical_and_or_lowers_via_select_and_bitand_bitor() {
        // `a > 0 && b > 0` must lower to Select-canonicalized 0/1 operands combined with
        // `BitAnd` (never a fail-closed reject), verify, and emit x86_64.
        let py_and = "\
def and_case(a: int, b: int) -> int:
    r: int = 0
    if a > 0 and b > 0:
        r = a + b
    return r
";
        let poly_and = axon_polyglot::parse_python("and_case", py_and).expect("parse python");
        let (mm_and, _) = lower_poly_to_metal(&poly_and, TargetArch::X86_64, None)
            .expect("a > 0 && b > 0 must lower");
        let body = &mm_and.kernels[0].body;
        assert!(
            body.iter()
                .any(|n| matches!(n.op, MetalOp::BitAnd { .. })),
            "&& must emit MetalOp::BitAnd over canonical 0/1 operands"
        );
        assert!(
            body.iter()
                .any(|n| matches!(n.op, MetalOp::Select { .. })),
            "&& must canonicalize operands via MetalOp::Select"
        );
        assert!(crate::verify::verify_module(&mm_and, None, false).passed);
        assert!(crate::emit::emit_metal_x86_64(&mm_and, None).is_ok());
        // The 0/1-canonicalizing `Select` nodes must carry scalar value register
        // classes (`Gp` on x86_64) -- never a propagated `Flags`/`Pred` condition class.
        let sel_nodes: Vec<&MetalNode> = body
            .iter()
            .filter(|n| matches!(n.op, MetalOp::Select { .. }))
            .collect();
        assert!(sel_nodes.len() >= 2, "expected >=2 Select 0/1 canonicalization nodes");
        for n in sel_nodes {
            assert!(
                matches!(n.class, Some(RegClass::Gp)),
                "Select 0/1 node on x86_64 must carry RegClass::Gp, got {:?}",
                n.class
            );
        }

        // `a == 0 || b == 0` must lower via `BitOr`.
        let py_or = "\
def or_case(a: int, b: int) -> int:
    r: int = 0
    if a == 0 or b == 0:
        r = 1
    return r
";
        let poly_or = axon_polyglot::parse_python("or_case", py_or).expect("parse python");
        let (mm_or, _) = lower_poly_to_metal(&poly_or, TargetArch::X86_64, None)
            .expect("a == 0 || b == 0 must lower");
        let body = &mm_or.kernels[0].body;
        assert!(
            body.iter()
                .any(|n| matches!(n.op, MetalOp::BitOr { .. })),
            "|| must emit MetalOp::BitOr over canonical 0/1 operands"
        );
        assert!(crate::verify::verify_module(&mm_or, None, false).passed);
        assert!(crate::emit::emit_metal_x86_64(&mm_or, None).is_ok());
    }

    #[test]
    fn test_lower_logical_and_or_gpu_select_regclass_is_value_class() {
        // On GPU targets, `a > 0 && b > 0` must still lower via `BitAnd` over
        // `Select`-canonicalized 0/1 operands. Each canonicalization `Select` must:
        //   * carry the uniform `Vgpr` *value* class -- never a propagated
        //     `Flags`/`Pred` condition class and never `Sgpr` (V3 forbids an SGPR op
        //     reading a VGPR-class comparison result, which would demote);
        //   * be marked `wave_uniform_effect`, since 0/1 canonicalization only reads
        //     uniform constants plus the already-validated operand (the V6
        //     divergent-mask escape hatch).
        let py_and = "\
def and_case(a: int, b: int) -> int:
    r: int = 0
    if a > 0 and b > 0:
        r = a + b
    return r
";
        let poly_and = axon_polyglot::parse_python("and_case", py_and).expect("parse python");
        for target in [TargetArch::Gfx1151, TargetArch::Sm120] {
            let (mm, rep) = lower_poly_to_metal(&poly_and, target, None)
                .expect("a > 0 && b > 0 must lower on GPU targets");
            assert!(rep.passed, "GPU lowering of && must pass V1-V15 on {target:?}: {:?}", rep.diagnostics);
            let body = &mm.kernels[0].body;
            assert!(
                body.iter().any(|n| matches!(n.op, MetalOp::BitAnd { .. })),
                "&& must emit MetalOp::BitAnd over canonical 0/1 operands on {target:?}"
            );
            let sel_nodes: Vec<&MetalNode> = body
                .iter()
                .filter(|n| matches!(n.op, MetalOp::Select { .. }))
                .collect();
            assert!(!sel_nodes.is_empty(), "expected Select 0/1 canonicalization nodes on {target:?}");
            for n in sel_nodes {
                assert_eq!(
                    n.class,
                    Some(RegClass::Vgpr),
                    "Select node on GPU must carry RegClass::Vgpr (never Pred/Sgpr), got {:?} on {target:?}",
                    n.class
                );
                if n.id.starts_with("b01") {
                    assert!(
                        n.wave_uniform_effect,
                        "Select 0/1 node on GPU must be marked wave_uniform_effect on {target:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_lower_logical_and_or_rhs_fails_closed() {
        // Memory load in the RHS of `&&` MUST NOT be speculated across the operator:
        // short-circuit semantics would skip the load when the LHS is false, so eager
        // evaluation is unsound. Must fail closed on every target.
        let py_mem = "\
def and_mem_load(a: int, arr: list[int]) -> int:
    ok: int = 1
    r: int = 0
    if ok != 0 and arr[0] > 0:
        r = 1
    return r
";
        let poly_mem = axon_polyglot::parse_python("and_mem_load", py_mem).expect("parse python");
        for target in [TargetArch::X86_64, TargetArch::Gfx1151, TargetArch::Sm120] {
            let res = lower_poly_to_metal(&poly_mem, target, None);
            assert!(
                res.is_err(),
                "memory load in RHS of && must fail closed on {target:?}"
            );
        }

        // Division in the RHS of `&&` (not a *proven*-safe constant divisor) MUST fail
        // closed: it can trap, so eager evaluation is not speculation-safe.
        let py_div = "\
def and_div(a: int, b: int) -> int:
    r: int = 0
    if b != 0 and (a / b) > 1:
        r = 1
    return r
";
        let poly_div = axon_polyglot::parse_python("and_div", py_div).expect("parse python");
        for target in [TargetArch::X86_64, TargetArch::Gfx1151, TargetArch::Sm120] {
            let res = lower_poly_to_metal(&poly_div, target, None);
            assert!(
                res.is_err(),
                "unproven division in RHS of && must fail closed on {target:?}"
            );
            let err_msg = format!("{}", res.unwrap_err());
            assert!(
                err_msg.contains("unsupported"),
                "error must name the unsupported construct, got: {err_msg}"
            );
        }
    }

    #[test]
    fn test_lower_index_assign_unknown_array_fails_closed() {
        let poly_func = PolyFunction {
            name: "store_unknown".into(),
            source_lang: axon_polyglot::SourceLang::Python,
            params: vec![
                axon_polyglot::Param::new("i", PolyType::I64),
                axon_polyglot::Param::new("v", PolyType::I64),
            ],
            ret_type: PolyType::Void,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::IndexAssign {
                array: "missing_array".into(),
                index: Expr::Var { name: "i".into() },
                value: Expr::Var { name: "v".into() },
            }],
        };
        let mod_ = PolyModule {
            name: "store_mod".into(),
            functions: vec![poly_func],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let res = lower_poly_to_metal(&mod_, TargetArch::X86_64, None);
        assert!(res.is_err(), "IndexAssign to unknown array must fail closed");
        let err_msg = format!("{}", res.unwrap_err());
        assert!(err_msg.contains("missing_array"), "error must name the array, got: {err_msg}");
    }

    #[test]
    fn test_lower_supported_python_still_ok() {
        // The existing daxpy bridge shape (PtrF64 params, gpu_global_id_x, IndexAssign)
        // must still lower and verify OK.
        let py = "\
def evo_daxpy(x: list[float], y: list[float], a: float, n: int) -> None:
    gid: int = gpu_global_id_x()
    if gid < n:
        y[gid] = a * x[gid] + y[gid]
";
        let poly = axon_polyglot::parse_python("evo_bridge", py).expect("parse py");
        let (mm, rep) = lower_poly_to_metal(&poly, TargetArch::Gfx1151, None).expect("lower to metal");
        assert!(rep.passed);
        assert_eq!(mm.kernels.len(), 1);
    }

    #[test]
    fn test_lower_constant_shift_supported_variable_shift_rejected() {
        // x << 2 with constant shift lowers to MetalOp::Shl; x << k (variable) must fail closed
        let py = "\
def shift_const(x: int) -> int:
    return x << 2
";
        let poly = axon_polyglot::parse_python("shift_const", py).expect("parse python");
        let (mm, rep) = lower_poly_to_metal(&poly, TargetArch::X86_64, None).expect("const shift lowers");
        assert!(rep.passed);
        let has_shl = mm.kernels[0].body.iter().any(|n| matches!(n.op, MetalOp::Shl { .. }));
        assert!(has_shl, "expected a MetalOp::Shl node for constant shift");

        let py = "\
def shift_var(x: int, k: int) -> int:
    return x << k
";
        let poly = axon_polyglot::parse_python("shift_var", py).expect("parse python");
        assert!(
            lower_poly_to_metal(&poly, TargetArch::X86_64, None).is_err(),
            "variable shift amount must fail closed"
        );

        // x >> 3 -> MetalOp::Sar (arithmetic); x >> 1 // 2 is FloorDiv, x >> k rejected
        let py = "\
def shr_const(x: int) -> int:
    return x >> 3
";
        let poly = axon_polyglot::parse_python("shr_const", py).expect("parse python");
        let (mm, rep) = lower_poly_to_metal(&poly, TargetArch::X86_64, None).expect("const shr lowers");
        assert!(rep.passed);
        assert!(
            mm.kernels[0].body.iter().any(|n| matches!(n.op, MetalOp::Sar { .. })),
            "expected a MetalOp::Sar node for constant >>"
        );
    }

    #[test]
    fn test_lower_undefined_var_and_unsupported_binop_fail_closed() {
        // Undefined variable (use-before-def)
        let poly_func = PolyFunction {
            name: "use_undef".into(),
            source_lang: axon_polyglot::SourceLang::Python,
            params: vec![axon_polyglot::Param::new("x", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(Expr::Var { name: "ghost".into() }),
                    rhs: Box::new(Expr::Var { name: "x".into() }),
                }),
            }],
        };
        let mod_ = PolyModule {
            name: "undef_mod".into(),
            functions: vec![poly_func],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let res = lower_poly_to_metal(&mod_, TargetArch::X86_64, None);
        assert!(res.is_err(), "undefined variable must fail closed");
        let err_msg = format!("{}", res.unwrap_err());
        assert!(err_msg.contains("ghost"), "error must name the variable, got: {err_msg}");

        // Logical And over pure integer variables now lowers (canonical 0/1 operands +
        // BitAnd), so it no longer fails closed. A float-typed operand still must:
        // fail closed on non-integer scalar operands.
        let poly_func = PolyFunction {
            name: "and_fn".into(),
            source_lang: axon_polyglot::SourceLang::Python,
            params: vec![
                axon_polyglot::Param::new("x", PolyType::I64),
                axon_polyglot::Param::new("y", PolyType::I64),
            ],
            ret_type: PolyType::Bool,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::BinOp {
                    op: BinOp::And,
                    lhs: Box::new(Expr::Var { name: "x".into() }),
                    rhs: Box::new(Expr::Var { name: "y".into() }),
                }),
            }],
        };
        let mod_ = PolyModule {
            name: "and_mod".into(),
            functions: vec![poly_func],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        assert!(
            lower_poly_to_metal(&mod_, TargetArch::X86_64, None).is_ok(),
            "logical And over pure integer operands must lower via BitAnd of 0/1 masks"
        );
        let flt_and = PolyFunction {
            name: "flt_and_fn".into(),
            source_lang: axon_polyglot::SourceLang::Python,
            params: vec![
                axon_polyglot::Param::new("x", PolyType::F64),
                axon_polyglot::Param::new("y", PolyType::I64),
            ],
            ret_type: PolyType::Bool,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::BinOp {
                    op: BinOp::And,
                    lhs: Box::new(Expr::Var { name: "x".into() }),
                    rhs: Box::new(Expr::Var { name: "y".into() }),
                }),
            }],
        };
        let flt_and_mod = PolyModule {
            name: "flt_and_mod".into(),
            functions: vec![flt_and],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        assert!(
            lower_poly_to_metal(&flt_and_mod, TargetArch::X86_64, None).is_err(),
            "logical And with float operand must fail closed"
        );

        // Variable-shift UShr must fail closed
        let var_ushr = PolyFunction {
            name: "var_ushr".into(),
            source_lang: axon_polyglot::SourceLang::Python,
            params: vec![
                axon_polyglot::Param::new("x", PolyType::I64),
                axon_polyglot::Param::new("s", PolyType::I64),
            ],
            ret_type: PolyType::I64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::BinOp {
                    op: BinOp::UShr,
                    lhs: Box::new(Expr::Var { name: "x".into() }),
                    rhs: Box::new(Expr::Var { name: "s".into() }),
                }),
            }],
        };
        let var_ushr_mod = PolyModule {
            name: "var_ushr_mod".into(),
            functions: vec![var_ushr],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        assert!(
            lower_poly_to_metal(&var_ushr_mod, TargetArch::X86_64, None).is_err(),
            "variable-shift UShr must fail closed"
        );

        // Float UnaryOp::Neg: F64 now lowers directly into the IEEE-754 NaN-safe
        // F64 XMM backend (`FloatConst(-0.0)` + `Sub`); F32 still fails closed.
        let flt_neg = PolyFunction {
            name: "flt_neg".into(),
            source_lang: axon_polyglot::SourceLang::Python,
            params: vec![axon_polyglot::Param::new("x", PolyType::F64)],
            ret_type: PolyType::F64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::UnaryOp {
                    op: UnaryOp::Neg,
                    expr: Box::new(Expr::Var { name: "x".into() }),
                }),
            }],
        };
        let flt_neg_mod = PolyModule {
            name: "flt_neg_mod".into(),
            functions: vec![flt_neg],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm_flt_neg, _) = lower_poly_to_metal(&flt_neg_mod, TargetArch::X86_64, None)
            .expect("F64 UnaryOp::Neg must lower");
        assert!(
            mm_flt_neg.kernels[0].body.iter().any(|n| matches!(
                &n.op,
                MetalOp::Sub { .. }
            )),
            "F64 UnaryOp::Neg must lower to FloatConst(-0.0) + Sub"
        );
        assert!(
            crate::verify::verify_module_strict(&mm_flt_neg, None, false).is_ok(),
            "verify_module_strict must pass on F64 Neg lowering"
        );

        // F32 UnaryOp::Neg must still fail closed (x86_64 emitter is F64-only).
        let f32_neg = PolyFunction {
            name: "f32_neg".into(),
            source_lang: axon_polyglot::SourceLang::Python,
            params: vec![axon_polyglot::Param::new("x", PolyType::F32)],
            ret_type: PolyType::F32,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::UnaryOp {
                    op: UnaryOp::Neg,
                    expr: Box::new(Expr::Var { name: "x".into() }),
                }),
            }],
        };
        let f32_neg_mod = PolyModule {
            name: "f32_neg_mod".into(),
            functions: vec![f32_neg],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm_f32_neg, _) = lower_poly_to_metal(&f32_neg_mod, TargetArch::X86_64, None)
            .expect("F32 UnaryOp::Neg must lower via F32 -0.0 - x");
        assert!(crate::emit::emit_metal_x86_64(&mm_f32_neg, None).is_ok());
        // BitNot on F32 must still fail closed.
        let mut f32_bnot = f32_neg_mod;
        f32_bnot.functions[0].body[0] = Stmt::Return {
            value: Some(Expr::UnaryOp {
                op: UnaryOp::BitNot,
                expr: Box::new(Expr::Var { name: "x".into() }),
            }),
        };
        assert!(
            lower_poly_to_metal(&f32_bnot, TargetArch::X86_64, None).is_err(),
            "F32 UnaryOp::BitNot must fail closed"
        );
    }

    #[test]
    fn test_wave3b_lower_emit_and_jit_unary_ushr_if_and_arrays() {
        use crate::emit::emit_metal_x86_64;
        use axon_polyglot::NativeJitModule;

        // 1. Unary Neg + BitNot + constant UShr: ((x >>> 3) ^ ~(-y))
        let f_unary = PolyFunction {
            name: "unary_ushr".into(),
            source_lang: axon_polyglot::SourceLang::C,
            params: vec![
                axon_polyglot::Param::new("x", PolyType::I64),
                axon_polyglot::Param::new("y", PolyType::I64),
            ],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::BinOp {
                    op: BinOp::BitXor,
                    lhs: Box::new(Expr::BinOp {
                        op: BinOp::UShr,
                        lhs: Box::new(Expr::Var { name: "x".into() }),
                        rhs: Box::new(Expr::IntLit { value: 3 }),
                    }),
                    rhs: Box::new(Expr::UnaryOp {
                        op: UnaryOp::BitNot,
                        expr: Box::new(Expr::UnaryOp {
                            op: UnaryOp::Neg,
                            expr: Box::new(Expr::Var { name: "y".into() }),
                        }),
                    }),
                }),
            }],
        };

        // 2. Conditional If with early returns: abs_diff(a, b)
        let f_abs_diff = PolyFunction {
            name: "abs_diff".into(),
            source_lang: axon_polyglot::SourceLang::C,
            params: vec![
                axon_polyglot::Param::new("a", PolyType::I64),
                axon_polyglot::Param::new("b", PolyType::I64),
            ],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::If {
                cond: Expr::BinOp {
                    op: BinOp::Gt,
                    lhs: Box::new(Expr::Var { name: "a".into() }),
                    rhs: Box::new(Expr::Var { name: "b".into() }),
                },
                then_body: vec![Stmt::Return {
                    value: Some(Expr::BinOp {
                        op: BinOp::Sub,
                        lhs: Box::new(Expr::Var { name: "a".into() }),
                        rhs: Box::new(Expr::Var { name: "b".into() }),
                    }),
                }],
                else_body: vec![Stmt::Return {
                    value: Some(Expr::BinOp {
                        op: BinOp::Sub,
                        lhs: Box::new(Expr::Var { name: "b".into() }),
                        rhs: Box::new(Expr::Var { name: "a".into() }),
                    }),
                }],
            }],
        };

        // 3. Guarded array Load + Store: if i < n { out[i] = a[i] * 3 + 1; }
        let f_arr = PolyFunction {
            name: "scale_elem".into(),
            source_lang: axon_polyglot::SourceLang::C,
            params: vec![
                axon_polyglot::Param::new("out", PolyType::PtrI64),
                axon_polyglot::Param::new("a", PolyType::PtrI64),
                axon_polyglot::Param::new("i", PolyType::I64),
                axon_polyglot::Param::new("n", PolyType::I64),
            ],
            ret_type: PolyType::Void,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::If {
                cond: Expr::BinOp {
                    op: BinOp::Lt,
                    lhs: Box::new(Expr::Var { name: "i".into() }),
                    rhs: Box::new(Expr::Var { name: "n".into() }),
                },
                then_body: vec![Stmt::IndexAssign {
                    array: "out".into(),
                    index: Expr::Var { name: "i".into() },
                    value: Expr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(Expr::BinOp {
                            op: BinOp::Mul,
                            lhs: Box::new(Expr::Index {
                                base: Box::new(Expr::Var { name: "a".into() }),
                                index: Box::new(Expr::Var { name: "i".into() }),
                            }),
                            rhs: Box::new(Expr::IntLit { value: 3 }),
                        }),
                        rhs: Box::new(Expr::IntLit { value: 1 }),
                    },
                }],
                else_body: vec![],
            }],
        };

        let poly_mod = PolyModule {
            name: "wave3b_mod".into(),
            functions: vec![f_unary, f_abs_diff, f_arr],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (metal_mod, rep) = lower_poly_to_metal(&poly_mod, TargetArch::X86_64, None)
            .expect("lower_poly_to_metal should succeed and pass V1-V15");
        assert!(rep.passed, "V1-V15 verification must pass");

        let emitted = emit_metal_x86_64(&metal_mod, None)
            .expect("emit_metal_x86_64 should emit all 3 kernels");
        let jit = NativeJitModule::from_artifact(&emitted.artifact).expect("jit");
        unsafe {
            let unary_ushr: extern "C" fn(i64, i64) -> i64 = jit.get_fn("unary_ushr").unwrap();
            for (x, y) in [(-16i64, 5i64), (0x1234_5678, -99), (i64::MIN, 1), (0, 0)] {
                let want = (((x as u64) >> 3) as i64) ^ !(y.wrapping_neg());
                assert_eq!(unary_ushr(x, y), want, "unary_ushr({x}, {y})");
            }

            let abs_diff: extern "C" fn(i64, i64) -> i64 = jit.get_fn("abs_diff").unwrap();
            assert_eq!(abs_diff(10, 3), 7);
            assert_eq!(abs_diff(3, 10), 7);
            assert_eq!(abs_diff(-5, 4), 9);
            assert_eq!(abs_diff(42, 42), 0);

            let scale_elem: extern "C" fn(*mut i64, *const i64, i64, i64) =
                jit.get_fn("scale_elem").unwrap();
            let a = [10i64, -4, 7, 100];
            let mut out = [999i64; 4];
            for idx in 0..5i64 {
                scale_elem(out.as_mut_ptr(), a.as_ptr(), idx, 4);
            }
            assert_eq!(out, [31, -11, 22, 301]);
        }
    }

    #[test]
    fn test_wave6_for_range_unroll_dot_and_jit_parity() {
        use crate::emit::emit_metal_x86_64;
        use axon_polyglot::NativeJitModule;

        // sum = sum + a[i] * b[i] for i in 0..8, with default step 1.
        // Body: sum = sum + (a[i] * b[i]); return sum.
        let f_dot = PolyFunction {
            name: "dot".into(),
            source_lang: axon_polyglot::SourceLang::C,
            params: vec![
                axon_polyglot::Param::new("a", PolyType::PtrI64),
                axon_polyglot::Param::new("b", PolyType::PtrI64),
            ],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl {
                    name: "sum".into(),
                    ty: Some(PolyType::I64),
                    init: Expr::IntLit { value: 0 },
                },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::IntLit { value: 8 },
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "sum".into(),
                        value: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Var { name: "sum".into() }),
                            rhs: Box::new(Expr::BinOp {
                                op: BinOp::Mul,
                                lhs: Box::new(Expr::Index {
                                    base: Box::new(Expr::Var { name: "a".into() }),
                                    index: Box::new(Expr::Var { name: "i".into() }),
                                }),
                                rhs: Box::new(Expr::Index {
                                    base: Box::new(Expr::Var { name: "b".into() }),
                                    index: Box::new(Expr::Var { name: "i".into() }),
                                }),
                            }),
                        },
                    }],
                },
                Stmt::Return {
                    value: Some(Expr::Var { name: "sum".into() }),
                },
            ],
        };

        let poly_mod = PolyModule {
            name: "wave6_dot_mod".into(),
            functions: vec![f_dot],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (metal_mod, _rep) = lower_poly_to_metal(&poly_mod, TargetArch::X86_64, None)
            .expect("ForRange unroll must lower");
        // The loop var must be unrolled into exactly 8 IntConst nodes with values 0..8.
        let int_consts: Vec<i64> = metal_mod.kernels[0]
            .body
            .iter()
            .filter_map(|n| match &n.op {
                MetalOp::IntConst { value } => Some(*value),
                _ => None,
            })
            .collect();
        for v in 0..8i64 {
            assert!(int_consts.contains(&v), "expected unrolled loop var value {v} in {int_consts:?}");
        }

        let emitted = emit_metal_x86_64(&metal_mod, None).expect("emit");
        let jit = NativeJitModule::from_artifact(&emitted.artifact).expect("jit");
        unsafe {
            let dot: extern "C" fn(*const i64, *const i64) -> i64 = jit.get_fn("dot").unwrap();
            let a = [3i64, -1, 7, 2, 0, 100, -5, 9];
            let b = [2i64, 4, -3, 1, 8, 2, 7, -1];
            let got = dot(a.as_ptr(), b.as_ptr());
            let want: i64 = (0..8).map(|i| a[i] * b[i]).sum();
            assert_eq!(got, want, "dot() JIT parity: got {got}, want {want}");
            assert_eq!(got, 3 * 2 + (-1) * 4 + 7 * (-3) + 2 * 1 + 0 * 8 + 100 * 2 + (-5) * 7 + 9 * (-1));
        }
    }

    #[test]
    fn test_wave6_for_range_dynamic_or_huge_fails_closed() {
        let mk = |start: Expr, end: Expr, step: Option<Expr>| -> PolyModule {
            let f = PolyFunction {
                name: "loop_fn".into(),
                source_lang: axon_polyglot::SourceLang::C,
                params: vec![axon_polyglot::Param::new("n", PolyType::I64)],
                ret_type: PolyType::I64,
                noalias: false,
                pure: true,
                fast_math: false,
                gpu_kernel: false,
                body: vec![
                    Stmt::VarDecl {
                        name: "sum".into(),
                        ty: Some(PolyType::I64),
                        init: Expr::IntLit { value: 0 },
                    },
                    Stmt::ForRange {
                        var: "i".into(),
                        start,
                        end,
                        step,
                        body: vec![Stmt::Assign {
                            name: "sum".into(),
                            value: Expr::Var { name: "sum".into() },
                        }],
                    },
                    Stmt::Return {
                        value: Some(Expr::Var { name: "sum".into() }),
                    },
                ],
            };
            PolyModule {
                name: "fail_mod".into(),
                functions: vec![f],
                externs: vec![],
                structs: vec![],
                enums: vec![],
            }
        };

        // Dynamic end (variable `n`) lowers to CountedLoop on X86_64 and fails closed on GPU.
        let dyn_end = mk(Expr::IntLit { value: 0 }, Expr::Var { name: "n".into() }, None);
        let (mm_dyn, _) = lower_poly_to_metal(&dyn_end, TargetArch::X86_64, None)
            .expect("dynamic ForRange end must lower to CountedLoop on X86_64");
        assert!(mm_dyn.kernels[0].body.iter().any(|n| matches!(n.op, MetalOp::CountedLoop { .. })));
        assert!(
            lower_poly_to_metal(&dyn_end, TargetArch::Sm120, None).is_err(),
            "dynamic ForRange end must fail closed on GPU"
        );

        // Zero step and dynamic step must still fail closed on X86_64.
        let zero_step = mk(
            Expr::IntLit { value: 0 },
            Expr::IntLit { value: 8 },
            Some(Expr::IntLit { value: 0 }),
        );
        assert!(
            lower_poly_to_metal(&zero_step, TargetArch::X86_64, None).is_err(),
            "zero-step ForRange must fail closed"
        );
        let dyn_step = mk(
            Expr::IntLit { value: 0 },
            Expr::IntLit { value: 8 },
            Some(Expr::Var { name: "n".into() }),
        );
        assert!(
            lower_poly_to_metal(&dyn_step, TargetArch::X86_64, None).is_err(),
            "dynamic-step ForRange must fail closed"
        );

        // 0..100 (> MAX_FOR_RANGE_UNROLL = 64) lowers to CountedLoop on X86_64 and fails closed on GPU.
        let huge = mk(
            Expr::IntLit { value: 0 },
            Expr::IntLit { value: 100 },
            None,
        );
        let (mm_huge, _) = lower_poly_to_metal(&huge, TargetArch::X86_64, None)
            .expect("ForRange > MAX_FOR_RANGE_UNROLL must lower to CountedLoop on X86_64");
        assert!(mm_huge.kernels[0].body.iter().any(|n| matches!(n.op, MetalOp::CountedLoop { .. })));
        assert!(
            lower_poly_to_metal(&huge, TargetArch::Sm120, None).is_err(),
            "ForRange with trip count > MAX_FOR_RANGE_UNROLL must fail closed on GPU"
        );

        // 0..64 (== MAX_FOR_RANGE_UNROLL) still unrolls cleanly (no CountedLoop).
        let boundary = mk(
            Expr::IntLit { value: 0 },
            Expr::IntLit { value: 64 },
            None,
        );
        let (mm_b, _) = lower_poly_to_metal(&boundary, TargetArch::X86_64, None)
            .expect("ForRange with trip count == MAX_FOR_RANGE_UNROLL must lower");
        assert!(!mm_b.kernels[0].body.iter().any(|n| matches!(n.op, MetalOp::CountedLoop { .. })));
    }

    #[test]
    fn test_wave6_const_nonzero_div_rem_lowers_and_zero_fails_closed() {
        // x / 7 and x % 7 lower cleanly with proven_safe = true and pass verify.
        let f_div = PolyFunction {
            name: "div7".into(),
            source_lang: axon_polyglot::SourceLang::C,
            params: vec![axon_polyglot::Param::new("x", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::BinOp {
                    op: BinOp::Div,
                    lhs: Box::new(Expr::Var { name: "x".into() }),
                    rhs: Box::new(Expr::IntLit { value: 7 }),
                }),
            }],
        };
        let f_rem = PolyFunction {
            name: "rem7".into(),
            source_lang: axon_polyglot::SourceLang::C,
            params: vec![axon_polyglot::Param::new("x", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::BinOp {
                    op: BinOp::Mod,
                    lhs: Box::new(Expr::Var { name: "x".into() }),
                    rhs: Box::new(Expr::IntLit { value: 7 }),
                }),
            }],
        };
        let mod_ok = PolyModule {
            name: "div_rem_ok".into(),
            functions: vec![f_div, f_rem],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm, rep) = lower_poly_to_metal(&mod_ok, TargetArch::X86_64, None)
            .expect("const nonzero div/rem must lower");
        assert!(rep.passed, "verify_module_strict must pass for const div/rem");
        // Both ops must be emitted with proven_safe = true.
        let has_safe_div = mm.kernels.iter().any(|k| {
            k.body.iter().any(|n| matches!(n.op, MetalOp::Div { proven_safe: true, .. }))
        });
        let has_safe_rem = mm.kernels.iter().any(|k| {
            k.body.iter().any(|n| matches!(n.op, MetalOp::Rem { proven_safe: true, .. }))
        });
        assert!(has_safe_div, "expected a proven_safe Div node");
        assert!(has_safe_rem, "expected a proven_safe Rem node");

        // x / 0 must fail closed (zero divisor).
        let f_div0 = PolyFunction {
            name: "div0".into(),
            source_lang: axon_polyglot::SourceLang::C,
            params: vec![axon_polyglot::Param::new("x", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::BinOp {
                    op: BinOp::Div,
                    lhs: Box::new(Expr::Var { name: "x".into() }),
                    rhs: Box::new(Expr::IntLit { value: 0 }),
                }),
            }],
        };
        let mod_div0 = PolyModule {
            name: "div0_mod".into(),
            functions: vec![f_div0],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        // Divisor 0 still lowers (proven_safe = false); verify it is NOT proven_safe.
        if let Ok((mm0, _)) = lower_poly_to_metal(&mod_div0, TargetArch::X86_64, None) {
            let any_unsafe = mm0.kernels.iter().any(|k| {
                k.body.iter().any(|n| matches!(n.op, MetalOp::Div { proven_safe: false, .. }))
            });
            assert!(any_unsafe, "x / 0 must NOT be proven_safe");
        }

        // x / y (variable divisor) must lower but be proven_safe = false (fail closed
        // for the V9 proof, since the divisor is not a compile-time nonzero constant).
        let f_divy = PolyFunction {
            name: "divy".into(),
            source_lang: axon_polyglot::SourceLang::C,
            params: vec![
                axon_polyglot::Param::new("x", PolyType::I64),
                axon_polyglot::Param::new("y", PolyType::I64),
            ],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::BinOp {
                    op: BinOp::Div,
                    lhs: Box::new(Expr::Var { name: "x".into() }),
                    rhs: Box::new(Expr::Var { name: "y".into() }),
                }),
            }],
        };
        let mod_divy = PolyModule {
            name: "divy_mod".into(),
            functions: vec![f_divy],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm_y, _) = lower_poly_to_metal(&mod_divy, TargetArch::X86_64, None)
            .expect("variable-divisor div lowers (unproven)");
        let any_unsafe_y = mm_y.kernels.iter().any(|k| {
            k.body.iter().any(|n| matches!(n.op, MetalOp::Div { proven_safe: false, .. }))
        });
        assert!(any_unsafe_y, "x / y (variable divisor) must NOT be proven_safe");
    }

    #[test]
    fn test_wave6_extreme_i64_for_range_bounds_do_not_panic() {
        // Review fix: trip_count is computed in i128, so extreme i64 literal bounds
        // (start = i64::MIN, step = i64::MIN -> negation overflows i64) must fail
        // closed instead of panicking/wrapping in debug builds.
        let mk = |start: i64, end: i64, step: i64| -> PolyModule {
            let f = PolyFunction {
                name: "extreme_loop".into(),
                source_lang: axon_polyglot::SourceLang::C,
                params: vec![],
                ret_type: PolyType::I64,
                noalias: false,
                pure: true,
                fast_math: false,
                gpu_kernel: false,
                body: vec![
                    Stmt::VarDecl {
                        name: "acc".into(),
                        ty: Some(PolyType::I64),
                        init: Expr::IntLit { value: 0 },
                    },
                    Stmt::ForRange {
                        var: "i".into(),
                        start: Expr::IntLit { value: start },
                        end: Expr::IntLit { value: end },
                        step: Some(Expr::IntLit { value: step }),
                        body: vec![Stmt::Assign {
                            name: "acc".into(),
                            value: Expr::Var { name: "i".into() },
                        }],
                    },
                    Stmt::Return { value: Some(Expr::Var { name: "acc".into() }) },
                ],
            };
            PolyModule {
                name: "extreme_mod".into(),
                functions: vec![f],
                externs: vec![],
                structs: vec![],
                enums: vec![],
            }
        };
        // start = i64::MIN, end = i64::MAX, step = i64::MAX:
        //   i64 path: (end - start) = i64::MAX - i64::MIN overflows; the +step -1 and
        //   division also risk overflow. i128 path: trip count = 2 (<= 64) -> lowers
        //   cleanly, emitting the i64::MIN loop-var constant exactly once.
        let m = mk(i64::MIN, i64::MAX, i64::MAX);
        let (mm, _) = lower_poly_to_metal(&m, TargetArch::X86_64, None)
            .expect("extreme i64 bounds with tiny trip count must lower via i128 math");
        let consts: Vec<i64> = mm.kernels[0]
            .body
            .iter()
            .filter_map(|n| match &n.op { MetalOp::IntConst { value } => Some(*value), _ => None })
            .collect();
        let min_count = consts.iter().filter(|c| **c == i64::MIN).count();
        assert_eq!(min_count, 1, "unrolled loop must emit exactly one i64::MIN loop-var const, got {consts:?}");

        // start = i64::MIN, end = 0, step = i64::MIN -> i128 trip count > 64 -> fail closed.
        let m2 = mk(i64::MIN, 0, i64::MIN);
        assert!(
            lower_poly_to_metal(&m2, TargetArch::X86_64, None).is_err(),
            "extreme bounds with huge trip count must fail closed, not panic"
        );

        // 65-trip range at i64::MIN exceeds MAX_FOR_RANGE_UNROLL (64): lowers via
        // CountedLoop on X86_64 (never unrolled into 65 copies) and fails closed on GPU.
        let m3 = mk(i64::MIN, i64::MIN + 65, 1);
        let (mm3, _) = lower_poly_to_metal(&m3, TargetArch::X86_64, None)
            .expect("65-trip range at i64::MIN must lower via CountedLoop on X86_64");
        assert!(
            mm3.kernels[0].body.iter().any(|n| matches!(n.op, MetalOp::CountedLoop { .. })),
            "65-trip range must emit CountedLoop, not unroll"
        );
        assert!(
            lower_poly_to_metal(&m3, TargetArch::Sm120, None).is_err(),
            "65-trip range at i64::MIN must fail closed on GPU"
        );
    }

    #[test]
    fn test_wave6_const_div_rem_hardened_against_float_and_floor_div() {
        // Review fix: only bare Div/Mod with a constant non-zero, non -1 integer
        // divisor are proven_safe; FloorDiv/PyMod (Python floor semantics) and
        // float operands keep failing closed.
        let mk_ret = |op: BinOp, lhs: Expr, rhs: Expr| -> PolyModule {
            let f = PolyFunction {
                name: "div_op".into(),
                source_lang: axon_polyglot::SourceLang::C,
                params: vec![axon_polyglot::Param::new("x", PolyType::I64)],
                ret_type: PolyType::I64,
                noalias: false,
                pure: true,
                fast_math: false,
                gpu_kernel: false,
                body: vec![Stmt::Return { value: Some(Expr::BinOp { op, lhs: Box::new(lhs), rhs: Box::new(rhs) }) }],
            };
            PolyModule {
                name: "div_op_mod".into(),
                functions: vec![f],
                externs: vec![],
                structs: vec![],
                enums: vec![],
            }
        };
        let x = || Expr::Var { name: "x".into() };

        // FloorDiv with const divisor: must lower but NOT be proven_safe.
        let m_fd = mk_ret(BinOp::FloorDiv, x(), Expr::IntLit { value: 7 });
        let (mm_fd, _) = lower_poly_to_metal(&m_fd, TargetArch::X86_64, None)
            .expect("FloorDiv lowers (unproven)");
        let fd_unsafe = mm_fd.kernels.iter().any(|k| {
            k.body.iter().any(|n| matches!(n.op, MetalOp::Div { proven_safe: false, .. }))
        });
        assert!(fd_unsafe, "FloorDiv must NOT be proven_safe (Python floor semantics)");

        // PyMod with const divisor: must lower but NOT be proven_safe.
        let m_pm = mk_ret(BinOp::PyMod, x(), Expr::IntLit { value: 7 });
        let (mm_pm, _) = lower_poly_to_metal(&m_pm, TargetArch::X86_64, None)
            .expect("PyMod lowers (unproven)");
        let pm_unsafe = mm_pm.kernels.iter().any(|k| {
            k.body.iter().any(|n| matches!(n.op, MetalOp::Rem { proven_safe: false, .. }))
        });
        assert!(pm_unsafe, "PyMod must NOT be proven_safe (Python floor-mod semantics)");

        // Div with -1 constant divisor: the i64::MIN / -1 overflow trap -> unproven.
        let m_dneg = mk_ret(BinOp::Div, x(), Expr::IntLit { value: -1 });
        let (mm_dn, _) = lower_poly_to_metal(&m_dneg, TargetArch::X86_64, None)
            .expect("x / -1 lowers (unproven)");
        let dn_unsafe = mm_dn.kernels.iter().any(|k| {
            k.body.iter().any(|n| matches!(n.op, MetalOp::Div { proven_safe: false, .. }))
        });
        assert!(dn_unsafe, "x / -1 must NOT be proven_safe (i64::MIN / -1 trap)");

        // Div with a *negative but safe* constant divisor (-7): proven_safe true.
        let m_dsafe = mk_ret(BinOp::Div, x(), Expr::IntLit { value: -7 });
        let (mm_ds, _) = lower_poly_to_metal(&m_dsafe, TargetArch::X86_64, None)
            .expect("x / -7 lowers");
        let ds_safe = mm_ds.kernels.iter().any(|k| {
            k.body.iter().any(|n| matches!(n.op, MetalOp::Div { proven_safe: true, .. }))
        });
        assert!(ds_safe, "x / -7 must be proven_safe (non-zero, not -1)");

        // Float LHS (f64 / 7) must NOT be proven_safe (float div is not int div).
        // The VarDecl gives `f` a real F64 env type so lowering binds it as F64
        // (Expr::Var's heuristic alone would guess I64 and miss the check).
        let m_fdiv = PolyFunction {
            name: "fdiv".into(),
            source_lang: axon_polyglot::SourceLang::C,
            params: vec![],
            ret_type: PolyType::F64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl {
                    name: "f".into(),
                    ty: Some(PolyType::F64),
                    init: Expr::FloatLit { value: 1.0 },
                },
                Stmt::Return { value: Some(Expr::BinOp {
                    op: BinOp::Div,
                    lhs: Box::new(Expr::Var { name: "f".into() }),
                    rhs: Box::new(Expr::IntLit { value: 7 }),
                }) },
            ],
        };
        let m_fmod = PolyModule {
            name: "fdiv_mod".into(),
            functions: vec![m_fdiv],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm_f, _) = lower_poly_to_metal(&m_fmod, TargetArch::X86_64, None)
            .expect("float div lowers");
        // Documented contract: bare `Div` on a float LHS is not an fdiv in the
        // polyglot source languages (the frontend lowers float division to fdiv
        // ops before this layer), so it lands here as an i64 sdiv on the
        // truncated operand. The divisor is a full-width I64 constant, so the
        // `proven_safe` proof on the emitted node is exact -- no V2 mixed-type
        // (F64-node / I64-node) pair is ever produced.
        let f_divs: Vec<(bool, Option<MetalType>)> = mm_f.kernels.iter().flat_map(|k| {
            k.body.iter().filter_map(|n| match &n.op {
                MetalOp::Div { proven_safe, .. } => Some((*proven_safe, n.ty.clone())),
                _ => None,
            })
        }).collect();
        assert!(
            f_divs.iter().all(|(ps, _)| !*ps),
            "f64 / 7 must NOT be proven_safe (float LHS fails closed)");
        assert!(
            f_divs.iter().all(|(_, ty)| matches!(ty, Some(MetalType::Scalar(ScalarType::F64)))),
            "f64 / 7 Div node keeps F64 type (no I64-typed Div over F64 operands)");
    }

    #[test]
    fn test_if_pure_branch_select_merge_and_fail_closed() {
        use axon_polyglot::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt, UnaryOp};
        use crate::emit::emit_metal_x86_64;
        use crate::verify::verify_module;

        // 1. Two-sided pure `if a > b { best = a; } else { best = b; }` -> branchless Select + x86_64 emit
        let f_max = PolyFunction {
            name: "max_i64".into(),
            source_lang: SourceLang::Rust,
            params: vec![Param::new("a", PolyType::I64), Param::new("b", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "best".into(), ty: Some(PolyType::I64), init: Expr::IntLit { value: 0 } },
                Stmt::If {
                    cond: Expr::BinOp {
                        op: BinOp::Gt,
                        lhs: Box::new(Expr::Var { name: "a".into() }),
                        rhs: Box::new(Expr::Var { name: "b".into() }),
                    },
                    then_body: vec![Stmt::Assign { name: "best".into(), value: Expr::Var { name: "a".into() } }],
                    else_body: vec![Stmt::Assign { name: "best".into(), value: Expr::Var { name: "b".into() } }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "best".into() }) },
            ],
        };
        let pm_max = PolyModule { name: "m_max".into(), functions: vec![f_max], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_max, _) = lower_poly_to_metal(&pm_max, TargetArch::X86_64, None).expect("max_i64 must lower via Select");
        assert!(mm_max.kernels[0].body.iter().any(|n| matches!(n.op, MetalOp::Select { .. })), "expected MetalOp::Select");
        let v_max = verify_module(&mm_max, None, false);
        assert!(v_max.passed, "verify_module failed on Select max_i64: {:?}", v_max.diagnostics);
        let em_max = emit_metal_x86_64(&mm_max, None).expect("emit_metal_x86_64 must succeed for Select max_i64");
        assert!(!em_max.binary_sha256.is_empty());

        // 2. Single-sided `if i > 1 { acc = acc + i; }` inside an unrolled ForRange(0..4)
        let f_loop = PolyFunction {
            name: "sum_gt1".into(),
            source_lang: SourceLang::C,
            params: vec![],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "acc".into(), ty: Some(PolyType::I64), init: Expr::IntLit { value: 0 } },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::IntLit { value: 4 },
                    step: None,
                    body: vec![Stmt::If {
                        cond: Expr::BinOp {
                            op: BinOp::Gt,
                            lhs: Box::new(Expr::Var { name: "i".into() }),
                            rhs: Box::new(Expr::IntLit { value: 1 }),
                        },
                        then_body: vec![Stmt::Assign {
                            name: "acc".into(),
                            value: Expr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(Expr::Var { name: "acc".into() }),
                                rhs: Box::new(Expr::Var { name: "i".into() }),
                            },
                        }],
                        else_body: vec![],
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "acc".into() }) },
            ],
        };
        let pm_loop = PolyModule { name: "m_loop".into(), functions: vec![f_loop], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_loop, _) = lower_poly_to_metal(&pm_loop, TargetArch::X86_64, None).expect("unrolled ForRange+If must lower via Select");
        let sel_count = mm_loop.kernels[0].body.iter().filter(|n| matches!(n.op, MetalOp::Select { .. })).count();
        assert_eq!(sel_count, 4, "expected 4 Select merges across 4 unrolled iterations");
        assert!(verify_module(&mm_loop, None, false).passed);
        assert!(emit_metal_x86_64(&mm_loop, None).is_ok());

        // 3. Fail-closed: memory Index load inside `if` branch MUST NOT speculatively Select-merge
        let f_load = PolyFunction {
            name: "guarded_load".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("arr", PolyType::PtrI64),
                Param::new("ok", PolyType::I64),
            ],
            ret_type: PolyType::I64,
            noalias: true,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "acc".into(), ty: Some(PolyType::I64), init: Expr::IntLit { value: 0 } },
                Stmt::If {
                    cond: Expr::Var { name: "ok".into() },
                    then_body: vec![Stmt::Assign {
                        name: "acc".into(),
                        value: Expr::Index {
                            base: Box::new(Expr::Var { name: "arr".into() }),
                            index: Box::new(Expr::IntLit { value: 0 }),
                        },
                    }],
                    else_body: vec![],
                },
                Stmt::Return { value: Some(Expr::Var { name: "acc".into() }) },
            ],
        };
        let pm_load = PolyModule { name: "m_load".into(), functions: vec![f_load], externs: vec![], structs: vec![], enums: vec![] };
        assert!(
            lower_poly_to_metal(&pm_load, TargetArch::X86_64, None).is_err(),
            "guarded memory load in if-mutation must fail closed (never speculate loads)"
        );

        // 4. Fail-closed: unproven non-constant divisor inside `if` branch MUST NOT speculate
        let f_div = PolyFunction {
            name: "guarded_div".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("a", PolyType::I64), Param::new("b", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "acc".into(), ty: Some(PolyType::I64), init: Expr::IntLit { value: 0 } },
                Stmt::If {
                    cond: Expr::BinOp {
                        op: BinOp::Ne,
                        lhs: Box::new(Expr::Var { name: "b".into() }),
                        rhs: Box::new(Expr::IntLit { value: 0 }),
                    },
                    then_body: vec![Stmt::Assign {
                        name: "acc".into(),
                        value: Expr::BinOp {
                            op: BinOp::Div,
                            lhs: Box::new(Expr::Var { name: "a".into() }),
                            rhs: Box::new(Expr::Var { name: "b".into() }),
                        },
                    }],
                    else_body: vec![],
                },
                Stmt::Return { value: Some(Expr::Var { name: "acc".into() }) },
            ],
        };
        let pm_div = PolyModule { name: "m_div".into(), functions: vec![f_div], externs: vec![], structs: vec![], enums: vec![] };
        assert!(
            lower_poly_to_metal(&pm_div, TargetArch::X86_64, None).is_err(),
            "guarded unproven division in if-mutation must fail closed (V9)"
        );

        // 5. UnaryOp::Not on scalar integer -> Cmp(Eq, x, 0) + Select + verify_module + x86_64 emit
        let f_not = PolyFunction {
            name: "not_select".into(),
            source_lang: SourceLang::Rust,
            params: vec![
                Param::new("flag", PolyType::I64),
                Param::new("a", PolyType::I64),
                Param::new("b", PolyType::I64),
            ],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::Return {
                    value: Some(Expr::Select {
                        cond: Box::new(Expr::UnaryOp {
                            op: UnaryOp::Not,
                            expr: Box::new(Expr::Var { name: "flag".into() }),
                        }),
                        then_expr: Box::new(Expr::Var { name: "a".into() }),
                        else_expr: Box::new(Expr::Var { name: "b".into() }),
                    }),
                },
            ],
        };
        let pm_not = PolyModule { name: "m_not".into(), functions: vec![f_not], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_not, _) = lower_poly_to_metal(&pm_not, TargetArch::X86_64, None).expect("UnaryOp::Not must lower");
        assert!(verify_module(&mm_not, None, false).passed);
        assert!(emit_metal_x86_64(&mm_not, None).is_ok());
    }

    #[test]
    fn test_negated_comparison_optimization_and_float_fail_closed() {
        use crate::verify::verify_module;
        use axon_polyglot::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt, UnaryOp};

        // 1. !(a < b) on I64 lowers to a single Cmp(Ge) node (the optimized form).
        let f_not_lt = PolyFunction {
            name: "not_lt".into(),
            source_lang: SourceLang::Rust,
            params: vec![Param::new("a", PolyType::I64), Param::new("b", PolyType::I64)],
            ret_type: PolyType::Bool,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::UnaryOp {
                    op: UnaryOp::Not,
                    expr: Box::new(Expr::BinOp {
                        op: BinOp::Lt,
                        lhs: Box::new(Expr::Var { name: "a".into() }),
                        rhs: Box::new(Expr::Var { name: "b".into() }),
                    }),
                }),
            }],
        };
        let pm = PolyModule { name: "m_not_lt".into(), functions: vec![f_not_lt], externs: vec![], structs: vec![], enums: vec![] };
        let (mm, _) = lower_poly_to_metal(&pm, TargetArch::X86_64, None).expect("!(a < b) must lower");
        // Must contain exactly one Cmp(Ge) node — the optimized single-node form.
        let ge_count = mm.kernels[0].body.iter()
            .filter(|n| matches!(n.op, MetalOp::Cmp { pred: CmpOp::Ge, .. }))
            .count();
        assert_eq!(ge_count, 1, "!(a < b) must emit exactly one Cmp(Ge) node, got {ge_count}");
        // No IntConst(0)+Cmp(Eq) fallback pair should exist for the negation.
        let eq_count = mm.kernels[0].body.iter()
            .filter(|n| matches!(n.op, MetalOp::Cmp { pred: CmpOp::Eq, .. }))
            .count();
        assert_eq!(eq_count, 0, "!(a < b) must NOT emit a Cmp(Eq) fallback node, got {eq_count}");
        // IR verification must pass.
        let rep = verify_module(&mm, None, false);
        assert!(rep.passed, "verify_module must pass: {:?}", rep.diagnostics);

        // 2. !(f1 < f2) on F64 must fail closed (IEEE-754 NaN breaks !(a<b)==(a>=b)).
        let f_not_lt_f = PolyFunction {
            name: "not_lt_f".into(),
            source_lang: SourceLang::Rust,
            params: vec![Param::new("f1", PolyType::F64), Param::new("f2", PolyType::F64)],
            ret_type: PolyType::Bool,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::UnaryOp {
                    op: UnaryOp::Not,
                    expr: Box::new(Expr::BinOp {
                        op: BinOp::Lt,
                        lhs: Box::new(Expr::Var { name: "f1".into() }),
                        rhs: Box::new(Expr::Var { name: "f2".into() }),
                    }),
                }),
            }],
        };
        let pm_f = PolyModule { name: "m_not_lt_f".into(), functions: vec![f_not_lt_f], externs: vec![], structs: vec![], enums: vec![] };
        assert!(
            lower_poly_to_metal(&pm_f, TargetArch::X86_64, None).is_err(),
            "!(f1 < f2) on F64 must fail closed (IEEE-754 NaN safety)"
        );
    }

    #[test]
    fn test_cast_same_type_and_same_width_lower_fails_closed_on_mismatch() {
        use crate::verify::verify_module;
        use axon_polyglot::{Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt};

        // 1. Same-type no-op cast: `x as i64` where x is already i64 — identity.
        let f_noop = PolyFunction {
            name: "noop_cast".into(),
            source_lang: SourceLang::Rust,
            params: vec![Param::new("x", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::Cast {
                    expr: Box::new(Expr::Var { name: "x".into() }),
                    target: PolyType::I64,
                }),
            }],
        };
        let pm_noop = PolyModule { name: "m_noop".into(), functions: vec![f_noop], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_noop, _) = lower_poly_to_metal(&pm_noop, TargetArch::X86_64, None)
            .expect("same-type cast must lower");
        assert!(verify_module(&mm_noop, None, false).passed, "verify_module must pass for noop cast");

        // 2. f64 as i64 and i64 as f64 lower cleanly to FloatToInt / IntToFloat,
        //    verify under V1-V15, and emit native x86_64 code.
        let f_f_to_i = PolyFunction {
            name: "f_to_i".into(),
            source_lang: SourceLang::Rust,
            params: vec![Param::new("f", PolyType::F64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::Cast {
                    expr: Box::new(Expr::Var { name: "f".into() }),
                    target: PolyType::I64,
                }),
            }],
        };
        let pm_fi = PolyModule { name: "m_fi".into(), functions: vec![f_f_to_i], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_fi, _) = lower_poly_to_metal(&pm_fi, TargetArch::X86_64, None)
            .expect("f64 as i64 must lower to FloatToInt");
        assert!(mm_fi.kernels[0].body.iter().any(|n| matches!(n.op, MetalOp::FloatToInt { .. })));
        assert!(verify_module(&mm_fi, None, false).passed, "verify_module must pass for FloatToInt");
        assert!(crate::emit::emit_metal_x86_64(&mm_fi, None).is_ok(), "emit_metal_x86_64 must succeed for FloatToInt");

        let f_i_to_f = PolyFunction {
            name: "i_to_f".into(),
            source_lang: SourceLang::Rust,
            params: vec![Param::new("x", PolyType::I64)],
            ret_type: PolyType::F64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::Cast {
                    expr: Box::new(Expr::Var { name: "x".into() }),
                    target: PolyType::F64,
                }),
            }],
        };
        let pm_if = PolyModule { name: "m_if".into(), functions: vec![f_i_to_f], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_if, _) = lower_poly_to_metal(&pm_if, TargetArch::X86_64, None)
            .expect("i64 as f64 must lower to IntToFloat");
        assert!(mm_if.kernels[0].body.iter().any(|n| matches!(n.op, MetalOp::IntToFloat { .. })));
        assert!(verify_module(&mm_if, None, false).passed, "verify_module must pass for IntToFloat");
        assert!(crate::emit::emit_metal_x86_64(&mm_if, None).is_ok(), "emit_metal_x86_64 must succeed for IntToFloat");

        // 3. f32 as i64 and f32 as f64 now lower cleanly (FloatToInt / FloatToFloat).
        let f_f32_to_i = PolyFunction {
            name: "f32_to_i".into(),
            source_lang: SourceLang::Rust,
            params: vec![Param::new("f", PolyType::F32)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::Cast {
                    expr: Box::new(Expr::Var { name: "f".into() }),
                    target: PolyType::I64,
                }),
            }],
        };
        let pm_f32i = PolyModule { name: "m_f32i".into(), functions: vec![f_f32_to_i], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_f32i, _) = lower_poly_to_metal(&pm_f32i, TargetArch::X86_64, None)
            .expect("f32 as i64 must lower to FloatToInt");
        assert!(mm_f32i.kernels[0].body.iter().any(|n| matches!(n.op, MetalOp::FloatToInt { .. })));
        assert!(verify_module(&mm_f32i, None, false).passed, "verify_module must pass for f32->i64");
        assert!(crate::emit::emit_metal_x86_64(&mm_f32i, None).is_ok(), "emit_metal_x86_64 must succeed for f32->i64");

        let f_f32_to_f64 = PolyFunction {
            name: "f32_to_f64".into(),
            source_lang: SourceLang::Rust,
            params: vec![Param::new("f", PolyType::F32)],
            ret_type: PolyType::F64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::Cast {
                    expr: Box::new(Expr::Var { name: "f".into() }),
                    target: PolyType::F64,
                }),
            }],
        };
        let pm_f32f64 = PolyModule { name: "m_f32f64".into(), functions: vec![f_f32_to_f64], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_f32f64, _) = lower_poly_to_metal(&pm_f32f64, TargetArch::X86_64, None)
            .expect("f32 as f64 must lower to FloatToFloat");
        assert!(mm_f32f64.kernels[0].body.iter().any(|n| matches!(n.op, MetalOp::FloatToFloat { .. })));
        assert!(verify_module(&mm_f32f64, None, false).passed, "verify_module must pass for f32->f64");
        assert!(crate::emit::emit_metal_x86_64(&mm_f32f64, None).is_ok(), "emit_metal_x86_64 must succeed for f32->f64");

        // 4. bool as f64 must still fail closed.
        let f_bool_to_f64 = PolyFunction {
            name: "bool_to_f64".into(),
            source_lang: SourceLang::Rust,
            params: vec![Param::new("b", PolyType::Bool)],
            ret_type: PolyType::F64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::Cast {
                    expr: Box::new(Expr::Var { name: "b".into() }),
                    target: PolyType::F64,
                }),
            }],
        };
        let pm_boolf64 = PolyModule { name: "m_boolf64".into(), functions: vec![f_bool_to_f64], externs: vec![], structs: vec![], enums: vec![] };
        assert!(
            lower_poly_to_metal(&pm_boolf64, TargetArch::X86_64, None).is_err(),
            "bool as f64 must fail closed"
        );
    }

    #[test]
    fn test_cast_same_width_int_and_negated_cmp_guard_both_sides() {
        use crate::emit::emit_metal_x86_64;
        use crate::verify::verify_module;
        use axon_polyglot::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt, UnaryOp};

        // 1. Same-width signed/unsigned reinterpretation: `x as u32` where x is i32
        //    lowers cleanly (no code emitted for a bit-identical reinterpretation)
        //    and passes verify + emit.
        let f_i64_as_u64 = PolyFunction {
            name: "i32_as_u32".into(),
            source_lang: SourceLang::Rust,
            params: vec![Param::new("x", PolyType::I32)],
            ret_type: PolyType::U32,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::Cast {
                    expr: Box::new(Expr::Var { name: "x".into() }),
                    target: PolyType::U32,
                }),
            }],
        };
        let pm_iu = PolyModule { name: "m_iu".into(), functions: vec![f_i64_as_u64], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_iu, _) = lower_poly_to_metal(&pm_iu, TargetArch::X86_64, None)
            .expect("same-width i64<->u32 reinterpretation must lower");
        assert!(verify_module(&mm_iu, None, false).passed, "verify_module must pass for same-width int cast");
        assert!(emit_metal_x86_64(&mm_iu, None).is_ok(), "emit_metal_x86_64 must succeed for same-width int cast");

        // 1b. Widening signed int cast (i32 -> i64) now lowers cleanly via SignExtend;
        //     narrowing cast (i64 -> i32) must still fail closed.
        let f_widen = PolyFunction {
            name: "i32_as_i64".into(),
            source_lang: SourceLang::Rust,
            params: vec![Param::new("x", PolyType::I32)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::Cast {
                    expr: Box::new(Expr::Var { name: "x".into() }),
                    target: PolyType::I64,
                }),
            }],
        };
        let pm_widen = PolyModule { name: "m_widen".into(), functions: vec![f_widen], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_widen, _) = lower_poly_to_metal(&pm_widen, TargetArch::X86_64, None)
            .expect("i32 as i64 widening cast must lower via SignExtend");
        assert!(mm_widen.kernels[0].body.iter().any(|n| matches!(n.op, MetalOp::SignExtend { .. })));
        assert!(verify_module(&mm_widen, None, false).passed);
        assert!(emit_metal_x86_64(&mm_widen, None).is_ok());

        let f_narrow = PolyFunction {
            name: "i64_as_i32".into(),
            source_lang: SourceLang::Rust,
            params: vec![Param::new("x", PolyType::I64)],
            ret_type: PolyType::I32,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::Cast {
                    expr: Box::new(Expr::Var { name: "x".into() }),
                    target: PolyType::I32,
                }),
            }],
        };
        let pm_narrow = PolyModule { name: "m_narrow".into(), functions: vec![f_narrow], externs: vec![], structs: vec![], enums: vec![] };
        assert!(
            lower_poly_to_metal(&pm_narrow, TargetArch::X86_64, None).is_err(),
            "i64 as i32 narrowing cast must fail closed"
        );

        // 2. Mixed float/int negated comparison must fail closed on BOTH sides:
        //    `!(f1 < i)` where f1 is F64 and i is I64 — the left-side float guard
        //    alone would have passed under the old code.
        let f_mixed = PolyFunction {
            name: "not_lt_mixed".into(),
            source_lang: SourceLang::Rust,
            params: vec![Param::new("f1", PolyType::F64), Param::new("i", PolyType::I64)],
            ret_type: PolyType::Bool,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::UnaryOp {
                    op: UnaryOp::Not,
                    expr: Box::new(Expr::BinOp {
                        op: BinOp::Lt,
                        lhs: Box::new(Expr::Var { name: "f1".into() }),
                        rhs: Box::new(Expr::Var { name: "i".into() }),
                    }),
                }),
            }],
        };
        let pm_mixed = PolyModule { name: "m_mixed".into(), functions: vec![f_mixed], externs: vec![], structs: vec![], enums: vec![] };
        assert!(
            lower_poly_to_metal(&pm_mixed, TargetArch::X86_64, None).is_err(),
            "!(f1 < i) with a float operand on either side must fail closed"
        );
    }

    // ---- Wave: constant-folded ForRange bounds + nested pure If Select merge ----

    use axon_polyglot::{Param, SourceLang};

    #[test]
    fn test_const_int_folds_and_fails_closed() {
        let neg1 = Expr::unary(UnaryOp::Neg, Expr::IntLit { value: 1 });
        assert_eq!(LowerCtx::const_int(&neg1), Some(-1), "folded Neg(IntLit(1)) == -1");

        // Constant-folded loop trip expression: `0..(4 * 4)`.
        let folded_end = Expr::BinOp {
            op: BinOp::Mul,
            lhs: Box::new(Expr::IntLit { value: 4 }),
            rhs: Box::new(Expr::IntLit { value: 4 }),
        };
        assert_eq!(LowerCtx::const_int(&folded_end), Some(16), "folded 4 * 4 == 16");

        // Constant-folded shift amount: `x << (1 + 2)`.
        let shift_amt = Expr::BinOp {
            op: BinOp::Add,
            lhs: Box::new(Expr::IntLit { value: 1 }),
            rhs: Box::new(Expr::IntLit { value: 2 }),
        };
        assert_eq!(LowerCtx::const_shift(&shift_amt), Some(3), "folded shift amount 1 + 2 == 3");

        // Bitwise ops fold exactly.
        let bitand = Expr::BinOp {
            op: BinOp::BitAnd,
            lhs: Box::new(Expr::IntLit { value: 0b1100 }),
            rhs: Box::new(Expr::IntLit { value: 0b1010 }),
        };
        assert_eq!(LowerCtx::const_int(&bitand), Some(0b1000));
        let bitor = Expr::BinOp {
            op: BinOp::BitOr,
            lhs: Box::new(Expr::IntLit { value: 0b1100 }),
            rhs: Box::new(Expr::IntLit { value: 0b1010 }),
        };
        assert_eq!(LowerCtx::const_int(&bitor), Some(0b1110));
        let bitxor = Expr::BinOp {
            op: BinOp::BitXor,
            lhs: Box::new(Expr::IntLit { value: 0b1100 }),
            rhs: Box::new(Expr::IntLit { value: 0b1010 }),
        };
        assert_eq!(LowerCtx::const_int(&bitxor), Some(0b0110));

        // Shifts fold only for constant amounts in 0..=63.
        let shl_ok = Expr::BinOp {
            op: BinOp::Shl,
            lhs: Box::new(Expr::IntLit { value: 1 }),
            rhs: Box::new(Expr::IntLit { value: 62 }),
        };
        assert_eq!(LowerCtx::const_int(&shl_ok), Some(1i64 << 62));
        let shl_bad = Expr::BinOp {
            op: BinOp::Shl,
            lhs: Box::new(Expr::IntLit { value: 1 }),
            rhs: Box::new(Expr::IntLit { value: 64 }),
        };
        assert_eq!(LowerCtx::const_int(&shl_bad), None, "shift amount 64 must not fold");
        let shr_ok = Expr::BinOp {
            op: BinOp::Shr,
            lhs: Box::new(Expr::IntLit { value: -8 }),
            rhs: Box::new(Expr::IntLit { value: 1 }),
        };
        assert_eq!(LowerCtx::const_int(&shr_ok), Some(-4), "arithmetic shr folds");
        let ushr_ok = Expr::BinOp {
            op: BinOp::UShr,
            lhs: Box::new(Expr::IntLit { value: -8 }),
            rhs: Box::new(Expr::IntLit { value: 1 }),
        };
        let ushr_bits = ((-8i64) as u64 >> 1) as i64;
        assert_eq!(
            LowerCtx::const_int(&ushr_ok),
            Some(ushr_bits),
            "logical shr folds over the unsigned view"
        );

        // Depth budget: 17 nested negations exceed MAX_CONST_INT_DEPTH = 16 and fail closed.
        let mut deep = Expr::IntLit { value: 1 };
        for _ in 0..(MAX_CONST_INT_DEPTH + 1) {
            deep = Expr::unary(UnaryOp::Neg, deep);
        }
        assert_eq!(
            LowerCtx::const_int(&deep),
            None,
            "constant folding must fail closed past depth {MAX_CONST_INT_DEPTH}"
        );

        // Overflow safety: Neg(i64::MIN) and Add(i64::MAX, 1) return None without panicking.
        let neg_min = Expr::unary(UnaryOp::Neg, Expr::IntLit { value: i64::MIN });
        assert_eq!(LowerCtx::const_int(&neg_min), None, "Neg(i64::MIN) must fail closed, not panic");
        let overflow_add = Expr::BinOp {
            op: BinOp::Add,
            lhs: Box::new(Expr::IntLit { value: i64::MAX }),
            rhs: Box::new(Expr::IntLit { value: 1 }),
        };
        assert_eq!(
            LowerCtx::const_int(&overflow_add),
            None,
            "Add(i64::MAX, 1) must fail closed, not panic"
        );
        let overflow_mul = Expr::BinOp {
            op: BinOp::Mul,
            lhs: Box::new(Expr::IntLit { value: i64::MAX }),
            rhs: Box::new(Expr::IntLit { value: 2 }),
        };
        assert_eq!(LowerCtx::const_int(&overflow_mul), None, "Mul overflow must fail closed");

        // Excluded ops (Div/Mod/comparisons) never fold.
        let div_expr = Expr::BinOp {
            op: BinOp::Div,
            lhs: Box::new(Expr::IntLit { value: 8 }),
            rhs: Box::new(Expr::IntLit { value: 2 }),
        };
        assert_eq!(LowerCtx::const_int(&div_expr), None, "Div must not constant-fold");
        let lt_expr = Expr::BinOp {
            op: BinOp::Lt,
            lhs: Box::new(Expr::IntLit { value: 8 }),
            rhs: Box::new(Expr::IntLit { value: 2 }),
        };
        assert_eq!(LowerCtx::const_int(&lt_expr), None, "comparisons must not constant-fold");
        // Vars and calls never fold.
        assert_eq!(LowerCtx::const_int(&Expr::Var { name: "x".into() }), None);
        assert_eq!(
            LowerCtx::const_int(&Expr::Call { callee: "f".into(), args: vec![] }),
            None
        );
    }

    #[test]
    fn test_for_range_negative_step_and_folded_trip_lower_and_emit() {
        use crate::emit::emit_metal_x86_64;
        use axon_polyglot::NativeJitModule;

        // (a) `sum = sum + i for i in range(6, 0, -2)` — the `-2` step parses as
        // `Neg(IntLit(2))` and only folds via the recursive constant folder. Expected:
        // 6 + 4 + 2 = 12. Body mutates outer `sum`, so this exercises the unroll path.
        let f_down = PolyFunction {
            name: "sum_down".into(),
            source_lang: SourceLang::C,
            params: vec![],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "sum".into(), ty: Some(PolyType::I64), init: Expr::IntLit { value: 0 } },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 6 },
                    end: Expr::IntLit { value: 0 },
                    step: Some(Expr::unary(UnaryOp::Neg, Expr::IntLit { value: 2 })),
                    body: vec![Stmt::Assign {
                        name: "sum".into(),
                        value: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Var { name: "sum".into() }),
                            rhs: Box::new(Expr::Var { name: "i".into() }),
                        },
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "sum".into() }) },
            ],
        };
        let pm_down = PolyModule { name: "m_down".into(), functions: vec![f_down], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_down, rep_down) =
            lower_poly_to_metal(&pm_down, TargetArch::X86_64, None).expect("negative-step ForRange must lower");
        assert!(rep_down.passed, "verify_module_strict failed on negative-step loop: {:?}", rep_down.diagnostics);
        // Unrolled loop vars are the folded literals 6, 4, 2.
        let int_consts: Vec<i64> = mm_down.kernels[0]
            .body
            .iter()
            .filter_map(|n| match &n.op { MetalOp::IntConst { value } => Some(*value), _ => None })
            .collect();
        for v in [6i64, 4, 2] {
            assert!(int_consts.contains(&v), "expected unrolled loop var {v} in {int_consts:?}");
        }
        let em_down = emit_metal_x86_64(&mm_down, None).expect("emit_metal_x86_64 on negative-step loop");
        assert!(!em_down.binary_sha256.is_empty());
        let jit_down = NativeJitModule::from_artifact(&em_down.artifact).expect("jit map");
        unsafe {
            let sum_down: extern "C" fn() -> i64 = jit_down.get_fn("sum_down").expect("symbol sum_down");
            assert_eq!(sum_down(), 12, "JIT parity: 6 + 4 + 2 must equal 12");
        }

        // Constant-folded trip expression `0..(4 * 4)`: 16 iterations summing 0..15 = 120.
        let f_fold = PolyFunction {
            name: "sum_fold".into(),
            source_lang: SourceLang::C,
            params: vec![],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "acc".into(), ty: Some(PolyType::I64), init: Expr::IntLit { value: 0 } },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::BinOp {
                        op: BinOp::Mul,
                        lhs: Box::new(Expr::IntLit { value: 4 }),
                        rhs: Box::new(Expr::IntLit { value: 4 }),
                    },
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "acc".into(),
                        value: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Var { name: "acc".into() }),
                            rhs: Box::new(Expr::Var { name: "i".into() }),
                        },
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "acc".into() }) },
            ],
        };
        let pm_fold = PolyModule { name: "m_fold".into(), functions: vec![f_fold], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_fold, rep_fold) =
            lower_poly_to_metal(&pm_fold, TargetArch::X86_64, None).expect("folded-trip ForRange must lower");
        assert!(rep_fold.passed, "verify_module_strict failed on folded-trip loop: {:?}", rep_fold.diagnostics);
        verify_module_strict(&mm_fold, None, false).expect("verify_module_strict on folded-trip loop");
        let em_fold = emit_metal_x86_64(&mm_fold, None).expect("emit_metal_x86_64 on folded-trip loop");
        let jit_fold = NativeJitModule::from_artifact(&em_fold.artifact).expect("jit map");
        unsafe {
            let sum_fold: extern "C" fn() -> i64 = jit_fold.get_fn("sum_fold").expect("symbol sum_fold");
            assert_eq!(sum_fold(), 120, "JIT parity: 0+1+...+15 must equal 120");
        }

        // Overflowing constant step must fail closed, never wrap into a runaway unroll.
        let f_ovf = PolyFunction {
            name: "sum_ovf".into(),
            source_lang: SourceLang::C,
            params: vec![],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "s".into(), ty: Some(PolyType::I64), init: Expr::IntLit { value: 0 } },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    // Add(i64::MAX, 1) folds to None -> non-constant step -> fail closed.
                    end: Expr::IntLit { value: 8 },
                    step: Some(Expr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(Expr::IntLit { value: i64::MAX }),
                        rhs: Box::new(Expr::IntLit { value: 1 }),
                    }),
                    body: vec![Stmt::Assign { name: "s".into(), value: Expr::Var { name: "s".into() } }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "s".into() }) },
            ],
        };
        let pm_ovf = PolyModule { name: "m_ovf".into(), functions: vec![f_ovf], externs: vec![], structs: vec![], enums: vec![] };
        assert!(
            lower_poly_to_metal(&pm_ovf, TargetArch::X86_64, None).is_err(),
            "overflowing constant step must fail closed (no wraparound unroll)"
        );
    }

    #[test]
    fn test_nested_counted_loop_depth_guard_fails_closed() {
        // The x86-64 emitter uses callee-saved registers (rbx, r12..r15) for the
        // loop iv and carries. Beyond MAX_NESTED_COUNTED_LOOPS the TEMP_GP_POOL
        // scratch registers are exhausted and the emitter fails closed.
        //
        // 4 nested dynamic ForRange loops (each with a variable bound) produce
        // 4 nested CountedLoop nodes. This must lower successfully.
        let f_4 = PolyFunction {
            name: "nested4".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("n", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "s".into(), ty: Some(PolyType::I64), init: Expr::IntLit { value: 0 } },
                Stmt::ForRange { var: "i".into(), start: Expr::IntLit { value: 0 }, end: Expr::Var { name: "n".into() }, step: None, body: vec![
                    Stmt::ForRange { var: "j".into(), start: Expr::IntLit { value: 0 }, end: Expr::Var { name: "n".into() }, step: None, body: vec![
                        Stmt::ForRange { var: "k".into(), start: Expr::IntLit { value: 0 }, end: Expr::Var { name: "n".into() }, step: None, body: vec![
                            Stmt::ForRange { var: "l".into(), start: Expr::IntLit { value: 0 }, end: Expr::Var { name: "n".into() }, step: None, body: vec![
                                Stmt::Assign { name: "s".into(), value: Expr::Var { name: "s".into() } },
                            ]},
                        ]},
                    ]},
                ]},
                Stmt::Return { value: Some(Expr::Var { name: "s".into() }) },
            ],
        };
        let pm_4 = PolyModule { name: "m_n4".into(), functions: vec![f_4], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_4, _) = lower_poly_to_metal(&pm_4, TargetArch::X86_64, None)
            .expect("4 nested dynamic ForRange loops must lower (depth == MAX_NESTED_COUNTED_LOOPS)");
        // Confirm the CountedLoop nodes are present.
        let has_loop = mm_4.kernels[0].body.iter().any(|n| matches!(n.op, MetalOp::CountedLoop { .. }));
        assert!(has_loop, "expected at least one CountedLoop in the 4-deep body");

        // 5 nested dynamic ForRange loops exceed the depth guard and must fail closed.
        let f_5 = PolyFunction {
            name: "nested5".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("n", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "s".into(), ty: Some(PolyType::I64), init: Expr::IntLit { value: 0 } },
                Stmt::ForRange { var: "i".into(), start: Expr::IntLit { value: 0 }, end: Expr::Var { name: "n".into() }, step: None, body: vec![
                    Stmt::ForRange { var: "j".into(), start: Expr::IntLit { value: 0 }, end: Expr::Var { name: "n".into() }, step: None, body: vec![
                        Stmt::ForRange { var: "k".into(), start: Expr::IntLit { value: 0 }, end: Expr::Var { name: "n".into() }, step: None, body: vec![
                            Stmt::ForRange { var: "l".into(), start: Expr::IntLit { value: 0 }, end: Expr::Var { name: "n".into() }, step: None, body: vec![
                                Stmt::ForRange { var: "m".into(), start: Expr::IntLit { value: 0 }, end: Expr::Var { name: "n".into() }, step: None, body: vec![
                                    Stmt::Assign { name: "s".into(), value: Expr::Var { name: "s".into() } },
                                ]},
                            ]},
                        ]},
                    ]},
                ]},
                Stmt::Return { value: Some(Expr::Var { name: "s".into() }) },
            ],
        };
        let pm_5 = PolyModule { name: "m_n5".into(), functions: vec![f_5], externs: vec![], structs: vec![], enums: vec![] };
        assert!(
            lower_poly_to_metal(&pm_5, TargetArch::X86_64, None).is_err(),
            "5 nested dynamic ForRange loops must fail closed (depth > MAX_NESTED_COUNTED_LOOPS)"
        );
    }

    #[test]
    fn test_nested_if_select_merge_branchless_on_both_targets() {
        use crate::emit::emit_metal_x86_64;
        use axon_polyglot::NativeJitModule;

        // 3-way clamp: `if x < lo { r = lo } else if x > hi { r = hi } else { r = x }`.
        // The `elif` nests a `Stmt::If` inside the outer `else_body`; the recursive
        // pure-branch scan must merge BOTH levels into pure `MetalOp::Select`.
        let f_clamp = PolyFunction {
            name: "clamp3".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("x", PolyType::I64),
                Param::new("lo", PolyType::I64),
                Param::new("hi", PolyType::I64),
            ],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "r".into(), ty: Some(PolyType::I64), init: Expr::IntLit { value: 0 } },
                Stmt::If {
                    cond: Expr::BinOp {
                        op: BinOp::Lt,
                        lhs: Box::new(Expr::Var { name: "x".into() }),
                        rhs: Box::new(Expr::Var { name: "lo".into() }),
                    },
                    then_body: vec![Stmt::Assign { name: "r".into(), value: Expr::Var { name: "lo".into() } }],
                    else_body: vec![Stmt::If {
                        cond: Expr::BinOp {
                            op: BinOp::Gt,
                            lhs: Box::new(Expr::Var { name: "x".into() }),
                            rhs: Box::new(Expr::Var { name: "hi".into() }),
                        },
                        then_body: vec![Stmt::Assign { name: "r".into(), value: Expr::Var { name: "hi".into() } }],
                        else_body: vec![Stmt::Assign { name: "r".into(), value: Expr::Var { name: "x".into() } }],
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "r".into() }) },
            ],
        };

        // 3-way signum: `if x > 0 { r = 1 } else if x < 0 { r = -1 } else { r = 0 }`.
        let neg1 = Expr::unary(UnaryOp::Neg, Expr::IntLit { value: 1 });
        let f_sign = PolyFunction {
            name: "sign3".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("x", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "r".into(), ty: Some(PolyType::I64), init: Expr::IntLit { value: 0 } },
                Stmt::If {
                    cond: Expr::BinOp {
                        op: BinOp::Gt,
                        lhs: Box::new(Expr::Var { name: "x".into() }),
                        rhs: Box::new(Expr::IntLit { value: 0 }),
                    },
                    then_body: vec![Stmt::Assign { name: "r".into(), value: Expr::IntLit { value: 1 } }],
                    else_body: vec![Stmt::If {
                        cond: Expr::BinOp {
                            op: BinOp::Lt,
                            lhs: Box::new(Expr::Var { name: "x".into() }),
                            rhs: Box::new(Expr::IntLit { value: 0 }),
                        },
                        then_body: vec![Stmt::Assign { name: "r".into(), value: neg1.clone() }],
                        else_body: vec![Stmt::Assign { name: "r".into(), value: Expr::IntLit { value: 0 } }],
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "r".into() }) },
            ],
        };

        for (f, pm_name, expects_clamp) in [
            (f_clamp.clone(), "m_clamp", true),
            (f_sign.clone(), "m_sign", false),
        ] {
            let pm = PolyModule { name: pm_name.into(), functions: vec![f], externs: vec![], structs: vec![], enums: vec![] };

            // Both X86_64 and Sm120 must lower completely branchlessly.
            for target in [TargetArch::X86_64, TargetArch::Sm120] {
                let (mm, _) = lower_poly_to_metal(&pm, target, None)
                    .unwrap_or_else(|e| panic!("{pm_name} must lower on {target:?}: {e}"));
                assert!(
                    mm.kernels[0].body.iter().all(|n| !matches!(
                        n.op,
                        MetalOp::If { .. } | MetalOp::Mask { .. }
                    )),
                    "{pm_name} on {target:?} must emit NO MetalOp::If/Mask (branchless Select merge only)"
                );
                assert!(
                    mm.kernels[0].body.iter().any(|n| matches!(n.op, MetalOp::Select { .. })),
                    "{pm_name} on {target:?} must merge via MetalOp::Select"
                );
            }

            // X86_64: strict verification + machine-code emission + JIT parity.
            let (mm_x, rep_x) = lower_poly_to_metal(&pm, TargetArch::X86_64, None)
                .expect("nested-if must lower on X86_64");
            assert!(rep_x.passed, "verify_module_strict failed for {pm_name}: {:?}", rep_x.diagnostics);
            let em = emit_metal_x86_64(&mm_x, None).expect("emit_metal_x86_64 on nested-if module");
            assert!(!em.binary_sha256.is_empty());
            let jit = NativeJitModule::from_artifact(&em.artifact).expect("jit map");

            if expects_clamp {
                unsafe {
                    let clamp3: extern "C" fn(i64, i64, i64) -> i64 =
                        jit.get_fn("clamp3").expect("symbol clamp3");
                    // clamp(x, lo, hi) semantics for x below / inside / above the range.
                    assert_eq!(clamp3(1, 5, 9), 5, "clamp(1, 5, 9) == 5");
                    assert_eq!(clamp3(7, 5, 9), 7, "clamp(7, 5, 9) == 7");
                    assert_eq!(clamp3(11, 5, 9), 9, "clamp(11, 5, 9) == 9");
                    assert_eq!(clamp3(5, 5, 9), 5, "clamp(5, 5, 9) == 5 (boundary)");
                    assert_eq!(clamp3(9, 5, 9), 9, "clamp(9, 5, 9) == 9 (boundary)");
                }
            } else {
                unsafe {
                    let sign3: extern "C" fn(i64) -> i64 = jit.get_fn("sign3").expect("symbol sign3");
                    assert_eq!(sign3(42), 1, "sign(42) == 1");
                    assert_eq!(sign3(-42), -1, "sign(-42) == -1");
                    assert_eq!(sign3(0), 0, "sign(0) == 0");
                }
            }
        }
    }

    #[test]
    fn test_nested_if_fail_closed_on_side_effects_and_depth() {
        // (d1) A side-effecting `IndexAssign` (lowered store) inside a nested `If`
        // branch must fail closed: `nodes_are_speculation_safe` rejects `Store`, the
        // speculative Select merge rolls back `seq`/`env`, and the fallback structured
        // path rejects the outer mutation — the whole lowering errors.
        let f_store = PolyFunction {
            name: "nested_store".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("arr", PolyType::PtrI64),
                Param::new("a", PolyType::I64),
                Param::new("b", PolyType::I64),
            ],
            ret_type: PolyType::I64,
            noalias: true,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "r".into(), ty: Some(PolyType::I64), init: Expr::IntLit { value: 0 } },
                Stmt::If {
                    cond: Expr::BinOp {
                        op: BinOp::Gt,
                        lhs: Box::new(Expr::Var { name: "a".into() }),
                        rhs: Box::new(Expr::Var { name: "b".into() }),
                    },
                    then_body: vec![Stmt::Assign { name: "r".into(), value: Expr::Var { name: "a".into() } }],
                    else_body: vec![Stmt::If {
                        cond: Expr::BinOp {
                            op: BinOp::Lt,
                            lhs: Box::new(Expr::Var { name: "a".into() }),
                            rhs: Box::new(Expr::Var { name: "b".into() }),
                        },
                        then_body: vec![Stmt::Assign { name: "r".into(), value: Expr::Var { name: "b".into() } }],
                        // Side-effecting store into the outer array: never speculation-safe.
                        else_body: vec![Stmt::IndexAssign {
                            array: "arr".into(),
                            index: Expr::IntLit { value: 0 },
                            value: Expr::Var { name: "r".into() },
                        }],
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "r".into() }) },
            ],
        };
        let pm_store = PolyModule { name: "m_store".into(), functions: vec![f_store], externs: vec![], structs: vec![], enums: vec![] };
        assert!(
            lower_poly_to_metal(&pm_store, TargetArch::X86_64, None).is_err(),
            "side-effecting IndexAssign in a nested If branch must fail closed"
        );

        // (d2) An `if / else if / else` chain nested deeper than MAX_SELECT_BRANCH_DEPTH
        // must fail closed (the fallback structured path rejects outer mutations).
        // Build: if x > 0 { r = 1 } else { <chain of depth MAX_SELECT_BRANCH_DEPTH + 1> }
        // The innermost arm ends with a pure assign; every level mutates outer `r`, so a
        // depth-exceeding chain can never merge and must error.
        let mut inner = vec![Stmt::Assign { name: "r".into(), value: Expr::IntLit { value: 7 } }];
        for k in 0..(MAX_SELECT_BRANCH_DEPTH + 1) {
            inner = vec![Stmt::If {
                cond: Expr::BinOp {
                    op: BinOp::Gt,
                    lhs: Box::new(Expr::Var { name: "x".into() }),
                    rhs: Box::new(Expr::IntLit { value: k as i64 }),
                },
                then_body: vec![Stmt::Assign { name: "r".into(), value: Expr::IntLit { value: k as i64 + 1 } }],
                else_body: inner,
            }];
        }
        let f_deep = PolyFunction {
            name: "deep_chain".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("x", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "r".into(), ty: Some(PolyType::I64), init: Expr::IntLit { value: 0 } },
                Stmt::If {
                    cond: Expr::BinOp {
                        op: BinOp::Gt,
                        lhs: Box::new(Expr::Var { name: "x".into() }),
                        rhs: Box::new(Expr::IntLit { value: 0 }),
                    },
                    then_body: vec![Stmt::Assign { name: "r".into(), value: Expr::IntLit { value: 1 } }],
                    else_body: inner,
                },
                Stmt::Return { value: Some(Expr::Var { name: "r".into() }) },
            ],
        };
        let pm_deep = PolyModule { name: "m_deep".into(), functions: vec![f_deep], externs: vec![], structs: vec![], enums: vec![] };
        assert!(
            lower_poly_to_metal(&pm_deep, TargetArch::X86_64, None).is_err(),
            "if-chain nested deeper than {MAX_SELECT_BRANCH_DEPTH} must fail closed"
        );
    }

    // ---- Integer strength-reduction & algebraic identity tests ----

    /// Helper: lower a single-expression function, return the MetalModule.
    fn lower_single_fn(name: &str, body_expr: Expr) -> MetalModule {
        let f = PolyFunction {
            name: name.into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("x", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::Assign { name: "r".into(), value: body_expr },
                Stmt::Return { value: Some(Expr::Var { name: "r".into() }) },
            ],
        };
        let pm = PolyModule { name: format!("m_{}", name), functions: vec![f], externs: vec![], structs: vec![], enums: vec![] };
        let (mm, _rep) = lower_poly_to_metal(&pm, TargetArch::X86_64, None)
            .expect("lower_single_fn must succeed");
        mm
    }

    /// Count nodes matching a predicate.
    fn count_nodes(mm: &MetalModule, pred: &dyn Fn(&MetalOp) -> bool) -> usize {
        mm.kernels.iter()
            .flat_map(|k| &k.body)
            .filter(|n| pred(&n.op))
            .count()
    }

    #[test]
    fn test_strength_reduction_pow2_mul_to_shl() {
        use crate::emit::emit_metal_x86_64;
        use crate::verify::verify_module_strict;

        // x * 8 -> Shl { shift: 3 }
        let mm = lower_single_fn("mul8", Expr::BinOp {
            op: BinOp::Mul,
            lhs: Box::new(Expr::Var { name: "x".into() }),
            rhs: Box::new(Expr::IntLit { value: 8 }),
        });
        assert_eq!(count_nodes(&mm, &|op| matches!(op, MetalOp::Mul { .. })), 0, "x*8 must not emit Mul");
        assert!(count_nodes(&mm, &|op| matches!(op, MetalOp::Shl { shift: 3, .. })) >= 1, "x*8 must emit Shl(3)");
        verify_module_strict(&mm, None, false).expect("verify x*8");
        emit_metal_x86_64(&mm, None).expect("emit x*8");

        // 16 * x -> Shl { shift: 4 }
        let mm2 = lower_single_fn("mul16", Expr::BinOp {
            op: BinOp::Mul,
            lhs: Box::new(Expr::IntLit { value: 16 }),
            rhs: Box::new(Expr::Var { name: "x".into() }),
        });
        assert_eq!(count_nodes(&mm2, &|op| matches!(op, MetalOp::Mul { .. })), 0, "16*x must not emit Mul");
        assert!(count_nodes(&mm2, &|op| matches!(op, MetalOp::Shl { shift: 4, .. })) >= 1, "16*x must emit Shl(4)");
        verify_module_strict(&mm2, None, false).expect("verify 16*x");
        emit_metal_x86_64(&mm2, None).expect("emit 16*x");
    }

    #[test]
    fn test_strength_reduction_identity_elision() {
        // x * 1 -> no Mul, no Shl, just the variable
        let mm = lower_single_fn("mul1", Expr::BinOp {
            op: BinOp::Mul,
            lhs: Box::new(Expr::Var { name: "x".into() }),
            rhs: Box::new(Expr::IntLit { value: 1 }),
        });
        assert_eq!(count_nodes(&mm, &|op| matches!(op, MetalOp::Mul { .. })), 0, "x*1 must not emit Mul");

        // x + 0 -> no Add
        let mm2 = lower_single_fn("add0", Expr::BinOp {
            op: BinOp::Add,
            lhs: Box::new(Expr::Var { name: "x".into() }),
            rhs: Box::new(Expr::IntLit { value: 0 }),
        });
        assert_eq!(count_nodes(&mm2, &|op| matches!(op, MetalOp::Add { .. })), 0, "x+0 must not emit Add");

        // 0 + x -> no Add
        let mm3 = lower_single_fn("add0r", Expr::BinOp {
            op: BinOp::Add,
            lhs: Box::new(Expr::IntLit { value: 0 }),
            rhs: Box::new(Expr::Var { name: "x".into() }),
        });
        assert_eq!(count_nodes(&mm3, &|op| matches!(op, MetalOp::Add { .. })), 0, "0+x must not emit Add");

        // x - 0 -> no Sub
        let mm4 = lower_single_fn("sub0", Expr::BinOp {
            op: BinOp::Sub,
            lhs: Box::new(Expr::Var { name: "x".into() }),
            rhs: Box::new(Expr::IntLit { value: 0 }),
        });
        assert_eq!(count_nodes(&mm4, &|op| matches!(op, MetalOp::Sub { .. })), 0, "x-0 must not emit Sub");

        // x | 0 -> no BitOr
        let mm5 = lower_single_fn("or0", Expr::BinOp {
            op: BinOp::BitOr,
            lhs: Box::new(Expr::Var { name: "x".into() }),
            rhs: Box::new(Expr::IntLit { value: 0 }),
        });
        assert_eq!(count_nodes(&mm5, &|op| matches!(op, MetalOp::BitOr { .. })), 0, "x|0 must not emit BitOr");

        // x ^ 0 -> no BitXor
        let mm6 = lower_single_fn("xor0", Expr::BinOp {
            op: BinOp::BitXor,
            lhs: Box::new(Expr::Var { name: "x".into() }),
            rhs: Box::new(Expr::IntLit { value: 0 }),
        });
        assert_eq!(count_nodes(&mm6, &|op| matches!(op, MetalOp::BitXor { .. })), 0, "x^0 must not emit BitXor");
    }

    #[test]
    fn test_strength_reduction_const_fold() {
        // (3 + 5) * 2 -> single IntConst { value: 16 }
        let expr = Expr::BinOp {
            op: BinOp::Mul,
            lhs: Box::new(Expr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(Expr::IntLit { value: 3 }),
                rhs: Box::new(Expr::IntLit { value: 5 }),
            }),
            rhs: Box::new(Expr::IntLit { value: 2 }),
        };
        let mm = lower_single_fn("fold16", expr);
        // The result should be a single IntConst(16) with no Add/Mul nodes
        assert_eq!(count_nodes(&mm, &|op| matches!(op, MetalOp::Add { .. })), 0, "(3+5)*2 must not emit Add");
        assert_eq!(count_nodes(&mm, &|op| matches!(op, MetalOp::Mul { .. })), 0, "(3+5)*2 must not emit Mul");
        assert!(count_nodes(&mm, &|op| matches!(op, MetalOp::IntConst { value: 16 })) >= 1, "must emit IntConst(16)");
    }

    #[test]
    fn test_strength_reduction_non_pow2_and_negative_keep_mul() {
        // x * 6 (non-power-of-2) must still emit Mul
        let mm = lower_single_fn("mul6", Expr::BinOp {
            op: BinOp::Mul,
            lhs: Box::new(Expr::Var { name: "x".into() }),
            rhs: Box::new(Expr::IntLit { value: 6 }),
        });
        assert!(count_nodes(&mm, &|op| matches!(op, MetalOp::Mul { .. })) >= 1, "x*6 must emit Mul");
        assert_eq!(count_nodes(&mm, &|op| matches!(op, MetalOp::Shl { .. })), 0, "x*6 must not emit Shl");

        // x * -8 (negative, not a power-of-2 via is_power_of_two on i64 cast)
        let neg8 = Expr::UnaryOp { op: UnaryOp::Neg, expr: Box::new(Expr::IntLit { value: 8 }) };
        let mm2 = lower_single_fn("mulneg8", Expr::BinOp {
            op: BinOp::Mul,
            lhs: Box::new(Expr::Var { name: "x".into() }),
            rhs: Box::new(neg8),
        });
        assert!(count_nodes(&mm2, &|op| matches!(op, MetalOp::Mul { .. })) >= 1, "x*(-8) must emit Mul");
        assert_eq!(count_nodes(&mm2, &|op| matches!(op, MetalOp::Shl { .. })), 0, "x*(-8) must not emit Shl");
    }

    #[test]
    fn test_strength_reduction_secret_and_float_and_bool_are_never_elided_or_shifted() {
        // `Secret`-tainted operand inside `LowerCtx`: `x | 0` and `x * 4` must NOT
        // elide BitOr or rewrite Mul -> Shl because `plain_int_scalar` rejects `Secret`.
        let mut ctx = LowerCtx {
            target: TargetArch::X86_64,
            seq: 0,
            env: HashMap::new(),
            pending_vs_tokens: Vec::new(),
            counted_loop_depth: 0,
            fast_math: false,
        };
        let sec_ty = MetalType::Secret(Box::new(MetalType::Scalar(ScalarType::I64)));
        ctx.env.insert("x".into(), ("p_x".into(), sec_ty.clone(), RegClass::Gp));
        let mut nodes_or = Vec::new();
        let (_, ty_or, _) = ctx.lower_expr(
            &Expr::BinOp {
                op: BinOp::BitOr,
                lhs: Box::new(Expr::Var { name: "x".into() }),
                rhs: Box::new(Expr::IntLit { value: 0 }),
            },
            &mut nodes_or,
        ).expect("Secret(x) | 0 must lower");
        assert!(matches!(ty_or, MetalType::Secret(_)), "Secret taint must be preserved");
        assert!(nodes_or.iter().any(|n| matches!(n.op, MetalOp::BitOr { .. })),
            "Secret(x) | 0 must keep the BitOr (taint must not be elided)");

        let mut nodes_mul = Vec::new();
        let (_, ty_mul, _) = ctx.lower_expr(
            &Expr::BinOp {
                op: BinOp::Mul,
                lhs: Box::new(Expr::Var { name: "x".into() }),
                rhs: Box::new(Expr::IntLit { value: 4 }),
            },
            &mut nodes_mul,
        ).expect("Secret(x) * 4 must lower");
        assert!(matches!(ty_mul, MetalType::Secret(_)), "Secret taint must be preserved");
        assert!(nodes_mul.iter().any(|n| matches!(n.op, MetalOp::Mul { .. })),
            "Secret(x) * 4 must keep the Mul (taint must not be strength-reduced)");
        assert!(!nodes_mul.iter().any(|n| matches!(n.op, MetalOp::Shl { .. })),
            "Secret(x) * 4 must not emit Shl");

        // Float operand with integer power-of-2 constant: `x * 4` enters the Shl probe
        // (`const_int(4) == Some(4)`), rejects `F64`, rolls back cleanly, and keeps Mul.
        ctx.env.insert("xf".into(), ("p_xf".into(), MetalType::Scalar(ScalarType::F64), RegClass::Xmm));
        let mut nodes_f64 = Vec::new();
        ctx.lower_expr(
            &Expr::BinOp {
                op: BinOp::Mul,
                lhs: Box::new(Expr::Var { name: "xf".into() }),
                rhs: Box::new(Expr::IntLit { value: 4 }),
            },
            &mut nodes_f64,
        ).expect("f64 * 4 lower_expr");
        assert!(!nodes_f64.iter().any(|n| matches!(n.op, MetalOp::Shl { .. })),
            "f64 * 4 must not emit Shl");
        assert!(nodes_f64.iter().any(|n| matches!(n.op, MetalOp::Mul { .. })),
            "f64 * 4 must keep the Mul (float path)");

        // Bool operand: `x * 4` on a declared Bool must NOT become Shl.
        ctx.env.insert("xb".into(), ("p_xb".into(), MetalType::Scalar(ScalarType::Bool), RegClass::Gp));
        let mut nodes_bool = Vec::new();
        ctx.lower_expr(
            &Expr::BinOp {
                op: BinOp::Mul,
                lhs: Box::new(Expr::Var { name: "xb".into() }),
                rhs: Box::new(Expr::IntLit { value: 4 }),
            },
            &mut nodes_bool,
        ).expect("bool * 4 lower_expr");
        assert!(!nodes_bool.iter().any(|n| matches!(n.op, MetalOp::Shl { .. })),
            "Bool * 4 must not emit Shl");
    }

    #[test]
    fn test_strength_reduction_i32_shift_bit_width_bound() {
        // On a 32-bit operand, `x * 2^k` with k >= 32 is NOT representable (x86-64
        // `shl r32, imm8` masks the count mod 32), so it must fail closed and keep the
        // generic Mul instead of silently wrapping the shift to 0.
        let mut ctx = LowerCtx {
            target: TargetArch::X86_64,
            seq: 0,
            env: HashMap::new(),
            pending_vs_tokens: Vec::new(),
            counted_loop_depth: 0,
            fast_math: false,
        };
        ctx.env.insert("x".into(), ("p_x".into(), MetalType::Scalar(ScalarType::I32), RegClass::Gp));
        let mut nodes_big = Vec::new();
        ctx.lower_expr(
            &Expr::BinOp {
                op: BinOp::Mul,
                lhs: Box::new(Expr::Var { name: "x".into() }),
                rhs: Box::new(Expr::IntLit { value: 1i64 << 32 }),
            },
            &mut nodes_big,
        ).expect("i32 * 2^32 lower_expr");
        assert!(!nodes_big.iter().any(|n| matches!(n.op, MetalOp::Shl { .. })),
            "I32 * 2^32 must not emit Shl (shift not representable at 32-bit width)");
        assert!(nodes_big.iter().any(|n| matches!(n.op, MetalOp::Mul { .. })),
            "I32 * 2^32 must keep the Mul (fail closed)");

        // In-range shift on I32 still rewrites cleanly and passes full V1-V15 verification!
        let f_ok = PolyFunction {
            name: "i32_mul4".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("x", PolyType::I32)],
            body: vec![Stmt::Return { value: Some(Expr::BinOp {
                op: BinOp::Mul,
                lhs: Box::new(Expr::Var { name: "x".into() }),
                rhs: Box::new(Expr::IntLit { value: 4 }),
            }) }],
            ret_type: PolyType::I32,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
        };
        let pm_ok = PolyModule { name: "i32_mul4".into(), functions: vec![f_ok], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_i32_ok, _rep) = lower_poly_to_metal(&pm_ok, TargetArch::X86_64, None).expect("i32 * 4 must lower & verify");
        assert!(count_nodes(&mm_i32_ok, &|op| matches!(op, MetalOp::Shl { shift: 2, .. })) >= 1,
            "I32 * 4 must emit Shl {{ shift: 2 }}");
        assert_eq!(count_nodes(&mm_i32_ok, &|op| matches!(op, MetalOp::Mul { .. })), 0,
            "I32 * 4 must not keep a Mul");
    }

    #[test]
    fn test_strength_reduction_single_lowering_no_duplicated_operands() {
        // Failed identity elision / Shl probe (float load `a[0] + 0` and `a[0] * 4`)
        // must leave NO duplicate Load nodes: the speculative probe truncates cleanly
        // and restores `seq` so the Load is emitted exactly once.
        let mut ctx = LowerCtx {
            target: TargetArch::X86_64,
            seq: 0,
            env: HashMap::new(),
            pending_vs_tokens: Vec::new(),
            counted_loop_depth: 0,
            fast_math: false,
        };
        ctx.env.insert(
            "a".into(),
            (
                "p_a".into(),
                MetalType::Ptr {
                    space: AddrSpace::Global,
                    elem: ScalarType::F64,
                    layout: None,
                    residency: None,
                    noalias: false,
                },
                RegClass::Gp,
            ),
        );
        let load_a0 = Expr::Index {
            base: Box::new(Expr::Var { name: "a".into() }),
            index: Box::new(Expr::IntLit { value: 0 }),
        };
        let mut nodes1 = Vec::new();
        ctx.lower_expr(
            &Expr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(load_a0.clone()),
                rhs: Box::new(Expr::IntLit { value: 0 }),
            },
            &mut nodes1,
        ).expect("f64 load + 0 lower_expr");
        let loads1 = nodes1.iter().filter(|n| matches!(n.op, MetalOp::Load { .. })).count();
        assert_eq!(loads1, 1, "failed elision must not duplicate the lowered Load operand");
        assert!(nodes1.iter().any(|n| matches!(n.op, MetalOp::Add { .. })),
            "f64 + 0 must keep the Add (float path)");

        let mut nodes2 = Vec::new();
        ctx.lower_expr(
            &Expr::BinOp {
                op: BinOp::Mul,
                lhs: Box::new(load_a0),
                rhs: Box::new(Expr::IntLit { value: 4 }),
            },
            &mut nodes2,
        ).expect("f64 load * 4 lower_expr");
        let loads2 = nodes2.iter().filter(|n| matches!(n.op, MetalOp::Load { .. })).count();
        assert_eq!(loads2, 1, "failed Shl probe must not duplicate the lowered Load operand");
        assert!(!nodes2.iter().any(|n| matches!(n.op, MetalOp::Shl { .. })),
            "f64 load * 4 must not emit Shl");
    }

    #[test]
    fn test_strength_reduction_shl_rewrites_emit_x86_64() {
        // x * 8 -> Shl { shift: 3 } must verify cleanly and emit x86-64 machine code.
        let mm = lower_single_fn("mul8_shl", Expr::BinOp {
            op: BinOp::Mul,
            lhs: Box::new(Expr::Var { name: "x".into() }),
            rhs: Box::new(Expr::IntLit { value: 8 }),
        });
        assert!(count_nodes(&mm, &|op| matches!(op, MetalOp::Shl { shift: 3, .. })) >= 1,
            "x * 8 must emit Shl {{ shift: 3 }}");
        verify_module_strict(&mm, None, false).expect("mul8_shl must verify");
        let em = crate::emit::emit_metal_x86_64(&mm, None).expect("must emit x86-64");
        assert!(!em.binary_sha256.is_empty());
    }

    // ---- Peephole: shift-by-0 elision ----

    #[test]
    fn test_peephole_shift_by_zero_elided() {
        // `x << 0`, `x >> 0`, `x >>> 0` on a plain integer scalar are identities:
        // they must emit zero shift nodes.
        let shift_ops = [BinOp::Shl, BinOp::Shr, BinOp::UShr];
        for (i, sop) in shift_ops.iter().enumerate() {
            let mm = lower_single_fn(&format!("shz{i}"), Expr::BinOp {
                op: sop.clone(),
                lhs: Box::new(Expr::Var { name: "x".into() }),
                rhs: Box::new(Expr::IntLit { value: 0 }),
            });
            assert_eq!(
                count_nodes(&mm, &|op| matches!(op, MetalOp::Shl { .. } | MetalOp::Sar { .. } | MetalOp::Shr { .. })),
                0,
                "{sop:?} by 0 must elide the shift node"
            );
            verify_module_strict(&mm, None, false)
                .expect("shift-by-0 elision must verify");
        }

        // A nonzero shift still emits its node (guard against over-elision).
        let mm_nz = lower_single_fn("sh_nz", Expr::BinOp {
            op: BinOp::Shl,
            lhs: Box::new(Expr::Var { name: "x".into() }),
            rhs: Box::new(Expr::IntLit { value: 2 }),
        });
        assert!(count_nodes(&mm_nz, &|op| matches!(op, MetalOp::Shl { shift: 2, .. })) >= 1,
            "x << 2 must still emit Shl");
    }

    #[test]
    fn test_peephole_shift_by_zero_keeps_secret_shift() {
        // `Secret(x) << 0` must retain the shift node so Secret taint/timing is
        // preserved (never silently declassify or strip the operation).
        let mut ctx = LowerCtx {
            target: TargetArch::X86_64,
            seq: 0,
            env: HashMap::new(),
            pending_vs_tokens: Vec::new(),
            counted_loop_depth: 0,
            fast_math: false,
        };
        let sec_ty = MetalType::Secret(Box::new(MetalType::Scalar(ScalarType::I64)));
        ctx.env.insert("x".into(), ("p_x".into(), sec_ty, RegClass::Gp));
        let mut nodes = Vec::new();
        let (_, ty, _) = ctx.lower_expr(
            &Expr::BinOp {
                op: BinOp::Shl,
                lhs: Box::new(Expr::Var { name: "x".into() }),
                rhs: Box::new(Expr::IntLit { value: 0 }),
            },
            &mut nodes,
        ).expect("Secret(x) << 0 must lower");
        assert!(matches!(ty, MetalType::Secret(_)), "Secret taint must be preserved");
        assert!(nodes.iter().any(|n| matches!(n.op, MetalOp::Shl { shift: 0, .. })),
            "Secret(x) << 0 must keep the Shl node (taint/timing preserved)");
    }

    // ---- Peephole: all-ones mask identity (x & -1) ----

    #[test]
    fn test_peephole_all_ones_mask_identity() {
        // `x & -1` and `-1 & x` are identities on plain integer scalars: zero
        // `BitAnd` nodes must be emitted.
        for (i, (lhs, rhs)) in [
            (
                Box::new(Expr::Var { name: "x".into() }),
                Box::new(Expr::UnaryOp { op: UnaryOp::Neg, expr: Box::new(Expr::IntLit { value: 1 }) }),
            ),
            (
                Box::new(Expr::UnaryOp { op: UnaryOp::Neg, expr: Box::new(Expr::IntLit { value: 1 }) }),
                Box::new(Expr::Var { name: "x".into() }),
            ),
        ]
        .iter()
        .enumerate()
        {
            let mm = lower_single_fn(&format!("andm1{i}"), Expr::BinOp {
                op: BinOp::BitAnd,
                lhs: lhs.clone(),
                rhs: rhs.clone(),
            });
            assert_eq!(
                count_nodes(&mm, &|op| matches!(op, MetalOp::BitAnd { .. })),
                0,
                "x & -1 / -1 & x must elide the BitAnd"
            );
            verify_module_strict(&mm, None, false)
                .expect("all-ones mask identity must verify");
        }

        // A non-identity mask still emits its node (guard against over-elision).
        let mm_nz = lower_single_fn("andm1_other", Expr::BinOp {
            op: BinOp::BitAnd,
            lhs: Box::new(Expr::Var { name: "x".into() }),
            rhs: Box::new(Expr::IntLit { value: 15 }),
        });
        assert!(count_nodes(&mm_nz, &|op| matches!(op, MetalOp::BitAnd { .. })) >= 1,
            "x & 15 must still emit BitAnd");
    }

    #[test]
    fn test_peephole_all_ones_mask_keeps_secret_mask() {
        // `Secret(x) & -1` must retain the `BitAnd` node: taint must not be elided.
        let mut ctx = LowerCtx {
            target: TargetArch::X86_64,
            seq: 0,
            env: HashMap::new(),
            pending_vs_tokens: Vec::new(),
            counted_loop_depth: 0,
            fast_math: false,
        };
        let sec_ty = MetalType::Secret(Box::new(MetalType::Scalar(ScalarType::I64)));
        ctx.env.insert("x".into(), ("p_x".into(), sec_ty, RegClass::Gp));
        let mut nodes = Vec::new();
        let (_, ty, _) = ctx.lower_expr(
            &Expr::BinOp {
                op: BinOp::BitAnd,
                lhs: Box::new(Expr::Var { name: "x".into() }),
                rhs: Box::new(Expr::UnaryOp { op: UnaryOp::Neg, expr: Box::new(Expr::IntLit { value: 1 }) }),
            },
            &mut nodes,
        ).expect("Secret(x) & -1 must lower");
        assert!(matches!(ty, MetalType::Secret(_)), "Secret taint must be preserved");
        assert!(nodes.iter().any(|n| matches!(n.op, MetalOp::BitAnd { .. })),
            "Secret(x) & -1 must keep the BitAnd (taint must not be elided)");
    }

    // ---- Peephole: constant-boolean Select folding ----

    #[test]
    fn test_peephole_const_bool_select_folds() {
        // `Select(BoolLit(true), x + 1, x * 7)` must lower ONLY the then branch:
        // zero `Select`, zero `Mul`, the `Add` survives.
        let mut ctx = LowerCtx {
            target: TargetArch::X86_64,
            seq: 0,
            env: HashMap::new(),
            pending_vs_tokens: Vec::new(),
            counted_loop_depth: 0,
            fast_math: false,
        };
        ctx.env.insert("x".into(), ("p_x".into(), MetalType::Scalar(ScalarType::I64), RegClass::Gp));
        let mut nodes_t = Vec::new();
        ctx.lower_expr(
            &Expr::Select {
                cond: Box::new(Expr::BoolLit { value: true }),
                then_expr: Box::new(Expr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(Expr::Var { name: "x".into() }),
                    rhs: Box::new(Expr::IntLit { value: 1 }),
                }),
                else_expr: Box::new(Expr::BinOp {
                    op: BinOp::Mul,
                    lhs: Box::new(Expr::Var { name: "x".into() }),
                    rhs: Box::new(Expr::IntLit { value: 7 }),
                }),
            },
            &mut nodes_t,
        ).expect("Select(true, ...) must lower");
        assert!(!nodes_t.iter().any(|n| matches!(n.op, MetalOp::Select { .. })),
            "Select(true, ..) must not emit MetalOp::Select");
        assert!(!nodes_t.iter().any(|n| matches!(n.op, MetalOp::Mul { .. })),
            "Select(true, ..) must not lower the else branch (zero Mul)");
        assert!(nodes_t.iter().any(|n| matches!(n.op, MetalOp::Add { .. })),
            "Select(true, ..) must lower the then branch (Add)");

        // `Select(BoolLit(false), x + 1, x * 7)` must lower ONLY the else branch:
        // zero `Select`, zero `Add`, the `Mul` survives.
        let mut nodes_f = Vec::new();
        ctx.lower_expr(
            &Expr::Select {
                cond: Box::new(Expr::BoolLit { value: false }),
                then_expr: Box::new(Expr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(Expr::Var { name: "x".into() }),
                    rhs: Box::new(Expr::IntLit { value: 1 }),
                }),
                else_expr: Box::new(Expr::BinOp {
                    op: BinOp::Mul,
                    lhs: Box::new(Expr::Var { name: "x".into() }),
                    rhs: Box::new(Expr::IntLit { value: 7 }),
                }),
            },
            &mut nodes_f,
        ).expect("Select(false, ...) must lower");
        assert!(!nodes_f.iter().any(|n| matches!(n.op, MetalOp::Select { .. })),
            "Select(false, ..) must not emit MetalOp::Select");
        assert!(!nodes_f.iter().any(|n| matches!(n.op, MetalOp::Add { .. })),
            "Select(false, ..) must not lower the then branch (zero Add)");
        assert!(nodes_f.iter().any(|n| matches!(n.op, MetalOp::Mul { .. })),
            "Select(false, ..) must lower the else branch (Mul)");
    }

    #[test]
    fn test_f64_unary_neg_lowers_and_emits_x86_64() {
        use crate::emit::emit_metal_x86_64;
        use crate::verify::verify_module_strict;
        use axon_polyglot::{Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt, UnaryOp};

        // `fn neg_f64(x: f64) -> f64 { return -x; }` -> FloatConst(-0.0) + Sub
        let f_neg = PolyFunction {
            name: "neg_f64".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("x", PolyType::F64)],
            ret_type: PolyType::F64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::UnaryOp {
                    op: UnaryOp::Neg,
                    expr: Box::new(Expr::Var { name: "x".into() }),
                }),
            }],
        };
        let m_neg = PolyModule {
            name: "m_neg_f64".into(),
            functions: vec![f_neg],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm_neg, _) = lower_poly_to_metal(&m_neg, TargetArch::X86_64, None)
            .expect("F64 UnaryOp::Neg must lower");
        // Must lower to exactly FloatConst(-0.0) + Sub, with the const in Xmm.
        let fc: Vec<f64> = mm_neg.kernels[0].body.iter().filter_map(|n| match &n.op {
            MetalOp::FloatConst { value } => Some(*value),
            _ => None,
        }).collect();
        assert_eq!(fc, vec![-0.0], "F64 Neg must emit exactly one FloatConst(-0.0)");
        let sub_node = mm_neg.kernels[0].body.iter().find(|n| matches!(n.op, MetalOp::Sub { .. }));
        assert!(sub_node.is_some(), "F64 Neg must emit a Sub");
        assert!(matches!(
            sub_node.unwrap().ty,
            Some(MetalType::Scalar(ScalarType::F64))
        ), "the Sub must keep F64 type");
        let fc_node = mm_neg.kernels[0].body.iter().find(|n| matches!(n.op, MetalOp::FloatConst { .. })).unwrap();
        assert!(matches!(fc_node.class, Some(RegClass::Xmm)), "FloatConst(-0.0) must live in Xmm on x86_64");
        // IEEE-754 NaN-safe verification + direct x86_64 machine-code emit.
        assert!(verify_module_strict(&mm_neg, None, false).is_ok(), "F64 Neg module must verify strict");
        let em = emit_metal_x86_64(&mm_neg, None).expect("emit_metal_x86_64 must succeed for F64 Neg");
        assert!(!em.binary_sha256.is_empty());

        // `UnaryOp::Not` / `UnaryOp::BitNot` on F64 must still fail closed.
        for op in [UnaryOp::Not, UnaryOp::BitNot] {
            let f_bad = PolyFunction {
                name: "bad_f64_unary".into(),
                source_lang: SourceLang::C,
                params: vec![Param::new("x", PolyType::F64)],
                ret_type: PolyType::I64,
                noalias: false,
                pure: true,
                fast_math: false,
                gpu_kernel: false,
                body: vec![Stmt::Return {
                    value: Some(Expr::unary(op, Expr::Var { name: "x".into() })),
                }],
            };
            let m_bad = PolyModule {
                name: "m_bad_f64_unary".into(),
                functions: vec![f_bad],
                externs: vec![],
                structs: vec![],
                enums: vec![],
            };
            assert!(
                lower_poly_to_metal(&m_bad, TargetArch::X86_64, None).is_err(),
                "{op:?} on F64 must fail closed"
            );
        }
    }

    #[test]
    fn test_f64_abs_and_clamp_select_merge_lower_and_emit_x86_64() {
        use crate::emit::emit_metal_x86_64;
        use crate::verify::verify_module_strict;
        use axon_polyglot::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt, UnaryOp};

        // 1. `abs_f64(x)`: `if x < 0.0 { r = -x; } else { r = x; }` -> branchless Select.
        let f_abs = PolyFunction {
            name: "abs_f64".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("x", PolyType::F64)],
            ret_type: PolyType::F64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "r".into(), ty: Some(PolyType::F64), init: Expr::FloatLit { value: 0.0 } },
                Stmt::If {
                    cond: Expr::BinOp {
                        op: BinOp::Lt,
                        lhs: Box::new(Expr::Var { name: "x".into() }),
                        rhs: Box::new(Expr::FloatLit { value: 0.0 }),
                    },
                    then_body: vec![Stmt::Assign {
                        name: "r".into(),
                        value: Expr::UnaryOp {
                            op: UnaryOp::Neg,
                            expr: Box::new(Expr::Var { name: "x".into() }),
                        },
                    }],
                    else_body: vec![Stmt::Assign {
                        name: "r".into(),
                        value: Expr::Var { name: "x".into() },
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "r".into() }) },
            ],
        };
        let m_abs = PolyModule {
            name: "m_abs_f64".into(),
            functions: vec![f_abs],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm_abs, _) = lower_poly_to_metal(&m_abs, TargetArch::X86_64, None)
            .expect("abs_f64 must lower via F64 Select merge");
        let body = &mm_abs.kernels[0].body;
        assert!(body.iter().any(|n| matches!(n.op, MetalOp::Select { .. })),
            "abs_f64 must merge into a branchless MetalOp::Select");
        assert!(!body.iter().any(|n| matches!(n.op, MetalOp::If { .. } | MetalOp::Mask { .. })),
            "abs_f64 Select merge must emit zero MetalOp::If/Mask");
        assert!(verify_module_strict(&mm_abs, None, false).is_ok(), "abs_f64 must verify strict");
        let em_abs = emit_metal_x86_64(&mm_abs, None).expect("emit_metal_x86_64 must succeed for abs_f64");
        assert!(!em_abs.binary_sha256.is_empty());

        // 2. 3-way `clamp_f64(x, lo, hi)`:
        //    `if x < lo { r = lo; } else if x > hi { r = hi; } else { r = x; }`
        //    -> nested pure Select merge (depth-1 inner If), zero If/Mask.
        let f_clamp = PolyFunction {
            name: "clamp_f64".into(),
            source_lang: SourceLang::Python,
            params: vec![
                Param::new("x", PolyType::F64),
                Param::new("lo", PolyType::F64),
                Param::new("hi", PolyType::F64),
            ],
            ret_type: PolyType::F64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "r".into(), ty: Some(PolyType::F64), init: Expr::Var { name: "x".into() } },
                Stmt::If {
                    cond: Expr::BinOp {
                        op: BinOp::Lt,
                        lhs: Box::new(Expr::Var { name: "x".into() }),
                        rhs: Box::new(Expr::Var { name: "lo".into() }),
                    },
                    then_body: vec![Stmt::Assign {
                        name: "r".into(),
                        value: Expr::Var { name: "lo".into() },
                    }],
                    else_body: vec![Stmt::If {
                        cond: Expr::BinOp {
                            op: BinOp::Gt,
                            lhs: Box::new(Expr::Var { name: "x".into() }),
                            rhs: Box::new(Expr::Var { name: "hi".into() }),
                        },
                        then_body: vec![Stmt::Assign {
                            name: "r".into(),
                            value: Expr::Var { name: "hi".into() },
                        }],
                        else_body: vec![Stmt::Assign {
                            name: "r".into(),
                            value: Expr::Var { name: "x".into() },
                        }],
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "r".into() }) },
            ],
        };
        let m_clamp = PolyModule {
            name: "m_clamp_f64".into(),
            functions: vec![f_clamp],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm_clamp, _) = lower_poly_to_metal(&m_clamp, TargetArch::X86_64, None)
            .expect("clamp_f64 must lower via nested F64 Select merge");
        let body = &mm_clamp.kernels[0].body;
        let sel_count = body.iter().filter(|n| matches!(n.op, MetalOp::Select { .. })).count();
        assert_eq!(sel_count, 2, "clamp_f64 must lower to exactly 2 Select merges (outer + inner)");
        assert!(!body.iter().any(|n| matches!(n.op, MetalOp::If { .. } | MetalOp::Mask { .. })),
            "clamp_f64 Select merge must emit zero MetalOp::If/Mask");
        // Every Select arm must be F64-typed (no silent int/float downgrade).
        for n in body {
            if matches!(n.op, MetalOp::Select { .. }) {
                assert!(matches!(n.ty, Some(MetalType::Scalar(ScalarType::F64))),
                    "clamp_f64 Select arms must be F64-typed");
            }
        }
        assert!(verify_module_strict(&mm_clamp, None, false).is_ok(), "clamp_f64 must verify strict");
        let em_clamp = emit_metal_x86_64(&mm_clamp, None).expect("emit_metal_x86_64 must succeed for clamp_f64");
        assert!(!em_clamp.binary_sha256.is_empty());
    }

    #[test]
    fn test_pure_math_call_lowering_sqrt_fma_min_max_and_fail_closed() {
        use crate::emit::emit_metal_x86_64;
        use crate::verify::verify_module_strict;
        use axon_polyglot::{Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt};

        // 1. sqrt(fma(x, y, z)) lowers to MetalOp::Fma + MetalOp::Sqrt and emits x86_64 cleanly.
        let f_hyp = PolyFunction {
            name: "sqrt_fma".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("x", PolyType::F64),
                Param::new("y", PolyType::F64),
                Param::new("z", PolyType::F64),
            ],
            ret_type: PolyType::F64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::Call {
                    callee: "sqrt".into(),
                    args: vec![Expr::Call {
                        callee: "fma".into(),
                        args: vec![
                            Expr::Var { name: "x".into() },
                            Expr::Var { name: "y".into() },
                            Expr::Var { name: "z".into() },
                        ],
                    }],
                }),
            }],
        };
        let pm = PolyModule { name: "m_sf".into(), functions: vec![f_hyp], externs: vec![], structs: vec![], enums: vec![] };
        let (mm, _) = lower_poly_to_metal(&pm, TargetArch::X86_64, None).expect("sqrt(fma(...)) must lower");
        assert!(mm.kernels[0].body.iter().any(|n| matches!(n.op, MetalOp::Fma { .. })));
        assert!(mm.kernels[0].body.iter().any(|n| matches!(n.op, MetalOp::Sqrt { .. })));
        assert!(verify_module_strict(&mm, None, false).is_ok());
        assert!(emit_metal_x86_64(&mm, None).is_ok());

        // 2. min(max(a, b), c) on I64 lowers branchlessly via Cmp + Select.
        let f_mm = PolyFunction {
            name: "clamp_i64".into(),
            source_lang: SourceLang::Python,
            params: vec![
                Param::new("a", PolyType::I64),
                Param::new("b", PolyType::I64),
                Param::new("c", PolyType::I64),
            ],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::Call {
                    callee: "min".into(),
                    args: vec![
                        Expr::Call {
                            callee: "max".into(),
                            args: vec![
                                Expr::Var { name: "a".into() },
                                Expr::Var { name: "b".into() },
                            ],
                        },
                        Expr::Var { name: "c".into() },
                    ],
                }),
            }],
        };
        let pm_mm = PolyModule { name: "m_mm".into(), functions: vec![f_mm], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_mm, _) = lower_poly_to_metal(&pm_mm, TargetArch::X86_64, None).expect("min/max must lower");
        assert_eq!(mm_mm.kernels[0].body.iter().filter(|n| matches!(n.op, MetalOp::Select { .. })).count(), 2);
        assert!(verify_module_strict(&mm_mm, None, false).is_ok());
        assert!(emit_metal_x86_64(&mm_mm, None).is_ok());

        // 3. F32 sqrtf lowers and emits cleanly; sqrt(i64) fails closed.
        let f_s32 = PolyFunction {
            name: "sqrt_f32".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("x", PolyType::F32)],
            ret_type: PolyType::F32,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::Call {
                    callee: "sqrtf".into(),
                    args: vec![Expr::Var { name: "x".into() }],
                }),
            }],
        };
        let pm_s32 = PolyModule { name: "m_s32".into(), functions: vec![f_s32], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_s32, _) = lower_poly_to_metal(&pm_s32, TargetArch::X86_64, None)
            .expect("sqrtf(f32) must lower");
        assert!(verify_module_strict(&mm_s32, None, false).is_ok());
        assert!(emit_metal_x86_64(&mm_s32, None).is_ok());

        let f_bad = PolyFunction {
            name: "sqrt_i64".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("x", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::Call {
                    callee: "sqrt".into(),
                    args: vec![Expr::Var { name: "x".into() }],
                }),
            }],
        };
        let pm_bad = PolyModule { name: "m_bad".into(), functions: vec![f_bad], externs: vec![], structs: vec![], enums: vec![] };
        assert!(lower_poly_to_metal(&pm_bad, TargetArch::X86_64, None).is_err(), "sqrt(i64) must fail closed");
    }

    // ---- fast_math auto-FMA peephole fusion tests ----

    /// Build a PolyFunction with the given params, ret_type, fast_math, and body.
    fn fma_test_fn(
        name: &str,
        params: Vec<Param>,
        ret_type: PolyType,
        fast_math: bool,
        body: Vec<Stmt>,
    ) -> PolyFunction {
        PolyFunction {
            name: name.into(),
            source_lang: SourceLang::C,
            params,
            ret_type,
            noalias: false,
            pure: true,
            fast_math,
            gpu_kernel: false,
            body,
        }
    }

    #[test]
    fn test_fast_math_fma_fusion_f64_and_f32() {
        use crate::emit::emit_metal_x86_64;
        use crate::verify::verify_module_strict;
        use axon_polyglot::NativeJitModule;

        // Helper: count nodes in a module matching a predicate.
        fn count(mm: &MetalModule, pred: &dyn Fn(&MetalOp) -> bool) -> usize {
            mm.kernels.iter().flat_map(|k| &k.body).filter(|n| pred(&n.op)).count()
        }

        // ---- F64: a * b + c ----
        let f64_fn = fma_test_fn(
            "fma_f64", vec![
                Param::new("a", PolyType::F64),
                Param::new("b", PolyType::F64),
                Param::new("c", PolyType::F64),
            ], PolyType::F64, true, vec![Stmt::Return {
                value: Some(Expr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(Expr::BinOp {
                        op: BinOp::Mul,
                        lhs: Box::new(Expr::Var { name: "a".into() }),
                        rhs: Box::new(Expr::Var { name: "b".into() }),
                    }),
                    rhs: Box::new(Expr::Var { name: "c".into() }),
                }),
            }],
        );
        let pm = PolyModule { name: "m_f64".into(), functions: vec![f64_fn], externs: vec![], structs: vec![], enums: vec![] };
        let (mm, _) = lower_poly_to_metal(&pm, TargetArch::X86_64, None).expect("fma f64 must lower");
        assert!(count(&mm, &|op| matches!(op, MetalOp::Fma { .. })) >= 1, "a*b+c must fuse to Fma");
        assert_eq!(count(&mm, &|op| matches!(op, MetalOp::Mul { .. })), 0, "no Mul after fusion");
        assert_eq!(count(&mm, &|op| matches!(op, MetalOp::Add { .. })), 0, "no Add after fusion");
        assert!(verify_module_strict(&mm, None, false).is_ok(), "must verify strict");

        // Live JIT: f64 a*b+c must match f64::mul_add bit-for-bit. The Fma emit path
        // (vfmadd231sd) is unconditional, so execution must produce the exact fused
        // result. Inputs 1.5, 2.5, 3.5 are exact binary floats: naive double rounding
        // gives 2.5*1.5+3.5 = 3.75 + 3.5 = 7.25, while single-rounding fma(1.5, 2.5, 3.5)
        // = 7.25 as well — but a shadowed-operand bug lowering to e.g. b*a+a would
        // produce 4.25 or 5.25, so the exact assertion catches operand mix-ups.
        let em = emit_metal_x86_64(&mm, None).expect("emit");
        // Verify the Fma node exists structurally (fusion pass guarantee).
        let fma_count = mm.kernels.iter().flat_map(|k| &k.body).filter(|n| matches!(n.op, MetalOp::Fma { .. })).count();
        assert!(fma_count >= 1, "structural FMA fusion must produce Fma node");
        let jit = NativeJitModule::from_artifact(&em.artifact).expect("jit");
        unsafe {
            let f: fn(f64, f64, f64) -> f64 = jit.get_fn("fma_f64").expect("missing fma_f64");
            let got = f(1.5, 2.5, 3.5);
            assert_eq!(got.to_bits(), (1.5f64).mul_add(2.5, 3.5).to_bits(),
                "f64 FMA must match f64::mul_add bit-for-bit");
            assert_eq!(got, 7.25, "f64 a*b+c must compute the exact expected value");
        }

        // ---- F64: c + a * b (mul on rhs) ----
        let f64_rev_fn = fma_test_fn(
            "fma_f64_rev", vec![
                Param::new("a", PolyType::F64),
                Param::new("b", PolyType::F64),
                Param::new("c", PolyType::F64),
            ], PolyType::F64, true, vec![Stmt::Return {
                value: Some(Expr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(Expr::Var { name: "c".into() }),
                    rhs: Box::new(Expr::BinOp {
                        op: BinOp::Mul,
                        lhs: Box::new(Expr::Var { name: "a".into() }),
                        rhs: Box::new(Expr::Var { name: "b".into() }),
                    }),
                }),
            }],
        );
        let pm_rev = PolyModule { name: "m_f64_rev".into(), functions: vec![f64_rev_fn], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_rev, _) = lower_poly_to_metal(&pm_rev, TargetArch::X86_64, None).expect("fma f64 rev must lower");
        assert!(count(&mm_rev, &|op| matches!(op, MetalOp::Fma { .. })) >= 1, "c+a*b must fuse to Fma");
        assert_eq!(count(&mm_rev, &|op| matches!(op, MetalOp::Mul { .. })), 0);
        assert_eq!(count(&mm_rev, &|op| matches!(op, MetalOp::Add { .. })), 0);
        assert!(verify_module_strict(&mm_rev, None, false).is_ok(), "f64 rev Fma must verify strict");

        // Live JIT: c + a*b must fuse with the addend `c` correctly placed (a
        // shadowed-operand bug would drop `c` or bind it to a Mul operand).
        let em_rev = emit_metal_x86_64(&mm_rev, None).expect("emit f64 rev");
        let jit_rev = NativeJitModule::from_artifact(&em_rev.artifact).expect("jit f64 rev");
        unsafe {
            let f: fn(f64, f64, f64) -> f64 = jit_rev.get_fn("fma_f64_rev").expect("missing fma_f64_rev");
            let got = f(1.5, 2.5, 3.5);
            assert_eq!(got.to_bits(), (1.5f64).mul_add(2.5, 3.5).to_bits(),
                "f64 c+a*b must match f64::mul_add bit-for-bit");
            assert_eq!(got, 7.25, "f64 c+a*b must compute the exact expected value");
        }

        // ---- F32: a * b + c ----
        let f32_fn = fma_test_fn(
            "fma_f32", vec![
                Param::new("a", PolyType::F32),
                Param::new("b", PolyType::F32),
                Param::new("c", PolyType::F32),
            ], PolyType::F32, true, vec![Stmt::Return {
                value: Some(Expr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(Expr::BinOp {
                        op: BinOp::Mul,
                        lhs: Box::new(Expr::Var { name: "a".into() }),
                        rhs: Box::new(Expr::Var { name: "b".into() }),
                    }),
                    rhs: Box::new(Expr::Var { name: "c".into() }),
                }),
            }],
        );
        let pm_f32 = PolyModule { name: "m_f32".into(), functions: vec![f32_fn], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_f32, _) = lower_poly_to_metal(&pm_f32, TargetArch::X86_64, None).expect("fma f32 must lower");
        assert!(count(&mm_f32, &|op| matches!(op, MetalOp::Fma { .. })) >= 1, "F32 a*b+c must fuse to Fma");
        assert_eq!(count(&mm_f32, &|op| matches!(op, MetalOp::Mul { .. })), 0);
        assert_eq!(count(&mm_f32, &|op| matches!(op, MetalOp::Add { .. })), 0);
        assert!(verify_module_strict(&mm_f32, None, false).is_ok(), "F32 Fma must verify strict");

        // Live JIT: f32 a*b+c must match f32::mul_add bit-for-bit (exact binary floats).
        let em_f32 = emit_metal_x86_64(&mm_f32, None).expect("emit f32");
        let fma_count_f32 = mm_f32.kernels.iter().flat_map(|k| &k.body).filter(|n| matches!(n.op, MetalOp::Fma { .. })).count();
        assert!(fma_count_f32 >= 1, "F32 structural FMA fusion must produce Fma node");
        let jit_f32 = NativeJitModule::from_artifact(&em_f32.artifact).expect("jit f32");
        unsafe {
            let f: fn(f32, f32, f32) -> f32 = jit_f32.get_fn("fma_f32").expect("missing fma_f32");
            let got = f(1.5, 2.5, 3.5);
            assert_eq!(got.to_bits(), (1.5f32).mul_add(2.5, 3.5).to_bits(),
                "f32 FMA must match f32::mul_add bit-for-bit");
            assert_eq!(got, 7.25, "f32 a*b+c must compute the exact expected value");
        }
    }

    #[test]
    fn test_no_fast_math_no_fma_fusion() {
        // With fast_math=false, a*b+c must NOT fuse: emits Mul + Add, zero Fma.
        let f_fn = fma_test_fn(
            "no_fma", vec![
                Param::new("a", PolyType::F64),
                Param::new("b", PolyType::F64),
                Param::new("c", PolyType::F64),
            ], PolyType::F64, false, vec![Stmt::Return {
                value: Some(Expr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(Expr::BinOp {
                        op: BinOp::Mul,
                        lhs: Box::new(Expr::Var { name: "a".into() }),
                        rhs: Box::new(Expr::Var { name: "b".into() }),
                    }),
                    rhs: Box::new(Expr::Var { name: "c".into() }),
                }),
            }],
        );
        let pm = PolyModule { name: "m_nofma".into(), functions: vec![f_fn], externs: vec![], structs: vec![], enums: vec![] };
        let (mm, _) = lower_poly_to_metal(&pm, TargetArch::X86_64, None).expect("must lower");
        let fn_fma = mm.kernels.iter().flat_map(|k| &k.body).filter(|n| matches!(n.op, MetalOp::Fma { .. })).count();
        let fn_mul = mm.kernels.iter().flat_map(|k| &k.body).filter(|n| matches!(n.op, MetalOp::Mul { .. })).count();
        let fn_add = mm.kernels.iter().flat_map(|k| &k.body).filter(|n| matches!(n.op, MetalOp::Add { .. })).count();
        assert_eq!(fn_fma, 0, "fast_math=false must NOT emit Fma");
        assert!(fn_mul >= 1, "fast_math=false must emit Mul");
        assert!(fn_add >= 1, "fast_math=false must emit Add");
    }

    #[test]
    fn test_fast_math_no_fma_on_i64_and_secret_f64() {
        // I64 a*b+c: must NOT fuse, rolls back cleanly, no duplicate operand nodes.
        let i64_fn = fma_test_fn(
            "no_fma_i64", vec![
                Param::new("a", PolyType::I64),
                Param::new("b", PolyType::I64),
                Param::new("c", PolyType::I64),
            ], PolyType::I64, true, vec![Stmt::Return {
                value: Some(Expr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(Expr::BinOp {
                        op: BinOp::Mul,
                        lhs: Box::new(Expr::Var { name: "a".into() }),
                        rhs: Box::new(Expr::Var { name: "b".into() }),
                    }),
                    rhs: Box::new(Expr::Var { name: "c".into() }),
                }),
            }],
        );
        let pm_i = PolyModule { name: "m_i64".into(), functions: vec![i64_fn], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_i, _) = lower_poly_to_metal(&pm_i, TargetArch::X86_64, None).expect("i64 must lower");
        let fn_fma = mm_i.kernels.iter().flat_map(|k| &k.body).filter(|n| matches!(n.op, MetalOp::Fma { .. })).count();
        let fn_mul = mm_i.kernels.iter().flat_map(|k| &k.body).filter(|n| matches!(n.op, MetalOp::Mul { .. })).count();
        let fn_add = mm_i.kernels.iter().flat_map(|k| &k.body).filter(|n| matches!(n.op, MetalOp::Add { .. })).count();
        assert_eq!(fn_fma, 0, "I64 must NOT fuse to Fma");
        assert!(fn_mul >= 1, "I64 must keep Mul");
        assert!(fn_add >= 1, "I64 must keep Add");
        // No duplicate operand nodes: rollback must be clean (single-lowering contract).
        // Each of a, b, c should appear exactly once as a Var reference (no duplicates from speculative lowering).
        let body = &mm_i.kernels[0].body;
        let var_refs: Vec<&str> = body.iter().filter_map(|n| match &n.op {
            MetalOp::Add { lhs, rhs } => Some(vec![lhs.as_str(), rhs.as_str()]),
            MetalOp::Mul { lhs, rhs } => Some(vec![lhs.as_str(), rhs.as_str()]),
            _ => None,
        }).flatten().collect();
        // No duplicate ids in the operand references (proves clean rollback, no dup nodes).
        let mut sorted = var_refs.clone();
        sorted.sort();
        let mut prev: Option<&str> = None;
        let mut has_dup = false;
        for s in &sorted {
            if let Some(p) = prev {
                if p == *s { has_dup = true; break; }
            }
            prev = Some(s);
        }
        assert!(!has_dup, "I64 rollback must not duplicate operand nodes");

        // Secret F64: must NOT fuse, rolls back cleanly.
        // We use LowerCtx directly to test Secret taint.
        let mut ctx = LowerCtx {
            target: TargetArch::X86_64,
            seq: 0,
            env: HashMap::new(),
            pending_vs_tokens: Vec::new(),
            counted_loop_depth: 0,
            fast_math: true,
        };
        let sec_f64 = MetalType::Secret(Box::new(MetalType::Scalar(ScalarType::F64)));
        ctx.env.insert("a".into(), ("p_a".into(), sec_f64.clone(), RegClass::Xmm));
        ctx.env.insert("b".into(), ("p_b".into(), sec_f64.clone(), RegClass::Xmm));
        ctx.env.insert("c".into(), ("p_c".into(), sec_f64.clone(), RegClass::Xmm));
        let expr = Expr::BinOp {
            op: BinOp::Add,
            lhs: Box::new(Expr::BinOp {
                op: BinOp::Mul,
                lhs: Box::new(Expr::Var { name: "a".into() }),
                rhs: Box::new(Expr::Var { name: "b".into() }),
            }),
            rhs: Box::new(Expr::Var { name: "c".into() }),
        };
        let mut nodes = Vec::new();
        let (_, ty, _) = ctx.lower_expr(&expr, &mut nodes).expect("Secret F64 mul+add must lower");
        assert!(matches!(ty, MetalType::Secret(_)), "Secret taint must be preserved");
        assert!(!nodes.iter().any(|n| matches!(n.op, MetalOp::Fma { .. })),
            "Secret F64 must NOT fuse to Fma");
        assert!(nodes.iter().any(|n| matches!(n.op, MetalOp::Mul { .. })),
            "Secret F64 must keep Mul");
        assert!(nodes.iter().any(|n| matches!(n.op, MetalOp::Add { .. })),
            "Secret F64 must keep Add");
    }

    #[test]
    fn test_counted_loop_licm_hoists_sgemm_invariants() {
        use axon_polyglot::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt};
        // 3D sgemm with `int M, N, K`: `i * K` and `SignExtend(K)`/`SignExtend(N)` must be
        // hoisted out of the innermost `k` loop while `IndexBytes` and `Load` stay inside.
        let sgemm = PolyFunction {
            name: "sgemm_licm".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("C", PolyType::PtrF32),
                Param::new("A", PolyType::PtrF32),
                Param::new("B", PolyType::PtrF32),
                Param::new("M", PolyType::I32),
                Param::new("N", PolyType::I32),
                Param::new("K", PolyType::I32),
            ],
            ret_type: PolyType::I32,
            noalias: false,
            pure: false,
            fast_math: true,
            gpu_kernel: false,
            body: vec![
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "M".into() },
                    step: None,
                    body: vec![Stmt::ForRange {
                        var: "j".into(),
                        start: Expr::IntLit { value: 0 },
                        end: Expr::Var { name: "N".into() },
                        step: None,
                        body: vec![
                            Stmt::VarDecl {
                                name: "acc".into(),
                                ty: Some(PolyType::F32),
                                init: Expr::FloatLit { value: 0.0 },
                            },
                            Stmt::ForRange {
                                var: "k".into(),
                                start: Expr::IntLit { value: 0 },
                                end: Expr::Var { name: "K".into() },
                                step: None,
                                body: vec![Stmt::Assign {
                                    name: "acc".into(),
                                    value: Expr::BinOp {
                                        op: BinOp::Add,
                                        lhs: Box::new(Expr::Var { name: "acc".into() }),
                                        rhs: Box::new(Expr::BinOp {
                                            op: BinOp::Mul,
                                            lhs: Box::new(Expr::Index {
                                                base: Box::new(Expr::Var { name: "A".into() }),
                                                index: Box::new(Expr::BinOp {
                                                    op: BinOp::Add,
                                                    lhs: Box::new(Expr::BinOp {
                                                        op: BinOp::Mul,
                                                        lhs: Box::new(Expr::Var { name: "i".into() }),
                                                        rhs: Box::new(Expr::Var { name: "K".into() }),
                                                    }),
                                                    rhs: Box::new(Expr::Var { name: "k".into() }),
                                                }),
                                            }),
                                            rhs: Box::new(Expr::Index {
                                                base: Box::new(Expr::Var { name: "B".into() }),
                                                index: Box::new(Expr::BinOp {
                                                    op: BinOp::Add,
                                                    lhs: Box::new(Expr::BinOp {
                                                        op: BinOp::Mul,
                                                        lhs: Box::new(Expr::Var { name: "k".into() }),
                                                        rhs: Box::new(Expr::Var { name: "N".into() }),
                                                    }),
                                                    rhs: Box::new(Expr::Var { name: "j".into() }),
                                                }),
                                            }),
                                        }),
                                    },
                                }],
                            },
                            Stmt::IndexAssign {
                                array: "C".into(),
                                index: Expr::BinOp {
                                    op: BinOp::Add,
                                    lhs: Box::new(Expr::BinOp {
                                        op: BinOp::Mul,
                                        lhs: Box::new(Expr::Var { name: "i".into() }),
                                        rhs: Box::new(Expr::Var { name: "N".into() }),
                                    }),
                                    rhs: Box::new(Expr::Var { name: "j".into() }),
                                },
                                value: Expr::Var { name: "acc".into() },
                            },
                        ],
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "M".into() }) },
            ],
        };
        let pm = PolyModule {
            name: "sgemm_licm".into(),
            functions: vec![sgemm],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm, _) = lower_poly_to_metal(&pm, TargetArch::X86_64, None)
            .expect("sgemm_licm must lower");

        // Walk to innermost `k` CountedLoop body.
        let i_body = mm.kernels[0]
            .body
            .iter()
            .find_map(|n| match &n.op {
                MetalOp::CountedLoop { body, .. } => Some(body),
                _ => None,
            })
            .expect("outer i loop");
        let j_body = i_body
            .iter()
            .find_map(|n| match &n.op {
                MetalOp::CountedLoop { body, .. } => Some(body),
                _ => None,
            })
            .expect("middle j loop");
        let k_body = j_body
            .iter()
            .find_map(|n| match &n.op {
                MetalOp::CountedLoop { body, .. } => Some(body),
                _ => None,
            })
            .expect("inner k loop");

        assert!(
            !k_body.iter().any(|n| matches!(n.op, MetalOp::SignExtend { .. })),
            "LICM must hoist all SignExtend nodes out of innermost k loop: {k_body:?}"
        );
        // Only `k * N` Mul should remain inside `k_body` (`i * K` hoisted out of both k and j).
        let k_muls = k_body.iter().filter(|n| matches!(n.op, MetalOp::Mul { .. })).count();
        assert_eq!(k_muls, 1, "only k*N Mul should remain in k_body, got {k_muls}");
        // `IndexBytes` must stay inside `k_body` alongside its `Load`s.
        let k_idx_bytes = k_body
            .iter()
            .filter(|n| matches!(n.op, MetalOp::IndexBytes { .. }))
            .count();
        assert_eq!(k_idx_bytes, 2, "IndexBytes must never be hoisted out of k_body");
        // `i * K` Mul must have cascaded all the way into `i_body` (outside `j` loop)!
        assert!(
            i_body.iter().any(|n| matches!(n.op, MetalOp::Mul { .. })),
            "i * K should hoist out of j loop into i_body"
        );
        // `SignExtend(K)` and `SignExtend(N)` must have cascaded out of `i` loop into kernel preheader!
        assert!(
            mm.kernels[0].body.iter().any(|n| matches!(n.op, MetalOp::SignExtend { .. })),
            "SignExtend(K/N) must hoist to kernel preheader"
        );
    }

    #[test]
    fn test_wave_c3_axon_gpu_tri_silicon_x86_gfx1151_sm120() {
        let src = r#"
@[gpu]
@[verified]
@[total]
fn fma3_f64(out: &mut [f64], a: &[f64], b: &[f64], c: &[f64])
    requires same_len { out.len() == a.len() && a.len() <= b.len() && a.len() <= c.len() }
{
    for i in 0..a.len() {
        out[i] = a[i] * b[i] + c[i]
    }
}
"#;
        let (poly, reports) =
            axon_polyglot::frontend_axon::parse_axon_with_bounds_report("tri_sil", src)
                .expect("parse .ax");
        assert!(poly.functions[0].gpu_kernel);
        assert_eq!(reports[0].bounds_elided_loops, 1);

        // 1. x86_64 AVX-512F / AVX2 native CPU codegen
        let x86 = axon_polyglot::native_x86_64::compile_module_to_x86_64(&poly)
            .expect("x86_64 compile");
        assert!(x86.external_tools_invoked.is_empty());
        assert!(!x86.code.is_empty());

        // 2. AMD RDNA 3.5 gfx1151 KFD HSA kernel object (V1-V15 strict verified!)
        let (gfx_mm, gfx_rep) =
            lower_axon_gpu_to_metal(&poly, TargetArch::Gfx1151, None).expect("gfx1151 lower");
        assert!(gfx_rep.passed);
        let gfx_arts = crate::emit::emit_metal_gfx1151(&gfx_mm, None).expect("gfx1151 emit");
        assert!(!gfx_arts[0].code_words.is_empty());
        assert!(gfx_arts[0].has_code_end_pad);
        assert!(gfx_arts[0].external_tools_invoked.is_empty());

        // 3. NVIDIA Blackwell sm_120 PTX 8.7 (V1-V15 strict verified!)
        let (sm_mm, sm_rep) =
            lower_axon_gpu_to_metal(&poly, TargetArch::Sm120, None).expect("sm_120 lower");
        assert!(sm_rep.passed);
        let ptx_art = crate::emit::emit_metal_ptx(&sm_mm, None).expect("sm_120 emit");
        assert!(ptx_art.ptx_text.contains(".target sm_120"));
        assert!(ptx_art.ptx_text.contains("fma.rn"));
        assert!(ptx_art.external_tools_invoked.is_empty());
    }
}
