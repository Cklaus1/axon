//! Bidirectional Bridge: Lower `axon_polyglot::PolyModule` -> `axon_metal::MetalModule`
//! (`axon.metal.ir/1`) with automatic `V1–V15` static verification.
//!
//! **Soundness (fail-closed)**: every unsupported construct — `PolyType`, `Expr`,
//! `BinOp`, `Stmt` variant, undefined variable, `IndexAssign` to an unknown array, or
//! an `If` branch mutating an outer variable without an SSA phi — returns `Err` so the
//! caller (e.g. `axon-metal build-obj`) can fall back to
//! `axon_polyglot::compile_module_to_x86_64` instead of silently miscompiling.

use std::collections::HashMap;

use axon_polyglot::{BinOp, Expr, PolyFunction, PolyModule, PolyType, Stmt};

use crate::error::{MetalError, Result};
use crate::ir::{
    AddrSpace, CmpOp, MemOrder, MemScope, MetalAbi, MetalKernel, MetalModule, MetalNode, MetalOp,
    MetalParam, MetalType, PinSpec, RegClass, ScalarType, TargetArch, TokenKind,
};
use crate::machine::MachineFile;
use crate::verify::{verify_module_strict, VerifyReport};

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
}

impl LowerCtx {
    fn fresh(&mut self, prefix: &str) -> String {
        self.seq += 1;
        format!("{prefix}_{}", self.seq)
    }

    /// Constant integer literal value if `e` is an `IntLit`, else `None`.
    fn const_int(e: &Expr) -> Option<i64> {
        match e {
            Expr::IntLit { value } => Some(*value),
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
            Expr::BinOp { op, lhs, rhs } => {
                // Shifts only lower when the RHS is a constant `u8` shift amount; a
                // variable shift amount has no IR representation here and MUST NOT
                // silently degrade to `Add`/`IntConst(0)`.
                let shift_imm = match op {
                    BinOp::Shl | BinOp::Shr => Self::const_shift(rhs),
                    _ => None,
                };
                if matches!(op, BinOp::Shl | BinOp::Shr) && shift_imm.is_none() {
                    return Err(MetalError::EmitError {
                        target: format!("{:?}", self.target),
                        msg: format!(
                            "unsupported shift `{op:?}` with non-constant shift amount in polyglot lowering"
                        ),
                    });
                }
                let (l_id, l_ty, l_cls) = self.lower_expr(lhs, out)?;
                let (r_id, _r_ty, r_cls) = self.lower_expr(rhs, out)?;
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
                    // Constant-shift only: `MetalOp::Shl`/`Sar` carry a `u8` immediate.
                    BinOp::Shl => (MetalOp::Shl { val: l_id, shift: shift_imm.unwrap_or(0) }, l_ty, out_cls),
                    BinOp::Shr => (MetalOp::Sar { val: l_id, shift: shift_imm.unwrap_or(0) }, l_ty, out_cls),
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
                    BinOp::UShr | BinOp::And | BinOp::Or => {
                        return Err(err_unsupported(self.target, &format!("binary operator {op:?}")));
                    }
                };
                out.push(MetalNode::new(id.clone(), mop).with_ty(mty.clone(), fcls));
                Ok((id, mty, fcls))
            }
            Expr::Select { cond, then_expr, else_expr } => {
                let (c_id, _, _) = self.lower_expr(cond, out)?;
                let (t_id, t_ty, t_cls) = self.lower_expr(then_expr, out)?;
                let (e_id, _, _) = self.lower_expr(else_expr, out)?;
                let id = self.fresh("sel");
                out.push(
                    MetalNode::new(id.clone(), MetalOp::Select { cond: c_id, then_val: t_id, else_val: e_id })
                        .with_ty(t_ty.clone(), t_cls),
                );
                Ok((id, t_ty, t_cls))
            }
            other => Err(err_unsupported(self.target, &format!("expression {other:?}"))),
        }
    }

    fn lower_stmts(&mut self, stmts: &[Stmt], out: &mut Vec<MetalNode>) -> Result<()> {
        for s in stmts {
            match s {
                Stmt::VarDecl { name, init, .. } | Stmt::Assign { name, value: init } => {
                    let info = self.lower_expr(init, out)?;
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
                    let (c_id, _, _) = self.lower_expr(cond, out)?;
                    // Snapshot the pre-`If` variable bindings: `lower.rs` emits NO phi
                    // nodes, so any branch that mutates or redefines an outer variable
                    // would be silently miscompiled on the merge path. Fail closed.
                    let env_before = self.env.clone();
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
                other => {
                    return Err(err_unsupported(self.target, &format!("statement {other:?}")));
                }
            }
        }
        Ok(())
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
            if sz >= 8 && ka_off % 8 != 0 {
                ka_off = (ka_off + 7) & !7;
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
        // If a branch assigns an outer variable, lowering must fail closed (no phi support)
        let py = "\
def maybe_neg(x: int) -> int:
    r: int = x
    if x < 0:
        r = 0 - x
    return r
";
        let poly = axon_polyglot::parse_python("maybe_neg", py).expect("parse python");
        let res = lower_poly_to_metal(&poly, TargetArch::X86_64, None);
        assert!(res.is_err(), "If-branch mutation of outer variable must fail closed");
        let err_msg = format!("{}", res.unwrap_err());
        assert!(err_msg.contains("phi"), "error must mention phi support, got: {err_msg}");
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

        // Unsupported BinOp (UShr)
        let poly_func = PolyFunction {
            name: "ushr_fn".into(),
            source_lang: axon_polyglot::SourceLang::Python,
            params: vec![axon_polyglot::Param::new("x", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::BinOp {
                    op: BinOp::UShr,
                    lhs: Box::new(Expr::Var { name: "x".into() }),
                    rhs: Box::new(Expr::IntLit { value: 1 }),
                }),
            }],
        };
        let mod_ = PolyModule {
            name: "ushr_mod".into(),
            functions: vec![poly_func],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        assert!(
            lower_poly_to_metal(&mod_, TargetArch::X86_64, None).is_err(),
            "UShr must fail closed"
        );
    }
}