//! Bidirectional Bridge: Lower `axon_polyglot::PolyModule` -> `axon_metal::MetalModule`
//! (`axon.metal.ir/1`) with automatic `V1–V15` static verification.

use std::collections::HashMap;

use axon_polyglot::{BinOp, Expr, PolyFunction, PolyModule, PolyType, Stmt};

use crate::error::Result;
use crate::ir::{
    AddrSpace, CmpOp, MemOrder, MemScope, MetalAbi, MetalKernel, MetalModule, MetalNode, MetalOp,
    MetalParam, MetalType, PinSpec, RegClass, ScalarType, TargetArch, TokenKind,
};
use crate::machine::MachineFile;
use crate::verify::{verify_module_strict, VerifyReport};

fn map_poly_type(ty: PolyType) -> MetalType {
    match ty {
        PolyType::I64 => MetalType::Scalar(ScalarType::I64),
        PolyType::I32 => MetalType::Scalar(ScalarType::I32),
        PolyType::U32 => MetalType::Scalar(ScalarType::U32),
        PolyType::F64 => MetalType::Scalar(ScalarType::F64),
        PolyType::F32 => MetalType::Scalar(ScalarType::F32),
        PolyType::Bool => MetalType::Scalar(ScalarType::Bool),
        PolyType::Void => MetalType::Scalar(ScalarType::Void),
        PolyType::PtrF64 => MetalType::Ptr {
            space: AddrSpace::Global,
            elem: ScalarType::F64,
            layout: None,
            residency: None,
            noalias: false,
        },
        PolyType::PtrF32 => MetalType::Ptr {
            space: AddrSpace::Global,
            elem: ScalarType::F32,
            layout: None,
            residency: None,
            noalias: false,
        },
        PolyType::PtrI64 => MetalType::Ptr {
            space: AddrSpace::Global,
            elem: ScalarType::I64,
            layout: None,
            residency: None,
            noalias: false,
        },
        PolyType::PtrI32 => MetalType::Ptr {
            space: AddrSpace::Global,
            elem: ScalarType::I32,
            layout: None,
            residency: None,
            noalias: false,
        },
        PolyType::PtrU8 => MetalType::Ptr {
            space: AddrSpace::Global,
            elem: ScalarType::U8,
            layout: None,
            residency: None,
            noalias: false,
        },
        _ => MetalType::Scalar(ScalarType::I64),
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

    fn lower_expr(&mut self, e: &Expr, out: &mut Vec<MetalNode>) -> (String, MetalType, RegClass) {
        let def_cls = if self.target.is_gpu() { RegClass::Vgpr } else { RegClass::Gp };
        match e {
            Expr::IntLit { value } => {
                let id = self.fresh("ic");
                let ty = MetalType::Scalar(ScalarType::I64);
                let cls = if self.target.is_gpu() { RegClass::Sgpr } else { RegClass::Gp };
                out.push(MetalNode::new(id.clone(), MetalOp::IntConst { value: *value }).with_ty(ty.clone(), cls));
                (id, ty, cls)
            }
            Expr::FloatLit { value } => {
                let id = self.fresh("fc");
                let ty = MetalType::Scalar(ScalarType::F64);
                let cls = if self.target.is_gpu() { RegClass::Sgpr } else { RegClass::Xmm };
                out.push(MetalNode::new(id.clone(), MetalOp::FloatConst { value: *value }).with_ty(ty.clone(), cls));
                (id, ty, cls)
            }
            Expr::Var { name } => {
                if let Some(info) = self.env.get(name) {
                    info.clone()
                } else {
                    let id = self.fresh("undef");
                    let ty = MetalType::Scalar(ScalarType::I64);
                    out.push(MetalNode::new(id.clone(), MetalOp::IntConst { value: 0 }).with_ty(ty.clone(), def_cls));
                    (id, ty, def_cls)
                }
            }
            Expr::Call { callee, .. } if callee == "gpu_global_id_x" => {
                let id = self.fresh("gid");
                let ty = MetalType::Scalar(ScalarType::I64);
                out.push(MetalNode::new(id.clone(), MetalOp::GidX).with_ty(ty.clone(), RegClass::Vgpr));
                (id, ty, RegClass::Vgpr)
            }
            Expr::Index { base, index } => {
                let (b_id, b_ty, _) = self.lower_expr(base, out);
                let (i_id, _, _) = self.lower_expr(index, out);
                let elem = match b_ty.strip_secret() {
                    MetalType::Ptr { elem, .. } => *elem,
                    _ => ScalarType::F64,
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
                (ld_id, ld_ty, ld_cls)
            }
            Expr::BinOp { op, lhs, rhs } => {
                let (l_id, l_ty, l_cls) = self.lower_expr(lhs, out);
                let (r_id, _r_ty, r_cls) = self.lower_expr(rhs, out);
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
                    _ => (MetalOp::Add { lhs: l_id, rhs: r_id }, l_ty, out_cls),
                };
                out.push(MetalNode::new(id.clone(), mop).with_ty(mty.clone(), fcls));
                (id, mty, fcls)
            }
            Expr::Select { cond, then_expr, else_expr } => {
                let (c_id, _, _) = self.lower_expr(cond, out);
                let (t_id, t_ty, t_cls) = self.lower_expr(then_expr, out);
                let (e_id, _, _) = self.lower_expr(else_expr, out);
                let id = self.fresh("sel");
                out.push(
                    MetalNode::new(id.clone(), MetalOp::Select { cond: c_id, then_val: t_id, else_val: e_id })
                        .with_ty(t_ty.clone(), t_cls),
                );
                (id, t_ty, t_cls)
            }
            _ => {
                let id = self.fresh("zero");
                let ty = MetalType::Scalar(ScalarType::I64);
                out.push(MetalNode::new(id.clone(), MetalOp::IntConst { value: 0 }).with_ty(ty.clone(), def_cls));
                (id, ty, def_cls)
            }
        }
    }

    fn lower_stmts(&mut self, stmts: &[Stmt], out: &mut Vec<MetalNode>) {
        for s in stmts {
            match s {
                Stmt::VarDecl { name, init, .. } | Stmt::Assign { name, value: init } => {
                    let info = self.lower_expr(init, out);
                    self.env.insert(name.clone(), info);
                }
                Stmt::IndexAssign { array, index, value } => {
                    if let Some((b_id, b_ty, _)) = self.env.get(array).cloned() {
                        let (i_id, _, _) = self.lower_expr(index, out);
                        let (v_id, _, _) = self.lower_expr(value, out);
                        let elem = match b_ty.strip_secret() {
                            MetalType::Ptr { elem, .. } => *elem,
                            _ => ScalarType::F64,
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
                }
                Stmt::If { cond, then_body, else_body } => {
                    let (c_id, _, _) = self.lower_expr(cond, out);
                    let mut tb = Vec::new();
                    let mut eb = Vec::new();
                    let saved_vs = std::mem::take(&mut self.pending_vs_tokens);
                    self.lower_stmts(then_body, &mut tb);
                    if !self.pending_vs_tokens.is_empty() {
                        let toks = std::mem::take(&mut self.pending_vs_tokens);
                        tb.push(MetalNode::new(self.fresh("await_vs"), MetalOp::Await { tokens: toks }));
                    }
                    self.lower_stmts(else_body, &mut eb);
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
                    let rv = value.as_ref().map(|e| self.lower_expr(e, out).0);
                    if !self.pending_vs_tokens.is_empty() {
                        let toks = std::mem::take(&mut self.pending_vs_tokens);
                        out.push(MetalNode::new(self.fresh("await_vs"), MetalOp::Await { tokens: toks }));
                    }
                    out.push(MetalNode::new(self.fresh("ret"), MetalOp::Return { value: rv }));
                }
                _ => {}
            }
        }
    }
}

fn lower_fn(f: &PolyFunction, target: TargetArch) -> MetalKernel {
    let mut ctx = LowerCtx {
        target,
        seq: 0,
        env: HashMap::new(),
        pending_vs_tokens: Vec::new(),
    };
    let mut params = Vec::new();
    let mut ka_off = 0u32;
    for p in &f.params {
        let mty = map_poly_type(p.ty);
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
    ctx.lower_stmts(&f.body, &mut body);
    if !ctx.pending_vs_tokens.is_empty() {
        let toks = std::mem::take(&mut ctx.pending_vs_tokens);
        body.push(MetalNode::new(ctx.fresh("await_vs"), MetalOp::Await { tokens: toks }));
    }
    let abi = match target {
        TargetArch::X86_64 => MetalAbi::SysV64,
        TargetArch::Gfx1151 => MetalAbi::AmdhsaWave32,
        TargetArch::Sm120 | TargetArch::Sm100a => MetalAbi::PtxKernel,
    };
    MetalKernel {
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
        ret_type: map_poly_type(f.ret_type),
        body,
    }
}

/// Lower `PolyModule` into canonical `axon.metal.ir/1` and run `V1–V15` verification.
pub fn lower_poly_to_metal(
    poly: &PolyModule,
    target: TargetArch,
    machine: Option<&MachineFile>,
) -> Result<(MetalModule, VerifyReport)> {
    let mut mm = MetalModule::new(&poly.name);
    for f in &poly.functions {
        mm.kernels.push(lower_fn(f, target));
    }
    let rep = verify_module_strict(&mm, machine, false)?;
    Ok((mm, rep))
}
