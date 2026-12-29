//! Direct Axon Polyglot IR -> NVIDIA PTX 8.7 (`sm_120` Blackwell / `sm_90` / `sm_80`) Emitter.
//!
//! Eliminates LLVM NVPTX IR and `llc` completely: compiles `PolyModule` functions directly into
//! loadable PTX assembly (`.version 8.7`, `.target sm_120`, `.visible .entry ...`) with ZERO
//! external compiler invocations. Output PTX can be JIT-loaded straight by CUDA Driver API
//! `cuModuleLoadData` or verified with `ptxas`.

use std::collections::HashMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::error::{PolyglotError, Result};
use crate::ir::{BinOp, Expr, PolyFunction, PolyModule, PolyType, Stmt, UnaryOp};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectPtxArtifact {
    pub module_name: String,
    pub target_sm: String,
    pub ptx_version: String,
    pub ptx_text: String,
    pub entry_kernels: Vec<String>,
    pub external_tools_invoked: Vec<String>,
}

/// Emit NVIDIA PTX directly from `PolyModule` with ZERO LLVM and ZERO `llc`.
pub fn emit_direct_ptx(module: &PolyModule, target_sm: &str) -> Result<DirectPtxArtifact> {
    let ptx_version = if target_sm.starts_with("sm_12") || target_sm.starts_with("sm_10") {
        "8.7"
    } else {
        "8.4"
    };
    let mut ptx = String::with_capacity(2048);
    let _ = writeln!(ptx, "// Generated directly by Axon Zero-Legacy PTX Emitter (ZERO LLVM / ZERO llc)");
    let _ = writeln!(ptx, ".version {ptx_version}");
    let _ = writeln!(ptx, ".target {target_sm}");
    let _ = writeln!(ptx, ".address_size 64\n");

    let mut entries = Vec::new();
    for f in &module.functions {
        emit_ptx_kernel(&mut ptx, f)?;
        entries.push(f.name.clone());
    }

    Ok(DirectPtxArtifact {
        module_name: module.name.clone(),
        target_sm: target_sm.to_string(),
        ptx_version: ptx_version.to_string(),
        ptx_text: ptx,
        entry_kernels: entries,
        external_tools_invoked: Vec::new(),
    })
}

struct PtxFnCtx {
    body: String,
    next_rd: usize,
    next_r: usize,
    next_fd: usize,
    next_p: usize,
    next_f32: usize,
    next_lbl: usize,
    locals: HashMap<String, (String, PolyType)>,
}

impl PtxFnCtx {
    fn new() -> Self {
        Self {
            body: String::with_capacity(1024),
            next_rd: 1,
            next_r: 1,
            next_fd: 1,
            next_p: 1,
            next_f32: 1,
            next_lbl: 1,
            locals: HashMap::new(),
        }
    }

    fn alloc_rd(&mut self) -> String {
        let n = self.next_rd;
        self.next_rd += 1;
        format!("%rd{n}")
    }

    fn alloc_r(&mut self) -> String {
        let n = self.next_r;
        self.next_r += 1;
        format!("%r{n}")
    }

    fn alloc_fd(&mut self) -> String {
        let n = self.next_fd;
        self.next_fd += 1;
        format!("%fd{n}")
    }

    fn alloc_p(&mut self) -> String {
        let n = self.next_p;
        self.next_p += 1;
        format!("%p{n}")
    }

    fn alloc_f32(&mut self) -> String {
        let n = self.next_f32;
        self.next_f32 += 1;
        format!("%f{n}")
    }

    fn alloc_lbl(&mut self, prefix: &str) -> String {
        let n = self.next_lbl;
        self.next_lbl += 1;
        format!("$L_{prefix}_{n}")
    }

    fn emit_stmt(&mut self, stmt: &Stmt) -> Result<()> {
        match stmt {
            Stmt::VarDecl { name, ty, init } => {
                let (reg, got_ty) = self.emit_expr(init)?;
                let final_ty = ty.unwrap_or(got_ty);
                let dst = self.coerce_to_new(&reg, got_ty, final_ty);
                self.locals.insert(name.clone(), (dst, final_ty));
                Ok(())
            }
            Stmt::Assign { name, value } => {
                let (reg, got_ty) = self.emit_expr(value)?;
                if let Some((dst, target_ty)) = self.locals.get(name).cloned() {
                    self.move_coerced(&dst, &reg, got_ty, target_ty);
                } else {
                    self.locals.insert(name.clone(), (reg, got_ty));
                }
                Ok(())
            }
            Stmt::IndexAssign {
                array,
                index,
                value,
            } => {
                let (base_reg, arr_ty) = self.locals.get(array).cloned().ok_or_else(|| {
                    PolyglotError::CodegenError(format!("PTX unknown array '{array}'"))
                })?;
                let (idx_reg, idx_ty) = self.emit_expr(index)?;
                let idx64 = self.coerce_to_new(&idx_reg, idx_ty, PolyType::I64);
                let (val_reg, val_ty) = self.emit_expr(value)?;

                let elem_sz = arr_ty.elem_byte_size().unwrap_or(8);
                let off = self.alloc_rd();
                let addr = self.alloc_rd();
                if elem_sz == 8 {
                    let _ = writeln!(self.body, "    shl.b64 {off}, {idx64}, 3;");
                } else if elem_sz == 4 {
                    let _ = writeln!(self.body, "    shl.b64 {off}, {idx64}, 2;");
                } else {
                    let _ = writeln!(self.body, "    mov.b64 {off}, {idx64};");
                }
                let _ = writeln!(self.body, "    add.s64 {addr}, {base_reg}, {off};");

                match arr_ty {
                    PolyType::PtrI64 => {
                        let v = self.coerce_to_new(&val_reg, val_ty, PolyType::I64);
                        let _ = writeln!(self.body, "    st.global.s64 [{addr}], {v};");
                    }
                    PolyType::PtrF64 => {
                        let v = self.coerce_to_new(&val_reg, val_ty, PolyType::F64);
                        let _ = writeln!(self.body, "    st.global.f64 [{addr}], {v};");
                    }
                    PolyType::PtrU8 => {
                        let v = self.coerce_to_new(&val_reg, val_ty, PolyType::I64);
                        let _ = writeln!(self.body, "    st.global.u8 [{addr}], {v};");
                    }
                    other => {
                        return Err(PolyglotError::CodegenError(format!(
                            "PTX index store unsupported for {other:?}"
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
                let p = self.emit_cond_pred(cond)?;
                let lbl_else = self.alloc_lbl("else");
                let lbl_end = self.alloc_lbl("endif");
                let _ = writeln!(self.body, "    @!{p} bra {lbl_else};");
                for s in then_body {
                    self.emit_stmt(s)?;
                }
                if !else_body.is_empty() {
                    let _ = writeln!(self.body, "    bra {lbl_end};");
                }
                let _ = writeln!(self.body, "{lbl_else}:");
                for s in else_body {
                    self.emit_stmt(s)?;
                }
                if !else_body.is_empty() {
                    let _ = writeln!(self.body, "{lbl_end}:");
                }
                Ok(())
            }
            Stmt::While { cond, body } => {
                let lbl_head = self.alloc_lbl("while");
                let lbl_exit = self.alloc_lbl("endwhile");
                let _ = writeln!(self.body, "{lbl_head}:");
                let p = self.emit_cond_pred(cond)?;
                let _ = writeln!(self.body, "    @!{p} bra {lbl_exit};");
                for s in body {
                    self.emit_stmt(s)?;
                }
                let _ = writeln!(self.body, "    bra {lbl_head};");
                let _ = writeln!(self.body, "{lbl_exit}:");
                Ok(())
            }
            Stmt::ForRange {
                var,
                start,
                end,
                step,
                body,
            } => {
                let (s_reg, s_ty) = self.emit_expr(start)?;
                let v_reg = self.coerce_to_new(&s_reg, s_ty, PolyType::I64);
                self.locals.insert(var.clone(), (v_reg.clone(), PolyType::I64));
                let (e_reg, e_ty) = self.emit_expr(end)?;
                let e64 = self.coerce_to_new(&e_reg, e_ty, PolyType::I64);
                let step64 = if let Some(st) = step {
                    let (r, t) = self.emit_expr(st)?;
                    self.coerce_to_new(&r, t, PolyType::I64)
                } else {
                    let r = self.alloc_rd();
                    let _ = writeln!(self.body, "    mov.s64 {r}, 1;");
                    r
                };
                let lbl_head = self.alloc_lbl("for");
                let lbl_pos = self.alloc_lbl("for_pos");
                let lbl_body = self.alloc_lbl("for_body");
                let lbl_exit = self.alloc_lbl("endfor");
                let _ = writeln!(self.body, "{lbl_head}:");
                let p_step = self.alloc_p();
                let _ = writeln!(self.body, "    setp.ge.s64 {p_step}, {step64}, 0;");
                let _ = writeln!(self.body, "    @{p_step} bra {lbl_pos};");
                let p_neg = self.alloc_p();
                let _ = writeln!(self.body, "    setp.gt.s64 {p_neg}, {v_reg}, {e64};");
                let _ = writeln!(self.body, "    @!{p_neg} bra {lbl_exit};");
                let _ = writeln!(self.body, "    bra {lbl_body};");
                let _ = writeln!(self.body, "{lbl_pos}:");
                let p = self.alloc_p();
                let _ = writeln!(self.body, "    setp.lt.s64 {p}, {v_reg}, {e64};");
                let _ = writeln!(self.body, "    @!{p} bra {lbl_exit};");
                let _ = writeln!(self.body, "{lbl_body}:");
                for s in body {
                    self.emit_stmt(s)?;
                }
                let _ = writeln!(self.body, "    add.s64 {v_reg}, {v_reg}, {step64};");
                let _ = writeln!(self.body, "    bra {lbl_head};");
                let _ = writeln!(self.body, "{lbl_exit}:");
                Ok(())
            }
            Stmt::Return { .. } => {
                let _ = writeln!(self.body, "    ret;");
                Ok(())
            }
            Stmt::ExprStmt { expr } => {
                let _ = self.emit_expr(expr)?;
                Ok(())
            }
            other => Err(PolyglotError::CodegenError(format!(
                "direct PTX emitter does not yet support stmt {other:?}"
            ))),
        }
    }

    fn coerce_to_new(&mut self, reg: &str, from: PolyType, to: PolyType) -> String {
        if to.is_float() {
            let dst = self.alloc_fd();
            if from.is_float() {
                let _ = writeln!(self.body, "    mov.f64 {dst}, {reg};");
            } else {
                let _ = writeln!(self.body, "    cvt.rn.f64.s64 {dst}, {reg};");
            }
            dst
        } else {
            let dst = self.alloc_rd();
            if from.is_float() {
                let _ = writeln!(self.body, "    cvt.rzi.s64.f64 {dst}, {reg};");
            } else {
                let _ = writeln!(self.body, "    mov.b64 {dst}, {reg};");
            }
            dst
        }
    }

    fn move_coerced(&mut self, dst: &str, src: &str, from: PolyType, to: PolyType) {
        if to.is_float() {
            if from.is_float() {
                let _ = writeln!(self.body, "    mov.f64 {dst}, {src};");
            } else {
                let _ = writeln!(self.body, "    cvt.rn.f64.s64 {dst}, {src};");
            }
        } else if from.is_float() {
            let _ = writeln!(self.body, "    cvt.rzi.s64.f64 {dst}, {src};");
        } else {
            let _ = writeln!(self.body, "    mov.b64 {dst}, {src};");
        }
    }

    fn emit_cond_pred(&mut self, cond: &Expr) -> Result<String> {
        let (reg, ty) = self.emit_expr(cond)?;
        let p = self.alloc_p();
        if ty.is_float() {
            let _ = writeln!(self.body, "    setp.ne.f64 {p}, {reg}, 0d0000000000000000;");
        } else {
            let _ = writeln!(self.body, "    setp.ne.s64 {p}, {reg}, 0;");
        }
        Ok(p)
    }

    fn emit_expr(&mut self, expr: &Expr) -> Result<(String, PolyType)> {
        match expr {
            Expr::IntLit { value } => {
                let r = self.alloc_rd();
                let _ = writeln!(self.body, "    mov.s64 {r}, {value};");
                Ok((r, PolyType::I64))
            }
            Expr::FloatLit { value } => {
                let r = self.alloc_fd();
                let _ = writeln!(self.body, "    mov.f64 {r}, 0d{:016x};", value.to_bits());
                Ok((r, PolyType::F64))
            }
            Expr::BoolLit { value } => {
                let r = self.alloc_rd();
                let _ = writeln!(self.body, "    mov.s64 {r}, {};", if *value { 1 } else { 0 });
                Ok((r, PolyType::Bool))
            }
            Expr::Var { name } => self.locals.get(name).cloned().ok_or_else(|| {
                PolyglotError::CodegenError(format!("PTX unknown variable '{name}'"))
            }),
            Expr::Call { callee, args } => {
                // Built-in GPU thread-coordinate intrinsics
                match callee.as_str() {
                    "gpu_tid_x" | "thread_idx_x" => {
                        let t = self.alloc_r();
                        let r = self.alloc_rd();
                        let _ = writeln!(self.body, "    mov.u32 {t}, %tid.x;");
                        let _ = writeln!(self.body, "    cvt.u64.u32 {r}, {t};");
                        return Ok((r, PolyType::I64));
                    }
                    "gpu_cta_x" | "block_idx_x" => {
                        let t = self.alloc_r();
                        let r = self.alloc_rd();
                        let _ = writeln!(self.body, "    mov.u32 {t}, %ctaid.x;");
                        let _ = writeln!(self.body, "    cvt.u64.u32 {r}, {t};");
                        return Ok((r, PolyType::I64));
                    }
                    "gpu_ntid_x" | "block_dim_x" => {
                        let t = self.alloc_r();
                        let r = self.alloc_rd();
                        let _ = writeln!(self.body, "    mov.u32 {t}, %ntid.x;");
                        let _ = writeln!(self.body, "    cvt.u64.u32 {r}, {t};");
                        return Ok((r, PolyType::I64));
                    }
                    "gpu_global_id_x" => {
                        let t1 = self.alloc_r();
                        let t2 = self.alloc_r();
                        let t3 = self.alloc_r();
                        let g32 = self.alloc_r();
                        let r = self.alloc_rd();
                        let _ = writeln!(self.body, "    mov.u32 {t1}, %ctaid.x;");
                        let _ = writeln!(self.body, "    mov.u32 {t2}, %ntid.x;");
                        let _ = writeln!(self.body, "    mov.u32 {t3}, %tid.x;");
                        let _ = writeln!(self.body, "    mad.lo.s32 {g32}, {t1}, {t2}, {t3};");
                        let _ = writeln!(self.body, "    cvt.s64.s32 {r}, {g32};");
                        return Ok((r, PolyType::I64));
                    }
                    "sqrt" | "math.sqrt" if args.len() == 1 => {
                        let (a, t) = self.emit_expr(&args[0])?;
                        let af = self.coerce_to_new(&a, t, PolyType::F64);
                        let out = self.alloc_fd();
                        let _ = writeln!(self.body, "    sqrt.rn.f64 {out}, {af};");
                        return Ok((out, PolyType::F64));
                    }
                    "abs" | "fabs" | "math.fabs" if args.len() == 1 => {
                        let (a, t) = self.emit_expr(&args[0])?;
                        if t.is_float() {
                            let out = self.alloc_fd();
                            let _ = writeln!(self.body, "    abs.f64 {out}, {a};");
                            return Ok((out, PolyType::F64));
                        }
                        let out = self.alloc_rd();
                        let _ = writeln!(self.body, "    abs.s64 {out}, {a};");
                        return Ok((out, PolyType::I64));
                    }
                    "exp" | "math.exp" if args.len() == 1 => {
                        let (a, t) = self.emit_expr(&args[0])?;
                        let af = self.coerce_to_new(&a, t, PolyType::F64);
                        let fa = self.alloc_f32();
                        let flog2e = self.alloc_f32();
                        let fb = self.alloc_f32();
                        let out = self.alloc_fd();
                        let _ = writeln!(self.body, "    cvt.rn.f32.f64 {fa}, {af};");
                        let _ = writeln!(self.body, "    mov.f32 {flog2e}, 0f3FB8AA3B;");
                        let _ = writeln!(self.body, "    mul.f32 {fb}, {fa}, {flog2e};");
                        let _ = writeln!(self.body, "    ex2.approx.f32 {fa}, {fb};");
                        let _ = writeln!(self.body, "    cvt.f64.f32 {out}, {fa};");
                        return Ok((out, PolyType::F64));
                    }
                    _ => Err(PolyglotError::CodegenError(format!(
                        "direct PTX emitter: unsupported call '{callee}'"
                    ))),
                }
            }
            Expr::UnaryOp { op, expr: inner } => {
                let (a, t) = self.emit_expr(inner)?;
                match op {
                    UnaryOp::Neg => {
                        if t.is_float() {
                            let d = self.alloc_fd();
                            let _ = writeln!(self.body, "    neg.f64 {d}, {a};");
                            Ok((d, PolyType::F64))
                        } else {
                            let d = self.alloc_rd();
                            let _ = writeln!(self.body, "    neg.s64 {d}, {a};");
                            Ok((d, PolyType::I64))
                        }
                    }
                    UnaryOp::BitNot => {
                        let d = self.alloc_rd();
                        let _ = writeln!(self.body, "    not.b64 {d}, {a};");
                        Ok((d, PolyType::I64))
                    }
                    UnaryOp::Not => {
                        let p = self.alloc_p();
                        let d = self.alloc_rd();
                        if t.is_float() {
                            let _ = writeln!(self.body, "    setp.eq.f64 {p}, {a}, 0d0000000000000000;");
                        } else {
                            let _ = writeln!(self.body, "    setp.eq.s64 {p}, {a}, 0;");
                        }
                        let _ = writeln!(self.body, "    selp.s64 {d}, 1, 0, {p};");
                        Ok((d, PolyType::Bool))
                    }
                }
            }
            Expr::BinOp { op, lhs, rhs } => {
                // Algebraic superopt: fuse float `a * b + c` or `c + a * b` into hardware `fma.rn.f64`.
                // Strictly preserve exact 64-bit integer semantics when all operands are integer!
                if *op == BinOp::Add {
                    let fma_parts = match (&**lhs, &**rhs) {
                        (
                            Expr::BinOp {
                                op: BinOp::Mul,
                                lhs: a,
                                rhs: b,
                            },
                            c,
                        ) => Some((a, b, c)),
                        (
                            c,
                            Expr::BinOp {
                                op: BinOp::Mul,
                                lhs: a,
                                rhs: b,
                            },
                        ) => Some((a, b, c)),
                        _ => None,
                    };
                    if let Some((a, b, c)) = fma_parts {
                        let (ar, at) = self.emit_expr(a)?;
                        let (br, bt) = self.emit_expr(b)?;
                        let (cr, ct) = self.emit_expr(c)?;
                        if at.is_float() || bt.is_float() || ct.is_float() {
                            let af = self.coerce_to_new(&ar, at, PolyType::F64);
                            let bf = self.coerce_to_new(&br, bt, PolyType::F64);
                            let cf = self.coerce_to_new(&cr, ct, PolyType::F64);
                            let d = self.alloc_fd();
                            let _ = writeln!(self.body, "    fma.rn.f64 {d}, {af}, {bf}, {cf};");
                            return Ok((d, PolyType::F64));
                        }
                        // All-integer `a * b + c`: apply power-of-2 shift strength reduction + add.s64.
                        let prod = match &**b {
                            Expr::IntLit { value: k } if *k > 1 && (k & (k - 1)) == 0 => {
                                let p = self.alloc_rd();
                                let _ = writeln!(
                                    self.body,
                                    "    shl.b64 {p}, {ar}, {};",
                                    k.trailing_zeros()
                                );
                                p
                            }
                            Expr::IntLit { value: 1 } => ar,
                            _ => {
                                let p = self.alloc_rd();
                                let _ = writeln!(self.body, "    mul.lo.s64 {p}, {ar}, {br};");
                                p
                            }
                        };
                        if matches!(c, Expr::IntLit { value: 0 }) {
                            return Ok((prod, PolyType::I64));
                        }
                        let d = self.alloc_rd();
                        let _ = writeln!(self.body, "    add.s64 {d}, {prod}, {cr};");
                        return Ok((d, PolyType::I64));
                    }
                }
                let (lr, lt) = self.emit_expr(lhs)?;
                let (rr, rt) = self.emit_expr(rhs)?;
                if lt.is_float() || rt.is_float() {
                    let lf = self.coerce_to_new(&lr, lt, PolyType::F64);
                    let rf = self.coerce_to_new(&rr, rt, PolyType::F64);
                    if op.is_comparison() {
                        let cmp = match op {
                            BinOp::Eq => "eq",
                            BinOp::Ne => "ne",
                            BinOp::Lt => "lt",
                            BinOp::Le => "le",
                            BinOp::Gt => "gt",
                            BinOp::Ge => "ge",
                            _ => unreachable!(),
                        };
                        let p = self.alloc_p();
                        let d = self.alloc_rd();
                        let _ = writeln!(self.body, "    setp.{cmp}.f64 {p}, {lf}, {rf};");
                        let _ = writeln!(self.body, "    selp.s64 {d}, 1, 0, {p};");
                        return Ok((d, PolyType::Bool));
                    }
                    let d = self.alloc_fd();
                    match op {
                        BinOp::Add => {
                            let _ = writeln!(self.body, "    add.f64 {d}, {lf}, {rf};");
                        }
                        BinOp::Sub => {
                            let _ = writeln!(self.body, "    sub.f64 {d}, {lf}, {rf};");
                        }
                        BinOp::Mul => {
                            let _ = writeln!(self.body, "    mul.f64 {d}, {lf}, {rf};");
                        }
                        BinOp::Div => {
                            let _ = writeln!(self.body, "    div.rn.f64 {d}, {lf}, {rf};");
                        }
                        other => {
                            return Err(PolyglotError::CodegenError(format!(
                                "PTX unsupported float op {other:?}"
                            )));
                        }
                    }
                    Ok((d, PolyType::F64))
                } else {
                    if op.is_comparison() {
                        let cmp = match op {
                            BinOp::Eq => "eq",
                            BinOp::Ne => "ne",
                            BinOp::Lt => "lt",
                            BinOp::Le => "le",
                            BinOp::Gt => "gt",
                            BinOp::Ge => "ge",
                            _ => unreachable!(),
                        };
                        let p = self.alloc_p();
                        let d = self.alloc_rd();
                        let _ = writeln!(self.body, "    setp.{cmp}.s64 {p}, {lr}, {rr};");
                        let _ = writeln!(self.body, "    selp.s64 {d}, 1, 0, {p};");
                        return Ok((d, PolyType::Bool));
                    }
                    // Integer strength reduction: `a * k` where k > 1 and k is a power of 2 -> `shl.b64`.
                    if *op == BinOp::Mul {
                        if let Expr::IntLit { value: k } = &**rhs {
                            if *k > 1 && (k & (k - 1)) == 0 {
                                let d = self.alloc_rd();
                                let _ = writeln!(self.body, "    shl.b64 {d}, {lr}, {};", k.trailing_zeros());
                                return Ok((d, PolyType::I64));
                            }
                            if *k == 1 {
                                return Ok((lr, PolyType::I64));
                            }
                        }
                    }
                    let d = self.alloc_rd();
                    match op {
                        BinOp::Add => {
                            if matches!(&**rhs, Expr::IntLit { value: 0 }) {
                                return Ok((lr, PolyType::I64));
                            }
                            let _ = writeln!(self.body, "    add.s64 {d}, {lr}, {rr};");
                        }
                        BinOp::Sub => {
                            let _ = writeln!(self.body, "    sub.s64 {d}, {lr}, {rr};");
                        }
                        BinOp::Mul => {
                            let _ = writeln!(self.body, "    mul.lo.s64 {d}, {lr}, {rr};");
                        }
                        BinOp::Div | BinOp::FloorDiv => {
                            let _ = writeln!(self.body, "    div.s64 {d}, {lr}, {rr};");
                        }
                        BinOp::Mod | BinOp::PyMod => {
                            let _ = writeln!(self.body, "    rem.s64 {d}, {lr}, {rr};");
                        }
                        BinOp::BitAnd => {
                            let _ = writeln!(self.body, "    and.b64 {d}, {lr}, {rr};");
                        }
                        BinOp::BitOr => {
                            let _ = writeln!(self.body, "    or.b64 {d}, {lr}, {rr};");
                        }
                        BinOp::BitXor => {
                            let _ = writeln!(self.body, "    xor.b64 {d}, {lr}, {rr};");
                        }
                        BinOp::Shl => {
                            let sh = self.alloc_r();
                            let _ = writeln!(self.body, "    cvt.u32.u64 {sh}, {rr};");
                            let _ = writeln!(self.body, "    shl.b64 {d}, {lr}, {sh};");
                        }
                        BinOp::Shr => {
                            let sh = self.alloc_r();
                            let _ = writeln!(self.body, "    cvt.u32.u64 {sh}, {rr};");
                            let _ = writeln!(self.body, "    shr.s64 {d}, {lr}, {sh};");
                        }
                        BinOp::UShr => {
                            let sh = self.alloc_r();
                            let _ = writeln!(self.body, "    cvt.u32.u64 {sh}, {rr};");
                            let _ = writeln!(self.body, "    shr.u64 {d}, {lr}, {sh};");
                        }
                        other => {
                            return Err(PolyglotError::CodegenError(format!(
                                "PTX unsupported int op {other:?}"
                            )));
                        }
                    }
                    Ok((d, PolyType::I64))
                }
            }
            Expr::Index { base, index } => {
                let (base_reg, base_ty) = self.emit_expr(base)?;
                let (idx_reg, idx_ty) = self.emit_expr(index)?;
                let idx64 = self.coerce_to_new(&idx_reg, idx_ty, PolyType::I64);
                let elem_sz = base_ty.elem_byte_size().unwrap_or(8);
                let off = self.alloc_rd();
                let addr = self.alloc_rd();
                if elem_sz == 8 {
                    let _ = writeln!(self.body, "    shl.b64 {off}, {idx64}, 3;");
                } else if elem_sz == 4 {
                    let _ = writeln!(self.body, "    shl.b64 {off}, {idx64}, 2;");
                } else {
                    let _ = writeln!(self.body, "    mov.b64 {off}, {idx64};");
                }
                let _ = writeln!(self.body, "    add.s64 {addr}, {base_reg}, {off};");
                match base_ty {
                    PolyType::PtrI64 => {
                        let d = self.alloc_rd();
                        let _ = writeln!(self.body, "    ld.global.s64 {d}, [{addr}];");
                        Ok((d, PolyType::I64))
                    }
                    PolyType::PtrF64 => {
                        let d = self.alloc_fd();
                        let _ = writeln!(self.body, "    ld.global.f64 {d}, [{addr}];");
                        Ok((d, PolyType::F64))
                    }
                    PolyType::PtrU8 => {
                        let d = self.alloc_rd();
                        let _ = writeln!(self.body, "    ld.global.u8 {d}, [{addr}];");
                        Ok((d, PolyType::I64))
                    }
                    other => Err(PolyglotError::CodegenError(format!(
                        "PTX index load unsupported for {other:?}"
                    ))),
                }
            }
            Expr::Cast { expr, target } => {
                let (reg, ty) = self.emit_expr(expr)?;
                let dst_ty = if target.is_float() {
                    PolyType::F64
                } else {
                    PolyType::I64
                };
                Ok((self.coerce_to_new(&reg, ty, dst_ty), dst_ty))
            }
            Expr::Select {
                cond,
                then_expr,
                else_expr,
            } => {
                let pred = self.emit_cond_pred(cond)?;
                let (tr, tty) = self.emit_expr(then_expr)?;
                let (er, ety) = self.emit_expr(else_expr)?;
                if tty.is_float() || ety.is_float() {
                    let tf = self.coerce_to_new(&tr, tty, PolyType::F64);
                    let ef = self.coerce_to_new(&er, ety, PolyType::F64);
                    let d = self.alloc_fd();
                    let _ = writeln!(self.body, "    selp.f64 {d}, {tf}, {ef}, {pred};");
                    Ok((d, PolyType::F64))
                } else {
                    let ti = self.coerce_to_new(&tr, tty, PolyType::I64);
                    let ei = self.coerce_to_new(&er, ety, PolyType::I64);
                    let d = self.alloc_rd();
                    let _ = writeln!(self.body, "    selp.s64 {d}, {ti}, {ei}, {pred};");
                    Ok((d, PolyType::I64))
                }
            }
            other => Err(PolyglotError::CodegenError(format!(
                "direct PTX emitter unsupported expr {other:?}"
            ))),
        }
    }
}

fn emit_ptx_kernel(out: &mut String, func: &PolyFunction) -> Result<()> {
    let mut ctx = PtxFnCtx::new();
    let mut param_decls = Vec::new();
    for p in &func.params {
        let ptx_ty = if p.ty.is_float() { ".f64" } else { ".u64" };
        let pname = format!("param_{}", p.name);
        param_decls.push(format!("    .param {ptx_ty} {pname}"));
        if p.ty.is_float() {
            let r = ctx.alloc_fd();
            let _ = writeln!(ctx.body, "    ld.param.f64 {r}, [{pname}];");
            ctx.locals.insert(p.name.clone(), (r, PolyType::F64));
        } else {
            let r = ctx.alloc_rd();
            let _ = writeln!(ctx.body, "    ld.param.u64 {r}, [{pname}];");
            ctx.locals.insert(p.name.clone(), (r, p.ty));
        }
    }
    for s in &func.body {
        ctx.emit_stmt(s)?;
    }
    let _ = writeln!(ctx.body, "    ret;");

    let _ = writeln!(out, ".visible .entry {}(", func.name);
    let _ = writeln!(out, "{}", param_decls.join(",\n"));
    let _ = writeln!(out, ") {{");
    let _ = writeln!(out, "    .reg .b64 %rd<{}>;", ctx.next_rd + 1);
    let _ = writeln!(out, "    .reg .b32 %r<{}>;", ctx.next_r + 1);
    let _ = writeln!(out, "    .reg .f64 %fd<{}>;", ctx.next_fd + 1);
    let _ = writeln!(out, "    .reg .f32 %f<{}>;", ctx.next_f32 + 1);
    let _ = writeln!(out, "    .reg .pred %p<{}>;", ctx.next_p + 1);
    out.push_str(&ctx.body);
    let _ = writeln!(out, "}}\n");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Param, SourceLang};
    use std::process::Command;

    #[test]
    fn test_direct_ptx_sm120_saxpy_no_llc_and_ptxas_valid() {
        // y[gid] = a * x[gid] + y[gid] when gid < n
        let mut m = PolyModule::new("direct_ptx_saxpy");
        m.functions.push(PolyFunction {
            name: "axon_daxpy_kernel".into(),
            source_lang: SourceLang::PolyIr,
            params: vec![
                Param::new("x", PolyType::PtrF64),
                Param::new("y", PolyType::PtrF64),
                Param::new("a", PolyType::F64),
                Param::new("n", PolyType::I64),
            ],
            ret_type: PolyType::Void,
            noalias: true,
            pure: false,
            fast_math: false,
            gpu_kernel: true,
            body: vec![
                Stmt::VarDecl {
                    name: "gid".into(),
                    ty: Some(PolyType::I64),
                    init: Expr::Call {
                        callee: "gpu_global_id_x".into(),
                        args: vec![],
                    },
                },
                Stmt::If {
                    cond: Expr::bin(BinOp::Lt, Expr::var("gid"), Expr::var("n")),
                    then_body: vec![Stmt::IndexAssign {
                        array: "y".into(),
                        index: Expr::var("gid"),
                        value: Expr::bin(
                            BinOp::Add,
                            Expr::bin(
                                BinOp::Mul,
                                Expr::var("a"),
                                Expr::Index {
                                    base: Box::new(Expr::var("x")),
                                    index: Box::new(Expr::var("gid")),
                                },
                            ),
                            Expr::Index {
                                base: Box::new(Expr::var("y")),
                                index: Box::new(Expr::var("gid")),
                            },
                        ),
                    }],
                    else_body: vec![],
                },
            ],
        });

        let art = emit_direct_ptx(&m, "sm_120").expect("emit direct PTX");
        assert!(art.external_tools_invoked.is_empty());
        assert!(art.ptx_text.contains(".target sm_120"));
        assert!(art.ptx_text.contains(".visible .entry axon_daxpy_kernel"));

        let ptxas_opt = std::env::var("AXON_PTXAS")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.is_file())
            .or_else(|| {
                ["/usr/local/cuda/bin/ptxas", "/usr/bin/ptxas"]
                    .iter()
                    .map(std::path::PathBuf::from)
                    .find(|p| p.is_file())
            });
        if let Some(ptxas) = ptxas_opt {
            let ptx_path = std::env::temp_dir().join(format!(
                "axon_direct_ptx_{}.ptx",
                std::process::id()
            ));
            let cubin_path = std::env::temp_dir().join(format!(
                "axon_direct_ptx_{}.cubin",
                std::process::id()
            ));
            std::fs::write(&ptx_path, &art.ptx_text).unwrap();
            let out = Command::new(ptxas)
                .args([
                    "--gpu-name",
                    "sm_120",
                    "-O3",
                    ptx_path.to_str().unwrap(),
                    "-o",
                    cubin_path.to_str().unwrap(),
                ])
                .output()
                .unwrap();
            let _ = std::fs::remove_file(&ptx_path);
            let _ = std::fs::remove_file(&cubin_path);
            assert!(
                out.status.success(),
                "ptxas rejected direct sm_120 PTX:\n{}\nPTX:\n{}",
                String::from_utf8_lossy(&out.stderr),
                art.ptx_text
            );
        }
    }

    #[test]
    fn test_ptx_select_and_cast_dcfr_kernel() {
        let py_src = "\
def dcfr_step(regret: list[float], strat_sum: list[float], strat: list[float], n: int, weight: float) -> float:
    i: int = 0
    s: float = 0.0
    while i < n:
        r: float = regret[i]
        p: float = r if r > 0.0 else 0.0
        strat[i] = p
        s += p
        i += 1
    i = 0
    while i < n:
        if s > 1e-12:
            strat[i] = strat[i] / s
        else:
            strat[i] = 1.0 / float(n)
        strat_sum[i] += weight * strat[i]
        i += 1
    return s
";
        let m = crate::frontend_python::parse_python("dcfr_ptx", py_src)
            .expect("parse python dcfr");
        let art = emit_direct_ptx(&m, "sm_120").expect("emit sm_120 PTX for select/cast");
        assert!(art.ptx_text.contains(".target sm_120"));
        assert!(art.ptx_text.contains("selp.f64"));
        assert!(art.ptx_text.contains("cvt.rn.f64.s64"));
    }

    #[test]
    fn test_ptx_math_sqrt_abs_and_exp() {
        let py_src = "\
def f(x: float) -> float:
    a: float = abs(x)
    b: float = exp(x)
    c: float = sqrt(x)
    return a + b + c
";
        let m = crate::frontend_python::parse_python("ptx_math_kern", py_src)
            .expect("parse python math fn");
        let art = emit_direct_ptx(&m, "sm_120").expect("emit sm_120 PTX for math fn");
        assert!(art.ptx_text.contains(".target sm_120"));
        assert!(art.ptx_text.contains("sqrt.rn.f64"));
        assert!(art.ptx_text.contains("abs.f64"));
        assert!(art.ptx_text.contains("ex2.approx.f32"));
    }

    #[test]
    fn test_ptx_superopt_fma_and_strength_reduce() {
        let py_src = "\
def superopt_kern(a: list[float], b: list[float], c: list[float], out: list[float], n: int) -> int:
    i: int = 0
    while i < n:
        idx: int = i * 64 + 0
        out[idx] = a[i] * b[i] + c[i]
        i += 1
    return 0
";
        let m = crate::frontend_python::parse_python("ptx_superopt_kern", py_src)
            .expect("parse python superopt fn");
        let art = emit_direct_ptx(&m, "sm_120").expect("emit sm_120 PTX for superopt fn");
        assert!(
            art.ptx_text.contains("fma.rn.f64"),
            "missing fma.rn.f64 in:\n{}",
            art.ptx_text
        );
        assert!(
            art.ptx_text.contains("shl.b64"),
            "missing shl.b64 in:\n{}",
            art.ptx_text
        );
        // `i * 64` must be strength-reduced to `shl.b64 ..., 6`, not `mul.lo.s64`
        assert!(
            !art.ptx_text.contains("mul.lo.s64"),
            "unexpected mul.lo.s64 in:\n{}",
            art.ptx_text
        );

        if let Some(ptxas) = std::env::var("AXON_PTXAS")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.is_file())
            .or_else(|| {
                ["/usr/local/cuda/bin/ptxas", "/usr/bin/ptxas"]
                    .iter()
                    .map(std::path::PathBuf::from)
                    .find(|p| p.is_file())
            })
        {
            let ptx_path =
                std::env::temp_dir().join(format!("axon_superopt_ptx_{}.ptx", std::process::id()));
            let cubin_path =
                std::env::temp_dir().join(format!("axon_superopt_ptx_{}.cubin", std::process::id()));
            std::fs::write(&ptx_path, &art.ptx_text).unwrap();
            let out = Command::new(ptxas)
                .args([
                    "--gpu-name",
                    "sm_120",
                    "-O3",
                    ptx_path.to_str().unwrap(),
                    "-o",
                    cubin_path.to_str().unwrap(),
                ])
                .output()
                .unwrap();
            let _ = std::fs::remove_file(&ptx_path);
            let _ = std::fs::remove_file(&cubin_path);
            assert!(
                out.status.success(),
                "ptxas rejected superopt PTX:\n{}\nPTX:\n{}",
                String::from_utf8_lossy(&out.stderr),
                art.ptx_text
            );
        }
    }
}
