//! Clean-slate, zero-LLVM, zero-`clang` native x86_64 machine-code backend for Axon Polyglot IR.
//!
//! Pipeline (100% pure Rust, ZERO external compiler/assembler/linker processes):
//!   1. `optimize_poly_module`: IR constant folding, algebraic strength reduction, dead-branch elimination.
//!   2. `compile_module_to_x86_64`: Direct lowering from `PolyModule` -> System V AMD64 x86_64 machine code
//!      (i64/i32/u32/bool/f64/f32 scalars, raw pointer indexing, if/else, while, for-range, break/continue,
//!      direct inter-function calls & recursion, and hardware SSE2 `sqrtsd` / math intrinsics).
//!   3. `NativeJitModule`: W^X-safe in-memory `mmap` + `mprotect(PROT_READ|PROT_EXEC)` runner for instant
//!      zero-subprocess execution and `WrongAcc == 0` differential verification.

use std::collections::HashMap;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{PolyglotError, Result};
use crate::ir::{BinOp, Expr, PolyFunction, PolyModule, PolyType, Stmt, UnaryOp};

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

/// Pure-Rust IR optimizer: constant folding, algebraic simplification, strength reduction, dead branches.
pub fn optimize_poly_module(module: &PolyModule) -> (PolyModule, usize) {
    let mut folds = 0usize;
    let mut out = module.clone();
    for f in &mut out.functions {
        let mut int_vars: HashMap<String, bool> = HashMap::new();
        for p in &f.params {
            int_vars.insert(p.name.clone(), p.ty.is_int());
        }
        f.body = opt_stmts(&f.body, &mut int_vars, &mut folds);
    }
    (out, folds)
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

fn opt_stmts(stmts: &[Stmt], int_vars: &mut HashMap<String, bool>, folds: &mut usize) -> Vec<Stmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        match s {
            Stmt::VarDecl { name, ty, init } => {
                let opt_init = opt_expr(init, int_vars, folds);
                let is_int = ty
                    .map(|t| t.is_int())
                    .unwrap_or_else(|| is_pure_int_expr(&opt_init, int_vars));
                int_vars.insert(name.clone(), is_int);
                out.push(Stmt::VarDecl {
                    name: name.clone(),
                    ty: *ty,
                    init: opt_init,
                });
            }
            Stmt::Assign { name, value } => {
                let opt_val = opt_expr(value, int_vars, folds);
                if !int_vars.contains_key(name) {
                    int_vars.insert(name.clone(), is_pure_int_expr(&opt_val, int_vars));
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
                index: opt_expr(index, int_vars, folds),
                value: opt_expr(value, int_vars, folds),
            }),
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let c = opt_expr(cond, int_vars, folds);
                match c {
                    Expr::BoolLit { value: true } => {
                        *folds += 1;
                        out.extend(opt_stmts(then_body, int_vars, folds));
                    }
                    Expr::BoolLit { value: false } => {
                        *folds += 1;
                        out.extend(opt_stmts(else_body, int_vars, folds));
                    }
                    other => out.push(Stmt::If {
                        cond: other,
                        then_body: opt_stmts(then_body, int_vars, folds),
                        else_body: opt_stmts(else_body, int_vars, folds),
                    }),
                }
            }
            Stmt::While { cond, body } => {
                let c = opt_expr(cond, int_vars, folds);
                if matches!(c, Expr::BoolLit { value: false }) {
                    *folds += 1;
                } else {
                    out.push(Stmt::While {
                        cond: c,
                        body: opt_stmts(body, int_vars, folds),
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
                int_vars.insert(var.clone(), true);
                out.push(Stmt::ForRange {
                    var: var.clone(),
                    start: opt_expr(start, int_vars, folds),
                    end: opt_expr(end, int_vars, folds),
                    step: step.as_ref().map(|e| opt_expr(e, int_vars, folds)),
                    body: opt_stmts(body, int_vars, folds),
                });
            }
            Stmt::Return { value } => {
                out.push(Stmt::Return {
                    value: value.as_ref().map(|e| opt_expr(e, int_vars, folds)),
                });
                break; // dead code after unconditional return
            }
            Stmt::ExprStmt { expr } => out.push(Stmt::ExprStmt {
                expr: opt_expr(expr, int_vars, folds),
            }),
            other => out.push(other.clone()),
        }
    }
    out
}

fn opt_expr(expr: &Expr, int_vars: &HashMap<String, bool>, folds: &mut usize) -> Expr {
    match expr {
        Expr::UnaryOp { op, expr: inner } => {
            let e = opt_expr(inner, int_vars, folds);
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
            let l = opt_expr(lhs, int_vars, folds);
            let r = opt_expr(rhs, int_vars, folds);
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
                _ => {}
            }
            Expr::BinOp {
                op: *op,
                lhs: Box::new(l),
                rhs: Box::new(r),
            }
        }
        Expr::Call { callee, args } => Expr::Call {
            callee: callee.clone(),
            args: args.iter().map(|a| opt_expr(a, int_vars, folds)).collect(),
        },
        Expr::Index { base, index } => Expr::Index {
            base: Box::new(opt_expr(base, int_vars, folds)),
            index: Box::new(opt_expr(index, int_vars, folds)),
        },
        Expr::Cast { expr: e, target } => Expr::Cast {
            expr: Box::new(opt_expr(e, int_vars, folds)),
            target: *target,
        },
        Expr::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            let c = opt_expr(cond, int_vars, folds);
            match c {
                Expr::BoolLit { value: true } => {
                    *folds += 1;
                    opt_expr(then_expr, int_vars, folds)
                }
                Expr::BoolLit { value: false } => {
                    *folds += 1;
                    opt_expr(else_expr, int_vars, folds)
                }
                other => Expr::Select {
                    cond: Box::new(other),
                    then_expr: Box::new(opt_expr(then_expr, int_vars, folds)),
                    else_expr: Box::new(opt_expr(else_expr, int_vars, folds)),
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

    pub fn mov_r64_imm64(&mut self, reg: Reg64, imm: u64) {
        let r = reg as u8;
        let rex = 0x48 | ((r >> 3) & 1);
        self.emit(&[rex, 0xB8 + (r & 7)]);
        self.emit_u64(imm);
    }

    pub fn mov_r64_r64(&mut self, dst: Reg64, src: Reg64) {
        let d = dst as u8;
        let s = src as u8;
        let rex = 0x48 | (((s >> 3) & 1) << 2) | ((d >> 3) & 1);
        let modrm = 0xC0 | ((s & 7) << 3) | (d & 7);
        self.emit(&[rex, 0x89, modrm]);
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
}

fn scan_expr_weights(expr: &Expr, weight: usize, weights: &mut HashMap<String, usize>, float_vars: &mut std::collections::HashSet<String>) {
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
        Expr::Select { cond, then_expr, else_expr } => {
            scan_expr_weights(cond, weight, weights, float_vars);
            scan_expr_weights(then_expr, weight, weights, float_vars);
            scan_expr_weights(else_expr, weight, weights, float_vars);
        }
        _ => {}
    }
}

fn expr_might_be_float(
    expr: &Expr,
    float_vars: &std::collections::HashSet<String>,
    float_ptr_vars: &std::collections::HashSet<String>,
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
        Expr::Call { callee, .. } => {
            matches!(callee.as_str(), "sqrt" | "fabs")
                || fn_sigs
                    .get(callee)
                    .map(|(_, rt)| rt.is_float())
                    .unwrap_or(false)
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
    float_vars: &mut std::collections::HashSet<String>,
    float_ptr_vars: &std::collections::HashSet<String>,
    fn_sigs: &HashMap<String, (Vec<PolyType>, PolyType)>,
) {
    for s in stmts {
        match s {
            Stmt::VarDecl { name, ty, init } => {
                if ty
                    .map(|t| t.is_float())
                    .unwrap_or_else(|| expr_might_be_float(init, float_vars, float_ptr_vars, fn_sigs))
                {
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
            Stmt::IndexAssign { array, index, value } => {
                *weights.entry(array.clone()).or_insert(0) += weight;
                scan_expr_weights(index, weight, weights, float_vars);
                scan_expr_weights(value, weight, weights, float_vars);
            }
            Stmt::If { cond, then_body, else_body } => {
                scan_expr_weights(cond, weight, weights, float_vars);
                scan_stmts_weights(then_body, weight, weights, float_vars, float_ptr_vars, fn_sigs);
                scan_stmts_weights(else_body, weight, weights, float_vars, float_ptr_vars, fn_sigs);
            }
            Stmt::While { cond, body } => {
                let lw = weight.saturating_mul(10);
                scan_expr_weights(cond, lw, weights, float_vars);
                scan_stmts_weights(body, lw, weights, float_vars, float_ptr_vars, fn_sigs);
            }
            Stmt::ForRange { var, start, end, step, body } => {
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

/// Linear-scan frequency-weighted register allocator assigning hot integer/pointer locals to
/// System V AMD64 callee-saved registers (`RBX, R12, R13, R14, R15`).
fn plan_register_allocations(
    func: &PolyFunction,
    fn_sigs: &HashMap<String, (Vec<PolyType>, PolyType)>,
) -> HashMap<String, Reg64> {
    let mut weights: HashMap<String, usize> = HashMap::new();
    let mut float_vars: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut float_ptr_vars: std::collections::HashSet<String> = std::collections::HashSet::new();
    for p in &func.params {
        if p.ty.is_float() {
            float_vars.insert(p.name.clone());
        } else {
            if matches!(p.ty, PolyType::PtrF64 | PolyType::PtrF32) {
                float_ptr_vars.insert(p.name.clone());
            }
            *weights.entry(p.name.clone()).or_insert(0) += 1;
        }
    }
    scan_stmts_weights(&func.body, 1, &mut weights, &mut float_vars, &float_ptr_vars, fn_sigs);
    let mut cands: Vec<(String, usize)> = weights
        .into_iter()
        .filter(|(name, w)| *w >= 2 && !float_vars.contains(name))
        .collect();
    cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut plan = HashMap::new();
    for ((name, _), &reg) in cands.into_iter().zip(CALLEE_SAVED_POOL.iter()) {
        plan.insert(name, reg);
    }
    plan
}

struct FnCompiler<'a> {
    asm: &'a mut X86Asm,
    fn_sigs: &'a HashMap<String, (Vec<PolyType>, PolyType)>,
    call_patches: &'a mut Vec<(usize, String)>,
    reg_plan: HashMap<String, Reg64>,
    saved_callee_regs: Vec<(Reg64, i32)>,
    locals: HashMap<String, (LocalLoc, PolyType)>,
    next_slot: i32, // negative offset from rbp, e.g. -8, -16, ...
    loops: Vec<LoopCtx>,
    ret_type: PolyType,
}

impl<'a> FnCompiler<'a> {
    fn alloc_slot(&mut self) -> i32 {
        self.next_slot -= 8;
        self.next_slot
    }

    fn alloc_local(&mut self, name: &str, ty: PolyType) -> LocalLoc {
        if let Some((loc, _)) = self.locals.get(name) {
            return *loc;
        }
        let loc = if !ty.is_float() {
            if let Some(&reg) = self.reg_plan.get(name) {
                LocalLoc::Reg(reg)
            } else {
                LocalLoc::Stack(self.alloc_slot())
            }
        } else {
            LocalLoc::Stack(self.alloc_slot())
        };
        self.locals.insert(name.to_string(), (loc, ty));
        loc
    }

    fn store_local_r64(&mut self, loc: LocalLoc, src: Reg64) {
        match loc {
            LocalLoc::Reg(r) => {
                if r != src {
                    self.asm.mov_r64_r64(r, src);
                }
            }
            LocalLoc::Stack(slot) => self.asm.store_rbp_r64(slot, src),
        }
    }

    fn load_local_r64(&mut self, dst: Reg64, loc: LocalLoc) {
        match loc {
            LocalLoc::Reg(r) => {
                if dst != r {
                    self.asm.mov_r64_r64(dst, r);
                }
            }
            LocalLoc::Stack(slot) => self.asm.load_rbp_r64(dst, slot),
        }
    }

    fn emit_epilogue(&mut self) {
        for &(reg, slot) in self.saved_callee_regs.iter().rev() {
            self.asm.load_rbp_r64(reg, slot);
        }
        self.asm.leave_ret();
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
            Expr::UnaryOp { op, expr } => !matches!(op, UnaryOp::Not) && self.expr_may_be_float(expr),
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
            Expr::Select { then_expr, else_expr, .. } => {
                self.expr_may_be_float(then_expr) || self.expr_may_be_float(else_expr)
            }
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
                if let Some((_, rt)) = self.fn_sigs.get(callee) {
                    *rt
                } else if matches!(callee.as_str(), "sqrt" | "fabs") {
                    PolyType::F64
                } else if matches!(callee.as_str(), "abs" | "min" | "max") {
                    args.first()
                        .map(|a| self.infer_expr_type(a))
                        .unwrap_or(PolyType::I64)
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

    fn compile_fn(&mut self, func: &PolyFunction) -> Result<()> {
        self.asm.push_rbp();
        self.asm.mov_rbp_rsp();
        let frame_patch = self.asm.sub_rsp_imm32(0);

        // Save any callee-saved registers used by the linear-scan allocator (System V AMD64 ABI)
        let mut used_regs: Vec<Reg64> = self.reg_plan.values().copied().collect();
        used_regs.sort_by_key(|r| *r as u8);
        used_regs.dedup();
        for r in used_regs {
            let save_slot = self.alloc_slot();
            self.asm.store_rbp_r64(save_slot, r);
            self.saved_callee_regs.push((r, save_slot));
        }

        // Spill System V AMD64 incoming register args into dedicated locals (register or stack)
        let mut int_idx = 0usize;
        let mut flt_idx = 0usize;
        let mut stack_arg_off = 16i32;
        for p in &func.params {
            let loc = self.alloc_local(&p.name, p.ty);
            if p.ty.is_float() {
                let slot = match loc {
                    LocalLoc::Stack(s) => s,
                    LocalLoc::Reg(_) => self.alloc_slot(),
                };
                if flt_idx < 8 {
                    if p.ty == PolyType::F32 {
                        // Promote incoming f32 in xmmN to f64 for uniform internal arithmetic
                        if flt_idx > 0 {
                            // movss xmm0, xmmN
                            self.asm.emit(&[0xF3, 0x0F, 0x10, 0xC0 | (flt_idx as u8)]);
                        }
                        self.asm.cvtss2sd_xmm0();
                        self.asm.store_rbp_xmm(slot, 0);
                    } else {
                        self.asm.store_rbp_xmm(slot, flt_idx as u8);
                    }
                    flt_idx += 1;
                } else {
                    self.asm.load_rbp_r64(Reg64::Rax, stack_arg_off);
                    self.asm.store_rbp_r64(slot, Reg64::Rax);
                    stack_arg_off += 8;
                }
            } else if int_idx < 6 {
                let reg = ARG_INT_REGS[int_idx];
                if p.ty == PolyType::I32 {
                    // Sign-extend incoming 32-bit int to 64-bit in RAX
                    self.asm.mov_r64_r64(Reg64::Rax, reg);
                    self.asm.emit(&[0x48, 0x63, 0xC0]); // movsxd rax, eax
                    self.store_local_r64(loc, Reg64::Rax);
                } else if p.ty == PolyType::U32 {
                    self.asm.mov_r64_r64(Reg64::Rax, reg);
                    self.asm.emit(&[0x89, 0xC0]); // mov eax, eax (zero-extend to 64-bit)
                    self.store_local_r64(loc, Reg64::Rax);
                } else {
                    self.store_local_r64(loc, reg);
                }
                int_idx += 1;
            } else {
                self.asm.load_rbp_r64(Reg64::Rax, stack_arg_off);
                self.store_local_r64(loc, Reg64::Rax);
                stack_arg_off += 8;
            }
        }

        for stmt in &func.body {
            self.compile_stmt(stmt)?;
        }

        // Default fallthrough return 0 / 0.0
        if self.ret_type.is_float() {
            self.asm.emit(&[0x66, 0x0F, 0x57, 0xC0]); // xorpd xmm0, xmm0
        } else {
            self.asm.emit(&[0x48, 0x31, 0xC0]); // xor rax, rax
        }
        self.emit_epilogue();

        // Patch stack frame size rounded up to 16-byte alignment
        let used = (-self.next_slot).max(0);
        let aligned = (used + 15) & !15;
        self.asm.patch_i32(frame_patch, aligned);
        Ok(())
    }

    fn compile_stmt(&mut self, stmt: &Stmt) -> Result<()> {
        match stmt {
            Stmt::VarDecl { name, ty, init } => {
                let expr_ty = self.infer_expr_type(init);
                let final_ty = ty.unwrap_or(expr_ty);
                let slot = self.alloc_local(name, final_ty);
                let got_ty = self.compile_expr(init)?;
                self.coerce_and_store(slot, got_ty, final_ty);
                Ok(())
            }
            Stmt::Assign { name, value } => {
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
                let idx_ty = self.compile_expr(index)?;
                if idx_ty.is_float() {
                    self.asm.cvttsd2si_rax_xmm0();
                }
                let idx_slot = self.alloc_slot();
                self.asm.store_rbp_r64(idx_slot, Reg64::Rax);

                let val_ty = self.compile_expr(value)?;
                self.load_local_r64(Reg64::Rdx, arr_loc);
                self.asm.load_rbp_r64(Reg64::Rcx, idx_slot);
                match arr_ty {
                    PolyType::PtrI64 => {
                        if val_ty.is_float() {
                            self.asm.cvttsd2si_rax_xmm0();
                        }
                        self.asm.emit(&[0x48, 0x89, 0x04, 0xCA]); // mov [rdx + rcx*8], rax
                    }
                    PolyType::PtrI32 => {
                        if val_ty.is_float() {
                            self.asm.cvttsd2si_rax_xmm0();
                        }
                        self.asm.emit(&[0x89, 0x04, 0x8A]); // mov [rdx + rcx*4], eax
                    }
                    PolyType::PtrU8 => {
                        if val_ty.is_float() {
                            self.asm.cvttsd2si_rax_xmm0();
                        }
                        self.asm.emit(&[0x88, 0x04, 0x0A]); // mov [rdx + rcx*1], al
                    }
                    PolyType::PtrF64 => {
                        if !val_ty.is_float() {
                            self.asm.cvtsi2sd_xmm0_rax();
                        }
                        self.asm.emit(&[0xF2, 0x0F, 0x11, 0x04, 0xCA]); // movsd [rdx + rcx*8], xmm0
                    }
                    PolyType::PtrF32 => {
                        if !val_ty.is_float() {
                            self.asm.cvtsi2sd_xmm0_rax();
                        }
                        self.asm.cvtsd2ss_xmm0();
                        self.asm.emit(&[0xF3, 0x0F, 0x11, 0x04, 0x8A]); // movss [rdx + rcx*4], xmm0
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
                self.compile_cond_to_rax(cond)?;
                self.asm.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
                let jz_else = self.asm.jcc_rel32_placeholder(0x84); // jz else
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
                let loop_head = self.asm.pos();
                self.compile_cond_to_rax(cond)?;
                self.asm.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
                let jz_exit = self.asm.jcc_rel32_placeholder(0x84);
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
                Ok(())
            }
            Stmt::ForRange {
                var,
                start,
                end,
                step,
                body,
            } => {
                let var_loc = self.alloc_local(var, PolyType::I64);
                let st_ty = self.compile_expr(start)?;
                if st_ty.is_float() {
                    self.asm.cvttsd2si_rax_xmm0();
                }
                self.store_local_r64(var_loc, Reg64::Rax);

                let end_ty = self.compile_expr(end)?;
                if end_ty.is_float() {
                    self.asm.cvttsd2si_rax_xmm0();
                }
                let end_slot = self.alloc_slot();
                self.asm.store_rbp_r64(end_slot, Reg64::Rax);

                let step_slot = self.alloc_slot();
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
                // Check step direction: if step >= 0 exit when var >= end; if step < 0 exit when var <= end
                self.asm.load_rbp_r64(Reg64::Rdx, step_slot);
                self.load_local_r64(Reg64::Rax, var_loc);
                self.asm.load_rbp_r64(Reg64::Rcx, end_slot);
                self.asm.emit(&[0x48, 0x85, 0xD2]); // test rdx, rdx
                let jns_pos = self.asm.jcc_rel32_placeholder(0x89); // jns pos_step
                // Negative step: exit if rax <= rcx
                self.asm.emit(&[0x48, 0x39, 0xC8]); // cmp rax, rcx
                let jle_exit = self.asm.jcc_rel32_placeholder(0x8E);
                let jmp_body = self.asm.jmp_rel32_placeholder();
                let pos_step_pos = self.asm.pos();
                self.asm.patch_rel32(jns_pos, pos_step_pos);
                // Positive step: exit if rax >= rcx
                self.asm.emit(&[0x48, 0x39, 0xC8]); // cmp rax, rcx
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
                self.asm.emit(&[0x48, 0x01, 0xC8]); // add rax, rcx
                self.store_local_r64(var_loc, Reg64::Rax);
                let jmp_back = self.asm.jmp_rel32_placeholder();
                self.asm.patch_rel32(jmp_back, loop_head);

                let exit_pos = self.asm.pos();
                self.asm.patch_rel32(jge_exit, exit_pos);
                self.asm.patch_rel32(jle_exit, exit_pos);
                for bp in ctx.break_patches {
                    self.asm.patch_rel32(bp, exit_pos);
                }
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
                self.emit_epilogue();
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
            match loc {
                LocalLoc::Stack(slot) => self.asm.store_rbp_xmm(slot, 0),
                LocalLoc::Reg(r) => {
                    self.asm.movq_rax_xmm0();
                    self.asm.mov_r64_r64(r, Reg64::Rax);
                }
            }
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
            self.asm.emit(&[0x66, 0x0F, 0x57, 0xC9]); // xorpd xmm1, xmm1
            self.asm.emit(&[0x66, 0x0F, 0x2E, 0xC1]); // ucomisd xmm0, xmm1
            self.asm.emit(&[0x0F, 0x95, 0xC0]); // setne al
            self.asm.emit(&[0x0F, 0x9A, 0xC2]); // setp dl
            self.asm.emit(&[0x08, 0xD0]); // or al, dl
            self.asm.emit(&[0x48, 0x0F, 0xB6, 0xC0]); // movzx rax, al
        }
        Ok(())
    }

    /// Evaluates `expr`, placing int/ptr/bool result in `RAX` or float result in `XMM0`.
    fn compile_expr(&mut self, expr: &Expr) -> Result<PolyType> {
        match expr {
            Expr::IntLit { value } => {
                self.asm.mov_r64_imm64(Reg64::Rax, *value as u64);
                Ok(PolyType::I64)
            }
            Expr::FloatLit { value } => {
                self.asm.mov_r64_imm64(Reg64::Rax, value.to_bits());
                self.asm.movq_xmm0_rax();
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
                    match loc {
                        LocalLoc::Stack(slot) => self.asm.load_rbp_xmm(0, slot),
                        LocalLoc::Reg(r) => {
                            self.asm.mov_r64_r64(Reg64::Rax, r);
                            self.asm.movq_xmm0_rax();
                        }
                    }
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
                            self.asm.emit(&[0x48, 0x31, 0xC8]); // xor rax, rcx
                            self.asm.movq_xmm0_rax();
                            Ok(PolyType::F64)
                        } else {
                            self.asm.emit(&[0x48, 0xF7, 0xD8]); // neg rax
                            Ok(PolyType::I64)
                        }
                    }
                    UnaryOp::Not => {
                        if ty.is_float() {
                            // IEEE-754 `!x`: true iff x == 0.0 && !isnan(x) => ZF=1 && PF=0
                            self.asm.emit(&[0x66, 0x0F, 0x57, 0xC9]); // xorpd xmm1, xmm1
                            self.asm.emit(&[0x66, 0x0F, 0x2E, 0xC1]); // ucomisd xmm0, xmm1
                            self.asm.emit(&[0x0F, 0x94, 0xC0]); // sete al
                            self.asm.emit(&[0x0F, 0x9B, 0xC2]); // setnp dl
                            self.asm.emit(&[0x20, 0xD0]); // and al, dl
                            self.asm.emit(&[0x48, 0x0F, 0xB6, 0xC0]); // movzx rax, al
                        } else {
                            self.asm.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
                            self.asm.emit(&[0x0F, 0x94, 0xC0, 0x48, 0x0F, 0xB6, 0xC0]); // sete al; movzx rax, al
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
                    self.asm.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
                    let short_cc = if *op == BinOp::And { 0x84 } else { 0x85 }; // jz / jnz
                    let j_short = self.asm.jcc_rel32_placeholder(short_cc);
                    self.compile_cond_to_rax(rhs)?;
                    self.asm.emit(&[0x48, 0x85, 0xC0]);
                    self.asm.emit(&[0x0F, 0x95, 0xC0, 0x48, 0x0F, 0xB6, 0xC0]); // setne al; movzx
                    let j_done = self.asm.jmp_rel32_placeholder();
                    let short_pos = self.asm.pos();
                    self.asm.patch_rel32(j_short, short_pos);
                    self.asm.mov_r64_imm64(
                        Reg64::Rax,
                        if *op == BinOp::And { 0 } else { 1 },
                    );
                    let done_pos = self.asm.pos();
                    self.asm.patch_rel32(j_done, done_pos);
                    return Ok(PolyType::Bool);
                }

                // Zero-spill fast path for integer BinOp with i32 immediate RHS (or commutative LHS like `3 * x`)
                let imm_fast = match (lhs.as_ref(), rhs.as_ref()) {
                    (_, Expr::IntLit { value: imm })
                        if !self.expr_may_be_float(lhs)
                            && i32::try_from(*imm).is_ok() =>
                    {
                        Some((lhs.as_ref(), *imm as i32))
                    }
                    (Expr::IntLit { value: imm }, _)
                        if matches!(op, BinOp::Add | BinOp::Mul | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor)
                            && !self.expr_may_be_float(rhs)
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
                            imm > 1 && (imm as u32).is_power_of_two() && (imm as u32) <= (1u32 << 30)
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
                                    self.asm.emit(&[0x48, 0x05]); // add rax, imm32
                                    self.asm.emit_i32(imm);
                                    return Ok(PolyType::I64);
                                }
                                BinOp::Sub => {
                                    self.asm.emit(&[0x48, 0x2D]); // sub rax, imm32
                                    self.asm.emit_i32(imm);
                                    return Ok(PolyType::I64);
                                }
                                BinOp::Mul => {
                                    if imm == 3 {
                                        self.asm.emit(&[0x48, 0x8D, 0x04, 0x40]); // lea rax, [rax + rax*2]
                                    } else if imm == 5 {
                                        self.asm.emit(&[0x48, 0x8D, 0x04, 0x80]); // lea rax, [rax + rax*4]
                                    } else if imm == 9 {
                                        self.asm.emit(&[0x48, 0x8D, 0x04, 0xC0]); // lea rax, [rax + rax*8]
                                    } else {
                                        self.asm.emit(&[0x48, 0x69, 0xC0]); // imul rax, rax, imm32
                                        self.asm.emit_i32(imm);
                                    }
                                    return Ok(PolyType::I64);
                                }
                                BinOp::BitAnd => {
                                    self.asm.emit(&[0x48, 0x25]); // and rax, imm32
                                    self.asm.emit_i32(imm);
                                    return Ok(PolyType::I64);
                                }
                                BinOp::BitOr => {
                                    self.asm.emit(&[0x48, 0x0D]); // or rax, imm32
                                    self.asm.emit_i32(imm);
                                    return Ok(PolyType::I64);
                                }
                                BinOp::BitXor => {
                                    self.asm.emit(&[0x48, 0x35]); // xor rax, imm32
                                    self.asm.emit_i32(imm);
                                    return Ok(PolyType::I64);
                                }
                                BinOp::Shl => {
                                    self.asm.emit(&[0x48, 0xC1, 0xE0, imm as u8]);
                                    return Ok(PolyType::I64);
                                }
                                BinOp::Shr => {
                                    self.asm.emit(&[0x48, 0xC1, 0xF8, imm as u8]);
                                    return Ok(PolyType::I64);
                                }
                                BinOp::UShr => {
                                    self.asm.emit(&[0x48, 0xC1, 0xE8, imm as u8]);
                                    return Ok(PolyType::I64);
                                }
                                BinOp::FloorDiv => {
                                    // Two's-complement arithmetic shift == exact Python floor division by 2^s for all i64
                                    let s = (imm as u32).trailing_zeros() as u8;
                                    self.asm.emit(&[0x48, 0xC1, 0xF8, s]); // sar rax, s
                                    return Ok(PolyType::I64);
                                }
                                BinOp::PyMod => {
                                    // Two's-complement bitmask == exact Python floor modulo by 2^s for all i64
                                    let mask = imm - 1;
                                    self.asm.emit(&[0x48, 0x25]); // and rax, (2^s - 1)
                                    self.asm.emit_i32(mask);
                                    return Ok(PolyType::I64);
                                }
                                BinOp::Div => {
                                    // Exact branchless C truncating division by 2^s for all i64 (including negative & i64::MIN):
                                    // bias = (x < 0) ? (2^s - 1) : 0; return (x + bias) >> s
                                    let s = (imm as u32).trailing_zeros() as u8;
                                    self.asm.emit(&[0x48, 0x89, 0xC2]); // mov rdx, rax
                                    if s == 1 {
                                        self.asm.emit(&[0x48, 0xC1, 0xEA, 63]); // shr rdx, 63
                                        self.asm.emit(&[0x48, 0x01, 0xD0]); // add rax, rdx
                                        self.asm.emit(&[0x48, 0xD1, 0xF8]); // sar rax, 1
                                    } else {
                                        self.asm.emit(&[0x48, 0xC1, 0xFA, 63]); // sar rdx, 63
                                        self.asm.emit(&[0x48, 0x81, 0xE2]); // and rdx, (2^s - 1)
                                        self.asm.emit_i32(imm - 1);
                                        self.asm.emit(&[0x48, 0x01, 0xD0]); // add rax, rdx
                                        self.asm.emit(&[0x48, 0xC1, 0xF8, s]); // sar rax, s
                                    }
                                    return Ok(PolyType::I64);
                                }
                                BinOp::Mod => {
                                    // Exact branchless C truncating remainder by 2^s for all i64:
                                    // bias = (x < 0) ? (2^s - 1) : 0; return ((x + bias) & (2^s - 1)) - bias
                                    let s = (imm as u32).trailing_zeros() as u8;
                                    let mask = imm - 1;
                                    self.asm.emit(&[0x48, 0x89, 0xC2]); // mov rdx, rax
                                    if s == 1 {
                                        self.asm.emit(&[0x48, 0xC1, 0xEA, 63]); // shr rdx, 63
                                    } else {
                                        self.asm.emit(&[0x48, 0xC1, 0xFA, 63]); // sar rdx, 63
                                        self.asm.emit(&[0x48, 0x81, 0xE2]); // and rdx, mask
                                        self.asm.emit_i32(mask);
                                    }
                                    self.asm.emit(&[0x48, 0x01, 0xD0]); // add rax, rdx
                                    self.asm.emit(&[0x48, 0x25]); // and rax, mask
                                    self.asm.emit_i32(mask);
                                    self.asm.emit(&[0x48, 0x29, 0xD0]); // sub rax, rdx
                                    return Ok(PolyType::I64);
                                }
                                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                                    self.asm.emit(&[0x48, 0x3D]); // cmp rax, imm32
                                    self.asm.emit_i32(imm);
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

                let lt = self.compile_expr(lhs)?;
                let lhs_slot = self.alloc_slot();
                if lt.is_float() {
                    self.asm.store_rbp_xmm(lhs_slot, 0);
                } else {
                    self.asm.store_rbp_r64(lhs_slot, Reg64::Rax);
                }
                let rt = self.compile_expr(rhs)?;

                if lt.is_float() || rt.is_float() {
                    // Put lhs in xmm0, rhs in xmm1
                    if !rt.is_float() {
                        self.asm.cvtsi2sd_xmm0_rax();
                    }
                    // movapd xmm1, xmm0
                    self.asm.emit(&[0x66, 0x0F, 0x28, 0xC8]);
                    if lt.is_float() {
                        self.asm.load_rbp_xmm(0, lhs_slot);
                    } else {
                        self.asm.load_rbp_r64(Reg64::Rax, lhs_slot);
                        self.asm.cvtsi2sd_xmm0_rax();
                    }
                    match op {
                        BinOp::Add => {
                            self.asm.emit(&[0xF2, 0x0F, 0x58, 0xC1]); // addsd xmm0, xmm1
                            Ok(PolyType::F64)
                        }
                        BinOp::Sub => {
                            self.asm.emit(&[0xF2, 0x0F, 0x5C, 0xC1]); // subsd xmm0, xmm1
                            Ok(PolyType::F64)
                        }
                        BinOp::Mul => {
                            self.asm.emit(&[0xF2, 0x0F, 0x59, 0xC1]); // mulsd xmm0, xmm1
                            Ok(PolyType::F64)
                        }
                        BinOp::Div => {
                            self.asm.emit(&[0xF2, 0x0F, 0x5E, 0xC1]); // divsd xmm0, xmm1
                            Ok(PolyType::F64)
                        }
                        BinOp::Eq => {
                            // IEEE-754 NaN-safe Eq: ZF=1 && PF=0
                            self.asm.emit(&[0x66, 0x0F, 0x2E, 0xC1]); // ucomisd xmm0, xmm1
                            self.asm.emit(&[0x0F, 0x94, 0xC0]); // sete al
                            self.asm.emit(&[0x0F, 0x9B, 0xC2]); // setnp dl
                            self.asm.emit(&[0x20, 0xD0]); // and al, dl
                            self.asm.emit(&[0x48, 0x0F, 0xB6, 0xC0]); // movzx rax, al
                            Ok(PolyType::Bool)
                        }
                        BinOp::Ne => {
                            // IEEE-754 NaN-safe Ne: ZF=0 || PF=1
                            self.asm.emit(&[0x66, 0x0F, 0x2E, 0xC1]); // ucomisd xmm0, xmm1
                            self.asm.emit(&[0x0F, 0x95, 0xC0]); // setne al
                            self.asm.emit(&[0x0F, 0x9A, 0xC2]); // setp dl
                            self.asm.emit(&[0x08, 0xD0]); // or al, dl
                            self.asm.emit(&[0x48, 0x0F, 0xB6, 0xC0]); // movzx rax, al
                            Ok(PolyType::Bool)
                        }
                        BinOp::Lt => {
                            // IEEE-754 NaN-safe Lt: swap to ucomisd xmm1, xmm0 + seta (CF=0 && ZF=0)
                            self.asm.emit(&[0x66, 0x0F, 0x2E, 0xC8]); // ucomisd xmm1, xmm0
                            self.asm.emit(&[0x0F, 0x97, 0xC0, 0x48, 0x0F, 0xB6, 0xC0]);
                            Ok(PolyType::Bool)
                        }
                        BinOp::Le => {
                            // IEEE-754 NaN-safe Le: swap to ucomisd xmm1, xmm0 + setae (CF=0)
                            self.asm.emit(&[0x66, 0x0F, 0x2E, 0xC8]); // ucomisd xmm1, xmm0
                            self.asm.emit(&[0x0F, 0x93, 0xC0, 0x48, 0x0F, 0xB6, 0xC0]);
                            Ok(PolyType::Bool)
                        }
                        BinOp::Gt => {
                            // IEEE-754 NaN-safe Gt: ucomisd xmm0, xmm1 + seta (CF=0 && ZF=0)
                            self.asm.emit(&[0x66, 0x0F, 0x2E, 0xC1]); // ucomisd xmm0, xmm1
                            self.asm.emit(&[0x0F, 0x97, 0xC0, 0x48, 0x0F, 0xB6, 0xC0]);
                            Ok(PolyType::Bool)
                        }
                        BinOp::Ge => {
                            // IEEE-754 NaN-safe Ge: ucomisd xmm0, xmm1 + setae (CF=0)
                            self.asm.emit(&[0x66, 0x0F, 0x2E, 0xC1]); // ucomisd xmm0, xmm1
                            self.asm.emit(&[0x0F, 0x93, 0xC0, 0x48, 0x0F, 0xB6, 0xC0]);
                            Ok(PolyType::Bool)
                        }
                        other => Err(PolyglotError::CodegenError(format!(
                            "unsupported float binary op {other:?}"
                        ))),
                    }
                } else {
                    // Integer op: lhs -> rax, rhs -> rcx
                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rax);
                    self.asm.load_rbp_r64(Reg64::Rax, lhs_slot);
                    match op {
                        BinOp::Add => {
                            self.asm.emit(&[0x48, 0x01, 0xC8]);
                            Ok(PolyType::I64)
                        }
                        BinOp::Sub => {
                            self.asm.emit(&[0x48, 0x29, 0xC8]);
                            Ok(PolyType::I64)
                        }
                        BinOp::Mul => {
                            self.asm.emit(&[0x48, 0x0F, 0xAF, 0xC1]);
                            Ok(PolyType::I64)
                        }
                        BinOp::Div => {
                            self.asm.emit(&[0x48, 0x99, 0x48, 0xF7, 0xF9]); // cqo; idiv rcx
                            Ok(PolyType::I64)
                        }
                        BinOp::Mod => {
                            self.asm.emit(&[0x48, 0x99, 0x48, 0xF7, 0xF9]); // cqo; idiv rcx
                            self.asm.mov_r64_r64(Reg64::Rax, Reg64::Rdx);
                            Ok(PolyType::I64)
                        }
                        BinOp::FloorDiv => {
                            // Python floor div: if rem != 0 && (rem ^ rcx) < 0 { quot -= 1 }
                            self.asm.emit(&[0x48, 0x99, 0x48, 0xF7, 0xF9]); // cqo; idiv rcx
                            self.asm.emit(&[0x48, 0x85, 0xD2]); // test rdx, rdx
                            let jz_ok = self.asm.jcc_rel32_placeholder(0x84);
                            self.asm.emit(&[0x48, 0x31, 0xCA]); // xor rdx, rcx
                            self.asm.emit(&[0x48, 0x85, 0xD2]); // test rdx, rdx
                            let jns_ok = self.asm.jcc_rel32_placeholder(0x89);
                            self.asm.emit(&[0x48, 0x83, 0xE8, 0x01]); // sub rax, 1
                            let done = self.asm.pos();
                            self.asm.patch_rel32(jz_ok, done);
                            self.asm.patch_rel32(jns_ok, done);
                            Ok(PolyType::I64)
                        }
                        BinOp::PyMod => {
                            // Python floor mod: if rem != 0 && (rem ^ rcx) < 0 { rem += rcx }
                            self.asm.emit(&[0x48, 0x99, 0x48, 0xF7, 0xF9]); // cqo; idiv rcx
                            self.asm.mov_r64_r64(Reg64::Rax, Reg64::Rdx);
                            self.asm.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
                            let jz_ok = self.asm.jcc_rel32_placeholder(0x84);
                            self.asm.emit(&[0x48, 0x31, 0xCA]); // xor rdx, rcx
                            self.asm.emit(&[0x48, 0x85, 0xD2]); // test rdx, rdx
                            let jns_ok = self.asm.jcc_rel32_placeholder(0x89);
                            self.asm.emit(&[0x48, 0x01, 0xC8]); // add rax, rcx
                            let done = self.asm.pos();
                            self.asm.patch_rel32(jz_ok, done);
                            self.asm.patch_rel32(jns_ok, done);
                            Ok(PolyType::I64)
                        }
                        BinOp::BitAnd => {
                            self.asm.emit(&[0x48, 0x21, 0xC8]);
                            Ok(PolyType::I64)
                        }
                        BinOp::BitOr => {
                            self.asm.emit(&[0x48, 0x09, 0xC8]);
                            Ok(PolyType::I64)
                        }
                        BinOp::BitXor => {
                            self.asm.emit(&[0x48, 0x31, 0xC8]);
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
                            self.asm.emit(&[0x48, 0x39, 0xC8]); // cmp rax, rcx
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
            Expr::Index { base, index } => {
                let base_ty = self.compile_expr(base)?;
                let base_slot = self.alloc_slot();
                self.asm.store_rbp_r64(base_slot, Reg64::Rax);
                let idx_ty = self.compile_expr(index)?;
                if idx_ty.is_float() {
                    self.asm.cvttsd2si_rax_xmm0();
                }
                self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rax);
                self.asm.load_rbp_r64(Reg64::Rdx, base_slot);
                match base_ty {
                    PolyType::PtrI64 => {
                        self.asm.emit(&[0x48, 0x8B, 0x04, 0xCA]); // mov rax, [rdx + rcx*8]
                        Ok(PolyType::I64)
                    }
                    PolyType::PtrI32 => {
                        self.asm.emit(&[0x48, 0x63, 0x04, 0x8A]); // movsxd rax, dword [rdx + rcx*4]
                        Ok(PolyType::I64)
                    }
                    PolyType::PtrU8 => {
                        self.asm.emit(&[0x48, 0x0F, 0xB6, 0x04, 0x0A]); // movzx rax, byte [rdx + rcx*1]
                        Ok(PolyType::I64)
                    }
                    PolyType::PtrF64 => {
                        self.asm.emit(&[0xF2, 0x0F, 0x10, 0x04, 0xCA]); // movsd xmm0, [rdx + rcx*8]
                        Ok(PolyType::F64)
                    }
                    PolyType::PtrF32 => {
                        self.asm.emit(&[0xF3, 0x0F, 0x10, 0x04, 0x8A]); // movss xmm0, [rdx + rcx*4]
                        self.asm.cvtss2sd_xmm0();
                        Ok(PolyType::F64)
                    }
                    other => Err(PolyglotError::CodegenError(format!(
                        "zero-legacy x86_64 backend cannot index {other:?}"
                    ))),
                }
            }
            Expr::Cast { expr: inner, target } => {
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
                self.compile_cond_to_rax(cond)?;
                self.asm.emit(&[0x48, 0x85, 0xC0]);
                let jz_else = self.asm.jcc_rel32_placeholder(0x84);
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
                        self.asm.emit(&[0x48, 0x21, 0xC8]);
                        self.asm.movq_xmm0_rax();
                        return Ok(PolyType::F64);
                    }
                    // Branchless i64 abs: rcx = rax >> 63; rax = (rax ^ rcx) - rcx
                    self.asm.mov_r64_r64(Reg64::Rcx, Reg64::Rax);
                    self.asm.emit(&[0x48, 0xC1, 0xF9, 63]); // sar rcx, 63
                    self.asm.emit(&[0x48, 0x31, 0xC8]); // xor rax, rcx
                    self.asm.emit(&[0x48, 0x29, 0xC8]); // sub rax, rcx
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
                // Evaluate all args into temporary stack slots first
                let mut arg_slots: Vec<(i32, PolyType)> = Vec::with_capacity(args.len());
                for (arg, &pty) in args.iter().zip(param_tys.iter()) {
                    let got = self.compile_expr(arg)?;
                    let slot = self.alloc_slot();
                    self.coerce_and_store(LocalLoc::Stack(slot), got, pty);
                    arg_slots.push((slot, pty));
                }
                // Load args into System V AMD64 ABI registers (up to 6 int + 8 float)
                let mut int_idx = 0usize;
                let mut flt_idx = 0usize;
                for (slot, pty) in arg_slots {
                    if pty.is_float() {
                        if flt_idx >= 8 {
                            return Err(PolyglotError::CodegenError(
                                "zero-legacy x86_64 call supports up to 8 float args".into(),
                            ));
                        }
                        self.asm.load_rbp_xmm(flt_idx as u8, slot);
                        if pty == PolyType::F32 {
                            // Narrow f64 in xmmN -> f32 in xmmN to match System V AMD64 F32 callee ABI
                            let r = flt_idx as u8;
                            self.asm.emit(&[0xF2, 0x0F, 0x5A, 0xC0 | (r << 3) | r]);
                        }
                        flt_idx += 1;
                    } else {
                        if int_idx >= 6 {
                            return Err(PolyglotError::CodegenError(
                                "zero-legacy x86_64 call supports up to 6 integer/ptr args".into(),
                            ));
                        }
                        self.asm.load_rbp_r64(ARG_INT_REGS[int_idx], slot);
                        int_idx += 1;
                    }
                }
                let patch = self.asm.call_rel32_placeholder();
                self.call_patches.push((patch, callee.clone()));
                if ret_ty == PolyType::F32 {
                    // Promote F32 return value in xmm0 back to uniform internal f64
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
}

/// Compile a `PolyModule` directly to x86_64 machine code with ZERO LLVM, ZERO clang, ZERO external tools.
pub fn compile_module_to_x86_64(module: &PolyModule) -> Result<NativeX86Artifact> {
    let t0 = Instant::now();
    let (opt_mod, opt_folds) = optimize_poly_module(module);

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
        // Align each function entry to 16 bytes with NOPs (0x90)
        while asm.pos() % 16 != 0 {
            asm.emit(&[0x90]);
        }
        let start_off = asm.pos();
        symbols.insert(f.name.clone(), start_off);
        let reg_plan = plan_register_allocations(f, &fn_sigs);
        total_regs_allocated += reg_plan.len();
        let mut fc = FnCompiler {
            asm: &mut asm,
            fn_sigs: &fn_sigs,
            call_patches: &mut call_patches,
            reg_plan,
            saved_callee_regs: Vec::new(),
            locals: HashMap::new(),
            next_slot: 0,
            loops: Vec::new(),
            ret_type: f.ret_type,
        };
        fc.compile_fn(f)?;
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
}
