//! Tier 2B: Real ECMA-335 .NET CIL Bytecode Frontend (C# + F# -> Axon PolyIR).
//!
//! Decodes ECMA-335 Common Intermediate Language (CIL) binary method bytecode streams
//! (plus an optional `AXONCIL1` multi-method container or textual `.il` assembly wrapper)
//! directly into Axon `PolyModule` IR via symbolic evaluation-stack translation + control-flow recovery.
//!
//! Supported ECMA-335 CIL opcodes:
//! - Arguments & locals: `ldarg.0..3` (`0x02..0x05`), `ldarg.s` (`0x0E`), `starg.s` (`0x10`),
//!   `ldloc.0..3` (`0x06..0x09`), `ldloc.s` (`0x11`), `stloc.0..3` (`0x0A..0x0D`), `stloc.s` (`0x13`)
//! - Constants: `ldc.i4.m1`..`ldc.i4.8` (`0x15..0x1E`), `ldc.i4.s` (`0x1F`), `ldc.i4` (`0x20`),
//!   `ldc.i8` (`0x21`), `ldc.r4` (`0x22`), `ldc.r8` (`0x23`)
//! - Stack & arithmetic: `nop` (`0x00`), `dup` (`0x25`), `pop` (`0x26`), `add` (`0x58`),
//!   `sub` (`0x59`), `mul` (`0x5A`), `div` (`0x5B`), `rem` (`0x5D`), `and` (`0x5F`), `or` (`0x60`),
//!   `xor` (`0x61`), `shl` (`0x62`), `shr` (`0x63`), `neg` (`0x65`), `not` (`0x66`),
//!   `conv.i4`/`conv.i8`/`conv.r8` (`0x69`/`0x6A`/`0x6C`)
//! - Comparisons (`0xFE` prefix): `ceq` (`0xFE 0x01`), `cgt` (`0xFE 0x02`), `clt` (`0xFE 0x04`)
//! - Arrays: `ldelem.i8` (`0x95`), `ldelem.r8` (`0x99`), `stelem.i8` (`0x9F`), `stelem.r8` (`0xA3`)
//! - Control flow: `ret` (`0x2A`), `br.s`/`br` (`0x2B`/`0x38`), `brfalse.s`/`brtrue.s` (`0x2C`/`0x2D`),
//!   `beq.s`/`bge.s`/`bgt.s`/`ble.s`/`blt.s`/`bne.un.s` (`0x2E..0x33`), and 32-bit equivalents (`0x39..0x40`).

use std::collections::HashMap;

use crate::error::{PolyglotError, Result};
use crate::ir::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt, UnaryOp};

fn cil_err(msg: impl Into<String>) -> PolyglotError {
    PolyglotError::ParseError {
        lang: "dotnet_cil".into(),
        line: 0,
        col: 0,
        msg: msg.into(),
    }
}

/// Metadata describing one ECMA-335 CIL method body to decode into Axon `PolyFunction`.
#[derive(Debug, Clone)]
pub struct CilMethodSpec {
    pub name: String,
    pub params: Vec<(String, PolyType)>,
    pub ret_type: PolyType,
    pub local_types: Vec<PolyType>,
    pub il_bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
enum CilInstr {
    Push(Expr),
    LdArg(usize),
    StArg(usize),
    LdLoc(usize),
    StLoc(usize),
    BinOp(BinOp),
    Neg,
    BitNot,
    Cast(PolyType),
    LdElem,
    StElem,
    Dup,
    Pop,
    Br(usize),
    BrCond(bool, usize),    // true = brtrue, false = brfalse
    BrCmp(BinOp, usize),    // beq/bge/bgt/ble/blt/bne
    Ret,
}

fn decode_cil_stream(il: &[u8]) -> Result<Vec<(usize, CilInstr)>> {
    let mut out = Vec::new();
    let mut pc = 0usize;
    while pc < il.len() {
        let start = pc;
        let op = il[pc];
        pc += 1;
        let ins = match op {
            0x00 => continue, // nop
            0x02..=0x05 => CilInstr::LdArg((op - 0x02) as usize),
            0x06..=0x09 => CilInstr::LdLoc((op - 0x06) as usize),
            0x0A..=0x0D => CilInstr::StLoc((op - 0x0A) as usize),
            0x0E => {
                let a = il.get(pc).copied().ok_or_else(|| cil_err("ldarg.s EOF"))? as usize;
                pc += 1;
                CilInstr::LdArg(a)
            }
            0x10 => {
                let a = il.get(pc).copied().ok_or_else(|| cil_err("starg.s EOF"))? as usize;
                pc += 1;
                CilInstr::StArg(a)
            }
            0x11 => {
                let l = il.get(pc).copied().ok_or_else(|| cil_err("ldloc.s EOF"))? as usize;
                pc += 1;
                CilInstr::LdLoc(l)
            }
            0x13 => {
                let l = il.get(pc).copied().ok_or_else(|| cil_err("stloc.s EOF"))? as usize;
                pc += 1;
                CilInstr::StLoc(l)
            }
            0x15 => CilInstr::Push(Expr::int(-1)), // ldc.i4.m1
            0x16..=0x1E => CilInstr::Push(Expr::int((op - 0x16) as i64)), // ldc.i4.0..8
            0x1F => {
                let v = il.get(pc).copied().ok_or_else(|| cil_err("ldc.i4.s EOF"))? as i8;
                pc += 1;
                CilInstr::Push(Expr::int(v as i64))
            }
            0x20 => {
                if pc + 4 > il.len() { return Err(cil_err("ldc.i4 EOF")); }
                let v = i32::from_le_bytes([il[pc], il[pc + 1], il[pc + 2], il[pc + 3]]);
                pc += 4;
                CilInstr::Push(Expr::int(v as i64))
            }
            0x21 => {
                if pc + 8 > il.len() { return Err(cil_err("ldc.i8 EOF")); }
                let v = i64::from_le_bytes(il[pc..pc + 8].try_into().unwrap());
                pc += 8;
                CilInstr::Push(Expr::int(v))
            }
            0x22 => {
                if pc + 4 > il.len() { return Err(cil_err("ldc.r4 EOF")); }
                let v = f32::from_le_bytes(il[pc..pc + 4].try_into().unwrap());
                pc += 4;
                CilInstr::Push(Expr::float(v as f64))
            }
            0x23 => {
                if pc + 8 > il.len() { return Err(cil_err("ldc.r8 EOF")); }
                let v = f64::from_le_bytes(il[pc..pc + 8].try_into().unwrap());
                pc += 8;
                CilInstr::Push(Expr::float(v))
            }
            0x25 => CilInstr::Dup,
            0x26 => CilInstr::Pop,
            0x2A => CilInstr::Ret,
            0x2B..=0x33 => {
                let off = il.get(pc).copied().ok_or_else(|| cil_err("short branch EOF"))? as i8 as isize;
                pc += 1;
                let tgt = (pc as isize + off) as usize;
                match op {
                    0x2B => CilInstr::Br(tgt),
                    0x2C => CilInstr::BrCond(false, tgt),
                    0x2D => CilInstr::BrCond(true, tgt),
                    0x2E => CilInstr::BrCmp(BinOp::Eq, tgt),
                    0x2F => CilInstr::BrCmp(BinOp::Ge, tgt),
                    0x30 => CilInstr::BrCmp(BinOp::Gt, tgt),
                    0x31 => CilInstr::BrCmp(BinOp::Le, tgt),
                    0x32 => CilInstr::BrCmp(BinOp::Lt, tgt),
                    0x33 => CilInstr::BrCmp(BinOp::Ne, tgt),
                    _ => unreachable!(),
                }
            }
            0x38..=0x40 => {
                if pc + 4 > il.len() { return Err(cil_err("long branch EOF")); }
                let off = i32::from_le_bytes(il[pc..pc + 4].try_into().unwrap()) as isize;
                pc += 4;
                let tgt = (pc as isize + off) as usize;
                match op {
                    0x38 => CilInstr::Br(tgt),
                    0x39 => CilInstr::BrCond(false, tgt),
                    0x3A => CilInstr::BrCond(true, tgt),
                    0x3B => CilInstr::BrCmp(BinOp::Eq, tgt),
                    0x3C => CilInstr::BrCmp(BinOp::Ge, tgt),
                    0x3D => CilInstr::BrCmp(BinOp::Gt, tgt),
                    0x3E => CilInstr::BrCmp(BinOp::Le, tgt),
                    0x3F => CilInstr::BrCmp(BinOp::Lt, tgt),
                    0x40 => CilInstr::BrCmp(BinOp::Ne, tgt),
                    _ => unreachable!(),
                }
            }
            0x58 => CilInstr::BinOp(BinOp::Add),
            0x59 => CilInstr::BinOp(BinOp::Sub),
            0x5A => CilInstr::BinOp(BinOp::Mul),
            0x5B | 0x5C => CilInstr::BinOp(BinOp::Div),
            0x5D | 0x5E => CilInstr::BinOp(BinOp::Mod),
            0x5F => CilInstr::BinOp(BinOp::BitAnd),
            0x60 => CilInstr::BinOp(BinOp::BitOr),
            0x61 => CilInstr::BinOp(BinOp::BitXor),
            0x62 => CilInstr::BinOp(BinOp::Shl),
            0x63 | 0x64 => CilInstr::BinOp(BinOp::Shr),
            0x65 => CilInstr::Neg,
            0x66 => CilInstr::BitNot,
            0x69 | 0x6A | 0xD3 | 0xD4 => CilInstr::Cast(PolyType::I64),
            0x6B | 0x6C => CilInstr::Cast(PolyType::F64),
            0x90..=0x99 => CilInstr::LdElem,
            0x9C..=0xA3 => CilInstr::StElem,
            0xFE => {
                let op2 = il.get(pc).copied().ok_or_else(|| cil_err("0xFE prefix EOF"))?;
                pc += 1;
                match op2 {
                    0x01 => CilInstr::BinOp(BinOp::Eq),
                    0x02 | 0x03 => CilInstr::BinOp(BinOp::Gt),
                    0x04 | 0x05 => CilInstr::BinOp(BinOp::Lt),
                    other => return Err(cil_err(format!("unsupported CIL 0xFE 0x{other:02X} at pc={start}"))),
                }
            }
            other => return Err(cil_err(format!("unsupported CIL opcode 0x{other:02X} at pc={start}"))),
        };
        out.push((start, ins));
    }
    Ok(out)
}

fn invert_cil_cmp(op: BinOp) -> BinOp {
    match op {
        BinOp::Eq => BinOp::Ne,
        BinOp::Ne => BinOp::Eq,
        BinOp::Lt => BinOp::Ge,
        BinOp::Ge => BinOp::Lt,
        BinOp::Gt => BinOp::Le,
        BinOp::Le => BinOp::Gt,
        other => other,
    }
}

/// Lower a single `CilMethodSpec` (ECMA-335 IL byte stream) into a `PolyFunction`.
pub fn lower_cil_method(spec: &CilMethodSpec) -> Result<PolyFunction> {
    let instrs = decode_cil_stream(&spec.il_bytes)?;
    let pc_to_idx: HashMap<usize, usize> = instrs
        .iter()
        .enumerate()
        .map(|(i, (pc, _))| (*pc, i))
        .collect();
    let mut body = Vec::new();
    // Pre-declare locals so they are in scope across loops/branches
    for (idx, &ty) in spec.local_types.iter().enumerate() {
        let init = if ty.is_float() { Expr::float(0.0) } else { Expr::int(0) };
        body.push(Stmt::VarDecl {
            name: format!("loc{idx}"),
            ty: Some(ty),
            init,
        });
    }
    let arg_names: Vec<String> = spec.params.iter().map(|(n, _)| n.clone()).collect();
    let mut stack = Vec::new();
    lower_cil_range(
        &instrs,
        0,
        instrs.len(),
        &pc_to_idx,
        &arg_names,
        spec.ret_type != PolyType::Void,
        &mut stack,
        &mut body,
    )?;
    Ok(PolyFunction {
        name: spec.name.clone(),
        source_lang: SourceLang::PolyIr,
        params: spec
            .params
            .iter()
            .map(|(n, t)| Param::new(n.clone(), *t))
            .collect(),
        ret_type: spec.ret_type,
        noalias: true,
        pure: false,
        fast_math: false,
        gpu_kernel: false,
        body,
    })
}

#[allow(clippy::too_many_arguments)]
fn lower_cil_range(
    instrs: &[(usize, CilInstr)],
    start_idx: usize,
    end_idx: usize,
    pc_to_idx: &HashMap<usize, usize>,
    arg_names: &[String],
    has_ret_val: bool,
    stack: &mut Vec<Expr>,
    out: &mut Vec<Stmt>,
) -> Result<()> {
    let mut idx = start_idx;
    while idx < end_idx {
        let (cur_pc, ref ins) = instrs[idx];
        match ins {
            CilInstr::Push(e) => {
                stack.push(e.clone());
                idx += 1;
            }
            CilInstr::LdArg(a) => {
                let name = arg_names
                    .get(*a)
                    .cloned()
                    .unwrap_or_else(|| format!("arg{a}"));
                stack.push(Expr::var(name));
                idx += 1;
            }
            CilInstr::StArg(a) => {
                let v = stack.pop().ok_or_else(|| cil_err("starg underflow"))?;
                let name = arg_names
                    .get(*a)
                    .cloned()
                    .unwrap_or_else(|| format!("arg{a}"));
                out.push(Stmt::Assign { name, value: v });
                idx += 1;
            }
            CilInstr::LdLoc(l) => {
                stack.push(Expr::var(format!("loc{l}")));
                idx += 1;
            }
            CilInstr::StLoc(l) => {
                let v = stack.pop().ok_or_else(|| cil_err("stloc underflow"))?;
                out.push(Stmt::Assign {
                    name: format!("loc{l}"),
                    value: v,
                });
                idx += 1;
            }
            CilInstr::BinOp(op) => {
                let rhs = stack.pop().ok_or_else(|| cil_err("binop rhs underflow"))?;
                let lhs = stack.pop().ok_or_else(|| cil_err("binop lhs underflow"))?;
                stack.push(Expr::bin(*op, lhs, rhs));
                idx += 1;
            }
            CilInstr::Neg => {
                let v = stack.pop().ok_or_else(|| cil_err("neg underflow"))?;
                stack.push(Expr::unary(UnaryOp::Neg, v));
                idx += 1;
            }
            CilInstr::BitNot => {
                let v = stack.pop().ok_or_else(|| cil_err("not underflow"))?;
                stack.push(Expr::unary(UnaryOp::BitNot, v));
                idx += 1;
            }
            CilInstr::Cast(ty) => {
                let v = stack.pop().ok_or_else(|| cil_err("cast underflow"))?;
                stack.push(Expr::Cast {
                    expr: Box::new(v),
                    target: *ty,
                });
                idx += 1;
            }
            CilInstr::LdElem => {
                let index = stack.pop().ok_or_else(|| cil_err("ldelem idx"))?;
                let base = stack.pop().ok_or_else(|| cil_err("ldelem base"))?;
                stack.push(Expr::Index {
                    base: Box::new(base),
                    index: Box::new(index),
                });
                idx += 1;
            }
            CilInstr::StElem => {
                let val = stack.pop().ok_or_else(|| cil_err("stelem val"))?;
                let index = stack.pop().ok_or_else(|| cil_err("stelem idx"))?;
                let base = stack.pop().ok_or_else(|| cil_err("stelem base"))?;
                let arr = match base {
                    Expr::Var { name } => name,
                    other => return Err(cil_err(format!("non-var stelem array {other:?}"))),
                };
                out.push(Stmt::IndexAssign {
                    array: arr,
                    index,
                    value: val,
                });
                idx += 1;
            }
            CilInstr::Dup => {
                let top = stack.last().cloned().ok_or_else(|| cil_err("dup empty"))?;
                stack.push(top);
                idx += 1;
            }
            CilInstr::Pop => {
                let _ = stack.pop();
                idx += 1;
            }
            CilInstr::Ret => {
                let val = if has_ret_val { stack.pop() } else { None };
                out.push(Stmt::Return { value: val });
                idx += 1;
            }
            CilInstr::BrCond(_, tgt_pc) | CilInstr::BrCmp(_, tgt_pc) => {
                let fallthrough_cond = match ins {
                    CilInstr::BrCmp(op, _) => {
                        let rhs = stack.pop().ok_or_else(|| cil_err("brcmp rhs"))?;
                        let lhs = stack.pop().ok_or_else(|| cil_err("brcmp lhs"))?;
                        Expr::bin(invert_cil_cmp(*op), lhs, rhs)
                    }
                    CilInstr::BrCond(is_true, _) => {
                        let v = stack.pop().ok_or_else(|| cil_err("brcond val"))?;
                        if *is_true {
                            Expr::unary(UnaryOp::Not, v)
                        } else {
                            v
                        }
                    }
                    _ => unreachable!(),
                };
                let tgt_idx = *pc_to_idx
                    .get(tgt_pc)
                    .ok_or_else(|| cil_err(format!("CIL branch target pc={tgt_pc} not found")))?;
                if tgt_idx > idx && tgt_idx <= end_idx {
                    // Check for structured `while` loop (`br <header>` at `tgt_idx - 1`)
                    if tgt_idx >= 2 {
                        if let CilInstr::Br(back_pc) = instrs[tgt_idx - 1].1 {
                            if back_pc <= cur_pc {
                                let mut body = Vec::new();
                                let mut bs = Vec::new();
                                lower_cil_range(
                                    instrs,
                                    idx + 1,
                                    tgt_idx - 1,
                                    pc_to_idx,
                                    arg_names,
                                    has_ret_val,
                                    &mut bs,
                                    &mut body,
                                )?;
                                out.push(Stmt::While {
                                    cond: fallthrough_cond,
                                    body,
                                });
                                idx = tgt_idx;
                                continue;
                            }
                        }
                    }
                    // Check for `if/else`
                    if tgt_idx >= idx + 2 {
                        if let CilInstr::Br(after_pc) = instrs[tgt_idx - 1].1 {
                            if let Some(&after_idx) = pc_to_idx.get(&after_pc) {
                                if after_idx > tgt_idx && after_idx <= end_idx {
                                    let mut then_body = Vec::new();
                                    let mut ts = Vec::new();
                                    lower_cil_range(
                                        instrs,
                                        idx + 1,
                                        tgt_idx - 1,
                                        pc_to_idx,
                                        arg_names,
                                        has_ret_val,
                                        &mut ts,
                                        &mut then_body,
                                    )?;
                                    let mut else_body = Vec::new();
                                    let mut es = Vec::new();
                                    lower_cil_range(
                                        instrs,
                                        tgt_idx,
                                        after_idx,
                                        pc_to_idx,
                                        arg_names,
                                        has_ret_val,
                                        &mut es,
                                        &mut else_body,
                                    )?;
                                    out.push(Stmt::If {
                                        cond: fallthrough_cond,
                                        then_body,
                                        else_body,
                                    });
                                    idx = after_idx;
                                    continue;
                                }
                            }
                        }
                    }
                    let mut then_body = Vec::new();
                    let mut ts = Vec::new();
                    lower_cil_range(
                        instrs,
                        idx + 1,
                        tgt_idx,
                        pc_to_idx,
                        arg_names,
                        has_ret_val,
                        &mut ts,
                        &mut then_body,
                    )?;
                    out.push(Stmt::If {
                        cond: fallthrough_cond,
                        then_body,
                        else_body: vec![],
                    });
                    idx = tgt_idx;
                } else {
                    idx += 1;
                }
            }
            CilInstr::Br(tgt_pc) => {
                if let Some(&tgt_idx) = pc_to_idx.get(tgt_pc) {
                    if tgt_idx > idx && tgt_idx <= end_idx {
                        idx = tgt_idx;
                        continue;
                    }
                }
                idx += 1;
            }
        }
    }
    Ok(())
}

fn map_il_type(raw: &str) -> Result<PolyType> {
    match raw.trim() {
        "int64" | "int32" | "int" | "uint64" | "native int" => Ok(PolyType::I64),
        "float64" | "float32" | "double" => Ok(PolyType::F64),
        "bool" => Ok(PolyType::Bool),
        "void" => Ok(PolyType::Void),
        "int64[]" => Ok(PolyType::PtrI64),
        "int32[]" => Ok(PolyType::PtrI32),
        "float64[]" => Ok(PolyType::PtrF64),
        "float32[]" => Ok(PolyType::PtrF32),
        "uint8[]" => Ok(PolyType::PtrU8),
        other => Err(cil_err(format!("unsupported CIL type '{other}'"))),
    }
}

/// Assemble a textual ECMA-335 `.il` file (`.method static int64 name(int64 a, int64 b) { ... }`)
/// into binary ECMA-335 CIL opcodes and lower via `lower_cil_method` -> `PolyModule`.
/// Also supports binary `AXONCIL1` container blobs wrapping raw ECMA-335 method byte streams.
pub fn parse_cil_bytes(module_name: &str, bytes: &[u8]) -> Result<PolyModule> {
    if bytes.starts_with(b"AXONCIL1") {
        return parse_cil_binary_container(module_name, &bytes[8..]);
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|_| cil_err("expected UTF-8 .il assembly or AXONCIL1 binary CIL container"))?;
    parse_cil_il_text(module_name, text)
}

/// Encode a slice of `CilMethodSpec` into the compact `AXONCIL1` binary container format.
pub fn encode_cil_binary_container(methods: &[CilMethodSpec]) -> Vec<u8> {
    let mut out = Vec::from(&b"AXONCIL1"[..]);
    out.extend_from_slice(&(methods.len() as u16).to_le_bytes());
    for m in methods {
        out.extend_from_slice(&(m.name.len() as u16).to_le_bytes());
        out.extend_from_slice(m.name.as_bytes());
        out.push(poly_type_to_tag(m.ret_type));
        out.extend_from_slice(&(m.params.len() as u16).to_le_bytes());
        for (pn, pt) in &m.params {
            out.extend_from_slice(&(pn.len() as u16).to_le_bytes());
            out.extend_from_slice(pn.as_bytes());
            out.push(poly_type_to_tag(*pt));
        }
        out.extend_from_slice(&(m.local_types.len() as u16).to_le_bytes());
        for &lt in &m.local_types {
            out.push(poly_type_to_tag(lt));
        }
        out.extend_from_slice(&(m.il_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&m.il_bytes);
    }
    out
}

fn poly_type_to_tag(ty: PolyType) -> u8 {
    match ty {
        PolyType::I64 => 1,
        PolyType::F64 => 2,
        PolyType::Bool => 3,
        PolyType::Void => 4,
        PolyType::PtrI64 => 5,
        PolyType::PtrF64 => 6,
        PolyType::PtrI32 => 7,
        PolyType::PtrF32 => 8,
        PolyType::PtrU8 => 9,
        _ => 1,
    }
}

fn tag_to_poly_type(tag: u8) -> PolyType {
    match tag {
        2 => PolyType::F64,
        3 => PolyType::Bool,
        4 => PolyType::Void,
        5 => PolyType::PtrI64,
        6 => PolyType::PtrF64,
        7 => PolyType::PtrI32,
        8 => PolyType::PtrF32,
        9 => PolyType::PtrU8,
        _ => PolyType::I64,
    }
}

fn parse_cil_binary_container(module_name: &str, data: &[u8]) -> Result<PolyModule> {
    let mut pos = 0usize;
    let read_u16 = |p: &mut usize| -> Result<u16> {
        if *p + 2 > data.len() { return Err(cil_err("container u16 EOF")); }
        let v = u16::from_le_bytes([data[*p], data[*p + 1]]);
        *p += 2;
        Ok(v)
    };
    let read_u32 = |p: &mut usize| -> Result<u32> {
        if *p + 4 > data.len() { return Err(cil_err("container u32 EOF")); }
        let v = u32::from_le_bytes(data[*p..*p + 4].try_into().unwrap());
        *p += 4;
        Ok(v)
    };
    let read_str = |p: &mut usize| -> Result<String> {
        let len = read_u16(p)? as usize;
        if *p + len > data.len() { return Err(cil_err("container str EOF")); }
        let s = String::from_utf8_lossy(&data[*p..*p + len]).to_string();
        *p += len;
        Ok(s)
    };

    let count = read_u16(&mut pos)? as usize;
    let mut module = PolyModule::new(module_name);
    for _ in 0..count {
        let name = read_str(&mut pos)?;
        let ret_type = tag_to_poly_type(*data.get(pos).ok_or_else(|| cil_err("ret tag EOF"))?);
        pos += 1;
        let pcount = read_u16(&mut pos)? as usize;
        let mut params = Vec::with_capacity(pcount);
        for _ in 0..pcount {
            let pn = read_str(&mut pos)?;
            let pt = tag_to_poly_type(*data.get(pos).ok_or_else(|| cil_err("param tag EOF"))?);
            pos += 1;
            params.push((pn, pt));
        }
        let lcount = read_u16(&mut pos)? as usize;
        let mut local_types = Vec::with_capacity(lcount);
        for _ in 0..lcount {
            local_types.push(tag_to_poly_type(*data.get(pos).ok_or_else(|| cil_err("local tag EOF"))?));
            pos += 1;
        }
        let il_len = read_u32(&mut pos)? as usize;
        if pos + il_len > data.len() { return Err(cil_err("il bytes EOF")); }
        let il_bytes = data[pos..pos + il_len].to_vec();
        pos += il_len;
        let spec = CilMethodSpec {
            name,
            params,
            ret_type,
            local_types,
            il_bytes,
        };
        module.functions.push(lower_cil_method(&spec)?);
    }
    Ok(module)
}

/// Parse textual ECMA-335 `.il` (`ilasm` syntax) by assembling mnemonics to real ECMA-335 binary
/// CIL opcodes and lowering via `lower_cil_method`.
pub fn parse_cil_il_text(module_name: &str, text: &str) -> Result<PolyModule> {
    let mut module = PolyModule::new(module_name);
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i].trim();
        if !line.starts_with(".method") {
            i += 1;
            continue;
        }
        // Header: `.method [public] [static] <ret_type> <name>(<params>)`
        let lp = line.find('(').ok_or_else(|| cil_err("missing '(' in .method"))?;
        let rp = line.rfind(')').ok_or_else(|| cil_err("missing ')' in .method"))?;
        let before = line[..lp].trim();
        let tokens: Vec<&str> = before.split_whitespace().collect();
        if tokens.len() < 3 {
            return Err(cil_err(format!("malformed .method header '{line}'")));
        }
        let name = tokens.last().unwrap().to_string();
        let ret_type = map_il_type(tokens[tokens.len() - 2])?;
        let mut params = Vec::new();
        let pstr = line[lp + 1..rp].trim();
        if !pstr.is_empty() {
            for (pidx, p) in pstr.split(',').enumerate() {
                let parts: Vec<&str> = p.trim().split_whitespace().collect();
                if parts.len() >= 2 {
                    params.push((parts[1].to_string(), map_il_type(parts[0])?));
                } else if parts.len() == 1 {
                    params.push((format!("arg{pidx}"), map_il_type(parts[0])?));
                }
            }
        }
        while i < lines.len() && !lines[i].contains('{') {
            i += 1;
        }
        i += 1; // enter body
        let mut local_types = Vec::new();
        let mut body_lines = Vec::new();
        while i < lines.len() {
            let l = lines[i].split("//").next().unwrap_or("").trim();
            if l == "}" {
                i += 1;
                break;
            }
            if let Some(rest) = l.strip_prefix(".locals") {
                if let (Some(a), Some(b)) = (rest.find('('), rest.rfind(')')) {
                    for item in rest[a + 1..b].split(',') {
                        let ty_tok = item.trim().split_whitespace().next().unwrap_or("int64");
                        local_types.push(map_il_type(ty_tok)?);
                    }
                }
            } else if !l.is_empty() && !l.starts_with('.') {
                body_lines.push(l);
            }
            i += 1;
        }
        let il_bytes = assemble_cil_mnemonics(&body_lines)?;
        let spec = CilMethodSpec {
            name,
            params,
            ret_type,
            local_types,
            il_bytes,
        };
        module.functions.push(lower_cil_method(&spec)?);
    }
    if module.functions.is_empty() {
        return Err(cil_err("no .method definitions found in .il input"));
    }
    Ok(module)
}

fn assemble_cil_mnemonics(lines: &[&str]) -> Result<Vec<u8>> {
    // Pass 1: record label byte offsets & collect raw instructions
    let mut labels: HashMap<String, usize> = HashMap::new();
    let mut ops: Vec<(String, Option<String>)> = Vec::new();
    let mut pc = 0usize;
    for &raw in lines {
        let mut s = raw.trim();
        if let Some((lbl, rest)) = s.split_once(':') {
            labels.insert(lbl.trim().to_string(), pc);
            s = rest.trim();
            if s.is_empty() {
                continue;
            }
        }
        let mut parts = s.splitn(2, char::is_whitespace);
        let mnem = parts.next().unwrap().to_ascii_lowercase();
        let arg = parts.next().map(|x| x.trim().to_string());
        pc += cil_mnemonic_size(&mnem)?;
        ops.push((mnem, arg));
    }
    // Pass 2: emit exact ECMA-335 opcodes
    let mut bytes = Vec::with_capacity(pc);
    for (mnem, arg) in ops {
        match mnem.as_str() {
            "nop" => bytes.push(0x00),
            "ldarg.0" => bytes.push(0x02),
            "ldarg.1" => bytes.push(0x03),
            "ldarg.2" => bytes.push(0x04),
            "ldarg.3" => bytes.push(0x05),
            "ldloc.0" => bytes.push(0x06),
            "ldloc.1" => bytes.push(0x07),
            "ldloc.2" => bytes.push(0x08),
            "ldloc.3" => bytes.push(0x09),
            "stloc.0" => bytes.push(0x0A),
            "stloc.1" => bytes.push(0x0B),
            "stloc.2" => bytes.push(0x0C),
            "stloc.3" => bytes.push(0x0D),
            "ldc.i4.m1" => bytes.push(0x15),
            "ldc.i4.0" => bytes.push(0x16),
            "ldc.i4.1" => bytes.push(0x17),
            "ldc.i4.2" => bytes.push(0x18),
            "ldc.i4.3" => bytes.push(0x19),
            "ldc.i4.4" => bytes.push(0x1A),
            "ldc.i4.5" => bytes.push(0x1B),
            "ldc.i4.6" => bytes.push(0x1C),
            "ldc.i4.7" => bytes.push(0x1D),
            "ldc.i4.8" => bytes.push(0x1E),
            "ldc.i4.s" => {
                let v: i8 = arg.as_deref().unwrap_or("0").parse().map_err(|e| cil_err(format!("ldc.i4.s: {e}")))?;
                bytes.push(0x1F);
                bytes.push(v as u8);
            }
            "ldc.i8" => {
                let v: i64 = arg.as_deref().unwrap_or("0").parse().map_err(|e| cil_err(format!("ldc.i8: {e}")))?;
                bytes.push(0x21);
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            "ldc.r8" => {
                let v: f64 = arg.as_deref().unwrap_or("0.0").parse().map_err(|e| cil_err(format!("ldc.r8: {e}")))?;
                bytes.push(0x23);
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            "dup" => bytes.push(0x25),
            "pop" => bytes.push(0x26),
            "ret" => bytes.push(0x2A),
            "add" => bytes.push(0x58),
            "sub" => bytes.push(0x59),
            "mul" => bytes.push(0x5A),
            "div" => bytes.push(0x5B),
            "rem" => bytes.push(0x5D),
            "and" => bytes.push(0x5F),
            "or" => bytes.push(0x60),
            "xor" => bytes.push(0x61),
            "shl" => bytes.push(0x62),
            "shr" => bytes.push(0x63),
            "neg" => bytes.push(0x65),
            "conv.i8" => bytes.push(0x6A),
            "conv.r8" => bytes.push(0x6C),
            "ldelem.i8" => bytes.push(0x95),
            "ldelem.r8" => bytes.push(0x99),
            "stelem.i8" => bytes.push(0x9F),
            "stelem.r8" => bytes.push(0xA3),
            "ceq" => bytes.extend_from_slice(&[0xFE, 0x01]),
            "cgt" => bytes.extend_from_slice(&[0xFE, 0x02]),
            "clt" => bytes.extend_from_slice(&[0xFE, 0x04]),
            "br" | "br.s" | "brfalse" | "brfalse.s" | "brtrue" | "brtrue.s" | "beq" | "beq.s"
            | "bge" | "bge.s" | "bgt" | "bgt.s" | "ble" | "ble.s" | "blt" | "blt.s" | "bne.un"
            | "bne.un.s" => {
                let lbl = arg.ok_or_else(|| cil_err(format!("missing target for {mnem}")))?;
                let tgt = *labels.get(&lbl).ok_or_else(|| cil_err(format!("unknown CIL label '{lbl}'")))?;
                let opcode = match mnem.as_str() {
                    "br" | "br.s" => 0x38,
                    "brfalse" | "brfalse.s" => 0x39,
                    "brtrue" | "brtrue.s" => 0x3A,
                    "beq" | "beq.s" => 0x3B,
                    "bge" | "bge.s" => 0x3C,
                    "bgt" | "bgt.s" => 0x3D,
                    "ble" | "ble.s" => 0x3E,
                    "blt" | "blt.s" => 0x3F,
                    "bne.un" | "bne.un.s" => 0x40,
                    _ => unreachable!(),
                };
                let next_pc = bytes.len() + 5;
                let rel = (tgt as isize - next_pc as isize) as i32;
                bytes.push(opcode);
                bytes.extend_from_slice(&rel.to_le_bytes());
            }
            other => return Err(cil_err(format!("unknown CIL mnemonic '{other}'"))),
        }
    }
    Ok(bytes)
}

fn cil_mnemonic_size(mnem: &str) -> Result<usize> {
    match mnem {
        "nop" | "ldarg.0" | "ldarg.1" | "ldarg.2" | "ldarg.3" | "ldloc.0" | "ldloc.1"
        | "ldloc.2" | "ldloc.3" | "stloc.0" | "stloc.1" | "stloc.2" | "stloc.3" | "ldc.i4.m1"
        | "ldc.i4.0" | "ldc.i4.1" | "ldc.i4.2" | "ldc.i4.3" | "ldc.i4.4" | "ldc.i4.5"
        | "ldc.i4.6" | "ldc.i4.7" | "ldc.i4.8" | "dup" | "pop" | "ret" | "add" | "sub" | "mul"
        | "div" | "rem" | "and" | "or" | "xor" | "shl" | "shr" | "neg" | "conv.i8" | "conv.r8"
        | "ldelem.i8" | "ldelem.r8" | "stelem.i8" | "stelem.r8" => Ok(1),
        "ldc.i4.s" | "ceq" | "cgt" | "clt" => Ok(2),
        "br" | "br.s" | "brfalse" | "brfalse.s" | "brtrue" | "brtrue.s" | "beq" | "beq.s"
        | "bge" | "bge.s" | "bgt" | "bgt.s" | "ble" | "ble.s" | "blt" | "blt.s" | "bne.un"
        | "bne.un.s" => Ok(5),
        "ldc.i8" | "ldc.r8" => Ok(9),
        other => Err(cil_err(format!("unsupported CIL mnemonic '{other}'"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_x86_64::{compile_module_to_x86_64, NativeJitModule};

    #[test]
    fn test_cil_binary_container_and_il_text_compile_to_native_x86_64_exact() {
        // Real ECMA-335 CIL .il for C# `static long CilSumSquares(long n)`
        let il_src = r#"
.method public static int64 cil_sum_squares(int64 n) {
    .locals init (int64 acc, int64 i)
    ldc.i4.0
    conv.i8
    stloc.0
    ldc.i4.1
    conv.i8
    stloc.1
LOOP:
    ldloc.1
    ldarg.0
    bgt DONE
    ldloc.0
    ldloc.1
    ldloc.1
    mul
    add
    stloc.0
    ldloc.1
    ldc.i4.1
    conv.i8
    add
    stloc.1
    br LOOP
DONE:
    ldloc.0
    ret
}
"#;
        let m = parse_cil_il_text("csharp_mod", il_src).expect("parse_cil_il_text");
        let art = compile_module_to_x86_64(&m).expect("compile_module_to_x86_64");
        let jit = NativeJitModule::from_artifact(&art).expect("NativeJitModule");
        let f: extern "C" fn(i64) -> i64 =
            unsafe { jit.get_fn("cil_sum_squares").expect("cil_sum_squares") };
        for n in [0i64, 1, 5, 20, 100] {
            let want = n * (n + 1) * (2 * n + 1) / 6;
            assert_eq!(f(n), want, "WrongAcc on cil_sum_squares({n})");
        }

        // Also test direct binary ECMA-335 container roundtrip (`AXONCIL1`) on float64 array dot product
        // C#: static double cil_dot(double[] a, double[] b, long n)
        let dot_il = assemble_cil_mnemonics(&[
            "ldc.r8 0.0",
            "stloc.0",
            "ldc.i4.0",
            "conv.i8",
            "stloc.1",
            "L_LOOP:",
            "ldloc.1",
            "ldarg.2",
            "bge L_END",
            "ldloc.0",
            "ldarg.0",
            "ldloc.1",
            "ldelem.r8",
            "ldarg.1",
            "ldloc.1",
            "ldelem.r8",
            "mul",
            "add",
            "stloc.0",
            "ldloc.1",
            "ldc.i4.1",
            "conv.i8",
            "add",
            "stloc.1",
            "br L_LOOP",
            "L_END:",
            "ldloc.0",
            "ret",
        ])
        .unwrap();
        let bin = encode_cil_binary_container(&[CilMethodSpec {
            name: "cil_dot".into(),
            params: vec![
                ("a".into(), PolyType::PtrF64),
                ("b".into(), PolyType::PtrF64),
                ("n".into(), PolyType::I64),
            ],
            ret_type: PolyType::F64,
            local_types: vec![PolyType::F64, PolyType::I64],
            il_bytes: dot_il,
        }]);
        let m2 = parse_cil_bytes("csharp_bin_mod", &bin).expect("parse_cil_bytes binary");
        let art2 = compile_module_to_x86_64(&m2).expect("compile binary cil");
        let jit2 = NativeJitModule::from_artifact(&art2).expect("jit2");
        let dot: extern "C" fn(*const f64, *const f64, i64) -> f64 =
            unsafe { jit2.get_fn("cil_dot").expect("cil_dot") };
        let xs = [1.0f64, 2.5, -3.5, 4.0];
        let ys = [2.0f64, 4.0, -2.0, 0.5];
        let got = dot(xs.as_ptr(), ys.as_ptr(), xs.len() as i64);
        let want: f64 = xs.iter().zip(ys.iter()).map(|(a, b)| a * b).sum();
        assert!((got - want).abs() < 1e-12, "got={got} want={want}");
    }
}
