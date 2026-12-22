//! Tier 2A: Real JVM `.class` Binary Bytecode Frontend (Java + Kotlin + Scala -> Axon PolyIR).
//!
//! Decodes genuine JVM classfiles (`0xCAFEBABE` magic, major/minor version, full constant pool,
//! method descriptors, `Code` attribute bytecode) and translates JVM operand-stack instructions
//! into structured Axon `PolyModule` IR via symbolic stack simulation + control-flow recovery.
//!
//! Supports integer (`I`, `J`), floating-point (`D`, `F`), boolean (`Z`), and primitive array
//! (`[I`, `[J`, `[D`, `[F`, `[B`) parameters/returns, local load/store (`iload`/`lload`/`dload`/
//! `aload`/`istore`/`lstore`/`dstore`), constants (`iconst_*`, `lconst_*`, `dconst_*`, `bipush`,
//! `sipush`, `ldc`, `ldc2_w`), arithmetic & bitwise ops (`iadd`..`lrem`, `dadd`..`ddiv`, `iinc`),
//! array load/store (`iaload`/`laload`/`daload`/`iastore`/`lastore`/`dastore`), conversions
//! (`i2l`, `l2i`, `i2d`, `l2d`, `d2i`, `d2l`), branches & `while` loops (`ifeq`..`if_icmpge`,
//! `lcmp`, `dcmpg`, `dcmpl`, `goto`), and `return`/`ireturn`/`lreturn`/`dreturn`.

use std::collections::HashMap;

use crate::error::{PolyglotError, Result};
use crate::ir::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt, UnaryOp};

fn jvm_err(msg: impl Into<String>) -> PolyglotError {
    PolyglotError::ParseError {
        lang: "jvm_bytecode".into(),
        line: 0,
        col: 0,
        msg: msg.into(),
    }
}

#[derive(Debug, Clone)]
enum CpEntry {
    Empty,
    Utf8(String),
    Integer(i32),
    Float(f32),
    Long(i64),
    Double(f64),
    Class,
    StringRef,
    NameAndType(u16, u16),
    MemberRef(u16, u16),
    Other,
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn u1(&mut self) -> Result<u8> {
        if self.pos >= self.data.len() {
            return Err(jvm_err("unexpected EOF reading u1"));
        }
        let v = self.data[self.pos];
        self.pos += 1;
        Ok(v)
    }

    fn u2(&mut self) -> Result<u16> {
        if self.pos + 2 > self.data.len() {
            return Err(jvm_err("unexpected EOF reading u2"));
        }
        let v = u16::from_be_bytes([self.data[self.pos], self.data[self.pos + 1]]);
        self.pos += 2;
        Ok(v)
    }

    fn u4(&mut self) -> Result<u32> {
        if self.pos + 4 > self.data.len() {
            return Err(jvm_err("unexpected EOF reading u4"));
        }
        let v = u32::from_be_bytes([
            self.data[self.pos],
            self.data[self.pos + 1],
            self.data[self.pos + 2],
            self.data[self.pos + 3],
        ]);
        self.pos += 4;
        Ok(v)
    }

    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.data.len() {
            return Err(jvm_err(format!("unexpected EOF reading {n} bytes")));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
}

fn parse_jvm_descriptor(desc: &str) -> Result<(Vec<(PolyType, usize)>, PolyType)> {
    let bytes = desc.as_bytes();
    if bytes.first() != Some(&b'(') {
        return Err(jvm_err(format!("invalid JVM method descriptor '{desc}'")));
    }
    let mut i = 1usize;
    let mut params = Vec::new();
    while i < bytes.len() && bytes[i] != b')' {
        let (ty, slots, next_i) = parse_jvm_type_at(bytes, i)?;
        params.push((ty, slots));
        i = next_i;
    }
    if i >= bytes.len() || bytes[i] != b')' {
        return Err(jvm_err(format!("missing ')' in JVM descriptor '{desc}'")));
    }
    i += 1;
    let (ret_ty, _, _) = parse_jvm_type_at(bytes, i)?;
    Ok((params, ret_ty))
}

fn parse_jvm_type_at(bytes: &[u8], i: usize) -> Result<(PolyType, usize, usize)> {
    if i >= bytes.len() {
        return Err(jvm_err("truncated JVM type descriptor"));
    }
    match bytes[i] {
        b'I' | b'S' | b'B' | b'C' => Ok((PolyType::I64, 1, i + 1)),
        b'Z' => Ok((PolyType::Bool, 1, i + 1)),
        b'J' => Ok((PolyType::I64, 2, i + 1)),
        b'F' => Ok((PolyType::F64, 1, i + 1)),
        b'D' => Ok((PolyType::F64, 2, i + 1)),
        b'V' => Ok((PolyType::Void, 0, i + 1)),
        b'[' => {
            if i + 1 >= bytes.len() {
                return Err(jvm_err("truncated JVM array descriptor"));
            }
            match bytes[i + 1] {
                b'J' => Ok((PolyType::PtrI64, 1, i + 2)),
                b'I' => Ok((PolyType::PtrI32, 1, i + 2)),
                b'D' => Ok((PolyType::PtrF64, 1, i + 2)),
                b'F' => Ok((PolyType::PtrF32, 1, i + 2)),
                b'B' => Ok((PolyType::PtrU8, 1, i + 2)),
                other => Err(jvm_err(format!("unsupported JVM array element '[{}'", other as char))),
            }
        }
        b'L' => {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j] != b';' {
                j += 1;
            }
            if j >= bytes.len() {
                return Err(jvm_err("unterminated object descriptor"));
            }
            Ok((PolyType::PtrU8, 1, j + 1))
        }
        other => Err(jvm_err(format!("unsupported JVM type descriptor '{}'", other as char))),
    }
}

#[derive(Debug, Clone)]
enum JvmInstr {
    Push(Expr),
    LoadLocal(usize),
    StoreLocal(usize, PolyType),
    BinOp(BinOp),
    Neg,
    Cast(PolyType),
    ArrayLoad,
    ArrayStore,
    Iinc(usize, i64),
    Cmp2, // lcmp / dcmpg / dcmpl -> pushes -1/0/1 comparison marker
    Dup,
    Pop,
    IfZero(BinOp, usize),   // compares top with 0 -> target pc
    IfIcmp(BinOp, usize),   // compares (a, b) -> target pc
    Goto(usize),
    Return(bool),           // has_value
    CallStatic(String, usize),
}

fn decode_bytecode(code: &[u8], cp: &[CpEntry]) -> Result<Vec<(usize, JvmInstr)>> {
    let mut out = Vec::new();
    let mut pc = 0usize;
    while pc < code.len() {
        let start = pc;
        let op = code[pc];
        pc += 1;
        let ins = match op {
            0x00 => continue, // nop
            0x02 => JvmInstr::Push(Expr::int(-1)),
            0x03..=0x08 => JvmInstr::Push(Expr::int((op - 0x03) as i64)), // iconst_0..5
            0x09 => JvmInstr::Push(Expr::int(0)), // lconst_0
            0x0A => JvmInstr::Push(Expr::int(1)), // lconst_1
            0x0B => JvmInstr::Push(Expr::float(0.0)), // fconst_0
            0x0C => JvmInstr::Push(Expr::float(1.0)), // fconst_1
            0x0D => JvmInstr::Push(Expr::float(2.0)), // fconst_2
            0x0E => JvmInstr::Push(Expr::float(0.0)), // dconst_0
            0x0F => JvmInstr::Push(Expr::float(1.0)), // dconst_1
            0x10 => {
                let b = code.get(pc).copied().ok_or_else(|| jvm_err("bipush EOF"))? as i8;
                pc += 1;
                JvmInstr::Push(Expr::int(b as i64))
            }
            0x11 => {
                if pc + 2 > code.len() { return Err(jvm_err("sipush EOF")); }
                let s = i16::from_be_bytes([code[pc], code[pc + 1]]);
                pc += 2;
                JvmInstr::Push(Expr::int(s as i64))
            }
            0x12 => {
                let idx = code.get(pc).copied().ok_or_else(|| jvm_err("ldc EOF"))? as usize;
                pc += 1;
                JvmInstr::Push(cp_const_expr(cp, idx)?)
            }
            0x13 | 0x14 => {
                if pc + 2 > code.len() { return Err(jvm_err("ldc_w/ldc2_w EOF")); }
                let idx = u16::from_be_bytes([code[pc], code[pc + 1]]) as usize;
                pc += 2;
                JvmInstr::Push(cp_const_expr(cp, idx)?)
            }
            0x15 | 0x16 | 0x17 | 0x18 | 0x19 => {
                let slot = code.get(pc).copied().ok_or_else(|| jvm_err("xload EOF"))? as usize;
                pc += 1;
                JvmInstr::LoadLocal(slot)
            }
            0x1A..=0x1D => JvmInstr::LoadLocal((op - 0x1A) as usize), // iload_0..3
            0x1E..=0x21 => JvmInstr::LoadLocal((op - 0x1E) as usize), // lload_0..3
            0x22..=0x25 => JvmInstr::LoadLocal((op - 0x22) as usize), // fload_0..3
            0x26..=0x29 => JvmInstr::LoadLocal((op - 0x26) as usize), // dload_0..3
            0x2A..=0x2D => JvmInstr::LoadLocal((op - 0x2A) as usize), // aload_0..3
            0x2E..=0x35 => JvmInstr::ArrayLoad,                       // iaload..saload
            0x36 => {
                let slot = code.get(pc).copied().ok_or_else(|| jvm_err("istore EOF"))? as usize;
                pc += 1;
                JvmInstr::StoreLocal(slot, PolyType::I64)
            }
            0x37 => {
                let slot = code.get(pc).copied().ok_or_else(|| jvm_err("lstore EOF"))? as usize;
                pc += 1;
                JvmInstr::StoreLocal(slot, PolyType::I64)
            }
            0x38 | 0x39 => {
                let slot = code.get(pc).copied().ok_or_else(|| jvm_err("f/dstore EOF"))? as usize;
                pc += 1;
                JvmInstr::StoreLocal(slot, PolyType::F64)
            }
            0x3A => {
                let slot = code.get(pc).copied().ok_or_else(|| jvm_err("astore EOF"))? as usize;
                pc += 1;
                JvmInstr::StoreLocal(slot, PolyType::PtrI64)
            }
            0x3B..=0x3E => JvmInstr::StoreLocal((op - 0x3B) as usize, PolyType::I64),
            0x3F..=0x42 => JvmInstr::StoreLocal((op - 0x3F) as usize, PolyType::I64),
            0x43..=0x46 => JvmInstr::StoreLocal((op - 0x43) as usize, PolyType::F64),
            0x47..=0x4A => JvmInstr::StoreLocal((op - 0x47) as usize, PolyType::F64),
            0x4B..=0x4E => JvmInstr::StoreLocal((op - 0x4B) as usize, PolyType::PtrI64),
            0x4F..=0x56 => JvmInstr::ArrayStore, // iastore..sastore
            0x57 => JvmInstr::Pop,
            0x59 => JvmInstr::Dup,
            0x60 | 0x61 | 0x62 | 0x63 => JvmInstr::BinOp(BinOp::Add),
            0x64 | 0x65 | 0x66 | 0x67 => JvmInstr::BinOp(BinOp::Sub),
            0x68 | 0x69 | 0x6A | 0x6B => JvmInstr::BinOp(BinOp::Mul),
            0x6C | 0x6D | 0x6E | 0x6F => JvmInstr::BinOp(BinOp::Div),
            0x70 | 0x71 | 0x72 | 0x73 => JvmInstr::BinOp(BinOp::Mod),
            0x74 | 0x75 | 0x76 | 0x77 => JvmInstr::Neg,
            0x78 | 0x79 => JvmInstr::BinOp(BinOp::Shl),
            0x7A | 0x7B => JvmInstr::BinOp(BinOp::Shr),
            0x7C | 0x7D => JvmInstr::BinOp(BinOp::UShr),
            0x7E | 0x7F => JvmInstr::BinOp(BinOp::BitAnd),
            0x80 | 0x81 => JvmInstr::BinOp(BinOp::BitOr),
            0x82 | 0x83 => JvmInstr::BinOp(BinOp::BitXor),
            0x84 => {
                if pc + 2 > code.len() { return Err(jvm_err("iinc EOF")); }
                let slot = code[pc] as usize;
                let delta = (code[pc + 1] as i8) as i64;
                pc += 2;
                JvmInstr::Iinc(slot, delta)
            }
            0x85 | 0x88 | 0x8B | 0x8C | 0x8E | 0x8F => JvmInstr::Cast(PolyType::I64),
            0x86 | 0x87 | 0x89 | 0x8A | 0x8D | 0x90 => JvmInstr::Cast(PolyType::F64),
            0x94 | 0x95 | 0x96 | 0x97 | 0x98 => JvmInstr::Cmp2,
            0x99..=0x9E => {
                if pc + 2 > code.len() { return Err(jvm_err("if<cond> EOF")); }
                let off = i16::from_be_bytes([code[pc], code[pc + 1]]) as isize;
                pc += 2;
                let tgt = (start as isize + off) as usize;
                let cmp = match op {
                    0x99 => BinOp::Eq,
                    0x9A => BinOp::Ne,
                    0x9B => BinOp::Lt,
                    0x9C => BinOp::Ge,
                    0x9D => BinOp::Gt,
                    0x9E => BinOp::Le,
                    _ => unreachable!(),
                };
                JvmInstr::IfZero(cmp, tgt)
            }
            0x9F..=0xA4 => {
                if pc + 2 > code.len() { return Err(jvm_err("if_icmp EOF")); }
                let off = i16::from_be_bytes([code[pc], code[pc + 1]]) as isize;
                pc += 2;
                let tgt = (start as isize + off) as usize;
                let cmp = match op {
                    0x9F => BinOp::Eq,
                    0xA0 => BinOp::Ne,
                    0xA1 => BinOp::Lt,
                    0xA2 => BinOp::Ge,
                    0xA3 => BinOp::Gt,
                    0xA4 => BinOp::Le,
                    _ => unreachable!(),
                };
                JvmInstr::IfIcmp(cmp, tgt)
            }
            0xA7 => {
                if pc + 2 > code.len() { return Err(jvm_err("goto EOF")); }
                let off = i16::from_be_bytes([code[pc], code[pc + 1]]) as isize;
                pc += 2;
                let tgt = (start as isize + off) as usize;
                JvmInstr::Goto(tgt)
            }
            0xAC | 0xAD | 0xAE | 0xAF => JvmInstr::Return(true),
            0xB1 => JvmInstr::Return(false),
            0xB8 => {
                if pc + 2 > code.len() { return Err(jvm_err("invokestatic EOF")); }
                let idx = u16::from_be_bytes([code[pc], code[pc + 1]]) as usize;
                pc += 2;
                let (mname, argc) = cp_method_name_argc(cp, idx)?;
                JvmInstr::CallStatic(mname, argc)
            }
            other => {
                return Err(jvm_err(format!(
                    "unsupported JVM opcode 0x{other:02X} at pc={start}"
                )));
            }
        };
        out.push((start, ins));
    }
    Ok(out)
}

fn cp_utf8(cp: &[CpEntry], idx: usize) -> Result<String> {
    match cp.get(idx) {
        Some(CpEntry::Utf8(s)) => Ok(s.clone()),
        other => Err(jvm_err(format!("expected Utf8 at cp[{idx}], got {other:?}"))),
    }
}

fn cp_const_expr(cp: &[CpEntry], idx: usize) -> Result<Expr> {
    match cp.get(idx) {
        Some(CpEntry::Integer(v)) => Ok(Expr::int(*v as i64)),
        Some(CpEntry::Long(v)) => Ok(Expr::int(*v)),
        Some(CpEntry::Float(v)) => Ok(Expr::float(*v as f64)),
        Some(CpEntry::Double(v)) => Ok(Expr::float(*v)),
        other => Err(jvm_err(format!("unsupported ldc constant at cp[{idx}]: {other:?}"))),
    }
}

fn cp_method_name_argc(cp: &[CpEntry], idx: usize) -> Result<(String, usize)> {
    let (_, nat_idx) = match cp.get(idx) {
        Some(CpEntry::MemberRef(c, nt)) => (*c as usize, *nt as usize),
        other => return Err(jvm_err(format!("expected Methodref at cp[{idx}], got {other:?}"))),
    };
    let (n_idx, d_idx) = match cp.get(nat_idx) {
        Some(CpEntry::NameAndType(n, d)) => (*n as usize, *d as usize),
        other => return Err(jvm_err(format!("expected NameAndType at cp[{nat_idx}], got {other:?}"))),
    };
    let name = cp_utf8(cp, n_idx)?;
    let desc = cp_utf8(cp, d_idx)?;
    let (params, _) = parse_jvm_descriptor(&desc)?;
    Ok((name, params.len()))
}

fn invert_cmp(op: BinOp) -> BinOp {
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

fn lower_jvm_instrs(
    instrs: &[(usize, JvmInstr)],
    slot_names: &HashMap<usize, String>,
    declared_slots: &mut HashMap<usize, (String, PolyType)>,
) -> Result<Vec<Stmt>> {
    let pc_to_idx: HashMap<usize, usize> = instrs
        .iter()
        .enumerate()
        .map(|(i, (pc, _))| (*pc, i))
        .collect();
    let mut out = Vec::new();
    let mut stack: Vec<Expr> = Vec::new();
    let mut last_cmp_pair: Option<(Expr, Expr)> = None;
    lower_range(
        instrs,
        0,
        instrs.len(),
        &pc_to_idx,
        slot_names,
        declared_slots,
        &mut stack,
        &mut last_cmp_pair,
        &mut out,
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn lower_range(
    instrs: &[(usize, JvmInstr)],
    start_idx: usize,
    end_idx: usize,
    pc_to_idx: &HashMap<usize, usize>,
    slot_names: &HashMap<usize, String>,
    declared_slots: &mut HashMap<usize, (String, PolyType)>,
    stack: &mut Vec<Expr>,
    last_cmp_pair: &mut Option<(Expr, Expr)>,
    out: &mut Vec<Stmt>,
) -> Result<()> {
    let mut idx = start_idx;
    while idx < end_idx {
        let (cur_pc, ref ins) = instrs[idx];
        match ins {
            JvmInstr::Push(e) => {
                stack.push(e.clone());
                idx += 1;
            }
            JvmInstr::LoadLocal(slot) => {
                let name = slot_names
                    .get(slot)
                    .cloned()
                    .or_else(|| declared_slots.get(slot).map(|(n, _)| n.clone()))
                    .unwrap_or_else(|| format!("v{slot}"));
                stack.push(Expr::var(name));
                idx += 1;
            }
            JvmInstr::StoreLocal(slot, ty) => {
                let val = stack.pop().ok_or_else(|| jvm_err("stack underflow on store"))?;
                let name = slot_names
                    .get(slot)
                    .cloned()
                    .unwrap_or_else(|| format!("v{slot}"));
                if slot_names.contains_key(slot) || declared_slots.contains_key(slot) {
                    out.push(Stmt::Assign { name, value: val });
                } else {
                    declared_slots.insert(*slot, (name.clone(), *ty));
                    out.push(Stmt::VarDecl {
                        name,
                        ty: Some(*ty),
                        init: val,
                    });
                }
                idx += 1;
            }
            JvmInstr::BinOp(op) => {
                let rhs = stack.pop().ok_or_else(|| jvm_err("stack underflow rhs"))?;
                let lhs = stack.pop().ok_or_else(|| jvm_err("stack underflow lhs"))?;
                stack.push(Expr::bin(*op, lhs, rhs));
                idx += 1;
            }
            JvmInstr::Neg => {
                let e = stack.pop().ok_or_else(|| jvm_err("stack underflow neg"))?;
                stack.push(Expr::unary(UnaryOp::Neg, e));
                idx += 1;
            }
            JvmInstr::Cast(target) => {
                let e = stack.pop().ok_or_else(|| jvm_err("stack underflow cast"))?;
                stack.push(Expr::Cast {
                    expr: Box::new(e),
                    target: *target,
                });
                idx += 1;
            }
            JvmInstr::ArrayLoad => {
                let index = stack.pop().ok_or_else(|| jvm_err("stack underflow aload idx"))?;
                let base = stack.pop().ok_or_else(|| jvm_err("stack underflow aload base"))?;
                stack.push(Expr::Index {
                    base: Box::new(base),
                    index: Box::new(index),
                });
                idx += 1;
            }
            JvmInstr::ArrayStore => {
                let val = stack.pop().ok_or_else(|| jvm_err("stack underflow astore val"))?;
                let index = stack.pop().ok_or_else(|| jvm_err("stack underflow astore idx"))?;
                let base = stack.pop().ok_or_else(|| jvm_err("stack underflow astore base"))?;
                let arr_name = match base {
                    Expr::Var { name } => name,
                    other => return Err(jvm_err(format!("non-var array store base {other:?}"))),
                };
                out.push(Stmt::IndexAssign {
                    array: arr_name,
                    index,
                    value: val,
                });
                idx += 1;
            }
            JvmInstr::Iinc(slot, delta) => {
                let name = slot_names
                    .get(slot)
                    .cloned()
                    .or_else(|| declared_slots.get(slot).map(|(n, _)| n.clone()))
                    .unwrap_or_else(|| format!("v{slot}"));
                out.push(Stmt::Assign {
                    name: name.clone(),
                    value: Expr::bin(BinOp::Add, Expr::var(name), Expr::int(*delta)),
                });
                idx += 1;
            }
            JvmInstr::Cmp2 => {
                let rhs = stack.pop().ok_or_else(|| jvm_err("stack underflow cmp rhs"))?;
                let lhs = stack.pop().ok_or_else(|| jvm_err("stack underflow cmp lhs"))?;
                *last_cmp_pair = Some((lhs, rhs));
                stack.push(Expr::int(0));
                idx += 1;
            }
            JvmInstr::Dup => {
                let top = stack.last().cloned().ok_or_else(|| jvm_err("dup empty"))?;
                stack.push(top);
                idx += 1;
            }
            JvmInstr::Pop => {
                let _ = stack.pop();
                idx += 1;
            }
            JvmInstr::CallStatic(callee, argc) => {
                let mut args = Vec::with_capacity(*argc);
                for _ in 0..*argc {
                    args.push(stack.pop().ok_or_else(|| jvm_err("call arg underflow"))?);
                }
                args.reverse();
                stack.push(Expr::Call {
                    callee: callee.clone(),
                    args,
                });
                idx += 1;
            }
            JvmInstr::Return(has_val) => {
                let val = if *has_val { stack.pop() } else { None };
                out.push(Stmt::Return { value: val });
                idx += 1;
            }
            JvmInstr::IfZero(cmp, tgt_pc) | JvmInstr::IfIcmp(cmp, tgt_pc) => {
                let branch_cond = match ins {
                    JvmInstr::IfIcmp(_, _) => {
                        let rhs = stack.pop().ok_or_else(|| jvm_err("if_icmp rhs"))?;
                        let lhs = stack.pop().ok_or_else(|| jvm_err("if_icmp lhs"))?;
                        Expr::bin(*cmp, lhs, rhs)
                    }
                    JvmInstr::IfZero(_, _) => {
                        let v = stack.pop().ok_or_else(|| jvm_err("ifzero val"))?;
                        if let Some((a, b)) = last_cmp_pair.take() {
                            Expr::bin(*cmp, a, b)
                        } else {
                            Expr::bin(*cmp, v, Expr::int(0))
                        }
                    }
                    _ => unreachable!(),
                };
                let fallthrough_cond = match &branch_cond {
                    Expr::BinOp { op, lhs, rhs } => Expr::bin(invert_cmp(*op), lhs.as_ref().clone(), rhs.as_ref().clone()),
                    other => Expr::unary(UnaryOp::Not, other.clone()),
                };
                let tgt_idx = *pc_to_idx
                    .get(tgt_pc)
                    .ok_or_else(|| jvm_err(format!("branch target pc {tgt_pc} not found")))?;

                if tgt_idx > idx && tgt_idx <= end_idx {
                    // Check if instruction right before tgt_idx is a backward `Goto` to a loop header <= idx
                    if tgt_idx >= 2 {
                        if let JvmInstr::Goto(back_pc) = instrs[tgt_idx - 1].1 {
                            if back_pc <= cur_pc {
                                // Structured `while (fallthrough_cond) { body }`!
                                // Note: if the loop header had instructions before `idx` (e.g., `iload` for the cmp),
                                // we already consumed them into `fallthrough_cond`, and re-evaluating `fallthrough_cond`
                                // in `Stmt::While` evaluates those locals cleanly on every iteration!
                                let mut body = Vec::new();
                                let mut body_stack = Vec::new();
                                let mut body_cmp = None;
                                lower_range(
                                    instrs,
                                    idx + 1,
                                    tgt_idx - 1,
                                    pc_to_idx,
                                    slot_names,
                                    declared_slots,
                                    &mut body_stack,
                                    &mut body_cmp,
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
                    // Check for `if (fallthrough_cond) { then } else { else }` via forward goto right before tgt_idx
                    if tgt_idx >= idx + 2 {
                        if let JvmInstr::Goto(after_else_pc) = instrs[tgt_idx - 1].1 {
                            if let Some(&after_idx) = pc_to_idx.get(&after_else_pc) {
                                if after_idx > tgt_idx && after_idx <= end_idx {
                                    let mut then_body = Vec::new();
                                    let mut ts = Vec::new();
                                    let mut tc = None;
                                    lower_range(
                                        instrs,
                                        idx + 1,
                                        tgt_idx - 1,
                                        pc_to_idx,
                                        slot_names,
                                        declared_slots,
                                        &mut ts,
                                        &mut tc,
                                        &mut then_body,
                                    )?;
                                    let mut else_body = Vec::new();
                                    let mut es = Vec::new();
                                    let mut ec = None;
                                    lower_range(
                                        instrs,
                                        tgt_idx,
                                        after_idx,
                                        pc_to_idx,
                                        slot_names,
                                        declared_slots,
                                        &mut es,
                                        &mut ec,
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
                    // Simple forward `if (fallthrough_cond) { then }`
                    let mut then_body = Vec::new();
                    let mut ts = Vec::new();
                    let mut tc = None;
                    lower_range(
                        instrs,
                        idx + 1,
                        tgt_idx,
                        pc_to_idx,
                        slot_names,
                        declared_slots,
                        &mut ts,
                        &mut tc,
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
            JvmInstr::Goto(tgt_pc) => {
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

/// Decode a genuine JVM `.class` binary (`0xCAFEBABE`) into an Axon `PolyModule`.
/// Extracts all compilable `static` methods (skipping `<init>` / `<clinit>`).
pub fn parse_jvm_class_bytes(module_name: &str, bytes: &[u8]) -> Result<PolyModule> {
    let mut r = Reader::new(bytes);
    let magic = r.u4()?;
    if magic != 0xCAFE_BABE {
        return Err(jvm_err(format!(
            "invalid JVM classfile magic 0x{magic:08X} (expected 0xCAFEBABE)"
        )));
    }
    let _minor = r.u2()?;
    let _major = r.u2()?;
    let cp_count = r.u2()? as usize;
    let mut cp = vec![CpEntry::Empty; cp_count];
    let mut i = 1usize;
    while i < cp_count {
        let tag = r.u1()?;
        match tag {
            1 => {
                let len = r.u2()? as usize;
                let s = String::from_utf8_lossy(r.bytes(len)?).to_string();
                cp[i] = CpEntry::Utf8(s);
            }
            3 => cp[i] = CpEntry::Integer(r.u4()? as i32),
            4 => cp[i] = CpEntry::Float(f32::from_bits(r.u4()?)),
            5 => {
                let hi = r.u4()? as u64;
                let lo = r.u4()? as u64;
                cp[i] = CpEntry::Long(((hi << 32) | lo) as i64);
                i += 1; // Long occupies 2 constant pool slots
            }
            6 => {
                let hi = r.u4()? as u64;
                let lo = r.u4()? as u64;
                cp[i] = CpEntry::Double(f64::from_bits((hi << 32) | lo));
                i += 1; // Double occupies 2 constant pool slots
            }
            7 => { let _ = r.u2()?; cp[i] = CpEntry::Class; }
            8 => { let _ = r.u2()?; cp[i] = CpEntry::StringRef; }
            9 | 10 | 11 => {
                let c = r.u2()?;
                let nt = r.u2()?;
                cp[i] = CpEntry::MemberRef(c, nt);
            }
            12 => {
                let n = r.u2()?;
                let d = r.u2()?;
                cp[i] = CpEntry::NameAndType(n, d);
            }
            15 => {
                let _ = r.u1()?;
                let _ = r.u2()?;
                cp[i] = CpEntry::Other;
            }
            16 | 19 | 20 => {
                let _ = r.u2()?;
                cp[i] = CpEntry::Other;
            }
            17 | 18 => {
                let _ = r.u4()?;
                cp[i] = CpEntry::Other;
            }
            other => return Err(jvm_err(format!("unknown constant pool tag {other} at cp[{i}]"))),
        }
        i += 1;
    }

    let _access_flags = r.u2()?;
    let _this_class = r.u2()?;
    let _super_class = r.u2()?;
    let interfaces_count = r.u2()? as usize;
    for _ in 0..interfaces_count {
        let _ = r.u2()?;
    }
    let fields_count = r.u2()? as usize;
    for _ in 0..fields_count {
        let _ = r.u2()?;
        let _ = r.u2()?;
        let _ = r.u2()?;
        let attrs = r.u2()? as usize;
        for _ in 0..attrs {
            let _ = r.u2()?;
            let alen = r.u4()? as usize;
            let _ = r.bytes(alen)?;
        }
    }

    let methods_count = r.u2()? as usize;
    let mut module = PolyModule::new(module_name);
    for _ in 0..methods_count {
        let m_flags = r.u2()?;
        let name_idx = r.u2()? as usize;
        let desc_idx = r.u2()? as usize;
        let m_name = cp_utf8(&cp, name_idx)?;
        let m_desc = cp_utf8(&cp, desc_idx)?;
        let attrs = r.u2()? as usize;
        let mut code_bytes: Option<Vec<u8>> = None;
        for _ in 0..attrs {
            let aname_idx = r.u2()? as usize;
            let alen = r.u4()? as usize;
            let adata = r.bytes(alen)?;
            if cp_utf8(&cp, aname_idx).ok().as_deref() == Some("Code") {
                let mut cr = Reader::new(adata);
                let _max_stack = cr.u2()?;
                let _max_locals = cr.u2()?;
                let clen = cr.u4()? as usize;
                code_bytes = Some(cr.bytes(clen)?.to_vec());
            }
        }

        // Skip constructors and non-static methods (or methods without Code)
        let is_static = (m_flags & 0x0008) != 0;
        if !is_static || m_name == "<init>" || m_name == "<clinit>" {
            continue;
        }
        let Some(cbytes) = code_bytes else {
            continue;
        };
        let (param_specs, ret_type) = match parse_jvm_descriptor(&m_desc) {
            Ok(v) => v,
            Err(_) => continue,
        };

        let mut params = Vec::new();
        let mut slot_names = HashMap::new();
        let mut slot = 0usize;
        for (pidx, (pty, width)) in param_specs.into_iter().enumerate() {
            let pname = format!("p{pidx}");
            slot_names.insert(slot, pname.clone());
            params.push(Param::new(pname, pty));
            slot += width;
        }
        let instrs = decode_bytecode(&cbytes, &cp)?;
        let mut declared = HashMap::new();
        let body = lower_jvm_instrs(&instrs, &slot_names, &mut declared)?;
        module.functions.push(PolyFunction {
            name: m_name,
            source_lang: SourceLang::PolyIr,
            params,
            ret_type,
            noalias: true,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body,
        });
    }

    if module.functions.is_empty() {
        return Err(jvm_err("no compilable static JVM methods found in .class file"));
    }
    Ok(module)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_x86_64::{compile_module_to_x86_64, NativeJitModule};
    use std::fs;
    use std::path::PathBuf;
    use std::process::Command;

    /// Build a minimal spec-compliant `0xCAFEBABE` JVM classfile containing one static method.
    fn build_minimal_jvm_class(method_name: &str, desc: &str, code: &[u8]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&0xCAFE_BABEu32.to_be_bytes());
        buf.extend_from_slice(&0u16.to_be_bytes()); // minor
        buf.extend_from_slice(&52u16.to_be_bytes()); // major (Java 8)
        buf.extend_from_slice(&6u16.to_be_bytes()); // cp_count = 6 (entries 1..5)
        // #1 Utf8 "Test"
        for s in ["Test", method_name, desc, "Code"] {
            buf.push(1);
            buf.extend_from_slice(&(s.len() as u16).to_be_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        // #5 Class -> #1
        buf.push(7);
        buf.extend_from_slice(&1u16.to_be_bytes());
        buf.extend_from_slice(&0x0021u16.to_be_bytes()); // public super
        buf.extend_from_slice(&5u16.to_be_bytes()); // this_class
        buf.extend_from_slice(&0u16.to_be_bytes()); // super_class
        buf.extend_from_slice(&0u16.to_be_bytes()); // interfaces
        buf.extend_from_slice(&0u16.to_be_bytes()); // fields
        buf.extend_from_slice(&1u16.to_be_bytes()); // 1 method
        buf.extend_from_slice(&0x0009u16.to_be_bytes()); // public static
        buf.extend_from_slice(&2u16.to_be_bytes()); // name = #2
        buf.extend_from_slice(&3u16.to_be_bytes()); // desc = #3
        buf.extend_from_slice(&1u16.to_be_bytes()); // 1 attr (Code)
        buf.extend_from_slice(&4u16.to_be_bytes()); // "Code" = #4
        let attr_len = (2 + 2 + 4 + code.len() + 2 + 2) as u32;
        buf.extend_from_slice(&attr_len.to_be_bytes());
        buf.extend_from_slice(&4u16.to_be_bytes()); // max_stack
        buf.extend_from_slice(&4u16.to_be_bytes()); // max_locals
        buf.extend_from_slice(&(code.len() as u32).to_be_bytes());
        buf.extend_from_slice(code);
        buf.extend_from_slice(&0u16.to_be_bytes()); // exception_table
        buf.extend_from_slice(&0u16.to_be_bytes()); // code_attrs
        buf.extend_from_slice(&0u16.to_be_bytes()); // class_attrs
        buf
    }

    #[test]
    fn test_jvm_class_bytecode_loop_compiles_to_native_x86_64_exact() {
        // public static int sum_to_n(int n):
        //   int acc = 0; int i = 1;
        //   while (i <= n) { acc += i; i++; }
        //   return acc;
        let bytecode: Vec<u8> = vec![
            0x03,       // 0: iconst_0
            0x3C,       // 1: istore_1 (acc = 0)
            0x04,       // 2: iconst_1
            0x3D,       // 3: istore_2 (i = 1)
            0x1C,       // 4: iload_2 (i)
            0x1A,       // 5: iload_0 (n)
            0xA3, 0x00, 0x0D, // 6: if_icmpgt +13 -> pc 19
            0x1B,       // 9: iload_1 (acc)
            0x1C,       // 10: iload_2 (i)
            0x60,       // 11: iadd
            0x3C,       // 12: istore_1 (acc)
            0x84, 0x02, 0x01, // 13: iinc 2, 1
            0xA7, 0xFF, 0xF4, // 16: goto -12 -> pc 4
            0x1B,       // 19: iload_1
            0xAC,       // 20: ireturn
        ];
        let cls = build_minimal_jvm_class("jvm_sum_to_n", "(I)I", &bytecode);
        let m = parse_jvm_class_bytes("jvm_mod", &cls).expect("parse_jvm_class_bytes");
        let art = compile_module_to_x86_64(&m).expect("compile_module_to_x86_64");
        let jit = NativeJitModule::from_artifact(&art).expect("NativeJitModule");
        let f: extern "C" fn(i64) -> i64 = unsafe { jit.get_fn("jvm_sum_to_n").expect("jvm_sum_to_n") };
        for n in [0i64, 1, 10, 100, 1000] {
            assert_eq!(f(n), n * (n + 1) / 2, "WrongAcc on jvm_sum_to_n({n})");
        }
    }

    #[test]
    fn test_real_javac_compiled_classfile_to_native_x86_64() {
        let javac = PathBuf::from("/usr/bin/javac");
        if !javac.is_file() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("axon_javac_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let java_path = dir.join("AxonJvmBench.java");
        fs::write(
            &java_path,
            r#"
public class AxonJvmBench {
    public static long poly_eval(long x, long y) {
        return (x * x + 3L * y) - 5L;
    }
    public static long sum_array(long[] a, int n) {
        long acc = 0L;
        int i = 0;
        while (i < n) {
            acc = acc + a[i];
            i++;
        }
        return acc;
    }
}
"#,
        )
        .unwrap();
        let status = Command::new(&javac)
            .arg("-d")
            .arg(&dir)
            .arg(&java_path)
            .status()
            .expect("run javac");
        assert!(status.success(), "javac failed");

        let cls_bytes = fs::read(dir.join("AxonJvmBench.class")).expect("read .class");
        let m = parse_jvm_class_bytes("AxonJvmBench", &cls_bytes).expect("parse real javac .class");
        let art = compile_module_to_x86_64(&m).expect("compile real javac .class to x86_64");
        let jit = NativeJitModule::from_artifact(&art).expect("NativeJitModule");

        let poly: extern "C" fn(i64, i64) -> i64 = unsafe { jit.get_fn("poly_eval").expect("poly_eval") };
        assert_eq!(poly(7, 4), 7 * 7 + 3 * 4 - 5);

        let sum_arr: extern "C" fn(*const i64, i64) -> i64 =
            unsafe { jit.get_fn("sum_array").expect("sum_array") };
        let arr = [10i64, 20, 30, 40, 50];
        assert_eq!(sum_arr(arr.as_ptr(), arr.len() as i64), 150);

        let _ = fs::remove_dir_all(&dir);
    }
}
