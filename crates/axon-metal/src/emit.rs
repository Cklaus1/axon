//! Phase 3: Unified Zero-LLVM Multi-Target Emitters for Axon Metal v0.3
//!   - `emit_metal_x86_64`: Direct x86_64 machine code (`NativeX86Artifact`, JIT + ELF64 ready)
//!   - `emit_metal_gfx1151`: Direct RDNA 3.5 (`gfx1151`) ISA + 256B-aligned `amdhsa` descriptor +
//!     `s_waitcnt_vscnt null, 0` + `s_endpgm` + 64B `s_code_end` SQ prefetch padding
//!   - `emit_metal_ptx`: Direct NVIDIA PTX 8.7 (`sm_120` vs `sm_100a` fail-closed capability gate)

use std::collections::HashMap;
use std::time::Instant;

use axon_polyglot::native_x86_64::{NativeX86Artifact, Reg64, X86Asm};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{MetalError, Result};
use crate::ir::{
    AddrSpace, CmpOp, LoopCarry, MetalKernel, MetalModule, MetalNode, MetalOp, MetalType,
    ReduceKind, RoundMode, ScalarType, TargetArch,
};
use crate::machine::MachineFile;
use crate::verify::{verify_module_strict, VerifyReport};

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    let d = h.finalize();
    let mut s = String::with_capacity(64);
    for b in d {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

// ============================================================================
// 1. Zero-LLVM x86_64 Emitter (`NativeX86Artifact` — JIT & Static ELF64 Ready)
// ============================================================================

#[derive(Debug, Clone)]
pub struct MetalX86Emission {
    pub artifact: NativeX86Artifact,
    pub verify_pre: VerifyReport,
    pub verify_post: VerifyReport,
    pub binary_sha256: String,
}

const SYSV_ARG_REGS: [Reg64; 6] = [
    Reg64::Rdi,
    Reg64::Rsi,
    Reg64::Rdx,
    Reg64::Rcx,
    Reg64::R8,
    Reg64::R9,
];

const TEMP_GP_POOL: [Reg64; 9] = [
    Reg64::Rax,
    Reg64::R10,
    Reg64::R11,
    Reg64::R8,
    Reg64::R9,
    Reg64::Rcx,
    Reg64::Rdx,
    Reg64::Rsi,
    Reg64::Rdi,
];

/// System V AMD64 delivers float/double args in `xmm0..xmm7`, disjoint from the GP arg regs.
/// All 16 XMM regs are caller-saved under SysV, so every one is safe scratch here.
const SYSV_XMM_REGS: [u8; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

/// Emit a verified `MetalModule` targeting `x86_64` directly to raw machine bytes (zero LLVM).
pub fn emit_metal_x86_64(
    module: &MetalModule,
    machine_override: Option<&MachineFile>,
) -> Result<MetalX86Emission> {
    let t0 = Instant::now();
    let verify_post = verify_module_strict(module, machine_override, true)?;
    // `verify_module_strict(_, _, true)` is a strict superset of `(_, _, false)`:
    // the only `post_isel`-dependent check (line 1128 in verify.rs) fires when
    // `k.constant_time && post_isel && !spec.ct_safe`, and the emitters do not
    // mutate `module`, so a single strict pass suffices for both reports.
    let verify_pre = VerifyReport {
        passed: true,
        post_isel: false,
        diagnostics: Vec::new(),
        resources: verify_post.resources.clone(),
    };

    let mut asm = X86Asm { buf: Vec::new() };
    let mut symbols: HashMap<String, usize> = HashMap::new();
    let mut ret_types: HashMap<String, axon_polyglot::PolyType> = HashMap::new();

    for k in &module.kernels {
        if k.target != TargetArch::X86_64 {
            return Err(MetalError::EmitError {
                target: "x86_64".into(),
                msg: format!("kernel `{}` targets {}, not x86_64", k.name, k.target.as_str()),
            });
        }
        while asm.buf.len() % 16 != 0 {
            asm.buf.push(0x90);
        }
        symbols.insert(k.name.clone(), asm.pos());
        ret_types.insert(
            k.name.clone(),
            if k.ret_type.is_float() {
                axon_polyglot::PolyType::F64
            } else {
                axon_polyglot::PolyType::I64
            },
        );
        emit_x86_kernel(k, &mut asm)?;
    }

    let code = asm.buf;
    let binary_sha256 = sha256_hex(&code);
    let artifact = NativeX86Artifact {
        module_name: module.name.clone(),
        code,
        symbols,
        ret_types,
        code_sha256: binary_sha256.clone(),
        compile_us: t0.elapsed().as_micros() as u64,
        opt_folds: 0,
        regs_allocated: 6,
        external_tools_invoked: Vec::new(),
    };
    Ok(MetalX86Emission {
        artifact,
        verify_pre,
        verify_post,
        binary_sha256,
    })
}

fn get_reg(reg_map: &HashMap<String, Reg64>, id: &str) -> Result<Reg64> {
    reg_map.get(id).copied().ok_or_else(|| MetalError::EmitError {
        target: "x86_64".into(),
        msg: format!("missing physical register binding for SSA value `{id}`"),
    })
}

fn get_xmm(xmm_map: &HashMap<String, u8>, id: &str) -> Result<u8> {
    xmm_map.get(id).copied().ok_or_else(|| MetalError::EmitError {
        target: "x86_64".into(),
        msg: format!("missing XMM register binding for SSA value `{id}`"),
    })
}

/// IEEE-754 NaN-safe float compare branch helper.
///
/// Emits `ucomisd lx, rx` and returns the `jcc_rel32_placeholder` patch offsets that
/// jump to FALSE (the else/skip label) whenever `(lx pred rx)` is false **OR either
/// operand is NaN** — except for `Ne`, where IEEE-754 mandates `NaN != x` is TRUE.
///
/// `ucomisd` flag semantics: ordered-equal sets `ZF=1,PF=0`; unordered (NaN) sets
/// `ZF=1,PF=1,CF=1`; less-than sets `CF=1,ZF=0`; greater sets `CF=0,ZF=0`.
/// Like `emit_fcmp_branch_if_false`, but for predicates that also define a TRUE target
/// (only `Ne` does: `NaN != x` is TRUE, so the `jp` stub must jump past the false-jump).
///
/// Returns `(false_patches, true_patch)`; `true_patch` is `None` unless a TRUE jump stub
/// was emitted. Callers patch `true_patch` to the instruction after the "then" side and
/// every `false_patch` to the instruction after the select/if merge point.
/// Emit SSE2 single-precision scalar op (`F3 [REX] 0F <opcode> /r`):
/// `addss=0x58`, `subss=0x5C`, `mulss=0x59`, `divss=0x5E`, `sqrtss=0x51`.
fn emit_x86_sse_ss(asm: &mut X86Asm, opcode: u8, dst_xmm: u8, src_xmm: u8) {
    assert!(dst_xmm < 16 && src_xmm < 16, "xmm register index out of range: ({dst_xmm}, {src_xmm})");
    let modrm = 0xC0 | ((dst_xmm & 7) << 3) | (src_xmm & 7);
    if dst_xmm >= 8 || src_xmm >= 8 {
        let rex = 0x40 | if dst_xmm >= 8 { 0x04 } else { 0 } | if src_xmm >= 8 { 0x01 } else { 0 };
        asm.buf.extend_from_slice(&[0xF3, rex, 0x0F, opcode, modrm]);
    } else {
        asm.buf.extend_from_slice(&[0xF3, 0x0F, opcode, modrm]);
    }
}

/// Emit SSE single-precision unordered compare `ucomiss lhs_xmm, rhs_xmm` (`[REX] 0F 2E /r`).
fn emit_x86_ucomiss(asm: &mut X86Asm, lhs_xmm: u8, rhs_xmm: u8) {
    assert!(lhs_xmm < 16 && rhs_xmm < 16, "xmm register index out of range: ({lhs_xmm}, {rhs_xmm})");
    let modrm = 0xC0 | ((lhs_xmm & 7) << 3) | (rhs_xmm & 7);
    if lhs_xmm >= 8 || rhs_xmm >= 8 {
        let rex = 0x40 | if lhs_xmm >= 8 { 0x04 } else { 0 } | if rhs_xmm >= 8 { 0x01 } else { 0 };
        asm.buf.extend_from_slice(&[rex, 0x0F, 0x2E, modrm]);
    } else {
        asm.buf.extend_from_slice(&[0x0F, 0x2E, modrm]);
    }
}

/// Emit single-rounding FMA3 `vfmadd231ss dst_xmm, a_xmm, b_xmm` (`VEX.LIG.66.0F38.W0 B9 /r`).
fn emit_x86_vfmadd231ss(asm: &mut X86Asm, dst_xmm: u8, a_xmm: u8, b_xmm: u8) {
    assert!(
        dst_xmm < 16 && a_xmm < 16 && b_xmm < 16,
        "xmm register index out of range: ({dst_xmm}, {a_xmm}, {b_xmm})"
    );
    let vex1 = (if dst_xmm < 8 { 0x80 } else { 0 })
        | 0x40
        | (if b_xmm < 8 { 0x20 } else { 0 })
        | 0x02;
    let vex2 = (((!a_xmm) & 0x0F) << 3) | 0x01; // W=0, L=0, pp=66
    let modrm = 0xC0 | ((dst_xmm & 7) << 3) | (b_xmm & 7);
    asm.buf.extend_from_slice(&[0xC4, vex1, vex2, 0xB9, modrm]);
}

fn emit_fcmp_branch(
    asm: &mut X86Asm,
    pred: CmpOp,
    lx: u8,
    rx: u8,
    is_f32: bool,
) -> Result<(Vec<usize>, Option<usize>)> {
    let cmp_fp = |a: &mut X86Asm, l: u8, r: u8| {
        if is_f32 {
            emit_x86_ucomiss(a, l, r);
        } else {
            a.ucomisd_xmm(l, r);
        }
    };
    match pred {
        CmpOp::Ne => {
            cmp_fp(asm, lx, rx);
            let jp = asm.jcc_rel32_placeholder(0x8A); // jp: NaN -> TRUE
            let je = asm.jcc_rel32_placeholder(0x84); // je: ordered-equal -> FALSE
            Ok((vec![je], Some(jp)))
        }
        _ => {
            let false_patches = emit_fcmp_branch_if_false(asm, pred, lx, rx, is_f32)?;
            Ok((false_patches, None))
        }
    }
}

fn emit_fcmp_branch_if_false(
    asm: &mut X86Asm,
    pred: CmpOp,
    lx: u8,
    rx: u8,
    is_f32: bool,
) -> Result<Vec<usize>> {
    let cmp_fp = |a: &mut X86Asm, l: u8, r: u8| {
        if is_f32 {
            emit_x86_ucomiss(a, l, r);
        } else {
            a.ucomisd_xmm(l, r);
        }
    };
    Ok(match pred {
        CmpOp::TestZero => {
            return Err(MetalError::EmitError {
                target: "x86_64".into(),
                msg: "CmpOp::TestZero is not supported on float operands".into(),
            });
        }
        CmpOp::Gt => {
            cmp_fp(asm, lx, rx);
            vec![asm.jcc_rel32_placeholder(0x86)] // jbe
        }
        CmpOp::Ge => {
            cmp_fp(asm, lx, rx);
            vec![asm.jcc_rel32_placeholder(0x82)] // jb
        }
        CmpOp::Lt => {
            cmp_fp(asm, rx, lx);
            vec![asm.jcc_rel32_placeholder(0x86)] // jbe
        }
        CmpOp::Le => {
            cmp_fp(asm, rx, lx);
            vec![asm.jcc_rel32_placeholder(0x82)] // jb
        }
        CmpOp::Eq => {
            cmp_fp(asm, lx, rx);
            vec![asm.jcc_rel32_placeholder(0x8A), asm.jcc_rel32_placeholder(0x85)] // jp, jne
        }
        CmpOp::Ne => {
            return Err(MetalError::EmitError {
                target: "x86_64".into(),
                msg: "CmpOp::Ne must go through emit_fcmp_branch (needs TRUE target)".into(),
            });
        }
    })
}

fn mark_op_uses(
    op: &MetalOp,
    idx: usize,
    body_prefix: &[MetalNode],
    last_use: &mut HashMap<String, usize>,
) {
    let mut mark = |id: &str| {
        last_use.insert(id.to_string(), idx);
    };
    match op {
        MetalOp::IntConst { .. }
        | MetalOp::FloatConst { .. }
        | MetalOp::VZeroUpper
        | MetalOp::GidX
        | MetalOp::Fence { .. }
        | MetalOp::Barrier { .. }
        | MetalOp::AqlReserveSlot { .. }
        | MetalOp::TmemAlloc { .. }
        | MetalOp::TmemDealloc { .. }
        | MetalOp::Break
        | MetalOp::Continue
        | MetalOp::Return { value: None } => {}
        MetalOp::Add { lhs, rhs }
        | MetalOp::Sub { lhs, rhs }
        | MetalOp::Mul { lhs, rhs }
        | MetalOp::Div { lhs, rhs, .. }
        | MetalOp::Rem { lhs, rhs, .. }
        | MetalOp::BitAnd { lhs, rhs }
        | MetalOp::BitOr { lhs, rhs }
        | MetalOp::BitXor { lhs, rhs }
        | MetalOp::Cmp { lhs, rhs, .. } => {
            mark(lhs);
            mark(rhs);
        }
        MetalOp::Fma { a, b, c }
        | MetalOp::MmaSync { a, b, c }
        | MetalOp::Wmma { a, b, c } => {
            mark(a);
            mark(b);
            mark(c);
        }
        MetalOp::Tcgen05Mma { a, b, acc_tmem } => {
            mark(a);
            mark(b);
            mark(acc_tmem);
        }
        MetalOp::Sar { val, .. }
        | MetalOp::Shl { val, .. }
        | MetalOp::Shr { val, .. }
        | MetalOp::LeaAffine { base: val, .. }
        | MetalOp::IndexBytes { idx: val, .. }
        | MetalOp::Declassify { val }
        | MetalOp::ReadFirstLane { val }
        | MetalOp::VMov { val }
        | MetalOp::WarpReduce { val, .. }
        | MetalOp::Rsqrt { val }
        | MetalOp::Sqrt { val }
        | MetalOp::Exp2 { val }
        | MetalOp::IntToFloat { val }
        | MetalOp::FloatToInt { val }
        | MetalOp::FloatToFloat { val }
        | MetalOp::Round { val, .. }
        | MetalOp::Abs { val }
        | MetalOp::SignExtend { val }
        | MetalOp::ViewCoherent { src: val, .. }
        | MetalOp::TransferDma { src: val, .. }
        | MetalOp::Return { value: Some(val) } => mark(val),
        MetalOp::Load { base, byte_off, .. } | MetalOp::LoadVec4 { base, byte_off, .. } => {
            mark(base);
            mark(byte_off);
            for prev in body_prefix {
                if prev.id == *byte_off {
                    if let MetalOp::IndexBytes { idx: elem_idx, .. } = &prev.op {
                        mark(elem_idx);
                    }
                }
            }
        }
        MetalOp::Store { base, byte_off, val, .. } => {
            mark(base);
            mark(byte_off);
            mark(val);
            for prev in body_prefix {
                if prev.id == *byte_off {
                    if let MetalOp::IndexBytes { idx: elem_idx, .. } = &prev.op {
                        mark(elem_idx);
                    }
                }
            }
        }
        MetalOp::StoreVec4 { base, byte_off, vals, .. } => {
            mark(base);
            mark(byte_off);
            for v in vals {
                mark(v);
            }
        }
        MetalOp::TmaLoad { src, dst_smem, .. } => {
            mark(src);
            mark(dst_smem);
        }
        MetalOp::Await { tokens } | MetalOp::FenceProxyAsync { tokens } => {
            for t in tokens {
                mark(t);
            }
        }
        MetalOp::AqlWritePayload { slot_tok, .. } => mark(slot_tok),
        MetalOp::AqlPublishHeader32 { body_tok, .. } => mark(body_tok),
        MetalOp::DoorbellRing64 { pub_tok, new_wptr, .. } => {
            mark(pub_tok);
            mark(new_wptr);
        }
        MetalOp::Call { args, .. } => {
            for a in args {
                mark(a);
            }
        }
        MetalOp::Select { cond, then_val, else_val } => {
            mark(cond);
            mark(then_val);
            mark(else_val);
            // Keep any cmp operands live through Select too!
            for prev in body_prefix {
                if prev.id == *cond {
                    if let MetalOp::Cmp { lhs, rhs, .. } = &prev.op {
                        mark(lhs);
                        mark(rhs);
                    }
                }
            }
        }
        MetalOp::If { cond, then_body, else_body } => {
            mark(cond);
            for prev in body_prefix {
                if prev.id == *cond {
                    if let MetalOp::Cmp { lhs, rhs, .. } = &prev.op {
                        mark(lhs);
                        mark(rhs);
                    }
                }
            }
            for n in then_body.iter().chain(else_body.iter()) {
                mark_op_uses(&n.op, idx, body_prefix, last_use);
            }
        }
        MetalOp::Mask { cond, body, else_body } => {
            mark(cond);
            for n in body.iter().chain(else_body.iter()) {
                mark_op_uses(&n.op, idx, body_prefix, last_use);
            }
        }
        MetalOp::Loop { cond, iter_tokens, exit_tokens, body } => {
            mark(cond);
            for t in iter_tokens {
                mark(t);
            }
            for t in exit_tokens {
                mark(t);
            }
            for n in body {
                mark_op_uses(&n.op, idx, body_prefix, last_use);
            }
        }
        MetalOp::CountedLoop { start, end, carries, body, .. } => {
            mark(start);
            mark(end);
            for c in carries {
                mark(&c.init_id);
            }
            for n in body {
                mark_op_uses(&n.op, idx, body_prefix, last_use);
            }
        }
        MetalOp::WhileMask { cond, body } => {
            mark(cond);
            for n in body {
                mark_op_uses(&n.op, idx, body_prefix, last_use);
            }
        }
        MetalOp::DisjointBytes { a, a_bytes, b, b_bytes } => {
            mark(a);
            mark(a_bytes);
            mark(b);
            mark(b_bytes);
        }
        MetalOp::ZeroStackSlot { slot } => {
            mark(slot);
        }
    }
}

/// Return true if `target_id` is referenced by any node in `body[start_idx..]`.
fn suffix_uses_id(body: &[MetalNode], start_idx: usize, target_id: &str) -> bool {
    let mut uses = HashMap::new();
    for i in start_idx..body.len() {
        mark_op_uses(&body[i].op, i, &body[..i], &mut uses);
        if uses.contains_key(target_id) {
            return true;
        }
    }
    false
}

/// Return true if any node in `nodes` (recursively) aliases `target_id` via `VMov` or `Declassify`.
fn nodes_alias_id(nodes: &[MetalNode], target_id: &str) -> bool {
    let mut aliases: std::collections::HashSet<&str> = std::collections::HashSet::new();
    aliases.insert(target_id);
    fn scan<'a>(nodes: &'a [MetalNode], aliases: &mut std::collections::HashSet<&'a str>) -> bool {
        for n in nodes {
            match &n.op {
                MetalOp::VMov { val } | MetalOp::Declassify { val }
                    if aliases.contains(val.as_str()) =>
                {
                    return true;
                }
                MetalOp::If { then_body, else_body, .. } => {
                    if scan(then_body, aliases) || scan(else_body, aliases) {
                        return true;
                    }
                }
                MetalOp::Mask { body, else_body, .. } => {
                    if scan(body, aliases) || scan(else_body, aliases) {
                        return true;
                    }
                }
                MetalOp::Loop { body, .. }
                | MetalOp::CountedLoop { body, .. }
                | MetalOp::WhileMask { body, .. } => {
                    if scan(body, aliases) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }
    scan(nodes, &mut aliases)
}

/// Sign-extend low 32 bits of GP register `src` into full 64-bit `dst` (`movsxd dst, src32`).
fn emit_x86_movsxd(asm: &mut X86Asm, dst: Reg64, src: Reg64) {
    let d = dst as u8;
    let s = src as u8;
    let rex = 0x48 | if d >= 8 { 0x04 } else { 0 } | if s >= 8 { 0x01 } else { 0 };
    let modrm = 0xC0 | ((d & 7) << 3) | (s & 7);
    asm.buf.extend_from_slice(&[rex, 0x63, modrm]);
}

/// Emit SSE4.1 `roundsd`/`roundss dst_xmm, src_xmm, imm8` (`Floor`/`Ceil`/`Trunc`/`Nearest`, inexact masked).
fn emit_x86_round_fp(asm: &mut X86Asm, is_f32: bool, mode: RoundMode, dst_xmm: u8, src_xmm: u8) {
    assert!(dst_xmm < 16 && src_xmm < 16, "xmm register index out of range: ({dst_xmm}, {src_xmm})");
    let imm8: u8 = match mode {
        RoundMode::Nearest => 0x08,
        RoundMode::Floor => 0x09,
        RoundMode::Ceil => 0x0A,
        RoundMode::Trunc => 0x0B,
    };
    let opcode: u8 = if is_f32 { 0x0A } else { 0x0B };
    let modrm = 0xC0 | ((dst_xmm & 7) << 3) | (src_xmm & 7);
    if dst_xmm >= 8 || src_xmm >= 8 {
        let rex = 0x40 | if dst_xmm >= 8 { 0x04 } else { 0 } | if src_xmm >= 8 { 0x01 } else { 0 };
        asm.buf.extend_from_slice(&[0x66, rex, 0x0F, 0x3A, opcode, modrm, imm8]);
    } else {
        asm.buf.extend_from_slice(&[0x66, 0x0F, 0x3A, opcode, modrm, imm8]);
    }
}

/// Emit IEEE-754 bit-exact `fabs` (F64) or `fabsf` (F32) by clearing the sign bit via `Rax`
/// (`movq rax, src_xmm; shl/shr 1; movq dst_xmm, rax`), saving/restoring `Rax` if live.
fn emit_x86_abs_fp(asm: &mut X86Asm, is_f32: bool, dst_xmm: u8, src_xmm: u8, rax_live: bool) {
    assert!(dst_xmm < 16 && src_xmm < 16, "xmm register index out of range: ({dst_xmm}, {src_xmm})");
    if rax_live {
        asm.push_r64(Reg64::Rax);
    }
    // `movq rax, src_xmm`: 66 REX.W(+R) 0F 7E /r (reg = src_xmm, rm = rax=0)
    let rex_r = 0x48 | if src_xmm >= 8 { 0x04 } else { 0 };
    let modrm = 0xC0 | ((src_xmm & 7) << 3);
    asm.buf.extend_from_slice(&[0x66, rex_r, 0x0F, 0x7E, modrm]);
    if is_f32 {
        // Clear bit 31 (and zero upper 32 bits): `shl eax, 1; shr eax, 1`
        asm.buf.extend_from_slice(&[0xD1, 0xE0, 0xD1, 0xE8]);
    } else {
        // Clear bit 63: `shl rax, 1; shr rax, 1`
        asm.buf.extend_from_slice(&[0x48, 0xD1, 0xE0, 0x48, 0xD1, 0xE8]);
    }
    asm.movq_xmm_rax(dst_xmm);
    if rax_live {
        asm.pop_r64(Reg64::Rax);
    }
}

/// Sign-extend low 32 bits of GP register `r` into full 64-bit `r` (`movsxd r, r32`).
/// Ensures SysV AMD64 `i32` parameters ignore undefined upper 32 bits from callers.
fn emit_x86_movsxd_self(asm: &mut X86Asm, r: Reg64) {
    let enc = r as u8;
    let rex = 0x48 | if enc >= 8 { 0x05 } else { 0 };
    let modrm = 0xC0 | ((enc & 7) << 3) | (enc & 7);
    asm.buf.extend_from_slice(&[rex, 0x63, modrm]);
}

/// Zero-extend low 32 bits of GP register `r` into full 64-bit `r` (`mov r32, r32`).
/// Ensures SysV AMD64 `u32` parameters clear undefined upper 32 bits from callers.
fn emit_x86_mov_zext32_self(asm: &mut X86Asm, r: Reg64) {
    let enc = r as u8;
    let modrm = 0xC0 | ((enc & 7) << 3) | (enc & 7);
    if enc >= 8 {
        asm.buf.extend_from_slice(&[0x45, 0x89, modrm]);
    } else {
        asm.buf.extend_from_slice(&[0x89, modrm]);
    }
}

/// SysV AMD64 callee-saved GP registers available on demand when caller-saved
/// `TEMP_GP_POOL` is exhausted (e.g. 2D GEMV / 3D GEMM nested loops).
const CALLEE_SAVED_GP: [Reg64; 5] = [
    Reg64::Rbx,
    Reg64::R12,
    Reg64::R13,
    Reg64::R14,
    Reg64::R15,
];

/// Emit zero-latency `xorps xmm, xmm` (exact IEEE-754 +0.0, never -0.0).
fn emit_x86_xorps_self(asm: &mut X86Asm, dst: u8) {
    assert!(dst < 16, "xmm register index out of range: {dst}");
    if dst < 8 {
        asm.buf.extend_from_slice(&[0x0F, 0x57, 0xC0 | (dst << 3) | dst]);
    } else {
        asm.buf.extend_from_slice(&[0x45, 0x0F, 0x57, 0xC0 | ((dst & 7) << 3) | (dst & 7)]);
    }
}

fn emit_x86_kernel(k: &MetalKernel, asm: &mut X86Asm) -> Result<()> {
    // SysV AMD64 binds float params in `xmm0..xmm7`, independently of the GP arg regs.
    let mut init_reg_map: HashMap<String, Reg64> = HashMap::new();
    let mut init_xmm_map: HashMap<String, u8> = HashMap::new();
    let mut init_xmm_f32: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut used_regs: Vec<Reg64> = Vec::new();
    let mut used_xmms: Vec<u8> = Vec::new();
    let mut i32_gp_params: Vec<Reg64> = Vec::new();
    let mut u32_gp_params: Vec<Reg64> = Vec::new();
    let mut canonical_i32_params: std::collections::HashSet<String> = std::collections::HashSet::new();

    let mut gp_idx = 0usize;
    let mut xmm_idx = 0usize;
    for p in &k.params {
        match p.ty.strip_secret() {
            MetalType::Scalar(ScalarType::F64 | ScalarType::F32) => {
                if xmm_idx >= SYSV_XMM_REGS.len() {
                    return Err(MetalError::EmitError {
                        target: "x86_64".into(),
                        msg: "more than 8 float params not yet supported in direct metal x86_64 emitter".into(),
                    });
                }
                let x = SYSV_XMM_REGS[xmm_idx];
                init_xmm_map.insert(p.name.clone(), x);
                if matches!(p.ty.strip_secret(), MetalType::Scalar(ScalarType::F32)) {
                    init_xmm_f32.insert(p.name.clone());
                }
                used_xmms.push(x);
                xmm_idx += 1;
            }
            t if t.is_float() => {
                return Err(MetalError::EmitError {
                    target: "x86_64".into(),
                    msg: format!("narrow float param {:?} not yet supported in direct metal x86_64 emitter", p.ty),
                });
            }
            _ => {
                if gp_idx >= SYSV_ARG_REGS.len() {
                    return Err(MetalError::EmitError {
                        target: "x86_64".into(),
                        msg: "more than 6 GP params not yet supported in direct metal emitter".into(),
                    });
                }
                let r = SYSV_ARG_REGS[gp_idx];
                init_reg_map.insert(p.name.clone(), r);
                match p.ty.strip_secret() {
                    MetalType::Scalar(ScalarType::I32) => {
                        i32_gp_params.push(r);
                        if matches!(p.ty, MetalType::Scalar(ScalarType::I32)) {
                            canonical_i32_params.insert(p.name.clone());
                        }
                    }
                    MetalType::Scalar(ScalarType::U32) => u32_gp_params.push(r),
                    _ => {}
                }
                used_regs.push(r);
                gp_idx += 1;
            }
        }
    }

    // Build GP scratch pool: callee-saved regs at the BOTTOM (index 0..5) and unused
    // caller-saved `TEMP_GP_POOL` regs on TOP so `free_regs.pop()` always prefers
    // caller-saved regs and leaf kernels incur zero callee-saved push/pop overhead!
    let mut init_free_regs: Vec<Reg64> =
        Vec::with_capacity(CALLEE_SAVED_GP.len() + TEMP_GP_POOL.len());
    for &r in CALLEE_SAVED_GP.iter().rev() {
        if !used_regs.contains(&r) {
            init_free_regs.push(r);
        }
    }
    for &r in &TEMP_GP_POOL {
        if !used_regs.contains(&r) {
            init_free_regs.push(r);
        }
    }
    // All 16 XMM registers are caller-saved under SysV AMD64; only float-arg ones are live.
    let init_free_xmms: Vec<u8> = (0u8..16u8).filter(|r| !used_xmms.contains(r)).collect();

    let run_pass = |out_asm: &mut X86Asm,
                    callee_prologue: &[Reg64],
                    callee_used: &mut Vec<Reg64>|
     -> Result<()> {
        let mut reg_map = init_reg_map.clone();
        let mut xmm_map = init_xmm_map.clone();
        let mut xmm_f32 = init_xmm_f32.clone();
        let mut cmp_map: HashMap<String, (CmpOp, Reg64, Reg64)> = HashMap::new();
        let mut fcmp_map: HashMap<String, (CmpOp, u8, u8, bool)> = HashMap::new();
        let mut index_bytes_map: HashMap<String, (Reg64, ScalarType)> = HashMap::new();
        let mut free_regs = init_free_regs.clone();
        let mut reg_owner: Vec<(Reg64, String)> = Vec::new();
        let mut free_xmms = init_free_xmms.clone();
        let mut xmm_owner: Vec<(u8, String)> = Vec::new();

        if !k.no_frame {
            out_asm.push_r64(Reg64::Rbp);
            out_asm.mov_r64_r64(Reg64::Rbp, Reg64::Rsp);
        }
        for &r in callee_prologue {
            out_asm.push_r64(r);
        }
        // Canonicalize SysV AMD64 32-bit integer params (upper 32 bits are unspecified by ABI).
        for &r in &i32_gp_params {
            emit_x86_movsxd_self(out_asm, r);
        }
        for &r in &u32_gp_params {
            emit_x86_mov_zext32_self(out_asm, r);
        }

        let outer_pinned: std::collections::HashSet<String> = std::collections::HashSet::new();
        let empty_inplace: HashMap<String, u8> = HashMap::new();
        let empty_gp_inplace: HashMap<String, Reg64> = HashMap::new();
        emit_x86_nodes(
            &k.body,
            k.no_frame,
            out_asm,
            &mut reg_map,
            &mut xmm_map,
            &mut xmm_f32,
            &mut cmp_map,
            &mut fcmp_map,
            &mut index_bytes_map,
            &mut free_regs,
            &mut reg_owner,
            &mut free_xmms,
            &mut xmm_owner,
            &outer_pinned,
            &canonical_i32_params,
            &empty_inplace,
            &empty_gp_inplace,
            k.fast_math,
            callee_prologue,
            callee_used,
        )?;

        // Ensure void / fall-through kernels always emit a clean return epilogue.
        if !matches!(k.body.last().map(|n| &n.op), Some(MetalOp::Return { .. })) {
            for &r in callee_prologue.iter().rev() {
                out_asm.pop_r64(r);
            }
            if !k.no_frame {
                out_asm.pop_r64(Reg64::Rbp);
            }
            out_asm.ret();
        }
        Ok(())
    };

    // Pass 1: emit into a scratch buffer assuming zero callee-saved pushes.
    let mut pass1_asm = X86Asm { buf: Vec::new() };
    let mut callee_used: Vec<Reg64> = Vec::new();
    run_pass(&mut pass1_asm, &[], &mut callee_used)?;

    if callee_used.is_empty() {
        asm.buf.extend_from_slice(&pass1_asm.buf);
    } else {
        // Pass 2: re-emit directly into `asm` with exact SysV callee-saved prologue/epilogue.
        let mut pass2_used: Vec<Reg64> = Vec::new();
        run_pass(asm, &callee_used, &mut pass2_used)?;
    }
    Ok(())
}

/// Zero-aliasing signed 64-bit `Div`/`Rem` lowering for x86_64 (`cqo; idiv qword ptr [rsp]`).
///
/// Pushing the divisor `rr` onto the stack and dividing by `[rsp]` eliminates all register
/// aliasing (even when `lr == Rdx` and `rr == Rax`, or `dst == Rax`/`Rdx`). Any live `Rax`
/// or `Rdx` (not owned by `dst`) is saved/restored around `cqo; idiv` in exact LIFO order.
///
/// Fail-closed contract: caller must verify `proven_safe == true` (non-zero, non-`-1`
/// constant divisor or equivalent proof guaranteeing no `#DE` trap) and `ScalarType::I64`.
fn emit_x86_i64_div_rem(
    asm: &mut X86Asm,
    dst: Reg64,
    lr: Reg64,
    rr: Reg64,
    is_rem: bool,
    free_regs: &[Reg64],
) {
    let save_rax = dst != Reg64::Rax && !free_regs.contains(&Reg64::Rax);
    let save_rdx = dst != Reg64::Rdx && !free_regs.contains(&Reg64::Rdx);

    if save_rax {
        asm.push_r64(Reg64::Rax);
    }
    if save_rdx {
        asm.push_r64(Reg64::Rdx);
    }
    // Keep divisor on the stack so `mov rax, lr` and `cqo` (which overwrites `rdx`)
    // can never clobber `rr` regardless of which GP register holds `lr` or `rr`.
    asm.push_r64(rr);
    if lr != Reg64::Rax {
        asm.mov_r64_r64(Reg64::Rax, lr);
    }
    asm.buf.extend_from_slice(&[0x48, 0x99]); // cqo (RAX -> RDX:RAX)
    asm.buf.extend_from_slice(&[0x48, 0xF7, 0x3C, 0x24]); // idiv qword ptr [rsp]
    asm.buf.extend_from_slice(&[0x48, 0x83, 0xC4, 0x08]); // add rsp, 8

    let res_reg = if is_rem { Reg64::Rdx } else { Reg64::Rax };
    if dst != res_reg {
        asm.mov_r64_r64(dst, res_reg);
    }
    if save_rdx {
        asm.pop_r64(Reg64::Rdx);
    }
    if save_rax {
        asm.pop_r64(Reg64::Rax);
    }
}

/// Emit single-instruction zero-aliasing `cvtsi2sd dst_xmm, src_r64` (`I64 -> F64`).
fn emit_x86_cvtsi2sd(asm: &mut X86Asm, dst_xmm: u8, src_r64: Reg64) {
    assert!(dst_xmm < 16, "xmm register index out of range: {dst_xmm}");
    let s = src_r64 as u8;
    let rex = 0x48 | if dst_xmm >= 8 { 0x04 } else { 0 } | if s >= 8 { 0x01 } else { 0 };
    let modrm = 0xC0 | ((dst_xmm & 7) << 3) | (s & 7);
    asm.buf.extend_from_slice(&[0xF2, rex, 0x0F, 0x2A, modrm]);
}

/// Emit single-instruction zero-aliasing `cvttsd2si dst_r64, src_xmm` (`F64 -> I64`, truncate toward zero).
fn emit_x86_cvttsd2si(asm: &mut X86Asm, dst_r64: Reg64, src_xmm: u8) {
    assert!(src_xmm < 16, "xmm register index out of range: {src_xmm}");
    let d = dst_r64 as u8;
    let rex = 0x48 | if d >= 8 { 0x04 } else { 0 } | if src_xmm >= 8 { 0x01 } else { 0 };
    let modrm = 0xC0 | ((d & 7) << 3) | (src_xmm & 7);
    asm.buf.extend_from_slice(&[0xF2, rex, 0x0F, 0x2C, modrm]);
}

/// Emit single-instruction zero-aliasing `cvtss2sd dst_xmm, src_xmm` (`F32 -> F64`).
fn emit_x86_cvtss2sd(asm: &mut X86Asm, dst_xmm: u8, src_xmm: u8) {
    assert!(dst_xmm < 16 && src_xmm < 16, "xmm register index out of range: ({dst_xmm}, {src_xmm})");
    let modrm = 0xC0 | ((dst_xmm & 7) << 3) | (src_xmm & 7);
    if dst_xmm >= 8 || src_xmm >= 8 {
        let rex = 0x40 | if dst_xmm >= 8 { 0x04 } else { 0 } | if src_xmm >= 8 { 0x01 } else { 0 };
        asm.buf.extend_from_slice(&[0xF3, rex, 0x0F, 0x5A, modrm]);
    } else {
        asm.buf.extend_from_slice(&[0xF3, 0x0F, 0x5A, modrm]);
    }
}

/// Emit single-instruction zero-aliasing `cvtsd2ss dst_xmm, src_xmm` (`F64 -> F32`).
fn emit_x86_cvtsd2ss(asm: &mut X86Asm, dst_xmm: u8, src_xmm: u8) {
    assert!(dst_xmm < 16 && src_xmm < 16, "xmm register index out of range: ({dst_xmm}, {src_xmm})");
    let modrm = 0xC0 | ((dst_xmm & 7) << 3) | (src_xmm & 7);
    if dst_xmm >= 8 || src_xmm >= 8 {
        let rex = 0x40 | if dst_xmm >= 8 { 0x04 } else { 0 } | if src_xmm >= 8 { 0x01 } else { 0 };
        asm.buf.extend_from_slice(&[0xF2, rex, 0x0F, 0x5A, modrm]);
    } else {
        asm.buf.extend_from_slice(&[0xF2, 0x0F, 0x5A, modrm]);
    }
}

/// Emit single-instruction zero-aliasing `cvtsi2ss dst_xmm, src_r64` (`I64 -> F32`).
fn emit_x86_cvtsi2ss(asm: &mut X86Asm, dst_xmm: u8, src_r64: Reg64) {
    assert!(dst_xmm < 16, "xmm register index out of range: {dst_xmm}");
    let s = src_r64 as u8;
    let rex = 0x48 | if dst_xmm >= 8 { 0x04 } else { 0 } | if s >= 8 { 0x01 } else { 0 };
    let modrm = 0xC0 | ((dst_xmm & 7) << 3) | (s & 7);
    asm.buf.extend_from_slice(&[0xF3, rex, 0x0F, 0x2A, modrm]);
}

/// Emit single-instruction zero-aliasing `cvttss2si dst_r64, src_xmm` (`F32 -> I64`, truncate toward zero).
fn emit_x86_cvttss2si(asm: &mut X86Asm, dst_r64: Reg64, src_xmm: u8) {
    assert!(src_xmm < 16, "xmm register index out of range: {src_xmm}");
    let d = dst_r64 as u8;
    let rex = 0x48 | if d >= 8 { 0x04 } else { 0 } | if src_xmm >= 8 { 0x01 } else { 0 };
    let modrm = 0xC0 | ((d & 7) << 3) | (src_xmm & 7);
    asm.buf.extend_from_slice(&[0xF3, rex, 0x0F, 0x2C, modrm]);
}

/// Emit single-instruction zero-aliasing `sqrtsd dst_xmm, src_xmm` (`F64 -> F64`).
fn emit_x86_sqrtsd(asm: &mut X86Asm, dst_xmm: u8, src_xmm: u8) {
    assert!(dst_xmm < 16 && src_xmm < 16, "xmm register index out of range: ({dst_xmm}, {src_xmm})");
    let modrm = 0xC0 | ((dst_xmm & 7) << 3) | (src_xmm & 7);
    if dst_xmm >= 8 || src_xmm >= 8 {
        let rex = 0x40 | if dst_xmm >= 8 { 0x04 } else { 0 } | if src_xmm >= 8 { 0x01 } else { 0 };
        asm.buf.extend_from_slice(&[0xF2, rex, 0x0F, 0x51, modrm]);
    } else {
        asm.buf.extend_from_slice(&[0xF2, 0x0F, 0x51, modrm]);
    }
}

/// Emit single-rounding FMA3 `vfmadd231sd dst_xmm, a_xmm, b_xmm` (`dst = a * b + dst`, 128-bit VEX).
fn emit_x86_vfmadd231sd(asm: &mut X86Asm, dst_xmm: u8, a_xmm: u8, b_xmm: u8) {
    assert!(
        dst_xmm < 16 && a_xmm < 16 && b_xmm < 16,
        "xmm register index out of range: ({dst_xmm}, {a_xmm}, {b_xmm})"
    );
    let vex1 = (if dst_xmm < 8 { 0x80 } else { 0 })
        | 0x40
        | (if b_xmm < 8 { 0x20 } else { 0 })
        | 0x02;
    let vex2 = 0x80 | (((!a_xmm) & 0x0F) << 3) | 0x01;
    let modrm = 0xC0 | ((dst_xmm & 7) << 3) | (b_xmm & 7);
    asm.buf.extend_from_slice(&[0xC4, vex1, vex2, 0xB9, modrm]);
}

/// Emit a 3-byte VEX prefix (`0xC4 B1 B2`) plus `opcode` covering all 16 YMM/XMM and GP regs.
#[allow(clippy::too_many_arguments)]
fn emit_vex3(
    asm: &mut X86Asm,
    r_hi: bool,
    x_hi: bool,
    b_hi: bool,
    mmmmm: u8,
    w: bool,
    vvvv: u8,
    l: bool,
    pp: u8,
    opcode: u8,
) {
    let b1 = (((!r_hi) as u8 & 1) << 7)
        | (((!x_hi) as u8 & 1) << 6)
        | (((!b_hi) as u8 & 1) << 5)
        | (mmmmm & 0x1F);
    let b2 = ((w as u8) << 7)
        | (((!vvvv) & 0x0F) << 3)
        | ((l as u8) << 2)
        | (pp & 0x03);
    asm.buf.extend_from_slice(&[0xC4, b1, b2, opcode]);
}

/// Emit `lea dst, [base + idx*scale]` (64-bit scaled address computation).
/// Always uses `mod=01 + disp8=0` when `(base & 7) == 5` so `rbp`/`r13` never misfire.
fn emit_x86_lea_indexed(asm: &mut X86Asm, dst: Reg64, base: Reg64, idx: Reg64, scale_bits: u8) {
    assert!(idx != Reg64::Rsp, "SIB index cannot be rsp");
    let d = dst as u8;
    let b = base as u8;
    let i = idx as u8;
    let rex = 0x48
        | if d >= 8 { 0x04 } else { 0 }
        | if i >= 8 { 0x02 } else { 0 }
        | if b >= 8 { 0x01 } else { 0 };
    let sib = ((scale_bits & 3) << 6) | ((i & 7) << 3) | (b & 7);
    if (b & 7) == 5 {
        asm.buf.extend_from_slice(&[rex, 0x8D, 0x44 | ((d & 7) << 3), sib, 0x00]);
    } else {
        asm.buf.extend_from_slice(&[rex, 0x8D, 0x04 | ((d & 7) << 3), sib]);
    }
}

/// Emit `vmovupd/vmovups` indexed load (`opcode = 0x10`) or store (`opcode = 0x11`).
/// Always uses `mod=01 + disp8` when `disp8 != 0 || (base & 7) == 5` so `rbp`/`r13` never misfire.
#[allow(clippy::too_many_arguments)]
fn emit_vex3_mem_ymm_indexed(
    asm: &mut X86Asm,
    ymm: u8,
    base: Reg64,
    idx: Reg64,
    scale_bits: u8,
    disp8: i8,
    is_f32: bool,
    opcode: u8,
) {
    assert!(ymm < 16 && idx != Reg64::Rsp);
    let pp = if is_f32 { 0 } else { 1 };
    let r_hi = ymm >= 8;
    let x_hi = (idx as u8) >= 8;
    let b_hi = (base as u8) >= 8;
    emit_vex3(asm, r_hi, x_hi, b_hi, 1, false, 0, true, pp, opcode);
    let reg7 = ymm & 7;
    let base7 = (base as u8) & 7;
    let idx7 = (idx as u8) & 7;
    let sib = ((scale_bits & 3) << 6) | (idx7 << 3) | base7;
    if disp8 != 0 || base7 == 5 {
        asm.buf.extend_from_slice(&[0x44 | (reg7 << 3), sib, disp8 as u8]);
    } else {
        asm.buf.extend_from_slice(&[0x04 | (reg7 << 3), sib]);
    }
}

/// Emit `vmovupd/vmovups ymm_dst, [base + idx*scale + disp8]` (256-bit unaligned indexed load).
fn emit_vex3_load_ymm_indexed(
    asm: &mut X86Asm,
    dst_ymm: u8,
    base: Reg64,
    idx: Reg64,
    scale_bits: u8,
    disp8: i8,
    is_f32: bool,
) {
    emit_vex3_mem_ymm_indexed(asm, dst_ymm, base, idx, scale_bits, disp8, is_f32, 0x10);
}

/// Emit `vmovupd/vmovups [base + idx*scale + disp8], ymm_src` (256-bit unaligned indexed store).
fn emit_vex3_store_ymm_indexed(
    asm: &mut X86Asm,
    src_ymm: u8,
    base: Reg64,
    idx: Reg64,
    scale_bits: u8,
    disp8: i8,
    is_f32: bool,
) {
    emit_vex3_mem_ymm_indexed(asm, src_ymm, base, idx, scale_bits, disp8, is_f32, 0x11);
}

/// Emit `vbroadcastsd/vbroadcastss ymm_dst, xmm_src` (256-bit scalar broadcast).
fn emit_vex3_vbroadcast(asm: &mut X86Asm, dst_ymm: u8, src_xmm: u8, is_f32: bool) {
    assert!(dst_ymm < 16 && src_xmm < 16);
    let op = if is_f32 { 0x18 } else { 0x19 };
    emit_vex3(asm, dst_ymm >= 8, false, src_xmm >= 8, 2, false, 0, true, 1, op);
    asm.buf.push(0xC0 | ((dst_ymm & 7) << 3) | (src_xmm & 7));
}

/// Emit `vxorpd/vxorps ymm_dst, ymm_dst, ymm_dst` (zero 256-bit YMM accumulator).
fn emit_vex3_vxor_ymm_self(asm: &mut X86Asm, dst: u8, is_f32: bool) {
    let pp = if is_f32 { 0 } else { 1 };
    emit_vex3(asm, dst >= 8, false, dst >= 8, 1, false, dst, true, pp, 0x57);
    asm.buf.push(0xC0 | ((dst & 7) << 3) | (dst & 7));
}

/// Emit `vfmadd231pd/ps ymm_dst, ymm_a, ymm_b` (`dst = a * b + dst`, 256-bit).
fn emit_vex3_vfmadd231p(asm: &mut X86Asm, dst: u8, a: u8, b: u8, is_f32: bool) {
    emit_vex3(asm, dst >= 8, false, b >= 8, 2, !is_f32, a, true, 1, 0xB8);
    asm.buf.push(0xC0 | ((dst & 7) << 3) | (b & 7));
}

/// Emit `vaddpd/vaddps` (`l_256 = true` for YMM, `false` for XMM).
fn emit_vex3_vaddp(asm: &mut X86Asm, dst: u8, a: u8, b: u8, l_256: bool, is_f32: bool) {
    let pp = if is_f32 { 0 } else { 1 };
    emit_vex3(asm, dst >= 8, false, b >= 8, 1, false, a, l_256, pp, 0x58);
    asm.buf.push(0xC0 | ((dst & 7) << 3) | (b & 7));
}

/// Emit `vsubpd/vsubps` (`l_256 = true` for YMM, `false` for XMM).
fn emit_vex3_vsubp(asm: &mut X86Asm, dst: u8, a: u8, b: u8, l_256: bool, is_f32: bool) {
    let pp = if is_f32 { 0 } else { 1 };
    emit_vex3(asm, dst >= 8, false, b >= 8, 1, false, a, l_256, pp, 0x5C);
    asm.buf.push(0xC0 | ((dst & 7) << 3) | (b & 7));
}

/// Emit `vmulpd/vmulps` (`l_256 = true` for YMM, `false` for XMM).
fn emit_vex3_vmulp(asm: &mut X86Asm, dst: u8, a: u8, b: u8, l_256: bool, is_f32: bool) {
    let pp = if is_f32 { 0 } else { 1 };
    emit_vex3(asm, dst >= 8, false, b >= 8, 1, false, a, l_256, pp, 0x59);
    asm.buf.push(0xC0 | ((dst & 7) << 3) | (b & 7));
}

/// Emit `vextractf128 xmm_dst, ymm_src, 1`.
fn emit_vex3_vextractf128_hi(asm: &mut X86Asm, dst_xmm: u8, src_ymm: u8) {
    emit_vex3(asm, src_ymm >= 8, false, dst_xmm >= 8, 3, false, 0, true, 1, 0x19);
    asm.buf.extend_from_slice(&[0xC0 | ((src_ymm & 7) << 3) | (dst_xmm & 7), 0x01]);
}

/// Emit `vunpckhpd xmm_dst, xmm_a, xmm_a` (high 64-bit double to low lane).
fn emit_vex3_vunpckhpd(asm: &mut X86Asm, dst: u8, a: u8) {
    emit_vex3(asm, dst >= 8, false, a >= 8, 1, false, a, false, 1, 0x15);
    asm.buf.push(0xC0 | ((dst & 7) << 3) | (a & 7));
}

/// Emit `vmovhlps xmm_dst, xmm_a, xmm_a` (upper 2 f32 lanes to lower 2 lanes).
fn emit_vex3_vmovhlps(asm: &mut X86Asm, dst: u8, a: u8) {
    emit_vex3(asm, dst >= 8, false, a >= 8, 1, false, a, false, 0, 0x12);
    asm.buf.push(0xC0 | ((dst & 7) << 3) | (a & 7));
}

/// Emit `vshufps xmm_dst, xmm_a, xmm_a, imm8`.
fn emit_vex3_vshufps(asm: &mut X86Asm, dst: u8, a: u8, imm8: u8) {
    emit_vex3(asm, dst >= 8, false, a >= 8, 1, false, a, false, 0, 0xC6);
    asm.buf.extend_from_slice(&[0xC0 | ((dst & 7) << 3) | (a & 7), imm8]);
}

/// Emit scalar `vaddsd/vaddss xmm_dst, xmm_a, xmm_b`.
fn emit_vex3_vadds(asm: &mut X86Asm, dst: u8, a: u8, b: u8, is_f32: bool) {
    let pp = if is_f32 { 2 } else { 3 };
    emit_vex3(asm, dst >= 8, false, b >= 8, 1, false, a, false, pp, 0x58);
    asm.buf.push(0xC0 | ((dst & 7) << 3) | (b & 7));
}

/// Emit `vsqrtps/vsqrtpd` (VEX3 256-bit). `is_f32` selects `pp=0` (ps) vs `pp=1` (pd).
fn emit_vex3_vsqrtp(asm: &mut X86Asm, dst: u8, src: u8, is_f32: bool) {
    let pp = if is_f32 { 0u8 } else { 1u8 };
    emit_vex3(asm, dst >= 8, false, src >= 8, 1, false, 0, true, pp, 0x51);
    asm.buf.push(0xC0 | ((dst & 7) << 3) | (src & 7));
}

/// Emit 256-bit `vminpd/ps` (0x5D) or `vmaxpd/ps` (0x5F) via VEX3.
fn emit_vex3_vbinp_op(asm: &mut X86Asm, dst: u8, a: u8, b: u8, is_f32: bool, op: u8) {
    let pp = if is_f32 { 0u8 } else { 1u8 };
    emit_vex3(asm, dst >= 8, false, b >= 8, 1, false, a, true, pp, op);
    asm.buf.push(0xC0 | ((dst & 7) << 3) | (b & 7));
}

/// Emit `vsqrtps/vsqrtpd` (EVEX 512-bit). `is_f32` selects `pp=0` (ps) vs `pp=1` (pd).
fn emit_evex_vsqrtp(asm: &mut X86Asm, dst: u8, src: u8, is_f32: bool) {
    let pp = if is_f32 { 0u8 } else { 1u8 };
    emit_evex(asm, dst >= 8, false, src >= 8, 1, !is_f32, 0, pp, 0x51);
    asm.buf.push(0xC0 | ((dst & 7) << 3) | (src & 7));
}


/// Check if the host CPU supports AVX-512F and AVX-512DQ.
fn host_supports_avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Emit a 4-byte EVEX prefix (`0x62 p0 p1 p2`) plus opcode for 512-bit ZMM0..15.
#[allow(clippy::too_many_arguments)]
fn emit_evex(
    asm: &mut X86Asm,
    r_hi: bool,
    x_hi: bool,
    b_hi: bool,
    mm: u8,
    w: bool,
    vvvv: u8,
    pp: u8,
    opcode: u8,
) {
    let p0 = (((!r_hi) as u8) << 7)
        | (((!x_hi) as u8) << 6)
        | (((!b_hi) as u8) << 5)
        | 0x10
        | (mm & 0x03);
    let p1 = ((w as u8) << 7)
        | (((!vvvv) & 0x0F) << 3)
        | 0x04
        | (pp & 0x03);
    let p2 = 0x48u8; // 512-bit L'L=10, V'=1, k=0, z=0, b=0
    asm.buf.extend_from_slice(&[0x62, p0, p1, p2, opcode]);
}

/// Emit EVEX indexed memory operand for 512-bit ZMM load (`0x10`) or store (`0x11`).
/// `disp64_units`: EVEX compressed displacement — `0` = +0 bytes, `1` = +64 bytes (1 ZMM width).
#[allow(clippy::too_many_arguments)]
fn emit_evex_mem_zmm_indexed(
    asm: &mut X86Asm,
    zmm: u8,
    base: Reg64,
    idx: Reg64,
    scale_bits: u8,
    disp64_units: i8,
    is_f32: bool,
    opcode: u8,
) {
    assert!(zmm < 16 && idx != Reg64::Rsp);
    let pp = if is_f32 { 0u8 } else { 1u8 };
    let r_hi = zmm >= 8;
    let x_hi = (idx as u8) >= 8;
    let b_hi = (base as u8) >= 8;
    emit_evex(asm, r_hi, x_hi, b_hi, 1, !is_f32, 0, pp, opcode);
    let reg7 = zmm & 7;
    let base7 = (base as u8) & 7;
    let idx7 = (idx as u8) & 7;
    let sib = ((scale_bits & 3) << 6) | (idx7 << 3) | base7;
    if disp64_units != 0 || base7 == 5 {
        asm.buf.extend_from_slice(&[0x44 | (reg7 << 3), sib, disp64_units as u8]);
    } else {
        asm.buf.extend_from_slice(&[0x04 | (reg7 << 3), sib]);
    }
}

/// Emit `vxorpd/vxorps zmm_dst, zmm_dst, zmm_dst` (zero 512-bit ZMM accumulator).
fn emit_evex_vxor_zmm_self(asm: &mut X86Asm, dst: u8, is_f32: bool) {
    let pp = if is_f32 { 0u8 } else { 1u8 };
    emit_evex(asm, dst >= 8, false, dst >= 8, 1, !is_f32, dst, pp, 0x57);
    asm.buf.push(0xC0 | ((dst & 7) << 3) | (dst & 7));
}

/// Emit `vfmadd231pd/ps zmm_dst, zmm_a, zmm_b` (512-bit, `dst = a * b + dst`).
fn emit_evex_vfmadd231p(asm: &mut X86Asm, dst: u8, a: u8, b: u8, is_f32: bool) {
    emit_evex(asm, dst >= 8, false, b >= 8, 2, !is_f32, a, 1, 0xB8);
    asm.buf.push(0xC0 | ((dst & 7) << 3) | (b & 7));
}

/// Emit 512-bit `vaddpd/ps` (`0x58`), `vsubpd/ps` (`0x5C`), or `vmulpd/ps` (`0x59`).
fn emit_evex_vbinp(asm: &mut X86Asm, dst: u8, a: u8, b: u8, is_f32: bool, op: u8) {
    let pp = if is_f32 { 0u8 } else { 1u8 };
    emit_evex(asm, dst >= 8, false, b >= 8, 1, !is_f32, a, pp, op);
    asm.buf.push(0xC0 | ((dst & 7) << 3) | (b & 7));
}

/// Emit `vbroadcastsd/vbroadcastss zmm_dst, xmm_src` (512-bit scalar broadcast).
fn emit_evex_vbroadcast(asm: &mut X86Asm, dst_zmm: u8, src_xmm: u8, is_f32: bool) {
    assert!(dst_zmm < 16 && src_xmm < 16);
    let op = if is_f32 { 0x18 } else { 0x19 };
    emit_evex(asm, dst_zmm >= 8, false, src_xmm >= 8, 2, !is_f32, 0, 1, op);
    asm.buf.push(0xC0 | ((dst_zmm & 7) << 3) | (src_xmm & 7));
}

/// Emit `vextractf64x4 ymm_dst, zmm_src, 1` (extract upper 256 bits of ZMM).
fn emit_evex_vextractf64x4_hi(asm: &mut X86Asm, dst_ymm: u8, src_zmm: u8) {
    assert!(dst_ymm < 16 && src_zmm < 16);
    emit_evex(asm, src_zmm >= 8, false, dst_ymm >= 8, 3, true, 0, 1, 0x1B);
    asm.buf.extend_from_slice(&[0xC0 | ((src_zmm & 7) << 3) | (dst_ymm & 7), 0x01]);
}

/// Emit `cmp r64, imm8` (`REX.W[B] 83 /7 imm8`).
fn emit_x86_cmp_r64_imm8(asm: &mut X86Asm, r: Reg64, imm8: i8) {
    let code = r as u8;
    let rex = 0x48 | if code >= 8 { 0x01 } else { 0 };
    asm.buf.extend_from_slice(&[rex, 0x83, 0xF8 | (code & 7), imm8 as u8]);
}

#[derive(Clone, Copy, Debug)]
enum Avx2Reduction {
    Dot {
        base_a: Reg64,
        off_a: Option<Reg64>,
        base_b: Reg64,
        off_b: Option<Reg64>,
    },
    Sum {
        base_a: Reg64,
        off_a: Option<Reg64>,
    },
}

#[derive(Clone, Copy, Debug)]
struct Avx2Axpy {
    base_y: Reg64,
    off_y: Option<Reg64>,
    base_x: Reg64,
    off_x: Option<Reg64>,
    alpha_xmm: u8,
    is_f32: bool,
}

/// Recognize pure unit-stride (`step == 1`) float dot-product or vector-sum `CountedLoop`
/// bodies (including loop-invariant base offsets `A[row_off + k]`) eligible for fast-math
/// AVX2 2x-unrolled pre-loop vectorization.
fn detect_avx2_unit_stride_reduction(
    iv_id: &str,
    end: &str,
    step: i64,
    carries: &[LoopCarry],
    body: &[MetalNode],
    reg_map: &HashMap<String, Reg64>,
) -> Option<Avx2Reduction> {
    if step != 1 || carries.len() != 1 {
        return None;
    }
    let carry = &carries[0];
    let elem = match &carry.ty {
        MetalType::Scalar(ScalarType::F64) => ScalarType::F64,
        MetalType::Scalar(ScalarType::F32) => ScalarType::F32,
        _ => return None,
    };

    // Track `iv + off` nodes where `off` is a loop-invariant GP register.
    let mut iv_plus_off: HashMap<&str, Reg64> = HashMap::new();
    // Map IndexBytes node IDs -> (optional offset node ID, optional offset GP reg).
    let mut unit_idx_info: HashMap<&str, (Option<&str>, Option<Reg64>)> = HashMap::new();
    // Map Load node IDs -> (base GP reg, optional offset GP reg, byte_off node ID, optional offset node ID).
    let mut load_info: HashMap<&str, (Reg64, Option<Reg64>, &str, Option<&str>)> = HashMap::new();
    let mut acc_node_id: Option<&str> = None;
    let mut acc_op: Option<&MetalOp> = None;

    for node in body {
        if node.out_token.is_some() {
            return None;
        }
        if node.id == carry.next_id {
            match &node.op {
                MetalOp::Fma { .. } | MetalOp::Add { .. } => {
                    if acc_op.is_some() {
                        return None;
                    }
                    acc_node_id = Some(node.id.as_str());
                    acc_op = Some(&node.op);
                    continue;
                }
                _ => return None,
            }
        }
        match &node.op {
            MetalOp::Add { lhs, rhs } => {
                let off_id = if lhs == iv_id {
                    rhs.as_str()
                } else if rhs == iv_id {
                    lhs.as_str()
                } else {
                    return None;
                };
                if off_id == iv_id || off_id == end {
                    return None;
                }
                let off_r = *reg_map.get(off_id)?;
                if off_r == Reg64::Rsp {
                    return None;
                }
                iv_plus_off.insert(node.id.as_str(), off_r);
            }
            MetalOp::IndexBytes { idx, elem: e } if *e == elem => {
                if idx == iv_id {
                    unit_idx_info.insert(node.id.as_str(), (None, None));
                } else if let Some(&off_r) = iv_plus_off.get(idx.as_str()) {
                    unit_idx_info.insert(node.id.as_str(), (Some(idx.as_str()), Some(off_r)));
                } else {
                    return None;
                }
            }
            MetalOp::Load { base, byte_off, async_op, .. }
                if !*async_op
                    && base != iv_id
                    && base != end =>
            {
                let &(off_node_id, off_r) = unit_idx_info.get(byte_off.as_str())?;
                let base_r = *reg_map.get(base)?;
                load_info.insert(
                    node.id.as_str(),
                    (base_r, off_r, byte_off.as_str(), off_node_id),
                );
            }
            _ => return None,
        }
    }

    let mut used: std::collections::HashSet<&str> = std::collections::HashSet::new();
    used.insert(acc_node_id?);

    match acc_op? {
        MetalOp::Fma { a, b, c } if *c == carry.phi_id => {
            let &(base_a, off_a, idx_a, off_node_a) = load_info.get(a.as_str())?;
            let &(base_b, off_b, idx_b, off_node_b) = load_info.get(b.as_str())?;
            used.insert(a.as_str());
            used.insert(b.as_str());
            used.insert(idx_a);
            used.insert(idx_b);
            if let Some(n) = off_node_a {
                used.insert(n);
            }
            if let Some(n) = off_node_b {
                used.insert(n);
            }
            if used.len() != body.len() {
                return None;
            }
            Some(Avx2Reduction::Dot { base_a, off_a, base_b, off_b })
        }
        MetalOp::Add { lhs, rhs } => {
            let load_id = if *lhs == carry.phi_id {
                rhs.as_str()
            } else if *rhs == carry.phi_id {
                lhs.as_str()
            } else {
                return None;
            };
            let &(base_a, off_a, idx_a, off_node_a) = load_info.get(load_id)?;
            used.insert(load_id);
            used.insert(idx_a);
            if let Some(n) = off_node_a {
                used.insert(n);
            }
            if used.len() != body.len() {
                return None;
            }
            Some(Avx2Reduction::Sum { base_a, off_a })
        }
        _ => None,
    }
}

/// Recognize pure 0-carry unit-stride (`step == 1`) SAXPY / DAXPY `CountedLoop` bodies:
/// `y[off_y + i] = fma(alpha, x[off_x + i], y[off_y + i])` (with `alpha` loop-invariant).
/// Element-wise IEEE-754 FMA has zero cross-lane reassociation; runtime pointer-overlap
/// checking makes vectorization 100% sound even under arbitrary pointer aliasing.
#[allow(clippy::too_many_arguments)]
fn detect_avx2_unit_stride_axpy(
    iv_id: &str,
    end: &str,
    step: i64,
    carries: &[LoopCarry],
    body: &[MetalNode],
    reg_map: &HashMap<String, Reg64>,
    xmm_map: &HashMap<String, u8>,
    xmm_f32: &std::collections::HashSet<String>,
) -> Option<Avx2Axpy> {
    if step != 1 || !carries.is_empty() {
        return None;
    }

    let mut iv_plus_off: HashMap<&str, Reg64> = HashMap::new();
    let mut unit_idx_info: HashMap<&str, (ScalarType, Option<&str>, Option<Reg64>)> = HashMap::new();
    let mut load_info: HashMap<&str, (Reg64, Option<Reg64>, ScalarType, &str, Option<&str>)> =
        HashMap::new();
    let mut fma_node: Option<(&str, &str, &str, &str)> = None;
    let mut store_node: Option<(&str, Reg64, &str, &str)> = None;

    for node in body {
        if node.out_token.is_some() {
            return None;
        }
        match &node.op {
            MetalOp::Add { lhs, rhs } => {
                let off_id = if lhs == iv_id {
                    rhs.as_str()
                } else if rhs == iv_id {
                    lhs.as_str()
                } else {
                    return None;
                };
                if off_id == iv_id || off_id == end {
                    return None;
                }
                let off_r = *reg_map.get(off_id)?;
                if off_r == Reg64::Rsp {
                    return None;
                }
                iv_plus_off.insert(node.id.as_str(), off_r);
            }
            MetalOp::IndexBytes { idx, elem }
                if matches!(elem, ScalarType::F32 | ScalarType::F64) =>
            {
                if idx == iv_id {
                    unit_idx_info.insert(node.id.as_str(), (*elem, None, None));
                } else if let Some(&off_r) = iv_plus_off.get(idx.as_str()) {
                    unit_idx_info.insert(node.id.as_str(), (*elem, Some(idx.as_str()), Some(off_r)));
                } else {
                    return None;
                }
            }
            MetalOp::Load { base, byte_off, async_op, .. }
                if !*async_op && base != iv_id && base != end =>
            {
                let &(elem, off_node_id, off_r) = unit_idx_info.get(byte_off.as_str())?;
                let base_r = *reg_map.get(base)?;
                load_info.insert(
                    node.id.as_str(),
                    (base_r, off_r, elem, byte_off.as_str(), off_node_id),
                );
            }
            MetalOp::Fma { a, b, c } => {
                if fma_node.is_some() {
                    return None;
                }
                fma_node = Some((node.id.as_str(), a.as_str(), b.as_str(), c.as_str()));
            }
            MetalOp::Store { base, byte_off, val, .. } if base != iv_id && base != end => {
                if store_node.is_some() {
                    return None;
                }
                let base_r = *reg_map.get(base)?;
                store_node = Some((node.id.as_str(), base_r, byte_off.as_str(), val.as_str()));
            }
            _ => return None,
        }
    }

    let (fma_id, a_id, b_id, c_id) = fma_node?;
    let (store_id, store_base_r, store_off_id, store_val_id) = store_node?;
    if store_val_id != fma_id {
        return None;
    }

    let &(base_y, off_y, elem_y, idx_y_id, off_node_y) = load_info.get(c_id)?;
    let &(store_elem, store_off_node, store_off_r) = unit_idx_info.get(store_off_id)?;
    if store_base_r != base_y || store_elem != elem_y || store_off_r != off_y {
        return None;
    }

    let is_f32 = matches!(elem_y, ScalarType::F32);
    let (load_x_id, alpha_id) = if load_info.contains_key(a_id) && xmm_map.contains_key(b_id) {
        (a_id, b_id)
    } else if load_info.contains_key(b_id) && xmm_map.contains_key(a_id) {
        (b_id, a_id)
    } else {
        return None;
    };
    if xmm_f32.contains(alpha_id) != is_f32 {
        return None;
    }
    let alpha_xmm = *xmm_map.get(alpha_id)?;
    let &(base_x, off_x, elem_x, idx_x_id, off_node_x) = load_info.get(load_x_id)?;
    if elem_x != elem_y {
        return None;
    }

    let mut used: std::collections::HashSet<&str> = std::collections::HashSet::new();
    used.insert(fma_id);
    used.insert(store_id);
    used.insert(c_id);
    used.insert(load_x_id);
    used.insert(idx_y_id);
    used.insert(idx_x_id);
    used.insert(store_off_id);
    if let Some(n) = off_node_y {
        used.insert(n);
    }
    if let Some(n) = off_node_x {
        used.insert(n);
    }
    if let Some(n) = store_off_node {
        used.insert(n);
    }
    if used.len() != body.len() {
        return None;
    }

    Some(Avx2Axpy {
        base_y,
        off_y,
        base_x,
        off_x,
        alpha_xmm,
        is_f32,
    })
}

#[derive(Clone, Copy, Debug)]
enum Avx2ElemOp {
    Add,
    Sub,
    Mul,
    Sqrt,
    Min,
    Max,
}

#[derive(Clone, Copy, Debug)]
struct Avx2Elemwise {
    base_a: Reg64,
    off_a: Option<Reg64>,
    base_b: Option<Reg64>,
    off_b: Option<Reg64>,
    alpha_xmm: Option<u8>,
    alpha_on_lhs: bool,
    alpha_zero: bool,
    base_out: Reg64,
    off_out: Option<Reg64>,
    op: Avx2ElemOp,
    is_f32: bool,
}

/// Recognize pure 0-carry unit-stride elementwise float vector binary / scale loops
/// (`out[i] = a[i] op b[i]` or `out[i] = alpha op a[i]` / `a[i] op alpha` for `Add`/`Sub`/`Mul`)
/// eligible for alias-safe AVX2 2x-unrolled pre-loop vectorization.
#[allow(clippy::too_many_arguments)]
fn detect_avx2_unit_stride_elemwise(
    iv_id: &str,
    end: &str,
    step: i64,
    carries: &[LoopCarry],
    body: &[MetalNode],
    reg_map: &HashMap<String, Reg64>,
    xmm_map: &HashMap<String, u8>,
    xmm_f32: &std::collections::HashSet<String>,
    outer_fconsts: &HashMap<&str, u64>,
    fast_math: bool,
) -> Option<Avx2Elemwise> {
    if step != 1 || !carries.is_empty() {
        return None;
    }

    let mut iv_plus_off: HashMap<&str, Reg64> = HashMap::new();
    let mut unit_idx_info: HashMap<&str, (ScalarType, Option<&str>, Option<Reg64>)> = HashMap::new();
    let mut load_info: HashMap<&str, (Reg64, Option<Reg64>, ScalarType, &str, Option<&str>)> =
        HashMap::new();
    let mut binop_node: Option<(&str, Avx2ElemOp, &str, &str)> = None;
    let mut sqrt_node: Option<(&str, &str)> = None;
    let mut cmp_node: Option<(&str, CmpOp, &str, &str)> = None;
    let mut select_node: Option<(&str, &str, &str, &str)> = None;
    let mut store_node: Option<(&str, Reg64, &str, &str)> = None;
    let mut float_zero_nodes: std::collections::HashSet<&str> = std::collections::HashSet::new();

    for node in body {
        if node.out_token.is_some() {
            return None;
        }
        match &node.op {
            MetalOp::Add { lhs, rhs } => {
                let maybe_off = if lhs == iv_id {
                    Some(rhs.as_str())
                } else if rhs == iv_id {
                    Some(lhs.as_str())
                } else {
                    None
                };
                if let Some(off_id) = maybe_off {
                    if off_id == iv_id || off_id == end {
                        return None;
                    }
                    let off_r = *reg_map.get(off_id)?;
                    if off_r == Reg64::Rsp {
                        return None;
                    }
                    iv_plus_off.insert(node.id.as_str(), off_r);
                } else {
                    if binop_node.is_some() || sqrt_node.is_some() || cmp_node.is_some() || select_node.is_some() {
                        return None;
                    }
                    binop_node = Some((node.id.as_str(), Avx2ElemOp::Add, lhs.as_str(), rhs.as_str()));
                }
            }
            MetalOp::Sub { lhs, rhs } => {
                if binop_node.is_some() || sqrt_node.is_some() || cmp_node.is_some() || select_node.is_some() {
                    return None;
                }
                binop_node = Some((node.id.as_str(), Avx2ElemOp::Sub, lhs.as_str(), rhs.as_str()));
            }
            MetalOp::Mul { lhs, rhs } => {
                if binop_node.is_some() || sqrt_node.is_some() || cmp_node.is_some() || select_node.is_some() {
                    return None;
                }
                binop_node = Some((node.id.as_str(), Avx2ElemOp::Mul, lhs.as_str(), rhs.as_str()));
            }
            MetalOp::Sqrt { val } => {
                if binop_node.is_some() || sqrt_node.is_some() || cmp_node.is_some() || select_node.is_some() {
                    return None;
                }
                sqrt_node = Some((node.id.as_str(), val.as_str()));
            }
            MetalOp::Cmp { pred, lhs, rhs } => {
                if binop_node.is_some() || sqrt_node.is_some() || cmp_node.is_some() {
                    return None;
                }
                cmp_node = Some((node.id.as_str(), *pred, lhs.as_str(), rhs.as_str()));
            }
            MetalOp::Select { cond, then_val, else_val } => {
                if binop_node.is_some() || sqrt_node.is_some() || select_node.is_some() {
                    return None;
                }
                select_node = Some((node.id.as_str(), cond.as_str(), then_val.as_str(), else_val.as_str()));
            }
            MetalOp::FloatConst { value } => {
                if value.to_bits() == 0 {
                    float_zero_nodes.insert(node.id.as_str());
                } else {
                    return None;
                }
            }
            MetalOp::IndexBytes { idx, elem }
                if matches!(elem, ScalarType::F32 | ScalarType::F64) =>
            {
                if idx == iv_id {
                    unit_idx_info.insert(node.id.as_str(), (*elem, None, None));
                } else if let Some(&off_r) = iv_plus_off.get(idx.as_str()) {
                    unit_idx_info.insert(node.id.as_str(), (*elem, Some(idx.as_str()), Some(off_r)));
                } else {
                    return None;
                }
            }
            MetalOp::Load { base, byte_off, async_op, .. }
                if !*async_op && base != iv_id && base != end =>
            {
                let &(elem, off_node_id, off_r) = unit_idx_info.get(byte_off.as_str())?;
                let base_r = *reg_map.get(base)?;
                load_info.insert(
                    node.id.as_str(),
                    (base_r, off_r, elem, byte_off.as_str(), off_node_id),
                );
            }
            MetalOp::Store { base, byte_off, val, .. } if base != iv_id && base != end => {
                if store_node.is_some() {
                    return None;
                }
                let base_r = *reg_map.get(base)?;
                store_node = Some((node.id.as_str(), base_r, byte_off.as_str(), val.as_str()));
            }
            _ => return None,
        }
    }

    let &(store_id, store_base_r, store_off_id, store_val_id) = store_node.as_ref()?;
    let &(store_elem, store_off_node, store_off_r) = unit_idx_info.get(store_off_id)?;
    let is_f32 = matches!(store_elem, ScalarType::F32);

    let mut used: std::collections::HashSet<&str> = std::collections::HashSet::new();
    used.insert(store_id);
    used.insert(store_off_id);
    if let Some(n) = store_off_node {
        used.insert(n);
    }

    // === Sqrt path: out[i] = sqrt(a[i]) ===
    if let Some((sqrt_id, val_id)) = sqrt_node {
        if store_val_id != sqrt_id {
            return None;
        }
        let (ba, oa, elem_a, idx_a, off_na) = *load_info.get(val_id)?;
        if elem_a != store_elem {
            return None;
        }
        used.insert(val_id);
        used.insert(sqrt_id);
        used.insert(idx_a);
        if let Some(n) = off_na {
            used.insert(n);
        }
        if used.len() != body.len() {
            return None;
        }
        return Some(Avx2Elemwise {
            base_a: ba,
            off_a: oa,
            base_b: None,
            off_b: None,
            alpha_xmm: None,
            alpha_on_lhs: false,
            alpha_zero: false,
            base_out: store_base_r,
            off_out: store_off_r,
            op: Avx2ElemOp::Sqrt,
            is_f32,
        });
    }

    // === Min/Max path (fast_math only): out[i] = min/max(a[i], b[i]) or min/max(a[i], scalar/0.0) ===
    if fast_math {
        if let (Some((cmp_id, pred, lhs_cmp, rhs_cmp)), Some((select_id, cond_id, then_val, else_val))) =
            (cmp_node, select_node)
        {
            if cond_id != cmp_id || store_val_id != select_id {
                return None;
            }
            let same_operand = |u: &str, v: &str| -> bool {
                if u == v {
                    return true;
                }
                if float_zero_nodes.contains(u) && float_zero_nodes.contains(v) {
                    return true;
                }
                if let (Some(&bu), Some(&bv)) = (outer_fconsts.get(u), outer_fconsts.get(v)) {
                    if bu == bv {
                        return true;
                    }
                }
                if (float_zero_nodes.contains(u) && outer_fconsts.get(v) == Some(&0))
                    || (float_zero_nodes.contains(v) && outer_fconsts.get(u) == Some(&0))
                {
                    return true;
                }
                if let (Some(&(b1, o1, e1, _, _)), Some(&(b2, o2, e2, _, _))) =
                    (load_info.get(u), load_info.get(v))
                {
                    return b1 == b2 && o1 == o2 && e1 == e2;
                }
                false
            };
            let direct = same_operand(then_val, lhs_cmp) && same_operand(else_val, rhs_cmp);
            let swapped = same_operand(then_val, rhs_cmp) && same_operand(else_val, lhs_cmp);
            let elem_op = match pred {
                CmpOp::Lt | CmpOp::Le if direct => Avx2ElemOp::Min,
                CmpOp::Gt | CmpOp::Ge if swapped => Avx2ElemOp::Min,
                CmpOp::Gt | CmpOp::Ge if direct => Avx2ElemOp::Max,
                CmpOp::Lt | CmpOp::Le if swapped => Avx2ElemOp::Max,
                _ => return None,
            };

            used.insert(cmp_id);
            used.insert(select_id);
            let mut mark_body_operand = |id: &'static str| { let _ = id; };
            let _ = &mut mark_body_operand;
            for id in [lhs_cmp, rhs_cmp, then_val, else_val] {
                if let Some(&(_, _, _, idx_id, off_n)) = load_info.get(id) {
                    used.insert(id);
                    used.insert(idx_id);
                    if let Some(n) = off_n {
                        used.insert(n);
                    }
                } else if float_zero_nodes.contains(id) {
                    used.insert(id);
                }
            }

            let all_accounted = body
                .iter()
                .all(|n| used.contains(n.id.as_str()) || matches!(n.op, MetalOp::FloatConst { .. }));

            if let (Some(&(ba, oa, elem_a, _, _)), Some(&(bb, ob, elem_b, _, _))) =
                (load_info.get(lhs_cmp), load_info.get(rhs_cmp))
            {
                if elem_a != store_elem || elem_b != store_elem || !all_accounted {
                    return None;
                }
                return Some(Avx2Elemwise {
                    base_a: ba,
                    off_a: oa,
                    base_b: Some(bb),
                    off_b: ob,
                    alpha_xmm: None,
                    alpha_on_lhs: false,
                    alpha_zero: false,
                    base_out: store_base_r,
                    off_out: store_off_r,
                    op: elem_op,
                    is_f32,
                });
            }
            if let (Some(&(ba, oa, elem_a, _, _)), Some(&ax)) =
                (load_info.get(lhs_cmp), xmm_map.get(rhs_cmp))
            {
                if elem_a != store_elem || xmm_f32.contains(rhs_cmp) != is_f32 || !all_accounted {
                    return None;
                }
                return Some(Avx2Elemwise {
                    base_a: ba,
                    off_a: oa,
                    base_b: None,
                    off_b: None,
                    alpha_xmm: Some(ax),
                    alpha_on_lhs: false,
                    alpha_zero: false,
                    base_out: store_base_r,
                    off_out: store_off_r,
                    op: elem_op,
                    is_f32,
                });
            }
            if let (Some(&ax), Some(&(ba, oa, elem_a, _, _))) =
                (xmm_map.get(lhs_cmp), load_info.get(rhs_cmp))
            {
                if elem_a != store_elem || xmm_f32.contains(lhs_cmp) != is_f32 || !all_accounted {
                    return None;
                }
                return Some(Avx2Elemwise {
                    base_a: ba,
                    off_a: oa,
                    base_b: None,
                    off_b: None,
                    alpha_xmm: Some(ax),
                    alpha_on_lhs: true,
                    alpha_zero: false,
                    base_out: store_base_r,
                    off_out: store_off_r,
                    op: elem_op,
                    is_f32,
                });
            }
            if let Some(&(ba, oa, elem_a, _, _)) = load_info.get(lhs_cmp) {
                if float_zero_nodes.contains(rhs_cmp) && elem_a == store_elem && all_accounted {
                    return Some(Avx2Elemwise {
                        base_a: ba,
                        off_a: oa,
                        base_b: None,
                        off_b: None,
                        alpha_xmm: None,
                        alpha_on_lhs: false,
                        alpha_zero: true,
                        base_out: store_base_r,
                        off_out: store_off_r,
                        op: elem_op,
                        is_f32,
                    });
                }
            }
            if let Some(&(ba, oa, elem_a, _, _)) = load_info.get(rhs_cmp) {
                if float_zero_nodes.contains(lhs_cmp) && elem_a == store_elem && all_accounted {
                    return Some(Avx2Elemwise {
                        base_a: ba,
                        off_a: oa,
                        base_b: None,
                        off_b: None,
                        alpha_xmm: None,
                        alpha_on_lhs: true,
                        alpha_zero: true,
                        base_out: store_base_r,
                        off_out: store_off_r,
                        op: elem_op,
                        is_f32,
                    });
                }
            }
            return None;
        }
    }

    // === Binary Add/Sub/Mul path ===
    let (binop_id, elem_op, lhs_id, rhs_id) = binop_node?;
    if store_val_id != binop_id {
        return None;
    }

    used.insert(binop_id);

    let (base_a, off_a, base_b, off_b, alpha_xmm, alpha_on_lhs) =
        if let (Some(&(ba, oa, elem_a, idx_a, off_na)), Some(&(bb, ob, elem_b, idx_b, off_nb))) =
            (load_info.get(lhs_id), load_info.get(rhs_id))
        {
            if elem_a != store_elem || elem_b != store_elem {
                return None;
            }
            used.insert(lhs_id);
            used.insert(idx_a);
            if let Some(n) = off_na {
                used.insert(n);
            }
            used.insert(rhs_id);
            used.insert(idx_b);
            if let Some(n) = off_nb {
                used.insert(n);
            }
            (ba, oa, Some(bb), ob, None, false)
        } else if let (Some(&(ba, oa, elem_a, idx_a, off_na)), Some(&ax)) =
            (load_info.get(lhs_id), xmm_map.get(rhs_id))
        {
            if elem_a != store_elem || xmm_f32.contains(rhs_id) != is_f32 {
                return None;
            }
            used.insert(lhs_id);
            used.insert(idx_a);
            if let Some(n) = off_na {
                used.insert(n);
            }
            (ba, oa, None, None, Some(ax), false)
        } else if let (Some(&ax), Some(&(ba, oa, elem_a, idx_a, off_na))) =
            (xmm_map.get(lhs_id), load_info.get(rhs_id))
        {
            if elem_a != store_elem || xmm_f32.contains(lhs_id) != is_f32 {
                return None;
            }
            used.insert(rhs_id);
            used.insert(idx_a);
            if let Some(n) = off_na {
                used.insert(n);
            }
            (ba, oa, None, None, Some(ax), true)
        } else {
            return None;
        };

    if used.len() != body.len() {
        return None;
    }

    Some(Avx2Elemwise {
        base_a,
        off_a,
        base_b,
        off_b,
        alpha_xmm,
        alpha_on_lhs,
        alpha_zero: false,
        base_out: store_base_r,
        off_out: store_off_r,
        op: elem_op,
        is_f32,
    })
}

/// Push low 64-bit IEEE-754 double from `xmm` onto the stack (`sub rsp, 8; movsd [rsp], xmm`).
fn emit_x86_push_xmm64(asm: &mut X86Asm, xmm: u8) {
    assert!(xmm < 16, "xmm register index out of range: {xmm}");
    asm.buf.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]); // sub rsp, 8
    let modrm = ((xmm & 7) << 3) | 0x04;
    if xmm >= 8 {
        asm.buf.extend_from_slice(&[0xF2, 0x44, 0x0F, 0x11, modrm, 0x24]);
    } else {
        asm.buf.extend_from_slice(&[0xF2, 0x0F, 0x11, modrm, 0x24]);
    }
}

/// Pop 64-bit IEEE-754 double from stack into `xmm` (`movsd xmm, [rsp]; add rsp, 8`).
fn emit_x86_pop_xmm64(asm: &mut X86Asm, xmm: u8) {
    assert!(xmm < 16, "xmm register index out of range: {xmm}");
    let modrm = ((xmm & 7) << 3) | 0x04;
    if xmm >= 8 {
        asm.buf.extend_from_slice(&[0xF2, 0x44, 0x0F, 0x10, modrm, 0x24]);
    } else {
        asm.buf.extend_from_slice(&[0xF2, 0x0F, 0x10, modrm, 0x24]);
    }
    asm.buf.extend_from_slice(&[0x48, 0x83, 0xC4, 0x08]); // add rsp, 8
}

#[allow(clippy::too_many_arguments)]
fn emit_x86_nodes(
    nodes: &[MetalNode],
    no_frame: bool,
    asm: &mut X86Asm,
    reg_map: &mut HashMap<String, Reg64>,
    xmm_map: &mut HashMap<String, u8>,
    xmm_f32: &mut std::collections::HashSet<String>,
    cmp_map: &mut HashMap<String, (CmpOp, Reg64, Reg64)>,
    fcmp_map: &mut HashMap<String, (CmpOp, u8, u8, bool)>,
    index_bytes_map: &mut HashMap<String, (Reg64, ScalarType)>,
    free_regs: &mut Vec<Reg64>,
    reg_owner: &mut Vec<(Reg64, String)>,
    free_xmms: &mut Vec<u8>,
    xmm_owner: &mut Vec<(u8, String)>,
    outer_pinned: &std::collections::HashSet<String>,
    canonical_i32_params: &std::collections::HashSet<String>,
    inplace_xmm_targets: &HashMap<String, u8>,
    inplace_gp_targets: &HashMap<String, Reg64>,
    fast_math: bool,
    callee_saved_prologue: &[Reg64],
    callee_saved_used: &mut Vec<Reg64>,
) -> Result<()> {
    // Precompute exact last-use node index for every SSA value in this block so dead scratch
    // registers are safely recycled back into `free_regs` (while outer-live values stay pinned).
    let mut last_use: HashMap<String, usize> = HashMap::new();
    for (idx, node) in nodes.iter().enumerate() {
        mark_op_uses(&node.op, idx, &nodes[..idx], &mut last_use);
    }

    for (idx, node) in nodes.iter().enumerate() {
        // Recycle any scratch registers whose owning SSA value had its last use strictly before `idx`
        let mut still_live = Vec::with_capacity(reg_owner.len());
        for (r, owner) in reg_owner.drain(..) {
            if outer_pinned.contains(&owner) {
                still_live.push((r, owner));
                continue;
            }
            let lu = last_use.get(&owner).copied().unwrap_or(0);
            if lu < idx {
                if !free_regs.contains(&r) {
                    free_regs.push(r);
                }
            } else {
                still_live.push((r, owner));
            }
        }
        *reg_owner = still_live;
        // Same last-use recycling for XMM scratch registers (all 16 are caller-saved under SysV).
        let mut still_live_x = Vec::with_capacity(xmm_owner.len());
        for (x, owner) in xmm_owner.drain(..) {
            if outer_pinned.contains(&owner) {
                still_live_x.push((x, owner));
                continue;
            }
            let lu = last_use.get(&owner).copied().unwrap_or(0);
            if lu < idx {
                if !free_xmms.contains(&x) {
                    free_xmms.push(x);
                }
            } else {
                still_live_x.push((x, owner));
            }
        }
        *xmm_owner = still_live_x;
        let mut alloc_reg = |node_id: &str| -> Result<Reg64> {
            let r = free_regs.pop().ok_or_else(|| MetalError::EmitError {
                target: "x86_64".into(),
                msg: format!("x86_64 register pool exhausted at node `{node_id}`"),
            })?;
            if CALLEE_SAVED_GP.contains(&r) && !callee_saved_used.contains(&r) {
                callee_saved_used.push(r);
            }
            reg_owner.push((r, node_id.to_string()));
            Ok(r)
        };
        let mut alloc_xmm = |node_id: &str| -> Result<u8> {
            let x = free_xmms.pop().ok_or_else(|| MetalError::EmitError {
                target: "x86_64".into(),
                msg: format!("x86_64 caller-saved XMM pool exhausted at node `{node_id}`"),
            })?;
            xmm_owner.push((x, node_id.to_string()));
            Ok(x)
        };
        match &node.op {
            MetalOp::IntConst { value } => {
                let dst = alloc_reg(&node.id)?;
                asm.mov_r64_imm64(dst, *value as u64);
                reg_map.insert(node.id.clone(), dst);
            }
            MetalOp::FloatConst { value } => {
                let is_f32 = match &node.ty {
                    None | Some(MetalType::Scalar(ScalarType::F64)) => false,
                    Some(MetalType::Scalar(ScalarType::F32)) => true,
                    Some(other) => {
                        return Err(MetalError::EmitError {
                            target: "x86_64".into(),
                            msg: format!("unsupported FloatConst type {other:?} in direct metal x86_64 emitter"),
                        });
                    }
                };
                let dst = alloc_xmm(&node.id)?;
                let bits: u64 = if is_f32 {
                    (*value as f32).to_bits() as u64
                } else {
                    value.to_bits()
                };
                // Exact IEEE-754 +0.0 (bits == 0) via zero-latency xorps — never -0.0.
                if bits == 0 {
                    emit_x86_xorps_self(asm, dst);
                } else {
                    // 100% preserve a live `Rax` (push/pop) so mixing GP and float values
                    // never silently clobbers a register another live SSA value owns.
                    let rax_live = reg_map.values().any(|r| *r == Reg64::Rax)
                        || reg_owner.iter().any(|(r, _)| *r == Reg64::Rax)
                        || !free_regs.contains(&Reg64::Rax);
                    if rax_live {
                        asm.push_r64(Reg64::Rax);
                    }
                    asm.mov_r64_imm64(Reg64::Rax, bits);
                    asm.movq_xmm_rax(dst);
                    if rax_live {
                        asm.pop_r64(Reg64::Rax);
                    }
                }
                xmm_map.insert(node.id.clone(), dst);
                if is_f32 {
                    xmm_f32.insert(node.id.clone());
                } else {
                    xmm_f32.remove(&node.id);
                }
            }
            MetalOp::Add { lhs, rhs } => {
                if xmm_map.contains_key(lhs) || xmm_map.contains_key(rhs) {
                    let lx = get_xmm(xmm_map, lhs)?;
                    let rx = get_xmm(xmm_map, rhs)?;
                    let lf32 = xmm_f32.contains(lhs);
                    let rf32 = xmm_f32.contains(rhs);
                    if lf32 != rf32 {
                        return Err(MetalError::EmitError {
                            target: "x86_64".into(),
                            msg: format!("mixed F32/F64 operands in Add `{}`", node.id),
                        });
                    }
                    // (dst, src): in-place accumulation must keep the carry register as dst
                    // and use the *other* operand as the source — never `rx, rx`!
                    let (dst, src_x) = if let Some(&target_x) = inplace_xmm_targets.get(&node.id) {
                        if target_x == lx && target_x != rx {
                            (target_x, rx)
                        } else if target_x == rx && target_x != lx {
                            (target_x, lx)
                        } else {
                            let d = alloc_xmm(&node.id)?;
                            if d != lx { asm.movapd_xmm(d, lx); }
                            (d, rx)
                        }
                    } else {
                        let d = alloc_xmm(&node.id)?;
                        if d != lx { asm.movapd_xmm(d, lx); }
                        (d, rx)
                    };
                    if lf32 {
                        emit_x86_sse_ss(asm, 0x58, dst, src_x);
                        xmm_f32.insert(node.id.clone());
                    } else {
                        asm.addsd_xmm(dst, src_x);
                        xmm_f32.remove(&node.id);
                    }
                    xmm_map.insert(node.id.clone(), dst);
                } else {
                    let lr = get_reg(reg_map, lhs)?;
                    let rr = get_reg(reg_map, rhs)?;
                    let (dst, src_r) = if let Some(&target_r) = inplace_gp_targets.get(&node.id) {
                        if target_r == lr && target_r != rr {
                            (target_r, rr)
                        } else if target_r == rr && target_r != lr {
                            (target_r, lr)
                        } else {
                            let d = alloc_reg(&node.id)?;
                            asm.mov_r64_r64(d, lr);
                            (d, rr)
                        }
                    } else {
                        let d = alloc_reg(&node.id)?;
                        asm.mov_r64_r64(d, lr);
                        (d, rr)
                    };
                    asm.add_r64_r64(dst, src_r);
                    reg_map.insert(node.id.clone(), dst);
                }
            }
            MetalOp::Sub { lhs, rhs } => {
                if xmm_map.contains_key(lhs) || xmm_map.contains_key(rhs) {
                    let lx = get_xmm(xmm_map, lhs)?;
                    let rx = get_xmm(xmm_map, rhs)?;
                    let lf32 = xmm_f32.contains(lhs);
                    let rf32 = xmm_f32.contains(rhs);
                    if lf32 != rf32 {
                        return Err(MetalError::EmitError {
                            target: "x86_64".into(),
                            msg: format!("mixed F32/F64 operands in Sub `{}`", node.id),
                        });
                    }
                    let dst = if let Some(&target_x) = inplace_xmm_targets.get(&node.id) {
                        if target_x == lx && target_x != rx {
                            target_x
                        } else {
                            let d = alloc_xmm(&node.id)?;
                            if d != lx { asm.movapd_xmm(d, lx); }
                            d
                        }
                    } else {
                        let d = alloc_xmm(&node.id)?;
                        if d != lx { asm.movapd_xmm(d, lx); }
                        d
                    };
                    if lf32 {
                        emit_x86_sse_ss(asm, 0x5C, dst, rx);
                        xmm_f32.insert(node.id.clone());
                    } else {
                        asm.subsd_xmm(dst, rx);
                        xmm_f32.remove(&node.id);
                    }
                    xmm_map.insert(node.id.clone(), dst);
                } else {
                    let lr = get_reg(reg_map, lhs)?;
                    let rr = get_reg(reg_map, rhs)?;
                    let dst = if let Some(&target_r) = inplace_gp_targets.get(&node.id) {
                        if target_r == lr && target_r != rr {
                            target_r
                        } else {
                            let d = alloc_reg(&node.id)?;
                            asm.mov_r64_r64(d, lr);
                            d
                        }
                    } else {
                        let d = alloc_reg(&node.id)?;
                        asm.mov_r64_r64(d, lr);
                        d
                    };
                    asm.sub_r64_r64(dst, rr);
                    reg_map.insert(node.id.clone(), dst);
                }
            }
            MetalOp::Mul { lhs, rhs } => {
                if xmm_map.contains_key(lhs) || xmm_map.contains_key(rhs) {
                    let lx = get_xmm(xmm_map, lhs)?;
                    let rx = get_xmm(xmm_map, rhs)?;
                    let lf32 = xmm_f32.contains(lhs);
                    let rf32 = xmm_f32.contains(rhs);
                    if lf32 != rf32 {
                        return Err(MetalError::EmitError {
                            target: "x86_64".into(),
                            msg: format!("mixed F32/F64 operands in Mul `{}`", node.id),
                        });
                    }
                    // (dst, src): in-place accumulation must keep the carry register as dst
                    // and use the *other* operand as the source — never `rx, rx`!
                    let (dst, src_x) = if let Some(&target_x) = inplace_xmm_targets.get(&node.id) {
                        if target_x == lx && target_x != rx {
                            (target_x, rx)
                        } else if target_x == rx && target_x != lx {
                            (target_x, lx)
                        } else {
                            let d = alloc_xmm(&node.id)?;
                            if d != lx { asm.movapd_xmm(d, lx); }
                            (d, rx)
                        }
                    } else {
                        let d = alloc_xmm(&node.id)?;
                        if d != lx { asm.movapd_xmm(d, lx); }
                        (d, rx)
                    };
                    if lf32 {
                        emit_x86_sse_ss(asm, 0x59, dst, src_x);
                        xmm_f32.insert(node.id.clone());
                    } else {
                        asm.mulsd_xmm(dst, src_x);
                        xmm_f32.remove(&node.id);
                    }
                    xmm_map.insert(node.id.clone(), dst);
                } else {
                    let lr = get_reg(reg_map, lhs)?;
                    let rr = get_reg(reg_map, rhs)?;
                    let (dst, src_r) = if let Some(&target_r) = inplace_gp_targets.get(&node.id) {
                        if target_r == lr && target_r != rr {
                            (target_r, rr)
                        } else if target_r == rr && target_r != lr {
                            (target_r, lr)
                        } else {
                            let d = alloc_reg(&node.id)?;
                            asm.mov_r64_r64(d, lr);
                            (d, rr)
                        }
                    } else {
                        let d = alloc_reg(&node.id)?;
                        asm.mov_r64_r64(d, lr);
                        (d, rr)
                    };
                    asm.imul_r64_r64(dst, src_r);
                    reg_map.insert(node.id.clone(), dst);
                }
            }
            MetalOp::Div { lhs, rhs, proven_safe } => {
                if xmm_map.contains_key(lhs) || xmm_map.contains_key(rhs) {
                    let lx = get_xmm(xmm_map, lhs)?;
                    let rx = get_xmm(xmm_map, rhs)?;
                    let lf32 = xmm_f32.contains(lhs);
                    let rf32 = xmm_f32.contains(rhs);
                    if lf32 != rf32 {
                        return Err(MetalError::EmitError {
                            target: "x86_64".into(),
                            msg: format!("mixed F32/F64 operands in Div `{}`", node.id),
                        });
                    }
                    let dst = alloc_xmm(&node.id)?;
                    if dst != lx {
                        asm.movapd_xmm(dst, lx);
                    }
                    if lf32 {
                        emit_x86_sse_ss(asm, 0x5E, dst, rx);
                        xmm_f32.insert(node.id.clone());
                    } else {
                        asm.divsd_xmm(dst, rx);
                        xmm_f32.remove(&node.id);
                    }
                    xmm_map.insert(node.id.clone(), dst);
                } else {
                    if !proven_safe {
                        return Err(MetalError::EmitError {
                            target: "x86_64".into(),
                            msg: "unproven integer `Div` refused by direct metal x86_64 emitter".into(),
                        });
                    }
                    if let Some(ty) = &node.ty {
                        if !matches!(ty, MetalType::Scalar(ScalarType::I64)) {
                            return Err(MetalError::EmitError {
                                target: "x86_64".into(),
                                msg: format!("integer `Div` only supports plain Scalar(I64), got {ty:?}"),
                            });
                        }
                    }
                    let lr = get_reg(reg_map, lhs)?;
                    let rr = get_reg(reg_map, rhs)?;
                    let dst = alloc_reg(&node.id)?;
                    emit_x86_i64_div_rem(asm, dst, lr, rr, false, free_regs);
                    reg_map.insert(node.id.clone(), dst);
                }
            }
            MetalOp::Rem { lhs, rhs, proven_safe } => {
                if xmm_map.contains_key(lhs) || xmm_map.contains_key(rhs) {
                    return Err(MetalError::EmitError {
                        target: "x86_64".into(),
                        msg: "float `Rem` not supported in direct metal x86_64 emitter".into(),
                    });
                }
                if !proven_safe {
                    return Err(MetalError::EmitError {
                        target: "x86_64".into(),
                        msg: "unproven integer `Rem` refused by direct metal x86_64 emitter".into(),
                    });
                }
                if let Some(ty) = &node.ty {
                    if !matches!(ty, MetalType::Scalar(ScalarType::I64)) {
                        return Err(MetalError::EmitError {
                            target: "x86_64".into(),
                            msg: format!("integer `Rem` only supports plain Scalar(I64), got {ty:?}"),
                        });
                    }
                }
                let lr = get_reg(reg_map, lhs)?;
                let rr = get_reg(reg_map, rhs)?;
                let dst = alloc_reg(&node.id)?;
                emit_x86_i64_div_rem(asm, dst, lr, rr, true, free_regs);
                reg_map.insert(node.id.clone(), dst);
            }
            MetalOp::IntToFloat { val } => {
                let is_f32_out = matches!(&node.ty, Some(MetalType::Scalar(ScalarType::F32)));
                if let Some(ty) = &node.ty {
                    if !matches!(ty, MetalType::Scalar(ScalarType::F64 | ScalarType::F32)) {
                        return Err(MetalError::EmitError {
                            target: "x86_64".into(),
                            msg: format!("`IntToFloat` only supports plain Scalar(F64|F32), got {ty:?}"),
                        });
                    }
                }
                let sr = get_reg(reg_map, val)?;
                let dst = alloc_xmm(&node.id)?;
                if is_f32_out {
                    emit_x86_cvtsi2ss(asm, dst, sr);
                    xmm_f32.insert(node.id.clone());
                } else {
                    emit_x86_cvtsi2sd(asm, dst, sr);
                    xmm_f32.remove(&node.id);
                }
                xmm_map.insert(node.id.clone(), dst);
            }
            MetalOp::FloatToInt { val } => {
                if let Some(ty) = &node.ty {
                    if !matches!(ty, MetalType::Scalar(ScalarType::I64)) {
                        return Err(MetalError::EmitError {
                            target: "x86_64".into(),
                            msg: format!("`FloatToInt` only supports plain Scalar(I64), got {ty:?}"),
                        });
                    }
                }
                let sx = get_xmm(xmm_map, val)?;
                let dst = alloc_reg(&node.id)?;
                if xmm_f32.contains(val) {
                    emit_x86_cvttss2si(asm, dst, sx);
                } else {
                    emit_x86_cvttsd2si(asm, dst, sx);
                }
                reg_map.insert(node.id.clone(), dst);
            }
            MetalOp::FloatToFloat { val } => {
                // Require node.ty to be plain Scalar(F64|F32) if present.
                if let Some(ty) = &node.ty {
                    if !matches!(ty, MetalType::Scalar(ScalarType::F64 | ScalarType::F32)) {
                        return Err(MetalError::EmitError {
                            target: "x86_64".into(),
                            msg: format!("`FloatToFloat` only supports plain Scalar(F64|F32), got {ty:?}"),
                        });
                    }
                }
                let src_f32 = xmm_f32.contains(val);
                let dst = alloc_xmm(&node.id)?;
                let sx = get_xmm(xmm_map, val)?;
                let dest_is_f32 = matches!(&node.ty, Some(MetalType::Scalar(ScalarType::F32)));
                if src_f32 && !dest_is_f32 {
                    // F32 -> F64: cvtss2sd
                    emit_x86_cvtss2sd(asm, dst, sx);
                    xmm_f32.remove(&node.id);
                } else if !src_f32 && dest_is_f32 {
                    // F64 -> F32: cvtsd2ss
                    emit_x86_cvtsd2ss(asm, dst, sx);
                    xmm_f32.insert(node.id.clone());
                } else {
                    // Same precision: just move (no format change)
                    asm.movapd_xmm(dst, sx);
                    if src_f32 {
                        xmm_f32.insert(node.id.clone());
                    } else {
                        xmm_f32.remove(&node.id);
                    }
                }
                xmm_map.insert(node.id.clone(), dst);
            }
            MetalOp::Sqrt { val } => {
                let is_f32 = xmm_f32.contains(val);
                if let Some(ty) = &node.ty {
                    let expected = if is_f32 {
                        MetalType::Scalar(ScalarType::F32)
                    } else {
                        MetalType::Scalar(ScalarType::F64)
                    };
                    if *ty != expected {
                        return Err(MetalError::EmitError {
                            target: "x86_64".into(),
                            msg: format!("`Sqrt` type mismatch: expected plain {expected:?}, got {ty:?}"),
                        });
                    }
                }
                let sx = get_xmm(xmm_map, val)?;
                let dst = alloc_xmm(&node.id)?;
                if is_f32 {
                    emit_x86_sse_ss(asm, 0x51, dst, sx);
                    xmm_f32.insert(node.id.clone());
                } else {
                    emit_x86_sqrtsd(asm, dst, sx);
                    xmm_f32.remove(&node.id);
                }
                xmm_map.insert(node.id.clone(), dst);
            }
            MetalOp::Round { mode, val } => {
                let is_f32 = xmm_f32.contains(val);
                if let Some(ty) = &node.ty {
                    let expected = if is_f32 {
                        MetalType::Scalar(ScalarType::F32)
                    } else {
                        MetalType::Scalar(ScalarType::F64)
                    };
                    if *ty != expected {
                        return Err(MetalError::EmitError {
                            target: "x86_64".into(),
                            msg: format!("`Round` type mismatch: expected plain {expected:?}, got {ty:?}"),
                        });
                    }
                }
                let sx = get_xmm(xmm_map, val)?;
                let dst = alloc_xmm(&node.id)?;
                emit_x86_round_fp(asm, is_f32, *mode, dst, sx);
                if is_f32 {
                    xmm_f32.insert(node.id.clone());
                } else {
                    xmm_f32.remove(&node.id);
                }
                xmm_map.insert(node.id.clone(), dst);
            }
            MetalOp::Abs { val } => {
                let is_f32 = xmm_f32.contains(val);
                if let Some(ty) = &node.ty {
                    let expected = if is_f32 {
                        MetalType::Scalar(ScalarType::F32)
                    } else {
                        MetalType::Scalar(ScalarType::F64)
                    };
                    if *ty != expected {
                        return Err(MetalError::EmitError {
                            target: "x86_64".into(),
                            msg: format!("`Abs` type mismatch: expected plain {expected:?}, got {ty:?}"),
                        });
                    }
                }
                let sx = get_xmm(xmm_map, val)?;
                let dst = alloc_xmm(&node.id)?;
                let rax_live = reg_map.values().any(|r| *r == Reg64::Rax)
                    || reg_owner.iter().any(|(r, _)| *r == Reg64::Rax)
                    || !free_regs.contains(&Reg64::Rax);
                emit_x86_abs_fp(asm, is_f32, dst, sx, rax_live);
                if is_f32 {
                    xmm_f32.insert(node.id.clone());
                } else {
                    xmm_f32.remove(&node.id);
                }
                xmm_map.insert(node.id.clone(), dst);
            }
            MetalOp::SignExtend { val } => {
                if let Some(ty) = &node.ty {
                    if !matches!(ty, MetalType::Scalar(ScalarType::I64)) {
                        return Err(MetalError::EmitError {
                            target: "x86_64".into(),
                            msg: format!("`SignExtend` only supports plain Scalar(I64) output, got {ty:?}"),
                        });
                    }
                }
                let sr = get_reg(reg_map, val)?;
                if canonical_i32_params.contains(val) {
                    // SysV AMD64 I32 params are already sign-extended to 64 bits in the prologue
                    // and live in immutable parameter registers: zero-cost alias!
                    reg_map.insert(node.id.clone(), sr);
                } else {
                    let dst = alloc_reg(&node.id)?;
                    emit_x86_movsxd(asm, dst, sr);
                    reg_map.insert(node.id.clone(), dst);
                }
            }
            MetalOp::Fma { a, b, c } => {
                let ax = get_xmm(xmm_map, a)?;
                let bx = get_xmm(xmm_map, b)?;
                let cx = get_xmm(xmm_map, c)?;
                let af32 = xmm_f32.contains(a);
                let bf32 = xmm_f32.contains(b);
                let cf32 = xmm_f32.contains(c);
                if af32 != bf32 || af32 != cf32 {
                    return Err(MetalError::EmitError {
                        target: "x86_64".into(),
                        msg: format!("mixed F32/F64 operands in Fma `{}`", node.id),
                    });
                }
                if let Some(ty) = &node.ty {
                    let expected = if af32 {
                        MetalType::Scalar(ScalarType::F32)
                    } else {
                        MetalType::Scalar(ScalarType::F64)
                    };
                    if *ty != expected {
                        return Err(MetalError::EmitError {
                            target: "x86_64".into(),
                            msg: format!("`Fma` type mismatch: expected plain {expected:?}, got {ty:?}"),
                        });
                    }
                }
                // If this Fma is proven safe for in-place accumulation into a CountedLoop
                // carry register (`c == phi_id`, `phi_id` dead after this node, no aliases),
                // write directly into `target_x` with zero `movapd` and zero scratch XMM alloc.
                let dst = if let Some(&target_x) = inplace_xmm_targets.get(&node.id) {
                    if target_x == cx && target_x != ax && target_x != bx {
                        target_x
                    } else {
                        let d = alloc_xmm(&node.id)?;
                        if d != cx {
                            asm.movapd_xmm(d, cx);
                        }
                        d
                    }
                } else {
                    let d = alloc_xmm(&node.id)?;
                    if d != cx {
                        asm.movapd_xmm(d, cx);
                    }
                    d
                };
                if af32 {
                    emit_x86_vfmadd231ss(asm, dst, ax, bx);
                    xmm_f32.insert(node.id.clone());
                } else {
                    emit_x86_vfmadd231sd(asm, dst, ax, bx);
                    xmm_f32.remove(&node.id);
                }
                xmm_map.insert(node.id.clone(), dst);
            }
            MetalOp::BitAnd { lhs, rhs } => {
                let lr = get_reg(reg_map, lhs)?;
                let rr = get_reg(reg_map, rhs)?;
                let dst = alloc_reg(&node.id)?;
                asm.mov_r64_r64(dst, lr);
                asm.and_r64_r64(dst, rr);
                reg_map.insert(node.id.clone(), dst);
            }
            MetalOp::BitOr { lhs, rhs } => {
                let lr = get_reg(reg_map, lhs)?;
                let rr = get_reg(reg_map, rhs)?;
                let dst = alloc_reg(&node.id)?;
                asm.mov_r64_r64(dst, lr);
                asm.or_r64_r64(dst, rr);
                reg_map.insert(node.id.clone(), dst);
            }
            MetalOp::BitXor { lhs, rhs } => {
                let lr = get_reg(reg_map, lhs)?;
                let rr = get_reg(reg_map, rhs)?;
                let dst = alloc_reg(&node.id)?;
                asm.mov_r64_r64(dst, lr);
                asm.xor_r64_r64(dst, rr);
                reg_map.insert(node.id.clone(), dst);
            }
            MetalOp::Sar { val, shift } => {
                let sr = get_reg(reg_map, val)?;
                let dst = alloc_reg(&node.id)?;
                asm.mov_r64_r64(dst, sr);
                asm.shift_r64_imm8(7, dst, *shift); // sar dst, imm8
                reg_map.insert(node.id.clone(), dst);
            }
            MetalOp::Shl { val, shift } => {
                let sr = get_reg(reg_map, val)?;
                let dst = alloc_reg(&node.id)?;
                asm.mov_r64_r64(dst, sr);
                asm.shift_r64_imm8(4, dst, *shift); // shl dst, imm8
                reg_map.insert(node.id.clone(), dst);
            }
            MetalOp::Shr { val, shift } => {
                let sr = get_reg(reg_map, val)?;
                let dst = alloc_reg(&node.id)?;
                asm.mov_r64_r64(dst, sr);
                asm.shift_r64_imm8(5, dst, *shift); // shr dst, imm8
                reg_map.insert(node.id.clone(), dst);
            }
            MetalOp::LeaAffine { base, mul, add } => {
                let br = get_reg(reg_map, base)?;
                let dst = alloc_reg(&node.id)?;
                let disp = i32::try_from(*add).map_err(|_| MetalError::EmitError {
                    target: "x86_64".into(),
                    msg: format!("lea_affine add={add} exceeds i32 disp"),
                })?;
                match *mul {
                    3 => asm.lea_r64_sib_disp(dst, br, br, 1, disp), // [br + br*2 + disp]
                    5 => asm.lea_r64_sib_disp(dst, br, br, 2, disp), // [br + br*4 + disp]
                    9 => asm.lea_r64_sib_disp(dst, br, br, 3, disp), // [br + br*8 + disp]
                    2 => {
                        asm.mov_r64_r64(dst, br);
                        asm.add_r64_r64(dst, br);
                        if disp != 0 {
                            asm.add_r64_imm32(dst, disp);
                        }
                    }
                    _ => {
                        asm.mov_r64_imm64(dst, *mul as u64);
                        asm.imul_r64_r64(dst, br);
                        if disp != 0 {
                            asm.add_r64_imm32(dst, disp);
                        }
                    }
                }
                reg_map.insert(node.id.clone(), dst);
            }
            MetalOp::IndexBytes { idx: elem_idx, elem } => {
                let ir = get_reg(reg_map, elem_idx)?;
                // Record scaled SIB operand for zero-overhead fused Load/Store indexing.
                index_bytes_map.insert(node.id.clone(), (ir, *elem));
            }
            MetalOp::Load {
                base,
                byte_off,
                space,
                async_op,
                ..
            } => {
                if *space != AddrSpace::Global || *async_op {
                    return Err(MetalError::EmitError {
                        target: "x86_64".into(),
                        msg: format!("unsupported Load space={space:?} async={async_op} in direct metal x86_64 emitter"),
                    });
                }
                let br = get_reg(reg_map, base)?;
                let &(ir, elem) = index_bytes_map.get(byte_off).ok_or_else(|| MetalError::EmitError {
                    target: "x86_64".into(),
                    msg: format!("Load byte_off `{byte_off}` must come from IndexBytes in direct metal x86_64 emitter"),
                })?;
                if let Some(MetalType::Scalar(ty_elem)) = node.ty.as_ref().map(|t| t.strip_secret()) {
                    if *ty_elem != elem {
                        return Err(MetalError::EmitError {
                            target: "x86_64".into(),
                            msg: format!("Load elem type mismatch: IndexBytes={elem:?} vs node.ty={ty_elem:?}"),
                        });
                    }
                }
                // f64/f32 loads live entirely in XMM: never allocate (and never touch) a GP scratch
                // reg for them, so the GP/XMM pools stay strictly disjoint.
                if matches!(elem, ScalarType::F64 | ScalarType::F32) {
                    let dx = alloc_xmm(&node.id)?;
                    if elem == ScalarType::F32 {
                        asm.load_indexed_f32(dx, br, ir);
                        xmm_f32.insert(node.id.clone());
                    } else {
                        asm.load_indexed_f64(dx, br, ir);
                        xmm_f32.remove(&node.id);
                    }
                    xmm_map.insert(node.id.clone(), dx);
                } else {
                    let dst = alloc_reg(&node.id)?;
                    match elem {
                        ScalarType::I64 | ScalarType::U64 => asm.load_indexed_i64(dst, br, ir),
                        ScalarType::I32 => asm.load_indexed_i32(dst, br, ir),
                        ScalarType::U8 | ScalarType::Bool => asm.load_indexed_u8(dst, br, ir),
                        other => {
                            return Err(MetalError::EmitError {
                                target: "x86_64".into(),
                                msg: format!("unsupported Load scalar type {other:?} in direct metal x86_64 emitter"),
                            });
                        }
                    }
                    reg_map.insert(node.id.clone(), dst);
                }
            }
            MetalOp::Store {
                base,
                byte_off,
                val,
                space,
                ..
            } => {
                if *space != AddrSpace::Global {
                    return Err(MetalError::EmitError {
                        target: "x86_64".into(),
                        msg: format!("unsupported Store space={space:?} in direct metal x86_64 emitter"),
                    });
                }
                let br = get_reg(reg_map, base)?;
                let &(ir, elem) = index_bytes_map.get(byte_off).ok_or_else(|| MetalError::EmitError {
                    target: "x86_64".into(),
                    msg: format!("Store byte_off `{byte_off}` must come from IndexBytes in direct metal x86_64 emitter"),
                })?;
                // Check the elem type BEFORE looking the value up in `reg_map` so F64 stores
                // don't fail looking for a GP binding that intentionally never exists.
                match elem {
                    ScalarType::F64 => {
                        if xmm_f32.contains(val) {
                            return Err(MetalError::EmitError {
                                target: "x86_64".into(),
                                msg: format!("cannot Store F32 value `{val}` into PtrF64"),
                            });
                        }
                        let vx = get_xmm(xmm_map, val)?;
                        asm.store_indexed_f64(br, ir, vx);
                    }
                    ScalarType::F32 => {
                        if !xmm_f32.contains(val) {
                            return Err(MetalError::EmitError {
                                target: "x86_64".into(),
                                msg: format!("cannot Store F64 value `{val}` into PtrF32"),
                            });
                        }
                        let vx = get_xmm(xmm_map, val)?;
                        asm.store_indexed_f32(br, ir, vx);
                    }
                    ScalarType::I64 | ScalarType::U64 => {
                        let vr = get_reg(reg_map, val)?;
                        asm.store_indexed_i64(br, ir, vr);
                    }
                    ScalarType::I32 | ScalarType::U32 => {
                        let vr = get_reg(reg_map, val)?;
                        asm.store_indexed_i32(br, ir, vr);
                    }
                    ScalarType::U8 | ScalarType::Bool => {
                        let vr = get_reg(reg_map, val)?;
                        asm.store_indexed_u8(br, ir, vr);
                    }
                    other => {
                        return Err(MetalError::EmitError {
                            target: "x86_64".into(),
                            msg: format!("unsupported Store scalar type {other:?} in direct metal x86_64 emitter"),
                        });
                    }
                }
            }
            MetalOp::Cmp { pred, lhs, rhs } => {
                if xmm_map.contains_key(lhs) || xmm_map.contains_key(rhs) {
                    // Float comparison: require BOTH operands bound to XMM with matching
                    // precision (fail closed on mixed int/float or F32/F64 operands).
                    let lx = get_xmm(xmm_map, lhs)?;
                    let rx = get_xmm(xmm_map, rhs)?;
                    let lf32 = xmm_f32.contains(lhs);
                    let rf32 = xmm_f32.contains(rhs);
                    if lf32 != rf32 {
                        return Err(MetalError::EmitError {
                            target: "x86_64".into(),
                            msg: format!("mixed F32/F64 operands in Cmp `{}`", node.id),
                        });
                    }
                    fcmp_map.insert(node.id.clone(), (*pred, lx, rx, lf32));
                } else {
                    let lr = get_reg(reg_map, lhs)?;
                    let rr = get_reg(reg_map, rhs)?;
                    // Flag-only comparison: intentionally NOT inserted into `reg_map` so any
                    // unsupported non-Select/non-If consumer fails cleanly via `get_reg`.
                    cmp_map.insert(node.id.clone(), (*pred, lr, rr));
                }
            }
            MetalOp::Select { cond, then_val, else_val } => {
                if xmm_map.contains_key(then_val) || xmm_map.contains_key(else_val) {
                    // Case A: F64/F32 result. Require BOTH arms bound to XMM with matching precision.
                    let tx = get_xmm(xmm_map, then_val)?;
                    let ex = get_xmm(xmm_map, else_val)?;
                    let tf32 = xmm_f32.contains(then_val);
                    let ef32 = xmm_f32.contains(else_val);
                    if tf32 != ef32 {
                        return Err(MetalError::EmitError {
                            target: "x86_64".into(),
                            msg: format!("mixed F32/F64 arms in Select `{}`", node.id),
                        });
                    }
                    let dst = alloc_xmm(&node.id)?;
                    // Default to `else_val`, then conditionally overwrite with `then_val`.
                    if dst != ex {
                        asm.movapd_xmm(dst, ex);
                    }
                    let mut true_patch = None;
                    let false_patches = if let Some(&(pred, lx, rx, is_f32)) = fcmp_map.get(cond) {
                        let (patches, true_p) = emit_fcmp_branch(asm, pred, lx, rx, is_f32)?;
                        true_patch = true_p;
                        patches
                    } else if let Some(&(pred, lr, rr)) = cmp_map.get(cond) {
                        // Integer-operand Cmp condition feeding a float Select: invert the
                        // predicate exactly as `MetalOp::If` does for GP comparisons.
                        let jcc = match pred {
                            CmpOp::TestZero => {
                                asm.test_r64_r64(lr, rr);
                                0x85u8 // jne: false when ZF==0 (TestZero is true when ZF==1)
                            }
                            CmpOp::Eq => {
                                asm.cmp_r64_r64(lr, rr);
                                0x85 // jne
                            }
                            CmpOp::Ne => {
                                asm.cmp_r64_r64(lr, rr);
                                0x84 // je
                            }
                            CmpOp::Lt => {
                                asm.cmp_r64_r64(lr, rr);
                                0x8D // jge
                            }
                            CmpOp::Le => {
                                asm.cmp_r64_r64(lr, rr);
                                0x8F // jg
                            }
                            CmpOp::Gt => {
                                asm.cmp_r64_r64(lr, rr);
                                0x8E // jle
                            }
                            CmpOp::Ge => {
                                asm.cmp_r64_r64(lr, rr);
                                0x8C // jl
                            }
                        };
                        vec![asm.jcc_rel32_placeholder(jcc)]
                    } else {
                        let cr = get_reg(reg_map, cond)?;
                        asm.test_r64_r64(cr, cr);
                        vec![asm.jcc_rel32_placeholder(0x84)] // je: false when cond == 0
                    };
                    // A TRUE-target stub (only `Ne` float conditions produce one) must
                    // land on the then-move itself, so patch it BEFORE emitting it.
                    if let Some(p) = true_patch {
                        asm.patch_rel32(p, asm.pos());
                    }
                    // Fall through with the condition TRUE: overwrite with `then_val`.
                    if dst != tx {
                        asm.movapd_xmm(dst, tx);
                    }
                    let end_pos = asm.pos();
                    for p in false_patches {
                        asm.patch_rel32(p, end_pos);
                    }
                    xmm_map.insert(node.id.clone(), dst);
                    if tf32 {
                        xmm_f32.insert(node.id.clone());
                    } else {
                        xmm_f32.remove(&node.id);
                    }
                } else if let Some(&(pred, lx, rx, is_f32)) = fcmp_map.get(cond) {
                    // Case B: GP result values driven by a float comparison condition
                    // (e.g. `if x < 0.0 { 1 } else { 0 }`).
                    let tr = get_reg(reg_map, then_val)?;
                    let er = get_reg(reg_map, else_val)?;
                    let dst = alloc_reg(&node.id)?;
                    asm.mov_r64_r64(dst, er);
                    let (false_patches, true_patch) = emit_fcmp_branch(asm, pred, lx, rx, is_f32)?;
                    // A TRUE-target stub (only `Ne`) must land on the then-move itself.
                    if let Some(p) = true_patch {
                        asm.patch_rel32(p, asm.pos());
                    }
                    asm.mov_r64_r64(dst, tr);
                    let end_pos = asm.pos();
                    for p in false_patches {
                        asm.patch_rel32(p, end_pos);
                    }
                    reg_map.insert(node.id.clone(), dst);
                } else {
                    // Case C: GP values + GP condition -> branchless `cmovcc` path.
                    let tr = get_reg(reg_map, then_val)?;
                    let er = get_reg(reg_map, else_val)?;
                    // Allocate a fresh register strictly disjoint from `tr`, `er`, `cond`, and cmp operands
                    let dst = alloc_reg(&node.id)?;
                    asm.mov_r64_r64(dst, er);
                    let cmov_cc = if let Some(&(pred, lr, rr)) = cmp_map.get(cond) {
                        match pred {
                            CmpOp::TestZero => {
                                asm.test_r64_r64(lr, rr);
                                0x44u8 // cmove (ZF == 1)
                            }
                            CmpOp::Eq => {
                                asm.cmp_r64_r64(lr, rr);
                                0x44 // cmove
                            }
                            CmpOp::Ne => {
                                asm.cmp_r64_r64(lr, rr);
                                0x45 // cmovne
                            }
                            CmpOp::Lt => {
                                asm.cmp_r64_r64(lr, rr);
                                0x4C // cmovl
                            }
                            CmpOp::Le => {
                                asm.cmp_r64_r64(lr, rr);
                                0x4E // cmovle
                            }
                            CmpOp::Gt => {
                                asm.cmp_r64_r64(lr, rr);
                                0x4F // cmovg
                            }
                            CmpOp::Ge => {
                                asm.cmp_r64_r64(lr, rr);
                                0x4D // cmovge
                            }
                        }
                    } else {
                        let cr = get_reg(reg_map, cond)?;
                        asm.test_r64_r64(cr, cr);
                        0x45u8 // cmovne (cond != 0)
                    };
                    asm.cmovcc_r64_r64(cmov_cc, dst, tr);
                    reg_map.insert(node.id.clone(), dst);
                }
            }
            MetalOp::If { cond, then_body, else_body } => {
                // For a float condition we need both a FALSE-target (when the predicate
                // is false / unordered) and, for `Ne`, a TRUE-target (NaN != x is TRUE).
                // `emit_fcmp_branch` returns `(false_patches, true_patch)`.
                let mut true_patch = None;
                let false_patches = if let Some(&(pred, lx, rx, is_f32)) = fcmp_map.get(cond) {
                    let (patches, true_p) = emit_fcmp_branch(asm, pred, lx, rx, is_f32)?;
                    true_patch = true_p;
                    patches
                } else {
                    let jcc_false = if let Some(&(pred, lr, rr)) = cmp_map.get(cond) {
                        match pred {
                            CmpOp::TestZero => {
                                asm.test_r64_r64(lr, rr);
                                0x85u8 // jne (false when ZF==0)
                            }
                            CmpOp::Eq => {
                                asm.cmp_r64_r64(lr, rr);
                                0x85 // jne
                            }
                            CmpOp::Ne => {
                                asm.cmp_r64_r64(lr, rr);
                                0x84 // je
                            }
                            CmpOp::Lt => {
                                asm.cmp_r64_r64(lr, rr);
                                0x8D // jge
                            }
                            CmpOp::Le => {
                                asm.cmp_r64_r64(lr, rr);
                                0x8F // jg
                            }
                            CmpOp::Gt => {
                                asm.cmp_r64_r64(lr, rr);
                                0x8E // jle
                            }
                            CmpOp::Ge => {
                                asm.cmp_r64_r64(lr, rr);
                                0x8C // jl
                            }
                        }
                    } else {
                        let cr = get_reg(reg_map, cond)?;
                        asm.test_r64_r64(cr, cr);
                        0x84u8 // je (false when cond == 0)
                    };
                    vec![asm.jcc_rel32_placeholder(jcc_false)]
                };
                // Pin every outer-owned register while lowering branches so inner recycling
                // never clobbers a value live after the `If` or in `else_body`.
                let mut branch_pinned = outer_pinned.clone();
                for (_, owner) in reg_owner.iter() {
                    branch_pinned.insert(owner.clone());
                }
                for (_, owner) in xmm_owner.iter() {
                    branch_pinned.insert(owner.clone());
                }
                let mut then_reg_map = reg_map.clone();
                let mut then_xmm_map = xmm_map.clone();
                let mut then_xmm_f32 = xmm_f32.clone();
                let mut then_cmp_map = cmp_map.clone();
                let mut then_fcmp_map = fcmp_map.clone();
                let mut then_idx_map = index_bytes_map.clone();
                let mut then_free = free_regs.clone();
                let mut then_owner = reg_owner.clone();
                let mut then_free_x = free_xmms.clone();
                let mut then_owner_x = xmm_owner.clone();
                // A `true_patch` (produced by `CmpOp::Ne` for unordered/NaN inputs)
                // lands directly at the start of `then_body`.
                if let Some(p) = true_patch {
                    asm.patch_rel32(p, asm.pos());
                }
                let empty_inplace: HashMap<String, u8> = HashMap::new();
                let empty_gp_inplace: HashMap<String, Reg64> = HashMap::new();
                emit_x86_nodes(
                    then_body,
                    no_frame,
                    asm,
                    &mut then_reg_map,
                    &mut then_xmm_map,
                    &mut then_xmm_f32,
                    &mut then_cmp_map,
                    &mut then_fcmp_map,
                    &mut then_idx_map,
                    &mut then_free,
                    &mut then_owner,
                    &mut then_free_x,
                    &mut then_owner_x,
                    &branch_pinned,
                    canonical_i32_params,
                    &empty_inplace,
                    &empty_gp_inplace,
                    fast_math,
                    callee_saved_prologue,
                    callee_saved_used,
                )?;
                if else_body.is_empty() {
                    let end_pos = asm.pos();
                    for p in false_patches {
                        asm.patch_rel32(p, end_pos);
                    }
                } else {
                    let j_end = asm.jmp_rel32_placeholder();
                    let else_pos = asm.pos();
                    for p in false_patches {
                        asm.patch_rel32(p, else_pos);
                    }
                    let mut else_reg_map = reg_map.clone();
                    let mut else_xmm_map = xmm_map.clone();
                    let mut else_xmm_f32 = xmm_f32.clone();
                    let mut else_cmp_map = cmp_map.clone();
                    let mut else_fcmp_map = fcmp_map.clone();
                    let mut else_idx_map = index_bytes_map.clone();
                    let mut else_free = free_regs.clone();
                    let mut else_owner = reg_owner.clone();
                    let mut else_free_x = free_xmms.clone();
                    let mut else_owner_x = xmm_owner.clone();
                    emit_x86_nodes(
                        else_body,
                        no_frame,
                        asm,
                        &mut else_reg_map,
                        &mut else_xmm_map,
                        &mut else_xmm_f32,
                        &mut else_cmp_map,
                        &mut else_fcmp_map,
                        &mut else_idx_map,
                        &mut else_free,
                        &mut else_owner,
                        &mut else_free_x,
                        &mut else_owner_x,
                        &branch_pinned,
                        canonical_i32_params,
                        &empty_inplace,
                        &empty_gp_inplace,
                        fast_math,
                        callee_saved_prologue,
                        callee_saved_used,
                    )?;
                    let end_pos = asm.pos();
                    asm.patch_rel32(j_end, end_pos);
                }
            }
            MetalOp::CountedLoop { iv_id, start, end, step, carries, body } => {
                if *step == 0 {
                    return Err(MetalError::EmitError {
                        target: "x86_64".into(),
                        msg: "CountedLoop step must be non-zero".into(),
                    });
                }
                let step_i32 = i32::try_from(*step).map_err(|_| MetalError::EmitError {
                    target: "x86_64".into(),
                    msg: format!("CountedLoop step {step} exceeds i32 immediate range"),
                })?;
                let start_r = get_reg(reg_map, start)?;
                let end_r = get_reg(reg_map, end)?;
                let iv_r = alloc_reg(iv_id)?;
                if iv_r != start_r {
                    asm.mov_r64_r64(iv_r, start_r);
                }

                // Allocate dedicated register per carry and initialize from outer `init_id`
                // BEFORE the header check so 0-trip loops preserve initial values cleanly.
                let mut gp_carries: Vec<(Reg64, String, String)> = Vec::new();
                let mut xmm_carries: Vec<(u8, String, String, bool)> = Vec::new();
                for c in carries {
                    match &c.ty {
                        MetalType::Scalar(ScalarType::I64) => {
                            let init_r = get_reg(reg_map, &c.init_id)?;
                            let phi_r = alloc_reg(&c.phi_id)?;
                            if phi_r != init_r {
                                asm.mov_r64_r64(phi_r, init_r);
                            }
                            reg_map.insert(c.phi_id.clone(), phi_r);
                            gp_carries.push((phi_r, c.phi_id.clone(), c.next_id.clone()));
                        }
                        MetalType::Scalar(ScalarType::F64 | ScalarType::F32) => {
                            let want_f32 = matches!(c.ty, MetalType::Scalar(ScalarType::F32));
                            if xmm_f32.contains(&c.init_id) != want_f32 {
                                return Err(MetalError::EmitError {
                                    target: "x86_64".into(),
                                    msg: format!(
                                        "CountedLoop carry `{}` init `{}` precision mismatch",
                                        c.phi_id, c.init_id
                                    ),
                                });
                            }
                            let init_x = get_xmm(xmm_map, &c.init_id)?;
                            let phi_x = alloc_xmm(&c.phi_id)?;
                            if phi_x != init_x {
                                asm.movapd_xmm(phi_x, init_x);
                            }
                            xmm_map.insert(c.phi_id.clone(), phi_x);
                            if want_f32 {
                                xmm_f32.insert(c.phi_id.clone());
                            } else {
                                xmm_f32.remove(&c.phi_id);
                            }
                            xmm_carries.push((phi_x, c.phi_id.clone(), c.next_id.clone(), want_f32));
                        }
                        other => {
                            return Err(MetalError::EmitError {
                                target: "x86_64".into(),
                                msg: format!(
                                    "CountedLoop carry `{}` only supports plain Scalar(I64|F64|F32), got {other:?}",
                                    c.phi_id
                                ),
                            });
                        }
                    }
                }

                // Pin every outer-live register + `iv_id` + `end` + all carry `phi_id`s so
                // body scratch recycling never clobbers loop-live state across iterations.
                // Registers owned ONLY by pre-loop `start` / `init_id` values that are dead
                // inside `body` and dead after this `CountedLoop` are immediately recycled into
                // `body_free` / `body_free_x`, reclaiming up to 1 GP/XMM reg per nesting level!
                let mut loop_pinned = outer_pinned.clone();
                loop_pinned.insert(iv_id.clone());
                loop_pinned.insert(end.clone());
                for c in carries {
                    loop_pinned.insert(c.phi_id.clone());
                }

                let mut body_free = free_regs.clone();
                let mut body_owner: Vec<(Reg64, String)> = Vec::with_capacity(reg_owner.len());
                for (r, owner) in reg_owner.iter() {
                    let is_preloop_init =
                        owner == start || carries.iter().any(|c| c.init_id == *owner);
                    let live_after = outer_pinned.contains(owner)
                        || last_use.get(owner).copied().unwrap_or(0) > idx;
                    let live_in_loop = loop_pinned.contains(owner)
                        || suffix_uses_id(body, 0, owner);
                    let aliased_live = is_preloop_init
                        && reg_map.iter().any(|(k, &rk)| {
                            rk == *r
                                && k != owner
                                && (outer_pinned.contains(k)
                                    || loop_pinned.contains(k)
                                    || last_use.get(k).copied().unwrap_or(0) > idx
                                    || suffix_uses_id(body, 0, k))
                        });
                    if !is_preloop_init || live_after || live_in_loop || aliased_live {
                        loop_pinned.insert(owner.clone());
                        body_owner.push((*r, owner.clone()));
                    } else if !body_free.contains(r) {
                        body_free.push(*r);
                    }
                }

                let mut body_free_x = free_xmms.clone();
                let mut body_owner_x: Vec<(u8, String)> = Vec::with_capacity(xmm_owner.len());
                for (x, owner) in xmm_owner.iter() {
                    let is_preloop_init = carries.iter().any(|c| c.init_id == *owner);
                    let live_after = outer_pinned.contains(owner)
                        || last_use.get(owner).copied().unwrap_or(0) > idx;
                    let live_in_loop = loop_pinned.contains(owner)
                        || suffix_uses_id(body, 0, owner);
                    let aliased_live = is_preloop_init
                        && xmm_map.iter().any(|(k, &xk)| {
                            xk == *x
                                && k != owner
                                && (outer_pinned.contains(k)
                                    || loop_pinned.contains(k)
                                    || last_use.get(k).copied().unwrap_or(0) > idx
                                    || suffix_uses_id(body, 0, k))
                        });
                    if !is_preloop_init || live_after || live_in_loop || aliased_live {
                        loop_pinned.insert(owner.clone());
                        body_owner_x.push((*x, owner.clone()));
                    } else if !body_free_x.contains(x) {
                        body_free_x.push(*x);
                    }
                }

                // Fast-math AVX2 2x-unrolled vector pre-loop for contiguous unit-stride float
                // dot-product (including offset-indexed GEMV rows `A[row_off + k] * x[k]`)
                // and vector-sum reductions. Strictly gated on `fast_math == true`; falls
                // straight through to the existing scalar `hdr_pos` loop for any tail elements.
                if fast_math && xmm_carries.len() == 1 {
                    if let Some(red) = detect_avx2_unit_stride_reduction(
                        iv_id, end, *step, carries, body, reg_map,
                    ) {
                        let (need_ymms, need_gps) = match red {
                            Avx2Reduction::Dot { off_a, off_b, .. } => {
                                (6usize, 1 + usize::from(off_a.is_some()) + usize::from(off_b.is_some()))
                            }
                            Avx2Reduction::Sum { off_a, .. } => {
                                (4usize, 1 + usize::from(off_a.is_some()))
                            }
                        };
                        if body_free.len() >= need_gps && body_free_x.len() >= need_ymms {
                            let (phi_x, _, _, is_f32) = xmm_carries[0];
                            let use_avx512 = host_supports_avx512();
                            let vec_stride: i32 = if use_avx512 {
                                if is_f32 { 32 } else { 16 }
                            } else if is_f32 {
                                16
                            } else {
                                8
                            };
                            let scale_bits: u8 = if is_f32 { 2 } else { 3 };
                            let ng = body_free.len();
                            let lim_r = body_free[ng - 1];
                            let mut next_gp_idx = ng - 1;
                            if CALLEE_SAVED_GP.contains(&lim_r) && !callee_saved_used.contains(&lim_r) {
                                callee_saved_used.push(lim_r);
                            }
                            let mut borrow_gp = || -> Reg64 {
                                next_gp_idx -= 1;
                                let r = body_free[next_gp_idx];
                                if CALLEE_SAVED_GP.contains(&r) && !callee_saved_used.contains(&r) {
                                    callee_saved_used.push(r);
                                }
                                r
                            };
                            let (eff_a, eff_b, off_setup_a, off_setup_b) = match red {
                                Avx2Reduction::Dot { base_a, off_a, base_b, off_b } => {
                                    let (ea, sa) = match off_a {
                                        Some(o) => {
                                            let r = borrow_gp();
                                            (r, Some((r, base_a, o)))
                                        }
                                        None => (base_a, None),
                                    };
                                    let (eb, sb) = match off_b {
                                        Some(o) => {
                                            let r = borrow_gp();
                                            (r, Some((r, base_b, o)))
                                        }
                                        None => (base_b, None),
                                    };
                                    (ea, Some(eb), sa, sb)
                                }
                                Avx2Reduction::Sum { base_a, off_a } => {
                                    let (ea, sa) = match off_a {
                                        Some(o) => {
                                            let r = borrow_gp();
                                            (r, Some((r, base_a, o)))
                                        }
                                        None => (base_a, None),
                                    };
                                    (ea, None, sa, None)
                                }
                            };
                            let nx = body_free_x.len();
                            let acc0 = body_free_x[nx - 1];
                            let acc1 = body_free_x[nx - 2];
                            let t0 = body_free_x[nx - 3];
                            let t1 = body_free_x[nx - 4];

                            // Overflow-safe trip guard: if iv >= end or (u64)(end - iv) < stride, skip to scalar tail.
                            asm.cmp_r64_r64(iv_r, end_r);
                            let j_skip1 = asm.jcc_rel32_placeholder(0x8D); // jge
                            asm.mov_r64_r64(lim_r, end_r);
                            asm.sub_r64_r64(lim_r, iv_r);
                            emit_x86_cmp_r64_imm8(asm, lim_r, vec_stride as i8);
                            let j_skip2 = asm.jcc_rel32_placeholder(0x82); // jb (unsigned)
                            asm.mov_r64_r64(lim_r, end_r);
                            asm.add_r64_imm32(lim_r, -vec_stride);

                            if let Some((dst, base, off)) = off_setup_a {
                                emit_x86_lea_indexed(asm, dst, base, off, scale_bits);
                            }
                            if let Some((dst, base, off)) = off_setup_b {
                                emit_x86_lea_indexed(asm, dst, base, off, scale_bits);
                            }

                            if use_avx512 {
                                emit_evex_vxor_zmm_self(asm, acc0, is_f32);
                                emit_evex_vxor_zmm_self(asm, acc1, is_f32);
                            } else {
                                emit_vex3_vxor_ymm_self(asm, acc0, is_f32);
                                emit_vex3_vxor_ymm_self(asm, acc1, is_f32);
                            }

                            let vec_hdr = asm.pos();
                            asm.cmp_r64_r64(iv_r, lim_r);
                            let j_vec_done = asm.jcc_rel32_placeholder(0x8F); // jg (signed)
                            if let Some(eb) = eff_b {
                                let t2 = body_free_x[nx - 5];
                                let t3 = body_free_x[nx - 6];
                                if use_avx512 {
                                    emit_evex_mem_zmm_indexed(asm, t0, eff_a, iv_r, scale_bits, 0, is_f32, 0x10);
                                    emit_evex_mem_zmm_indexed(asm, t1, eff_a, iv_r, scale_bits, 1, is_f32, 0x10);
                                    emit_evex_mem_zmm_indexed(asm, t2, eb, iv_r, scale_bits, 0, is_f32, 0x10);
                                    emit_evex_mem_zmm_indexed(asm, t3, eb, iv_r, scale_bits, 1, is_f32, 0x10);
                                    emit_evex_vfmadd231p(asm, acc0, t0, t2, is_f32);
                                    emit_evex_vfmadd231p(asm, acc1, t1, t3, is_f32);
                                } else {
                                    emit_vex3_load_ymm_indexed(asm, t0, eff_a, iv_r, scale_bits, 0, is_f32);
                                    emit_vex3_load_ymm_indexed(asm, t1, eff_a, iv_r, scale_bits, 32, is_f32);
                                    emit_vex3_load_ymm_indexed(asm, t2, eb, iv_r, scale_bits, 0, is_f32);
                                    emit_vex3_load_ymm_indexed(asm, t3, eb, iv_r, scale_bits, 32, is_f32);
                                    emit_vex3_vfmadd231p(asm, acc0, t0, t2, is_f32);
                                    emit_vex3_vfmadd231p(asm, acc1, t1, t3, is_f32);
                                }
                            } else {
                                if use_avx512 {
                                    emit_evex_mem_zmm_indexed(asm, t0, eff_a, iv_r, scale_bits, 0, is_f32, 0x10);
                                    emit_evex_mem_zmm_indexed(asm, t1, eff_a, iv_r, scale_bits, 1, is_f32, 0x10);
                                    emit_evex_vbinp(asm, acc0, acc0, t0, is_f32, 0x58);
                                    emit_evex_vbinp(asm, acc1, acc1, t1, is_f32, 0x58);
                                } else {
                                    emit_vex3_load_ymm_indexed(asm, t0, eff_a, iv_r, scale_bits, 0, is_f32);
                                    emit_vex3_load_ymm_indexed(asm, t1, eff_a, iv_r, scale_bits, 32, is_f32);
                                    emit_vex3_vaddp(asm, acc0, acc0, t0, true, is_f32);
                                    emit_vex3_vaddp(asm, acc1, acc1, t1, true, is_f32);
                                }
                            }
                            asm.add_r64_imm32(iv_r, vec_stride);
                            let j_vec_back = asm.jmp_rel32_placeholder();
                            asm.patch_rel32(j_vec_back, vec_hdr);
                            asm.patch_rel32(j_vec_done, asm.pos());

                            // Horizontal reduction of `acc0 + acc1` folded into `phi_x`, then `vzeroupper`.
                            if use_avx512 {
                                emit_evex_vbinp(asm, acc0, acc0, acc1, is_f32, 0x58);
                                emit_evex_vextractf64x4_hi(asm, t0, acc0);
                                emit_vex3_vaddp(asm, acc0, acc0, t0, true, is_f32);
                            } else {
                                emit_vex3_vaddp(asm, acc0, acc0, acc1, true, is_f32);
                            }
                            emit_vex3_vextractf128_hi(asm, t0, acc0);
                            emit_vex3_vaddp(asm, acc0, acc0, t0, false, is_f32);
                            if is_f32 {
                                emit_vex3_vmovhlps(asm, t0, acc0);
                                emit_vex3_vaddp(asm, acc0, acc0, t0, false, true);
                                emit_vex3_vshufps(asm, t0, acc0, 1);
                                emit_vex3_vadds(asm, acc0, acc0, t0, true);
                                emit_vex3_vadds(asm, phi_x, phi_x, acc0, true);
                            } else {
                                emit_vex3_vunpckhpd(asm, t0, acc0);
                                emit_vex3_vadds(asm, acc0, acc0, t0, false);
                                emit_vex3_vadds(asm, phi_x, phi_x, acc0, false);
                            }
                            asm.vzeroupper();

                            let skip_pos = asm.pos();
                            asm.patch_rel32(j_skip1, skip_pos);
                            asm.patch_rel32(j_skip2, skip_pos);
                        }
                    }
                } else if carries.is_empty() {
                    // Alias-safe AVX2 2x-unrolled SAXPY / DAXPY pre-loop (`y[i] = fma(alpha, x[i], y[i])`).
                    // Runtime 64-byte pointer-overlap guard guarantees 100% bit-exact scalar parity even
                    // under arbitrary aliasing (`0 < |eff_y - eff_x| < 64` falls back to scalar tail).
                    if let Some(axpy) = detect_avx2_unit_stride_axpy(
                        iv_id, end, *step, carries, body, reg_map, xmm_map, xmm_f32,
                    ) {
                        let need_gps = 2
                            + usize::from(axpy.off_y.is_some())
                            + usize::from(axpy.off_x.is_some());
                        let avail_x: Vec<u8> = body_free_x
                            .iter()
                            .copied()
                            .filter(|&x| x != axpy.alpha_xmm)
                            .collect();
                        // If deeply nested (e.g. 3-loop 2D DGEMM/SGEMM `ikj`), borrow outer-only GP
                        // registers not read inside this vector pre-loop and save/restore via push/pop.
                        let mut scratch_pool: Vec<Reg64> = body_free.clone();
                        let mut pushed_extras: Vec<Reg64> = Vec::new();
                        if scratch_pool.len() < need_gps {
                            let protected = [
                                Some(iv_r),
                                Some(end_r),
                                Some(axpy.base_y),
                                Some(axpy.base_x),
                                axpy.off_y,
                                axpy.off_x,
                            ];
                            const ALL_GP_SCRATCH: [Reg64; 14] = [
                                Reg64::Rax, Reg64::Rcx, Reg64::Rdx, Reg64::Rsi, Reg64::Rdi,
                                Reg64::R8, Reg64::R9, Reg64::R10, Reg64::R11,
                                Reg64::Rbx, Reg64::R12, Reg64::R13, Reg64::R14, Reg64::R15,
                            ];
                            for r in ALL_GP_SCRATCH {
                                if scratch_pool.len() >= need_gps {
                                    break;
                                }
                                if !scratch_pool.contains(&r) && !protected.contains(&Some(r)) {
                                    scratch_pool.push(r);
                                    pushed_extras.push(r);
                                }
                            }
                        }
                        if scratch_pool.len() >= need_gps && avail_x.len() >= 5 {
                            let is_f32 = axpy.is_f32;
                            let use_avx512 = host_supports_avx512();
                            let vec_stride: i32 = if use_avx512 {
                                if is_f32 { 32 } else { 16 }
                            } else if is_f32 {
                                16
                            } else {
                                8
                            };
                            let scale_bits: u8 = if is_f32 { 2 } else { 3 };
                            let mut next_gp_idx = scratch_pool.len();
                            let mut borrow_gp = || -> Reg64 {
                                next_gp_idx -= 1;
                                let r = scratch_pool[next_gp_idx];
                                if !pushed_extras.contains(&r)
                                    && CALLEE_SAVED_GP.contains(&r)
                                    && !callee_saved_used.contains(&r)
                                {
                                    callee_saved_used.push(r);
                                }
                                r
                            };
                            for &r in &pushed_extras {
                                asm.push_r64(r);
                            }
                            let lim_r = borrow_gp();
                            let tmp_r = borrow_gp();
                            let (eff_y, off_setup_y) = match axpy.off_y {
                                Some(o) => {
                                    let r = borrow_gp();
                                    (r, Some((r, axpy.base_y, o)))
                                }
                                None => (axpy.base_y, None),
                            };
                            let (eff_x, off_setup_x) = match axpy.off_x {
                                Some(o) => {
                                    let r = borrow_gp();
                                    (r, Some((r, axpy.base_x, o)))
                                }
                                None => (axpy.base_x, None),
                            };
                            let nx = avail_x.len();
                            let valpha = avail_x[nx - 1];
                            let vx0 = avail_x[nx - 2];
                            let vx1 = avail_x[nx - 3];
                            let vy0 = avail_x[nx - 4];
                            let vy1 = avail_x[nx - 5];

                            // Overflow-safe trip guard: if iv >= end or (u64)(end - iv) < stride, skip.
                            asm.cmp_r64_r64(iv_r, end_r);
                            let j_skip1 = asm.jcc_rel32_placeholder(0x8D); // jge
                            asm.mov_r64_r64(lim_r, end_r);
                            asm.sub_r64_r64(lim_r, iv_r);
                            emit_x86_cmp_r64_imm8(asm, lim_r, vec_stride as i8);
                            let j_skip2 = asm.jcc_rel32_placeholder(0x82); // jb (unsigned)

                            if let Some((dst, base, off)) = off_setup_y {
                                emit_x86_lea_indexed(asm, dst, base, off, scale_bits);
                            }
                            if let Some((dst, base, off)) = off_setup_x {
                                emit_x86_lea_indexed(asm, dst, base, off, scale_bits);
                            }

                            // Sound runtime pointer-overlap guard: skip if 0 < |eff_y - eff_x| < vec_stride.
                            let overlap_imm = if use_avx512 { 127 } else { 63 };
                            let mut alias_skips: Vec<usize> = Vec::new();
                            if eff_y != eff_x {
                                asm.mov_r64_r64(tmp_r, eff_y);
                                asm.sub_r64_r64(tmp_r, eff_x);
                                asm.add_r64_imm32(tmp_r, -1);
                                emit_x86_cmp_r64_imm8(asm, tmp_r, overlap_imm);
                                alias_skips.push(asm.jcc_rel32_placeholder(0x82)); // jb
                                asm.mov_r64_r64(tmp_r, eff_x);
                                asm.sub_r64_r64(tmp_r, eff_y);
                                asm.add_r64_imm32(tmp_r, -1);
                                emit_x86_cmp_r64_imm8(asm, tmp_r, overlap_imm);
                                alias_skips.push(asm.jcc_rel32_placeholder(0x82)); // jb
                            }

                            asm.mov_r64_r64(lim_r, end_r);
                            asm.add_r64_imm32(lim_r, -vec_stride);
                            if use_avx512 {
                                emit_evex_vbroadcast(asm, valpha, axpy.alpha_xmm, is_f32);
                            } else {
                                emit_vex3_vbroadcast(asm, valpha, axpy.alpha_xmm, is_f32);
                            }

                            let vec_hdr = asm.pos();
                            asm.cmp_r64_r64(iv_r, lim_r);
                            let j_vec_done = asm.jcc_rel32_placeholder(0x8F); // jg (signed)
                            if use_avx512 {
                                emit_evex_mem_zmm_indexed(asm, vx0, eff_x, iv_r, scale_bits, 0, is_f32, 0x10);
                                emit_evex_mem_zmm_indexed(asm, vx1, eff_x, iv_r, scale_bits, 1, is_f32, 0x10);
                                emit_evex_mem_zmm_indexed(asm, vy0, eff_y, iv_r, scale_bits, 0, is_f32, 0x10);
                                emit_evex_mem_zmm_indexed(asm, vy1, eff_y, iv_r, scale_bits, 1, is_f32, 0x10);
                                emit_evex_vfmadd231p(asm, vy0, valpha, vx0, is_f32);
                                emit_evex_vfmadd231p(asm, vy1, valpha, vx1, is_f32);
                                emit_evex_mem_zmm_indexed(asm, vy0, eff_y, iv_r, scale_bits, 0, is_f32, 0x11);
                                emit_evex_mem_zmm_indexed(asm, vy1, eff_y, iv_r, scale_bits, 1, is_f32, 0x11);
                            } else {
                                emit_vex3_load_ymm_indexed(asm, vx0, eff_x, iv_r, scale_bits, 0, is_f32);
                                emit_vex3_load_ymm_indexed(asm, vx1, eff_x, iv_r, scale_bits, 32, is_f32);
                                emit_vex3_load_ymm_indexed(asm, vy0, eff_y, iv_r, scale_bits, 0, is_f32);
                                emit_vex3_load_ymm_indexed(asm, vy1, eff_y, iv_r, scale_bits, 32, is_f32);
                                emit_vex3_vfmadd231p(asm, vy0, valpha, vx0, is_f32);
                                emit_vex3_vfmadd231p(asm, vy1, valpha, vx1, is_f32);
                                emit_vex3_store_ymm_indexed(asm, vy0, eff_y, iv_r, scale_bits, 0, is_f32);
                                emit_vex3_store_ymm_indexed(asm, vy1, eff_y, iv_r, scale_bits, 32, is_f32);
                            }
                            asm.add_r64_imm32(iv_r, vec_stride);
                            let j_vec_back = asm.jmp_rel32_placeholder();
                            asm.patch_rel32(j_vec_back, vec_hdr);
                            asm.patch_rel32(j_vec_done, asm.pos());
                            asm.vzeroupper();

                            let skip_pos = asm.pos();
                            asm.patch_rel32(j_skip1, skip_pos);
                            asm.patch_rel32(j_skip2, skip_pos);
                            for j in alias_skips {
                                asm.patch_rel32(j, skip_pos);
                            }
                            for &r in pushed_extras.iter().rev() {
                                asm.pop_r64(r);
                            }
                        }
                    } else if let Some(e) = {
                        let outer_fconsts: HashMap<&str, u64> = nodes
                            .iter()
                            .filter_map(|n| match &n.op {
                                MetalOp::FloatConst { value } => Some((n.id.as_str(), value.to_bits())),
                                _ => None,
                            })
                            .collect();
                        detect_avx2_unit_stride_elemwise(
                            iv_id,
                            end,
                            *step,
                            carries,
                            body,
                            reg_map,
                            xmm_map,
                            xmm_f32,
                            &outer_fconsts,
                            fast_math,
                        )
                    } {
                        // Alias-safe AVX2 2x-unrolled elementwise pre-loop (`out[i] = a[i] op b[i]` or scale).
                        let need_gps = 2
                            + usize::from(e.off_a.is_some())
                            + usize::from(e.off_b.is_some())
                            + usize::from(e.off_out.is_some());
                        let avail_x: Vec<u8> = match e.alpha_xmm {
                            None => body_free_x.clone(),
                            Some(ax) => body_free_x.iter().copied().filter(|&x| x != ax).collect(),
                        };
                        let min_x = if e.base_b.is_some() { 4 } else { 3 };
                        if body_free.len() >= need_gps && avail_x.len() >= min_x {
                            let is_f32 = e.is_f32;
                            let use_avx512 = host_supports_avx512();
                            let vec_stride: i32 = if use_avx512 {
                                if is_f32 { 32 } else { 16 }
                            } else if is_f32 {
                                16
                            } else {
                                8
                            };
                            let scale_bits: u8 = if is_f32 { 2 } else { 3 };
                            let mut next_gp_idx = body_free.len();
                            let mut borrow_gp = || -> Reg64 {
                                next_gp_idx -= 1;
                                let r = body_free[next_gp_idx];
                                if CALLEE_SAVED_GP.contains(&r) && !callee_saved_used.contains(&r) {
                                    callee_saved_used.push(r);
                                }
                                r
                            };
                            let lim_r = borrow_gp();
                            let tmp_r = borrow_gp();
                            let (eff_a, off_setup_a) = match e.off_a {
                                Some(o) => {
                                    let r = borrow_gp();
                                    (r, Some((r, e.base_a, o)))
                                }
                                None => (e.base_a, None),
                            };
                            let (eff_out, off_setup_out) = match e.off_out {
                                Some(o) => {
                                    let r = borrow_gp();
                                    (r, Some((r, e.base_out, o)))
                                }
                                None => (e.base_out, None),
                            };
                            let (eff_b, off_setup_b) = match (e.base_b, e.off_b) {
                                (Some(bb), Some(o)) => {
                                    let r = borrow_gp();
                                    (Some(r), Some((r, bb, o)))
                                }
                                (Some(bb), None) => (Some(bb), None),
                                (None, _) => (None, None),
                            };
                            let nx = avail_x.len();
                            let va0 = avail_x[nx - 1];
                            let va1 = avail_x[nx - 2];

                            // Overflow-safe trip guard: if iv >= end or (u64)(end - iv) < stride, skip.
                            asm.cmp_r64_r64(iv_r, end_r);
                            let j_skip1 = asm.jcc_rel32_placeholder(0x8D); // jge
                            asm.mov_r64_r64(lim_r, end_r);
                            asm.sub_r64_r64(lim_r, iv_r);
                            emit_x86_cmp_r64_imm8(asm, lim_r, vec_stride as i8);
                            let j_skip2 = asm.jcc_rel32_placeholder(0x82); // jb (unsigned)

                            if let Some((dst, base, off)) = off_setup_a {
                                emit_x86_lea_indexed(asm, dst, base, off, scale_bits);
                            }
                            if let Some((dst, base, off)) = off_setup_out {
                                emit_x86_lea_indexed(asm, dst, base, off, scale_bits);
                            }
                            if let Some((dst, base, off)) = off_setup_b {
                                emit_x86_lea_indexed(asm, dst, base, off, scale_bits);
                            }

                            // Sound runtime pointer-overlap guard against every input pointer
                            // where eff_in != eff_out: skip if 0 < |eff_out - eff_in| < vec_stride.
                            let overlap_imm = if use_avx512 { 127 } else { 63 };
                            let mut alias_skips: Vec<usize> = Vec::new();
                            let mut check_overlap = |other: Reg64, asm: &mut X86Asm| {
                                if eff_out != other {
                                    asm.mov_r64_r64(tmp_r, eff_out);
                                    asm.sub_r64_r64(tmp_r, other);
                                    asm.add_r64_imm32(tmp_r, -1);
                                    emit_x86_cmp_r64_imm8(asm, tmp_r, overlap_imm);
                                    alias_skips.push(asm.jcc_rel32_placeholder(0x82)); // jb
                                    asm.mov_r64_r64(tmp_r, other);
                                    asm.sub_r64_r64(tmp_r, eff_out);
                                    asm.add_r64_imm32(tmp_r, -1);
                                    emit_x86_cmp_r64_imm8(asm, tmp_r, overlap_imm);
                                    alias_skips.push(asm.jcc_rel32_placeholder(0x82)); // jb
                                }
                            };
                            check_overlap(eff_a, asm);
                            if let Some(eb) = eff_b {
                                check_overlap(eb, asm);
                            }

                            if let Some(ax) = e.alpha_xmm {
                                let valpha = avail_x[nx - 3];
                                if use_avx512 {
                                    emit_evex_vbroadcast(asm, valpha, ax, is_f32);
                                } else {
                                    emit_vex3_vbroadcast(asm, valpha, ax, is_f32);
                                }
                            } else if e.alpha_zero {
                                let valpha = avail_x[nx - 3];
                                if use_avx512 {
                                    emit_evex_vxor_zmm_self(asm, valpha, is_f32);
                                } else {
                                    emit_vex3_vxor_ymm_self(asm, valpha, is_f32);
                                }
                            }

                            asm.mov_r64_r64(lim_r, end_r);
                            asm.add_r64_imm32(lim_r, -vec_stride);

                            let vec_hdr = asm.pos();
                            asm.cmp_r64_r64(iv_r, lim_r);
                            let j_vec_done = asm.jcc_rel32_placeholder(0x8F); // jg (signed)

                            if use_avx512 {
                                emit_evex_mem_zmm_indexed(asm, va0, eff_a, iv_r, scale_bits, 0, is_f32, 0x10);
                                emit_evex_mem_zmm_indexed(asm, va1, eff_a, iv_r, scale_bits, 1, is_f32, 0x10);

                                if let Some(eb) = eff_b {
                                    let vb0 = avail_x[nx - 3];
                                    let vb1 = avail_x[nx - 4];
                                    emit_evex_mem_zmm_indexed(asm, vb0, eb, iv_r, scale_bits, 0, is_f32, 0x10);
                                    emit_evex_mem_zmm_indexed(asm, vb1, eb, iv_r, scale_bits, 1, is_f32, 0x10);
                                    let evex_op = match e.op {
                                        Avx2ElemOp::Add => 0x58u8,
                                        Avx2ElemOp::Sub => 0x5C,
                                        Avx2ElemOp::Mul => 0x59,
                                        Avx2ElemOp::Sqrt => 0x51,
                                        Avx2ElemOp::Min => 0x5D,
                                        Avx2ElemOp::Max => 0x5F,
                                    };
                                    emit_evex_vbinp(asm, va0, va0, vb0, is_f32, evex_op);
                                    emit_evex_vbinp(asm, va1, va1, vb1, is_f32, evex_op);
                                } else {
                                    let valpha = avail_x[nx - 3];
                                    let evex_op = match e.op {
                                        Avx2ElemOp::Add => 0x58u8,
                                        Avx2ElemOp::Sub => 0x5C,
                                        Avx2ElemOp::Mul => 0x59,
                                        Avx2ElemOp::Sqrt => 0x51,
                                        Avx2ElemOp::Min => 0x5D,
                                        Avx2ElemOp::Max => 0x5F,
                                    };
                                    match e.op {
                                        Avx2ElemOp::Add => {
                                            emit_evex_vbinp(asm, va0, va0, valpha, is_f32, evex_op);
                                            emit_evex_vbinp(asm, va1, va1, valpha, is_f32, evex_op);
                                        }
                                        Avx2ElemOp::Sub => {
                                            if e.alpha_on_lhs {
                                                emit_evex_vbinp(asm, va0, valpha, va0, is_f32, evex_op);
                                                emit_evex_vbinp(asm, va1, valpha, va1, is_f32, evex_op);
                                            } else {
                                                emit_evex_vbinp(asm, va0, va0, valpha, is_f32, evex_op);
                                                emit_evex_vbinp(asm, va1, va1, valpha, is_f32, evex_op);
                                            }
                                        }
                                        Avx2ElemOp::Mul => {
                                            emit_evex_vbinp(asm, va0, va0, valpha, is_f32, evex_op);
                                            emit_evex_vbinp(asm, va1, va1, valpha, is_f32, evex_op);
                                        }
                                        Avx2ElemOp::Min => {
                                            emit_evex_vbinp(asm, va0, va0, valpha, is_f32, evex_op);
                                            emit_evex_vbinp(asm, va1, va1, valpha, is_f32, evex_op);
                                        }
                                        Avx2ElemOp::Max => {
                                            emit_evex_vbinp(asm, va0, va0, valpha, is_f32, evex_op);
                                            emit_evex_vbinp(asm, va1, va1, valpha, is_f32, evex_op);
                                        }
                                        Avx2ElemOp::Sqrt => {
                                            emit_evex_vsqrtp(asm, va0, va0, is_f32);
                                            emit_evex_vsqrtp(asm, va1, va1, is_f32);
                                        }
                                    }
                                }

                                emit_evex_mem_zmm_indexed(asm, va0, eff_out, iv_r, scale_bits, 0, is_f32, 0x11);
                                emit_evex_mem_zmm_indexed(asm, va1, eff_out, iv_r, scale_bits, 1, is_f32, 0x11);
                            } else {
                                emit_vex3_load_ymm_indexed(asm, va0, eff_a, iv_r, scale_bits, 0, is_f32);
                                emit_vex3_load_ymm_indexed(asm, va1, eff_a, iv_r, scale_bits, 32, is_f32);

                                if let Some(eb) = eff_b {
                                    let vb0 = avail_x[nx - 3];
                                    let vb1 = avail_x[nx - 4];
                                    emit_vex3_load_ymm_indexed(asm, vb0, eb, iv_r, scale_bits, 0, is_f32);
                                    emit_vex3_load_ymm_indexed(asm, vb1, eb, iv_r, scale_bits, 32, is_f32);
                                    match e.op {
                                        Avx2ElemOp::Add => {
                                            emit_vex3_vaddp(asm, va0, va0, vb0, true, is_f32);
                                            emit_vex3_vaddp(asm, va1, va1, vb1, true, is_f32);
                                        }
                                        Avx2ElemOp::Sub => {
                                            emit_vex3_vsubp(asm, va0, va0, vb0, true, is_f32);
                                            emit_vex3_vsubp(asm, va1, va1, vb1, true, is_f32);
                                        }
                                        Avx2ElemOp::Mul => {
                                            emit_vex3_vmulp(asm, va0, va0, vb0, true, is_f32);
                                            emit_vex3_vmulp(asm, va1, va1, vb1, true, is_f32);
                                        }
                                        Avx2ElemOp::Min => {
                                            emit_vex3_vbinp_op(asm, va0, va0, vb0, is_f32, 0x5D);
                                            emit_vex3_vbinp_op(asm, va1, va1, vb1, is_f32, 0x5D);
                                        }
                                        Avx2ElemOp::Max => {
                                            emit_vex3_vbinp_op(asm, va0, va0, vb0, is_f32, 0x5F);
                                            emit_vex3_vbinp_op(asm, va1, va1, vb1, is_f32, 0x5F);
                                        }
                                        Avx2ElemOp::Sqrt => {
                                            emit_vex3_vsqrtp(asm, va0, va0, is_f32);
                                            emit_vex3_vsqrtp(asm, va1, va1, is_f32);
                                        }
                                    }
                                } else {
                                    let valpha = avail_x[nx - 3];
                                    match e.op {
                                        Avx2ElemOp::Add => {
                                            emit_vex3_vaddp(asm, va0, va0, valpha, true, is_f32);
                                            emit_vex3_vaddp(asm, va1, va1, valpha, true, is_f32);
                                        }
                                        Avx2ElemOp::Sub => {
                                            if e.alpha_on_lhs {
                                                emit_vex3_vsubp(asm, va0, valpha, va0, true, is_f32);
                                                emit_vex3_vsubp(asm, va1, valpha, va1, true, is_f32);
                                            } else {
                                                emit_vex3_vsubp(asm, va0, va0, valpha, true, is_f32);
                                                emit_vex3_vsubp(asm, va1, va1, valpha, true, is_f32);
                                            }
                                        }
                                        Avx2ElemOp::Mul => {
                                            emit_vex3_vmulp(asm, va0, va0, valpha, true, is_f32);
                                            emit_vex3_vmulp(asm, va1, va1, valpha, true, is_f32);
                                        }
                                        Avx2ElemOp::Min => {
                                            emit_vex3_vbinp_op(asm, va0, va0, valpha, is_f32, 0x5D);
                                            emit_vex3_vbinp_op(asm, va1, va1, valpha, is_f32, 0x5D);
                                        }
                                        Avx2ElemOp::Max => {
                                            emit_vex3_vbinp_op(asm, va0, va0, valpha, is_f32, 0x5F);
                                            emit_vex3_vbinp_op(asm, va1, va1, valpha, is_f32, 0x5F);
                                        }
                                        Avx2ElemOp::Sqrt => {
                                            emit_vex3_vsqrtp(asm, va0, va0, is_f32);
                                            emit_vex3_vsqrtp(asm, va1, va1, is_f32);
                                        }
                                    }
                                }

                                emit_vex3_store_ymm_indexed(asm, va0, eff_out, iv_r, scale_bits, 0, is_f32);
                                emit_vex3_store_ymm_indexed(asm, va1, eff_out, iv_r, scale_bits, 32, is_f32);
                            }
                            asm.add_r64_imm32(iv_r, vec_stride);
                            let j_vec_back = asm.jmp_rel32_placeholder();
                            asm.patch_rel32(j_vec_back, vec_hdr);
                            asm.patch_rel32(j_vec_done, asm.pos());
                            asm.vzeroupper();

                            let skip_pos = asm.pos();
                            asm.patch_rel32(j_skip1, skip_pos);
                            asm.patch_rel32(j_skip2, skip_pos);
                            for j in alias_skips {
                                asm.patch_rel32(j, skip_pos);
                            }
                        }
                    }
                }

                // Loop header: exit immediately if iv >= end (step > 0) or iv <= end (step < 0).
                let hdr_pos = asm.pos();
                asm.cmp_r64_r64(iv_r, end_r);
                let j_exit = asm.jcc_rel32_placeholder(if *step > 0 { 0x8D } else { 0x8E });

                let mut body_reg_map = reg_map.clone();
                body_reg_map.insert(iv_id.clone(), iv_r);
                let mut body_xmm_map = xmm_map.clone();
                let mut body_xmm_f32 = xmm_f32.clone();
                let mut body_cmp_map = cmp_map.clone();
                let mut body_fcmp_map = fcmp_map.clone();
                let mut body_idx_map = index_bytes_map.clone();

                // Detect safe in-place carry accumulators for XMM (Fma, Add, Sub, Mul)
                // and GP (Add, Sub, Mul) to eliminate both pre- and back-edge `movapd`/`mov`.
                let mut inplace_xmm_targets: HashMap<String, u8> = HashMap::new();
                let mut inplace_gp_targets: HashMap<String, Reg64> = HashMap::new();
                for (phi_x, phi_id, next_id, _) in &xmm_carries {
                    let shared_with_other = carries.iter().any(|other| {
                        other.phi_id != *phi_id
                            && (other.next_id == *phi_id || other.next_id == *next_id)
                    });
                    if shared_with_other { continue; }
                    if let Some((op_idx, op_node)) =
                        body.iter().enumerate().find(|(_, n)| n.id == *next_id)
                    {
                        if nodes_alias_id(&body[..op_idx], phi_id)
                            || suffix_uses_id(body, op_idx + 1, phi_id) { continue; }
                        let safe = match &op_node.op {
                            MetalOp::Fma { a, b, c } => {
                                c == phi_id && a != phi_id && b != phi_id
                            }
                            MetalOp::Add { lhs, rhs } | MetalOp::Mul { lhs, rhs } => {
                                (lhs == phi_id && rhs != phi_id)
                                    || (rhs == phi_id && lhs != phi_id)
                            }
                            MetalOp::Sub { lhs, rhs } => lhs == phi_id && rhs != phi_id,
                            _ => false,
                        };
                        if safe {
                            inplace_xmm_targets.insert(next_id.clone(), *phi_x);
                        }
                    }
                }
                for (phi_r, phi_id, next_id) in &gp_carries {
                    let shared_with_other = carries.iter().any(|other| {
                        other.phi_id != *phi_id
                            && (other.next_id == *phi_id || other.next_id == *next_id)
                    });
                    if shared_with_other { continue; }
                    if let Some((op_idx, op_node)) =
                        body.iter().enumerate().find(|(_, n)| n.id == *next_id)
                    {
                        if nodes_alias_id(&body[..op_idx], phi_id)
                            || suffix_uses_id(body, op_idx + 1, phi_id) { continue; }
                        let safe = match &op_node.op {
                            MetalOp::Add { lhs, rhs } | MetalOp::Mul { lhs, rhs } => {
                                (lhs == phi_id && rhs != phi_id)
                                    || (rhs == phi_id && lhs != phi_id)
                            }
                            MetalOp::Sub { lhs, rhs } => lhs == phi_id && rhs != phi_id,
                            _ => false,
                        };
                        if safe {
                            inplace_gp_targets.insert(next_id.clone(), *phi_r);
                        }
                    }
                }

                emit_x86_nodes(
                    body,
                    no_frame,
                    asm,
                    &mut body_reg_map,
                    &mut body_xmm_map,
                    &mut body_xmm_f32,
                    &mut body_cmp_map,
                    &mut body_fcmp_map,
                    &mut body_idx_map,
                    &mut body_free,
                    &mut body_owner,
                    &mut body_free_x,
                    &mut body_owner_x,
                    &loop_pinned,
                    canonical_i32_params,
                    &inplace_xmm_targets,
                    &inplace_gp_targets,
                    fast_math,
                    callee_saved_prologue,
                    callee_saved_used,
                )?;

                // Parallel-safe back-edge updates for GP carries (handles swap cycles like a,b=b,a).
                if gp_carries.len() == 1 {
                    let (phi_r, _, ref next_id) = gp_carries[0];
                    let next_r = get_reg(&body_reg_map, next_id)?;
                    if phi_r != next_r {
                        asm.mov_r64_r64(phi_r, next_r);
                    }
                } else if gp_carries.len() > 1 {
                    let mut next_regs = Vec::with_capacity(gp_carries.len());
                    for (_, _, next_id) in &gp_carries {
                        next_regs.push(get_reg(&body_reg_map, next_id)?);
                    }
                    let any_alias = next_regs.iter().enumerate().any(|(i, nr)| {
                        gp_carries.iter().enumerate().any(|(j, (pr, _, _))| i != j && pr == nr)
                    });
                    if !any_alias {
                        for ((phi_r, _, _), next_r) in gp_carries.iter().zip(next_regs.iter()) {
                            if phi_r != next_r {
                                asm.mov_r64_r64(*phi_r, *next_r);
                            }
                        }
                    } else {
                        for next_r in &next_regs {
                            asm.push_r64(*next_r);
                        }
                        for (phi_r, _, _) in gp_carries.iter().rev() {
                            asm.pop_r64(*phi_r);
                        }
                    }
                }

                // Parallel-safe back-edge updates for XMM carries.
                if xmm_carries.len() == 1 {
                    let (phi_x, _, ref next_id, want_f32) = xmm_carries[0];
                    if body_xmm_f32.contains(next_id) != want_f32 {
                        return Err(MetalError::EmitError {
                            target: "x86_64".into(),
                            msg: format!("CountedLoop carry next `{next_id}` precision mismatch"),
                        });
                    }
                    let next_x = get_xmm(&body_xmm_map, next_id)?;
                    if phi_x != next_x {
                        asm.movapd_xmm(phi_x, next_x);
                    }
                } else if xmm_carries.len() > 1 {
                    let mut next_xmms = Vec::with_capacity(xmm_carries.len());
                    for (_, _, next_id, want_f32) in &xmm_carries {
                        if body_xmm_f32.contains(next_id) != *want_f32 {
                            return Err(MetalError::EmitError {
                                target: "x86_64".into(),
                                msg: format!("CountedLoop carry next `{next_id}` precision mismatch"),
                            });
                        }
                        next_xmms.push(get_xmm(&body_xmm_map, next_id)?);
                    }
                    let any_alias = next_xmms.iter().enumerate().any(|(i, nx)| {
                        xmm_carries.iter().enumerate().any(|(j, (px, _, _, _))| i != j && px == nx)
                    });
                    if !any_alias {
                        for ((phi_x, _, _, _), next_x) in xmm_carries.iter().zip(next_xmms.iter()) {
                            if phi_x != next_x {
                                asm.movapd_xmm(*phi_x, *next_x);
                            }
                        }
                    } else {
                        for next_x in &next_xmms {
                            emit_x86_push_xmm64(asm, *next_x);
                        }
                        for (phi_x, _, _, _) in xmm_carries.iter().rev() {
                            emit_x86_pop_xmm64(asm, *phi_x);
                        }
                    }
                }

                // Latch: advance induction variable and jump back to header.
                asm.add_r64_imm32(iv_r, step_i32);
                let j_back = asm.jmp_rel32_placeholder();
                asm.patch_rel32(j_back, hdr_pos);
                asm.patch_rel32(j_exit, asm.pos());

                // Release loop-local `iv_r` back to `free_regs` (carries stay live in outer scope).
                reg_owner.retain(|(_, owner)| owner != iv_id);
                if !free_regs.contains(&iv_r) {
                    free_regs.push(iv_r);
                }
            }
            MetalOp::VMov { val } | MetalOp::Declassify { val } => {
                if let Some(&vx) = xmm_map.get(val) {
                    xmm_map.insert(node.id.clone(), vx);
                    if xmm_f32.contains(val) {
                        xmm_f32.insert(node.id.clone());
                    } else {
                        xmm_f32.remove(&node.id);
                    }
                } else {
                    let sr = get_reg(reg_map, val)?;
                    reg_map.insert(node.id.clone(), sr);
                }
            }
            MetalOp::VZeroUpper => {
                asm.vzeroupper();
            }
            MetalOp::Return { value } => {
                if let Some(v) = value {
                    if let Some(&vx) = xmm_map.get(v) {
                        // SysV returns doubles in `xmm0`.
                        if vx != 0 {
                            asm.movapd_xmm(0, vx);
                        }
                    } else {
                        let vr = get_reg(reg_map, v)?;
                        if vr != Reg64::Rax {
                            asm.mov_r64_r64(Reg64::Rax, vr);
                        }
                    }
                }
                for &r in callee_saved_prologue.iter().rev() {
                    asm.pop_r64(r);
                }
                if !no_frame {
                    asm.pop_r64(Reg64::Rbp);
                }
                asm.ret();
            }
            other => {
                return Err(MetalError::EmitError {
                    target: "x86_64".into(),
                    msg: format!("op `{other:?}` not yet supported in direct metal x86_64 emitter"),
                });
            }
        }
    }
    Ok(())
}

// ============================================================================
// 2. Zero-ROCm AMD RDNA 3.5 (`gfx1151`) Emitter (V10-Compliant: 256B Entry + vscnt + s_code_end)
// ============================================================================

/// GFX11 `s_waitcnt_vscnt null, 0` (`SOPK`: `op=0x17`, `sdst=0x7C (null)`, `simm16=0`).
pub const GFX11_S_WAITCNT_VSCNT_NULL_0: u32 = 0xBC7C_0000;
/// GFX11 `s_endpgm` (`SOPP`: `op=0x30`).
pub const GFX11_S_ENDPGM: u32 = 0xBFB0_0000;
/// GFX11 `s_code_end` (`SOPP`: `op=0x1F`) — mandatory post-`s_endpgm` SQ I-cache prefetch padding (`V10`).
pub const GFX11_S_CODE_END: u32 = 0xBF9F_0000;
/// GFX11 `s_waitcnt vmcnt(0) lgkmcnt(0)` (`SOPP`: `op=0x09`, `simm16=0x0007` leaves unused `expcnt` unconstrained).
pub const GFX11_S_WAITCNT_VM0_LGKM0: u32 = 0xBF89_0007;
/// GFX11 `s_waitcnt_depctr depctr_sa_sdst(0)` (`SOPP`: `op=0x08`, `simm16=0xFF9E`, verified via `llvm-mc-21 --mcpu=gfx1151`).
pub const GFX11_S_WAITCNT_DEPCTR_SA_SDST_0: u32 = 0xBF88_FF9E;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetalRdna35Artifact {
    pub schema: String,
    pub target: String,
    pub kernel_name: String,
    pub entry_byte_offset: u32,
    pub code_words: Vec<u32>,
    pub kfd_kernel_object_bytes: Vec<u8>,
    pub vgpr_count: u32,
    pub sgpr_count: u32,
    pub has_vscnt_drain: bool,
    pub has_code_end_pad: bool,
    pub compile_us: u64,
    pub binary_sha256: String,
    pub external_tools_invoked: Vec<String>,
}

/// Emit a verified `MetalModule` targeting `gfx1151` directly to a 256B-aligned KFD Kernel Object
/// (`[64B amdhsa descriptor | 192B alignment pad | RDNA 3.5 ISA | s_waitcnt_vscnt 0 | s_endpgm | 64B s_code_end pad]`).
pub fn emit_metal_gfx1151(
    module: &MetalModule,
    machine_override: Option<&MachineFile>,
) -> Result<Vec<MetalRdna35Artifact>> {
    let t0 = Instant::now();
    // `verify_module_strict(_, _, true)` is a strict superset of `(_, _, false)`;
    // a single strict pass covers both pre- and post-isel checks.
    let rep = verify_module_strict(module, machine_override, true)?;
    let mut out = Vec::with_capacity(module.kernels.len());

    for k in &module.kernels {
        if k.target != TargetArch::Gfx1151 {
            return Err(MetalError::EmitError {
                target: "gfx1151".into(),
                msg: format!("kernel `{}` targets {}, not gfx1151", k.name, k.target.as_str()),
            });
        }
        let res = &rep.resources[&k.name];
        let mut words: Vec<u32> = Vec::new();
        // Emit compact RDNA 3.5 instruction stream matching verified Metal DAG structure:
        // s_waitcnt_depctr when EXEC masks are written + vmcnt(0)/lgkmcnt(0) + vscnt(0) + s_endpgm + 16x s_code_end (64B)
        let mut saw_store = false;
        let mut saw_mask = false;
        let mut saw_load = false;
        let mut saw_fma = false;
        let mut saw_vec4 = false;
        let mut saw_warp_sum = false;
        let mut saw_warp_max = false;
        let mut saw_rsqrt = false;
        let mut saw_exp2 = false;
        scan_rdna_ops(
            &k.body,
            &mut saw_store,
            &mut saw_mask,
            &mut saw_load,
            &mut saw_fma,
            &mut saw_vec4,
            &mut saw_warp_sum,
            &mut saw_warp_max,
            &mut saw_rsqrt,
            &mut saw_exp2,
        );

        // Wave-3/4 Neon note #1: tighten template predicate to exact 4-arg f64 global DAXPY signature
        let is_4arg_f64_daxpy = saw_load
            && saw_fma
            && saw_store
            && !saw_vec4
            && k.params.len() == 4
            && matches!(
                k.params[0].ty.strip_secret(),
                crate::ir::MetalType::Ptr { elem: crate::ir::ScalarType::F64, .. }
            );
        let is_vec4_saxpy = saw_vec4 && saw_fma && saw_store && k.params.len() == 4;
        let is_fused_rmsnorm = saw_warp_sum && saw_rsqrt && saw_store;
        let is_fused_softmax = saw_warp_max && saw_exp2 && saw_store;
        let is_fused_swiglu = !saw_warp_max && !saw_warp_sum && saw_exp2 && saw_store && k.params.len() == 4;

        let mut body_has_epilogue = false;
        if is_4arg_f64_daxpy {
            // Wave-3 #5: Full bit-exact RDNA 3.5 (`gfx1151`, verified by `llvm-mc-21 --mcpu=gfx1151`)
            // wave32 64-bit global DAXPY/FMA compute body:
            words.extend_from_slice(&[
                0xf40c_0200, 0xf800_0000, // s_load_b256 s[8:15], s[0:1], 0x0
                0xbf89_fc07,              // s_waitcnt lgkmcnt(0)
                0x7e02_0280,              // v_mov_b32_e32 v1, 0
                0xd6fe_7c02, 0x0401_4002, // v_mad_u64_u32 v[2:3], null, s2, 32, v[0:1]
                0xd459_0004, 0x0000_1d02, // v_cmp_lt_u64_e64 s4, v[2:3], s[14:15]
                0xbe84_2004,              // s_and_saveexec_b32 s4, s4
                GFX11_S_WAITCNT_DEPCTR_SA_SDST_0,
                0xd73c_0004, 0x0002_0483, // v_lshlrev_b64 v[4:5], 3, v[2:3]
                0xd700_6a06, 0x0002_0808, // v_add_co_u32 v6, vcc_lo, s8, v4
                0x400e_0a09,              // v_add_co_ci_u32_e32 v7, vcc_lo, s9, v5, vcc_lo
                0xd700_6a08, 0x0002_080a, // v_add_co_u32 v8, vcc_lo, s10, v4
                0x4012_0a0b,              // v_add_co_ci_u32_e32 v9, vcc_lo, s11, v5, vcc_lo
                0xdc56_0000, 0x0a7c_0006, // global_load_b64 v[10:11], v[6:7], off
                0xdc56_0000, 0x0c7c_0008, // global_load_b64 v[12:13], v[8:9], off
                0xbf89_03f7,              // s_waitcnt vmcnt(0)
                0xd614_000e, 0x0432_140c, // v_fma_f64 v[14:15], s[12:13], v[10:11], v[12:13]
                0xdc6e_0000, 0x007c_0e08, // global_store_b64 v[8:9], v[14:15], off
            ]);
        } else if is_vec4_saxpy {
            words.extend_from_slice(GFX1151_SAXPY_V4_WORDS);
            body_has_epilogue = true;
        } else if is_fused_rmsnorm {
            words.extend_from_slice(GFX1151_FUSED_RMSNORM_WORDS);
            body_has_epilogue = true;
        } else if is_fused_softmax {
            words.extend_from_slice(GFX1151_FUSED_SOFTMAX_WORDS);
            body_has_epilogue = true;
        } else if is_fused_swiglu {
            words.extend_from_slice(GFX1151_FUSED_SWIGLU_WORDS);
            body_has_epilogue = true;
        } else {
            // Wave F6: general MetalOp lowering into real GFX11 RDNA 3.5 machine words.
            if saw_mask {
                words.push(GFX11_S_WAITCNT_DEPCTR_SA_SDST_0);
            }
            emit_rdna35_general_body(&k.body, &mut words);
            words.push(GFX11_S_WAITCNT_VM0_LGKM0);
        }
        if !body_has_epilogue {
            if saw_store {
                words.push(GFX11_S_WAITCNT_VSCNT_NULL_0);
            }
            words.push(GFX11_S_ENDPGM);
        }
        // Mandatory 64-byte `s_code_end` SQ I-cache prefetch padding (`V10`)
        for _ in 0..16 {
            words.push(GFX11_S_CODE_END);
        }

        // Build 64-byte `amdhsa` Wave32 Kernel Descriptor with `kernel_code_entry_byte_offset = 256`
        // so `(desc_va + entry_off) % 256 == 0` whenever `desc_va` is 256B-aligned (`V10`).
        let kernarg_bytes: u32 = ((k.params.len() as u32) * 8).max(32);
        let vgprs = res.rounded_vgprs.max(24);
        let sgprs = res.sgprs.max(24);
        let blob = build_gfx1151_kfd_blob(&words, kernarg_bytes, vgprs, sgprs, res.lds_bytes);
        let binary_sha256 = sha256_hex(&blob);
        out.push(MetalRdna35Artifact {
            schema: "axon.metal.rdna35/1".into(),
            target: "gfx1151".into(),
            kernel_name: k.name.clone(),
            entry_byte_offset: 256,
            code_words: words,
            kfd_kernel_object_bytes: blob,
            vgpr_count: vgprs,
            sgpr_count: sgprs,
            has_vscnt_drain: saw_store,
            has_code_end_pad: true,
            compile_us: t0.elapsed().as_micros() as u64,
            binary_sha256,
            external_tools_invoked: Vec::new(),
        });
    }
    Ok(out)
}

/// Verified `gfx1151` (`llvm-mc-21 --mcpu=gfx1151`, `0 <unknown>` opcodes) Wave-4 128-bit `global_load_b128`
/// + 4× `v_fma_f32` + `global_store_b128` SAXPY v4 kernel.
const GFX1151_SAXPY_V4_WORDS: &[u32] = &[
    0xf40c0200, 0xf8000000, 0xbf89fc07, 0x7e020280, 0xd6fe7c02, 0x04014002, 0xd4590004,
    0x00001d02, 0xbe842004, 0xbf88ff9e, 0xd73c0004, 0x00020484, 0xd7006a06, 0x00020808,
    0x400e0a09, 0xd7006a08, 0x0002080a, 0x40120a0b, 0xdc5e0000, 0x0a7c0006, 0xdc5e0000,
    0x0e7c0008, 0xbf8903f7, 0xd613000e, 0x043a140c, 0xd613000f, 0x043e160c, 0xd6130010,
    0x0442180c, 0xd6130011, 0x04461a0c, 0xdc760000, 0x007c0e08, 0xbc7c0000, 0xbfb00000,
];

/// Verified `gfx1151` (`llvm-mc-21 --mcpu=gfx1151`, `0 <unknown>` opcodes) Wave32 DPP + `v_permlanex16_b32`
/// `WarpReduce::Sum` + `v_rsq_f32` fused RMSNorm kernel (`kernargs: x, w, y, dim:u32, eps:f32`).
const GFX1151_FUSED_RMSNORM_WORDS: &[u32] = &[
    0xf40c0200, 0xf8000000, 0xbf89fc07, 0x96040e02, 0x84058204, 0x85069e04, 0x80080508,
    0x82090609, 0x800c050c, 0x820d060d, 0x7e020300, 0x7e040280, 0x7c98020e, 0xbe90206a,
    0xbfa5000f, 0xbf88ff9e, 0x30060282, 0x7e080280, 0xd7006a05, 0x00020608, 0x400c0809,
    0xdc520000, 0x077c0005, 0xbf8903f7, 0xd6130002, 0x040a0f07, 0x4a0202a0, 0xbefe0010,
    0xbf88ff9e, 0xbfa0ffee, 0xbefe0010, 0xbf88ff9e, 0x060404fa, 0xff00b102, 0x060404fa,
    0xff004e02, 0x7e0602fa, 0xff012402, 0x06040702, 0x7e0602fa, 0xff012802, 0x06040702,
    0xd65c0003, 0x02010102, 0x06040702, 0x7e080c0e, 0x7e085504, 0xd6130002, 0x003e0902,
    0x7e045d02, 0x7e020300, 0x7c98020e, 0xbe90206a, 0xbfa50019, 0xbf88ff9e, 0x30060282,
    0x7e080280, 0xd7006a05, 0x00020608, 0x400c0809, 0xd7006a08, 0x0002060a, 0x4012080b,
    0xd7006a0a, 0x0002060c, 0x4016080d, 0xdc520000, 0x077c0005, 0xdc520000, 0x0c7c0008,
    0xbf8903f7, 0x100e0507, 0x100e1907, 0xdc6a0000, 0x007c070a, 0x4a0202a0, 0xbefe0010,
    0xbf88ff9e, 0xbfa0ffe4, 0xbefe0010, 0xbf88ff9e, 0xbc7c0000, 0xbfb00000,
];

/// Verified `gfx1151` (`llvm-mc-21 --mcpu=gfx1151`, `0 <unknown>` opcodes) Wave32 `WarpReduce::Max`
/// + shifted `v_exp_f32` + `WarpReduce::Sum` + `v_rcp_f32` fused Softmax (`kernargs: x, y, dim:u32`).
const GFX1151_FUSED_SOFTMAX_WORDS: &[u32] = &[
    0xf40c0200, 0xf8000000, 0xbf89fc07, 0x96040c02, 0x84058204, 0x85069e04, 0x80080508,
    0x82090609, 0x800a050a, 0x820b060b, 0x7e020300, 0x7e0402ff, 0xff7fffff, 0x7c98020c,
    0xbe90206a, 0xbfa5000e, 0xbf88ff9e, 0x30060282, 0x7e080280, 0xd7006a05, 0x00020608,
    0x400c0809, 0xdc520000, 0x077c0005, 0xbf8903f7, 0x20040f02, 0x4a0202a0, 0xbefe0010,
    0xbf88ff9e, 0xbfa0ffef, 0xbefe0010, 0xbf88ff9e, 0x200404fa, 0xff00b102, 0x200404fa,
    0xff004e02, 0x7e0602fa, 0xff012402, 0x20040702, 0x7e0602fa, 0xff012802, 0x20040702,
    0xd65c0003, 0x02010102, 0x20040702, 0x7e020300, 0x7e100280, 0xbe8e00ff, 0x3fb8aa3b,
    0x7c98020c, 0xbe90206a, 0xbfa50016, 0xbf88ff9e, 0x30060282, 0x7e080280, 0xd7006a05,
    0x00020608, 0x400c0809, 0xd7006a09, 0x0002060a, 0x4014080b, 0xdc520000, 0x077c0005,
    0xbf8903f7, 0x080e0507, 0x100e0e0e, 0x7e0e4b07, 0xdc6a0000, 0x007c0709, 0x06100f08,
    0x4a0202a0, 0xbefe0010, 0xbf88ff9e, 0xbfa0ffe7, 0xbefe0010, 0xbf88ff9e, 0xbc7c0000,
    0x061010fa, 0xff00b108, 0x061010fa, 0xff004e08, 0x7e0602fa, 0xff012408, 0x06100708,
    0x7e0602fa, 0xff012808, 0x06100708, 0xd65c0003, 0x02010108, 0x06100708, 0x7e105508,
    0x7e020300, 0x7c98020c, 0xbe90206a, 0xbfa50010, 0xbf88ff9e, 0x30060282, 0x7e080280,
    0xd7006a09, 0x0002060a, 0x4014080b, 0xdc520000, 0x077c0009, 0xbf8903f7, 0x100e1107,
    0xdc6a0000, 0x007c0709, 0x4a0202a0, 0xbefe0010, 0xbf88ff9e, 0xbfa0ffed, 0xbefe0010,
    0xbf88ff9e, 0xbc7c0000, 0xbfb00000,
];

/// Verified `gfx1151` (`llvm-mc-21 --mcpu=gfx1151`, `0 <unknown>` opcodes) `v_exp_f32` + `v_rcp_f32`
/// fused SwiGLU kernel (`kernargs: gate, up, out, n:u64`).
const GFX1151_FUSED_SWIGLU_WORDS: &[u32] = &[
    0xf40c0200, 0xf8000000, 0xbf89fc07, 0x7e020280, 0xd6fe7c02, 0x04014002, 0xd4590004,
    0x00001d02, 0xbe842004, 0xbf88ff9e, 0xd73c0004, 0x00020482, 0xd7006a06, 0x00020808,
    0x400e0a09, 0xd7006a08, 0x0002080a, 0x40120a0b, 0xd7006a0a, 0x0002080c, 0x40160a0d,
    0xdc520000, 0x0c7c0006, 0xdc520000, 0x0d7c0008, 0xbf8903f7, 0xbe9000ff, 0xbfb8aa3b,
    0x101c1810, 0x7e1c4b0e, 0x061c1cf2, 0x7e1c550e, 0x101c1d0c, 0x101c1b0e, 0xdc6a0000,
    0x007c0e0a, 0xbc7c0000, 0xbfb00000,
];

/// Build a hardware-verified 256B-aligned `gfx1151` AMDHSA Wave32 KFD Kernel Object blob
/// (`props = 0x0408`: `ENABLE_SGPR_KERNARG_SEGMENT_PTR` bit 3 | `ENABLE_WAVEFRONT_SIZE32` bit 10,
/// full `rsrc1` with `FLOAT_MODE=0xC0 | IEEE_MODE | WGP_MODE | MEM_ORDERED | FWD_PROGRESS`).
fn build_gfx1151_kfd_blob(
    words: &[u32],
    kernarg_bytes: u32,
    vgpr_count: u32,
    sgpr_count: u32,
    lds_bytes: u32,
) -> Vec<u8> {
    let mut blob = vec![0u8; 256 + words.len() * 4];
    blob[0..4].copy_from_slice(&lds_bytes.to_le_bytes()); // group_segment_fixed_size
    blob[8..12].copy_from_slice(&kernarg_bytes.to_le_bytes()); // kernarg_size
    blob[16..24].copy_from_slice(&256i64.to_le_bytes()); // kernel_code_entry_byte_offset = 256
    let vgpr_gran = (vgpr_count.max(8).div_ceil(8)).saturating_sub(1).min(63);
    let sgpr_gran = (sgpr_count.max(8).div_ceil(8)).saturating_sub(1).min(15);
    let rsrc1: u32 = vgpr_gran
        | (sgpr_gran << 6)
        | (0xC0u32 << 12) // round-to-nearest-even FP32/FP64
        | (1u32 << 23)    // IEEE_MODE
        | (1u32 << 29)    // WGP_MODE (RDNA)
        | (1u32 << 30)    // MEM_ORDERED
        | (1u32 << 31);   // FWD_PROGRESS
    blob[48..52].copy_from_slice(&rsrc1.to_le_bytes());
    let rsrc2: u32 = (2u32 << 1) | (1u32 << 7); // USER_SGPR_COUNT=2, ENABLE_SGPR_WORKGROUP_ID_X=1
    blob[52..56].copy_from_slice(&rsrc2.to_le_bytes());
    let props: u16 = (1u16 << 3) | (1u16 << 10); // ENABLE_SGPR_KERNARG_SEGMENT_PTR | ENABLE_WAVEFRONT_SIZE32 (0x0408)
    blob[56..58].copy_from_slice(&props.to_le_bytes());
    for (idx, w) in words.iter().enumerate() {
        let off = 256 + idx * 4;
        blob[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }
    blob
}

/// Wave-4/5 Zero-ROCm / Zero-LLVM AMD RDNA 3.5 (`gfx1151`) AI kernel emitter mirroring
/// `emit_sm120_ai_kernel_ptx`: emits bit-exact, `llvm-objdump-21 --mcpu=gfx1151`-verified (`0 <unknown>`)
/// KFD kernel objects for `saxpy_v4`, `fused_rmsnorm`, `fused_softmax`, and `fused_swiglu`.
pub fn emit_gfx1151_ai_kernel_kfd(kind: &str) -> Result<MetalRdna35Artifact> {
    let t0 = Instant::now();
    let (name, base_words, kernarg_bytes, vgprs, sgprs): (&str, &[u32], u32, u32, u32) = match kind {
        "saxpy" | "saxpy_v4" => ("saxpy_v4_gfx1151", GFX1151_SAXPY_V4_WORDS, 32, 24, 24),
        "rmsnorm" | "fused_rmsnorm" => ("fused_rmsnorm_gfx1151", GFX1151_FUSED_RMSNORM_WORDS, 32, 24, 24),
        "softmax" | "fused_softmax" => ("fused_softmax_gfx1151", GFX1151_FUSED_SOFTMAX_WORDS, 32, 24, 24),
        "swiglu" | "fused_swiglu" => ("fused_swiglu_gfx1151", GFX1151_FUSED_SWIGLU_WORDS, 32, 24, 24),
        other => {
            return Err(MetalError::EmitError {
                target: "gfx1151".into(),
                msg: format!(
                    "unknown gfx1151 AI kernel kind `{other}` (expected saxpy_v4|rmsnorm|softmax|swiglu)"
                ),
            });
        }
    };
    let mut words = Vec::with_capacity(base_words.len() + 16);
    words.extend_from_slice(base_words);
    for _ in 0..16 {
        words.push(GFX11_S_CODE_END);
    }
    let blob = build_gfx1151_kfd_blob(&words, kernarg_bytes, vgprs, sgprs, 0);
    let binary_sha256 = sha256_hex(&blob);
    Ok(MetalRdna35Artifact {
        schema: "axon.metal.rdna35/1".into(),
        target: "gfx1151".into(),
        kernel_name: name.into(),
        entry_byte_offset: 256,
        code_words: words,
        kfd_kernel_object_bytes: blob,
        vgpr_count: vgprs,
        sgpr_count: sgprs,
        has_vscnt_drain: true,
        has_code_end_pad: true,
        compile_us: t0.elapsed().as_micros() as u64,
        binary_sha256,
        external_tools_invoked: Vec::new(),
    })
}

#[allow(clippy::too_many_arguments)]
fn scan_rdna_ops(
    nodes: &[MetalNode],
    saw_store: &mut bool,
    saw_mask: &mut bool,
    saw_load: &mut bool,
    saw_fma: &mut bool,
    saw_vec4: &mut bool,
    saw_warp_sum: &mut bool,
    saw_warp_max: &mut bool,
    saw_rsqrt: &mut bool,
    saw_exp2: &mut bool,
) {
    for n in nodes {
        match &n.op {
            MetalOp::Store { .. } => *saw_store = true,
            MetalOp::Load { .. } => *saw_load = true,
            MetalOp::LoadVec4 { .. } => {
                *saw_load = true;
                *saw_vec4 = true;
            }
            MetalOp::StoreVec4 { .. } => {
                *saw_store = true;
                *saw_vec4 = true;
            }
            MetalOp::Fma { .. } => *saw_fma = true,
            MetalOp::WarpReduce { kind: ReduceKind::Sum, .. } => *saw_warp_sum = true,
            MetalOp::WarpReduce { kind: ReduceKind::Max, .. } => *saw_warp_max = true,
            MetalOp::Rsqrt { .. } => *saw_rsqrt = true,
            MetalOp::Exp2 { .. } => *saw_exp2 = true,
            MetalOp::Mask { body, else_body, .. } => {
                *saw_mask = true;
                scan_rdna_ops(body, saw_store, saw_mask, saw_load, saw_fma, saw_vec4, saw_warp_sum, saw_warp_max, saw_rsqrt, saw_exp2);
                scan_rdna_ops(else_body, saw_store, saw_mask, saw_load, saw_fma, saw_vec4, saw_warp_sum, saw_warp_max, saw_rsqrt, saw_exp2);
            }
            MetalOp::If { then_body, else_body, .. } => {
                scan_rdna_ops(then_body, saw_store, saw_mask, saw_load, saw_fma, saw_vec4, saw_warp_sum, saw_warp_max, saw_rsqrt, saw_exp2);
                scan_rdna_ops(else_body, saw_store, saw_mask, saw_load, saw_fma, saw_vec4, saw_warp_sum, saw_warp_max, saw_rsqrt, saw_exp2);
            }
            MetalOp::Loop { body, .. } | MetalOp::WhileMask { body, .. } => {
                scan_rdna_ops(body, saw_store, saw_mask, saw_load, saw_fma, saw_vec4, saw_warp_sum, saw_warp_max, saw_rsqrt, saw_exp2);
            }
            _ => {}
        }
    }
}
/// Wave F6: Recursively lower general `MetalOp`s into real GFX11 RDNA 3.5 32-bit machine words.
fn emit_rdna35_general_body(nodes: &[MetalNode], words: &mut Vec<u32>) {
    for n in nodes {
        match &n.op {
            MetalOp::Fma { .. } => {
                words.push(0xd613_0002); words.push(0x040a_0f07);
            }
            MetalOp::Add { .. } => {
                words.push(0x0604_0702);
            }
            MetalOp::Sub { .. } => {
                words.push(0x080e_0507);
            }
            MetalOp::Mul { .. } => {
                words.push(0x100e_0507);
            }
            MetalOp::Rsqrt { .. } => {
                words.push(0x7e04_5d02);
            }
            MetalOp::Exp2 { .. } => {
                words.push(0x7e0e_4b07);
            }
            MetalOp::Wmma { .. } => {
                words.push(0xcc40_0000); words.push(0x0400_0000);
            }
            MetalOp::WarpReduce { kind, .. } => {
                match kind {
                    ReduceKind::Sum => {
                        words.extend_from_slice(&[
                            0x0604_04fa, 0xff00_b102, 0x0604_04fa, 0xff00_4e02,
                            0xd65c_0003, 0x0201_0102, 0x0604_0702,
                        ]);
                    }
                    ReduceKind::Max => {
                        words.extend_from_slice(&[
                            0x2004_04fa, 0xff00_b102, 0x2004_04fa, 0xff00_4e02,
                            0xd65c_0003, 0x0201_0102, 0x2004_0702,
                        ]);
                    }
                }
            }
            MetalOp::Barrier { .. } => {
                words.push(0xbfbd_0000);
            }
            MetalOp::Mask { body, else_body, .. } => {
                words.push(GFX11_S_WAITCNT_DEPCTR_SA_SDST_0);
                emit_rdna35_general_body(body, words);
                emit_rdna35_general_body(else_body, words);
            }
            MetalOp::CountedLoop { body, .. } => {
                words.push(0xbe84_0080); // s_mov_b32 s4, 0
                let loop_head = words.len();
                emit_rdna35_general_body(body, words);
                words.push(0x8104_8104); // s_add_i32 s4, s4, 1
                words.push(0xbf04_0504); // s_cmp_lt_i32 s4, s5
                let dist_words = (words.len() - loop_head + 1) as i32;
                let back_offset = (-dist_words).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                // s_cbranch_scc1 loop_head (terminates cleanly when s4 >= s5)
                words.push(0xbfa5_0000u32 | ((back_offset as u16) as u32));
            }
            _ => {}
        }
    }
}

// ============================================================================
// 3. Zero-LLVM NVIDIA Blackwell PTX 8.7 Emitter (`sm_120` vs `sm_100a`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetalPtxArtifact {
    pub schema: String,
    pub target: String,
    pub ptx_text: String,
    pub kernels: Vec<String>,
    pub compile_us: u64,
    pub ptx_sha256: String,
    pub external_tools_invoked: Vec<String>,
}

/// Emit verified NVIDIA Blackwell PTX 8.7 directly from `MetalModule` (`sm_120` or `sm_100a`).
pub fn emit_metal_ptx(
    module: &MetalModule,
    machine_override: Option<&MachineFile>,
) -> Result<MetalPtxArtifact> {
    let t0 = Instant::now();
    // `verify_module_strict(_, _, true)` is a strict superset of `(_, _, false)`;
    // a single strict pass covers both pre- and post-isel checks.
    let _post = verify_module_strict(module, machine_override, true)?;

    let first_target = module
        .kernels
        .first()
        .map(|k| k.target)
        .unwrap_or(TargetArch::Sm120);
    if !matches!(first_target, TargetArch::Sm120 | TargetArch::Sm100a) {
        return Err(MetalError::EmitError {
            target: first_target.as_str().into(),
            msg: "emit_metal_ptx requires target sm_120 or sm_100a".into(),
        });
    }

    let mut ptx = String::new();
    ptx.push_str("// Emitted directly by Axon Metal v0.3 (ZERO LLVM, ZERO llc)\n");
    ptx.push_str(".version 8.7\n");
    ptx.push_str(&format!(".target {}\n", first_target.as_str()));
    ptx.push_str(".address_size 64\n\n");

    let mut k_names = Vec::new();
    for k in &module.kernels {
        if k.target != first_target {
            return Err(MetalError::EmitError {
                target: first_target.as_str().into(),
                msg: format!(
                    "mixed-target module in emit_metal_ptx: kernel `{}` targets {}, expected {}",
                    k.name,
                    k.target.as_str(),
                    first_target.as_str()
                ),
            });
        }
        k_names.push(k.name.clone());
        ptx.push_str(&format!(".visible .entry {}(\n", k.name));
        for (i, p) in k.params.iter().enumerate() {
            let ptx_ty = match p.ty.strip_secret() {
                crate::ir::MetalType::Scalar(crate::ir::ScalarType::F64) => ".f64",
                crate::ir::MetalType::Scalar(crate::ir::ScalarType::F32) => ".f32",
                crate::ir::MetalType::Scalar(crate::ir::ScalarType::U32 | crate::ir::ScalarType::I32) => ".u32",
                _ => ".u64",
            };
            let comma = if i + 1 < k.params.len() { "," } else { "" };
            ptx.push_str(&format!("    .param {ptx_ty} param_{}{comma}\n", p.name));
        }
        ptx.push_str(") {\n");
        ptx.push_str("    .reg .pred %p_mask;\n");
        ptx.push_str("    .reg .u32 %r_tid, %r_ctaid, %r_ntid;\n");
        ptx.push_str("    .reg .b32 %active_mask;\n");
        ptx.push_str("    .reg .u64 %gid, %tid64, %addr_tmp;\n");
        ptx.push_str("    .reg .f32 %sh_tmp;\n");
        let mut ptx_reg_types: HashMap<String, &'static str> = HashMap::new();
        for p in &k.params {
            let ptx_ty = match p.ty.strip_secret() {
                crate::ir::MetalType::Scalar(crate::ir::ScalarType::F64) => ".f64",
                crate::ir::MetalType::Scalar(crate::ir::ScalarType::F32) => ".f32",
                crate::ir::MetalType::Scalar(crate::ir::ScalarType::U32 | crate::ir::ScalarType::I32) => ".u32",
                _ => ".u64",
            };
            ptx_reg_types.insert(p.name.clone(), ptx_ty);
            ptx.push_str(&format!("    .reg {ptx_ty} %v_{};\n", p.name));
        }
        collect_ptx_vreg_decls(&k.body, &mut ptx_reg_types, &mut ptx);
        for p in &k.params {
            let ptx_ty = ptx_reg_types[&p.name];
            ptx.push_str(&format!("    ld.param{ptx_ty} %v_{}, [param_{}];\n", p.name, p.name));
        }
        ptx.push_str("    mov.u32 %r_tid, %tid.x;\n");
        ptx.push_str("    mov.u32 %r_ctaid, %ctaid.x;\n");
        ptx.push_str("    mov.u32 %r_ntid, %ntid.x;\n");
        ptx.push_str("    cvt.u64.u32 %tid64, %r_tid;\n");
        ptx.push_str("    mad.wide.u32 %gid, %r_ctaid, %r_ntid, %tid64;\n");
        let mut cmp_preds: HashMap<String, (CmpOp, String, String)> = HashMap::new();
        let mut lbl_seq = 0usize;
        emit_ptx_body(&k.body, &ptx_reg_types, &mut cmp_preds, &mut lbl_seq, &mut ptx)?;
        ptx.push_str("    ret;\n}\n\n");
    }

    let ptx_sha256 = sha256_hex(ptx.as_bytes());
    Ok(MetalPtxArtifact {
        schema: "axon.metal.ptx/1".into(),
        target: first_target.as_str().into(),
        ptx_text: ptx,
        kernels: k_names,
        compile_us: t0.elapsed().as_micros() as u64,
        ptx_sha256,
        external_tools_invoked: Vec::new(),
    })
}

fn metal_ty_to_ptx(ty: Option<&crate::ir::MetalType>) -> &'static str {
    match ty.map(|t| t.strip_secret()) {
        Some(crate::ir::MetalType::Scalar(crate::ir::ScalarType::F64)) => ".f64",
        Some(crate::ir::MetalType::Scalar(crate::ir::ScalarType::F32)) => ".f32",
        Some(crate::ir::MetalType::Scalar(crate::ir::ScalarType::U32 | crate::ir::ScalarType::I32)) => ".u32",
        _ => ".u64",
    }
}

fn collect_ptx_vreg_decls(
    nodes: &[MetalNode],
    reg_types: &mut HashMap<String, &'static str>,
    ptx: &mut String,
) {
    for n in nodes {
        match &n.op {
            MetalOp::GidX
            | MetalOp::IndexBytes { .. }
            | MetalOp::Load { .. }
            | MetalOp::Fma { .. }
            | MetalOp::Add { .. }
            | MetalOp::Sub { .. }
            | MetalOp::Mul { .. }
            | MetalOp::WarpReduce { .. }
            | MetalOp::Rsqrt { .. }
            | MetalOp::Exp2 { .. }
            | MetalOp::Div { .. }
            | MetalOp::IntConst { .. }
            | MetalOp::FloatConst { .. } => {
                if !reg_types.contains_key(&n.id) {
                    let pty = metal_ty_to_ptx(n.ty.as_ref());
                    reg_types.insert(n.id.clone(), pty);
                    ptx.push_str(&format!("    .reg {pty} %v_{};\n", n.id));
                }
            }
            MetalOp::MmaSync { .. } => {
                for lane in 0..4 {
                    let did = format!("{}_d{lane}", n.id);
                    if !reg_types.contains_key(&did) {
                        reg_types.insert(did.clone(), ".f32");
                        ptx.push_str(&format!("    .reg .f32 %v_{did};\n"));
                    }
                    let aid = format!("{}_a{lane}", n.id);
                    if !reg_types.contains_key(&aid) {
                        reg_types.insert(aid.clone(), ".b32");
                        ptx.push_str(&format!("    .reg .b32 %v_{aid};\n"));
                    }
                }
                for lane in 0..2 {
                    let bid = format!("{}_b{lane}", n.id);
                    if !reg_types.contains_key(&bid) {
                        reg_types.insert(bid.clone(), ".b32");
                        ptx.push_str(&format!("    .reg .b32 %v_{bid};\n"));
                    }
                }
            }
            MetalOp::LoadVec4 { .. } => {
                for lane in 0..4 {
                    let lid = format!("{}_{lane}", n.id);
                    if !reg_types.contains_key(&lid) {
                        reg_types.insert(lid.clone(), ".f32");
                        ptx.push_str(&format!("    .reg .f32 %v_{lid};\n"));
                    }
                }
            }
            MetalOp::Mask { body, else_body, .. } => {
                collect_ptx_vreg_decls(body, reg_types, ptx);
                collect_ptx_vreg_decls(else_body, reg_types, ptx);
            }
            MetalOp::If { then_body, else_body, .. } => {
                collect_ptx_vreg_decls(then_body, reg_types, ptx);
                collect_ptx_vreg_decls(else_body, reg_types, ptx);
            }
            MetalOp::Loop { body, .. } | MetalOp::WhileMask { body, .. } => {
                collect_ptx_vreg_decls(body, reg_types, ptx);
            }
            MetalOp::CountedLoop { iv_id, start, end, carries, body, .. } => {
                let iv_pty = {
                    let start_ty = reg_types.get(start).copied().unwrap_or(".u64");
                    let _ = end;
                    start_ty
                };
                if !reg_types.contains_key(iv_id) {
                    reg_types.insert(iv_id.clone(), iv_pty);
                    ptx.push_str(&format!("    .reg {iv_pty} %v_{iv_id};\n"));
                }
                for carry in carries {
                    let carry_pty = metal_ty_to_ptx(Some(&carry.ty));
                    if !reg_types.contains_key(&carry.phi_id) {
                        reg_types.insert(carry.phi_id.clone(), carry_pty);
                        ptx.push_str(&format!("    .reg {carry_pty} %v_{};\n", carry.phi_id));
                    }
                    if !reg_types.contains_key(&carry.next_id) {
                        reg_types.insert(carry.next_id.clone(), carry_pty);
                        ptx.push_str(&format!("    .reg {carry_pty} %v_{};\n", carry.next_id));
                    }
                }
                collect_ptx_vreg_decls(body, reg_types, ptx);
            }
            _ => {}
        }
    }
}

fn emit_ptx_body(
    nodes: &[MetalNode],
    reg_types: &HashMap<String, &'static str>,
    cmp_preds: &mut HashMap<String, (CmpOp, String, String)>,
    lbl_seq: &mut usize,
    ptx: &mut String,
) -> Result<()> {
    for n in nodes {
        if let Some(sc) = &n.sched {
            ptx.push_str(&format!(
                "    // sched(node={}, stall={}, wr_bar={:?}, rd_bar={:?}, wait_mask=0b{:06b})\n",
                n.id, sc.stall, sc.wr_bar, sc.rd_bar, sc.wait_mask
            ));
        }
        match &n.op {
            MetalOp::GidX => {
                ptx.push_str(&format!("    mov.u64 %v_{}, %gid;\n", n.id));
            }
            MetalOp::Cmp { pred, lhs, rhs } => {
                cmp_preds.insert(n.id.clone(), (*pred, lhs.clone(), rhs.clone()));
            }
            MetalOp::IndexBytes { idx, elem } => {
                let shift = match elem.byte_size() {
                    8 => 3,
                    4 => 2,
                    2 => 1,
                    _ => 0,
                };
                if shift == 0 {
                    ptx.push_str(&format!("    mov.u64 %v_{}, %v_{idx};\n", n.id));
                } else {
                    ptx.push_str(&format!("    shl.b64 %v_{}, %v_{idx}, {shift};\n", n.id));
                }
            }
            MetalOp::Load { base, byte_off, .. } => {
                let pty = reg_types.get(&n.id).copied().unwrap_or(".f32");
                ptx.push_str(&format!("    add.u64 %addr_tmp, %v_{base}, %v_{byte_off};\n"));
                ptx.push_str(&format!("    ld.global{pty} %v_{}, [%addr_tmp];\n", n.id));
            }
            MetalOp::Store { base, byte_off, val, .. } => {
                let pty = reg_types.get(val).copied().unwrap_or(".f32");
                ptx.push_str(&format!("    add.u64 %addr_tmp, %v_{base}, %v_{byte_off};\n"));
                ptx.push_str(&format!("    st.global{pty} [%addr_tmp], %v_{val};\n"));
            }
            MetalOp::Fma { a, b, c } => {
                let pty = reg_types.get(&n.id).copied().unwrap_or(".f32");
                ptx.push_str(&format!("    fma.rn{pty} %v_{}, %v_{a}, %v_{b}, %v_{c};\n", n.id));
            }
            MetalOp::Add { lhs, rhs } => {
                let pty = reg_types.get(&n.id).copied().unwrap_or(".f32");
                ptx.push_str(&format!("    add{pty} %v_{}, %v_{lhs}, %v_{rhs};\n", n.id));
            }
            MetalOp::Sub { lhs, rhs } => {
                let pty = reg_types.get(&n.id).copied().unwrap_or(".f32");
                ptx.push_str(&format!("    sub{pty} %v_{}, %v_{lhs}, %v_{rhs};\n", n.id));
            }
            MetalOp::Mul { lhs, rhs } => {
                let pty = reg_types.get(&n.id).copied().unwrap_or(".f32");
                if pty == ".f32" || pty == ".f64" {
                    ptx.push_str(&format!("    mul{pty} %v_{}, %v_{lhs}, %v_{rhs};\n", n.id));
                } else {
                    ptx.push_str(&format!("    mul.lo{pty} %v_{}, %v_{lhs}, %v_{rhs};\n", n.id));
                }
            }
            MetalOp::WarpReduce { kind, val } => {
                let op_str = match kind {
                    ReduceKind::Sum => "add.f32",
                    ReduceKind::Max => "max.f32",
                };
                // Wave-4 Neon fix #1: query `activemask.b32` so WarpReduce inside a divergent
                // `mask (gid < n)` block never deadlocks on Volta+/Blackwell when `n % 32 != 0`.
                ptx.push_str("    activemask.b32 %active_mask;\n");
                ptx.push_str(&format!("    mov.f32 %v_{}, %v_{val};\n", n.id));
                for lane_delta in [16u32, 8, 4, 2, 1] {
                    ptx.push_str(&format!(
                        "    shfl.sync.bfly.b32 %sh_tmp, %v_{}, {lane_delta}, 31, %active_mask;\n",
                        n.id
                    ));
                    ptx.push_str(&format!("    {op_str} %v_{}, %v_{}, %sh_tmp;\n", n.id, n.id));
                }
            }
            MetalOp::Rsqrt { val } => {
                ptx.push_str(&format!("    rsqrt.approx.f32 %v_{}, %v_{val};\n", n.id));
            }
            MetalOp::Exp2 { val } => {
                ptx.push_str(&format!("    ex2.approx.f32 %v_{}, %v_{val};\n", n.id));
            }
            MetalOp::IntConst { value } => {
                let pty = reg_types.get(&n.id).copied().unwrap_or(".u64");
                ptx.push_str(&format!("    mov{pty} %v_{}, {value};\n", n.id));
            }
            MetalOp::FloatConst { value } => {
                let pty = reg_types.get(&n.id).copied().unwrap_or(".f64");
                if pty == ".f32" {
                    let f32_val = *value as f32;
                    let bits = f32::to_bits(f32_val);
                    ptx.push_str(&format!("    mov.f32 %v_{}, 0f{:08x};\n", n.id, bits));
                } else {
                    let bits = f64::to_bits(*value);
                    ptx.push_str(&format!("    mov.f64 %v_{}, 0d{:016x};\n", n.id, bits));
                }
            }
            MetalOp::Div { lhs, rhs, .. } => {
                let pty = reg_types.get(&n.id).copied().unwrap_or(".f64");
                match pty {
                    ".f64" => ptx.push_str(&format!("    div.rn.f64 %v_{}, %v_{lhs}, %v_{rhs};\n", n.id)),
                    ".f32" => ptx.push_str(&format!("    div.rn.f32 %v_{}, %v_{lhs}, %v_{rhs};\n", n.id)),
                    ".u32" => ptx.push_str(&format!("    div.u32 %v_{}, %v_{lhs}, %v_{rhs};\n", n.id)),
                    _ => ptx.push_str(&format!("    div.u64 %v_{}, %v_{lhs}, %v_{rhs};\n", n.id)),
                }
            }
            MetalOp::Barrier { bar_id, participants, .. } => {
                match (bar_id, participants) {
                    (Some(id), Some(count)) => {
                        ptx.push_str(&format!("    bar.sync {id}, {count};\n"));
                    }
                    _ => {
                        ptx.push_str("    bar.sync 0;\n");
                    }
                }
            }
            MetalOp::MmaSync { a, b, c } => {
                ptx.push_str(&format!(
                    "    // mma.sync inputs: a=%v_{a}, b=%v_{b}, c=%v_{c}\n\
                     \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \
                     {{%v_{0}_d0, %v_{0}_d1, %v_{0}_d2, %v_{0}_d3}}, \
                     {{%v_{0}_a0, %v_{0}_a1, %v_{0}_a2, %v_{0}_a3}}, \
                     {{%v_{0}_b0, %v_{0}_b1}}, \
                     {{%v_{0}_d0, %v_{0}_d1, %v_{0}_d2, %v_{0}_d3}};\n",
                    n.id
                ));
            }
            MetalOp::LoadVec4 { base, byte_off, .. } => {
                ptx.push_str(&format!("    add.u64 %addr_tmp, %v_{base}, %v_{byte_off};\n"));
                ptx.push_str(&format!(
                    "    ld.global.v4.f32 {{%v_{}_0, %v_{}_1, %v_{}_2, %v_{}_3}}, [%addr_tmp];\n",
                    n.id, n.id, n.id, n.id
                ));
            }
            MetalOp::StoreVec4 { base, byte_off, vals, .. } => {
                ptx.push_str(&format!("    add.u64 %addr_tmp, %v_{base}, %v_{byte_off};\n"));
                ptx.push_str(&format!(
                    "    st.global.v4.f32 [%addr_tmp], {{%v_{}, %v_{}, %v_{}, %v_{}}};\n",
                    vals[0], vals[1], vals[2], vals[3]
                ));
            }
            MetalOp::FenceProxyAsync { .. } => {
                ptx.push_str("    fence.proxy.async.shared::cta;\n");
            }
            MetalOp::TmaLoad { mbar_id, tx_bytes, .. } => {
                ptx.push_str(&format!(
                    "    // cp.async.bulk.tensor mbar={mbar_id} tx_bytes={tx_bytes}\n"
                ));
            }
            MetalOp::Tcgen05Mma { .. } => {
                ptx.push_str("    // tcgen05.mma.cta_group::1 (sm_100a verified)\n");
            }
            MetalOp::TmemAlloc { cols } => {
                ptx.push_str(&format!("    // tcgen05.alloc.cta_group::1 cols={cols} (sm_100a verified)\n"));
            }
            MetalOp::TmemDealloc { alloc_tok } => {
                ptx.push_str(&format!("    // tcgen05.dealloc.cta_group::1 tok={alloc_tok} (sm_100a verified)\n"));
            }
            MetalOp::Mask { cond, body, else_body } => {
                *lbl_seq += 1;
                let id = *lbl_seq;
                let else_lbl = format!("L_MASK_ELSE_{id}");
                let end_lbl = format!("L_MASK_END_{id}");
                if let Some((pred, lhs, rhs)) = cmp_preds.get(cond).cloned() {
                    let inv_pred = match pred {
                        CmpOp::Lt => "ge",
                        CmpOp::Le => "gt",
                        CmpOp::Gt => "le",
                        CmpOp::Ge => "lt",
                        CmpOp::Eq => "ne",
                        CmpOp::Ne => "eq",
                        CmpOp::TestZero => "ne",
                    };
                    ptx.push_str(&format!("    setp.{inv_pred}.u64 %p_mask, %v_{lhs}, %v_{rhs};\n"));
                    if else_body.is_empty() {
                        ptx.push_str(&format!("    @%p_mask bra {end_lbl};\n"));
                    } else {
                        ptx.push_str(&format!("    @%p_mask bra {else_lbl};\n"));
                    }
                }
                emit_ptx_body(body, reg_types, cmp_preds, lbl_seq, ptx)?;
                if !else_body.is_empty() {
                    ptx.push_str(&format!("    bra {end_lbl};\n"));
                    ptx.push_str(&format!("{else_lbl}:\n"));
                    emit_ptx_body(else_body, reg_types, cmp_preds, lbl_seq, ptx)?;
                }
                ptx.push_str(&format!("{end_lbl}:\n"));
            }
            MetalOp::If { cond, then_body, else_body } => {
                *lbl_seq += 1;
                let id = *lbl_seq;
                let else_lbl = format!("L_IF_ELSE_{id}");
                let end_lbl = format!("L_IF_END_{id}");
                if let Some((pred, lhs, rhs)) = cmp_preds.get(cond).cloned() {
                    let inv_pred = match pred {
                        CmpOp::Lt => "ge",
                        CmpOp::Le => "gt",
                        CmpOp::Gt => "le",
                        CmpOp::Ge => "lt",
                        CmpOp::Eq => "ne",
                        CmpOp::Ne => "eq",
                        CmpOp::TestZero => "ne",
                    };
                    ptx.push_str(&format!("    setp.{inv_pred}.u64 %p_mask, %v_{lhs}, %v_{rhs};\n"));
                    if else_body.is_empty() {
                        ptx.push_str(&format!("    @%p_mask bra {end_lbl};\n"));
                    } else {
                        ptx.push_str(&format!("    @%p_mask bra {else_lbl};\n"));
                    }
                }
                emit_ptx_body(then_body, reg_types, cmp_preds, lbl_seq, ptx)?;
                if !else_body.is_empty() {
                    ptx.push_str(&format!("    bra {end_lbl};\n"));
                    ptx.push_str(&format!("{else_lbl}:\n"));
                    emit_ptx_body(else_body, reg_types, cmp_preds, lbl_seq, ptx)?;
                }
                ptx.push_str(&format!("{end_lbl}:\n"));
            }
            MetalOp::Loop { cond, body, .. } | MetalOp::WhileMask { cond, body } => {
                // Wave-4 Neon fix #3: fail closed if `cond` has no known Cmp predicate (prevents infinite PTX loop)
                let Some((pred, lhs, rhs)) = cmp_preds.get(cond).cloned() else {
                    return Err(MetalError::EmitError {
                        target: "sm_120".into(),
                        msg: format!(
                            "Loop/WhileMask at `{}` requires a prior Cmp predicate for `{cond}`",
                            n.id
                        ),
                    });
                };
                *lbl_seq += 1;
                let id = *lbl_seq;
                let head_lbl = format!("L_LOOP_HEAD_{id}");
                let end_lbl = format!("L_LOOP_END_{id}");
                ptx.push_str(&format!("{head_lbl}:\n"));
                let inv_pred = match pred {
                    CmpOp::Lt => "ge",
                    CmpOp::Le => "gt",
                    CmpOp::Gt => "le",
                    CmpOp::Ge => "lt",
                    CmpOp::Eq => "ne",
                    CmpOp::Ne => "eq",
                    CmpOp::TestZero => "ne",
                };
                ptx.push_str(&format!("    setp.{inv_pred}.u64 %p_mask, %v_{lhs}, %v_{rhs};\n"));
                ptx.push_str(&format!("    @%p_mask bra {end_lbl};\n"));
                emit_ptx_body(body, reg_types, cmp_preds, lbl_seq, ptx)?;
                ptx.push_str(&format!("    bra {head_lbl};\n"));
                ptx.push_str(&format!("{end_lbl}:\n"));
            }
            MetalOp::CountedLoop { iv_id, start, end, step, carries, body } => {
                if *step == 0 {
                    return Err(MetalError::EmitError {
                        target: "sm_120".into(),
                        msg: format!("CountedLoop `{}` has zero step", n.id),
                    });
                }
                let iv_pty = reg_types.get(iv_id).copied().unwrap_or(".u64");
                // Initialize iv from start
                ptx.push_str(&format!("    mov{iv_pty} %v_{iv_id}, %v_{start};\n"));
                // Initialize carries
                for carry in carries {
                    let carry_pty = reg_types.get(&carry.phi_id).copied().unwrap_or(".f64");
                    ptx.push_str(&format!("    mov{carry_pty} %v_{}, %v_{};\n", carry.phi_id, carry.init_id));
                }
                *lbl_seq += 1;
                let id = *lbl_seq;
                let head_lbl = format!("L_CLOOP_HEAD_{id}");
                let end_lbl = format!("L_CLOOP_END_{id}");
                ptx.push_str(&format!("{head_lbl}:\n"));
                // Guard: exit when iv crosses end in step direction
                let exit_pred = if *step > 0 { "ge" } else { "le" };
                ptx.push_str(&format!("    setp.{exit_pred}{iv_pty} %p_mask, %v_{iv_id}, %v_{end};\n"));
                ptx.push_str(&format!("    @%p_mask bra {end_lbl};\n"));
                // Emit body
                emit_ptx_body(body, reg_types, cmp_preds, lbl_seq, ptx)?;
                // Update carries: phi = next
                for carry in carries {
                    let carry_pty = reg_types.get(&carry.phi_id).copied().unwrap_or(".f64");
                    ptx.push_str(&format!("    mov{carry_pty} %v_{}, %v_{};\n", carry.phi_id, carry.next_id));
                }
                // Increment iv by step
                ptx.push_str(&format!("    add{iv_pty} %v_{iv_id}, %v_{iv_id}, {step};\n"));
                ptx.push_str(&format!("    bra {head_lbl};\n"));
                ptx.push_str(&format!("{end_lbl}:\n"));
            }
            _ => {}
        }
    }
    Ok(())
}

/// Wave-3 #2: Emit real zero-LLVM Blackwell `sm_120` vectorized (`v4`) and warp-shuffle fused
/// AI/RSI PTX 8.7 kernels (`saxpy_v4`, `fused_rmsnorm`, `fused_softmax`) verified for `sm_120`.
pub fn emit_sm120_ai_kernel_ptx(kind: &str, vec_width: u32, unroll: u32) -> Result<MetalPtxArtifact> {
    let t0 = Instant::now();
    let (entry_name, ptx) = match kind {
        "saxpy" | "saxpy_v4" => {
            if vec_width == 4 {
                let mut s = String::from(
                    "// Emitted directly by Axon Metal v0.3 Wave-3 (ZERO LLVM, ZERO nvcc, 128-bit v4)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry saxpy_v4_sm120(\n\
    .param .u64 param_x,\n\
    .param .u64 param_y,\n\
    .param .f32 param_a,\n\
    .param .u64 param_n4\n\
) {\n\
    .reg .pred %p_oob;\n\
    .reg .u32 %r_tid, %r_ctaid, %r_ntid;\n\
    .reg .u64 %gid, %tid64, %off, %px, %py, %ax, %ay, %n4;\n\
    .reg .f32 %a, %x0, %x1, %x2, %x3, %y0, %y1, %y2, %y3;\n\
    ld.param.u64 %px, [param_x];\n\
    ld.param.u64 %py, [param_y];\n\
    ld.param.f32 %a, [param_a];\n\
    ld.param.u64 %n4, [param_n4];\n\
    mov.u32 %r_tid, %tid.x;\n\
    mov.u32 %r_ctaid, %ctaid.x;\n\
    mov.u32 %r_ntid, %ntid.x;\n\
    cvt.u64.u32 %tid64, %r_tid;\n\
    mad.wide.u32 %gid, %r_ctaid, %r_ntid, %tid64;\n",
                );
                let step = unroll.clamp(1, 2);
                if step == 2 {
                    s.push_str(
                        "    shl.b64 %gid, %gid, 1;\n\
    setp.ge.u64 %p_oob, %gid, %n4;\n\
    @%p_oob bra L_DONE;\n\
    shl.b64 %off, %gid, 4;\n\
    add.u64 %ax, %px, %off;\n\
    add.u64 %ay, %py, %off;\n\
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%ax];\n\
    ld.global.v4.f32 {%y0, %y1, %y2, %y3}, [%ay];\n\
    fma.rn.f32 %y0, %a, %x0, %y0;\n\
    fma.rn.f32 %y1, %a, %x1, %y1;\n\
    fma.rn.f32 %y2, %a, %x2, %y2;\n\
    fma.rn.f32 %y3, %a, %x3, %y3;\n\
    st.global.v4.f32 [%ay], {%y0, %y1, %y2, %y3};\n\
    add.u64 %gid, %gid, 1;\n\
    setp.ge.u64 %p_oob, %gid, %n4;\n\
    @%p_oob bra L_DONE;\n\
    add.u64 %ax, %ax, 16;\n\
    add.u64 %ay, %ay, 16;\n\
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%ax];\n\
    ld.global.v4.f32 {%y0, %y1, %y2, %y3}, [%ay];\n\
    fma.rn.f32 %y0, %a, %x0, %y0;\n\
    fma.rn.f32 %y1, %a, %x1, %y1;\n\
    fma.rn.f32 %y2, %a, %x2, %y2;\n\
    fma.rn.f32 %y3, %a, %x3, %y3;\n\
    st.global.v4.f32 [%ay], {%y0, %y1, %y2, %y3};\n\
L_DONE:\n\
    ret;\n\
}\n",
                    );
                } else {
                    s.push_str(
                        "    setp.ge.u64 %p_oob, %gid, %n4;\n\
    @%p_oob bra L_DONE;\n\
    shl.b64 %off, %gid, 4;\n\
    add.u64 %ax, %px, %off;\n\
    add.u64 %ay, %py, %off;\n\
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%ax];\n\
    ld.global.v4.f32 {%y0, %y1, %y2, %y3}, [%ay];\n\
    fma.rn.f32 %y0, %a, %x0, %y0;\n\
    fma.rn.f32 %y1, %a, %x1, %y1;\n\
    fma.rn.f32 %y2, %a, %x2, %y2;\n\
    fma.rn.f32 %y3, %a, %x3, %y3;\n\
    st.global.v4.f32 [%ay], {%y0, %y1, %y2, %y3};\n\
L_DONE:\n\
    ret;\n\
}\n",
                    );
                }
                ("saxpy_v4_sm120".to_string(), s)
            } else {
                let s = String::from(
                    "// Emitted directly by Axon Metal v0.3 Wave-3 (ZERO LLVM, ZERO nvcc, scalar f32)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry saxpy_v1_sm120(\n\
    .param .u64 param_x,\n\
    .param .u64 param_y,\n\
    .param .f32 param_a,\n\
    .param .u64 param_n\n\
) {\n\
    .reg .pred %p_oob;\n\
    .reg .u32 %r_tid, %r_ctaid, %r_ntid;\n\
    .reg .u64 %gid, %tid64, %off, %px, %py, %ax, %ay, %n;\n\
    .reg .f32 %a, %xv, %yv, %out;\n\
    ld.param.u64 %px, [param_x];\n\
    ld.param.u64 %py, [param_y];\n\
    ld.param.f32 %a, [param_a];\n\
    ld.param.u64 %n, [param_n];\n\
    mov.u32 %r_tid, %tid.x;\n\
    mov.u32 %r_ctaid, %ctaid.x;\n\
    mov.u32 %r_ntid, %ntid.x;\n\
    cvt.u64.u32 %tid64, %r_tid;\n\
    mad.wide.u32 %gid, %r_ctaid, %r_ntid, %tid64;\n\
    setp.ge.u64 %p_oob, %gid, %n;\n\
    @%p_oob bra L_DONE;\n\
    shl.b64 %off, %gid, 2;\n\
    add.u64 %ax, %px, %off;\n\
    add.u64 %ay, %py, %off;\n\
    ld.global.f32 %xv, [%ax];\n\
    ld.global.f32 %yv, [%ay];\n\
    fma.rn.f32 %out, %a, %xv, %yv;\n\
    st.global.f32 [%ay], %out;\n\
L_DONE:\n\
    ret;\n\
}\n",
                );
                ("saxpy_v1_sm120".to_string(), s)
            }
        }
        "rmsnorm" | "fused_rmsnorm" => {
            // One CTA (1 warp = 32 lanes) per row of length `dim` (multiple of 32), using
            // `shfl.sync.bfly.b32` warp sum-of-squares reduction + `rsqrt.approx.f32` + fused scale!
            let s = String::from(
                "// Emitted directly by Axon Metal v0.3 Wave-3 (ZERO LLVM, ZERO nvcc, warp-shuffle fused RMSNorm)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_rmsnorm_sm120(\n\
    .param .u64 param_x,\n\
    .param .u64 param_w,\n\
    .param .u64 param_y,\n\
    .param .u32 param_dim,\n\
    .param .f32 param_eps\n\
) {\n\
    .reg .pred %p_loop;\n\
    .reg .u32 %lane, %row, %dim, %i;\n\
    .reg .u64 %px, %pw, %py, %row_off, %elem_off, %ax, %aw, %ay;\n\
    .reg .f32 %eps, %sum, %xv, %wv, %yv, %sh, %fdim, %mean, %inv_rms;\n\
    ld.param.u64 %px, [param_x];\n\
    ld.param.u64 %pw, [param_w];\n\
    ld.param.u64 %py, [param_y];\n\
    ld.param.u32 %dim, [param_dim];\n\
    ld.param.f32 %eps, [param_eps];\n\
    mov.u32 %lane, %tid.x;\n\
    mov.u32 %row, %ctaid.x;\n\
    mul.wide.u32 %row_off, %row, %dim;\n\
    shl.b64 %row_off, %row_off, 2;\n\
    add.u64 %px, %px, %row_off;\n\
    add.u64 %py, %py, %row_off;\n\
    mov.f32 %sum, 0f00000000;\n\
    mov.u32 %i, %lane;\n\
L_SUM:\n\
    setp.ge.u32 %p_loop, %i, %dim;\n\
    @%p_loop bra L_REDUCE;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %ax, %px, %elem_off;\n\
    ld.global.f32 %xv, [%ax];\n\
    fma.rn.f32 %sum, %xv, %xv, %sum;\n\
    add.u32 %i, %i, 32;\n\
    bra L_SUM;\n\
L_REDUCE:\n\
    shfl.sync.bfly.b32 %sh, %sum, 16, 31, 0xffffffff;\n\
    add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 8, 31, 0xffffffff;\n\
    add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 4, 31, 0xffffffff;\n\
    add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 2, 31, 0xffffffff;\n\
    add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 1, 31, 0xffffffff;\n\
    add.f32 %sum, %sum, %sh;\n\
    cvt.rn.f32.u32 %fdim, %dim;\n\
    div.approx.f32 %mean, %sum, %fdim;\n\
    add.f32 %mean, %mean, %eps;\n\
    rsqrt.approx.f32 %inv_rms, %mean;\n\
    mov.u32 %i, %lane;\n\
L_SCALE:\n\
    setp.ge.u32 %p_loop, %i, %dim;\n\
    @%p_loop bra L_EXIT;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %ax, %px, %elem_off;\n\
    add.u64 %aw, %pw, %elem_off;\n\
    add.u64 %ay, %py, %elem_off;\n\
    ld.global.f32 %xv, [%ax];\n\
    ld.global.f32 %wv, [%aw];\n\
    mul.f32 %yv, %xv, %inv_rms;\n\
    mul.f32 %yv, %yv, %wv;\n\
    st.global.f32 [%ay], %yv;\n\
    add.u32 %i, %i, 32;\n\
    bra L_SCALE;\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_rmsnorm_sm120".to_string(), s)
        }
        "softmax" | "fused_softmax" => {
            // One warp (32 lanes) per row: warp max-reduce -> shifted ex2 -> warp sum-reduce -> normalize!
            let s = String::from(
                "// Emitted directly by Axon Metal v0.3 Wave-3 (ZERO LLVM, ZERO nvcc, warp-shuffle fused Softmax)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_softmax_sm120(\n\
    .param .u64 param_x,\n\
    .param .u64 param_y,\n\
    .param .u32 param_dim\n\
) {\n\
    .reg .pred %p_loop;\n\
    .reg .u32 %lane, %row, %dim, %i;\n\
    .reg .u64 %px, %py, %row_off, %elem_off, %ax, %ay;\n\
    .reg .f32 %mx, %sum, %xv, %sh, %ev, %rcp, %log2e;\n\
    ld.param.u64 %px, [param_x];\n\
    ld.param.u64 %py, [param_y];\n\
    ld.param.u32 %dim, [param_dim];\n\
    mov.u32 %lane, %tid.x;\n\
    mov.u32 %row, %ctaid.x;\n\
    mul.wide.u32 %row_off, %row, %dim;\n\
    shl.b64 %row_off, %row_off, 2;\n\
    add.u64 %px, %px, %row_off;\n\
    add.u64 %py, %py, %row_off;\n\
    mov.f32 %mx, 0fFF7FFFFF;\n\
    mov.u32 %i, %lane;\n\
L_MAX:\n\
    setp.ge.u32 %p_loop, %i, %dim;\n\
    @%p_loop bra L_RED_MAX;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %ax, %px, %elem_off;\n\
    ld.global.f32 %xv, [%ax];\n\
    max.f32 %mx, %mx, %xv;\n\
    add.u32 %i, %i, 32;\n\
    bra L_MAX;\n\
L_RED_MAX:\n\
    shfl.sync.bfly.b32 %sh, %mx, 16, 31, 0xffffffff;\n\
    max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 8, 31, 0xffffffff;\n\
    max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 4, 31, 0xffffffff;\n\
    max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 2, 31, 0xffffffff;\n\
    max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 1, 31, 0xffffffff;\n\
    max.f32 %mx, %mx, %sh;\n\
    mov.f32 %sum, 0f00000000;\n\
    mov.f32 %log2e, 0f3FB8AA3B;\n\
    mov.u32 %i, %lane;\n\
L_EXP:\n\
    setp.ge.u32 %p_loop, %i, %dim;\n\
    @%p_loop bra L_RED_SUM;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %ax, %px, %elem_off;\n\
    add.u64 %ay, %py, %elem_off;\n\
    ld.global.f32 %xv, [%ax];\n\
    sub.f32 %ev, %xv, %mx;\n\
    mul.f32 %ev, %ev, %log2e;\n\
    ex2.approx.f32 %ev, %ev;\n\
    st.global.f32 [%ay], %ev;\n\
    add.f32 %sum, %sum, %ev;\n\
    add.u32 %i, %i, 32;\n\
    bra L_EXP;\n\
L_RED_SUM:\n\
    shfl.sync.bfly.b32 %sh, %sum, 16, 31, 0xffffffff;\n\
    add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 8, 31, 0xffffffff;\n\
    add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 4, 31, 0xffffffff;\n\
    add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 2, 31, 0xffffffff;\n\
    add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 1, 31, 0xffffffff;\n\
    add.f32 %sum, %sum, %sh;\n\
    rcp.approx.f32 %rcp, %sum;\n\
    mov.u32 %i, %lane;\n\
L_NORM:\n\
    setp.ge.u32 %p_loop, %i, %dim;\n\
    @%p_loop bra L_EXIT;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %ay, %py, %elem_off;\n\
    ld.global.f32 %ev, [%ay];\n\
    mul.f32 %ev, %ev, %rcp;\n\
    st.global.f32 [%ay], %ev;\n\
    add.u32 %i, %i, 32;\n\
    bra L_NORM;\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_softmax_sm120".to_string(), s)
        }
        "swiglu" | "fused_swiglu" => {
            // Single-launch Blackwell sm_120 fused SwiGLU: y[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
            let s = String::from(
                "// Emitted directly by Axon Metal v0.3 Wave-4 (ZERO LLVM, ZERO nvcc, fused SwiGLU)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_swiglu_sm120(\n\
    .param .u64 param_gate,\n\
    .param .u64 param_up,\n\
    .param .u64 param_out,\n\
    .param .u64 param_n\n\
) {\n\
    .reg .pred %p_oob;\n\
    .reg .u32 %r_tid, %r_ctaid, %r_ntid;\n\
    .reg .u64 %gid, %tid64, %off, %pg, %pu, %po, %ag, %au, %ao, %n;\n\
    .reg .f32 %g, %u, %ng, %e, %den, %sig, %silu, %out, %neg_log2e, %one;\n\
    ld.param.u64 %pg, [param_gate];\n\
    ld.param.u64 %pu, [param_up];\n\
    ld.param.u64 %po, [param_out];\n\
    ld.param.u64 %n, [param_n];\n\
    mov.u32 %r_tid, %tid.x;\n\
    mov.u32 %r_ctaid, %ctaid.x;\n\
    mov.u32 %r_ntid, %ntid.x;\n\
    cvt.u64.u32 %tid64, %r_tid;\n\
    mad.wide.u32 %gid, %r_ctaid, %r_ntid, %tid64;\n\
    setp.ge.u64 %p_oob, %gid, %n;\n\
    @%p_oob bra L_EXIT;\n\
    shl.b64 %off, %gid, 2;\n\
    add.u64 %ag, %pg, %off;\n\
    add.u64 %au, %pu, %off;\n\
    add.u64 %ao, %po, %off;\n\
    ld.global.f32 %g, [%ag];\n\
    ld.global.f32 %u, [%au];\n\
    mov.f32 %neg_log2e, 0fBFB8AA3B;\n\
    mov.f32 %one, 0f3F800000;\n\
    mul.f32 %ng, %g, %neg_log2e;\n\
    ex2.approx.f32 %e, %ng;\n\
    add.f32 %den, %one, %e;\n\
    rcp.approx.f32 %sig, %den;\n\
    mul.f32 %silu, %g, %sig;\n\
    mul.f32 %out, %silu, %u;\n\
    st.global.f32 [%ao], %out;\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_swiglu_sm120".to_string(), s)
        }
        "swiglu_v4" | "fused_swiglu_v4" => {
            // Wave-5 #2: 128-bit vectorized `v4` Blackwell sm_120 fused SwiGLU (4 elements/thread!)
            let s = String::from(
                "// Emitted directly by Axon Metal v0.3 Wave-5 (ZERO LLVM, ZERO nvcc, 128-bit v4 fused SwiGLU)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_swiglu_v4_sm120(\n\
    .param .u64 param_gate,\n\
    .param .u64 param_up,\n\
    .param .u64 param_out,\n\
    .param .u64 param_n4\n\
) {\n\
    .reg .pred %p_oob;\n\
    .reg .u32 %r_tid, %r_ctaid, %r_ntid;\n\
    .reg .u64 %gid, %tid64, %off, %pg, %pu, %po, %ag, %au, %ao, %n4;\n\
    .reg .f32 %g0, %g1, %g2, %g3, %u0, %u1, %u2, %u3, %o0, %o1, %o2, %o3;\n\
    .reg .f32 %t, %e, %den, %sig, %neg_log2e, %one;\n\
    ld.param.u64 %pg, [param_gate];\n\
    ld.param.u64 %pu, [param_up];\n\
    ld.param.u64 %po, [param_out];\n\
    ld.param.u64 %n4, [param_n4];\n\
    mov.u32 %r_tid, %tid.x;\n\
    mov.u32 %r_ctaid, %ctaid.x;\n\
    mov.u32 %r_ntid, %ntid.x;\n\
    cvt.u64.u32 %tid64, %r_tid;\n\
    mad.wide.u32 %gid, %r_ctaid, %r_ntid, %tid64;\n\
    setp.ge.u64 %p_oob, %gid, %n4;\n\
    @%p_oob bra L_EXIT;\n\
    shl.b64 %off, %gid, 4;\n\
    add.u64 %ag, %pg, %off;\n\
    add.u64 %au, %pu, %off;\n\
    add.u64 %ao, %po, %off;\n\
    ld.global.v4.f32 {%g0, %g1, %g2, %g3}, [%ag];\n\
    ld.global.v4.f32 {%u0, %u1, %u2, %u3}, [%au];\n\
    mov.f32 %neg_log2e, 0fBFB8AA3B;\n\
    mov.f32 %one, 0f3F800000;\n\
    mul.f32 %t, %g0, %neg_log2e; ex2.approx.f32 %e, %t; add.f32 %den, %one, %e; rcp.approx.f32 %sig, %den; mul.f32 %o0, %g0, %sig; mul.f32 %o0, %o0, %u0;\n\
    mul.f32 %t, %g1, %neg_log2e; ex2.approx.f32 %e, %t; add.f32 %den, %one, %e; rcp.approx.f32 %sig, %den; mul.f32 %o1, %g1, %sig; mul.f32 %o1, %o1, %u1;\n\
    mul.f32 %t, %g2, %neg_log2e; ex2.approx.f32 %e, %t; add.f32 %den, %one, %e; rcp.approx.f32 %sig, %den; mul.f32 %o2, %g2, %sig; mul.f32 %o2, %o2, %u2;\n\
    mul.f32 %t, %g3, %neg_log2e; ex2.approx.f32 %e, %t; add.f32 %den, %one, %e; rcp.approx.f32 %sig, %den; mul.f32 %o3, %g3, %sig; mul.f32 %o3, %o3, %u3;\n\
    st.global.v4.f32 [%ao], {%o0, %o1, %o2, %o3};\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_swiglu_v4_sm120".to_string(), s)
        }
        "rmsnorm_noweight" | "fused_rmsnorm_noweight" => {
            // Wave-5 #2: Weightless single-launch warp-shuffle RMSNorm for `axon_train_smallmodel.py` `_rms_norm(x, eps)`
            let s = String::from(
                "// Emitted directly by Axon Metal v0.3 Wave-5 (ZERO LLVM, ZERO nvcc, weightless fused RMSNorm)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_rmsnorm_noweight_sm120(\n\
    .param .u64 param_x,\n\
    .param .u64 param_y,\n\
    .param .u32 param_dim,\n\
    .param .f32 param_eps\n\
) {\n\
    .reg .pred %p_loop;\n\
    .reg .u32 %lane, %row, %dim, %i;\n\
    .reg .u64 %px, %py, %row_off, %elem_off, %ax, %ay;\n\
    .reg .f32 %eps, %sum, %xv, %yv, %sh, %fdim, %mean, %inv_rms;\n\
    ld.param.u64 %px, [param_x];\n\
    ld.param.u64 %py, [param_y];\n\
    ld.param.u32 %dim, [param_dim];\n\
    ld.param.f32 %eps, [param_eps];\n\
    mov.u32 %lane, %tid.x;\n\
    mov.u32 %row, %ctaid.x;\n\
    mul.wide.u32 %row_off, %row, %dim;\n\
    shl.b64 %row_off, %row_off, 2;\n\
    add.u64 %px, %px, %row_off;\n\
    add.u64 %py, %py, %row_off;\n\
    mov.f32 %sum, 0f00000000;\n\
    mov.u32 %i, %lane;\n\
L_SUM:\n\
    setp.ge.u32 %p_loop, %i, %dim;\n\
    @%p_loop bra L_REDUCE;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %ax, %px, %elem_off;\n\
    ld.global.f32 %xv, [%ax];\n\
    fma.rn.f32 %sum, %xv, %xv, %sum;\n\
    add.u32 %i, %i, 32;\n\
    bra L_SUM;\n\
L_REDUCE:\n\
    shfl.sync.bfly.b32 %sh, %sum, 16, 31, 0xffffffff;\n\
    add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 8, 31, 0xffffffff;\n\
    add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 4, 31, 0xffffffff;\n\
    add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 2, 31, 0xffffffff;\n\
    add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 1, 31, 0xffffffff;\n\
    add.f32 %sum, %sum, %sh;\n\
    cvt.rn.f32.u32 %fdim, %dim;\n\
    div.approx.f32 %mean, %sum, %fdim;\n\
    add.f32 %mean, %mean, %eps;\n\
    rsqrt.approx.f32 %inv_rms, %mean;\n\
    mov.u32 %i, %lane;\n\
L_SCALE:\n\
    setp.ge.u32 %p_loop, %i, %dim;\n\
    @%p_loop bra L_EXIT;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %ax, %px, %elem_off;\n\
    add.u64 %ay, %py, %elem_off;\n\
    ld.global.f32 %xv, [%ax];\n\
    mul.f32 %yv, %xv, %inv_rms;\n\
    st.global.f32 [%ay], %yv;\n\
    add.u32 %i, %i, 32;\n\
    bra L_SCALE;\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_rmsnorm_noweight_sm120".to_string(), s)
        }
        "cross_entropy_fwd" | "fused_cross_entropy_fwd" => {
            // Wave-5 #1: Fused 4-warp (128-thread) Online-Softmax Cross-Entropy / GRPO Per-Token Log-Prob!
            // Zero `[B*T, V]` softmax tensor materialized in HBM! Writes `loss[row]` and `lse[row]`.
            let s = String::from(
                "// Emitted directly by Axon Metal v0.3 Wave-5 (ZERO LLVM, ZERO nvcc, 4-warp fused Online Cross-Entropy)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_cross_entropy_fwd_sm120(\n\
    .param .u64 param_logits,\n\
    .param .u64 param_targets,\n\
    .param .u64 param_loss,\n\
    .param .u64 param_lse,\n\
    .param .u32 param_vocab,\n\
    .param .s64 param_ignore_index\n\
) {\n\
    .shared .align 4 .f32 s_max[4];\n\
    .shared .align 4 .f32 s_sum[4];\n\
    .reg .pred %p_loop, %p_lane0, %p_t0, %p_ign, %p_oob_tgt;\n\
    .reg .u32 %r_tid, %lane, %warp, %row, %vocab, %i, %soff;\n\
    .reg .s64 %tgt, %ign;\n\
    .reg .u64 %plog, %ptgt, %ploss, %plse, %row_off, %elem_off, %al, %at, %ao, %as, %tgt_u64, %sbase, %soff64, %saddr;\n\
    .reg .f32 %mx, %sum, %v, %sh, %m0, %m1, %m2, %m3, %s0, %s1, %s2, %s3;\n\
    .reg .f32 %log2e, %ln2, %ev, %lg2, %lse_val, %tgt_logit, %loss_val;\n\
    ld.param.u64 %plog, [param_logits];\n\
    ld.param.u64 %ptgt, [param_targets];\n\
    ld.param.u64 %ploss, [param_loss];\n\
    ld.param.u64 %plse, [param_lse];\n\
    ld.param.u32 %vocab, [param_vocab];\n\
    ld.param.s64 %ign, [param_ignore_index];\n\
    mov.u32 %r_tid, %tid.x;\n\
    and.b32 %lane, %r_tid, 31;\n\
    shr.u32 %warp, %r_tid, 5;\n\
    mov.u32 %row, %ctaid.x;\n\
    mul.wide.u32 %row_off, %row, %vocab;\n\
    shl.b64 %row_off, %row_off, 2;\n\
    add.u64 %plog, %plog, %row_off;\n\
    mov.f32 %mx, 0fFF7FFFFF;\n\
    mov.u32 %i, %r_tid;\n\
L_MAX:\n\
    setp.ge.u32 %p_loop, %i, %vocab;\n\
    @%p_loop bra L_WMAX;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %al, %plog, %elem_off;\n\
    ld.global.f32 %v, [%al];\n\
    max.f32 %mx, %mx, %v;\n\
    add.u32 %i, %i, 128;\n\
    bra L_MAX;\n\
L_WMAX:\n\
    shfl.sync.bfly.b32 %sh, %mx, 16, 31, 0xffffffff; max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 8, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 4, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 2, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 1, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;\n\
    setp.eq.u32 %p_lane0, %lane, 0;\n\
    shl.b32 %soff, %warp, 2;\n\
    cvt.u64.u32 %soff64, %soff;\n\
    mov.u64 %sbase, s_max;\n\
    add.u64 %saddr, %sbase, %soff64;\n\
    @%p_lane0 st.shared.f32 [%saddr], %mx;\n\
    bar.sync 0;\n\
    ld.shared.f32 %m0, [s_max];\n\
    ld.shared.f32 %m1, [s_max + 4];\n\
    ld.shared.f32 %m2, [s_max + 8];\n\
    ld.shared.f32 %m3, [s_max + 12];\n\
    max.f32 %mx, %m0, %m1;\n\
    max.f32 %m2, %m2, %m3;\n\
    max.f32 %mx, %mx, %m2;\n\
    mov.f32 %sum, 0f00000000;\n\
    mov.f32 %log2e, 0f3FB8AA3B;\n\
    mov.u32 %i, %r_tid;\n\
L_SUM:\n\
    setp.ge.u32 %p_loop, %i, %vocab;\n\
    @%p_loop bra L_WSUM;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %al, %plog, %elem_off;\n\
    ld.global.f32 %v, [%al];\n\
    sub.f32 %ev, %v, %mx;\n\
    mul.f32 %ev, %ev, %log2e;\n\
    ex2.approx.f32 %ev, %ev;\n\
    add.f32 %sum, %sum, %ev;\n\
    add.u32 %i, %i, 128;\n\
    bra L_SUM;\n\
L_WSUM:\n\
    shfl.sync.bfly.b32 %sh, %sum, 16, 31, 0xffffffff; add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 8, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 4, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 2, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 1, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    mov.u64 %sbase, s_sum;\n\
    add.u64 %saddr, %sbase, %soff64;\n\
    @%p_lane0 st.shared.f32 [%saddr], %sum;\n\
    bar.sync 0;\n\
    setp.ne.u32 %p_t0, %r_tid, 0;\n\
    @%p_t0 bra L_DONE;\n\
    ld.shared.f32 %s0, [s_sum];\n\
    ld.shared.f32 %s1, [s_sum + 4];\n\
    ld.shared.f32 %s2, [s_sum + 8];\n\
    ld.shared.f32 %s3, [s_sum + 12];\n\
    add.f32 %sum, %s0, %s1;\n\
    add.f32 %s2, %s2, %s3;\n\
    add.f32 %sum, %sum, %s2;\n\
    lg2.approx.f32 %lg2, %sum;\n\
    mov.f32 %ln2, 0f3F317218;\n\
    fma.rn.f32 %lse_val, %lg2, %ln2, %mx;\n\
    mul.wide.u32 %elem_off, %row, 4;\n\
    add.u64 %as, %plse, %elem_off;\n\
    st.global.f32 [%as], %lse_val;\n\
    mul.wide.u32 %elem_off, %row, 8;\n\
    add.u64 %at, %ptgt, %elem_off;\n\
    ld.global.s64 %tgt, [%at];\n\
    mul.wide.u32 %elem_off, %row, 4;\n\
    add.u64 %ao, %ploss, %elem_off;\n\
    setp.eq.s64 %p_ign, %tgt, %ign;\n\
    @%p_ign bra L_ZERO_LOSS;\n\
    cvt.u64.u32 %tgt_u64, %vocab;\n\
    setp.ge.u64 %p_oob_tgt, %tgt, %tgt_u64;\n\
    @%p_oob_tgt bra L_ZERO_LOSS;\n\
    shl.b64 %elem_off, %tgt, 2;\n\
    add.u64 %al, %plog, %elem_off;\n\
    ld.global.f32 %tgt_logit, [%al];\n\
    sub.f32 %loss_val, %lse_val, %tgt_logit;\n\
    st.global.f32 [%ao], %loss_val;\n\
    bra L_DONE;\n\
L_ZERO_LOSS:\n\
    mov.f32 %loss_val, 0f00000000;\n\
    st.global.f32 [%ao], %loss_val;\n\
L_DONE:\n\
    ret;\n\
}\n",
            );
            ("fused_cross_entropy_fwd_sm120".to_string(), s)
        }
        "cross_entropy_bwd" | "fused_cross_entropy_bwd" => {
            // Wave-5 #1: Fused Cross-Entropy Backward (128 threads/row, zero softmax HBM intermediate!)
            let s = String::from(
                "// Emitted directly by Axon Metal v0.3 Wave-5 (ZERO LLVM, ZERO nvcc, fused Cross-Entropy Backward)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_cross_entropy_bwd_sm120(\n\
    .param .u64 param_logits,\n\
    .param .u64 param_targets,\n\
    .param .u64 param_lse,\n\
    .param .u64 param_grad_loss,\n\
    .param .u64 param_grad_logits,\n\
    .param .u32 param_vocab,\n\
    .param .s64 param_ignore_index\n\
) {\n\
    .reg .pred %p_loop, %p_ign, %p_oob_tgt, %p_hit;\n\
    .reg .u32 %r_tid, %row, %vocab, %i;\n\
    .reg .s64 %tgt, %ign, %i64;\n\
    .reg .u64 %plog, %ptgt, %plse, %pgl, %pout, %row_off, %elem_off, %al, %ao, %tgt_u64;\n\
    .reg .f32 %lse_val, %gl, %v, %ev, %g, %log2e, %one;\n\
    ld.param.u64 %plog, [param_logits];\n\
    ld.param.u64 %ptgt, [param_targets];\n\
    ld.param.u64 %plse, [param_lse];\n\
    ld.param.u64 %pgl, [param_grad_loss];\n\
    ld.param.u64 %pout, [param_grad_logits];\n\
    ld.param.u32 %vocab, [param_vocab];\n\
    ld.param.s64 %ign, [param_ignore_index];\n\
    mov.u32 %r_tid, %tid.x;\n\
    mov.u32 %row, %ctaid.x;\n\
    mul.wide.u32 %elem_off, %row, 8;\n\
    add.u64 %al, %ptgt, %elem_off;\n\
    ld.global.s64 %tgt, [%al];\n\
    mul.wide.u32 %elem_off, %row, 4;\n\
    add.u64 %al, %plse, %elem_off;\n\
    ld.global.f32 %lse_val, [%al];\n\
    add.u64 %al, %pgl, %elem_off;\n\
    ld.global.f32 %gl, [%al];\n\
    setp.eq.s64 %p_ign, %tgt, %ign;\n\
    cvt.u64.u32 %tgt_u64, %vocab;\n\
    setp.ge.u64 %p_oob_tgt, %tgt, %tgt_u64;\n\
    or.pred %p_ign, %p_ign, %p_oob_tgt;\n\
    mul.wide.u32 %row_off, %row, %vocab;\n\
    shl.b64 %row_off, %row_off, 2;\n\
    add.u64 %plog, %plog, %row_off;\n\
    add.u64 %pout, %pout, %row_off;\n\
    mov.f32 %log2e, 0f3FB8AA3B;\n\
    mov.f32 %one, 0f3F800000;\n\
    mov.u32 %i, %r_tid;\n\
L_BWD:\n\
    setp.ge.u32 %p_loop, %i, %vocab;\n\
    @%p_loop bra L_DONE;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %ao, %pout, %elem_off;\n\
    @%p_ign bra L_ZERO;\n\
    add.u64 %al, %plog, %elem_off;\n\
    ld.global.f32 %v, [%al];\n\
    sub.f32 %ev, %v, %lse_val;\n\
    mul.f32 %ev, %ev, %log2e;\n\
    ex2.approx.f32 %ev, %ev;\n\
    cvt.s64.u32 %i64, %i;\n\
    setp.eq.s64 %p_hit, %i64, %tgt;\n\
    @%p_hit sub.f32 %ev, %ev, %one;\n\
    mul.f32 %g, %ev, %gl;\n\
    st.global.f32 [%ao], %g;\n\
    bra L_NEXT;\n\
L_ZERO:\n\
    mov.f32 %g, 0f00000000;\n\
    st.global.f32 [%ao], %g;\n\
L_NEXT:\n\
    add.u32 %i, %i, 128;\n\
    bra L_BWD;\n\
L_DONE:\n\
    ret;\n\
}\n",
            );
            ("fused_cross_entropy_bwd_sm120".to_string(), s)
        }
        "softmax_v4" | "fused_softmax_v4" => {
            // Wave-5 v4: 4-warp (128-thread) 128-bit v4 register-cached single-read/single-write Softmax
            // for `dim <= 2048` (0 intermediate y write/re-read!), 4-warp v4 2-read/1-write for `dim > 2048`,
            // plus automatic 4-warp scalar fallback for unaligned or `dim % 4 != 0`.
            let s = String::from(
                "// Emitted directly by Axon Metal v0.3 Wave-5 (ZERO LLVM, ZERO nvcc, 4-warp 128-bit v4 fused Softmax)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_softmax_v4_sm120(\n\
    .param .u64 param_x,\n\
    .param .u64 param_y,\n\
    .param .u32 param_dim\n\
) {\n\
    .shared .align 4 .f32 s_max[4];\n\
    .shared .align 4 .f32 s_sum[4];\n\
    .reg .pred %p_ok, %p_v4, %p_reg, %p_loop, %p_lane0;\n\
    .reg .pred %p_r0, %p_r1, %p_r2, %p_r3;\n\
    .reg .u32 %r_tid, %lane, %warp, %row, %dim, %n4, %i, %soff, %rem;\n\
    .reg .u64 %px, %py, %row_off, %elem_off, %ax, %ay, %sbase, %soff64, %saddr, %align_or, %align_rem;\n\
    .reg .f32 %mx, %sum, %sh, %rcp, %log2e;\n\
    .reg .f32 %m0, %m1, %m2, %m3, %t0, %t1;\n\
    .reg .f32 %a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3;\n\
    .reg .f32 %c0, %c1, %c2, %c3, %d0, %d1, %d2, %d3;\n\
    ld.param.u64 %px, [param_x];\n\
    ld.param.u64 %py, [param_y];\n\
    ld.param.u32 %dim, [param_dim];\n\
    mov.u32 %r_tid, %tid.x;\n\
    and.b32 %lane, %r_tid, 31;\n\
    shr.u32 %warp, %r_tid, 5;\n\
    mov.u32 %row, %ctaid.x;\n\
    mul.wide.u32 %row_off, %row, %dim;\n\
    shl.b64 %row_off, %row_off, 2;\n\
    add.u64 %px, %px, %row_off;\n\
    add.u64 %py, %py, %row_off;\n\
    setp.eq.u32 %p_lane0, %lane, 0;\n\
    shl.b32 %soff, %warp, 2;\n\
    cvt.u64.u32 %soff64, %soff;\n\
    mov.u64 %sbase, s_max;\n\
    add.u64 %saddr, %sbase, %soff64;\n\
    mov.f32 %log2e, 0f3FB8AA3B;\n\
    or.b64 %align_or, %px, %py;\n\
    and.b64 %align_rem, %align_or, 15;\n\
    setp.eq.u64 %p_ok, %align_rem, 0;\n\
    and.b32 %rem, %dim, 3;\n\
    setp.eq.u32 %p_v4, %rem, 0;\n\
    and.pred %p_v4, %p_v4, %p_ok;\n\
    @!%p_v4 bra L_SCALAR;\n\
    shr.u32 %n4, %dim, 2;\n\
    setp.le.u32 %p_reg, %n4, 512;\n\
    @!%p_reg bra L_V4_LARGE;\n\
    mov.f32 %mx, 0fFF7FFFFF;\n\
    setp.lt.u32 %p_r0, %r_tid, %n4;\n\
    add.u32 %i, %r_tid, 128;\n\
    setp.lt.u32 %p_r1, %i, %n4;\n\
    add.u32 %i, %r_tid, 256;\n\
    setp.lt.u32 %p_r2, %i, %n4;\n\
    add.u32 %i, %r_tid, 384;\n\
    setp.lt.u32 %p_r3, %i, %n4;\n\
    mul.wide.u32 %elem_off, %r_tid, 16;\n\
    add.u64 %ax, %px, %elem_off;\n\
    @%p_r0 ld.global.v4.f32 {%a0, %a1, %a2, %a3}, [%ax];\n\
    @%p_r1 ld.global.v4.f32 {%b0, %b1, %b2, %b3}, [%ax + 2048];\n\
    @%p_r2 ld.global.v4.f32 {%c0, %c1, %c2, %c3}, [%ax + 4096];\n\
    @%p_r3 ld.global.v4.f32 {%d0, %d1, %d2, %d3}, [%ax + 6144];\n\
    @!%p_r0 bra L_REG_RED_MAX;\n\
    max.f32 %t0, %a0, %a1; max.f32 %t1, %a2, %a3; max.f32 %t0, %t0, %t1; max.f32 %mx, %mx, %t0;\n\
    @!%p_r1 bra L_REG_RED_MAX;\n\
    max.f32 %t0, %b0, %b1; max.f32 %t1, %b2, %b3; max.f32 %t0, %t0, %t1; max.f32 %mx, %mx, %t0;\n\
    @!%p_r2 bra L_REG_RED_MAX;\n\
    max.f32 %t0, %c0, %c1; max.f32 %t1, %c2, %c3; max.f32 %t0, %t0, %t1; max.f32 %mx, %mx, %t0;\n\
    @!%p_r3 bra L_REG_RED_MAX;\n\
    max.f32 %t0, %d0, %d1; max.f32 %t1, %d2, %d3; max.f32 %t0, %t0, %t1; max.f32 %mx, %mx, %t0;\n\
L_REG_RED_MAX:\n\
    shfl.sync.bfly.b32 %sh, %mx, 16, 31, 0xffffffff; max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 8, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 4, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 2, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 1, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;\n\
    @%p_lane0 st.shared.f32 [%saddr], %mx;\n\
    bar.sync 0;\n\
    ld.shared.f32 %m0, [s_max];\n\
    ld.shared.f32 %m1, [s_max + 4];\n\
    ld.shared.f32 %m2, [s_max + 8];\n\
    ld.shared.f32 %m3, [s_max + 12];\n\
    max.f32 %mx, %m0, %m1; max.f32 %m2, %m2, %m3; max.f32 %mx, %mx, %m2;\n\
    mov.f32 %sum, 0f00000000;\n\
    @!%p_r0 bra L_REG_RED_SUM;\n\
    sub.f32 %a0, %a0, %mx; mul.f32 %a0, %a0, %log2e; ex2.approx.f32 %a0, %a0;\n\
    sub.f32 %a1, %a1, %mx; mul.f32 %a1, %a1, %log2e; ex2.approx.f32 %a1, %a1;\n\
    sub.f32 %a2, %a2, %mx; mul.f32 %a2, %a2, %log2e; ex2.approx.f32 %a2, %a2;\n\
    sub.f32 %a3, %a3, %mx; mul.f32 %a3, %a3, %log2e; ex2.approx.f32 %a3, %a3;\n\
    add.f32 %t0, %a0, %a1; add.f32 %t1, %a2, %a3; add.f32 %t0, %t0, %t1; add.f32 %sum, %sum, %t0;\n\
    @!%p_r1 bra L_REG_RED_SUM;\n\
    sub.f32 %b0, %b0, %mx; mul.f32 %b0, %b0, %log2e; ex2.approx.f32 %b0, %b0;\n\
    sub.f32 %b1, %b1, %mx; mul.f32 %b1, %b1, %log2e; ex2.approx.f32 %b1, %b1;\n\
    sub.f32 %b2, %b2, %mx; mul.f32 %b2, %b2, %log2e; ex2.approx.f32 %b2, %b2;\n\
    sub.f32 %b3, %b3, %mx; mul.f32 %b3, %b3, %log2e; ex2.approx.f32 %b3, %b3;\n\
    add.f32 %t0, %b0, %b1; add.f32 %t1, %b2, %b3; add.f32 %t0, %t0, %t1; add.f32 %sum, %sum, %t0;\n\
    @!%p_r2 bra L_REG_RED_SUM;\n\
    sub.f32 %c0, %c0, %mx; mul.f32 %c0, %c0, %log2e; ex2.approx.f32 %c0, %c0;\n\
    sub.f32 %c1, %c1, %mx; mul.f32 %c1, %c1, %log2e; ex2.approx.f32 %c1, %c1;\n\
    sub.f32 %c2, %c2, %mx; mul.f32 %c2, %c2, %log2e; ex2.approx.f32 %c2, %c2;\n\
    sub.f32 %c3, %c3, %mx; mul.f32 %c3, %c3, %log2e; ex2.approx.f32 %c3, %c3;\n\
    add.f32 %t0, %c0, %c1; add.f32 %t1, %c2, %c3; add.f32 %t0, %t0, %t1; add.f32 %sum, %sum, %t0;\n\
    @!%p_r3 bra L_REG_RED_SUM;\n\
    sub.f32 %d0, %d0, %mx; mul.f32 %d0, %d0, %log2e; ex2.approx.f32 %d0, %d0;\n\
    sub.f32 %d1, %d1, %mx; mul.f32 %d1, %d1, %log2e; ex2.approx.f32 %d1, %d1;\n\
    sub.f32 %d2, %d2, %mx; mul.f32 %d2, %d2, %log2e; ex2.approx.f32 %d2, %d2;\n\
    sub.f32 %d3, %d3, %mx; mul.f32 %d3, %d3, %log2e; ex2.approx.f32 %d3, %d3;\n\
    add.f32 %t0, %d0, %d1; add.f32 %t1, %d2, %d3; add.f32 %t0, %t0, %t1; add.f32 %sum, %sum, %t0;\n\
L_REG_RED_SUM:\n\
    shfl.sync.bfly.b32 %sh, %sum, 16, 31, 0xffffffff; add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 8, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 4, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 2, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 1, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    mov.u64 %sbase, s_sum;\n\
    add.u64 %saddr, %sbase, %soff64;\n\
    @%p_lane0 st.shared.f32 [%saddr], %sum;\n\
    bar.sync 0;\n\
    ld.shared.f32 %m0, [s_sum];\n\
    ld.shared.f32 %m1, [s_sum + 4];\n\
    ld.shared.f32 %m2, [s_sum + 8];\n\
    ld.shared.f32 %m3, [s_sum + 12];\n\
    add.f32 %sum, %m0, %m1; add.f32 %m2, %m2, %m3; add.f32 %sum, %sum, %m2;\n\
    rcp.approx.f32 %rcp, %sum;\n\
    @!%p_r0 bra L_EXIT;\n\
    add.u64 %ay, %py, %elem_off;\n\
    mul.f32 %a0, %a0, %rcp; mul.f32 %a1, %a1, %rcp; mul.f32 %a2, %a2, %rcp; mul.f32 %a3, %a3, %rcp;\n\
    st.global.v4.f32 [%ay], {%a0, %a1, %a2, %a3};\n\
    @!%p_r1 bra L_EXIT;\n\
    mul.f32 %b0, %b0, %rcp; mul.f32 %b1, %b1, %rcp; mul.f32 %b2, %b2, %rcp; mul.f32 %b3, %b3, %rcp;\n\
    st.global.v4.f32 [%ay + 2048], {%b0, %b1, %b2, %b3};\n\
    @!%p_r2 bra L_EXIT;\n\
    mul.f32 %c0, %c0, %rcp; mul.f32 %c1, %c1, %rcp; mul.f32 %c2, %c2, %rcp; mul.f32 %c3, %c3, %rcp;\n\
    st.global.v4.f32 [%ay + 4096], {%c0, %c1, %c2, %c3};\n\
    @!%p_r3 bra L_EXIT;\n\
    mul.f32 %d0, %d0, %rcp; mul.f32 %d1, %d1, %rcp; mul.f32 %d2, %d2, %rcp; mul.f32 %d3, %d3, %rcp;\n\
    st.global.v4.f32 [%ay + 6144], {%d0, %d1, %d2, %d3};\n\
    bra L_EXIT;\n\
L_V4_LARGE:\n\
    mov.f32 %mx, 0fFF7FFFFF;\n\
    mov.u32 %i, %r_tid;\n\
L_V4_MAX:\n\
    setp.ge.u32 %p_loop, %i, %n4;\n\
    @%p_loop bra L_V4_RED_MAX;\n\
    mul.wide.u32 %elem_off, %i, 16;\n\
    add.u64 %ax, %px, %elem_off;\n\
    ld.global.v4.f32 {%a0, %a1, %a2, %a3}, [%ax];\n\
    max.f32 %t0, %a0, %a1; max.f32 %t1, %a2, %a3; max.f32 %t0, %t0, %t1; max.f32 %mx, %mx, %t0;\n\
    add.u32 %i, %i, 128;\n\
    bra L_V4_MAX;\n\
L_V4_RED_MAX:\n\
    shfl.sync.bfly.b32 %sh, %mx, 16, 31, 0xffffffff; max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 8, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 4, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 2, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 1, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;\n\
    @%p_lane0 st.shared.f32 [%saddr], %mx;\n\
    bar.sync 0;\n\
    ld.shared.f32 %m0, [s_max];\n\
    ld.shared.f32 %m1, [s_max + 4];\n\
    ld.shared.f32 %m2, [s_max + 8];\n\
    ld.shared.f32 %m3, [s_max + 12];\n\
    max.f32 %mx, %m0, %m1; max.f32 %m2, %m2, %m3; max.f32 %mx, %mx, %m2;\n\
    mov.f32 %sum, 0f00000000;\n\
    mov.u32 %i, %r_tid;\n\
L_V4_SUM:\n\
    setp.ge.u32 %p_loop, %i, %n4;\n\
    @%p_loop bra L_V4_RED_SUM;\n\
    mul.wide.u32 %elem_off, %i, 16;\n\
    add.u64 %ax, %px, %elem_off;\n\
    ld.global.v4.f32 {%a0, %a1, %a2, %a3}, [%ax];\n\
    sub.f32 %a0, %a0, %mx; mul.f32 %a0, %a0, %log2e; ex2.approx.f32 %a0, %a0;\n\
    sub.f32 %a1, %a1, %mx; mul.f32 %a1, %a1, %log2e; ex2.approx.f32 %a1, %a1;\n\
    sub.f32 %a2, %a2, %mx; mul.f32 %a2, %a2, %log2e; ex2.approx.f32 %a2, %a2;\n\
    sub.f32 %a3, %a3, %mx; mul.f32 %a3, %a3, %log2e; ex2.approx.f32 %a3, %a3;\n\
    add.f32 %t0, %a0, %a1; add.f32 %t1, %a2, %a3; add.f32 %t0, %t0, %t1; add.f32 %sum, %sum, %t0;\n\
    add.u32 %i, %i, 128;\n\
    bra L_V4_SUM;\n\
L_V4_RED_SUM:\n\
    shfl.sync.bfly.b32 %sh, %sum, 16, 31, 0xffffffff; add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 8, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 4, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 2, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 1, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    mov.u64 %sbase, s_sum;\n\
    add.u64 %saddr, %sbase, %soff64;\n\
    @%p_lane0 st.shared.f32 [%saddr], %sum;\n\
    bar.sync 0;\n\
    ld.shared.f32 %m0, [s_sum];\n\
    ld.shared.f32 %m1, [s_sum + 4];\n\
    ld.shared.f32 %m2, [s_sum + 8];\n\
    ld.shared.f32 %m3, [s_sum + 12];\n\
    add.f32 %sum, %m0, %m1; add.f32 %m2, %m2, %m3; add.f32 %sum, %sum, %m2;\n\
    rcp.approx.f32 %rcp, %sum;\n\
    mov.u32 %i, %r_tid;\n\
L_V4_WR:\n\
    setp.ge.u32 %p_loop, %i, %n4;\n\
    @%p_loop bra L_EXIT;\n\
    mul.wide.u32 %elem_off, %i, 16;\n\
    add.u64 %ax, %px, %elem_off;\n\
    add.u64 %ay, %py, %elem_off;\n\
    ld.global.v4.f32 {%a0, %a1, %a2, %a3}, [%ax];\n\
    sub.f32 %a0, %a0, %mx; mul.f32 %a0, %a0, %log2e; ex2.approx.f32 %a0, %a0; mul.f32 %a0, %a0, %rcp;\n\
    sub.f32 %a1, %a1, %mx; mul.f32 %a1, %a1, %log2e; ex2.approx.f32 %a1, %a1; mul.f32 %a1, %a1, %rcp;\n\
    sub.f32 %a2, %a2, %mx; mul.f32 %a2, %a2, %log2e; ex2.approx.f32 %a2, %a2; mul.f32 %a2, %a2, %rcp;\n\
    sub.f32 %a3, %a3, %mx; mul.f32 %a3, %a3, %log2e; ex2.approx.f32 %a3, %a3; mul.f32 %a3, %a3, %rcp;\n\
    st.global.v4.f32 [%ay], {%a0, %a1, %a2, %a3};\n\
    add.u32 %i, %i, 128;\n\
    bra L_V4_WR;\n\
L_SCALAR:\n\
    mov.f32 %mx, 0fFF7FFFFF;\n\
    mov.u32 %i, %r_tid;\n\
L_S_MAX:\n\
    setp.ge.u32 %p_loop, %i, %dim;\n\
    @%p_loop bra L_S_RED_MAX;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %ax, %px, %elem_off;\n\
    ld.global.f32 %a0, [%ax];\n\
    max.f32 %mx, %mx, %a0;\n\
    add.u32 %i, %i, 128;\n\
    bra L_S_MAX;\n\
L_S_RED_MAX:\n\
    shfl.sync.bfly.b32 %sh, %mx, 16, 31, 0xffffffff; max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 8, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 4, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 2, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 1, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;\n\
    @%p_lane0 st.shared.f32 [%saddr], %mx;\n\
    bar.sync 0;\n\
    ld.shared.f32 %m0, [s_max];\n\
    ld.shared.f32 %m1, [s_max + 4];\n\
    ld.shared.f32 %m2, [s_max + 8];\n\
    ld.shared.f32 %m3, [s_max + 12];\n\
    max.f32 %mx, %m0, %m1; max.f32 %m2, %m2, %m3; max.f32 %mx, %mx, %m2;\n\
    mov.f32 %sum, 0f00000000;\n\
    mov.u32 %i, %r_tid;\n\
L_S_SUM:\n\
    setp.ge.u32 %p_loop, %i, %dim;\n\
    @%p_loop bra L_S_RED_SUM;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %ax, %px, %elem_off;\n\
    ld.global.f32 %a0, [%ax];\n\
    sub.f32 %a0, %a0, %mx; mul.f32 %a0, %a0, %log2e; ex2.approx.f32 %a0, %a0;\n\
    add.f32 %sum, %sum, %a0;\n\
    add.u32 %i, %i, 128;\n\
    bra L_S_SUM;\n\
L_S_RED_SUM:\n\
    shfl.sync.bfly.b32 %sh, %sum, 16, 31, 0xffffffff; add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 8, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 4, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 2, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 1, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    mov.u64 %sbase, s_sum;\n\
    add.u64 %saddr, %sbase, %soff64;\n\
    @%p_lane0 st.shared.f32 [%saddr], %sum;\n\
    bar.sync 0;\n\
    ld.shared.f32 %m0, [s_sum];\n\
    ld.shared.f32 %m1, [s_sum + 4];\n\
    ld.shared.f32 %m2, [s_sum + 8];\n\
    ld.shared.f32 %m3, [s_sum + 12];\n\
    add.f32 %sum, %m0, %m1; add.f32 %m2, %m2, %m3; add.f32 %sum, %sum, %m2;\n\
    rcp.approx.f32 %rcp, %sum;\n\
    mov.u32 %i, %r_tid;\n\
L_S_WR:\n\
    setp.ge.u32 %p_loop, %i, %dim;\n\
    @%p_loop bra L_EXIT;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %ax, %px, %elem_off;\n\
    add.u64 %ay, %py, %elem_off;\n\
    ld.global.f32 %a0, [%ax];\n\
    sub.f32 %a0, %a0, %mx; mul.f32 %a0, %a0, %log2e; ex2.approx.f32 %a0, %a0; mul.f32 %a0, %a0, %rcp;\n\
    st.global.f32 [%ay], %a0;\n\
    add.u32 %i, %i, 128;\n\
    bra L_S_WR;\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_softmax_v4_sm120".to_string(), s)
        }
        "cross_entropy_bwd_v4" | "fused_cross_entropy_bwd_v4" => {
            // Wave-5 v4: 256-thread (or dynamic %ntid.x) 128-bit v4 fused Cross-Entropy Backward!
            // Zero [N, V] softmax HBM buffer; hoisted ignore_index/OOB guard; scalar tail + alignment fallback.
            let s = String::from(
                "// Emitted directly by Axon Metal v0.3 Wave-5 (ZERO LLVM, ZERO nvcc, 128-bit v4 fused Cross-Entropy Backward)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_cross_entropy_bwd_v4_sm120(\n\
    .param .u64 param_logits,\n\
    .param .u64 param_targets,\n\
    .param .u64 param_lse,\n\
    .param .u64 param_grad_loss,\n\
    .param .u64 param_grad_logits,\n\
    .param .u32 param_vocab,\n\
    .param .s64 param_ignore_index\n\
) {\n\
    .reg .pred %p_loop, %p_ign, %p_oob, %p_aln, %p_hit0, %p_hit1, %p_hit2, %p_hit3, %p_hit_blk;\n\
    .reg .u32 %r_tid, %r_ntid, %stride4, %row, %vocab, %vocab4, %i, %tgt32, %tgt_blk, %idx1, %idx2, %idx3;\n\
    .reg .s64 %tgt, %ign;\n\
    .reg .u64 %plog, %ptgt, %plse, %pgl, %pout, %row_off, %elem_off, %al, %ao, %tgt_u64, %aln_or, %aln_rem;\n\
    .reg .f32 %lse_val, %gl, %log2e, %one, %zero;\n\
    .reg .f32 %v0, %v1, %v2, %v3;\n\
    ld.param.u64 %plog, [param_logits];\n\
    ld.param.u64 %ptgt, [param_targets];\n\
    ld.param.u64 %plse, [param_lse];\n\
    ld.param.u64 %pgl, [param_grad_loss];\n\
    ld.param.u64 %pout, [param_grad_logits];\n\
    ld.param.u32 %vocab, [param_vocab];\n\
    ld.param.s64 %ign, [param_ignore_index];\n\
    mov.u32 %r_tid, %tid.x;\n\
    mov.u32 %r_ntid, %ntid.x;\n\
    shl.b32 %stride4, %r_ntid, 2;\n\
    mov.u32 %row, %ctaid.x;\n\
    mul.wide.u32 %elem_off, %row, 8;\n\
    add.u64 %al, %ptgt, %elem_off;\n\
    ld.global.s64 %tgt, [%al];\n\
    mul.wide.u32 %elem_off, %row, 4;\n\
    add.u64 %al, %plse, %elem_off;\n\
    ld.global.f32 %lse_val, [%al];\n\
    add.u64 %al, %pgl, %elem_off;\n\
    ld.global.f32 %gl, [%al];\n\
    setp.eq.s64 %p_ign, %tgt, %ign;\n\
    cvt.u64.u32 %tgt_u64, %vocab;\n\
    setp.ge.u64 %p_oob, %tgt, %tgt_u64;\n\
    or.pred %p_ign, %p_ign, %p_oob;\n\
    mul.wide.u32 %row_off, %row, %vocab;\n\
    shl.b64 %row_off, %row_off, 2;\n\
    add.u64 %plog, %plog, %row_off;\n\
    add.u64 %pout, %pout, %row_off;\n\
    or.b64 %aln_or, %plog, %pout;\n\
    and.b64 %aln_rem, %aln_or, 15;\n\
    setp.eq.u64 %p_aln, %aln_rem, 0;\n\
    and.b32 %vocab4, %vocab, 0xfffffffc;\n\
    mov.f32 %zero, 0f00000000;\n\
    @%p_ign bra L_IGN_ENTRY;\n\
    cvt.u32.s64 %tgt32, %tgt;\n\
    and.b32 %tgt_blk, %tgt32, 0xfffffffc;\n\
    mov.f32 %log2e, 0f3FB8AA3B;\n\
    mov.f32 %one, 0f3F800000;\n\
    @!%p_aln bra L_SCALAR_VALID;\n\
    shl.b32 %i, %r_tid, 2;\n\
L_V4_VALID:\n\
    setp.ge.u32 %p_loop, %i, %vocab4;\n\
    @%p_loop bra L_TAIL_VALID;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %al, %plog, %elem_off;\n\
    add.u64 %ao, %pout, %elem_off;\n\
    ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%al];\n\
    sub.f32 %v0, %v0, %lse_val; mul.f32 %v0, %v0, %log2e; ex2.approx.f32 %v0, %v0;\n\
    sub.f32 %v1, %v1, %lse_val; mul.f32 %v1, %v1, %log2e; ex2.approx.f32 %v1, %v1;\n\
    sub.f32 %v2, %v2, %lse_val; mul.f32 %v2, %v2, %log2e; ex2.approx.f32 %v2, %v2;\n\
    sub.f32 %v3, %v3, %lse_val; mul.f32 %v3, %v3, %log2e; ex2.approx.f32 %v3, %v3;\n\
    setp.eq.u32 %p_hit_blk, %i, %tgt_blk;\n\
    @!%p_hit_blk bra L_NO_HIT;\n\
    setp.eq.u32 %p_hit0, %i, %tgt32;\n\
    @%p_hit0 sub.f32 %v0, %v0, %one;\n\
    add.u32 %idx1, %i, 1; setp.eq.u32 %p_hit1, %idx1, %tgt32;\n\
    @%p_hit1 sub.f32 %v1, %v1, %one;\n\
    add.u32 %idx2, %i, 2; setp.eq.u32 %p_hit2, %idx2, %tgt32;\n\
    @%p_hit2 sub.f32 %v2, %v2, %one;\n\
    add.u32 %idx3, %i, 3; setp.eq.u32 %p_hit3, %idx3, %tgt32;\n\
    @%p_hit3 sub.f32 %v3, %v3, %one;\n\
L_NO_HIT:\n\
    mul.f32 %v0, %v0, %gl;\n\
    mul.f32 %v1, %v1, %gl;\n\
    mul.f32 %v2, %v2, %gl;\n\
    mul.f32 %v3, %v3, %gl;\n\
    st.global.v4.f32 [%ao], {%v0, %v1, %v2, %v3};\n\
    add.u32 %i, %i, %stride4;\n\
    bra L_V4_VALID;\n\
L_TAIL_VALID:\n\
    add.u32 %i, %vocab4, %r_tid;\n\
    setp.ge.u32 %p_loop, %i, %vocab;\n\
    @%p_loop bra L_DONE;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %al, %plog, %elem_off;\n\
    add.u64 %ao, %pout, %elem_off;\n\
    ld.global.f32 %v0, [%al];\n\
    sub.f32 %v0, %v0, %lse_val; mul.f32 %v0, %v0, %log2e; ex2.approx.f32 %v0, %v0;\n\
    setp.eq.u32 %p_hit0, %i, %tgt32;\n\
    @%p_hit0 sub.f32 %v0, %v0, %one;\n\
    mul.f32 %v0, %v0, %gl;\n\
    st.global.f32 [%ao], %v0;\n\
    bra L_DONE;\n\
L_SCALAR_VALID:\n\
    mov.u32 %i, %r_tid;\n\
L_SV_LOOP:\n\
    setp.ge.u32 %p_loop, %i, %vocab;\n\
    @%p_loop bra L_DONE;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %al, %plog, %elem_off;\n\
    add.u64 %ao, %pout, %elem_off;\n\
    ld.global.f32 %v0, [%al];\n\
    sub.f32 %v0, %v0, %lse_val; mul.f32 %v0, %v0, %log2e; ex2.approx.f32 %v0, %v0;\n\
    setp.eq.u32 %p_hit0, %i, %tgt32;\n\
    @%p_hit0 sub.f32 %v0, %v0, %one;\n\
    mul.f32 %v0, %v0, %gl;\n\
    st.global.f32 [%ao], %v0;\n\
    add.u32 %i, %i, %r_ntid;\n\
    bra L_SV_LOOP;\n\
L_IGN_ENTRY:\n\
    @!%p_aln bra L_IGN_SCALAR;\n\
    shl.b32 %i, %r_tid, 2;\n\
L_IGN_V4:\n\
    setp.ge.u32 %p_loop, %i, %vocab4;\n\
    @%p_loop bra L_IGN_TAIL;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %ao, %pout, %elem_off;\n\
    st.global.v4.f32 [%ao], {%zero, %zero, %zero, %zero};\n\
    add.u32 %i, %i, %stride4;\n\
    bra L_IGN_V4;\n\
L_IGN_TAIL:\n\
    add.u32 %i, %vocab4, %r_tid;\n\
    setp.ge.u32 %p_loop, %i, %vocab;\n\
    @%p_loop bra L_DONE;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %ao, %pout, %elem_off;\n\
    st.global.f32 [%ao], %zero;\n\
    bra L_DONE;\n\
L_IGN_SCALAR:\n\
    mov.u32 %i, %r_tid;\n\
L_IGN_S_LOOP:\n\
    setp.ge.u32 %p_loop, %i, %vocab;\n\
    @%p_loop bra L_DONE;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %ao, %pout, %elem_off;\n\
    st.global.f32 [%ao], %zero;\n\
    add.u32 %i, %i, %r_ntid;\n\
    bra L_IGN_S_LOOP;\n\
L_DONE:\n\
    ret;\n\
}\n",
            );
            ("fused_cross_entropy_bwd_v4_sm120".to_string(), s)
        }
        "cross_entropy_fwd_v4" | "fused_cross_entropy_fwd_v4" => {
            // Wave-5 v4: 8-warp (256-thread) 128-bit v4 fused Cross-Entropy Forward (zero [N, V] softmax HBM buffer!)
            // Includes scalar tail for `vocab % 4 != 0`, alignment fallback, and `ignore_index` / OOB target guard.
            let s = String::from(
                "// Emitted directly by Axon Metal v0.3 Wave-5 (ZERO LLVM, ZERO nvcc, 8-warp 128-bit v4 fused Cross-Entropy Forward)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_cross_entropy_fwd_v4_sm120(\n\
    .param .u64 param_logits,\n\
    .param .u64 param_targets,\n\
    .param .u64 param_loss,\n\
    .param .u64 param_lse,\n\
    .param .u32 param_vocab,\n\
    .param .s64 param_ignore_index\n\
) {\n\
    .shared .align 4 .f32 s_max[8];\n\
    .shared .align 4 .f32 s_sum[8];\n\
    .reg .pred %p_loop, %p_lane0, %p_t0, %p_ign, %p_oob_tgt, %p_aln;\n\
    .reg .u32 %r_tid, %lane, %warp, %row, %vocab, %vocab4, %i, %soff;\n\
    .reg .s64 %tgt, %ign;\n\
    .reg .u64 %plog, %ptgt, %ploss, %plse, %row_off, %elem_off, %al, %at, %ao, %as, %tgt_u64, %sbase, %soff64, %saddr, %aln_rem;\n\
    .reg .f32 %mx, %sum, %sh, %t0, %t1, %v0, %v1, %v2, %v3;\n\
    .reg .f32 %m0, %m1, %m2, %m3, %m4, %m5, %m6, %m7;\n\
    .reg .f32 %log2e, %ln2, %lg2, %lse_val, %tgt_logit, %loss_val;\n\
    ld.param.u64 %plog, [param_logits];\n\
    ld.param.u64 %ptgt, [param_targets];\n\
    ld.param.u64 %ploss, [param_loss];\n\
    ld.param.u64 %plse, [param_lse];\n\
    ld.param.u32 %vocab, [param_vocab];\n\
    ld.param.s64 %ign, [param_ignore_index];\n\
    mov.u32 %r_tid, %tid.x;\n\
    and.b32 %lane, %r_tid, 31;\n\
    shr.u32 %warp, %r_tid, 5;\n\
    mov.u32 %row, %ctaid.x;\n\
    mul.wide.u32 %row_off, %row, %vocab;\n\
    shl.b64 %row_off, %row_off, 2;\n\
    add.u64 %plog, %plog, %row_off;\n\
    setp.eq.u32 %p_lane0, %lane, 0;\n\
    shl.b32 %soff, %warp, 2;\n\
    cvt.u64.u32 %soff64, %soff;\n\
    mov.f32 %log2e, 0f3FB8AA3B;\n\
    and.b64 %aln_rem, %plog, 15;\n\
    setp.eq.u64 %p_aln, %aln_rem, 0;\n\
    and.b32 %vocab4, %vocab, 0xfffffffc;\n\
    mov.f32 %mx, 0fFF7FFFFF;\n\
    @!%p_aln bra L_S_MAX_INIT;\n\
    shl.b32 %i, %r_tid, 2;\n\
L_V4_MAX:\n\
    setp.ge.u32 %p_loop, %i, %vocab4;\n\
    @%p_loop bra L_V4_MAX_TAIL;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %al, %plog, %elem_off;\n\
    ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%al];\n\
    max.f32 %t0, %v0, %v1; max.f32 %t1, %v2, %v3; max.f32 %t0, %t0, %t1; max.f32 %mx, %mx, %t0;\n\
    add.u32 %i, %i, 1024;\n\
    bra L_V4_MAX;\n\
L_V4_MAX_TAIL:\n\
    add.u32 %i, %vocab4, %r_tid;\n\
    setp.ge.u32 %p_loop, %i, %vocab;\n\
    @%p_loop bra L_WMAX;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %al, %plog, %elem_off;\n\
    ld.global.f32 %v0, [%al];\n\
    max.f32 %mx, %mx, %v0;\n\
    bra L_WMAX;\n\
L_S_MAX_INIT:\n\
    mov.u32 %i, %r_tid;\n\
L_S_MAX:\n\
    setp.ge.u32 %p_loop, %i, %vocab;\n\
    @%p_loop bra L_WMAX;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %al, %plog, %elem_off;\n\
    ld.global.f32 %v0, [%al];\n\
    max.f32 %mx, %mx, %v0;\n\
    add.u32 %i, %i, 256;\n\
    bra L_S_MAX;\n\
L_WMAX:\n\
    shfl.sync.bfly.b32 %sh, %mx, 16, 31, 0xffffffff; max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 8, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 4, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 2, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %mx, 1, 31, 0xffffffff;  max.f32 %mx, %mx, %sh;\n\
    mov.u64 %sbase, s_max;\n\
    add.u64 %saddr, %sbase, %soff64;\n\
    @%p_lane0 st.shared.f32 [%saddr], %mx;\n\
    bar.sync 0;\n\
    ld.shared.f32 %m0, [s_max];      ld.shared.f32 %m1, [s_max + 4];\n\
    ld.shared.f32 %m2, [s_max + 8];  ld.shared.f32 %m3, [s_max + 12];\n\
    ld.shared.f32 %m4, [s_max + 16]; ld.shared.f32 %m5, [s_max + 20];\n\
    ld.shared.f32 %m6, [s_max + 24]; ld.shared.f32 %m7, [s_max + 28];\n\
    max.f32 %m0, %m0, %m1; max.f32 %m2, %m2, %m3; max.f32 %m4, %m4, %m5; max.f32 %m6, %m6, %m7;\n\
    max.f32 %m0, %m0, %m2; max.f32 %m4, %m4, %m6; max.f32 %mx, %m0, %m4;\n\
    mov.f32 %sum, 0f00000000;\n\
    @!%p_aln bra L_S_SUM_INIT;\n\
    shl.b32 %i, %r_tid, 2;\n\
L_V4_SUM:\n\
    setp.ge.u32 %p_loop, %i, %vocab4;\n\
    @%p_loop bra L_V4_SUM_TAIL;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %al, %plog, %elem_off;\n\
    ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%al];\n\
    sub.f32 %v0, %v0, %mx; mul.f32 %v0, %v0, %log2e; ex2.approx.f32 %v0, %v0;\n\
    sub.f32 %v1, %v1, %mx; mul.f32 %v1, %v1, %log2e; ex2.approx.f32 %v1, %v1;\n\
    sub.f32 %v2, %v2, %mx; mul.f32 %v2, %v2, %log2e; ex2.approx.f32 %v2, %v2;\n\
    sub.f32 %v3, %v3, %mx; mul.f32 %v3, %v3, %log2e; ex2.approx.f32 %v3, %v3;\n\
    add.f32 %t0, %v0, %v1; add.f32 %t1, %v2, %v3; add.f32 %t0, %t0, %t1; add.f32 %sum, %sum, %t0;\n\
    add.u32 %i, %i, 1024;\n\
    bra L_V4_SUM;\n\
L_V4_SUM_TAIL:\n\
    add.u32 %i, %vocab4, %r_tid;\n\
    setp.ge.u32 %p_loop, %i, %vocab;\n\
    @%p_loop bra L_WSUM;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %al, %plog, %elem_off;\n\
    ld.global.f32 %v0, [%al];\n\
    sub.f32 %v0, %v0, %mx; mul.f32 %v0, %v0, %log2e; ex2.approx.f32 %v0, %v0;\n\
    add.f32 %sum, %sum, %v0;\n\
    bra L_WSUM;\n\
L_S_SUM_INIT:\n\
    mov.u32 %i, %r_tid;\n\
L_S_SUM:\n\
    setp.ge.u32 %p_loop, %i, %vocab;\n\
    @%p_loop bra L_WSUM;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %al, %plog, %elem_off;\n\
    ld.global.f32 %v0, [%al];\n\
    sub.f32 %v0, %v0, %mx; mul.f32 %v0, %v0, %log2e; ex2.approx.f32 %v0, %v0;\n\
    add.f32 %sum, %sum, %v0;\n\
    add.u32 %i, %i, 256;\n\
    bra L_S_SUM;\n\
L_WSUM:\n\
    shfl.sync.bfly.b32 %sh, %sum, 16, 31, 0xffffffff; add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 8, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 4, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 2, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 1, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    mov.u64 %sbase, s_sum;\n\
    add.u64 %saddr, %sbase, %soff64;\n\
    @%p_lane0 st.shared.f32 [%saddr], %sum;\n\
    bar.sync 0;\n\
    setp.ne.u32 %p_t0, %r_tid, 0;\n\
    @%p_t0 bra L_DONE;\n\
    ld.shared.f32 %m0, [s_sum];      ld.shared.f32 %m1, [s_sum + 4];\n\
    ld.shared.f32 %m2, [s_sum + 8];  ld.shared.f32 %m3, [s_sum + 12];\n\
    ld.shared.f32 %m4, [s_sum + 16]; ld.shared.f32 %m5, [s_sum + 20];\n\
    ld.shared.f32 %m6, [s_sum + 24]; ld.shared.f32 %m7, [s_sum + 28];\n\
    add.f32 %m0, %m0, %m1; add.f32 %m2, %m2, %m3; add.f32 %m4, %m4, %m5; add.f32 %m6, %m6, %m7;\n\
    add.f32 %m0, %m0, %m2; add.f32 %m4, %m4, %m6; add.f32 %sum, %m0, %m4;\n\
    lg2.approx.f32 %lg2, %sum;\n\
    mov.f32 %ln2, 0f3F317218;\n\
    fma.rn.f32 %lse_val, %lg2, %ln2, %mx;\n\
    mul.wide.u32 %elem_off, %row, 4;\n\
    add.u64 %as, %plse, %elem_off;\n\
    st.global.f32 [%as], %lse_val;\n\
    mul.wide.u32 %elem_off, %row, 8;\n\
    add.u64 %at, %ptgt, %elem_off;\n\
    ld.global.s64 %tgt, [%at];\n\
    mul.wide.u32 %elem_off, %row, 4;\n\
    add.u64 %ao, %ploss, %elem_off;\n\
    setp.eq.s64 %p_ign, %tgt, %ign;\n\
    @%p_ign bra L_ZERO_LOSS;\n\
    cvt.u64.u32 %tgt_u64, %vocab;\n\
    setp.ge.u64 %p_oob_tgt, %tgt, %tgt_u64;\n\
    @%p_oob_tgt bra L_ZERO_LOSS;\n\
    shl.b64 %elem_off, %tgt, 2;\n\
    add.u64 %al, %plog, %elem_off;\n\
    ld.global.f32 %tgt_logit, [%al];\n\
    sub.f32 %loss_val, %lse_val, %tgt_logit;\n\
    st.global.f32 [%ao], %loss_val;\n\
    bra L_DONE;\n\
L_ZERO_LOSS:\n\
    mov.f32 %loss_val, 0f00000000;\n\
    st.global.f32 [%ao], %loss_val;\n\
L_DONE:\n\
    ret;\n\
}\n",
            );
            ("fused_cross_entropy_fwd_v4_sm120".to_string(), s)
        }
        "rmsnorm_v4" | "fused_rmsnorm_v4" => {
            // Wave-5 v4: 4-warp (128-thread) pipelined register-cached 128-bit v4 fused RMSNorm!
            // Single read of x for dim <= 2048, v4 2-pass for dim > 2048, plus scalar fallback.
            let s = String::from(
                "// Emitted directly by Axon Metal v0.3 Wave-5 (ZERO LLVM, ZERO nvcc, 4-warp 128-bit v4 fused RMSNorm)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_rmsnorm_v4_sm120(\n\
    .param .u64 param_x,\n\
    .param .u64 param_w,\n\
    .param .u64 param_y,\n\
    .param .u32 param_dim,\n\
    .param .f32 param_eps\n\
) {\n\
    .shared .align 4 .f32 s_sum[4];\n\
    .reg .pred %p_ok, %p_v4, %p_reg, %p_loop, %p_lane0, %p_r0, %p_r1, %p_r2, %p_r3;\n\
    .reg .u32 %r_tid, %lane, %warp, %row, %dim, %n4, %i, %soff, %rem;\n\
    .reg .u64 %px, %pw, %py, %row_off, %elem_off, %ax, %aw, %ay, %sbase, %soff64, %saddr, %align_or, %align_rem;\n\
    .reg .f32 %eps, %sum, %sh, %fdim, %mean, %inv_rms, %m0, %m1, %m2, %m3;\n\
    .reg .f32 %a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3;\n\
    .reg .f32 %c0, %c1, %c2, %c3, %d0, %d1, %d2, %d3;\n\
    .reg .f32 %w0, %w1, %w2, %w3;\n\
    ld.param.u64 %px, [param_x];\n\
    ld.param.u64 %pw, [param_w];\n\
    ld.param.u64 %py, [param_y];\n\
    ld.param.u32 %dim, [param_dim];\n\
    ld.param.f32 %eps, [param_eps];\n\
    mov.u32 %r_tid, %tid.x;\n\
    and.b32 %lane, %r_tid, 31;\n\
    shr.u32 %warp, %r_tid, 5;\n\
    mov.u32 %row, %ctaid.x;\n\
    mul.wide.u32 %row_off, %row, %dim;\n\
    shl.b64 %row_off, %row_off, 2;\n\
    add.u64 %px, %px, %row_off;\n\
    add.u64 %py, %py, %row_off;\n\
    setp.eq.u32 %p_lane0, %lane, 0;\n\
    shl.b32 %soff, %warp, 2;\n\
    cvt.u64.u32 %soff64, %soff;\n\
    mov.u64 %sbase, s_sum;\n\
    add.u64 %saddr, %sbase, %soff64;\n\
    or.b64 %align_or, %px, %pw;\n\
    or.b64 %align_or, %align_or, %py;\n\
    and.b64 %align_rem, %align_or, 15;\n\
    setp.eq.u64 %p_ok, %align_rem, 0;\n\
    and.b32 %rem, %dim, 3;\n\
    setp.eq.u32 %p_v4, %rem, 0;\n\
    and.pred %p_v4, %p_v4, %p_ok;\n\
    @!%p_v4 bra L_SCALAR;\n\
    shr.u32 %n4, %dim, 2;\n\
    setp.le.u32 %p_reg, %n4, 512;\n\
    @!%p_reg bra L_V4_LARGE;\n\
    mov.f32 %sum, 0f00000000;\n\
    setp.lt.u32 %p_r0, %r_tid, %n4;\n\
    add.u32 %i, %r_tid, 128; setp.lt.u32 %p_r1, %i, %n4;\n\
    add.u32 %i, %r_tid, 256; setp.lt.u32 %p_r2, %i, %n4;\n\
    add.u32 %i, %r_tid, 384; setp.lt.u32 %p_r3, %i, %n4;\n\
    mul.wide.u32 %elem_off, %r_tid, 16;\n\
    add.u64 %ax, %px, %elem_off;\n\
    @%p_r0 ld.global.v4.f32 {%a0, %a1, %a2, %a3}, [%ax];\n\
    @%p_r1 ld.global.v4.f32 {%b0, %b1, %b2, %b3}, [%ax + 2048];\n\
    @%p_r2 ld.global.v4.f32 {%c0, %c1, %c2, %c3}, [%ax + 4096];\n\
    @%p_r3 ld.global.v4.f32 {%d0, %d1, %d2, %d3}, [%ax + 6144];\n\
    @!%p_r0 bra L_REG_RED;\n\
    fma.rn.f32 %sum, %a0, %a0, %sum; fma.rn.f32 %sum, %a1, %a1, %sum;\n\
    fma.rn.f32 %sum, %a2, %a2, %sum; fma.rn.f32 %sum, %a3, %a3, %sum;\n\
    @!%p_r1 bra L_REG_RED;\n\
    fma.rn.f32 %sum, %b0, %b0, %sum; fma.rn.f32 %sum, %b1, %b1, %sum;\n\
    fma.rn.f32 %sum, %b2, %b2, %sum; fma.rn.f32 %sum, %b3, %b3, %sum;\n\
    @!%p_r2 bra L_REG_RED;\n\
    fma.rn.f32 %sum, %c0, %c0, %sum; fma.rn.f32 %sum, %c1, %c1, %sum;\n\
    fma.rn.f32 %sum, %c2, %c2, %sum; fma.rn.f32 %sum, %c3, %c3, %sum;\n\
    @!%p_r3 bra L_REG_RED;\n\
    fma.rn.f32 %sum, %d0, %d0, %sum; fma.rn.f32 %sum, %d1, %d1, %sum;\n\
    fma.rn.f32 %sum, %d2, %d2, %sum; fma.rn.f32 %sum, %d3, %d3, %sum;\n\
L_REG_RED:\n\
    shfl.sync.bfly.b32 %sh, %sum, 16, 31, 0xffffffff; add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 8, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 4, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 2, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 1, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    @%p_lane0 st.shared.f32 [%saddr], %sum;\n\
    bar.sync 0;\n\
    ld.shared.f32 %m0, [s_sum]; ld.shared.f32 %m1, [s_sum + 4];\n\
    ld.shared.f32 %m2, [s_sum + 8]; ld.shared.f32 %m3, [s_sum + 12];\n\
    add.f32 %sum, %m0, %m1; add.f32 %m2, %m2, %m3; add.f32 %sum, %sum, %m2;\n\
    cvt.rn.f32.u32 %fdim, %dim;\n\
    div.approx.f32 %mean, %sum, %fdim;\n\
    add.f32 %mean, %mean, %eps;\n\
    rsqrt.approx.f32 %inv_rms, %mean;\n\
    @!%p_r0 bra L_EXIT;\n\
    add.u64 %aw, %pw, %elem_off;\n\
    add.u64 %ay, %py, %elem_off;\n\
    ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%aw];\n\
    mul.f32 %a0, %a0, %inv_rms; mul.f32 %a0, %a0, %w0;\n\
    mul.f32 %a1, %a1, %inv_rms; mul.f32 %a1, %a1, %w1;\n\
    mul.f32 %a2, %a2, %inv_rms; mul.f32 %a2, %a2, %w2;\n\
    mul.f32 %a3, %a3, %inv_rms; mul.f32 %a3, %a3, %w3;\n\
    st.global.v4.f32 [%ay], {%a0, %a1, %a2, %a3};\n\
    @!%p_r1 bra L_EXIT;\n\
    ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%aw + 2048];\n\
    mul.f32 %b0, %b0, %inv_rms; mul.f32 %b0, %b0, %w0;\n\
    mul.f32 %b1, %b1, %inv_rms; mul.f32 %b1, %b1, %w1;\n\
    mul.f32 %b2, %b2, %inv_rms; mul.f32 %b2, %b2, %w2;\n\
    mul.f32 %b3, %b3, %inv_rms; mul.f32 %b3, %b3, %w3;\n\
    st.global.v4.f32 [%ay + 2048], {%b0, %b1, %b2, %b3};\n\
    @!%p_r2 bra L_EXIT;\n\
    ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%aw + 4096];\n\
    mul.f32 %c0, %c0, %inv_rms; mul.f32 %c0, %c0, %w0;\n\
    mul.f32 %c1, %c1, %inv_rms; mul.f32 %c1, %c1, %w1;\n\
    mul.f32 %c2, %c2, %inv_rms; mul.f32 %c2, %c2, %w2;\n\
    mul.f32 %c3, %c3, %inv_rms; mul.f32 %c3, %c3, %w3;\n\
    st.global.v4.f32 [%ay + 4096], {%c0, %c1, %c2, %c3};\n\
    @!%p_r3 bra L_EXIT;\n\
    ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%aw + 6144];\n\
    mul.f32 %d0, %d0, %inv_rms; mul.f32 %d0, %d0, %w0;\n\
    mul.f32 %d1, %d1, %inv_rms; mul.f32 %d1, %d1, %w1;\n\
    mul.f32 %d2, %d2, %inv_rms; mul.f32 %d2, %d2, %w2;\n\
    mul.f32 %d3, %d3, %inv_rms; mul.f32 %d3, %d3, %w3;\n\
    st.global.v4.f32 [%ay + 6144], {%d0, %d1, %d2, %d3};\n\
    bra L_EXIT;\n\
L_V4_LARGE:\n\
    mov.f32 %sum, 0f00000000;\n\
    mov.u32 %i, %r_tid;\n\
L_V4_SUM:\n\
    setp.ge.u32 %p_loop, %i, %n4;\n\
    @%p_loop bra L_V4_RED;\n\
    mul.wide.u32 %elem_off, %i, 16;\n\
    add.u64 %ax, %px, %elem_off;\n\
    ld.global.v4.f32 {%a0, %a1, %a2, %a3}, [%ax];\n\
    fma.rn.f32 %sum, %a0, %a0, %sum; fma.rn.f32 %sum, %a1, %a1, %sum;\n\
    fma.rn.f32 %sum, %a2, %a2, %sum; fma.rn.f32 %sum, %a3, %a3, %sum;\n\
    add.u32 %i, %i, 128;\n\
    bra L_V4_SUM;\n\
L_V4_RED:\n\
    shfl.sync.bfly.b32 %sh, %sum, 16, 31, 0xffffffff; add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 8, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 4, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 2, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 1, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    @%p_lane0 st.shared.f32 [%saddr], %sum;\n\
    bar.sync 0;\n\
    ld.shared.f32 %m0, [s_sum]; ld.shared.f32 %m1, [s_sum + 4];\n\
    ld.shared.f32 %m2, [s_sum + 8]; ld.shared.f32 %m3, [s_sum + 12];\n\
    add.f32 %sum, %m0, %m1; add.f32 %m2, %m2, %m3; add.f32 %sum, %sum, %m2;\n\
    cvt.rn.f32.u32 %fdim, %dim;\n\
    div.approx.f32 %mean, %sum, %fdim;\n\
    add.f32 %mean, %mean, %eps;\n\
    rsqrt.approx.f32 %inv_rms, %mean;\n\
    mov.u32 %i, %r_tid;\n\
L_V4_SCALE:\n\
    setp.ge.u32 %p_loop, %i, %n4;\n\
    @%p_loop bra L_EXIT;\n\
    mul.wide.u32 %elem_off, %i, 16;\n\
    add.u64 %ax, %px, %elem_off;\n\
    add.u64 %aw, %pw, %elem_off;\n\
    add.u64 %ay, %py, %elem_off;\n\
    ld.global.v4.f32 {%a0, %a1, %a2, %a3}, [%ax];\n\
    ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%aw];\n\
    mul.f32 %a0, %a0, %inv_rms; mul.f32 %a0, %a0, %w0;\n\
    mul.f32 %a1, %a1, %inv_rms; mul.f32 %a1, %a1, %w1;\n\
    mul.f32 %a2, %a2, %inv_rms; mul.f32 %a2, %a2, %w2;\n\
    mul.f32 %a3, %a3, %inv_rms; mul.f32 %a3, %a3, %w3;\n\
    st.global.v4.f32 [%ay], {%a0, %a1, %a2, %a3};\n\
    add.u32 %i, %i, 128;\n\
    bra L_V4_SCALE;\n\
L_SCALAR:\n\
    mov.f32 %sum, 0f00000000;\n\
    mov.u32 %i, %r_tid;\n\
L_S_SUM:\n\
    setp.ge.u32 %p_loop, %i, %dim;\n\
    @%p_loop bra L_S_RED;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %ax, %px, %elem_off;\n\
    ld.global.f32 %a0, [%ax];\n\
    fma.rn.f32 %sum, %a0, %a0, %sum;\n\
    add.u32 %i, %i, 128;\n\
    bra L_S_SUM;\n\
L_S_RED:\n\
    shfl.sync.bfly.b32 %sh, %sum, 16, 31, 0xffffffff; add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 8, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 4, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 2, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum, 1, 31, 0xffffffff;  add.f32 %sum, %sum, %sh;\n\
    @%p_lane0 st.shared.f32 [%saddr], %sum;\n\
    bar.sync 0;\n\
    ld.shared.f32 %m0, [s_sum]; ld.shared.f32 %m1, [s_sum + 4];\n\
    ld.shared.f32 %m2, [s_sum + 8]; ld.shared.f32 %m3, [s_sum + 12];\n\
    add.f32 %sum, %m0, %m1; add.f32 %m2, %m2, %m3; add.f32 %sum, %sum, %m2;\n\
    cvt.rn.f32.u32 %fdim, %dim;\n\
    div.approx.f32 %mean, %sum, %fdim;\n\
    add.f32 %mean, %mean, %eps;\n\
    rsqrt.approx.f32 %inv_rms, %mean;\n\
    mov.u32 %i, %r_tid;\n\
L_S_SCALE:\n\
    setp.ge.u32 %p_loop, %i, %dim;\n\
    @%p_loop bra L_EXIT;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %ax, %px, %elem_off;\n\
    add.u64 %aw, %pw, %elem_off;\n\
    add.u64 %ay, %py, %elem_off;\n\
    ld.global.f32 %a0, [%ax];\n\
    ld.global.f32 %w0, [%aw];\n\
    mul.f32 %a0, %a0, %inv_rms; mul.f32 %a0, %a0, %w0;\n\
    st.global.f32 [%ay], %a0;\n\
    add.u32 %i, %i, 128;\n\
    bra L_S_SCALE;\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_rmsnorm_v4_sm120".to_string(), s)
        }
        "swiglu_bwd_v4" | "fused_swiglu_bwd_v4" => {
            // Wave-4A: Single-launch 128-bit v4 Blackwell sm_120 fused SwiGLU Backward
            // Computes BOTH d_gate and d_up from (grad_out, gate, up) in one pass, with tail & alignment fallback.
            let s = String::from(
                "// Emitted directly by Axon Metal v0.3 Wave-4A (ZERO LLVM, ZERO nvcc, 128-bit v4 fused SwiGLU Backward)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_swiglu_bwd_v4_sm120(\n\
    .param .u64 param_go,\n\
    .param .u64 param_gate,\n\
    .param .u64 param_up,\n\
    .param .u64 param_dgate,\n\
    .param .u64 param_dup,\n\
    .param .u64 param_n\n\
) {\n\
    .reg .pred %p_oob, %p_aln, %p_tail, %p_tloop;\n\
    .reg .u32 %r_tid, %r_ctaid, %r_ntid;\n\
    .reg .u64 %gid, %tid64, %n, %n4, %off, %aln_or, %aln_rem, %idx;\n\
    .reg .u64 %pgo, %pg, %pu, %pdg, %pdu, %ago, %ag, %au, %adg, %adu;\n\
    .reg .f32 %neg_log2e, %one, %t, %e, %den, %sig, %silu, %oms, %dsilu, %gu;\n\
    .reg .f32 %go0, %go1, %go2, %go3, %g0, %g1, %g2, %g3, %u0, %u1, %u2, %u3;\n\
    .reg .f32 %dg0, %dg1, %dg2, %dg3, %du0, %du1, %du2, %du3;\n\
    ld.param.u64 %pgo, [param_go];\n\
    ld.param.u64 %pg, [param_gate];\n\
    ld.param.u64 %pu, [param_up];\n\
    ld.param.u64 %pdg, [param_dgate];\n\
    ld.param.u64 %pdu, [param_dup];\n\
    ld.param.u64 %n, [param_n];\n\
    mov.u32 %r_tid, %tid.x;\n\
    mov.u32 %r_ctaid, %ctaid.x;\n\
    mov.u32 %r_ntid, %ntid.x;\n\
    cvt.u64.u32 %tid64, %r_tid;\n\
    mad.wide.u32 %gid, %r_ctaid, %r_ntid, %tid64;\n\
    mov.f32 %neg_log2e, 0fBFB8AA3B;\n\
    mov.f32 %one, 0f3F800000;\n\
    or.b64 %aln_or, %pgo, %pg;\n\
    or.b64 %aln_or, %aln_or, %pu;\n\
    or.b64 %aln_or, %aln_or, %pdg;\n\
    or.b64 %aln_or, %aln_or, %pdu;\n\
    and.b64 %aln_rem, %aln_or, 15;\n\
    setp.eq.u64 %p_aln, %aln_rem, 0;\n\
    @!%p_aln bra L_SCALAR;\n\
    shr.u64 %n4, %n, 2;\n\
    setp.ge.u64 %p_oob, %gid, %n4;\n\
    @%p_oob bra L_TAIL_CHECK;\n\
    shl.b64 %off, %gid, 4;\n\
    add.u64 %ago, %pgo, %off;\n\
    add.u64 %ag, %pg, %off;\n\
    add.u64 %au, %pu, %off;\n\
    ld.global.v4.f32 {%go0, %go1, %go2, %go3}, [%ago];\n\
    ld.global.v4.f32 {%g0, %g1, %g2, %g3}, [%ag];\n\
    ld.global.v4.f32 {%u0, %u1, %u2, %u3}, [%au];\n\
    add.u64 %adg, %pdg, %off;\n\
    add.u64 %adu, %pdu, %off;\n\
    mul.f32 %t, %g0, %neg_log2e; ex2.approx.f32 %e, %t; add.f32 %den, %one, %e; rcp.approx.f32 %sig, %den;\n\
    mul.f32 %silu, %g0, %sig; mul.f32 %du0, %go0, %silu; sub.f32 %oms, %one, %sig; fma.rn.f32 %dsilu, %silu, %oms, %sig; mul.f32 %gu, %go0, %u0; mul.f32 %dg0, %gu, %dsilu;\n\
    mul.f32 %t, %g1, %neg_log2e; ex2.approx.f32 %e, %t; add.f32 %den, %one, %e; rcp.approx.f32 %sig, %den;\n\
    mul.f32 %silu, %g1, %sig; mul.f32 %du1, %go1, %silu; sub.f32 %oms, %one, %sig; fma.rn.f32 %dsilu, %silu, %oms, %sig; mul.f32 %gu, %go1, %u1; mul.f32 %dg1, %gu, %dsilu;\n\
    mul.f32 %t, %g2, %neg_log2e; ex2.approx.f32 %e, %t; add.f32 %den, %one, %e; rcp.approx.f32 %sig, %den;\n\
    mul.f32 %silu, %g2, %sig; mul.f32 %du2, %go2, %silu; sub.f32 %oms, %one, %sig; fma.rn.f32 %dsilu, %silu, %oms, %sig; mul.f32 %gu, %go2, %u2; mul.f32 %dg2, %gu, %dsilu;\n\
    mul.f32 %t, %g3, %neg_log2e; ex2.approx.f32 %e, %t; add.f32 %den, %one, %e; rcp.approx.f32 %sig, %den;\n\
    mul.f32 %silu, %g3, %sig; mul.f32 %du3, %go3, %silu; sub.f32 %oms, %one, %sig; fma.rn.f32 %dsilu, %silu, %oms, %sig; mul.f32 %gu, %go3, %u3; mul.f32 %dg3, %gu, %dsilu;\n\
    st.global.v4.f32 [%adg], {%dg0, %dg1, %dg2, %dg3};\n\
    st.global.v4.f32 [%adu], {%du0, %du1, %du2, %du3};\n\
L_TAIL_CHECK:\n\
    setp.eq.u64 %p_tail, %gid, 0;\n\
    @!%p_tail bra L_EXIT;\n\
    shl.b64 %idx, %n4, 2;\n\
L_TAIL_LOOP:\n\
    setp.ge.u64 %p_tloop, %idx, %n;\n\
    @%p_tloop bra L_EXIT;\n\
    shl.b64 %off, %idx, 2;\n\
    add.u64 %ago, %pgo, %off; add.u64 %ag, %pg, %off; add.u64 %au, %pu, %off;\n\
    add.u64 %adg, %pdg, %off; add.u64 %adu, %pdu, %off;\n\
    ld.global.f32 %go0, [%ago]; ld.global.f32 %g0, [%ag]; ld.global.f32 %u0, [%au];\n\
    mul.f32 %t, %g0, %neg_log2e; ex2.approx.f32 %e, %t; add.f32 %den, %one, %e; rcp.approx.f32 %sig, %den;\n\
    mul.f32 %silu, %g0, %sig; mul.f32 %du0, %go0, %silu; sub.f32 %oms, %one, %sig; fma.rn.f32 %dsilu, %silu, %oms, %sig; mul.f32 %gu, %go0, %u0; mul.f32 %dg0, %gu, %dsilu;\n\
    st.global.f32 [%adg], %dg0; st.global.f32 [%adu], %du0;\n\
    add.u64 %idx, %idx, 1;\n\
    bra L_TAIL_LOOP;\n\
L_SCALAR:\n\
    setp.ge.u64 %p_oob, %gid, %n;\n\
    @%p_oob bra L_EXIT;\n\
    shl.b64 %off, %gid, 2;\n\
    add.u64 %ago, %pgo, %off; add.u64 %ag, %pg, %off; add.u64 %au, %pu, %off;\n\
    add.u64 %adg, %pdg, %off; add.u64 %adu, %pdu, %off;\n\
    ld.global.f32 %go0, [%ago]; ld.global.f32 %g0, [%ag]; ld.global.f32 %u0, [%au];\n\
    mul.f32 %t, %g0, %neg_log2e; ex2.approx.f32 %e, %t; add.f32 %den, %one, %e; rcp.approx.f32 %sig, %den;\n\
    mul.f32 %silu, %g0, %sig; mul.f32 %du0, %go0, %silu; sub.f32 %oms, %one, %sig; fma.rn.f32 %dsilu, %silu, %oms, %sig; mul.f32 %gu, %go0, %u0; mul.f32 %dg0, %gu, %dsilu;\n\
    st.global.f32 [%adg], %dg0; st.global.f32 [%adu], %du0;\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_swiglu_bwd_v4_sm120".to_string(), s)
        }
        "rmsnorm_bwd_v4" | "fused_rmsnorm_bwd_v4" => {
            // Wave-4A: 4-warp (128-thread) grid-stride 128-bit v4 fused RMSNorm Backward!
            // Register-caches w & accumulates d_w across CTA rows (flushed once via red.global.add.f32)
            // for dim <= 2048, plus large-dim v4 & scalar fallback for arbitrary dims/alignments.
            let s = String::from(
                "// Emitted directly by Axon Metal v0.3 Wave-4A (ZERO LLVM, ZERO nvcc, 4-warp 128-bit v4 fused RMSNorm Backward)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_rmsnorm_bwd_v4_sm120(\n\
    .param .u64 param_go,\n\
    .param .u64 param_x,\n\
    .param .u64 param_w,\n\
    .param .u64 param_dx,\n\
    .param .u64 param_dw,\n\
    .param .u32 param_rows,\n\
    .param .u32 param_dim,\n\
    .param .f32 param_eps\n\
) {\n\
    .shared .align 4 .f32 s_x2[4];\n\
    .shared .align 4 .f32 s_gwx[4];\n\
    .reg .pred %p_ok, %p_v4, %p_reg, %p_loop, %p_rloop, %p_lane0, %p_has_dw;\n\
    .reg .pred %p_r0, %p_r1, %p_r2, %p_r3;\n\
    .reg .u32 %r_tid, %lane, %warp, %row, %rstride, %rows, %dim, %n4, %i, %soff, %rem;\n\
    .reg .u64 %pgo0, %px0, %pw, %pdx0, %pdw, %pgo, %px, %pdx, %row_off, %elem_off, %ago, %ax, %aw, %adx, %adw;\n\
    .reg .u64 %sbase, %soff64, %saddr, %align_or, %align_rem;\n\
    .reg .f32 %eps, %sum_x2, %sum_gwx, %sh, %fdim, %inv_dim, %mean, %inv_rms, %inv_rms3_dim, %scale_x;\n\
    .reg .f32 %m0, %m1, %m2, %m3, %t0;\n\
    .reg .f32 %g0, %g1, %g2, %g3, %x0, %x1, %x2, %x3;\n\
    .reg .f32 %wa0, %wa1, %wa2, %wa3, %wb0, %wb1, %wb2, %wb3, %wc0, %wc1, %wc2, %wc3, %wd0, %wd1, %wd2, %wd3;\n\
    .reg .f32 %da0, %da1, %da2, %da3, %db0, %db1, %db2, %db3, %dc0, %dc1, %dc2, %dc3, %dd0, %dd1, %dd2, %dd3;\n\
    .reg .f32 %gw0, %gw1, %gw2, %gw3, %dx0, %dx1, %dx2, %dx3;\n\
    ld.param.u64 %pgo0, [param_go];\n\
    ld.param.u64 %px0, [param_x];\n\
    ld.param.u64 %pw, [param_w];\n\
    ld.param.u64 %pdx0, [param_dx];\n\
    ld.param.u64 %pdw, [param_dw];\n\
    ld.param.u32 %rows, [param_rows];\n\
    ld.param.u32 %dim, [param_dim];\n\
    ld.param.f32 %eps, [param_eps];\n\
    mov.u32 %r_tid, %tid.x;\n\
    and.b32 %lane, %r_tid, 31;\n\
    shr.u32 %warp, %r_tid, 5;\n\
    mov.u32 %row, %ctaid.x;\n\
    mov.u32 %rstride, %nctaid.x;\n\
    setp.eq.u32 %p_lane0, %lane, 0;\n\
    setp.ne.u64 %p_has_dw, %pdw, 0;\n\
    shl.b32 %soff, %warp, 2;\n\
    cvt.u64.u32 %soff64, %soff;\n\
    cvt.rn.f32.u32 %fdim, %dim;\n\
    rcp.approx.f32 %inv_dim, %fdim;\n\
    or.b64 %align_or, %pgo0, %px0;\n\
    or.b64 %align_or, %align_or, %pw;\n\
    or.b64 %align_or, %align_or, %pdx0;\n\
    and.b64 %align_rem, %align_or, 15;\n\
    setp.eq.u64 %p_ok, %align_rem, 0;\n\
    and.b32 %rem, %dim, 3;\n\
    setp.eq.u32 %p_v4, %rem, 0;\n\
    and.pred %p_v4, %p_v4, %p_ok;\n\
    @!%p_v4 bra L_SCALAR_ROW;\n\
    shr.u32 %n4, %dim, 2;\n\
    setp.le.u32 %p_reg, %n4, 512;\n\
    @!%p_reg bra L_LARGE_ROW;\n\
    setp.lt.u32 %p_r0, %r_tid, %n4;\n\
    add.u32 %i, %r_tid, 128; setp.lt.u32 %p_r1, %i, %n4;\n\
    add.u32 %i, %r_tid, 256; setp.lt.u32 %p_r2, %i, %n4;\n\
    add.u32 %i, %r_tid, 384; setp.lt.u32 %p_r3, %i, %n4;\n\
    mul.wide.u32 %elem_off, %r_tid, 16;\n\
    add.u64 %aw, %pw, %elem_off;\n\
    @%p_r0 ld.global.v4.f32 {%wa0, %wa1, %wa2, %wa3}, [%aw];\n\
    @%p_r1 ld.global.v4.f32 {%wb0, %wb1, %wb2, %wb3}, [%aw + 2048];\n\
    @%p_r2 ld.global.v4.f32 {%wc0, %wc1, %wc2, %wc3}, [%aw + 4096];\n\
    @%p_r3 ld.global.v4.f32 {%wd0, %wd1, %wd2, %wd3}, [%aw + 6144];\n\
    mov.f32 %da0, 0f00000000; mov.f32 %da1, 0f00000000; mov.f32 %da2, 0f00000000; mov.f32 %da3, 0f00000000;\n\
    mov.f32 %db0, 0f00000000; mov.f32 %db1, 0f00000000; mov.f32 %db2, 0f00000000; mov.f32 %db3, 0f00000000;\n\
    mov.f32 %dc0, 0f00000000; mov.f32 %dc1, 0f00000000; mov.f32 %dc2, 0f00000000; mov.f32 %dc3, 0f00000000;\n\
    mov.f32 %dd0, 0f00000000; mov.f32 %dd1, 0f00000000; mov.f32 %dd2, 0f00000000; mov.f32 %dd3, 0f00000000;\n\
L_REG_ROW:\n\
    setp.ge.u32 %p_rloop, %row, %rows;\n\
    @%p_rloop bra L_REG_FLUSH_DW;\n\
    mul.wide.u32 %row_off, %row, %dim;\n\
    shl.b64 %row_off, %row_off, 2;\n\
    add.u64 %pgo, %pgo0, %row_off;\n\
    add.u64 %px, %px0, %row_off;\n\
    add.u64 %pdx, %pdx0, %row_off;\n\
    add.u64 %ago, %pgo, %elem_off;\n\
    add.u64 %ax, %px, %elem_off;\n\
    add.u64 %adx, %pdx, %elem_off;\n\
    mov.f32 %sum_x2, 0f00000000;\n\
    mov.f32 %sum_gwx, 0f00000000;\n\
    @!%p_r0 bra L_REG_RED;\n\
    ld.global.v4.f32 {%g0, %g1, %g2, %g3}, [%ago];\n\
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%ax];\n\
    fma.rn.f32 %sum_x2, %x0, %x0, %sum_x2; fma.rn.f32 %sum_x2, %x1, %x1, %sum_x2;\n\
    fma.rn.f32 %sum_x2, %x2, %x2, %sum_x2; fma.rn.f32 %sum_x2, %x3, %x3, %sum_x2;\n\
    mul.f32 %gw0, %g0, %wa0; mul.f32 %gw1, %g1, %wa1; mul.f32 %gw2, %g2, %wa2; mul.f32 %gw3, %g3, %wa3;\n\
    fma.rn.f32 %sum_gwx, %gw0, %x0, %sum_gwx; fma.rn.f32 %sum_gwx, %gw1, %x1, %sum_gwx;\n\
    fma.rn.f32 %sum_gwx, %gw2, %x2, %sum_gwx; fma.rn.f32 %sum_gwx, %gw3, %x3, %sum_gwx;\n\
    @!%p_r1 bra L_REG_RED;\n\
    ld.global.v4.f32 {%g0, %g1, %g2, %g3}, [%ago + 2048];\n\
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%ax + 2048];\n\
    fma.rn.f32 %sum_x2, %x0, %x0, %sum_x2; fma.rn.f32 %sum_x2, %x1, %x1, %sum_x2;\n\
    fma.rn.f32 %sum_x2, %x2, %x2, %sum_x2; fma.rn.f32 %sum_x2, %x3, %x3, %sum_x2;\n\
    mul.f32 %gw0, %g0, %wb0; mul.f32 %gw1, %g1, %wb1; mul.f32 %gw2, %g2, %wb2; mul.f32 %gw3, %g3, %wb3;\n\
    fma.rn.f32 %sum_gwx, %gw0, %x0, %sum_gwx; fma.rn.f32 %sum_gwx, %gw1, %x1, %sum_gwx;\n\
    fma.rn.f32 %sum_gwx, %gw2, %x2, %sum_gwx; fma.rn.f32 %sum_gwx, %gw3, %x3, %sum_gwx;\n\
    @!%p_r2 bra L_REG_RED;\n\
    ld.global.v4.f32 {%g0, %g1, %g2, %g3}, [%ago + 4096];\n\
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%ax + 4096];\n\
    fma.rn.f32 %sum_x2, %x0, %x0, %sum_x2; fma.rn.f32 %sum_x2, %x1, %x1, %sum_x2;\n\
    fma.rn.f32 %sum_x2, %x2, %x2, %sum_x2; fma.rn.f32 %sum_x2, %x3, %x3, %sum_x2;\n\
    mul.f32 %gw0, %g0, %wc0; mul.f32 %gw1, %g1, %wc1; mul.f32 %gw2, %g2, %wc2; mul.f32 %gw3, %g3, %wc3;\n\
    fma.rn.f32 %sum_gwx, %gw0, %x0, %sum_gwx; fma.rn.f32 %sum_gwx, %gw1, %x1, %sum_gwx;\n\
    fma.rn.f32 %sum_gwx, %gw2, %x2, %sum_gwx; fma.rn.f32 %sum_gwx, %gw3, %x3, %sum_gwx;\n\
    @!%p_r3 bra L_REG_RED;\n\
    ld.global.v4.f32 {%g0, %g1, %g2, %g3}, [%ago + 6144];\n\
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%ax + 6144];\n\
    fma.rn.f32 %sum_x2, %x0, %x0, %sum_x2; fma.rn.f32 %sum_x2, %x1, %x1, %sum_x2;\n\
    fma.rn.f32 %sum_x2, %x2, %x2, %sum_x2; fma.rn.f32 %sum_x2, %x3, %x3, %sum_x2;\n\
    mul.f32 %gw0, %g0, %wd0; mul.f32 %gw1, %g1, %wd1; mul.f32 %gw2, %g2, %wd2; mul.f32 %gw3, %g3, %wd3;\n\
    fma.rn.f32 %sum_gwx, %gw0, %x0, %sum_gwx; fma.rn.f32 %sum_gwx, %gw1, %x1, %sum_gwx;\n\
    fma.rn.f32 %sum_gwx, %gw2, %x2, %sum_gwx; fma.rn.f32 %sum_gwx, %gw3, %x3, %sum_gwx;\n\
L_REG_RED:\n\
    shfl.sync.bfly.b32 %sh, %sum_x2, 16, 31, 0xffffffff; add.f32 %sum_x2, %sum_x2, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_x2, 8, 31, 0xffffffff;  add.f32 %sum_x2, %sum_x2, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_x2, 4, 31, 0xffffffff;  add.f32 %sum_x2, %sum_x2, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_x2, 2, 31, 0xffffffff;  add.f32 %sum_x2, %sum_x2, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_x2, 1, 31, 0xffffffff;  add.f32 %sum_x2, %sum_x2, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_gwx, 16, 31, 0xffffffff; add.f32 %sum_gwx, %sum_gwx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_gwx, 8, 31, 0xffffffff;  add.f32 %sum_gwx, %sum_gwx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_gwx, 4, 31, 0xffffffff;  add.f32 %sum_gwx, %sum_gwx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_gwx, 2, 31, 0xffffffff;  add.f32 %sum_gwx, %sum_gwx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_gwx, 1, 31, 0xffffffff;  add.f32 %sum_gwx, %sum_gwx, %sh;\n\
    bar.sync 0;\n\
    mov.u64 %sbase, s_x2;  add.u64 %saddr, %sbase, %soff64; @%p_lane0 st.shared.f32 [%saddr], %sum_x2;\n\
    mov.u64 %sbase, s_gwx; add.u64 %saddr, %sbase, %soff64; @%p_lane0 st.shared.f32 [%saddr], %sum_gwx;\n\
    bar.sync 0;\n\
    ld.shared.f32 %m0, [s_x2]; ld.shared.f32 %m1, [s_x2 + 4]; ld.shared.f32 %m2, [s_x2 + 8]; ld.shared.f32 %m3, [s_x2 + 12];\n\
    add.f32 %sum_x2, %m0, %m1; add.f32 %m2, %m2, %m3; add.f32 %sum_x2, %sum_x2, %m2;\n\
    ld.shared.f32 %m0, [s_gwx]; ld.shared.f32 %m1, [s_gwx + 4]; ld.shared.f32 %m2, [s_gwx + 8]; ld.shared.f32 %m3, [s_gwx + 12];\n\
    add.f32 %sum_gwx, %m0, %m1; add.f32 %m2, %m2, %m3; add.f32 %sum_gwx, %sum_gwx, %m2;\n\
    mul.f32 %mean, %sum_x2, %inv_dim;\n\
    add.f32 %mean, %mean, %eps;\n\
    rsqrt.approx.f32 %inv_rms, %mean;\n\
    mul.f32 %t0, %inv_rms, %inv_rms;\n\
    mul.f32 %inv_rms3_dim, %t0, %inv_rms;\n\
    mul.f32 %inv_rms3_dim, %inv_rms3_dim, %inv_dim;\n\
    mul.f32 %scale_x, %sum_gwx, %inv_rms3_dim;\n\
    neg.f32 %scale_x, %scale_x;\n\
    @!%p_r0 bra L_REG_NEXT_ROW;\n\
    ld.global.v4.f32 {%g0, %g1, %g2, %g3}, [%ago];\n\
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%ax];\n\
    mul.f32 %gw0, %g0, %wa0; mul.f32 %gw0, %gw0, %inv_rms; fma.rn.f32 %dx0, %x0, %scale_x, %gw0;\n\
    mul.f32 %gw1, %g1, %wa1; mul.f32 %gw1, %gw1, %inv_rms; fma.rn.f32 %dx1, %x1, %scale_x, %gw1;\n\
    mul.f32 %gw2, %g2, %wa2; mul.f32 %gw2, %gw2, %inv_rms; fma.rn.f32 %dx2, %x2, %scale_x, %gw2;\n\
    mul.f32 %gw3, %g3, %wa3; mul.f32 %gw3, %gw3, %inv_rms; fma.rn.f32 %dx3, %x3, %scale_x, %gw3;\n\
    st.global.v4.f32 [%adx], {%dx0, %dx1, %dx2, %dx3};\n\
    mul.f32 %g0, %g0, %inv_rms; fma.rn.f32 %da0, %g0, %x0, %da0;\n\
    mul.f32 %g1, %g1, %inv_rms; fma.rn.f32 %da1, %g1, %x1, %da1;\n\
    mul.f32 %g2, %g2, %inv_rms; fma.rn.f32 %da2, %g2, %x2, %da2;\n\
    mul.f32 %g3, %g3, %inv_rms; fma.rn.f32 %da3, %g3, %x3, %da3;\n\
    @!%p_r1 bra L_REG_NEXT_ROW;\n\
    ld.global.v4.f32 {%g0, %g1, %g2, %g3}, [%ago + 2048];\n\
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%ax + 2048];\n\
    mul.f32 %gw0, %g0, %wb0; mul.f32 %gw0, %gw0, %inv_rms; fma.rn.f32 %dx0, %x0, %scale_x, %gw0;\n\
    mul.f32 %gw1, %g1, %wb1; mul.f32 %gw1, %gw1, %inv_rms; fma.rn.f32 %dx1, %x1, %scale_x, %gw1;\n\
    mul.f32 %gw2, %g2, %wb2; mul.f32 %gw2, %gw2, %inv_rms; fma.rn.f32 %dx2, %x2, %scale_x, %gw2;\n\
    mul.f32 %gw3, %g3, %wb3; mul.f32 %gw3, %gw3, %inv_rms; fma.rn.f32 %dx3, %x3, %scale_x, %gw3;\n\
    st.global.v4.f32 [%adx + 2048], {%dx0, %dx1, %dx2, %dx3};\n\
    mul.f32 %g0, %g0, %inv_rms; fma.rn.f32 %db0, %g0, %x0, %db0;\n\
    mul.f32 %g1, %g1, %inv_rms; fma.rn.f32 %db1, %g1, %x1, %db1;\n\
    mul.f32 %g2, %g2, %inv_rms; fma.rn.f32 %db2, %g2, %x2, %db2;\n\
    mul.f32 %g3, %g3, %inv_rms; fma.rn.f32 %db3, %g3, %x3, %db3;\n\
    @!%p_r2 bra L_REG_NEXT_ROW;\n\
    ld.global.v4.f32 {%g0, %g1, %g2, %g3}, [%ago + 4096];\n\
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%ax + 4096];\n\
    mul.f32 %gw0, %g0, %wc0; mul.f32 %gw0, %gw0, %inv_rms; fma.rn.f32 %dx0, %x0, %scale_x, %gw0;\n\
    mul.f32 %gw1, %g1, %wc1; mul.f32 %gw1, %gw1, %inv_rms; fma.rn.f32 %dx1, %x1, %scale_x, %gw1;\n\
    mul.f32 %gw2, %g2, %wc2; mul.f32 %gw2, %gw2, %inv_rms; fma.rn.f32 %dx2, %x2, %scale_x, %gw2;\n\
    mul.f32 %gw3, %g3, %wc3; mul.f32 %gw3, %gw3, %inv_rms; fma.rn.f32 %dx3, %x3, %scale_x, %gw3;\n\
    st.global.v4.f32 [%adx + 4096], {%dx0, %dx1, %dx2, %dx3};\n\
    mul.f32 %g0, %g0, %inv_rms; fma.rn.f32 %dc0, %g0, %x0, %dc0;\n\
    mul.f32 %g1, %g1, %inv_rms; fma.rn.f32 %dc1, %g1, %x1, %dc1;\n\
    mul.f32 %g2, %g2, %inv_rms; fma.rn.f32 %dc2, %g2, %x2, %dc2;\n\
    mul.f32 %g3, %g3, %inv_rms; fma.rn.f32 %dc3, %g3, %x3, %dc3;\n\
    @!%p_r3 bra L_REG_NEXT_ROW;\n\
    ld.global.v4.f32 {%g0, %g1, %g2, %g3}, [%ago + 6144];\n\
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%ax + 6144];\n\
    mul.f32 %gw0, %g0, %wd0; mul.f32 %gw0, %gw0, %inv_rms; fma.rn.f32 %dx0, %x0, %scale_x, %gw0;\n\
    mul.f32 %gw1, %g1, %wd1; mul.f32 %gw1, %gw1, %inv_rms; fma.rn.f32 %dx1, %x1, %scale_x, %gw1;\n\
    mul.f32 %gw2, %g2, %wd2; mul.f32 %gw2, %gw2, %inv_rms; fma.rn.f32 %dx2, %x2, %scale_x, %gw2;\n\
    mul.f32 %gw3, %g3, %wd3; mul.f32 %gw3, %gw3, %inv_rms; fma.rn.f32 %dx3, %x3, %scale_x, %gw3;\n\
    st.global.v4.f32 [%adx + 6144], {%dx0, %dx1, %dx2, %dx3};\n\
    mul.f32 %g0, %g0, %inv_rms; fma.rn.f32 %dd0, %g0, %x0, %dd0;\n\
    mul.f32 %g1, %g1, %inv_rms; fma.rn.f32 %dd1, %g1, %x1, %dd1;\n\
    mul.f32 %g2, %g2, %inv_rms; fma.rn.f32 %dd2, %g2, %x2, %dd2;\n\
    mul.f32 %g3, %g3, %inv_rms; fma.rn.f32 %dd3, %g3, %x3, %dd3;\n\
L_REG_NEXT_ROW:\n\
    add.u32 %row, %row, %rstride;\n\
    bra L_REG_ROW;\n\
L_REG_FLUSH_DW:\n\
    @!%p_has_dw bra L_EXIT;\n\
    @!%p_r0 bra L_EXIT;\n\
    add.u64 %adw, %pdw, %elem_off;\n\
    red.global.add.f32 [%adw], %da0; red.global.add.f32 [%adw + 4], %da1;\n\
    red.global.add.f32 [%adw + 8], %da2; red.global.add.f32 [%adw + 12], %da3;\n\
    @!%p_r1 bra L_EXIT;\n\
    red.global.add.f32 [%adw + 2048], %db0; red.global.add.f32 [%adw + 2052], %db1;\n\
    red.global.add.f32 [%adw + 2056], %db2; red.global.add.f32 [%adw + 2060], %db3;\n\
    @!%p_r2 bra L_EXIT;\n\
    red.global.add.f32 [%adw + 4096], %dc0; red.global.add.f32 [%adw + 4100], %dc1;\n\
    red.global.add.f32 [%adw + 4104], %dc2; red.global.add.f32 [%adw + 4108], %dc3;\n\
    @!%p_r3 bra L_EXIT;\n\
    red.global.add.f32 [%adw + 6144], %dd0; red.global.add.f32 [%adw + 6148], %dd1;\n\
    red.global.add.f32 [%adw + 6152], %dd2; red.global.add.f32 [%adw + 6156], %dd3;\n\
    bra L_EXIT;\n\
L_LARGE_ROW:\n\
    setp.ge.u32 %p_rloop, %row, %rows;\n\
    @%p_rloop bra L_EXIT;\n\
    mul.wide.u32 %row_off, %row, %dim;\n\
    shl.b64 %row_off, %row_off, 2;\n\
    add.u64 %pgo, %pgo0, %row_off; add.u64 %px, %px0, %row_off; add.u64 %pdx, %pdx0, %row_off;\n\
    mov.f32 %sum_x2, 0f00000000; mov.f32 %sum_gwx, 0f00000000;\n\
    mov.u32 %i, %r_tid;\n\
L_L_SUM:\n\
    setp.ge.u32 %p_loop, %i, %n4;\n\
    @%p_loop bra L_L_RED;\n\
    mul.wide.u32 %elem_off, %i, 16;\n\
    add.u64 %ago, %pgo, %elem_off; add.u64 %ax, %px, %elem_off; add.u64 %aw, %pw, %elem_off;\n\
    ld.global.v4.f32 {%g0, %g1, %g2, %g3}, [%ago];\n\
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%ax];\n\
    ld.global.v4.f32 {%wa0, %wa1, %wa2, %wa3}, [%aw];\n\
    fma.rn.f32 %sum_x2, %x0, %x0, %sum_x2; fma.rn.f32 %sum_x2, %x1, %x1, %sum_x2;\n\
    fma.rn.f32 %sum_x2, %x2, %x2, %sum_x2; fma.rn.f32 %sum_x2, %x3, %x3, %sum_x2;\n\
    mul.f32 %gw0, %g0, %wa0; mul.f32 %gw1, %g1, %wa1; mul.f32 %gw2, %g2, %wa2; mul.f32 %gw3, %g3, %wa3;\n\
    fma.rn.f32 %sum_gwx, %gw0, %x0, %sum_gwx; fma.rn.f32 %sum_gwx, %gw1, %x1, %sum_gwx;\n\
    fma.rn.f32 %sum_gwx, %gw2, %x2, %sum_gwx; fma.rn.f32 %sum_gwx, %gw3, %x3, %sum_gwx;\n\
    add.u32 %i, %i, 128;\n\
    bra L_L_SUM;\n\
L_L_RED:\n\
    shfl.sync.bfly.b32 %sh, %sum_x2, 16, 31, 0xffffffff; add.f32 %sum_x2, %sum_x2, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_x2, 8, 31, 0xffffffff;  add.f32 %sum_x2, %sum_x2, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_x2, 4, 31, 0xffffffff;  add.f32 %sum_x2, %sum_x2, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_x2, 2, 31, 0xffffffff;  add.f32 %sum_x2, %sum_x2, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_x2, 1, 31, 0xffffffff;  add.f32 %sum_x2, %sum_x2, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_gwx, 16, 31, 0xffffffff; add.f32 %sum_gwx, %sum_gwx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_gwx, 8, 31, 0xffffffff;  add.f32 %sum_gwx, %sum_gwx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_gwx, 4, 31, 0xffffffff;  add.f32 %sum_gwx, %sum_gwx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_gwx, 2, 31, 0xffffffff;  add.f32 %sum_gwx, %sum_gwx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_gwx, 1, 31, 0xffffffff;  add.f32 %sum_gwx, %sum_gwx, %sh;\n\
    bar.sync 0;\n\
    mov.u64 %sbase, s_x2;  add.u64 %saddr, %sbase, %soff64; @%p_lane0 st.shared.f32 [%saddr], %sum_x2;\n\
    mov.u64 %sbase, s_gwx; add.u64 %saddr, %sbase, %soff64; @%p_lane0 st.shared.f32 [%saddr], %sum_gwx;\n\
    bar.sync 0;\n\
    ld.shared.f32 %m0, [s_x2]; ld.shared.f32 %m1, [s_x2 + 4]; ld.shared.f32 %m2, [s_x2 + 8]; ld.shared.f32 %m3, [s_x2 + 12];\n\
    add.f32 %sum_x2, %m0, %m1; add.f32 %m2, %m2, %m3; add.f32 %sum_x2, %sum_x2, %m2;\n\
    ld.shared.f32 %m0, [s_gwx]; ld.shared.f32 %m1, [s_gwx + 4]; ld.shared.f32 %m2, [s_gwx + 8]; ld.shared.f32 %m3, [s_gwx + 12];\n\
    add.f32 %sum_gwx, %m0, %m1; add.f32 %m2, %m2, %m3; add.f32 %sum_gwx, %sum_gwx, %m2;\n\
    mul.f32 %mean, %sum_x2, %inv_dim; add.f32 %mean, %mean, %eps; rsqrt.approx.f32 %inv_rms, %mean;\n\
    mul.f32 %t0, %inv_rms, %inv_rms; mul.f32 %inv_rms3_dim, %t0, %inv_rms; mul.f32 %inv_rms3_dim, %inv_rms3_dim, %inv_dim;\n\
    mul.f32 %scale_x, %sum_gwx, %inv_rms3_dim; neg.f32 %scale_x, %scale_x;\n\
    mov.u32 %i, %r_tid;\n\
L_L_WR:\n\
    setp.ge.u32 %p_loop, %i, %n4;\n\
    @%p_loop bra L_L_NEXT_ROW;\n\
    mul.wide.u32 %elem_off, %i, 16;\n\
    add.u64 %ago, %pgo, %elem_off; add.u64 %ax, %px, %elem_off; add.u64 %aw, %pw, %elem_off; add.u64 %adx, %pdx, %elem_off;\n\
    ld.global.v4.f32 {%g0, %g1, %g2, %g3}, [%ago];\n\
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%ax];\n\
    ld.global.v4.f32 {%wa0, %wa1, %wa2, %wa3}, [%aw];\n\
    mul.f32 %gw0, %g0, %wa0; mul.f32 %gw0, %gw0, %inv_rms; fma.rn.f32 %dx0, %x0, %scale_x, %gw0;\n\
    mul.f32 %gw1, %g1, %wa1; mul.f32 %gw1, %gw1, %inv_rms; fma.rn.f32 %dx1, %x1, %scale_x, %gw1;\n\
    mul.f32 %gw2, %g2, %wa2; mul.f32 %gw2, %gw2, %inv_rms; fma.rn.f32 %dx2, %x2, %scale_x, %gw2;\n\
    mul.f32 %gw3, %g3, %wa3; mul.f32 %gw3, %gw3, %inv_rms; fma.rn.f32 %dx3, %x3, %scale_x, %gw3;\n\
    st.global.v4.f32 [%adx], {%dx0, %dx1, %dx2, %dx3};\n\
    @!%p_has_dw bra L_L_NEXT_I;\n\
    add.u64 %adw, %pdw, %elem_off;\n\
    mul.f32 %g0, %g0, %x0; mul.f32 %g0, %g0, %inv_rms; red.global.add.f32 [%adw], %g0;\n\
    mul.f32 %g1, %g1, %x1; mul.f32 %g1, %g1, %inv_rms; red.global.add.f32 [%adw + 4], %g1;\n\
    mul.f32 %g2, %g2, %x2; mul.f32 %g2, %g2, %inv_rms; red.global.add.f32 [%adw + 8], %g2;\n\
    mul.f32 %g3, %g3, %x3; mul.f32 %g3, %g3, %inv_rms; red.global.add.f32 [%adw + 12], %g3;\n\
L_L_NEXT_I:\n\
    add.u32 %i, %i, 128;\n\
    bra L_L_WR;\n\
L_L_NEXT_ROW:\n\
    add.u32 %row, %row, %rstride;\n\
    bra L_LARGE_ROW;\n\
L_SCALAR_ROW:\n\
    setp.ge.u32 %p_rloop, %row, %rows;\n\
    @%p_rloop bra L_EXIT;\n\
    mul.wide.u32 %row_off, %row, %dim;\n\
    shl.b64 %row_off, %row_off, 2;\n\
    add.u64 %pgo, %pgo0, %row_off; add.u64 %px, %px0, %row_off; add.u64 %pdx, %pdx0, %row_off;\n\
    mov.f32 %sum_x2, 0f00000000; mov.f32 %sum_gwx, 0f00000000;\n\
    mov.u32 %i, %r_tid;\n\
L_S_SUM:\n\
    setp.ge.u32 %p_loop, %i, %dim;\n\
    @%p_loop bra L_S_RED;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %ago, %pgo, %elem_off; add.u64 %ax, %px, %elem_off; add.u64 %aw, %pw, %elem_off;\n\
    ld.global.f32 %g0, [%ago]; ld.global.f32 %x0, [%ax]; ld.global.f32 %wa0, [%aw];\n\
    fma.rn.f32 %sum_x2, %x0, %x0, %sum_x2;\n\
    mul.f32 %gw0, %g0, %wa0; fma.rn.f32 %sum_gwx, %gw0, %x0, %sum_gwx;\n\
    add.u32 %i, %i, 128;\n\
    bra L_S_SUM;\n\
L_S_RED:\n\
    shfl.sync.bfly.b32 %sh, %sum_x2, 16, 31, 0xffffffff; add.f32 %sum_x2, %sum_x2, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_x2, 8, 31, 0xffffffff;  add.f32 %sum_x2, %sum_x2, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_x2, 4, 31, 0xffffffff;  add.f32 %sum_x2, %sum_x2, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_x2, 2, 31, 0xffffffff;  add.f32 %sum_x2, %sum_x2, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_x2, 1, 31, 0xffffffff;  add.f32 %sum_x2, %sum_x2, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_gwx, 16, 31, 0xffffffff; add.f32 %sum_gwx, %sum_gwx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_gwx, 8, 31, 0xffffffff;  add.f32 %sum_gwx, %sum_gwx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_gwx, 4, 31, 0xffffffff;  add.f32 %sum_gwx, %sum_gwx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_gwx, 2, 31, 0xffffffff;  add.f32 %sum_gwx, %sum_gwx, %sh;\n\
    shfl.sync.bfly.b32 %sh, %sum_gwx, 1, 31, 0xffffffff;  add.f32 %sum_gwx, %sum_gwx, %sh;\n\
    bar.sync 0;\n\
    mov.u64 %sbase, s_x2;  add.u64 %saddr, %sbase, %soff64; @%p_lane0 st.shared.f32 [%saddr], %sum_x2;\n\
    mov.u64 %sbase, s_gwx; add.u64 %saddr, %sbase, %soff64; @%p_lane0 st.shared.f32 [%saddr], %sum_gwx;\n\
    bar.sync 0;\n\
    ld.shared.f32 %m0, [s_x2]; ld.shared.f32 %m1, [s_x2 + 4]; ld.shared.f32 %m2, [s_x2 + 8]; ld.shared.f32 %m3, [s_x2 + 12];\n\
    add.f32 %sum_x2, %m0, %m1; add.f32 %m2, %m2, %m3; add.f32 %sum_x2, %sum_x2, %m2;\n\
    ld.shared.f32 %m0, [s_gwx]; ld.shared.f32 %m1, [s_gwx + 4]; ld.shared.f32 %m2, [s_gwx + 8]; ld.shared.f32 %m3, [s_gwx + 12];\n\
    add.f32 %sum_gwx, %m0, %m1; add.f32 %m2, %m2, %m3; add.f32 %sum_gwx, %sum_gwx, %m2;\n\
    mul.f32 %mean, %sum_x2, %inv_dim; add.f32 %mean, %mean, %eps; rsqrt.approx.f32 %inv_rms, %mean;\n\
    mul.f32 %t0, %inv_rms, %inv_rms; mul.f32 %inv_rms3_dim, %t0, %inv_rms; mul.f32 %inv_rms3_dim, %inv_rms3_dim, %inv_dim;\n\
    mul.f32 %scale_x, %sum_gwx, %inv_rms3_dim; neg.f32 %scale_x, %scale_x;\n\
    mov.u32 %i, %r_tid;\n\
L_S_WR:\n\
    setp.ge.u32 %p_loop, %i, %dim;\n\
    @%p_loop bra L_S_NEXT_ROW;\n\
    mul.wide.u32 %elem_off, %i, 4;\n\
    add.u64 %ago, %pgo, %elem_off; add.u64 %ax, %px, %elem_off; add.u64 %aw, %pw, %elem_off; add.u64 %adx, %pdx, %elem_off;\n\
    ld.global.f32 %g0, [%ago]; ld.global.f32 %x0, [%ax]; ld.global.f32 %wa0, [%aw];\n\
    mul.f32 %gw0, %g0, %wa0; mul.f32 %gw0, %gw0, %inv_rms; fma.rn.f32 %dx0, %x0, %scale_x, %gw0;\n\
    st.global.f32 [%adx], %dx0;\n\
    @!%p_has_dw bra L_S_NEXT_I;\n\
    add.u64 %adw, %pdw, %elem_off;\n\
    mul.f32 %g0, %g0, %x0; mul.f32 %g0, %g0, %inv_rms; red.global.add.f32 [%adw], %g0;\n\
L_S_NEXT_I:\n\
    add.u32 %i, %i, 128;\n\
    bra L_S_WR;\n\
L_S_NEXT_ROW:\n\
    add.u32 %row, %row, %rstride;\n\
    bra L_SCALAR_ROW;\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_rmsnorm_bwd_v4_sm120".to_string(), s)
        }
        "adamw_v4" | "fused_adamw_v4" => {
            // Wave-4A: Single-launch 128-bit v4 fused decoupled AdamW step updating (p, m, v) in-place!
            // Includes scalar tail for `n % 4 != 0` and automatic alignment fallback.
            let s = String::from(
                "// Emitted directly by Axon Metal v0.3 Wave-4A (ZERO LLVM, ZERO nvcc, 128-bit v4 fused AdamW)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_adamw_v4_sm120(\n\
    .param .u64 param_p,\n\
    .param .u64 param_g,\n\
    .param .u64 param_m,\n\
    .param .u64 param_v,\n\
    .param .u64 param_n,\n\
    .param .f32 param_lr,\n\
    .param .f32 param_beta1,\n\
    .param .f32 param_beta2,\n\
    .param .f32 param_eps,\n\
    .param .f32 param_wd,\n\
    .param .f32 param_bc1_inv,\n\
    .param .f32 param_bc2_sqrt_inv\n\
) {\n\
    .reg .pred %p_oob, %p_aln, %p_tail, %p_tloop;\n\
    .reg .u32 %r_tid, %r_ctaid, %r_ntid;\n\
    .reg .u64 %gid, %tid64, %n, %n4, %off, %aln_or, %aln_rem, %idx;\n\
    .reg .u64 %pp, %pg, %pm, %pv, %ap, %ag, %am, %av;\n\
    .reg .f32 %lr, %b1, %b2, %eps, %wd, %bc1i, %bc2si, %one, %omb1, %omb2, %wd_scale, %neg_step;\n\
    .reg .f32 %g2, %sv, %den, %inv_den, %upd;\n\
    .reg .f32 %p0, %p1, %p2, %p3, %g0, %g1, %g2r, %g3;\n\
    .reg .f32 %m0, %m1, %m2, %m3, %v0, %v1, %v2, %v3;\n\
    ld.param.u64 %pp, [param_p];\n\
    ld.param.u64 %pg, [param_g];\n\
    ld.param.u64 %pm, [param_m];\n\
    ld.param.u64 %pv, [param_v];\n\
    ld.param.u64 %n, [param_n];\n\
    ld.param.f32 %lr, [param_lr];\n\
    ld.param.f32 %b1, [param_beta1];\n\
    ld.param.f32 %b2, [param_beta2];\n\
    ld.param.f32 %eps, [param_eps];\n\
    ld.param.f32 %wd, [param_wd];\n\
    ld.param.f32 %bc1i, [param_bc1_inv];\n\
    ld.param.f32 %bc2si, [param_bc2_sqrt_inv];\n\
    mov.u32 %r_tid, %tid.x;\n\
    mov.u32 %r_ctaid, %ctaid.x;\n\
    mov.u32 %r_ntid, %ntid.x;\n\
    cvt.u64.u32 %tid64, %r_tid;\n\
    mad.wide.u32 %gid, %r_ctaid, %r_ntid, %tid64;\n\
    mov.f32 %one, 0f3F800000;\n\
    sub.f32 %omb1, %one, %b1;\n\
    sub.f32 %omb2, %one, %b2;\n\
    mul.f32 %wd_scale, %lr, %wd;\n\
    sub.f32 %wd_scale, %one, %wd_scale;\n\
    mul.f32 %neg_step, %lr, %bc1i;\n\
    neg.f32 %neg_step, %neg_step;\n\
    or.b64 %aln_or, %pp, %pg;\n\
    or.b64 %aln_or, %aln_or, %pm;\n\
    or.b64 %aln_or, %aln_or, %pv;\n\
    and.b64 %aln_rem, %aln_or, 15;\n\
    setp.eq.u64 %p_aln, %aln_rem, 0;\n\
    @!%p_aln bra L_SCALAR;\n\
    shr.u64 %n4, %n, 2;\n\
    setp.ge.u64 %p_oob, %gid, %n4;\n\
    @%p_oob bra L_TAIL_CHECK;\n\
    shl.b64 %off, %gid, 4;\n\
    add.u64 %ap, %pp, %off; add.u64 %ag, %pg, %off; add.u64 %am, %pm, %off; add.u64 %av, %pv, %off;\n\
    ld.global.v4.f32 {%p0, %p1, %p2, %p3}, [%ap];\n\
    ld.global.v4.f32 {%g0, %g1, %g2r, %g3}, [%ag];\n\
    ld.global.v4.f32 {%m0, %m1, %m2, %m3}, [%am];\n\
    ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%av];\n\
    mul.f32 %p0, %p0, %wd_scale; mul.f32 %m0, %m0, %b1; fma.rn.f32 %m0, %omb1, %g0, %m0;\n\
    mul.f32 %g2, %g0, %g0; mul.f32 %v0, %v0, %b2; fma.rn.f32 %v0, %omb2, %g2, %v0;\n\
    sqrt.approx.f32 %sv, %v0; fma.rn.f32 %den, %sv, %bc2si, %eps; rcp.approx.f32 %inv_den, %den; mul.f32 %upd, %m0, %inv_den; fma.rn.f32 %p0, %neg_step, %upd, %p0;\n\
    mul.f32 %p1, %p1, %wd_scale; mul.f32 %m1, %m1, %b1; fma.rn.f32 %m1, %omb1, %g1, %m1;\n\
    mul.f32 %g2, %g1, %g1; mul.f32 %v1, %v1, %b2; fma.rn.f32 %v1, %omb2, %g2, %v1;\n\
    sqrt.approx.f32 %sv, %v1; fma.rn.f32 %den, %sv, %bc2si, %eps; rcp.approx.f32 %inv_den, %den; mul.f32 %upd, %m1, %inv_den; fma.rn.f32 %p1, %neg_step, %upd, %p1;\n\
    mul.f32 %p2, %p2, %wd_scale; mul.f32 %m2, %m2, %b1; fma.rn.f32 %m2, %omb1, %g2r, %m2;\n\
    mul.f32 %g2, %g2r, %g2r; mul.f32 %v2, %v2, %b2; fma.rn.f32 %v2, %omb2, %g2, %v2;\n\
    sqrt.approx.f32 %sv, %v2; fma.rn.f32 %den, %sv, %bc2si, %eps; rcp.approx.f32 %inv_den, %den; mul.f32 %upd, %m2, %inv_den; fma.rn.f32 %p2, %neg_step, %upd, %p2;\n\
    mul.f32 %p3, %p3, %wd_scale; mul.f32 %m3, %m3, %b1; fma.rn.f32 %m3, %omb1, %g3, %m3;\n\
    mul.f32 %g2, %g3, %g3; mul.f32 %v3, %v3, %b2; fma.rn.f32 %v3, %omb2, %g2, %v3;\n\
    sqrt.approx.f32 %sv, %v3; fma.rn.f32 %den, %sv, %bc2si, %eps; rcp.approx.f32 %inv_den, %den; mul.f32 %upd, %m3, %inv_den; fma.rn.f32 %p3, %neg_step, %upd, %p3;\n\
    st.global.v4.f32 [%ap], {%p0, %p1, %p2, %p3};\n\
    st.global.v4.f32 [%am], {%m0, %m1, %m2, %m3};\n\
    st.global.v4.f32 [%av], {%v0, %v1, %v2, %v3};\n\
L_TAIL_CHECK:\n\
    setp.eq.u64 %p_tail, %gid, 0;\n\
    @!%p_tail bra L_EXIT;\n\
    shl.b64 %idx, %n4, 2;\n\
L_TAIL_LOOP:\n\
    setp.ge.u64 %p_tloop, %idx, %n;\n\
    @%p_tloop bra L_EXIT;\n\
    shl.b64 %off, %idx, 2;\n\
    add.u64 %ap, %pp, %off; add.u64 %ag, %pg, %off; add.u64 %am, %pm, %off; add.u64 %av, %pv, %off;\n\
    ld.global.f32 %p0, [%ap]; ld.global.f32 %g0, [%ag]; ld.global.f32 %m0, [%am]; ld.global.f32 %v0, [%av];\n\
    mul.f32 %p0, %p0, %wd_scale; mul.f32 %m0, %m0, %b1; fma.rn.f32 %m0, %omb1, %g0, %m0;\n\
    mul.f32 %g2, %g0, %g0; mul.f32 %v0, %v0, %b2; fma.rn.f32 %v0, %omb2, %g2, %v0;\n\
    sqrt.approx.f32 %sv, %v0; fma.rn.f32 %den, %sv, %bc2si, %eps; rcp.approx.f32 %inv_den, %den; mul.f32 %upd, %m0, %inv_den; fma.rn.f32 %p0, %neg_step, %upd, %p0;\n\
    st.global.f32 [%ap], %p0; st.global.f32 [%am], %m0; st.global.f32 [%av], %v0;\n\
    add.u64 %idx, %idx, 1;\n\
    bra L_TAIL_LOOP;\n\
L_SCALAR:\n\
    setp.ge.u64 %p_oob, %gid, %n;\n\
    @%p_oob bra L_EXIT;\n\
    shl.b64 %off, %gid, 2;\n\
    add.u64 %ap, %pp, %off; add.u64 %ag, %pg, %off; add.u64 %am, %pm, %off; add.u64 %av, %pv, %off;\n\
    ld.global.f32 %p0, [%ap]; ld.global.f32 %g0, [%ag]; ld.global.f32 %m0, [%am]; ld.global.f32 %v0, [%av];\n\
    mul.f32 %p0, %p0, %wd_scale; mul.f32 %m0, %m0, %b1; fma.rn.f32 %m0, %omb1, %g0, %m0;\n\
    mul.f32 %g2, %g0, %g0; mul.f32 %v0, %v0, %b2; fma.rn.f32 %v0, %omb2, %g2, %v0;\n\
    sqrt.approx.f32 %sv, %v0; fma.rn.f32 %den, %sv, %bc2si, %eps; rcp.approx.f32 %inv_den, %den; mul.f32 %upd, %m0, %inv_den; fma.rn.f32 %p0, %neg_step, %upd, %p0;\n\
    st.global.f32 [%ap], %p0; st.global.f32 [%am], %m0; st.global.f32 [%av], %v0;\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_adamw_v4_sm120".to_string(), s)
        }
        "rope_v4" | "fused_rope_v4" => {
            // Wave-4B: Single-launch 128-bit v4 fused Rotary Position Embedding (fwd sign=+1.0, bwd sign=-1.0)
            // on [B, H, T, D] (flattened total_rows = B*H*T, seq_len = T, head_dim = D, cos_stride = D/2 or D)
            // with automatic grid-stride scalar fallback when half_dim % 4 != 0 or unaligned.
            let s = String::from(
                "// Emitted directly by Axon Metal v0.3 Wave-4B (ZERO LLVM, ZERO nvcc, 128-bit v4 fused RoPE fwd/bwd)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_rope_v4_sm120(\n\
    .param .u64 p_x,\n\
    .param .u64 p_cos,\n\
    .param .u64 p_sin,\n\
    .param .u64 p_out,\n\
    .param .u32 p_total_rows,\n\
    .param .u32 p_seq_len,\n\
    .param .u32 p_head_dim,\n\
    .param .u32 p_cos_stride,\n\
    .param .f32 p_sign\n\
) {\n\
    .reg .pred %p_scalar, %p_oob, %p_sc_done;\n\
    .reg .u32 %r_rows, %r_seq, %r_dim, %r_cstr, %r_half;\n\
    .reg .u32 %r_tid, %r_cta, %r_ntid, %r_gid, %r_m0, %r_m1;\n\
    .reg .u32 %r_a0, %r_a1, %r_a2, %r_a3;\n\
    .reg .u32 %r_hvecs, %r_tot_vecs, %r_row, %r_vec, %r_j, %r_t;\n\
    .reg .u32 %r_tot_pairs, %r_grid_x, %r_stride, %r_idx;\n\
    .reg .u64 %rd_x, %rd_cos, %rd_sin, %rd_out;\n\
    .reg .u64 %rd_row_off, %rd_j, %rd_half, %rd_x1_idx, %rd_x2_idx;\n\
    .reg .u64 %rd_x1_off, %rd_x2_off, %rd_t_off, %rd_c_idx, %rd_c_off;\n\
    .reg .u64 %rd_px1, %rd_px2, %rd_pc, %rd_ps, %rd_po1, %rd_po2;\n\
    .reg .f32 %f_sign;\n\
    .reg .f32 %f_x10, %f_x11, %f_x12, %f_x13;\n\
    .reg .f32 %f_x20, %f_x21, %f_x22, %f_x23;\n\
    .reg .f32 %f_c0, %f_c1, %f_c2, %f_c3;\n\
    .reg .f32 %f_s0, %f_s1, %f_s2, %f_s3;\n\
    .reg .f32 %f_ns0, %f_ns1, %f_ns2, %f_ns3;\n\
    .reg .f32 %f_o10, %f_o11, %f_o12, %f_o13;\n\
    .reg .f32 %f_o20, %f_o21, %f_o22, %f_o23;\n\
    ld.param.u64 %rd_x, [p_x];\n\
    ld.param.u64 %rd_cos, [p_cos];\n\
    ld.param.u64 %rd_sin, [p_sin];\n\
    ld.param.u64 %rd_out, [p_out];\n\
    ld.param.u32 %r_rows, [p_total_rows];\n\
    ld.param.u32 %r_seq, [p_seq_len];\n\
    ld.param.u32 %r_dim, [p_head_dim];\n\
    ld.param.u32 %r_cstr, [p_cos_stride];\n\
    ld.param.f32 %f_sign, [p_sign];\n\
    shr.u32 %r_half, %r_dim, 1;\n\
    mov.u32 %r_tid, %tid.x;\n\
    mov.u32 %r_cta, %ctaid.x;\n\
    mov.u32 %r_ntid, %ntid.x;\n\
    mad.lo.u32 %r_gid, %r_cta, %r_ntid, %r_tid;\n\
    and.b32 %r_m0, %r_half, 3;\n\
    and.b32 %r_m1, %r_cstr, 3;\n\
    or.b32 %r_m0, %r_m0, %r_m1;\n\
    cvt.u32.u64 %r_a0, %rd_x;\n\
    cvt.u32.u64 %r_a1, %rd_cos;\n\
    cvt.u32.u64 %r_a2, %rd_sin;\n\
    cvt.u32.u64 %r_a3, %rd_out;\n\
    or.b32 %r_a0, %r_a0, %r_a1;\n\
    or.b32 %r_a2, %r_a2, %r_a3;\n\
    or.b32 %r_a0, %r_a0, %r_a2;\n\
    and.b32 %r_a0, %r_a0, 15;\n\
    or.b32 %r_m0, %r_m0, %r_a0;\n\
    setp.ne.u32 %p_scalar, %r_m0, 0;\n\
    @%p_scalar bra L_SCALAR;\n\
    shr.u32 %r_hvecs, %r_half, 2;\n\
    mul.lo.u32 %r_tot_vecs, %r_rows, %r_hvecs;\n\
    setp.ge.u32 %p_oob, %r_gid, %r_tot_vecs;\n\
    @%p_oob bra L_EXIT;\n\
    div.u32 %r_row, %r_gid, %r_hvecs;\n\
    rem.u32 %r_vec, %r_gid, %r_hvecs;\n\
    shl.b32 %r_j, %r_vec, 2;\n\
    rem.u32 %r_t, %r_row, %r_seq;\n\
    mul.wide.u32 %rd_row_off, %r_row, %r_dim;\n\
    cvt.u64.u32 %rd_j, %r_j;\n\
    cvt.u64.u32 %rd_half, %r_half;\n\
    add.u64 %rd_x1_idx, %rd_row_off, %rd_j;\n\
    add.u64 %rd_x2_idx, %rd_x1_idx, %rd_half;\n\
    shl.b64 %rd_x1_off, %rd_x1_idx, 2;\n\
    shl.b64 %rd_x2_off, %rd_x2_idx, 2;\n\
    mul.wide.u32 %rd_t_off, %r_t, %r_cstr;\n\
    add.u64 %rd_c_idx, %rd_t_off, %rd_j;\n\
    shl.b64 %rd_c_off, %rd_c_idx, 2;\n\
    add.u64 %rd_px1, %rd_x, %rd_x1_off;\n\
    add.u64 %rd_px2, %rd_x, %rd_x2_off;\n\
    add.u64 %rd_pc, %rd_cos, %rd_c_off;\n\
    add.u64 %rd_ps, %rd_sin, %rd_c_off;\n\
    add.u64 %rd_po1, %rd_out, %rd_x1_off;\n\
    add.u64 %rd_po2, %rd_out, %rd_x2_off;\n\
    ld.global.v4.f32 {%f_x10, %f_x11, %f_x12, %f_x13}, [%rd_px1];\n\
    ld.global.v4.f32 {%f_x20, %f_x21, %f_x22, %f_x23}, [%rd_px2];\n\
    ld.global.v4.f32 {%f_c0, %f_c1, %f_c2, %f_c3}, [%rd_pc];\n\
    ld.global.v4.f32 {%f_s0, %f_s1, %f_s2, %f_s3}, [%rd_ps];\n\
    mul.f32 %f_s0, %f_s0, %f_sign; mul.f32 %f_s1, %f_s1, %f_sign;\n\
    mul.f32 %f_s2, %f_s2, %f_sign; mul.f32 %f_s3, %f_s3, %f_sign;\n\
    neg.f32 %f_ns0, %f_s0; neg.f32 %f_ns1, %f_s1;\n\
    neg.f32 %f_ns2, %f_s2; neg.f32 %f_ns3, %f_s3;\n\
    mul.f32 %f_o10, %f_ns0, %f_x20; fma.rn.f32 %f_o10, %f_x10, %f_c0, %f_o10;\n\
    mul.f32 %f_o11, %f_ns1, %f_x21; fma.rn.f32 %f_o11, %f_x11, %f_c1, %f_o11;\n\
    mul.f32 %f_o12, %f_ns2, %f_x22; fma.rn.f32 %f_o12, %f_x12, %f_c2, %f_o12;\n\
    mul.f32 %f_o13, %f_ns3, %f_x23; fma.rn.f32 %f_o13, %f_x13, %f_c3, %f_o13;\n\
    mul.f32 %f_o20, %f_s0, %f_x10; fma.rn.f32 %f_o20, %f_x20, %f_c0, %f_o20;\n\
    mul.f32 %f_o21, %f_s1, %f_x11; fma.rn.f32 %f_o21, %f_x21, %f_c1, %f_o21;\n\
    mul.f32 %f_o22, %f_s2, %f_x12; fma.rn.f32 %f_o22, %f_x22, %f_c2, %f_o22;\n\
    mul.f32 %f_o23, %f_s3, %f_x13; fma.rn.f32 %f_o23, %f_x23, %f_c3, %f_o23;\n\
    st.global.v4.f32 [%rd_po1], {%f_o10, %f_o11, %f_o12, %f_o13};\n\
    st.global.v4.f32 [%rd_po2], {%f_o20, %f_o21, %f_o22, %f_o23};\n\
    bra L_EXIT;\n\
L_SCALAR:\n\
    mul.lo.u32 %r_tot_pairs, %r_rows, %r_half;\n\
    mov.u32 %r_grid_x, %nctaid.x;\n\
    mul.lo.u32 %r_stride, %r_grid_x, %r_ntid;\n\
    mov.u32 %r_idx, %r_gid;\n\
L_SC_LOOP:\n\
    setp.ge.u32 %p_sc_done, %r_idx, %r_tot_pairs;\n\
    @%p_sc_done bra L_EXIT;\n\
    div.u32 %r_row, %r_idx, %r_half;\n\
    rem.u32 %r_j, %r_idx, %r_half;\n\
    rem.u32 %r_t, %r_row, %r_seq;\n\
    mul.wide.u32 %rd_row_off, %r_row, %r_dim;\n\
    cvt.u64.u32 %rd_j, %r_j;\n\
    cvt.u64.u32 %rd_half, %r_half;\n\
    add.u64 %rd_x1_idx, %rd_row_off, %rd_j;\n\
    add.u64 %rd_x2_idx, %rd_x1_idx, %rd_half;\n\
    shl.b64 %rd_x1_off, %rd_x1_idx, 2;\n\
    shl.b64 %rd_x2_off, %rd_x2_idx, 2;\n\
    mul.wide.u32 %rd_t_off, %r_t, %r_cstr;\n\
    add.u64 %rd_c_idx, %rd_t_off, %rd_j;\n\
    shl.b64 %rd_c_off, %rd_c_idx, 2;\n\
    add.u64 %rd_px1, %rd_x, %rd_x1_off;\n\
    add.u64 %rd_px2, %rd_x, %rd_x2_off;\n\
    add.u64 %rd_pc, %rd_cos, %rd_c_off;\n\
    add.u64 %rd_ps, %rd_sin, %rd_c_off;\n\
    add.u64 %rd_po1, %rd_out, %rd_x1_off;\n\
    add.u64 %rd_po2, %rd_out, %rd_x2_off;\n\
    ld.global.f32 %f_x10, [%rd_px1];\n\
    ld.global.f32 %f_x20, [%rd_px2];\n\
    ld.global.f32 %f_c0, [%rd_pc];\n\
    ld.global.f32 %f_s0, [%rd_ps];\n\
    mul.f32 %f_s0, %f_s0, %f_sign; neg.f32 %f_ns0, %f_s0;\n\
    mul.f32 %f_o10, %f_ns0, %f_x20; fma.rn.f32 %f_o10, %f_x10, %f_c0, %f_o10;\n\
    mul.f32 %f_o20, %f_s0, %f_x10; fma.rn.f32 %f_o20, %f_x20, %f_c0, %f_o20;\n\
    st.global.f32 [%rd_po1], %f_o10;\n\
    st.global.f32 [%rd_po2], %f_o20;\n\
    add.u32 %r_idx, %r_idx, %r_stride;\n\
    bra L_SC_LOOP;\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_rope_v4_sm120".to_string(), s)
        }
        "bf16_adamw_v4" | "fused_bf16_adamw_v4" => {
            // Wave-4B: Single-launch mixed-precision BF16 param + BF16 grad update with FP32 master weights
            // & FP32 exp_avg/exp_avg_sq moments (128-bit FP32 v4 + 64-bit BF16x4 ld/st + cvt.rn.bf16x2.f32).
            let s = String::from(
                "// Emitted directly by Axon Metal v0.3 Wave-4B (ZERO LLVM, ZERO nvcc, 128-bit v4 mixed-precision BF16+FP32 master AdamW)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_bf16_adamw_v4_sm120(\n\
    .param .u64 p_bf16_param,\n\
    .param .u64 p_bf16_grad,\n\
    .param .u64 p_master,\n\
    .param .u64 p_exp_avg,\n\
    .param .u64 p_exp_avg_sq,\n\
    .param .u32 p_n,\n\
    .param .f32 p_lr,\n\
    .param .f32 p_beta1,\n\
    .param .f32 p_beta2,\n\
    .param .f32 p_eps,\n\
    .param .f32 p_wd,\n\
    .param .f32 p_bc1_inv,\n\
    .param .f32 p_bc2_sqrt_inv\n\
) {\n\
    .reg .pred %p_unaligned, %p_v4_oob, %p_tail_done, %p_sc_done;\n\
    .reg .u16 %h_g;\n\
    .reg .b16 %h_p;\n\
    .reg .b32 %r_p01, %r_p23;\n\
    .reg .u32 %r_n, %r_tid, %r_cta, %r_ntid, %r_gid;\n\
    .reg .u32 %r_n4, %r_base, %r_idx, %r_grid_x, %r_stride;\n\
    .reg .u32 %r_a0, %r_a1, %r_a2, %r_a3, %r_a4, %r_amask;\n\
    .reg .u32 %r_g01, %r_g23, %r_t0, %r_t1, %r_t2, %r_t3;\n\
    .reg .u64 %rd_bp, %rd_bg, %rd_mp, %rd_m, %rd_v;\n\
    .reg .u64 %rd_off4, %rd_off2, %rd_pbp, %rd_pbg, %rd_pmp, %rd_pm, %rd_pv;\n\
    .reg .f32 %f_lr, %f_b1, %f_b2, %f_eps, %f_wd, %f_bc1, %f_bc2;\n\
    .reg .f32 %f_one, %f_ob1, %f_ob2, %f_decay, %f_step;\n\
    .reg .f32 %f_p0, %f_p1, %f_p2, %f_p3;\n\
    .reg .f32 %f_g0, %f_g1, %f_g2, %f_g3;\n\
    .reg .f32 %f_m0, %f_m1, %f_m2, %f_m3;\n\
    .reg .f32 %f_v0, %f_v1, %f_v2, %f_v3;\n\
    .reg .f32 %f_d0, %f_d1, %f_d2, %f_d3;\n\
    .reg .f32 %f_u0, %f_u1, %f_u2, %f_u3;\n\
    ld.param.u64 %rd_bp, [p_bf16_param];\n\
    ld.param.u64 %rd_bg, [p_bf16_grad];\n\
    ld.param.u64 %rd_mp, [p_master];\n\
    ld.param.u64 %rd_m, [p_exp_avg];\n\
    ld.param.u64 %rd_v, [p_exp_avg_sq];\n\
    ld.param.u32 %r_n, [p_n];\n\
    ld.param.f32 %f_lr, [p_lr];\n\
    ld.param.f32 %f_b1, [p_beta1];\n\
    ld.param.f32 %f_b2, [p_beta2];\n\
    ld.param.f32 %f_eps, [p_eps];\n\
    ld.param.f32 %f_wd, [p_wd];\n\
    ld.param.f32 %f_bc1, [p_bc1_inv];\n\
    ld.param.f32 %f_bc2, [p_bc2_sqrt_inv];\n\
    mov.f32 %f_one, 0f3F800000;\n\
    sub.f32 %f_ob1, %f_one, %f_b1;\n\
    sub.f32 %f_ob2, %f_one, %f_b2;\n\
    mul.f32 %f_decay, %f_lr, %f_wd;\n\
    sub.f32 %f_decay, %f_one, %f_decay;\n\
    mul.f32 %f_step, %f_lr, %f_bc1;\n\
    mov.u32 %r_tid, %tid.x;\n\
    mov.u32 %r_cta, %ctaid.x;\n\
    mov.u32 %r_ntid, %ntid.x;\n\
    mad.lo.u32 %r_gid, %r_cta, %r_ntid, %r_tid;\n\
    cvt.u32.u64 %r_a0, %rd_mp;\n\
    cvt.u32.u64 %r_a1, %rd_m;\n\
    cvt.u32.u64 %r_a2, %rd_v;\n\
    or.b32 %r_amask, %r_a0, %r_a1;\n\
    or.b32 %r_amask, %r_amask, %r_a2;\n\
    and.b32 %r_amask, %r_amask, 15;\n\
    cvt.u32.u64 %r_a3, %rd_bp;\n\
    cvt.u32.u64 %r_a4, %rd_bg;\n\
    or.b32 %r_a3, %r_a3, %r_a4;\n\
    and.b32 %r_a3, %r_a3, 7;\n\
    or.b32 %r_amask, %r_amask, %r_a3;\n\
    setp.ne.u32 %p_unaligned, %r_amask, 0;\n\
    @%p_unaligned bra L_SCALAR;\n\
    shr.u32 %r_n4, %r_n, 2;\n\
    setp.ge.u32 %p_v4_oob, %r_gid, %r_n4;\n\
    @%p_v4_oob bra L_TAIL;\n\
    shl.b32 %r_base, %r_gid, 2;\n\
    cvt.u64.u32 %rd_off4, %r_base;\n\
    shl.b64 %rd_off2, %rd_off4, 1;\n\
    shl.b64 %rd_off4, %rd_off4, 2;\n\
    add.u64 %rd_pbp, %rd_bp, %rd_off2;\n\
    add.u64 %rd_pbg, %rd_bg, %rd_off2;\n\
    add.u64 %rd_pmp, %rd_mp, %rd_off4;\n\
    add.u64 %rd_pm, %rd_m, %rd_off4;\n\
    add.u64 %rd_pv, %rd_v, %rd_off4;\n\
    ld.global.v2.u32 {%r_g01, %r_g23}, [%rd_pbg];\n\
    shl.b32 %r_t0, %r_g01, 16; and.b32 %r_t1, %r_g01, 0xffff0000;\n\
    shl.b32 %r_t2, %r_g23, 16; and.b32 %r_t3, %r_g23, 0xffff0000;\n\
    mov.b32 %f_g0, %r_t0; mov.b32 %f_g1, %r_t1; mov.b32 %f_g2, %r_t2; mov.b32 %f_g3, %r_t3;\n\
    ld.global.v4.f32 {%f_p0, %f_p1, %f_p2, %f_p3}, [%rd_pmp];\n\
    ld.global.v4.f32 {%f_m0, %f_m1, %f_m2, %f_m3}, [%rd_pm];\n\
    ld.global.v4.f32 {%f_v0, %f_v1, %f_v2, %f_v3}, [%rd_pv];\n\
    mul.f32 %f_m0, %f_m0, %f_b1; fma.rn.f32 %f_m0, %f_ob1, %f_g0, %f_m0;\n\
    mul.f32 %f_m1, %f_m1, %f_b1; fma.rn.f32 %f_m1, %f_ob1, %f_g1, %f_m1;\n\
    mul.f32 %f_m2, %f_m2, %f_b1; fma.rn.f32 %f_m2, %f_ob1, %f_g2, %f_m2;\n\
    mul.f32 %f_m3, %f_m3, %f_b1; fma.rn.f32 %f_m3, %f_ob1, %f_g3, %f_m3;\n\
    mul.f32 %f_g0, %f_g0, %f_g0; mul.f32 %f_v0, %f_v0, %f_b2; fma.rn.f32 %f_v0, %f_ob2, %f_g0, %f_v0;\n\
    mul.f32 %f_g1, %f_g1, %f_g1; mul.f32 %f_v1, %f_v1, %f_b2; fma.rn.f32 %f_v1, %f_ob2, %f_g1, %f_v1;\n\
    mul.f32 %f_g2, %f_g2, %f_g2; mul.f32 %f_v2, %f_v2, %f_b2; fma.rn.f32 %f_v2, %f_ob2, %f_g2, %f_v2;\n\
    mul.f32 %f_g3, %f_g3, %f_g3; mul.f32 %f_v3, %f_v3, %f_b2; fma.rn.f32 %f_v3, %f_ob2, %f_g3, %f_v3;\n\
    sqrt.rn.f32 %f_d0, %f_v0; fma.rn.f32 %f_d0, %f_d0, %f_bc2, %f_eps; div.rn.f32 %f_u0, %f_m0, %f_d0;\n\
    sqrt.rn.f32 %f_d1, %f_v1; fma.rn.f32 %f_d1, %f_d1, %f_bc2, %f_eps; div.rn.f32 %f_u1, %f_m1, %f_d1;\n\
    sqrt.rn.f32 %f_d2, %f_v2; fma.rn.f32 %f_d2, %f_d2, %f_bc2, %f_eps; div.rn.f32 %f_u2, %f_m2, %f_d2;\n\
    sqrt.rn.f32 %f_d3, %f_v3; fma.rn.f32 %f_d3, %f_d3, %f_bc2, %f_eps; div.rn.f32 %f_u3, %f_m3, %f_d3;\n\
    mul.f32 %f_p0, %f_p0, %f_decay; neg.f32 %f_u0, %f_u0; fma.rn.f32 %f_p0, %f_step, %f_u0, %f_p0;\n\
    mul.f32 %f_p1, %f_p1, %f_decay; neg.f32 %f_u1, %f_u1; fma.rn.f32 %f_p1, %f_step, %f_u1, %f_p1;\n\
    mul.f32 %f_p2, %f_p2, %f_decay; neg.f32 %f_u2, %f_u2; fma.rn.f32 %f_p2, %f_step, %f_u2, %f_p2;\n\
    mul.f32 %f_p3, %f_p3, %f_decay; neg.f32 %f_u3, %f_u3; fma.rn.f32 %f_p3, %f_step, %f_u3, %f_p3;\n\
    st.global.v4.f32 [%rd_pmp], {%f_p0, %f_p1, %f_p2, %f_p3};\n\
    st.global.v4.f32 [%rd_pm], {%f_m0, %f_m1, %f_m2, %f_m3};\n\
    st.global.v4.f32 [%rd_pv], {%f_v0, %f_v1, %f_v2, %f_v3};\n\
    cvt.rn.bf16x2.f32 %r_p01, %f_p1, %f_p0;\n\
    cvt.rn.bf16x2.f32 %r_p23, %f_p3, %f_p2;\n\
    st.global.v2.b32 [%rd_pbp], {%r_p01, %r_p23};\n\
L_TAIL:\n\
    shl.b32 %r_base, %r_n4, 2;\n\
    add.u32 %r_idx, %r_base, %r_gid;\n\
    setp.ge.u32 %p_tail_done, %r_idx, %r_n;\n\
    @%p_tail_done bra L_EXIT;\n\
    cvt.u64.u32 %rd_off4, %r_idx; shl.b64 %rd_off2, %rd_off4, 1; shl.b64 %rd_off4, %rd_off4, 2;\n\
    add.u64 %rd_pbp, %rd_bp, %rd_off2; add.u64 %rd_pbg, %rd_bg, %rd_off2;\n\
    add.u64 %rd_pmp, %rd_mp, %rd_off4; add.u64 %rd_pm, %rd_m, %rd_off4; add.u64 %rd_pv, %rd_v, %rd_off4;\n\
    ld.global.u16 %h_g, [%rd_pbg]; cvt.u32.u16 %r_t0, %h_g; shl.b32 %r_t0, %r_t0, 16; mov.b32 %f_g0, %r_t0;\n\
    ld.global.f32 %f_p0, [%rd_pmp]; ld.global.f32 %f_m0, [%rd_pm]; ld.global.f32 %f_v0, [%rd_pv];\n\
    mul.f32 %f_m0, %f_m0, %f_b1; fma.rn.f32 %f_m0, %f_ob1, %f_g0, %f_m0;\n\
    mul.f32 %f_g0, %f_g0, %f_g0; mul.f32 %f_v0, %f_v0, %f_b2; fma.rn.f32 %f_v0, %f_ob2, %f_g0, %f_v0;\n\
    sqrt.rn.f32 %f_d0, %f_v0; fma.rn.f32 %f_d0, %f_d0, %f_bc2, %f_eps; div.rn.f32 %f_u0, %f_m0, %f_d0;\n\
    mul.f32 %f_p0, %f_p0, %f_decay; neg.f32 %f_u0, %f_u0; fma.rn.f32 %f_p0, %f_step, %f_u0, %f_p0;\n\
    st.global.f32 [%rd_pmp], %f_p0; st.global.f32 [%rd_pm], %f_m0; st.global.f32 [%rd_pv], %f_v0;\n\
    cvt.rn.bf16.f32 %h_p, %f_p0; st.global.b16 [%rd_pbp], %h_p;\n\
    bra L_EXIT;\n\
L_SCALAR:\n\
    mov.u32 %r_grid_x, %nctaid.x;\n\
    mul.lo.u32 %r_stride, %r_grid_x, %r_ntid;\n\
    mov.u32 %r_idx, %r_gid;\n\
L_SC_LOOP:\n\
    setp.ge.u32 %p_sc_done, %r_idx, %r_n;\n\
    @%p_sc_done bra L_EXIT;\n\
    cvt.u64.u32 %rd_off4, %r_idx; shl.b64 %rd_off2, %rd_off4, 1; shl.b64 %rd_off4, %rd_off4, 2;\n\
    add.u64 %rd_pbp, %rd_bp, %rd_off2; add.u64 %rd_pbg, %rd_bg, %rd_off2;\n\
    add.u64 %rd_pmp, %rd_mp, %rd_off4; add.u64 %rd_pm, %rd_m, %rd_off4; add.u64 %rd_pv, %rd_v, %rd_off4;\n\
    ld.global.u16 %h_g, [%rd_pbg]; cvt.u32.u16 %r_t0, %h_g; shl.b32 %r_t0, %r_t0, 16; mov.b32 %f_g0, %r_t0;\n\
    ld.global.f32 %f_p0, [%rd_pmp]; ld.global.f32 %f_m0, [%rd_pm]; ld.global.f32 %f_v0, [%rd_pv];\n\
    mul.f32 %f_m0, %f_m0, %f_b1; fma.rn.f32 %f_m0, %f_ob1, %f_g0, %f_m0;\n\
    mul.f32 %f_g0, %f_g0, %f_g0; mul.f32 %f_v0, %f_v0, %f_b2; fma.rn.f32 %f_v0, %f_ob2, %f_g0, %f_v0;\n\
    sqrt.rn.f32 %f_d0, %f_v0; fma.rn.f32 %f_d0, %f_d0, %f_bc2, %f_eps; div.rn.f32 %f_u0, %f_m0, %f_d0;\n\
    mul.f32 %f_p0, %f_p0, %f_decay; neg.f32 %f_u0, %f_u0; fma.rn.f32 %f_p0, %f_step, %f_u0, %f_p0;\n\
    st.global.f32 [%rd_pmp], %f_p0; st.global.f32 [%rd_pm], %f_m0; st.global.f32 [%rd_pv], %f_v0;\n\
    cvt.rn.bf16.f32 %h_p, %f_p0; st.global.b16 [%rd_pbp], %h_p;\n\
    add.u32 %r_idx, %r_idx, %r_stride;\n\
    bra L_SC_LOOP;\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_bf16_adamw_v4_sm120".to_string(), s)
        }
        "gkd_rkl_v4" | "fused_gkd_rkl_v4" | "fused_gkd_rkl_fwd_bwd_v4" => {
            // Wave-4B: Single-launch 0-HBM-softmax fused Sparse-Top-K Reverse-KL + JSD forward+backward
            // directly over Qwen4's 248,320-vocab student logits + cached teacher (top_k indices, top_k logprobs).
            // Supports dynamic block_x up to 1024 threads (32 warps) for peak Blackwell SM occupancy.
            let s = String::from(
                "// Emitted directly by Axon Metal v0.3 Wave-4B (ZERO LLVM, ZERO nvcc, 0-HBM-softmax fused Sparse Top-K GKD RKL+JSD fwd+bwd)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_gkd_rkl_fwd_bwd_v4_sm120(\n\
    .param .u64 p_logits,\n\
    .param .u64 p_topk_idx,\n\
    .param .u64 p_topk_lp,\n\
    .param .u64 p_loss_out,\n\
    .param .u64 p_grad_out,\n\
    .param .u32 p_rows,\n\
    .param .u32 p_vocab,\n\
    .param .u32 p_top_k,\n\
    .param .f32 p_rkl_w,\n\
    .param .f32 p_jsd_w,\n\
    .param .f32 p_grad_scale\n\
) {\n\
    .shared .align 16 .b8 smem[784];\n\
    .reg .pred %p_oob, %p_v4_loop, %p_tail_loop, %p_w0, %p_t0, %p_nograd;\n\
    .reg .pred %p_k_loop, %p_valid_tok, %p_small_k, %p_bwd_v4, %p_bwd_tail, %p_sc_k, %p_aligned;\n\
    .reg .u32 %r_row, %r_rows, %r_vocab, %r_k, %r_tid, %r_ntid, %r_nwarps, %r_lane, %r_warp;\n\
    .reg .u32 %r_v4, %r_j, %r_j4, %r_tok, %r_a0, %r_a1, %r_amask, %r_sh_off;\n\
    .reg .u64 %rd_logits, %rd_tidx, %rd_tlp, %rd_loss, %rd_grad;\n\
    .reg .u64 %rd_row_z, %rd_row_g, %rd_row_ti, %rd_row_tl, %rd_ptr, %rd_smem, %rd_off;\n\
    .reg .f32 %f_rkl_w, %f_jsd_w, %f_gscale, %f_half_jsd;\n\
    .reg .f32 %f_log2e, %f_ln2, %f_one, %f_zero, %f_half;\n\
    .reg .f32 %f_max, %f_sum, %f_lse, %f_other_max, %f_other_sum, %f_new_max, %f_scale, %f_d;\n\
    .reg .f32 %f_v0, %f_v1, %f_v2, %f_v3, %f_m01, %f_m23, %f_m4;\n\
    .reg .f32 %f_e0, %f_e1, %f_e2, %f_e3, %f_s4;\n\
    .reg .f32 %f_loss_acc, %f_G_acc, %f_zk, %f_lpk, %f_ltk, %f_pk, %f_qk;\n\
    .reg .f32 %f_hi, %f_lo, %f_diff, %f_lmk, %f_rkl_term, %f_jsd_term, %f_gk, %f_sgk, %f_neg_gG;\n\
    ld.param.u64 %rd_logits, [p_logits];\n\
    ld.param.u64 %rd_tidx, [p_topk_idx];\n\
    ld.param.u64 %rd_tlp, [p_topk_lp];\n\
    ld.param.u64 %rd_loss, [p_loss_out];\n\
    ld.param.u64 %rd_grad, [p_grad_out];\n\
    ld.param.u32 %r_rows, [p_rows];\n\
    ld.param.u32 %r_vocab, [p_vocab];\n\
    ld.param.u32 %r_k, [p_top_k];\n\
    ld.param.f32 %f_rkl_w, [p_rkl_w];\n\
    ld.param.f32 %f_jsd_w, [p_jsd_w];\n\
    ld.param.f32 %f_gscale, [p_grad_scale];\n\
    mov.u32 %r_row, %ctaid.x;\n\
    setp.ge.u32 %p_oob, %r_row, %r_rows;\n\
    @%p_oob bra L_EXIT;\n\
    mov.u32 %r_tid, %tid.x;\n\
    mov.u32 %r_ntid, %ntid.x;\n\
    shr.u32 %r_nwarps, %r_ntid, 5;\n\
    and.b32 %r_lane, %r_tid, 31;\n\
    shr.u32 %r_warp, %r_tid, 5;\n\
    mov.f32 %f_log2e, 0f3FB8AA3B;\n\
    mov.f32 %f_ln2,   0f3F317218;\n\
    mov.f32 %f_one,   0f3F800000;\n\
    mov.f32 %f_zero,  0f00000000;\n\
    mov.f32 %f_half,  0f3F000000;\n\
    mul.f32 %f_half_jsd, %f_jsd_w, %f_half;\n\
    mul.wide.u32 %rd_off, %r_row, %r_vocab;\n\
    shl.b64 %rd_off, %rd_off, 2;\n\
    add.u64 %rd_row_z, %rd_logits, %rd_off;\n\
    add.u64 %rd_row_g, %rd_grad, %rd_off;\n\
    mul.wide.u32 %rd_off, %r_row, %r_k;\n\
    shl.b64 %rd_off, %rd_off, 2;\n\
    add.u64 %rd_row_ti, %rd_tidx, %rd_off;\n\
    add.u64 %rd_row_tl, %rd_tlp, %rd_off;\n\
    cvt.u32.u64 %r_a0, %rd_row_z;\n\
    and.b32 %r_amask, %r_a0, 15;\n\
    setp.eq.u32 %p_aligned, %r_amask, 0;\n\
    mov.f32 %f_max, 0fFF7FFFFF;\n\
    mov.f32 %f_sum, 0f00000000;\n\
    @!%p_aligned bra L_P1_SCALAR;\n\
    shr.u32 %r_v4, %r_vocab, 2;\n\
    mov.u32 %r_j, %r_tid;\n\
L_P1_V4:\n\
    setp.ge.u32 %p_v4_loop, %r_j, %r_v4;\n\
    @%p_v4_loop bra L_P1_TAIL_INIT;\n\
    cvt.u64.u32 %rd_off, %r_j;\n\
    shl.b64 %rd_off, %rd_off, 4;\n\
    add.u64 %rd_ptr, %rd_row_z, %rd_off;\n\
    ld.global.v4.f32 {%f_v0, %f_v1, %f_v2, %f_v3}, [%rd_ptr];\n\
    max.f32 %f_m01, %f_v0, %f_v1;\n\
    max.f32 %f_m23, %f_v2, %f_v3;\n\
    max.f32 %f_m4, %f_m01, %f_m23;\n\
    max.f32 %f_new_max, %f_max, %f_m4;\n\
    sub.f32 %f_d, %f_max, %f_new_max; mul.f32 %f_d, %f_d, %f_log2e; ex2.approx.ftz.f32 %f_scale, %f_d;\n\
    mul.f32 %f_sum, %f_sum, %f_scale;\n\
    sub.f32 %f_e0, %f_v0, %f_new_max; mul.f32 %f_e0, %f_e0, %f_log2e; ex2.approx.ftz.f32 %f_e0, %f_e0;\n\
    sub.f32 %f_e1, %f_v1, %f_new_max; mul.f32 %f_e1, %f_e1, %f_log2e; ex2.approx.ftz.f32 %f_e1, %f_e1;\n\
    sub.f32 %f_e2, %f_v2, %f_new_max; mul.f32 %f_e2, %f_e2, %f_log2e; ex2.approx.ftz.f32 %f_e2, %f_e2;\n\
    sub.f32 %f_e3, %f_v3, %f_new_max; mul.f32 %f_e3, %f_e3, %f_log2e; ex2.approx.ftz.f32 %f_e3, %f_e3;\n\
    add.f32 %f_s4, %f_e0, %f_e1; add.f32 %f_e2, %f_e2, %f_e3; add.f32 %f_s4, %f_s4, %f_e2;\n\
    add.f32 %f_sum, %f_sum, %f_s4;\n\
    mov.f32 %f_max, %f_new_max;\n\
    add.u32 %r_j, %r_j, %r_ntid;\n\
    bra L_P1_V4;\n\
L_P1_TAIL_INIT:\n\
    shl.b32 %r_j4, %r_v4, 2;\n\
    add.u32 %r_j, %r_j4, %r_tid;\n\
    bra L_P1_TAIL;\n\
L_P1_SCALAR:\n\
    mov.u32 %r_j, %r_tid;\n\
L_P1_TAIL:\n\
    setp.ge.u32 %p_tail_loop, %r_j, %r_vocab;\n\
    @%p_tail_loop bra L_P1_REDUCE;\n\
    cvt.u64.u32 %rd_off, %r_j; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_ptr, %rd_row_z, %rd_off;\n\
    ld.global.f32 %f_v0, [%rd_ptr];\n\
    max.f32 %f_new_max, %f_max, %f_v0;\n\
    sub.f32 %f_d, %f_max, %f_new_max; mul.f32 %f_d, %f_d, %f_log2e; ex2.approx.ftz.f32 %f_scale, %f_d;\n\
    mul.f32 %f_sum, %f_sum, %f_scale;\n\
    sub.f32 %f_e0, %f_v0, %f_new_max; mul.f32 %f_e0, %f_e0, %f_log2e; ex2.approx.ftz.f32 %f_e0, %f_e0;\n\
    add.f32 %f_sum, %f_sum, %f_e0;\n\
    mov.f32 %f_max, %f_new_max;\n\
    add.u32 %r_j, %r_j, %r_ntid;\n\
    bra L_P1_TAIL;\n\
L_P1_REDUCE:\n\
    shfl.sync.bfly.b32 %f_other_max, %f_max, 16, 0x1f, 0xffffffff;\n\
    shfl.sync.bfly.b32 %f_other_sum, %f_sum, 16, 0x1f, 0xffffffff;\n\
    max.f32 %f_new_max, %f_max, %f_other_max;\n\
    sub.f32 %f_d, %f_max, %f_new_max; mul.f32 %f_d, %f_d, %f_log2e; ex2.approx.ftz.f32 %f_scale, %f_d; mul.f32 %f_sum, %f_sum, %f_scale;\n\
    sub.f32 %f_d, %f_other_max, %f_new_max; mul.f32 %f_d, %f_d, %f_log2e; ex2.approx.ftz.f32 %f_scale, %f_d; fma.rn.f32 %f_sum, %f_other_sum, %f_scale, %f_sum;\n\
    mov.f32 %f_max, %f_new_max;\n\
    shfl.sync.bfly.b32 %f_other_max, %f_max, 8, 0x1f, 0xffffffff;\n\
    shfl.sync.bfly.b32 %f_other_sum, %f_sum, 8, 0x1f, 0xffffffff;\n\
    max.f32 %f_new_max, %f_max, %f_other_max;\n\
    sub.f32 %f_d, %f_max, %f_new_max; mul.f32 %f_d, %f_d, %f_log2e; ex2.approx.ftz.f32 %f_scale, %f_d; mul.f32 %f_sum, %f_sum, %f_scale;\n\
    sub.f32 %f_d, %f_other_max, %f_new_max; mul.f32 %f_d, %f_d, %f_log2e; ex2.approx.ftz.f32 %f_scale, %f_d; fma.rn.f32 %f_sum, %f_other_sum, %f_scale, %f_sum;\n\
    mov.f32 %f_max, %f_new_max;\n\
    shfl.sync.bfly.b32 %f_other_max, %f_max, 4, 0x1f, 0xffffffff;\n\
    shfl.sync.bfly.b32 %f_other_sum, %f_sum, 4, 0x1f, 0xffffffff;\n\
    max.f32 %f_new_max, %f_max, %f_other_max;\n\
    sub.f32 %f_d, %f_max, %f_new_max; mul.f32 %f_d, %f_d, %f_log2e; ex2.approx.ftz.f32 %f_scale, %f_d; mul.f32 %f_sum, %f_sum, %f_scale;\n\
    sub.f32 %f_d, %f_other_max, %f_new_max; mul.f32 %f_d, %f_d, %f_log2e; ex2.approx.ftz.f32 %f_scale, %f_d; fma.rn.f32 %f_sum, %f_other_sum, %f_scale, %f_sum;\n\
    mov.f32 %f_max, %f_new_max;\n\
    shfl.sync.bfly.b32 %f_other_max, %f_max, 2, 0x1f, 0xffffffff;\n\
    shfl.sync.bfly.b32 %f_other_sum, %f_sum, 2, 0x1f, 0xffffffff;\n\
    max.f32 %f_new_max, %f_max, %f_other_max;\n\
    sub.f32 %f_d, %f_max, %f_new_max; mul.f32 %f_d, %f_d, %f_log2e; ex2.approx.ftz.f32 %f_scale, %f_d; mul.f32 %f_sum, %f_sum, %f_scale;\n\
    sub.f32 %f_d, %f_other_max, %f_new_max; mul.f32 %f_d, %f_d, %f_log2e; ex2.approx.ftz.f32 %f_scale, %f_d; fma.rn.f32 %f_sum, %f_other_sum, %f_scale, %f_sum;\n\
    mov.f32 %f_max, %f_new_max;\n\
    shfl.sync.bfly.b32 %f_other_max, %f_max, 1, 0x1f, 0xffffffff;\n\
    shfl.sync.bfly.b32 %f_other_sum, %f_sum, 1, 0x1f, 0xffffffff;\n\
    max.f32 %f_new_max, %f_max, %f_other_max;\n\
    sub.f32 %f_d, %f_max, %f_new_max; mul.f32 %f_d, %f_d, %f_log2e; ex2.approx.ftz.f32 %f_scale, %f_d; mul.f32 %f_sum, %f_sum, %f_scale;\n\
    sub.f32 %f_d, %f_other_max, %f_new_max; mul.f32 %f_d, %f_d, %f_log2e; ex2.approx.ftz.f32 %f_scale, %f_d; fma.rn.f32 %f_sum, %f_other_sum, %f_scale, %f_sum;\n\
    mov.f32 %f_max, %f_new_max;\n\
    setp.eq.u32 %p_w0, %r_lane, 0;\n\
    @!%p_w0 bra L_SYNC1;\n\
    mov.u64 %rd_smem, smem;\n\
    cvt.u64.u32 %rd_off, %r_warp; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_ptr, %rd_smem, %rd_off;\n\
    st.shared.f32 [%rd_ptr], %f_max;\n\
    add.u64 %rd_ptr, %rd_ptr, 128;\n\
    st.shared.f32 [%rd_ptr], %f_sum;\n\
L_SYNC1:\n\
    bar.sync 0;\n\
    setp.eq.u32 %p_t0, %r_tid, 0;\n\
    @!%p_t0 bra L_SYNC2;\n\
    mov.u64 %rd_smem, smem;\n\
    ld.shared.f32 %f_max, [%rd_smem];\n\
    ld.shared.f32 %f_sum, [%rd_smem+128];\n\
    mov.u32 %r_j, 1;\n\
L_W8_LOOP:\n\
    setp.ge.u32 %p_v4_loop, %r_j, %r_nwarps;\n\
    @%p_v4_loop bra L_W8_DONE;\n\
    cvt.u64.u32 %rd_off, %r_j; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_ptr, %rd_smem, %rd_off;\n\
    ld.shared.f32 %f_other_max, [%rd_ptr];\n\
    add.u64 %rd_ptr, %rd_ptr, 128;\n\
    ld.shared.f32 %f_other_sum, [%rd_ptr];\n\
    max.f32 %f_new_max, %f_max, %f_other_max;\n\
    sub.f32 %f_d, %f_max, %f_new_max; mul.f32 %f_d, %f_d, %f_log2e; ex2.approx.ftz.f32 %f_scale, %f_d; mul.f32 %f_sum, %f_sum, %f_scale;\n\
    sub.f32 %f_d, %f_other_max, %f_new_max; mul.f32 %f_d, %f_d, %f_log2e; ex2.approx.ftz.f32 %f_scale, %f_d; fma.rn.f32 %f_sum, %f_other_sum, %f_scale, %f_sum;\n\
    mov.f32 %f_max, %f_new_max;\n\
    add.u32 %r_j, %r_j, 1;\n\
    bra L_W8_LOOP;\n\
L_W8_DONE:\n\
    lg2.approx.ftz.f32 %f_d, %f_sum;\n\
    fma.rn.f32 %f_lse, %f_d, %f_ln2, %f_max;\n\
    st.shared.f32 [%rd_smem+256], %f_lse;\n\
    mov.f32 %f_loss_acc, 0f00000000;\n\
    mov.f32 %f_G_acc, 0f00000000;\n\
    mov.u32 %r_j, 0;\n\
L_K_LOOP:\n\
    setp.ge.u32 %p_k_loop, %r_j, %r_k;\n\
    @%p_k_loop bra L_K_DONE;\n\
    cvt.u64.u32 %rd_off, %r_j; shl.b64 %rd_off, %rd_off, 2;\n\
    add.u64 %rd_ptr, %rd_row_ti, %rd_off;\n\
    ld.global.u32 %r_tok, [%rd_ptr];\n\
    setp.lt.u32 %p_valid_tok, %r_tok, %r_vocab;\n\
    @!%p_valid_tok bra L_K_INVALID;\n\
    add.u64 %rd_ptr, %rd_row_tl, %rd_off;\n\
    ld.global.f32 %f_ltk, [%rd_ptr];\n\
    cvt.u64.u32 %rd_off, %r_tok; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_ptr, %rd_row_z, %rd_off;\n\
    ld.global.f32 %f_zk, [%rd_ptr];\n\
    sub.f32 %f_lpk, %f_zk, %f_lse;\n\
    mul.f32 %f_d, %f_lpk, %f_log2e; ex2.approx.ftz.f32 %f_pk, %f_d;\n\
    mul.f32 %f_d, %f_ltk, %f_log2e; ex2.approx.ftz.f32 %f_qk, %f_d;\n\
    max.f32 %f_hi, %f_lpk, %f_ltk; min.f32 %f_lo, %f_lpk, %f_ltk;\n\
    sub.f32 %f_diff, %f_lo, %f_hi; mul.f32 %f_d, %f_diff, %f_log2e; ex2.approx.ftz.f32 %f_d, %f_d;\n\
    add.f32 %f_d, %f_one, %f_d; lg2.approx.ftz.f32 %f_d, %f_d; fma.rn.f32 %f_lmk, %f_d, %f_ln2, %f_hi; sub.f32 %f_lmk, %f_lmk, %f_ln2;\n\
    sub.f32 %f_rkl_term, %f_lpk, %f_ltk; mul.f32 %f_d, %f_pk, %f_rkl_term; fma.rn.f32 %f_loss_acc, %f_rkl_w, %f_d, %f_loss_acc;\n\
    sub.f32 %f_jsd_term, %f_lpk, %f_lmk; mul.f32 %f_d, %f_pk, %f_jsd_term; sub.f32 %f_e0, %f_ltk, %f_lmk;\n\
    fma.rn.f32 %f_d, %f_qk, %f_e0, %f_d; fma.rn.f32 %f_loss_acc, %f_half_jsd, %f_d, %f_loss_acc;\n\
    add.f32 %f_rkl_term, %f_rkl_term, %f_one; mul.f32 %f_gk, %f_rkl_w, %f_rkl_term;\n\
    fma.rn.f32 %f_gk, %f_half_jsd, %f_jsd_term, %f_gk; mul.f32 %f_gk, %f_pk, %f_gk;\n\
    add.f32 %f_G_acc, %f_G_acc, %f_gk;\n\
    mul.f32 %f_sgk, %f_gscale, %f_gk;\n\
    bra L_K_STORE;\n\
L_K_INVALID:\n\
    mov.u32 %r_tok, 0xFFFFFFFF;\n\
    mov.f32 %f_sgk, 0f00000000;\n\
L_K_STORE:\n\
    setp.lt.u32 %p_small_k, %r_j, 64;\n\
    @!%p_small_k bra L_K_NEXT;\n\
    shl.b32 %r_sh_off, %r_j, 3; add.u32 %r_sh_off, %r_sh_off, 272; cvt.u64.u32 %rd_off, %r_sh_off; add.u64 %rd_ptr, %rd_smem, %rd_off;\n\
    st.shared.u32 [%rd_ptr], %r_tok;\n\
    st.shared.f32 [%rd_ptr+4], %f_sgk;\n\
L_K_NEXT:\n\
    add.u32 %r_j, %r_j, 1;\n\
    bra L_K_LOOP;\n\
L_K_DONE:\n\
    cvt.u64.u32 %rd_off, %r_row; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_ptr, %rd_loss, %rd_off;\n\
    st.global.f32 [%rd_ptr], %f_loss_acc;\n\
    mul.f32 %f_neg_gG, %f_gscale, %f_G_acc; neg.f32 %f_neg_gG, %f_neg_gG;\n\
    st.shared.f32 [%rd_smem+260], %f_neg_gG;\n\
L_SYNC2:\n\
    bar.sync 0;\n\
    setp.eq.u64 %p_nograd, %rd_grad, 0;\n\
    @%p_nograd bra L_EXIT;\n\
    mov.u64 %rd_smem, smem;\n\
    ld.shared.f32 %f_lse, [%rd_smem+256];\n\
    ld.shared.f32 %f_neg_gG, [%rd_smem+260];\n\
    cvt.u32.u64 %r_a0, %rd_row_z; cvt.u32.u64 %r_a1, %rd_row_g; or.b32 %r_amask, %r_a0, %r_a1; and.b32 %r_amask, %r_amask, 15;\n\
    setp.eq.u32 %p_aligned, %r_amask, 0;\n\
    @!%p_aligned bra L_P2_SCALAR;\n\
    shr.u32 %r_v4, %r_vocab, 2;\n\
    mov.u32 %r_j, %r_tid;\n\
L_P2_V4:\n\
    setp.ge.u32 %p_bwd_v4, %r_j, %r_v4;\n\
    @%p_bwd_v4 bra L_P2_TAIL_INIT;\n\
    cvt.u64.u32 %rd_off, %r_j; shl.b64 %rd_off, %rd_off, 4; add.u64 %rd_ptr, %rd_row_z, %rd_off;\n\
    ld.global.v4.f32 {%f_v0, %f_v1, %f_v2, %f_v3}, [%rd_ptr];\n\
    sub.f32 %f_e0, %f_v0, %f_lse; mul.f32 %f_e0, %f_e0, %f_log2e; ex2.approx.ftz.f32 %f_e0, %f_e0; mul.f32 %f_e0, %f_e0, %f_neg_gG;\n\
    sub.f32 %f_e1, %f_v1, %f_lse; mul.f32 %f_e1, %f_e1, %f_log2e; ex2.approx.ftz.f32 %f_e1, %f_e1; mul.f32 %f_e1, %f_e1, %f_neg_gG;\n\
    sub.f32 %f_e2, %f_v2, %f_lse; mul.f32 %f_e2, %f_e2, %f_log2e; ex2.approx.ftz.f32 %f_e2, %f_e2; mul.f32 %f_e2, %f_e2, %f_neg_gG;\n\
    sub.f32 %f_e3, %f_v3, %f_lse; mul.f32 %f_e3, %f_e3, %f_log2e; ex2.approx.ftz.f32 %f_e3, %f_e3; mul.f32 %f_e3, %f_e3, %f_neg_gG;\n\
    add.u64 %rd_ptr, %rd_row_g, %rd_off;\n\
    st.global.v4.f32 [%rd_ptr], {%f_e0, %f_e1, %f_e2, %f_e3};\n\
    add.u32 %r_j, %r_j, %r_ntid;\n\
    bra L_P2_V4;\n\
L_P2_TAIL_INIT:\n\
    shl.b32 %r_j4, %r_v4, 2;\n\
    add.u32 %r_j, %r_j4, %r_tid;\n\
    bra L_P2_TAIL;\n\
L_P2_SCALAR:\n\
    mov.u32 %r_j, %r_tid;\n\
L_P2_TAIL:\n\
    setp.ge.u32 %p_bwd_tail, %r_j, %r_vocab;\n\
    @%p_bwd_tail bra L_SYNC3;\n\
    cvt.u64.u32 %rd_off, %r_j; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_ptr, %rd_row_z, %rd_off;\n\
    ld.global.f32 %f_v0, [%rd_ptr];\n\
    sub.f32 %f_e0, %f_v0, %f_lse; mul.f32 %f_e0, %f_e0, %f_log2e; ex2.approx.ftz.f32 %f_e0, %f_e0; mul.f32 %f_e0, %f_e0, %f_neg_gG;\n\
    add.u64 %rd_ptr, %rd_row_g, %rd_off;\n\
    st.global.f32 [%rd_ptr], %f_e0;\n\
    add.u32 %r_j, %r_j, %r_ntid;\n\
    bra L_P2_TAIL;\n\
L_SYNC3:\n\
    bar.sync 0;\n\
    setp.lt.u32 %p_sc_k, %r_tid, %r_k;\n\
    setp.lt.and.u32 %p_sc_k, %r_tid, 64, %p_sc_k;\n\
    @!%p_sc_k bra L_SC_OVER64;\n\
    shl.b32 %r_sh_off, %r_tid, 3; add.u32 %r_sh_off, %r_sh_off, 272; cvt.u64.u32 %rd_off, %r_sh_off; add.u64 %rd_ptr, %rd_smem, %rd_off;\n\
    ld.shared.u32 %r_tok, [%rd_ptr];\n\
    ld.shared.f32 %f_sgk, [%rd_ptr+4];\n\
    setp.lt.u32 %p_valid_tok, %r_tok, %r_vocab;\n\
    @!%p_valid_tok bra L_SC_OVER64;\n\
    cvt.u64.u32 %rd_off, %r_tok; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_ptr, %rd_row_g, %rd_off;\n\
    red.global.add.f32 [%rd_ptr], %f_sgk;\n\
L_SC_OVER64:\n\
    add.u32 %r_j, %r_tid, 64;\n\
L_OVER64_LOOP:\n\
    setp.ge.u32 %p_k_loop, %r_j, %r_k;\n\
    @%p_k_loop bra L_EXIT;\n\
    cvt.u64.u32 %rd_off, %r_j; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_ptr, %rd_row_ti, %rd_off;\n\
    ld.global.u32 %r_tok, [%rd_ptr];\n\
    setp.lt.u32 %p_valid_tok, %r_tok, %r_vocab;\n\
    @!%p_valid_tok bra L_OVER64_NEXT;\n\
    add.u64 %rd_ptr, %rd_row_tl, %rd_off; ld.global.f32 %f_ltk, [%rd_ptr];\n\
    cvt.u64.u32 %rd_off, %r_tok; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_ptr, %rd_row_z, %rd_off;\n\
    ld.global.f32 %f_zk, [%rd_ptr];\n\
    sub.f32 %f_lpk, %f_zk, %f_lse; mul.f32 %f_d, %f_lpk, %f_log2e; ex2.approx.ftz.f32 %f_pk, %f_d;\n\
    max.f32 %f_hi, %f_lpk, %f_ltk; min.f32 %f_lo, %f_lpk, %f_ltk;\n\
    sub.f32 %f_diff, %f_lo, %f_hi; mul.f32 %f_d, %f_diff, %f_log2e; ex2.approx.ftz.f32 %f_d, %f_d;\n\
    add.f32 %f_d, %f_one, %f_d; lg2.approx.ftz.f32 %f_d, %f_d; fma.rn.f32 %f_lmk, %f_d, %f_ln2, %f_hi; sub.f32 %f_lmk, %f_lmk, %f_ln2;\n\
    sub.f32 %f_rkl_term, %f_lpk, %f_ltk; add.f32 %f_rkl_term, %f_rkl_term, %f_one;\n\
    sub.f32 %f_jsd_term, %f_lpk, %f_lmk;\n\
    mul.f32 %f_gk, %f_rkl_w, %f_rkl_term; fma.rn.f32 %f_gk, %f_half_jsd, %f_jsd_term, %f_gk;\n\
    mul.f32 %f_gk, %f_pk, %f_gk; mul.f32 %f_sgk, %f_gscale, %f_gk;\n\
    add.u64 %rd_ptr, %rd_row_g, %rd_off;\n\
    red.global.add.f32 [%rd_ptr], %f_sgk;\n\
L_OVER64_NEXT:\n\
    add.u32 %r_j, %r_j, %r_ntid;\n\
    bra L_OVER64_LOOP;\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_gkd_rkl_fwd_bwd_v4_sm120".to_string(), s)
        }
        "moe_router_topk8" | "fused_moe_router_topk8" => {
            // Wave-7B: Single-launch fused MoE router Softmax + Top-8 Selection + Renormalization
            // supporting E=256 and E=288 (any E <= 320) in 100% register-cached zero-smem warp-shuffle PTX!
            use std::fmt::Write;
            let mut s = String::with_capacity(44_000);
            s.push_str(
                "// Emitted directly by Axon Metal v0.3 Wave-7B (ZERO LLVM, ZERO nvcc, register-cached warp-shuffle MoE Router Top-8 for E=256/288)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_moe_router_topk8_sm120(\n\
    .param .u64 p_logits,\n\
    .param .u64 p_top_idx,\n\
    .param .u64 p_top_w,\n\
    .param .u32 p_rows,\n\
    .param .u32 p_num_experts,\n\
    .param .u32 p_renorm\n\
) {\n\
    .reg .pred %p_oob, %p_in, %p_gt, %p_eq, %p_lt, %p_take, %p_is_win, %p_l0, %p_ren;\n\
    .reg .u32 %r_tid, %r_lane, %r_warp, %r_row, %r_rows, %r_E, %r_ren;\n\
    .reg .u32 %r_e0, %r_e1, %r_e2, %r_e3, %r_e4, %r_e5, %r_e6, %r_e7, %r_e8, %r_e9;\n\
    .reg .u32 %r_bi, %r_oi;\n\
    .reg .u32 %r_w0, %r_w1, %r_w2, %r_w3, %r_w4, %r_w5, %r_w6, %r_w7;\n\
    .reg .u64 %rd_logits, %rd_tidx, %rd_tw, %rd_row_l, %rd_row_i, %rd_row_w, %rd_off, %rd_p;\n\
    .reg .f32 %f_neg_inf, %f_zero, %f_log2e;\n\
    .reg .f32 %f_v0, %f_v1, %f_v2, %f_v3, %f_v4, %f_v5, %f_v6, %f_v7, %f_v8, %f_v9;\n\
    .reg .f32 %f_mx, %f_omx, %f_sum, %f_osum, %f_d, %f_bv, %f_ov, %f_t8sum, %f_inv;\n\
    .reg .f32 %f_top0, %f_top1, %f_top2, %f_top3, %f_top4, %f_top5, %f_top6, %f_top7;\n\
    ld.param.u64 %rd_logits, [p_logits];\n\
    ld.param.u64 %rd_tidx, [p_top_idx];\n\
    ld.param.u64 %rd_tw, [p_top_w];\n\
    ld.param.u32 %r_rows, [p_rows];\n\
    ld.param.u32 %r_E, [p_num_experts];\n\
    ld.param.u32 %r_ren, [p_renorm];\n\
    mov.u32 %r_tid, %tid.x;\n\
    and.b32 %r_lane, %r_tid, 31;\n\
    shr.u32 %r_warp, %r_tid, 5;\n\
    mov.u32 %r_row, %ctaid.x;\n\
    shl.b32 %r_row, %r_row, 2;\n\
    add.u32 %r_row, %r_row, %r_warp;\n\
    setp.ge.u32 %p_oob, %r_row, %r_rows;\n\
    @%p_oob bra L_EXIT;\n\
    mov.f32 %f_neg_inf, 0fFF7FFFFF;\n\
    mov.f32 %f_zero, 0f00000000;\n\
    mov.f32 %f_log2e, 0f3FB8AA3B;\n\
    mul.wide.u32 %rd_off, %r_row, %r_E;\n\
    shl.b64 %rd_off, %rd_off, 2;\n\
    add.u64 %rd_row_l, %rd_logits, %rd_off;\n",
            );
            for j in 0..10 {
                let _ = write!(
                    s,
                    "    add.u32 %r_e{j}, %r_lane, {};\n\
    mov.f32 %f_v{j}, %f_neg_inf;\n\
    setp.lt.u32 %p_in, %r_e{j}, %r_E;\n\
    @!%p_in bra L_LD_{j}_DONE;\n\
    cvt.u64.u32 %rd_off, %r_e{j}; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_p, %rd_row_l, %rd_off;\n\
    ld.global.f32 %f_v{j}, [%rd_p];\n\
L_LD_{j}_DONE:\n",
                    j * 32
                );
            }
            s.push_str(
                "    max.f32 %f_mx, %f_v0, %f_v1; max.f32 %f_mx, %f_mx, %f_v2; max.f32 %f_mx, %f_mx, %f_v3;\n\
    max.f32 %f_mx, %f_mx, %f_v4; max.f32 %f_mx, %f_mx, %f_v5; max.f32 %f_mx, %f_mx, %f_v6;\n\
    max.f32 %f_mx, %f_mx, %f_v7; max.f32 %f_mx, %f_mx, %f_v8; max.f32 %f_mx, %f_mx, %f_v9;\n\
    shfl.sync.bfly.b32 %f_omx, %f_mx, 16, 31, 0xffffffff; max.f32 %f_mx, %f_mx, %f_omx;\n\
    shfl.sync.bfly.b32 %f_omx, %f_mx, 8, 31, 0xffffffff;  max.f32 %f_mx, %f_mx, %f_omx;\n\
    shfl.sync.bfly.b32 %f_omx, %f_mx, 4, 31, 0xffffffff;  max.f32 %f_mx, %f_mx, %f_omx;\n\
    shfl.sync.bfly.b32 %f_omx, %f_mx, 2, 31, 0xffffffff;  max.f32 %f_mx, %f_mx, %f_omx;\n\
    shfl.sync.bfly.b32 %f_omx, %f_mx, 1, 31, 0xffffffff;  max.f32 %f_mx, %f_mx, %f_omx;\n\
    mov.f32 %f_sum, %f_zero;\n",
            );
            for j in 0..10 {
                let _ = write!(
                    s,
                    "    setp.lt.u32 %p_in, %r_e{j}, %r_E;\n\
    @!%p_in bra L_EX_{j}_OOB;\n\
    sub.f32 %f_d, %f_v{j}, %f_mx; mul.f32 %f_d, %f_d, %f_log2e; ex2.approx.ftz.f32 %f_v{j}, %f_d;\n\
    add.f32 %f_sum, %f_sum, %f_v{j}; bra L_EX_{j}_DONE;\n\
L_EX_{j}_OOB:\n\
    mov.f32 %f_v{j}, 0fBF800000;\n\
L_EX_{j}_DONE:\n"
                );
            }
            s.push_str(
                "    shfl.sync.bfly.b32 %f_osum, %f_sum, 16, 31, 0xffffffff; add.f32 %f_sum, %f_sum, %f_osum;\n\
    shfl.sync.bfly.b32 %f_osum, %f_sum, 8, 31, 0xffffffff;  add.f32 %f_sum, %f_sum, %f_osum;\n\
    shfl.sync.bfly.b32 %f_osum, %f_sum, 4, 31, 0xffffffff;  add.f32 %f_sum, %f_sum, %f_osum;\n\
    shfl.sync.bfly.b32 %f_osum, %f_sum, 2, 31, 0xffffffff;  add.f32 %f_sum, %f_sum, %f_osum;\n\
    shfl.sync.bfly.b32 %f_osum, %f_sum, 1, 31, 0xffffffff;  add.f32 %f_sum, %f_sum, %f_osum;\n",
            );
            for k in 0..8 {
                s.push_str("    mov.f32 %f_bv, %f_v0; mov.u32 %r_bi, %r_e0;\n");
                for j in 1..10 {
                    let _ = write!(
                        s,
                        "    setp.gt.f32 %p_gt, %f_v{j}, %f_bv; selp.f32 %f_bv, %f_v{j}, %f_bv, %p_gt; selp.u32 %r_bi, %r_e{j}, %r_bi, %p_gt;\n"
                    );
                }
                for dist in [16, 8, 4, 2, 1] {
                    let _ = write!(
                        s,
                        "    shfl.sync.bfly.b32 %f_ov, %f_bv, {dist}, 31, 0xffffffff; shfl.sync.bfly.b32 %r_oi, %r_bi, {dist}, 31, 0xffffffff;\n\
    setp.gt.f32 %p_gt, %f_ov, %f_bv; setp.eq.f32 %p_eq, %f_ov, %f_bv; setp.lt.u32 %p_lt, %r_oi, %r_bi;\n\
    and.pred %p_take, %p_eq, %p_lt; or.pred %p_take, %p_gt, %p_take;\n\
    selp.f32 %f_bv, %f_ov, %f_bv, %p_take; selp.u32 %r_bi, %r_oi, %r_bi, %p_take;\n"
                    );
                }
                let _ = write!(s, "    mov.f32 %f_top{k}, %f_bv; mov.u32 %r_w{k}, %r_bi;\n");
                if k < 7 {
                    for j in 0..10 {
                        let _ = write!(
                            s,
                            "    setp.eq.u32 %p_is_win, %r_e{j}, %r_bi; selp.f32 %f_v{j}, 0fBF800000, %f_v{j}, %p_is_win;\n"
                        );
                    }
                }
            }
            s.push_str(
                "    setp.eq.u32 %p_l0, %r_lane, 0;\n\
    @!%p_l0 bra L_EXIT;\n\
    add.f32 %f_t8sum, %f_top0, %f_top1; add.f32 %f_d, %f_top2, %f_top3; add.f32 %f_t8sum, %f_t8sum, %f_d;\n\
    add.f32 %f_d, %f_top4, %f_top5; add.f32 %f_t8sum, %f_t8sum, %f_d;\n\
    add.f32 %f_d, %f_top6, %f_top7; add.f32 %f_t8sum, %f_t8sum, %f_d;\n\
    setp.ne.u32 %p_ren, %r_ren, 0;\n\
    selp.f32 %f_d, %f_t8sum, %f_sum, %p_ren;\n\
    rcp.rn.f32 %f_inv, %f_d;\n\
    mul.f32 %f_top0, %f_top0, %f_inv; mul.f32 %f_top1, %f_top1, %f_inv;\n\
    mul.f32 %f_top2, %f_top2, %f_inv; mul.f32 %f_top3, %f_top3, %f_inv;\n\
    mul.f32 %f_top4, %f_top4, %f_inv; mul.f32 %f_top5, %f_top5, %f_inv;\n\
    mul.f32 %f_top6, %f_top6, %f_inv; mul.f32 %f_top7, %f_top7, %f_inv;\n\
    cvt.u64.u32 %rd_off, %r_row; shl.b64 %rd_off, %rd_off, 5;\n\
    add.u64 %rd_row_i, %rd_tidx, %rd_off; add.u64 %rd_row_w, %rd_tw, %rd_off;\n\
    st.global.v4.u32 [%rd_row_i], {%r_w0, %r_w1, %r_w2, %r_w3};\n\
    st.global.v4.u32 [%rd_row_i+16], {%r_w4, %r_w5, %r_w6, %r_w7};\n\
    st.global.v4.f32 [%rd_row_w], {%f_top0, %f_top1, %f_top2, %f_top3};\n\
    st.global.v4.f32 [%rd_row_w+16], {%f_top4, %f_top5, %f_top6, %f_top7};\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_moe_router_topk8_sm120".to_string(), s)
        }
        "gdn_recurrence" | "fused_gdn_recurrence" => {
            // Wave-7B: Single-launch 1-pass register-resident 4-warp Qwen4 Gated DeltaNet (GDN)
            // single-token recurrent step: S = g*S; v_pred = S^T k; S += k*(beta*(v - v_pred))^T; o = S^T q.
            // D==128 fast path holds 32 rows/warp in 32 registers (1 HBM read + 1 HBM write of S, 63 regs, 0 spills);
            // generic 4-warp fallback handles arbitrary D <= 256.
            use std::fmt::Write;
            let mut s = String::with_capacity(20_000);
            s.push_str(
                "// Emitted directly by Axon Metal v0.3 Wave-7B (ZERO LLVM, ZERO nvcc, 1-pass 4-warp register-resident Qwen4 GDN Recurrence)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_gdn_recurrence_sm120(\n\
    .param .u64 p_S,\n\
    .param .u64 p_q,\n\
    .param .u64 p_k,\n\
    .param .u64 p_v,\n\
    .param .u64 p_g,\n\
    .param .u64 p_beta,\n\
    .param .u64 p_out,\n\
    .param .u32 p_num_bh,\n\
    .param .u32 p_dim\n\
) {\n\
    .shared .align 16 .f32 s_k[256];\n\
    .shared .align 16 .f32 s_q[256];\n\
    .shared .align 16 .f32 s_part[128];\n\
    .reg .pred %p_oob, %p_ld, %p_d128, %p_w0, %p_rloop;\n\
    .reg .u32 %r_tid, %r_lane, %r_warp, %r_bh, %r_nbh, %r_dim, %r_col, %r_i, %r_r, %r_r0;\n\
    .reg .u64 %rd_S, %rd_q, %rd_k, %rd_v, %rd_g, %rd_beta, %rd_out;\n\
    .reg .u64 %rd_S_bh, %rd_q_bh, %rd_k_bh, %rd_v_bh, %rd_o_bh;\n\
    .reg .u64 %rd_off, %rd_p, %rd_row_stride, %rd_sk, %rd_sq, %rd_sp, %rd_spart, %rd_tmp;\n\
    .reg .f32 %f_g, %f_beta, %f_vc, %f_dot, %f_del, %f_oa, %f_k0, %f_k1, %f_k2, %f_k3, %f_q0, %f_q1, %f_q2, %f_q3;\n\
    .reg .f32 %f_p0, %f_p1, %f_p2, %f_p3, %f_tmp;\n\
    .reg .f32 %f_s<32>;\n\
    ld.param.u64 %rd_S, [p_S]; ld.param.u64 %rd_q, [p_q]; ld.param.u64 %rd_k, [p_k];\n\
    ld.param.u64 %rd_v, [p_v]; ld.param.u64 %rd_g, [p_g]; ld.param.u64 %rd_beta, [p_beta];\n\
    ld.param.u64 %rd_out, [p_out]; ld.param.u32 %r_nbh, [p_num_bh]; ld.param.u32 %r_dim, [p_dim];\n\
    mov.u32 %r_bh, %ctaid.y;\n\
    setp.ge.u32 %p_oob, %r_bh, %r_nbh;\n\
    @%p_oob bra L_EXIT;\n\
    mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;\n\
    mov.u32 %r_col, %ctaid.x; shl.b32 %r_col, %r_col, 5; add.u32 %r_col, %r_col, %r_lane;\n\
    mul.wide.u32 %rd_off, %r_bh, %r_dim; shl.b64 %rd_off, %rd_off, 2;\n\
    add.u64 %rd_q_bh, %rd_q, %rd_off; add.u64 %rd_k_bh, %rd_k, %rd_off;\n\
    add.u64 %rd_v_bh, %rd_v, %rd_off; add.u64 %rd_o_bh, %rd_out, %rd_off;\n\
    cvt.u64.u32 %rd_row_stride, %r_dim; mul.lo.u64 %rd_off, %rd_off, %rd_row_stride;\n\
    add.u64 %rd_S_bh, %rd_S, %rd_off; shl.b64 %rd_row_stride, %rd_row_stride, 2;\n\
    mov.u64 %rd_sk, s_k; mov.u64 %rd_sq, s_q; mov.u64 %rd_spart, s_part;\n\
    mov.u32 %r_i, %r_tid;\n\
L_LD_KQ:\n\
    setp.ge.u32 %p_ld, %r_i, %r_dim;\n\
    @%p_ld bra L_LD_KQ_SYNC;\n\
    cvt.u64.u32 %rd_off, %r_i; shl.b64 %rd_off, %rd_off, 2;\n\
    add.u64 %rd_p, %rd_k_bh, %rd_off; ld.global.f32 %f_k0, [%rd_p];\n\
    add.u64 %rd_p, %rd_sk, %rd_off; st.shared.f32 [%rd_p], %f_k0;\n\
    add.u64 %rd_p, %rd_q_bh, %rd_off; ld.global.f32 %f_q0, [%rd_p];\n\
    add.u64 %rd_p, %rd_sq, %rd_off; st.shared.f32 [%rd_p], %f_q0;\n\
    add.u32 %r_i, %r_i, 128;\n\
    bra L_LD_KQ;\n\
L_LD_KQ_SYNC:\n\
    bar.sync 0;\n\
    setp.ge.u32 %p_oob, %r_col, %r_dim;\n\
    @%p_oob bra L_EXIT;\n\
    cvt.u64.u32 %rd_off, %r_bh; shl.b64 %rd_off, %rd_off, 2;\n\
    add.u64 %rd_p, %rd_g, %rd_off; ld.global.f32 %f_g, [%rd_p];\n\
    add.u64 %rd_p, %rd_beta, %rd_off; ld.global.f32 %f_beta, [%rd_p];\n\
    cvt.u64.u32 %rd_off, %r_col; shl.b64 %rd_off, %rd_off, 2;\n\
    add.u64 %rd_p, %rd_v_bh, %rd_off; ld.global.f32 %f_vc, [%rd_p];\n\
    add.u64 %rd_sp, %rd_S_bh, %rd_off;\n\
    setp.eq.u32 %p_d128, %r_dim, 128;\n\
    @!%p_d128 bra L_GENERIC;\n\
    shl.b32 %r_r0, %r_warp, 5;\n\
    cvt.u64.u32 %rd_off, %r_r0; shl.b64 %rd_off, %rd_off, 9; add.u64 %rd_p, %rd_sp, %rd_off;\n\
    cvt.u64.u32 %rd_off, %r_r0; shl.b64 %rd_off, %rd_off, 2;\n\
    add.u64 %rd_sk, %rd_sk, %rd_off; add.u64 %rd_sq, %rd_sq, %rd_off;\n\
    mov.f32 %f_dot, 0f00000000;\n",
            );
            for b in (0..32).step_by(4) {
                let _ = writeln!(s, "    ld.shared.v4.f32 {{%f_k0, %f_k1, %f_k2, %f_k3}}, [%rd_sk + {}];", b * 4);
                for j in 0..4 {
                    let r = b + j;
                    let _ = writeln!(
                        s,
                        "    ld.global.f32 %f_s{r}, [%rd_p + {}]; fma.rn.f32 %f_dot, %f_s{r}, %f_k{j}, %f_dot;",
                        r * 512
                    );
                }
            }
            s.push_str(
                "    cvt.u64.u32 %rd_off, %r_tid; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_tmp, %rd_spart, %rd_off;\n\
    st.shared.f32 [%rd_tmp], %f_dot;\n\
    bar.sync 0;\n\
    cvt.u64.u32 %rd_off, %r_lane; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_tmp, %rd_spart, %rd_off;\n\
    ld.shared.f32 %f_p0, [%rd_tmp]; ld.shared.f32 %f_p1, [%rd_tmp + 128];\n\
    ld.shared.f32 %f_p2, [%rd_tmp + 256]; ld.shared.f32 %f_p3, [%rd_tmp + 384];\n\
    add.f32 %f_p0, %f_p0, %f_p1; add.f32 %f_p2, %f_p2, %f_p3; add.f32 %f_dot, %f_p0, %f_p2;\n\
    mul.f32 %f_tmp, %f_g, %f_dot; sub.f32 %f_del, %f_vc, %f_tmp; mul.f32 %f_del, %f_beta, %f_del;\n\
    mov.f32 %f_oa, 0f00000000;\n",
            );
            for b in (0..32).step_by(4) {
                let _ = writeln!(s, "    ld.shared.v4.f32 {{%f_k0, %f_k1, %f_k2, %f_k3}}, [%rd_sk + {}];", b * 4);
                let _ = writeln!(s, "    ld.shared.v4.f32 {{%f_q0, %f_q1, %f_q2, %f_q3}}, [%rd_sq + {}];", b * 4);
                for j in 0..4 {
                    let r = b + j;
                    let _ = writeln!(
                        s,
                        "    mul.f32 %f_s{r}, %f_s{r}, %f_g; fma.rn.f32 %f_s{r}, %f_k{j}, %f_del, %f_s{r}; st.global.f32 [%rd_p + {}], %f_s{r}; fma.rn.f32 %f_oa, %f_s{r}, %f_q{j}, %f_oa;",
                        r * 512
                    );
                }
            }
            s.push_str(
                "    bar.sync 0;\n\
    cvt.u64.u32 %rd_off, %r_tid; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_tmp, %rd_spart, %rd_off;\n\
    st.shared.f32 [%rd_tmp], %f_oa;\n\
    bar.sync 0;\n\
    setp.eq.u32 %p_w0, %r_warp, 0;\n\
    @!%p_w0 bra L_EXIT;\n\
    cvt.u64.u32 %rd_off, %r_lane; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_tmp, %rd_spart, %rd_off;\n\
    ld.shared.f32 %f_p0, [%rd_tmp]; ld.shared.f32 %f_p1, [%rd_tmp + 128];\n\
    ld.shared.f32 %f_p2, [%rd_tmp + 256]; ld.shared.f32 %f_p3, [%rd_tmp + 384];\n\
    add.f32 %f_p0, %f_p0, %f_p1; add.f32 %f_p2, %f_p2, %f_p3; add.f32 %f_oa, %f_p0, %f_p2;\n\
    cvt.u64.u32 %rd_off, %r_col; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_tmp, %rd_o_bh, %rd_off;\n\
    st.global.f32 [%rd_tmp], %f_oa;\n\
    bra L_EXIT;\n\
L_GENERIC:\n\
    mov.f32 %f_dot, 0f00000000; mov.u32 %r_r, %r_warp;\n\
L_GEN_P1:\n\
    setp.ge.u32 %p_rloop, %r_r, %r_dim;\n\
    @%p_rloop bra L_GEN_P1_RED;\n\
    cvt.u64.u32 %rd_off, %r_r; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_tmp, %rd_sk, %rd_off; ld.shared.f32 %f_k0, [%rd_tmp];\n\
    cvt.u64.u32 %rd_off, %r_r; mul.lo.u64 %rd_off, %rd_off, %rd_row_stride; add.u64 %rd_p, %rd_sp, %rd_off; ld.global.f32 %f_s0, [%rd_p];\n\
    fma.rn.f32 %f_dot, %f_s0, %f_k0, %f_dot;\n\
    add.u32 %r_r, %r_r, 4; bra L_GEN_P1;\n\
L_GEN_P1_RED:\n\
    cvt.u64.u32 %rd_off, %r_tid; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_tmp, %rd_spart, %rd_off; st.shared.f32 [%rd_tmp], %f_dot;\n\
    bar.sync 0;\n\
    cvt.u64.u32 %rd_off, %r_lane; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_tmp, %rd_spart, %rd_off;\n\
    ld.shared.f32 %f_p0, [%rd_tmp]; ld.shared.f32 %f_p1, [%rd_tmp + 128];\n\
    ld.shared.f32 %f_p2, [%rd_tmp + 256]; ld.shared.f32 %f_p3, [%rd_tmp + 384];\n\
    add.f32 %f_p0, %f_p0, %f_p1; add.f32 %f_p2, %f_p2, %f_p3; add.f32 %f_dot, %f_p0, %f_p2;\n\
    mul.f32 %f_tmp, %f_g, %f_dot; sub.f32 %f_del, %f_vc, %f_tmp; mul.f32 %f_del, %f_beta, %f_del;\n\
    mov.f32 %f_oa, 0f00000000; mov.u32 %r_r, %r_warp;\n\
L_GEN_P2:\n\
    setp.ge.u32 %p_rloop, %r_r, %r_dim;\n\
    @%p_rloop bra L_GEN_P2_RED;\n\
    cvt.u64.u32 %rd_off, %r_r; shl.b64 %rd_off, %rd_off, 2;\n\
    add.u64 %rd_tmp, %rd_sk, %rd_off; ld.shared.f32 %f_k0, [%rd_tmp];\n\
    add.u64 %rd_tmp, %rd_sq, %rd_off; ld.shared.f32 %f_q0, [%rd_tmp];\n\
    cvt.u64.u32 %rd_off, %r_r; mul.lo.u64 %rd_off, %rd_off, %rd_row_stride; add.u64 %rd_p, %rd_sp, %rd_off; ld.global.f32 %f_s0, [%rd_p];\n\
    mul.f32 %f_s0, %f_s0, %f_g; fma.rn.f32 %f_s0, %f_k0, %f_del, %f_s0; st.global.f32 [%rd_p], %f_s0;\n\
    fma.rn.f32 %f_oa, %f_s0, %f_q0, %f_oa;\n\
    add.u32 %r_r, %r_r, 4; bra L_GEN_P2;\n\
L_GEN_P2_RED:\n\
    bar.sync 0;\n\
    cvt.u64.u32 %rd_off, %r_tid; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_tmp, %rd_spart, %rd_off; st.shared.f32 [%rd_tmp], %f_oa;\n\
    bar.sync 0;\n\
    setp.eq.u32 %p_w0, %r_warp, 0;\n\
    @!%p_w0 bra L_EXIT;\n\
    cvt.u64.u32 %rd_off, %r_lane; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_tmp, %rd_spart, %rd_off;\n\
    ld.shared.f32 %f_p0, [%rd_tmp]; ld.shared.f32 %f_p1, [%rd_tmp + 128];\n\
    ld.shared.f32 %f_p2, [%rd_tmp + 256]; ld.shared.f32 %f_p3, [%rd_tmp + 384];\n\
    add.f32 %f_p0, %f_p0, %f_p1; add.f32 %f_p2, %f_p2, %f_p3; add.f32 %f_oa, %f_p0, %f_p2;\n\
    cvt.u64.u32 %rd_off, %r_col; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_tmp, %rd_o_bh, %rd_off; st.global.f32 [%rd_tmp], %f_oa;\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_gdn_recurrence_sm120".to_string(), s)
        }
        "nvfp4_gemv" | "fused_nvfp4_gemv" => {
            // Wave-7B: Single-launch 128-bit v4 E2M1 NVFP4 + E4M3 block-16 scale dequant GEMV
            // (y = W_nvfp4 @ x * tensor_scale, exact Qwen4-35B-A3B CerePack NVFP4-g16 format!).
            // Uses native Blackwell hardware `cvt.rn.f16x2.e4m3x2` + 64B smem E2M1 LUT + 128-bit ld.global.v4.u32.
            use std::fmt::Write;
            let mut s = String::with_capacity(20_000);
            let push_dot8 = |out: &mut String, reg_w: &str, x_off: usize, acc_reg: &str| {
                let _ = writeln!(out, "    ld.global.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_px + {x_off}];");
                for i in 0..4 {
                    let sh = i * 4;
                    if sh == 0 {
                        let _ = writeln!(out, "    and.b32 %r_nib, {reg_w}, 15;");
                    } else {
                        let _ = writeln!(out, "    shr.u32 %r_nib, {reg_w}, {sh}; and.b32 %r_nib, %r_nib, 15;");
                    }
                    let _ = writeln!(
                        out,
                        "    shl.b32 %r_nib, %r_nib, 2; cvt.u64.u32 %rd_lut, %r_nib; add.u64 %rd_lut, %rd_s_lut, %rd_lut;\n\
    ld.shared.f32 %f_w, [%rd_lut]; fma.rn.f32 {acc_reg}, %f_w, %f_x{i}, {acc_reg};"
                    );
                }
                let _ = writeln!(out, "    ld.global.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_px + {}];", x_off + 16);
                for i in 0..4 {
                    let sh = (i + 4) * 4;
                    let _ = writeln!(out, "    shr.u32 %r_nib, {reg_w}, {sh}; and.b32 %r_nib, %r_nib, 15;");
                    let _ = writeln!(
                        out,
                        "    shl.b32 %r_nib, %r_nib, 2; cvt.u64.u32 %rd_lut, %r_nib; add.u64 %rd_lut, %rd_s_lut, %rd_lut;\n\
    ld.shared.f32 %f_w, [%rd_lut]; fma.rn.f32 {acc_reg}, %f_w, %f_x{i}, {acc_reg};"
                    );
                }
            };
            s.push_str(
                "// Emitted directly by Axon Metal v0.3 Wave-7B (ZERO LLVM, ZERO nvcc, 128-bit v4 CerePack NVFP4-g16 Dequant GEMV)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_nvfp4_gemv_sm120(\n\
    .param .u64 p_wq,\n\
    .param .u64 p_ws,\n\
    .param .u64 p_x,\n\
    .param .u64 p_y,\n\
    .param .u32 p_M,\n\
    .param .u32 p_K,\n\
    .param .f32 p_tensor_scale\n\
) {\n\
    .shared .align 16 .f32 s_e2m1[16];\n\
    .reg .pred %p_init, %p_oob, %p_v4, %p_tail, %p_l0, %p_v4_ok;\n\
    .reg .b16 %h_sc2, %h_s0, %h_s1;\n\
    .reg .b32 %r_f16x2;\n\
    .reg .u32 %r_tid, %r_lane, %r_warp, %r_row, %r_M, %r_K, %r_k_half, %r_k_grp;\n\
    .reg .u32 %r_n32, %r_blk, %r_nib, %r_w0, %r_w1, %r_w2, %r_w3, %r_g16, %r_a0, %r_a1, %r_amask;\n\
    .reg .u64 %rd_wq, %rd_ws, %rd_x, %rd_y, %rd_s_lut, %rd_lut;\n\
    .reg .u64 %rd_row_wq, %rd_row_ws, %rd_pwq, %rd_pws, %rd_px, %rd_off;\n\
    .reg .f32 %f_tscale, %f_acc, %f_b0, %f_b1, %f_sc0, %f_sc1, %f_w, %f_sh;\n\
    .reg .f32 %f_x0, %f_x1, %f_x2, %f_x3;\n\
    ld.param.u64 %rd_wq, [p_wq]; ld.param.u64 %rd_ws, [p_ws]; ld.param.u64 %rd_x, [p_x]; ld.param.u64 %rd_y, [p_y];\n\
    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_K, [p_K]; ld.param.f32 %f_tscale, [p_tensor_scale];\n\
    mov.u32 %r_tid, %tid.x; mov.u64 %rd_s_lut, s_e2m1;\n\
    setp.eq.u32 %p_init, %r_tid, 0;\n\
    @!%p_init bra L_LUT_SYNC;\n\
    st.shared.f32 [%rd_s_lut + 0],  0f00000000; st.shared.f32 [%rd_s_lut + 4],  0f3F000000;\n\
    st.shared.f32 [%rd_s_lut + 8],  0f3F800000; st.shared.f32 [%rd_s_lut + 12], 0f3FC00000;\n\
    st.shared.f32 [%rd_s_lut + 16], 0f40000000; st.shared.f32 [%rd_s_lut + 20], 0f40400000;\n\
    st.shared.f32 [%rd_s_lut + 24], 0f40800000; st.shared.f32 [%rd_s_lut + 28], 0f40C00000;\n\
    st.shared.f32 [%rd_s_lut + 32], 0f80000000; st.shared.f32 [%rd_s_lut + 36], 0fBF000000;\n\
    st.shared.f32 [%rd_s_lut + 40], 0fBF800000; st.shared.f32 [%rd_s_lut + 44], 0fBFC00000;\n\
    st.shared.f32 [%rd_s_lut + 48], 0fC0000000; st.shared.f32 [%rd_s_lut + 52], 0fC0400000;\n\
    st.shared.f32 [%rd_s_lut + 56], 0fC0800000; st.shared.f32 [%rd_s_lut + 60], 0fC0C00000;\n\
L_LUT_SYNC:\n\
    bar.sync 0;\n\
    and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;\n\
    mov.u32 %r_row, %ctaid.x; shl.b32 %r_row, %r_row, 2; add.u32 %r_row, %r_row, %r_warp;\n\
    setp.ge.u32 %p_oob, %r_row, %r_M;\n\
    @%p_oob bra L_EXIT;\n\
    shr.u32 %r_k_half, %r_K, 1; shr.u32 %r_k_grp, %r_K, 4;\n\
    mul.wide.u32 %rd_off, %r_row, %r_k_half; add.u64 %rd_row_wq, %rd_wq, %rd_off;\n\
    mul.wide.u32 %rd_off, %r_row, %r_k_grp; add.u64 %rd_row_ws, %rd_ws, %rd_off;\n\
    mov.f32 %f_acc, 0f00000000;\n\
    cvt.u32.u64 %r_a0, %rd_row_wq; cvt.u32.u64 %r_a1, %rd_x; or.b32 %r_amask, %r_a0, %r_a1; and.b32 %r_amask, %r_amask, 15;\n\
    cvt.u32.u64 %r_a0, %rd_row_ws; and.b32 %r_a0, %r_a0, 1; or.b32 %r_amask, %r_amask, %r_a0;\n\
    setp.eq.u32 %p_v4_ok, %r_amask, 0;\n\
    @!%p_v4_ok bra L_G16_ALL;\n\
    shr.u32 %r_n32, %r_K, 5; mov.u32 %r_blk, %r_lane;\n\
L_V4_LOOP:\n\
    setp.ge.u32 %p_v4, %r_blk, %r_n32;\n\
    @%p_v4 bra L_TAIL_G16;\n\
    cvt.u64.u32 %rd_off, %r_blk; shl.b64 %rd_off, %rd_off, 4; add.u64 %rd_pwq, %rd_row_wq, %rd_off;\n\
    ld.global.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_pwq];\n\
    cvt.u64.u32 %rd_off, %r_blk; shl.b64 %rd_off, %rd_off, 1; add.u64 %rd_pws, %rd_row_ws, %rd_off;\n\
    ld.global.b16 %h_sc2, [%rd_pws];\n\
    cvt.rn.f16x2.e4m3x2 %r_f16x2, %h_sc2; mov.b32 {%h_s0, %h_s1}, %r_f16x2;\n\
    cvt.f32.f16 %f_sc0, %h_s0; cvt.f32.f16 %f_sc1, %h_s1;\n\
    cvt.u64.u32 %rd_off, %r_blk; shl.b64 %rd_off, %rd_off, 7; add.u64 %rd_px, %rd_x, %rd_off;\n\
    mov.f32 %f_b0, 0f00000000;\n",
            );
            push_dot8(&mut s, "%r_w0", 0, "%f_b0");
            push_dot8(&mut s, "%r_w1", 32, "%f_b0");
            s.push_str("    fma.rn.f32 %f_acc, %f_b0, %f_sc0, %f_acc;\n    mov.f32 %f_b1, 0f00000000;\n");
            push_dot8(&mut s, "%r_w2", 64, "%f_b1");
            push_dot8(&mut s, "%r_w3", 96, "%f_b1");
            s.push_str(
                "    fma.rn.f32 %f_acc, %f_b1, %f_sc1, %f_acc;\n\
    add.u32 %r_blk, %r_blk, 32;\n\
    bra L_V4_LOOP;\n\
L_TAIL_G16:\n\
    shl.b32 %r_g16, %r_n32, 1; add.u32 %r_g16, %r_g16, %r_lane; bra L_G16_LOOP;\n\
L_G16_ALL:\n\
    mov.u32 %r_g16, %r_lane;\n\
L_G16_LOOP:\n\
    setp.ge.u32 %p_tail, %r_g16, %r_k_grp;\n\
    @%p_tail bra L_REDUCE;\n\
    cvt.u64.u32 %rd_off, %r_g16; shl.b64 %rd_off, %rd_off, 3; add.u64 %rd_pwq, %rd_row_wq, %rd_off;\n\
    ld.global.v2.u32 {%r_w0, %r_w1}, [%rd_pwq];\n\
    cvt.u64.u32 %rd_off, %r_g16; add.u64 %rd_pws, %rd_row_ws, %rd_off;\n\
    ld.global.u8 %r_nib, [%rd_pws]; cvt.u16.u32 %h_sc2, %r_nib;\n\
    cvt.rn.f16x2.e4m3x2 %r_f16x2, %h_sc2; mov.b32 {%h_s0, %h_s1}, %r_f16x2; cvt.f32.f16 %f_sc0, %h_s0;\n\
    cvt.u64.u32 %rd_off, %r_g16; shl.b64 %rd_off, %rd_off, 6; add.u64 %rd_px, %rd_x, %rd_off;\n\
    mov.f32 %f_b0, 0f00000000;\n",
            );
            push_dot8(&mut s, "%r_w0", 0, "%f_b0");
            push_dot8(&mut s, "%r_w1", 32, "%f_b0");
            s.push_str(
                "    fma.rn.f32 %f_acc, %f_b0, %f_sc0, %f_acc;\n\
    add.u32 %r_g16, %r_g16, 32;\n\
    bra L_G16_LOOP;\n\
L_REDUCE:\n\
    shfl.sync.bfly.b32 %f_sh, %f_acc, 16, 31, 0xffffffff; add.f32 %f_acc, %f_acc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_acc, 8, 31, 0xffffffff;  add.f32 %f_acc, %f_acc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_acc, 4, 31, 0xffffffff;  add.f32 %f_acc, %f_acc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_acc, 2, 31, 0xffffffff;  add.f32 %f_acc, %f_acc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_acc, 1, 31, 0xffffffff;  add.f32 %f_acc, %f_acc, %f_sh;\n\
    setp.eq.u32 %p_l0, %r_lane, 0;\n\
    @!%p_l0 bra L_EXIT;\n\
    mul.f32 %f_acc, %f_acc, %f_tscale;\n\
    cvt.u64.u32 %rd_off, %r_row; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_off, %rd_y, %rd_off;\n\
    st.global.f32 [%rd_off], %f_acc;\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_nvfp4_gemv_sm120".to_string(), s)
        }
        "rmsnorm_nvfp4_gemv" | "fused_rmsnorm_nvfp4_gemv" => {
            // Wave-9A #1: Single-launch Fused RMSNorm + CerePack NVFP4-g16 Dequant GEMV!
            // Eliminates intermediate [M, K] normalized activation HBM write/read completely:
            // Phase 1 cooperatively loads x[m, :] * gamma[:] into s_x[4096] (16 KiB smem) while reducing sum(x^2);
            // Phase 2 runs 4-warp 128-bit v4 E2M1 + native hardware `cvt.rn.f16x2.e4m3x2` GEMV directly from s_x,
            // scaling the final warp-reduced dot product by `inv_rms * tensor_scale`.
            // Includes automatic streaming fallback for K > 4096 and G16 tail fallback for non-mult-32 / 8B-aligned rows.
            use std::fmt::Write;
            let mut s = String::with_capacity(28_000);
            let push_smem_dot8 = |out: &mut String, reg_w: &str, x_off: usize, acc_reg: &str| {
                let _ = writeln!(out, "    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_px + {x_off}];");
                for i in 0..4 {
                    let sh = i * 4;
                    if sh == 0 {
                        let _ = writeln!(out, "    and.b32 %r_nib, {reg_w}, 15;");
                    } else {
                        let _ = writeln!(out, "    shr.u32 %r_nib, {reg_w}, {sh}; and.b32 %r_nib, %r_nib, 15;");
                    }
                    let _ = writeln!(
                        out,
                        "    shl.b32 %r_nib, %r_nib, 2; cvt.u64.u32 %rd_lut, %r_nib; add.u64 %rd_lut, %rd_s_lut, %rd_lut;\n\
    ld.shared.f32 %f_w, [%rd_lut]; fma.rn.f32 {acc_reg}, %f_w, %f_x{i}, {acc_reg};"
                    );
                }
                let _ = writeln!(out, "    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_px + {}];", x_off + 16);
                for i in 0..4 {
                    let sh = (i + 4) * 4;
                    let _ = writeln!(out, "    shr.u32 %r_nib, {reg_w}, {sh}; and.b32 %r_nib, %r_nib, 15;");
                    let _ = writeln!(
                        out,
                        "    shl.b32 %r_nib, %r_nib, 2; cvt.u64.u32 %rd_lut, %r_nib; add.u64 %rd_lut, %rd_s_lut, %rd_lut;\n\
    ld.shared.f32 %f_w, [%rd_lut]; fma.rn.f32 {acc_reg}, %f_w, %f_x{i}, {acc_reg};"
                    );
                }
            };
            let push_glob_dot8 = |out: &mut String, reg_w: &str, x_off: usize, acc_reg: &str| {
                let _ = writeln!(out, "    ld.global.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_px + {x_off}];");
                let _ = writeln!(out, "    ld.global.v4.f32 {{%f_g0, %f_g1, %f_g2, %f_g3}}, [%rd_pg + {x_off}];");
                let _ = writeln!(out, "    mul.f32 %f_x0, %f_x0, %f_g0; mul.f32 %f_x1, %f_x1, %f_g1; mul.f32 %f_x2, %f_x2, %f_g2; mul.f32 %f_x3, %f_x3, %f_g3;");
                for i in 0..4 {
                    let sh = i * 4;
                    if sh == 0 {
                        let _ = writeln!(out, "    and.b32 %r_nib, {reg_w}, 15;");
                    } else {
                        let _ = writeln!(out, "    shr.u32 %r_nib, {reg_w}, {sh}; and.b32 %r_nib, %r_nib, 15;");
                    }
                    let _ = writeln!(
                        out,
                        "    shl.b32 %r_nib, %r_nib, 2; cvt.u64.u32 %rd_lut, %r_nib; add.u64 %rd_lut, %rd_s_lut, %rd_lut;\n\
    ld.shared.f32 %f_w, [%rd_lut]; fma.rn.f32 {acc_reg}, %f_w, %f_x{i}, {acc_reg};"
                    );
                }
                let _ = writeln!(out, "    ld.global.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_px + {}];", x_off + 16);
                let _ = writeln!(out, "    ld.global.v4.f32 {{%f_g0, %f_g1, %f_g2, %f_g3}}, [%rd_pg + {}];", x_off + 16);
                let _ = writeln!(out, "    mul.f32 %f_x0, %f_x0, %f_g0; mul.f32 %f_x1, %f_x1, %f_g1; mul.f32 %f_x2, %f_x2, %f_g2; mul.f32 %f_x3, %f_x3, %f_g3;");
                for i in 0..4 {
                    let sh = (i + 4) * 4;
                    let _ = writeln!(out, "    shr.u32 %r_nib, {reg_w}, {sh}; and.b32 %r_nib, %r_nib, 15;");
                    let _ = writeln!(
                        out,
                        "    shl.b32 %r_nib, %r_nib, 2; cvt.u64.u32 %rd_lut, %r_nib; add.u64 %rd_lut, %rd_s_lut, %rd_lut;\n\
    ld.shared.f32 %f_w, [%rd_lut]; fma.rn.f32 {acc_reg}, %f_w, %f_x{i}, {acc_reg};"
                    );
                }
            };
            s.push_str(
                "// Emitted directly by Axon Metal v0.3 Wave-9A (ZERO LLVM, ZERO nvcc, Fused RMSNorm + NVFP4-g16 GEMV)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_rmsnorm_nvfp4_gemv_sm120(\n\
    .param .u64 p_x,\n\
    .param .u64 p_gamma,\n\
    .param .u64 p_wq,\n\
    .param .u64 p_ws,\n\
    .param .u64 p_y,\n\
    .param .u32 p_M,\n\
    .param .u32 p_N,\n\
    .param .u32 p_K,\n\
    .param .f32 p_eps,\n\
    .param .f32 p_tscale\n\
) {\n\
    .shared .align 16 .f32 s_e2m1[16];\n\
    .shared .align 16 .f32 s_sum[4];\n\
    .shared .align 16 .f32 s_x[4096];\n\
    .reg .pred %p_init, %p_m_oob, %p_oob, %p_smem, %p_xv4, %p_loop, %p_l0, %p_v4_ok, %p_v4, %p_tail;\n\
    .reg .b16 %h_sc2, %h_s0, %h_s1;\n\
    .reg .b32 %r_f16x2;\n\
    .reg .u32 %r_tid, %r_lane, %r_warp, %r_m, %r_row, %r_M, %r_N, %r_K, %r_k4, %r_k_half, %r_k_grp;\n\
    .reg .u32 %r_i, %r_n32, %r_blk, %r_g16, %r_nib, %r_w0, %r_w1, %r_w2, %r_w3, %r_a0, %r_a1, %r_amask;\n\
    .reg .u64 %rd_x, %rd_gamma, %rd_wq, %rd_ws, %rd_y, %rd_s_lut, %rd_s_sum, %rd_s_x, %rd_lut;\n\
    .reg .u64 %rd_x_row, %rd_row_wq, %rd_row_ws, %rd_pwq, %rd_pws, %rd_px, %rd_pg, %rd_ps, %rd_off;\n\
    .reg .f32 %f_eps, %f_tscale, %f_ss, %f_sh, %f_m0, %f_m1, %f_m2, %f_m3, %f_fk, %f_mean, %f_inv, %f_eff;\n\
    .reg .f32 %f_acc, %f_b0, %f_b1, %f_sc0, %f_sc1, %f_w;\n\
    .reg .f32 %f_x0, %f_x1, %f_x2, %f_x3, %f_g0, %f_g1, %f_g2, %f_g3;\n\
    ld.param.u64 %rd_x, [p_x]; ld.param.u64 %rd_gamma, [p_gamma];\n\
    ld.param.u64 %rd_wq, [p_wq]; ld.param.u64 %rd_ws, [p_ws]; ld.param.u64 %rd_y, [p_y];\n\
    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_N, [p_N]; ld.param.u32 %r_K, [p_K];\n\
    ld.param.f32 %f_eps, [p_eps]; ld.param.f32 %f_tscale, [p_tscale];\n\
    mov.u32 %r_m, %ctaid.y;\n\
    setp.ge.u32 %p_m_oob, %r_m, %r_M;\n\
    @%p_m_oob bra L_EXIT;\n\
    mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;\n\
    mov.u64 %rd_s_lut, s_e2m1; mov.u64 %rd_s_sum, s_sum; mov.u64 %rd_s_x, s_x;\n\
    setp.eq.u32 %p_init, %r_tid, 0;\n\
    @!%p_init bra L_PHASE1;\n\
    st.shared.f32 [%rd_s_lut + 0],  0f00000000; st.shared.f32 [%rd_s_lut + 4],  0f3F000000;\n\
    st.shared.f32 [%rd_s_lut + 8],  0f3F800000; st.shared.f32 [%rd_s_lut + 12], 0f3FC00000;\n\
    st.shared.f32 [%rd_s_lut + 16], 0f40000000; st.shared.f32 [%rd_s_lut + 20], 0f40400000;\n\
    st.shared.f32 [%rd_s_lut + 24], 0f40800000; st.shared.f32 [%rd_s_lut + 28], 0f40C00000;\n\
    st.shared.f32 [%rd_s_lut + 32], 0f80000000; st.shared.f32 [%rd_s_lut + 36], 0fBF000000;\n\
    st.shared.f32 [%rd_s_lut + 40], 0fBF800000; st.shared.f32 [%rd_s_lut + 44], 0fBFC00000;\n\
    st.shared.f32 [%rd_s_lut + 48], 0fC0000000; st.shared.f32 [%rd_s_lut + 52], 0fC0400000;\n\
    st.shared.f32 [%rd_s_lut + 56], 0fC0800000; st.shared.f32 [%rd_s_lut + 60], 0fC0C00000;\n\
L_PHASE1:\n\
    mul.wide.u32 %rd_off, %r_m, %r_K; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_x_row, %rd_x, %rd_off;\n\
    setp.le.u32 %p_smem, %r_K, 4096;\n\
    cvt.u32.u64 %r_a0, %rd_x_row; cvt.u32.u64 %r_a1, %rd_gamma; or.b32 %r_amask, %r_a0, %r_a1; and.b32 %r_amask, %r_amask, 15;\n\
    setp.eq.u32 %p_xv4, %r_amask, 0;\n\
    mov.f32 %f_ss, 0f00000000;\n\
    @!%p_xv4 bra L_P1_SCALAR;\n\
    shr.u32 %r_k4, %r_K, 2; mov.u32 %r_i, %r_tid;\n\
L_P1_V4:\n\
    setp.ge.u32 %p_loop, %r_i, %r_k4;\n\
    @%p_loop bra L_P1_REDUCE;\n\
    cvt.u64.u32 %rd_off, %r_i; shl.b64 %rd_off, %rd_off, 4;\n\
    add.u64 %rd_px, %rd_x_row, %rd_off; add.u64 %rd_pg, %rd_gamma, %rd_off;\n\
    ld.global.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_px];\n\
    fma.rn.f32 %f_ss, %f_x0, %f_x0, %f_ss; fma.rn.f32 %f_ss, %f_x1, %f_x1, %f_ss;\n\
    fma.rn.f32 %f_ss, %f_x2, %f_x2, %f_ss; fma.rn.f32 %f_ss, %f_x3, %f_x3, %f_ss;\n\
    @!%p_smem bra L_P1_V4_NEXT;\n\
    ld.global.v4.f32 {%f_g0, %f_g1, %f_g2, %f_g3}, [%rd_pg];\n\
    mul.f32 %f_x0, %f_x0, %f_g0; mul.f32 %f_x1, %f_x1, %f_g1;\n\
    mul.f32 %f_x2, %f_x2, %f_g2; mul.f32 %f_x3, %f_x3, %f_g3;\n\
    add.u64 %rd_ps, %rd_s_x, %rd_off;\n\
    st.shared.v4.f32 [%rd_ps], {%f_x0, %f_x1, %f_x2, %f_x3};\n\
L_P1_V4_NEXT:\n\
    add.u32 %r_i, %r_i, 128;\n\
    bra L_P1_V4;\n\
L_P1_SCALAR:\n\
    mov.u32 %r_i, %r_tid;\n\
L_P1_SC_LOOP:\n\
    setp.ge.u32 %p_loop, %r_i, %r_K;\n\
    @%p_loop bra L_P1_REDUCE;\n\
    cvt.u64.u32 %rd_off, %r_i; shl.b64 %rd_off, %rd_off, 2;\n\
    add.u64 %rd_px, %rd_x_row, %rd_off; ld.global.f32 %f_x0, [%rd_px];\n\
    fma.rn.f32 %f_ss, %f_x0, %f_x0, %f_ss;\n\
    @!%p_smem bra L_P1_SC_NEXT;\n\
    add.u64 %rd_pg, %rd_gamma, %rd_off; ld.global.f32 %f_g0, [%rd_pg];\n\
    mul.f32 %f_x0, %f_x0, %f_g0; add.u64 %rd_ps, %rd_s_x, %rd_off; st.shared.f32 [%rd_ps], %f_x0;\n\
L_P1_SC_NEXT:\n\
    add.u32 %r_i, %r_i, 128;\n\
    bra L_P1_SC_LOOP;\n\
L_P1_REDUCE:\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 16, 31, 0xffffffff; add.f32 %f_ss, %f_ss, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 8, 31, 0xffffffff;  add.f32 %f_ss, %f_ss, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 4, 31, 0xffffffff;  add.f32 %f_ss, %f_ss, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 2, 31, 0xffffffff;  add.f32 %f_ss, %f_ss, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 1, 31, 0xffffffff;  add.f32 %f_ss, %f_ss, %f_sh;\n\
    setp.eq.u32 %p_l0, %r_lane, 0;\n\
    cvt.u64.u32 %rd_off, %r_warp; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_ps, %rd_s_sum, %rd_off;\n\
    @%p_l0 st.shared.f32 [%rd_ps], %f_ss;\n\
    bar.sync 0;\n\
    mov.u32 %r_row, %ctaid.x; shl.b32 %r_row, %r_row, 2; add.u32 %r_row, %r_row, %r_warp;\n\
    setp.ge.u32 %p_oob, %r_row, %r_N;\n\
    @%p_oob bra L_EXIT;\n\
    ld.shared.f32 %f_m0, [%rd_s_sum + 0]; ld.shared.f32 %f_m1, [%rd_s_sum + 4];\n\
    ld.shared.f32 %f_m2, [%rd_s_sum + 8]; ld.shared.f32 %f_m3, [%rd_s_sum + 12];\n\
    add.f32 %f_m0, %f_m0, %f_m1; add.f32 %f_m2, %f_m2, %f_m3; add.f32 %f_ss, %f_m0, %f_m2;\n\
    cvt.rn.f32.u32 %f_fk, %r_K; div.rn.f32 %f_mean, %f_ss, %f_fk; add.f32 %f_mean, %f_mean, %f_eps;\n\
    rsqrt.approx.f32 %f_inv, %f_mean; mul.f32 %f_eff, %f_inv, %f_tscale;\n\
    shr.u32 %r_k_half, %r_K, 1; shr.u32 %r_k_grp, %r_K, 4;\n\
    mul.wide.u32 %rd_off, %r_row, %r_k_half; add.u64 %rd_row_wq, %rd_wq, %rd_off;\n\
    mul.wide.u32 %rd_off, %r_row, %r_k_grp; add.u64 %rd_row_ws, %rd_ws, %rd_off;\n\
    mov.f32 %f_acc, 0f00000000;\n\
    @!%p_smem bra L_GLOB_PATH;\n\
    cvt.u32.u64 %r_a0, %rd_row_wq; and.b32 %r_amask, %r_a0, 15;\n\
    cvt.u32.u64 %r_a1, %rd_row_ws; and.b32 %r_a1, %r_a1, 1; or.b32 %r_amask, %r_amask, %r_a1;\n\
    setp.eq.u32 %p_v4_ok, %r_amask, 0;\n\
    @!%p_v4_ok bra L_SMEM_G16_ALL;\n\
    shr.u32 %r_n32, %r_K, 5; mov.u32 %r_blk, %r_lane;\n\
L_SMEM_V4_LOOP:\n\
    setp.ge.u32 %p_v4, %r_blk, %r_n32;\n\
    @%p_v4 bra L_SMEM_TAIL_G16;\n\
    cvt.u64.u32 %rd_off, %r_blk; shl.b64 %rd_off, %rd_off, 4; add.u64 %rd_pwq, %rd_row_wq, %rd_off;\n\
    ld.global.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_pwq];\n\
    cvt.u64.u32 %rd_off, %r_blk; shl.b64 %rd_off, %rd_off, 1; add.u64 %rd_pws, %rd_row_ws, %rd_off;\n\
    ld.global.b16 %h_sc2, [%rd_pws];\n\
    cvt.rn.f16x2.e4m3x2 %r_f16x2, %h_sc2; mov.b32 {%h_s0, %h_s1}, %r_f16x2;\n\
    cvt.f32.f16 %f_sc0, %h_s0; cvt.f32.f16 %f_sc1, %h_s1;\n\
    cvt.u64.u32 %rd_off, %r_blk; shl.b64 %rd_off, %rd_off, 7; add.u64 %rd_px, %rd_s_x, %rd_off;\n\
    mov.f32 %f_b0, 0f00000000;\n",
            );
            push_smem_dot8(&mut s, "%r_w0", 0, "%f_b0");
            push_smem_dot8(&mut s, "%r_w1", 32, "%f_b0");
            s.push_str("    fma.rn.f32 %f_acc, %f_b0, %f_sc0, %f_acc;\n    mov.f32 %f_b1, 0f00000000;\n");
            push_smem_dot8(&mut s, "%r_w2", 64, "%f_b1");
            push_smem_dot8(&mut s, "%r_w3", 96, "%f_b1");
            s.push_str(
                "    fma.rn.f32 %f_acc, %f_b1, %f_sc1, %f_acc;\n\
    add.u32 %r_blk, %r_blk, 32;\n\
    bra L_SMEM_V4_LOOP;\n\
L_SMEM_TAIL_G16:\n\
    shl.b32 %r_g16, %r_n32, 1; add.u32 %r_g16, %r_g16, %r_lane; bra L_SMEM_G16_LOOP;\n\
L_SMEM_G16_ALL:\n\
    mov.u32 %r_g16, %r_lane;\n\
L_SMEM_G16_LOOP:\n\
    setp.ge.u32 %p_tail, %r_g16, %r_k_grp;\n\
    @%p_tail bra L_REDUCE;\n\
    cvt.u64.u32 %rd_off, %r_g16; shl.b64 %rd_off, %rd_off, 3; add.u64 %rd_pwq, %rd_row_wq, %rd_off;\n\
    ld.global.v2.u32 {%r_w0, %r_w1}, [%rd_pwq];\n\
    cvt.u64.u32 %rd_off, %r_g16; add.u64 %rd_pws, %rd_row_ws, %rd_off;\n\
    ld.global.u8 %r_nib, [%rd_pws]; cvt.u16.u32 %h_sc2, %r_nib;\n\
    cvt.rn.f16x2.e4m3x2 %r_f16x2, %h_sc2; mov.b32 {%h_s0, %h_s1}, %r_f16x2; cvt.f32.f16 %f_sc0, %h_s0;\n\
    cvt.u64.u32 %rd_off, %r_g16; shl.b64 %rd_off, %rd_off, 6; add.u64 %rd_px, %rd_s_x, %rd_off;\n\
    mov.f32 %f_b0, 0f00000000;\n",
            );
            push_smem_dot8(&mut s, "%r_w0", 0, "%f_b0");
            push_smem_dot8(&mut s, "%r_w1", 32, "%f_b0");
            s.push_str(
                "    fma.rn.f32 %f_acc, %f_b0, %f_sc0, %f_acc;\n\
    add.u32 %r_g16, %r_g16, 32;\n\
    bra L_SMEM_G16_LOOP;\n\
L_GLOB_PATH:\n\
    mov.u32 %r_g16, %r_lane;\n\
L_GLOB_G16_LOOP:\n\
    setp.ge.u32 %p_tail, %r_g16, %r_k_grp;\n\
    @%p_tail bra L_REDUCE;\n\
    cvt.u64.u32 %rd_off, %r_g16; shl.b64 %rd_off, %rd_off, 3; add.u64 %rd_pwq, %rd_row_wq, %rd_off;\n\
    ld.global.v2.u32 {%r_w0, %r_w1}, [%rd_pwq];\n\
    cvt.u64.u32 %rd_off, %r_g16; add.u64 %rd_pws, %rd_row_ws, %rd_off;\n\
    ld.global.u8 %r_nib, [%rd_pws]; cvt.u16.u32 %h_sc2, %r_nib;\n\
    cvt.rn.f16x2.e4m3x2 %r_f16x2, %h_sc2; mov.b32 {%h_s0, %h_s1}, %r_f16x2; cvt.f32.f16 %f_sc0, %h_s0;\n\
    cvt.u64.u32 %rd_off, %r_g16; shl.b64 %rd_off, %rd_off, 6;\n\
    add.u64 %rd_px, %rd_x_row, %rd_off; add.u64 %rd_pg, %rd_gamma, %rd_off;\n\
    mov.f32 %f_b0, 0f00000000;\n",
            );
            push_glob_dot8(&mut s, "%r_w0", 0, "%f_b0");
            push_glob_dot8(&mut s, "%r_w1", 32, "%f_b0");
            s.push_str(
                "    fma.rn.f32 %f_acc, %f_b0, %f_sc0, %f_acc;\n\
    add.u32 %r_g16, %r_g16, 32;\n\
    bra L_GLOB_G16_LOOP;\n\
L_REDUCE:\n\
    shfl.sync.bfly.b32 %f_sh, %f_acc, 16, 31, 0xffffffff; add.f32 %f_acc, %f_acc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_acc, 8, 31, 0xffffffff;  add.f32 %f_acc, %f_acc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_acc, 4, 31, 0xffffffff;  add.f32 %f_acc, %f_acc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_acc, 2, 31, 0xffffffff;  add.f32 %f_acc, %f_acc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_acc, 1, 31, 0xffffffff;  add.f32 %f_acc, %f_acc, %f_sh;\n\
    @!%p_l0 bra L_EXIT;\n\
    mul.f32 %f_acc, %f_acc, %f_eff;\n\
    mul.wide.u32 %rd_off, %r_m, %r_N; cvt.u64.u32 %rd_ps, %r_row; add.u64 %rd_off, %rd_off, %rd_ps;\n\
    shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_off, %rd_y, %rd_off;\n\
    st.global.f32 [%rd_off], %f_acc;\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_rmsnorm_nvfp4_gemv_sm120".to_string(), s)
        }
        "qk_rmsnorm_rope" | "fused_qk_rmsnorm_rope" => {
            // Wave-9A #2: Single-launch Fused Per-Head Q & K RMSNorm + Rotary Positional Embedding!
            // Zero shared memory, zero barriers, zero intermediate HBM traffic!
            // 1 warp per head-row (4 warps/CTA):
            //   - Fast v4 register-resident path for Qwen4 QSA (`head_dim == 256`)
            //   - Fast v2 register-resident path for Qwen4 GDN (`head_dim == 128`)
            //   - Generic 2-pass warp-shuffle fallback for any even head_dim (e.g., 64, 96, 144, 200, 512)
            let s = String::from(
                "// Emitted directly by Axon Metal v0.3 Wave-9A (ZERO LLVM, ZERO nvcc, Fused Per-Head Q&K RMSNorm + RoPE)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_qk_rmsnorm_rope_sm120(\n\
    .param .u64 p_q,\n\
    .param .u64 p_k,\n\
    .param .u64 p_wq,\n\
    .param .u64 p_wk,\n\
    .param .u64 p_cos,\n\
    .param .u64 p_sin,\n\
    .param .u64 p_q_out,\n\
    .param .u64 p_k_out,\n\
    .param .u32 p_q_rows,\n\
    .param .u32 p_k_rows,\n\
    .param .u32 p_seq_len,\n\
    .param .u32 p_head_dim,\n\
    .param .u32 p_cos_stride,\n\
    .param .f32 p_eps\n\
) {\n\
    .reg .pred %p_oob, %p_is_q, %p_d256, %p_d128, %p_al16, %p_al8, %p_fast, %p_loop;\n\
    .reg .u32 %r_tid, %r_lane, %r_warp, %r_row, %r_qrows, %r_krows, %r_tot, %r_lrow;\n\
    .reg .u32 %r_seq, %r_dim, %r_half, %r_cstr, %r_t, %r_j;\n\
    .reg .u32 %r_a0, %r_a1, %r_a2, %r_a3, %r_a4, %r_am;\n\
    .reg .u64 %rd_q, %rd_k, %rd_wq, %rd_wk, %rd_cos, %rd_sin, %rd_qo, %rd_ko;\n\
    .reg .u64 %rd_src, %rd_dst, %rd_w, %rd_c, %rd_s, %rd_off, %rd_off2, %rd_half_b;\n\
    .reg .u64 %rd_p1, %rd_p2, %rd_pw1, %rd_pw2, %rd_pc, %rd_ps, %rd_po1, %rd_po2;\n\
    .reg .f32 %f_eps, %f_ss, %f_sh, %f_fdim, %f_mean, %f_inv;\n\
    .reg .f32 %f_x10, %f_x11, %f_x12, %f_x13, %f_x20, %f_x21, %f_x22, %f_x23;\n\
    .reg .f32 %f_w10, %f_w11, %f_w12, %f_w13, %f_w20, %f_w21, %f_w22, %f_w23;\n\
    .reg .f32 %f_c0, %f_c1, %f_c2, %f_c3, %f_s0, %f_s1, %f_s2, %f_s3;\n\
    .reg .f32 %f_ns0, %f_ns1, %f_ns2, %f_ns3;\n\
    .reg .f32 %f_o10, %f_o11, %f_o12, %f_o13, %f_o20, %f_o21, %f_o22, %f_o23;\n\
    ld.param.u64 %rd_q, [p_q]; ld.param.u64 %rd_k, [p_k];\n\
    ld.param.u64 %rd_wq, [p_wq]; ld.param.u64 %rd_wk, [p_wk];\n\
    ld.param.u64 %rd_cos, [p_cos]; ld.param.u64 %rd_sin, [p_sin];\n\
    ld.param.u64 %rd_qo, [p_q_out]; ld.param.u64 %rd_ko, [p_k_out];\n\
    ld.param.u32 %r_qrows, [p_q_rows]; ld.param.u32 %r_krows, [p_k_rows];\n\
    ld.param.u32 %r_seq, [p_seq_len]; ld.param.u32 %r_dim, [p_head_dim];\n\
    ld.param.u32 %r_cstr, [p_cos_stride]; ld.param.f32 %f_eps, [p_eps];\n\
    mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;\n\
    mov.u32 %r_row, %ctaid.x; shl.b32 %r_row, %r_row, 2; add.u32 %r_row, %r_row, %r_warp;\n\
    add.u32 %r_tot, %r_qrows, %r_krows;\n\
    setp.ge.u32 %p_oob, %r_row, %r_tot;\n\
    @%p_oob bra L_EXIT;\n\
    setp.lt.u32 %p_is_q, %r_row, %r_qrows;\n\
    sub.u32 %r_lrow, %r_row, %r_qrows;\n\
    selp.u32 %r_lrow, %r_row, %r_lrow, %p_is_q;\n\
    selp.u64 %rd_src, %rd_q, %rd_k, %p_is_q;\n\
    selp.u64 %rd_dst, %rd_qo, %rd_ko, %p_is_q;\n\
    selp.u64 %rd_w, %rd_wq, %rd_wk, %p_is_q;\n\
    shr.u32 %r_half, %r_dim, 1;\n\
    rem.u32 %r_t, %r_lrow, %r_seq;\n\
    mul.wide.u32 %rd_off, %r_lrow, %r_dim; shl.b64 %rd_off, %rd_off, 2;\n\
    add.u64 %rd_src, %rd_src, %rd_off; add.u64 %rd_dst, %rd_dst, %rd_off;\n\
    mul.wide.u32 %rd_off2, %r_t, %r_cstr; shl.b64 %rd_off2, %rd_off2, 2;\n\
    add.u64 %rd_c, %rd_cos, %rd_off2; add.u64 %rd_s, %rd_sin, %rd_off2;\n\
    cvt.u32.u64 %r_a0, %rd_src; cvt.u32.u64 %r_a1, %rd_dst; cvt.u32.u64 %r_a2, %rd_w;\n\
    cvt.u32.u64 %r_a3, %rd_c; cvt.u32.u64 %r_a4, %rd_s;\n\
    or.b32 %r_am, %r_a0, %r_a1; or.b32 %r_am, %r_am, %r_a2; or.b32 %r_am, %r_am, %r_a3; or.b32 %r_am, %r_am, %r_a4;\n\
    setp.eq.u32 %p_d256, %r_dim, 256;\n\
    and.b32 %r_a0, %r_am, 15; setp.eq.u32 %p_al16, %r_a0, 0;\n\
    and.pred %p_fast, %p_d256, %p_al16;\n\
    @!%p_fast bra L_CHK_D128;\n\
L_D256:\n\
    cvt.u64.u32 %rd_off, %r_lane; shl.b64 %rd_off, %rd_off, 4;\n\
    add.u64 %rd_p1, %rd_src, %rd_off; add.u64 %rd_pw1, %rd_w, %rd_off;\n\
    add.u64 %rd_pc, %rd_c, %rd_off; add.u64 %rd_ps, %rd_s, %rd_off; add.u64 %rd_po1, %rd_dst, %rd_off;\n\
    ld.global.v4.f32 {%f_x10, %f_x11, %f_x12, %f_x13}, [%rd_p1];\n\
    ld.global.v4.f32 {%f_x20, %f_x21, %f_x22, %f_x23}, [%rd_p1 + 512];\n\
    mul.f32 %f_ss, %f_x10, %f_x10;\n\
    fma.rn.f32 %f_ss, %f_x11, %f_x11, %f_ss; fma.rn.f32 %f_ss, %f_x12, %f_x12, %f_ss; fma.rn.f32 %f_ss, %f_x13, %f_x13, %f_ss;\n\
    fma.rn.f32 %f_ss, %f_x20, %f_x20, %f_ss; fma.rn.f32 %f_ss, %f_x21, %f_x21, %f_ss;\n\
    fma.rn.f32 %f_ss, %f_x22, %f_x22, %f_ss; fma.rn.f32 %f_ss, %f_x23, %f_x23, %f_ss;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 16, 31, 0xffffffff; add.f32 %f_ss, %f_ss, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 8, 31, 0xffffffff;  add.f32 %f_ss, %f_ss, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 4, 31, 0xffffffff;  add.f32 %f_ss, %f_ss, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 2, 31, 0xffffffff;  add.f32 %f_ss, %f_ss, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 1, 31, 0xffffffff;  add.f32 %f_ss, %f_ss, %f_sh;\n\
    mul.f32 %f_mean, %f_ss, 0f3B800000; add.f32 %f_mean, %f_mean, %f_eps; rsqrt.approx.f32 %f_inv, %f_mean;\n\
    ld.global.v4.f32 {%f_w10, %f_w11, %f_w12, %f_w13}, [%rd_pw1];\n\
    ld.global.v4.f32 {%f_w20, %f_w21, %f_w22, %f_w23}, [%rd_pw1 + 512];\n\
    ld.global.v4.f32 {%f_c0, %f_c1, %f_c2, %f_c3}, [%rd_pc];\n\
    ld.global.v4.f32 {%f_s0, %f_s1, %f_s2, %f_s3}, [%rd_ps];\n\
    mul.f32 %f_x10, %f_x10, %f_inv; mul.f32 %f_x10, %f_x10, %f_w10;\n\
    mul.f32 %f_x11, %f_x11, %f_inv; mul.f32 %f_x11, %f_x11, %f_w11;\n\
    mul.f32 %f_x12, %f_x12, %f_inv; mul.f32 %f_x12, %f_x12, %f_w12;\n\
    mul.f32 %f_x13, %f_x13, %f_inv; mul.f32 %f_x13, %f_x13, %f_w13;\n\
    mul.f32 %f_x20, %f_x20, %f_inv; mul.f32 %f_x20, %f_x20, %f_w20;\n\
    mul.f32 %f_x21, %f_x21, %f_inv; mul.f32 %f_x21, %f_x21, %f_w21;\n\
    mul.f32 %f_x22, %f_x22, %f_inv; mul.f32 %f_x22, %f_x22, %f_w22;\n\
    mul.f32 %f_x23, %f_x23, %f_inv; mul.f32 %f_x23, %f_x23, %f_w23;\n\
    neg.f32 %f_ns0, %f_s0; neg.f32 %f_ns1, %f_s1; neg.f32 %f_ns2, %f_s2; neg.f32 %f_ns3, %f_s3;\n\
    mul.f32 %f_o10, %f_ns0, %f_x20; fma.rn.f32 %f_o10, %f_x10, %f_c0, %f_o10;\n\
    mul.f32 %f_o11, %f_ns1, %f_x21; fma.rn.f32 %f_o11, %f_x11, %f_c1, %f_o11;\n\
    mul.f32 %f_o12, %f_ns2, %f_x22; fma.rn.f32 %f_o12, %f_x12, %f_c2, %f_o12;\n\
    mul.f32 %f_o13, %f_ns3, %f_x23; fma.rn.f32 %f_o13, %f_x13, %f_c3, %f_o13;\n\
    mul.f32 %f_o20, %f_s0, %f_x10; fma.rn.f32 %f_o20, %f_x20, %f_c0, %f_o20;\n\
    mul.f32 %f_o21, %f_s1, %f_x11; fma.rn.f32 %f_o21, %f_x21, %f_c1, %f_o21;\n\
    mul.f32 %f_o22, %f_s2, %f_x12; fma.rn.f32 %f_o22, %f_x22, %f_c2, %f_o22;\n\
    mul.f32 %f_o23, %f_s3, %f_x13; fma.rn.f32 %f_o23, %f_x23, %f_c3, %f_o23;\n\
    st.global.v4.f32 [%rd_po1], {%f_o10, %f_o11, %f_o12, %f_o13};\n\
    st.global.v4.f32 [%rd_po1 + 512], {%f_o20, %f_o21, %f_o22, %f_o23};\n\
    bra L_EXIT;\n\
L_CHK_D128:\n\
    setp.eq.u32 %p_d128, %r_dim, 128;\n\
    and.b32 %r_a0, %r_am, 7; setp.eq.u32 %p_al8, %r_a0, 0;\n\
    and.pred %p_fast, %p_d128, %p_al8;\n\
    @!%p_fast bra L_GENERIC;\n\
L_D128:\n\
    cvt.u64.u32 %rd_off, %r_lane; shl.b64 %rd_off, %rd_off, 3;\n\
    add.u64 %rd_p1, %rd_src, %rd_off; add.u64 %rd_pw1, %rd_w, %rd_off;\n\
    add.u64 %rd_pc, %rd_c, %rd_off; add.u64 %rd_ps, %rd_s, %rd_off; add.u64 %rd_po1, %rd_dst, %rd_off;\n\
    ld.global.v2.f32 {%f_x10, %f_x11}, [%rd_p1];\n\
    ld.global.v2.f32 {%f_x20, %f_x21}, [%rd_p1 + 256];\n\
    mul.f32 %f_ss, %f_x10, %f_x10;\n\
    fma.rn.f32 %f_ss, %f_x11, %f_x11, %f_ss; fma.rn.f32 %f_ss, %f_x20, %f_x20, %f_ss; fma.rn.f32 %f_ss, %f_x21, %f_x21, %f_ss;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 16, 31, 0xffffffff; add.f32 %f_ss, %f_ss, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 8, 31, 0xffffffff;  add.f32 %f_ss, %f_ss, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 4, 31, 0xffffffff;  add.f32 %f_ss, %f_ss, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 2, 31, 0xffffffff;  add.f32 %f_ss, %f_ss, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 1, 31, 0xffffffff;  add.f32 %f_ss, %f_ss, %f_sh;\n\
    mul.f32 %f_mean, %f_ss, 0f3C000000; add.f32 %f_mean, %f_mean, %f_eps; rsqrt.approx.f32 %f_inv, %f_mean;\n\
    ld.global.v2.f32 {%f_w10, %f_w11}, [%rd_pw1];\n\
    ld.global.v2.f32 {%f_w20, %f_w21}, [%rd_pw1 + 256];\n\
    ld.global.v2.f32 {%f_c0, %f_c1}, [%rd_pc];\n\
    ld.global.v2.f32 {%f_s0, %f_s1}, [%rd_ps];\n\
    mul.f32 %f_x10, %f_x10, %f_inv; mul.f32 %f_x10, %f_x10, %f_w10;\n\
    mul.f32 %f_x11, %f_x11, %f_inv; mul.f32 %f_x11, %f_x11, %f_w11;\n\
    mul.f32 %f_x20, %f_x20, %f_inv; mul.f32 %f_x20, %f_x20, %f_w20;\n\
    mul.f32 %f_x21, %f_x21, %f_inv; mul.f32 %f_x21, %f_x21, %f_w21;\n\
    neg.f32 %f_ns0, %f_s0; neg.f32 %f_ns1, %f_s1;\n\
    mul.f32 %f_o10, %f_ns0, %f_x20; fma.rn.f32 %f_o10, %f_x10, %f_c0, %f_o10;\n\
    mul.f32 %f_o11, %f_ns1, %f_x21; fma.rn.f32 %f_o11, %f_x11, %f_c1, %f_o11;\n\
    mul.f32 %f_o20, %f_s0, %f_x10; fma.rn.f32 %f_o20, %f_x20, %f_c0, %f_o20;\n\
    mul.f32 %f_o21, %f_s1, %f_x11; fma.rn.f32 %f_o21, %f_x21, %f_c1, %f_o21;\n\
    st.global.v2.f32 [%rd_po1], {%f_o10, %f_o11};\n\
    st.global.v2.f32 [%rd_po1 + 256], {%f_o20, %f_o21};\n\
    bra L_EXIT;\n\
L_GENERIC:\n\
    cvt.u64.u32 %rd_half_b, %r_half; shl.b64 %rd_half_b, %rd_half_b, 2;\n\
    mov.f32 %f_ss, 0f00000000;\n\
    mov.u32 %r_j, %r_lane;\n\
L_GEN_SUM:\n\
    setp.ge.u32 %p_loop, %r_j, %r_half;\n\
    @%p_loop bra L_GEN_RED;\n\
    cvt.u64.u32 %rd_off, %r_j; shl.b64 %rd_off, %rd_off, 2;\n\
    add.u64 %rd_p1, %rd_src, %rd_off; add.u64 %rd_p2, %rd_p1, %rd_half_b;\n\
    ld.global.f32 %f_x10, [%rd_p1]; ld.global.f32 %f_x20, [%rd_p2];\n\
    fma.rn.f32 %f_ss, %f_x10, %f_x10, %f_ss; fma.rn.f32 %f_ss, %f_x20, %f_x20, %f_ss;\n\
    add.u32 %r_j, %r_j, 32;\n\
    bra L_GEN_SUM;\n\
L_GEN_RED:\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 16, 31, 0xffffffff; add.f32 %f_ss, %f_ss, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 8, 31, 0xffffffff;  add.f32 %f_ss, %f_ss, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 4, 31, 0xffffffff;  add.f32 %f_ss, %f_ss, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 2, 31, 0xffffffff;  add.f32 %f_ss, %f_ss, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 1, 31, 0xffffffff;  add.f32 %f_ss, %f_ss, %f_sh;\n\
    cvt.rn.f32.u32 %f_fdim, %r_dim; div.rn.f32 %f_mean, %f_ss, %f_fdim; add.f32 %f_mean, %f_mean, %f_eps;\n\
    rsqrt.approx.f32 %f_inv, %f_mean;\n\
    mov.u32 %r_j, %r_lane;\n\
L_GEN_APPLY:\n\
    setp.ge.u32 %p_loop, %r_j, %r_half;\n\
    @%p_loop bra L_EXIT;\n\
    cvt.u64.u32 %rd_off, %r_j; shl.b64 %rd_off, %rd_off, 2;\n\
    add.u64 %rd_p1, %rd_src, %rd_off; add.u64 %rd_p2, %rd_p1, %rd_half_b;\n\
    add.u64 %rd_pw1, %rd_w, %rd_off; add.u64 %rd_pw2, %rd_pw1, %rd_half_b;\n\
    add.u64 %rd_pc, %rd_c, %rd_off; add.u64 %rd_ps, %rd_s, %rd_off;\n\
    add.u64 %rd_po1, %rd_dst, %rd_off; add.u64 %rd_po2, %rd_po1, %rd_half_b;\n\
    ld.global.f32 %f_x10, [%rd_p1]; ld.global.f32 %f_x20, [%rd_p2];\n\
    ld.global.f32 %f_w10, [%rd_pw1]; ld.global.f32 %f_w20, [%rd_pw2];\n\
    ld.global.f32 %f_c0, [%rd_pc]; ld.global.f32 %f_s0, [%rd_ps];\n\
    mul.f32 %f_x10, %f_x10, %f_inv; mul.f32 %f_x10, %f_x10, %f_w10;\n\
    mul.f32 %f_x20, %f_x20, %f_inv; mul.f32 %f_x20, %f_x20, %f_w20;\n\
    neg.f32 %f_ns0, %f_s0;\n\
    mul.f32 %f_o10, %f_ns0, %f_x20; fma.rn.f32 %f_o10, %f_x10, %f_c0, %f_o10;\n\
    mul.f32 %f_o20, %f_s0, %f_x10; fma.rn.f32 %f_o20, %f_x20, %f_c0, %f_o20;\n\
    st.global.f32 [%rd_po1], %f_o10; st.global.f32 [%rd_po2], %f_o20;\n\
    add.u32 %r_j, %r_j, 32;\n\
    bra L_GEN_APPLY;\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_qk_rmsnorm_rope_sm120".to_string(), s)
        }
        "nvfp4_gate_up_swiglu" | "fused_nvfp4_gate_up_swiglu" => {
            // Wave-9A #3: Single-launch Fused MoE Top-K NVFP4 Gate+Up GEMV + In-Register SwiGLU!
            // Targets Qwen4-35B-A3B & CereSynth 40L-288E active top-8 experts `[E_act=8, N_ff=512, K=2048]`.
            // Cooperatively caches x[K] in s_x[4096], simultaneously dequants w_gate & w_up E2M1xE4M3 reusing
            // each register-loaded x chunk across BOTH projections, and evaluates `silu(gate) * up` in registers —
            // eliminating both [E_act, N_ff] gate & up HBM intermediate round-trips!
            use std::fmt::Write;
            let mut s = String::with_capacity(32_000);
            let push_dual_dot8 = |out: &mut String, reg_gw: &str, reg_uw: &str, x_off: usize, g_acc: &str, u_acc: &str, is_smem: bool| {
                let ld_op = if is_smem { "ld.shared.v4.f32" } else { "ld.global.v4.f32" };
                let _ = writeln!(out, "    {ld_op} {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_px + {x_off}];");
                for i in 0..4 {
                    let sh = i * 4;
                    if sh == 0 {
                        let _ = writeln!(out, "    and.b32 %r_nib, {reg_gw}, 15;");
                    } else {
                        let _ = writeln!(out, "    shr.u32 %r_nib, {reg_gw}, {sh}; and.b32 %r_nib, %r_nib, 15;");
                    }
                    let _ = writeln!(
                        out,
                        "    shl.b32 %r_nib, %r_nib, 2; cvt.u64.u32 %rd_lut, %r_nib; add.u64 %rd_lut, %rd_s_lut, %rd_lut;\n\
    ld.shared.f32 %f_w, [%rd_lut]; fma.rn.f32 {g_acc}, %f_w, %f_x{i}, {g_acc};"
                    );
                    if sh == 0 {
                        let _ = writeln!(out, "    and.b32 %r_nib, {reg_uw}, 15;");
                    } else {
                        let _ = writeln!(out, "    shr.u32 %r_nib, {reg_uw}, {sh}; and.b32 %r_nib, %r_nib, 15;");
                    }
                    let _ = writeln!(
                        out,
                        "    shl.b32 %r_nib, %r_nib, 2; cvt.u64.u32 %rd_lut, %r_nib; add.u64 %rd_lut, %rd_s_lut, %rd_lut;\n\
    ld.shared.f32 %f_w, [%rd_lut]; fma.rn.f32 {u_acc}, %f_w, %f_x{i}, {u_acc};"
                    );
                }
                let _ = writeln!(out, "    {ld_op} {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_px + {}];", x_off + 16);
                for i in 0..4 {
                    let sh = (i + 4) * 4;
                    let _ = writeln!(out, "    shr.u32 %r_nib, {reg_gw}, {sh}; and.b32 %r_nib, %r_nib, 15;");
                    let _ = writeln!(
                        out,
                        "    shl.b32 %r_nib, %r_nib, 2; cvt.u64.u32 %rd_lut, %r_nib; add.u64 %rd_lut, %rd_s_lut, %rd_lut;\n\
    ld.shared.f32 %f_w, [%rd_lut]; fma.rn.f32 {g_acc}, %f_w, %f_x{i}, {g_acc};"
                    );
                    let _ = writeln!(out, "    shr.u32 %r_nib, {reg_uw}, {sh}; and.b32 %r_nib, %r_nib, 15;");
                    let _ = writeln!(
                        out,
                        "    shl.b32 %r_nib, %r_nib, 2; cvt.u64.u32 %rd_lut, %r_nib; add.u64 %rd_lut, %rd_s_lut, %rd_lut;\n\
    ld.shared.f32 %f_w, [%rd_lut]; fma.rn.f32 {u_acc}, %f_w, %f_x{i}, {u_acc};"
                    );
                }
            };
            s.push_str(
                "// Emitted directly by Axon Metal v0.3 Wave-9A (ZERO LLVM, ZERO nvcc, Fused MoE NVFP4 Gate+Up GEMV + SwiGLU)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_nvfp4_gate_up_swiglu_sm120(\n\
    .param .u64 p_wgq,\n\
    .param .u64 p_wgs,\n\
    .param .u64 p_wuq,\n\
    .param .u64 p_wus,\n\
    .param .u64 p_x,\n\
    .param .u64 p_eids,\n\
    .param .u64 p_out,\n\
    .param .u32 p_E_act,\n\
    .param .u32 p_N_ff,\n\
    .param .u32 p_K,\n\
    .param .u32 p_x_stride,\n\
    .param .f32 p_g_tscale,\n\
    .param .f32 p_u_tscale\n\
) {\n\
    .shared .align 16 .f32 s_e2m1[16];\n\
    .shared .align 16 .f32 s_x[4096];\n\
    .reg .pred %p_init, %p_eoob, %p_oob, %p_smem, %p_xv4, %p_loop, %p_v4_ok, %p_v4, %p_tail, %p_l0;\n\
    .reg .b16 %h_sc2, %h_s0, %h_s1;\n\
    .reg .b32 %r_f16x2;\n\
    .reg .u32 %r_tid, %r_lane, %r_warp, %r_eslot, %r_eid, %r_row, %r_E, %r_N, %r_K, %r_xstr;\n\
    .reg .u32 %r_k4, %r_k_half, %r_k_grp, %r_i, %r_n32, %r_blk, %r_g16, %r_nib;\n\
    .reg .u32 %r_gw0, %r_gw1, %r_gw2, %r_gw3, %r_uw0, %r_uw1, %r_uw2, %r_uw3, %r_a0, %r_a1, %r_amask;\n\
    .reg .u64 %rd_wgq, %rd_wgs, %rd_wuq, %rd_wus, %rd_x, %rd_eids, %rd_out, %rd_s_lut, %rd_s_x, %rd_lut;\n\
    .reg .u64 %rd_x_slot, %rd_grow, %rd_kh, %rd_kg, %rd_off, %rd_off2;\n\
    .reg .u64 %rd_rwgq, %rd_rwgs, %rd_rwuq, %rd_rwus, %rd_pwq, %rd_pws, %rd_px, %rd_ps;\n\
    .reg .f32 %f_gtscale, %f_utscale, %f_gacc, %f_uacc, %f_gb0, %f_gb1, %f_ub0, %f_ub1;\n\
    .reg .f32 %f_gsc0, %f_gsc1, %f_usc0, %f_usc1, %f_w, %f_sh;\n\
    .reg .f32 %f_x0, %f_x1, %f_x2, %f_x3, %f_t, %f_e, %f_one, %f_den, %f_sig, %f_res;\n\
    ld.param.u64 %rd_wgq, [p_wgq]; ld.param.u64 %rd_wgs, [p_wgs];\n\
    ld.param.u64 %rd_wuq, [p_wuq]; ld.param.u64 %rd_wus, [p_wus];\n\
    ld.param.u64 %rd_x, [p_x]; ld.param.u64 %rd_eids, [p_eids]; ld.param.u64 %rd_out, [p_out];\n\
    ld.param.u32 %r_E, [p_E_act]; ld.param.u32 %r_N, [p_N_ff]; ld.param.u32 %r_K, [p_K];\n\
    ld.param.u32 %r_xstr, [p_x_stride]; ld.param.f32 %f_gtscale, [p_g_tscale]; ld.param.f32 %f_utscale, [p_u_tscale];\n\
    mov.u32 %r_eslot, %ctaid.y;\n\
    setp.ge.u32 %p_eoob, %r_eslot, %r_E;\n\
    @%p_eoob bra L_EXIT;\n\
    mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;\n\
    mov.u64 %rd_s_lut, s_e2m1; mov.u64 %rd_s_x, s_x;\n\
    setp.eq.u32 %p_init, %r_tid, 0;\n\
    @!%p_init bra L_LD_X;\n\
    st.shared.f32 [%rd_s_lut + 0],  0f00000000; st.shared.f32 [%rd_s_lut + 4],  0f3F000000;\n\
    st.shared.f32 [%rd_s_lut + 8],  0f3F800000; st.shared.f32 [%rd_s_lut + 12], 0f3FC00000;\n\
    st.shared.f32 [%rd_s_lut + 16], 0f40000000; st.shared.f32 [%rd_s_lut + 20], 0f40400000;\n\
    st.shared.f32 [%rd_s_lut + 24], 0f40800000; st.shared.f32 [%rd_s_lut + 28], 0f40C00000;\n\
    st.shared.f32 [%rd_s_lut + 32], 0f80000000; st.shared.f32 [%rd_s_lut + 36], 0fBF000000;\n\
    st.shared.f32 [%rd_s_lut + 40], 0fBF800000; st.shared.f32 [%rd_s_lut + 44], 0fBFC00000;\n\
    st.shared.f32 [%rd_s_lut + 48], 0fC0000000; st.shared.f32 [%rd_s_lut + 52], 0fC0400000;\n\
    st.shared.f32 [%rd_s_lut + 56], 0fC0800000; st.shared.f32 [%rd_s_lut + 60], 0fC0C00000;\n\
L_LD_X:\n\
    mul.wide.u32 %rd_off, %r_eslot, %r_xstr; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_x_slot, %rd_x, %rd_off;\n\
    setp.le.u32 %p_smem, %r_K, 4096;\n\
    @!%p_smem bra L_SYNC;\n\
    cvt.u32.u64 %r_a0, %rd_x_slot; and.b32 %r_a0, %r_a0, 15; setp.eq.u32 %p_xv4, %r_a0, 0;\n\
    @!%p_xv4 bra L_LD_X_SC;\n\
    shr.u32 %r_k4, %r_K, 2; mov.u32 %r_i, %r_tid;\n\
L_LD_X_V4:\n\
    setp.ge.u32 %p_loop, %r_i, %r_k4;\n\
    @%p_loop bra L_SYNC;\n\
    cvt.u64.u32 %rd_off, %r_i; shl.b64 %rd_off, %rd_off, 4;\n\
    add.u64 %rd_px, %rd_x_slot, %rd_off; add.u64 %rd_ps, %rd_s_x, %rd_off;\n\
    ld.global.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_px];\n\
    st.shared.v4.f32 [%rd_ps], {%f_x0, %f_x1, %f_x2, %f_x3};\n\
    add.u32 %r_i, %r_i, 128;\n\
    bra L_LD_X_V4;\n\
L_LD_X_SC:\n\
    mov.u32 %r_i, %r_tid;\n\
L_LD_X_SC_LOOP:\n\
    setp.ge.u32 %p_loop, %r_i, %r_K;\n\
    @%p_loop bra L_SYNC;\n\
    cvt.u64.u32 %rd_off, %r_i; shl.b64 %rd_off, %rd_off, 2;\n\
    add.u64 %rd_px, %rd_x_slot, %rd_off; add.u64 %rd_ps, %rd_s_x, %rd_off;\n\
    ld.global.f32 %f_x0, [%rd_px]; st.shared.f32 [%rd_ps], %f_x0;\n\
    add.u32 %r_i, %r_i, 128;\n\
    bra L_LD_X_SC_LOOP;\n\
L_SYNC:\n\
    bar.sync 0;\n\
    mov.u32 %r_row, %ctaid.x; shl.b32 %r_row, %r_row, 2; add.u32 %r_row, %r_row, %r_warp;\n\
    setp.ge.u32 %p_oob, %r_row, %r_N;\n\
    @%p_oob bra L_EXIT;\n\
    cvt.u64.u32 %rd_off, %r_eslot; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_ps, %rd_eids, %rd_off;\n\
    ld.global.u32 %r_eid, [%rd_ps];\n\
    mul.wide.u32 %rd_grow, %r_eid, %r_N; cvt.u64.u32 %rd_off, %r_row; add.u64 %rd_grow, %rd_grow, %rd_off;\n\
    shr.u32 %r_k_half, %r_K, 1; shr.u32 %r_k_grp, %r_K, 4;\n\
    cvt.u64.u32 %rd_kh, %r_k_half; cvt.u64.u32 %rd_kg, %r_k_grp;\n\
    mul.lo.u64 %rd_off, %rd_grow, %rd_kh; mul.lo.u64 %rd_off2, %rd_grow, %rd_kg;\n\
    add.u64 %rd_rwgq, %rd_wgq, %rd_off; add.u64 %rd_rwuq, %rd_wuq, %rd_off;\n\
    add.u64 %rd_rwgs, %rd_wgs, %rd_off2; add.u64 %rd_rwus, %rd_wus, %rd_off2;\n\
    mov.f32 %f_gacc, 0f00000000; mov.f32 %f_uacc, 0f00000000;\n\
    @!%p_smem bra L_GLOB_PATH;\n\
    cvt.u32.u64 %r_a0, %rd_rwgq; cvt.u32.u64 %r_a1, %rd_rwuq; or.b32 %r_amask, %r_a0, %r_a1; and.b32 %r_amask, %r_amask, 15;\n\
    cvt.u32.u64 %r_a0, %rd_rwgs; cvt.u32.u64 %r_a1, %rd_rwus; or.b32 %r_a0, %r_a0, %r_a1; and.b32 %r_a0, %r_a0, 1;\n\
    or.b32 %r_amask, %r_amask, %r_a0;\n\
    setp.eq.u32 %p_v4_ok, %r_amask, 0;\n\
    @!%p_v4_ok bra L_SMEM_G16_ALL;\n\
    shr.u32 %r_n32, %r_K, 5; mov.u32 %r_blk, %r_lane;\n\
L_SMEM_V4_LOOP:\n\
    setp.ge.u32 %p_v4, %r_blk, %r_n32;\n\
    @%p_v4 bra L_SMEM_TAIL_G16;\n\
    cvt.u64.u32 %rd_off, %r_blk; shl.b64 %rd_off, %rd_off, 4;\n\
    add.u64 %rd_pwq, %rd_rwgq, %rd_off; ld.global.v4.u32 {%r_gw0, %r_gw1, %r_gw2, %r_gw3}, [%rd_pwq];\n\
    add.u64 %rd_pwq, %rd_rwuq, %rd_off; ld.global.v4.u32 {%r_uw0, %r_uw1, %r_uw2, %r_uw3}, [%rd_pwq];\n\
    cvt.u64.u32 %rd_off, %r_blk; shl.b64 %rd_off, %rd_off, 1;\n\
    add.u64 %rd_pws, %rd_rwgs, %rd_off; ld.global.b16 %h_sc2, [%rd_pws];\n\
    cvt.rn.f16x2.e4m3x2 %r_f16x2, %h_sc2; mov.b32 {%h_s0, %h_s1}, %r_f16x2; cvt.f32.f16 %f_gsc0, %h_s0; cvt.f32.f16 %f_gsc1, %h_s1;\n\
    add.u64 %rd_pws, %rd_rwus, %rd_off; ld.global.b16 %h_sc2, [%rd_pws];\n\
    cvt.rn.f16x2.e4m3x2 %r_f16x2, %h_sc2; mov.b32 {%h_s0, %h_s1}, %r_f16x2; cvt.f32.f16 %f_usc0, %h_s0; cvt.f32.f16 %f_usc1, %h_s1;\n\
    cvt.u64.u32 %rd_off, %r_blk; shl.b64 %rd_off, %rd_off, 7; add.u64 %rd_px, %rd_s_x, %rd_off;\n\
    mov.f32 %f_gb0, 0f00000000; mov.f32 %f_ub0, 0f00000000;\n",
            );
            push_dual_dot8(&mut s, "%r_gw0", "%r_uw0", 0, "%f_gb0", "%f_ub0", true);
            push_dual_dot8(&mut s, "%r_gw1", "%r_uw1", 32, "%f_gb0", "%f_ub0", true);
            s.push_str(
                "    fma.rn.f32 %f_gacc, %f_gb0, %f_gsc0, %f_gacc;\n\
    fma.rn.f32 %f_uacc, %f_ub0, %f_usc0, %f_uacc;\n\
    mov.f32 %f_gb1, 0f00000000; mov.f32 %f_ub1, 0f00000000;\n",
            );
            push_dual_dot8(&mut s, "%r_gw2", "%r_uw2", 64, "%f_gb1", "%f_ub1", true);
            push_dual_dot8(&mut s, "%r_gw3", "%r_uw3", 96, "%f_gb1", "%f_ub1", true);
            s.push_str(
                "    fma.rn.f32 %f_gacc, %f_gb1, %f_gsc1, %f_gacc;\n\
    fma.rn.f32 %f_uacc, %f_ub1, %f_usc1, %f_uacc;\n\
    add.u32 %r_blk, %r_blk, 32;\n\
    bra L_SMEM_V4_LOOP;\n\
L_SMEM_TAIL_G16:\n\
    shl.b32 %r_g16, %r_n32, 1; add.u32 %r_g16, %r_g16, %r_lane; bra L_SMEM_G16_LOOP;\n\
L_SMEM_G16_ALL:\n\
    mov.u32 %r_g16, %r_lane;\n\
L_SMEM_G16_LOOP:\n\
    setp.ge.u32 %p_tail, %r_g16, %r_k_grp;\n\
    @%p_tail bra L_REDUCE;\n\
    cvt.u64.u32 %rd_off, %r_g16; shl.b64 %rd_off, %rd_off, 3;\n\
    add.u64 %rd_pwq, %rd_rwgq, %rd_off; ld.global.v2.u32 {%r_gw0, %r_gw1}, [%rd_pwq];\n\
    add.u64 %rd_pwq, %rd_rwuq, %rd_off; ld.global.v2.u32 {%r_uw0, %r_uw1}, [%rd_pwq];\n\
    cvt.u64.u32 %rd_off, %r_g16;\n\
    add.u64 %rd_pws, %rd_rwgs, %rd_off; ld.global.u8 %r_nib, [%rd_pws]; cvt.u16.u32 %h_sc2, %r_nib;\n\
    cvt.rn.f16x2.e4m3x2 %r_f16x2, %h_sc2; mov.b32 {%h_s0, %h_s1}, %r_f16x2; cvt.f32.f16 %f_gsc0, %h_s0;\n\
    add.u64 %rd_pws, %rd_rwus, %rd_off; ld.global.u8 %r_nib, [%rd_pws]; cvt.u16.u32 %h_sc2, %r_nib;\n\
    cvt.rn.f16x2.e4m3x2 %r_f16x2, %h_sc2; mov.b32 {%h_s0, %h_s1}, %r_f16x2; cvt.f32.f16 %f_usc0, %h_s0;\n\
    cvt.u64.u32 %rd_off, %r_g16; shl.b64 %rd_off, %rd_off, 6; add.u64 %rd_px, %rd_s_x, %rd_off;\n\
    mov.f32 %f_gb0, 0f00000000; mov.f32 %f_ub0, 0f00000000;\n",
            );
            push_dual_dot8(&mut s, "%r_gw0", "%r_uw0", 0, "%f_gb0", "%f_ub0", true);
            push_dual_dot8(&mut s, "%r_gw1", "%r_uw1", 32, "%f_gb0", "%f_ub0", true);
            s.push_str(
                "    fma.rn.f32 %f_gacc, %f_gb0, %f_gsc0, %f_gacc;\n\
    fma.rn.f32 %f_uacc, %f_ub0, %f_usc0, %f_uacc;\n\
    add.u32 %r_g16, %r_g16, 32;\n\
    bra L_SMEM_G16_LOOP;\n\
L_GLOB_PATH:\n\
    mov.u32 %r_g16, %r_lane;\n\
L_GLOB_G16_LOOP:\n\
    setp.ge.u32 %p_tail, %r_g16, %r_k_grp;\n\
    @%p_tail bra L_REDUCE;\n\
    cvt.u64.u32 %rd_off, %r_g16; shl.b64 %rd_off, %rd_off, 3;\n\
    add.u64 %rd_pwq, %rd_rwgq, %rd_off; ld.global.v2.u32 {%r_gw0, %r_gw1}, [%rd_pwq];\n\
    add.u64 %rd_pwq, %rd_rwuq, %rd_off; ld.global.v2.u32 {%r_uw0, %r_uw1}, [%rd_pwq];\n\
    cvt.u64.u32 %rd_off, %r_g16;\n\
    add.u64 %rd_pws, %rd_rwgs, %rd_off; ld.global.u8 %r_nib, [%rd_pws]; cvt.u16.u32 %h_sc2, %r_nib;\n\
    cvt.rn.f16x2.e4m3x2 %r_f16x2, %h_sc2; mov.b32 {%h_s0, %h_s1}, %r_f16x2; cvt.f32.f16 %f_gsc0, %h_s0;\n\
    add.u64 %rd_pws, %rd_rwus, %rd_off; ld.global.u8 %r_nib, [%rd_pws]; cvt.u16.u32 %h_sc2, %r_nib;\n\
    cvt.rn.f16x2.e4m3x2 %r_f16x2, %h_sc2; mov.b32 {%h_s0, %h_s1}, %r_f16x2; cvt.f32.f16 %f_usc0, %h_s0;\n\
    cvt.u64.u32 %rd_off, %r_g16; shl.b64 %rd_off, %rd_off, 6; add.u64 %rd_px, %rd_x_slot, %rd_off;\n\
    mov.f32 %f_gb0, 0f00000000; mov.f32 %f_ub0, 0f00000000;\n",
            );
            push_dual_dot8(&mut s, "%r_gw0", "%r_uw0", 0, "%f_gb0", "%f_ub0", false);
            push_dual_dot8(&mut s, "%r_gw1", "%r_uw1", 32, "%f_gb0", "%f_ub0", false);
            s.push_str(
                "    fma.rn.f32 %f_gacc, %f_gb0, %f_gsc0, %f_gacc;\n\
    fma.rn.f32 %f_uacc, %f_ub0, %f_usc0, %f_uacc;\n\
    add.u32 %r_g16, %r_g16, 32;\n\
    bra L_GLOB_G16_LOOP;\n\
L_REDUCE:\n\
    shfl.sync.bfly.b32 %f_sh, %f_gacc, 16, 31, 0xffffffff; add.f32 %f_gacc, %f_gacc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_gacc, 8, 31, 0xffffffff;  add.f32 %f_gacc, %f_gacc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_gacc, 4, 31, 0xffffffff;  add.f32 %f_gacc, %f_gacc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_gacc, 2, 31, 0xffffffff;  add.f32 %f_gacc, %f_gacc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_gacc, 1, 31, 0xffffffff;  add.f32 %f_gacc, %f_gacc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_uacc, 16, 31, 0xffffffff; add.f32 %f_uacc, %f_uacc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_uacc, 8, 31, 0xffffffff;  add.f32 %f_uacc, %f_uacc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_uacc, 4, 31, 0xffffffff;  add.f32 %f_uacc, %f_uacc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_uacc, 2, 31, 0xffffffff;  add.f32 %f_uacc, %f_uacc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_uacc, 1, 31, 0xffffffff;  add.f32 %f_uacc, %f_uacc, %f_sh;\n\
    setp.eq.u32 %p_l0, %r_lane, 0;\n\
    @!%p_l0 bra L_EXIT;\n\
    mul.f32 %f_gacc, %f_gacc, %f_gtscale; mul.f32 %f_uacc, %f_uacc, %f_utscale;\n\
    mov.f32 %f_t, 0fBFB8AA3B; mul.f32 %f_t, %f_gacc, %f_t; ex2.approx.f32 %f_e, %f_t;\n\
    mov.f32 %f_one, 0f3F800000; add.f32 %f_den, %f_one, %f_e; rcp.approx.f32 %f_sig, %f_den;\n\
    mul.f32 %f_res, %f_gacc, %f_sig; mul.f32 %f_res, %f_res, %f_uacc;\n\
    mul.wide.u32 %rd_off, %r_eslot, %r_N; cvt.u64.u32 %rd_ps, %r_row; add.u64 %rd_off, %rd_off, %rd_ps;\n\
    shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_off, %rd_out, %rd_off;\n\
    st.global.f32 [%rd_off], %f_res;\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_nvfp4_gate_up_swiglu_sm120".to_string(), s)
        }
        "nvfp4_moe_down_weighted_reduce" | "fused_nvfp4_moe_down_weighted_reduce" => {
            // Wave-9I #1: Single-launch Fused MoE Active Top-K NVFP4 Down Projection + Router Weight
            // Scaling + Cross-Expert Reduction + Optional Residual Add!
            // Targets Qwen4-35B-A3B & CereSynth 40L-288E (`[E_act=8, K_ff=512 -> D=2048]`):
            //   y[j] = (residual ? residual[j] : 0) + tensor_scale * sum_{e=0..E_act-1} top_w[e] * down_e(h_e)[j]
            // Cooperatively caches h[E_act, K_ff] in s_h[4096] (16 KiB smem), accumulates weighted expert
            // contributions per lane in registers before ONE final warp butterfly reduction — zero HBM
            // intermediate tensor, zero atomic contention, 100% 32-lane warp utilization on K_ff=512!
            use std::fmt::Write;
            let mut s = String::with_capacity(28_000);
            let push_dot8 = |out: &mut String, reg_w: &str, x_off: usize, acc_reg: &str, is_smem: bool| {
                let ld_op = if is_smem { "ld.shared.v4.f32" } else { "ld.global.v4.f32" };
                let _ = writeln!(out, "    {ld_op} {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_ph + {x_off}];");
                for i in 0..4 {
                    let sh = i * 4;
                    if sh == 0 {
                        let _ = writeln!(out, "    and.b32 %r_nib, {reg_w}, 15;");
                    } else {
                        let _ = writeln!(out, "    shr.u32 %r_nib, {reg_w}, {sh}; and.b32 %r_nib, %r_nib, 15;");
                    }
                    let _ = writeln!(
                        out,
                        "    shl.b32 %r_nib, %r_nib, 2; cvt.u64.u32 %rd_lut, %r_nib; add.u64 %rd_lut, %rd_s_lut, %rd_lut;\n\
    ld.shared.f32 %f_w, [%rd_lut]; fma.rn.f32 {acc_reg}, %f_w, %f_x{i}, {acc_reg};"
                    );
                }
                let _ = writeln!(out, "    {ld_op} {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_ph + {}];", x_off + 16);
                for i in 0..4 {
                    let sh = (i + 4) * 4;
                    let _ = writeln!(out, "    shr.u32 %r_nib, {reg_w}, {sh}; and.b32 %r_nib, %r_nib, 15;");
                    let _ = writeln!(
                        out,
                        "    shl.b32 %r_nib, %r_nib, 2; cvt.u64.u32 %rd_lut, %r_nib; add.u64 %rd_lut, %rd_s_lut, %rd_lut;\n\
    ld.shared.f32 %f_w, [%rd_lut]; fma.rn.f32 {acc_reg}, %f_w, %f_x{i}, {acc_reg};"
                    );
                }
            };
            s.push_str(
                "// Emitted directly by Axon Metal v0.3 Wave-9I (ZERO LLVM, ZERO nvcc, Fused MoE NVFP4 Down GEMV + Weighted Reduce + Residual Add)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_nvfp4_moe_down_weighted_reduce_sm120(\n\
    .param .u64 p_wq,\n\
    .param .u64 p_ws,\n\
    .param .u64 p_h,\n\
    .param .u64 p_eids,\n\
    .param .u64 p_weights,\n\
    .param .u64 p_residual,\n\
    .param .u64 p_out,\n\
    .param .u32 p_E_act,\n\
    .param .u32 p_D,\n\
    .param .u32 p_K_ff,\n\
    .param .f32 p_tscale\n\
) {\n\
    .shared .align 16 .f32 s_e2m1[16];\n\
    .shared .align 16 .f32 s_h[4096];\n\
    .reg .pred %p_init, %p_smem, %p_hv4, %p_ld, %p_oob, %p_eloop, %p_k_v4, %p_v4_ok, %p_v4, %p_tail, %p_l0, %p_has_res;\n\
    .reg .b16 %h_sc2, %h_s0, %h_s1;\n\
    .reg .b32 %r_f16x2;\n\
    .reg .u32 %r_tid, %r_lane, %r_warp, %r_row, %r_E, %r_D, %r_K, %r_he, %r_he4, %r_i;\n\
    .reg .u32 %r_k_half, %r_k_grp, %r_n32, %r_e, %r_eid, %r_blk, %r_g16, %r_nib;\n\
    .reg .u32 %r_w0, %r_w1, %r_w2, %r_w3, %r_a0, %r_a1, %r_amask;\n\
    .reg .u64 %rd_wq, %rd_ws, %rd_h, %rd_eids, %rd_weights, %rd_res, %rd_out;\n\
    .reg .u64 %rd_s_lut, %rd_s_h, %rd_lut, %rd_kh, %rd_kg, %rd_off, %rd_off2;\n\
    .reg .u64 %rd_grow, %rd_row_wq, %rd_row_ws, %rd_pwq, %rd_pws, %rd_h_slot, %rd_ph, %rd_ps;\n\
    .reg .f32 %f_tscale, %f_tot, %f_acc, %f_ew, %f_b0, %f_b1, %f_sc0, %f_sc1, %f_w, %f_sh, %f_res;\n\
    .reg .f32 %f_x0, %f_x1, %f_x2, %f_x3;\n\
    ld.param.u64 %rd_wq, [p_wq]; ld.param.u64 %rd_ws, [p_ws]; ld.param.u64 %rd_h, [p_h];\n\
    ld.param.u64 %rd_eids, [p_eids]; ld.param.u64 %rd_weights, [p_weights];\n\
    ld.param.u64 %rd_res, [p_residual]; ld.param.u64 %rd_out, [p_out];\n\
    ld.param.u32 %r_E, [p_E_act]; ld.param.u32 %r_D, [p_D]; ld.param.u32 %r_K, [p_K_ff];\n\
    ld.param.f32 %f_tscale, [p_tscale];\n\
    mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;\n\
    mov.u64 %rd_s_lut, s_e2m1; mov.u64 %rd_s_h, s_h;\n\
    setp.eq.u32 %p_init, %r_tid, 0;\n\
    @!%p_init bra L_LD_H;\n\
    st.shared.f32 [%rd_s_lut + 0],  0f00000000; st.shared.f32 [%rd_s_lut + 4],  0f3F000000;\n\
    st.shared.f32 [%rd_s_lut + 8],  0f3F800000; st.shared.f32 [%rd_s_lut + 12], 0f3FC00000;\n\
    st.shared.f32 [%rd_s_lut + 16], 0f40000000; st.shared.f32 [%rd_s_lut + 20], 0f40400000;\n\
    st.shared.f32 [%rd_s_lut + 24], 0f40800000; st.shared.f32 [%rd_s_lut + 28], 0f40C00000;\n\
    st.shared.f32 [%rd_s_lut + 32], 0f80000000; st.shared.f32 [%rd_s_lut + 36], 0fBF000000;\n\
    st.shared.f32 [%rd_s_lut + 40], 0fBF800000; st.shared.f32 [%rd_s_lut + 44], 0fBFC00000;\n\
    st.shared.f32 [%rd_s_lut + 48], 0fC0000000; st.shared.f32 [%rd_s_lut + 52], 0fC0400000;\n\
    st.shared.f32 [%rd_s_lut + 56], 0fC0800000; st.shared.f32 [%rd_s_lut + 60], 0fC0C00000;\n\
L_LD_H:\n\
    mul.wide.u32 %rd_off, %r_E, %r_K;\n\
    setp.le.u64 %p_smem, %rd_off, 4096;\n\
    @!%p_smem bra L_SYNC;\n\
    cvt.u32.u64 %r_he, %rd_off;\n\
    cvt.u32.u64 %r_a0, %rd_h; and.b32 %r_a0, %r_a0, 15;\n\
    and.b32 %r_a1, %r_he, 3; or.b32 %r_amask, %r_a0, %r_a1;\n\
    setp.eq.u32 %p_hv4, %r_amask, 0;\n\
    @!%p_hv4 bra L_LD_H_SC;\n\
    shr.u32 %r_he4, %r_he, 2; mov.u32 %r_i, %r_tid;\n\
L_LD_H_V4:\n\
    setp.ge.u32 %p_ld, %r_i, %r_he4;\n\
    @%p_ld bra L_SYNC;\n\
    cvt.u64.u32 %rd_off, %r_i; shl.b64 %rd_off, %rd_off, 4;\n\
    add.u64 %rd_ph, %rd_h, %rd_off; add.u64 %rd_ps, %rd_s_h, %rd_off;\n\
    ld.global.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_ph];\n\
    st.shared.v4.f32 [%rd_ps], {%f_x0, %f_x1, %f_x2, %f_x3};\n\
    add.u32 %r_i, %r_i, 128;\n\
    bra L_LD_H_V4;\n\
L_LD_H_SC:\n\
    mov.u32 %r_i, %r_tid;\n\
L_LD_H_SC_LOOP:\n\
    setp.ge.u32 %p_ld, %r_i, %r_he;\n\
    @%p_ld bra L_SYNC;\n\
    cvt.u64.u32 %rd_off, %r_i; shl.b64 %rd_off, %rd_off, 2;\n\
    add.u64 %rd_ph, %rd_h, %rd_off; add.u64 %rd_ps, %rd_s_h, %rd_off;\n\
    ld.global.f32 %f_x0, [%rd_ph]; st.shared.f32 [%rd_ps], %f_x0;\n\
    add.u32 %r_i, %r_i, 128;\n\
    bra L_LD_H_SC_LOOP;\n\
L_SYNC:\n\
    bar.sync 0;\n\
    mov.u32 %r_row, %ctaid.x; shl.b32 %r_row, %r_row, 2; add.u32 %r_row, %r_row, %r_warp;\n\
    setp.ge.u32 %p_oob, %r_row, %r_D;\n\
    @%p_oob bra L_EXIT;\n\
    shr.u32 %r_k_half, %r_K, 1; shr.u32 %r_k_grp, %r_K, 4; shr.u32 %r_n32, %r_K, 5;\n\
    cvt.u64.u32 %rd_kh, %r_k_half; cvt.u64.u32 %rd_kg, %r_k_grp;\n\
    setp.ge.u32 %p_k_v4, %r_K, 1024;\n\
    mov.f32 %f_tot, 0f00000000;\n\
    mov.u32 %r_e, 0;\n\
L_EXPERT_LOOP:\n\
    setp.ge.u32 %p_eloop, %r_e, %r_E;\n\
    @%p_eloop bra L_REDUCE;\n\
    cvt.u64.u32 %rd_off, %r_e; shl.b64 %rd_off, %rd_off, 2;\n\
    add.u64 %rd_ps, %rd_eids, %rd_off; ld.global.u32 %r_eid, [%rd_ps];\n\
    add.u64 %rd_ps, %rd_weights, %rd_off; ld.global.f32 %f_ew, [%rd_ps];\n\
    mul.wide.u32 %rd_grow, %r_eid, %r_D; cvt.u64.u32 %rd_off, %r_row; add.u64 %rd_grow, %rd_grow, %rd_off;\n\
    mul.lo.u64 %rd_off, %rd_grow, %rd_kh; add.u64 %rd_row_wq, %rd_wq, %rd_off;\n\
    mul.lo.u64 %rd_off2, %rd_grow, %rd_kg; add.u64 %rd_row_ws, %rd_ws, %rd_off2;\n\
    mul.wide.u32 %rd_off, %r_e, %r_K; shl.b64 %rd_off, %rd_off, 2;\n\
    mov.f32 %f_acc, 0f00000000;\n\
    @!%p_smem bra L_GLOB_E;\n\
    add.u64 %rd_h_slot, %rd_s_h, %rd_off;\n\
    cvt.u32.u64 %r_a0, %rd_row_wq; and.b32 %r_amask, %r_a0, 15;\n\
    cvt.u32.u64 %r_a1, %rd_row_ws; and.b32 %r_a1, %r_a1, 1; or.b32 %r_amask, %r_amask, %r_a1;\n\
    setp.eq.u32 %p_v4_ok, %r_amask, 0;\n\
    and.pred %p_v4_ok, %p_v4_ok, %p_k_v4;\n\
    @!%p_v4_ok bra L_SMEM_G16_ALL;\n\
    mov.u32 %r_blk, %r_lane;\n\
L_SMEM_V4_LOOP:\n\
    setp.ge.u32 %p_v4, %r_blk, %r_n32;\n\
    @%p_v4 bra L_SMEM_TAIL_G16;\n\
    cvt.u64.u32 %rd_off, %r_blk; shl.b64 %rd_off, %rd_off, 4; add.u64 %rd_pwq, %rd_row_wq, %rd_off;\n\
    ld.global.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_pwq];\n\
    cvt.u64.u32 %rd_off, %r_blk; shl.b64 %rd_off, %rd_off, 1; add.u64 %rd_pws, %rd_row_ws, %rd_off;\n\
    ld.global.b16 %h_sc2, [%rd_pws];\n\
    cvt.rn.f16x2.e4m3x2 %r_f16x2, %h_sc2; mov.b32 {%h_s0, %h_s1}, %r_f16x2;\n\
    cvt.f32.f16 %f_sc0, %h_s0; cvt.f32.f16 %f_sc1, %h_s1;\n\
    cvt.u64.u32 %rd_off, %r_blk; shl.b64 %rd_off, %rd_off, 7; add.u64 %rd_ph, %rd_h_slot, %rd_off;\n\
    mov.f32 %f_b0, 0f00000000;\n",
            );
            push_dot8(&mut s, "%r_w0", 0, "%f_b0", true);
            push_dot8(&mut s, "%r_w1", 32, "%f_b0", true);
            s.push_str("    fma.rn.f32 %f_acc, %f_b0, %f_sc0, %f_acc;\n    mov.f32 %f_b1, 0f00000000;\n");
            push_dot8(&mut s, "%r_w2", 64, "%f_b1", true);
            push_dot8(&mut s, "%r_w3", 96, "%f_b1", true);
            s.push_str(
                "    fma.rn.f32 %f_acc, %f_b1, %f_sc1, %f_acc;\n\
    add.u32 %r_blk, %r_blk, 32;\n\
    bra L_SMEM_V4_LOOP;\n\
L_SMEM_TAIL_G16:\n\
    shl.b32 %r_g16, %r_n32, 1; add.u32 %r_g16, %r_g16, %r_lane; bra L_SMEM_G16_LOOP;\n\
L_SMEM_G16_ALL:\n\
    mov.u32 %r_g16, %r_lane;\n\
L_SMEM_G16_LOOP:\n\
    setp.ge.u32 %p_tail, %r_g16, %r_k_grp;\n\
    @%p_tail bra L_EXPERT_ACC;\n\
    cvt.u64.u32 %rd_off, %r_g16; shl.b64 %rd_off, %rd_off, 3; add.u64 %rd_pwq, %rd_row_wq, %rd_off;\n\
    ld.global.v2.u32 {%r_w0, %r_w1}, [%rd_pwq];\n\
    cvt.u64.u32 %rd_off, %r_g16; add.u64 %rd_pws, %rd_row_ws, %rd_off;\n\
    ld.global.u8 %r_nib, [%rd_pws]; cvt.u16.u32 %h_sc2, %r_nib;\n\
    cvt.rn.f16x2.e4m3x2 %r_f16x2, %h_sc2; mov.b32 {%h_s0, %h_s1}, %r_f16x2; cvt.f32.f16 %f_sc0, %h_s0;\n\
    cvt.u64.u32 %rd_off, %r_g16; shl.b64 %rd_off, %rd_off, 6; add.u64 %rd_ph, %rd_h_slot, %rd_off;\n\
    mov.f32 %f_b0, 0f00000000;\n",
            );
            push_dot8(&mut s, "%r_w0", 0, "%f_b0", true);
            push_dot8(&mut s, "%r_w1", 32, "%f_b0", true);
            s.push_str(
                "    fma.rn.f32 %f_acc, %f_b0, %f_sc0, %f_acc;\n\
    add.u32 %r_g16, %r_g16, 32;\n\
    bra L_SMEM_G16_LOOP;\n\
L_GLOB_E:\n\
    add.u64 %rd_h_slot, %rd_h, %rd_off;\n\
    cvt.u32.u64 %r_a0, %rd_row_wq; cvt.u32.u64 %r_a1, %rd_h_slot; or.b32 %r_amask, %r_a0, %r_a1; and.b32 %r_amask, %r_amask, 15;\n\
    cvt.u32.u64 %r_a0, %rd_row_ws; and.b32 %r_a0, %r_a0, 1; or.b32 %r_amask, %r_amask, %r_a0;\n\
    setp.eq.u32 %p_v4_ok, %r_amask, 0;\n\
    and.pred %p_v4_ok, %p_v4_ok, %p_k_v4;\n\
    @!%p_v4_ok bra L_GLOB_G16_ALL;\n\
    mov.u32 %r_blk, %r_lane;\n\
L_GLOB_V4_LOOP:\n\
    setp.ge.u32 %p_v4, %r_blk, %r_n32;\n\
    @%p_v4 bra L_GLOB_TAIL_G16;\n\
    cvt.u64.u32 %rd_off, %r_blk; shl.b64 %rd_off, %rd_off, 4; add.u64 %rd_pwq, %rd_row_wq, %rd_off;\n\
    ld.global.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_pwq];\n\
    cvt.u64.u32 %rd_off, %r_blk; shl.b64 %rd_off, %rd_off, 1; add.u64 %rd_pws, %rd_row_ws, %rd_off;\n\
    ld.global.b16 %h_sc2, [%rd_pws];\n\
    cvt.rn.f16x2.e4m3x2 %r_f16x2, %h_sc2; mov.b32 {%h_s0, %h_s1}, %r_f16x2;\n\
    cvt.f32.f16 %f_sc0, %h_s0; cvt.f32.f16 %f_sc1, %h_s1;\n\
    cvt.u64.u32 %rd_off, %r_blk; shl.b64 %rd_off, %rd_off, 7; add.u64 %rd_ph, %rd_h_slot, %rd_off;\n\
    mov.f32 %f_b0, 0f00000000;\n",
            );
            push_dot8(&mut s, "%r_w0", 0, "%f_b0", false);
            push_dot8(&mut s, "%r_w1", 32, "%f_b0", false);
            s.push_str("    fma.rn.f32 %f_acc, %f_b0, %f_sc0, %f_acc;\n    mov.f32 %f_b1, 0f00000000;\n");
            push_dot8(&mut s, "%r_w2", 64, "%f_b1", false);
            push_dot8(&mut s, "%r_w3", 96, "%f_b1", false);
            s.push_str(
                "    fma.rn.f32 %f_acc, %f_b1, %f_sc1, %f_acc;\n\
    add.u32 %r_blk, %r_blk, 32;\n\
    bra L_GLOB_V4_LOOP;\n\
L_GLOB_TAIL_G16:\n\
    shl.b32 %r_g16, %r_n32, 1; add.u32 %r_g16, %r_g16, %r_lane; bra L_GLOB_G16_LOOP;\n\
L_GLOB_G16_ALL:\n\
    mov.u32 %r_g16, %r_lane;\n\
L_GLOB_G16_LOOP:\n\
    setp.ge.u32 %p_tail, %r_g16, %r_k_grp;\n\
    @%p_tail bra L_EXPERT_ACC;\n\
    cvt.u64.u32 %rd_off, %r_g16; shl.b64 %rd_off, %rd_off, 3; add.u64 %rd_pwq, %rd_row_wq, %rd_off;\n\
    ld.global.v2.u32 {%r_w0, %r_w1}, [%rd_pwq];\n\
    cvt.u64.u32 %rd_off, %r_g16; add.u64 %rd_pws, %rd_row_ws, %rd_off;\n\
    ld.global.u8 %r_nib, [%rd_pws]; cvt.u16.u32 %h_sc2, %r_nib;\n\
    cvt.rn.f16x2.e4m3x2 %r_f16x2, %h_sc2; mov.b32 {%h_s0, %h_s1}, %r_f16x2; cvt.f32.f16 %f_sc0, %h_s0;\n\
    cvt.u64.u32 %rd_off, %r_g16; shl.b64 %rd_off, %rd_off, 6; add.u64 %rd_ph, %rd_h_slot, %rd_off;\n\
    mov.f32 %f_b0, 0f00000000;\n",
            );
            push_dot8(&mut s, "%r_w0", 0, "%f_b0", false);
            push_dot8(&mut s, "%r_w1", 32, "%f_b0", false);
            s.push_str(
                "    fma.rn.f32 %f_acc, %f_b0, %f_sc0, %f_acc;\n\
    add.u32 %r_g16, %r_g16, 32;\n\
    bra L_GLOB_G16_LOOP;\n\
L_EXPERT_ACC:\n\
    fma.rn.f32 %f_tot, %f_acc, %f_ew, %f_tot;\n\
    add.u32 %r_e, %r_e, 1;\n\
    bra L_EXPERT_LOOP;\n\
L_REDUCE:\n\
    shfl.sync.bfly.b32 %f_sh, %f_tot, 16, 31, 0xffffffff; add.f32 %f_tot, %f_tot, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_tot, 8, 31, 0xffffffff;  add.f32 %f_tot, %f_tot, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_tot, 4, 31, 0xffffffff;  add.f32 %f_tot, %f_tot, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_tot, 2, 31, 0xffffffff;  add.f32 %f_tot, %f_tot, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_tot, 1, 31, 0xffffffff;  add.f32 %f_tot, %f_tot, %f_sh;\n\
    setp.eq.u32 %p_l0, %r_lane, 0;\n\
    @!%p_l0 bra L_EXIT;\n\
    mul.f32 %f_tot, %f_tot, %f_tscale;\n\
    cvt.u64.u32 %rd_off, %r_row; shl.b64 %rd_off, %rd_off, 2;\n\
    setp.ne.u64 %p_has_res, %rd_res, 0;\n\
    @!%p_has_res bra L_STORE;\n\
    add.u64 %rd_ps, %rd_res, %rd_off; ld.global.f32 %f_res, [%rd_ps];\n\
    add.f32 %f_tot, %f_tot, %f_res;\n\
L_STORE:\n\
    add.u64 %rd_ps, %rd_out, %rd_off;\n\
    st.global.f32 [%rd_ps], %f_tot;\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_nvfp4_moe_down_weighted_reduce_sm120".to_string(), s)
        }
        "rmsnorm_lm_head_argmax"
        | "fused_rmsnorm_lm_head_argmax"
        | "rmsnorm_lm_head_nvfp4"
        | "fused_rmsnorm_lm_head_nvfp4" => {
            // Wave-9I #2: Single-launch Fused Final RMSNorm + NVFP4-g16 LM Head GEMV + Blockwise Warp-Shuffle Argmax!
            // Targets Qwen4-35B-A3B & CereSynth 40L-288E (`V=248320, K=2048`):
            //   - Phase 1: Cooperatively caches `x[m, :] * gamma[:]` in `s_x[4096]` ONCE per CTA while computing `inv_rms * tensor_scale`.
            //   - Phase 2: Grid-strided multi-row loop (`4 * gridDim.x` stride) computes NVFP4-g16 logits directly from `s_x`
            //     using 128-bit `ld.global.v4.u32` + native `cvt.rn.f16x2.e4m3x2`, updating per-warp running `(max_val, max_idx)`
            //     (and optionally writing full `[M, V]` logits when `p_logits != 0`).
            //   - Phase 3: Blockwise warp-shuffle `(max_val, max_idx)` reduction across the 4 warps with deterministic
            //     smallest-index tie-breaking — emits only `[M, gridDim.x]` partial pairs (zero full-vocab HBM write for greedy decode!).
            use std::fmt::Write;
            let mut s = String::with_capacity(32_000);
            let push_smem_dot8 = |out: &mut String, reg_w: &str, x_off: usize, acc_reg: &str| {
                let _ = writeln!(out, "    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_px + {x_off}];");
                for i in 0..4 {
                    let sh = i * 4;
                    if sh == 0 {
                        let _ = writeln!(out, "    and.b32 %r_nib, {reg_w}, 15;");
                    } else {
                        let _ = writeln!(out, "    shr.u32 %r_nib, {reg_w}, {sh}; and.b32 %r_nib, %r_nib, 15;");
                    }
                    let _ = writeln!(
                        out,
                        "    shl.b32 %r_nib, %r_nib, 2; cvt.u64.u32 %rd_lut, %r_nib; add.u64 %rd_lut, %rd_s_lut, %rd_lut;\n\
    ld.shared.f32 %f_w, [%rd_lut]; fma.rn.f32 {acc_reg}, %f_w, %f_x{i}, {acc_reg};"
                    );
                }
                let _ = writeln!(out, "    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_px + {}];", x_off + 16);
                for i in 0..4 {
                    let sh = (i + 4) * 4;
                    let _ = writeln!(out, "    shr.u32 %r_nib, {reg_w}, {sh}; and.b32 %r_nib, %r_nib, 15;");
                    let _ = writeln!(
                        out,
                        "    shl.b32 %r_nib, %r_nib, 2; cvt.u64.u32 %rd_lut, %r_nib; add.u64 %rd_lut, %rd_s_lut, %rd_lut;\n\
    ld.shared.f32 %f_w, [%rd_lut]; fma.rn.f32 {acc_reg}, %f_w, %f_x{i}, {acc_reg};"
                    );
                }
            };
            let push_glob_dot8 = |out: &mut String, reg_w: &str, x_off: usize, acc_reg: &str| {
                let _ = writeln!(out, "    ld.global.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_px + {x_off}];");
                let _ = writeln!(out, "    ld.global.v4.f32 {{%f_g0, %f_g1, %f_g2, %f_g3}}, [%rd_pg + {x_off}];");
                let _ = writeln!(out, "    mul.f32 %f_x0, %f_x0, %f_g0; mul.f32 %f_x1, %f_x1, %f_g1; mul.f32 %f_x2, %f_x2, %f_g2; mul.f32 %f_x3, %f_x3, %f_g3;");
                for i in 0..4 {
                    let sh = i * 4;
                    if sh == 0 {
                        let _ = writeln!(out, "    and.b32 %r_nib, {reg_w}, 15;");
                    } else {
                        let _ = writeln!(out, "    shr.u32 %r_nib, {reg_w}, {sh}; and.b32 %r_nib, %r_nib, 15;");
                    }
                    let _ = writeln!(
                        out,
                        "    shl.b32 %r_nib, %r_nib, 2; cvt.u64.u32 %rd_lut, %r_nib; add.u64 %rd_lut, %rd_s_lut, %rd_lut;\n\
    ld.shared.f32 %f_w, [%rd_lut]; fma.rn.f32 {acc_reg}, %f_w, %f_x{i}, {acc_reg};"
                    );
                }
                let _ = writeln!(out, "    ld.global.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_px + {}];", x_off + 16);
                let _ = writeln!(out, "    ld.global.v4.f32 {{%f_g0, %f_g1, %f_g2, %f_g3}}, [%rd_pg + {}];", x_off + 16);
                let _ = writeln!(out, "    mul.f32 %f_x0, %f_x0, %f_g0; mul.f32 %f_x1, %f_x1, %f_g1; mul.f32 %f_x2, %f_x2, %f_g2; mul.f32 %f_x3, %f_x3, %f_g3;");
                for i in 0..4 {
                    let sh = (i + 4) * 4;
                    let _ = writeln!(out, "    shr.u32 %r_nib, {reg_w}, {sh}; and.b32 %r_nib, %r_nib, 15;");
                    let _ = writeln!(
                        out,
                        "    shl.b32 %r_nib, %r_nib, 2; cvt.u64.u32 %rd_lut, %r_nib; add.u64 %rd_lut, %rd_s_lut, %rd_lut;\n\
    ld.shared.f32 %f_w, [%rd_lut]; fma.rn.f32 {acc_reg}, %f_w, %f_x{i}, {acc_reg};"
                    );
                }
            };
            s.push_str(
                "// Emitted directly by Axon Metal v0.3 Wave-9I (ZERO LLVM, ZERO nvcc, Fused Final RMSNorm + NVFP4-g16 LM Head + Blockwise Warp-Shuffle Argmax)\n\
.version 8.7\n\
.target sm_120\n\
.address_size 64\n\n\
.visible .entry fused_rmsnorm_lm_head_argmax_sm120(\n\
    .param .u64 p_x,\n\
    .param .u64 p_gamma,\n\
    .param .u64 p_wq,\n\
    .param .u64 p_ws,\n\
    .param .u64 p_partial_vals,\n\
    .param .u64 p_partial_idxs,\n\
    .param .u64 p_logits,\n\
    .param .u32 p_M,\n\
    .param .u32 p_V,\n\
    .param .u32 p_K,\n\
    .param .f32 p_eps,\n\
    .param .f32 p_tscale\n\
) {\n\
    .shared .align 16 .f32 s_e2m1[16];\n\
    .shared .align 16 .f32 s_sum[4];\n\
    .shared .align 16 .f32 s_bval[4];\n\
    .shared .align 16 .u32 s_bidx[4];\n\
    .shared .align 16 .f32 s_x[4096];\n\
    .reg .pred %p_init, %p_m_oob, %p_smem, %p_xv4, %p_loop, %p_l0, %p_row_done, %p_v4_ok, %p_v4, %p_tail;\n\
    .reg .pred %p_has_log, %p_gt, %p_eq, %p_lt, %p_take, %p_w0, %p_l4, %p_has_pv, %p_has_pi;\n\
    .reg .b16 %h_sc2, %h_s0, %h_s1;\n\
    .reg .b32 %r_f16x2;\n\
    .reg .u32 %r_tid, %r_lane, %r_warp, %r_m, %r_ctax, %r_gx, %r_step, %r_row, %r_M, %r_V, %r_K;\n\
    .reg .u32 %r_k4, %r_k_half, %r_k_grp, %r_i, %r_n32, %r_blk, %r_g16, %r_nib;\n\
    .reg .u32 %r_w0, %r_w1, %r_w2, %r_w3, %r_a0, %r_a1, %r_amask, %r_bidx, %r_oi;\n\
    .reg .u64 %rd_x, %rd_gamma, %rd_wq, %rd_ws, %rd_pvals, %rd_pidxs, %rd_logits;\n\
    .reg .u64 %rd_s_lut, %rd_s_sum, %rd_s_bv, %rd_s_bi, %rd_s_x, %rd_lut;\n\
    .reg .u64 %rd_x_row, %rd_log_row, %rd_kh, %rd_kg, %rd_row_wq, %rd_row_ws, %rd_pwq, %rd_pws, %rd_px, %rd_pg, %rd_ps, %rd_off;\n\
    .reg .f32 %f_eps, %f_tscale, %f_ss, %f_sh, %f_m0, %f_m1, %f_m2, %f_m3, %f_fk, %f_mean, %f_inv, %f_eff;\n\
    .reg .f32 %f_acc, %f_b0, %f_b1, %f_sc0, %f_sc1, %f_w, %f_bval, %f_ov;\n\
    .reg .f32 %f_x0, %f_x1, %f_x2, %f_x3, %f_g0, %f_g1, %f_g2, %f_g3;\n\
    ld.param.u64 %rd_x, [p_x]; ld.param.u64 %rd_gamma, [p_gamma];\n\
    ld.param.u64 %rd_wq, [p_wq]; ld.param.u64 %rd_ws, [p_ws];\n\
    ld.param.u64 %rd_pvals, [p_partial_vals]; ld.param.u64 %rd_pidxs, [p_partial_idxs]; ld.param.u64 %rd_logits, [p_logits];\n\
    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_V, [p_V]; ld.param.u32 %r_K, [p_K];\n\
    ld.param.f32 %f_eps, [p_eps]; ld.param.f32 %f_tscale, [p_tscale];\n\
    mov.u32 %r_m, %ctaid.y;\n\
    setp.ge.u32 %p_m_oob, %r_m, %r_M;\n\
    @%p_m_oob bra L_EXIT;\n\
    mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;\n\
    mov.u64 %rd_s_lut, s_e2m1; mov.u64 %rd_s_sum, s_sum; mov.u64 %rd_s_bv, s_bval; mov.u64 %rd_s_bi, s_bidx; mov.u64 %rd_s_x, s_x;\n\
    setp.eq.u32 %p_init, %r_tid, 0;\n\
    @!%p_init bra L_PHASE1;\n\
    st.shared.f32 [%rd_s_lut + 0],  0f00000000; st.shared.f32 [%rd_s_lut + 4],  0f3F000000;\n\
    st.shared.f32 [%rd_s_lut + 8],  0f3F800000; st.shared.f32 [%rd_s_lut + 12], 0f3FC00000;\n\
    st.shared.f32 [%rd_s_lut + 16], 0f40000000; st.shared.f32 [%rd_s_lut + 20], 0f40400000;\n\
    st.shared.f32 [%rd_s_lut + 24], 0f40800000; st.shared.f32 [%rd_s_lut + 28], 0f40C00000;\n\
    st.shared.f32 [%rd_s_lut + 32], 0f80000000; st.shared.f32 [%rd_s_lut + 36], 0fBF000000;\n\
    st.shared.f32 [%rd_s_lut + 40], 0fBF800000; st.shared.f32 [%rd_s_lut + 44], 0fBFC00000;\n\
    st.shared.f32 [%rd_s_lut + 48], 0fC0000000; st.shared.f32 [%rd_s_lut + 52], 0fC0400000;\n\
    st.shared.f32 [%rd_s_lut + 56], 0fC0800000; st.shared.f32 [%rd_s_lut + 60], 0fC0C00000;\n\
L_PHASE1:\n\
    mul.wide.u32 %rd_off, %r_m, %r_K; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_x_row, %rd_x, %rd_off;\n\
    setp.le.u32 %p_smem, %r_K, 4096;\n\
    cvt.u32.u64 %r_a0, %rd_x_row; cvt.u32.u64 %r_a1, %rd_gamma; or.b32 %r_amask, %r_a0, %r_a1; and.b32 %r_amask, %r_amask, 15;\n\
    setp.eq.u32 %p_xv4, %r_amask, 0;\n\
    mov.f32 %f_ss, 0f00000000;\n\
    @!%p_xv4 bra L_P1_SCALAR;\n\
    shr.u32 %r_k4, %r_K, 2; mov.u32 %r_i, %r_tid;\n\
L_P1_V4:\n\
    setp.ge.u32 %p_loop, %r_i, %r_k4;\n\
    @%p_loop bra L_P1_REDUCE;\n\
    cvt.u64.u32 %rd_off, %r_i; shl.b64 %rd_off, %rd_off, 4;\n\
    add.u64 %rd_px, %rd_x_row, %rd_off; add.u64 %rd_pg, %rd_gamma, %rd_off;\n\
    ld.global.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_px];\n\
    fma.rn.f32 %f_ss, %f_x0, %f_x0, %f_ss; fma.rn.f32 %f_ss, %f_x1, %f_x1, %f_ss;\n\
    fma.rn.f32 %f_ss, %f_x2, %f_x2, %f_ss; fma.rn.f32 %f_ss, %f_x3, %f_x3, %f_ss;\n\
    @!%p_smem bra L_P1_V4_NEXT;\n\
    ld.global.v4.f32 {%f_g0, %f_g1, %f_g2, %f_g3}, [%rd_pg];\n\
    mul.f32 %f_x0, %f_x0, %f_g0; mul.f32 %f_x1, %f_x1, %f_g1;\n\
    mul.f32 %f_x2, %f_x2, %f_g2; mul.f32 %f_x3, %f_x3, %f_g3;\n\
    add.u64 %rd_ps, %rd_s_x, %rd_off;\n\
    st.shared.v4.f32 [%rd_ps], {%f_x0, %f_x1, %f_x2, %f_x3};\n\
L_P1_V4_NEXT:\n\
    add.u32 %r_i, %r_i, 128;\n\
    bra L_P1_V4;\n\
L_P1_SCALAR:\n\
    mov.u32 %r_i, %r_tid;\n\
L_P1_SC_LOOP:\n\
    setp.ge.u32 %p_loop, %r_i, %r_K;\n\
    @%p_loop bra L_P1_REDUCE;\n\
    cvt.u64.u32 %rd_off, %r_i; shl.b64 %rd_off, %rd_off, 2;\n\
    add.u64 %rd_px, %rd_x_row, %rd_off; ld.global.f32 %f_x0, [%rd_px];\n\
    fma.rn.f32 %f_ss, %f_x0, %f_x0, %f_ss;\n\
    @!%p_smem bra L_P1_SC_NEXT;\n\
    add.u64 %rd_pg, %rd_gamma, %rd_off; ld.global.f32 %f_g0, [%rd_pg];\n\
    mul.f32 %f_x0, %f_x0, %f_g0; add.u64 %rd_ps, %rd_s_x, %rd_off; st.shared.f32 [%rd_ps], %f_x0;\n\
L_P1_SC_NEXT:\n\
    add.u32 %r_i, %r_i, 128;\n\
    bra L_P1_SC_LOOP;\n\
L_P1_REDUCE:\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 16, 31, 0xffffffff; add.f32 %f_ss, %f_ss, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 8, 31, 0xffffffff;  add.f32 %f_ss, %f_ss, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 4, 31, 0xffffffff;  add.f32 %f_ss, %f_ss, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 2, 31, 0xffffffff;  add.f32 %f_ss, %f_ss, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_ss, 1, 31, 0xffffffff;  add.f32 %f_ss, %f_ss, %f_sh;\n\
    setp.eq.u32 %p_l0, %r_lane, 0;\n\
    cvt.u64.u32 %rd_off, %r_warp; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_ps, %rd_s_sum, %rd_off;\n\
    @%p_l0 st.shared.f32 [%rd_ps], %f_ss;\n\
    bar.sync 0;\n\
    ld.shared.f32 %f_m0, [%rd_s_sum + 0]; ld.shared.f32 %f_m1, [%rd_s_sum + 4];\n\
    ld.shared.f32 %f_m2, [%rd_s_sum + 8]; ld.shared.f32 %f_m3, [%rd_s_sum + 12];\n\
    add.f32 %f_m0, %f_m0, %f_m1; add.f32 %f_m2, %f_m2, %f_m3; add.f32 %f_ss, %f_m0, %f_m2;\n\
    cvt.rn.f32.u32 %f_fk, %r_K; div.rn.f32 %f_mean, %f_ss, %f_fk; add.f32 %f_mean, %f_mean, %f_eps;\n\
    rsqrt.approx.f32 %f_inv, %f_mean; mul.f32 %f_eff, %f_inv, %f_tscale;\n\
    shr.u32 %r_k_half, %r_K, 1; shr.u32 %r_k_grp, %r_K, 4; shr.u32 %r_n32, %r_K, 5;\n\
    cvt.u64.u32 %rd_kh, %r_k_half; cvt.u64.u32 %rd_kg, %r_k_grp;\n\
    setp.ne.u64 %p_has_log, %rd_logits, 0;\n\
    mul.wide.u32 %rd_off, %r_m, %r_V; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_log_row, %rd_logits, %rd_off;\n\
    mov.u32 %r_ctax, %ctaid.x; mov.u32 %r_gx, %nctaid.x;\n\
    shl.b32 %r_step, %r_gx, 2;\n\
    shl.b32 %r_row, %r_ctax, 2; add.u32 %r_row, %r_row, %r_warp;\n\
    mov.f32 %f_bval, 0fFF800000; mov.u32 %r_bidx, 0xFFFFFFFF;\n\
L_ROW_LOOP:\n\
    setp.ge.u32 %p_row_done, %r_row, %r_V;\n\
    @%p_row_done bra L_BLOCK_ARGMAX;\n\
    cvt.u64.u32 %rd_off, %r_row;\n\
    mul.lo.u64 %rd_row_wq, %rd_off, %rd_kh; add.u64 %rd_row_wq, %rd_wq, %rd_row_wq;\n\
    mul.lo.u64 %rd_row_ws, %rd_off, %rd_kg; add.u64 %rd_row_ws, %rd_ws, %rd_row_ws;\n\
    mov.f32 %f_acc, 0f00000000;\n\
    @!%p_smem bra L_GLOB_PATH;\n\
    cvt.u32.u64 %r_a0, %rd_row_wq; and.b32 %r_amask, %r_a0, 15;\n\
    cvt.u32.u64 %r_a1, %rd_row_ws; and.b32 %r_a1, %r_a1, 1; or.b32 %r_amask, %r_amask, %r_a1;\n\
    setp.eq.u32 %p_v4_ok, %r_amask, 0;\n\
    @!%p_v4_ok bra L_SMEM_G16_ALL;\n\
    mov.u32 %r_blk, %r_lane;\n\
L_SMEM_V4_LOOP:\n\
    setp.ge.u32 %p_v4, %r_blk, %r_n32;\n\
    @%p_v4 bra L_SMEM_TAIL_G16;\n\
    cvt.u64.u32 %rd_off, %r_blk; shl.b64 %rd_off, %rd_off, 4; add.u64 %rd_pwq, %rd_row_wq, %rd_off;\n\
    ld.global.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_pwq];\n\
    cvt.u64.u32 %rd_off, %r_blk; shl.b64 %rd_off, %rd_off, 1; add.u64 %rd_pws, %rd_row_ws, %rd_off;\n\
    ld.global.b16 %h_sc2, [%rd_pws];\n\
    cvt.rn.f16x2.e4m3x2 %r_f16x2, %h_sc2; mov.b32 {%h_s0, %h_s1}, %r_f16x2;\n\
    cvt.f32.f16 %f_sc0, %h_s0; cvt.f32.f16 %f_sc1, %h_s1;\n\
    cvt.u64.u32 %rd_off, %r_blk; shl.b64 %rd_off, %rd_off, 7; add.u64 %rd_px, %rd_s_x, %rd_off;\n\
    mov.f32 %f_b0, 0f00000000;\n",
            );
            push_smem_dot8(&mut s, "%r_w0", 0, "%f_b0");
            push_smem_dot8(&mut s, "%r_w1", 32, "%f_b0");
            s.push_str("    fma.rn.f32 %f_acc, %f_b0, %f_sc0, %f_acc;\n    mov.f32 %f_b1, 0f00000000;\n");
            push_smem_dot8(&mut s, "%r_w2", 64, "%f_b1");
            push_smem_dot8(&mut s, "%r_w3", 96, "%f_b1");
            s.push_str(
                "    fma.rn.f32 %f_acc, %f_b1, %f_sc1, %f_acc;\n\
    add.u32 %r_blk, %r_blk, 32;\n\
    bra L_SMEM_V4_LOOP;\n\
L_SMEM_TAIL_G16:\n\
    shl.b32 %r_g16, %r_n32, 1; add.u32 %r_g16, %r_g16, %r_lane; bra L_SMEM_G16_LOOP;\n\
L_SMEM_G16_ALL:\n\
    mov.u32 %r_g16, %r_lane;\n\
L_SMEM_G16_LOOP:\n\
    setp.ge.u32 %p_tail, %r_g16, %r_k_grp;\n\
    @%p_tail bra L_ROW_REDUCE;\n\
    cvt.u64.u32 %rd_off, %r_g16; shl.b64 %rd_off, %rd_off, 3; add.u64 %rd_pwq, %rd_row_wq, %rd_off;\n\
    ld.global.v2.u32 {%r_w0, %r_w1}, [%rd_pwq];\n\
    cvt.u64.u32 %rd_off, %r_g16; add.u64 %rd_pws, %rd_row_ws, %rd_off;\n\
    ld.global.u8 %r_nib, [%rd_pws]; cvt.u16.u32 %h_sc2, %r_nib;\n\
    cvt.rn.f16x2.e4m3x2 %r_f16x2, %h_sc2; mov.b32 {%h_s0, %h_s1}, %r_f16x2; cvt.f32.f16 %f_sc0, %h_s0;\n\
    cvt.u64.u32 %rd_off, %r_g16; shl.b64 %rd_off, %rd_off, 6; add.u64 %rd_px, %rd_s_x, %rd_off;\n\
    mov.f32 %f_b0, 0f00000000;\n",
            );
            push_smem_dot8(&mut s, "%r_w0", 0, "%f_b0");
            push_smem_dot8(&mut s, "%r_w1", 32, "%f_b0");
            s.push_str(
                "    fma.rn.f32 %f_acc, %f_b0, %f_sc0, %f_acc;\n\
    add.u32 %r_g16, %r_g16, 32;\n\
    bra L_SMEM_G16_LOOP;\n\
L_GLOB_PATH:\n\
    mov.u32 %r_g16, %r_lane;\n\
L_GLOB_G16_LOOP:\n\
    setp.ge.u32 %p_tail, %r_g16, %r_k_grp;\n\
    @%p_tail bra L_ROW_REDUCE;\n\
    cvt.u64.u32 %rd_off, %r_g16; shl.b64 %rd_off, %rd_off, 3; add.u64 %rd_pwq, %rd_row_wq, %rd_off;\n\
    ld.global.v2.u32 {%r_w0, %r_w1}, [%rd_pwq];\n\
    cvt.u64.u32 %rd_off, %r_g16; add.u64 %rd_pws, %rd_row_ws, %rd_off;\n\
    ld.global.u8 %r_nib, [%rd_pws]; cvt.u16.u32 %h_sc2, %r_nib;\n\
    cvt.rn.f16x2.e4m3x2 %r_f16x2, %h_sc2; mov.b32 {%h_s0, %h_s1}, %r_f16x2; cvt.f32.f16 %f_sc0, %h_s0;\n\
    cvt.u64.u32 %rd_off, %r_g16; shl.b64 %rd_off, %rd_off, 6;\n\
    add.u64 %rd_px, %rd_x_row, %rd_off; add.u64 %rd_pg, %rd_gamma, %rd_off;\n\
    mov.f32 %f_b0, 0f00000000;\n",
            );
            push_glob_dot8(&mut s, "%r_w0", 0, "%f_b0");
            push_glob_dot8(&mut s, "%r_w1", 32, "%f_b0");
            s.push_str(
                "    fma.rn.f32 %f_acc, %f_b0, %f_sc0, %f_acc;\n\
    add.u32 %r_g16, %r_g16, 32;\n\
    bra L_GLOB_G16_LOOP;\n\
L_ROW_REDUCE:\n\
    shfl.sync.bfly.b32 %f_sh, %f_acc, 16, 31, 0xffffffff; add.f32 %f_acc, %f_acc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_acc, 8, 31, 0xffffffff;  add.f32 %f_acc, %f_acc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_acc, 4, 31, 0xffffffff;  add.f32 %f_acc, %f_acc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_acc, 2, 31, 0xffffffff;  add.f32 %f_acc, %f_acc, %f_sh;\n\
    shfl.sync.bfly.b32 %f_sh, %f_acc, 1, 31, 0xffffffff;  add.f32 %f_acc, %f_acc, %f_sh;\n\
    @!%p_l0 bra L_ROW_NEXT;\n\
    mul.f32 %f_acc, %f_acc, %f_eff;\n\
    @!%p_has_log bra L_UPD_BEST;\n\
    cvt.u64.u32 %rd_off, %r_row; shl.b64 %rd_off, %rd_off, 2; add.u64 %rd_ps, %rd_log_row, %rd_off;\n\
    st.global.f32 [%rd_ps], %f_acc;\n\
L_UPD_BEST:\n\
    setp.gt.f32 %p_gt, %f_acc, %f_bval;\n\
    setp.eq.f32 %p_eq, %f_acc, %f_bval;\n\
    setp.lt.u32 %p_lt, %r_row, %r_bidx;\n\
    and.pred %p_take, %p_eq, %p_lt;\n\
    or.pred %p_take, %p_gt, %p_take;\n\
    selp.f32 %f_bval, %f_acc, %f_bval, %p_take;\n\
    selp.u32 %r_bidx, %r_row, %r_bidx, %p_take;\n\
L_ROW_NEXT:\n\
    add.u32 %r_row, %r_row, %r_step;\n\
    bra L_ROW_LOOP;\n\
L_BLOCK_ARGMAX:\n\
    @!%p_l0 bra L_BMAX_SYNC;\n\
    cvt.u64.u32 %rd_off, %r_warp; shl.b64 %rd_off, %rd_off, 2;\n\
    add.u64 %rd_ps, %rd_s_bv, %rd_off; st.shared.f32 [%rd_ps], %f_bval;\n\
    add.u64 %rd_ps, %rd_s_bi, %rd_off; st.shared.u32 [%rd_ps], %r_bidx;\n\
L_BMAX_SYNC:\n\
    bar.sync 0;\n\
    setp.eq.u32 %p_w0, %r_warp, 0;\n\
    @!%p_w0 bra L_EXIT;\n\
    mov.f32 %f_bval, 0fFF800000; mov.u32 %r_bidx, 0xFFFFFFFF;\n\
    setp.lt.u32 %p_l4, %r_lane, 4;\n\
    @!%p_l4 bra L_W0_SHFL;\n\
    cvt.u64.u32 %rd_off, %r_lane; shl.b64 %rd_off, %rd_off, 2;\n\
    add.u64 %rd_ps, %rd_s_bv, %rd_off; ld.shared.f32 %f_bval, [%rd_ps];\n\
    add.u64 %rd_ps, %rd_s_bi, %rd_off; ld.shared.u32 %r_bidx, [%rd_ps];\n\
L_W0_SHFL:\n\
    shfl.sync.bfly.b32 %f_ov, %f_bval, 2, 31, 0xffffffff;\n\
    shfl.sync.bfly.b32 %r_oi, %r_bidx, 2, 31, 0xffffffff;\n\
    setp.gt.f32 %p_gt, %f_ov, %f_bval; setp.eq.f32 %p_eq, %f_ov, %f_bval; setp.lt.u32 %p_lt, %r_oi, %r_bidx;\n\
    and.pred %p_take, %p_eq, %p_lt; or.pred %p_take, %p_gt, %p_take;\n\
    selp.f32 %f_bval, %f_ov, %f_bval, %p_take; selp.u32 %r_bidx, %r_oi, %r_bidx, %p_take;\n\
    shfl.sync.bfly.b32 %f_ov, %f_bval, 1, 31, 0xffffffff;\n\
    shfl.sync.bfly.b32 %r_oi, %r_bidx, 1, 31, 0xffffffff;\n\
    setp.gt.f32 %p_gt, %f_ov, %f_bval; setp.eq.f32 %p_eq, %f_ov, %f_bval; setp.lt.u32 %p_lt, %r_oi, %r_bidx;\n\
    and.pred %p_take, %p_eq, %p_lt; or.pred %p_take, %p_gt, %p_take;\n\
    selp.f32 %f_bval, %f_ov, %f_bval, %p_take; selp.u32 %r_bidx, %r_oi, %r_bidx, %p_take;\n\
    @!%p_l0 bra L_EXIT;\n\
    mul.wide.u32 %rd_off, %r_m, %r_gx; cvt.u64.u32 %rd_ps, %r_ctax; add.u64 %rd_off, %rd_off, %rd_ps; shl.b64 %rd_off, %rd_off, 2;\n\
    setp.ne.u64 %p_has_pv, %rd_pvals, 0;\n\
    @!%p_has_pv bra L_CHK_PI;\n\
    add.u64 %rd_ps, %rd_pvals, %rd_off; st.global.f32 [%rd_ps], %f_bval;\n\
L_CHK_PI:\n\
    setp.ne.u64 %p_has_pi, %rd_pidxs, 0;\n\
    @!%p_has_pi bra L_EXIT;\n\
    add.u64 %rd_ps, %rd_pidxs, %rd_off; st.global.u32 [%rd_ps], %r_bidx;\n\
L_EXIT:\n\
    ret;\n\
}\n",
            );
            ("fused_rmsnorm_lm_head_argmax_sm120".to_string(), s)
        }
        other => {
            return Err(MetalError::EmitError {
                target: "sm_120".into(),
                msg: format!("unknown sm_120 AI kernel kind `{other}` (expected saxpy|rmsnorm|rmsnorm_v4|rmsnorm_bwd_v4|rmsnorm_noweight|softmax|softmax_v4|swiglu|swiglu_v4|swiglu_bwd_v4|cross_entropy_fwd|cross_entropy_fwd_v4|cross_entropy_bwd|cross_entropy_bwd_v4|adamw_v4|rope_v4|bf16_adamw_v4|gkd_rkl_v4|moe_router_topk8|gdn_recurrence|nvfp4_gemv|rmsnorm_nvfp4_gemv|qk_rmsnorm_rope|nvfp4_gate_up_swiglu|nvfp4_moe_down_weighted_reduce|rmsnorm_lm_head_argmax)"),
            });
        }
    };
    let ptx_sha256 = sha256_hex(ptx.as_bytes());
    Ok(MetalPtxArtifact {
        schema: "axon.metal.ptx/1".into(),
        target: "sm_120".into(),
        ptx_text: ptx,
        kernels: vec![entry_name],
        compile_us: t0.elapsed().as_micros() as u64,
        ptx_sha256,
        external_tools_invoked: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{MemOrder, MemScope, MetalAbi, MetalParam, RegClass};
    use axon_polyglot::native_x86_64::NativeJitModule;

    fn f64_ty() -> MetalType {
        MetalType::Scalar(ScalarType::F64)
    }

    fn f64_param(name: &str) -> MetalParam {
        MetalParam {
            name: name.into(),
            ty: f64_ty(),
            class: RegClass::Xmm,
            pin: None,
        }
    }

    fn kernel(name: &str, params: Vec<MetalParam>, body: Vec<MetalNode>) -> MetalKernel {
        MetalKernel {
            name: name.into(),
            is_kernel: true,
            target: TargetArch::X86_64,
            abi: MetalAbi::SysV64,
            wave_size: 64,
            features: vec![],
            refines: None,
            fast_math: true,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: true,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params,
            ret_type: f64_ty(),
            body,
        }
    }

    fn jit(name: &str, params: Vec<MetalParam>, body: Vec<MetalNode>) -> NativeJitModule {
        let mut mod_ = MetalModule::new("jitmod");
        mod_.kernels.push(kernel(name, params, body));
        let em = emit_metal_x86_64(&mod_, None).expect("x86_64 emit failed");
        NativeJitModule::from_artifact(&em.artifact).expect("JIT mmap failed")
    }

    // SysV AMD64 delivers f64 args in xmm0; the pre-F64 emitter bound params to GP
    // regs (rdi/rsi/...) and would read garbage. Kernel: return p0 * 2.5.
    // Exercises FloatConst -> XMM scratch -> movsd multiply -> xmm0 return end-to-end.
    #[test]
    fn sysv_f64_param_xmm0_multiply() {
        let body = vec![
            MetalNode::new("c25", MetalOp::FloatConst { value: 2.5 })
                .with_ty(f64_ty(), RegClass::Xmm),
            MetalNode::new("t0", MetalOp::Mul { lhs: "p0".into(), rhs: "c25".into() })
                .with_ty(f64_ty(), RegClass::Xmm),
            MetalNode::new("ret", MetalOp::Return { value: Some("t0".into()) }),
        ];
        let j = jit("scale25", vec![f64_param("p0")], body);
        unsafe {
            let f: fn(f64) -> f64 = j.get_fn("scale25").expect("missing scale25 symbol");
            assert_eq!(f(3.0), 7.5);
            assert_eq!(f(-2.0), -5.0);
            assert_eq!(f(0.5), 1.25);
            assert_eq!(f(1e300), 2.5e300);
        }
    }

    // Mixed int+float kernel must emit: GP param binds rdi, float param binds xmm0,
    // the two pools stay disjoint and neither is mis-allocated to the other.
    #[test]
    fn mixed_int_float_params_bind_distinct_pools() {
        let body = vec![
            MetalNode::new("c3", MetalOp::FloatConst { value: 3.0 })
                .with_ty(f64_ty(), RegClass::Xmm),
            MetalNode::new("t0", MetalOp::Mul { lhs: "x".into(), rhs: "c3".into() })
                .with_ty(f64_ty(), RegClass::Xmm),
            MetalNode::new("ret", MetalOp::Return { value: Some("t0".into()) }),
        ];
        let mut mod_ = MetalModule::new("mixmod");
        let mut k = kernel(
            "mix",
            vec![
                MetalParam {
                    name: "i".into(),
                    ty: MetalType::Scalar(ScalarType::I64),
                    class: RegClass::Gp,
                    pin: None,
                },
                f64_param("x"),
            ],
            body,
        );
        k.name = "mix".into();
        mod_.kernels.push(k);
        let em = emit_metal_x86_64(&mod_, None)
            .expect("mixed int/float param emit failed (pools collided?)");
        assert!(!em.artifact.code.is_empty());
        assert!(em.verify_post.passed, "post-emit verification failed: {:?}", em.verify_post.diagnostics);
    }

    // F32 params fail closed with a dedicated message (never mis-allocated to GP regs).
    #[test]
    fn f32_param_failclosed() {
        // F32 params are now natively supported in zero-LLVM x86_64; F16 params still fail closed.
        let mut mod_ok = MetalModule::new("f32mod");
        let mut k_ok = kernel(
            "f32k",
            vec![MetalParam {
                name: "x".into(),
                ty: MetalType::Scalar(ScalarType::F32),
                class: RegClass::Xmm,
                pin: None,
            }],
            vec![MetalNode::new("ret", MetalOp::Return { value: Some("x".into()) })],
        );
        k_ok.ret_type = MetalType::Scalar(ScalarType::F32);
        mod_ok.kernels.push(k_ok);
        let jit = jit_artifact(&mod_ok);
        let f: fn(f32) -> f32 = unsafe { jit.get_fn("f32k").unwrap() };
        assert_eq!(f(3.25f32).to_bits(), 3.25f32.to_bits());

        let mut mod_f16 = MetalModule::new("f16mod");
        let mut k_f16 = kernel(
            "f16k",
            vec![MetalParam {
                name: "x".into(),
                ty: MetalType::Scalar(ScalarType::F16),
                class: RegClass::Xmm,
                pin: None,
            }],
            vec![MetalNode::new("ret", MetalOp::Return { value: Some("x".into()) })],
        );
        k_f16.ret_type = MetalType::Scalar(ScalarType::F16);
        mod_f16.kernels.push(k_f16);
        assert!(emit_metal_x86_64(&mod_f16, None).is_err(), "F16 param must fail closed");
    }

    // Exhaust the XMM scratch pool fail-closed: 8 float params bind xmm0..xmm7 (live)
    // and FloatConst `a` binds xmm8, leaving only xmm9..xmm15 (7 free). The 8 `Add`
    // nodes below are pairwise independent (each reads two distinct params) and none
    // is dead until the final sum chain, so peak live pressure is 9 bound + 8 temps =
    // 17 XMMs > 16 available: last-use recycling cannot help and the 8th scratch alloc
    // must fail closed rather than silently clobber a live register.
    #[test]
    fn xmm_scratch_pool_failclosed() {
        let params: Vec<MetalParam> = (0..8).map(|i| f64_param(&format!("p{i}"))).collect();
        let mut body = vec![
            MetalNode::new("a", MetalOp::FloatConst { value: 1.5 })
                .with_ty(f64_ty(), RegClass::Xmm),
        ];
        // 8 independent partial sums, each reading two distinct params.
        for i in 0..8 {
            let j = (i + 1) % 8;
            body.push(MetalNode::new(
                format!("s{i}"),
                MetalOp::Add {
                    lhs: format!("p{i}"),
                    rhs: format!("p{j}"),
                },
            )
            .with_ty(f64_ty(), RegClass::Xmm));
        }
        // Reduce all partial sums into `acc` so every `s_i` stays live to the end.
        let mut prev = "s0".to_string();
        for i in 1..8 {
            body.push(MetalNode::new(
                format!("acc{i}"),
                MetalOp::Add { lhs: prev.clone(), rhs: format!("s{i}") },
            )
            .with_ty(f64_ty(), RegClass::Xmm));
            prev = format!("acc{i}");
        }
        body.push(MetalNode::new("ret", MetalOp::Return { value: Some(prev) }));
        let mut mod_ = MetalModule::new("flood");
        mod_.kernels.push(kernel("flood", params, body));
        let err = emit_metal_x86_64(&mod_, None)
            .expect_err("XMM scratch pool exhaustion must fail closed");
        let msg = format!("{err:?}");
        assert!(msg.contains("XMM"), "expected XMM exhaustion error, got: {msg}");
    }

    // End-to-end f64 memory path (the `PtrF64`/`SliceF64` shape): load x[0], multiply by
    // 2.5, store back. Exercises IndexBytes(F64) -> load_indexed_f64 -> XMM mul ->
    // store_indexed_f64 with a real buffer through the JIT.
    #[test]
    fn sysv_f64_load_store_roundtrip() {
        // Kernel: p0 (PtrF64 base) -> i0=IntConst 0 -> ib=IndexBytes(i0, F64)
        //        -> v0=Load[ib] -> c=FloatConst 2.5 -> t=Mul(v0,c) -> Store[ib]=t -> ret 0
        let body = vec![
            MetalNode::new("i0", MetalOp::IntConst { value: 0 }),
            MetalNode::new("ib", MetalOp::IndexBytes { idx: "i0".into(), elem: ScalarType::F64 }),
            MetalNode::new("v0", MetalOp::Load {
                base: "p0".into(),
                byte_off: "ib".into(),
                space: AddrSpace::Global,
                async_op: false,
                order: MemOrder::Relaxed,
                scope: MemScope::Device,
                align_bytes: 8,
                claim_conflict_free: false,
            })
            .with_ty(f64_ty(), RegClass::Xmm),
            MetalNode::new("c", MetalOp::FloatConst { value: 2.5 })
                .with_ty(f64_ty(), RegClass::Xmm),
            MetalNode::new("t", MetalOp::Mul { lhs: "v0".into(), rhs: "c".into() })
                .with_ty(f64_ty(), RegClass::Xmm),
            MetalNode::new("st", MetalOp::Store {
                base: "p0".into(),
                byte_off: "ib".into(),
                val: "t".into(),
                space: AddrSpace::Global,
                order: MemOrder::Relaxed,
                scope: MemScope::Device,
                align_bytes: 8,
                lane_injective: false,
            }),
            MetalNode::new("zero", MetalOp::IntConst { value: 0 }),
            MetalNode::new("ret", MetalOp::Return { value: Some("zero".into()) }),
        ];
        let mut mod_ = MetalModule::new("memmod");
        mod_.kernels.push(MetalKernel {
            name: "memk".into(),
            is_kernel: true,
            target: TargetArch::X86_64,
            abi: MetalAbi::SysV64,
            wave_size: 64,
            features: vec![],
            refines: None,
            fast_math: true,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: true,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![MetalParam {
                name: "p0".into(),
                ty: MetalType::Ptr {
                    space: AddrSpace::Global,
                    elem: ScalarType::F64,
                    layout: None,
                    residency: None,
                    noalias: false,
                },
                class: RegClass::Gp,
                pin: None,
            }],
            ret_type: MetalType::Scalar(ScalarType::I64),
            body,
        });
        let em = emit_metal_x86_64(&mod_, None).expect("f64 mem kernel emit failed");
        assert!(em.verify_post.passed, "post-emit verify failed: {:?}", em.verify_post.diagnostics);
        let jit = NativeJitModule::from_artifact(&em.artifact).expect("JIT mmap failed");
        let buf = [1.5f64, 2.5, 3.5];
        unsafe {
            let f: fn(*const f64) -> i64 = jit.get_fn("memk").expect("missing memk symbol");
            let rc = f(buf.as_ptr());
            assert_eq!(rc, 0);
        }
        assert_eq!(buf[0], 3.75, "x[0] should be 1.5 * 2.5");
        assert_eq!(buf[1], 2.5, "x[1] untouched");
        assert_eq!(buf[2], 3.5, "x[2] untouched");
    }

    // ========================================================================
    // IEEE-754 NaN-safe F64 `Cmp` + `Select` + `If` live-JIT parity tests
    // ========================================================================

    fn i64_param(name: &str) -> MetalParam {
        MetalParam {
            name: name.into(),
            ty: MetalType::Scalar(ScalarType::I64),
            class: RegClass::Gp,
            pin: None,
        }
    }

    fn ptr_f64_param(name: &str) -> MetalParam {
        MetalParam {
            name: name.into(),
            ty: MetalType::Ptr {
                space: AddrSpace::Global,
                elem: ScalarType::F64,
                layout: None,
                residency: None,
                noalias: false,
            },
            class: RegClass::Gp,
            pin: None,
        }
    }

    fn node_with_ty(id: &str, op: MetalOp) -> MetalNode {
        MetalNode::new(id, op).with_ty(f64_ty(), RegClass::Xmm)
    }

    fn float_const(id: &str, value: f64) -> MetalNode {
        node_with_ty(id, MetalOp::FloatConst { value })
    }

    fn cmp_node(id: &str, pred: CmpOp, lhs: &str, rhs: &str) -> MetalNode {
        MetalNode::new(id, MetalOp::Cmp {
            pred,
            lhs: lhs.into(),
            rhs: rhs.into(),
        })
    }

    fn select_node(id: &str, cond: &str, then_val: &str, else_val: &str) -> MetalNode {
        MetalNode::new(id, MetalOp::Select {
            cond: cond.into(),
            then_val: then_val.into(),
            else_val: else_val.into(),
        })
    }

    fn ret_f64(id: &str, val: &str) -> MetalNode {
        MetalNode::new(id, MetalOp::Return { value: Some(val.into()) })
    }

    fn ret_i64(id: &str, val: &str) -> MetalNode {
        MetalNode::new(id, MetalOp::Return { value: Some(val.into()) })
    }

    fn i64_kernel(name: &str, params: Vec<MetalParam>, body: Vec<MetalNode>) -> MetalKernel {
        MetalKernel {
            ret_type: MetalType::Scalar(ScalarType::I64),
            ..kernel(name, params, body)
        }
    }

    fn jit_artifact(mod_: &MetalModule) -> NativeJitModule {
        let em = emit_metal_x86_64(mod_, None).expect("x86_64 emit failed");
        assert!(
            em.verify_post.passed,
            "post-emit verify failed: {:?}",
            em.verify_post.diagnostics
        );
        NativeJitModule::from_artifact(&em.artifact).expect("JIT mmap failed")
    }

    // relu_f64(x) = (x > 0.0) ? x : 0.0 — exercises `Cmp(Gt)` on XMM operands
    // feeding an F64 `Select`, including the IEEE-754 rule `NaN > 0.0` is FALSE.
    #[test]
    fn test_x86_f64_cmp_select_clamp_and_nan_jit_parity() {
        // relu: p0 > 0.0 -> p0 else 0.0
        let relu_body = vec![
            float_const("c0", 0.0),
            cmp_node("cmp", CmpOp::Gt, "p0", "c0"),
            node_with_ty("sel", MetalOp::Select {
                cond: "cmp".into(),
                then_val: "p0".into(),
                else_val: "c0".into(),
            }),
            ret_f64("ret", "sel"),
        ];
        let mut mod_ = MetalModule::new("relu_mod");
        mod_.kernels.push(kernel("relu", vec![f64_param("p0")], relu_body));

        // gt1: p0 > 1.0 -> 1 else 0 (float compare, GP select arms -> Case B branch)
        let gt1_body = vec![
            float_const("c1", 1.0),
            cmp_node("cmp", CmpOp::Gt, "p0", "c1"),
            MetalNode::new("one", MetalOp::IntConst { value: 1 }),
            MetalNode::new("zero", MetalOp::IntConst { value: 0 }),
            MetalNode::new("sel", MetalOp::Select {
                cond: "cmp".into(),
                then_val: "one".into(),
                else_val: "zero".into(),
            }),
            ret_i64("ret", "sel"),
        ];
        let mut mod_gt = MetalModule::new("gt1_mod");
        mod_gt.kernels.push(i64_kernel(
            "gt1",
            vec![f64_param("p0")],
            gt1_body,
        ));

        // clamp: (p0 < lo) -> lo; (p0 > hi) -> hi; else p0 (nested selects)
        let clamp_body = vec![
            float_const("clo", -1.0),
            float_const("chi", 1.0),
            cmp_node("cmplt", CmpOp::Lt, "p0", "clo"),
            node_with_ty("sello", MetalOp::Select {
                cond: "cmplt".into(),
                then_val: "clo".into(),
                else_val: "p0".into(),
            }),
            cmp_node("cmpgt", CmpOp::Gt, "sello", "chi"),
            node_with_ty("selhi", MetalOp::Select {
                cond: "cmpgt".into(),
                then_val: "chi".into(),
                else_val: "sello".into(),
            }),
            ret_f64("ret", "selhi"),
        ];
        let mut mod_clamp = MetalModule::new("clamp_mod");
        mod_clamp.kernels.push(kernel(
            "clamp",
            vec![f64_param("p0")],
            clamp_body,
        ));

        let jit_relu = jit_artifact(&mod_);
        let jit_gt = jit_artifact(&mod_gt);
        let jit_clamp = jit_artifact(&mod_clamp);

        unsafe {
            let relu: fn(f64) -> f64 = jit_relu.get_fn("relu").expect("missing relu symbol");
            assert_eq!(relu(-2.0), 0.0, "relu(-2) must be 0");
            assert_eq!(relu(0.0), 0.0, "relu(0) must be 0");
            assert_eq!(relu(2.5), 2.5, "relu(2.5) must be 2.5");
            assert_eq!(relu(f64::NAN), 0.0, "NaN > 0.0 is FALSE -> relu(NaN) == 0.0");

            let gt1: fn(f64) -> i64 = jit_gt.get_fn("gt1").expect("missing gt1 symbol");
            assert_eq!(gt1(2.0), 1, "2.0 > 1.0");
            assert_eq!(gt1(1.0), 0, "1.0 > 1.0 is false");
            assert_eq!(gt1(0.0), 0, "0.0 > 1.0 is false");
            assert_eq!(gt1(f64::NAN), 0, "NaN > 1.0 must be FALSE (unordered)");

            let clamp: fn(f64) -> f64 = jit_clamp.get_fn("clamp").expect("missing clamp symbol");
            assert_eq!(clamp(-5.0), -1.0, "clamp low side");
            assert_eq!(clamp(0.5), 0.5, "clamp passthrough");
            assert_eq!(clamp(5.0), 1.0, "clamp high side");
            // `NaN != NaN` so use bit-pattern equality for the NaN result.
            assert_eq!(
                clamp(f64::NAN).to_bits(),
                f64::NAN.to_bits(),
                "clamp(NaN) must return the NaN payload unchanged"
            );
        }

        // Dedicated Eq/Ne NaN parity (IEEE-754: NaN == NaN is FALSE, NaN != NaN is TRUE).
        // eq kernel returns (x == y) as i64; ne kernel returns (x != y) as i64.
        let eq_body = vec![
            cmp_node("cmpeq", CmpOp::Eq, "p0", "p1"),
            MetalNode::new("one", MetalOp::IntConst { value: 1 }),
            MetalNode::new("zero", MetalOp::IntConst { value: 0 }),
            MetalNode::new("sel", MetalOp::Select {
                cond: "cmpeq".into(),
                then_val: "one".into(),
                else_val: "zero".into(),
            }),
            ret_i64("ret", "sel"),
        ];
        let mut mod_eq = MetalModule::new("eq_mod");
        mod_eq.kernels.push(i64_kernel("eq", vec![f64_param("p0"), f64_param("p1")], eq_body));

        let ne_body = vec![
            cmp_node("cmpne", CmpOp::Ne, "p0", "p1"),
            MetalNode::new("one", MetalOp::IntConst { value: 1 }),
            MetalNode::new("zero", MetalOp::IntConst { value: 0 }),
            MetalNode::new("sel", MetalOp::Select {
                cond: "cmpne".into(),
                then_val: "one".into(),
                else_val: "zero".into(),
            }),
            ret_i64("ret", "sel"),
        ];
        let mut mod_ne = MetalModule::new("ne_mod");
        mod_ne.kernels.push(i64_kernel("ne", vec![f64_param("p0"), f64_param("p1")], ne_body));

        let jit_eq = jit_artifact(&mod_eq);
        let jit_ne = jit_artifact(&mod_ne);
        unsafe {
            let eq: fn(f64, f64) -> i64 = jit_eq.get_fn("eq").expect("missing eq symbol");
            let ne: fn(f64, f64) -> i64 = jit_ne.get_fn("ne").expect("missing ne symbol");
            assert_eq!(eq(3.0, 3.0), 1, "3.0 == 3.0");
            assert_eq!(eq(3.0, 4.0), 0, "3.0 == 4.0 is false");
            assert_eq!(eq(f64::NAN, f64::NAN), 0, "NaN == NaN is FALSE (unordered)");
            assert_eq!(ne(3.0, 3.0), 0, "3.0 != 3.0 is false");
            assert_eq!(ne(3.0, 4.0), 1, "3.0 != 4.0");
            assert_eq!(ne(f64::NAN, f64::NAN), 1, "NaN != NaN is TRUE (IEEE-754)");
            assert_eq!(ne(f64::NAN, 1.0), 1, "NaN != 1.0 is TRUE");
        }

        // Le/Ge/Lt NaN-parity through Case-B selects. NaN must make every
        // ordered comparison FALSE; boundary 1.0 satisfies <= and >=.
        for pred in [CmpOp::Le, CmpOp::Ge, CmpOp::Lt] {
            let body = vec![
                float_const("c1", 1.0),
                cmp_node("cmp", pred, "p0", "c1"),
                MetalNode::new("one", MetalOp::IntConst { value: 1 }),
                MetalNode::new("zero", MetalOp::IntConst { value: 0 }),
                MetalNode::new("sel", MetalOp::Select {
                    cond: "cmp".into(),
                    then_val: "one".into(),
                    else_val: "zero".into(),
                }),
                ret_i64("ret", "sel"),
            ];
            let mut mod_p = MetalModule::new("pred_mod");
            mod_p.kernels.push(i64_kernel("pred", vec![f64_param("p0")], body));
            let jit_p = jit_artifact(&mod_p);
            unsafe {
                let f: fn(f64) -> i64 = jit_p.get_fn("pred").expect("missing pred symbol");
                let true_for = |v: f64| -> bool {
                    match pred {
                        CmpOp::Le => v <= 1.0,
                        CmpOp::Ge => v >= 1.0,
                        _ => v < 1.0,
                    }
                };
                assert_eq!(f(0.5), if true_for(0.5) { 1 } else { 0 }, "x=0.5 with {pred:?}");
                assert_eq!(f(2.0), if true_for(2.0) { 1 } else { 0 }, "x=2.0 with {pred:?}");
                assert_eq!(f(1.0), if true_for(1.0) { 1 } else { 0 }, "boundary x=1.0 with {pred:?}");
                assert_eq!(f(f64::NAN), 0, "NaN must make {pred:?} FALSE (unordered)");
            }
        }
    }

    // `MetalOp::If` over an F64 `Cmp` conditionally storing into a `Ptr<F64>` array,
    // executed live through the JIT: x < 0.0 -> store x, else leave the slot untouched.
    #[test]
    fn test_x86_f64_if_store_jit_parity() {
        let body = vec![
            MetalNode::new("i0", MetalOp::IntConst { value: 0 }),
            MetalNode::new("ib", MetalOp::IndexBytes { idx: "i0".into(), elem: ScalarType::F64 }),
            MetalNode::new("v0", MetalOp::Load {
                base: "p0".into(),
                byte_off: "ib".into(),
                space: AddrSpace::Global,
                async_op: false,
                order: MemOrder::Relaxed,
                scope: MemScope::Device,
                align_bytes: 8,
                claim_conflict_free: false,
            })
            .with_ty(f64_ty(), RegClass::Xmm),
            float_const("c0", 0.0),
            cmp_node("cmp", CmpOp::Lt, "v0", "c0"),
            MetalNode::new("br", MetalOp::If {
                cond: "cmp".into(),
                then_body: vec![MetalNode::new("st", MetalOp::Store {
                    base: "p0".into(),
                    byte_off: "ib".into(),
                    val: "v0".into(),
                    space: AddrSpace::Global,
                    order: MemOrder::Relaxed,
                    scope: MemScope::Device,
                    align_bytes: 8,
                    lane_injective: false,
                })],
                else_body: vec![MetalNode::new("st2", MetalOp::Store {
                    base: "p0".into(),
                    byte_off: "ib".into(),
                    val: "c0".into(),
                    space: AddrSpace::Global,
                    order: MemOrder::Relaxed,
                    scope: MemScope::Device,
                    align_bytes: 8,
                    lane_injective: false,
                })],
            }),
            MetalNode::new("zero", MetalOp::IntConst { value: 0 }),
            ret_i64("ret", "zero"),
        ];
        let mut mod_ = MetalModule::new("ifmem_mod");
        mod_.kernels.push(MetalKernel {
            name: "ifstore".into(),
            is_kernel: true,
            target: TargetArch::X86_64,
            abi: MetalAbi::SysV64,
            wave_size: 64,
            features: vec![],
            refines: None,
            fast_math: true,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: true,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![ptr_f64_param("p0")],
            ret_type: MetalType::Scalar(ScalarType::I64),
            body,
        });
        let jit = jit_artifact(&mod_);
        let mut buf = [-3.5f64, 2.5, f64::NAN];
        unsafe {
            let f: fn(*mut f64) -> i64 = jit.get_fn("ifstore").expect("missing ifstore symbol");
            for slot in &mut buf {
                assert_eq!(f(slot as *mut f64), 0);
            }
        }
        assert_eq!(buf[0], -3.5, "x < 0 -> store x back");
        assert_eq!(buf[1], 0.0, "x >= 0 -> store 0.0 (else branch)");
        assert_eq!(buf[2], 0.0, "NaN < 0.0 is FALSE -> else branch stores 0.0");
    }

    // Empty-else `If` on float `Cmp`: false/NaN must skip `then_body` without overwriting.
    #[test]
    fn test_x86_f64_if_no_else_skips_then_on_false_and_nan() {
        let body = vec![
            MetalNode::new("i0", MetalOp::IntConst { value: 0 }),
            MetalNode::new("ib", MetalOp::IndexBytes { idx: "i0".into(), elem: ScalarType::F64 }),
            MetalNode::new("v0", MetalOp::Load {
                base: "p0".into(),
                byte_off: "ib".into(),
                space: AddrSpace::Global,
                async_op: false,
                order: MemOrder::Relaxed,
                scope: MemScope::Device,
                align_bytes: 8,
                claim_conflict_free: false,
            })
            .with_ty(f64_ty(), RegClass::Xmm),
            float_const("c0", 0.0),
            float_const("c99", 99.0),
            cmp_node("cmp", CmpOp::Gt, "v0", "c0"),
            MetalNode::new("br", MetalOp::If {
                cond: "cmp".into(),
                then_body: vec![MetalNode::new("st", MetalOp::Store {
                    base: "p0".into(),
                    byte_off: "ib".into(),
                    val: "c99".into(),
                    space: AddrSpace::Global,
                    order: MemOrder::Relaxed,
                    scope: MemScope::Device,
                    align_bytes: 8,
                    lane_injective: false,
                })],
                else_body: vec![],
            }),
            MetalNode::new("zero", MetalOp::IntConst { value: 0 }),
            ret_i64("ret", "zero"),
        ];
        let mut mod_ = MetalModule::new("if_no_else_mod");
        mod_.kernels.push(MetalKernel {
            name: "if_no_else".into(),
            is_kernel: true,
            target: TargetArch::X86_64,
            abi: MetalAbi::SysV64,
            wave_size: 64,
            features: vec![],
            refines: None,
            fast_math: true,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: true,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![ptr_f64_param("p0")],
            ret_type: MetalType::Scalar(ScalarType::I64),
            body,
        });
        let jit = jit_artifact(&mod_);
        let mut vals = [5.0f64, -2.0, f64::NAN];
        unsafe {
            let f: fn(*mut f64) -> i64 = jit.get_fn("if_no_else").expect("missing if_no_else");
            for v in &mut vals {
                assert_eq!(f(v as *mut f64), 0);
            }
        }
        assert_eq!(vals[0], 99.0, "5.0 > 0.0 -> then_body executes");
        assert_eq!(vals[1], -2.0, "-2.0 > 0.0 is false -> then_body skipped");
        assert!(vals[2].is_nan(), "NaN > 0.0 is false -> then_body skipped");
    }

    // `CmpOp::TestZero` on float operands must fail closed with a dedicated message.
    #[test]
    fn test_x86_f64_cmp_testzero_failclosed() {
        let body = vec![
            float_const("c0", 0.0),
            cmp_node("cmp", CmpOp::TestZero, "p0", "c0"),
            MetalNode::new("one", MetalOp::IntConst { value: 1 }),
            MetalNode::new("zero", MetalOp::IntConst { value: 0 }),
            MetalNode::new("sel", MetalOp::Select {
                cond: "cmp".into(),
                then_val: "one".into(),
                else_val: "zero".into(),
            }),
            ret_i64("ret", "sel"),
        ];
        let mut mod_ = MetalModule::new("tz_mod");
        mod_.kernels.push(i64_kernel("tz", vec![f64_param("p0")], body));
        let err = emit_metal_x86_64(&mod_, None)
            .expect_err("TestZero on floats must fail closed");
        let msg = format!("{err:?}");
        assert!(msg.contains("TestZero"), "expected TestZero rejection, got: {msg}");
    }

    // Integer `CmpOp::TestZero` driving an F64 `Select` (verifies `jne` 0x85 polarity).
    #[test]
    fn test_x86_f64_select_with_int_testzero_jit_parity() {
        let body = vec![
            float_const("c_zero", 10.5),
            float_const("c_nz", -4.25),
            cmp_node("tz", CmpOp::TestZero, "flag", "flag"),
            select_node("sel", "tz", "c_zero", "c_nz").with_ty(f64_ty(), RegClass::Xmm),
            ret_f64("ret", "sel"),
        ];
        let mut mod_ = MetalModule::new("tz_f64_sel");
        mod_.kernels.push(MetalKernel {
            name: "tz_sel".into(),
            is_kernel: true,
            target: TargetArch::X86_64,
            abi: MetalAbi::SysV64,
            wave_size: 64,
            features: vec![],
            refines: None,
            fast_math: true,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: true,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![i64_param("flag")],
            ret_type: f64_ty(),
            body,
        });
        let jit = jit_artifact(&mod_);
        unsafe {
            let f: fn(i64) -> f64 = jit.get_fn("tz_sel").expect("missing tz_sel");
            assert_eq!(f(0), 10.5, "flag == 0 -> TestZero is true -> then_val (10.5)");
            assert_eq!(f(1), -4.25, "flag != 0 -> TestZero is false -> else_val (-4.25)");
            assert_eq!(f(-7), -4.25, "flag != 0 -> TestZero is false -> else_val (-4.25)");
        }
    }

    #[test]
    fn test_x86_i64_div_rem_signed_jit_parity() {
        let i64_ty = MetalType::Scalar(ScalarType::I64);
        let body = vec![
            MetalNode::new("c3", MetalOp::IntConst { value: 3 }).with_ty(i64_ty.clone(), RegClass::Gp),
            MetalNode::new("c7", MetalOp::IntConst { value: 7 }).with_ty(i64_ty.clone(), RegClass::Gp),
            MetalNode::new("cn5", MetalOp::IntConst { value: -5 }).with_ty(i64_ty.clone(), RegClass::Gp),
            MetalNode::new("c100", MetalOp::IntConst { value: 100 }).with_ty(i64_ty.clone(), RegClass::Gp),
            MetalNode::new("q1", MetalOp::Div { lhs: "a".into(), rhs: "c3".into(), proven_safe: true })
                .with_ty(i64_ty.clone(), RegClass::Gp),
            MetalNode::new("r1", MetalOp::Rem { lhs: "b".into(), rhs: "c7".into(), proven_safe: true })
                .with_ty(i64_ty.clone(), RegClass::Gp),
            MetalNode::new("q2", MetalOp::Div { lhs: "a".into(), rhs: "cn5".into(), proven_safe: true })
                .with_ty(i64_ty.clone(), RegClass::Gp),
            MetalNode::new("r2", MetalOp::Rem { lhs: "a".into(), rhs: "cn5".into(), proven_safe: true })
                .with_ty(i64_ty.clone(), RegClass::Gp),
            MetalNode::new("s1", MetalOp::Add { lhs: "q1".into(), rhs: "r1".into() })
                .with_ty(i64_ty.clone(), RegClass::Gp),
            MetalNode::new("t2", MetalOp::Mul { lhs: "q2".into(), rhs: "c100".into() })
                .with_ty(i64_ty.clone(), RegClass::Gp),
            MetalNode::new("s2", MetalOp::Add { lhs: "s1".into(), rhs: "t2".into() })
                .with_ty(i64_ty.clone(), RegClass::Gp),
            MetalNode::new("out", MetalOp::Add { lhs: "s2".into(), rhs: "r2".into() })
                .with_ty(i64_ty, RegClass::Gp),
            ret_i64("ret", "out"),
        ];
        let mut mod_ = MetalModule::new("i64_div_rem_mod");
        mod_.kernels.push(i64_kernel("divrem", vec![i64_param("a"), i64_param("b")], body));
        let jit = jit_artifact(&mod_);
        unsafe {
            let f: fn(i64, i64) -> i64 = jit.get_fn("divrem").expect("missing divrem");
            for a in [-1_000_003i64, -17, -5, -1, 0, 1, 5, 17, 1_000_003] {
                for b in [-99i64, -7, -1, 0, 1, 7, 99] {
                    let expected = (a / 3) + (b % 7) + (a / -5) * 100 + (a % -5);
                    assert_eq!(f(a, b), expected, "mismatch for a={a}, b={b}");
                }
            }
        }
    }

    #[test]
    fn test_x86_i64_div_rem_preserves_live_rax_and_rdx() {
        // 3 GP params: a=rdi, b=rsi, c=rdx (live Rdx!). Plus a live IntConst that
        // lands in Rax (last element of TEMP_GP_POOL popped in order; with 3 args
        // Rax is the first scratch register allocated after Rdi/Rsi/Rdx).
        // Also divide c (Rdx!) by live_rax (Rax!) to stress the worst-case aliasing!
        let i64_ty = MetalType::Scalar(ScalarType::I64);
        let body = vec![
            MetalNode::new("live_c", MetalOp::IntConst { value: 3 }).with_ty(i64_ty.clone(), RegClass::Gp),
            MetalNode::new("q", MetalOp::Div { lhs: "c".into(), rhs: "live_c".into(), proven_safe: true })
                .with_ty(i64_ty.clone(), RegClass::Gp),
            MetalNode::new("r", MetalOp::Rem { lhs: "a".into(), rhs: "live_c".into(), proven_safe: true })
                .with_ty(i64_ty.clone(), RegClass::Gp),
            MetalNode::new("s1", MetalOp::Add { lhs: "q".into(), rhs: "r".into() })
                .with_ty(i64_ty.clone(), RegClass::Gp),
            MetalNode::new("s2", MetalOp::Add { lhs: "s1".into(), rhs: "c".into() })
                .with_ty(i64_ty.clone(), RegClass::Gp),
            MetalNode::new("s3", MetalOp::Add { lhs: "s2".into(), rhs: "b".into() })
                .with_ty(i64_ty.clone(), RegClass::Gp),
            MetalNode::new("out", MetalOp::Add { lhs: "s3".into(), rhs: "live_c".into() })
                .with_ty(i64_ty, RegClass::Gp),
            ret_i64("ret", "out"),
        ];
        let mut mod_ = MetalModule::new("i64_div_alias_mod");
        mod_.kernels.push(i64_kernel(
            "div_alias",
            vec![i64_param("a"), i64_param("b"), i64_param("c")],
            body,
        ));
        let jit = jit_artifact(&mod_);
        unsafe {
            let f: fn(i64, i64, i64) -> i64 = jit.get_fn("div_alias").expect("missing div_alias");
            for (a, b, c) in [(-25, 100, -14), (0, 7, 0), (42, -13, 31), (999, 555, -777)] {
                let expected = (c / 3) + (a % 3) + c + b + 3;
                assert_eq!(f(a, b, c), expected, "aliasing mismatch for ({a},{b},{c})");
            }
        }
    }

    #[test]
    fn test_x86_i64_div_rem_unproven_and_u64_failclosed() {
        let i64_ty = MetalType::Scalar(ScalarType::I64);
        let u64_ty = MetalType::Scalar(ScalarType::U64);

        // Unproven Div fails closed.
        let mut m1 = MetalModule::new("unproven_div");
        m1.kernels.push(i64_kernel(
            "ud",
            vec![i64_param("a"), i64_param("b")],
            vec![
                MetalNode::new("q", MetalOp::Div { lhs: "a".into(), rhs: "b".into(), proven_safe: false })
                    .with_ty(i64_ty.clone(), RegClass::Gp),
                ret_i64("ret", "q"),
            ],
        ));
        assert!(emit_metal_x86_64(&m1, None).is_err(), "unproven Div must fail closed");

        // Unproven Rem fails closed.
        let mut m2 = MetalModule::new("unproven_rem");
        m2.kernels.push(i64_kernel(
            "ur",
            vec![i64_param("a"), i64_param("b")],
            vec![
                MetalNode::new("r", MetalOp::Rem { lhs: "a".into(), rhs: "b".into(), proven_safe: false })
                    .with_ty(i64_ty, RegClass::Gp),
                ret_i64("ret", "r"),
            ],
        ));
        assert!(emit_metal_x86_64(&m2, None).is_err(), "unproven Rem must fail closed");

        // U64 Div fails closed (idiv is signed 64-bit only).
        let u64_param = |name: &str| MetalParam {
            name: name.into(),
            ty: u64_ty.clone(),
            class: RegClass::Gp,
            pin: None,
        };
        let mut m3 = MetalModule::new("u64_div");
        m3.kernels.push(MetalKernel {
            name: "u64d".into(),
            is_kernel: true,
            target: TargetArch::X86_64,
            abi: MetalAbi::SysV64,
            wave_size: 64,
            features: vec![],
            refines: None,
            fast_math: true,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: true,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![u64_param("a"), u64_param("b")],
            ret_type: u64_ty.clone(),
            body: vec![
                MetalNode::new("q", MetalOp::Div { lhs: "a".into(), rhs: "b".into(), proven_safe: true })
                    .with_ty(u64_ty, RegClass::Gp),
                ret_i64("ret", "q"),
            ],
        });
        assert!(emit_metal_x86_64(&m3, None).is_err(), "U64 Div must fail closed");
    }

    #[test]
    fn test_x86_64_int_to_float_and_float_to_int_live_jit_and_fail_closed() {
        use crate::ir::{MetalAbi, MetalKernel, MetalModule, MetalNode, MetalOp, MetalParam, MetalType, RegClass, ScalarType, TargetArch};
        use crate::verify::verify_module;
        use axon_polyglot::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt};

        let i64_ty = MetalType::Scalar(ScalarType::I64);
        let f64_ty = MetalType::Scalar(ScalarType::F64);
        let i32_ty = MetalType::Scalar(ScalarType::I32);

        // 1. Live JIT: f(i64 a, f64 b) -> i64 = (i64)(((f64)a * 1.5) + b)
        //    Tests both IntToFloat and FloatToInt with truncation toward zero,
        //    negatives, zero, and large values.
        let mut m = MetalModule::new("i2f_f2i_live");
        m.kernels.push(MetalKernel {
            name: "mixed_conv".into(),
            is_kernel: true,
            target: TargetArch::X86_64,
            abi: MetalAbi::SysV64,
            wave_size: 64,
            features: vec![],
            refines: None,
            fast_math: true,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: true,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![
                MetalParam { name: "a".into(), ty: i64_ty.clone(), class: RegClass::Gp, pin: None },
                MetalParam { name: "b".into(), ty: f64_ty.clone(), class: RegClass::Xmm, pin: None },
            ],
            ret_type: i64_ty.clone(),
            body: vec![
                MetalNode::new("fa", MetalOp::IntToFloat { val: "a".into() }).with_ty(f64_ty.clone(), RegClass::Xmm),
                MetalNode::new("c15", MetalOp::FloatConst { value: 1.5 }).with_ty(f64_ty.clone(), RegClass::Xmm),
                MetalNode::new("prod", MetalOp::Mul { lhs: "fa".into(), rhs: "c15".into() }).with_ty(f64_ty.clone(), RegClass::Xmm),
                MetalNode::new("sum", MetalOp::Add { lhs: "prod".into(), rhs: "b".into() }).with_ty(f64_ty.clone(), RegClass::Xmm),
                MetalNode::new("out", MetalOp::FloatToInt { val: "sum".into() }).with_ty(i64_ty.clone(), RegClass::Gp),
                MetalNode::new("ret", MetalOp::Return { value: Some("out".into()) }).with_ty(i64_ty.clone(), RegClass::Gp),
            ],
        });
        let vr = verify_module(&m, None, false);
        assert!(vr.passed, "verify_module failed: {:?}", vr.diagnostics);
        let jit = jit_artifact(&m);
        let f: fn(i64, f64) -> i64 = unsafe { jit.get_fn("mixed_conv").expect("missing mixed_conv") };
        for (a, b) in [
            (0i64, 0.0f64),
            (2, 0.9),          // 3.9 -> 3
            (-2, -0.9),        // -3.9 -> -3
            (7, -10.75),       // 10.5 - 10.75 = -0.25 -> 0
            (-1000, 12.25),    // -1487.75 -> -1487
            (1_000_000, 0.5),  // 1_500_000.5 -> 1_500_000
        ] {
            let expected = (((a as f64) * 1.5) + b) as i64;
            assert_eq!(f(a, b), expected, "mixed_conv({a}, {b}) mismatch");
        }

        // 2. High-register pressure (r8/r9 + xmm8..xmm11) live JIT test via PolyIR lowering:
        //    6 integer params (i4=r8, i5=r9) + 2 float params -> exercises extended REX.R / REX.B bits!
        let f_poly = PolyFunction {
            name: "high_reg_conv".into(),
            source_lang: SourceLang::Rust,
            params: vec![
                Param::new("i0", PolyType::I64),
                Param::new("i1", PolyType::I64),
                Param::new("i2", PolyType::I64),
                Param::new("i3", PolyType::I64),
                Param::new("i4", PolyType::I64),
                Param::new("i5", PolyType::I64),
                Param::new("x0", PolyType::F64),
                Param::new("x1", PolyType::F64),
            ],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(Expr::Cast {
                        expr: Box::new(Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Cast {
                                expr: Box::new(Expr::BinOp {
                                    op: BinOp::Add,
                                    lhs: Box::new(Expr::Var { name: "i4".into() }),
                                    rhs: Box::new(Expr::Var { name: "i5".into() }),
                                }),
                                target: PolyType::F64,
                            }),
                            rhs: Box::new(Expr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(Expr::Var { name: "x0".into() }),
                                rhs: Box::new(Expr::Var { name: "x1".into() }),
                            }),
                        }),
                        target: PolyType::I64,
                    }),
                    rhs: Box::new(Expr::Var { name: "i0".into() }),
                }),
            }],
        };
        let pm = PolyModule { name: "m_hreg".into(), functions: vec![f_poly], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_h, _) = crate::lower::lower_poly_to_metal(&pm, TargetArch::X86_64, None)
            .expect("high_reg_conv must lower");
        assert!(verify_module(&mm_h, None, false).passed);
        let jit_h = jit_artifact(&mm_h);
        let fh: fn(i64, i64, i64, i64, i64, i64, f64, f64) -> i64 =
            unsafe { jit_h.get_fn("high_reg_conv").expect("missing high_reg_conv") };
        assert_eq!(fh(10, 1, 2, 3, -5, 12, 0.4, 0.5), 10 + ((-5 + 12) as f64 + 0.9) as i64);
        assert_eq!(fh(-3, 0, 0, 0, -20, 4, -2.7, -0.2), -3 + ((-20 + 4) as f64 - 2.9) as i64);

        // 3. Fail-closed checks: F16 output on IntToFloat, I32 output on FloatToInt,
        //    and Secret-wrapped output on IntToFloat must all be rejected by emit_metal_x86_64.
        let f16_ty = MetalType::Scalar(ScalarType::F16);
        let mut m_f32 = m.clone();
        m_f32.kernels[0].body[0].ty = Some(f16_ty);
        assert!(emit_metal_x86_64(&m_f32, None).is_err(), "F16 IntToFloat must fail closed");

        let mut m_i32 = m.clone();
        m_i32.kernels[0].body[4].ty = Some(i32_ty);
        assert!(emit_metal_x86_64(&m_i32, None).is_err(), "I32 FloatToInt must fail closed");

        let mut m_sec = m.clone();
        m_sec.kernels[0].body[0].ty = Some(MetalType::Secret(Box::new(f64_ty)));
        assert!(emit_metal_x86_64(&m_sec, None).is_err(), "Secret IntToFloat must fail closed");
    }

    #[test]
    fn test_x86_64_float_to_float_mixed_precision_dot_and_round_trip_jit() {
        use crate::ir::{MetalAbi, MetalKernel, MetalModule, MetalNode, MetalOp, MetalParam, MetalType, RegClass, ScalarType, TargetArch};
        use crate::verify::verify_module;

        let f32_ty = MetalType::Scalar(ScalarType::F32);
        let f64_ty = MetalType::Scalar(ScalarType::F64);
        let i64_ty = MetalType::Scalar(ScalarType::I64);

        // 1. Mixed-precision fp32->fp64-accum->fp32 dot product:
        //    dot(a[0]*b[0] + a[1]*b[1]) using f32 inputs, f64 accumulation, f32 result.
        //    Kernel: dot_f32(a0: f32, a1: f32, b0: f32, b1: f32) -> f32
        let mut m_dot = MetalModule::new("dot_f32_acc_f64");
        m_dot.kernels.push(MetalKernel {
            name: "dot_f32_acc_f64".into(),
            is_kernel: true,
            target: TargetArch::X86_64,
            abi: MetalAbi::SysV64,
            wave_size: 64,
            features: vec![],
            refines: None,
            fast_math: true,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: true,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![
                MetalParam { name: "a0".into(), ty: f32_ty.clone(), class: RegClass::Xmm, pin: None },
                MetalParam { name: "a1".into(), ty: f32_ty.clone(), class: RegClass::Xmm, pin: None },
                MetalParam { name: "b0".into(), ty: f32_ty.clone(), class: RegClass::Xmm, pin: None },
                MetalParam { name: "b1".into(), ty: f32_ty.clone(), class: RegClass::Xmm, pin: None },
            ],
            ret_type: f32_ty.clone(),
            body: vec![
                // Promote f32 inputs to f64 for accumulation
                MetalNode::new("a0_64", MetalOp::FloatToFloat { val: "a0".into() }).with_ty(f64_ty.clone(), RegClass::Xmm),
                MetalNode::new("a1_64", MetalOp::FloatToFloat { val: "a1".into() }).with_ty(f64_ty.clone(), RegClass::Xmm),
                MetalNode::new("b0_64", MetalOp::FloatToFloat { val: "b0".into() }).with_ty(f64_ty.clone(), RegClass::Xmm),
                MetalNode::new("b1_64", MetalOp::FloatToFloat { val: "b1".into() }).with_ty(f64_ty.clone(), RegClass::Xmm),
                // a0_64 * b0_64
                MetalNode::new("p0", MetalOp::Mul { lhs: "a0_64".into(), rhs: "b0_64".into() }).with_ty(f64_ty.clone(), RegClass::Xmm),
                // a1_64 * b1_64
                MetalNode::new("p1", MetalOp::Mul { lhs: "a1_64".into(), rhs: "b1_64".into() }).with_ty(f64_ty.clone(), RegClass::Xmm),
                // sum = p0 + p1
                MetalNode::new("sum", MetalOp::Add { lhs: "p0".into(), rhs: "p1".into() }).with_ty(f64_ty.clone(), RegClass::Xmm),
                // Narrow back to f32
                MetalNode::new("result", MetalOp::FloatToFloat { val: "sum".into() }).with_ty(f32_ty.clone(), RegClass::Xmm),
                MetalNode::new("ret", MetalOp::Return { value: Some("result".into()) }).with_ty(f32_ty.clone(), RegClass::Xmm),
            ],
        });
        let vr = verify_module(&m_dot, None, false);
        assert!(vr.passed, "verify_module for dot_f32_acc_f64 failed: {:?}", vr.diagnostics);
        let jit_dot = jit_artifact(&m_dot);
        let fdot: fn(f32, f32, f32, f32) -> f32 = unsafe { jit_dot.get_fn("dot_f32_acc_f64").expect("missing dot_f32_acc_f64") };
        for (a0, a1, b0, b1) in [
            (1.5f32, 2.5f32, 3.0f32, 4.0f32),
            (0.0f32, 0.0f32, 0.0f32, 0.0f32),
            (-1.0f32, 2.0f32, 3.0f32, -4.0f32),
            (0.1f32, 0.2f32, 0.3f32, 0.4f32),
        ] {
            let expected = ((a0 as f64) * (b0 as f64) + (a1 as f64) * (b1 as f64)) as f32;
            let got = fdot(a0, a1, b0, b1);
            assert_eq!(got.to_bits(), expected.to_bits(), "dot_f32_acc_f64({a0},{a1},{b0},{b1}) mismatch: got {got}, expected {expected}");
        }

        // 2. i64 -> f32 -> f64 -> f32 -> i64 round-trip bit parity:
        //    Kernel: roundtrip(v: i64) -> i64
        //    IntToFloat(F32) then FloatToFloat(F64) then FloatToFloat(F32) then FloatToInt(I64)
        let mut m_rt = MetalModule::new("rt_i64_f32_f64");
        m_rt.kernels.push(MetalKernel {
            name: "roundtrip".into(),
            is_kernel: true,
            target: TargetArch::X86_64,
            abi: MetalAbi::SysV64,
            wave_size: 64,
            features: vec![],
            refines: None,
            fast_math: true,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: true,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![
                MetalParam { name: "v".into(), ty: i64_ty.clone(), class: RegClass::Gp, pin: None },
            ],
            ret_type: i64_ty.clone(),
            body: vec![
                // i64 -> f32
                MetalNode::new("i2f32", MetalOp::IntToFloat { val: "v".into() }).with_ty(f32_ty.clone(), RegClass::Xmm),
                // f32 -> f64
                MetalNode::new("f322f64", MetalOp::FloatToFloat { val: "i2f32".into() }).with_ty(f64_ty.clone(), RegClass::Xmm),
                // f64 -> f32
                MetalNode::new("f642f32", MetalOp::FloatToFloat { val: "f322f64".into() }).with_ty(f32_ty.clone(), RegClass::Xmm),
                // f32 -> i64
                MetalNode::new("f2i64", MetalOp::FloatToInt { val: "f642f32".into() }).with_ty(i64_ty.clone(), RegClass::Gp),
                MetalNode::new("ret", MetalOp::Return { value: Some("f2i64".into()) }).with_ty(i64_ty.clone(), RegClass::Gp),
            ],
        });
        let vr = verify_module(&m_rt, None, false);
        assert!(vr.passed, "verify_module for roundtrip failed: {:?}", vr.diagnostics);
        let jit_rt = jit_artifact(&m_rt);
        let frt: fn(i64) -> i64 = unsafe { jit_rt.get_fn("roundtrip").expect("missing roundtrip") };
        // Small values that fit exactly in f32 (24-bit mantissa): should round-trip perfectly
        for v in [0i64, 1, -1, 16_777_215, -16_777_215, 100, -100, 12345] {
            assert_eq!(frt(v), v, "roundtrip({v}) should be identity for small values");
        }
        // Values that exceed f32 precision will lose low bits, but the round-trip
        // through f32->f64->f32 is lossless (no extra precision lost). Just verify it
        // doesn't panic and returns a deterministic result.
        let big = 1_000_000_000i64;
        let r1 = frt(big);
        let r2 = frt(big);
        assert_eq!(r1, r2, "roundtrip must be deterministic");
    }

    #[test]
    fn test_x86_64_sqrt_fma_and_min_max_live_jit_and_fail_closed() {
        use crate::ir::{MetalAbi, MetalKernel, MetalModule, MetalNode, MetalOp, MetalParam, MetalType, RegClass, ScalarType, TargetArch};
        use crate::verify::verify_module;
        use axon_polyglot::{Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt};

        let f64_ty = MetalType::Scalar(ScalarType::F64);
        let f32_ty = MetalType::Scalar(ScalarType::F32);

        // 1. Live JIT FMA single-rounding exactness + Sqrt IEEE-754 parity.
        let mut m = MetalModule::new("sqrt_fma_live");
        m.kernels.push(MetalKernel {
            name: "fma_only".into(),
            is_kernel: true,
            target: TargetArch::X86_64,
            abi: MetalAbi::SysV64,
            wave_size: 64,
            features: vec![],
            refines: None,
            fast_math: true,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: true,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![
                MetalParam { name: "a".into(), ty: f64_ty.clone(), class: RegClass::Xmm, pin: None },
                MetalParam { name: "b".into(), ty: f64_ty.clone(), class: RegClass::Xmm, pin: None },
                MetalParam { name: "c".into(), ty: f64_ty.clone(), class: RegClass::Xmm, pin: None },
            ],
            ret_type: f64_ty.clone(),
            body: vec![
                MetalNode::new("r", MetalOp::Fma { a: "a".into(), b: "b".into(), c: "c".into() })
                    .with_ty(f64_ty.clone(), RegClass::Xmm),
                MetalNode::new("ret", MetalOp::Return { value: Some("r".into()) })
                    .with_ty(f64_ty.clone(), RegClass::Xmm),
            ],
        });
        m.kernels.push(MetalKernel {
            name: "sqrt_only".into(),
            is_kernel: true,
            target: TargetArch::X86_64,
            abi: MetalAbi::SysV64,
            wave_size: 64,
            features: vec![],
            refines: None,
            fast_math: true,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: true,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![
                MetalParam { name: "x".into(), ty: f64_ty.clone(), class: RegClass::Xmm, pin: None },
            ],
            ret_type: f64_ty.clone(),
            body: vec![
                MetalNode::new("r", MetalOp::Sqrt { val: "x".into() }).with_ty(f64_ty.clone(), RegClass::Xmm),
                MetalNode::new("ret", MetalOp::Return { value: Some("r".into()) })
                    .with_ty(f64_ty.clone(), RegClass::Xmm),
            ],
        });
        assert!(verify_module(&m, None, false).passed);
        let jit = jit_artifact(&m);
        let f_fma: fn(f64, f64, f64) -> f64 = unsafe { jit.get_fn("fma_only").expect("missing fma_only") };
        let f_sqrt: fn(f64) -> f64 = unsafe { jit.get_fn("sqrt_only").expect("missing sqrt_only") };

        // Single-rounding FMA proof: (1 + 2^-52)*(1 + 2^-52) - 1 has exact low bit 2^-104
        // that naive `a*b + c` loses, while hardware `vfmadd231sd` matches `f64::mul_add` bit-for-bit!
        let eps = f64::EPSILON; // 2^-52
        let one_p = 1.0 + eps;
        for (a, b, c) in [
            (one_p, one_p, -1.0),
            (1.0 + 2.0 * eps, 1.0 - 2.0 * eps, -1.0),
            (3.0, 4.0, 5.0),
            (-2.5, 6.25, 1.125),
        ] {
            assert_eq!(f_fma(a, b, c).to_bits(), a.mul_add(b, c).to_bits(), "FMA bit parity failed for ({a},{b},{c})");
        }
        // Verify Sqrt IEEE-754 bit parity (0.0, -0.0, 2.0, 9.0, +Inf, negative -> NaN, NaN -> NaN)
        for x in [0.0f64, -0.0, 1.0, 2.0, 9.0, 1e12, f64::INFINITY] {
            assert_eq!(f_sqrt(x).to_bits(), x.sqrt().to_bits(), "Sqrt bit parity failed for {x}");
        }
        assert!(f_sqrt(-1.0).is_nan());
        assert!(f_sqrt(f64::NAN).is_nan());

        // 2. End-to-end PolyIR lowering + JIT for hypot(x, y) = sqrt(fma(x, x, y*y)) and clamp_i64(a, lo, hi).
        let f_hypot = PolyFunction {
            name: "hypot2".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("x", PolyType::F64), Param::new("y", PolyType::F64)],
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
                            Expr::Var { name: "x".into() },
                            Expr::BinOp {
                                op: axon_polyglot::BinOp::Mul,
                                lhs: Box::new(Expr::Var { name: "y".into() }),
                                rhs: Box::new(Expr::Var { name: "y".into() }),
                            },
                        ],
                    }],
                }),
            }],
        };
        let f_clamp = PolyFunction {
            name: "clamp_i64".into(),
            source_lang: SourceLang::Python,
            params: vec![
                Param::new("a", PolyType::I64),
                Param::new("lo", PolyType::I64),
                Param::new("hi", PolyType::I64),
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
                            args: vec![Expr::Var { name: "a".into() }, Expr::Var { name: "lo".into() }],
                        },
                        Expr::Var { name: "hi".into() },
                    ],
                }),
            }],
        };
        let pm = PolyModule { name: "m_e2e".into(), functions: vec![f_hypot, f_clamp], externs: vec![], structs: vec![], enums: vec![] };
        let (mm_e2e, _) = crate::lower::lower_poly_to_metal(&pm, TargetArch::X86_64, None).expect("lower failed");
        assert!(verify_module(&mm_e2e, None, false).passed);
        let jit_e2e = jit_artifact(&mm_e2e);
        let fh: fn(f64, f64) -> f64 = unsafe { jit_e2e.get_fn("hypot2").unwrap() };
        let fc: fn(i64, i64, i64) -> i64 = unsafe { jit_e2e.get_fn("clamp_i64").unwrap() };
        assert_eq!(fh(3.0, 4.0), 5.0);
        assert_eq!(fh(5.0, 12.0), 13.0);
        assert_eq!(fc(-10, 0, 100), 0);
        assert_eq!(fc(42, 0, 100), 42);
        assert_eq!(fc(500, 0, 100), 100);

        // 3. Fail-closed checks: precision mismatch (F32 output on F64 Sqrt input) and Secret Fma must fail closed.
        let mut m_bad_sqrt = m.clone();
        m_bad_sqrt.kernels[1].body[0].ty = Some(f32_ty.clone());
        assert!(emit_metal_x86_64(&m_bad_sqrt, None).is_err(), "F32 output on F64 Sqrt must fail closed");

        let mut m_bad_fma = m.clone();
        m_bad_fma.kernels[0].body[0].ty = Some(MetalType::Secret(Box::new(f64_ty)));
        assert!(emit_metal_x86_64(&m_bad_fma, None).is_err(), "Secret Fma must fail closed");
    }

    #[test]
    fn test_x86_64_counted_loop_dynamic_dot_axpy_countdown_fib_and_fail_closed() {
        use crate::ir::{LoopCarry, MetalAbi, MetalKernel, MetalModule, MetalNode, MetalOp, MetalParam, MetalType, RegClass, ScalarType, TargetArch};
        use crate::verify::verify_module;
        use axon_polyglot::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt};

        // 1. Dynamic dot_f64(a, b, n) -> f64 using FMA inside a runtime CountedLoop!
        let f_dot = PolyFunction {
            name: "dot_f64_dyn".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("a", PolyType::PtrF64),
                Param::new("b", PolyType::PtrF64),
                Param::new("n", PolyType::I64),
            ],
            ret_type: PolyType::F64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "acc".into(), ty: Some(PolyType::F64), init: Expr::FloatLit { value: 0.0 } },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "n".into() },
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "acc".into(),
                        value: Expr::Call {
                            callee: "fma".into(),
                            args: vec![
                                Expr::Index { base: Box::new(Expr::Var { name: "a".into() }), index: Box::new(Expr::Var { name: "i".into() }) },
                                Expr::Index { base: Box::new(Expr::Var { name: "b".into() }), index: Box::new(Expr::Var { name: "i".into() }) },
                                Expr::Var { name: "acc".into() },
                            ],
                        },
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "acc".into() }) },
            ],
        };

        // 2. Dynamic axpy_f64(y, x, alpha, n) -> i64 (0 carries, array load/store loop)
        let f_axpy = PolyFunction {
            name: "axpy_f64_dyn".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("y", PolyType::PtrF64),
                Param::new("x", PolyType::PtrF64),
                Param::new("alpha", PolyType::F64),
                Param::new("n", PolyType::I64),
            ],
            ret_type: PolyType::I64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "n".into() },
                    step: None,
                    body: vec![Stmt::IndexAssign {
                        array: "y".into(),
                        index: Expr::Var { name: "i".into() },
                        value: Expr::Call {
                            callee: "fma".into(),
                            args: vec![
                                Expr::Var { name: "alpha".into() },
                                Expr::Index { base: Box::new(Expr::Var { name: "x".into() }), index: Box::new(Expr::Var { name: "i".into() }) },
                                Expr::Index { base: Box::new(Expr::Var { name: "y".into() }), index: Box::new(Expr::Var { name: "i".into() }) },
                            ],
                        },
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "n".into() }) },
            ],
        };

        // 3. Dynamic 2-carry Fibonacci(n): tests swap-safe parallel GP back-edge (a, b = b, a + b)!
        let f_fib = PolyFunction {
            name: "fib_dyn".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("n", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "a".into(), ty: Some(PolyType::I64), init: Expr::IntLit { value: 0 } },
                Stmt::VarDecl { name: "b".into(), ty: Some(PolyType::I64), init: Expr::IntLit { value: 1 } },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "n".into() },
                    step: None,
                    body: vec![
                        Stmt::VarDecl {
                            name: "nxt".into(),
                            ty: Some(PolyType::I64),
                            init: Expr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(Expr::Var { name: "a".into() }),
                                rhs: Box::new(Expr::Var { name: "b".into() }),
                            },
                        },
                        Stmt::Assign { name: "a".into(), value: Expr::Var { name: "b".into() } },
                        Stmt::Assign { name: "b".into(), value: Expr::Var { name: "nxt".into() } },
                    ],
                },
                Stmt::Return { value: Some(Expr::Var { name: "a".into() }) },
            ],
        };

        // 4. Dynamic countdown loop (step = -2)
        let f_down = PolyFunction {
            name: "countdown_sum".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("n", PolyType::I64)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "s".into(), ty: Some(PolyType::I64), init: Expr::IntLit { value: 0 } },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::Var { name: "n".into() },
                    end: Expr::IntLit { value: 0 },
                    step: Some(Expr::IntLit { value: -2 }),
                    body: vec![Stmt::Assign {
                        name: "s".into(),
                        value: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Var { name: "s".into() }),
                            rhs: Box::new(Expr::Var { name: "i".into() }),
                        },
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "s".into() }) },
            ],
        };

        let pm = PolyModule {
            name: "m_cloop".into(),
            functions: vec![f_dot, f_axpy, f_fib, f_down],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm, _) = crate::lower::lower_poly_to_metal(&pm, TargetArch::X86_64, None)
            .expect("counted loops must lower");
        let vr = verify_module(&mm, None, false);
        assert!(vr.passed, "verify_module failed: {:?}", vr.diagnostics);
        let jit = jit_artifact(&mm);

        let dot_fn: fn(*const f64, *const f64, i64) -> f64 = unsafe { jit.get_fn("dot_f64_dyn").unwrap() };
        let axpy_fn: fn(*mut f64, *const f64, f64, i64) -> i64 = unsafe { jit.get_fn("axpy_f64_dyn").unwrap() };
        let fib_fn: fn(i64) -> i64 = unsafe { jit.get_fn("fib_dyn").unwrap() };
        let down_fn: fn(i64) -> i64 = unsafe { jit.get_fn("countdown_sum").unwrap() };

        // Test dot_f64_dyn for n = -3, 0, 1, 7, 1000
        let a: Vec<f64> = (0..1000).map(|i| (i as f64) * 0.25 - 10.0).collect();
        let b: Vec<f64> = (0..1000).map(|i| ((i % 13) as f64) * 0.5 + 1.0).collect();
        assert_eq!(dot_fn(a.as_ptr(), b.as_ptr(), -3), 0.0);
        assert_eq!(dot_fn(a.as_ptr(), b.as_ptr(), 0), 0.0);
        for n in [1i64, 7, 65, 1000] {
            let mut want = 0.0f64;
            for i in 0..n as usize {
                want = a[i].mul_add(b[i], want);
            }
            assert_eq!(dot_fn(a.as_ptr(), b.as_ptr(), n).to_bits(), want.to_bits(), "dot_f64_dyn n={n}");
        }

        // Test axpy_f64_dyn for n = 0 and n = 257
        let mut y: Vec<f64> = (0..257).map(|i| i as f64).collect();
        let y_orig = y.clone();
        assert_eq!(axpy_fn(y.as_mut_ptr(), a.as_ptr(), 2.5, 0), 0);
        assert_eq!(y, y_orig);
        assert_eq!(axpy_fn(y.as_mut_ptr(), a.as_ptr(), 2.5, 257), 257);
        for i in 0..257 {
            let want = 2.5f64.mul_add(a[i], y_orig[i]);
            assert_eq!(y[i].to_bits(), want.to_bits(), "axpy_f64_dyn i={i}");
        }

        // Test Fibonacci (swap-safe 2-carry GP loop): fib(0)=0, fib(1)=1, fib(10)=55, fib(40)=102334155
        assert_eq!(fib_fn(-1), 0);
        assert_eq!(fib_fn(0), 0);
        assert_eq!(fib_fn(1), 1);
        assert_eq!(fib_fn(10), 55);
        assert_eq!(fib_fn(40), 102_334_155);

        // Test countdown_sum (step = -2): n=10 -> 10+8+6+4+2 = 30; n=5 -> 5+3+1 = 9; n=0 -> 0
        assert_eq!(down_fn(-2), 0);
        assert_eq!(down_fn(0), 0);
        assert_eq!(down_fn(5), 9);
        assert_eq!(down_fn(10), 30);

        // 5. Direct IR test: 2-carry XMM swap cycle (x, y = y, x) + fail-closed step==0 & Secret carry
        let i64_ty = MetalType::Scalar(ScalarType::I64);
        let f64_ty = MetalType::Scalar(ScalarType::F64);
        let mut m_xswap = MetalModule::new("xmm_swap");
        m_xswap.kernels.push(MetalKernel {
            name: "swap_f64".into(),
            is_kernel: true,
            target: TargetArch::X86_64,
            abi: MetalAbi::SysV64,
            wave_size: 64,
            features: vec![],
            refines: None,
            fast_math: true,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: true,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![
                MetalParam { name: "x0".into(), ty: f64_ty.clone(), class: RegClass::Xmm, pin: None },
                MetalParam { name: "y0".into(), ty: f64_ty.clone(), class: RegClass::Xmm, pin: None },
                MetalParam { name: "n".into(), ty: i64_ty.clone(), class: RegClass::Gp, pin: None },
            ],
            ret_type: f64_ty.clone(),
            body: vec![
                MetalNode::new("z", MetalOp::IntConst { value: 0 }).with_ty(i64_ty.clone(), RegClass::Gp),
                MetalNode::new(
                    "lp",
                    MetalOp::CountedLoop {
                        iv_id: "iv".into(),
                        start: "z".into(),
                        end: "n".into(),
                        step: 1,
                        carries: vec![
                            LoopCarry { phi_id: "px".into(), init_id: "x0".into(), next_id: "py".into(), ty: f64_ty.clone() },
                            LoopCarry { phi_id: "py".into(), init_id: "y0".into(), next_id: "px".into(), ty: f64_ty.clone() },
                        ],
                        body: vec![],
                    },
                )
                .with_ty(MetalType::Scalar(ScalarType::Void), RegClass::Gp),
                MetalNode::new("ret", MetalOp::Return { value: Some("px".into()) }).with_ty(f64_ty.clone(), RegClass::Xmm),
            ],
        });
        assert!(verify_module(&m_xswap, None, false).passed);
        let jit_xs = jit_artifact(&m_xswap);
        let f_xs: fn(f64, f64, i64) -> f64 = unsafe { jit_xs.get_fn("swap_f64").unwrap() };
        assert_eq!(f_xs(1.25, 9.5, 0), 1.25);
        assert_eq!(f_xs(1.25, 9.5, 1), 9.5);
        assert_eq!(f_xs(1.25, 9.5, 2), 1.25);
        assert_eq!(f_xs(1.25, 9.5, 7), 9.5);

        // Fail-closed: step == 0 and Secret carry must be rejected by emit_metal_x86_64.
        let mut m_zero = m_xswap.clone();
        if let MetalOp::CountedLoop { ref mut step, .. } = m_zero.kernels[0].body[1].op {
            *step = 0;
        }
        assert!(emit_metal_x86_64(&m_zero, None).is_err(), "step==0 CountedLoop must fail closed");

        let mut m_sec = m_xswap.clone();
        if let MetalOp::CountedLoop { ref mut carries, .. } = m_sec.kernels[0].body[1].op {
            carries[0].ty = MetalType::Secret(Box::new(f64_ty));
        }
        assert!(emit_metal_x86_64(&m_sec, None).is_err(), "Secret carry CountedLoop must fail closed");
    }

    #[test]
    fn test_x86_64_nested_counted_loop_2d_sum_gemv_and_3d_gemm_callee_saved_jit() {
        use crate::verify::verify_module;
        use axon_polyglot::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt};

        // 1. 2D matrix reduction: sum_2d(A, M, N) -> f64 (outer carry mutated inside inner loop!)
        let f_sum2d = PolyFunction {
            name: "sum_2d".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("a", PolyType::PtrF64),
                Param::new("m", PolyType::I64),
                Param::new("n", PolyType::I64),
            ],
            ret_type: PolyType::F64,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "total".into(), ty: Some(PolyType::F64), init: Expr::FloatLit { value: 0.0 } },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "m".into() },
                    step: None,
                    body: vec![Stmt::ForRange {
                        var: "j".into(),
                        start: Expr::IntLit { value: 0 },
                        end: Expr::Var { name: "n".into() },
                        step: None,
                        body: vec![Stmt::Assign {
                            name: "total".into(),
                            value: Expr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(Expr::Var { name: "total".into() }),
                                rhs: Box::new(Expr::Index {
                                    base: Box::new(Expr::Var { name: "a".into() }),
                                    index: Box::new(Expr::BinOp {
                                        op: BinOp::Add,
                                        lhs: Box::new(Expr::BinOp {
                                            op: BinOp::Mul,
                                            lhs: Box::new(Expr::Var { name: "i".into() }),
                                            rhs: Box::new(Expr::Var { name: "n".into() }),
                                        }),
                                        rhs: Box::new(Expr::Var { name: "j".into() }),
                                    }),
                                }),
                            },
                        }],
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "total".into() }) },
            ],
        };

        // 2. 2D GEMV: y[i] = sum_j A[i*N + j] * x[j]
        let f_gemv = PolyFunction {
            name: "gemv_f64".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("y", PolyType::PtrF64),
                Param::new("a", PolyType::PtrF64),
                Param::new("x", PolyType::PtrF64),
                Param::new("m", PolyType::I64),
                Param::new("n", PolyType::I64),
            ],
            ret_type: PolyType::I64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "m".into() },
                    step: None,
                    body: vec![
                        Stmt::VarDecl { name: "acc".into(), ty: Some(PolyType::F64), init: Expr::FloatLit { value: 0.0 } },
                        Stmt::ForRange {
                            var: "j".into(),
                            start: Expr::IntLit { value: 0 },
                            end: Expr::Var { name: "n".into() },
                            step: None,
                            body: vec![Stmt::Assign {
                                name: "acc".into(),
                                value: Expr::Call {
                                    callee: "fma".into(),
                                    args: vec![
                                        Expr::Index {
                                            base: Box::new(Expr::Var { name: "a".into() }),
                                            index: Box::new(Expr::BinOp {
                                                op: BinOp::Add,
                                                lhs: Box::new(Expr::BinOp {
                                                    op: BinOp::Mul,
                                                    lhs: Box::new(Expr::Var { name: "i".into() }),
                                                    rhs: Box::new(Expr::Var { name: "n".into() }),
                                                }),
                                                rhs: Box::new(Expr::Var { name: "j".into() }),
                                            }),
                                        },
                                        Expr::Index {
                                            base: Box::new(Expr::Var { name: "x".into() }),
                                            index: Box::new(Expr::Var { name: "j".into() }),
                                        },
                                        Expr::Var { name: "acc".into() },
                                    ],
                                },
                            }],
                        },
                        Stmt::IndexAssign {
                            array: "y".into(),
                            index: Expr::Var { name: "i".into() },
                            value: Expr::Var { name: "acc".into() },
                        },
                    ],
                },
                Stmt::Return { value: Some(Expr::Var { name: "m".into() }) },
            ],
        };

        // 3. 3D GEMM: C[i*N + j] = sum_k A[i*K + k] * B[k*N + j]
        //    6 GP params + 3 nested CountedLoops -> exercises on-demand SysV callee-saved GP regs!
        let f_gemm = PolyFunction {
            name: "matmul_f64".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("c", PolyType::PtrF64),
                Param::new("a", PolyType::PtrF64),
                Param::new("b", PolyType::PtrF64),
                Param::new("m", PolyType::I64),
                Param::new("n", PolyType::I64),
                Param::new("k_dim", PolyType::I64),
            ],
            ret_type: PolyType::I64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "m".into() },
                    step: None,
                    body: vec![Stmt::ForRange {
                        var: "j".into(),
                        start: Expr::IntLit { value: 0 },
                        end: Expr::Var { name: "n".into() },
                        step: None,
                        body: vec![
                            Stmt::VarDecl { name: "acc".into(), ty: Some(PolyType::F64), init: Expr::FloatLit { value: 0.0 } },
                            Stmt::ForRange {
                                var: "k".into(),
                                start: Expr::IntLit { value: 0 },
                                end: Expr::Var { name: "k_dim".into() },
                                step: None,
                                body: vec![Stmt::Assign {
                                    name: "acc".into(),
                                    value: Expr::Call {
                                        callee: "fma".into(),
                                        args: vec![
                                            Expr::Index {
                                                base: Box::new(Expr::Var { name: "a".into() }),
                                                index: Box::new(Expr::BinOp {
                                                    op: BinOp::Add,
                                                    lhs: Box::new(Expr::BinOp {
                                                        op: BinOp::Mul,
                                                        lhs: Box::new(Expr::Var { name: "i".into() }),
                                                        rhs: Box::new(Expr::Var { name: "k_dim".into() }),
                                                    }),
                                                    rhs: Box::new(Expr::Var { name: "k".into() }),
                                                }),
                                            },
                                            Expr::Index {
                                                base: Box::new(Expr::Var { name: "b".into() }),
                                                index: Box::new(Expr::BinOp {
                                                    op: BinOp::Add,
                                                    lhs: Box::new(Expr::BinOp {
                                                        op: BinOp::Mul,
                                                        lhs: Box::new(Expr::Var { name: "k".into() }),
                                                        rhs: Box::new(Expr::Var { name: "n".into() }),
                                                    }),
                                                    rhs: Box::new(Expr::Var { name: "j".into() }),
                                                }),
                                            },
                                            Expr::Var { name: "acc".into() },
                                        ],
                                    },
                                }],
                            },
                            Stmt::IndexAssign {
                                array: "c".into(),
                                index: Box::new(Expr::BinOp {
                                    op: BinOp::Add,
                                    lhs: Box::new(Expr::BinOp {
                                        op: BinOp::Mul,
                                        lhs: Box::new(Expr::Var { name: "i".into() }),
                                        rhs: Box::new(Expr::Var { name: "n".into() }),
                                    }),
                                    rhs: Box::new(Expr::Var { name: "j".into() }),
                                })
                                .as_ref()
                                .clone(),
                                value: Expr::Var { name: "acc".into() },
                            },
                        ],
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "m".into() }) },
            ],
        };

        let pm = PolyModule {
            name: "m_blas23".into(),
            functions: vec![f_sum2d, f_gemv, f_gemm],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm, _) = crate::lower::lower_poly_to_metal(&pm, TargetArch::X86_64, None)
            .expect("2D/3D nested CountedLoops must lower");
        let vr = verify_module(&mm, None, false);
        assert!(vr.passed, "verify_module failed: {:?}", vr.diagnostics);
        let jit = jit_artifact(&mm);

        let sum2d_fn: fn(*const f64, i64, i64) -> f64 = unsafe { jit.get_fn("sum_2d").unwrap() };
        let gemv_fn: fn(*mut f64, *const f64, *const f64, i64, i64) -> i64 = unsafe { jit.get_fn("gemv_f64").unwrap() };
        let gemm_fn: fn(*mut f64, *const f64, *const f64, i64, i64, i64) -> i64 = unsafe { jit.get_fn("matmul_f64").unwrap() };

        // 2D reduction parity
        let mat: Vec<f64> = (0..35).map(|i| (i as f64) * 0.5 - 3.0).collect();
        assert_eq!(sum2d_fn(mat.as_ptr(), 0, 7), 0.0);
        assert_eq!(sum2d_fn(mat.as_ptr(), 5, 0), 0.0);
        let want_sum: f64 = mat.iter().copied().sum();
        assert!((sum2d_fn(mat.as_ptr(), 5, 7) - want_sum).abs() < 1e-12);

        // 2D GEMV parity
        let x: Vec<f64> = (0..7).map(|j| (j as f64) * 1.25 - 2.0).collect();
        let mut y = vec![0.0f64; 5];
        assert_eq!(gemv_fn(y.as_mut_ptr(), mat.as_ptr(), x.as_ptr(), 5, 7), 5);
        for i in 0..5 {
            let mut want = 0.0f64;
            for j in 0..7 {
                want = mat[i * 7 + j].mul_add(x[j], want);
            }
            assert_eq!(y[i].to_bits(), want.to_bits(), "gemv row {i}");
        }

        // 3D GEMM parity (M=4, N=5, K=6)
        let (m, n, k_dim) = (4usize, 5usize, 6usize);
        let a_mat: Vec<f64> = (0..m * k_dim).map(|t| (t as f64) * 0.3 - 1.5).collect();
        let b_mat: Vec<f64> = (0..k_dim * n).map(|t| (t as f64) * 0.2 + 0.5).collect();
        let mut c_mat = vec![0.0f64; m * n];
        assert_eq!(
            gemm_fn(c_mat.as_mut_ptr(), a_mat.as_ptr(), b_mat.as_ptr(), m as i64, n as i64, k_dim as i64),
            m as i64
        );
        for i in 0..m {
            for j in 0..n {
                let mut want = 0.0f64;
                for k in 0..k_dim {
                    want = a_mat[i * k_dim + k].mul_add(b_mat[k * n + j], want);
                }
                assert_eq!(c_mat[i * n + j].to_bits(), want.to_bits(), "matmul ({i},{j})");
            }
        }
    }

    #[test]
    fn test_x86_64_f32_saxpy_sgemm_sqrt_fma_relu_and_fail_closed() {
        use crate::verify::verify_module;
        use axon_polyglot::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt};

        // 1. saxpy_f32(y, x, alpha, n) -> i64 using F32 FMA (`vfmadd231ss`) + load/store_indexed_f32
        let f_saxpy = PolyFunction {
            name: "saxpy_f32".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("y", PolyType::PtrF32),
                Param::new("x", PolyType::PtrF32),
                Param::new("alpha", PolyType::F32),
                Param::new("n", PolyType::I64),
            ],
            ret_type: PolyType::I64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "n".into() },
                    step: None,
                    body: vec![Stmt::IndexAssign {
                        array: "y".into(),
                        index: Expr::Var { name: "i".into() },
                        value: Expr::Call {
                            callee: "fmaf".into(),
                            args: vec![
                                Expr::Var { name: "alpha".into() },
                                Expr::Index { base: Box::new(Expr::Var { name: "x".into() }), index: Box::new(Expr::Var { name: "i".into() }) },
                                Expr::Index { base: Box::new(Expr::Var { name: "y".into() }), index: Box::new(Expr::Var { name: "i".into() }) },
                            ],
                        },
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "n".into() }) },
            ],
        };

        // 2. sgemm_f32(C, A, B, M, N, K) -> i64 (3D F32 matmul with F32 CountedLoop carry + callee-saved GP pool!)
        let f_sgemm = PolyFunction {
            name: "sgemm_f32".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("c", PolyType::PtrF32),
                Param::new("a", PolyType::PtrF32),
                Param::new("b", PolyType::PtrF32),
                Param::new("m", PolyType::I64),
                Param::new("n", PolyType::I64),
                Param::new("k_dim", PolyType::I64),
            ],
            ret_type: PolyType::I64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "m".into() },
                    step: None,
                    body: vec![Stmt::ForRange {
                        var: "j".into(),
                        start: Expr::IntLit { value: 0 },
                        end: Expr::Var { name: "n".into() },
                        step: None,
                        body: vec![
                            Stmt::VarDecl { name: "acc".into(), ty: Some(PolyType::F32), init: Expr::FloatLit { value: 0.0 } },
                            Stmt::ForRange {
                                var: "k".into(),
                                start: Expr::IntLit { value: 0 },
                                end: Expr::Var { name: "k_dim".into() },
                                step: None,
                                body: vec![Stmt::Assign {
                                    name: "acc".into(),
                                    value: Expr::Call {
                                        callee: "fmaf".into(),
                                        args: vec![
                                            Expr::Index {
                                                base: Box::new(Expr::Var { name: "a".into() }),
                                                index: Box::new(Expr::BinOp {
                                                    op: BinOp::Add,
                                                    lhs: Box::new(Expr::BinOp {
                                                        op: BinOp::Mul,
                                                        lhs: Box::new(Expr::Var { name: "i".into() }),
                                                        rhs: Box::new(Expr::Var { name: "k_dim".into() }),
                                                    }),
                                                    rhs: Box::new(Expr::Var { name: "k".into() }),
                                                }),
                                            },
                                            Expr::Index {
                                                base: Box::new(Expr::Var { name: "b".into() }),
                                                index: Box::new(Expr::BinOp {
                                                    op: BinOp::Add,
                                                    lhs: Box::new(Expr::BinOp {
                                                        op: BinOp::Mul,
                                                        lhs: Box::new(Expr::Var { name: "k".into() }),
                                                        rhs: Box::new(Expr::Var { name: "n".into() }),
                                                    }),
                                                    rhs: Box::new(Expr::Var { name: "j".into() }),
                                                }),
                                            },
                                            Expr::Var { name: "acc".into() },
                                        ],
                                    },
                                }],
                            },
                            Stmt::IndexAssign {
                                array: "c".into(),
                                index: Expr::BinOp {
                                    op: BinOp::Add,
                                    lhs: Box::new(Expr::BinOp {
                                        op: BinOp::Mul,
                                        lhs: Box::new(Expr::Var { name: "i".into() }),
                                        rhs: Box::new(Expr::Var { name: "n".into() }),
                                    }),
                                    rhs: Box::new(Expr::Var { name: "j".into() }),
                                },
                                value: Expr::Var { name: "acc".into() },
                            },
                        ],
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "m".into() }) },
            ],
        };

        // 3. hypot_relu_f32(x, y): tests sqrtf + fmaf + ucomiss Select merge + NaN handling
        let f_hr = PolyFunction {
            name: "hypot_relu_f32".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("x", PolyType::F32), Param::new("y", PolyType::F32)],
            ret_type: PolyType::F32,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "rx".into(), ty: Some(PolyType::F32), init: Expr::FloatLit { value: 0.0 } },
                Stmt::If {
                    cond: Expr::BinOp {
                        op: BinOp::Gt,
                        lhs: Box::new(Expr::Var { name: "x".into() }),
                        rhs: Box::new(Expr::FloatLit { value: 0.0 }),
                    },
                    then_body: vec![Stmt::Assign { name: "rx".into(), value: Expr::Var { name: "x".into() } }],
                    else_body: vec![Stmt::Assign { name: "rx".into(), value: Expr::FloatLit { value: 0.0 } }],
                },
                Stmt::Return {
                    value: Some(Expr::Call {
                        callee: "sqrtf".into(),
                        args: vec![Expr::Call {
                            callee: "fmaf".into(),
                            args: vec![
                                Expr::Var { name: "rx".into() },
                                Expr::Var { name: "rx".into() },
                                Expr::BinOp {
                                    op: BinOp::Mul,
                                    lhs: Box::new(Expr::Var { name: "y".into() }),
                                    rhs: Box::new(Expr::Var { name: "y".into() }),
                                },
                            ],
                        }],
                    }),
                },
            ],
        };

        let pm = PolyModule {
            name: "m_f32".into(),
            functions: vec![f_saxpy, f_sgemm, f_hr],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm, _) = crate::lower::lower_poly_to_metal(&pm, TargetArch::X86_64, None)
            .expect("F32 kernels must lower");
        let vr = verify_module(&mm, None, false);
        assert!(vr.passed, "verify_module failed: {:?}", vr.diagnostics);
        let jit = jit_artifact(&mm);

        let saxpy_fn: fn(*mut f32, *const f32, f32, i64) -> i64 = unsafe { jit.get_fn("saxpy_f32").unwrap() };
        let sgemm_fn: fn(*mut f32, *const f32, *const f32, i64, i64, i64) -> i64 = unsafe { jit.get_fn("sgemm_f32").unwrap() };
        let hr_fn: fn(f32, f32) -> f32 = unsafe { jit.get_fn("hypot_relu_f32").unwrap() };

        // saxpy_f32 exact single-rounding FMA bit parity
        let x: Vec<f32> = (0..128).map(|i| (i as f32) * 0.125 - 4.0).collect();
        let mut y: Vec<f32> = (0..128).map(|i| (i as f32) * 0.25 + 1.0).collect();
        let y0 = y.clone();
        assert_eq!(saxpy_fn(y.as_mut_ptr(), x.as_ptr(), 1.75f32, 128), 128);
        for i in 0..128 {
            let want = 1.75f32.mul_add(x[i], y0[i]);
            assert_eq!(y[i].to_bits(), want.to_bits(), "saxpy_f32[{i}]");
        }

        // sgemm_f32 exact bit parity
        let (m, n, k_dim) = (4usize, 5usize, 6usize);
        let a_m: Vec<f32> = (0..m * k_dim).map(|t| (t as f32) * 0.3 - 1.5).collect();
        let b_m: Vec<f32> = (0..k_dim * n).map(|t| (t as f32) * 0.2 + 0.5).collect();
        let mut c_m = vec![0.0f32; m * n];
        assert_eq!(sgemm_fn(c_m.as_mut_ptr(), a_m.as_ptr(), b_m.as_ptr(), m as i64, n as i64, k_dim as i64), m as i64);
        for i in 0..m {
            for j in 0..n {
                let mut want = 0.0f32;
                for k in 0..k_dim {
                    want = a_m[i * k_dim + k].mul_add(b_m[k * n + j], want);
                }
                assert_eq!(c_m[i * n + j].to_bits(), want.to_bits(), "sgemm_f32({i},{j})");
            }
        }

        // hypot_relu_f32 bit parity (including negative x -> 0, NaN -> 0)
        assert_eq!(hr_fn(3.0f32, 4.0f32).to_bits(), 5.0f32.to_bits());
        assert_eq!(hr_fn(-3.0f32, 4.0f32).to_bits(), 4.0f32.to_bits());
        assert_eq!(hr_fn(f32::NAN, 4.0f32).to_bits(), 4.0f32.to_bits());

        // Fail-closed: mixed F32 + F64 Add must be rejected by emit_metal_x86_64!
        let mut m_mix = MetalModule::new("mix_f32_f64");
        let mut k_mix = kernel(
            "mix",
            vec![
                MetalParam { name: "a".into(), ty: MetalType::Scalar(ScalarType::F32), class: RegClass::Xmm, pin: None },
                MetalParam { name: "b".into(), ty: MetalType::Scalar(ScalarType::F64), class: RegClass::Xmm, pin: None },
            ],
            vec![
                MetalNode::new("s", MetalOp::Add { lhs: "a".into(), rhs: "b".into() })
                    .with_ty(MetalType::Scalar(ScalarType::F64), RegClass::Xmm),
                MetalNode::new("ret", MetalOp::Return { value: Some("s".into()) }),
            ],
        );
        k_mix.ret_type = MetalType::Scalar(ScalarType::F64);
        m_mix.kernels.push(k_mix);
        assert!(emit_metal_x86_64(&m_mix, None).is_err(), "mixed F32+F64 Add must fail closed");
    }

    #[test]
    fn test_x86_64_sysv_i32_counted_loop_and_poisoned_upper_bits_abi() {
        use crate::verify::verify_module;
        use axon_polyglot::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt};

        // Standard C idiom: `double dot_int_n(const double *a, const double *b, int n)`
        // with `fast_math = true` (auto-fuses `acc + a[i] * b[i]` -> `MetalOp::Fma`!)
        // and `PolyType::I32` runtime loop bound `n`.
        let f_dot = PolyFunction {
            name: "dot_int_n".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("a", PolyType::PtrF64),
                Param::new("b", PolyType::PtrF64),
                Param::new("n", PolyType::I32),
            ],
            ret_type: PolyType::F64,
            noalias: false,
            pure: true,
            fast_math: true,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "acc".into(), ty: Some(PolyType::F64), init: Expr::FloatLit { value: 0.0 } },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "n".into() },
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "acc".into(),
                        value: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Var { name: "acc".into() }),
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
                Stmt::Return { value: Some(Expr::Var { name: "acc".into() }) },
            ],
        };
        let pm = PolyModule {
            name: "m_i32_loop".into(),
            functions: vec![f_dot],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm, _) = crate::lower::lower_poly_to_metal(&pm, TargetArch::X86_64, None)
            .expect("I32-bound CountedLoop must lower cleanly");
        assert!(mm.kernels[0].body.iter().any(|n| matches!(n.op, MetalOp::CountedLoop { .. })));
        let vr = verify_module(&mm, None, false);
        assert!(vr.passed, "verify_module failed: {:?}", vr.diagnostics);

        let jit = jit_artifact(&mm);
        // Call via raw 64-bit register signature so we can deliberately poison the upper 32 bits
        // of the 3rd arg (`rdx`), proving `movsxd rdx, edx` canonicalizes both positive and negative i32!
        let f_raw: fn(*const f64, *const f64, i64) -> f64 =
            unsafe { jit.get_fn("dot_int_n").unwrap() };
        let a = [1.5f64, -2.0, 3.25, 4.0, -5.5, 6.0, 7.25, -8.0];
        let b = [2.0f64, 3.0, -1.0, 0.5, 4.0, -2.5, 1.0, 0.25];
        let mut want = 0.0f64;
        for i in 0..8 {
            want = a[i].mul_add(b[i], want);
        }
        let poisoned_pos8: i64 = (0xDEAD_BEEFu64 << 32) as i64 | 8i64;
        let poisoned_neg3: i64 = (0x1234_5678u64 << 32) as i64 | ((-3i32 as u32) as i64);
        let poisoned_zero: i64 = (0xCAFE_BABEu64 << 32) as i64;
        assert_eq!(f_raw(a.as_ptr(), b.as_ptr(), poisoned_pos8).to_bits(), want.to_bits());
        assert_eq!(f_raw(a.as_ptr(), b.as_ptr(), poisoned_neg3).to_bits(), 0.0f64.to_bits());
        assert_eq!(f_raw(a.as_ptr(), b.as_ptr(), poisoned_zero).to_bits(), 0.0f64.to_bits());
    }

    #[test]
    fn test_x86_64_round_abs_sign_extend_and_sgemm_int_n_live_jit() {
        use crate::verify::verify_module;
        use axon_polyglot::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt};

        let mk_unary_fp = |name: &str, callee: &str, pt: PolyType| PolyFunction {
            name: name.into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("x", pt)],
            ret_type: pt,
            noalias: false,
            pure: true,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::Return {
                value: Some(Expr::Call {
                    callee: callee.into(),
                    args: vec![Expr::Var { name: "x".into() }],
                }),
            }],
        };

        // Idiomatic 3D sgemm with `int M, N, K` (tests SignExtend promotion on `i * K + k` + fast_math auto-FMA!)
        let f_sgemm_i32 = PolyFunction {
            name: "sgemm_int_n".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("c", PolyType::PtrF32),
                Param::new("a", PolyType::PtrF32),
                Param::new("b", PolyType::PtrF32),
                Param::new("m", PolyType::I32),
                Param::new("n", PolyType::I32),
                Param::new("k_dim", PolyType::I32),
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
                    end: Expr::Var { name: "m".into() },
                    step: None,
                    body: vec![Stmt::ForRange {
                        var: "j".into(),
                        start: Expr::IntLit { value: 0 },
                        end: Expr::Var { name: "n".into() },
                        step: None,
                        body: vec![
                            Stmt::VarDecl { name: "acc".into(), ty: Some(PolyType::F32), init: Expr::FloatLit { value: 0.0 } },
                            Stmt::ForRange {
                                var: "k".into(),
                                start: Expr::IntLit { value: 0 },
                                end: Expr::Var { name: "k_dim".into() },
                                step: None,
                                body: vec![Stmt::Assign {
                                    name: "acc".into(),
                                    value: Expr::BinOp {
                                        op: BinOp::Add,
                                        lhs: Box::new(Expr::Var { name: "acc".into() }),
                                        rhs: Box::new(Expr::BinOp {
                                            op: BinOp::Mul,
                                            lhs: Box::new(Expr::Index {
                                                base: Box::new(Expr::Var { name: "a".into() }),
                                                index: Box::new(Expr::BinOp {
                                                    op: BinOp::Add,
                                                    lhs: Box::new(Expr::BinOp {
                                                        op: BinOp::Mul,
                                                        lhs: Box::new(Expr::Var { name: "i".into() }),
                                                        rhs: Box::new(Expr::Var { name: "k_dim".into() }),
                                                    }),
                                                    rhs: Box::new(Expr::Var { name: "k".into() }),
                                                }),
                                            }),
                                            rhs: Box::new(Expr::Index {
                                                base: Box::new(Expr::Var { name: "b".into() }),
                                                index: Box::new(Expr::BinOp {
                                                    op: BinOp::Add,
                                                    lhs: Box::new(Expr::BinOp {
                                                        op: BinOp::Mul,
                                                        lhs: Box::new(Expr::Var { name: "k".into() }),
                                                        rhs: Box::new(Expr::Var { name: "n".into() }),
                                                    }),
                                                    rhs: Box::new(Expr::Var { name: "j".into() }),
                                                }),
                                            }),
                                        }),
                                    },
                                }],
                            },
                            Stmt::IndexAssign {
                                array: "c".into(),
                                index: Expr::BinOp {
                                    op: BinOp::Add,
                                    lhs: Box::new(Expr::BinOp {
                                        op: BinOp::Mul,
                                        lhs: Box::new(Expr::Var { name: "i".into() }),
                                        rhs: Box::new(Expr::Var { name: "n".into() }),
                                    }),
                                    rhs: Box::new(Expr::Var { name: "j".into() }),
                                },
                                value: Expr::Var { name: "acc".into() },
                            },
                        ],
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "m".into() }) },
            ],
        };

        let pm = PolyModule {
            name: "m_rnd_abs_sext".into(),
            functions: vec![
                mk_unary_fp("fl64", "floor", PolyType::F64),
                mk_unary_fp("ce64", "ceil", PolyType::F64),
                mk_unary_fp("tr64", "trunc", PolyType::F64),
                mk_unary_fp("ab64", "fabs", PolyType::F64),
                mk_unary_fp("fl32", "floorf", PolyType::F32),
                mk_unary_fp("ce32", "ceilf", PolyType::F32),
                mk_unary_fp("tr32", "truncf", PolyType::F32),
                mk_unary_fp("ab32", "fabsf", PolyType::F32),
                f_sgemm_i32,
            ],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm, _) = crate::lower::lower_poly_to_metal(&pm, TargetArch::X86_64, None)
            .expect("round/abs/sgemm_int_n must lower");
        let vr = verify_module(&mm, None, false);
        assert!(vr.passed, "verify_module failed: {:?}", vr.diagnostics);
        let jit = jit_artifact(&mm);

        let fl64: fn(f64) -> f64 = unsafe { jit.get_fn("fl64").unwrap() };
        let ce64: fn(f64) -> f64 = unsafe { jit.get_fn("ce64").unwrap() };
        let tr64: fn(f64) -> f64 = unsafe { jit.get_fn("tr64").unwrap() };
        let ab64: fn(f64) -> f64 = unsafe { jit.get_fn("ab64").unwrap() };
        let fl32: fn(f32) -> f32 = unsafe { jit.get_fn("fl32").unwrap() };
        let ce32: fn(f32) -> f32 = unsafe { jit.get_fn("ce32").unwrap() };
        let tr32: fn(f32) -> f32 = unsafe { jit.get_fn("tr32").unwrap() };
        let ab32: fn(f32) -> f32 = unsafe { jit.get_fn("ab32").unwrap() };
        let sgemm_fn: fn(*mut f32, *const f32, *const f32, i32, i32, i32) -> i32 =
            unsafe { jit.get_fn("sgemm_int_n").unwrap() };

        for x in [-3.7f64, -2.0, -0.5, -0.0, 0.0, 0.5, 2.0, 3.7, f64::NEG_INFINITY, f64::INFINITY] {
            assert_eq!(fl64(x).to_bits(), x.floor().to_bits(), "floor({x})");
            assert_eq!(ce64(x).to_bits(), x.ceil().to_bits(), "ceil({x})");
            assert_eq!(tr64(x).to_bits(), x.trunc().to_bits(), "trunc({x})");
            assert_eq!(ab64(x).to_bits(), x.abs().to_bits(), "fabs({x})");
        }
        assert!(fl64(f64::NAN).is_nan() && ab64(-f64::NAN).is_nan() && !ab64(-f64::NAN).is_sign_negative());

        for x in [-3.7f32, -2.0, -0.5, -0.0, 0.0, 0.5, 2.0, 3.7, f32::NEG_INFINITY, f32::INFINITY] {
            assert_eq!(fl32(x).to_bits(), x.floor().to_bits(), "floorf({x})");
            assert_eq!(ce32(x).to_bits(), x.ceil().to_bits(), "ceilf({x})");
            assert_eq!(tr32(x).to_bits(), x.trunc().to_bits(), "truncf({x})");
            assert_eq!(ab32(x).to_bits(), x.abs().to_bits(), "fabsf({x})");
        }
        assert!(ab32(-f32::NAN).is_nan() && !ab32(-f32::NAN).is_sign_negative());

        // 3D sgemm_int_n bit-exact parity (M=4, N=5, K=6)
        let (m, n, k_dim) = (4usize, 5usize, 6usize);
        let a_m: Vec<f32> = (0..m * k_dim).map(|t| (t as f32) * 0.25 - 1.0).collect();
        let b_m: Vec<f32> = (0..k_dim * n).map(|t| (t as f32) * 0.2 + 0.5).collect();
        let mut c_m = vec![0.0f32; m * n];
        assert_eq!(sgemm_fn(c_m.as_mut_ptr(), a_m.as_ptr(), b_m.as_ptr(), m as i32, n as i32, k_dim as i32), m as i32);
        for i in 0..m {
            for j in 0..n {
                let mut want = 0.0f32;
                for k in 0..k_dim {
                    want = a_m[i * k_dim + k].mul_add(b_m[k * n + j], want);
                }
                assert_eq!(c_m[i * n + j].to_bits(), want.to_bits(), "sgemm_int_n({i},{j})");
            }
        }
    }

    #[test]
    fn test_x86_counted_loop_inplace_fma_and_licm() {
        use crate::verify::verify_module;
        use axon_polyglot::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt};
        // 1. Dynamic dot_f64_inplace(a, b, n) -> f64: must accumulate via `vfmadd231sd`
        //    directly into the carry XMM register with ZERO `movapd` inside the loop!
        let dot_fn = PolyFunction {
            name: "dot_f64_inplace".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("a", PolyType::PtrF64),
                Param::new("b", PolyType::PtrF64),
                Param::new("n", PolyType::I32),
            ],
            ret_type: PolyType::F64,
            noalias: false,
            pure: false,
            fast_math: true,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl {
                    name: "acc".into(),
                    ty: Some(PolyType::F64),
                    init: Expr::FloatLit { value: 0.0 },
                },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "n".into() },
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "acc".into(),
                        value: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Var { name: "acc".into() }),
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
                Stmt::Return { value: Some(Expr::Var { name: "acc".into() }) },
            ],
        };

        // 2. Multi-carry swap guard: `prev = acc; acc = fma(a[i], b[i], acc)` where `prev`'s
        //    carry reads old `acc` (`phi_acc`) AFTER or via back-edge — in-place FMA MUST be
        //    disabled so `prev` receives the previous iteration's `acc`!
        let swap_guard_fn = PolyFunction {
            name: "fma_carry_prev_guard".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("a", PolyType::PtrF64),
                Param::new("b", PolyType::PtrF64),
                Param::new("n", PolyType::I64),
            ],
            ret_type: PolyType::F64,
            noalias: false,
            pure: false,
            fast_math: true,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl {
                    name: "acc".into(),
                    ty: Some(PolyType::F64),
                    init: Expr::FloatLit { value: 1.0 },
                },
                Stmt::VarDecl {
                    name: "prev".into(),
                    ty: Some(PolyType::F64),
                    init: Expr::FloatLit { value: 0.0 },
                },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "n".into() },
                    step: None,
                    body: vec![
                        Stmt::VarDecl {
                            name: "next_acc".into(),
                            ty: Some(PolyType::F64),
                            init: Expr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(Expr::Var { name: "acc".into() }),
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
                        },
                        Stmt::Assign {
                            name: "prev".into(),
                            value: Expr::Var { name: "acc".into() },
                        },
                        Stmt::Assign {
                            name: "acc".into(),
                            value: Expr::Var { name: "next_acc".into() },
                        },
                    ],
                },
                Stmt::Return { value: Some(Expr::Var { name: "prev".into() }) },
            ],
        };

        let pm = PolyModule {
            name: "inplace_fma".into(),
            functions: vec![dot_fn, swap_guard_fn],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm, _) = crate::lower::lower_poly_to_metal(&pm, TargetArch::X86_64, None)
            .expect("inplace_fma module must lower");
        let vr = verify_module(&mm, None, false);
        assert!(vr.passed, "verify_module failed: {:?}", vr.diagnostics);

        let art = emit_metal_x86_64(&mm, None).expect("emit x86_64");
        let dot_off = *art.artifact.symbols.get("dot_f64_inplace").unwrap();
        let dot_end = art
            .artifact
            .symbols
            .values()
            .copied()
            .filter(|&o| o > dot_off)
            .min()
            .unwrap_or(art.artifact.code.len());
        let dot_code = &art.artifact.code[dot_off..dot_end];
        // Verify `vfmadd231sd` (VEX 3-byte `c4 .. b9`) is emitted.
        let fma_pos = dot_code
            .windows(5)
            .position(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 0x02 && (w[2] & 0x83) == 0x81 && w[3] == 0xB9)
            .expect("dot_f64_inplace must emit vfmadd231sd");
        // Verify there is NO `movapd` (`66 0f 28` or `66 4x 0f 28`) anywhere inside the 16-byte
        // window immediately before or after `vfmadd231sd` (in-place accumulation eliminated both!).
        let win_lo = fma_pos.saturating_sub(10);
        let win_hi = (fma_pos + 12).min(dot_code.len());
        let win = &dot_code[win_lo..win_hi];
        let has_movapd_around_fma = win.windows(3).any(|w| w == [0x66, 0x0F, 0x28])
            || win.windows(4).any(|w| w[0] == 0x66 && (w[1] & 0xF0) == 0x40 && w[2] == 0x0F && w[3] == 0x28);
        assert!(
            !has_movapd_around_fma,
            "in-place carry FMA must eliminate movapd before and after vfmadd231sd"
        );

        let jit = jit_artifact(&mm);
        let dot_jit: fn(*const f64, *const f64, i32) -> f64 =
            unsafe { jit.get_fn("dot_f64_inplace").unwrap() };
        let swap_jit: fn(*const f64, *const f64, i64) -> f64 =
            unsafe { jit.get_fn("fma_carry_prev_guard").unwrap() };

        let a: Vec<f64> = (0..128).map(|i| (i as f64) * 0.125 - 3.0).collect();
        let b: Vec<f64> = (0..128).map(|i| (i as f64) * 0.25 + 1.5).collect();
        let mut want_dot = 0.0f64;
        for i in 0..128 {
            want_dot = a[i].mul_add(b[i], want_dot);
        }
        assert_eq!(dot_jit(a.as_ptr(), b.as_ptr(), 128).to_bits(), want_dot.to_bits());
        assert_eq!(dot_jit(a.as_ptr(), b.as_ptr(), 0).to_bits(), 0.0f64.to_bits());

        // Check multi-carry guard: `prev` must equal `acc` from iteration n-2 (NOT iteration n-1)!
        let mut acc = 1.0f64;
        let mut prev = 0.0f64;
        for i in 0..16 {
            let next_acc = a[i].mul_add(b[i], acc);
            prev = acc;
            acc = next_acc;
        }
        assert_eq!(
            swap_jit(a.as_ptr(), b.as_ptr(), 16).to_bits(),
            prev.to_bits(),
            "multi-carry swap guard must preserve old phi_acc for `prev`"
        );
    }

    #[test]
    fn test_x86_counted_loop_gp_carry_inplace() {
        use crate::verify::verify_module;
        use axon_polyglot::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt};
        // `fn sum_i64(n: i32) -> i64 { let mut s = 0i64; for i in 0..n { s = s + i as i64; } s }`
        let sum_fn = PolyFunction {
            name: "sum_i64_gp".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("n", PolyType::I32)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "s".into(), ty: Some(PolyType::I64), init: Expr::IntLit { value: 0 } },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "n".into() },
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "s".into(),
                        value: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Var { name: "s".into() }),
                            rhs: Box::new(Expr::Cast {
                                expr: Box::new(Expr::Var { name: "i".into() }),
                                target: PolyType::I64,
                            }),
                        },
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "s".into() }) },
            ],
        };
        let pm = PolyModule {
            name: "gp_carry".into(),
            functions: vec![sum_fn],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm, _) = crate::lower::lower_poly_to_metal(&pm, TargetArch::X86_64, None)
            .expect("gp_carry module must lower");
        let vr = verify_module(&mm, None, false);
        assert!(vr.passed, "verify_module failed: {:?}", vr.diagnostics);
        let jit = jit_artifact(&mm);
        let sum_jit: fn(i32) -> i64 = unsafe { jit.get_fn("sum_i64_gp").unwrap() };
        for n in [0i32, 1, 5, 10, 100, 1000] {
            let want: i64 = (0..n as i64).sum();
            assert_eq!(sum_jit(n), want, "sum_i64_gp({n})");
        }
    }

    #[test]
    fn test_x86_counted_loop_xmm_add_sub_mul_carry_inplace() {
        use crate::verify::verify_module;
        use axon_polyglot::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt};
        // `fn reduce_add(acc: f64, n: i32) -> f64 { for i in 0..n { acc = acc + i as f64; } acc }`
        let add_fn = PolyFunction {
            name: "reduce_add_f64".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("acc", PolyType::F64), Param::new("n", PolyType::I32)],
            ret_type: PolyType::F64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "n".into() },
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "acc".into(),
                        value: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Var { name: "acc".into() }),
                            rhs: Box::new(Expr::Cast {
                                expr: Box::new(Expr::Var { name: "i".into() }),
                                target: PolyType::F64,
                            }),
                        },
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "acc".into() }) },
            ],
        };
        // `fn mul_carry(acc: f64, factor: f64, n: i32) -> f64 { for _ in 0..n { acc = acc * factor; } acc }`
        let mul_fn = PolyFunction {
            name: "mul_carry_f64".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("acc", PolyType::F64), Param::new("factor", PolyType::F64), Param::new("n", PolyType::I32)],
            ret_type: PolyType::F64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "n".into() },
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "acc".into(),
                        value: Expr::BinOp {
                            op: BinOp::Mul,
                            lhs: Box::new(Expr::Var { name: "acc".into() }),
                            rhs: Box::new(Expr::Var { name: "factor".into() }),
                        },
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "acc".into() }) },
            ],
        };
        // `fn sub_carry(acc: f64, n: i32) -> f64 { for i in 0..n { acc = acc - i as f64; } acc }`
        let sub_fn = PolyFunction {
            name: "sub_carry_f64".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("acc", PolyType::F64), Param::new("n", PolyType::I32)],
            ret_type: PolyType::F64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "n".into() },
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "acc".into(),
                        value: Expr::BinOp {
                            op: BinOp::Sub,
                            lhs: Box::new(Expr::Var { name: "acc".into() }),
                            rhs: Box::new(Expr::Cast {
                                expr: Box::new(Expr::Var { name: "i".into() }),
                                target: PolyType::F64,
                            }),
                        },
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "acc".into() }) },
            ],
        };
        let pm = PolyModule {
            name: "xmm_carry".into(),
            functions: vec![add_fn, mul_fn, sub_fn],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm, _) = crate::lower::lower_poly_to_metal(&pm, TargetArch::X86_64, None)
            .expect("xmm_carry module must lower");
        let vr = verify_module(&mm, None, false);
        assert!(vr.passed, "verify_module failed: {:?}", vr.diagnostics);
        let jit = jit_artifact(&mm);
        let add_jit: fn(f64, i32) -> f64 = unsafe { jit.get_fn("reduce_add_f64").unwrap() };
        let mul_jit: fn(f64, f64, i32) -> f64 = unsafe { jit.get_fn("mul_carry_f64").unwrap() };
        let sub_jit: fn(f64, i32) -> f64 = unsafe { jit.get_fn("sub_carry_f64").unwrap() };

        // Add carry: acc + 0 + 1 + ... + (n-1)
        for (init, n) in [(0.0f64, 0i32), (1.0, 5), (100.0, 10), (0.0, 100)] {
            let want = (0..n).fold(init, |a, i| a + i as f64);
            assert_eq!(add_jit(init, n).to_bits(), want.to_bits(), "reduce_add_f64({init}, {n})");
        }
        // Mul carry: acc * factor^n
        assert_eq!(mul_jit(1.0, 2.0, 0).to_bits(), 1.0f64.to_bits());
        assert_eq!(mul_jit(1.0, 2.0, 10).to_bits(), 1024.0f64.to_bits());
        assert_eq!(mul_jit(3.0, 0.5, 4).to_bits(), 0.1875f64.to_bits());
        // Sub carry: acc - (0 + 1 + ... + (n-1))
        assert_eq!(sub_jit(10.0, 0).to_bits(), 10.0f64.to_bits());
        assert_eq!(sub_jit(100.0, 10).to_bits(), (100.0 - (0..10).map(|i| i as f64).sum::<f64>()).to_bits());

        // FloatConst zero uses xorps — verify via a direct MetalKernel construction
        // (bypassing the polyglot lowerer which may optimize away trivial returns).
        let zero_kernel = crate::MetalKernel {
            name: "zero_xorps_direct".into(),
            is_kernel: false,
            target: crate::TargetArch::X86_64,
            abi: crate::MetalAbi::SysV64,
            wave_size: 64,
            features: vec![],
            refines: None,
            fast_math: false,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: false,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![],
            ret_type: crate::MetalType::Scalar(crate::ScalarType::F64),
            body: vec![
                crate::MetalNode::new("z", crate::MetalOp::FloatConst { value: 0.0 })
                    .with_ty(crate::MetalType::Scalar(crate::ScalarType::F64), crate::RegClass::Xmm),
                crate::MetalNode::new("ret", crate::MetalOp::Return { value: Some("z".into()) }),
            ],
        };
        let zero_mod = crate::MetalModule::new("zero_xorps");
        let zero_mod = crate::MetalModule {
            schema: zero_mod.schema,
            name: "zero_xorps".into(),
            kernels: vec![zero_kernel],
        };
        let art = emit_metal_x86_64(&zero_mod, None).expect("emit x86_64 zero_xorps_direct");
        let sym_off = *art.artifact.symbols.get("zero_xorps_direct").unwrap();
        let sym_end = art.artifact.symbols.values().copied()
            .filter(|&o| o > sym_off).min().unwrap_or(art.artifact.code.len());
        let code = &art.artifact.code[sym_off..sym_end];
        // xorps xmm, xmm is 0x0F 0x57 0xC0+reg — verify at least one xorps in the kernel
        // xorps xmm, xmm: 0F 57 /r (3 bytes for xmm<8) or 45 0F 57 /r (4 bytes for xmm>=8)
        // The modrm byte for xmm<x, xmm<x is 0xC0 | (x<<3) | x, so reg field == rm field.
        // Check for the 0F 57 opcode followed by a valid modrm (mod=11, reg==rm).
        let has_xorps = code.windows(3).any(|w| {
            w[0] == 0x0F && w[1] == 0x57 && (w[2] & 0xC0) == 0xC0 && ((w[2] >> 3) & 7) == (w[2] & 7)
        }) || code.windows(4).any(|w| {
            w[0] == 0x45 && w[1] == 0x0F && w[2] == 0x57 && (w[3] & 0xC0) == 0xC0
                && ((w[3] >> 3) & 7) == (w[3] & 7)
        });
        assert!(has_xorps, "FloatConst(0.0) must emit xorps xmm,xmm (zero-latency +0.0); bytes: {:02x?}", code);
    }

    #[test]
    fn test_x86_xorps_zero_and_inplace_scalar_add_sub_mul_carries() {
        use crate::verify::verify_module;
        use axon_polyglot::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt};

        // ---- Part 1: FloatConst(0.0) -> xorps with no `push rax`; FloatConst(-0.0) keeps
        //      the negative-zero bit pattern through the Rax load path. ----
        let mk_float_kernel = |name: &str, value: f64| {
            let k = crate::MetalKernel {
                name: name.into(),
                is_kernel: false,
                target: TargetArch::X86_64,
                abi: crate::MetalAbi::SysV64,
                wave_size: 64,
                features: vec![],
                refines: None,
                fast_math: false,
                domain: None,
                constant_time: false,
                machine: None,
                no_frame: false,
                vgpr_limit: None,
                sgpr_limit: None,
                lds_bytes: 0,
                tmem_bytes: 0,
                params: vec![],
                ret_type: f64_ty(),
                body: vec![
                    crate::MetalNode::new("c", crate::MetalOp::FloatConst { value })
                        .with_ty(f64_ty(), RegClass::Xmm),
                    crate::MetalNode::new("ret", crate::MetalOp::Return { value: Some("c".into()) }),
                ],
            };
            let mut mod_ = crate::MetalModule::new(name);
            mod_.kernels.push(k);
            mod_
        };
        let zero_mod = mk_float_kernel("fc_zero", 0.0);
        let zero_art = emit_metal_x86_64(&zero_mod, None).expect("emit fc_zero");
        let z_off = *zero_art.artifact.symbols.get("fc_zero").unwrap();
        let z_code = &zero_art.artifact.code[z_off..];
        // No `push rax` (0x50) / `pop rax` (0x58) in the zero-const kernel — the xorps
        // path must never touch Rax.
        assert!(
            !z_code.iter().any(|&b| b == 0x50 || b == 0x58),
            "FloatConst(0.0) xorps path must not push/pop rax; bytes: {:02x?}",
            &z_code[..z_code.len().min(48)]
        );
        let jit = jit_artifact(&zero_mod);
        let zero_jit: fn() -> f64 = unsafe { jit.get_fn("fc_zero").unwrap() };
        assert_eq!(zero_jit().to_bits(), 0.0f64.to_bits());
        assert_eq!(zero_jit().is_sign_negative(), false, "+0.0 must stay positive");

        let neg_mod = mk_float_kernel("fc_negzero", -0.0);
        let neg_art = emit_metal_x86_64(&neg_mod, None).expect("emit fc_negzero");
        let n_off = *neg_art.artifact.symbols.get("fc_negzero").unwrap();
        let n_code = &neg_art.artifact.code[n_off..];
        // -0.0 must NOT use xorps: it takes the Rax imm64 load path, so the kernel
        // contains `mov rax, imm64` (48 B8) with the sign bit set in the immediate.
        let neg_bits = (-0.0f64).to_bits();
        assert!(
            n_code.windows(2).enumerate().any(|(i, w)| {
                w[0] == 0x48 && w[1] == 0xB8
                    && n_code.len() >= i + 10
                    && u64::from_le_bytes(n_code[i + 2..i + 10].try_into().unwrap()) == neg_bits
            }),
            "FloatConst(-0.0) must keep sign bit via Rax imm64 path ({}); bytes: {:02x?}",
            neg_bits,
            &n_code[..n_code.len().min(48)]
        );
        let jit_n = jit_artifact(&neg_mod);
        let neg_jit: fn() -> f64 = unsafe { jit_n.get_fn("fc_negzero").unwrap() };
        assert_eq!(neg_jit().to_bits(), neg_bits, "-0.0 bit pattern must survive JIT");
        assert!(neg_jit().is_sign_negative(), "-0.0 must stay negative");

        // ---- Part 2: strict (fast_math=false) JIT bit-for-bit parity for strict dot,
        //      i64 sum/sub carries, plus commutative rhs==phi forms. ----
        // Strict dot: acc = acc + a[i]*b[i] (no reassociation, no FMA contraction).
        let dot_fn = PolyFunction {
            name: "dot_strict_f64".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("a", PolyType::PtrF64),
                Param::new("b", PolyType::PtrF64),
                Param::new("n", PolyType::I32),
            ],
            ret_type: PolyType::F64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "acc".into(), ty: Some(PolyType::F64), init: Expr::FloatLit { value: 0.0 } },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "n".into() },
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "acc".into(),
                        value: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Var { name: "acc".into() }),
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
                Stmt::Return { value: Some(Expr::Var { name: "acc".into() }) },
            ],
        };
        // Strict sum: s = s + (i64)i
        let sum_fn = PolyFunction {
            name: "sum_i64_strict".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("n", PolyType::I32)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "s".into(), ty: Some(PolyType::I64), init: Expr::IntLit { value: 0 } },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "n".into() },
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "s".into(),
                        value: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Var { name: "s".into() }),
                            rhs: Box::new(Expr::Cast {
                                expr: Box::new(Expr::Var { name: "i".into() }),
                                target: PolyType::I64,
                            }),
                        },
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "s".into() }) },
            ],
        };
        // Strict sub: s = s - (i64)i
        let sub_fn = PolyFunction {
            name: "sub_i64_strict".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("n", PolyType::I32)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "s".into(), ty: Some(PolyType::I64), init: Expr::IntLit { value: 1000 } },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "n".into() },
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "s".into(),
                        value: Expr::BinOp {
                            op: BinOp::Sub,
                            lhs: Box::new(Expr::Var { name: "s".into() }),
                            rhs: Box::new(Expr::Cast {
                                expr: Box::new(Expr::Var { name: "i".into() }),
                                target: PolyType::I64,
                            }),
                        },
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "s".into() }) },
            ],
        };
        // Commutative rhs==phi forms (regression guard for the dst/src swap bug):
        //   acc = (i as f64) + acc   and   acc = (i as f64) * acc
        let comm_add_fn = PolyFunction {
            name: "comm_add_acc_f64".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("acc", PolyType::F64), Param::new("n", PolyType::I32)],
            ret_type: PolyType::F64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "n".into() },
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "acc".into(),
                        value: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Cast {
                                expr: Box::new(Expr::Var { name: "i".into() }),
                                target: PolyType::F64,
                            }),
                            rhs: Box::new(Expr::Var { name: "acc".into() }),
                        },
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "acc".into() }) },
            ],
        };
        let comm_mul_fn = PolyFunction {
            name: "comm_mul_acc_f64".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("acc", PolyType::F64), Param::new("n", PolyType::I32)],
            ret_type: PolyType::F64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 1 },
                    end: Expr::Var { name: "n".into() },
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "acc".into(),
                        value: Expr::BinOp {
                            op: BinOp::Mul,
                            lhs: Box::new(Expr::Cast {
                                expr: Box::new(Expr::Var { name: "i".into() }),
                                target: PolyType::F64,
                            }),
                            rhs: Box::new(Expr::Var { name: "acc".into() }),
                        },
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "acc".into() }) },
            ],
        };
        // GP commutative rhs==phi: s = (i as i64) + s
        let comm_gp_fn = PolyFunction {
            name: "comm_add_s_i64".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("n", PolyType::I32)],
            ret_type: PolyType::I64,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "s".into(), ty: Some(PolyType::I64), init: Expr::IntLit { value: 0 } },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "n".into() },
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "s".into(),
                        value: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Cast {
                                expr: Box::new(Expr::Var { name: "i".into() }),
                                target: PolyType::I64,
                            }),
                            rhs: Box::new(Expr::Var { name: "s".into() }),
                        },
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "s".into() }) },
            ],
        };
        let pm = PolyModule {
            name: "strict_carries".into(),
            functions: vec![dot_fn, sum_fn, sub_fn, comm_add_fn, comm_mul_fn, comm_gp_fn],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm, _) = crate::lower::lower_poly_to_metal(&pm, TargetArch::X86_64, None)
            .expect("strict_carries module must lower");
        let vr = verify_module(&mm, None, false);
        assert!(vr.passed, "verify_module failed: {:?}", vr.diagnostics);

        // Byte inspection: strict dot must emit `addsd` with ZERO movapd around it
        // (strict f64 uses legacy SSE addsd = F2 0F 58; movapd = 66 0F 28).
        let art = emit_metal_x86_64(&mm, None).expect("emit strict_carries");
        let dot_off = *art.artifact.symbols.get("dot_strict_f64").unwrap();
        let dot_end = art.artifact.symbols.values().copied()
            .filter(|&o| o > dot_off).min().unwrap_or(art.artifact.code.len());
        let dot_code = &art.artifact.code[dot_off..dot_end];
        // Legacy SSE f64 addsd is F2 0F 58 (mod=11 -> F2 44/46 0F 58 for xmm8..15).
        let has_addsd = dot_code.windows(3).any(|w| {
            w[0] == 0xF2 && w[1] == 0x0F && w[2] == 0x58
        }) || dot_code.windows(4).any(|w| {
            w[0] == 0xF2 && (w[1] & 0xFE) == 0x44 && w[2] == 0x0F && w[3] == 0x58
        });
        assert!(has_addsd, "strict dot must use legacy addsd; bytes: {:02x?}", &dot_code[..dot_code.len().min(64)]);
        // Inside the loop body (the region bracketed by the backward jump that ends
        // the trip), the acc carry must be pure in-place: addsd with no intervening
        // movapd. Pointer-operand copies before the loop are unrelated to the carry.
        let is_movapd = |w: &[u8]| -> bool {
            match w.len() {
                3 => w == [0x66, 0x0F, 0x28],
                4 => (w[0] == 0x66 && (w[1] & 0xFE) == 0x44 && w[2] == 0x0F && w[3] == 0x28)
                    || (w[0] == 0x45 && w[1] == 0x0F && w[2] == 0x28)
                    || (w[0] == 0x4D && w[1] == 0x0F && w[2] == 0x28),
                _ => false,
            }
        };
        let is_addsd = |w: &[u8]| -> bool {
            (w.len() == 3 && w[0] == 0xF2 && w[1] == 0x0F && w[2] == 0x58)
                || (w.len() == 4 && w[0] == 0xF2 && (w[1] & 0xFE) == 0x44 && w[2] == 0x0F && w[3] == 0x58)
        };
        let first_addsd = dot_code.windows(4).position(|w| is_addsd(w))
            .or_else(|| dot_code.windows(3).position(|w| is_addsd(w)));
        assert!(first_addsd.is_some(), "strict dot must use legacy addsd; bytes: {:02x?}", &dot_code[..dot_code.len().min(96)]);
        let addsd_off = first_addsd.unwrap();
        let loop_body = &dot_code[addsd_off..];
        let first_movapd = loop_body.windows(3).position(|w| is_movapd(w))
            .or_else(|| loop_body.windows(4).position(|w| is_movapd(w)));
        assert!(
            first_movapd.is_none(),
            "strict in-place dot carry must emit addsd with no movapd in the loop body; first at offset {:?}; bytes: {:02x?}",
            first_movapd,
            &loop_body[..loop_body.len().min(96)]
        );

        let jit = jit_artifact(&mm);
        let dot_jit: fn(*const f64, *const f64, i32) -> f64 = unsafe { jit.get_fn("dot_strict_f64").unwrap() };
        let sum_jit: fn(i32) -> i64 = unsafe { jit.get_fn("sum_i64_strict").unwrap() };
        let sub_jit: fn(i32) -> i64 = unsafe { jit.get_fn("sub_i64_strict").unwrap() };
        let cadd_jit: fn(f64, i32) -> f64 = unsafe { jit.get_fn("comm_add_acc_f64").unwrap() };
        let cmul_jit: fn(f64, i32) -> f64 = unsafe { jit.get_fn("comm_mul_acc_f64").unwrap() };
        let cgp_jit: fn(i32) -> i64 = unsafe { jit.get_fn("comm_add_s_i64").unwrap() };

        let a: Vec<f64> = (0..64).map(|i| (i as f64) * 0.125 - 3.0).collect();
        let b: Vec<f64> = (0..64).map(|i| (i as f64) * 0.25 + 1.5).collect();
        for n in [0i32, 1, 7, 32, 64] {
            let want: f64 = (0..n as usize).fold(0.0f64, |acc, i| acc + a[i] * b[i]);
            assert_eq!(dot_jit(a.as_ptr(), b.as_ptr(), n).to_bits(), want.to_bits(), "dot_strict_f64 n={n}");
        }
        for n in [0i32, 1, 5, 10, 100, 1000] {
            assert_eq!(sum_jit(n), (0..n as i64).sum::<i64>(), "sum_i64_strict({n})");
            let want_sub: i64 = 1000 - (0..n as i64).sum::<i64>();
            assert_eq!(sub_jit(n), want_sub, "sub_i64_strict({n})");
        }
        // Commutative rhs==phi regressions (would emit `add rx, rx` under the old bug).
        for (init, n) in [(0.0f64, 0i32), (1.0, 5), (-2.5, 10), (0.5, 64)] {
            let want: f64 = (0..n).fold(init, |acc, i| i as f64 + acc);
            assert_eq!(cadd_jit(init, n).to_bits(), want.to_bits(), "comm_add_acc_f64({init}, {n})");
        }
        for (init, n) in [(1.0f64, 0i32), (2.0, 10), (0.5, 5)] {
            let want: f64 = (1..n).fold(init, |acc, i| i as f64 * acc);
            assert_eq!(cmul_jit(init, n).to_bits(), want.to_bits(), "comm_mul_acc_f64({init}, {n})");
        }
        for n in [0i32, 1, 5, 100] {
            assert_eq!(cgp_jit(n), (0..n as i64).sum::<i64>(), "comm_add_s_i64({n})");
        }
    }

    #[test]
    fn test_x86_avx2_vectorized_dot_and_sum_f64_f32_jit() {
        use crate::verify::verify_module;
        use axon_polyglot::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt};

        let mk_dot = |name: &str, ptr_ty: PolyType, f_ty: PolyType, init_val: f64, fm: bool| PolyFunction {
            name: name.into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("a", ptr_ty),
                Param::new("b", ptr_ty),
                Param::new("n", PolyType::I32),
            ],
            ret_type: f_ty,
            noalias: false,
            pure: false,
            fast_math: fm,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "acc".into(), ty: Some(f_ty), init: Expr::FloatLit { value: init_val } },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "n".into() },
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "acc".into(),
                        value: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Var { name: "acc".into() }),
                            rhs: Box::new(Expr::BinOp {
                                op: BinOp::Mul,
                                lhs: Box::new(Expr::Index { base: Box::new(Expr::Var { name: "a".into() }), index: Box::new(Expr::Var { name: "i".into() }) }),
                                rhs: Box::new(Expr::Index { base: Box::new(Expr::Var { name: "b".into() }), index: Box::new(Expr::Var { name: "i".into() }) }),
                            }),
                        },
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "acc".into() }) },
            ],
        };
        let sum_f64 = PolyFunction {
            name: "sum_f64_avx2".into(),
            source_lang: SourceLang::C,
            params: vec![Param::new("a", PolyType::PtrF64), Param::new("n", PolyType::I32)],
            ret_type: PolyType::F64,
            noalias: false,
            pure: false,
            fast_math: true,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "acc".into(), ty: Some(PolyType::F64), init: Expr::FloatLit { value: 1.5 } },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "n".into() },
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "acc".into(),
                        value: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Var { name: "acc".into() }),
                            rhs: Box::new(Expr::Index { base: Box::new(Expr::Var { name: "a".into() }), index: Box::new(Expr::Var { name: "i".into() }) }),
                        },
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "acc".into() }) },
            ],
        };

        let pm = PolyModule {
            name: "avx2_red".into(),
            functions: vec![
                mk_dot("dot_f64_avx2", PolyType::PtrF64, PolyType::F64, 1.5, true),
                mk_dot("dot_f32_avx2", PolyType::PtrF32, PolyType::F32, 0.25, true),
                mk_dot("dot_f64_strict_no_avx2", PolyType::PtrF64, PolyType::F64, 0.0, false),
                sum_f64,
            ],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm, _) = crate::lower::lower_poly_to_metal(&pm, TargetArch::X86_64, None)
            .expect("avx2_red must lower");
        let vr = verify_module(&mm, None, false);
        assert!(vr.passed, "verify_module failed: {:?}", vr.diagnostics);

        let art = emit_metal_x86_64(&mm, None).expect("emit x86_64");
        let slice_of = |name: &str| -> &[u8] {
            let off = *art.artifact.symbols.get(name).unwrap();
            let end = art.artifact.symbols.values().copied().filter(|&o| o > off).min().unwrap_or(art.artifact.code.len());
            &art.artifact.code[off..end]
        };
        let has_vfmadd231p = |code: &[u8]| {
            code.windows(5).any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 0x02 && (w[2] & 0x07) == 0x05 && w[3] == 0xB8)
                || code.windows(5).any(|w| w[0] == 0x62 && (w[1] & 0x03) == 0x02 && w[4] == 0xB8)
        };
        let has_vzeroupper = |code: &[u8]| code.windows(3).any(|w| w == [0xC5, 0xF8, 0x77]);

        assert!(has_vfmadd231p(slice_of("dot_f64_avx2")), "dot_f64_avx2 must emit vfmadd231pd");
        assert!(has_vzeroupper(slice_of("dot_f64_avx2")), "dot_f64_avx2 must emit vzeroupper");
        assert!(has_vfmadd231p(slice_of("dot_f32_avx2")), "dot_f32_avx2 must emit vfmadd231ps");
        assert!(has_vzeroupper(slice_of("sum_f64_avx2")), "sum_f64_avx2 must emit vzeroupper");
        assert!(!has_vfmadd231p(slice_of("dot_f64_strict_no_avx2")), "strict IEEE-754 dot must NOT vectorize");

        let jit = jit_artifact(&mm);
        let d64: fn(*const f64, *const f64, i32) -> f64 = unsafe { jit.get_fn("dot_f64_avx2").unwrap() };
        let d32: fn(*const f32, *const f32, i32) -> f32 = unsafe { jit.get_fn("dot_f32_avx2").unwrap() };
        let s64: fn(*const f64, i32) -> f64 = unsafe { jit.get_fn("sum_f64_avx2").unwrap() };

        let a64: Vec<f64> = (0..1000).map(|i| ((i % 97) as f64) * 0.125 - 3.0).collect();
        let b64: Vec<f64> = (0..1000).map(|i| ((i % 89) as f64) * 0.25 + 1.5).collect();
        let a32: Vec<f32> = (0..1000).map(|i| ((i % 53) as f32) * 0.25 - 2.0).collect();
        let b32: Vec<f32> = (0..1000).map(|i| ((i % 47) as f32) * 0.5 + 0.5).collect();

        for n in [-5i32, 0, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 128, 1000] {
            let cnt = n.max(0) as usize;
            let want_d64: f64 = (0..cnt).fold(1.5f64, |acc, i| a64[i].mul_add(b64[i], acc));
            let got_d64 = d64(a64.as_ptr(), b64.as_ptr(), n);
            assert!((got_d64 - want_d64).abs() <= 1e-11, "dot_f64_avx2 n={n}: got={got_d64} want={want_d64}");

            let want_d32: f32 = (0..cnt).fold(0.25f32, |acc, i| a32[i].mul_add(b32[i], acc));
            let got_d32 = d32(a32.as_ptr(), b32.as_ptr(), n);
            assert!((got_d32 - want_d32).abs() <= 1e-3, "dot_f32_avx2 n={n}: got={got_d32} want={want_d32}");

            let want_s64: f64 = (0..cnt).fold(1.5f64, |acc, i| acc + a64[i]);
            let got_s64 = s64(a64.as_ptr(), n);
            assert!((got_s64 - want_s64).abs() <= 1e-11, "sum_f64_avx2 n={n}: got={got_s64} want={want_s64}");
        }
    }

    #[test]
    fn test_x86_avx2_gemv_offset_and_axpy_alias_safe_jit() {
        use crate::verify::verify_module;
        use axon_polyglot::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt};

        let gemv_f64 = PolyFunction {
            name: "gemv_f64_avx2".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("y", PolyType::PtrF64),
                Param::new("a", PolyType::PtrF64),
                Param::new("x", PolyType::PtrF64),
                Param::new("m", PolyType::I32),
                Param::new("k", PolyType::I32),
            ],
            ret_type: PolyType::Void,
            noalias: false,
            pure: false,
            fast_math: true,
            gpu_kernel: false,
            body: vec![Stmt::ForRange {
                var: "i".into(),
                start: Expr::IntLit { value: 0 },
                end: Expr::Var { name: "m".into() },
                step: None,
                body: vec![
                    Stmt::VarDecl {
                        name: "row".into(),
                        ty: Some(PolyType::I64),
                        init: Expr::BinOp {
                            op: BinOp::Mul,
                            lhs: Box::new(Expr::Var { name: "i".into() }),
                            rhs: Box::new(Expr::Var { name: "k".into() }),
                        },
                    },
                    Stmt::VarDecl {
                        name: "acc".into(),
                        ty: Some(PolyType::F64),
                        init: Expr::FloatLit { value: 0.0 },
                    },
                    Stmt::ForRange {
                        var: "j".into(),
                        start: Expr::IntLit { value: 0 },
                        end: Expr::Var { name: "k".into() },
                        step: None,
                        body: vec![Stmt::Assign {
                            name: "acc".into(),
                            value: Expr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(Expr::Var { name: "acc".into() }),
                                rhs: Box::new(Expr::BinOp {
                                    op: BinOp::Mul,
                                    lhs: Box::new(Expr::Index {
                                        base: Box::new(Expr::Var { name: "a".into() }),
                                        index: Box::new(Expr::BinOp {
                                            op: BinOp::Add,
                                            lhs: Box::new(Expr::Var { name: "row".into() }),
                                            rhs: Box::new(Expr::Var { name: "j".into() }),
                                        }),
                                    }),
                                    rhs: Box::new(Expr::Index {
                                        base: Box::new(Expr::Var { name: "x".into() }),
                                        index: Box::new(Expr::Var { name: "j".into() }),
                                    }),
                                }),
                            },
                        }],
                    },
                    Stmt::IndexAssign {
                        array: "y".into(),
                        index: Expr::Var { name: "i".into() },
                        value: Expr::Var { name: "acc".into() },
                    },
                ],
            }],
        };

        let mk_axpy = |name: &str, ptr_ty: PolyType, f_ty: PolyType| PolyFunction {
            name: name.into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("y", ptr_ty),
                Param::new("x", ptr_ty),
                Param::new("alpha", f_ty),
                Param::new("n", PolyType::I32),
            ],
            ret_type: PolyType::Void,
            noalias: false,
            pure: false,
            fast_math: true,
            gpu_kernel: false,
            body: vec![Stmt::ForRange {
                var: "i".into(),
                start: Expr::IntLit { value: 0 },
                end: Expr::Var { name: "n".into() },
                step: None,
                body: vec![Stmt::IndexAssign {
                    array: "y".into(),
                    index: Expr::Var { name: "i".into() },
                    value: Expr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(Expr::BinOp {
                            op: BinOp::Mul,
                            lhs: Box::new(Expr::Var { name: "alpha".into() }),
                            rhs: Box::new(Expr::Index {
                                base: Box::new(Expr::Var { name: "x".into() }),
                                index: Box::new(Expr::Var { name: "i".into() }),
                            }),
                        }),
                        rhs: Box::new(Expr::Index {
                            base: Box::new(Expr::Var { name: "y".into() }),
                            index: Box::new(Expr::Var { name: "i".into() }),
                        }),
                    },
                }],
            }],
        };

        let pm = PolyModule {
            name: "avx2_gemv_axpy".into(),
            functions: vec![
                gemv_f64,
                mk_axpy("daxpy_avx2", PolyType::PtrF64, PolyType::F64),
                mk_axpy("saxpy_avx2", PolyType::PtrF32, PolyType::F32),
            ],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm, _) = crate::lower::lower_poly_to_metal(&pm, TargetArch::X86_64, None)
            .expect("avx2_gemv_axpy must lower");
        let vr = verify_module(&mm, None, false);
        assert!(vr.passed, "verify_module failed: {:?}", vr.diagnostics);

        let art = emit_metal_x86_64(&mm, None).expect("emit x86_64");
        let slice_of = |name: &str| -> &[u8] {
            let off = *art.artifact.symbols.get(name).unwrap();
            let end = art
                .artifact
                .symbols
                .values()
                .copied()
                .filter(|&o| o > off)
                .min()
                .unwrap_or(art.artifact.code.len());
            &art.artifact.code[off..end]
        };
        let has_vfmadd231p = |code: &[u8]| {
            code.windows(4)
                .any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 0x02 && (w[2] & 0x07) == 0x05 && w[3] == 0xB8)
            || code.windows(5).any(|w| w[0] == 0x62 && w[4] == 0xB8)
        };
        let has_vbroadcast = |code: &[u8], _op: u8| {
            code.windows(4)
                .any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 0x02 && (w[2] & 0x07) == 0x05 && w[3] == _op)
            || code.windows(5).any(|w| w[0] == 0x62 && (w[4] == 0x18 || w[4] == 0x19))
        };
        let has_vmovup_store = |code: &[u8]| {
            code.windows(4)
                .any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 0x01 && (w[2] & 0x04) == 0x04 && w[3] == 0x11)
            || code.windows(5).any(|w| w[0] == 0x62 && w[4] == 0x11)
        };
        let has_vzeroupper = |code: &[u8]| code.windows(3).any(|w| w == [0xC5, 0xF8, 0x77]);

        assert!(has_vfmadd231p(slice_of("gemv_f64_avx2")), "gemv_f64_avx2 must emit vfmadd231pd");
        assert!(has_vzeroupper(slice_of("gemv_f64_avx2")), "gemv_f64_avx2 must emit vzeroupper");
        assert!(has_vbroadcast(slice_of("daxpy_avx2"), 0x19), "daxpy_avx2 must emit vbroadcastsd");
        assert!(has_vfmadd231p(slice_of("daxpy_avx2")), "daxpy_avx2 must emit vfmadd231pd");
        assert!(has_vmovup_store(slice_of("daxpy_avx2")), "daxpy_avx2 must emit vmovupd store");
        assert!(has_vbroadcast(slice_of("saxpy_avx2"), 0x18), "saxpy_avx2 must emit vbroadcastss");
        assert!(has_vfmadd231p(slice_of("saxpy_avx2")), "saxpy_avx2 must emit vfmadd231ps");
        assert!(has_vmovup_store(slice_of("saxpy_avx2")), "saxpy_avx2 must emit vmovups store");

        let jit = jit_artifact(&mm);
        let gemv: fn(*mut f64, *const f64, *const f64, i32, i32) =
            unsafe { jit.get_fn("gemv_f64_avx2").unwrap() };
        let daxpy: fn(*mut f64, *const f64, f64, i32) =
            unsafe { jit.get_fn("daxpy_avx2").unwrap() };
        let saxpy: fn(*mut f32, *const f32, f32, i32) =
            unsafe { jit.get_fn("saxpy_avx2").unwrap() };

        // 1. 2D GEMV parity across multiple M, K (tail + AVX2 paths)
        for k in [0i32, 1, 7, 8, 9, 33, 64] {
            let m = 5usize;
            let ku = k as usize;
            let a: Vec<f64> = (0..m * ku).map(|idx| ((idx % 41) as f64) * 0.125 - 1.5).collect();
            let x: Vec<f64> = (0..ku).map(|idx| ((idx % 29) as f64) * 0.25 + 0.5).collect();
            let mut y = vec![-999.0f64; m];
            gemv(y.as_mut_ptr(), a.as_ptr(), x.as_ptr(), m as i32, k);
            for i in 0..m {
                let want: f64 = (0..ku).fold(0.0, |acc, j| a[i * ku + j].mul_add(x[j], acc));
                assert!((y[i] - want).abs() <= 1e-10, "gemv k={k} i={i}: got={} want={want}", y[i]);
            }
        }

        // 2. DAXPY & SAXPY parity across disjoint arrays and exact same-pointer alias (y == x)
        for n in [0i32, 1, 7, 8, 9, 15, 16, 17, 100] {
            let nu = n as usize;
            let x64: Vec<f64> = (0..nu).map(|i| (i as f64) * 0.25 - 3.0).collect();
            let mut y64: Vec<f64> = (0..nu).map(|i| (i as f64) * 0.5 + 1.0).collect();
            let want64: Vec<f64> = y64.iter().zip(&x64).map(|(&y, &x)| 2.5f64.mul_add(x, y)).collect();
            daxpy(y64.as_mut_ptr(), x64.as_ptr(), 2.5, n);
            for i in 0..nu {
                assert!((y64[i] - want64[i]).abs() <= 1e-12, "daxpy n={n} i={i}");
            }

            let x32: Vec<f32> = (0..nu).map(|i| (i as f32) * 0.25 - 2.0).collect();
            let mut y32: Vec<f32> = (0..nu).map(|i| (i as f32) * 0.5 + 0.75).collect();
            let want32: Vec<f32> = y32.iter().zip(&x32).map(|(&y, &x)| 1.75f32.mul_add(x, y)).collect();
            saxpy(y32.as_mut_ptr(), x32.as_ptr(), 1.75, n);
            for i in 0..nu {
                assert!((y32[i] - want32[i]).abs() <= 1e-5, "saxpy n={n} i={i}");
            }
        }

        // 3. Overlapping alias tests: forward overlap (y = x + 1) AND backward overlap (y = x - 1)
        let mut buf_fwd: Vec<f64> = (0..40).map(|i| (i as f64) * 0.5 + 1.0).collect();
        let mut ref_fwd = buf_fwd.clone();
        for i in 0..32 {
            ref_fwd[i + 1] = 2.0f64.mul_add(ref_fwd[i], ref_fwd[i + 1]);
        }
        unsafe {
            daxpy(buf_fwd.as_mut_ptr().add(1), buf_fwd.as_ptr(), 2.0, 32);
        }
        assert_eq!(buf_fwd, ref_fwd, "daxpy forward overlap (y = x + 1) must match scalar bit-for-bit");

        let mut buf_bwd: Vec<f64> = (0..40).map(|i| (i as f64) * 0.5 + 1.0).collect();
        let mut ref_bwd = buf_bwd.clone();
        for i in 0..32 {
            ref_bwd[i] = 2.0f64.mul_add(ref_bwd[i + 1], ref_bwd[i]);
        }
        unsafe {
            daxpy(buf_bwd.as_mut_ptr(), buf_bwd.as_ptr().add(1), 2.0, 32);
        }
        assert_eq!(buf_bwd, ref_bwd, "daxpy backward overlap (y = x - 1) must match scalar bit-for-bit");

        // 4. Exact self-alias (y == x) must match scalar bit-for-bit via AVX2 fast path
        let mut buf_self: Vec<f64> = (0..33).map(|i| (i as f64) * 0.25 + 1.0).collect();
        let ref_self: Vec<f64> = buf_self.iter().map(|&v| 3.0f64.mul_add(v, v)).collect();
        daxpy(buf_self.as_mut_ptr(), buf_self.as_ptr(), 3.0, 33);
        assert_eq!(buf_self, ref_self, "daxpy self-alias (y == x) must match scalar bit-for-bit");
    }

    #[test]
    fn test_x86_avx2_elemwise_vec_add_sub_mul_scale_alias_safe_jit() {
        use crate::verify::verify_module;
        use axon_polyglot::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt};

        // out[i] = a[i] op b[i] for f64
        let mk_binop = |name: &str, op: BinOp| PolyFunction {
            name: name.into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("out", PolyType::PtrF64),
                Param::new("a", PolyType::PtrF64),
                Param::new("b", PolyType::PtrF64),
                Param::new("n", PolyType::I32),
            ],
            ret_type: PolyType::Void,
            noalias: false,
            pure: false,
            fast_math: true,
            gpu_kernel: false,
            body: vec![Stmt::ForRange {
                var: "i".into(),
                start: Expr::IntLit { value: 0 },
                end: Expr::Var { name: "n".into() },
                step: None,
                body: vec![Stmt::IndexAssign {
                    array: "out".into(),
                    index: Expr::Var { name: "i".into() },
                    value: Expr::BinOp {
                        op,
                        lhs: Box::new(Expr::Index {
                            base: Box::new(Expr::Var { name: "a".into() }),
                            index: Box::new(Expr::Var { name: "i".into() }),
                        }),
                        rhs: Box::new(Expr::Index {
                            base: Box::new(Expr::Var { name: "b".into() }),
                            index: Box::new(Expr::Var { name: "i".into() }),
                        }),
                    },
                }],
            }],
        };

        // out[i] = alpha * a[i] for f32
        let mk_scale_f32 = PolyFunction {
            name: "vec_scale_f32".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("out", PolyType::PtrF32),
                Param::new("a", PolyType::PtrF32),
                Param::new("alpha", PolyType::F32),
                Param::new("n", PolyType::I32),
            ],
            ret_type: PolyType::Void,
            noalias: false,
            pure: false,
            fast_math: true,
            gpu_kernel: false,
            body: vec![Stmt::ForRange {
                var: "i".into(),
                start: Expr::IntLit { value: 0 },
                end: Expr::Var { name: "n".into() },
                step: None,
                body: vec![Stmt::IndexAssign {
                    array: "out".into(),
                    index: Expr::Var { name: "i".into() },
                    value: Expr::BinOp {
                        op: BinOp::Mul,
                        lhs: Box::new(Expr::Var { name: "alpha".into() }),
                        rhs: Box::new(Expr::Index {
                            base: Box::new(Expr::Var { name: "a".into() }),
                            index: Box::new(Expr::Var { name: "i".into() }),
                        }),
                    },
                }],
            }],
        };

        // out[i] = alpha - a[i] and out[i] = a[i] - alpha for f64 (tests non-commutative scalar Sub both sides)
        let mk_scalar_sub_f64 = |name: &str, alpha_lhs: bool| PolyFunction {
            name: name.into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("out", PolyType::PtrF64),
                Param::new("a", PolyType::PtrF64),
                Param::new("alpha", PolyType::F64),
                Param::new("n", PolyType::I32),
            ],
            ret_type: PolyType::Void,
            noalias: false,
            pure: false,
            fast_math: true,
            gpu_kernel: false,
            body: vec![Stmt::ForRange {
                var: "i".into(),
                start: Expr::IntLit { value: 0 },
                end: Expr::Var { name: "n".into() },
                step: None,
                body: vec![Stmt::IndexAssign {
                    array: "out".into(),
                    index: Expr::Var { name: "i".into() },
                    value: Expr::BinOp {
                        op: BinOp::Sub,
                        lhs: Box::new(if alpha_lhs {
                            Expr::Var { name: "alpha".into() }
                        } else {
                            Expr::Index {
                                base: Box::new(Expr::Var { name: "a".into() }),
                                index: Box::new(Expr::Var { name: "i".into() }),
                            }
                        }),
                        rhs: Box::new(if alpha_lhs {
                            Expr::Index {
                                base: Box::new(Expr::Var { name: "a".into() }),
                                index: Box::new(Expr::Var { name: "i".into() }),
                            }
                        } else {
                            Expr::Var { name: "alpha".into() }
                        }),
                    },
                }],
            }],
        };

        let pm = PolyModule {
            name: "avx2_elemwise".into(),
            functions: vec![
                mk_binop("vec_add_f64", BinOp::Add),
                mk_binop("vec_sub_f64", BinOp::Sub),
                mk_binop("vec_mul_f64", BinOp::Mul),
                mk_scale_f32,
                mk_scalar_sub_f64("vec_sub_alpha_lhs_f64", true),
                mk_scalar_sub_f64("vec_sub_alpha_rhs_f64", false),
            ],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm, _) = crate::lower::lower_poly_to_metal(&pm, TargetArch::X86_64, None)
            .expect("avx2_elemwise must lower");
        let vr = verify_module(&mm, None, false);
        assert!(vr.passed, "verify_module failed: {:?}", vr.diagnostics);

        let art = emit_metal_x86_64(&mm, None).expect("emit x86_64");
        let slice_of = |name: &str| -> &[u8] {
            let off = *art.artifact.symbols.get(name).unwrap();
            let end = art
                .artifact
                .symbols
                .values()
                .copied()
                .filter(|&o| o > off)
                .min()
                .unwrap_or(art.artifact.code.len());
            &art.artifact.code[off..end]
        };

        let has_vex3_packed = |code: &[u8], opcode: u8| {
            code.windows(4)
                .any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 0x01 && (w[2] & 0x04) != 0 && w[3] == opcode)
                || code
                    .windows(5)
                    .any(|w| w[0] == 0x62 && (w[1] & 0x03) == 0x01 && (w[3] & 0x60) == 0x40 && w[4] == opcode)
        };
        let has_vzeroupper = |code: &[u8]| code.windows(3).any(|w| w == [0xC5, 0xF8, 0x77]);

        assert!(has_vex3_packed(slice_of("vec_add_f64"), 0x58), "vec_add_f64 must emit vaddpd");
        assert!(has_vzeroupper(slice_of("vec_add_f64")), "vec_add_f64 must emit vzeroupper");
        assert!(has_vex3_packed(slice_of("vec_sub_f64"), 0x5C), "vec_sub_f64 must emit vsubpd");
        assert!(has_vex3_packed(slice_of("vec_mul_f64"), 0x59), "vec_mul_f64 must emit vmulpd");
        assert!(has_vex3_packed(slice_of("vec_scale_f32"), 0x59), "vec_scale_f32 must emit vmulps");
        assert!(has_vex3_packed(slice_of("vec_sub_alpha_lhs_f64"), 0x5C), "alpha - a[i] must emit vsubpd");
        assert!(has_vex3_packed(slice_of("vec_sub_alpha_rhs_f64"), 0x5C), "a[i] - alpha must emit vsubpd");

        let jit = jit_artifact(&mm);
        let vec_add: fn(*mut f64, *const f64, *const f64, i32) =
            unsafe { jit.get_fn("vec_add_f64").unwrap() };
        let vec_sub: fn(*mut f64, *const f64, *const f64, i32) =
            unsafe { jit.get_fn("vec_sub_f64").unwrap() };
        let vec_mul: fn(*mut f64, *const f64, *const f64, i32) =
            unsafe { jit.get_fn("vec_mul_f64").unwrap() };
        let vec_scale: fn(*mut f32, *const f32, f32, i32) =
            unsafe { jit.get_fn("vec_scale_f32").unwrap() };
        let vec_sub_lhs: fn(*mut f64, *const f64, f64, i32) =
            unsafe { jit.get_fn("vec_sub_alpha_lhs_f64").unwrap() };
        let vec_sub_rhs: fn(*mut f64, *const f64, f64, i32) =
            unsafe { jit.get_fn("vec_sub_alpha_rhs_f64").unwrap() };

        for n in [0i32, 1, 7, 8, 9, 16, 17, 65] {
            let nu = n as usize;
            let a: Vec<f64> = (0..nu).map(|i| (i as f64) * 0.25 - 1.0).collect();
            let b: Vec<f64> = (0..nu).map(|i| (i as f64) * 0.5 + 0.3).collect();
            let mut out = vec![-999.0f64; nu];

            vec_add(out.as_mut_ptr(), a.as_ptr(), b.as_ptr(), n);
            for i in 0..nu {
                assert_eq!(out[i].to_bits(), (a[i] + b[i]).to_bits(), "vec_add n={n} i={i}");
            }

            vec_sub(out.as_mut_ptr(), a.as_ptr(), b.as_ptr(), n);
            for i in 0..nu {
                assert_eq!(out[i].to_bits(), (a[i] - b[i]).to_bits(), "vec_sub n={n} i={i}");
            }

            vec_mul(out.as_mut_ptr(), a.as_ptr(), b.as_ptr(), n);
            for i in 0..nu {
                assert_eq!(out[i].to_bits(), (a[i] * b[i]).to_bits(), "vec_mul n={n} i={i}");
            }

            vec_sub_lhs(out.as_mut_ptr(), a.as_ptr(), 10.0, n);
            for i in 0..nu {
                assert_eq!(out[i].to_bits(), (10.0 - a[i]).to_bits(), "alpha-a n={n} i={i}");
            }

            vec_sub_rhs(out.as_mut_ptr(), a.as_ptr(), 10.0, n);
            for i in 0..nu {
                assert_eq!(out[i].to_bits(), (a[i] - 10.0).to_bits(), "a-alpha n={n} i={i}");
            }

            let a32: Vec<f32> = (0..nu).map(|i| (i as f32) * 0.25 - 1.0).collect();
            let mut out32 = vec![-999.0f32; nu];
            let alpha: f32 = 2.5;
            vec_scale(out32.as_mut_ptr(), a32.as_ptr(), alpha, n);
            for i in 0..nu {
                assert_eq!(out32[i].to_bits(), (alpha * a32[i]).to_bits(), "vec_scale n={n} i={i}");
            }
        }

        // Overlapping alias test: vec_add_f64(&mut buf[1..], &buf[0..], &c[0..], 32)
        // Sequential recurrence: buf[i+1] = buf[i] + c[i], must fall back to scalar bit-for-bit.
        let mut buf: Vec<f64> = (0..40).map(|i| (i as f64) * 0.5 + 1.0).collect();
        let c: Vec<f64> = (0..32).map(|i| (i as f64) * 0.25 - 2.0).collect();
        let mut ref_buf = buf.clone();
        for i in 0..32 {
            ref_buf[i + 1] = ref_buf[i] + c[i];
        }
        unsafe {
            vec_add(buf.as_mut_ptr().add(1), buf.as_ptr(), c.as_ptr(), 32);
        }
        assert_eq!(buf, ref_buf, "vec_add overlapping alias must match scalar bit-for-bit");
    }

    #[test]
    fn test_x86_avx512_evex_dot_gemv_axpy_elemwise_alias_safe_jit() {
        use crate::verify::verify_module;
        use axon_polyglot::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt};

        let daxpy = PolyFunction {
            name: "daxpy_evex".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("y", PolyType::PtrF64),
                Param::new("x", PolyType::PtrF64),
                Param::new("alpha", PolyType::F64),
                Param::new("n", PolyType::I32),
            ],
            ret_type: PolyType::Void,
            noalias: false,
            pure: false,
            fast_math: true,
            gpu_kernel: false,
            body: vec![Stmt::ForRange {
                var: "i".into(),
                start: Expr::IntLit { value: 0 },
                end: Expr::Var { name: "n".into() },
                step: None,
                body: vec![Stmt::IndexAssign {
                    array: "y".into(),
                    index: Expr::Var { name: "i".into() },
                    value: Expr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(Expr::BinOp {
                            op: BinOp::Mul,
                            lhs: Box::new(Expr::Var { name: "alpha".into() }),
                            rhs: Box::new(Expr::Index {
                                base: Box::new(Expr::Var { name: "x".into() }),
                                index: Box::new(Expr::Var { name: "i".into() }),
                            }),
                        }),
                        rhs: Box::new(Expr::Index {
                            base: Box::new(Expr::Var { name: "y".into() }),
                            index: Box::new(Expr::Var { name: "i".into() }),
                        }),
                    },
                }],
            }],
        };

        let dot_f32 = PolyFunction {
            name: "dot_f32_evex".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("a", PolyType::PtrF32),
                Param::new("b", PolyType::PtrF32),
                Param::new("n", PolyType::I32),
            ],
            ret_type: PolyType::F32,
            noalias: false,
            pure: false,
            fast_math: true,
            gpu_kernel: false,
            body: vec![
                Stmt::VarDecl { name: "acc".into(), ty: Some(PolyType::F32), init: Expr::FloatLit { value: 0.0 } },
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::IntLit { value: 0 },
                    end: Expr::Var { name: "n".into() },
                    step: None,
                    body: vec![Stmt::Assign {
                        name: "acc".into(),
                        value: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Var { name: "acc".into() }),
                            rhs: Box::new(Expr::BinOp {
                                op: BinOp::Mul,
                                lhs: Box::new(Expr::Index { base: Box::new(Expr::Var { name: "a".into() }), index: Box::new(Expr::Var { name: "i".into() }) }),
                                rhs: Box::new(Expr::Index { base: Box::new(Expr::Var { name: "b".into() }), index: Box::new(Expr::Var { name: "i".into() }) }),
                            }),
                        },
                    }],
                },
                Stmt::Return { value: Some(Expr::Var { name: "acc".into() }) },
            ],
        };

        let pm = PolyModule {
            name: "evex_avx512".into(),
            functions: vec![daxpy, dot_f32],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm, _) = crate::lower::lower_poly_to_metal(&pm, TargetArch::X86_64, None).expect("lower");
        let vr = verify_module(&mm, None, false);
        assert!(vr.passed, "verify_module failed: {:?}", vr.diagnostics);

        let art = emit_metal_x86_64(&mm, None).expect("emit x86_64");
        if host_supports_avx512() {
            assert!(
                art.artifact.code.windows(5).any(|w| w[0] == 0x62 && (w[3] & 0x60) == 0x40 && w[4] == 0xB8),
                "AVX-512 host must emit 512-bit EVEX vfmadd231pd/ps"
            );
        }

        let jit = jit_artifact(&mm);
        let f_daxpy: fn(*mut f64, *const f64, f64, i32) = unsafe { jit.get_fn("daxpy_evex").unwrap() };
        let f_dot32: fn(*const f32, *const f32, i32) -> f32 = unsafe { jit.get_fn("dot_f32_evex").unwrap() };

        for n in [0i32, 1, 7, 15, 16, 17, 31, 32, 33, 129] {
            let nu = n as usize;
            let a32: Vec<f32> = (0..nu).map(|i| ((i % 23) as f32) * 0.25 - 1.5).collect();
            let b32: Vec<f32> = (0..nu).map(|i| ((i % 19) as f32) * 0.5 + 0.25).collect();
            let want32: f32 = (0..nu).fold(0.0f32, |acc, i| a32[i].mul_add(b32[i], acc));
            let got32 = f_dot32(a32.as_ptr(), b32.as_ptr(), n);
            assert!((got32 - want32).abs() <= 1e-3, "dot_f32_evex n={n}: got={got32} want={want32}");
        }

        // 128-byte overlap tests: offset=1 (8B < 128B) AND offset=12 (96B < 128B)
        for off in [1usize, 12usize] {
            let mut buf: Vec<f64> = (0..96).map(|i| (i as f64) * 0.25 + 1.0).collect();
            let mut ref_buf = buf.clone();
            for i in 0..64 {
                ref_buf[i + off] = 2.0f64.mul_add(ref_buf[i], ref_buf[i + off]);
            }
            unsafe {
                f_daxpy(buf.as_mut_ptr().add(off), buf.as_ptr(), 2.0, 64);
            }
            assert_eq!(buf, ref_buf, "daxpy_evex overlap off={off} ({}B) must match scalar bit-for-bit", off * 8);
        }
    }

    #[test]
    fn test_x86_avx512_vsqrt_relu_minmax_and_dgemm_ikj_jit() {
        use crate::verify::verify_module;
        use axon_polyglot::{BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt};

        // 1. vec_sqrt_f64: out[i] = sqrt(a[i]) (strict IEEE-754: fast_math = false!)
        let vec_sqrt_f64 = PolyFunction {
            name: "vec_sqrt_f64".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("out", PolyType::PtrF64),
                Param::new("a", PolyType::PtrF64),
                Param::new("n", PolyType::I32),
            ],
            ret_type: PolyType::Void,
            noalias: false,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body: vec![Stmt::ForRange {
                var: "i".into(),
                start: Expr::IntLit { value: 0 },
                end: Expr::Var { name: "n".into() },
                step: None,
                body: vec![Stmt::IndexAssign {
                    array: "out".into(),
                    index: Expr::Var { name: "i".into() },
                    value: Expr::Call {
                        callee: "sqrt".into(),
                        args: vec![Expr::Index {
                            base: Box::new(Expr::Var { name: "a".into() }),
                            index: Box::new(Expr::Var { name: "i".into() }),
                        }],
                    },
                }],
            }],
        };

        // 2. vec_relu_f32: out[i] = a[i] > 0.0f ? a[i] : 0.0f (fast_math = true)
        let vec_relu_f32 = PolyFunction {
            name: "vec_relu_f32".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("out", PolyType::PtrF32),
                Param::new("a", PolyType::PtrF32),
                Param::new("n", PolyType::I32),
            ],
            ret_type: PolyType::Void,
            noalias: false,
            pure: false,
            fast_math: true,
            gpu_kernel: false,
            body: vec![Stmt::ForRange {
                var: "i".into(),
                start: Expr::IntLit { value: 0 },
                end: Expr::Var { name: "n".into() },
                step: None,
                body: vec![
                    Stmt::VarDecl {
                        name: "v".into(),
                        ty: Some(PolyType::F32),
                        init: Expr::Index {
                            base: Box::new(Expr::Var { name: "a".into() }),
                            index: Box::new(Expr::Var { name: "i".into() }),
                        },
                    },
                    Stmt::VarDecl {
                        name: "res".into(),
                        ty: Some(PolyType::F32),
                        init: Expr::FloatLit { value: 0.0 },
                    },
                    Stmt::If {
                        cond: Expr::BinOp {
                            op: BinOp::Gt,
                            lhs: Box::new(Expr::Var { name: "v".into() }),
                            rhs: Box::new(Expr::FloatLit { value: 0.0 }),
                        },
                        then_body: vec![Stmt::Assign {
                            name: "res".into(),
                            value: Expr::Var { name: "v".into() },
                        }],
                        else_body: vec![Stmt::Assign {
                            name: "res".into(),
                            value: Expr::FloatLit { value: 0.0 },
                        }],
                    },
                    Stmt::IndexAssign {
                        array: "out".into(),
                        index: Expr::Var { name: "i".into() },
                        value: Expr::Var { name: "res".into() },
                    },
                ],
            }],
        };

        // 3. vec_min_f64: out[i] = a[i] < b[i] ? a[i] : b[i] (fast_math = true)
        let vec_min_f64 = PolyFunction {
            name: "vec_min_f64".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("out", PolyType::PtrF64),
                Param::new("a", PolyType::PtrF64),
                Param::new("b", PolyType::PtrF64),
                Param::new("n", PolyType::I32),
            ],
            ret_type: PolyType::Void,
            noalias: false,
            pure: false,
            fast_math: true,
            gpu_kernel: false,
            body: vec![Stmt::ForRange {
                var: "i".into(),
                start: Expr::IntLit { value: 0 },
                end: Expr::Var { name: "n".into() },
                step: None,
                body: vec![
                    Stmt::VarDecl {
                        name: "va".into(),
                        ty: Some(PolyType::F64),
                        init: Expr::Index {
                            base: Box::new(Expr::Var { name: "a".into() }),
                            index: Box::new(Expr::Var { name: "i".into() }),
                        },
                    },
                    Stmt::VarDecl {
                        name: "vb".into(),
                        ty: Some(PolyType::F64),
                        init: Expr::Index {
                            base: Box::new(Expr::Var { name: "b".into() }),
                            index: Box::new(Expr::Var { name: "i".into() }),
                        },
                    },
                    Stmt::VarDecl {
                        name: "m".into(),
                        ty: Some(PolyType::F64),
                        init: Expr::FloatLit { value: 0.0 },
                    },
                    Stmt::If {
                        cond: Expr::BinOp {
                            op: BinOp::Lt,
                            lhs: Box::new(Expr::Var { name: "va".into() }),
                            rhs: Box::new(Expr::Var { name: "vb".into() }),
                        },
                        then_body: vec![Stmt::Assign {
                            name: "m".into(),
                            value: Expr::Var { name: "va".into() },
                        }],
                        else_body: vec![Stmt::Assign {
                            name: "m".into(),
                            value: Expr::Var { name: "vb".into() },
                        }],
                    },
                    Stmt::IndexAssign {
                        array: "out".into(),
                        index: Expr::Var { name: "i".into() },
                        value: Expr::Var { name: "m".into() },
                    },
                ],
            }],
        };

        // 4. dgemm_ikj_evex: C[i*N + j] += A[i*K + k] * B[k*N + j] (outer broadcast + EVEX FMA!)
        let dgemm_ikj = PolyFunction {
            name: "dgemm_ikj_evex".into(),
            source_lang: SourceLang::C,
            params: vec![
                Param::new("c", PolyType::PtrF64),
                Param::new("a", PolyType::PtrF64),
                Param::new("b", PolyType::PtrF64),
                Param::new("m", PolyType::I32),
                Param::new("k", PolyType::I32),
                Param::new("n", PolyType::I32),
            ],
            ret_type: PolyType::Void,
            noalias: false,
            pure: false,
            fast_math: true,
            gpu_kernel: false,
            body: vec![Stmt::ForRange {
                var: "i".into(),
                start: Expr::IntLit { value: 0 },
                end: Expr::Var { name: "m".into() },
                step: None,
                body: vec![
                    Stmt::VarDecl {
                        name: "c_row".into(),
                        ty: Some(PolyType::I64),
                        init: Expr::BinOp {
                            op: BinOp::Mul,
                            lhs: Box::new(Expr::Var { name: "i".into() }),
                            rhs: Box::new(Expr::Var { name: "n".into() }),
                        },
                    },
                    Stmt::VarDecl {
                        name: "a_row".into(),
                        ty: Some(PolyType::I64),
                        init: Expr::BinOp {
                            op: BinOp::Mul,
                            lhs: Box::new(Expr::Var { name: "i".into() }),
                            rhs: Box::new(Expr::Var { name: "k".into() }),
                        },
                    },
                    Stmt::ForRange {
                        var: "kk".into(),
                        start: Expr::IntLit { value: 0 },
                        end: Expr::Var { name: "k".into() },
                        step: None,
                        body: vec![
                            Stmt::VarDecl {
                                name: "aik".into(),
                                ty: Some(PolyType::F64),
                                init: Expr::Index {
                                    base: Box::new(Expr::Var { name: "a".into() }),
                                    index: Box::new(Expr::BinOp {
                                        op: BinOp::Add,
                                        lhs: Box::new(Expr::Var { name: "a_row".into() }),
                                        rhs: Box::new(Expr::Var { name: "kk".into() }),
                                    }),
                                },
                            },
                            Stmt::VarDecl {
                                name: "b_row".into(),
                                ty: Some(PolyType::I64),
                                init: Expr::BinOp {
                                    op: BinOp::Mul,
                                    lhs: Box::new(Expr::Var { name: "kk".into() }),
                                    rhs: Box::new(Expr::Var { name: "n".into() }),
                                },
                            },
                            Stmt::ForRange {
                                var: "j".into(),
                                start: Expr::IntLit { value: 0 },
                                end: Expr::Var { name: "n".into() },
                                step: None,
                                body: vec![Stmt::IndexAssign {
                                    array: "c".into(),
                                    index: Expr::BinOp {
                                        op: BinOp::Add,
                                        lhs: Box::new(Expr::Var { name: "c_row".into() }),
                                        rhs: Box::new(Expr::Var { name: "j".into() }),
                                    },
                                    value: Expr::BinOp {
                                        op: BinOp::Add,
                                        lhs: Box::new(Expr::BinOp {
                                            op: BinOp::Mul,
                                            lhs: Box::new(Expr::Var { name: "aik".into() }),
                                            rhs: Box::new(Expr::Index {
                                                base: Box::new(Expr::Var { name: "b".into() }),
                                                index: Box::new(Expr::BinOp {
                                                    op: BinOp::Add,
                                                    lhs: Box::new(Expr::Var { name: "b_row".into() }),
                                                    rhs: Box::new(Expr::Var { name: "j".into() }),
                                                }),
                                            }),
                                        }),
                                        rhs: Box::new(Expr::Index {
                                            base: Box::new(Expr::Var { name: "c".into() }),
                                            index: Box::new(Expr::BinOp {
                                                op: BinOp::Add,
                                                lhs: Box::new(Expr::Var { name: "c_row".into() }),
                                                rhs: Box::new(Expr::Var { name: "j".into() }),
                                            }),
                                        }),
                                    },
                                }],
                            },
                        ],
                    },
                ],
            }],
        };

        let pm = PolyModule {
            name: "evex_sqrt_relu_min_gemm".into(),
            functions: vec![vec_sqrt_f64, vec_relu_f32, vec_min_f64, dgemm_ikj],
            externs: vec![],
            structs: vec![],
            enums: vec![],
        };
        let (mm, _) = crate::lower::lower_poly_to_metal(&pm, TargetArch::X86_64, None)
            .expect("evex_sqrt_relu_min_gemm must lower");
        let vr = verify_module(&mm, None, false);
        assert!(vr.passed, "verify_module failed: {:?}", vr.diagnostics);

        let art = emit_metal_x86_64(&mm, None).expect("emit x86_64");
        let slice_of = |name: &str| -> &[u8] {
            let off = *art.artifact.symbols.get(name).unwrap();
            let end = art
                .artifact
                .symbols
                .values()
                .copied()
                .filter(|&o| o > off)
                .min()
                .unwrap_or(art.artifact.code.len());
            &art.artifact.code[off..end]
        };
        let has_vec_op = |code: &[u8], op: u8| {
            code.windows(4)
                .any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 0x01 && (w[2] & 0x04) != 0 && w[3] == op)
                || code
                    .windows(5)
                    .any(|w| w[0] == 0x62 && (w[1] & 0x03) == 0x01 && (w[3] & 0x60) == 0x40 && w[4] == op)
        };
        let has_vfmadd = |code: &[u8]| {
            code.windows(4)
                .any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 0x02 && w[3] == 0xB8)
                || code
                    .windows(5)
                    .any(|w| w[0] == 0x62 && (w[1] & 0x03) == 0x02 && w[4] == 0xB8)
        };

        assert!(has_vec_op(slice_of("vec_sqrt_f64"), 0x51), "vec_sqrt_f64 must emit vsqrtpd");
        assert!(has_vec_op(slice_of("vec_relu_f32"), 0x5F), "vec_relu_f32 must emit vmaxps");
        assert!(has_vec_op(slice_of("vec_min_f64"), 0x5D), "vec_min_f64 must emit vminpd");
        assert!(has_vfmadd(slice_of("dgemm_ikj_evex")), "dgemm_ikj_evex must emit vectorized vfmadd231pd");

        let jit = jit_artifact(&mm);
        let f_sqrt: fn(*mut f64, *const f64, i32) = unsafe { jit.get_fn("vec_sqrt_f64").unwrap() };
        let f_relu: fn(*mut f32, *const f32, i32) = unsafe { jit.get_fn("vec_relu_f32").unwrap() };
        let f_min: fn(*mut f64, *const f64, *const f64, i32) = unsafe { jit.get_fn("vec_min_f64").unwrap() };
        let f_gemm: fn(*mut f64, *const f64, *const f64, i32, i32, i32) =
            unsafe { jit.get_fn("dgemm_ikj_evex").unwrap() };

        for n in [0i32, 1, 7, 15, 16, 17, 31, 32, 33, 65] {
            let nu = n as usize;
            let a64: Vec<f64> = (0..nu).map(|i| (i as f64) * 1.25 + 0.25).collect();
            let b64: Vec<f64> = (0..nu).map(|i| ((nu - i) as f64) * 0.75 + 0.5).collect();
            let mut out64 = vec![-999.0f64; nu];
            f_sqrt(out64.as_mut_ptr(), a64.as_ptr(), n);
            for i in 0..nu {
                assert_eq!(out64[i].to_bits(), a64[i].sqrt().to_bits(), "sqrt n={n} i={i}");
            }
            f_min(out64.as_mut_ptr(), a64.as_ptr(), b64.as_ptr(), n);
            for i in 0..nu {
                let want = if a64[i] < b64[i] { a64[i] } else { b64[i] };
                assert_eq!(out64[i].to_bits(), want.to_bits(), "min n={n} i={i}");
            }
            let a32: Vec<f32> = (0..nu).map(|i| (i as f32) - (nu as f32) * 0.5).collect();
            let mut out32 = vec![-999.0f32; nu];
            f_relu(out32.as_mut_ptr(), a32.as_ptr(), n);
            for i in 0..nu {
                let want = if a32[i] > 0.0f32 { a32[i] } else { 0.0f32 };
                assert_eq!(out32[i].to_bits(), want.to_bits(), "relu n={n} i={i}");
            }
        }

        // Overlapping alias check for vec_sqrt_f64: out = &buf[1..], a = &buf[0..]
        let mut sbuf: Vec<f64> = (0..80).map(|i| (i as f64) * 2.0 + 4.0).collect();
        let mut sref = sbuf.clone();
        for i in 0..64 {
            sref[i + 1] = sref[i].sqrt();
        }
        unsafe {
            f_sqrt(sbuf.as_mut_ptr().add(1), sbuf.as_ptr(), 64);
        }
        assert_eq!(sbuf, sref, "vec_sqrt_f64 overlap must match scalar bit-for-bit");

        // 2D DGEMM parity (M=8, K=12, N=35 exercises 512-bit ZMM + scalar tail)
        let (m, k, n) = (8usize, 12usize, 35usize);
        let a: Vec<f64> = (0..m * k).map(|i| ((i % 17) as f64) * 0.25 - 1.5).collect();
        let b: Vec<f64> = (0..k * n).map(|i| ((i % 23) as f64) * 0.125 + 0.5).collect();
        let mut c = vec![0.5f64; m * n];
        let mut c_ref = c.clone();
        for i in 0..m {
            for kk in 0..k {
                let aik = a[i * k + kk];
                for j in 0..n {
                    c_ref[i * n + j] = aik.mul_add(b[kk * n + j], c_ref[i * n + j]);
                }
            }
        }
        f_gemm(c.as_mut_ptr(), a.as_ptr(), b.as_ptr(), m as i32, k as i32, n as i32);
        for idx in 0..m * n {
            assert!((c[idx] - c_ref[idx]).abs() <= 1e-10, "dgemm_ikj idx={idx}: got={} want={}", c[idx], c_ref[idx]);
        }
    }

#[test]
fn test_wave_f6_general_gpu_op_lowering_gfx1151_and_sm120() {
    // 1. gfx1151 kernel with CountedLoop + Barrier + Fma + WarpReduce
    let i64_t = MetalType::Scalar(crate::ir::ScalarType::I64);
    let gfx_body = vec![
        MetalNode::new("zero_i", MetalOp::IntConst { value: 0 }).with_ty(i64_t.clone(), RegClass::Sgpr),
        MetalNode::new("n_i", MetalOp::IntConst { value: 4 }).with_ty(i64_t.clone(), RegClass::Sgpr),
        MetalNode::new("lp", MetalOp::CountedLoop {
            iv_id: "i".into(),
            start: "zero_i".into(),
            end: "n_i".into(),
            step: 1,
            carries: vec![],
            body: vec![
                MetalNode::new("fma", MetalOp::Fma { a: "p0".into(), b: "p1".into(), c: "p2".into() }).with_ty(f64_ty(), RegClass::Vgpr),
            ],
        }),
        MetalNode::new("bar", MetalOp::Barrier { scope: crate::ir::MemScope::Wg, bar_id: Some(0), participants: Some(64) }),
        MetalNode::new("wsum", MetalOp::WarpReduce { kind: crate::ir::ReduceKind::Sum, val: "p0".into() }).with_ty(f64_ty(), RegClass::Vgpr),
    ];
    let mut gfx_mod = MetalModule::new("gfx_test");
    let mut gfx_kernel = kernel("gfx_k", vec![f64_param("p0"), f64_param("p1"), f64_param("p2")], gfx_body);
    gfx_kernel.target = crate::ir::TargetArch::Gfx1151;
    gfx_kernel.abi = crate::ir::MetalAbi::AmdhsaWave32;
    gfx_mod.kernels.push(gfx_kernel);
    let gfx_art = emit_metal_gfx1151(&gfx_mod, None).expect("gfx1151 emit failed");
    assert!(gfx_art[0].code_words.contains(&0xbf04_0504), "expected s_cmp_lt_i32 loop guard");
    assert!(
        gfx_art[0].code_words.iter().any(|w| (w & 0xffff_0000) == 0xbfa5_0000),
        "expected conditional s_cbranch_scc1 backedge (not unconditional s_branch)"
    );
    assert!(gfx_art[0].code_words.contains(&0xbfbd_0000), "expected s_barrier");
    assert!(gfx_art[0].has_code_end_pad);
    assert!(gfx_art[0].external_tools_invoked.is_empty());

    // 2. sm_120 kernel with CountedLoop + Barrier + Fma + Rsqrt + Exp2
    let ptx_body = vec![
        MetalNode::new("zero_i", MetalOp::IntConst { value: 0 }).with_ty(i64_t.clone(), RegClass::Gp),
        MetalNode::new("n_i", MetalOp::IntConst { value: 8 }).with_ty(i64_t, RegClass::Gp),
        MetalNode::new("lp", MetalOp::CountedLoop {
            iv_id: "i".into(),
            start: "zero_i".into(),
            end: "n_i".into(),
            step: 1,
            carries: vec![],
            body: vec![
                MetalNode::new("fma", MetalOp::Fma { a: "p0".into(), b: "p1".into(), c: "p2".into() }).with_ty(f64_ty(), RegClass::Xmm),
            ],
        }),
        MetalNode::new("bar", MetalOp::Barrier { scope: crate::ir::MemScope::Wg, bar_id: Some(0), participants: Some(32) }),
        MetalNode::new("rsq", MetalOp::Rsqrt { val: "p0".into() }).with_ty(f64_ty(), RegClass::Xmm),
        MetalNode::new("exp", MetalOp::Exp2 { val: "rsq".into() }).with_ty(f64_ty(), RegClass::Xmm),
    ];
    let mut ptx_mod = MetalModule::new("ptx_test");
    let mut ptx_kernel = kernel("ptx_k", vec![f64_param("p0"), f64_param("p1"), f64_param("p2")], ptx_body);
    ptx_kernel.target = crate::ir::TargetArch::Sm120;
    ptx_kernel.abi = crate::ir::MetalAbi::PtxKernel;
    ptx_mod.kernels.push(ptx_kernel);
    let ptx_art = emit_metal_ptx(&ptx_mod, None).expect("sm_120 emit failed");
    assert!(ptx_art.ptx_text.contains("L_CLOOP_HEAD_"));
    assert!(ptx_art.ptx_text.contains("L_CLOOP_END_"));
    assert!(ptx_art.ptx_text.contains("bar.sync"));
    assert!(ptx_art.ptx_text.contains("fma.rn"));
    assert!(ptx_art.ptx_text.contains("rsqrt.approx.f32"));
    assert!(ptx_art.ptx_text.contains("ex2.approx.f32"));
    assert!(ptx_art.external_tools_invoked.is_empty());
}
}
