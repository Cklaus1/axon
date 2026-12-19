//! Rattle-Inspired Down-to-the-Bytes Verification, Named Contracts & Bounds Elision
//! (`axon.metal.byte_proof/1`).
//!
//! Borrows the highest-leverage soundness mechanisms from Anthropic Rattle (Dec 2026) and adapts
//! them to Axon Metal's sub-millisecond, zero-LLVM, multi-target workflow:
//! 1. Named `requires` / `ensures` contract clauses + `#[total]` totality markers (`ContractSpec`).
//! 2. Proof-discharged slice bounds-check elision (`prove_bounds_elision`, Rattle `Vec::at` pattern).
//! 3. Independent x86-64 machine-code byte decoder & invariant verifier (`verify_x86_64_bytes`):
//!    checks opcode allowlist, CFI jump targets, callee-saved push/pop & RSP stack balance,
//!    AVX `vzeroupper`-before-`ret`, and `#[total]` CFG checks directly on emitted machine bytes.
//! 4. Explicit `VerdictAxioms` manifest (mirroring Rattle's `*.verdict.axioms` & `CLAIM.md`).
//! 5. Adversarial contract vacuity / mutation-kill checking (catches trivially weak `AlwaysTrue`
//!    or non-constraining contracts by mutating outputs and asserting rejection).
//! 6. Reference-spec twin equivalence via pure-Rust BV64 SMT (`smt::prove_bv64_equivalence_pure`)
//!    + CEGIS counterexamples + native `VerifiedSandbox` execution (`WrongAcc == 0`).
//! 7. Machine-actionable `ProofFixHint`s for 1-shot AI agent self-repair.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::emit::emit_metal_x86_64;
use crate::error::{MetalError, Result};
use crate::ir::{MetalKernel, MetalModule, MetalNode, MetalOp};
use crate::sandbox::{SandboxPolicy, VerifiedSandbox};
use crate::smt::{find_bv64_counterexample, prove_bv64_equivalence_pure};

pub const BYTE_PROOF_SCHEMA: &str = "axon.metal.byte_proof/1";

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
// 1. Named Contracts (`requires` / `ensures`), Totality & Bounds Elision
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContractKind {
    Requires,
    Ensures,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "pred", rename_all = "snake_case")]
pub enum ContractPred {
    /// Proves `0 <= idx_param < len_param` for slice/vector indexing (enables zero-overhead bounds elision).
    InSliceBounds { idx_param: String, len_param: String },
    /// Proves parameter is strictly non-zero (enables division/modulo trap elision).
    NonZero { param: String },
    /// Proves `param >= min`.
    GeConst { param: String, min: i64 },
    /// Proves `param <= max`.
    LeConst { param: String, max: i64 },
    /// Postcondition: return value lies in `[min, max]`.
    ResultInRange { min: i64, max: i64 },
    /// Postcondition: return value equals `a0 * a1 + a2` (or twin reference function).
    ResultMatchesTwin { twin_name: String },
    /// Postcondition: return value equals a specific affine formula `c0*p0 + c1*p1 + c2*p2 + bias`.
    ResultEqualsAffine { c0: i64, c1: i64, c2: i64, bias: i64 },
    /// Trivially vacuous predicate (`true`) — intentionally caught & rejected by mutation-kill check!
    AlwaysTrue,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractClause {
    pub kind: ContractKind,
    pub name: String,
    pub pred: ContractPred,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractSpec {
    pub kernel_name: String,
    pub is_total: bool,
    pub clauses: Vec<ContractClause>,
}

impl ContractSpec {
    pub fn new(kernel_name: impl Into<String>, is_total: bool) -> Self {
        Self {
            kernel_name: kernel_name.into(),
            is_total,
            clauses: Vec::new(),
        }
    }

    pub fn requires(mut self, name: impl Into<String>, pred: ContractPred) -> Self {
        self.clauses.push(ContractClause {
            kind: ContractKind::Requires,
            name: name.into(),
            pred,
        });
        self
    }

    pub fn ensures(mut self, name: impl Into<String>, pred: ContractPred) -> Self {
        self.clauses.push(ContractClause {
            kind: ContractKind::Ensures,
            name: name.into(),
            pred,
        });
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProofFixHint {
    pub code: String,
    pub message: String,
    pub suggested_patch: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundElisionProof {
    pub idx_param: String,
    pub len_param: String,
    pub elided: bool,
    pub discharging_clause: Option<String>,
    pub fix_hint: Option<ProofFixHint>,
}

/// Prove whether `contract` statically discharges `0 <= idx_param < len_param`, allowing
/// the backend to elide runtime slice bounds checks (mirroring Rattle's `Vec::at`).
pub fn prove_bounds_elision(
    contract: &ContractSpec,
    idx_param: &str,
    len_param: &str,
) -> BoundElisionProof {
    for c in &contract.clauses {
        if c.kind == ContractKind::Requires {
            if let ContractPred::InSliceBounds {
                idx_param: ip,
                len_param: lp,
            } = &c.pred
            {
                if ip == idx_param && lp == len_param {
                    return BoundElisionProof {
                        idx_param: idx_param.to_string(),
                        len_param: len_param.to_string(),
                        elided: true,
                        discharging_clause: Some(c.name.clone()),
                        fix_hint: None,
                    };
                }
            }
        }
    }
    BoundElisionProof {
        idx_param: idx_param.to_string(),
        len_param: len_param.to_string(),
        elided: false,
        discharging_clause: None,
        fix_hint: Some(ProofFixHint {
            code: "BOUNDS_PROOF_MISSING".into(),
            message: format!(
                "Cannot elide bounds check on `{idx_param} < {len_param}` without a matching `requires` clause"
            ),
            suggested_patch: format!(
                "requires in_bounds {{ {idx_param} < {len_param} }}"
            ),
        }),
    }
}

// ============================================================================
// 2. Explicit Verdict Axioms (`*.verdict.axioms` + Machine Threat Model)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerdictAxioms {
    pub axioms_used: Vec<String>,
    pub ffi_calls: Vec<String>,
    pub zero_axioms_pure: bool,
    pub assumed_env: Vec<String>,
}

fn collect_axioms(kernel: &MetalKernel) -> VerdictAxioms {
    let mut axioms = Vec::new();
    let mut ffi_calls = Vec::new();
    fn walk_nodes(nodes: &[MetalNode], ffi: &mut Vec<String>, ax: &mut Vec<String>) {
        for n in nodes {
            match &n.op {
                MetalOp::Call { callee, .. } => {
                    ffi.push(callee.clone());
                    ax.push(format!("ffi_contract:{callee}"));
                }
                MetalOp::If { then_body, else_body, .. } => {
                    walk_nodes(then_body, ffi, ax);
                    walk_nodes(else_body, ffi, ax);
                }
                MetalOp::Mask { body, .. }
                | MetalOp::Loop { body, .. }
                | MetalOp::CountedLoop { body, .. }
                | MetalOp::WhileMask { body, .. } => {
                    walk_nodes(body, ffi, ax);
                }
                _ => {}
            }
        }
    }
    walk_nodes(&kernel.body, &mut ffi_calls, &mut axioms);
    if kernel.fast_math {
        axioms.push("fast_math_reassociation".into());
    }
    let zero_axioms_pure = axioms.is_empty() && ffi_calls.is_empty();
    VerdictAxioms {
        axioms_used: axioms,
        ffi_calls,
        zero_axioms_pure,
        assumed_env: vec![
            "x86_64_sysv_abi".into(),
            "no_external_proc_mem_tamper".into(),
            "cpu_isa_matches_intel_amd_manual".into(),
        ],
    }
}

// ============================================================================
// 3. Independent x86-64 Machine-Code Decoder & Byte-Level Verifier
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteVerifyReport {
    pub passed: bool,
    pub bytes_len: usize,
    pub decoded_insn_count: usize,
    pub forbidden_opcodes: Vec<String>,
    pub stack_balanced: bool,
    pub rsp_delta_bytes: i64,
    pub callee_saved_pushes: usize,
    pub callee_saved_pops: usize,
    pub uses_avx_ymm_zmm: bool,
    pub avx_clean_before_ret: bool,
    pub cfi_targets_valid: bool,
    pub has_ret: bool,
    pub has_backward_jump: bool,
    pub total_check_ok: bool,
    pub fix_hints: Vec<ProofFixHint>,
}

fn modrm_extra_len(code: &[u8], modrm_pos: usize) -> Option<usize> {
    let modrm = *code.get(modrm_pos)?;
    let m = (modrm >> 6) & 0x03;
    let rm = modrm & 0x07;
    if m == 3 {
        return Some(1);
    }
    let mut len = 1usize;
    let mut has_sib = false;
    let mut sib_base = 0u8;
    if rm == 4 {
        has_sib = true;
        let sib = *code.get(modrm_pos + 1)?;
        sib_base = sib & 0x07;
        len += 1;
    }
    match m {
        0 => {
            if rm == 5 || (has_sib && sib_base == 5) {
                len += 4;
            }
        }
        1 => len += 1,
        2 => len += 4,
        _ => {}
    }
    if modrm_pos + len <= code.len() {
        Some(len)
    } else {
        None
    }
}

/// Independently decode raw x86-64 machine-code bytes and verify hardware/ABI/totality invariants
/// directly on the emitted binary stream (zero trust in the emitter).
pub fn verify_x86_64_bytes(code: &[u8], is_total: bool) -> ByteVerifyReport {
    let mut pc = 0usize;
    let mut insn_starts = BTreeSet::new();
    let mut jump_targets: Vec<(usize, isize)> = Vec::new();
    let mut forbidden_opcodes: Vec<String> = Vec::new();
    let mut fix_hints: Vec<ProofFixHint> = Vec::new();

    let mut decoded = 0usize;
    let mut push_stack: Vec<u8> = Vec::new();
    let mut callee_pushes = 0usize;
    let mut callee_pops = 0usize;
    let mut rsp_delta: i64 = 0;
    let mut uses_avx = false;
    let mut avx_dirty = false;
    let mut avx_clean_before_ret = true;
    let mut has_ret = false;
    let mut has_backward_jump = false;
    let mut decode_failed = false;

    while pc < code.len() {
        let start = pc;
        insn_starts.insert(start);
        decoded += 1;

        // 1. Legacy prefixes
        let mut pfx_66 = false;
        let mut pfx_f2 = false;
        let mut pfx_f3 = false;
        while pc < code.len() {
            match code[pc] {
                0x66 => {
                    pfx_66 = true;
                    pc += 1;
                }
                0xF2 => {
                    pfx_f2 = true;
                    pc += 1;
                }
                0xF3 => {
                    pfx_f3 = true;
                    pc += 1;
                }
                0x2E | 0x3E | 0x26 | 0x36 | 0x64 | 0x65 | 0x67 | 0xF0 => pc += 1,
                _ => break,
            }
        }
        if pc >= code.len() {
            decode_failed = true;
            break;
        }

        // 2. VEX 2-byte (C5), VEX 3-byte (C4), EVEX (62)
        if code[pc] == 0xC5 {
            if pc + 2 >= code.len() {
                decode_failed = true;
                break;
            }
            let b1 = code[pc + 1];
            let op = code[pc + 2];
            // vzeroupper = C5 F8 77
            if b1 == 0xF8 && op == 0x77 {
                avx_dirty = false;
                pc += 3;
                continue;
            }
            let l_bit = (b1 >> 2) & 1;
            if l_bit == 1 {
                uses_avx = true;
                avx_dirty = true;
            }
            let Some(mlen) = modrm_extra_len(code, pc + 3) else {
                decode_failed = true;
                break;
            };
            let imm = if matches!(op, 0xC2 | 0xC6 | 0x70 | 0x71 | 0x72 | 0x73) {
                1
            } else {
                0
            };
            if pc + 3 + mlen + imm > code.len() {
                decode_failed = true;
                break;
            }
            pc += 3 + mlen + imm;
            continue;
        }
        if code[pc] == 0xC4 {
            if pc + 3 >= code.len() {
                decode_failed = true;
                break;
            }
            let map = code[pc + 1] & 0x1F;
            let b2 = code[pc + 2];
            let op = code[pc + 3];
            let l_bit = (b2 >> 2) & 1;
            if l_bit == 1 {
                uses_avx = true;
                avx_dirty = true;
            }
            let Some(mlen) = modrm_extra_len(code, pc + 4) else {
                decode_failed = true;
                break;
            };
            let imm = if map == 3 || matches!(op, 0xC2 | 0xC6 | 0x70) {
                1
            } else {
                0
            };
            if pc + 4 + mlen + imm > code.len() {
                decode_failed = true;
                break;
            }
            pc += 4 + mlen + imm;
            continue;
        }
        if code[pc] == 0x62 {
            // EVEX: 4-byte prefix + 1 opcode + ModRM/SIB/disp (+ optional imm8)
            if pc + 5 >= code.len() {
                decode_failed = true;
                break;
            }
            uses_avx = true;
            avx_dirty = true;
            let map = code[pc + 1] & 0x03;
            let op = code[pc + 4];
            let Some(mlen) = modrm_extra_len(code, pc + 5) else {
                decode_failed = true;
                break;
            };
            let imm = if map == 3 || matches!(op, 0xC2 | 0xC6 | 0x70) {
                1
            } else {
                0
            };
            if pc + 5 + mlen + imm > code.len() {
                decode_failed = true;
                break;
            }
            pc += 5 + mlen + imm;
            continue;
        }

        // 3. Optional REX prefix (0x40..=0x4F)
        let mut rex: u8 = 0;
        if (0x40..=0x4F).contains(&code[pc]) {
            rex = code[pc];
            pc += 1;
            if pc >= code.len() {
                decode_failed = true;
                break;
            }
        }
        let rex_w = (rex & 0x08) != 0;
        let rex_b = (rex & 0x01) != 0;

        let op = code[pc];
        pc += 1;

        match op {
            // Forbidden privileged / escape instructions
            0xCD => {
                forbidden_opcodes.push(format!("int_imm8@0x{start:x}"));
                pc = (pc + 1).min(code.len());
            }
            0xF4 => {
                forbidden_opcodes.push(format!("hlt@0x{start:x}"));
            }
            0xFA | 0xFB => {
                forbidden_opcodes.push(format!("cli_sti@0x{start:x}"));
            }
            0xE4 | 0xE5 | 0xE6 | 0xE7 => {
                forbidden_opcodes.push(format!("port_io@0x{start:x}"));
                pc = (pc + 1).min(code.len());
            }
            0xEC | 0xED | 0xEE | 0xEF => {
                forbidden_opcodes.push(format!("port_io_dx@0x{start:x}"));
            }
            // NOP / CQO / CDQ / LEAVE
            0x90 | 0x99 | 0xC9 => {}
            // RET
            0xC3 => {
                has_ret = true;
                if avx_dirty {
                    avx_clean_before_ret = false;
                    fix_hints.push(ProofFixHint {
                        code: "AVX_DIRTY_AT_RET".into(),
                        message: format!(
                            "Emitted x86-64 byte stream returns at 0x{start:x} with dirty YMM/ZMM state (missing vzeroupper)"
                        ),
                        suggested_patch: "Insert MetalOp::VZeroUpper before MetalOp::Ret".into(),
                    });
                }
            }
            // PUSH r64 (50..=57)
            0x50..=0x57 => {
                let reg = (op - 0x50) | if rex_b { 8 } else { 0 };
                push_stack.push(reg);
                callee_pushes += 1;
                rsp_delta -= 8;
            }
            // POP r64 (58..=5F)
            0x58..=0x5F => {
                let reg = (op - 0x58) | if rex_b { 8 } else { 0 };
                callee_pops += 1;
                rsp_delta += 8;
                if push_stack.last().copied() == Some(reg) {
                    push_stack.pop();
                } else {
                    push_stack.push(0xFF); // mismatch sentinel
                }
            }
            // MOV r64, imm64 (B8..=BF with REX.W) or MOV r32, imm32
            0xB8..=0xBF => {
                let imm_len = if rex_w { 8 } else if pfx_66 { 2 } else { 4 };
                if pc + imm_len > code.len() {
                    decode_failed = true;
                    break;
                }
                pc += imm_len;
            }
            // Short Jcc (70..=7F) & JMP rel8 (EB)
            0x70..=0x7F | 0xEB => {
                if pc >= code.len() {
                    decode_failed = true;
                    break;
                }
                let rel = code[pc] as i8 as isize;
                pc += 1;
                let tgt = pc as isize + rel;
                if tgt <= start as isize {
                    has_backward_jump = true;
                }
                jump_targets.push((start, tgt));
            }
            // Near JMP rel32 (E9) & CALL rel32 (E8)
            0xE8 | 0xE9 => {
                if pc + 4 > code.len() {
                    decode_failed = true;
                    break;
                }
                let rel = i32::from_le_bytes([code[pc], code[pc + 1], code[pc + 2], code[pc + 3]])
                    as isize;
                pc += 4;
                let tgt = pc as isize + rel;
                if op == 0xE9 && tgt <= start as isize {
                    has_backward_jump = true;
                }
                jump_targets.push((start, tgt));
            }
            // ALU r/m, r & MOV r/m, r & LEA & TEST & CMP (ModRM only, no imm)
            0x01 | 0x03 | 0x09 | 0x0B | 0x21 | 0x23 | 0x29 | 0x2B | 0x31 | 0x33 | 0x39 | 0x3B
            | 0x63 | 0x84 | 0x85 | 0x88 | 0x89 | 0x8A | 0x8B | 0x8D => {
                let Some(mlen) = modrm_extra_len(code, pc) else {
                    decode_failed = true;
                    break;
                };
                pc += mlen;
            }
            // Group 1 r/m, imm8 (0x83) & Shift r/m, imm8 (0xC1) & IMUL r, r/m, imm8 (0x6B)
            0x83 | 0xC1 | 0x6B => {
                let modrm = match code.get(pc) {
                    Some(&b) => b,
                    None => {
                        decode_failed = true;
                        break;
                    }
                };
                let Some(mlen) = modrm_extra_len(code, pc) else {
                    decode_failed = true;
                    break;
                };
                if pc + mlen >= code.len() {
                    decode_failed = true;
                    break;
                }
                let imm8 = code[pc + mlen] as i8 as i64;
                // Track `sub rsp, imm8` (48 83 EC imm8) and `add rsp, imm8` (48 83 C4 imm8)
                if op == 0x83 && rex_w && !rex_b && (modrm & 0xC7) == 0xC4 {
                    let reg_op = (modrm >> 3) & 7;
                    if reg_op == 5 {
                        rsp_delta -= imm8;
                    } else if reg_op == 0 {
                        rsp_delta += imm8;
                    }
                }
                pc += mlen + 1;
            }
            // Group 1 r/m, imm32 (0x81) & MOV r/m, imm32 (0xC7) & IMUL r, r/m, imm32 (0x69)
            0x81 | 0xC7 | 0x69 => {
                let modrm = match code.get(pc) {
                    Some(&b) => b,
                    None => {
                        decode_failed = true;
                        break;
                    }
                };
                let Some(mlen) = modrm_extra_len(code, pc) else {
                    decode_failed = true;
                    break;
                };
                let imm_len = if pfx_66 && !rex_w { 2 } else { 4 };
                if pc + mlen + imm_len > code.len() {
                    decode_failed = true;
                    break;
                }
                if op == 0x81 && rex_w && !rex_b && imm_len == 4 && (modrm & 0xC7) == 0xC4 {
                    let imm32 = i32::from_le_bytes([
                        code[pc + mlen],
                        code[pc + mlen + 1],
                        code[pc + mlen + 2],
                        code[pc + mlen + 3],
                    ]) as i64;
                    let reg_op = (modrm >> 3) & 7;
                    if reg_op == 5 {
                        rsp_delta -= imm32;
                    } else if reg_op == 0 {
                        rsp_delta += imm32;
                    }
                }
                pc += mlen + imm_len;
            }
            // Shift by CL (0xD3) & Group 3 (0xF7: TEST/NOT/NEG/MUL/IMUL/DIV/IDIV) & Group 5 (0xFF)
            0xD3 | 0xD1 => {
                let Some(mlen) = modrm_extra_len(code, pc) else {
                    decode_failed = true;
                    break;
                };
                pc += mlen;
            }
            0xF7 => {
                let modrm = match code.get(pc) {
                    Some(&b) => b,
                    None => {
                        decode_failed = true;
                        break;
                    }
                };
                let Some(mlen) = modrm_extra_len(code, pc) else {
                    decode_failed = true;
                    break;
                };
                let reg_op = (modrm >> 3) & 7;
                let imm_len = if reg_op == 0 || reg_op == 1 { 4 } else { 0 };
                if pc + mlen + imm_len > code.len() {
                    decode_failed = true;
                    break;
                }
                pc += mlen + imm_len;
            }
            0xFF => {
                let modrm = match code.get(pc) {
                    Some(&b) => b,
                    None => {
                        decode_failed = true;
                        break;
                    }
                };
                let reg_op = (modrm >> 3) & 7;
                if reg_op == 2 || reg_op == 4 {
                    forbidden_opcodes.push(format!("indirect_branch_ff/{reg_op}@0x{start:x}"));
                }
                let Some(mlen) = modrm_extra_len(code, pc) else {
                    decode_failed = true;
                    break;
                };
                pc += mlen;
            }
            // Two-byte escape 0x0F
            0x0F => {
                if pc >= code.len() {
                    decode_failed = true;
                    break;
                }
                let op2 = code[pc];
                pc += 1;
                match op2 {
                    // Forbidden kernel/MSR instructions
                    0x05 => forbidden_opcodes.push(format!("syscall@0x{start:x}")),
                    0x07 => forbidden_opcodes.push(format!("sysret@0x{start:x}")),
                    0x30 => forbidden_opcodes.push(format!("wrmsr@0x{start:x}")),
                    0x32 => forbidden_opcodes.push(format!("rdmsr@0x{start:x}")),
                    0x34 => forbidden_opcodes.push(format!("sysenter@0x{start:x}")),
                    0x0B => forbidden_opcodes.push(format!("ud2@0x{start:x}")),
                    // Near Jcc rel32 (0F 80..=8F)
                    0x80..=0x8F => {
                        if pc + 4 > code.len() {
                            decode_failed = true;
                            break;
                        }
                        let rel = i32::from_le_bytes([
                            code[pc],
                            code[pc + 1],
                            code[pc + 2],
                            code[pc + 3],
                        ]) as isize;
                        pc += 4;
                        let tgt = pc as isize + rel;
                        if tgt <= start as isize {
                            has_backward_jump = true;
                        }
                        jump_targets.push((start, tgt));
                    }
                    // 3-byte escapes 0F 38 / 0F 3A
                    0x38 => {
                        if pc >= code.len() {
                            decode_failed = true;
                            break;
                        }
                        pc += 1;
                        let Some(mlen) = modrm_extra_len(code, pc) else {
                            decode_failed = true;
                            break;
                        };
                        pc += mlen;
                    }
                    0x3A => {
                        if pc >= code.len() {
                            decode_failed = true;
                            break;
                        }
                        pc += 1;
                        let Some(mlen) = modrm_extra_len(code, pc) else {
                            decode_failed = true;
                            break;
                        };
                        if pc + mlen >= code.len() {
                            decode_failed = true;
                            break;
                        }
                        pc += mlen + 1;
                    }
                    // SSE/CMOV/SETcc/IMUL/MOVZX/MOVSX/NOP-ModRM
                    0x10 | 0x11 | 0x1F | 0x28 | 0x29 | 0x2A | 0x2C | 0x2E | 0x2F | 0x40..=0x4F
                    | 0x51..=0x5F | 0x6E | 0x7E | 0x90..=0x9F | 0xAF | 0xB6 | 0xB7 | 0xBE | 0xBF
                    | 0xD6 | 0xEF => {
                        let _ = (pfx_f2, pfx_f3);
                        let Some(mlen) = modrm_extra_len(code, pc) else {
                            decode_failed = true;
                            break;
                        };
                        pc += mlen;
                    }
                    0xC2 | 0xC6 | 0x70 => {
                        let Some(mlen) = modrm_extra_len(code, pc) else {
                            decode_failed = true;
                            break;
                        };
                        if pc + mlen >= code.len() {
                            decode_failed = true;
                            break;
                        }
                        pc += mlen + 1;
                    }
                    _ => {
                        forbidden_opcodes.push(format!("unmodeled_0f_{op2:02x}@0x{start:x}"));
                        decode_failed = true;
                        break;
                    }
                }
            }
            _ => {
                forbidden_opcodes.push(format!("unmodeled_op_{op:02x}@0x{start:x}"));
                decode_failed = true;
                break;
            }
        }
    }

    let cfi_targets_valid = jump_targets
        .iter()
        .all(|&(_, tgt)| tgt >= 0 && insn_starts.contains(&(tgt as usize)));
    if !cfi_targets_valid {
        fix_hints.push(ProofFixHint {
            code: "CFI_TARGET_INVALID".into(),
            message: "Relative jump target lands outside function bounds or mid-instruction".into(),
            suggested_patch: "Re-emit structured control flow via emit_metal_x86_64".into(),
        });
    }

    let stack_balanced = push_stack.is_empty() && rsp_delta == 0;
    if !stack_balanced {
        fix_hints.push(ProofFixHint {
            code: "STACK_UNBALANCED".into(),
            message: format!(
                "Unbalanced stack/callee-saved frame: pushes={callee_pushes}, pops={callee_pops}, rsp_delta={rsp_delta}"
            ),
            suggested_patch: "Balance prologue/epilogue callee-saved push/pop and RSP allocation".into(),
        });
    }

    if !forbidden_opcodes.is_empty() {
        fix_hints.push(ProofFixHint {
            code: "FORBIDDEN_OPCODE".into(),
            message: format!("Disallowed x86-64 opcodes in binary: {:?}", forbidden_opcodes),
            suggested_patch: "Remove privileged/syscall/unmodeled instructions from kernel body".into(),
        });
    }

    // For strict totality on raw bytes: loop-free functions are trivially total; backward jumps
    // require explicit counted-loop discharge at the module level (checked in certify_x86_64_module).
    let total_check_ok = !is_total || !has_backward_jump;
    if !total_check_ok {
        fix_hints.push(ProofFixHint {
            code: "TOTALITY_BACKEDGE_UNPROVED".into(),
            message: "Function marked `#[total]` contains an unproved backward jump in raw bytes".into(),
            suggested_patch: "Use bounded `MetalOp::CountedLoop` or add a strictly decreasing loop measure".into(),
        });
    }

    let passed = !decode_failed
        && decoded > 0
        && has_ret
        && forbidden_opcodes.is_empty()
        && stack_balanced
        && avx_clean_before_ret
        && cfi_targets_valid
        && total_check_ok;

    ByteVerifyReport {
        passed,
        bytes_len: code.len(),
        decoded_insn_count: decoded,
        forbidden_opcodes,
        stack_balanced,
        rsp_delta_bytes: rsp_delta,
        callee_saved_pushes: callee_pushes,
        callee_saved_pops: callee_pops,
        uses_avx_ymm_zmm: uses_avx,
        avx_clean_before_ret,
        cfi_targets_valid,
        has_ret,
        has_backward_jump,
        total_check_ok,
        fix_hints,
    }
}

// ============================================================================
// 4. End-to-End Down-to-the-Bytes `ByteProofCertificate` (`axon.metal.byte_proof/1`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteProofCertificate {
    pub schema: String,
    pub kernel_name: String,
    pub passed: bool,
    pub dag_sha256: String,
    pub binary_sha256: String,
    pub certificate_sha256: String,
    pub byte_report: ByteVerifyReport,
    pub bounds_elisions: Vec<BoundElisionProof>,
    pub contracts_discharged: Vec<String>,
    pub smt_equivalent: Option<bool>,
    pub cegis_counterexample: Option<Vec<i64>>,
    pub wrong_acc: u64,
    pub vacuity_mutation_killed: bool,
    pub verdict_axioms: VerdictAxioms,
    pub fix_hints: Vec<ProofFixHint>,
}

fn eval_requires(contract: &ContractSpec, param_names: &[String], args: &[i64]) -> bool {
    let val_of = |name: &str| -> Option<i64> {
        param_names
            .iter()
            .position(|p| p == name)
            .and_then(|i| args.get(i).copied())
    };
    for c in &contract.clauses {
        if c.kind != ContractKind::Requires {
            continue;
        }
        let ok = match &c.pred {
            ContractPred::InSliceBounds { idx_param, len_param } => {
                match (val_of(idx_param), val_of(len_param)) {
                    (Some(i), Some(l)) => i >= 0 && i < l,
                    _ => false,
                }
            }
            ContractPred::NonZero { param } => val_of(param).map_or(false, |v| v != 0),
            ContractPred::GeConst { param, min } => val_of(param).map_or(false, |v| v >= *min),
            ContractPred::LeConst { param, max } => val_of(param).map_or(false, |v| v <= *max),
            ContractPred::AlwaysTrue => true,
            _ => true,
        };
        if !ok {
            return false;
        }
    }
    true
}

fn eval_ensures_pred(pred: &ContractPred, args: &[i64], out: i64, twin_out: Option<i64>) -> bool {
    let a0 = args.first().copied().unwrap_or(0);
    let a1 = args.get(1).copied().unwrap_or(0);
    let a2 = args.get(2).copied().unwrap_or(0);
    match pred {
        ContractPred::ResultInRange { min, max } => out >= *min && out <= *max,
        ContractPred::ResultEqualsAffine { c0, c1, c2, bias } => {
            let expected = c0
                .wrapping_mul(a0)
                .wrapping_add(c1.wrapping_mul(a1))
                .wrapping_add(c2.wrapping_mul(a2))
                .wrapping_add(*bias);
            out == expected
        }
        ContractPred::ResultMatchesTwin { .. } => twin_out.map_or(false, |t| out == t),
        ContractPred::AlwaysTrue => true,
        _ => true,
    }
}

/// Compile `module` via zero-LLVM `emit_metal_x86_64`, independently verify the raw emitted
/// x86-64 bytes, discharge named `requires`/`ensures` + twin BV64 SMT equivalence + live
/// `VerifiedSandbox` parity (`WrongAcc == 0`), run adversarial mutation-kill vacuity checking,
/// and return a cryptographically hashed [`ByteProofCertificate`].
pub fn certify_x86_64_module(
    module: &MetalModule,
    contract: &ContractSpec,
    twin_module: Option<&MetalModule>,
) -> Result<ByteProofCertificate> {
    let kernel = module
        .kernels
        .iter()
        .find(|k| k.name == contract.kernel_name)
        .ok_or_else(|| MetalError::EmitError {
            target: "x86_64".into(),
            msg: format!("kernel `{}` not found in module", contract.kernel_name),
        })?;

    let dag_sha256 = module.dag_sha256();
    let emitted = emit_metal_x86_64(module, None)?;
    let binary_sha256 = emitted.binary_sha256.clone();
    let byte_report = verify_x86_64_bytes(&emitted.artifact.code, contract.is_total);
    let verdict_axioms = collect_axioms(kernel);
    let mut fix_hints = byte_report.fix_hints.clone();

    // 1. Collect all bounds-elision proofs declared in `requires`
    let mut bounds_elisions = Vec::new();
    for c in &contract.clauses {
        if c.kind == ContractKind::Requires {
            if let ContractPred::InSliceBounds { idx_param, len_param } = &c.pred {
                bounds_elisions.push(prove_bounds_elision(contract, idx_param, len_param));
            }
        }
    }

    // 2. Twin BV64 SMT symbolic equivalence + CEGIS counterexample (if twin provided)
    let mut smt_equivalent = None;
    let mut cegis_counterexample = None;
    if let Some(twin_mod) = twin_module {
        if let Some(twin_k) = twin_mod.kernels.first() {
            let eq = prove_bv64_equivalence_pure(twin_k, kernel)?;
            smt_equivalent = Some(eq);
            if !eq {
                cegis_counterexample = find_bv64_counterexample(twin_k, kernel)?;
                fix_hints.push(ProofFixHint {
                    code: "TWIN_SMT_MISMATCH".into(),
                    message: format!(
                        "Kernel `{}` disagrees with twin `{}` (CEGIS counterexample: {:?})",
                        kernel.name, twin_k.name, cegis_counterexample
                    ),
                    suggested_patch: "Align arithmetic/bit-width lowering with reference twin kernel"
                        .into(),
                });
            }
        }
    }

    // 3. Execute real emitted bytes inside VerifiedSandbox across boundary inputs
    let mut wrong_acc = 0u64;
    let mut contracts_discharged = Vec::new();
    let mut vacuity_killed_any = false;
    let has_ensures = contract
        .clauses
        .iter()
        .any(|c| c.kind == ContractKind::Ensures);

    let sandbox = VerifiedSandbox::compile(module, &SandboxPolicy::default())?;
    let twin_sandbox = match twin_module.and_then(|tm| tm.kernels.first().map(|k| (tm, k.name.clone()))) {
        Some((tm, kname)) => Some((
            VerifiedSandbox::compile(tm, &SandboxPolicy::default())?,
            kname,
        )),
        None => None,
    };

    let param_names: Vec<String> = kernel.params.iter().map(|p| p.name.clone()).collect();
    let arity = kernel.params.len();
    let samples: Vec<Vec<i64>> = match arity {
        1 => vec![vec![0], vec![1], vec![-1], vec![7], vec![42], vec![1024]],
        2 => vec![
            vec![0, 1],
            vec![1, 4],
            vec![3, 8],
            vec![5, 16],
            vec![-3, 10],
            vec![12, 13],
        ],
        3 => vec![
            vec![0, 1, 2],
            vec![2, 3, 5],
            vec![-4, 7, 11],
            vec![9, 10, -1],
            vec![100, 2, 3],
        ],
        _ => vec![],
    };

    let call_sandbox = |sb: &VerifiedSandbox, name: &str, args: &[i64]| -> Result<i64> {
        match args.len() {
            1 => sb.call_i64(name, args[0]),
            2 => sb.call_i64_2(name, args[0], args[1]),
            3 => sb.call_i64_3(name, args[0], args[1], args[2]),
            _ => Ok(0),
        }
    };

    let mut valid_cases = 0usize;
    let mut ensures_ok: Vec<bool> = contract
        .clauses
        .iter()
        .map(|_| true)
        .collect();

    for args in &samples {
        if !eval_requires(contract, &param_names, args) {
            continue;
        }
        valid_cases += 1;
        let out = call_sandbox(&sandbox, &kernel.name, args)?;
        let twin_out = match &twin_sandbox {
            Some((tsb, tname)) => Some(call_sandbox(tsb, tname, args)?),
            None => None,
        };
        if let Some(tout) = twin_out {
            if out != tout {
                wrong_acc += 1;
            }
        }
        for (ci, clause) in contract.clauses.iter().enumerate() {
            if clause.kind != ContractKind::Ensures {
                continue;
            }
            if !eval_ensures_pred(&clause.pred, args, out, twin_out) {
                ensures_ok[ci] = false;
                wrong_acc += 1;
            }
            // Adversarial vacuity mutation-kill check (Rattle SKILL.md L222):
            // Flip output bit 0 AND add a large perturbation; a non-vacuous contract MUST reject
            // at least one corrupted body output!
            let mutated_a = out ^ 1;
            let mutated_b = out.wrapping_add(1_000_003);
            if !eval_ensures_pred(&clause.pred, args, mutated_a, twin_out)
                || !eval_ensures_pred(&clause.pred, args, mutated_b, twin_out)
            {
                vacuity_killed_any = true;
            }
        }
    }

    for (ci, clause) in contract.clauses.iter().enumerate() {
        if clause.kind == ContractKind::Requires {
            contracts_discharged.push(format!("requires:{}", clause.name));
        } else if ensures_ok[ci] && !matches!(clause.pred, ContractPred::AlwaysTrue) {
            contracts_discharged.push(format!("ensures:{}", clause.name));
        }
    }

    let has_always_true = contract
        .clauses
        .iter()
        .any(|c| c.kind == ContractKind::Ensures && matches!(c.pred, ContractPred::AlwaysTrue));
    let vacuity_mutation_killed = (!has_ensures || (vacuity_killed_any && valid_cases > 0))
        && !has_always_true;
    if !vacuity_mutation_killed {
        fix_hints.push(ProofFixHint {
            code: "VACUOUS_CONTRACT".into(),
            message: "Ensures contract failed adversarial mutation-kill check (trivially weak / AlwaysTrue)".into(),
            suggested_patch: "Strengthen `ensures` clause to constrain result against inputs or reference twin".into(),
        });
    }

    let passed = byte_report.passed
        && wrong_acc == 0
        && smt_equivalent.unwrap_or(true)
        && vacuity_mutation_killed;

    let cert_material = format!(
        "{BYTE_PROOF_SCHEMA}|{}|{dag_sha256}|{binary_sha256}|{passed}|{wrong_acc}|{vacuity_mutation_killed}",
        kernel.name
    );
    let certificate_sha256 = sha256_hex(cert_material.as_bytes());

    Ok(ByteProofCertificate {
        schema: BYTE_PROOF_SCHEMA.into(),
        kernel_name: kernel.name.clone(),
        passed,
        dag_sha256,
        binary_sha256,
        certificate_sha256,
        byte_report,
        bounds_elisions,
        contracts_discharged,
        smt_equivalent,
        cegis_counterexample,
        wrong_acc,
        vacuity_mutation_killed,
        verdict_axioms,
        fix_hints,
    })
}

// ============================================================================
// 5. Wave R3A — Pass-2 Rattle Improvements (#1, #2, #3, #4, #8 + Red-Team)
// ============================================================================

/// #1: Structured optimization fallback telemetry (mirrors Rattle `backend/fallback/`).
/// Feeds missed-optimization reasons directly into `desktop_rsi` / `SuperoptKnowledgeBase`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptFallback {
    pub kernel: String,
    pub node_id: String,
    pub pass: String,
    pub reason: String,
    pub rsi_action: String,
}

/// Inspect a `MetalModule` and report every optimization fallback opportunity.
pub fn collect_opt_fallbacks(module: &MetalModule) -> Vec<OptFallback> {
    let mut out = Vec::new();
    for k in &module.kernels {
        let mut has_call = false;
        fn scan_nodes(
            kname: &str,
            nodes: &[MetalNode],
            has_call: &mut bool,
            out: &mut Vec<OptFallback>,
        ) {
            for n in nodes {
                match &n.op {
                    MetalOp::Call { callee, .. } => {
                        *has_call = true;
                        out.push(OptFallback {
                            kernel: kname.into(),
                            node_id: n.id.clone(),
                            pass: "inline_and_vectorize".into(),
                            reason: format!("opaque call `{callee}` blocks loop vectorization and leaf-frame elision"),
                            rsi_action: format!("inline_or_specialize:{callee}"),
                        });
                    }
                    MetalOp::Div { .. } | MetalOp::Rem { .. } => {
                        out.push(OptFallback {
                            kernel: kname.into(),
                            node_id: n.id.clone(),
                            pass: "strength_reduce".into(),
                            reason: "runtime division/modulo in hot path (high latency, non-CT)".into(),
                            rsi_action: "replace_div_with_magic_mul_shift".into(),
                        });
                    }
                    MetalOp::Loop { body, .. } | MetalOp::WhileMask { body, .. } => {
                        out.push(OptFallback {
                            kernel: kname.into(),
                            node_id: n.id.clone(),
                            pass: "loop_vectorize".into(),
                            reason: "unbounded loop lacks static trip count for SIMD unroll".into(),
                            rsi_action: "lower_to_counted_loop_or_tile".into(),
                        });
                        scan_nodes(kname, body, has_call, out);
                    }
                    MetalOp::CountedLoop { body, .. } | MetalOp::Mask { body, .. } => {
                        scan_nodes(kname, body, has_call, out);
                    }
                    MetalOp::If { then_body, else_body, .. } => {
                        scan_nodes(kname, then_body, has_call, out);
                        scan_nodes(kname, else_body, has_call, out);
                    }
                    _ => {}
                }
            }
        }
        scan_nodes(&k.name, &k.body, &mut has_call, &mut out);
        if !k.no_frame && !has_call && k.body.len() <= 32 {
            out.push(OptFallback {
                kernel: k.name.clone(),
                node_id: "<prologue>".into(),
                pass: "frame_elision".into(),
                reason: "small leaf kernel uses full frame prologue instead of `no_frame = true`".into(),
                rsi_action: "set_no_frame_true".into(),
            });
        }
        if let Some(vgpr) = k.vgpr_limit {
            if vgpr > 64 {
                out.push(OptFallback {
                    kernel: k.name.clone(),
                    node_id: "<regalloc>".into(),
                    pass: "occupancy_regalloc".into(),
                    reason: format!("high VGPR limit ({vgpr} > 64) reduces GPU wave occupancy"),
                    rsi_action: "reduce_live_ranges_or_rematerialize".into(),
                });
            }
        }
    }
    out
}

/// #2: Per-function specialization fuel budget (mirrors Rattle `quick-specialize` fuel).
/// Prevents monomorphization / code-size blowups (e.g. Wave P9 144-way expansion regression).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpecializationFuelPolicy {
    pub max_specializations_per_fn: usize,
    pub max_inlined_nodes: usize,
    pub max_code_growth_x: f64,
}

impl Default for SpecializationFuelPolicy {
    fn default() -> Self {
        Self {
            max_specializations_per_fn: 8,
            max_inlined_nodes: 256,
            max_code_growth_x: 3.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpecializationFuelReport {
    pub fn_name: String,
    pub within_budget: bool,
    pub fallback_to_baseline: bool,
    pub code_growth_x: f64,
    pub reason: Option<String>,
    pub fix_hint: Option<ProofFixHint>,
}

pub fn check_specialization_fuel(
    fn_name: &str,
    specialized_copies: usize,
    inlined_nodes: usize,
    specialized_bytes: usize,
    baseline_bytes: usize,
    policy: &SpecializationFuelPolicy,
) -> SpecializationFuelReport {
    let base = baseline_bytes.max(1) as f64;
    let growth = (specialized_bytes as f64) / base;
    let reason = if specialized_copies > policy.max_specializations_per_fn {
        Some(format!(
            "specialized copies ({specialized_copies}) exceed fuel cap ({})",
            policy.max_specializations_per_fn
        ))
    } else if inlined_nodes > policy.max_inlined_nodes {
        Some(format!(
            "inlined nodes ({inlined_nodes}) exceed fuel cap ({})",
            policy.max_inlined_nodes
        ))
    } else if growth > policy.max_code_growth_x {
        Some(format!(
            "code growth ({growth:.2}x) exceeds cap ({:.2}x)",
            policy.max_code_growth_x
        ))
    } else {
        None
    };

    let within = reason.is_none();
    let fix_hint = reason.as_ref().map(|r| ProofFixHint {
        code: "SPECIALIZATION_FUEL_EXCEEDED".into(),
        message: format!("`{fn_name}` exceeded specialization fuel: {r}"),
        suggested_patch: "Route cold instantiations through unified-ABI baseline codegen".into(),
    });
    SpecializationFuelReport {
        fn_name: fn_name.into(),
        within_budget: within,
        fallback_to_baseline: !within,
        code_growth_x: (growth * 100.0).round() / 100.0,
        reason,
        fix_hint,
    }
}

/// #3: Static Whole-Program Call-Graph Stack-Depth Prover (mirrors Rattle `tools/stack-depth/`).
/// Proves `max_stack_bytes <= stack_budget_bytes` statically (closing stack-overflow vacuity).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecursionBound {
    pub cycle: Vec<String>,
    pub max_depth: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackDepthReport {
    pub passed: bool,
    pub max_stack_bytes: usize,
    pub stack_budget_bytes: usize,
    pub deepest_chain: Vec<String>,
    pub per_kernel_frame_bytes: BTreeMap<String, usize>,
    pub unannotated_cycles: Vec<Vec<String>>,
    pub indirect_calls: Vec<String>,
    pub fix_hints: Vec<ProofFixHint>,
}

fn estimate_kernel_frame_bytes(k: &MetalKernel) -> (usize, Vec<String>, Vec<String>) {
    let mut callees = Vec::new();
    let mut indirect = Vec::new();
    let mut local_slots = 0usize;
    fn walk(
        nodes: &[MetalNode],
        callees: &mut Vec<String>,
        indirect: &mut Vec<String>,
        slots: &mut usize,
    ) {
        for n in nodes {
            *slots += 1;
            match &n.op {
                MetalOp::Call { callee, .. } => {
                    if callee.starts_with('*') || callee.contains("dyn ") {
                        indirect.push(callee.clone());
                    } else {
                        callees.push(callee.clone());
                    }
                }
                MetalOp::If { then_body, else_body, .. } => {
                    walk(then_body, callees, indirect, slots);
                    walk(else_body, callees, indirect, slots);
                }
                MetalOp::Mask { body, .. }
                | MetalOp::Loop { body, .. }
                | MetalOp::CountedLoop { body, .. }
                | MetalOp::WhileMask { body, .. } => {
                    walk(body, callees, indirect, slots);
                }
                _ => {}
            }
        }
    }
    walk(&k.body, &mut callees, &mut indirect, &mut local_slots);
    // Conservative SysV 16-byte-aligned frame estimate: return addr (8B) + optional rbp/spills
    let raw = if k.no_frame && callees.is_empty() {
        8
    } else {
        let spill_bytes = local_slots.saturating_sub(6) * 8;
        let base = 16 + spill_bytes + (k.vgpr_limit.unwrap_or(0) as usize) * 4;
        ((base + 15) / 16) * 16
    };
    (raw, callees, indirect)
}

pub fn prove_stack_depth(
    module: &MetalModule,
    stack_budget_bytes: usize,
    recursion_bounds: &[RecursionBound],
) -> StackDepthReport {
    let mut frame_bytes: BTreeMap<String, usize> = BTreeMap::new();
    let mut adj: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut indirect_calls = Vec::new();

    for k in &module.kernels {
        let (fb, callees, ind) = estimate_kernel_frame_bytes(k);
        frame_bytes.insert(k.name.clone(), fb);
        adj.insert(k.name.clone(), callees);
        for ic in ind {
            indirect_calls.push(format!("{}:{ic}", k.name));
        }
    }

    let mut unannotated_cycles: Vec<Vec<String>> = Vec::new();
    let mut best_depth = 0usize;
    let mut best_chain: Vec<String> = Vec::new();

    fn find_bound(cycle: &[String], bounds: &[RecursionBound]) -> Option<usize> {
        let cset: BTreeSet<&str> = cycle.iter().map(|s| s.as_str()).collect();
        for b in bounds {
            let bset: BTreeSet<&str> = b.cycle.iter().map(|s| s.as_str()).collect();
            if bset == cset {
                return Some(b.max_depth);
            }
        }
        None
    }

    fn dfs(
        cur: &str,
        frame_bytes: &BTreeMap<String, usize>,
        adj: &BTreeMap<String, Vec<String>>,
        bounds: &[RecursionBound],
        path: &mut Vec<String>,
        acc_bytes: usize,
        best_depth: &mut usize,
        best_chain: &mut Vec<String>,
        unannotated: &mut Vec<Vec<String>>,
    ) {
        let cur_frame = *frame_bytes.get(cur).unwrap_or(&64);
        let next_bytes = acc_bytes.saturating_add(cur_frame);
        path.push(cur.to_string());
        if next_bytes > *best_depth {
            *best_depth = next_bytes;
            *best_chain = path.clone();
        }
        if let Some(callees) = adj.get(cur) {
            for callee in callees {
                if let Some(pos) = path.iter().position(|n| n == callee) {
                    let cyc: Vec<String> = path[pos..].to_vec();
                    if let Some(max_d) = find_bound(&cyc, bounds) {
                        let cyc_frame: usize = cyc
                            .iter()
                            .map(|n| *frame_bytes.get(n).unwrap_or(&64))
                            .sum();
                        let total = next_bytes.saturating_add(cyc_frame.saturating_mul(max_d.saturating_sub(1)));
                        if total > *best_depth {
                            *best_depth = total;
                            *best_chain = path.clone();
                        }
                    } else if !unannotated.contains(&cyc) {
                        unannotated.push(cyc);
                    }
                } else {
                    dfs(
                        callee,
                        frame_bytes,
                        adj,
                        bounds,
                        path,
                        next_bytes,
                        best_depth,
                        best_chain,
                        unannotated,
                    );
                }
            }
        }
        path.pop();
    }

    for k in &module.kernels {
        let mut path = Vec::new();
        dfs(
            &k.name,
            &frame_bytes,
            &adj,
            recursion_bounds,
            &mut path,
            0,
            &mut best_depth,
            &mut best_chain,
            &mut unannotated_cycles,
        );
    }

    let mut fix_hints = Vec::new();
    if !unannotated_cycles.is_empty() {
        fix_hints.push(ProofFixHint {
            code: "UNBOUNDED_RECURSION_CYCLE".into(),
            message: format!("Call graph contains unannotated recursion cycle(s): {:?}", unannotated_cycles),
            suggested_patch: "Add explicit `RecursionBound { cycle, max_depth }` or convert recursion to CountedLoop".into(),
        });
    }
    if !indirect_calls.is_empty() {
        fix_hints.push(ProofFixHint {
            code: "INDIRECT_CALL_UNBOUNDED_STACK".into(),
            message: format!("Indirect calls prevent static stack proof: {:?}", indirect_calls),
            suggested_patch: "Devirtualize call target or declare closed dispatch set".into(),
        });
    }
    if best_depth > stack_budget_bytes {
        fix_hints.push(ProofFixHint {
            code: "STACK_BUDGET_EXCEEDED".into(),
            message: format!(
                "Proven max stack depth ({best_depth} B) exceeds budget ({stack_budget_bytes} B) along {:?}",
                best_chain
            ),
            suggested_patch: "Reduce frame size / recursion bound or mark leaf helpers `no_frame = true`".into(),
        });
    }

    let passed = unannotated_cycles.is_empty()
        && indirect_calls.is_empty()
        && best_depth <= stack_budget_bytes;

    StackDepthReport {
        passed,
        max_stack_bytes: best_depth,
        stack_budget_bytes,
        deepest_chain: best_chain,
        per_kernel_frame_bytes: frame_bytes,
        unannotated_cycles,
        indirect_calls,
        fix_hints,
    }
}

/// #4: Anti-Misleading-Contract Static Linter (catches Rattle `THREAT_MODEL_DETAILS.md` traps).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractLintFinding {
    pub code: String,
    pub clause_name: String,
    pub message: String,
    pub suggested_patch: String,
}

fn has_shadowing_uppercase_pattern(text: &str) -> bool {
    let words: Vec<&str> = text
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '.' && c != ':')
        .filter(|w| !w.is_empty())
        .collect();
    for pair in words.windows(2) {
        if matches!(pair[0], "Some" | "Ok" | "Err") {
            let rhs = pair[1];
            let all_upper = rhs.len() >= 2
                && rhs.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
                && rhs.chars().any(|c| c.is_ascii_uppercase());
            if all_upper && !rhs.contains('.') && !rhs.contains("::") {
                return true;
            }
        }
    }
    false
}

/// Lint both structured `ContractSpec` clauses and optional raw `(clause_name, clause_text)` pairs.
pub fn lint_contract(
    kernel: &MetalKernel,
    contract: &ContractSpec,
    raw_clause_texts: &[(String, String)],
) -> Vec<ContractLintFinding> {
    let mut findings = Vec::new();
    let param_set: BTreeSet<&str> = kernel.params.iter().map(|p| p.name.as_str()).collect();
    let mut seen_names: BTreeSet<String> = BTreeSet::new();
    let mut lower_bounds: BTreeMap<String, i64> = BTreeMap::new();
    let mut upper_bounds: BTreeMap<String, i64> = BTreeMap::new();

    for c in &contract.clauses {
        let key = format!("{:?}:{}", c.kind, c.name);
        if !seen_names.insert(key) {
            findings.push(ContractLintFinding {
                code: "DUPLICATE_CLAUSE_NAME".into(),
                clause_name: c.name.clone(),
                message: format!("Duplicate contract clause name `{}`", c.name),
                suggested_patch: "Use unique clause names so proofs and diagnostics address each obligation unambiguously".into(),
            });
        }
        match &c.pred {
            ContractPred::InSliceBounds { idx_param, len_param } => {
                for p in [idx_param, len_param] {
                    if !param_set.contains(p.as_str()) {
                        findings.push(ContractLintFinding {
                            code: "UNKNOWN_CONTRACT_PARAM".into(),
                            clause_name: c.name.clone(),
                            message: format!("Parameter `{p}` in `{}` does not exist on kernel `{}` (makes requires unsatisfiable)", c.name, kernel.name),
                            suggested_patch: format!("Rename `{p}` to one of {:?}", param_set),
                        });
                    }
                }
            }
            ContractPred::NonZero { param } => {
                if !param_set.contains(param.as_str()) {
                    findings.push(ContractLintFinding {
                        code: "UNKNOWN_CONTRACT_PARAM".into(),
                        clause_name: c.name.clone(),
                        message: format!("Parameter `{param}` not found on kernel `{}`", kernel.name),
                        suggested_patch: format!("Use an actual parameter from {:?}", param_set),
                    });
                }
            }
            ContractPred::GeConst { param, min } => {
                if !param_set.contains(param.as_str()) {
                    findings.push(ContractLintFinding {
                        code: "UNKNOWN_CONTRACT_PARAM".into(),
                        clause_name: c.name.clone(),
                        message: format!("Parameter `{param}` not found on kernel `{}`", kernel.name),
                        suggested_patch: format!("Use an actual parameter from {:?}", param_set),
                    });
                }
                lower_bounds
                    .entry(param.clone())
                    .and_modify(|v| *v = (*v).max(*min))
                    .or_insert(*min);
            }
            ContractPred::LeConst { param, max } => {
                if !param_set.contains(param.as_str()) {
                    findings.push(ContractLintFinding {
                        code: "UNKNOWN_CONTRACT_PARAM".into(),
                        clause_name: c.name.clone(),
                        message: format!("Parameter `{param}` not found on kernel `{}`", kernel.name),
                        suggested_patch: format!("Use an actual parameter from {:?}", param_set),
                    });
                }
                upper_bounds
                    .entry(param.clone())
                    .and_modify(|v| *v = (*v).min(*max))
                    .or_insert(*max);
            }
            ContractPred::AlwaysTrue => {
                findings.push(ContractLintFinding {
                    code: "VACUOUS_ALWAYS_TRUE".into(),
                    clause_name: c.name.clone(),
                    message: "Clause `AlwaysTrue` provides zero behavioral guarantee".into(),
                    suggested_patch: "Replace with a concrete postcondition or `ResultMatchesTwin`".into(),
                });
            }
            _ => {}
        }
    }

    for (p, lo) in &lower_bounds {
        if let Some(hi) = upper_bounds.get(p) {
            if lo > hi {
                findings.push(ContractLintFinding {
                    code: "CONTRADICTORY_BOUNDS".into(),
                    clause_name: p.clone(),
                    message: format!("Unsatisfiable precondition on `{p}`: {lo} <= {p} <= {hi}"),
                    suggested_patch: format!("Fix contradictory requires bounds so min ({lo}) <= max ({hi})"),
                });
            }
        }
    }

    for (cname, text) in raw_clause_texts {
        let is_req = contract
            .clauses
            .iter()
            .any(|c| c.name == *cname && c.kind == ContractKind::Requires)
            || cname.starts_with("requires");
        if is_req && text.contains(".new") {
            findings.push(ContractLintFinding {
                code: "NEW_IN_PRECONDITION".into(),
                clause_name: cname.clone(),
                message: "`.new` prophecy inside a `requires` clause can make the precondition vacuously empty".into(),
                suggested_patch: "Use `.old` / entry state in `requires` and move `.new` checks to `ensures`".into(),
            });
        }
        if has_shadowing_uppercase_pattern(text) {
            findings.push(ContractLintFinding {
                code: "SHADOWING_PATTERN_VAR".into(),
                clause_name: cname.clone(),
                message: format!("Pattern `{text}` binds an unprefixed uppercase constant as a wildcard variable"),
                suggested_patch: "Qualify constants explicitly (e.g. `types.LIMIT` or `Self::LIMIT`) or use equality (`== LIMIT`)".into(),
            });
        }
        if text.contains("#[cfg(") && !text.contains("#[cfg(test)]") {
            findings.push(ContractLintFinding {
                code: "CFG_TOGGLED_CONTRACT".into(),
                clause_name: cname.clone(),
                message: "Non-test `#[cfg(...)]` cannot silently add or strip verification contracts".into(),
                suggested_patch: "Remove conditional compilation from contract clauses".into(),
            });
        }
    }

    findings
}

/// 10-Operator Adversarial Contract Red-Teamer (Option D):
/// Attacks every `ensures` clause with 10 distinct output-corruption operators and fails closed
/// if any clause lets all 10 corruptions slip through (vacuity survivor).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedteamReport {
    pub passed: bool,
    pub operators_tested: usize,
    pub killed_count: usize,
    pub survivors: Vec<String>,
    pub fix_hints: Vec<ProofFixHint>,
}

pub fn redteam_contract_ensures(
    contract: &ContractSpec,
    samples: &[(Vec<i64>, i64, Option<i64>)],
) -> RedteamReport {
    let mutators: [(&str, fn(i64) -> i64); 10] = [
        ("bit0_flip", |v| v ^ 1),
        ("plus_1", |v| v.wrapping_add(1)),
        ("minus_1", |v| v.wrapping_sub(1)),
        ("times_2", |v| v.wrapping_mul(2).wrapping_add(1)),
        ("zero_out", |v| if v == 0 { 1 } else { 0 }),
        ("negate", |v| if v == 0 { -1 } else { v.wrapping_neg() }),
        ("add_large_prime", |v| v.wrapping_add(1_000_003)),
        ("xor_high_bit", |v| v ^ (1i64 << 62)),
        ("i64_max", |v| if v == i64::MAX { i64::MAX - 1 } else { i64::MAX }),
        ("i64_min", |v| if v == i64::MIN { i64::MIN + 1 } else { i64::MIN }),
    ];

    let ensures_clauses: Vec<&ContractClause> = contract
        .clauses
        .iter()
        .filter(|c| c.kind == ContractKind::Ensures)
        .collect();

    if ensures_clauses.is_empty() || samples.is_empty() {
        return RedteamReport {
            passed: false,
            operators_tested: mutators.len(),
            killed_count: 0,
            survivors: vec!["no_ensures_or_samples".into()],
            fix_hints: vec![ProofFixHint {
                code: "REDTEAM_NO_ENSURES".into(),
                message: "No `ensures` clauses or concrete witness samples provided for adversarial red-teaming".into(),
                suggested_patch: "Add at least one non-trivial `ensures` postcondition".into(),
            }],
        };
    }

    let mut killed = 0usize;
    let mut survivors = Vec::new();
    for (mname, mfn) in &mutators {
        let mut any_killed = false;
        for (args, out, twin) in samples {
            let bad_out = mfn(*out);
            let all_still_pass = ensures_clauses
                .iter()
                .all(|c| eval_ensures_pred(&c.pred, args, bad_out, *twin));
            if !all_still_pass {
                any_killed = true;
                break;
            }
        }
        if any_killed {
            killed += 1;
        } else {
            survivors.push((*mname).to_string());
        }
    }

    let passed = survivors.is_empty();
    let fix_hints = if passed {
        Vec::new()
    } else {
        vec![ProofFixHint {
            code: "REDTEAM_VACUITY_SURVIVOR".into(),
            message: format!(
                "Contract survived {} adversarial mutation(s): {:?}",
                survivors.len(),
                survivors
            ),
            suggested_patch: "Tighten `ensures` postcondition (e.g. exact twin equivalence or tight range)".into(),
        }]
    };

    RedteamReport {
        passed,
        operators_tested: mutators.len(),
        killed_count: killed,
        survivors,
        fix_hints,
    }
}

/// #8: Isolated Build-Env Audit (mirrors Rattle `env!` reading ONLY declared `crate_env`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildEnvAudit {
    pub passed: bool,
    pub undeclared_reads: Vec<String>,
    pub fix_hints: Vec<ProofFixHint>,
}

pub fn check_isolated_build_env(
    env_keys_read: &[&str],
    declared_crate_env: &[&str],
) -> BuildEnvAudit {
    let allowed: BTreeSet<&str> = declared_crate_env.iter().copied().collect();
    let undeclared_reads: Vec<String> = env_keys_read
        .iter()
        .filter(|k| !allowed.contains(**k))
        .map(|k| (*k).to_string())
        .collect();
    let passed = undeclared_reads.is_empty();
    let fix_hints = if passed {
        Vec::new()
    } else {
        vec![ProofFixHint {
            code: "AMBIENT_BUILD_ENV_LEAK".into(),
            message: format!("Build/macro read undeclared host env var(s): {:?}", undeclared_reads),
            suggested_patch: "Declare deterministic build inputs explicitly in `crate_env` (never read ambient host secrets)".into(),
        }]
    };
    BuildEnvAudit {
        passed,
        undeclared_reads,
        fix_hints,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{MetalAbi, MetalParam, MetalType, RegClass, ScalarType, TargetArch};

    fn make_affine_kernel(name: &str, mul_order_swapped: bool) -> MetalModule {
        let mut m = MetalModule::new(name);
        let mul_node = if mul_order_swapped {
            MetalNode::new(
                "t0",
                MetalOp::Mul {
                    lhs: "b".into(),
                    rhs: "a".into(),
                },
            )
        } else {
            MetalNode::new(
                "t0",
                MetalOp::Mul {
                    lhs: "a".into(),
                    rhs: "b".into(),
                },
            )
        }
        .with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Gp);

        let add_node = MetalNode::new(
            "t1",
            MetalOp::Add {
                lhs: "t0".into(),
                rhs: "c".into(),
            },
        )
        .with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Gp);

        let ret_node = MetalNode::new("r0", MetalOp::Return { value: Some("t1".into()) });

        m.kernels.push(MetalKernel {
            name: name.into(),
            is_kernel: false,
            target: TargetArch::X86_64,
            abi: MetalAbi::SysV64,
            wave_size: 1,
            features: vec![],
            refines: None,
            fast_math: false,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: true,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![
                MetalParam {
                    name: "a".into(),
                    ty: MetalType::Scalar(ScalarType::I64),
                    class: RegClass::Gp,
                    pin: None,
                },
                MetalParam {
                    name: "b".into(),
                    ty: MetalType::Scalar(ScalarType::I64),
                    class: RegClass::Gp,
                    pin: None,
                },
                MetalParam {
                    name: "c".into(),
                    ty: MetalType::Scalar(ScalarType::I64),
                    class: RegClass::Gp,
                    pin: None,
                },
            ],
            ret_type: MetalType::Scalar(ScalarType::I64),
            body: vec![mul_node, add_node, ret_node],
        });
        m
    }

    #[test]
    fn test_rattle_byte_proof_certificate_and_twin_smt_pass() {
        let twin = make_affine_kernel("fma_twin", false);
        let opt = make_affine_kernel("fma_opt", true);

        let contract = ContractSpec::new("fma_opt", true)
            .ensures(
                "matches_twin",
                ContractPred::ResultMatchesTwin {
                    twin_name: "fma_twin".into(),
                },
            );

        let cert = certify_x86_64_module(&opt, &contract, Some(&twin)).unwrap();
        assert!(cert.passed, "expected pass, hints={:?}", cert.fix_hints);
        assert_eq!(cert.wrong_acc, 0);
        assert_eq!(cert.smt_equivalent, Some(true));
        assert!(cert.vacuity_mutation_killed);
        assert!(cert.verdict_axioms.zero_axioms_pure);
        assert!(cert.byte_report.stack_balanced);
        assert!(cert.byte_report.has_ret);
        assert!(cert.byte_report.decoded_insn_count >= 3);
    }

    #[test]
    fn test_rattle_bounds_elision_proof_and_missing_fix_hint() {
        let c_ok = ContractSpec::new("vec_at", true).requires(
            "in_bounds",
            ContractPred::InSliceBounds {
                idx_param: "idx".into(),
                len_param: "len".into(),
            },
        );
        let proof = prove_bounds_elision(&c_ok, "idx", "len");
        assert!(proof.elided);
        assert_eq!(proof.discharging_clause.as_deref(), Some("in_bounds"));
        assert!(proof.fix_hint.is_none());

        let c_missing = ContractSpec::new("vec_at", true);
        let fail = prove_bounds_elision(&c_missing, "idx", "len");
        assert!(!fail.elided);
        assert_eq!(fail.fix_hint.unwrap().code, "BOUNDS_PROOF_MISSING");
    }

    #[test]
    fn test_byte_verifier_rejects_forbidden_syscall_missing_vzeroupper_and_unbalanced_stack() {
        // 1. Forbidden `syscall` (0F 05) + `ret` (C3)
        let rep_sys = verify_x86_64_bytes(&[0x0F, 0x05, 0xC3], true);
        assert!(!rep_sys.passed);
        assert!(!rep_sys.forbidden_opcodes.is_empty());

        // 2. Dirty AVX YMM (`vpxor ymm0, ymm0, ymm0` = C5 FD EF C0) + `ret` without `vzeroupper`
        let rep_avx_dirty = verify_x86_64_bytes(&[0xC5, 0xFD, 0xEF, 0xC0, 0xC3], true);
        assert!(!rep_avx_dirty.passed);
        assert!(rep_avx_dirty.uses_avx_ymm_zmm);
        assert!(!rep_avx_dirty.avx_clean_before_ret);

        // 3. Clean AVX YMM + `vzeroupper` (C5 F8 77) + `ret` (C3)
        let rep_avx_clean =
            verify_x86_64_bytes(&[0xC5, 0xFD, 0xEF, 0xC0, 0xC5, 0xF8, 0x77, 0xC3], true);
        assert!(rep_avx_clean.passed, "hints={:?}", rep_avx_clean.fix_hints);
        assert!(rep_avx_clean.avx_clean_before_ret);

        // 4. Unbalanced stack (`push rbx` 0x53 without matching `pop rbx` 0x5B)
        let rep_stack = verify_x86_64_bytes(&[0x53, 0xC3], true);
        assert!(!rep_stack.passed);
        assert!(!rep_stack.stack_balanced);
    }

    #[test]
    fn test_vacuous_always_true_contract_rejected_by_mutation_kill() {
        let m = make_affine_kernel("vac_test", false);
        let weak = ContractSpec::new("vac_test", true)
            .ensures("trivially_true", ContractPred::AlwaysTrue);
        let cert = certify_x86_64_module(&m, &weak, None).unwrap();
        assert!(!cert.passed);
        assert!(!cert.vacuity_mutation_killed);
        assert!(cert.fix_hints.iter().any(|h| h.code == "VACUOUS_CONTRACT"));
    }

    #[test]
    fn test_wave_r3a_opt_fallbacks_fuel_stack_depth_linter_redteam_and_build_env() {
        // 1. Opt fallback telemetry (#1)
        let mut m = make_affine_kernel("hot_leaf", false);
        m.kernels[0].no_frame = false;
        m.kernels[0].vgpr_limit = Some(96);
        let fbs = collect_opt_fallbacks(&m);
        assert!(fbs.iter().any(|f| f.pass == "frame_elision"));
        assert!(fbs.iter().any(|f| f.pass == "occupancy_regalloc"));

        // 2. Specialization fuel budget (#2)
        let pol = SpecializationFuelPolicy::default();
        let ok_fuel = check_specialization_fuel("dot_f64", 4, 64, 1024, 512, &pol);
        assert!(ok_fuel.within_budget && !ok_fuel.fallback_to_baseline);
        let blowup = check_specialization_fuel("mono_144", 144, 64, 20000, 1000, &pol);
        assert!(!blowup.within_budget && blowup.fallback_to_baseline);
        assert_eq!(blowup.fix_hint.unwrap().code, "SPECIALIZATION_FUEL_EXCEEDED");

        // 3. Static call-graph stack-depth prover (#3)
        let mut rec_mod = MetalModule::new("rec_demo");
        let mut ka = make_affine_kernel("entry_a", false).kernels.remove(0);
        ka.body.insert(
            0,
            MetalNode::new(
                "c0",
                MetalOp::Call {
                    callee: "helper_b".into(),
                    args: vec!["a".into()],
                },
            ),
        );
        let mut kb = make_affine_kernel("helper_b", false).kernels.remove(0);
        kb.body.insert(
            0,
            MetalNode::new(
                "c1",
                MetalOp::Call {
                    callee: "entry_a".into(),
                    args: vec!["a".into()],
                },
            ),
        );
        rec_mod.kernels.push(ka);
        rec_mod.kernels.push(kb);
        let s_unbounded = prove_stack_depth(&rec_mod, 4096, &[]);
        assert!(!s_unbounded.passed && !s_unbounded.unannotated_cycles.is_empty());
        let s_bounded = prove_stack_depth(
            &rec_mod,
            4096,
            &[RecursionBound {
                cycle: vec!["entry_a".into(), "helper_b".into()],
                max_depth: 10,
            }],
        );
        assert!(s_bounded.passed && s_bounded.max_stack_bytes <= 4096);

        // 4. Anti-misleading-contract linter (#4 + #8 cfg check)
        let k = &m.kernels[0];
        let bad_contract = ContractSpec::new("hot_leaf", true)
            .requires("r1", ContractPred::GeConst { param: "a".into(), min: 100 })
            .requires("r1", ContractPred::LeConst { param: "a".into(), max: 10 })
            .requires("r_ghost", ContractPred::NonZero { param: "missing_p".into() });
        let raw_clauses = vec![
            ("r1".into(), "a.new >= 100".into()),
            ("e1".into(), "Some LIMIT => true".into()),
            ("e2".into(), "#[cfg(feature = \"fast\")] result >= 0".into()),
        ];
        let findings = lint_contract(k, &bad_contract, &raw_clauses);
        let codes: BTreeSet<&str> = findings.iter().map(|f| f.code.as_str()).collect();
        assert!(codes.contains("DUPLICATE_CLAUSE_NAME"));
        assert!(codes.contains("CONTRADICTORY_BOUNDS"));
        assert!(codes.contains("UNKNOWN_CONTRACT_PARAM"));
        assert!(codes.contains("NEW_IN_PRECONDITION"));
        assert!(codes.contains("SHADOWING_PATTERN_VAR"));
        assert!(codes.contains("CFG_TOGGLED_CONTRACT"));

        // 5. 10-Operator adversarial contract red-teamer
        let strong = ContractSpec::new("hot_leaf", true).ensures(
            "twin",
            ContractPred::ResultMatchesTwin {
                twin_name: "ref".into(),
            },
        );
        let rt_pass = redteam_contract_ensures(&strong, &[(vec![2, 3, 5], 11, Some(11))]);
        assert!(rt_pass.passed && rt_pass.killed_count == 10 && rt_pass.survivors.is_empty());
        let weak = ContractSpec::new("hot_leaf", true).ensures("weak", ContractPred::AlwaysTrue);
        let rt_fail = redteam_contract_ensures(&weak, &[(vec![2, 3, 5], 11, Some(11))]);
        assert!(!rt_fail.passed && rt_fail.survivors.len() == 10);

        // 6. Isolated build-env audit (#8)
        let env_bad = check_isolated_build_env(&["AXON_VERSION", "AWS_SECRET_ACCESS_KEY"], &["AXON_VERSION"]);
        assert!(!env_bad.passed && env_bad.undeclared_reads == vec!["AWS_SECRET_ACCESS_KEY"]);
        let env_ok = check_isolated_build_env(&["AXON_VERSION"], &["AXON_VERSION", "TARGET_ARCH"]);
        assert!(env_ok.passed);
    }
}
