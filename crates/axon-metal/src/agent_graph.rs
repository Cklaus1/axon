// SPDX-License-Identifier: Apache-2.0
//! `agent_graph` — Zerolang-inspired agent-native graph workflow for `axon-metal`:
//!   1. Structured JSON Repair Contracts (`build_repair_contract_report`, `fix_hint_to_ir_patch`)
//!   2. Handle-Addressed Graph `query` & Transactional Checked `patch` (`query_module_graph`, `apply_checked_patch_batch`)
//!   3. Independent Post-Emission x86-64 Machine-Code Byte Verifier (`verify_x86_64_machine_code`)
//!
//! Zero new Cargo dependencies: reuses existing `sha2`, `serde`, and `serde_json`.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::ir::{IrPatch, MetalModule, MetalNode, MetalOp};
use crate::machine::MachineFile;
use crate::verify::{verify_module, FixHint, RuleId};

pub const REPAIR_CONTRACT_SCHEMA: &str = "axon.metal.repair_contract/1";
pub const GRAPH_QUERY_SCHEMA: &str = "axon.metal.graph_query/1";
pub const CHECKED_PATCH_SCHEMA: &str = "axon.metal.checked_patch/1";
pub const X86_BYTE_VERIFY_SCHEMA: &str = "axon.metal.x86_byte_verify/1";

// ---------------------------------------------------------------------------
// 1. Structured JSON Repair Contracts
// ---------------------------------------------------------------------------

/// Canonical SHA-256 hex digest of a serialized `MetalModule`.
pub fn module_sha256(module: &MetalModule) -> String {
    let bytes = serde_json::to_vec(module).unwrap_or_default();
    let digest = Sha256::digest(&bytes);
    let mut hex = String::with_capacity(64);
    for b in digest {
        let _ = write!(hex, "{:02x}", b);
    }
    hex
}

/// Map a [`RuleId`] to a stable machine-readable diagnostic code (`METAL-V1`..`METAL-V15`).
pub fn rule_code(rule: RuleId) -> String {
    let num = match rule {
        RuleId::V1 => 1,
        RuleId::V2 => 2,
        RuleId::V3 => 3,
        RuleId::V4 => 4,
        RuleId::V5 => 5,
        RuleId::V6 => 6,
        RuleId::V7 => 7,
        RuleId::V8 => 8,
        RuleId::V9 => 9,
        RuleId::V10 => 10,
        RuleId::V11 => 11,
        RuleId::V12 => 12,
        RuleId::V13 => 13,
        RuleId::V14 => 14,
        RuleId::V15 => 15,
    };
    format!("METAL-V{num}")
}

/// Translate a [`FixHint`] into a concrete, ready-to-apply [`IrPatch`].
pub fn fix_hint_to_ir_patch(kernel: &str, hint: &FixHint) -> Option<IrPatch> {
    match hint {
        FixHint::ClearNoFrame { kernel: k } => Some(IrPatch::SetKernelAttr {
            kernel: k.clone(),
            no_frame: Some(false),
            constant_time: None,
            refines: None,
        }),
        FixHint::AddRefinesContract { kernel: k } => Some(IrPatch::SetKernelAttr {
            kernel: k.clone(),
            no_frame: None,
            constant_time: None,
            refines: Some(format!("{k}_spec")),
        }),
        FixHint::InsertAwait { token, before_node } => {
            let id = format!("{token}_auto_await");
            let node = MetalNode::new(id, MetalOp::Await { tokens: vec![token.clone()] });
            Some(if before_node == "<exit>" {
                IrPatch::InsertAtEnd {
                    kernel: kernel.to_string(),
                    new_node: node,
                }
            } else {
                IrPatch::InsertBefore {
                    kernel: kernel.to_string(),
                    before_node_id: before_node.clone(),
                    new_node: node,
                }
            })
        }
        FixHint::InsertVZeroUpper { before_node } => {
            let id = format!("auto_vzeroupper_{before_node}");
            let node = MetalNode::new(id, MetalOp::VZeroUpper);
            Some(if before_node == "<exit>" {
                IrPatch::InsertAtEnd {
                    kernel: kernel.to_string(),
                    new_node: node,
                }
            } else {
                IrPatch::InsertBefore {
                    kernel: kernel.to_string(),
                    before_node_id: before_node.clone(),
                    new_node: node,
                }
            })
        }
        FixHint::ZeroStackSlot { slot, before_node } => {
            let id = format!("auto_zero_{slot}");
            let node = MetalNode::new(id, MetalOp::ZeroStackSlot { slot: slot.clone() });
            Some(if before_node == "<exit>" {
                IrPatch::InsertAtEnd {
                    kernel: kernel.to_string(),
                    new_node: node,
                }
            } else {
                IrPatch::InsertBefore {
                    kernel: kernel.to_string(),
                    before_node_id: before_node.clone(),
                    new_node: node,
                }
            })
        }
        FixHint::RemovePin { .. }
        | FixHint::AddDisjointGuard { .. }
        | FixHint::ReplaceTarget { .. } => None,
    }
}

/// Machine-readable repair-contract diagnostic with stable code, handle, and optional `IrPatch`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepairContractDiagnostic {
    pub code: String,
    pub rule: RuleId,
    pub handle: String,
    pub kernel: String,
    pub node_id: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fix_hint: Option<FixHint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggested_patch: Option<IrPatch>,
}

/// Top-level repair contract report emitted by [`build_repair_contract_report`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepairContractReport {
    pub schema: String,
    pub passed: bool,
    pub module_sha256: String,
    pub diagnostics: Vec<RepairContractDiagnostic>,
    pub wrong_acc: u64,
}

/// Verify a `MetalModule` against `V1–V15` and emit a structured JSON repair contract.
pub fn build_repair_contract_report(
    module: &MetalModule,
    machine: Option<&MachineFile>,
    post_isel: bool,
) -> RepairContractReport {
    let report = verify_module(module, machine, post_isel);
    let diagnostics = report
        .diagnostics
        .iter()
        .map(|d| {
            let suggested_patch = d
                .fix_hint
                .as_ref()
                .and_then(|h| fix_hint_to_ir_patch(&d.kernel, h));
            RepairContractDiagnostic {
                code: rule_code(d.rule),
                rule: d.rule,
                handle: format!("{}::{}", d.kernel, d.node_id),
                kernel: d.kernel.clone(),
                node_id: d.node_id.clone(),
                message: d.message.clone(),
                fix_hint: d.fix_hint.clone(),
                suggested_patch,
            }
        })
        .collect();
    RepairContractReport {
        schema: REPAIR_CONTRACT_SCHEMA.to_string(),
        passed: report.passed,
        module_sha256: module_sha256(module),
        diagnostics,
        wrong_acc: 0,
    }
}

// ---------------------------------------------------------------------------
// 2. Handle-Addressed Graph Query & Transactional Checked Patch
// ---------------------------------------------------------------------------

/// Compact handle-addressed summary of a single SSA node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphNodeSummary {
    pub handle: String,
    pub kernel: String,
    pub node_id: String,
    pub op_kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ty: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reg_class: Option<String>,
}

/// Result of querying a `MetalModule` SSA-DAG.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphQueryResult {
    pub schema: String,
    pub module_name: String,
    pub module_sha256: String,
    pub total_kernels: usize,
    pub matched_nodes: Vec<GraphNodeSummary>,
}

fn op_variant_name(op: &MetalOp) -> String {
    let dbg = format!("{op:?}");
    dbg.split(|c: char| c == ' ' || c == '{' || c == '(')
        .next()
        .unwrap_or(&dbg)
        .to_string()
}

fn collect_matching_nodes(
    kernel_name: &str,
    body: &[MetalNode],
    node_filter: Option<&str>,
    op_filter: Option<&str>,
    out: &mut Vec<GraphNodeSummary>,
) {
    for node in body {
        let op_kind = op_variant_name(&node.op);
        let node_ok = node_filter.map_or(true, |nf| node.id == nf || node.id.contains(nf));
        let op_ok = op_filter.map_or(true, |of| {
            op_kind.eq_ignore_ascii_case(of)
                || op_kind.to_ascii_lowercase().contains(&of.to_ascii_lowercase())
        });
        if node_ok && op_ok {
            out.push(GraphNodeSummary {
                handle: format!("{kernel_name}::{}", node.id),
                kernel: kernel_name.to_string(),
                node_id: node.id.clone(),
                op_kind,
                ty: node.ty.as_ref().map(|t| format!("{t:?}")),
                reg_class: node.class.as_ref().map(|c| format!("{c:?}")),
            });
        }
        // Recurse into structured control-flow sub-bodies
        match &node.op {
            MetalOp::If { then_body, else_body, .. } => {
                collect_matching_nodes(kernel_name, then_body, node_filter, op_filter, out);
                collect_matching_nodes(kernel_name, else_body, node_filter, op_filter, out);
            }
            MetalOp::Mask { body: b, else_body, .. } => {
                collect_matching_nodes(kernel_name, b, node_filter, op_filter, out);
                collect_matching_nodes(kernel_name, else_body, node_filter, op_filter, out);
            }
            MetalOp::Loop { body: b, .. }
            | MetalOp::CountedLoop { body: b, .. }
            | MetalOp::WhileMask { body: b, .. } => {
                collect_matching_nodes(kernel_name, b, node_filter, op_filter, out);
            }
            _ => {}
        }
    }
}

/// Query all SSA nodes across `module`, optionally filtering by kernel, node ID, or op variant.
pub fn query_module_graph(
    module: &MetalModule,
    kernel_filter: Option<&str>,
    node_filter: Option<&str>,
    op_filter: Option<&str>,
) -> GraphQueryResult {
    let mut matched_nodes = Vec::new();
    for k in &module.kernels {
        if let Some(kf) = kernel_filter {
            if k.name != kf {
                continue;
            }
        }
        collect_matching_nodes(&k.name, &k.body, node_filter, op_filter, &mut matched_nodes);
    }
    GraphQueryResult {
        schema: GRAPH_QUERY_SCHEMA.to_string(),
        module_name: module.name.clone(),
        module_sha256: module_sha256(module),
        total_kernels: module.kernels.len(),
        matched_nodes,
    }
}

/// Transactional result of applying a batch of [`IrPatch`] edits.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckedPatchResult {
    pub schema: String,
    pub ok: bool,
    pub committed: bool,
    pub before_sha256: String,
    pub after_sha256: String,
    pub patches_applied: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repair_report: Option<RepairContractReport>,
    pub wrong_acc: u64,
}

/// Transactionally apply `patches` to `module`.
///
/// Enforces optimistic concurrency (`expect_sha256`) and optional `V1–V15` verification.
/// Commits into `module` ONLY if every patch succeeds and verification passes; otherwise
/// leaves `module` untouched and returns the structured [`RepairContractReport`].
pub fn apply_checked_patch_batch(
    module: &mut MetalModule,
    patches: &[IrPatch],
    expect_sha256: Option<&str>,
    machine: Option<&MachineFile>,
    verify_after: bool,
) -> CheckedPatchResult {
    let before = module_sha256(module);
    if let Some(expected) = expect_sha256 {
        if !before.eq_ignore_ascii_case(expected) {
            return CheckedPatchResult {
                schema: CHECKED_PATCH_SCHEMA.to_string(),
                ok: false,
                committed: false,
                before_sha256: before.clone(),
                after_sha256: before,
                patches_applied: 0,
                error: Some(format!(
                    "module sha256 mismatch: expected `{expected}`, actual `{}`",
                    module_sha256(module)
                )),
                repair_report: None,
                wrong_acc: 0,
            };
        }
    }

    let mut candidate = module.clone();
    let mut applied = 0usize;
    for patch in patches {
        if let Err(err) = candidate.apply_ir_patch(patch) {
            return CheckedPatchResult {
                schema: CHECKED_PATCH_SCHEMA.to_string(),
                ok: false,
                committed: false,
                before_sha256: before.clone(),
                after_sha256: before,
                patches_applied: applied,
                error: Some(err),
                repair_report: None,
                wrong_acc: 0,
            };
        }
        applied += 1;
    }

    let after = module_sha256(&candidate);
    let repair_report = if verify_after {
        let rep = build_repair_contract_report(&candidate, machine, false);
        if !rep.passed {
            return CheckedPatchResult {
                schema: CHECKED_PATCH_SCHEMA.to_string(),
                ok: false,
                committed: false,
                before_sha256: before.clone(),
                after_sha256: before,
                patches_applied: applied,
                error: Some(format!(
                    "post-patch verification failed with {} diagnostic(s); rolled back",
                    rep.diagnostics.len()
                )),
                repair_report: Some(rep),
                wrong_acc: 0,
            };
        }
        Some(rep)
    } else {
        None
    };

    *module = candidate;
    CheckedPatchResult {
        schema: CHECKED_PATCH_SCHEMA.to_string(),
        ok: true,
        committed: true,
        before_sha256: before,
        after_sha256: after,
        patches_applied: applied,
        error: None,
        repair_report,
        wrong_acc: 0,
    }
}

// ---------------------------------------------------------------------------
// 3. Independent Post-Emission x86-64 Machine-Code Byte Verifier
// ---------------------------------------------------------------------------

/// A single safety or decode violation detected in raw x86-64 machine code.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct X86ByteVerifyViolation {
    pub offset: usize,
    pub code: String,
    pub message: String,
}

/// Independent post-emission safety report for raw x86-64 JIT bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct X86ByteVerifyReport {
    pub schema: String,
    pub ok: bool,
    pub byte_len: usize,
    pub instruction_count: usize,
    pub ends_with_ret: bool,
    pub branch_targets_checked: usize,
    pub violations: Vec<X86ByteVerifyViolation>,
    pub wrong_acc: u64,
}

/// Decode ModRM (+ optional SIB + displacement) starting at `code[pos]`.
/// Returns `Ok((next_pos, modrm_reg))` or `Err(reason)` on truncation.
fn decode_modrm(code: &[u8], pos: usize) -> Result<(usize, u8), &'static str> {
    if pos >= code.len() {
        return Err("truncated ModRM byte");
    }
    let modrm = code[pos];
    let md = (modrm >> 6) & 0x03;
    let reg = (modrm >> 3) & 0x07;
    let rm = modrm & 0x07;
    let mut next = pos + 1;

    let mut sib_base = 0u8;
    if md != 3 && rm == 4 {
        if next >= code.len() {
            return Err("truncated SIB byte");
        }
        sib_base = code[next] & 0x07;
        next += 1;
    }

    let disp_bytes = match md {
        0 => {
            if rm == 5 || (rm == 4 && sib_base == 5) {
                4
            } else {
                0
            }
        }
        1 => 1,
        2 => 4,
        _ => 0,
    };
    if next + disp_bytes > code.len() {
        return Err("truncated ModRM displacement");
    }
    Ok((next + disp_bytes, reg))
}

fn check_imm(code: &[u8], pos: usize, n: usize) -> Result<usize, &'static str> {
    if pos + n > code.len() {
        Err("truncated immediate operand")
    } else {
        Ok(pos + n)
    }
}

/// Independently decode x86-64 machine-code instruction boundaries, reject forbidden
/// privileged/escape opcodes, and verify every relative branch target lands strictly
/// on a valid decoded instruction boundary inside `[0, code.len())`.
pub fn verify_x86_64_machine_code(code: &[u8]) -> X86ByteVerifyReport {
    let mut violations = Vec::new();
    let len = code.len();
    if len == 0 {
        violations.push(X86ByteVerifyViolation {
            offset: 0,
            code: "X86-EMPTY".to_string(),
            message: "empty machine-code buffer".to_string(),
        });
        return X86ByteVerifyReport {
            schema: X86_BYTE_VERIFY_SCHEMA.to_string(),
            ok: false,
            byte_len: 0,
            instruction_count: 0,
            ends_with_ret: false,
            branch_targets_checked: 0,
            violations,
            wrong_acc: 0,
        };
    }

    let mut valid_boundaries: BTreeSet<usize> = BTreeSet::new();
    let mut branch_checks: Vec<(usize, i64)> = Vec::new();
    let mut instr_count = 0usize;
    let mut last_was_ret = false;
    let mut i = 0usize;

    while i < len {
        valid_boundaries.insert(i);
        let start = i;
        let mut off = i;
        let mut op_size_16 = false;
        let mut rex_w = false;

        // Legacy prefixes
        while off < len
            && matches!(
                code[off],
                0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x66 | 0x67 | 0xF0 | 0xF2 | 0xF3
            )
        {
            if code[off] == 0x66 {
                op_size_16 = true;
            }
            off += 1;
        }
        if off >= len {
            violations.push(X86ByteVerifyViolation {
                offset: start,
                code: "X86-TRUNC".to_string(),
                message: "truncated instruction after legacy prefix".to_string(),
            });
            break;
        }

        // VEX2 (0xC5), VEX3 (0xC4), EVEX (0x62)
        if code[off] == 0xC5 || code[off] == 0xC4 || code[off] == 0x62 {
            let (hdr_len, map_sel) = match code[off] {
                0xC5 => (2usize, 1u8),
                0xC4 => {
                    if off + 2 >= len {
                        violations.push(X86ByteVerifyViolation {
                            offset: start,
                            code: "X86-TRUNC".to_string(),
                            message: "truncated 3-byte VEX prefix".to_string(),
                        });
                        break;
                    }
                    (3usize, code[off + 1] & 0x1F)
                }
                _ => {
                    if off + 4 >= len {
                        violations.push(X86ByteVerifyViolation {
                            offset: start,
                            code: "X86-TRUNC".to_string(),
                            message: "truncated 4-byte EVEX prefix".to_string(),
                        });
                        break;
                    }
                    (4usize, code[off + 1] & 0x07)
                }
            };
            if off + hdr_len >= len {
                violations.push(X86ByteVerifyViolation {
                    offset: start,
                    code: "X86-TRUNC".to_string(),
                    message: "truncated VEX/EVEX opcode".to_string(),
                });
                break;
            }
            let op = code[off + hdr_len];
            let mut next = off + hdr_len + 1;
            // vzeroupper / vzeroall: VEX map 1, opcode 0x77 (no ModRM)
            if !(map_sel == 1 && op == 0x77) {
                match decode_modrm(code, next) {
                    Ok((p, _)) => next = p,
                    Err(msg) => {
                        violations.push(X86ByteVerifyViolation {
                            offset: start,
                            code: "X86-TRUNC".to_string(),
                            message: msg.to_string(),
                        });
                        break;
                    }
                }
                // Map 3 (0F 3A) and shuffle/compare ops in map 1 (0xC2, 0xC6, 0x70..=0x73) carry imm8
                let has_imm8 = map_sel == 3
                    || (map_sel == 1 && matches!(op, 0x70..=0x73 | 0xC2 | 0xC4..=0xC6));
                if has_imm8 {
                    match check_imm(code, next, 1) {
                        Ok(p) => next = p,
                        Err(msg) => {
                            violations.push(X86ByteVerifyViolation {
                                offset: start,
                                code: "X86-TRUNC".to_string(),
                                message: msg.to_string(),
                            });
                            break;
                        }
                    }
                }
            }
            last_was_ret = false;
            instr_count += 1;
            i = next;
            continue;
        }

        // Optional REX prefix (0x40..=0x4F)
        if (0x40..=0x4F).contains(&code[off]) {
            rex_w = (code[off] & 0x08) != 0;
            off += 1;
            if off >= len {
                violations.push(X86ByteVerifyViolation {
                    offset: start,
                    code: "X86-TRUNC".to_string(),
                    message: "truncated instruction after REX prefix".to_string(),
                });
                break;
            }
        }

        let op = code[off];
        off += 1;
        last_was_ret = false;

        // 2-byte / 3-byte 0x0F escape
        if op == 0x0F {
            if off >= len {
                violations.push(X86ByteVerifyViolation {
                    offset: start,
                    code: "X86-TRUNC".to_string(),
                    message: "truncated 0x0F opcode".to_string(),
                });
                break;
            }
            let op2 = code[off];
            off += 1;

            // Forbidden privileged/escape 0x0F opcodes: syscall, sysenter, rdmsr, wrmsr, ud2
            if matches!(op2, 0x05 | 0x34 | 0x30 | 0x32 | 0x06 | 0x08 | 0x09 | 0x20..=0x23) {
                violations.push(X86ByteVerifyViolation {
                    offset: start,
                    code: "X86-FORBIDDEN-OP".to_string(),
                    message: format!("forbidden privileged opcode 0F {op2:02X} at offset {start}"),
                });
                instr_count += 1;
                i = off;
                continue;
            }

            // 3-byte 0F 38 / 0F 3A
            if op2 == 0x38 || op2 == 0x3A {
                if off >= len {
                    violations.push(X86ByteVerifyViolation {
                        offset: start,
                        code: "X86-TRUNC".to_string(),
                        message: "truncated 3-byte 0x0F opcode".to_string(),
                    });
                    break;
                }
                off += 1;
                match decode_modrm(code, off) {
                    Ok((p, _)) => off = p,
                    Err(msg) => {
                        violations.push(X86ByteVerifyViolation {
                            offset: start,
                            code: "X86-TRUNC".to_string(),
                            message: msg.to_string(),
                        });
                        break;
                    }
                }
                if op2 == 0x3A {
                    match check_imm(code, off, 1) {
                        Ok(p) => off = p,
                        Err(msg) => {
                            violations.push(X86ByteVerifyViolation {
                                offset: start,
                                code: "X86-TRUNC".to_string(),
                                message: msg.to_string(),
                            });
                            break;
                        }
                    }
                }
                instr_count += 1;
                i = off;
                continue;
            }

            // Jcc rel32: 0F 80..=8F
            if (0x80..=0x8F).contains(&op2) {
                if off + 4 > len {
                    violations.push(X86ByteVerifyViolation {
                        offset: start,
                        code: "X86-TRUNC".to_string(),
                        message: "truncated Jcc rel32".to_string(),
                    });
                    break;
                }
                let rel = i32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]]) as i64;
                off += 4;
                branch_checks.push((start, off as i64 + rel));
                instr_count += 1;
                i = off;
                continue;
            }

            // No-ModRM 0F ops: nop/rdtsc/lfence/mfence/sfence/cpuid/bswap
            if matches!(op2, 0x31 | 0xA2 | 0xC8..=0xCF) {
                instr_count += 1;
                i = off;
                continue;
            }

            // Standard 0F + ModRM (SSE/SSE2/CMOV/SETcc/IMUL/MOVZX/MOVSX/BT/SHLD/SHRD/LFENCE)
            match decode_modrm(code, off) {
                Ok((p, _)) => off = p,
                Err(msg) => {
                    violations.push(X86ByteVerifyViolation {
                        offset: start,
                        code: "X86-TRUNC".to_string(),
                        message: msg.to_string(),
                    });
                    break;
                }
            }
            if matches!(op2, 0x70..=0x73 | 0xA4 | 0xAC | 0xBA | 0xC2 | 0xC4..=0xC6) {
                match check_imm(code, off, 1) {
                    Ok(p) => off = p,
                    Err(msg) => {
                        violations.push(X86ByteVerifyViolation {
                            offset: start,
                            code: "X86-TRUNC".to_string(),
                            message: msg.to_string(),
                        });
                        break;
                    }
                }
            }
            instr_count += 1;
            i = off;
            continue;
        }

        // Forbidden 1-byte opcodes: int3 (CC), int n (CD), hlt (F4), port I/O (E4..E7, EC..EF), cli/sti (FA/FB)
        if matches!(op, 0xCC | 0xCD | 0xF4 | 0xE4..=0xE7 | 0xEC..=0xEF | 0xFA | 0xFB) {
            violations.push(X86ByteVerifyViolation {
                offset: start,
                code: "X86-FORBIDDEN-OP".to_string(),
                message: format!("forbidden opcode 0x{op:02X} at offset {start}"),
            });
            if op == 0xCD || (0xE4..=0xE7).contains(&op) {
                off = (off + 1).min(len);
            }
            instr_count += 1;
            i = off;
            continue;
        }

        // Decode 1-byte opcodes
        let next_res: Result<usize, &'static str> = match op {
            // ret
            0xC3 => {
                last_was_ret = true;
                Ok(off)
            }
            // push/pop reg, nop/xchg rax, cdq/cqo, leave
            0x50..=0x5F | 0x90..=0x99 | 0xC9 => Ok(off),
            // Jcc rel8 (0x70..=0x7F) & JMP rel8 (0xEB)
            0x70..=0x7F | 0xEB => {
                if off >= len {
                    Err("truncated rel8 branch")
                } else {
                    let rel = (code[off] as i8) as i64;
                    let end = off + 1;
                    branch_checks.push((start, end as i64 + rel));
                    Ok(end)
                }
            }
            // CALL rel32 (0xE8) & JMP rel32 (0xE9)
            0xE8 | 0xE9 => {
                if off + 4 > len {
                    Err("truncated rel32 branch")
                } else {
                    let rel = i32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]]) as i64;
                    let end = off + 4;
                    branch_checks.push((start, end as i64 + rel));
                    Ok(end)
                }
            }
            // MOV r8, imm8
            0xB0..=0xB7 => check_imm(code, off, 1),
            // MOV r32/r64, imm32/imm64 (REX.W -> imm64)
            0xB8..=0xBF => {
                let imm_sz = if rex_w { 8 } else if op_size_16 { 2 } else { 4 };
                check_imm(code, off, imm_sz)
            }
            // AL/RAX imm ALU ops
            0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C | 0xA8 => check_imm(code, off, 1),
            0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D | 0xA9 => {
                check_imm(code, off, if op_size_16 { 2 } else { 4 })
            }
            // Standard ALU/MOV/LEA/TEST/XCHG/MOVSXD with ModRM and no immediate
            0x00..=0x03
            | 0x08..=0x0B
            | 0x10..=0x13
            | 0x18..=0x1B
            | 0x20..=0x23
            | 0x28..=0x2B
            | 0x30..=0x33
            | 0x38..=0x3B
            | 0x63
            | 0x84..=0x8B
            | 0x8D
            | 0x8F
            | 0xD1
            | 0xD3
            | 0xFE
            | 0xFF => decode_modrm(code, off).map(|(p, _)| p),
            // ModRM + imm8 (Group 1 0x80/0x83, IMUL imm8 0x6B, shift imm8 0xC0/0xC1, MOV r/m8 imm8 0xC6)
            0x6B | 0x80 | 0x83 | 0xC0 | 0xC1 | 0xC6 => {
                decode_modrm(code, off).and_then(|(p, _)| check_imm(code, p, 1))
            }
            // ModRM + imm32/imm16 (Group 1 0x81, IMUL imm32 0x69, MOV r/m imm32 0xC7)
            0x69 | 0x81 | 0xC7 => {
                let imm_sz = if op_size_16 { 2 } else { 4 };
                decode_modrm(code, off).and_then(|(p, _)| check_imm(code, p, imm_sz))
            }
            // Group 3 (0xF6/0xF7): reg 0/1 = TEST (has imm), reg 2..7 = NOT/NEG/MUL/IMUL/DIV/IDIV (no imm)
            0xF6 => decode_modrm(code, off).and_then(|(p, reg)| {
                if reg <= 1 {
                    check_imm(code, p, 1)
                } else {
                    Ok(p)
                }
            }),
            0xF7 => decode_modrm(code, off).and_then(|(p, reg)| {
                if reg <= 1 {
                    check_imm(code, p, if op_size_16 { 2 } else { 4 })
                } else {
                    Ok(p)
                }
            }),
            _ => {
                violations.push(X86ByteVerifyViolation {
                    offset: start,
                    code: "X86-UNRECOGNIZED-OP".to_string(),
                    message: format!("unrecognized opcode 0x{op:02X} at offset {start}"),
                });
                Ok(off)
            }
        };

        match next_res {
            Ok(next) => {
                instr_count += 1;
                i = next;
            }
            Err(msg) => {
                violations.push(X86ByteVerifyViolation {
                    offset: start,
                    code: "X86-TRUNC".to_string(),
                    message: msg.to_string(),
                });
                break;
            }
        }
    }

    // Second pass: verify every relative branch lands in-bounds AND on a valid instruction boundary
    for &(src_off, target) in &branch_checks {
        if target < 0 || target >= len as i64 {
            violations.push(X86ByteVerifyViolation {
                offset: src_off,
                code: "X86-BRANCH-OOB".to_string(),
                message: format!("branch target {target} out of code bounds [0, {len})"),
            });
        } else if !valid_boundaries.contains(&(target as usize)) {
            violations.push(X86ByteVerifyViolation {
                offset: src_off,
                code: "X86-BRANCH-MID-INSTR".to_string(),
                message: format!(
                    "branch target {target} does not land on a decoded instruction boundary"
                ),
            });
        }
    }

    if !last_was_ret {
        violations.push(X86ByteVerifyViolation {
            offset: len.saturating_sub(1),
            code: "X86-NO-RET".to_string(),
            message: "emitted function does not terminate with RET (0xC3)".to_string(),
        });
    }

    let ok = violations.is_empty();
    X86ByteVerifyReport {
        schema: X86_BYTE_VERIFY_SCHEMA.to_string(),
        ok,
        byte_len: len,
        instruction_count: instr_count,
        ends_with_ret: last_was_ret,
        branch_targets_checked: branch_checks.len(),
        violations,
        wrong_acc: if ok { 0 } else { 1 },
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::emit_metal_x86_64;
    use crate::ir::{
        AddrSpace, MemOrder, MemScope, MetalAbi, MetalKernel, MetalParam, MetalType, RegClass,
        ScalarType, TargetArch, TokenKind,
    };
    use crate::parse::parse_metal_source;

    fn make_v4_hazard_module() -> MetalModule {
        let mut m = MetalModule::new("v4_hazard_mod");
        m.kernels.push(MetalKernel {
            name: "raw_hazard".into(),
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
            no_frame: false,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![MetalParam {
                name: "x".into(),
                ty: MetalType::Scalar(ScalarType::I64),
                class: RegClass::Gp,
                pin: None,
            }],
            ret_type: MetalType::Scalar(ScalarType::I64),
            body: vec![
                MetalNode::new(
                    "ld1",
                    MetalOp::Load {
                        base: "x".into(),
                        byte_off: "x".into(),
                        space: AddrSpace::Global,
                        async_op: true,
                        order: MemOrder::Relaxed,
                        scope: MemScope::Device,
                        align_bytes: 8,
                        claim_conflict_free: false,
                    },
                )
                .with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Gp)
                .with_token("t_ld1", TokenKind::Vm { seq: 0 }),
                MetalNode::new("ret1", MetalOp::Return { value: Some("ld1".into()) }),
            ],
        });
        m
    }

    #[test]
    fn test_repair_contract_and_transactional_one_shot_fix() {
        let mut m = make_v4_hazard_module();
        let rep = build_repair_contract_report(&m, None, false);
        assert!(!rep.passed, "V4 hazard must fail verification");
        assert!(!rep.diagnostics.is_empty());
        let d = &rep.diagnostics[0];
        assert_eq!(d.code, "METAL-V4");
        assert!(d.handle.starts_with("raw_hazard::"));
        let patch = d.suggested_patch.clone().expect("V4 must produce suggested IrPatch");

        // Bad expect_sha256 must roll back cleanly
        let bad = apply_checked_patch_batch(&mut m, &[patch.clone()], Some("deadbeef"), None, true);
        assert!(!bad.ok && !bad.committed);

        // Correct expect_sha256 commits and passes V1-V15!
        let good = apply_checked_patch_batch(&mut m, &[patch], Some(&rep.module_sha256), None, true);
        assert!(good.ok && good.committed, "checked patch failed: {:?}", good.error);
        assert_ne!(good.before_sha256, good.after_sha256);
        assert!(good.repair_report.as_ref().unwrap().passed);
    }

    #[test]
    fn test_transactional_patch_rolls_back_on_verification_failure() {
        let mut m = make_v4_hazard_module();
        let before = module_sha256(&m);
        // Unrelated attr change does NOT fix the V4 hazard -> must roll back!
        let noop_attr = IrPatch::SetKernelAttr {
            kernel: "raw_hazard".into(),
            no_frame: Some(true),
            constant_time: None,
            refines: None,
        };
        let res = apply_checked_patch_batch(&mut m, &[noop_attr], Some(&before), None, true);
        assert!(!res.ok && !res.committed);
        assert!(res.repair_report.is_some());
        assert_eq!(module_sha256(&m), before, "module must remain untouched on rollback");
    }

    #[test]
    fn test_graph_query_filters() {
        let m = make_v4_hazard_module();
        let all = query_module_graph(&m, None, None, None);
        assert_eq!(all.total_kernels, 1);
        assert_eq!(all.matched_nodes.len(), 2);

        let only_load = query_module_graph(&m, Some("raw_hazard"), None, Some("Load"));
        assert_eq!(only_load.matched_nodes.len(), 1);
        assert_eq!(only_load.matched_nodes[0].handle, "raw_hazard::ld1");

        let miss = query_module_graph(&m, Some("nonexistent"), None, None);
        assert!(miss.matched_nodes.is_empty());
    }

    #[test]
    fn test_x86_byte_verifier_on_real_emit_metal_x86_64() {
        let src = r#"
@metal(target = "x86_64", abi = "sysv64", features = ["cmov"], no_frame = true, refines = collatz_step)
fn collatz_step_metal(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let half: gp<i64> = sar(x, 1);
    let odd: gp<i64> = lea_affine(x, 3, 1);
    let is_even = test_zero(x, 1);
    let res: gp<i64> = select(is_even, half, odd);
    return res;
}
"#;
        let m = parse_metal_source("collatz_verify", src).expect("parse metal");
        let em = emit_metal_x86_64(&m, None).expect("emit x86_64");
        let rep = verify_x86_64_machine_code(&em.artifact.code);
        assert!(
            rep.ok && rep.ends_with_ret && rep.wrong_acc == 0,
            "real emit_metal_x86_64 bytes failed verifier: {:?}",
            rep
        );
    }

    #[test]
    fn test_x86_byte_verifier_rejects_forbidden_and_mid_instruction_jump() {
        // 1. Forbidden syscall (0F 05)
        let r_sys = verify_x86_64_machine_code(&[0x0F, 0x05, 0xC3]);
        assert!(!r_sys.ok && r_sys.violations.iter().any(|v| v.code == "X86-FORBIDDEN-OP"));

        // 2. Forbidden int 0x80 (CD 80)
        let r_int = verify_x86_64_machine_code(&[0xCD, 0x80, 0xC3]);
        assert!(!r_int.ok && r_int.violations.iter().any(|v| v.code == "X86-FORBIDDEN-OP"));

        // 3. Valid short forward jump over a 2-byte xor eax, eax (31 C0) to ret (C3)
        let r_ok = verify_x86_64_machine_code(&[0xEB, 0x02, 0x31, 0xC0, 0xC3]);
        assert!(r_ok.ok && r_ok.branch_targets_checked == 1, "{:?}", r_ok);

        // 4. Mid-instruction jump gadget: EB 01 jumps into byte 1 of `31 C0` (offset 3, not a boundary!)
        let r_gadget = verify_x86_64_machine_code(&[0xEB, 0x01, 0x31, 0xC0, 0xC3]);
        assert!(
            !r_gadget.ok && r_gadget.violations.iter().any(|v| v.code == "X86-BRANCH-MID-INSTR"),
            "mid-instruction jump gadget must be rejected: {:?}",
            r_gadget
        );
    }
}
