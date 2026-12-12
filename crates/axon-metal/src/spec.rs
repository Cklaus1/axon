//! Unified ISA Specification Table (`MetalOpSpec`), ISLE-style instruction selector,
//! and Target Memory-Model Cache Lowering Table (§6.1, §7.1).

use serde::{Deserialize, Serialize};

use crate::ir::{AddrSpace, MemOrder, MemScope, MetalOp, TargetArch};

/// Explicit hardware state side effects (`V3` implicit reads/writes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HwState {
    Flags,
    Vcc,
    ExecLo,
    RdxRax,
    Rcx,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct MetalOpSpec {
    pub target: TargetArch,
    pub mnemonic: &'static str,
    pub max_scalar_bus_reads: u8,
    pub align_regs: u8,
    pub ct_safe: bool,
    pub latency_cycles: u8,
    pub min_stall: u8,
    pub required_align_bytes: u32,
    pub implicit_reads: &'static [HwState],
    pub implicit_writes: &'static [HwState],
}

/// ISLE-style zero-allocation instruction matcher mapping `(TargetArch, &MetalOp)` to `MetalOpSpec`.
pub fn select_op_spec(target: TargetArch, op: &MetalOp) -> MetalOpSpec {
    match (target, op) {
        // ---- x86_64 ----
        (TargetArch::X86_64, MetalOp::Add { .. }) => MetalOpSpec {
            target,
            mnemonic: "add",
            max_scalar_bus_reads: 2,
            align_regs: 1,
            ct_safe: true,
            latency_cycles: 1,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[HwState::Flags],
        },
        (TargetArch::X86_64, MetalOp::Sub { .. }) => MetalOpSpec {
            target,
            mnemonic: "sub",
            max_scalar_bus_reads: 2,
            align_regs: 1,
            ct_safe: true,
            latency_cycles: 1,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[HwState::Flags],
        },
        (TargetArch::X86_64, MetalOp::Mul { .. }) => MetalOpSpec {
            target,
            mnemonic: "imul",
            max_scalar_bus_reads: 2,
            align_regs: 1,
            ct_safe: true,
            latency_cycles: 3,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (TargetArch::X86_64, MetalOp::Div { .. } | MetalOp::Rem { .. }) => MetalOpSpec {
            target,
            mnemonic: "idiv",
            max_scalar_bus_reads: 2,
            align_regs: 1,
            ct_safe: false, // Variable-latency hardware divider: forbidden on secret<T>!
            latency_cycles: 25,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[HwState::RdxRax, HwState::Flags],
        },
        (TargetArch::X86_64, MetalOp::Fma { .. }) => MetalOpSpec {
            target,
            mnemonic: "vfmadd231pd",
            max_scalar_bus_reads: 2,
            align_regs: 1,
            ct_safe: false,
            latency_cycles: 4,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (TargetArch::X86_64, MetalOp::Sqrt { .. }) => MetalOpSpec {
            target,
            mnemonic: "sqrtsd",
            max_scalar_bus_reads: 1,
            align_regs: 1,
            ct_safe: false,
            latency_cycles: 14,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (TargetArch::X86_64, MetalOp::CountedLoop { .. }) => MetalOpSpec {
            target,
            mnemonic: "loop",
            max_scalar_bus_reads: 2,
            align_regs: 1,
            ct_safe: false,
            latency_cycles: 1,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (TargetArch::X86_64, MetalOp::IntToFloat { .. }) => MetalOpSpec {
            target,
            mnemonic: "cvtsi2sd",
            max_scalar_bus_reads: 1,
            align_regs: 1,
            ct_safe: false,
            latency_cycles: 4,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (TargetArch::X86_64, MetalOp::FloatToInt { .. }) => MetalOpSpec {
            target,
            mnemonic: "cvttsd2si",
            max_scalar_bus_reads: 1,
            align_regs: 1,
            ct_safe: false,
            latency_cycles: 4,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (TargetArch::X86_64, MetalOp::FloatToFloat { .. }) => MetalOpSpec {
            target,
            mnemonic: "cvtss2sd",
            max_scalar_bus_reads: 1,
            align_regs: 1,
            ct_safe: false,
            latency_cycles: 4,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (TargetArch::X86_64, MetalOp::Round { .. }) => MetalOpSpec {
            target,
            mnemonic: "roundsd",
            max_scalar_bus_reads: 1,
            align_regs: 1,
            ct_safe: false,
            latency_cycles: 6,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (TargetArch::X86_64, MetalOp::Abs { .. }) => MetalOpSpec {
            target,
            mnemonic: "andpd",
            max_scalar_bus_reads: 1,
            align_regs: 1,
            ct_safe: false,
            latency_cycles: 2,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (TargetArch::X86_64, MetalOp::SignExtend { .. }) => MetalOpSpec {
            target,
            mnemonic: "movsxd",
            max_scalar_bus_reads: 1,
            align_regs: 1,
            ct_safe: true,
            latency_cycles: 1,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (TargetArch::X86_64, MetalOp::LeaAffine { .. }) => MetalOpSpec {
            target,
            mnemonic: "lea",
            max_scalar_bus_reads: 2,
            align_regs: 1,
            ct_safe: true,
            latency_cycles: 1,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (TargetArch::X86_64, MetalOp::Select { .. }) => MetalOpSpec {
            target,
            mnemonic: "cmovcc",
            max_scalar_bus_reads: 2,
            align_regs: 1,
            ct_safe: true,
            latency_cycles: 1,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[HwState::Flags],
            implicit_writes: &[],
        },
        (TargetArch::X86_64, MetalOp::Load { align_bytes, .. }) => MetalOpSpec {
            target,
            mnemonic: if *align_bytes >= 32 { "vmovapd" } else { "vmovupd" },
            max_scalar_bus_reads: 2,
            align_regs: 1,
            ct_safe: true,
            latency_cycles: 4,
            min_stall: 0,
            required_align_bytes: if *align_bytes >= 32 { 32 } else { 1 },
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (TargetArch::X86_64, MetalOp::Cmp { .. }) => MetalOpSpec {
            target,
            mnemonic: "cmp",
            max_scalar_bus_reads: 2,
            align_regs: 1,
            ct_safe: true,
            latency_cycles: 1,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[HwState::Flags],
        },
        // ---- AMD RDNA 3.5 (gfx1151) ----
        (TargetArch::Gfx1151, MetalOp::Fma { .. }) => MetalOpSpec {
            target,
            mnemonic: "v_fma_f64",
            max_scalar_bus_reads: 2,
            align_regs: 2,
            ct_safe: false,
            latency_cycles: 8,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (TargetArch::Gfx1151, MetalOp::Cmp { .. }) => MetalOpSpec {
            target,
            mnemonic: "v_cmp",
            max_scalar_bus_reads: 2,
            align_regs: 1,
            ct_safe: true,
            latency_cycles: 1,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[HwState::Vcc],
        },
        (TargetArch::Gfx1151, MetalOp::Select { .. }) => MetalOpSpec {
            target,
            mnemonic: "v_cndmask_b32",
            max_scalar_bus_reads: 2,
            align_regs: 1,
            ct_safe: true,
            latency_cycles: 1,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[HwState::Vcc],
            implicit_writes: &[],
        },
        (TargetArch::Gfx1151, MetalOp::Load { space: AddrSpace::Global | AddrSpace::Flat, .. }) => MetalOpSpec {
            target,
            mnemonic: "global_load_b64",
            max_scalar_bus_reads: 2,
            align_regs: 2,
            ct_safe: true,
            latency_cycles: 80,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (TargetArch::Gfx1151, MetalOp::Store { space: AddrSpace::Global | AddrSpace::Flat, .. }) => MetalOpSpec {
            target,
            mnemonic: "global_store_b64",
            max_scalar_bus_reads: 2,
            align_regs: 2,
            ct_safe: true,
            latency_cycles: 40,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (TargetArch::Gfx1151, MetalOp::Wmma { .. }) => MetalOpSpec {
            target,
            mnemonic: "v_wmma_f32_16x16x16_f16",
            max_scalar_bus_reads: 2,
            align_regs: 2,
            ct_safe: false,
            latency_cycles: 16,
            min_stall: 0,
            required_align_bytes: 16,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        // ---- NVIDIA Blackwell (sm_120 / sm_100a) ----
        (TargetArch::Sm120 | TargetArch::Sm100a, MetalOp::Fma { .. }) => MetalOpSpec {
            target,
            mnemonic: "FFMA",
            max_scalar_bus_reads: 1,
            align_regs: 1,
            ct_safe: false,
            latency_cycles: 4,
            min_stall: 1,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (TargetArch::Sm120 | TargetArch::Sm100a, MetalOp::Select { .. }) => MetalOpSpec {
            target,
            mnemonic: "SEL",
            max_scalar_bus_reads: 1,
            align_regs: 1,
            ct_safe: true,
            latency_cycles: 2,
            min_stall: 1,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (TargetArch::Sm120 | TargetArch::Sm100a, MetalOp::TmaLoad { .. }) => MetalOpSpec {
            target,
            mnemonic: "cp.async.bulk.tensor",
            max_scalar_bus_reads: 1,
            align_regs: 1,
            ct_safe: false,
            latency_cycles: 120,
            min_stall: 1,
            required_align_bytes: 16,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (TargetArch::Sm100a, MetalOp::Tcgen05Mma { .. }) => MetalOpSpec {
            target,
            mnemonic: "tcgen05.mma",
            max_scalar_bus_reads: 1,
            align_regs: 2,
            ct_safe: false,
            latency_cycles: 32,
            min_stall: 1,
            required_align_bytes: 128,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (TargetArch::Sm120 | TargetArch::Sm100a, MetalOp::MmaSync { .. }) => MetalOpSpec {
            target,
            mnemonic: "mma.sync.aligned",
            max_scalar_bus_reads: 1,
            align_regs: 2,
            ct_safe: false,
            latency_cycles: 16,
            min_stall: 1,
            required_align_bytes: 16,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (TargetArch::Sm120 | TargetArch::Sm100a, MetalOp::Div { .. } | MetalOp::Rem { .. })
        | (TargetArch::Gfx1151, MetalOp::Div { .. } | MetalOp::Rem { .. }) => MetalOpSpec {
            target,
            mnemonic: "div_varlat",
            max_scalar_bus_reads: 2,
            align_regs: 1,
            ct_safe: false,
            latency_cycles: 24,
            min_stall: if matches!(target, TargetArch::Sm120 | TargetArch::Sm100a) { 1 } else { 0 },
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        (
            _,
            MetalOp::IntConst { .. }
            | MetalOp::Add { .. }
            | MetalOp::Sub { .. }
            | MetalOp::Mul { .. }
            | MetalOp::Sar { .. }
            | MetalOp::Shl { .. }
            | MetalOp::Shr { .. }
            | MetalOp::BitAnd { .. }
            | MetalOp::BitOr { .. }
            | MetalOp::BitXor { .. }
            | MetalOp::LeaAffine { .. }
            | MetalOp::IndexBytes { .. }
            | MetalOp::Cmp { .. }
            | MetalOp::VMov { .. }
            | MetalOp::Declassify { .. }
            | MetalOp::Load { .. }
            | MetalOp::Store { .. },
        ) => MetalOpSpec {
            target,
            mnemonic: "metal_ct_alu",
            max_scalar_bus_reads: if target == TargetArch::Gfx1151 { 2 } else { 1 },
            align_regs: 1,
            ct_safe: true,
            latency_cycles: 1,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[],
        },
        // Fail-closed default: unknown / side-effecting / call / transfer ops are NOT ct_safe!
        _ => MetalOpSpec {
            target,
            mnemonic: "metal_op",
            max_scalar_bus_reads: if target == TargetArch::Gfx1151 { 2 } else { 1 },
            align_regs: 1,
            ct_safe: false,
            latency_cycles: 1,
            min_stall: 0,
            required_align_bytes: 1,
            implicit_reads: &[],
            implicit_writes: &[],
        },
    }
}

/// Target Memory-Model Lowering Table (§6.1, checked by `V5`).
/// Returns `Some(lowering_sequence)` for legal `(TargetArch, AddrSpace, MemOrder, MemScope)`
/// tuples, or `None` if unsupported (causing `V5` to reject fail-closed).
pub fn lower_memory_model(
    target: TargetArch,
    space: AddrSpace,
    order: MemOrder,
    scope: MemScope,
) -> Option<&'static str> {
    if order == MemOrder::Relaxed {
        return Some("plain_op");
    }
    match (target, space, order, scope) {
        (TargetArch::X86_64, AddrSpace::Global | AddrSpace::Stack | AddrSpace::Mmio, MemOrder::Acquire | MemOrder::Release, _) => {
            Some("x86_tso_ordered")
        }
        (TargetArch::X86_64, AddrSpace::Global | AddrSpace::Mmio, MemOrder::AcqRel | MemOrder::SeqCst, _) => {
            Some("mfence_or_lock")
        }
        (TargetArch::Gfx1151, AddrSpace::Global | AddrSpace::Flat, MemOrder::Release | MemOrder::AcqRel | MemOrder::SeqCst, MemScope::Wg | MemScope::Device | MemScope::System) => {
            Some("s_waitcnt_vscnt_0 + glc_dlc + gl0_gl2_wb")
        }
        (TargetArch::Gfx1151, AddrSpace::Global | AddrSpace::Flat, MemOrder::Acquire, MemScope::Wg | MemScope::Device | MemScope::System) => {
            Some("glc_dlc_load + s_waitcnt_vmcnt_0 + gl0_inv")
        }
        (TargetArch::Gfx1151, AddrSpace::Lds, _, MemScope::Wave | MemScope::Wg) => {
            Some("s_waitcnt_lgkmcnt_0")
        }
        (TargetArch::Sm120 | TargetArch::Sm100a, AddrSpace::Global, _, MemScope::Wg | MemScope::Device | MemScope::System) => {
            Some("strong_scope_membar")
        }
        (TargetArch::Sm120 | TargetArch::Sm100a, AddrSpace::Shared, _, MemScope::Wave | MemScope::Wg) => {
            Some("membar_cta")
        }
        // Reject impossible combinations (e.g., system-scope ordering on workgroup-local LDS/Shared, or Kernarg writes)
        _ => None,
    }
}
