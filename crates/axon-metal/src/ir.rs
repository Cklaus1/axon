//! Canonical Axon Metal v0.3 SSA-DAG IR (`axon.metal.ir/1`).
//!
//! Structured control flow + explicit register classes + hardware-faithful async tokens +
//! residency/layout/secret-taint typing + canonical SHA-256 content addressing.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::layout::LayoutSpec;

pub const METAL_IR_SCHEMA: &str = "axon.metal.ir/1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetArch {
    X86_64,
    Gfx1151,
    Sm120,
    Sm100a,
}

impl TargetArch {
    pub fn as_str(&self) -> &'static str {
        match self {
            TargetArch::X86_64 => "x86_64",
            TargetArch::Gfx1151 => "gfx1151",
            TargetArch::Sm120 => "sm_120",
            TargetArch::Sm100a => "sm_100a",
        }
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        match s {
            "x86_64" => Some(Self::X86_64),
            "gfx1151" => Some(Self::Gfx1151),
            "sm_120" => Some(Self::Sm120),
            "sm_100a" => Some(Self::Sm100a),
            _ => None,
        }
    }

    pub fn is_gpu(&self) -> bool {
        !matches!(self, TargetArch::X86_64)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetalAbi {
    SysV64,
    AmdhsaWave32,
    PtxKernel,
    SassKernel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AddrSpace {
    Global,
    Flat,
    Lds,
    Shared,
    Tmem,
    Stack,
    Kernarg,
    Mmio,
}

/// Physical memory residency qualifier (Vx-inspired, verified by `V13`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Residency {
    CpuDram,
    GpuVram { node: String },
    GpuGtt { node: String, coherent: bool, uncached: bool },
    Lds,
    Smem,
    Tmem,
}

impl Residency {
    pub fn domain_key(&self) -> &'static str {
        match self {
            Residency::CpuDram => "cpu_dram",
            Residency::GpuVram { .. } => "gpu_vram",
            Residency::GpuGtt { .. } => "gpu_gtt",
            Residency::Lds => "lds",
            Residency::Smem => "smem",
            Residency::Tmem => "tmem",
        }
    }

    pub fn is_accessible_by(&self, target: TargetArch) -> bool {
        match (self, target) {
            (Residency::CpuDram, TargetArch::X86_64) => true,
            (Residency::GpuGtt { coherent: true, .. }, TargetArch::X86_64) => true,
            (Residency::GpuGtt { .. } | Residency::GpuVram { .. } | Residency::Lds, TargetArch::Gfx1151) => true,
            (Residency::GpuVram { .. } | Residency::Smem, TargetArch::Sm120) => true,
            (Residency::GpuVram { .. } | Residency::Smem | Residency::Tmem, TargetArch::Sm100a) => true,
            _ => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemOrder {
    Relaxed,
    Acquire,
    Release,
    AcqRel,
    SeqCst,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemScope {
    Lane,
    Wave,
    Wg,
    Device,
    System,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegClass {
    Gp,
    Xmm,
    Ymm,
    Zmm,
    Sgpr,
    Vgpr,
    Pred,
    Flags,
    Tile,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScalarType {
    U8,
    I32,
    U32,
    I64,
    U64,
    F16,
    Bf16,
    F32,
    F64,
    Bool,
    Void,
}

impl ScalarType {
    pub fn byte_size(&self) -> u32 {
        match self {
            ScalarType::U8 | ScalarType::Bool => 1,
            ScalarType::F16 | ScalarType::Bf16 => 2,
            ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => 4,
            ScalarType::I64 | ScalarType::U64 | ScalarType::F64 => 8,
            ScalarType::Void => 0,
        }
    }

    pub fn is_float(&self) -> bool {
        matches!(self, ScalarType::F16 | ScalarType::Bf16 | ScalarType::F32 | ScalarType::F64)
    }

    pub fn is_signed_int(&self) -> bool {
        matches!(self, ScalarType::I32 | ScalarType::I64)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetalType {
    Scalar(ScalarType),
    Vec { lanes: u16, elem: ScalarType },
    Ptr {
        space: AddrSpace,
        elem: ScalarType,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        layout: Option<LayoutSpec>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        residency: Option<Residency>,
        #[serde(default)]
        noalias: bool,
    },
    Tile { m: u16, n: u16, elem: ScalarType },
    /// Jasmin-inspired zero-cost compile-time secret qualifier (`V15`).
    Secret(Box<MetalType>),
}

impl MetalType {
    pub fn scalar(s: ScalarType) -> Self {
        Self::Scalar(s)
    }

    pub fn is_secret(&self) -> bool {
        matches!(self, MetalType::Secret(_))
    }

    pub fn strip_secret(&self) -> &MetalType {
        match self {
            MetalType::Secret(inner) => inner.strip_secret(),
            other => other,
        }
    }

    pub fn is_float(&self) -> bool {
        match self.strip_secret() {
            MetalType::Scalar(s) => s.is_float(),
            MetalType::Vec { elem, .. } | MetalType::Tile { elem, .. } => elem.is_float(),
            MetalType::Ptr { .. } => false,
            MetalType::Secret(_) => unreachable!(),
        }
    }

    pub fn byte_size(&self) -> u32 {
        match self.strip_secret() {
            MetalType::Scalar(s) => s.byte_size(),
            MetalType::Vec { lanes, elem } => (*lanes as u32) * elem.byte_size(),
            MetalType::Ptr { .. } => 8,
            MetalType::Tile { m, n, elem } => (*m as u32) * (*n as u32) * elem.byte_size(),
            MetalType::Secret(_) => unreachable!(),
        }
    }
}

/// Hardware-faithful async resource token kind (v0.3 §5.3).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TokenKind {
    /// RDNA 3.5 VMEM read FIFO (`vmcnt`, 6-bit).
    Vm { seq: u32 },
    /// RDNA 3.5 VMEM store FIFO (`vscnt`, 6-bit).
    Vs { seq: u32 },
    /// RDNA 3.5 LDS FIFO (`lgkmcnt`, 6-bit).
    Lds { seq: u32 },
    /// RDNA 3.5 SMEM (`ordered = false`, forces `lgkmcnt(0)` when mixed with LDS).
    Smem,
    /// Blackwell SASS destination write scoreboard (`SB0..SB5`).
    SbWr { bar: u8 },
    /// Blackwell SASS async source read scoreboard (`SB0..SB5`).
    SbRd { bar: u8 },
    /// Blackwell TMA `mbarrier` transaction + phase token.
    Mbar { id: u8, phase: u8, tx_bytes: u32 },
    /// Blackwell generic <-> async proxy visibility token (`fence.proxy.async`).
    AsyncProxy,
    /// Datacenter Blackwell `sm_100a` Tensor Memory lifecycle capability (`tmem.alloc`/`tmem.dealloc`).
    TmemAlloc { cols: u32 },
    /// Discrete interconnect DMA transfer token.
    Dma,
    /// User-mode AQL queue linear capability chain (`V11`).
    AqlSlot { queue: String, ticket: u64 },
    AqlBody { queue: String, ticket: u64 },
    AqlPub { queue: String, ticket: u64 },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PinSpec {
    Reg(String),
    Kernarg(u32),
    Stack(i32),
}

/// Explicit instruction-level microarchitectural scheduling metadata (`V12`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SchedMeta {
    pub stall: u8,
    pub yield_hint: bool,
    pub wr_bar: Option<u8>,
    pub rd_bar: Option<u8>,
    pub wait_mask: u8,
    /// Source operand indices marked for SASS operand reuse cache (forbidden on `secret<T>`).
    #[serde(default)]
    pub reuse: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReduceKind {
    Sum,
    Max,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    TestZero,
}

/// IEEE-754 scalar rounding mode for `MetalOp::Round` (SSE4.1 `roundsd`/`roundss`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoundMode {
    Floor,
    Ceil,
    Trunc,
    Nearest,
}

/// Explicit SSA loop-carried variable descriptor for `MetalOp::CountedLoop`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoopCarry {
    /// SSA name bound inside the loop body (and after loop exit) holding the carried value.
    pub phi_id: String,
    /// Outer SSA name supplying the initial value before iteration 0.
    pub init_id: String,
    /// SSA name evaluated at the end of each iteration and moved back into `phi_id`.
    pub next_id: String,
    /// Scalar type (`Scalar(I64)` or `Scalar(F64)`, non-Secret).
    pub ty: MetalType,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetalOp {
    IntConst { value: i64 },
    FloatConst { value: f64 },
    Add { lhs: String, rhs: String },
    Sub { lhs: String, rhs: String },
    Mul { lhs: String, rhs: String },
    /// Signed/unsigned integer division; requires `V9` proof when speculated.
    Div { lhs: String, rhs: String, proven_safe: bool },
    Rem { lhs: String, rhs: String, proven_safe: bool },
    Fma { a: String, b: String, c: String },
    Sar { val: String, shift: u8 },
    Shl { val: String, shift: u8 },
    Shr { val: String, shift: u8 },
    BitAnd { lhs: String, rhs: String },
    BitOr { lhs: String, rhs: String },
    BitXor { lhs: String, rhs: String },
    /// `base + base * scale + disp` (`x86_64` 1-cycle `lea` with `scale ∈ {1,2,4,8}` or `base*3+1`).
    LeaAffine { base: String, mul: i64, add: i64 },
    /// Element index -> 64-bit byte offset (`widen_u64(idx) * sizeof(elem)`).
    IndexBytes { idx: String, elem: ScalarType },
    Cmp { pred: CmpOp, lhs: String, rhs: String },
    /// Branchless select (`CMOVcc` / `v_cndmask` / `SEL`).
    Select { cond: String, then_val: String, else_val: String },
    /// Explicit audited constant-time declassification (`V15`).
    Declassify { val: String },
    /// Explicit lane reduction (`vgpr -> sgpr`) allowed by `V3`.
    ReadFirstLane { val: String },
    /// Explicit materialization into VGPR (satisfies GFX11 constant-bus limit).
    VMov { val: String },
    /// Wave-3/4 first-class warp butterfly reduction (`shfl.sync.bfly.b32` / wave32 reduce).
    WarpReduce { kind: ReduceKind, val: String },
    /// Fast hardware reciprocal square root (`rsqrt.approx.f32` / `v_rsq_f32`).
    Rsqrt { val: String },
    /// IEEE-754 f64 square root (`sqrtsd`).
    Sqrt { val: String },
    /// Fast hardware base-2 exponential (`ex2.approx.f32` / `v_exp_f32`).
    Exp2 { val: String },
    /// Signed 64-bit integer to IEEE-754 f64 conversion (`cvtsi2sd`).
    IntToFloat { val: String },
    /// IEEE-754 f64 to signed 64-bit integer truncation toward zero (`cvttsd2si`).
    FloatToInt { val: String },
    /// Native IEEE-754 f32<->f64 conversion (`cvtss2sd` / `cvtsd2ss`).
    FloatToFloat { val: String },
    /// IEEE-754 scalar rounding (`roundsd` / `roundss`: floor, ceil, trunc, nearest).
    Round { mode: RoundMode, val: String },
    /// IEEE-754 bit-exact floating-point absolute value (clears sign bit).
    Abs { val: String },
    /// Signed 32-bit to 64-bit integer sign extension (`movsxd`).
    SignExtend { val: String },
    /// 128-bit vectorized load (`ld.global.v4.f32`, requires 16-byte alignment in V5).
    LoadVec4 {
        base: String,
        byte_off: String,
        space: AddrSpace,
        async_op: bool,
        align_bytes: u32,
    },
    /// 128-bit vectorized store (`st.global.v4.f32`, requires 16-byte alignment in V5).
    StoreVec4 {
        base: String,
        byte_off: String,
        vals: [String; 4],
        space: AddrSpace,
        align_bytes: u32,
    },
    /// Explicit `x86_64` `vzeroupper` consuming `avx_upper_dirty`.
    VZeroUpper,
    /// Wave/CTA global thread id (`gid_x`).
    GidX,
    /// Load with explicit byte offset, address space, ordering, scope, and opcode alignment.
    Load {
        base: String,
        byte_off: String,
        space: AddrSpace,
        async_op: bool,
        order: MemOrder,
        scope: MemScope,
        align_bytes: u32,
        /// Optional claim that access is bank-conflict-free across active wave lanes (`V14`).
        #[serde(default)]
        claim_conflict_free: bool,
    },
    /// Store with explicit byte offset, address space, ordering, scope, and lane-injectivity proof.
    Store {
        base: String,
        byte_off: String,
        val: String,
        space: AddrSpace,
        order: MemOrder,
        scope: MemScope,
        align_bytes: u32,
        #[serde(default)]
        lane_injective: bool,
    },
    Await { tokens: Vec<String> },
    Fence { scope: MemScope, order: MemOrder },
    FenceProxyAsync { tokens: Vec<String> },
    Barrier {
        scope: MemScope,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bar_id: Option<u8>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        participants: Option<u32>,
    },
    /// Blackwell TMA bulk async load (completes via `token<mbar>` + `token<async_proxy>`).
    TmaLoad {
        src: String,
        dst_smem: String,
        mbar_id: u8,
        phase: u8,
        tx_bytes: u32,
    },
    /// Datacenter Blackwell `sm_100a` `tcgen05.mma` (REJECTED on `sm_120` by `V13`!).
    Tcgen05Mma { a: String, b: String, acc_tmem: String },
    /// Datacenter Blackwell `sm_100a` linear Tensor Memory allocation (`tmem.alloc`, REJECTED on `sm_120`).
    TmemAlloc { cols: u32 },
    /// Datacenter Blackwell `sm_100a` linear Tensor Memory deallocation (`tmem.dealloc`, consumes `token<tmem_alloc>`).
    TmemDealloc { alloc_tok: String },
    /// Workstation/Datacenter Blackwell `mma.sync` warp-level tensor core op.
    MmaSync { a: String, b: String, c: String },
    /// AMD RDNA 3.5 `WMMA` wave32 matrix op.
    Wmma { a: String, b: String, c: String },
    /// User-mode AQL queue chain (`V11`).
    AqlReserveSlot { queue: String, ticket: u64 },
    AqlWritePayload { queue: String, ticket: u64, slot_tok: String },
    AqlPublishHeader32 { queue: String, ticket: u64, body_tok: String },
    DoorbellRing64 { queue: String, ticket: u64, pub_tok: String, new_wptr: String },
    /// Cross-residency transfer / zero-copy coherent view (`V13`).
    ViewCoherent { src: String, src_res: Residency, dst_res: Residency },
    TransferDma { src: String, src_res: Residency, dst_res: Residency },
    /// Call to external or sibling `@metal` function (checked by `V7`/`V8`).
    Call { callee: String, args: Vec<String> },
    /// Wave-uniform structured branch (`V6`: `cond` must be uniform on GPU).
    If {
        cond: String,
        then_body: Vec<MetalNode>,
        else_body: Vec<MetalNode>,
    },
    /// SIMT divergent predicated/EXEC-mask block (`V6`).
    Mask {
        cond: String,
        body: Vec<MetalNode>,
        #[serde(default)]
        else_body: Vec<MetalNode>,
    },
    /// Wave-uniform structured loop with explicit loop-carried `iter_tokens` and optional `exit_tokens` (`V6`).
    Loop {
        cond: String,
        #[serde(default)]
        iter_tokens: Vec<String>,
        #[serde(default)]
        exit_tokens: Vec<String>,
        body: Vec<MetalNode>,
    },
    /// Structured runtime-bound counted loop (`for iv in start..end step step`) with
    /// explicit SSA loop-carried accumulators (`carries`).
    CountedLoop {
        iv_id: String,
        start: String,
        end: String,
        step: i64,
        #[serde(default)]
        carries: Vec<LoopCarry>,
        body: Vec<MetalNode>,
    },
    /// Divergent SIMT EXEC-mask loop (`s_and_saveexec` / break mask).
    WhileMask {
        cond: String,
        body: Vec<MetalNode>,
    },
    Break,
    Continue,
    Return { value: Option<String> },
    /// Proof that two byte-range spans are provably non-overlapping (`V5` disjoint-bytes guard).
    DisjointBytes {
        a: String,
        a_bytes: String,
        b: String,
        b_bytes: String,
    },
    /// Explicitly zero a stack slot that held a secret value (`V15` CT spill cleanup).
    ZeroStackSlot {
        slot: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetalNode {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ty: Option<MetalType>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<RegClass>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pin: Option<PinSpec>,
    /// Optional async linear token produced by this op (named `token_id`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_token: Option<(String, TokenKind)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sched: Option<SchedMeta>,
    /// Marks intentional wave-uniform side-effects inside a `mask` block (`V6`).
    #[serde(default)]
    pub wave_uniform_effect: bool,
    pub op: MetalOp,
}

impl MetalNode {
    pub fn new(id: impl Into<String>, op: MetalOp) -> Self {
        Self {
            id: id.into(),
            ty: None,
            class: None,
            pin: None,
            out_token: None,
            sched: None,
            wave_uniform_effect: false,
            op,
        }
    }

    pub fn with_ty(mut self, ty: MetalType, class: RegClass) -> Self {
        self.ty = Some(ty);
        self.class = Some(class);
        self
    }

    pub fn with_token(mut self, tok_name: impl Into<String>, kind: TokenKind) -> Self {
        self.out_token = Some((tok_name.into(), kind));
        self
    }

    pub fn with_sched(mut self, sched: SchedMeta) -> Self {
        self.sched = Some(sched);
        self
    }

    pub fn with_pin(mut self, pin: PinSpec) -> Self {
        self.pin = Some(pin);
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetalParam {
    pub name: String,
    pub ty: MetalType,
    pub class: RegClass,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pin: Option<PinSpec>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetalKernel {
    pub name: String,
    pub is_kernel: bool,
    pub target: TargetArch,
    pub abi: MetalAbi,
    pub wave_size: u32,
    #[serde(default)]
    pub features: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refines: Option<String>,
    #[serde(default)]
    pub fast_math: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain: Option<String>,
    #[serde(default)]
    pub constant_time: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine: Option<String>,
    #[serde(default)]
    pub no_frame: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vgpr_limit: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sgpr_limit: Option<u32>,
    #[serde(default)]
    pub lds_bytes: u32,
    #[serde(default)]
    pub tmem_bytes: u32,
    pub params: Vec<MetalParam>,
    pub ret_type: MetalType,
    pub body: Vec<MetalNode>,
}

/// Machine-actionable structured patch applied to a [`MetalModule`] (Wave F1).
///
/// Patches address kernels and (nested) SSA nodes by name so verifier `FixHint`s can be
/// converted into deterministic IR mutations for one-shot repair loops.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "patch_kind", rename_all = "snake_case")]
pub enum IrPatch {
    ReplaceNode { kernel: String, node_id: String, new_node: MetalNode },
    InsertBefore { kernel: String, before_node_id: String, new_node: MetalNode },
    InsertAtEnd { kernel: String, new_node: MetalNode },
    RemoveNode { kernel: String, node_id: String },
    ReplaceKernelBody { kernel: String, new_body: Vec<MetalNode> },
    SetKernelAttr {
        kernel: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        no_frame: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        constant_time: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        refines: Option<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetalModule {
    pub schema: String,
    pub name: String,
    pub kernels: Vec<MetalKernel>,
}

impl MetalModule {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            schema: METAL_IR_SCHEMA.into(),
            name: name.into(),
            kernels: Vec::new(),
        }
    }

    /// Apply a machine-actionable [`IrPatch`], returning `Err` when the target kernel or
    /// `node_id` is not found. Node-addressed patches recurse into nested `If`/`Mask`/`Loop`/
    /// `CountedLoop`/`WhileMask` bodies (outermost match wins).
    pub fn apply_ir_patch(&mut self, patch: &IrPatch) -> std::result::Result<(), String> {
        let ki = self
            .kernels
            .iter()
            .position(|k| k.name == *match patch {
                IrPatch::ReplaceNode { kernel, .. }
                | IrPatch::InsertBefore { kernel, .. }
                | IrPatch::InsertAtEnd { kernel, .. }
                | IrPatch::RemoveNode { kernel, .. }
                | IrPatch::ReplaceKernelBody { kernel, .. }
                | IrPatch::SetKernelAttr { kernel, .. } => kernel,
            })
            .ok_or_else(|| match patch {
                IrPatch::ReplaceNode { kernel, .. }
                | IrPatch::InsertBefore { kernel, .. }
                | IrPatch::InsertAtEnd { kernel, .. }
                | IrPatch::RemoveNode { kernel, .. }
                | IrPatch::ReplaceKernelBody { kernel, .. }
                | IrPatch::SetKernelAttr { kernel, .. } => {
                    format!("kernel `{kernel}` not found in module `{}`", self.name)
                }
            })?;
        match patch {
            IrPatch::ReplaceNode { node_id, new_node, .. } => {
                if !replace_node_in_body(&mut self.kernels[ki].body, node_id, new_node.clone()) {
                    return Err(format!(
                        "node `{node_id}` not found in kernel `{}`",
                        self.kernels[ki].name
                    ));
                }
            }
            IrPatch::InsertBefore { before_node_id, new_node, .. } => {
                if !insert_before_in_body(&mut self.kernels[ki].body, before_node_id, new_node.clone()) {
                    return Err(format!(
                        "node `{before_node_id}` not found in kernel `{}`",
                        self.kernels[ki].name
                    ));
                }
            }
            IrPatch::InsertAtEnd { new_node, .. } => {
                self.kernels[ki].body.push(new_node.clone());
            }
            IrPatch::RemoveNode { node_id, .. } => {
                if !remove_node_from_body(&mut self.kernels[ki].body, node_id) {
                    return Err(format!(
                        "node `{node_id}` not found in kernel `{}`",
                        self.kernels[ki].name
                    ));
                }
            }
            IrPatch::ReplaceKernelBody { new_body, .. } => {
                self.kernels[ki].body = new_body.clone();
            }
            IrPatch::SetKernelAttr { no_frame, constant_time, refines, .. } => {
                let k = &mut self.kernels[ki];
                if let Some(v) = no_frame {
                    k.no_frame = *v;
                }
                if let Some(v) = constant_time {
                    k.constant_time = *v;
                }
                if let Some(v) = refines {
                    k.refines = Some(v.clone());
                }
            }
        }
        Ok(())
    }

    /// Deterministic canonical SHA-256 digest of the serialized SSA-DAG.
    pub fn dag_sha256(&self) -> String {
        let bytes = serde_json::to_vec(self).unwrap_or_default();
        let mut h = Sha256::new();
        h.update(&bytes);
        let d = h.finalize();
        let mut hex = String::with_capacity(64);
        for b in d {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        hex
    }
}

/// Recursively replace the node with id `node_id` in `body` (nested block bodies included).
fn replace_node_in_body(body: &mut Vec<MetalNode>, node_id: &str, new_node: MetalNode) -> bool {
    if let Some(pos) = body.iter().position(|n| n.id == node_id) {
        body[pos] = new_node;
        return true;
    }
    for n in body.iter_mut() {
        if block_bodies_mut(&mut n.op).into_iter().any(|bb| {
            replace_node_in_body(bb, node_id, new_node.clone())
        }) {
            return true;
        }
    }
    false
}

/// Recursively insert `new_node` immediately before the node with id `before_node_id`.
fn insert_before_in_body(body: &mut Vec<MetalNode>, before_node_id: &str, new_node: MetalNode) -> bool {
    if let Some(pos) = body.iter().position(|n| n.id == before_node_id) {
        body.insert(pos, new_node);
        return true;
    }
    for n in body.iter_mut() {
        if block_bodies_mut(&mut n.op).into_iter().any(|bb| {
            insert_before_in_body(bb, before_node_id, new_node.clone())
        }) {
            return true;
        }
    }
    false
}

/// Recursively remove the node with id `node_id` from `body`.
fn remove_node_from_body(body: &mut Vec<MetalNode>, node_id: &str) -> bool {
    if let Some(pos) = body.iter().position(|n| n.id == node_id) {
        body.remove(pos);
        return true;
    }
    for n in body.iter_mut() {
        if block_bodies_mut(&mut n.op).into_iter().any(|bb| {
            remove_node_from_body(bb, node_id)
        }) {
            return true;
        }
    }
    false
}

/// Mutable references to all nested block bodies inside `op` (for recursive patch traversal).
fn block_bodies_mut(op: &mut MetalOp) -> Vec<&mut Vec<MetalNode>> {
    match op {
        MetalOp::If { then_body, else_body, .. } => vec![then_body, else_body],
        MetalOp::Mask { body, else_body, .. } => vec![body, else_body],
        MetalOp::Loop { body, .. }
        | MetalOp::CountedLoop { body, .. }
        | MetalOp::WhileMask { body, .. } => vec![body],
        _ => Vec::new(),
    }
}
