//! GPU / CUDA / PTX / Triton Backend for `axon-superopt` (targeting Blackwell SM120 `cere` kernels `k0..k13`).
//!
//! Safety & Execution Invariants:
//! - **Pure-CPU by default**: planning, Gear-1 rewrite synthesis, `nvcc --ptx` / `clang++` NVPTX
//!   dry-compile, numerical verification, ABBA timing aggregation, and DAPO export run 100% on CPU
//!   without touching any GPU device.
//! - **Prod GPU 1 hard-block**: `GpuSafetyPolicy` blocks `device_id == 1` by default
//!   (`allow_prod_gpu1: false`) and requires explicit `--execute-gpu` opt-in for any runtime GPU execution.
//! - **Zero-tolerance `WrongAcc == 0` gate**: any NaN, Inf, length mismatch, or tolerance exceedance
//!   increments `wrong_acc`, emits a structured counterexample, and hard-rejects the candidate.

use crate::llm_proposer::classify_superopt_diag;
use crate::lockfile::{
    utc_timestamp_iso8601, LockEntry, LockfileError, SUPEROPT_DAPO_SCHEMA,
};
use crate::ticket::{sha256_hex, SourceLang};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::TempDir;
use thiserror::Error;

/// Error type for GPU backend validation, safety enforcement, compilation, and DAPO export.
#[derive(Debug, Error)]
pub enum GpuBackendError {
    #[error("I/O error in GPU backend: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization/deserialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported GPU target '{0}' (expected cuda_sm120, cuda_sm89, or triton_sm120)")]
    InvalidTarget(String),
    #[error("ticket validation failed: {0}")]
    InvalidTicket(String),
    #[error("GPU safety violation: {0}")]
    Safety(#[from] GpuSafetyError),
    #[error("HARD GATE VIOLATION: refusing to export/lock GPU win with wrong_acc={0} (must be 0)")]
    NonZeroWrongAcc(u64),
    #[error("speedup {actual:.3}x is below minimum threshold {min_speedup:.3}x")]
    InsufficientSpeedup { actual: f64, min_speedup: f64 },
}

// ============================================================================
// 1. Targets, Hardware Profiles, and GPU Safety Policy
// ============================================================================

/// Supported GPU compilation / superoptimization targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuTarget {
    /// NVIDIA Blackwell RTX PRO 6000 / SM120 (`sm_120`, PTX 8.7+).
    #[serde(alias = "sm_120", alias = "sm120", alias = "blackwell")]
    CudaSm120,
    /// NVIDIA Ada Lovelace (`sm_89`).
    #[serde(alias = "sm_89", alias = "sm89", alias = "ada")]
    CudaSm89,
    /// OpenAI Triton Python kernel targeting Blackwell SM120.
    #[serde(alias = "triton", alias = "triton_blackwell")]
    TritonSm120,
}

impl GpuTarget {
    pub fn as_str(&self) -> &'static str {
        match self {
            GpuTarget::CudaSm120 => "cuda_sm120",
            GpuTarget::CudaSm89 => "cuda_sm89",
            GpuTarget::TritonSm120 => "triton_sm120",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, GpuBackendError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cuda_sm120" | "cuda-sm120" | "sm_120" | "sm120" | "blackwell" => {
                Ok(GpuTarget::CudaSm120)
            }
            "cuda_sm89" | "cuda-sm89" | "sm_89" | "sm89" | "ada" => Ok(GpuTarget::CudaSm89),
            "triton_sm120" | "triton-sm120" | "triton" => Ok(GpuTarget::TritonSm120),
            other => Err(GpuBackendError::InvalidTarget(other.to_string())),
        }
    }

    pub fn cuda_arch(&self) -> Option<&'static str> {
        match self {
            GpuTarget::CudaSm120 => Some("sm_120"),
            GpuTarget::CudaSm89 => Some("sm_89"),
            GpuTarget::TritonSm120 => None,
        }
    }

    pub fn is_triton(&self) -> bool {
        matches!(self, GpuTarget::TritonSm120)
    }

    pub fn code_fence_lang(&self) -> &'static str {
        if self.is_triton() {
            "python"
        } else {
            "cuda"
        }
    }

    /// Return architectural limits used by Gear-1 rewriters and resource diagnostics.
    pub fn hardware_profile(&self) -> GpuHardwareProfile {
        match self {
            GpuTarget::CudaSm120 | GpuTarget::TritonSm120 => GpuHardwareProfile {
                target: *self,
                arch_name: "Blackwell SM120 (RTX PRO 6000)".to_string(),
                sm_count: 188,
                warp_size: 32,
                max_threads_per_block: 1024,
                max_shared_mem_per_block_bytes: 101_376,
                max_registers_per_thread: 255,
                max_registers_per_sm: 65_536,
                memory_bandwidth_gbps: 1792.0,
                supports_nvfp4: true,
                supports_tma: true,
                default_launch_bounds: (256, 2),
            },
            GpuTarget::CudaSm89 => GpuHardwareProfile {
                target: *self,
                arch_name: "Ada Lovelace SM89".to_string(),
                sm_count: 128,
                warp_size: 32,
                max_threads_per_block: 1024,
                max_shared_mem_per_block_bytes: 101_376,
                max_registers_per_thread: 255,
                max_registers_per_sm: 65_536,
                memory_bandwidth_gbps: 1008.0,
                supports_nvfp4: false,
                supports_tma: false,
                default_launch_bounds: (256, 4),
            },
        }
    }
}

/// Static architectural characteristics for a GPU target.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpuHardwareProfile {
    pub target: GpuTarget,
    pub arch_name: String,
    pub sm_count: u32,
    pub warp_size: u32,
    pub max_threads_per_block: u32,
    pub max_shared_mem_per_block_bytes: u32,
    pub max_registers_per_thread: u32,
    pub max_registers_per_sm: u32,
    pub memory_bandwidth_gbps: f64,
    pub supports_nvfp4: bool,
    pub supports_tma: bool,
    pub default_launch_bounds: (u32, u32),
}

/// Structured safety policy errors preventing unintended production GPU disruption.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum GpuSafetyError {
    #[error("runtime GPU execution is disabled by default; pass explicit --execute-gpu opt-in")]
    ExecutionDisabled,
    #[error("PRODUCTION SAFETY BLOCK: GPU device 1 is reserved for live prod (cere-t4.service) and allow_prod_gpu1 is false")]
    ProdGpu1Blocked,
    #[error("GPU device {0} is on the safety blocklist")]
    BlockedDevice(u32),
    #[error("VRAM budget exceeded: kernel requires {required_mb} MiB > policy limit {limit_mb} MiB")]
    VramBudgetExceeded { required_mb: u64, limit_mb: u64 },
    #[error("thermal guard tripped: {temp_c}C >= max {max_temp_c}C")]
    ThermalGuardTripped { temp_c: u32, max_temp_c: u32 },
    #[error("power guard tripped: {power_w}W >= max {max_power_w}W")]
    PowerGuardTripped { power_w: u32, max_power_w: u32 },
}

/// Production-safe GPU execution guard.
///
/// Defaults strictly to:
/// - `execute_gpu = false` (CPU-only planning / dry-compile)
/// - `allow_prod_gpu1 = false` (hard-blocks GPU 1 live prod `cere-t4.service`)
/// - thermal, power, and VRAM ceilings enforced before any launch.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GpuSafetyPolicy {
    /// Explicit opt-in required before any runtime GPU execution (default: `false`).
    pub execute_gpu: bool,
    /// Hard-block override for GPU 1 prod (NEVER default `true`).
    pub allow_prod_gpu1: bool,
    /// Additional explicitly blocked device IDs.
    pub blocked_device_ids: Vec<u32>,
    /// Thermal guard ceiling in degrees Celsius.
    pub max_temp_c: u32,
    /// Power guard ceiling in Watts.
    pub max_power_w: u32,
    /// Maximum VRAM allocation budget in MiB for a superopt microbenchmark.
    pub max_vram_mb: u64,
}

impl Default for GpuSafetyPolicy {
    fn default() -> Self {
        Self {
            execute_gpu: false,
            allow_prod_gpu1: false,
            blocked_device_ids: vec![1],
            max_temp_c: 82,
            max_power_w: 550,
            max_vram_mb: 16_384,
        }
    }
}

impl GpuSafetyPolicy {
    /// Validate whether runtime GPU execution is permitted on `device_id` under current telemetry.
    pub fn check_execution_allowed(
        &self,
        device_id: u32,
        required_vram_mb: u64,
        observed_temp_c: Option<u32>,
        observed_power_w: Option<u32>,
    ) -> Result<(), GpuSafetyError> {
        if !self.execute_gpu {
            return Err(GpuSafetyError::ExecutionDisabled);
        }
        if device_id == 1 && !self.allow_prod_gpu1 {
            return Err(GpuSafetyError::ProdGpu1Blocked);
        }
        if self.blocked_device_ids.contains(&device_id)
            && !(device_id == 1 && self.allow_prod_gpu1)
        {
            return Err(GpuSafetyError::BlockedDevice(device_id));
        }
        if required_vram_mb > self.max_vram_mb {
            return Err(GpuSafetyError::VramBudgetExceeded {
                required_mb: required_vram_mb,
                limit_mb: self.max_vram_mb,
            });
        }
        if let Some(temp_c) = observed_temp_c {
            if temp_c >= self.max_temp_c {
                return Err(GpuSafetyError::ThermalGuardTripped {
                    temp_c,
                    max_temp_c: self.max_temp_c,
                });
            }
        }
        if let Some(power_w) = observed_power_w {
            if power_w >= self.max_power_w {
                return Err(GpuSafetyError::PowerGuardTripped {
                    power_w,
                    max_power_w: self.max_power_w,
                });
            }
        }
        Ok(())
    }
}

// ============================================================================
// 2. GPU Kernel Ticket & `cere` Kernel Families (`k0..k13`)
// ============================================================================

/// Representative `cere` / Blackwell SM120 kernel families (`k0..k13`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuKernelFamily {
    RmsNorm,
    RopeFused,
    Nvfp4DequantGemv,
    Fp8TmaGemm,
    FlashDecodeAttn,
    TopKLogitSample,
    MoeRouterTopK,
    Custom,
}

impl GpuKernelFamily {
    pub fn as_str(&self) -> &'static str {
        match self {
            GpuKernelFamily::RmsNorm => "rms_norm",
            GpuKernelFamily::RopeFused => "rope_fused",
            GpuKernelFamily::Nvfp4DequantGemv => "nvfp4_dequant_gemv",
            GpuKernelFamily::Fp8TmaGemm => "fp8_tma_gemm",
            GpuKernelFamily::FlashDecodeAttn => "flash_decode_attn",
            GpuKernelFamily::TopKLogitSample => "top_k_logit_sample",
            GpuKernelFamily::MoeRouterTopK => "moe_router_top_k",
            GpuKernelFamily::Custom => "custom",
        }
    }
}

/// Supported numerical data types for `cere` GPU kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuDtype {
    Fp32,
    Fp16,
    Bf16,
    Fp8E4m3,
    Nvfp4,
}

impl GpuDtype {
    pub fn as_str(&self) -> &'static str {
        match self {
            GpuDtype::Fp32 => "fp32",
            GpuDtype::Fp16 => "fp16",
            GpuDtype::Bf16 => "bf16",
            GpuDtype::Fp8E4m3 => "fp8_e4m3",
            GpuDtype::Nvfp4 => "nvfp4",
        }
    }

    pub fn bytes_per_element(&self) -> f64 {
        match self {
            GpuDtype::Fp32 => 4.0,
            GpuDtype::Fp16 | GpuDtype::Bf16 => 2.0,
            GpuDtype::Fp8E4m3 => 1.0,
            GpuDtype::Nvfp4 => 0.5,
        }
    }
}

/// Problem shape descriptor for GPU kernel tickets.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct GpuKernelShape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub batch: usize,
    pub heads: usize,
    pub head_dim: usize,
}

impl GpuKernelShape {
    pub fn total_elements(&self) -> usize {
        let base = self.m.max(1) * self.n.max(1);
        base.saturating_mul(self.batch.max(1))
    }

    pub fn estimated_flops(&self, family: GpuKernelFamily) -> f64 {
        let b = self.batch.max(1) as f64;
        let m = self.m.max(1) as f64;
        let n = self.n.max(1) as f64;
        let k = self.k.max(1) as f64;
        match family {
            GpuKernelFamily::Fp8TmaGemm | GpuKernelFamily::Nvfp4DequantGemv => 2.0 * b * m * n * k,
            GpuKernelFamily::FlashDecodeAttn => {
                4.0 * b * (self.heads.max(1) as f64) * m * k * (self.head_dim.max(1) as f64)
            }
            GpuKernelFamily::RmsNorm => 5.0 * b * m * n,
            GpuKernelFamily::RopeFused => 6.0 * b * m * (self.heads.max(1) as f64) * (self.head_dim.max(1) as f64),
            GpuKernelFamily::TopKLogitSample | GpuKernelFamily::MoeRouterTopK => 4.0 * b * m * n,
            GpuKernelFamily::Custom => 4.0 * b * m * n,
        }
    }

    pub fn estimated_bytes(&self, dtype: GpuDtype) -> f64 {
        let elems = self.total_elements() as f64;
        // Read input + weight + write output (3x element footprint as baseline roof estimate).
        3.0 * elems * dtype.bytes_per_element()
    }
}

/// Numerical accuracy gate for GPU differential verification (`WrongAcc == 0`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct GpuNumericalTolerance {
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    /// Hard invariant: NaN and Inf are ALWAYS rejected when true (default true).
    #[serde(default = "default_true")]
    pub reject_nan_inf: bool,
}

fn default_true() -> bool {
    true
}

impl Default for GpuNumericalTolerance {
    fn default() -> Self {
        Self {
            max_abs_err: 1e-4,
            max_rel_err: 1e-3,
            reject_nan_inf: true,
        }
    }
}

impl GpuNumericalTolerance {
    pub fn for_dtype(dtype: GpuDtype) -> Self {
        match dtype {
            GpuDtype::Fp32 => Self {
                max_abs_err: 1e-5,
                max_rel_err: 1e-4,
                reject_nan_inf: true,
            },
            GpuDtype::Fp16 | GpuDtype::Bf16 => Self {
                max_abs_err: 1e-3,
                max_rel_err: 5e-3,
                reject_nan_inf: true,
            },
            GpuDtype::Fp8E4m3 => Self {
                max_abs_err: 1e-2,
                max_rel_err: 2e-2,
                reject_nan_inf: true,
            },
            GpuDtype::Nvfp4 => Self {
                max_abs_err: 2e-2,
                max_rel_err: 5e-2,
                reject_nan_inf: true,
            },
        }
    }
}

fn default_gpu_min_speedup() -> f64 {
    1.10
}

fn default_gpu_vram_mb() -> u64 {
    512
}

fn default_gpu_goal() -> String {
    "minimize_kernel_latency_sm120".to_string()
}

/// GPU superoptimization experiment ticket for CUDA/PTX or Triton kernels.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuKernelTicket {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ticket_id: Option<String>,
    /// Exported CUDA `__global__` or Triton `@triton.jit` function name.
    pub kernel_name: String,
    /// Optional `cere` kernel slot identifier (e.g. `"k0"`, `"k4"`, `"k7"`, `"k11"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cere_kernel_id: Option<String>,
    pub family: GpuKernelFamily,
    pub target: GpuTarget,
    pub dtype: GpuDtype,
    pub shape: GpuKernelShape,
    pub baseline_source: String,
    #[serde(default)]
    pub input_sha256: String,
    #[serde(default)]
    pub tolerance: GpuNumericalTolerance,
    #[serde(default = "default_gpu_min_speedup")]
    pub min_speedup: f64,
    #[serde(default = "default_gpu_vram_mb")]
    pub estimated_vram_mb: u64,
    #[serde(default = "default_gpu_goal")]
    pub goal: String,
}

impl GpuKernelTicket {
    pub fn effective_input_sha256(&self) -> String {
        if self.input_sha256.trim().is_empty() {
            sha256_hex(self.baseline_source.as_bytes())
        } else {
            self.input_sha256.trim().to_lowercase()
        }
    }

    pub fn validate(&self) -> Result<(), GpuBackendError> {
        if self.kernel_name.trim().is_empty() {
            return Err(GpuBackendError::InvalidTicket(
                "kernel_name must not be empty".into(),
            ));
        }
        if self.baseline_source.trim().is_empty() {
            return Err(GpuBackendError::InvalidTicket(
                "baseline_source must not be empty".into(),
            ));
        }
        if !self.min_speedup.is_finite() || self.min_speedup <= 0.0 {
            return Err(GpuBackendError::InvalidTicket(
                "min_speedup must be finite and positive".into(),
            ));
        }
        if !self.tolerance.max_abs_err.is_finite()
            || self.tolerance.max_abs_err < 0.0
            || !self.tolerance.max_rel_err.is_finite()
            || self.tolerance.max_rel_err < 0.0
        {
            return Err(GpuBackendError::InvalidTicket(
                "numerical tolerances must be finite non-negative numbers".into(),
            ));
        }
        Ok(())
    }

    /// Load one or more GPU kernel tickets from a JSON or JSONL file.
    pub fn load_file(path: impl AsRef<Path>) -> Result<Vec<Self>, GpuBackendError> {
        let raw = fs::read_to_string(path)?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        // Try JSON array or single JSON object first.
        if trimmed.starts_with('[') {
            let mut list: Vec<Self> = serde_json::from_str(trimmed)?;
            for t in &mut list {
                if t.input_sha256.trim().is_empty() {
                    t.input_sha256 = sha256_hex(t.baseline_source.as_bytes());
                }
                t.validate()?;
            }
            return Ok(list);
        }
        if let Ok(mut single) = serde_json::from_str::<Self>(trimmed) {
            if single.input_sha256.trim().is_empty() {
                single.input_sha256 = sha256_hex(single.baseline_source.as_bytes());
            }
            single.validate()?;
            return Ok(vec![single]);
        }
        // Fallback: newline-delimited JSONL.
        let mut tickets = Vec::new();
        for line in raw.lines() {
            let l = line.trim();
            if l.is_empty() || l.starts_with('#') {
                continue;
            }
            let mut t: Self = serde_json::from_str(l)?;
            if t.input_sha256.trim().is_empty() {
                t.input_sha256 = sha256_hex(t.baseline_source.as_bytes());
            }
            t.validate()?;
            tickets.push(t);
        }
        Ok(tickets)
    }
}

// ============================================================================
// 3. Deterministic Gear-1 GPU Rewrite Strategies
// ============================================================================

/// Deterministic Gear-1 GPU rewrite strategy bank (zero LLM calls).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuStrategy {
    /// 128-bit coalesced `float4` / `uint4` vectorized global loads & stores.
    VectorizedLoadStoreV4,
    /// Pointer non-aliasing `__restrict__` + read-only texture/L1 cache `__ldg()`.
    RestrictAndLdg,
    /// Warp-level `__shfl_down_sync` reduction replacing intra-warp `__syncthreads()`.
    WarpShuffleReduce,
    /// `#pragma unroll 4` / `#pragma unroll 8` on inner accumulation loops.
    LoopUnrollPragma,
    /// Replace divergent inner-loop branches with predicated `fmaf` / branchless select.
    BranchlessFmaSelect,
    /// Shared-memory bank-conflict padding (`+1` stride / `AXON_PAD_IDX` swizzle).
    SharedMemBankPad,
    /// `__launch_bounds__(maxThreads, minBlocks)` register-pressure & occupancy tuning.
    LaunchBoundsTune,
    /// Triton `@triton.autotune` search over `BLOCK_SIZE`, `num_warps`, `num_stages`.
    TritonBlockAutotune,
}

impl GpuStrategy {
    pub fn as_str(&self) -> &'static str {
        match self {
            GpuStrategy::VectorizedLoadStoreV4 => "VectorizedLoadStoreV4",
            GpuStrategy::RestrictAndLdg => "RestrictAndLdg",
            GpuStrategy::WarpShuffleReduce => "WarpShuffleReduce",
            GpuStrategy::LoopUnrollPragma => "LoopUnrollPragma",
            GpuStrategy::BranchlessFmaSelect => "BranchlessFmaSelect",
            GpuStrategy::SharedMemBankPad => "SharedMemBankPad",
            GpuStrategy::LaunchBoundsTune => "LaunchBoundsTune",
            GpuStrategy::TritonBlockAutotune => "TritonBlockAutotune",
        }
    }

    pub fn all_cuda() -> &'static [GpuStrategy] {
        &[
            GpuStrategy::RestrictAndLdg,
            GpuStrategy::LoopUnrollPragma,
            GpuStrategy::LaunchBoundsTune,
            GpuStrategy::SharedMemBankPad,
            GpuStrategy::WarpShuffleReduce,
            GpuStrategy::BranchlessFmaSelect,
            GpuStrategy::VectorizedLoadStoreV4,
        ]
    }

    pub fn all_triton() -> &'static [GpuStrategy] {
        &[GpuStrategy::TritonBlockAutotune]
    }
}

/// Compact diff metadata comparing baseline vs rewritten GPU kernel source.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GpuDiffSummary {
    pub lines_added: usize,
    pub lines_removed: usize,
    pub changed_hunks: usize,
    pub rationale: String,
}

/// A deterministic Gear-1 rewritten GPU candidate kernel.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GpuRewriteCandidate {
    pub strategy: GpuStrategy,
    pub strategy_name: String,
    pub target: GpuTarget,
    pub source_code: String,
    pub candidate_sha256: String,
    pub diff: GpuDiffSummary,
}

/// Apply one deterministic Gear-1 GPU rewrite strategy to `ticket` idempotently.
///
/// Returns `None` if the strategy is not applicable to the target or if the transformation
/// is already present (guaranteeing strict idempotency).
pub fn apply_gpu_strategy(
    ticket: &GpuKernelTicket,
    strategy: GpuStrategy,
) -> Option<GpuRewriteCandidate> {
    let transformed = apply_gpu_strategy_to_source(
        &ticket.baseline_source,
        ticket.target,
        ticket.family,
        strategy,
    )?;
    if transformed == ticket.baseline_source {
        return None;
    }
    let diff = compute_diff_summary(
        &ticket.baseline_source,
        &transformed,
        strategy_rationale(strategy),
    );
    let candidate_sha256 = sha256_hex(transformed.as_bytes());
    Some(GpuRewriteCandidate {
        strategy,
        strategy_name: strategy.as_str().to_string(),
        target: ticket.target,
        source_code: transformed,
        candidate_sha256,
        diff,
    })
}

/// Apply a single GPU rewrite pass directly to raw source code (useful for composition & idempotency tests).
pub fn apply_gpu_strategy_to_source(
    source: &str,
    target: GpuTarget,
    family: GpuKernelFamily,
    strategy: GpuStrategy,
) -> Option<String> {
    if target.is_triton() {
        return match strategy {
            GpuStrategy::TritonBlockAutotune => rewrite_triton_block_autotune(source, family),
            _ => None,
        };
    }

    match strategy {
        GpuStrategy::VectorizedLoadStoreV4 => rewrite_vectorized_load_store_v4(source),
        GpuStrategy::RestrictAndLdg => rewrite_restrict_and_ldg(source),
        GpuStrategy::WarpShuffleReduce => rewrite_warp_shuffle_reduce(source),
        GpuStrategy::LoopUnrollPragma => {
            let factor = match family {
                GpuKernelFamily::Nvfp4DequantGemv | GpuKernelFamily::Fp8TmaGemm => 8,
                _ => 4,
            };
            rewrite_loop_unroll_pragma(source, factor)
        }
        GpuStrategy::BranchlessFmaSelect => rewrite_branchless_fma_select(source),
        GpuStrategy::SharedMemBankPad => rewrite_shared_mem_bank_pad(source),
        GpuStrategy::LaunchBoundsTune => {
            let (max_t, min_b) = target.hardware_profile().default_launch_bounds;
            rewrite_launch_bounds_tune(source, max_t, min_b)
        }
        GpuStrategy::TritonBlockAutotune => None,
    }
}

/// Synthesize all applicable unique Gear-1 GPU rewrite candidates (plus composed synergy pass).
pub fn synthesize_gpu_candidates(ticket: &GpuKernelTicket) -> Vec<GpuRewriteCandidate> {
    let mut seen = HashSet::new();
    seen.insert(sha256_hex(ticket.baseline_source.as_bytes()));
    let mut out = Vec::new();

    let strategies = if ticket.target.is_triton() {
        GpuStrategy::all_triton()
    } else {
        GpuStrategy::all_cuda()
    };

    for &strat in strategies {
        if let Some(cand) = apply_gpu_strategy(ticket, strat) {
            if seen.insert(cand.candidate_sha256.clone()) {
                out.push(cand);
            }
        }
    }

    // High-synergy composed pass for CUDA kernels: RestrictAndLdg + LaunchBoundsTune + LoopUnrollPragma.
    if !ticket.target.is_triton() {
        let mut composed = ticket.baseline_source.clone();
        let mut applied = Vec::new();
        for &step in &[
            GpuStrategy::RestrictAndLdg,
            GpuStrategy::LaunchBoundsTune,
            GpuStrategy::LoopUnrollPragma,
        ] {
            if let Some(next) = apply_gpu_strategy_to_source(&composed, ticket.target, ticket.family, step) {
                composed = next;
                applied.push(step.as_str());
            }
        }
        if applied.len() >= 2 {
            let sha = sha256_hex(composed.as_bytes());
            if seen.insert(sha.clone()) {
                let name = applied.join("+");
                let diff = compute_diff_summary(
                    &ticket.baseline_source,
                    &composed,
                    format!("Composed Gear-1 SM120 pass: {name}"),
                );
                out.push(GpuRewriteCandidate {
                    strategy: GpuStrategy::RestrictAndLdg,
                    strategy_name: name,
                    target: ticket.target,
                    source_code: composed,
                    candidate_sha256: sha,
                    diff,
                });
            }
        }
    }

    out
}

fn strategy_rationale(strategy: GpuStrategy) -> String {
    match strategy {
        GpuStrategy::VectorizedLoadStoreV4 => {
            "Vectorized contiguous global float loads/stores to 128-bit float4 transactions for coalesced SM120 memory bandwidth".to_string()
        }
        GpuStrategy::RestrictAndLdg => {
            "Added __restrict__ non-aliasing qualifiers and __ldg() read-only L1/texture cache loads".to_string()
        }
        GpuStrategy::WarpShuffleReduce => {
            "Replaced intra-warp shared-memory reduction barriers with warp-level __shfl_down_sync register shuffles".to_string()
        }
        GpuStrategy::LoopUnrollPragma => {
            "Inserted #pragma unroll directive on inner accumulation loops to hide FMA/load latency".to_string()
        }
        GpuStrategy::BranchlessFmaSelect => {
            "Eliminated divergent inner-loop warp branches using predicated branchless fmaf selection".to_string()
        }
        GpuStrategy::SharedMemBankPad => {
            "Added shared-memory bank padding (+1/swizzle stride) to eliminate 32-way bank conflicts".to_string()
        }
        GpuStrategy::LaunchBoundsTune => {
            "Injected __launch_bounds__ occupancy/register-pressure hint tuned for target SM".to_string()
        }
        GpuStrategy::TritonBlockAutotune => {
            "Injected @triton.autotune search grid (BLOCK_SIZE, num_warps, num_stages) for SM120".to_string()
        }
    }
}

fn compute_diff_summary(baseline: &str, candidate: &str, rationale: String) -> GpuDiffSummary {
    let base_lines: Vec<&str> = baseline.lines().collect();
    let cand_lines: Vec<&str> = candidate.lines().collect();
    let base_set: HashSet<&str> = base_lines.iter().copied().collect();
    let cand_set: HashSet<&str> = cand_lines.iter().copied().collect();

    let lines_added = cand_lines
        .iter()
        .filter(|l| !base_set.contains(*l))
        .count();
    let lines_removed = base_lines
        .iter()
        .filter(|l| !cand_set.contains(*l))
        .count();

    let max_len = base_lines.len().max(cand_lines.len());
    let mut changed_hunks = 0usize;
    let mut in_hunk = false;
    for idx in 0..max_len {
        let same = base_lines.get(idx) == cand_lines.get(idx);
        if !same && !in_hunk {
            changed_hunks += 1;
            in_hunk = true;
        } else if same {
            in_hunk = false;
        }
    }

    GpuDiffSummary {
        lines_added,
        lines_removed,
        changed_hunks,
        rationale,
    }
}

// --- Strategy Implementations (all idempotent & SM120 PTX-compilable) ---

fn rewrite_restrict_and_ldg(source: &str) -> Option<String> {
    let mut out = source.to_string();
    let mut changed = false;

    // 1. Add `__restrict__` to pointer parameters of the `__global__` function.
    let mut const_float_params = Vec::new();
    if let Some((open, close)) = find_global_fn_params(&out) {
        let params = out[open + 1..close].to_string();
        let mut new_params = Vec::new();
        for p in params.split(',') {
            let trimmed = p.trim();
            if trimmed.contains("const float*") || trimmed.contains("const float *") {
                if let Some(ident) = extract_param_ident(trimmed) {
                    const_float_params.push(ident);
                }
            }
            if trimmed.contains('*') && !trimmed.contains("restrict") {
                if let Some(star_idx) = trimmed.rfind('*') {
                    let before = &trimmed[..=star_idx];
                    let after = trimmed[star_idx + 1..].trim_start();
                    new_params.push(format!("{before} __restrict__ {after}"));
                    changed = true;
                    continue;
                }
            }
            new_params.push(trimmed.to_string());
        }
        if changed {
            let joined = new_params.join(", ");
            let mut updated = String::with_capacity(out.len() + 64);
            updated.push_str(&out[..open + 1]);
            updated.push_str(&joined);
            updated.push_str(&out[close..]);
            out = updated;
        }
    }

    // 2. Wrap RHS read-only `const float*` element loads `param[idx]` in `__ldg(&param[idx])`.
    if !out.contains("__ldg(") && !const_float_params.is_empty() {
        let mut rewritten_lines = Vec::new();
        let mut ldg_changed = false;
        for line in out.lines() {
            let mut new_line = line.to_string();
            let trimmed = line.trim();
            // Skip signatures, comments, and preprocessor lines.
            if !trimmed.starts_with("//")
                && !trimmed.starts_with('#')
                && !trimmed.contains("__global__")
                && !trimmed.contains("reinterpret_cast")
            {
                for param in &const_float_params {
                    let replaced = wrap_array_reads_with_ldg(&new_line, param);
                    if replaced != new_line {
                        new_line = replaced;
                        ldg_changed = true;
                    }
                }
            }
            rewritten_lines.push(new_line);
        }
        if ldg_changed {
            out = rewritten_lines.join("\n");
            if source.ends_with('\n') {
                out.push('\n');
            }
            changed = true;
        }
    }

    if changed {
        Some(out)
    } else {
        None
    }
}

fn wrap_array_reads_with_ldg(line: &str, param: &str) -> String {
    // Only rewrite occurrences after `=` or inside expressions (never on LHS of simple assignment).
    let pattern = format!("{param}[");
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len() + 16);
    let mut i = 0usize;
    while i < bytes.len() {
        if line[i..].starts_with(&pattern) {
            let prev_ok = i == 0
                || !(bytes[i - 1].is_ascii_alphanumeric()
                    || bytes[i - 1] == b'_'
                    || bytes[i - 1] == b'&');
            if prev_ok {
                if let Some(close_rel) = find_matching_bracket(&line[i + param.len()..]) {
                    let end = i + param.len() + close_rel + 1;
                    // Check not immediately followed by `=` (assignment target)
                    let after = line[end..].trim_start();
                    let is_lhs_assign = after.starts_with('=') && !after.starts_with("==");
                    if !is_lhs_assign {
                        let expr = &line[i..end];
                        out.push_str(&format!("__ldg(&{expr})"));
                        i = end;
                        continue;
                    }
                }
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn find_matching_bracket(s: &str) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, b) in s.bytes().enumerate() {
        match b {
            b'[' => depth += 1,
            b']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(idx);
                }
            }
            _ => {}
        }
    }
    None
}

fn rewrite_launch_bounds_tune(source: &str, max_threads: u32, min_blocks: u32) -> Option<String> {
    if source.contains("__launch_bounds__") {
        return None;
    }
    let idx = source.find("__global__")?;
    let insert_at = idx + "__global__".len();
    let mut out = String::with_capacity(source.len() + 32);
    out.push_str(&source[..insert_at]);
    out.push_str(&format!(" __launch_bounds__({max_threads}, {min_blocks})"));
    out.push_str(&source[insert_at..]);
    Some(out)
}

fn rewrite_loop_unroll_pragma(source: &str, factor: usize) -> Option<String> {
    let lines: Vec<&str> = source.lines().collect();
    let mut out_lines: Vec<String> = Vec::with_capacity(lines.len() + 4);
    let mut changed = false;

    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("for (") || trimmed.starts_with("for(") {
            let prev_has_unroll = idx > 0 && lines[idx - 1].trim_start().starts_with("#pragma unroll");
            // Do not unroll tree-reduction loops containing `__syncthreads()`? Actually nvcc/clang
            // supports `#pragma unroll` on inner accumulation loops; skip loops with `stride >>= 1`
            // so we focus on accumulation loops (or unroll them too if no other loop exists).
            let is_reduction_barrier_loop = trimmed.contains(">>= 1") || trimmed.contains("/= 2");
            if !prev_has_unroll && !is_reduction_barrier_loop {
                let indent_len = line.len() - trimmed.len();
                let indent = &line[..indent_len];
                out_lines.push(format!("{indent}#pragma unroll {factor}"));
                changed = true;
            }
        }
        out_lines.push((*line).to_string());
    }

    if changed {
        let mut res = out_lines.join("\n");
        if source.ends_with('\n') {
            res.push('\n');
        }
        Some(res)
    } else {
        None
    }
}

fn rewrite_shared_mem_bank_pad(source: &str) -> Option<String> {
    if source.contains("AXON_PAD_IDX") || source.contains("/* sm120 bank-pad */") {
        return None;
    }
    // Look for `__shared__ float <ident>[<size>];`
    let mut target_decl: Option<(usize, String, usize)> = None;
    let lines: Vec<&str> = source.lines().collect();
    for (idx, line) in lines.iter().enumerate() {
        let t = line.trim();
        if t.starts_with("__shared__ float ") && t.ends_with("];") {
            let rest = t.trim_start_matches("__shared__ float ").trim();
            if let (Some(lb), Some(rb)) = (rest.find('['), rest.find(']')) {
                let name = rest[..lb].trim();
                let size_str = rest[lb + 1..rb].trim();
                if let Ok(sz) = size_str.parse::<usize>() {
                    if sz >= 32 && sz % 32 == 0 {
                        target_decl = Some((idx, name.to_string(), sz));
                        break;
                    }
                }
            }
        }
    }

    let (decl_idx, smem_name, sz) = target_decl?;
    let pad = (sz / 32).max(1);
    let mut out_lines = Vec::with_capacity(lines.len() + 3);
    out_lines.push("#ifndef AXON_PAD_IDX".to_string());
    out_lines.push("#define AXON_PAD_IDX(i) ((i) + ((i) >> 5))".to_string());
    out_lines.push("#endif".to_string());

    for (idx, line) in lines.iter().enumerate() {
        if idx == decl_idx {
            let indent_len = line.len() - line.trim_start().len();
            let indent = &line[..indent_len];
            out_lines.push(format!(
                "{indent}__shared__ float {smem_name}[{sz} + {pad}]; /* sm120 bank-pad */"
            ));
        } else {
            let rewritten = rewrite_smem_indexing(line, &smem_name);
            out_lines.push(rewritten);
        }
    }

    let mut res = out_lines.join("\n");
    if source.ends_with('\n') {
        res.push('\n');
    }
    Some(res)
}

fn rewrite_smem_indexing(line: &str, smem_name: &str) -> String {
    let pattern = format!("{smem_name}[");
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len() + 16);
    let mut i = 0usize;
    while i < bytes.len() {
        if line[i..].starts_with(&pattern) {
            let prev_ok = i == 0
                || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            if prev_ok {
                if let Some(close_rel) = find_matching_bracket(&line[i + smem_name.len()..]) {
                    let inner_start = i + smem_name.len() + 1;
                    let inner_end = i + smem_name.len() + close_rel;
                    let inner = &line[inner_start..inner_end];
                    out.push_str(&format!("{smem_name}[AXON_PAD_IDX({inner})]"));
                    i = inner_end + 1;
                    continue;
                }
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn rewrite_warp_shuffle_reduce(source: &str) -> Option<String> {
    if source.contains("__shfl_down_sync") {
        return None;
    }
    // Match classic shared-memory tree reduction:
    //   for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    //       if (tid < s) { smem[tid] += smem[tid + s]; }
    //       __syncthreads();
    //   }
    let loop_marker = "s > 0; s >>= 1";
    let alt_marker = "stride > 0; stride >>= 1";
    let (var_name, marker) = if source.contains(loop_marker) {
        ("s", loop_marker)
    } else if source.contains(alt_marker) {
        ("stride", alt_marker)
    } else {
        return None;
    };

    // Detect shared array name used inside the reduction (`smem[tid] += smem[tid + s];`)
    let smem_name = detect_shared_array_name(source)?;
    let loop_pos = source.find(marker)?;
    // Find closing brace of the reduction `for` loop.
    let open_brace = source[loop_pos..].find('{')? + loop_pos;
    let close_brace = find_matching_brace(source, open_brace)?;

    let replaced_header = format!("{var_name} >= 32; {var_name} >>= 1");
    let warp_tail = format!(
        "\n    if (tid < 32) {{\n\
         \x20       float __warp_val = {smem_name}[tid];\n\
         \x20       __warp_val += __shfl_down_sync(0xffffffffu, __warp_val, 16);\n\
         \x20       __warp_val += __shfl_down_sync(0xffffffffu, __warp_val, 8);\n\
         \x20       __warp_val += __shfl_down_sync(0xffffffffu, __warp_val, 4);\n\
         \x20       __warp_val += __shfl_down_sync(0xffffffffu, __warp_val, 2);\n\
         \x20       __warp_val += __shfl_down_sync(0xffffffffu, __warp_val, 1);\n\
         \x20       if (tid == 0) {{ {smem_name}[0] = __warp_val; }}\n\
         \x20   }}\n\
         \x20   __syncthreads();"
    );

    let mut out = String::with_capacity(source.len() + warp_tail.len() + 32);
    out.push_str(&source[..loop_pos]);
    out.push_str(&replaced_header);
    out.push_str(&source[loop_pos + marker.len()..=close_brace]);
    out.push_str(&warp_tail);
    out.push_str(&source[close_brace + 1..]);
    Some(out)
}

fn detect_shared_array_name(source: &str) -> Option<String> {
    for line in source.lines() {
        let t = line.trim();
        if t.starts_with("__shared__ float ") {
            let rest = t.trim_start_matches("__shared__ float ").trim();
            if let Some(lb) = rest.find('[') {
                return Some(rest[..lb].trim().to_string());
            }
        }
    }
    None
}

fn rewrite_branchless_fma_select(source: &str) -> Option<String> {
    if source.contains("__axon_pred") {
        return None;
    }
    // Look for divergent two-way float selection inside a loop:
    //   if (cond) {
    //       lhs = expr1;
    //   } else {
    //       lhs = expr2;
    //   }
    let lines: Vec<&str> = source.lines().collect();
    let mut out_lines: Vec<String> = Vec::with_capacity(lines.len() + 4);
    let mut i = 0usize;
    let mut changed = false;

    while i < lines.len() {
        let t = lines[i].trim();
        if t.starts_with("if (") && t.ends_with(") {") && i + 4 < lines.len() {
            let cond = &t[4..t.len() - 3];
            let then_line = lines[i + 1].trim();
            let mid_line = lines[i + 2].trim();
            let else_line = lines[i + 3].trim();
            let end_line = lines[i + 4].trim();

            if mid_line == "} else {" && end_line == "}" {
                if let (Some((lhs1, rhs1)), Some((lhs2, rhs2))) = (
                    split_simple_assign(then_line),
                    split_simple_assign(else_line),
                ) {
                    if lhs1 == lhs2 && !rhs1.contains('/') && !rhs2.contains('/') {
                        let indent_len = lines[i].len() - lines[i].trim_start().len();
                        let indent = &lines[i][..indent_len];
                        out_lines.push(format!("{indent}float __axon_pred = ({cond}) ? 1.0f : 0.0f;"));
                        out_lines.push(format!(
                            "{indent}{lhs1} = fmaf(__axon_pred, ({rhs1}) - ({rhs2}), ({rhs2}));"
                        ));
                        changed = true;
                        i += 5;
                        continue;
                    }
                }
            }
        }
        out_lines.push(lines[i].to_string());
        i += 1;
    }

    if changed {
        let mut res = out_lines.join("\n");
        if source.ends_with('\n') {
            res.push('\n');
        }
        Some(res)
    } else {
        None
    }
}

fn split_simple_assign(stmt: &str) -> Option<(&str, &str)> {
    let s = stmt.strip_suffix(';')?.trim();
    if s.contains("+=") || s.contains("-=") || s.contains("==") {
        return None;
    }
    let (lhs, rhs) = s.split_once('=')?;
    let lhs = lhs.trim();
    let rhs = rhs.trim();
    if lhs.is_empty() || rhs.is_empty() {
        return None;
    }
    Some((lhs, rhs))
}

fn rewrite_vectorized_load_store_v4(source: &str) -> Option<String> {
    if source.contains("float4") || source.contains("uint4") {
        return None;
    }
    // Rewrite contiguous float elementwise/reduction strided loop:
    // Pattern A: RMSNorm sum-of-squares loop: `for (int i = tid; i < hidden; i += blockDim.x) { float v = x[i]; sum_sq += v * v; }`
    let rms_pat = "for (int i = tid; i < hidden; i += blockDim.x) {\n        float v = x[i];\n        sum_sq += v * v;\n    }";
    if source.contains(rms_pat) {
        let vec_block = "int hidden4 = hidden >> 2;\n    const float4* x4 = reinterpret_cast<const float4*>(x);\n    for (int i = tid; i < hidden4; i += blockDim.x) {\n        float4 v4 = x4[i];\n        sum_sq = fmaf(v4.x, v4.x, sum_sq);\n        sum_sq = fmaf(v4.y, v4.y, sum_sq);\n        sum_sq = fmaf(v4.z, v4.z, sum_sq);\n        sum_sq = fmaf(v4.w, v4.w, sum_sq);\n    }\n    for (int i = (hidden4 << 2) + tid; i < hidden; i += blockDim.x) {\n        float v = x[i];\n        sum_sq = fmaf(v, v, sum_sq);\n    }";
        return Some(source.replacen(rms_pat, vec_block, 1));
    }

    // Pattern B: Elementwise 1D grid-stride kernel `int idx = blockIdx.x * blockDim.x + threadIdx.x;`
    // processing `gate[idx]`, `up[idx]`, `out[idx]` with `if (idx < n)`.
    let swiglu_pat = "for (int i = idx; i < n; i += stride) {\n        float g = gate[i];\n        float u = up[i];\n        float act;\n        if (g > 0.0f) {\n            act = g / (1.0f + expf(-g));\n        } else {\n            float eg = expf(g);\n            act = (g * eg) / (1.0f + eg);\n        }\n        out[i] = act * u;\n    }";
    if source.contains(swiglu_pat) {
        let vec_block = "int n4 = n >> 2;\n    const float4* gate4 = reinterpret_cast<const float4*>(gate);\n    const float4* up4 = reinterpret_cast<const float4*>(up);\n    float4* out4 = reinterpret_cast<float4*>(out);\n    for (int i = idx; i < n4; i += stride) {\n        float4 g4 = gate4[i];\n        float4 u4 = up4[i];\n        float4 r4;\n        r4.x = (g4.x / (1.0f + expf(-g4.x))) * u4.x;\n        r4.y = (g4.y / (1.0f + expf(-g4.y))) * u4.y;\n        r4.z = (g4.z / (1.0f + expf(-g4.z))) * u4.z;\n        r4.w = (g4.w / (1.0f + expf(-g4.w))) * u4.w;\n        out4[i] = r4;\n    }\n    for (int i = (n4 << 2) + idx; i < n; i += stride) {\n        float g = gate[i];\n        float u = up[i];\n        out[i] = (g / (1.0f + expf(-g))) * u;\n    }";
        return Some(source.replacen(swiglu_pat, vec_block, 1));
    }

    // Pattern C: Generic `dot` accumulation loop `for (int i = tid; i < k; i += blockDim.x) { acc += a[i] * b[i]; }`
    let dot_pat = "for (int i = tid; i < k; i += blockDim.x) {\n        acc += a[i] * b[i];\n    }";
    if source.contains(dot_pat) {
        let vec_block = "int k4 = k >> 2;\n    const float4* a4 = reinterpret_cast<const float4*>(a);\n    const float4* b4 = reinterpret_cast<const float4*>(b);\n    for (int i = tid; i < k4; i += blockDim.x) {\n        float4 va = a4[i];\n        float4 vb = b4[i];\n        acc = fmaf(va.x, vb.x, acc);\n        acc = fmaf(va.y, vb.y, acc);\n        acc = fmaf(va.z, vb.z, acc);\n        acc = fmaf(va.w, vb.w, acc);\n    }\n    for (int i = (k4 << 2) + tid; i < k; i += blockDim.x) {\n        acc = fmaf(a[i], b[i], acc);\n    }";
        return Some(source.replacen(dot_pat, vec_block, 1));
    }

    None
}

fn rewrite_triton_block_autotune(source: &str, family: GpuKernelFamily) -> Option<String> {
    if source.contains("@triton.autotune") || !source.contains("@triton.jit") {
        return None;
    }
    let key_expr = match family {
        GpuKernelFamily::RmsNorm | GpuKernelFamily::RopeFused => "['N']",
        GpuKernelFamily::Fp8TmaGemm | GpuKernelFamily::Nvfp4DequantGemv => "['M', 'N', 'K']",
        _ => "['N']",
    };
    let autotune_block = format!(
        "@triton.autotune(\n\
         \x20   configs=[\n\
         \x20       triton.Config({{'BLOCK_SIZE': 256}}, num_warps=4, num_stages=2),\n\
         \x20       triton.Config({{'BLOCK_SIZE': 512}}, num_warps=4, num_stages=3),\n\
         \x20       triton.Config({{'BLOCK_SIZE': 1024}}, num_warps=8, num_stages=3),\n\
         \x20       triton.Config({{'BLOCK_SIZE': 2048}}, num_warps=8, num_stages=4),\n\
         \x20   ],\n\
         \x20   key={key_expr},\n\
         )\n"
    );
    let idx = source.find("@triton.jit")?;
    let mut out = String::with_capacity(source.len() + autotune_block.len());
    out.push_str(&source[..idx]);
    out.push_str(&autotune_block);
    out.push_str(&source[idx..]);
    Some(out)
}

fn find_global_fn_params(source: &str) -> Option<(usize, usize)> {
    let g_idx = source.find("__global__")?;
    let after_g = &source[g_idx..];
    // Skip optional `__launch_bounds__(...)`
    let mut scan = 0usize;
    if let Some(lb) = after_g.find("__launch_bounds__") {
        if lb < 40 {
            let lb_open = after_g[lb..].find('(')? + lb;
            let lb_close = find_matching_paren(after_g, lb_open)?;
            scan = lb_close + 1;
        }
    }
    let open = after_g[scan..].find('(')? + scan;
    let close = find_matching_paren(after_g, open)?;
    Some((g_idx + open, g_idx + close))
}

fn find_matching_paren(s: &str, open_idx: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, b) in s.bytes().enumerate().skip(open_idx) {
        match b {
            b'(' => depth += 1,
            b')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(idx);
                }
            }
            _ => {}
        }
    }
    None
}

fn find_matching_brace(s: &str, open_idx: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, b) in s.bytes().enumerate().skip(open_idx) {
        match b {
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(idx);
                }
            }
            _ => {}
        }
    }
    None
}

fn extract_param_ident(param: &str) -> Option<String> {
    let tok = param.split_whitespace().last()?;
    let cleaned = tok.trim_start_matches('*').trim();
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned.to_string())
    }
}

// ============================================================================
// 4. CUDA / Triton Diagnostic Classifier (`X-Cere-Diag-Code`)
// ============================================================================

/// Structured GPU diagnostic classification mapped onto Axon's `X-Cere-Diag-Code` taxonomy.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GpuDiagInfo {
    /// `X-Cere-Diag-Code` header value sent on Gear-2/3 LLM retries.
    pub code: u8,
    pub category: String,
    pub retry_hint: String,
}

/// Map `nvcc` / `ptxas` / Triton compiler errors & runtime GPU verification failures onto
/// Axon's structured `X-Cere-Diag-Code` header codes:
/// - `0`: no error / initial attempt
/// - `1`: CUDA/Triton syntax or parse error
/// - `2`: type, signature, or vector-cast mismatch
/// - `7`: numerical / oracle mismatch (`WrongAcc > 0`, NaN/Inf, `max_abs_err > tol`)
/// - `11`: GPU memory fault / illegal memory access / shared memory overflow / OOM
/// - `12`: register spill / local memory / launch resource limit exceeded
/// - `14`: kernel launch timeout / warp barrier deadlock / watchdog
pub fn classify_gpu_diag(err_msg: &str) -> u8 {
    classify_gpu_diag_detailed(err_msg).code
}

/// Return both the numeric `X-Cere-Diag-Code` and human-readable steering hint for Gear-3 prompts.
pub fn classify_gpu_diag_detailed(err_msg: &str) -> GpuDiagInfo {
    let lower = err_msg.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return GpuDiagInfo {
            code: 0,
            category: "none".to_string(),
            retry_hint: "initial attempt".to_string(),
        };
    }

    // 14: timeout / warp deadlock / watchdog
    if lower.contains("timeout")
        || lower.contains("timed out")
        || lower.contains("watchdog")
        || lower.contains("deadlock")
        || lower.contains("barrier divergence")
        || lower.contains("cudaerrorlaunchtimeout")
    {
        return GpuDiagInfo {
            code: 14,
            category: "gpu_timeout_or_deadlock".to_string(),
            retry_hint: "Ensure all warp/block threads reach __syncthreads() uniformly and bound loop iterations".to_string(),
        };
    }

    // 7: numerical / NaN / Inf / tolerance / WrongAcc > 0
    if contains_word(&lower, "nan")
        || contains_word(&lower, "inf")
        || lower.contains("infinity")
        || lower.contains("max_abs_err")
        || lower.contains("max_rel_err")
        || lower.contains("wrong_acc")
        || lower.contains("tolerance")
        || lower.contains("numerical mismatch")
        || lower.contains("output length mismatch")
        || lower.contains("equivalence")
        || lower.contains("counterexample")
    {
        return GpuDiagInfo {
            code: 7,
            category: "numerical_or_oracle_mismatch".to_string(),
            retry_hint: "Fix numerical precision, NaN/Inf guards (e.g. eps in rsqrtf), or tail-element bounds so WrongAcc == 0".to_string(),
        };
    }

    // 12: register spill / local memory / launch resources
    if lower.contains("spill stores")
        || lower.contains("spill loads")
        || lower.contains("register spill")
        || lower.contains("lmem")
        || lower.contains("local memory")
        || lower.contains("too many resources requested for launch")
        || lower.contains("register pressure")
    {
        return GpuDiagInfo {
            code: 12,
            category: "register_spill_or_resource_limit".to_string(),
            retry_hint: "Reduce live registers per thread, tune __launch_bounds__, or reduce unroll factor to eliminate spills".to_string(),
        };
    }

    // 11: illegal memory access / shared memory overflow / misaligned address / OOM
    if lower.contains("illegal memory access")
        || lower.contains("misaligned address")
        || lower.contains("shared memory")
        || lower.contains("too much shared data")
        || lower.contains("smem overflow")
        || lower.contains("out of memory")
        || lower.contains("cudaerrorillegaladdress")
        || lower.contains("cudaerroroutofmemory")
        || lower.contains("out-of-bounds")
    {
        return GpuDiagInfo {
            code: 11,
            category: "gpu_memory_or_smem_fault".to_string(),
            retry_hint: "Check global pointer bounds, float4 16-byte alignment, and keep __shared__ footprint within SM120 block limit".to_string(),
        };
    }

    // 2: CUDA/Triton type/signature/undeclared errors
    if lower.contains("no suitable conversion")
        || lower.contains("cannot convert")
        || lower.contains("incompatible")
        || lower.contains("undeclared")
        || lower.contains("not declared in this scope")
        || lower.contains("triton") && lower.contains("type")
        || lower.contains("wrong type")
        || lower.contains("type mismatch")
    {
        return GpuDiagInfo {
            code: 2,
            category: "gpu_type_or_signature_error".to_string(),
            retry_hint: "Match exact CUDA/Triton parameter types, pointer qualifiers, and vector casts".to_string(),
        };
    }

    // 1: syntax / parse error (nvcc, clang-nvptx, Python/Triton)
    if lower.contains("syntaxerror")
        || lower.contains("indentationerror")
        || lower.contains("nvcc")
        || lower.contains("ptxas")
        || lower.contains("expected ';'")
        || lower.contains("expected ')'")
        || lower.contains("syntax")
        || lower.contains("parse error")
    {
        return GpuDiagInfo {
            code: 1,
            category: "gpu_syntax_or_compile_error".to_string(),
            retry_hint: "Fix CUDA/PTX/Triton syntax error so the kernel compiles cleanly".to_string(),
        };
    }

    // Fallback to shared host superopt classifier so taxonomy stays 100% unified.
    let host_code = classify_superopt_diag(err_msg);
    GpuDiagInfo {
        code: host_code,
        category: match host_code {
            1 => "syntax_error",
            2 => "type_or_signature_error",
            7 => "equivalence_mismatch",
            14 => "timeout",
            _ => "unknown",
        }
        .to_string(),
        retry_hint: "Resolve reported compiler/verifier diagnostic".to_string(),
    }
}

fn contains_word(haystack: &str, word: &str) -> bool {
    haystack
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .any(|tok| tok == word)
}

// ============================================================================
// 5. Numerical Verification (`WrongAcc == 0`) & Paired ABBA GPU Speedup Math
// ============================================================================

/// First failing element counterexample for Gear-3 LLM steering.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpuCounterexample {
    pub index: usize,
    pub expected: f64,
    pub actual: f64,
    pub abs_err: f64,
    pub rel_err: f64,
    pub reason: String,
}

/// Strict numerical equivalence verification report (`WrongAcc == 0` hard gate).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpuVerifyResult {
    pub passed: bool,
    /// Number of failing outputs (HARD GATE: must be 0 to promote/export).
    pub wrong_acc: u64,
    pub elements_checked: usize,
    pub nan_count: usize,
    pub inf_count: usize,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub diag_code: u8,
    pub counterexample: Option<GpuCounterexample>,
}

/// Strict `WrongAcc == 0` numerical equivalence verifier for GPU kernel outputs.
///
/// Rejects:
/// - Output length mismatch (`wrong_acc >= 1`)
/// - ANY `NaN` in actual or expected
/// - ANY `Inf` / `-Inf` in actual or expected
/// - ANY element where `abs_err > tol.max_abs_err && rel_err > tol.max_rel_err`
pub fn verify_gpu_outputs_strict(
    expected: &[f32],
    actual: &[f32],
    tol: &GpuNumericalTolerance,
) -> GpuVerifyResult {
    if expected.len() != actual.len() {
        return GpuVerifyResult {
            passed: false,
            wrong_acc: expected.len().abs_diff(actual.len()).max(1) as u64,
            elements_checked: expected.len().min(actual.len()),
            nan_count: 0,
            inf_count: 0,
            max_abs_err: f64::INFINITY,
            max_rel_err: f64::INFINITY,
            diag_code: 7,
            counterexample: Some(GpuCounterexample {
                index: expected.len().min(actual.len()),
                expected: expected.len() as f64,
                actual: actual.len() as f64,
                abs_err: expected.len().abs_diff(actual.len()) as f64,
                rel_err: 1.0,
                reason: format!(
                    "output length mismatch: expected {} elements, got {}",
                    expected.len(),
                    actual.len()
                ),
            }),
        };
    }

    let mut wrong_acc = 0u64;
    let mut nan_count = 0usize;
    let mut inf_count = 0usize;
    let mut max_abs_err = 0.0f64;
    let mut max_rel_err = 0.0f64;
    let mut first_cx: Option<GpuCounterexample> = None;

    for (idx, (&e32, &a32)) in expected.iter().zip(actual.iter()).enumerate() {
        let e = e32 as f64;
        let a = a32 as f64;

        if e.is_nan() || a.is_nan() {
            nan_count += 1;
            wrong_acc += 1;
            if first_cx.is_none() {
                first_cx = Some(GpuCounterexample {
                    index: idx,
                    expected: e,
                    actual: a,
                    abs_err: f64::NAN,
                    rel_err: f64::NAN,
                    reason: format!("NaN detected at index {idx} (expected={e}, actual={a})"),
                });
            }
            continue;
        }

        if e.is_infinite() || a.is_infinite() {
            inf_count += 1;
            wrong_acc += 1;
            if first_cx.is_none() {
                first_cx = Some(GpuCounterexample {
                    index: idx,
                    expected: e,
                    actual: a,
                    abs_err: f64::INFINITY,
                    rel_err: f64::INFINITY,
                    reason: format!("Inf detected at index {idx} (expected={e}, actual={a})"),
                });
            }
            continue;
        }

        let abs_err = (e - a).abs();
        let denom = e.abs().max(1e-12);
        let rel_err = abs_err / denom;

        if abs_err > max_abs_err {
            max_abs_err = abs_err;
        }
        if rel_err > max_rel_err {
            max_rel_err = rel_err;
        }

        if abs_err > tol.max_abs_err && rel_err > tol.max_rel_err {
            wrong_acc += 1;
            if first_cx.is_none() {
                first_cx = Some(GpuCounterexample {
                    index: idx,
                    expected: e,
                    actual: a,
                    abs_err,
                    rel_err,
                    reason: format!(
                        "max_abs_err={abs_err:.3e} > {:.3e} and max_rel_err={rel_err:.3e} > {:.3e} at index {idx}",
                        tol.max_abs_err, tol.max_rel_err
                    ),
                });
            }
        }
    }

    let passed = wrong_acc == 0 && nan_count == 0 && inf_count == 0;
    GpuVerifyResult {
        passed,
        wrong_acc,
        elements_checked: expected.len(),
        nan_count,
        inf_count,
        max_abs_err,
        max_rel_err,
        diag_code: if passed { 0 } else { 7 },
        counterexample: first_cx,
    }
}

/// Paired interleaved ABBA GPU latency & throughput aggregation result.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpuAbbaResult {
    pub baseline_median_us: f64,
    pub baseline_p95_us: f64,
    pub candidate_median_us: f64,
    pub candidate_p95_us: f64,
    /// `baseline_median_us / candidate_median_us` (> 1.0 means candidate is faster).
    pub speedup_x: f64,
    /// Median of per-round paired ABBA ratios `(A1 + A2) / (B1 + B2)` canceling GPU thermal/clock drift.
    pub paired_abba_speedup_x: f64,
    pub tflops: Option<f64>,
    pub gbps: Option<f64>,
    pub tflops_or_gbps: String,
    pub sample_count: usize,
}

/// Aggregate paired interleaved ABBA CUDA-event latencies (in microseconds) into speedup + throughput.
///
/// Expects `baseline_us` = `[A1_r0, A2_r0, A1_r1, A2_r1, ...]` and
/// `candidate_us` = `[B1_r0, B2_r0, B1_r1, B2_r1, ...]`.
pub fn compute_abba_gpu_speedup(
    baseline_us: &[f64],
    candidate_us: &[f64],
    flops: Option<f64>,
    bytes: Option<f64>,
) -> GpuAbbaResult {
    let base_valid: Vec<f64> = baseline_us
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    let cand_valid: Vec<f64> = candidate_us
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();

    if base_valid.is_empty() || cand_valid.is_empty() {
        return GpuAbbaResult {
            baseline_median_us: 0.0,
            baseline_p95_us: 0.0,
            candidate_median_us: 0.0,
            candidate_p95_us: 0.0,
            speedup_x: 0.0,
            paired_abba_speedup_x: 0.0,
            tflops: None,
            gbps: None,
            tflops_or_gbps: "N/A".to_string(),
            sample_count: 0,
        };
    }

    let baseline_median_us = percentile(&base_valid, 0.50);
    let baseline_p95_us = percentile(&base_valid, 0.95);
    let candidate_median_us = percentile(&cand_valid, 0.50);
    let candidate_p95_us = percentile(&cand_valid, 0.95);

    let speedup_x = if candidate_median_us > 0.0 {
        baseline_median_us / candidate_median_us
    } else {
        0.0
    };

    // Compute per-round paired ABBA ratios `(A1 + A2) / (B1 + B2)` when paired samples exist.
    let pairs = base_valid.len().min(cand_valid.len()) / 2;
    let paired_abba_speedup_x = if pairs > 0 {
        let mut ratios = Vec::with_capacity(pairs);
        for r in 0..pairs {
            let a_sum = base_valid[2 * r] + base_valid[2 * r + 1];
            let b_sum = cand_valid[2 * r] + cand_valid[2 * r + 1];
            if b_sum > 0.0 {
                ratios.push(a_sum / b_sum);
            }
        }
        if ratios.is_empty() {
            speedup_x
        } else {
            percentile(&ratios, 0.50)
        }
    } else {
        speedup_x
    };

    let cand_sec = candidate_median_us * 1e-6;
    let tflops = flops.filter(|&f| f > 0.0 && cand_sec > 0.0).map(|f| f / cand_sec / 1e12);
    let gbps = bytes.filter(|&b| b > 0.0 && cand_sec > 0.0).map(|b| b / cand_sec / 1e9);

    let tflops_or_gbps = match (tflops, gbps) {
        (Some(tf), Some(gb)) => format!("{tf:.2} TFLOP/s | {gb:.1} GB/s"),
        (Some(tf), None) => format!("{tf:.2} TFLOP/s"),
        (None, Some(gb)) => format!("{gb:.1} GB/s"),
        (None, None) => "N/A".to_string(),
    };

    GpuAbbaResult {
        baseline_median_us,
        baseline_p95_us,
        candidate_median_us,
        candidate_p95_us,
        speedup_x,
        paired_abba_speedup_x,
        tflops,
        gbps,
        tflops_or_gbps,
        sample_count: base_valid.len().min(cand_valid.len()),
    }
}

fn percentile(samples: &[f64], p: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    if (p - 0.5).abs() < 1e-9 && n % 2 == 0 {
        return 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    }
    let idx = ((n - 1) as f64 * p.clamp(0.0, 1.0)).ceil() as usize;
    sorted[idx.min(n - 1)]
}

// ============================================================================
// 6. Pure-CPU CUDA -> PTX Dry-Compile Validator (`nvcc --ptx` / `clang-nvptx`)
// ============================================================================

/// Parsed register, shared-memory, and spill statistics from `ptxas -v` or emitted PTX.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct PtxResourceStats {
    pub ptx_version: Option<String>,
    pub ptx_target: Option<String>,
    pub registers_used: Option<u32>,
    pub shared_mem_bytes: Option<u32>,
    pub spill_store_bytes: Option<u32>,
    pub spill_load_bytes: Option<u32>,
    pub ptx_instruction_count: usize,
}

/// Result of pure-CPU CUDA-to-PTX compilation (never touches any GPU device).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PtxCompileReport {
    pub compiled: bool,
    /// `"nvcc"`, `"clang-nvptx"`, `"triton-skipped"`, or `"unavailable"`.
    pub compiler_used: String,
    pub arch: String,
    pub stats: PtxResourceStats,
    pub ptx_bytes: usize,
    pub ptx_sha256: Option<String>,
    pub diag_code: u8,
    pub stderr: String,
}

/// Locate `nvcc` on the host without executing any GPU code.
pub fn discover_nvcc() -> Option<PathBuf> {
    if let Ok(env_nvcc) = std::env::var("NVCC") {
        let p = PathBuf::from(env_nvcc);
        if p.is_file() {
            return Some(p);
        }
    }
    for candidate in [
        "/usr/local/cuda/bin/nvcc",
        "/usr/local/cuda-12.8/bin/nvcc",
        "/usr/local/cuda-12.9/bin/nvcc",
        "/usr/local/cuda-13.0/bin/nvcc",
        "/usr/bin/nvcc",
    ] {
        let p = PathBuf::from(candidate);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let p = dir.join("nvcc");
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// Locate `clang++` for pure-CPU LLVM NVPTX `sm_120` PTX emission fallback when `nvcc` is absent.
pub fn discover_clangpp() -> Option<PathBuf> {
    for candidate in ["/usr/bin/clang++", "/usr/bin/clang++-21", "/usr/local/bin/clang++"] {
        let p = PathBuf::from(candidate);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Compact device-only CUDA shim header used ONLY when falling back to `clang++ -nocudainc -nocudalib`.
const CLANG_NVPTX_SHIM_HEADER: &str = r#"
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))
#define __launch_bounds__(max_t, min_b) __attribute__((launch_bounds(max_t, min_b)))
typedef unsigned int uint32_t;
typedef int int32_t;
typedef struct __attribute__((aligned(16))) { float x, y, z, w; } float4;
typedef struct __attribute__((aligned(16))) { unsigned int x, y, z, w; } uint4;
struct __axon_dim3 { unsigned int x, y, z; };
#define threadIdx (__axon_dim3{(unsigned)__nvvm_read_ptx_sreg_tid_x(), (unsigned)__nvvm_read_ptx_sreg_tid_y(), (unsigned)__nvvm_read_ptx_sreg_tid_z()})
#define blockIdx  (__axon_dim3{(unsigned)__nvvm_read_ptx_sreg_ctaid_x(), (unsigned)__nvvm_read_ptx_sreg_ctaid_y(), (unsigned)__nvvm_read_ptx_sreg_ctaid_z()})
#define blockDim  (__axon_dim3{(unsigned)__nvvm_read_ptx_sreg_ntid_x(), (unsigned)__nvvm_read_ptx_sreg_ntid_y(), (unsigned)__nvvm_read_ptx_sreg_ntid_z()})
#define gridDim   (__axon_dim3{(unsigned)__nvvm_read_ptx_sreg_nctaid_x(), (unsigned)__nvvm_read_ptx_sreg_nctaid_y(), (unsigned)__nvvm_read_ptx_sreg_nctaid_z()})
__device__ static inline float __ldg(const float* p) {
    float out;
    asm("ld.global.nc.f32 %0, [%1];" : "=f"(out) : "l"(p));
    return out;
}
__device__ static inline float4 __ldg(const float4* p) {
    float4 out;
    asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(out.x), "=f"(out.y), "=f"(out.z), "=f"(out.w) : "l"(p));
    return out;
}
__device__ static inline float fmaf(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
__device__ static inline float rsqrtf(float x) {
    float r;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ static inline float expf(float x) {
    float r;
    float y = x * 1.4426950408889634f;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(y));
    return r;
}
__device__ static inline float __shfl_down_sync(unsigned mask, float val, unsigned delta, int width = 32) {
    float out;
    int c = ((32 - width) << 8) | 0x1f;
    asm volatile("shfl.sync.down.b32 %0, %1, %2, %3, %4;" : "=f"(out) : "f"(val), "r"(delta), "r"(c), "r"(mask));
    return out;
}
"#;

/// Compile a CUDA kernel to PTX purely on CPU (zero GPU access).
///
/// Uses `nvcc --ptx -arch=<arch> -Xptxas=-v` when `nvcc` is available, and falls back gracefully
/// to `clang++ -x cuda -nocudainc -nocudalib --cuda-device-only --cuda-gpu-arch=<arch> -O3 -S`
/// when `nvcc` is absent.
pub fn compile_cuda_to_ptx(source: &str, target: GpuTarget) -> PtxCompileReport {
    let Some(arch) = target.cuda_arch() else {
        return PtxCompileReport {
            compiled: true,
            compiler_used: "triton-skipped".to_string(),
            arch: "triton_sm120".to_string(),
            stats: PtxResourceStats::default(),
            ptx_bytes: 0,
            ptx_sha256: None,
            diag_code: 0,
            stderr: "Triton Python kernel does not invoke nvcc PTX compiler".to_string(),
        };
    };

    let Ok(tmp) = TempDir::new() else {
        return PtxCompileReport {
            compiled: false,
            compiler_used: "unavailable".to_string(),
            arch: arch.to_string(),
            stats: PtxResourceStats::default(),
            ptx_bytes: 0,
            ptx_sha256: None,
            diag_code: 1,
            stderr: "failed to create temporary directory for PTX compile".to_string(),
        };
    };

    let cu_path = tmp.path().join("kernel.cu");
    let ptx_path = tmp.path().join("kernel.ptx");

    if let Some(nvcc) = discover_nvcc() {
        if let Err(err) = fs::write(&cu_path, source) {
            return PtxCompileReport {
                compiled: false,
                compiler_used: "nvcc".to_string(),
                arch: arch.to_string(),
                stats: PtxResourceStats::default(),
                ptx_bytes: 0,
                ptx_sha256: None,
                diag_code: 1,
                stderr: err.to_string(),
            };
        }
        let output = Command::new(&nvcc)
            .arg("--ptx")
            .arg(format!("-arch={arch}"))
            .arg("-O3")
            .arg("-Xptxas=-v")
            .arg(&cu_path)
            .arg("-o")
            .arg(&ptx_path)
            .output();

        return match output {
            Ok(out) => {
                let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
                if out.status.success() {
                    let ptx = fs::read_to_string(&ptx_path).unwrap_or_default();
                    let mut stats = parse_ptx_metrics(&ptx);
                    let ptxas_stats = parse_ptxas_stats(&stderr);
                    if ptxas_stats.registers_used.is_some() {
                        stats.registers_used = ptxas_stats.registers_used;
                    }
                    if ptxas_stats.shared_mem_bytes.is_some() {
                        stats.shared_mem_bytes = ptxas_stats.shared_mem_bytes;
                    }
                    if ptxas_stats.spill_store_bytes.is_some() {
                        stats.spill_store_bytes = ptxas_stats.spill_store_bytes;
                    }
                    if ptxas_stats.spill_load_bytes.is_some() {
                        stats.spill_load_bytes = ptxas_stats.spill_load_bytes;
                    }
                    let has_spills = stats.spill_store_bytes.unwrap_or(0) > 0
                        || stats.spill_load_bytes.unwrap_or(0) > 0;
                    PtxCompileReport {
                        compiled: true,
                        compiler_used: "nvcc".to_string(),
                        arch: arch.to_string(),
                        stats,
                        ptx_bytes: ptx.len(),
                        ptx_sha256: Some(sha256_hex(ptx.as_bytes())),
                        diag_code: if has_spills { 12 } else { 0 },
                        stderr,
                    }
                } else {
                    let diag_code = classify_gpu_diag(&stderr);
                    PtxCompileReport {
                        compiled: false,
                        compiler_used: "nvcc".to_string(),
                        arch: arch.to_string(),
                        stats: parse_ptxas_stats(&stderr),
                        ptx_bytes: 0,
                        ptx_sha256: None,
                        diag_code: if diag_code == 0 { 1 } else { diag_code },
                        stderr,
                    }
                }
            }
            Err(err) => PtxCompileReport {
                compiled: false,
                compiler_used: "nvcc".to_string(),
                arch: arch.to_string(),
                stats: PtxResourceStats::default(),
                ptx_bytes: 0,
                ptx_sha256: None,
                diag_code: 1,
                stderr: format!("failed to spawn nvcc: {err}"),
            },
        };
    }

    // Pure-CPU LLVM NVPTX fallback via `clang++` when `nvcc` is not installed.
    if let Some(clangpp) = discover_clangpp() {
        let full_src = format!("{CLANG_NVPTX_SHIM_HEADER}\n{source}\n");
        if let Err(err) = fs::write(&cu_path, &full_src) {
            return PtxCompileReport {
                compiled: false,
                compiler_used: "clang-nvptx".to_string(),
                arch: arch.to_string(),
                stats: PtxResourceStats::default(),
                ptx_bytes: 0,
                ptx_sha256: None,
                diag_code: 1,
                stderr: err.to_string(),
            };
        }
        let output = Command::new(&clangpp)
            .arg("-x")
            .arg("cuda")
            .arg("-nocudainc")
            .arg("-nocudalib")
            .arg("--cuda-device-only")
            .arg(format!("--cuda-gpu-arch={arch}"))
            .arg("-O3")
            .arg("-S")
            .arg(&cu_path)
            .arg("-o")
            .arg(&ptx_path)
            .output();

        return match output {
            Ok(out) => {
                let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
                if out.status.success() {
                    let ptx = fs::read_to_string(&ptx_path).unwrap_or_default();
                    let stats = parse_ptx_metrics(&ptx);
                    let has_spills = stats.spill_store_bytes.unwrap_or(0) > 0
                        || stats.spill_load_bytes.unwrap_or(0) > 0;
                    PtxCompileReport {
                        compiled: true,
                        compiler_used: "clang-nvptx".to_string(),
                        arch: arch.to_string(),
                        stats,
                        ptx_bytes: ptx.len(),
                        ptx_sha256: Some(sha256_hex(ptx.as_bytes())),
                        diag_code: if has_spills { 12 } else { 0 },
                        stderr,
                    }
                } else {
                    let diag_code = classify_gpu_diag(&stderr);
                    PtxCompileReport {
                        compiled: false,
                        compiler_used: "clang-nvptx".to_string(),
                        arch: arch.to_string(),
                        stats: PtxResourceStats::default(),
                        ptx_bytes: 0,
                        ptx_sha256: None,
                        diag_code: if diag_code == 0 { 1 } else { diag_code },
                        stderr,
                    }
                }
            }
            Err(err) => PtxCompileReport {
                compiled: false,
                compiler_used: "clang-nvptx".to_string(),
                arch: arch.to_string(),
                stats: PtxResourceStats::default(),
                ptx_bytes: 0,
                ptx_sha256: None,
                diag_code: 1,
                stderr: format!("failed to spawn clang++: {err}"),
            },
        };
    }

    PtxCompileReport {
        compiled: false,
        compiler_used: "unavailable".to_string(),
        arch: arch.to_string(),
        stats: PtxResourceStats::default(),
        ptx_bytes: 0,
        ptx_sha256: None,
        diag_code: 0,
        stderr: "neither nvcc nor clang++ NVPTX compiler found on host".to_string(),
    }
}

/// Parse `ptxas info` stderr output (from `nvcc -Xptxas=-v`) for register, smem, and spill stats.
pub fn parse_ptxas_stats(stderr: &str) -> PtxResourceStats {
    let mut stats = PtxResourceStats::default();
    for line in stderr.lines() {
        let lower = line.to_ascii_lowercase();
        if let Some(n) = extract_number_before(&lower, "registers") {
            stats.registers_used = Some(n);
        }
        if let Some(n) = extract_number_before(&lower, "bytes smem") {
            stats.shared_mem_bytes = Some(n);
        }
        if let Some(n) = extract_number_before(&lower, "bytes spill stores") {
            stats.spill_store_bytes = Some(n);
        }
        if let Some(n) = extract_number_before(&lower, "bytes spill loads") {
            stats.spill_load_bytes = Some(n);
        }
    }
    stats
}

fn extract_number_before(haystack: &str, needle: &str) -> Option<u32> {
    let idx = haystack.find(needle)?;
    let before = haystack[..idx].trim_end();
    let tok = before
        .split(|c: char| !c.is_ascii_digit())
        .rfind(|s| !s.is_empty())?;
    tok.parse::<u32>().ok()
}

/// Parse emitted PTX text directly for `.version`, `.target`, `.reg`, `.shared`, `.local`, and instructions.
pub fn parse_ptx_metrics(ptx: &str) -> PtxResourceStats {
    let mut stats = PtxResourceStats {
        spill_store_bytes: Some(0),
        spill_load_bytes: Some(0),
        shared_mem_bytes: Some(0),
        ..PtxResourceStats::default()
    };
    let mut virtual_regs = 0u32;
    let mut smem_bytes = 0u32;
    let mut local_bytes = 0u32;
    let mut instrs = 0usize;

    for raw_line in ptx.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        if let Some(v) = line.strip_prefix(".version ") {
            stats.ptx_version = Some(v.trim().to_string());
        } else if let Some(t) = line.strip_prefix(".target ") {
            stats.ptx_target = Some(t.trim().to_string());
        } else if line.starts_with(".reg ") {
            // e.g. `.reg .b32 %r<19>;`
            if let (Some(lt), Some(gt)) = (line.find('<'), line.find('>')) {
                if let Ok(cnt) = line[lt + 1..gt].trim().parse::<u32>() {
                    virtual_regs = virtual_regs.saturating_add(cnt);
                }
            }
        } else if line.starts_with(".shared ") {
            // e.g. `.shared .align 4 .b8 smem[1024];`
            if let (Some(lb), Some(rb)) = (line.find('['), line.find(']')) {
                if let Ok(sz) = line[lb + 1..rb].trim().parse::<u32>() {
                    smem_bytes = smem_bytes.saturating_add(sz);
                }
            }
        } else if line.starts_with(".local ") {
            if let (Some(lb), Some(rb)) = (line.find('['), line.find(']')) {
                if let Ok(sz) = line[lb + 1..rb].trim().parse::<u32>() {
                    local_bytes = local_bytes.saturating_add(sz);
                }
            }
        } else if !line.starts_with('.')
            && !line.starts_with('{')
            && !line.starts_with('}')
            && !line.starts_with('$')
            && line.ends_with(';')
        {
            instrs += 1;
        }
    }

    if virtual_regs > 0 {
        stats.registers_used = Some(virtual_regs);
    }
    stats.shared_mem_bytes = Some(smem_bytes);
    stats.spill_store_bytes = Some(local_bytes);
    stats.spill_load_bytes = Some(local_bytes);
    stats.ptx_instruction_count = instrs;
    stats
}

// ============================================================================
// 7. Lockfile & Qwen3.8 v5 DAPO Export Integration
// ============================================================================

/// Verified GPU superoptimization win (`WrongAcc == 0`, paired ABBA speedup).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpuSuperoptWin {
    pub kernel_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cere_kernel_id: Option<String>,
    pub family: GpuKernelFamily,
    pub target: GpuTarget,
    pub dtype: GpuDtype,
    pub shape: GpuKernelShape,
    pub strategy: String,
    pub input_sha256: String,
    pub candidate_sha256: String,
    pub baseline_source: String,
    pub candidate_source: String,
    pub verify: GpuVerifyResult,
    pub abba: GpuAbbaResult,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ptx_report: Option<PtxCompileReport>,
    pub timestamp: String,
}

/// GPU win formatted into the exact `superopt_wins_dapo.jsonl` schema consumed by `rsi_looped_nightly.py`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpuDapoPair {
    pub schema: String,
    pub source: String,
    pub bucket: String,
    /// Target identifier: `"cuda_sm120"`, `"cuda_sm89"`, or `"triton_sm120"`.
    pub target: String,
    pub fn_name: String,
    pub c_signature: String,
    pub source_lang: String,
    pub strategy: String,
    pub input_sha256: String,
    pub candidate_sha256: String,
    pub speedup_ratio: f64,
    pub baseline_median_ns: f64,
    pub candidate_median_ns: f64,
    pub fuzz_cases_passed: usize,
    pub wrong_acc: u64,
    pub wrong_accepted: bool,
    pub verified: bool,
    pub timestamp: String,
    pub prompt: String,
    pub baseline_code: String,
    pub optimized_code: String,
    pub rejected: String,
    pub chosen: String,
    pub kernel_family: String,
    pub dtype: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cere_kernel_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tflops: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gbps: Option<f64>,
}

impl GpuSuperoptWin {
    /// Convert a verified GPU win into a `superopt_wins_dapo.jsonl` pair, enforcing `WrongAcc == 0`
    /// and `speedup_x >= min_speedup`.
    pub fn to_dapo_pair(&self, min_speedup: f64) -> Result<GpuDapoPair, GpuBackendError> {
        if !self.verify.passed || self.verify.wrong_acc != 0 {
            return Err(GpuBackendError::NonZeroWrongAcc(self.verify.wrong_acc.max(1)));
        }
        if !self.abba.speedup_x.is_finite() || self.abba.speedup_x < min_speedup {
            return Err(GpuBackendError::InsufficientSpeedup {
                actual: self.abba.speedup_x,
                min_speedup,
            });
        }
        let fence = self.target.code_fence_lang();
        let target_str = self.target.as_str().to_string();
        let baseline_code = self.baseline_source.trim().to_string();
        let optimized_code = self.candidate_source.trim().to_string();
        let sig = format!(
            "{}::{}({}, dtype={}, shape={}x{}x{})",
            target_str,
            self.kernel_name,
            self.family.as_str(),
            self.dtype.as_str(),
            self.shape.m,
            self.shape.n,
            self.shape.k,
        );
        let prompt = format!(
            "Superoptimize the following {target_str} GPU kernel `{}` ({}) for Blackwell SM120 throughput with strict numerical equivalence (WrongAcc == 0, no NaN/Inf):\n\n```{fence}\n{baseline_code}\n```",
            self.kernel_name,
            self.family.as_str()
        );

        Ok(GpuDapoPair {
            schema: SUPEROPT_DAPO_SCHEMA.to_string(),
            source: "superopt_wins".to_string(),
            bucket: "superopt_verified_speedup".to_string(),
            target: target_str,
            fn_name: self.kernel_name.clone(),
            c_signature: sig,
            source_lang: fence.to_string(),
            strategy: self.strategy.clone(),
            input_sha256: self.input_sha256.clone(),
            candidate_sha256: self.candidate_sha256.clone(),
            speedup_ratio: self.abba.speedup_x,
            baseline_median_ns: self.abba.baseline_median_us * 1000.0,
            candidate_median_ns: self.abba.candidate_median_us * 1000.0,
            fuzz_cases_passed: self.verify.elements_checked,
            wrong_acc: 0,
            wrong_accepted: false,
            verified: true,
            timestamp: if self.timestamp.is_empty() {
                utc_timestamp_iso8601()
            } else {
                self.timestamp.clone()
            },
            prompt,
            rejected: format!("```{fence}\n{baseline_code}\n```"),
            chosen: format!("```{fence}\n{optimized_code}\n```"),
            baseline_code,
            optimized_code,
            kernel_family: self.family.as_str().to_string(),
            dtype: self.dtype.as_str().to_string(),
            cere_kernel_id: self.cere_kernel_id.clone(),
            tflops: self.abba.tflops,
            gbps: self.abba.gbps,
        })
    }

    /// Convert a verified GPU win into a content-addressed `LockEntry` for `superopt.lock.json`.
    pub fn to_lock_entry(&self) -> Result<LockEntry, LockfileError> {
        if !self.verify.passed || self.verify.wrong_acc != 0 {
            return Err(LockfileError::NonZeroWrongAcc(self.verify.wrong_acc.max(1)));
        }
        let entry = LockEntry {
            input_sha256: self.input_sha256.clone(),
            fn_name: self.kernel_name.clone(),
            c_signature: format!(
                "{}::{}({}, dtype={})",
                self.target.as_str(),
                self.kernel_name,
                self.family.as_str(),
                self.dtype.as_str()
            ),
            source_lang: SourceLang::C,
            baseline_source: Some(self.baseline_source.clone()),
            candidate_sha256: sha256_hex(self.candidate_source.as_bytes()),
            candidate_source: self.candidate_source.clone(),
            speedup_ratio: self.abba.speedup_x,
            baseline_median_ns: self.abba.baseline_median_us * 1000.0,
            candidate_median_ns: self.abba.candidate_median_us * 1000.0,
            fuzz_cases_passed: self.verify.elements_checked,
            wrong_acc: 0,
            timestamp: if self.timestamp.is_empty() {
                utc_timestamp_iso8601()
            } else {
                self.timestamp.clone()
            },
            strategy: format!("{}::{}", self.target.as_str(), self.strategy),
        };
        entry.validate()?;
        Ok(entry)
    }
}

/// Atomically export verified GPU superopt wins (`WrongAcc == 0`, `speedup_x >= min_speedup`)
/// into `superopt_wins_dapo.jsonl` format.
pub fn export_gpu_wins_dapo_jsonl(
    wins: &[GpuSuperoptWin],
    out_path: impl AsRef<Path>,
    min_speedup: f64,
) -> Result<usize, GpuBackendError> {
    let p = out_path.as_ref();
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let mut buf = String::new();
    let mut exported = 0usize;
    for win in wins {
        match win.to_dapo_pair(min_speedup) {
            Ok(pair) => {
                buf.push_str(&serde_json::to_string(&pair)?);
                buf.push('\n');
                exported += 1;
            }
            Err(GpuBackendError::NonZeroWrongAcc(_))
            | Err(GpuBackendError::InsufficientSpeedup { .. }) => continue,
            Err(other) => return Err(other),
        }
    }

    let tmp_path = p.with_extension("jsonl.tmp");
    fs::write(&tmp_path, buf)?;
    fs::rename(&tmp_path, p)?;
    Ok(exported)
}

// ============================================================================
// 8. Built-in Representative `cere` Blackwell SM120 Kernel Catalog & Planner
// ============================================================================

/// Built-in standalone representative `cere` GPU micro-kernels (`k0..k13` style)
/// for immediate `--compile-ptx` / `gpu-plan` operation out of the box.
pub fn builtin_cere_gpu_tickets() -> Vec<GpuKernelTicket> {
    let rmsnorm_cuda = r#"extern "C" __global__ void cere_rmsnorm_f32_sm120(
    const float* x,
    const float* weight,
    float* out,
    int hidden,
    float eps
) {
    __shared__ float smem[256];
    int tid = threadIdx.x;
    float sum_sq = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = x[i];
        sum_sq += v * v;
    }
    smem[tid] = sum_sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }
    float inv_rms = rsqrtf(smem[0] / (float)hidden + eps);
    for (int i = tid; i < hidden; i += blockDim.x) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}
"#;

    let warp_dot_cuda = r#"extern "C" __global__ void cere_warp_dot_reduce_sm120(
    const float* a,
    const float* b,
    float* out,
    int k
) {
    __shared__ float smem[256];
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < k; i += blockDim.x) {
        acc += a[i] * b[i];
    }
    smem[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[blockIdx.x] = smem[0];
    }
}
"#;

    let branchless_swiglu_cuda = r#"extern "C" __global__ void cere_branchless_swiglu_sm120(
    const float* gate,
    const float* up,
    float* out,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride) {
        float g = gate[i];
        float u = up[i];
        float act;
        if (g > 0.0f) {
            act = g / (1.0f + expf(-g));
        } else {
            float eg = expf(g);
            act = (g * eg) / (1.0f + eg);
        }
        out[i] = act * u;
    }
}
"#;

    let triton_rmsnorm_py = r#"import triton
import triton.language as tl

@triton.jit
def cere_triton_rmsnorm_sm120(
    X_ptr, W_ptr, Y_ptr,
    stride_x, N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(mean_sq + eps)
    y = x * rstd * w
    tl.store(Y_ptr + row * stride_x + cols, y, mask=mask)
"#;

    vec![
        GpuKernelTicket {
            ticket_id: Some("cere-k0-rmsnorm-sm120".to_string()),
            kernel_name: "cere_rmsnorm_f32_sm120".to_string(),
            cere_kernel_id: Some("k0".to_string()),
            family: GpuKernelFamily::RmsNorm,
            target: GpuTarget::CudaSm120,
            dtype: GpuDtype::Fp32,
            shape: GpuKernelShape {
                m: 1,
                n: 4096,
                k: 4096,
                batch: 1,
                heads: 32,
                head_dim: 128,
            },
            baseline_source: rmsnorm_cuda.to_string(),
            input_sha256: sha256_hex(rmsnorm_cuda.as_bytes()),
            tolerance: GpuNumericalTolerance::for_dtype(GpuDtype::Fp32),
            min_speedup: 1.15,
            estimated_vram_mb: 64,
            goal: "minimize_rmsnorm_decode_latency_sm120".to_string(),
        },
        GpuKernelTicket {
            ticket_id: Some("cere-k4-warp-dot-sm120".to_string()),
            kernel_name: "cere_warp_dot_reduce_sm120".to_string(),
            cere_kernel_id: Some("k4".to_string()),
            family: GpuKernelFamily::Nvfp4DequantGemv,
            target: GpuTarget::CudaSm120,
            dtype: GpuDtype::Fp32,
            shape: GpuKernelShape {
                m: 1,
                n: 4096,
                k: 14336,
                batch: 1,
                heads: 32,
                head_dim: 128,
            },
            baseline_source: warp_dot_cuda.to_string(),
            input_sha256: sha256_hex(warp_dot_cuda.as_bytes()),
            tolerance: GpuNumericalTolerance::for_dtype(GpuDtype::Fp32),
            min_speedup: 1.15,
            estimated_vram_mb: 128,
            goal: "minimize_gemv_reduction_barriers_sm120".to_string(),
        },
        GpuKernelTicket {
            ticket_id: Some("cere-k7-swiglu-sm120".to_string()),
            kernel_name: "cere_branchless_swiglu_sm120".to_string(),
            cere_kernel_id: Some("k7".to_string()),
            family: GpuKernelFamily::Custom,
            target: GpuTarget::CudaSm120,
            dtype: GpuDtype::Fp32,
            shape: GpuKernelShape {
                m: 1,
                n: 14336,
                k: 1,
                batch: 1,
                heads: 1,
                head_dim: 14336,
            },
            baseline_source: branchless_swiglu_cuda.to_string(),
            input_sha256: sha256_hex(branchless_swiglu_cuda.as_bytes()),
            tolerance: GpuNumericalTolerance::for_dtype(GpuDtype::Fp32),
            min_speedup: 1.15,
            estimated_vram_mb: 64,
            goal: "eliminate_swiglu_warp_divergence_sm120".to_string(),
        },
        GpuKernelTicket {
            ticket_id: Some("cere-k11-triton-rmsnorm-sm120".to_string()),
            kernel_name: "cere_triton_rmsnorm_sm120".to_string(),
            cere_kernel_id: Some("k11".to_string()),
            family: GpuKernelFamily::RmsNorm,
            target: GpuTarget::TritonSm120,
            dtype: GpuDtype::Bf16,
            shape: GpuKernelShape {
                m: 128,
                n: 4096,
                k: 4096,
                batch: 1,
                heads: 32,
                head_dim: 128,
            },
            baseline_source: triton_rmsnorm_py.to_string(),
            input_sha256: sha256_hex(triton_rmsnorm_py.as_bytes()),
            tolerance: GpuNumericalTolerance::for_dtype(GpuDtype::Bf16),
            min_speedup: 1.15,
            estimated_vram_mb: 128,
            goal: "autotune_triton_rmsnorm_sm120".to_string(),
        },
    ]
}

/// Candidate plan entry including optional pure-CPU PTX compilation telemetry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuCandidatePlan {
    pub strategy: String,
    pub candidate_sha256: String,
    pub diff: GpuDiffSummary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ptx_compile: Option<PtxCompileReport>,
}

/// Per-kernel plan output produced by `axon-superopt gpu-plan`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuKernelPlan {
    pub kernel_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cere_kernel_id: Option<String>,
    pub family: GpuKernelFamily,
    pub target: GpuTarget,
    pub dtype: GpuDtype,
    pub input_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_ptx: Option<PtxCompileReport>,
    pub candidates: Vec<GpuCandidatePlan>,
}

/// Top-level JSON report emitted by `axon-superopt gpu-plan`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuPlanReport {
    pub schema: String,
    pub gpu_execution_performed: bool,
    pub safety_policy: GpuSafetyPolicy,
    pub target_filter: Option<GpuTarget>,
    pub compile_ptx_requested: bool,
    pub nvcc_path: Option<String>,
    pub clangpp_fallback_path: Option<String>,
    pub kernels_planned: usize,
    pub total_candidates: usize,
    pub ptx_compiled_ok: usize,
    pub ptx_compiled_failed: usize,
    pub kernels: Vec<GpuKernelPlan>,
}

/// Generate Gear-1 GPU rewrites and optional pure-CPU PTX dry-compile stats for a slice of tickets.
pub fn build_gpu_plan(
    tickets: &[GpuKernelTicket],
    target_filter: Option<GpuTarget>,
    compile_ptx: bool,
    safety: &GpuSafetyPolicy,
) -> GpuPlanReport {
    let mut kernel_plans = Vec::new();
    let mut total_candidates = 0usize;
    let mut ptx_ok = 0usize;
    let mut ptx_fail = 0usize;

    for ticket in tickets {
        if let Some(filter) = target_filter {
            if ticket.target != filter {
                continue;
            }
        }

        let baseline_ptx = if compile_ptx && !ticket.target.is_triton() {
            let rep = compile_cuda_to_ptx(&ticket.baseline_source, ticket.target);
            if rep.compiled {
                ptx_ok += 1;
            } else if rep.compiler_used != "unavailable" {
                ptx_fail += 1;
            }
            Some(rep)
        } else {
            None
        };

        let rewrites = synthesize_gpu_candidates(ticket);
        let mut cand_plans = Vec::with_capacity(rewrites.len());
        for cand in rewrites {
            let ptx_rep = if compile_ptx && !ticket.target.is_triton() {
                let rep = compile_cuda_to_ptx(&cand.source_code, ticket.target);
                if rep.compiled {
                    ptx_ok += 1;
                } else if rep.compiler_used != "unavailable" {
                    ptx_fail += 1;
                }
                Some(rep)
            } else {
                None
            };
            cand_plans.push(GpuCandidatePlan {
                strategy: cand.strategy_name,
                candidate_sha256: cand.candidate_sha256,
                diff: cand.diff,
                ptx_compile: ptx_rep,
            });
        }
        total_candidates += cand_plans.len();

        kernel_plans.push(GpuKernelPlan {
            kernel_name: ticket.kernel_name.clone(),
            cere_kernel_id: ticket.cere_kernel_id.clone(),
            family: ticket.family,
            target: ticket.target,
            dtype: ticket.dtype,
            input_sha256: ticket.effective_input_sha256(),
            baseline_ptx,
            candidates: cand_plans,
        });
    }

    GpuPlanReport {
        schema: "axon.superopt.gpu_plan/1".to_string(),
        gpu_execution_performed: false,
        safety_policy: safety.clone(),
        target_filter,
        compile_ptx_requested: compile_ptx,
        nvcc_path: discover_nvcc().map(|p| p.display().to_string()),
        clangpp_fallback_path: discover_clangpp().map(|p| p.display().to_string()),
        kernels_planned: kernel_plans.len(),
        total_candidates,
        ptx_compiled_ok: ptx_ok,
        ptx_compiled_failed: ptx_fail,
        kernels: kernel_plans,
    }
}

// ============================================================================
// 9. Unit Tests (100% Pure CPU — ZERO GPU Execution)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safety_policy_blocks_gpu1_prod_and_requires_explicit_opt_in() {
        let default_policy = GpuSafetyPolicy::default();
        assert!(!default_policy.execute_gpu, "execute_gpu must default to false");
        assert!(!default_policy.allow_prod_gpu1, "allow_prod_gpu1 must default to false");

        // 1. Default policy rejects execution even on GPU 0 because execute_gpu is false.
        assert_eq!(
            default_policy.check_execution_allowed(0, 1024, Some(50), Some(150)),
            Err(GpuSafetyError::ExecutionDisabled)
        );

        // 2. Enabling execute_gpu still HARD-BLOCKS prod GPU 1!
        let opted_in = GpuSafetyPolicy {
            execute_gpu: true,
            ..GpuSafetyPolicy::default()
        };
        assert_eq!(
            opted_in.check_execution_allowed(1, 1024, Some(50), Some(150)),
            Err(GpuSafetyError::ProdGpu1Blocked)
        );

        // 3. GPU 0 passes when within VRAM/thermal/power guards.
        assert!(opted_in
            .check_execution_allowed(0, 4096, Some(65), Some(300))
            .is_ok());

        // 4. Thermal, power, and VRAM guards trip cleanly.
        assert_eq!(
            opted_in.check_execution_allowed(0, 32_768, Some(60), Some(200)),
            Err(GpuSafetyError::VramBudgetExceeded {
                required_mb: 32_768,
                limit_mb: 16_384
            })
        );
        assert_eq!(
            opted_in.check_execution_allowed(0, 1024, Some(85), Some(200)),
            Err(GpuSafetyError::ThermalGuardTripped {
                temp_c: 85,
                max_temp_c: 82
            })
        );
        assert_eq!(
            opted_in.check_execution_allowed(0, 1024, Some(60), Some(600)),
            Err(GpuSafetyError::PowerGuardTripped {
                power_w: 600,
                max_power_w: 550
            })
        );
    }

    #[test]
    fn gpu_targets_parse_and_expose_sm120_hardware_profile() {
        assert_eq!(GpuTarget::parse("cuda_sm120").unwrap(), GpuTarget::CudaSm120);
        assert_eq!(GpuTarget::parse("sm_120").unwrap(), GpuTarget::CudaSm120);
        assert_eq!(GpuTarget::parse("cuda_sm89").unwrap(), GpuTarget::CudaSm89);
        assert_eq!(GpuTarget::parse("triton_sm120").unwrap(), GpuTarget::TritonSm120);
        assert!(GpuTarget::parse("vulkan_unknown").is_err());

        let prof = GpuTarget::CudaSm120.hardware_profile();
        assert_eq!(prof.warp_size, 32);
        assert!(prof.supports_nvfp4);
        assert!(prof.supports_tma);
        assert_eq!(GpuTarget::CudaSm120.cuda_arch(), Some("sm_120"));
        assert_eq!(GpuTarget::TritonSm120.cuda_arch(), None);
    }

    #[test]
    fn all_eight_gpu_rewrite_strategies_produce_concrete_idempotent_transforms() {
        let catalog = builtin_cere_gpu_tickets();
        let rms = catalog
            .iter()
            .find(|t| t.kernel_name == "cere_rmsnorm_f32_sm120")
            .unwrap();
        let dot = catalog
            .iter()
            .find(|t| t.kernel_name == "cere_warp_dot_reduce_sm120")
            .unwrap();
        let swiglu = catalog
            .iter()
            .find(|t| t.kernel_name == "cere_branchless_swiglu_sm120")
            .unwrap();
        let triton = catalog
            .iter()
            .find(|t| t.kernel_name == "cere_triton_rmsnorm_sm120")
            .unwrap();

        // 1. VectorizedLoadStoreV4
        let c_v4 = apply_gpu_strategy(rms, GpuStrategy::VectorizedLoadStoreV4).unwrap();
        assert!(c_v4.source_code.contains("float4"));
        assert!(apply_gpu_strategy_to_source(
            &c_v4.source_code,
            rms.target,
            rms.family,
            GpuStrategy::VectorizedLoadStoreV4
        )
        .is_none());

        // 2. RestrictAndLdg
        let c_ldg = apply_gpu_strategy(rms, GpuStrategy::RestrictAndLdg).unwrap();
        assert!(c_ldg.source_code.contains("__restrict__"));
        assert!(c_ldg.source_code.contains("__ldg("));
        assert!(apply_gpu_strategy_to_source(
            &c_ldg.source_code,
            rms.target,
            rms.family,
            GpuStrategy::RestrictAndLdg
        )
        .is_none());

        // 3. WarpShuffleReduce
        let c_shfl = apply_gpu_strategy(dot, GpuStrategy::WarpShuffleReduce).unwrap();
        assert!(c_shfl.source_code.contains("__shfl_down_sync"));
        assert!(apply_gpu_strategy_to_source(
            &c_shfl.source_code,
            dot.target,
            dot.family,
            GpuStrategy::WarpShuffleReduce
        )
        .is_none());

        // 4. LoopUnrollPragma
        let c_unroll = apply_gpu_strategy(dot, GpuStrategy::LoopUnrollPragma).unwrap();
        assert!(c_unroll.source_code.contains("#pragma unroll 8"));
        assert!(apply_gpu_strategy_to_source(
            &c_unroll.source_code,
            dot.target,
            dot.family,
            GpuStrategy::LoopUnrollPragma
        )
        .is_none());

        // 5. BranchlessFmaSelect
        let c_br = apply_gpu_strategy(swiglu, GpuStrategy::BranchlessFmaSelect);
        // SwiGLU baseline has `expf` in an `if/else` with division; test a pure branchless select kernel too.
        assert!(c_br.is_none(), "division in untaken branch must not be eagerly speculated");
        let pure_branch_ticket = GpuKernelTicket {
            baseline_source: r#"extern "C" __global__ void clamp_relu(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float out_v;
        if (v > 0.0f) {
            out_v = v * 1.5f;
        } else {
            out_v = v * 0.01f;
        }
        y[i] = out_v;
    }
}
"#
            .to_string(),
            ..swiglu.clone()
        };
        let c_br_ok =
            apply_gpu_strategy(&pure_branch_ticket, GpuStrategy::BranchlessFmaSelect).unwrap();
        assert!(c_br_ok.source_code.contains("fmaf(__axon_pred"));
        assert!(apply_gpu_strategy_to_source(
            &c_br_ok.source_code,
            pure_branch_ticket.target,
            pure_branch_ticket.family,
            GpuStrategy::BranchlessFmaSelect
        )
        .is_none());

        // 6. SharedMemBankPad
        let c_pad = apply_gpu_strategy(rms, GpuStrategy::SharedMemBankPad).unwrap();
        assert!(c_pad.source_code.contains("AXON_PAD_IDX"));
        assert!(c_pad.source_code.contains("sm120 bank-pad"));
        assert!(apply_gpu_strategy_to_source(
            &c_pad.source_code,
            rms.target,
            rms.family,
            GpuStrategy::SharedMemBankPad
        )
        .is_none());

        // 7. LaunchBoundsTune
        let c_lb = apply_gpu_strategy(rms, GpuStrategy::LaunchBoundsTune).unwrap();
        assert!(c_lb.source_code.contains("__launch_bounds__(256, 2)"));
        assert!(apply_gpu_strategy_to_source(
            &c_lb.source_code,
            rms.target,
            rms.family,
            GpuStrategy::LaunchBoundsTune
        )
        .is_none());

        // 8. TritonBlockAutotune
        let c_triton = apply_gpu_strategy(triton, GpuStrategy::TritonBlockAutotune).unwrap();
        assert!(c_triton.source_code.contains("@triton.autotune("));
        assert!(c_triton.source_code.contains("num_warps=8"));
        assert!(c_triton.source_code.contains("num_stages=4"));
        assert!(apply_gpu_strategy_to_source(
            &c_triton.source_code,
            triton.target,
            triton.family,
            GpuStrategy::TritonBlockAutotune
        )
        .is_none());
    }

    #[test]
    fn strict_gpu_verifier_enforces_wrong_acc_zero_and_rejects_nan_inf_tol_and_len() {
        let tol = GpuNumericalTolerance::for_dtype(GpuDtype::Fp32);

        // Exact/within-tolerance pass
        let expected = vec![1.0f32, -2.5, 0.0, 100.0];
        let actual_ok = vec![1.000001f32, -2.500001, 0.0, 100.0001];
        let ok = verify_gpu_outputs_strict(&expected, &actual_ok, &tol);
        assert!(ok.passed);
        assert_eq!(ok.wrong_acc, 0);
        assert_eq!(ok.diag_code, 0);
        assert!(ok.counterexample.is_none());

        // Reject NaN
        let actual_nan = vec![1.0f32, f32::NAN, 0.0, 100.0];
        let r_nan = verify_gpu_outputs_strict(&expected, &actual_nan, &tol);
        assert!(!r_nan.passed);
        assert_eq!(r_nan.wrong_acc, 1);
        assert_eq!(r_nan.nan_count, 1);
        assert_eq!(r_nan.diag_code, 7);
        assert_eq!(r_nan.counterexample.as_ref().unwrap().index, 1);

        // Reject Inf
        let actual_inf = vec![1.0f32, -2.5, f32::INFINITY, 100.0];
        let r_inf = verify_gpu_outputs_strict(&expected, &actual_inf, &tol);
        assert!(!r_inf.passed);
        assert_eq!(r_inf.wrong_acc, 1);
        assert_eq!(r_inf.inf_count, 1);
        assert_eq!(r_inf.diag_code, 7);

        // Reject tolerance exceedance
        let actual_bad = vec![1.0f32, -2.5, 0.5, 100.0];
        let r_tol = verify_gpu_outputs_strict(&expected, &actual_bad, &tol);
        assert!(!r_tol.passed);
        assert_eq!(r_tol.wrong_acc, 1);
        assert_eq!(r_tol.diag_code, 7);
        assert_eq!(r_tol.counterexample.as_ref().unwrap().index, 2);

        // Reject mismatched output length
        let r_len = verify_gpu_outputs_strict(&expected, &[1.0, -2.5], &tol);
        assert!(!r_len.passed);
        assert!(r_len.wrong_acc >= 2);
        assert_eq!(r_len.diag_code, 7);
    }

    #[test]
    fn classify_gpu_diag_maps_cuda_ptxas_triton_and_verifier_errors() {
        assert_eq!(classify_gpu_diag(""), 0);
        assert_eq!(
            classify_gpu_diag("nvcc error: expected ';' before '}' token"),
            1
        );
        assert_eq!(
            classify_gpu_diag("SyntaxError: invalid syntax in triton kernel"),
            1
        );
        assert_eq!(
            classify_gpu_diag("error: no suitable conversion function from 'float4' to 'float'"),
            2
        );
        assert_eq!(
            classify_gpu_diag("GPU verify failed: NaN output detected, wrong_acc=4"),
            7
        );
        assert_eq!(
            classify_gpu_diag("max_abs_err=2.5e-1 exceeded tolerance 1e-4"),
            7
        );
        assert_eq!(
            classify_gpu_diag("CUDA error 700: an illegal memory access was encountered"),
            11
        );
        assert_eq!(
            classify_gpu_diag("ptxas error: Entry function uses too much shared data (131072 bytes)"),
            11
        );
        assert_eq!(
            classify_gpu_diag("ptxas info: 64 bytes spill stores, 64 bytes spill loads"),
            12
        );
        assert_eq!(
            classify_gpu_diag("cudaErrorLaunchOutOfResources: too many resources requested for launch"),
            12
        );
        assert_eq!(
            classify_gpu_diag("cudaErrorLaunchTimeout: kernel watchdog timeout (barrier divergence)"),
            14
        );
    }

    #[test]
    fn compute_abba_gpu_speedup_cancels_drift_and_computes_throughput() {
        // Interleaved ABBA with linear clock/thermal drift (+2 us per round):
        // Round 0: A=[100, 102], B=[50, 51] -> paired ratio = 202 / 101 = 2.0
        // Round 1: A=[104, 106], B=[52, 53] -> paired ratio = 210 / 105 = 2.0
        // Round 2: A=[108, 110], B=[54, 55] -> paired ratio = 218 / 109 = 2.0
        let base_us = vec![100.0, 102.0, 104.0, 106.0, 108.0, 110.0];
        let cand_us = vec![50.0, 51.0, 52.0, 53.0, 54.0, 55.0];
        let flops = Some(5.25e8); // 525 MFLOPs in 52.5 us -> 10.0 TFLOP/s
        let bytes = Some(5.25e7); // 52.5 MB in 52.5 us -> 1000.0 GB/s

        let res = compute_abba_gpu_speedup(&base_us, &cand_us, flops, bytes);
        assert!((res.baseline_median_us - 105.0).abs() < 1e-6);
        assert!((res.candidate_median_us - 52.5).abs() < 1e-6);
        assert!((res.speedup_x - 2.0).abs() < 1e-6);
        assert!((res.paired_abba_speedup_x - 2.0).abs() < 1e-6);
        assert!((res.tflops.unwrap() - 10.0).abs() < 1e-6);
        assert!((res.gbps.unwrap() - 1000.0).abs() < 1e-6);
        assert!(res.tflops_or_gbps.contains("TFLOP/s"));
        assert!(res.tflops_or_gbps.contains("GB/s"));
    }

    #[test]
    fn parse_ptxas_stats_extracts_registers_smem_and_spills() {
        let stderr = r#"ptxas info    : Compiling entry function 'cere_rmsnorm_f32_sm120' for 'sm_120'
ptxas info    : Function properties for cere_rmsnorm_f32_sm120
    16 bytes stack frame, 32 bytes spill stores, 32 bytes spill loads
ptxas info    : Used 42 registers, 1056 bytes smem, 384 bytes cmem[0]"#;

        let stats = parse_ptxas_stats(stderr);
        assert_eq!(stats.registers_used, Some(42));
        assert_eq!(stats.shared_mem_bytes, Some(1056));
        assert_eq!(stats.spill_store_bytes, Some(32));
        assert_eq!(stats.spill_load_bytes, Some(32));
    }

    #[test]
    fn gpu_dapo_export_enforces_wrong_acc_zero_min_speedup_and_schema() {
        let tmp = TempDir::new().unwrap();
        let out_path = tmp.path().join("superopt_wins_dapo.jsonl");
        let tickets = builtin_cere_gpu_tickets();
        let rms = &tickets[0];
        let cand = apply_gpu_strategy(rms, GpuStrategy::WarpShuffleReduce).unwrap();

        let good_win = GpuSuperoptWin {
            kernel_name: rms.kernel_name.clone(),
            cere_kernel_id: rms.cere_kernel_id.clone(),
            family: rms.family,
            target: GpuTarget::CudaSm120,
            dtype: rms.dtype,
            shape: rms.shape,
            strategy: cand.strategy_name.clone(),
            input_sha256: rms.effective_input_sha256(),
            candidate_sha256: cand.candidate_sha256.clone(),
            baseline_source: rms.baseline_source.clone(),
            candidate_source: cand.source_code.clone(),
            verify: verify_gpu_outputs_strict(&[1.0, 2.0], &[1.0, 2.0], &rms.tolerance),
            abba: compute_abba_gpu_speedup(&[40.0, 40.0], &[20.0, 20.0], Some(1e8), Some(2e7)),
            ptx_report: None,
            timestamp: utc_timestamp_iso8601(),
        };

        // Buggy win (wrong_acc > 0) must be rejected!
        let mut bad_win = good_win.clone();
        bad_win.verify = verify_gpu_outputs_strict(&[1.0, 2.0], &[1.0, f32::NAN], &rms.tolerance);
        assert!(matches!(
            bad_win.to_dapo_pair(1.5),
            Err(GpuBackendError::NonZeroWrongAcc(1))
        ));
        assert!(bad_win.to_lock_entry().is_err());

        // Slow win (1.2x < 1.5x) must be filtered out!
        let mut slow_win = good_win.clone();
        slow_win.abba = compute_abba_gpu_speedup(&[24.0, 24.0], &[20.0, 20.0], None, None);

        let exported =
            export_gpu_wins_dapo_jsonl(&[good_win.clone(), bad_win, slow_win], &out_path, 1.5)
                .unwrap();
        assert_eq!(exported, 1);

        let content = fs::read_to_string(&out_path).unwrap();
        let pair: GpuDapoPair = serde_json::from_str(content.trim()).unwrap();
        assert_eq!(pair.schema, SUPEROPT_DAPO_SCHEMA);
        assert_eq!(pair.source, "superopt_wins");
        assert_eq!(pair.bucket, "superopt_verified_speedup");
        assert_eq!(pair.target, "cuda_sm120");
        assert_eq!(pair.wrong_acc, 0);
        assert!(!pair.wrong_accepted);
        assert!(pair.verified);
        assert!((pair.speedup_ratio - 2.0).abs() < 1e-6);

        // LockEntry conversion succeeds for valid win
        let lock_entry = good_win.to_lock_entry().unwrap();
        assert_eq!(lock_entry.wrong_acc, 0);
        assert!(lock_entry.strategy.starts_with("cuda_sm120::"));
    }

    #[test]
    fn builtin_catalog_synthesizes_and_compiles_sm120_ptx_purely_on_cpu() {
        let catalog = builtin_cere_gpu_tickets();
        assert_eq!(catalog.len(), 4);
        for t in &catalog {
            t.validate().unwrap();
        }

        let safety = GpuSafetyPolicy::default();
        let report = build_gpu_plan(&catalog, Some(GpuTarget::CudaSm120), true, &safety);
        assert!(!report.gpu_execution_performed);
        assert_eq!(report.kernels_planned, 3);
        assert!(report.total_candidates >= 12);

        // If either nvcc or clang++ NVPTX is present on host, every generated SM120 CUDA kernel MUST compile to valid PTX!
        if discover_nvcc().is_some() || discover_clangpp().is_some() {
            assert_eq!(
                report.ptx_compiled_failed, 0,
                "all built-in and rewritten SM120 CUDA kernels must compile cleanly to PTX: {:?}",
                report
            );
            assert!(report.ptx_compiled_ok >= 15);
            for k in &report.kernels {
                let bp = k.baseline_ptx.as_ref().unwrap();
                assert!(bp.compiled);
                assert_eq!(bp.stats.ptx_target.as_deref(), Some("sm_120"));
                assert!(bp.ptx_bytes > 100);
                for c in &k.candidates {
                    let cp = c.ptx_compile.as_ref().unwrap();
                    assert!(
                        cp.compiled,
                        "candidate {} for {} failed PTX compile: {}",
                        c.strategy, k.kernel_name, cp.stderr
                    );
                    assert_eq!(cp.stats.ptx_target.as_deref(), Some("sm_120"));
                }
            }
        }
    }

    #[test]
    fn triton_plan_generates_autotune_candidate_without_touching_gpu() {
        let catalog = builtin_cere_gpu_tickets();
        let safety = GpuSafetyPolicy::default();
        let report = build_gpu_plan(&catalog, Some(GpuTarget::TritonSm120), true, &safety);
        assert!(!report.gpu_execution_performed);
        assert_eq!(report.kernels_planned, 1);
        assert_eq!(report.total_candidates, 1);
        assert_eq!(report.kernels[0].candidates[0].strategy, "TritonBlockAutotune");
    }

    #[test]
    fn gpu_ticket_roundtrip_json_and_jsonl_loading() {
        let tmp = TempDir::new().unwrap();
        let catalog = builtin_cere_gpu_tickets();
        let jsonl_path = tmp.path().join("gpu_tickets.jsonl");
        let mut lines = String::new();
        for t in &catalog {
            lines.push_str(&serde_json::to_string(t).unwrap());
            lines.push('\n');
        }
        fs::write(&jsonl_path, lines).unwrap();

        let loaded = GpuKernelTicket::load_file(&jsonl_path).unwrap();
        assert_eq!(loaded.len(), catalog.len());
        assert_eq!(loaded[0].kernel_name, "cere_rmsnorm_f32_sm120");
        assert_eq!(loaded[3].target, GpuTarget::TritonSm120);
    }

    #[test]
    fn invalid_cuda_syntax_reports_compile_failure_and_diag_code_1() {
        if discover_nvcc().is_none() && discover_clangpp().is_none() {
            return;
        }
        let broken_cuda = r#"extern "C" __global__ void broken_k(float* x) { x[0] = 1.0f "#;
        let rep = compile_cuda_to_ptx(broken_cuda, GpuTarget::CudaSm120);
        assert!(!rep.compiled);
        assert_eq!(rep.diag_code, 1);
    }
}
