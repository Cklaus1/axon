//! #4: `V1–V15` Verified In-Process Metal Sandbox (`VerifiedSandbox`).
//!
//! Executes untrusted AI/RSI-generated `@metal` micro-kernels safely in-process without
//! container/Firecracker startup overhead by enforcing:
//!   1. Strict `SandboxPolicy` (node/code budgets, zero external calls, zero MMIO/DMA/doorbells,
//!      zero unbounded loops by default, optional mandatory `V15` `@constant_time`).
//!   2. Full pre-isel + post-isel Static Verifier `V1–V15`.
//!   3. Exact SysV64 ABI signature validation before every `unsafe` JIT invocation.

use std::collections::HashMap;

use axon_polyglot::NativeJitModule;
use serde::{Deserialize, Serialize};

use crate::emit::{emit_metal_x86_64, MetalX86Emission};
use crate::error::{MetalError, Result};
use crate::ir::{
    AddrSpace, MetalAbi, MetalKernel, MetalModule, MetalNode, MetalOp, MetalType, RegClass,
    ScalarType, TargetArch,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxPolicy {
    pub max_nodes: usize,
    pub max_code_bytes: usize,
    pub require_constant_time: bool,
    pub allow_calls: bool,
    pub allow_mmio_or_dma: bool,
    pub allow_memory_ops: bool,
    pub allow_loops: bool,
}

impl Default for SandboxPolicy {
    fn default() -> Self {
        Self {
            max_nodes: 512,
            max_code_bytes: 16_384,
            require_constant_time: false,
            allow_calls: false,
            allow_mmio_or_dma: false,
            allow_memory_ops: false,
            allow_loops: false,
        }
    }
}

impl SandboxPolicy {
    /// Hardened constant-time pure-ALU leaf sandbox (zero memory ops, zero calls, `V15` required).
    pub fn constant_time_pure() -> Self {
        Self {
            require_constant_time: true,
            ..Self::default()
        }
    }

    pub fn audit_module(&self, module: &MetalModule) -> Result<()> {
        for k in &module.kernels {
            if k.target != TargetArch::X86_64 || k.abi != MetalAbi::SysV64 {
                return Err(MetalError::EmitError {
                    target: k.target.as_str().into(),
                    msg: format!(
                        "sandbox only executes x86_64 SysV64 kernels in-process, got ({:?}, {:?})",
                        k.target, k.abi
                    ),
                });
            }
            if self.require_constant_time && !k.constant_time {
                return Err(MetalError::EmitError {
                    target: "sandbox".into(),
                    msg: format!("sandbox policy requires `constant_time = true` on `{}`", k.name),
                });
            }
            let mut count = 0usize;
            self.audit_nodes(&k.name, &k.body, &mut count)?;
            if count > self.max_nodes {
                return Err(MetalError::EmitError {
                    target: "sandbox".into(),
                    msg: format!(
                        "kernel `{}` node count ({count}) exceeds sandbox max_nodes ({})",
                        k.name, self.max_nodes
                    ),
                });
            }
        }
        Ok(())
    }

    fn audit_nodes(&self, kname: &str, nodes: &[MetalNode], count: &mut usize) -> Result<()> {
        for n in nodes {
            *count += 1;
            match &n.op {
                MetalOp::Call { callee, .. } if !self.allow_calls => {
                    return Err(MetalError::EmitError {
                        target: "sandbox".into(),
                        msg: format!("sandbox forbids external call `{callee}` in `{kname}`"),
                    });
                }
                MetalOp::AqlReserveSlot { .. }
                | MetalOp::AqlWritePayload { .. }
                | MetalOp::AqlPublishHeader32 { .. }
                | MetalOp::DoorbellRing64 { .. }
                | MetalOp::TransferDma { .. }
                | MetalOp::ViewCoherent { .. }
                    if !self.allow_mmio_or_dma =>
                {
                    return Err(MetalError::EmitError {
                        target: "sandbox".into(),
                        msg: format!("sandbox forbids MMIO/DMA/AQL op at `{}` in `{kname}`", n.id),
                    });
                }
                MetalOp::Load { space, .. }
                | MetalOp::Store { space, .. }
                | MetalOp::LoadVec4 { space, .. }
                | MetalOp::StoreVec4 { space, .. } => {
                    if *space == AddrSpace::Mmio && !self.allow_mmio_or_dma {
                        return Err(MetalError::EmitError {
                            target: "sandbox".into(),
                            msg: format!("sandbox forbids MMIO access at `{}` in `{kname}`", n.id),
                        });
                    }
                    if !self.allow_memory_ops {
                        return Err(MetalError::EmitError {
                            target: "sandbox".into(),
                            msg: format!("sandbox policy forbids raw pointer memory op at `{}` in `{kname}`", n.id),
                        });
                    }
                }
                MetalOp::If { then_body, else_body, .. } => {
                    self.audit_nodes(kname, then_body, count)?;
                    self.audit_nodes(kname, else_body, count)?;
                }
                MetalOp::Mask { body, else_body, .. } => {
                    self.audit_nodes(kname, body, count)?;
                    self.audit_nodes(kname, else_body, count)?;
                }
                MetalOp::Loop { body, .. } | MetalOp::WhileMask { body, .. } => {
                    if !self.allow_loops {
                        return Err(MetalError::EmitError {
                            target: "sandbox".into(),
                            msg: format!("sandbox forbids unbounded loop at `{}` in `{kname}`", n.id),
                        });
                    }
                    self.audit_nodes(kname, body, count)?;
                }
                _ => {}
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FnSigMeta {
    gp_arity: usize,
    ret_i64: bool,
    /// Resolved JIT entry pointer with provenance preserved, captured once during `compile`.
    fn_ptr: *const u8,
}

/// Verified, policy-audited, in-process executable Axon Metal sandbox.
pub struct VerifiedSandbox {
    /// Kept alive so the executable JIT page remains mapped for the sandbox lifetime.
    _jit: NativeJitModule,
    sigs: HashMap<String, FnSigMeta>,
    /// Fast path for single-kernel modules: skip every `HashMap` allocation & lookup.
    single: Option<(String, FnSigMeta)>,
    pub emission: MetalX86Emission,
}

impl VerifiedSandbox {
    /// Audit `module` against `policy`, verify `V1–V15` (pre-isel + post-isel), emit zero-LLVM
    /// x86_64 machine bytes, check `max_code_bytes`, and map into an executable JIT page.
    pub fn compile(module: &MetalModule, policy: &SandboxPolicy) -> Result<Self> {
        policy.audit_module(module)?;
        let emission = emit_metal_x86_64(module, None)?;
        if emission.artifact.code.len() > policy.max_code_bytes {
            return Err(MetalError::EmitError {
                target: "sandbox".into(),
                msg: format!(
                    "emitted code ({} B) exceeds sandbox max_code_bytes ({} B)",
                    emission.artifact.code.len(),
                    policy.max_code_bytes
                ),
            });
        }
        let jit = NativeJitModule::from_artifact(&emission.artifact)?;
        let (sigs, single) = if module.kernels.len() == 1 {
            let k = &module.kernels[0];
            let mut meta = extract_gp_sig(k);
            meta.fn_ptr = jit.symbol_ptr(&k.name)?;
            (HashMap::new(), Some((k.name.clone(), meta)))
        } else {
            let mut sigs = HashMap::with_capacity(module.kernels.len());
            for k in &module.kernels {
                let mut meta = extract_gp_sig(k);
                meta.fn_ptr = jit.symbol_ptr(&k.name)?;
                sigs.insert(k.name.clone(), meta);
            }
            (sigs, None)
        };
        Ok(Self {
            _jit: jit,
            sigs,
            single,
            emission,
        })
    }

    /// Resolve a validated JIT entry pointer for `fn_name` with the given SysV64 GP arity.
    ///
    /// Uses the `single` fast path (zero `HashMap` lookups) when the sandbox has exactly one
    /// kernel, otherwise falls back to `self.sigs`.
    #[inline(always)]
    fn resolve_sig(&self, fn_name: &str, arity: usize) -> Result<*const u8> {
        let meta = if let Some((ref name, ref meta)) = self.single {
            if name == fn_name {
                meta
            } else {
                return Err(MetalError::EmitError {
                    target: "sandbox".into(),
                    msg: format!("symbol `{fn_name}` not found in sandbox"),
                });
            }
        } else {
            self.sigs.get(fn_name).ok_or_else(|| MetalError::EmitError {
                target: "sandbox".into(),
                msg: format!("symbol `{fn_name}` not found in sandbox"),
            })?
        };
        if meta.gp_arity != arity || !meta.ret_i64 {
            return Err(MetalError::EmitError {
                target: "sandbox".into(),
                msg: format!(
                    "sandbox signature mismatch for `{fn_name}`: expected gp_arity={arity}, ret_i64=true; got {meta:?}"
                ),
            });
        }
        Ok(meta.fn_ptr)
    }

    /// Execute a verified 1-argument `fn(gp<i64|u64>) -> i64|u64` inside the sandbox.
    pub fn call_i64(&self, fn_name: &str, a0: i64) -> Result<i64> {
        let ptr = self.resolve_sig(fn_name, 1)?;
        // SAFETY: `self._jit` owns the executable page for `&self`, `ptr` retains provenance
        // from `NativeJitModule::symbol_ptr`, and `resolve_sig` verified exact SysV64 GP arity
        // and `i64` return type.
        let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(ptr) };
        Ok(f(a0))
    }

    /// Execute a verified 2-argument `fn(gp<i64|u64>, gp<i64|u64>) -> i64|u64` inside the sandbox.
    pub fn call_i64_2(&self, fn_name: &str, a0: i64, a1: i64) -> Result<i64> {
        let ptr = self.resolve_sig(fn_name, 2)?;
        // SAFETY: `self._jit` owns the executable page for `&self`, `ptr` retains provenance
        // from `NativeJitModule::symbol_ptr`, and `resolve_sig` verified exact SysV64 GP arity
        // and `i64` return type.
        let f: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(ptr) };
        Ok(f(a0, a1))
    }

    /// Execute a verified 3-argument `fn(gp<i64|u64>, gp<i64|u64>, gp<i64|u64>) -> i64|u64` inside the sandbox.
    pub fn call_i64_3(&self, fn_name: &str, a0: i64, a1: i64, a2: i64) -> Result<i64> {
        let f = self.get_i64_3_fn(fn_name)?;
        Ok(f(a0, a1, a2))
    }

    /// Resolve a signature-verified 3-argument function pointer for tight ABBA benchmarking loops.
    pub fn get_i64_3_fn(&self, fn_name: &str) -> Result<extern "C" fn(i64, i64, i64) -> i64> {
        let ptr = self.resolve_sig(fn_name, 3)?;
        // SAFETY: `self._jit` owns the executable page for `&self`, `ptr` retains provenance
        // from `NativeJitModule::symbol_ptr`, and `resolve_sig` verified exact SysV64 GP arity
        // and `i64` return type.
        let f: extern "C" fn(i64, i64, i64) -> i64 = unsafe { std::mem::transmute(ptr) };
        Ok(f)
    }
}

fn extract_gp_sig(k: &MetalKernel) -> FnSigMeta {
    let all_gp_64 = k.params.iter().all(|p| {
        p.class == RegClass::Gp
            && matches!(
                p.ty.strip_secret(),
                MetalType::Scalar(ScalarType::I64 | ScalarType::U64)
            )
    });
    let ret_i64 = matches!(
        k.ret_type.strip_secret(),
        MetalType::Scalar(ScalarType::I64 | ScalarType::U64)
    );
    FnSigMeta {
        gp_arity: if all_gp_64 { k.params.len() } else { usize::MAX },
        ret_i64,
        fn_ptr: std::ptr::null(),
    }
}
