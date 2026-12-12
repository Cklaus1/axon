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

    /// Slice-compute policy: allows memory ops and loops (for slice/reduce kernels),
    /// forbids external calls and MMIO/DMA, with larger budgets.
    pub fn slice_compute() -> Self {
        Self {
            max_nodes: 2048,
            max_code_bytes: 32_768,
            require_constant_time: false,
            allow_calls: false,
            allow_mmio_or_dma: false,
            allow_memory_ops: true,
            allow_loops: true,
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
pub enum FnSigKind {
    GpI64(usize),
    F64(usize),
    SliceI64Reduce,
    SliceF64Dot,
    SliceF64Map,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FnSigMeta {
    kind: FnSigKind,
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
        self.resolve_kind(fn_name, FnSigKind::GpI64(arity))
    }

    /// Resolve a validated JIT entry pointer matching the expected `FnSigKind`.
    #[inline(always)]
    fn resolve_kind(&self, fn_name: &str, want: FnSigKind) -> Result<*const u8> {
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
        if meta.kind != want {
            return Err(MetalError::EmitError {
                target: "sandbox".into(),
                msg: format!(
                    "sandbox signature mismatch for `{fn_name}`: expected {want:?}, got {meta:?}"
                ),
            });
        }
        Ok(meta.fn_ptr)
    }

    /// Execute a verified slice-reduce `fn(ptr<global i64>, gp<i64|u64>) -> i64|u64` inside the sandbox.
    pub fn call_slice_i64_reduce(&self, fn_name: &str, xs: &[i64]) -> Result<i64> {
        if xs.len() > i64::MAX as usize {
            return Err(MetalError::EmitError {
                target: "sandbox".into(),
                msg: format!("slice length {} exceeds i64::MAX", xs.len()),
            });
        }
        let ptr = self.resolve_kind(fn_name, FnSigKind::SliceI64Reduce)?;
        // SAFETY: `self._jit` owns the executable page for `&self`, `ptr` retains provenance
        // from `NativeJitModule::symbol_ptr`, and `resolve_kind` verified exact SysV64 signature.
        let f: extern "C" fn(*const i64, i64) -> i64 = unsafe { std::mem::transmute(ptr) };
        Ok(f(xs.as_ptr(), xs.len() as i64))
    }

    /// Execute a verified 2-argument `fn(xmm<f64>, xmm<f64>) -> xmm<f64>` inside the sandbox.
    pub fn call_f64_2(&self, fn_name: &str, a0: f64, a1: f64) -> Result<f64> {
        let ptr = self.resolve_kind(fn_name, FnSigKind::F64(2))?;
        // SAFETY: `self._jit` owns the executable page for `&self`, `ptr` retains provenance
        // from `NativeJitModule::symbol_ptr`, and `resolve_kind` verified exact SysV64 XMM arity
        // and `f64` return type.
        let f: extern "C" fn(f64, f64) -> f64 = unsafe { std::mem::transmute(ptr) };
        Ok(f(a0, a1))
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

    /// Execute a verified slice dot-product `fn(ptr<global f64>, ptr<global f64>, gp<i64|u64>) -> f64` inside the sandbox.
    pub fn call_slice_f64_dot(&self, fn_name: &str, a: &[f64], b: &[f64]) -> Result<f64> {
        if a.len() != b.len() {
            return Err(MetalError::EmitError {
                target: "sandbox".into(),
                msg: format!("slice length mismatch: {} != {}", a.len(), b.len()),
            });
        }
        if a.len() > i64::MAX as usize {
            return Err(MetalError::EmitError {
                target: "sandbox".into(),
                msg: format!("slice length {} exceeds i64::MAX", a.len()),
            });
        }
        let ptr = self.resolve_kind(fn_name, FnSigKind::SliceF64Dot)?;
        // SAFETY: `self._jit` owns the executable page for `&self`, `ptr` retains provenance
        // from `NativeJitModule::symbol_ptr`, and `resolve_kind` verified exact SysV64 signature.
        let f: extern "C" fn(*const f64, *const f64, i64) -> f64 = unsafe { std::mem::transmute(ptr) };
        Ok(f(a.as_ptr(), b.as_ptr(), a.len() as i64))
    }

    /// Execute a verified slice map `fn(ptr<global f64>, ptr<global f64>, gp<i64|u64>) -> i64|u64` inside the sandbox.
    pub fn call_slice_f64_map(&self, fn_name: &str, src: &[f64], dst: &mut [f64]) -> Result<i64> {
        if src.len() != dst.len() {
            return Err(MetalError::EmitError {
                target: "sandbox".into(),
                msg: format!("slice length mismatch: {} != {}", src.len(), dst.len()),
            });
        }
        if src.len() > i64::MAX as usize {
            return Err(MetalError::EmitError {
                target: "sandbox".into(),
                msg: format!("slice length {} exceeds i64::MAX", src.len()),
            });
        }
        let ptr = self.resolve_kind(fn_name, FnSigKind::SliceF64Map)?;
        // SAFETY: `self._jit` owns the executable page for `&self`, `ptr` retains provenance
        // from `NativeJitModule::symbol_ptr`, and `resolve_kind` verified exact SysV64 signature.
        let f: extern "C" fn(*const f64, *mut f64, i64) -> i64 = unsafe { std::mem::transmute(ptr) };
        Ok(f(src.as_ptr(), dst.as_mut_ptr(), src.len() as i64))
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

fn classify_kernel(k: &MetalKernel) -> FnSigKind {
    let ret_is_gp_i64 = matches!(
        k.ret_type.strip_secret(),
        MetalType::Scalar(ScalarType::I64 | ScalarType::U64)
    );
    let ret_is_f64 = matches!(k.ret_type.strip_secret(), MetalType::Scalar(ScalarType::F64));

    // All params are GP I64/U64?
    let all_gp_i64 = k.params.iter().all(|p| {
        matches!(
            p.ty.strip_secret(),
            MetalType::Scalar(ScalarType::I64 | ScalarType::U64)
        ) && matches!(p.class, RegClass::Gp)
    });
    if all_gp_i64 && ret_is_gp_i64 {
        return FnSigKind::GpI64(k.params.len());
    }

    // All params are XMM F64?
    let all_xmm_f64 = k.params.iter().all(|p| {
        matches!(p.ty.strip_secret(), MetalType::Scalar(ScalarType::F64))
            && matches!(p.class, RegClass::Xmm)
    });
    if all_xmm_f64 && ret_is_f64 {
        return FnSigKind::F64(k.params.len());
    }

    // Slice patterns: (Ptr(Global, I64), Gp I64|U64) -> I64|U64
    if k.params.len() == 2 {
        let p0 = &k.params[0];
        let p1 = &k.params[1];
        if matches!(
            p0.ty.strip_secret(),
            MetalType::Ptr {
                space: AddrSpace::Global,
                elem: ScalarType::I64,
                ..
            }
        ) && matches!(p0.class, RegClass::Gp)
            && matches!(
                p1.ty.strip_secret(),
                MetalType::Scalar(ScalarType::I64 | ScalarType::U64)
            )
            && matches!(p1.class, RegClass::Gp)
            && ret_is_gp_i64
        {
            return FnSigKind::SliceI64Reduce;
        }
    }

    // Slice patterns: (Ptr(Global, F64), Ptr(Global, F64), Gp I64|U64) -> F64 | I64
    if k.params.len() == 3 {
        let p0 = &k.params[0];
        let p1 = &k.params[1];
        let p2 = &k.params[2];
        let p0_ptr_f64 = matches!(
            p0.ty.strip_secret(),
            MetalType::Ptr {
                space: AddrSpace::Global,
                elem: ScalarType::F64,
                ..
            }
        ) && matches!(p0.class, RegClass::Gp);
        let p1_ptr_f64 = matches!(
            p1.ty.strip_secret(),
            MetalType::Ptr {
                space: AddrSpace::Global,
                elem: ScalarType::F64,
                ..
            }
        ) && matches!(p1.class, RegClass::Gp);
        let p2_gp_i64 = matches!(
            p2.ty.strip_secret(),
            MetalType::Scalar(ScalarType::I64 | ScalarType::U64)
        ) && matches!(p2.class, RegClass::Gp);

        if p0_ptr_f64 && p1_ptr_f64 && p2_gp_i64 {
            if ret_is_f64 {
                return FnSigKind::SliceF64Dot;
            }
            if ret_is_gp_i64 {
                return FnSigKind::SliceF64Map;
            }
        }
    }

    FnSigKind::Other
}

fn extract_gp_sig(k: &MetalKernel) -> FnSigMeta {
    let kind = classify_kernel(k);
    FnSigMeta { kind, fn_ptr: std::ptr::null() }
}

/// Shadow-swap gate for safe promotion of candidate kernels.
pub struct ShadowSwapGate {
    active: VerifiedSandbox,
    candidate: Option<VerifiedSandbox>,
    fn_name: String,
    min_samples: usize,
    verified_samples: usize,
    swapped: bool,
    rolled_back: bool,
    mismatches: usize,
}

impl ShadowSwapGate {
    pub fn new(active: VerifiedSandbox, fn_name: impl Into<String>, min_samples: usize) -> Self {
        Self {
            active,
            candidate: None,
            fn_name: fn_name.into(),
            min_samples,
            verified_samples: 0,
            swapped: false,
            rolled_back: false,
            mismatches: 0,
        }
    }

    pub fn arm_candidate(&mut self, cand: VerifiedSandbox) {
        self.candidate = Some(cand);
        self.verified_samples = 0;
        self.swapped = false;
        self.rolled_back = false;
    }

    pub fn call_i64_3_shadow(&mut self, a0: i64, a1: i64, a2: i64) -> Result<i64> {
        let active_result = self.active.call_i64_3(&self.fn_name, a0, a1, a2)?;

        if let Some(ref cand) = self.candidate {
            match cand.call_i64_3(&self.fn_name, a0, a1, a2) {
                Ok(cand_result) if active_result == cand_result => {
                    self.verified_samples += 1;
                    if self.verified_samples >= self.min_samples && !self.swapped {
                        if let Some(promoted) = self.candidate.take() {
                            self.active = promoted;
                            self.swapped = true;
                        }
                    }
                    Ok(active_result)
                }
                Ok(_) | Err(_) => {
                    // Mismatch or candidate invocation error: roll back immediately and serve active.
                    self.candidate = None;
                    self.rolled_back = true;
                    self.mismatches += 1;
                    Ok(active_result)
                }
            }
        } else {
            Ok(active_result)
        }
    }

    pub fn is_swapped(&self) -> bool {
        self.swapped
    }

    pub fn is_rolled_back(&self) -> bool {
        self.rolled_back
    }

    pub fn verified_samples(&self) -> usize {
        self.verified_samples
    }

    pub fn mismatches(&self) -> usize {
        self.mismatches
    }

    pub fn active_binary_sha256(&self) -> &str {
        &self.active.emission.binary_sha256
    }
}

#[cfg(test)]
mod wave_f2_tests {
    use super::*;
    use crate::ir::{LoopCarry, MemOrder, MemScope, MetalAbi, MetalParam};
    use crate::parse::parse_metal_source;

    #[test]
    fn test_wave_f2_slice_sandbox_and_shadow_swap_gate() {
        // 1. Float 2-arg execution via call_f64_2
        let f64_src = r#"
@metal(target = "x86_64", abi = "sysv64", no_frame = true)
fn add_f64(a: xmm<f64> @reg(xmm0), b: xmm<f64> @reg(xmm1)) -> xmm<f64> {
    let s: xmm<f64> = add(a, b);
    return s;
}
"#;
        let m_f64 = parse_metal_source("add_f64", f64_src).expect("parse f64");
        let sb_f64 = VerifiedSandbox::compile(&m_f64, &SandboxPolicy::default()).expect("compile f64");
        let got_f64 = sb_f64.call_f64_2("add_f64", 1.25, 2.75).expect("call_f64_2");
        assert!((got_f64 - 4.0).abs() < 1e-12);

        // 2. Slice dot product via call_slice_f64_dot + length-mismatch fail-closed
        let mut m_dot = MetalModule::new("slice_dot_test");
        let ptr_f64 = MetalType::Ptr {
            space: AddrSpace::Global,
            elem: ScalarType::F64,
            layout: None,
            residency: None,
            noalias: true,
        };
        m_dot.kernels.push(MetalKernel {
            name: "dot_f64".into(),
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
            params: vec![
                MetalParam { name: "a".into(), ty: ptr_f64.clone(), class: RegClass::Gp, pin: None },
                MetalParam { name: "b".into(), ty: ptr_f64, class: RegClass::Gp, pin: None },
                MetalParam { name: "n".into(), ty: MetalType::Scalar(ScalarType::I64), class: RegClass::Gp, pin: None },
            ],
            ret_type: MetalType::Scalar(ScalarType::F64),
            body: vec![
                MetalNode::new("zero_i", MetalOp::IntConst { value: 0 }).with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Gp),
                MetalNode::new("acc0", MetalOp::FloatConst { value: 0.0 }).with_ty(MetalType::Scalar(ScalarType::F64), RegClass::Xmm),
                MetalNode::new("lp", MetalOp::CountedLoop {
                    iv_id: "i".into(),
                    start: "zero_i".into(),
                    end: "n".into(),
                    step: 1,
                    carries: vec![LoopCarry {
                        phi_id: "acc".into(),
                        init_id: "acc0".into(),
                        next_id: "acc_next".into(),
                        ty: MetalType::Scalar(ScalarType::F64),
                    }],
                    body: vec![
                        MetalNode::new("off", MetalOp::IndexBytes { idx: "i".into(), elem: ScalarType::F64 }).with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Gp),
                        MetalNode::new("av", MetalOp::Load { space: AddrSpace::Global, order: MemOrder::Relaxed, scope: MemScope::Lane, base: "a".into(), byte_off: "off".into(), async_op: false, align_bytes: 8, claim_conflict_free: false }).with_ty(MetalType::Scalar(ScalarType::F64), RegClass::Xmm),
                        MetalNode::new("bv", MetalOp::Load { space: AddrSpace::Global, order: MemOrder::Relaxed, scope: MemScope::Lane, base: "b".into(), byte_off: "off".into(), async_op: false, align_bytes: 8, claim_conflict_free: false }).with_ty(MetalType::Scalar(ScalarType::F64), RegClass::Xmm),
                        MetalNode::new("prod", MetalOp::Mul { lhs: "av".into(), rhs: "bv".into() }).with_ty(MetalType::Scalar(ScalarType::F64), RegClass::Xmm),
                        MetalNode::new("acc_next", MetalOp::Add { lhs: "acc".into(), rhs: "prod".into() }).with_ty(MetalType::Scalar(ScalarType::F64), RegClass::Xmm),
                    ],
                }),
                MetalNode::new("ret", MetalOp::Return { value: Some("acc".into()) }),
            ],
        });
        let sb_dot = VerifiedSandbox::compile(&m_dot, &SandboxPolicy::slice_compute()).expect("compile dot");
        assert!(sb_dot.call_slice_f64_dot("dot_f64", &[1.0, 2.0], &[3.0]).is_err());
        let dot = sb_dot.call_slice_f64_dot("dot_f64", &[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0]).expect("dot");
        assert!((dot - 70.0).abs() < 1e-12);

        // 3. ShadowSwapGate promotion on exact match + immediate rollback on mismatch
        let base_src = r#"
@metal(target = "x86_64", abi = "sysv64", no_frame = false)
fn fma_i64(a: gp<i64> @reg(rdi), b: gp<i64> @reg(rsi), c: gp<i64> @reg(rdx)) -> gp<i64> {
    let p: gp<i64> = mul(a, b);
    let r: gp<i64> = add(p, c);
    return r;
}
"#;
        let fast_src = r#"
@metal(target = "x86_64", abi = "sysv64", no_frame = true)
fn fma_i64(a: gp<i64> @reg(rdi), b: gp<i64> @reg(rsi), c: gp<i64> @reg(rdx)) -> gp<i64> {
    let p: gp<i64> = mul(a, b);
    let r: gp<i64> = add(p, c);
    return r;
}
"#;
        let bad_src = r#"
@metal(target = "x86_64", abi = "sysv64", no_frame = true)
fn fma_i64(a: gp<i64> @reg(rdi), b: gp<i64> @reg(rsi), c: gp<i64> @reg(rdx)) -> gp<i64> {
    let p: gp<i64> = mul(a, b);
    let r: gp<i64> = sub(p, c);
    return r;
}
"#;
        let sb_base = VerifiedSandbox::compile(&parse_metal_source("base", base_src).unwrap(), &SandboxPolicy::default()).unwrap();
        let sb_fast = VerifiedSandbox::compile(&parse_metal_source("fast", fast_src).unwrap(), &SandboxPolicy::default()).unwrap();
        let fast_sha = sb_fast.emission.binary_sha256.clone();
        let sb_bad = VerifiedSandbox::compile(&parse_metal_source("bad", bad_src).unwrap(), &SandboxPolicy::default()).unwrap();

        let mut gate = ShadowSwapGate::new(sb_base, "fma_i64", 4);
        gate.arm_candidate(sb_fast);
        for k in 1..=4 {
            assert_eq!(gate.call_i64_3_shadow(k, 3, 7).unwrap(), k * 3 + 7);
        }
        assert!(gate.is_swapped());
        assert!(!gate.is_rolled_back());
        assert_eq!(gate.active_binary_sha256(), fast_sha);

        gate.arm_candidate(sb_bad);
        assert_eq!(gate.call_i64_3_shadow(2, 5, 11).unwrap(), 21);
        assert!(gate.is_rolled_back());
        assert!(!gate.is_swapped());
        assert_eq!(gate.mismatches(), 1);
        assert_eq!(gate.active_binary_sha256(), fast_sha);
    }
}
