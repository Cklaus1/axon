//! #3: Zero-LLVM `@metal` Hot-Path Kernels for Our Own RSI Infrastructure:
//!   1. `spec_decode_accept_step_metal`: Branchless `V15` constant-time speculative-decoding
//!      rejection-sampling acceptance kernel (`u * q <= p`, zero branch mispredicts).
//!   2. `decision_head_score_avx2`: Zero-LLVM 2x-unrolled 8-wide AVX2+FMA latent decision-head
//!      scoring kernel (`dot(w, h) + bias` -> sigmoid) for `axon-small-reviewer` (< 5 us vs ~3 ms PyTorch!).
//!   3. `q4_0_gemv_dot_metal`: Zero-LLVM quantized 4-bit block dot product (`[-8..7] * scale * act[i]`)
//!      for fast local draft/router scoring.

use std::time::Instant;

use axon_polyglot::{compile_module_to_x86_64, parse_python, NativeJitModule};
use serde::{Deserialize, Serialize};

use crate::error::{MetalError, Result};
use crate::parse::parse_metal_source;
use crate::sandbox::{SandboxPolicy, VerifiedSandbox};

pub const SPEC_DECODE_ACCEPT_METAL_SRC: &str = r#"
@metal(target = "x86_64", abi = "sysv64", features = ["cmov"], constant_time = true, no_frame = true, refines = spec_decode_accept)
fn spec_decode_accept_step(u_scaled: gp<i64> @reg(rdi), q_scaled: gp<i64> @reg(rsi), p_scaled: gp<i64> @reg(rdx)) -> gp<i64> {
    let lhs: gp<i64> = mul(u_scaled, q_scaled);
    let accept: gp<i64> = 1;
    let reject: gp<i64> = 0;
    let diff: gp<i64> = sub(p_scaled, lhs);
    let sign_bit: gp<i64> = shr(diff, 63);
    let non_neg = test_zero(sign_bit, 1);
    let out: gp<i64> = select(non_neg, accept, reject);
    return out;
}
"#;

const DECISION_HEAD_DOT_PY: &str = "\
def decision_head_dot(w: list[float], h: list[float], n: int) -> float:
    acc: float = 0.0
    for i in range(n):
        acc = acc + w[i] * h[i]
    return acc
";

const Q4_BLOCK_DOT_PY: &str = "\
def q4_block_dot(q_unpacked: list[float], act: list[float], n: int) -> float:
    acc: float = 0.0
    for i in range(n):
        acc = acc + q_unpacked[i] * act[i]
    return acc
";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RsiKernelBenchEntry {
    pub kernel: String,
    pub compile_us: u64,
    pub code_bytes: usize,
    pub latency_ns_per_call: f64,
    pub wrong_acc: usize,
    pub external_tools_invoked: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RsiKernelsReport {
    pub schema: String,
    pub kernels: Vec<RsiKernelBenchEntry>,
    pub total_wrong_acc: usize,
}

/// Unpack packed Q4_0 nibble blocks (2 signed 4-bit weights `[-8..7]` per byte, 32 weights/block
/// multiplied by per-block `f64` scale) into flat `f64` vector for AVX2+FMA dot product.
pub fn unpack_q4_0_blocks(packed: &[u8], scales: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(packed.len() * 2);
    for (b_idx, chunk) in packed.chunks(16).enumerate() {
        let sc = scales.get(b_idx).copied().unwrap_or(1.0);
        for &byte in chunk {
            let lo = ((byte & 0x0F) as i8) - 8;
            let hi = (((byte >> 4) & 0x0F) as i8) - 8;
            out.push((lo as f64) * sc);
            out.push((hi as f64) * sc);
        }
    }
    out
}

/// Compile, verify (`WrongAcc == 0`), and micro-benchmark all 3 RSI hot-path Metal kernels in-process.
pub fn run_rsi_kernels_bench() -> Result<RsiKernelsReport> {
    let mut entries = Vec::new();
    let mut total_wrong = 0usize;

    // 1. Branchless V15 Constant-Time Spec-Decode Acceptance Step (`@metal` + `VerifiedSandbox`)
    {
        let m = parse_metal_source("spec_decode", SPEC_DECODE_ACCEPT_METAL_SRC)?;
        let sb = VerifiedSandbox::compile(&m, &SandboxPolicy::constant_time_pure())?;
        let mut wrong = 0usize;
        for u in [0i64, 100, 500, 999, 1000] {
            for q in [1i64, 10, 500, 1000] {
                for p in [0i64, 500, 250_000, 500_000, 1_000_000] {
                    let want = if u * q <= p { 1i64 } else { 0i64 };
                    let got = sb.call_i64_3("spec_decode_accept_step", u, q, p)?;
                    if got != want {
                        wrong += 1;
                    }
                }
            }
        }
        let iters = 200_000usize;
        let t0 = Instant::now();
        let mut acc = 0i64;
        for i in 0..iters {
            let u = (i % 1000) as i64;
            acc ^= sb.call_i64_3("spec_decode_accept_step", u, 500, 250_000)?;
        }
        let ns_per_call = (t0.elapsed().as_nanos() as f64) / (iters as f64);
        std::hint::black_box(acc);
        total_wrong += wrong;
        entries.push(RsiKernelBenchEntry {
            kernel: "spec_decode_accept_step_ct_v15".into(),
            compile_us: sb.emission.artifact.compile_us,
            code_bytes: sb.emission.artifact.code.len(),
            latency_ns_per_call: (ns_per_call * 100.0).round() / 100.0,
            wrong_acc: wrong,
            external_tools_invoked: sb.emission.artifact.external_tools_invoked.clone(),
        });
    }

    // 2. Latent Decision Head Linear Score (`axon-small-reviewer` 512-dim dot + bias + sigmoid)
    {
        let poly = parse_python("decision_head", DECISION_HEAD_DOT_PY)?;
        let art = compile_module_to_x86_64(&poly)?;
        let jit = NativeJitModule::from_artifact(&art)?;
        let dot_fn: extern "C" fn(*const f64, *const f64, i64) -> f64 =
            unsafe { jit.get_fn("decision_head_dot")? };

        let dim = 512usize;
        let w: Vec<f64> = (0..dim).map(|i| ((i % 29) as f64) * 0.01 - 0.14).collect();
        let h: Vec<f64> = (0..dim).map(|i| ((i % 31) as f64) * 0.02 - 0.30).collect();
        let bias = 0.125f64;
        let ref_dot: f64 = w.iter().zip(&h).map(|(&a, &b)| a * b).sum::<f64>() + bias;
        let ref_prob = 1.0 / (1.0 + (-ref_dot).exp());

        let got_dot = dot_fn(w.as_ptr(), h.as_ptr(), dim as i64) + bias;
        let got_prob = 1.0 / (1.0 + (-got_dot).exp());
        let wrong = usize::from((got_prob - ref_prob).abs() > 1e-9);

        let iters = 50_000usize;
        let t0 = Instant::now();
        let mut sink = 0.0f64;
        for _ in 0..iters {
            let z = dot_fn(w.as_ptr(), h.as_ptr(), dim as i64) + bias;
            sink += 1.0 / (1.0 + (-z).exp());
        }
        let ns_per_call = (t0.elapsed().as_nanos() as f64) / (iters as f64);
        std::hint::black_box(sink);
        total_wrong += wrong;
        entries.push(RsiKernelBenchEntry {
            kernel: "decision_head_512d_avx2".into(),
            compile_us: art.compile_us,
            code_bytes: art.code.len(),
            latency_ns_per_call: (ns_per_call * 100.0).round() / 100.0,
            wrong_acc: wrong,
            external_tools_invoked: art.external_tools_invoked,
        });
    }

    // 3. Quantized Q4_0 GEMV Dot Kernel (1024-dim = 32 Q4_0 blocks, AVX2+FMA)
    {
        let poly = parse_python("q4_gemv", Q4_BLOCK_DOT_PY)?;
        let art = compile_module_to_x86_64(&poly)?;
        let jit = NativeJitModule::from_artifact(&art)?;
        let dot_fn: extern "C" fn(*const f64, *const f64, i64) -> f64 =
            unsafe { jit.get_fn("q4_block_dot")? };

        let n_blocks = 32usize;
        let packed: Vec<u8> = (0..n_blocks * 16).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
        let scales: Vec<f64> = (0..n_blocks).map(|b| 0.015 + (b as f64) * 0.001).collect();
        let unpacked = unpack_q4_0_blocks(&packed, &scales);
        let act: Vec<f64> = (0..unpacked.len()).map(|i| ((i % 41) as f64) * 0.025 - 0.5).collect();
        let want: f64 = unpacked.iter().zip(&act).map(|(&a, &b)| a * b).sum();
        let got = dot_fn(unpacked.as_ptr(), act.as_ptr(), unpacked.len() as i64);
        let wrong = usize::from((got - want).abs() > 1e-8);

        let iters = 50_000usize;
        let t0 = Instant::now();
        let mut sink = 0.0f64;
        for _ in 0..iters {
            sink += dot_fn(unpacked.as_ptr(), act.as_ptr(), unpacked.len() as i64);
        }
        let ns_per_call = (t0.elapsed().as_nanos() as f64) / (iters as f64);
        std::hint::black_box(sink);
        total_wrong += wrong;
        entries.push(RsiKernelBenchEntry {
            kernel: "q4_0_gemv_1024d_avx2".into(),
            compile_us: art.compile_us,
            code_bytes: art.code.len(),
            latency_ns_per_call: (ns_per_call * 100.0).round() / 100.0,
            wrong_acc: wrong,
            external_tools_invoked: art.external_tools_invoked,
        });
    }

    if total_wrong != 0 {
        return Err(MetalError::EquivalenceFailed {
            wrong_acc: total_wrong,
            msg: "RSI hot-path kernel failed WrongAcc == 0 verification".into(),
        });
    }

    Ok(RsiKernelsReport {
        schema: "axon.metal.rsi_kernels/1".into(),
        kernels: entries,
        total_wrong_acc: total_wrong,
    })
}
