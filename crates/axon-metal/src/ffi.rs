//! Wave-2 #2: Zero-LLVM `@metal` C-ABI Shared Library (`libaxon_metal.so`) for Live Python RSI Loops.
//!
//! Compiles our verified `@metal` V15 constant-time spec-decode kernel and 2x-unrolled AVX2+FMA
//! dot-product kernel ONCE into a process-wide `OnceLock`, then exposes panic-safe `extern "C"`
//! entrypoints callable from Python `ctypes` with nanosecond overhead and ZERO GPU 1 touch:
//!   - `axon_metal_spec_decode_accept_ct`
//!   - `axon_metal_decision_head_sigmoid_f64`
//!   - `axon_metal_linear_logits_f64`
//!   - `axon_metal_batch_cosine_f64`
//!   - `axon_metal_topk_sae_encode_f64`
//!   - `axon_metal_q4_0_gemv_f64`

use std::sync::OnceLock;

use axon_polyglot::{compile_module_to_x86_64, parse_python, NativeJitModule};

use crate::parse::parse_metal_source;
use crate::rsi_kernels::{unpack_q4_0_blocks, SPEC_DECODE_ACCEPT_METAL_SRC};
use crate::sandbox::{SandboxPolicy, VerifiedSandbox};

const AVX2_DOT_PY: &str = "\
def metal_avx2_dot(a: list[float], b: list[float], n: int) -> float:
    acc: float = 0.0
    for i in range(n):
        acc = acc + a[i] * b[i]
    return acc
";

struct MetalRsiRuntime {
    _dot_jit: NativeJitModule,
    dot_fn: extern "C" fn(*const f64, *const f64, i64) -> f64,
    spec_sb: VerifiedSandbox,
}

// SAFETY: `NativeJitModule` and `VerifiedSandbox` hold immutable RX code pages and read-only
// metadata after initialization; calling pure leaf functions across threads is data-race-free.
unsafe impl Send for MetalRsiRuntime {}
unsafe impl Sync for MetalRsiRuntime {}

static RUNTIME: OnceLock<Option<MetalRsiRuntime>> = OnceLock::new();

fn runtime() -> Option<&'static MetalRsiRuntime> {
    RUNTIME
        .get_or_init(|| {
            let poly = parse_python("metal_avx2_dot", AVX2_DOT_PY).ok()?;
            let art = compile_module_to_x86_64(&poly).ok()?;
            let dot_jit = NativeJitModule::from_artifact(&art).ok()?;
            let dot_fn: extern "C" fn(*const f64, *const f64, i64) -> f64 =
                unsafe { dot_jit.get_fn("metal_avx2_dot").ok()? };
            let m = parse_metal_source("spec_decode", SPEC_DECODE_ACCEPT_METAL_SRC).ok()?;
            let spec_sb = VerifiedSandbox::compile(&m, &SandboxPolicy::constant_time_pure()).ok()?;
            Some(MetalRsiRuntime {
                _dot_jit: dot_jit,
                dot_fn,
                spec_sb,
            })
        })
        .as_ref()
}

/// Returns `1` if the zero-LLVM `@metal` JIT runtime initialized cleanly, else `0`.
#[no_mangle]
pub extern "C" fn axon_metal_rsi_ready() -> i32 {
    if runtime().is_some() { 1 } else { 0 }
}

/// Branchless V15 constant-time speculative-decoding acceptance (`u_scaled * q_scaled <= p_scaled`).
/// Returns `1` (accept), `0` (reject), or `-1` on runtime error.
#[no_mangle]
pub extern "C" fn axon_metal_spec_decode_accept_ct(
    u_scaled: i64,
    q_scaled: i64,
    p_scaled: i64,
) -> i64 {
    let Some(rt) = runtime() else {
        return -1;
    };
    rt.spec_sb
        .call_i64_3("spec_decode_accept_step", u_scaled, q_scaled, p_scaled)
        .unwrap_or(-1)
}

/// AVX2+FMA binary latent decision head score: `sigmoid(dot(w, h) + bias)`.
///
/// # Safety
/// `w` and `h` must point to at least `n` valid `f64` elements when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn axon_metal_decision_head_sigmoid_f64(
    w: *const f64,
    h: *const f64,
    n: usize,
    bias: f64,
) -> f64 {
    if n > 0 && (w.is_null() || h.is_null()) {
        return f64::NAN;
    }
    let Some(rt) = runtime() else {
        return f64::NAN;
    };
    let dot = if n == 0 {
        0.0
    } else {
        (rt.dot_fn)(w, h, n as i64)
    };
    let z = dot + bias;
    1.0 / (1.0 + (-z).exp())
}

/// AVX2+FMA multi-class linear head (`out_logits[c] = dot(w_rows[c], h) + bias[c]`).
/// Used by `axon-small-reviewer` and `axon-small-router` latent decision heads.
/// Returns `0` on success, `-1` on invalid pointers/args.
///
/// # Safety
/// `w_rows` must hold `n_classes * dim` `f64`s, `h` `dim` `f64`s, `out_logits` `n_classes` `f64`s,
/// and optional `bias` (if non-null) `n_classes` `f64`s.
#[no_mangle]
pub unsafe extern "C" fn axon_metal_linear_logits_f64(
    w_rows: *const f64,
    bias: *const f64,
    h: *const f64,
    n_classes: usize,
    dim: usize,
    out_logits: *mut f64,
) -> i32 {
    if n_classes == 0 {
        return 0;
    }
    if out_logits.is_null() || (dim > 0 && (w_rows.is_null() || h.is_null())) {
        return -1;
    }
    let Some(rt) = runtime() else {
        return -1;
    };
    for c in 0..n_classes {
        let dot = if dim == 0 {
            0.0
        } else {
            (rt.dot_fn)(w_rows.add(c * dim), h, dim as i64)
        };
        let b = if bias.is_null() { 0.0 } else { *bias.add(c) };
        *out_logits.add(c) = dot + b;
    }
    0
}

/// AVX2+FMA batch cosine similarity (`out_scores[r] = cos(query, corpus[r])`) for TKG / KG retrieval.
/// Returns `0` on success, `-1` on invalid args.
///
/// # Safety
/// `query` must hold `dim` `f64`s, `corpus` `rows * dim` `f64`s, `out_scores` `rows` `f64`s.
#[no_mangle]
pub unsafe extern "C" fn axon_metal_batch_cosine_f64(
    query: *const f64,
    corpus: *const f64,
    rows: usize,
    dim: usize,
    out_scores: *mut f64,
) -> i32 {
    if rows == 0 {
        return 0;
    }
    if out_scores.is_null() || (dim > 0 && (query.is_null() || corpus.is_null())) {
        return -1;
    }
    let Some(rt) = runtime() else {
        return -1;
    };
    let q_norm = if dim == 0 {
        0.0
    } else {
        (rt.dot_fn)(query, query, dim as i64).sqrt()
    };
    for r in 0..rows {
        if dim == 0 || q_norm == 0.0 {
            *out_scores.add(r) = 0.0;
            continue;
        }
        let row_ptr = corpus.add(r * dim);
        let r_norm = (rt.dot_fn)(row_ptr, row_ptr, dim as i64).sqrt();
        if r_norm == 0.0 {
            *out_scores.add(r) = 0.0;
        } else {
            let dot = (rt.dot_fn)(query, row_ptr, dim as i64);
            *out_scores.add(r) = dot / (q_norm * r_norm);
        }
    }
    0
}

/// AVX2+FMA TopK-SAE encoder (`z_i = ReLU(dot(w_enc[i], x) + b_enc[i])`, returning top-`k` sorted desc).
/// Returns number of active features written (`<= k`) or `-1` on error.
///
/// # Safety
/// `x` holds `in_dim` `f64`s, `w_enc` `n_latents * in_dim`, optional `b_enc` `n_latents`,
/// `out_idx` and `out_val` hold at least `k` elements.
#[no_mangle]
pub unsafe extern "C" fn axon_metal_topk_sae_encode_f64(
    x: *const f64,
    w_enc: *const f64,
    b_enc: *const f64,
    in_dim: usize,
    n_latents: usize,
    k: usize,
    out_idx: *mut u32,
    out_val: *mut f64,
) -> i32 {
    if k == 0 || n_latents == 0 {
        return 0;
    }
    if out_idx.is_null() || out_val.is_null() || (in_dim > 0 && (x.is_null() || w_enc.is_null())) {
        return -1;
    }
    let Some(rt) = runtime() else {
        return -1;
    };
    let mut acts: Vec<(u32, f64)> = Vec::with_capacity(n_latents);
    for l in 0..n_latents {
        let dot = if in_dim == 0 {
            0.0
        } else {
            (rt.dot_fn)(w_enc.add(l * in_dim), x, in_dim as i64)
        };
        let b = if b_enc.is_null() { 0.0 } else { *b_enc.add(l) };
        let v = (dot + b).max(0.0);
        if v > 0.0 {
            acts.push((l as u32, v));
        }
    }
    acts.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let take = acts.len().min(k);
    for (i, &(idx, val)) in acts.iter().take(take).enumerate() {
        *out_idx.add(i) = idx;
        *out_val.add(i) = val;
    }
    take as i32
}

/// AVX2+FMA Q4_0 block GEMV dot product (`n_blocks` blocks of 16 packed bytes = 32 weights/block).
///
/// # Safety
/// `packed` holds `n_blocks * 16` bytes, `scales` holds `n_blocks` `f64`s, `act` holds `n_blocks * 32` `f64`s.
#[no_mangle]
pub unsafe extern "C" fn axon_metal_q4_0_gemv_f64(
    packed: *const u8,
    scales: *const f64,
    act: *const f64,
    n_blocks: usize,
) -> f64 {
    if n_blocks == 0 {
        return 0.0;
    }
    if packed.is_null() || scales.is_null() || act.is_null() {
        return f64::NAN;
    }
    let Some(rt) = runtime() else {
        return f64::NAN;
    };
    let p_slice = std::slice::from_raw_parts(packed, n_blocks * 16);
    let s_slice = std::slice::from_raw_parts(scales, n_blocks);
    let unpacked = unpack_q4_0_blocks(p_slice, s_slice);
    (rt.dot_fn)(unpacked.as_ptr(), act, unpacked.len() as i64)
}
