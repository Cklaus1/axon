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
use crate::unified_abi::AxonVal;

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

#[inline]
unsafe fn dot_f32_unrolled(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;
    while i + 4 <= n {
        s0 += (*a.add(i)) * (*b.add(i));
        s1 += (*a.add(i + 1)) * (*b.add(i + 1));
        s2 += (*a.add(i + 2)) * (*b.add(i + 2));
        s3 += (*a.add(i + 3)) * (*b.add(i + 3));
        i += 4;
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    while i < n {
        acc += (*a.add(i)) * (*b.add(i));
        i += 1;
    }
    acc
}

/// Zero-copy `f32` multi-class linear head (`out_logits[c] = dot(w_rows[c], h) + bias[c]`).
///
/// # Safety
/// Caller must pass valid contiguous buffers matching `(n_classes, dim)`.
#[no_mangle]
pub unsafe extern "C" fn axon_metal_linear_logits_f32(
    w_rows: *const f32,
    bias: *const f32,
    h: *const f32,
    n_classes: usize,
    dim: usize,
    out_logits: *mut f32,
) -> i32 {
    if n_classes == 0 {
        return 0;
    }
    if out_logits.is_null() || (dim > 0 && (w_rows.is_null() || h.is_null())) {
        return -1;
    }
    for c in 0..n_classes {
        let dot = if dim == 0 {
            0.0f32
        } else {
            dot_f32_unrolled(w_rows.add(c * dim), h, dim)
        };
        let b = if bias.is_null() { 0.0f32 } else { *bias.add(c) };
        *out_logits.add(c) = dot + b;
    }
    0
}

/// Zero-copy `f32` batch cosine similarity for NumPy/TKG embedding arrays (`rows x dim`).
///
/// # Safety
/// Caller must pass valid contiguous `f32` buffers matching `(rows, dim)`.
#[no_mangle]
pub unsafe extern "C" fn axon_metal_batch_cosine_f32(
    query: *const f32,
    corpus: *const f32,
    rows: usize,
    dim: usize,
    out_scores: *mut f32,
) -> i32 {
    if rows == 0 {
        return 0;
    }
    if out_scores.is_null() || (dim > 0 && (query.is_null() || corpus.is_null())) {
        return -1;
    }
    let q_norm = if dim == 0 {
        0.0f32
    } else {
        dot_f32_unrolled(query, query, dim).sqrt()
    };
    for r in 0..rows {
        if dim == 0 || q_norm == 0.0 {
            *out_scores.add(r) = 0.0;
            continue;
        }
        let row_ptr = corpus.add(r * dim);
        let r_norm = dot_f32_unrolled(row_ptr, row_ptr, dim).sqrt();
        if r_norm == 0.0 {
            *out_scores.add(r) = 0.0;
        } else {
            let dot = dot_f32_unrolled(query, row_ptr, dim);
            *out_scores.add(r) = dot / (q_norm * r_norm);
        }
    }
    0
}

/// Zero-copy `f32` TopK-SAE encoder (`pre_l = dot(w_enc[l], x) + b_enc[l]`, returning exact top-`k`
/// indices and values, optionally shifting non-positive top-k rows by `-min + 1e-5` when `positive_shift != 0`
/// to match `CanonicalTopKSAE.encode_sparse` bit-for-bit!).
///
/// # Safety
/// Caller must pass valid contiguous buffers matching `(in_dim, n_latents, k)`.
#[no_mangle]
pub unsafe extern "C" fn axon_metal_topk_sae_encode_f32(
    x: *const f32,
    w_enc: *const f32,
    b_enc: *const f32,
    in_dim: usize,
    n_latents: usize,
    k: usize,
    positive_shift: i32,
    out_idx: *mut u32,
    out_val: *mut f32,
) -> i32 {
    if k == 0 || n_latents == 0 {
        return 0;
    }
    if out_idx.is_null() || out_val.is_null() || (in_dim > 0 && (x.is_null() || w_enc.is_null())) {
        return -1;
    }
    let mut acts: Vec<(u32, f32)> = Vec::with_capacity(n_latents);
    for l in 0..n_latents {
        let dot = if in_dim == 0 {
            0.0f32
        } else {
            dot_f32_unrolled(w_enc.add(l * in_dim), x, in_dim)
        };
        let b = if b_enc.is_null() { 0.0f32 } else { *b_enc.add(l) };
        let v = dot + b;
        if positive_shift != 0 || v > 0.0 {
            acts.push((l as u32, v));
        }
    }
    let take = acts.len().min(k);
    if take == 0 {
        return 0;
    }
    acts.select_nth_unstable_by(take - 1, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let top = &mut acts[..take];
    top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let min_sel = top.iter().map(|t| t.1).fold(f32::INFINITY, f32::min);
    let need_shift = positive_shift != 0 && min_sel <= 0.0f32;
    for (i, &(idx, val)) in top.iter().enumerate() {
        *out_idx.add(i) = idx;
        *out_val.add(i) = if need_shift { val - min_sel + 1e-5f32 } else { val };
    }
    take as i32
}

// ---------------------------------------------------------------------------
// Small-model native inference C-ABI surface (thin re-exports; see
// `smallmodel_infer` for the engine itself).
// ---------------------------------------------------------------------------

/// Returns `1` when the native zero-PyTorch small-model engine is ready.
#[no_mangle]
pub extern "C" fn axon_metal_smallmodel_ready() -> i32 {
    crate::smallmodel_infer::smallmodel_ready()
}

/// Clears the process-wide served-model cache. Returns `0`.
#[no_mangle]
pub extern "C" fn axon_metal_smallmodel_clear_cache() -> i32 {
    crate::smallmodel_infer::smallmodel_clear_cache()
}

/// Classify `text_bytes` with the served model in `model_dir`.
///
/// `out_probs` receives the model's `num_decision_classes` probabilities; `out_n_classes`
/// receives the class count. `max_classes` must be >= the class count.
/// Returns `0` (E_OK) on success or a negative `E_*` code on failure.
///
/// # Safety
/// `model_dir` and `text_bytes` must point to `model_dir_len` / `text_len` valid bytes;
/// `out_probs` must point to `max_classes` writable floats; `out_n_classes` must be writable.
#[no_mangle]
pub unsafe extern "C" fn axon_metal_smallmodel_classify_bytes(
    model_dir: *const u8,
    model_dir_len: usize,
    text_bytes: *const u8,
    text_len: usize,
    max_tokens: usize,
    out_probs: *mut f32,
    max_classes: usize,
    out_n_classes: *mut usize,
) -> i32 {
    use crate::smallmodel_infer::err;
    if model_dir.is_null()
        || model_dir_len == 0
        || (text_bytes.is_null() && text_len > 0)
        || out_probs.is_null()
        || out_n_classes.is_null()
        || max_classes == 0
    {
        return err::E_ARGS;
    }
    let dir_bytes = std::slice::from_raw_parts(model_dir, model_dir_len);
    let dir_str = match std::str::from_utf8(dir_bytes) {
        Ok(s) => s,
        Err(_) => return err::E_ARGS,
    };
    let text = if text_len == 0 {
        &[][..]
    } else {
        std::slice::from_raw_parts(text_bytes, text_len)
    };
    let mut probs_buf = vec![0.0f32; max_classes];
    let mut n_classes = 0usize;
    let code = crate::smallmodel_infer::smallmodel_classify_bytes(
        dir_str,
        text,
        max_tokens,
        &mut probs_buf,
        &mut n_classes,
    );
    if code == err::E_OK {
        let p = std::slice::from_raw_parts_mut(out_probs, n_classes);
        p.copy_from_slice(&probs_buf[..n_classes]);
        *out_n_classes = n_classes;
    }
    code
}

// ---------------------------------------------------------------------------
// OmniWorld batched hot-loop kernels (see `world_kernels` for the engine).
// Runtime-dispatched AVX-512F / AVX2+FMA `f32` paths with an exact scalar
// fallback; strict null-pointer and length-overflow checks on every pointer.
// ---------------------------------------------------------------------------

/// Batched RK4 damped-pendulum worlds. Returns `0` on success, `-1` on invalid args.
///
/// # Safety
/// `theta`/`omega`/`torque` must point to `n` valid `f32` elements each (or be null when `n == 0`).
#[no_mangle]
pub unsafe extern "C" fn axon_metal_world_rk4_pendulum_batch_f32(
    theta: *mut f32,
    omega: *mut f32,
    torque: *const f32,
    n: usize,
    g: f32,
    m: f32,
    l: f32,
    b: f32,
    dt: f32,
    steps: usize,
) -> i32 {
    if n == 0 {
        return 0;
    }
    if theta.is_null() || omega.is_null() || torque.is_null() || n > (isize::MAX as usize) / std::mem::size_of::<f32>() {
        return -1;
    }
    let theta = std::slice::from_raw_parts_mut(theta, n);
    let omega = std::slice::from_raw_parts_mut(omega, n);
    let torque = std::slice::from_raw_parts(torque, n);
    crate::world_kernels::rk4_pendulum_batch_f32(theta, omega, torque, g, m, l, b, dt, steps)
}

/// Batched 3D FABRIK IK chains. Returns `0` on success, `-1` on invalid args.
///
/// # Safety
/// `joints_xyz` holds `n_chains * n_joints * 3` `f32`s, `bone_lengths` `n_chains * (n_joints - 1)`
/// `f32`s, `targets_xyz` `n_chains * 3` `f32`s; all pointers valid (or null when the count is 0).
#[no_mangle]
pub unsafe extern "C" fn axon_metal_world_fabrik_batch_f32(
    joints_xyz: *mut f32,
    bone_lengths: *const f32,
    targets_xyz: *const f32,
    n_chains: usize,
    n_joints: usize,
    max_iters: usize,
    tol: f32,
) -> i32 {
    if n_chains == 0 {
        return 0;
    }
    if joints_xyz.is_null() || bone_lengths.is_null() || targets_xyz.is_null() {
        return -1;
    }
    // Overflow-checked length derivation mirrors `fabrik_batch_f32`'s own checks.
    let Some(nj3) = n_joints.checked_mul(3) else {
        return -1;
    };
    let Some(nb) = n_joints.checked_sub(1) else {
        return -1;
    };
    let Some(need_joints) = n_chains.checked_mul(nj3) else {
        return -1;
    };
    let Some(need_bl) = n_chains.checked_mul(nb) else {
        return -1;
    };
    let Some(need_tgt) = n_chains.checked_mul(3) else {
        return -1;
    };
    let max_elems = (isize::MAX as usize) / std::mem::size_of::<f32>();
    if need_joints > max_elems || need_bl > max_elems || need_tgt > max_elems || n_joints < 2 {
        return -1;
    }
    let joints = std::slice::from_raw_parts_mut(joints_xyz, need_joints);
    let bone_lengths = std::slice::from_raw_parts(bone_lengths, need_bl);
    let targets = std::slice::from_raw_parts(targets_xyz, need_tgt);
    crate::world_kernels::fabrik_batch_f32(joints, bone_lengths, targets, n_chains, n_joints, max_iters, tol)
}

/// Batched 2D Gaussian (EWA) splat alpha. Returns `0` on success, `-1` on invalid args.
///
/// # Safety
/// Every pointer must reference `n` valid `f32` elements (or be null when `n == 0`).
#[no_mangle]
pub unsafe extern "C" fn axon_metal_world_ewa_splat_batch_f32(
    dx: *const f32,
    dy: *const f32,
    inv00: *const f32,
    inv01: *const f32,
    inv11: *const f32,
    opacity: *const f32,
    out_alpha: *mut f32,
    n: usize,
) -> i32 {
    if n == 0 {
        return 0;
    }
    if dx.is_null() || dy.is_null() || inv00.is_null() || inv01.is_null() || inv11.is_null() || opacity.is_null() || out_alpha.is_null() || n > (isize::MAX as usize) / std::mem::size_of::<f32>() {
        return -1;
    }
    let dx = std::slice::from_raw_parts(dx, n);
    let dy = std::slice::from_raw_parts(dy, n);
    let inv00 = std::slice::from_raw_parts(inv00, n);
    let inv01 = std::slice::from_raw_parts(inv01, n);
    let inv11 = std::slice::from_raw_parts(inv11, n);
    let opacity = std::slice::from_raw_parts(opacity, n);
    let out_alpha = std::slice::from_raw_parts_mut(out_alpha, n);
    crate::world_kernels::ewa_splat_batch_f32(dx, dy, inv00, inv01, inv11, opacity, out_alpha)
}

// ---------------------------------------------------------------------------
// Perf Engine #8 — Zero-Copy Unified Value ABI FFI entrypoints.
//
// `AxonVal` is `#[repr(transparent)]` over `u64`, so raw `u64` buffers handed in by
// the VM/JIT/native callers are reinterpreted as `AxonVal` slices with ZERO copy or
// marshaling. All entrypoints are panic-safe (catch_unwind) and fail closed.
// ---------------------------------------------------------------------------

/// Box an `f64` into the unified 64-bit value word. Returns the raw word (NaNs are
/// canonicalized), so C callers can treat the result as an opaque `uint64_t`.
#[no_mangle]
pub extern "C" fn axon_val_from_f64(v: f64) -> u64 {
    let r = std::panic::catch_unwind(|| AxonVal::from_f64(v).0);
    r.unwrap_or_else(|_| AxonVal::from_f64(f64::NAN).0)
}

/// Box a signed i48 into the unified word. Returns the raw word, or `u64::MAX`
/// (which is itself a canonical NaN, never a valid variant tag) on out-of-range input.
#[no_mangle]
pub extern "C" fn axon_val_from_i48(v: i64) -> u64 {
    let r = std::panic::catch_unwind(|| match AxonVal::from_i48(v) {
        Some(x) => x.0,
        None => u64::MAX,
    });
    r.unwrap_or(u64::MAX)
}

// ---------------------------------------------------------------------------
// Zero-copy `f32` SIMD engram & compressed-block kernels (Wave 11).
// ---------------------------------------------------------------------------

/// Panic-safe `extern "C"` n-gram (order-3) multi-head hashed embedding gather kernel:
/// `out[(b*seq+t)*n*h*d + ...] = 0.5 * (table2[off+h2][d] + table3[off+h3][d])`.
/// Fail-closed (`-1`) on null pointers (when output size > 0), invalid primes (<= 0),
/// or arithmetic overflow.
///
/// # Safety
/// `ids`, `table2`, `table3`, `head_offsets`, `primes` must be valid (or null when `batch * seq_len * n_heads * d_head == 0`),
/// and `out` must point to `batch * seq_len * n_heads * d_head` writable `f32` elements.
#[no_mangle]
pub unsafe extern "C" fn axon_metal_engram_ngram_gather_f32(
    ids: *const i64,
    batch: usize,
    seq_len: usize,
    table2: *const f32,
    table3: *const f32,
    head_offsets: *const usize,
    primes: *const i64,
    n_heads: usize,
    d_head: usize,
    out: *mut f32,
) -> i32 {
    let Some(ids_elems) = batch.checked_mul(seq_len) else {
        return -1;
    };
    let out_elems = match ids_elems
        .checked_mul(n_heads)
        .and_then(|v| v.checked_mul(d_head))
    {
        Some(v) => v,
        None => return -1,
    };
    if out_elems == 0 {
        return 0;
    }
    let max_f32 = (isize::MAX as usize) / std::mem::size_of::<f32>();
    let max_i64 = (isize::MAX as usize) / std::mem::size_of::<i64>();
    if out_elems > max_f32 || ids_elems > max_i64 || n_heads > max_i64 {
        return -1;
    }
    if ids.is_null()
        || table2.is_null()
        || table3.is_null()
        || head_offsets.is_null()
        || primes.is_null()
        || out.is_null()
    {
        return -1;
    }

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(), ()> {
        const HASH_MULT_A: i64 = 1315423911;
        const HASH_MULT_B: i64 = 2654435761;
        const HASH_MULT_C: i64 = 2246822519;

        let ids_slice = std::slice::from_raw_parts(ids, ids_elems);
        let offs_slice = std::slice::from_raw_parts(head_offsets, n_heads);
        let primes_slice = std::slice::from_raw_parts(primes, n_heads);
        let out_slice = std::slice::from_raw_parts_mut(out, out_elems);

        for h in 0..n_heads {
            let p_i64 = primes_slice[h];
            if p_i64 <= 0 {
                return Err(());
            }
            let h_i64 = i64::try_from(h).map_err(|_| ())?;
            let s2 = h_i64.wrapping_add(1).wrapping_mul(97);
            let s3 = h_i64.wrapping_add(1).wrapping_mul(193);
            let off = offs_slice[h];
            let max_off_p = off.checked_add(p_i64 as usize).ok_or(())?;
            let t_len = max_off_p.checked_mul(d_head).ok_or(())?;
            if t_len > max_f32 {
                return Err(());
            }
            let table2_slice = std::slice::from_raw_parts(table2, t_len);
            let table3_slice = std::slice::from_raw_parts(table3, t_len);
            let ma2 = HASH_MULT_A.wrapping_add(s2);
            let mb2 = HASH_MULT_B.wrapping_add(s2);
            let ma3 = HASH_MULT_A.wrapping_add(s3);
            let mb3 = HASH_MULT_B.wrapping_add(s3);
            let mc3 = HASH_MULT_C.wrapping_add(s3);
            for b in 0..batch {
                for t in 0..seq_len {
                    let row_tok = b * seq_len + t;
                    let cur = ids_slice[row_tok];
                    let prev1 = if t >= 1 { ids_slice[row_tok - 1] } else { 0 };
                    let prev2 = if t >= 2 { ids_slice[row_tok - 2] } else { 0 };

                    let h2 = (prev1.wrapping_mul(ma2) ^ cur.wrapping_mul(mb2)).rem_euclid(p_i64) as usize;
                    let h3 = (prev2.wrapping_mul(ma3)
                        ^ prev1.wrapping_mul(mb3)
                        ^ cur.wrapping_mul(mc3))
                    .rem_euclid(p_i64) as usize;

                    let out_idx = row_tok * n_heads * d_head + h * d_head;
                    let base2 = (off + h2) * d_head;
                    let base3 = (off + h3) * d_head;
                    for d in 0..d_head {
                        out_slice[out_idx + d] =
                            0.5 * (table2_slice[base2 + d] + table3_slice[base3 + d]);
                    }
                }
            }
        }
        Ok(())
    }));
    match result {
        Ok(Ok(())) => 0,
        _ => -1,
    }
}

/// Panic-safe, zero-allocation `extern "C"` 4x gated block-compression pooling kernel
/// (Hy4.1 `compressed_indexer` + Ling-3.3 `wk_gate`/`intra_group_ape`).
/// For each `(b, blk)`, computes:
///   `out_k_blk[b, blk, d] = sum_{j: pos<T} ((tok_k[b, pos, d] + intra_ape[j, d]) * tok_g[b, pos]) / max(1e-6, sum_g)`.
/// Fail-closed (`-1`) on null pointers, `block_size == 0`, or size overflow.
///
/// # Safety
/// `tok_k` (`[batch, seq_len, d_idx]`), `tok_g` (`[batch, seq_len]`), `intra_ape` (`[block_size, d_idx]`),
/// and `out_k_blk` (`[batch, nb, d_idx]`) must be valid contiguous `f32` buffers.
#[no_mangle]
pub unsafe extern "C" fn axon_metal_compressed_block_pool_f32(
    tok_k: *const f32,
    tok_g: *const f32,
    intra_ape: *const f32,
    batch: usize,
    seq_len: usize,
    d_idx: usize,
    block_size: usize,
    out_k_blk: *mut f32,
) -> i32 {
    if block_size == 0 {
        return -1;
    }
    if batch == 0 || seq_len == 0 || d_idx == 0 {
        return 0;
    }
    let Some(nb) = seq_len.checked_add(block_size - 1).map(|v| v / block_size) else {
        return -1;
    };
    let Some(num_elems) = batch.checked_mul(nb).and_then(|v| v.checked_mul(d_idx)) else {
        return -1;
    };
    let Some(k_elems) = batch.checked_mul(seq_len).and_then(|v| v.checked_mul(d_idx)) else {
        return -1;
    };
    let Some(g_elems) = batch.checked_mul(seq_len) else {
        return -1;
    };
    let Some(ape_elems) = block_size.checked_mul(d_idx) else {
        return -1;
    };
    let max_f32 = (isize::MAX as usize) / std::mem::size_of::<f32>();
    if num_elems > max_f32 || k_elems > max_f32 || g_elems > max_f32 || ape_elems > max_f32 {
        return -1;
    }
    if tok_k.is_null() || tok_g.is_null() || intra_ape.is_null() || out_k_blk.is_null() {
        return -1;
    }

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(), ()> {
        let k_slice = std::slice::from_raw_parts(tok_k, k_elems);
        let g_slice = std::slice::from_raw_parts(tok_g, g_elems);
        let ape_slice = std::slice::from_raw_parts(intra_ape, ape_elems);
        let out_slice = std::slice::from_raw_parts_mut(out_k_blk, num_elems);

        for b in 0..batch {
            for blk in 0..nb {
                let base = (b * nb + blk) * d_idx;
                let dst = &mut out_slice[base..base + d_idx];
                dst.fill(0.0f32);
                let mut g_sum = 0.0f32;
                for j in 0..block_size {
                    let pos = blk * block_size + j;
                    if pos >= seq_len {
                        continue; // right padding contributes 0
                    }
                    let g = g_slice[b * seq_len + pos];
                    g_sum += g;
                    let k_off = (b * seq_len + pos) * d_idx;
                    let ape_off = j * d_idx;
                    for d in 0..d_idx {
                        dst[d] += (k_slice[k_off + d] + ape_slice[ape_off + d]) * g;
                    }
                }
                let denom = if g_sum.is_finite() && g_sum > 1e-6 {
                    g_sum
                } else {
                    1e-6
                };
                let inv_denom = 1.0f32 / denom;
                for v in dst.iter_mut() {
                    *v *= inv_denom;
                }
            }
        }
        Ok(())
    }));
    match result {
        Ok(Ok(())) => 0,
        _ => -1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_engram_ngram_gather_f32() {
        // 1 batch, 2 seq, 1 head, d_head = 2
        let ids: [i64; 2] = [10, 20];
        let primes: [i64; 1] = [160];
        let head_offsets: [usize; 1] = [0];
        let table2: Vec<f32> = vec![0.1; 320];
        let table3: Vec<f32> = vec![0.3; 320];

        let mut out: Vec<f32> = vec![0.0; 1 * 2 * 1 * 2];
        let rc = unsafe {
            axon_metal_engram_ngram_gather_f32(
                ids.as_ptr(),
                1,
                2,
                table2.as_ptr(),
                table3.as_ptr(),
                head_offsets.as_ptr(),
                primes.as_ptr(),
                1,
                2,
                out.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        for v in &out {
            assert!((v - 0.2).abs() < 1e-6, "got {v}");
        }

        // Fail closed: null out
        let rc = unsafe {
            axon_metal_engram_ngram_gather_f32(
                ids.as_ptr(),
                1,
                2,
                table2.as_ptr(),
                table3.as_ptr(),
                head_offsets.as_ptr(),
                primes.as_ptr(),
                1,
                2,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(rc, -1);

        // Fail closed: invalid prime (0)
        let bad_primes = [0i64];
        let rc = unsafe {
            axon_metal_engram_ngram_gather_f32(
                ids.as_ptr(),
                1,
                2,
                table2.as_ptr(),
                table3.as_ptr(),
                head_offsets.as_ptr(),
                bad_primes.as_ptr(),
                1,
                2,
                out.as_mut_ptr(),
            )
        };
        assert_eq!(rc, -1);

        // Zero-element call with null pointers must safely return 0 (no UB)
        let rc = unsafe {
            axon_metal_engram_ngram_gather_f32(
                std::ptr::null(),
                1,
                2,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                1,
                0,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(rc, 0);
    }

    #[test]
    fn test_compressed_block_pool_f32() {
        // 1 batch, 3 seq (tests right padding!), d_idx = 2, block_size = 2 -> nb = 2
        let tok_k: Vec<f32> = vec![1.0, 0.0, 0.5, 2.0, 3.0, 4.0];
        let tok_g: Vec<f32> = vec![0.2, 0.8, 0.5];
        let intra_ape: Vec<f32> = vec![0.1, 0.0, 0.2, 0.0];
        let mut out: Vec<f32> = vec![0.0; 1 * 2 * 2];

        let rc = unsafe {
            axon_metal_compressed_block_pool_f32(
                tok_k.as_ptr(),
                tok_g.as_ptr(),
                intra_ape.as_ptr(),
                1,
                3,
                2,
                2,
                out.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        // Block 0: (([1.0, 0.0]+[0.1, 0.0])*0.2 + ([0.5, 2.0]+[0.2, 0.0])*0.8) / 1.0 = [0.78, 1.60]
        assert!((out[0] - 0.78).abs() < 1e-5, "got {}", out[0]);
        assert!((out[1] - 1.60).abs() < 1e-5, "got {}", out[1]);
        // Block 1 (pos=2 only, pos=3 padded with g=0): ([3.0, 4.0]+[0.1, 0.0])*0.5 / 0.5 = [3.1, 4.0]
        assert!((out[2] - 3.1).abs() < 1e-5, "got {}", out[2]);
        assert!((out[3] - 4.0).abs() < 1e-5, "got {}", out[3]);

        // Fail closed: block_size == 0
        let rc = unsafe {
            axon_metal_compressed_block_pool_f32(
                tok_k.as_ptr(),
                tok_g.as_ptr(),
                intra_ape.as_ptr(),
                1,
                3,
                2,
                0,
                out.as_mut_ptr(),
            )
        };
        assert_eq!(rc, -1);

        // Fail closed: null pointer
        let rc = unsafe {
            axon_metal_compressed_block_pool_f32(
                std::ptr::null(),
                tok_g.as_ptr(),
                intra_ape.as_ptr(),
                1,
                3,
                2,
                2,
                out.as_mut_ptr(),
            )
        };
        assert_eq!(rc, -1);

        // Zero-element call with null pointers must safely return 0 (no UB)
        let rc = unsafe {
            axon_metal_engram_ngram_gather_f32(
                std::ptr::null(),
                1,
                2,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                1,
                0,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(rc, 0);
    }
}

/// Zero-allocation unified numeric add: `a + b` as raw words. The result is the raw
/// word; `u64::MAX` signals overflow / non-numeric operands (fail closed).
#[no_mangle]
pub extern "C" fn axon_val_add_numeric(a: u64, b: u64) -> u64 {
    let r = std::panic::catch_unwind(|| match AxonVal(a).add_numeric(AxonVal(b)) {
        Some(x) => x.0,
        None => u64::MAX,
    });
    r.unwrap_or(u64::MAX)
}

/// Zero-copy dot product over two raw `u64` buffers reinterpreted as `AxonVal`
/// slices — no copy, no marshaling. Returns the dot product, or `f64::NAN` when the
/// inputs are invalid or any element is non-numeric.
///
/// # Safety
/// `a` and `b` must each point to at least `n` valid `u64` elements when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn axon_val_dot_zero_copy(a: *const u64, b: *const u64, n: usize) -> f64 {
    let r = std::panic::catch_unwind(|| {
        if n == 0 {
            return 0.0;
        }
        if n > (isize::MAX as usize) / std::mem::size_of::<AxonVal>() {
            return f64::NAN;
        }
        if a.is_null() || b.is_null() {
            return f64::NAN;
        }
        // Zero copy: AxonVal is repr(transparent) u64, same size/align — a u64 slice
        // reinterpreted as &[AxonVal] aliases the caller's buffer verbatim.
        let av: &[AxonVal] =
            std::slice::from_raw_parts(a as *const AxonVal, n);
        let bv: &[AxonVal] =
            std::slice::from_raw_parts(b as *const AxonVal, n);
        AxonVal::dot_f64_zero_copy(av, bv).unwrap_or(f64::NAN)
    });
    r.unwrap_or(f64::NAN)
}

/// Safe Rust core for the fused MoM `int4` group-64 GEMV kernel.
///
/// The `packed` buffer holds 2-bit `u3`-style packed quantized weights (two `u4` nibbles
/// per byte, offset `[-8, 7]`), and `scales` holds their group-wise scaling factors.
/// `outlier_idx`/`outliers_f32` provide sparse exact `f32` corrections. All validation
/// and slicing happens via `checked_mul` and safe `&`/`len` bounds checking; the caller
/// may freely pass out-of-bounds length checks to this core (fail-closed, zero UB).
pub fn mom_int4_g64_gemv_f32_safe(
    packed: &[u8],
    scales: &[f32],
    outlier_idx: &[i32],
    outliers_f32: &[f32],
    x: &[f32],
    y: &mut [f32],
    m: usize,
    n: usize,
    group_size: usize,
) -> Result<(), &'static str> {
    if m == 0 {
        return Ok(());
    }
    if n == 0 {
        return Err("n must be > 0");
    }
    if group_size < 2 || group_size % 2 != 0 {
        return Err("group_size must be >= 2 and even");
    }
    if n % group_size != 0 {
        return Err("n must be divisible by group_size");
    }

    let n_groups = n / group_size;
    let half_g = group_size / 2;
    let row_packed = n_groups.checked_mul(half_g).ok_or("row_packed overflow")?;
    let k_out = outlier_idx.len();

    let len_packed = m.checked_mul(row_packed).ok_or("packed length overflow")?;
    if packed.len() < len_packed {
        return Err("packed slice too short");
    }
    let len_scales = m.checked_mul(n_groups).ok_or("scales length overflow")?;
    if scales.len() < len_scales {
        return Err("scales slice too short");
    }
    let len_outliers = m.checked_mul(k_out).ok_or("outliers length overflow")?;
    if outliers_f32.len() < len_outliers {
        return Err("outliers slice too short");
    }
    if x.len() < n {
        return Err("x slice too short");
    }
    if y.len() < m {
        return Err("y slice too short");
    }

    for &idx in outlier_idx {
        if idx < 0 || (idx as usize) >= n {
            return Err("outlier_idx_out_of_range");
        }
    }

    for r in 0..m {
        let mut acc = 0.0f32;
        let p_off = r * row_packed;
        let s_off = r * n_groups;
        let o_off = r * k_out;
        for g in 0..n_groups {
            let sc = scales[s_off + g];
            let mut g_sum = 0.0f32;
            let p_base = p_off + g * half_g;
            let g_base = g * group_size;
            for j in 0..half_g {
                let b = packed[p_base + j];
                let q_hi = (((b >> 4) & 0x0F) as i32 - 8) as f32;
                let q_lo = ((b & 0x0F) as i32 - 8) as f32;
                g_sum += q_hi * x[g_base + 2 * j] + q_lo * x[g_base + 2 * j + 1];
            }
            acc += g_sum * sc;
        }
        for k in 0..k_out {
            let idx = outlier_idx[k] as usize;
            acc += outliers_f32[o_off + k] * x[idx];
        }
        y[r] = acc;
    }
    Ok(())
}

#[no_mangle]
pub unsafe extern "C" fn axon_metal_mom_int4_g64_gemv_f32(
    packed: *const u8,
    scales: *const f32,
    outlier_idx: *const i32,
    outliers_f32: *const f32,
    x: *const f32,
    y: *mut f32,
    m: usize,
    n: usize,
    group_size: usize,
    k_out: usize,
) -> i32 {
    std::panic::catch_unwind(|| {
        if m == 0 {
            return 0;
        }
        // Validate group_size before any slicing / division.
        if n == 0 || group_size < 2 || group_size % 2 != 0 || n % group_size != 0 {
            return -1;
        }
        if x.is_null() || y.is_null() || scales.is_null() || packed.is_null() {
            return -1;
        }
        if k_out > 0 && (outlier_idx.is_null() || outliers_f32.is_null()) {
            return -1;
        }
        // Checked element counts, then checked byte-size bounds
        // (from_raw_parts requires len * size_of::<T>() <= isize::MAX).
        let max_elems = |sz: usize| -> Option<usize> {
            if sz == 0 { return None; }
            Some((isize::MAX as usize) / sz)
        };
        let n_groups = n / group_size;
        let half_g = group_size / 2;
        let row_packed = match n_groups.checked_mul(half_g) { Some(v) => v, None => return -1 };
        let packed_len = match m.checked_mul(row_packed) { Some(v) => v, None => return -1 };
        let scales_len = match m.checked_mul(n_groups) { Some(v) => v, None => return -1 };
        let ovals_len = match m.checked_mul(k_out) { Some(v) => v, None => return -1 };
        if packed_len > max_elems(std::mem::size_of::<u8>()).unwrap_or(0)
            || scales_len > max_elems(std::mem::size_of::<f32>()).unwrap_or(0)
            || ovals_len > max_elems(std::mem::size_of::<f32>()).unwrap_or(0)
            || n > max_elems(std::mem::size_of::<f32>()).unwrap_or(0)
            || m > max_elems(std::mem::size_of::<f32>()).unwrap_or(0)
            || k_out > max_elems(std::mem::size_of::<i32>()).unwrap_or(0)
        {
            return -1;
        }
        let packed_slice = std::slice::from_raw_parts(packed, packed_len);
        let scales_slice = std::slice::from_raw_parts(scales, scales_len);
        let oidx_slice = if k_out > 0 {
            std::slice::from_raw_parts(outlier_idx, k_out)
        } else {
            &[]
        };
        let ovals_slice = if k_out > 0 {
            std::slice::from_raw_parts(outliers_f32, ovals_len)
        } else {
            &[]
        };
        let x_slice = std::slice::from_raw_parts(x, n);
        let y_slice = std::slice::from_raw_parts_mut(y, m);

        match mom_int4_g64_gemv_f32_safe(
            packed_slice,
            scales_slice,
            oidx_slice,
            ovals_slice,
            x_slice,
            y_slice,
            m,
            n,
            group_size,
        ) {
            Ok(_) => 0,
            Err(_) => -1,
        }
    })
    .unwrap_or(-1)
}

#[cfg(test)]
mod tests_mom_int4_g64_gemv {
    use super::*;

    #[test]
    fn test_mom_int4_g64_gemv_f32_parity_and_safety() {
        let m = 16;
        let n = 128;
        let gs = 64;
        let k_out = 2;
        let n_groups = n / gs;
        let half_g = gs / 2;
        let row_packed = n_groups * half_g;

        // Deterministic pseudo-random inputs
        let mut rng = 12345u64;
        let mut rand = move || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng >> 33) as f32 / 4294967296.0) * 2.0 - 1.0
        };
        let mut packed = vec![0u8; m * row_packed];
        for b in packed.iter_mut() {
            let hi = (rand() * 7.0 + 8.0) as u8;
            let lo = (rand() * 7.0 + 8.0) as u8;
            *b = ((hi.min(15)) << 4) | lo.min(15);
        }
        let mut scales = vec![0.0f32; m * n_groups];
        for s in scales.iter_mut() {
            *s = (rand().abs() + 0.01) * 0.1;
        }
        let outlier_idx: Vec<i32> = vec![7, (n - 1) as i32];
        let mut outliers_f32 = vec![0.0f32; m * k_out];
        for o in outliers_f32.iter_mut() {
            *o = rand() * 0.5;
        }
        let x = vec![rand(); n];
        let mut y_safe = vec![0.0f32; m];
        assert!(mom_int4_g64_gemv_f32_safe(&packed, &scales, &outlier_idx, &outliers_f32, &x, &mut y_safe, m, n, gs).is_ok());

        // Reference computation (same semantics)
        let mut ref_y = vec![0.0f32; m];
        for r in 0..m {
            let mut acc = 0.0f32;
            for g in 0..n_groups {
                let sc = scales[r * n_groups + g];
                let mut g_sum = 0.0f32;
                for j in 0..half_g {
                    let b = packed[r * row_packed + g * half_g + j];
                    let q_hi = (((b >> 4) & 0x0F) as i32 - 8) as f32;
                    let q_lo = ((b & 0x0F) as i32 - 8) as f32;
                    g_sum += q_hi * x[g * gs + 2 * j] + q_lo * x[g * gs + 2 * j + 1];
                }
                acc += g_sum * sc;
            }
            for k in 0..k_out {
                acc += outliers_f32[r * k_out + k] * x[outlier_idx[k] as usize];
            }
            ref_y[r] = acc;
        }
        let max_err = y_safe.iter().zip(ref_y.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "parity check failed: max_err={max_err}");

        // m == 0 with null pointers returns cleanly without dereferencing (no UB)
        let ret = unsafe {
            axon_metal_mom_int4_g64_gemv_f32(std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), 0, 0, 0, 0)
        };
        assert_eq!(ret, 0);

        // Out-of-range outlier index fails closed
        let bad_idx = [n as i32 + 1];
        let res_bad_idx = mom_int4_g64_gemv_f32_safe(&packed, &scales, &bad_idx, &outliers_f32, &x, &mut y_safe, m, n, gs);
        assert_eq!(res_bad_idx, Err("outlier_idx_out_of_range"));

        // Invalid group size fails closed
        let res_bad_gs = mom_int4_g64_gemv_f32_safe(&packed, &scales, &outlier_idx, &outliers_f32, &x, &mut y_safe, m, n, 3);
        assert!(res_bad_gs.is_err());

        // Happy-path FFI: output parity with safe core.
        let mut y_ffi = vec![0.0f32; m];
        let ret = unsafe {
            axon_metal_mom_int4_g64_gemv_f32(
                packed.as_ptr(), scales.as_ptr(), outlier_idx.as_ptr(), outliers_f32.as_ptr(),
                x.as_ptr(), y_ffi.as_mut_ptr(), m, n, gs, k_out,
            )
        };
        assert_eq!(ret, 0);
        let max_err_ffi = y_ffi.iter().zip(y_safe.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err_ffi < 1e-5, "FFI parity failed: {max_err_ffi}");

        // Negative FFI: null x with m > 0.
        assert_eq!(unsafe {
            axon_metal_mom_int4_g64_gemv_f32(packed.as_ptr(), scales.as_ptr(), outlier_idx.as_ptr(), outliers_f32.as_ptr(), std::ptr::null(), y_ffi.as_mut_ptr(), m, n, gs, k_out)
        }, -1);
        // Negative FFI: k_out > 0 with null outlier_idx.
        assert_eq!(unsafe {
            axon_metal_mom_int4_g64_gemv_f32(packed.as_ptr(), scales.as_ptr(), std::ptr::null(), outliers_f32.as_ptr(), x.as_ptr(), y_ffi.as_mut_ptr(), m, n, gs, k_out)
        }, -1);
        // Negative FFI: invalid group_size (odd / non-divisor).
        assert_eq!(unsafe {
            axon_metal_mom_int4_g64_gemv_f32(packed.as_ptr(), scales.as_ptr(), outlier_idx.as_ptr(), outliers_f32.as_ptr(), x.as_ptr(), y_ffi.as_mut_ptr(), m, n, 3, k_out)
        }, -1);
        // Negative FFI: out-of-range outlier_idx via FFI.
        let bad_idx_ffi = vec![n as i32 + 1];
        assert_eq!(unsafe {
            axon_metal_mom_int4_g64_gemv_f32(packed.as_ptr(), scales.as_ptr(), bad_idx_ffi.as_ptr(), outliers_f32.as_ptr(), x.as_ptr(), y_ffi.as_mut_ptr(), m, n, gs, 1)
        }, -1);
    }
}
