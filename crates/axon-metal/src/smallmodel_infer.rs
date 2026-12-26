//! Zero-PyTorch native CPU inference engine for AxonSmallModel decision-head models.
//!
//! Exact-spec Rust port of `AxonSmallModel.forward_decision` from
//! `tools/forge_inkling_eval/axon_train_smallmodel.py`: byte tokenization, RMSNorm,
//! precomputed RoPE, causal SDPA, per-layer low-rank value embeddings, U-Net skips,
//! ReLU^2/GELU MLP, mean pooling, and calibrated decision-head softmax.
//!
//! Dependencies: `std` + `serde_json` only. Hot kernels use runtime-detected
//! AVX-512F / AVX2+FMA with a scalar fallback (no build-time ISA requirement).

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Arc, Mutex, OnceLock};

// ---------------------------------------------------------------------------
// Error surface
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub enum SmallModelError {
    Io(String),
    Corrupt(String),
    /// Checkpoint uses a feature this engine intentionally does not implement.
    Unsupported(String),
}

impl std::fmt::Display for SmallModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SmallModelError::Io(s) => write!(f, "io: {s}"),
            SmallModelError::Corrupt(s) => write!(f, "corrupt: {s}"),
            SmallModelError::Unsupported(s) => write!(f, "unsupported: {s}"),
        }
    }
}

impl std::error::Error for SmallModelError {}

/// Stable negative error codes for the C-ABI surface.
pub mod err {
    pub const E_OK: i32 = 0;
    pub const E_ARGS: i32 = -1;
    pub const E_LOAD: i32 = -2;
    pub const E_UNSUPPORTED: i32 = -3;
}

// ---------------------------------------------------------------------------
// Config (config.json)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct SmallModelConfig {
    pub vocab_size: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_embd: usize,
    pub max_seq_len: usize,
    pub ve_rank: usize,
    pub rope_base: f64,
    pub use_qk_norm: bool,
    pub use_unet_skips: bool,
    pub use_value_embeds: bool,
    pub use_relu_squared: bool,
    pub use_gated_deltanet: bool,
    pub use_swiglu: bool,
    pub eagle_hidden_dim: usize,
    pub tokenizer_path: Option<String>,
    pub num_decision_classes: usize,
    pub decision_labels: Vec<String>,
    /// `n_embd / n_head` (validated even).
    pub head_dim: usize,
    pub half: usize,
    pub n_ve_layers: usize,
}

fn j_u64(v: &serde_json::Value, key: &str, default: u64) -> Result<u64, SmallModelError> {
    match v.get(key) {
        None | Some(serde_json::Value::Null) => Ok(default),
        Some(x) => x.as_u64().ok_or_else(|| {
            SmallModelError::Corrupt(format!("config.{key} is not a non-negative integer"))
        }),
    }
}

fn j_bool(v: &serde_json::Value, key: &str, default: bool) -> bool {
    v.get(key).and_then(|x| x.as_bool()).unwrap_or(default)
}

fn j_f64(v: &serde_json::Value, key: &str, default: f64) -> f64 {
    v.get(key).and_then(|x| x.as_f64()).unwrap_or(default)
}

impl SmallModelConfig {
    /// Parse `config.json` and fail closed on any feature the engine does not implement.
    pub fn parse(doc: &serde_json::Value) -> Result<SmallModelConfig, SmallModelError> {
        let vocab_size = j_u64(doc, "vocab_size", 32768)?;
        let n_layer = j_u64(doc, "n_layer", 12)?;
        let n_head = j_u64(doc, "n_head", 8)?;
        let n_embd = j_u64(doc, "n_embd", 512)?;
        let max_seq_len = j_u64(doc, "max_seq_len", 2048)?;
        let ve_rank = j_u64(doc, "ve_rank", 128)?;
        let rope_base = j_f64(doc, "rope_base", 10000.0);
        let use_qk_norm = j_bool(doc, "use_qk_norm", true);
        let use_unet_skips = j_bool(doc, "use_unet_skips", true);
        let use_value_embeds = j_bool(doc, "use_value_embeds", true);
        let use_relu_squared = j_bool(doc, "use_relu_squared", true);
        let use_gated_deltanet = j_bool(doc, "use_gated_deltanet", false);
        let use_swiglu = j_bool(doc, "use_swiglu", false);
        let eagle_hidden_dim = j_u64(doc, "eagle_hidden_dim", 0)?;
        let num_decision_classes = j_u64(doc, "num_decision_classes", 0)?;
        let tokenizer_path = match doc.get("tokenizer_path") {
            Some(serde_json::Value::String(s)) => Some(s.clone()),
            None | Some(serde_json::Value::Null) => None,
            Some(_) => {
                return Err(SmallModelError::Corrupt(
                    "config.tokenizer_path must be a string or null".into(),
                ))
            }
        };
        let decision_labels = match doc.get("decision_labels") {
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .map(|x| x.as_str().map(String::from).unwrap_or_default())
                .collect(),
            _ => Vec::new(),
        };

        // Fail-closed gates: spec-mandated subset unsupported by this engine.
        if use_gated_deltanet {
            return Err(SmallModelError::Unsupported("use_gated_deltanet=true".into()));
        }
        if use_swiglu {
            return Err(SmallModelError::Unsupported("use_swiglu=true".into()));
        }
        if eagle_hidden_dim > 0 {
            return Err(SmallModelError::Unsupported(format!(
                "eagle_hidden_dim={eagle_hidden_dim} > 0"
            )));
        }
        if tokenizer_path.is_some() {
            return Err(SmallModelError::Unsupported("tokenizer_path is set".into()));
        }
        if num_decision_classes == 0 {
            return Err(SmallModelError::Unsupported("num_decision_classes == 0".into()));
        }
        if n_embd == 0 || n_head == 0 {
            return Err(SmallModelError::Unsupported("n_embd or n_head == 0".into()));
        }
        if n_embd % n_head != 0 {
            return Err(SmallModelError::Unsupported(format!(
                "n_embd ({n_embd}) % n_head ({n_head}) != 0"
            )));
        }
        let head_dim = (n_embd / n_head) as usize;
        if head_dim % 2 != 0 {
            return Err(SmallModelError::Unsupported(format!(
                "head_dim ({head_dim}) is odd"
            )));
        }
        if vocab_size == 0 {
            return Err(SmallModelError::Unsupported("vocab_size == 0".into()));
        }

        let half = (n_layer / 2) as usize;
        let n_ve_layers = if use_value_embeds { half.max(1).min(3) } else { 0 };

        Ok(SmallModelConfig {
            vocab_size: vocab_size as usize,
            n_layer: n_layer as usize,
            n_head: n_head as usize,
            n_embd: n_embd as usize,
            max_seq_len: max_seq_len as usize,
            ve_rank: ve_rank as usize,
            rope_base,
            use_qk_norm,
            use_unet_skips,
            use_value_embeds,
            use_relu_squared,
            use_gated_deltanet,
            use_swiglu,
            eagle_hidden_dim: eagle_hidden_dim as usize,
            tokenizer_path,
            num_decision_classes: num_decision_classes as usize,
            decision_labels,
            head_dim,
            half,
            n_ve_layers,
        })
    }

    /// Mirrors Python `layer_uses_ve`: first `n_ve_layers` or last `n_ve_layers` layers.
    pub fn layer_uses_ve(&self, idx: usize) -> bool {
        if !self.use_value_embeds || self.n_ve_layers == 0 {
            return false;
        }
        idx < self.n_ve_layers || (self.n_layer - 1 - idx) < self.n_ve_layers
    }
}

// ---------------------------------------------------------------------------
// Calibration (metrics.json)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Calibration {
    pub temperature: f32,
    pub bias: Vec<f32>,
}

impl Calibration {
    /// Parse optional `metrics.json` contents; invalid values fall back to the defaults
    /// (temperature 1.0, zero bias), matching `axon_smallmodel_infer.py` semantics.
    pub fn parse(doc: &serde_json::Value, n_classes: usize) -> Calibration {
        let mut temperature = 1.0f32;
        let mut bias = vec![0.0f32; n_classes];
        if let Some(t) = doc.get("calibration_temperature").and_then(|x| x.as_f64()) {
            if t.is_finite() && (0.25..=10.0).contains(&t) {
                temperature = t as f32;
            }
        }
        if let Some(serde_json::Value::Array(arr)) = doc.get("calibration_bias") {
            if arr.len() == n_classes
                && arr.iter().all(|b| {
                    b.as_f64()
                        .map(|x| x.is_finite() && (-10.0..=10.0).contains(&x))
                        .unwrap_or(false)
                })
            {
                bias = arr.iter().map(|b| b.as_f64().unwrap() as f32).collect();
            }
        }
        Calibration { temperature, bias }
    }
}

// ---------------------------------------------------------------------------
// Native safetensors parser (F32 / BF16 / F16 -> contiguous Vec<f32>)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Tensor {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
}

impl Tensor {
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }
    pub fn rows(&self) -> usize {
        *self.shape.first().unwrap_or(&0)
    }
    pub fn cols(&self) -> usize {
        if self.shape.len() >= 2 {
            self.shape[1]
        } else {
            self.data.len()
        }
    }
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x3FF) as u32;
    let val = if exp == 0 {
        if mant == 0 {
            0.0
        } else {
            (mant as f32) * (2f32).powi(-24) // subnormal
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1.0 + (mant as f32) / 1024.0) * (2f32).powi(exp - 15)
    };
    if sign == 1 {
        -val
    } else {
        val
    }
}

/// Parse a `.safetensors` byte blob: 8-byte LE header length, JSON header, contiguous data.
/// Converts every tensor to contiguous `Vec<f32>`; only `F32`, `BF16`, `F16` dtypes accepted.
pub fn parse_safetensors(raw: &[u8]) -> Result<HashMap<String, Tensor>, SmallModelError> {
    parse_safetensors_needed(raw, false)
}

/// Like [`parse_safetensors`], but when `skip_lm_head` is set, the (large, unused) `lm_head.weight`
/// tensor is skipped entirely instead of being decoded — a cold-load win for decision-head models.
pub fn parse_safetensors_needed(
    raw: &[u8],
    skip_lm_head: bool,
) -> Result<HashMap<String, Tensor>, SmallModelError> {
    if raw.len() < 8 {
        return Err(SmallModelError::Corrupt(
            "truncated safetensors file (missing 8-byte header length)".into(),
        ));
    }
    let header_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
    let data_start = match 8usize.checked_add(header_len) {
        Some(ds) if ds <= raw.len() => ds,
        _ => {
            return Err(SmallModelError::Corrupt(format!(
                "safetensors header length {header_len} exceeds file size {}",
                raw.len()
            )));
        }
    };
    let header: serde_json::Value = serde_json::from_slice(&raw[8..data_start])
        .map_err(|e| SmallModelError::Corrupt(format!("safetensors header JSON: {e}")))?;
    let obj = header
        .as_object()
        .ok_or_else(|| SmallModelError::Corrupt("safetensors header is not an object".into()))?;
    let mut out = HashMap::with_capacity(obj.len());
    for (name, meta) in obj {
        if name == "__metadata__" {
            continue;
        }
        // Cold-load fast path: the decision-head engine never reads `lm_head.weight`.
        if skip_lm_head && name == "lm_head.weight" {
            continue;
        }
        let dtype = meta.get("dtype").and_then(|d| d.as_str()).unwrap_or("");
        let shape: Vec<usize> = match meta.get("shape") {
            Some(serde_json::Value::Array(arr)) => {
                arr.iter().map(|d| d.as_u64().unwrap_or(0) as usize).collect()
            }
            _ => Vec::new(),
        };
        let offsets = meta
            .get("data_offsets")
            .and_then(|o| o.as_array())
            .ok_or_else(|| {
                SmallModelError::Corrupt(format!("tensor {name}: missing data_offsets"))
            })?;
        if offsets.len() != 2 {
            return Err(SmallModelError::Corrupt(format!(
                "tensor {name}: data_offsets must have length 2"
            )));
        }
        let start = offsets[0].as_u64().unwrap_or(u64::MAX) as usize;
        let end = offsets[1].as_u64().unwrap_or(0) as usize;
        let abs_start = data_start.checked_add(start);
        let abs_end = data_start.checked_add(end);
        let (abs_start, abs_end) = match (abs_start, abs_end) {
            (Some(s), Some(e)) if start <= end && e <= raw.len() => (s, e),
            _ => {
                return Err(SmallModelError::Corrupt(format!(
                    "tensor {name}: data offsets [{start}, {end}) out of bounds"
                )));
            }
        };
        let slice = &raw[abs_start..abs_end];
        let expected_elems: usize = if shape.is_empty() { 1 } else { shape.iter().product() };
        let data = match dtype {
            "F32" => {
                if slice.len() % 4 != 0 {
                    return Err(SmallModelError::Corrupt(format!(
                        "tensor {name}: F32 payload length {} not a multiple of 4",
                        slice.len()
                    )));
                }
                // Fast path: on little-endian hosts the F32 payload is already in native byte
                // order, so reinterpret the bytes verbatim instead of per-element LE decoding.
                #[cfg(target_endian = "little")]
                {
                    let n = slice.len() / 4;
                    let mut data = Vec::<f32>::with_capacity(n);
                    // SAFETY: `slice.len()` is a multiple of 4 (checked above) and `data` has
                    // room for `n` f32s; `copy_nonoverlapping` writes exactly `slice.len()` bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            slice.as_ptr(),
                            data.as_mut_ptr() as *mut u8,
                            slice.len(),
                        );
                        data.set_len(n);
                    }
                    data
                }
                #[cfg(not(target_endian = "little"))]
                {
                    slice
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect::<Vec<f32>>()
                }
            }
            "BF16" => {
                if slice.len() % 2 != 0 {
                    return Err(SmallModelError::Corrupt(format!(
                        "tensor {name}: BF16 payload length {} not a multiple of 2",
                        slice.len()
                    )));
                }
                slice
                    .chunks_exact(2)
                    .map(|c| bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                    .collect::<Vec<f32>>()
            }
            "F16" => {
                if slice.len() % 2 != 0 {
                    return Err(SmallModelError::Corrupt(format!(
                        "tensor {name}: F16 payload length {} not a multiple of 2",
                        slice.len()
                    )));
                }
                slice
                    .chunks_exact(2)
                    .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                    .collect::<Vec<f32>>()
            }
            other => {
                return Err(SmallModelError::Corrupt(format!(
                    "tensor {name}: unsupported safetensors dtype {other:?}"
                )))
            }
        };
        if data.len() != expected_elems {
            return Err(SmallModelError::Corrupt(format!(
                "tensor {name}: decoded {} elements but shape {:?} implies {expected_elems}",
                data.len(),
                shape
            )));
        }
        out.insert(
            name.clone(),
            Tensor {
                data,
                shape: shape.clone(),
            },
        );
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Weights container + checkpoint loading
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct SmallModelWeights {
    pub wte: Vec<f32>,            // [vocab, C]
    pub ve_emb: Vec<f32>,         // [vocab, ve_rank] (if use_value_embeds)
    pub skip_weights: Vec<f32>,   // [half]
    pub blocks: Vec<BlockWeights>,
    pub decision_weight: Vec<f32>, // [num_classes, C]
    pub decision_bias: Vec<f32>,   // [num_classes]
}

#[derive(Clone)]
pub struct BlockWeights {
    pub qkv: FastWeight,           // [3C, C] row-major, packed/transposed for GEMM
    pub o_proj: FastWeight,        // [C, C]
    pub ve_up: Option<FastWeight>, // [C, ve_rank]
    pub ve_lambda: f32,
    pub fc: FastWeight,            // [4C, C]
    pub proj: FastWeight,          // [C, 4C]
}

/// Cache-friendly weight layout for the outer-product GEMM kernels.
///
/// `Packed32` reorders a row-major `[rows, cols]` (`rows % 32 == 0`) matrix into
/// `[rows/32, cols, 32]` 32-column slabs, so the AVX-512 kernel streams each slab
/// contiguously (`+32` floats per `k` step) instead of striding by `cols`.
/// `Transposed` keeps the classic `[cols, rows]` layout used when packing does not apply.
#[derive(Clone)]
pub enum FastWeight {
    Packed32(Vec<f32>),
    Transposed(Vec<f32>),
}

impl FastWeight {
    /// Build the fastest representation for a row-major `[rows, cols]` weight matrix,
    /// avoiding `transpose_2d` entirely when the 32-column packing applies.
    pub fn from_row_major(src: &[f32], rows: usize, cols: usize) -> Self {
        if rows >= 32 && rows % 32 == 0 {
            if let Some(packed) = pack_32col(src, rows, cols) {
                return FastWeight::Packed32(packed);
            }
        }
        FastWeight::Transposed(transpose_2d(src, rows, cols))
    }
}

/// Reorder a row-major `[rows, cols]` (`[n, k]`) matrix into `[rows/32, cols, 32]` slabs.
/// Returns `None` when packing does not apply (`rows < 32`, `rows % 32 != 0`, or `cols == 0`).
pub fn pack_32col(src: &[f32], rows: usize, cols: usize) -> Option<Vec<f32>> {
    if rows < 32 || rows % 32 != 0 || cols == 0 {
        return None;
    }
    let mut dst = vec![0.0f32; rows * cols];
    // Layout: dst[slab * cols * 32 + kk * 32 + lane] = src[(slab*32 + lane) * cols + kk].
    // The inner 32 is the output-column lane; `cols` is k and runs in full.
    for slab in 0..rows / 32 {
        let base_row = slab * 32;
        let slab_out = slab * cols * 32;
        for kk in 0..cols {
            for lane in 0..32 {
                dst[slab_out + kk * 32 + lane] = src[(base_row + lane) * cols + kk];
            }
        }
    }
    Some(dst)
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row = &src[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c * rows + r] = row[c];
        }
    }
    dst
}

fn need<'a>(t: &'a HashMap<String, Tensor>, key: &str) -> Result<&'a Tensor, SmallModelError> {
    t.get(key)
        .ok_or_else(|| SmallModelError::Corrupt(format!("missing tensor {key:?}")))
}

pub fn build_weights(
    cfg: &SmallModelConfig,
    tensors: &HashMap<String, Tensor>,
) -> Result<SmallModelWeights, SmallModelError> {
    let c = cfg.n_embd;
    let ve = cfg.ve_rank;
    let wte = need(tensors, "wte.weight")?;
    let mut w = SmallModelWeights {
        wte: wte.data.clone(),
        ve_emb: Vec::new(),
        skip_weights: Vec::new(),
        blocks: Vec::with_capacity(cfg.n_layer),
        decision_weight: need(tensors, "decision_head.weight")?.data.clone(),
        decision_bias: need(tensors, "decision_head.bias")?.data.clone(),
    };
    if w.wte.len() != cfg.vocab_size * c {
        return Err(SmallModelError::Corrupt(format!(
            "wte.weight has {} elements, expected {}",
            w.wte.len(),
            cfg.vocab_size * c
        )));
    }
    if cfg.use_value_embeds {
        let t = need(tensors, "ve_emb.weight")?;
        if t.data.len() != cfg.vocab_size * ve {
            return Err(SmallModelError::Corrupt("ve_emb.weight shape mismatch".into()));
        }
        w.ve_emb = t.data.clone();
    }
    if cfg.use_unet_skips && cfg.half > 0 {
        let t = need(tensors, "skip_weights")?;
        if t.data.len() != cfg.half {
            return Err(SmallModelError::Corrupt(format!(
                "skip_weights length {} != half {}",
                t.data.len(),
                cfg.half
            )));
        }
        w.skip_weights = t.data.clone();
    }
    let expects = |t: &Tensor, rows: usize, cols: usize, what: &str| -> Result<(), SmallModelError> {
        if t.rows() != rows || t.cols() != cols {
            return Err(SmallModelError::Corrupt(format!(
                "{what} has shape {:?}, expected [{rows}, {cols}]",
                t.shape
            )));
        }
        Ok(())
    };
    for i in 0..cfg.n_layer {
        let qkv = need(tensors, &format!("blocks.{i}.attn.qkv.weight"))?;
        let o = need(tensors, &format!("blocks.{i}.attn.o_proj.weight"))?;
        let fc = need(tensors, &format!("blocks.{i}.mlp.fc.weight"))?;
        let proj = need(tensors, &format!("blocks.{i}.mlp.proj.weight"))?;
        expects(qkv, 3 * c, c, &format!("blocks.{i}.attn.qkv.weight"))?;
        expects(o, c, c, &format!("blocks.{i}.attn.o_proj.weight"))?;
        expects(fc, 4 * c, c, &format!("blocks.{i}.mlp.fc.weight"))?;
        expects(proj, c, 4 * c, &format!("blocks.{i}.mlp.proj.weight"))?;
        let mut bw = BlockWeights {
            qkv: FastWeight::from_row_major(&qkv.data, 3 * c, c),
            o_proj: FastWeight::from_row_major(&o.data, c, c),
            ve_up: None,
            ve_lambda: 0.5,
            fc: FastWeight::from_row_major(&fc.data, 4 * c, c),
            proj: FastWeight::from_row_major(&proj.data, c, 4 * c),
        };
        if cfg.use_value_embeds && cfg.layer_uses_ve(i) {
            let vu = need(tensors, &format!("blocks.{i}.attn.ve_up.weight"))?;
            let vl = need(tensors, &format!("blocks.{i}.attn.ve_lambda"))?;
            expects(vu, c, ve, &format!("blocks.{i}.attn.ve_up.weight"))?;
            bw.ve_up = Some(FastWeight::from_row_major(&vu.data, c, ve));
            bw.ve_lambda = vl.data.first().copied().unwrap_or(0.5);
        }
        w.blocks.push(bw);
    }
    if w.decision_weight.len() != cfg.num_decision_classes * c {
        return Err(SmallModelError::Corrupt(
            "decision_head.weight shape mismatch".into(),
        ));
    }
    if w.decision_bias.len() != cfg.num_decision_classes {
        return Err(SmallModelError::Corrupt("decision_head.bias length mismatch".into()));
    }
    Ok(w)
}

// ---------------------------------------------------------------------------
// Forward math (B=1, single sequence)
// ---------------------------------------------------------------------------

/// RMSNorm over the last `n` elements of `v`: `v[i] * 1/sqrt(mean(v^2) + 1e-6)`.
pub fn rms_norm(v: &mut [f32], n: usize) {
    debug_assert!(v.len() >= n);
    #[cfg(target_arch = "x86_64")]
    {
        unsafe {
            if is_x86_feature_detected!("avx512f") {
                if n == 32 && v.len() >= 32 {
                    rms_norm_avx512_n32(v.as_mut_ptr());
                    return;
                }
                if n == 128 && v.len() >= 128 {
                    rms_norm_avx512_n128(v.as_mut_ptr());
                    return;
                }
            }
        }
    }
    let mut acc = 0.0f32;
    simd_dot_self_acc(v, n, &mut acc);
    let inv = 1.0 / (acc / n as f32 + 1e-6).sqrt();
    simd_scale_inplace_f32(&mut v[..n], inv);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn rms_norm_avx512_n32(p: *mut f32) {
    use std::arch::x86_64::*;
    let z0 = _mm512_loadu_ps(p);
    let z1 = _mm512_loadu_ps(p.add(16));
    let ss = hsum_avx512(_mm512_fmadd_ps(z1, z1, _mm512_mul_ps(z0, z0)));
    let inv = _mm512_set1_ps(1.0 / (ss * (1.0 / 32.0) + 1e-6).sqrt());
    _mm512_storeu_ps(p, _mm512_mul_ps(z0, inv));
    _mm512_storeu_ps(p.add(16), _mm512_mul_ps(z1, inv));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn rms_norm_avx512_n128(p: *mut f32) {
    use std::arch::x86_64::*;
    let z0 = _mm512_loadu_ps(p);
    let z1 = _mm512_loadu_ps(p.add(16));
    let z2 = _mm512_loadu_ps(p.add(32));
    let z3 = _mm512_loadu_ps(p.add(48));
    let z4 = _mm512_loadu_ps(p.add(64));
    let z5 = _mm512_loadu_ps(p.add(80));
    let z6 = _mm512_loadu_ps(p.add(96));
    let z7 = _mm512_loadu_ps(p.add(112));
    let mut s0 = _mm512_mul_ps(z0, z0);
    let mut s1 = _mm512_mul_ps(z1, z1);
    s0 = _mm512_fmadd_ps(z2, z2, s0);
    s1 = _mm512_fmadd_ps(z3, z3, s1);
    s0 = _mm512_fmadd_ps(z4, z4, s0);
    s1 = _mm512_fmadd_ps(z5, z5, s1);
    s0 = _mm512_fmadd_ps(z6, z6, s0);
    s1 = _mm512_fmadd_ps(z7, z7, s1);
    let ss = hsum_avx512(_mm512_add_ps(s0, s1));
    let inv = _mm512_set1_ps(1.0 / (ss * (1.0 / 128.0) + 1e-6).sqrt());
    _mm512_storeu_ps(p, _mm512_mul_ps(z0, inv));
    _mm512_storeu_ps(p.add(16), _mm512_mul_ps(z1, inv));
    _mm512_storeu_ps(p.add(32), _mm512_mul_ps(z2, inv));
    _mm512_storeu_ps(p.add(48), _mm512_mul_ps(z3, inv));
    _mm512_storeu_ps(p.add(64), _mm512_mul_ps(z4, inv));
    _mm512_storeu_ps(p.add(80), _mm512_mul_ps(z5, inv));
    _mm512_storeu_ps(p.add(96), _mm512_mul_ps(z6, inv));
    _mm512_storeu_ps(p.add(112), _mm512_mul_ps(z7, inv));
}

/// `v[..n] *= alpha` elementwise, runtime-detected AVX-512F / AVX2 / scalar.
pub fn simd_scale_inplace_f32(v: &mut [f32], alpha: f32) {
    let n = v.len();
    debug_assert!(!v.is_empty() || n == 0);
    #[cfg(target_arch = "x86_64")]
    {
        unsafe {
            if is_x86_feature_detected!("avx512f") {
                scale_inplace_avx512(v.as_mut_ptr(), alpha, n);
                return;
            }
            if is_x86_feature_detected!("avx2") {
                scale_inplace_avx2(v.as_mut_ptr(), alpha, n);
                return;
            }
        }
    }
    let _ = n;
    for x in v.iter_mut() {
        *x *= alpha;
    }
}

/// `v[i] = max(v[i], 0)^2` (ReLU-squared activation) in place, runtime-detected
/// AVX-512F (16-wide) / AVX2 (8-wide) / scalar tail.
pub fn simd_relu_squared_inplace_f32(v: &mut [f32]) {
    let n = v.len();
    #[cfg(target_arch = "x86_64")]
    {
        unsafe {
            if is_x86_feature_detected!("avx512f") {
                relu_squared_inplace_avx512(v.as_mut_ptr(), n);
                return;
            }
            if is_x86_feature_detected!("avx2") {
                relu_squared_inplace_avx2(v.as_mut_ptr(), n);
                return;
            }
        }
    }
    let _ = n;
    for x in v.iter_mut() {
        let r = x.max(0.0);
        *x = r * r;
    }
}

/// `dst[i] += src[i]` elementwise in place, runtime-detected AVX-512F (16-wide) /
/// AVX2 (8-wide) / scalar tail.
pub fn simd_add_inplace_f32(dst: &mut [f32], src: &[f32]) {
    assert_eq!(
        dst.len(),
        src.len(),
        "simd_add_inplace_f32: dst length {} != src length {}",
        dst.len(),
        src.len()
    );
    let n = dst.len();
    #[cfg(target_arch = "x86_64")]
    {
        unsafe {
            if is_x86_feature_detected!("avx512f") {
                add_inplace_avx512(dst.as_mut_ptr(), src.as_ptr(), n);
                return;
            }
            if is_x86_feature_detected!("avx2") {
                add_inplace_avx2(dst.as_mut_ptr(), src.as_ptr(), n);
                return;
            }
        }
    }
    let _ = n;
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d += *s;
    }
}

/// Softmax in place over `logits[..n]` (numerically stable, subtract-max).
pub fn softmax_inplace(logits: &mut [f32], n: usize) {
    if n == 0 {
        return;
    }
    let mut mx = f32::NEG_INFINITY;
    for i in 0..n {
        if logits[i] > mx {
            mx = logits[i];
        }
    }
    let mut sum = 0.0f32;
    for i in 0..n {
        let e = (logits[i] - mx).exp();
        logits[i] = e;
        sum += e;
    }
    if !sum.is_finite() || sum <= 0.0 {
        let u = 1.0 / (n as f32);
        for i in 0..n {
            logits[i] = u;
        }
        return;
    }
    let inv = 1.0 / sum.max(1e-12);
    for i in 0..n {
        logits[i] *= inv;
    }
}

/// Byte tokenization per spec: `(b as usize) % vocab_size` over `bytes[..limit]`;
/// empty input yields `[10 % vocab_size]`.
pub fn tokenize_bytes(bytes: &[u8], vocab_size: usize, limit: usize) -> Vec<usize> {
    let slice = &bytes[..bytes.len().min(limit)];
    if slice.is_empty() {
        vec![10 % vocab_size]
    } else {
        slice.iter().map(|&b| (b as usize) % vocab_size).collect()
    }
}

// ---------------------------------------------------------------------------
// Persistent scoped worker pool (zero OS thread spawns per matmul / SDPA)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct MutF32Ptr(*mut f32);
impl MutF32Ptr {
    #[inline(always)]
    fn as_ptr(self) -> *mut f32 {
        self.0
    }
}
// SAFETY: Callers only dereference strictly disjoint index ranges per worker task,
// and `parallel_for` joins all workers before returning to the owner of the buffer.
unsafe impl Send for MutF32Ptr {}
unsafe impl Sync for MutF32Ptr {}

struct SmallPool {
    dispatch_lock: Mutex<()>,
    state: Arc<PoolState>,
}

struct PoolState {
    /// Packed `(epoch: u48) << 16 | (next_idx: u16)`. `0xFFFF` in the low 16 bits
    /// marks a closed/setup epoch so stale workers can never claim from a new job.
    epoch_idx: AtomicU64,
    remaining: AtomicUsize,
    active_n: AtomicUsize,
    job_fn: AtomicUsize,
    job_ctx: AtomicUsize,
    panicked: AtomicBool,
    park_mu: Mutex<u64>,
    park_cv: Condvar,
}

const CLOSED_IDX: u64 = 0xFFFF;

static SMALL_POOL: OnceLock<SmallPool> = OnceLock::new();

fn claim_task(st: &PoolState, expected_epoch: u64, n: usize) -> Option<usize> {
    let mut cur = st.epoch_idx.load(Ordering::Acquire);
    loop {
        if (cur >> 16) != expected_epoch {
            return None;
        }
        let idx = (cur & 0xFFFF) as usize;
        if idx >= n || (cur & 0xFFFF) == CLOSED_IDX {
            return None;
        }
        let next = (expected_epoch << 16) | ((idx + 1) as u64);
        match st
            .epoch_idx
            .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => return Some(idx),
            Err(observed) => cur = observed,
        }
    }
}

fn small_pool() -> &'static SmallPool {
    SMALL_POOL.get_or_init(|| {
        let state = Arc::new(PoolState {
            epoch_idx: AtomicU64::new(CLOSED_IDX),
            remaining: AtomicUsize::new(0),
            active_n: AtomicUsize::new(0),
            job_fn: AtomicUsize::new(0),
            job_ctx: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            park_mu: Mutex::new(0),
            park_cv: Condvar::new(),
        });
        let num_workers = 7usize;
        for _ in 0..num_workers {
            let st = Arc::clone(&state);
            let _ = std::thread::Builder::new()
                .name("axon-sm-pool".into())
                .spawn(move || {
                    let mut seen_epoch = 0u64;
                    loop {
                        let mut packed = st.epoch_idx.load(Ordering::Acquire);
                        let mut cur_epoch = packed >> 16;
                        if cur_epoch == seen_epoch || (packed & 0xFFFF) == CLOSED_IDX {
                            // Brief spin so back-to-back matmul/SDPA layers within one
                            // forward pass dispatch in <1 us without futex wakeups.
                            for _ in 0..4096 {
                                std::hint::spin_loop();
                                packed = st.epoch_idx.load(Ordering::Acquire);
                                cur_epoch = packed >> 16;
                                if cur_epoch != seen_epoch && (packed & 0xFFFF) != CLOSED_IDX {
                                    break;
                                }
                            }
                        }
                        if cur_epoch == seen_epoch || (packed & 0xFFFF) == CLOSED_IDX {
                            let mut g = st.park_mu.lock().unwrap_or_else(|e| e.into_inner());
                            while *g == seen_epoch {
                                g = st.park_cv.wait(g).unwrap_or_else(|e| e.into_inner());
                            }
                            cur_epoch = *g;
                        }
                        seen_epoch = cur_epoch;
                        let n = st.active_n.load(Ordering::Acquire);
                        let f_addr = st.job_fn.load(Ordering::Acquire);
                        let ctx = st.job_ctx.load(Ordering::Acquire);
                        if f_addr == 0 || n == 0 {
                            continue;
                        }
                        // SAFETY: `claim_task` only succeeds while `epoch_idx >> 16 == cur_epoch`
                        // and `idx < n`; the caller closes `epoch_idx` only after `remaining == 0`,
                        // so `f_addr`/`ctx` are guaranteed valid for every claimed `idx`.
                        let invoke: unsafe fn(usize, usize) =
                            unsafe { std::mem::transmute(f_addr) };
                        while let Some(idx) = claim_task(&st, cur_epoch, n) {
                            if panic::catch_unwind(AssertUnwindSafe(|| unsafe {
                                invoke(ctx, idx);
                            }))
                            .is_err()
                            {
                                st.panicked.store(true, Ordering::Release);
                            }
                            st.remaining.fetch_sub(1, Ordering::AcqRel);
                        }
                    }
                });
        }
        SmallPool {
            dispatch_lock: Mutex::new(()),
            state,
        }
    })
}

/// Run `f(0..n_tasks)` in parallel on the persistent worker pool plus caller thread.
/// Falls back to serial execution if the pool is already busy (deadlock-free).
fn parallel_for<F: Fn(usize) + Sync>(n_tasks: usize, f: &F) {
    if n_tasks <= 1 {
        if n_tasks == 1 {
            f(0);
        }
        return;
    }
    if n_tasks >= CLOSED_IDX as usize {
        for i in 0..n_tasks {
            f(i);
        }
        return;
    }
    let pool = small_pool();
    let Ok(_guard) = pool.dispatch_lock.try_lock() else {
        for i in 0..n_tasks {
            f(i);
        }
        return;
    };

    unsafe fn invoke<F: Fn(usize) + Sync>(ctx: usize, idx: usize) {
        let f_ref = &*(ctx as *const F);
        f_ref(idx);
    }

    let st = &pool.state;
    let prev_epoch = st.epoch_idx.load(Ordering::Relaxed) >> 16;
    let next_epoch = prev_epoch.wrapping_add(1) & 0x0000_FFFF_FFFF_FFFF;
    let next_epoch = if next_epoch == 0 { 1 } else { next_epoch };

    // Close the slot under `next_epoch` BEFORE publishing metadata so any straggling
    // worker from `prev_epoch` fails its CAS immediately.
    st.epoch_idx
        .store((next_epoch << 16) | CLOSED_IDX, Ordering::Release);
    st.job_fn
        .store(invoke::<F> as *const () as usize, Ordering::Relaxed);
    st.job_ctx
        .store(f as *const F as usize, Ordering::Relaxed);
    st.active_n.store(n_tasks, Ordering::Relaxed);
    st.panicked.store(false, Ordering::Relaxed);
    st.remaining.store(n_tasks, Ordering::Release);

    // Open `next_epoch` at `idx = 0` (Release pairs with worker Acquire on `epoch_idx`).
    st.epoch_idx.store(next_epoch << 16, Ordering::Release);
    {
        let mut g = st.park_mu.lock().unwrap_or_else(|e| e.into_inner());
        *g = next_epoch;
        st.park_cv.notify_all();
    }

    // Caller participates in work stealing.
    while let Some(idx) = claim_task(st, next_epoch, n_tasks) {
        if panic::catch_unwind(AssertUnwindSafe(|| f(idx))).is_err() {
            st.panicked.store(true, Ordering::Release);
        }
        st.remaining.fetch_sub(1, Ordering::AcqRel);
    }

    // Wait for all workers that claimed a task in `next_epoch` to finish before `&F` drops.
    while st.remaining.load(Ordering::Acquire) != 0 {
        std::hint::spin_loop();
    }
    st.epoch_idx
        .store((next_epoch << 16) | CLOSED_IDX, Ordering::Release);
    st.job_fn.store(0, Ordering::Relaxed);
    st.job_ctx.store(0, Ordering::Relaxed);
    st.active_n.store(0, Ordering::Release);
    if st.panicked.swap(false, Ordering::AcqRel) {
        panic!("SmallPool worker task panicked");
    }
}

#[derive(Default)]
struct ForwardScratch {
    x: Vec<f32>,
    ve_low: Vec<f32>,
    xn: Vec<f32>,
    qkv: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    vbuf: Vec<f32>,
    y: Vec<f32>,
    attn_out: Vec<f32>,
    h: Vec<f32>,
    mlp_out: Vec<f32>,
    ve_proj: Vec<f32>,
    pooled: Vec<f32>,
    skips: Vec<Vec<f32>>,
}

#[derive(Default)]
struct SdpaHeadScratch {
    scores: Vec<f32>,
    kh: Vec<f32>,
    vh: Vec<f32>,
    y_heads: Vec<f32>,
}

thread_local! {
    static FWD_SCRATCH: RefCell<ForwardScratch> = RefCell::new(ForwardScratch::default());
    static SDPA_SCRATCH: RefCell<SdpaHeadScratch> = RefCell::new(SdpaHeadScratch::default());
}

#[inline]
fn ensure_len(buf: &mut Vec<f32>, len: usize) {
    if buf.len() < len {
        buf.resize(len, 0.0);
    }
}

/// Run the exact `forward_decision` graph. Returns `num_decision_classes` probabilities.
pub fn forward_probs(
    cfg: &SmallModelConfig,
    w: &SmallModelWeights,
    cal: &Calibration,
    rope: &RopeTables,
    bytes: &[u8],
    max_tokens: usize,
) -> Vec<f32> {
    FWD_SCRATCH.with(|cell| {
        if let Ok(mut sc) = cell.try_borrow_mut() {
            forward_probs_with_scratch(cfg, w, cal, rope, bytes, max_tokens, &mut sc)
        } else {
            let mut sc = ForwardScratch::default();
            forward_probs_with_scratch(cfg, w, cal, rope, bytes, max_tokens, &mut sc)
        }
    })
}

fn forward_probs_with_scratch(
    cfg: &SmallModelConfig,
    w: &SmallModelWeights,
    cal: &Calibration,
    rope: &RopeTables,
    bytes: &[u8],
    max_tokens: usize,
    sc: &mut ForwardScratch,
) -> Vec<f32> {
    let c = cfg.n_embd;
    let nh = cfg.n_head;
    let hd = cfg.head_dim;
    let t_max = max_tokens.min(cfg.max_seq_len).max(1);
    let ids = tokenize_bytes(bytes, cfg.vocab_size, t_max);
    let t_len = ids.len();
    let tc = t_len * c;

    // --- Token embeddings (rms_norm per token) ---
    ensure_len(&mut sc.x, tc);
    let x = &mut sc.x[..tc];
    for t in 0..t_len {
        x[t * c..(t + 1) * c].copy_from_slice(&w.wte[ids[t] * c..(ids[t] + 1) * c]);
        rms_norm(&mut x[t * c..(t + 1) * c], c);
    }

    // --- Low-rank value embeddings (raw rows; rms_norm'd later per VE layer) ---
    let ve_len = if cfg.use_value_embeds { t_len * cfg.ve_rank } else { 0 };
    if cfg.use_value_embeds {
        ensure_len(&mut sc.ve_low, ve_len);
        for t in 0..t_len {
            sc.ve_low[t * cfg.ve_rank..(t + 1) * cfg.ve_rank]
                .copy_from_slice(&w.ve_emb[ids[t] * cfg.ve_rank..(ids[t] + 1) * cfg.ve_rank]);
        }
    }
    let ve_low = &sc.ve_low[..ve_len];

    // --- U-Net skip stack (reuse per-slot Vecs across calls) ---
    let mut skip_depth = 0usize;
    if sc.skips.len() < cfg.half {
        sc.skips.resize_with(cfg.half, Vec::new);
    }

    // Scratch buffers reused across layers and calls (row-major [T, width]).
    ensure_len(&mut sc.xn, tc);
    ensure_len(&mut sc.qkv, t_len * 3 * c);
    ensure_len(&mut sc.q, tc);
    ensure_len(&mut sc.k, tc);
    ensure_len(&mut sc.vbuf, tc);
    ensure_len(&mut sc.y, tc);
    ensure_len(&mut sc.attn_out, tc);
    ensure_len(&mut sc.h, t_len * 4 * c);
    ensure_len(&mut sc.mlp_out, tc);
    ensure_len(&mut sc.ve_proj, tc);

    let xn = &mut sc.xn[..tc];
    let qkv = &mut sc.qkv[..t_len * 3 * c];
    let q = &mut sc.q[..tc];
    let k = &mut sc.k[..tc];
    let vbuf = &mut sc.vbuf[..tc];
    let y = &mut sc.y[..tc];
    let attn_out = &mut sc.attn_out[..tc];
    let h = &mut sc.h[..t_len * 4 * c];
    let mlp_out = &mut sc.mlp_out[..tc];
    let ve_proj = &mut sc.ve_proj[..tc];

    for idx in 0..cfg.n_layer {
        // U-Net skip add (pop most recent skip, scale by skip_weights[idx - half]).
        if cfg.use_unet_skips && cfg.half > 0 && idx >= cfg.half && skip_depth > 0 {
            skip_depth -= 1;
            let skip = &sc.skips[skip_depth][..tc];
            let sw = w.skip_weights.get(idx - cfg.half).copied().unwrap_or(1.0);
            for i in 0..tc {
                x[i] += sw * skip[i];
            }
        }

        let bw = &w.blocks[idx];

        // --- Attention block: x += attn(rms_norm(x)) ---
        for tt in 0..t_len {
            xn[tt * c..(tt + 1) * c].copy_from_slice(&x[tt * c..(tt + 1) * c]);
            rms_norm(&mut xn[tt * c..(tt + 1) * c], c);
        }
        // qkv = xn @ qkv -> [T, 3C]
        linear_fast_f32(xn, &bw.qkv, 3 * c, c, t_len, qkv);
        // Split per token into q/k/v, each laid out row-major [T, C].
        for tt in 0..t_len {
            let base = tt * 3 * c;
            q[tt * c..(tt + 1) * c].copy_from_slice(&qkv[base..base + c]);
            k[tt * c..(tt + 1) * c].copy_from_slice(&qkv[base + c..base + 2 * c]);
            vbuf[tt * c..(tt + 1) * c].copy_from_slice(&qkv[base + 2 * c..base + 3 * c]);
        }

        // Low-rank VE blend into v (in-place, no extra ve_h copy).
        if cfg.use_value_embeds && cfg.layer_uses_ve(idx) {
            if let Some(vu) = &bw.ve_up {
                // ve_proj = ve_low @ ve_up -> [T, C]
                linear_fast_f32(ve_low, vu, c, cfg.ve_rank, t_len, ve_proj);
                for tt in 0..t_len {
                    rms_norm(&mut ve_proj[tt * c..(tt + 1) * c], c);
                }
                let lam = 1.0 / (1.0 + (-bw.ve_lambda).exp());
                let one_minus = 1.0 - lam;
                for i in 0..tc {
                    vbuf[i] = one_minus * vbuf[i] + lam * ve_proj[i];
                }
            }
        }

        // QK RMSNorm over head_dim.
        if cfg.use_qk_norm {
            for tt in 0..t_len {
                for hh in 0..nh {
                    rms_norm(&mut q[tt * c + hh * hd..tt * c + (hh + 1) * hd], hd);
                    rms_norm(&mut k[tt * c + hh * hd..tt * c + (hh + 1) * hd], hd);
                }
            }
        }

        // RoPE on q and k.
        let half_d = hd / 2;
        for tt in 0..t_len {
            let pos = rope.pos_of(tt).min(rope.max_pos);
            let (cos_row, sin_row) = (rope.cos_row(pos), rope.sin_row(pos));
            for hh in 0..nh {
                apply_rope(
                    &mut q[tt * c + hh * hd..tt * c + (hh + 1) * hd],
                    half_d,
                    cos_row,
                    sin_row,
                );
                apply_rope(
                    &mut k[tt * c + hh * hd..tt * c + (hh + 1) * hd],
                    half_d,
                    cos_row,
                    sin_row,
                );
            }
        }

        // Causal SDPA per head; scale = 1/sqrt(head_dim).
        sdpa_causal_f32(q, k, vbuf, t_len, nh, hd, y);

        // attn_out = y @ o_proj; x += attn_out
        linear_fast_f32(y, &bw.o_proj, c, c, t_len, attn_out);
        simd_add_inplace_f32(x, attn_out);

        // --- MLP block: x += mlp(rms_norm(x)) ---
        for tt in 0..t_len {
            xn[tt * c..(tt + 1) * c].copy_from_slice(&x[tt * c..(tt + 1) * c]);
            rms_norm(&mut xn[tt * c..(tt + 1) * c], c);
        }
        // h = xn @ fc -> [T, 4C]
        linear_fast_f32(xn, &bw.fc, 4 * c, c, t_len, h);
        let inner = 4 * c;
        if cfg.use_relu_squared {
            simd_relu_squared_inplace_f32(h);
        } else {
            // Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
            for i in 0..t_len * inner {
                h[i] = 0.5 * h[i] * (1.0 + erf_f32(h[i] * std::f32::consts::FRAC_1_SQRT_2));
            }
        }
        // mlp_out = h @ proj -> [T, C]; x += mlp_out
        linear_fast_f32(h, &bw.proj, c, inner, t_len, mlp_out);
        simd_add_inplace_f32(x, mlp_out);

        // U-Net skip push (first half of layers, reusing allocated skip buffer).
        if cfg.use_unet_skips && cfg.half > 0 && idx < cfg.half {
            let slot = &mut sc.skips[skip_depth];
            ensure_len(slot, tc);
            slot[..tc].copy_from_slice(x);
            skip_depth += 1;
        }
    }

    // --- Final rms_norm + mean pooling + decision head ---
    for tt in 0..t_len {
        rms_norm(&mut x[tt * c..(tt + 1) * c], c);
    }
    ensure_len(&mut sc.pooled, c);
    let pooled = &mut sc.pooled[..c];
    pooled.fill(0.0);
    let inv_t = 1.0 / t_len.max(1) as f32;
    for tt in 0..t_len {
        for i in 0..c {
            pooled[i] += x[tt * c + i] * inv_t;
        }
    }
    let nc = cfg.num_decision_classes;
    let mut logits = vec![0.0f32; nc];
    for r in 0..nc {
        logits[r] =
            simd_dot_f32(&w.decision_weight[r * c..(r + 1) * c], pooled, c) + w.decision_bias[r];
    }
    for r in 0..nc {
        logits[r] = (logits[r] + cal.bias[r]) / cal.temperature;
    }
    softmax_inplace(&mut logits, nc);
    logits
}

/// RoPE over one head-dim vector: `(x1*cos - x2*sin, x1*sin + x2*cos)` with `half_d` halves.
#[inline]
fn apply_rope(v: &mut [f32], half_d: usize, cos: &[f32], sin: &[f32]) {
    for j in 0..half_d {
        let x1 = v[j];
        let x2 = v[j + half_d];
        v[j] = x1 * cos[j] - x2 * sin[j];
        v[j + half_d] = x1 * sin[j] + x2 * cos[j];
    }
}

// ---------------------------------------------------------------------------
// SIMD hot kernels (AVX-512F / AVX2+FMA / scalar), runtime-detected
// ---------------------------------------------------------------------------

/// Causal multi-head scaled dot-product attention (`[T, nh*hd] -> [T, nh*hd]`).
/// When the problem is big enough (`nh >= 2 && t_len >= 64`) the heads are independent: each
/// worker reads the shared `q, k, v` and writes only its own disjoint `t_len * hd` output slice,
/// so `nh - 1` heads run on scoped threads and the last head runs on the current thread.
/// Smaller problems run serially (thread spawn would dominate).
fn sdpa_causal_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    t_len: usize,
    nh: usize,
    hd: usize,
    y: &mut [f32],
) {
    let c = nh * hd;
    debug_assert!(y.len() >= t_len * c);
    if nh == 0 || t_len == 0 {
        return;
    }
    let head_stride = t_len * hd;
    if nh >= 2 && t_len >= 32 {
        // One flat output per head, tightly packed `[nh, t_len, hd]`, then gathered into `y`.
        // Reuses thread-local scratch on the caller thread to avoid per-layer heap allocs.
        let total = nh * head_stride;
        let mut y_heads = SDPA_SCRATCH.with(|cell| {
            cell.try_borrow_mut()
                .map(|mut sc| std::mem::take(&mut sc.y_heads))
                .unwrap_or_default()
        });
        ensure_len(&mut y_heads, total);
        let y_slice = &mut y_heads[..total];
        let base = MutF32Ptr(y_slice.as_mut_ptr());
        parallel_for(nh, &|hh| {
            // SAFETY: Each `hh` owns the strictly disjoint slice
            // `[hh * head_stride .. (hh + 1) * head_stride]` within `y_slice`,
            // and `parallel_for` joins all workers before returning.
            let piece = unsafe {
                std::slice::from_raw_parts_mut(base.as_ptr().add(hh * head_stride), head_stride)
            };
            sdpa_causal_single_head_f32(q, k, v, t_len, c, hh * hd, hd, piece);
        });
        for tt in 0..t_len {
            for hh in 0..nh {
                let src_off = hh * head_stride + tt * hd;
                let dst_off = tt * c + hh * hd;
                y[dst_off..dst_off + hd]
                    .copy_from_slice(&y_slice[src_off..src_off + hd]);
            }
        }
        SDPA_SCRATCH.with(|cell| {
            if let Ok(mut sc) = cell.try_borrow_mut() {
                sc.y_heads = y_heads;
            }
        });
        return;
    }
    // Serial path: reuse `y_heads` scratch buffer (taking it out so `SDPA_SCRATCH` is free
    // inside `sdpa_causal_single_head_f32`).
    let mut head_buf = SDPA_SCRATCH.with(|cell| {
        cell.try_borrow_mut()
            .map(|mut sc| std::mem::take(&mut sc.y_heads))
            .unwrap_or_default()
    });
    ensure_len(&mut head_buf, head_stride);
    for hh in 0..nh {
        sdpa_causal_single_head_f32(q, k, v, t_len, c, hh * hd, hd, &mut head_buf[..head_stride]);
        for tt in 0..t_len {
            y[tt * c + hh * hd..tt * c + hh * hd + hd]
                .copy_from_slice(&head_buf[tt * hd..(tt + 1) * hd]);
        }
    }
    SDPA_SCRATCH.with(|cell| {
        if let Ok(mut sc) = cell.try_borrow_mut() {
            sc.y_heads = head_buf;
        }
    });
}

/// Causal SDPA for a single head: reads `q, k, v` at stride `c` starting at column `h_off`,
/// and writes the tightly packed `[t_len, hd]` result into `y_head`. Dispatches to the
/// AVX-512F / AVX2+FMA / scalar kernel chosen at runtime.
fn sdpa_causal_single_head_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    t_len: usize,
    c: usize,
    h_off: usize,
    hd: usize,
    y_head: &mut [f32],
) {
    debug_assert!(y_head.len() >= t_len * hd);
    #[cfg(target_arch = "x86_64")]
    {
        unsafe {
            if is_x86_feature_detected!("avx512f") {
                sdpa_causal_single_head_avx512(q, k, v, t_len, c, h_off, hd, &mut y_head[..t_len * hd]);
                return;
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                sdpa_causal_single_head_avx2(q, k, v, t_len, c, h_off, hd, &mut y_head[..t_len * hd]);
                return;
            }
        }
    }
    let scale = 1.0 / (hd as f32).sqrt();
    let mut scores = vec![0.0f32; t_len];
    for tt in 0..t_len {
        let mut mx = f32::NEG_INFINITY;
        for st in 0..=tt {
            let mut dot = 0.0f32;
            for i in 0..hd {
                dot += q[tt * c + h_off + i] * k[st * c + h_off + i];
            }
            let s = dot * scale;
            scores[st] = s;
            if s > mx {
                mx = s;
            }
        }
        let mut sum = 0.0f32;
        for st in 0..=tt {
            let e = (scores[st] - mx).exp();
            scores[st] = e;
            sum += e;
        }
        let inv = 1.0 / sum.max(1e-12);
        let dst = &mut y_head[tt * hd..(tt + 1) * hd];
        dst.fill(0.0);
        for st in 0..=tt {
            let p = scores[st] * inv;
            for i in 0..hd {
                dst[i] += p * v[st * c + h_off + i];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn exp_avx512_ps(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    // Standard Cody-Waite range reduction + degree-5 minimax polynomial (< 3e-7 rel error).
    let clamped = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(88.37626f32)), _mm512_set1_ps(-88.37626f32));
    let log2e = _mm512_set1_ps(1.4426950408889634f32);
    let ln2_hi = _mm512_set1_ps(0.693359375f32);
    let ln2_lo = _mm512_set1_ps(-2.12194440e-4f32);

    let fx = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(clamped, log2e)); // round to nearest
    let r = _mm512_fnmadd_ps(fx, ln2_lo, _mm512_fnmadd_ps(fx, ln2_hi, clamped));

    // p(r) = 1 + r + r^2*(c2 + r*(c3 + r*(c4 + r*c5)))
    let mut p = _mm512_set1_ps(1.3888889e-3f32); // 1/720
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.333333e-3f32)); // 1/120
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1666668e-2f32)); // 1/24
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666667e-1f32)); // 1/6
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f32));
    let r2 = _mm512_mul_ps(r, r);
    p = _mm512_fmadd_ps(p, r2, _mm512_add_ps(r, _mm512_set1_ps(1.0f32)));

    let k_i32 = _mm512_cvtps_epi32(fx);
    let pow2k = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(k_i32, _mm512_set1_epi32(127)), 23));
    _mm512_mul_ps(p, pow2k)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sdpa_causal_single_head_avx512(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    t_len: usize,
    c: usize,
    h_off: usize,
    hd: usize,
    y_head: &mut [f32],
) {
    debug_assert!(y_head.len() >= t_len * hd);
    use std::arch::x86_64::*;
    let scale = 1.0 / (hd as f32).sqrt();
    let (mut scores_guard, mut kh_guard, mut vh_guard) = SDPA_SCRATCH.with(|cell| {
        cell.try_borrow_mut()
            .map(|mut sc| {
                (
                    std::mem::take(&mut sc.scores),
                    std::mem::take(&mut sc.kh),
                    std::mem::take(&mut sc.vh),
                )
            })
            .unwrap_or_default()
    });
    ensure_len(&mut scores_guard, t_len);
    ensure_len(&mut kh_guard, t_len * hd);
    ensure_len(&mut vh_guard, t_len * hd);
    let scores = &mut scores_guard[..t_len];
    let kh = &mut kh_guard[..t_len * hd];
    let vh = &mut vh_guard[..t_len * hd];
    for st in 0..t_len {
        kh[st * hd..(st + 1) * hd].copy_from_slice(&k[st * c + h_off..st * c + h_off + hd]);
        vh[st * hd..(st + 1) * hd].copy_from_slice(&v[st * c + h_off..st * c + h_off + hd]);
    }
    let kp = kh.as_ptr();
    let vp = vh.as_ptr();
    let yp = y_head.as_mut_ptr();

    if hd == 32 {
        let vscale = _mm512_set1_ps(scale);
        let sp = scores.as_mut_ptr();
        for tt in 0..t_len {
            let qp = q.as_ptr().add(tt * c + h_off);
            let q0 = _mm512_mul_ps(_mm512_loadu_ps(qp), vscale);
            let q1 = _mm512_mul_ps(_mm512_loadu_ps(qp.add(16)), vscale);
            let len = tt + 1;
            let mut mx = f32::NEG_INFINITY;
            let mut st = 0usize;
            while st + 4 <= len {
                let k0 = kp.add(st * 32);
                let k1 = kp.add((st + 1) * 32);
                let k2 = kp.add((st + 2) * 32);
                let k3 = kp.add((st + 3) * 32);
                let p0 = _mm512_fmadd_ps(q1, _mm512_loadu_ps(k0.add(16)), _mm512_mul_ps(q0, _mm512_loadu_ps(k0)));
                let p1 = _mm512_fmadd_ps(q1, _mm512_loadu_ps(k1.add(16)), _mm512_mul_ps(q0, _mm512_loadu_ps(k1)));
                let p2 = _mm512_fmadd_ps(q1, _mm512_loadu_ps(k2.add(16)), _mm512_mul_ps(q0, _mm512_loadu_ps(k2)));
                let p3 = _mm512_fmadd_ps(q1, _mm512_loadu_ps(k3.add(16)), _mm512_mul_ps(q0, _mm512_loadu_ps(k3)));
                let s0 = hsum_avx512(p0);
                let s1 = hsum_avx512(p1);
                let s2 = hsum_avx512(p2);
                let s3 = hsum_avx512(p3);
                *sp.add(st) = s0;
                *sp.add(st + 1) = s1;
                *sp.add(st + 2) = s2;
                *sp.add(st + 3) = s3;
                mx = mx.max(s0).max(s1).max(s2).max(s3);
                st += 4;
            }
            while st < len {
                let ks = kp.add(st * 32);
                let prod = _mm512_fmadd_ps(
                    q1,
                    _mm512_loadu_ps(ks.add(16)),
                    _mm512_mul_ps(q0, _mm512_loadu_ps(ks)),
                );
                let s = hsum_avx512(prod);
                *sp.add(st) = s;
                if s > mx {
                    mx = s;
                }
                st += 1;
            }
            let vmx = _mm512_set1_ps(mx);
            let mut vsum = _mm512_setzero_ps();
            st = 0;
            while st + 16 <= len {
                let e = exp_avx512_ps(_mm512_sub_ps(_mm512_loadu_ps(sp.add(st)), vmx));
                _mm512_storeu_ps(sp.add(st), e);
                vsum = _mm512_add_ps(vsum, e);
                st += 16;
            }
            let mut sum = hsum_avx512(vsum);
            while st < len {
                let e = (*sp.add(st) - mx).exp();
                *sp.add(st) = e;
                sum += e;
                st += 1;
            }
            let vinv = _mm512_set1_ps(1.0 / sum.max(1e-12));
            let mut acc0a = _mm512_setzero_ps();
            let mut acc1a = _mm512_setzero_ps();
            let mut acc0b = _mm512_setzero_ps();
            let mut acc1b = _mm512_setzero_ps();
            st = 0;
            while st + 2 <= len {
                let w0 = _mm512_set1_ps(*sp.add(st));
                let w1 = _mm512_set1_ps(*sp.add(st + 1));
                let vs0 = vp.add(st * 32);
                let vs1 = vp.add((st + 1) * 32);
                acc0a = _mm512_fmadd_ps(w0, _mm512_loadu_ps(vs0), acc0a);
                acc1a = _mm512_fmadd_ps(w0, _mm512_loadu_ps(vs0.add(16)), acc1a);
                acc0b = _mm512_fmadd_ps(w1, _mm512_loadu_ps(vs1), acc0b);
                acc1b = _mm512_fmadd_ps(w1, _mm512_loadu_ps(vs1.add(16)), acc1b);
                st += 2;
            }
            if st < len {
                let w0 = _mm512_set1_ps(*sp.add(st));
                let vs0 = vp.add(st * 32);
                acc0a = _mm512_fmadd_ps(w0, _mm512_loadu_ps(vs0), acc0a);
                acc1a = _mm512_fmadd_ps(w0, _mm512_loadu_ps(vs0.add(16)), acc1a);
            }
            let acc0 = _mm512_mul_ps(_mm512_add_ps(acc0a, acc0b), vinv);
            let acc1 = _mm512_mul_ps(_mm512_add_ps(acc1a, acc1b), vinv);
            let dst = yp.add(tt * 32);
            _mm512_storeu_ps(dst, acc0);
            _mm512_storeu_ps(dst.add(16), acc1);
        }
    } else {
        for tt in 0..t_len {
            let qp = q.as_ptr().add(tt * c + h_off);
            let mut mx = f32::NEG_INFINITY;
            for st in 0..=tt {
                let s = dot_avx512(qp, kp.add(st * hd), hd) * scale;
                *scores.get_unchecked_mut(st) = s;
                if s > mx {
                    mx = s;
                }
            }
            let mut sum = 0.0f32;
            for st in 0..=tt {
                let e = (*scores.get_unchecked(st) - mx).exp();
                *scores.get_unchecked_mut(st) = e;
                sum += e;
            }
            let inv = 1.0 / sum.max(1e-12);
            let dst = yp.add(tt * hd);
            std::ptr::write_bytes(dst, 0, hd);
            for st in 0..=tt {
                scalar_axpy_avx512(dst, *scores.get_unchecked(st) * inv, vp.add(st * hd), hd);
            }
        }
    }
    SDPA_SCRATCH.with(|cell| {
        if let Ok(mut sc) = cell.try_borrow_mut() {
            sc.scores = scores_guard;
            sc.kh = kh_guard;
            sc.vh = vh_guard;
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sdpa_causal_single_head_avx2(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    t_len: usize,
    c: usize,
    h_off: usize,
    hd: usize,
    y_head: &mut [f32],
) {
    debug_assert!(y_head.len() >= t_len * hd);
    let scale = 1.0 / (hd as f32).sqrt();
    let mut scores = vec![0.0f32; t_len];
    let mut kh = vec![0.0f32; t_len * hd];
    let mut vh = vec![0.0f32; t_len * hd];
    for st in 0..t_len {
        kh[st * hd..(st + 1) * hd].copy_from_slice(&k[st * c + h_off..st * c + h_off + hd]);
        vh[st * hd..(st + 1) * hd].copy_from_slice(&v[st * c + h_off..st * c + h_off + hd]);
    }
    let kp = kh.as_ptr();
    let vp = vh.as_ptr();
    let yp = y_head.as_mut_ptr();
    for tt in 0..t_len {
        let qp = q.as_ptr().add(tt * c + h_off);
        let mut mx = f32::NEG_INFINITY;
        for st in 0..=tt {
            let s = dot_avx2(qp, kp.add(st * hd), hd) * scale;
            *scores.get_unchecked_mut(st) = s;
            if s > mx {
                mx = s;
            }
        }
        let mut sum = 0.0f32;
        for st in 0..=tt {
            let e = (*scores.get_unchecked(st) - mx).exp();
            *scores.get_unchecked_mut(st) = e;
            sum += e;
        }
        let inv = 1.0 / sum.max(1e-12);
        let dst = yp.add(tt * hd);
        std::ptr::write_bytes(dst, 0, hd);
        for st in 0..=tt {
            scalar_axpy_avx2(dst, *scores.get_unchecked(st) * inv, vp.add(st * hd), hd);
        }
    }
}

/// `dot(v, v)` accumulator over `n` elements (used by rms_norm), ISA-detected.
pub fn simd_dot_self_acc(v: &[f32], n: usize, acc: &mut f32) {
    #[cfg(target_arch = "x86_64")]
    {
        unsafe {
            if is_x86_feature_detected!("avx512f") {
                *acc += dot_avx512(v.as_ptr(), v.as_ptr(), n);
                return;
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                *acc += dot_avx2(v.as_ptr(), v.as_ptr(), n);
                return;
            }
        }
    }
    let mut s = 0.0f32;
    for &x in &v[..n] {
        s += x * x;
    }
    *acc += s;
}

/// `dot(a, b)` over `n` elements, ISA-detected.
pub fn simd_dot_f32(a: &[f32], b: &[f32], n: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        unsafe {
            if is_x86_feature_detected!("avx512f") {
                return dot_avx512(a.as_ptr(), b.as_ptr(), n);
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return dot_avx2(a.as_ptr(), b.as_ptr(), n);
            }
        }
    }
    let mut s = 0.0f32;
    for i in 0..n {
        s += a[i] * b[i];
    }
    s
}

/// `y[..n] += a * b` elementwise, ISA-detected.
pub fn simd_axpy_f32(y: &mut [f32], a: &[f32], b: &[f32], n: usize) {
    debug_assert!(y.len() >= n && a.len() >= n && b.len() >= n);
    #[cfg(target_arch = "x86_64")]
    {
        unsafe {
            if is_x86_feature_detected!("avx512f") {
                axpy_avx512(y.as_mut_ptr(), a.as_ptr(), b.as_ptr(), n);
                return;
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                axpy_avx2(y.as_mut_ptr(), a.as_ptr(), b.as_ptr(), n);
                return;
            }
        }
    }
    for i in 0..n {
        y[i] += a[i] * b[i];
    }
}

/// `y[..n] += alpha * x[..n]` (scalar-vector FMA), ISA-detected.
pub fn simd_scalar_axpy_f32(y: &mut [f32], alpha: f32, x: &[f32], n: usize) {
    debug_assert!(y.len() >= n && x.len() >= n);
    #[cfg(target_arch = "x86_64")]
    {
        unsafe {
            if is_x86_feature_detected!("avx512f") {
                scalar_axpy_avx512(y.as_mut_ptr(), alpha, x.as_ptr(), n);
                return;
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                scalar_axpy_avx2(y.as_mut_ptr(), alpha, x.as_ptr(), n);
                return;
            }
        }
    }
    for i in 0..n {
        y[i] += alpha * x[i];
    }
}

/// Outer-product GEMM with pre-transposed weight `w_t[k, n]`: `out[t, r] = sum_k x[t, k] * w_t[k, r]`.
/// Zero horizontal reductions: 4 tokens x 32 cols = 8 ZMM accumulators (AVX-512F) or 4x16 (AVX2+FMA).
pub fn linear_transposed_f32(x: &[f32], w_t: &[f32], n: usize, k: usize, m: usize, out: &mut [f32]) {
    debug_assert!(out.len() >= m * n && w_t.len() >= k * n && x.len() >= m * k);
    if m == 0 || n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        unsafe {
            if is_x86_feature_detected!("avx512f") {
                linear_transposed_avx512(x, w_t, n, k, m, out);
                return;
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                linear_transposed_avx2(x, w_t, n, k, m, out);
                return;
            }
        }
    }
    out[..m * n].fill(0.0);
    for t in 0..m {
        for kk in 0..k {
            let xv = x[t * k + kk];
            let wr = &w_t[kk * n..(kk + 1) * n];
            let or = &mut out[t * n..(t + 1) * n];
            for r in 0..n {
                or[r] += xv * wr[r];
            }
        }
    }
}

/// Dispatch a matmul against a [`FastWeight`] layout, choosing the packed32 path when the weight
/// was packed and falling back to the transposed kernel otherwise.
#[inline]
pub fn linear_fast_f32(
    x: &[f32],
    w: &FastWeight,
    n: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
) {
    match w {
        FastWeight::Packed32(p) => linear_packed32_f32(x, p, n, k, m, out),
        FastWeight::Transposed(t) => linear_transposed_f32(x, t, n, k, m, out),
    }
}

/// Outer-product GEMM over a 32-column-packed weight `[n/32, k, 32]`:
/// `out[t, r] = sum_kk x[t, kk] * packed[(r/32)*k*32 + kk*32 + (r%32)]`.
///
/// The packing keeps each 32-column weight slab contiguous in memory (`+32` floats per `kk` step)
/// so the AVX-512 kernel streams it from L1 instead of striding by `n`. Large problems (`m` and
/// `m*k*n` both big enough) are split across up to 4 threads over disjoint row chunks.
pub fn linear_packed32_f32(
    x: &[f32],
    packed: &[f32],
    n: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
) {
    assert!(n % 32 == 0, "linear_packed32_f32: n ({n}) must be a multiple of 32");
    assert!(packed.len() >= n * k, "linear_packed32_f32: packed too small");
    assert!(x.len() >= m * k, "linear_packed32_f32: x too small");
    assert!(out.len() >= m * n, "linear_packed32_f32: out too small");
    if m == 0 || n == 0 {
        return;
    }
    let out = &mut out[..m * n];
    if k == 0 {
        out.fill(0.0);
        return;
    }
    let x = &x[..m * k];
    let packed = &packed[..n * k];

    // Split large work across up to 8 persistent worker tasks over disjoint output-row chunks.
    let m_k_n = m.saturating_mul(k).saturating_mul(n);
    if m >= 32 && m_k_n >= 512_000 {
        let max_chunks = if m >= 96 && m_k_n >= 4_000_000 { 8usize } else { 4usize };
        let align = if m >= 96 && max_chunks == 8 { 12usize } else { 6usize };
        let mut t0 = 0usize;
        let mut chunks = [(0usize, 0usize); 8];
        let mut n_chunks = 0usize;
        let base = (m + max_chunks - 1) / max_chunks;
        let chunk = (((base + align - 1) / align) * align).max(align);
        while t0 < m && n_chunks < max_chunks {
            let t1 = if n_chunks + 1 == max_chunks {
                m
            } else {
                (t0 + chunk).min(m)
            };
            chunks[n_chunks] = (t0, t1);
            n_chunks += 1;
            t0 = t1;
        }
        if n_chunks > 1 {
            let out_base = MutF32Ptr(out.as_mut_ptr());
            parallel_for(n_chunks, &|ci| {
                let (a, b) = chunks[ci];
                // SAFETY: `chunks[..n_chunks]` partition `0..m` into strictly disjoint
                // row ranges `[a..b)`, so `[a * n .. b * n]` slices never overlap, and
                // `parallel_for` joins all workers before returning.
                let piece = unsafe {
                    std::slice::from_raw_parts_mut(out_base.as_ptr().add(a * n), (b - a) * n)
                };
                linear_packed32_chunk(&x[a * k..b * k], packed, n, k, b - a, piece);
            });
            return;
        }
    }
    linear_packed32_chunk(x, packed, n, k, m, out);
}

/// Run the packed32 GEMM over exactly `m` tokens (`x.len() == m * k`, `out.len() == m * n`).
fn linear_packed32_chunk(
    x: &[f32],
    packed: &[f32],
    n: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), m * k);
    debug_assert_eq!(out.len(), m * n);
    if m == 0 {
        return;
    }
    let xs = x;
    let os = out;
    #[cfg(target_arch = "x86_64")]
    {
        unsafe {
            if is_x86_feature_detected!("avx512f") {
                linear_packed32_avx512(xs, packed, n, k, m, os);
                return;
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                linear_packed32_avx2(xs, packed, n, k, m, os);
                return;
            }
        }
    }
    linear_packed32_scalar(xs, packed, n, k, m, os);
}

/// Portable (scalar) packed32 outer-product GEMM: `out[t, r] = sum_kk x[t, kk] * packed[slab, kk, lane]`.
#[inline]
fn linear_packed32_scalar(
    x: &[f32],
    packed: &[f32],
    n: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
) {
    out[..m * n].fill(0.0);
    let nslabs = n / 32;
    for slab in 0..nslabs {
        let wslab = &packed[slab * k * 32..(slab + 1) * k * 32];
        for t in 0..m {
            let xr = &x[t * k..(t + 1) * k];
            let or = &mut out[t * n + slab * 32..t * n + (slab + 1) * 32];
            for kk in 0..k {
                let xv = xr[kk];
                let wr = &wslab[kk * 32..(kk + 1) * 32];
                for lane in 0..32 {
                    or[lane] += xv * wr[lane];
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn linear_packed32_avx512(
    x: &[f32],
    packed: &[f32],
    n: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let xp = x.as_ptr();
    let wp = packed.as_ptr();
    let op = out.as_mut_ptr();
    let nslabs = n / 32;
    // Outer loop over contiguous 32-col weight slabs: each slab is k*32 floats streamed sequentially.
    for slab in 0..nslabs {
        let wslab = wp.add(slab * k * 32);
        let mut t = 0usize;
        // 12 tokens x 32 cols = 24 ZMM accumulators (halves weight-slab loads vs 6-token tile).
        while t + 12 <= m {
            let mut acc = [_mm512_setzero_ps(); 24];
            let xs = [
                xp.add(t * k),
                xp.add((t + 1) * k),
                xp.add((t + 2) * k),
                xp.add((t + 3) * k),
                xp.add((t + 4) * k),
                xp.add((t + 5) * k),
                xp.add((t + 6) * k),
                xp.add((t + 7) * k),
                xp.add((t + 8) * k),
                xp.add((t + 9) * k),
                xp.add((t + 10) * k),
                xp.add((t + 11) * k),
            ];
            for kk in 0..k {
                let wr = wslab.add(kk * 32);
                let w0 = _mm512_loadu_ps(wr);
                let w1 = _mm512_loadu_ps(wr.add(16));
                for r in 0..12 {
                    let b = _mm512_set1_ps(*xs[r].add(kk));
                    acc[r * 2] = _mm512_fmadd_ps(b, w0, acc[r * 2]);
                    acc[r * 2 + 1] = _mm512_fmadd_ps(b, w1, acc[r * 2 + 1]);
                }
            }
            for r in 0..12 {
                let o = op.add((t + r) * n + slab * 32);
                _mm512_storeu_ps(o, acc[r * 2]);
                _mm512_storeu_ps(o.add(16), acc[r * 2 + 1]);
            }
            t += 12;
        }
        // 6 tokens x 32 cols = 12 ZMM accumulators (6 high + 6 low halves of 2x ZMM each slab).
        while t + 6 <= m {
            let mut acc = [_mm512_setzero_ps(); 12];
            let x0 = xp.add(t * k);
            let x1 = xp.add((t + 1) * k);
            let x2 = xp.add((t + 2) * k);
            let x3 = xp.add((t + 3) * k);
            let x4 = xp.add((t + 4) * k);
            let x5 = xp.add((t + 5) * k);
            for kk in 0..k {
                let wr = wslab.add(kk * 32);
                let w0 = _mm512_loadu_ps(wr);
                let w1 = _mm512_loadu_ps(wr.add(16));
                let b0 = _mm512_set1_ps(*x0.add(kk));
                acc[0] = _mm512_fmadd_ps(b0, w0, acc[0]);
                acc[1] = _mm512_fmadd_ps(b0, w1, acc[1]);
                let b1 = _mm512_set1_ps(*x1.add(kk));
                acc[2] = _mm512_fmadd_ps(b1, w0, acc[2]);
                acc[3] = _mm512_fmadd_ps(b1, w1, acc[3]);
                let b2 = _mm512_set1_ps(*x2.add(kk));
                acc[4] = _mm512_fmadd_ps(b2, w0, acc[4]);
                acc[5] = _mm512_fmadd_ps(b2, w1, acc[5]);
                let b3 = _mm512_set1_ps(*x3.add(kk));
                acc[6] = _mm512_fmadd_ps(b3, w0, acc[6]);
                acc[7] = _mm512_fmadd_ps(b3, w1, acc[7]);
                let b4 = _mm512_set1_ps(*x4.add(kk));
                acc[8] = _mm512_fmadd_ps(b4, w0, acc[8]);
                acc[9] = _mm512_fmadd_ps(b4, w1, acc[9]);
                let b5 = _mm512_set1_ps(*x5.add(kk));
                acc[10] = _mm512_fmadd_ps(b5, w0, acc[10]);
                acc[11] = _mm512_fmadd_ps(b5, w1, acc[11]);
            }
            let o = op.add(t * n + slab * 32);
            _mm512_storeu_ps(o, acc[0]);
            _mm512_storeu_ps(o.add(16), acc[1]);
            let o1 = op.add((t + 1) * n + slab * 32);
            _mm512_storeu_ps(o1, acc[2]);
            _mm512_storeu_ps(o1.add(16), acc[3]);
            let o2 = op.add((t + 2) * n + slab * 32);
            _mm512_storeu_ps(o2, acc[4]);
            _mm512_storeu_ps(o2.add(16), acc[5]);
            let o3 = op.add((t + 3) * n + slab * 32);
            _mm512_storeu_ps(o3, acc[6]);
            _mm512_storeu_ps(o3.add(16), acc[7]);
            let o4 = op.add((t + 4) * n + slab * 32);
            _mm512_storeu_ps(o4, acc[8]);
            _mm512_storeu_ps(o4.add(16), acc[9]);
            let o5 = op.add((t + 5) * n + slab * 32);
            _mm512_storeu_ps(o5, acc[10]);
            _mm512_storeu_ps(o5.add(16), acc[11]);
            t += 6;
        }
        // Tail: < 6 remaining tokens.
        while t < m {
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let xr = xp.add(t * k);
            for kk in 0..k {
                let wr = wslab.add(kk * 32);
                let b = _mm512_set1_ps(*xr.add(kk));
                acc0 = _mm512_fmadd_ps(b, _mm512_loadu_ps(wr), acc0);
                acc1 = _mm512_fmadd_ps(b, _mm512_loadu_ps(wr.add(16)), acc1);
            }
            let o = op.add(t * n + slab * 32);
            _mm512_storeu_ps(o, acc0);
            _mm512_storeu_ps(o.add(16), acc1);
            t += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn linear_packed32_avx2(
    x: &[f32],
    packed: &[f32],
    n: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let xp = x.as_ptr();
    let wp = packed.as_ptr();
    let op = out.as_mut_ptr();
    let nslabs = n / 32;
    for slab in 0..nslabs {
        let wslab = wp.add(slab * k * 32);
        let mut t = 0usize;
        while t + 2 <= m {
            let mut acc = [_mm256_setzero_ps(); 8];
            let x0 = xp.add(t * k);
            let x1 = xp.add((t + 1) * k);
            for kk in 0..k {
                let wr = wslab.add(kk * 32);
                let w0 = _mm256_loadu_ps(wr);
                let w1 = _mm256_loadu_ps(wr.add(8));
                let w2 = _mm256_loadu_ps(wr.add(16));
                let w3 = _mm256_loadu_ps(wr.add(24));
                let b0 = _mm256_set1_ps(*x0.add(kk));
                acc[0] = _mm256_fmadd_ps(b0, w0, acc[0]);
                acc[1] = _mm256_fmadd_ps(b0, w1, acc[1]);
                acc[2] = _mm256_fmadd_ps(b0, w2, acc[2]);
                acc[3] = _mm256_fmadd_ps(b0, w3, acc[3]);
                let b1 = _mm256_set1_ps(*x1.add(kk));
                acc[4] = _mm256_fmadd_ps(b1, w0, acc[4]);
                acc[5] = _mm256_fmadd_ps(b1, w1, acc[5]);
                acc[6] = _mm256_fmadd_ps(b1, w2, acc[6]);
                acc[7] = _mm256_fmadd_ps(b1, w3, acc[7]);
            }
            let o = op.add(t * n + slab * 32);
            _mm256_storeu_ps(o, acc[0]);
            _mm256_storeu_ps(o.add(8), acc[1]);
            _mm256_storeu_ps(o.add(16), acc[2]);
            _mm256_storeu_ps(o.add(24), acc[3]);
            let o1 = op.add((t + 1) * n + slab * 32);
            _mm256_storeu_ps(o1, acc[4]);
            _mm256_storeu_ps(o1.add(8), acc[5]);
            _mm256_storeu_ps(o1.add(16), acc[6]);
            _mm256_storeu_ps(o1.add(24), acc[7]);
            t += 2;
        }
        while t < m {
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let xr = xp.add(t * k);
            for kk in 0..k {
                let wr = wslab.add(kk * 32);
                let b = _mm256_set1_ps(*xr.add(kk));
                acc0 = _mm256_fmadd_ps(b, _mm256_loadu_ps(wr), acc0);
                acc1 = _mm256_fmadd_ps(b, _mm256_loadu_ps(wr.add(8)), acc1);
                acc2 = _mm256_fmadd_ps(b, _mm256_loadu_ps(wr.add(16)), acc2);
                acc3 = _mm256_fmadd_ps(b, _mm256_loadu_ps(wr.add(24)), acc3);
            }
            let o = op.add(t * n + slab * 32);
            _mm256_storeu_ps(o, acc0);
            _mm256_storeu_ps(o.add(8), acc1);
            _mm256_storeu_ps(o.add(16), acc2);
            _mm256_storeu_ps(o.add(24), acc3);
            t += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn linear_transposed_avx512(
    x: &[f32],
    w_t: &[f32],
    n: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let xp_base = x.as_ptr();
    let wp_base = w_t.as_ptr();
    let op_base = out.as_mut_ptr();

    // Outer loop over 32-col weight slabs (32 * k * 4B <= 64 KB -> L1/L2 resident across all m tokens!).
    let mut r = 0usize;
    while r + 32 <= n {
        let mut t = 0usize;
        while t + 6 <= m {
            let x0 = xp_base.add(t * k);
            let x1 = xp_base.add((t + 1) * k);
            let x2 = xp_base.add((t + 2) * k);
            let x3 = xp_base.add((t + 3) * k);
            let x4 = xp_base.add((t + 4) * k);
            let x5 = xp_base.add((t + 5) * k);

            let mut c00 = _mm512_setzero_ps();
            let mut c01 = _mm512_setzero_ps();
            let mut c10 = _mm512_setzero_ps();
            let mut c11 = _mm512_setzero_ps();
            let mut c20 = _mm512_setzero_ps();
            let mut c21 = _mm512_setzero_ps();
            let mut c30 = _mm512_setzero_ps();
            let mut c31 = _mm512_setzero_ps();
            let mut c40 = _mm512_setzero_ps();
            let mut c41 = _mm512_setzero_ps();
            let mut c50 = _mm512_setzero_ps();
            let mut c51 = _mm512_setzero_ps();

            for kk in 0..k {
                let wr = wp_base.add(kk * n + r);
                let w0 = _mm512_loadu_ps(wr);
                let w1 = _mm512_loadu_ps(wr.add(16));

                let b0 = _mm512_set1_ps(*x0.add(kk));
                c00 = _mm512_fmadd_ps(b0, w0, c00);
                c01 = _mm512_fmadd_ps(b0, w1, c01);

                let b1 = _mm512_set1_ps(*x1.add(kk));
                c10 = _mm512_fmadd_ps(b1, w0, c10);
                c11 = _mm512_fmadd_ps(b1, w1, c11);

                let b2 = _mm512_set1_ps(*x2.add(kk));
                c20 = _mm512_fmadd_ps(b2, w0, c20);
                c21 = _mm512_fmadd_ps(b2, w1, c21);

                let b3 = _mm512_set1_ps(*x3.add(kk));
                c30 = _mm512_fmadd_ps(b3, w0, c30);
                c31 = _mm512_fmadd_ps(b3, w1, c31);

                let b4 = _mm512_set1_ps(*x4.add(kk));
                c40 = _mm512_fmadd_ps(b4, w0, c40);
                c41 = _mm512_fmadd_ps(b4, w1, c41);

                let b5 = _mm512_set1_ps(*x5.add(kk));
                c50 = _mm512_fmadd_ps(b5, w0, c50);
                c51 = _mm512_fmadd_ps(b5, w1, c51);
            }
            _mm512_storeu_ps(op_base.add(t * n + r), c00);
            _mm512_storeu_ps(op_base.add(t * n + r + 16), c01);
            _mm512_storeu_ps(op_base.add((t + 1) * n + r), c10);
            _mm512_storeu_ps(op_base.add((t + 1) * n + r + 16), c11);
            _mm512_storeu_ps(op_base.add((t + 2) * n + r), c20);
            _mm512_storeu_ps(op_base.add((t + 2) * n + r + 16), c21);
            _mm512_storeu_ps(op_base.add((t + 3) * n + r), c30);
            _mm512_storeu_ps(op_base.add((t + 3) * n + r + 16), c31);
            _mm512_storeu_ps(op_base.add((t + 4) * n + r), c40);
            _mm512_storeu_ps(op_base.add((t + 4) * n + r + 16), c41);
            _mm512_storeu_ps(op_base.add((t + 5) * n + r), c50);
            _mm512_storeu_ps(op_base.add((t + 5) * n + r + 16), c51);
            t += 6;
        }
        while t < m {
            let xr = xp_base.add(t * k);
            let mut c0 = _mm512_setzero_ps();
            let mut c1 = _mm512_setzero_ps();
            for kk in 0..k {
                let wr = wp_base.add(kk * n + r);
                let b = _mm512_set1_ps(*xr.add(kk));
                c0 = _mm512_fmadd_ps(b, _mm512_loadu_ps(wr), c0);
                c1 = _mm512_fmadd_ps(b, _mm512_loadu_ps(wr.add(16)), c1);
            }
            _mm512_storeu_ps(op_base.add(t * n + r), c0);
            _mm512_storeu_ps(op_base.add(t * n + r + 16), c1);
            t += 1;
        }
        r += 32;
    }
    while r + 16 <= n {
        for t in 0..m {
            let xr = xp_base.add(t * k);
            let mut c0 = _mm512_setzero_ps();
            for kk in 0..k {
                let w0 = _mm512_loadu_ps(wp_base.add(kk * n + r));
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(*xr.add(kk)), w0, c0);
            }
            _mm512_storeu_ps(op_base.add(t * n + r), c0);
        }
        r += 16;
    }
    while r < n {
        for t in 0..m {
            let xr = xp_base.add(t * k);
            let mut s = 0.0f32;
            for kk in 0..k {
                s += *xr.add(kk) * *wp_base.add(kk * n + r);
            }
            *op_base.add(t * n + r) = s;
        }
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn linear_transposed_avx2(
    x: &[f32],
    w_t: &[f32],
    n: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let xp_base = x.as_ptr();
    let wp_base = w_t.as_ptr();
    let op_base = out.as_mut_ptr();
    let mut t = 0usize;
    while t + 4 <= m {
        let x0 = xp_base.add(t * k);
        let x1 = xp_base.add((t + 1) * k);
        let x2 = xp_base.add((t + 2) * k);
        let x3 = xp_base.add((t + 3) * k);
        let mut r = 0usize;
        while r + 16 <= n {
            let mut c00 = _mm256_setzero_ps();
            let mut c01 = _mm256_setzero_ps();
            let mut c10 = _mm256_setzero_ps();
            let mut c11 = _mm256_setzero_ps();
            let mut c20 = _mm256_setzero_ps();
            let mut c21 = _mm256_setzero_ps();
            let mut c30 = _mm256_setzero_ps();
            let mut c31 = _mm256_setzero_ps();
            for kk in 0..k {
                let wr = wp_base.add(kk * n + r);
                let w0 = _mm256_loadu_ps(wr);
                let w1 = _mm256_loadu_ps(wr.add(8));
                let b0 = _mm256_set1_ps(*x0.add(kk));
                c00 = _mm256_fmadd_ps(b0, w0, c00);
                c01 = _mm256_fmadd_ps(b0, w1, c01);
                let b1 = _mm256_set1_ps(*x1.add(kk));
                c10 = _mm256_fmadd_ps(b1, w0, c10);
                c11 = _mm256_fmadd_ps(b1, w1, c11);
                let b2 = _mm256_set1_ps(*x2.add(kk));
                c20 = _mm256_fmadd_ps(b2, w0, c20);
                c21 = _mm256_fmadd_ps(b2, w1, c21);
                let b3 = _mm256_set1_ps(*x3.add(kk));
                c30 = _mm256_fmadd_ps(b3, w0, c30);
                c31 = _mm256_fmadd_ps(b3, w1, c31);
            }
            _mm256_storeu_ps(op_base.add(t * n + r), c00);
            _mm256_storeu_ps(op_base.add(t * n + r + 8), c01);
            _mm256_storeu_ps(op_base.add((t + 1) * n + r), c10);
            _mm256_storeu_ps(op_base.add((t + 1) * n + r + 8), c11);
            _mm256_storeu_ps(op_base.add((t + 2) * n + r), c20);
            _mm256_storeu_ps(op_base.add((t + 2) * n + r + 8), c21);
            _mm256_storeu_ps(op_base.add((t + 3) * n + r), c30);
            _mm256_storeu_ps(op_base.add((t + 3) * n + r + 8), c31);
            r += 16;
        }
        while r < n {
            for dt in 0..4 {
                let xr = xp_base.add((t + dt) * k);
                let mut s = 0.0f32;
                for kk in 0..k {
                    s += *xr.add(kk) * *wp_base.add(kk * n + r);
                }
                *op_base.add((t + dt) * n + r) = s;
            }
            r += 1;
        }
        t += 4;
    }
    while t < m {
        let xr = xp_base.add(t * k);
        let or = op_base.add(t * n);
        for r in 0..n {
            let mut s = 0.0f32;
            for kk in 0..k {
                s += *xr.add(kk) * *wp_base.add(kk * n + r);
            }
            *or.add(r) = s;
        }
        t += 1;
    }
}

/// 4-output-row tiled matrix multiply: `out[t, r] = sum_k x[t, k] * w[r, k]`.
/// Shapes: `x` is `[m, k]`, `w` is `[n, k]`, `out` is `[m, n]`, all row-major.
pub fn linear_f32(x: &[f32], w: &[f32], n: usize, k: usize, m: usize, out: &mut [f32]) {
    debug_assert!(out.len() >= m * n);
    if m == 0 || n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        unsafe {
            if is_x86_feature_detected!("avx512f") {
                linear_avx512(x, w, n, k, m, out);
                return;
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                linear_avx2(x, w, n, k, m, out);
                return;
            }
        }
    }
    // Scalar fallback.
    for t in 0..m {
        let xr = &x[t * k..(t + 1) * k];
        for r in 0..n {
            let wr = &w[r * k..(r + 1) * k];
            let mut s = 0.0f32;
            for i in 0..k {
                s += xr[i] * wr[i];
            }
            out[t * n + r] = s;
        }
    }
}

// ---------------------------------------------------------------------------
// x86_64 kernel bodies
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_avx512(a: *const f32, b: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 64 <= n {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i)), acc0);
            acc1 = _mm512_fmadd_ps(
                _mm512_loadu_ps(a.add(i + 16)),
                _mm512_loadu_ps(b.add(i + 16)),
                acc1,
            );
            acc2 = _mm512_fmadd_ps(
                _mm512_loadu_ps(a.add(i + 32)),
                _mm512_loadu_ps(b.add(i + 32)),
                acc2,
            );
            acc3 = _mm512_fmadd_ps(
                _mm512_loadu_ps(a.add(i + 48)),
                _mm512_loadu_ps(b.add(i + 48)),
                acc3,
            );
            i += 64;
        }
        while i + 16 <= n {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i)), acc0);
            i += 16;
        }
        let acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
        // Horizontal reduce: 16 lanes -> 4 -> 1.
        let mut h: [f32; 16] = [0.0; 16];
        _mm512_storeu_ps(h.as_mut_ptr(), acc);
        let mut s = 0.0f32;
        for j in 0..16 {
            s += h[j];
        }
        // Scalar remainder for n % 16 != 0.
        let mut rem = i;
        while rem < n {
            s += *a.add(rem) * *b.add(rem);
            rem += 1;
        }
        s
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn axpy_avx512(y: *mut f32, a: *const f32, b: *const f32, n: usize) {
    use std::arch::x86_64::*;
    unsafe {
        let mut i = 0usize;
        while i + 16 <= n {
            let vy = _mm512_loadu_ps(y.add(i));
            let va = _mm512_loadu_ps(a.add(i));
            let vb = _mm512_loadu_ps(b.add(i));
            _mm512_storeu_ps(y.add(i), _mm512_fmadd_ps(va, vb, vy));
            i += 16;
        }
        while i < n {
            *y.add(i) += *a.add(i) * *b.add(i);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: *const f32, b: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.add(i + 8)),
                _mm256_loadu_ps(b.add(i + 8)),
                acc1,
            );
            i += 16;
        }
        while i + 8 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
            i += 8;
        }
        let acc = _mm256_add_ps(acc0, acc1);
        let mut h: [f32; 8] = [0.0; 8];
        _mm256_storeu_ps(h.as_mut_ptr(), acc);
        let mut s = 0.0f32;
        for j in 0..8 {
            s += h[j];
        }
        while i < n {
            s += *a.add(i) * *b.add(i);
            i += 1;
        }
        s
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(y: *mut f32, a: *const f32, b: *const f32, n: usize) {
    use std::arch::x86_64::*;
    unsafe {
        let mut i = 0usize;
        while i + 8 <= n {
            let vy = _mm256_loadu_ps(y.add(i));
            let va = _mm256_loadu_ps(a.add(i));
            let vb = _mm256_loadu_ps(b.add(i));
            _mm256_storeu_ps(y.add(i), _mm256_fmadd_ps(va, vb, vy));
            i += 8;
        }
        while i < n {
            *y.add(i) += *a.add(i) * *b.add(i);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scalar_axpy_avx512(y: *mut f32, alpha: f32, x: *const f32, n: usize) {
    use std::arch::x86_64::*;
    let va = _mm512_set1_ps(alpha);
    let mut i = 0usize;
    while i + 16 <= n {
        let vy = _mm512_loadu_ps(y.add(i));
        let vx = _mm512_loadu_ps(x.add(i));
        _mm512_storeu_ps(y.add(i), _mm512_fmadd_ps(va, vx, vy));
        i += 16;
    }
    while i < n {
        *y.add(i) += alpha * *x.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scalar_axpy_avx2(y: *mut f32, alpha: f32, x: *const f32, n: usize) {
    use std::arch::x86_64::*;
    let va = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    while i + 8 <= n {
        let vy = _mm256_loadu_ps(y.add(i));
        let vx = _mm256_loadu_ps(x.add(i));
        _mm256_storeu_ps(y.add(i), _mm256_fmadd_ps(va, vx, vy));
        i += 8;
    }
    while i < n {
        *y.add(i) += alpha * *x.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scale_inplace_avx512(v: *mut f32, alpha: f32, n: usize) {
    use std::arch::x86_64::*;
    let va = _mm512_set1_ps(alpha);
    let mut i = 0usize;
    while i + 16 <= n {
        let vx = _mm512_loadu_ps(v.add(i));
        _mm512_storeu_ps(v.add(i), _mm512_mul_ps(vx, va));
        i += 16;
    }
    while i < n {
        *v.add(i) *= alpha;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_inplace_avx2(v: *mut f32, alpha: f32, n: usize) {
    use std::arch::x86_64::*;
    let va = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    while i + 8 <= n {
        let vx = _mm256_loadu_ps(v.add(i));
        _mm256_storeu_ps(v.add(i), _mm256_mul_ps(vx, va));
        i += 8;
    }
    while i < n {
        *v.add(i) *= alpha;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn relu_squared_inplace_avx512(v: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let x = _mm512_loadu_ps(v.add(i));
        let r = _mm512_max_ps(x, zero);
        _mm512_storeu_ps(v.add(i), _mm512_mul_ps(r, r));
        i += 16;
    }
    while i < n {
        let r = (*v.add(i)).max(0.0);
        *v.add(i) = r * r;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn relu_squared_inplace_avx2(v: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(v.add(i));
        let r = _mm256_max_ps(x, zero);
        _mm256_storeu_ps(v.add(i), _mm256_mul_ps(r, r));
        i += 8;
    }
    while i < n {
        let r = (*v.add(i)).max(0.0);
        *v.add(i) = r * r;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn add_inplace_avx512(dst: *mut f32, src: *const f32, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 16 <= n {
        let vd = _mm512_loadu_ps(dst.add(i));
        let vs = _mm512_loadu_ps(src.add(i));
        _mm512_storeu_ps(dst.add(i), _mm512_add_ps(vd, vs));
        i += 16;
    }
    while i < n {
        *dst.add(i) += *src.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_inplace_avx2(dst: *mut f32, src: *const f32, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= n {
        let vd = _mm256_loadu_ps(dst.add(i));
        let vs = _mm256_loadu_ps(src.add(i));
        _mm256_storeu_ps(dst.add(i), _mm256_add_ps(vd, vs));
        i += 8;
    }
    while i < n {
        *dst.add(i) += *src.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hsum_avx512(v: std::arch::x86_64::__m512) -> f32 {
    use std::arch::x86_64::*;
    let lo256 = _mm512_castps512_ps256(v);
    let hi256 = _mm512_extractf32x8_ps(v, 1);
    let sum256 = _mm256_add_ps(lo256, hi256);
    let lo128 = _mm256_castps256_ps128(sum256);
    let hi128 = _mm256_extractf128_ps(sum256, 1);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_avx2(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo128 = _mm256_castps256_ps128(v);
    let hi128 = _mm256_extractf128_ps(v, 1);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// 4x4 register-blocked AVX-512F FMA GEMM: `out[t, r] = dot(x[t], w[r])`.
/// Holds 16 ZMM accumulators (`4` tokens x `4` weight rows) so each input vector is reused
/// across 4 weight rows and each weight vector is reused across 4 tokens (8 loads -> 16 FMAs).
/// Outer loop over `t` tiles keeps output writes sequential in L1 cache.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn linear_avx512(x: &[f32], w: &[f32], n: usize, k: usize, m: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let mut t = 0usize;
    while t + 4 <= m {
        let x0 = x.as_ptr().add(t * k);
        let x1 = x.as_ptr().add((t + 1) * k);
        let x2 = x.as_ptr().add((t + 2) * k);
        let x3 = x.as_ptr().add((t + 3) * k);
        let mut r = 0usize;
        while r + 4 <= n {
            let w0 = w.as_ptr().add(r * k);
            let w1 = w.as_ptr().add((r + 1) * k);
            let w2 = w.as_ptr().add((r + 2) * k);
            let w3 = w.as_ptr().add((r + 3) * k);

            let mut c00 = _mm512_setzero_ps();
            let mut c01 = _mm512_setzero_ps();
            let mut c02 = _mm512_setzero_ps();
            let mut c03 = _mm512_setzero_ps();
            let mut c10 = _mm512_setzero_ps();
            let mut c11 = _mm512_setzero_ps();
            let mut c12 = _mm512_setzero_ps();
            let mut c13 = _mm512_setzero_ps();
            let mut c20 = _mm512_setzero_ps();
            let mut c21 = _mm512_setzero_ps();
            let mut c22 = _mm512_setzero_ps();
            let mut c23 = _mm512_setzero_ps();
            let mut c30 = _mm512_setzero_ps();
            let mut c31 = _mm512_setzero_ps();
            let mut c32 = _mm512_setzero_ps();
            let mut c33 = _mm512_setzero_ps();

            let mut i = 0usize;
            while i + 16 <= k {
                let wv0 = _mm512_loadu_ps(w0.add(i));
                let wv1 = _mm512_loadu_ps(w1.add(i));
                let wv2 = _mm512_loadu_ps(w2.add(i));
                let wv3 = _mm512_loadu_ps(w3.add(i));

                let xv0 = _mm512_loadu_ps(x0.add(i));
                c00 = _mm512_fmadd_ps(xv0, wv0, c00);
                c01 = _mm512_fmadd_ps(xv0, wv1, c01);
                c02 = _mm512_fmadd_ps(xv0, wv2, c02);
                c03 = _mm512_fmadd_ps(xv0, wv3, c03);

                let xv1 = _mm512_loadu_ps(x1.add(i));
                c10 = _mm512_fmadd_ps(xv1, wv0, c10);
                c11 = _mm512_fmadd_ps(xv1, wv1, c11);
                c12 = _mm512_fmadd_ps(xv1, wv2, c12);
                c13 = _mm512_fmadd_ps(xv1, wv3, c13);

                let xv2 = _mm512_loadu_ps(x2.add(i));
                c20 = _mm512_fmadd_ps(xv2, wv0, c20);
                c21 = _mm512_fmadd_ps(xv2, wv1, c21);
                c22 = _mm512_fmadd_ps(xv2, wv2, c22);
                c23 = _mm512_fmadd_ps(xv2, wv3, c23);

                let xv3 = _mm512_loadu_ps(x3.add(i));
                c30 = _mm512_fmadd_ps(xv3, wv0, c30);
                c31 = _mm512_fmadd_ps(xv3, wv1, c31);
                c32 = _mm512_fmadd_ps(xv3, wv2, c32);
                c33 = _mm512_fmadd_ps(xv3, wv3, c33);

                i += 16;
            }

            let mut s = [
                [hsum_avx512(c00), hsum_avx512(c01), hsum_avx512(c02), hsum_avx512(c03)],
                [hsum_avx512(c10), hsum_avx512(c11), hsum_avx512(c12), hsum_avx512(c13)],
                [hsum_avx512(c20), hsum_avx512(c21), hsum_avx512(c22), hsum_avx512(c23)],
                [hsum_avx512(c30), hsum_avx512(c31), hsum_avx512(c32), hsum_avx512(c33)],
            ];
            while i < k {
                let ws = [*w0.add(i), *w1.add(i), *w2.add(i), *w3.add(i)];
                let xs = [*x0.add(i), *x1.add(i), *x2.add(i), *x3.add(i)];
                for dt in 0..4 {
                    for dr in 0..4 {
                        s[dt][dr] += xs[dt] * ws[dr];
                    }
                }
                i += 1;
            }
            for dt in 0..4 {
                let o = out.as_mut_ptr().add((t + dt) * n + r);
                *o = s[dt][0];
                *o.add(1) = s[dt][1];
                *o.add(2) = s[dt][2];
                *o.add(3) = s[dt][3];
            }
            r += 4;
        }
        while r < n {
            let wp = w.as_ptr().add(r * k);
            *out.as_mut_ptr().add(t * n + r) = dot_avx512(x0, wp, k);
            *out.as_mut_ptr().add((t + 1) * n + r) = dot_avx512(x1, wp, k);
            *out.as_mut_ptr().add((t + 2) * n + r) = dot_avx512(x2, wp, k);
            *out.as_mut_ptr().add((t + 3) * n + r) = dot_avx512(x3, wp, k);
            r += 1;
        }
        t += 4;
    }
    while t < m {
        let xp = x.as_ptr().add(t * k);
        let o = out.as_mut_ptr().add(t * n);
        for r in 0..n {
            *o.add(r) = dot_avx512(xp, w.as_ptr().add(r * k), k);
        }
        t += 1;
    }
}

/// 4-output-row tiled AVX2+FMA GEMM: `out[t, r] = dot(x[t], w[r])`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn linear_avx2(x: &[f32], w: &[f32], n: usize, k: usize, m: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    for t in 0..m {
        let xp = x.as_ptr().add(t * k);
        let out_row = out.as_mut_ptr().add(t * n);
        let mut r = 0usize;
        while r + 4 <= n {
            let w0 = w.as_ptr().add(r * k);
            let w1 = w.as_ptr().add((r + 1) * k);
            let w2 = w.as_ptr().add((r + 2) * k);
            let w3 = w.as_ptr().add((r + 3) * k);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= k {
                let xv = _mm256_loadu_ps(xp.add(i));
                acc0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w0.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w1.add(i)), acc1);
                acc2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w2.add(i)), acc2);
                acc3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w3.add(i)), acc3);
                i += 8;
            }
            let mut s0 = hsum_avx2(acc0);
            let mut s1 = hsum_avx2(acc1);
            let mut s2 = hsum_avx2(acc2);
            let mut s3 = hsum_avx2(acc3);
            while i < k {
                let xv = *xp.add(i);
                s0 += xv * *w0.add(i);
                s1 += xv * *w1.add(i);
                s2 += xv * *w2.add(i);
                s3 += xv * *w3.add(i);
                i += 1;
            }
            *out_row.add(r) = s0;
            *out_row.add(r + 1) = s1;
            *out_row.add(r + 2) = s2;
            *out_row.add(r + 3) = s3;
            r += 4;
        }
        while r < n {
            *out_row.add(r) = dot_avx2(xp, w.as_ptr().add(r * k), k);
            r += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// erf helper (exact GELU path; used when use_relu_squared == false)
// ---------------------------------------------------------------------------

/// Exact erf via Taylor series for |x| <= 1.5 and erfc rational tail beyond.
/// Absolute error < 1e-7 over the float domain reachable from MLP activations.
fn erf_f32(x: f32) -> f32 {
    let ax = x.abs();
    let r = if ax <= 1.5 {
        // erf(x) = 2/sqrt(pi) * sum_{n>=0} (-1)^n x^(2n+1) / (n! (2n+1))
        let mut term = ax;
        let mut sum = ax;
        let mut n = 1u32;
        loop {
            term *= -ax * ax / (n as f32);
            let t = term / (2 * n + 1) as f32;
            sum += t;
            n += 1;
            if t.abs() < 1e-9 && n > 20 {
                break;
            }
            if n > 200 {
                break;
            }
        }
        2.0 / 1.7724538509055159 * sum
    } else {
        1.0 - erfc_pos(ax)
    };
    if x < 0.0 {
        -r
    } else {
        r
    }
}

/// erfc(x) for x >= 1.5 via the A&S 7.1.26 rational approximation (abs err < 1.5e-7),
/// refined to keep GELU exactness within the 1e-5 test tolerance.
fn erfc_pos(x: f32) -> f32 {
    if x > 26.0 {
        return 0.0;
    }
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    poly * (-x * x).exp()
}

// ---------------------------------------------------------------------------
// RoPE tables
// ---------------------------------------------------------------------------

pub struct RopeTables {
    /// `cos[pos * half_d_eff + j]`, same layout for `sin` (`half_d_eff = head_dim/2`).
    cos: Vec<f32>,
    sin: Vec<f32>,
    pub half_d: usize,
    pub max_pos: usize,
}

impl Clone for RopeTables {
    fn clone(&self) -> Self {
        RopeTables {
            cos: self.cos.clone(),
            sin: self.sin.clone(),
            half_d: self.half_d,
            max_pos: self.max_pos,
        }
    }
}

impl RopeTables {
    pub fn build(cfg: &SmallModelConfig) -> RopeTables {
        let half_d = (cfg.head_dim / 2).max(1);
        let max_pos = cfg.max_seq_len.saturating_sub(1).max(1);
        let mut cos = vec![0.0f32; (max_pos + 1) * half_d];
        let mut sin = vec![0.0f32; (max_pos + 1) * half_d];
        // Hoist the `half_d` inverse frequencies out of the position loop: `half_d` `powf`
        // calls instead of `(max_pos + 1) * half_d`.
        let inv_freqs: Vec<f32> = (0..half_d)
            .map(|j| 1.0 / cfg.rope_base.powf(j as f64 / half_d as f64) as f32)
            .collect();
        for pos in 0..=max_pos {
            for j in 0..half_d {
                let ang = pos as f32 * inv_freqs[j];
                cos[pos * half_d + j] = ang.cos();
                sin[pos * half_d + j] = ang.sin();
            }
        }
        RopeTables {
            cos,
            sin,
            half_d,
            max_pos,
        }
    }

    #[inline]
    pub fn pos_of(&self, t: usize) -> usize {
        t
    }
    #[inline]
    pub fn cos_row(&self, pos: usize) -> &[f32] {
        let p = pos.min(self.max_pos);
        &self.cos[p * self.half_d..(p + 1) * self.half_d]
    }
    #[inline]
    pub fn sin_row(&self, pos: usize) -> &[f32] {
        let p = pos.min(self.max_pos);
        &self.sin[p * self.half_d..(p + 1) * self.half_d]
    }
}

// ---------------------------------------------------------------------------
// Process-wide cache keyed by (canonical dir, safetensors mtime, metrics mtime)
// ---------------------------------------------------------------------------

pub struct LoadedModel {
    pub cfg: SmallModelConfig,
    pub weights: SmallModelWeights,
    pub cal: Calibration,
    pub rope: RopeTables,
}

impl Clone for LoadedModel {
    fn clone(&self) -> Self {
        LoadedModel {
            cfg: self.cfg.clone(),
            weights: self.weights.clone(),
            cal: self.cal.clone(),
            rope: self.rope.clone(),
        }
    }
}

impl LoadedModel {
    pub fn classify(&self, bytes: &[u8], max_tokens: usize) -> Vec<f32> {
        forward_probs(&self.cfg, &self.weights, &self.cal, &self.rope, bytes, max_tokens)
    }
}

type CacheKey = (String, u64, u64);

static CACHE: OnceLock<Mutex<HashMap<CacheKey, Arc<LoadedModel>>>> = OnceLock::new();

fn cache() -> &'static Mutex<HashMap<CacheKey, Arc<LoadedModel>>> {
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn mtime_ns(p: &Path) -> u64 {
    fs::metadata(p)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

/// Load (or fetch zero-copy Arc from cache) the served model at `dir`.
pub fn load_model(dir: &Path) -> Result<Arc<LoadedModel>, SmallModelError> {
    let canon = dir
        .canonicalize()
        .map_err(|e| SmallModelError::Io(format!("{}: {e}", dir.display())))?;
    let st_path = canon.join("model.safetensors");
    let metrics_path = canon.join("metrics.json");
    let key: CacheKey = (
        canon.to_string_lossy().into_owned(),
        mtime_ns(&st_path),
        mtime_ns(&metrics_path),
    );
    {
        let guard = cache().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = guard.get(&key) {
            return Ok(Arc::clone(m));
        }
    }
    let model = Arc::new(load_model_uncached(&canon, &st_path, &metrics_path)?);
    {
        let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(key, Arc::clone(&model));
    }
    Ok(model)
}

fn load_model_uncached(
    dir: &Path,
    st_path: &Path,
    metrics_path: &Path,
) -> Result<LoadedModel, SmallModelError> {
    let cfg_path = dir.join("config.json");
    let cfg_doc = read_json(&cfg_path)?;
    let cfg = SmallModelConfig::parse(&cfg_doc)?;
    let raw = fs::read(st_path)
        .map_err(|e| SmallModelError::Io(format!("{}: {e}", st_path.display())))?;
    let tensors = parse_safetensors_needed(&raw, true)?;
    let weights = build_weights(&cfg, &tensors)?;
    let cal = if metrics_path.is_file() {
        let m = read_json(metrics_path)?;
        Calibration::parse(&m, cfg.num_decision_classes)
    } else {
        Calibration::parse(&serde_json::Value::Null, cfg.num_decision_classes)
    };
    let rope = RopeTables::build(&cfg);
    Ok(LoadedModel {
        cfg,
        weights,
        cal,
        rope,
    })
}

fn read_json(p: &Path) -> Result<serde_json::Value, SmallModelError> {
    let raw =
        fs::read(p).map_err(|e| SmallModelError::Io(format!("{}: {e}", p.display())))?;
    serde_json::from_slice(&raw)
        .map_err(|e| SmallModelError::Corrupt(format!("{}: {e}", p.display())))
}

// ---------------------------------------------------------------------------
// Engine helpers (the `#[no_mangle]` C-ABI entrypoints live in `ffi.rs`).
// ---------------------------------------------------------------------------

/// Returns `1` when the native small-model engine is ready.
pub fn smallmodel_ready() -> i32 {
    1
}

/// Clears the process-wide model cache. Returns `0`.
pub fn smallmodel_clear_cache() -> i32 {
    if let Ok(mut guard) = cache().lock() {
        guard.clear();
    }
    0
}

/// Classify `text_bytes` with the served model in `model_dir`.
///
/// `out_probs` receives the model's `num_decision_classes` probabilities; `out_n_classes`
/// receives the class count. `max_classes` must be >= the class count.
/// Returns `err::E_OK` (0) on success or a negative `err::E_*` code on failure.
pub fn smallmodel_classify_bytes(
    model_dir: &str,
    text_bytes: &[u8],
    max_tokens: usize,
    out_probs: &mut [f32],
    out_n_classes: &mut usize,
) -> i32 {
    let dir = PathBuf::from(model_dir);
    let model = match load_model(&dir) {
        Ok(m) => m,
        Err(SmallModelError::Unsupported(_)) => return err::E_UNSUPPORTED,
        Err(_) => return err::E_LOAD,
    };
    let nc = model.cfg.num_decision_classes;
    if out_probs.len() < nc {
        return err::E_ARGS;
    }
    let probs = model.classify(text_bytes, max_tokens);
    out_probs[..nc].copy_from_slice(&probs[..nc]);
    *out_n_classes = nc;
    err::E_OK
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_inplace_handles_edge_cases_without_nan_inf() {
        // n == 0 is a no-op.
        let mut empty: [f32; 0] = [];
        softmax_inplace(&mut empty, 0);

        // All -inf logits: uniform 1/n distribution, no NaN/Inf.
        let mut logits = [f32::NEG_INFINITY; 4];
        softmax_inplace(&mut logits, 4);
        for &v in &logits {
            assert!(!v.is_nan() && !v.is_infinite());
            assert!((v - 0.25).abs() < 1e-6);
        }

        // Normal case still sums to 1 and is finite.
        let mut logits = [1.0f32, 2.0, 3.0];
        softmax_inplace(&mut logits, 3);
        assert!(logits.iter().all(|v| v.is_finite() && *v > 0.0));
        let s: f32 = logits.iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
    }

    /// Path to a golden directory (config.json + model.safetensors + golden.json)
    /// generated by `tools/forge_inkling_eval/gen_smallmodel_golden.py`.
    fn golden_dir() -> Option<PathBuf> {
        std::env::var("AXON_SMALLMODEL_GOLDEN_DIR")
            .ok()
            .map(PathBuf::from)
            .filter(|p| p.is_dir())
    }

    #[test]
    fn golden_forward_matches_reference() {
        let Some(dir) = golden_dir() else {
            eprintln!("skipping: AXON_SMALLMODEL_GOLDEN_DIR not set");
            return;
        };
        let model = load_model(&dir).expect("load golden model");
        let golden: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("golden.json")).unwrap()).unwrap();
        let input_hex = golden["input_bytes_hex"].as_str().unwrap();
        let bytes = hex_decode(input_hex);
        let ref_probs: Vec<f32> = golden["probs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();

        let probs = model.classify(&bytes, model.cfg.max_seq_len);
        assert_eq!(probs.len(), ref_probs.len());
        for (i, (a, b)) in probs.iter().zip(ref_probs.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "class {i}: native {a} vs reference {b} (diff {})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn cache_returns_same_model() {
        let Some(dir) = golden_dir() else {
            eprintln!("skipping: AXON_SMALLMODEL_GOLDEN_DIR not set");
            return;
        };
        let a = load_model(&dir).unwrap();
        let b = load_model(&dir).unwrap();
        let bytes = vec![0u8; 16];
        let pa = a.classify(&bytes, 16);
        let pb = b.classify(&bytes, 16);
        assert_eq!(pa, pb);
    }

    #[test]
    fn unsupported_config_is_refused() {
        let doc = serde_json::json!({
            "vocab_size": 256, "n_layer": 4, "n_head": 2, "n_embd": 64,
            "max_seq_len": 64, "ve_rank": 32, "num_decision_classes": 2,
            "use_gated_deltanet": true
        });
        let err = SmallModelConfig::parse(&doc).unwrap_err();
        assert!(matches!(err, SmallModelError::Unsupported(_)), "got {err:?}");
    }

    #[test]
    fn tokenize_empty_yields_newline() {
        assert_eq!(tokenize_bytes(&[], 256, 64), vec![10]);
        assert_eq!(tokenize_bytes(&[0u8, 1, 255], 256, 64), vec![0, 1, 255]);
    }

    #[test]
    fn safetensors_roundtrip_f32() {
        // Build a tiny in-memory safetensors blob and parse it back.
        let vals: Vec<f32> = (0..8).map(|i| i as f32 * 1.5).collect();
        let raw_vals: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let header = serde_json::json!({
            "t": {"dtype": "F32", "shape": [2, 4], "data_offsets": [0, raw_vals.len()]}
        });
        let hb = serde_json::to_vec(&header).unwrap();
        let mut blob = (hb.len() as u64).to_le_bytes().to_vec();
        blob.extend_from_slice(&hb);
        blob.extend_from_slice(&raw_vals);
        let parsed = parse_safetensors(&blob).unwrap();
        let t = parsed.get("t").unwrap();
        assert_eq!(t.shape, vec![2, 4]);
        assert_eq!(t.data, vals);
    }

    #[test]
    fn safetensors_bf16_f16_decode() {
        // BF16: 1.0 -> 0x3F80, F16: 1.0 -> 0x3C00
        let header = serde_json::json!({
            "b": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
            "h": {"dtype": "F16", "shape": [1], "data_offsets": [2, 4]}
        });
        let hb = serde_json::to_vec(&header).unwrap();
        let mut blob = (hb.len() as u64).to_le_bytes().to_vec();
        blob.extend_from_slice(&hb);
        blob.extend_from_slice(&0x3F80u16.to_le_bytes());
        blob.extend_from_slice(&0x3C00u16.to_le_bytes());
        let parsed = parse_safetensors(&blob).unwrap();
        assert_eq!(parsed["b"].data[0], 1.0);
        assert_eq!(parsed["h"].data[0], 1.0);
    }

    #[test]
    fn simd_kernels_match_scalar() {
        let a: Vec<f32> = (0..64).map(|i| (i as f32) * 0.1 - 3.0).collect();
        let b: Vec<f32> = (0..64).map(|i| (i as f32) * -0.05 + 1.0).collect();
        let mut acc = 0.0f32;
        simd_dot_self_acc(&a, 64, &mut acc);
        let mut scalar = 0.0f32;
        for i in 0..64 {
            scalar += a[i] * a[i];
        }
        assert!((acc - scalar).abs() < 1e-4);

        let dot = simd_dot_f32(&a, &b, 64);
        let mut sdot = 0.0f32;
        for i in 0..64 {
            sdot += a[i] * b[i];
        }
        assert!((dot - sdot).abs() < 1e-4);

        let mut y = vec![0.0f32; 64];
        simd_axpy_f32(&mut y, &a, &b, 64);
        for i in 0..64 {
            assert!((y[i] - a[i] * b[i]).abs() < 1e-4);
        }
    }

    #[test]
    fn linear_matches_scalar() {
        for (m, k, n) in [(5usize, 7usize, 9usize), (9, 64, 35), (4, 131, 67)] {
            let x: Vec<f32> = (0..m * k).map(|i| ((i * 37) % 17) as f32 * 0.1 - 0.8).collect();
            let w: Vec<f32> = (0..n * k).map(|i| ((i * 53) % 13) as f32 * 0.2 - 1.0).collect();
            let mut out = vec![0.0f32; m * n];
            linear_f32(&x, &w, n, k, m, &mut out);
            for t in 0..m {
                for r in 0..n {
                    let mut s = 0.0f32;
                    for i in 0..k {
                        s += x[t * k + i] * w[r * k + i];
                    }
                    assert!(
                        (out[t * n + r] - s).abs() < 1e-3,
                        "shape ({m},{k},{n}) ({t},{r}): {} vs {s}",
                        out[t * n + r]
                    );
                }
            }
        }
    }

    #[test]
    fn erf_tail_is_accurate() {
        assert!((erf_f32(0.0) - 0.0).abs() < 1e-6);
        assert!((erf_f32(1.0) - 0.8427008).abs() < 1e-5);
        assert!((erf_f32(2.0) - 0.9953223).abs() < 1e-5);
        assert!((erf_f32(-2.0) + 0.9953223).abs() < 1e-5);
    }

    #[test]
    fn served_reviewer_smoke_if_present() {
        let p = Path::new("/var/lib/axon-forge/smallmodel_served/axon-small-reviewer");
        if !p.is_dir() {
            return;
        }
        let mut probs = [0.0f32; 8];
        let mut nc = 0usize;
        let rc = smallmodel_classify_bytes(
            p.to_str().unwrap(),
            b"[size=sm bytes=420 files=1 add=8 del=2 hunks=1 lang=rs tests=1 verify=pass risk=0]\nsummary: verify_ok=true\ndiff:\n+fn ok() -> i32 { 1 }\n",
            384,
            &mut probs,
            &mut nc,
        );
        assert_eq!(rc, err::E_OK);
        assert_eq!(nc, 2);
        let sum: f32 = probs[..nc].iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "probs={:?}", &probs[..nc]);
        assert!(probs[..nc].iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
    }

    #[test]
    fn pack_32col_matches_layout() {
        // 4 slabs x 5 cols, values encode (slab, col, lane) so a layout mistake is obvious.
        let rows = 128usize;
        let cols = 5usize;
        let src: Vec<f32> = (0..rows * cols)
            .map(|i| (i as f32) * 0.01 - 3.0)
            .collect();
        let packed = pack_32col(&src, rows, cols).expect("packable");
        assert_eq!(packed.len(), rows * cols);
        for slab in 0..rows / 32 {
            for c in 0..cols {
                for lane in 0..32 {
                    let expect = src[(slab * 32 + lane) * cols + c];
                    let got = packed[slab * cols * 32 + c * 32 + lane];
                    assert_eq!(got, expect, "slab {slab} col {c} lane {lane}");
                }
            }
        }
        // Not packable: rows < 32, rows % 32 != 0, or cols == 0.
        assert!(pack_32col(&src, 31, 5).is_none());
        assert!(pack_32col(&src, 33, 5).is_none());
        assert!(pack_32col(&src, 128, 0).is_none());
        // FastWeight routes through the packed path only when packable.
        let fw = FastWeight::from_row_major(&src, rows, cols);
        assert!(matches!(fw, FastWeight::Packed32(_)));
        let fw_odd = FastWeight::from_row_major(&src, 33, cols);
        assert!(matches!(fw_odd, FastWeight::Transposed(_)));
    }

    #[test]
    fn linear_packed32_matches_scalar() {
        // Shapes with n a multiple of 32; exercise m tails (< 6, 1..5, > 6) and k edges.
        for (m, k, n) in [
            (1usize, 32usize, 32usize),
            (3, 64, 64),
            (7, 96, 32),
            (13, 128, 96),
            (48, 64, 32), // hits the threaded path
            (97, 33, 64), // odd k and m
            (256, 128, 512), // large: exercises 4-thread path (m*k*n >> 2M)
        ] {
            let x: Vec<f32> = (0..m * k).map(|i| ((i * 37) % 17) as f32 * 0.1 - 0.8).collect();
            let w: Vec<f32> = (0..n * k).map(|i| ((i * 53) % 13) as f32 * 0.2 - 1.0).collect();
            let packed = pack_32col(&w, n, k).expect("n multiple of 32 packs");

            let mut out = vec![0.0f32; m * n];
            linear_packed32_f32(&x, &packed, n, k, m, &mut out);

            // Scalar reference: out[t, r] = sum_kk x[t, kk] * w[r, kk]
            for t in 0..m {
                for r in 0..n {
                    let mut s = 0.0f32;
                    for i in 0..k {
                        s += x[t * k + i] * w[r * k + i];
                    }
                    assert!(
                        (out[t * n + r] - s).abs() < 1e-3,
                        "shape ({m},{k},{n}) ({t},{r}): {} vs {s}",
                        out[t * n + r]
                    );
                }
            }
        }
    }

    #[test]
    fn safetensors_skip_lm_head() {
        // lm_head.weight present in the blob but skipped when requested.
        let vals: Vec<f32> = (0..4).map(|i| i as f32).collect();
        let raw_vals: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let header = serde_json::json!({
            "keep": {"dtype": "F32", "shape": [4], "data_offsets": [0, raw_vals.len()]},
            "lm_head.weight": {"dtype": "F32", "shape": [4], "data_offsets": [0, raw_vals.len()]}
        });
        let hb = serde_json::to_vec(&header).unwrap();
        let mut blob = (hb.len() as u64).to_le_bytes().to_vec();
        blob.extend_from_slice(&hb);
        blob.extend_from_slice(&raw_vals);

        let all = parse_safetensors(&blob).unwrap();
        assert!(all.contains_key("lm_head.weight"));
        assert!(all.contains_key("keep"));

        let skipped = parse_safetensors_needed(&blob, true).unwrap();
        assert!(!skipped.contains_key("lm_head.weight"), "lm_head should be skipped");
        assert!(skipped.contains_key("keep"));
        assert_eq!(skipped["keep"].data, vals);
    }

    #[test]
    fn linear_packed32_oversized_scratch_safe() {
        // Reusing max_seq_len-sized buffers for smaller m must never touch beyond m*n or OOB.
        let (m, k, n) = (5usize, 32usize, 64usize);
        let mut x = vec![99.0f32; (m + 12) * k];
        for i in 0..m * k {
            x[i] = ((i * 19) % 11) as f32 * 0.1 - 0.5;
        }
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 29) % 13) as f32 * 0.1 - 0.6).collect();
        let packed = pack_32col(&w, n, k).unwrap();

        let sentinel = -777.0f32;
        let mut out = vec![sentinel; (m + 3) * n];
        linear_packed32_f32(&x, &packed, n, k, m, &mut out);

        // Verify exact outputs in [0..m*n] and untouched sentinel tail [m*n..].
        for t in 0..m {
            for r in 0..n {
                let s: f32 = (0..k).map(|i| x[t * k + i] * w[r * k + i]).sum();
                assert!((out[t * n + r] - s).abs() < 1e-4);
            }
        }
        assert!(out[m * n..].iter().all(|&v| v == sentinel));
    }

    fn hex_decode(s: &str) -> Vec<u8> {
        (0..s.len()/2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    // ------------------------------------------------------------------
    // Phase-2: multi-head parallel SDPA + elementwise SIMD helpers
    // ------------------------------------------------------------------

    /// Deterministic pseudo-random f32 in roughly [-1, 1].
    fn pseudo_rand(n: usize, seed: u64) -> Vec<f32> {
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let hi = (state >> 33) as f32;
                let lo = (state >> 8 & 0x1FF_FFFF) as f32;
                let u = hi / 910.0 + lo / 2305843009213693952.0; // in [0, 1)
                u * 2.0 - 1.0
            })
            .collect()
    }

    /// Naive scalar causal SDPA reference over the full `[T, nh*hd]` layout.
    fn sdpa_causal_reference(q: &[f32], k: &[f32], v: &[f32], t_len: usize, nh: usize, hd: usize) -> Vec<f32> {
        let c = nh * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut y = vec![0.0f32; t_len * c];
        let mut scores = vec![0.0f32; t_len];
        for hh in 0..nh {
            for tt in 0..t_len {
                let mut mx = f32::NEG_INFINITY;
                for st in 0..=tt {
                    let mut dot = 0.0f32;
                    for i in 0..hd {
                        dot += q[tt * c + hh * hd + i] * k[st * c + hh * hd + i];
                    }
                    let s = dot * scale;
                    scores[st] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let mut sum = 0.0f32;
                for st in 0..=tt {
                    let e = (scores[st] - mx).exp();
                    scores[st] = e;
                    sum += e;
                }
                let inv = 1.0 / sum.max(1e-12);
                for i in 0..hd {
                    let mut acc = 0.0f32;
                    for st in 0..=tt {
                        acc += scores[st] * inv * v[st * c + hh * hd + i];
                    }
                    y[tt * c + hh * hd + i] = acc;
                }
            }
        }
        y
    }

    #[test]
    fn sdpa_matches_naive_scalar() {
        // Serial path (t_len < 64), parallel hd==32 path, and parallel general-hd path.
        for (t_len, nh, hd) in [(12usize, 4usize, 32usize), (80, 4, 32), (72, 2, 16)] {
            let c = nh * hd;
            let q = pseudo_rand(t_len * c, 1);
            let k = pseudo_rand(t_len * c, 2);
            let v = pseudo_rand(t_len * c, 3);
            let mut y = vec![0.0f32; t_len * c];
            sdpa_causal_f32(&q, &k, &v, t_len, nh, hd, &mut y);
            let expect = sdpa_causal_reference(&q, &k, &v, t_len, nh, hd);
            let mut max_err = 0.0f32;
            for (i, (a, b)) in y.iter().zip(expect.iter()).enumerate() {
                let e = (a - b).abs();
                if e > max_err {
                    max_err = e;
                }
                assert!(
                    e < 1e-4,
                    "shape ({t_len},{nh},{hd}) idx {i}: {a} vs {b} (err {e})"
                );
            }
            assert!(max_err.is_finite());
        }
    }

    #[test]
    fn simd_elementwise_helpers_match_scalar() {
        for n in [37usize, 512usize] {
            // relu-squared
            let mut a = pseudo_rand(n, 7);
            let mut b: Vec<f32> = a.clone();
            simd_relu_squared_inplace_f32(&mut a);
            for x in b.iter_mut() {
                let r = x.max(0.0);
                *x = r * r;
            }
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                assert!((x - y).abs() < 1e-5, "relu_squared n={n} idx {i}: {x} vs {y}");
            }

            // add in place
            let mut d = pseudo_rand(n, 11);
            let s = pseudo_rand(n, 13);
            let mut d_ref = d.clone();
            simd_add_inplace_f32(&mut d, &s);
            for i in 0..n {
                d_ref[i] += s[i];
            }
            for (i, (x, y)) in d.iter().zip(d_ref.iter()).enumerate() {
                assert!((x - y).abs() < 1e-5, "add n={n} idx {i}: {x} vs {y}");
            }

            // rms_norm vs scalar reference (scale step)
            let mut rn = pseudo_rand(n, 17);
            let mut rn_ref = rn.clone();
            rms_norm(&mut rn, n);
            {
                let mut acc = 0.0f32;
                for i in 0..n {
                    acc += rn_ref[i] * rn_ref[i];
                }
                let inv = 1.0 / (acc / n as f32 + 1e-6).sqrt();
                for i in 0..n {
                    rn_ref[i] *= inv;
                }
            }
            for (i, (x, y)) in rn.iter().zip(rn_ref.iter()).enumerate() {
                assert!((x - y).abs() < 1e-5, "rms_norm n={n} idx {i}: {x} vs {y}");
            }
        }
    }
}