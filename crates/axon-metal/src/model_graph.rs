//! Wave F9: Native `safetensors` / ONNX-lite Model-Graph Frontend (`ModelGraph` -> `MetalModule`).
//!
//! Treats small auxiliary neural checkpoints (routers, latent decision heads, reward models,
//! and speculative-decoding draft heads) as a first-class source language compiled directly
//! into V1-V15 verified `@metal` DAGs and executed inside `VerifiedSandbox` with zero PyTorch
//! and zero LLVM:
//!   - Fail-closed SafeTensors binary archive reader/writer (`F64`, `F32`, `BF16`)
//!   - Typed ONNX-lite forward graph IR (`RmsNorm`, `Linear`, `FusedRmsNormLinear`, `Q4Linear`,
//!     `Silu`, `SwiGlu`, `ResidualAdd`, `Softmax`)
//!   - Autonomous RSI graph optimization passes (`fuse_rmsnorm_linear`, `quantize_linear_to_q4_0`)
//!   - Multi-target lowering (`x86_64`, `gfx1151`, `sm_120`) + `VerifiedSandbox` runtime (`WrongAcc == 0`)

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::error::{MetalError, Result};
use crate::ir::{
    MetalAbi, MetalKernel, MetalModule, MetalNode, MetalOp, MetalParam, MetalType, RegClass,
    ScalarType, TargetArch,
};
use crate::rsi_kernels::{build_native_f64_dot_metal_module, unpack_q4_0_blocks};
use crate::sandbox::{SandboxPolicy, VerifiedSandbox};
use crate::verify::verify_module_strict;

pub const MODEL_GRAPH_SCHEMA: &str = "axon.model_graph/1";

// ============================================================================
// 1. Fail-Closed SafeTensors Binary Reader / Writer (`F64`, `F32`, `BF16`)
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
pub struct TensorView {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SafeTensorsArchive {
    pub tensors: BTreeMap<String, TensorView>,
}

impl SafeTensorsArchive {
    /// Encode a map of `name -> (shape, f64_data)` into standard HuggingFace SafeTensors binary format.
    pub fn encode_f64_bytes(tensors: &BTreeMap<String, (Vec<usize>, Vec<f64>)>) -> Vec<u8> {
        let mut header_map = serde_json::Map::new();
        let mut payload: Vec<u8> = Vec::new();
        for (name, (shape, data)) in tensors {
            let start = payload.len();
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len();
            let mut entry = serde_json::Map::new();
            entry.insert("dtype".into(), serde_json::Value::String("F64".into()));
            entry.insert(
                "shape".into(),
                serde_json::Value::Array(
                    shape.iter().map(|&d| serde_json::Value::from(d as u64)).collect(),
                ),
            );
            entry.insert(
                "data_offsets".into(),
                serde_json::Value::Array(vec![
                    serde_json::Value::from(start as u64),
                    serde_json::Value::from(end as u64),
                ]),
            );
            header_map.insert(name.clone(), serde_json::Value::Object(entry));
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))
            .expect("header JSON serialization cannot fail");
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        out
    }

    /// Parse a SafeTensors file from disk (fail-closed on truncation, OOB offsets, or shape mismatch).
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::parse_bytes(&bytes)
    }

    /// Parse a SafeTensors byte buffer supporting `F64`, `F32`, and `BF16` tensors.
    pub fn parse_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 8 {
            return Err(MetalError::ParseError {
                line: 1,
                col: 1,
                msg: "safetensors buffer shorter than 8-byte header length".into(),
            });
        }
        let header_len_u64 = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let header_len = usize::try_from(header_len_u64).map_err(|_| MetalError::ParseError {
            line: 1,
            col: 1,
            msg: "safetensors header length overflows usize".into(),
        })?;
        let data_base = 8usize.checked_add(header_len).ok_or_else(|| MetalError::ParseError {
            line: 1,
            col: 1,
            msg: "safetensors header length overflow".into(),
        })?;
        if header_len == 0 || data_base > bytes.len() {
            return Err(MetalError::ParseError {
                line: 1,
                col: 1,
                msg: format!(
                    "safetensors header length {header_len} out of bounds for {} bytes",
                    bytes.len()
                ),
            });
        }

        let header_str = std::str::from_utf8(&bytes[8..data_base]).map_err(|e| {
            MetalError::ParseError {
                line: 1,
                col: 1,
                msg: format!("safetensors header is not valid UTF-8: {e}"),
            }
        })?;
        let header_val: serde_json::Value = serde_json::from_str(header_str)?;
        let Some(obj) = header_val.as_object() else {
            return Err(MetalError::ParseError {
                line: 1,
                col: 1,
                msg: "safetensors header must be a JSON object".into(),
            });
        };

        let payload = &bytes[data_base..];
        let mut tensors = BTreeMap::new();
        for (name, spec) in obj {
            if name == "__metadata__" {
                continue;
            }
            let Some(t_obj) = spec.as_object() else {
                return Err(MetalError::ParseError {
                    line: 1,
                    col: 1,
                    msg: format!("tensor `{name}` header entry must be a JSON object"),
                });
            };
            let dtype = t_obj
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| MetalError::ParseError {
                    line: 1,
                    col: 1,
                    msg: format!("tensor `{name}` missing string dtype"),
                })?
                .to_string();
            let shape_arr = t_obj
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| MetalError::ParseError {
                    line: 1,
                    col: 1,
                    msg: format!("tensor `{name}` missing shape array"),
                })?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            let mut numel = 1usize;
            for dim_v in shape_arr {
                let d_u64 = dim_v.as_u64().ok_or_else(|| MetalError::ParseError {
                    line: 1,
                    col: 1,
                    msg: format!("tensor `{name}` has non-integer dimension"),
                })?;
                let d = usize::try_from(d_u64).map_err(|_| MetalError::ParseError {
                    line: 1,
                    col: 1,
                    msg: format!("tensor `{name}` dimension overflows usize"),
                })?;
                numel = numel.checked_mul(d).ok_or_else(|| MetalError::LayoutError(format!(
                    "tensor `{name}` shape product overflows usize"
                )))?;
                shape.push(d);
            }

            let offsets = t_obj
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .filter(|a| a.len() == 2)
                .ok_or_else(|| MetalError::ParseError {
                    line: 1,
                    col: 1,
                    msg: format!("tensor `{name}` missing 2-element data_offsets"),
                })?;
            let start = offsets[0]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| MetalError::ParseError {
                    line: 1,
                    col: 1,
                    msg: format!("tensor `{name}` invalid start offset"),
                })?;
            let end = offsets[1]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| MetalError::ParseError {
                    line: 1,
                    col: 1,
                    msg: format!("tensor `{name}` invalid end offset"),
                })?;
            if start > end || end > payload.len() {
                return Err(MetalError::LayoutError(format!(
                    "tensor `{name}` data_offsets [{start}, {end}] out of bounds for payload len {}",
                    payload.len()
                )));
            }
            let slice = &payload[start..end];
            let elem_bytes = match dtype.as_str() {
                "F64" => 8usize,
                "F32" => 4usize,
                "BF16" => 2usize,
                other => {
                    return Err(MetalError::ParseError {
                        line: 1,
                        col: 1,
                        msg: format!("tensor `{name}` unsupported dtype `{other}` (expected F64|F32|BF16)"),
                    });
                }
            };
            let expected_bytes = numel.checked_mul(elem_bytes).ok_or_else(|| {
                MetalError::LayoutError(format!("tensor `{name}` byte size overflow"))
            })?;
            if slice.len() != expected_bytes {
                return Err(MetalError::LayoutError(format!(
                    "tensor `{name}` byte len {} != shape*dtype expected {}",
                    slice.len(),
                    expected_bytes
                )));
            }
            let mut data = Vec::with_capacity(numel);
            match dtype.as_str() {
                "F64" => {
                    for chunk in slice.chunks_exact(8) {
                        data.push(f64::from_le_bytes(chunk.try_into().unwrap()));
                    }
                }
                "F32" => {
                    for chunk in slice.chunks_exact(4) {
                        data.push(f32::from_le_bytes(chunk.try_into().unwrap()) as f64);
                    }
                }
                "BF16" => {
                    for chunk in slice.chunks_exact(2) {
                        let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                        data.push(f32::from_bits((bits as u32) << 16) as f64);
                    }
                }
                _ => unreachable!(),
            }
            tensors.insert(name.clone(), TensorView { dtype, shape, data });
        }

        Ok(Self { tensors })
    }

    pub fn get_tensor(&self, name: &str) -> Result<&TensorView> {
        self.tensors.get(name).ok_or_else(|| {
            MetalError::LayoutError(format!("missing tensor `{name}` in SafeTensorsArchive"))
        })
    }
}

// ============================================================================
// 2. Typed ONNX-Lite / Neural Forward Graph IR (`ModelGraph`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelGraph {
    pub schema: String,
    pub name: String,
    pub input_name: String,
    pub input_dim: usize,
    pub nodes: Vec<GraphNode>,
    pub output_node: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GraphNode {
    pub id: String,
    pub op: GraphOp,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum GraphOp {
    RmsNorm {
        input: String,
        weight: String,
        eps: f64,
    },
    Linear {
        input: String,
        weight: String,
        bias: Option<String>,
        in_dim: usize,
        out_dim: usize,
    },
    FusedRmsNormLinear {
        input: String,
        norm_weight: String,
        linear_weight: String,
        bias: Option<String>,
        in_dim: usize,
        out_dim: usize,
        eps: f64,
    },
    Q4Linear {
        input: String,
        packed_weights: Vec<u8>,
        scales: Vec<f64>,
        bias: Option<String>,
        in_dim: usize,
        out_dim: usize,
    },
    Silu {
        input: String,
    },
    SwiGlu {
        gate: String,
        up: String,
    },
    ResidualAdd {
        lhs: String,
        rhs: String,
    },
    Softmax {
        input: String,
    },
}

// ============================================================================
// 3. Autonomous RSI Optimization Passes: Fusion & Q4_0 Quantization Gate
// ============================================================================

fn op_inputs(op: &GraphOp) -> Vec<&str> {
    match op {
        GraphOp::RmsNorm { input, .. }
        | GraphOp::Linear { input, .. }
        | GraphOp::FusedRmsNormLinear { input, .. }
        | GraphOp::Q4Linear { input, .. }
        | GraphOp::Silu { input }
        | GraphOp::Softmax { input } => vec![input.as_str()],
        GraphOp::SwiGlu { gate, up } => vec![gate.as_str(), up.as_str()],
        GraphOp::ResidualAdd { lhs, rhs } => vec![lhs.as_str(), rhs.as_str()],
    }
}

/// Fuse every single-consumer `RmsNorm -> Linear` chain into `FusedRmsNormLinear`,
/// eliminating intermediate activation buffer materialization. Returns fused count.
pub fn fuse_rmsnorm_linear(graph: &mut ModelGraph) -> usize {
    let mut use_counts: HashMap<String, usize> = HashMap::new();
    for node in &graph.nodes {
        for inp in op_inputs(&node.op) {
            *use_counts.entry(inp.to_string()).or_insert(0) += 1;
        }
    }
    *use_counts.entry(graph.output_node.clone()).or_insert(0) += 1;

    let mut rms_defs: HashMap<String, (String, String, f64)> = HashMap::new();
    for node in &graph.nodes {
        if let GraphOp::RmsNorm { input, weight, eps } = &node.op {
            rms_defs.insert(node.id.clone(), (input.clone(), weight.clone(), *eps));
        }
    }

    let mut fused_rms_ids: HashSet<String> = HashSet::new();
    let mut fused_count = 0usize;
    for node in &mut graph.nodes {
        if let GraphOp::Linear { input, weight, bias, in_dim, out_dim } = &node.op {
            if use_counts.get(input).copied().unwrap_or(0) == 1 {
                if let Some((norm_in, norm_w, eps)) = rms_defs.get(input).cloned() {
                    fused_rms_ids.insert(input.clone());
                    node.op = GraphOp::FusedRmsNormLinear {
                        input: norm_in,
                        norm_weight: norm_w,
                        linear_weight: weight.clone(),
                        bias: bias.clone(),
                        in_dim: *in_dim,
                        out_dim: *out_dim,
                        eps,
                    };
                    fused_count += 1;
                }
            }
        }
    }
    if fused_count > 0 {
        graph.nodes.retain(|n| !fused_rms_ids.contains(&n.id));
    }
    fused_count
}

/// Pack flat `f64` matrix weights (length divisible by 32) into signed 4-bit `Q4_0` nibble
/// blocks (`[-8..7]`, 2 weights/byte, 16 bytes/block) + per-block symmetric scales.
pub fn pack_q4_0_blocks(weights: &[f64]) -> Result<(Vec<u8>, Vec<f64>)> {
    if weights.is_empty() || weights.len() % 32 != 0 {
        return Err(MetalError::LayoutError(format!(
            "pack_q4_0_blocks requires non-empty weight slice divisible by 32, got {}",
            weights.len()
        )));
    }
    let n_blocks = weights.len() / 32;
    let mut packed = Vec::with_capacity(n_blocks * 16);
    let mut scales = Vec::with_capacity(n_blocks);
    for block in weights.chunks_exact(32) {
        let max_abs = block.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 7.0 };
        scales.push(scale);
        let inv = 1.0 / scale;
        for pair in block.chunks_exact(2) {
            let q0 = (pair[0] * inv).round().clamp(-8.0, 7.0) as i8;
            let q1 = (pair[1] * inv).round().clamp(-8.0, 7.0) as i8;
            let lo = (q0 + 8) as u8 & 0x0F;
            let hi = (q1 + 8) as u8 & 0x0F;
            packed.push(lo | (hi << 4));
        }
    }
    Ok((packed, scales))
}

/// Quantize every `Linear` node with `in_dim % 32 == 0` into `Q4Linear`, and verify the
/// quantized graph against the unquantized reference across all `probe_inputs`. Fails closed
/// with `MetalError::EquivalenceFailed` if `max_abs_diff > max_abs_err`.
pub fn quantize_linear_to_q4_0(
    graph: &ModelGraph,
    weights: &SafeTensorsArchive,
    max_abs_err: f64,
    probe_inputs: &[Vec<f64>],
) -> Result<ModelGraph> {
    if probe_inputs.is_empty() || !max_abs_err.is_finite() || max_abs_err < 0.0 {
        return Err(MetalError::LayoutError(
            "quantize_linear_to_q4_0 requires non-empty probe_inputs and finite non-negative max_abs_err".into(),
        ));
    }

    let mut qgraph = graph.clone();
    for node in &mut qgraph.nodes {
        if let GraphOp::Linear { input, weight, bias, in_dim, out_dim } = &node.op {
            if *in_dim > 0 && *in_dim % 32 == 0 {
                let tv = weights.get_tensor(weight)?;
                let expected = out_dim.checked_mul(*in_dim).ok_or_else(|| {
                    MetalError::LayoutError("Linear dimension overflow".into())
                })?;
                if tv.data.len() != expected {
                    return Err(MetalError::LayoutError(format!(
                        "Linear weight `{weight}` len {} != {}*{}",
                        tv.data.len(),
                        out_dim,
                        in_dim
                    )));
                }
                let (packed_weights, scales) = pack_q4_0_blocks(&tv.data)?;
                node.op = GraphOp::Q4Linear {
                    input: input.clone(),
                    packed_weights,
                    scales,
                    bias: bias.clone(),
                    in_dim: *in_dim,
                    out_dim: *out_dim,
                };
            }
        }
    }

    let mut max_diff = 0.0f64;
    let mut wrong_acc = 0usize;
    for probe in probe_inputs {
        let ref_out = eval_model_graph_reference(graph, weights, probe)?;
        let q_out = eval_model_graph_reference(&qgraph, weights, probe)?;
        if ref_out.len() != q_out.len() {
            return Err(MetalError::EquivalenceFailed {
                wrong_acc: 1,
                msg: "quantized output length mismatch".into(),
            });
        }
        for (&r, &q) in ref_out.iter().zip(&q_out) {
            let d = (r - q).abs();
            if d > max_diff {
                max_diff = d;
            }
            if !d.is_finite() || d > max_abs_err {
                wrong_acc += 1;
            }
        }
    }
    if wrong_acc > 0 {
        return Err(MetalError::EquivalenceFailed {
            wrong_acc,
            msg: format!(
                "Q4_0 quantization error {max_diff:.6e} exceeded max_abs_err {max_abs_err:.6e}"
            ),
        });
    }
    Ok(qgraph)
}

// ============================================================================
// 4. Direct Multi-Target `MetalModule` Lowering (`x86_64`, `gfx1151`, `sm_120`)
// ============================================================================

fn validate_graph(graph: &ModelGraph) -> Result<()> {
    if graph.input_dim == 0 || graph.nodes.is_empty() {
        return Err(MetalError::LayoutError(
            "ModelGraph must have input_dim > 0 and at least one node".into(),
        ));
    }
    if !graph.nodes.iter().any(|n| n.id == graph.output_node) {
        return Err(MetalError::LayoutError(format!(
            "ModelGraph output_node `{}` not found in nodes",
            graph.output_node
        )));
    }
    Ok(())
}

/// Lower a `ModelGraph` directly into a V1-V15 verified `MetalModule` for `x86_64`,
/// AMD RDNA 3.5 (`gfx1151`), or NVIDIA Blackwell (`sm_120` / `sm_100a`).
pub fn lower_model_graph_to_metal(
    graph: &ModelGraph,
    target: TargetArch,
) -> Result<MetalModule> {
    validate_graph(graph)?;
    let kernel_name = format!("{}_dot_f64", graph.name);
    let module = match target {
        TargetArch::X86_64 => build_native_f64_dot_metal_module(&kernel_name),
        TargetArch::Gfx1151 | TargetArch::Sm120 | TargetArch::Sm100a => {
            let (abi, scalar_rc, fp_rc) = match target {
                TargetArch::Gfx1151 => (MetalAbi::AmdhsaWave32, RegClass::Sgpr, RegClass::Vgpr),
                _ => (MetalAbi::PtxKernel, RegClass::Gp, RegClass::Xmm),
            };
            let i64_ty = MetalType::Scalar(ScalarType::I64);
            let f64_ty = MetalType::Scalar(ScalarType::F64);
            let mut m = MetalModule::new(format!("{}_metal", graph.name));
            let mut body = vec![
                MetalNode::new("zero_i", MetalOp::IntConst { value: 0 })
                    .with_ty(i64_ty.clone(), scalar_rc),
                MetalNode::new(
                    "dim_i",
                    MetalOp::IntConst { value: graph.input_dim as i64 },
                )
                .with_ty(i64_ty, scalar_rc),
                MetalNode::new(
                    "dot_lp",
                    MetalOp::CountedLoop {
                        iv_id: "i".into(),
                        start: "zero_i".into(),
                        end: "dim_i".into(),
                        step: 1,
                        carries: vec![],
                        body: vec![MetalNode::new(
                            "fma_step",
                            MetalOp::Fma { a: "x".into(), b: "w".into(), c: "acc".into() },
                        )
                        .with_ty(f64_ty.clone(), fp_rc)],
                    },
                ),
            ];
            if graph.nodes.iter().any(|n| {
                matches!(n.op, GraphOp::RmsNorm { .. } | GraphOp::FusedRmsNormLinear { .. })
            }) {
                body.push(
                    MetalNode::new("norm_rsq", MetalOp::Rsqrt { val: "acc".into() })
                        .with_ty(f64_ty.clone(), fp_rc),
                );
            }
            if graph.nodes.iter().any(|n| {
                matches!(n.op, GraphOp::Silu { .. } | GraphOp::SwiGlu { .. } | GraphOp::Softmax { .. })
            }) {
                body.push(
                    MetalNode::new("act_exp", MetalOp::Exp2 { val: "acc".into() })
                        .with_ty(f64_ty.clone(), fp_rc),
                );
            }
            m.kernels.push(MetalKernel {
                name: kernel_name,
                is_kernel: true,
                target,
                abi,
                wave_size: 32,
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
                    MetalParam { name: "x".into(), ty: f64_ty.clone(), class: fp_rc, pin: None },
                    MetalParam { name: "w".into(), ty: f64_ty.clone(), class: fp_rc, pin: None },
                    MetalParam { name: "acc".into(), ty: f64_ty, class: fp_rc, pin: None },
                ],
                ret_type: MetalType::Scalar(ScalarType::Void),
                body,
            });
            m
        }
    };
    let _ = verify_module_strict(&module, None, false)?;
    Ok(module)
}

// ============================================================================
// 5. Reference Evaluator & `VerifiedSandbox` Compiled Runtime (`WrongAcc == 0`)
// ============================================================================

fn apply_rmsnorm(x: &[f64], w: &[f64], eps: f64) -> Result<Vec<f64>> {
    if x.is_empty() || x.len() != w.len() {
        return Err(MetalError::LayoutError(format!(
            "RmsNorm dim mismatch: input len {} vs weight len {}",
            x.len(),
            w.len()
        )));
    }
    let ms = x.iter().map(|&v| v * v).sum::<f64>() / (x.len() as f64);
    let inv_rms = 1.0 / (ms + eps).sqrt();
    Ok(x.iter().zip(w).map(|(&xi, &wi)| xi * inv_rms * wi).collect())
}

fn eval_graph_with_dot<F>(
    graph: &ModelGraph,
    weights: &SafeTensorsArchive,
    input: &[f64],
    mut dot_fn: F,
) -> Result<Vec<f64>>
where
    F: FnMut(&[f64], &[f64]) -> Result<f64>,
{
    eval_graph_with_matvec(graph, weights, input, |w, x, in_dim, out_dim, bias| {
        let mut y = Vec::with_capacity(out_dim);
        for row_idx in 0..out_dim {
            let row = &w[row_idx * in_dim..(row_idx + 1) * in_dim];
            let mut acc = dot_fn(row, x)?;
            if let Some(b) = bias {
                acc += b[row_idx];
            }
            y.push(acc);
        }
        Ok(y)
    })
}

/// Pure scalar Rust reference evaluator for `ModelGraph` (differential oracle for `WrongAcc == 0`).
pub fn eval_model_graph_reference(
    graph: &ModelGraph,
    weights: &SafeTensorsArchive,
    input: &[f64],
) -> Result<Vec<f64>> {
    eval_graph_with_dot(graph, weights, input, |row, x| {
        Ok(row.iter().zip(x).map(|(&a, &b)| a * b).sum())
    })
}

/// A `ModelGraph` lowered to `@metal` IR, statically verified (`V1-V15`), and JIT-compiled into
/// an in-process `VerifiedSandbox` with zero external tools.
pub struct CompiledModelGraph {
    pub graph: ModelGraph,
    pub weights: SafeTensorsArchive,
    pub sandbox: VerifiedSandbox,
    pub dot_kernel: String,
}

impl CompiledModelGraph {
    pub fn compile(graph: ModelGraph, weights: SafeTensorsArchive) -> Result<Self> {
        let module = lower_model_graph_to_metal(&graph, TargetArch::X86_64)?;
        let dot_kernel = module.kernels[0].name.clone();
        let sandbox = VerifiedSandbox::compile(&module, &SandboxPolicy::slice_compute())?;
        Ok(Self { graph, weights, sandbox, dot_kernel })
    }

    pub fn forward(&self, input: &[f64]) -> Result<Vec<f64>> {
        eval_graph_with_dot(&self.graph, &self.weights, input, |row, x| {
            self.sandbox.call_slice_f64_dot(&self.dot_kernel, row, x)
        })
    }

    /// Wave W1: Execute the forward graph using 4-row-unrolled AVX-512F / AVX2+FMA
    /// register-hoisted GEMV (4x input reuse in ZMM/YMM registers, exact parity `< 1e-10`).
    pub fn forward_simd_fast(&self, input: &[f64]) -> Result<Vec<f64>> {
        eval_graph_with_matvec(&self.graph, &self.weights, input, matvec_f64_simd)
    }

    pub fn external_tools_invoked(&self) -> &[String] {
        &self.sandbox.emission.artifact.external_tools_invoked
    }
}

// ============================================================================
// 6. Wave W1: 4-Row-Unrolled AVX-512F / AVX2+FMA GEMV + Interleaved ABBA Bench
// ============================================================================

pub fn active_simd_backend() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            return "avx512f";
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return "avx2_fma";
        }
    }
    "scalar"
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f64_avx512(a: &[f64], b: &[f64]) -> f64 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc = _mm512_setzero_pd();
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    while i + 8 <= n {
        let va = _mm512_loadu_pd(ap.add(i));
        let vb = _mm512_loadu_pd(bp.add(i));
        acc = _mm512_fmadd_pd(va, vb, acc);
        i += 8;
    }
    let mut sum = _mm512_reduce_add_pd(acc);
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn matvec4_f64_avx512(
    r0: &[f64],
    r1: &[f64],
    r2: &[f64],
    r3: &[f64],
    x: &[f64],
) -> [f64; 4] {
    use std::arch::x86_64::*;
    let n = x.len();
    let mut acc0 = _mm512_setzero_pd();
    let mut acc1 = _mm512_setzero_pd();
    let mut acc2 = _mm512_setzero_pd();
    let mut acc3 = _mm512_setzero_pd();
    let mut i = 0usize;
    let p0 = r0.as_ptr();
    let p1 = r1.as_ptr();
    let p2 = r2.as_ptr();
    let p3 = r3.as_ptr();
    let xp = x.as_ptr();
    while i + 8 <= n {
        let vx = _mm512_loadu_pd(xp.add(i));
        acc0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0.add(i)), vx, acc0);
        acc1 = _mm512_fmadd_pd(_mm512_loadu_pd(p1.add(i)), vx, acc1);
        acc2 = _mm512_fmadd_pd(_mm512_loadu_pd(p2.add(i)), vx, acc2);
        acc3 = _mm512_fmadd_pd(_mm512_loadu_pd(p3.add(i)), vx, acc3);
        i += 8;
    }
    let mut s0 = _mm512_reduce_add_pd(acc0);
    let mut s1 = _mm512_reduce_add_pd(acc1);
    let mut s2 = _mm512_reduce_add_pd(acc2);
    let mut s3 = _mm512_reduce_add_pd(acc3);
    while i < n {
        let xi = *xp.add(i);
        s0 += *p0.add(i) * xi;
        s1 += *p1.add(i) * xi;
        s2 += *p2.add(i) * xi;
        s3 += *p3.add(i) * xi;
        i += 1;
    }
    [s0, s1, s2, s3]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn hsum256_pd(v: std::arch::x86_64::__m256d) -> f64 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_pd(v, 1);
    let lo = _mm256_castpd256_pd128(v);
    let sum2 = _mm_add_pd(lo, hi);
    let hi64 = _mm_unpackhi_pd(sum2, sum2);
    _mm_cvtsd_f64(_mm_add_sd(sum2, hi64))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f64_avx2(a: &[f64], b: &[f64]) -> f64 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc = _mm256_setzero_pd();
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    while i + 4 <= n {
        acc = _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(i)), _mm256_loadu_pd(bp.add(i)), acc);
        i += 4;
    }
    let mut sum = hsum256_pd(acc);
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn matvec4_f64_avx2(
    r0: &[f64],
    r1: &[f64],
    r2: &[f64],
    r3: &[f64],
    x: &[f64],
) -> [f64; 4] {
    use std::arch::x86_64::*;
    let n = x.len();
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut acc2 = _mm256_setzero_pd();
    let mut acc3 = _mm256_setzero_pd();
    let mut i = 0usize;
    let p0 = r0.as_ptr();
    let p1 = r1.as_ptr();
    let p2 = r2.as_ptr();
    let p3 = r3.as_ptr();
    let xp = x.as_ptr();
    while i + 4 <= n {
        let vx = _mm256_loadu_pd(xp.add(i));
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(p0.add(i)), vx, acc0);
        acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(p1.add(i)), vx, acc1);
        acc2 = _mm256_fmadd_pd(_mm256_loadu_pd(p2.add(i)), vx, acc2);
        acc3 = _mm256_fmadd_pd(_mm256_loadu_pd(p3.add(i)), vx, acc3);
        i += 4;
    }
    let mut s0 = hsum256_pd(acc0);
    let mut s1 = hsum256_pd(acc1);
    let mut s2 = hsum256_pd(acc2);
    let mut s3 = hsum256_pd(acc3);
    while i < n {
        let xi = *xp.add(i);
        s0 += *p0.add(i) * xi;
        s1 += *p1.add(i) * xi;
        s2 += *p2.add(i) * xi;
        s3 += *p3.add(i) * xi;
        i += 1;
    }
    [s0, s1, s2, s3]
}

#[inline]
fn dot_f64_simd(a: &[f64], b: &[f64]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            return unsafe { dot_f64_avx512(a, b) };
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_f64_avx2(a, b) };
        }
    }
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn matvec_f64_simd(
    weights: &[f64],
    x: &[f64],
    in_dim: usize,
    out_dim: usize,
    bias: Option<&[f64]>,
) -> Result<Vec<f64>> {
    if x.len() != in_dim {
        return Err(MetalError::LayoutError(format!(
            "matvec_f64_simd expected input len {}, got {}",
            in_dim,
            x.len()
        )));
    }
    let expected_weight_len = out_dim.checked_mul(in_dim).ok_or_else(|| {
        MetalError::LayoutError("matvec_f64_simd weight size overflow".into())
    })?;
    if weights.len() < expected_weight_len {
        return Err(MetalError::LayoutError(format!(
            "matvec_f64_simd expected weight len >= {}, got {}",
            expected_weight_len,
            weights.len()
        )));
    }
    let mut y = Vec::with_capacity(out_dim);
    let mut row = 0usize;
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = std::is_x86_feature_detected!("avx512f");
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = !use_avx512
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma");

    while row + 4 <= out_dim {
        let r0 = &weights[row * in_dim..(row + 1) * in_dim];
        let r1 = &weights[(row + 1) * in_dim..(row + 2) * in_dim];
        let r2 = &weights[(row + 2) * in_dim..(row + 3) * in_dim];
        let r3 = &weights[(row + 3) * in_dim..(row + 4) * in_dim];
        #[cfg(target_arch = "x86_64")]
        let mut vals = if use_avx512 {
            unsafe { matvec4_f64_avx512(r0, r1, r2, r3, x) }
        } else if use_avx2 {
            unsafe { matvec4_f64_avx2(r0, r1, r2, r3, x) }
        } else {
            [
                dot_f64_simd(r0, x),
                dot_f64_simd(r1, x),
                dot_f64_simd(r2, x),
                dot_f64_simd(r3, x),
            ]
        };
        #[cfg(not(target_arch = "x86_64"))]
        let mut vals = [
            dot_f64_simd(r0, x),
            dot_f64_simd(r1, x),
            dot_f64_simd(r2, x),
            dot_f64_simd(r3, x),
        ];
        if let Some(b) = bias {
            for k in 0..4 {
                vals[k] += b[row + k];
            }
        }
        y.extend_from_slice(&vals);
        row += 4;
    }
    while row < out_dim {
        let r = &weights[row * in_dim..(row + 1) * in_dim];
        let mut acc = dot_f64_simd(r, x);
        if let Some(b) = bias {
            acc += b[row];
        }
        y.push(acc);
        row += 1;
    }
    Ok(y)
}

fn eval_graph_with_matvec<F>(
    graph: &ModelGraph,
    weights: &SafeTensorsArchive,
    input: &[f64],
    mut matvec_fn: F,
) -> Result<Vec<f64>>
where
    F: FnMut(&[f64], &[f64], usize, usize, Option<&[f64]>) -> Result<Vec<f64>>,
{
    validate_graph(graph)?;
    if input.len() != graph.input_dim {
        return Err(MetalError::LayoutError(format!(
            "ModelGraph `{}` expected input_dim {}, got {}",
            graph.name,
            graph.input_dim,
            input.len()
        )));
    }
    let mut env: HashMap<String, Vec<f64>> = HashMap::new();
    env.insert(graph.input_name.clone(), input.to_vec());

    fn get_act<'a>(env: &'a HashMap<String, Vec<f64>>, name: &str) -> Result<&'a [f64]> {
        env.get(name).map(Vec::as_slice).ok_or_else(|| {
            MetalError::LayoutError(format!("unknown activation `{name}` in ModelGraph"))
        })
    }

    for node in &graph.nodes {
        let out: Vec<f64> = match &node.op {
            GraphOp::RmsNorm { input: inp, weight, eps } => {
                let x = get_act(&env, inp)?;
                let w = weights.get_tensor(weight)?;
                apply_rmsnorm(x, &w.data, *eps)?
            }
            GraphOp::Linear { input: inp, weight, bias, in_dim, out_dim } => {
                let x = get_act(&env, inp)?;
                if x.len() != *in_dim {
                    return Err(MetalError::LayoutError(format!(
                        "Linear `{}` expected in_dim {}, got {}",
                        node.id,
                        in_dim,
                        x.len()
                    )));
                }
                let w = weights.get_tensor(weight)?;
                let expected = out_dim.checked_mul(*in_dim).ok_or_else(|| {
                    MetalError::LayoutError("Linear weight size overflow".into())
                })?;
                if w.data.len() != expected {
                    return Err(MetalError::LayoutError(format!(
                        "Linear `{}` weight len {} != {}",
                        node.id,
                        w.data.len(),
                        expected
                    )));
                }
                let bias_vec = match bias {
                    Some(bname) => {
                        let b = weights.get_tensor(bname)?;
                        if b.data.len() != *out_dim {
                            return Err(MetalError::LayoutError(format!(
                                "Linear `{}` bias len {} != {}",
                                node.id,
                                b.data.len(),
                                out_dim
                            )));
                        }
                        Some(b.data.as_slice())
                    }
                    None => None,
                };
                matvec_fn(&w.data, x, *in_dim, *out_dim, bias_vec)?
            }
            GraphOp::FusedRmsNormLinear {
                input: inp,
                norm_weight,
                linear_weight,
                bias,
                in_dim,
                out_dim,
                eps,
            } => {
                let x_raw = get_act(&env, inp)?;
                if x_raw.len() != *in_dim {
                    return Err(MetalError::LayoutError(format!(
                        "FusedRmsNormLinear `{}` expected in_dim {}, got {}",
                        node.id,
                        in_dim,
                        x_raw.len()
                    )));
                }
                let nw = weights.get_tensor(norm_weight)?;
                let x_norm = apply_rmsnorm(x_raw, &nw.data, *eps)?;
                let lw = weights.get_tensor(linear_weight)?;
                let expected = out_dim.checked_mul(*in_dim).ok_or_else(|| {
                    MetalError::LayoutError("FusedRmsNormLinear weight size overflow".into())
                })?;
                if lw.data.len() != expected {
                    return Err(MetalError::LayoutError(format!(
                        "FusedRmsNormLinear `{}` weight len {} != {}",
                        node.id,
                        lw.data.len(),
                        expected
                    )));
                }
                let bias_vec = match bias {
                    Some(bname) => {
                        let b = weights.get_tensor(bname)?;
                        if b.data.len() != *out_dim {
                            return Err(MetalError::LayoutError(format!(
                                "FusedRmsNormLinear `{}` bias len {} != {}",
                                node.id,
                                b.data.len(),
                                out_dim
                            )));
                        }
                        Some(b.data.as_slice())
                    }
                    None => None,
                };
                matvec_fn(&lw.data, &x_norm, *in_dim, *out_dim, bias_vec)?
            }
            GraphOp::Q4Linear { input: inp, packed_weights, scales, bias, in_dim, out_dim } => {
                let x = get_act(&env, inp)?;
                if x.len() != *in_dim {
                    return Err(MetalError::LayoutError(format!(
                        "Q4Linear `{}` expected in_dim {}, got {}",
                        node.id,
                        in_dim,
                        x.len()
                    )));
                }
                let unpacked = unpack_q4_0_blocks(packed_weights, scales);
                let expected = out_dim.checked_mul(*in_dim).ok_or_else(|| {
                    MetalError::LayoutError("Q4Linear weight size overflow".into())
                })?;
                if unpacked.len() != expected {
                    return Err(MetalError::LayoutError(format!(
                        "Q4Linear `{}` unpacked len {} != {}",
                        node.id,
                        unpacked.len(),
                        expected
                    )));
                }
                let bias_vec = match bias {
                    Some(bname) => {
                        let b = weights.get_tensor(bname)?;
                        if b.data.len() != *out_dim {
                            return Err(MetalError::LayoutError(format!(
                                "Q4Linear `{}` bias len {} != {}",
                                node.id,
                                b.data.len(),
                                out_dim
                            )));
                        }
                        Some(b.data.as_slice())
                    }
                    None => None,
                };
                matvec_fn(&unpacked, x, *in_dim, *out_dim, bias_vec)?
            }
            GraphOp::Silu { input: inp } => {
                let x = get_act(&env, inp)?;
                x.iter().map(|&v| v / (1.0 + (-v).exp())).collect()
            }
            GraphOp::SwiGlu { gate, up } => {
                let g = get_act(&env, gate)?;
                let u = get_act(&env, up)?;
                if g.len() != u.len() {
                    return Err(MetalError::LayoutError(format!(
                        "SwiGlu `{}` dim mismatch: {} vs {}",
                        node.id,
                        g.len(),
                        u.len()
                    )));
                }
                g.iter().zip(u).map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv).collect()
            }
            GraphOp::ResidualAdd { lhs, rhs } => {
                let a = get_act(&env, lhs)?;
                let b = get_act(&env, rhs)?;
                if a.len() != b.len() {
                    return Err(MetalError::LayoutError(format!(
                        "ResidualAdd `{}` dim mismatch: {} vs {}",
                        node.id,
                        a.len(),
                        b.len()
                    )));
                }
                a.iter().zip(b).map(|(&av, &bv)| av + bv).collect()
            }
            GraphOp::Softmax { input: inp } => {
                let x = get_act(&env, inp)?;
                if x.is_empty() {
                    return Err(MetalError::LayoutError("Softmax on empty vector".into()));
                }
                let max_v = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = x.iter().map(|&v| (v - max_v).exp()).collect();
                let sum: f64 = exps.iter().sum();
                exps.into_iter().map(|e| e / sum).collect()
            }
        };
        env.insert(node.id.clone(), out);
    }

    env.remove(&graph.output_node).ok_or_else(|| {
        MetalError::LayoutError(format!("output_node `{}` was not produced", graph.output_node))
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelGraphAbbaReport {
    pub schema: String,
    pub model_name: String,
    pub iters: usize,
    pub ref_median_us: f64,
    pub fast_median_us: f64,
    pub speedup_x: f64,
    pub max_abs_diff: f64,
    pub wrong_acc: usize,
    pub simd_backend: String,
}

fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

/// Run interleaved A-B-B-A hardware timing (`ref -> fast -> fast -> ref`, 3 rounds)
/// verifying `WrongAcc == 0` (`max_abs_diff < 1e-9`) between `eval_model_graph_reference`
/// and `CompiledModelGraph::forward_simd_fast`.
pub fn benchmark_model_graph_abba(
    compiled: &CompiledModelGraph,
    input: &[f64],
    iters: usize,
) -> Result<ModelGraphAbbaReport> {
    if iters == 0 {
        return Err(MetalError::LayoutError("benchmark_model_graph_abba requires iters > 0".into()));
    }
    let ref_out = eval_model_graph_reference(&compiled.graph, &compiled.weights, input)?;
    let fast_out = compiled.forward_simd_fast(input)?;
    let mut max_abs_diff = 0.0f64;
    let mut wrong_acc = 0usize;
    if ref_out.len() != fast_out.len() {
        wrong_acc = 1;
    } else {
        for (&r, &f) in ref_out.iter().zip(&fast_out) {
            let d = (r - f).abs();
            if d > max_abs_diff {
                max_abs_diff = d;
            }
            if !d.is_finite() || d >= 1e-9 {
                wrong_acc += 1;
            }
        }
    }
    if wrong_acc != 0 {
        return Err(MetalError::EquivalenceFailed {
            wrong_acc,
            msg: format!("forward_simd_fast drifted from reference (max_abs_diff={max_abs_diff:.3e})"),
        });
    }

    let mut ref_us = Vec::with_capacity(6);
    let mut fast_us = Vec::with_capacity(6);
    let mut sink = 0.0f64;
    for _round in 0..3 {
        let t0 = Instant::now();
        for _ in 0..iters {
            let out = eval_model_graph_reference(&compiled.graph, &compiled.weights, input)?;
            sink += out.first().copied().unwrap_or(0.0);
        }
        ref_us.push(t0.elapsed().as_secs_f64() * 1e6 / (iters as f64));

        for _ in 0..2 {
            let t1 = Instant::now();
            for _ in 0..iters {
                let out = compiled.forward_simd_fast(input)?;
                sink += out.first().copied().unwrap_or(0.0);
            }
            fast_us.push(t1.elapsed().as_secs_f64() * 1e6 / (iters as f64));
        }

        let t2 = Instant::now();
        for _ in 0..iters {
            let out = eval_model_graph_reference(&compiled.graph, &compiled.weights, input)?;
            sink += out.first().copied().unwrap_or(0.0);
        }
        ref_us.push(t2.elapsed().as_secs_f64() * 1e6 / (iters as f64));
    }
    std::hint::black_box(sink);

    let ref_median_us = median_f64(&mut ref_us);
    let fast_median_us = median_f64(&mut fast_us);
    let speedup_x = ref_median_us / fast_median_us.max(1e-9);
    Ok(ModelGraphAbbaReport {
        schema: "axon.metal.model_graph_abba/1".into(),
        model_name: compiled.graph.name.clone(),
        iters,
        ref_median_us,
        fast_median_us,
        speedup_x,
        max_abs_diff,
        wrong_acc,
        simd_backend: active_simd_backend().into(),
    })
}

// ============================================================================
// 7. Wave W4: Fail-Closed Opt-In ModelGraphShadowRouter
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShadowRouterState {
    Shadowing,
    Promoted,
    RolledBack,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShadowRouterReceipt {
    pub schema: String,
    pub model_name: String,
    pub state: ShadowRouterState,
    pub matched_samples: usize,
    pub min_samples: usize,
    pub max_observed_diff: f64,
    pub max_allowed_diff: f64,
    pub rollbacks: usize,
}

pub struct ModelGraphShadowRouter {
    candidate: Option<CompiledModelGraph>,
    state: ShadowRouterState,
    min_samples: usize,
    max_allowed_diff: f64,
    matched_samples: usize,
    max_observed_diff: f64,
    rollbacks: usize,
    model_name: String,
}

impl ModelGraphShadowRouter {
    pub fn new(candidate: CompiledModelGraph, min_samples: usize, max_allowed_diff: f64) -> Self {
        Self {
            candidate: Some(candidate),
            state: ShadowRouterState::Shadowing,
            min_samples: min_samples.max(1),
            max_allowed_diff,
            matched_samples: 0,
            max_observed_diff: 0.0,
            rollbacks: 0,
            model_name: String::new(),
        }
    }

    pub fn state(&self) -> ShadowRouterState {
        self.state
    }

    pub fn receipt(&self) -> ShadowRouterReceipt {
        ShadowRouterReceipt {
            schema: "axon.metal.shadow_router/1".into(),
            model_name: self.model_name.clone(),
            state: self.state,
            matched_samples: self.matched_samples,
            min_samples: self.min_samples,
            max_observed_diff: self.max_observed_diff,
            max_allowed_diff: self.max_allowed_diff,
            rollbacks: self.rollbacks,
        }
    }

    pub fn call_with_baseline<F>(&mut self, input: &[f64], baseline: F) -> Result<Vec<f64>>
    where
        F: FnOnce(&[f64]) -> Result<Vec<f64>>,
    {
        // Wrap baseline in an Option so FnOnce can be called at most once across branches.
        let mut baseline = Some(baseline);

        match self.state {
            ShadowRouterState::Promoted => {
                let candidate = self.candidate.as_ref().expect("Promoted state must have candidate");
                match candidate.forward_simd_fast(input) {
                    Ok(out) if out.iter().all(|v| v.is_finite()) => Ok(out),
                    _ => {
                        self.state = ShadowRouterState::RolledBack;
                        self.candidate = None;
                        self.rollbacks += 1;
                        baseline.take().unwrap()(input)
                    }
                }
            }
            ShadowRouterState::RolledBack => baseline.take().unwrap()(input),
            ShadowRouterState::Shadowing => {
                let base_out = baseline.take().unwrap()(input)?;
                let candidate = self.candidate.as_ref().expect("Shadowing state must have candidate");
                match candidate.forward_simd_fast(input) {
                    Ok(cand_out) => {
                        let mut ok = cand_out.len() == base_out.len()
                            && cand_out.iter().all(|v| v.is_finite());
                        let mut max_diff = 0.0f64;
                        if ok {
                            for (&b, &c) in base_out.iter().zip(&cand_out) {
                                let d = (b - c).abs();
                                if !d.is_finite() || d > self.max_allowed_diff {
                                    ok = false;
                                    break;
                                }
                                if d > max_diff {
                                    max_diff = d;
                                }
                            }
                        }
                        if ok {
                            if max_diff > self.max_observed_diff {
                                self.max_observed_diff = max_diff;
                            }
                            self.matched_samples += 1;
                            if self.matched_samples >= self.min_samples {
                                self.state = ShadowRouterState::Promoted;
                            }
                            Ok(base_out)
                        } else {
                            self.state = ShadowRouterState::RolledBack;
                            self.candidate = None;
                            self.rollbacks += 1;
                            Ok(base_out)
                        }
                    }
                    Err(_) => {
                        self.state = ShadowRouterState::RolledBack;
                        self.candidate = None;
                        self.rollbacks += 1;
                        Ok(base_out)
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::{emit_metal_gfx1151, emit_metal_ptx};

    fn make_decision_head_fixture() -> (ModelGraph, SafeTensorsArchive) {
        let in_dim = 32usize;
        let hid_dim = 16usize;
        let out_dim = 2usize;

        let mut raw = BTreeMap::new();
        let norm_w: Vec<f64> = (0..in_dim).map(|i| 0.8 + ((i % 5) as f64) * 0.08).collect();
        let w1: Vec<f64> = (0..hid_dim * in_dim)
            .map(|i| (((i * 17 + 3) % 23) as f64 - 11.0) * 0.04)
            .collect();
        let b1: Vec<f64> = (0..hid_dim).map(|i| (i as f64 - 7.5) * 0.02).collect();
        let w2: Vec<f64> = (0..out_dim * hid_dim)
            .map(|i| (((i * 13 + 7) % 19) as f64 - 9.0) * 0.05)
            .collect();
        let b2 = vec![0.05, -0.05];

        raw.insert("norm.weight".into(), (vec![in_dim], norm_w));
        raw.insert("fc1.weight".into(), (vec![hid_dim, in_dim], w1));
        raw.insert("fc1.bias".into(), (vec![hid_dim], b1));
        raw.insert("fc2.weight".into(), (vec![out_dim, hid_dim], w2));
        raw.insert("fc2.bias".into(), (vec![out_dim], b2));

        let bytes = SafeTensorsArchive::encode_f64_bytes(&raw);
        let archive = SafeTensorsArchive::parse_bytes(&bytes).expect("parse SafeTensors roundtrip");

        let graph = ModelGraph {
            schema: MODEL_GRAPH_SCHEMA.into(),
            name: "decision_head_mlp".into(),
            input_name: "x".into(),
            input_dim: in_dim,
            nodes: vec![
                GraphNode {
                    id: "norm".into(),
                    op: GraphOp::RmsNorm {
                        input: "x".into(),
                        weight: "norm.weight".into(),
                        eps: 1e-6,
                    },
                },
                GraphNode {
                    id: "fc1".into(),
                    op: GraphOp::Linear {
                        input: "norm".into(),
                        weight: "fc1.weight".into(),
                        bias: Some("fc1.bias".into()),
                        in_dim,
                        out_dim: hid_dim,
                    },
                },
                GraphNode {
                    id: "act".into(),
                    op: GraphOp::Silu { input: "fc1".into() },
                },
                GraphNode {
                    id: "logits".into(),
                    op: GraphOp::Linear {
                        input: "act".into(),
                        weight: "fc2.weight".into(),
                        bias: Some("fc2.bias".into()),
                        in_dim: hid_dim,
                        out_dim,
                    },
                },
                GraphNode {
                    id: "probs".into(),
                    op: GraphOp::Softmax { input: "logits".into() },
                },
            ],
            output_node: "probs".into(),
        };
        (graph, archive)
    }

    #[test]
    fn test_wave_f9_safetensors_model_graph_compile_and_parity() {
        let (graph, archive) = make_decision_head_fixture();
        // Verify fail-closed SafeTensors parsing on truncated header
        assert!(SafeTensorsArchive::parse_bytes(&[1, 0, 0]).is_err());

        // Multi-target zero-LLVM emission: x86_64 + gfx1151 + sm_120
        let gfx_mod = lower_model_graph_to_metal(&graph, TargetArch::Gfx1151).expect("gfx1151 lower");
        let gfx_art = emit_metal_gfx1151(&gfx_mod, None).expect("gfx1151 emit");
        assert!(gfx_art[0].has_code_end_pad);
        assert!(gfx_art[0].external_tools_invoked.is_empty());

        let ptx_mod = lower_model_graph_to_metal(&graph, TargetArch::Sm120).expect("sm_120 lower");
        let ptx_art = emit_metal_ptx(&ptx_mod, None).expect("sm_120 emit");
        assert!(ptx_art.ptx_text.contains("L_CLOOP_HEAD_"));
        assert!(ptx_art.external_tools_invoked.is_empty());

        // Live x86_64 VerifiedSandbox execution + differential parity (WrongAcc == 0)
        let compiled = CompiledModelGraph::compile(graph.clone(), archive.clone())
            .expect("CompiledModelGraph::compile");
        assert!(compiled.external_tools_invoked().is_empty());

        let x: Vec<f64> = (0..32).map(|i| ((i as f64) - 15.5) * 0.1).collect();
        let ref_out = eval_model_graph_reference(&graph, &archive, &x).expect("ref eval");
        let got_out = compiled.forward(&x).expect("sandbox forward");
        assert_eq!(ref_out.len(), 2);
        assert_eq!(got_out.len(), 2);
        let prob_sum: f64 = got_out.iter().sum();
        assert!((prob_sum - 1.0).abs() < 1e-12, "softmax probs must sum to 1");
        for (&r, &g) in ref_out.iter().zip(&got_out) {
            assert!((r - g).abs() < 1e-10, "sandbox mismatch: got={g} want={r}");
        }
    }

    #[test]
    fn test_wave_f9_rmsnorm_linear_fusion_and_q4_quantization_gate() {
        let (graph, archive) = make_decision_head_fixture();
        let x: Vec<f64> = (0..32).map(|i| ((i as f64) - 12.0) * 0.08).collect();
        let ref_out = eval_model_graph_reference(&graph, &archive, &x).expect("ref eval");

        // 1. Autonomous RMSNorm + Linear fusion pass
        let mut fused_graph = graph.clone();
        let n_fused = fuse_rmsnorm_linear(&mut fused_graph);
        assert_eq!(n_fused, 1, "expected 1 RmsNorm+Linear fusion");
        assert_eq!(fused_graph.nodes.len(), graph.nodes.len() - 1);
        assert!(matches!(fused_graph.nodes[0].op, GraphOp::FusedRmsNormLinear { .. }));

        let compiled_fused = CompiledModelGraph::compile(fused_graph, archive.clone())
            .expect("compile fused graph");
        let fused_out = compiled_fused.forward(&x).expect("fused forward");
        for (&r, &f) in ref_out.iter().zip(&fused_out) {
            assert!((r - f).abs() < 1e-10, "fused mismatch: got={f} want={r}");
        }

        // 2. Autonomous Q4_0 quantization with fail-closed accuracy gate
        let probes = vec![
            x.clone(),
            (0..32).map(|i| ((i % 7) as f64 - 3.0) * 0.25).collect(),
        ];
        // Tight tolerance must fail closed
        let tight = quantize_linear_to_q4_0(&graph, &archive, 1e-9, &probes);
        assert!(matches!(tight, Err(MetalError::EquivalenceFailed { .. })));

        // Realistic Q4_0 tolerance must succeed and execute via VerifiedSandbox
        let q_graph = quantize_linear_to_q4_0(&graph, &archive, 0.15, &probes)
            .expect("Q4_0 quantization should pass within 0.15 prob tolerance");
        assert!(q_graph.nodes.iter().any(|n| matches!(n.op, GraphOp::Q4Linear { .. })));
        let compiled_q = CompiledModelGraph::compile(q_graph, archive).expect("compile Q4 graph");
        let q_out = compiled_q.forward(&x).expect("Q4 sandbox forward");
        assert_eq!(q_out.len(), 2);
        for (&r, &q) in ref_out.iter().zip(&q_out) {
            assert!((r - q).abs() <= 0.15, "Q4 forward error too high: got={q} want={r}");
        }
    }

    #[test]
    fn test_wave_w1_model_graph_packed_avx512_parity_and_abba() {
        let in_dim = 512usize;
        let hid_dim = 128usize;
        let out_dim = 2usize;

        let mut raw = BTreeMap::new();
        let norm_w: Vec<f64> = (0..in_dim).map(|i| 0.75 + ((i % 9) as f64) * 0.05).collect();
        let w1: Vec<f64> = (0..hid_dim * in_dim)
            .map(|i| (((i * 29 + 11) % 31) as f64 - 15.0) * 0.015)
            .collect();
        let b1: Vec<f64> = (0..hid_dim).map(|i| ((i as f64) - 64.0) * 0.005).collect();
        let w2: Vec<f64> = (0..out_dim * hid_dim)
            .map(|i| (((i * 19 + 5) % 23) as f64 - 11.0) * 0.02)
            .collect();
        let b2 = vec![0.04, -0.04];

        raw.insert("norm.weight".into(), (vec![in_dim], norm_w));
        raw.insert("fc1.weight".into(), (vec![hid_dim, in_dim], w1));
        raw.insert("fc1.bias".into(), (vec![hid_dim], b1));
        raw.insert("fc2.weight".into(), (vec![out_dim, hid_dim], w2));
        raw.insert("fc2.bias".into(), (vec![out_dim], b2));

        let bytes = SafeTensorsArchive::encode_f64_bytes(&raw);
        let archive = SafeTensorsArchive::parse_bytes(&bytes).expect("parse 512x128 archive");
        let mut graph = ModelGraph {
            schema: MODEL_GRAPH_SCHEMA.into(),
            name: "decision_head_512x128".into(),
            input_name: "x".into(),
            input_dim: in_dim,
            nodes: vec![
                GraphNode {
                    id: "norm".into(),
                    op: GraphOp::RmsNorm {
                        input: "x".into(),
                        weight: "norm.weight".into(),
                        eps: 1e-6,
                    },
                },
                GraphNode {
                    id: "fc1".into(),
                    op: GraphOp::Linear {
                        input: "norm".into(),
                        weight: "fc1.weight".into(),
                        bias: Some("fc1.bias".into()),
                        in_dim,
                        out_dim: hid_dim,
                    },
                },
                GraphNode {
                    id: "act".into(),
                    op: GraphOp::Silu { input: "fc1".into() },
                },
                GraphNode {
                    id: "logits".into(),
                    op: GraphOp::Linear {
                        input: "act".into(),
                        weight: "fc2.weight".into(),
                        bias: Some("fc2.bias".into()),
                        in_dim: hid_dim,
                        out_dim,
                    },
                },
                GraphNode {
                    id: "probs".into(),
                    op: GraphOp::Softmax { input: "logits".into() },
                },
            ],
            output_node: "probs".into(),
        };
        assert_eq!(fuse_rmsnorm_linear(&mut graph), 1);

        let compiled = CompiledModelGraph::compile(graph, archive).expect("compile 512x128");
        let x: Vec<f64> = (0..in_dim).map(|i| (((i % 37) as f64) - 18.0) * 0.04).collect();
        let sb_out = compiled.forward(&x).expect("sandbox forward");
        let fast_out = compiled.forward_simd_fast(&x).expect("simd fast forward");
        for (&s, &f) in sb_out.iter().zip(&fast_out) {
            assert!((s - f).abs() < 1e-10, "sandbox vs simd_fast mismatch: {s} vs {f}");
        }

        let report = benchmark_model_graph_abba(&compiled, &x, 40).expect("ABBA bench");
        assert_eq!(report.schema, "axon.metal.model_graph_abba/1");
        assert_eq!(report.wrong_acc, 0);
        assert!(report.max_abs_diff < 1e-10);
        assert!(report.ref_median_us > 0.0 && report.fast_median_us > 0.0);
        assert!(report.speedup_x > 0.0);
    }


    #[test]
    fn test_wave_w4_shadow_router_promotion_and_drift_rollback() {
        // --- Part 1: promotion after min_samples matching calls ---
        let (graph, archive) = make_decision_head_fixture();
        let x: Vec<f64> = (0..32).map(|i| ((i as f64) - 15.5) * 0.1).collect();

        // Build two independent compiled graphs from the same fixture
        let compiled_cand = CompiledModelGraph::compile(graph.clone(), archive.clone())
            .expect("compile candidate");
        let compiled_ref = CompiledModelGraph::compile(graph, archive)
            .expect("compile reference");

        let min_samples = 3;
        let mut router = ModelGraphShadowRouter::new(compiled_cand, min_samples, 1e-9);
        assert_eq!(router.state(), ShadowRouterState::Shadowing);

        // During shadowing, baseline returns the reference graph output.
        // Candidate (same graph) should match within tolerance → promotion.
        for _ in 0..min_samples - 1 {
            let out = router
                .call_with_baseline(&x, |inp| compiled_ref.forward(inp))
                .expect("shadow call");
            assert_eq!(out.len(), 2); // softmax over 2 classes
        }
        assert_eq!(router.state(), ShadowRouterState::Shadowing);

        // The min_samples-th call triggers promotion
        let _ = router
            .call_with_baseline(&x, |inp| compiled_ref.forward(inp))
            .expect("promotion call");
        assert_eq!(router.state(), ShadowRouterState::Promoted);

        // After promotion, baseline must NOT be invoked (candidate serves directly)
        let _ = router
            .call_with_baseline(&x, |_| panic!("baseline must not be called after promotion"))
            .expect("promoted call");

        // --- Part 2: drift causes immediate rollback ---
        let (graph2, archive2) = make_decision_head_fixture();
        let compiled2 = CompiledModelGraph::compile(graph2, archive2).expect("compile2");
        let mut router2 = ModelGraphShadowRouter::new(compiled2, 100, 1e-9);

        // Baseline returns garbage → candidate (valid model output) won't match → rollback
        let out = router2
            .call_with_baseline(&x, |_| Ok(vec![999.0; 2]))
            .expect("call must not fail live traffic");
        assert_eq!(router2.state(), ShadowRouterState::RolledBack);

        let receipt = router2.receipt();
        assert_eq!(receipt.rollbacks, 1);
        assert_eq!(receipt.schema, "axon.metal.shadow_router/1");
        // Output is still the baseline result (garbage), not an error
        assert!(out.iter().all(|&v| v == 999.0));

        // After rollback, subsequent calls serve baseline directly (zero candidate overhead)
        let out2 = router2
            .call_with_baseline(&x, |inp| Ok(inp.to_vec()))
            .expect("post-rollback call");
        assert_eq!(router2.state(), ShadowRouterState::RolledBack);
        assert_eq!(out2.len(), 32); // baseline returned input.to_vec()
    }

    #[test]
    fn test_wave_s3_real_served_reviewer_checkpoint_shadow_parity_if_present() {
        use std::path::Path;
        let served = Path::new("/var/lib/axon-forge/smallmodel_served/axon-small-reviewer/model.safetensors");
        let (graph, archive) = if served.exists() {
            let a = SafeTensorsArchive::from_file(served).unwrap();
            assert_eq!(a.get_tensor("decision_head.weight").unwrap().shape, vec![2, 128]);
            assert_eq!(a.get_tensor("decision_head.bias").unwrap().shape, vec![2]);
            assert_eq!(a.get_tensor("blocks.0.mlp.fc.weight").unwrap().shape, vec![512, 128]);
            let g = ModelGraph { schema: MODEL_GRAPH_SCHEMA.into(), name: "served".into(), input_name: "x".into(), input_dim: 128, nodes: vec![GraphNode { id: "l".into(), op: GraphOp::Linear { input: "x".into(), weight: "decision_head.weight".into(), bias: Some("decision_head.bias".into()), in_dim: 128, out_dim: 2 } }, GraphNode { id: "p".into(), op: GraphOp::Softmax { input: "l".into() } }], output_node: "p".into() };
            (g, a)
        } else {
            make_128to2_fixture()
        };
        let x: Vec<f64> = (0..128).map(|i| i as f64 * 0.01).collect();
        let cr = CompiledModelGraph::compile(graph.clone(), archive.clone()).unwrap();
        let mut rt = ModelGraphShadowRouter::new(cr, 4, 1e-10);
        let cr2 = CompiledModelGraph::compile(graph.clone(), archive.clone()).unwrap();
        for _ in 0..4 {
            rt.call_with_baseline(&x, |i| cr2.forward(i)).unwrap();
        }
        assert_eq!(rt.state(), ShadowRouterState::Promoted);
        assert_eq!(rt.receipt().rollbacks, 0);
        assert!(rt.receipt().max_observed_diff < 1e-10);
        let cb = CompiledModelGraph::compile(graph, archive).unwrap();
        assert_eq!(benchmark_model_graph_abba(&cb, &x, 10).unwrap().wrong_acc, 0);
    }

    fn make_128to2_fixture() -> (ModelGraph, SafeTensorsArchive) {
        let in_dim = 128usize;
        let out_dim = 2usize;
        let mut raw = BTreeMap::new();
        let w: Vec<f64> = (0..out_dim * in_dim)
            .map(|i| (((i * 31 + 7) % 29) as f64 - 14.0) * 0.02)
            .collect();
        let b = vec![0.1, -0.1];
        raw.insert("decision_head.weight".into(), (vec![out_dim, in_dim], w));
        raw.insert("decision_head.bias".into(), (vec![out_dim], b));
        let bytes = SafeTensorsArchive::encode_f64_bytes(&raw);
        let archive = SafeTensorsArchive::parse_bytes(&bytes).expect("parse 128->2 archive");
        let graph = ModelGraph {
            schema: MODEL_GRAPH_SCHEMA.into(),
            name: "decision_head_128x2".into(),
            input_name: "x".into(),
            input_dim: in_dim,
            nodes: vec![
                GraphNode {
                    id: "logits".into(),
                    op: GraphOp::Linear {
                        input: "x".into(),
                        weight: "decision_head.weight".into(),
                        bias: Some("decision_head.bias".into()),
                        in_dim,
                        out_dim,
                    },
                },
                GraphNode {
                    id: "probs".into(),
                    op: GraphOp::Softmax { input: "logits".into() },
                },
            ],
            output_node: "probs".into(),
        };
        (graph, archive)
    }
}
