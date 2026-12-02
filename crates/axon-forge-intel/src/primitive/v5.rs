//! Forge Primitives v5 — Whole-Graph Superoptimizer, SIMD/CUDA Hardware-Native
//! Kernel Synthesis, Calibrated Neuro-Symbolic Surrogates, and Zero-Trust
//! Federated Skill Exchange Bundles.
//!
//! Strictly zero-authority (`I031`, `is_admission: false`).

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::contracts::{Contract, ForgePrimitiveManifest};
use crate::error::{ForgeError, Result};
use crate::primitive::compile::{synthesize_wasm_primitive, SynthesisSpec, SynthesizedPrimitive};
use crate::primitive::v4::prove_symbolic_equivalence;
use crate::primitive::wasm::{WasmModule, WasmPluginPrimitive, DEFAULT_WASM_MAX_MEMORY_BYTES, DEFAULT_WASM_MAX_STEPS};
use crate::primitive::witness::{verify_witness, ProofWitness};

const OP_SUPEROPT: &str = "primitive.superopt_v5";
const OP_SIMD: &str = "primitive.simd_cuda_v5";
const OP_BUNDLE: &str = "primitive.federated_bundle_v5";

// ── 1. Whole-Graph Superoptimizer (Algebraic Fusion + Dead-Node Elimination) ─

/// One algebraic node in a composable graph submitted to [`superoptimize_skill_graph`].
#[derive(Debug, Clone)]
pub struct AlgebraicNode {
    pub node_id: String,
    pub expr: String,
}

/// Fused optimal single-primitive result of [`superoptimize_skill_graph`].
#[derive(Debug, Clone)]
pub struct SuperoptimizedGraph {
    pub original_node_count: usize,
    pub eliminated_dead_nodes: Vec<String>,
    pub fused_expression: String,
    pub symbolic_proof: ProofWitness,
    pub compiled_wasm: SynthesizedPrimitive,
}

impl SuperoptimizedGraph {
    pub fn to_value(&self) -> Value {
        json!({
            "schema": "forge.intel.superoptimized-graph/5",
            "is_admission": false,
            "original_node_count": self.original_node_count,
            "fused_node_count": 1,
            "eliminated_dead_nodes": self.eliminated_dead_nodes,
            "fused_expression": self.fused_expression,
            "symbolic_proof": self.symbolic_proof.to_value(),
            "compiled_wasm": self.compiled_wasm.summary_value(),
        })
    }
}

fn replace_ident_whole(src: &str, ident: &str, replacement: &str) -> String {
    let mut out = String::with_capacity(src.len() + replacement.len());
    let bytes = src.as_bytes();
    let ilen = ident.len();
    let mut i = 0;
    while i < bytes.len() {
        if src[i..].starts_with(ident) {
            let left_ok = i == 0 || (!bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_');
            let right_ok = i + ilen == bytes.len()
                || (!bytes[i + ilen].is_ascii_alphanumeric() && bytes[i + ilen] != b'_');
            if left_ok && right_ok {
                out.push('(');
                out.push_str(replacement);
                out.push(')');
                i += ilen;
                continue;
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

/// Expand `x^k` monomial notation produced by symbolic normalizer into explicit
/// `x * x * ...` products accepted by the WASM expression compiler.
fn expand_powers_for_wasm(canon: &str) -> String {
    let mut out = String::with_capacity(canon.len() * 2);
    let chars: Vec<char> = canon.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_alphabetic() || chars[i] == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let var: String = chars[start..i].iter().collect();
            if i < chars.len() && chars[i] == '^' {
                i += 1;
                let dstart = i;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                let exp: usize = chars[dstart..i]
                    .iter()
                    .collect::<String>()
                    .parse()
                    .unwrap_or(1);
                for k in 0..exp {
                    if k > 0 {
                        out.push('*');
                    }
                    out.push_str(&var);
                }
            } else {
                out.push_str(&var);
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

/// Fuse an entire multi-node algebraic `SkillGraph` into ONE minimal canonical
/// expression, eliminate dead nodes, prove unbounded equivalence (`∀x ∈ ℤ^d`),
/// and compile the fused result into a single fuzz-verified `.wasm` primitive!
pub fn superoptimize_skill_graph(
    id: &str,
    revision: &str,
    params: Vec<String>,
    nodes: &[AlgebraicNode],
    output_node_id: &str,
    test_cases: Vec<(Vec<i64>, i64)>,
) -> Result<SuperoptimizedGraph> {
    if nodes.is_empty() {
        return Err(ForgeError::refused(OP_SUPEROPT, "nodes", "must be non-empty"));
    }
    let mut expanded: BTreeMap<String, String> = BTreeMap::new();
    let mut referenced_by_output: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for n in nodes {
        let mut cur = n.expr.clone();
        let mut deps = Vec::new();
        for (prev_id, prev_expr) in &expanded {
            let replaced = replace_ident_whole(&cur, prev_id, prev_expr);
            if replaced != cur {
                deps.push(prev_id.clone());
                cur = replaced;
            }
        }
        referenced_by_output.insert(n.node_id.clone(), deps);
        expanded.insert(n.node_id.clone(), cur);
    }

    let raw_inlined = expanded
        .get(output_node_id)
        .ok_or_else(|| ForgeError::refused(OP_SUPEROPT, "output_node_id", "output node not found"))?
        .clone();

    // Reachability DFS from `output_node_id` to report eliminated dead nodes.
    let mut live = std::collections::BTreeSet::new();
    let mut stack = vec![output_node_id.to_string()];
    while let Some(cur) = stack.pop() {
        if live.insert(cur.clone()) {
            if let Some(deps) = referenced_by_output.get(&cur) {
                for d in deps {
                    stack.push(d.clone());
                }
            }
        }
    }
    let eliminated_dead_nodes: Vec<String> = nodes
        .iter()
        .filter(|n| !live.contains(&n.node_id))
        .map(|n| n.node_id.clone())
        .collect();

    // Normalize symbolically via `prove_symbolic_equivalence` (self-identity yields canonical normal form!).
    let cap = format!("{id}@{revision}");
    let norm_proof = prove_symbolic_equivalence(&cap, &raw_inlined, &raw_inlined)?;
    let canon_nf = norm_proof.certificate["canonical_normal_form"]
        .as_str()
        .unwrap_or(&raw_inlined)
        .to_string();
    let fused_wasm_expr = expand_powers_for_wasm(&canon_nf);

    // Independent unbounded proof: `fused_wasm_expr == raw_inlined` for all x in Z^d!
    let symbolic_proof = prove_symbolic_equivalence(&cap, &raw_inlined, &fused_wasm_expr)?;
    if !verify_witness(&symbolic_proof) {
        return Err(ForgeError::refused(
            OP_SUPEROPT,
            "proof",
            "symbolic proof failed self-verification",
        ));
    }

    let compiled_wasm = synthesize_wasm_primitive(&SynthesisSpec {
        id: id.to_string(),
        revision: revision.to_string(),
        params,
        expression: fused_wasm_expr.clone(),
        test_cases,
        fuzz_count: 24,
        fuzz_seed: 5555,
    })?;

    Ok(SuperoptimizedGraph {
        original_node_count: nodes.len(),
        eliminated_dead_nodes,
        fused_expression: fused_wasm_expr,
        symbolic_proof,
        compiled_wasm,
    })
}

// ── 2. SIMD & CUDA Hardware-Native Batched Kernel Synthesis ─────────────────

/// Result of synthesizing a batched vectorized SIMD native binary + CUDA `.cu` kernel.
#[derive(Debug, Clone)]
pub struct HardwareKernelArtifact {
    pub kernel_name: String,
    pub c_simd_path: String,
    pub simd_binary_path: Option<String>,
    pub simd_binary_digest: Option<String>,
    pub cuda_cu_path: String,
    pub cuda_source_digest: String,
    pub batch_verified_len: usize,
}

impl HardwareKernelArtifact {
    pub fn to_value(&self) -> Value {
        json!({
            "schema": "forge.intel.hardware-kernel/5",
            "is_admission": false,
            "kernel_name": self.kernel_name,
            "c_simd_path": self.c_simd_path,
            "simd_binary_path": self.simd_binary_path,
            "simd_binary_digest": self.simd_binary_digest,
            "cuda_cu_path": self.cuda_cu_path,
            "cuda_source_digest": self.cuda_source_digest,
            "batch_verified_len": self.batch_verified_len,
        })
    }
}

/// Emit BOTH a vectorized C99 SIMD batch kernel (compiled with `cc -O3 -ftree-vectorize`
/// and bit-verified against exact Rust reference) AND a CUDA `__global__` `.cu` kernel
/// for `clamp(slope * x + bias, lo, hi)`.
pub fn emit_simd_and_cuda_batch_kernel(
    kernel_name: &str,
    slope: i64,
    bias: i64,
    lo: i64,
    hi: i64,
    verify_batch: &[i64],
    out_dir: &Path,
) -> Result<HardwareKernelArtifact> {
    if lo > hi {
        return Err(ForgeError::refused(OP_SIMD, "bounds", "lo must be <= hi"));
    }
    std::fs::create_dir_all(out_dir)
        .map_err(|e| ForgeError::Io(format!("create {}: {e}", out_dir.display())))?;

    let c_src = format!(
        r#"#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void batch_clamp_affine(const int64_t * __restrict__ inp, int64_t * __restrict__ out, int n) {{
  for (int i = 0; i < n; ++i) {{
    int64_t v = inp[i] * {slope}LL + {bias}LL;
    if (v < {lo}LL) v = {lo}LL;
    if (v > {hi}LL) v = {hi}LL;
    out[i] = v;
  }}
}}

int main(int argc, char **argv) {{
  int n = argc - 1;
  int64_t *inp = (int64_t*)malloc((size_t)(n > 0 ? n : 1) * sizeof(int64_t));
  int64_t *out = (int64_t*)malloc((size_t)(n > 0 ? n : 1) * sizeof(int64_t));
  for (int i = 0; i < n; ++i) inp[i] = strtoll(argv[i + 1], NULL, 10);
  batch_clamp_affine(inp, out, n);
  for (int i = 0; i < n; ++i) {{
    if (i > 0) putchar(',');
    printf("%lld", (long long)out[i]);
  }}
  putchar('\n');
  free(inp);
  free(out);
  return 0;
}}
"#
    );

    let cuda_src = format!(
        r#"// Auto-synthesized by Forge Primitives v5 (deterministic exact i64 GPU reflex).
#include <stdint.h>

extern "C" __global__ void {kernel_name}(const int64_t* __restrict__ inp, int64_t* __restrict__ out, int n) {{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {{
        int64_t v = inp[idx] * {slope}LL + {bias}LL;
        v = v < {lo}LL ? {lo}LL : (v > {hi}LL ? {hi}LL : v);
        out[idx] = v;
    }}
}}
"#
    );

    let c_path = out_dir.join(format!("{kernel_name}_simd.c"));
    let cu_path = out_dir.join(format!("{kernel_name}.cu"));
    std::fs::write(&c_path, &c_src).map_err(|e| ForgeError::Io(format!("write c: {e}")))?;
    std::fs::write(&cu_path, &cuda_src).map_err(|e| ForgeError::Io(format!("write cu: {e}")))?;
    let cuda_digest = format!("sha256:{:x}", Sha256::digest(cuda_src.as_bytes()));

    let bin_path = out_dir.join(format!("{kernel_name}_simd"));
    let cc_out = Command::new("cc")
        .args(["-O3", "-ftree-vectorize", "-std=c99", "-o"])
        .arg(&bin_path)
        .arg(&c_path)
        .output();

    let mut simd_binary_path = None;
    let mut simd_binary_digest = None;
    let mut verified_len = 0usize;

    if let Ok(res) = cc_out {
        if res.status.success() && bin_path.is_file() {
            let bytes = std::fs::read(&bin_path)
                .map_err(|e| ForgeError::Io(format!("read simd bin: {e}")))?;
            simd_binary_digest = Some(format!("sha256:{:x}", Sha256::digest(&bytes)));
            simd_binary_path = Some(bin_path.display().to_string());

            let mut cmd = Command::new(&bin_path);
            for x in verify_batch {
                cmd.arg(x.to_string());
            }
            let run = cmd
                .output()
                .map_err(|e| ForgeError::Io(format!("run simd bin: {e}")))?;
            if !run.status.success() {
                return Err(ForgeError::refused(OP_SIMD, "simd", "simd batch binary failed"));
            }
            let got_vec: Vec<i64> = String::from_utf8_lossy(&run.stdout)
                .trim()
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| s.parse::<i64>())
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|_| ForgeError::refused(OP_SIMD, "simd", "non-integer batch output"))?;
            let expected: Vec<i64> = verify_batch
                .iter()
                .map(|&x| (x * slope + bias).clamp(lo, hi))
                .collect();
            if got_vec != expected {
                return Err(ForgeError::refused(
                    OP_SIMD,
                    "equivalence",
                    format!("SIMD mismatch: got {got_vec:?} != {expected:?}"),
                ));
            }
            verified_len = verify_batch.len();
        }
    }

    Ok(HardwareKernelArtifact {
        kernel_name: kernel_name.to_string(),
        c_simd_path: c_path.display().to_string(),
        simd_binary_path,
        simd_binary_digest,
        cuda_cu_path: cu_path.display().to_string(),
        cuda_source_digest: cuda_digest,
        batch_verified_len: verified_len,
    })
}

// ── 3. Calibrated Neuro-Symbolic Surrogate Primitive ────────────────────────

/// Execution result of a [`CalibratedSurrogate`] with automatic exact fallback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SurrogateOutcome {
    pub value: i64,
    pub used_exact_fallback: bool,
    pub confidence_bps: u64,
}

/// Pairs a fast approximate surrogate `(input -> (pred, confidence_bps))` with an
/// exact reference oracle: accepts the fast surrogate ONLY when
/// `confidence_bps >= min_confidence_bps`, otherwise automatically invokes the
/// exact oracle so `WrongAcc` stays strictly bounded.
pub struct CalibratedSurrogate<S, E> {
    pub min_confidence_bps: u64,
    pub surrogate: S,
    pub exact: E,
}

impl<S, E> CalibratedSurrogate<S, E>
where
    S: Fn(&[i64]) -> (i64, u64),
    E: Fn(&[i64]) -> i64,
{
    pub fn evaluate(&self, input: &[i64]) -> SurrogateOutcome {
        let (pred, conf_bps) = (self.surrogate)(input);
        if conf_bps >= self.min_confidence_bps {
            SurrogateOutcome {
                value: pred,
                used_exact_fallback: false,
                confidence_bps: conf_bps,
            }
        } else {
            SurrogateOutcome {
                value: (self.exact)(input),
                used_exact_fallback: true,
                confidence_bps: 10_000,
            }
        }
    }
}

// ── 4. Zero-Trust Federated Skill Exchange Bundle ───────────────────────────

/// Portable, content-addressed, proof-carrying Forge Primitive skill bundle
/// verifiable by any peer node with zero trust.
#[derive(Debug, Clone)]
pub struct FederatedSkillBundle {
    pub origin_node_id: String,
    pub manifest: ForgePrimitiveManifest,
    pub wasm_bytes: Vec<u8>,
    pub proof_witness: ProofWitness,
    pub perf_speedup_ppm: Option<u64>,
    pub bundle_digest: String,
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn hex_decode(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let b = s.as_bytes();
    for i in (0..b.len()).step_by(2) {
        let hi = (b[i] as char).to_digit(16)?;
        let lo = (b[i + 1] as char).to_digit(16)?;
        out.push(((hi << 4) | lo) as u8);
    }
    Some(out)
}

fn compute_bundle_digest(
    origin_node_id: &str,
    manifest: &ForgePrimitiveManifest,
    wasm_hex: &str,
    proof: &ProofWitness,
    perf_speedup_ppm: Option<u64>,
) -> Result<String> {
    let env = json!({
        "origin_node_id": origin_node_id,
        "manifest": manifest.to_value(),
        "wasm_hex": wasm_hex,
        "proof_witness": proof.to_value(),
        "perf_speedup_ppm": perf_speedup_ppm,
    });
    let bytes = axon_canonical::canonical_bytes(&env)?;
    Ok(format!("sha256:{:x}", Sha256::digest(&bytes)))
}

impl FederatedSkillBundle {
    pub fn build(
        origin_node_id: impl Into<String>,
        manifest: ForgePrimitiveManifest,
        wasm_bytes: Vec<u8>,
        proof_witness: ProofWitness,
        perf_speedup_ppm: Option<u64>,
    ) -> Result<Self> {
        let origin_node_id = origin_node_id.into();
        let wasm_hex = hex_encode(&wasm_bytes);
        let bundle_digest = compute_bundle_digest(
            &origin_node_id,
            &manifest,
            &wasm_hex,
            &proof_witness,
            perf_speedup_ppm,
        )?;
        Ok(Self {
            origin_node_id,
            manifest,
            wasm_bytes,
            proof_witness,
            perf_speedup_ppm,
            bundle_digest,
        })
    }

    pub fn to_value(&self) -> Value {
        json!({
            "schema": "forge.intel.federated-skill-bundle/5",
            "is_admission": false,
            "origin_node_id": self.origin_node_id,
            "capability": self.manifest.capability_revision().to_string(),
            "manifest": self.manifest.to_value(),
            "wasm_hex": hex_encode(&self.wasm_bytes),
            "proof_witness": self.proof_witness.to_value(),
            "perf_speedup_ppm": self.perf_speedup_ppm,
            "bundle_digest": self.bundle_digest,
        })
    }

    pub fn from_value(v: &Value) -> Result<Self> {
        let m = v
            .as_object()
            .ok_or_else(|| ForgeError::refused(OP_BUNDLE, "$", "expected JSON object"))?;
        let origin_node_id = m
            .get("origin_node_id")
            .and_then(Value::as_str)
            .ok_or_else(|| ForgeError::refused(OP_BUNDLE, "origin_node_id", "missing"))?
            .to_string();
        let manifest = ForgePrimitiveManifest::from_value(
            m.get("manifest")
                .ok_or_else(|| ForgeError::refused(OP_BUNDLE, "manifest", "missing"))?,
        )?;
        let wasm_hex = m
            .get("wasm_hex")
            .and_then(Value::as_str)
            .ok_or_else(|| ForgeError::refused(OP_BUNDLE, "wasm_hex", "missing"))?;
        let wasm_bytes = hex_decode(wasm_hex)
            .ok_or_else(|| ForgeError::refused(OP_BUNDLE, "wasm_hex", "invalid hex"))?;
        let pw = m
            .get("proof_witness")
            .and_then(Value::as_object)
            .ok_or_else(|| ForgeError::refused(OP_BUNDLE, "proof_witness", "missing"))?;
        let proof_witness = ProofWitness {
            kind: pw
                .get("kind")
                .and_then(Value::as_str)
                .ok_or_else(|| ForgeError::refused(OP_BUNDLE, "proof_witness.kind", "missing"))?
                .to_string(),
            capability: pw
                .get("capability")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    ForgeError::refused(OP_BUNDLE, "proof_witness.capability", "missing")
                })?
                .to_string(),
            digest: pw
                .get("digest")
                .and_then(Value::as_str)
                .ok_or_else(|| ForgeError::refused(OP_BUNDLE, "proof_witness.digest", "missing"))?
                .to_string(),
            certificate: pw
                .get("certificate")
                .cloned()
                .ok_or_else(|| {
                    ForgeError::refused(OP_BUNDLE, "proof_witness.certificate", "missing")
                })?,
        };
        let perf_speedup_ppm = m.get("perf_speedup_ppm").and_then(Value::as_u64);
        let bundle_digest = m
            .get("bundle_digest")
            .and_then(Value::as_str)
            .ok_or_else(|| ForgeError::refused(OP_BUNDLE, "bundle_digest", "missing"))?
            .to_string();
        Ok(Self {
            origin_node_id,
            manifest,
            wasm_bytes,
            proof_witness,
            perf_speedup_ppm,
            bundle_digest,
        })
    }
}

/// Cryptographically verify a [`FederatedSkillBundle`] with ZERO trust in `origin_node_id`:
/// checks `bundle_digest`, `manifest.check()`, WASM binary validity + `artifact_digest` pin,
/// `WasmPluginPrimitive::load`, AND `verify_witness(&bundle.proof_witness)`.
pub fn verify_federated_bundle(bundle: &FederatedSkillBundle) -> Result<Value> {
    let wasm_hex = hex_encode(&bundle.wasm_bytes);
    let expected = compute_bundle_digest(
        &bundle.origin_node_id,
        &bundle.manifest,
        &wasm_hex,
        &bundle.proof_witness,
        bundle.perf_speedup_ppm,
    )?;
    if bundle.bundle_digest != expected {
        return Err(ForgeError::refused(
            OP_BUNDLE,
            "bundle_digest",
            format!("bundle tampered: expected {expected}, got {}", bundle.bundle_digest),
        ));
    }
    bundle.manifest.check()?;
    let _module = WasmModule::parse(&bundle.wasm_bytes)
        .map_err(|e| ForgeError::refused(OP_BUNDLE, "wasm_bytes", e))?;
    let _plugin = WasmPluginPrimitive::load(
        bundle.manifest.clone(),
        &bundle.wasm_bytes,
        DEFAULT_WASM_MAX_STEPS,
        DEFAULT_WASM_MAX_MEMORY_BYTES,
    )?;
    if !verify_witness(&bundle.proof_witness) {
        return Err(ForgeError::refused(
            OP_BUNDLE,
            "proof_witness",
            "federated skill bundle failed independent proof witness verification",
        ));
    }
    Ok(json!({
        "schema": "forge.intel.federated-bundle-verdict/5",
        "verified": true,
        "is_admission": false,
        "origin_node_id": bundle.origin_node_id,
        "capability": bundle.manifest.capability_revision().to_string(),
        "bundle_digest": bundle.bundle_digest,
        "proof_kind": bundle.proof_witness.kind,
    }))
}
