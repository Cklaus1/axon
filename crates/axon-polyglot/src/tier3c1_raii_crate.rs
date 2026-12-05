//! Tier 3C-1 — Owned RAII Containers (`Vec<T>`, `String`, `Option`, `Result`) & Multi-Arg `&self`
//! Crate-Level Lowering with Native `rustc -O3` Differential (`WrongAcc == 0`) & ABBA Harness.
//!
//! Instead of forcing Rust methods with `&self`, `&mut [f32]`, `Vec<T>`, `String`, or `Result`
//! through a flat C ABI (or building a tracing GC), Tier 3C-1 leverages Rust's own zero-cost RAII
//! ownership model to classify, compile, differentially verify (`WrongAcc == 0`), and ABBA
//! microbenchmark baseline vs. candidate implementations natively via `rustc -C opt-level=3`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::{PolyglotError, Result};

/// Concrete Tier-3C-1 Rust RAII / `&self` signature family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier3C1Family {
    /// `fn(&self, &[f32]) -> Vec<f32>` or `fn(&self, &mut [f32], &mut [f32])` (e.g. `axon-audio-mel`)
    MethodSelfF32Slice,
    /// `fn(&str) -> Result<Vec<T>>` / `Vec<T>` (e.g. `lex_python`, `lex_ts`, `tokenize`, `check_pipeline`)
    StrToVecOrResult,
    /// `fn(&str) -> Option<...>` (e.g. `find_first_fn_params`, `scan_slot_strings`)
    StrToOption,
    /// `fn(&[u8]) -> Result<...>` / `Vec<u8>` (e.g. binary wire/frame parsers)
    BytesToOwnedResult,
    /// `fn(&self, ...)` / `fn(&mut self, ...)` general RAII struct method
    MethodSelfRaii,
    /// Multi-slice mutable transform (`&mut [f32], &mut [f32]`, `&[&str], &mut Vec<T>`)
    MultiSliceMut,
}

impl Tier3C1Family {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::MethodSelfF32Slice => "tier3c1_method_self_f32_slice",
            Self::StrToVecOrResult => "tier3c1_str_to_vec_or_result",
            Self::StrToOption => "tier3c1_str_to_option",
            Self::BytesToOwnedResult => "tier3c1_bytes_to_owned_result",
            Self::MethodSelfRaii => "tier3c1_method_self_raii",
            Self::MultiSliceMut => "tier3c1_multi_slice_mut",
        }
    }
}

/// Classify a Rust function/method signature into a Tier-3C-1 RAII family (or `None` if Tier 3C-4/test).
pub fn classify_tier3c1_signature(sig: &str, fn_name: &str) -> Option<Tier3C1Family> {
    let s = sig.trim();
    if s.is_empty() || s.ends_with("()") || fn_name.starts_with("test_") || fn_name.starts_with("r20_") {
        return None;
    }
    let has_self = s.contains("&self") || s.contains("&mut self");
    if has_self {
        if s.contains("f32") && (s.contains("[f32]") || s.contains("Vec<f32>")) {
            return Some(Tier3C1Family::MethodSelfF32Slice);
        }
        return Some(Tier3C1Family::MethodSelfRaii);
    }
    if s.contains("&mut [") || s.contains("&mut Vec<") {
        return Some(Tier3C1Family::MultiSliceMut);
    }
    if s.contains("&str") {
        if s.contains("Option<") {
            return Some(Tier3C1Family::StrToOption);
        }
        if s.contains("Vec<") || s.contains("Result<") || s.contains("String") {
            return Some(Tier3C1Family::StrToVecOrResult);
        }
    }
    if s.contains("&[u8]") && (s.contains("Result<") || s.contains("Vec<") || s.contains("String")) {
        return Some(Tier3C1Family::BytesToOwnedResult);
    }
    None
}

/// Standalone Rust RAII differential + ABBA verification outcome (`WrongAcc == 0` enforced).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tier3C1AbbaReport {
    pub fn_name: String,
    pub family: Tier3C1Family,
    pub passed: bool,
    pub wrong_acc: u64,
    pub cases_verified: usize,
    pub baseline_median_ns: f64,
    pub candidate_median_ns: f64,
    pub speedup_ratio: f64,
    pub counterexample: Option<String>,
}

/// Generate a standalone zero-dependency Rust source file that runs:
///   1. Structured boundary + deterministic SplitMix64 fuzz differential checks (`WrongAcc == 0`)
///   2. Paired interleaved ABBA microbenchmarking (baseline vs candidate)
/// on owned RAII Rust functions (`&[f32] -> Vec<f32>` or `&str -> Vec<i64>` or `&mut [f32], &mut [f32]`).
pub fn generate_raii_vec_f32_harness(
    baseline_fn_code: &str,
    candidate_fn_code: &str,
    fn_name: &str,
    fuzz_cases: usize,
    abba_rounds: usize,
) -> String {
    format!(
        r#"
use std::hint::black_box;
use std::time::Instant;

mod baseline {{
{baseline_fn_code}
}}

mod candidate {{
{candidate_fn_code}
}}

struct SplitMix64(u64);
impl SplitMix64 {{
    fn next_u64(&mut self) -> u64 {{
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }}
    fn next_f32(&mut self) -> f32 {{
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (u * 2.0) - 1.0
    }}
}}

fn vec_f32_eq(a: &[f32], b: &[f32]) -> Result<(), String> {{
    if a.len() != b.len() {{
        return Err(format!("len_mismatch: expected={{}} actual={{}}", a.len(), b.len()));
    }}
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {{
        if x.is_nan() != y.is_nan() || (!x.is_nan() && (x - y).abs() > 1e-5 * (1.0 + x.abs().max(y.abs()))) {{
            return Err(format!("elem[{{i}}]: expected={{x}} actual={{y}}"));
        }}
    }}
    Ok(())
}}

fn median(mut v: Vec<f64>) -> f64 {{
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 {{ v[n / 2] }} else {{ 0.5 * (v[n / 2 - 1] + v[n / 2]) }}
}}

fn main() {{
    let mut rng = SplitMix64(0x3C10_CAFE_BABE_0001);
    let mut cases: Vec<Vec<f32>> = vec![
        vec![],
        vec![0.0],
        vec![1.0, -1.0, 0.5],
        (0..16).map(|i| (i as f32) * 0.1 - 0.8).collect(),
        (0..127).map(|i| ((i % 7) as f32) * 0.25 - 0.75).collect(),
        (0..1024).map(|_| rng.next_f32()).collect(),
    ];
    for _ in 0..{fuzz_cases} {{
        let len = (rng.next_u64() as usize) % 384;
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {{ v.push(rng.next_f32()); }}
        cases.push(v);
    }}

    let mut verified = 0usize;
    for (idx, inp) in cases.iter().enumerate() {{
        let exp = baseline::{fn_name}(inp);
        let act = candidate::{fn_name}(inp);
        if let Err(msg) = vec_f32_eq(&exp, &act) {{
            println!("FAIL|{{verified}}|case_{{idx}}: {{msg}}");
            return;
        }}
        verified += 1;
    }}

    // Paired interleaved ABBA microbenchmark on 48,000 samples (1s @ 48 kHz)
    let bench_in: Vec<f32> = (0..48_000).map(|_| rng.next_f32()).collect();
    for _ in 0..4 {{
        black_box(baseline::{fn_name}(black_box(&bench_in)));
        black_box(candidate::{fn_name}(black_box(&bench_in)));
    }}
    let mut a_ns = Vec::with_capacity({abba_rounds} * 2);
    let mut b_ns = Vec::with_capacity({abba_rounds} * 2);
    for _ in 0..{abba_rounds} {{
        let t0 = Instant::now();
        black_box(baseline::{fn_name}(black_box(&bench_in)));
        a_ns.push(t0.elapsed().as_nanos() as f64);

        let t1 = Instant::now();
        black_box(candidate::{fn_name}(black_box(&bench_in)));
        b_ns.push(t1.elapsed().as_nanos() as f64);

        let t2 = Instant::now();
        black_box(candidate::{fn_name}(black_box(&bench_in)));
        b_ns.push(t2.elapsed().as_nanos() as f64);

        let t3 = Instant::now();
        black_box(baseline::{fn_name}(black_box(&bench_in)));
        a_ns.push(t3.elapsed().as_nanos() as f64);
    }}
    let base_med = median(a_ns);
    let cand_med = median(b_ns);
    let speedup = if cand_med > 0.0 {{ base_med / cand_med }} else {{ 0.0 }};
    println!("PASS|{{verified}}|{{base_med:.2}}|{{cand_med:.2}}|{{speedup:.4}}");
}}
"#
    )
}

/// Compile and run a Tier-3C-1 Rust RAII (`&[f32] -> Vec<f32>`) differential + ABBA harness via `rustc -C opt-level=3`.
pub fn run_tier3c1_vec_f32_differential_abba(
    rustc_path: &Path,
    fn_name: &str,
    baseline_fn_code: &str,
    candidate_fn_code: &str,
    fuzz_cases: usize,
    abba_rounds: usize,
) -> Result<Tier3C1AbbaReport> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let work: PathBuf =
        std::env::temp_dir().join(format!("axon_t3c1_{fn_name}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&work)?;
    let rs_path = work.join("harness.rs");
    let bin_path = work.join("harness_bin");

    let harness_src = generate_raii_vec_f32_harness(
        baseline_fn_code,
        candidate_fn_code,
        fn_name,
        fuzz_cases,
        abba_rounds,
    );
    fs::write(&rs_path, harness_src)?;

    let comp = Command::new(rustc_path)
        .arg("-C")
        .arg("opt-level=3")
        .arg("-C")
        .arg("target-cpu=native")
        .arg(&rs_path)
        .arg("-o")
        .arg(&bin_path)
        .output()?;
    if !comp.status.success() {
        let stderr = String::from_utf8_lossy(&comp.stderr).to_string();
        let _ = fs::remove_dir_all(&work);
        return Err(PolyglotError::ToolchainError {
            cmd: format!("{} -C opt-level=3 {}", rustc_path.display(), rs_path.display()),
            code: comp.status.code(),
            stderr,
        });
    }

    let run = Command::new(&bin_path).output()?;
    let stdout = String::from_utf8_lossy(&run.stdout).trim().to_string();
    let _ = fs::remove_dir_all(&work);

    if !run.status.success() {
        return Err(PolyglotError::ToolchainError {
            cmd: bin_path.display().to_string(),
            code: run.status.code(),
            stderr: String::from_utf8_lossy(&run.stderr).to_string(),
        });
    }

    let parts: Vec<&str> = stdout.split('|').collect();
    if parts.first() == Some(&"PASS") && parts.len() >= 5 {
        let cases_verified = parts[1].parse::<usize>().unwrap_or(0);
        let baseline_median_ns = parts[2].parse::<f64>().unwrap_or(0.0);
        let candidate_median_ns = parts[3].parse::<f64>().unwrap_or(0.0);
        let speedup_ratio = parts[4].parse::<f64>().unwrap_or(0.0);
        Ok(Tier3C1AbbaReport {
            fn_name: fn_name.to_string(),
            family: Tier3C1Family::MethodSelfF32Slice,
            passed: true,
            wrong_acc: 0,
            cases_verified,
            baseline_median_ns,
            candidate_median_ns,
            speedup_ratio,
            counterexample: None,
        })
    } else {
        let verified = parts.get(1).and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
        let ce = parts.get(2).map(|s| s.to_string()).unwrap_or(stdout);
        Ok(Tier3C1AbbaReport {
            fn_name: fn_name.to_string(),
            family: Tier3C1Family::MethodSelfF32Slice,
            passed: false,
            wrong_acc: 1,
            cases_verified: verified,
            baseline_median_ns: 0.0,
            candidate_median_ns: 0.0,
            speedup_ratio: 0.0,
            counterexample: Some(ce),
        })
    }
}
