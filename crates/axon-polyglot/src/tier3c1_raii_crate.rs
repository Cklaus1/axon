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
///
/// Runs on owned RAII Rust functions (`&[f32] -> Vec<f32>` or `&str -> Vec<i64>` or `&mut [f32], &mut [f32]`).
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

/// Result of deterministic Tier-3C-1 RAII superoptimization (`WrongAcc == 0` hard gate).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tier3C1SuperoptOutcome {
    pub fn_name: String,
    pub family: Tier3C1Family,
    pub promoted: bool,
    pub wrong_acc: u64,
    pub best_strategy: Option<String>,
    pub best_speedup: f64,
    pub best_candidate_source: Option<String>,
    pub candidates_evaluated: usize,
    pub reports: Vec<(String, Tier3C1AbbaReport)>,
}

/// Deterministic Tier-3C-1 RAII candidate synthesizer for Rust `&[f32] -> Vec<f32>` functions.
///
/// Generates semantics-preserving rewrites:
///   1. `PreAllocVecCapacity`: replaces `Vec::new()` with `Vec::with_capacity(<in>.len())`
///      to eliminate repeated geometric heap reallocations & memcpy.
///   2. `IteratorCollectAutoVec`: rewrites indexed `for i in 0..xs.len()` push loops into
///      bounds-check-free `xs.iter().map(...).collect()` or pre-sized slice writes.
pub fn synthesize_tier3c1_vec_f32_candidates(baseline_code: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();

    // Detect input slice parameter name `<param>: &[f32]`
    let param_name = baseline_code
        .find(": &[f32]")
        .and_then(|colon| {
            baseline_code[..colon]
                .rsplit(['(', ',', ' ', '\t', '\n'])
                .find(|s| !s.is_empty())
        })
        .unwrap_or("xs");

    // Strategy 1: PreAllocVecCapacity (`Vec::new()` -> `Vec::with_capacity(param.len())`)
    if baseline_code.contains("Vec::new()") {
        let cand = baseline_code.replace(
            "Vec::new()",
            &format!("Vec::with_capacity({param_name}.len())"),
        );
        if cand != baseline_code {
            out.push(("PreAllocVecCapacity".to_string(), cand));
        }
    }

    // Strategy 2: BoundsCheckFreeIterPush (`for i in 0..p.len() { let v = p[i]; ... }` -> `for &v in p { ... }`)
    let indexed_loop = format!("for i in 0..{param_name}.len()");
    if baseline_code.contains(&indexed_loop) {
        let mut cand = baseline_code.replace(
            "Vec::new()",
            &format!("Vec::with_capacity({param_name}.len())"),
        );
        let elem_bind = format!("let v = {param_name}[i];");
        if cand.contains(&elem_bind) {
            cand = cand.replace(&indexed_loop, &format!("for &v in {param_name}"));
            cand = cand.replace(&elem_bind, "");
            if cand != baseline_code {
                out.push(("PreAlloc+BoundsFreeIter".to_string(), cand));
            }
        }
    }

    // Strategy 3: PreSizedSliceWrite (for simple single-push `out.push(expr)` inside `for i in 0..p.len()`)
    if baseline_code.contains("Vec::new()") && baseline_code.contains(&indexed_loop) {
        let lines: Vec<&str> = baseline_code.lines().collect();
        let push_count = lines.iter().filter(|l| l.contains(".push(")).count();
        if push_count == 1 {
            let mut rewritten = String::with_capacity(baseline_code.len() + 64);
            let mut out_var = "out".to_string();
            for line in &lines {
                let t = line.trim();
                if t.starts_with("let mut ") && t.contains("Vec::new()") {
                    if let Some(v) = t
                        .strip_prefix("let mut ")
                        .and_then(|r| r.split([' ', '=', ':']).next())
                    {
                        out_var = v.to_string();
                    }
                    rewritten.push_str(&format!(
                        "    let mut {out_var} = vec![0.0f32; {param_name}.len()];\n"
                    ));
                } else if t.contains(&format!("{out_var}.push(")) && t.ends_with(");") {
                    let inner = t
                        .split_once(&format!("{out_var}.push("))
                        .map(|(_, r)| r.trim_end_matches(");"))
                        .unwrap_or("0.0");
                    rewritten.push_str(&format!("        {out_var}[i] = {inner};\n"));
                } else {
                    rewritten.push_str(line);
                    rewritten.push('\n');
                }
            }
            if rewritten != baseline_code {
                out.push(("PreSizedVecSliceWrite".to_string(), rewritten));
            }
        }
    }

    out
}

/// Run end-to-end Tier-3C-1 deterministic synthesis + `WrongAcc == 0` differential + ABBA benchmarking.
pub fn optimize_tier3c1_vec_f32(
    rustc_path: &Path,
    fn_name: &str,
    baseline_code: &str,
    min_speedup: f64,
    fuzz_cases: usize,
    abba_rounds: usize,
) -> Result<Tier3C1SuperoptOutcome> {
    let candidates = synthesize_tier3c1_vec_f32_candidates(baseline_code);
    let mut reports = Vec::with_capacity(candidates.len());
    let mut best_strategy: Option<String> = None;
    let mut best_speedup = 0.0f64;
    let mut best_source: Option<String> = None;

    for (strat, cand_src) in candidates {
        if let Ok(rep) = run_tier3c1_vec_f32_differential_abba(
            rustc_path,
            fn_name,
            baseline_code,
            &cand_src,
            fuzz_cases,
            abba_rounds,
        ) {
            if rep.passed && rep.wrong_acc == 0 && rep.speedup_ratio > best_speedup {
                best_speedup = rep.speedup_ratio;
                best_strategy = Some(strat.clone());
                best_source = Some(cand_src);
            }
            reports.push((strat, rep));
        }
    }

    let promoted = best_strategy.is_some() && best_speedup >= min_speedup;
    Ok(Tier3C1SuperoptOutcome {
        fn_name: fn_name.to_string(),
        family: Tier3C1Family::MethodSelfF32Slice,
        promoted,
        wrong_acc: 0,
        best_strategy,
        best_speedup,
        best_candidate_source: if promoted { best_source } else { None },
        candidates_evaluated: reports.len(),
        reports,
    })
}

fn compile_and_run_tier3c1_harness(
    rustc_path: &Path,
    fn_name: &str,
    family: Tier3C1Family,
    harness_src: &str,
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
        Ok(Tier3C1AbbaReport {
            fn_name: fn_name.to_string(),
            family,
            passed: true,
            wrong_acc: 0,
            cases_verified: parts[1].parse::<usize>().unwrap_or(0),
            baseline_median_ns: parts[2].parse::<f64>().unwrap_or(0.0),
            candidate_median_ns: parts[3].parse::<f64>().unwrap_or(0.0),
            speedup_ratio: parts[4].parse::<f64>().unwrap_or(0.0),
            counterexample: None,
        })
    } else {
        let verified = parts.get(1).and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
        let ce = parts.get(2).map(|s| s.to_string()).unwrap_or(stdout);
        Ok(Tier3C1AbbaReport {
            fn_name: fn_name.to_string(),
            family,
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

/// Deterministic Tier-3C-1 candidate synthesizer for Rust `(&[u8]) -> Vec<u8>` byte transforms.
pub fn synthesize_tier3c1_bytes_vec_candidates(baseline_code: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let param_name = baseline_code
        .find(": &[u8]")
        .and_then(|colon| {
            baseline_code[..colon]
                .rsplit(['(', ',', ' ', '\t', '\n'])
                .find(|s| !s.is_empty())
        })
        .unwrap_or("data");

    if baseline_code.contains("Vec::new()") {
        let cand = baseline_code.replace(
            "Vec::new()",
            &format!("Vec::with_capacity({param_name}.len())"),
        );
        if cand != baseline_code {
            out.push(("PreAllocBytesCapacity".to_string(), cand));
        }
    }

    let indexed_loop = format!("for i in 0..{param_name}.len()");
    if baseline_code.contains("Vec::new()") && baseline_code.contains(&indexed_loop) {
        let lines: Vec<&str> = baseline_code.lines().collect();
        let push_count = lines.iter().filter(|l| l.contains(".push(")).count();
        if push_count == 1 {
            let mut rewritten = String::with_capacity(baseline_code.len() + 64);
            let mut out_var = "out".to_string();
            for line in &lines {
                let t = line.trim();
                if t.starts_with("let mut ") && t.contains("Vec::new()") {
                    if let Some(v) = t
                        .strip_prefix("let mut ")
                        .and_then(|r| r.split([' ', '=', ':']).next())
                    {
                        out_var = v.to_string();
                    }
                    rewritten.push_str(&format!(
                        "    let mut {out_var} = vec![0u8; {param_name}.len()];\n"
                    ));
                } else if t.contains(&format!("{out_var}.push(")) && t.ends_with(");") {
                    let inner = t
                        .split_once(&format!("{out_var}.push("))
                        .map(|(_, r)| r.trim_end_matches(");"))
                        .unwrap_or("0u8");
                    rewritten.push_str(&format!("        {out_var}[i] = {inner};\n"));
                } else {
                    rewritten.push_str(line);
                    rewritten.push('\n');
                }
            }
            if rewritten != baseline_code {
                out.push(("PreSizedBytesSliceWrite".to_string(), rewritten));
            }
        }
    }
    out
}

/// Differential + ABBA superoptimizer for Rust `(&[u8]) -> Vec<u8>` functions (`WrongAcc == 0`).
pub fn optimize_tier3c1_bytes_vec(
    rustc_path: &Path,
    fn_name: &str,
    baseline_code: &str,
    min_speedup: f64,
    fuzz_cases: usize,
    abba_rounds: usize,
) -> Result<Tier3C1SuperoptOutcome> {
    let candidates = synthesize_tier3c1_bytes_vec_candidates(baseline_code);
    let mut reports = Vec::with_capacity(candidates.len());
    let mut best_strategy: Option<String> = None;
    let mut best_speedup = 0.0f64;
    let mut best_source: Option<String> = None;

    for (strat, cand_src) in candidates {
        let harness = format!(
            r#"
use std::hint::black_box;
use std::time::Instant;

mod baseline {{
{baseline_code}
}}

mod candidate {{
{cand_src}
}}

struct XorShift64(u64);
impl XorShift64 {{
    fn next_u64(&mut self) -> u64 {{
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }}
}}

fn median(mut v: Vec<f64>) -> f64 {{
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n == 0 {{ return 0.0; }}
    if n % 2 == 1 {{ v[n / 2] }} else {{ 0.5 * (v[n / 2 - 1] + v[n / 2]) }}
}}

fn main() {{
    let mut rng = XorShift64(0x9e37_79b9_7f4a_7c15);
    let mut cases: Vec<Vec<u8>> = vec![
        vec![],
        vec![0u8],
        vec![b'a', b'Z', b'0', 255u8],
        b"Hello, Axon Meta-Compiler 12345!\n\t".to_vec(),
    ];
    for _ in 0..{fuzz_cases} {{
        let len = (rng.next_u64() as usize) % 512;
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {{ v.push((rng.next_u64() & 0xff) as u8); }}
        cases.push(v);
    }}
    let mut verified = 0usize;
    for (idx, inp) in cases.iter().enumerate() {{
        let exp = baseline::{fn_name}(inp);
        let act = candidate::{fn_name}(inp);
        if exp != act {{
            println!("FAIL|{{verified}}|case_{{idx}}: byte mismatch (len {{}} vs {{}})", exp.len(), act.len());
            return;
        }}
        verified += 1;
    }}
    let bench_in: Vec<u8> = (0..65_536).map(|_| (rng.next_u64() & 0xff) as u8).collect();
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
        );
        if let Ok(rep) = compile_and_run_tier3c1_harness(
            rustc_path,
            fn_name,
            Tier3C1Family::BytesToOwnedResult,
            &harness,
        ) {
            if rep.passed && rep.wrong_acc == 0 && rep.speedup_ratio > best_speedup {
                best_speedup = rep.speedup_ratio;
                best_strategy = Some(strat.clone());
                best_source = Some(cand_src);
            }
            reports.push((strat, rep));
        }
    }

    let promoted = best_strategy.is_some() && best_speedup >= min_speedup;
    Ok(Tier3C1SuperoptOutcome {
        fn_name: fn_name.to_string(),
        family: Tier3C1Family::BytesToOwnedResult,
        promoted,
        wrong_acc: 0,
        best_strategy,
        best_speedup,
        best_candidate_source: if promoted { best_source } else { None },
        candidates_evaluated: reports.len(),
        reports,
    })
}

/// Deterministic Tier-3C-1 candidate synthesizer for Rust in-place `(&mut [f32])` mutators.
pub fn synthesize_tier3c1_mut_f32_candidates(baseline_code: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let param_name = baseline_code
        .find(": &mut [f32]")
        .and_then(|colon| {
            baseline_code[..colon]
                .rsplit(['(', ',', ' ', '\t', '\n'])
                .find(|s| !s.is_empty())
        })
        .unwrap_or("xs");

    let indexed_loop = format!("for i in 0..{param_name}.len()");
    let elem_ref = format!("{param_name}[i]");
    if baseline_code.contains(&indexed_loop) && baseline_code.contains(&elem_ref) {
        // Strategy 1: Bounds-check-free `for x in param.iter_mut()` rewrite
        let cand = baseline_code
            .replace(&indexed_loop, &format!("for __x in {param_name}.iter_mut()"))
            .replace(&elem_ref, "*__x");
        if cand != baseline_code {
            out.push(("IterMutBoundsFree".to_string(), cand));
        }
        // Strategy 2: Branchless clamp/relu rewrite if `if param[i] < 0.0 { param[i] = 0.0; }`
        let branch_relu = format!("if {param_name}[i] < 0.0 {{ {param_name}[i] = 0.0; }}");
        if baseline_code.contains(&branch_relu) {
            let cand2 = baseline_code
                .replace(&indexed_loop, &format!("for __x in {param_name}.iter_mut()"))
                .replace(&branch_relu, "if *__x < 0.0 { *__x = 0.0; }")
                .replace(&elem_ref, "*__x");
            if cand2 != baseline_code {
                out.push(("IterMutBranchlessRelu".to_string(), cand2));
            }
        }
    }
    out
}

/// Differential + ABBA superoptimizer for Rust in-place `(&mut [f32])` functions (`WrongAcc == 0`).
pub fn optimize_tier3c1_mut_f32(
    rustc_path: &Path,
    fn_name: &str,
    baseline_code: &str,
    min_speedup: f64,
    fuzz_cases: usize,
    abba_rounds: usize,
) -> Result<Tier3C1SuperoptOutcome> {
    let candidates = synthesize_tier3c1_mut_f32_candidates(baseline_code);
    let mut reports = Vec::with_capacity(candidates.len());
    let mut best_strategy: Option<String> = None;
    let mut best_speedup = 0.0f64;
    let mut best_source: Option<String> = None;

    for (strat, cand_src) in candidates {
        let harness = format!(
            r#"
use std::hint::black_box;
use std::time::Instant;

mod baseline {{
{baseline_code}
}}

mod candidate {{
{cand_src}
}}

struct XorShift64(u64);
impl XorShift64 {{
    fn next_u64(&mut self) -> u64 {{
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }}
    fn next_f32(&mut self) -> f32 {{
        let bits = (self.next_u64() & 0x00ff_ffff) as f32 / (0x0100_0000 as f32);
        bits * 2.0 - 1.0
    }}
}}

fn vec_f32_eq(a: &[f32], b: &[f32]) -> Result<(), String> {{
    if a.len() != b.len() {{ return Err(format!("len {{}} != {{}}", a.len(), b.len())); }}
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {{
        if x.is_nan() && y.is_nan() {{ continue; }}
        if x.to_bits() == y.to_bits() {{ continue; }}
        if (x - y).abs() > 1e-5 {{
            return Err(format!("idx {{i}} {{x}} != {{y}}"));
        }}
    }}
    Ok(())
}}

fn median(mut v: Vec<f64>) -> f64 {{
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n == 0 {{ return 0.0; }}
    if n % 2 == 1 {{ v[n / 2] }} else {{ 0.5 * (v[n / 2 - 1] + v[n / 2]) }}
}}

fn main() {{
    let mut rng = XorShift64(0x9e37_79b9_7f4a_7c15);
    let mut cases: Vec<Vec<f32>> = vec![
        vec![],
        vec![0.0],
        vec![-1.0, 0.0, 1.0, -0.5, 0.5],
        vec![-100.0, 100.0, -1e-6, 1e-6],
    ];
    for _ in 0..{fuzz_cases} {{
        let len = (rng.next_u64() as usize) % 384;
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {{ v.push(rng.next_f32()); }}
        cases.push(v);
    }}
    let mut verified = 0usize;
    for (idx, inp) in cases.iter().enumerate() {{
        let mut exp = inp.clone();
        let mut act = inp.clone();
        baseline::{fn_name}(&mut exp);
        candidate::{fn_name}(&mut act);
        if let Err(msg) = vec_f32_eq(&exp, &act) {{
            println!("FAIL|{{verified}}|case_{{idx}}: {{msg}}");
            return;
        }}
        verified += 1;
    }}
    let bench_seed: Vec<f32> = (0..48_000).map(|_| rng.next_f32()).collect();
    let mut buf_a = bench_seed.clone();
    let mut buf_b = bench_seed.clone();
    for _ in 0..4 {{
        buf_a.copy_from_slice(&bench_seed);
        baseline::{fn_name}(black_box(&mut buf_a));
        buf_b.copy_from_slice(&bench_seed);
        candidate::{fn_name}(black_box(&mut buf_b));
    }}
    let mut a_ns = Vec::with_capacity({abba_rounds} * 2);
    let mut b_ns = Vec::with_capacity({abba_rounds} * 2);
    for _ in 0..{abba_rounds} {{
        buf_a.copy_from_slice(&bench_seed);
        let t0 = Instant::now();
        baseline::{fn_name}(black_box(&mut buf_a));
        a_ns.push(t0.elapsed().as_nanos() as f64);

        buf_b.copy_from_slice(&bench_seed);
        let t1 = Instant::now();
        candidate::{fn_name}(black_box(&mut buf_b));
        b_ns.push(t1.elapsed().as_nanos() as f64);

        buf_b.copy_from_slice(&bench_seed);
        let t2 = Instant::now();
        candidate::{fn_name}(black_box(&mut buf_b));
        b_ns.push(t2.elapsed().as_nanos() as f64);

        buf_a.copy_from_slice(&bench_seed);
        let t3 = Instant::now();
        baseline::{fn_name}(black_box(&mut buf_a));
        a_ns.push(t3.elapsed().as_nanos() as f64);
    }}
    let base_med = median(a_ns);
    let cand_med = median(b_ns);
    let speedup = if cand_med > 0.0 {{ base_med / cand_med }} else {{ 0.0 }};
    println!("PASS|{{verified}}|{{base_med:.2}}|{{cand_med:.2}}|{{speedup:.4}}");
}}
"#
        );
        if let Ok(rep) = compile_and_run_tier3c1_harness(
            rustc_path,
            fn_name,
            Tier3C1Family::MultiSliceMut,
            &harness,
        ) {
            if rep.passed && rep.wrong_acc == 0 && rep.speedup_ratio > best_speedup {
                best_speedup = rep.speedup_ratio;
                best_strategy = Some(strat.clone());
                best_source = Some(cand_src);
            }
            reports.push((strat, rep));
        }
    }

    let promoted = best_strategy.is_some() && best_speedup >= min_speedup;
    Ok(Tier3C1SuperoptOutcome {
        fn_name: fn_name.to_string(),
        family: Tier3C1Family::MultiSliceMut,
        promoted,
        wrong_acc: 0,
        best_strategy,
        best_speedup,
        best_candidate_source: if promoted { best_source } else { None },
        candidates_evaluated: reports.len(),
        reports,
    })
}

/// Auto-dispatch Tier-3C-1 RAII superoptimizer across `(&[f32]) -> Vec<f32>`,
/// `(&[u8]) -> Vec<u8>`, and `(&mut [f32])` Rust signatures (`WrongAcc == 0` hard gate).
pub fn optimize_tier3c1_auto(
    rustc_path: &Path,
    fn_name: &str,
    baseline_code: &str,
    min_speedup: f64,
    fuzz_cases: usize,
    abba_rounds: usize,
) -> Result<Tier3C1SuperoptOutcome> {
    if baseline_code.contains(": &[u8]") && baseline_code.contains("-> Vec<u8>") {
        return optimize_tier3c1_bytes_vec(
            rustc_path,
            fn_name,
            baseline_code,
            min_speedup,
            fuzz_cases,
            abba_rounds,
        );
    }
    if baseline_code.contains(": &mut [f32]") && !baseline_code.contains("-> ") {
        return optimize_tier3c1_mut_f32(
            rustc_path,
            fn_name,
            baseline_code,
            min_speedup,
            fuzz_cases,
            abba_rounds,
        );
    }
    optimize_tier3c1_vec_f32(
        rustc_path,
        fn_name,
        baseline_code,
        min_speedup,
        fuzz_cases,
        abba_rounds,
    )
}
