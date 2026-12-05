use crate::compiler::{CompileError, CompiledKernel, CompilerConfig};
use crate::profiler::SplitMix64;
use crate::ticket::{KernelSignature, SourceLang};
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Configuration for the zero-tolerance differential + boundary verifier (`WrongAcc == 0`).
#[derive(Debug, Clone)]
pub struct VerifyConfig {
    /// Number of seeded deterministic property fuzz cases to execute after boundary cases.
    pub fuzz_cases: usize,
    /// Deterministic PRNG seed for fuzz generation.
    pub seed: u64,
    /// Maximum ULP tolerance for `ArrayF64Reduce` (0 = exact bitwise match; default 64 for FP reassociation).
    pub max_ulp: u64,
    /// Maximum random array length during fuzzing (boundary suite always includes up to 1024).
    pub max_fuzz_array_len: usize,
}

impl Default for VerifyConfig {
    fn default() -> Self {
        Self {
            fuzz_cases: 1024,
            seed: 0xD1FF_E001_CAFE_BABE,
            max_ulp: 64,
            max_fuzz_array_len: 512,
        }
    }
}

/// Exact minimal counterexample captured on the first mismatch for diagnostics & Gear-3 LLM feedback.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Counterexample {
    pub case_name: String,
    pub case_index: usize,
    pub input_summary: String,
    pub expected_output: String,
    pub actual_output: String,
}

/// Result of zero-tolerance differential verification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationReport {
    /// `true` iff `wrong_acc == 0` across every boundary and fuzz case.
    pub passed: bool,
    /// Number of mismatched cases detected (HARD GATE: must be 0 for promotion).
    pub wrong_acc: u64,
    pub boundary_cases_run: usize,
    pub fuzz_cases_run: usize,
    pub total_cases_passed: usize,
    pub counterexample: Option<Counterexample>,
}

impl VerificationReport {
    fn pass(boundary_cases_run: usize, fuzz_cases_run: usize) -> Self {
        Self {
            passed: true,
            wrong_acc: 0,
            boundary_cases_run,
            fuzz_cases_run,
            total_cases_passed: boundary_cases_run + fuzz_cases_run,
            counterexample: None,
        }
    }

    fn fail(
        boundary_cases_run: usize,
        fuzz_cases_run: usize,
        total_cases_passed: usize,
        counterexample: Counterexample,
    ) -> Self {
        Self {
            passed: false,
            wrong_acc: 1,
            boundary_cases_run,
            fuzz_cases_run,
            total_cases_passed,
            counterexample: Some(counterexample),
        }
    }
}

/// Compile both original and candidate into isolated `.so` libraries and run differential verification.
pub fn verify_sources(
    original_source: &str,
    candidate_source: &str,
    lang: SourceLang,
    fn_name: &str,
    signature: KernelSignature,
    compiler: &CompilerConfig,
    cfg: &VerifyConfig,
) -> Result<VerificationReport, CompileError> {
    let orig = CompiledKernel::compile(original_source, lang, fn_name, signature, compiler)?;
    let cand = CompiledKernel::compile(candidate_source, lang, fn_name, signature, compiler)?;
    Ok(verify_kernels(&orig, &cand, cfg))
}

/// Execute differential + structured boundary + seeded fuzz verification on two compiled kernels.
///
/// HARD INVARIANT: Any single mismatch increments `wrong_acc` and immediately rejects the candidate,
/// returning the exact minimal counterexample.
pub fn verify_kernels(
    original: &CompiledKernel,
    candidate: &CompiledKernel,
    cfg: &VerifyConfig,
) -> VerificationReport {
    assert_eq!(
        original.signature(),
        candidate.signature(),
        "verify_kernels requires identical signatures"
    );

    match original.signature() {
        KernelSignature::ScalarI64 => verify_scalar_i64(original, candidate, cfg),
        KernelSignature::BinaryI64 => verify_binary_i64(original, candidate, cfg),
        KernelSignature::ArrayI64Reduce => verify_array_i64_reduce(original, candidate, cfg),
        KernelSignature::ArrayF64Reduce => verify_array_f64_reduce(original, candidate, cfg),
        KernelSignature::ArrayI64Transform => verify_array_i64_transform(original, candidate, cfg),
        KernelSignature::ArrayF32Reduce => verify_array_f32_reduce(original, candidate, cfg),
        KernelSignature::ArrayF32Transform => verify_array_f32_transform(original, candidate, cfg),
        KernelSignature::BytesScanI64 => verify_bytes_scan_i64(original, candidate, cfg),
        KernelSignature::ArrayI32Reduce => verify_array_i32_reduce(original, candidate, cfg),
        KernelSignature::ArenaBytesTransform => {
            verify_arena_bytes_transform(original, candidate, cfg)
        }
    }
}

fn verify_scalar_i64(
    orig: &CompiledKernel,
    cand: &CompiledKernel,
    cfg: &VerifyConfig,
) -> VerificationReport {
    // Detect whether the baseline kernel scales O(n) with positive inputs so we never hang
    // when probing extreme positive boundary values like i64::MAX / 2.
    let is_linear_in_n = detect_linear_scalar_kernel(orig);

    let mut boundary: Vec<(&'static str, i64)> = vec![
        ("zero", 0),
        ("one", 1),
        ("neg_one", -1),
        ("two", 2),
        ("neg_two", -2),
        ("three", 3),
        ("neg_three", -3),
        ("seven", 7),
        ("neg_seven", -7),
        ("fifteen", 15),
        ("sixteen", 16),
        ("seventeen", 17),
        ("sixty_three", 63),
        ("sixty_four", 64),
        ("neg_64", -64),
        ("127", 127),
        ("128", 128),
        ("255", 255),
        ("256", 256),
        ("1000", 1000),
        ("neg_1000", -1000),
        ("1024", 1024),
        ("neg_i32_min", i32::MIN as i64),
        ("i64_min_half", i64::MIN / 2),
    ];

    if is_linear_in_n {
        boundary.push(("4096", 4096));
        boundary.push(("16384", 16384));
        boundary.push(("32768", 32768));
    } else {
        boundary.push(("i32_max", i32::MAX as i64));
        boundary.push(("i64_max_half", i64::MAX / 2));
    }

    let mut passed = 0usize;
    let mut b_run = 0usize;
    for (name, x) in &boundary {
        b_run += 1;
        let expected = orig.call_scalar_i64(*x);
        let actual = cand.call_scalar_i64(*x);
        if expected != actual {
            return VerificationReport::fail(
                b_run,
                0,
                passed,
                Counterexample {
                    case_name: format!("boundary:{name}"),
                    case_index: b_run - 1,
                    input_summary: format!("x = {x}"),
                    expected_output: expected.to_string(),
                    actual_output: actual.to_string(),
                },
            );
        }
        passed += 1;
    }

    let mut rng = SplitMix64::new(cfg.seed);
    let mut f_run = 0usize;
    for i in 0..cfg.fuzz_cases {
        f_run += 1;
        let x = if is_linear_in_n {
            if i % 5 == 0 {
                -((rng.next_u64() % 100_000) as i64)
            } else {
                (rng.next_u64() % 20_000) as i64
            }
        } else {
            match i % 4 {
                0 => rng.next_i64() % 1_000_000,
                1 => rng.next_i64() % (i32::MAX as i64),
                2 => rng.next_i64() / 4,
                _ => rng.next_i64() % 256,
            }
        };

        let expected = orig.call_scalar_i64(x);
        let actual = cand.call_scalar_i64(x);
        if expected != actual {
            return VerificationReport::fail(
                b_run,
                f_run,
                passed,
                Counterexample {
                    case_name: format!("fuzz:{i}"),
                    case_index: b_run + i,
                    input_summary: format!("x = {x}"),
                    expected_output: expected.to_string(),
                    actual_output: actual.to_string(),
                },
            );
        }
        passed += 1;
    }

    VerificationReport::pass(b_run, f_run)
}

fn detect_linear_scalar_kernel(orig: &CompiledKernel) -> bool {
    // Warm up once
    let _ = orig.call_scalar_i64(16);

    let t1_start = Instant::now();
    for _ in 0..20 {
        let _ = std::hint::black_box(orig.call_scalar_i64(std::hint::black_box(500)));
    }
    let t1 = t1_start.elapsed().as_nanos();

    let t2_start = Instant::now();
    for _ in 0..20 {
        let _ = std::hint::black_box(orig.call_scalar_i64(std::hint::black_box(5000)));
    }
    let t2 = t2_start.elapsed().as_nanos();

    t2 > 4_000 && t2 > t1.saturating_mul(3)
}

fn verify_binary_i64(
    orig: &CompiledKernel,
    cand: &CompiledKernel,
    cfg: &VerifyConfig,
) -> VerificationReport {
    let vals: [i64; 11] = [0, 1, -1, 2, -2, 7, -7, 64, -64, 1000, -1000];
    let mut boundary: Vec<(String, i64, i64)> = Vec::new();
    for &a in &vals {
        for &b in &vals {
            // Skip b == 0 only? Actually test b == 1..-1 and include non-zero extreme pairs.
            if b != 0 {
                boundary.push((format!("pair_{a}_{b}"), a, b));
            }
        }
    }
    boundary.push(("extreme_pos".into(), i64::MAX / 2, 1));
    boundary.push(("extreme_neg".into(), i64::MIN / 2, -1));
    boundary.push(("extreme_mix".into(), i64::MAX / 2, i64::MIN / 2));

    let mut passed = 0usize;
    let mut b_run = 0usize;
    for (name, a, b) in &boundary {
        b_run += 1;
        let expected = orig.call_binary_i64(*a, *b);
        let actual = cand.call_binary_i64(*a, *b);
        if expected != actual {
            return VerificationReport::fail(
                b_run,
                0,
                passed,
                Counterexample {
                    case_name: format!("boundary:{name}"),
                    case_index: b_run - 1,
                    input_summary: format!("a = {a}, b = {b}"),
                    expected_output: expected.to_string(),
                    actual_output: actual.to_string(),
                },
            );
        }
        passed += 1;
    }

    let mut rng = SplitMix64::new(cfg.seed);
    let mut f_run = 0usize;
    for i in 0..cfg.fuzz_cases {
        f_run += 1;
        let a = rng.next_i64() % 100_000;
        let mut b = rng.next_i64() % 100_000;
        if b == 0 {
            b = 1;
        }
        let expected = orig.call_binary_i64(a, b);
        let actual = cand.call_binary_i64(a, b);
        if expected != actual {
            return VerificationReport::fail(
                b_run,
                f_run,
                passed,
                Counterexample {
                    case_name: format!("fuzz:{i}"),
                    case_index: b_run + i,
                    input_summary: format!("a = {a}, b = {b}"),
                    expected_output: expected.to_string(),
                    actual_output: actual.to_string(),
                },
            );
        }
        passed += 1;
    }

    VerificationReport::pass(b_run, f_run)
}

fn build_i64_boundary_arrays(seed: u64) -> Vec<(String, Vec<i64>)> {
    let mut rng = SplitMix64::new(seed ^ 0xB00D_A123);
    let mut cases: Vec<(String, Vec<i64>)> = Vec::new();

    // Empty & length-1 boundary values
    cases.push(("empty".into(), vec![]));
    for (label, v) in [
        ("len1_zero", 0),
        ("len1_one", 1),
        ("len1_neg1", -1),
        ("len1_two", 2),
        ("len1_neg2", -2),
        ("len1_1000", 1000),
        ("len1_neg1000", -1000),
    ] {
        cases.push((label.into(), vec![v]));
    }

    // Small unaligned lengths (2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 63, 64, 1024)
    let lengths = [2usize, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 63, 64, 1024];
    for &len in &lengths {
        // Sorted ascending (including negative -> zero -> positive transition)
        let half = (len as i64) / 2;
        let sorted: Vec<i64> = (0..len).map(|i| (i as i64) - half).collect();
        cases.push((format!("len{len}_sorted"), sorted));

        // Reverse sorted
        let rev: Vec<i64> = (0..len).map(|i| half - (i as i64)).collect();
        cases.push((format!("len{len}_reverse"), rev));

        // All negative
        let all_neg: Vec<i64> = (0..len).map(|i| -((i as i64) + 1)).collect();
        cases.push((format!("len{len}_all_negative"), all_neg));

        // Alternating positive/negative
        let alt: Vec<i64> = (0..len)
            .map(|i| {
                let mag = (i as i64 % 97) + 1;
                if i % 2 == 0 {
                    mag
                } else {
                    -mag
                }
            })
            .collect();
        cases.push((format!("len{len}_alternating"), alt));

        // Random distribution
        let rand_vec: Vec<i64> = (0..len)
            .map(|_| (rng.next_i64() % 20_001) - 10_000)
            .collect();
        cases.push((format!("len{len}_random"), rand_vec));
    }

    // All zeros & all ones at key vector-width boundaries
    for &len in &[7usize, 16, 64, 1024] {
        cases.push((format!("len{len}_zeros"), vec![0; len]));
        cases.push((format!("len{len}_ones"), vec![1; len]));
        cases.push((format!("len{len}_neg_ones"), vec![-1; len]));
    }

    // Extreme boundary values safe from i64 overflow yet catching 32-bit truncation/overflow bugs
    cases.push(("extreme_pair_cancel".into(), vec![i32::MAX as i64, -(i32::MAX as i64)]));
    cases.push(("extreme_i32_overflow_pos".into(), vec![i32::MAX as i64, 1]));
    cases.push(("extreme_i32_overflow_neg".into(), vec![i32::MIN as i64, -1]));
    cases.push((
        "extreme_billion_sum".into(),
        vec![1_000_000_000, 1_000_000_000, 1_000_000_000],
    ));
    cases.push((
        "extreme_len7_mix".into(),
        vec![0, 1, -1, 2, -2, 100_000, -100_000],
    ));

    cases
}

fn verify_array_i64_reduce(
    orig: &CompiledKernel,
    cand: &CompiledKernel,
    cfg: &VerifyConfig,
) -> VerificationReport {
    let boundary_cases = build_i64_boundary_arrays(cfg.seed);
    let mut passed = 0usize;
    let mut b_run = 0usize;

    for (name, arr) in &boundary_cases {
        b_run += 1;
        let expected = orig.call_array_i64_reduce(arr);
        let actual = cand.call_array_i64_reduce(arr);
        if expected != actual {
            return VerificationReport::fail(
                b_run,
                0,
                passed,
                Counterexample {
                    case_name: format!("boundary:{name}"),
                    case_index: b_run - 1,
                    input_summary: format_i64_slice(arr),
                    expected_output: expected.to_string(),
                    actual_output: actual.to_string(),
                },
            );
        }
        passed += 1;
    }

    let mut rng = SplitMix64::new(cfg.seed);
    let mut f_run = 0usize;
    let max_len = cfg.max_fuzz_array_len.max(64);
    let mut buf = Vec::with_capacity(max_len);

    for i in 0..cfg.fuzz_cases {
        f_run += 1;
        let len = match i % 5 {
            0 => (rng.next_u64() as usize) % 24,
            1 => (rng.next_u64() as usize) % 96,
            _ => (rng.next_u64() as usize) % (max_len + 1),
        };
        buf.clear();
        let range = match i % 4 {
            0 => 10i64,
            1 => 1_000i64,
            2 => 50_000i64,
            _ => 1_000_000i64,
        };
        for _ in 0..len {
            let v = (rng.next_u64() % (2 * (range as u64) + 1)) as i64 - range;
            buf.push(v);
        }

        let expected = orig.call_array_i64_reduce(&buf);
        let actual = cand.call_array_i64_reduce(&buf);
        if expected != actual {
            return VerificationReport::fail(
                b_run,
                f_run,
                passed,
                Counterexample {
                    case_name: format!("fuzz:{i}"),
                    case_index: b_run + i,
                    input_summary: format_i64_slice(&buf),
                    expected_output: expected.to_string(),
                    actual_output: actual.to_string(),
                },
            );
        }
        passed += 1;
    }

    VerificationReport::pass(b_run, f_run)
}

fn build_f64_boundary_arrays(seed: u64) -> Vec<(String, Vec<f64>)> {
    let mut rng = SplitMix64::new(seed ^ 0xF640_1234);
    let mut cases: Vec<(String, Vec<f64>)> = Vec::new();

    cases.push(("empty".into(), vec![]));
    for (label, v) in [
        ("len1_zero", 0.0),
        ("len1_one", 1.0),
        ("len1_neg1", -1.0),
        ("len1_two", 2.0),
        ("len1_neg2", -2.0),
        ("len1_frac", 0.125),
        ("len1_large", 1e6),
        ("len1_small", 1e-6),
    ] {
        cases.push((label.into(), vec![v]));
    }

    let lengths = [2usize, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 64, 1024];
    for &len in &lengths {
        let half = (len as f64) * 0.5;
        let sorted: Vec<f64> = (0..len).map(|i| (i as f64) - half).collect();
        cases.push((format!("len{len}_sorted"), sorted));

        let rev: Vec<f64> = (0..len).map(|i| half - (i as f64)).collect();
        cases.push((format!("len{len}_reverse"), rev));

        let all_neg: Vec<f64> = (0..len).map(|i| -((i as f64) + 0.5)).collect();
        cases.push((format!("len{len}_all_negative"), all_neg));

        let alt: Vec<f64> = (0..len)
            .map(|i| {
                let mag = ((i % 37) as f64) + 0.25;
                if i % 2 == 0 {
                    mag
                } else {
                    -mag
                }
            })
            .collect();
        cases.push((format!("len{len}_alternating"), alt));

        let rand_vec: Vec<f64> = (0..len)
            .map(|_| {
                let u = (rng.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
                (u * 200.0) - 100.0
            })
            .collect();
        cases.push((format!("len{len}_random"), rand_vec));
    }

    cases.push(("len16_zeros".into(), vec![0.0; 16]));
    cases.push(("len1024_ones".into(), vec![1.0; 1024]));
    cases
}

fn verify_array_f64_reduce(
    orig: &CompiledKernel,
    cand: &CompiledKernel,
    cfg: &VerifyConfig,
) -> VerificationReport {
    let boundary_cases = build_f64_boundary_arrays(cfg.seed);
    let mut passed = 0usize;
    let mut b_run = 0usize;

    for (name, arr) in &boundary_cases {
        b_run += 1;
        let expected = orig.call_array_f64_reduce(arr);
        let actual = cand.call_array_f64_reduce(arr);
        if !f64_equiv(expected, actual, arr, cfg.max_ulp) {
            return VerificationReport::fail(
                b_run,
                0,
                passed,
                Counterexample {
                    case_name: format!("boundary:{name}"),
                    case_index: b_run - 1,
                    input_summary: format_f64_slice(arr),
                    expected_output: format!("{expected:.17e}"),
                    actual_output: format!("{actual:.17e}"),
                },
            );
        }
        passed += 1;
    }

    let mut rng = SplitMix64::new(cfg.seed);
    let mut f_run = 0usize;
    let max_len = cfg.max_fuzz_array_len.max(64);
    let mut buf = Vec::with_capacity(max_len);

    for i in 0..cfg.fuzz_cases {
        f_run += 1;
        let len = match i % 4 {
            0 => (rng.next_u64() as usize) % 24,
            1 => (rng.next_u64() as usize) % 96,
            _ => (rng.next_u64() as usize) % (max_len + 1),
        };
        buf.clear();
        let scale = match i % 3 {
            0 => 10.0,
            1 => 100.0,
            _ => 1000.0,
        };
        for _ in 0..len {
            let u = (rng.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
            buf.push((u * 2.0 - 1.0) * scale);
        }

        let expected = orig.call_array_f64_reduce(&buf);
        let actual = cand.call_array_f64_reduce(&buf);
        if !f64_equiv(expected, actual, &buf, cfg.max_ulp) {
            return VerificationReport::fail(
                b_run,
                f_run,
                passed,
                Counterexample {
                    case_name: format!("fuzz:{i}"),
                    case_index: b_run + i,
                    input_summary: format_f64_slice(&buf),
                    expected_output: format!("{expected:.17e}"),
                    actual_output: format!("{actual:.17e}"),
                },
            );
        }
        passed += 1;
    }

    VerificationReport::pass(b_run, f_run)
}

fn f64_equiv(expected: f64, actual: f64, input: &[f64], max_ulp: u64) -> bool {
    if expected.is_nan() && actual.is_nan() {
        return true;
    }
    if expected.is_nan() || actual.is_nan() {
        return false;
    }
    if expected == actual {
        return true;
    }
    if expected.is_infinite() || actual.is_infinite() {
        return expected == actual;
    }
    if max_ulp == 0 {
        return expected.to_bits() == actual.to_bits();
    }

    if let Some(ulps) = f64_ulp_distance(expected, actual) {
        if ulps <= max_ulp {
            return true;
        }
    }

    // Condition-number-scaled tolerance for catastrophic cancellation around 0.0 when
    // parallel floating-point accumulators reassociate summation order.
    let max_abs_in = input
        .iter()
        .fold(1.0f64, |acc, &x| acc.max(x.abs()));
    let magnitude = expected
        .abs()
        .max(actual.abs())
        .max((input.len().max(1) as f64) * max_abs_in * max_abs_in.min(1000.0));
    let tol = magnitude * f64::EPSILON * (max_ulp as f64);
    (expected - actual).abs() <= tol
}

fn f64_ulp_distance(a: f64, b: f64) -> Option<u64> {
    if a.is_sign_negative() != b.is_sign_negative() {
        if a == 0.0 && b == 0.0 {
            return Some(0);
        }
        return None;
    }
    let ua = a.to_bits();
    let ub = b.to_bits();
    Some(ua.abs_diff(ub))
}

fn verify_array_i64_transform(
    orig: &CompiledKernel,
    cand: &CompiledKernel,
    cfg: &VerifyConfig,
) -> VerificationReport {
    let boundary_cases = build_i64_boundary_arrays(cfg.seed);
    let mut passed = 0usize;
    let mut b_run = 0usize;

    for (name, arr) in &boundary_cases {
        b_run += 1;
        // Pre-fill outputs with distinct sentinel pattern so unwritten elements are caught!
        let mut out_orig = vec![0x5A5A_5A5A_5A5A_5A5Ai64; arr.len()];
        let mut out_cand = vec![0x5A5A_5A5A_5A5A_5A5Ai64; arr.len()];
        orig.call_array_i64_transform(arr, &mut out_orig);
        cand.call_array_i64_transform(arr, &mut out_cand);

        if let Some((idx, (&e, &a))) = out_orig
            .iter()
            .zip(out_cand.iter())
            .enumerate()
            .find(|(_, (e, a))| e != a)
        {
            return VerificationReport::fail(
                b_run,
                0,
                passed,
                Counterexample {
                    case_name: format!("boundary:{name}"),
                    case_index: b_run - 1,
                    input_summary: format!("{} (first mismatch at index {idx})", format_i64_slice(arr)),
                    expected_output: format!("out[{idx}] = {e}"),
                    actual_output: format!("out[{idx}] = {a}"),
                },
            );
        }
        passed += 1;
    }

    let mut rng = SplitMix64::new(cfg.seed);
    let mut f_run = 0usize;
    let max_len = cfg.max_fuzz_array_len.max(64);
    let mut input = Vec::with_capacity(max_len);
    let mut out_orig = Vec::with_capacity(max_len);
    let mut out_cand = Vec::with_capacity(max_len);

    for i in 0..cfg.fuzz_cases {
        f_run += 1;
        let len = match i % 5 {
            0 => (rng.next_u64() as usize) % 24,
            1 => (rng.next_u64() as usize) % 96,
            _ => (rng.next_u64() as usize) % (max_len + 1),
        };
        input.clear();
        for _ in 0..len {
            input.push((rng.next_i64() % 200_001) - 100_000);
        }
        out_orig.clear();
        out_orig.resize(len, 0x5A5A_5A5Ai64);
        out_cand.clear();
        out_cand.resize(len, 0x5A5A_5A5Ai64);

        orig.call_array_i64_transform(&input, &mut out_orig);
        cand.call_array_i64_transform(&input, &mut out_cand);

        if let Some((idx, (&e, &a))) = out_orig
            .iter()
            .zip(out_cand.iter())
            .enumerate()
            .find(|(_, (e, a))| e != a)
        {
            return VerificationReport::fail(
                b_run,
                f_run,
                passed,
                Counterexample {
                    case_name: format!("fuzz:{i}"),
                    case_index: b_run + i,
                    input_summary: format!(
                        "{} (first mismatch at index {idx})",
                        format_i64_slice(&input)
                    ),
                    expected_output: format!("out[{idx}] = {e}"),
                    actual_output: format!("out[{idx}] = {a}"),
                },
            );
        }
        passed += 1;
    }

    VerificationReport::pass(b_run, f_run)
}

fn format_i64_slice(arr: &[i64]) -> String {
    const PREVIEW: usize = 12;
    if arr.len() <= PREVIEW {
        format!("len={} {:?}", arr.len(), arr)
    } else {
        format!("len={} {:?}...", arr.len(), &arr[..PREVIEW])
    }
}

fn format_f64_slice(arr: &[f64]) -> String {
    const PREVIEW: usize = 8;
    if arr.len() <= PREVIEW {
        format!("len={} {:?}", arr.len(), arr)
    } else {
        format!("len={} {:?}...", arr.len(), &arr[..PREVIEW])
    }
}

fn f32_matches(expected: f32, actual: f32, max_ulp: u64) -> bool {
    if expected.is_nan() && actual.is_nan() {
        return true;
    }
    if expected.is_nan() || actual.is_nan() {
        return false;
    }
    if expected == actual {
        return true;
    }
    if expected.is_infinite() || actual.is_infinite() {
        return false;
    }
    let abs_diff = (expected - actual).abs() as f64;
    let scale = (expected.abs().max(actual.abs()) as f64).max(1.0);
    if abs_diff <= scale * (max_ulp.max(1) as f64) * (f32::EPSILON as f64) {
        return true;
    }
    let eb = expected.to_bits() as i32;
    let ab = actual.to_bits() as i32;
    let eo = if eb < 0 { i32::MIN - eb } else { eb };
    let ao = if ab < 0 { i32::MIN - ab } else { ab };
    (eo as i64 - ao as i64).unsigned_abs() <= max_ulp
}

fn build_f32_boundary_arrays(seed: u64) -> Vec<(&'static str, Vec<f32>)> {
    let mut rng = SplitMix64::new(seed ^ 0xF320_BEEF_1234_5678);
    let mut large = Vec::with_capacity(1024);
    for _ in 0..1024 {
        let u = (rng.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        large.push((u * 20.0) - 10.0);
    }
    vec![
        ("empty", vec![]),
        ("len1_zero", vec![0.0]),
        ("len1_pos", vec![2.5]),
        ("len1_neg", vec![-3.25]),
        ("len3_mixed", vec![-1.5, 0.0, 4.75]),
        ("len4_exact", vec![1.0, -2.0, 3.0, -4.0]),
        ("len7_odd", vec![0.5, -0.25, 1.25, -2.5, 3.0, -0.125, 7.5]),
        ("len15_tail", (0..15).map(|i| (i as f32) * 0.5 - 3.5).collect()),
        ("len16_simd", (0..16).map(|i| (i as f32) - 8.0).collect()),
        ("len17_tail", (0..17).map(|i| ((i % 5) as f32) - 2.0).collect()),
        ("len64_alt", (0..64).map(|i| if i % 2 == 0 { 1.5 } else { -1.25 }).collect()),
        ("len1024_rand", large),
    ]
}

fn verify_array_f32_reduce(
    orig: &CompiledKernel,
    cand: &CompiledKernel,
    cfg: &VerifyConfig,
) -> VerificationReport {
    let boundary = build_f32_boundary_arrays(cfg.seed);
    let mut passed = 0usize;
    let mut b_run = 0usize;
    let max_ulp = cfg.max_ulp.max(128);
    for (name, arr) in &boundary {
        b_run += 1;
        let expected = orig.call_array_f32_reduce(arr);
        let actual = cand.call_array_f32_reduce(arr);
        if !f32_matches(expected, actual, max_ulp) {
            return VerificationReport::fail(
                b_run,
                0,
                passed,
                Counterexample {
                    case_name: format!("boundary:{name}"),
                    case_index: b_run - 1,
                    input_summary: format!("len={} {:?}", arr.len(), &arr[..arr.len().min(8)]),
                    expected_output: format!("{expected:?}"),
                    actual_output: format!("{actual:?}"),
                },
            );
        }
        passed += 1;
    }

    let mut rng = SplitMix64::new(cfg.seed ^ 0xF321);
    let mut f_run = 0usize;
    let max_len = cfg.max_fuzz_array_len.max(64);
    let mut buf = Vec::with_capacity(max_len);
    for i in 0..cfg.fuzz_cases {
        f_run += 1;
        let len = (rng.next_u64() as usize) % (max_len + 1);
        buf.clear();
        for _ in 0..len {
            let u = (rng.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
            buf.push((u * 20.0) - 10.0);
        }
        let expected = orig.call_array_f32_reduce(&buf);
        let actual = cand.call_array_f32_reduce(&buf);
        if !f32_matches(expected, actual, max_ulp) {
            return VerificationReport::fail(
                b_run,
                f_run,
                passed,
                Counterexample {
                    case_name: format!("fuzz:{i}"),
                    case_index: b_run + i,
                    input_summary: format!("len={} {:?}", buf.len(), &buf[..buf.len().min(8)]),
                    expected_output: format!("{expected:?}"),
                    actual_output: format!("{actual:?}"),
                },
            );
        }
        passed += 1;
    }
    VerificationReport::pass(b_run, f_run)
}

fn verify_array_f32_transform(
    orig: &CompiledKernel,
    cand: &CompiledKernel,
    cfg: &VerifyConfig,
) -> VerificationReport {
    let boundary = build_f32_boundary_arrays(cfg.seed);
    let mut passed = 0usize;
    let mut b_run = 0usize;
    let sentinel = f32::from_bits(0x5A5A_5A5A);

    for (name, arr) in &boundary {
        b_run += 1;
        let mut out_orig = vec![sentinel; arr.len()];
        let mut out_cand = vec![sentinel; arr.len()];
        orig.call_array_f32_transform(arr, &mut out_orig);
        cand.call_array_f32_transform(arr, &mut out_cand);
        if let Some((idx, (&e, &a))) = out_orig
            .iter()
            .zip(out_cand.iter())
            .enumerate()
            .find(|(_, (&e, &a))| !f32_matches(e, a, cfg.max_ulp))
        {
            return VerificationReport::fail(
                b_run,
                0,
                passed,
                Counterexample {
                    case_name: format!("boundary:{name}"),
                    case_index: b_run - 1,
                    input_summary: format!("len={} mismatch at {idx}", arr.len()),
                    expected_output: format!("out[{idx}] = {e:?}"),
                    actual_output: format!("out[{idx}] = {a:?}"),
                },
            );
        }
        passed += 1;
    }

    let mut rng = SplitMix64::new(cfg.seed ^ 0xF322);
    let mut f_run = 0usize;
    let max_len = cfg.max_fuzz_array_len.max(64);
    let mut input = Vec::with_capacity(max_len);
    let mut out_orig = Vec::with_capacity(max_len);
    let mut out_cand = Vec::with_capacity(max_len);
    for i in 0..cfg.fuzz_cases {
        f_run += 1;
        let len = (rng.next_u64() as usize) % (max_len + 1);
        input.clear();
        for _ in 0..len {
            let u = (rng.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
            input.push((u * 20.0) - 10.0);
        }
        out_orig.clear();
        out_orig.resize(len, sentinel);
        out_cand.clear();
        out_cand.resize(len, sentinel);
        orig.call_array_f32_transform(&input, &mut out_orig);
        cand.call_array_f32_transform(&input, &mut out_cand);
        if let Some((idx, (&e, &a))) = out_orig
            .iter()
            .zip(out_cand.iter())
            .enumerate()
            .find(|(_, (&e, &a))| !f32_matches(e, a, cfg.max_ulp))
        {
            return VerificationReport::fail(
                b_run,
                f_run,
                passed,
                Counterexample {
                    case_name: format!("fuzz:{i}"),
                    case_index: b_run + i,
                    input_summary: format!("len={} mismatch at {idx}", input.len()),
                    expected_output: format!("out[{idx}] = {e:?}"),
                    actual_output: format!("out[{idx}] = {a:?}"),
                },
            );
        }
        passed += 1;
    }
    VerificationReport::pass(b_run, f_run)
}

fn build_bytes_boundary_inputs() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        ("empty", vec![]),
        ("single_zero", vec![0]),
        ("single_brace", b"{".to_vec()),
        ("single_space", b" ".to_vec()),
        ("ascii_digits", b"0123456789".to_vec()),
        ("json_object", b"{\"a\":1,\"b\":[true,\"x\\\"y\"],\"c\":{}}".to_vec()),
        ("python_line", b"def foo(x: int) -> int:\n    return x + 1 # cmt\n".to_vec()),
        ("all_256_bytes", (0u8..=255u8).collect()),
        ("newlines_tabs", b"\r\n\t   \n\t\r\n{{}}\"\"''".to_vec()),
        ("len1024_json", b"{\"k\":\"val\",\"n\":42,\"arr\":[1,2,3]}\n".repeat(32)),
    ]
}

fn verify_bytes_scan_i64(
    orig: &CompiledKernel,
    cand: &CompiledKernel,
    cfg: &VerifyConfig,
) -> VerificationReport {
    let boundary = build_bytes_boundary_inputs();
    let mut passed = 0usize;
    let mut b_run = 0usize;
    for (name, buf) in &boundary {
        b_run += 1;
        let expected = orig.call_bytes_scan_i64(buf);
        let actual = cand.call_bytes_scan_i64(buf);
        if expected != actual {
            return VerificationReport::fail(
                b_run,
                0,
                passed,
                Counterexample {
                    case_name: format!("boundary:{name}"),
                    case_index: b_run - 1,
                    input_summary: format!("len={} {:?}", buf.len(), &buf[..buf.len().min(16)]),
                    expected_output: expected.to_string(),
                    actual_output: actual.to_string(),
                },
            );
        }
        passed += 1;
    }

    let mut rng = SplitMix64::new(cfg.seed ^ 0xB7E5);
    let mut f_run = 0usize;
    let max_len = cfg.max_fuzz_array_len.max(64);
    let mut buf = Vec::with_capacity(max_len);
    for i in 0..cfg.fuzz_cases {
        f_run += 1;
        let len = (rng.next_u64() as usize) % (max_len + 1);
        buf.clear();
        for _ in 0..len {
            let b = if (i & 1) == 0 {
                (rng.next_u64() & 0x7F) as u8
            } else {
                (rng.next_u64() & 0xFF) as u8
            };
            buf.push(b);
        }
        let expected = orig.call_bytes_scan_i64(&buf);
        let actual = cand.call_bytes_scan_i64(&buf);
        if expected != actual {
            return VerificationReport::fail(
                b_run,
                f_run,
                passed,
                Counterexample {
                    case_name: format!("fuzz:{i}"),
                    case_index: b_run + i,
                    input_summary: format!("len={} {:?}", buf.len(), &buf[..buf.len().min(16)]),
                    expected_output: expected.to_string(),
                    actual_output: actual.to_string(),
                },
            );
        }
        passed += 1;
    }
    VerificationReport::pass(b_run, f_run)
}

fn verify_array_i32_reduce(
    orig: &CompiledKernel,
    cand: &CompiledKernel,
    cfg: &VerifyConfig,
) -> VerificationReport {
    let boundary: Vec<(&'static str, Vec<i32>)> = vec![
        ("empty", vec![]),
        ("len1_zero", vec![0]),
        ("len1_min", vec![i32::MIN]),
        ("len1_max", vec![i32::MAX]),
        ("len4_mixed", vec![-100, 0, 50, 200]),
        ("len15_tail", (-7..8).collect()),
        ("len64_alt", (0..64).map(|i| if i % 2 == 0 { i * 17 } else { -i * 13 }).collect()),
    ];
    let mut passed = 0usize;
    let mut b_run = 0usize;
    for (name, arr) in &boundary {
        b_run += 1;
        let expected = orig.call_array_i32_reduce(arr);
        let actual = cand.call_array_i32_reduce(arr);
        if expected != actual {
            return VerificationReport::fail(
                b_run,
                0,
                passed,
                Counterexample {
                    case_name: format!("boundary:{name}"),
                    case_index: b_run - 1,
                    input_summary: format!("len={} {:?}", arr.len(), &arr[..arr.len().min(12)]),
                    expected_output: expected.to_string(),
                    actual_output: actual.to_string(),
                },
            );
        }
        passed += 1;
    }

    let mut rng = SplitMix64::new(cfg.seed ^ 0x1320);
    let mut f_run = 0usize;
    let max_len = cfg.max_fuzz_array_len.max(64);
    let mut buf = Vec::with_capacity(max_len);
    for i in 0..cfg.fuzz_cases {
        f_run += 1;
        let len = (rng.next_u64() as usize) % (max_len + 1);
        buf.clear();
        for _ in 0..len {
            buf.push(((rng.next_i64() % 200_001) - 100_000) as i32);
        }
        let expected = orig.call_array_i32_reduce(&buf);
        let actual = cand.call_array_i32_reduce(&buf);
        if expected != actual {
            return VerificationReport::fail(
                b_run,
                f_run,
                passed,
                Counterexample {
                    case_name: format!("fuzz:{i}"),
                    case_index: b_run + i,
                    input_summary: format!("len={} {:?}", buf.len(), &buf[..buf.len().min(12)]),
                    expected_output: expected.to_string(),
                    actual_output: actual.to_string(),
                },
            );
        }
        passed += 1;
    }
    VerificationReport::pass(b_run, f_run)
}

fn verify_arena_bytes_transform(
    orig: &CompiledKernel,
    cand: &CompiledKernel,
    cfg: &VerifyConfig,
) -> VerificationReport {
    const SENTINEL: u8 = 0xA5;
    let boundary = build_bytes_boundary_inputs();
    let mut passed = 0usize;
    let mut b_run = 0usize;

    // Test every boundary input under 3 capacity regimes: generous, exact-fit, and tight overflow!
    for (name, buf) in &boundary {
        for (cap_tag, cap) in [
            ("generous", buf.len() * 2 + 16),
            ("exact", buf.len()),
            ("tight", buf.len() / 2),
        ] {
            b_run += 1;
            // Extra 16 trailing canary bytes catch any out-of-bounds write past `cap`!
            let mut out_orig = vec![SENTINEL; cap + 16];
            let mut out_cand = vec![SENTINEL; cap + 16];
            let r_orig = orig.call_arena_bytes_transform(buf, &mut out_orig[..cap]);
            let r_cand = cand.call_arena_bytes_transform(buf, &mut out_cand[..cap]);

            if r_orig != r_cand {
                return VerificationReport::fail(
                    b_run,
                    0,
                    passed,
                    Counterexample {
                        case_name: format!("boundary:{name}:{cap_tag}"),
                        case_index: b_run - 1,
                        input_summary: format!("in_len={} cap={cap}", buf.len()),
                        expected_output: format!("ret={r_orig}"),
                        actual_output: format!("ret={r_cand}"),
                    },
                );
            }
            if out_cand[cap..].iter().any(|&b| b != SENTINEL) {
                return VerificationReport::fail(
                    b_run,
                    0,
                    passed,
                    Counterexample {
                        case_name: format!("boundary:{name}:{cap_tag}:oob_canary"),
                        case_index: b_run - 1,
                        input_summary: format!("in_len={} cap={cap}", buf.len()),
                        expected_output: "canary_intact".into(),
                        actual_output: "buffer_overrun_past_cap".into(),
                    },
                );
            }
            if r_orig > 0 {
                let n = (r_orig as usize).min(cap);
                if out_orig[..n] != out_cand[..n] {
                    return VerificationReport::fail(
                        b_run,
                        0,
                        passed,
                        Counterexample {
                            case_name: format!("boundary:{name}:{cap_tag}:content"),
                            case_index: b_run - 1,
                            input_summary: format!("in_len={} cap={cap} written={n}", buf.len()),
                            expected_output: format!("{:?}", &out_orig[..n.min(16)]),
                            actual_output: format!("{:?}", &out_cand[..n.min(16)]),
                        },
                    );
                }
            }
            passed += 1;
        }
    }

    let mut rng = SplitMix64::new(cfg.seed ^ 0xA2EA);
    let mut f_run = 0usize;
    let max_len = cfg.max_fuzz_array_len.max(64);
    let mut input = Vec::with_capacity(max_len);
    for i in 0..cfg.fuzz_cases {
        f_run += 1;
        let len = (rng.next_u64() as usize) % (max_len + 1);
        input.clear();
        for _ in 0..len {
            input.push((rng.next_u64() & 0x7F) as u8);
        }
        let cap = if i % 7 == 0 { len / 2 } else { len * 2 + 8 };
        let mut out_orig = vec![SENTINEL; cap + 16];
        let mut out_cand = vec![SENTINEL; cap + 16];
        let r_orig = orig.call_arena_bytes_transform(&input, &mut out_orig[..cap]);
        let r_cand = cand.call_arena_bytes_transform(&input, &mut out_cand[..cap]);
        let ok_ret = r_orig == r_cand;
        let ok_canary = out_cand[cap..].iter().all(|&b| b == SENTINEL);
        let ok_bytes = if r_orig > 0 {
            let n = (r_orig as usize).min(cap);
            out_orig[..n] == out_cand[..n]
        } else {
            true
        };
        if !(ok_ret && ok_canary && ok_bytes) {
            return VerificationReport::fail(
                b_run,
                f_run,
                passed,
                Counterexample {
                    case_name: format!("fuzz:{i}"),
                    case_index: b_run + i,
                    input_summary: format!("in_len={len} cap={cap}"),
                    expected_output: format!("ret={r_orig}"),
                    actual_output: format!("ret={r_cand} canary_ok={ok_canary}"),
                },
            );
        }
        passed += 1;
    }
    VerificationReport::pass(b_run, f_run)
}
