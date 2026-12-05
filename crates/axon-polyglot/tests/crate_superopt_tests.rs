use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use axon_polyglot::{optimize_crate_function_inplace, synthesize_crate_rust_candidates};

static CRATE_SO_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_tmp_dir(tag: &str) -> PathBuf {
    let seq = CRATE_SO_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "axon_crate_so_test_{}_{}_{}",
        tag,
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn test_whole_crate_inplace_superopt_self_method_wrong_acc_zero() {
    let tmp = fresh_tmp_dir("self_method");
    let src_dir = tmp.join("src");
    fs::create_dir_all(&src_dir).unwrap();

    fs::write(
        tmp.join("Cargo.toml"),
        r#"[package]
name = "demo_self_crate"
version = "0.1.0"
edition = "2021"
"#,
    )
    .unwrap();

    let baseline_method = r#"    pub fn apply_gain(&self, samples: &[f32]) -> Vec<f32> {
        let mut out: Vec<f32> = Vec::new();
        for i in 0..samples.len() {
            out.push(samples[i] * self.gain + self.bias);
        }
        out
    }"#;

    let lib_rs = format!(
        r#"pub struct AudioFilter {{
    pub gain: f32,
    pub bias: f32,
}}

impl AudioFilter {{
{baseline_method}
}}

#[cfg(test)]
mod tests {{
    use super::*;

    #[test]
    fn test_apply_gain_exact_and_heavy() {{
        let f = AudioFilter {{ gain: 1.75, bias: -0.25 }};
        let small = [0.0f32, 1.0, -2.0, 4.0];
        let got = f.apply_gain(&small);
        assert_eq!(got, vec![-0.25, 1.5, -3.75, 6.75]);

        // Heavy workload so ABBA timing measures real method throughput cleanly
        let big: Vec<f32> = (0..65_536).map(|i| (i as f32) * 0.001 - 16.0).collect();
        let mut acc = 0.0f64;
        for _ in 0..40 {{
            let y = f.apply_gain(std::hint::black_box(&big));
            acc += y[0] as f64 + y[y.len() - 1] as f64;
        }}
        assert!(acc.is_finite());
    }}
}}
"#
    );

    let lib_path = src_dir.join("lib.rs");
    fs::write(&lib_path, &lib_rs).unwrap();

    let cands = synthesize_crate_rust_candidates(baseline_method);
    assert!(
        cands.iter().any(|(name, _)| name == "CratePreSizedVecSliceWrite"),
        "expected CratePreSizedVecSliceWrite candidate for &self method, got: {:?}",
        cands.iter().map(|(n, _)| n).collect::<Vec<_>>()
    );

    let outcome = optimize_crate_function_inplace(
        &tmp,
        "demo_self_crate",
        &lib_path,
        "apply_gain",
        baseline_method,
        1.15,
        5,
    )
    .expect("crate-superopt on &self method");

    // 1. Live source file MUST remain 100% untouched!
    assert_eq!(
        fs::read_to_string(&lib_path).unwrap(),
        lib_rs,
        "crate-superopt MUST NEVER mutate the live workspace!"
    );

    // 2. Zero-tolerance equivalence (WrongAcc == 0) + real speedup promotion!
    assert_eq!(outcome.wrong_acc, 0);
    assert_eq!(outcome.baseline_tests_passed, 1);
    assert!(outcome.candidates_evaluated >= 2);
    assert!(
        outcome
            .reports
            .iter()
            .all(|r| r.compiled && r.passed && r.wrong_acc == 0),
        "all synthesized crate candidates must compile and pass crate tests: {:?}",
        outcome.reports
    );
    assert!(
        outcome.promoted && outcome.best_speedup >= 1.15,
        "expected verified speedup >= 1.15x on &self Vec::new().push() method, got {:.3}x (reports: {:?})",
        outcome.best_speedup,
        outcome.reports
    );
    assert!(outcome.best_candidate_source.is_some());

    let _ = fs::remove_dir_all(&tmp);
}
