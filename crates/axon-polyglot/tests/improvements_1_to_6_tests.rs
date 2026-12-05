use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use axon_polyglot::{
    compile_module_to_ptx, optimize_tier3c1_vec_f32, parse_python, BuildUnitSpec, LtoConfig,
    MetaBuildDriver, MetaBuildGraph, NativeLibrary, SuperoptBuildOptions,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_tmp_dir(tag: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "axon_polyglot_imp16_{}_{}_{}",
        tag,
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn test_improvement_2_superopt_lockfile_replay_and_ticket_emission() {
    let tmp = fresh_tmp_dir("imp2");

    let cached_c = r#"#include <stdint.h>
int64_t hot_score(const int64_t *a, int64_t n) {
    int64_t s = 0;
    for (int64_t i = 0; i < n; i++) {
        if (a[i] > 0) {
            s += a[i] * 3 + 7;
        }
    }
    return s;
}
"#;

    // Optimized branchless replacement (verified WrongAcc == 0 in lockfile)
    let optimized_c = r#"#include <stdint.h>
int64_t hot_score(const int64_t * __restrict__ a, int64_t n) {
    int64_t s = 0;
    for (int64_t i = 0; i < n; i++) {
        int64_t v = a[i];
        int64_t mask = -(int64_t)(v > 0);
        s += mask & (v * 3 + 7);
    }
    return s;
}
"#;

    let uncached_c = r#"#include <stdint.h>
int64_t cold_scale(int64_t x) {
    return x * 5 + 1;
}
"#;

    let lock_path = tmp.join("superopt.lock.json");
    let lock_json = serde_json::json!({
        "schema": "axon.superopt.lockfile/1",
        "entries": {
            "fake_sha_key_matches_by_fn_name": {
                "fn_name": "hot_score",
                "c_signature": "int64_t hot_score(const int64_t *a, int64_t n)",
                "source_lang": "c",
                "strategy": "BranchlessSelect",
                "candidate_source": optimized_c,
                "speedup_ratio": 2.40,
                "wrong_acc": 0
            },
            "poisoned_entry_must_never_be_replayed": {
                "fn_name": "cold_scale",
                "c_signature": "int64_t cold_scale(int64_t x)",
                "source_lang": "c",
                "strategy": "BrokenPass",
                "candidate_source": "#include <stdint.h>\nint64_t cold_scale(int64_t x) { return 999; }\n",
                "speedup_ratio": 10.0,
                "wrong_acc": 1
            }
        }
    });
    fs::write(&lock_path, serde_json::to_string_pretty(&lock_json).unwrap()).unwrap();

    let tickets_out = tmp.join("emitted_tickets.jsonl");

    let mut graph = MetaBuildGraph::new("superopt_replay_demo");
    graph.add_node(
        "c_cached",
        BuildUnitSpec::C {
            source: cached_c.to_string(),
        },
        vec![],
    );
    graph.add_node(
        "c_uncached",
        BuildUnitSpec::C {
            source: uncached_c.to_string(),
        },
        vec![],
    );

    let mut driver = MetaBuildDriver::new(tmp.join("cache"));
    driver.superopt = SuperoptBuildOptions {
        lockfile_path: Some(lock_path),
        emit_tickets_path: Some(tickets_out.clone()),
        min_locked_speedup: 1.05,
    };

    let receipt = driver.build(&graph).expect("superopt build");
    assert_eq!(
        receipt.superopt_lock_hits, 1,
        "only WrongAcc==0 hot_score must hit lockfile (poisoned cold_scale must be rejected)"
    );
    assert_eq!(
        receipt.superopt_substituted_fns,
        vec!["hot_score(2.40x:BranchlessSelect)".to_string()]
    );
    assert_eq!(
        receipt.superopt_tickets_emitted, 1,
        "uncached cold_scale must be emitted to superopt ticket queue"
    );

    let emitted = fs::read_to_string(&tickets_out).expect("read emitted tickets");
    assert!(emitted.contains("cold_scale"));
    assert!(!emitted.contains("hot_score"));

    // Verify native execution produces exact results (and poisoned cold_scale was NOT used!)
    let lib = NativeLibrary::load(&receipt.so_path).expect("load .so");
    let hot_score: unsafe extern "C" fn(*const i64, i64) -> i64 =
        unsafe { lib.get_symbol("hot_score") }.expect("sym hot_score");
    let cold_scale: unsafe extern "C" fn(i64) -> i64 =
        unsafe { lib.get_symbol("cold_scale") }.expect("sym cold_scale");

    let data = [-5_i64, 0, 2, 10, -1, 4];
    let got = unsafe { hot_score(data.as_ptr(), data.len() as i64) };
    let expected: i64 = data.iter().filter(|&&v| v > 0).map(|&v| v * 3 + 7).sum();
    assert_eq!(got, expected);
    assert_eq!(unsafe { cold_scale(7) }, 36);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_improvement_3_tier3c1_raii_vec_f32_superopt() {
    let naive_rust = r#"pub fn audio_gain_f32(samples: &[f32]) -> Vec<f32> {
    let mut out: Vec<f32> = Vec::new();
    for i in 0..samples.len() {
        out.push(samples[i] * 1.5 + 0.25);
    }
    out
}
"#;

    let rustc = LtoConfig::default().rustc_path;
    let outcome = optimize_tier3c1_vec_f32(&rustc, "audio_gain_f32", naive_rust, 1.05, 64, 15)
        .expect("tier3c1 superopt");
    assert_eq!(
        outcome.wrong_acc, 0,
        "Tier-3C-1 superopt MUST enforce WrongAcc == 0"
    );
    assert!(
        outcome.candidates_evaluated >= 1,
        "expected deterministic RAII candidates to be evaluated"
    );
    assert!(
        outcome.promoted,
        "expected Vec::with_capacity/slice candidate to beat naive Vec::new().push() with WrongAcc == 0 (got {:.3}x)",
        outcome.best_speedup
    );
    assert!(outcome.best_speedup >= 1.05);
    assert!(outcome.best_candidate_source.is_some());
}

#[test]
fn test_improvement_4_and_5_per_unit_bitcode_cache_and_native_cpu() {
    let tmp = fresh_tmp_dir("imp45");

    let cfg = LtoConfig::default();
    assert!(
        cfg.march_native,
        "Improvement #5: march_native must default to true (opt-out via --portable)"
    );

    let stable_c = r#"#include <stdint.h>
int64_t stable_helper(int64_t x) { return x * 11 + 3; }
"#;
    let editable_py_v1 = r#"
def py_top(x: int) -> int:
    return stable_helper(x) + 1
"#;
    let editable_py_v2 = r#"
def py_top(x: int) -> int:
    return stable_helper(x) + 2
"#;

    let driver = MetaBuildDriver::new(tmp.join("meta_cache"));

    // Build 1: cold compile -> stable_c compiled & stored in per-unit bitcode cache
    let mut g1 = MetaBuildGraph::new("inc_test");
    g1.add_node(
        "c_stable",
        BuildUnitSpec::C {
            source: stable_c.to_string(),
        },
        vec![],
    );
    g1.add_node(
        "py_main",
        BuildUnitSpec::Python {
            source: editable_py_v1.to_string(),
        },
        vec!["c_stable".into()],
    );
    let r1 = driver.build(&g1).expect("build 1");
    assert!(!r1.cache_hit);
    assert_eq!(r1.unit_cache_hits, 0);
    assert!(r1.unit_cache_misses >= 1);

    // Build 2: edit ONLY py_main -> whole-graph cache misses, but c_stable hits per-unit .bc cache!
    let mut g2 = MetaBuildGraph::new("inc_test");
    g2.add_node(
        "c_stable",
        BuildUnitSpec::C {
            source: stable_c.to_string(),
        },
        vec![],
    );
    g2.add_node(
        "py_main",
        BuildUnitSpec::Python {
            source: editable_py_v2.to_string(),
        },
        vec!["c_stable".into()],
    );
    let r2 = driver.build(&g2).expect("build 2");
    assert!(
        !r2.cache_hit,
        "whole-graph cache should miss when py_main changed"
    );
    assert!(
        r2.unit_cache_hits >= 1,
        "Improvement #4: unchanged C unit MUST hit per-unit bitcode cache (hits={}, misses={})",
        r2.unit_cache_hits,
        r2.unit_cache_misses
    );

    let lib = NativeLibrary::load(&r2.so_path).expect("load .so");
    let py_top: unsafe extern "C" fn(i64) -> i64 =
        unsafe { lib.get_symbol("py_top") }.expect("sym py_top");
    assert_eq!(unsafe { py_top(4) }, 4 * 11 + 3 + 2);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_improvement_6_nvptx_gpu_kernel_emission_from_polyir() {
    let py_gpu = r#"
@gpu_kernel
def vec_axpy_f32(a: float, x: list[float], y: list[float], out: list[float], n: int) -> None:
    i: int = global_id_x()
    if i < n:
        out[i] = a * x[i] + y[i]
"#;

    let module = parse_python("gpu_axpy", py_gpu).expect("parse @gpu_kernel python");
    assert_eq!(module.functions.len(), 1);
    assert!(module.functions[0].gpu_kernel);

    let artifact = compile_module_to_ptx(&module, "sm_120").expect("compile PolyIR -> PTX");
    assert!(
        artifact.ptx_source.contains(".version"),
        "expected valid PTX .version header"
    );
    assert!(
        artifact.ptx_source.contains(".target sm_"),
        "expected valid PTX .target directive"
    );
    assert!(
        artifact.ptx_source.contains(".visible .entry vec_axpy_f32"),
        "expected PTX kernel entry point:\n{}",
        artifact.ptx_source
    );
    assert!(
        artifact.ptx_source.contains("%tid.x")
            && artifact.ptx_source.contains("%ctaid.x")
            && artifact.ptx_source.contains("%ntid.x"),
        "expected NVPTX thread/block coordinate registers in PTX:\n{}",
        artifact.ptx_source
    );
    assert_eq!(artifact.kernel_names, vec!["vec_axpy_f32".to_string()]);

    // Also test CLI `axon-polyglot emit-ptx` smoke test
    let tmp = fresh_tmp_dir("imp6");
    let src_path = tmp.join("axpy.py");
    let ptx_out = tmp.join("axpy.ptx");
    fs::write(&src_path, py_gpu).unwrap();

    let bin = env!("CARGO_BIN_EXE_axon-polyglot");
    let out = Command::new(bin)
        .args([
            "emit-ptx",
            src_path.to_str().unwrap(),
            "--sm",
            "sm_120",
            "--output",
            ptx_out.to_str().unwrap(),
        ])
        .output()
        .expect("run axon-polyglot emit-ptx");
    assert!(
        out.status.success(),
        "emit-ptx CLI failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let ptx_disk = fs::read_to_string(&ptx_out).expect("read ptx");
    assert!(ptx_disk.contains(".visible .entry vec_axpy_f32"));

    let _ = fs::remove_dir_all(&tmp);
}
