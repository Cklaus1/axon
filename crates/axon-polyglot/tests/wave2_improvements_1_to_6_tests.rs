use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use axon_polyglot::{
    compile_module_to_ptx, optimize_tier3c1_auto, parse_python, verify_ptx_with_ptxas,
    BuildUnitSpec, LtoConfig, LtoMode, LtoPipeline, MetaBuildDriver, MetaBuildGraph, NativeLibrary,
    SourceUnit, SuperoptBuildOptions,
};

static WAVE2_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_tmp_dir(tag: &str) -> PathBuf {
    let seq = WAVE2_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "axon_wave2_{}_{}_{}",
        tag,
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn test_wave2_1_parallel_units_and_bin_unit_cache() {
    let tmp = fresh_tmp_dir("w2_1");

    let c1 = "#include <stdint.h>\nint64_t helper_a(int64_t x) { return x * 3 + 1; }\n";
    let c2 = "#include <stdint.h>\nint64_t helper_b(int64_t x) { return x * 5 - 2; }\n";
    let main_v1 = r#"#include <stdint.h>
#include <stdio.h>
extern int64_t helper_a(int64_t);
extern int64_t helper_b(int64_t);
int main(void) {
    printf("%lld\n", (long long)(helper_a(10) + helper_b(10)));
    return 0;
}
"#;
    let main_v2 = r#"#include <stdint.h>
#include <stdio.h>
extern int64_t helper_a(int64_t);
extern int64_t helper_b(int64_t);
int main(void) {
    printf("%lld\n", (long long)(helper_a(10) + helper_b(10) + 100));
    return 0;
}
"#;

    let driver = MetaBuildDriver::new(tmp.join("cache"));

    let mut g1 = MetaBuildGraph::new("par_bin");
    g1.add_node("c1", BuildUnitSpec::C { source: c1.into() }, vec![]);
    g1.add_node("c2", BuildUnitSpec::C { source: c2.into() }, vec![]);
    g1.add_node("main", BuildUnitSpec::C { source: main_v1.into() }, vec!["c1".into(), "c2".into()]);

    let bin1 = tmp.join("app1");
    let r1 = driver
        .build_with_options(&g1, &[], true, Some(&bin1))
        .expect("bin build 1");
    assert!(!r1.cache_hit);
    assert_eq!(r1.unit_cache_hits, 0);
    assert_eq!(r1.unit_cache_misses, 3);

    // Edit ONLY main -> c1 & c2 MUST hit per-unit bitcode cache in --bin mode!
    let mut g2 = MetaBuildGraph::new("par_bin");
    g2.add_node("c1", BuildUnitSpec::C { source: c1.into() }, vec![]);
    g2.add_node("c2", BuildUnitSpec::C { source: c2.into() }, vec![]);
    g2.add_node("main", BuildUnitSpec::C { source: main_v2.into() }, vec!["c1".into(), "c2".into()]);

    let bin2 = tmp.join("app2");
    let r2 = driver
        .build_with_options(&g2, &[], true, Some(&bin2))
        .expect("bin build 2");
    assert!(!r2.cache_hit);
    assert_eq!(
        r2.unit_cache_hits, 2,
        "2 unchanged C units must hit unit_bc_cache in --bin mode"
    );
    assert_eq!(r2.unit_cache_misses, 1);

    let out = Command::new(&bin2).output().expect("run bin2");
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "179");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_wave2_2_superopt_replay_for_rust_and_python_units() {
    let tmp = fresh_tmp_dir("w2_2");

    let rust_slow = r#"pub fn rs_gain(x: i64) -> i64 {
    let mut acc: i64 = 0;
    for _ in 0..4 {
        acc += x;
    }
    acc
}
"#;
    let rust_fast = r#"pub fn rs_gain(x: i64) -> i64 {
    x * 4
}
"#;

    let py_slow = r#"
def py_triple(x: int) -> int:
    return x + x + x
"#;
    let py_fast_c = "#include <stdint.h>\nint64_t py_triple(int64_t x) { return x * 3; }\n";

    let py_uncached = r#"
def py_uncached_sq(x: int) -> int:
    return x * x + 1
"#;

    let lock_path = tmp.join("superopt.lock.json");
    let lock_json = serde_json::json!({
        "schema": "axon.superopt.lockfile/1",
        "entries": {
            "rust_entry": {
                "fn_name": "rs_gain",
                "c_signature": "pub fn rs_gain(x: i64) -> i64",
                "source_lang": "rust",
                "strategy": "ClosedFormMul4",
                "candidate_source": rust_fast,
                "speedup_ratio": 3.20,
                "wrong_acc": 0
            },
            "py_c_entry": {
                "fn_name": "py_triple",
                "c_signature": "int64_t py_triple(int64_t x)",
                "source_lang": "c",
                "strategy": "StrengthReduce",
                "candidate_source": py_fast_c,
                "speedup_ratio": 1.85,
                "wrong_acc": 0
            }
        }
    });
    fs::write(&lock_path, serde_json::to_string_pretty(&lock_json).unwrap()).unwrap();
    let tickets_out = tmp.join("tickets.jsonl");

    let mut graph = MetaBuildGraph::new("rust_py_superopt");
    graph.add_node("rs_unit", BuildUnitSpec::Rust { source: rust_slow.into() }, vec![]);
    graph.add_node("py_hit", BuildUnitSpec::Python { source: py_slow.into() }, vec![]);
    graph.add_node("py_miss", BuildUnitSpec::Python { source: py_uncached.into() }, vec![]);

    let mut driver = MetaBuildDriver::new(tmp.join("cache"));
    driver.superopt = SuperoptBuildOptions {
        lockfile_path: Some(lock_path),
        emit_tickets_path: Some(tickets_out.clone()),
        min_locked_speedup: 1.05,
    };

    let receipt = driver.build(&graph).expect("build rust+py superopt");
    assert_eq!(
        receipt.superopt_lock_hits, 2,
        "both Rust and Python units must replay verified WrongAcc==0 lockfile winners"
    );
    assert_eq!(
        receipt.superopt_tickets_emitted, 1,
        "uncached py_uncached_sq must emit an LLVM-IR ticket"
    );
    let emitted = fs::read_to_string(&tickets_out).expect("read tickets");
    assert!(emitted.contains("py_uncached_sq"));
    assert!(emitted.contains("\"source_lang\":\"llvm_ir\""));

    let lib = NativeLibrary::load(&receipt.so_path).expect("load .so");
    let rs_gain: unsafe extern "C" fn(i64) -> i64 =
        unsafe { lib.get_symbol("rs_gain_cabi") }.expect("rs_gain_cabi");
    let py_triple: unsafe extern "C" fn(i64) -> i64 =
        unsafe { lib.get_symbol("py_triple") }.expect("py_triple");
    let py_sq: unsafe extern "C" fn(i64) -> i64 =
        unsafe { lib.get_symbol("py_uncached_sq") }.expect("py_uncached_sq");

    assert_eq!(unsafe { rs_gain(9) }, 36);
    assert_eq!(unsafe { py_triple(11) }, 33);
    assert_eq!(unsafe { py_sq(6) }, 37);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_wave2_3_tier3c1_bytes_vec_and_mut_f32_families() {
    let rustc = LtoConfig::default().rustc_path;

    // 1. Standalone (&[u8]) -> Vec<u8> byte transform
    let bytes_naive = r#"pub fn xor_mask_bytes(data: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    for i in 0..data.len() {
        out.push(data[i] ^ 0x5Au8);
    }
    out
}
"#;
    let out_bytes =
        optimize_tier3c1_auto(&rustc, "xor_mask_bytes", bytes_naive, 1.05, 64, 12)
            .expect("tier3c1 bytes vec");
    assert_eq!(out_bytes.wrong_acc, 0);
    assert!(
        out_bytes.promoted && out_bytes.best_speedup >= 1.05,
        "expected PreSizedBytesSliceWrite to beat naive Vec::new().push() (got {:.3}x)",
        out_bytes.best_speedup
    );

    // 2. Standalone (&mut [f32]) in-place slice mutator
    let mut_naive = r#"pub fn relu_scale_inplace(xs: &mut [f32]) {
    for i in 0..xs.len() {
        if xs[i] < 0.0 { xs[i] = 0.0; }
        xs[i] = xs[i] * 2.0 + 0.5;
    }
}
"#;
    let out_mut =
        optimize_tier3c1_auto(&rustc, "relu_scale_inplace", mut_naive, 0.50, 64, 8)
            .expect("tier3c1 mut f32");
    assert_eq!(out_mut.wrong_acc, 0);
    assert!(out_mut.candidates_evaluated >= 1);
    assert!(
        out_mut
            .reports
            .iter()
            .all(|(_, r)| r.passed && r.wrong_acc == 0),
        "all mut f32 candidates must pass WrongAcc == 0 differential verification"
    );
}

#[test]
fn test_wave2_4_zero_call_rust_slice_inlining_via_flat_abi() {
    let tmp = fresh_tmp_dir("w2_4");

    let rust_slice_src = r#"
pub fn rust_sum_scaled_f32(xs: &[f32]) -> f32 {
    let mut acc: f32 = 0.0;
    for &v in xs {
        acc += v * 2.0 + 1.0;
    }
    acc
}
"#;

    let py_caller_src = r#"
@extern
def rust_sum_scaled_f32_cabi(xs: Slice[f32]) -> f32: ...

def py_slice_pipeline(xs: Slice[f32]) -> f32:
    return rust_sum_scaled_f32_cabi(xs) + 3.5
"#;

    let units = vec![
        SourceUnit::Rust {
            name: "rust_slice".into(),
            source: rust_slice_src.into(),
        },
        SourceUnit::Python {
            name: "py_caller".into(),
            source: py_caller_src.into(),
        },
    ];

    let so_path = tmp.join("libflat_inline.so");
    let pipeline = LtoPipeline::default_host();
    let artifact = pipeline
        .compile_and_link(&units, &tmp.join("work"), &so_path)
        .expect("compile flat slice LTO");

    // Verify IR upgraded `_cabi(slice)` -> `_flat(ptr, len)` automatically!
    assert!(
        artifact.emitted_llvm_ir.contains("@rust_sum_scaled_f32_flat"),
        "expected PolyIR to auto-upgrade slice trampoline call to flat ABI:\n{}",
        artifact.emitted_llvm_ir
    );

    // Verify 100% ZERO-CALL INLINING of the Rust slice function inside py_slice_pipeline!
    let calls = artifact
        .inline_report
        .remaining_calls
        .get("py_slice_pipeline")
        .cloned()
        .unwrap_or_default();
    assert!(
        artifact
            .inline_report
            .is_inlined("py_slice_pipeline", "rust_sum_scaled_f32_flat")
            && artifact
                .inline_report
                .is_inlined("py_slice_pipeline", "rust_sum_scaled_f32_cabi")
            && calls.is_empty(),
        "Improvement #4: expected 100% zero-call inlining of Rust slice fn into Python caller! remaining_calls={calls:?}"
    );

    // Execute natively and verify bit-exact result!
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SliceF32 {
        ptr: *const f32,
        len: i64,
    }
    let lib = NativeLibrary::load(&so_path).expect("load .so");
    let py_fn: unsafe extern "C" fn(SliceF32) -> f32 =
        unsafe { lib.get_symbol("py_slice_pipeline") }.expect("sym py_slice_pipeline");
    let data = [1.0f32, 2.5, -0.5, 4.0];
    let got = unsafe {
        py_fn(SliceF32 {
            ptr: data.as_ptr(),
            len: data.len() as i64,
        })
    };
    let expected: f32 = data.iter().map(|&v| v * 2.0 + 1.0).sum::<f32>() + 3.5;
    assert!((got - expected).abs() < 1e-5, "got={got} expected={expected}");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_wave2_5_nvptx_2d_barrier_f32_intrinsics_and_verify_ptx() {
    let py_gpu_2d = r#"
@gpu_kernel
def fused_2d_norm(x: list[f32], y: list[f32], out: list[f32], w: int, h: int) -> None:
    col: int = global_id_x()
    row: int = global_id_y()
    sync_threads()
    if col < w and row < h:
        idx: int = row * w + col
        v: f32 = fma_f32(x[idx], y[idx], 1.0)
        e: f32 = exp2_f32(v)
        out[idx] = rsqrt_f32(e)
"#;

    let module = parse_python("gpu_2d", py_gpu_2d).expect("parse 2D gpu kernel");
    let artifact = compile_module_to_ptx(&module, "sm_120").expect("compile 2D PTX");

    assert!(artifact.ptx_source.contains(".visible .entry fused_2d_norm"));
    assert!(
        artifact.ptx_source.contains("%tid.y") && artifact.ptx_source.contains("%ctaid.y"),
        "expected 2D Y-dimension thread/block coordinates in PTX:\n{}",
        artifact.ptx_source
    );
    assert!(
        artifact.ptx_source.contains("bar.sync"),
        "expected bar.sync barrier instruction in PTX:\n{}",
        artifact.ptx_source
    );
    assert!(
        artifact.ptx_source.contains("fma.rn.f32") && artifact.ptx_source.contains("ex2.approx.f32"),
        "expected native f32 FMA and exp2 PTX instructions:\n{}",
        artifact.ptx_source
    );

    let stats = verify_ptx_with_ptxas(&artifact.ptx_source, &artifact.sm_arch).expect("verify ptx");
    assert!(stats.syntax_ok);
    assert_eq!(stats.entry_count, 1);
    assert!(stats.has_barrier);
    assert!(stats.virtual_reg_count > 0);

    // CLI `--verify-ptx` check
    let tmp = fresh_tmp_dir("w2_5");
    let py_path = tmp.join("k2d.py");
    fs::write(&py_path, py_gpu_2d).unwrap();
    let bin = env!("CARGO_BIN_EXE_axon-polyglot");
    let out = Command::new(bin)
        .args(["emit-ptx", py_path.to_str().unwrap(), "--sm", "sm_120", "--verify-ptx"])
        .output()
        .expect("run emit-ptx --verify-ptx");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let parsed: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("valid JSON stats from --verify-ptx");
    assert_eq!(parsed["syntax_ok"], true);
    assert_eq!(parsed["has_barrier"], true);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_wave2_6_thin_lto_and_pgo_auto_pipeline() {
    let tmp = fresh_tmp_dir("w2_6");

    let py_hot = r#"
def hot_accum(n: int) -> int:
    s: int = 0
    for i in range(n):
        if i % 4 == 0:
            s += i * 3 + 1
        else:
            s += i
    return s
"#;
    let c_main = r#"#include <stdint.h>
#include <stdio.h>
extern int64_t hot_accum(int64_t n);
int main(void) {
    printf("%lld\n", (long long)hot_accum(2000));
    return 0;
}
"#;

    let mut graph = MetaBuildGraph::new("thin_pgo_demo");
    graph.add_node("py_hot", BuildUnitSpec::Python { source: py_hot.into() }, vec![]);
    graph.add_node("c_main", BuildUnitSpec::C { source: c_main.into() }, vec!["py_hot".into()]);

    // 1. ThinLTO build
    let mut thin_driver = MetaBuildDriver::new(tmp.join("thin_cache"));
    thin_driver.lto_config.lto_mode = LtoMode::Thin;
    let thin_bin = tmp.join("thin_app");
    let thin_rec = thin_driver
        .build_with_options(&graph, &[], true, Some(&thin_bin))
        .expect("ThinLTO bin build");
    assert!(thin_rec.so_path.is_file());
    let thin_out = Command::new(&thin_bin).output().expect("run thin_bin");
    assert!(thin_out.status.success());
    let expected_str = String::from_utf8_lossy(&thin_out.stdout).trim().to_string();
    assert!(!expected_str.is_empty());

    // 2. One-command PGO auto build (instrument -> run -> llvm-profdata merge -> rebuild)
    let pgo_driver = MetaBuildDriver::new(tmp.join("pgo_cache"));
    let pgo_bin = tmp.join("pgo_app");
    let (pgo_rec, profdata_path) = pgo_driver
        .build_with_pgo_auto(&graph, &[], true, Some(&pgo_bin), "{bin}")
        .expect("build_with_pgo_auto");
    assert!(profdata_path.is_file(), "expected merged .profdata file");
    assert!(pgo_rec.so_path.is_file());

    let pgo_out = Command::new(&pgo_bin).output().expect("run pgo_bin");
    assert!(pgo_out.status.success());
    assert_eq!(String::from_utf8_lossy(&pgo_out.stdout).trim(), expected_str);

    let _ = fs::remove_dir_all(&tmp);
}
