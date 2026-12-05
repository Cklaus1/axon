use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use axon_polyglot::{
    compile_module_to_ptx, gc_cache, inspect_cache, parse_python, verify_ptx_with_ptxas,
    BuildUnitSpec, LtoConfig, MetaBuildDriver, MetaBuildGraph, NativeLibrary,
    SuperoptBuildOptions,
};

static WAVE3_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_tmp_dir(tag: &str) -> PathBuf {
    let seq = WAVE3_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "axon_wave3_{}_{}_{}",
        tag,
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn test_wave3_2_cargo_free_external_rlib_crate_linking() {
    let tmp = fresh_tmp_dir("w3_rlib");
    let rlib_pool = tmp.join("rlib_pool");
    fs::create_dir_all(&rlib_pool).unwrap();

    // Build a standalone external crate `.rlib` directly with rustc (simulating a shared rlib pool)
    let dep_rs = tmp.join("dep_math.rs");
    fs::write(
        &dep_rs,
        r#"
pub fn affine_mix(a: i64, b: i64) -> i64 {
    a * 17 + b * 3 + 5
}
"#,
    )
    .unwrap();
    let dep_rlib = rlib_pool.join("libaxon_demo_dep-0123456789abcdef.rlib");
    let rustc = LtoConfig::default().rustc_path;
    let out = Command::new(&rustc)
        .args([
            "--edition=2021",
            "--crate-type=rlib",
            "--crate-name=axon_demo_dep",
            "-C",
            "opt-level=3",
        ])
        .arg(&dep_rs)
        .arg("-o")
        .arg(&dep_rlib)
        .output()
        .expect("build demo rlib");
    assert!(
        out.status.success(),
        "failed to compile demo rlib: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // Compile a zero-Cargo Rust binary + Python unit that imports `axon_demo_dep::affine_mix`
    // purely via `--rlib-dir` discovery (zero Cargo.toml / Cargo.lock / target/)!
    let py_unit = r#"
def py_double(x: int) -> int:
    return x * 2
"#;
    let rs_main = r#"
extern "C" {
    fn py_double(x: i64) -> i64;
}

fn main() {
    let d = unsafe { py_double(4) };
    let v = axon_demo_dep::affine_mix(d, 10);
    println!("{v}");
}
"#;

    let mut graph = MetaBuildGraph::new("rlib_linked_app");
    graph.add_node("py_u", BuildUnitSpec::Python { source: py_unit.into() }, vec![]);
    graph.add_node("rs_main", BuildUnitSpec::Rust { source: rs_main.into() }, vec!["py_u".into()]);

    let mut driver = MetaBuildDriver::new(tmp.join("cache"));
    driver.lto_config.rust_rlib_dirs = vec![rlib_pool];
    let bin_path = tmp.join("rlib_app");
    let rec = driver
        .build_with_options(&graph, &[], true, Some(&bin_path))
        .expect("build with rlib_dir");
    assert!(rec.so_path.is_file());

    let run = Command::new(&bin_path).output().expect("run rlib_app");
    assert!(run.status.success());
    // py_double(4) = 8; affine_mix(8, 10) = 8*17 + 10*3 + 5 = 136 + 30 + 5 = 171
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "171");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_wave3_3_nvptx_shared_memory_and_warp_shuffle_reduction() {
    let py_reduce_gpu = r#"
@gpu_kernel
def warp_block_reduce_f32(inp: list[f32], out: list[f32], n: int) -> None:
    tid: int = thread_id_x()
    gid: int = global_id_x()
    val: f32 = 0.0
    if gid < n:
        val = inp[gid]
    shared_f32_store(tid, val)
    sync_threads()
    loaded: f32 = shared_f32_load(tid)
    s1: f32 = loaded + warp_shfl_down_f32(loaded, 16)
    s2: f32 = s1 + warp_shfl_down_f32(s1, 8)
    s3: f32 = s2 + warp_shfl_down_f32(s2, 4)
    if tid == 0:
        out[block_id_x()] = s3
"#;

    let module = parse_python("gpu_reduce", py_reduce_gpu).expect("parse gpu reduction");
    let artifact = compile_module_to_ptx(&module, "sm_120").expect("compile reduction PTX");

    assert!(artifact.ptx_source.contains(".visible .entry warp_block_reduce_f32"));
    assert!(
        artifact.ptx_source.contains(".shared ")
            && (artifact.ptx_source.contains("ld.shared.b32")
                || artifact.ptx_source.contains("ld.shared.f32"))
            && (artifact.ptx_source.contains("st.shared.b32")
                || artifact.ptx_source.contains("st.shared.f32")),
        "expected NVPTX addrspace(3) shared memory declaration + ld/st.shared:\n{}",
        artifact.ptx_source
    );
    assert!(
        artifact.ptx_source.contains("shfl.sync.down.b32"),
        "expected NVPTX warp shuffle shfl.sync.down.b32:\n{}",
        artifact.ptx_source
    );
    assert!(artifact.ptx_source.contains("bar.sync"));

    let stats = verify_ptx_with_ptxas(&artifact.ptx_source, &artifact.sm_arch).expect("verify ptx");
    assert!(stats.syntax_ok);
    assert!(stats.has_barrier);
    assert_eq!(
        stats.shared_mem_bytes, 4096,
        "1024 x f32 shared array must report 4096 bytes smem"
    );
}

#[test]
fn test_wave3_4_typescript_superopt_symmetry_and_cache_gc() {
    let tmp = fresh_tmp_dir("w3_ts_gc");

    let ts_hit = r#"
export function ts_quad(x: number): number {
    return x + x + x + x;
}
"#;
    let ts_miss = r#"
export function ts_uncached(x: number): number {
    return x * 7 + 2;
}
"#;
    let c_winner = "#include <stdint.h>\ndouble ts_quad(double x) { return x * 4.0; }\n";

    let lock_path = tmp.join("superopt.lock.json");
    fs::write(
        &lock_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "schema": "axon.superopt.lockfile/1",
            "entries": {
                "ts_entry": {
                    "fn_name": "ts_quad",
                    "c_signature": "double ts_quad(double x)",
                    "source_lang": "c",
                    "strategy": "StrengthReduceMul4",
                    "candidate_source": c_winner,
                    "speedup_ratio": 2.15,
                    "wrong_acc": 0
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let tickets_out = tmp.join("ts_tickets.jsonl");

    let mut graph = MetaBuildGraph::new("ts_superopt");
    graph.add_node("ts_hit", BuildUnitSpec::TypeScript { source: ts_hit.into() }, vec![]);
    graph.add_node("ts_miss", BuildUnitSpec::TypeScript { source: ts_miss.into() }, vec![]);

    let cache_dir = tmp.join("cache");
    let mut driver = MetaBuildDriver::new(&cache_dir);
    driver.superopt = SuperoptBuildOptions {
        lockfile_path: Some(lock_path),
        emit_tickets_path: Some(tickets_out.clone()),
        min_locked_speedup: 1.05,
    };

    let rec = driver.build(&graph).expect("build ts superopt");
    assert_eq!(rec.superopt_lock_hits, 1);
    assert_eq!(rec.superopt_tickets_emitted, 1);
    let emitted = fs::read_to_string(&tickets_out).unwrap();
    assert!(emitted.contains("ts_uncached"));
    assert!(emitted.contains("polybuild-ts-"));

    let lib = NativeLibrary::load(&rec.so_path).expect("load .so");
    let ts_quad: unsafe extern "C" fn(f64) -> f64 =
        unsafe { lib.get_symbol("ts_quad") }.expect("sym ts_quad");
    assert!((unsafe { ts_quad(5.5) } - 22.0).abs() < 1e-9);

    // Verify cache stats & LRU GC (`axon-polyglot cache stats|gc`)
    let st = inspect_cache(&cache_dir);
    assert!(st.total_bytes > 0);
    assert!(st.graph_entries >= 1);

    let gc_rep = gc_cache(&cache_dir, 0).expect("gc cache to 0 bytes");
    assert!(gc_rep.freed_bytes > 0);
    assert!(gc_rep.removed_entries >= 1);
    assert_eq!(gc_rep.remaining_bytes, 0);

    let _ = fs::remove_dir_all(&tmp);
}
