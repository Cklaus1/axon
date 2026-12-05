use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!("axon_meta_cli_{tag}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn test_one_command_cargo_free_rust_python_meta_exec_standalone_binary() {
    let dir = temp_dir("bin");
    let cache_dir = dir.join("cache");
    let out_bin = dir.join("my_app");

    // 1. Compile-time `.meta` script executed under deny-all sandbox (`forge.meta.execute`):
    //    generates a native function `meta_bonus(x) -> x * 10` at compile time with ZERO disk writes!
    let meta_path = dir.join("gen.meta");
    fs::write(
        &meta_path,
        r#"
let h = forge.meta.generate_code(
    "meta_bonus.py",
    "def meta_bonus(x: int) -> int:\n    return x * 10\n"
);
return h;
"#,
    )
    .unwrap();

    // 2. Python helper calling the compile-time `.meta`-generated function!
    let py_path = dir.join("helper.py");
    fs::write(
        &py_path,
        r#"
@extern
def meta_bonus(x: int) -> int: ...

def py_compute(x: int) -> int:
    return meta_bonus(x) + 7
"#,
    )
    .unwrap();

    // 3. Cargo-free standalone Rust program with `fn main()` calling `py_compute`!
    //    NO Cargo.toml, NO Cargo.lock, NO target/ directory!
    let rs_path = dir.join("app.rs");
    fs::write(
        &rs_path,
        r#"
extern "C" {
    fn py_compute(x: i64) -> i64;
}

fn main() {
    let ans = unsafe { py_compute(4) };
    println!("AXON_CARGO_FREE_META_OK={ans}");
}
"#,
    )
    .unwrap();

    let bin_exe = env!("CARGO_BIN_EXE_axon-polyglot");

    // Cold one-command build: `.meta` + `.py` + `.rs` -> standalone native Linux ELF binary!
    let build1 = Command::new(bin_exe)
        .arg("build")
        .arg(&rs_path)
        .arg(&py_path)
        .arg("--meta")
        .arg(&meta_path)
        .arg("--phase")
        .arg("typed")
        .arg("--workspace")
        .arg(&dir)
        .arg("--cache-dir")
        .arg(&cache_dir)
        .arg("--bin")
        .arg("-o")
        .arg(&out_bin)
        .arg("--json")
        .output()
        .expect("failed to execute axon-polyglot build");

    assert!(
        build1.status.success(),
        "cold build failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&build1.stdout),
        String::from_utf8_lossy(&build1.stderr)
    );
    let rec1: Value = serde_json::from_slice(&build1.stdout).expect("valid JSON receipt");
    assert_eq!(rec1["cache_hit"], Value::Bool(false));
    assert_eq!(rec1["emit_executable"], Value::Bool(true));
    assert_eq!(rec1["meta_exec_receipt_digests"].as_array().unwrap().len(), 1);
    assert!(out_bin.is_file());

    // Confirm ZERO Cargo scaffolding files exist anywhere in the project directory!
    assert!(!dir.join("Cargo.toml").exists());
    assert!(!dir.join("Cargo.lock").exists());
    assert!(!dir.join("target").exists());

    // Execute the compiled standalone Rust+Python+Meta-Exec native binary!
    let run_out = Command::new(&out_bin)
        .output()
        .expect("failed to execute compiled Cargo-free binary");
    assert!(run_out.status.success());
    let stdout = String::from_utf8_lossy(&run_out.stdout);
    // meta_bonus(4) + 7 = 4 * 10 + 7 = 47
    assert!(
        stdout.contains("AXON_CARGO_FREE_META_OK=47"),
        "unexpected binary stdout: {stdout}"
    );

    // Warm repeat build -> instant content-addressed cache hit (for both meta-exec and native binary)!
    let build2 = Command::new(bin_exe)
        .arg("build")
        .arg(&rs_path)
        .arg(&py_path)
        .arg("--meta")
        .arg(&meta_path)
        .arg("--phase")
        .arg("typed")
        .arg("--workspace")
        .arg(&dir)
        .arg("--cache-dir")
        .arg(&cache_dir)
        .arg("--bin")
        .arg("-o")
        .arg(&out_bin)
        .arg("--json")
        .output()
        .expect("failed to execute warm axon-polyglot build");
    assert!(build2.status.success());
    let rec2: Value = serde_json::from_slice(&build2.stdout).expect("valid warm JSON receipt");
    assert_eq!(rec2["cache_hit"], Value::Bool(true));
    assert_eq!(rec2["meta_exec_cache_hits"].as_u64().unwrap(), 1);
    println!(
        "[Unified CLI Meta-Build] cold={:.1}ms -> warm={:.2}ms | receipt={}",
        rec1["wall_ms"].as_f64().unwrap(),
        rec2["wall_ms"].as_f64().unwrap(),
        rec1["meta_exec_receipt_digests"][0].as_str().unwrap()
    );

    let _ = fs::remove_dir_all(&dir);
}
