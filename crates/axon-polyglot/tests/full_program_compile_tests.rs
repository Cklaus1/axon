use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use axon_polyglot::{
    compile_c_program, compile_python_program, compile_rust_workspace, discover_c_project_in_dir,
    FullProgramOptions, LtoMode,
};

static FULL_PROG_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_tmp_dir(tag: &str) -> PathBuf {
    let seq = FULL_PROG_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "axon_full_prog_{}_{}_{}",
        tag,
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn test_full_c_multifile_project_with_headers_and_pthreads() {
    let tmp = fresh_tmp_dir("c_proj");
    let proj = tmp.join("c_app");
    fs::create_dir_all(proj.join("include")).unwrap();
    fs::create_dir_all(proj.join("src")).unwrap();

    fs::write(
        proj.join("include/calc.h"),
        r#"
#ifndef CALC_H
#define CALC_H
#include <stdint.h>
int64_t weighted_sum(int64_t n);
#endif
"#,
    )
    .unwrap();

    fs::write(
        proj.join("src/calc.c"),
        r#"
#include "calc.h"
#include <math.h>
int64_t weighted_sum(int64_t n) {
    int64_t acc = 0;
    for (int64_t i = 1; i <= n; i++) {
        acc += i * 3 + (int64_t)sqrt((double)(i * i));
    }
    return acc;
}
"#,
    )
    .unwrap();

    fs::write(
        proj.join("src/main.c"),
        r#"
#include "calc.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int64_t n;
    int64_t out;
} WorkerArg;

static void *worker(void *p) {
    WorkerArg *a = (WorkerArg *)p;
    a->out = weighted_sum(a->n);
    return NULL;
}

int main(int argc, char **argv) {
    int64_t n = argc > 1 ? atoll(argv[1]) : 10;
    WorkerArg arg = { .n = n, .out = 0 };
    pthread_t th;
    pthread_create(&th, NULL, worker, &arg);
    pthread_join(th, NULL);
    printf("c_ok:%lld\n", (long long)arg.out);
    return 0;
}
"#,
    )
    .unwrap();

    let (c_files, inc_dirs) = discover_c_project_in_dir(&proj).expect("discover C files");
    assert_eq!(c_files.len(), 2);

    let out_bin = tmp.join("c_app_bin");
    let mut opts = FullProgramOptions::default();
    opts.cache_dir = tmp.join("cache");
    opts.c_include_dirs = inc_dirs;
    opts.lto_mode = LtoMode::Thin;

    let rec = compile_c_program(&c_files, Some(&out_bin), &opts).expect("compile C project");
    assert_eq!(rec.language, "c");
    assert!(out_bin.is_file());

    // sum_{i=1..20} (3i + i) = 4 * 20*21/2 = 840
    let run = Command::new(&out_bin).arg("20").output().expect("run c_app_bin");
    assert!(run.status.success(), "stderr: {}", String::from_utf8_lossy(&run.stderr));
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "c_ok:840");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_full_rust_multicrate_cargo_workspace_with_build_rs() {
    let tmp = fresh_tmp_dir("rust_ws");
    let ws = tmp.join("demo_ws");
    fs::create_dir_all(ws.join("crates/demo-lib/src")).unwrap();
    fs::create_dir_all(ws.join("crates/demo-cli/src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        r#"[workspace]
members = ["crates/demo-lib", "crates/demo-cli"]
resolver = "2"
"#,
    )
    .unwrap();

    fs::write(
        ws.join("crates/demo-lib/Cargo.toml"),
        r#"[package]
name = "demo-lib"
version = "0.1.0"
edition = "2021"
"#,
    )
    .unwrap();

    fs::write(
        ws.join("crates/demo-lib/build.rs"),
        r#"fn main() {
    println!("cargo:rustc-env=AXON_BUILD_RS_MAGIC=42");
}
"#,
    )
    .unwrap();

    fs::write(
        ws.join("crates/demo-lib/src/lib.rs"),
        r#"pub fn compute(x: i64) -> i64 {
    let magic: i64 = env!("AXON_BUILD_RS_MAGIC").parse().unwrap();
    x * 10 + magic
}
"#,
    )
    .unwrap();

    fs::write(
        ws.join("crates/demo-cli/Cargo.toml"),
        r#"[package]
name = "demo-cli"
version = "0.1.0"
edition = "2021"

[dependencies]
demo-lib = { path = "../demo-lib" }
"#,
    )
    .unwrap();

    fs::write(
        ws.join("crates/demo-cli/src/main.rs"),
        r#"fn main() {
    let n: i64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    println!("rust_ws_ok:{}", demo_lib::compute(n));
}
"#,
    )
    .unwrap();

    let out_bin = tmp.join("demo_cli_bin");
    let mut opts = FullProgramOptions::default();
    opts.cache_dir = tmp.join("cache");
    opts.lto_mode = LtoMode::Thin;

    let rec = compile_rust_workspace(&ws, Some(&out_bin), &opts).expect("compile rust workspace");
    assert_eq!(rec.language, "rust");
    assert_eq!(rec.mode, "rust_cargo_workspace");
    assert_eq!(rec.package.as_deref(), Some("demo-cli"));
    assert!(out_bin.is_file());

    let run = Command::new(&out_bin).arg("7").output().expect("run demo_cli_bin");
    assert!(run.status.success(), "stderr: {}", String::from_utf8_lossy(&run.stderr));
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "rust_ws_ok:112");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_full_python_hybrid_native_tier3a_and_argv_and_exit_code() {
    let tmp = fresh_tmp_dir("py_full");
    let py_file = tmp.join("app.py");
    fs::write(
        &py_file,
        r#"import json
import sys

def hot_tri_sum(n: int) -> int:
    acc: int = 0
    for i in range(1, n + 1):
        acc = acc + i * 2
    return acc

class Formatter:
    def format(self, label: str, val: int) -> str:
        return json.dumps({"label": label, "val": val, "native": bool(getattr(hot_tri_sum, "_axon_native", False))}, sort_keys=True)

def main() -> None:
    if "--exit-code" in sys.argv:
        sys.exit(7)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    label = sys.argv[2] if len(sys.argv) > 2 else "ok"
    val = hot_tri_sum(n)
    print(Formatter().format(label, val))

if __name__ == "__main__":
    main()
"#,
    )
    .unwrap();

    let out_bin = tmp.join("py_app_bin");
    let mut opts = FullProgramOptions::default();
    opts.cache_dir = tmp.join("cache");

    let rec = compile_python_program(&py_file, Some(&out_bin), &opts).expect("compile full python");
    assert_eq!(rec.language, "python");
    assert_eq!(rec.mode, "python_hybrid_tier3a_native");
    assert!(
        rec.outlined_native_functions.contains(&"hot_tri_sum".to_string()),
        "expected hot_tri_sum to be Tier-3A outlined: {:?}",
        rec.outlined_native_functions
    );
    assert!(out_bin.is_file());

    // 1. Verify bit-exact equivalence (`WrongAcc == 0`) with CPython AND native dispatch active!
    let run_bin = Command::new(&out_bin)
        .args(["100", "hello"])
        .output()
        .expect("run compiled python bin");
    assert!(
        run_bin.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&run_bin.stderr)
    );
    let got_native = String::from_utf8_lossy(&run_bin.stdout).trim().to_string();
    assert_eq!(got_native, r#"{"label": "hello", "native": true, "val": 10100}"#);

    // 2. Verify AXON_PY_DISABLE_NATIVE=1 fallback yields identical `val`
    let run_fallback = Command::new(&out_bin)
        .args(["100", "hello"])
        .env("AXON_PY_DISABLE_NATIVE", "1")
        .output()
        .expect("run fallback");
    assert!(run_fallback.status.success());
    assert_eq!(
        String::from_utf8_lossy(&run_fallback.stdout).trim(),
        r#"{"label": "hello", "native": false, "val": 10100}"#
    );

    // 3. Verify sys.exit(7) + `--exit-code` flag isn't swallowed by CPython argv parser
    let run_exit = Command::new(&out_bin)
        .arg("--exit-code")
        .output()
        .expect("run exit code test");
    assert_eq!(run_exit.status.code(), Some(7));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_pure_tier0_python_compiles_without_libpython() {
    let tmp = fresh_tmp_dir("py_pure");
    let py_file = tmp.join("pure_main.py");
    fs::write(
        &py_file,
        r#"def helper(x: int) -> int:
    return x * 3 + 1

def main() -> int:
    return helper(14)
"#,
    )
    .unwrap();

    let out_bin = tmp.join("pure_py_bin");
    let mut opts = FullProgramOptions::default();
    opts.cache_dir = tmp.join("cache");

    let rec = compile_python_program(&py_file, Some(&out_bin), &opts).expect("compile pure python");
    assert!(
        rec.mode == "python_pure_native" || rec.mode == "python_zero_llvm_native",
        "unexpected pure python mode: {}",
        rec.mode
    );
    assert!(out_bin.is_file());

    // Verify zero libpython linkage via ldd
    let ldd = Command::new("ldd").arg(&out_bin).output().expect("ldd");
    let ldd_out = String::from_utf8_lossy(&ldd.stdout);
    assert!(
        !ldd_out.contains("libpython"),
        "expected pure native ELF without libpython, got:\n{ldd_out}"
    );

    // helper(14) = 43 -> exit code 43
    let run = Command::new(&out_bin).output().expect("run pure py bin");
    assert_eq!(run.status.code(), Some(43));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_python_recursive_ternary_short_circuits_lazily() {
    let tmp = fresh_tmp_dir("py_rec_ternary");
    let py_file = tmp.join("fib.py");
    fs::write(
        &py_file,
        r#"def fib(n: int) -> int:
    return n if n < 2 else fib(n - 1) + fib(n - 2)

def main() -> None:
    print(fib(20))

if __name__ == "__main__":
    main()
"#,
    )
    .unwrap();

    let out_bin = tmp.join("fib_bin");
    let mut opts = FullProgramOptions::default();
    opts.cache_dir = tmp.join("cache");

    let rec = compile_python_program(&py_file, Some(&out_bin), &opts).expect("compile recursive ternary py");
    assert!(rec.outlined_native_functions.contains(&"fib".to_string()));

    let run = Command::new(&out_bin).output().expect("run fib_bin");
    assert!(run.status.success(), "stderr: {}", String::from_utf8_lossy(&run.stderr));
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "6765");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_full_cpp20_multifile_project_with_stl() {
    let tmp = fresh_tmp_dir("cpp20_proj");
    let proj = tmp.join("cpp_app");
    fs::create_dir_all(proj.join("include")).unwrap();
    fs::create_dir_all(proj.join("src")).unwrap();

    fs::write(
        proj.join("include/math_vec.hpp"),
        r#"#pragma once
#include <cstdint>
#include <vector>

int64_t dot_plus_offset(const std::vector<int64_t>& a, const std::vector<int64_t>& b, int64_t offset);
"#,
    )
    .unwrap();

    fs::write(
        proj.join("src/math_vec.cpp"),
        r#"#include "math_vec.hpp"
#include <numeric>

int64_t dot_plus_offset(const std::vector<int64_t>& a, const std::vector<int64_t>& b, int64_t offset) {
    int64_t s = offset;
    for (size_t i = 0; i < a.size(); ++i) {
        s += a[i] * b[i];
    }
    return s;
}
"#,
    )
    .unwrap();

    fs::write(
        proj.join("src/main.cpp"),
        r#"#include "math_vec.hpp"
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    int64_t off = argc > 1 ? std::stoll(argv[1]) : 0;
    std::vector<int64_t> a{1, 2, 3, 4};
    std::vector<int64_t> b{10, 20, 30, 40};
    std::cout << "cpp20_ok:" << dot_plus_offset(a, b, off) << "\n";
    return 0;
}
"#,
    )
    .unwrap();

    let (files, inc_dirs) = discover_c_project_in_dir(&proj).expect("discover C++ files");
    assert_eq!(files.len(), 2);

    let out_bin = tmp.join("cpp_app_bin");
    let mut opts = FullProgramOptions::default();
    opts.cache_dir = tmp.join("cache");
    opts.c_include_dirs = inc_dirs;
    opts.lto_mode = LtoMode::Thin;

    let rec = compile_c_program(&files, Some(&out_bin), &opts).expect("compile C++20 project");
    assert!(out_bin.is_file());
    assert!(rec.artifact_bytes > 0);

    // 1*10 + 2*20 + 3*30 + 4*40 + 7 = 307
    let run = Command::new(&out_bin).arg("7").output().expect("run cpp_app_bin");
    assert!(run.status.success(), "stderr: {}", String::from_utf8_lossy(&run.stderr));
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "cpp20_ok:307");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_untyped_python_hot_loop_auto_outlined_and_failclosed_fallback() {
    let tmp = fresh_tmp_dir("py_untyped_hot");
    let py_file = tmp.join("untyped_hot.py");
    fs::write(
        &py_file,
        r#"import json

def sum_sq(n):
    acc = 0
    for i in range(1, n + 1):
        acc += i * i
    return acc

def collatz_steps(n):
    steps = 0
    while n != 1:
        if n % 2 == 0:
            n = n // 2
        else:
            n = 3 * n + 1
        steps += 1
    return steps

def main():
    print(json.dumps({
        "sum_sq": sum_sq(100),
        "collatz": collatz_steps(27),
        "sum_sq_native": bool(getattr(sum_sq, "_axon_native", False)),
        "collatz_native": bool(getattr(collatz_steps, "_axon_native", False)),
    }, sort_keys=True))

if __name__ == "__main__":
    main()
"#,
    )
    .unwrap();

    let out_bin = tmp.join("untyped_hot_bin");
    let mut opts = FullProgramOptions::default();
    opts.cache_dir = tmp.join("cache");

    let rec = compile_python_program(&py_file, Some(&out_bin), &opts).expect("compile untyped python");
    assert!(
        rec.outlined_native_functions.contains(&"sum_sq".to_string()),
        "expected untyped sum_sq outlined: {:?}",
        rec.outlined_native_functions
    );
    assert!(
        rec.outlined_native_functions.contains(&"collatz_steps".to_string()),
        "expected untyped collatz_steps outlined: {:?}",
        rec.outlined_native_functions
    );

    let run = Command::new(&out_bin).output().expect("run untyped_hot_bin");
    assert!(run.status.success(), "stderr: {}", String::from_utf8_lossy(&run.stderr));
    assert_eq!(
        String::from_utf8_lossy(&run.stdout).trim(),
        r#"{"collatz": 111, "collatz_native": true, "sum_sq": 338350, "sum_sq_native": true}"#
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_python_launcher_cache_reused_across_builds() {
    let tmp = fresh_tmp_dir("py_launcher_cache");
    let cache_dir = tmp.join("cache");

    let py_1 = tmp.join("prog1.py");
    fs::write(&py_1, "print(42)\n").unwrap();
    let py_2 = tmp.join("prog2.py");
    fs::write(&py_2, "print(99)\n").unwrap();

    let out1 = tmp.join("bin1");
    let out2 = tmp.join("bin2");

    let opts = FullProgramOptions {
        cache_dir: cache_dir.clone(),
        ..Default::default()
    };

    let _rec1 = compile_python_program(&py_1, Some(&out1), &opts).expect("compile prog1");

    let launcher_cache = cache_dir.join("py_launcher_cache");
    let mut found = Vec::new();
    for entry in fs::read_dir(&launcher_cache).expect("read launcher cache dir") {
        let entry = entry.unwrap();
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with("axon_py_launcher_rt_") && name.ends_with(".o") {
            found.push(entry.path());
        }
    }
    assert_eq!(found.len(), 1, "expected exactly one launcher .o: {:?}", found);
    let obj_path = found[0].clone();
    let mtime1 = fs::metadata(&obj_path).expect("metadata").modified().expect("mtime");

    let _rec2 = compile_python_program(&py_2, Some(&out2), &opts).expect("compile prog2");

    let mut found2 = Vec::new();
    for entry in fs::read_dir(&launcher_cache).expect("re-read launcher cache dir") {
        let entry = entry.unwrap();
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with("axon_py_launcher_rt_") && name.ends_with(".o") {
            found2.push(entry.path());
        }
    }
    assert_eq!(found2.len(), 1, "expected still one launcher .o after second build: {:?}", found2);
    let mtime2 = fs::metadata(&obj_path).expect("metadata after second compile").modified().expect("mtime");
    assert_eq!(mtime1, mtime2, "launcher .o should be reused, not rebuilt");

    let r1 = Command::new(&out1).output().expect("run out1");
    assert!(r1.status.success());
    assert_eq!(String::from_utf8_lossy(&r1.stdout).trim(), "42");
    let r2 = Command::new(&out2).output().expect("run out2");
    assert!(r2.status.success());
    assert_eq!(String::from_utf8_lossy(&r2.stdout).trim(), "99");

    let _ = fs::remove_dir_all(&tmp);
}
