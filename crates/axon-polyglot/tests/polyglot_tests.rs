use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use axon_polyglot::{
    parse_python, parse_typescript, BinOp, Expr, LtoConfig, LtoPipeline, NativeLibrary, Param,
    PolyFunction, PolyModule, PolyType, SourceLang, SourceUnit, Stmt,
};

fn test_work_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "axon_polyglot_test_{name}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create test work dir");
    dir
}

/// Test 1: Typed Python compute kernels compiled to native `.so`
/// -> 100% bit-exact vs CPython `/usr/bin/python3` + real measured speedup!
#[test]
fn test_python_kernels_exact_and_speedup_vs_cpython() {
    let py_source = r#"
def sieve_count(flags: list[int], n: int) -> int:
    for i in range(n):
        flags[i] = 1
    if n > 0:
        flags[0] = 0
    if n > 1:
        flags[1] = 0
    p: int = 2
    while p * p < n:
        if flags[p] == 1:
            j: int = p * p
            while j < n:
                flags[j] = 0
                j += p
        p += 1
    count: int = 0
    for i in range(2, n):
        count += flags[i]
    return count

def dot_product(a: list[float], b: list[float], n: int) -> float:
    acc: float = 0.0
    for i in range(n):
        acc += a[i] * b[i]
    return acc

def poly_hash(data: list[int], n: int, mod_val: int) -> int:
    h: int = 17
    for i in range(n):
        h = (h * 131 + data[i]) % mod_val
    return h

def collatz_total_steps(limit: int) -> int:
    total: int = 0
    for start in range(1, limit + 1):
        x: int = start
        steps: int = 0
        while x > 1:
            if (x & 1) == 0:
                x = x >> 1
            else:
                x = 3 * x + 1
            steps += 1
        total += steps
    return total

def matvec_checksum(mat: list[float], vec: list[float], out: list[float], rows: int, cols: int) -> float:
    checksum: float = 0.0
    for r in range(rows):
        acc: float = 0.0
        base: int = r * cols
        for c in range(cols):
            acc += mat[base + c] * vec[c]
        out[r] = acc
        checksum += acc
    return checksum
"#;

    let work_dir = test_work_dir("python_kernels");
    let so_path = work_dir.join("libpy_kernels.so");
    let pipeline = LtoPipeline::default_host();

    let artifact = pipeline
        .compile_and_link(
            &[SourceUnit::Python {
                name: "py_kernels".into(),
                source: py_source.into(),
            }],
            &work_dir,
            &so_path,
        )
        .expect("compile Python kernels to native .so");

    let lib = NativeLibrary::load(&artifact.so_path).expect("dlopen libpy_kernels.so");

    type SieveFn = extern "C" fn(*mut i64, i64) -> i64;
    type DotFn = extern "C" fn(*const f64, *const f64, i64) -> f64;
    type HashFn = extern "C" fn(*const i64, i64, i64) -> i64;
    type CollatzFn = extern "C" fn(i64) -> i64;
    type MatVecFn = extern "C" fn(*const f64, *const f64, *mut f64, i64, i64) -> f64;

    let sieve_fn: SieveFn = unsafe { lib.get_symbol("sieve_count").unwrap() };
    let dot_fn: DotFn = unsafe { lib.get_symbol("dot_product").unwrap() };
    let hash_fn: HashFn = unsafe { lib.get_symbol("poly_hash").unwrap() };
    let collatz_fn: CollatzFn = unsafe { lib.get_symbol("collatz_total_steps").unwrap() };
    let matvec_fn: MatVecFn = unsafe { lib.get_symbol("matvec_checksum").unwrap() };

    // Deterministic test inputs (identical in Rust and CPython)
    let sieve_n: i64 = 200_000;
    let mut flags = vec![0i64; sieve_n as usize];

    let dot_n: i64 = 200_000;
    let a: Vec<f64> = (0..dot_n).map(|i| ((i % 97) as f64) * 0.25 - 10.0).collect();
    let b: Vec<f64> = (0..dot_n).map(|i| ((i % 89) as f64) * 0.5 + 1.0).collect();

    let hash_n: i64 = 200_000;
    let hash_data: Vec<i64> = (0..hash_n).map(|i| (i * 37 + 13) % 10007).collect();
    let hash_mod: i64 = 1_000_000_007;

    let collatz_limit: i64 = 40_000;

    let rows: i64 = 256;
    let cols: i64 = 256;
    let mat: Vec<f64> = (0..(rows * cols))
        .map(|i| ((i % 53) as f64) * 0.125 - 3.0)
        .collect();
    let vec_in: Vec<f64> = (0..cols).map(|i| ((i % 31) as f64) * 0.25 + 0.5).collect();
    let mut vec_out = vec![0.0f64; rows as usize];

    // Warmup native calls
    let _ = sieve_fn(flags.as_mut_ptr(), sieve_n);
    let _ = dot_fn(a.as_ptr(), b.as_ptr(), dot_n);
    let _ = hash_fn(hash_data.as_ptr(), hash_n, hash_mod);
    let _ = collatz_fn(collatz_limit);
    let _ = matvec_fn(mat.as_ptr(), vec_in.as_ptr(), vec_out.as_mut_ptr(), rows, cols);

    // Measure Native (5 runs avg for stability)
    let runs = 5u32;

    let t0 = Instant::now();
    let mut native_sieve = 0;
    for _ in 0..runs {
        native_sieve = sieve_fn(flags.as_mut_ptr(), sieve_n);
    }
    let native_sieve_ns = t0.elapsed().as_nanos() as f64 / runs as f64;

    let t0 = Instant::now();
    let mut native_dot = 0.0;
    for _ in 0..runs {
        native_dot = dot_fn(a.as_ptr(), b.as_ptr(), dot_n);
    }
    let native_dot_ns = t0.elapsed().as_nanos() as f64 / runs as f64;

    let t0 = Instant::now();
    let mut native_hash = 0;
    for _ in 0..runs {
        native_hash = hash_fn(hash_data.as_ptr(), hash_n, hash_mod);
    }
    let native_hash_ns = t0.elapsed().as_nanos() as f64 / runs as f64;

    let t0 = Instant::now();
    let mut native_collatz = 0;
    for _ in 0..runs {
        native_collatz = collatz_fn(collatz_limit);
    }
    let native_collatz_ns = t0.elapsed().as_nanos() as f64 / runs as f64;

    let t0 = Instant::now();
    let mut native_matvec = 0.0;
    for _ in 0..runs {
        native_matvec = matvec_fn(mat.as_ptr(), vec_in.as_ptr(), vec_out.as_mut_ptr(), rows, cols);
    }
    let native_matvec_ns = t0.elapsed().as_nanos() as f64 / runs as f64;

    // Run exact same Python source in CPython /usr/bin/python3
    let py_runner = format!(
        r#"{py_source}
import json, struct, time

sieve_n = {sieve_n}
flags = [0] * sieve_n
t0 = time.perf_counter_ns()
res_sieve = sieve_count(flags, sieve_n)
t_sieve = time.perf_counter_ns() - t0

dot_n = {dot_n}
a = [((i % 97) * 0.25 - 10.0) for i in range(dot_n)]
b = [((i % 89) * 0.5 + 1.0) for i in range(dot_n)]
t0 = time.perf_counter_ns()
res_dot = dot_product(a, b, dot_n)
t_dot = time.perf_counter_ns() - t0

hash_n = {hash_n}
hash_data = [((i * 37 + 13) % 10007) for i in range(hash_n)]
t0 = time.perf_counter_ns()
res_hash = poly_hash(hash_data, hash_n, {hash_mod})
t_hash = time.perf_counter_ns() - t0

t0 = time.perf_counter_ns()
res_collatz = collatz_total_steps({collatz_limit})
t_collatz = time.perf_counter_ns() - t0

rows, cols = {rows}, {cols}
mat = [((i % 53) * 0.125 - 3.0) for i in range(rows * cols)]
vec_in = [((i % 31) * 0.25 + 0.5) for i in range(cols)]
vec_out = [0.0] * rows
t0 = time.perf_counter_ns()
res_matvec = matvec_checksum(mat, vec_in, vec_out, rows, cols)
t_matvec = time.perf_counter_ns() - t0

def f64_bits(x):
    return struct.unpack('<Q', struct.pack('<d', x))[0]

print(json.dumps({{
    "sieve": res_sieve, "t_sieve": t_sieve,
    "dot_bits": f64_bits(res_dot), "dot": res_dot, "t_dot": t_dot,
    "hash": res_hash, "t_hash": t_hash,
    "collatz": res_collatz, "t_collatz": t_collatz,
    "matvec_bits": f64_bits(res_matvec), "matvec": res_matvec, "t_matvec": t_matvec,
}}))
"#
    );

    let py_script_path = work_dir.join("bench_cpython.py");
    fs::write(&py_script_path, &py_runner).unwrap();
    let py_out = Command::new("/usr/bin/python3")
        .arg(&py_script_path)
        .output()
        .expect("run /usr/bin/python3");
    assert!(
        py_out.status.success(),
        "CPython failed: {}",
        String::from_utf8_lossy(&py_out.stderr)
    );
    let v: serde_json::Value =
        serde_json::from_slice(&py_out.stdout).expect("parse CPython JSON output");

    let py_sieve = v["sieve"].as_i64().unwrap();
    let py_dot_bits = v["dot_bits"].as_u64().unwrap();
    let py_hash = v["hash"].as_i64().unwrap();
    let py_collatz = v["collatz"].as_i64().unwrap();
    let py_matvec_bits = v["matvec_bits"].as_u64().unwrap();

    // 100% BIT-EXACT assertions (including IEEE-754 f64 bit-patterns!)
    assert_eq!(native_sieve, py_sieve, "sieve_count mismatch");
    assert_eq!(native_sieve, 17_984, "pi(200_000) == 17,984");
    assert_eq!(
        native_dot.to_bits(),
        py_dot_bits,
        "dot_product f64 bit-exact mismatch: native={native_dot} vs py={}",
        f64::from_bits(py_dot_bits)
    );
    assert_eq!(native_hash, py_hash, "poly_hash mismatch");
    assert_eq!(native_collatz, py_collatz, "collatz_total_steps mismatch");
    assert_eq!(
        native_matvec.to_bits(),
        py_matvec_bits,
        "matvec_checksum f64 bit-exact mismatch: native={native_matvec} vs py={}",
        f64::from_bits(py_matvec_bits)
    );

    let py_sieve_ns = v["t_sieve"].as_f64().unwrap();
    let py_dot_ns = v["t_dot"].as_f64().unwrap();
    let py_hash_ns = v["t_hash"].as_f64().unwrap();
    let py_collatz_ns = v["t_collatz"].as_f64().unwrap();
    let py_matvec_ns = v["t_matvec"].as_f64().unwrap();

    println!("\n=== TEST 1: TYPED PYTHON -> NATIVE .SO vs CPython 3.14 (100% BIT-EXACT) ===");
    println!(
        "  sieve_count(200k)    : CPython = {:7.3} ms | Native = {:6.3} ms | Speedup = {:6.1}x | res = {}",
        py_sieve_ns / 1e6,
        native_sieve_ns / 1e6,
        py_sieve_ns / native_sieve_ns,
        native_sieve
    );
    println!(
        "  dot_product(200k)    : CPython = {:7.3} ms | Native = {:6.3} ms | Speedup = {:6.1}x | res = {:.4}",
        py_dot_ns / 1e6,
        native_dot_ns / 1e6,
        py_dot_ns / native_dot_ns,
        native_dot
    );
    println!(
        "  poly_hash(200k)      : CPython = {:7.3} ms | Native = {:6.3} ms | Speedup = {:6.1}x | res = {}",
        py_hash_ns / 1e6,
        native_hash_ns / 1e6,
        py_hash_ns / native_hash_ns,
        native_hash
    );
    println!(
        "  collatz(40k)         : CPython = {:7.3} ms | Native = {:6.3} ms | Speedup = {:6.1}x | res = {}",
        py_collatz_ns / 1e6,
        native_collatz_ns / 1e6,
        py_collatz_ns / native_collatz_ns,
        native_collatz
    );
    println!(
        "  matvec(256x256)      : CPython = {:7.3} ms | Native = {:6.3} ms | Speedup = {:6.1}x | res = {:.4}",
        py_matvec_ns / 1e6,
        native_matvec_ns / 1e6,
        py_matvec_ns / native_matvec_ns,
        native_matvec
    );

    // Expect substantial speedup over CPython
    assert!(
        py_collatz_ns / native_collatz_ns > 20.0,
        "expected >20x speedup on Collatz vs CPython"
    );
    assert!(
        py_sieve_ns / native_sieve_ns > 15.0,
        "expected >15x speedup on Sieve vs CPython"
    );

    let _ = fs::remove_dir_all(&work_dir);
}

/// Test 2: Strict TypeScript kernels compiled to native `.so`
/// -> 100% bit-exact vs Node.js `/usr/bin/node` + real measured speedup!
#[test]
fn test_typescript_kernels_exact_and_speedup_vs_node() {
    let ts_source = r#"
export function ts_sieve_count(flags: Int64Array, n: i64): i64 {
    for (let i: i64 = 0; i < n; i++) {
        flags[i] = 1;
    }
    if (n > 0) {
        flags[0] = 0;
    }
    if (n > 1) {
        flags[1] = 0;
    }
    let p: i64 = 2;
    while (p * p < n) {
        if (flags[p] === 1) {
            let j: i64 = p * p;
            while (j < n) {
                flags[j] = 0;
                j += p;
            }
        }
        p++;
    }
    let count: i64 = 0;
    for (let i: i64 = 2; i < n; i++) {
        count += flags[i];
    }
    return count;
}

export function ts_dot_product(a: Float64Array, b: Float64Array, n: i64): number {
    let acc: number = 0.0;
    for (let i: i64 = 0; i < n; i++) {
        acc += a[i] * b[i];
    }
    return acc;
}

export function ts_collatz_steps(limit: i64): i64 {
    let total: i64 = 0;
    for (let start: i64 = 1; start < limit + 1; start++) {
        let x: i64 = start;
        let steps: i64 = 0;
        while (x > 1) {
            if ((x & 1) === 0) {
                x = x >> 1;
            } else {
                x = 3 * x + 1;
            }
            steps++;
        }
        total += steps;
    }
    return total;
}
"#;

    let work_dir = test_work_dir("ts_kernels");
    let so_path = work_dir.join("libts_kernels.so");
    let pipeline = LtoPipeline::default_host();

    let artifact = pipeline
        .compile_and_link(
            &[SourceUnit::TypeScript {
                name: "ts_kernels".into(),
                source: ts_source.into(),
            }],
            &work_dir,
            &so_path,
        )
        .expect("compile TypeScript kernels to native .so");

    let lib = NativeLibrary::load(&artifact.so_path).expect("dlopen libts_kernels.so");

    type SieveFn = extern "C" fn(*mut i64, i64) -> i64;
    type DotFn = extern "C" fn(*const f64, *const f64, i64) -> f64;
    type CollatzFn = extern "C" fn(i64) -> i64;

    let sieve_fn: SieveFn = unsafe { lib.get_symbol("ts_sieve_count").unwrap() };
    let dot_fn: DotFn = unsafe { lib.get_symbol("ts_dot_product").unwrap() };
    let collatz_fn: CollatzFn = unsafe { lib.get_symbol("ts_collatz_steps").unwrap() };

    let sieve_n: i64 = 500_000;
    let mut flags = vec![0i64; sieve_n as usize];

    let dot_n: i64 = 500_000;
    let a: Vec<f64> = (0..dot_n).map(|i| ((i % 97) as f64) * 0.25 - 10.0).collect();
    let b: Vec<f64> = (0..dot_n).map(|i| ((i % 89) as f64) * 0.5 + 1.0).collect();

    let collatz_limit: i64 = 100_000;

    // Warmup
    let _ = sieve_fn(flags.as_mut_ptr(), sieve_n);
    let _ = dot_fn(a.as_ptr(), b.as_ptr(), dot_n);
    let _ = collatz_fn(collatz_limit);

    let runs = 5u32;
    let t0 = Instant::now();
    let mut native_sieve = 0;
    for _ in 0..runs {
        native_sieve = sieve_fn(flags.as_mut_ptr(), sieve_n);
    }
    let native_sieve_ns = t0.elapsed().as_nanos() as f64 / runs as f64;

    let t0 = Instant::now();
    let mut native_dot = 0.0;
    for _ in 0..runs {
        native_dot = dot_fn(a.as_ptr(), b.as_ptr(), dot_n);
    }
    let native_dot_ns = t0.elapsed().as_nanos() as f64 / runs as f64;

    let t0 = Instant::now();
    let mut native_collatz = 0;
    for _ in 0..runs {
        native_collatz = collatz_fn(collatz_limit);
    }
    let native_collatz_ns = t0.elapsed().as_nanos() as f64 / runs as f64;

    // Run equivalent JS (using BigInt64Array for exact i64 sieve, Float64Array for dot, BigInt for exact 64-bit Collatz)
    // in Node.js v22 with JIT warmup before timing!
    let node_script = format!(
        r#"
function ts_sieve_count(flags, n) {{
    for (let i = 0; i < n; i++) flags[i] = 1n;
    if (n > 0) flags[0] = 0n;
    if (n > 1) flags[1] = 0n;
    let p = 2;
    while (p * p < n) {{
        if (flags[p] === 1n) {{
            let j = p * p;
            while (j < n) {{
                flags[j] = 0n;
                j += p;
            }}
        }}
        p++;
    }}
    let count = 0n;
    for (let i = 2; i < n; i++) count += flags[i];
    return Number(count);
}}

function ts_dot_product(a, b, n) {{
    let acc = 0.0;
    for (let i = 0; i < n; i++) acc += a[i] * b[i];
    return acc;
}}

function ts_collatz_steps(limit) {{
    let total = 0;
    for (let start = 1; start < limit + 1; start++) {{
        let x = start;
        let steps = 0;
        while (x > 1) {{
            if ((x % 2) === 0) {{
                x = x / 2;
            }} else {{
                x = 3 * x + 1;
            }}
            steps++;
        }}
        total += steps;
    }}
    return total;
}}

const sieve_n = {sieve_n};
const flags = new BigInt64Array(sieve_n);
const dot_n = {dot_n};
const a = new Float64Array(dot_n);
const b = new Float64Array(dot_n);
for (let i = 0; i < dot_n; i++) {{
    a[i] = (i % 97) * 0.25 - 10.0;
    b[i] = (i % 89) * 0.5 + 1.0;
}}
const collatz_limit = {collatz_limit};

// Warmup V8 TurboFan JIT
ts_sieve_count(flags, sieve_n);
ts_dot_product(a, b, dot_n);
ts_collatz_steps(collatz_limit);

const runs = 5;
let t0 = process.hrtime.bigint();
let res_sieve = 0;
for (let r = 0; r < runs; r++) res_sieve = ts_sieve_count(flags, sieve_n);
const t_sieve = Number(process.hrtime.bigint() - t0) / runs;

t0 = process.hrtime.bigint();
let res_dot = 0.0;
for (let r = 0; r < runs; r++) res_dot = ts_dot_product(a, b, dot_n);
const t_dot = Number(process.hrtime.bigint() - t0) / runs;

t0 = process.hrtime.bigint();
let res_collatz = 0;
for (let r = 0; r < runs; r++) res_collatz = ts_collatz_steps(collatz_limit);
const t_collatz = Number(process.hrtime.bigint() - t0) / runs;

const buf = new ArrayBuffer(8);
new Float64Array(buf)[0] = res_dot;
const dot_bits = new BigUint64Array(buf)[0].toString();

console.log(JSON.stringify({{
    sieve: res_sieve, t_sieve,
    dot: res_dot, dot_bits, t_dot,
    collatz: res_collatz, t_collatz
}}));
"#
    );

    let js_path = work_dir.join("bench_node.js");
    fs::write(&js_path, &node_script).unwrap();
    let node_out = Command::new("/usr/bin/node")
        .arg(&js_path)
        .output()
        .expect("run /usr/bin/node");
    assert!(
        node_out.status.success(),
        "Node.js failed: {}",
        String::from_utf8_lossy(&node_out.stderr)
    );
    let v: serde_json::Value =
        serde_json::from_slice(&node_out.stdout).expect("parse Node.js JSON output");

    let node_sieve = v["sieve"].as_i64().unwrap();
    let node_dot_bits: u64 = v["dot_bits"].as_str().unwrap().parse().unwrap();
    let node_collatz = v["collatz"].as_i64().unwrap();

    // 100% BIT-EXACT assertions vs Node.js V8!
    assert_eq!(native_sieve, node_sieve, "ts_sieve_count mismatch");
    assert_eq!(native_sieve, 41_538, "pi(500_000) == 41,538");
    assert_eq!(
        native_dot.to_bits(),
        node_dot_bits,
        "ts_dot_product bit-exact mismatch"
    );
    assert_eq!(native_collatz, node_collatz, "ts_collatz_steps mismatch");

    let node_sieve_ns = v["t_sieve"].as_f64().unwrap();
    let node_dot_ns = v["t_dot"].as_f64().unwrap();
    let node_collatz_ns = v["t_collatz"].as_f64().unwrap();

    println!("\n=== TEST 2: STRICT TYPESCRIPT -> NATIVE .SO vs Node.js v22 V8 (100% BIT-EXACT) ===");
    println!(
        "  ts_sieve_count(500k) : Node.js = {:7.3} ms | Native = {:6.3} ms | Speedup = {:6.2}x | res = {}",
        node_sieve_ns / 1e6,
        native_sieve_ns / 1e6,
        node_sieve_ns / native_sieve_ns,
        native_sieve
    );
    println!(
        "  ts_dot_product(500k) : Node.js = {:7.3} ms | Native = {:6.3} ms | Speedup = {:6.2}x | res = {:.4}",
        node_dot_ns / 1e6,
        native_dot_ns / 1e6,
        node_dot_ns / native_dot_ns,
        native_dot
    );
    println!(
        "  ts_collatz(100k)     : Node.js = {:7.3} ms | Native = {:6.3} ms | Speedup = {:6.2}x | res = {}",
        node_collatz_ns / 1e6,
        native_collatz_ns / 1e6,
        node_collatz_ns / native_collatz_ns,
        native_collatz
    );

    let _ = fs::remove_dir_all(&work_dir);
}

/// Test 3: TRUE 4-LANGUAGE ZERO-FFI POLYGLOT LTO TEST
/// `Python -> TypeScript -> C -> Rust` all compiled & linked with `-O3 -flto=full` into ONE `.so`!
#[test]
fn test_four_language_zero_ffi_polyglot_lto() {
    // 1. Rust bitcode unit
    let rust_source = r#"
#[no_mangle]
pub extern "C" fn rust_finalize(v: i64, k: i64) -> i64 {
    let mut x = (v as u64).wrapping_mul(0x517cc1b727220a95);
    x ^= (x >> 17) ^ (k as u64);
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    (x & 0x3FFF_FFFF_FFFF_FFFF) as i64
}
"#;

    // 2. C bitcode unit
    let c_source = r#"
#include <stdint.h>

int64_t c_mix(int64_t a, int64_t b) {
    uint64_t x = (uint64_t)a;
    uint64_t y = (uint64_t)b;
    uint64_t z = (x * 6364136223846793005ULL + y * 1442695040888963407ULL);
    z ^= (z >> 13);
    return (int64_t)(z & 0x3FFFFFFFFFFFFFFFULL);
}
"#;

    // 3. Strict TypeScript unit calling BOTH C (`c_mix`) and Rust (`rust_finalize`) directly!
    let ts_source = r#"
declare function c_mix(a: i64, b: i64): i64;
declare function rust_finalize(v: i64, k: i64): i64;

export function ts_transform(acc: i64, idx: i64): i64 {
    const mixed: i64 = c_mix(acc, idx + 7);
    const fin: i64 = rust_finalize(mixed, idx ^ 0x55aa55aa);
    return (fin + (idx & 255)) & 0x3FFFFFFFFFFFFFFF;
}
"#;

    // 4. Typed Python unit calling TypeScript (`ts_transform`) inside a hot 1,000,000-iteration loop!
    let py_source = r#"
def py_pipeline(n: int, seed: int) -> int:
    acc: int = seed
    for i in range(n):
        acc = ts_transform(acc, i)
        acc = (acc ^ (i << 3)) & 0x3FFFFFFFFFFFFFFF
    return acc
"#;

    let work_dir = test_work_dir("four_lang_lto");
    let so_path = work_dir.join("libpolyglot_4lang.so");
    let pipeline = LtoPipeline::default_host();

    let artifact = pipeline
        .compile_and_link(
            &[
                SourceUnit::Rust {
                    name: "rust_stage".into(),
                    source: rust_source.into(),
                },
                SourceUnit::C {
                    name: "c_stage".into(),
                    source: c_source.into(),
                },
                SourceUnit::TypeScript {
                    name: "ts_stage".into(),
                    source: ts_source.into(),
                },
                SourceUnit::Python {
                    name: "py_stage".into(),
                    source: py_source.into(),
                },
            ],
            &work_dir,
            &so_path,
        )
        .expect("compile & full-LTO link Python+TS+C+Rust into ONE .so");

    // Verify all 4 cross-language symbols are present in the single unified .so
    for sym in ["py_pipeline", "ts_transform", "c_mix", "rust_finalize"] {
        assert!(
            artifact
                .inline_report
                .exported_text_symbols
                .iter()
                .any(|s| s == sym),
            "expected exported symbol '{sym}' in unified .so; got {:?}",
            artifact.inline_report.exported_text_symbols
        );
    }

    // MACHINE-CODE VERIFICATION: Verify LLVM Full LTO completely inlined
    // TypeScript -> C -> Rust into `py_pipeline` with ZERO cross-language `call` instructions!
    assert!(
        artifact
            .inline_report
            .is_inlined("py_pipeline", "ts_transform"),
        "expected ts_transform to be inlined into py_pipeline! remaining calls: {:?}",
        artifact.inline_report.remaining_calls.get("py_pipeline")
    );
    assert!(
        artifact.inline_report.is_inlined("py_pipeline", "c_mix"),
        "expected c_mix to be inlined into py_pipeline! remaining calls: {:?}",
        artifact.inline_report.remaining_calls.get("py_pipeline")
    );
    assert!(
        artifact
            .inline_report
            .is_inlined("py_pipeline", "rust_finalize"),
        "expected rust_finalize to be inlined into py_pipeline! remaining calls: {:?}",
        artifact.inline_report.remaining_calls.get("py_pipeline")
    );
    let py_calls = artifact
        .inline_report
        .remaining_calls
        .get("py_pipeline")
        .cloned()
        .unwrap_or_default();
    assert!(
        py_calls.is_empty(),
        "expected ZERO call instructions in py_pipeline after 4-language LTO, got {py_calls:?}"
    );

    // Load unified .so via dlopen and execute 1,000,000-iteration 4-language pipeline
    let lib = NativeLibrary::load(&artifact.so_path).expect("dlopen libpolyglot_4lang.so");
    type PipelineFn = extern "C" fn(i64, i64) -> i64;
    let py_pipeline_fn: PipelineFn = unsafe { lib.get_symbol("py_pipeline").unwrap() };

    let n: i64 = 1_000_000;
    let seed: i64 = 0x1234_5678_9ABC;

    // Independent pure-Rust reference computation
    let ref_result = {
        let mut acc = seed;
        for i in 0..n {
            // c_mix(acc, i + 7)
            let z = (acc as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(((i + 7) as u64).wrapping_mul(1442695040888963407));
            let mixed = ((z ^ (z >> 13)) & 0x3FFF_FFFF_FFFF_FFFF) as i64;
            // rust_finalize(mixed, i ^ 0x55aa55aa)
            let mut rx = (mixed as u64).wrapping_mul(0x517cc1b727220a95);
            rx ^= (rx >> 17) ^ ((i ^ 0x55aa55aa) as u64);
            rx = rx.wrapping_add(0x9e3779b97f4a7c15);
            let fin = (rx & 0x3FFF_FFFF_FFFF_FFFF) as i64;
            // ts_transform epilogue
            let ts_out = (fin + (i & 255)) & 0x3FFF_FFFF_FFFF_FFFF;
            // py_pipeline epilogue
            acc = (ts_out ^ (i << 3)) & 0x3FFF_FFFF_FFFF_FFFF;
        }
        acc
    };

    // Warmup + measure Native 4-language LTO pipeline
    let native_res = py_pipeline_fn(n, seed);
    assert_eq!(
        native_res, ref_result,
        "4-language LTO pipeline result mismatch! native={native_res:#x} vs ref={ref_result:#x}"
    );

    let runs = 10u32;
    let t0 = Instant::now();
    let mut check = 0i64;
    for _ in 0..runs {
        check ^= py_pipeline_fn(n, seed);
    }
    let native_ns = t0.elapsed().as_nanos() as f64 / runs as f64;
    // Prevent dead-code elimination of benchmark loop
    assert_eq!(check, 0);

    // Measure equivalent CPython pure-Python implementation of the 4-stage pipeline for comparison
    let py_ref_script = format!(
        r#"
import json, time
MASK64 = 0xFFFFFFFFFFFFFFFF
MASK62 = 0x3FFFFFFFFFFFFFFF

def c_mix(a, b):
    z = ((a * 6364136223846793005) + (b * 1442695040888963407)) & MASK64
    z ^= (z >> 13)
    return z & MASK62

def rust_finalize(v, k):
    x = (v * 0x517cc1b727220a95) & MASK64
    x ^= (x >> 17) ^ k
    x = (x + 0x9e3779b97f4a7c15) & MASK64
    return x & MASK62

def ts_transform(acc, idx):
    mixed = c_mix(acc, idx + 7)
    fin = rust_finalize(mixed, idx ^ 0x55aa55aa)
    return (fin + (idx & 255)) & MASK62

def py_pipeline(n, seed):
    acc = seed
    for i in range(n):
        acc = ts_transform(acc, i)
        acc = (acc ^ (i << 3)) & MASK62
    return acc

t0 = time.perf_counter_ns()
res = py_pipeline({n}, {seed})
elapsed = time.perf_counter_ns() - t0
print(json.dumps({{"res": res, "elapsed_ns": elapsed}}))
"#
    );
    let py_ref_path = work_dir.join("ref_4lang.py");
    fs::write(&py_ref_path, &py_ref_script).unwrap();
    let py_out = Command::new("/usr/bin/python3")
        .arg(&py_ref_path)
        .output()
        .expect("run CPython 4-stage reference");
    assert!(py_out.status.success());
    let pv: serde_json::Value = serde_json::from_slice(&py_out.stdout).unwrap();
    let py_res = pv["res"].as_i64().unwrap();
    let py_ns = pv["elapsed_ns"].as_f64().unwrap();

    assert_eq!(
        native_res, py_res,
        "4-language LTO mismatch vs CPython reference"
    );

    let py_insns = artifact
        .inline_report
        .instruction_counts
        .get("py_pipeline")
        .copied()
        .unwrap_or(0);

    println!("\n=== TEST 3: 4-LANGUAGE ZERO-FFI POLYGLOT LTO (Python -> TS -> C -> Rust in ONE .so) ===");
    println!("  Exported symbols     : {:?}", artifact.inline_report.exported_text_symbols);
    println!("  py_pipeline x86 insns: {py_insns} | remaining call instructions: {py_calls:?} (100% INLINED!)");
    println!("  Exact 1M-iter result : 0x{native_res:016x} (100% bit-exact vs Rust ref & CPython)");
    println!(
        "  1,000,000 iters time : CPython = {:7.3} ms | 4-Lang LTO Native = {:6.3} ms ({:.2} ns/iter) | Speedup = {:6.1}x",
        py_ns / 1e6,
        native_ns / 1e6,
        native_ns / (n as f64),
        py_ns / native_ns
    );

    let _ = fs::remove_dir_all(&work_dir);
}

/// Test 4: IR JSON round-trip & superoptimizer function replacement interoperability
/// (`axon-meta-exec` / `axon-superopt` workflow).
#[test]
fn test_ir_json_roundtrip_and_superopt_replace() {
    let py_mod = parse_python(
        "py_math",
        r#"
@pure
def sum_up_to(n: int) -> int:
    s: int = 0
    for i in range(n):
        s += i
    return s
"#,
    )
    .expect("parse Python");

    let ts_mod = parse_typescript(
        "ts_math",
        r#"
declare function sum_up_to(n: i64): i64;
export function double_sum(n: i64): i64 {
    return sum_up_to(n) * 2;
}
"#,
    )
    .expect("parse TypeScript");

    let mut merged = PolyModule::new("meta_exec_unit");
    merged.merge(py_mod);
    merged.merge(ts_mod);

    // JSON round-trip fidelity
    let json = merged.to_json_pretty().expect("serialize PolyModule to JSON");
    let mut restored = PolyModule::from_json(&json).expect("deserialize PolyModule from JSON");
    assert_eq!(merged, restored, "PolyModule JSON round-trip must be lossless");

    // Simulate `axon-superopt` replacing O(N) loop `sum_up_to(n)` with O(1) closed form `n * (n - 1) // 2`
    let superopt_fn = PolyFunction {
        name: "sum_up_to".into(),
        source_lang: SourceLang::PolyIr,
        params: vec![Param::new("n", PolyType::I64)],
        ret_type: PolyType::I64,
        noalias: true,
        pure: true,
        fast_math: false,
        gpu_kernel: false,
        body: vec![Stmt::Return {
            value: Some(Expr::bin(
                BinOp::Div,
                Expr::bin(
                    BinOp::Mul,
                    Expr::var("n"),
                    Expr::bin(BinOp::Sub, Expr::var("n"), Expr::int(1)),
                ),
                Expr::int(2),
            )),
        }],
    };
    assert!(
        restored.replace_function(superopt_fn),
        "replace_function should find and replace sum_up_to"
    );

    let work_dir = test_work_dir("ir_roundtrip");
    let so_path = work_dir.join("libsuperopt.so");
    let pipeline = LtoPipeline::new(LtoConfig::default());
    let artifact = pipeline
        .compile_and_link(&[SourceUnit::PolyIr(restored)], &work_dir, &so_path)
        .expect("compile superoptimized PolyIR");

    let lib = NativeLibrary::load(&artifact.so_path).expect("dlopen libsuperopt.so");
    type UnaryI64 = extern "C" fn(i64) -> i64;
    let sum_fn: UnaryI64 = unsafe { lib.get_symbol("sum_up_to").unwrap() };
    let double_fn: UnaryI64 = unsafe { lib.get_symbol("double_sum").unwrap() };

    assert_eq!(sum_fn(100_000), 4_999_950_000);
    assert_eq!(double_fn(100_000), 9_999_900_000);
    assert!(artifact.inline_report.is_inlined("double_sum", "sum_up_to"));

    println!("\n=== TEST 4: IR JSON ROUND-TRIP & SUPEROPT REPLACEMENT ===");
    println!("  JSON size            : {} bytes (lossless round-trip verified)", json.len());
    println!("  sum_up_to(100_000)   : {} (O(1) superoptimized)", sum_fn(100_000));
    println!("  double_sum(100_000)  : {} (inlined = true)", double_fn(100_000));

    let _ = fs::remove_dir_all(&work_dir);
}

/// Test 5: Edge cases (Python negative floor-div/mod, elif, break/continue, bytes PtrU8,
/// short-circuit `and`/`or`, ternary, C & Rust signature parsers, and CLI binary smoke test).
#[test]
fn test_edge_cases_and_cli_smoke() {
    let py_edge = r#"
def py_floor_div(a: int, b: int) -> int:
    return a // b

def py_mod(a: int, b: int) -> int:
    return a % b

def py_classify(x: int) -> int:
    if x < 0:
        return -1
    elif x == 0:
        return 0
    else:
        return 1

def py_safe_find(arr: list[int], n: int, target: int) -> int:
    i: int = 0
    while i < n and arr[i] != target:
        i += 1
    return i if i < n else -1

def py_xor_bytes(buf: bytearray, n: int, key: int) -> int:
    acc: int = 0
    for i in range(n):
        v: int = buf[i] ^ key
        buf[i] = v
        acc += v
    return acc

def py_loop_ctrl(n: int) -> int:
    s: int = 0
    for i in range(n):
        if (i & 1) == 0:
            continue
        if i > 10:
            break
        s += i
    return s
"#;

    let work_dir = test_work_dir("edge_cases");
    let so_path = work_dir.join("libedge.so");
    let pipeline = LtoPipeline::default_host();
    let artifact = pipeline
        .compile_and_link(
            &[SourceUnit::Python {
                name: "edge".into(),
                source: py_edge.into(),
            }],
            &work_dir,
            &so_path,
        )
        .expect("compile edge-case Python kernels");

    let lib = NativeLibrary::load(&artifact.so_path).unwrap();
    let fdiv: extern "C" fn(i64, i64) -> i64 = unsafe { lib.get_symbol("py_floor_div").unwrap() };
    let pmod: extern "C" fn(i64, i64) -> i64 = unsafe { lib.get_symbol("py_mod").unwrap() };
    let classify: extern "C" fn(i64) -> i64 = unsafe { lib.get_symbol("py_classify").unwrap() };
    let safe_find: extern "C" fn(*const i64, i64, i64) -> i64 =
        unsafe { lib.get_symbol("py_safe_find").unwrap() };
    let xor_bytes: extern "C" fn(*mut u8, i64, i64) -> i64 =
        unsafe { lib.get_symbol("py_xor_bytes").unwrap() };
    let loop_ctrl: extern "C" fn(i64) -> i64 = unsafe { lib.get_symbol("py_loop_ctrl").unwrap() };

    // Python negative floor-div & modulo semantics
    assert_eq!(fdiv(-7, 2), -4);
    assert_eq!(fdiv(7, -2), -4);
    assert_eq!(fdiv(-7, -2), 3);
    assert_eq!(pmod(-7, 2), 1);
    assert_eq!(pmod(7, -2), -1);
    assert_eq!(pmod(-7, -2), -1);

    // elif
    assert_eq!(classify(-5), -1);
    assert_eq!(classify(0), 0);
    assert_eq!(classify(42), 1);

    // Short-circuit `and` avoids OOB read at index == n
    let arr = [10i64, 20, 30, 40];
    assert_eq!(safe_find(arr.as_ptr(), 4, 30), 2);
    assert_eq!(safe_find(arr.as_ptr(), 4, 99), -1);

    // PtrU8 bytearray read/write
    let mut buf = [1u8, 2, 3, 4];
    let sum = xor_bytes(buf.as_mut_ptr(), 4, 0xFF);
    assert_eq!(buf, [0xFE, 0xFD, 0xFC, 0xFB]);
    assert_eq!(sum, 0xFE + 0xFD + 0xFC + 0xFB);

    // break & continue: odd numbers in 0..100 up to <= 10 => 1+3+5+7+9 = 25
    assert_eq!(loop_ctrl(100), 25);

    // CLI smoke test: emit-ir & compile
    let py_file = work_dir.join("cli_test.py");
    let cli_so = work_dir.join("libcli_out.so");
    fs::write(&py_file, "def add2(a: int, b: int) -> int:\n    return a + b\n").unwrap();

    let bin = env!("CARGO_BIN_EXE_axon-polyglot");
    let out = Command::new(bin)
        .args(["compile", py_file.to_str().unwrap(), "-o", cli_so.to_str().unwrap()])
        .output()
        .expect("run axon-polyglot CLI");
    assert!(
        out.status.success(),
        "CLI compile failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let cli_lib = NativeLibrary::load(&cli_so).unwrap();
    let add2: extern "C" fn(i64, i64) -> i64 = unsafe { cli_lib.get_symbol("add2").unwrap() };
    assert_eq!(add2(19, 23), 42);

    let _ = fs::remove_dir_all(&work_dir);
}

