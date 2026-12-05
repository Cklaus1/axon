use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use axon_polyglot::{
    lower_semantic_module_json, CapabilityTier, LtoPipeline, NativeLibrary, SourceUnit,
};

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct CSliceF32 {
    ptr: *const f32,
    len: i64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct CSliceU8 {
    ptr: *const u8,
    len: i64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct PodPoint {
    x: f64,
    y: f32,
    weight: i32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct CArena {
    base: *mut u8,
    offset: i64,
    cap: i64,
}

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!("axon_polyglot_{tag}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn test_tier1_f32_slices_str_pod_structs_and_rust_auto_trampoline() {
    let work = temp_dir("tier1");
    let so = work.join("libtier1.so");

    // 1. Idiomatic Rust using `&[f32]` and `&str` (NO manual `extern "C"` boilerplate!)
    let rust_src = r#"
pub fn rust_bias_f32(x: f32) -> f32 {
    x * 1.0 + 0.0
}

pub fn rust_f32_energy(xs: &[f32]) -> f32 {
    let mut acc: f32 = 0.0;
    for &v in xs {
        acc += v * v;
    }
    acc
}

pub fn rust_count_braces(s: &str) -> i64 {
    let mut n: i64 = 0;
    for b in s.bytes() {
        if b == b'{' || b == b'}' {
            n += 1;
        }
    }
    n
}
"#;

    // 2. Typed Python calling the auto-trampolined Rust `&[f32]` + `&str` functions
    //    AND mutating a Tier-1 `@dataclass` POD struct!
    let py_src = r#"
@extern
def rust_bias_f32_cabi(x: f32) -> f32: ...

@extern
def rust_f32_energy_cabi(xs: Slice[f32]) -> f32: ...

@extern
def rust_count_braces_cabi(s: str) -> i64: ...

@dataclass
class PodPoint:
    x: f64
    y: f32
    weight: i32

def py_tier1_pipeline(xs: Slice[f32], text: str, pt: ptr[PodPoint]) -> f64:
    e: f32 = rust_bias_f32_cabi(rust_f32_energy_cabi(xs))
    braces: i64 = rust_count_braces_cabi(text)
    pt.weight = i32(int(pt.weight) + braces)
    return float(e) + pt.x + float(pt.y) + float(len(xs)) + float(len(text))
"#;

    // 3. Strict TypeScript using `interface` POD struct + `SliceF32` `.length`
    let ts_src = r#"
interface PodPoint {
    x: f64;
    y: f32;
    weight: i32;
}

export function ts_slice_weighted_sum(xs: SliceF32, pt: Ptr<PodPoint>): f64 {
    let acc: f64 = 0.0;
    for (let i: i64 = 0; i < xs.length; i++) {
        acc += f64(xs[i]) * f64(pt.weight);
    }
    return acc + pt.x;
}
"#;

    let pipeline = LtoPipeline::default_host();
    let artifact = pipeline
        .compile_and_link(
            &[
                SourceUnit::Rust {
                    name: "dsp_and_scan".into(),
                    source: rust_src.into(),
                },
                SourceUnit::Python {
                    name: "py_t1".into(),
                    source: py_src.into(),
                },
                SourceUnit::TypeScript {
                    name: "ts_t1".into(),
                    source: ts_src.into(),
                },
            ],
            &work,
            &so,
        )
        .expect("Tier 1 3-language LTO compile failed");

    assert_eq!(
        artifact.merged_ir.classify_tier(),
        CapabilityTier::Tier1SlicesStructsF32
    );
    // Verify #1: rustc LLVM 23 -> LLVM 21 sanitizer ingested the slice-using `.rs` unit directly
    // into Full LTO bitcode (zero `@plt` interposition on slice calls AND 100% zero-call inlining
    // of `rust_bias_f32_cabi` from the same Rust bitcode unit into Python!).
    assert!(
        artifact
            .inline_report
            .is_inlined("py_tier1_pipeline", "rust_bias_f32_cabi"),
        "expected rust_bias_f32_cabi to be LTO-inlined into py_tier1_pipeline; remaining={:?}",
        artifact.inline_report.remaining_calls
    );
    let py_calls = artifact
        .inline_report
        .remaining_calls
        .get("py_tier1_pipeline")
        .cloned()
        .unwrap_or_default();
    assert!(
        !py_calls.iter().any(|c| c.ends_with("@plt")),
        "expected zero @plt calls after LLVM 23->21 LTO bitcode sanitization; got {py_calls:?}"
    );

    let lib = NativeLibrary::load(&artifact.so_path).expect("dlopen failed");
    type PyTier1Fn = unsafe extern "C" fn(CSliceF32, CSliceU8, *mut PodPoint) -> f64;
    type TsTier1Fn = unsafe extern "C" fn(CSliceF32, *const PodPoint) -> f64;

    let py_fn: PyTier1Fn = unsafe { lib.get_symbol("py_tier1_pipeline").unwrap() };
    let ts_fn: TsTier1Fn = unsafe { lib.get_symbol("ts_slice_weighted_sum").unwrap() };

    let samples: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0]; // energy = 1+4+9+16 = 30.0, sum = 10.0
    let text = b"{\"a\":{1}}"; // len = 9, braces = 4
    let mut pt = PodPoint {
        x: 2.5,
        y: 1.5,
        weight: 10,
    };

    let py_res = unsafe {
        py_fn(
            CSliceF32 {
                ptr: samples.as_ptr(),
                len: samples.len() as i64,
            },
            CSliceU8 {
                ptr: text.as_ptr(),
                len: text.len() as i64,
            },
            &mut pt as *mut PodPoint,
        )
    };
    // energy(30) + x(2.5) + y(1.5) + len(xs)(4) + len(text)(9) = 47.0
    assert!((py_res - 47.0).abs() < 1e-6, "got {py_res}");
    // pt.weight mutated in-place: 10 + 4 braces = 14
    assert_eq!(pt.weight, 14);

    let ts_res = unsafe {
        ts_fn(
            CSliceF32 {
                ptr: samples.as_ptr(),
                len: samples.len() as i64,
            },
            &pt as *const PodPoint,
        )
    };
    // sum(10.0) * weight(14) + x(2.5) = 142.5
    assert!((ts_res - 142.5).abs() < 1e-6, "got {ts_res}");

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn test_tier2_option_result_arena_vec_and_meta_exec_bridge() {
    let work = temp_dir("tier2");
    let so = work.join("libtier2.so");

    // 1. Tier-2 Python using `Optional[int]`, `Result[int]`, and bump-allocated `ArenaVec[int]`
    //    with dynamic growth (`cap=2` -> 20 pushes -> doubling copies inside stack arena, 0 malloc!)
    let py_src = r#"
def py_safe_div(a: int, b: int) -> Optional[int]:
    if b == 0:
        return none_i64()
    return some_i64(a // b)

def py_checked_positive(x: int) -> Result[int]:
    if x < 0:
        return err_i64(42)
    return ok_i64(x * 3)

def py_arena_filter_squares(arena: Arena, n: int) -> int:
    v: ArenaVec[int] = arena_vec_i64(arena, 2)
    for i in range(n):
        if i % 2 == 1:
            vec_push(v, arena, i * i)
    acc: int = 0
    for j in range(len(v)):
        acc += v[j]
    return acc

def py_tier2_combo(a: int, b: int, x: int) -> int:
    q: Optional[int] = py_safe_div(a, b)
    r: Result[int] = py_checked_positive(x)
    return unwrap_or(q, -1) + unwrap_or(r, -10)
"#;

    // 2. Tier-2 `axon-meta-exec` SemanticModule JSON lowered directly into native LLVM IR!
    let semantic_json = r#"{
      "name": "meta_policy_mod",
      "types": {
        "RouteConfig": {
          "name": "RouteConfig",
          "fields": [
            { "name": "max_tokens", "ty": "i64" },
            { "name": "threshold", "ty": "f64" }
          ]
        }
      },
      "functions": {
        "meta_admit_score": {
          "name": "meta_admit_score",
          "params": [
            { "name": "x", "ty": "i64" },
            { "name": "y", "ty": "i64" }
          ],
          "return_type": "i64",
          "ops": [
            { "op": "const", "dst": "c1", "ty": "i64", "value": { "kind": "i64", "value": 100 } },
            { "op": "mul", "dst": "p", "lhs": "x", "rhs": "y" },
            { "op": "gt", "dst": "big", "lhs": "p", "rhs": "c1" },
            { "op": "select", "dst": "res", "cond": "big", "then_val": "c1", "else_val": "p" },
            { "op": "return", "value": "res" }
          ]
        }
      }
    }"#;

    let meta_poly = lower_semantic_module_json(semantic_json).expect("meta_bridge lower failed");
    assert_eq!(meta_poly.structs.len(), 1);
    assert_eq!(meta_poly.structs[0].name, "RouteConfig");

    let pipeline = LtoPipeline::default_host();
    let artifact = pipeline
        .compile_and_link(
            &[
                SourceUnit::Python {
                    name: "py_t2".into(),
                    source: py_src.into(),
                },
                SourceUnit::PolyIr(meta_poly),
            ],
            &work,
            &so,
        )
        .expect("Tier 2 LTO compile failed");

    assert_eq!(
        artifact.merged_ir.classify_tier(),
        CapabilityTier::Tier2ArenaAndStructured
    );

    let lib = NativeLibrary::load(&artifact.so_path).expect("dlopen failed");
    type ArenaFn = unsafe extern "C" fn(*mut CArena, i64) -> i64;
    type ComboFn = unsafe extern "C" fn(i64, i64, i64) -> i64;
    type MetaFn = unsafe extern "C" fn(i64, i64) -> i64;

    let arena_fn: ArenaFn = unsafe { lib.get_symbol("py_arena_filter_squares").unwrap() };
    let combo_fn: ComboFn = unsafe { lib.get_symbol("py_tier2_combo").unwrap() };
    let meta_fn: MetaFn = unsafe { lib.get_symbol("meta_admit_score").unwrap() };

    // 4 KiB stack scratch arena (zero heap allocations, zero GC)
    let mut backing = vec![0u8; 4096];
    let mut arena = CArena {
        base: backing.as_mut_ptr(),
        offset: 0,
        cap: backing.len() as i64,
    };
    // Odd squares < 20: 1^2 + 3^2 + 5^2 + ... + 19^2 = 1330 (10 pushes -> triggers cap 2->4->8->16!)
    let sq_sum = unsafe { arena_fn(&mut arena as *mut CArena, 20) };
    assert_eq!(sq_sum, 1330);
    assert!(arena.offset > 0 && arena.offset <= 4096);

    // Option/Result combinations
    assert_eq!(unsafe { combo_fn(20, 4, 5) }, 5 + 15);
    assert_eq!(unsafe { combo_fn(20, 0, 5) }, -1 + 15);
    assert_eq!(unsafe { combo_fn(20, 0, -3) }, -1 + -10);

    // Lowered `axon-meta-exec` SemanticModule function
    assert_eq!(unsafe { meta_fn(7, 8) }, 56);
    assert_eq!(unsafe { meta_fn(12, 12) }, 100);

    let _ = fs::remove_dir_all(&work);
}
