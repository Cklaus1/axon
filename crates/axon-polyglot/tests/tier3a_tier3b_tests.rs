use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axon_polyglot::{
    fuse_iterator_pipeline, lower_rust_iterator_fn_to_c, lower_stackless_generator,
    monomorphize_template, outline_python_hot_regions, outline_ts_hot_regions, BinOp,
    CapabilityTier, EnumDef, EnumVariant, Expr, GenericFnTemplate, IterSource, IterStage,
    IterTerminal, IteratorPipeline, LtoPipeline, MatchArm, NativeLibrary, OutlineDisposition,
    Param, PolyFunction, PolyModule, PolyType, SourceLang, SourceUnit, StacklessGeneratorSpec,
    Stmt,
};

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct CSliceI64 {
    ptr: *const i64,
    len: i64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct CSliceF32 {
    ptr: *const f32,
    len: i64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct CSliceF64 {
    ptr: *const f64,
    len: i64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct CEnum {
    tag: i32,
    payload: i64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct COptI64 {
    is_some: bool,
    val: i64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct CGenState {
    state: i32,
    cur: i64,
    end: i64,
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
    let p = std::env::temp_dir().join(format!("axon_t3_{tag}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&p).unwrap();
    p
}

static HOST_CB_CALLS: AtomicI64 = AtomicI64::new(0);

extern "C" fn slow_path_host_callback(x: i64) -> i64 {
    HOST_CB_CALLS.fetch_add(1, Ordering::SeqCst);
    x * -100
}

#[test]
fn test_tier3a_hybrid_python_outliner_deopt_and_live_cpython_fallback() {
    let work = temp_dir("3a_py");
    let so = work.join("libtier3a_py.so");

    // Realistic dynamic Python module mixing Tier-3C orchestration with a hot Tier-0/1 loop!
    let dynamic_py = r#"
import json

def load_config_json(path: str):
    with open(path, 'r') as f:
        return json.loads(f.read())

async def fetch_remote(url: str):
    return await url

def dangerous_eval(expr: str):
    return eval(expr)

def hot_triangular_sum(n: int) -> int:
    acc: int = 0
    for i in range(n):
        acc += (i * 3 + 1)
    return acc
"#;

    let plan = outline_python_hot_regions("hybrid_py_mod", dynamic_py, true);
    assert_eq!(plan.outlined_count(), 1);
    assert_eq!(plan.delegated_tier3c_count(), 3);
    assert_eq!(
        plan.module.classify_tier(),
        CapabilityTier::Tier3AHybridOutlining
    );
    assert!(plan.functions.iter().any(|f| {
        f.name == "dangerous_eval"
            && matches!(f.disposition, OutlineDisposition::DelegatedTier3C { .. })
    }));
    assert!(plan.functions.iter().any(|f| {
        f.name == "hot_triangular_sum"
            && matches!(
                f.disposition,
                OutlineDisposition::OutlinedNative {
                    deopt_guarded: true,
                    ..
                }
            )
    }));

    // Compile the outlined Tier-3A guarded kernel with real LLVM 21
    let pipeline = LtoPipeline::default_host();
    let artifact = pipeline
        .compile_and_link(&[SourceUnit::PolyIr(plan.module)], &work, &so)
        .expect("Tier 3A LLVM compile failed");

    // Execute the auto-generated Python ctypes wrapper in real CPython!
    let wrapper_py = work.join("hybrid_wrapper.py");
    let driver = format!(
        "{}\n\n\
         stats = bind_axon_native({:?})\n\
         r_fast = hot_triangular_sum(1000)\n\
         expected_fast = sum(i * 3 + 1 for i in range(1000))\n\
         assert r_fast == expected_fast, f'fast mismatch: {{r_fast}} != {{expected_fast}}'\n\
         assert stats['native_hits'] == 1 and stats['deopt_fallbacks'] == 0, stats\n\
         # Exceed speculative guard (|n| > 10_000_000) -> clean deopt bailout to CPython!\n\
         r_deopt = hot_triangular_sum(-10_000_001)\n\
         assert r_deopt == 0, r_deopt\n\
         assert stats['deopt_fallbacks'] == 1, stats\n\
         print('TIER3A_CPYTHON_DEOPT_OK', r_fast, stats)\n",
        plan.host_wrapper_source,
        artifact.so_path.to_string_lossy()
    );
    fs::write(&wrapper_py, driver).unwrap();

    let out = Command::new("python3")
        .arg(&wrapper_py)
        .output()
        .expect("failed to invoke python3");
    assert!(
        out.status.success(),
        "Tier 3A CPython driver failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("TIER3A_CPYTHON_DEOPT_OK"), "stdout={stdout}");

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn test_tier3a_host_callback_trampoline_and_ts_outliner() {
    let work = temp_dir("3a_cb");
    let so = work.join("libtier3a_cb.so");

    // 1. Native kernel that executes fast-path items inline and invokes a host callback ONLY on rare `x < 0`
    let mut mod_cb = PolyModule::new("tier3a_callback_mod");
    mod_cb.functions.push(PolyFunction {
        name: "hybrid_process_with_cb".into(),
        source_lang: SourceLang::PolyIr,
        params: vec![
            Param::new("xs", PolyType::SliceI64),
            Param {
                name: "on_neg".into(),
                ty: PolyType::FnPtr,
                noalias: false,
            },
        ],
        ret_type: PolyType::I64,
        noalias: true,
        pure: false,
        fast_math: false,
        gpu_kernel: false,
        body: vec![
            Stmt::VarDecl {
                name: "acc".into(),
                ty: Some(PolyType::I64),
                init: Expr::int(0),
            },
            Stmt::ForRange {
                var: "i".into(),
                start: Expr::int(0),
                end: Expr::Len {
                    expr: Box::new(Expr::var("xs")),
                },
                step: None,
                body: vec![
                    Stmt::VarDecl {
                        name: "v".into(),
                        ty: Some(PolyType::I64),
                        init: Expr::Index {
                            base: Box::new(Expr::var("xs")),
                            index: Box::new(Expr::var("i")),
                        },
                    },
                    Stmt::If {
                        cond: Expr::bin(BinOp::Lt, Expr::var("v"), Expr::int(0)),
                        then_body: vec![Stmt::Assign {
                            name: "acc".into(),
                            value: Expr::bin(
                                BinOp::Add,
                                Expr::var("acc"),
                                Expr::HostCallback {
                                    fn_ptr: Box::new(Expr::var("on_neg")),
                                    args: vec![Expr::var("v")],
                                    ret_ty: PolyType::I64,
                                },
                            ),
                        }],
                        else_body: vec![Stmt::Assign {
                            name: "acc".into(),
                            value: Expr::bin(BinOp::Add, Expr::var("acc"), Expr::var("v")),
                        }],
                    },
                ],
            },
            Stmt::Return {
                value: Some(Expr::var("acc")),
            },
        ],
    });

    // 2. Dynamic TypeScript outliner separating Tier-3C async/JSON from compilable hot kernel
    let dynamic_ts = r#"
export async function fetchAndLog(url: string) {
    const resp = await fetch(url);
    console.log(resp);
    return resp;
}

export function parsePayload(raw: string) {
    return JSON.parse(raw);
}

export function ts_hot_l1_norm(xs: SliceF32): f64 {
    let acc: f64 = 0.0;
    for (let i: i64 = 0; i < xs.length; i++) {
        let v: f64 = f64(xs[i]);
        acc += v < 0.0 ? -v : v;
    }
    return acc;
}
"#;
    let ts_plan = outline_ts_hot_regions("hybrid_ts_mod", dynamic_ts);
    assert_eq!(ts_plan.outlined_count(), 1);
    assert_eq!(ts_plan.delegated_tier3c_count(), 2);

    let pipeline = LtoPipeline::default_host();
    let artifact = pipeline
        .compile_and_link(
            &[SourceUnit::PolyIr(mod_cb), SourceUnit::PolyIr(ts_plan.module)],
            &work,
            &so,
        )
        .expect("Tier 3A callback+TS LTO failed");

    let lib = NativeLibrary::load(&artifact.so_path).unwrap();
    type CbKernel = unsafe extern "C" fn(CSliceI64, extern "C" fn(i64) -> i64) -> i64;
    type TsNorm = unsafe extern "C" fn(CSliceF32) -> f64;

    let cb_fn: CbKernel = unsafe { lib.get_symbol("hybrid_process_with_cb").unwrap() };
    let norm_fn: TsNorm = unsafe { lib.get_symbol("ts_hot_l1_norm").unwrap() };

    HOST_CB_CALLS.store(0, Ordering::SeqCst);
    let data = vec![10i64, -2, 5, -3, 7];
    // Fast path: 10 + 5 + 7 = 22; Slow callbacks: (-2)*(-100) + (-3)*(-100) = 500 -> total 522
    let res = unsafe {
        cb_fn(
            CSliceI64 {
                ptr: data.as_ptr(),
                len: data.len() as i64,
            },
            slow_path_host_callback,
        )
    };
    assert_eq!(res, 522);
    assert_eq!(HOST_CB_CALLS.load(Ordering::SeqCst), 2);

    let f32s = vec![-1.5f32, 2.0, -3.5, 4.0];
    let norm = unsafe {
        norm_fn(CSliceF32 {
            ptr: f32s.as_ptr(),
            len: f32s.len() as i64,
        })
    };
    assert!((norm - 11.0).abs() < 1e-6);

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn test_tier3b_monomorph_iterator_fusion_enums_and_stackless_generator() {
    let work = temp_dir("3b_all");
    let so = work.join("libtier3b.so");
    let mut module = PolyModule::new("tier3b_closed_world_mod");

    // 1. Closed-world generic monomorphization: `sum_slice<T>` specialized to i64, f32, f64
    let sum_template = GenericFnTemplate {
        base_name: "generic_sum".into(),
        body_builder: |elem_ty, slice_ty| {
            let zero = if elem_ty.is_float() {
                Expr::Cast {
                    expr: Box::new(Expr::float(0.0)),
                    target: elem_ty,
                }
            } else {
                Expr::Cast {
                    expr: Box::new(Expr::int(0)),
                    target: elem_ty,
                }
            };
            PolyFunction {
                name: String::new(),
                source_lang: SourceLang::PolyIr,
                params: vec![Param::new("xs", slice_ty)],
                ret_type: elem_ty,
                noalias: true,
                pure: false,
                fast_math: false,
        gpu_kernel: false,
                body: vec![
                    Stmt::VarDecl {
                        name: "acc".into(),
                        ty: Some(elem_ty),
                        init: zero,
                    },
                    Stmt::ForRange {
                        var: "i".into(),
                        start: Expr::int(0),
                        end: Expr::Len {
                            expr: Box::new(Expr::var("xs")),
                        },
                        step: None,
                        body: vec![Stmt::Assign {
                            name: "acc".into(),
                            value: Expr::bin(
                                BinOp::Add,
                                Expr::var("acc"),
                                Expr::Index {
                                    base: Box::new(Expr::var("xs")),
                                    index: Box::new(Expr::var("i")),
                                },
                            ),
                        }],
                    },
                    Stmt::Return {
                        value: Some(Expr::var("acc")),
                    },
                ],
            }
        },
    };
    let spec_names =
        monomorphize_template(&mut module, &sum_template, &[PolyType::I64, PolyType::F32, PolyType::F64])
            .unwrap();
    assert_eq!(
        spec_names,
        vec!["generic_sum__i64", "generic_sum__f32", "generic_sum__f64"]
    );

    // 2. Zero-allocation iterator/closure fusion:
    //    `xs.iter().filter(|x| x > 0).map(|x| x * x).take(3).sum()`
    let fused_sum = fuse_iterator_pipeline(&IteratorPipeline {
        fn_name: "iter_pos_sq_take3_sum".into(),
        source: IterSource::Slice {
            param_name: "xs".into(),
            slice_ty: PolyType::SliceI64,
        },
        extra_params: vec![],
        stages: vec![
            IterStage::Filter {
                param: "x".into(),
                pred: Expr::bin(BinOp::Gt, Expr::var("x"), Expr::int(0)),
            },
            IterStage::Map {
                param: "x".into(),
                out_ty: PolyType::I64,
                expr: Expr::bin(BinOp::Mul, Expr::var("x"), Expr::var("x")),
            },
            IterStage::Take {
                limit: Expr::int(3),
            },
        ],
        terminal: IterTerminal::Sum {
            ret_ty: PolyType::I64,
        },
    })
    .unwrap();
    module.functions.push(fused_sum);

    // 2b. Iterator fusion collecting directly into a Tier-2 zero-GC `ArenaVecI64`!
    let fused_collect = fuse_iterator_pipeline(&IteratorPipeline {
        fn_name: "iter_even_double_arena".into(),
        source: IterSource::Slice {
            param_name: "xs".into(),
            slice_ty: PolyType::SliceI64,
        },
        extra_params: vec![],
        stages: vec![
            IterStage::Filter {
                param: "x".into(),
                pred: Expr::bin(
                    BinOp::Eq,
                    Expr::bin(BinOp::Mod, Expr::var("x"), Expr::int(2)),
                    Expr::int(0),
                ),
            },
            IterStage::Map {
                param: "x".into(),
                out_ty: PolyType::I64,
                expr: Expr::bin(BinOp::Mul, Expr::var("x"), Expr::int(2)),
            },
        ],
        terminal: IterTerminal::CollectArena {
            arena_param: "arena".into(),
            vec_ty: PolyType::ArenaVecI64,
            initial_cap: 2,
        },
    })
    .unwrap();
    module.functions.push(fused_collect);

    // 3. Closed-world algebraic enum (`EvalVal = Int(i64) | Float(f64) | Neg(i64)`) + LLVM `switch`!
    let eval_enum_id = module.add_enum(EnumDef {
        name: "EvalVal".into(),
        variants: vec![
            EnumVariant {
                name: "Int".into(),
                tag: 0,
                payload_ty: Some(PolyType::I64),
            },
            EnumVariant {
                name: "Float".into(),
                tag: 1,
                payload_ty: Some(PolyType::F64),
            },
            EnumVariant {
                name: "Neg".into(),
                tag: 2,
                payload_ty: Some(PolyType::I64),
            },
        ],
    });
    module.functions.push(PolyFunction {
        name: "eval_tagged_enum".into(),
        source_lang: SourceLang::PolyIr,
        params: vec![Param::new("v", PolyType::Enum(eval_enum_id))],
        ret_type: PolyType::F64,
        noalias: true,
        pure: true,
        fast_math: false,
        gpu_kernel: false,
        body: vec![Stmt::MatchEnum {
            scrutinee: Expr::var("v"),
            arms: vec![
                MatchArm {
                    tag: 0,
                    binding: Some(("i".into(), PolyType::I64)),
                    body: vec![Stmt::Return {
                        value: Some(Expr::Cast {
                            expr: Box::new(Expr::var("i")),
                            target: PolyType::F64,
                        }),
                    }],
                },
                MatchArm {
                    tag: 1,
                    binding: Some(("f".into(), PolyType::F64)),
                    body: vec![Stmt::Return {
                        value: Some(Expr::bin(BinOp::Mul, Expr::var("f"), Expr::float(2.0))),
                    }],
                },
                MatchArm {
                    tag: 2,
                    binding: Some(("n".into(), PolyType::I64)),
                    body: vec![Stmt::Return {
                        value: Some(Expr::Cast {
                            expr: Box::new(Expr::bin(BinOp::Sub, Expr::int(0), Expr::var("n"))),
                            target: PolyType::F64,
                        }),
                    }],
                },
            ],
            default_body: vec![Stmt::Return {
                value: Some(Expr::float(-999.0)),
            }],
        }],
    });

    // 4. Stackless state-machine generator (`yield x * 10 for x in start..end if x % 2 == 0`)
    let (_st_id, init_sym, next_sym) = lower_stackless_generator(
        &mut module,
        &StacklessGeneratorSpec {
            gen_name: "even_tens".into(),
            elem_var: "x".into(),
            filter_pred: Some(Expr::bin(
                BinOp::Eq,
                Expr::bin(BinOp::Mod, Expr::var("x"), Expr::int(2)),
                Expr::int(0),
            )),
            yield_expr: Expr::bin(BinOp::Mul, Expr::var("x"), Expr::int(10)),
        },
    );

    // 5. Idiomatic Rust `.iter().copied().filter().map().sum()` -> fused C kernel for `axon-superopt`
    let lowered = lower_rust_iterator_fn_to_c(
        "pub fn sum_pos_sq(xs: &[i64]) -> i64 { xs.iter().copied().filter(|&x| x > 0).map(|x| x * x).sum() }",
    )
    .expect("Rust iterator lowering failed");
    assert_eq!(lowered.abi_class, "ArrayI64Reduce");
    assert!(lowered.c_source.contains("for (int64_t i = 0; i < n; i++)"));

    assert_eq!(module.classify_tier(), CapabilityTier::Tier3BClosedWorld);

    // Compile EVERYTHING into ONE native LLVM 21 `-O3 -flto=full` `.so`!
    let pipeline = LtoPipeline::default_host();
    let artifact = pipeline
        .compile_and_link(&[SourceUnit::PolyIr(module)], &work, &so)
        .expect("Tier 3B LLVM compile failed");
    let lib = NativeLibrary::load(&artifact.so_path).unwrap();

    // Verify monomorphized generics
    let sum_i64: unsafe extern "C" fn(CSliceI64) -> i64 =
        unsafe { lib.get_symbol("generic_sum__i64").unwrap() };
    let sum_f32: unsafe extern "C" fn(CSliceF32) -> f32 =
        unsafe { lib.get_symbol("generic_sum__f32").unwrap() };
    let sum_f64: unsafe extern "C" fn(CSliceF64) -> f64 =
        unsafe { lib.get_symbol("generic_sum__f64").unwrap() };

    let vi = vec![1i64, 2, 3, 4, 5];
    let vf32 = vec![0.5f32, 1.5, 2.0];
    let vf64 = vec![10.25f64, 20.75];
    assert_eq!(
        unsafe { sum_i64(CSliceI64 { ptr: vi.as_ptr(), len: vi.len() as i64 }) },
        15
    );
    assert!((unsafe { sum_f32(CSliceF32 { ptr: vf32.as_ptr(), len: vf32.len() as i64 }) } - 4.0).abs() < 1e-6);
    assert!((unsafe { sum_f64(CSliceF64 { ptr: vf64.as_ptr(), len: vf64.len() as i64 }) } - 31.0).abs() < 1e-9);

    // Verify fused iterator `.filter(>0).map(x*x).take(3).sum()`
    let iter_fn: unsafe extern "C" fn(CSliceI64) -> i64 =
        unsafe { lib.get_symbol("iter_pos_sq_take3_sum").unwrap() };
    let mix = vec![-5i64, 2, 0, 3, -1, 4, 10, 20];
    // First 3 positives are 2, 3, 4 -> 4 + 9 + 16 = 29 (10 and 20 skipped by .take(3)!)
    assert_eq!(
        unsafe { iter_fn(CSliceI64 { ptr: mix.as_ptr(), len: mix.len() as i64 }) },
        29
    );

    // Verify fused iterator `.collect_arena()` (returns 16-byte SysV ABI `CSliceI64` view into arena!)
    let collect_fn: unsafe extern "C" fn(CSliceI64, *mut CArena) -> CSliceI64 =
        unsafe { lib.get_symbol("iter_even_double_arena").unwrap() };
    let mut backing = vec![0u8; 1024];
    let mut arena = CArena {
        base: backing.as_mut_ptr(),
        offset: 0,
        cap: 1024,
    };
    let ev_in = vec![1i64, 2, 3, 4, 5, 6, 8];
    let slice_out = unsafe {
        collect_fn(
            CSliceI64 {
                ptr: ev_in.as_ptr(),
                len: ev_in.len() as i64,
            },
            &mut arena as *mut CArena,
        )
    };
    assert_eq!(slice_out.len, 4);
    let collected = unsafe { std::slice::from_raw_parts(slice_out.ptr, slice_out.len as usize) };
    assert_eq!(collected, &[4, 8, 12, 16]);

    // Verify algebraic enum O(1) LLVM `switch`
    let eval_fn: unsafe extern "C" fn(CEnum) -> f64 =
        unsafe { lib.get_symbol("eval_tagged_enum").unwrap() };
    assert!((unsafe { eval_fn(CEnum { tag: 0, payload: 42 }) } - 42.0).abs() < 1e-9);
    assert!(
        (unsafe { eval_fn(CEnum { tag: 1, payload: 3.5f64.to_bits() as i64 }) } - 7.0).abs() < 1e-9
    );
    assert!((unsafe { eval_fn(CEnum { tag: 2, payload: 17 }) } - (-17.0)).abs() < 1e-9);

    // Verify stackless state-machine generator (zero heap frames)
    let gen_init: unsafe extern "C" fn(*mut CGenState, i64, i64) =
        unsafe { lib.get_symbol(&init_sym).unwrap() };
    let gen_next: unsafe extern "C" fn(*mut CGenState) -> COptI64 =
        unsafe { lib.get_symbol(&next_sym).unwrap() };
    let mut st = CGenState {
        state: 0,
        cur: 0,
        end: 0,
    };
    unsafe { gen_init(&mut st as *mut CGenState, 1, 9) };
    let mut yielded = Vec::new();
    loop {
        let opt = unsafe { gen_next(&mut st as *mut CGenState) };
        if !opt.is_some {
            break;
        }
        yielded.push(opt.val);
    }
    // Evens in 1..9 are 2, 4, 6, 8 -> * 10 = [20, 40, 60, 80]
    assert_eq!(yielded, vec![20, 40, 60, 80]);
    assert_eq!(st.state, 1); // Done state reached cleanly
    assert!(!unsafe { gen_next(&mut st as *mut CGenState) }.is_some);

    let _ = fs::remove_dir_all(&work);
}
