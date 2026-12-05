use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axon_polyglot::{
    emit_tier3c4_dyn_runtime_c, lower_async_task_to_poll_sm, AsyncStep, AsyncTaskSpec, AxonDynVal,
    BinOp, BuildUnitSpec, Expr, LtoPipeline, MetaBuildDriver, MetaBuildGraph, NativeLibrary,
    PolyModule, PolyType, SourceUnit, DYN_TAG_DICT, DYN_TAG_FLOAT, DYN_TAG_INT, DYN_TAG_LIST,
};

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct COptI64 {
    is_some: bool,
    val: i64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct CPipelineFuture {
    state: i32,
    seed: i64,
    first_io: i64,
    second_io: i64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct CDynArena {
    base: *mut u8,
    offset: i64,
    cap: i64,
}

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!("axon_t3c34_{tag}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&p).unwrap();
    p
}

static POLL_TICK: AtomicI64 = AtomicI64::new(0);

/// Simulates a non-blocking reactor: returns Pending on first call for each tag, Ready on second!
extern "C" fn mock_async_reactor_poll(tag: i64, arg: i64) -> COptI64 {
    let t = POLL_TICK.fetch_add(1, Ordering::SeqCst);
    if t % 2 == 0 {
        COptI64 {
            is_some: false,
            val: 0,
        }
    } else {
        COptI64 {
            is_some: true,
            val: arg * 10 + tag,
        }
    }
}

#[test]
fn test_tier3c3_stackless_async_future_poll_state_machine() {
    let work = temp_dir("async");
    let so = work.join("libt3c3_async.so");
    let mut module = PolyModule::new("tier3c3_async_mod");

    // Stackless async pipeline with TWO `.await` suspension points:
    //   async fn fetch_and_combine(seed: i64) -> i64 {
    //       let first_io = await io(tag=1, seed + 5);
    //       let second_io = await io(tag=2, first_io + 3);
    //       return first_io + second_io;
    //   }
    let (_sid, init_fn, poll_fn) = lower_async_task_to_poll_sm(
        &mut module,
        &AsyncTaskSpec {
            task_name: "fetch_and_combine".into(),
            state_fields: vec![
                ("seed".into(), PolyType::I64),
                ("first_io".into(), PolyType::I64),
                ("second_io".into(), PolyType::I64),
            ],
            init_params: vec![("seed".into(), PolyType::I64)],
            steps: vec![
                AsyncStep::AwaitPoll {
                    poll_tag: 1,
                    arg: Expr::bin(
                        BinOp::Add,
                        Expr::Field {
                            base: Box::new(Expr::var("st")),
                            field: "seed".into(),
                        },
                        Expr::int(5),
                    ),
                    dst_field: "first_io".into(),
                },
                AsyncStep::AwaitPoll {
                    poll_tag: 2,
                    arg: Expr::bin(
                        BinOp::Add,
                        Expr::Field {
                            base: Box::new(Expr::var("st")),
                            field: "first_io".into(),
                        },
                        Expr::int(3),
                    ),
                    dst_field: "second_io".into(),
                },
                AsyncStep::Ready {
                    value: Expr::bin(
                        BinOp::Add,
                        Expr::Field {
                            base: Box::new(Expr::var("st")),
                            field: "first_io".into(),
                        },
                        Expr::Field {
                            base: Box::new(Expr::var("st")),
                            field: "second_io".into(),
                        },
                    ),
                },
            ],
        },
    );

    let pipeline = LtoPipeline::default_host();
    let artifact = pipeline
        .compile_and_link(&[SourceUnit::PolyIr(module)], &work, &so)
        .expect("Tier 3C-3 async SM compile failed");
    let lib = NativeLibrary::load(&artifact.so_path).unwrap();

    type InitFn = unsafe extern "C" fn(*mut CPipelineFuture, i64);
    type PollFn =
        unsafe extern "C" fn(*mut CPipelineFuture, extern "C" fn(i64, i64) -> COptI64) -> COptI64;

    let init: InitFn = unsafe { lib.get_symbol(&init_fn).unwrap() };
    let poll: PollFn = unsafe { lib.get_symbol(&poll_fn).unwrap() };

    POLL_TICK.store(0, Ordering::SeqCst);
    let mut fut = CPipelineFuture {
        state: 0,
        seed: 0,
        first_io: 0,
        second_io: 0,
    };
    unsafe { init(&mut fut as *mut CPipelineFuture, 7) };

    // Poll 1: tick 0 -> Pending on await #1
    let p1 = unsafe { poll(&mut fut as *mut CPipelineFuture, mock_async_reactor_poll) };
    assert!(!p1.is_some);
    assert_eq!(fut.state, 0);

    // Poll 2: tick 1 -> Ready on await #1 (first_io = (7+5)*10 + 1 = 121), advances to state 1 -> tick 2 -> Pending on await #2
    let p2 = unsafe { poll(&mut fut as *mut CPipelineFuture, mock_async_reactor_poll) };
    assert!(!p2.is_some);
    assert_eq!(fut.state, 1);
    assert_eq!(fut.first_io, 121);

    // Poll 3: tick 3 -> Ready on await #2 (second_io = (121+3)*10 + 2 = 1242) -> Ready(121 + 1242 = 1363)!
    let p3 = unsafe { poll(&mut fut as *mut CPipelineFuture, mock_async_reactor_poll) };
    assert!(p3.is_some);
    assert_eq!(p3.val, 1363);
    assert_eq!(fut.state, 3);

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn test_tier3c4_dynval_runtime_and_unified_meta_build_graph_cache() {
    let cache = temp_dir("buildgraph_cache");

    let mut graph = MetaBuildGraph::new("axon_unified_poly");
    graph.add_node("dyn_rt", BuildUnitSpec::IncludeTier3C4DynRuntime, vec![]);
    graph.add_node(
        "py_math",
        BuildUnitSpec::Python {
            source: "def py_sq_add(a: int, b: int) -> int:\n    return a * a + b\n".into(),
        },
        vec!["dyn_rt".into()],
    );
    graph.add_node(
        "ts_math",
        BuildUnitSpec::TypeScript {
            source: "export function ts_mix(x: i64): i64 { return x * 3 + 1; }\n".into(),
        },
        vec!["py_math".into()],
    );

    let driver = MetaBuildDriver::new(&cache);
    // Cold build
    let r1 = driver.build(&graph).expect("MetaBuildDriver cold build failed");
    assert!(!r1.cache_hit);
    assert_eq!(r1.topo_order, vec!["dyn_rt", "py_math", "ts_math"]);
    assert!(r1.so_path.is_file());

    // Warm content-addressed cache hit (0 recompile!)
    let r2 = driver.build(&graph).expect("MetaBuildDriver warm build failed");
    assert!(r2.cache_hit);
    assert_eq!(r1.content_digest, r2.content_digest);
    assert!(r2.wall_ms < r1.wall_ms);

    // Cycle detection fail-closed check
    let mut cyclic = MetaBuildGraph::new("cyclic");
    cyclic.add_node(
        "a",
        BuildUnitSpec::C { source: emit_tier3c4_dyn_runtime_c().into() },
        vec!["b".into()],
    );
    cyclic.add_node(
        "b",
        BuildUnitSpec::C { source: String::new() },
        vec!["a".into()],
    );
    assert!(cyclic.topo_sort().is_err());

    // Execute Tier 3C-4 dynamic runtime (`AxonDynVal` add + `DynList` + `DynDict`) AND Python/TS from the ONE unified `.so`!
    let lib = NativeLibrary::load(&r1.so_path).unwrap();
    let py_sq: unsafe extern "C" fn(i64, i64) -> i64 =
        unsafe { lib.get_symbol("py_sq_add").unwrap() };
    let ts_mix: unsafe extern "C" fn(i64) -> i64 = unsafe { lib.get_symbol("ts_mix").unwrap() };
    assert_eq!(unsafe { py_sq(6, 5) }, 41);
    assert_eq!(unsafe { ts_mix(10) }, 31);

    let dyn_add: unsafe extern "C" fn(AxonDynVal, AxonDynVal) -> AxonDynVal =
        unsafe { lib.get_symbol("axon_dyn_add").unwrap() };
    let list_new: unsafe extern "C" fn(*mut CDynArena, i64) -> AxonDynVal =
        unsafe { lib.get_symbol("axon_dyn_list_new").unwrap() };
    let list_push: unsafe extern "C" fn(AxonDynVal, *mut CDynArena, AxonDynVal) -> i64 =
        unsafe { lib.get_symbol("axon_dyn_list_push").unwrap() };
    let list_get: unsafe extern "C" fn(AxonDynVal, i64) -> AxonDynVal =
        unsafe { lib.get_symbol("axon_dyn_list_get").unwrap() };
    let dict_new: unsafe extern "C" fn(*mut CDynArena, i64) -> AxonDynVal =
        unsafe { lib.get_symbol("axon_dyn_dict_new").unwrap() };
    let dict_set: unsafe extern "C" fn(AxonDynVal, i64, AxonDynVal) -> i64 =
        unsafe { lib.get_symbol("axon_dyn_dict_set").unwrap() };
    let dict_get: unsafe extern "C" fn(AxonDynVal, i64) -> AxonDynVal =
        unsafe { lib.get_symbol("axon_dyn_dict_get").unwrap() };

    // Dynamic int + float promotion
    let sum_if = unsafe { dyn_add(AxonDynVal::int_val(10), AxonDynVal::float_val(2.5)) };
    assert_eq!(sum_if.tag, DYN_TAG_FLOAT);
    assert!((sum_if.as_f64().unwrap() - 12.5).abs() < 1e-9);

    // Zero-GC arena DynList & DynDict
    let mut buf = vec![0u8; 8192];
    let mut arena = CDynArena {
        base: buf.as_mut_ptr(),
        offset: 0,
        cap: buf.len() as i64,
    };

    let lst = unsafe { list_new(&mut arena as *mut CDynArena, 4) };
    assert_eq!(lst.tag, DYN_TAG_LIST);
    for i in 0..10 {
        let len = unsafe { list_push(lst, &mut arena as *mut CDynArena, AxonDynVal::int_val(i * 7)) };
        assert_eq!(len, i + 1);
    }
    let item5 = unsafe { list_get(lst, 5) };
    assert_eq!(item5.tag, DYN_TAG_INT);
    assert_eq!(item5.payload, 35);

    let dct = unsafe { dict_new(&mut arena as *mut CDynArena, 8) };
    assert_eq!(dct.tag, DYN_TAG_DICT);
    unsafe { dict_set(dct, 0x1111, AxonDynVal::int_val(999)) };
    unsafe { dict_set(dct, 0x2222, AxonDynVal::float_val(3.14)) };
    let v1 = unsafe { dict_get(dct, 0x1111) };
    let v2 = unsafe { dict_get(dct, 0x2222) };
    assert_eq!(v1, AxonDynVal::int_val(999));
    assert!((v2.as_f64().unwrap() - 3.14).abs() < 1e-9);

    println!(
        "[MetaBuildDriver] cold={:.1}ms -> warm_cache_hit={:.3}ms | speedup={:.1}x",
        r1.wall_ms,
        r2.wall_ms,
        r1.wall_ms / r2.wall_ms.max(0.001)
    );

    let _ = fs::remove_dir_all(&cache);
}
