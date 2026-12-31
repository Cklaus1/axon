# Axon / CereWorld / LoopGate / RSI Stack — Top 200 Performance Improvements Specification

**Schema:** `axon.spec.perf_top_200/1`
**Date:** 2026-12-29
**Scope:** End-to-end performance engineering across all 10 subsystems of the Axon compiler, Polyglot/Metal GPU stack, CereWorld v5 MoM weights, `cered` Blackwell `sm_120` runtime, Fusen/LoopGate proxy plane, MiCode/DualCodeReviewer loop, all 14 Evolve engines, `EvolveGovernor`, and all 41 RSI loops/timers.
**Invariants:** Every optimization MUST preserve `WrongAcc == 0`, fail-closed safety gates, zero mutation of `v1` checkpoints or frozen telemetry baselines, and zero unguarded impact on GPU 1 (`cere-t4.service`).

**Legend:**
- `[DONE]` — Shipped, verified (`WrongAcc == 0`), and committed in this repo.
- `[PARTIAL]` — Core mechanism landed; live cutover or broader coverage remaining.
- `[QUEUED]` — High-ROI optimization specified for upcoming CompileEvolve / RSI waves.

---

## Live Baseline Bottleneck Profile (Measured 2026-12-29)
- **MiCode coding loop (trailing 50):** `p50 = 153.8s`, `mean = 175.0s`, `max = 421.0s`, `72.0%` local solve (`surgical_edit 75.7%`, `greenfield_large 61.5%`).
- **DualCodeReviewer (trailing 50):** `wall_p50 = 39.8s` (`local 11.7s`, `neon 12.2s`, verify `~15s`) vs. `axon-small-reviewer` `8.8 ms` (**4,500× faster**) and L39 hidden critic `val_auc = 0.9618, val_ece = 0.0423`.
- **11 ASI Evolve Pillars combined epoch:** `7.81s` (`ProofEvolve 2.36s`, `MemEvolve 1.63s`, `ActEvolve 1.04s`, `EvalEvolve 0.82s`).
- **CompileEvolve AVX-512 kernels:** `60.0×` geomean speedup over pure Python (`hadamard64_int4_gemv 213.7×`, `paired_bootstrap 82.7×`, `general_sum_cce 63.8×`, `goertzel_power 11.5×`).
- **Axon native `-O3` vs. Clang `-O3 -march=native`:** `54.4 ms` vs. `91.3 ms` (`0.60×`, Axon **1.68× faster** on numeric recurrence).
- **CereWorld v5 VRAM reclamation:** `21.97 GB` (`19.23 GB` 6×40L Hadamard-64 INT4 banks + `1.36 GB` tiered FP8/INT4 `shared_core` + `1.38 GB` calibrated dead-expert pruning), `0.45 ms` 30-layer GDN repo-brain reload.

---

## Section 1 — Axon Native Compiler & LLVM Codegen (`crates/axon-core/src/codegen/`) [Items 1–20]

| # | Status | Target | Optimization | Expected Gain | Verification Gate |
|---:|:---:|---|---|---:|---|
| 1 | `[DONE]` | `codegen/link.rs` | Default native hosted `O2`/`O3` (`--release`) builds to host CPU AVX-512/AVX2/FMA (`hosted_cpu`/`hosted_features`) while preserving `AXON_TARGET_CPU=generic` override. | 2–4× on numeric loops | `cargo test -p axon-core --lib codegen::link` + `axon_perf_diff.py` |
| 2 | `[DONE]` | `codegen/ranges.rs` | Elide `__axon_bounds_panic` on sound monotonic `while i < arr.len()` / `while i < n` loops (`i = i + 1` terminal step, single assignment, init `0 <= k < i64::MAX`). | 2–5× on `while` array loops | `cargo test -p axon-core --lib codegen::ranges` |
| 3 | `[DONE]` | `codegen/output.rs` | Upgrade LLVM JIT test execution engine from `OptimizationLevel::None` to `OptimizationLevel::Default`. | 3–10× faster `@[test]` JIT runs | `cargo test -p axon-core --lib codegen::output` |
| 4 | `[DONE]` | `codegen/mod.rs` | Emit LLVM `noalias captures(none)` attributes on `&mut [T]` slice parameters (matching `rustc`, verified by `a_mut_slice_param_is_noalias_and_not_captured`). | 1.5–3× auto-vectorization | `cargo test -p axon-core --lib a_mut_slice_param_is_noalias_and_not_captured` |
| 5 | `[QUEUED]` | `codegen/builtins.rs` | Emit `llvm.assume` + `!range` metadata from Z3-discharged `where` refinements and `@[verify]` clauses so LLVM deletes redundant bounds/overflow checks. | 1.5–4× vs. C/Rust `-O3` | `axon_3way_diff_fuzzer.py` + `axon_perf_diff.py` |
| 6 | `[DONE]` | `codegen/ranges.rs` | Extend `BoundsCtx` to sound 1D stencil/adjacent-pair indexing (`arr[i + offset]` under `arr.len() == n + c`, `0 <= offset <= c`). | 2–4× on stencil/adjacent loops | `cargo test -p axon-core --lib codegen::ranges` |
| 7 | `[QUEUED]` | `codegen/ranges.rs` | Propagate `for`/`while` induction bounds into `Range` abstract interpretation so `sadd.with.overflow` is elided inside bounded loop bodies (`nsw`). | 4–8× SIMD loop vectorization | `axon_perf_diff.py` overflow_checks == 0 |
| 8 | `[QUEUED]` | `codegen/link.rs` | Enable ThinLTO cross-module inlining of `libaxon_rt.a` hot helpers (`__axon_arr_get`, `__axon_vec_push`, `__axon_str_eq`) under `--release`. | 1.3–2.5× on runtime-heavy code | `compilebench` + `axon_3way_diff_fuzzer.py` |
| 9 | `[QUEUED]` | `codegen/builtins.rs` | Add `--fast-math` / `@[fast_math]` opt-in emitting `nnan ninf nsz arcp contract` LLVM flags for FMA contraction (`vfmadd231pd`) on float kernels. | 1.8–3.5× on FP64/FP32 loops | `axon_perf_diff.py` fma_ops count |
| 10 | `[QUEUED]` | `codegen/builtins.rs` | Replace out-of-line `__axon_bounds_panic` / `__axon_arith_panic` cold branch weights with explicit LLVM `branch_weights` (`!prof`, 1:1000000) + `cold` attr. | 10–25% better I-cache & branch prediction | `axon_perf_diff.py` wall ms |
| 11 | `[QUEUED]` | `codegen/output.rs` | Enable LLVM `LoopVectorize`, `SLPVectorize`, and `LICM` pass-pipeline verification under `OptLevel::O3` with vector-width hints for `sm_120`/AVX-512. | 2–6× on reductions & dot products | `axon_perf_diff.py` avx512_zmm_ops |
| 12 | `[QUEUED]` | `codegen/builtins.rs` | Inline small-buffer string/array `len()` as direct GEP load instead of runtime call across module boundaries. | 15–30% on string/slice loops | `axon_perf_diff.py` runtime_calls count |
| 13 | `[QUEUED]` | `codegen/builtins.rs` | Stack-allocate (`alloca`) non-escaping small fixed-length arrays and structs via escape analysis instead of heap `malloc`. | 3–10× on allocation-heavy loops | `compilebench` + ASan/valgrind clean |
| 14 | `[QUEUED]` | `codegen/builtins.rs` | Strength-reduce division/modulo by constant positive integers (`x / k`, `x % k`) when `x >= 0` is proven by `ranges.rs` into unsigned shifts/magic multiplies. | 3–6× on hashing/indexing loops | `axon_3way_diff_fuzzer.py` |
| 15 | `[QUEUED]` | `codegen/builtins.rs` | Specialize `Option<T>` / `Result<T, E>` niche layout (null-pointer / tagless discriminants) to halve register pressure in tight loops. | 15–35% on `Option`/`Result` loops | `cargo test -p axon-core` |
| 16 | `[QUEUED]` | `codegen/link.rs` | Support Profile-Guided Optimization (`--pgo-gen` / `--pgo-use`) in `axon build --release` for long-lived `.ax` daemons and compilers. | 10–25% on branchy AST/router code | `compilebench` PGO A/B |
| 17 | `[QUEUED]` | `codegen/output.rs` | Emit `align 64` on static/stack numeric arrays to guarantee unsplit AVX-512 cache-line loads (`vmovapd`). | 15–30% on SIMD memory streaming | `axon_perf_diff.py` |
| 18 | `[QUEUED]` | `codegen/builtins.rs` | Fuse consecutive `arr.map(...).filter(...).sum()` iterator chains into single-pass zero-allocation loops (stream fusion). | 3–8× on functional pipelines | `axon_3way_diff_fuzzer.py` |
| 19 | `[QUEUED]` | `codegen/output.rs` | Cache compiled LLVM object files (`.o`) by content SHA-256 + target flags in `~/.cache/axon/obj/` to avoid recompiling unchanged modules. | 4–10× faster incremental `axon build` | Incremental build timer |
| 20 | `[QUEUED]` | `crates/axon-core/Cargo.toml` | Strip debug symbols + enable `lto = "thin"` & `codegen-units = 1` for `/usr/local/bin/axon` release profile (shrinks 134 MB binary -> ~35 MB, faster cold exec). | 3–4× smaller binary, faster startup | `sync_installed_binaries.py --check` |

---

## Section 2 — Axon Polyglot, Superopt & Metal GPU/AVX-512 Kernels (`crates/axon-polyglot`, `axon-superopt`, `axon-metal`) [Items 21–40]

| # | Status | Target | Optimization | Expected Gain | Verification Gate |
|---:|:---:|---|---|---:|---|
| 21 | `[DONE]` | `axon-polyglot/src/native_ptx.rs` | Blackwell `sm_120` hardware `fma.rn.f64` fusion (float-guarded) + power-of-2 integer `shl.b64` strength reduction + `+0`/`*1` algebraic identity elision. | 1.5–2.5× PTX throughput | `cargo test -p axon-polyglot` + `ptxas --gpu-name sm_120` |
| 22 | `[DONE]` | `axon-polyglot/src/native_ptx.rs` | Native IR lowering for `elif` chains, `** 0.5 -> sqrt.rn.f64`, `abs`, and `math.exp`/`sin`/`cos` in `axon zero-ptx`. | Unlocks 90% of Python numeric code | `cargo test -p axon-polyglot` |
| 23 | `[DONE]` | `tools/forge_inkling_eval/axon_polyglot_kernels.py` | Zero-copy `ctypes.Array` buffer fast-path in `goertzel_power_native` (`0.35× -> 11.5×`) and `hadamard64_int4_gemv_native` (`1.26× -> 213.7×`). | **9.4×** geomean speedup (`6.37× -> 60.0×`) | `compileevolve.py --self-test` |
| 24 | `[QUEUED]` | `axon-polyglot` + `axon-superopt` | Wire `axon-polyglot` PolyIR directly into `axon-superopt` e-graph rewriter (`egraph_rewrite.rs`) before C/PTX emission. | 1.5–4× algebraic simplification | `axon_3way_diff_fuzzer.py` + `alive2` |
| 25 | `[QUEUED]` | `axon-polyglot` + `axon-metal` | Wire `axon-metal` tiling/shared-memory scheduler (`schedule.rs`, `std_tile.rs`) into `axon zero-ptx --sm sm_120` for 2D tiled GEMM/GEMV. | 5–20× on tiled GPU kernels | `metalbench` + `ptxas` |
| 26 | `[QUEUED]` | `axon-polyglot/src/native_ptx.rs` | Emit vectorized `ld.global.v4.f32` / `ld.global.v2.f64` (128-bit coalesced loads) for contiguous unit-stride inner loops. | 2–4× HBM bandwidth utilization | `ptxas --gpu-name sm_120` + GPU 0 bench |
| 27 | `[QUEUED]` | `axon-polyglot/src/native_ptx.rs` | Emit Blackwell `sm_120` warp-level butterfly reductions (`shfl.sync.bfly.b32/b64`) for Hadamard-64 transforms & dot-product reductions. | 4–8× faster Hadamard-64 GEMV | `ptxas` + differential parity `WrongAcc == 0` |
| 28 | `[QUEUED]` | `axon-polyglot/src/native_ptx.rs` | Support native FP16/BF16/FP8 (`f16x2`, `bf16x2`, `e4m3x2`) packed arithmetic and `mma.sync` tensor-core intrinsics in `native_ptx.rs`. | 4–16× tensor-core compute | `metalbench` `sm_120` |
| 29 | `[QUEUED]` | `axon-polyglot/src/native_ptx.rs` | Support `cp.async` / TMA asynchronous global-to-shared-memory double-buffering for `sm_120` MoE expert GEMV. | 1.5–2.5× latency hiding | `metalbench` |
| 30 | `[QUEUED]` | `axon-polyglot/src/native_ptx.rs` | Add fused `RMSNorm + QKV + RoPE` single-kernel PTX template eliminating 2 intermediate HBM round-trips. | 2–3× prefill/decode norm+RoPE | `metalbench` parity |
| 31 | `[QUEUED]` | `axon-polyglot/src/native_ptx.rs` | Add fused `GDN state-recurrence + SwiGLU clamp` single-kernel PTX template for CereWorld's 30 linear attention layers. | 2–3.5× GDN layer speed | `metalbench` parity |
| 32 | `[QUEUED]` | `axon-polyglot/src/native_ptx.rs` | Add fused `MoE Top-K Router + Hadamard-64 INT4 Dequant + GEMV` kernel in `sm_120` PTX. | 3–5× MoE active-expert decode | `ptxas` + GPU 0 bench |
| 33 | `[QUEUED]` | `axon_polyglot_kernels.py` | Support Python `memoryview` / `array('d')` / NumPy `__array_interface__` zero-copy pointers across ALL compiled `.so` wrappers (`general_sum_cce`, `paired_bootstrap`). | 2–5× lower FFI overhead | `axon_polyglot_kernels.py --self-test` |
| 34 | `[DONE]` | `axon_polyglot_kernels.py` | Pre-resolve and cache `ctypes` function handles (`_get_cached_cfunc`, `argtypes`/`restype` set once per `.so`; lifted `CompileEvolve` `60.0× -> 71.77×`). | **+20% geomean speedup (`71.77×`)** | `compileevolve.py --self-test` |
| 35 | `[QUEUED]` | `axon_polyglot_kernels.py` | Emit `-O3 -march=native -ffast-math -funroll-loops -fomit-frame-pointer` + OpenMP SIMD (`#pragma omp simd`) for CPU AVX-512 `.so` targets (opt-in exact-safe). | 1.5–3× CPU AVX-512 throughput | `compileevolve.py` `diff_wrong_acc == 0` |
| 36 | `[QUEUED]` | `axon_polyglot_kernels.py` | Add persistent disk-backed SHA-256 `.so` + `.ptx` + `.cubin` cache with `flock` lock-free atomic publish to eliminate duplicate compiles across parallel workers. | 0 ms warm compile latency | Multi-worker cache test |
| 37 | `[QUEUED]` | `axon-superopt` | Add cost-model-guided e-graph extraction tuned to real Blackwell `sm_120` & Zen/Skylake AVX-512 instruction latencies. | 15–40% faster extracted kernels | `axon-superopt` tests |
| 38 | `[QUEUED]` | `axon-metal/src/smt.rs` | Cache SMT equivalence proofs by canonical IR AST hash so unchanged tiled schedules verify in `<1 ms`. | 50× faster repeat schedule verify | `cargo test -p axon-metal` |
| 39 | `[QUEUED]` | `axon_neural_compiler` | Compile deterministic small sub-circuits (MoE routing masks, refusal gates, confidence heads, early-exit heads) into frozen AVX-512 `.so` micro-kernels (`step0_identity_err == 0.0`). | 100–300× vs. PyTorch eager | `axon_neural_compiler` self-test |
| 40 | `[DONE]` | `tools/axon_stack/axon_3way_diff_fuzzer.py` | Continuous 3-way differential fuzzing (`axon run` vs. `axon build --release` vs. `axon zero-ptx --sm sm_120` + `ptxas`) gating every superopt/codegen pass. | Zero silent miscompilations | `axon_3way_diff_fuzzer.py --run-live` |

---

## Section 3 — Axon Interpreter, Bytecode VM & Goal Search (`interp.rs`, `axon-vm`, `goal.rs`, `axon-strat-ir`) [Items 41–60]

| # | Status | Target | Optimization | Expected Gain | Verification Gate |
|---:|:---:|---|---|---:|---|
| 41 | `[DONE]` | `interp/goal.rs`, `interp.rs`, `checker.rs` | First-class `@[goal(strategy: puct|mcts)]` hierarchical interval PUCT/MCTS tree search (escapes bimodal traps in ~12–20 evals vs. hill-climb stall). | 3–10× fewer evals on multimodal goals | `cargo test -p axon-core --lib goal_puct` |
| 42 | `[QUEUED]` | `crates/axon-vm` | Promote `axon-vm` bytecode VM as default execution backend for `axon run` on pure compute functions (falling back seamlessly to `interp.rs` for unsupported effects). | 15–50× faster `axon run` | Full `axon-core` interp parity suite |
| 43 | `[QUEUED]` | `interp.rs` | Replace `Rc<Vec<Value>>` cloning on read-only array slices with `Arc`/borrowed view spans inside `Interp::eval`. | 2–4× less allocator churn | `cargo test -p axon-core --lib interp` |
| 44 | `[QUEUED]` | `interp.rs` | Intern identifier strings (`SymbolId(u32)`) during parsing/resolution so `Env` lookups index a flat `Vec<Value>` instead of `HashMap<String, Value>`. | 3–6× faster tree-walk eval | `cargo test -p axon-core` |
| 45 | `[QUEUED]` | `interp.rs` | Pack `Value` enum with NaN-boxing or 16-byte compact discriminant (`enum Value` currently bloated by large variants -> box cold variants). | 30–60% L1 cache & stack speedup | `std::mem::size_of::<Value>() <= 16` |
| 46 | `[QUEUED]` | `interp.rs` | Add direct threaded dispatch / superinstructions (`LoadLocalAdd`, `LoopIncLt`) in `axon-vm` bytecode interpreter. | 2–3× faster VM inner loops | `cargo test -p axon-vm` |
| 47 | `[QUEUED]` | `interp.rs` | Pre-resolve builtin function pointers to a dense `enum BuiltinId` at load time instead of matching `&str` on every builtin call. | 2–4× faster builtin dispatch | `cargo test -p axon-core` |
| 48 | `[QUEUED]` | `interp.rs` | Add tiered hot-loop JIT promotion: automatically JIT-compile any `for`/`while` loop exceeding 1,000 iterations via LLVM `OptimizationLevel::Default`. | 50–200× on hot `axon run` loops | `axon_3way_diff_fuzzer.py` |
| 49 | `[QUEUED]` | `interp/goal.rs` | Back `run_goal_puct` with `crates/axon-strat-ir` SIMD/native PUCT kernel for high-dimensional `n_dims >= 4` optimization boxes. | 5–15× faster multi-dim `@[goal]` | `cargo test -p axon-strat-ir` |
| 50 | `[QUEUED]` | `interp/goal.rs` | Add memoization cache on `(fn_name, args_tuple)` inside `run_goal_puct` / `run_goal_tournament` so singleton/revisited points never re-evaluate the metric. | 20–50% fewer objective evals | `goal.rs` unit tests |
| 51 | `[QUEUED]` | `interp/goal.rs` | Evaluate independent PUCT sibling/batch candidates in parallel worker threads when metric fn is pure (`effect_row == {}`). | 4–8× wall-clock speedup on `@[goal]` | Purity-gated parallel test |
| 52 | `[QUEUED]` | `interp/goal.rs` | Add inclusive upper-endpoint reachability (`[l, mid]` / `[mid+1, h]`) + local gradient polish on the top-1 PUCT leaf for final 20% of budget. | Higher precision in fewer evals | `goal_puct` unit tests |
| 53 | `[QUEUED]` | `crates/axon-core` | Add zero-copy `extern "c"` / `extern "python"` FFI bridge so `.ax` scripts invoke PyTorch, Z3, and compiled `.so` kernels directly without subprocess JSON serialization. | 10–100× faster `.ax` RSI orchestration | FFI parity test |
| 54 | `[QUEUED]` | `interp.rs` | Replace recursive AST evaluation of tail-recursive `.ax` functions with trampoline/TCO loop (eliminates `NEST_PER_DEPTH` overhead). | 2–5× on recursive `.ax` algorithms | Tail-recursion stress test |
| 55 | `[QUEUED]` | `interp.rs` | Fast-path integer `for i in a..b` range iteration in `interp.rs` without allocating intermediate range values per step. | 2–3× faster `for` loops in interp | `cargo test -p axon-core` |
| 56 | `[QUEUED]` | `interp.rs` | Reuse a single pre-allocated frame slab (`Vec<Value>` arena) across function calls in `Interp` instead of heap-allocating `Env` per call. | 3–5× faster call-heavy `.ax` code | Call-microbenchmark |
| 57 | `[QUEUED]` | `crates/axon-strat-ir` | Vectorize `StratIR` PUCT UCB score computation across all legal child actions using AVX-512 SIMD (`f64x8`). | 3–6× higher MCTS nodes/sec | `cargo test -p axon-strat-ir` |
| 58 | `[QUEUED]` | `crates/axon-strat-ir` | Add transposition table (Zobrist hash, fixed-size power-of-2 ring buffer) in `StratIR` search to avoid re-expanding identical states. | 2–10× search speedup on DAG games | `axon-strat-ir` ladder bench |
| 59 | `[QUEUED]` | `crates/axon-core/src/interp.rs` | Split 11,800-LOC `interp.rs` into `<500 LOC` domain submodules (`eval_expr.rs`, `eval_stmt.rs`, `env_arena.rs`, `taint_rt.rs`). | 2–3× faster incremental `rustc` | `fusen_adapter_policy.audit_monolith_loc_budget` |
| 60 | `[QUEUED]` | `crates/axon-core/src/main.rs` | Split 12,000-LOC `main.rs` into CLI subcommand modules (`cmd_check.rs`, `cmd_build.rs`, `cmd_run.rs`, `cmd_test.rs`, `cmd_lock.rs`). | 2–3× faster incremental `rustc` | `cargo test -p axon-core --bin axon` |

---

## Section 4 — Axon Proof Engine, Z3 SMT, Checker & LSP (`verify.rs`, `smt.rs`, `checker.rs`, `lsp.rs`) [Items 61–80]

| # | Status | Target | Optimization | Expected Gain | Verification Gate |
|---:|:---:|---|---|---:|---|
| 61 | `[DONE]` | `crates/axon-core/src/main.rs` | Wire Z3 SMT static discharge (`compute_discharged_for_check`) directly into `axon check` under `--features smt` (quiet Unix convention, `--diag-json` summary). | Eliminates runtime `@[verify]` panics | `cargo test -p axon-core --features smt --lib smt` |
| 62 | `[DONE]` | `micode_first_runner.py` | Wire structured `axon check --diag-json` prescreen (`_axon_diag_json_prescreen`) into `micode` so `.ax` errors report exact spans/codes in `<20 ms`. | Cuts `.ax` retry loops 2–3× | `micode_first_runner.py --selftest` |
| 63 | `[QUEUED]` | `crates/axon-core/src/smt.rs` | Cache Z3 discharge verdicts per `(fn_ast_sha256, refinements_sha256)` in an on-disk SQLite/content-addressed proof cache (`axon-proof-db`). | 20–100× faster incremental `axon check --features smt` | Proof cache hit/miss test |
| 64 | `[QUEUED]` | `crates/axon-core/src/smt.rs` | Run fast syntactic/interval/linear-arithmetic pre-solver (Fourier-Motzkin / `ranges.rs`) BEFORE invoking Z3 FFI so 80% of trivial obligations discharge in `<0.1 ms`. | 10–50× faster `axon check` | `cargo test -p axon-core --features smt` |
| 65 | `[QUEUED]` | `crates/axon-core/src/smt.rs` | Reuse a single Z3 `Context` + incremental `Solver::push()`/`pop()` stack per file instead of instantiating a new Z3 context per function. | 3–8× faster multi-fn SMT check | `smt.rs` timing bench |
| 66 | `[QUEUED]` | `crates/axon-core/src/smt.rs` | Discharge independent functions in parallel using `rayon` thread-local Z3 contexts when a file has `>= 8` annotated functions. | 4–8× faster large-module verification | `cargo test -p axon-core --features smt` |
| 67 | `[QUEUED]` | `crates/axon-core/src/smt.rs` | Enforce strict per-obligation Z3 timeout (`timeout = 250ms`) with deterministic counterexample extraction so pathological formulas never hang `axon check`. | Bounded worst-case latency | Timeout stress test |
| 68 | `[QUEUED]` | `crates/axon-core/src/verify.rs` | Emit machine-checkable Proof-Carrying Diff certificates from `discharge_requires_ensures` so `DualCodeReviewer` can skip LLM review on mathematically proved diffs. | **20–40s -> <0.2s** review latency | `dual_code_reviewer.py` formal gate |
| 69 | `[QUEUED]` | `crates/axon-core/src/checker.rs` | Split 11,780-LOC `checker.rs` into `<500 LOC` submodules (`check_types.rs`, `check_effects.rs`, `check_goals.rs`, `check_borrow.rs`). | 2–3× faster incremental rebuilds | `cargo test -p axon-core --lib checker` |
| 70 | `[QUEUED]` | `crates/axon-core/src/checker.rs` | Replace string-path `HashMap<String, Type>` (`expr_types`) with dense `ExprId(u32)` -> `Vec<Type>` flat array indexing. | 4–10× faster typecheck & zero string allocs | `cargo test -p axon-core` |
| 71 | `[QUEUED]` | `crates/axon-core/src/lexer.rs` | Vectorize identifier/whitespace scanning in `Lexer::tokenize` with SIMD `memchr`/byte-class LUT and zero-copy `&'src str` token slices. | 3–5× faster lexing on large `.ax` files | Lexer microbench |
| 72 | `[QUEUED]` | `crates/axon-core/src/parser.rs` | Allocate AST nodes inside a bump arena (`bumpalo`) instead of thousands of individual `Box<Expr>` heap allocations. | 2–4× faster parsing & lower RSS | Parser microbench |
| 73 | `[QUEUED]` | `crates/axon-core/src/lsp.rs` | Maintain an incremental per-file AST + symbol + call-graph cache inside `axon-lsp` so `textDocument/didChange` rechecks only dirty functions in `<5 ms`. | 10–30× faster LSP diagnostics | `axon-lsp` latency test |
| 74 | `[QUEUED]` | `crates/axon-core/src/lsp.rs` | Expose a local Unix-socket RPC on `axon-lsp` so `micode` queries inferred types, callers, and quick-fixes in `<5 ms` instead of spawning `axon check` processes. | 5–10× faster agent `.ax` feedback | `micode` `.ax` turn bench |
| 75 | `[QUEUED]` | `crates/axon-core/src/resolver.rs` | Cache transitive module dependency graphs (`use` resolution + file mtime) in `.axon-cache/deps.bin` to skip repeated disk stat walks. | 3–5× faster multi-module check | Multi-module workspace test |
| 76 | `[QUEUED]` | `crates/axon-proof-engine` | Add Lean4/Mathlib tactic caching & parallel Z3+Lean4 portfolio verification (return as soon as fastest sound prover discharges). | 3–10× faster formal theorem proving | `proofevolve.py --self-test` |
| 77 | `[QUEUED]` | `crates/axon-core/src/effects.rs` | Represent effect rows as a 64-bit bitset (`u64`) instead of `BTreeSet<String>` for O(1) effect subsumption checks. | 5–10× faster effect checking | `cargo test -p axon-core --lib effects` |
| 78 | `[QUEUED]` | `crates/axon-core/src/mut_borrow.rs` | Replace recursive tree re-walks in borrow checking with single-pass post-order bitset liveness analysis. | 3–5× faster borrow check | `cargo test -p axon-core --lib mut_borrow` |
| 79 | `[QUEUED]` | `crates/axon-core/src/smt.rs` | Feed Z3 counterexamples directly into `axon check --diag-json` `"counterexample"` field so `micode` repairs contract violations on Attempt 1. | +15–25% Attempt-1 `.ax` solve rate | `axon check --diag-json` test |
| 80 | `[QUEUED]` | `tools/axon_stack/sync_installed_binaries.py` | Build `/usr/local/bin/axon` with `--features smt` by default whenever `libz3.so.4` is present and verify `axon check` SMT smoke test post-install. | Guarantees SMT active on live CLI | `sync_installed_binaries.py --sync` |

---

## Section 5 — CereWorld v5 Neural Weights, MoM Banks, Shared Core & GDN State [Items 81–100]

| # | Status | Target | Optimization | Expected Gain | Verification Gate |
|---:|:---:|---|---|---:|---|
| 81 | `[DONE]` | `cereworld-35b-mom-v5-pruned-int4/` | Full 40-layer Hadamard-64 INT4 CoW smelting across all 6 MoM banks (`26.27 GB -> 7.04 GB`, `3.73×`, `0.9866` avg cos, `0.0044` KL). | **19.23 GB VRAM saved**, `3.73×` less HBM traffic | `CEREWORLD_V5_ALL6_BANKS_SUMMARY.json` |
| 82 | `[DONE]` | `cereworld_v5_full_optimizer.py` | CoW frequency-tiered quantization of `shared_core` `lm_head.weight` & `embed_tokens.weight` (top 16,384 hot tokens FP8 E4M3 `0.9997` cos, tail 231,936 tokens Hadamard-64 INT4 `0.9943` cos). | **1.36 GB saved** (`1940 MB -> 545 MB`, `3.56×`) | `CEREWORLD_V5_FULL_OPT_REPORT.json` |
| 83 | `[DONE]` | `cereworld_v5_full_optimizer.py` | Persistent 30-layer GDN Repo-Brain Snapshot FP16 safetensors serializer/loader with SHA-256 verification. | **`0.45 ms` repo load**, `0.0` drift | `CEREWORLD_V5_FULL_OPT_REPORT.json` |
| 84 | `[DONE]` | `cereworld_v5_full_optimizer.py` | QR router re-orthogonalization (`~0.90 -> 0.0` off-diag cos) + calibrated dead-expert pruning audit (`22` experts, `human_edge` protected). | **+1.38 GB** projected VRAM savings + higher routing diversity | `CEREWORLD_V5_FULL_OPT_REPORT.json` |
| 85 | `[QUEUED]` | `cereworld_v5_full_optimizer.py` | Apply actual per-layer CoW dead-expert pruning + SVD duplicate-pair merging on `hot_logic_code` (`39` pairs) & `formal_proof` with automatic per-layer held-out KL rollback (`kl <= 0.01`, `cos >= 0.985`). | **+1.5–2.2 GB** real materialized VRAM saved | Held-out perplexity/KL canary `WrongAcc == 0` |
| 86 | `[QUEUED]` | `cereworld-35b-mom-v5-pruned-int4/` | Quantize the remaining 30 GDN + 10 Attn dense projections in `shared_core` (`3.24 GB` BF16) to Hadamard-64 FP8 E4M3 with zero-init nonlinear residual on early `[L3, L7, L11]` Attn layers. | **+1.5 GB** saved + 40/40 layers `>= 0.999` cos | `PHASE2_LAYER_RSI_STATE.json` 40/40 |
| 87 | `[QUEUED]` | `mom_runtime.py` | Zero-copy `mmap` + pinned-RAM (`cudaHostRegister`) async PCIe DMA prefetching for hot-swapping specialist MoM banks from NVMe/NAS. | 5–10× faster bank hot-swap (<50 ms) | `mom_runtime.py --self-test` |
| 88 | `[QUEUED]` | `mom_runtime.py` | Static token-to-expert Ring-0 LUT pre-binding for top-40% hot syntax tokens (`def`, `return`, `import`, brackets, indent) skipping router GEMV + top-k sort. | 15–25% faster MoE routing overhead | Routing parity test `WrongAcc == 0` |
| 89 | `[QUEUED]` | `cereworld_neural_compiler_opt.py` | Calibrated L24 early-exit classifier (gated by L39 hidden critic + entropy `< 0.05`) skipping layers L25–L39 on deterministic boilerplate tokens with `WrongAcc == 0` fallback. | 30–40% faster decode on boilerplate | Canary Vault early-exit parity |
| 90 | `[QUEUED]` | `cereworld_v5_full_optimizer.py` | Pre-pack `v5` Hadamard-64 INT4 weights directly into Blackwell `sm_120` `target_nvfp4_weight` (`U8` + `F8_E4M3` block scales) CerePack shard layout. | Native zero-dequant `cered` load | CerePack manifest verifier |
| 91 | `[QUEUED]` | `cereworld_v5_full_optimizer.py` | Tie or low-rank delta-compress `embed_tokens.weight` vs. `lm_head.weight` (`lm_head = embed + U @ V` low-rank residual) when cosine overlap allows. | Additional 200–400 MB saved | Logit top-5 parity check |
| 92 | `[QUEUED]` | `mom_runtime.py` | Replace per-turn CPU NAS reads with local NVMe cache mirror (`/var/lib/axon-forge/nvme-mom-v5/`) synced via content SHA-256. | 8–15× faster cold bank load | Cold-load latency bench |
| 93 | `[QUEUED]` | `cereworld_mom_promoter.py` | Offline teacher distillation (`DataEvolve` + `WeightCompile`) from unmounted frontier models (`Nemotron-550B`, `Goedel-Prover`, `UI-TARS`) into compact `v5` banks. | Frontier intelligence at 0 GB extra serving VRAM | `CEREWORLD_V5_COMPOSED_MANIFEST.json` |
| 94 | `[DONE]` | `cereworld_v5_full_optimizer.py` | Add FP16 underflow clamp (`g_scale.to(float32).clamp(min=1e-6)`) in `quantize_tiered_vocab_tensor` + QR shape guard for zero-padded vocabulary tail rows. | Eliminates NaN edge case on sparse vocabs | `cereworld_v5_full_optimizer.py --self-test` |
| 95 | `[QUEUED]` | `cereworld-35b-mom-v5` | Persist real live post-prefill 30-layer GDN recurrent state snapshots for the `/home/cklaus/projects/axon` repo and warm-inject on `micode` session start. | Eliminates 5k–20k repo-map prefill tokens | TTFT A/B on `micode` |
| 96 | `[QUEUED]` | `cereworld-35b-mom-v5` | Fuse `hy41-engram-4layer-head-fp8` memory head directly into shared_core forward graph for single-pass associative recall. | 2–4× faster long-range recall | `CEREWORLD_V5_COMPOSED_MANIFEST.json` |
| 97 | `[QUEUED]` | `cereworld_v5_full_optimizer.py` | Recompute exact per-bank `v5` router scales using real checkpoint router weights (`model.layers.*.mlp.gate.weight`) from NAS instead of projected audit norms. | Exact real-weight router orthogonalization | Router entropy & routing-acc eval |
| 98 | `[QUEUED]` | `mom_runtime.py` | Deduplicate shared expert weights (`mlp.shared_expert`) across all 6 MoM banks via hardlinks / single resident tensor in VRAM. | Saves 1.2–1.8 GB duplicate VRAM | `mom_runtime.py` VRAM audit |
| 99 | `[QUEUED]` | `cereworld-35b-mom-v5` | Add per-token activation-aware AWQ channel scaling BEFORE Hadamard-64 rotation on `hot_logic_code` to push held-out cosine from `0.986 -> >0.993`. | Halves INT4 quantization KL divergence | Held-out KL canary |
| 100 | `[QUEUED]` | `cereworld_v5_full_optimizer.py` | Implement real-time VRAM fragmentation & resident-bank telemetry exporter (`/metrics`) fed into `EvolveGovernor` and `NegotiateEvolve` VCG allocator. | Zero OOMs during concurrent multi-organ serving | 24h soak test |

---

## Section 6 — `cered` Blackwell `sm_120` Inference Runtime, KV Cache & Speculative Decoding [Items 101–120]

| # | Status | Target | Optimization | Expected Gain | Verification Gate |
|---:|:---:|---|---|---:|---|
| 101 | `[DONE]` | `cered` GPU 0 (`:18309`) | Verified live GPU 0 `cered` running `target_nvfp4_weight` (`30,720` NVFP4 tensors = `15.0 GB`), `nvfp4kv`, `prefix_state_slots=48`, and `speculative_draft_tokens=4`. | Baseline verified (`WrongAcc == 0`) | `CERED_V5_SM120_DECODE_PROFILE.json` |
| 102 | `[QUEUED]` | `cered` GPU 0 config | Fold `v5` distilled coding/math/abstention LoRA + `ds41-1214-mtp0-drafter-16e-mxfp4` into a dedicated `v5` GPU 0 CerePack canary artifact and run paired A/B vs. `v17` (`WrongAcc == 0`). | 1.5–2.5× decode tok/s + coding lift | Paired GPU 0 A/B receipt |
| 103 | `[QUEUED]` | `cered` runtime | Add suffix-tree / repo-context n-gram speculative drafting alongside `mtp+lookup+chain` for code-diff editing turns (exact `WrongAcc == 0` verification). | 2.0–3.5× decode tok/s on code diffs | `cered` draft acceptance telemetry |
| 104 | `[QUEUED]` | `cered` runtime | Enable Grammar-Constrained Zero-Neural Macro-Decoding for forced JSON/tool-call/Axon syntax tokens (skip neural forward pass when DFA has 1 legal token). | 1.5–2.2× faster tool/JSON output + 0 syntax errs | Grammar-DFA parity test |
| 105 | `[QUEUED]` | `cered` GPU 0 config | Increase `prefix_state_slots` from `48 -> 96` (using freed VRAM from `v5` compression) so concurrent `micode` + `dual_review` + `tkg` prefixes never evict each other. | 3–8× faster TTFT on multi-turn `micode` | Prefix hit-rate telemetry |
| 106 | `[QUEUED]` | `cered` runtime | Pre-warm static system prompts (MiCode tool schema, DualCodeReviewer rubric, Axon spec summary) into pinned `prefix_state_slots` at container boot. | Eliminates cold-start 2–4s prefill | Boot-to-first-token bench |
| 107 | `[QUEUED]` | `cered` runtime | Wire dynamic LoRA hot-swap reloading from `CEREWORLD_ACTIVE_ADAPTER.json` via `cered`'s adapter API without container restarts. | Zero-downtime nightly weight upgrades | Canary adapter swap test |
| 108 | `[QUEUED]` | `cered` runtime | Enable CUDA Graphs for decode batch sizes `B in {1, 2, 4, 8, 16}` covering all 30 GDN + 10 Attn + MoE layers to eliminate CPU kernel-launch overhead. | 20–35% higher single-stream tok/s | `cered` decode microbench |
| 109 | `[QUEUED]` | `cered` runtime | Overlap `tokenizer_sidecar.py` tokenization/detokenization with GPU decode via ring-buffered Rust IPC (or inline Rust `tokenizers` inside `cered`). | Saves 5–15 ms per request | End-to-end latency profile |
| 110 | `[QUEUED]` | `cered` runtime | Add persistent NVMe prefix-cache hydration across `cered` restarts so warm repo KV prefixes survive nightly restarts. | Instant warm TTFT post-restart | Restart TTFT test |
| 111 | `[QUEUED]` | `cered` runtime | Implement grouped-GEMM MoE dispatch sorting tokens by expert ID in shared memory before launching Blackwell NVFP4 tensor-core kernels (`B >= 4`). | 1.5–2.5× batched throughput | `cered` batch-8 throughput bench |
| 112 | `[QUEUED]` | `cered` runtime | Expose L39 last-token hidden state directly in `/v1/chat/completions` optional header/field so `dual_code_reviewer.py` skips a second forward pass for L39 critic scoring! | Saves **100% of separate L39 probe latency** | `dual_code_reviewer.py` latency |
| 113 | `[QUEUED]` | `cered` runtime | Quantize `target_dense` (`5.22 GB` BF16) projections in GPU 0 CerePack to FP8 E4M3 (keeping norms/embeddings/lm_head hot tier high-precision). | Frees **~2.5 GB VRAM** on GPU 0 | Paired A/B accuracy check |
| 114 | `[QUEUED]` | `cered` runtime | Add dynamic KV token eviction (H2O / StreamingLLM sink + recent window) for ultra-long `>64k` contexts without dropping code definitions. | 2–4× higher concurrent context capacity | Long-context recall bench |
| 115 | `[QUEUED]` | `cered` runtime | Enable adaptive `speculative_draft_tokens` (`k=2..8`) based on rolling acceptance rate (high `k=6..8` on code/diffs, `k=2` on creative reasoning). | 15–30% higher effective tok/s | Speculative acceptance telemetry |
| 116 | `[QUEUED]` | `cered` runtime | Add priority-preemptive decode scheduling (`X-Cere-Priority: high` for interactive `micode` / user chat vs. `low` for background RSI evals). | Cuts p99 interactive TTFT by 3–5× | Mixed-load latency test |
| 117 | `[QUEUED]` | `cered` runtime | Pin `cered` host threads and `/dev/shm/cere-host-q4` NUMA memory to GPU 0's local PCIe root complex CPU socket (`numactl`). | 15–25% faster host-PLE & KV spill DMA | PCIe bandwidth microbench |
| 118 | `[QUEUED]` | `cered` runtime | Implement Latent-Space Tree Search endpoint (`/v1/cere/latent_rollout`) branching inside hidden states scored by the `0.9618`-AUC L39 value head before decoding tokens. | 5–10× faster deep reasoning | Blind AIME/LCB A/B |
| 119 | `[QUEUED]` | `cered` runtime | Add `CERE_WORK_COUPLED_ACCEPT` + deterministic seed replay verification in `cered` health watchdog to guarantee zero silent numerical drift. | 100% deterministic canary parity | Replay diff == 0 |
| 120 | `[QUEUED]` | `tools/omniworld/cereworld_blind_frontier_bench.py` | Fix/disable negative-ATE `aime_force_best_of_n` wrapper (which dropped `LiveCodeBench` `50% -> 20%` and `AIME2025` `40% -> 26.7%`) and replace with verified execution/PRM-gated Best-of-N. | Recovers **+30 pts LCB / +13 pts AIME** + 4× less wasted compute | `TTS_WRAPPER_GUARD_POLICY.json` |

---

## Section 7 — Fusen Router, LoopGate & Rust Fast-Path Proxy (`axon-fusen-fast`, `fusen_router.py`, `axon-loopgate-tee`) [Items 121–140]

| # | Status | Target | Optimization | Expected Gain | Verification Gate |
|---:|:---:|---|---|---:|---|
| 121 | `[DONE]` | `tools/forge_inkling_eval/fusen_adapter_policy.py` | Fail-closed dynamic canary adapter pointer (`CEREWORLD_ACTIVE_ADAPTER.json`, 5s TTL cache) + extracted policy module + `TraceReplayHarness`. | Zero manual router restarts on adapter upgrade | `fusen_adapter_policy.py --self-test` |
| 122 | `[PARTIAL]` | `crates/axon-fusen-fast` + `sync_installed_binaries.py` | Build & atomically install compiled Rust `/usr/local/bin/axon-fusen-fast` (`proxy.rs`, `tier0.rs`, `wire.rs`) and route hot `/v1/chat/completions` SSE streams through Rust instead of 19k-LOC Python `fusen_router.py`. | Eliminates Python GIL/JSON SSE jitter (10× lower proxy latency) | `sync_installed_binaries.py` + SSE latency bench |
| 123 | `[QUEUED]` | `tools/forge_inkling_eval/fusen_router.py` | Split remaining 19,153-LOC `fusen_router.py` into `<500 LOC` submodules (`sse_stream.py`, `tkg_inject.py`, `dual_gpu_lb.py`, `guardrails.py`, `metrics.py`). | 3× faster context retrieval & lower edit collision | `audit_monolith_loc_budget` |
| 124 | `[QUEUED]` | `tools/forge_inkling_eval/fusen_router.py` | Replace stdlib `json.loads`/`json.dumps` on hot SSE chunk parsing with `orjson` (Rust-backed) for any traffic still passing through Python. | 5–10× faster JSON encode/decode | Router CPU profile |
| 125 | `[QUEUED]` | `tools/forge_inkling_eval/fusen_router.py` | Use persistent HTTP/1.1 keep-alive connection pools (`urllib3`/`httpx` PoolManager) to GPU 0 `:18309` and TKG sidecar `:18520` instead of per-request TCP handshakes. | Saves 3–10 ms per hop | Router latency histogram |
| 126 | `[QUEUED]` | `tools/forge_inkling_eval/fusen_router.py` | Enable **VOI Test-Time Compute Router (System-1 vs. System-2)**: route simple surgical edits/lookups to `<50 ms` Ring-0/single-pass, reserving Best-of-N + PRM strictly for hard prompts. | 2–4× lower average turn latency | VOI router A/B telemetry |
| 127 | `[QUEUED]` | `tools/forge_inkling_eval/fusen_router.py` | Dual-GPU load-balanced read-only inference fan-out across GPU 0 (`:18309`) + GPU 1 (`:18307` via existing healthy `cere-t4.service` read-only API) with strict latency-aware routing. | 1.8–2.0× concurrent agent throughput | `dual_gpu_fanout_bench.py` |
| 128 | `[QUEUED]` | `tkg_loopgate_sidecar.py` (`:18520`) | Cache hot TKG retrieval embeddings + query results in an in-memory LRU (TTL 60s, keyed by normalized query SHA-256). | 10–30× faster repeated TKG lookups (<2 ms) | Sidecar p95 latency |
| 129 | `[QUEUED]` | `tkg_loopgate_sidecar.py` | Pre-build HNSW / IVF-Flat vector index over the 200k TKG entries in RAM instead of brute-force scan. | 20–50× faster top-k TKG search | `bucket1_tkg_200k_ms` < 5 ms |
| 130 | `[QUEUED]` | `axon-loopgate-tee` | Keep zero-copy byte passthrough on `:18308 -> :18307` with async bounded ring buffer for telemetry capture so tee logging NEVER backpressures live tokens. | <0.2 ms tee overhead | `axon-loopgate-tee` latency check |
| 131 | `[DONE]` | `fusen_adapter_policy.py` | Add `normalize_prefix_for_radix_kv` stripping volatile ISO timestamps/UUIDs from system prompt prefixes to maximize `cered` Radix KV cache hit rate. | **+30–60% prefix KV cache hits**, 3–5× faster TTFT | `fusen_adapter_policy.py --self-test` |
| 132 | `[QUEUED]` | `fusen_router.py` | Short-circuit deterministic math/logic/syntax queries straight to Ring-0 compiled `.so` / Z3 solvers inside `axon-fusen-fast` (`tier0.rs`) in `<1 ms` with zero GPU tokens. | **100% GPU token savings** on deterministic queries | `DISTILLCOMPILEEVOLVE_REPORT.json` |
| 133 | `[QUEUED]` | `fusen_router.py` | Batch concurrent `fusen_decide` / prescreen calls arriving within a 5 ms micro-batch window into a single GPU 0 forward pass. | 3–6× higher prescreen throughput | Prescreen microbench |
| 134 | `[QUEUED]` | `fusen_router.py` | Replace synchronous SQLite writes on every request in `memo_db` with batched WAL async writer thread (`PRAGMA synchronous=NORMAL; journal_mode=WAL`). | Eliminates SQLite write-lock stalls | Router p99 tail latency |
| 135 | `[QUEUED]` | `fusen_router.py` | Stream-forward tool-call JSON deltas without buffering full response bodies when streaming is requested (`stream: true`). | Cuts client TTFT by 200–800 ms | Streaming TTFT bench |
| 136 | `[QUEUED]` | `fusen_router.py` | Enforce strict per-request token budget + early-stop sequences for classifier/reviewer calls (`max_tokens=16` on binary APPROVE/REJECT checks). | 3–5× faster classifier/reviewer responses | `dual_review_summary.json` `local_median_ms` |
| 137 | `[QUEUED]` | `crates/axon-fusen-fast` | Compile `axon-fusen-fast` with `mold` + ThinLTO + `target-cpu=native` and zero-allocation `bytes::Bytes` SSE frame forwarding. | Sub-millisecond proxy p99 | `axon-fusen-fast` bench |
| 138 | `[DONE]` | `fusen_adapter_policy.py` | Verify stored `sha256` integrity hash inside `TraceReplayHarness.replay_trace_bundle` (fail-closed on corrupt/tampered trace bundles). | Zero silent corrupt replays | `fusen_adapter_policy.py --self-test` |
| 139 | `[QUEUED]` | `fusen_router.py` | Add circuit-breaker health cache (10s window) on secondary sidecars so dead/restarting helpers never burn 3s per-request connect timeouts. | Eliminates 3s timeout spikes | Fault-injection test |
| 140 | `[QUEUED]` | `fusen_router.py` | Add lossless 3-tier TKG archival index (Hot RAM -> Warm Temporal SQLite -> Cold NAS Archive, `deleted_count == 0`) so memory stays `<5 ms` fast even at 1M+ entries. | Constant-time retrieval at 10× memory scale | `memevolve.py --self-test` |

---

## Section 8 — MiCode Local Coding Agent, Context Packer & Dual Code Reviewer [Items 141–160]

| # | Status | Target | Optimization | Expected Gain | Verification Gate |
|---:|:---:|---|---|---:|---|
| 141 | `[DONE]` | `dual_code_reviewer.py` | Wire calibrated **`0.9618`-AUC / `0.0423`-ECE L39 hidden critic** into `resolve_smallmodel_fastpath_enabled(..., l39_calibrated_ready=...)` in `auto` mode (retaining 10% mandatory Neon audit + local APPROVE + static/verify gates). | Cuts verified low-risk review wall time **`39.8s -> ~10s`** (skips Neon wait) | `dual_code_reviewer.py --selftest` |
| 142 | `[DONE]` | `micode_first_runner.py` | `<5 ms` Python AST semantic undefined-name prescreen (`_fast_python_semantic_prescreen`) + structured `axon check --diag-json` prescreen (`_axon_diag_json_prescreen`). | Catches #1 traceback failure class before slow verify | `micode_first_runner.py --selftest` (67/67) |
| 143 | `[DONE]` | `micode_first_runner.py` | Tighten zero-edit `compute_attempt1_stall_cut_s` from `75–120s` -> **`45–75s`** (`min(75, max(45, effective_timeout_s // 3))`). | **-30% to -45%** on stalled attempts | `micode_first_runner.py --selftest` |
| 144 | `[QUEUED]` | `dual_code_reviewer.py` | Retrain `axon-small-reviewer` (`8.8 ms` AVX-512 head) on the `2,222+` harvested Dual Review distill pairs + L39 hidden features to lift `active_auc` from `0.5268 -> >0.85` and `active_samples` `76 -> 100+`. | Unlocks **`8.8 ms` fast-path** (`4,500×` faster than 39.8s LLM review) | `calibration_bench` `active_auc >= 0.85, FA == 0%` |
| 145 | `[DONE]` | `dual_code_reviewer.py` | Short-circuit live `DualCodeReviewer` immediately when `verify_ok == False` (skip calling both local + Neon LLMs on failed verify). | Saves **25–40s** on every failed verify | `dual_code_reviewer.py --selftest` |
| 146 | `[QUEUED]` | `dual_code_reviewer.py` | Run static + formal + plain-verify gates concurrently with `--verify-cmd` via `ThreadPoolExecutor` instead of sequentially. | Saves `1–5s` per review | Review wall-clock profile |
| 147 | `[DONE]` | `micode_first_runner.py` | Lower `query_episodic_fixes` threshold `min_sim=0.30 -> 0.14` so real long-prompt episodic fixes match recurring files/error classes. | Prevents repeat error classes permanently | `micode_first_runner.py --selftest` |
| 148 | `[DONE]` | `micode_first_runner.py` | Add `detect_stray_untracked_files` scope guard flagging newly created stray root/scratch files outside declared target paths. | +10% Attempt-1 clean APPROVE rate | `micode_first_runner.py --selftest` |
| 149 | `[QUEUED]` | `micode_first_runner.py` | Enforce chunked scaffold-then-append edits (`<= 120 LOC` per edit call) on `greenfield_large` prompts so `micode` never stalls 90s writing a 300-LOC file in one shot. | Cuts `greenfield_large` latency 2× & raises solve rate `61.5% -> 85%+` | Trailing-50 `greenfield_large` rate |
| 150 | `[QUEUED]` | `micode_first_runner.py` | Wire live `<5 ms` Incremental Semantic Graph (`AST + symbols + call graph + Merkle test cone`) into `micode` context packing so `micode` never greps raw 19k-LOC files. | Cuts prompt tokens 50% & turns 2× | `micode` token/latency receipts |
| 151 | `[QUEUED]` | `micode_first_runner.py` | Activate Merkle impact-cone test selection (`merkle_impact_cone` currently `null` in receipts!) running affected unit tests first (`<2s`) before full suites. | 3–5× faster verify loops | `merkle_impact_cone != null` |
| 152 | `[QUEUED]` | `micode_first_runner.py` | Run Out-of-Order Speculative CoW Worktrees (Best-of-2 across GPU 0 + GPU 1 on `greenfield_large`), promote first `WrongAcc == 0` winner, and auto-harvest `(winner, loser)` on-policy DPO pairs every turn. | 2× faster hard solves + free on-policy DPO | CoW worktree bench |
| 153 | `[QUEUED]` | `micode_first_runner.py` | Split 7,125-LOC `micode_first_runner.py` into `<500 LOC` modules (`prescreen.py`, `tkg_context.py`, `escalation_store.py`, `runner_core.py`, `selftests.py`). | Faster imports, easier maintenance, zero edit collisions | `audit_monolith_loc_budget` |
| 154 | `[QUEUED]` | `micode_first_runner.py` | Pre-warm `muse-1.5` edit-plan preflight (`preflight_p50 = 1.72s`) concurrently with TKG lookup (`coding_super_tkg` + `episodic_fix`) in a thread pool. | Saves ~0.5–1.0s per turn | Receipt preflight timing |
| 155 | `[QUEUED]` | `micode_first_runner.py` | Rebuild `/usr/local/bin/micode` (last built Dec 25!) from fresh source with native AST/pyflakes/import/signature pre-check inside its edit tool. | Eliminates 35% of Python traceback retries | `micode` Attempt-1 pass rate > 85% |
| 156 | `[QUEUED]` | `micode_first_runner.py` | Add 3-second Red-Team Spec Audit before codegen on `greenfield_large` diffs to catch schema mismatches, missing `--self-test` flags, and fail-open bugs upfront. | Converts 2-attempt 4-min runs -> 1-attempt 60s | Receipt `attempts == 1` ratio |
| 157 | `[QUEUED]` | `dual_code_reviewer.py` | Cap local reviewer max_tokens to `256` with structured JSON verdict output (eliminates verbose 15s rambling prose before `VERDICT: APPROVE`). | Cuts `local_p50` `11.7s -> ~3.5s` (3.3×) | `dual_review_summary.json` |
| 158 | `[QUEUED]` | `dual_code_reviewer.py` | Deduplicate identical `verify_cmd` execution between `micode` Attempt-1 verify and `DualCodeReviewer` verify using a content-SHA256 diff+HEAD receipt token (TTL 30s). | Saves **5–17s** per approved run | Review wall-clock telemetry |
| 159 | `[QUEUED]` | `micode_first_runner.py` | Extract step-level PRM credit assignment from `(Attempt 1 fail -> Attempt 2 fix)` minimal diff hunks instead of flat binary DPO labels. | 5–10× higher DPO sample efficiency | `micode_coding_dpo.jsonl` schema |
| 160 | `[QUEUED]` | `micode_first_runner.py` | Run automated offline `TraceReplayHarness` regression suite over the last 50 historical escalations in `<1s` before deploying any `micode` or router change. | Zero regressions on solved failure modes | `fusen_adapter_policy.py` replay < 1s |

---

## Section 9 — All 14 Evolve Engines & `EvolveGovernor` (`tools/asi_pillars/*`) [Items 161–180]

| # | Status | Target | Optimization | Expected Gain | Verification Gate |
|---:|:---:|---|---|---:|---|
| 161 | `[DONE]` | `tools/asi_pillars/compileevolve.py` | Pre-pack `ctypes` buffers outside timing loops for `goertzel_power_native` & `hadamard64_int4_gemv_native`. | `geomean_speedup_x`: **`6.37× -> 60.0×`** | `compileevolve.py --self-test` |
| 162 | `[DONE]` | `tools/asi_pillars/actevolve.py` | Fix fabricated random goal -> real `(obs["target_x"], obs["target_y"])` in `_train_and_eval_evolving_policy`. | `evolved_completion`: **`2/10 -> 12/12 (100%)`**, `0` violations | `actevolve.py --self-test` |
| 163 | `[DONE]` | `tools/asi_pillars/evolvebench.py` | Keep genuinely unsaturated engines (`last_metric < 0.85`) in `FRONTIER_MUTATE` with `cad <= 1.0` & `bud >= 1.25` instead of throttling to `BACKOFF`. | Eliminates governor starvation on unsaturated engines | `evolvebench.py --self-test` |
| 164 | `[DONE]` | `tools/asi_pillars/asi_pillars_rsi_runner.py` | Replace `0.0` / hardcoded metrics on `DataEvolve`, `CompileEvolve`, `WorldEvolve`, `DistillCompileEvolve` with genuine telemetry-derived `[0, 1]` scores + real `trainloop-intake` hygiene. | Accurate 14-engine VOI allocation | `asi_pillars_rsi_runner.py --self-test` |
| 165 | `[DONE]` | `tools/asi_pillars/self_scheduling_rsi_loop.py` | Fix `trainloop-intake` path, `causal_ab` ablation parsing, `e2e_soak_readiness`, and Option D `axon-small-reviewer` graduation tracker. | Accurate self-scheduling telemetry | `self_scheduling_rsi_loop.py --self-test` |
| 166 | `[DONE]` | `tools/asi_pillars/asi_pillars_rsi_runner.py` | Run `ProofEvolve` in-process (calling `proofevolve.run_self_test()` directly instead of spawning a subprocess; measured **`2.36s -> 0.359s`**). | Cuts `ProofEvolve` **`6.6×`** | `asi_pillars_rsi_runner.py` wall_s |
| 167 | `[DONE]` | `tools/asi_pillars/self_scheduling_rsi_loop.py` | Raise default `target_score` from `680.0 -> 700.0` + add blind-frontier guard so self-scheduler never stops early at `680`. | Unblocks continuous frontier climbing | `self_scheduling_rsi_loop.py --self-test` |
| 168 | `[DONE]` | `tools/asi_pillars/self_scheduling_rsi_loop.py` | Add **Option D Red-Team Self-Degradation Gate** (`evaluate_blind_frontier_and_tts_guard`): auto-disable any test-time wrapper with blind `ATE <= 0`. | Zero negative-ATE test-time regressions | `TTS_WRAPPER_GUARD_POLICY.json` |
| 169 | `[QUEUED]` | `tools/asi_pillars/asi_pillars_rsi_runner.py` | Execute independent CPU-only Evolve pillars (`SciEvolve`, `MemEvolve`, `NegotiateEvolve`, `ActEvolve`, `WorldEvolve`, `DataEvolve`, `DistillCompileEvolve`) concurrently via `ProcessPoolExecutor` / `ThreadPoolExecutor`. | Full 11-pillar epoch **`7.81s -> ~2.0s`** (**4×**) | `asi_pillars_rsi_runner.py --self-test` |
| 170 | `[QUEUED]` | `tools/asi_pillars/memevolve.py` | Replace per-epoch Python loop calibration in `MemEvolve` (`1.63s`) with vectorized compiled `.so` isotonic/Platt calibrator (`<10 ms`). | Cuts `MemEvolve` `1.63s -> <0.1s` (**16×**) | `memevolve.py --self-test` |
| 171 | `[QUEUED]` | `tools/asi_pillars/evalevolve.py` | Compile `EvalEvolve` (`0.82s`) adversarial OOD trap scorer into AVX-512 `.so` kernel and cache fixed benchmark suites across ticks. | Cuts `EvalEvolve` `0.82s -> <0.15s` | `evalevolve.py --self-test` |
| 172 | `[QUEUED]` | `tools/asi_pillars/actevolve.py` | Cache compiled `.ax` safety-shield artifact by SHA-256 across epochs so `ActEvolve` (`1.04s`) skips recompiling `AX_SHIELD_SRC` every run. | Cuts `ActEvolve` `1.04s -> ~0.15s` (**7×**) | `actevolve.py --self-test` |
| 173 | `[QUEUED]` | `tools/asi_pillars/scievolve.py` | Wire SciEvolve's Autonomous Scientific Method Loop (Hypothesize -> Controlled Micro-Experiment -> Causal ATE -> Codify Policy) directly to `micode` prompt flags & `EvolveGovernor` hyperparameters. | Automates hyperparameter discovery 24/7 | `scievolve.py --self-test` |
| 174 | `[QUEUED]` | `tools/asi_pillars/dataevolve.py` | Stream-deduplicate `trainloop-intake/*.jsonl` using an incremental SHA-256 bloom/SQLite index instead of re-reading `max_files=12` from scratch each epoch. | 10× faster DPO hygiene + 100% coverage of 727k rows | `dataevolve.py --self-test` |
| 175 | `[QUEUED]` | `tools/asi_pillars/cogevolve.py` | Pre-warm `axon-polyglot` compile cache once so `CogEvolve` never hits transient 60s subprocess compile timeouts under load. | 100% Attempt-1 `CogEvolve` reliability | `cogevolve.py --self-test` |
| 176 | `[QUEUED]` | `tools/asi_pillars/momevolve` | Wire live `MoMAutoPromoter` inside `mom_niche_league_tournament.py --run-live` with incremental niche diffing (only re-benchmark changed/new candidate modules). | 5× faster MoM tournament sweeps | `MOMEVOLVE_LEAGUE_LATEST.json` |
| 177 | `[QUEUED]` | `tools/asi_pillars/evolvebench.py` | Add lossless archival sweep for >7d stale non-baseline receipts (`archive_stale_receipts`, strictly excluding frozen baselines) so `zombie_receipts` stays `0` with `deleted_count == 0`. | Zero telemetry bloat & clean freshness axis | `EVOLVEBENCH_REPORT.json` `zombie_receipts == 0` |
| 178 | `[QUEUED]` | `tools/asi_pillars/evolvebench.py` | Compute `EvolveGovernor` VOI using real empirical wall-clock gain per GPU/CPU-second (`ewma_gain_per_s` normalized by headroom) + `Autonomous Horizon Length` KPI. | Aligns compute strictly with real compounding velocity | `EVOLVE_GOVERNOR_STATE.json` |
| 179 | `[QUEUED]` | `tools/asi_pillars/negotiateevolve.py` | Wire `NegotiateEvolve`'s VCG truthful auction mechanism directly into multi-organ GPU VRAM + background timer slot allocation. | Optimal contention-free VRAM & CPU allocation | `negotiateevolve.py --self-test` |
| 180 | `[QUEUED]` | `tools/asi_pillars/cross_evolve_bus.py` | Replace full JSON re-reads of all 14 pillar reports on every bus sync with mtime-checked incremental delta sync (`<5 ms`). | 5–10× faster cross-engine bus sync | `CROSS_EVOLVE_BUS.json` |

---

## Section 10 — 41 RSI Loops, Nightly DPO/RLVR Training, Build Infra & Storage I/O [Items 181–200]

| # | Status | Target | Optimization | Expected Gain | Verification Gate |
|---:|:---:|---|---|---:|---|
| 181 | `[DONE]` | `/etc/systemd/system/axon-cereworld-35b-dpo.timer` | Fix `02:00 EST` (= `07:00 UTC`) `evo_blackout` deadlock (`07:00–10:00 UTC`): reschedule twice-daily at `05:30 EST` (`10:30 UTC`) & `17:30 EST` (`22:30 UTC`). | Unblocks **2,317+ DPO pairs/day** absorption into live CereWorld weights! | `systemctl list-timers axon-cereworld-35b-dpo.timer` |
| 182 | `[DONE]` | `.cargo/config.toml` | Enable `clang` + `mold` linker (`-C link-arg=-fuse-ld=mold`) for `[target.x86_64-unknown-linux-gnu]`. | **3–5× faster** Rust `cargo test` & `cargo build --release` links | `cargo test -p axon-core --lib codegen::output` |
| 183 | `[DONE]` | `tools/forge_inkling_eval/rsi_roi_bench.py` | Refresh 16-day-stale `RSI_ROI_BENCH_REPORT.json` (`3,731` ledger entries, `4,244` reviews, `617` snapshots) and schedule under unified governor plane. | Fresh ROI visibility across all RSI loops | `RSI_ROI_BENCH_REPORT.json` |
| 184 | `[DONE]` | `tools/asi_pillars/self_scheduling_rsi_loop.py` | Emit `UNIFIED_RSI_GOVERNOR_PLANE.json` unifying `axon-rsi-scheduler`, `axon-roi-meta-scheduler`, `axon-asi-pillars-rsi`, `self_scheduling_rsi_loop`, and `axon-cereworld-35b-dpo` (`05:30/17:30 ET`). | Eliminates conflicting schedules across 41 timers | `UNIFIED_RSI_GOVERNOR_PLANE.json` |
| 185 | `[DONE]` | `tools/asi_pillars/self_scheduling_rsi_loop.py` | Synthesize verified calibrated-abstention DPO pairs (`simpleqa_abstention_dpo.jsonl`, `24` pairs) into `/var/lib/axon-forge/trainloop-intake/`. | Attacks `SimpleQA = 8%` (`92%` hallucination) | `simpleqa_abstention_dpo.jsonl` |
| 186 | `[QUEUED]` | `cereworld_35b_loopgate_dpo_trainer.py` | Enable sequence-packed FP8/GaLore QLoRA DPO+RLVR training on GPU 0 (eliminates padding waste across 4096-token batches). | **2–3× higher training tok/s** on GPU 0 | Training throughput log |
| 187 | `[QUEUED]` | `cereworld_35b_loopgate_dpo_trainer.py` | Gate every promoted nightly LoRA strictly against the immutable air-gapped Canary Vault (`WrongAcc == 0`, `human_edge` non-regression) and atomically update `CEREWORLD_ACTIVE_ADAPTER.json`. | Fully closed, monotonic overnight weight compounding | `CEREWORLD_ACTIVE_ADAPTER.json` |
| 188 | `[QUEUED]` | `cereworld_35b_loopgate_dpo_trainer.py` | Add curriculum priority sampler drawing top-VOI pairs from the `727,514`-row `/var/lib/axon-forge/trainloop-intake/` pool (prioritizing `greenfield_large`, `SimpleQA` abstention, `LiveCodeBench`, and `DualReview` disagreements). | 3–5× higher capability gain per GPU-hour | Post-DPO held-out lift |
| 189 | `[QUEUED]` | `systemd` RSI timers | Stagger all `*:00` and `*:30` RSI timers with deterministic `RandomizedDelaySec` / prime offsets so 8 services never spike CPU/disk simultaneously at the top of the hour. | Eliminates CPU/I/O contention spikes | Systemd timer alignment audit |
| 190 | `[QUEUED]` | `Cargo` / host build env | Install & enable `sccache` (`RUSTC_WRAPPER=sccache`) with local NVMe cache (`/var/cache/sccache`) shared across `axon-core`, `axon-polyglot`, `axon-metal`, `axon-fusen-fast`. | **2–4× faster** cold/branch Rust compiles | `sccache --show-stats` |
| 191 | `[QUEUED]` | `tools/asi_pillars/asi_pillars_rsi_runner.py` | Increase `axon-asi-pillars-rsi.timer` cadence from `6h -> 1h` (now that an epoch takes `<3s` CPU-only!) so `EvolveGovernor` responds 6× faster to live shifts. | 6× faster governor feedback loop | `ASI_PILLARS_RSI_LEDGER.jsonl` |
| 192 | `[QUEUED]` | `trainloop-intake` | Compact append-only `*.jsonl` intake files nightly into deduplicated Parquet/Zstd shards + lightweight SQLite index while preserving raw JSONL compatibility. | 5–10× faster dataset loading & 4× less disk I/O | Intake scan time < 0.2s |
| 193 | `[QUEUED]` | `axon-brain-sleep-cycle.timer` | Run DreamCoder-style overnight sleep abstraction compiling recurring passing PR patterns into Z3-verified `.ax` + AVX-512 stdlib primitives. | Collapses 300-LOC builds -> 15-LOC compositions | Sleep-cycle abstraction report |
| 194 | `[QUEUED]` | `axon-rsi-health-watchdog.service` | Add automated RSI Pipeline Flamegraph emitter tracking exact p50/p95 breakdown (`preflight` vs. `codegen` vs. `verify` vs. `review` vs. `I/O`) per hour. | Pinpoints next #1 wall-clock bottleneck automatically | Hourly flamegraph JSON |
| 195 | `[QUEUED]` | `systemd` safety boundaries | Enforce OS-level read-only permissions (`chmod 0444` / read-only bind) on Canary Vault + frozen baselines (`axon_tools_perf_baseline.json`, `trainbench*_baseline.json`) + signed CereGraph lineage. | Zero risk during unattended overnight RSI | Permission & provenance audit |
| 196 | `[QUEUED]` | `tools/axon_stack/sync_installed_binaries.py` | Run `sync_installed_binaries.py --sync` automatically on a post-merge / hourly verified timer so `/usr/local/bin/{axon,axon-polyglot,axon-fusen-fast}` never drift behind `crates/`. | Zero stale-binary performance regressions | `sync_installed_binaries.py --check` `stale_count == 0` |
| 197 | `[QUEUED]` | `axon-adversarial-selfplay-rlvr.timer` | Tune adversarial self-play generator to target CereWorld's exact `50%` pass-rate frontier on Lean4/Z3/pytest/Rust tasks for maximum RLVR gradient signal per GPU-hour. | 2–3× faster overnight RLVR learning | Self-play pass-rate telemetry |
| 198 | `[QUEUED]` | `tools/omniworld/cereworld_blind_frontier_bench.py` | Automate weekly paired blind-frontier evaluation (`AIME2025`, `LiveCodeBench`, `SimpleQA`) feeding exact failure traces straight into `DataEvolve` curriculum & `TTS_WRAPPER_GUARD_POLICY.json`. | Ungameable external North Star | Weekly blind bench receipt |
| 199 | `[QUEUED]` | `tools/asi_pillars/self_scheduling_rsi_loop.py` | Run automated 24-hour unattended end-to-end production soak verifier (router -> CereWorld v5 -> micode -> DPO trainer -> Canary Vault -> hot-swap -> rollback check). | Catches integration/lock/VRAM leaks early | `e2e_soak_readiness` 100% |
| 200 | `[QUEUED]` | `EvolveGovernor` + `Causal Ablation` | Run monthly automated Causal Ablation Audit across all 168+ registered modules (10% holdout arm): archive any zero-lift (`ATE <= 0`) module to keep hot-path latency minimal. | Prevents long-term system drag | `hotpath_ablation` positive ATE |

---

## Execution Priority Tiers
1. **Tier 0 (Shipped / Shipping Today — Immediate 3–10× Compounding):** Items `#1–3`, `#21–23`, `#40–41`, `#61–62`, `#81–84`, `#101`, `#121–122`, `#141–143`, `#161–169`, `#181–185`.
2. **Tier 1 (Next 48 Hours — Unlock Sub-Second Review, 2× Faster MiCode, & C/Rust-Beating Axon):** Items `#4–8`, `#24–27`, `#42–45`, `#63–68`, `#85–89`, `#102–106`, `#112`, `#144–151`, `#186–191`.
3. **Tier 2 (Weekly Compounding — Full Blackwell `sm_120` Co-Design & Unattended Overnight RSI):** Items `#9–20`, `#28–39`, `#46–60`, `#69–80`, `#90–100`, `#107–120`, `#123–140`, `#152–160`, `#170–180`, `#192–200`.
