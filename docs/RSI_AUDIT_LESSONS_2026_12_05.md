# Axon System, CompileBench & HarnessBench RSI Audit — Lessons, Failures & Opportunities (2026-12-05)

This document captures every concrete failure, root cause, verified fix, measurement, and remaining high-leverage RSI opportunity discovered during the end-to-end RSI audit across `axon`, `compilebench`, and `harnessbench`.

---

## 1. Root-Caused Failures & Lessons Learned

### L1. `axon-superopt-pr-factory.service` — `micode` Ignores `ANTHROPIC_BASE_URL` & Pollutes Worktrees
- **Symptom:** Every scheduled PR-factory attempt failed in ~1.6s with `HTTP 404: model: claude-fusen-local`, AND wrote `.micode/sessions/.../checkpoint.json` into the target git worktree.
- **Root Cause:** `micode` reads `MICODE_PROVIDER_BASE_URL` (not `ANTHROPIC_BASE_URL`) for Anthropic-wire routing; without `MICODE_PROVIDER_BASE_URL=http://127.0.0.1:3456`, requests went to Anthropic cloud (which 404s on local aliases). Without `MICODE_SESSION_LOG=0`, `MICODE_SKILLS_BUILTINS=off`, and `MICODE_CAPTURE_TRUST_CASES=off`, `micode` drops scaffolding inside the git worktree, breaking single-file diff scope gates.
- **Fix Applied:** Updated `tools/forge_inkling_eval/axon_superopt_pr_factory.py` (`ensure_cargo_env`) and `/etc/systemd/system/axon-superopt-pr-factory.service`; verified live `micode exec --model claude-fusen-local` returns `PONG` via Loopgate `:3456` with `0` untracked files.
- **RSI Rule:** Any automated script invoking `micode` against a local gateway MUST set `MICODE_PROVIDER_BASE_URL`, `ANTHROPIC_API_KEY` (dummy if unset), and all three `.micode/` suppression env vars.

### L2. `axon-superopt-worker.service` — Green Exit-0 Zombie (5/5 `crate-superopt` Errors in 1.09s)
- **Symptom:** `axon-superopt-worker.service` exited `rc=0` while logging `processed=0 skipped=65 remaining=66` (`errors: 5/5` in `superopt_worker_ledger.jsonl`), retrying the exact same 5 Rust crate tickets forever.
- **Root Cause (Two-Part):**
  1. `/etc/systemd/system/axon-superopt-worker.service` lacked `HOME=/root`, `CARGO_HOME=/root/.cargo`, `RUSTUP_HOME=/root/.rustup`, and `/root/.cargo/bin` on `PATH`, so `cargo test` inside `crate-superopt` failed immediately under systemd.
  2. `axon-fabric/build.rs` refuses builds when `RUSTC_WRAPPER` (`sccache`) is inherited from host env or `~/.cargo/config.toml`, causing all `axon-forge-fabric` / `axon-fabric` tickets to fail even under interactive shells.
- **Fix Applied:** Added full Rust toolchain env vars to `axon-superopt-worker.service` AND updated `crates/axon-polyglot/src/crate_superopt.rs` to inject fallback `HOME`/`CARGO_HOME`/`RUSTUP_HOME`, strip `RUSTC_WRAPPER`/`RUSTFLAGS`/`RUSTC_LINKER`, and pass `--config build.rustc-wrapper=""`.
- **RSI Rule:** Never trust `rc=0` from a batch worker when `errors == selected_count` and `new_processed == 0`; always verify non-zero forward progress in worker ledgers and strip compiler wrappers in isolated `cargo` overlays.

### L3. `axon-gpu-superopt-worker.service` — Subprocess Python Venv Drift (`ModuleNotFoundError: torch`)
- **Symptom:** Failed in 2.3s inside `gpu_queue.py -- --inside-gpu-queue` with `ModuleNotFoundError: No module named 'torch'`.
- **Root Cause:** The systemd unit invoked `/home/cklaus/.venvs/weightlab-cuda/bin/python` (which has `torch 2.11.0+cu128`), but the inner `gpu_queue_cmd` historically fell back to `/usr/bin/python3` (no `torch`).
- **Verification:** Confirmed `DEFAULT_CUDA_VENV_PYTHON = Path("/home/cklaus/.venvs/weightlab-cuda/bin/python")` is wired and `--self-test` passes (`9/9` checks).
- **RSI Rule:** Subprocess re-exec wrappers (`gpu_queue.py -- ...`) must always propagate the active venv interpreter (`DEFAULT_CUDA_VENV_PYTHON` / `sys.executable`), never `/usr/bin/python3`.

### L4. `axon-auto-upgrade.service` — False Compiler Rollbacks from 2-Trial SelfBench Jitter
- **Symptom:** `axon_compiler` rolled back at `09:11 EST` on `+5.7%` / `+5.8%` delta (`WrongAcc == 0`) on untouched `axon-vm` benchmarks during concurrent host load.
- **Root Cause:** `run_axon_selfbench_gate` ran only `trials=2` with no confirmation retry on borderline `5%..10%` host-load jitter.
- **Fix Applied:** Raised default `trials` to `3` and added a single `trials=5` confirmation retry ONLY when `wrong_acc == 0` AND all regressed deltas are borderline (`<= 10%`). `WrongAcc != 0` remains strictly fail-closed with zero retries.
- **Live Proof:** At `14:40:24Z`, `axon-auto-upgrade.service` passed all 10/10 components (`axon_compiler`: `deployed`, `WrongAcc==0`, `selfbench` passed) and cleared from watchdog alerts.

### L5. `axon-core` Native Codegen — Missing `arr_repeat(f64, n)` Caused 270× Slowdown
- **Symptom:** Adding FP64 `matmul` to CompileBench exposed that `arr_repeat(0.0, nn)` errored (`E0910`), forcing fallback to `O(N²)` `arr_push` (`710ms` vs `1.13ms` for `axon-polyglot-c`).
- **Root Cause:** `crates/axon-core/src/codegen/mod.rs` (`arr_repeat` type inference) only handled `Type::Bool` (defaulting all else to `[i64]`), and `expr.rs` only matched `BasicValueEnum::IntValue`.
- **Fix Applied:** Added `Type::F64` inference + `emit_arr_f64_repeat` native LLVM loop in `axon-core` (`+47` lines).
- **Measured Result:** `axon-native` `matmul` dropped **`710ms -> 2.63ms` (`270.1×` speedup)**, compile time `121ms -> 47ms`, exact golden `4194560` (`WrongAcc == 0`).

### L6. `axon-polyglot` — Missing C Header `-I <src_dir>`, Incremental Rebuild Overhead & Cache Bloat
- **Symptom:** Multi-file C benchmarks (`bench_multifile.py` with `#include "core.h"`) failed because C sources copied into `<cache>/<hash>/work/` couldn't resolve sibling headers; `--lto thin` 1-file edit rebuilds took `237ms` (`1.04×` vs cold `245ms`) and bloated cache by `+425 KB/edit`.
- **Fix Applied:**
  1. Auto-populate `LtoConfig.c_include_dirs` from `.c` input parent directories and pass `-I <dir>`.
  2. Add `-Wl,--thinlto-cache-dir=<unit_cache_dir>/thinlto_cache` to `lld` for `LtoMode::Thin`.
  3. Add `LtoMode::None` (`--lto none`) for fast incremental native `.o` + `lld` dev rebuilds.
  4. Prune temporary `work/` dir after artifact creation (`unit_bc_cache` retains reusable units).
- **Measured Result (16 C modules, `WrongAcc == 0`):**
  - `--lto none`: cold `45.6ms` (**6.02× faster than serial `clang`**), 1-file edit **`33.7ms` (7.04× faster than prior `237.2ms`)**, no-op `0.65ms`, cache disk **`67 KB` (19× smaller than `1.29 MB`)**.
  - Local `#include` works with zero `CPATH` workaround.

### L7. CompileBench Blindspots Fixed (`31de0f56`, `bcbcbbd9`, 136/136 tests)
- **Failures Found:**
  1. `results/latest` was clobbered by 1-record `hello` smoke runs, blinding downstream RSI consumers.
  2. `axon-polyglot` had zero rows in `rows.py`, `results.schema.json`, `report.py`, and `bench_multifile.py`.
  3. Zero FP64 SIMD/compute benchmarks (`matmul`, `nbody`), zero real edit-rebuild incremental runner, zero ABBA polyglot/PTX probes, and no automated Signal #6 ticket emission or `compare-runs` Mann-Whitney gate.
- **Fixes Applied:** Added `latest-smoke` vs `latest-full` protection + `--suite core|compute`, `axon-polyglot-{c,rust,superopt}` rows + `O3-native`/`3-native`/`pgo-auto` tiers, `matmul` + `nbody` (9/9 toolchains bit-exact), `rsi_ticket_emitter.py` wired to `regression_guard.classify_tma_bottleneck`, `real_incremental_abba.py` (120.5× zero-FFI LTO vs ctypes ABBA, 8.33ms pure-CPU `sm_120` PTX verify), `regression_guard.py compare-runs`, and populated live `results/latest-full` (32/32 OK).

### L8. HarnessBench RSI Signal Distortion & Ceiling Saturation Fixed (`eae8879`, `3fc4545`, 340/340 tests)
- **Failures Found:**
  1. **42% of failures misreported to Loopgate:** `loopgateOutcomeForStatus` mapped `error` and `timeout` to `'partial'` AND sent `wrongAcc: 0` when `evaluation.length == 0`, with empty `turns: []`.
  2. **Task ceiling saturation + JS/TS monoculture:** 8/11 tasks in `results/runs.jsonl` were `>= 95%` pass rate (`SATURATED`), 100% were JS/TS, zero Rust/Python/C systems tasks.
  3. **Missing attribution & silent errors:** 0/2,676 rows had top-level `backend`/`model`, and 5/10 `fusen-local` shootout failures persisted no `errorSummary`.
  4. **102 empty zombie `src/adapters/agent-*` directories** cluttered `src/adapters/`.
- **Fixes Applied:** Fixed Loopgate outcome mapping + `wrongAcc=1` on crash/timeout + structured diagnostic `turns`; persisted `backend`, `model`, `errorSummary` in `StoredRun`; added `rsi-ticket-emitter.ts` + `bin/emit-rsi-tickets.ts` + `store-diff.ts` + `bin/compare-runs.ts`; added Task Ceiling Audit & Backend Attribution to `bin/analyze.ts`; added `--gate-suite` to `bin/harness-upgrade.ts`; removed 102 empty dirs; added 3 non-saturated multi-language tasks (`13-rust-borrow-perf-fix`, `14-python-polyglot-bugfix`, `15-multi-file-regression-triage`), verified fail-on-seed -> pass-on-fix.

---

## 2. Ranked Future RSI Opportunities (Next High-ROI Frontiers)

| Priority | Component | Opportunity | Expected Impact |
| :--- | :--- | :--- | :--- |
| **P0** | `fusen-local` / `Inkling-2-Mini` | Fix the 5/10 harness compatibility failures (`claude-code`, `codex`, `oh-my-pi`, `deepseek-harness`, `open-claude-code`) surfaced by `harnessbench/bin/emit-rsi-tickets.ts` on `tier_1_inkling_gpu0` | Unblocks $0 local inference across all major coding harnesses (currently 50% error rate vs 100% on Qwen). |
| **P0** | `cere-math` RSI | Investigate the `cere-math` performance regression flagged by watchdog (`import_inkling2_loop +61.0% / +2.8ms`, `import_qwen4_exp +59.6% / +2.7ms`) | Recovers ~2.7ms per model-graph import in the GPU superopt pre-gate. |
| **P1** | `axon-core` native codegen | Generalize `arr_repeat` to all primitive/struct element types (`i32`, `f32`, `u8`, `str`) AND investigate `nbody` (`3.91ms` vs `2.12ms` for `axon-polyglot-c`: check bounds-check hoisting + `-march=native` target CPU flag) | Closes the remaining `1.28x–1.84x` FP64 gap between `axon-native` and `c-clang`/`axon-polyglot-c`. |
| **P1** | `axon-superopt` / `crate-superopt` | Add `--mode auto --llm-endpoint http://127.0.0.1:3456` to `axon-superopt-worker.service` once 1–2 clean `gear1` crate-superopt runs finish, and feed verified `WrongAcc==0` Rust wins into `superopt_wins_dapo.jsonl` for Qwen3.8 v5 training | Multiplies verified Rust superopt win rate beyond heuristic templates (66 eligible crate methods ready). |
| **P1** | `loopgate-rsi-nightly` | Audit Signal #5 rollback trigger on `sha=1ebe4d781d011b94` (`6` flagged groups) so nightly LoRA cycles recover cleanly without getting stuck in repeated rollback error status | Restores automated nightly adapter promotion cadence. |
| **P2** | `harnessbench` | Run a fresh baseline sweep on the 3 new non-saturated tasks (`13-rust-borrow-perf-fix`, `14-python-polyglot-bugfix`, `15-multi-file-regression-triage`) across `micode`, `claude-code`, `codex`, `pi` and switch `harness-upgrade-cron.sh` to `--gate-suite` once verified | Prevents upstream harness regressions on Rust/Python/async debugging from auto-promoting into `harness-pins.json`. |
| **P2** | `cere-nightly-gpu` | Triage the 3 failing GPU suites from `2026-12-05` (`prefill_isolation`, `model_k14`, `model_k15`) via the dedicated GPU 0 dev queue (strictly untouched GPU 1) | Clears the remaining `[CRITICAL]` watchdog finding. |
| **P3** | `compilebench` | Periodically run `--suite compute --opt O3-native` + `--compare-baseline results/latest-full` via cron/CI to keep `results/latest-full` fresh and catch compiler regressions automatically | Continuous statistical regression detection (`p < 0.05` Mann-Whitney U). |

---

## 3. Verification & Safety Invariants Confirmed
- **GPU 1 (`cere-t4.service`, `:18307`)**: Completely untouched throughout all waves.
- **Frozen baseline (`/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json`)**: Untouched.
- **Zero-regression correctness (`WrongAcc == 0`)**: Enforced across all new CompileBench benchmarks, HarnessBench tasks, and `axon-core` / `axon-polyglot` upgrades.
- **Test Suites Passing:**
  - `compilebench`: `136/136` unit tests + live `32/32 OK` `--suite compute` (`results/latest-full`).
  - `harnessbench`: `340/340` vitest tests + `tsc --noEmit` 0 errors + all 3 new tasks verified fail->pass.
  - `axon`: `axon-polyglot` lib + wave3 + wave4 tests passing, `axon-core` release binary built & verified (`270.1×` `matmul` speedup), `axon_superopt_pr_factory` / `ecosystem_auto_upgrade` / `axon_gpu_superopt_worker` self-tests all passing.

---

## 4. Evening RSI & Performance Waves (2026-12-05 19:50–20:45 EST)

### L9. Unblocked `axon-superopt-pr-factory` Gate #1 Clippy Blocker (18 Errors -> 0 Warnings)
- **Failure & Root Cause:** `axon-superopt-pr-factory.service` Gate #1 ran `cargo clippy -p axon-polyglot --lib -- -D warnings`, which failed on 18 pre-existing clippy errors in `axon-meta-exec` (`host.rs`, `sandbox.rs`) and `axon-polyglot` (`frontend_c.rs`, `lto.rs`, `meta_build_driver.rs`, `tier3c1_raii_crate.rs`), plus missing `--no-deps` so transitive dependency lints could fail valid crate PRs.
- **Fix & Impact:** Resolved all 18 clippy errors cleanly and added `--no-deps` to `axon_superopt_pr_factory.py` Gate #1 (`--self-test` 5/5 PASS; `cargo clippy -p axon-polyglot --lib -- -D warnings` now passes with **0 warnings in 0.66s**).

### L10. Broke `axon-superopt-worker` Head-of-Line Poison Queue & >19× `crate-superopt` Speedup
- **Failure & Root Cause:** Three compounding issues kept `axon-superopt-worker.service` at `processed=0, err=5/5, rem=66` for 4 consecutive runs:
  1. `crate_superopt.rs` invoked `cargo test --release --no-run -p <crate>` WITHOUT `--lib`, compiling huge integration test binaries (`cli_run.rs`, etc.) and timing out at 180s.
  2. Errored tickets were intentionally excluded from `state["processed"]`, causing the same 5 failing tickets (including 3 duplicate `emit_call` entries) to poison the top of the queue forever.
  3. `synthesize_crate_rust_candidates` missed `vec![]`, `HashMap::new()`, `HashSet::new()`, and functions with leading `///` doc comments, while `axon_superopt_worker.py` only recorded failing candidates in `candidates_eval` (hiding evaluated counts).
- **Fix & Impact:** Added `--lib` in `crate_superopt.rs` (`emit_call` dropped **`>180s` -> `9.36s`**, **`>19×`** speedup; `dpll` ran 3 candidates in `16.4s`), expanded Rust candidate templates, fixed `candidates_eval` reporting, and added per-function `(crate, file, fn_name)` dedup + 12h `error_cooldowns` in `axon_superopt_worker.py` (`tests_axon_superopt_worker.py` 9/9 PASS; live queue advanced `rem=66 -> 57`).

### L11. Fixed All 5/5 `fusen-local` HarnessBench Compatibility Blockers
- **Failure & Root Cause:** HarnessBench `fusen-local` shootout had 5/10 failures across coding harnesses:
  1. `claude-code`: `400 output_config.effort "high" is not supported (m212 D13)` on local GPU 0 Inkling-2-Mini.
  2. `deepseek-harness`: `thinking.budget_tokens is required` when `thinking.type == "enabled"`.
  3. `oh-my-pi`: missing `"apiKey"` in generated `models.json` Anthropic provider (`harnessbench/src/fusen-backend.ts`).
  4. `open-claude-code`: defaulted to `opengateway` provider without `--provider anthropic`.
  5. `codex`: Loopgate `gateway/gateway.js` `dispatchOpenAIResponses` (and `dispatchOpenAIChat`) only checked `isClaudeModel(model)` and omitted `modelRoutes.match(model, body, req.headers)`, forwarding `fusen-local` on `/v1/responses` to `chatgpt.com` instead of bridging to `/v1/messages` -> Fusen `:18496`!
- **Fix & Impact:** Fixed #1–#2 in `fusen_router.py` (restarted `axon-fusen-router.service`), #3–#4 in `harnessbench` (`664b7f4`), and #5 in `loopgate/gateway/gateway.js` (zero-downtime `trainloop upgrade` `:3460 -> :3459`). Verified live **HTTP 200** on `/v1/messages`, `/v1/chat/completions`, and streaming `/v1/responses` (`OK_RESPONSES`) with `model: "fusen-local"`.

### L12. Fixed `axon-local-distill`, `axon-repo-selfplay`, and Activated Unwired Pillar #3 (`axon-on-policy-rlvr`)
- **Failure & Root Cause:**
  1. `local_distill_and_synth.py` exhausted its small `examples/` pool (`3` consecutive `written: 0` runs).
  2. `repo_selfplay_proposer.py` yielded `0` new tasks (`45` vacuous rejections, `9.1s`) because `synthesize_rust_selfplay_tasks` ignored `existing_fps`, re-scanned the same 4 alphabetical `micode` `.rs` files every run, omitted `axon/crates`, and had only 3 narrow Python AST mutators.
  3. `on_policy_rlvr_rollout.py` (Pillar #3) had NEVER been scheduled (`axon-on-policy-rlvr.{service,timer}` didn't exist), had a token-path typo (`/etc/cere-inkling-dev-front/client.token` vs `/etc/cere-inkling-dev/client.token`), and never loaded `goldilocks_rlvr_tasks.jsonl` — leaving all 26 self-play tasks `untested` and `on_policy_rlvr` at `0` runs in `rsi_roi_meta_scheduler`!
- **Fix & Impact:**
  - Expanded `local_distill_and_synth.py` `src_dirs` (`axon-forge-intel/tests/corpus/references` + `compilebench/benchmarks`): immediately produced **+5 verified pairs** (`reason: null`), and live `axon-local-distill.service` resumed active distill+synth generation.
  - Fixed `repo_selfplay_proposer.py` (added `axon/crates`, `existing_fps` + shuffled Rust mining, 5 Python AST mutators): live run jumped **`0 -> 10` new verified tasks (`6` Python + `4` Rust) in `112ms`** (`81×` faster, `1` vacuous rejection vs `45`).
  - Fixed `on_policy_rlvr_rollout.py` token path + `select_goldilocks_tasks` (`untested`/`goldilocks` prioritization) + `max_tokens=2048`; verified live on GPU 0 `:18485` (**`3/6` passed, `pass_rate=0.50`, `wrong_acc=0`, `goldilocks: 0 -> 2`**); installed & enabled `/etc/systemd/system/axon-on-policy-rlvr.{service,timer}` (every 3h, GPU 0 only).

### Remaining Diminishing-Returns Frontier (Explicitly Tracked)
- `cere-nightly-gpu.service` (`prefill_isolation`, `model_k14`, `model_k15`) — GPU-1-adjacent nightly suite (`model_k14` OOM 137 on 47.7 GiB `/dev/shm`, `model_k15` 1/11 memory test, `prefill_isolation` bit-exact rows); re-runs on tonight's 02:00 EST window.
- `json-parse` (`2.41×` vs `clang -O3 -march=native`) & `parallel-workqueue` (`1.84×`) — remaining CompileBench outliers out of 14 benchmarks (geometric mean across all 14 is now `~1.16×` of `clang -O3 -march=native`, beating clang on 4 and tying on 4).

---

## 5. Late-Evening Compiler & RSI Compounding Waves (2026-12-05 20:55–21:15 EST)

### L13. Sound Bounds-Check Elimination (`ranges.rs`) + Silent `AXON_TARGET_CPU` Build-Cache Poisoning Fix (`main.rs`)
- **Failures & Root Causes:**
  1. `crates/axon-core/src/codegen/ranges.rs` (`bounds_safe_indices_with_params`) only recognized `let n = arr.len()` (1-to-1) and literal `0..n` loops, missing `arr_repeat(_, n)` / `arr_range(0, n)`, nested triangular loops (`for j in i + 1..n`), and 2D flattened indexing (`arr[i * n + j]` / `let row = i * n; arr[row + j]`). It also inserted `n` into `mutated` whenever passed by value to `arr_repeat(_, n)`!
  2. `crates/axon-core/src/main.rs` NEVER hashed `AXON_TARGET_CPU` (or resolved host CPU/features for `"native"`), `AXON_LTO`, `AXON_PGO_GEN`, or `AXON_PGO_USE` into either the single-module `.axc` cache key or the CGU `interface_hash`. Every `AXON_TARGET_CPU=native` build following a `generic` build silently returned a stale SSE2 object file (`ymm/zmm=0`), throwing away **2.09× AVX-512 performance**!
- **Fixes & Measured Impact (`WrongAcc == 0`, 1,222/1,222 `axon-core` unit tests PASS):**
  - Upgraded `ranges.rs` with sound `LenKey` tracking (`arr_repeat`/`arr_range`, `limit + 1`, `nn = n * n`), scoped nested loop bounds (`for j in i + 1..n`), and 2D flattened proofs + 13/13 unit tests including negative soundness guards.
  - Emitted IR `__axon_bounds_panic` calls dropped to **`0`** on `matmul`, `nbody`, and `sieve`!
  - Added `append_build_tuning_salt()` to BOTH single-module and CGU cache keys in `main.rs`.
  - **`matmul` (`AXON_TARGET_CPU=native`, cached):** **`2.25 ms` (0 AVX-512) → `1.08 ms` (`653` AVX-512/AVX2 instructions, `2.09×` speedup, beating `clang -O3 -march=native` `1.18 ms`, and `657×` faster than morning's `710 ms`!)**.
  - **`nbody` (`O3`):** **`4.25 ms → 2.58 ms` (`1.65×` faster, beating `clang -O3` `2.60 ms`!)**.
  - **All 14/14 CompileBench benchmarks vs `clang -O3 -march=native`:** bit-exact (`WrongAcc == 0`), beating clang on `warmup` (`0.80×`), `fib-recursive` (`0.81×`), `hello` (`0.89×`), `qsort` (`0.98×`), and tying on `collatz` (`1.00×`), `mandelbrot` (`1.03×`), `matmul` (`1.03×`), `sieve` (`1.06×`).

### L14. Unblocked `axon-core` `crate-superopt` (`>180s` Timeout → `52.7s`) + Activated `$0` LLM-Guided Mode (`--mode auto`)
- **Failures & Root Causes:**
  1. `crate_superopt.rs` compiled every candidate with `profile.release.lto="thin"` and `incremental=false`, rebuilding all 12,000 lines of `axon-core` per candidate and timing out at `180s` on all 3 `axon-core` tickets (`collect_sigs`, `compute_exfiltrating_params`, `call_builtin`).
  2. `propose_llm_crate_rust_candidates` in `axon_superopt_worker.py` sent `"model": "auto"` to `/chat/completions` (missing `/v1` and rejected by Loopgate) instead of `"fusen-local"` at `/v1/chat/completions`.
- **Fixes & Impact:** Switched `crate_superopt.rs` to `profile.release.lto="off"`, `profile.release.incremental=true`, `codegen-units=32`, and added module-stem ABBA test filtering (`infer::`). `axon-core::collect_sigs` dropped from **`>180s` timeout → `52.7s`** (baseline + 3 candidates + 1,222 tests verified, `WrongAcc == 0`). Fixed `/v1/chat/completions` + `fusen-local` + `max_tokens=1536` (avoiding local thinking over-budget) and enabled `--mode auto --llm-endpoint http://127.0.0.1:3456/v1` on `axon-superopt-worker.service` (verified live `LlmCrateRewrite` in <3s at $0 cloud cost).

### L15. Fixed `micode-core` Top Harness-Friction Root Causes & `rsi_roi_meta_scheduler` Swap Guard
- **Failures & Root Causes:**
  1. `HARNESS_FRICTION_REPORT.md` showed `205,915` wasted tokens and `316` errors in 24h from `_write`, `_edit`, `_read`, and `Bash` calls because `micode-core/src/normalizer.rs` `alias_map`/`typed_slot_kind` omitted `_write`/`Write`, `_edit`/`Edit`, `_read`/`Read`, and `Bash`, AND `raw_loop.rs` turned unparseable streamed JSON (fences/trailing commas) into `Value::Null` BEFORE `normalize_tool_args` could repair it!
  2. `rsi_roi_meta_scheduler.py` flagged `swap_saturated = True` (throttling `max_gpu0_concurrency=1`) whenever cold Linux swap pages hit `>= 85%` even with **66 GB of free RAM** available.
- **Fixes & Impact:** Fixed `micode-core/src/{normalizer.rs,raw_loop.rs}` (`cargo clippy -- -D warnings` 0 warnings, `29/29` normalizer tests PASS); updated `rsi_roi_meta_scheduler.py` to require `swap_used_pct >= 85% AND mem_available_gb < 16.0` (verified live `swap_saturated: False`); synced all live systemd units into `deploy/systemd/`.

### L16. `ranges.rs` `place_root_top` (`0` Overflow Checks on `matmul`/`nbody`/`sieve`), Signal #5 Batch-Job Rollback Storm Fix, & `ecosystem_autoresearch` `latest-full` Fix
- **Failures & Root Causes:**
  1. `crates/axon-core/src/codegen/ranges.rs` line 209 ran `E::AssignTo { place, .. } => a.idents_top(place)`, forcing index variables (`i`, `j`, `n`, `c`, `slot`, `p`) inside `a[i * n + j] = ...` to `Range::Top` even though element assignment only mutates the root array `a`.
  2. `rsi_telemetry_capture.py` Signal #5 evaluated interactive LLM TTFT (`> 15000 ms`) and edit success thresholds on non-inference batch RSI jobs (`repo_bank_fp == "loopgate_rsi"`, gears `cycle_fast`, `cycle_nightly`, `train_rlcd_lora`, `bench_gate`), causing `loopgate_rsi_runner.py` to trigger bogus live-adapter auto-rollbacks every 3 hours (and loop endlessly when no prior backup existed).
  3. `ecosystem_autoresearch.py` `latest_compilebench_run()` sorted `results/` alphabetically, picking `latest-smoke` (1 record) over `latest-full` (32 records) for 11+ consecutive runs, and `MICODE_CEILING_HARD_TIERS` lacked the 3 new multi-language HarnessBench tasks (`13-rust-borrow-perf-fix`, `14-python-polyglot-bugfix`, `15-multi-file-regression-triage`).
- **Fixes & Impact (`WrongAcc == 0`):**
  - Replaced `idents_top(place)` with `place_root_top(place)` in `ranges.rs`: `matmul`, `nbody`, and `sieve` now emit **`0` bounds checks AND `0` checked overflow traps** (`bp=0, ovf=0`; `sieve` `1.01×` of `clang -O3 -march=native`; `parallel-workqueue` `20.83 -> 19.41 ms`; `json-parse` `14.57 -> 13.71 ms`).
  - Excluded non-inference `loopgate_rsi` gears from Signal #5 rollback triggers in `rsi_telemetry_capture.py` & `loopgate_rsi_runner.py` + tracked `unrollbackable_adapter_shas`: live flagged groups dropped **`5 → 1`** (`11/11` runner tests PASS).
  - Updated `ecosystem_autoresearch.py` to prefer `latest-full`, guard `wall_delta` by same-suite record count, and include tasks `13–15` (`57/57` tests PASS; live `--target axon` now tracks `32/32` full records with `keep_or_revert: "keep"`).

### L17. Fixed `axon-forge-warm-weightlab` (`:18495/decide` & `/train`) `NameError: torch` HTTP 500, Signal #5 24h Rolling Window (`5 → 0` False Rollbacks), & `fusen-router` `GET /health`
- **Failures & Root Causes:**
  1. `tools/forge_inkling_eval/warm_weightlab_daemon.py` imported `torch` locally inside individual methods, but omitted `import torch` in BOTH `handle_decide()` (`POST :18495/decide`) and `handle_train()` (`POST :18495/train`). As a result, `decisions_served` was `0`, every `POST /decide` threw **`HTTP 500: {"error": "name 'torch' is not defined"}`**, and `loopgate-rsi-nightly`'s `run_nightly_regression_gate` failed `bench_gate` on every 3-hour run!
  2. `rsi_telemetry_capture.py` Signal #5 (`build_adapter_attribution`) scanned the entire unbounded history of `pipeline_spans.jsonl` and `loopgate_tee_trajectories.jsonl` with zero rolling window cutoff, blaming 52 stale `2026-12-02` `wave_infer_gpu0` spans (`adapter_sha256=None`) on every subsequent adapter forever.
  3. `fusen_router.py` only handled `GET /healthz` and returned `404` on `GET /health`.
- **Fixes & Live Verification (`WrongAcc == 0`):**
  - Added `import torch` to `handle_decide()` and `handle_train()` in `warm_weightlab_daemon.py` and restarted `axon-forge-warm-weightlab.service` (CPU coexist mode, 0 MiB GPU 0 VRAM, GPU 1 untouched): live `POST :18495/decide` now returns **`HTTP 200`** (`decision: true, p_true: 0.71391, rlcd_calibrated: true`)!
  - Added a 24h rolling window cutoff + untagged `wave_infer_gpu0` filter to `build_adapter_attribution()` in `rsi_telemetry_capture.py` (`15/15` tests PASS): live `axon-rsi-telemetry-capture.service` dropped Signal #5 flagged rollback groups **`5 → 0`** (`21` active groups)!
  - Added `GET /health` alias in `fusen_router.py` and restarted `axon-fusen-router.service` (verified live `HTTP 200`).

### L18. Packed Narrow-Int `arr_repeat` (`[u8]`/`[i32]`) & Broken Native `emit_spawn` Fixed (`1.16× → 1.061×` of `clang -O3 -march=native`)
- **Failures & Root Causes:**
  1. `axon-core` `codegen/mod.rs` and `emit_arr_i64_repeat` only recognized `Bool` and `F64`, forcing `arr_repeat(0 as u8, n)` to emit 8-byte `i64` stores (`19.2 MB` for `json-parse`, `1 MiB` for `hashmap-churn` state array — 8× memory footprint vs C `uint8_t`/`int8_t`).
  2. `emit_spawn` (`codegen/expr.rs`) assumed `Expr::Spawn(inner)` contained an `Expr::Lambda`, whereas `parser.rs` ALWAYS produces `Expr::Spawn(Expr::Block(...))`. Native `spawn { ... }` evaluated the block synchronously on the caller thread and crashed LLVM IR verification!
- **Fixes & Live Verification (`WrongAcc == 0`, 1,225/1,225 `axon-core` lib tests, 136/136 CompileBench tests):**
  - Extended `arr_repeat` inference and `emit_arr_i64_repeat` to preserve narrow int widths (`1|8|16|32` bit -> `memset` for `i8`/`u8`), and wrapped non-lambda `Expr::Spawn` bodies in a zero-param closure capturing enclosing locals for `__axon_spawn` (`std::thread::spawn`).
  - **14-benchmark CompileBench geomean vs `clang -O3 -march=native` dropped `1.16× → 1.061×` (`WrongAcc == 0`, 14/14 bit-exact, beating clang on 7/14 benchmarks!)**:
    - `parallel-workqueue`: `19.58 ms → 10.60 ms` (`1.87× → 1.03×` of 4-pthread clang!).
    - `hashmap-churn`: `17.36 ms → 13.40–14.89 ms` (`1.44× → 1.04–1.19×`).
    - `json-parse`: `13.56 ms → 11.34 ms` (`2.20× → 1.88×`).

### L19. MiCode `fs_edit` Tier-4 Monotonic `read`-Gutter Fallback + `rsi_looped_nightly` RLVR Wiring + Live Nightly Regression Gate
- **Fixes & Verification:**
  - Added strictly fail-closed Tier-4 monotonic `read`-gutter stripping (`"42\t..."`, `"42 | ..."`, `"42: ..."`) to `micode-core/src/tools/fs_edit.rs` (`52/52` `fs_edit` tests PASS, `0` clippy warnings).
  - Wired `on_policy_rlvr_dapo.jsonl` (including truncated/empty failed rollouts) and `repo_selfplay/goldilocks_rlvr_tasks.jsonl` into `tools/looped_coder/rsi_looped_nightly.py` (`on_policy_rlvr: 1`, `repo_selfplay_goldilocks: 46`, `cere_math_rlvr: 24`, `verifier_backed_share_pct: 91.6%`).
  - Live-verified `loopgate_rsi_runner.run_nightly_regression_gate`: `passed: True, wrong_acc: 0, decide HTTP 200 (p_true=0.71391, 498.67ms), compilebench_oracle OK`.

### L20. `loopgate-rsi-fast` 48.3× Speedup (`79.38s → 1.64s`) & `cere-math-rsi` Plateau Break (`+5` New Verified Pairs)
- **Root Causes:**
  1. `loopgate-rsi-fast.service` ran `calibrate_rlcd` (`62.87s`) unconditionally every 30 min, AND `_kl_woud_input_digest` hashed `st_mtime_ns` (which changed every cycle when Stage 3/9 rewrote byte-identical JSONL files), forcing a `14.8s` (`3m 29s` CPU) retrain on unchanged data!
  2. `cere_math_rsi_runner.py` emitted the same 5 static contract pairs every run (`appended_new=0`).
- **Fixes & Live Proof:**
  - Added SHA-256 trajectory digest skip to Stage 4 (`calibrate_rlcd`) on `mode == "fast"` AND replaced `st_mtime_ns` with file-content SHA-256 in `_kl_woud_input_digest` (`11/11` tests PASS). Live `loopgate-rsi-fast.service` dropped **`79.38s → 1.64s` (`48.3×` faster; `cal_ms: 0.0`, `kl_woud_ms: 207.1 [unchanged_dataset_digest]`)**!
  - Added per-model KV/vocab contracts + 5 formally asserted kernel/runtime contracts (GQA, KV-page stride, group quant alignment, MoE top-k routing, LoRA rank/scale) to `cere_math_rsi_runner.py` (`--self-test` 3/3 PASS; live run appended **`+5` new `WrongAcc == 0` pairs**).

### L21. HarnessBench `fusen-local` Empty-Key / Stale-`models.yml` / `openclaude --provider openai --bare` Fix & `cere-nightly-gpu` Read-Only Triage
- **Root Causes (HarnessBench):**
  1. `fusen-backend.ts` used `process.env.ANTHROPIC_API_KEY ?? 'dummy-fusen-key'`, which propagated `""` when set empty, AND left a stale Dec-2 `models.yml` in `.bench-scratch/omp-agentdir-fusen-local/` missing `api: anthropic-messages` & `apiKey`.
  2. `open-claude-code` ignored `ANTHROPIC_BASE_URL` under saved profiles (`401`); routing via `--provider openai --bare` with `CLAUDE_CODE_USE_OPENAI=1` + `OPENAI_MODEL=fusen-local` hits Fusen `:18496/v1` directly.
- **Live Verification (`340/340` vitest tests PASS):** On `01-reverse-string.yaml` (`fusen-local`, `$0.0000`), **`open-claude-code` (`1.0` in `3.98s`), `micode` (`1.0` in `8.76s`), `codex` (`1.0` in `10.43s`), and `oh-my-pi` (`1.0` in `26.44s`) all PASSED 100%**, and `claude-code` completed with 0 auth/protocol errors.
- **Read-Only `cere-nightly-gpu` Triage (GPU 1 Untouched):**
  - `model_k14`: `cereshare.slice` is at `74.68 / 80.0 GiB` (`MemoryCurrent=80.18 GB` from existing `/dev/shm/cere-host*`), leaving only `5.32 GiB` free -> `47.7 GiB` pre-publish segment hits `no_room` and OOM-kills with exit `137`.
  - `model_k15`: `10/11` snapshot tests bit-exact (`differing=0` across 47.5M tap values); `test_memory_vs_merge_base` failed under host RAM pressure (`MemAvailable min 24.1 GiB`).
  - `prefill_isolation`: `4/7` pass, `3` fail on `56` bit-level rows at `p12/M28` and `p13/M21` (`gdn_qkv`, `gdn_out`, `moe_router`, `attn_o`, `ple_value`) + `14` `tactic_-1` routing mismatches (genuine GPU kernel batched-vs-M1 determinism delta).





