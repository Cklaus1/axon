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
