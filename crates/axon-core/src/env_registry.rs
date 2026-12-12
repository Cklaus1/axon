//! Every `AXON_*` environment variable the shipped code reads, with what it does.
//!
//! WHY THIS EXISTS.
//!
//! The meanings lived only in `CLAUDE.md`'s table, which documents 21 of 47 and
//! says so. That is the right call for a curated card — but it left no tool able
//! to enumerate them, so `axon reference` could describe verbs, builtins and
//! diagnostic codes exhaustively and say nothing about the knobs that change how
//! a run BEHAVES. A var that silently does nothing (or silently does something)
//! is the worst case: `AXON_ALLOWED_EFFECTS` and `AXON_BUDGET_TOKENS` were both
//! documented as enforced while being read by nothing at all, and only a
//! behavioural diff found it.
//!
//! Scope is the SHIPPED source (`crates/*/src`), not test harnesses. A variable
//! only a test reads is not part of the language, and listing it would imply a
//! supported knob.

/// `(name, description)` for every `AXON_*` var read by shipped code.
///
/// Gated in both directions by the tests below: a var read without a row here
/// fails, and a row here for a var nothing reads fails too.
pub const ALL_ENV_VARS: &[(&str, &str)] = &[
    // ── Determinism & execution ──────────────────────────────────────────
    ("AXON_SEED", "seed the RNG (u64) so `random_*` runs reproduce"),
    ("AXON_EQ_ALONE", "TEST-ONLY re-exec marker: a test that must run in a fresh single-test process (it forks) re-runs itself with this set to its own name, so a multi-threaded test process never forks (axon-fabric observer_service, axon-guest-init)"),
    ("AXON_EQ_GIT_ENV", "TEST-ONLY re-exec marker: the git_cmd environment test runs the child in a process whose environment it controls (axon-fabric git_data)"),
    ("AXON_EQ_HARDEN", "TEST-ONLY re-exec marker: the helper's harden() test runs in a fresh single-test process because it forks (axon-fabric privileged_launcher)"),
    ("AXON_MAX_DEPTH", "interpreter recursion-depth ceiling (default 6000, clamped to 1,000,000); the interpreter thread stack scales with it. Native binaries have no depth counter; they recurse until the OS stack overflows (exit 101, \"stack overflow\")"),
    ("AXON_MAX_STEPS", "run-wide step ceiling (a whole number): a step is one loop-body entry (`while`, `while let`, `for`), one fn-body entry or one lambda-body entry, counted identically by both engines; the step past it stops the run with E1006, exit 9. Counted per run (one CLI invocation): under `axon test` every test spends from one budget. Unset = no bound; a malformed value fails closed to 0. A ceiling's `steps` narrows it. Interpreter-only: `axon build` refuses (E0910) and a native binary exits 2"),
    ("AXON_WALL_MS", "run-wide wall-clock ceiling in milliseconds, checked at the first step and every 4096th after it (steps as AXON_MAX_STEPS); past it the run stops with E1006, exit 9. Unset = no bound; a malformed value fails closed to 0. A ceiling's `wall_ms` narrows it. Interpreter-only: `axon build` refuses (E0910) and a native binary exits 2"),
    ("AXON_ENGINE", "engine for fn bodies under `axon run`/`axon-run`/`axon test`/`axon goal`: `vm` (default; R50 bytecode engine, a body compiled on its second entry or on its first when it holds a loop that may run long, same observable behaviour) or `tree` (the reference tree-walker); any other value exits 2 before the program runs. A sealed run (`axon test --seal`, R51) executes on the tree only: unset or `tree` selects it, `vm` is refused (exit 2)"),
    ("AXON_VM_TRACE", "`1`: under AXON_ENGINE=vm, print one `vm: ...` stderr line per compiled body (op and tree-fallback counts), per fallback, and `vm: defer <name>` per body whose first entry runs on the tree; never changes stdout or the exit code"),
    ("AXON_VM_EAGER", "`1`: under AXON_ENGINE=vm, compile every body on its first entry instead of deferring a body with no long loop to its second entry (R50 S9); never changes stdout or the exit code"),
    ("AXON_CLOCK", "deterministic virtual clock `<start_ms>[:<tick_ms>]`; `sleep_ms` advances it without really sleeping"),
    ("AXON_PATH", "colon-separated module search path for `mod`/`use` imports; then the entry file's directory, last (never group/world-writable or the temp dir, never under `AXON_PATH_EXCLUSIVE`, never while sealing)"),
    ("AXON_PATH_EXCLUSIVE", "exactly `1`: resolve modules ONLY from AXON_PATH, never `~/.axon/lib`, the binary's own library or the entry file's directory. Fabric sets it for every check it runs, so a verdict depends on nothing outside the suite and the candidate"),
    ("AXON_STRICT", "promote advisory hazard diagnostics to errors (today E0302, an unused Result); `axon deploy` sets it itself"),
    ("AXON_RUNTIME_DIR", "`axon build`: directory holding the prebuilt native runtime staticlibs (`libaxon_rt.a`, `libaxon_rt_ai.a`; `<dir>/<triple>/` for `--target`). When set it is the ONLY place searched; unset, the compiler uses the install layout beside it (`<bin>/../lib/axon/runtime/<profile>/`, see scripts/install.sh), else the runtime in the cargo target dir it was built into, which it rebuilds with the workspace's pinned toolchain only when that runtime is out of date; independent of the current directory, PATH and the caller's Rust toolchain"),
    ("AXON_LINKER", "`axon build`: explicit linker override for the native AOT link. `default`/`ld` (or empty) force the system linker; `mold`/`lld` request that fast linker even if absent (rejected by the driver if it cannot load it). Unset: auto-detect mold, then lld, and pass `-fuse-ld=<linker>` only when the driver accepts it"),
    // ── Record / replay ──────────────────────────────────────────────────
    ("AXON_RECORD", "path to write a host journal: every call through the AxonHost seam, performed for real and appended with its outcome. As sensitive as the run it records"),
    ("AXON_REPLAY", "serve a run from a host journal instead of the world; nothing is performed, and any miss is a divergence (exit 11). Mutually exclusive with AXON_RECORD"),
    ("AXON_AI_REPLAY", "path to an LLM-call replay cache; memoizes `ai_complete` and `ai_extract_uncertain_*` by (prompt, model / builtin name) so an AI run reproduces with no live call"),
    // ── AI routing & policy ──────────────────────────────────────────────
    ("AXON_AI_MOCK", "use deterministic stub AI responses instead of live calls (the real per-token cost is still metered)"),
    ("AXON_CORTEX_GENERATOR_TIMEOUT_MS", "how long `cortex repair --generator cmd:PATH` waits for the operator's program to answer (default 120s). Exists so the deadline can be TESTED: a suite cannot wait two minutes, and an untested deadline is the kind of check that turns out never to fire. A malformed or zero value is ignored in favour of the default rather than disabling every generator"),
    ("AXON_CORTEX_AI_MAX_TOKENS", "the reply cap (`max_tokens`) of every `cortex repair --generator ai:MODEL` request, a whole number of tokens above 0; unset sends 1024. A reply the provider stops at the cap (`finish_reason` `length`, `stop_reason` `max_tokens`) is reported as `generator reply truncated at max_tokens N (...)`, never as a proposal. Cortex only: the interpreter's `ai_complete` keeps 1024 (the AXON_BUDGET_TOKENS reservation). An invalid value exits 2; refused with `--unattended`"),
    ("AXON_CORTEX_AI_REASONING_EFFORT", "the OpenAI `reasoning_effort` field of every `cortex repair --generator ai:MODEL` request: `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`, and only with AXON_AI_PROVIDER=openai; unset sends no field. An invalid value, or one set with the Anthropic codec, exits 2; refused with `--unattended`"),
    ("AXON_CORTEX_AI_TIMEOUT_MS", "the whole-request timeout of every `cortex repair --generator ai:MODEL` call in milliseconds, above 0; unset is 30 s. `--deadline-ms` does not start a call with less than it left. An invalid value exits 2; refused with `--unattended`"),
    ("AXON_CORTEX_AI_SALVAGE", "`1`: a `cortex repair --generator ai:MODEL` reply cut at the reply cap gets ONE follow-up request on the same conversation (same model and settings: the prompt, the cut answer text, never the reasoning, and a request for the body alone); a body it returns is that attempt's proposal, attributed `ai:MODEL+salvage`, and one cut again, empty or failed stays `generator reply truncated at max_tokens N (...); salvage follow-up ...`. Part of the same proposal; not started with less than the call timeout left before `--deadline-ms`. Unset or `0`: no follow-up. Any other value exits 2; refused with `--unattended`"),
    ("AXON_AI_PROVIDER", "live-AI codec: `anthropic` or `openai`"),
    ("AXON_AI_BASE_URL", "gateway URL for live AI calls"),
    ("AXON_AI_API_KEY", "API key for live AI calls"),
    ("AXON_AI_MODEL_CHEAP", "override the model `@[ai(tier: cheap)]` resolves to (default `claude-haiku-5-5`); also the first choice for every `ai_extract_*` call and `axon improve discover --ai`"),
    ("AXON_AI_MODEL_BALANCED", "override the model `@[ai(tier: balanced)]` resolves to (default `claude-sonnet-4-6`); `ai_extract_*` and `axon improve discover --ai` fall back to it when AXON_AI_MODEL_CHEAP is unset, then to `claude-haiku-5-5`"),
    ("AXON_AI_MODEL_STRONG", "override the model `@[ai(tier: strong)]` resolves to"),
    ("AXON_BUDGET_TOKENS", "run-wide AI token cap (provider tokens, input + output): every model call (ai_complete, ai_extract::<T>) first reserves prompt bytes + 16 + the 1024-token reply cap and halts with E1303 (exit 5) BEFORE dispatch if that does not fit, then is charged what it used. A malformed value fails closed to 0"),
    ("AXON_DOTENV", "path to a `.env` file to load for AI configuration"),
    ("AXON_DOTENV_WALK", "walk parent directories looking for a `.env` file"),
    // ── Capabilities, principals, audit ──────────────────────────────────
    ("AXON_CEILING", "path to an operator ceiling file (`axon-ceiling/1` JSON; same as `--ceiling` on run/session/goal/test, where the same file spelled two ways is one ceiling): every key required (`schema`, `effects`, `fs_read`, `fs_write`, `net`, `ai_tokens`, `ai_calls`, `max_depth`, `steps`, `wall_ms`; `null` = explicitly unbounded, except `fs_write`, which must be a list). Each bound narrows its env var counterpart (narrowest wins, a program cannot widen it); `ai_calls` (run-wide model calls, extracts included; E1303, exit 5) has none. The run-wide bounds (`ai_tokens`, `ai_calls`, `steps`, `wall_ms`) count per run (one CLI invocation), so under `axon test` every test spends from one budget. Its presence turns `--require-contained` on (R45 checks `main`; `@[test]` fns are not entry points). A missing/unknown key, malformed value, unreadable file, or a file inside its own `fs_write` scope is E1007, exit 2, before any program code runs. Its sha256 is recorded in `run_start`. Interpreter-only: `axon build` refuses (E0910) and a native binary exits 2"),
    ("AXON_ALLOWED_EFFECTS", "ambient effect ceiling for the whole run; a true ceiling that an inner sandbox may narrow but never widen. EMPTY means deny every effect and is not the same as unset; a value that is not UTF-8 also denies every effect (with a warning). Interpreter-only"),
    ("AXON_ALLOWED_FS_READ", "ambient read-path scope for the whole run: comma-separated path prefixes, matched like `sandbox_create_scoped` (per argument, `..` refused), and the path's resolved target (symlinks followed; `/proc` magic links refused) must lie under a granted prefix's target, pinned when the scope is created (unix; wasm keeps the text match). A `/proc/` grant still exposes same-uid processes' procfs entries. Hard links and bind mounts inside a grant are not detected. Residual: a concurrent same-uid writer can race the check. Unset = unrestricted, EMPTY = deny every filesystem read, `*` = unrestricted. Independent of AXON_ALLOWED_EFFECTS (with it unset every effect stays allowed and only paths are restricted); a ceiling an inner sandbox may narrow but never widen. Interpreter-only"),
    ("AXON_ALLOWED_FS_WRITE", "ambient write-path scope for the whole run, as AXON_ALLOWED_FS_READ for writes (`write_file`, `append_file`, `file_copy`'s destination, both `file_rename` paths, `dir_create`, the durable store, the `@[adaptive]` provenance row). EMPTY = deny every write while `println` keeps working. Interpreter-only"),
    ("AXON_ALLOWED_NET", "ambient host scope for the whole run: comma-separated host globs, matched like `sandbox_create_scoped`; checked before any connect. Unset = unrestricted, EMPTY = deny every host (the AI builtins' fixed endpoint included), `*` = unrestricted. Independent of AXON_ALLOWED_EFFECTS. Interpreter-only"),
    ("AXON_PRINCIPAL", "the principal a run executes as — audit ATTRIBUTION only; it grants and withholds nothing"),
    ("AXON_GUEST_ALLOW_NO_POLICY", "axon-guest-init: start the guest even though no capability policy could be loaded from the kernel cmdline (`axon.policy=`) or MMDS (no effect ceiling, no token cap, no seccomp). READ ONLY in builds with the non-default cargo feature `dev-allow-no-policy`; a default build ignores it and REFUSES, because Linux copies `NAME=value` cmdline words into init's environment, so a runtime flag would be reachable by whoever can append one"),
    ("AXON_REQUIRE_IMPORTS_DIGEST", "the `axsha256:` imports_digest (`axon imports --json`) a run must load: `axon run`/`test`/`goal`/`session`/`deploy` compare the import closure they loaded and exit 8 before executing anything when it differs. In `axon session` the first cell whose closure differs is refused with E2404 (its frame or human render is emitted; it does not execute or accumulate), no further input is read, and the session ends through its normal end path with exit 8 — so `use` the approved modules in the first cell. Read once and removed from the environment, so it binds that process only, not programs it spawns. Any other verb refuses it (exit 2); a built binary refuses it at start (exit 2). Interpreter-only"),
    ("AXON_OUTCOME_FD", "set by a supervisor (axon-os capture and job runs): the fd number (above 2; axon-os passes 3, a pipe) to which `axon run` writes exactly one `axon-outcome/1` JSON line before it exits (`schema`, `nonce`, `kind` = exit, fault or compile, `code` = the exit status, `class` = for an exit return, exit, inner-exit or stray, `reason`), at most 4096 bytes. Class `exit` is an `exit(n)` from `main` itself outside every `sandbox_run`; `inner-exit` is one inside `sandbox_run` or in a module-level `let` before `main`. The supervisor classifies the run by that record, never by the program's stderr or stdout. Must be set together with AXON_OUTCOME_NONCE_FD. Read once and removed from the environment; the fd is made close-on-exec, so neither the program nor a process it spawns sees them. An fd that is not open is refused (exit 2); any verb other than `axon run` refuses it (exit 2). Linux, interpreter-only"),
    ("AXON_OUTCOME_NONCE_FD", "set by a supervisor with AXON_OUTCOME_FD: the fd number (above 2; axon-os passes 4) of a pipe carrying the per-run nonce (16-128 lowercase hex digits and a newline) `axon run` repeats in its `axon-outcome/1` record, so a record without it is not this run's. The nonce is never in the environment (whose kernel copy /proc/self/environ a program granted /proc/ can read): `axon run` reads it once (at most 130 bytes), closes the fd, removes the variable and makes itself non-dumpable, so a spawned process cannot open its /proc files. A short, long or non-hex nonce, an fd that is not open, or any verb other than `axon run` is refused (exit 2). The retired AXON_OUTCOME_NONCE is refused (exit 2). Linux, interpreter-only"),
    ("AXON_OUTCOME_NONCE", "retired (genviab-b3 B3-3): the outcome nonce once travelled in this variable, where a program granted /proc/ could read it from /proc/self/environ. It now travels on the AXON_OUTCOME_NONCE_FD pipe. `axon run` refuses a run that still sets it (exit 2, naming the replacement), so a stale supervisor fails loudly rather than grading by a readable nonce"),
    ("AXON_REQUIRE_CERTS", "fail closed on the R23 solver-free kernel-mint certificate check instead of the default silent pass"),
    ("AXON_ATTEST_KEY", "operator-provisioned attestation key (hex, >=16 bytes). When set, axon-vm signs AND verifies the attestation report under it, so a report signed by anyone else fails. Unset falls back to an ephemeral per-process key, where signer and verifier are the same process — real integrity over the measurement, but attesting nothing to a third party"),
    ("AXON_APPROVAL_KEY", "operator approval key (hex, >=16 bytes), separate from AXON_ATTEST_KEY. When set, axon-os seals run records as `axrmac1:` (HMAC under a derived record subkey) and its verifier refuses unkeyed `axrec2:`/`axrec3:` records, so records archived before the key was set no longer verify or replay. Unset or blank = unkeyed (`axrec3:`, integrity only); malformed or short = refused, never a silent fall back. Symmetric: every holder can mint"),
    ("AXON_AUDIT_LEDGER", "path to the R28 capability audit ledger"),
    ("AXON_LEDGER_DEV_IMPERSONATE", "development-only escape for axon-ledger: when exactly `1`, a CLAIMED identity (--as / AXON_PRINCIPAL) is trusted for privileged operations again. Any other value leaves it disarmed, so production is the default and the escape cannot be entered by a typo. Admin authority otherwise comes from the real uid via rbac.json authenticated_admins"),
    ("AXON_AUDIT_DETERMINISTIC", "use a counter instead of a clock for ledger timestamps, so audit output is reproducible in tests"),
    ("AXON_KILL_FILE", "kill file the axon-os supervisor polls; its EXISTENCE trips nothing — the job stops only once its CONTENT reads `{\"latch\":\"tripped\"}`"),
    // ── Goal search ──────────────────────────────────────────────────────
    ("AXON_GOAL_CONTINUE", "resume a `goal` search from the best prior input in the provenance log (set automatically by `axon goal --iterate`)"),
    // ── Session (R44) ────────────────────────────────────────────────────
    ("AXON_DUMP_BINDINGS", "write a cell's final bindings back as Axon source literals — the session substrate, also usable by an external driver"),
    ("AXON_DUMP_SHAPES", "write a `name: shape` inventory of every binding, including ones that could not be persisted"),
    // ── SMT proving ──────────────────────────────────────────────────────
    ("AXON_PROOF_TIMEOUT_MS", "per-obligation SMT solver timeout; 0 selects the Z3-free runtime-check fallback"),
    ("AXON_PROOF_DEPTH", "SMT unrolling/search depth bound"),
    // ── Substrates: VM, OS, wasm, native ─────────────────────────────────
    ("AXON_HOST_SOCKET", "guest-kernel hypercall bridge socket; takes priority over AXON_VM_VSOCK_PORT for `host_await`"),
    ("AXON_VM_VSOCK_PORT", "vsock port for `host_await` inside an axon-vm microVM (set by the launcher)"),
    ("AXON_VM_ALLOWED_EFFECTS", "effect ceiling delivered to a guest via the VM's MMDS policy"),
    ("AXON_VM_TIMEOUT_SECS", "wall-clock bound on a microVM run"),
    ("AXON_VM_SOCKET_TIMEOUT_SECS", "bound on waiting for the VM's control socket"),
    ("AXON_VM_DEBUG", "verbose microVM launch diagnostics"),
    ("AXON_VM_QUIET", "suppress microVM launch chatter"),
    ("AXON_CONFIG_DIR", "override the config directory the VM reads its Principal registry from"),
    ("AXON_CI_NO_KVM", "force mock mode where /dev/kvm is unavailable (CI)"),
    ("AXON_OS_TIMEOUT_MS", "axon-os bound on a supervised job (`run_bounded`)"),
    ("AXON_WASM_RT", "path to the wasm runtime used to execute a built wasm artifact"),
    ("AXON_ANDROID_API", "Android API level for the NDK cross-link"),
    ("AXON_NATIVE_TRACE", "trace native-FFI module calls (gfx mock)"),
    ("AXON_BIN", "path to the `axon` binary an out-of-process tool invokes (axon-os, the axon-intent check->repair loop)"),
    ("AXON_INTENT_TIMEOUT_MS", "per-call deadline for an `axon-intent --generator` (its whole process group is killed at it)"),
    ("AXON_CC_DEBUG", "axon_cc shim: verbose stderr diagnostics for the cc-wrapper path (dispatches, cache probes, fallback decisions); read by the axon-metal axon_cc wrapper binary"),
    ("AXON_DUMP_DISASM", "axon-polyglot native_rdna35: when equal to a kernel tag, dump that kernel's emitted disassembly to stderr instead of executing it"),
    ("AXON_EXPORT_KFD_BLOBS_DIR", "axon-polyglot native_rdna35: directory into which emitted KFD kernel blobs are exported alongside execution for external tooling or debugging"),
    ("AXON_METAL_BIN", "axon_shim wrapper: explicit path to the axon-metal binary it front-ends; if set and non-executable, treated as absent and default resolution applies"),
    ("AXON_POLYGLOT_BIN", "axon CLI: explicit path to the axon-polyglot binary used for out-of-process native compilation; overrides the sibling-binary lookup beside the axon executable"),
    ("AXON_PTXAS", "explicit path to the CUDA ptxas assembler used when assembling emitted PTX (axon-polyglot native_ptx, axon-superopt SASS control-flow optimisation); unset resolves ptxas from PATH"),
    ("AXON_SHIM_CACHE_DIR", "axon_cc/axon_shim wrapper: directory of the content-addressed compiled-object cache (default /tmp/axon_shim_cache); a hit serves the cached .o without invoking the host compiler"),
    ("AXON_SHIM_REAL_CC", "axon_shim/axon_cc wrapper: host C compiler the wrapper forwards to (default clang when on PATH, else cc); set to pin a specific toolchain"),
    ("AXON_SHIM_REAL_PY", "axon_shim wrapper: host python3 the wrapper forwards python invocations to; set to pin a specific interpreter"),
    ("AXON_SHIM_REAL_RUSTC", "axon_shim wrapper: host rustc the wrapper forwards rustc invocations to; set to pin a specific compiler"),
    ("AXON_SHIM_REAL_TS", "axon_shim wrapper: host TypeScript runner (bun or node) the wrapper forwards ts/node invocations to"),
    ("AXON_SHIM_RECEIPT_LOG", "axon_cc/axon_shim wrapper: path of a JSONL receipt log appended per invocation; setting it disables the transparent exec fallback so every call is accounted"),
    ("AXON_SMALLMODEL_GOLDEN_DIR", "axon-metal smallmodel_infer: directory of golden expected-output fixtures the small-model inference self-check compares against; unset skips the golden comparison"),
    // ── Test fixtures that shipped code reads ────────────────────────────
    ("AXON_TEST_DOTENV_VAR", "(test fixture) name of a variable the .env loader test expects to find"),
    ("AXON_TEST_DOTENV_NEW", "(test fixture) asserts the .env loader does not clobber an already-set variable"),
    ("AXON_HOST_TEST_VAR", "(test fixture) exercises the host seam's env_var path"),
    // ── Read through the HOST SEAM, not std::env ─────────────────────────
    // These two had no row for as long as they have existed, because the
    // scan above matched only literal `env::var(` forms. R24 TEE.
    ("AXON_TEE_ENCLAVE", "R24 TEE: set to 1 by the gramine-direct manifest to signal the workload is executing inside an enclave; this is what makes `tee_in_enclave()` return true. Read through the host seam, so it is recorded and replayed"),
    ("AXON_TEE_MEASUREMENT", "R24 TEE: the simulated enclave launch measurement returned by `tee_attest_measurement()` when set, a stub otherwise. A genuine hardware-rooted quote comes only from confidential hardware. Read through the host seam"),
];

#[cfg(test)]
mod tests {
    use super::ALL_ENV_VARS;
    use std::collections::HashSet;
    use std::path::Path;

    /// Read every `.rs` under `crates/*/src`, skipping this registry itself.
    fn shipped_source() -> String {
        let crates = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/.."));
        let mut out = String::new();
        fn walk(dir: &Path, out: &mut String) {
            let Ok(rd) = std::fs::read_dir(dir) else {
                return;
            };
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(&p, out);
                } else if p.extension().is_some_and(|x| x == "rs")
                    && p.file_name().is_some_and(|f| f != "env_registry.rs")
                {
                    if let Ok(t) = std::fs::read_to_string(&p) {
                        out.push_str(&t);
                    }
                }
            }
        }
        let Ok(rd) = std::fs::read_dir(crates) else {
            return out;
        };
        for e in rd.flatten() {
            let src = e.path().join("src");
            if src.is_dir() {
                walk(&src, &mut out);
            }
        }
        out
    }

    /// Every `AXON_*` literal handed to `env::var`/`env::var_os` in shipped code.
    fn vars_read(src: &str) -> HashSet<String> {
        let mut found = HashSet::new();
        // `.env_var("` is the HOST SEAM, and leaving it out was a hole in the
        // guard rather than a gap in the registry. `tee_in_enclave` and
        // `tee_attest_measurement` read `AXON_TEE_ENCLAVE` and
        // `AXON_TEE_MEASUREMENT` through `with_host(|h| h.env_var(..))`, so
        // neither matched the scan, neither had a registry row, and neither
        // appeared in `AXON_REFERENCE.md` — while this test reported full
        // coverage in both directions. An attestation-category signal that
        // decides whether `tee_in_enclave()` returns true was invisible to the
        // tool whose whole job is enumerating controls.
        //
        // Reading via the seam is the BETTER choice, not a mistake: those
        // reads are recorded and replayed, unlike every `std::env::var` read.
        // The scan had simply never been taught the shape. Measured when
        // added: exactly three new names, no false positives from prose.
        for pat in ["env::var(\"", "env::var_os(\"", ".env_var(\""] {
            let mut rest = src;
            while let Some(i) = rest.find(pat) {
                rest = &rest[i + pat.len()..];
                if let Some(end) = rest.find('"') {
                    let name = &rest[..end];
                    if name.starts_with("AXON_") {
                        found.insert(name.to_string());
                    }
                }
            }
        }
        // Shape 2: a const bound to the literal, then read through its name.
        // `replay.rs` does this for AXON_RECORD/AXON_REPLAY, and a rule that
        // flagged those correct sites would be worse than the loose one.
        for line in src.lines() {
            if line.contains(": &str = \"AXON_") || line.contains(": &'static str = \"AXON_") {
                if let Some(i) = line.find("\"AXON_") {
                    let r = &line[i + 1..];
                    if let Some(end) = r.find('"') {
                        found.insert(r[..end].to_string());
                    }
                }
            }
        }
        found
    }

    #[test]
    fn every_env_var_read_by_shipped_code_is_in_the_registry() {
        let src = shipped_source();
        // Guard the guard: an empty scan would satisfy "nothing missing".
        assert!(
            src.len() > 500_000,
            "source scan produced only {} bytes — the guard would pass vacuously",
            src.len()
        );
        let read = vars_read(&src);
        assert!(read.len() > 30, "expected many vars, found {}", read.len());

        let registered: HashSet<&str> = ALL_ENV_VARS.iter().map(|(n, _)| *n).collect();
        let mut missing: Vec<&String> = read
            .iter()
            .filter(|v| !registered.contains(v.as_str()))
            .collect();
        missing.sort();
        assert!(
            missing.is_empty(),
            "these AXON_* vars are read but have no registry row: {missing:?}\n\
             Add `(\"NAME\", \"what it does\"),` to ALL_ENV_VARS."
        );
    }

    #[test]
    fn the_registry_lists_no_variable_nothing_reads() {
        // The reverse direction. A documented var that no code reads is the
        // defect that shipped twice already: AXON_ALLOWED_EFFECTS and
        // AXON_BUDGET_TOKENS were both described as enforced while being read
        // by nothing, and only a behavioural diff caught it.
        let src = shipped_source();
        assert!(src.len() > 500_000, "source scan failed — guard is vacuous");
        let mut phantom: Vec<&str> = ALL_ENV_VARS
            .iter()
            .map(|(n, _)| *n)
            .filter(|n| !src.contains(*n))
            .collect();
        phantom.sort();
        assert!(
            phantom.is_empty(),
            "the registry documents vars no shipped code reads: {phantom:?}"
        );
    }

    #[test]
    fn the_registry_is_unique_and_described() {
        let mut seen = HashSet::new();
        for (name, desc) in ALL_ENV_VARS {
            assert!(seen.insert(*name), "duplicate registry row: {name}");
            assert!(name.starts_with("AXON_"), "not an Axon var: {name}");
            assert!(
                desc.len() > 15,
                "{name}'s description is too thin to be useful: {desc:?}"
            );
        }
    }
}
