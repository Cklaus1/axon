//! Output / driver methods on `Codegen<'ctx>` plus the `TestResult` type.
//!
//! Phase 2.6 of the §7.5 module split: extracts the user-facing entry
//! points that finalise compilation (write IR, compile to an object or a
//! binary) and the JIT test runner.
//!
//! All Codegen methods declared `pub` because they are part of the
//! external API consumed by `lib.rs` and `main.rs`.  TestResult is also
//! `pub` and re-exported by `super::mod` for backwards compatibility
//! with `axon_core::codegen::TestResult` paths.

use std::path::Path;

use inkwell::values::BasicValue;
use inkwell::OptimizationLevel;

use super::link::{link_hosted_object, HostedObject, OptLevel};

// Public test-result type used by `run_tests` callers.
#[derive(Debug)]
pub struct TestResult {
    pub name: String,
    pub passed: bool,
    pub duration_ms: u64,
    pub error: Option<String>,
}

impl<'ctx> super::Codegen<'ctx> {
    // ── Output ────────────────────────────────────────────────────────────────

    /// Write the LLVM IR text representation to `path` (usually `*.ll`).
    pub fn write_ir(&self, path: &str) -> Result<(), String> {
        self.ir
            .module
            .print_to_file(Path::new(path))
            .map_err(|e| e.to_string())
    }

    /// Compile the module to a native binary at `output_path`.
    ///
    /// Convenience wrapper around `compile_to_binary_target` with
    /// `target_triple = None`.
    pub fn compile_to_binary(&self, output_path: &str, opt: OptLevel) -> Result<(), String> {
        self.compile_to_binary_target(output_path, opt, None)
    }

    /// Dead-function elimination (R7 + general hygiene): `declare_builtins`
    /// emits ~119 builtin helper functions (to_str, parse_int, temporal_new,
    /// the str ops, …) with bodies, UNCONDITIONALLY — so even a trivial program
    /// drags every one, and every `__axon_*` runtime extern they call. On wasm32
    /// the unused str/array helpers carry the i64-pointer ABI that clashes with
    /// wasm's i32 libc (a `function signature mismatch` at link). This deletes
    /// every function with a body and ZERO uses, to a fixpoint — `main` and any
    /// address-taken function (a vtable thunk, a lambda, an `@[adaptive]` fn in
    /// the registry — all of which have a `use`) are KEPT. So a pure-integer
    /// program emerges with NO `__axon_*` imports at all. Precise + safe: only a
    /// genuinely-unreferenced definition is removed; an extern declaration with
    /// no callers is dropped too once its callers are gone.
    ///
    /// Returns the number of functions deleted (for logging/tests).
    pub fn prune_dead_functions(&self) -> usize {
        let mut total = 0;
        loop {
            // Collect deletable functions this round: a DEFINITION (has a body)
            // that is not `main` and has no uses. We snapshot first because
            // deleting mutates the module's function list.
            let mut to_delete = Vec::new();
            let mut f = self.ir.module.get_first_function();
            while let Some(func) = f {
                let next = func.get_next_function();
                let name = func.get_name().to_string_lossy().to_string();
                let has_body = func.count_basic_blocks() > 0;
                let used = func.as_global_value().get_first_use().is_some();
                if has_body && !used && name != "main" {
                    to_delete.push(func);
                }
                f = next;
            }
            if to_delete.is_empty() {
                break;
            }
            for func in to_delete {
                // Deleting a definition drops its instructions (and thus the uses
                // of any extern it called), enabling the next round to prune those.
                unsafe {
                    func.delete();
                }
                total += 1;
            }
        }
        total
    }

    /// Compile the module to a binary for an optional target triple: the
    /// hosted object ([`Self::compile_to_hosted_object`]) linked with the
    /// system linker (or cross-linker from `~/.config/axon/cross.toml`).
    pub fn compile_to_binary_target(
        &self,
        output_path: &str,
        opt: OptLevel,
        target_triple: Option<&str>,
    ) -> Result<(), String> {
        let obj = self.compile_to_hosted_object(opt, target_triple)?;
        link_hosted_object(&obj, output_path, opt, target_triple)
    }

    /// Compile the module to the hosted program object a binary links,
    /// in memory, without linking. This is what the build cache stores
    /// (AX-34): everything up to and including the backend.
    ///
    /// Steps:
    /// 1. Prune the uncalled AI wrappers (below).
    /// 2. Verify the LLVM IR.
    /// 3. Initialize the appropriate LLVM backend (native or all targets for cross)
    ///    and create the `TargetMachine`.
    /// 4. Internalise program functions, run the `opt` IR pipeline and emit
    ///    the object.
    pub fn compile_to_hosted_object(
        &self,
        opt: OptLevel,
        target_triple: Option<&str>,
    ) -> Result<HostedObject, String> {
        // Dead builtin helpers are dropped by `globaldce` once
        // `link::emit_hosted_object_bytes` has internalised them, at every
        // level including `O0` (AX-37). The uncalled AI wrappers are also
        // deleted up front, so the module `link::Runtime` inspects is AI-free
        // whatever pipeline runs: a program that makes no AI call links the
        // AI-free runtime (AX-11).
        crate::time_passes::time("ir_opt", || {
            super::link::prune_unreachable_ai_callers(&self.ir.module)
        });
        self.verify_ir()?;
        super::link::emit_hosted_object_bytes(&self.ir.module, opt, target_triple)
    }

    /// #303: compile one CGU module to its object, in memory. `keep` is the set
    /// of emitted names this CGU owns; they stay External (and are never pruned)
    /// so other CGUs can call them.
    pub fn compile_to_cgu_object(
        &self,
        opt: OptLevel,
        target_triple: Option<&str>,
        keep: &std::collections::HashSet<String>,
    ) -> Result<HostedObject, String> {
        crate::time_passes::time("ir_opt", || {
            super::link::prune_unreachable_ai_callers_keep(&self.ir.module, Some(keep))
        });
        self.verify_ir()?;
        super::link::emit_cgu_object_bytes(&self.ir.module, opt, target_triple, keep)
    }

    /// AX-23: compile the hosted program to its relocatable object file at
    /// `output_path` WITHOUT linking (`axon build --emit-obj`). The object is
    /// the one `compile_to_binary_target` would link against axon-rt: the
    /// uncalled AI wrappers are pruned the same way, so an object from a
    /// program that makes no AI call references no `__axon_ai_*` symbol and
    /// links against `libaxon_rt.a` (AX-37).
    pub fn compile_to_object(
        &self,
        output_path: &str,
        opt: OptLevel,
        target_triple: Option<&str>,
    ) -> Result<(), String> {
        crate::time_passes::time("ir_opt", || {
            super::link::prune_unreachable_ai_callers(&self.ir.module)
        });
        self.verify_ir()?;
        super::link::emit_hosted_object(&self.ir.module, output_path, opt, target_triple)
    }

    /// R14: Compile to a loadable shared library (`.so`) for the given triple.
    ///
    /// Used by `--host mobile` to produce the Android `jniLibs/<abi>/lib*.so`
    /// the generated Kotlin wrapper loads via `System.loadLibrary`. The Axon
    /// `main`/entry symbols are exported; the run loop lives in the wrapper's
    /// `AxonRuntime` bridge (R14 §4). Currently wired for the Android triples.
    pub fn compile_to_shared_lib(
        &self,
        output_path: &str,
        opt: OptLevel,
        target_triple: Option<&str>,
    ) -> Result<(), String> {
        self.verify_ir()?;
        super::link::emit_shared_lib(&self.ir.module, output_path, opt, target_triple)
    }

    /// R14 (mobile): emit a relocatable object file for a device `triple` WITHOUT
    /// linking. LLVM cross-emits the AArch64/x86_64 object even on Linux; the link
    /// into `.a`/`.xcframework` (iOS, macOS-only) or `.so` (Android, NDK) is the
    /// platform toolchain's job (spec §4 / §12 Q4).
    pub fn compile_to_object_for_triple(
        &self,
        output_path: &str,
        opt: OptLevel,
        triple: &str,
    ) -> Result<(), String> {
        self.verify_ir()?;
        super::link::emit_object_for_triple(&self.ir.module, output_path, opt, triple)
    }

    /// R17: Compile to a freestanding (bare-metal) ELF binary.
    ///
    /// Uses a static/kernel code model, omits axon-rt/libc, and sets the ELF
    /// entry symbol to the `@[entry]`-annotated function.
    /// Compile to a freestanding object file only (no linking).
    /// Used with `axon build --freestanding --emit-obj` so the caller can link
    /// a boot stub alongside the kernel object.
    pub fn compile_to_freestanding_obj(
        &self,
        output_path: &str,
        opt: OptLevel,
        target_triple: Option<&str>,
        entry_fn: Option<&str>,
    ) -> Result<(), String> {
        crate::time_passes::time("ir_opt", || {
            self.prune_dead_functions_keep(
                &["main", "on_panic", "__axon_kernel_panic"]
                    .iter()
                    .copied()
                    .chain(entry_fn)
                    .collect::<Vec<_>>(),
            )
        });
        self.verify_ir()?;
        super::link::emit_freestanding_obj(&self.ir.module, output_path, opt, target_triple)
    }

    pub fn compile_to_freestanding_binary(
        &self,
        output_path: &str,
        opt: OptLevel,
        target_triple: Option<&str>,
        entry_fn: Option<&str>,
        linker_script: Option<&str>,
    ) -> Result<(), String> {
        // Prune unused builtins (println, assert, str ops, ...) before linking.
        // For freestanding we preserve the @[entry] fn and any @[panic_handler]
        // fn in addition to `main` (which won't exist in a kernel image).
        crate::time_passes::time("ir_opt", || {
            self.prune_dead_functions_keep(
                &["main", "on_panic", "__axon_kernel_panic"]
                    .iter()
                    .copied()
                    .chain(entry_fn)
                    .collect::<Vec<_>>(),
            )
        });
        self.verify_ir()?;
        super::link::emit_freestanding_binary(
            &self.ir.module,
            output_path,
            opt,
            target_triple,
            entry_fn,
            linker_script,
        )
    }

    /// Verify the emitted module before handing it to LLVM (the `ir_verify`
    /// phase of `--time-passes`, AX-36).
    fn verify_ir(&self) -> Result<(), String> {
        crate::time_passes::time("ir_verify", || self.ir.module.verify())
            .map_err(|e| format!("IR verification failed: {}", e.to_string()))
    }

    /// Like `prune_dead_functions` but preserves a set of named roots.
    fn prune_dead_functions_keep(&self, keep: &[&str]) -> usize {
        let mut total = 0;
        loop {
            let mut to_delete = Vec::new();
            let mut f = self.ir.module.get_first_function();
            while let Some(func) = f {
                let next = func.get_next_function();
                let name = func.get_name().to_string_lossy().to_string();
                let has_body = func.count_basic_blocks() > 0;
                let used = func.as_global_value().get_first_use().is_some();
                if has_body && !used && !keep.contains(&name.as_str()) {
                    to_delete.push(func);
                }
                f = next;
            }
            if to_delete.is_empty() {
                break;
            }
            for func in to_delete {
                unsafe {
                    func.delete();
                }
                total += 1;
            }
        }
        total
    }

    /// R17 Slice 2/3: serialize the compiled LLVM IR as human-readable text
    /// (the `.ll` form). Used by `axon build --emit-llvm` for golden-IR tests
    /// of atomic memory orders and `@[repr(C)]`/`@[packed]`/`@[align]` layout.
    pub fn emit_llvm_ir(&self) -> String {
        self.ir.module.print_to_string().to_string()
    }

    /// `axon build --emit-llvm`: the IR text after the optimisation this build
    /// would apply before code generation (see `link::optimize_for_ir_dump`).
    /// At `O0` this is `emit_llvm_ir`.
    pub fn emit_optimized_llvm_ir(
        &self,
        opt: OptLevel,
        target_triple: Option<&str>,
        freestanding: bool,
        shared: bool,
    ) -> Result<String, String> {
        self.verify_ir()?;
        super::link::optimize_for_ir_dump(
            &self.ir.module,
            opt,
            target_triple,
            freestanding,
            shared,
        )?;
        Ok(crate::time_passes::time("emit_ir", || self.emit_llvm_ir()))
    }

    /// R7 Slice B (AOT wasm, object half): verify the IR and emit a WebAssembly
    /// **object** at `output_path` via the inkwell `wasm32` backend (no link).
    /// The runnable-`.wasm` link needs a wasm sysroot + `wasm-ld` (the deferred
    /// remaining gap); this is the verifiable IR→wasm codegen step.
    pub fn compile_to_wasm_object(
        &self,
        output_path: &str,
        opt: OptLevel,
        target_triple: &str,
    ) -> Result<(), String> {
        // Prune unused builtin helpers FIRST (R7): drops the unused str/array
        // helpers and their i64-ABI `__axon_*` imports, so a pure-integer
        // program emits a wasm object with no clashing externs.
        let _pruned = self.prune_dead_functions();
        self.ir
            .module
            .verify()
            .map_err(|e| format!("IR verification failed: {}", e.to_string()))?;
        super::link::emit_wasm_object(&self.ir.module, output_path, opt, target_triple)
    }

    // ── Test runner ───────────────────────────────────────────────────────

    /// Run functions tagged `@[test]` via the LLVM JIT and report results.
    ///
    /// One JIT execution engine is created for the entire module and reused
    /// across all tests. Test functions have Axon signature `fn()` (void);
    /// they pass if they return normally. If `assert(false)` fires it calls
    /// `exit(101)` (the runtime-panic code), terminating the process — Phase 1
    /// limitation.
    pub fn run_tests(&self, fns: &[String]) -> Vec<TestResult> {
        // Verify the module before running tests.
        if let Err(e) = self.ir.module.verify() {
            return fns
                .iter()
                .map(|name| TestResult {
                    name: name.clone(),
                    passed: false,
                    duration_ms: 0,
                    error: Some(format!("IR verification failed: {}", e.to_string())),
                })
                .collect();
        }

        // Create a single JIT engine for the whole module.
        let ee = match self
            .ir
            .module
            .create_jit_execution_engine(OptimizationLevel::Default)
        {
            Ok(e) => e,
            Err(e) => {
                return fns
                    .iter()
                    .map(|name| TestResult {
                        name: name.clone(),
                        passed: false,
                        duration_ms: 0,
                        error: Some(format!("JIT init: {e}")),
                    })
                    .collect();
            }
        };

        fns.iter()
            .map(|name| {
                let start = std::time::Instant::now();

                type VoidFn = unsafe extern "C" fn();
                let result: Result<(), String> = unsafe {
                    ee.get_function::<VoidFn>(name)
                        .map_err(|e| format!("JIT lookup '{name}': {e}"))
                        .map(|f| f.call())
                };

                let duration_ms = start.elapsed().as_millis() as u64;
                match result {
                    Ok(()) => TestResult {
                        name: name.clone(),
                        passed: true,
                        duration_ms,
                        error: None,
                    },
                    Err(e) => TestResult {
                        name: name.clone(),
                        passed: false,
                        duration_ms,
                        error: Some(e),
                    },
                }
            })
            .collect()
    }
}
