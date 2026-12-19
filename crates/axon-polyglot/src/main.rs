use std::fs;
use std::path::PathBuf;

use clap::{Parser, Subcommand};

use axon_meta_exec::policy::MetaExecutionPolicy;
use axon_polyglot::{
    compile_c_program, compile_module_to_ptx, compile_module_to_rdna35, compile_module_to_x86_64,
    compile_python_program, compile_rust_workspace, compile_typescript_program,
    discover_c_project_in_dir, emit_direct_ptx, emit_llvm_ir, find_workspace_root, gc_cache,
    inspect_cache, optimize_crate_function_inplace_with_extra, optimize_tier3c1_auto,
    parse_c_to_poly_module, probe_kfd_gpus, resolve_cargo_manifest, verify_ptx_with_ptxas,
    write_static_elf64, BuildUnitSpec, FullProgramOptions, LtoConfig, LtoMode, LtoPipeline,
    MetaBuildDriver, MetaBuildGraph, MetaExecStep, PolyModule, PolyglotError, SourceUnit,
};

#[derive(Parser, Debug)]
#[command(
    name = "axon-polyglot",
    version,
    about = "Zero-FFI Polyglot Meta-Compiler & Cross-Language LTO Engine (Python + TypeScript + C + Rust -> Unified Native .so)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Compile and full-LTO link a mix of .py, .ts, .c, .rs, and .json IR files into ONE native .so
    Compile {
        /// Input source files (.py, .ts, .c, .rs, .json)
        #[arg(required = true)]
        inputs: Vec<PathBuf>,

        /// Output shared library path (.so)
        #[arg(short, long, default_value = "libpolyglot.so")]
        output: PathBuf,

        /// Optimization level (0-3)
        #[arg(short = 'O', long, default_value_t = 3)]
        opt_level: u8,

        /// Optional path to write merged Polyglot IR JSON
        #[arg(long)]
        emit_ir: Option<PathBuf>,

        /// Optional path to write emitted LLVM 21 IR (.ll)
        #[arg(long)]
        emit_ll: Option<PathBuf>,

        /// Working directory for intermediate bitcode files
        #[arg(long)]
        work_dir: Option<PathBuf>,
    },

    /// Parse .py / .ts files into unified Axon Polyglot IR JSON
    EmitIr {
        #[arg(required = true)]
        inputs: Vec<PathBuf>,

        #[arg(short, long)]
        output: Option<PathBuf>,
    },

    /// Emit LLVM 21 IR (.ll) from .py / .ts / .json files
    EmitLl {
        #[arg(required = true)]
        inputs: Vec<PathBuf>,

        #[arg(short, long)]
        output: Option<PathBuf>,
    },

    /// Unified one-command Cargo-free meta-build: runs compile-time `forge.meta.execute` scripts,
    /// lowers SemanticModule IR + generated code, and links Rust/Python/TS/C into a `.so` or native `--bin`
    /// with content-addressed caching and zero Cargo scaffolding.
    Build {
        /// Input source files (.rs, .py, .ts, .c, .json)
        #[arg(required = true)]
        inputs: Vec<PathBuf>,

        /// Optional compile-time meta-program script(s) (.meta / .forge / .json AST) executed via `forge.meta.execute`
        #[arg(long = "meta")]
        meta_programs: Vec<PathBuf>,

        /// Compile-time phase for `--meta` scripts (graph | typed | semantic_ir | verify)
        #[arg(long, default_value = "semantic_ir")]
        phase: String,

        /// Optional TOML/JSON capability manifest for `--meta` execution (defaults to safe deny-all)
        #[arg(long)]
        policy: Option<PathBuf>,

        /// Workspace root for `--meta` capability sandboxing
        #[arg(long, default_value = ".")]
        workspace: PathBuf,

        /// Emit a standalone native Linux ELF executable instead of a shared `.so`
        #[arg(long)]
        bin: bool,

        /// Include Tier-3C-4 bounded `AxonDynVal` dynamic runtime (DynList/DynDict)
        #[arg(long)]
        dyn_runtime: bool,

        /// Output path for the built `.so` or standalone executable
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Content-addressed build cache directory
        #[arg(long)]
        cache_dir: Option<PathBuf>,

        /// Optimization level (0-3)
        #[arg(short = 'O', long, default_value_t = 3)]
        opt_level: u8,

        /// Build portable x86-64 binary (disables default `-march=native` / AVX2+FMA+AVX-512)
        #[arg(long)]
        portable: bool,

        /// Optional LLVM PGO `.profdata` profile for profile-guided optimization
        #[arg(long)]
        pgo_profile: Option<PathBuf>,

        /// LTO mode: `full` (peak release speed, default) or `thin` (parallel fast dev link)
        #[arg(long, default_value = "full")]
        lto: String,

        /// One-command 2-step PGO: build instrumented -> run workload cmd (`{bin}` or `$AXON_PGO_BIN`) -> merge -> rebuild
        #[arg(long)]
        pgo_auto: Option<String>,

        /// Explicit Rust external crate mapping (`NAME=PATH_TO_RLIB`) for Cargo-free dependency linking
        #[arg(long = "extern", value_name = "NAME=PATH")]
        rust_externs: Vec<String>,

        /// Shared prebuilt `.rlib` pool directory for automatic Cargo-free Rust crate resolution
        #[arg(long = "rlib-dir", value_name = "DIR")]
        rlib_dirs: Vec<PathBuf>,

        /// `#2` Enable `axon-superopt` lockfile replay (`WrongAcc == 0` verified winners)
        #[arg(long)]
        superopt: bool,

        /// Override `superopt.lock.json` path (default `/var/lib/axon-forge/telemetry/superopt.lock.json`)
        #[arg(long)]
        lockfile: Option<PathBuf>,

        /// Emit uncached C kernels as Signal #6 superopt tickets to this JSONL path
        #[arg(long)]
        emit_tickets: Option<PathBuf>,

        /// Print full JSON build + meta-exec attestation receipt
        #[arg(long)]
        json: bool,

        /// Cargo package name when compiling a Rust Cargo workspace/project (`Cargo.toml` or dir)
        #[arg(short = 'p', long = "package", value_name = "PKG")]
        package: Option<String>,

        /// Binary target name when compiling a Rust Cargo workspace with multiple `[[bin]]` targets
        #[arg(long = "bin-name", value_name = "BIN")]
        bin_name: Option<String>,

        /// Extra C header include search directory (`-I <DIR>`)
        #[arg(short = 'I', long = "include", value_name = "DIR")]
        include_dirs: Vec<PathBuf>,

        /// Extra library to link for C/polyglot binaries (`-l <LIB>`)
        #[arg(short = 'l', long = "link-lib", value_name = "LIB")]
        link_libs: Vec<String>,

        /// Extra raw compiler/linker flag for C compilation (e.g. `--c-flag=-DFOO=1`)
        #[arg(long = "c-flag", value_name = "FLAG")]
        c_flags: Vec<String>,
    },

    /// `#3` Run live Tier-3C-1 RAII Rust superoptimization (`&[f32] -> Vec<f32>`) with `WrongAcc == 0` + ABBA
    Tier3c1Superopt {
        /// Path to Rust source file containing the target function
        input: PathBuf,

        /// Target function name inside the Rust file
        #[arg(long)]
        fn_name: String,

        /// Minimum ABBA speedup ratio for promotion
        #[arg(long, default_value_t = 1.15)]
        min_speedup: f64,

        /// Number of deterministic differential fuzz cases
        #[arg(long, default_value_t = 64)]
        fuzz_cases: usize,

        /// Number of interleaved ABBA rounds
        #[arg(long, default_value_t = 8)]
        abba_rounds: usize,
    },

    /// Whole-crate in-place Rust superoptimization (`&self` / crate-type methods) in an isolated overlay
    CrateSuperopt {
        /// Cargo package name (`-p <crate_name>`)
        #[arg(long = "crate")]
        crate_name: String,

        /// Path to the Rust `.rs` source file inside the crate
        #[arg(long)]
        file: PathBuf,

        /// Target function/method name inside `--file`
        #[arg(long)]
        fn_name: String,

        /// Path to file containing the exact verbatim baseline function source code
        #[arg(long)]
        baseline_file: PathBuf,

        /// Optional workspace root override (auto-detected from `--file` if omitted)
        #[arg(long)]
        workspace: Option<PathBuf>,

        /// Minimum ABBA speedup ratio required for promotion
        #[arg(long, default_value_t = 1.15)]
        min_speedup: f64,

        /// Number of interleaved ABBA native timing rounds
        #[arg(long, default_value_t = 5)]
        abba_rounds: usize,

        /// Optional JSON file of extra/LLM candidate rewrites: `[{"strategy": "...", "source": "..."}]`
        #[arg(long)]
        extra_candidates: Option<PathBuf>,
    },

    /// `#6` Compile `@gpu_kernel` Python / TS / PolyIR directly to NVIDIA SM120 PTX assembly (`nvptx64`)
    EmitPtx {
        /// Input source files (.py, .ts, .json)
        #[arg(required = true)]
        inputs: Vec<PathBuf>,

        /// Target NVIDIA SM architecture (default `sm_120`, auto-fallback to `sm_89`)
        #[arg(long, default_value = "sm_120")]
        sm: String,

        /// Optional path to write PTX assembly (prints to stdout if omitted)
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Run pure-CPU static PTX / `ptxas -v` verification and print resource stats JSON
        #[arg(long)]
        verify_ptx: bool,
    },

    /// Inspect or garbage-collect `axon-polyglot` content-addressed build caches (`stats` or `gc`)
    Cache {
        /// Action: `stats` (report cache usage) or `gc` (evict oldest entries above `--max-mb`)
        #[arg(default_value = "stats")]
        action: String,

        /// Cache directory to inspect/prune (default: `$TMPDIR/axon_polyglot_meta_cache`)
        #[arg(long)]
        cache_dir: Option<PathBuf>,

        /// Maximum cache size in MiB when running `gc` (default: 512)
        #[arg(long, default_value_t = 512)]
        max_mb: u64,
    },

    /// Inspect an existing compiled .so for exported symbols and cross-language LTO inlining
    Inspect {
        so_path: PathBuf,
    },

    /// Zero-Legacy AI Compiler: compile .py / .ts / .c / .json directly to a static x86_64 ELF64
    /// binary with ZERO LLVM, ZERO clang, ZERO lld, ZERO glibc, and ZERO python3/bun subprocesses
    ZeroBuild {
        /// Input source files (.py, .ts, .c, .json)
        #[arg(required = true)]
        inputs: Vec<PathBuf>,

        /// Output static ELF64 executable path
        #[arg(short, long)]
        output: PathBuf,

        /// Entry function name (defaults to `main`)
        #[arg(long, default_value = "main")]
        entry: String,

        /// Print the integer return value to stdout via raw Linux SYS_write (zero libc)
        #[arg(long)]
        print_i64: bool,
    },

    /// Zero-Legacy Direct PTX: compile .py / .ts / .c / .json straight to NVIDIA PTX 8.7 (`sm_120`)
    /// with ZERO LLVM and ZERO `llc`
    ZeroPtx {
        /// Input source files (.py, .ts, .c, .json)
        #[arg(required = true)]
        inputs: Vec<PathBuf>,

        /// Target SM architecture (default: sm_120 Blackwell)
        #[arg(long, default_value = "sm_120")]
        sm: String,

        /// Optional output .ptx file path (prints to stdout if omitted)
        #[arg(short, long)]
        output: Option<PathBuf>,
    },

    /// Zero-Legacy AMD RDNA 3.5 (`gfx1151` / Evo Strix Halo): compile .py / .ts / .c / .json straight
    /// to bare-metal `gfx1151` machine words + 64-byte `amdhsa` Kernel Descriptor + ELF64 `.hsaco`
    /// with ZERO LLVM, ZERO ROCm, ZERO HIP, and ZERO Vulkan
    ZeroRdna35 {
        /// Input source files (.py, .ts, .c, .json)
        #[arg(required = true)]
        inputs: Vec<PathBuf>,

        /// Optional output `.hsaco` ELF64 object path (writes first kernel)
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Optional raw `[64B KernelDescriptor | gfx1151 code]` blob path for direct `/dev/kfd` AQL load
        #[arg(long)]
        out_kfd_blob: Option<PathBuf>,
    },

    /// Zero-Legacy AMD RDNA 3.5 (`gfx1151` / Evo Strix Halo) Matrix Kernel Emitter: emit bare-metal
    /// `v_dot2_f32_bf16` BF16 GEMV + `v_wmma_f32_16x16x16_bf16` Matrix-Core GEMM `.kfd` and `.hsaco`
    /// blobs with ZERO LLVM, ZERO ROCm, ZERO HIP, and ZERO Vulkan
    ZeroRdna35Matrix {
        /// Output directory for `qwen4_bf16_gemv.{kfd,hsaco}` and `qwen4_bf16_wmma.{kfd,hsaco}`
        #[arg(long)]
        out_dir: PathBuf,
    },

    /// Zero-Legacy x86_64 JIT Code Dump: compile .py / .ts / .c / .json directly to raw x86_64
    /// machine code bytes + symbol offsets JSON (ZERO LLVM, ZERO clang, ZERO lld) for in-process
    /// AVX2/FMA benchmarking harnesses such as MetalBench
    ZeroJitDump {
        /// Input source files (.py, .ts, .c, .json)
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
    },

    /// Pure-Rust mainline Linux `/dev/kfd` & topology probe (ZERO ROCm/HIP/Vulkan)
    KfdProbe,

    /// Zero-ROCm live `/dev/kfd` AQL queue + RDNA 3.5 `evo_daxpy` micro-benchmark (Evo / Strix Halo)
    KfdBench {
        /// Vector length N for `y[i] = a * x[i] + y[i]`
        #[arg(long, default_value_t = 4096)]
        n: usize,

        /// Number of warm AQL dispatch iterations after 1 cold dispatch
        #[arg(long, default_value_t = 10)]
        iters: usize,

        /// Per-dispatch completion timeout in milliseconds
        #[arg(long, default_value_t = 500)]
        timeout_ms: u64,
    },
}

fn main() {
    let cli = Cli::parse();
    if let Err(err) = run(cli) {
        eprintln!("axon-polyglot error: {err}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> axon_polyglot::Result<()> {
    match cli.command {
        Commands::Compile {
            inputs,
            output,
            opt_level,
            emit_ir,
            emit_ll,
            work_dir,
        } => {
            let mut units = Vec::with_capacity(inputs.len());
            for p in &inputs {
                units.push(SourceUnit::from_file(p)?);
            }
            let dir = work_dir.unwrap_or_else(|| {
                std::env::temp_dir().join(format!("axon_polyglot_{}", std::process::id()))
            });
            let mut cfg = LtoConfig::default();
            cfg.opt_level = opt_level;
            for p in &inputs {
                if p.extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("c")).unwrap_or(false) {
                    if let Some(parent) = p.parent() {
                        let inc = if parent.as_os_str().is_empty() { PathBuf::from(".") } else { parent.to_path_buf() };
                        if !cfg.c_include_dirs.contains(&inc) {
                            cfg.c_include_dirs.push(inc);
                        }
                    }
                }
            }
            let pipeline = LtoPipeline::new(cfg);
            let artifact = pipeline.compile_and_link(&units, &dir, &output)?;

            if let Some(ir_path) = emit_ir {
                fs::write(ir_path, artifact.merged_ir.to_json_pretty()?)?;
            }
            if let Some(ll_path) = emit_ll {
                fs::write(ll_path, &artifact.emitted_llvm_ir)?;
            }

            println!(
                "Compiled {} unit(s) -> {}",
                units.len(),
                artifact.so_path.display()
            );
            println!(
                "Exported symbols ({}): {:?}",
                artifact.inline_report.exported_text_symbols.len(),
                artifact.inline_report.exported_text_symbols
            );
            for (func, calls) in &artifact.inline_report.remaining_calls {
                if artifact.inline_report.exported_text_symbols.contains(func) {
                    let insns = artifact
                        .inline_report
                        .instruction_counts
                        .get(func)
                        .copied()
                        .unwrap_or(0);
                    println!(
                        "  fn {func}: {insns} x86_64 insns, remaining calls = {calls:?}"
                    );
                }
            }
        }
        Commands::EmitIr { inputs, output } => {
            let mut merged = PolyModule::new("axon_polyglot");
            for p in &inputs {
                match SourceUnit::from_file(p)? {
                    SourceUnit::Python { name, source } => {
                        merged.merge(axon_polyglot::parse_python(&name, &source)?);
                    }
                    SourceUnit::TypeScript { name, source } => {
                        merged.merge(axon_polyglot::parse_typescript(&name, &source)?);
                    }
                    SourceUnit::Axon { name, source } => {
                        merged.merge(axon_polyglot::parse_axon_to_poly_module(&name, &source)?);
                    }
                    SourceUnit::PolyIr(m) => merged.merge(m),
                    SourceUnit::C { source, .. } | SourceUnit::Cpp { source, .. } => {
                        if let Ok(sigs) = axon_polyglot::parse_c_signatures(&source) {
                            for s in sigs {
                                merged.add_extern(s);
                            }
                        }
                    }
                    SourceUnit::Rust { source, .. } => {
                        for s in axon_polyglot::parse_rust_signatures(&source)? {
                            merged.add_extern(s);
                        }
                    }
                }
            }
            let json = merged.to_json_pretty()?;
            if let Some(out) = output {
                fs::write(out, json)?;
            } else {
                println!("{json}");
            }
        }
        Commands::EmitLl { inputs, output } => {
            let mut merged = PolyModule::new("axon_polyglot");
            for p in &inputs {
                match SourceUnit::from_file(p)? {
                    SourceUnit::Python { name, source } => {
                        merged.merge(axon_polyglot::parse_python(&name, &source)?);
                    }
                    SourceUnit::TypeScript { name, source } => {
                        merged.merge(axon_polyglot::parse_typescript(&name, &source)?);
                    }
                    SourceUnit::Axon { name, source } => {
                        merged.merge(axon_polyglot::parse_axon_to_poly_module(&name, &source)?);
                    }
                    SourceUnit::PolyIr(m) => merged.merge(m),
                    SourceUnit::C { source, .. } | SourceUnit::Cpp { source, .. } => {
                        if let Ok(sigs) = axon_polyglot::parse_c_signatures(&source) {
                            for s in sigs {
                                merged.add_extern(s);
                            }
                        }
                    }
                    SourceUnit::Rust { source, .. } => {
                        for s in axon_polyglot::parse_rust_signatures(&source)? {
                            merged.add_extern(s);
                        }
                    }
                }
            }
            merged.prune_defined_externs();
            let ll = emit_llvm_ir(&merged)?;
            if let Some(out) = output {
                fs::write(out, ll)?;
            } else {
                println!("{ll}");
            }
        }
        Commands::Build {
            inputs,
            meta_programs,
            phase,
            policy,
            workspace,
            bin,
            dyn_runtime,
            output,
            cache_dir,
            opt_level,
            portable,
            pgo_profile,
            lto,
            pgo_auto,
            rust_externs,
            rlib_dirs,
            superopt,
            lockfile,
            emit_tickets,
            json,
            package,
            bin_name,
            include_dirs,
            link_libs,
            c_flags,
        } => {
            let parsed_lto_mode = match lto.to_ascii_lowercase().as_str() {
                "thin" => LtoMode::Thin,
                "full" => LtoMode::Full,
                "none" => LtoMode::None,
                other => {
                    return Err(PolyglotError::LinkError(format!(
                        "unsupported --lto mode '{other}' (expected 'full', 'thin', or 'none')"
                    )));
                }
            };
            let cdir = cache_dir
                .unwrap_or_else(|| std::env::temp_dir().join("axon_polyglot_meta_cache"));

            // 1. Full Rust Cargo project/workspace dispatch (`Cargo.toml` or dir containing `Cargo.toml`)
            if inputs.len() == 1 && resolve_cargo_manifest(&inputs[0]).is_some() {
                let full_opts = FullProgramOptions {
                    opt_level,
                    lto_mode: parsed_lto_mode,
                    march_native: !portable,
                    package,
                    bin_name,
                    pgo_auto,
                    cache_dir: cdir,
                    c_include_dirs: include_dirs,
                    c_link_libs: link_libs,
                    c_extra_flags: c_flags,
                };
                let rec = compile_rust_workspace(&inputs[0], output.as_deref(), &full_opts)?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&rec)?);
                } else {
                    println!(
                        "Built {} ({}) -> {} [lang={}, profile={}, lto={}, native={}, bytes={}, wall={:.2}ms]",
                        rec.bin_name.as_deref().unwrap_or("app"),
                        rec.mode,
                        rec.output_path.display(),
                        rec.language,
                        rec.profile.as_deref().unwrap_or("default"),
                        rec.lto_mode,
                        rec.march_native,
                        rec.artifact_bytes,
                        rec.wall_ms
                    );
                }
                return Ok(());
            }

            // 2. Full standalone Python 3 program dispatch (`--bin` with a single `.py` input & no mixed units)
            if bin
                && inputs.len() == 1
                && meta_programs.is_empty()
                && !dyn_runtime
                && inputs[0]
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.eq_ignore_ascii_case("py"))
                    .unwrap_or(false)
            {
                let full_opts = FullProgramOptions {
                    opt_level,
                    lto_mode: parsed_lto_mode,
                    march_native: !portable,
                    package,
                    bin_name,
                    pgo_auto,
                    cache_dir: cdir,
                    c_include_dirs: include_dirs,
                    c_link_libs: link_libs,
                    c_extra_flags: c_flags,
                };
                let rec = compile_python_program(&inputs[0], output.as_deref(), &full_opts)?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&rec)?);
                } else {
                    println!(
                        "Built {} ({}) -> {} [lang={}, outlined={}, bytes={}, wall={:.2}ms]",
                        rec.bin_name.as_deref().unwrap_or("py_app"),
                        rec.mode,
                        rec.output_path.display(),
                        rec.language,
                        rec.outlined_native_functions.len(),
                        rec.artifact_bytes,
                        rec.wall_ms
                    );
                }
                return Ok(());
            }

            // 2b. Full standalone TypeScript program dispatch (`--bin` with a single `.ts`/`.mts` input)
            if bin
                && inputs.len() == 1
                && meta_programs.is_empty()
                && !dyn_runtime
                && inputs[0]
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.eq_ignore_ascii_case("ts") || s.eq_ignore_ascii_case("mts"))
                    .unwrap_or(false)
            {
                let full_opts = FullProgramOptions {
                    opt_level,
                    lto_mode: parsed_lto_mode,
                    march_native: !portable,
                    package,
                    bin_name,
                    pgo_auto,
                    cache_dir: cdir,
                    c_include_dirs: include_dirs,
                    c_link_libs: link_libs,
                    c_extra_flags: c_flags,
                };
                let rec = compile_typescript_program(&inputs[0], output.as_deref(), &full_opts)?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&rec)?);
                } else {
                    println!(
                        "Built {} ({}) -> {} [lang={}, outlined={}, bytes={}, wall={:.2}ms]",
                        rec.bin_name.as_deref().unwrap_or("ts_app"),
                        rec.mode,
                        rec.output_path.display(),
                        rec.language,
                        rec.outlined_native_functions.len(),
                        rec.artifact_bytes,
                        rec.wall_ms
                    );
                }
                return Ok(());
            }

            // 2c. Full standalone C program dispatch (`--bin` with a single `.c` input)
            if bin
                && inputs.len() == 1
                && inputs[0].is_file()
                && inputs[0]
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.eq_ignore_ascii_case("c"))
                    .unwrap_or(false)
                && !dyn_runtime
            {
                let full_opts = FullProgramOptions {
                    opt_level,
                    lto_mode: parsed_lto_mode,
                    march_native: !portable,
                    package,
                    bin_name,
                    pgo_auto,
                    cache_dir: cdir,
                    c_include_dirs: include_dirs,
                    c_link_libs: link_libs,
                    c_extra_flags: c_flags,
                };
                let rec = compile_c_program(&inputs, output.as_deref(), &full_opts)?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&rec)?);
                } else {
                    println!(
                        "Built {} ({}) -> {} [lang={}, outlined={}, bytes={}, wall={:.2}ms]",
                        rec.bin_name.as_deref().unwrap_or("c_app"),
                        rec.mode,
                        rec.output_path.display(),
                        rec.language,
                        rec.outlined_native_functions.len(),
                        rec.artifact_bytes,
                        rec.wall_ms
                    );
                }
                return Ok(());
            }

            // Expand any directory input containing `.c` files into its discovered `.c` sources + include dirs
            let mut expanded_inputs: Vec<PathBuf> = Vec::new();
            let mut extra_inc_dirs: Vec<PathBuf> = include_dirs;
            for p in &inputs {
                if p.is_dir() {
                    let (c_files, inc_dirs) = discover_c_project_in_dir(p)?;
                    expanded_inputs.extend(c_files);
                    for d in inc_dirs {
                        if !extra_inc_dirs.contains(&d) {
                            extra_inc_dirs.push(d);
                        }
                    }
                } else {
                    expanded_inputs.push(p.clone());
                }
            }

            let graph_name = output
                .as_ref()
                .and_then(|p| p.file_stem())
                .and_then(|s| s.to_str())
                .unwrap_or("axon_meta_app")
                .trim_start_matches("lib")
                .to_string();

            let mut graph = MetaBuildGraph::new(&graph_name);
            if dyn_runtime {
                graph.add_node("tier3c4_dyn_rt", BuildUnitSpec::IncludeTier3C4DynRuntime, vec![]);
            }
            for (idx, p) in expanded_inputs.iter().enumerate() {
                let raw = fs::read_to_string(p)?;
                let stem = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unit");
                let ext = p
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let node_id = format!("{idx:02}_{stem}");
                let spec = match ext.as_str() {
                    "py" => BuildUnitSpec::Python { source: raw },
                    "ts" | "mts" | "js" => BuildUnitSpec::TypeScript { source: raw },
                    "c" => BuildUnitSpec::C { source: raw },
                    "cpp" | "cc" | "cxx" => BuildUnitSpec::Cpp { source: raw },
                    "rs" => BuildUnitSpec::Rust { source: raw },
                    "json" => BuildUnitSpec::SemanticModuleJson { json: raw },
                    other => {
                        return Err(PolyglotError::LinkError(format!(
                            "unsupported input extension '.{other}' for {}",
                            p.display()
                        )));
                    }
                };
                graph.add_node(node_id, spec, vec![]);
            }

            let loaded_policy = match policy {
                Some(ref pp) => MetaExecutionPolicy::from_file(pp)
                    .map_err(|e| PolyglotError::CodegenError(format!("policy load failed: {e}")))?,
                None => MetaExecutionPolicy::default(),
            };
            let mut meta_steps = Vec::with_capacity(meta_programs.len());
            for mp in &meta_programs {
                let prog_src = fs::read_to_string(mp)?;
                let is_json = mp
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.eq_ignore_ascii_case("json"))
                    .unwrap_or(false);
                meta_steps.push(MetaExecStep {
                    program_source: prog_src,
                    is_json_ast: is_json,
                    phase: phase.clone(),
                    policy: loaded_policy.clone(),
                    workspace_root: workspace.clone(),
                });
            }

            let mut driver = MetaBuildDriver::new(cdir);
            driver.lto_config.opt_level = opt_level;
            driver.lto_config.lto_mode = parsed_lto_mode;
            driver.lto_config.c_include_dirs = extra_inc_dirs;
            driver.lto_config.c_link_libs = link_libs;
            driver.lto_config.c_extra_flags = c_flags;
            for p in &expanded_inputs {
                if p.extension()
                    .and_then(|s| s.to_str())
                    .map(|s| matches!(s.to_ascii_lowercase().as_str(), "c" | "cpp" | "cc" | "cxx"))
                    .unwrap_or(false)
                {
                    if let Some(parent) = p.parent() {
                        let inc = if parent.as_os_str().is_empty() { PathBuf::from(".") } else { parent.to_path_buf() };
                        if !driver.lto_config.c_include_dirs.contains(&inc) {
                            driver.lto_config.c_include_dirs.push(inc);
                        }
                    }
                }
            }
            driver.lto_config.march_native = !portable;
            driver.lto_config.pgo_profile = pgo_profile;
            driver.lto_config.rust_rlib_dirs = rlib_dirs;
            for ext in &rust_externs {
                let Some((cname, cpath)) = ext.split_once('=') else {
                    return Err(PolyglotError::LinkError(format!(
                        "invalid --extern '{ext}' (expected NAME=PATH)"
                    )));
                };
                driver
                    .lto_config
                    .rust_externs
                    .push((cname.trim().to_string(), PathBuf::from(cpath.trim())));
            }
            if superopt || lockfile.is_some() {
                driver.superopt.lockfile_path = Some(lockfile.unwrap_or_else(|| {
                    PathBuf::from("/var/lib/axon-forge/telemetry/superopt.lock.json")
                }));
            }
            driver.superopt.emit_tickets_path = emit_tickets;

            let receipt = if let Some(ref workload_cmd) = pgo_auto {
                let (rec, _profdata) = driver.build_with_pgo_auto(
                    &graph,
                    &meta_steps,
                    bin,
                    output.as_deref(),
                    workload_cmd,
                )?;
                rec
            } else {
                driver.build_with_options(&graph, &meta_steps, bin, output.as_deref())?
            };
            if json {
                println!("{}", serde_json::to_string_pretty(&receipt)?);
            } else {
                println!(
                    "Built {} ({}) -> {} [tier={}, cache_hit={}, unit_hits={}, superopt_hits={}, meta_receipts={}, wall={:.2}ms]",
                    receipt.graph_name,
                    if receipt.emit_executable { "bin" } else { "so" },
                    receipt.so_path.display(),
                    receipt.highest_tier.as_str(),
                    receipt.cache_hit,
                    receipt.unit_cache_hits,
                    receipt.superopt_lock_hits,
                    receipt.meta_exec_receipt_digests.len(),
                    receipt.wall_ms
                );
                if !receipt.phase_ms.is_empty() {
                    let mut parts: Vec<String> = Vec::new();
                    for (k, v) in &receipt.phase_ms {
                        parts.push(format!("{}={:.2}", k, v));
                    }
                    println!("  phases: {}", parts.join(", "));
                }
            }
        }
        Commands::Tier3c1Superopt {
            input,
            fn_name,
            min_speedup,
            fuzz_cases,
            abba_rounds,
        } => {
            let src = fs::read_to_string(&input)?;
            let cfg = LtoConfig::default();
            let outcome = optimize_tier3c1_auto(
                &cfg.rustc_path,
                &fn_name,
                &src,
                min_speedup,
                fuzz_cases,
                abba_rounds,
            )?;
            println!("{}", serde_json::to_string_pretty(&outcome)?);
        }
        Commands::CrateSuperopt {
            crate_name,
            file,
            fn_name,
            baseline_file,
            workspace,
            min_speedup,
            abba_rounds,
            extra_candidates,
        } => {
            let baseline_src = fs::read_to_string(&baseline_file)?;
            let ws_root = match workspace {
                Some(w) => w,
                None => find_workspace_root(&file).ok_or_else(|| {
                    PolyglotError::LinkError(format!(
                        "could not locate Cargo workspace root for {}",
                        file.display()
                    ))
                })?,
            };
            let mut extra_vec: Vec<(String, String)> = Vec::new();
            if let Some(ep) = extra_candidates {
                let raw = fs::read_to_string(&ep)?;
                let parsed: serde_json::Value = serde_json::from_str(&raw)?;
                if let Some(arr) = parsed.as_array() {
                    for (i, item) in arr.iter().enumerate() {
                        if let Some(src) = item.get("source").and_then(|v| v.as_str()) {
                            let strat = item
                                .get("strategy")
                                .and_then(|v| v.as_str())
                                .map(str::to_string)
                                .unwrap_or_else(|| format!("LlmCrateRewrite_{i}"));
                            extra_vec.push((strat, src.to_string()));
                        }
                    }
                }
            }
            let outcome = optimize_crate_function_inplace_with_extra(
                &ws_root,
                &crate_name,
                &file,
                &fn_name,
                &baseline_src,
                min_speedup,
                abba_rounds,
                &extra_vec,
            )?;
            println!("{}", serde_json::to_string_pretty(&outcome)?);
        }
        Commands::EmitPtx {
            inputs,
            sm,
            output,
            verify_ptx,
        } => {
            let mut merged = PolyModule::new("axon_gpu_ptx");
            for p in &inputs {
                match SourceUnit::from_file(p)? {
                    SourceUnit::Python { name, source } => {
                        merged.merge(axon_polyglot::parse_python(&name, &source)?);
                    }
                    SourceUnit::TypeScript { name, source } => {
                        merged.merge(axon_polyglot::parse_typescript(&name, &source)?);
                    }
                    SourceUnit::Axon { name, source } => {
                        merged.merge(axon_polyglot::parse_axon_to_poly_module(&name, &source)?);
                    }
                    SourceUnit::PolyIr(m) => merged.merge(m),
                    other => {
                        return Err(PolyglotError::LinkError(format!(
                            "emit-ptx supports .py/.ts/.json inputs, got {other:?}"
                        )));
                    }
                }
            }
            let art = compile_module_to_ptx(&merged, &sm)?;
            if let Some(out) = output {
                fs::write(&out, &art.ptx_source)?;
                if !verify_ptx {
                    println!(
                        "Compiled {} GPU kernel(s) ({}) -> {} ({} bytes)",
                        art.kernel_names.len(),
                        art.sm_arch,
                        out.display(),
                        art.ptx_source.len()
                    );
                }
            } else if !verify_ptx {
                println!("{}", art.ptx_source);
            }
            if verify_ptx {
                let stats = verify_ptx_with_ptxas(&art.ptx_source, &art.sm_arch)?;
                println!("{}", serde_json::to_string_pretty(&stats)?);
            }
        }
        Commands::Cache {
            action,
            cache_dir,
            max_mb,
        } => {
            let cdir = cache_dir
                .unwrap_or_else(|| std::env::temp_dir().join("axon_polyglot_meta_cache"));
            match action.to_ascii_lowercase().as_str() {
                "stats" | "status" => {
                    let st = inspect_cache(&cdir);
                    println!("{}", serde_json::to_string_pretty(&st)?);
                }
                "gc" | "prune" => {
                    let rep = gc_cache(&cdir, max_mb.saturating_mul(1024 * 1024))?;
                    println!("{}", serde_json::to_string_pretty(&rep)?);
                }
                other => {
                    return Err(PolyglotError::LinkError(format!(
                        "unknown cache action '{other}' (expected 'stats' or 'gc')"
                    )));
                }
            }
        }
        Commands::Inspect { so_path } => {
            let pipeline = LtoPipeline::default_host();
            let report = pipeline.inspect_shared_object(&so_path)?;
            println!("Exported symbols: {:?}", report.exported_text_symbols);
            for (func, calls) in &report.remaining_calls {
                if report.exported_text_symbols.contains(func) {
                    let insns = report.instruction_counts.get(func).copied().unwrap_or(0);
                    println!("  fn {func}: {insns} x86_64 insns, remaining calls = {calls:?}");
                }
            }
        }
        Commands::ZeroBuild {
            inputs,
            output,
            entry,
            print_i64,
        } => {
            let mut merged = PolyModule::new("axon_zero_legacy");
            for p in &inputs {
                match SourceUnit::from_file(p)? {
                    SourceUnit::Python { name, source } => {
                        merged.merge(axon_polyglot::parse_python(&name, &source)?);
                    }
                    SourceUnit::TypeScript { name, source } => {
                        merged.merge(axon_polyglot::parse_typescript(&name, &source)?);
                    }
                    SourceUnit::Axon { name, source } => {
                        merged.merge(axon_polyglot::parse_axon_to_poly_module(&name, &source)?);
                    }
                    SourceUnit::C { name, source } => {
                        merged.merge(parse_c_to_poly_module(&name, &source, p.parent())?);
                    }
                    SourceUnit::PolyIr(m) => merged.merge(m),
                    other => {
                        return Err(PolyglotError::LinkError(format!(
                            "zero-build currently supports .py/.ts/.c/.json inputs with 0 legacy tools, got {other:?}"
                        )));
                    }
                }
            }
            let art = compile_module_to_x86_64(&merged)?;
            let receipt = write_static_elf64(&art, &entry, &output, print_i64)?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
        }
        Commands::ZeroPtx { inputs, sm, output } => {
            let mut merged = PolyModule::new("axon_zero_ptx");
            for p in &inputs {
                match SourceUnit::from_file(p)? {
                    SourceUnit::Python { name, source } => {
                        merged.merge(axon_polyglot::parse_python(&name, &source)?);
                    }
                    SourceUnit::TypeScript { name, source } => {
                        merged.merge(axon_polyglot::parse_typescript(&name, &source)?);
                    }
                    SourceUnit::Axon { name, source } => {
                        merged.merge(axon_polyglot::parse_axon_to_poly_module(&name, &source)?);
                    }
                    SourceUnit::C { name, source } => {
                        merged.merge(parse_c_to_poly_module(&name, &source, p.parent())?);
                    }
                    SourceUnit::PolyIr(m) => merged.merge(m),
                    other => {
                        return Err(PolyglotError::LinkError(format!(
                            "zero-ptx supports .py/.ts/.c/.json inputs with 0 legacy tools, got {other:?}"
                        )));
                    }
                }
            }
            let art = emit_direct_ptx(&merged, &sm)?;
            if let Some(out) = output {
                fs::write(&out, &art.ptx_text)?;
                println!("{}", serde_json::to_string_pretty(&art)?);
            } else {
                println!("{}", art.ptx_text);
            }
        }
        Commands::ZeroRdna35 {
            inputs,
            output,
            out_kfd_blob,
        } => {
            let mut merged = PolyModule::new("axon_zero_rdna35");
            for p in &inputs {
                match SourceUnit::from_file(p)? {
                    SourceUnit::Python { name, source } => {
                        merged.merge(axon_polyglot::parse_python(&name, &source)?);
                    }
                    SourceUnit::TypeScript { name, source } => {
                        merged.merge(axon_polyglot::parse_typescript(&name, &source)?);
                    }
                    SourceUnit::Axon { name, source } => {
                        merged.merge(axon_polyglot::parse_axon_to_poly_module(&name, &source)?);
                    }
                    SourceUnit::C { name, source } => {
                        merged.merge(parse_c_to_poly_module(&name, &source, p.parent())?);
                    }
                    SourceUnit::PolyIr(m) => merged.merge(m),
                    other => {
                        return Err(PolyglotError::LinkError(format!(
                            "zero-rdna35 supports .py/.ts/.c/.json inputs with 0 legacy tools, got {other:?}"
                        )));
                    }
                }
            }
            let arts = compile_module_to_rdna35(&merged)?;
            if let Some(first) = arts.first() {
                if let Some(out) = output {
                    fs::write(&out, &first.elf64_bytes)?;
                }
                if let Some(blob) = out_kfd_blob {
                    fs::write(&blob, &first.kfd_kernel_object_bytes)?;
                }
            }
            let summary: Vec<serde_json::Value> = arts
                .iter()
                .map(|a| {
                    serde_json::json!({
                        "name": a.name,
                        "target_gpu": a.target_gpu,
                        "kernarg_size": a.kernarg_size,
                        "vgpr_count": a.vgpr_count,
                        "sgpr_count": a.sgpr_count,
                        "instruction_words": a.instruction_words.len(),
                        "kfd_kernel_object_bytes": a.kfd_kernel_object_bytes.len(),
                        "elf64_bytes": a.elf64_bytes.len(),
                        "code_sha256": a.code_sha256,
                        "compile_us": a.compile_us,
                        "external_tools_invoked": a.external_tools_invoked,
                    })
                })
                .collect();
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
        Commands::ZeroRdna35Matrix { out_dir } => {
            fs::create_dir_all(&out_dir)?;
            let arts = vec![
                axon_polyglot::build_rdna35_bf16_gemv_kernel("qwen4_bf16_gemv"),
                axon_polyglot::build_rdna35_bf16_wmma_16x16x16_kernel("qwen4_bf16_wmma"),
                axon_polyglot::build_rdna35_bf16_wmma_lds_tiled_kernel("qwen4_bf16_wmma_lds"),
                axon_polyglot::build_rdna35_mxfp8_gemv_kernel("qwen4_mxfp8_gemv"),
                axon_polyglot::build_rdna35_int4_gemv_kernel("qwen4_int4_gemv"),
                axon_polyglot::build_rdna35_int4_k256_gemv_kernel("qwen4_int4_k256_gemv"),
                axon_polyglot::build_rdna35_int4_gemv_m4_kernel("qwen4_int4_gemv_m4"),
                axon_polyglot::build_rdna35_int4_k256_gemv_m4_kernel("qwen4_int4_k256_gemv_m4"),
                axon_polyglot::build_rdna35_bf16_gemv_m4_kernel("qwen4_bf16_gemv_m4"),
                axon_polyglot::build_rdna35_nvfp4_gemv_kernel("qwen4_nvfp4_gemv"),
                axon_polyglot::build_rdna35_nvfp4_gemv_m2_kernel("qwen4_nvfp4_gemv_m2"),
                axon_polyglot::build_rdna35_nvfp4_gemv_m4_kernel("qwen4_nvfp4_gemv_m4"),
                axon_polyglot::build_rdna35_gdn_ssm_m_kernel("qwen4_gdn_ssm_m"),
            ];
            let mut summary = Vec::new();
            for a in &arts {
                let kfd_path = out_dir.join(format!("{}.kfd", a.name));
                let hsaco_path = out_dir.join(format!("{}.hsaco", a.name));
                fs::write(&kfd_path, &a.kfd_kernel_object_bytes)?;
                fs::write(&hsaco_path, &a.elf64_bytes)?;
                summary.push(serde_json::json!({
                    "name": a.name,
                    "target_gpu": a.target_gpu,
                    "kernarg_size": a.kernarg_size,
                    "vgpr_count": a.vgpr_count,
                    "sgpr_count": a.sgpr_count,
                    "instruction_words": a.instruction_words.len(),
                    "kfd_bytes": a.kfd_kernel_object_bytes.len(),
                    "hsaco_bytes": a.elf64_bytes.len(),
                    "code_sha256": a.code_sha256,
                    "compile_us": a.compile_us,
                    "external_tools_invoked": a.external_tools_invoked,
                }));
            }
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
        Commands::ZeroJitDump { inputs } => {
            let mut merged = PolyModule::new("axon_zero_jit");
            for p in &inputs {
                match SourceUnit::from_file(p)? {
                    SourceUnit::Python { name, source } => {
                        merged.merge(axon_polyglot::parse_python(&name, &source)?);
                    }
                    SourceUnit::TypeScript { name, source } => {
                        merged.merge(axon_polyglot::parse_typescript(&name, &source)?);
                    }
                    SourceUnit::Axon { name, source } => {
                        merged.merge(axon_polyglot::parse_axon_to_poly_module(&name, &source)?);
                    }
                    SourceUnit::C { name, source } => {
                        merged.merge(parse_c_to_poly_module(&name, &source, p.parent())?);
                    }
                    SourceUnit::PolyIr(m) => merged.merge(m),
                    other => {
                        return Err(PolyglotError::LinkError(format!(
                            "zero-jit-dump supports .py/.ts/.c/.json inputs with 0 legacy tools, got {other:?}"
                        )));
                    }
                }
            }
            let art = compile_module_to_x86_64(&merged)?;
            let mut code_hex = String::with_capacity(art.code.len() * 2);
            for b in &art.code {
                use std::fmt::Write as _;
                let _ = write!(&mut code_hex, "{b:02x}");
            }
            let out = serde_json::json!({
                "schema": "axon.zero_jit_dump/1",
                "code_bytes": art.code.len(),
                "code_hex": code_hex,
                "symbols": art.symbols,
                "compile_us": art.compile_us,
                "opt_folds": art.opt_folds,
                "external_tools_invoked": art.external_tools_invoked,
            });
            println!("{}", serde_json::to_string(&out)?);
        }
        Commands::KfdProbe => {
            let rep = probe_kfd_gpus();
            println!("{}", serde_json::to_string_pretty(&rep)?);
        }
        Commands::KfdBench {
            n,
            iters,
            timeout_ms,
        } => {
            use axon_polyglot::kfd_aql::{
                KfdAqlDevice, KFD_GFX11_MES_WPTR_BO_FLAGS, KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE,
            };
            let n = n.max(1);
            let t_probe = std::time::Instant::now();
            let probe = probe_kfd_gpus();
            let probe_us = t_probe.elapsed().as_micros() as u64;
            let Some(gpu) = probe.gpu_nodes.first().cloned() else {
                let out = serde_json::json!({
                    "schema": "axon.kfd_bench/1",
                    "kfd_present": probe.kfd_device_present,
                    "gpu_found": false,
                    "probe_us": probe_us,
                });
                println!("{}", serde_json::to_string_pretty(&out)?);
                return Ok(());
            };
            let py = "def evo_daxpy(x: list[float], y: list[float], a: float, n: int) -> None:\n    gid: int = gpu_global_id_x()\n    if gid < n:\n        y[gid] = a * x[gid] + y[gid]\n";
            let m = axon_polyglot::parse_python("evo_kfd_bench", py)?;
            let arts = compile_module_to_rdna35(&m)?;
            let art = arts
                .first()
                .ok_or_else(|| PolyglotError::CodegenError("empty rdna35 artifact".into()))?;

            let t_open = std::time::Instant::now();
            let mut dev = KfdAqlDevice::open(gpu.clone())?;
            let open_us = t_open.elapsed().as_micros() as u64;

            let t_q = std::time::Instant::now();
            let queue = dev.create_aql_queue(64)?;
            let queue_create_us = t_q.elapsed().as_micros() as u64;

            let data_flags = KFD_GFX11_MES_WPTR_BO_FLAGS;
            let code_flags = KFD_GFX11_MES_WPTR_BO_FLAGS | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE;
            let code_bo = dev.alloc_mapped_bo(art.kfd_kernel_object_bytes.len(), code_flags, false)?;
            let kernarg_bo = dev.alloc_mapped_bo(4096, data_flags, false)?;
            let x_bo = dev.alloc_mapped_bo(n.saturating_mul(8), data_flags, false)?;
            let y_bo = dev.alloc_mapped_bo(n.saturating_mul(8), data_flags, false)?;
            let signal_bo = dev.alloc_mapped_bo(4096, data_flags, false)?;

            let a_val: f64 = 2.5;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    art.kfd_kernel_object_bytes.as_ptr(),
                    code_bo.as_mut_ptr::<u8>(),
                    art.kfd_kernel_object_bytes.len(),
                );
                let xs = std::slice::from_raw_parts_mut(x_bo.as_mut_ptr::<f64>(), n);
                let ys = std::slice::from_raw_parts_mut(y_bo.as_mut_ptr::<f64>(), n);
                for i in 0..n {
                    xs[i] = (i as f64) * 0.25 + 1.0;
                    ys[i] = (i as f64) * 0.5 - 2.0;
                }
                // Kernarg layout: [x_ptr: u64, y_ptr: u64, a: f64, n: u64, workgroup_size_x: u32]
                let ka = kernarg_bo.as_mut_ptr::<u64>();
                *ka.add(0) = x_bo.va_addr;
                *ka.add(1) = y_bo.va_addr;
                *ka.add(2) = a_val.to_bits();
                *ka.add(3) = n as u64;
                *(ka.add(4) as *mut u32) = 64u32;
            }
            let wg: u16 = 64;
            let grid_x: u32 = ((n as u32).saturating_add(wg as u32 - 1) / (wg as u32)) * (wg as u32);
            let t_cold = std::time::Instant::now();
            let cold_res = unsafe {
                queue.dispatch_and_wait_1d(
                    grid_x,
                    wg,
                    code_bo.va_addr,
                    kernarg_bo.va_addr,
                    &signal_bo,
                    0,
                    timeout_ms,
                )
            };
            let (dispatch_ok, dispatch_err, cold_us, warm_us, wrong_acc) = match cold_res {
                Ok(_) => {
                    let cold_u = t_cold.elapsed().as_micros() as u64;
                    let mut wrong = 0usize;
                    unsafe {
                        let xs = std::slice::from_raw_parts(x_bo.as_ptr::<f64>(), n);
                        let ys = std::slice::from_raw_parts(y_bo.as_ptr::<f64>(), n);
                        for i in 0..n {
                            let want = a_val * xs[i] + ((i as f64) * 0.5 - 2.0);
                            if (ys[i] - want).abs() > 1e-9 {
                                wrong += 1;
                            }
                        }
                    }
                    let mut warm_times = Vec::with_capacity(iters);
                    let mut err_s: Option<String> = None;
                    for _ in 0..iters {
                        let tw = std::time::Instant::now();
                        match unsafe {
                            queue.dispatch_and_wait_1d(
                                grid_x,
                                wg,
                                code_bo.va_addr,
                                kernarg_bo.va_addr,
                                &signal_bo,
                                0,
                                timeout_ms,
                            )
                        } {
                            Ok(_) => warm_times.push(tw.elapsed().as_micros() as u64),
                            Err(e) => {
                                err_s = Some(e.to_string());
                                break;
                            }
                        }
                    }
                    warm_times.sort_unstable();
                    let med = if warm_times.is_empty() {
                        None
                    } else {
                        Some(warm_times[warm_times.len() / 2])
                    };
                    (err_s.is_none(), err_s, Some(cold_u), med, wrong)
                }
                Err(e) => (false, Some(e.to_string()), None, None, 0),
            };
            let out = serde_json::json!({
                "schema": "axon.kfd_bench/1",
                "kfd_present": true,
                "gpu_found": true,
                "gpu_arch": gpu.gfx_arch_name,
                "cu_count": gpu.cu_count,
                "cwsr_size": gpu.cwsr_size,
                "n": n,
                "probe_us": probe_us,
                "compile_us": art.compile_us,
                "open_us": open_us,
                "queue_create_us": queue_create_us,
                "queue_id": queue.queue_id,
                "dispatch_ok": dispatch_ok,
                "dispatch_error": dispatch_err,
                "cold_dispatch_us": cold_us,
                "warm_median_us": warm_us,
                "wrong_acc": wrong_acc,
                "external_tools_invoked": art.external_tools_invoked,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
    }
    Ok(())
}
