use std::fs;
use std::path::PathBuf;

use clap::{Parser, Subcommand};

use axon_meta_exec::policy::MetaExecutionPolicy;
use axon_polyglot::{
    emit_llvm_ir, BuildUnitSpec, LtoConfig, LtoPipeline, MetaBuildDriver, MetaBuildGraph,
    MetaExecStep, PolyModule, PolyglotError, SourceUnit,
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

        /// Print full JSON build + meta-exec attestation receipt
        #[arg(long)]
        json: bool,
    },

    /// Inspect an existing compiled .so for exported symbols and cross-language LTO inlining
    Inspect {
        so_path: PathBuf,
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
                    SourceUnit::PolyIr(m) => merged.merge(m),
                    SourceUnit::C { source, .. } => {
                        for s in axon_polyglot::parse_c_signatures(&source)? {
                            merged.add_extern(s);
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
                    SourceUnit::PolyIr(m) => merged.merge(m),
                    SourceUnit::C { source, .. } => {
                        for s in axon_polyglot::parse_c_signatures(&source)? {
                            merged.add_extern(s);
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
            json,
        } => {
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
            for (idx, p) in inputs.iter().enumerate() {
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

            let cdir = cache_dir
                .unwrap_or_else(|| std::env::temp_dir().join("axon_polyglot_meta_cache"));
            let mut driver = MetaBuildDriver::new(cdir);
            driver.lto_config.opt_level = opt_level;

            let receipt = driver.build_with_options(&graph, &meta_steps, bin, output.as_deref())?;
            if json {
                println!("{}", serde_json::to_string_pretty(&receipt)?);
            } else {
                println!(
                    "Built {} ({}) -> {} [tier={}, cache_hit={}, meta_receipts={}, wall={:.2}ms]",
                    receipt.graph_name,
                    if receipt.emit_executable { "bin" } else { "so" },
                    receipt.so_path.display(),
                    receipt.highest_tier.as_str(),
                    receipt.cache_hit,
                    receipt.meta_exec_receipt_digests.len(),
                    receipt.wall_ms
                );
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
    }
    Ok(())
}
