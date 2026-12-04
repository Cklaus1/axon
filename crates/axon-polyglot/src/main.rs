use std::fs;
use std::path::PathBuf;

use clap::{Parser, Subcommand};

use axon_polyglot::{
    emit_llvm_ir, LtoConfig, LtoPipeline, PolyModule, SourceUnit,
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
