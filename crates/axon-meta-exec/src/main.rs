use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;

use clap::{Parser, Subcommand};

use axon_meta_exec::cache::ExecutionReceipt;
use axon_meta_exec::ir::SemanticModule;
use axon_meta_exec::phases::Phase;
use axon_meta_exec::policy::MetaExecutionPolicy;
use axon_meta_exec::vm::MetaProgram;
use axon_meta_exec::{forge_meta_execute, MetaContext};

#[derive(Parser, Debug)]
#[command(
    name = "axon-meta-exec",
    version,
    about = "Capability-controlled, deterministic, phased compile-time execution (forge.meta.execute)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Execute a compile-time meta-program (.meta script or .json AST) under a capability policy.
    Exec {
        /// Path to meta-program (.meta/.forge script or .json AST).
        #[arg(long)]
        program: PathBuf,
        /// Target execution phase: graph | typed | semantic_ir | verify.
        #[arg(long)]
        phase: String,
        /// Path to TOML or JSON capability manifest (defaults to deny-all policy if omitted).
        #[arg(long)]
        policy: Option<PathBuf>,
        /// Workspace root directory.
        #[arg(long, default_value = ".")]
        workspace: PathBuf,
        /// Optional input SemanticModule JSON file.
        #[arg(long)]
        module: Option<PathBuf>,
        /// Optional path to write the updated SemanticModule JSON.
        #[arg(long)]
        out_module: Option<PathBuf>,
        /// Optional path to write the cryptographic ExecutionReceipt JSON.
        #[arg(long)]
        out_receipt: Option<PathBuf>,
        /// Optional content-addressed disk cache directory.
        #[arg(long)]
        cache_dir: Option<PathBuf>,
    },
    /// Validate a TOML/JSON capability manifest and print its canonical SHA-256 digest.
    ValidatePolicy {
        #[arg(long)]
        policy: PathBuf,
    },
    /// Verify the cryptographic SHA-256 attestation digest of an ExecutionReceipt JSON file.
    VerifyReceipt {
        #[arg(long)]
        receipt: PathBuf,
    },
    /// Write a default deny-by-default meta execution policy template to a TOML file.
    InitPolicy {
        #[arg(long, default_value = "meta_policy.toml")]
        out: PathBuf,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Commands::Exec {
            program,
            phase,
            policy,
            workspace,
            module,
            out_module,
            out_receipt,
            cache_dir,
        } => {
            let parsed_phase = Phase::from_str(&phase).map_err(|e| e.to_string())?;
            let policy = match policy {
                Some(p) => MetaExecutionPolicy::from_file(&p).map_err(|e| e.to_string())?,
                None => MetaExecutionPolicy::default(),
            };
            let prog_text = fs::read_to_string(&program)
                .map_err(|e| format!("failed to read program '{}': {e}", program.display()))?;
            let meta_program = if program.extension().and_then(|s| s.to_str()) == Some("json") {
                MetaProgram::from_json(&prog_text).map_err(|e| e.to_string())?
            } else {
                MetaProgram::script(prog_text)
            };

            let sem_module = match module {
                Some(mpath) => {
                    let raw = fs::read_to_string(&mpath)
                        .map_err(|e| format!("failed to read module '{}': {e}", mpath.display()))?;
                    serde_json::from_str::<SemanticModule>(&raw)
                        .map_err(|e| format!("invalid module JSON: {e}"))?
                }
                None => SemanticModule::new("main"),
            };

            let mut ctx = match cache_dir {
                Some(dir) => {
                    MetaContext::with_disk_cache(&workspace, sem_module, dir)
                        .map_err(|e| e.to_string())?
                }
                None => MetaContext::new(&workspace, sem_module).map_err(|e| e.to_string())?,
            };

            let outcome = forge_meta_execute(&meta_program, parsed_phase, &policy, &mut ctx)
                .map_err(|e| e.to_string())?;

            if let Some(out_mod_path) = out_module {
                let json = serde_json::to_string_pretty(&ctx.module)
                    .map_err(|e| format!("failed to serialize output module: {e}"))?;
                fs::write(&out_mod_path, json)
                    .map_err(|e| format!("failed to write '{}': {e}", out_mod_path.display()))?;
            }

            if let Some(out_rec_path) = out_receipt {
                let json = serde_json::to_string_pretty(&outcome.receipt)
                    .map_err(|e| format!("failed to serialize receipt: {e}"))?;
                fs::write(&out_rec_path, json)
                    .map_err(|e| format!("failed to write '{}': {e}", out_rec_path.display()))?;
            }

            let summary = serde_json::to_string_pretty(&outcome)
                .map_err(|e| format!("failed to serialize outcome: {e}"))?;
            println!("{summary}");
            Ok(())
        }
        Commands::ValidatePolicy { policy } => {
            let loaded = MetaExecutionPolicy::from_file(&policy).map_err(|e| e.to_string())?;
            let digest = loaded.digest_sha256().map_err(|e| e.to_string())?;
            println!("valid policy: sha256={digest}");
            Ok(())
        }
        Commands::VerifyReceipt { receipt } => {
            let raw = fs::read_to_string(&receipt)
                .map_err(|e| format!("failed to read receipt '{}': {e}", receipt.display()))?;
            let parsed: ExecutionReceipt =
                serde_json::from_str(&raw).map_err(|e| format!("invalid receipt JSON: {e}"))?;
            if parsed.verify().map_err(|e| e.to_string())? {
                println!(
                    "receipt verified: sha256={} input_digest={}",
                    parsed.receipt_sha256, parsed.input_digest
                );
                Ok(())
            } else {
                Err("receipt SHA-256 verification FAILED (tampered or corrupted)".to_string())
            }
        }
        Commands::InitPolicy { out } => {
            let default_policy = MetaExecutionPolicy::default();
            let toml_str = default_policy.to_toml().map_err(|e| e.to_string())?;
            fs::write(&out, toml_str)
                .map_err(|e| format!("failed to write '{}': {e}", out.display()))?;
            println!("wrote default policy to {}", out.display());
            Ok(())
        }
    }
}
