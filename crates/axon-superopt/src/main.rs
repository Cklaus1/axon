use axon_superopt::compiler::{CompiledKernel, CompilerConfig};
use axon_superopt::engine::{EngineConfig, SuperoptEngine};
use axon_superopt::llm_proposer::{LlmProposerConfig, DEFAULT_LOOPGATE_TEE_URL};
use axon_superopt::lockfile::SuperoptLockfile;
use axon_superopt::profiler::{benchmark_abba, AbbaConfig};
use axon_superopt::ticket::{KernelSignature, SourceLang};
use axon_superopt::verify::{verify_kernels, VerifyConfig};
use clap::{Parser, Subcommand};
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Debug, Parser)]
#[command(
    name = "axon-superopt",
    version,
    about = "Closed-loop RSI Superoptimizer: profile -> synthesize -> verify (WrongAcc == 0) -> ABBA benchmark -> superopt.lock.json"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Execute closed-loop superoptimization for all tickets in a JSONL file.
    Run {
        /// Path to `axon-meta-exec`-compatible JSONL experiment tickets.
        #[arg(long)]
        tickets: PathBuf,
        /// Path to content-addressed `superopt.lock.json`.
        #[arg(long, default_value = "superopt.lock.json")]
        lockfile: PathBuf,
        /// Enable live LLM proposal calls (`X-Cere-Loop-Gear: 2` -> `3` on retry).
        #[arg(long, default_value_t = false)]
        live_llm: bool,
        /// OpenAI-compatible chat completions URL for live LLM proposer.
        #[arg(long, default_value = DEFAULT_LOOPGATE_TEE_URL)]
        llm_url: String,
        /// Ignore existing lockfile entries and re-run full synthesis/benchmarking.
        #[arg(long, default_value_t = false)]
        force: bool,
        /// Output full JSON summary to stdout.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Run zero-tolerance differential equivalence verification (`WrongAcc == 0`) on two source files.
    Verify {
        #[arg(long)]
        orig: PathBuf,
        #[arg(long)]
        cand: PathBuf,
        #[arg(long)]
        r#fn: String,
        #[arg(long)]
        sig: String,
        #[arg(long, default_value_t = 1024)]
        fuzz: usize,
    },
    /// Run paired interleaved ABBA native microbenchmark on two source files.
    Bench {
        #[arg(long)]
        orig: PathBuf,
        #[arg(long)]
        cand: PathBuf,
        #[arg(long)]
        r#fn: String,
        #[arg(long)]
        sig: String,
    },
    /// Deterministically replay a locked winning rewrite by `input_sha256`.
    Replay {
        #[arg(long, default_value = "superopt.lock.json")]
        lockfile: PathBuf,
        #[arg(long)]
        sha: String,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("axon-superopt error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<ExitCode, Box<dyn std::error::Error>> {
    match cli.command {
        Commands::Run {
            tickets,
            lockfile,
            live_llm,
            llm_url,
            force,
            json,
        } => {
            let mut llm_cfg = LlmProposerConfig::default();
            llm_cfg.endpoint = llm_url;
            let cfg = EngineConfig {
                lockfile_path: Some(lockfile),
                force_rescan: force,
                enable_live_llm: live_llm,
                llm_config: llm_cfg,
                ..EngineConfig::default()
            };
            let engine = SuperoptEngine::new(cfg);
            let outcomes = engine.optimize_tickets_jsonl(&tickets)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&outcomes)?);
            } else {
                for o in &outcomes {
                    if let Some(ref w) = o.winner {
                        println!(
                            "[PROMOTED{}] {} | strategy={} | speedup={:.2}x ({:.1}ns -> {:.1}ns) | fuzz_passed={} | wrong_acc={} | sha={}",
                            if o.from_lockfile { " (LOCKFILE REPLAY)" } else { "" },
                            o.fn_name,
                            w.strategy,
                            w.speedup_ratio,
                            w.baseline_median_ns,
                            w.candidate_median_ns,
                            w.fuzz_cases_passed,
                            w.wrong_acc,
                            &w.candidate_sha256[..12],
                        );
                    } else {
                        println!(
                            "[NO PROMOTION] {} | evaluated={} | wrong_acc={}",
                            o.fn_name,
                            o.candidates_evaluated.len(),
                            o.wrong_acc,
                        );
                    }
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Commands::Verify {
            orig,
            cand,
            r#fn,
            sig,
            fuzz,
        } => {
            let ksig = KernelSignature::parse(&sig)?;
            let orig_src = fs::read_to_string(&orig)?;
            let cand_src = fs::read_to_string(&cand)?;
            let lang = detect_lang(&orig);
            let compiler = CompilerConfig::default();
            let k_orig = CompiledKernel::compile(&orig_src, lang, &r#fn, ksig, &compiler)?;
            let k_cand = CompiledKernel::compile(&cand_src, lang, &r#fn, ksig, &compiler)?;
            let report = verify_kernels(
                &k_orig,
                &k_cand,
                &VerifyConfig {
                    fuzz_cases: fuzz,
                    ..VerifyConfig::default()
                },
            );
            println!("{}", serde_json::to_string_pretty(&report)?);
            if report.passed && report.wrong_acc == 0 {
                Ok(ExitCode::SUCCESS)
            } else {
                Ok(ExitCode::FAILURE)
            }
        }
        Commands::Bench {
            orig,
            cand,
            r#fn,
            sig,
        } => {
            let ksig = KernelSignature::parse(&sig)?;
            let orig_src = fs::read_to_string(&orig)?;
            let cand_src = fs::read_to_string(&cand)?;
            let lang = detect_lang(&orig);
            let compiler = CompilerConfig::default();
            let k_orig = CompiledKernel::compile(&orig_src, lang, &r#fn, ksig, &compiler)?;
            let k_cand = CompiledKernel::compile(&cand_src, lang, &r#fn, ksig, &compiler)?;
            let res = benchmark_abba(&k_orig, &k_cand, &AbbaConfig::default());
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(ExitCode::SUCCESS)
        }
        Commands::Replay { lockfile, sha } => {
            let lf = SuperoptLockfile::load(&lockfile)?;
            match lf.lookup(&sha) {
                Some(entry) => {
                    println!("{}", entry.candidate_source);
                    Ok(ExitCode::SUCCESS)
                }
                None => {
                    eprintln!("no verified entry for input_sha256={sha}");
                    Ok(ExitCode::FAILURE)
                }
            }
        }
    }
}

fn detect_lang(path: &PathBuf) -> SourceLang {
    match path.extension().and_then(|e| e.to_str()) {
        Some("ll") => SourceLang::LlvmIr,
        _ => SourceLang::C,
    }
}
