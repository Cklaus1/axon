use axon_superopt::compiler::{CompiledKernel, CompilerConfig};
use axon_superopt::engine::{EngineConfig, SuperoptEngine};
use axon_superopt::gpu_backend::{
    build_gpu_plan, builtin_cere_gpu_tickets, GpuKernelTicket, GpuSafetyPolicy, GpuTarget,
};
use axon_superopt::llm_proposer::{LlmProposerConfig, DEFAULT_LOOPGATE_TEE_URL};
use axon_superopt::lockfile::{SuperoptLockfile, DEFAULT_SUPEROPT_DAPO_OUT};
use axon_superopt::profiler::{benchmark_abba, AbbaConfig};
use axon_superopt::sass_ctrl_opt::{audit_cubin_sass, patch_cubin_control_codes, SassCtrlStrategy};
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
    /// Export verified WrongAcc == 0 superopt wins as Qwen3.8 v5 DAPO training pairs JSONL.
    ExportDapo {
        /// Path to content-addressed `superopt.lock.json`.
        #[arg(long, default_value = "superopt.lock.json")]
        lockfile: PathBuf,
        /// Destination JSONL file for Qwen3.8 v5 DAPO pairs.
        #[arg(long, default_value = DEFAULT_SUPEROPT_DAPO_OUT)]
        out: PathBuf,
        /// Minimum verified ABBA speedup ratio required to export a pair.
        #[arg(long, default_value_t = 1.5)]
        min_speedup: f64,
    },
    /// Generate Gear-1 GPU rewrites (CUDA SM120/SM89 or Triton) and optional pure-CPU PTX dry-compile stats.
    GpuPlan {
        /// Optional GPU target filter: cuda_sm120, cuda_sm89, or triton_sm120.
        #[arg(long)]
        target: Option<String>,
        /// Optional JSON/JSONL file containing custom GPU kernel tickets (defaults to built-in `cere` catalog).
        #[arg(long)]
        ticket: Option<PathBuf>,
        /// Compile CUDA kernels to PTX purely on CPU (`nvcc --ptx` or `clang++` NVPTX fallback; ZERO GPU execution).
        #[arg(long, default_value_t = false)]
        compile_ptx: bool,
        /// Explicit opt-in flag for runtime GPU execution (OFF by default; GPU 1 prod is hard-blocked).
        #[arg(long, default_value_t = false)]
        execute_gpu: bool,
        /// Target GPU device ID (checked against `GpuSafetyPolicy` when `--execute-gpu` is passed; GPU 1 blocked).
        #[arg(long, default_value_t = 0)]
        device: u32,
        /// Output full structured JSON plan to stdout.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Pure-Rust ELF64 `.cubin` 128-bit SASS 23-bit control-code audit (ZERO `objdump`/`readelf`).
    SassAudit {
        /// Path to NVIDIA `.cubin` binary.
        cubin: PathBuf,
    },
    /// Patch 23-bit SASS scheduling control codes inside a `.cubin` (never touches opcode/operand bits).
    SassPatch {
        /// Path to input NVIDIA `.cubin` binary.
        cubin: PathBuf,
        /// Strategy: yield_on_long_stall | no_yield_tight_alu | sched_ext_on_independent | tighten_stall_by_one
        #[arg(long, default_value = "sched_ext_on_independent")]
        strategy: String,
        /// Optional substring filter for kernel name.
        #[arg(long)]
        kernel: Option<String>,
        /// Output patched `.cubin` path.
        #[arg(short, long)]
        output: PathBuf,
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
        Commands::ExportDapo {
            lockfile,
            out,
            min_speedup,
        } => {
            let lf = SuperoptLockfile::load(&lockfile)?;
            let count = lf.export_dapo_pairs_jsonl(&out, min_speedup)?;
            println!(
                "{}",
                serde_json::json!({
                    "exported_pairs": count,
                    "lockfile": lockfile,
                    "out": out,
                    "min_speedup": min_speedup,
                })
            );
            Ok(ExitCode::SUCCESS)
        }
        Commands::GpuPlan {
            target,
            ticket,
            compile_ptx,
            execute_gpu,
            device,
            json,
        } => {
            let target_filter = match target {
                Some(ref raw) => Some(GpuTarget::parse(raw)?),
                None => None,
            };
            let mut safety = GpuSafetyPolicy::default();
            if execute_gpu {
                safety.execute_gpu = true;
                // Strictly enforce GPU safety policy (hard-blocks prod GPU 1 by default).
                safety.check_execution_allowed(device, 512, None, None)?;
            }

            let tickets = match ticket {
                Some(ref path) => GpuKernelTicket::load_file(path)?,
                None => builtin_cere_gpu_tickets(),
            };

            let report = build_gpu_plan(&tickets, target_filter, compile_ptx, &safety);
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "GPU Plan (pure-CPU, gpu_execution_performed={}) | kernels={} | candidates={} | ptx_ok={} | ptx_fail={}",
                    report.gpu_execution_performed,
                    report.kernels_planned,
                    report.total_candidates,
                    report.ptx_compiled_ok,
                    report.ptx_compiled_failed,
                );
                for k in &report.kernels {
                    let base_info = k
                        .baseline_ptx
                        .as_ref()
                        .map(|p| {
                            format!(
                                "ptx={}({}) regs={:?} smem={:?}B spills={:?}/{:?}B",
                                p.compiled,
                                p.compiler_used,
                                p.stats.registers_used,
                                p.stats.shared_mem_bytes,
                                p.stats.spill_store_bytes,
                                p.stats.spill_load_bytes
                            )
                        })
                        .unwrap_or_else(|| "ptx=skipped".to_string());
                    println!(
                        "  [{} | {} | {}] {} ({})",
                        k.cere_kernel_id.as_deref().unwrap_or("-"),
                        k.target.as_str(),
                        k.dtype.as_str(),
                        k.kernel_name,
                        base_info
                    );
                    for c in &k.candidates {
                        let ptx_tag = c
                            .ptx_compile
                            .as_ref()
                            .map(|p| {
                                format!(
                                    "ptx={} regs={:?} smem={:?}B spills={:?}/{:?}B instrs={}",
                                    p.compiled,
                                    p.stats.registers_used,
                                    p.stats.shared_mem_bytes,
                                    p.stats.spill_store_bytes,
                                    p.stats.spill_load_bytes,
                                    p.stats.ptx_instruction_count
                                )
                            })
                            .unwrap_or_else(|| "ptx=skipped".to_string());
                        println!(
                            "    - {:<44} | +{} -{} lines | {} | sha={}",
                            c.strategy,
                            c.diff.lines_added,
                            c.diff.lines_removed,
                            ptx_tag,
                            &c.candidate_sha256[..12]
                        );
                    }
                }
            }
            if report.ptx_compiled_failed > 0 {
                Ok(ExitCode::FAILURE)
            } else {
                Ok(ExitCode::SUCCESS)
            }
        }
        Commands::SassAudit { cubin } => {
            let bytes = fs::read(&cubin)?;
            let audit = audit_cubin_sass(&bytes).map_err(std::io::Error::other)?;
            println!("{}", serde_json::to_string_pretty(&audit)?);
            Ok(ExitCode::SUCCESS)
        }
        Commands::SassPatch {
            cubin,
            strategy,
            kernel,
            output,
        } => {
            let strat = match strategy.as_str() {
                "yield_on_long_stall" => SassCtrlStrategy::YieldOnLongStall,
                "no_yield_tight_alu" => SassCtrlStrategy::NoYieldTightAlu,
                "sched_ext_on_independent" => SassCtrlStrategy::SchedExtOnIndependent,
                "tighten_stall_by_one" => SassCtrlStrategy::TightenStallByOne,
                other => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!("unknown SASS control-code strategy '{other}'"),
                    )
                    .into());
                }
            };
            let bytes = fs::read(&cubin)?;
            let (patched, reports) =
                patch_cubin_control_codes(&bytes, strat, kernel.as_deref())
                    .map_err(std::io::Error::other)?;
            fs::write(&output, &patched)?;
            println!("{}", serde_json::to_string_pretty(&reports)?);
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn detect_lang(path: &PathBuf) -> SourceLang {
    match path.extension().and_then(|e| e.to_str()) {
        Some("ll") => SourceLang::LlvmIr,
        _ => SourceLang::C,
    }
}
